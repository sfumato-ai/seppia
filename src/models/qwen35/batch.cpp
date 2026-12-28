#include "models/qwen35/internal.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "kernels/common/tree_spec.h"
#include "nn/dispatch.h"
#include "spec/round.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

models::StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == nn::HeadSamplePath::pruned_argmax) return models::StepHeadKind::pruned_argmax;
    if (sk.head_path == nn::HeadSamplePath::pruned_topk) return models::StepHeadKind::pruned_topk;
    if (sk.head_path == nn::HeadSamplePath::s8tc_q6k_topk ||
        sk.head_path == nn::HeadSamplePath::exl3_gemv_topk ||
        sk.head_path == nn::HeadSamplePath::gemv_topk) {
        return sk.pruned_top_k == 1 ? models::StepHeadKind::pruned_argmax
                                    : models::StepHeadKind::pruned_topk;
    }
    return models::StepHeadKind::dense_logits;
}

void record_slot_page_update(models::KvSlots& slots, int32_t slot_id, int32_t logical_page,
                             int32_t page_id) {
    auto& bt = slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
    const auto idx = static_cast<std::size_t>(logical_page);
    if (bt.size() <= idx) bt.resize(idx + 1u, -1);
    bt[idx] = page_id;
}

void patch_batch_page_updates(models::KvSlots& slots, const BatchRequest& req,
                              int32_t* dev_block_tables, int32_t* host_page_updates,
                              Stream stream) {
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& slot = req.slots[static_cast<std::size_t>(i)];
        if (slot.slot_id >= 0 && slot.slot_id < slots.max_slots && slot.new_page_id >= 0 &&
            slot.new_logical_page >= 0 && slot.new_logical_page < slots.max_pages_per_slot) {
            record_slot_page_update(slots, slot.slot_id, slot.new_logical_page, slot.new_page_id);
            host_page_updates[i] = slot.new_page_id;
            CUDA_CHECK(cudaMemcpyAsync(
                dev_block_tables +
                    static_cast<std::size_t>(slot.slot_id) * slots.max_pages_per_slot +
                    slot.new_logical_page,
                host_page_updates + i, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }
}

StepInDev build_batch_step_in(const spec::BatchStepPlan& plan, const spec::PendingCommits& gdn,
                              int next_gdn_bank, std::span<const int64_t> rope_pos_delta) {
    const BatchRequest& req = plan.effective_req;
    StepInDev in{};
    in.cur_gdn_bank = next_gdn_bank;
    in.active_rows = req.total_rows > 0 ? req.total_rows : plan.exec_rows;
    in.active_slots = req.active_slots;
    if (plan.use_device_trees) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        std::ranges::copy(req.dev_drafts.slot_src_idx, in.draft_src_idx);
    } else if (plan.use_device_drafts) {
        in.dev_draft_tokens = req.dev_drafts.tokens_dev;
        in.dev_draft_stride = req.dev_drafts.stride_tokens;
        std::ranges::copy(req.dev_drafts.slot_src_idx, in.draft_src_idx);
    } else {
        std::ranges::fill(in.draft_src_idx, -1);
    }
    gdn.fill_folded_batch_inputs(in.prev_slot_offsets, in.prev_slot_accepted, in.prev_slot_commits,
                                 k_qwen35_max_tree_nodes);
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& slot = req.slots[static_cast<std::size_t>(i)];
        if (slot.slot_id >= 0 && slot.slot_id < k_max_active_slots) {
            in.slot_rope_deltas[slot.slot_id] = rope_pos_delta[static_cast<std::size_t>(slot.slot_id)];
        }
    }
    (void)spec::fill_batch_step_host_inputs(plan, in.tokens, nullptr, k_qwen35_max_tree_nodes);
    return in;
}

}  // namespace

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                              std::span<const int> verify_row_buckets,
                              std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !batch_pool_initialized_) return;

    const bool fast =
        pruned_head_.ready || kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const bool taps = drafter_ && drafter_->has_taps();
    const bool trees =
        fast && batch_spec().supports_batch_trees && drafter_ && drafter_->supports_tree_mode();
    const Stream stream = stream_.get();
    const models::WarmGraphPlan plan{
        .graphs_enabled = graphs_enabled_,
        .pool_initialized = batch_pool_initialized_,
        .fast_head = fast,
        .record_taps = taps,
        .supports_batch_trees = trees,
        .warm_second_slot_decode = true,
        .warm_topk_verify = true,
        .use_extended_decode_flags = true,
        .max_slots = slots_.max_slots,
        .max_verify_rows = batch_logits_rows_,
        .max_decode_m = k_max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };
    models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
        if (!fast) {
            for (int slots : slot_buckets) {
                if (slots < 1 || slots > slots_.max_slots) continue;
                models::prepare_batch(*this, {slots, slots, models::WarmHead::dense, taps});
            }
        }
        if (!drafter_ || std::ranges::find(slot_buckets, 1) == slot_buckets.end()) return;
        const int linear_limit =
            (drafter_->kind() == draft::Kind::hybrid)
                ? std::min(k_max_decode_m, batch_logits_rows_)
                : std::min({drafter_->max_tokens() + 1, k_max_decode_m, batch_logits_rows_});
        for (int rows = 2; rows <= linear_limit; ++rows) {
            if (std::ranges::find(verify_row_buckets, rows) == verify_row_buckets.end()) {
                models::prepare_verify(*this, 1, rows, fast, taps, false);
            }
        }
        if (weights_->embed_on_host || kv::is_sealed(kv_.format)) return;
        const int bucket_max =
            verify_row_buckets.empty()
                ? k_max_decode_m
                : std::max(k_max_decode_m, *std::ranges::max_element(verify_row_buckets));
        const int cap =
            std::min({batch_logits_rows_, gdn_stash_max_rows_, kv_.max_ctx, bucket_max});
        const auto solo = [&](int rows, models::StepKind mode, models::StepHeadKind head,
                              bool with_solo_tree) {
            if (rows > cap) return;
            uint8_t solo_flags = current_step_flags(true, can_overlap_draft_ctx_proj(rows));
            if (with_solo_tree) solo_flags |= k_step_flag_solo_tree;
            const models::StepKey key =
                make_step_key(static_cast<uint16_t>(rows), 1u, head, mode, solo_flags);
            prepare_solo(*this, rows, [&](std::span<const int32_t>) {
                step_io_.wait_in_consumed();
                StepInDev in{};
                in.active_rows = rows;
                in.cur_gdn_bank = pending_gdn_.next_bank();
                in.solo_args.top_k =
                    head == models::StepHeadKind::pruned_argmax ? 1 : k_graph_top_k;
                in.solo_args.top_p = 1.0f;
                std::ranges::fill(in.draft_src_idx, -1);
                *step_io_.in_host() = in;
                const auto proposal = kernels::make_linear_tree_spec(rows);
                if (with_solo_tree) {
                    CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, &proposal, sizeof(proposal),
                                               cudaMemcpyHostToDevice, stream));
                }
                (void)run_step_graph(key, true, nullptr, nullptr);
                cuda::sync_setup(stream);
                step_io_.in_flight = false;
            });
        };
        const std::array<models::StepHeadKind, 2> fast_heads = {
            models::StepHeadKind::pruned_argmax, models::StepHeadKind::pruned_topk};
        const std::array<models::StepHeadKind, 1> dense_heads = {models::StepHeadKind::dense_logits};
        const std::span<const models::StepHeadKind> heads =
            fast ? std::span<const models::StepHeadKind>(fast_heads)
                 : std::span<const models::StepHeadKind>(dense_heads);
        for (models::StepHeadKind head : heads) {
            if (drafter_->supports_tree_mode()) {
                for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                    if (head != models::StepHeadKind::dense_logits) {
                        solo(rows, models::StepKind::solo_drafter_mega, head, true);
                    }
                    solo(rows, models::StepKind::solo_verify_only, head, true);
                }
            } else {
                for (int rows = 2; rows <= linear_limit; ++rows) {
                    solo(rows, models::StepKind::solo_verify_only, head, false);
                }
            }
            for (int rows : {spec::DraftCostModel::k_cascade_bucket_rows, 32}) {
                solo(rows, models::StepKind::solo_verify_only, head, false);
            }
        }
    });
}

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host,
                                           int bitmask_stride_words) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::sample_slot_logits: pool not initialized");
    return models::sample_slot_logits(sampler_, slot_id, slots_.max_slots, dev_batch_logits_,
                                      batch_logits_rows_, dev_batch_logits_, model_.vocab_size,
                                      sampling, bitmask_host, bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host,
                                          int bitmask_stride_words) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::sample_logits_row: pool not initialized");
    flush_pending_gdn_if_needed(stream_.get());
    step_io_.wait_in_consumed();
    return models::sample_logits_row(sampler_, slot_id, slots_.max_slots, logits_dev,
                                     dev_batch_logits_, logits_stride_elems, model_.vocab_size,
                                     row_idx, sampling, bitmask_host, bitmask_stride_words,
                                     stream_.get());
}

BatchResult Model::step_solo_linear_t1(const BatchRequest& req) {
    Stream stream = stream_.get();
    const SlotInput& slot0 = req.slots[0];
    if (pending_gdn_.has_pending()) flush_pending_gdn_if_needed(stream);
    step_io_.wait_in_consumed();

    if (slot0.new_page_id >= 0 && slot0.new_logical_page >= 0 &&
        slot0.new_logical_page < slots_.max_pages_per_slot) {
        record_slot_page_update(slots_, 0, slot0.new_logical_page, slot0.new_page_id);
        host_page_updates_[0] = slot0.new_page_id;
        CUDA_CHECK(cudaMemcpyAsync(dev_block_tables_ + slot0.new_logical_page, host_page_updates_,
                                   sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    StepInDev in{};
    in.tokens[0] = slot0.token_id;
    in.pos[0] = static_cast<int64_t>(slot0.seq_tokens);
    in.pos[1] = static_cast<int64_t>(slot0.seq_tokens) + rope_pos_delta_[0];
    in.cur_gdn_bank = pending_gdn_.cur_bank() & 1;
    in.active_rows = 1;
    in.active_slots = 1;
    std::ranges::fill(in.draft_src_idx, -1);
    *step_io_.in_host() = in;

    const std::array<int32_t, 1> tok_arr{slot0.token_id};
    stage_embed_if_host(tok_arr, stream);

    spec::BatchStepPlan plan =
        spec::plan_batch_step(req, 1, batch_logits_rows_, false, false, k_step_row_buckets);
    plan.effective_req.total_rows = 1;

    const bool supports_s8tc = kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const SamplerGraphKey sk =
        sampler_.select_graph_key(plan.effective_req, pruned_head_.ready, supports_s8tc);
    const models::StepHeadKind head_kind = head_kind_from_sampler(sk);
    const models::StepKey key = make_step_key(1u, 1u, head_kind, models::StepKind::linear_decode,
                                              current_step_flags(true));
    if (head_kind != models::StepHeadKind::pruned_argmax) {
        sampler_.stage_request(plan.effective_req, stream);
    }

    const models::GraphCaptureResult replay = run_step_graph(
        key, plan.effective_req.allow_graph, nullptr,
        head_kind == models::StepHeadKind::pruned_argmax ? nullptr : &plan.effective_req);

    BatchResult result{};
    if (head_kind == models::StepHeadKind::pruned_argmax) {
        cuda::sync_download(stream);
        step_io_.in_flight = false;
        const int32_t tok = (req.sampling[0].forced_token_id >= 0)
                                ? req.sampling[0].forced_token_id
                                : step_io_.out_host()->argmax_tokens[0];
        const bool valid = (tok >= 0 && tok < model_.vocab_size);
        solo_linear_token_ = valid ? tok : 0;
        solo_linear_accepted_ = valid ? 1 : 0;
        solo_linear_error_ = valid ? SlotError::none : SlotError::invalid_logits;
        result.sampled_tokens = std::span<const int32_t>(&solo_linear_token_, 1);
        result.slot_accepted_tokens = std::span<const int32_t>(&solo_linear_accepted_, 1);
        result.slot_errors = std::span<const SlotError>(&solo_linear_error_, 1);
    } else {
        result = spec::finalize_batch_step(plan, sampler_, sk.head_path,
                                           dev_step_out_->argmax_tokens, dev_topk_ids_,
                                           dev_topk_vals_, k_graph_top_k, dev_batch_logits_,
                                           model_.vocab_size, sk.has_modifiers, nullptr, stream);
        step_io_.in_flight = false;
    }
    if (weights_->spill_moe != nullptr && pending_spill_settle_rows_ > 0) {
        weights_->spill_moe->settle_accepted(1);
        pending_spill_settle_rows_ = 0;
    }
    result.was_graph_capture = (replay.status == models::GraphReplay::captured);
    if (req.record_taps) {
        if (num_taps_ > 0 && dev_taps_ != nullptr) {
            result.verified_taps_bf16_dev = dev_taps_;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        } else if (wants_final_h_ && dev_final_h_ != nullptr) {
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_final_h_);
            result.tap_row_stride_elems = model_.hidden;
        }
    }
    return result;
}

BatchResult Model::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::step_batch: init_batch_pool not called");

    if (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
        !req.sampling.empty() && req.slots[0].slot_id == 0 && req.slots[0].draft_tokens == 0 &&
        req.slots[0].offset_rows == 0) {
        return step_solo_linear_t1(req);
    }

    Stream stream = stream_.get();
    const BatchSpec bspec = batch_spec();
    const spec::BatchStepPlan plan = spec::plan_batch_step(
        req, slots_.max_slots, batch_logits_rows_,
        bspec.supports_batch_trees && dev_batch_trees_ != nullptr, bspec.supports_device_drafts,
        k_step_row_buckets);
    const int exec_rows = plan.exec_rows;
    const int capture_slots = plan.capture_slots;
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= capture_slots && capture_slots >= 1 &&
                     exec_rows <= batch_logits_rows_,
                 "qwen35::step_batch: bucket dimensions out of range");

    const auto active_slots_span =
        req.slots.subspan(0, static_cast<std::size_t>(std::max(0, req.active_slots)));
    if (pending_gdn_.solo_active() ||
        (pending_gdn_.batch_active() &&
         !pending_gdn_.can_fold_batch(active_slots_span, plan.use_batch_tree,
                                      k_qwen35_max_tree_nodes))) {
        flush_pending_gdn_if_needed(stream);
    }

    const int next_gdn_bank = pending_gdn_.next_bank();
    step_io_.wait_in_consumed();
    patch_batch_page_updates(slots_, req, dev_block_tables_, host_page_updates_, stream);
    const StepInDev in = build_batch_step_in(plan, pending_gdn_, next_gdn_bank, rope_pos_delta_);
    *step_io_.in_host() = in;

    if (plan.use_batch_tree) {
        spec::stage_batch_step_inputs(
            plan, spec::BatchStepStage{
                      .sampler = &sampler_,
                      .stream = stream,
                      .host_trees_pinned = host_batch_trees_,
                      .dev_trees = dev_batch_trees_,
                      .max_tree_nodes = k_qwen35_max_tree_nodes,
                  });
    }

    stage_embed_if_host(std::span<const int32_t>(in.tokens, static_cast<std::size_t>(exec_rows)),
                        stream);
    sampler_.stage_request(plan.effective_req, stream);

    const bool supports_s8tc =
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, exec_rows, 1);
    const SamplerGraphKey sk =
        sampler_.select_graph_key(plan.effective_req, pruned_head_.ready, supports_s8tc);
    const models::StepHeadKind head_kind = head_kind_from_sampler(sk);
    const bool overlap_ctx_proj =
        req.record_taps && num_taps_ > 0 && can_overlap_draft_ctx_proj(exec_rows);
    uint8_t step_flags = current_step_flags(true, overlap_ctx_proj);
    if (plan.use_batch_tree) step_flags |= k_step_flag_batch_tree;

    const models::StepKey key =
        make_step_key(static_cast<uint16_t>(exec_rows), static_cast<uint16_t>(capture_slots),
                      head_kind, models::StepKind::batch_verify, step_flags);
    const BatchStepSlots bs{
        .slots_dev = sampler_.slot_inputs_dev(),
        .bucket_slots = capture_slots,
        .slot_trees_dev = plan.use_batch_tree ? dev_batch_trees_ : nullptr,
        .slot_rope_deltas_dev = dev_step_in_->slot_rope_deltas,
    };

    const models::GraphCaptureResult replay =
        run_step_graph(key, plan.effective_req.allow_graph, &bs, &plan.effective_req);
    if (overlap_ctx_proj && drafter_ != nullptr && dev_taps_ != nullptr) {
        drafter_->note_context_preprojected(dev_taps_, exec_rows);
    }

    const float* const lp_logits =
        (head_kind == models::StepHeadKind::dense_logits) ? dev_batch_logits_ : nullptr;
    BatchResult result =
        sampler_.download_and_commit(plan.effective_req, stream, lp_logits, model_.vocab_size);
    step_io_.in_flight = false;
    if (weights_->spill_moe != nullptr && pending_spill_settle_rows_ > 0) {
        weights_->spill_moe->settle_accepted(pending_spill_settle_rows_);
        pending_spill_settle_rows_ = 0;
    }
    result.was_graph_capture = (replay.status == models::GraphReplay::captured);
    if (req.record_taps) {
        if (num_taps_ > 0 && dev_taps_ != nullptr) {
            result.verified_taps_bf16_dev = dev_taps_;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        } else if (wants_final_h_ && dev_final_h_ != nullptr) {
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_final_h_);
            result.tap_row_stride_elems = model_.hidden;
        }
    }

    if (num_gdn_ > 0) arm_batch_gdn_commits(plan, result, next_gdn_bank, stream);
    return result;
}

void Model::arm_batch_gdn_commits(const spec::BatchStepPlan& plan, const BatchResult& result,
                                  int next_gdn_bank, Stream stream) {
    const BatchRequest& req = plan.effective_req;
    const int capture_slots = plan.capture_slots;
    std::array<kernels::SlotInput, k_max_active_slots> p_slots{};
    std::array<int32_t, k_max_active_slots> p_acc{};
    std::array<kernels::SlotTreeCommit, k_max_active_slots> p_commits{};
    bool any_accepted = false;
    for (int b = 0; b < capture_slots; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        if (b < req.active_slots) {
            p_slots[bu] = req.slots[bu];
            const int32_t acc = b < static_cast<int>(result.slot_accepted_tokens.size())
                                    ? result.slot_accepted_tokens[bu]
                                    : 0;
            p_acc[bu] = acc;
            if (plan.use_batch_tree && b < static_cast<int>(result.slot_tree_commits.size())) {
                p_commits[bu] = result.slot_tree_commits[bu];
            } else {
                kernels::SlotTreeCommit lin{};
                lin.count =
                    static_cast<decltype(lin.count)>(std::min(acc, k_qwen35_max_tree_nodes));
                for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                    lin.path[j] = static_cast<int8_t>(j);
                }
                p_commits[bu] = lin;
            }
            if (p_slots[bu].slot_id >= 0 && acc > 0) any_accepted = true;
        } else {
            p_slots[bu] = SlotInput{};
            p_slots[bu].slot_id = -1;
        }
    }
    if (any_accepted) {
        const auto n = static_cast<std::size_t>(capture_slots);
        pending_gdn_.arm_batch(
            next_gdn_bank, capture_slots, req.active_slots, plan.use_batch_tree, plan.exec_rows,
            std::span<const kernels::SlotInput>(p_slots.data(), n),
            std::span<const int32_t>(p_acc.data(), n),
            plan.use_batch_tree ? std::span<const kernels::SlotTreeCommit>(p_commits.data(), n)
                                : std::span<const kernels::SlotTreeCommit>{});
        return;
    }
    if (next_gdn_bank == 1) {
        const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
        for (int b = 0; b < req.active_slots; ++b) {
            const int32_t slot_id = req.slots[static_cast<std::size_t>(b)].slot_id;
            if (slot_id < 0) continue;
            const std::size_t off = static_cast<std::size_t>(slot_id) *
                                    static_cast<std::size_t>(gdn_conv_slot_stride_elems_);
            for (int g = 0; g < num_gdn_; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                CUDA_CHECK(cudaMemcpyAsync(gdn_conv_[0][gi] + off, gdn_conv_[1][gi] + off, conv_b,
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
    pending_gdn_.reset();
}

std::vector<PrefillResult> Model::prefill_batch(std::span<const PrefillRequest> reqs,
                                                draft::Drafter* drafter) {
    if (reqs.empty()) return {};
    if (reqs.size() == 1) return {prefill(reqs[0], drafter)};
    if (weights_->spill_moe != nullptr) return models::Model::prefill_batch(reqs, drafter);
    ensure_pool_initialized();

    bool any_short_prompt = false;
    for (const PrefillRequest& req : reqs) {
        if (static_cast<int>(req.tokens.size()) <= 64) {
            any_short_prompt = true;
            break;
        }
    }
    if (any_short_prompt) {
        std::vector<PrefillResult> results;
        results.reserve(reqs.size());
        for (const PrefillRequest& req : reqs) results.push_back(prefill(req, drafter));
        return results;
    }

    const int eff_cap = batch_spec().packed_prefill_cap_tokens;
    const char* fallback_reason = eff_cap > 0 ? nullptr : "packed prefill pool not ready";
    int total_tokens = 0;
    for (const PrefillRequest& req : reqs) {
        if (fallback_reason != nullptr) break;
        if (!req.images.empty()) {
            fallback_reason = "multimodal request in batch";
        } else if (req.page_ids.empty()) {
            fallback_reason = "unpaged request in batch";
        } else if (req.cancel.is_requested()) {
            fallback_reason = "cancelled request in batch";
        } else if ((total_tokens += static_cast<int>(req.tokens.size())) > eff_cap) {
            fallback_reason = "packed token count exceeds chunk cap";
        }
    }
    if (fallback_reason != nullptr) {
        perf::state().note("packed_prefill_fallback", fallback_reason);
        return models::Model::prefill_batch(reqs, drafter);
    }

    flush_pending_gdn_if_needed(stream_.get());

    std::array<bool, k_max_active_slots> seen{};
    std::vector<int32_t> packed_tokens;
    packed_tokens.reserve(static_cast<std::size_t>(total_tokens));
    std::vector<PrefillSlotSlice> slices;
    slices.reserve(reqs.size());
    std::vector<PrefillResult> results(reqs.size());
    bool any_logits = false;
    bool any_taps = false;

    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const PrefillRequest& req = reqs[i];
        const int n = static_cast<int>(req.tokens.size());
        SEPPIA_CHECK(n > 0 && req.slot_id >= 0 && req.slot_id < slots_.max_slots &&
                         !seen[static_cast<std::size_t>(req.slot_id)],
                     "qwen35::prefill_batch: invalid or duplicate slot_id");
        seen[static_cast<std::size_t>(req.slot_id)] = true;
        if (req.start_pos == 0) reset_slot(req.slot_id);
        set_slot_pages(req.slot_id, req.page_ids);
        const int32_t* bt = dev_block_tables_ +
                            static_cast<std::size_t>(req.slot_id) * slots_.max_pages_per_slot;
        slices.push_back(PrefillSlotSlice{
            .slot_id = req.slot_id,
            .offset = static_cast<int>(packed_tokens.size()),
            .tokens = n,
            .start_pos = req.start_pos,
            .block_table = bt,
        });
        packed_tokens.insert(packed_tokens.end(), req.tokens.begin(), req.tokens.end());
        any_logits = any_logits || req.wants_logits;
        any_taps = any_taps || req.record_taps;
        results[i] = PrefillResult{
            .last_logits_dev = req.wants_logits
                                   ? (dev_batch_logits_ +
                                      static_cast<std::size_t>(req.slot_id) * model_.vocab_size)
                                   : nullptr,
            .processed_tokens = n,
            .cancelled = false,
        };
    }

    run_prefill_chunk(packed_tokens, slices, nullptr, {}, nullptr, any_logits, any_taps, drafter);
    return results;
}

}  // namespace seppia::models::qwen35
