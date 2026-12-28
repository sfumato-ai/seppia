#include "models/qwen35/internal.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "kernels/common/tree_spec.h"
#include "models/common/head_policy.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/round.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

model::StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) return model::StepHeadKind::pruned_argmax;
    if (sk.head_path == models::HeadPath::pruned_topk) return model::StepHeadKind::pruned_topk;
    if (sk.head_path == models::HeadPath::s8tc_q6k_topk ||
        sk.head_path == models::HeadPath::exl3_gemv_topk ||
        sk.head_path == models::HeadPath::gemv_topk) {
        return sk.pruned_top_k == 1 ? model::StepHeadKind::pruned_argmax
                                    : model::StepHeadKind::pruned_topk;
    }
    return model::StepHeadKind::dense_logits;
}

void record_slot_page_update(model::KvSlots& slots, int32_t slot_id, int32_t logical_page,
                             int32_t page_id) {
    auto& bt = slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
    const auto idx = static_cast<std::size_t>(logical_page);
    if (bt.size() <= idx) bt.resize(idx + 1u, -1);
    bt[idx] = page_id;
}

void patch_batch_page_updates(model::KvSlots& slots, const BatchRequest& req,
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
    const model::WarmGraphPlan plan{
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
    model::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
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
        const auto solo = [&](int rows, model::StepKind mode, model::StepHeadKind head,
                              bool with_solo_tree) {
            if (rows > cap) return;
            uint8_t solo_flags = current_step_flags(true, can_overlap_draft_ctx_proj(rows));
            if (with_solo_tree) solo_flags |= k_step_flag_solo_tree;
            const model::StepKey key =
                make_step_key(static_cast<uint16_t>(rows), 1u, head, mode, solo_flags);
            prepare_solo(*this, rows, [&](std::span<const int32_t>) {
                step_io_.wait_in_consumed();
                StepInDev in{};
                in.active_rows = rows;
                in.cur_gdn_bank = pending_gdn_.next_bank();
                in.solo_args.top_k =
                    head == model::StepHeadKind::pruned_argmax ? 1 : k_graph_top_k;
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
        const std::array<model::StepHeadKind, 2> fast_heads = {
            model::StepHeadKind::pruned_argmax, model::StepHeadKind::pruned_topk};
        const std::array<model::StepHeadKind, 1> dense_heads = {model::StepHeadKind::dense_logits};
        const std::span<const model::StepHeadKind> heads =
            fast ? std::span<const model::StepHeadKind>(fast_heads)
                 : std::span<const model::StepHeadKind>(dense_heads);
        for (model::StepHeadKind head : heads) {
            if (drafter_->supports_tree_mode()) {
                for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                    if (head != model::StepHeadKind::dense_logits) {
                        solo(rows, model::StepKind::solo_drafter_mega, head, true);
                    }
                    solo(rows, model::StepKind::solo_verify_only, head, true);
                }
            } else {
                for (int rows = 2; rows <= linear_limit; ++rows) {
                    solo(rows, model::StepKind::solo_verify_only, head, false);
                }
            }
            for (int rows : {draft::DraftCostModel::k_cascade_bucket_rows, 32}) {
                solo(rows, model::StepKind::solo_verify_only, head, false);
            }
        }
    });
}

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host,
                                           int bitmask_stride_words) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::sample_slot_logits: pool not initialized");
    return model::sample_slot_logits(sampler_, slot_id, slots_.max_slots, dev_batch_logits_,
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
    return model::sample_logits_row(sampler_, slot_id, slots_.max_slots, logits_dev,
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
    const model::StepHeadKind head_kind = head_kind_from_sampler(sk);
    const model::StepKey key = make_step_key(1u, 1u, head_kind, model::StepKind::linear_decode,
                                             current_step_flags(true));
    if (head_kind != model::StepHeadKind::pruned_argmax) {
        sampler_.stage_request(plan.effective_req, stream);
    }

    const model::GraphCaptureResult replay = run_step_graph(
        key, plan.effective_req.allow_graph, nullptr,
        head_kind == model::StepHeadKind::pruned_argmax ? nullptr : &plan.effective_req);

    BatchResult result{};
    if (head_kind == model::StepHeadKind::pruned_argmax) {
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
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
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
    const model::StepHeadKind head_kind = head_kind_from_sampler(sk);
    const bool overlap_ctx_proj =
        req.record_taps && num_taps_ > 0 && can_overlap_draft_ctx_proj(exec_rows);
    uint8_t step_flags = current_step_flags(true, overlap_ctx_proj);
    if (plan.use_batch_tree) step_flags |= k_step_flag_batch_tree;

    const model::StepKey key =
        make_step_key(static_cast<uint16_t>(exec_rows), static_cast<uint16_t>(capture_slots),
                      head_kind, model::StepKind::batch_verify, step_flags);
    const BatchStepSlots bs{
        .slots_dev = sampler_.slot_inputs_dev(),
        .bucket_slots = capture_slots,
        .slot_trees_dev = plan.use_batch_tree ? dev_batch_trees_ : nullptr,
        .slot_rope_deltas_dev = dev_step_in_->slot_rope_deltas,
    };

    const model::GraphCaptureResult replay =
        run_step_graph(key, plan.effective_req.allow_graph, &bs, &plan.effective_req);
    if (overlap_ctx_proj && drafter_ != nullptr && dev_taps_ != nullptr) {
        drafter_->note_context_preprojected(dev_taps_, exec_rows);
    }

    const float* const lp_logits =
        (head_kind == model::StepHeadKind::dense_logits) ? dev_batch_logits_ : nullptr;
    BatchResult result =
        sampler_.download_and_commit(plan.effective_req, stream, lp_logits, model_.vocab_size);
    step_io_.in_flight = false;
    if (weights_->spill_moe != nullptr && pending_spill_settle_rows_ > 0) {
        weights_->spill_moe->settle_accepted(pending_spill_settle_rows_);
        pending_spill_settle_rows_ = 0;
    }
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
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

spec::VerifyStepOutcome Model::spec_verify_step(const spec::VerifyStepRequest& req,
                                                draft::Drafter&) {
    Stream stream = stream_.get();
    spec_last_step_committed_modifiers_ = false;
    spec_last_used_deferred_ = false;
    spec_last_ctx_preproj_rows_ = 0;
    spec_last_taps_dev_ = nullptr;
    if (!spec_has_before_round_hook_) ensure_unpaged_kv_pages(req.pos + req.m);
    if (req.is_wide) perf::state().record_wide_suffix(true);

    const uint16_t* const solo_taps_dev =
        (req.record_taps && num_taps_ > 0 && dev_taps_ != nullptr)
            ? dev_taps_
            : ((req.record_taps && wants_final_h_ && dev_final_h_ != nullptr)
                   ? reinterpret_cast<const uint16_t*>(dev_final_h_)
                   : nullptr);
    const auto harvest_meta = [&](spec::VerifyStepOutcome& out) {
        if (spec_tree_meta_queued_ && host_tree_meta_ != nullptr) {
            out.tree_meta = *host_tree_meta_;
            out.tree_meta_ready = true;
            spec_tree_meta_queued_ = false;
        }
    };

    spec::VerifyStepOutcome outcome{};
    outcome.verified_rows = req.m;
    outcome.taps_dev = solo_taps_dev;

    if (req.is_tree) {
        if (pending_gdn_.batch_active()) flush_pending_gdn_if_needed(stream);
        const int next_gdn_bank = pending_gdn_.next_bank();
        step_io_.wait_in_consumed();

        StepInDev in{};
        in.pos[0] = static_cast<int64_t>(req.pos);
        in.pos[1] = static_cast<int64_t>(req.pos) + rope_pos_delta_[0];
        in.cur_gdn_bank = next_gdn_bank;
        in.active_rows = req.m;
        in.active_slots = 1;
        std::ranges::fill(in.draft_src_idx, -1);
        if (pending_gdn_.solo_active()) in.prev_tree_commit = pending_gdn_.solo_commit();
        in.solo_args.verify_pos[0] = in.pos[0];
        in.solo_args.verify_pos[1] = in.pos[1];
        in.solo_args.commit_pos0 = static_cast<int64_t>(req.pos);
        in.solo_args.rng_seed = req.rng.seed;
        in.solo_args.rng_counter = req.rng.counter;
        in.solo_args.temperature = req.sampling.temperature;
        in.solo_args.top_p = req.sampling.top_p;
        in.solo_args.min_p = req.sampling.min_p;
        in.solo_args.softcap = req.sampling.softcap;
        in.solo_args.top_k = req.sampling.top_k;
        *step_io_.in_host() = in;

        CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, req.tree_spec_dev, sizeof(kernels::TreeSpec),
                                   cudaMemcpyDeviceToDevice, stream));

        const model::StepHeadKind tree_head =
            (req.head_path == HeadPath::pruned_argmax)
                ? model::StepHeadKind::pruned_argmax
                : (req.head_path == HeadPath::pruned_topk ? model::StepHeadKind::pruned_topk
                                                          : model::StepHeadKind::dense_logits);
        const bool run_mega = req.is_mega && (tree_head != model::StepHeadKind::dense_logits);
        const bool overlap_ctx_proj =
            req.allow_bg_ctx_proj && num_taps_ > 0 && can_overlap_draft_ctx_proj(req.m);
        const uint8_t tree_flags = static_cast<uint8_t>(
            current_step_flags(true, overlap_ctx_proj) | k_step_flag_solo_tree);
        const model::StepKey key = make_step_key(
            static_cast<uint16_t>(req.m), 1u, tree_head,
            run_mega ? model::StepKind::solo_drafter_mega : model::StepKind::solo_verify_only,
            tree_flags);

        const model::GraphCaptureResult replay =
            run_step_graph(key, graphs_enabled_, nullptr, nullptr);
        if (!run_mega) {
            if (tree_head == model::StepHeadKind::dense_logits) {
                kernels::head::SamplerRng rng = req.rng;
                kernels::head::sample(dev_batch_logits_, req.m, model_.vocab_size,
                                      model_.vocab_size, req.sampling, rng,
                                      dev_step_out_->argmax_tokens, sampler_.head_workspace(),
                                      stream);
                kernels::head::verify_accept_tree_greedy(
                    dev_step_out_->argmax_tokens, dev_tree_spec_, &dev_step_out_->solo_out.accept,
                    &dev_step_out_->tree_commit, dev_step_out_->solo_out.emitted, stream);
            } else if (tree_head == model::StepHeadKind::pruned_argmax) {
                kernels::head::verify_accept_tree_greedy(
                    dev_step_out_->argmax_tokens, dev_tree_spec_, &dev_step_out_->solo_out.accept,
                    &dev_step_out_->tree_commit, dev_step_out_->solo_out.emitted, stream);
            } else {
                hybrid_ops::verify_accept_tree_topk_dev(
                    dev_topk_ids_, dev_topk_vals_, k_graph_top_k, dev_tree_spec_,
                    &dev_step_in_->solo_args, &dev_step_out_->solo_out.accept,
                    &dev_step_out_->tree_commit, dev_step_out_->solo_out.emitted, stream);
            }
            if (num_taps_ > 0 && dev_taps_ != nullptr) {
                hybrid_ops::compact_rows_u16(dev_taps_, num_taps_ * model_.hidden,
                                             &dev_step_out_->tree_commit, stream);
            }
            if (num_full_ > 0 && !kv::is_sealed(kv_.format)) {
                spec::commit_gqa_solo(gqa_commit_target(), 0, &dev_step_in_->solo_args.commit_pos0,
                                      0, true, false, &dev_step_out_->tree_commit,
                                      dev_block_tables_, slots_.max_pages_per_slot, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(step_io_.out_host(), dev_step_out_, sizeof(StepOutDev),
                                       cudaMemcpyDeviceToHost, stream));
        }
        cuda::sync_download(stream);
        step_io_.in_flight = false;
        harvest_meta(outcome);

        const StepOutDev& sout = *step_io_.out_host();
        const int accepted = std::clamp(sout.solo_out.accept.accepted, 0, req.m - 1);
        outcome.accepted = accepted;
        outcome.next_token = sout.solo_out.accept.next;
        outcome.emitted_filled = true;
        for (int i = 0; i < accepted; ++i) {
            outcome.emitted[static_cast<std::size_t>(i)] = sout.solo_out.emitted[i];
        }
        outcome.emitted[static_cast<std::size_t>(accepted)] = outcome.next_token;
        outcome.commit = sout.tree_commit;
        outcome.is_tree_actual = true;
        outcome.was_graph_capture = (replay.status == model::GraphReplay::captured);
        outcome.rng_counter_after =
            req.rng.counter +
            (req.sampling.temperature > 0.0f ? static_cast<uint64_t>(accepted + 1) : 0ULL);
        spec_last_used_deferred_ = true;
        spec_last_next_gdn_bank_ = next_gdn_bank;
        if (overlap_ctx_proj) {
            spec_last_ctx_preproj_rows_ = req.m;
            spec_last_taps_dev_ = solo_taps_dev;
        }
        return outcome;
    }

    const bool fast_greedy =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, req.m, 1)) &&
        !req.has_modifiers && req.sampling.temperature <= 0.0f;
    const bool fast_topk =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, req.m, k_graph_top_k)) &&
        !req.has_modifiers && req.sampling.temperature > 0.0f && req.sampling.top_k >= 1 &&
        req.sampling.top_k <= k_graph_top_k;
    const bool use_solo_linear =
        !req.is_forced && !req.has_modifiers && !weights_->embed_on_host &&
        !kv::is_sealed(kv_.format) && req.m <= gdn_stash_max_rows_ && req.m <= batch_logits_rows_ &&
        (req.is_wide || req.is_cascade ||
         (req.m > 1 && fast_greedy && !(req.constraint != nullptr && req.constraint->is_active())));

    if (use_solo_linear) {
        const uint8_t bucket_rows = step_row_bucket_for(req.m);
        const int exec_rows = static_cast<int>(bucket_rows);
        if (pending_gdn_.batch_active()) flush_pending_gdn_if_needed(stream);
        const int next_gdn_bank = pending_gdn_.next_bank();
        step_io_.wait_in_consumed();

        StepInDev in{};
        for (int i = 0; i < req.m; ++i) in.tokens[i] = req.tokens[static_cast<std::size_t>(i)];
        in.pos[0] = static_cast<int64_t>(req.pos);
        in.pos[1] = static_cast<int64_t>(req.pos) + rope_pos_delta_[0];
        in.cur_gdn_bank = next_gdn_bank;
        in.active_rows = req.m;
        in.active_slots = 1;
        std::ranges::fill(in.draft_src_idx, -1);
        if (pending_gdn_.solo_active()) in.prev_tree_commit = pending_gdn_.solo_commit();
        *step_io_.in_host() = in;

        const bool overlap_ctx_proj =
            req.allow_bg_ctx_proj && num_taps_ > 0 && can_overlap_draft_ctx_proj(exec_rows);
        const model::StepHeadKind head =
            fast_greedy ? model::StepHeadKind::pruned_argmax
                        : (fast_topk ? model::StepHeadKind::pruned_topk
                                     : model::StepHeadKind::dense_logits);
        const model::StepKey key = make_step_key(bucket_rows, 1u, head,
                                                 model::StepKind::solo_verify_only,
                                                 current_step_flags(true, overlap_ctx_proj));
        const model::GraphCaptureResult replay =
            run_step_graph(key, graphs_enabled_, nullptr, nullptr);
        if (head == model::StepHeadKind::pruned_topk) {
            kernels::head::SamplerRng rng = req.rng;
            kernels::head::sample_topk(dev_topk_ids_, dev_topk_vals_, req.m, k_graph_top_k,
                                       req.sampling, rng, dev_step_out_->argmax_tokens, stream);
        } else if (head == model::StepHeadKind::dense_logits) {
            kernels::head::SamplerRng rng = req.rng;
            kernels::head::sample(dev_batch_logits_, req.m, model_.vocab_size, model_.vocab_size,
                                  req.sampling, rng, dev_step_out_->argmax_tokens,
                                  sampler_.head_workspace(), stream);
        }
        if (head != model::StepHeadKind::pruned_argmax) {
            CUDA_CHECK(cudaMemcpyAsync(step_io_.out_host()->argmax_tokens,
                                       dev_step_out_->argmax_tokens,
                                       static_cast<std::size_t>(req.m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        }
        cuda::sync_download(stream);
        step_io_.in_flight = false;
        harvest_meta(outcome);

        const StepOutDev& sout = *step_io_.out_host();
        int accepted = 0;
        int32_t next_tok = sout.argmax_tokens[0];
        (void)match_wide_slice(
            std::span<const int32_t>(sout.argmax_tokens, static_cast<std::size_t>(req.m)),
            std::span<const int32_t>(in.tokens, static_cast<std::size_t>(req.m)), 0, accepted,
            next_tok);
        outcome.accepted = accepted;
        outcome.next_token = next_tok;
        outcome.was_graph_capture = (replay.status == model::GraphReplay::captured);
        outcome.rng_counter_after =
            req.rng.counter +
            (req.sampling.temperature > 0.0f ? static_cast<uint64_t>(accepted + 1) : 0ULL);
        spec_last_used_deferred_ = true;
        spec_last_next_gdn_bank_ = next_gdn_bank;
        if (overlap_ctx_proj) {
            spec_last_ctx_preproj_rows_ = exec_rows;
            spec_last_taps_dev_ = solo_taps_dev;
        }
        return outcome;
    }

    const int bm_words = sampler_.bitmask_words();
    const int bm_stride = sampler_.bitmask_stride_words();
    if (req.constraint != nullptr &&
        host_spec_bitmask_.size() <
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(bm_stride)) {
        host_spec_bitmask_.assign(
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(bm_stride), 0u);
    }
    const bool masked = req.constraint != nullptr && req.constraint->is_active() &&
                        req.constraint->fill_bitmask(host_spec_bitmask_.data(), bm_words);
    const int k_draft = std::max(0, req.m - 1);
    const SlotInput slot{
        .slot_id = 0,
        .token_id = req.tokens[0],
        .seq_tokens = req.pos,
        .new_page_id = -1,
        .new_logical_page = -1,
        .draft_tokens = k_draft,
        .offset_rows = 0,
    };
    SlotSampling ss{};
    ss.params = req.sampling;
    ss.rng_seed = req.rng.seed;
    ss.rng_counter = req.rng.counter;
    ss.forced_token_id =
        (req.is_forced && k_draft == 0 &&
         static_cast<std::size_t>(req.generated_tokens) < req.forced_tokens.size())
            ? req.forced_tokens[static_cast<std::size_t>(req.generated_tokens)]
            : -1;
    ss.has_bitmask = masked;
    ss.has_modifiers = req.has_modifiers;
    ss.has_gumbel_coupling = (ss.params.temperature > 0.0f);

    const BatchRequest breq{
        .bucket_slots = 1,
        .verify_bucket_rows = k_draft > 0 ? static_cast<int>(step_row_bucket_for(req.m)) : 0,
        .active_slots = 1,
        .total_rows = req.m,
        .slots = std::span<const SlotInput>(&slot, 1),
        .sampling = std::span<const SlotSampling>(&ss, 1),
        .draft_token_ids =
            k_draft > 0 ? req.tokens.subspan(1, static_cast<std::size_t>(k_draft))
                        : std::span<const int32_t>{},
        .bitmasks_host = masked ? host_spec_bitmask_.data() : nullptr,
        .bitmask_stride_words = masked ? bm_stride : 0,
        .record_taps = req.record_taps,
        .allow_graph = graphs_enabled_,
    };
    const BatchResult br = step_batch(breq);
    spec_last_step_committed_modifiers_ = true;
    spec_last_batch_armed_rows_ =
        !br.slot_accepted_tokens.empty() ? std::clamp(br.slot_accepted_tokens[0], 1, req.m) : 1;
    harvest_meta(outcome);

    if (req.is_forced && k_draft > 0) {
        if (!spec::match_forced_draft(req.tokens, k_draft, req.forced_tokens, req.generated_tokens,
                                      outcome)) {
            const int idx = std::min(outcome.accepted,
                                     std::max(0, static_cast<int>(br.sampled_tokens.size()) - 1));
            outcome.next_token = br.sampled_tokens[static_cast<std::size_t>(idx)];
            outcome.emitted[static_cast<std::size_t>(outcome.accepted)] = outcome.next_token;
            outcome.emitted_filled = true;
        }
        outcome.was_graph_capture = br.was_graph_capture;
        outcome.taps_dev = br.verified_taps_bf16_dev;
        return outcome;
    }

    const int raw_acc = spec_last_batch_armed_rows_;
    outcome.accepted = raw_acc - 1;
    outcome.emitted_filled = true;
    for (int i = 0; i < raw_acc; ++i) {
        outcome.emitted[static_cast<std::size_t>(i)] =
            br.sampled_tokens[static_cast<std::size_t>(i)];
    }
    outcome.next_token = outcome.emitted[static_cast<std::size_t>(outcome.accepted)];
    outcome.rng_counter_after =
        req.rng.counter +
        (req.sampling.temperature > 0.0f ? static_cast<uint64_t>(raw_acc) : 0ULL);
    outcome.was_graph_capture = br.was_graph_capture;
    outcome.taps_dev = br.verified_taps_bf16_dev;
    return outcome;
}

void Model::spec_commit_or_rollback(const spec::StateCommit& sc) {
    Stream stream = stream_.get();
    if (spec_last_used_deferred_) {
        if (num_gdn_ > 0) {
            pending_gdn_.arm_solo(spec_last_next_gdn_bank_, sc.tree_commit, sc.round_pos);
        }
        if (sc.is_terminal) flush_pending_gdn_if_needed(stream);
    } else if (pending_gdn_.batch_active()) {
        if (sc.truncated || sc.keep_rows != spec_last_batch_armed_rows_) {
            std::array<kernels::SlotInput, 1> s0{pending_gdn_.batch_slots()[0]};
            std::array<int32_t, 1> a0{sc.keep_rows};
            kernels::SlotTreeCommit c0{};
            c0.count =
                static_cast<decltype(c0.count)>(std::min(sc.keep_rows, k_qwen35_max_tree_nodes));
            for (int j = 0; j < static_cast<int>(c0.count); ++j) c0.path[j] = static_cast<int8_t>(j);
            std::array<kernels::SlotTreeCommit, 1> ca0{c0};
            pending_gdn_.arm_batch(pending_gdn_.cur_bank(), 1, 1, pending_gdn_.batch_has_trees(),
                                   sc.verified_rows, s0, a0, ca0);
        }
        if (sc.is_terminal) flush_pending_gdn_if_needed(stream);
    }
    if (spec_last_ctx_preproj_rows_ > 0 && active_spec_drafter_ != nullptr &&
        spec_last_taps_dev_ != nullptr) {
        active_spec_drafter_->note_context_preprojected(
            spec_last_taps_dev_, spec_last_ctx_preproj_rows_,
            std::span<const int16_t>(sc.tree_commit.path, static_cast<std::size_t>(sc.keep_rows)));
        spec_last_ctx_preproj_rows_ = 0;
    }
}

spec::VerifyCaps Model::spec_verify_caps(const Sampling& s, bool has_modifiers) const noexcept {
    spec::VerifyCaps caps = spec::VerifyCaps::none;
    if (has_modifiers || weights_->embed_on_host || kv::is_sealed(kv_.format)) return caps;
    const kernels::head::SamplingParams sp = to_sampling_params(s);
    const bool fast_greedy =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, 1)) &&
        sp.temperature <= 0.0f;
    const bool fast_topk =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, k_graph_top_k)) &&
        sp.temperature > 0.0f && sp.top_k >= 1 && sp.top_k <= k_graph_top_k;
    const bool dense_tree =
        dev_batch_logits_ != nullptr && sampler_.head_workspace().scratch != nullptr;
    if (dev_tree_spec_ != nullptr) {
        if (fast_greedy) {
            caps = caps | spec::VerifyCaps::tree_greedy | spec::VerifyCaps::solo_mega_graph;
        }
        if (fast_topk) {
            caps = caps | spec::VerifyCaps::tree_topk | spec::VerifyCaps::solo_mega_graph;
        }
        if (dense_tree) caps = caps | spec::VerifyCaps::tree_dense;
    }
    if (fast_greedy || fast_topk || dense_tree) {
        caps = caps | spec::VerifyCaps::wide_linear_verify | spec::VerifyCaps::cascade_two_pass;
        if (fast_topk || dense_tree) caps = caps | spec::VerifyCaps::wide_sampled;
    }
    return caps;
}

PrefillResult Model::spec_prefill_forced(std::span<const int32_t> feed_tokens, int pos0,
                                         bool record_taps, bool wants_logits, CancelToken c,
                                         draft::Drafter* d) {
    spec_last_step_committed_modifiers_ = false;
    flush_pending_gdn_if_needed(stream_.get());
    const int n = static_cast<int>(feed_tokens.size());
    if (!spec_has_before_round_hook_) ensure_unpaged_kv_pages(pos0 + n);
    std::vector<int32_t> pages_copy;
    if (batch_pool_initialized_ && !slots_.host_slot_pages.empty()) {
        pages_copy = slots_.host_slot_pages[0];
    }
    return prefill(PrefillRequest{.tokens = feed_tokens,
                                  .start_pos = pos0,
                                  .record_taps = record_taps,
                                  .cancel = c,
                                  .slot_id = 0,
                                  .page_ids = pages_copy,
                                  .total_seq_tokens = pos0 + n,
                                  .wants_logits = wants_logits},
                   d);
}

void Model::reset_spec_session_state(draft::Drafter* d) noexcept {
    active_spec_drafter_ = d;
    spec_tree_meta_queued_ = false;
    spec_last_step_committed_modifiers_ = false;
    spec_last_used_deferred_ = false;
    spec_last_next_gdn_bank_ = 0;
    spec_last_batch_armed_rows_ = 0;
    spec_last_ctx_preproj_rows_ = 0;
    spec_last_taps_dev_ = nullptr;
    if (d == nullptr) spec_has_before_round_hook_ = false;
}

SpecStats Model::run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                 const Sampling& sampling, std::span<const int32_t> stop_ids,
                                 draft::Drafter& drafter,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                 CancelToken cancel, std::span<const int32_t> prompt_ids,
                                 const SpecRoundHook* hook) {
    ensure_pool_initialized();
    spec_has_before_round_hook_ = (hook != nullptr && static_cast<bool>(hook->before_round));

    spec::Target target{};
    target.self = this;
    target.stream = stream_.get();
    target.vocab_size = model_.vocab_size;
    target.max_ctx_tokens = kv_.max_ctx;
    target.max_decode_m = k_max_decode_m;
    target.max_wide_rows =
        kv::is_sealed(kv_.format)
            ? k_max_decode_m
            : std::min({gdn_stash_max_rows_, batch_logits_rows_,
                        kernels::head::pruned::k_max_batch_rows, k_max_step_rows});
    target.max_tree_nodes = k_qwen35_max_tree_nodes;
    target.evict_tree_nodes = k_evict_tree_m;
    target.has_taps = drafter.has_taps();
    target.seal_wide_ready = !kv::is_sealed(kv_.format);
    target.has_offloaded_experts = batch_spec().has_offloaded_experts;
    spec::bind_sampler_slot0(target, sampler_, model_.vocab_size);
    target.commit_modifiers = [](const spec::Target& tgt, std::span<const int32_t> tokens) {
        auto* self = static_cast<Model*>(tgt.self);
        if (self->spec_last_step_committed_modifiers_) {
            self->spec_last_step_committed_modifiers_ = false;
            return;
        }
        if (!tokens.empty()) self->sampler_.commit_slot_tokens(0, tokens, tgt.stream);
    };
    target.verify_caps = [](void* p, const Sampling& s, bool mods, const draft::Drafter&) noexcept {
        return static_cast<Model*>(p)->spec_verify_caps(s, mods);
    };
    target.prefill_forced = [](void* p, std::span<const int32_t> feed, int pos0, bool taps,
                               bool logits, CancelToken c, draft::Drafter* d) {
        return static_cast<Model*>(p)->spec_prefill_forced(feed, pos0, taps, logits, c, d);
    };
    target.verify_step = [](void* p, const spec::VerifyStepRequest& req, draft::Drafter& d) {
        return static_cast<Model*>(p)->spec_verify_step(req, d);
    };
    target.commit_or_rollback = [](void* p, const spec::StateCommit& sc) {
        static_cast<Model*>(p)->spec_commit_or_rollback(sc);
    };
    target.download_draft = [](void* p, const draft::Proposal& prop, int max_toks,
                               std::span<int32_t> out_toks) -> int {
        auto* self = static_cast<Model*>(p);
        const int k = download_draft_tokens(prop, max_toks, self->host_draft_count_,
                                            self->host_draft_tokens_, self->stream_.get());
        if (k > 0) {
            std::copy_n(self->host_draft_tokens_,
                        std::min<int>(k, static_cast<int>(out_toks.size())), out_toks.data());
        }
        return k;
    };
    target.taps_dev = [](void* p) noexcept -> const uint16_t* {
        auto* self = static_cast<Model*>(p);
        if (self->num_taps_ > 0 && self->dev_taps_ != nullptr) return self->dev_taps_;
        return (self->wants_final_h_ && self->dev_final_h_ != nullptr)
                   ? reinterpret_cast<const uint16_t*>(self->dev_final_h_)
                   : nullptr;
    };
    target.live_max_ctx_tokens = [](void* p) noexcept {
        return static_cast<Model*>(p)->kv_.max_ctx;
    };
    target.on_spec_enter = [](void* p, int, draft::Drafter& d) {
        auto* self = static_cast<Model*>(p);
        self->flush_pending_gdn_if_needed(self->stream_.get());
        self->reset_spec_session_state(&d);
    };
    target.on_spec_exit = [](void* p) noexcept {
        auto* self = static_cast<Model*>(p);
        try {
            self->flush_pending_gdn_if_needed(self->stream_.get());
        } catch (...) {
            self->pending_gdn_.reset();
        }
        self->reset_spec_session_state(nullptr);
    };
    target.queue_tree_meta = [](void* p, const draft::Proposal& prop) {
        auto* self = static_cast<Model*>(p);
        if (prop.tree_meta_dev != nullptr && self->host_tree_meta_ != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(self->host_tree_meta_, prop.tree_meta_dev,
                                       sizeof(draft::TreeDraftMeta), cudaMemcpyDeviceToHost,
                                       self->stream_.get()));
            self->spec_tree_meta_queued_ = true;
        }
    };
    target.sync_and_read_tree_meta = [](void* p, draft::TreeDraftMeta& out) -> bool {
        auto* self = static_cast<Model*>(p);
        if (!self->spec_tree_meta_queued_ || self->host_tree_meta_ == nullptr) return false;
        cuda::sync_download(self->stream_.get());
        out = *self->host_tree_meta_;
        self->spec_tree_meta_queued_ = false;
        return true;
    };
    target.solo_draft_cost = [](void* p) noexcept {
        return &static_cast<Model*>(p)->solo_draft_policy_;
    };
    target.observe_spill_miss_rate = [](void* p, int accepted_tokens) -> float {
        auto* self = static_cast<Model*>(p);
        if (self->weights_->spill_moe == nullptr) return -1.0f;
        self->weights_->spill_moe->settle_accepted(accepted_tokens);
        self->pending_spill_settle_rows_ = 0;
        return self->weights_->spill_moe->stats().miss_frac_ema;
    };

    return spec::Verify::run(target, first_logits_dev, start_pos, max_new_tokens, sampling,
                             stop_ids, drafter, on_tokens, cancel, prompt_ids, hook);
}

}  // namespace seppia::models::qwen35
