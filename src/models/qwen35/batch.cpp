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

struct PackedPrefillBatch {
    std::vector<int32_t> tokens;
    std::vector<nn::PrefillSlotSlice> slices;
    bool any_logits = false;
    bool any_taps = false;
};

bool try_pack_prefill_batch(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                            int packed_cap_tokens, int max_slots, const int32_t* dev_block_tables,
                            int max_pages_per_slot, float* dev_batch_logits, int vocab_size,
                            FunctionRef<void(int32_t)> reset_slot,
                            FunctionRef<void(int32_t, std::span<const int32_t>)> set_slot_pages,
                            PackedPrefillBatch& batch_out) {
    batch_out = {};
    for (const PrefillRequest& req : reqs) {
        if (static_cast<int>(req.tokens.size()) <= 64) return false;
    }
    const char* fallback_reason = packed_cap_tokens > 0 ? nullptr : "packed prefill pool not ready";
    int total_tokens = 0;
    for (const PrefillRequest& req : reqs) {
        if (fallback_reason != nullptr) break;
        if (!req.images.empty()) {
            fallback_reason = "multimodal request in batch";
        } else if (req.page_ids.empty()) {
            fallback_reason = "unpaged request in batch";
        } else if (req.cancel.is_requested()) {
            fallback_reason = "cancelled request in batch";
        } else if ((total_tokens += static_cast<int>(req.tokens.size())) > packed_cap_tokens) {
            fallback_reason = "packed token count exceeds chunk cap";
        }
    }
    if (fallback_reason != nullptr) {
        perf::state().note("packed_prefill_fallback", fallback_reason);
        return false;
    }
    std::array<bool, nn::k_max_active_slots> seen{};
    batch_out.tokens.reserve(static_cast<std::size_t>(total_tokens));
    batch_out.slices.reserve(reqs.size());
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const PrefillRequest& req = reqs[i];
        const int n = static_cast<int>(req.tokens.size());
        SEPPIA_CHECK(n > 0 && req.slot_id >= 0 && req.slot_id < max_slots &&
                         !seen[static_cast<std::size_t>(req.slot_id)],
                     "qwen35::try_pack_prefill_batch: invalid or duplicate slot_id");
        seen[static_cast<std::size_t>(req.slot_id)] = true;
        if (req.start_pos == 0) reset_slot(req.slot_id);
        set_slot_pages(req.slot_id, req.page_ids);
        const int32_t* bt = dev_block_tables +
                            static_cast<std::size_t>(req.slot_id) * max_pages_per_slot;
        batch_out.slices.push_back(nn::PrefillSlotSlice{
            .slot_id = req.slot_id,
            .offset = static_cast<int>(batch_out.tokens.size()),
            .tokens = n,
            .start_pos = req.start_pos,
            .block_table = bt,
        });
        batch_out.tokens.insert(batch_out.tokens.end(), req.tokens.begin(), req.tokens.end());
        batch_out.any_logits = batch_out.any_logits || req.wants_logits;
        batch_out.any_taps = batch_out.any_taps || req.record_taps;
        out[i] = PrefillOut{
            .last_logits_dev =
                req.wants_logits
                    ? (dev_batch_logits + static_cast<std::size_t>(req.slot_id) * vocab_size)
                    : nullptr,
            .processed_tokens = n,
            .cancelled = false,
        };
    }
    return true;
}

StepInDev make_batch_step_in(const spec::BatchStepPlan& plan, const spec::PendingCommits& gdn,
                              int next_gdn_bank, std::span<const int64_t> rope_pos_delta) {
    const nn::BatchRequest& req = plan.effective_req;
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
        const nn::SlotInput& slot = req.slots[static_cast<std::size_t>(i)];
        if (slot.slot_id >= 0 && slot.slot_id < nn::k_max_active_slots) {
            in.slot_rope_deltas[slot.slot_id] = rope_pos_delta[static_cast<std::size_t>(slot.slot_id)];
        }
    }
    (void)spec::fill_batch_step_host_inputs(plan, in.tokens, nullptr, k_qwen35_max_tree_nodes);
    return in;
}

}  // namespace

void Model::warm_graphs(std::span<const int> slot_buckets,
                        std::span<const int> verify_row_buckets, std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !batch_pool_initialized_) return;

    const bool fast =
        pruned_head_.ready || kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const bool taps = drafter_ && drafter_->has_taps();
    const bool trees =
        fast && batch_spec().supports_batch_trees && drafter_ && drafter_->supports_tree_mode();
    const Stream stream = stream_.get();
    models::WarmFlags warm_flags = models::k_warm_second_slot | models::k_warm_topk_verify |
                                   models::k_warm_dense_decode | models::k_warm_seal_after;
    if (graphs_enabled_) warm_flags |= models::k_warm_graphs_enabled;
    if (batch_pool_initialized_) warm_flags |= models::k_warm_pool_ready;
    if (fast) warm_flags |= models::k_warm_fast_head;
    if (taps) warm_flags |= models::k_warm_record_taps;
    if (trees) warm_flags |= models::k_warm_trees;
    const models::WarmGraphPlan plan{
        .flags = warm_flags,
        .max_slots = slots_.max_slots,
        .max_verify_rows = batch_logits_rows_,
        .max_decode_m = k_max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
    };
    const auto extra_warm = [&] {
        if (!fast) {
            for (int slots : slot_buckets) {
                if (slots < 1 || slots > slots_.max_slots) continue;
                models::prepare_batch(*this, {slots, slots, models::WarmHead::dense, taps});
            }
        }
        if (!drafter_ || std::ranges::find(slot_buckets, 1) == slot_buckets.end()) return;
        const int linear_limit =
            (drafter_->kind() == spec::Kind::hybrid)
                ? std::min(k_max_decode_m, batch_logits_rows_)
                : std::min({drafter_->max_tokens() + 1, k_max_decode_m, batch_logits_rows_});
        for (int rows = 2; rows <= linear_limit; ++rows) {
            if (std::ranges::find(verify_row_buckets, rows) == verify_row_buckets.end()) {
                const models::WarmFlags verify_flags =
                    models::k_warm_dense_decode | (fast ? models::k_warm_fast_head : models::k_warm_none) |
                    (taps ? models::k_warm_record_taps : models::k_warm_none);
                models::prepare_verify(*this, {.slots = 1, .rows = rows, .flags = verify_flags});
            }
        }
        if (weights_->embed_on_host || kv::is_sealed(kv_.format)) return;
        const int bucket_max =
            verify_row_buckets.empty()
                ? k_max_decode_m
                : std::max(k_max_decode_m, *std::ranges::max_element(verify_row_buckets));
        const int cap =
            std::min({batch_logits_rows_, gdn_stash_max_rows_, kv_.max_ctx, bucket_max});
        const auto solo = [&](int rows, nn::StepKind mode, nn::StepHeadKind head,
                              bool with_solo_tree) {
            if (rows > cap) return;
            uint8_t solo_flags = current_step_flags(true, can_overlap_draft_ctx_proj(rows));
            if (with_solo_tree) solo_flags |= k_step_flag_solo_tree;
            const nn::StepKey key =
                make_step_key(static_cast<uint16_t>(rows), 1u, head, mode, solo_flags);
            const auto run_solo = [&](std::span<const int32_t>) {
                step_io_.wait_in_consumed();
                StepInDev in{};
                in.active_rows = rows;
                in.cur_gdn_bank = pending_gdn_.next_bank();
                in.solo_args.top_k =
                    head == nn::StepHeadKind::pruned_argmax ? 1 : k_graph_top_k;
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
            };
            prepare_solo(*this, rows, run_solo);
        };
        const std::array<nn::StepHeadKind, 2> fast_heads = {
            nn::StepHeadKind::pruned_argmax, nn::StepHeadKind::pruned_topk};
        const std::array<nn::StepHeadKind, 1> dense_heads = {nn::StepHeadKind::dense_logits};
        const std::span<const nn::StepHeadKind> heads =
            fast ? std::span<const nn::StepHeadKind>(fast_heads)
                 : std::span<const nn::StepHeadKind>(dense_heads);
        for (nn::StepHeadKind head : heads) {
            if (drafter_->supports_tree_mode()) {
                for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                    if (head != nn::StepHeadKind::dense_logits) {
                        solo(rows, nn::StepKind::solo_drafter_mega, head, true);
                    }
                    solo(rows, nn::StepKind::solo_verify_only, head, true);
                }
            }
            for (int rows = 2; rows <= linear_limit; ++rows) {
                solo(rows, nn::StepKind::solo_verify_only, head, false);
            }
            for (int rows : k_step_row_buckets) {
                if (rows > k_max_decode_m) {
                    solo(rows, nn::StepKind::solo_verify_only, head, false);
                }
            }
        }
        if (fast) {
            if (drafter_->supports_tree_mode()) {
                for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                    solo(rows, nn::StepKind::solo_verify_only,
                         nn::StepHeadKind::dense_logits, true);
                }
            }
            for (int rows = 2; rows <= linear_limit; ++rows) {
                solo(rows, nn::StepKind::solo_verify_only, nn::StepHeadKind::dense_logits,
                     false);
            }
            for (int rows : k_step_row_buckets) {
                if (rows > k_max_decode_m) {
                    solo(rows, nn::StepKind::solo_verify_only,
                         nn::StepHeadKind::dense_logits, false);
                }
            }
        }
    };
    models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets,
                                extra_warm);
}

nn::SlotSample Model::sample_logits(const SampleRequest& req) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::sample_logits: pool not initialized");
    if (req.row_idx >= 0) {
        flush_pending_gdn_if_needed(stream_.get());
        step_io_.wait_in_consumed();
    }
    return sampler_.sample_row({
        .slot_id = req.slot_id,
        .max_slots = slots_.max_slots,
        .logits_dev = req.row_idx >= 0 ? req.logits_dev : dev_batch_logits_,
        .fallback_logits_dev = dev_batch_logits_,
        .logits_stride_elems =
            req.logits_stride_elems > 0 ? req.logits_stride_elems : model_.vocab_size,
        .row_idx = req.row_idx,
        .batch_rows = batch_logits_rows_,
        .sampling = req.sampling,
        .bitmask_host = req.bitmask_host,
        .bitmask_stride_words = req.bitmask_stride_words,
        .stream = stream_.get(),
    });
}

nn::BatchOut Model::step_solo_linear_t1(const nn::BatchRequest& req) {
    Stream stream = stream_.get();
    const nn::SlotInput& slot0 = req.slots[0];
    if (pending_gdn_.has_pending()) flush_pending_gdn_if_needed(stream);
    step_io_.wait_in_consumed();

    if (slot0.new_page_id >= 0 && slot0.new_logical_page >= 0 &&
        slot0.new_logical_page < slots_.max_pages_per_slot) {
        slots_.record_page(0, slot0.new_logical_page, slot0.new_page_id);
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
    const nn::SamplerGraphKey sk =
        sampler_.pick_graph_key(plan.effective_req, pruned_head_.ready, supports_s8tc);
    const nn::StepHeadKind head_kind = head_kind_from_sampler(sk);
    const nn::StepKey key = make_step_key(1u, 1u, head_kind, nn::StepKind::linear_decode,
                                              current_step_flags(true));
    if (head_kind != nn::StepHeadKind::pruned_argmax) {
        sampler_.stage_request(plan.effective_req, stream);
    }

    const cuda::GraphOutcome replay = run_step_graph(
        key, plan.effective_req.allow_graph, nullptr,
        head_kind == nn::StepHeadKind::pruned_argmax ? nullptr : &plan.effective_req);

    nn::BatchOut result{};
    if (head_kind == nn::StepHeadKind::pruned_argmax) {
        cuda::sync_download(stream);
        step_io_.in_flight = false;
        const int32_t tok = (req.sampling[0].forced_token_id >= 0)
                                ? req.sampling[0].forced_token_id
                                : step_io_.out_host()->argmax_tokens[0];
        const bool valid = (tok >= 0 && tok < model_.vocab_size);
        solo_linear_token_ = valid ? tok : 0;
        solo_linear_accepted_ = valid ? 1 : 0;
        solo_linear_error_ = valid ? nn::SlotError::none : nn::SlotError::invalid_logits;
        result.sampled_tokens = std::span<const int32_t>(&solo_linear_token_, 1);
        result.slot_accepted_tokens = std::span<const int32_t>(&solo_linear_accepted_, 1);
        result.slot_errors = std::span<const nn::SlotError>(&solo_linear_error_, 1);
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
    result.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
    models::attach_batch_taps(result, req.record_taps, dev_taps_, num_taps_,
                              wants_final_h_ ? dev_final_h_ : nullptr, model_.hidden);
    return result;
}

nn::BatchOut Model::step_batch(const nn::BatchRequest& req) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::step_batch: init_batch_pool not called");

    if (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
        !req.sampling.empty() && req.slots[0].slot_id == 0 && req.slots[0].draft_tokens == 0 &&
        req.slots[0].offset_rows == 0) {
        return step_solo_linear_t1(req);
    }

    Stream stream = stream_.get();
    const nn::BatchSpec bspec = batch_spec();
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
    models::patch_batch_page_updates(slots_, req, dev_block_tables_, host_page_updates_, stream);
    const StepInDev in = make_batch_step_in(plan, pending_gdn_, next_gdn_bank, rope_pos_delta_);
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
    const nn::SamplerGraphKey sk =
        sampler_.pick_graph_key(plan.effective_req, pruned_head_.ready, supports_s8tc);
    const nn::StepHeadKind head_kind = head_kind_from_sampler(sk);
    const bool overlap_ctx_proj =
        req.record_taps && num_taps_ > 0 && can_overlap_draft_ctx_proj(exec_rows);
    uint8_t step_flags = current_step_flags(true, overlap_ctx_proj);
    if (plan.use_batch_tree) step_flags |= k_step_flag_batch_tree;

    const nn::StepKey key =
        make_step_key(static_cast<uint16_t>(exec_rows), static_cast<uint16_t>(capture_slots),
                      head_kind, nn::StepKind::batch_verify, step_flags);
    const BatchStepSlots bs{
        .slots_dev = sampler_.slot_inputs_dev(),
        .bucket_slots = capture_slots,
        .slot_trees_dev = plan.use_batch_tree ? dev_batch_trees_ : nullptr,
        .slot_rope_deltas_dev = dev_step_in_->slot_rope_deltas,
    };

    const cuda::GraphOutcome replay =
        run_step_graph(key, plan.effective_req.allow_graph, &bs, &plan.effective_req);
    if (overlap_ctx_proj && drafter_ != nullptr && dev_taps_ != nullptr) {
        drafter_->note_context_preprojected(dev_taps_, exec_rows);
    }

    const float* const lp_logits =
        (head_kind == nn::StepHeadKind::dense_logits) ? dev_batch_logits_ : nullptr;
    nn::BatchOut result =
        sampler_.download_and_commit(plan.effective_req, stream, lp_logits, model_.vocab_size);
    step_io_.in_flight = false;
    if (weights_->spill_moe != nullptr && pending_spill_settle_rows_ > 0) {
        weights_->spill_moe->settle_accepted(pending_spill_settle_rows_);
        pending_spill_settle_rows_ = 0;
    }
    result.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
    models::attach_batch_taps(result, req.record_taps, dev_taps_, num_taps_,
                              wants_final_h_ ? dev_final_h_ : nullptr, model_.hidden);

    if (num_gdn_ > 0) {
        pending_gdn_.arm_or_copy_batch_gdn(
            plan.effective_req, result, plan.capture_slots, plan.exec_rows, next_gdn_bank,
            plan.use_batch_tree, k_qwen35_max_tree_nodes, gdn_conv_[0], gdn_conv_[1],
            static_cast<std::size_t>(gdn_conv_slot_stride_elems_),
            model_.gdn_conv_layer_elems() * sizeof(float), stream);
    }
    moe_tier_.refresh_stats();
    return result;
}

void Model::prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                    spec::Drafter* drafter) {
    SEPPIA_CHECK(out.size() >= reqs.size(), "qwen35::prefill: output span too small");
    if (reqs.empty()) return;
    auto run_serial = [&] {
        for (std::size_t i = 0; i < reqs.size(); ++i) out[i] = prefill_one(reqs[i], drafter);
    };
    if (reqs.size() == 1 || weights_->spill_moe != nullptr) {
        run_serial();
        return;
    }
    ensure_pool_initialized();
    PackedPrefillBatch packed{};
    const auto do_reset_slot = [&](int32_t sid) { reset_slot(sid); };
    const auto do_set_pages = [&](int32_t sid, std::span<const int32_t> pages) {
        set_slot_pages(sid, pages);
    };
    if (!try_pack_prefill_batch(reqs, out, batch_spec().packed_prefill_cap_tokens, slots_.max_slots,
                                dev_block_tables_, slots_.max_pages_per_slot, dev_batch_logits_,
                                model_.vocab_size, do_reset_slot, do_set_pages, packed)) {
        run_serial();
        return;
    }

    flush_pending_gdn_if_needed(stream_.get());
    run_prefill_chunk(packed.tokens, packed.slices, nullptr, {}, nullptr, packed.any_logits,
                      packed.any_taps, drafter);
    moe_tier_.refresh_stats();
}

}  // namespace seppia::models::qwen35
