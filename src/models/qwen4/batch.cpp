#include "models/qwen4/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) return StepHeadKind::pruned_argmax;
    if (sk.head_path == models::HeadPath::pruned_topk) return StepHeadKind::pruned_topk;
    if (sk.head_path == models::HeadPath::s8tc_q6k_topk) {
        return sk.pruned_top_k == 1 ? StepHeadKind::pruned_argmax : StepHeadKind::pruned_topk;
    }
    return StepHeadKind::dense_logits;
}

struct SparseQsaWarmupScope {
    bool& flag;
    explicit SparseQsaWarmupScope(bool& target) noexcept : flag(target) { flag = true; }
    ~SparseQsaWarmupScope() noexcept { flag = false; }
    SparseQsaWarmupScope(const SparseQsaWarmupScope&) = delete;
    SparseQsaWarmupScope& operator=(const SparseQsaWarmupScope&) = delete;
};

}  // namespace

void Qwen4Runtime::warm_batch_graphs(std::span<const int> slot_buckets,
                                     std::span<const int> verify_row_buckets,
                                     std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !state_->batch_pool_initialized) return;
    const bool fast = state_->pruned_unembed.ready ||
                      kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const bool taps = drafter_ && drafter_->has_taps();
    const auto spec = batch_spec();
    const bool trees =
        fast && spec.supports_batch_trees && drafter_ && drafter_->supports_tree_mode();
    const Stream stream = stream_.get();
    step_graphs_.prepare(vram_floor_bytes, [&] {
        const bool warm_sparse_qsa = wants_sparse_qsa(state_->max_ctx);
        for (int slots : slot_buckets) {
            if (slots < 1 || slots > state_->max_slots) continue;
            prepare_decode(*this, slots, fast, taps, 0, true);
            if (slots == 1 && state_->max_slots > 1) prepare_decode(*this, 1, fast, taps, 1, true);
            for (int rows : verify_row_buckets) {
                if (rows <= slots || rows > slots * k_max_decode_m ||
                    pick_step_row_bucket(rows, effective_vram_bytes()) > state_->batch_logits_rows) {
                    continue;
                }
                const bool tree = trees && slots >= 2 && slots <= kernels::k_max_batch_tree_slots &&
                                  rows >= slots * 4;
                prepare_verify(*this, slots, rows, fast, taps, tree, true);
            }
            if (slots == 1 && warm_sparse_qsa && !state_->kv_resident.is_active()) {
                SparseQsaWarmupScope sparse_scope(force_sparse_qsa_warmup_);
                if (state_->max_slots > 1) prepare_decode(*this, 1, fast, taps, 1, true);
                for (int rows : verify_row_buckets) {
                    if (rows <= 1 || rows > k_max_decode_m ||
                        pick_step_row_bucket(rows, effective_vram_bytes()) >
                            state_->batch_logits_rows) {
                        continue;
                    }
                    prepare_verify(*this, 1, rows, fast, taps, false, true);
                }
            }
        }
        if (!state_->has_ple || weights_->ple_uva.active()) {
            const auto warm_short_prefill = [&](int rows) {
                const int pages = math::ceil_div(rows + 1, spec.page_tokens);
                if (pages > spec.mapped_kv_pages) return;
                prepare_solo(*this, rows + 1, [&](std::span<const int32_t> tokens) {
                    std::vector<int32_t> ids(pages);
                    std::iota(ids.begin(), ids.end(), 0);
                    for (int start : {0, 1}) {
                        const auto part = start ? tokens.subspan(1) : tokens.first(1);
                        (void)prefill({.tokens = part,
                                       .start_pos = start,
                                       .record_taps = taps,
                                       .slot_id = 0,
                                       .page_ids = ids,
                                       .total_seq_tokens = rows + 1,
                                       .wants_logits = true},
                                      drafter_);
                        sync_pending_draft_prompt();
                    }
                    if (drafter_) drafter_->reset_slot(0, stream);
                });
            };
            for (int rows : k_step_row_buckets) {
                if (rows > k_short_prefill_tokens || rows > state_->batch_logits_rows ||
                    rows >= state_->max_ctx) {
                    break;
                }
                warm_short_prefill(rows);
            }
            if (warm_sparse_qsa && !state_->kv_resident.is_active() &&
                state_->batch_logits_rows >= 1 && state_->max_ctx > 1) {
                SparseQsaWarmupScope sparse_scope(force_sparse_qsa_warmup_);
                warm_short_prefill(1);
            }
        }
        if (state_->kv_resident.is_active()) return;
        const int ple_stage_cap =
            (state_->has_ple && !weights_->ple_uva.active() && state_->ple_max_stage_tokens > 0)
                ? state_->ple_max_stage_tokens
                : k_max_step_rows;
        const int solo_cap =
            verify_row_buckets.empty()
                ? std::min({state_->batch_logits_rows, state_->max_ctx, ple_stage_cap, 1})
                : std::min({state_->gdn_stash_max_rows, state_->max_ctx, ple_stage_cap,
                            k_max_step_rows});
        const auto solo = [&](int rows, StepKind mode, StepHeadKind head, bool sparse_qsa,
                              int ple_slot = 0) {
            if (rows > solo_cap) return;
            const bool overlap_ctx =
                mode != StepKind::linear_decode && can_overlap_draft_ctx_proj(rows);
            const StepGraphKey key{static_cast<uint8_t>(rows), head, mode,
                                   current_step_flags(true, sparse_qsa, overlap_ctx), 1,
                                   static_cast<uint8_t>(ple_slot)};
            const bool stash = key.uses_solo_stash(state_->kv_fmt, state_->num_full);
            if (stash && !state_->has_solo_stash(rows)) return;
            prepare_solo(*this, rows, [&](std::span<const int32_t> tokens) {
                wait_step_in_consumed();
                auto& in = *state_->step_io.in_host();
                in = {};
                in.active_rows = rows;
                in.active_slots = 1;
                in.cur_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
                in.solo_args.top_k = head == StepHeadKind::pruned_argmax ? 1 : k_graph_top_k;
                in.solo_args.top_p = 1.0f;
                std::ranges::fill(in.draft_src_idx, -1);
                fill_ple_prev_slot0(*state_, *weights_, in.ple_prev);
                if (mode != StepKind::linear_decode && rows <= k_qwen4_max_tree_nodes) {
                    in.tree_spec = kernels::make_linear_tree_spec(rows);
                    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tree_spec, &in.tree_spec,
                                               sizeof(in.tree_spec), cudaMemcpyHostToDevice, stream));
                }
                if (stash) {
                    state_->host_flush_gdn_slots_pinned[0] = {.slot_id = 0, .draft_tokens = rows - 1};
                    CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_slots,
                                               state_->host_flush_gdn_slots_pinned,
                                               sizeof(kernels::SlotInput), cudaMemcpyHostToDevice,
                                               stream));
                }
                stage_embed_if_host(tokens);
                if (state_->has_ple && !weights_->ple_uva.active()) {
                    state_->ple_prefetch.drain();
                    stage_ple_from_slot(ple_slot, 0, tokens);
                    state_->ple_ready_event[static_cast<std::size_t>(ple_slot)].wait(stream);
                }
                (void)run_step_graph(key, allow_staged_ple_graph());
            });
        };
        if (warm_sparse_qsa) {
            if (fast) {
                for (StepHeadKind head : {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
                    solo(1, StepKind::linear_decode, head, true);
                }
            }
            solo(1, StepKind::linear_decode, StepHeadKind::dense_logits, true);
        }
        if (!drafter_ || verify_row_buckets.empty()) return;
        const bool warm_ple_slot1 =
            state_->has_ple && !weights_->ple_uva.active() && allow_staged_ple_graph();
        const auto warm_solo = [&](int rows, StepKind mode, StepHeadKind head,
                                   bool with_ple_slot1 = false) {
            solo(rows, mode, head, wants_sparse_qsa(rows), 0);
            if (with_ple_slot1) solo(rows, mode, head, wants_sparse_qsa(rows), 1);
            if (warm_sparse_qsa && !wants_sparse_qsa(rows)) {
                solo(rows, mode, head, true, 0);
                if (with_ple_slot1) solo(rows, mode, head, true, 1);
            }
        };
        if (fast) {
            for (StepHeadKind head : {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
                if (drafter_->supports_tree_mode()) {
                    for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                        warm_solo(rows, StepKind::solo_drafter_mega, head, warm_ple_slot1);
                        warm_solo(rows, StepKind::solo_verify_only, head, warm_ple_slot1);
                    }
                } else {
                    const int limit = std::min(drafter_->max_tokens() + 1, k_max_decode_m);
                    for (int rows = 2; rows <= limit; ++rows) {
                        warm_solo(rows, StepKind::solo_verify_only, head);
                    }
                }
                for (int rows : k_step_row_buckets) {
                    if (rows > k_max_decode_m) {
                        warm_solo(rows, StepKind::solo_verify_only, head);
                    }
                }
            }
        }
        if (drafter_->supports_tree_mode()) {
            for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                warm_solo(rows, StepKind::solo_verify_only, StepHeadKind::dense_logits,
                          warm_ple_slot1);
            }
        } else {
            const int limit = std::min(drafter_->max_tokens() + 1, k_max_decode_m);
            for (int rows = 2; rows <= limit; ++rows) {
                warm_solo(rows, StepKind::solo_verify_only, StepHeadKind::dense_logits);
            }
        }
    });
}

BatchResult Qwen4Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen4::step_batch: init_batch_pool not called");
    sync_pending_draft_prompt();

    Stream stream = stream_.get();
    const bool use_uva_ple = state_->has_ple && weights_->ple_uva.active();
    const bool is_solo_linear_t1 =
        (!state_->kv_resident.is_active() && req.active_slots == 1 && !req.is_spec_verify() &&
         !req.slots.empty() && !req.sampling.empty() && req.slots[0].slot_id == 0 &&
         req.slots[0].draft_tokens == 0 && req.slots[0].offset_rows == 0);
    if (is_solo_linear_t1) {
        const SlotInput& slot0 = req.slots[0];
        if (state_->pending_gdn.solo_active || state_->pending_gdn.batch_active) {
            flush_pending_gdn_if_needed(stream);
        }
        wait_step_in_consumed();
        if (slot0.new_page_id >= 0 && slot0.new_logical_page >= 0 &&
            slot0.new_logical_page < state_->max_pages_per_slot) {
            record_host_slot_page(*state_, 0, slot0.new_logical_page, slot0.new_page_id);
            if (state_->dev_block_tables != nullptr) {
                state_->host_batch_tokens_pinned[0] = slot0.new_page_id;
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_block_tables + slot0.new_logical_page,
                                           state_->host_batch_tokens_pinned, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
            }
        }

        StepInDev& in = *state_->step_io.in_host();
        in = {};
        in.tokens[0] = slot0.token_id;
        in.pos[0] = static_cast<int64_t>(slot0.seq_tokens);
        in.pos[1] = static_cast<int64_t>(slot0.seq_tokens) + state_->rope_pos_delta[0];
        in.active_rows = 1;
        in.active_slots = 1;
        fill_ple_prev_slot0(*state_, *weights_, in.ple_prev);

        const std::array<int32_t, 1> tok_arr{slot0.token_id};
        stage_embed_if_host(tok_arr);
        if (state_->has_ple && !use_uva_ple) {
            SEPPIA_CHECK(1 <= state_->ple_max_stage_tokens,
                         "qwen4::step_batch: PLE staging capacity < 1");
            state_->ple_prefetch.drain();
            stage_ple_from_slot(0, 0, tok_arr);
            state_->ple_ready_event[0].wait(stream);
        }

        BatchRequest effective_req = req;
        effective_req.bucket_slots = 1;
        effective_req.verify_bucket_rows = 0;
        effective_req.total_rows = 1;

        const bool supports_s8tc_q6k =
            kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
        const SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
            effective_req, state_->pruned_unembed.ready, supports_s8tc_q6k);
        const StepHeadKind head_kind = head_kind_from_sampler(sk);
        set_l2_window_suspended(false);
        const bool paged = (slot0_block_table() != nullptr);
        const bool sparse_qsa = wants_sparse_qsa(slot0.seq_tokens + 1);
        const StepGraphKey key{1, head_kind, StepKind::linear_decode,
                               current_step_flags(paged, sparse_qsa, false), 1};
        const bool allow_graph = effective_req.allow_graph && allow_staged_ple_graph();
        if (graphs_enabled_ && !allow_graph) {
            perf::state().note("batch_graph_bypass",
                               !effective_req.allow_graph ? "disabled by request"
                                                          : "PLE staging buffer unavailable");
        }
        if (allow_graph && state_->has_ple && !use_uva_ple) {
            SEPPIA_CHECK(state_->ple_ring.active_slot() == 0,
                         "qwen4::step_batch: graphed staged PLE requires ple_active_slot == 0");
        }
        if (head_kind != StepHeadKind::pruned_argmax) {
            state_->batch_sampler.stage_request(effective_req, stream);
        }

        const model::GraphCaptureResult replay = run_step_graph(key, allow_graph, &effective_req);
        if (state_->has_ple && !use_uva_ple) {
            state_->ple_consumed_event[0].record(stream);
            state_->ple_ring.mark_dev_in_use(0);
        }

        BatchResult result{};
        if (head_kind == StepHeadKind::pruned_argmax) {
            cuda::sync_download(stream);
            state_->step_in_in_flight = false;
            const int32_t tok = (req.sampling[0].forced_token_id >= 0)
                                    ? req.sampling[0].forced_token_id
                                    : state_->step_io.out_host()->argmax_tokens[0];
            const bool valid = (tok >= 0 && tok < model_.vocab_size);
            state_->solo_linear_token = valid ? tok : 0;
            state_->solo_linear_accepted = valid ? 1 : 0;
            state_->solo_linear_error = valid ? SlotError::none : SlotError::invalid_logits;
            result.sampled_tokens = std::span<const int32_t>(&state_->solo_linear_token, 1);
            result.slot_accepted_tokens =
                std::span<const int32_t>(&state_->solo_linear_accepted, 1);
            result.slot_errors = std::span<const SlotError>(&state_->solo_linear_error, 1);
        } else {
            if (head_kind == StepHeadKind::pruned_topk) {
                state_->batch_sampler.emit_sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                                       k_graph_top_k, effective_req, stream);
            } else {
                state_->batch_sampler.emit_apply_and_sample(state_->dev_logits, model_.vocab_size,
                                                            effective_req, stream,
                                                            sk.has_modifiers);
            }
            const float* const logits_for_logprobs =
                (head_kind == StepHeadKind::dense_logits) ? state_->dev_logits : nullptr;
            result = state_->batch_sampler.download_and_commit(effective_req, stream,
                                                               logits_for_logprobs,
                                                               model_.vocab_size);
            state_->step_in_in_flight = false;
        }
        if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(1);
            state_->pending_spill_settle_rows = 0;
        }
        result.was_graph_capture = (replay.status == model::GraphReplay::captured);
        if (req.record_taps) {
            if (wants_raw_hc_ && state_->dev_hc_mid != nullptr) {
                const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
                result.verified_taps_bf16_dev =
                    reinterpret_cast<const uint16_t*>(state_->dev_hc_mid);
                result.tap_row_stride_elems = hc_count * model_.hidden;
            } else if (num_taps_ > 0 && state_->dev_taps != nullptr) {
                result.verified_taps_bf16_dev = state_->dev_taps;
                result.tap_row_stride_elems = num_taps_ * model_.hidden;
            }
        }

        const int accepted_tokens =
            !result.slot_accepted_tokens.empty() ? result.slot_accepted_tokens[0] : 0;
        if (accepted_tokens > 0) {
            if (state_->has_ple) shift_slot_ple_prev(0, tok_arr);
            state_->cur_pos = slot0.seq_tokens + accepted_tokens;
            state_->host_slot_pos[0] = state_->cur_pos;
        }
        return result;
    }

    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const uint8_t bucket_rows = pick_step_row_bucket(req_rows, effective_vram_bytes());
    const int exec_rows = static_cast<int>(bucket_rows);
    const int capture_slots = std::min(
        exec_rows, models::pick_slot_bucket(std::max(1, req.active_slots), state_->max_slots));
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= capture_slots &&
                     capture_slots >= 1 && exec_rows <= state_->batch_logits_rows,
                 "qwen4::step_batch: bucket dimensions out of range");

    const bool use_batch_tree = req.has_batch_trees() && batch_spec().supports_batch_trees &&
                                state_->dev_batch_slot_trees != nullptr &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    if (state_->pending_gdn.solo_active) {
        flush_pending_gdn_if_needed(stream);
    }
    if (state_->pending_gdn.batch_active) {
        bool can_fold = !(state_->pending_gdn.batch_has_trees && !use_batch_tree);
        for (int pi = 0; can_fold && pi < state_->pending_gdn.batch_bucket_slots; ++pi) {
            const int32_t sid =
                state_->pending_gdn.batch_slots[static_cast<std::size_t>(pi)].slot_id;
            const int32_t acc = state_->pending_gdn.batch_accepted[static_cast<std::size_t>(pi)];
            if (sid < 0 || acc <= 0) continue;
            if (use_batch_tree && acc > k_qwen4_max_tree_nodes) {
                can_fold = false;
                break;
            }
            bool found = false;
            for (int bi = 0; bi < req.active_slots; ++bi) {
                if (req.slots[static_cast<std::size_t>(bi)].slot_id == sid) {
                    found = true;
                    break;
                }
            }
            if (!found) can_fold = false;
        }
        if (can_fold && state_->pending_gdn.cur_bank == 1) {
            for (int bi = 0; can_fold && bi < req.active_slots; ++bi) {
                const int32_t sid = req.slots[static_cast<std::size_t>(bi)].slot_id;
                if (sid < 0) continue;
                bool was_present = false;
                for (int pi = 0; pi < state_->pending_gdn.batch_bucket_slots; ++pi) {
                    if (state_->pending_gdn.batch_slots[static_cast<std::size_t>(pi)].slot_id ==
                        sid) {
                        was_present = true;
                        break;
                    }
                }
                if (!was_present) can_fold = false;
            }
        }
        if (!can_fold) {
            flush_pending_gdn_if_needed(stream);
        }
    }

    const int next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
    wait_step_in_consumed();
    StepInDev& in = *state_->step_io.in_host();
    in = {};
    in.cur_gdn_bank = next_gdn_bank;
    in.active_rows = req.total_rows > 0 ? req.total_rows : exec_rows;
    in.active_slots = req.active_slots;
    if (use_batch_tree && req.dev_drafts.use_trees && req.dev_drafts.slot_trees_dev != nullptr) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
    } else if (!use_batch_tree &&
               supports_device_drafts(weights_->embed_on_host, state_->has_ple, use_uva_ple) &&
               req.dev_drafts.tokens_dev != nullptr && req.dev_drafts.stride_tokens > 0) {
        in.dev_draft_tokens = req.dev_drafts.tokens_dev;
        in.dev_draft_stride = req.dev_drafts.stride_tokens;
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
    } else {
        for (int b = 0; b < k_max_active_slots; ++b) in.draft_src_idx[b] = -1;
    }
    if (state_->pending_gdn.batch_active) {
        for (int pi = 0; pi < state_->pending_gdn.batch_bucket_slots; ++pi) {
            const kernels::SlotInput& ps =
                state_->pending_gdn.batch_slots[static_cast<std::size_t>(pi)];
            const int32_t acc = state_->pending_gdn.batch_accepted[static_cast<std::size_t>(pi)];
            if (ps.slot_id >= 0 && ps.slot_id < k_max_active_slots && acc > 0) {
                in.prev_slot_offsets[ps.slot_id] = ps.offset_rows;
                in.prev_slot_accepted[ps.slot_id] = acc;
                if (state_->pending_gdn.batch_has_trees) {
                    in.prev_slot_commits[ps.slot_id] =
                        state_->pending_gdn.batch_commits[static_cast<std::size_t>(pi)];
                } else {
                    kernels::SlotTreeCommit lin{};
                    lin.count = static_cast<int8_t>(std::min(acc, k_qwen4_max_tree_nodes));
                    for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                        lin.path[j] = static_cast<int8_t>(j);
                    }
                    in.prev_slot_commits[ps.slot_id] = lin;
                }
            }
        }
    }

    const std::size_t per_slot_gdn_bytes =
        (static_cast<std::size_t>(state_->gdn_rec_slot_stride) +
         static_cast<std::size_t>(state_->num_gdn) *
             static_cast<std::size_t>(state_->gdn_conv_slot_stride)) *
        sizeof(float);
    const bool suspend_l2 =
        state_->l2_persist_window_bytes > 0 && capture_slots > 1 &&
        static_cast<std::size_t>(capture_slots) * per_slot_gdn_bytes * 10u >
            cfg_.facts.l2_bytes * 9u;
    set_l2_window_suspended(suspend_l2);

    state_->batch_sampler.stage_request(effective_req, stream);

    std::memset(state_->host_batch_tokens_pinned, 0,
                static_cast<std::size_t>(exec_rows) * sizeof(int32_t));
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        if (slot_input.slot_id < 0) continue;
        if (slot_input.slot_id < k_max_active_slots) {
            in.slot_rope_deltas[slot_input.slot_id] =
                state_->rope_pos_delta[static_cast<std::size_t>(slot_input.slot_id)];
        }
        state_->host_batch_tokens_pinned[slot_input.offset_rows] = slot_input.token_id;
        const int draft_base = slot_input.offset_rows - slot_idx;
        if (use_batch_tree && !req.slot_trees.empty() &&
            slot_idx < static_cast<int>(req.slot_trees.size())) {
            const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
            const int n_nodes = std::min(ts.num_nodes, 1 + slot_input.draft_tokens);
            for (int j = 1; j < n_nodes; ++j) {
                state_->host_batch_tokens_pinned[slot_input.offset_rows + j] = ts.tokens[j];
            }
        } else if (!req.draft_token_ids.empty()) {
            for (int draft_idx = 0; draft_idx < slot_input.draft_tokens; ++draft_idx) {
                if (draft_base + draft_idx < static_cast<int>(req.draft_token_ids.size())) {
                    state_->host_batch_tokens_pinned[slot_input.offset_rows + 1 + draft_idx] =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + draft_idx)];
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                               static_cast<std::size_t>(exec_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    if (use_batch_tree && (!req.slot_trees.empty() || !req.dev_drafts.use_trees)) {
        for (int slot_idx = 0; slot_idx < capture_slots; ++slot_idx) {
            if (slot_idx < req.active_slots &&
                slot_idx < static_cast<int>(req.slot_trees.size())) {
                kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
                ts.tokens[0] = req.slots[static_cast<std::size_t>(slot_idx)].token_id;
                state_->host_batch_slot_trees_pinned[slot_idx] = ts;
            } else if (slot_idx < req.active_slots) {
                const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
                kernels::TreeSpec ts = kernels::make_linear_tree_spec(
                    std::min(1 + std::max(0, si.draft_tokens), k_qwen4_max_tree_nodes));
                ts.tokens[0] = si.token_id;
                const int draft_base = si.offset_rows - slot_idx;
                for (int j = 1; j < ts.num_nodes; ++j) {
                    if (draft_base + j - 1 < static_cast<int>(req.draft_token_ids.size())) {
                        ts.tokens[j] =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + j - 1)];
                    }
                }
                state_->host_batch_slot_trees_pinned[slot_idx] = ts;
            } else {
                state_->host_batch_slot_trees_pinned[slot_idx] = kernels::make_linear_tree_spec(1);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_batch_slot_trees, state_->host_batch_slot_trees_pinned,
            static_cast<std::size_t>(capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, stream));
    }

    if (weights_->embed_on_host && state_->dev_batch_embed_stage != nullptr) {
        const std::size_t embed_row_bytes =
            static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        const auto* embed_base = static_cast<const std::byte*>(weights_->embed.data);
        if (state_->host_batch_embed_stage_pinned != nullptr) {
            auto* stage_dst = reinterpret_cast<std::byte*>(state_->host_batch_embed_stage_pinned);
            for (int row = 0; row < exec_rows; ++row) {
                const int32_t token_id = std::clamp(state_->host_batch_tokens_pinned[row], 0,
                                                    model_.vocab_size - 1);
                std::memcpy(stage_dst + static_cast<std::size_t>(row) * embed_row_bytes,
                            embed_base + static_cast<std::size_t>(token_id) * embed_row_bytes,
                            embed_row_bytes);
            }
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_batch_embed_stage, state_->host_batch_embed_stage_pinned,
                static_cast<std::size_t>(exec_rows) * embed_row_bytes, cudaMemcpyHostToDevice,
                stream));
        } else {
            for (int row = 0; row < exec_rows; ++row) {
                const int32_t token_id = std::clamp(state_->host_batch_tokens_pinned[row], 0,
                                                    model_.vocab_size - 1);
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->dev_batch_embed_stage + static_cast<std::size_t>(row) * model_.hidden,
                    embed_base + static_cast<std::size_t>(token_id) * embed_row_bytes,
                    embed_row_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
    }

    if (use_uva_ple) {
        const int prev_token_count = ple_prev_count(*weights_);
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
            if (slot_input.slot_id < 0) continue;
            int32_t* dst = state_->host_slot_ple_prev_pinned +
                           static_cast<std::size_t>(slot_input.slot_id) * k_max_ple_ngram;
            const auto& src =
                state_->host_slot_ple_prev[static_cast<std::size_t>(slot_input.slot_id)];
            for (int i = 0; i < prev_token_count; ++i) dst[i] = src[static_cast<std::size_t>(i)];
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_slot_ple_prev, state_->host_slot_ple_prev_pinned,
            static_cast<std::size_t>(state_->max_slots) * k_max_ple_ngram * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
    } else if (state_->has_ple) {
        SEPPIA_CHECK(exec_rows <= state_->ple_max_stage_tokens,
                     "qwen4::step_batch: batch exec_rows exceeds PLE staging capacity");
        state_->ple_prefetch.drain();
        const PleParams& pp = weights_->ple_table.params();
        const int prev_token_count = std::min(k_max_ple_ngram - 1, std::max(0, pp.ngram_size - 1));
        const std::size_t row_id_count =
            static_cast<std::size_t>(exec_rows) * static_cast<std::size_t>(pp.n_heads);
        if (state_->batch_ple_row_ids.size() < row_id_count) {
            state_->batch_ple_row_ids.resize(row_id_count);
        }
        std::span<int32_t> row_ids(state_->batch_ple_row_ids.data(), row_id_count);
        std::fill(row_ids.begin(), row_ids.end(), 0);
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
            if (slot_input.slot_id < 0) continue;
            const int slot_rows = 1 + slot_input.draft_tokens;
            const auto& prev =
                state_->host_slot_ple_prev[static_cast<std::size_t>(slot_input.slot_id)];
            hash_tokens(
                pp,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + slot_input.offset_rows,
                                         static_cast<std::size_t>(slot_rows)),
                std::span<const int32_t>(prev.data(), static_cast<std::size_t>(prev_token_count)),
                std::span<int32_t>(
                    row_ids.data() + static_cast<std::size_t>(slot_input.offset_rows) * pp.n_heads,
                    static_cast<std::size_t>(slot_rows) * pp.n_heads));
        }
        stage_ple_rows_deduped(0, row_ids, exec_rows, stream);
    }

    const bool supports_s8tc_q6k =
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, exec_rows, 1);
    const SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
        effective_req, state_->pruned_unembed.ready, supports_s8tc_q6k);
    const StepHeadKind head_kind = head_kind_from_sampler(sk);
    int max_kv_tokens = 0;
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        if (slot_input.slot_id < 0) continue;
        max_kv_tokens =
            std::max(max_kv_tokens, slot_input.seq_tokens + 1 + slot_input.draft_tokens);
    }
    const bool sparse_qsa = wants_sparse_qsa(max_kv_tokens);
    const bool overlap_ctx_proj =
        req.record_taps && can_overlap_draft_ctx_proj(exec_rows);
    uint8_t step_flags = current_step_flags(true, sparse_qsa, overlap_ctx_proj);
    if (use_batch_tree) step_flags |= k_step_flag_batch_tree;
    const StepGraphKey key{bucket_rows, head_kind, StepKind::batch_verify, step_flags,
                           static_cast<uint8_t>(capture_slots)};
    const bool allow_graph = effective_req.allow_graph && allow_staged_ple_graph();
    if (graphs_enabled_ && !allow_graph) {
        perf::state().note("batch_graph_bypass",
                           !effective_req.allow_graph ? "disabled by request"
                                                      : "PLE staging buffer unavailable");
    }
    if (allow_graph && state_->has_ple && !use_uva_ple) {
        SEPPIA_CHECK(state_->ple_ring.active_slot() == 0,
                     "qwen4::step_batch: graphed staged PLE requires ple_active_slot == 0");
    }

    const model::GraphCaptureResult replay = run_step_graph(key, allow_graph, &effective_req);
    if (state_->has_ple && !use_uva_ple) {
        state_->ple_consumed_event[0].record(stream);
        state_->ple_ring.mark_dev_in_use(0);
    }
    if (overlap_ctx_proj && drafter_ != nullptr && state_->dev_batch_taps != nullptr) {
        drafter_->note_context_preprojected(state_->dev_batch_taps, exec_rows);
    }

    const float* const logits_for_logprobs =
        (head_kind == StepHeadKind::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult result = state_->batch_sampler.download_and_commit(
        effective_req, stream, logits_for_logprobs, model_.vocab_size);
    state_->step_in_in_flight = false;
    if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
        weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
        state_->pending_spill_settle_rows = 0;
    }
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (req.record_taps) {
        if (wants_raw_hc_ && exec_rows <= k_max_step_rows && state_->dev_hc_mid != nullptr) {
            const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_hc_mid);
            result.tap_row_stride_elems = hc_count * model_.hidden;
        } else if (num_taps_ > 0 && state_->dev_batch_taps != nullptr) {
            result.verified_taps_bf16_dev = state_->dev_batch_taps;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        }
    }

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        record_host_slot_page(*state_, slot_input.slot_id, slot_input.new_logical_page,
                              slot_input.new_page_id);
    }

    if (state_->num_gdn > 0) {
        PendingGdnState next_pending{};
        next_pending.cur_bank = next_gdn_bank;
        next_pending.batch_has_trees = use_batch_tree;
        next_pending.batch_bucket_slots = capture_slots;
        next_pending.batch_active_count = req.active_slots;
        next_pending.head_map = first_gdn_head_map(*weights_);
        bool any_accepted = false;
        for (int b = 0; b < capture_slots; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            if (b < req.active_slots) {
                next_pending.batch_slots[bu] = req.slots[bu];
                const int32_t acc =
                    b < static_cast<int>(result.slot_accepted_tokens.size())
                        ? result.slot_accepted_tokens[bu]
                        : 0;
                next_pending.batch_accepted[bu] = acc;
                if (use_batch_tree && b < static_cast<int>(result.slot_tree_commits.size())) {
                    next_pending.batch_commits[bu] = result.slot_tree_commits[bu];
                } else {
                    kernels::SlotTreeCommit lin{};
                    lin.count = static_cast<int8_t>(std::min(acc, k_qwen4_max_tree_nodes));
                    for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                        lin.path[j] = static_cast<int8_t>(j);
                    }
                    next_pending.batch_commits[bu] = lin;
                }
                if (next_pending.batch_slots[bu].slot_id >= 0 && acc > 0) any_accepted = true;
            } else {
                next_pending.batch_slots[bu] = SlotInput{};
                next_pending.batch_slots[bu].slot_id = -1;
                next_pending.batch_accepted[bu] = 0;
                next_pending.batch_commits[bu] = kernels::SlotTreeCommit{};
            }
        }
        if (any_accepted) {
            next_pending.batch_active = true;
            state_->pending_gdn = next_pending;
        } else {
            if (next_gdn_bank == 1) {
                const std::size_t conv_b =
                    static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
                for (int b = 0; b < req.active_slots; ++b) {
                    const int32_t sid = req.slots[static_cast<std::size_t>(b)].slot_id;
                    if (sid < 0) continue;
                    const std::size_t off =
                        static_cast<std::size_t>(sid) *
                        static_cast<std::size_t>(state_->gdn_conv_slot_stride);
                    for (int g = 0; g < state_->num_gdn; ++g) {
                        const auto gi = static_cast<std::size_t>(g);
                        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi] + off,
                                                   state_->gdn_conv[1][gi] + off, conv_b,
                                                   cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
            state_->pending_gdn = {};
        }
    }

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        const int accepted_tokens =
            slot_idx < static_cast<int>(result.slot_accepted_tokens.size())
                ? result.slot_accepted_tokens[static_cast<std::size_t>(slot_idx)]
                : 0;
        if (slot_input.slot_id < 0 || accepted_tokens <= 0) continue;
        if (state_->has_ple) {
            if (accepted_tokens > 1 &&
                static_cast<std::size_t>(slot_input.offset_rows + accepted_tokens - 1) <=
                    result.sampled_tokens.size()) {
                for (int j = 0; j < accepted_tokens - 1; ++j) {
                    state_->host_batch_tokens_pinned[slot_input.offset_rows + 1 + j] =
                        result.sampled_tokens[static_cast<std::size_t>(slot_input.offset_rows + j)];
                }
            }
            shift_slot_ple_prev(
                slot_input.slot_id,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + slot_input.offset_rows,
                                         static_cast<std::size_t>(accepted_tokens)));
        }
        state_->host_slot_pos[static_cast<std::size_t>(slot_input.slot_id)] =
            slot_input.seq_tokens + accepted_tokens;
    }
    if (state_->kv_resident.is_active()) state_->kv_resident.poll_stats(stream_.get());
    return result;
}

}  // namespace seppia::models::qwen4
