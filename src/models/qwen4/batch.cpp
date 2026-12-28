#include "models/qwen4/internal.h"

#include "core/check.h"
#include "cuda/check.h"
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

uint8_t head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) {
        return static_cast<uint8_t>(model::StepHeadKind::pruned_argmax);
    }
    if (sk.head_path == models::HeadPath::pruned_topk) {
        return static_cast<uint8_t>(model::StepHeadKind::pruned_topk);
    }
    if (sk.head_path == models::HeadPath::s8tc_q6k_topk ||
        sk.head_path == models::HeadPath::exl3_gemv_topk ||
        sk.head_path == models::HeadPath::gemv_topk) {
        return static_cast<uint8_t>(sk.pruned_top_k == 1 ? model::StepHeadKind::pruned_argmax
                                                         : model::StepHeadKind::pruned_topk);
    }
    return static_cast<uint8_t>(model::StepHeadKind::dense_logits);
}

struct SparseQsaWarmupScope {
    bool& flag;
    explicit SparseQsaWarmupScope(bool& target) noexcept : flag(target) { flag = true; }
    ~SparseQsaWarmupScope() noexcept { flag = false; }
    SparseQsaWarmupScope(const SparseQsaWarmupScope&) = delete;
    SparseQsaWarmupScope& operator=(const SparseQsaWarmupScope&) = delete;
};

void stage_batch_host_embed(const Weights& w, const ModelConfig& model, State& st, int exec_rows,
                            Stream stream) {
    if (!w.embed_on_host || st.dev_batch_embed_stage == nullptr) return;
    const std::size_t row_bytes = static_cast<std::size_t>(model.hidden) * sizeof(uint16_t);
    const auto* embed_base = static_cast<const std::byte*>(w.embed.data);
    if (st.host_batch_embed_stage_pinned != nullptr) {
        auto* dst = reinterpret_cast<std::byte*>(st.host_batch_embed_stage_pinned);
        for (int row = 0; row < exec_rows; ++row) {
            const int32_t tid =
                std::clamp(st.host_batch_tokens_pinned[row], 0, model.vocab_size - 1);
            std::memcpy(dst + static_cast<std::size_t>(row) * row_bytes,
                        embed_base + static_cast<std::size_t>(tid) * row_bytes, row_bytes);
        }
        CUDA_CHECK(cudaMemcpyAsync(st.dev_batch_embed_stage, st.host_batch_embed_stage_pinned,
                                   static_cast<std::size_t>(exec_rows) * row_bytes,
                                   cudaMemcpyHostToDevice, stream));
        return;
    }
    for (int row = 0; row < exec_rows; ++row) {
        const int32_t tid = std::clamp(st.host_batch_tokens_pinned[row], 0, model.vocab_size - 1);
        CUDA_CHECK(cudaMemcpyAsync(
            st.dev_batch_embed_stage + static_cast<std::size_t>(row) * model.hidden,
            embed_base + static_cast<std::size_t>(tid) * row_bytes, row_bytes,
            cudaMemcpyHostToDevice, stream));
    }
}

void stage_batch_tokens_and_trees(const spec::BatchStepPlan& plan, State& st, StepInDev& in,
                                  int next_gdn_bank, Stream stream) {
    const BatchRequest& req = plan.effective_req;
    in = {};
    in.cur_gdn_bank = next_gdn_bank;
    in.active_rows = req.total_rows > 0 ? req.total_rows : plan.exec_rows;
    in.active_slots = req.active_slots;
    if (plan.use_device_trees) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        std::copy_n(req.dev_drafts.slot_src_idx.data(), k_max_active_slots, in.draft_src_idx);
    } else if (plan.use_device_drafts) {
        in.dev_draft_tokens = req.dev_drafts.tokens_dev;
        in.dev_draft_stride = req.dev_drafts.stride_tokens;
        std::copy_n(req.dev_drafts.slot_src_idx.data(), k_max_active_slots, in.draft_src_idx);
    } else {
        std::ranges::fill(in.draft_src_idx, -1);
    }
    st.pending_gdn.fill_folded_batch_inputs(in.prev_slot_offsets, in.prev_slot_accepted,
                                            in.prev_slot_commits, k_qwen4_max_tree_nodes);
    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& sl = req.slots[static_cast<std::size_t>(b)];
        if (sl.slot_id >= 0 && sl.slot_id < k_max_active_slots) {
            in.slot_rope_deltas[sl.slot_id] =
                st.rope_pos_delta[static_cast<std::size_t>(sl.slot_id)];
        }
    }
    spec::stage_batch_step_inputs(
        plan, spec::BatchStepStage{
                  .sampler = &st.batch_sampler,
                  .stream = stream,
                  .host_tokens_pinned = st.host_batch_tokens_pinned,
                  .dev_tokens = st.dev_batch_tokens,
                  .host_trees_pinned = st.host_batch_slot_trees_pinned,
                  .dev_trees = st.dev_batch_slot_trees,
                  .max_tree_nodes = k_qwen4_max_tree_nodes,
              });
}

void arm_or_reset_batch_gdn(State& st, const BatchRequest& req, const BatchResult& result,
                            int capture_slots, int next_gdn_bank, bool use_batch_tree,
                            Stream stream) {
    if (st.num_gdn <= 0) return;
    std::array<kernels::SlotInput, k_max_active_slots> slots{};
    std::array<int32_t, k_max_active_slots> accepted{};
    std::array<kernels::SlotTreeCommit, k_max_active_slots> commits{};
    bool any_accepted = false;
    for (int b = 0; b < capture_slots; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        if (b < req.active_slots) {
            slots[bu] = req.slots[bu];
            const int32_t acc = b < static_cast<int>(result.slot_accepted_tokens.size())
                                    ? result.slot_accepted_tokens[bu]
                                    : 0;
            accepted[bu] = acc;
            if (use_batch_tree && b < static_cast<int>(result.slot_tree_commits.size())) {
                commits[bu] = result.slot_tree_commits[bu];
            } else {
                kernels::SlotTreeCommit lin{};
                lin.count = static_cast<int8_t>(std::min(acc, k_qwen4_max_tree_nodes));
                for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                    lin.path[j] = static_cast<int8_t>(j);
                }
                commits[bu] = lin;
            }
            if (slots[bu].slot_id >= 0 && acc > 0) any_accepted = true;
        } else {
            slots[bu].slot_id = -1;
        }
    }
    if (any_accepted) {
        const auto n = static_cast<std::size_t>(capture_slots);
        st.pending_gdn.arm_batch(next_gdn_bank, capture_slots, req.active_slots, use_batch_tree,
                                 req.total_rows, std::span<const kernels::SlotInput>(slots.data(), n),
                                 std::span<const int32_t>(accepted.data(), n),
                                 std::span<const kernels::SlotTreeCommit>(commits.data(), n));
        return;
    }
    if (next_gdn_bank == 1) {
        const std::size_t conv_b = static_cast<std::size_t>(st.gdn_conv_slot_stride) * sizeof(float);
        for (int b = 0; b < req.active_slots; ++b) {
            const int32_t sid = req.slots[static_cast<std::size_t>(b)].slot_id;
            if (sid < 0) continue;
            const std::size_t off =
                static_cast<std::size_t>(sid) * static_cast<std::size_t>(st.gdn_conv_slot_stride);
            for (int g = 0; g < st.num_gdn; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                CUDA_CHECK(cudaMemcpyAsync(st.gdn_conv[0][gi] + off, st.gdn_conv[1][gi] + off,
                                           conv_b, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
    st.pending_gdn.reset();
}

}  // namespace

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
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
    const model::WarmGraphPlan plan{
        .graphs_enabled = graphs_enabled_,
        .pool_initialized = state_->batch_pool_initialized,
        .fast_head = fast,
        .record_taps = taps,
        .supports_batch_trees = trees,
        .warm_second_slot_decode = true,
        .warm_topk_verify = true,
        .use_extended_decode_flags = true,
        .max_slots = state_->slots.max_slots,
        .max_verify_rows = state_->batch_logits_rows,
        .max_decode_m = k_max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };

    model::warm_runtime_graphs(
        *this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
            const bool warm_sparse_qsa = wants_sparse_qsa(state_->kv.max_ctx);
            const bool has_slot1 = std::ranges::find(slot_buckets, 1) != slot_buckets.end();
            if (has_slot1 && warm_sparse_qsa && !state_->kv.resident.is_active()) {
                SparseQsaWarmupScope sparse_scope(force_sparse_qsa_warmup_);
                if (state_->slots.max_slots > 1) prepare_decode(*this, 1, fast, taps, 1, true);
                for (int rows : verify_row_buckets) {
                    if (rows <= 1 || rows > k_max_decode_m ||
                        pick_step_row_bucket(rows) > state_->batch_logits_rows) {
                        continue;
                    }
                    prepare_verify(*this, 1, rows, fast, taps, false, true);
                }
            }
            if (!state_->has_ple || weights_->ple_uva.active()) {
                const auto warm_short_prefill = [&](int rows) {
                    const int pages = math::ceil_div(rows + 1, spec.page_tokens);
                    if (pages > spec.mapped_kv_pages) return;
                    prepare_solo(*this, rows + 1, [&](std::span<const int32_t> tokens) {
                        std::vector<int32_t> ids(static_cast<std::size_t>(pages));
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
                        rows >= state_->kv.max_ctx) {
                        break;
                    }
                    warm_short_prefill(rows);
                }
                if (warm_sparse_qsa && !state_->kv.resident.is_active() &&
                    state_->batch_logits_rows >= 1 && state_->kv.max_ctx > 1) {
                    SparseQsaWarmupScope sparse_scope(force_sparse_qsa_warmup_);
                    warm_short_prefill(1);
                }
            }
            if (state_->kv.resident.is_active()) return;
            const int ple_stage_cap =
                (state_->has_ple && !weights_->ple_uva.active() && state_->ple_max_stage_tokens > 0)
                    ? state_->ple_max_stage_tokens
                    : k_max_step_rows;
            const int solo_cap =
                (drafter_ == nullptr && verify_row_buckets.empty())
                    ? std::min({state_->batch_logits_rows, state_->kv.max_ctx, ple_stage_cap, 1})
                    : std::min({state_->gdn_stash_max_rows, state_->kv.max_ctx, ple_stage_cap,
                                k_max_step_rows});
            const auto solo = [&](int rows, model::StepKind mode, model::StepHeadKind head,
                                  bool sparse_qsa, int ple_slot = 0) {
                if (rows > solo_cap) return;
                const bool overlap_ctx =
                    mode != model::StepKind::linear_decode && can_overlap_draft_ctx_proj(rows);
                const model::StepKey key =
                    make_step_key(rows, static_cast<uint8_t>(head), mode,
                                  current_step_flags(true, sparse_qsa, overlap_ctx), 1,
                                  static_cast<uint8_t>(ple_slot));
                const bool stash =
                    step_key_uses_solo_stash(key, state_->kv.format, state_->kv.num_layers);
                if (stash && !state_->has_solo_stash(rows)) return;
                prepare_solo(*this, rows, [&](std::span<const int32_t> tokens) {
                    wait_step_in_consumed();
                    auto& in = *state_->step_io.in_host();
                    in = {};
                    in.active_rows = rows;
                    in.active_slots = 1;
                    in.cur_gdn_bank = state_->pending_gdn.next_bank();
                    in.solo_args.top_k =
                        head == model::StepHeadKind::pruned_argmax ? 1 : k_graph_top_k;
                    in.solo_args.top_p = 1.0f;
                    std::ranges::fill(in.draft_src_idx, -1);
                    fill_ple_prev_slot0(*state_, *weights_, in.ple_prev);
                    if (mode != model::StepKind::linear_decode && rows <= k_qwen4_max_tree_nodes) {
                        in.tree_spec = kernels::make_linear_tree_spec(rows);
                        CUDA_CHECK(cudaMemcpyAsync(state_->dev_tree_spec, &in.tree_spec,
                                                   sizeof(in.tree_spec), cudaMemcpyHostToDevice,
                                                   stream));
                    }
                    if (stash) {
                        state_->host_flush_gdn_slots_pinned[0] = {
                            .slot_id = 0, .draft_tokens = rows - 1};
                        CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_slots,
                                                   state_->host_flush_gdn_slots_pinned,
                                                   sizeof(kernels::SlotInput),
                                                   cudaMemcpyHostToDevice, stream));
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
                    for (model::StepHeadKind head :
                         {model::StepHeadKind::pruned_argmax, model::StepHeadKind::pruned_topk}) {
                        solo(1, model::StepKind::linear_decode, head, true);
                    }
                }
                solo(1, model::StepKind::linear_decode, model::StepHeadKind::dense_logits, true);
            }
            if (!drafter_) return;
            const bool warm_ple_slot1 =
                state_->has_ple && !weights_->ple_uva.active() && allow_staged_ple_graph();
            const auto warm_solo = [&](int rows, model::StepKind mode, model::StepHeadKind head,
                                       bool with_ple_slot1 = false) {
                solo(rows, mode, head, wants_sparse_qsa(rows), 0);
                if (with_ple_slot1) solo(rows, mode, head, wants_sparse_qsa(rows), 1);
                if (warm_sparse_qsa && !wants_sparse_qsa(rows)) {
                    solo(rows, mode, head, true, 0);
                    if (with_ple_slot1) solo(rows, mode, head, true, 1);
                }
            };
            const int linear_limit = std::min(drafter_->max_tokens() + 1, k_max_decode_m);
            if (fast) {
                for (model::StepHeadKind head :
                     {model::StepHeadKind::pruned_argmax, model::StepHeadKind::pruned_topk}) {
                    if (drafter_->supports_tree_mode()) {
                        for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                            warm_solo(rows, model::StepKind::solo_drafter_mega, head,
                                      warm_ple_slot1);
                            warm_solo(rows, model::StepKind::solo_verify_only, head,
                                      warm_ple_slot1);
                        }
                    }
                    for (int rows = 2; rows <= linear_limit; ++rows) {
                        warm_solo(rows, model::StepKind::solo_verify_only, head);
                    }
                    for (int rows : k_step_row_buckets) {
                        if (rows > k_max_decode_m) {
                            warm_solo(rows, model::StepKind::solo_verify_only, head);
                        }
                    }
                }
            }
            if (drafter_->supports_tree_mode()) {
                for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                    warm_solo(rows, model::StepKind::solo_verify_only,
                              model::StepHeadKind::dense_logits, warm_ple_slot1);
                }
            }
            for (int rows = 2; rows <= linear_limit; ++rows) {
                warm_solo(rows, model::StepKind::solo_verify_only,
                          model::StepHeadKind::dense_logits);
            }
        });
}

BatchResult Model::step_solo_linear_t1(const BatchRequest& req, bool use_uva_ple) {
    Stream stream = stream_.get();
    const SlotInput& slot0 = req.slots[0];
    if (state_->pending_gdn.has_pending()) flush_pending_gdn_if_needed(stream);
    wait_step_in_consumed();
    if (slot0.new_page_id >= 0 && slot0.new_logical_page >= 0 &&
        slot0.new_logical_page < state_->slots.max_pages_per_slot) {
        record_host_slot_page(*state_, 0, slot0.new_logical_page, slot0.new_page_id);
        if (state_->slots.dev_block_tables != nullptr) {
            state_->host_batch_tokens_pinned[0] = slot0.new_page_id;
            CUDA_CHECK(cudaMemcpyAsync(state_->slots.dev_block_tables + slot0.new_logical_page,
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

    spec::BatchStepPlan solo_plan{};
    solo_plan.exec_rows = 1;
    solo_plan.capture_slots = 1;
    solo_plan.effective_req = req;
    solo_plan.effective_req.bucket_slots = 1;
    solo_plan.effective_req.verify_bucket_rows = 0;
    solo_plan.effective_req.total_rows = 1;

    const bool supports_s8tc_q6k =
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
        solo_plan.effective_req, state_->pruned_unembed.ready, supports_s8tc_q6k);
    const uint8_t head_kind = head_kind_from_sampler(sk);
    set_l2_window_suspended(false);
    const model::StepKey key =
        make_step_key(1, head_kind, model::StepKind::linear_decode,
                      current_step_flags(slot0_block_table() != nullptr,
                                         wants_sparse_qsa(slot0.seq_tokens + 1), false),
                      1);
    const bool allow_graph = solo_plan.effective_req.allow_graph && allow_staged_ple_graph();
    if (graphs_enabled_ && !allow_graph) {
        perf::state().note("batch_graph_bypass",
                           !solo_plan.effective_req.allow_graph
                               ? "disabled by request"
                               : "PLE staging buffer unavailable");
    }
    if (allow_graph && state_->has_ple && !use_uva_ple) {
        SEPPIA_CHECK(state_->ple_ring.active_slot() == 0,
                     "qwen4::step_batch: graphed staged PLE requires ple_active_slot == 0");
    }
    const bool is_argmax =
        head_kind == static_cast<uint8_t>(model::StepHeadKind::pruned_argmax);
    if (!is_argmax) state_->batch_sampler.stage_request(solo_plan.effective_req, stream);

    const model::GraphCaptureResult replay =
        run_step_graph(key, allow_graph, &solo_plan.effective_req);
    if (state_->has_ple && !use_uva_ple) {
        state_->ple_consumed_event[0].record(stream);
        state_->ple_ring.mark_dev_in_use(0);
    }

    BatchResult result{};
    if (is_argmax) {
        cuda::sync_download(stream);
        state_->step_io.in_flight = false;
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
        const HeadPath fin_path =
            (head_kind == static_cast<uint8_t>(model::StepHeadKind::pruned_topk))
                ? HeadPath::pruned_topk
                : HeadPath::dense_logits;
        result = spec::finalize_batch_step(solo_plan, state_->batch_sampler, fin_path, nullptr,
                                           state_->dev_topk_ids, state_->dev_topk_vals,
                                           k_graph_top_k, state_->dev_logits, model_.vocab_size,
                                           sk.has_modifiers, nullptr, stream);
        state_->step_io.in_flight = false;
    }
    if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
        weights_->spill_moe->settle_accepted(1);
        state_->pending_spill_settle_rows = 0;
    }
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (req.record_taps) {
        if (wants_raw_hc_ && state_->dev_hc_mid != nullptr) {
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_hc_mid);
            result.tap_row_stride_elems = eff_hc_count(model_) * model_.hidden;
        } else if (num_taps_ > 0 && state_->dev_taps != nullptr) {
            result.verified_taps_bf16_dev = state_->dev_taps;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        }
    }
    if (!result.slot_accepted_tokens.empty() && result.slot_accepted_tokens[0] > 0) {
        if (state_->has_ple) shift_slot_ple_prev(0, tok_arr);
        state_->cur_pos = slot0.seq_tokens + result.slot_accepted_tokens[0];
        state_->slots.host_slot_pos[0] = state_->cur_pos;
    }
    return result;
}

void Model::stage_batch_ple(const spec::BatchStepPlan& plan,
                            std::span<const SlotInput> active_slot_span, bool use_uva_ple,
                            Stream stream) {
    if (use_uva_ple) {
        const int prev_cnt = ple_prev_count(*weights_);
        for (const SlotInput& sl : active_slot_span) {
            if (sl.slot_id < 0) continue;
            int32_t* dst = state_->host_slot_ple_prev_pinned +
                           static_cast<std::size_t>(sl.slot_id) * k_max_ple_ngram;
            const auto& src = state_->host_slot_ple_prev[static_cast<std::size_t>(sl.slot_id)];
            std::copy_n(src.data(), prev_cnt, dst);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_slot_ple_prev, state_->host_slot_ple_prev_pinned,
            static_cast<std::size_t>(state_->slots.max_slots) * k_max_ple_ngram * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
        return;
    }
    if (!state_->has_ple) return;
    SEPPIA_CHECK(plan.exec_rows <= state_->ple_max_stage_tokens,
                 "qwen4::step_batch: batch exec_rows exceeds PLE staging capacity");
    state_->ple_prefetch.drain();
    const PleParams& pp = weights_->ple_table.params();
    const int prev_cnt = ple_prev_count(*weights_);
    const std::size_t row_id_count =
        static_cast<std::size_t>(plan.exec_rows) * static_cast<std::size_t>(pp.n_heads);
    if (state_->batch_ple_row_ids.size() < row_id_count) {
        state_->batch_ple_row_ids.resize(row_id_count);
    }
    std::span<int32_t> row_ids(state_->batch_ple_row_ids.data(), row_id_count);
    std::fill(row_ids.begin(), row_ids.end(), 0);
    for (const SlotInput& sl : active_slot_span) {
        if (sl.slot_id < 0) continue;
        const int slot_rows = 1 + sl.draft_tokens;
        const auto& prev = state_->host_slot_ple_prev[static_cast<std::size_t>(sl.slot_id)];
        hash_tokens(
            pp,
            std::span<const int32_t>(state_->host_batch_tokens_pinned + sl.offset_rows,
                                     static_cast<std::size_t>(slot_rows)),
            std::span<const int32_t>(prev.data(), static_cast<std::size_t>(prev_cnt)),
            std::span<int32_t>(
                row_ids.data() + static_cast<std::size_t>(sl.offset_rows) * pp.n_heads,
                static_cast<std::size_t>(slot_rows) * pp.n_heads));
    }
    stage_ple_rows_deduped(0, row_ids, plan.exec_rows, stream);
}

void Model::advance_batch_slots(const BatchRequest& req, const BatchResult& result) {
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& sl = req.slots[static_cast<std::size_t>(slot_idx)];
        const int acc = slot_idx < static_cast<int>(result.slot_accepted_tokens.size())
                            ? result.slot_accepted_tokens[static_cast<std::size_t>(slot_idx)]
                            : 0;
        if (sl.slot_id < 0 || acc <= 0) continue;
        if (state_->has_ple) {
            if (acc > 1 &&
                static_cast<std::size_t>(sl.offset_rows + acc - 1) <= result.sampled_tokens.size()) {
                for (int j = 0; j < acc - 1; ++j) {
                    state_->host_batch_tokens_pinned[sl.offset_rows + 1 + j] =
                        result.sampled_tokens[static_cast<std::size_t>(sl.offset_rows + j)];
                }
            }
            shift_slot_ple_prev(
                sl.slot_id,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + sl.offset_rows,
                                         static_cast<std::size_t>(acc)));
        }
        state_->slots.host_slot_pos[static_cast<std::size_t>(sl.slot_id)] = sl.seq_tokens + acc;
    }
}

BatchResult Model::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen4::step_batch: init_batch_pool not called");
    sync_pending_draft_prompt();

    Stream stream = stream_.get();
    const bool use_uva_ple = state_->has_ple && weights_->ple_uva.active();
    if (!state_->kv.resident.is_active() && req.active_slots == 1 && !req.is_spec_verify() &&
        !req.slots.empty() && !req.sampling.empty() && req.slots[0].slot_id == 0 &&
        req.slots[0].draft_tokens == 0 && req.slots[0].offset_rows == 0) {
        return step_solo_linear_t1(req, use_uva_ple);
    }

    const spec::BatchStepPlan plan = spec::plan_batch_step(
        req, state_->slots.max_slots, state_->batch_logits_rows,
        batch_spec().supports_batch_trees && state_->dev_batch_slot_trees != nullptr,
        supports_device_drafts(weights_->embed_on_host, state_->has_ple, use_uva_ple),
        k_step_row_buckets);
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= plan.capture_slots &&
                     plan.capture_slots >= 1 && plan.exec_rows <= state_->batch_logits_rows,
                 "qwen4::step_batch: bucket dimensions out of range");

    const auto active_slot_span =
        req.slots.first(static_cast<std::size_t>(std::max(0, req.active_slots)));
    if (state_->pending_gdn.solo_active() ||
        (state_->pending_gdn.batch_active() &&
         !state_->pending_gdn.can_fold_batch(active_slot_span, plan.use_batch_tree,
                                             k_qwen4_max_tree_nodes))) {
        flush_pending_gdn_if_needed(stream);
    }

    const int next_gdn_bank = state_->pending_gdn.next_bank();
    wait_step_in_consumed();
    StepInDev& in = *state_->step_io.in_host();

    const std::size_t per_slot_gdn_bytes =
        (static_cast<std::size_t>(state_->gdn_rec_slot_stride) +
         static_cast<std::size_t>(state_->num_gdn) *
             static_cast<std::size_t>(state_->gdn_conv_slot_stride)) *
        sizeof(float);
    set_l2_window_suspended(state_->l2_persist.window_bytes() > 0 && plan.capture_slots > 1 &&
                            static_cast<std::size_t>(plan.capture_slots) * per_slot_gdn_bytes *
                                    10u >
                                cfg_.facts.l2_bytes * 9u);

    state_->batch_sampler.stage_request(plan.effective_req, stream);
    stage_batch_tokens_and_trees(plan, *state_, in, next_gdn_bank, stream);
    stage_batch_host_embed(*weights_, model_, *state_, plan.exec_rows, stream);
    stage_batch_ple(plan, active_slot_span, use_uva_ple, stream);

    const SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
        plan.effective_req, state_->pruned_unembed.ready,
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, plan.exec_rows, 1));
    const uint8_t head_kind = head_kind_from_sampler(sk);
    int max_kv_tokens = 0;
    for (const SlotInput& sl : active_slot_span) {
        if (sl.slot_id >= 0) {
            max_kv_tokens = std::max(max_kv_tokens, sl.seq_tokens + 1 + sl.draft_tokens);
        }
    }
    const bool overlap_ctx_proj = req.record_taps && can_overlap_draft_ctx_proj(plan.exec_rows);
    uint8_t step_flags =
        current_step_flags(true, wants_sparse_qsa(max_kv_tokens), overlap_ctx_proj);
    if (plan.use_batch_tree) step_flags |= k_step_flag_batch_tree;
    const model::StepKey key =
        make_step_key(static_cast<uint8_t>(plan.exec_rows), head_kind,
                      model::StepKind::batch_verify, step_flags, plan.capture_slots);
    const bool allow_graph = plan.effective_req.allow_graph && allow_staged_ple_graph();
    if (graphs_enabled_ && !allow_graph) {
        perf::state().note("batch_graph_bypass",
                           !plan.effective_req.allow_graph ? "disabled by request"
                                                           : "PLE staging buffer unavailable");
    }
    if (allow_graph && state_->has_ple && !use_uva_ple) {
        SEPPIA_CHECK(state_->ple_ring.active_slot() == 0,
                     "qwen4::step_batch: graphed staged PLE requires ple_active_slot == 0");
    }

    const model::GraphCaptureResult replay = run_step_graph(key, allow_graph, &plan.effective_req);
    if (state_->has_ple && !use_uva_ple) {
        state_->ple_consumed_event[0].record(stream);
        state_->ple_ring.mark_dev_in_use(0);
    }
    if (overlap_ctx_proj && drafter_ != nullptr && state_->dev_batch_taps != nullptr) {
        drafter_->note_context_preprojected(state_->dev_batch_taps, plan.exec_rows);
    }

    const float* const logits_for_logprobs =
        (head_kind == static_cast<uint8_t>(model::StepHeadKind::dense_logits))
            ? state_->dev_batch_logits
            : nullptr;
    BatchResult result = state_->batch_sampler.download_and_commit(
        plan.effective_req, stream, logits_for_logprobs, model_.vocab_size);
    state_->step_io.in_flight = false;
    if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
        weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
        state_->pending_spill_settle_rows = 0;
    }
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (req.record_taps) {
        if (wants_raw_hc_ && plan.exec_rows <= k_max_step_rows && state_->dev_hc_mid != nullptr) {
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_hc_mid);
            result.tap_row_stride_elems = eff_hc_count(model_) * model_.hidden;
        } else if (num_taps_ > 0 && state_->dev_batch_taps != nullptr) {
            result.verified_taps_bf16_dev = state_->dev_batch_taps;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        }
    }

    for (const SlotInput& sl : active_slot_span) {
        record_host_slot_page(*state_, sl.slot_id, sl.new_logical_page, sl.new_page_id);
    }
    arm_or_reset_batch_gdn(*state_, req, result, plan.capture_slots, next_gdn_bank,
                           plan.use_batch_tree, stream);
    advance_batch_slots(req, result);
    if (state_->kv.resident.is_active()) state_->kv.resident.poll_stats(stream_.get());
    return result;
}

}  // namespace seppia::models::qwen4
