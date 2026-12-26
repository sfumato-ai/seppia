#include "models/qwen35/mtp.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/hybrid.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace seppia::models::qwen35 {

draft::SlotCaps MtpDrafter::slot_caps() const noexcept {
    if (slots_initialized_ && slot_pool_.initialized()) return slot_pool_.slot_caps();
    const int base_ctx = std::max(16, max_ctx_tokens_);
    const std::size_t usable =
        cuda::available_vram_above_floor(-1, rt_.runtime_config().vram_floor_bytes) +
        (slot_pool_.initialized() ? slot_pool_.pool_bytes() : std::size_t{0});
    int planned = 1;
    return plan_mtp_slot_caps(make_pool_spec(base_ctx, usable, k_mtp_max_neural_slots),
                              k_mtp_max_neural_slots, usable, planned);
}

void MtpDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    const int target = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    slots_initialized_ = true;
    const int base_ctx = std::max({16, max_ctx_tokens_, rt_.max_ctx_tokens()});
    allocate_kv_pool(base_ctx, target, stream);
}

void MtpDrafter::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                            std::size_t vram_floor_bytes) {
    (void)verify_row_cap;
    if (!graphs_enabled_ || rt_.weights().embed_on_host || slot_counts.empty()) return;
    if (!slot_pool_.initialized()) {
        init_slots(std::max(1, slot_pool_.slot_count()), 0, stream);
    }

    constexpr std::array<int, 3> k_base_buckets{2, 4, 8};
    const int steps = std::clamp(max_steps_, 1, k_max_mtp_steps);
    const int draft_vocab = active_draft_vocab();
    auto s = static_cast<cudaStream_t>(stream);
    batch_staging_.warm_batch_graphs(
        draft_graphs_, slot_counts, k_base_buckets, slot_pool_, steps, vram_floor_bytes, stream,
        [&](int exec_slots) {
            return MtpGraphKey{MtpGraphMode::batch_propose, 0, steps, draft_vocab, nullptr,
                               exec_slots, false};
        },
        [&](int exec_slots) {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_batch_propose(c, exec_slots, steps, draft_vocab, false);
        });
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count()) return;
    batch_staging_.drain_in_flight();
    if (slot_id == 0) {
        reset(stream);
        return;
    }
    slot_pool_.reset_slot(slot_id, stream);
    slot_pool_.zero_slot_kv(slot_id, stream);
}

void MtpDrafter::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count()) return;
    batch_staging_.drain_in_flight();
    if (slot_id == 0 && prefix_tokens <= 0) {
        reset(stream);
        return;
    }
    const auto& sl = slot_pool_.slot(slot_id);
    const uint16_t* prev_h =
        (prefix_tokens > 0 && sl.pending_h_pos == prefix_tokens - 1) ? sl.pending_h_bf16 : nullptr;
    slot_pool_.retain_slot_prefix(slot_id, prefix_tokens, prev_h, stream);
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_token_pos,
                              std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                              Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count() ||
        tokens.empty() || taps_bf16_dev == nullptr) {
        return;
    }
    note_prompt_slot(slot_id, tokens, taps_bf16_dev, start_token_pos, stream);
}

void MtpDrafter::observe_slots(std::span<const draft::ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
    if (slots.empty() || taps_bf16_dev == nullptr || !slot_pool_.initialized()) return;
    const int hidden = rt_.config().hidden;
    const int n_slots = slot_pool_.slot_count();
    const auto plan = batch_staging_.analyze_observe_slots(
        slots, accepted_token_ids, slot_pool_, tap_row_stride_elems, hidden,
        !rt_.weights().embed_on_host);
    if (plan.valid_slots == 0) return;

    if (plan.can_batch) {
        batch_staging_.drain_in_flight();
        for (const auto& sl : slots) {
            if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(sl.offset_rows);
            const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
            if (off + cnt <= accepted_token_ids.size()) {
                observe_tokens(accepted_token_ids.subspan(off, cnt));
            }
        }
        if (plan.total_rows == 0) {
            (void)batch_staging_.stage_observe_batch(
                slots, accepted_token_ids, taps_bf16_dev, hidden, slot_pool_, {}, image_token_id(),
                nullptr, nullptr, stream);
            return;
        }
        if (tok_stage_in_flight_) {
            cuda::sync_stage(tok_stage_done_);
            tok_stage_in_flight_ = false;
        }
        auto s = static_cast<cudaStream_t>(stream);
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        auto sc = c.scope();
        auto h_in = c.alloc<__nv_bfloat16>(plan.total_rows, hidden);
        const int active_kv_slots = batch_staging_.stage_observe_batch(
            slots, accepted_token_ids, taps_bf16_dev, hidden, slot_pool_,
            rt_.runtime_state().rope_pos_delta, image_token_id(), h_in.data, host_tok_stage_,
            stream);
        CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                   static_cast<std::size_t>(plan.total_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        tok_stage_done_.record(s);
        tok_stage_in_flight_ = true;

        emit_kv_only_slots(c, plan.total_rows, active_kv_slots, dev_tok_in_, h_in,
                           batch_staging_.device_params()->in.step_slots[0],
                           batch_staging_.device_params()->in.slot_rope_pos_offset);
        return;
    }

    if (plan.valid_slots >= 2) {
        perf::state().note("mtp_batch_observe_fallback",
                           "qwen35::mtp: observe_slots fell back to per-slot KV commit");
    }
    for (const auto& sl : slots) {
        if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(sl.offset_rows);
        const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        const int keep_acc = sl.accepted_tokens - 1;
        const uint16_t* taps_ptr =
            (tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(sl.offset_rows) * tap_row_stride_elems)
                : nullptr;
        finish_round_slot(sl.slot_id,
                          accepted_token_ids.subspan(off, static_cast<std::size_t>(keep_acc)),
                          taps_ptr, sl.start_pos, stream);
    }
}

draft::BatchProposeHandle MtpDrafter::propose_slots_begin(draft::Source source,
                                                          std::span<const draft::ProposeSlot> slots,
                                                          int verify_row_cap, Stream stream) {
    (void)verify_row_cap;
    batch_staging_.drain_in_flight();
    if (source != draft::Source::neural || slots.empty() || !slot_pool_.initialized() ||
        slot_pool_.kv_k_slab() == nullptr || slot_pool_.block_tables_dev() == nullptr) {
        return {};
    }

    if (slots.size() > k_mtp_max_batch_slots) {
        perf::state().note("mtp_batch_slot_chunk_fallback",
                           "qwen35::mtp: propose_slots_begin received > 16 slots; truncating");
    }

    const auto batch = batch_staging_.filter_slots(slots, slot_pool_, max_steps_);
    if (batch.active_count == 0 || batch.max_effective_steps <= 0) return {};

    for (int bi = 0; bi < batch.active_count; ++bi) {
        const int req_idx = batch.request_indices[static_cast<std::size_t>(bi)];
        const std::array<int32_t, 1> anchor_arr{
            slots[static_cast<std::size_t>(req_idx)].anchor_token_id};
        observe_tokens(anchor_arr);
    }
    (void)batch_staging_.stage_propose_inputs(slots, batch, slot_pool_,
                                              rt_.runtime_state().rope_pos_delta, image_token_id(),
                                              stream);

    auto s = static_cast<cudaStream_t>(stream);
    const int draft_vocab = active_draft_vocab();
    if (rt_.weights().embed_on_host) {
        perf::state().note("mtp_batch_embed_host",
                           "qwen35::mtp: embed_on_host using batched host-staged embeddings");
        const int hidden = rt_.config().hidden;
        const std::size_t rb = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
        const auto* const emb_base = static_cast<const std::byte*>(rt_.weights().embed.data);
        const int vocab = rt_.weights().embed.rows;
        const MtpBatchDeviceInputs& hin = batch_staging_.host_params()->in;
        std::array<int32_t, k_mtp_max_batch_slots> step_toks{};
        for (int bi = 0; bi < batch.exec_slots; ++bi) {
            step_toks[static_cast<std::size_t>(bi)] = hin.anchor_tokens[bi];
        }

        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        auto sc = c.scope();
        auto first_h = c.alloc<__nv_bfloat16>(batch.exec_slots, hidden);
        batch_staging_.gather_slot_hidden(slot_pool_, batch.exec_slots, hidden, first_h.data, s);
        for (int j = 0; j < batch.max_effective_steps; ++j) {
            for (int bi = 0; bi < batch.exec_slots; ++bi) {
                const int32_t tok = step_toks[static_cast<std::size_t>(bi)];
                const int32_t safe = (tok >= 0 && tok < vocab) ? tok : 0;
                CUDA_CHECK(cudaMemcpyAsync(
                    dev_embed_stage_ +
                        static_cast<std::size_t>(bi) * static_cast<std::size_t>(hidden),
                    emb_base + static_cast<std::size_t>(safe) * rb, rb, cudaMemcpyHostToDevice, s));
            }
            const nn::Tensor<const __nv_bfloat16> h_in =
                (j == 0) ? nn::Tensor<const __nv_bfloat16>(first_h)
                         : nn::Tensor<const __nv_bfloat16>{dev_h_cur_, batch.exec_slots, hidden};
            emit_step(c, batch.exec_slots, j, nullptr, dev_embed_stage_, h_in, nullptr,
                      batch_staging_.device_params()->in.step_slots[j],
                      batch_staging_.device_params()->in.slot_rope_pos_offset, draft_vocab,
                      batch.has_stochastic);
            if (j + 1 < batch.max_effective_steps) {
                batch_staging_.download_step_tokens(batch.exec_slots, j, host_tok_stage_, s);
                tok_stage_in_flight_ = false;
                for (int bi = 0; bi < batch.exec_slots; ++bi) {
                    step_toks[static_cast<std::size_t>(bi)] =
                        draft::sanitize_token_id(host_tok_stage_[bi], image_token_id());
                }
            }
        }
    } else {
        auto run_pass = [&]() {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_batch_propose(c, batch.exec_slots, batch.max_effective_steps, draft_vocab,
                               batch.has_stochastic);
        };
        if (graphs_enabled_) {
            const MtpGraphKey key{MtpGraphMode::batch_propose, 0, batch.max_effective_steps,
                                  draft_vocab, nullptr, batch.exec_slots, batch.has_stochastic};
            model::replay_or_emit(draft_graphs_, key, s, perf::state().spec_graph,
                                  "mtp_batch_graph_fallback",
                                  "qwen35::mtp: batch graph capture failed", run_pass);
        } else {
            run_pass();
        }
    }

    return batch_staging_.launch_d2h_and_build_handle(batch, stream);
}

void MtpDrafter::consume_pending_device_draft(const draft::BatchProposeHandle& handle, Stream) {
    batch_staging_.consume_device_draft(handle);
}

void MtpDrafter::propose_slots_end(const draft::BatchProposeHandle& handle,
                                   std::span<int32_t> out_tokens, std::span<float> out_confs,
                                   std::span<int32_t> out_counts, int slot_stride_tokens, Stream) {
    batch_staging_.finish_outputs(handle, out_tokens, out_confs, out_counts, slot_stride_tokens);
}

void MtpDrafter::propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                               std::span<int32_t> out_tokens, std::span<float> out_confs,
                               std::span<int32_t> out_counts, int slot_stride_tokens,
                               Stream stream) {
    static_assert(k_mtp_max_batch_slots == 64);
    MtpBatchStaging::dispatch_propose_slots(
        source, slots, out_tokens, out_confs, out_counts, slot_stride_tokens,
        "qwen35::mtp: batch slots exceeded 64; chunking",
        [&](std::span<const draft::ProposeSlot> chunk) {
            return propose_slots_begin(source, chunk, 0, stream);
        },
        [&](const draft::BatchProposeHandle& h, std::span<int32_t> tok, std::span<float> conf,
            std::span<int32_t> cnt) {
            propose_slots_end(h, tok, conf, cnt, slot_stride_tokens, stream);
        });
}

void MtpDrafter::emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                                   std::span<const int32_t> host_tokens,
                                   nn::Tensor<const __nv_bfloat16> h_in, int pos0, int rope_pos0,
                                   const int64_t* pos_dev) const {
    const int hidden = rt_.config().hidden;
    const int q_heads = rt_.config().q_heads;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const int rotary_dim = rt_.config().effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const FullAttnWeights& aw = lw.attn;

    auto sc = c.scope();
    std::optional<kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && rt_.runtime_state().q8_workspace.data() != nullptr) {
        q8_scope.emplace(rt_.runtime_state().q8_workspace.data(),
                         rt_.runtime_state().q8_workspace.bytes());
    }
    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto x = c.alloc<__nv_bfloat16>(tokens, hidden);
    emit_input_proj(c, tokens, tok_dev, host_tokens, nullptr, h_in, h);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, lw.input_norm, tokens, hidden, rt_.config().rms_norm_eps,
                                x.data, c.stream);
    }

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice =
        aw.has_fused_qkv() ? weights::slice_rows(aw.qkv, qg_dim, 2 * kv_dim) : std::nullopt;

    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (kv_slice.has_value()) {
        auto kv = c.alloc<__nv_bfloat16>(tokens, 2 * kv_dim);
        rt_.run_dense_proj(c, x, *kv_slice, kv, false);
        if (tokens == 1) {
            k = {kv.data, 1, kv_dim};
            v = {kv.data ? (kv.data + kv_dim) : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            if (!c.is_measuring()) {
                hybrid_ops::split_cols_bf16(kv.data, k.data, v.data, tokens, kv_dim, kv_dim,
                                            c.stream);
            }
        }
    } else if (aw.has_fused_qkv()) {
        auto qkv = c.alloc<__nv_bfloat16>(tokens, qg_dim + 2 * kv_dim);
        rt_.run_dense_proj(c, x, aw.qkv, qkv, false);
        auto qg_unused = c.alloc<__nv_bfloat16>(tokens, qg_dim);
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        if (!c.is_measuring()) {
            hybrid_ops::split_qkv_bf16(qkv.data, qg_unused.data, k.data, v.data, tokens, qg_dim,
                                       kv_dim, kv_dim, c.stream);
        }
    } else {
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        rt_.run_dense_proj(c, x, aw.k, k, false);
        rt_.run_dense_proj(c, x, aw.v, v, false);
    }

    if (!c.is_measuring()) {
        kernels::norm::rms_norm(k.data, aw.k_norm, tokens * kv_heads, head_dim,
                                rt_.config().rms_norm_eps, k.data, c.stream);

        kernels::rope::Args ra{};
        ra.q = k.data;
        ra.k = nullptr;
        ra.tokens = tokens;
        ra.q_heads = kv_heads;
        ra.kv_heads = 0;
        ra.pos_offset = pos_dev != nullptr ? 0 : rope_pos0;
        ra.positions = pos_dev != nullptr ? (pos_dev + 1) : nullptr;
        ra.pos_stride = 0;
        ra.params.theta = rt_.config().rope_theta;
        ra.params.head_dim = head_dim;
        ra.params.rotary_dim = rotary_dim;
        kernels::rope::apply_neox(ra, c.stream);

        kernels::attn::GqaPackKv pk{};
        pk.format = kv_fmt_;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = tokens;
        pk.pos0 = pos_dev != nullptr ? 0 : pos0;
        pk.pos_dev = pos_dev;
        pk.k_cache = slot_kv_k(slot_id);
        pk.v_cache = slot_kv_v(slot_id);
        pk.aux_cache = slot_kv_aux(slot_id);
        pk.shape = kernels::attn::GqaShape{q_heads, kv_heads, head_dim};
        kernels::attn::gqa_pack_kv(pk, c.stream);
    }
}

void MtpDrafter::emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots,
                                    const int32_t* tok_dev, nn::Tensor<const __nv_bfloat16> h_in,
                                    const kernels::SlotInput* slots_dev,
                                    const int64_t* rope_off_dev) const {
    const int hidden = rt_.config().hidden;
    const int q_heads = rt_.config().q_heads;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const int rotary_dim = rt_.config().effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const FullAttnWeights& aw = lw.attn;

    auto sc = c.scope();
    std::optional<kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && rt_.runtime_state().q8_workspace.data() != nullptr) {
        q8_scope.emplace(rt_.runtime_state().q8_workspace.data(),
                         rt_.runtime_state().q8_workspace.bytes());
    }
    auto h = c.alloc<__nv_bfloat16>(total_rows, hidden);
    auto x = c.alloc<__nv_bfloat16>(total_rows, hidden);
    emit_input_proj(c, total_rows, tok_dev, {}, nullptr, h_in, h);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, lw.input_norm, total_rows, hidden,
                                rt_.config().rms_norm_eps, x.data, c.stream);
    }

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice =
        aw.has_fused_qkv() ? weights::slice_rows(aw.qkv, qg_dim, 2 * kv_dim) : std::nullopt;

    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    int k_stride = kv_dim;
    int v_stride = kv_dim;
    if (kv_slice.has_value()) {
        auto kv = c.alloc<__nv_bfloat16>(total_rows, 2 * kv_dim);
        rt_.run_dense_proj(c, x, *kv_slice, kv, false);
        k_src = kv.data;
        v_src = kv.data ? (kv.data + kv_dim) : nullptr;
        k_stride = v_stride = 2 * kv_dim;
    } else if (aw.has_fused_qkv()) {
        auto qkv = c.alloc<__nv_bfloat16>(total_rows, qg_dim + 2 * kv_dim);
        rt_.run_dense_proj(c, x, aw.qkv, qkv, false);
        k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        k_stride = v_stride = qg_dim + 2 * kv_dim;
    } else {
        auto k = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
        auto v = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
        rt_.run_dense_proj(c, x, aw.k, k, false);
        rt_.run_dense_proj(c, x, aw.v, v, false);
        k_src = k.data;
        v_src = v.data;
    }

    if (!c.is_measuring()) {
        const hybrid_ops::QsaDirectKvStore kv_store{
            .k_cache = slot_pool_.kv_k_slab(),
            .v_cache = slot_pool_.kv_v_slab(),
            .aux_cache = slot_pool_.kv_aux_slab(),
            .kv_fmt = kv_fmt_,
            .block_tables = slot_pool_.block_tables_dev(),
            .max_pages_per_slot = slot_pool_.max_pages_per_slot(),
            .k_page_stride_bytes = slot_pool_.k_page_stride_bytes(),
            .v_page_stride_bytes = slot_pool_.v_page_stride_bytes(),
            .aux_page_stride_bytes = slot_pool_.aux_page_stride_bytes(),
        };
        hybrid_ops::qsa_qkv_prep_slots_bf16(
            nullptr, 0, k_src, k_stride, v_src, v_stride, nullptr, aw.k_norm, nullptr, nullptr,
            nullptr, slots_dev, bucket_slots, total_rows, 0, kv_heads, head_dim, rotary_dim,
            rt_.config().rms_norm_eps, rt_.config().rope_theta, true, c.stream, &kv_store, nullptr,
            rope_off_dev);
    }
}

void MtpDrafter::emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, int draft_vocab,
                                    bool stochastic) const {
    const int hidden = rt_.config().hidden;
    auto sc = c.scope();
    auto first_h = c.alloc<__nv_bfloat16>(exec_slots, hidden);
    MtpBatchParams* bp = batch_staging_.device_params();
    if (!c.is_measuring()) {
        batch_staging_.gather_slot_hidden(slot_pool_, exec_slots, hidden, first_h.data, c.stream);
    }
    for (int j = 0; j < steps; ++j) {
        const int32_t* tok_ptr =
            c.is_measuring() ? nullptr : batch_staging_.prepare_step_tokens(exec_slots, j, c.stream);
        const nn::Tensor<const __nv_bfloat16> h_in =
            (j == 0) ? nn::Tensor<const __nv_bfloat16>(first_h)
                     : nn::Tensor<const __nv_bfloat16>{dev_h_cur_, exec_slots, hidden};
        emit_step(c, exec_slots, j, tok_ptr, nullptr, h_in, nullptr, bp->in.step_slots[j],
                  bp->in.slot_rope_pos_offset, draft_vocab, stochastic);
    }
}

void MtpDrafter::run_kv_pairs_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                   const __nv_bfloat16* h_rows_dev, int abs_pos0, Stream stream) {
    const int total = static_cast<int>(tokens.size());
    if (total <= 0) return;
    const MtpSlotView& st = slot_pool_.slot(slot_id);
    const int cell0 = st.window.cell_of(abs_pos0);
    SEPPIA_CHECK(cell0 >= 0 && cell0 + total <= st.window.max_ctx,
                 "qwen35::mtp: KV pairs exceed max_ctx");
    const int hidden = rt_.config().hidden;
    const int rope_delta =
        (slot_id >= 0 && slot_id < k_max_total_slots)
            ? static_cast<int>(
                  rt_.runtime_state().rope_pos_delta[static_cast<std::size_t>(slot_id)])
            : 0;
    auto s = static_cast<cudaStream_t>(stream);

    int done = 0;
    while (done < total) {
        const int n = std::min(k_mtp_kv_chunk, total - done);
        if (tok_stage_in_flight_) {
            cuda::sync_stage(tok_stage_done_);
            tok_stage_in_flight_ = false;
        }
        for (int i = 0; i < n; ++i) {
            host_tok_stage_[i] =
                draft::sanitize_token_id(tokens[static_cast<std::size_t>(done + i)],
                                         image_token_id());
        }
        const int32_t* tok_dev = nullptr;
        if (!rt_.weights().embed_on_host) {
            CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                       static_cast<std::size_t>(n) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            tok_stage_done_.record(s);
            tok_stage_in_flight_ = true;
            tok_dev = dev_tok_in_;
        }
        const std::span<const int32_t> stage_span(host_tok_stage_, static_cast<std::size_t>(n));
        const __nv_bfloat16* h_chunk =
            h_rows_dev + static_cast<std::size_t>(done) * static_cast<std::size_t>(hidden);
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_kv_only_slot(c, slot_id, n, tok_dev, stage_span, {h_chunk, n, hidden}, cell0 + done,
                          abs_pos0 + done + rope_delta, nullptr);
        done += n;
    }
}

void MtpDrafter::note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                  const uint16_t* taps_bf16_dev, int start_token_pos,
                                  Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || taps_bf16_dev == nullptr) return;
    if (!slot_pool_.initialized()) {
        ensure_allocated(std::max({max_ctx_tokens_, rt_.max_ctx_tokens(), 16}));
    }
    if (slot_id < 0 || slot_id >= slot_pool_.slot_count()) return;
    observe_tokens(tokens);

    MtpSlotView& st = slot_pool_.slot(slot_id);
    const int skip = st.window.reanchor_for_prompt(start_token_pos, n);
    const int hidden = rt_.config().hidden;
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    auto s = static_cast<cudaStream_t>(stream);

    if (skip == 0 && start_token_pos > 0 && st.pending_h_pos == start_token_pos - 1 &&
        st.window.contains(start_token_pos - 1)) {
        const std::array<int32_t, 1> first_tok{tokens[0]};
        run_kv_pairs_slot(slot_id, first_tok, slot_pending_h(slot_id), start_token_pos - 1, stream);
    }

    const int pair_start = skip;
    const int pair_count = n - 1 - pair_start;
    if (pair_count > 0) {
        const int abs_pos0 = start_token_pos + pair_start;
        const int take = std::min(pair_count, st.window.remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs_slot(
                slot_id,
                tokens.subspan(static_cast<std::size_t>(pair_start + 1),
                               static_cast<std::size_t>(take)),
                h_rows + static_cast<std::size_t>(pair_start) * static_cast<std::size_t>(hidden),
                abs_pos0, stream);
        }
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        slot_pending_h(slot_id),
        h_rows + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(hidden), row_bytes,
        cudaMemcpyDeviceToDevice, s));
    st.pending_h_pos = start_token_pos + n - 1;
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    note_prompt_slot(0, tokens, taps_bf16_dev, start_token_pos, stream);
}

void MtpDrafter::finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                                   const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                   Stream stream) {
    if (verified_taps_bf16_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    const int keep_acc = static_cast<int>(accepted_tokens.size());
    const int cell0 = first_accepted_pos - 1;
    const int hidden = rt_.config().hidden;
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);

    if (keep_acc > 0) {
        commit_verified_kv_slot(slot_id, accepted_tokens, verified_taps_bf16_dev, cell0, stream);
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        slot_pending_h(slot_id),
        h_rows + static_cast<std::size_t>(keep_acc) * static_cast<std::size_t>(hidden), row_bytes,
        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    slot_pool_.slot(slot_id).pending_h_pos = cell0 + keep_acc;
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    finish_round_slot(0, accepted_tokens, verified_taps_bf16_dev, first_accepted_pos, stream);
}

}  // namespace seppia::models::qwen35
