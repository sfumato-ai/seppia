#include "models/nemochonk/mtp.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "models/common/hybrid.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::models::nemochonk {

MtpDrafter::BatchHeads MtpDrafter::select_batch_heads(int steps, bool greedy, bool sparse,
                                                      bool allow_128k_escalation, Stream stream) {
    BatchHeads bh{};
    bh.use_pruned_d0 = greedy && rt_.state().pruned_unembed.ready;
    bh.use_pruned_d1 = bh.use_pruned_d0;
    bh.flags = sparse ? static_cast<uint16_t>(k_step_mtp_sparse) : uint16_t{0};
    if (bh.use_pruned_d0) {
        if (steps > 1) {
            const bool use_128k = allow_128k_escalation && shortlist_escalated_128k_;
            bh.flags |= use_128k ? static_cast<uint16_t>(k_step_mtp_shortlist_128k)
                                 : static_cast<uint16_t>(k_step_mtp_shortlist_narrow);
        }
        return bh;
    }

    const weights::Dense& draft_head = ensure_draft_lm_head(stream);
    if (!bh.use_pruned_d0) {
        bh.d0 = &draft_head;
        if (draft_head.format == weights::DenseFormat::q4_0) {
            bh.flags |= static_cast<uint16_t>(k_step_mtp_q4_head);
        }
        if (draft_head.rows < rt_.config().vocab_size) {
            bh.flags |= static_cast<uint16_t>(k_step_mtp_shortlist_128k);
        }
    }
    if (steps > 1) {
        if (draft_lm_head_64k_.data != nullptr) {
            const bool use_128k = allow_128k_escalation && shortlist_escalated_128k_;
            bh.d1 = use_128k ? &draft_lm_head_128k_ : &draft_lm_head_64k_;
            bh.use_pruned_d1 = false;
            if (bh.d1->format == weights::DenseFormat::q4_0) {
                bh.flags |= static_cast<uint16_t>(k_step_mtp_q4_head);
            }
            bh.flags |= use_128k ? static_cast<uint16_t>(k_step_mtp_shortlist_128k)
                                 : static_cast<uint16_t>(k_step_mtp_shortlist_narrow);
        } else if (!bh.use_pruned_d1) {
            bh.d1 = &draft_head;
            if (draft_head.format == weights::DenseFormat::q4_0) {
                bh.flags |= static_cast<uint16_t>(k_step_mtp_q4_head);
            }
        }
    }
    return bh;
}

draft::SlotCaps MtpDrafter::slot_caps() const noexcept {
    if (slots_initialized_ && slot_pool_.initialized()) return slot_pool_.slot_caps();
    const std::size_t usable =
        cuda::available_vram_above_floor(-1, rt_.runtime_cfg().vram_floor_bytes);
    int planned = 1;
    const std::size_t total_usable =
        usable + (slot_pool_.initialized() ? slot_pool_.pool_bytes() : std::size_t{0});
    return plan_mtp_slot_caps(
        make_pool_spec(std::max(max_ctx_, 64), total_usable, k_mtp_max_neural_slots),
        k_mtp_max_neural_slots, total_usable, planned);
}

void MtpDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    batch_staging_.drain_in_flight();
    batch_graphs_.clear(stream);
    rt_.invalidate_step_graphs();

    const int target = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    const std::size_t live_usable =
        cuda::available_vram_above_floor(-1, rt_.runtime_cfg().vram_floor_bytes);
    const std::size_t usable =
        live_usable + (slot_pool_.initialized() ? slot_pool_.pool_bytes() : std::size_t{0});
    MtpSlotPoolSpec spec = make_pool_spec(std::max(max_ctx_, 64), usable, target);
    spec.min_slots = target;
    slot_pool_.init(spec, target, usable, stream);
    slots_initialized_ = true;
    max_ctx_ = spec.slot0_ctx_tokens;
    bind_slot0_pointers();
    allocate_batch_scratch();

    kv_pos_ = 0;
    ctx_tokens_.clear();
    has_last_h_ = false;
    has_checkpoint_ = false;
    last_propose_kv_pos_ = -1;
}

void MtpDrafter::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                            std::size_t vram_floor_bytes) {
    (void)verify_row_cap;
    if (!rt_.graphs_enabled() || rt_.weights().embed_on_host || slot_counts.empty()) return;
    if (!slot_pool_.initialized() || slot_pool_.slot_count() <= 1 ||
        batch_scratch_arena_.capacity_bytes() == 0) {
        return;
    }

    constexpr std::array<int, 2> k_base_buckets{2, 4};
    const int steps = std::clamp(active_steps_, 1, MtpBatchStaging::k_max_steps);
    const BatchHeads bh = select_batch_heads(steps, true, false, false, stream);
    auto s = static_cast<cudaStream_t>(stream);
    const bool use_spill =
        (rt_.weights().spill_moe != nullptr && weights_->moe.spill_index >= 0);
    struct SpillWarmGuard {
        SpillMoe* spill = nullptr;
        ~SpillWarmGuard() noexcept {
            if (spill != nullptr) {
                try {
                    spill->settle_accepted(0);
                } catch (...) {
                }
            }
        }
    } spill_guard{use_spill ? rt_.weights().spill_moe.get() : nullptr};
    if (use_spill) {
        rt_.weights().spill_moe->begin_window(s);
    }
    batch_staging_.warm_batch_graphs(
        batch_graphs_, slot_counts, k_base_buckets, slot_pool_, steps, vram_floor_bytes, stream,
        [&](int exec_slots) {
            return MtpGraphKey{MtpGraphMode::batch_propose, 0, steps, 0, nullptr, exec_slots, false,
                               bh.flags, 0};
        },
        [&](int exec_slots) {
            nn::Ctx c =
                nn::Ctx::over(batch_scratch_arena_.data(), batch_scratch_arena_.capacity_bytes(), s);
            emit_batch_propose(c, exec_slots, steps, false, 0, false, bh.use_pruned_d0,
                               bh.use_pruned_d1, bh.d0, bh.d1);
        });
}

void MtpDrafter::reset(Stream stream) {
    batch_staging_.drain_in_flight();
    kv_pos_ = 0;
    ctx_tokens_.clear();
    has_last_h_ = false;
    has_checkpoint_ = false;
    last_propose_kv_pos_ = -1;
    shortlist_high_mask_ = 0;
    shortlist_obs_ = 0;
    shortlist_win_pos_ = 0;
    shortlist_escalated_128k_ = false;
    last_step_prob_count_ = 0;
    last_draft_step_ms_ = 0.0;
    if (slot_pool_.initialized()) {
        slot_pool_.reset_slot(0, stream);
        slot_pool_.zero_slot_kv(0, stream);
    }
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
    const State& st = rt_.state();
    const uint16_t* prev_h = nullptr;
    if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < st.prev_chunk_last_pos.size() &&
        st.prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] == prefix_tokens - 1 &&
        st.prev_chunk_last_h != nullptr) {
        prev_h = reinterpret_cast<const uint16_t*>(
            st.prev_chunk_last_h +
            static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(rt_.config().hidden));
    }
    if (slot_id == 0) {
        last_propose_kv_pos_ = -1;
        if (prefix_tokens <= 0) {
            reset(stream);
            return;
        }
        if (static_cast<int>(ctx_tokens_.size()) > prefix_tokens) {
            ctx_tokens_.resize(static_cast<std::size_t>(prefix_tokens));
        }
        kv_pos_ = std::max(0, prefix_tokens - 1);
        slot_pool_.retain_slot_prefix(0, prefix_tokens, prev_h, stream);
        has_last_h_ = (slot_pool_.slot(0).pending_h_pos == prefix_tokens - 1);
        return;
    }
    slot_pool_.retain_slot_prefix(slot_id, prefix_tokens, prev_h, stream);
}

void MtpDrafter::note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                  const uint16_t* taps_bf16_dev, int start_token_pos,
                                  Stream stream) {
    if (slot_id == 0) {
        note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
        return;
    }
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || taps_bf16_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    observe_shortlist_tokens(tokens);

    MtpSlotView& sv = slot_pool_.slot(slot_id);
    const int skip = sv.window.reanchor_for_prompt(start_token_pos, n);
    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);
    auto* pending_dst = reinterpret_cast<__nv_bfloat16*>(sv.pending_h_bf16);

    if (skip == 0 && start_token_pos > 0 && sv.pending_h_pos == start_token_pos - 1 &&
        sv.window.contains(start_token_pos - 1)) {
        const int32_t t0 = tokens[0];
        upload_step_tokens(std::span<const int32_t>(&t0, 1), stream);
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, std::span<const int32_t>(&t0, 1),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1, m.hidden});
        }
        feed_pairs_slot(slot_id, dev_step_tok_, pending_dst, 1,
                        sv.window.cell_of(start_token_pos - 1), false, stream);
    }

    const int pair_start = skip;
    const int pair_count = n - 1 - pair_start;
    if (pair_count > 0) {
        const int abs_pos0 = start_token_pos + pair_start;
        const int take = std::min(pair_count, sv.window.remaining_from(abs_pos0));
        if (take > 0) {
            ensure_prompt_tok_cap(take);
            CUDA_CHECK(cudaMemcpyAsync(
                dev_prompt_toks_, tokens.data() + pair_start + 1,
                static_cast<std::size_t>(take) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            const __nv_bfloat16* h_src =
                h_ptr + static_cast<std::size_t>(pair_start) * static_cast<std::size_t>(m.hidden);
            if (rt_.weights().embed_on_host) {
                const int chunk_cap = std::min(take, k_max_step_rows);
                for (int off = 0; off < take; off += chunk_cap) {
                    const int cur = std::min(chunk_cap, take - off);
                    nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                               rt_.state().decode_scratch.capacity_bytes(), stream);
                    nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                        .forward_host(
                            ec,
                            tokens.subspan(static_cast<std::size_t>(pair_start + 1 + off),
                                           static_cast<std::size_t>(cur)),
                            nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, cur, m.hidden});
                    feed_pairs_slot(
                        slot_id, dev_prompt_toks_ + off,
                        h_src + static_cast<std::size_t>(off) * static_cast<std::size_t>(m.hidden),
                        cur, sv.window.cell_of(abs_pos0 + off), cur > k_max_decode_m, stream);
                }
            } else {
                feed_pairs_slot(slot_id, dev_prompt_toks_, h_src, take, sv.window.cell_of(abs_pos0),
                                take > k_max_decode_m, stream);
            }
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(
        pending_dst,
        h_ptr + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    sv.pending_h_pos = start_token_pos + n - 1;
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
    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);
    MtpSlotView& sv = slot_pool_.slot(slot_id);
    auto* pending_dst = reinterpret_cast<__nv_bfloat16*>(sv.pending_h_bf16);

    if (keep_acc > 0) {
        observe_shortlist_tokens(accepted_tokens);
        const int take = std::min(keep_acc, sv.window.remaining_from(cell0));
        if (take > 0) {
            upload_step_tokens(accepted_tokens.subspan(0, static_cast<std::size_t>(take)), stream);
            if (rt_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(ec, accepted_tokens.subspan(0, static_cast<std::size_t>(take)),
                                  nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, take,
                                                            m.hidden});
            }
            feed_pairs_slot(slot_id, dev_step_tok_, h_ptr, take, sv.window.cell_of(cell0), false,
                            stream);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(
        pending_dst,
        h_ptr + static_cast<std::size_t>(keep_acc) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    sv.pending_h_pos = cell0 + keep_acc;
    if (slot_id == 0) {
        kv_pos_ = cell0 + keep_acc;
        has_last_h_ = true;
        last_propose_kv_pos_ = -1;
    }
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count() ||
        tokens.empty()) {
        return;
    }
    note_prompt_slot(slot_id, tokens, taps_bf16_dev, start_pos, stream);
}

void MtpDrafter::observe_slots(std::span<const draft::ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
    if (slots.empty() || taps_bf16_dev == nullptr || !slot_pool_.initialized()) return;
    const int dim = rt_.config().hidden;
    const int n_slots = slot_pool_.slot_count();
    const int idx_d = weights_->cfg.dsa_head_dim > 0 ? weights_->cfg.dsa_head_dim
                                                     : rt_.config().indexer_head_dim;
    const bool extra_can_batch = !rt_.weights().embed_on_host && (weights_->cfg.n_layers == 1) &&
                                 (batch_scratch_arena_.capacity_bytes() > 0) &&
                                 (!weights_->has_indexer || idx_d == kernels::attn::k_qsa_head_dim);
    const auto plan = batch_staging_.analyze_observe_slots(
        slots, accepted_token_ids, slot_pool_, tap_row_stride_elems, dim, extra_can_batch);
    if (plan.valid_slots == 0) return;

    if (plan.can_batch) {
        batch_staging_.drain_in_flight();
        for (const auto& sl : slots) {
            if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(sl.offset_rows);
            const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
            if (off + cnt <= accepted_token_ids.size()) {
                observe_shortlist_tokens(accepted_token_ids.subspan(off, cnt));
            }
        }
        bool touched_slot0 = false;
        auto sync_slot0 = [&]() {
            if (touched_slot0) {
                kv_pos_ = slot_pool_.slot(0).pending_h_pos;
                has_last_h_ = true;
                last_propose_kv_pos_ = -1;
            }
        };
        if (plan.total_rows == 0) {
            (void)batch_staging_.stage_observe_batch(
                slots, accepted_token_ids, taps_bf16_dev, dim, slot_pool_, {}, -1, nullptr, nullptr,
                stream, &touched_slot0);
            sync_slot0();
            return;
        }
        if (batch_tok_in_flight_) {
            cuda::sync_stage(batch_tok_done_);
            batch_tok_in_flight_ = false;
        }
        auto s = static_cast<cudaStream_t>(stream);
        nn::Ctx c =
            nn::Ctx::over(batch_scratch_arena_.data(), batch_scratch_arena_.capacity_bytes(), s);
        auto sc = c.scope();
        auto h_in = c.alloc<__nv_bfloat16>(plan.total_rows, dim);
        const int active_kv_slots = batch_staging_.stage_observe_batch(
            slots, accepted_token_ids, taps_bf16_dev, dim, slot_pool_, {}, -1, h_in.data,
            host_batch_tok_stage_, stream, &touched_slot0);
        sync_slot0();
        ensure_prompt_tok_cap(plan.total_rows);
        CUDA_CHECK(cudaMemcpyAsync(dev_prompt_toks_, host_batch_tok_stage_,
                                   static_cast<std::size_t>(plan.total_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        batch_tok_done_.record(s);
        batch_tok_in_flight_ = true;

        emit_batch_step(c, plan.total_rows, active_kv_slots, 0, dev_prompt_toks_, nullptr,
                        h_in.data, batch_staging_.device_params()->in.step_slots[0], true, false, 0,
                        nullptr, false, false, nullptr);
        return;
    }

    if (plan.valid_slots >= 2) {
        perf::state().note("mtp_batch_observe_fallback",
                           "nemochonk::mtp: observe_slots fell back to per-slot KV commit");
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
    if (source != draft::Source::neural || slots.empty() || active_steps_ <= 0 ||
        !slot_pool_.initialized() || slot_pool_.kv_k_slab() == nullptr ||
        slot_pool_.block_tables_dev() == nullptr) {
        return {};
    }
    if (batch_scratch_arena_.capacity_bytes() == 0) {
        allocate_batch_scratch();
    }

    if (slots.size() > k_mtp_max_batch_slots) {
        perf::state().note("mtp_batch_slot_chunk_fallback",
                           "nemochonk::mtp: propose_slots_begin received > 16 slots; truncating");
    }

    const auto batch = batch_staging_.filter_slots(slots, slot_pool_, active_steps_);
    if (batch.active_count == 0 || batch.max_effective_steps <= 0) return {};

    for (int bi = 0; bi < batch.active_count; ++bi) {
        const int req_idx = batch.request_indices[static_cast<std::size_t>(bi)];
        const std::array<int32_t, 1> anchor_arr{
            slots[static_cast<std::size_t>(req_idx)].anchor_token_id};
        observe_shortlist_tokens(anchor_arr);
    }
    const int max_end_cell =
        batch_staging_.stage_propose_inputs(slots, batch, slot_pool_, {}, -1, stream);

    const ModelConfig& m = rt_.config();
    const int idx_budget = weights_->cfg.dsa_topk > 0 ? weights_->cfg.dsa_topk : m.indexer_budget;
    const bool sparse = weights_->has_indexer && (max_end_cell > idx_budget);
    const uint8_t h_bucket = sparse ? pick_dsa_horizon_bucket(max_end_cell, max_ctx_) : 0;
    const int dsa_horizon = sparse ? dsa_horizon_from_bucket(h_bucket, max_ctx_) : 0;
    const BatchHeads bh =
        select_batch_heads(batch.max_effective_steps, !batch.has_stochastic, sparse, true, stream);

    auto s = static_cast<cudaStream_t>(stream);
    if (rt_.weights().spill_moe != nullptr && weights_->moe.spill_index >= 0) {
        rt_.weights().spill_moe->begin_window(s);
    }
    if (rt_.weights().embed_on_host) {
        perf::state().note("mtp_batch_embed_host",
                           "nemochonk::mtp: embed_on_host using batched host-staged embeddings");
        const int dim = m.hidden;
        const MtpBatchDeviceInputs& hin = batch_staging_.host_params()->in;
        std::array<int32_t, k_mtp_max_batch_slots> step_toks{};
        for (int bi = 0; bi < batch.exec_slots; ++bi) {
            step_toks[static_cast<std::size_t>(bi)] = hin.anchor_tokens[bi];
        }
        nn::Ctx c =
            nn::Ctx::over(batch_scratch_arena_.data(), batch_scratch_arena_.capacity_bytes(), s);
        auto sc = c.scope();
        auto first_h = c.alloc<__nv_bfloat16>(batch.exec_slots, dim);
        batch_staging_.gather_slot_hidden(slot_pool_, batch.exec_slots, dim, first_h.data, s);
        for (int d = 0; d < batch.max_effective_steps; ++d) {
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                c,
                std::span<const int32_t>(step_toks.data(),
                                         static_cast<std::size_t>(batch.exec_slots)),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, batch.exec_slots, dim});
            const __nv_bfloat16* h_in = (d == 0) ? first_h.data : dev_step_h_[d & 1];
            __nv_bfloat16* h_out = dev_step_h_[(d + 1) & 1];
            const bool step_pruned = (d == 0) ? bh.use_pruned_d0 : bh.use_pruned_d1;
            const weights::Dense* step_head = (d == 0) ? bh.d0 : bh.d1;
            emit_batch_step(c, batch.exec_slots, batch.exec_slots, d, nullptr,
                            rt_.state().dev_embed_stage, h_in,
                            batch_staging_.device_params()->in.step_slots[d], false, sparse,
                            dsa_horizon, h_out, batch.has_stochastic, step_pruned, step_head);
            if (d + 1 < batch.max_effective_steps) {
                batch_staging_.download_step_tokens(batch.exec_slots, d, host_batch_tok_stage_, s);
                batch_tok_in_flight_ = false;
                for (int bi = 0; bi < batch.exec_slots; ++bi) {
                    step_toks[static_cast<std::size_t>(bi)] = host_batch_tok_stage_[bi];
                }
            }
        }
    } else {
        auto run_pass = [&]() {
            nn::Ctx c =
                nn::Ctx::over(batch_scratch_arena_.data(), batch_scratch_arena_.capacity_bytes(), s);
            emit_batch_propose(c, batch.exec_slots, batch.max_effective_steps, sparse, dsa_horizon,
                               batch.has_stochastic, bh.use_pruned_d0, bh.use_pruned_d1, bh.d0,
                               bh.d1);
        };
        if (rt_.graphs_enabled()) {
            const MtpGraphKey key{MtpGraphMode::batch_propose, 0, batch.max_effective_steps, 0,
                                  nullptr, batch.exec_slots, batch.has_stochastic, bh.flags,
                                  h_bucket};
            const auto replay = model::capture_or_replay(batch_graphs_, key, s, run_pass);
            if (replay.status == model::GraphReplay::fallback) {
                perf::state().note("mtp_batch_graph_fallback",
                                   replay.error ? replay.error : "capture_fallback");
                run_pass();
            }
            model::record_graph_result(perf::state().spec_graph, replay,
                                       "nemochonk::mtp: batch graph capture failed");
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
        "nemochonk::mtp: batch slots exceeded 64; chunking",
        [&](std::span<const draft::ProposeSlot> chunk) {
            return propose_slots_begin(source, chunk, 0, stream);
        },
        [&](const draft::BatchProposeHandle& h, std::span<int32_t> tok, std::span<float> conf,
            std::span<int32_t> cnt) {
            propose_slots_end(h, tok, conf, cnt, slot_stride_tokens, stream);
        });
}

void MtpDrafter::save_checkpoint(Stream stream) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_last_h_, dev_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    ckpt_kv_pos_ = kv_pos_;
    ckpt_tokens_ = ctx_tokens_;
    ckpt_has_last_h_ = has_last_h_;
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "nemochonk::mtp::restore_checkpoint: no saved checkpoint");
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, dev_ckpt_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    kv_pos_ = ckpt_kv_pos_;
    ctx_tokens_ = ckpt_tokens_;
    has_last_h_ = ckpt_has_last_h_;
    last_propose_kv_pos_ = -1;
    if (slot_pool_.initialized()) {
        slot_pool_.slot(0).pending_h_pos = has_last_h_ ? kv_pos_ : -1;
    }
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    std::vector<ConstDeviceSpan> spans;
    slot_pool_.append_slot0_checkpoint_spans(spans);
    spans.push_back({dev_last_h_, row_bytes});
    return spans;
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    return MtpSlotPool::to_write_spans(checkpoint_read_spans());
}

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return static_cast<int>(ctx_tokens.size()) <= max_ctx_;
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    if (!can_adopt_checkpoint(ctx_tokens)) return false;
    ctx_tokens_.assign(ctx_tokens.begin(), ctx_tokens.end());
    kv_pos_ = std::max(0, static_cast<int>(ctx_tokens.size()) - 1);
    has_last_h_ = !ctx_tokens.empty();
    last_propose_kv_pos_ = -1;
    if (slot_pool_.initialized()) {
        slot_pool_.slot(0).pending_h_pos = has_last_h_ ? kv_pos_ : -1;
    }
    save_checkpoint(stream);
    return true;
}

}  // namespace seppia::models::nemochonk
