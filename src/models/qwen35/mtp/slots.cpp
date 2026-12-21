#include "models/qwen35/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "models/common/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr int k_mtp_max_neural_slots = 32;
constexpr int k_mtp_extra_slot_ctx = 4096;

}  // namespace

draft::SlotCaps MtpDrafter::slot_caps() const noexcept {
    draft::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_mtp_max_neural_slots;
    caps.max_suffix_slots = 0;
    const int eff_ctx = std::min(std::max(1, max_ctx_tokens_), k_mtp_extra_slot_ctx);
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const std::size_t per_k = kernels::attn::gqa_k_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t per_v = kernels::attn::gqa_v_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t per_aux = kernels::attn::gqa_aux_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t h_bytes = static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
    caps.neural_slot_bytes = math::align_up(per_k, k_align_bytes) +
                             math::align_up(per_v, k_align_bytes) +
                             (per_aux > 0 ? math::align_up(per_aux, k_align_bytes) : 0u) +
                             math::align_up(h_bytes, k_align_bytes);
    return caps;
}

void MtpDrafter::bind_slot_bank(int32_t slot_id) noexcept {
    if (slot_id == active_slot_ || slot_id < 0 || slot_id >= slot_count_ || slot_states_.empty()) {
        return;
    }
    if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slot_states_.size())) {
        auto& prev = slot_states_[static_cast<std::size_t>(active_slot_)];
        prev.window = window_;
        prev.pending_h_pos = pending_h_pos_;
    }
    if (slot_id == 0) {
        kv_k_ = slot0_kv_k_;
        kv_v_ = slot0_kv_v_;
        kv_aux_ = slot0_kv_aux_;
        dev_pending_h_ = slot0_pending_h_;
    } else {
        const std::size_t base = static_cast<std::size_t>(slot_id - 1) * extra_slot_stride_bytes_;
        kv_k_ = extra_slots_arena_.at(base);
        kv_v_ = extra_slots_arena_.at(base + extra_slot_v_offset_bytes_);
        kv_aux_ =
            extra_slot_has_aux_ ? extra_slots_arena_.at(base + extra_slot_aux_offset_bytes_) : nullptr;
        dev_pending_h_ = reinterpret_cast<__nv_bfloat16*>(
            extra_slots_arena_.at(base + extra_slot_pending_offset_bytes_));
    }
    const auto& next = slot_states_[static_cast<std::size_t>(slot_id)];
    window_ = next.window;
    pending_h_pos_ = next.pending_h_pos;
    active_slot_ = slot_id;
}

void MtpDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    bind_slot_bank(0);
    ensure_allocated(std::max({max_ctx_tokens_, rt_.max_ctx_tokens(), 16}));
    extra_slots_arena_ = cuda::Arena{};
    extra_slot_stride_bytes_ = 0;
    extra_slot_v_offset_bytes_ = 0;
    extra_slot_aux_offset_bytes_ = 0;
    extra_slot_pending_offset_bytes_ = 0;
    extra_slot_has_aux_ = false;
    slot_states_.clear();
    slot_count_ = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    slots_initialized_ = true;

    slot_states_.resize(static_cast<std::size_t>(slot_count_));
    slot_states_[0] = SlotState{
        .window = window_,
        .pending_h_pos = pending_h_pos_,
    };
    active_slot_ = 0;
    if (slot_count_ <= 1) return;

    slot_max_ctx_ = std::min(std::max(1, max_ctx_tokens_), k_mtp_extra_slot_ctx);
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const std::size_t per_k = kernels::attn::gqa_k_bytes(kv_fmt_, slot_max_ctx_, kv_heads, head_dim);
    const std::size_t per_v = kernels::attn::gqa_v_bytes(kv_fmt_, slot_max_ctx_, kv_heads, head_dim);
    const std::size_t per_aux =
        kernels::attn::gqa_aux_bytes(kv_fmt_, slot_max_ctx_, kv_heads, head_dim);
    const std::size_t h_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);

    Bump b = Bump::measure();
    (void)model::bump_offset(b, per_k, k_align_bytes);
    extra_slot_v_offset_bytes_ = model::bump_offset(b, per_v, k_align_bytes);
    extra_slot_has_aux_ = per_aux > 0;
    extra_slot_aux_offset_bytes_ =
        extra_slot_has_aux_ ? model::bump_offset(b, per_aux, k_align_bytes) : 0u;
    extra_slot_pending_offset_bytes_ = model::bump_offset(b, h_bytes, k_align_bytes);
    extra_slot_stride_bytes_ = b.used_bytes(k_align_bytes);

    extra_slots_arena_.resize(static_cast<std::size_t>(slot_count_ - 1) * extra_slot_stride_bytes_);
    for (int s = 1; s < slot_count_; ++s) {
        auto& st = slot_states_[static_cast<std::size_t>(s)];
        st.window.max_ctx = slot_max_ctx_;
        st.window.reset();
        st.pending_h_pos = -1;
    }
    CUDA_CHECK(cudaMemsetAsync(extra_slots_arena_.data(), 0, extra_slots_arena_.capacity_bytes(),
                               stream));
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (slot_id == 0) {
        bind_slot_bank(0);
        reset(stream);
        if (!slot_states_.empty()) {
            slot_states_[0].window = window_;
            slot_states_[0].pending_h_pos = pending_h_pos_;
        }
        return;
    }
    auto& st = slot_states_[static_cast<std::size_t>(slot_id)];
    st.window.reset();
    st.pending_h_pos = -1;
    if (active_slot_ == slot_id) {
        window_.reset();
        pending_h_pos_ = -1;
    }
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_token_pos,
                              std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                              Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty() || taps_bf16_dev == nullptr) {
        return;
    }
    const bool prev_graphs = graphs_enabled_;
    bind_slot_bank(slot_id);
    if (slot_id > 0) {
        if (prev_graphs) {
            perf::state().note("mtp_slot_eager",
                               "qwen35::mtp: non-slot-0 observe_slot runs eager outside CUDA graph");
        }
        graphs_enabled_ = false;
    }
    note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    graphs_enabled_ = prev_graphs;
    bind_slot_bank(0);
}

void MtpDrafter::observe_slots(std::span<const draft::ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
    for (const auto& s : slots) {
        if (s.slot_id < 0 || s.slot_id >= slot_count_ || s.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(s.offset_rows);
        const auto accepted_count = static_cast<std::size_t>(s.accepted_tokens);
        if (off + accepted_count > accepted_token_ids.size()) continue;
        const uint16_t* taps_ptr =
            (taps_bf16_dev != nullptr && tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(s.offset_rows) * tap_row_stride_elems)
                : nullptr;
        const bool prev_graphs = graphs_enabled_;
        bind_slot_bank(s.slot_id);
        if (s.slot_id > 0) {
            if (prev_graphs) {
                perf::state().note(
                    "mtp_slot_eager",
                    "qwen35::mtp: non-slot-0 observe_slots runs eager outside CUDA graph");
            }
            graphs_enabled_ = false;
        }
        finish_round(accepted_token_ids.subspan(off, accepted_count - 1), nullptr, taps_ptr,
                     s.start_pos, stream);
        graphs_enabled_ = prev_graphs;
        bind_slot_bank(0);
    }
}

void MtpDrafter::propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                               std::span<int32_t> out_tokens, std::span<float> out_confs,
                               std::span<int32_t> out_counts, int slot_stride_tokens,
                               Stream stream) {
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (source != draft::Source::neural || slots.empty() || slot_stride_tokens <= 0) return;

    const bool prev_graphs = graphs_enabled_;
    const int32_t prev_top_k = sampling_top_k_;
    const float prev_top_p = sampling_top_p_;
    std::vector<int32_t> tmp_toks(static_cast<std::size_t>(max_steps_), 0);

    for (std::size_t bi = 0; bi < slots.size() && bi < out_counts.size(); ++bi) {
        const auto& req = slots[bi];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        bind_slot_bank(req.slot_id);
        if (pending_h_pos_ != req.token_pos - 1) continue;
        if (req.slot_id > 0 && prev_graphs) {
            perf::state().note("mtp_slot_eager",
                               "qwen35::mtp: non-slot-0 propose_slots runs eager outside CUDA graph");
        }
        graphs_enabled_ = (req.slot_id == 0) ? prev_graphs : false;
        set_sampling(req.top_k, req.top_p);
        const uint64_t seed = req.rng_seed + req.rng_counter;
        const draft::Proposal prop =
            propose(req.anchor_token_id, req.token_pos, req.temperature, seed, stream);

        const int count = prop.host_count >= 0 ? prop.host_count : max_steps_;
        const int take =
            std::clamp(count, 0, std::min({req.max_draft_tokens, max_steps_, slot_stride_tokens}));
        if (take > 0 && prop.tokens_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(tmp_toks.data(), prop.tokens_dev,
                                       static_cast<std::size_t>(take) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            const std::size_t dst_off = bi * static_cast<std::size_t>(slot_stride_tokens);
            for (int j = 0; j < take; ++j) {
                if (dst_off + static_cast<std::size_t>(j) < out_tokens.size()) {
                    out_tokens[dst_off + static_cast<std::size_t>(j)] =
                        tmp_toks[static_cast<std::size_t>(j)];
                }
                if (dst_off + static_cast<std::size_t>(j) < out_confs.size()) {
                    out_confs[dst_off + static_cast<std::size_t>(j)] = 0.75f;
                }
            }
            out_counts[bi] = take;
        }
    }

    set_sampling(prev_top_k, prev_top_p);
    graphs_enabled_ = prev_graphs;
    bind_slot_bank(0);
}


}  // namespace seppia::models::qwen35
