#include "models/common/spill/host.h"
#include "models/common/spill/quant.h"

#include "core/check.h"
#include "core/convert.h"
#include "core/math.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::models {
namespace {

using detail::k_mxfp4_block_bytes;
using detail::k_mxfp4_qk;
constexpr int k_spin_check_stride = 256;
constexpr int k_worker_spin_us = 4000;
constexpr int k_caller_spin_us = 2000;

constexpr std::array<float, 16> k_e2m1_f32 = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

struct AlignedBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    AlignedBuffer() noexcept = default;
    explicit AlignedBuffer(std::size_t n_bytes) {
        if (n_bytes > 0) {
            ptr = os::alloc_aligned(n_bytes, 64);
            bytes = n_bytes;
        }
    }
    ~AlignedBuffer() noexcept {
        if (ptr != nullptr) os::free_aligned(ptr);
    }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), bytes(std::exchange(other.bytes, 0)) {}
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) os::free_aligned(ptr);
            ptr = std::exchange(other.ptr, nullptr);
            bytes = std::exchange(other.bytes, 0);
        }
        return *this;
    }

    template <class T>
    T* as() noexcept {
        return static_cast<T*>(ptr);
    }
    template <class T>
    const T* as() const noexcept {
        return static_cast<const T*>(ptr);
    }
};

float round_bf16_host(float x) noexcept { return bf16_to_f32(f32_to_bf16(x)); }

struct alignas(64) ExpertEpochState {
    std::atomic<int> gu_left{0};
    std::atomic<int> parts_left{0};
    std::atomic<uint8_t> ready{0};
    int expert_id = -1;
    int pair_count = 0;
    int pair_indices[k_spill_max_decode_rows]{};
    int row_indices[k_spill_max_decode_rows]{};
};

struct alignas(64) WorkerScratch {
    AlignedBuffer x_bf16_buf;
    AlignedBuffer x_f32_buf;
    AlignedBuffer x_q8_0_buf;
    AlignedBuffer x_q8_k_buf;
    AlignedBuffer temp_gu_buf;
    AlignedBuffer temp_down_buf;
    AlignedBuffer fused_acc_buf;
};

void dispatch_matvec_bf16(CpuMoeIsa isa, const uint8_t* w_base, int row_begin, int row_end,
                          int cols, const uint16_t* x_bf16, int nt, float* y_out,
                          int y_stride) noexcept {
    if (isa == CpuMoeIsa::avx512_bf16) {
        detail::mxfp4_matvec_avx512_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                         y_stride);
    } else {
        detail::mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                         y_stride);
    }
}

void dispatch_matvec_f32(CpuMoeIsa isa, const uint8_t* w_base, int row_begin, int row_end, int cols,
                         const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    if (isa == CpuMoeIsa::avx512_vnni) {
        detail::mxfp4_matvec_avx512_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out,
                                        y_stride);
    } else if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
        detail::mxfp4_matvec_avx2(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
    } else {
        detail::mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out,
                                        y_stride);
    }
}

bool prefer_bf16_act(CpuMoeIsa isa, weights::ExpertFormat fmt) noexcept {
    if (fmt == weights::ExpertFormat::mxfp4) {
        return isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::scalar;
    }
    if (fmt == weights::ExpertFormat::bf16) {
        return isa == CpuMoeIsa::avx512_bf16;
    }
    return false;
}

void quantize_row_q8_0(CpuMoeIsa isa, const float* src, int cols,
                       detail::quant::BlockQ8_0* dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::avx512_vnni) {
        detail::quant::quantize_row_q8_0_avx512(src, cols, dst);
        return;
    }
    if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
        detail::quant::quantize_row_q8_0_avx2(src, cols, dst);
        return;
    }
#else
    (void)isa;
#endif
    detail::quant::quantize_row_q8_0_scalar(src, cols, dst);
}

void quantize_row_q8_k(CpuMoeIsa isa, const float* src, int cols,
                       detail::quant::BlockQ8_K* dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::avx512_vnni) {
        detail::quant::quantize_row_q8_k_avx512(src, cols, dst);
        return;
    }
    if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
        detail::quant::quantize_row_q8_k_avx2(src, cols, dst);
        return;
    }
#else
    (void)isa;
#endif
    detail::quant::quantize_row_q8_k_scalar(src, cols, dst);
}

void fwht128_row(CpuMoeIsa isa, const float* src, const uint16_t* suh, int cols,
                 float* dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::avx512_vnni) {
        detail::quant::fwht128_row_avx512(src, suh, cols, dst);
        return;
    }
    if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
        detail::quant::fwht128_row_avx2(src, suh, cols, dst);
        return;
    }
#else
    (void)isa;
#endif
    detail::quant::fwht128_row_scalar(src, suh, cols, dst);
}

void dispatch_quant_matvec(CpuMoeIsa isa, const detail::quant::QuantMatvecArgs& args) noexcept {
    if (args.format == weights::ExpertFormat::mxfp4) {
        if (args.act.kind == detail::quant::CpuActKind::bf16) {
            dispatch_matvec_bf16(isa, args.w_data, args.row_begin, args.row_end, args.cols,
                                 args.act.bf16, args.nt, args.y_out, args.y_stride);
        } else {
            dispatch_matvec_f32(isa, args.w_data, args.row_begin, args.row_end, args.cols,
                                args.act.f32, args.nt, args.y_out, args.y_stride);
        }
        if (args.factor != 1.0f) {
            const int n_rows = args.row_end - args.row_begin;
            for (int t = 0; t < args.nt; ++t) {
                float* row = args.y_out + static_cast<std::size_t>(t) * args.y_stride;
                for (int r = 0; r < n_rows; ++r) row[r] *= args.factor;
            }
        }
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    switch (isa) {
        case CpuMoeIsa::avx512_bf16:
            detail::quant::matvec_avx512(args, true);
            return;
        case CpuMoeIsa::avx512_vnni:
            detail::quant::matvec_avx512(args, false);
            return;
        case CpuMoeIsa::avx2_vnni:
            if (detail::quant::is_int_vnni_format(args.format)) {
                detail::quant::matvec_vnni(args);
            } else {
                detail::quant::matvec_avx2(args);
            }
            return;
        case CpuMoeIsa::avx2:
            detail::quant::matvec_avx2(args);
            return;
        case CpuMoeIsa::scalar:
            detail::quant::matvec_scalar(args);
            return;
    }
#else
    (void)isa;
    detail::quant::matvec_scalar(args);
#endif
}

const uint8_t* expert_plane_at(const kernels::Expert& ex,
                               const std::array<std::size_t, k_spill_planes>& strides,
                               std::size_t plane, int expert_id) noexcept {
    const void* base = expert_plane_ptr(ex, plane);
    if (base == nullptr) return nullptr;
    return static_cast<const uint8_t*>(base) +
           static_cast<std::size_t>(expert_id) * strides[plane];
}

float expert_factor_at(const kernels::Expert& ex,
                       const std::array<std::size_t, k_spill_planes>& strides, std::size_t plane,
                       int expert_id) noexcept {
    const uint8_t* ptr = expert_plane_at(ex, strides, plane, expert_id);
    if (ptr == nullptr) return 1.0f;
    float value = 1.0f;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

void eval_up_act_row_scalar(kernels::UpActMode mode, const float* gate, const float* up, int count,
                            float swiglu_limit, float act_clamp, float* dst,
                            bool is_exl3 = false) noexcept {
    if (mode == kernels::UpActMode::nongated_sqrelu_tanh) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(
                eval_up_act_host(mode, gate[c], 0.0f, swiglu_limit, act_clamp, is_exl3));
        }
    } else if (mode == kernels::UpActMode::gated_interleaved ||
               mode == kernels::UpActMode::gated_interleaved_softcap) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(eval_up_act_host(mode, gate[2 * c], gate[2 * c + 1],
                                                      swiglu_limit, act_clamp, is_exl3));
        }
    } else {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(
                eval_up_act_host(mode, gate[c], up[c], swiglu_limit, act_clamp, is_exl3));
        }
    }
}

}  // namespace

LayerLruState::LayerLruState(int experts, int slots, LruConfig cfg) {
    reset(experts, slots, cfg);
}

void LayerLruState::reset(int experts, int slots, LruConfig cfg) {
    SEPPIA_CHECK(experts >= 0 && slots >= 0, "LayerLruState::reset: negative count");
    experts_ = experts;
    capacity_slots_ = slots;
    live_slots_ = slots;
    cfg_ = cfg;
    stamp_clock_ = 0;
    tokens_seen_ = 0;
    next_use_decay_tokens_ =
        cfg_.use_half_life_tokens > 0 ? static_cast<uint64_t>(cfg_.use_half_life_tokens) : 0;
    next_victim_decay_tokens_ =
        cfg_.victim_half_life_tokens > 0 ? static_cast<uint64_t>(cfg_.victim_half_life_tokens) : 0;
    is_dirty_ = true;
    promo_in_flight_ = false;
    has_spec_snapshot_ = false;

    expert_to_slot_.assign(static_cast<std::size_t>(experts_), -1);
    slot_to_expert_.assign(static_cast<std::size_t>(capacity_slots_), -1);
    slot_state_.assign(static_cast<std::size_t>(capacity_slots_), SlotState::empty);
    slot_stamp_.assign(static_cast<std::size_t>(capacity_slots_), 0);
    slot_looks_.assign(static_cast<std::size_t>(capacity_slots_), 0);
    use_count_.assign(static_cast<std::size_t>(experts_), 0);
    scratch_in_window_.assign(static_cast<std::size_t>(experts_), 0);
}

void LayerLruState::seed_initial(int live_slots) {
    const int clamped = std::clamp(live_slots, 0, capacity_slots_);
    live_slots_ = clamped;
    const int n = std::min(live_slots_, experts_);
    std::vector<int32_t> initial(static_cast<std::size_t>(n));
    for (int s = 0; s < n; ++s) initial[static_cast<std::size_t>(s)] = s;
    seed_experts(initial);
}

void LayerLruState::seed_experts(std::span<const int32_t> experts) {
    std::fill(expert_to_slot_.begin(), expert_to_slot_.end(), -1);
    std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), -1);
    std::fill(slot_state_.begin(), slot_state_.end(), SlotState::empty);
    std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0);
    std::fill(slot_looks_.begin(), slot_looks_.end(), 0);
    promo_in_flight_ = false;
    has_spec_snapshot_ = false;
    int slot = 0;
    for (int32_t e : experts) {
        if (slot >= live_slots_) break;
        if (e < 0 || e >= experts_) continue;
        const auto eu = static_cast<std::size_t>(e);
        if (expert_to_slot_[eu] >= 0) continue;
        const auto su = static_cast<std::size_t>(slot);
        expert_to_slot_[eu] = slot;
        slot_to_expert_[su] = e;
        slot_state_[su] = SlotState::resident;
        slot_stamp_[su] = ++stamp_clock_;
        slot_looks_[su] = 1;
        ++slot;
    }
    is_dirty_ = true;
}

void LayerLruState::warm_slot(int slot, int32_t expert) {
    if (slot < 0 || slot >= live_slots_ || expert < 0 || expert >= experts_) return;
    const auto su = static_cast<std::size_t>(slot);
    const auto eu = static_cast<std::size_t>(expert);
    if (expert_to_slot_[eu] == slot && slot_state_[su] == SlotState::resident) return;
    if (expert_to_slot_[eu] >= 0 || slot_state_[su] == SlotState::in_flight) return;
    if (promo_in_flight_) {
        for (int s = 0; s < live_slots_; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            if (slot_state_[idx] == SlotState::in_flight && slot_to_expert_[idx] == expert) {
                return;
            }
        }
    }
    const int32_t old_e = slot_to_expert_[su];
    if (old_e >= 0 && old_e < experts_ && expert_to_slot_[static_cast<std::size_t>(old_e)] == slot) {
        expert_to_slot_[static_cast<std::size_t>(old_e)] = -1;
    }
    slot_to_expert_[su] = expert;
    expert_to_slot_[eu] = slot;
    slot_state_[su] = SlotState::resident;
    slot_stamp_[su] = ++stamp_clock_;
    slot_looks_[su] = std::max(1, std::min(cfg_.look_cap, use_count_[eu]));
    has_spec_snapshot_ = false;
    is_dirty_ = true;
}

void LayerLruState::resize_live_slots(int new_live_slots) {
    has_spec_snapshot_ = false;
    const int clamped = std::clamp(new_live_slots, 0, capacity_slots_);
    if (clamped < live_slots_) {
        for (int s = clamped; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const int e = slot_to_expert_[su];
            if (e >= 0 && e < experts_ && expert_to_slot_[static_cast<std::size_t>(e)] == s) {
                expert_to_slot_[static_cast<std::size_t>(e)] = -1;
            }
            slot_to_expert_[su] = -1;
            slot_state_[su] = SlotState::empty;
            slot_stamp_[su] = 0;
            slot_looks_[su] = 0;
        }
        is_dirty_ = true;
    }
    live_slots_ = clamped;
    promo_in_flight_ = false;
    for (int s = 0; s < live_slots_; ++s) {
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::in_flight) {
            promo_in_flight_ = true;
            break;
        }
    }
}

void LayerLruState::begin_spec_window() {
    has_spec_snapshot_ = true;
    snap_stamp_clock_ = stamp_clock_;
    snap_tokens_seen_ = tokens_seen_;
    snap_next_use_decay_tokens_ = next_use_decay_tokens_;
    snap_next_victim_decay_tokens_ = next_victim_decay_tokens_;
    snap_slot_stamp_ = slot_stamp_;
    snap_slot_looks_ = slot_looks_;
    snap_use_count_ = use_count_;
}

void LayerLruState::advance_decay_and_stamp(int rows, int top_k, std::span<const int32_t> ids,
                                            bool allow_claims, int layer_id,
                                            std::vector<PromoClaim>* claims_out) {
    if (rows <= 0 || top_k <= 0 || experts_ <= 0) return;
    const std::size_t total_pairs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(top_k);
    SEPPIA_CHECK(ids.size() >= total_pairs, "LayerLruState: ids span smaller than rows * top_k");

    tokens_seen_ += static_cast<uint64_t>(rows);
    if (cfg_.use_half_life_tokens > 0 && next_use_decay_tokens_ > 0) {
        while (tokens_seen_ >= next_use_decay_tokens_) {
            for (int& c : use_count_) c >>= 1;
            next_use_decay_tokens_ += static_cast<uint64_t>(cfg_.use_half_life_tokens);
        }
    }
    if (cfg_.victim_half_life_tokens > 0 && next_victim_decay_tokens_ > 0) {
        while (tokens_seen_ >= next_victim_decay_tokens_) {
            for (int s = 0; s < live_slots_; ++s) {
                slot_looks_[static_cast<std::size_t>(s)] >>= 1;
            }
            next_victim_decay_tokens_ += static_cast<uint64_t>(cfg_.victim_half_life_tokens);
        }
    }

    std::fill(scratch_in_window_.begin(), scratch_in_window_.end(), 0);
    for (std::size_t i = 0; i < total_pairs; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && e < experts_) scratch_in_window_[static_cast<std::size_t>(e)] = 1;
    }

    const int max_claims =
        (cfg_.max_claims_per_row > 0)
            ? static_cast<int>(std::min<int64_t>(
                  static_cast<int64_t>(rows) * static_cast<int64_t>(cfg_.max_claims_per_row),
                  std::numeric_limits<int>::max()))
            : 0;
    int emitted = 0;

    for (std::size_t i = 0; i < total_pairs; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= experts_) continue;
        const auto eu = static_cast<std::size_t>(e);
        if (scratch_in_window_[eu] == 2) continue;
        scratch_in_window_[eu] = 2;

        use_count_[eu] = std::min(cfg_.look_cap, use_count_[eu] + 1);
        const int slot = expert_to_slot_[eu];
        if (slot >= 0 && slot < live_slots_) {
            const auto su = static_cast<std::size_t>(slot);
            slot_stamp_[su] = ++stamp_clock_;
            slot_looks_[su] = std::min(cfg_.look_cap, slot_looks_[su] + 1);
            continue;
        }

        if (!allow_claims || promo_in_flight_ || live_slots_ <= 0 || claims_out == nullptr) {
            continue;
        }
        if (emitted >= max_claims || use_count_[eu] < cfg_.admit_uses) continue;

        bool already_in_flight = false;
        for (int s = 0; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (slot_state_[su] == SlotState::in_flight && slot_to_expert_[su] == e) {
                already_in_flight = true;
                break;
            }
        }
        if (already_in_flight) continue;

        int best_slot = -1;
        for (int s = 0; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (slot_state_[su] == SlotState::in_flight) continue;
            if (slot_state_[su] == SlotState::empty) {
                best_slot = s;
                break;
            }
            const int cur_e = slot_to_expert_[su];
            if (cur_e >= 0 && cur_e < experts_ &&
                scratch_in_window_[static_cast<std::size_t>(cur_e)] != 0) {
                continue;
            }
            if (best_slot < 0) {
                best_slot = s;
                continue;
            }
            const auto bu = static_cast<std::size_t>(best_slot);
            if (slot_looks_[su] < slot_looks_[bu] ||
                (slot_looks_[su] == slot_looks_[bu] && slot_stamp_[su] < slot_stamp_[bu])) {
                best_slot = s;
            }
        }
        if (best_slot < 0) continue;

        const auto bu = static_cast<std::size_t>(best_slot);
        if (slot_state_[bu] != SlotState::empty &&
            use_count_[eu] < slot_looks_[bu] + cfg_.admit_margin) {
            continue;
        }

        const int evicted = (slot_state_[bu] == SlotState::resident) ? slot_to_expert_[bu] : -1;
        if (evicted >= 0 && evicted < experts_) {
            expert_to_slot_[static_cast<std::size_t>(evicted)] = -1;
        }
        slot_to_expert_[bu] = e;
        slot_state_[bu] = SlotState::in_flight;
        slot_looks_[bu] = 0;
        slot_stamp_[bu] = ++stamp_clock_;
        is_dirty_ = true;
        ++emitted;
        claims_out->push_back(PromoClaim{
            .layer = layer_id,
            .new_expert = e,
            .evicted_expert = evicted,
            .dst_slot = best_slot,
        });
    }
    if (emitted > 0) promo_in_flight_ = true;
}

void LayerLruState::observe_window(int rows, int top_k, std::span<const int32_t> ids, int layer_id,
                                   std::vector<PromoClaim>& claims_out) {
    advance_decay_and_stamp(rows, top_k, ids, !promo_in_flight_, layer_id, &claims_out);
}

void LayerLruState::land_claim(const PromoClaim& claim) {
    if (claim.dst_slot < 0 || claim.dst_slot >= live_slots_ || claim.new_expert < 0 ||
        claim.new_expert >= experts_) {
        return;
    }
    const auto su = static_cast<std::size_t>(claim.dst_slot);
    if (slot_state_[su] == SlotState::in_flight && slot_to_expert_[su] == claim.new_expert) {
        slot_state_[su] = SlotState::resident;
        expert_to_slot_[static_cast<std::size_t>(claim.new_expert)] = claim.dst_slot;
        slot_stamp_[su] = ++stamp_clock_;
        slot_looks_[su] =
            std::max(1, std::min(cfg_.look_cap, use_count_[static_cast<std::size_t>(claim.new_expert)]));
        is_dirty_ = true;
    }
    promo_in_flight_ = false;
    for (int s = 0; s < live_slots_; ++s) {
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::in_flight) {
            promo_in_flight_ = true;
            break;
        }
    }
}

void LayerLruState::cancel_in_flight() {
    for (int s = 0; s < live_slots_; ++s) {
        const auto su = static_cast<std::size_t>(s);
        if (slot_state_[su] == SlotState::in_flight) {
            slot_state_[su] = SlotState::empty;
            slot_to_expert_[su] = -1;
            slot_looks_[su] = 0;
            is_dirty_ = true;
        }
    }
    promo_in_flight_ = false;
}

void LayerLruState::settle_accepted(int accepted_rows, int top_k, std::span<const int32_t> ids,
                                    int layer_id, std::vector<PromoClaim>* claims_out) {
    if (has_spec_snapshot_) {
        stamp_clock_ = snap_stamp_clock_;
        tokens_seen_ = snap_tokens_seen_;
        next_use_decay_tokens_ = snap_next_use_decay_tokens_;
        next_victim_decay_tokens_ = snap_next_victim_decay_tokens_;
        slot_stamp_ = snap_slot_stamp_;
        slot_looks_ = snap_slot_looks_;
        use_count_ = snap_use_count_;
        has_spec_snapshot_ = false;
    }
    if (accepted_rows > 0 && top_k > 0) {
        const bool allow_claims = (claims_out != nullptr && !promo_in_flight_);
        advance_decay_and_stamp(accepted_rows, top_k, ids, allow_claims, layer_id, claims_out);
    }
}

SlotState LayerLruState::slot_state(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return SlotState::empty;
    return slot_state_[static_cast<std::size_t>(slot)];
}

int LayerLruState::slot_to_expert(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return -1;
    return slot_to_expert_[static_cast<std::size_t>(slot)];
}

uint64_t LayerLruState::slot_stamp(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return 0;
    return slot_stamp_[static_cast<std::size_t>(slot)];
}

int LayerLruState::slot_looks(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return 0;
    return slot_looks_[static_cast<std::size_t>(slot)];
}

int LayerLruState::use_count(int expert) const noexcept {
    if (expert < 0 || expert >= experts_) return 0;
    return use_count_[static_cast<std::size_t>(expert)];
}

void compute_pe128_scores(int experts, int tokens, int top_k, std::span<const int32_t> ids,
                          std::vector<float>& scores_out) {
    scores_out.assign(static_cast<std::size_t>(std::max(0, experts)), 0.0f);
    if (experts <= 0 || tokens <= 0 || top_k <= 0) return;
    const std::size_t need = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    SEPPIA_CHECK(ids.size() >= need, "compute_pe128_scores: ids span too small");
    for (int t = 0; t < tokens; ++t) {
        const float weight = std::exp2(-static_cast<float>(tokens - 1 - t) / 128.0f);
        const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = ids[row_off + static_cast<std::size_t>(k)];
            if (e >= 0 && e < experts) {
                scores_out[static_cast<std::size_t>(e)] += weight;
            }
        }
    }
}

std::vector<int32_t> rank_experts_pe128(std::span<const float> scores, int limit) {
    std::vector<int32_t> out;
    if (limit <= 0 || scores.empty()) return out;
    out.reserve(scores.size());
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (scores[i] > 0.0f) out.push_back(static_cast<int32_t>(i));
    }
    const std::size_t keep = std::min(out.size(), static_cast<std::size_t>(limit));
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(keep), out.end(),
                      [&](int32_t a, int32_t b) {
                          const float sa = scores[static_cast<std::size_t>(a)];
                          const float sb = scores[static_cast<std::size_t>(b)];
                          if (sa != sb) return sa > sb;
                          return a < b;
                      });
    out.resize(keep);
    return out;
}

ExpertPoolPlan plan_expert_pool(const os::CpuTopology& topo, int gpu_numa_node,
                                std::size_t host_expert_bytes, std::size_t gpu_numa_free_bytes,
                                bool is_gpu_numa_allowed) noexcept {
    ExpertPoolPlan plan{};
    const int usable = std::max(1, topo.usable_physical_cores);
    int n = std::max(1, usable - 1);
    if (n >= 16) --n;
    const bool is_hybrid = topo.perf_cores > 0 && topo.eff_cores > 0;
    if (is_hybrid) {
        const int hybrid_cap = std::max(1, topo.perf_cores - 1 + topo.eff_cores / 2);
        n = std::min(n, hybrid_cap);
    }
    if (topo.cgroup_cpu_quota > 0) {
        n = std::min(n, std::max(1, topo.cgroup_cpu_quota - 1));
    }
    n = std::clamp(n, 1, k_max_pool_workers);
    plan.worker_count = n;

    std::vector<const os::CpuL3Group*> selected_groups;
    const bool can_pin_numa = topo.numa_node_count > 1 && gpu_numa_node >= 0 &&
                              is_gpu_numa_allowed && gpu_numa_free_bytes >= host_expert_bytes;
    if (can_pin_numa) {
        int local_cores = 0;
        std::vector<const os::CpuL3Group*> local_groups;
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (g.numa_node == gpu_numa_node && !g.physical_cpu_ids.empty()) {
                local_groups.push_back(&g);
                local_cores += static_cast<int>(g.physical_cpu_ids.size());
            }
        }
        if (local_cores >= n) {
            plan.is_numa_pinned = true;
            plan.pinned_numa_node = gpu_numa_node;
            selected_groups = std::move(local_groups);
        }
    }

    if (selected_groups.empty() && !is_hybrid) {
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (!g.physical_cpu_ids.empty()) selected_groups.push_back(&g);
        }
    }

    if (selected_groups.size() >= 2u && !is_hybrid) {
        std::size_t min_l3 = std::numeric_limits<std::size_t>::max();
        std::size_t max_l3 = 0;
        int total_group_cores = 0;
        for (const os::CpuL3Group* g : selected_groups) {
            min_l3 = std::min(min_l3, g->l3_size_bytes);
            max_l3 = std::max(max_l3, g->l3_size_bytes);
            total_group_cores += static_cast<int>(g->physical_cpu_ids.size());
        }
        if (min_l3 > 0 && max_l3 > min_l3) {
            std::vector<const os::CpuL3Group*> large_groups;
            int large_cores = 0;
            for (const os::CpuL3Group* g : selected_groups) {
                if (g->l3_size_bytes == max_l3) {
                    large_groups.push_back(g);
                    large_cores += static_cast<int>(g->physical_cpu_ids.size());
                }
            }
            if (large_cores >= 4 && large_cores * 2 >= total_group_cores) {
                selected_groups = std::move(large_groups);
                n = std::clamp(std::min(n, large_cores), 1, k_max_pool_workers);
                plan.worker_count = n;
            }
        }
    }

    plan.worker_cpu_sets.resize(static_cast<std::size_t>(n));
    if (!selected_groups.empty()) {
        std::vector<std::size_t> cursor(selected_groups.size(), 0);
        for (int w = 0; w < n; ++w) {
            const std::size_t start_g = static_cast<std::size_t>(w) % selected_groups.size();
            for (std::size_t off = 0; off < selected_groups.size(); ++off) {
                const std::size_t gi = (start_g + off) % selected_groups.size();
                const auto& ids = selected_groups[gi]->physical_cpu_ids;
                if (cursor[gi] < ids.size()) {
                    plan.worker_cpu_sets[static_cast<std::size_t>(w)] = {ids[cursor[gi]++]};
                    break;
                }
            }
            if (plan.worker_cpu_sets[static_cast<std::size_t>(w)].empty()) {
                plan.worker_cpu_sets[static_cast<std::size_t>(w)] =
                    selected_groups[start_g]->physical_cpu_ids;
            }
        }
    }
    return plan;
}

int compute_crossover_tokens(const CrossoverInput& in) noexcept {
    constexpr int k_min_cross = 32;
    constexpr int k_max_cross = 2048;
    if (in.pcie_h2d_gbps <= 0.0 || in.cpu_gflops <= 0.0 || in.experts <= 0 || in.top_k <= 0 ||
        in.hidden <= 0 || in.expert_slab_bytes == 0 || in.eff_bytes_per_weight <= 0.0) {
        return 64;
    }
    if (in.dram_gbps < 0.85 * in.pcie_h2d_gbps) return 64;
    const double alpha = std::clamp(in.hit_rate, 0.0, 1.0);
    const double hbm_term = (in.hbm_gbps > 0.0) ? ((1.0 - alpha) / in.hbm_gbps) : 0.0;
    const double num = (1.0 / in.pcie_h2d_gbps) + hbm_term;
    const double den = (2.0 / (in.eff_bytes_per_weight * in.cpu_gflops)) +
                       (6.0 * static_cast<double>(in.hidden)) /
                           (static_cast<double>(in.expert_slab_bytes) * in.pcie_h2d_gbps);
    if (den <= 0.0 || !std::isfinite(num / den)) return 64;
    const double m_cross = num / den;
    const double raw = (static_cast<double>(in.experts) / static_cast<double>(in.top_k)) * m_cross;
    if (!std::isfinite(raw)) return k_max_cross;
    return std::clamp(static_cast<int>(std::floor(raw)), k_min_cross, k_max_cross);
}

bool should_stage_spill_prefill(int prompt_tokens, int crossover_tokens) noexcept {
    if (prompt_tokens <= 0) return false;
    return prompt_tokens >= std::max(1, crossover_tokens);
}

bool is_pinned_hybrid_spill_profitable(const CrossoverInput& in) noexcept {
    constexpr double k_hybrid_fixed_us = 60.0;
    constexpr double k_min_hybrid_speedup = 1.35;
    if (in.dram_gbps <= 0.0 || in.pcie_h2d_gbps <= 0.0 || in.cpu_gflops <= 0.0 || in.top_k <= 0 ||
        in.expert_slab_bytes == 0 || in.eff_bytes_per_weight <= 0.0) {
        return false;
    }
    const double alpha = std::clamp(in.hit_rate, 0.0, 1.0);
    const double miss_frac = 1.0 - alpha;
    const double eff_misses =
        std::max(1.0, static_cast<double>(in.top_k) * std::pow(miss_frac, 2.5));
    const double slab_kb = static_cast<double>(in.expert_slab_bytes) * 1e-3;
    const double weights_k = slab_kb / in.eff_bytes_per_weight;
    const double t_cpu_expert_us =
        std::max(slab_kb / in.dram_gbps, (2.0 * weights_k) / in.cpu_gflops);
    const double t_gpu_expert_us =
        slab_kb * ((1.0 / in.pcie_h2d_gbps) + (in.hbm_gbps > 0.0 ? (1.0 / in.hbm_gbps) : 0.0));
    const double t_cpu_layer_us = k_hybrid_fixed_us + eff_misses * t_cpu_expert_us;
    const double t_gpu_layer_us = eff_misses * t_gpu_expert_us;
    return std::isfinite(t_cpu_layer_us) && std::isfinite(t_gpu_layer_us) &&
           t_gpu_layer_us >= k_min_hybrid_speedup * t_cpu_layer_us;
}

bool is_cpu_moe_isa_supported(const os::CpuFeatures& features, CpuMoeIsa isa) noexcept {
    if (isa == CpuMoeIsa::scalar) return true;
#if defined(__x86_64__) || defined(_M_X64)
    if (!features.has_fma || !features.has_f16c) return false;
    switch (isa) {
        case CpuMoeIsa::scalar: return true;
        case CpuMoeIsa::avx2: return features.has_avx2;
        case CpuMoeIsa::avx2_vnni: return features.has_avx2 && features.has_avx_vnni;
        case CpuMoeIsa::avx512_vnni:
            return features.has_avx512f && features.has_avx512bw && features.has_avx512vl &&
                   features.has_avx512dq && features.has_avx512_vnni;
        case CpuMoeIsa::avx512_bf16:
            return features.has_avx512f && features.has_avx512bw && features.has_avx512vl &&
                   features.has_avx512dq && features.has_avx512_vnni &&
                   features.has_avx512_bf16 && features.has_avx512_vbmi;
    }
#else
    (void)features;
#endif
    return false;
}

CpuMoeIsa select_cpu_moe_isa(const os::CpuFeatures& features) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (is_cpu_moe_isa_supported(features, CpuMoeIsa::avx512_bf16)) {
        return CpuMoeIsa::avx512_bf16;
    }
    if (is_cpu_moe_isa_supported(features, CpuMoeIsa::avx512_vnni)) {
        return CpuMoeIsa::avx512_vnni;
    }
    if (is_cpu_moe_isa_supported(features, CpuMoeIsa::avx2_vnni)) {
        return CpuMoeIsa::avx2_vnni;
    }
    if (is_cpu_moe_isa_supported(features, CpuMoeIsa::avx2)) {
        return CpuMoeIsa::avx2;
    }
#else
    (void)features;
#endif
    return CpuMoeIsa::scalar;
}

std::pair<int, int> partition_rows_quarter_tail(int total_rows, int parts, int part_idx,
                                                int row_align) noexcept {
    if (total_rows <= 0) return {0, 0};
    if (parts <= 1) return {0, total_rows};
    if (row_align > 1) {
        const int blocks = total_rows / row_align;
        const auto [b0, b1] = partition_rows_quarter_tail(blocks, parts, part_idx, 1);
        const int r0 = b0 * row_align;
        const int r1 = (part_idx + 1 >= parts) ? total_rows : (b1 * row_align);
        return {r0, r1};
    }
    const int clamped_idx = std::clamp(part_idx, 0, parts - 1);
    const int tail_parts = std::max(1, parts / 4);
    const int head_parts = parts - tail_parts;
    const int64_t total_w = static_cast<int64_t>(2) * head_parts + tail_parts;
    const int64_t w0 = (clamped_idx <= head_parts)
                           ? (static_cast<int64_t>(2) * clamped_idx)
                           : (static_cast<int64_t>(2) * head_parts + (clamped_idx - head_parts));
    const int64_t w1 = w0 + ((clamped_idx < head_parts) ? 2 : 1);
    const int r0 = static_cast<int>((static_cast<int64_t>(total_rows) * w0) / total_w);
    const int r1 = (clamped_idx + 1 == parts)
                       ? total_rows
                       : static_cast<int>((static_cast<int64_t>(total_rows) * w1) / total_w);
    return {r0, r1};
}

void convert_row_bf16(const float* src, int cols, uint16_t* dst) noexcept {
    for (int i = 0; i < cols; ++i) dst[i] = f32_to_bf16(src[i]);
}

float eval_up_act_host(kernels::UpActMode mode, float gate, float up, float swiglu_limit,
                       float act_clamp, bool is_exl3) noexcept {
    if (mode == kernels::UpActMode::nongated_sqrelu_tanh) {
        const float x = is_exl3 ? gate : round_bf16_host(gate);
        if (x <= 0.0f) return 0.0f;
        const float t = act_clamp > 0.0f ? (act_clamp * std::tanh(x / act_clamp)) : x;
        const float r = t > 0.0f ? t : 0.0f;
        return std::isnan(gate) ? gate : (r * r);
    }
    const float g_bf = is_exl3 ? gate : round_bf16_host(gate);
    const float u_bf = is_exl3 ? up : round_bf16_host(up);
    if (mode == kernels::UpActMode::gated_interleaved_softcap ||
        mode == kernels::UpActMode::gated_split_softcap) {
        const float sig = 1.0f / (1.0f + std::exp(-g_bf));
        if (is_exl3) {
            constexpr float k_exl3_cap = 30.0f;
            return ((k_exl3_cap * std::tanh(g_bf / k_exl3_cap)) * sig) *
                   (k_exl3_cap * std::tanh(u_bf / k_exl3_cap));
        }
        return ((std::tanh(g_bf * 0.25f) * 4.0f) * sig) * (std::tanh(u_bf * 0.04f) * 25.0f);
    }
    const float g = swiglu_limit > 0.0f ? std::min(g_bf, swiglu_limit) : g_bf;
    const float u =
        swiglu_limit > 0.0f ? std::max(-swiglu_limit, std::min(u_bf, swiglu_limit)) : u_bf;
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * u;
}

std::size_t required_expert_plane_bytes(const kernels::Expert& ex, const kernels::MoeShape& shape,
                                        std::size_t plane) noexcept {
    if (shape.hidden <= 0 || shape.inter <= 0 || plane >= k_spill_planes) return 0;
    const bool is_w13 = (plane == 0u || plane == 1u || plane == 2u || plane == 6u);
    const weights::ExpertFormat fmt = is_w13 ? ex.w13_format : ex.w2_format;
    const int rows = is_w13 ? kernels::w13_rows(ex.gate_up, shape.inter) : shape.hidden;
    const int cols = is_w13 ? shape.hidden : shape.inter;
    const uint8_t bits = is_w13 ? ex.exl3_w13_bits : ex.exl3_w2_bits;
    const weights::FormatSpec spec = weights::expert_spec(fmt);
    if (rows <= 0 || cols <= 0 || spec.qk <= 0 || spec.group_rows <= 0) return 0;
    if ((cols % spec.qk) != 0 || (rows % spec.group_rows) != 0) return 0;
    if (plane == 0u || plane == 3u) {
        if (fmt == weights::ExpertFormat::exl3) {
            if (bits != 2u && bits != 3u && bits != 4u) return 0;
            return (static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) *
                    static_cast<std::size_t>(bits)) /
                   8u;
        }
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / spec.qk) *
               spec.block_bytes;
    }
    if (plane == 1u || plane == 4u) {
        switch (fmt) {
            case weights::ExpertFormat::int8:
            case weights::ExpertFormat::fp8:
                return static_cast<std::size_t>(rows) * sizeof(float);
            case weights::ExpertFormat::fp8_block:
                return static_cast<std::size_t>(rows / 128) * static_cast<std::size_t>(cols / 128) *
                       sizeof(float);
            case weights::ExpertFormat::mxfp8:
                return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
            case weights::ExpertFormat::mxfp8_block32:
                return static_cast<std::size_t>(rows / 32) * static_cast<std::size_t>(cols / 32);
            case weights::ExpertFormat::nvfp4:
                return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
            case weights::ExpertFormat::exl3:
                return static_cast<std::size_t>(cols) * sizeof(uint16_t);
            default:
                return 0;
        }
    }
    if (plane == 2u || plane == 5u) return sizeof(float);
    if (plane == 6u || plane == 7u) {
        return fmt == weights::ExpertFormat::exl3
                   ? static_cast<std::size_t>(rows) * sizeof(uint16_t)
                   : 0u;
    }
    return 0;
}

void validate_expert_planes(const kernels::Expert& ex, const kernels::MoeShape& shape,
                            const std::array<std::size_t, k_spill_planes>& plane_strides,
                            bool require_shared_w13_suh) {
    SEPPIA_CHECK(shape.experts > 0 && shape.top_k > 0 && shape.hidden > 0 && shape.inter > 0,
                 "spill: invalid MoE shape");
    SEPPIA_CHECK(supports_cpu_miss_compute_layer(
                     ex.w13_format, ex.w13_layout, ex.w2_format, ex.w2_layout, ex.gate_up,
                     shape.hidden, shape.inter, ex.exl3_w13_bits, ex.exl3_w2_bits,
                     ex.exl3_codebook, ex.exl3_flags, require_shared_w13_suh),
                 "spill: unsupported MoE format, layout, or dimensions for CPU miss compute");
    SEPPIA_CHECK(kernels::is_supported_moe_act_layout(ex.gate_up, shape.act),
                 "spill: unsupported gate_up / MoeAct combination");
    if (ex.w2_layout == weights::ExpertLayout::mxfp4_col_g32) {
        SEPPIA_CHECK(ex.w13_format == weights::ExpertFormat::mxfp4 &&
                         ex.w2_format == weights::ExpertFormat::mxfp4 &&
                         ex.gate_up == kernels::GateUpLayout::nongated &&
                         shape.act == kernels::MoeAct::squared_relu_tanh &&
                         (shape.hidden % 128) == 0,
                     "spill: mxfp4_col_g32 requires nongated squared_relu_tanh MXFP4 and "
                     "hidden % 128 == 0");
    }

    const auto check_matrix = [&](bool is_w13) {
        const std::size_t p_w = is_w13 ? 0u : 3u;
        const std::size_t p_s = is_w13 ? 1u : 4u;
        const std::size_t p_f = is_w13 ? 2u : 5u;
        const std::size_t p_v = is_w13 ? 6u : 7u;
        const weights::ExpertFormat fmt = is_w13 ? ex.w13_format : ex.w2_format;

        const std::size_t req_w = required_expert_plane_bytes(ex, shape, p_w);
        SEPPIA_CHECK(expert_plane_ptr(ex, p_w) != nullptr && req_w > 0 &&
                         plane_strides[p_w] >= req_w,
                     "spill: missing or truncated expert weight plane");

        const void* s_ptr = expert_plane_ptr(ex, p_s);
        const std::size_t req_s = required_expert_plane_bytes(ex, shape, p_s);
        const bool needs_scale = fmt == weights::ExpertFormat::int8 ||
                                 fmt == weights::ExpertFormat::fp8_block ||
                                 fmt == weights::ExpertFormat::mxfp8 ||
                                 fmt == weights::ExpertFormat::mxfp8_block32 ||
                                 fmt == weights::ExpertFormat::nvfp4 ||
                                 fmt == weights::ExpertFormat::exl3;
        if (needs_scale) {
            SEPPIA_CHECK(s_ptr != nullptr && req_s > 0, "spill: missing required scale/suh plane");
            if (is_w13 && is_shared_exl3_w13_suh(ex)) {
                SEPPIA_CHECK(plane_strides[p_s] == 0u,
                             "spill: shared EXL3 w13_suh must have plane_strides[1] == 0");
            } else {
                SEPPIA_CHECK(plane_strides[p_s] >= req_s,
                             "spill: truncated expert scale/suh plane stride");
            }
        } else if (fmt == weights::ExpertFormat::fp8 && s_ptr != nullptr) {
            SEPPIA_CHECK(plane_strides[p_s] >= req_s, "spill: truncated FP8 scale plane stride");
        }

        const void* f_ptr = expert_plane_ptr(ex, p_f);
        if (fmt == weights::ExpertFormat::nvfp4) {
            SEPPIA_CHECK(f_ptr != nullptr && plane_strides[p_f] >= sizeof(float),
                         "spill: NVFP4 requires per-expert factor plane");
        } else if (f_ptr != nullptr) {
            SEPPIA_CHECK(plane_strides[p_f] >= sizeof(float),
                         "spill: truncated per-expert factor plane stride");
        }

        if (fmt == weights::ExpertFormat::exl3) {
            const std::size_t req_v = required_expert_plane_bytes(ex, shape, p_v);
            SEPPIA_CHECK(expert_plane_ptr(ex, p_v) != nullptr && req_v > 0 &&
                             plane_strides[p_v] >= req_v,
                         "spill: missing or truncated EXL3 svh plane");
        }
    };
    check_matrix(true);
    check_matrix(false);
}

bool resolve_host_expert_planes(std::span<const HostSpanMapping> mappings,
                                const kernels::Expert& dev_expert, const kernels::MoeShape& shape,
                                kernels::Expert& host_expert_out,
                                std::array<std::size_t, k_spill_planes>& plane_strides_out) {
    host_expert_out = dev_expert;
    plane_strides_out = {};
    if (shape.experts <= 0 || shape.top_k <= 0 || shape.hidden <= 0 || shape.inter <= 0) {
        return false;
    }
    if (!supports_cpu_miss_compute_layer(
            dev_expert.w13_format, dev_expert.w13_layout, dev_expert.w2_format,
            dev_expert.w2_layout, dev_expert.gate_up, shape.hidden, shape.inter,
            dev_expert.exl3_w13_bits, dev_expert.exl3_w2_bits, dev_expert.exl3_codebook,
            dev_expert.exl3_flags, true)) {
        return false;
    }

    const auto experts_u = static_cast<std::size_t>(shape.experts);
    for (std::size_t p = 0; p < k_spill_planes; ++p) {
        const void* ptr = expert_plane_ptr(dev_expert, p);
        if (ptr == nullptr) continue;
        const auto ptr_u = reinterpret_cast<std::uintptr_t>(ptr);
        const HostSpanMapping* found = nullptr;
        std::size_t off = 0;
        for (const HostSpanMapping& m : mappings) {
            if (m.device_ptr == nullptr || m.host_ptr == nullptr || m.bytes == 0) continue;
            const auto dev_u = reinterpret_cast<std::uintptr_t>(m.device_ptr);
            if (ptr_u >= dev_u && (ptr_u - dev_u) < m.bytes) {
                found = &m;
                off = static_cast<std::size_t>(ptr_u - dev_u);
                break;
            }
        }
        if (found == nullptr) return false;
        const std::size_t avail = found->bytes - off;
        const void* host_va = static_cast<const std::byte*>(found->host_ptr) + off;
        set_expert_plane_ptr(host_expert_out, p, host_va);
        const std::size_t req = required_expert_plane_bytes(dev_expert, shape, p);
        if (req == 0) return false;
        if (p == 1u && is_shared_exl3_w13_suh(dev_expert)) {
            if (avail < req) return false;
            plane_strides_out[1u] = 0;
        } else {
            if (avail / experts_u < req) return false;
            plane_strides_out[p] = req;
        }
    }

    try {
        validate_expert_planes(host_expert_out, shape, plane_strides_out, true);
    } catch (...) {
        return false;
    }
    return true;
}

void repack_mxfp4_row_to_col_g32(const uint8_t* src_row_major, uint8_t* dst_col_g32, int hidden,
                                 int inter) {
    SEPPIA_CHECK(src_row_major != nullptr && dst_col_g32 != nullptr && hidden > 0 && inter > 0 &&
                     (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "repack_mxfp4_row_to_col_g32: invalid dimensions or null pointer");
    const int n_groups = inter / k_mxfp4_qk;
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* const dst_sc = dst_col_g32 + static_cast<std::size_t>(g) * group_bytes;
        uint8_t* const dst_cols = dst_sc + hidden;
        for (int j = 0; j < half_d; ++j) {
            const int d0 = 2 * j;
            const int d1 = d0 + 1;
            const uint8_t* const blk0 =
                src_row_major +
                (static_cast<std::size_t>(d0) * static_cast<std::size_t>(n_groups) +
                 static_cast<std::size_t>(g)) *
                    k_mxfp4_block_bytes;
            const uint8_t* const blk1 =
                src_row_major +
                (static_cast<std::size_t>(d1) * static_cast<std::size_t>(n_groups) +
                 static_cast<std::size_t>(g)) *
                    k_mxfp4_block_bytes;
            dst_sc[d0] = blk0[0];
            dst_sc[d1] = blk1[0];
            const uint8_t* const qs0 = blk0 + 1;
            const uint8_t* const qs1 = blk1 + 1;
            for (int m = 0; m < 16; ++m) {
                dst_cols[static_cast<std::size_t>(m) * half_d + j] =
                    static_cast<uint8_t>((qs0[m] & 0x0Fu) | ((qs1[m] & 0x0Fu) << 4));
                dst_cols[static_cast<std::size_t>(16 + m) * half_d + j] =
                    static_cast<uint8_t>((qs0[m] >> 4) | (qs1[m] & 0xF0u));
            }
        }
    }
}

void repack_mxfp4_even_odd_to_col_g32(const uint8_t* raw_u8, const uint8_t* raw_sc,
                                      uint8_t* dst_col_g32, int hidden, int inter) {
    SEPPIA_CHECK(raw_u8 != nullptr && raw_sc != nullptr && dst_col_g32 != nullptr && hidden > 0 &&
                     inter > 0 && (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "repack_mxfp4_even_odd_to_col_g32: invalid dimensions or null pointer");
    const int n_groups = inter / k_mxfp4_qk;
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* const dst_sc = dst_col_g32 + static_cast<std::size_t>(g) * group_bytes;
        uint8_t* const dst_cols = dst_sc + hidden;
        for (int j = 0; j < half_d; ++j) {
            const int d0 = 2 * j;
            const int d1 = d0 + 1;
            const std::size_t idx0 =
                static_cast<std::size_t>(d0) * static_cast<std::size_t>(n_groups) +
                static_cast<std::size_t>(g);
            const std::size_t idx1 =
                static_cast<std::size_t>(d1) * static_cast<std::size_t>(n_groups) +
                static_cast<std::size_t>(g);
            dst_sc[d0] = raw_sc[idx0];
            dst_sc[d1] = raw_sc[idx1];
            const uint8_t* const in0 = raw_u8 + idx0 * 16u;
            const uint8_t* const in1 = raw_u8 + idx1 * 16u;
            for (int b = 0; b < 16; ++b) {
                dst_cols[static_cast<std::size_t>(2 * b) * half_d + j] =
                    static_cast<uint8_t>((in0[b] & 0x0Fu) | ((in1[b] & 0x0Fu) << 4));
                dst_cols[static_cast<std::size_t>(2 * b + 1) * half_d + j] =
                    static_cast<uint8_t>((in0[b] >> 4) | (in1[b] & 0xF0u));
            }
        }
    }
}

void repack_mxfp4_experts_col_g32_inplace(uint8_t* base, int experts, int hidden, int inter,
                                          int threads) {
    SEPPIA_CHECK(base != nullptr && experts > 0 && hidden > 0 && inter > 0 &&
                     (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "repack_mxfp4_experts_col_g32_inplace: invalid dimensions or null pointer");
    const std::size_t exp_bytes =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(inter / k_mxfp4_qk) *
        k_mxfp4_block_bytes;
    const int n_threads = std::clamp(threads, 1, std::min(experts, k_max_pool_workers));
    if (n_threads <= 1) {
        std::vector<uint8_t> scratch(exp_bytes);
        for (int e = 0; e < experts; ++e) {
            uint8_t* const ep = base + static_cast<std::size_t>(e) * exp_bytes;
            repack_mxfp4_row_to_col_g32(ep, scratch.data(), hidden, inter);
            std::memcpy(ep, scratch.data(), exp_bytes);
        }
        return;
    }
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        const int beg = (experts * t) / n_threads;
        const int end = (experts * (t + 1)) / n_threads;
        if (beg >= end) continue;
        pool.emplace_back([&, beg, end]() {
            try {
                std::vector<uint8_t> scratch(exp_bytes);
                for (int e = beg; e < end; ++e) {
                    uint8_t* const ep = base + static_cast<std::size_t>(e) * exp_bytes;
                    repack_mxfp4_row_to_col_g32(ep, scratch.data(), hidden, inter);
                    std::memcpy(ep, scratch.data(), exp_bytes);
                }
            } catch (...) {
                std::lock_guard lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (std::thread& th : pool) th.join();
    if (err) std::rethrow_exception(err);
}

namespace detail {

void mxfp4_matvec_scalar_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = ue8m0_to_f32(blk[0]);
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const uint16_t* xt =
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * bf16_to_f32(xt[j]);
                        dot += k_e2m1_f32[byte >> 4] * bf16_to_f32(xt[j + 16]);
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

void mxfp4_matvec_scalar_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = k_e8m0_lut[blk[0]];
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xt = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * xt[j];
                        dot += k_e2m1_f32[byte >> 4] * xt[j + 16];
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

template <class MatvecFn>
void fused_sqrelu_mxfp4_col_g32_scalar_impl(const uint8_t* w2_e, int hidden, int g_begin,
                                            int g_end, float act_clamp, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride, MatvecFn&& matvec_fn) noexcept {
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    float raw_g[k_spill_tile_nt][k_mxfp4_qk];
    float act_g[k_spill_tile_nt][k_mxfp4_qk];
    bool out_init[k_spill_tile_nt]{};

    for (int g = g_begin; g < g_end; ++g) {
        matvec_fn(g * k_mxfp4_qk, (g + 1) * k_mxfp4_qk, &raw_g[0][0]);

        uint32_t nz_mask_t[k_spill_tile_nt]{};
        uint32_t nz_mask_union = 0u;
        for (int t = 0; t < nt; ++t) {
            uint32_t m = 0u;
            for (int k = 0; k < k_mxfp4_qk; ++k) {
                const float a = round_bf16_host(eval_up_act_host(
                    kernels::UpActMode::nongated_sqrelu_tanh, raw_g[t][k], 0.0f, 0.0f, act_clamp));
                act_g[t][k] = a;
                if (a != 0.0f || std::isnan(a)) m |= (uint32_t{1} << static_cast<unsigned>(k));
            }
            nz_mask_t[t] = m;
            nz_mask_union |= m;
        }
        if (nz_mask_union == 0u) continue;

        const uint8_t* const grp_base = w2_e + static_cast<std::size_t>(g) * group_bytes;
        const uint8_t* const grp_scales = grp_base;
        const uint8_t* const grp_cols = grp_base + hidden;

        bool grp_init[k_spill_tile_nt]{};
        uint32_t mask = nz_mask_union;
        while (mask != 0u) {
            const int k = std::countr_zero(mask);
            mask &= (mask - 1u);
            const uint8_t* const col_k = grp_cols + static_cast<std::size_t>(k) * half_d;
            const uint32_t k_bit = uint32_t{1} << static_cast<unsigned>(k);
            for (int t = 0; t < nt; ++t) {
                if ((nz_mask_t[t] & k_bit) == 0u) continue;
                const float a = act_g[t][k];
                float* const ge = scratch.grp_even + static_cast<std::size_t>(t) * half_d;
                float* const go = scratch.grp_odd + static_cast<std::size_t>(t) * half_d;
                if (!grp_init[t]) {
                    for (int j = 0; j < half_d; ++j) {
                        const uint8_t byte = col_k[j];
                        ge[j] = a * static_cast<float>(k_mxfp4_s8_lut[byte & 0x0Fu]);
                        go[j] = a * static_cast<float>(k_mxfp4_s8_lut[byte >> 4]);
                    }
                    grp_init[t] = true;
                } else {
                    for (int j = 0; j < half_d; ++j) {
                        const uint8_t byte = col_k[j];
                        ge[j] += a * static_cast<float>(k_mxfp4_s8_lut[byte & 0x0Fu]);
                        go[j] += a * static_cast<float>(k_mxfp4_s8_lut[byte >> 4]);
                    }
                }
            }
        }

        for (int t = 0; t < nt; ++t) {
            if (!grp_init[t]) continue;
            const float* const ge = scratch.grp_even + static_cast<std::size_t>(t) * half_d;
            const float* const go = scratch.grp_odd + static_cast<std::size_t>(t) * half_d;
            float* const oe = scratch.out_even + static_cast<std::size_t>(t) * half_d;
            float* const oo = scratch.out_odd + static_cast<std::size_t>(t) * half_d;
            if (!out_init[t]) {
                for (int j = 0; j < half_d; ++j) {
                    oe[j] = ge[j] * k_e8m0_half_lut[grp_scales[2 * j]];
                    oo[j] = go[j] * k_e8m0_half_lut[grp_scales[2 * j + 1]];
                }
                out_init[t] = true;
            } else {
                for (int j = 0; j < half_d; ++j) {
                    oe[j] += ge[j] * k_e8m0_half_lut[grp_scales[2 * j]];
                    oo[j] += go[j] * k_e8m0_half_lut[grp_scales[2 * j + 1]];
                }
            }
        }
    }

    for (int t = 0; t < nt; ++t) {
        float* const dst = out_f32 + static_cast<std::size_t>(t) * out_stride;
        if (!out_init[t]) {
            std::memset(dst, 0, static_cast<std::size_t>(hidden) * sizeof(float));
            continue;
        }
        const float* const oe = scratch.out_even + static_cast<std::size_t>(t) * half_d;
        const float* const oo = scratch.out_odd + static_cast<std::size_t>(t) * half_d;
        for (int j = 0; j < half_d; ++j) {
            dst[2 * j] = oe[j];
            dst[2 * j + 1] = oo[j];
        }
    }
}

void fused_sqrelu_mxfp4_col_g32_scalar(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                       int g_begin, int g_end, float act_clamp,
                                       const uint16_t* x_bf16, int nt,
                                       const FusedColG32Scratch& scratch, float* out_f32,
                                       int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_scalar_bf16(w1_e, r0, r1, hidden, x_bf16, nt, dst, k_mxfp4_qk);
        });
}

#if !defined(__x86_64__) && !defined(_M_X64)
void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out, y_stride);
}

void eval_up_act_row_avx2(kernels::UpActMode mode, const float* gate, const float* up, int count,
                          float swiglu_limit, float act_clamp, float* dst) noexcept {
    eval_up_act_row_scalar(mode, gate, up, count, swiglu_limit, act_clamp, dst);
}

void fused_sqrelu_mxfp4_col_g32_avx2(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                     int g_begin, int g_end, float act_clamp, const float* x_f32,
                                     int nt, const FusedColG32Scratch& scratch, float* out_f32,
                                     int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_scalar_f32(w1_e, r0, r1, hidden, x_f32, nt, dst, k_mxfp4_qk);
        });
}

void fused_sqrelu_mxfp4_col_g32_avx512_f32(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                           int g_begin, int g_end, float act_clamp,
                                           const float* x_f32, int nt,
                                           const FusedColG32Scratch& scratch, float* out_f32,
                                           int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_avx2(w1_e, w2_e, hidden, g_begin, g_end, act_clamp, x_f32, nt,
                                    scratch, out_f32, out_stride);
}

void fused_sqrelu_mxfp4_col_g32_avx512_bf16(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                            int g_begin, int g_end, float act_clamp,
                                            const uint16_t* x_bf16, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar(w1_e, w2_e, hidden, g_begin, g_end, act_clamp, x_bf16, nt,
                                      scratch, out_f32, out_stride);
}
#endif

bool warm_down_until_ready(const uint8_t* ptr, std::size_t bytes,
                           const std::atomic<uint8_t>& ready,
                           const std::atomic<uint8_t>& epoch_abort) noexcept {
    std::size_t off = 0;
    uint8_t sink = 0;
    while (ready.load(std::memory_order_acquire) == 0) {
        if (epoch_abort.load(std::memory_order_acquire) != 0) return false;
        if (ptr != nullptr && off < bytes) {
            const std::size_t end = std::min(bytes, off + std::size_t{4096});
            for (; off < end; off += 64) {
                sink ^= *static_cast<const volatile uint8_t*>(ptr + off);
            }
        } else {
            os::cpu_relax();
        }
    }
    (void)sink;
    return epoch_abort.load(std::memory_order_acquire) == 0;
}

}  // namespace detail

HostComputeProbe probe_host_compute(int worker_count) {
    const int n_workers = std::clamp(worker_count, 1, k_max_pool_workers);
    constexpr std::size_t k_dram_bytes = std::size_t{16} << 20;
    AlignedBuffer dram_buf(k_dram_bytes);
    auto* dram_u64 = dram_buf.as<uint64_t>();
    const std::size_t n_u64 = k_dram_bytes / sizeof(uint64_t);
    for (std::size_t i = 0; i < n_u64; ++i) dram_u64[i] = i * 0x9E3779B97F4A7C15ULL;

    std::atomic<uint64_t> sink{0};
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const std::size_t beg = (n_u64 * static_cast<std::size_t>(w)) / n_workers;
                const std::size_t end = (n_u64 * static_cast<std::size_t>(w + 1)) / n_workers;
                uint64_t acc = 0;
                for (std::size_t i = beg; i < end; i += 8) acc += dram_u64[i];
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (std::thread& th : threads) th.join();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double dram_s =
        std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());

    constexpr int k_probe_rows = 512;
    constexpr int k_probe_cols = 512;
    constexpr int k_probe_nt = 8;
    const int nblocks = k_probe_cols / k_mxfp4_qk;
    const std::size_t w_bytes =
        static_cast<std::size_t>(k_probe_rows) * nblocks * k_mxfp4_block_bytes;
    AlignedBuffer w_buf(w_bytes);
    auto* w_ptr = w_buf.as<uint8_t>();
    for (std::size_t i = 0; i < w_bytes; ++i) {
        w_ptr[i] = ((i % k_mxfp4_block_bytes) == 0) ? uint8_t{127} : uint8_t{0x35};
    }

    AlignedBuffer x_f32_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(float));
    AlignedBuffer x_bf16_buf(
        static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(uint16_t));
    AlignedBuffer y_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_rows * sizeof(float));
    for (int i = 0; i < k_probe_nt * k_probe_cols; ++i) {
        x_f32_buf.as<float>()[i] = 0.05f * static_cast<float>((i & 15) - 7);
    }
    for (int t = 0; t < k_probe_nt; ++t) {
        convert_row_bf16(x_f32_buf.as<float>() + static_cast<std::size_t>(t) * k_probe_cols,
                         k_probe_cols,
                         x_bf16_buf.as<uint16_t>() + static_cast<std::size_t>(t) * k_probe_cols);
    }

    const CpuMoeIsa isa = select_cpu_moe_isa(os::probe_cpu_features());
    constexpr int k_iters = 4;
    const auto c0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const int r0 = (k_probe_rows * w) / n_workers;
                const int r1 = (k_probe_rows * (w + 1)) / n_workers;
                if (r0 >= r1) return;
                for (int it = 0; it < k_iters; ++it) {
                    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::scalar) {
                        dispatch_matvec_bf16(isa, w_ptr, r0, r1, k_probe_cols,
                                             x_bf16_buf.as<uint16_t>(), k_probe_nt,
                                             y_buf.as<float>() + r0, k_probe_rows);
                    } else {
                        dispatch_matvec_f32(isa, w_ptr, r0, r1, k_probe_cols,
                                            x_f32_buf.as<float>(), k_probe_nt,
                                            y_buf.as<float>() + r0, k_probe_rows);
                    }
                }
            });
        }
        for (std::thread& th : threads) th.join();
    }
    const auto c1 = std::chrono::steady_clock::now();
    const double compute_s =
        std::max(1e-6, std::chrono::duration<double>(c1 - c0).count());
    const double flops = 2.0 * static_cast<double>(k_probe_rows) *
                         static_cast<double>(k_probe_cols) * static_cast<double>(k_probe_nt) *
                         static_cast<double>(k_iters);
    HostComputeProbe out{};
    out.dram_gbps = (static_cast<double>(k_dram_bytes) / 1e9) / dram_s;
    out.cpu_gflops = (flops / 1e9) / compute_s;
    dram_buf = AlignedBuffer{};
    os::trim_heap();
    return out;
}

struct alignas(64) ExpertPool::Impl {
    int worker_count = 1;
    int max_hidden = 0;
    int max_inter = 0;
    int max_decode_rows = 0;
    int max_pairs = 0;
    os::CpuFeatures features{};
    std::optional<CpuMoeIsa> forced_isa;

    std::vector<std::thread> workers;
    std::vector<WorkerScratch> scratches;

    std::vector<ExpertEpochState> expert_states;
    AlignedBuffer x_bf16_all;
    AlignedBuffer x_q8_0_all;
    AlignedBuffer x_q8_k_all;
    AlignedBuffer x_had_all;
    AlignedBuffer act_f32_all;
    AlignedBuffer act_bf16_all;
    AlignedBuffer act_q8_0_all;
    AlignedBuffer act_q8_k_all;
    AlignedBuffer act_had_all;
    AlignedBuffer fused_partial_buf;

    struct EpochJob {
        kernels::Expert host_expert{};
        kernels::MoeShape shape{};
        std::array<std::size_t, k_spill_planes> plane_strides{};
        int rows = 0;
        int n_missed = 0;
        int pg = 1;
        int pd = 1;
        int pf = 1;
        int gu_row_align = 1;
        int down_row_align = 1;
        int x_q8_0_blocks = 0;
        int x_q8_k_blocks = 0;
        int act_q8_0_blocks = 0;
        int act_q8_k_blocks = 0;
        int total_tasks = 0;
        CpuMoeIsa isa = CpuMoeIsa::scalar;
        detail::quant::CpuActKind w13_act_kind = detail::quant::CpuActKind::f32;
        detail::quant::CpuActKind w2_act_kind = detail::quant::CpuActKind::f32;
        bool use_avx2_act = false;
        bool use_fused_col_g32 = false;
        const float* x_host = nullptr;
        float* out_host = nullptr;
    };

    struct alignas(64) WakeLine {
        std::atomic<uint64_t> generation{0};
        std::atomic<uint32_t> sleeping_workers{0};
        std::atomic<bool> stop{false};
    };

    struct alignas(64) JobLine {
        EpochJob job{};
    };

    struct alignas(64) TicketLine {
        std::atomic<int> next_task{0};
    };

    struct alignas(64) DoneLine {
        std::atomic<int> remaining_workers{0};
        std::atomic<uint64_t> done_generation{0};
        std::atomic<bool> caller_sleeping{false};
        std::atomic<uint8_t> epoch_abort{0};
    };

    struct alignas(64) SleepSync {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
    };

    WakeLine wake_line{};
    JobLine job_line{};
    TicketLine ticket_line{};
    DoneLine done_line{};
    SleepSync sleep_sync{};
    std::mutex err_mu;
    std::exception_ptr epoch_err;

    Impl(const ExpertPoolPlan& plan, int mh, int mi, int mr, int mk, std::optional<CpuMoeIsa> fisa)
        : worker_count(std::clamp(plan.worker_count, 1, k_max_pool_workers)),
          max_hidden(std::max(32, mh)),
          max_inter(std::max(32, mi)),
          max_decode_rows(std::clamp(mr, 1, k_spill_max_decode_rows)),
          max_pairs(std::max(1, max_decode_rows * std::max(1, mk))),
          features(os::probe_cpu_features()),
          forced_isa(fisa),
          scratches(static_cast<std::size_t>(worker_count + 1)),
          expert_states(static_cast<std::size_t>(max_pairs)),
          x_bf16_all(static_cast<std::size_t>(max_decode_rows) * max_hidden * sizeof(uint16_t)),
          x_q8_0_all(static_cast<std::size_t>(max_decode_rows) *
                     static_cast<std::size_t>((max_hidden + 31) / 32) *
                     sizeof(detail::quant::BlockQ8_0)),
          x_q8_k_all(static_cast<std::size_t>(max_decode_rows) *
                     static_cast<std::size_t>(std::max(1, (max_hidden + 255) / 256)) *
                     sizeof(detail::quant::BlockQ8_K)),
          x_had_all(static_cast<std::size_t>(max_decode_rows) * max_hidden * sizeof(float)),
          act_f32_all(static_cast<std::size_t>(max_pairs) * max_inter * sizeof(float)),
          act_bf16_all(static_cast<std::size_t>(max_pairs) * max_inter * sizeof(uint16_t)),
          act_q8_0_all(static_cast<std::size_t>(max_pairs) *
                       static_cast<std::size_t>((max_inter + 31) / 32) *
                       sizeof(detail::quant::BlockQ8_0)),
          act_q8_k_all(static_cast<std::size_t>(max_pairs) *
                       static_cast<std::size_t>(std::max(1, (max_inter + 255) / 256)) *
                       sizeof(detail::quant::BlockQ8_K)),
          act_had_all(static_cast<std::size_t>(max_pairs) * max_inter * sizeof(float)),
          fused_partial_buf(static_cast<std::size_t>(detail::k_max_fused_parts) *
                            static_cast<std::size_t>(max_pairs) *
                            static_cast<std::size_t>(max_hidden) * sizeof(float)) {
        if (forced_isa.has_value()) {
            SEPPIA_CHECK(is_cpu_moe_isa_supported(features, *forced_isa),
                         "ExpertPool: forced_isa is not supported by host CPU");
        }
        const int max_dim = std::max(max_hidden, max_inter);
        const std::size_t max_q8_0 = static_cast<std::size_t>((max_dim + 31) / 32);
        const std::size_t max_q8_k = static_cast<std::size_t>(std::max(1, (max_dim + 255) / 256));
        for (int w = 0; w <= worker_count; ++w) {
            WorkerScratch& ws = scratches[static_cast<std::size_t>(w)];
            ws.x_bf16_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_dim *
                                          sizeof(uint16_t));
            ws.x_f32_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_dim *
                                         sizeof(float));
            ws.x_q8_0_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_q8_0 *
                                          sizeof(detail::quant::BlockQ8_0));
            ws.x_q8_k_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_q8_k *
                                          sizeof(detail::quant::BlockQ8_K));
            ws.temp_gu_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * 2u *
                                           max_inter * sizeof(float));
            ws.temp_down_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) *
                                             max_hidden * sizeof(float));
            ws.fused_acc_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * 2u *
                                             static_cast<std::size_t>(max_hidden) * sizeof(float));
        }

        workers.reserve(static_cast<std::size_t>(worker_count));
        try {
            for (int w = 0; w < worker_count; ++w) {
                std::vector<int> cpu_set;
                if (static_cast<std::size_t>(w) < plan.worker_cpu_sets.size()) {
                    cpu_set = plan.worker_cpu_sets[static_cast<std::size_t>(w)];
                }
                workers.emplace_back([this, w, cpus = std::move(cpu_set)]() {
                    if (!cpus.empty()) (void)os::pin_current_thread(cpus);
                    worker_loop(w);
                });
            }
        } catch (...) {
            stop_and_join();
            throw;
        }
        os::trim_heap();
    }

    void stop_and_join() noexcept {
        {
            std::lock_guard lk(sleep_sync.mu);
            wake_line.stop.store(true, std::memory_order_seq_cst);
        }
        sleep_sync.cv_work.notify_all();
        for (std::thread& th : workers) {
            if (th.joinable()) th.join();
        }
    }

    ~Impl() noexcept { stop_and_join(); }

    CpuMoeIsa resolve_isa() const noexcept {
        return forced_isa.value_or(select_cpu_moe_isa(features));
    }

    void apply_up_act_row(kernels::UpActMode act_mode, const float* gate, const float* up,
                          int count, float* dst, bool is_exl3) const noexcept {
        const EpochJob& job = job_line.job;
        if (job.use_avx2_act && !is_exl3) {
            detail::eval_up_act_row_avx2(act_mode, gate, up, count, job.shape.swiglu_limit,
                                         job.shape.act_clamp, dst);
        } else {
            eval_up_act_row_scalar(act_mode, gate, up, count, job.shape.swiglu_limit,
                                   job.shape.act_clamp, dst, is_exl3);
        }
    }

    template <class T>
    static const T* gather_indexed_tile(const T* all_rows, T* tile_buf, const int* indices, int p0,
                                        int nt, int row_elems) noexcept {
        const std::size_t elems_u = static_cast<std::size_t>(row_elems);
        if (nt == 1) return all_rows + static_cast<std::size_t>(indices[p0]) * elems_u;
        for (int t = 0; t < nt; ++t) {
            std::memcpy(tile_buf + static_cast<std::size_t>(t) * elems_u,
                        all_rows + static_cast<std::size_t>(indices[p0 + t]) * elems_u,
                        elems_u * sizeof(T));
        }
        return tile_buf;
    }

    detail::quant::ActivationView build_w13_act_view(const EpochJob& job, WorkerScratch& ws,
                                                     const ExpertEpochState& st, int p0, int nt,
                                                     const uint16_t* w13_suh_e) const noexcept {
        detail::quant::ActivationView view{};
        view.kind = job.w13_act_kind;
        switch (job.w13_act_kind) {
            case detail::quant::CpuActKind::f32:
                view.f32 = gather_indexed_tile(job.x_host, ws.x_f32_buf.as<float>(), st.row_indices,
                                               p0, nt, job.shape.hidden);
                view.row_stride_elems = job.shape.hidden;
                break;
            case detail::quant::CpuActKind::bf16:
                view.bf16 = gather_indexed_tile(x_bf16_all.as<uint16_t>(),
                                                ws.x_bf16_buf.as<uint16_t>(), st.row_indices, p0,
                                                nt, job.shape.hidden);
                view.row_stride_elems = job.shape.hidden;
                break;
            case detail::quant::CpuActKind::q8_0:
                view.q8_0 = gather_indexed_tile(x_q8_0_all.as<detail::quant::BlockQ8_0>(),
                                                ws.x_q8_0_buf.as<detail::quant::BlockQ8_0>(),
                                                st.row_indices, p0, nt, job.x_q8_0_blocks);
                view.row_stride_elems = job.x_q8_0_blocks;
                break;
            case detail::quant::CpuActKind::q8_k:
                view.q8_k = gather_indexed_tile(x_q8_k_all.as<detail::quant::BlockQ8_K>(),
                                                ws.x_q8_k_buf.as<detail::quant::BlockQ8_K>(),
                                                st.row_indices, p0, nt, job.x_q8_k_blocks);
                view.row_stride_elems = job.x_q8_k_blocks;
                break;
            case detail::quant::CpuActKind::exl3_had128:
                if (is_shared_exl3_w13_suh(job.host_expert)) {
                    view.f32 = gather_indexed_tile(x_had_all.as<float>(), ws.x_f32_buf.as<float>(),
                                                   st.row_indices, p0, nt, job.shape.hidden);
                } else {
                    float* tile_dst = ws.x_f32_buf.as<float>();
                    for (int t = 0; t < nt; ++t) {
                        const float* src =
                            job.x_host +
                            static_cast<std::size_t>(st.row_indices[p0 + t]) * job.shape.hidden;
                        fwht128_row(job.isa, src, w13_suh_e, job.shape.hidden,
                                    tile_dst + static_cast<std::size_t>(t) * job.shape.hidden);
                    }
                    view.f32 = tile_dst;
                }
                view.row_stride_elems = job.shape.hidden;
                break;
        }
        return view;
    }

    detail::quant::ActivationView build_w2_act_view(const EpochJob& job, WorkerScratch& ws,
                                                    const ExpertEpochState& st, int p0,
                                                    int nt) const noexcept {
        detail::quant::ActivationView view{};
        view.kind = job.w2_act_kind;
        switch (job.w2_act_kind) {
            case detail::quant::CpuActKind::f32:
                view.f32 = gather_indexed_tile(act_f32_all.as<float>(), ws.x_f32_buf.as<float>(),
                                               st.pair_indices, p0, nt, job.shape.inter);
                view.row_stride_elems = job.shape.inter;
                break;
            case detail::quant::CpuActKind::bf16:
                view.bf16 = gather_indexed_tile(act_bf16_all.as<uint16_t>(),
                                                ws.x_bf16_buf.as<uint16_t>(), st.pair_indices, p0,
                                                nt, job.shape.inter);
                view.row_stride_elems = job.shape.inter;
                break;
            case detail::quant::CpuActKind::q8_0:
                view.q8_0 = gather_indexed_tile(act_q8_0_all.as<detail::quant::BlockQ8_0>(),
                                                ws.x_q8_0_buf.as<detail::quant::BlockQ8_0>(),
                                                st.pair_indices, p0, nt, job.act_q8_0_blocks);
                view.row_stride_elems = job.act_q8_0_blocks;
                break;
            case detail::quant::CpuActKind::q8_k:
                view.q8_k = gather_indexed_tile(act_q8_k_all.as<detail::quant::BlockQ8_K>(),
                                                ws.x_q8_k_buf.as<detail::quant::BlockQ8_K>(),
                                                st.pair_indices, p0, nt, job.act_q8_k_blocks);
                view.row_stride_elems = job.act_q8_k_blocks;
                break;
            case detail::quant::CpuActKind::exl3_had128:
                view.f32 = gather_indexed_tile(act_had_all.as<float>(), ws.x_f32_buf.as<float>(),
                                               st.pair_indices, p0, nt, job.shape.inter);
                view.row_stride_elems = job.shape.inter;
                break;
        }
        return view;
    }

    void run_gate_up_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w13 != nullptr, "ExpertPool: null host w13 pointer");

        const auto [c0, c1] =
            partition_rows_quarter_tail(job.shape.inter, job.pg, part_idx, job.gu_row_align);
        const int chunk_cols = c1 - c0;
        if (chunk_cols > 0) {
            WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
            const uint8_t* w13_e = expert_plane_at(job.host_expert, job.plane_strides, 0u, e);
            const void* w13_scale_e = expert_plane_at(job.host_expert, job.plane_strides, 1u, e);
            const float w13_factor_e = expert_factor_at(job.host_expert, job.plane_strides, 2u, e);
            const auto* w13_svh_e = reinterpret_cast<const uint16_t*>(
                expert_plane_at(job.host_expert, job.plane_strides, 6u, e));
            const auto* w13_suh_e = static_cast<const uint16_t*>(w13_scale_e);
            const kernels::UpActMode act_mode =
                kernels::resolve_up_act_mode(job.host_expert.gate_up, job.shape);
            const bool is_exl3 = (job.host_expert.w13_format == weights::ExpertFormat::exl3);
            const int total_w13_rows = kernels::w13_rows(job.host_expert.gate_up, job.shape.inter);

            for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
                const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
                const detail::quant::ActivationView act_view =
                    build_w13_act_view(job, ws, st, p0, nt, w13_suh_e);
                detail::quant::QuantMatvecArgs margs{};
                margs.format = job.host_expert.w13_format;
                margs.w_data = w13_e;
                margs.w_scale = w13_scale_e;
                margs.w_svh = w13_svh_e;
                margs.factor = w13_factor_e;
                margs.total_rows = total_w13_rows;
                margs.cols = job.shape.hidden;
                margs.exl3_bits = job.host_expert.exl3_w13_bits;
                margs.act = act_view;
                margs.nt = nt;

                float* gu_tmp = ws.temp_gu_buf.as<float>();
                if (job.host_expert.gate_up == kernels::GateUpLayout::nongated) {
                    margs.row_begin = c0;
                    margs.row_end = c1;
                    margs.y_out = gu_tmp;
                    margs.y_stride = chunk_cols;
                    dispatch_quant_matvec(job.isa, margs);
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* g_src = gu_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        apply_up_act_row(act_mode, g_src, nullptr, chunk_cols, dst, is_exl3);
                    }
                } else if (job.host_expert.gate_up == kernels::GateUpLayout::interleaved) {
                    const int gu_rows = 2 * chunk_cols;
                    margs.row_begin = 2 * c0;
                    margs.row_end = 2 * c1;
                    margs.y_out = gu_tmp;
                    margs.y_stride = gu_rows;
                    dispatch_quant_matvec(job.isa, margs);
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* src = gu_tmp + static_cast<std::size_t>(t) * gu_rows;
                        apply_up_act_row(act_mode, src, nullptr, chunk_cols, dst, is_exl3);
                    }
                } else {
                    float* g_tmp = gu_tmp;
                    float* u_tmp = gu_tmp + static_cast<std::size_t>(k_spill_tile_nt) * chunk_cols;
                    margs.row_begin = c0;
                    margs.row_end = c1;
                    margs.y_out = g_tmp;
                    margs.y_stride = chunk_cols;
                    dispatch_quant_matvec(job.isa, margs);
                    margs.row_begin = job.shape.inter + c0;
                    margs.row_end = job.shape.inter + c1;
                    margs.y_out = u_tmp;
                    margs.y_stride = chunk_cols;
                    dispatch_quant_matvec(job.isa, margs);
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* g_src = g_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        const float* u_src = u_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        apply_up_act_row(act_mode, g_src, u_src, chunk_cols, dst, is_exl3);
                    }
                }
            }
        }

        if (st.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const auto* w2_suh_e = reinterpret_cast<const uint16_t*>(
                expert_plane_at(job.host_expert, job.plane_strides, 4u, e));
            for (int p = 0; p < st.pair_count; ++p) {
                const int pid = st.pair_indices[p];
                const float* src =
                    act_f32_all.as<float>() + static_cast<std::size_t>(pid) * job.shape.inter;
                switch (job.w2_act_kind) {
                    case detail::quant::CpuActKind::f32:
                        break;
                    case detail::quant::CpuActKind::bf16:
                        convert_row_bf16(src, job.shape.inter,
                                         act_bf16_all.as<uint16_t>() +
                                             static_cast<std::size_t>(pid) * job.shape.inter);
                        break;
                    case detail::quant::CpuActKind::q8_0:
                        quantize_row_q8_0(job.isa, src, job.shape.inter,
                                          act_q8_0_all.as<detail::quant::BlockQ8_0>() +
                                              static_cast<std::size_t>(pid) * job.act_q8_0_blocks);
                        break;
                    case detail::quant::CpuActKind::q8_k:
                        quantize_row_q8_k(job.isa, src, job.shape.inter,
                                          act_q8_k_all.as<detail::quant::BlockQ8_K>() +
                                              static_cast<std::size_t>(pid) * job.act_q8_k_blocks);
                        break;
                    case detail::quant::CpuActKind::exl3_had128:
                        fwht128_row(job.isa, src, w2_suh_e, job.shape.inter,
                                    act_had_all.as<float>() +
                                        static_cast<std::size_t>(pid) * job.shape.inter);
                        break;
                }
            }
            st.ready.store(1, std::memory_order_release);
        }
    }

    void run_down_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        const ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w2 != nullptr, "ExpertPool: null host w2 pointer");

        const auto [r0, r1] =
            partition_rows_quarter_tail(job.shape.hidden, job.pd, part_idx, job.down_row_align);
        const int chunk_rows = r1 - r0;
        if (chunk_rows <= 0) return;

        const uint8_t* w2_e = expert_plane_at(job.host_expert, job.plane_strides, 3u, e);
        const void* w2_scale_e = expert_plane_at(job.host_expert, job.plane_strides, 4u, e);
        const float w2_factor_e = expert_factor_at(job.host_expert, job.plane_strides, 5u, e);
        const auto* w2_svh_e = reinterpret_cast<const uint16_t*>(
            expert_plane_at(job.host_expert, job.plane_strides, 7u, e));

        const std::size_t w2_stride = job.plane_strides[3u];
        std::size_t w2_row_bytes = 0;
        if (job.host_expert.w2_format == weights::ExpertFormat::exl3) {
            w2_row_bytes = w2_stride / static_cast<std::size_t>(job.shape.hidden);
        } else {
            const weights::FormatSpec spec = weights::expert_spec(job.host_expert.w2_format);
            w2_row_bytes = static_cast<std::size_t>(job.shape.inter / spec.qk) * spec.block_bytes;
        }
        const std::size_t warm_off =
            std::min(static_cast<std::size_t>(r0) * w2_row_bytes, w2_stride);
        const std::size_t warm_bytes =
            std::min(static_cast<std::size_t>(chunk_rows) * w2_row_bytes, w2_stride - warm_off);

        if (!detail::warm_down_until_ready(w2_e + warm_off, warm_bytes, st.ready,
                                           done_line.epoch_abort)) {
            return;
        }

        WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
        float* d_tmp = ws.temp_down_buf.as<float>();

        for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
            const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
            const detail::quant::ActivationView act_view = build_w2_act_view(job, ws, st, p0, nt);
            detail::quant::QuantMatvecArgs margs{};
            margs.format = job.host_expert.w2_format;
            margs.w_data = w2_e;
            margs.w_scale = w2_scale_e;
            margs.w_svh = w2_svh_e;
            margs.factor = w2_factor_e;
            margs.row_begin = r0;
            margs.row_end = r1;
            margs.total_rows = job.shape.hidden;
            margs.cols = job.shape.inter;
            margs.exl3_bits = job.host_expert.exl3_w2_bits;
            margs.act = act_view;
            margs.nt = nt;
            margs.y_stride = chunk_rows;

            if (nt == 1) {
                const int pid = st.pair_indices[p0];
                margs.y_out =
                    job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0;
                dispatch_quant_matvec(job.isa, margs);
                continue;
            }
            margs.y_out = d_tmp;
            dispatch_quant_matvec(job.isa, margs);
            for (int t = 0; t < nt; ++t) {
                const int pid = st.pair_indices[p0 + t];
                float* dst =
                    job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0;
                std::memcpy(dst, d_tmp + static_cast<std::size_t>(t) * chunk_rows,
                            static_cast<std::size_t>(chunk_rows) * sizeof(float));
            }
        }
    }

    void run_fused_col_g32_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w13 != nullptr && job.host_expert.w2 != nullptr,
                     "ExpertPool: null host expert weight pointer");

        const int total_groups = job.shape.inter / k_mxfp4_qk;
        const int g0 = (total_groups * part_idx) / job.pf;
        const int g1 = (total_groups * (part_idx + 1)) / job.pf;
        const auto* const w1_e = expert_plane_at(job.host_expert, job.plane_strides, 0u, e);
        const auto* const w2_e = expert_plane_at(job.host_expert, job.plane_strides, 3u, e);

        WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
        const std::size_t half_d = static_cast<std::size_t>(job.shape.hidden / 2);
        const std::size_t plane_floats = static_cast<std::size_t>(k_spill_tile_nt) * half_d;
        float* const acc_base = ws.fused_acc_buf.as<float>();
        const detail::FusedColG32Scratch fsc{
            .out_even = acc_base,
            .out_odd = acc_base + plane_floats,
            .grp_even = acc_base + 2u * plane_floats,
            .grp_odd = acc_base + 3u * plane_floats,
        };

        const bool is_bf16_path =
            (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);
        const std::size_t part_base_pairs =
            static_cast<std::size_t>(part_idx) * static_cast<std::size_t>(max_pairs);

        for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
            const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
            const uint16_t* x_bf16_ptr =
                is_bf16_path
                    ? gather_indexed_tile(x_bf16_all.as<uint16_t>(), ws.x_bf16_buf.as<uint16_t>(),
                                          st.row_indices, p0, nt, job.shape.hidden)
                    : nullptr;
            const float* x_f32_ptr =
                is_bf16_path ? nullptr
                             : gather_indexed_tile(job.x_host, ws.x_f32_buf.as<float>(),
                                                   st.row_indices, p0, nt, job.shape.hidden);

            const bool direct_out = (job.pf == 1 && nt == 1);
            float* const dst_tile =
                direct_out ? (job.out_host +
                              static_cast<std::size_t>(st.pair_indices[p0]) * job.shape.hidden)
                           : ws.temp_down_buf.as<float>();

            if (job.isa == CpuMoeIsa::avx512_bf16) {
                detail::fused_sqrelu_mxfp4_col_g32_avx512_bf16(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_bf16_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else if (job.isa == CpuMoeIsa::avx512_vnni) {
                detail::fused_sqrelu_mxfp4_col_g32_avx512_f32(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_f32_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else if (job.isa == CpuMoeIsa::avx2 || job.isa == CpuMoeIsa::avx2_vnni) {
                detail::fused_sqrelu_mxfp4_col_g32_avx2(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_f32_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else {
                detail::fused_sqrelu_mxfp4_col_g32_scalar(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_bf16_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            }

            if (!direct_out) {
                for (int t = 0; t < nt; ++t) {
                    const int pid = st.pair_indices[p0 + t];
                    const float* const src = dst_tile + static_cast<std::size_t>(t) * job.shape.hidden;
                    float* const dst =
                        (job.pf == 1)
                            ? (job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden)
                            : (fused_partial_buf.as<float>() +
                               (part_base_pairs + static_cast<std::size_t>(pid)) *
                                   static_cast<std::size_t>(job.shape.hidden));
                    std::memcpy(dst, src,
                                static_cast<std::size_t>(job.shape.hidden) * sizeof(float));
                }
            }
        }

        if (job.pf > 1 && st.parts_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const float* const partials = fused_partial_buf.as<float>();
            const std::size_t hidden_u = static_cast<std::size_t>(job.shape.hidden);
            for (int p = 0; p < st.pair_count; ++p) {
                const int pid = st.pair_indices[p];
                float* const out = job.out_host + static_cast<std::size_t>(pid) * hidden_u;
                const float* const first = partials + static_cast<std::size_t>(pid) * hidden_u;
                std::memcpy(out, first, hidden_u * sizeof(float));
                for (int part = 1; part < job.pf; ++part) {
                    const float* const add_src =
                        partials +
                        (static_cast<std::size_t>(part) * static_cast<std::size_t>(max_pairs) +
                         static_cast<std::size_t>(pid)) *
                            hidden_u;
                    for (int d = 0; d < job.shape.hidden; ++d) out[d] += add_src[d];
                }
            }
        }
    }

    void execute_epoch(int worker_idx) {
        const EpochJob& job = job_line.job;
        if (job.use_fused_col_g32) {
            for (;;) {
                if (done_line.epoch_abort.load(std::memory_order_acquire) != 0) return;
                const int task = ticket_line.next_task.fetch_add(1, std::memory_order_relaxed);
                if (task >= job.total_tasks) return;
                run_fused_col_g32_task(worker_idx, task / job.pf, task % job.pf);
            }
        }
        const int gu_total = job.n_missed * job.pg;
        for (;;) {
            if (done_line.epoch_abort.load(std::memory_order_acquire) != 0) return;
            const int task = ticket_line.next_task.fetch_add(1, std::memory_order_relaxed);
            if (task >= job.total_tasks) return;
            if (task < gu_total) {
                run_gate_up_task(worker_idx, task / job.pg, task % job.pg);
            } else {
                const int d_task = task - gu_total;
                run_down_task(worker_idx, d_task / job.pd, d_task % job.pd);
            }
        }
    }

    void worker_loop(int worker_idx) {
        uint64_t seen_gen = 0;
        for (;;) {
            uint64_t cur = wake_line.generation.load(std::memory_order_acquire);
            if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                    os::cpu_relax();
                    cur = wake_line.generation.load(std::memory_order_acquire);
                    if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) break;
                }
                if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                    const auto deadline = std::chrono::steady_clock::now() +
                                          std::chrono::microseconds(k_worker_spin_us);
                    while (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                        for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                            os::cpu_relax();
                            cur = wake_line.generation.load(std::memory_order_acquire);
                            if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) {
                                break;
                            }
                        }
                        if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) {
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= deadline) break;
                    }
                }
            }
            if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                std::unique_lock lk(sleep_sync.mu);
                wake_line.sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                sleep_sync.cv_work.wait(lk, [&] {
                    return wake_line.generation.load(std::memory_order_seq_cst) != seen_gen ||
                           wake_line.stop.load(std::memory_order_seq_cst);
                });
                wake_line.sleeping_workers.fetch_sub(1, std::memory_order_acq_rel);
                cur = wake_line.generation.load(std::memory_order_acquire);
            }
            if (wake_line.stop.load(std::memory_order_acquire) && cur == seen_gen) return;
            seen_gen = cur;

            struct ActiveGuard {
                Impl* self;
                uint64_t gen;
                ~ActiveGuard() noexcept {
                    if (self->done_line.remaining_workers.fetch_sub(1, std::memory_order_acq_rel) ==
                        1) {
                        self->done_line.done_generation.store(gen, std::memory_order_seq_cst);
                        if (self->done_line.caller_sleeping.load(std::memory_order_seq_cst)) {
                            {
                                std::lock_guard lk(self->sleep_sync.mu);
                            }
                            self->sleep_sync.cv_done.notify_one();
                        }
                    }
                }
            } guard{this, cur};

            try {
                execute_epoch(worker_idx);
            } catch (...) {
                {
                    std::lock_guard elk(err_mu);
                    if (!epoch_err) epoch_err = std::current_exception();
                }
                done_line.epoch_abort.store(1, std::memory_order_release);
            }
        }
    }
};

ExpertPool::ExpertPool(const ExpertPoolPlan& plan, int max_hidden, int max_inter,
                       int max_decode_rows, int max_top_k, std::optional<CpuMoeIsa> forced_isa)
    : impl_(std::make_unique<Impl>(plan, max_hidden, max_inter, max_decode_rows, max_top_k,
                                   forced_isa)) {}

ExpertPool::~ExpertPool() noexcept = default;

int ExpertPool::worker_count() const noexcept { return impl_->worker_count; }

CpuMoeIsa ExpertPool::active_isa(int rows) const noexcept {
    (void)rows;
    return impl_->resolve_isa();
}

void ExpertPool::run_layer(const kernels::Expert& host_expert, const kernels::MoeShape& shape,
                           std::size_t w13_stride_bytes, std::size_t w2_stride_bytes, int rows,
                           std::span<const int32_t> ids_host, std::span<const float> x_host,
                           std::span<float> out_host) {
    const std::array<std::size_t, k_spill_planes> strides{
        w13_stride_bytes, 0, 0, w2_stride_bytes, 0, 0, 0, 0,
    };
    run_layer(host_expert, shape, strides, rows, ids_host, x_host, out_host);
}

void ExpertPool::run_layer(const kernels::Expert& host_expert, const kernels::MoeShape& shape,
                           const std::array<std::size_t, k_spill_planes>& plane_strides, int rows,
                           std::span<const int32_t> ids_host, std::span<const float> x_host,
                           std::span<float> out_host) {
    if (rows <= 0) return;
    SEPPIA_CHECK(rows <= impl_->max_decode_rows, "ExpertPool::run_layer: rows exceeds capacity");
    SEPPIA_CHECK(shape.hidden > 0 && shape.hidden <= impl_->max_hidden,
                 "ExpertPool::run_layer: invalid hidden dim");
    SEPPIA_CHECK(shape.inter > 0 && shape.inter <= impl_->max_inter,
                 "ExpertPool::run_layer: invalid inter dim");
    SEPPIA_CHECK(shape.top_k > 0 && rows * shape.top_k <= impl_->max_pairs,
                 "ExpertPool::run_layer: rows * top_k exceeds capacity");
    validate_expert_planes(host_expert, shape, plane_strides, false);
    const bool use_fused_col_g32 = host_expert.w2_layout == kernels::ExpertLayout::mxfp4_col_g32;
    if (use_fused_col_g32) {
        SEPPIA_CHECK(host_expert.w13_factor == nullptr && host_expert.w2_factor == nullptr,
                     "ExpertPool::run_layer: mxfp4_col_g32 does not support per-expert factors");
    }

    const std::size_t total_pairs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(shape.top_k);
    SEPPIA_CHECK(ids_host.size() >= total_pairs, "ExpertPool::run_layer: ids_host too small");
    SEPPIA_CHECK(x_host.size() >= static_cast<std::size_t>(rows) * shape.hidden,
                 "ExpertPool::run_layer: x_host too small");
    SEPPIA_CHECK(out_host.size() >= total_pairs * shape.hidden,
                 "ExpertPool::run_layer: out_host too small");

    int n_missed = 0;
    std::array<uint8_t, k_spill_max_decode_rows> row_needed{};
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < shape.top_k; ++k) {
            const int pid = r * shape.top_k + k;
            const int32_t e = ids_host[static_cast<std::size_t>(pid)];
            if (e < 0) continue;
            row_needed[static_cast<std::size_t>(r)] = 1;
            int found = -1;
            for (int m = 0; m < n_missed; ++m) {
                if (impl_->expert_states[static_cast<std::size_t>(m)].expert_id == e) {
                    found = m;
                    break;
                }
            }
            if (found < 0) {
                found = n_missed++;
                ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(found)];
                st.expert_id = e;
                st.pair_count = 0;
            }
            ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(found)];
            SEPPIA_CHECK(st.pair_count < k_spill_max_decode_rows,
                         "ExpertPool::run_layer: expert pair count overflow");
            st.pair_indices[st.pair_count] = pid;
            st.row_indices[st.pair_count] = r;
            ++st.pair_count;
        }
    }
    if (n_missed == 0) return;

    const CpuMoeIsa isa = impl_->resolve_isa();
    const detail::quant::CpuActKind w13_act_kind = detail::quant::act_kind_for(
        host_expert.w13_format, prefer_bf16_act(isa, host_expert.w13_format));
    const detail::quant::CpuActKind w2_act_kind = detail::quant::act_kind_for(
        host_expert.w2_format, prefer_bf16_act(isa, host_expert.w2_format));
    const int x_q8_0_blocks = (shape.hidden + 31) / 32;
    const int x_q8_k_blocks = shape.hidden / 256;
    const int act_q8_0_blocks = (shape.inter + 31) / 32;
    const int act_q8_k_blocks = shape.inter / 256;

    for (int r = 0; r < rows; ++r) {
        if (row_needed[static_cast<std::size_t>(r)] == 0) continue;
        const float* src = x_host.data() + static_cast<std::size_t>(r) * shape.hidden;
        switch (w13_act_kind) {
            case detail::quant::CpuActKind::f32:
                break;
            case detail::quant::CpuActKind::bf16:
                convert_row_bf16(src, shape.hidden,
                                 impl_->x_bf16_all.as<uint16_t>() +
                                     static_cast<std::size_t>(r) * shape.hidden);
                break;
            case detail::quant::CpuActKind::q8_0:
                quantize_row_q8_0(isa, src, shape.hidden,
                                  impl_->x_q8_0_all.as<detail::quant::BlockQ8_0>() +
                                      static_cast<std::size_t>(r) * x_q8_0_blocks);
                break;
            case detail::quant::CpuActKind::q8_k:
                quantize_row_q8_k(isa, src, shape.hidden,
                                  impl_->x_q8_k_all.as<detail::quant::BlockQ8_K>() +
                                      static_cast<std::size_t>(r) * x_q8_k_blocks);
                break;
            case detail::quant::CpuActKind::exl3_had128:
                if (is_shared_exl3_w13_suh(host_expert)) {
                    fwht128_row(isa, src, static_cast<const uint16_t*>(host_expert.w13_scale),
                                shape.hidden,
                                impl_->x_had_all.as<float>() +
                                    static_cast<std::size_t>(r) * shape.hidden);
                }
                break;
        }
    }

    const weights::FormatSpec w13_spec = weights::expert_spec(host_expert.w13_format);
    const weights::FormatSpec w2_spec = weights::expert_spec(host_expert.w2_format);
    const int gu_row_align =
        (w13_spec.group_rows > 1 && host_expert.gate_up == kernels::GateUpLayout::interleaved)
            ? std::max(1, w13_spec.group_rows / 2)
            : std::max(1, w13_spec.group_rows);
    const int down_row_align = std::max(1, w2_spec.group_rows);

    const int active_threads = impl_->worker_count + 1;
    int pg = 1;
    int pd = 1;
    int pf = 1;
    int total_tasks = 0;
    if (use_fused_col_g32) {
        const int total_groups = shape.inter / k_mxfp4_qk;
        if (n_missed >= active_threads && (n_missed % active_threads) == 0) {
            pf = 1;
        } else {
            pf = std::clamp((active_threads * 3 + n_missed - 1) / n_missed, 1,
                            std::min(detail::k_max_fused_parts, total_groups));
        }
        for (int m = 0; m < n_missed; ++m) {
            ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(m)];
            st.parts_left.store(pf, std::memory_order_relaxed);
        }
        total_tasks = n_missed * pf;
    } else {
        const int max_pg = std::max(1, shape.inter / std::max(16, gu_row_align));
        const int max_pd = std::max(1, shape.hidden / std::max(16, down_row_align));
        pg = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1, max_pg);
        pd = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1, max_pd);
        for (int m = 0; m < n_missed; ++m) {
            ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(m)];
            st.gu_left.store(pg, std::memory_order_relaxed);
            st.ready.store(0, std::memory_order_relaxed);
        }
        total_tasks = n_missed * (pg + pd);
    }

    const bool use_avx2_act =
        (isa != CpuMoeIsa::scalar) && impl_->features.has_avx2 && impl_->features.has_fma;
    impl_->job_line.job = Impl::EpochJob{
        .host_expert = host_expert,
        .shape = shape,
        .plane_strides = plane_strides,
        .rows = rows,
        .n_missed = n_missed,
        .pg = pg,
        .pd = pd,
        .pf = pf,
        .gu_row_align = gu_row_align,
        .down_row_align = down_row_align,
        .x_q8_0_blocks = x_q8_0_blocks,
        .x_q8_k_blocks = x_q8_k_blocks,
        .act_q8_0_blocks = act_q8_0_blocks,
        .act_q8_k_blocks = act_q8_k_blocks,
        .total_tasks = total_tasks,
        .isa = isa,
        .w13_act_kind = w13_act_kind,
        .w2_act_kind = w2_act_kind,
        .use_avx2_act = use_avx2_act,
        .use_fused_col_g32 = use_fused_col_g32,
        .x_host = x_host.data(),
        .out_host = out_host.data(),
    };
    impl_->ticket_line.next_task.store(0, std::memory_order_relaxed);
    impl_->done_line.epoch_abort.store(0, std::memory_order_relaxed);
    impl_->epoch_err = nullptr;
    impl_->done_line.remaining_workers.store(impl_->worker_count, std::memory_order_relaxed);

    const uint64_t next_gen = impl_->wake_line.generation.load(std::memory_order_relaxed) + 1u;
    impl_->wake_line.generation.store(next_gen, std::memory_order_seq_cst);
    if (impl_->wake_line.sleeping_workers.load(std::memory_order_seq_cst) != 0u) {
        {
            std::lock_guard lk(impl_->sleep_sync.mu);
        }
        impl_->sleep_sync.cv_work.notify_all();
    }

    try {
        impl_->execute_epoch(impl_->worker_count);
    } catch (...) {
        {
            std::lock_guard elk(impl_->err_mu);
            if (!impl_->epoch_err) impl_->epoch_err = std::current_exception();
        }
        impl_->done_line.epoch_abort.store(1, std::memory_order_release);
    }

    if (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
        for (int sp = 0; sp < k_spin_check_stride; ++sp) {
            os::cpu_relax();
            if (impl_->done_line.done_generation.load(std::memory_order_acquire) == next_gen) {
                break;
            }
        }
        if (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::microseconds(k_caller_spin_us);
            while (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
                for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                    os::cpu_relax();
                    if (impl_->done_line.done_generation.load(std::memory_order_acquire) ==
                        next_gen) {
                        break;
                    }
                }
                if (impl_->done_line.done_generation.load(std::memory_order_acquire) == next_gen) {
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) break;
            }
        }
        if (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
            std::unique_lock lk(impl_->sleep_sync.mu);
            impl_->done_line.caller_sleeping.store(true, std::memory_order_seq_cst);
            impl_->sleep_sync.cv_done.wait(lk, [&] {
                return impl_->done_line.done_generation.load(std::memory_order_seq_cst) == next_gen;
            });
            impl_->done_line.caller_sleeping.store(false, std::memory_order_release);
        }
    }
    if (impl_->epoch_err) std::rethrow_exception(impl_->epoch_err);
}

}  // namespace seppia::models
