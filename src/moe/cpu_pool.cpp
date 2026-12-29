#include "moe/cpu_pool.h"

#include "core/check.h"
#include "core/scope.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::moe {
namespace {

namespace kcpu = kernels::cpu::moe;

constexpr int k_spin_check_stride = 256;
constexpr int k_worker_spin_us = 4000;
constexpr int k_caller_spin_us = 2000;

struct alignas(64) ExpertEpoch {
    std::atomic<int> gu_left{0};
    std::atomic<int> parts_left{0};
    std::atomic<uint8_t> ready{0};
    int expert_id = -1;
    int pair_count = 0;
    int pair_indices[k_spill_max_decode_rows]{};
    int row_indices[k_spill_max_decode_rows]{};
};

bool prefer_bf16_act(CpuMoeIsa isa, weights::QuantFormat fmt) noexcept {
    if (fmt == weights::QuantFormat::mxfp4) {
        return isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::scalar;
    }
    return fmt == weights::QuantFormat::bf16 && isa == CpuMoeIsa::avx512_bf16;
}

void quantize_row_q8_0(CpuMoeIsa isa, const float* src, int cols, kcpu::BlockQ8_0* dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::avx512_vnni) {
        kcpu::quantize_row_q8_0_avx512(src, cols, dst);
        return;
    }
    if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
        kcpu::quantize_row_q8_0_avx2(src, cols, dst);
        return;
    }
#else
    (void)isa;
#endif
    kcpu::quantize_row_q8_0_scalar(src, cols, dst);
}

void quantize_row_q8_k(CpuMoeIsa isa, const float* src, int cols, kcpu::BlockQ8_K* dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::avx512_vnni) {
        kcpu::quantize_row_q8_k_avx512(src, cols, dst);
        return;
    }
    if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
        kcpu::quantize_row_q8_k_avx2(src, cols, dst);
        return;
    }
#else
    (void)isa;
#endif
    kcpu::quantize_row_q8_k_scalar(src, cols, dst);
}

void fwht128_row(CpuMoeIsa isa, const float* src, const uint16_t* suh, int cols,
                 float* dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::avx512_vnni) {
        kcpu::fwht128_row_avx512(src, suh, cols, dst);
        return;
    }
    if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
        kcpu::fwht128_row_avx2(src, suh, cols, dst);
        return;
    }
#else
    (void)isa;
#endif
    kcpu::fwht128_row_scalar(src, suh, cols, dst);
}

void dispatch_quant_matvec(CpuMoeIsa isa, const kcpu::QuantMatvecArgs& args) noexcept {
    if (args.format == weights::QuantFormat::mxfp4) {
        if (args.act.kind == weights::ActMode::a16) {
            if (isa == CpuMoeIsa::avx512_bf16) {
                kcpu::mxfp4_matvec_avx512_bf16(args.w_data, args.row_begin, args.row_end, args.cols,
                                               args.act.bf16, args.nt, args.y_out, args.y_stride);
            } else {
                kcpu::mxfp4_matvec_scalar_bf16(args.w_data, args.row_begin, args.row_end, args.cols,
                                               args.act.bf16, args.nt, args.y_out, args.y_stride);
            }
        } else if (isa == CpuMoeIsa::avx512_vnni) {
            kcpu::mxfp4_matvec_avx512_f32(args.w_data, args.row_begin, args.row_end, args.cols,
                                          args.act.f32, args.nt, args.y_out, args.y_stride);
        } else if (isa == CpuMoeIsa::avx2 || isa == CpuMoeIsa::avx2_vnni) {
            kcpu::mxfp4_matvec_avx2(args.w_data, args.row_begin, args.row_end, args.cols,
                                    args.act.f32, args.nt, args.y_out, args.y_stride);
        } else {
            kcpu::mxfp4_matvec_scalar_f32(args.w_data, args.row_begin, args.row_end, args.cols,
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
        case CpuMoeIsa::avx512_bf16: kcpu::matvec_avx512(args, true); return;
        case CpuMoeIsa::avx512_vnni: kcpu::matvec_avx512(args, false); return;
        case CpuMoeIsa::avx2_vnni:
            if (kcpu::is_int_vnni_format(args.format)) kcpu::matvec_vnni(args);
            else kcpu::matvec_avx2(args);
            return;
        case CpuMoeIsa::avx2: kcpu::matvec_avx2(args); return;
        case CpuMoeIsa::scalar: kcpu::matvec_scalar(args); return;
    }
#else
    (void)isa;
    kcpu::matvec_scalar(args);
#endif
}

const uint8_t* expert_plane_at(const weights::Expert& ex,
                               const std::array<std::size_t, k_spill_planes>& strides,
                               std::size_t plane, int expert_id) noexcept {
    const void* base = expert_plane_ptr(ex, plane);
    if (base == nullptr) return nullptr;
    return static_cast<const uint8_t*>(base) +
           static_cast<std::size_t>(expert_id) * strides[plane];
}

float expert_factor_at(const weights::Expert& ex,
                       const std::array<std::size_t, k_spill_planes>& strides, std::size_t plane,
                       int expert_id) noexcept {
    const uint8_t* ptr = expert_plane_at(ex, strides, plane, expert_id);
    if (ptr == nullptr) return 1.0f;
    float value = 1.0f;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

template <class T>
const T* gather_indexed_tile(const T* all_rows, T* tile_buf, const int* indices, int p0, int nt,
                             int row_elems) noexcept {
    const std::size_t elems_u = static_cast<std::size_t>(row_elems);
    if (nt == 1) return all_rows + static_cast<std::size_t>(indices[p0]) * elems_u;
    for (int t = 0; t < nt; ++t) {
        std::memcpy(tile_buf + static_cast<std::size_t>(t) * elems_u,
                    all_rows + static_cast<std::size_t>(indices[p0 + t]) * elems_u,
                    elems_u * sizeof(T));
    }
    return tile_buf;
}

struct alignas(64) ActSlab {
    os::AlignedBuffer f32;
    os::AlignedBuffer bf16;
    os::AlignedBuffer q8_0;
    os::AlignedBuffer q8_k;
    os::AlignedBuffer had;

    ActSlab() noexcept = default;
    ActSlab(int max_rows, int max_cols, bool alloc_f32, bool alloc_had)
        : f32(alloc_f32 ? os::AlignedBuffer(static_cast<std::size_t>(max_rows) * max_cols * sizeof(float), 64)
                        : os::AlignedBuffer{}),
          bf16(static_cast<std::size_t>(max_rows) * max_cols * sizeof(uint16_t), 64),
          q8_0(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>((max_cols + 31) / 32) *
                   sizeof(kcpu::BlockQ8_0),
               64),
          q8_k(static_cast<std::size_t>(max_rows) *
                   static_cast<std::size_t>(std::max(1, (max_cols + 255) / 256)) *
                   sizeof(kcpu::BlockQ8_K),
               64),
          had(alloc_had ? os::AlignedBuffer(static_cast<std::size_t>(max_rows) * max_cols * sizeof(float), 64)
                        : os::AlignedBuffer{}) {}

    void prepare_row(weights::ActMode kind, CpuMoeIsa isa, int row_idx, const float* src, int cols,
                     int q8_0_blocks, int q8_k_blocks, const uint16_t* suh) noexcept {
        const auto row_u = static_cast<std::size_t>(row_idx);
        switch (kind) {
            case weights::ActMode::f32: break;
            case weights::ActMode::a16:
                convert_row_bf16(src, cols, bf16.as<uint16_t>() + row_u * cols);
                break;
            case weights::ActMode::q8_0:
                quantize_row_q8_0(isa, src, cols, q8_0.as<kcpu::BlockQ8_0>() + row_u * q8_0_blocks);
                break;
            case weights::ActMode::q8_k:
                quantize_row_q8_k(isa, src, cols, q8_k.as<kcpu::BlockQ8_K>() + row_u * q8_k_blocks);
                break;
            case weights::ActMode::exl3_had128:
                if (suh != nullptr) {
                    fwht128_row(isa, src, suh, cols, had.as<float>() + row_u * cols);
                }
                break;
            default: break;
        }
    }

    kcpu::ActivationView gather_view(weights::ActMode kind, CpuMoeIsa isa, const float* src_f32,
                                     ActSlab& tile, const int* indices, int p0, int nt, int cols,
                                     int q8_0_blocks, int q8_k_blocks, const uint16_t* suh,
                                     bool use_precomputed_had) const noexcept {
        kcpu::ActivationView view{};
        view.kind = kind;
        switch (kind) {
            case weights::ActMode::f32:
                view.f32 = gather_indexed_tile(src_f32, tile.f32.as<float>(), indices, p0, nt, cols);
                view.row_stride_elems = cols;
                break;
            case weights::ActMode::a16:
                view.bf16 = gather_indexed_tile(bf16.as<uint16_t>(), tile.bf16.as<uint16_t>(),
                                                indices, p0, nt, cols);
                view.row_stride_elems = cols;
                break;
            case weights::ActMode::q8_0:
                view.q8_0 = gather_indexed_tile(q8_0.as<kcpu::BlockQ8_0>(),
                                                tile.q8_0.as<kcpu::BlockQ8_0>(), indices, p0, nt,
                                                q8_0_blocks);
                view.row_stride_elems = q8_0_blocks;
                break;
            case weights::ActMode::q8_k:
                view.q8_k = gather_indexed_tile(q8_k.as<kcpu::BlockQ8_K>(),
                                                tile.q8_k.as<kcpu::BlockQ8_K>(), indices, p0, nt,
                                                q8_k_blocks);
                view.row_stride_elems = q8_k_blocks;
                break;
            case weights::ActMode::exl3_had128:
                if (use_precomputed_had) {
                    view.f32 = gather_indexed_tile(had.as<float>(), tile.f32.as<float>(), indices,
                                                   p0, nt, cols);
                } else {
                    float* dst = tile.f32.as<float>();
                    for (int t = 0; t < nt; ++t) {
                        const float* row_src =
                            src_f32 + static_cast<std::size_t>(indices[p0 + t]) * cols;
                        fwht128_row(isa, row_src, suh, cols, dst + static_cast<std::size_t>(t) * cols);
                    }
                    view.f32 = dst;
                }
                view.row_stride_elems = cols;
                break;
            default: break;
        }
        return view;
    }
};

struct alignas(64) WorkerScratch {
    ActSlab tile;
    os::AlignedBuffer temp_gu_buf;
    os::AlignedBuffer temp_down_buf;
    os::AlignedBuffer fused_acc_buf;
};

template <class ReadyFn, class BeforeSleepFn, class AfterSleepFn>
void spin_then_sleep(ReadyFn&& is_ready, int spin_us, std::mutex& mu, std::condition_variable& cv,
                     BeforeSleepFn&& before_sleep, AfterSleepFn&& after_sleep) noexcept {
    if (is_ready()) return;
    for (int spin = 0; spin < k_spin_check_stride; ++spin) {
        os::cpu_relax();
        if (is_ready()) return;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
    while (!is_ready()) {
        for (int spin = 0; spin < k_spin_check_stride; ++spin) {
            os::cpu_relax();
            if (is_ready()) return;
        }
        if (std::chrono::steady_clock::now() >= deadline) break;
    }
    if (is_ready()) return;
    std::unique_lock lk(mu);
    before_sleep();
    cv.wait(lk, [&] { return is_ready(); });
    after_sleep();
}

}  // namespace

LayerLru::LayerLru(int experts, int slots, LruConfig cfg) { reset(experts, slots, cfg); }

void LayerLru::reset(int experts, int slots, LruConfig cfg) {
    SEPPIA_CHECK(experts >= 0 && slots >= 0, "LayerLru::reset: negative count");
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

void LayerLru::seed_initial(int live_slots) {
    live_slots_ = std::clamp(live_slots, 0, capacity_slots_);
    const int n = std::min(live_slots_, experts_);
    std::vector<int32_t> initial(static_cast<std::size_t>(n));
    for (int s = 0; s < n; ++s) initial[static_cast<std::size_t>(s)] = s;
    seed_experts(initial);
}

void LayerLru::seed_experts(std::span<const int32_t> experts) {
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

void LayerLru::warm_slot(int slot, int32_t expert) {
    if (slot < 0 || slot >= live_slots_ || expert < 0 || expert >= experts_) return;
    const auto su = static_cast<std::size_t>(slot);
    const auto eu = static_cast<std::size_t>(expert);
    if (expert_to_slot_[eu] == slot && slot_state_[su] == SlotState::resident) return;
    if (expert_to_slot_[eu] >= 0 || slot_state_[su] == SlotState::in_flight) return;
    if (promo_in_flight_) {
        for (int s = 0; s < live_slots_; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            if (slot_state_[idx] == SlotState::in_flight && slot_to_expert_[idx] == expert) return;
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

void LayerLru::resize_live_slots(int new_live_slots) {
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

void LayerLru::start_spec_window() {
    has_spec_snapshot_ = true;
    snap_stamp_clock_ = stamp_clock_;
    snap_tokens_seen_ = tokens_seen_;
    snap_next_use_decay_tokens_ = next_use_decay_tokens_;
    snap_next_victim_decay_tokens_ = next_victim_decay_tokens_;
    snap_slot_stamp_ = slot_stamp_;
    snap_slot_looks_ = slot_looks_;
    snap_use_count_ = use_count_;
}

void LayerLru::advance_decay_and_stamp(int rows, int top_k, std::span<const int32_t> ids,
                                            bool allow_claims, int layer_id,
                                            std::vector<PromoClaim>* claims_out) {
    if (rows <= 0 || top_k <= 0 || experts_ <= 0) return;
    const std::size_t total_pairs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(top_k);
    SEPPIA_CHECK(ids.size() >= total_pairs, "LayerLru: ids span smaller than rows * top_k");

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

        if (!allow_claims || promo_in_flight_ || live_slots_ <= 0 || claims_out == nullptr) continue;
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

void LayerLru::observe_window(int rows, int top_k, std::span<const int32_t> ids, int layer_id,
                                   std::vector<PromoClaim>& claims_out) {
    advance_decay_and_stamp(rows, top_k, ids, !promo_in_flight_, layer_id, &claims_out);
}

void LayerLru::land_claim(const PromoClaim& claim) {
    if (claim.dst_slot < 0 || claim.dst_slot >= live_slots_ || claim.new_expert < 0 ||
        claim.new_expert >= experts_) {
        return;
    }
    const auto su = static_cast<std::size_t>(claim.dst_slot);
    if (slot_state_[su] == SlotState::in_flight && slot_to_expert_[su] == claim.new_expert) {
        slot_state_[su] = SlotState::resident;
        expert_to_slot_[static_cast<std::size_t>(claim.new_expert)] = claim.dst_slot;
        slot_stamp_[su] = ++stamp_clock_;
        slot_looks_[su] = std::max(
            1, std::min(cfg_.look_cap, use_count_[static_cast<std::size_t>(claim.new_expert)]));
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

void LayerLru::cancel_in_flight() {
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

void LayerLru::settle_accepted(int accepted_rows, int top_k, std::span<const int32_t> ids,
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

SlotState LayerLru::slot_state(int slot) const noexcept {
    return (slot >= 0 && slot < capacity_slots_) ? slot_state_[static_cast<std::size_t>(slot)]
                                                 : SlotState::empty;
}

int LayerLru::slot_to_expert(int slot) const noexcept {
    return (slot >= 0 && slot < capacity_slots_) ? slot_to_expert_[static_cast<std::size_t>(slot)]
                                                 : -1;
}

uint64_t LayerLru::slot_stamp(int slot) const noexcept {
    return (slot >= 0 && slot < capacity_slots_) ? slot_stamp_[static_cast<std::size_t>(slot)] : 0;
}

int LayerLru::slot_looks(int slot) const noexcept {
    return (slot >= 0 && slot < capacity_slots_) ? slot_looks_[static_cast<std::size_t>(slot)] : 0;
}

int LayerLru::use_count(int expert) const noexcept {
    return (expert >= 0 && expert < experts_) ? use_count_[static_cast<std::size_t>(expert)] : 0;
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
            if (e >= 0 && e < experts) scores_out[static_cast<std::size_t>(e)] += weight;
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
                          return sa != sb ? sa > sb : a < b;
                      });
    out.resize(keep);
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
    std::vector<ExpertEpoch> expert_states;

    ActSlab x_slab;
    ActSlab act_slab;
    os::AlignedBuffer fused_partial_buf;

    struct EpochJob {
        weights::Expert host_expert{};
        weights::MoeShape shape{};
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
        weights::ActMode w13_act_kind = weights::ActMode::f32;
        weights::ActMode w2_act_kind = weights::ActMode::f32;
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
          x_slab(max_decode_rows, max_hidden, false, true),
          act_slab(max_pairs, max_inter, true, true),
          fused_partial_buf(static_cast<std::size_t>(kcpu::k_max_fused_parts) *
                                static_cast<std::size_t>(max_pairs) *
                                static_cast<std::size_t>(max_hidden) * sizeof(float),
                            64) {
        if (forced_isa.has_value()) {
            SEPPIA_CHECK(is_cpu_moe_isa_supported(features, *forced_isa),
                         "ExpertPool: forced_isa is not supported by host CPU");
        }
        const int max_dim = std::max(max_hidden, max_inter);
        for (int w = 0; w <= worker_count; ++w) {
            WorkerScratch& ws = scratches[static_cast<std::size_t>(w)];
            ws.tile = ActSlab(kcpu::k_spill_tile_nt, max_dim, true, false);
            ws.temp_gu_buf = os::AlignedBuffer(
                static_cast<std::size_t>(kcpu::k_spill_tile_nt) * 2u * max_inter * sizeof(float), 64);
            ws.temp_down_buf = os::AlignedBuffer(
                static_cast<std::size_t>(kcpu::k_spill_tile_nt) * max_hidden * sizeof(float), 64);
            ws.fused_acc_buf = os::AlignedBuffer(
                static_cast<std::size_t>(kcpu::k_spill_tile_nt) * 2u *
                    static_cast<std::size_t>(max_hidden) * sizeof(float),
                64);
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
        return forced_isa.value_or(pick_cpu_moe_isa(features));
    }

    void apply_up_act_row(kcpu::UpActMode act_mode, const float* gate, const float* up, int count,
                          float* dst, bool is_exl3) const noexcept {
        const EpochJob& job = job_line.job;
        if (job.use_avx2_act && !is_exl3) {
            kcpu::eval_up_act_row_avx2(act_mode, gate, up, count, job.shape.swiglu_limit,
                                       job.shape.act_clamp, dst);
        } else {
            kcpu::eval_up_act_row_scalar(act_mode, gate, up, count, job.shape.swiglu_limit,
                                         job.shape.act_clamp, dst, is_exl3);
        }
    }

    void run_gate_up_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        ExpertEpoch& epoch = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = epoch.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts, "ExpertPool: missed expert_id out of range");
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
            const kcpu::UpActMode act_mode = kcpu::resolve_up_act_mode(job.host_expert.gate_up, job.shape);
            const bool is_exl3 = (job.host_expert.w13_format == weights::QuantFormat::exl3);
            const bool shared_suh = is_shared_exl3_w13_suh(job.host_expert);
            const int total_w13_rows = weights::w13_rows(job.host_expert.gate_up, job.shape.inter);

            for (int p0 = 0; p0 < epoch.pair_count; p0 += kcpu::k_spill_tile_nt) {
                const int nt = std::min(kcpu::k_spill_tile_nt, epoch.pair_count - p0);
                kcpu::QuantMatvecArgs margs{};
                margs.format = job.host_expert.w13_format;
                margs.w_data = w13_e;
                margs.w_scale = w13_scale_e;
                margs.w_svh = w13_svh_e;
                margs.factor = w13_factor_e;
                margs.total_rows = total_w13_rows;
                margs.cols = job.shape.hidden;
                margs.exl3_bits = job.host_expert.exl3_w13_bits;
                margs.act = x_slab.gather_view(job.w13_act_kind, job.isa, job.x_host, ws.tile,
                                               epoch.row_indices, p0, nt, job.shape.hidden,
                                               job.x_q8_0_blocks, job.x_q8_k_blocks, w13_suh_e,
                                               shared_suh);
                margs.nt = nt;

                float* gu_tmp = ws.temp_gu_buf.as<float>();
                if (job.host_expert.gate_up == weights::GateUpLayout::nongated) {
                    margs.row_begin = c0;
                    margs.row_end = c1;
                    margs.y_out = gu_tmp;
                    margs.y_stride = chunk_cols;
                    dispatch_quant_matvec(job.isa, margs);
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_slab.f32.as<float>() +
                                     static_cast<std::size_t>(epoch.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        apply_up_act_row(act_mode, gu_tmp + static_cast<std::size_t>(t) * chunk_cols,
                                         nullptr, chunk_cols, dst, is_exl3);
                    }
                } else if (job.host_expert.gate_up == weights::GateUpLayout::interleaved) {
                    const int gu_rows = 2 * chunk_cols;
                    margs.row_begin = 2 * c0;
                    margs.row_end = 2 * c1;
                    margs.y_out = gu_tmp;
                    margs.y_stride = gu_rows;
                    dispatch_quant_matvec(job.isa, margs);
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_slab.f32.as<float>() +
                                     static_cast<std::size_t>(epoch.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        apply_up_act_row(act_mode, gu_tmp + static_cast<std::size_t>(t) * gu_rows,
                                         nullptr, chunk_cols, dst, is_exl3);
                    }
                } else {
                    float* g_tmp = gu_tmp;
                    float* u_tmp = gu_tmp + static_cast<std::size_t>(kcpu::k_spill_tile_nt) * chunk_cols;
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
                        float* dst = act_slab.f32.as<float>() +
                                     static_cast<std::size_t>(epoch.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        apply_up_act_row(act_mode, g_tmp + static_cast<std::size_t>(t) * chunk_cols,
                                         u_tmp + static_cast<std::size_t>(t) * chunk_cols,
                                         chunk_cols, dst, is_exl3);
                    }
                }
            }
        }

        if (epoch.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const auto* w2_suh_e = reinterpret_cast<const uint16_t*>(
                expert_plane_at(job.host_expert, job.plane_strides, 4u, e));
            for (int p = 0; p < epoch.pair_count; ++p) {
                const int pid = epoch.pair_indices[p];
                const float* src =
                    act_slab.f32.as<float>() + static_cast<std::size_t>(pid) * job.shape.inter;
                act_slab.prepare_row(job.w2_act_kind, job.isa, pid, src, job.shape.inter,
                                     job.act_q8_0_blocks, job.act_q8_k_blocks, w2_suh_e);
            }
            epoch.ready.store(1, std::memory_order_release);
        }
    }

    void run_down_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        const ExpertEpoch& epoch = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = epoch.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts, "ExpertPool: missed expert_id out of range");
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
        const std::size_t w2_row_bytes =
            (job.host_expert.w2_format == weights::QuantFormat::exl3)
                ? (w2_stride / static_cast<std::size_t>(job.shape.hidden))
                : (static_cast<std::size_t>(job.shape.inter /
                                            weights::format_spec(job.host_expert.w2_format).qk) *
                   weights::format_spec(job.host_expert.w2_format).block_bytes);
        const std::size_t warm_off =
            std::min(static_cast<std::size_t>(r0) * w2_row_bytes, w2_stride);
        const std::size_t warm_bytes =
            std::min(static_cast<std::size_t>(chunk_rows) * w2_row_bytes, w2_stride - warm_off);

        if (!warm_down_until_ready(w2_e + warm_off, warm_bytes, epoch.ready, done_line.epoch_abort)) {
            return;
        }

        WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
        float* d_tmp = ws.temp_down_buf.as<float>();

        for (int p0 = 0; p0 < epoch.pair_count; p0 += kcpu::k_spill_tile_nt) {
            const int nt = std::min(kcpu::k_spill_tile_nt, epoch.pair_count - p0);
            kcpu::QuantMatvecArgs margs{};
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
            margs.act = act_slab.gather_view(job.w2_act_kind, job.isa, act_slab.f32.as<float>(),
                                             ws.tile, epoch.pair_indices, p0, nt, job.shape.inter,
                                             job.act_q8_0_blocks, job.act_q8_k_blocks, nullptr,
                                             true);
            margs.nt = nt;
            margs.y_stride = chunk_rows;

            if (nt == 1) {
                const int pid = epoch.pair_indices[p0];
                margs.y_out =
                    job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0;
                dispatch_quant_matvec(job.isa, margs);
                continue;
            }
            margs.y_out = d_tmp;
            dispatch_quant_matvec(job.isa, margs);
            for (int t = 0; t < nt; ++t) {
                const int pid = epoch.pair_indices[p0 + t];
                std::memcpy(job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0,
                            d_tmp + static_cast<std::size_t>(t) * chunk_rows,
                            static_cast<std::size_t>(chunk_rows) * sizeof(float));
            }
        }
    }

    void run_fused_col_g32_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        ExpertEpoch& epoch = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = epoch.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts, "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w13 != nullptr && job.host_expert.w2 != nullptr,
                     "ExpertPool: null host expert weight pointer");

        const int total_groups = job.shape.inter / kcpu::k_mxfp4_qk;
        const int g0 = (total_groups * part_idx) / job.pf;
        const int g1 = (total_groups * (part_idx + 1)) / job.pf;
        const auto* const w1_e = expert_plane_at(job.host_expert, job.plane_strides, 0u, e);
        const auto* const w2_e = expert_plane_at(job.host_expert, job.plane_strides, 3u, e);

        WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
        const std::size_t half_d = static_cast<std::size_t>(job.shape.hidden / 2);
        const std::size_t plane_floats = static_cast<std::size_t>(kcpu::k_spill_tile_nt) * half_d;
        float* const acc_base = ws.fused_acc_buf.as<float>();
        const kcpu::FusedColG32Scratch fsc{
            .out_even = acc_base,
            .out_odd = acc_base + plane_floats,
            .grp_even = acc_base + 2u * plane_floats,
            .grp_odd = acc_base + 3u * plane_floats,
        };

        const bool is_bf16_path =
            (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);
        const std::size_t part_base_pairs =
            static_cast<std::size_t>(part_idx) * static_cast<std::size_t>(max_pairs);

        for (int p0 = 0; p0 < epoch.pair_count; p0 += kcpu::k_spill_tile_nt) {
            const int nt = std::min(kcpu::k_spill_tile_nt, epoch.pair_count - p0);
            const uint16_t* x_bf16_ptr =
                is_bf16_path
                    ? gather_indexed_tile(x_slab.bf16.as<uint16_t>(), ws.tile.bf16.as<uint16_t>(),
                                          epoch.row_indices, p0, nt, job.shape.hidden)
                    : nullptr;
            const float* x_f32_ptr =
                is_bf16_path ? nullptr
                             : gather_indexed_tile(job.x_host, ws.tile.f32.as<float>(),
                                                   epoch.row_indices, p0, nt, job.shape.hidden);

            const bool direct_out = (job.pf == 1 && nt == 1);
            float* const dst_tile =
                direct_out ? (job.out_host +
                              static_cast<std::size_t>(epoch.pair_indices[p0]) * job.shape.hidden)
                           : ws.temp_down_buf.as<float>();

            if (job.isa == CpuMoeIsa::avx512_bf16) {
                kcpu::fused_sqrelu_mxfp4_col_g32_avx512_bf16(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_bf16_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else if (job.isa == CpuMoeIsa::avx512_vnni) {
                kcpu::fused_sqrelu_mxfp4_col_g32_avx512_f32(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_f32_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else if (job.isa == CpuMoeIsa::avx2 || job.isa == CpuMoeIsa::avx2_vnni) {
                kcpu::fused_sqrelu_mxfp4_col_g32_avx2(w1_e, w2_e, job.shape.hidden, g0, g1,
                                                      job.shape.act_clamp, x_f32_ptr, nt, fsc,
                                                      dst_tile, job.shape.hidden);
            } else {
                kcpu::fused_sqrelu_mxfp4_col_g32_scalar(w1_e, w2_e, job.shape.hidden, g0, g1,
                                                        job.shape.act_clamp, x_bf16_ptr, nt, fsc,
                                                        dst_tile, job.shape.hidden);
            }

            if (!direct_out) {
                for (int t = 0; t < nt; ++t) {
                    const int pid = epoch.pair_indices[p0 + t];
                    const float* const src =
                        dst_tile + static_cast<std::size_t>(t) * job.shape.hidden;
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

        if (job.pf > 1 && epoch.parts_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const float* const partials = fused_partial_buf.as<float>();
            const std::size_t hidden_u = static_cast<std::size_t>(job.shape.hidden);
            for (int p = 0; p < epoch.pair_count; ++p) {
                const int pid = epoch.pair_indices[p];
                float* const out = job.out_host + static_cast<std::size_t>(pid) * hidden_u;
                std::memcpy(out, partials + static_cast<std::size_t>(pid) * hidden_u,
                            hidden_u * sizeof(float));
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
        const int gu_total = job.n_missed * job.pg;
        for (;;) {
            if (done_line.epoch_abort.load(std::memory_order_acquire) != 0) return;
            const int task = ticket_line.next_task.fetch_add(1, std::memory_order_relaxed);
            if (task >= job.total_tasks) return;
            if (job.use_fused_col_g32) {
                run_fused_col_g32_task(worker_idx, task / job.pf, task % job.pf);
            } else if (task < gu_total) {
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
            spin_then_sleep(
                [&]() noexcept {
                    return wake_line.generation.load(std::memory_order_acquire) != seen_gen ||
                           wake_line.stop.load(std::memory_order_acquire);
                },
                k_worker_spin_us, sleep_sync.mu, sleep_sync.cv_work,
                [this]() noexcept {
                    wake_line.sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                },
                [this]() noexcept {
                    wake_line.sleeping_workers.fetch_sub(1, std::memory_order_acq_rel);
                });
            const uint64_t cur = wake_line.generation.load(std::memory_order_acquire);
            if (wake_line.stop.load(std::memory_order_acquire) && cur == seen_gen) return;
            seen_gen = cur;

            const core::ScopeExit done_exit([this, cur]() noexcept {
                if (done_line.remaining_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    done_line.done_generation.store(cur, std::memory_order_seq_cst);
                    if (done_line.caller_sleeping.load(std::memory_order_seq_cst)) {
                        {
                            std::lock_guard lk(sleep_sync.mu);
                        }
                        sleep_sync.cv_done.notify_one();
                    }
                }
            });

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

void ExpertPool::run_layer(const weights::Expert& host_expert, const weights::MoeShape& shape,
                           std::size_t w13_stride_bytes, std::size_t w2_stride_bytes, int rows,
                           std::span<const int32_t> ids_host, std::span<const float> x_host,
                           std::span<float> out_host) {
    const std::array<std::size_t, k_spill_planes> strides{
        w13_stride_bytes, 0, 0, w2_stride_bytes, 0, 0, 0, 0,
    };
    run_layer(host_expert, shape, strides, rows, ids_host, x_host, out_host);
}

void ExpertPool::run_layer(const weights::Expert& host_expert, const weights::MoeShape& shape,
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
    const bool use_fused_col_g32 = host_expert.w2_layout == weights::ExpertLayout::mxfp4_col_g32;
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
                ExpertEpoch& epoch = impl_->expert_states[static_cast<std::size_t>(found)];
                epoch.expert_id = e;
                epoch.pair_count = 0;
            }
            ExpertEpoch& epoch = impl_->expert_states[static_cast<std::size_t>(found)];
            SEPPIA_CHECK(epoch.pair_count < k_spill_max_decode_rows,
                         "ExpertPool::run_layer: expert pair count overflow");
            epoch.pair_indices[epoch.pair_count] = pid;
            epoch.row_indices[epoch.pair_count] = r;
            ++epoch.pair_count;
        }
    }
    if (n_missed == 0) return;

    const CpuMoeIsa isa = impl_->resolve_isa();
    const weights::ActMode w13_act_kind =
        kcpu::act_kind_for(host_expert.w13_format, prefer_bf16_act(isa, host_expert.w13_format));
    const weights::ActMode w2_act_kind =
        kcpu::act_kind_for(host_expert.w2_format, prefer_bf16_act(isa, host_expert.w2_format));
    const int x_q8_0_blocks = (shape.hidden + 31) / 32;
    const int x_q8_k_blocks = shape.hidden / 256;
    const int act_q8_0_blocks = (shape.inter + 31) / 32;
    const int act_q8_k_blocks = shape.inter / 256;
    const uint16_t* shared_suh = is_shared_exl3_w13_suh(host_expert)
                                     ? static_cast<const uint16_t*>(host_expert.w13_scale)
                                     : nullptr;

    for (int r = 0; r < rows; ++r) {
        if (row_needed[static_cast<std::size_t>(r)] == 0) continue;
        const float* src = x_host.data() + static_cast<std::size_t>(r) * shape.hidden;
        impl_->x_slab.prepare_row(w13_act_kind, isa, r, src, shape.hidden, x_q8_0_blocks,
                                  x_q8_k_blocks, shared_suh);
    }

    const weights::FormatSpec w13_spec = weights::format_spec(host_expert.w13_format);
    const weights::FormatSpec w2_spec = weights::format_spec(host_expert.w2_format);
    const int gu_row_align =
        (w13_spec.group_rows > 1 && host_expert.gate_up == weights::GateUpLayout::interleaved)
            ? std::max(1, w13_spec.group_rows / 2)
            : std::max(1, w13_spec.group_rows);
    const int down_row_align = std::max(1, w2_spec.group_rows);

    const int active_threads = impl_->worker_count + 1;
    int pg = 1;
    int pd = 1;
    int pf = 1;
    int total_tasks = 0;
    if (use_fused_col_g32) {
        const int total_groups = shape.inter / kcpu::k_mxfp4_qk;
        pf = (n_missed >= active_threads && (n_missed % active_threads) == 0)
                 ? 1
                 : std::clamp((active_threads * 3 + n_missed - 1) / n_missed, 1,
                              std::min(kcpu::k_max_fused_parts, total_groups));
        for (int m = 0; m < n_missed; ++m) {
            impl_->expert_states[static_cast<std::size_t>(m)].parts_left.store(
                pf, std::memory_order_relaxed);
        }
        total_tasks = n_missed * pf;
    } else {
        const int max_pg = std::max(1, shape.inter / std::max(16, gu_row_align));
        const int max_pd = std::max(1, shape.hidden / std::max(16, down_row_align));
        pg = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1, max_pg);
        pd = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1, max_pd);
        for (int m = 0; m < n_missed; ++m) {
            ExpertEpoch& epoch = impl_->expert_states[static_cast<std::size_t>(m)];
            epoch.gu_left.store(pg, std::memory_order_relaxed);
            epoch.ready.store(0, std::memory_order_relaxed);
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

    spin_then_sleep(
        [&]() noexcept {
            return impl_->done_line.done_generation.load(std::memory_order_acquire) == next_gen;
        },
        k_caller_spin_us, impl_->sleep_sync.mu, impl_->sleep_sync.cv_done,
        [this]() noexcept { impl_->done_line.caller_sleeping.store(true, std::memory_order_seq_cst); },
        [this]() noexcept {
            impl_->done_line.caller_sleeping.store(false, std::memory_order_release);
        });
    if (impl_->epoch_err) std::rethrow_exception(impl_->epoch_err);
}

}  // namespace seppia::moe
