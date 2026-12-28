#pragma once

#include "core/checked.h"
#include "core/os.h"
#include "mem/layout.h"
#include "seppia/expert_types.h"
#include "weights/repack_mxfp4.h"
#include "seppia/weights.h"

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models {

inline constexpr int k_max_pool_workers = 32;
inline constexpr int k_spill_max_decode_rows = 32;

constexpr int spill_decode_wave_rows(int total_rows, int row_offset) noexcept {
    if (row_offset < 0 || row_offset >= total_rows) return 0;
    const int rem = total_rows - row_offset;
    return rem < k_spill_max_decode_rows ? rem : k_spill_max_decode_rows;
}
inline constexpr int k_spill_tile_nt = 8;
inline constexpr int k_spill_prefill_stage_wave_slots = 48;
inline constexpr std::size_t k_spill_pe128_tail_tokens = 256;
inline constexpr std::size_t k_spill_planes = 8;

constexpr const void* expert_plane_ptr(const kernels::Expert& ex, std::size_t plane) noexcept {
    switch (plane) {
        case 0: return ex.w13;
        case 1: return ex.w13_scale;
        case 2: return ex.w13_factor;
        case 3: return ex.w2;
        case 4: return ex.w2_scale;
        case 5: return ex.w2_factor;
        case 6: return ex.w13_svh;
        case 7: return ex.w2_svh;
        default: return nullptr;
    }
}

constexpr void set_expert_plane_ptr(kernels::Expert& ex, std::size_t plane,
                                    const void* ptr) noexcept {
    switch (plane) {
        case 0: ex.w13 = ptr; break;
        case 1: ex.w13_scale = ptr; break;
        case 2: ex.w13_factor = static_cast<const float*>(ptr); break;
        case 3: ex.w2 = ptr; break;
        case 4: ex.w2_scale = ptr; break;
        case 5: ex.w2_factor = static_cast<const float*>(ptr); break;
        case 6: ex.w13_svh = ptr; break;
        case 7: ex.w2_svh = ptr; break;
        default: break;
    }
}

constexpr bool is_shared_exl3_w13_suh(const kernels::Expert& ex) noexcept {
    return ex.w13_format == weights::QuantFormat::exl3 &&
           (ex.exl3_flags & weights::k_exl3_flag_shared_w13_suh) != 0u;
}

constexpr bool supports_cpu_miss_compute_format(weights::QuantFormat fmt,
                                                weights::ExpertLayout layout) noexcept {
    switch (fmt) {
        case weights::QuantFormat::mxfp4:
            return layout == weights::ExpertLayout::row_major ||
                   layout == weights::ExpertLayout::mxfp4_col_g32;
        case weights::QuantFormat::nvfp4:
        case weights::QuantFormat::mxfp8:
        case weights::QuantFormat::bf16:
        case weights::QuantFormat::fp8:
        case weights::QuantFormat::fp8_block:
        case weights::QuantFormat::int8:
        case weights::QuantFormat::q4_0:
        case weights::QuantFormat::q5_0:
        case weights::QuantFormat::q8_0:
        case weights::QuantFormat::q2_k:
        case weights::QuantFormat::q3_k:
        case weights::QuantFormat::q4_k:
        case weights::QuantFormat::q5_k:
        case weights::QuantFormat::q6_k:
        case weights::QuantFormat::iq4_nl:
        case weights::QuantFormat::iq4_xs:
        case weights::QuantFormat::exl3:
        case weights::QuantFormat::q4_1:
        case weights::QuantFormat::q5_1:
        case weights::QuantFormat::q2_0:
        case weights::QuantFormat::iq1_s:
        case weights::QuantFormat::iq1_m:
        case weights::QuantFormat::iq2_xxs:
        case weights::QuantFormat::iq2_xs:
        case weights::QuantFormat::iq2_s:
        case weights::QuantFormat::iq3_xxs:
        case weights::QuantFormat::iq3_s:
        case weights::QuantFormat::mxfp8_block32:
            return layout == weights::ExpertLayout::row_major;
        case weights::QuantFormat::f32:
        case weights::QuantFormat::f16:
        case weights::QuantFormat::fp8_e5m2:
        case weights::QuantFormat::mxfp6_e3m2:
        case weights::QuantFormat::mxfp6_e2m3:
        case weights::QuantFormat::int4:
        case weights::QuantFormat::aqlm:
        case weights::QuantFormat::tq1_0:
        case weights::QuantFormat::tq2_0:
        case weights::QuantFormat::q8_1:
        case weights::QuantFormat::q8_k:
            return false;
    }
    return false;
}

constexpr bool supports_cpu_miss_compute_layer(weights::QuantFormat w13_fmt,
                                               weights::ExpertLayout w13_layout,
                                               weights::QuantFormat w2_fmt,
                                               weights::ExpertLayout w2_layout,
                                               weights::GateUpLayout gate_up, int hidden,
                                               int inter, uint8_t exl3_w13_bits = 0,
                                               uint8_t exl3_w2_bits = 0,
                                               uint8_t exl3_codebook = 0,
                                               uint8_t exl3_flags = 0,
                                               bool require_shared_w13_suh = true) noexcept {
    if (hidden <= 0 || inter <= 0) return false;
    if (!supports_cpu_miss_compute_format(w13_fmt, w13_layout) ||
        !supports_cpu_miss_compute_format(w2_fmt, w2_layout)) {
        return false;
    }
    if (w13_layout == weights::ExpertLayout::mxfp4_col_g32) return false;
    if (w2_layout == weights::ExpertLayout::mxfp4_col_g32 &&
        (w13_fmt != weights::QuantFormat::mxfp4 || (hidden % 64) != 0 || (inter % 32) != 0)) {
        return false;
    }
    const uint8_t exl3_req_flags =
        require_shared_w13_suh
            ? static_cast<uint8_t>(weights::k_exl3_flag_moe_strips |
                                   weights::k_exl3_flag_shared_w13_suh)
            : weights::k_exl3_flag_moe_strips;
    const auto check_matrix = [&](weights::QuantFormat fmt, bool is_w13, int rows, int cols,
                                  uint8_t exl3_bits) noexcept -> bool {
        const weights::FormatSpec spec = weights::format_spec(fmt);
        if (spec.qk <= 0 || spec.group_rows <= 0) return false;
        if ((cols % spec.qk) != 0 || (rows % spec.group_rows) != 0) return false;
        if (fmt == weights::QuantFormat::fp8_block ||
            fmt == weights::QuantFormat::mxfp8_block32) {
            if ((hidden % spec.group_rows) != 0 || (inter % spec.group_rows) != 0) return false;
            if (is_w13 && gate_up != weights::GateUpLayout::split) return false;
        }
        if (fmt == weights::QuantFormat::exl3) {
            if ((hidden % 128) != 0 || (inter % 128) != 0) return false;
            if (exl3_bits != 2u && exl3_bits != 3u && exl3_bits != 4u) return false;
            if (exl3_codebook != static_cast<uint8_t>(weights::Exl3Codebook::mcg)) return false;
            if ((exl3_flags & exl3_req_flags) != exl3_req_flags) return false;
        }
        return true;
    };
    const int up_rows = kernels::w13_rows(gate_up, inter);
    return check_matrix(w13_fmt, true, up_rows, hidden, exl3_w13_bits) &&
           check_matrix(w2_fmt, false, hidden, inter, exl3_w2_bits);
}

inline std::size_t measure_spill_hybrid_stage_bytes(
    std::span<const gpu::LayerExpertFootprint> layers, std::span<const int> offloaded_slots) {
    if (layers.size() != offloaded_slots.size()) {
        throw std::invalid_argument("spill: layer and offloaded slot counts differ");
    }
    std::array<std::size_t, k_spill_planes> max_miss_plane_bytes{};
    std::size_t table_bytes = 0;
    bool has_offloaded = false;
    for (std::size_t idx = 0; idx < layers.size(); ++idx) {
        const gpu::LayerExpertFootprint& layer = layers[idx];
        const int offloaded = std::min(offloaded_slots[idx], k_spill_prefill_stage_wave_slots);
        if (offloaded <= 0) continue;
        has_offloaded = true;
        const std::size_t plane_count =
            std::min(max_miss_plane_bytes.size(), layer.plane_strides.size());
        bool has_plane_stride = false;
        for (std::size_t plane_idx = 0; plane_idx < plane_count; ++plane_idx) {
            if (layer.plane_strides[plane_idx] == 0u) continue;
            has_plane_stride = true;
            max_miss_plane_bytes[plane_idx] = std::max(
                max_miss_plane_bytes[plane_idx],
                checked::mul(offloaded, layer.plane_strides[plane_idx]));
        }
        if (!has_plane_stride && layer.expert_slab_bytes > 0u) {
            max_miss_plane_bytes[0] = std::max(
                max_miss_plane_bytes[0],
                checked::mul(offloaded, layer.expert_slab_bytes));
        }
        const std::size_t tab_elems = checked::mul(std::size_t{2}, layer.experts);
        const std::size_t pe128_elems = checked::mul(k_spill_pe128_tail_tokens, layer.top_k);
        const std::size_t log_elems = checked::mul(k_spill_max_decode_rows, layer.top_k);
        const std::size_t map_elems =
            checked::add(tab_elems, checked::add(pe128_elems, log_elems));
        table_bytes = checked::add(table_bytes, checked::mul(map_elems, sizeof(std::int32_t)));
    }
    if (!has_offloaded) return 0;
    std::size_t total_bytes = checked::add(table_bytes, std::size_t{2} * sizeof(std::uint32_t));
    for (const std::size_t plane_bytes : max_miss_plane_bytes) {
        total_bytes = checked::add(total_bytes, checked::mul(2u, plane_bytes));
    }
    return total_bytes;
}

enum class SlotState : uint8_t {
    empty = 0,
    resident = 1,
    in_flight = 2,
};

enum class CpuMoeIsa : uint8_t {
    scalar = 0,
    avx2 = 1,
    avx2_vnni = 2,
    avx512_vnni = 3,
    avx512_bf16 = 4,
};

struct LruConfig {
    int admit_uses = 2;
    int use_half_life_tokens = 128;
    int victim_half_life_tokens = 256;
    int admit_margin = 2;
    int max_claims_per_row = 128;
    int look_cap = 15;
};
static_assert(std::is_trivially_copyable_v<LruConfig>);

struct PromoClaim {
    int layer = 0;
    int new_expert = -1;
    int evicted_expert = -1;
    int dst_slot = -1;
};
static_assert(std::is_trivially_copyable_v<PromoClaim>);

class LayerLruState {
  public:
    LayerLruState() = default;
    LayerLruState(int experts, int slots, LruConfig cfg = {});

    void reset(int experts, int slots, LruConfig cfg = {});
    void seed_initial(int live_slots);
    void seed_experts(std::span<const int32_t> experts);
    void warm_slot(int slot, int32_t expert);
    void resize_live_slots(int new_live_slots);

    void begin_spec_window();
    void observe_window(int rows, int top_k, std::span<const int32_t> ids, int layer_id,
                        std::vector<PromoClaim>& claims_out);
    void land_claim(const PromoClaim& claim);
    void cancel_in_flight();
    void settle_accepted(int accepted_rows, int top_k, std::span<const int32_t> ids,
                         int layer_id = 0, std::vector<PromoClaim>* claims_out = nullptr);

    std::span<const int32_t> expert_to_slot() const noexcept { return expert_to_slot_; }
    SlotState slot_state(int slot) const noexcept;
    int slot_to_expert(int slot) const noexcept;
    uint64_t slot_stamp(int slot) const noexcept;
    int slot_looks(int slot) const noexcept;
    int use_count(int expert) const noexcept;

    bool is_dirty() const noexcept { return is_dirty_; }
    void clear_dirty() noexcept { is_dirty_ = false; }
    bool has_promo_in_flight() const noexcept { return promo_in_flight_; }
    int live_slots() const noexcept { return live_slots_; }
    int capacity_slots() const noexcept { return capacity_slots_; }
    int experts() const noexcept { return experts_; }

  private:
    void advance_decay_and_stamp(int rows, int top_k, std::span<const int32_t> ids,
                                 bool allow_claims, int layer_id,
                                 std::vector<PromoClaim>* claims_out);

    int experts_ = 0;
    int capacity_slots_ = 0;
    int live_slots_ = 0;
    LruConfig cfg_{};
    uint64_t stamp_clock_ = 0;
    uint64_t tokens_seen_ = 0;
    uint64_t next_use_decay_tokens_ = 0;
    uint64_t next_victim_decay_tokens_ = 0;
    bool is_dirty_ = false;
    bool promo_in_flight_ = false;

    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<SlotState> slot_state_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<int> slot_looks_;
    std::vector<int> use_count_;
    std::vector<uint8_t> scratch_in_window_;

    bool has_spec_snapshot_ = false;
    uint64_t snap_stamp_clock_ = 0;
    uint64_t snap_tokens_seen_ = 0;
    uint64_t snap_next_use_decay_tokens_ = 0;
    uint64_t snap_next_victim_decay_tokens_ = 0;
    std::vector<uint64_t> snap_slot_stamp_;
    std::vector<int> snap_slot_looks_;
    std::vector<int> snap_use_count_;
};

void compute_pe128_scores(int experts, int tokens, int top_k, std::span<const int32_t> ids,
                          std::vector<float>& scores_out);
std::vector<int32_t> rank_experts_pe128(std::span<const float> scores, int limit);

struct ExpertPoolPlan {
    int worker_count = 1;
    int pinned_numa_node = -1;
    bool is_numa_pinned = false;
    std::vector<std::vector<int>> worker_cpu_sets;
};

ExpertPoolPlan plan_expert_pool(const os::CpuTopology& topo, int gpu_numa_node,
                                std::size_t host_expert_bytes, std::size_t gpu_numa_free_bytes,
                                bool is_gpu_numa_allowed) noexcept;

struct HostComputeProbe {
    double dram_gbps = 0.0;
    double cpu_gflops = 0.0;
};
static_assert(std::is_trivially_copyable_v<HostComputeProbe>);

HostComputeProbe probe_host_compute(int worker_count);

struct CrossoverInput {
    double dram_gbps = 0.0;
    double pcie_h2d_gbps = 0.0;
    double hbm_gbps = 0.0;
    double cpu_gflops = 0.0;
    double hit_rate = 0.5;
    int experts = 128;
    int top_k = 8;
    int hidden = 2048;
    std::size_t expert_slab_bytes = 0;
    double eff_bytes_per_weight = 17.0 / 32.0;
};
static_assert(std::is_trivially_copyable_v<CrossoverInput>);

int compute_crossover_tokens(const CrossoverInput& in) noexcept;
bool should_stage_spill_prefill(int prompt_tokens, int crossover_tokens) noexcept;
bool is_pinned_hybrid_spill_profitable(const CrossoverInput& in) noexcept;

CpuMoeIsa select_cpu_moe_isa(const os::CpuFeatures& features) noexcept;
bool is_cpu_moe_isa_supported(const os::CpuFeatures& features, CpuMoeIsa isa) noexcept;
std::pair<int, int> partition_rows_quarter_tail(int total_rows, int parts, int part_idx,
                                                int row_align = 1) noexcept;

void convert_row_bf16(const float* src, int cols, uint16_t* dst) noexcept;

enum class UpActMode : uint8_t {
    nongated_sqrelu_tanh = 0,
    gated_interleaved = 1,
    gated_interleaved_softcap = 2,
    gated_split = 3,
    gated_split_softcap = 4,
};

constexpr UpActMode resolve_up_act_mode(weights::GateUpLayout layout,
                                        const weights::MoeShape& shape) noexcept {
    if (layout == weights::GateUpLayout::nongated) return UpActMode::nongated_sqrelu_tanh;
    if (layout == weights::GateUpLayout::split) {
        return shape.softcap_act ? UpActMode::gated_split_softcap : UpActMode::gated_split;
    }
    return shape.softcap_act ? UpActMode::gated_interleaved_softcap : UpActMode::gated_interleaved;
}

float eval_up_act_host(UpActMode mode, float gate, float up, float swiglu_limit,
                       float act_clamp, bool is_exl3 = false) noexcept;

std::size_t required_expert_plane_bytes(const kernels::Expert& ex, const kernels::MoeShape& shape,
                                        std::size_t plane) noexcept;
void validate_expert_planes(const kernels::Expert& ex, const kernels::MoeShape& shape,
                            const std::array<std::size_t, k_spill_planes>& plane_strides,
                            bool require_shared_w13_suh);

struct HostSpanMapping {
    const void* device_ptr = nullptr;
    const void* host_ptr = nullptr;
    std::size_t bytes = 0;
};
static_assert(std::is_trivially_copyable_v<HostSpanMapping>);

bool resolve_host_expert_planes(std::span<const HostSpanMapping> mappings,
                                const kernels::Expert& dev_expert, const kernels::MoeShape& shape,
                                kernels::Expert& host_expert_out,
                                std::array<std::size_t, k_spill_planes>& plane_strides_out);

using weights::repack_mxfp4_even_odd_to_col_g32;
using weights::repack_mxfp4_experts_col_g32_inplace;
using weights::repack_mxfp4_row_to_col_g32;

namespace detail {

inline constexpr std::size_t k_mxfp4_block_bytes = 17;
inline constexpr int k_mxfp4_qk = 32;
inline constexpr int k_max_fused_parts = 4;

struct FusedColG32Scratch {
    float* out_even = nullptr;
    float* out_odd = nullptr;
    float* grp_even = nullptr;
    float* grp_odd = nullptr;
};
static_assert(std::is_trivially_copyable_v<FusedColG32Scratch>);

static inline int gather_col_g32_active_cols(const uint8_t* grp_cols, int half_d,
                                             const float (&act_row)[k_mxfp4_qk], uint32_t mask,
                                             const uint8_t* (&col_ptrs)[k_mxfp4_qk],
                                             float (&act_vals)[k_mxfp4_qk]) noexcept {
    int count = 0;
    while (mask != 0u) {
        const int k = std::countr_zero(mask);
        mask &= (mask - 1u);
        col_ptrs[count] = grp_cols + static_cast<std::size_t>(k) * half_d;
        act_vals[count] = act_row[k];
        ++count;
    }
    return count;
}

static inline int gather_active_tokens(const uint32_t (&nz_mask_t)[k_spill_tile_nt], int nt, int k,
                                       int (&active_ts)[k_spill_tile_nt]) noexcept {
    int count = 0;
    const uint32_t k_bit = uint32_t{1} << static_cast<unsigned>(k);
    for (int t = 0; t < nt; ++t) {
        if ((nz_mask_t[t] & k_bit) != 0u) active_ts[count++] = t;
    }
    return count;
}

static inline int gather_flagged_tokens(const bool (&flags)[k_spill_tile_nt], int nt,
                                        int (&out_ts)[k_spill_tile_nt]) noexcept {
    int count = 0;
    for (int t = 0; t < nt; ++t) {
        if (flags[t]) out_ts[count++] = t;
    }
    return count;
}

constexpr std::array<float, 256> make_e8m0_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t u = (i == 0xFF) ? 0x7FC00000u
                         : (i == 0x00) ? 0x00400000u
                                       : (static_cast<uint32_t>(i) << 23);
        lut[static_cast<std::size_t>(i)] = std::bit_cast<float>(u);
    }
    return lut;
}

constexpr std::array<float, 256> make_e8m0_half_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t u = (i == 0xFF) ? 0x7FC00000u
                         : (i < 2)     ? (0x00200000u << static_cast<unsigned>(i))
                                       : (static_cast<uint32_t>(i - 1) << 23);
        lut[static_cast<std::size_t>(i)] = std::bit_cast<float>(u);
    }
    return lut;
}

inline constexpr std::array<float, 256> k_e8m0_lut = make_e8m0_lut();
inline constexpr std::array<float, 256> k_e8m0_half_lut = make_e8m0_half_lut();

alignas(16) inline constexpr int8_t k_mxfp4_s8_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

void mxfp4_matvec_scalar_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept;
void mxfp4_matvec_scalar_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept;
void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const float* x_f32, int nt, float* y_out, int y_stride) noexcept;
void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept;
void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept;
void eval_up_act_row_avx2(UpActMode mode, const float* gate, const float* up, int count,
                          float swiglu_limit, float act_clamp, float* dst) noexcept;

void fused_sqrelu_mxfp4_col_g32_scalar(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                       int g_begin, int g_end, float act_clamp,
                                       const uint16_t* x_bf16, int nt,
                                       const FusedColG32Scratch& scratch, float* out_f32,
                                       int out_stride) noexcept;
void fused_sqrelu_mxfp4_col_g32_avx2(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                     int g_begin, int g_end, float act_clamp,
                                     const float* x_f32, int nt,
                                     const FusedColG32Scratch& scratch, float* out_f32,
                                     int out_stride) noexcept;
void fused_sqrelu_mxfp4_col_g32_avx512_f32(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                           int g_begin, int g_end, float act_clamp,
                                           const float* x_f32, int nt,
                                           const FusedColG32Scratch& scratch, float* out_f32,
                                           int out_stride) noexcept;
void fused_sqrelu_mxfp4_col_g32_avx512_bf16(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                            int g_begin, int g_end, float act_clamp,
                                            const uint16_t* x_bf16, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride) noexcept;

bool warm_down_until_ready(const uint8_t* ptr, std::size_t bytes,
                           const std::atomic<uint8_t>& ready,
                           const std::atomic<uint8_t>& epoch_abort) noexcept;

}  // namespace detail

class ExpertPool {
  public:
    ExpertPool(const ExpertPoolPlan& plan, int max_hidden, int max_inter,
               int max_decode_rows = k_spill_max_decode_rows, int max_top_k = 16,
               std::optional<CpuMoeIsa> forced_isa = std::nullopt);
    ~ExpertPool() noexcept;

    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;
    ExpertPool(ExpertPool&&) = delete;
    ExpertPool& operator=(ExpertPool&&) = delete;

    void run_layer(const kernels::Expert& host_expert, const kernels::MoeShape& shape,
                   const std::array<std::size_t, k_spill_planes>& plane_strides, int rows,
                   std::span<const int32_t> ids_host, std::span<const float> x_host,
                   std::span<float> out_host);
    void run_layer(const kernels::Expert& host_expert, const kernels::MoeShape& shape,
                   std::size_t w13_stride_bytes, std::size_t w2_stride_bytes, int rows,
                   std::span<const int32_t> ids_host, std::span<const float> x_host,
                   std::span<float> out_host);

    int worker_count() const noexcept;
    CpuMoeIsa active_isa(int rows = 1) const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::models
