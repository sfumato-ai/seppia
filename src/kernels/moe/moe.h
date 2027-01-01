#pragma once

#include "core/check.h"
#include "core/math.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "weights/tile_layout.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {

inline constexpr int k_max_decode_m = weights::k_moe_max_decode_m;
inline constexpr int k_mxfp4_max_decode_m = weights::k_moe_mxfp4_max_decode_m;
inline constexpr int k_mxfp4_max_slots = weights::k_moe_mxfp4_max_slots;
inline constexpr int k_nvfp4_max_decode_m = weights::k_moe_nvfp4_max_decode_m;
inline constexpr int k_nvfp4_max_slots = weights::k_moe_nvfp4_max_slots;
inline constexpr int k_s8tc_max_decode_m = weights::k_moe_s8tc_max_decode_m;
inline constexpr int k_s8tc_max_slots = weights::k_moe_s8tc_max_slots;
inline constexpr int k_exl3_moe_max_m = weights::k_exl3_moe_max_m;
inline constexpr int k_exl3_moe_max_topk = weights::k_exl3_moe_max_topk;
inline constexpr int k_exl3_v2_wave_slots = weights::k_exl3_v2_wave_slots;
inline constexpr int k_tile_rows_decode = weights::k_moe_tile_rows_decode;
inline constexpr int k_max_batch_decode_m = 32;
inline constexpr std::size_t k_workspace_align_bytes = 256;

using weights::can_split_moe_fill;
using weights::MoeDecodeCaps;
using weights::MoeSplitFillCaps;
using weights::dispatch_moe_s8tc_fmt;
using weights::Exl3Codebook;
using weights::Expert;
using weights::ExpertLayout;
using weights::GateUpLayout;
using weights::is_supported_exl3_moe_bits;
using weights::is_supported_moe_act_layout;
using weights::k_exl3_flag_moe_strips;
using weights::k_exl3_flag_shared_gu_suh;
using weights::k_exl3_flag_shared_w13_suh;
using weights::k_exl3_flag_strips;
using weights::k_exl3_mcg_mult;
using weights::moe_s8tc_block_bytes;
using weights::moe_s8tc_ql_sub;
using weights::moe_s8tc_tile_bytes;
using weights::MoeS8tcTile;
using weights::MoeS8tcTileIQ4_XS;
using weights::MoeS8tcTileQ2_K;
using weights::MoeS8tcTileQ3_K;
using weights::MoeS8tcTileQ4_K;
using weights::PrefillMissStage;
using weights::PrefillWaveSource;
using weights::QuantFormat;
using weights::s8tc_repack_lane;
using weights::S8tcU32x2;
using weights::S8tcU32x4;
using Shape = weights::MoeShape;
using weights::supports_exl3_v2_decode_shape;
using weights::supports_moe_s8tc;
using weights::supports_moe_s8tc_gate_up;
using weights::supports_mxfp4_decode_shape;
using weights::supports_nvfp4_bf16tc_decode_shape;
using weights::supports_s8tc_decode_shape;
using weights::w13_rows;

constexpr int down_tiles(int hidden) noexcept { return weights::moe_down_tiles(hidden); }

constexpr int decode_chunk_limit(const weights::Expert& experts, const Shape& shape,
                                 MoeDecodeCaps caps = {}) noexcept {
    return weights::moe_decode_chunk_limit(experts, shape, caps);
}

struct LaunchConfig {
    int cc = 0;
    int sms = 0;
    int smem_block_optin_bytes = 0;
    bool has_fp8 = false;
    bool has_clusters = false;
    bool pdl = false;
    bool l2_evict_first = false;
    bool block_scaled_mma = false;
    bool split_down = true;
};

constexpr bool fast_smem_fits(const LaunchConfig& policy, int smem_bytes) noexcept {
    const int limit_bytes =
        policy.smem_block_optin_bytes > 0 ? policy.smem_block_optin_bytes : 101376;
    return smem_bytes <= limit_bytes;
}

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* counters = nullptr;
    std::size_t counter_bytes = 0;
};

struct alignas(16) TileArgs {
    int32_t expert = 0;
    int32_t pair_begin = 0;
    int32_t pairs = 0;
    int32_t pad = 0;
};
static_assert(sizeof(TileArgs) == 16 && alignof(TileArgs) == 16);
static_assert(std::is_trivially_copyable_v<LaunchConfig>);
static_assert(std::is_trivially_copyable_v<Shape>);
static_assert(std::is_trivially_copyable_v<TileArgs>);

struct RouteWork {
    int32_t* counts = nullptr;
    int32_t* tiles_n = nullptr;
    TileArgs* tiles = nullptr;
    int32_t* pair_token = nullptr;
    int32_t* pair_dst = nullptr;
    int max_tiles = 0;
    int tile_rows = 0;
    Shape shape{};
};

struct LoraProj {
    const uint16_t* a = nullptr;
    const uint16_t* b = nullptr;
    int a_experts = 0;
    int b_experts = 0;
    int rank = 0;
    float scale = 0.0f;
};

struct ExpertLora {
    static constexpr int k_max_adapters = 4;
    LoraProj w1[k_max_adapters]{};
    LoraProj w3[k_max_adapters]{};
    LoraProj w2[k_max_adapters]{};
    int n_w1 = 0;
    int n_w3 = 0;
    int n_w2 = 0;

    constexpr bool has_up() const noexcept { return n_w1 > 0 || n_w3 > 0; }
    constexpr bool has_down() const noexcept { return n_w2 > 0; }
    constexpr bool empty() const noexcept { return !has_up() && !has_down(); }

    constexpr int max_up_rank() const noexcept {
        int r = 0;
        for (int i = 0; i < n_w1; ++i) r = w1[i].rank > r ? w1[i].rank : r;
        for (int i = 0; i < n_w3; ++i) r = w3[i].rank > r ? w3[i].rank : r;
        return r;
    }

    constexpr int max_down_rank() const noexcept {
        int r = 0;
        for (int i = 0; i < n_w2; ++i) r = w2[i].rank > r ? w2[i].rank : r;
        return r;
    }
};
static_assert(std::is_trivially_copyable_v<LoraProj>);
static_assert(std::is_trivially_copyable_v<ExpertLora>);

struct SharedExpert {
    weights::Dense gate{};
    weights::Dense up{};
    weights::Dense down{};
    void* out_bf16 = nullptr;

    constexpr int inter() const noexcept { return gate.rows; }
};
static_assert(std::is_trivially_copyable_v<SharedExpert>);

constexpr bool has_specialized_fast_tile(const Shape& shape) noexcept {
    if (shape.act != Activation::swiglu) return false;
    return shape.matches(2304, 1152, 128) || shape.matches(2048, 512, 256);
}

constexpr int tile_rows(int tokens) noexcept { return tokens <= 512 ? 32 : 128; }

constexpr int max_tiles(int tokens, const Shape& shape) noexcept {
    if (tokens <= 0) return 0;
    return math::ceil_div(tokens * shape.top_k, tile_rows(tokens)) + shape.experts;
}

constexpr int tiles_capacity(int max_prefill_tokens, const Shape& shape) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const int small_tok = max_prefill_tokens < 512 ? max_prefill_tokens : 512;
    const int small = math::ceil_div(small_tok * shape.top_k, 32) + shape.experts;
    const int full_tr = max_prefill_tokens <= 512 ? 32 : 96;
    const int full = math::ceil_div(max_prefill_tokens * shape.top_k, full_tr) + shape.experts;
    return small > full ? small : full;
}

constexpr std::size_t decode_scratch_bytes(int max_m, const Shape& shape) noexcept {
    if (max_m <= 0) return 0;
    const int m = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const std::size_t elems = static_cast<std::size_t>(down_tiles(shape.hidden)) *
                              static_cast<std::size_t>(shape.top_k * m) *
                              static_cast<std::size_t>(k_tile_rows_decode) *
                              static_cast<std::size_t>(m);
    return math::align_up(elems * sizeof(uint16_t), k_workspace_align_bytes);
}

constexpr std::size_t decode_counter_bytes(int max_m, const Shape& shape) noexcept {
    if (max_m <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(down_tiles(shape.hidden)) * sizeof(uint32_t),
                          k_workspace_align_bytes);
}

constexpr std::size_t decode_split_u_bytes(int hidden) noexcept {
    return math::align_up(static_cast<std::size_t>(down_tiles(hidden)) * 4u *
                              static_cast<std::size_t>(k_max_decode_m) *
                              static_cast<std::size_t>(k_tile_rows_decode) * sizeof(float),
                          k_workspace_align_bytes);
}

inline constexpr std::size_t k_s8tc_wl_bytes = 12288u;
inline constexpr std::size_t k_nvfp4_wl_bytes = 8192u;

constexpr std::size_t nvfp4_down_slots_scratch_bytes(int max_m, const Shape& shape) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_nvfp4_max_decode_m ? k_nvfp4_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t wl_bytes = math::align_up(k_nvfp4_wl_bytes, k_workspace_align_bytes);
    const std::size_t part_bytes = math::align_up(
        nslots * static_cast<std::size_t>(shape.hidden) * sizeof(float), k_workspace_align_bytes);
    return wl_bytes + part_bytes;
}

constexpr std::size_t nvfp4_bf16tc_scratch_bytes(int max_m, const Shape& shape) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.inter <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_nvfp4_max_decode_m ? k_nvfp4_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t act_bytes = math::align_up(
        nslots * static_cast<std::size_t>(shape.inter) * sizeof(uint16_t), k_workspace_align_bytes);
    return nvfp4_down_slots_scratch_bytes(m, shape) + act_bytes;
}

constexpr std::size_t s8tc_decode_scratch_bytes(int max_m, const Shape& shape,
                                                int shared_inter = 0) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.inter <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_s8tc_max_decode_m ? k_s8tc_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t wl_bytes = math::align_up(k_s8tc_wl_bytes, k_workspace_align_bytes);
    const std::size_t x_blks =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.hidden / 32);
    const std::size_t x_q8_bytes = math::align_up(x_blks * 32u, k_workspace_align_bytes) +
                                   math::align_up(x_blks * 8u, k_workspace_align_bytes);
    const std::size_t inter_blks = nslots * static_cast<std::size_t>(shape.inter / 32);
    const std::size_t inter_q8_bytes = math::align_up(inter_blks * 32u, k_workspace_align_bytes) +
                                       math::align_up(inter_blks * 8u, k_workspace_align_bytes);
    std::size_t sh_q8_bytes = 0;
    if (shared_inter > 0) {
        const std::size_t sh_blks =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(shared_inter / 32);
        sh_q8_bytes = math::align_up(sh_blks * 32u, k_workspace_align_bytes) +
                      math::align_up(sh_blks * 8u, k_workspace_align_bytes);
    }
    const std::size_t part_bytes = math::align_up(
        nslots * static_cast<std::size_t>(shape.hidden) * sizeof(float), k_workspace_align_bytes);
    const std::size_t tail_bytes = x_q8_bytes > part_bytes ? x_q8_bytes : part_bytes;
    return wl_bytes + inter_q8_bytes + sh_q8_bytes + tail_bytes;
}

constexpr std::size_t route_scratch_bytes(int max_prefill_tokens, const Shape& shape) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const std::size_t pairs =
        static_cast<std::size_t>(max_prefill_tokens) * static_cast<std::size_t>(shape.top_k);
    const std::size_t cap_tiles =
        static_cast<std::size_t>(tiles_capacity(max_prefill_tokens, shape));
    std::size_t bytes = 0;
    bytes += math::align_up(static_cast<std::size_t>(shape.experts) * sizeof(int32_t),
                            k_workspace_align_bytes);
    bytes += math::align_up(sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(cap_tiles * sizeof(TileArgs), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    return bytes;
}

constexpr WorkspaceBytes workspace_bytes(const LaunchConfig& policy, int max_m,
                                         int max_prefill_tokens, const Shape& shape) noexcept {
    const int m_clamped = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const bool has_split_u = m_clamped >= 1 && shape.hidden > 0 && shape.inter > 0;
    const bool need_decode_split =
        has_specialized_fast_tile(shape) &&
        (policy.split_down ||
         ((policy.sms >= 100 || policy.sms > down_tiles(shape.hidden)) && max_m > 1));
    const std::size_t q8_blks =
        (m_clamped >= 1 && shape.inter > 0 && shape.top_k > 0)
            ? static_cast<std::size_t>(m_clamped) * static_cast<std::size_t>(shape.top_k) *
                  static_cast<std::size_t>(shape.inter / 32)
            : 0;
    const std::size_t q8_dec =
        q8_blks > 0 ? (math::align_up(q8_blks * 32u, k_workspace_align_bytes) +
                       math::align_up(q8_blks * 8u, k_workspace_align_bytes))
                    : 0;
    const std::size_t split_u_dec = has_split_u ? decode_split_u_bytes(shape.hidden) : 0;
    const std::size_t split_dec = need_decode_split ? decode_scratch_bytes(max_m, shape) : 0;
    const int s8tc_m = max_m > k_s8tc_max_decode_m ? k_s8tc_max_decode_m : max_m;
    const std::size_t s8tc_dec = s8tc_m > 1 ? s8tc_decode_scratch_bytes(s8tc_m, shape) : 0;
    const std::size_t dec_base =
        split_dec > (q8_dec + split_u_dec) ? split_dec : (q8_dec + split_u_dec);
    const std::size_t dec = dec_base > s8tc_dec ? dec_base : s8tc_dec;
    const std::size_t pre = route_scratch_bytes(max_prefill_tokens, shape);
    const bool need_counters = need_decode_split || has_split_u;
    return WorkspaceBytes{dec > pre ? dec : pre,
                          need_counters ? decode_counter_bytes(max_m, shape) : 0};
}

inline RouteWork bind_route_work(const Workspace& ws, int max_prefill_tokens, const Shape& shape) {
    SEPPIA_CHECK(max_prefill_tokens > 0, "moe::bind_route_work: max_prefill_tokens must be > 0");
    const std::size_t need = route_scratch_bytes(max_prefill_tokens, shape);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need,
                 "moe::bind_route_work: insufficient workspace scratch");
    auto* base = static_cast<uint8_t*>(ws.scratch);
    std::size_t off = 0;
    auto take = [&](std::size_t n_bytes) -> void* {
        void* p = base + off;
        off += math::align_up(n_bytes, k_workspace_align_bytes);
        return p;
    };
    const int cap_tiles = tiles_capacity(max_prefill_tokens, shape);
    const std::size_t pairs =
        static_cast<std::size_t>(max_prefill_tokens) * static_cast<std::size_t>(shape.top_k);
    RouteWork w{};
    w.counts =
        static_cast<int32_t*>(take(static_cast<std::size_t>(shape.experts) * sizeof(int32_t)));
    w.tiles_n = static_cast<int32_t*>(take(sizeof(int32_t)));
    w.tiles = static_cast<TileArgs*>(take(static_cast<std::size_t>(cap_tiles) * sizeof(TileArgs)));
    w.pair_token = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.pair_dst = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.max_tiles = cap_tiles;
    w.tile_rows = tile_rows(max_prefill_tokens);
    w.shape = shape;
    return w;
}

enum class UpPath : std::uint8_t {
    s8tc,
    nvfp4_bf16tc,
    mxfp4_decode,
    iq_dp4a,
    fast_tile,
    runtime,
};

UpPath pick_up_path(const Expert& expert, int m, const Shape& shape, const Float2* delta_gu,
                    const Workspace* ws) noexcept;

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
        uint16_t* out_bf16, const LaunchConfig& policy, Stream stream, const Shape& shape,
        const Float2* delta_gu = nullptr, const Workspace* ws = nullptr);

enum class DownPath : std::uint8_t {
    s8tc,
    nvfp4_bf16tc,
    mxfp4_decode,
    iq_dp4a,
    fast_tile,
    runtime,
};

DownPath pick_down_path(const Expert& expert, int m, const Shape& shape, const float* conv_w,
                        const Workspace& ws) noexcept;

bool supports_fused_s8tc_decode(const Expert& expert, int m, const Shape& shape) noexcept;

bool supports_fused_s8tc_shared_decode(const Expert& expert, const SharedExpert& shared, int m,
                                       const Shape& shape) noexcept;

void up_down_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                  float* conv_hist_f32, const uint64_t* tree_mask, const Workspace& ws,
                  const LaunchConfig& policy, Stream stream, const Shape& shape,
                  const Float2* delta_gu = nullptr, const int32_t* x_q8_qs = nullptr,
                  const float* x_q8_ds = nullptr, Event down_ready = nullptr);

const float* up_down_s8tc_slots(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                                const Expert& expert, const Workspace& ws,
                                const LaunchConfig& policy, Stream stream, const Shape& shape,
                                const Float2* delta_gu = nullptr, const int32_t* x_q8_qs = nullptr,
                                const float* x_q8_ds = nullptr,
                                const SharedExpert* shared = nullptr, Event down_ready = nullptr);

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const LaunchConfig& policy, Stream stream,
          const Shape& shape);

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint64_t* tree_mask, const Workspace& ws,
               const LaunchConfig& policy, Stream stream, const Shape& shape);

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols, QuantFormat format,
                     uint16_t* out_bf16, Stream stream,
                     ExpertLayout layout = ExpertLayout::row_major);

void repack_s8tc_inplace(void* data, int experts, int rows, int cols, QuantFormat format,
                         Stream stream);

void topk(const float* logits_f32, const float* bias_f32, int tokens, int32_t* idx, float* wts,
          int32_t* counts, Stream stream, const Shape& shape,
          RouterScore score = RouterScore::sigmoid, float routed_scaling_factor = 1.0f,
          const float* bias_alt_f32 = nullptr, const uint8_t* alt_bias_mask = nullptr,
          const int32_t* active_rows_dev = nullptr);

void route(const int32_t* idx, int tokens, const RouteWork& work, Stream stream);

void wgemm_gate_up(const Expert& expert, const uint16_t* x_bf16, int tokens, const RouteWork& work,
                   uint16_t* act_bf16, const LaunchConfig& policy, Stream stream,
                   const Float2* delta_gu = nullptr);

void wgemm_down(const Expert& expert, const uint16_t* act_bf16, int tokens, const RouteWork& work,
                uint16_t* down_bf16, const LaunchConfig& policy, Stream stream);

bool wgemm_nvfp4_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                           const LaunchConfig& policy, const Shape& shape) noexcept;

void quantize_nvfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, float* out_factors, Stream stream);

void wgemm_gate_up_nvfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         const float* x_factors, int tokens, const RouteWork& work,
                         uint16_t* act_bf16, const LaunchConfig& policy, Stream stream);

void wgemm_down_nvfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      const float* act_factors, int tokens, const RouteWork& work,
                      uint16_t* down_bf16, const LaunchConfig& policy, Stream stream);

bool wgemm_mxfp4_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                           const LaunchConfig& policy, const Shape& shape) noexcept;

void quantize_mxfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, Stream stream);

void wgemm_gate_up_mxfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         int tokens, const RouteWork& work, uint16_t* act_bf16,
                         const LaunchConfig& policy, Stream stream);

void wgemm_down_mxfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      int tokens, const RouteWork& work, uint16_t* down_bf16,
                      const LaunchConfig& policy, Stream stream);

bool wgemm_mxfp4_w4a8_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                                const LaunchConfig& policy, const Shape& shape) noexcept;

void wgemm_gate_up_mxfp4_w4a8_quant(const Expert& expert, const uint8_t* x_codes,
                                    const uint8_t* x_scales, int tokens, const RouteWork& work,
                                    uint8_t* act_mx_codes, uint8_t* act_mx_scales,
                                    const LaunchConfig& policy, Stream stream);

void wgemm_down_mxfp4_w4a8(const Expert& expert, const uint8_t* act_codes,
                           const uint8_t* act_scales, int tokens, const RouteWork& work,
                           uint16_t* down_bf16, const LaunchConfig& policy, Stream stream);

bool wgemm_mxfp8_120a_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                                const LaunchConfig& policy, const Shape& shape) noexcept;

void quantize_mxfp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, Stream stream);

void wgemm_gate_up_mxfp8_120a(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                              int tokens, const RouteWork& work, uint16_t* act_bf16,
                              const LaunchConfig& policy, Stream stream);

void wgemm_down_mxfp8_120a(const Expert& expert, const uint8_t* act_codes,
                           const uint8_t* act_scales, int tokens, const RouteWork& work,
                           uint16_t* down_bf16, const LaunchConfig& policy, Stream stream);

bool wgemm_fp8_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                         const LaunchConfig& policy, const Shape& shape) noexcept;

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8, float* out_scales,
                  Stream stream);

void wgemm_gate_up_fp8(const Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const LaunchConfig& policy, Stream stream);

void wgemm_down_fp8(const Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const LaunchConfig& policy, Stream stream);

bool wgemm_int8_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                          const LaunchConfig& policy, const Shape& shape) noexcept;

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_scales,
                   Stream stream);

void wgemm_gate_up_int8(const Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const LaunchConfig& policy, Stream stream);

void wgemm_down_int8(const Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const LaunchConfig& policy, Stream stream);

bool wgemm_q8_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                        const LaunchConfig& policy, const Shape& shape) noexcept;

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 Stream stream);

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds, int tokens,
                      const RouteWork& work, uint16_t* act_bf16, const LaunchConfig& policy,
                      Stream stream);

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds, int tokens,
                   const RouteWork& work, uint16_t* down_bf16, const LaunchConfig& policy,
                   Stream stream);

void combine(const uint16_t* down_bf16, const float* wts, int tokens, uint16_t* out_bf16,
             Stream stream, const Shape& shape);

void lora_gate_up_decode(const uint16_t* x_bf16, int m, const int32_t* idx, const ExpertLora& lora,
                         Float2* delta_gu, float* z_buf, const Shape& shape, Stream stream);

void lora_gate_up_prefill(const uint16_t* x_bf16, int tokens, const int32_t* idx,
                          const RouteWork& work, const ExpertLora& lora, Float2* delta_gu,
                          float* z_buf, const Shape& shape, Stream stream);

void lora_down_decode(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                      const ExpertLora& lora, const float* conv_w, float* conv_state,
                      float* out_f32, float* conv_hist_f32, const uint64_t* tree_mask, float* z_buf,
                      float* z_sum, const Shape& shape, Stream stream);

void lora_down_prefill(const uint16_t* act_bf16, int tokens, const int32_t* idx, const float* wts,
                       const RouteWork& work, const ExpertLora& lora, uint16_t* out_bf16,
                       int32_t* slot_to_pos, float* z_buf, float* z_sum, const Shape& shape,
                       Stream stream);

bool exl3_supports_v2(const Expert& expert, int m, const Shape& shape) noexcept;

std::size_t exl3_v2_scratch_bytes(int m, const Shape& shape) noexcept;

const float* exl3_up_down_slots(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                                const Expert& expert, void* ws, std::size_t ws_bytes,
                                const LaunchConfig& policy, Stream stream, const Shape& shape,
                                uint16_t* opt_act_bf16 = nullptr);

void exl3_reduce_slots_f32(const float* slot_partials, int m, int top_k, int hidden, float* out_f32,
                           Stream stream);

bool exl3_prefill_v2_supported(const Expert& expert, const Shape& shape) noexcept;

constexpr bool exl3_prefill_split_gu_suh(const Expert& expert) noexcept {
    return expert.gate_up != GateUpLayout::nongated &&
           (expert.exl3_flags & k_exl3_flag_shared_w13_suh) == 0u &&
           (expert.exl3_flags & k_exl3_flag_shared_gu_suh) == 0u;
}

enum class Exl3DownTile : std::uint8_t {
    auto_select,
    bm64,
    bm128,
};

constexpr Exl3DownTile pick_exl3_down_tile(int tokens, int tile_rows, const Shape& shape,
                                           Exl3DownTile tile = Exl3DownTile::auto_select) noexcept {
    if (tile != Exl3DownTile::auto_select) return tile;
    if (tile_rows < 128 || tokens <= 0 || shape.top_k <= 0 || shape.experts <= 0) {
        return Exl3DownTile::bm64;
    }
    return static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(shape.top_k) >=
                   static_cast<std::int64_t>(shape.experts) * 128
               ? Exl3DownTile::bm128
               : Exl3DownTile::bm64;
}

constexpr std::size_t exl3_prefill_rot_pair_plane_bytes(int tokens, const Shape& shape) noexcept {
    if (tokens <= 0 || shape.top_k <= 0 || shape.hidden <= 0 || (shape.hidden % 128) != 0) {
        return 0;
    }
    const std::size_t pairs =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.top_k);
    const std::size_t elem_bytes = static_cast<std::size_t>(shape.hidden) * sizeof(uint16_t);
    if (pairs > (~std::size_t{0} - k_workspace_align_bytes) / elem_bytes) return 0;
    return math::align_up(pairs * elem_bytes, k_workspace_align_bytes);
}

void exl3_prefill_rot_x(const uint16_t* x_bf16, int tokens, const void* w13_suh_f16,
                        uint16_t* xh_f16, int hidden, Stream stream);

void exl3_prefill_rot_pairs(const Expert& expert, const uint16_t* x_bf16, int tokens,
                            const RouteWork& work, uint16_t* xh_g_pairs_f16,
                            uint16_t* xh_u_pairs_f16, Stream stream);

void exl3_wgemm_gate_up_v2(const Expert& expert, const uint16_t* xh_f16, int tokens,
                           const RouteWork& work, uint16_t* act_xh_f16, Stream stream,
                           uint16_t* opt_act_bf16 = nullptr);

void exl3_wgemm_gate_up_v2_pairs(const Expert& expert, const uint16_t* xh_g_pairs_f16,
                                 const uint16_t* xh_u_pairs_f16, int tokens, const RouteWork& work,
                                 uint16_t* act_xh_f16, Stream stream,
                                 uint16_t* opt_act_bf16 = nullptr);

void exl3_wgemm_down_v2(const Expert& expert, const uint16_t* act_xh_f16, int tokens,
                        const RouteWork& work, uint16_t* down_bf16, Stream stream,
                        Exl3DownTile tile = Exl3DownTile::auto_select);

}  // namespace seppia::kernels::moe
