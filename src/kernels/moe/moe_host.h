#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/format_predicates.h"
#include "seppia/expert_types.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {

inline constexpr int k_max_batch_decode_m = 32;
inline constexpr std::size_t k_workspace_align_bytes = 256;

using TileSpec = MoeTileSpec;
using kernels::is_supported_moe_act_layout;
using kernels::MoeAct;
using kernels::resolve_up_act_mode;
using Shape = MoeShape;
using kernels::UpActMode;

struct LaunchPolicy {
    int cc = 0;
    int sms = 0;
    int smem_block_optin_bytes = 0;
    bool has_fp8 = false;
    bool has_clusters = false;
    bool pdl = false;
    bool l2_evict_first = false;
    bool block_scaled_mma = false;
    bool split_down_nvfp4 = true;
    bool split_down_mxfp8 = false;
};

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

struct alignas(16) TileDesc {
    int32_t expert = 0;
    int32_t pair_begin = 0;
    int32_t pairs = 0;
    int32_t pad = 0;
};
static_assert(sizeof(TileDesc) == 16 && alignof(TileDesc) == 16);
static_assert(std::is_trivially_copyable_v<LaunchPolicy>);
static_assert(std::is_trivially_copyable_v<Shape>);
static_assert(std::is_trivially_copyable_v<TileDesc>);

struct RouteWork {
    int32_t* counts = nullptr;
    int32_t* tiles_n = nullptr;
    TileDesc* tiles = nullptr;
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

constexpr int tile_rows(int tokens) noexcept { return tokens <= 512 ? 32 : 128; }

constexpr int max_tiles(int tokens, const Shape& shape = {}) noexcept {
    if (tokens <= 0) return 0;
    return math::ceil_div(tokens * shape.top_k, tile_rows(tokens)) + shape.experts;
}

constexpr int tiles_capacity(int max_prefill_tokens, const Shape& shape = {}) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const int small_tok = max_prefill_tokens < 512 ? max_prefill_tokens : 512;
    const int small = math::ceil_div(small_tok * shape.top_k, 32) + shape.experts;
    const int full_tr = max_prefill_tokens <= 512 ? 32 : 96;
    const int full = math::ceil_div(max_prefill_tokens * shape.top_k, full_tr) + shape.experts;
    return small > full ? small : full;
}

constexpr std::size_t decode_scratch_bytes(int max_m, const Shape& shape = {}) noexcept {
    if (max_m <= 0) return 0;
    const int m = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const std::size_t elems = static_cast<std::size_t>(down_tiles(shape.hidden)) *
                              static_cast<std::size_t>(shape.top_k * m) *
                              static_cast<std::size_t>(k_tile_rows_decode) *
                              static_cast<std::size_t>(m);
    return math::align_up(elems * sizeof(uint16_t), k_workspace_align_bytes);
}

constexpr std::size_t decode_counter_bytes(int max_m, const Shape& shape = {}) noexcept {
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

constexpr std::size_t nvfp4_down_slots_scratch_bytes(int max_m,
                                                     const Shape& shape = {}) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_nvfp4_max_decode_m ? k_nvfp4_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t wl_bytes = math::align_up(k_nvfp4_wl_bytes, k_workspace_align_bytes);
    const std::size_t part_bytes = math::align_up(
        nslots * static_cast<std::size_t>(shape.hidden) * sizeof(float), k_workspace_align_bytes);
    return wl_bytes + part_bytes;
}

constexpr std::size_t nvfp4_bf16tc_scratch_bytes(int max_m, const Shape& shape = {}) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.inter <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_nvfp4_max_decode_m ? k_nvfp4_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t act_bytes = math::align_up(
        nslots * static_cast<std::size_t>(shape.inter) * sizeof(uint16_t), k_workspace_align_bytes);
    return nvfp4_down_slots_scratch_bytes(m, shape) + act_bytes;
}

struct SharedExpert {
    weights::Dense gate{};
    weights::Dense up{};
    weights::Dense down{};
    void* out_bf16 = nullptr;

    constexpr int inter() const noexcept { return gate.rows; }
};
static_assert(std::is_trivially_copyable_v<SharedExpert>);
static_assert(!std::is_polymorphic_v<SharedExpert>);

constexpr std::size_t s8tc_decode_scratch_bytes(int max_m, const Shape& shape = {},
                                                int shared_inter = 0) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.inter <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_s8tc_max_decode_m ? k_s8tc_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t wl_bytes = math::align_up(k_s8tc_wl_bytes, k_workspace_align_bytes);
    const std::size_t x_blks =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.hidden / 32);
    const std::size_t x_q8_bytes =
        math::align_up(x_blks * 32u, k_workspace_align_bytes) +
        math::align_up(x_blks * 8u, k_workspace_align_bytes);
    const std::size_t inter_blks = nslots * static_cast<std::size_t>(shape.inter / 32);
    const std::size_t inter_q8_bytes =
        math::align_up(inter_blks * 32u, k_workspace_align_bytes) +
        math::align_up(inter_blks * 8u, k_workspace_align_bytes);
    std::size_t sh_q8_bytes = 0;
    if (shared_inter > 0) {
        const std::size_t sh_blks =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(shared_inter / 32);
        sh_q8_bytes = math::align_up(sh_blks * 32u, k_workspace_align_bytes) +
                      math::align_up(sh_blks * 8u, k_workspace_align_bytes);
    }
    const std::size_t part_bytes =
        math::align_up(nslots * static_cast<std::size_t>(shape.hidden) * sizeof(float),
                       k_workspace_align_bytes);
    const std::size_t tail_bytes = x_q8_bytes > part_bytes ? x_q8_bytes : part_bytes;
    return wl_bytes + inter_q8_bytes + sh_q8_bytes + tail_bytes;
}

constexpr std::size_t route_scratch_bytes(int max_prefill_tokens, const Shape& shape = {}) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const std::size_t pairs =
        static_cast<std::size_t>(max_prefill_tokens) * static_cast<std::size_t>(shape.top_k);
    const std::size_t cap_tiles = static_cast<std::size_t>(tiles_capacity(max_prefill_tokens, shape));
    std::size_t bytes = 0;
    bytes += math::align_up(static_cast<std::size_t>(shape.experts) * sizeof(int32_t),
                            k_workspace_align_bytes);
    bytes += math::align_up(sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(cap_tiles * sizeof(TileDesc), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    return bytes;
}

constexpr WorkspaceBytes workspace_bytes(const LaunchPolicy& policy, int max_m,
                                         int max_prefill_tokens, const Shape& shape = {}) noexcept {
    const int m_clamped = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const bool has_split_u = m_clamped >= 1 && shape.hidden > 0 && shape.inter > 0;
    const bool need_decode_split =
        (shape.tile_spec() != MoeTileSpec::generic) &&
        (policy.split_down_nvfp4 || policy.split_down_mxfp8 ||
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
    const std::size_t s8tc_dec =
        s8tc_m > 1 ? s8tc_decode_scratch_bytes(s8tc_m, shape) : 0;
    const std::size_t dec_base =
        split_dec > (q8_dec + split_u_dec) ? split_dec : (q8_dec + split_u_dec);
    const std::size_t dec = dec_base > s8tc_dec ? dec_base : s8tc_dec;
    const std::size_t pre = route_scratch_bytes(max_prefill_tokens, shape);
    const bool need_counters = need_decode_split || has_split_u;
    return WorkspaceBytes{dec > pre ? dec : pre,
                          need_counters ? decode_counter_bytes(max_m, shape) : 0};
}

inline RouteWork bind_route_work(const Workspace& ws, int max_prefill_tokens,
                                 const Shape& shape = {}) {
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
    w.tiles = static_cast<TileDesc*>(take(static_cast<std::size_t>(cap_tiles) * sizeof(TileDesc)));
    w.pair_token = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.pair_dst = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.max_tiles = cap_tiles;
    w.tile_rows = tile_rows(max_prefill_tokens);
    w.shape = shape;
    return w;
}

}  // namespace seppia::kernels::moe
