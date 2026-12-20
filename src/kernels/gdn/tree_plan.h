#pragma once

#include "kernels/common/tree_spec.h"

#include <bit>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {

inline constexpr int k_gdn_max_tree_nodes = 8;
inline constexpr int k_gdn_max_tree_stack = 3;

struct GdnTreePlan {
    uint64_t load_slots_u64 = 0ULL;
    uint64_t save_slots_u64 = 0ULL;
    int8_t gdn_anc[k_gdn_max_tree_nodes][3]{};
};

static_assert(std::is_trivially_copyable_v<GdnTreePlan>);
static_assert(!std::is_polymorphic_v<GdnTreePlan>);

namespace detail {

#ifdef __CUDACC__
#define SEPPIA_GDN_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_GDN_HD inline
#endif

SEPPIA_GDN_HD int8_t load_i8_relaxed(const int8_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned int v = 0u;
    asm volatile("ld.relaxed.gpu.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<int8_t>(static_cast<uint8_t>(v));
#else
    return *ptr;
#endif
}

SEPPIA_GDN_HD uint64_t load_u64_relaxed(const uint64_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v = 0ULL;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return static_cast<uint64_t>(v);
#else
    return *ptr;
#endif
}

SEPPIA_GDN_HD int clz64(uint64_t v) noexcept {
#ifdef __CUDA_ARCH__
    return __clzll(static_cast<long long>(v));
#else
    return std::countl_zero(v);
#endif
}

SEPPIA_GDN_HD int popcount64(uint64_t v) noexcept {
#ifdef __CUDA_ARCH__
    return __popcll(static_cast<unsigned long long>(v));
#else
    return std::popcount(v);
#endif
}

SEPPIA_GDN_HD int8_t u64_get_i8(uint64_t v, int idx) noexcept {
    return static_cast<int8_t>(static_cast<uint8_t>((v >> (idx * 8)) & 0xFFULL));
}

SEPPIA_GDN_HD uint64_t u64_set_i8(uint64_t v, int idx, int8_t x) noexcept {
    const int sh = idx * 8;
    return (v & ~(0xFFULL << sh)) | (static_cast<uint64_t>(static_cast<uint8_t>(x)) << sh);
}

}  // namespace detail

SEPPIA_GDN_HD void derive_gdn_tree_plan_to(const TreeSpec& ts, int n_tok, uint64_t& load_slots_u64,
                                           uint64_t& save_slots_u64,
                                           int8_t (*anc_out)[3] = nullptr) noexcept {
    const int n = (n_tok < 0) ? 0 : (n_tok > k_gdn_max_tree_nodes ? k_gdn_max_tree_nodes : n_tok);
    const uint64_t node_mask = prefix_bitmask_u64(n);

    uint64_t parent_u64 = ~0ULL;
    uint64_t last_child_u64 = ~0ULL;
    uint64_t n_children_u64 = 0ULL;
    uint64_t node_slot_u64 = ~0ULL;

#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int t = 0; t < k_gdn_max_tree_nodes; ++t) {
        if (t < n) {
            const int8_t par = (t == 0) ? int8_t{-1} : detail::load_i8_relaxed(&ts.parent[t]);
            parent_u64 = detail::u64_set_i8(parent_u64, t, par);
            const uint64_t cm = detail::load_u64_relaxed(&ts.child_mask[t]) & node_mask;
            const int8_t lc =
                (cm != 0ULL) ? static_cast<int8_t>(63 - detail::clz64(cm)) : int8_t{-1};
            last_child_u64 = detail::u64_set_i8(last_child_u64, t, lc);
            n_children_u64 =
                detail::u64_set_i8(n_children_u64, t, static_cast<int8_t>(detail::popcount64(cm)));
        }
    }

    uint64_t ld_u64 = 0ULL;
    uint64_t sv_u64 = 0ULL;
    int sp = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int t = 0; t < k_gdn_max_tree_nodes; ++t) {
        if (t < n) {
            const int p1 = (t == 0) ? -1 : static_cast<int>(detail::u64_get_i8(parent_u64, t));
            if (anc_out != nullptr) {
                const int p2 =
                    (p1 >= 0 && p1 < t) ? static_cast<int>(detail::u64_get_i8(parent_u64, p1))
                                        : (p1 - 1);
                const int p3 =
                    (p2 >= 0 && p2 < t) ? static_cast<int>(detail::u64_get_i8(parent_u64, p2))
                                        : (p2 - 1);
                anc_out[t][0] = static_cast<int8_t>(p3);
                anc_out[t][1] = static_cast<int8_t>(p2);
                anc_out[t][2] = static_cast<int8_t>(p1);
            }

            int8_t ld = -1;
            if (t > 0 && p1 >= 0 && p1 < t && p1 != t - 1) {
                ld = detail::u64_get_i8(node_slot_u64, p1);
                if (t == static_cast<int>(detail::u64_get_i8(last_child_u64, p1)) && sp > 0) --sp;
            }
            int8_t sv = -1;
            if (static_cast<int>(detail::u64_get_i8(n_children_u64, t)) >= 2 &&
                sp < k_gdn_max_tree_stack) {
                sv = static_cast<int8_t>(sp);
                node_slot_u64 = detail::u64_set_i8(node_slot_u64, t, sv);
                ++sp;
            }
            ld_u64 |= static_cast<uint64_t>(static_cast<uint8_t>(ld)) << (t * 8);
            sv_u64 |= static_cast<uint64_t>(static_cast<uint8_t>(sv)) << (t * 8);
        } else {
            if (anc_out != nullptr) {
                anc_out[t][0] = -3;
                anc_out[t][1] = -2;
                anc_out[t][2] = -1;
            }
            ld_u64 |= uint64_t{0xFFu} << (t * 8);
            sv_u64 |= uint64_t{0xFFu} << (t * 8);
        }
    }
    load_slots_u64 = ld_u64;
    save_slots_u64 = sv_u64;
}

SEPPIA_GDN_HD GdnTreePlan derive_gdn_tree_plan(const TreeSpec& ts, int n_tok) noexcept {
    GdnTreePlan plan{};
    derive_gdn_tree_plan_to(ts, n_tok, plan.load_slots_u64, plan.save_slots_u64, plan.gdn_anc);
    return plan;
}

inline bool validate_tree_spec(const TreeSpec& ts, int max_nodes = k_max_tree_nodes,
                               int max_stack = 6) noexcept {
    if (max_nodes < 1 || max_nodes > k_max_tree_nodes || max_stack < 0) return false;
    const int n = ts.num_nodes;
    if (n < 1 || n > max_nodes) return false;
    if (ts.parent[0] != -1 || ts.depth[0] != 0 || ts.attn_mask[0] != 1ULL) return false;

    uint64_t expected_child[k_max_tree_nodes]{};
    int sub_sz[k_max_tree_nodes]{};
    int max_dep = 0;

    for (int i = 1; i < n; ++i) {
        const int p = static_cast<int>(ts.parent[i]);
        if (p < 0 || p >= i) return false;
        if (static_cast<int>(ts.depth[i]) != static_cast<int>(ts.depth[p]) + 1) return false;
        if (ts.attn_mask[i] != (ts.attn_mask[p] | (uint64_t{1} << i))) return false;
        expected_child[p] |= (uint64_t{1} << i);
        if (static_cast<int>(ts.depth[i]) > max_dep) max_dep = static_cast<int>(ts.depth[i]);
    }
    if (ts.max_depth != max_dep) return false;

    for (int i = 0; i < n; ++i) {
        if (ts.child_mask[i] != expected_child[i]) return false;
        sub_sz[i] = 1;
    }
    for (int i = n - 1; i >= 1; --i) {
        sub_sz[ts.parent[i]] += sub_sz[i];
    }

    int open_node[k_max_tree_nodes]{};
    int open_end[k_max_tree_nodes]{};
    int open_top = 0;
    open_node[0] = 0;
    open_end[0] = sub_sz[0];
    if (sub_sz[0] != n) return false;

    for (int i = 1; i < n; ++i) {
        while (open_top >= 0 && open_end[open_top] == i) --open_top;
        if (open_top < 0) return false;
        if (static_cast<int>(ts.parent[i]) != open_node[open_top]) return false;
        const int end_i = i + sub_sz[i];
        if (end_i > open_end[open_top]) return false;
        ++open_top;
        open_node[open_top] = i;
        open_end[open_top] = end_i;
    }

    int sp = 0;
    int peak_sp = 0;
    int last_child[k_max_tree_nodes];
    for (int i = 0; i < n; ++i) {
        const uint64_t cm = ts.child_mask[i];
        last_child[i] = (cm != 0ULL) ? (63 - std::countl_zero(cm)) : -1;
    }
    for (int t = 0; t < n; ++t) {
        const int p = (t > 0) ? static_cast<int>(ts.parent[t]) : -1;
        if (t > 0 && p >= 0 && p != t - 1 && t == last_child[p]) {
            if (sp == 0) return false;
            --sp;
        }
        if (std::popcount(ts.child_mask[t]) >= 2) {
            ++sp;
            if (sp > peak_sp) peak_sp = sp;
        }
    }
    return peak_sp <= max_stack;
}

#undef SEPPIA_GDN_HD

}  // namespace seppia::kernels::gdn
