#pragma once

#include "seppia/draft.h"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels {

inline constexpr int k_max_tree_nodes = draft::k_max_tree_nodes;
inline constexpr int k_max_commit_tokens = 128;
inline constexpr int k_max_batch_tree_slots = 16;

static_assert(k_max_tree_nodes == 64);
static_assert(k_max_batch_tree_slots <= draft::k_max_handle_slots);

struct alignas(16) TreeSpec {
    uint64_t attn_mask[k_max_tree_nodes];
    uint64_t child_mask[k_max_tree_nodes];
    int32_t tokens[k_max_tree_nodes];
    int8_t parent[k_max_tree_nodes];
    int8_t depth[k_max_tree_nodes];
    int32_t num_nodes;
    int32_t max_depth;
    uint32_t pad[2];
};

static_assert(std::is_trivially_copyable_v<TreeSpec>);
static_assert(!std::is_polymorphic_v<TreeSpec>);
static_assert(sizeof(TreeSpec) == 1424);
static_assert(alignof(TreeSpec) == 16);
static_assert((sizeof(TreeSpec) % 16) == 0);

struct TreeCommit {
    int32_t count;
    int16_t path[k_max_commit_tokens];
};

static_assert(std::is_trivially_copyable_v<TreeCommit>);
static_assert(!std::is_polymorphic_v<TreeCommit>);

struct alignas(4) SlotTreeCommit {
    int8_t count = 0;
    int8_t path[k_max_tree_nodes]{};
    int8_t pad[3]{};
};

static_assert(std::is_trivially_copyable_v<SlotTreeCommit>);
static_assert(!std::is_polymorphic_v<SlotTreeCommit>);
static_assert(sizeof(SlotTreeCommit) == 68);

#ifdef __CUDACC__
#define SEPPIA_TREE_HD __host__ __device__
#else
#define SEPPIA_TREE_HD
#endif

SEPPIA_TREE_HD inline constexpr uint64_t prefix_bitmask_u64(int count) noexcept {
    if (count <= 0) return 0ULL;
    if (count >= 64) return ~uint64_t{0};
    return (uint64_t{1} << count) - 1ULL;
}

SEPPIA_TREE_HD inline constexpr TreeSpec make_linear_tree_spec(int num_nodes) noexcept {
    TreeSpec ts{};
    const int n = (num_nodes < 1) ? 1 : (num_nodes > k_max_tree_nodes ? k_max_tree_nodes : num_nodes);
    ts.num_nodes = n;
    ts.max_depth = n - 1;
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        if (i < n) {
            ts.parent[i] = static_cast<int8_t>(i - 1);
            ts.depth[i] = static_cast<int8_t>(i);
            ts.attn_mask[i] = prefix_bitmask_u64(i + 1);
            ts.child_mask[i] = (i + 1 < n) ? (uint64_t{1} << (i + 1)) : 0ULL;
        } else {
            ts.parent[i] = -1;
        }
    }
    return ts;
}

#undef SEPPIA_TREE_HD

}  // namespace seppia::kernels
