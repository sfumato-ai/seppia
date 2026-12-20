#include "kernels/common/tree_spec.h"
#include "kernels/gdn/tree_plan.h"
#include "models/qwen4/kernels/ple_tree.h"
#include "test_support.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

using namespace seppia::kernels;
using namespace seppia::kernels::gdn;
using namespace seppia::models::qwen4;

namespace {

TreeSpec make_tree_from_parents(std::span<const int8_t> pars) {
    TreeSpec ts{};
    const int n = static_cast<int>(pars.size());
    ts.num_nodes = n;
    for (int i = 0; i < k_max_tree_nodes; ++i) ts.parent[i] = -1;
    int max_dep = 0;
    for (int i = 0; i < n; ++i) {
        ts.parent[i] = pars[static_cast<std::size_t>(i)];
        ts.tokens[i] = 100 + i;
        if (i == 0) {
            ts.depth[0] = 0;
            ts.attn_mask[0] = 1ULL;
        } else {
            const int p = static_cast<int>(ts.parent[i]);
            ts.depth[i] = static_cast<int8_t>(ts.depth[p] + 1);
            ts.attn_mask[i] = ts.attn_mask[p] | (uint64_t{1} << i);
            ts.child_mask[p] |= (uint64_t{1} << i);
            if (ts.depth[i] > max_dep) max_dep = ts.depth[i];
        }
    }
    ts.max_depth = max_dep;
    return ts;
}

void test_layout_and_prefix_mask() {
    static_assert(sizeof(TreeSpec) == 1424);
    static_assert(alignof(TreeSpec) == 16);
    static_assert(sizeof(SlotTreeCommit) == 68);
    static_assert(k_max_tree_nodes == 64);

    SEPPIA_TEST_EQ(prefix_bitmask_u64(-1), uint64_t{0ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(0), uint64_t{0ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(1), uint64_t{1ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(31), (uint64_t{1} << 31) - 1ULL);
    SEPPIA_TEST_EQ(prefix_bitmask_u64(32), (uint64_t{1} << 32) - 1ULL);
    SEPPIA_TEST_EQ(prefix_bitmask_u64(63), (uint64_t{1} << 63) - 1ULL);
    SEPPIA_TEST_EQ(prefix_bitmask_u64(64), ~uint64_t{0ULL});
    SEPPIA_TEST_EQ(prefix_bitmask_u64(128), ~uint64_t{0ULL});

    for (int n : {1, 4, 8, 16, 32, 64}) {
        const TreeSpec lin = make_linear_tree_spec(n);
        SEPPIA_TEST_CHECK(validate_tree_spec(lin, k_max_tree_nodes, 0));
        SEPPIA_TEST_EQ(lin.num_nodes, n);
        SEPPIA_TEST_EQ(lin.max_depth, n - 1);
        SEPPIA_TEST_EQ(lin.attn_mask[n - 1], prefix_bitmask_u64(n));
    }
}

void test_derive_gdn_tree_plan_linear_and_branching() {
    for (int n : {0, 1, 2, 4, 8}) {
        const TreeSpec lin = make_linear_tree_spec(n > 0 ? n : 1);
        const GdnTreePlan p = derive_gdn_tree_plan(lin, n);
        for (int t = 0; t < k_gdn_max_tree_nodes; ++t) {
            const int ld = static_cast<int>(static_cast<int8_t>((p.load_slots_u64 >> (t * 8)) & 0xFFu));
            const int sv = static_cast<int>(static_cast<int8_t>((p.save_slots_u64 >> (t * 8)) & 0xFFu));
            SEPPIA_TEST_EQ(ld, -1);
            SEPPIA_TEST_EQ(sv, -1);
            if (t < n) {
                SEPPIA_TEST_EQ(static_cast<int>(p.gdn_anc[t][0]), t - 3);
                SEPPIA_TEST_EQ(static_cast<int>(p.gdn_anc[t][1]), t - 2);
                SEPPIA_TEST_EQ(static_cast<int>(p.gdn_anc[t][2]), t - 1);
            }
        }
    }

    const std::vector<std::vector<int8_t>> dfs_trees = {
        {-1, 0, 1, 2, 0, 4, 5, 4},
        {-1, 0, 1, 1, 0, 4, 5, 6},
        {-1, 0, 1, 0, 3, 4, 0, 6},
        {-1, 0, 0, 0, 0, 0, 0, 0},
        {-1, 0, 1, 2, 1, 4, 0, 6},
        {-1, 0, 1, 1, 0, 4, 4, 6},
    };
    for (const auto& pars : dfs_trees) {
        const TreeSpec ts = make_tree_from_parents(pars);
        SEPPIA_TEST_CHECK(validate_tree_spec(ts, k_gdn_max_tree_nodes, k_gdn_max_tree_stack));
        const GdnTreePlan p = derive_gdn_tree_plan(ts, ts.num_nodes);

        std::array<int, k_gdn_max_tree_stack> stack_state{};
        stack_state.fill(-999);
        int cur_state = -1;
        for (int t = 0; t < ts.num_nodes; ++t) {
            const int ld = static_cast<int>(static_cast<int8_t>((p.load_slots_u64 >> (t * 8)) & 0xFFu));
            const int sv = static_cast<int>(static_cast<int8_t>((p.save_slots_u64 >> (t * 8)) & 0xFFu));
            if (t == 0) {
                SEPPIA_TEST_EQ(ld, -1);
            } else if (ts.parent[t] == t - 1) {
                SEPPIA_TEST_EQ(ld, -1);
                SEPPIA_TEST_EQ(cur_state, static_cast<int>(ts.parent[t]));
            } else {
                SEPPIA_TEST_CHECK(ld >= 0 && ld < k_gdn_max_tree_stack);
                cur_state = stack_state[static_cast<std::size_t>(ld)];
                SEPPIA_TEST_EQ(cur_state, static_cast<int>(ts.parent[t]));
            }
            cur_state = t;
            if (sv >= 0) {
                SEPPIA_TEST_CHECK(sv < k_gdn_max_tree_stack);
                stack_state[static_cast<std::size_t>(sv)] = cur_state;
            }
            int walk = t;
            for (int k = 2; k >= 0; --k) {
                walk = (walk >= 0) ? static_cast<int>(ts.parent[walk]) : (walk - 1);
                SEPPIA_TEST_EQ(static_cast<int>(p.gdn_anc[t][k]), walk);
            }
        }
    }
}

void test_validate_rejects_malformed_and_bfs() {
    const std::array<int8_t, 8> bfs_pars = {-1, 0, 0, 1, 1, 2, 2, 3};
    const TreeSpec bfs = make_tree_from_parents(bfs_pars);
    SEPPIA_TEST_CHECK(!validate_tree_spec(bfs, k_gdn_max_tree_nodes, k_gdn_max_tree_stack));

    TreeSpec bad_zero = make_linear_tree_spec(1);
    bad_zero.num_nodes = 0;
    SEPPIA_TEST_CHECK(!validate_tree_spec(bad_zero, k_gdn_max_tree_nodes, k_gdn_max_tree_stack));

    for (int over : {9, 16, 64}) {
        const TreeSpec big = make_linear_tree_spec(over);
        SEPPIA_TEST_CHECK(!validate_tree_spec(big, k_gdn_max_tree_nodes, k_gdn_max_tree_stack));
        SEPPIA_TEST_CHECK(validate_tree_spec(big, k_max_tree_nodes, 6));
    }

    TreeSpec bad_par = make_linear_tree_spec(4);
    bad_par.parent[2] = 2;
    SEPPIA_TEST_CHECK(!validate_tree_spec(bad_par, k_gdn_max_tree_nodes, k_gdn_max_tree_stack));

    TreeSpec bad_cm = make_linear_tree_spec(4);
    bad_cm.child_mask[0] |= (uint64_t{1} << 3);
    SEPPIA_TEST_CHECK(!validate_tree_spec(bad_cm, k_gdn_max_tree_nodes, k_gdn_max_tree_stack));
}

void test_resolve_ple_anc() {
    const TreeSpec lin = make_linear_tree_spec(8);
    for (int t = 0; t < 8; ++t) {
        int8_t anc[3]{};
        resolve_ple_anc(lin.parent, t, anc);
        SEPPIA_TEST_EQ(static_cast<int>(anc[0]), t - 9);
        SEPPIA_TEST_EQ(static_cast<int>(anc[1]), t - 6);
        SEPPIA_TEST_EQ(static_cast<int>(anc[2]), t - 3);
    }

    const std::array<int8_t, 8> bush_pars = {-1, 0, 1, 2, 1, 4, 0, 6};
    const TreeSpec bush = make_tree_from_parents(bush_pars);
    int8_t a5[3]{};
    resolve_ple_anc(bush.parent, 5, a5);
    SEPPIA_TEST_EQ(static_cast<int>(a5[2]), 0);
    SEPPIA_TEST_EQ(static_cast<int>(a5[1]), -3);
    SEPPIA_TEST_EQ(static_cast<int>(a5[0]), -6);

    int8_t a7[3]{};
    resolve_ple_anc(bush.parent, 7, a7);
    SEPPIA_TEST_EQ(static_cast<int>(a7[2]), -1);
    SEPPIA_TEST_EQ(static_cast<int>(a7[1]), -4);
    SEPPIA_TEST_EQ(static_cast<int>(a7[0]), -7);
}

}  // namespace

int main() {
    test_layout_and_prefix_mask();
    test_derive_gdn_tree_plan_linear_and_branching();
    test_validate_rejects_malformed_and_bfs();
    test_resolve_ple_anc();
    std::printf("PASS tree_spec_host\n");
    return 0;
}
