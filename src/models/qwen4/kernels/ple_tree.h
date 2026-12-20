#pragma once

#include "kernels/common/tree_spec.h"

#include <cstdint>

namespace seppia::models::qwen4 {

inline constexpr int k_qwen4_max_tree_nodes = 8;

#ifdef __CUDACC__
#define SEPPIA_PLE_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_PLE_HD inline
#endif

SEPPIA_PLE_HD void resolve_ple_anc(const int8_t* parent, int t, int8_t (&anc)[3]) noexcept {
    int cur = t;
    for (int hop = 1; hop <= 9; ++hop) {
        if (cur >= 0) {
            cur = (cur == 0) ? -1 : static_cast<int>(parent[cur]);
        } else {
            --cur;
        }
        if (hop == 3) anc[2] = static_cast<int8_t>(cur);
        if (hop == 6) anc[1] = static_cast<int8_t>(cur);
        if (hop == 9) anc[0] = static_cast<int8_t>(cur);
    }
}

#undef SEPPIA_PLE_HD

}  // namespace seppia::models::qwen4
