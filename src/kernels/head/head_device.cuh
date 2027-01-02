#pragma once

#include "core/check.h"
#include "kernels/common/atomic.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head::detail {

inline constexpr int k_block = 1024;
inline constexpr int k_warps = k_block / 32;
inline constexpr int k_fast = 256;
inline constexpr int k_fast_warps = k_fast / 32;
inline constexpr double k_mass_one = 1099511627776.0;
inline constexpr float k_min_sampling_temperature = 1e-6f;

__host__ __device__ __forceinline__ bool is_greedy_params(const SamplingParams& p) noexcept {
    return !(p.temperature >= k_min_sampling_temperature) || p.top_k == 1;
}

struct WorkspaceView {
    SelectPartialsView select{};
    SoftmaxPartialsView softmax{};
    TruncStateView trunc{};
    VerifyInternalView verify{};
    uint32_t* select_done = nullptr;
    uint32_t* softmax_done = nullptr;
    uint32_t* trunc_done = nullptr;
};

inline WorkspaceView bind_workspace_view(const Workspace& ws, int rows) {
    const WorkspaceBytes need = workspace_bytes(rows);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need.scratch_bytes,
                 "head: insufficient workspace scratch");
    SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= need.counter_bytes,
                 "head: insufficient workspace counters");
    const BoundWorkspace bw = bind_workspace(ws, rows);
    WorkspaceView v{};
    v.select = bw.sel;
    v.softmax = bw.sm;
    v.trunc = bw.tr;
    v.verify = bw.vi;
    v.select_done = ws.counters;
    v.softmax_done = ws.counters + rows;
    v.trunc_done = ws.counters + 2 * rows;
    return v;
}

__host__ __device__ __forceinline__ int fast_parts_for(int rows) {
    return rows <= 1 ? 128 : (rows <= 2 ? 64 : 32);
}

using seppia::kernels::gumbel;
using seppia::kernels::random64;
using seppia::kernels::random_bits;

__device__ __forceinline__ float transform_logit(float x, float softcap, float inv_softcap,
                                                 float inv_t) {
    if (x == -CUDART_INF_F) return -CUDART_INF_F;
    if (softcap > 0.0f) x = __fmul_rn(tanhf(__fmul_rn(x, inv_softcap)), softcap);
    return __fmul_rn(x, inv_t);
}

__device__ __forceinline__ unsigned long long fixed_mass(float p) {
    return static_cast<unsigned long long>(static_cast<double>(p) * k_mass_one);
}

__device__ __forceinline__ uint32_t min_p_order_key(float zmax, float min_p) {
    if (min_p <= 0.0f) return 0u;
    const float min_z = min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax);
    return float_order_key(min_z);
}

__device__ __forceinline__ bool better(float value, int index, float best_value, int best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__device__ __forceinline__ void update_best(float value, int index, float& best_value,
                                            int& best_index) {
    if (better(value, index, best_value, best_index)) {
        best_value = value;
        best_index = index;
    }
}

template <class Fn>
__device__ __forceinline__ void for_each_part(const float* __restrict__ row, int vocab, int parts,
                                              int b, Fn&& fn) {
    auto emit = [&](float x, int idx) {
        if constexpr (std::is_invocable_v<Fn, float, int>) fn(x, idx);
        else fn(x);
    };
    if ((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0) {
        const auto* row4 = reinterpret_cast<const float4*>(row);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = b * chunk4;
        const int q1 = min(v4, (b + 1) * chunk4);
        for (int q = q0 + threadIdx.x; q < q1; q += k_fast) {
            const float4 f = row4[q];
            const int base = q << 2;
            emit(f.x, base + 0);
            emit(f.y, base + 1);
            emit(f.z, base + 2);
            emit(f.w, base + 3);
        }
        if (b == parts - 1) {
            const int tv = (v4 << 2) + threadIdx.x;
            if (tv < vocab) emit(row[tv], tv);
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v1 = min(vocab, (b + 1) * chunk);
        for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) emit(row[v], v);
    }
}

struct Reduce {
    float f[k_warps];
    int i[k_warps];
    float bf;
    int bi;
};

struct FastReduce {
    float f[k_fast_warps];
    int i[k_fast_warps];
    bool last;
};

__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, i, o);
        update_best(ov, oi, v, i);
    }
}

__device__ __forceinline__ float block_sum(float v, Reduce& r) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < k_warps; ++w) s += r.f[w];
        r.bf = s;
    }
    __syncthreads();
    return r.bf;
}

__device__ __forceinline__ float block_max(float v, Reduce& r) {
    v = warp_reduce_max(v);
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = r.f[0];
        for (int w = 1; w < k_warps; ++w) s = fmaxf(s, r.f[w]);
        r.bf = s;
    }
    __syncthreads();
    return r.bf;
}

__device__ __forceinline__ int block_argmax(float v, int i, Reduce& r) {
    warp_argmax(v, i);
    if ((threadIdx.x & 31) == 0) {
        r.f[threadIdx.x >> 5] = v;
        r.i[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = r.f[0];
        int bi = r.i[0];
        for (int w = 1; w < k_warps; ++w) update_best(r.f[w], r.i[w], bv, bi);
        r.bi = bi;
    }
    __syncthreads();
    return r.bi;
}

__device__ __forceinline__ void fast_argmax(float& v, int& i, FastReduce& r) {
    warp_argmax(v, i);
    if ((threadIdx.x & 31) == 0) {
        r.f[threadIdx.x >> 5] = v;
        r.i[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < k_fast_warps; ++w) update_best(r.f[w], r.i[w], v, i);
    }
}

__device__ __forceinline__ bool finish_nparts(uint32_t* done, int parts, FastReduce& r) {
    __syncthreads();
    if (threadIdx.x == 0) {
        r.last = (splitk_arrive_last_u32(done, 0, parts) != 0u);
    }
    __syncthreads();
    return r.last;
}

__device__ __forceinline__ float fast_max(float v, FastReduce& r) {
    v = warp_reduce_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    v = r.f[0];
    for (int w = 1; w < k_fast_warps; ++w) v = fmaxf(v, r.f[w]);
    return v;
}

__device__ __forceinline__ float fast_sum(float v, FastReduce& r) {
    v = warp_reduce_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.0f;
    for (int w = 0; w < k_fast_warps; ++w) v += r.f[w];
    return v;
}

__device__ __forceinline__ void warp_sort_desc_32(float& val, int32_t& id, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = (lane & size) == 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
            const bool upper = (lane & stride) != 0;
            const bool o_better = (ov > val) || (ov == val && oid < id);
            const bool want_other = (upper == dir) ? !o_better : o_better;
            if (want_other && (ov != val || oid != id)) {
                val = ov;
                id = oid;
            }
        }
    }
}

__device__ __forceinline__ float warp_inclusive_sum(float v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float other = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += other;
    }
    return v;
}

__device__ __forceinline__ int filter_sorted_topk(const int32_t* ids, const float* vals, int k,
                                                  float temperature, float top_p, float min_p,
                                                  float softcap, float* work_z, float* probs_out,
                                                  int32_t& best_id_out,
                                                  float* scratch_w = nullptr) {
    const bool greedy = !(temperature >= k_min_sampling_temperature);
    const float inv_t = greedy ? 1.0f : (1.0f / temperature);
    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    int best_pos = -1;
    float zmax = -CUDART_INF_F;
    int32_t best_id = INT_MAX;
    for (int i = 0; i < k; ++i) {
        const int32_t id = ids[i];
        const float raw = vals[i];
        float z = -CUDART_INF_F;
        if (id >= 0 && id != 0x7FFFFFFF && isfinite(raw) && raw > -CUDART_INF_F) {
            z = transform_logit(raw, softcap, inv_sc, inv_t);
            if (!isfinite(z)) z = -CUDART_INF_F;
        }
        work_z[i] = z;
        if (z > -CUDART_INF_F && better(z, id, zmax, best_id)) {
            zmax = z;
            best_id = id;
            best_pos = i;
        }
    }
    if (best_pos < 0) {
        if (probs_out != nullptr) {
            for (int i = 0; i < k; ++i) probs_out[i] = 0.0f;
        }
        best_id_out = -1;
        return -1;
    }
    best_id_out = best_id;

    if (greedy) {
        for (int i = 0; i < k; ++i) {
            if (i != best_pos) work_z[i] = -CUDART_INF_F;
            if (probs_out != nullptr) probs_out[i] = (i == best_pos) ? 1.0f : 0.0f;
        }
        return best_pos;
    }

    const float min_z =
        (min_p > 0.0f) ? (min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax)) : -CUDART_INF_F;
    const bool need_probs = (probs_out != nullptr) || (top_p > 0.0f && top_p < 1.0f);
    float sum = 0.0f;
    float* const w_buf = (probs_out != nullptr) ? probs_out : scratch_w;
    for (int i = 0; i < k; ++i) {
        const float z = work_z[i];
        const bool keep = (z > -CUDART_INF_F) && (i == best_pos || z >= min_z);
        if (!keep) work_z[i] = -CUDART_INF_F;
        if (need_probs) {
            const float w = keep ? expf(z - zmax) : 0.0f;
            if (w_buf != nullptr) w_buf[i] = w;
            sum += w;
        }
    }

    if (need_probs) {
        if (probs_out != nullptr) {
            if (sum > 0.0f && isfinite(sum)) {
                const float inv_sum = 1.0f / sum;
                for (int i = 0; i < k; ++i) probs_out[i] *= inv_sum;
            } else {
                for (int i = 0; i < k; ++i) probs_out[i] = (i == best_pos) ? 1.0f : 0.0f;
            }
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            if (sum > 0.0f && isfinite(sum)) {
                const float inv_sum = 1.0f / sum;
                float cdf = 0.0f;
                float kept_sum = 0.0f;
                for (int i = 0; i < k; ++i) {
                    const float z = work_z[i];
                    const float p = (probs_out != nullptr)
                                        ? probs_out[i]
                                        : ((w_buf != nullptr)
                                               ? (w_buf[i] * inv_sum)
                                               : ((z > -CUDART_INF_F) ? expf(z - zmax) * inv_sum
                                                                      : 0.0f));
                    const bool keep = (i == best_pos) || (p > 0.0f && cdf < top_p);
                    cdf += p;
                    if (keep && z > -CUDART_INF_F) {
                        kept_sum += p;
                    } else {
                        work_z[i] = -CUDART_INF_F;
                        if (probs_out != nullptr) probs_out[i] = 0.0f;
                    }
                }
                if (probs_out != nullptr) {
                    if (kept_sum > 0.0f && isfinite(kept_sum)) {
                        const float inv_k = 1.0f / kept_sum;
                        for (int i = 0; i < k; ++i) probs_out[i] *= inv_k;
                    } else {
                        for (int i = 0; i < k; ++i) probs_out[i] = (i == best_pos) ? 1.0f : 0.0f;
                    }
                }
            } else {
                for (int i = 0; i < k; ++i) {
                    if (i != best_pos) work_z[i] = -CUDART_INF_F;
                    if (probs_out != nullptr) probs_out[i] = (i == best_pos) ? 1.0f : 0.0f;
                }
            }
        }
    }
    return best_pos;
}

__device__ __forceinline__ int32_t sample_filtered_gumbel_topk(
    const int32_t* ids, const float* vals, int k, float temperature, float top_p, float min_p,
    float softcap, uint64_t seed, uint64_t counter, float* work_z, float* work_w) {
    int32_t best_id = -1;
    const int best_pos = filter_sorted_topk(ids, vals, k, temperature, top_p, min_p, softcap,
                                            work_z, nullptr, best_id, work_w);
    if (best_pos < 0) return -1;
    if (!(temperature >= k_min_sampling_temperature)) return best_id;

    float best_score = -CUDART_INF_F;
    int chosen_id = INT_MAX;
    for (int i = 0; i < k; ++i) {
        const float z = work_z[i];
        if (!(z > -CUDART_INF_F)) continue;
        const int32_t id = ids[i];
        const float sc = __fadd_rn(z, gumbel(seed, counter, 0u, static_cast<uint32_t>(id)));
        if (isfinite(sc)) update_best(sc, id, best_score, chosen_id);
    }
    return (chosen_id != INT_MAX) ? chosen_id : best_id;
}

__device__ __forceinline__ void verify_accept_tree_topk_impl(
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_vals, int row_stride,
    int eff_k, const TreeSpec* __restrict__ tree_spec, float temperature, float top_p, float min_p,
    float softcap, uint64_t seed, uint64_t counter, Acceptance* __restrict__ accept_out,
    TreeCommit* __restrict__ commit_out, int32_t* __restrict__ emitted_out, float* work_z,
    float* work_w) {
    const int n_nodes = tree_spec->num_nodes;
    int cur = 0;
    int accepted = 0;
    commit_out->path[0] = 0;
    for (;;) {
        const int32_t* ids = topk_ids + static_cast<std::size_t>(cur) * row_stride;
        const float* vals = topk_vals + static_cast<std::size_t>(cur) * row_stride;
        const int32_t pred = sample_filtered_gumbel_topk(
            ids, vals, eff_k, temperature, top_p, min_p, softcap, seed,
            counter + static_cast<uint64_t>(accepted), work_z, work_w);
        emitted_out[accepted] = pred;
        int next_c = -1;
        uint64_t cm =
            (pred >= 0) ? (tree_spec->child_mask[cur] & prefix_bitmask_u64(n_nodes)) : 0ULL;
        while (cm != 0ULL) {
            const int c = __ffsll(static_cast<long long>(cm)) - 1;
            cm &= (cm - 1ULL);
            if (c > cur && c < n_nodes && tree_spec->tokens[c] == pred) {
                next_c = c;
                break;
            }
        }
        if (next_c < 0 || accepted + 1 >= n_nodes) {
            accept_out->accepted = accepted;
            accept_out->next = pred;
            commit_out->count = accepted + 1;
            return;
        }
        ++accepted;
        commit_out->path[accepted] = static_cast<int16_t>(next_c);
        cur = next_c;
    }
}

__device__ __forceinline__ int32_t warp_sample_sparse_topk(
    float val, int32_t cid, int k_elems, float temperature, int top_k_req, float top_p,
    uint64_t seed, uint64_t counter, int lane, int32_t* __restrict__ sparse_ids_out,
    float* __restrict__ sparse_probs_out, float* __restrict__ top_prob_out = nullptr) {
    if (!(val == val) || cid < 0 || cid == INT_MAX) {
        val = -CUDART_INF_F;
        cid = INT_MAX;
    }
    warp_sort_desc_32(val, cid, lane);

    const int k_keep = (top_k_req > 0 && top_k_req < k_elems) ? top_k_req : k_elems;
    const float max_val = __shfl_sync(0xFFFFFFFFu, val, 0);
    if (!(max_val > -CUDART_INF_F) || !isfinite(max_val)) {
        if (lane < k_elems && sparse_ids_out != nullptr && sparse_probs_out != nullptr) {
            sparse_ids_out[lane] = -1;
            sparse_probs_out[lane] = 0.0f;
        }
        if (top_prob_out != nullptr && lane == 0) *top_prob_out = 0.0f;
        return -1;
    }
    const bool greedy = !(temperature >= k_min_sampling_temperature);
    float p = 0.0f;
    if (greedy) {
        p = (lane == 0) ? 1.0f : 0.0f;
    } else {
        const float inv_t = 1.0f / temperature;
        const float w =
            (lane < k_keep && cid != INT_MAX && val > -CUDART_INF_F)
                ? expf(__fmul_rn(__fsub_rn(val, max_val), inv_t))
                : 0.0f;
        const float z = warp_reduce_sum(w);
        p = (z > 0.0f && z == z) ? __fdiv_rn(w, z) : (lane == 0 ? 1.0f : 0.0f);

        if (top_p > 0.0f && top_p < 1.0f) {
            const float cdf = warp_inclusive_sum(p, lane);
            const float prev_cdf = cdf - p;
            const bool keep = (lane == 0) || (lane < k_keep && prev_cdf < top_p);
            if (!keep) p = 0.0f;
            const float z2 = warp_reduce_sum(p);
            p = (z2 > 0.0f && z2 == z2) ? __fdiv_rn(p, z2) : (lane == 0 ? 1.0f : 0.0f);
        }
    }

    if (lane < k_elems && sparse_ids_out != nullptr && sparse_probs_out != nullptr) {
        sparse_ids_out[lane] = (p > 0.0f && cid != INT_MAX) ? cid : -1;
        sparse_probs_out[lane] = (cid != INT_MAX) ? p : 0.0f;
    }
    if (top_prob_out != nullptr && lane == 0) *top_prob_out = p;

    if (greedy) {
        const int32_t top_tok = __shfl_sync(0xFFFFFFFFu, cid, 0);
        return (top_tok >= 0 && top_tok != INT_MAX) ? top_tok : -1;
    }

    const float inv_t = 1.0f / temperature;
    float g_score = -CUDART_INF_F;
    int g_id = INT_MAX;
    if (lane < k_keep && p > 0.0f && cid >= 0 && cid != INT_MAX) {
        const float z_logit = __fmul_rn(val, inv_t);
        const float sc =
            __fadd_rn(z_logit, gumbel(seed, counter, 0u, static_cast<uint32_t>(cid)));
        if (isfinite(sc)) {
            g_score = sc;
            g_id = cid;
        }
    }
    warp_argmax(g_score, g_id);
    if (g_id != INT_MAX) return g_id;
    const int32_t fallback_tok = __shfl_sync(0xFFFFFFFFu, cid, 0);
    return (fallback_tok >= 0 && fallback_tok != INT_MAX) ? fallback_tok : -1;
}

void launch_select_gumbel_logit(const float* logits, int rows, int vocab, int64_t stride,
                                float softcap, float inv_t, unsigned long long seed,
                                unsigned long long counter, const uint32_t* thr,
                                const int8_t* row_depths, const WorkspaceView& ws, int32_t* out,
                                Stream stream);

void launch_qstats(const float* draft_logits, int rows, int vocab, int64_t stride,
                   float temperature, const WorkspaceView& ws, float* qstats_out, Stream stream);

}  // namespace seppia::kernels::head::detail
