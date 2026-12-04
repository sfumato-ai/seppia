#include "models/common/dflash2.h"

#include "core/cuda/check.h"
#include "core/host/check.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::dflash2::kernels {
namespace {

struct DraftTokenPack {
    int32_t tokens[k_max_block_size];
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ bool topk_better(float v_a, int32_t id_a, float v_b, int32_t id_b) {
    if (v_a != v_b) return v_a > v_b;
    return id_a < id_b;
}

__device__ __forceinline__ float splitmix_uniform_dev(uint64_t seed, int slot) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(slot) + 1ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

template <int HeadDim>
struct HeadVecTraits;

template <>
struct HeadVecTraits<128> {
    using Vec = float4;
    static constexpr int k_elems = 4;

    static __device__ __forceinline__ Vec zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    static __device__ __forceinline__ Vec load(const __nv_bfloat16* ptr) {
        const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    static __device__ __forceinline__ void store(__nv_bfloat16* ptr, Vec v) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&lo);
        raw.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(ptr) = raw;
    }
    static __device__ __forceinline__ Vec scale(Vec v, float s) {
        return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }
    static __device__ __forceinline__ float dot(Vec a, Vec b) {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
    }
    static __device__ __forceinline__ Vec blend(Vec acc, float alpha, float p, Vec v) {
        return make_float4(fmaf(acc.x, alpha, p * v.x), fmaf(acc.y, alpha, p * v.y),
                           fmaf(acc.z, alpha, p * v.z), fmaf(acc.w, alpha, p * v.w));
    }
    static __device__ __forceinline__ Vec add_scaled(Vec tot, Vec a, float ws) {
        return make_float4(fmaf(a.x, ws, tot.x), fmaf(a.y, ws, tot.y), fmaf(a.z, ws, tot.z),
                           fmaf(a.w, ws, tot.w));
    }
};

template <>
struct HeadVecTraits<64> {
    using Vec = float2;
    static constexpr int k_elems = 2;

    static __device__ __forceinline__ Vec zero() { return make_float2(0.0f, 0.0f); }
    static __device__ __forceinline__ Vec load(const __nv_bfloat16* ptr) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr);
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&raw);
        return __bfloat1622float2(v);
    }
    static __device__ __forceinline__ void store(__nv_bfloat16* ptr, Vec v) {
        const __nv_bfloat162 p = __floats2bfloat162_rn(v.x, v.y);
        *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<const uint32_t*>(&p);
    }
    static __device__ __forceinline__ Vec scale(Vec v, float s) {
        return make_float2(v.x * s, v.y * s);
    }
    static __device__ __forceinline__ float dot(Vec a, Vec b) {
        return fmaf(a.x, b.x, a.y * b.y);
    }
    static __device__ __forceinline__ Vec blend(Vec acc, float alpha, float p, Vec v) {
        return make_float2(fmaf(acc.x, alpha, p * v.x), fmaf(acc.y, alpha, p * v.y));
    }
    static __device__ __forceinline__ Vec add_scaled(Vec tot, Vec a, float ws) {
        return make_float2(fmaf(a.x, ws, tot.x), fmaf(a.y, ws, tot.y));
    }
};

__global__ void __launch_bounds__(32)
set_params_kernel(DeviceParams* __restrict__ params, int32_t anchor_token,
                  const int32_t* __restrict__ anchor_dev, int32_t mask_token_id, int block_size,
                  int64_t prefix_len, float temperature, uint64_t seed) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < block_size) {
        const int32_t a = anchor_dev != nullptr ? *anchor_dev : anchor_token;
        params->block_ids[tid] = (tid == 0) ? a : mask_token_id;
    }
    if (tid == 0) {
        params->prefix_len = prefix_len;
        params->temperature = temperature;
        params->seed = seed;
        params->draft_count = block_size - 1;
    }
}

__global__ void __launch_bounds__(32)
override_draft_tokens_kernel(DeviceParams* __restrict__ params, DraftTokenPack pack, int count) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) params->draft_tokens[tid] = pack.tokens[tid];
    if (tid == 0) params->draft_count = count;
}

__global__ void __launch_bounds__(256)
grouped_conv_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out,
                    int hidden, int block_size, int taps, int group_size, int num_groups,
                    int delta_row_stride, int delta_side_offset, bool add_to_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= hidden) return;

    const int g = col / group_size;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset + g;

    float coef = __bfloat162float(base[col]) + __bfloat162float(d_row[0]);
    float acc = coef * __bfloat162float(x[row_off + static_cast<std::size_t>(col)]);

    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float c_tap =
                __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                      static_cast<std::size_t>(col)]) +
                __bfloat162float(d_row[tap * num_groups]);
            const std::size_t prev_off =
                static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
            acc = fmaf(c_tap, __bfloat162float(x[prev_off + static_cast<std::size_t>(col)]), acc);
        }
    }

    const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
    if (add_to_out) {
        const float cur = __bfloat162float(out[row_off + static_cast<std::size_t>(col)]);
        out[row_off + static_cast<std::size_t>(col)] =
            __float2bfloat16_rn(cur + __bfloat162float(fin));
    } else {
        out[row_off + static_cast<std::size_t>(col)] = fin;
    }
}

__global__ void __launch_bounds__(256)
split_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ q,
                 __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, int q_dim,
                 int kv_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int total = q_dim + 2 * kv_dim;
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= total) return;

    const __nv_bfloat16 val =
        qkv[static_cast<std::size_t>(row) * static_cast<std::size_t>(total) +
            static_cast<std::size_t>(col)];
    if (col < q_dim) {
        q[static_cast<std::size_t>(row) * static_cast<std::size_t>(q_dim) +
          static_cast<std::size_t>(col)] = val;
    } else if (col < q_dim + kv_dim) {
        k[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col - q_dim)] = val;
    } else {
        v[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col - q_dim - kv_dim)] = val;
    }
}

__global__ void __launch_bounds__(256)
split_kv_kernel(const __nv_bfloat16* __restrict__ kv, __nv_bfloat16* __restrict__ k,
                __nv_bfloat16* __restrict__ v, int kv_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int total = 2 * kv_dim;
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= total) return;

    const __nv_bfloat16 val =
        kv[static_cast<std::size_t>(row) * static_cast<std::size_t>(total) +
           static_cast<std::size_t>(col)];
    if (col < kv_dim) {
        k[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col)] = val;
    } else {
        v[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col - kv_dim)] = val;
    }
}

__global__ void __launch_bounds__(256)
store_ring_kv_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                     __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring,
                     int64_t start_pos, int ring_slots, int kv_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= kv_dim) return;

    const int64_t slot = (start_pos + static_cast<int64_t>(row)) % static_cast<int64_t>(ring_slots);
    const std::size_t src =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(col);
    const std::size_t dst =
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(col);
    k_ring[dst] = k[src];
    v_ring[dst] = v[src];
}

template <int HeadDim>
__global__ void __launch_bounds__(128)
block_attention_kernel(const __nv_bfloat16* __restrict__ q,
                       const __nv_bfloat16* __restrict__ k_blk,
                       const __nv_bfloat16* __restrict__ v_blk,
                       const __nv_bfloat16* __restrict__ k_ring,
                       const __nv_bfloat16* __restrict__ v_ring, __nv_bfloat16* __restrict__ out,
                       int block_size, int q_heads, int kv_heads,
                       const int64_t* __restrict__ prefix_len_dev, int64_t prefix_len_scalar,
                       int ring_slots, int sliding_window) {
    using Traits = HeadVecTraits<HeadDim>;
    using Vec = typename Traits::Vec;
    constexpr int k_warps = 4;

    const int qh = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = q_heads / kv_heads;
    const int kvh = qh / gqa;
    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;

    const int64_t prefix_len = prefix_len_dev != nullptr ? *prefix_len_dev : prefix_len_scalar;
    const int64_t q_pos = prefix_len + static_cast<int64_t>(qi);
    int64_t k_min = 0;
    if (sliding_window > 0) {
        const int64_t w_lo = q_pos - static_cast<int64_t>(sliding_window - 1);
        if (w_lo > k_min) k_min = w_lo;
    }
    const int64_t r_lo = prefix_len - static_cast<int64_t>(ring_slots);
    if (r_lo > k_min) k_min = r_lo;
    const int64_t ctx_count = (prefix_len > k_min) ? (prefix_len - k_min) : 0;
    const int64_t total_k = ctx_count + static_cast<int64_t>(block_size);

    const std::size_t q_off = static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                              static_cast<std::size_t>(qh) * HeadDim +
                              static_cast<std::size_t>(lane * Traits::k_elems);
    const Vec qv = Traits::scale(Traits::load(q + q_off), rsqrtf(static_cast<float>(HeadDim)));

    float m_i = -INFINITY;
    float l_i = 0.0f;
    Vec acc = Traits::zero();

    const std::size_t head_lane_off =
        static_cast<std::size_t>(kvh) * HeadDim + static_cast<std::size_t>(lane * Traits::k_elems);

    for (int64_t t = warp; t < total_k; t += k_warps) {
        const __nv_bfloat16* k_ptr = nullptr;
        const __nv_bfloat16* v_ptr = nullptr;
        if (t < ctx_count) {
            const int64_t slot = (k_min + t) % static_cast<int64_t>(ring_slots);
            const std::size_t row_off =
                static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) + head_lane_off;
            k_ptr = k_ring + row_off;
            v_ptr = v_ring + row_off;
        } else {
            const int64_t bi = t - ctx_count;
            const std::size_t row_off =
                static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) + head_lane_off;
            k_ptr = k_blk + row_off;
            v_ptr = v_blk + row_off;
        }
        const float score = warp_sum(Traits::dot(qv, Traits::load(k_ptr)));
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
        acc = Traits::blend(acc, alpha, p, Traits::load(v_ptr));
    }

    __shared__ float sm_m[k_warps];
    __shared__ float sm_l[k_warps];
    __shared__ Vec sm_acc[k_warps * 32];

    if (lane == 0) {
        sm_m[warp] = m_i;
        sm_l[warp] = l_i;
    }
    sm_acc[warp * 32 + lane] = acc;
    __syncthreads();

    if (warp == 0) {
        const float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float l_all = 0.0f;
        Vec tot = Traits::zero();
#pragma unroll
        for (int w = 0; w < k_warps; ++w) {
            const float lw = sm_l[w];
            if (lw > 0.0f) {
                const float ws = expf(sm_m[w] - m_all);
                l_all = fmaf(lw, ws, l_all);
                tot = Traits::add_scaled(tot, sm_acc[w * 32 + lane], ws);
            }
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        Traits::store(out + q_off, Traits::scale(tot, inv));
    }
}

__device__ void insert_topk_smem(float* sm_vals, int32_t* sm_ids, int top_k, float v, int32_t id) {
    if (!topk_better(v, id, sm_vals[top_k - 1], sm_ids[top_k - 1])) return;
    int pos = top_k - 1;
    while (pos > 0 && topk_better(v, id, sm_vals[pos - 1], sm_ids[pos - 1])) {
        sm_vals[pos] = sm_vals[pos - 1];
        sm_ids[pos] = sm_ids[pos - 1];
        --pos;
    }
    sm_vals[pos] = v;
    sm_ids[pos] = id;
}

__device__ void merge_smem_tile(bool pass, float v, int32_t id, int tid, int top_k, float* sm_vals,
                                int32_t* sm_ids, float* sm_cvals, int32_t* sm_cids, int* sm_count,
                                float* sm_kth_val, int32_t* sm_kth_id) {
    if (!__syncthreads_or(pass)) return;
    if (pass) {
        const int slot = atomicAdd(sm_count, 1);
        sm_cvals[slot] = v;
        sm_cids[slot] = id;
    }
    __syncthreads();
    if (tid == 0) {
        const int n = *sm_count;
        for (int i = 0; i < n; ++i) {
            insert_topk_smem(sm_vals, sm_ids, top_k, sm_cvals[i], sm_cids[i]);
        }
        *sm_kth_val = sm_vals[top_k - 1];
        *sm_kth_id = sm_ids[top_k - 1];
        *sm_count = 0;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256)
topk_stage1_kernel(const float* __restrict__ logits, int valid_vocab, int row_stride, int top_k,
                   float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int chunk_len = (valid_vocab + k_topk_chunks - 1) / k_topk_chunks;
    const int begin = chunk * chunk_len;
    const int end = (begin + chunk_len < valid_vocab) ? (begin + chunk_len) : valid_vocab;

    __shared__ float sm_vals[k_max_top_k];
    __shared__ int32_t sm_ids[k_max_top_k];
    __shared__ float sm_cvals[256];
    __shared__ int32_t sm_cids[256];
    __shared__ int sm_count;
    __shared__ float sm_kth_val;
    __shared__ int32_t sm_kth_id;

    if (tid < top_k) {
        sm_vals[tid] = -INFINITY;
        sm_ids[tid] = 0x7FFFFFFF;
    }
    if (tid == 0) {
        sm_count = 0;
        sm_kth_val = -INFINITY;
        sm_kth_id = 0x7FFFFFFF;
    }
    __syncthreads();

    const float* row_ptr = logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_stride);
    for (int base = begin; base < end; base += 256) {
        const int idx = base + tid;
        const bool in_bounds = idx < end;
        const float v = in_bounds ? row_ptr[idx] : -INFINITY;
        const bool pass = in_bounds && topk_better(v, idx, sm_kth_val, sm_kth_id);
        merge_smem_tile(pass, v, idx, tid, top_k, sm_vals, sm_ids, sm_cvals, sm_cids, &sm_count,
                        &sm_kth_val, &sm_kth_id);
    }

    if (tid < top_k) {
        const std::size_t out_idx =
            (static_cast<std::size_t>(row) * k_topk_chunks + static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        stage_vals[out_idx] = sm_vals[tid];
        stage_ids[out_idx] = sm_ids[tid];
    }
}

__global__ void __launch_bounds__(256)
topk_stage2_kernel(const float* __restrict__ stage_vals, const int32_t* __restrict__ stage_ids,
                   int top_k, float output_multiplier, float pre_softcap,
                   int32_t* __restrict__ cand_ids_out, float* __restrict__ unary_logits_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int total = k_topk_chunks * top_k;

    __shared__ float sm_vals[k_max_top_k];
    __shared__ int32_t sm_ids[k_max_top_k];
    __shared__ float sm_cvals[256];
    __shared__ int32_t sm_cids[256];
    __shared__ int sm_count;
    __shared__ float sm_kth_val;
    __shared__ int32_t sm_kth_id;

    if (tid < top_k) {
        sm_vals[tid] = -INFINITY;
        sm_ids[tid] = 0x7FFFFFFF;
    }
    if (tid == 0) {
        sm_count = 0;
        sm_kth_val = -INFINITY;
        sm_kth_id = 0x7FFFFFFF;
    }
    __syncthreads();

    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(total);
    for (int base = 0; base < total; base += 256) {
        const int i = base + tid;
        const bool in_bounds = i < total;
        const float v = in_bounds ? stage_vals[row_off + static_cast<std::size_t>(i)] : -INFINITY;
        const int32_t id = in_bounds ? stage_ids[row_off + static_cast<std::size_t>(i)] : 0x7FFFFFFF;
        const bool pass = in_bounds && (id != 0x7FFFFFFF) && topk_better(v, id, sm_kth_val, sm_kth_id);
        merge_smem_tile(pass, v, id, tid, top_k, sm_vals, sm_ids, sm_cvals, sm_cids, &sm_count,
                        &sm_kth_val, &sm_kth_id);
    }

    if (tid < top_k) {
        float v = sm_vals[tid] * output_multiplier;
        if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
        const std::size_t out_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        cand_ids_out[out_idx] = sm_ids[tid];
        unary_logits_out[out_idx] = v;
    }
}

// Unswizzles [m0|s2, m3|s0, m1|s3, m2|s1] sign-magnitude words to two's-complement int8x4; nz prevents -0 byte carry.
__device__ __forceinline__ uint32_t i8_sm_word_to_i8x4(uint32_t word) {
    const uint32_t mags = __byte_perm(word, 0u, 0x1320u) & 0x7F7F7F7Fu;
    const uint32_t nz = (mags + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t signs = __byte_perm(word, 0u, 0x2031u) & nz;
    const uint32_t sbit = signs >> 7;
    const uint32_t mask = signs | (signs - sbit);
    return (mags ^ mask) + sbit;
}

template <bool Int8Codebook>
__device__ __forceinline__ float read_codebook(const void* data, const float* scales, int32_t row,
                                               int col, int rank) {
    if constexpr (Int8Codebook) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 2) +
            static_cast<std::size_t>(col >> 2);
        const uint32_t unpacked = i8_sm_word_to_i8x4(qw[word_idx]);
        const int8_t v = static_cast<int8_t>((unpacked >> ((col & 3) * 8)) & 0xFFu);
        return static_cast<float>(v) * scales[row];
    } else {
        const std::size_t idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank) +
            static_cast<std::size_t>(col);
        const auto* b = static_cast<const __nv_bfloat16*>(data);
        return __bfloat162float(b[idx]);
    }
}

template <bool Int8Codebook>
__global__ void __launch_bounds__(256)
selector_walk_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
                     const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
                     const float* __restrict__ pred_scales, const void* __restrict__ succ_data,
                     const float* __restrict__ succ_scales, const int32_t* __restrict__ anchor_dev,
                     int32_t anchor_scalar, const float* __restrict__ temp_dev, float temp_scalar,
                     const uint64_t* __restrict__ seed_dev, uint64_t seed_scalar, int slots,
                     int top_k, int rank, float post_softcap,
                     int32_t* __restrict__ draft_tokens_out, int32_t* __restrict__ draft_count_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ float sm_probs[k_max_top_k];
    __shared__ int32_t sm_pred_tok;

    if (tid == 0) {
        sm_pred_tok = anchor_dev != nullptr ? *anchor_dev : anchor_scalar;
    }

    const float temperature = temp_dev != nullptr ? *temp_dev : temp_scalar;
    const uint64_t seed = seed_dev != nullptr ? *seed_dev : seed_scalar;

    for (int slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const std::size_t h_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(rank);

        for (int r = tid; r < rank; r += 256) {
            const float pv = read_codebook<Int8Codebook>(pred_data, pred_scales, pred_tok, r, rank);
            const float hv = __bfloat162float(h_sel[h_off + static_cast<std::size_t>(r)]);
            sm_ph[r] = pv * hv;
        }
        __syncthreads();

        const std::size_t c_base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += 8) {
            const int32_t cand_tok = cand_ids[c_base + static_cast<std::size_t>(c)];
            float acc = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                acc = fmaf(sm_ph[r],
                           read_codebook<Int8Codebook>(succ_data, succ_scales, cand_tok, r, rank),
                           acc);
            }
            const float dot = warp_sum(acc);
            if (lane == 0) {
                float s = unary_logits[c_base + static_cast<std::size_t>(c)] + dot;
                if (post_softcap > 0.0f) s = post_softcap * tanhf(s / post_softcap);
                sm_scores[c] = s;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_idx = 0;
            if (temperature <= 0.0f) {
                float best_val = -INFINITY;
                for (int c = 0; c < top_k; ++c) {
                    const float v = sm_scores[c];
                    if (v != v) {
                        best_idx = c;
                        break;
                    }
                    if (c == 0 || v > best_val) {
                        best_val = v;
                        best_idx = c;
                    }
                }
            } else {
                float max_s = sm_scores[0];
                for (int c = 1; c < top_k; ++c) max_s = fmaxf(max_s, sm_scores[c]);
                float sum_p = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    const float p = expf((sm_scores[c] - max_s) / temperature);
                    sm_probs[c] = p;
                    sum_p += p;
                }
                const float u = splitmix_uniform_dev(seed, slot);
                float cum = 0.0f;
                best_idx = top_k - 1;
                for (int c = 0; c < top_k; ++c) {
                    cum += sm_probs[c] / sum_p;
                    if (u < cum) {
                        best_idx = c;
                        break;
                    }
                }
            }
            const int32_t chosen = cand_ids[c_base + static_cast<std::size_t>(best_idx)];
            draft_tokens_out[slot] = chosen;
            sm_pred_tok = chosen;
        }
    }

    if (tid == 0 && draft_count_out != nullptr) *draft_count_out = slots;
}

}

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                uint64_t seed, Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2::set_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, prefix_len, temperature, seed);
    CUDA_CHECK(cudaGetLastError());
}

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && count >= 0 && count <= k_max_block_size,
                 "dflash2::override_draft_tokens: invalid arguments");
    DraftTokenPack pack{};
    for (int i = 0; i < count; ++i) pack.tokens[i] = host_tokens[i];
    override_draft_tokens_kernel<<<1, 32, 0, stream>>>(params_dev, pack, count);
    CUDA_CHECK(cudaGetLastError());
}

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && out != nullptr,
                 "dflash2::grouped_conv: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv: invalid shape");
    const int num_groups = hidden / group_size;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((hidden + 255) / 256));
    grouped_conv_kernel<<<grid, 256, 0, stream>>>(x, delta, base, out, hidden, block_size, taps,
                                                  group_size, num_groups, delta_row_stride,
                                                  delta_side_offset, add_to_out);
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
               int tokens, int q_dim, int kv_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(qkv != nullptr && q != nullptr && k != nullptr && v != nullptr,
                 "dflash2::split_qkv: null pointer");
    const int total = q_dim + 2 * kv_dim;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((total + 255) / 256));
    split_qkv_kernel<<<grid, 256, 0, stream>>>(qkv, q, k, v, q_dim, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void split_kv(const __nv_bfloat16* kv, __nv_bfloat16* k, __nv_bfloat16* v, int tokens, int kv_dim,
              Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(kv != nullptr && k != nullptr && v != nullptr, "dflash2::split_kv: null pointer");
    const int total = 2 * kv_dim;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((total + 255) / 256));
    split_kv_kernel<<<grid, 256, 0, stream>>>(kv, k, v, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void store_ring_kv(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* k_ring,
                   __nv_bfloat16* v_ring, int tokens, int64_t start_pos, int ring_slots,
                   int kv_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(k != nullptr && v != nullptr && k_ring != nullptr && v_ring != nullptr &&
                     ring_slots > 0 && kv_dim > 0,
                 "dflash2::store_ring_kv: invalid arguments");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((kv_dim + 255) / 256));
    store_ring_kv_kernel<<<grid, 256, 0, stream>>>(k, v, k_ring, v_ring, start_pos, ring_slots,
                                                   kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, Stream stream) {
    SEPPIA_CHECK(q != nullptr && k_blk != nullptr && v_blk != nullptr && k_ring != nullptr &&
                     v_ring != nullptr && out != nullptr,
                 "dflash2::block_attention: null pointer");
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     ring_slots > 0,
                 "dflash2::block_attention: invalid shape");
    const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(block_size));
    if (head_dim == 128) {
        block_attention_kernel<128><<<grid, 128, 0, stream>>>(
            q, k_blk, v_blk, k_ring, v_ring, out, block_size, q_heads, kv_heads, prefix_len_dev,
            prefix_len, ring_slots, sliding_window);
    } else if (head_dim == 64) {
        block_attention_kernel<64><<<grid, 128, 0, stream>>>(
            q, k_blk, v_blk, k_ring, v_ring, out, block_size, q_heads, kv_heads, prefix_len_dev,
            prefix_len, ring_slots, sliding_window);
    } else {
        throw std::invalid_argument("dflash2::block_attention: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(logits != nullptr && stage_vals != nullptr && stage_ids != nullptr &&
                     cand_ids_out != nullptr && unary_logits_out != nullptr,
                 "dflash2::topk_candidates: null pointer");
    SEPPIA_CHECK(valid_vocab >= top_k && row_stride >= valid_vocab && top_k >= 1 &&
                     top_k <= k_max_top_k,
                 "dflash2::topk_candidates: invalid shape");
    const dim3 grid1(static_cast<unsigned>(k_topk_chunks), static_cast<unsigned>(rows));
    topk_stage1_kernel<<<grid1, 256, 0, stream>>>(logits, valid_vocab, row_stride, top_k,
                                                  stage_vals, stage_ids);
    CUDA_CHECK(cudaGetLastError());
    topk_stage2_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        stage_vals, stage_ids, top_k, output_multiplier, pre_softcap, cand_ids_out,
        unary_logits_out);
    CUDA_CHECK(cudaGetLastError());
}

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, const uint64_t* seed_dev, uint64_t seed, int slots,
                   int top_k, int rank, float post_softcap, int32_t* draft_tokens_out,
                   int32_t* draft_count_out, Stream stream) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     draft_tokens_out != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(slots >= 1 && top_k >= 1 && top_k <= k_max_top_k && rank >= 1 &&
                     rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector_walk: codebook formats must match");
    if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector_walk: int8 codebooks require scales");
        selector_walk_kernel<true><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data,
            static_cast<const float*>(pred_codebook.scales), succ_codebook.data,
            static_cast<const float*>(succ_codebook.scales), anchor_dev, anchor_token,
            temperature_dev, temperature, seed_dev, seed, slots, top_k, rank, post_softcap,
            draft_tokens_out, draft_count_out);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        selector_walk_kernel<false><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, nullptr, succ_codebook.data,
            nullptr, anchor_dev, anchor_token, temperature_dev, temperature, seed_dev, seed, slots,
            top_k, rank, post_softcap, draft_tokens_out, draft_count_out);
    } else {
        throw std::invalid_argument("dflash2::selector_walk: unsupported codebook format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}
