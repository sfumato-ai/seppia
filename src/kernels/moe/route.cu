#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

constexpr int k_experts = 128;
constexpr int k_topk = 8;
constexpr int k_hidden = 2304;

__global__ void __launch_bounds__(256)
topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int tokens,
            int32_t* __restrict__ idx, float* __restrict__ wts, int32_t* __restrict__ counts) {
    __shared__ int sh_counts[k_experts];
    const int tid = static_cast<int>(threadIdx.x);
    if (counts != nullptr && tid < k_experts) sh_counts[tid] = 0;
    if (counts != nullptr) __syncthreads();

    const int t = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    const int lane = tid & 31;
    if (t < tokens) {
        const float* lrow = logits + static_cast<std::size_t>(t) * k_experts;
        float sc[4];
        uint64_t key[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = lane + 32 * i;
            sc[i] = 1.0f / (1.0f + expf(-__ldg(lrow + e)));
            const uint32_t o = float_order_key(sc[i] + __ldg(bias + e) + 0.0f);
            key[i] = (static_cast<uint64_t>(o) << 7) | static_cast<uint64_t>(k_experts - 1 - e);
        }

        int sel_e = 0;
        float sel_s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            uint64_t best = key[0] > key[1] ? key[0] : key[1];
            const uint64_t b23 = key[2] > key[3] ? key[2] : key[3];
            if (b23 > best) best = b23;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, o);
                if (other > best) best = other;
            }
            const int win_e = (k_experts - 1) - static_cast<int>(best & 127u);
            const int win_lane = win_e & 31;
            const int win_slot = win_e >> 5;
            float my_s = sc[0];
            if (win_slot == 1) my_s = sc[1];
            else if (win_slot == 2) my_s = sc[2];
            else if (win_slot == 3) my_s = sc[3];
            if (lane == win_lane) {
                if (win_slot == 0) key[0] = 0ULL;
                else if (win_slot == 1) key[1] = 0ULL;
                else if (win_slot == 2) key[2] = 0ULL;
                else key[3] = 0ULL;
            }
            const float win_s = __shfl_sync(0xFFFFFFFFu, my_s, win_lane);
            if (lane == k) {
                sel_e = win_e;
                sel_s = win_s;
            }
        }

        if (lane < k_topk) {
            float sum = sel_s;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFu, sum, o);
            const std::size_t off = static_cast<std::size_t>(t) * k_topk + lane;
            idx[off] = sel_e;
            wts[off] = sel_s / (sum + 1e-20f) * 8.0f;
            if (counts != nullptr) atomicAdd(&sh_counts[sel_e], 1);
        }
    }

    if (counts != nullptr) {
        __syncthreads();
        if (tid < k_experts && sh_counts[tid] > 0) atomicAdd(counts + tid, sh_counts[tid]);
    }
}

__global__ void __launch_bounds__(1024, 1)
route_kernel(const int32_t* __restrict__ idx, int tokens, int tr, RouteWork w) {
    __shared__ int sh_counts[k_experts];
    __shared__ int offs[k_experts];
    __shared__ int tile0[k_experts];
    __shared__ int cursor[k_experts];
    __shared__ int warp_c[4];
    __shared__ int warp_t[4];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < k_experts) {
        sh_counts[tid] = 0;
        cursor[tid] = 0;
    }
    __syncthreads();

    const int total_pairs4 = (tokens * k_topk) >> 2;
    const auto* idx4 = reinterpret_cast<const int4*>(idx);
    for (int p4 = tid; p4 < total_pairs4; p4 += blockDim.x) {
        const int4 v = __ldg(idx4 + p4);
        atomicAdd(&sh_counts[v.x], 1);
        atomicAdd(&sh_counts[v.y], 1);
        atomicAdd(&sh_counts[v.z], 1);
        atomicAdd(&sh_counts[v.w], 1);
    }
    __syncthreads();

    if (tid < k_experts) {
        const int c = sh_counts[tid];
        const int tc = (c + tr - 1) / tr;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int sc = c;
        int st = tc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int oc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            const int ot = __shfl_up_sync(0xFFFFFFFFu, st, off);
            if (lane >= off) {
                sc += oc;
                st += ot;
            }
        }
        if (lane == 31) {
            warp_c[warp] = sc;
            warp_t[warp] = st;
        }
        offs[tid] = sc - c;
        tile0[tid] = st - tc;
        if (w.counts != nullptr) w.counts[tid] = c;
    }
    __syncthreads();

    if (tid < k_experts) {
        const int warp = tid >> 5;
        int wc = 0;
        int wt = 0;
        if (warp > 0) {
            wc += warp_c[0];
            wt += warp_t[0];
        }
        if (warp > 1) {
            wc += warp_c[1];
            wt += warp_t[1];
        }
        if (warp > 2) {
            wc += warp_c[2];
            wt += warp_t[2];
        }
        const int o = offs[tid] + wc;
        const int t0 = tile0[tid] + wt;
        offs[tid] = o;
        const int c = sh_counts[tid];
        if (tid == k_experts - 1) *w.tiles_n = t0 + (c + tr - 1) / tr;
        for (int i = 0; i * tr < c; ++i) {
            w.tiles[t0 + i] = TileDesc{tid, o + i * tr, min(tr, c - i * tr), 0};
        }
    }
    __syncthreads();

    for (int p4 = tid; p4 < total_pairs4; p4 += blockDim.x) {
        const int4 v = __ldg(idx4 + p4);
        const int p0 = p4 << 2;
        const int tok = p0 >> 3;
        const int es[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = es[j];
            const int pos = offs[e] + atomicAdd(&cursor[e], 1);
            w.pair_token[pos] = tok;
            w.pair_dst[pos] = p0 + j;
        }
    }
}

__global__ void __launch_bounds__(k_hidden / 8)
combine_kernel(const uint4* __restrict__ down, const float* __restrict__ wts,
               uint4* __restrict__ out) {
    constexpr std::size_t k_row_u4 = k_hidden / 8;
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_last = l2::policy<l2::Evict::last>();

    const auto* w4 = reinterpret_cast<const float4*>(wts + static_cast<std::size_t>(t) * k_topk);
    const float4 w0 = __ldg(w4);
    const float4 w1 = __ldg(w4 + 1);
    const float ws[k_topk] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    const uint4* base = down + static_cast<std::size_t>(t) * k_topk * k_row_u4 + c;
    uint4 d_cur = l2::ld_stream_256b<l2::Evict::first>(base, pol_first);

    float acc[8];
#pragma unroll
    for (int k = 0; k < k_topk; ++k) {
        uint4 d_next{};
        if (k + 1 < k_topk) {
            d_next = l2::ld_stream_256b<l2::Evict::first>(base + (k + 1) * k_row_u4, pol_first);
        }
        const float wk = ws[k];
        // Explicit __fmul_rn/__fadd_rn preserves exact 0-ULP parity with reference FP32 reduction.
        const float p[8] = {
            __fmul_rn(bf16_lo_to_f32(d_cur.x), wk), __fmul_rn(bf16_hi_to_f32(d_cur.x), wk),
            __fmul_rn(bf16_lo_to_f32(d_cur.y), wk), __fmul_rn(bf16_hi_to_f32(d_cur.y), wk),
            __fmul_rn(bf16_lo_to_f32(d_cur.z), wk), __fmul_rn(bf16_hi_to_f32(d_cur.z), wk),
            __fmul_rn(bf16_lo_to_f32(d_cur.w), wk), __fmul_rn(bf16_hi_to_f32(d_cur.w), wk),
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = k == 0 ? p[i] : __fadd_rn(acc[i], p[i]);
        d_cur = d_next;
    }

    const uint4 packed = make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                                    pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
    l2::st16<l2::Evict::last>(out + static_cast<std::size_t>(t) * k_row_u4 + c, packed, pol_last);
}

__global__ void __launch_bounds__(256)
topk_generic_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int tokens,
                    int experts, int top_k, int32_t* __restrict__ idx, float* __restrict__ wts,
                    int32_t* __restrict__ counts) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* lrow = logits + static_cast<std::size_t>(t) * experts;
    int32_t* irow = idx + static_cast<std::size_t>(t) * top_k;
    float* wrow = wts + static_cast<std::size_t>(t) * top_k;

    __shared__ uint64_t sh_key[256];
    __shared__ float sh_sig[256];
    __shared__ int picked[32];
    __shared__ float picked_s[32];

    for (int r = 0; r < top_k; ++r) {
        uint64_t best_key = 0ULL;
        float best_sig = 0.0f;
        for (int e = tid; e < experts; e += 256) {
            bool used = false;
            for (int p = 0; p < r; ++p) {
                if (picked[p] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float s = 1.0f / (1.0f + expf(-lrow[e]));
            const float b = bias ? bias[e] : 0.0f;
            const uint32_t o = float_order_key(s + b + 0.0f);
            const uint64_t key =
                (static_cast<uint64_t>(o) << 16) | static_cast<uint64_t>(experts - 1 - e);
            if (key > best_key) {
                best_key = key;
                best_sig = s;
            }
        }
        sh_key[tid] = best_key;
        sh_sig[tid] = best_sig;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sh_key[tid + s] > sh_key[tid]) {
                sh_key[tid] = sh_key[tid + s];
                sh_sig[tid] = sh_sig[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            picked[r] = (experts - 1) - static_cast<int>(sh_key[0] & 0xFFFFu);
            picked_s[r] = sh_sig[0];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += picked_s[r];
        const float scale = static_cast<float>(top_k) / (sum + 1e-20f);
        for (int r = 0; r < top_k; ++r) {
            irow[r] = picked[r];
            wrow[r] = picked_s[r] * scale;
            if (counts != nullptr) atomicAdd(&counts[picked[r]], 1);
        }
    }
}

__global__ void __launch_bounds__(256)
route_generic_kernel(const int32_t* __restrict__ idx, int tokens, int experts, int top_k, int tr,
                     RouteWork w) {
    const int tid = static_cast<int>(threadIdx.x);
    const int total_pairs = tokens * top_k;
    for (int e = tid; e < experts; e += 256) w.counts[e] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) atomicAdd(&w.counts[idx[p]], 1);
    __syncthreads();
    if (tid == 0) {
        int pair_off = 0;
        int tile_off = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = w.counts[e];
            const int nt = c > 0 ? (c + tr - 1) / tr : 0;
            for (int i = 0; i < nt; ++i) {
                w.tiles[tile_off + i] = TileDesc{e, pair_off + i * tr, min(tr, c - i * tr), 0};
            }
            w.counts[e] = pair_off;
            pair_off += c;
            tile_off += nt;
        }
        *w.tiles_n = tile_off;
    }
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) {
        const int e = idx[p];
        const int pos = atomicAdd(&w.counts[e], 1);
        w.pair_token[pos] = p / top_k;
        w.pair_dst[pos] = p;
    }
}

__global__ void __launch_bounds__(256)
combine_generic_kernel(const uint16_t* __restrict__ down, const float* __restrict__ wts, int hidden,
                       int top_k, uint16_t* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* tw = wts + static_cast<std::size_t>(t) * top_k;
    const uint16_t* base = down + static_cast<std::size_t>(t) * top_k * hidden;
    uint16_t* dst = out + static_cast<std::size_t>(t) * hidden;
    for (int c = tid; c < hidden; c += 256) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc = __fadd_rn(acc, __fmul_rn(bf16_lo_to_f32(base[static_cast<std::size_t>(k) * hidden + c]), tw[k]));
        }
        dst[c] = static_cast<uint16_t>(pack_bf16x2(acc, 0.0f) & 0xFFFFu);
    }
}

}  // namespace

void topk(const float* logits_f32, const float* bias_f32, int tokens, int32_t* idx, float* wts,
          int32_t* counts, Stream stream, const Shape& shape) {
    SEPPIA_CHECK(tokens >= 0, "moe::topk: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(shape.experts > 0 && shape.top_k > 0 && shape.top_k <= 32 &&
                     shape.top_k <= shape.experts,
                 "moe::topk: invalid shape");
    SEPPIA_CHECK(logits_f32 != nullptr && idx != nullptr && wts != nullptr,
                 "moe::topk: null pointer");
    if (counts != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(
            counts, 0, static_cast<std::size_t>(shape.experts) * sizeof(int32_t), stream));
    }
    if (shape.experts == k_experts && shape.top_k == k_topk && bias_f32 != nullptr) {
        topk_kernel<<<static_cast<unsigned>((tokens + 7) / 8), 256, 0, stream>>>(
            logits_f32, bias_f32, tokens, idx, wts, counts);
    } else {
        topk_generic_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            logits_f32, bias_f32, tokens, shape.experts, shape.top_k, idx, wts, counts);
    }
    CUDA_CHECK(cudaGetLastError());
}

void route(const int32_t* idx, int tokens, const RouteWork& work, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::route: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(idx != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     work.pair_token != nullptr && work.pair_dst != nullptr,
                 "moe::route: null pointer");
    const Shape& s = work.shape;
    SEPPIA_CHECK(s.experts > 0 && s.top_k > 0, "moe::route: invalid shape");
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, "moe::route: tile_rows must be 32 or 128");
    const int need_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    SEPPIA_CHECK(work.max_tiles == 0 || work.max_tiles >= need_tiles,
                 "moe::route: work.tiles capacity too small");
    if (s.experts == k_experts && s.top_k == k_topk) {
        route_kernel<<<1, 1024, 0, stream>>>(idx, tokens, tr, work);
    } else {
        SEPPIA_CHECK(work.counts != nullptr, "moe::route: generic route requires counts");
        route_generic_kernel<<<1, 256, 0, stream>>>(idx, tokens, s.experts, s.top_k, tr, work);
    }
    CUDA_CHECK(cudaGetLastError());
}

void combine(const uint16_t* down_bf16, const float* wts, int tokens, uint16_t* out_bf16,
             Stream stream, const Shape& shape) {
    SEPPIA_CHECK(tokens >= 0, "moe::combine: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(shape.hidden > 0 && shape.top_k > 0, "moe::combine: invalid shape");
    SEPPIA_CHECK(down_bf16 != nullptr && wts != nullptr && out_bf16 != nullptr,
                 "moe::combine: null pointer");
    if (shape.hidden == k_hidden && shape.top_k == k_topk) {
        combine_kernel<<<static_cast<unsigned>(tokens), k_hidden / 8, 0, stream>>>(
            reinterpret_cast<const uint4*>(down_bf16), wts, reinterpret_cast<uint4*>(out_bf16));
    } else {
        combine_generic_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            down_bf16, wts, shape.hidden, shape.top_k, out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
