#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "models/nemochonk/arch.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

__global__ void __launch_bounds__(256, 2)
pixtral_patch_conv_kernel(const float* __restrict__ rgb_f32,
                          const __nv_bfloat16* __restrict__ conv_w,
                          __nv_bfloat16* __restrict__ out, int height, int width, int patch_size,
                          int grid_w, int hidden, bool apply_clip_norm) {
    const int patch_idx = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (d >= hidden) return;

    const int py = patch_idx / grid_w;
    const int px = patch_idx - py * grid_w;
    const int y0 = py * patch_size;
    const int x0 = px * patch_size;
    const int pp = patch_size * patch_size;

    const __nv_bfloat16* const w_row =
        conv_w + static_cast<std::size_t>(d) * 3u * static_cast<std::size_t>(pp);

    constexpr float k_m0 = 0.48145466f;
    constexpr float k_m1 = 0.4578275f;
    constexpr float k_m2 = 0.40821073f;
    constexpr float k_is0 = 1.0f / 0.26862954f;
    constexpr float k_is1 = 1.0f / 0.26130258f;
    constexpr float k_is2 = 1.0f / 0.27577711f;

    float acc = 0.0f;
    for (int dy = 0; dy < patch_size; ++dy) {
        const int y = y0 + dy;
        for (int dx = 0; dx < patch_size; ++dx) {
            const int x = x0 + dx;
            const std::size_t pix = (static_cast<std::size_t>(y) * width + x) * 3u;
            float r = __ldg(rgb_f32 + pix);
            float g = __ldg(rgb_f32 + pix + 1);
            float b = __ldg(rgb_f32 + pix + 2);
            if (apply_clip_norm) {
                r = (r - k_m0) * k_is0;
                g = (g - k_m1) * k_is1;
                b = (b - k_m2) * k_is2;
            }
            const int k_off = dy * patch_size + dx;
            acc = fmaf(r, __bfloat162float(__ldg(w_row + k_off)), acc);
            acc = fmaf(g, __bfloat162float(__ldg(w_row + pp + k_off)), acc);
            acc = fmaf(b, __bfloat162float(__ldg(w_row + 2 * pp + k_off)), acc);
        }
    }
    out[static_cast<std::size_t>(patch_idx) * hidden + d] = __float2bfloat16(acc);
}

__global__ void __launch_bounds__(256, 4)
pixtral_rope_2d_interleaved_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                   int grid_h, int grid_w, int heads, int head_dim,
                                   float log_theta_neg2_over_d) {
    const int n_tokens = grid_h * grid_w;
    const int half = head_dim >> 1;
    const int quarter = half >> 1;
    const std::size_t total_pairs =
        static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(heads) * half;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total_pairs) return;

    const int pair = static_cast<int>(idx % static_cast<std::size_t>(half));
    const std::size_t th = idx / static_cast<std::size_t>(half);
    const int tok = static_cast<int>(th / static_cast<std::size_t>(heads));
    const int row = tok / grid_w;
    const int col = tok - row * grid_w;

    const bool is_h = pair < quarter;
    const int freq_idx = is_h ? (2 * pair) : (2 * (pair - quarter) + 1);
    const float freq = __expf(static_cast<float>(freq_idx) * log_theta_neg2_over_d);
    const float angle = static_cast<float>(is_h ? row : col) * freq;
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(angle, &s, &c);

    const std::size_t off = th * static_cast<std::size_t>(head_dim) + static_cast<std::size_t>(2 * pair);
    {
        const float x0 = __bfloat162float(q[off]);
        const float x1 = __bfloat162float(q[off + 1]);
        q[off] = __float2bfloat16(fmaf(x0, c, -x1 * s));
        q[off + 1] = __float2bfloat16(fmaf(x0, s, x1 * c));
    }
    if (k != nullptr) {
        const float x0 = __bfloat162float(k[off]);
        const float x1 = __bfloat162float(k[off + 1]);
        k[off] = __float2bfloat16(fmaf(x0, c, -x1 * s));
        k[off + 1] = __float2bfloat16(fmaf(x0, s, x1 * c));
    }
}

__global__ void __launch_bounds__(128, 2)
pixtral_vit_attn_bf16_kernel(const __nv_bfloat16* __restrict__ q,
                             const __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ v,
                             __nv_bfloat16* __restrict__ out, int tokens, int heads, int head_dim,
                             float scale) {
    const int qi = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (qi >= tokens || h >= heads) return;

    __shared__ float s_w[4];
    const int stride = heads * head_dim;
    const std::size_t q_base = static_cast<std::size_t>(qi) * stride + static_cast<std::size_t>(h) * head_dim;
    const float qv = (tid < head_dim) ? __bfloat162float(__ldg(q + q_base + tid)) : 0.0f;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int ki = 0; ki < tokens; ++ki) {
        const std::size_t kv_base =
            static_cast<std::size_t>(ki) * stride + static_cast<std::size_t>(h) * head_dim;
        const float kv = (tid < head_dim) ? __bfloat162float(__ldg(k + kv_base + tid)) : 0.0f;
        float dot = qv * kv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) s_w[warp] = dot;
        __syncthreads();
        const float score = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        __syncthreads();

        const float new_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_m);
        const float p = expf(score - new_m);
        const float vv = (tid < head_dim) ? __bfloat162float(__ldg(v + kv_base + tid)) : 0.0f;
        acc = fmaf(acc, alpha, p * vv);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_m;
    }

    if (tid < head_dim) {
        out[q_base + tid] = __float2bfloat16(acc / fmaxf(l_sum, 1e-20f));
    }
}

__global__ void __launch_bounds__(256, 4)
pixtral_patch_merge_channel_major_kernel(const uint16_t* __restrict__ in,
                                         uint16_t* __restrict__ out, int grid_h, int grid_w,
                                         int hidden, int merge_size) {
    const int mh = grid_h / merge_size;
    const int mw = grid_w / merge_size;
    const int m2 = merge_size * merge_size;
    const int out_dim = hidden * m2;
    const std::size_t total =
        static_cast<std::size_t>(mh) * static_cast<std::size_t>(mw) * static_cast<std::size_t>(out_dim);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total) return;

    const int col = static_cast<int>(idx % static_cast<std::size_t>(out_dim));
    const int tile = static_cast<int>(idx / static_cast<std::size_t>(out_dim));
    const int ry = tile / mw;
    const int rx = tile - ry * mw;

    const int d = col / m2;
    const int sub = col - d * m2;
    const int dy = sub / merge_size;
    const int dx = sub - dy * merge_size;
    const int sy = ry * merge_size + dy;
    const int sx = rx * merge_size + dx;
    const std::size_t src_idx =
        (static_cast<std::size_t>(sy) * grid_w + static_cast<std::size_t>(sx)) * hidden + d;
    out[idx] = __ldg(in + src_idx);
}

__global__ void __launch_bounds__(256, 4)
pixtral_scatter_image_tokens_kernel(uint16_t* __restrict__ hidden_buf,
                                    const uint16_t* __restrict__ patches,
                                    const uint16_t* __restrict__ break_emb,
                                    const uint16_t* __restrict__ end_emb, int dst_offset_rows,
                                    int img_tok_start, int img_tok_count, int grid_h, int grid_w,
                                    int hidden) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(img_tok_count) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;

    const int local_tok = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx - static_cast<std::size_t>(local_tok) * hidden);
    const int img_tok = img_tok_start + local_tok;
    const int row_stride = grid_w + 1;
    const int ry = img_tok / row_stride;
    const int rx = img_tok - ry * row_stride;
    if (ry < 0 || ry >= grid_h) return;

    uint16_t val = 0;
    if (rx < grid_w) {
        const std::size_t p_idx =
            (static_cast<std::size_t>(ry) * grid_w + static_cast<std::size_t>(rx)) * hidden + d;
        val = __ldg(patches + p_idx);
    } else if (ry + 1 < grid_h) {
        val = __ldg(break_emb + d);
    } else {
        val = __ldg(end_emb + d);
    }
    const std::size_t dst_idx =
        static_cast<std::size_t>(dst_offset_rows + local_tok) * hidden + d;
    hidden_buf[dst_idx] = val;
}

// mma.sync m16n8k16 + ldmatrix + cp_async flash attention; stride 136 banks, head_dim 128.
constexpr int kFaNw = 4;
constexpr int kFaNt = kFaNw * 32;   // 128 threads
constexpr int kFaBr = kFaNw * 16;   // 64 query rows per block
constexpr int kFaBc = 32;           // 32 key rows per tile (smem < 48 KiB at head_dim 128)
constexpr int kFaHeads = 16;
constexpr int kFaHeadDim = 128;
constexpr int kFaHeadPad = 128;
constexpr int kFaStride = kFaHeadPad + 8;  // 136: conflict-free ldmatrix row stride
constexpr int kFaHidden = kFaHeads * kFaHeadDim;
constexpr int kFaDch = kFaHeadPad / 8;     // 16 chunks of 8 bf16 per row
constexpr float kFaScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;  // 1/sqrt(128)*log2e

__device__ __forceinline__ int fa_smem_off(int row, int ch) {
    return row * kFaStride + (ch << 3);
}

struct FaSmem128 {
    union {
        struct {
            uint16_t k[2][kFaBc * kFaStride];
            uint16_t v[2][kFaBc * kFaStride];
        } kv;
        uint16_t q[kFaBr * kFaStride];
    };
};

template <int k_rows>
__device__ __forceinline__ void fa_issue_tile128(uint16_t* dst, const uint16_t* src_head,
                                                 int seq_valid, int j0, int tid) {
    constexpr int k_total = k_rows * kFaDch;
#pragma unroll
    for (int id = tid; id < k_total; id += kFaNt) {
        const int row = id / kFaDch;
        const int ch = id - row * kFaDch;
        const int j = j0 + row;
        const int bytes = (j < seq_valid) ? 16 : 0;
        const uint16_t* src =
            src_head + static_cast<std::size_t>(min(j, seq_valid - 1)) * kFaHeadPad + ch * 8;
        seppia::kernels::cp_async16(dst + fa_smem_off(row, ch), src, bytes);
    }
}

__global__ void __launch_bounds__(kFaNt, 2)
pixtral_vit_fa128_kernel(const uint16_t* __restrict__ q_all,
                         const uint16_t* __restrict__ k_all,
                         const uint16_t* __restrict__ v_all, int seq_valid, int seq_padded,
                         uint16_t* __restrict__ out) {
    __shared__ FaSmem128 s;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * kFaBr;

    const std::size_t head_off =
        static_cast<std::size_t>(head) * static_cast<std::size_t>(seq_padded) * kFaHeadPad;
    const uint16_t* q_head = q_all + head_off;
    const uint16_t* k_head = k_all + head_off;
    const uint16_t* v_head = v_all + head_off;

    // smem union: q staged over kv tiles; qf register loads precede the first K/V cp_async.
    fa_issue_tile128<kFaBr>(s.q, q_head, seq_valid, q0, tid);
    seppia::kernels::cp_async_commit();
    seppia::kernels::cp_async_wait<0>();
    __syncthreads();

    uint32_t qf[kFaDch / 2][4];
    const int q_r = warp * 16 + (lane & 15);
#pragma unroll
    for (int kk = 0; kk < kFaDch / 2; ++kk) {
        seppia::kernels::ldmatrix_x4(qf[kk], &s.q[fa_smem_off(q_r, kk * 2 + (lane >> 4))]);
    }
    __syncthreads();

    float o[kFaHeadDim / 8][4];
#pragma unroll
    for (int di = 0; di < kFaHeadDim / 8; ++di) {
        o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;
    }
    float row_m[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    const int ntiles = (seq_valid + kFaBc - 1) / kFaBc;
    fa_issue_tile128<kFaBc>(s.kv.k[0], k_head, seq_valid, 0, tid);
    fa_issue_tile128<kFaBc>(s.kv.v[0], v_head, seq_valid, 0, tid);
    seppia::kernels::cp_async_commit();

    const int t4 = lane & 3;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int stage = tile & 1;
        const int next = stage ^ 1;
        if (tile + 1 < ntiles) {
            const int j_next = (tile + 1) * kFaBc;
            fa_issue_tile128<kFaBc>(s.kv.k[next], k_head, seq_valid, j_next, tid);
            fa_issue_tile128<kFaBc>(s.kv.v[next], v_head, seq_valid, j_next, tid);
            seppia::kernels::cp_async_commit();
            seppia::kernels::cp_async_wait<1>();
        } else {
            seppia::kernels::cp_async_wait<0>();
        }
        __syncthreads();

        float sc[kFaBc / 8][4];
#pragma unroll
        for (int nt = 0; nt < kFaBc / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        }

#pragma unroll
        for (int kk = 0; kk < kFaDch / 2; ++kk) {
#pragma unroll
            for (int np = 0; np < kFaBc / 16; ++np) {
                uint32_t kb[4];
                seppia::kernels::ldmatrix_x4(
                    kb, &s.kv.k[stage][fa_smem_off(np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                   kk * 2 + ((lane >> 3) & 1))]);
                seppia::kernels::mma_m16n8k16_bf16(sc[2 * np], qf[kk], kb[0], kb[1]);
                seppia::kernels::mma_m16n8k16_bf16(sc[2 * np + 1], qf[kk], kb[2], kb[3]);
            }
        }

        const int j0 = tile * kFaBc;
        const bool partial = (j0 + kFaBc > seq_valid);
        float m_tile[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < kFaBc / 8; ++nt) {
            sc[nt][0] *= kFaScaleLog2;
            sc[nt][1] *= kFaScaleLog2;
            sc[nt][2] *= kFaScaleLog2;
            sc[nt][3] *= kFaScaleLog2;
            if (partial) {
                const int col0 = j0 + nt * 8 + t4 * 2;
                if (col0 >= seq_valid) {
                    sc[nt][0] = -INFINITY;
                    sc[nt][2] = -INFINITY;
                }
                if (col0 + 1 >= seq_valid) {
                    sc[nt][1] = -INFINITY;
                    sc[nt][3] = -INFINITY;
                }
            }
            m_tile[0] = fmaxf(m_tile[0], fmaxf(sc[nt][0], sc[nt][1]));
            m_tile[1] = fmaxf(m_tile[1], fmaxf(sc[nt][2], sc[nt][3]));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFFu, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFFu, m_tile[r], 2));
        }

        const float m_new0 = tile == 0 ? m_tile[0] : fmaxf(row_m[0], m_tile[0]);
        const float m_new1 = tile == 0 ? m_tile[1] : fmaxf(row_m[1], m_tile[1]);
        if (tile > 0) {
            const float a0 = exp2f(row_m[0] - m_new0);
            const float a1 = exp2f(row_m[1] - m_new1);
            row_l[0] *= a0;
            row_l[1] *= a1;
#pragma unroll
            for (int di = 0; di < kFaHeadDim / 8; ++di) {
                o[di][0] *= a0;
                o[di][1] *= a0;
                o[di][2] *= a1;
                o[di][3] *= a1;
            }
        }
        row_m[0] = m_new0;
        row_m[1] = m_new1;

        uint32_t pa[kFaBc / 16][4];
        float l_tile[2] = {0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < kFaBc / 16; ++kk) {
            const float p00 = exp2f(sc[2 * kk][0] - m_new0);
            const float p01 = exp2f(sc[2 * kk][1] - m_new0);
            const float p02 = exp2f(sc[2 * kk][2] - m_new1);
            const float p03 = exp2f(sc[2 * kk][3] - m_new1);
            const float p10 = exp2f(sc[2 * kk + 1][0] - m_new0);
            const float p11 = exp2f(sc[2 * kk + 1][1] - m_new0);
            const float p12 = exp2f(sc[2 * kk + 1][2] - m_new1);
            const float p13 = exp2f(sc[2 * kk + 1][3] - m_new1);
            l_tile[0] += (p00 + p01) + (p10 + p11);
            l_tile[1] += (p02 + p03) + (p12 + p13);
            pa[kk][0] = seppia::kernels::pack_bf16x2(p00, p01);
            pa[kk][1] = seppia::kernels::pack_bf16x2(p02, p03);
            pa[kk][2] = seppia::kernels::pack_bf16x2(p10, p11);
            pa[kk][3] = seppia::kernels::pack_bf16x2(p12, p13);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            l_tile[r] += __shfl_xor_sync(0xFFFFFFFFu, l_tile[r], 1);
            l_tile[r] += __shfl_xor_sync(0xFFFFFFFFu, l_tile[r], 2);
            row_l[r] += l_tile[r];
        }

#pragma unroll
        for (int kk = 0; kk < kFaBc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < kFaDch / 2; ++dp) {
                uint32_t vb[4];
                seppia::kernels::ldmatrix_x4_trans(
                    vb, &s.kv.v[stage][fa_smem_off(kk * 16 + (lane & 15), dp * 2 + (lane >> 4))]);
                seppia::kernels::mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                seppia::kernels::mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / row_l[0];
    const float inv1 = 1.0f / row_l[1];
    const int gr0 = q0 + warp * 16 + (lane >> 2);
    const int gr1 = gr0 + 8;
    const int h_col = head * kFaHeadDim + t4 * 2;
#pragma unroll
    for (int di = 0; di < kFaHeadDim / 8; ++di) {
        const int col = h_col + di * 8;
        if (gr0 < seq_padded) {
            *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(gr0) * kFaHidden + col) =
                gr0 < seq_valid ? seppia::kernels::pack_bf16x2(o[di][0] * inv0, o[di][1] * inv0) : 0u;
        }
        if (gr1 < seq_padded) {
            *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(gr1) * kFaHidden + col) =
                gr1 < seq_valid ? seppia::kernels::pack_bf16x2(o[di][2] * inv1, o[di][3] * inv1) : 0u;
        }
    }
}

// head-major layout for ldmatrix; seq padded to a multiple of kFaBr.
__global__ void __launch_bounds__(256)
pixtral_pack_head_major_kernel(const uint16_t* __restrict__ q,
                               const uint16_t* __restrict__ k,
                               const uint16_t* __restrict__ v, uint16_t* __restrict__ qp,
                               uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, int tokens,
                               int seq_padded) {
    constexpr int k_vec_per_row = kFaHeadDim / 8;
    const std::size_t total = static_cast<std::size_t>(kFaHeads) *
                              static_cast<std::size_t>(seq_padded) * k_vec_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int chunk = static_cast<int>(idx % k_vec_per_row);
        const std::size_t t = idx / k_vec_per_row;
        const int row = static_cast<int>(t % static_cast<std::size_t>(seq_padded));
        const int head = static_cast<int>(t / static_cast<std::size_t>(seq_padded));
        const std::size_t dst_vec =
            ((static_cast<std::size_t>(head) * static_cast<std::size_t>(seq_padded) + row) *
                 kFaHeadDim +
             chunk * 8) /
            8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row < tokens) {
            const std::size_t src_vec =
                (static_cast<std::size_t>(row) * kFaHidden + head * kFaHeadDim + chunk * 8) / 8;
            val = reinterpret_cast<const uint4*>(q)[src_vec];
            reinterpret_cast<uint4*>(qp)[dst_vec] = val;
            val = reinterpret_cast<const uint4*>(k)[src_vec];
            reinterpret_cast<uint4*>(kp)[dst_vec] = val;
            val = reinterpret_cast<const uint4*>(v)[src_vec];
            reinterpret_cast<uint4*>(vp)[dst_vec] = val;
        } else {
            reinterpret_cast<uint4*>(qp)[dst_vec] = val;
            reinterpret_cast<uint4*>(kp)[dst_vec] = val;
            reinterpret_cast<uint4*>(vp)[dst_vec] = val;
        }
    }
}

}  // namespace

void pixtral_patch_conv(const float* rgb_f32, const void* conv_w_bf16, void* out_bf16, int height,
                        int width, int patch_size, int hidden, bool apply_clip_norm,
                        Stream stream) {
    if (height <= 0 || width <= 0 || hidden <= 0) return;
    SEPPIA_CHECK(patch_size > 0 && (height % patch_size) == 0 && (width % patch_size) == 0,
                 "pixtral_patch_conv: height/width must be multiples of patch_size");
    SEPPIA_CHECK(rgb_f32 && conv_w_bf16 && out_bf16, "pixtral_patch_conv: null pointer");
    const int gh = height / patch_size;
    const int gw = width / patch_size;
    const dim3 grid(static_cast<unsigned>(gh * gw), static_cast<unsigned>((hidden + 255) / 256));
    pixtral_patch_conv_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        rgb_f32, static_cast<const __nv_bfloat16*>(conv_w_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), height, width, patch_size, gw, hidden,
        apply_clip_norm);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_rope_2d_interleaved(void* q_bf16, void* k_bf16, int grid_h, int grid_w, int heads,
                                 int head_dim, float rope_theta, Stream stream) {
    if (grid_h <= 0 || grid_w <= 0 || heads <= 0) return;
    SEPPIA_CHECK(q_bf16 != nullptr && head_dim > 0 && (head_dim % 4) == 0 && rope_theta > 1.0f,
                 "pixtral_rope_2d_interleaved: invalid arguments");
    const float log_theta =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const std::size_t total_pairs = static_cast<std::size_t>(grid_h) *
                                    static_cast<std::size_t>(grid_w) *
                                    static_cast<std::size_t>(heads) *
                                    static_cast<std::size_t>(head_dim / 2);
    const unsigned grid = static_cast<unsigned>((total_pairs + 255u) / 256u);
    pixtral_rope_2d_interleaved_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(q_bf16), static_cast<__nv_bfloat16*>(k_bf16), grid_h, grid_w,
        heads, head_dim, log_theta);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_vit_attn_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                           void* out_bf16, int tokens, int heads, int head_dim, Stream stream) {
    if (tokens <= 0 || heads <= 0) return;
    SEPPIA_CHECK(q_bf16 && k_bf16 && v_bf16 && out_bf16 && head_dim > 0 && head_dim <= 128,
                 "pixtral_vit_attn_bf16: invalid arguments");
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    pixtral_vit_attn_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16), static_cast<__nv_bfloat16*>(out_bf16), tokens,
        heads, head_dim, scale);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_vit_attn_fa_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                              void* out_bf16, void* q_pad, void* k_pad, void* v_pad, int tokens,
                              int seq_padded, int heads, int head_dim, Stream stream) {
    if (tokens <= 0 || heads <= 0) return;
    if (heads != kFaHeads || head_dim != kFaHeadDim || seq_padded < tokens ||
        (seq_padded % kFaBr) != 0) {
        // fallback: layout requires heads=16 and head_dim=128.
        pixtral_vit_attn_bf16(q_bf16, k_bf16, v_bf16, out_bf16, tokens, heads, head_dim, stream);
        return;
    }
    SEPPIA_CHECK(q_bf16 && k_bf16 && v_bf16 && out_bf16 && q_pad && k_pad && v_pad,
                 "pixtral_vit_attn_fa_bf16: invalid arguments");
    const std::size_t total_vecs = static_cast<std::size_t>(kFaHeads) *
                                   static_cast<std::size_t>(seq_padded) * (kFaHeadDim / 8);
    const unsigned pack_grid =
        static_cast<unsigned>(std::min<std::size_t>((total_vecs + 255u) / 256u, 65535u));
    pixtral_pack_head_major_kernel<<<pack_grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(q_bf16), static_cast<const uint16_t*>(k_bf16),
        static_cast<const uint16_t*>(v_bf16), static_cast<uint16_t*>(q_pad),
        static_cast<uint16_t*>(k_pad), static_cast<uint16_t*>(v_pad), tokens, seq_padded);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(static_cast<unsigned>(seq_padded / kFaBr), static_cast<unsigned>(heads));
    pixtral_vit_fa128_kernel<<<grid, kFaNt, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(q_pad), static_cast<const uint16_t*>(k_pad),
        static_cast<const uint16_t*>(v_pad), tokens, seq_padded,
        static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_patch_merge_channel_major(const void* in_bf16, void* out_bf16, int grid_h, int grid_w,
                                       int hidden, int merge_size, Stream stream) {
    if (grid_h <= 0 || grid_w <= 0 || hidden <= 0) return;
    SEPPIA_CHECK(in_bf16 && out_bf16 && merge_size > 0 && (grid_h % merge_size) == 0 &&
                     (grid_w % merge_size) == 0,
                 "pixtral_patch_merge_channel_major: invalid arguments");
    const int mh = grid_h / merge_size;
    const int mw = grid_w / merge_size;
    const std::size_t total = static_cast<std::size_t>(mh) * static_cast<std::size_t>(mw) *
                              static_cast<std::size_t>(hidden) *
                              static_cast<std::size_t>(merge_size * merge_size);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    pixtral_patch_merge_channel_major_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(in_bf16), static_cast<uint16_t*>(out_bf16), grid_h, grid_w,
        hidden, merge_size);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_scatter_image_tokens(void* hidden_bf16, const void* patch_bf16,
                                  const void* break_emb_bf16, const void* end_emb_bf16,
                                  int dst_offset_rows, int img_tok_start, int img_tok_count,
                                  int grid_h, int grid_w, int hidden, Stream stream) {
    if (img_tok_count <= 0) return;
    SEPPIA_CHECK(hidden_bf16 && patch_bf16 && break_emb_bf16 && end_emb_bf16 &&
                     dst_offset_rows >= 0 && img_tok_start >= 0 && grid_h > 0 && grid_w > 0 &&
                     hidden > 0,
                 "pixtral_scatter_image_tokens: invalid arguments");
    const std::size_t total =
        static_cast<std::size_t>(img_tok_count) * static_cast<std::size_t>(hidden);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    pixtral_scatter_image_tokens_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint16_t*>(hidden_bf16), static_cast<const uint16_t*>(patch_bf16),
        static_cast<const uint16_t*>(break_emb_bf16), static_cast<const uint16_t*>(end_emb_bf16),
        dst_offset_rows, img_tok_start, img_tok_count, grid_h, grid_w, hidden);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::nemochonk::kernels_nc
