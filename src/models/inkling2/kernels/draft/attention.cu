#include "models/inkling2/kernels/draft/draft.h"

#include "core/check.h"
#include "models/inkling2/kernels/draft/device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2::kernels {
namespace {

constexpr int k_q_per_kv = k_q_heads / k_kv_heads;
constexpr int k_queries_per_kv = k_q_per_kv * k_block_tokens;
constexpr int k_attn_threads = 128;
constexpr float k_scale_log2e = 0.08838834764831845f * 1.4426950408889634f;

static_assert(k_q_per_kv == 3 && k_block_tokens == 8 && k_head_dim == 128 &&
              k_attn_max_chunks <= 64);

struct Fp8TileRegs {
    uint4 k;
    uint4 v;
};

template <bool k_local, bool k_fp8>
__global__ void __launch_bounds__(k_attn_threads)
    attn_partial_kernel(const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
                        int num_keys, int chunk_keys, const int32_t* ctx_pos, const Params* p,
                        float* ws_o, float* ws_ml) {
    __shared__ __align__(16) uint16_t qs[k_q_per_kv][k_block_tokens][k_head_dim];
    __shared__ __align__(16) uint16_t kt[2][k_attn_tile * k_head_dim];
    __shared__ __align__(16) uint16_t vt[2][k_attn_tile * k_head_dim];
    __shared__ uint32_t vmask[2];

    pdl_trigger();
    pdl_wait();

    const int chunk = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int k0 = chunk * chunk_keys;
    const int k1 = min(k0 + chunk_keys, num_keys);
    const int pos = p->pos;
    const int kend = k_local ? k1 : min(k1, pos + k_block_tokens);

    if (k0 >= kend) {
        if (tid < k_queries_per_kv) {
            const std::size_t base = std::size_t(chunk) * k_kv_heads + g;
            *reinterpret_cast<float2*>(ws_ml + (base * k_queries_per_kv + tid) * 2) =
                make_float2(-INFINITY, 0.0f);
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gl = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int lr = lane & 7;

    {
        uint4 qv[k_q_per_kv];
#pragma unroll
        for (int j = 0; j < k_q_per_kv; ++j) {
            const int idx = tid + k_attn_threads * j;
            const int hh = idx >> 7;
            const int r = (idx >> 4) & 7;
            const int piece = idx & 15;
            qv[j] = *reinterpret_cast<const uint4*>(
                q + (std::size_t(r) * k_q_heads + g * k_q_per_kv + hh) * k_head_dim + 8 * piece);
        }
#pragma unroll
        for (int j = 0; j < k_q_per_kv; ++j) {
            const int idx = tid + k_attn_threads * j;
            *reinterpret_cast<uint4*>(&qs[idx >> 7][(idx >> 4) & 7][8 * (idx & 15)]) = qv[j];
        }
    }
    __syncthreads();

    const bool is_head_warp = warp < k_q_per_kv;
    const int hw = is_head_warp ? warp : 0;
    uint32_t qb[k_head_dim / 16][2];
#pragma unroll
    for (int s = 0; s < k_head_dim / 16; ++s) {
        ldmatrix_x2(qb[s], &qs[hw][lr][16 * s + 8 * (lm & 1)]);
    }

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    float oacc[k_head_dim / 16][4];
#pragma unroll
    for (int d = 0; d < k_head_dim / 16; ++d) {
        oacc[d][0] = 0.0f;
        oacc[d][1] = 0.0f;
        oacc[d][2] = 0.0f;
        oacc[d][3] = 0.0f;
    }

    auto compute_tile = [&](int buf, uint32_t mask) {
        if (mask == 0u || !is_head_warp) return;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < k_head_dim / 16; ++s) {
            uint32_t a[4];
            ldmatrix_x4(a, &kt[buf][swizzle_chunk<16>(8 * (lm & 1) + lr, 2 * s + (lm >> 1))]);
            mma_m16n8k16_bf16(sc, a, qb[s]);
        }

        const bool valid[2] = {((mask >> gl) & 1u) != 0, ((mask >> (gl + 8)) & 1u) != 0};
        float alpha[2];
        uint16_t pb16[2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float xs[2];
            float mt = -INFINITY;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                xs[kk] = valid[kk] ? sc[2 * kk + e] * k_scale_log2e : -INFINITY;
                mt = fmaxf(mt, xs[kk]);
            }
#pragma unroll
            for (int sh = 4; sh < 32; sh <<= 1) mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, sh));
            const float m_new = fmaxf(m_run[e], mt);
            alpha[e] = m_new == m_run[e]
                           ? 1.0f
                           : (m_run[e] == -INFINITY ? 0.0f : ex2_approx_ftz(m_run[e] - m_new));
            float ps = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                pb16[e][kk] = f32_to_bf16_bits(valid[kk] ? ex2_approx_ftz(xs[kk] - m_new) : 0.0f);
                ps += bf16_bits_to_f32(pb16[e][kk]);
            }
#pragma unroll
            for (int sh = 4; sh < 32; sh <<= 1) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, sh);
            l_run[e] = l_run[e] * alpha[e] + ps;
            m_run[e] = m_new;
        }

        const uint32_t p0 =
            static_cast<uint32_t>(pb16[0][0]) | (static_cast<uint32_t>(pb16[1][0]) << 16);
        const uint32_t p1 =
            static_cast<uint32_t>(pb16[0][1]) | (static_cast<uint32_t>(pb16[1][1]) << 16);
        const uint32_t pf[2] = {movmatrix_x1(p0), movmatrix_x1(p1)};

        const bool rescale = __any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f);
#pragma unroll
        for (int d = 0; d < k_head_dim / 16; ++d) {
            if (rescale) {
                oacc[d][0] *= alpha[0];
                oacc[d][1] *= alpha[1];
                oacc[d][2] *= alpha[0];
                oacc[d][3] *= alpha[1];
            }
            uint32_t a[4];
            ldmatrix_x4_trans(
                a, &vt[buf][swizzle_chunk<16>(8 * (lm >> 1) + lr, 2 * d + (lm & 1))]);
            mma_m16n8k16_bf16(oacc[d], a, pf);
        }
    };

    auto eval_mask = [&](int t0, int buf) {
        if (warp == 0) {
            const int j = t0 + lane;
            bool valid_key = lane < k_attn_tile && j < kend;
            if constexpr (k_local) {
                if (valid_key && j < k_window) {
                    const int cp = ctx_pos[j];
                    valid_key = cp >= 0 && cp < pos && cp >= pos - k_window;
                }
            }
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid_key);
            if (lane == 0) vmask[buf] = mask;
        }
    };

    if constexpr (!k_fp8) {
        auto issue_bf16 = [&](int stage, int t0) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = tid + k_attn_threads * j;
                const int key_local = idx >> 4;
                const int piece = idx & 15;
                const int key = t0 + key_local;
                const bool live = key < kend;
                const std::size_t at =
                    (std::size_t(live ? key : 0) * k_kv_heads + g) * (2 * k_head_dim) + 16 * piece;
                cp_async16(&kt[stage][swizzle_chunk<16>(key_local, piece)], k_cache + at,
                           live ? 16 : 0);
                cp_async16(&vt[stage][swizzle_chunk<16>(key_local, piece)], v_cache + at,
                           live ? 16 : 0);
            }
            cp_async_commit();
        };

        issue_bf16(0, k0);
        int step = 0;
        for (int t0 = k0; t0 < kend; t0 += k_attn_tile, ++step) {
            const int cur = step & 1;
            const bool has_next = t0 + k_attn_tile < kend;
            if (has_next) {
                issue_bf16(cur ^ 1, t0 + k_attn_tile);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            eval_mask(t0, cur);
            __syncthreads();
            compute_tile(cur, vmask[cur]);
            if (has_next) __syncthreads();
        }
    } else {
        auto load_fp8 = [&](Fp8TileRegs& dst, int t0) {
            const int key = t0 + (tid >> 3);
            const int piece = tid & 7;
            const bool live = key < kend;
            const std::size_t at =
                (std::size_t(live ? key : 0) * k_kv_heads + g) * k_head_dim + 16 * piece;
            dst.k = live ? seppia::kernels::l2::ld_kv<seppia::kernels::l2::Evict::none>(k_cache + at, 0) : make_uint4(0, 0, 0, 0);
            dst.v = live ? seppia::kernels::l2::ld_kv<seppia::kernels::l2::Evict::none>(v_cache + at, 0) : make_uint4(0, 0, 0, 0);
        };

        auto store_fp8 = [&](const Fp8TileRegs& src, int buf) {
            const int key_local = tid >> 3;
            const int piece = tid & 7;
            auto unpack_store = [&](const uint4& raw, uint16_t* dst) {
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                uint32_t b[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    b[2 * i] = fp8x::e4m3x2_to_bf16x2(w[i]);
                    b[2 * i + 1] = fp8x::e4m3x2_to_bf16x2(w[i] >> 16);
                }
                *reinterpret_cast<uint4*>(dst + swizzle_chunk<16>(key_local, 2 * piece)) =
                    make_uint4(b[0], b[1], b[2], b[3]);
                *reinterpret_cast<uint4*>(dst + swizzle_chunk<16>(key_local, 2 * piece + 1)) =
                    make_uint4(b[4], b[5], b[6], b[7]);
            };
            unpack_store(src.k, kt[buf]);
            unpack_store(src.v, vt[buf]);
        };

        Fp8TileRegs ra;
        Fp8TileRegs rb;
        load_fp8(ra, k0);
        if (k0 + k_attn_tile < kend) load_fp8(rb, k0 + k_attn_tile);
        for (int t0 = k0; t0 < kend; t0 += 2 * k_attn_tile) {
            eval_mask(t0, 0);
            store_fp8(ra, 0);
            __syncthreads();
            if (t0 + 2 * k_attn_tile < kend) load_fp8(ra, t0 + 2 * k_attn_tile);
            compute_tile(0, vmask[0]);
            if (t0 + k_attn_tile < kend) {
                eval_mask(t0 + k_attn_tile, 1);
                store_fp8(rb, 1);
                __syncthreads();
                if (t0 + 3 * k_attn_tile < kend) load_fp8(rb, t0 + 3 * k_attn_tile);
                compute_tile(1, vmask[1]);
            }
        }
    }

    if (!is_head_warp) return;

    const std::size_t base = std::size_t(chunk) * k_kv_heads + g;
    const int qi = k_block_tokens * warp + 2 * t;
    if (m_run[0] != -INFINITY || m_run[1] != -INFINITY) {
#pragma unroll
        for (int d = 0; d < k_head_dim / 16; ++d) {
            float* at = ws_o + (base * k_queries_per_kv + qi) * k_head_dim + 16 * d + gl;
            at[0] = oacc[d][0];
            at[k_head_dim] = oacc[d][1];
            at[8] = oacc[d][2];
            at[k_head_dim + 8] = oacc[d][3];
        }
    }
    if (gl == 0) {
        float* at = ws_ml + (base * k_queries_per_kv + qi) * 2;
        *reinterpret_cast<float4*>(at) = make_float4(m_run[0], l_run[0], m_run[1], l_run[1]);
    }
}

__global__ void __launch_bounds__(k_head_dim)
    attn_combine_kernel(const float* ws_o, const float* ws_ml, int chunks, uint16_t* out) {
    __shared__ float sh_m[2];
    __shared__ float sh_l[2];
    __shared__ float f[k_attn_max_chunks];
    pdl_trigger();
    pdl_wait();
    const int g = blockIdx.x / k_queries_per_kv;
    const int qi = blockIdx.x % k_queries_per_kv;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    float mc = -INFINITY;
    float lc = 0.0f;
    if (d < chunks) {
        const float2 ml = *reinterpret_cast<const float2*>(
            ws_ml + ((std::size_t(d) * k_kv_heads + g) * k_queries_per_kv + qi) * 2);
        mc = ml.x;
        lc = ml.y;
    }
    if (warp < 2) {
        const float wm = warp_reduce_max(mc);
        if (lane == 0) sh_m[warp] = wm;
    }
    __syncthreads();
    const float m = fmaxf(sh_m[0], sh_m[1]);
    if (warp < 2) {
        const float fc = (d < chunks && mc != -INFINITY && lc != 0.0f) ? ex2_approx_ftz(mc - m) : 0.0f;
        if (d < k_attn_max_chunks) f[d] = fc;
        const float wl = warp_reduce_sum(lc * fc);
        if (lane == 0) sh_l[warp] = wl;
    }
    __syncthreads();
    const float l = sh_l[0] + sh_l[1];

    float o = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float w = f[c];
        if (w != 0.0f) {
            o = fmaf(ws_o[((std::size_t(c) * k_kv_heads + g) * k_queries_per_kv + qi) * k_head_dim + d],
                     w, o);
        }
    }
    const int hh = qi / k_block_tokens;
    const int r = qi % k_block_tokens;
    const int h = g * k_q_per_kv + hh;
    out[std::size_t(r) * k_q_dim + h * k_head_dim + d] = f32_to_bf16_bits(l > 0.0f ? o / l : 0.0f);
}

}  // namespace

void block_attention(const uint16_t* q_bf16, const void* k_cache, const void* v_cache, int num_keys,
                     const int32_t* ctx_pos, bool is_fp8, const Params* p, float* attn_scratch,
                     uint16_t* out_bf16, Stream stream, bool enable_pdl) {
    SEPPIA_CHECK(num_keys > 0, "draft::block_attention: num_keys must be positive");
    SEPPIA_CHECK(ctx_pos == nullptr || (num_keys == k_window + k_block_tokens && !is_fp8),
                 "draft::block_attention: local layers attend to k_window + 8 BF16 keys");
    require_aligned16(q_bf16, "draft::block_attention: q_bf16 must be 16B-aligned");
    require_aligned16(k_cache, "draft::block_attention: k_cache must be 16B-aligned");
    require_aligned16(v_cache, "draft::block_attention: v_cache must be 16B-aligned");
    SEPPIA_CHECK(p != nullptr && attn_scratch != nullptr && out_bf16 != nullptr,
                 "draft::block_attention: null pointer");

    const int chunks = attention_chunks(num_keys);
    const int chunk_keys = k_attn_tile * attention_tiles_per_chunk(num_keys);
    float* ws_o = attn_scratch;
    float* ws_ml =
        attn_scratch + std::size_t(chunks) * k_kv_heads * k_queries_per_kv * k_head_dim;
    const dim3 grid(chunks, k_kv_heads);
    const dim3 block(k_attn_threads);
    const auto* k = static_cast<const uint8_t*>(k_cache);
    const auto* v = static_cast<const uint8_t*>(v_cache);

    if (ctx_pos != nullptr) {
        launch_pdl(attn_partial_kernel<true, false>, grid, block, stream, enable_pdl, q_bf16, k, v,
                   num_keys, chunk_keys, ctx_pos, p, ws_o, ws_ml);
    } else if (is_fp8) {
        launch_pdl(attn_partial_kernel<false, true>, grid, block, stream, enable_pdl, q_bf16, k, v,
                   num_keys, chunk_keys, ctx_pos, p, ws_o, ws_ml);
    } else {
        launch_pdl(attn_partial_kernel<false, false>, grid, block, stream, enable_pdl, q_bf16, k, v,
                   num_keys, chunk_keys, ctx_pos, p, ws_o, ws_ml);
    }
    launch_pdl(attn_combine_kernel, dim3(k_kv_heads * k_queries_per_kv), dim3(k_head_dim), stream,
               enable_pdl, static_cast<const float*>(ws_o), static_cast<const float*>(ws_ml),
               chunks, out_bf16);
}

}  // namespace seppia::models::inkling2::kernels
