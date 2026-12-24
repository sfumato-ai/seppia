#include "kernels/attn/gqa_prefill_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

template <class Tag, int HeadDim, bool RotateQOut = Tag::k_is_seal, bool HasPartial = false>
__global__ void __launch_bounds__(k_pf_nt, Tag::k_is_seal ? 1 : 2)
gqa_prefill_dense_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                            int gate_head_stride, int gate_row_stride,
                            const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                            const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                            const void* __restrict__ v_sink, const void* __restrict__ k_win,
                            const void* __restrict__ v_win, int q_heads, int kv_heads,
                            int dense_tokens, int pos0, const int64_t* pos_dev, int kv_len,
                            const int32_t* __restrict__ block_table, int max_pages, int window,
                            float scale_log2e, uint16_t* __restrict__ out,
                            int kv_strip_start = 0, int kv_strip_len = 0,
                            bool is_first_strip = true, bool is_last_strip = true,
                            float* __restrict__ partial_o = nullptr,
                            float2* __restrict__ partial_ml = nullptr) {
    constexpr int k_dch = HeadDim / 8;
    using S = GqaDenseSmem<Tag::k_is_seal, HeadDim>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_pf_nt);

    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int rows = dense_tokens * gqa;
    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * k_pf_br;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);

    if constexpr (RotateQOut) {
        for (int rr = 0; rr < 16; ++rr) {
            const int r = warp * 16 + rr;
            const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            const std::size_t q_off = (static_cast<std::size_t>(t) * q_heads + h) * HeadDim;
            stage_seal_q_row<HeadDim>(s_q, r, q + q_off, lane);
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int u = 0; u < (k_pf_br * k_dch) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int r = id / k_dch;
            const int c = id % k_dch;
            const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            cp_async16(s_q + swizzle_chunk<k_dch>(r, c),
                       q + (static_cast<std::size_t>(t) * q_heads + h) * HeadDim + c * 8);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const int p0 = (pos_dev != nullptr) ? static_cast<int>(*pos_dev) : pos0;
    const int kvl = (pos_dev != nullptr) ? (p0 + dense_tokens) : kv_len;
    const int row_hi = r0 + k_pf_br - 1 < rows ? (r0 + k_pf_br - 1) : (rows - 1);
    const int qpos_cta_min = p0 + r0 / gqa;
    const int qpos_cta_max = p0 + row_hi / gqa;
    const int kv_cta_end = min(qpos_cta_max + 1, kvl);
    const int kv_cta_start =
        (window > 0 && qpos_cta_min - window + 1 > 0)
            ? ((qpos_cta_min - window + 1) & ~(k_pf_bc - 1))
            : 0;
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(kvl) : 0;

    int qpos[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
        qpos[r] = p0 + row_idx / gqa;
    }

    // Keep Q in SMEM so O[HeadDim/8][4] fits within 255 regs/thread with 0 spills.
    float o[HeadDim / 8][4];
#pragma unroll
    for (int dt = 0; dt < HeadDim / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    const int loop_start = HasPartial ? max(kv_cta_start, kv_strip_start) : kv_cta_start;
    const int loop_end = HasPartial ? min(kv_cta_end, kv_strip_start + kv_strip_len) : kv_cta_end;

    if constexpr (HasPartial) {
        if (!is_first_strip && !is_last_strip && loop_start >= loop_end) return;
        if (!is_first_strip) {
            const int row0 = r0 + warp * 16 + gid;
            const int row1 = row0 + 8;
            const float2 ml0 = row0 < rows ? partial_ml[static_cast<std::size_t>(g) * rows + row0]
                                           : make_float2(-INFINITY, 0.0f);
            const float2 ml1 = row1 < rows ? partial_ml[static_cast<std::size_t>(g) * rows + row1]
                                           : make_float2(-INFINITY, 0.0f);
            m[0] = ml0.x;
            m[1] = ml1.x;
            l[0] = (t4 == 0) ? ml0.y : 0.0f;
            l[1] = (t4 == 0) ? ml1.y : 0.0f;
            if (row0 < rows) {
                const float* const p0_ptr =
                    partial_o + (static_cast<std::size_t>(g) * rows + row0) * HeadDim;
#pragma unroll
                for (int dt = 0; dt < HeadDim / 8; ++dt) {
                    const float2 v = *reinterpret_cast<const float2*>(p0_ptr + dt * 8 + t4 * 2);
                    o[dt][0] = v.x;
                    o[dt][1] = v.y;
                }
            }
            if (row1 < rows) {
                const float* const p1_ptr =
                    partial_o + (static_cast<std::size_t>(g) * rows + row1) * HeadDim;
#pragma unroll
                for (int dt = 0; dt < HeadDim / 8; ++dt) {
                    const float2 v = *reinterpret_cast<const float2*>(p1_ptr + dt * 8 + t4 * 2);
                    o[dt][2] = v.x;
                    o[dt][3] = v.y;
                }
            }
        }
    }

#pragma unroll 1
    for (int j0 = loop_start; j0 < loop_end; j0 += k_pf_bc) {
        const int j0_cache = HasPartial ? (j0 - kv_strip_start) : j0;
        const int kv_end_cache = HasPartial ? (loop_end - kv_strip_start) : kv_cta_end;
        stage_dense_kv_tile<Tag, false, HeadDim>(s_kv, k_cache, aux_cache, k_sink, k_win, kv_heads,
                                                 g, j0_cache, kv_end_cache, boundary, s_lut, tid,
                                                 warp, lane, block_table, max_pages);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        __syncthreads();

        float sc[k_pf_bc / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        }
#pragma unroll 2
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q + swizzle_chunk<k_dch>(warp * 16 + (lane & 15),
                                                       kk * 2 + (lane >> 4)));
            uint32_t kb[2][4];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldmatrix_x4(kb[np], s_kv + swizzle_chunk<k_dch>(
                                               np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                               kk * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma_m16n8k16_bf16(sc[2 * np], qa, kb[np][0], kb[np][1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qa, kb[np][2], kb[np][3]);
            }
        }
        __syncthreads();

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_dense_kv_tile<Tag, true, HeadDim>(s_kv, v_cache, aux_cache, v_sink, v_win,
                                                    kv_heads, g, j0_cache, kv_end_cache, boundary,
                                                    s_lut, tid, warp, lane, block_table, max_pages);
        }

        float rmax[2] = {m[0], m[1]};
        const bool need_mask = (j0 + k_pf_bc - 1 > qpos_cta_min) || (j0 + k_pf_bc > loop_end) ||
                               (window > 0 && j0 <= qpos_cta_max - window);
        if (!need_mask) {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float x = sc[nt][e] * scale_log2e;
                    sc[nt][e] = x;
                    rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = e >> 1;
                    const int k_tok = j0 + nt * 8 + t4 * 2 + (e & 1);
                    const bool ok = (k_tok <= qpos[r]) && (k_tok < loop_end) &&
                                    (window <= 0 || k_tok > qpos[r] - window);
                    const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
                    sc[nt][e] = x;
                    rmax[r] = fmaxf(rmax[r], x);
                }
            }
        }

        float mref[2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
            alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
            m[r] = rmax[r];
            l[r] *= alpha[r];
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < HeadDim / 8; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[k_pf_bc / 16][4];
#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
            const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
            const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
            const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
            const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
            const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
            const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
            const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
            const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[kk][0] = pack_bf16x2(p00, p01);
            pa[kk][1] = pack_bf16x2(p02, p03);
            pa[kk][2] = pack_bf16x2(p10, p11);
            pa[kk][3] = pack_bf16x2(p12, p13);
        }

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_dense_kv_tile<Tag, true, HeadDim>(s_kv, v_cache, aux_cache, v_sink, v_win,
                                                    kv_heads, g, j0_cache, kv_end_cache, boundary,
                                                    s_lut, tid, warp, lane, block_table, max_pages);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < HeadDim / 16; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(
                    vb, s_kv + swizzle_chunk<k_dch>(
                                   kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                   dp * 2 + (lane >> 4)));
                mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    if constexpr (HasPartial) {
        if (!is_last_strip) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
                l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
            }
            const int row0 = r0 + warp * 16 + gid;
            const int row1 = row0 + 8;
            if (row0 < rows) {
                if (t4 == 0) {
                    partial_ml[static_cast<std::size_t>(g) * rows + row0] =
                        make_float2(m[0], l[0]);
                }
                float* const p0_ptr =
                    partial_o + (static_cast<std::size_t>(g) * rows + row0) * HeadDim;
#pragma unroll
                for (int dt = 0; dt < HeadDim / 8; ++dt) {
                    *reinterpret_cast<float2*>(p0_ptr + dt * 8 + t4 * 2) =
                        make_float2(o[dt][0], o[dt][1]);
                }
            }
            if (row1 < rows) {
                if (t4 == 0) {
                    partial_ml[static_cast<std::size_t>(g) * rows + row1] =
                        make_float2(m[1], l[1]);
                }
                float* const p1_ptr =
                    partial_o + (static_cast<std::size_t>(g) * rows + row1) * HeadDim;
#pragma unroll
                for (int dt = 0; dt < HeadDim / 8; ++dt) {
                    *reinterpret_cast<float2*>(p1_ptr + dt * 8 + t4 * 2) =
                        make_float2(o[dt][2], o[dt][3]);
                }
            }
            return;
        }
    }

    float inv_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        inv_l[r] = l[r] > 0.0f ? __fdividef(1.0f, l[r]) : 0.0f;
    }

    auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * HeadDim;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int dt = 0; dt < HeadDim / 8; ++dt) {
            s_out_w[gid * HeadDim + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
            s_out_w[gid * HeadDim + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
        }
        __syncwarp();
        for (int rr = 0; rr < 8; ++rr) {
            const int row_idx = r0 + warp * 16 + r * 8 + rr;
            if (row_idx >= rows) break;
            const float inv_l_row = __shfl_sync(0xFFFFFFFFu, inv_l[r], rr * 4);
            const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * HeadDim + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (HeadDim == 256) {
                const float4 f1 =
                    *reinterpret_cast<const float4*>(s_out_w + rr * HeadDim + 128 + 4 * lane);
                o1[0] = f1.x;
                o1[1] = f1.y;
                o1[2] = f1.z;
                o1[3] = f1.w;
            }
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(t) * gate_row_stride +
                       static_cast<std::size_t>(h) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr = out + (static_cast<std::size_t>(t) * q_heads + h) * HeadDim;
            gqa_store_out<RotateQOut, HeadDim>(o0, o1, inv_l_row, gate_ptr, out_ptr, lane);
        }
        __syncwarp();
    }
}

template <class Tag, int HeadDim, bool RotateQOut = Tag::k_is_seal>
void run_gqa_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                     float scale_log2e, cudaStream_t stream) {
    const int gqa = args.shape.gqa();
    const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
    const int dense_tokens =
        args.pos_dev != nullptr
            ? (has_sparse ? 0 : args.tokens)
            : (has_sparse ? std::clamp(args.budget_tokens - args.pos0, 0, args.tokens) : args.tokens);
    const int sparse_tokens = args.tokens - dense_tokens;

    if (dense_tokens > 0) {
        SEPPIA_CHECK(args.res_table == nullptr,
                     "gqa_prefill: dense path does not support res_table");
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaDenseSmem<Tag::k_is_seal, HeadDim>::k_bytes);
        set_dynamic_smem_once(gqa_prefill_dense_tc_kernel<Tag, HeadDim, RotateQOut>, k_smem, true);
        const int rows = dense_tokens * gqa;
        const dim3 grid(static_cast<unsigned>((rows + k_pf_br - 1) / k_pf_br),
                        static_cast<unsigned>(args.shape.kv_heads));
        gqa_prefill_dense_tc_kernel<Tag, HeadDim, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, args.pos_dev, kv_len, args.block_table, args.max_pages, args.window,
            scale_log2e, static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    }

    if (sparse_tokens > 0) {
        SEPPIA_CHECK(HeadDim == 256, "gqa_prefill: sparse QSA requires head_dim == 256");
        launch_gqa_prefill_sparse(args, RotateQOut, dense_tokens, sparse_tokens, kv_len, gate_hs,
                                  gate_rs, scale_log2e, stream);
    }
}

}  // namespace

namespace detail {

void launch_gqa_prefill_bf16_rot(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                 float scale_log2e, cudaStream_t stream) {
    dispatch_gqa_head_dim(args.shape.head_dim, [&](auto hd) {
        run_gqa_prefill<GqaFmtTag<GqaKvKind::bf16>, decltype(hd)::value, true>(
            args, kv_len, gate_hs, gate_rs, scale_log2e, stream);
    });
}

void launch_gqa_prefill_bf16_rot_strip(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                       float scale_log2e, int kv_strip_start, int kv_strip_len,
                                       bool is_first_strip, bool is_last_strip, float* partial_o,
                                       float2* partial_ml, cudaStream_t stream) {
    const int gqa = args.shape.gqa();
    const int rows = args.tokens * gqa;
    const dim3 grid(static_cast<unsigned>((rows + k_pf_br - 1) / k_pf_br),
                    static_cast<unsigned>(args.shape.kv_heads));
    dispatch_gqa_head_dim(args.shape.head_dim, [&](auto hd) {
        constexpr int k_hd = decltype(hd)::value;
        constexpr std::size_t k_smem = static_cast<std::size_t>(GqaDenseSmem<false, k_hd>::k_bytes);
        set_dynamic_smem_once(
            gqa_prefill_dense_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, k_hd, true, true>, k_smem,
            true);
        gqa_prefill_dense_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, k_hd, true, true>
            <<<grid, k_pf_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, nullptr, nullptr, nullptr, nullptr,
                nullptr, args.shape.q_heads, args.shape.kv_heads, args.tokens, args.pos0, nullptr,
                kv_len, nullptr, 0, args.window, scale_log2e, static_cast<uint16_t*>(args.out),
                kv_strip_start, kv_strip_len, is_first_strip, is_last_strip, partial_o, partial_ml);
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace detail

std::size_t gqa_prefill_scratch_bytes(kv::Format format, int kv_len,
                                      const GqaShape& shape) noexcept {
    if (!kv::is_sealed(format) || kv_len <= 0 ||
        shape.kv_heads <= 0 || !gqa_valid_head_dim(shape.head_dim)) {
        return 0;
    }
    const int cap_kv = std::min(kv_len, k_gqa_prefill_unpack_max_kv);
    const std::size_t dense_bytes =
        std::size_t{2} * static_cast<std::size_t>(cap_kv) *
        static_cast<std::size_t>(shape.kv_heads) * static_cast<std::size_t>(shape.head_dim) *
        sizeof(uint16_t);
    if (kv_len <= k_gqa_prefill_unpack_max_kv) return dense_bytes;
    const std::size_t b2s_bytes =
        ((static_cast<std::size_t>(kv_len) * sizeof(int32_t)) + 255u) & ~std::size_t{255};
    const std::size_t min_sparse_bytes =
        (shape.head_dim == k_gqa_head_dim) ? (b2s_bytes + (std::size_t{20} << 20)) : std::size_t{0};
    return std::max(dense_bytes, min_sparse_bytes);
}

void gqa_prefill(const GqaPrefill& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_prefill: invalid shape");
    SEPPIA_CHECK(args.pos0 >= 0, "gqa_prefill: negative pos0");
    SEPPIA_CHECK(args.window >= 0, "gqa_prefill: negative window");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_prefill: null q/out");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_prefill: null seal sink/win");
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_prefill: null kv cache");
        if (args.format == kv::Format::fp8 || args.format == kv::Format::int8) {
            SEPPIA_CHECK(args.aux_cache != nullptr, "gqa_prefill: null aux cache");
        }
    }

    if (args.selected_blocks != nullptr && args.top_blocks > 0) {
        SEPPIA_CHECK(args.compress_ratio > 0 &&
                         args.budget_tokens >= args.top_blocks * args.compress_ratio,
                     "gqa_prefill: invalid sparse QSA parameters");
    }
    const int kv_len = args.kv_len > 0 ? args.kv_len : (args.pos0 + args.tokens);
    SEPPIA_CHECK(kv_len >= args.pos0 + args.tokens, "gqa_prefill: kv_len < pos0 + tokens");
    if (kv::is_sealed(args.format) && kv_len > k_seal_sink + k_seal_ring) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                         args.aux_cache != nullptr,
                     "gqa_prefill: null seal cache");
    }

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs =
        args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    auto s = static_cast<cudaStream_t>(stream);
    SEPPIA_CHECK(args.block_table == nullptr || args.max_pages > 0,
                 "gqa_prefill: max_pages must be > 0 when block_table is set");
    if (kv::is_sealed(args.format) && args.pos_dev == nullptr &&
        try_gqa_prefill_seal_unpack(args, kv_len, gate_hs, gate_rs, scale_log2e, s)) {
        return;
    }
    dispatch_gqa_head_dim(args.shape.head_dim, [&](auto hd) {
        dispatch_gqa_format(args.format, [&](auto tag) {
            run_gqa_prefill<decltype(tag), decltype(hd)::value>(args, kv_len, gate_hs, gate_rs,
                                                                scale_log2e, s);
        });
    });
}

}  // namespace seppia::kernels::attn
