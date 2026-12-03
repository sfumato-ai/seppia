#include "kernels/attn/seal_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_pf_nt = 256;
constexpr int k_pf_nw = k_pf_nt / 32;
constexpr int k_pf_rows = k_pf_nw * 16;
constexpr int k_pf_stage = 4;

struct alignas(16) DecSealBlk {
    uint4 k_frag[8][32];
    uint4 v_frag[8][32];
    float ak[16];
    float av[16];
    float muk[k_d];
    float muv[k_d];
};

template <bool FusedRel>
struct PfSealSmem {
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_qh = 0;
    static constexpr int k_qh_end = 2 * k_pf_nw * 16 * k_qhs;
    static constexpr int k_dec = 0;
    static constexpr int k_dec_end = k_pf_stage * static_cast<int>(sizeof(DecSealBlk));
    static constexpr int k_ob = 0;
    static constexpr int k_ob_end = 4 * k_pf_nw * 8 * k_d;
    static constexpr int k_u_end =
        ((std::max({k_qh_end, k_dec_end, k_ob_end}) + 15) & ~15);

    static constexpr int k_lut = k_u_end;
    static constexpr int k_rel = ((k_lut + seal_lut_bytes<0>()) + 15) & ~15;
    static constexpr std::size_t k_bytes =
        static_cast<std::size_t>(k_rel + (FusedRel ? 2 * k_pf_rows * k_rel_dim : 0));
    static_assert(k_bytes <= 49152);
};

__device__ __forceinline__ void mma_u4_seal(float (&c)[4], const uint4& a, uint32_t b0,
                                            uint32_t b1) {
    const uint32_t r[4] = {a.x, a.y, a.z, a.w};
    mma_m16n8k16_f16(c, r, b0, b1);
}

template <int B_K, int B_V, bool FusedRel>
__global__ void __launch_bounds__(256, 1) seal_prefill_kernel(const Prefill p) {
    using L = PfSealSmem<FusedRel>;
    using Tag = SealTag<B_K, B_V>;

    extern __shared__ __align__(16) char smc[];
    const int g = blockIdx.y;
    const int tile = gridDim.x - 1 - blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int rows = k_gqa * p.tokens;
    const int r0 = tile * k_pf_rows;
    const int rw = r0 + 16 * warp;

    const auto* const q_ptr = static_cast<const uint16_t*>(p.q);
    const auto* const rel_ptr = static_cast<const uint16_t*>(p.rel);
    auto* const rel_s = reinterpret_cast<uint16_t*>(smc + L::k_rel);
    auto* const lut = reinterpret_cast<uint16_t*>(smc + L::k_lut);

    fill_seal_lut<0>(lut, tid, k_pf_nt);
    if constexpr (FusedRel) {
        for (int i = tid; i < k_pf_rows * (k_rel_dim / 8); i += k_pf_nt) {
            const int r = i >> 1;
            const int h8 = i & 1;
            const int row_idx = r0 + r;
            if (row_idx < rows) {
                const std::size_t h_idx =
                    static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa);
                cp_async16(rel_s + r * k_rel_dim + h8 * 8, rel_ptr + h_idx * k_rel_dim + h8 * 8);
            }
        }
        cp_async_commit();
    }

    auto* const qh = reinterpret_cast<__half*>(smc + L::k_qh) + warp * 16 * L::k_qhs;
    for (int r = 0; r < 16; ++r) {
        const int row_idx = rw + r;
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row_idx < rows) {
            load_bf16x4(
                q_ptr +
                    (static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa)) *
                        k_d +
                    4 * lane,
                x);
        }
        rotate_seal(x, lane);
        (void)store_f16_row(x, qh + r * L::k_qhs, lane);
    }
    if constexpr (FusedRel) cp_async_wait<0>();
    __syncthreads();

    uint32_t qb[2][8][2];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                qb[nn][ks][h] = *reinterpret_cast<const uint32_t*>(
                    qh + (8 * nn + gid) * L::k_qhs + 16 * ks + 2 * t4 + 8 * h);
            }
    __syncthreads();

    auto qfrag = [&](int nn, int ks, int h) { return qb[nn][ks][h]; };

    SealSoft<2> st;
    st.init();

    const int cta_active = min(k_pf_rows, max(0, rows - r0));
    const int cta_qmax = p.pos0 + max(0, r0 + cta_active - 1) / k_gqa;
    const int cta_kv_lim = min(p.kv_len, cta_qmax + 1);
    const int cta_nb_lim = (cta_kv_lim + k_seal_blk - 1) / k_seal_blk;
    const int m_cut = seal_boundary_dev(p.kv_len);
    const int cta_nb_sink = min(8, cta_nb_lim);
    const int cta_nb_seal_end = min(cta_nb_lim, max(cta_nb_sink, m_cut / k_seal_blk));

    const bool warp_active = (rw < rows);
    const int w_active = warp_active ? min(16, rows - rw) : 0;
    const int qmin = warp_active ? (p.pos0 + rw / k_gqa) : 0;
    const int qmax = warp_active ? (p.pos0 + (rw + w_active - 1) / k_gqa) : 0;
    const int kv_limit = warp_active ? min(p.kv_len, qmax + 1) : 0;
    const int nb_limit = warp_active ? ((kv_limit + k_seal_blk - 1) / k_seal_blk) : 0;
    const int nb_sink = min(8, nb_limit);
    const int nb_seal_end = min(nb_limit, max(nb_sink, m_cut / k_seal_blk));
    const int nb_far_raw =
        (qmin > k_rel_extent + k_seal_blk - 1) ? ((qmin - k_rel_extent) / k_seal_blk) : 0;
    const int nb_seal_far = min(nb_seal_end, max(nb_sink, nb_far_raw));
    const bool real_rows = (rw + 16 <= rows);

    const float* const rp = p.rel_proj;
    auto fix = [&](int kbase, int key, int row, float sc) -> float {
        const int row_idx = rw + row;
        const int t = row_idx / k_gqa;
        const int d = p.pos0 + t - (kbase + key);
        const bool ok = row_idx < rows && d >= 0 && (kbase + key < p.kv_len);
        if (ok && d < k_rel_extent) {
            float rb;
            if constexpr (FusedRel) {
                const uint4* r4 =
                    reinterpret_cast<const uint4*>(rel_s + (warp * 16 + row) * k_rel_dim);
                float acc = 0.0f;
#pragma unroll
                for (int c4 = 0; c4 < 2; ++c4) {
                    const uint4 v = r4[c4];
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float x = (j & 1) ? bf16_hi_to_f32(w[j >> 1])
                                                : bf16_lo_to_f32(w[j >> 1]);
                        acc = fmaf(x, round_bf16(__ldg(rp + (8 * c4 + j) * k_rel_extent + d)), acc);
                    }
                }
                rb = round_bf16(acc);
            } else {
                const std::size_t h_idx =
                    static_cast<std::size_t>(t) * k_hq + g * k_gqa + (row_idx % k_gqa);
                rb = bf16_bits_to_f32(rel_ptr[h_idx * k_rel_extent + d]);
            }
            sc = fmaf(rb, k_log2e, sc);
        }
        return ok ? sc : -INFINITY;
    };

    if (warp_active) {
        const uint16_t* const ks_g =
            static_cast<const uint16_t*>(p.k_sink) + static_cast<std::size_t>(g) * k_seal_sink * k_d;
        const uint16_t* const vs_g =
            static_cast<const uint16_t*>(p.v_sink) + static_cast<std::size_t>(g) * k_seal_sink * k_d;
#pragma unroll 1
        for (int bi = 0; bi < nb_sink; ++bi) {
            const int kbase = bi * k_seal_blk;
            const int valid = min(k_seal_blk, kv_limit - kbase);
            attend_bf16_block<2>(
                ks_g + kbase * k_d, vs_g + kbase * k_d, valid, qfrag,
                [&](int key, int row, float sc) { return fix(kbase, key, row, sc); }, st, lane);
        }
    }

    const auto* const kc = static_cast<const char*>(p.k);
    const auto* const vc = static_cast<const char*>(p.v);
    const auto* const ac = static_cast<const char*>(p.aux);
    auto blk_k = [&](int b) {
        return kc + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_key_block_bytes;
    };
    auto blk_v = [&](int b) {
        return vc + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_val_block_bytes;
    };
    auto blk_a = [&](int b) {
        return ac + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_aux_block_bytes;
    };

    auto* const dec = reinterpret_cast<DecSealBlk*>(smc + L::k_dec);
    const int dec_bb = warp >> 1;
    const int dec_role = warp & 1;

#pragma unroll 1
    for (int b0 = cta_nb_sink; b0 < cta_nb_seal_end; b0 += k_pf_stage) {
        const int nv = min(k_pf_stage, cta_nb_seal_end - b0);
        if (dec_bb < nv) {
            const int bi = b0 + dec_bb;
            DecSealBlk& dst = dec[dec_bb];
            const char* ab = blk_a(bi);
            if (dec_role == 0) {
                uint32_t k0[B_K], k1[B_K];
                uint32_t ks = 0u;
                load_cptc_half_blk<B_K, l2::Evict::none>(blk_k(bi), k0, k1, ks, lane, 0ULL);
#pragma unroll
                for (int ks_i = 0; ks_i < 8; ++ks_i) {
                    uint32_t a[4];
                    decode_cptc_slice<B_K, 0>(k0, k1, ks_i, lut, lane, a);
                    dst.k_frag[ks_i][lane] = make_uint4(a[0], a[1], a[2], a[3]);
                }
                if (t4 == 0) {
                    dst.ak[gid] = bf16_bits_to_f32(static_cast<uint16_t>(ks & 0xFFFFu));
                    dst.ak[gid + 8] = bf16_bits_to_f32(static_cast<uint16_t>(ks >> 16));
                }
                const uint16_t uk = __ldg(reinterpret_cast<const uint16_t*>(ab + 2 * lane));
                const float mk =
                    bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 128)));
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    dst.muk[4 * lane + e] = mk * static_cast<float>(static_cast<int>((uk >> (4 * e)) & 0xFu) - 8);
                }
            } else {
                uint32_t v0[B_V], v1[B_V];
                uint32_t vs = 0u;
                load_cptc_half_blk<B_V, l2::Evict::none>(blk_v(bi), v0, v1, vs, lane, 0ULL);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    uint32_t raw[4];
                    decode_cptc_slice<B_V, 0>(v0, v1, dt, lut, lane, raw);
                    dst.v_frag[dt][lane] =
                        make_uint4(movmatrix_x1(raw[0]), movmatrix_x1(raw[2]),
                                   movmatrix_x1(raw[1]), movmatrix_x1(raw[3]));
                }
                if (t4 == 0) {
                    dst.av[gid] = bf16_bits_to_f32(static_cast<uint16_t>(vs & 0xFFFFu));
                    dst.av[gid + 8] = bf16_bits_to_f32(static_cast<uint16_t>(vs >> 16));
                }
                const uint16_t uv = __ldg(reinterpret_cast<const uint16_t*>(ab + 64 + 2 * lane));
                const float mv =
                    bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 130)));
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    dst.muv[4 * lane + e] = mv * static_cast<float>(static_cast<int>((uv >> (4 * e)) & 0xFu) - 8);
                }
            }
        }
        __syncthreads();

        if (warp_active) {
            for (int bb = 0; bb < nv; ++bb) {
                const int bi = b0 + bb;
                if (bi >= nb_seal_end) break;
                const DecSealBlk& src = dec[bb];

                // Compute q_rot[8*nn+gid] . muk from register qb[2][8][2] (allows dec to overlay qh).
                float dot_own[2] = {0.0f, 0.0f};
#pragma unroll
                for (int ks_i = 0; ks_i < 8; ++ks_i) {
                    const int d_a = 16 * ks_i + 2 * t4;
                    const int d_b = d_a + 8;
                    const float m0 = src.muk[d_a];
                    const float m1 = src.muk[d_a + 1];
                    const float m2 = src.muk[d_b];
                    const float m3 = src.muk[d_b + 1];
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const float2 q01 = unpack_f16x2(qb[nn][ks_i][0]);
                        const float2 q23 = unpack_f16x2(qb[nn][ks_i][1]);
                        dot_own[nn] =
                            fmaf(q01.x, m0, fmaf(q01.y, m1, fmaf(q23.x, m2, fmaf(q23.y, m3, dot_own[nn]))));
                    }
                }
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    dot_own[nn] += __shfl_xor_sync(0xFFFFFFFFu, dot_own[nn], 1);
                    dot_own[nn] += __shfl_xor_sync(0xFFFFFFFFu, dot_own[nn], 2);
                }
                float dot_col[2][2];
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    dot_col[nn][0] = __shfl_sync(0xFFFFFFFFu, dot_own[nn], (2 * t4) * 4);
                    dot_col[nn][1] = __shfl_sync(0xFFFFFFFFu, dot_own[nn], (2 * t4 + 1) * 4);
                }

                float s[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                for (int ks_i = 0; ks_i < 8; ++ks_i) {
                    const uint4 a = src.k_frag[ks_i][lane];
                    mma_u4_seal(s[0], a, qb[0][ks_i][0], qb[0][ks_i][1]);
                    mma_u4_seal(s[1], a, qb[1][ks_i][0], qb[1][ks_i][1]);
                }

                const float ak0 = src.ak[gid];
                const float ak1 = src.ak[gid + 8];
                const bool is_far = (bi < nb_seal_far);
                const int kbase = bi * k_seal_blk;
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int key = gid + (v >> 1) * 8;
                        const int row = 8 * nn + 2 * t4 + (v & 1);
                        const float sc =
                            fmaf((v >> 1) ? ak1 : ak0, s[nn][v], dot_col[nn][v & 1]) * k_q_scale;
                        if (is_far) {
                            s[nn][v] = (real_rows || rw + row < rows) ? sc : -INFINITY;
                        } else {
                            s[nn][v] = fix(kbase, key, row, sc);
                        }
                    }
                }

                bool grow = false;
                float fac[2][2];
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float mx = fmaxf(s[nn][h], s[nn][h + 2]);
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
                        }
                        const float mn = fmaxf(st.m[nn][h], mx);
                        fac[nn][h] = ex2_approx_ftz(st.m[nn][h] - mn);
                        grow |= (mn > st.m[nn][h]);
                        st.m[nn][h] = mn;
                        st.l[nn][h] *= fac[nn][h];
                    }
                }
                if (__any_sync(0xFFFFFFFFu, grow)) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                            for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] *= fac[nn][v & 1];
                }

                const float av0 = src.av[gid];
                const float av1 = src.av[gid + 8];
                uint32_t pb[2][2];
                float pj[2][2];
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    const float p0 = ex2_approx_ftz(s[nn][0] - st.m[nn][0]);
                    const float p1 = ex2_approx_ftz(s[nn][1] - st.m[nn][1]);
                    const float p2 = ex2_approx_ftz(s[nn][2] - st.m[nn][0]);
                    const float p3 = ex2_approx_ftz(s[nn][3] - st.m[nn][1]);
                    st.l[nn][0] += p0 + p2;
                    st.l[nn][1] += p1 + p3;
                    float b_0 = p0 + p2;
                    float b_1 = p1 + p3;
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) {
                        b_0 += __shfl_xor_sync(0xFFFFFFFFu, b_0, o);
                        b_1 += __shfl_xor_sync(0xFFFFFFFFu, b_1, o);
                    }
                    pj[nn][0] = b_0;
                    pj[nn][1] = b_1;
                    pb[nn][0] = movmatrix_x1(pack_f16x2(p0 * av0, p1 * av0));
                    pb[nn][1] = movmatrix_x1(pack_f16x2(p2 * av1, p3 * av1));
                }

#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const uint4 a = src.v_frag[dt][lane];
                    const float muv0 = src.muv[16 * dt + gid];
                    const float muv1 = src.muv[16 * dt + gid + 8];
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        mma_u4_seal(st.acc[dt][nn], a, pb[nn][0], pb[nn][1]);
                        st.acc[dt][nn][0] = fmaf(pj[nn][0], muv0, st.acc[dt][nn][0]);
                        st.acc[dt][nn][1] = fmaf(pj[nn][1], muv0, st.acc[dt][nn][1]);
                        st.acc[dt][nn][2] = fmaf(pj[nn][0], muv1, st.acc[dt][nn][2]);
                        st.acc[dt][nn][3] = fmaf(pj[nn][1], muv1, st.acc[dt][nn][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const uint16_t* const kw_g =
            static_cast<const uint16_t*>(p.k_win) + static_cast<std::size_t>(g) * k_seal_ring * k_d;
        const uint16_t* const vw_g =
            static_cast<const uint16_t*>(p.v_win) + static_cast<std::size_t>(g) * k_seal_ring * k_d;
#pragma unroll 1
        for (int bi = nb_seal_end; bi < nb_limit; ++bi) {
            const int kbase = bi * k_seal_blk;
            const int valid = min(k_seal_blk, kv_limit - kbase);
            const int rbase = (kbase - k_seal_sink) & (k_seal_ring - 1);
            attend_bf16_block<2>(
                kw_g + rbase * k_d, vw_g + rbase * k_d, valid, qfrag,
                [&](int key, int row, float sc) { return fix(kbase, key, row, sc); }, st, lane);
        }
    }
    __syncthreads();

    if (!warp_active) return;

    auto* const ob = reinterpret_cast<float*>(smc + L::k_ob) + warp * 8 * k_d;
    const auto* const proj = static_cast<const uint16_t*>(p.proj);
#pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[nn][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            const int r = 2 * t4 + h;
            const int row_idx = rw + 8 * nn + r;
            const float den =
                l + (row_idx < rows
                         ? ex2_approx_ftz(
                               bf16_bits_to_f32(
                                   proj[static_cast<std::size_t>(row_idx / k_gqa) * p.proj_ld +
                                        k_off_sink + g * k_gqa + (row_idx % k_gqa)]) *
                                   k_log2e -
                               st.m[nn][h])
                         : 0.0f);
            const float inv = 1.0f / den;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                ob[r * k_d + 16 * dt + gid] = st.acc[dt][nn][h] * inv;
                ob[r * k_d + 16 * dt + gid + 8] = st.acc[dt][nn][h + 2] * inv;
            }
        }
        __syncwarp();
        for (int r = 0; r < 8 && rw + 8 * nn + r < rows; ++r) {
            const int row_idx = rw + 8 * nn + r;
            const int t = row_idx / k_gqa;
            const int hq = g * k_gqa + (row_idx % k_gqa);
            float x[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] = ob[r * k_d + 4 * lane + e];
            write_seal_row(
                x,
                static_cast<__nv_bfloat16*>(p.out) +
                    (static_cast<std::size_t>(t) * k_hq + hq) * k_d,
                [&](int dim) {
                    return bf16_bits_to_f32(proj[static_cast<std::size_t>(t) * p.proj_ld +
                                                 k_off_gate + hq * k_d + dim]);
                },
                lane);
        }
        __syncwarp();
    }
}

template <int B_K, int B_V, bool FusedRel>
void launch_prefill_seal_impl(const Prefill& args, cudaStream_t stream) {
    using L = PfSealSmem<FusedRel>;
    const dim3 grid(static_cast<unsigned>((k_gqa * args.tokens + k_pf_rows - 1) / k_pf_rows),
                    static_cast<unsigned>(k_hkv));
    seal_prefill_kernel<B_K, B_V, FusedRel><<<grid, k_pf_nt, L::k_bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void dispatch_prefill_seal_rel(const Prefill& args, cudaStream_t stream) {
    if (args.rel_proj != nullptr) {
        launch_prefill_seal_impl<B_K, B_V, true>(args, stream);
    } else {
        launch_prefill_seal_impl<B_K, B_V, false>(args, stream);
    }
}

}  // namespace

void prefill_seal(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream) {
    (void)facts;
    (void)paths;
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        dispatch_prefill_seal_rel<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

}  // namespace seppia::kernels::attn::detail
