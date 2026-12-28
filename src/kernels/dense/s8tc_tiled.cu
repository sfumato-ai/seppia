#include "kernels/dense/s8tc_device.cuh"

#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

inline constexpr int k_s8tc_tiled_k_stage = 4;
inline constexpr int k_s8tc_tiled_stages = 3;
inline constexpr int k_s8tc_tiled_qs_stride = 36;
inline constexpr int k_s8tc_tiled_ds_stride = 4;

template <int NOCT>
__host__ __device__ constexpr std::size_t s8tc_tiled_qs_stage_elems() noexcept {
    return static_cast<std::size_t>(NOCT * 8) * k_s8tc_tiled_qs_stride;
}

template <int NOCT>
__host__ __device__ constexpr std::size_t s8tc_tiled_ds_stage_elems() noexcept {
    return static_cast<std::size_t>(NOCT * 8) * k_s8tc_tiled_ds_stride;
}

template <int NOCT>
__host__ __device__ constexpr std::size_t s8tc_tiled_qs_total_bytes() noexcept {
    constexpr std::size_t k_raw =
        k_s8tc_tiled_stages * s8tc_tiled_qs_stage_elems<NOCT>() * sizeof(int32_t);
    return (k_raw + 15u) & ~std::size_t{15};
}

template <int NOCT>
__host__ __device__ constexpr std::size_t s8tc_tiled_smem_bytes() noexcept {
    constexpr std::size_t k_ds =
        k_s8tc_tiled_stages * s8tc_tiled_ds_stage_elems<NOCT>() * sizeof(float2);
    return s8tc_tiled_qs_total_bytes<NOCT>() + ((k_ds + 15u) & ~std::size_t{15});
}

static_assert(s8tc_tiled_smem_bytes<4>() <= 49152u);
static_assert(s8tc_tiled_smem_bytes<8>() <= 49152u);
static_assert(s8tc_tiled_smem_bytes<16>() > 49152u);
static_assert(s8tc_tiled_smem_bytes<16>() <= 101376u);

template <weights::QuantFormat Fmt, int RowWarps, int KWarps, int NOCT, l2::Evict Evict>
__global__ void __launch_bounds__(RowWarps * KWarps * 32,
                                  (NOCT <= 8 && RowWarps * KWarps <= 8) ? 2 : 1)
s8tc_tiled_gemm_q8_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                          const float2* __restrict__ q8_ds, uint16_t* __restrict__ out_bf16,
                          int rows, int cols, int active_m, DenseEpilogue epi) {
    static_assert(KWarps == 1 || KWarps == 2 || KWarps == 4);
    constexpr int k_warps = RowWarps * KWarps;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_bn = NOCT * 8;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    constexpr std::size_t k_qs_stage = s8tc_tiled_qs_stage_elems<NOCT>();
    constexpr std::size_t k_ds_stage = s8tc_tiled_ds_stage_elems<NOCT>();
    constexpr std::size_t k_qs_total_bytes = s8tc_tiled_qs_total_bytes<NOCT>();
    constexpr bool k_prefetch_w =
        (NOCT <= 8 || k_warps <= 8) &&
        (Fmt != weights::QuantFormat::iq3_xxs && Fmt != weights::QuantFormat::iq3_s);

    extern __shared__ std::byte smem_raw[];
    auto* sm_qs = reinterpret_cast<int32_t*>(smem_raw);
    auto* sm_ds = reinterpret_cast<float2*>(smem_raw + k_qs_total_bytes);

    const int m_off = static_cast<int>(blockIdx.x) * k_bn;
    if (m_off >= active_m) return;
    const int loc_m = min(k_bn, active_m - m_off);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;

    const int rw = (KWarps == 1) ? wid : (wid % RowWarps);
    const int kw = (KWarps == 1) ? 0 : (wid / RowWarps);
    const int cta_row0 = static_cast<int>(blockIdx.y) * RowWarps * 16;
    const int tile_idx = static_cast<int>(blockIdx.y) * RowWarps + rw;
    const int row0 = tile_idx * 16;
    const bool valid_tile = (row0 < rows);
    const int n_blks = cols >> 5;
    const int n_stages = n_blks >> 2;

    const uint8_t* tp = valid_tile
                            ? (w_tiles + static_cast<std::size_t>(tile_idx) *
                                             static_cast<std::size_t>(n_blks) * k_tb)
                            : w_tiles;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    auto issue_stage = [&](int stage_idx, int buf_idx) {
        const int blk0 = stage_idx * k_s8tc_tiled_k_stage;
        int32_t* qs_dst_base = sm_qs + static_cast<std::size_t>(buf_idx) * k_qs_stage;
        float2* ds_dst_base = sm_ds + static_cast<std::size_t>(buf_idx) * k_ds_stage;

        constexpr int k_qs_chunks = k_bn * 8;
        constexpr int k_ds_chunks = k_bn * 2;
#pragma unroll
        for (int idx = tid; idx < k_qs_chunks; idx += k_threads) {
            const int lm = idx >> 3;
            const int q4 = idx & 7;
            const bool valid = (lm < loc_m);
            const int32_t* gsrc =
                valid ? (q8_qs_sub +
                         (static_cast<std::size_t>(lm) * static_cast<std::size_t>(n_blks) +
                          static_cast<std::size_t>(blk0)) *
                             8u +
                         static_cast<std::size_t>(q4) * 4u)
                      : q8_qs_sub;
            cp_async16(qs_dst_base + lm * k_s8tc_tiled_qs_stride + q4 * 4, gsrc, valid ? 16 : 0);
        }
#pragma unroll
        for (int idx = tid; idx < k_ds_chunks; idx += k_threads) {
            const int lm = idx >> 1;
            const int d2 = idx & 1;
            const bool valid = (lm < loc_m);
            const float2* gsrc =
                valid ? (q8_ds_sub +
                         static_cast<std::size_t>(lm) * static_cast<std::size_t>(n_blks) +
                         static_cast<std::size_t>(blk0) + static_cast<std::size_t>(d2) * 2u)
                      : q8_ds_sub;
            cp_async16(ds_dst_base + lm * k_s8tc_tiled_ds_stride + d2 * 2, gsrc, valid ? 16 : 0);
        }
    };

    float acc[NOCT][4];
#pragma unroll
    for (int oct = 0; oct < NOCT; ++oct) {
        acc[oct][0] = 0.0f;
        acc[oct][1] = 0.0f;
        acc[oct][2] = 0.0f;
        acc[oct][3] = 0.0f;
    }

    auto mma_one_blk = [&](const RawTile<Fmt>& rt, const int32_t* qs_buf, const float2* ds_buf,
                           int k) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
        unpack_raw_tile<Fmt>(rt, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
        const int k_qoff = k * 8 + gth;

#pragma unroll
        for (int oct = 0; oct < NOCT; ++oct) {
            const int mg = oct * 8 + gid;
            const int32_t* qptr = qs_buf + mg * k_s8tc_tiled_qs_stride + k_qoff;
            const uint32_t b0 = static_cast<uint32_t>(qptr[0]);
            const uint32_t b1 = static_cast<uint32_t>(qptr[4]);
            const int m0 = oct * 8 + 2 * gth;

            if constexpr (Fmt == weights::QuantFormat::q6_k || Fmt == weights::QuantFormat::q3_k) {
                const float ds0x = ds_buf[m0 * k_s8tc_tiled_ds_stride + k].x;
                const float ds1x = ds_buf[(m0 + 1) * k_s8tc_tiled_ds_stride + k].x;
                int32_t s[4] = {0, 0, 0, 0};
                const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
                mma_m16n8k32_s8(s, a_lo, b0, 0u);
                acc[oct][0] = fmaf(dw0 * ds0x, static_cast<float>(s[0]), acc[oct][0]);
                acc[oct][1] = fmaf(dw0 * ds1x, static_cast<float>(s[1]), acc[oct][1]);
                acc[oct][2] = fmaf(dw1 * ds0x, static_cast<float>(s[2]), acc[oct][2]);
                acc[oct][3] = fmaf(dw1 * ds1x, static_cast<float>(s[3]), acc[oct][3]);
                s[0] = 0;
                s[1] = 0;
                s[2] = 0;
                s[3] = 0;
                const uint32_t a_hi[4] = {0u, 0u, a2, a3};
                mma_m16n8k32_s8(s, a_hi, 0u, b1);
                acc[oct][0] = fmaf(dm0 * ds0x, static_cast<float>(s[0]), acc[oct][0]);
                acc[oct][1] = fmaf(dm0 * ds1x, static_cast<float>(s[1]), acc[oct][1]);
                acc[oct][2] = fmaf(dm1 * ds0x, static_cast<float>(s[2]), acc[oct][2]);
                acc[oct][3] = fmaf(dm1 * ds1x, static_cast<float>(s[3]), acc[oct][3]);
            } else {
                int32_t s[4] = {0, 0, 0, 0};
                const uint32_t af[4] = {a0, a1, a2, a3};
                mma_m16n8k32_s8(s, af, b0, b1);
                if constexpr (Fmt == weights::QuantFormat::q4_k ||
                              Fmt == weights::QuantFormat::q5_k) {
                    const float2 ds0 = ds_buf[m0 * k_s8tc_tiled_ds_stride + k];
                    const float2 ds1 = ds_buf[(m0 + 1) * k_s8tc_tiled_ds_stride + k];
                    acc[oct][0] = fmaf(dw0 * ds0.x, static_cast<float>(s[0]),
                                       fmaf(-dm0, ds0.y, acc[oct][0]));
                    acc[oct][1] = fmaf(dw0 * ds1.x, static_cast<float>(s[1]),
                                       fmaf(-dm0, ds1.y, acc[oct][1]));
                    acc[oct][2] = fmaf(dw1 * ds0.x, static_cast<float>(s[2]),
                                       fmaf(-dm1, ds0.y, acc[oct][2]));
                    acc[oct][3] = fmaf(dw1 * ds1.x, static_cast<float>(s[3]),
                                       fmaf(-dm1, ds1.y, acc[oct][3]));
                } else {
                    const float ds0x = ds_buf[m0 * k_s8tc_tiled_ds_stride + k].x;
                    const float ds1x = ds_buf[(m0 + 1) * k_s8tc_tiled_ds_stride + k].x;
                    acc[oct][0] = fmaf(dw0 * ds0x, static_cast<float>(s[0]), acc[oct][0]);
                    acc[oct][1] = fmaf(dw0 * ds1x, static_cast<float>(s[1]), acc[oct][1]);
                    acc[oct][2] = fmaf(dw1 * ds0x, static_cast<float>(s[2]), acc[oct][2]);
                    acc[oct][3] = fmaf(dw1 * ds1x, static_cast<float>(s[3]), acc[oct][3]);
                }
            }
        }
    };

    RawTile<Fmt> rt_cur{};
    if constexpr (k_prefetch_w) {
        if (valid_tile) {
            rt_cur = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(kw) * k_tb, lane, gid,
                                                wpol);
        }
    }

    auto compute_stage = [&](int stage_idx, int buf_idx) {
        if (!valid_tile) return;
        const int32_t* qs_buf = sm_qs + static_cast<std::size_t>(buf_idx) * k_qs_stage;
        const float2* ds_buf = sm_ds + static_cast<std::size_t>(buf_idx) * k_ds_stage;
        const int blk0 = stage_idx * k_s8tc_tiled_k_stage;

        if constexpr (KWarps == 1) {
#pragma unroll 1
            for (int k = 0; k < k_s8tc_tiled_k_stage; ++k) {
                if constexpr (k_prefetch_w) {
                    const int next_blk = blk0 + k + 1;
                    RawTile<Fmt> rt_nxt{};
                    if (next_blk < n_blks) {
                        rt_nxt = fetch_raw_tile<Fmt, Evict>(
                            tp + static_cast<std::size_t>(next_blk) * k_tb, lane, gid, wpol);
                    }
                    mma_one_blk(rt_cur, qs_buf, ds_buf, k);
                    rt_cur = rt_nxt;
                } else {
                    const RawTile<Fmt> rt = fetch_raw_tile<Fmt, Evict>(
                        tp + static_cast<std::size_t>(blk0 + k) * k_tb, lane, gid, wpol);
                    mma_one_blk(rt, qs_buf, ds_buf, k);
                }
            }
        } else {
#pragma unroll
            for (int k = kw; k < k_s8tc_tiled_k_stage; k += KWarps) {
                if constexpr (k_prefetch_w) {
                    const int next_blk = blk0 + k + KWarps;
                    RawTile<Fmt> rt_nxt{};
                    if (next_blk < n_blks) {
                        rt_nxt = fetch_raw_tile<Fmt, Evict>(
                            tp + static_cast<std::size_t>(next_blk) * k_tb, lane, gid, wpol);
                    }
                    mma_one_blk(rt_cur, qs_buf, ds_buf, k);
                    rt_cur = rt_nxt;
                } else {
                    const RawTile<Fmt> rt = fetch_raw_tile<Fmt, Evict>(
                        tp + static_cast<std::size_t>(blk0 + k) * k_tb, lane, gid, wpol);
                    mma_one_blk(rt, qs_buf, ds_buf, k);
                }
            }
        }
    };

    pdl_wait();
    issue_stage(0, 0);
    cp_async_commit();
    issue_stage(1, 1);
    cp_async_commit();

    int buf = 0;
    for (int s = 0; s < n_stages - 2; ++s) {
        cp_async_wait<1>();
        __syncthreads();
        compute_stage(s, buf);
        __syncthreads();
        const int next_buf = (buf + 2 >= k_s8tc_tiled_stages) ? (buf - 1) : (buf + 2);
        issue_stage(s + 2, next_buf);
        cp_async_commit();
        buf = (buf + 1 == k_s8tc_tiled_stages) ? 0 : (buf + 1);
    }
    cp_async_wait<1>();
    __syncthreads();
    compute_stage(n_stages - 2, buf);
    cp_async_wait<0>();
    __syncthreads();
    const int last_buf = (buf + 1 == k_s8tc_tiled_stages) ? 0 : (buf + 1);
    compute_stage(n_stages - 1, last_buf);

    if constexpr (KWarps == 1) {
        if (valid_tile) {
            const int r0 = row0 + gid;
            const int r1 = r0 + 8;
            const bool vr0 = (r0 < rows);
            const bool vr1 = (r1 < rows);
#pragma unroll
            for (int oct = 0; oct < NOCT; ++oct) {
                const int lm0 = oct * 8 + 2 * gth;
                const int lm1 = lm0 + 1;
                if (lm0 < loc_m) {
                    const std::size_t row_off =
                        static_cast<std::size_t>(m_off + lm0) * static_cast<std::size_t>(rows);
                    if (vr0) {
                        store_dense_bf16(out_bf16, row_off + static_cast<std::size_t>(r0),
                                         acc[oct][0], epi);
                    }
                    if (vr1) {
                        store_dense_bf16(out_bf16, row_off + static_cast<std::size_t>(r1),
                                         acc[oct][2], epi);
                    }
                }
                if (lm1 < loc_m) {
                    const std::size_t row_off =
                        static_cast<std::size_t>(m_off + lm1) * static_cast<std::size_t>(rows);
                    if (vr0) {
                        store_dense_bf16(out_bf16, row_off + static_cast<std::size_t>(r0),
                                         acc[oct][1], epi);
                    }
                    if (vr1) {
                        store_dense_bf16(out_bf16, row_off + static_cast<std::size_t>(r1),
                                         acc[oct][3], epi);
                    }
                }
            }
        }
    } else {
        constexpr int k_bm = RowWarps * 16;
        constexpr int k_red_stride = 9;
        static_assert(static_cast<std::size_t>(KWarps * k_bm * k_red_stride) * sizeof(float) <=
                      s8tc_tiled_smem_bytes<NOCT>());
        auto* sm_red = reinterpret_cast<float*>(smem_raw);
        __syncthreads();
#pragma unroll
        for (int oct = 0; oct < NOCT; ++oct) {
            if (oct > 0) __syncthreads();
            if (valid_tile) {
                const int base0 = (kw * k_bm + rw * 16 + gid) * k_red_stride;
                const int base1 = base0 + 8 * k_red_stride;
                sm_red[base0 + 2 * gth] = acc[oct][0];
                sm_red[base0 + 2 * gth + 1] = acc[oct][1];
                sm_red[base1 + 2 * gth] = acc[oct][2];
                sm_red[base1 + 2 * gth + 1] = acc[oct][3];
            }
            __syncthreads();
            for (int idx = tid; idx < k_bm * 8; idx += k_threads) {
                const int lr = idx >> 3;
                const int tm = idx & 7;
                const int gr = cta_row0 + lr;
                const int lm = oct * 8 + tm;
                if (gr < rows && lm < loc_m) {
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < KWarps; ++k) {
                        sum += sm_red[(k * k_bm + lr) * k_red_stride + tm];
                    }
                    const std::size_t off =
                        static_cast<std::size_t>(m_off + lm) * static_cast<std::size_t>(rows) +
                        static_cast<std::size_t>(gr);
                    store_dense_bf16(out_bf16, off, sum, epi);
                }
            }
        }
    }
    pdl_trigger();
}

template <weights::QuantFormat Fmt, int RowWarps, int KWarps, int NOCT, l2::Evict Evict>
void launch_s8tc_tiled_impl(const weights::Dense& w, int m, const int32_t* q8_qs,
                            const float2* q8_ds, uint16_t* out_bf16, bool use_pdl,
                            DenseEpilogue epi, cudaStream_t stream) {
    constexpr std::size_t k_smem = s8tc_tiled_smem_bytes<NOCT>();
    if constexpr (k_smem > 49152u) {
        set_dynamic_smem_once(s8tc_tiled_gemm_q8_kernel<Fmt, RowWarps, KWarps, NOCT, Evict>, k_smem,
                              true);
    }
    const int n_tiles = (w.rows + 15) >> 4;
    const unsigned gm = static_cast<unsigned>((m + NOCT * 8 - 1) / (NOCT * 8));
    const unsigned gy = static_cast<unsigned>((n_tiles + RowWarps - 1) / RowWarps);
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    CUDA_CHECK(pdl_launch(s8tc_tiled_gemm_q8_kernel<Fmt, RowWarps, KWarps, NOCT, Evict>,
                          dim3(gm, gy), dim3(RowWarps * KWarps * 32), k_smem, stream, use_pdl,
                          w_bytes, q8_qs, q8_ds, out_bf16, w.rows, w.cols, m, epi));
}

template <weights::QuantFormat Fmt, int NOCT>
void launch_s8tc_tiled_noct(const weights::Dense& w, int m, const int32_t* q8_qs,
                            const float2* q8_ds, uint16_t* out_bf16, int sms, bool use_pdl,
                            bool use_l2, DenseEpilogue epi, cudaStream_t stream) {
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    const int eff_sms = std::max(1, sms);
    const int gm = (m + NOCT * 8 - 1) / (NOCT * 8);
    const bool evict = use_l2 && (gm == 1);
    const bool use_k1 = (n_blks <= 8) && (((n_tiles + 3) / 4) >= eff_sms);
    l2::dispatch_evict(evict, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if constexpr (NOCT == 4) {
            if (use_k1) {
                launch_s8tc_tiled_impl<Fmt, 8, 1, 4, k_ev>(w, m, q8_qs, q8_ds, out_bf16, use_pdl,
                                                           epi, stream);
            } else {
                launch_s8tc_tiled_impl<Fmt, 2, 4, 4, k_ev>(w, m, q8_qs, q8_ds, out_bf16, use_pdl,
                                                           epi, stream);
            }
        } else if constexpr (NOCT == 8) {
            if (use_k1) {
                launch_s8tc_tiled_impl<Fmt, 8, 1, 8, k_ev>(w, m, q8_qs, q8_ds, out_bf16, use_pdl,
                                                           epi, stream);
            } else {
                launch_s8tc_tiled_impl<Fmt, 2, 4, 8, k_ev>(w, m, q8_qs, q8_ds, out_bf16, use_pdl,
                                                           epi, stream);
            }
        } else {
            if (use_k1) {
                launch_s8tc_tiled_impl<Fmt, 8, 1, 16, k_ev>(w, m, q8_qs, q8_ds, out_bf16, use_pdl,
                                                            epi, stream);
            } else {
                launch_s8tc_tiled_impl<Fmt, 2, 4, 16, k_ev>(w, m, q8_qs, q8_ds, out_bf16, use_pdl,
                                                            epi, stream);
            }
        }
    });
}

}  // namespace

namespace detail {

void s8tc_tiled_gemm_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                        void* out_bf16, const gpu::Facts& facts, bool use_pdl, bool use_l2,
                        Stream stream, DenseEpilogue epi) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     w.data != nullptr && q8_qs != nullptr && q8_ds != nullptr &&
                     out_bf16 != nullptr && m > 0 && m <= k_small_gemm_max_m && w.cols >= 256 &&
                     (w.cols & 255) == 0 && s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_tiled_gemm_q8: invalid arguments");
    auto* dst = static_cast<uint16_t*>(out_bf16);
    const int n_tiles = (w.rows + 15) >> 4;
    const int eff_sms = std::max(1, facts.sms);
    const std::size_t wb = s8tc_matrix_bytes(w.format, w.rows, w.cols);
    const bool fits_l2_half = (facts.l2_bytes > 0) && (wb * 2u <= facts.l2_bytes);
    const bool want_noct16 = (m > 64) && (!fits_l2_half || n_tiles >= eff_sms * 4);
    const bool can_noct16 =
        facts.smem_block_optin_bytes >= static_cast<int>(s8tc_tiled_smem_bytes<16>());
    if (m > 64 && !can_noct16) {
        perf::state().note("s8tc_tiled_noct8_fallback",
                           "s8tc_tiled: opt-in SMEM below NOCT=16 requirement; using NOCT=8");
    }
    const bool use_noct16 = want_noct16 && can_noct16;
    const bool use_noct4 = (m <= 32);
    dispatch_s8tc_fmt(w.format, "dense::s8tc_tiled_gemm_q8: unsupported format", [&](auto fmt_c) {
        constexpr weights::QuantFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        if (use_noct16) {
            launch_s8tc_tiled_noct<k_fmt, 16>(w, m, q8_qs, q8_ds, dst, facts.sms, use_pdl, use_l2,
                                              epi, stream);
        } else if (use_noct4) {
            launch_s8tc_tiled_noct<k_fmt, 4>(w, m, q8_qs, q8_ds, dst, facts.sms, use_pdl, use_l2,
                                             epi, stream);
        } else {
            launch_s8tc_tiled_noct<k_fmt, 8>(w, m, q8_qs, q8_ds, dst, facts.sms, use_pdl, use_l2,
                                             epi, stream);
        }
    });
}

}  // namespace detail
}  // namespace seppia::kernels::dense
