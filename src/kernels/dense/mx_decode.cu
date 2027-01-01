#include "core/check.h"
#include "core/convert.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/fp8_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using weights::QuantFormat;
using weights::DenseLayout;
using namespace fp8_detail;

__device__ __forceinline__ uint16_t select_u16_from_u2(uint32_t lo, uint32_t hi, int gth) {
    const uint32_t word = (gth & 2) ? hi : lo;
    return static_cast<uint16_t>((gth & 1) ? (word >> 16) : (word & 0xFFFFu));
}

__device__ __forceinline__ __nv_bfloat16 swiglu_bf16_from_f32(float g, float u) {
    const float g_bf = __bfloat162float(__float2bfloat16_rn(g));
    const float u_bf = __bfloat162float(__float2bfloat16_rn(u));
    return __float2bfloat16_rn(silu_f32(g_bf) * u_bf);
}

template <QuantFormat k_fmt>
__device__ __forceinline__ float load_block_scale(const void* scales, int row, int rows, int n_blks,
                                                  int n_k128, int blk) {
    if (row >= rows) return 0.0f;
    if constexpr (k_fmt == QuantFormat::mxfp8 || k_fmt == QuantFormat::mxfp8_block32) {
        const int sc_row = (k_fmt == QuantFormat::mxfp8) ? row : (row >> 5);
        const auto* sc = static_cast<const uint8_t*>(scales);
        return ue8m0_scale_f32(ld_ro_weight_u8(
            sc + static_cast<std::size_t>(sc_row) * static_cast<std::size_t>(n_blks) + blk));
    } else if constexpr (k_fmt == QuantFormat::fp8_block) {
        const auto* sc = static_cast<const float*>(scales);
        return ld_ro_weight_f32(
            sc + static_cast<std::size_t>(row >> 7) * static_cast<std::size_t>(n_k128) + (blk >> 2));
    } else if constexpr (k_fmt == QuantFormat::nvfp4) {
        const auto* sc = static_cast<const uint8_t*>(scales);
        const uint8_t sb = ld_ro_weight_u8(
            sc + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks) + blk);
        return e4m3_scale_f32(sb);
    } else {
        (void)scales;
        (void)n_blks;
        (void)n_k128;
        (void)blk;
        return 1.0f;
    }
}

template <QuantFormat k_fmt>
__device__ __forceinline__ void load_block_scale_pair(const void* scales, int row, bool valid,
                                                      int n_blks, int n_k128, int blk0, float& s0,
                                                      float& s1) {
    if (!valid) {
        s0 = 0.0f;
        s1 = 0.0f;
        return;
    }
    if constexpr (k_fmt == QuantFormat::mxfp8 || k_fmt == QuantFormat::mxfp8_block32) {
        const int sc_row = (k_fmt == QuantFormat::mxfp8) ? row : (row >> 5);
        const auto* sc = static_cast<const uint8_t*>(scales) +
                         static_cast<std::size_t>(sc_row) * static_cast<std::size_t>(n_blks) + blk0;
        const uint16_t packed = ld_ro_weight_u16(reinterpret_cast<const uint16_t*>(sc));
        s0 = ue8m0_scale_f32(static_cast<uint8_t>(packed & 0xFFu));
        s1 = ue8m0_scale_f32(static_cast<uint8_t>(packed >> 8));
    } else if constexpr (k_fmt == QuantFormat::fp8_block) {
        const auto* sc = static_cast<const float*>(scales);
        const float sv = ld_ro_weight_f32(
            sc + static_cast<std::size_t>(row >> 7) * static_cast<std::size_t>(n_k128) +
            (blk0 >> 2));
        s0 = sv;
        s1 = sv;
    } else {
        (void)scales;
        (void)n_blks;
        (void)n_k128;
        (void)blk0;
        s0 = 1.0f;
        s1 = 1.0f;
    }
}

__device__ __forceinline__ float2 mx_e4m3x2_to_f32x2(uint32_t word, bool high) {
    const uint16_t packed = static_cast<uint16_t>(high ? (word >> 16) : (word & 0xFFFFu));
    return fp8x::e4m3x2_to_f32x2(packed);
}

template <QuantFormat k_fmt, int Values>
struct MxPack {
    static_assert(Values == 8 || Values == 16);
    static constexpr int k_words = (k_fmt == QuantFormat::nvfp4) ? (Values / 8) : (Values / 4);
    uint32_t words[k_words];
};

template <QuantFormat k_fmt, l2::Evict E, int Values>
__device__ __forceinline__ MxPack<k_fmt, Values> load_mx_pack(const uint8_t* ptr, uint64_t wpol) {
    MxPack<k_fmt, Values> out{};
    if constexpr (k_fmt == QuantFormat::nvfp4) {
        if constexpr (Values == 8) {
            out.words[0] = l2::ld_stream_u32<E>(ptr, wpol);
        } else {
            const uint2 v = l2::ld_stream_u2_256b<E>(ptr, wpol);
            out.words[0] = v.x;
            out.words[1] = v.y;
        }
    } else {
        const CodePack<Values> p = load_code_pack<E, Values>(ptr, wpol);
#pragma unroll
        for (int i = 0; i < Values / 4; ++i) out.words[i] = p.words[i];
    }
    return out;
}

__device__ __forceinline__ int swz_narrow_u4(int v, int values_per_lane) {
    return (values_per_lane == 16) ? (v ^ ((v >> 3) & 1)) : v;
}

template <QuantFormat k_fmt, int Values, int Slots, bool FromSmem = false>
__device__ __forceinline__ void accum_mx_m1(const MxPack<k_fmt, Values> (&codes)[Slots],
                                            const float (&scales)[Slots], const uint4* sm_act,
                                            const __nv_bfloat16* act_ptr, int lane,
                                            float (&acc0)[Slots], float (&acc1)[Slots]) {
    uint32_t act_words[Values / 2];
    if constexpr (Values == 8) {
        const uint4 p = FromSmem ? sm_act[lane] : pdl_load_gpu_relaxed_u4(act_ptr);
        act_words[0] = p.x;
        act_words[1] = p.y;
        act_words[2] = p.z;
        act_words[3] = p.w;
    } else {
        const uint4 p0 =
            FromSmem ? sm_act[swz_narrow_u4(lane * 2, 16)] : pdl_load_gpu_relaxed_u4(act_ptr);
        const uint4 p1 =
            FromSmem ? sm_act[swz_narrow_u4(lane * 2 + 1, 16)] : pdl_load_gpu_relaxed_u4(act_ptr + 8);
        act_words[0] = p0.x;
        act_words[1] = p0.y;
        act_words[2] = p0.z;
        act_words[3] = p0.w;
        act_words[4] = p1.x;
        act_words[5] = p1.y;
        act_words[6] = p1.z;
        act_words[7] = p1.w;
    }
    float d0[Slots] = {};
    float d1[Slots] = {};
    if constexpr (k_fmt == QuantFormat::nvfp4) {
#pragma unroll
        for (int w = 0; w < Values / 8; ++w) {
#pragma unroll
            for (int s = 0; s < Slots; ++s) {
                uint32_t bf2[4];
                nvfp4::bf16x2_from_e2m1x4(codes[s].words[w], bf2);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t act = act_words[4 * w + i];
                    d0[s] = fmaf(bf16_lo_to_f32(bf2[i]), bf16_lo_to_f32(act), d0[s]);
                    d1[s] = fmaf(bf16_hi_to_f32(bf2[i]), bf16_hi_to_f32(act), d1[s]);
                }
            }
        }
    } else {
#pragma unroll
        for (int pair = 0; pair < Values / 2; ++pair) {
            const float ax = bf16_lo_to_f32(act_words[pair]);
            const float ay = bf16_hi_to_f32(act_words[pair]);
#pragma unroll
            for (int s = 0; s < Slots; ++s) {
                const float2 wf = mx_e4m3x2_to_f32x2(codes[s].words[pair >> 1], (pair & 1) != 0);
                d0[s] = fmaf(wf.x, ax, d0[s]);
                d1[s] = fmaf(wf.y, ay, d1[s]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
        acc0[s] = fmaf(d0[s], scales[s], acc0[s]);
        acc1[s] = fmaf(d1[s], scales[s], acc1[s]);
    }
}

__device__ __forceinline__ void store_mx_bf16(__nv_bfloat16* dst, std::size_t off, float v,
                                              DenseEpilogue epi) {
    if (epi.kind == DenseEpilogueKind::add_residual) {
        dst[off] = __float2bfloat16_rn(__bfloat162float(dst[off]) + v);
    } else if (epi.kind == DenseEpilogueKind::squared_relu_tanh) {
        dst[off] = __float2bfloat16_rn(squared_relu_tanh_act(v, epi.act_clamp));
    } else {
        dst[off] = __float2bfloat16_rn(v);
    }
}

template <QuantFormat k_fmt, int RowWarps, int RowsPerWarp, int ValuesPerLane, int KSplit,
          l2::Evict E, bool k_pair>
__global__ void __launch_bounds__(RowWarps * KSplit * 32, (RowWarps * KSplit <= 4) ? 4 : 2)
mx_gemv_m1_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w0,
                  const void* __restrict__ s0, float gs0, const uint8_t* __restrict__ w1,
                  const void* __restrict__ s1, float gs1, int rows, int cols,
                  __nv_bfloat16* __restrict__ out_bf16, uint32_t zero_opaque, DenseEpilogue epi) {
    constexpr bool k_is_nvfp4 = (k_fmt == QuantFormat::nvfp4);
    constexpr int k_slots = k_pair ? (RowsPerWarp * 2) : RowsPerWarp;
    constexpr int k_phase_elems = 32 * ValuesPerLane;
    constexpr int k_blks_per_phase = k_is_nvfp4 ? (k_phase_elems / 16) : (k_phase_elems / 32);
    constexpr int k_lane_blk_shift =
        k_is_nvfp4 ? ((ValuesPerLane == 16) ? 0 : 1) : ((ValuesPerLane == 16) ? 1 : 2);
    constexpr int k_rows_per_cta = RowWarps * RowsPerWarp;
    constexpr int k_phase_u4 = k_phase_elems / 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr bool k_stage_act_smem = (RowWarps > 1);
#else
    constexpr bool k_stage_act_smem = false;
#endif

    __shared__ alignas(16) uint4 s_x[k_stage_act_smem ? 2 : 1][k_stage_act_smem ? KSplit : 1]
                                    [k_stage_act_smem ? k_phase_u4 : 1];
    __shared__ float sm_red[KSplit > 1 ? KSplit : 1][RowWarps][k_slots];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_warp = warp % RowWarps;
    const int k_slice = warp / RowWarps;
    const int out_row_begin =
        static_cast<int>(blockIdx.x) * k_rows_per_cta + row_warp * RowsPerWarp;

    const int total_phases = cols / k_phase_elems;
    const int p_beg = (total_phases * k_slice) / KSplit;
    const int p_end = (total_phases * (k_slice + 1)) / KSplit;
    const int n_blks = k_is_nvfp4 ? (cols >> 4) : (cols >> 5);
    const int n_k128 = (cols + 127) >> 7;
    const uint64_t wpol = l2::policy<E>();
    const std::size_t row_bytes =
        k_is_nvfp4 ? (static_cast<std::size_t>(cols) >> 1) : static_cast<std::size_t>(cols);

    const uint8_t* w_ptrs[k_slots];
    const void* s_bases[k_slots];
    int s_rows[k_slots];
    bool row_valid[k_slots];
#pragma unroll
    for (int s = 0; s < k_slots; ++s) {
        const bool is_up = k_pair && (s >= RowsPerWarp);
        const int lr = is_up ? (s - RowsPerWarp) : s;
        const int r = out_row_begin + lr;
        row_valid[s] = (r < rows);
        const int sr = row_valid[s] ? r : 0;
        w_ptrs[s] = (is_up ? w1 : w0) + static_cast<std::size_t>(sr) * row_bytes;
        s_bases[s] = is_up ? s1 : s0;
        s_rows[s] = sr;
    }

    using Pack = MxPack<k_fmt, ValuesPerLane>;
    auto load_phase = [&](int phase, Pack (&dst)[k_slots], float (&sc_dst)[k_slots]) {
        const std::size_t elem_off = static_cast<std::size_t>(phase) * k_phase_elems +
                                     static_cast<std::size_t>(lane) * ValuesPerLane;
        const std::size_t col_off = k_is_nvfp4 ? (elem_off >> 1) : elem_off;
        const int blk = phase * k_blks_per_phase + (lane >> k_lane_blk_shift);
#pragma unroll
        for (int s = 0; s < k_slots; ++s) {
            if (row_valid[s]) {
                dst[s] = load_mx_pack<k_fmt, E, ValuesPerLane>(w_ptrs[s] + col_off, wpol);
                sc_dst[s] = load_block_scale<k_fmt>(s_bases[s], s_rows[s], rows, n_blks, n_k128,
                                                    blk);
            } else {
                dst[s] = Pack{};
                sc_dst[s] = 0.0f;
            }
        }
    };

    float acc0[k_slots] = {};
    float acc1[k_slots] = {};
    Pack cur_pack[k_slots];
    float cur_sc[k_slots];
    if (p_beg < p_end) load_phase(p_beg, cur_pack, cur_sc);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    const __nv_bfloat16* const act = pdl_coherent(x);
    if constexpr (k_stage_act_smem) {
        const int slice_tid = row_warp * 32 + lane;
        const int sv = swz_narrow_u4(slice_tid, ValuesPerLane);
        const int max_phases = (total_phases + KSplit - 1) / KSplit;
        if (p_beg < p_end && slice_tid < k_phase_u4) {
            const std::size_t col0 = static_cast<std::size_t>(p_beg) * k_phase_elems +
                                     static_cast<std::size_t>(slice_tid) * 8u;
            s_x[0][k_slice][sv] = pdl_load_gpu_relaxed_u4(act + col0);
        }
        __syncthreads();
#pragma unroll 1
        for (int pi = 0; pi < max_phases; ++pi) {
            const int phase = p_beg + pi;
            const int stage = pi & 1;
            const int next_stage = stage ^ 1;
            Pack next_pack[k_slots];
            float next_sc[k_slots];
            if (phase + 1 < p_end) {
                load_phase(phase + 1, next_pack, next_sc);
                if (slice_tid < k_phase_u4) {
                    const std::size_t next_col =
                        static_cast<std::size_t>(phase + 1) * k_phase_elems +
                        static_cast<std::size_t>(slice_tid) * 8u;
                    s_x[next_stage][k_slice][sv] = pdl_load_gpu_relaxed_u4(act + next_col);
                }
            }
            if (phase < p_end) {
                accum_mx_m1<k_fmt, ValuesPerLane, k_slots, true>(
                    cur_pack, cur_sc, s_x[stage][k_slice], nullptr, lane, acc0, acc1);
            }
            if (pi + 1 < max_phases) {
                __syncthreads();
                if (phase + 1 < p_end) {
#pragma unroll
                    for (int s = 0; s < k_slots; ++s) {
                        cur_pack[s] = next_pack[s];
                        cur_sc[s] = next_sc[s];
                    }
                }
            }
        }
    } else {
        (void)s_x;
#pragma unroll 1
        for (int phase = p_beg; phase < p_end; ++phase) {
            Pack next_pack[k_slots];
            float next_sc[k_slots];
            if (phase + 1 < p_end) load_phase(phase + 1, next_pack, next_sc);
            const std::size_t col = static_cast<std::size_t>(phase) * k_phase_elems +
                                    static_cast<std::size_t>(lane) * ValuesPerLane;
            accum_mx_m1<k_fmt, ValuesPerLane, k_slots, false>(cur_pack, cur_sc, nullptr, act + col,
                                                              lane, acc0, acc1);
            if (phase + 1 < p_end) {
#pragma unroll
                for (int s = 0; s < k_slots; ++s) {
                    cur_pack[s] = next_pack[s];
                    cur_sc[s] = next_sc[s];
                }
            }
        }
    }

    float totals[k_slots];
#pragma unroll
    for (int s = 0; s < k_slots; ++s) {
        totals[s] = warp_reduce_sum(acc0[s] + acc1[s]);
    }

    if constexpr (KSplit > 1) {
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < k_slots; ++s) sm_red[k_slice][row_warp][s] = totals[s];
        }
        __syncthreads();
        if (k_slice != 0) return;
#pragma unroll
        for (int s = 0; s < k_slots; ++s) {
            float sum = sm_red[0][row_warp][s];
#pragma unroll
            for (int ks = 1; ks < KSplit; ++ks) sum += sm_red[ks][row_warp][s];
            totals[s] = sum;
        }
    }

    if (lane < RowsPerWarp) {
        const int r = out_row_begin + lane;
        if (r < rows) {
            if constexpr (k_pair) {
                float gv = totals[0];
                float uv = totals[RowsPerWarp];
#pragma unroll
                for (int u = 1; u < RowsPerWarp; ++u) {
                    if (lane == u) {
                        gv = totals[u];
                        uv = totals[RowsPerWarp + u];
                    }
                }
                if constexpr (k_is_nvfp4) {
                    gv *= gs0;
                    uv *= gs1;
                }
                out_bf16[r] = swiglu_bf16_from_f32(gv, uv);
            } else {
                float v = totals[0];
#pragma unroll
                for (int u = 1; u < RowsPerWarp; ++u) {
                    if (lane == u) v = totals[u];
                }
                if constexpr (k_is_nvfp4) v *= gs0;
                store_mx_bf16(out_bf16, static_cast<std::size_t>(r), v, epi);
            }
        }
    }
}

template <QuantFormat k_fmt, int Values, int Slots, bool UseSmem>
__device__ __forceinline__ void accum_mx_narrow(const MxPack<k_fmt, Values> (&codes)[Slots],
                                                const float (&scales)[Slots],
                                                const uint4 (*s_x)[32 * Values / 8],
                                                const __nv_bfloat16* x_phase, int cols,
                                                int active_m, int lane, float (&acc)[Slots][4]) {
    constexpr int k_chunks = Values / 8;
    float d[Slots][4];
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
#pragma unroll
        for (int t = 0; t < 4; ++t) d[s][t] = 0.0f;
    }
#pragma unroll
    for (int ch = 0; ch < k_chunks; ++ch) {
        const int u4_idx = swz_narrow_u4(lane * k_chunks + ch, Values);
        float wf[Slots][8];
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            if constexpr (k_fmt == QuantFormat::nvfp4) {
                uint32_t bf2[4];
                nvfp4::bf16x2_from_e2m1x4(codes[s].words[ch], bf2);
                wf[s][0] = bf16_lo_to_f32(bf2[0]);
                wf[s][1] = bf16_hi_to_f32(bf2[0]);
                wf[s][2] = bf16_lo_to_f32(bf2[1]);
                wf[s][3] = bf16_hi_to_f32(bf2[1]);
                wf[s][4] = bf16_lo_to_f32(bf2[2]);
                wf[s][5] = bf16_hi_to_f32(bf2[2]);
                wf[s][6] = bf16_lo_to_f32(bf2[3]);
                wf[s][7] = bf16_hi_to_f32(bf2[3]);
            } else {
                const float2 p0 = mx_e4m3x2_to_f32x2(codes[s].words[ch * 2 + 0], false);
                const float2 p1 = mx_e4m3x2_to_f32x2(codes[s].words[ch * 2 + 0], true);
                const float2 p2 = mx_e4m3x2_to_f32x2(codes[s].words[ch * 2 + 1], false);
                const float2 p3 = mx_e4m3x2_to_f32x2(codes[s].words[ch * 2 + 1], true);
                wf[s][0] = p0.x;
                wf[s][1] = p0.y;
                wf[s][2] = p1.x;
                wf[s][3] = p1.y;
                wf[s][4] = p2.x;
                wf[s][5] = p2.y;
                wf[s][6] = p3.x;
                wf[s][7] = p3.y;
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < active_m) {
                const uint4 xv =
                    UseSmem ? s_x[t][u4_idx]
                            : pdl_load_gpu_relaxed_u4(
                                  x_phase + static_cast<std::size_t>(t) * cols +
                                  static_cast<std::size_t>(lane * Values + ch * 8));
                const float a0 = bf16_lo_to_f32(xv.x);
                const float a1 = bf16_hi_to_f32(xv.x);
                const float a2 = bf16_lo_to_f32(xv.y);
                const float a3 = bf16_hi_to_f32(xv.y);
                const float a4 = bf16_lo_to_f32(xv.z);
                const float a5 = bf16_hi_to_f32(xv.z);
                const float a6 = bf16_lo_to_f32(xv.w);
                const float a7 = bf16_hi_to_f32(xv.w);
#pragma unroll
                for (int s = 0; s < Slots; ++s) {
                    float dt = d[s][t];
                    dt = fmaf(wf[s][0], a0, dt);
                    dt = fmaf(wf[s][1], a1, dt);
                    dt = fmaf(wf[s][2], a2, dt);
                    dt = fmaf(wf[s][3], a3, dt);
                    dt = fmaf(wf[s][4], a4, dt);
                    dt = fmaf(wf[s][5], a5, dt);
                    dt = fmaf(wf[s][6], a6, dt);
                    dt = fmaf(wf[s][7], a7, dt);
                    d[s][t] = dt;
                }
            }
        }
    }
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < active_m) acc[s][t] = fmaf(d[s][t], scales[s], acc[s][t]);
        }
    }
}

template <QuantFormat k_fmt, int RowWarps, int ValuesPerLane, int KSplit, l2::Evict E, bool k_pair>
__global__ void __launch_bounds__(128, 4)
mx_gemv_narrow_kernel(const __nv_bfloat16* __restrict__ x, int active_m,
                      const uint8_t* __restrict__ w0, const void* __restrict__ s0, float gs0,
                      const uint8_t* __restrict__ w1, const void* __restrict__ s1, float gs1,
                      int rows, int cols, __nv_bfloat16* __restrict__ out_bf16,
                      uint32_t zero_opaque, DenseEpilogue epi) {
    static_assert(RowWarps * KSplit == 4);
    static_assert(ValuesPerLane == 8 || ValuesPerLane == 16);
    constexpr bool k_is_nvfp4 = (k_fmt == QuantFormat::nvfp4);
    constexpr bool k_use_smem = (RowWarps > 1);
    constexpr int k_slots = k_pair ? 2 : 1;
    constexpr int k_phase_elems = 32 * ValuesPerLane;
    constexpr int k_phase_u4 = k_phase_elems / 8;
    constexpr int k_phase_u4_shift = (ValuesPerLane == 16) ? 6 : 5;
    constexpr int k_blks_per_phase = k_is_nvfp4 ? (k_phase_elems / 16) : (k_phase_elems / 32);
    constexpr int k_lane_blk_shift =
        k_is_nvfp4 ? ((ValuesPerLane == 16) ? 0 : 1) : ((ValuesPerLane == 16) ? 1 : 2);
    constexpr int k_slice_threads = RowWarps * 32;

    __shared__ alignas(16) uint4 s_x[k_use_smem ? KSplit : 1][4][k_use_smem ? k_phase_u4 : 1];
    __shared__ float sm_red[KSplit > 1 ? KSplit : 1][RowWarps][k_slots][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_warp = warp % RowWarps;
    const int k_slice = warp / RowWarps;
    const int slice_tid = row_warp * 32 + lane;
    const int out_row = static_cast<int>(blockIdx.x) * RowWarps + row_warp;
    const bool valid = out_row < rows;
    const int safe_row = valid ? out_row : 0;

    const int total_phases = cols / k_phase_elems;
    const int p_beg = (total_phases * k_slice) / KSplit;
    const int p_end = (total_phases * (k_slice + 1)) / KSplit;
    const int n_blks = k_is_nvfp4 ? (cols >> 4) : (cols >> 5);
    const int n_k128 = (cols + 127) >> 7;
    const uint64_t wpol = l2::policy<E>();
    const std::size_t row_bytes =
        k_is_nvfp4 ? (static_cast<std::size_t>(cols) >> 1) : static_cast<std::size_t>(cols);

    const uint8_t* const w0_ptr = w0 + static_cast<std::size_t>(safe_row) * row_bytes;
    const uint8_t* const w1_ptr =
        k_pair ? (w1 + static_cast<std::size_t>(safe_row) * row_bytes) : nullptr;

    using Pack = MxPack<k_fmt, ValuesPerLane>;
    auto load_phase = [&](int phase, Pack (&dst)[k_slots], float (&sc_dst)[k_slots]) {
        const std::size_t elem_off = static_cast<std::size_t>(phase) * k_phase_elems +
                                     static_cast<std::size_t>(lane) * ValuesPerLane;
        const std::size_t col_off = k_is_nvfp4 ? (elem_off >> 1) : elem_off;
        const int blk = phase * k_blks_per_phase + (lane >> k_lane_blk_shift);
        if (valid) {
            dst[0] = load_mx_pack<k_fmt, E, ValuesPerLane>(w0_ptr + col_off, wpol);
            sc_dst[0] = load_block_scale<k_fmt>(s0, safe_row, rows, n_blks, n_k128, blk);
            if constexpr (k_pair) {
                dst[1] = load_mx_pack<k_fmt, E, ValuesPerLane>(w1_ptr + col_off, wpol);
                sc_dst[1] = load_block_scale<k_fmt>(s1, safe_row, rows, n_blks, n_k128, blk);
            }
        } else {
#pragma unroll
            for (int s = 0; s < k_slots; ++s) {
                dst[s] = Pack{};
                sc_dst[s] = 0.0f;
            }
        }
    };

    float acc[k_slots][4] = {};
    Pack cur_pack[k_slots];
    float cur_sc[k_slots];
    if (p_beg < p_end) load_phase(p_beg, cur_pack, cur_sc);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    const int n_phases = p_end - p_beg;
    if constexpr (k_use_smem) {
        const int stage_items = active_m * k_phase_u4;
#pragma unroll 1
        for (int pi = 0; pi < n_phases; ++pi) {
            const int phase = p_beg + pi;
            const std::size_t phase_col = static_cast<std::size_t>(phase) * k_phase_elems;
            for (int idx = slice_tid; idx < stage_items; idx += k_slice_threads) {
                const int tok = idx >> k_phase_u4_shift;
                const int v = idx & (k_phase_u4 - 1);
                const int sv = swz_narrow_u4(v, ValuesPerLane);
                s_x[k_slice][tok][sv] = pdl_load_gpu_relaxed_u4(
                    x + static_cast<std::size_t>(tok) * cols + phase_col +
                    static_cast<std::size_t>(v) * 8u);
            }
            __syncthreads();
            Pack next_pack[k_slots];
            float next_sc[k_slots];
            if (pi + 1 < n_phases) load_phase(phase + 1, next_pack, next_sc);
            accum_mx_narrow<k_fmt, ValuesPerLane, k_slots, true>(
                cur_pack, cur_sc, s_x[k_slice], nullptr, cols, active_m, lane, acc);
            if (pi + 1 < n_phases) {
                __syncthreads();
#pragma unroll
                for (int s = 0; s < k_slots; ++s) {
                    cur_pack[s] = next_pack[s];
                    cur_sc[s] = next_sc[s];
                }
            }
        }
    } else {
        const __nv_bfloat16* const act = pdl_coherent(x);
#pragma unroll 1
        for (int pi = 0; pi < n_phases; ++pi) {
            const int phase = p_beg + pi;
            Pack next_pack[k_slots];
            float next_sc[k_slots];
            if (pi + 1 < n_phases) load_phase(phase + 1, next_pack, next_sc);
            const std::size_t phase_col = static_cast<std::size_t>(phase) * k_phase_elems;
            accum_mx_narrow<k_fmt, ValuesPerLane, k_slots, false>(
                cur_pack, cur_sc, nullptr, act + phase_col, cols, active_m, lane, acc);
            if (pi + 1 < n_phases) {
#pragma unroll
                for (int s = 0; s < k_slots; ++s) {
                    cur_pack[s] = next_pack[s];
                    cur_sc[s] = next_sc[s];
                }
            }
        }
    }

    float totals[k_slots][4];
#pragma unroll
    for (int s = 0; s < k_slots; ++s) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            totals[s][t] = (t < active_m) ? warp_reduce_sum(acc[s][t]) : 0.0f;
        }
    }

    if constexpr (KSplit > 1) {
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < k_slots; ++s) {
#pragma unroll
                for (int t = 0; t < 4; ++t) sm_red[k_slice][row_warp][s][t] = totals[s][t];
            }
        }
        __syncthreads();
        if (k_slice != 0) return;
#pragma unroll
        for (int s = 0; s < k_slots; ++s) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                float sum = sm_red[0][row_warp][s][t];
#pragma unroll
                for (int ks = 1; ks < KSplit; ++ks) sum += sm_red[ks][row_warp][s][t];
                totals[s][t] = sum;
            }
        }
    }

    if (lane < active_m && valid) {
        if constexpr (k_pair) {
            float gv = totals[0][0];
            float uv = totals[1][0];
#pragma unroll
            for (int t = 1; t < 4; ++t) {
                if (lane == t) {
                    gv = totals[0][t];
                    uv = totals[1][t];
                }
            }
            if constexpr (k_is_nvfp4) {
                gv *= gs0;
                uv *= gs1;
            }
            out_bf16[static_cast<std::size_t>(lane) * rows + out_row] =
                swiglu_bf16_from_f32(gv, uv);
        } else {
            float v = totals[0][0];
#pragma unroll
            for (int t = 1; t < 4; ++t) {
                if (lane == t) v = totals[0][t];
            }
            if constexpr (k_is_nvfp4) v *= gs0;
            store_mx_bf16(out_bf16, static_cast<std::size_t>(lane) * rows + out_row, v, epi);
        }
    }
}

template <QuantFormat k_fmt, l2::Evict E, bool k_pair, bool SplitKOut, int k_m_tiles, int k_mw>
__global__ void __launch_bounds__(128, (k_m_tiles == 8) ? 2 : 4)
mx_ksplit_mma_kernel(const __nv_bfloat16* __restrict__ x, int active_m,
                     const uint8_t* __restrict__ w0, const void* __restrict__ s0, float gs0,
                     const uint8_t* __restrict__ w1, const void* __restrict__ s1, float gs1,
                     const int32_t* __restrict__ row_map, int rows, int cols,
                     float* __restrict__ split_partial, __nv_bfloat16* __restrict__ out_bf16,
                     uint32_t zero_opaque, DenseEpilogue epi) {
    static_assert(k_m_tiles == 1 || k_m_tiles == 2 || k_m_tiles == 4 || k_m_tiles == 8);
    static_assert(k_mw == 1 || (k_mw == 2 && !k_pair && k_m_tiles <= 2));
    constexpr bool k_is_nvfp4 = (k_fmt == QuantFormat::nvfp4);
    constexpr int k_warps = 4;
    constexpr int k_tile_k = 64;
    constexpr int k_group_k = k_warps * k_tile_k;
    constexpr int k_group_bytes = k_is_nvfp4 ? (k_group_k / 2) : k_group_k;
    constexpr int k_chunks_per_row = k_group_bytes / 16;
    constexpr int k_iters_per_tile = k_is_nvfp4 ? 1 : 2;
    constexpr int k_rows_per_warp = 16 / k_warps;
    constexpr int k_act_stages = (k_m_tiles == 8) ? 1 : 2;
    constexpr int k_tile_rows = 16 * k_mw;
    constexpr int k_acc_tiles = k_mw * k_m_tiles;

    union SharedStorage {
        struct {
            uint8_t codes[2][k_tile_rows][k_group_bytes];
            __nv_bfloat16 acts[k_act_stages][k_warps][k_m_tiles * 8 * k_tile_k];
        } staging;
        float partial[k_acc_tiles][(k_warps - 1) * 32 * 4];
    };
    static_assert(sizeof(SharedStorage) <= 49152);
    __shared__ __align__(16) SharedStorage shared;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = SplitKOut ? static_cast<int>(blockIdx.y) : 0;
    const int split_k = SplitKOut ? static_cast<int>(gridDim.y) : 1;

    const int row0 = k_pair ? (bx * 8) : (bx * k_tile_rows);
    const int total_groups = cols / k_group_k;
    const int g_beg = SplitKOut ? ((total_groups * sk) / split_k) : 0;
    const int g_end = SplitKOut ? ((total_groups * (sk + 1)) / split_k) : total_groups;
    const int n_blks = k_is_nvfp4 ? (cols >> 4) : (cols >> 5);
    const int n_k128 = (cols + 127) >> 7;
    const int active_m_pad8 = (active_m + 7) & ~7;
    const uint64_t wpol = l2::policy<E>();
    const std::size_t row_bytes =
        k_is_nvfp4 ? (static_cast<std::size_t>(cols) >> 1) : static_cast<std::size_t>(cols);

    const uint8_t* loader_w[k_mw][k_iters_per_tile];
    bool loader_valid[k_mw][k_iters_per_tile];
#pragma unroll
    for (int it = 0; it < k_iters_per_tile; ++it) {
        const int item = lane + it * 32;
        const int lr = warp * k_rows_per_warp + (item / k_chunks_per_row);
#pragma unroll
        for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
            const bool is_up = k_pair && (lr >= 8);
            const int r = row0 + (k_pair ? (lr & 7) : (mw_i * 16 + lr));
            loader_valid[mw_i][it] = (r < rows);
            const int sr = loader_valid[mw_i][it] ? (row_map ? row_map[r] : r) : 0;
            loader_w[mw_i][it] = (is_up ? w1 : w0) + static_cast<std::size_t>(sr) * row_bytes;
        }
    }

    auto stage_codes = [&](int stage, int group_k0) {
        auto& code_sm = shared.staging.codes[stage];
        const std::size_t group_byte_off =
            k_is_nvfp4 ? (static_cast<std::size_t>(group_k0) >> 1)
                       : static_cast<std::size_t>(group_k0);
        const int chunk = lane & (k_chunks_per_row - 1);
#pragma unroll
        for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
#pragma unroll
            for (int it = 0; it < k_iters_per_tile; ++it) {
                const int lr = warp * k_rows_per_warp + ((lane + it * 32) / k_chunks_per_row);
                const int swz = chunk ^ (lr & 7);
                void* dst = &code_sm[mw_i * 16 + lr][swz * 16];
                const void* src = loader_w[mw_i][it] + group_byte_off + chunk * 16;
                if (loader_valid[mw_i][it]) {
                    l2::cp_async16<E>(dst, src, wpol);
                } else {
                    l2::cp_async16<E>(dst, src, 0, wpol);
                }
            }
        }
    };

    auto stage_acts = [&](int stage, int group_k0) {
        auto& act_sm = shared.staging.acts[stage];
        const int n_items = active_m_pad8 * (k_tile_k / 8);
        for (int item = lane; item < n_items; item += 32) {
            const int tok = item >> 3;
            const int k8 = item & 7;
            void* dst = &act_sm[warp][tok * k_tile_k + shared_col_swizzle_64(tok, k8 * 8)];
            const int src_tok = (tok < active_m) ? tok : 0;
            const void* src = x + static_cast<std::size_t>(src_tok) * cols + group_k0 +
                              warp * k_tile_k + k8 * 8;
            cp_async16(dst, src, (tok < active_m) ? 16 : 0);
        }
    };

    int r0_idx[k_mw];
    int r1_idx[k_mw];
    bool r0_ok[k_mw];
    bool r1_ok[k_mw];
#pragma unroll
    for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
        const int tile_row0 = k_pair ? row0 : (row0 + mw_i * 16);
        const int out_r0 = tile_row0 + gid;
        const int out_r1 = k_pair ? (tile_row0 + gid) : (tile_row0 + gid + 8);
        r0_ok[mw_i] = (out_r0 < rows);
        r1_ok[mw_i] = (out_r1 < rows);
        r0_idx[mw_i] = (r0_ok[mw_i] && row_map) ? row_map[out_r0] : out_r0;
        r1_idx[mw_i] = (r1_ok[mw_i] && row_map) ? row_map[out_r1] : out_r1;
    }
    const void* const sc0_base = s0;
    const void* const sc1_base = k_pair ? s1 : s0;

    const int b_row = lane & 7;
    const int b_k_off = ((lane >> 3) & 1) << 3;
    const int warp_k0 = warp * k_tile_k;
    float acc[k_mw][k_m_tiles][4] = {};

    auto load_nvfp4_scales = [&](int group_k0, uint32_t (&sc0_out)[k_mw],
                                 uint32_t (&sc1_out)[k_mw]) {
        const int blk0 = (group_k0 + warp_k0) >> 4;
#pragma unroll
        for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
            if (r0_ok[mw_i]) {
                const auto* sc = static_cast<const uint8_t*>(sc0_base) +
                                 static_cast<std::size_t>(r0_idx[mw_i]) * n_blks + blk0;
                sc0_out[mw_i] = l2::ld_stream_u32<E>(sc, wpol);
            } else {
                sc0_out[mw_i] = 0u;
            }
            if (r1_ok[mw_i]) {
                const auto* sc = static_cast<const uint8_t*>(sc1_base) +
                                 static_cast<std::size_t>(r1_idx[mw_i]) * n_blks + blk0;
                sc1_out[mw_i] = l2::ld_stream_u32<E>(sc, wpol);
            } else {
                sc1_out[mw_i] = 0u;
            }
        }
    };

    auto accum_scaled = [](float (&dst)[4], const float (&t)[4], float sa, float sb) {
        dst[0] = fmaf(t[0], sa, dst[0]);
        dst[1] = fmaf(t[1], sa, dst[1]);
        dst[2] = fmaf(t[2], sb, dst[2]);
        dst[3] = fmaf(t[3], sb, dst[3]);
    };
    auto multiply_group = [&](int code_stage, int act_stage, int group_k0,
                              const uint32_t (&sc0_pack)[k_mw],
                              const uint32_t (&sc1_pack)[k_mw]) {
        const auto& code_sm = shared.staging.codes[code_stage];
        const auto& act_sm = shared.staging.acts[act_stage];
        auto load_b_tile = [&](int mt, int k_step, uint32_t (&b)[2]) {
            const int tok = mt * 8 + b_row;
            ldmatrix_x2(b, &act_sm[warp][tok * k_tile_k +
                                         shared_col_swizzle_64(tok, k_step * 16 + b_k_off)]);
        };
        if constexpr (k_is_nvfp4) {
            const int warp_byte_k0 = warp * 32;
#pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                const int byte_base = warp_byte_k0 + k_step * 8;
                const int swz_off = (((byte_base >> 4) ^ (gid & 7)) * 16) + (byte_base & 15) + lid;
                uint32_t b_cache[k_mw == 2 ? k_m_tiles : 1][2];
                if constexpr (k_mw == 2) {
#pragma unroll
                    for (int mt = 0; mt < k_m_tiles; ++mt) {
                        if (mt * 8 < active_m) load_b_tile(mt, k_step, b_cache[mt]);
                    }
                }
#pragma unroll
                for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
                    const int sm_r0 = mw_i * 16 + gid;
                    const uint32_t packed =
                        static_cast<uint32_t>(code_sm[sm_r0][swz_off]) |
                        (static_cast<uint32_t>(code_sm[sm_r0][swz_off + 4]) << 8) |
                        (static_cast<uint32_t>(code_sm[sm_r0 + 8][swz_off]) << 16) |
                        (static_cast<uint32_t>(code_sm[sm_r0 + 8][swz_off + 4]) << 24);
                    uint32_t bf2[4];
                    nvfp4::bf16x2_from_e2m1x4(packed, bf2);
                    const uint32_t a[4] = {bf2[0], bf2[2], bf2[1], bf2[3]};
                    const float sa =
                        e4m3_scale_f32(static_cast<uint8_t>(sc0_pack[mw_i] >> (k_step * 8)));
                    const float sb =
                        e4m3_scale_f32(static_cast<uint8_t>(sc1_pack[mw_i] >> (k_step * 8)));
#pragma unroll
                    for (int mt = 0; mt < k_m_tiles; ++mt) {
                        if (mt * 8 < active_m) {
                            uint32_t b[2];
                            if constexpr (k_mw == 2) {
                                b[0] = b_cache[mt][0];
                                b[1] = b_cache[mt][1];
                            } else {
                                load_b_tile(mt, k_step, b);
                            }
                            float t_acc[4] = {};
                            mma_m16n8k16_bf16(t_acc, a, b[0], b[1]);
                            accum_scaled(acc[mw_i][mt], t_acc, sa, sb);
                        }
                    }
                }
            }
        } else {
            const int blk0 = (group_k0 + warp_k0) >> 5;
            auto load_pair = [&](int r, int c) -> uint32_t {
                const int off = (((warp_k0 + c) >> 4) ^ (r & 7)) * 16 + (c & 15);
                return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&code_sm[r][off]));
            };
#pragma unroll
            for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
                float s0_0 = 0.0f;
                float s0_1 = 0.0f;
                float s1_0 = 0.0f;
                float s1_1 = 0.0f;
                load_block_scale_pair<k_fmt>(sc0_base, r0_idx[mw_i], r0_ok[mw_i], n_blks, n_k128,
                                             blk0, s0_0, s0_1);
                load_block_scale_pair<k_fmt>(sc1_base, r1_idx[mw_i], r1_ok[mw_i], n_blks, n_k128,
                                             blk0, s1_0, s1_1);
                const int sm_r0 = mw_i * 16 + gid;
#pragma unroll
                for (int blk_i = 0; blk_i < 2; ++blk_i) {
                    float t_acc[k_m_tiles][4] = {};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int k_step = blk_i * 2 + sub;
                        const int code_col = k_step * 16 + lid * 2;
                        const uint32_t a[4] = {
                            fp8x::e4m3x2_to_bf16x2(load_pair(sm_r0, code_col)),
                            fp8x::e4m3x2_to_bf16x2(load_pair(sm_r0 + 8, code_col)),
                            fp8x::e4m3x2_to_bf16x2(load_pair(sm_r0, code_col + 8)),
                            fp8x::e4m3x2_to_bf16x2(load_pair(sm_r0 + 8, code_col + 8)),
                        };
#pragma unroll
                        for (int mt = 0; mt < k_m_tiles; ++mt) {
                            if (mt * 8 < active_m) {
                                uint32_t b[2];
                                load_b_tile(mt, k_step, b);
                                mma_m16n8k16_bf16(t_acc[mt], a, b[0], b[1]);
                            }
                        }
                    }
                    const float sa = (blk_i == 0) ? s0_0 : s0_1;
                    const float sb = (blk_i == 0) ? s1_0 : s1_1;
#pragma unroll
                    for (int mt = 0; mt < k_m_tiles; ++mt) {
                        if (mt * 8 < active_m) accum_scaled(acc[mw_i][mt], t_acc[mt], sa, sb);
                    }
                }
            }
        }
    };

    if (g_beg < g_end) stage_codes(0, g_beg * k_group_k);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    uint32_t sc0_cur[k_mw] = {};
    uint32_t sc1_cur[k_mw] = {};
    if (g_beg < g_end) {
        stage_acts(0, g_beg * k_group_k);
        cp_async_commit();
        if constexpr (k_is_nvfp4) load_nvfp4_scales(g_beg * k_group_k, sc0_cur, sc1_cur);
    }

    const int n_groups = g_end - g_beg;
#pragma unroll 1
    for (int gi = 0; gi < n_groups; ++gi) {
        cp_async_wait<0>();
        __syncthreads();
        const int cur_stage = gi & 1;
        const int cur_k0 = (g_beg + gi) * k_group_k;
        uint32_t sc0_next[k_mw] = {};
        uint32_t sc1_next[k_mw] = {};
        if constexpr (k_act_stages == 2) {
            if (gi + 1 < n_groups) {
                const int next_stage = cur_stage ^ 1;
                const int next_k0 = (g_beg + gi + 1) * k_group_k;
                stage_codes(next_stage, next_k0);
                stage_acts(next_stage, next_k0);
                cp_async_commit();
                if constexpr (k_is_nvfp4) load_nvfp4_scales(next_k0, sc0_next, sc1_next);
            }
            multiply_group(cur_stage, cur_stage, cur_k0, sc0_cur, sc1_cur);
        } else {
            if (gi + 1 < n_groups) {
                const int next_k0 = (g_beg + gi + 1) * k_group_k;
                stage_codes(cur_stage ^ 1, next_k0);
                if constexpr (k_is_nvfp4) load_nvfp4_scales(next_k0, sc0_next, sc1_next);
            }
            multiply_group(cur_stage, 0, cur_k0, sc0_cur, sc1_cur);
            if (gi + 1 < n_groups) {
                __syncwarp();
                stage_acts(0, (g_beg + gi + 1) * k_group_k);
                cp_async_commit();
            }
        }
        if constexpr (k_is_nvfp4) {
#pragma unroll
            for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
                sc0_cur[mw_i] = sc0_next[mw_i];
                sc1_cur[mw_i] = sc1_next[mw_i];
            }
        }
    }

    __syncthreads();
    if (warp != 0) {
#pragma unroll
        for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
#pragma unroll
            for (int mt = 0; mt < k_m_tiles; ++mt) {
                if (mt * 8 < active_m) {
                    *reinterpret_cast<float4*>(shared.partial[mw_i * k_m_tiles + mt] +
                                               ((warp - 1) * 32 + lane) * 4) = make_float4(
                        acc[mw_i][mt][0], acc[mw_i][mt][1], acc[mw_i][mt][2], acc[mw_i][mt][3]);
                }
            }
        }
    }
    __syncthreads();
    if (warp != 0) return;

    const std::size_t tile_floats =
        static_cast<std::size_t>(k_tile_rows) * static_cast<std::size_t>(active_m_pad8);
    float* const dst_tile =
        SplitKOut ? (split_partial + (static_cast<std::size_t>(bx) * split_k + sk) * tile_floats)
                  : nullptr;

#pragma unroll
    for (int mw_i = 0; mw_i < k_mw; ++mw_i) {
        const int out_r0 = (k_pair ? row0 : (row0 + mw_i * 16)) + gid;
        const int out_r1 = out_r0 + 8;
#pragma unroll
        for (int mt = 0; mt < k_m_tiles; ++mt) {
            if (mt * 8 >= active_m) continue;
            const float* partial = shared.partial[mw_i * k_m_tiles + mt];
            const float4 p1 = *reinterpret_cast<const float4*>(partial + lane * 4);
            const float4 p2 = *reinterpret_cast<const float4*>(partial + (32 + lane) * 4);
            const float4 p3 = *reinterpret_cast<const float4*>(partial + (64 + lane) * 4);
            float s0_v = (acc[mw_i][mt][0] + p1.x) + (p2.x + p3.x);
            float s1_v = (acc[mw_i][mt][1] + p1.y) + (p2.y + p3.y);
            float s2_v = (acc[mw_i][mt][2] + p1.z) + (p2.z + p3.z);
            float s3_v = (acc[mw_i][mt][3] + p1.w) + (p2.w + p3.w);
            if constexpr (k_is_nvfp4) {
                const float gs_hi = k_pair ? gs1 : gs0;
                s0_v *= gs0;
                s1_v *= gs0;
                s2_v *= gs_hi;
                s3_v *= gs_hi;
            }
            const int tok0 = mt * 8 + 2 * lid;
            if constexpr (SplitKOut) {
                const int r_base = mw_i * 16;
                dst_tile[static_cast<std::size_t>(tok0) * k_tile_rows + r_base + gid] = s0_v;
                dst_tile[static_cast<std::size_t>(tok0 + 1) * k_tile_rows + r_base + gid] = s1_v;
                dst_tile[static_cast<std::size_t>(tok0) * k_tile_rows + r_base + gid + 8] = s2_v;
                dst_tile[static_cast<std::size_t>(tok0 + 1) * k_tile_rows + r_base + gid + 8] =
                    s3_v;
            } else if constexpr (k_pair) {
                if (r0_ok[0]) {
                    if (tok0 < active_m) {
                        out_bf16[static_cast<std::size_t>(tok0) * rows + out_r0] =
                            swiglu_bf16_from_f32(s0_v, s2_v);
                    }
                    if (tok0 + 1 < active_m) {
                        out_bf16[static_cast<std::size_t>(tok0 + 1) * rows + out_r0] =
                            swiglu_bf16_from_f32(s1_v, s3_v);
                    }
                }
            } else {
                auto emit_tok = [&](int t, float v0, float v1) {
                    if (t >= active_m) return;
                    const std::size_t base = static_cast<std::size_t>(t) * rows;
                    if (r0_ok[mw_i]) store_mx_bf16(out_bf16, base + out_r0, v0, epi);
                    if (r1_ok[mw_i]) store_mx_bf16(out_bf16, base + out_r1, v1, epi);
                };
                emit_tok(tok0, s0_v, s2_v);
                emit_tok(tok0 + 1, s1_v, s3_v);
            }
        }
    }
}

template <bool k_pair, int k_mw>
__global__ void __launch_bounds__(128, 4)
mx_splitk_reduce_kernel(const float* __restrict__ split_partial, int split_k, int rows,
                        int active_m, __nv_bfloat16* __restrict__ out_bf16, DenseEpilogue epi) {
    static_assert(k_mw == 1 || (k_mw == 2 && !k_pair));
    constexpr int k_tile_rows = 16 * k_mw;
    const int bx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = k_pair ? (bx * 8) : (bx * k_tile_rows);
    const int m_pad8 = (active_m + 7) & ~7;
    const std::size_t tile_floats =
        static_cast<std::size_t>(k_tile_rows) * static_cast<std::size_t>(m_pad8);

    pdl_wait();
    pdl_launch_dependents();
    const float* const tile_base =
        split_partial + static_cast<std::size_t>(bx) * split_k * tile_floats;
    if constexpr (k_pair) {
        const int total_items = 8 * active_m;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int tok = idx >> 3;
            const int r_loc = idx & 7;
            const int r = row0 + r_loc;
            if (r >= rows) continue;
            const std::size_t g_off = static_cast<std::size_t>(tok) * 16u + r_loc;
            const std::size_t u_off = g_off + 8u;
            float gs = 0.0f;
            float us = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                const float* p = tile_base + static_cast<std::size_t>(sk) * tile_floats;
                gs += pdl_load_gpu_relaxed_f32(p + g_off);
                us += pdl_load_gpu_relaxed_f32(p + u_off);
            }
            out_bf16[static_cast<std::size_t>(tok) * rows + r] = swiglu_bf16_from_f32(gs, us);
        }
    } else {
        constexpr int k_row_shift = (k_mw == 2) ? 5 : 4;
        const int total_items = k_tile_rows * active_m;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int tok = idx >> k_row_shift;
            const int r_loc = idx & (k_tile_rows - 1);
            const int r = row0 + r_loc;
            if (r >= rows) continue;
            const std::size_t off = static_cast<std::size_t>(tok) * k_tile_rows + r_loc;
            const float* const p0 = tile_base + off;
            float sum = 0.0f;
            if (split_k == 2) {
                sum = pdl_load_gpu_relaxed_f32(p0) + pdl_load_gpu_relaxed_f32(p0 + tile_floats);
            } else {
#pragma unroll 4
                for (int sk = 0; sk < split_k; ++sk) {
                    sum += pdl_load_gpu_relaxed_f32(p0 + static_cast<std::size_t>(sk) * tile_floats);
                }
            }
            store_mx_bf16(out_bf16, static_cast<std::size_t>(tok) * rows + r, sum, epi);
        }
    }
}

__device__ __forceinline__ uint32_t shfl_e4m3_bf16x2(uint2 u, int src_lane, int gth) {
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, u.x, src_lane);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, u.y, src_lane);
    return fp8x::e4m3x2_to_bf16x2(select_u16_from_u2(lo, hi, gth));
}

template <QuantFormat k_fmt, l2::Evict E>
__device__ __forceinline__ void mma_mx_block32(const void* w_data, const void* w_scales, int rows,
                                               int cols, int n_blks, int r0, int r1, int blk,
                                               int gid, int gth, bool has_hi, uint32_t b_lo0,
                                               uint32_t b_lo1, uint32_t b_hi0, uint32_t b_hi1,
                                               float (&acc)[4]) {
    const uint64_t pol = l2::policy<E>();
    const std::size_t k_base = static_cast<std::size_t>(blk) * 32u;
    if constexpr (k_fmt == QuantFormat::bf16) {
        const auto* w_u32 = static_cast<const uint32_t*>(w_data);
        const std::size_t stride_u32 = static_cast<std::size_t>(cols) >> 1;
        uint32_t a_lo[4] = {0u, 0u, 0u, 0u};
        uint32_t a_hi[4] = {0u, 0u, 0u, 0u};
        if (r0 < rows) {
            const uint32_t* p0 = w_u32 + static_cast<std::size_t>(r0) * stride_u32 + (k_base >> 1);
            a_lo[0] = l2::ld_stream_u32<E>(p0 + gth, pol);
            a_lo[2] = l2::ld_stream_u32<E>(p0 + 4 + gth, pol);
            if (has_hi) {
                a_hi[0] = l2::ld_stream_u32<E>(p0 + 8 + gth, pol);
                a_hi[2] = l2::ld_stream_u32<E>(p0 + 12 + gth, pol);
            }
        }
        if (r1 < rows) {
            const uint32_t* p1 = w_u32 + static_cast<std::size_t>(r1) * stride_u32 + (k_base >> 1);
            a_lo[1] = l2::ld_stream_u32<E>(p1 + gth, pol);
            a_lo[3] = l2::ld_stream_u32<E>(p1 + 4 + gth, pol);
            if (has_hi) {
                a_hi[1] = l2::ld_stream_u32<E>(p1 + 8 + gth, pol);
                a_hi[3] = l2::ld_stream_u32<E>(p1 + 12 + gth, pol);
            }
        }
        mma_m16n8k16_bf16(acc, a_lo, b_lo0, b_lo1);
        if (has_hi) mma_m16n8k16_bf16(acc, a_hi, b_hi0, b_hi1);
    } else if constexpr (k_fmt == QuantFormat::nvfp4) {
        const auto* w_u32 = static_cast<const uint32_t*>(w_data);
        const std::size_t stride_u32 = static_cast<std::size_t>(cols) >> 3;
        const bool load_lane = has_hi || (gth < 2);
        uint32_t u0 = 0u;
        uint32_t u1 = 0u;
        if (load_lane) {
            const std::size_t col_u32 = static_cast<std::size_t>(blk) * 4u + gth;
            if (r0 < rows) {
                u0 = l2::ld_stream_u32<E>(w_u32 + static_cast<std::size_t>(r0) * stride_u32 + col_u32,
                                          pol);
            }
            if (r1 < rows) {
                u1 = l2::ld_stream_u32<E>(w_u32 + static_cast<std::size_t>(r1) * stride_u32 + col_u32,
                                          pol);
            }
        }
        const int base_lane = gid << 2;
        const uint32_t shift = static_cast<uint32_t>(gth) * 8u;
        const int n_sc = cols >> 4;
        auto mma_nvfp4_half = [&](int lane_off, int sc_blk, uint32_t b0, uint32_t b1) {
            const uint32_t w00 = __shfl_sync(0xFFFFFFFFu, u0, base_lane + lane_off);
            const uint32_t w01 = __shfl_sync(0xFFFFFFFFu, u0, base_lane + lane_off + 1);
            const uint32_t w10 = __shfl_sync(0xFFFFFFFFu, u1, base_lane + lane_off);
            const uint32_t w11 = __shfl_sync(0xFFFFFFFFu, u1, base_lane + lane_off + 1);
            const uint32_t packed = ((w00 >> shift) & 0xFFu) | (((w01 >> shift) & 0xFFu) << 8) |
                                    (((w10 >> shift) & 0xFFu) << 16) |
                                    (((w11 >> shift) & 0xFFu) << 24);
            uint32_t bf2[4];
            nvfp4::bf16x2_from_e2m1x4(packed, bf2);
            const uint32_t a[4] = {bf2[0], bf2[2], bf2[1], bf2[3]};
            float t_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_m16n8k16_bf16(t_acc, a, b0, b1);
            const float s0 = load_block_scale<k_fmt>(w_scales, r0, rows, n_sc, 0, sc_blk);
            const float s1 = load_block_scale<k_fmt>(w_scales, r1, rows, n_sc, 0, sc_blk);
            acc[0] = fmaf(t_acc[0], s0, acc[0]);
            acc[1] = fmaf(t_acc[1], s0, acc[1]);
            acc[2] = fmaf(t_acc[2], s1, acc[2]);
            acc[3] = fmaf(t_acc[3], s1, acc[3]);
        };
        mma_nvfp4_half(0, blk * 2, b_lo0, b_lo1);
        if (has_hi) mma_nvfp4_half(2, blk * 2 + 1, b_hi0, b_hi1);
    } else {
        const auto* w_u8 = static_cast<const uint8_t*>(w_data);
        const bool load_lane = has_hi || (gth < 2);
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (load_lane) {
            const std::size_t col_off = k_base + static_cast<std::size_t>(gth) * 8u;
            if (r0 < rows) {
                const auto* p0 = reinterpret_cast<const uint2*>(
                    w_u8 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols) + col_off);
                u0 = l2::ld_stream_u2_256b<E>(p0, pol);
            }
            if (r1 < rows) {
                const auto* p1 = reinterpret_cast<const uint2*>(
                    w_u8 + static_cast<std::size_t>(r1) * static_cast<std::size_t>(cols) + col_off);
                u1 = l2::ld_stream_u2_256b<E>(p1, pol);
            }
        }
        const int base_lane = gid << 2;
        uint32_t a_lo[4] = {
            shfl_e4m3_bf16x2(u0, base_lane + 0, gth),
            shfl_e4m3_bf16x2(u1, base_lane + 0, gth),
            shfl_e4m3_bf16x2(u0, base_lane + 1, gth),
            shfl_e4m3_bf16x2(u1, base_lane + 1, gth),
        };
        float t_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k16_bf16(t_acc, a_lo, b_lo0, b_lo1);
        if (has_hi) {
            uint32_t a_hi[4] = {
                shfl_e4m3_bf16x2(u0, base_lane + 2, gth),
                shfl_e4m3_bf16x2(u1, base_lane + 2, gth),
                shfl_e4m3_bf16x2(u0, base_lane + 3, gth),
                shfl_e4m3_bf16x2(u1, base_lane + 3, gth),
            };
            mma_m16n8k16_bf16(t_acc, a_hi, b_hi0, b_hi1);
        }
        const int n_k128 = (cols + 127) >> 7;
        const float s0 = load_block_scale<k_fmt>(w_scales, r0, rows, n_blks, n_k128, blk);
        const float s1 = load_block_scale<k_fmt>(w_scales, r1, rows, n_blks, n_k128, blk);
        acc[0] = fmaf(t_acc[0], s0, acc[0]);
        acc[1] = fmaf(t_acc[1], s0, acc[1]);
        acc[2] = fmaf(t_acc[2], s1, acc[2]);
        acc[3] = fmaf(t_acc[3], s1, acc[3]);
    }
}

__device__ __forceinline__ void load_x_block32(const uint32_t* x_u32, int m, int cols, int blk,
                                               int gid, int gth, bool has_hi, uint32_t (&b_lo)[2],
                                               uint32_t (&b_hi)[2]) {
    if (gid < m) {
        const std::size_t stride_u32 = static_cast<std::size_t>(cols) >> 1;
        const uint32_t* xr = x_u32 + static_cast<std::size_t>(gid) * stride_u32 +
                             static_cast<std::size_t>(blk) * 16u;
        b_lo[0] = pdl_load_gpu_relaxed_u32(xr + gth);
        b_lo[1] = pdl_load_gpu_relaxed_u32(xr + 4 + gth);
        b_hi[0] = has_hi ? pdl_load_gpu_relaxed_u32(xr + 8 + gth) : 0u;
        b_hi[1] = has_hi ? pdl_load_gpu_relaxed_u32(xr + 12 + gth) : 0u;
    } else {
        b_lo[0] = b_lo[1] = b_hi[0] = b_hi[1] = 0u;
    }
}

__device__ __forceinline__ float reduce_4chain(const float (&s_red)[4][16][8], int r_loc,
                                               int col_m) {
    const float v0 = s_red[0][r_loc][col_m];
    const float v1 = s_red[1][r_loc][col_m];
    const float v2 = s_red[2][r_loc][col_m];
    const float v3 = s_red[3][r_loc][col_m];
    return __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
}

template <QuantFormat k_fmt, int k_wpb, l2::Evict E>
__global__ void __launch_bounds__(k_wpb * 32)
mx_decode_bf16_kernel(const uint32_t* __restrict__ x_u32, int m, const void* __restrict__ w_data,
                      const void* __restrict__ w_scales, float gs, int rows, int cols,
                      __nv_bfloat16* __restrict__ out_bf16, DenseEpilogue epi) {
    constexpr int k_tiles = k_wpb / 4;
    __shared__ float s_red[k_tiles][4][16][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_in_cta = warp >> 2;
    const int kw = warp & 3;
    const int row0 = (static_cast<int>(blockIdx.x) * k_tiles + tile_in_cta) * 16;

    pdl_wait();

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
    const int n_blks = (cols + 31) >> 5;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row0 < rows) {
#pragma unroll 1
        for (int blk = kw; blk < n_blks; blk += 4) {
            const bool has_hi = (blk * 32 + 16) < cols;
            uint32_t b_lo[2];
            uint32_t b_hi[2];
            load_x_block32(x_u32, m, cols, blk, gid, gth, has_hi, b_lo, b_hi);
            mma_mx_block32<k_fmt, E>(w_data, w_scales, rows, cols, n_blks, r0, r1, blk, gid, gth,
                                     has_hi, b_lo[0], b_lo[1], b_hi[0], b_hi[1], acc);
        }
    }

    const int c0 = 2 * gth;
    const int c1 = c0 + 1;
    s_red[tile_in_cta][kw][gid][c0] = acc[0];
    s_red[tile_in_cta][kw][gid][c1] = acc[1];
    s_red[tile_in_cta][kw][gid + 8][c0] = acc[2];
    s_red[tile_in_cta][kw][gid + 8][c1] = acc[3];
    __syncthreads();

    if (kw == 0 && row0 < rows) {
        auto emit = [&](int r_loc, int row_idx, int col_m) {
            float v = reduce_4chain(s_red[tile_in_cta], r_loc, col_m);
            if constexpr (k_fmt == QuantFormat::nvfp4) v *= gs;
            store_mx_bf16(out_bf16,
                          static_cast<std::size_t>(col_m) * static_cast<std::size_t>(rows) +
                              row_idx,
                          v, epi);
        };
        if (r0 < rows) {
            if (c0 < m) emit(gid, r0, c0);
            if (c1 < m) emit(gid, r0, c1);
        }
        if (r1 < rows) {
            if (c0 < m) emit(gid + 8, r1, c0);
            if (c1 < m) emit(gid + 8, r1, c1);
        }
    }
    pdl_trigger();
}

template <QuantFormat k_fmt, int k_wpb, l2::Evict E>
__global__ void __launch_bounds__(k_wpb * 32)
mx_decode_gate_up_bf16_kernel(const uint32_t* __restrict__ x_u32, int m,
                              const void* __restrict__ wg_data, const void* __restrict__ wg_scales,
                              float gs_g, const void* __restrict__ wu_data,
                              const void* __restrict__ wu_scales, float gs_u, int rows, int cols,
                              __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_tiles = k_wpb / 4;
    __shared__ float s_gate[k_tiles][4][16][8];
    __shared__ float s_up[k_tiles][4][16][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_in_cta = warp >> 2;
    const int kw = warp & 3;
    const int row0 = (static_cast<int>(blockIdx.x) * k_tiles + tile_in_cta) * 16;

    pdl_wait();

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
    const int n_blks = (cols + 31) >> 5;

    const int c0 = 2 * gth;
    const int c1 = c0 + 1;
    {
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row0 < rows) {
#pragma unroll 1
            for (int blk = kw; blk < n_blks; blk += 4) {
                const bool has_hi = (blk * 32 + 16) < cols;
                uint32_t b_lo[2];
                uint32_t b_hi[2];
                load_x_block32(x_u32, m, cols, blk, gid, gth, has_hi, b_lo, b_hi);
                mma_mx_block32<k_fmt, E>(wg_data, wg_scales, rows, cols, n_blks, r0, r1, blk, gid,
                                         gth, has_hi, b_lo[0], b_lo[1], b_hi[0], b_hi[1], acc_g);
            }
        }
        s_gate[tile_in_cta][kw][gid][c0] = acc_g[0];
        s_gate[tile_in_cta][kw][gid][c1] = acc_g[1];
        s_gate[tile_in_cta][kw][gid + 8][c0] = acc_g[2];
        s_gate[tile_in_cta][kw][gid + 8][c1] = acc_g[3];
    }
    {
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row0 < rows) {
#pragma unroll 1
            for (int blk = kw; blk < n_blks; blk += 4) {
                const bool has_hi = (blk * 32 + 16) < cols;
                uint32_t b_lo[2];
                uint32_t b_hi[2];
                load_x_block32(x_u32, m, cols, blk, gid, gth, has_hi, b_lo, b_hi);
                mma_mx_block32<k_fmt, E>(wu_data, wu_scales, rows, cols, n_blks, r0, r1, blk, gid,
                                         gth, has_hi, b_lo[0], b_lo[1], b_hi[0], b_hi[1], acc_u);
            }
        }
        s_up[tile_in_cta][kw][gid][c0] = acc_u[0];
        s_up[tile_in_cta][kw][gid][c1] = acc_u[1];
        s_up[tile_in_cta][kw][gid + 8][c0] = acc_u[2];
        s_up[tile_in_cta][kw][gid + 8][c1] = acc_u[3];
    }
    __syncthreads();

    if (kw == 0 && row0 < rows) {
        auto emit = [&](int r_loc, int row_idx, int col_m) {
            float gv = reduce_4chain(s_gate[tile_in_cta], r_loc, col_m);
            float uv = reduce_4chain(s_up[tile_in_cta], r_loc, col_m);
            if constexpr (k_fmt == QuantFormat::nvfp4) {
                gv *= gs_g;
                uv *= gs_u;
            }
            out_bf16[static_cast<std::size_t>(col_m) * static_cast<std::size_t>(rows) + row_idx] =
                swiglu_bf16_from_f32(gv, uv);
        };
        if (r0 < rows) {
            if (c0 < m) emit(gid, r0, c0);
            if (c1 < m) emit(gid, r0, c1);
        }
        if (r1 < rows) {
            if (c0 < m) emit(gid + 8, r1, c0);
            if (c1 < m) emit(gid + 8, r1, c1);
        }
    }
    pdl_trigger();
}

int pick_mx_wpb(int rows, int sms) noexcept {
    const int n_tiles16 = (rows + 15) >> 4;
    const int sm_count = sms > 0 ? sms : 1;
    if (n_tiles16 >= sm_count * 8) return 32;
    if (n_tiles16 >= sm_count * 4 && n_tiles16 >= 48) return 16;
    return 8;
}

struct MxKsplitPlan {
    int m_tiles = 1;
    int mw = 1;
    int row_ctas = 0;
    int split_k = 1;
};

struct MxMmaPlan {
    MxMmaPath path = MxMmaPath::none;
    MxKsplitPlan ksplit{};
};

int pick_mx_m_tiles(int m) noexcept {
    if (m <= 8) return 1;
    if (m <= 16) return 2;
    if (m <= 32) return 4;
    return 8;
}

int pick_mx_split_k(int row_ctas, int cols, int sms) noexcept {
    if (row_ctas <= 0 || cols < 512 || (cols % 256) != 0) return 1;
    const int sm_count = (sms > 0) ? sms : 128;
    if (row_ctas >= sm_count * 4) return 1;
    const int total_groups = cols >> 8;
    const int max_sk = (row_ctas >= sm_count)
                           ? std::min(total_groups / 8, 4)
                           : std::min({total_groups / 2, (sm_count * 2) / row_ctas, 16});
    int best_sk = 1;
    int best_cost = ((row_ctas + sm_count - 1) / sm_count) * total_groups;
    for (int sk = 2; sk <= max_sk; ++sk) {
        const int waves = (row_ctas * sk + sm_count - 1) / sm_count;
        const int g_per_sk = (total_groups + sk - 1) / sk;
        const int cost = waves * g_per_sk;
        if (cost * 100 < best_cost * 90) {
            best_cost = cost;
            best_sk = sk;
        }
    }
    return best_sk;
}

MxKsplitPlan plan_mx_ksplit(int rows, int cols, int m, int sms, bool pair_rows) noexcept {
    MxKsplitPlan out{};
    if (rows <= 0 || cols <= 0 || m <= 0 || m > k_mx_mma_max_m) return out;
    out.m_tiles = pick_mx_m_tiles(m);
    out.mw = (out.m_tiles <= 2 && !pair_rows && rows >= 32) ? 2 : 1;
    const int sm_count = (sms > 0) ? sms : 128;
    if (out.mw == 2) {
        const int ctas_mw2 = (rows + 31) >> 5;
        if (ctas_mw2 * 2 < sm_count * 3 && pick_mx_split_k(ctas_mw2, cols, sms) == 1) {
            out.mw = 1;
        }
    }
    const int row_tile_rows = pair_rows ? 8 : (16 * out.mw);
    out.row_ctas = (rows + row_tile_rows - 1) / row_tile_rows;
    out.split_k = pick_mx_split_k(out.row_ctas, cols, sms);
    return out;
}

std::size_t mx_splitk_partial_bytes(int row_ctas, int sk, int mw, int m) noexcept {
    const int m_pad8 = math::align_up(m, 8);
    const std::size_t tile_floats =
        static_cast<std::size_t>(16 * mw) * static_cast<std::size_t>(m_pad8);
    const std::size_t floats =
        static_cast<std::size_t>(row_ctas) * static_cast<std::size_t>(sk) * tile_floats;
    return math::align_up(floats * sizeof(float), std::size_t{256});
}

bool use_mx_narrow_path(QuantFormat fmt, int rows, int cols, int m, int sms) noexcept {
    if (m < 2 || m > 4 || cols < 256 || (cols % 256) != 0) return false;
    const int row_tiles16 = (rows + 15) >> 4;
    const int target = (sms > 0) ? sms : 128;
    if (fmt == QuantFormat::nvfp4) {
        return row_tiles16 < target && m <= 3;
    }
    return row_tiles16 <= target;
}

MxMmaPlan plan_mx_mma(const weights::Dense& w, int m, const gpu::Facts& facts,
                      const gpu::Paths& paths, bool pair_rows,
                      const weights::Dense* w_up = nullptr,
                      bool x_aligned16 = true) noexcept {
    MxMmaPlan plan{};
    if (facts.cc() < 80 || m <= 0 || m > k_mx_mma_max_m) return plan;
    if (!is_mx_decode_format(w.format)) return plan;
    if (w.layout != DenseLayout::row_major || w.data == nullptr) {
        return plan;
    }
    if (w.row_map != nullptr && (pair_rows || w.format == QuantFormat::bf16)) {
        return plan;
    }
    if (w.rows <= 0 || w.cols <= 0 || (w.cols & 15) != 0) return plan;
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 7u) != 0u) return plan;
    if (w.format == QuantFormat::bf16) {
        if (paths.dense_m1 != gpu::DenseM1Path::tensor_core || m > k_max_decode_m) return plan;
        plan.path = MxMmaPath::fallback_m8;
        return plan;
    }
    if (paths.dense_m1 == gpu::DenseM1Path::cuda_core) return plan;
    if (w.scales == nullptr) return plan;
    if (w.format == QuantFormat::mxfp8 && (w.cols & 31) != 0) return plan;

    const bool fast_ok =
        x_aligned16 && can_fast_mx_weight(w) && (w_up == nullptr || can_fast_mx_weight(*w_up));
    if (!fast_ok) {
        if (w.row_map == nullptr && m <= k_max_decode_m) plan.path = MxMmaPath::fallback_m8;
        return plan;
    }
    if (w.row_map != nullptr) {
        plan.path = MxMmaPath::ksplit_mma;
        plan.ksplit = plan_mx_ksplit(w.rows, w.cols, m, facts.sms, false);
        if (m == 1) plan.ksplit.split_k = 1;
        return plan;
    }
    if (m == 1) {
        plan.path = MxMmaPath::gemv_m1;
        return plan;
    }
    if (use_mx_narrow_path(w.format, w.rows, w.cols, m, facts.sms)) {
        plan.path = MxMmaPath::narrow;
        return plan;
    }
    plan.path = MxMmaPath::ksplit_mma;
    plan.ksplit = plan_mx_ksplit(w.rows, w.cols, m, facts.sms, pair_rows);
    return plan;
}

template <QuantFormat k_fmt, int RowWarps, int RowsPerWarp, int ValuesPerLane, int KSplit,
          l2::Evict E, bool k_pair>
void launch_mx_m1_cfg(const __nv_bfloat16* x, const uint8_t* w0, const void* s0, float gs0,
                      const uint8_t* w1, const void* s1, float gs1, int rows, int cols,
                      __nv_bfloat16* out_bf16, DenseEpilogue epi, bool use_pdl,
                      cudaStream_t stream) {
    constexpr int k_rows_per_cta = RowWarps * RowsPerWarp;
    const dim3 grid(static_cast<unsigned>((rows + k_rows_per_cta - 1) / k_rows_per_cta));
    CUDA_CHECK(pdl_launch(mx_gemv_m1_kernel<k_fmt, RowWarps, RowsPerWarp, ValuesPerLane, KSplit, E,
                                            k_pair>,
                          grid, dim3(RowWarps * KSplit * 32), 0, stream, use_pdl, x, w0, s0, gs0,
                          w1, s1, gs1, rows, cols, out_bf16, 0u, epi));
}

template <QuantFormat k_fmt, int ValuesPerLane, l2::Evict E, bool k_pair>
void launch_mx_m1_vals(const __nv_bfloat16* x, const uint8_t* w0, const void* s0, float gs0,
                       const uint8_t* w1, const void* s1, float gs1, int rows, int cols,
                       __nv_bfloat16* out_bf16, DenseEpilogue epi, bool use_pdl,
                       cudaStream_t stream) {
    const int total_phases = cols / (32 * ValuesPerLane);
    if (rows <= 512 && (total_phases % 8) == 0) {
        launch_mx_m1_cfg<k_fmt, 1, 1, ValuesPerLane, 8, E, k_pair>(
            x, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
        return;
    }
    if (rows <= 512 && (total_phases % 4) == 0) {
        launch_mx_m1_cfg<k_fmt, 1, 1, ValuesPerLane, 4, E, k_pair>(
            x, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
        return;
    }
    constexpr int k_rpw = k_pair ? 1 : 2;
    if (rows <= 2048 && (total_phases % 2) == 0) {
        launch_mx_m1_cfg<k_fmt, 2, k_rpw, ValuesPerLane, 2, E, k_pair>(
            x, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
        return;
    }
    if (rows <= 2048) {
        launch_mx_m1_cfg<k_fmt, 4, 1, ValuesPerLane, 1, E, k_pair>(
            x, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
        return;
    }
    launch_mx_m1_cfg<k_fmt, 4, k_rpw, ValuesPerLane, 1, E, k_pair>(
        x, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
}

template <QuantFormat k_fmt, int RowWarps, int ValuesPerLane, int KSplit, l2::Evict E, bool k_pair>
void launch_mx_narrow_cfg(const __nv_bfloat16* x, int m, const uint8_t* w0, const void* s0,
                          float gs0, const uint8_t* w1, const void* s1, float gs1, int rows,
                          int cols, __nv_bfloat16* out_bf16, DenseEpilogue epi, bool use_pdl,
                          cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((rows + RowWarps - 1) / RowWarps));
    CUDA_CHECK(pdl_launch(
        mx_gemv_narrow_kernel<k_fmt, RowWarps, ValuesPerLane, KSplit, E, k_pair>, grid, dim3(128),
        0, stream, use_pdl, x, m, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, 0u, epi));
}

template <QuantFormat k_fmt, int ValuesPerLane, l2::Evict E, bool k_pair>
void launch_mx_narrow_vals(const __nv_bfloat16* x, int m, const uint8_t* w0, const void* s0,
                           float gs0, const uint8_t* w1, const void* s1, float gs1, int rows,
                           int cols, __nv_bfloat16* out_bf16, DenseEpilogue epi, int sms,
                           bool use_pdl, cudaStream_t stream) {
    const int total_phases = cols / (32 * ValuesPerLane);
    const int target = (sms > 0) ? (sms * 2) : 256;
    if (rows <= target * 2 && (total_phases % 4) == 0) {
        launch_mx_narrow_cfg<k_fmt, 1, ValuesPerLane, 4, E, k_pair>(
            x, m, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
        return;
    }
    if (rows <= target * 4 && (total_phases % 2) == 0) {
        launch_mx_narrow_cfg<k_fmt, 2, ValuesPerLane, 2, E, k_pair>(
            x, m, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
        return;
    }
    launch_mx_narrow_cfg<k_fmt, 4, ValuesPerLane, 1, E, k_pair>(
        x, m, w0, s0, gs0, w1, s1, gs1, rows, cols, out_bf16, epi, use_pdl, stream);
}

struct MxLaunchArgs {
    const void* x_bf16 = nullptr;
    int m = 0;
    const weights::Dense* w0 = nullptr;
    const weights::Dense* w1 = nullptr;
    __nv_bfloat16* out = nullptr;
    MxMmaWorkspace ws{};
    MxMmaPlan plan{};
    DenseEpilogue epi{};
    int sms = 0;
    bool use_pdl = false;
    cudaStream_t stream = nullptr;
};

template <QuantFormat k_fmt, l2::Evict E, bool k_pair, int k_m_tiles, int k_mw>
void launch_mx_ksplit_cfg(const MxLaunchArgs& a) {
    const auto* x = static_cast<const __nv_bfloat16*>(a.x_bf16);
    const auto* w0 = static_cast<const uint8_t*>(a.w0->data);
    const auto* w1 = a.w1 ? static_cast<const uint8_t*>(a.w1->data) : nullptr;
    const void* s1 = a.w1 ? a.w1->scales : nullptr;
    const float gs1 = a.w1 ? a.w1->global_scale : 1.0f;
    const MxKsplitPlan& ks = a.plan.ksplit;
    int sk = (a.ws.scratch != nullptr) ? ks.split_k : 1;
    if (sk > 1 && a.ws.scratch_bytes < mx_splitk_partial_bytes(ks.row_ctas, sk, k_mw, a.m)) {
        perf::state().note("mx_mma_splitk_ws_small",
                           "mx_mma split-K workspace smaller than required; using sk=1");
        sk = 1;
    }
    if (sk > 1) {
        auto* partial = static_cast<float*>(a.ws.scratch);
        const dim3 grid(static_cast<unsigned>(ks.row_ctas), static_cast<unsigned>(sk), 1u);
        CUDA_CHECK(pdl_launch(mx_ksplit_mma_kernel<k_fmt, E, k_pair, true, k_m_tiles, k_mw>, grid,
                              dim3(128), 0, a.stream, a.use_pdl, x, a.m, w0, a.w0->scales,
                              a.w0->global_scale, w1, s1, gs1, a.w0->row_map, a.w0->rows,
                              a.w0->cols, partial, a.out, 0u, a.epi));
        CUDA_CHECK(pdl_launch(mx_splitk_reduce_kernel<k_pair, k_mw>,
                              dim3(static_cast<unsigned>(ks.row_ctas)), dim3(128), 0, a.stream,
                              a.use_pdl, partial, sk, a.w0->rows, a.m, a.out, a.epi));
        return;
    }
    CUDA_CHECK(pdl_launch(mx_ksplit_mma_kernel<k_fmt, E, k_pair, false, k_m_tiles, k_mw>,
                          dim3(static_cast<unsigned>(ks.row_ctas)), dim3(128), 0, a.stream,
                          a.use_pdl, x, a.m, w0, a.w0->scales, a.w0->global_scale, w1, s1, gs1,
                          a.w0->row_map, a.w0->rows, a.w0->cols, static_cast<float*>(nullptr),
                          a.out, 0u, a.epi));
}

template <QuantFormat k_fmt, l2::Evict E, bool k_pair>
void launch_mx_ksplit(const MxLaunchArgs& a) {
    const MxKsplitPlan& ks = a.plan.ksplit;
    if constexpr (!k_pair) {
        if (ks.mw == 2) {
            if (ks.m_tiles == 1) launch_mx_ksplit_cfg<k_fmt, E, false, 1, 2>(a);
            else launch_mx_ksplit_cfg<k_fmt, E, false, 2, 2>(a);
            return;
        }
    }
    switch (ks.m_tiles) {
        case 1: launch_mx_ksplit_cfg<k_fmt, E, k_pair, 1, 1>(a); return;
        case 2: launch_mx_ksplit_cfg<k_fmt, E, k_pair, 2, 1>(a); return;
        case 4: launch_mx_ksplit_cfg<k_fmt, E, k_pair, 4, 1>(a); return;
        case 8: launch_mx_ksplit_cfg<k_fmt, E, k_pair, 8, 1>(a); return;
        default: SEPPIA_CHECK(false, "dense::mx_mma: invalid m_tiles");
    }
}

template <QuantFormat k_fmt, l2::Evict E>
void launch_mx_single(const uint32_t* x_u32, int m, const weights::Dense& w,
                      __nv_bfloat16* out_bf16, DenseEpilogue epi, int wpb, bool use_pdl,
                      cudaStream_t stream) {
    const int n_tiles16 = (w.rows + 15) >> 4;
    if (wpb == 32) {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 7) >> 3);
        CUDA_CHECK(pdl_launch(mx_decode_bf16_kernel<k_fmt, 32, E>, dim3(grid), dim3(1024), 0,
                              stream, use_pdl, x_u32, m, w.data, w.scales, w.global_scale, w.rows,
                              w.cols, out_bf16, epi));
    } else if (wpb == 16) {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 3) >> 2);
        CUDA_CHECK(pdl_launch(mx_decode_bf16_kernel<k_fmt, 16, E>, dim3(grid), dim3(512), 0, stream,
                              use_pdl, x_u32, m, w.data, w.scales, w.global_scale, w.rows, w.cols,
                              out_bf16, epi));
    } else {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 1) >> 1);
        CUDA_CHECK(pdl_launch(mx_decode_bf16_kernel<k_fmt, 8, E>, dim3(grid), dim3(256), 0, stream,
                              use_pdl, x_u32, m, w.data, w.scales, w.global_scale, w.rows, w.cols,
                              out_bf16, epi));
    }
}

template <QuantFormat k_fmt, l2::Evict E>
void launch_mx_pair(const uint32_t* x_u32, int m, const weights::Dense& w_gate,
                    const weights::Dense& w_up, __nv_bfloat16* out_bf16, int wpb, bool use_pdl,
                    cudaStream_t stream) {
    const int n_tiles16 = (w_gate.rows + 15) >> 4;
    if (wpb == 32) {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 7) >> 3);
        CUDA_CHECK(pdl_launch(mx_decode_gate_up_bf16_kernel<k_fmt, 32, E>, dim3(grid), dim3(1024),
                              0, stream, use_pdl, x_u32, m, w_gate.data, w_gate.scales,
                              w_gate.global_scale, w_up.data, w_up.scales, w_up.global_scale,
                              w_gate.rows, w_gate.cols, out_bf16));
    } else if (wpb == 16) {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 3) >> 2);
        CUDA_CHECK(pdl_launch(mx_decode_gate_up_bf16_kernel<k_fmt, 16, E>, dim3(grid), dim3(512), 0,
                              stream, use_pdl, x_u32, m, w_gate.data, w_gate.scales,
                              w_gate.global_scale, w_up.data, w_up.scales, w_up.global_scale,
                              w_gate.rows, w_gate.cols, out_bf16));
    } else {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 1) >> 1);
        CUDA_CHECK(pdl_launch(mx_decode_gate_up_bf16_kernel<k_fmt, 8, E>, dim3(grid), dim3(256), 0,
                              stream, use_pdl, x_u32, m, w_gate.data, w_gate.scales,
                              w_gate.global_scale, w_up.data, w_up.scales, w_up.global_scale,
                              w_gate.rows, w_gate.cols, out_bf16));
    }
}

template <QuantFormat k_fmt, bool k_pair, l2::Evict E>
void dispatch_mx_evict_impl(const MxLaunchArgs& a) {
    const weights::Dense& w0 = *a.w0;
    const auto* x_bf = static_cast<const __nv_bfloat16*>(a.x_bf16);
    const auto* w0_u8 = static_cast<const uint8_t*>(w0.data);
    const auto* w1_u8 = a.w1 ? static_cast<const uint8_t*>(a.w1->data) : nullptr;
    const void* s1_ptr = a.w1 ? a.w1->scales : nullptr;
    const float gs1 = a.w1 ? a.w1->global_scale : 1.0f;

    switch (a.plan.path) {
        case MxMmaPath::gemv_m1:
            if constexpr (k_fmt != QuantFormat::bf16) {
                if ((w0.cols % 512) == 0) {
                    launch_mx_m1_vals<k_fmt, 16, E, k_pair>(x_bf, w0_u8, w0.scales, w0.global_scale,
                        w1_u8, s1_ptr, gs1, w0.rows, w0.cols, a.out, a.epi, a.use_pdl, a.stream);
                } else {
                    launch_mx_m1_vals<k_fmt, 8, E, k_pair>(x_bf, w0_u8, w0.scales, w0.global_scale,
                        w1_u8, s1_ptr, gs1, w0.rows, w0.cols, a.out, a.epi, a.use_pdl, a.stream);
                }
            } else {
                SEPPIA_CHECK(false, "dense::mx_mma: invalid gemv_m1 format");
            }
            return;
        case MxMmaPath::narrow:
            if constexpr (k_fmt != QuantFormat::bf16) {
                if ((w0.cols % 512) == 0) {
                    launch_mx_narrow_vals<k_fmt, 16, E, k_pair>(x_bf, a.m, w0_u8, w0.scales,
                        w0.global_scale, w1_u8, s1_ptr, gs1, w0.rows, w0.cols, a.out, a.epi, a.sms,
                        a.use_pdl, a.stream);
                } else {
                    launch_mx_narrow_vals<k_fmt, 8, E, k_pair>(x_bf, a.m, w0_u8, w0.scales,
                        w0.global_scale, w1_u8, s1_ptr, gs1, w0.rows, w0.cols, a.out, a.epi, a.sms,
                        a.use_pdl, a.stream);
                }
            } else {
                SEPPIA_CHECK(false, "dense::mx_mma: invalid narrow format");
            }
            return;
        case MxMmaPath::ksplit_mma:
            if constexpr (k_fmt != QuantFormat::bf16) launch_mx_ksplit<k_fmt, E, k_pair>(a);
            else SEPPIA_CHECK(false, "dense::mx_mma: invalid ksplit_mma format");
            return;
        case MxMmaPath::fallback_m8: {
            SEPPIA_CHECK(a.m <= k_max_decode_m, "dense::mx_mma: fallback_m8 requires m <= 8");
            const char* const reason =
                (k_fmt == QuantFormat::bf16)
                    ? "dense::mx_mma using fallback_m8 for bf16 tensor_core path"
                    : (!is_aligned_16(a.x_bf16)
                           ? "dense::mx_mma fell back to fallback_m8 (unaligned activation x)"
                           : "dense::mx_mma fell back to fallback_m8 (unaligned or narrow weight)");
            perf::state().note("mx_mma_fallback_m8", reason);
            const int wpb = pick_mx_wpb(w0.rows, a.sms);
            const auto* x_u32 = static_cast<const uint32_t*>(a.x_bf16);
            if constexpr (k_pair) {
                launch_mx_pair<k_fmt, E>(x_u32, a.m, w0, *a.w1, a.out, wpb, a.use_pdl, a.stream);
            } else {
                launch_mx_single<k_fmt, E>(x_u32, a.m, w0, a.out, a.epi, wpb, a.use_pdl, a.stream);
            }
            return;
        }
        case MxMmaPath::none:
            SEPPIA_CHECK(false, "dense::mx_mma: unsupported plan");
    }
}

template <QuantFormat k_fmt, bool k_pair>
void dispatch_mx_evict(const MxLaunchArgs& a, bool use_l2) {
    if (use_l2) dispatch_mx_evict_impl<k_fmt, k_pair, l2::Evict::first>(a);
    else dispatch_mx_evict_impl<k_fmt, k_pair, l2::Evict::none>(a);
}

template <bool k_pair>
void dispatch_mx_fmt_typed(const MxLaunchArgs& a, bool use_l2) {
    switch (a.w0->format) {
        case QuantFormat::mxfp8: dispatch_mx_evict<QuantFormat::mxfp8, k_pair>(a, use_l2); break;
        case QuantFormat::mxfp8_block32:
            dispatch_mx_evict<QuantFormat::mxfp8_block32, k_pair>(a, use_l2);
            break;
        case QuantFormat::fp8_block:
            dispatch_mx_evict<QuantFormat::fp8_block, k_pair>(a, use_l2);
            break;
        case QuantFormat::nvfp4: dispatch_mx_evict<QuantFormat::nvfp4, k_pair>(a, use_l2); break;
        case QuantFormat::bf16: dispatch_mx_evict<QuantFormat::bf16, k_pair>(a, use_l2); break;
        default: SEPPIA_CHECK(false, "dense::mx_mma: unsupported format");
    }
}

}  // namespace

MxMmaPath pick_mx_mma_path(const weights::Dense& w, int m, const gpu::Facts& facts,
                           const gpu::Paths& paths, bool pair_rows) noexcept {
    return plan_mx_mma(w, m, facts, paths, pair_rows).path;
}

bool supports_mx_mma(const weights::Dense& w, int m, const gpu::Facts& facts,
                     const gpu::Paths& paths) noexcept {
    return pick_mx_mma_path(w, m, facts, paths, false) != MxMmaPath::none;
}

bool supports_mx_mma_pair(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                          const gpu::Facts& facts, const gpu::Paths& paths) noexcept {
    return w_gate.format == w_up.format && w_gate.rows == w_up.rows && w_gate.cols == w_up.cols &&
           pick_mx_mma_path(w_gate, m, facts, paths, true) != MxMmaPath::none &&
           pick_mx_mma_path(w_up, m, facts, paths, true) != MxMmaPath::none;
}

std::size_t mx_mma_scratch_bytes(int rows, int cols, int m, const gpu::Facts& facts,
                                 bool pair_rows) noexcept {
    if (m <= 1 || m > k_mx_mma_max_m || rows <= 0 || cols < 512 || (cols % 256) != 0) return 0;
    const MxKsplitPlan ks = plan_mx_ksplit(rows, cols, m, facts.sms, pair_rows);
    if (ks.split_k <= 1) return 0;
    return mx_splitk_partial_bytes(ks.row_ctas, ks.split_k, ks.mw, m);
}

void mx_mma_bf16(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16,
                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                 const MxMmaWorkspace& ws, DenseEpilogue epi) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr, "dense::mx_mma_bf16: null pointer");
    const MxMmaPlan plan = plan_mx_mma(w, m, facts, paths, false, nullptr, is_aligned_16(x_bf16));
    SEPPIA_CHECK(plan.path != MxMmaPath::none, "dense::mx_mma_bf16: unsupported arguments");
    weights::validate_dense(w, w.cols, true);
    const bool use_l2 = (paths.l2_evict_first) && facts.has_l2_evict_first;
    const MxLaunchArgs a{x_bf16, m, &w, nullptr, static_cast<__nv_bfloat16*>(out_bf16), ws, plan,
                         epi, facts.sms, (paths.pdl) && facts.has_pdl, stream};
    dispatch_mx_fmt_typed<false>(a, use_l2);
}

void mx_mma_gate_up_bf16(const void* x_bf16, int m, const weights::Dense& w_gate,
                         const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                         const gpu::Paths& paths, Stream stream, const MxMmaWorkspace& ws) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr,
                 "dense::mx_mma_gate_up_bf16: null pointer");
    SEPPIA_CHECK(supports_mx_mma_pair(w_gate, w_up, m, facts, paths),
                 "dense::mx_mma_gate_up_bf16: unsupported arguments");
    const MxMmaPlan plan =
        plan_mx_mma(w_gate, m, facts, paths, true, &w_up, is_aligned_16(x_bf16));
    SEPPIA_CHECK(plan.path != MxMmaPath::none, "dense::mx_mma_gate_up_bf16: unsupported arguments");
    weights::validate_dense(w_gate, w_gate.cols, false);
    weights::validate_dense(w_up, w_up.cols, false);
    const bool use_l2 = (paths.l2_evict_first) && facts.has_l2_evict_first;
    const MxLaunchArgs a{x_bf16, m, &w_gate, &w_up, static_cast<__nv_bfloat16*>(out_bf16), ws, plan,
                         DenseEpilogue{}, facts.sms, (paths.pdl) && facts.has_pdl,
                         stream};
    dispatch_mx_fmt_typed<true>(a, use_l2);
}

}  // namespace seppia::kernels::dense
