#include "core/perf.h"
#include "kernels/attn/common.cuh"
#include "kernels/attn/kv_codec.cuh"
#include "kernels/attn/seal_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_pg_nt = 128;
constexpr int k_pg_nw = k_pg_nt / 32;
constexpr int k_pg_page = 16;
constexpr int k_pg_tile_rows = 16;
constexpr int k_pg_max_rows = k_max_spec_verify_rows;

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&f)[4]) {
    f[0] = bf16_lo_to_f32(u.x);
    f[1] = bf16_hi_to_f32(u.x);
    f[2] = bf16_lo_to_f32(u.y);
    f[3] = bf16_hi_to_f32(u.y);
}

template <bool Full>
__device__ __forceinline__ void eval_conv_and_norm_step(
    const float* __restrict__ proj_row, const float* __restrict__ conv_w, float4& s0, float4& s1,
    float4& s2, int g, int kv, int lane, float (&out4)[4], float4& xv_out) {
    const float4 xv = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(proj_row + (kv ? k_off_v : k_off_k) + g * k_d) + lane);
    xv_out = xv;
    const float t0[4] = {s0.x, s0.y, s0.z, s0.w};
    const float t1[4] = {s1.x, s1.y, s1.z, s1.w};
    const float t2[4] = {s2.x, s2.y, s2.z, s2.w};
    const float t3[4] = {xv.x, xv.y, xv.z, xv.w};
    float dyn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (Full) {
        const float4 dv = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(proj_row + (kv ? k_off_vdyn : k_off_kdyn) + g * 4));
        dyn[0] = dv.x;
        dyn[1] = dv.y;
        dyn[2] = dv.z;
        dyn[3] = dv.w;
    }
    float yf[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int ch = 4 * lane + e;
        const float tap[4] = {t3[e], t2[e], t1[e], t0[e]};
        if constexpr (Full) {
            const float wv[4] = {
                ld_ro_weight_f32(conv_w + 0 * k_conv_c + g * k_d + ch),
                ld_ro_weight_f32(conv_w + 1 * k_conv_c + g * k_d + ch),
                ld_ro_weight_f32(conv_w + 2 * k_conv_c + g * k_d + ch),
                ld_ro_weight_f32(conv_w + 3 * k_conv_c + g * k_d + ch),
            };
            yf[e] = conv_tap4_full(tap, wv, dyn);
        } else {
            yf[e] = conv_tap4_sliding(
                tap, ld_ro_weight_f32x4(reinterpret_cast<const float4*>(conv_w + (g * k_d + ch) * 4)));
        }
    }
    s0 = s1;
    s1 = s2;
    s2 = xv;
    const float ss =
        warp_reduce_sum(yf[0] * yf[0] + yf[1] * yf[1] + yf[2] * yf[2] + yf[3] * yf[3]);
    const float f = kv_norm_factor(ss, kv == 1);
#pragma unroll
    for (int e = 0; e < 4; ++e) out4[e] = yf[e] * f;
}

template <bool Full, bool SplitK, class EmitSmemFn>
__device__ __forceinline__ void run_paged_conv_and_stash(
    const DecodePaged& p, float* __restrict__ conv_k, float* __restrict__ conv_v, int g, int row0,
    int n_rows, int lane, uint16_t* __restrict__ kv_cur_stage, EmitSmemFn&& emit_smem) {
    constexpr int k_proj_cols = Full ? k_proj_cols_full : k_proj_cols_sliding;
    float4 ks0 = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(conv_k + 0 * k_conv_c + g * k_d) + lane);
    float4 ks1 = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(conv_k + 1 * k_conv_c + g * k_d) + lane);
    float4 ks2 = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(conv_k + 2 * k_conv_c + g * k_d) + lane);
    float4 vs0 = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(conv_v + 0 * k_conv_c + g * k_d) + lane);
    float4 vs1 = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(conv_v + 1 * k_conv_c + g * k_d) + lane);
    float4 vs2 = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(conv_v + 2 * k_conv_c + g * k_d) + lane);
    for (int d = 0; d < n_rows; ++d) {
        const int row = row0 + d;
        const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols;
        float kf[4], vf[4];
        float4 xk, xv;
        eval_conv_and_norm_step<Full>(proj_row, p.k_conv, ks0, ks1, ks2, g, 0, lane, kf, xk);
        eval_conv_and_norm_step<Full>(proj_row, p.v_conv, vs0, vs1, vs2, g, 1, lane, vf, xv);
        if (p.conv_k_stash != nullptr) {
            reinterpret_cast<float4*>(p.conv_k_stash + static_cast<int64_t>(row) * k_conv_c +
                                      g * k_d)[lane] = xk;
        }
        if (p.conv_v_stash != nullptr) {
            reinterpret_cast<float4*>(p.conv_v_stash + static_cast<int64_t>(row) * k_conv_c +
                                      g * k_d)[lane] = xv;
        }
        emit_smem(d, kf, vf);
        const int64_t r = static_cast<int64_t>(row);
        if (p.kv_stash != nullptr) {
            auto* const stash = static_cast<uint16_t*>(p.kv_stash);
            store_bf16x4(stash + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane, kf);
            store_bf16x4(stash + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane, vf);
        }
        if constexpr (SplitK) {
            if (!p.read_only_verify) {
                store_bf16x4(kv_cur_stage + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane, kf);
                store_bf16x4(kv_cur_stage + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane, vf);
            }
        }
    }
    if (!p.read_only_verify) {
        reinterpret_cast<float4*>(conv_k + 0 * k_conv_c + g * k_d)[lane] = ks0;
        reinterpret_cast<float4*>(conv_k + 1 * k_conv_c + g * k_d)[lane] = ks1;
        reinterpret_cast<float4*>(conv_k + 2 * k_conv_c + g * k_d)[lane] = ks2;
        reinterpret_cast<float4*>(conv_v + 0 * k_conv_c + g * k_d)[lane] = vs0;
        reinterpret_cast<float4*>(conv_v + 1 * k_conv_c + g * k_d)[lane] = vs1;
        reinterpret_cast<float4*>(conv_v + 2 * k_conv_c + g * k_d)[lane] = vs2;
    }
}

__device__ __forceinline__ void store_split_partial(
    const float (&s_red_o)[k_pg_nw][k_gqa][k_d], const float (&s_red_m)[k_pg_nw][k_gqa],
    const float (&s_red_l)[k_pg_nw][k_gqa], float* __restrict__ partials, int row, int g, int i,
    int splits, int sp, int lane) {
    float mx = k_neg_init;
#pragma unroll
    for (int w = 0; w < k_pg_nw; ++w) {
        if (s_red_l[w][i] > 0.0f) mx = fmaxf(mx, s_red_m[w][i]);
    }
    float l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < k_pg_nw; ++w) {
        if (s_red_l[w][i] <= 0.0f) continue;
        const float f = ex2_approx_ftz(s_red_m[w][i] - mx);
        l += s_red_l[w][i] * f;
        const float4 a = reinterpret_cast<const float4*>(&s_red_o[w][i][0])[lane];
        o.x = fmaf(a.x, f, o.x);
        o.y = fmaf(a.y, f, o.y);
        o.z = fmaf(a.z, f, o.z);
        o.w = fmaf(a.w, f, o.w);
    }
    const int hq = g * k_gqa + i;
    float* const dst = partials +
        ((static_cast<std::size_t>(row) * k_hq + static_cast<std::size_t>(hq)) *
             static_cast<std::size_t>(splits) +
         static_cast<std::size_t>(sp)) *
            k_pstr;
    reinterpret_cast<float4*>(dst)[lane] = o;
    if (lane == 0) {
        *reinterpret_cast<float2*>(dst + k_d) = make_float2(mx, l);
    }
}

__device__ __forceinline__ int clamp_paged_rows(int raw_rows, int row0, int max_rows,
                                                int cap_rows) {
    const int row_bound = (max_rows > 0) ? (max_rows - row0) : cap_rows;
    const int lim = row_bound < cap_rows ? row_bound : cap_rows;
    return raw_rows < lim ? raw_rows : lim;
}

template <bool Full, bool IsFp8, l2::Evict E, bool SplitK>
__global__ void __launch_bounds__(k_pg_nt, SplitK ? 2 : 4)
decode_paged_std_kernel(DecodePaged p, float* __restrict__ partials,
                        uint16_t* __restrict__ kv_cur_stage, int splits, int cap_rows,
                        uint32_t zero_opaque) {
    static_assert(Full || (!IsFp8 && !SplitK && E == l2::Evict::none));
    extern __shared__ __align__(16) char smc[];
    auto* const s_k_cur = reinterpret_cast<uint16_t*>(smc);
    auto* const s_v_cur = s_k_cur + static_cast<std::size_t>(cap_rows) * k_d;
    __shared__ alignas(16) float s_q[k_gqa][k_d];
    __shared__ alignas(16) float s_rel[k_gqa][k_rel_dim];
    __shared__ float s_sink[k_gqa];
    __shared__ alignas(16) float s_red_o[k_pg_nw][k_gqa][k_d];
    __shared__ float s_red_m[k_pg_nw][k_gqa];
    __shared__ float s_red_l[k_pg_nw][k_gqa];
    __shared__ int s_meta[4];

    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int sp = SplitK ? static_cast<int>(blockIdx.z) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const SlotInput s = p.slots_dev[b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = s.draft_tokens;
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int raw_rows = 1 + (s_meta[3] > 0 ? s_meta[3] : 0);
    const int n_rows = clamp_paged_rows(raw_rows, row0, p.max_rows, cap_rows);
    const ActiveSplitPlan sp_plan =
        SplitK ? plan_decode_paged_active_splits(pos0, splits) : ActiveSplitPlan{1, 0};
    if (slot_id < 0 || row0 < 0 || pos0 < 0 || n_rows <= 0 ||
        (SplitK && sp >= sp_plan.eff_splits)) {
        if constexpr (!SplitK) pdl_launch_dependents();
        return;
    }

    const int proj_cols = Full ? k_proj_cols_full : k_proj_cols_sliding;
    float* const conv_k =
        p.conv_k_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    float* const conv_v =
        p.conv_v_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    const int32_t* const bt =
        Full ? (p.block_tables + static_cast<int64_t>(slot_id) * p.max_pages_per_slot) : nullptr;
    const int64_t kpos_slot_stride =
        p.ring_slot_stride_bytes / static_cast<int64_t>(k_hkv * k_d * sizeof(uint16_t));
    int64_t* const kpos =
        Full ? nullptr : (p.kpos_base + static_cast<int64_t>(slot_id) * kpos_slot_stride);

    if (!SplitK || sp == 0) {
        if (warp == k_gqa) {
            run_paged_conv_and_stash<Full, SplitK>(
                p, conv_k, conv_v, g, row0, n_rows, lane, kv_cur_stage,
                [&](int d, float (&kf)[4], float (&vf)[4]) {
                    if constexpr (IsFp8) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            kf[e] = fp8x::e4m3_round(round_bf16(kf[e]));
                            vf[e] = fp8x::e4m3_round(round_bf16(vf[e]));
                        }
                    }
                    store_bf16x4(s_k_cur + static_cast<std::size_t>(d) * k_d + 4 * lane, kf);
                    store_bf16x4(s_v_cur + static_cast<std::size_t>(d) * k_d + 4 * lane, vf);
                });
        }
        __syncthreads();
    }

    const int t_beg = SplitK ? (sp * sp_plan.page_chunk * k_pg_page) : 0;
    const int t_end =
        Full ? (SplitK ? min((sp + 1) * sp_plan.page_chunk * k_pg_page, pos0) : pos0)
             : (pos0 < k_window ? pos0 : k_window);
    const uint64_t pol = l2::policy<E>();

    for (int d = 0; d < n_rows; ++d) {
        const int pos = pos0 + d;
        const int row = row0 + d;
        const float* const proj_row = p.proj + static_cast<int64_t>(row) * proj_cols;

        if (warp < k_gqa) {
            const float tau = log_scale_tau(pos, p.log_scaling);
            const int i = warp;
            const float4 qa = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + (g * k_gqa + i) * k_d) + lane);
            const float4 qs = ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(p.q_scale + (g * k_gqa + i) * k_d) + lane);
            float x[4];
            q_post(x, qa, qs, tau, p.log_scaling);
            reinterpret_cast<float4*>(&s_q[i][0])[lane] =
                make_float4(x[0] * k_q_scale, x[1] * k_q_scale, x[2] * k_q_scale, x[3] * k_q_scale);
            if constexpr (!SplitK) {
                if (lane == 0) {
                    s_sink[i] = pdl_load_gpu_relaxed_f32(proj_row + k_off_sink + g * k_gqa + i);
                }
            }
            if (lane < k_rel_dim) {
                const float r = pdl_load_gpu_relaxed_f32(
                    proj_row + k_off_rel + (g * k_gqa + i) * k_rel_dim + lane);
                const float rs = ld_ro_weight_f32(p.r_scale + (g * k_gqa + i) * k_rel_dim + lane);
                s_rel[i][lane] = rel_post(r * rs, tau, p.log_scaling);
            }
        }
        __syncthreads();

        float qv[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            const float4 a = reinterpret_cast<const float4*>(&s_q[i][0])[lane];
            qv[i][0] = a.x;
            qv[i][1] = a.y;
            qv[i][2] = a.z;
            qv[i][3] = a.w;
        }

        float mrun[k_gqa];
        float lrun[k_gqa];
        float acc[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            mrun[i] = k_neg_init;
            lrun[i] = 0.0f;
            acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
        }

        auto attend_kv = [&](int dist, const float (&kf)[4], const float (&vf)[4]) {
            const float rp = (dist < k_rel_extent && lane < k_rel_dim)
                                 ? ld_ro_weight_f32(p.rel_proj + lane * k_rel_extent + dist)
                                 : 0.0f;
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                float sc = warp_reduce_sum(fmaf(
                    qv[i][0], kf[0], fmaf(qv[i][1], kf[1], fmaf(qv[i][2], kf[2], qv[i][3] * kf[3]))));
                if (dist < k_rel_extent) {
                    const float rel_term = (lane < k_rel_dim) ? (s_rel[i][lane] * rp) : 0.0f;
                    const float bias = warp_reduce_sum(rel_term);
                    sc = fmaf(round_bf16(bias), k_log2e, sc);
                }
                const float mn = fmaxf(mrun[i], sc);
                const float alpha = ex2_approx_ftz(mrun[i] - mn);
                const float pu = ex2_approx_ftz(sc - mn);
                lrun[i] = lrun[i] * alpha + pu;
                mrun[i] = mn;
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e] * alpha);
            }
        };

        for (int idx = t_beg + warp; idx < t_end; idx += k_pg_nw) {
            int kp = idx;
            float kf[4], vf[4];
            if constexpr (Full) {
                const int lp = idx >> 4;
                const int phys = (lp >= 0 && lp < p.max_pages_per_slot)
                                     ? pdl_load_gpu_relaxed_i32(bt + lp)
                                     : 0;
                const int64_t sub_off = (static_cast<int64_t>(idx & 15) * k_hkv + g) * k_d;
                if constexpr (IsFp8) {
                    const auto* const kc =
                        reinterpret_cast<const uint8_t*>(
                            static_cast<const char*>(p.k_cache) +
                            static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                        sub_off;
                    const auto* const vc =
                        reinterpret_cast<const uint8_t*>(
                            static_cast<const char*>(p.v_cache) +
                            static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                        sub_off;
                    fp8x::unpack_e4m3x4(l2::ld_kv_u32<E>(kc + 4 * lane, pol), kf);
                    fp8x::unpack_e4m3x4(l2::ld_kv_u32<E>(vc + 4 * lane, pol), vf);
                } else {
                    const auto* const kc =
                        reinterpret_cast<const uint16_t*>(
                            static_cast<const char*>(p.k_cache) +
                            static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                        sub_off;
                    const auto* const vc =
                        reinterpret_cast<const uint16_t*>(
                            static_cast<const char*>(p.v_cache) +
                            static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                        sub_off;
                    unpack_bf16x4(l2::ld_kv_u2<E>(kc + 4 * lane, pol), kf);
                    unpack_bf16x4(l2::ld_kv_u2<E>(vc + 4 * lane, pol), vf);
                }
            } else {
                const int rslot = idx;
                kp = static_cast<int>(pdl_load_gpu_relaxed_i64(kpos + rslot));
                const int dist_check = pos - kp;
                if (kp < 0 || kp >= pos0 || dist_check < 0 || dist_check >= k_window) continue;
                const int64_t sub_off = (static_cast<int64_t>(rslot) * k_hkv + g) * k_d;
                const auto* const kc =
                    reinterpret_cast<const uint16_t*>(
                        static_cast<const char*>(p.k_cache) +
                        static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                    sub_off;
                const auto* const vc =
                    reinterpret_cast<const uint16_t*>(
                        static_cast<const char*>(p.v_cache) +
                        static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                    sub_off;
                load_bf16x4(kc + 4 * lane, kf);
                load_bf16x4(vc + 4 * lane, vf);
            }
            attend_kv(pos - kp, kf, vf);
        }

        if (!SplitK || sp == 0) {
            for (int j = warp; j <= d; j += k_pg_nw) {
                float kf[4], vf[4];
                load_bf16x4(s_k_cur + static_cast<std::size_t>(j) * k_d + 4 * lane, kf);
                load_bf16x4(s_v_cur + static_cast<std::size_t>(j) * k_d + 4 * lane, vf);
                attend_kv(d - j, kf, vf);
            }
        }

#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            *reinterpret_cast<float4*>(&s_red_o[warp][i][4 * lane]) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            if (lane == 0) {
                s_red_m[warp][i] = mrun[i];
                s_red_l[warp][i] = lrun[i];
            }
        }
        __syncthreads();

        if (warp < k_gqa) {
            const int i = warp;
            if constexpr (SplitK) {
                store_split_partial(s_red_o, s_red_m, s_red_l, partials, row, g, i, splits, sp,
                                    lane);
            } else {
                float mx = s_sink[i] * k_log2e;
#pragma unroll
                for (int w = 0; w < k_pg_nw; ++w) mx = fmaxf(mx, s_red_m[w][i]);
                float l = ex2_approx_ftz(s_sink[i] * k_log2e - mx);
                float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int w = 0; w < k_pg_nw; ++w) {
                    const float f = ex2_approx_ftz(s_red_m[w][i] - mx);
                    l += s_red_l[w][i] * f;
                    const float4 a = reinterpret_cast<const float4*>(&s_red_o[w][i][0])[lane];
                    o.x = fmaf(a.x, f, o.x);
                    o.y = fmaf(a.y, f, o.y);
                    o.z = fmaf(a.z, f, o.z);
                    o.w = fmaf(a.w, f, o.w);
                }
                const int hq = g * k_gqa + i;
                const float4 gl = pdl_load_gpu_relaxed_f32x4(
                    reinterpret_cast<const float4*>(proj_row + k_off_gate + hq * k_d) + lane);
                auto* const out_ptr = static_cast<__nv_bfloat16*>(p.out) +
                                      (static_cast<int64_t>(row) * k_hq + hq) * k_d;
                store_gated_bf16x4(o, safe_inv_l(l), gl, out_ptr + 4 * lane);
            }
        }
        if (d + 1 < n_rows) __syncthreads();
    }

    if constexpr (!SplitK) {
        if (!p.read_only_verify) {
            for (int d = warp; d < n_rows; d += k_pg_nw) {
                const int pos = pos0 + d;
                float kf[4], vf[4];
                load_bf16x4(s_k_cur + static_cast<std::size_t>(d) * k_d + 4 * lane, kf);
                load_bf16x4(s_v_cur + static_cast<std::size_t>(d) * k_d + 4 * lane, vf);
                if constexpr (Full) {
                    const int lp = pos >> 4;
                    if (lp < 0 || lp >= p.max_pages_per_slot) continue;
                    const int phys = pdl_load_gpu_relaxed_i32(bt + lp);
                    if (phys < 0) continue;
                    const int64_t sub_off = (static_cast<int64_t>(pos & 15) * k_hkv + g) * k_d;
                    if constexpr (IsFp8) {
                        auto* const kd =
                            reinterpret_cast<uint8_t*>(
                                static_cast<char*>(p.k_cache) +
                                static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                            sub_off;
                        auto* const vd =
                            reinterpret_cast<uint8_t*>(
                                static_cast<char*>(p.v_cache) +
                                static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                            sub_off;
                        *reinterpret_cast<uint32_t*>(kd + 4 * lane) =
                            fp8x::f32x4_to_e4m3x4(kf[0], kf[1], kf[2], kf[3]);
                        *reinterpret_cast<uint32_t*>(vd + 4 * lane) =
                            fp8x::f32x4_to_e4m3x4(vf[0], vf[1], vf[2], vf[3]);
                    } else {
                        auto* const kd =
                            reinterpret_cast<uint16_t*>(
                                static_cast<char*>(p.k_cache) +
                                static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                            sub_off;
                        auto* const vd =
                            reinterpret_cast<uint16_t*>(
                                static_cast<char*>(p.v_cache) +
                                static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                            sub_off;
                        store_bf16x4(kd + 4 * lane, kf);
                        store_bf16x4(vd + 4 * lane, vf);
                    }
                } else {
                    const int rslot = pos & (k_window - 1);
                    const int64_t sub_off = (static_cast<int64_t>(rslot) * k_hkv + g) * k_d;
                    auto* const kd =
                        reinterpret_cast<uint16_t*>(
                            static_cast<char*>(p.k_cache) +
                            static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                        sub_off;
                    auto* const vd =
                        reinterpret_cast<uint16_t*>(
                            static_cast<char*>(p.v_cache) +
                            static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                        sub_off;
                    store_bf16x4(kd + 4 * lane, kf);
                    store_bf16x4(vd + 4 * lane, vf);
                    if (g == 0 && lane == 0) kpos[rslot] = pos;
                }
            }
        }
        pdl_launch_dependents();
    }
}

template <class Codec, l2::Evict E, bool SplitK>
__global__ void __launch_bounds__(k_pg_nt, 2)
decode_paged_lb_kernel(DecodePaged p, float* __restrict__ partials,
                       uint16_t* __restrict__ kv_cur_stage, int splits, int cap_rows,
                       uint32_t zero_opaque) {
    static_assert((Codec::k_key_block_bytes % 16) == 0 && (Codec::k_val_block_bytes % 16) == 0);
    constexpr std::size_t k_kb_stride = Codec::k_key_block_bytes;
    constexpr std::size_t k_vb_stride = Codec::k_val_block_bytes;
    const int n_own_cap_blks = (cap_rows + k_lb_blk - 1) / k_lb_blk;
    extern __shared__ __align__(16) char smc[];
    char* const s_kimg = smc;
    char* const s_vimg = s_kimg + static_cast<std::size_t>(n_own_cap_blks) * k_kb_stride;
    __shared__ alignas(16) __half s_qh[8][k_d + 8];
    __shared__ alignas(16) float s_qsum[8];
    __shared__ alignas(16) float s_rel[k_gqa][k_rel_dim];
    __shared__ float s_sink[k_gqa];
    __shared__ alignas(16) float s_red_o[k_pg_nw][k_gqa][k_d];
    __shared__ float s_red_m[k_pg_nw][k_gqa];
    __shared__ float s_red_l[k_pg_nw][k_gqa];
    __shared__ int s_meta[4];

    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int sp = SplitK ? static_cast<int>(blockIdx.z) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const SlotInput s = p.slots_dev[b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = s.draft_tokens;
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int raw_rows = 1 + (s_meta[3] > 0 ? s_meta[3] : 0);
    const int n_rows = clamp_paged_rows(raw_rows, row0, p.max_rows, cap_rows);
    const ActiveSplitPlan sp_plan =
        SplitK ? plan_decode_paged_active_splits(pos0, splits) : ActiveSplitPlan{1, 0};
    if (slot_id < 0 || row0 < 0 || pos0 < 0 || n_rows <= 0 ||
        (SplitK && sp >= sp_plan.eff_splits)) {
        if constexpr (!SplitK) pdl_launch_dependents();
        return;
    }

    float* const conv_k =
        p.conv_k_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    float* const conv_v =
        p.conv_v_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    const int32_t* const bt =
        p.block_tables + static_cast<int64_t>(slot_id) * p.max_pages_per_slot;

    if (!SplitK || sp == 0) {
        const int k_words =
            static_cast<int>((static_cast<std::size_t>(n_own_cap_blks) * k_kb_stride) / 4);
        const int v_words =
            static_cast<int>((static_cast<std::size_t>(n_own_cap_blks) * k_vb_stride) / 4);
        for (int i = tid; i < k_words; i += k_pg_nt) {
            reinterpret_cast<uint32_t*>(s_kimg)[i] = 0u;
        }
        for (int i = tid; i < v_words; i += k_pg_nt) {
            reinterpret_cast<uint32_t*>(s_vimg)[i] = 0u;
        }
        __syncthreads();

        if (warp == k_gqa) {
            run_paged_conv_and_stash<true, SplitK>(
                p, conv_k, conv_v, g, row0, n_rows, lane, kv_cur_stage,
                [&](int d, float (&kf)[4], float (&vf)[4]) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kf[e] = round_bf16(kf[e]);
                        vf[e] = round_bf16(vf[e]);
                    }
                    const int own_blk = d >> 4;
                    const int own_sub = d & 15;
                    Codec::pack_k_warp(kf, lane, own_sub,
                                       s_kimg + static_cast<std::size_t>(own_blk) * k_kb_stride);
                    Codec::pack_v_warp(vf, lane, own_sub,
                                       s_vimg + static_cast<std::size_t>(own_blk) * k_vb_stride);
                });
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int nb_past = pos0 > 0 ? (pos0 + k_lb_blk - 1) / k_lb_blk : 0;
    const int p_beg = SplitK ? (sp * sp_plan.page_chunk) : 0;
    const int p_end = SplitK ? min(p_beg + sp_plan.page_chunk, nb_past) : nb_past;
    const uint64_t pol = l2::policy<E>();

    for (int d = 0; d < n_rows; ++d) {
        const int pos = pos0 + d;
        const int row = row0 + d;
        const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols_full;

        if (warp < k_gqa) {
            const float tau = log_scale_tau(pos, p.log_scaling);
            const int i = warp;
            const float4 qa = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + (g * k_gqa + i) * k_d) + lane);
            const float4 qs = ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(p.q_scale + (g * k_gqa + i) * k_d) + lane);
            float x[4];
            q_post(x, qa, qs, tau, p.log_scaling);
            rotate_row(x, lane);
            const float qsum = store_f16_row(x, &s_qh[i][0], lane);
            if (lane == 0) {
                s_qsum[i] = koff_of<Codec>(qsum);
                if constexpr (!SplitK) {
                    s_sink[i] = pdl_load_gpu_relaxed_f32(proj_row + k_off_sink + g * k_gqa + i);
                }
            }
            if (lane < k_rel_dim) {
                const float r = pdl_load_gpu_relaxed_f32(
                    proj_row + k_off_rel + (g * k_gqa + i) * k_rel_dim + lane);
                const float rs = ld_ro_weight_f32(p.r_scale + (g * k_gqa + i) * k_rel_dim + lane);
                s_rel[i][lane] = rel_post(r * rs, tau, p.log_scaling);
            }
        } else {
            for (int r = k_gqa; r < 8; ++r) {
                reinterpret_cast<uint2*>(&s_qh[r][0])[lane] = make_uint2(0u, 0u);
                if (lane == 0) s_qsum[r] = 0.0f;
            }
        }
        __syncthreads();

        uint32_t qf[8][2];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const __half* const row_p = &s_qh[gid][kk * 16 + t4 * 2];
            qf[kk][0] = *reinterpret_cast<const uint32_t*>(row_p);
            qf[kk][1] = *reinterpret_cast<const uint32_t*>(row_p + 8);
        }

        LbSoft<1> st;
        st.init([](int) { return 0.0f; }, lane);

        if (!SplitK || sp == 0) {
            const int n_own_blks = (d >> 4) + 1;
            for (int ob = warp; ob < n_own_blks; ob += k_pg_nw) {
                typename Codec::BlockRegs own;
                own.template load<false, l2::Evict::none>(
                    s_kimg + static_cast<std::size_t>(ob) * k_kb_stride,
                    s_vimg + static_cast<std::size_t>(ob) * k_vb_stride, lane, 0ull);
                const int own_base = ob * k_lb_blk;
                attend_lb_block<Codec, 1>(
                    own, [&](int, int kk, int h) { return qf[kk][h]; },
                    [&](int key, int qrow, float sc) -> float {
                        if (qrow >= k_gqa) return -INFINITY;
                        const int j = own_base + key;
                        if (j > d) return -INFINITY;
                        const int dist = d - j;
                        if (dist < k_rel_extent) {
                            float bias = 0.0f;
#pragma unroll
                            for (int rc = 0; rc < k_rel_dim; ++rc) {
                                bias = fmaf(s_rel[qrow][rc],
                                            ld_ro_weight_f32(p.rel_proj + rc * k_rel_extent + dist),
                                            bias);
                            }
                            sc = fmaf(round_bf16(bias), k_log2e, sc);
                        }
                        return sc;
                    },
                    st, lane, s_qsum);
            }
        }

        for (int bi = p_beg + warp; bi < p_end; bi += k_pg_nw) {
            const int phys = (bi < p.max_pages_per_slot) ? pdl_load_gpu_relaxed_i32(bt + bi) : 0;
            const char* const kb = static_cast<const char*>(p.k_cache) +
                                   static_cast<int64_t>(phys) * p.k_page_stride_bytes +
                                   static_cast<int64_t>(g) * Codec::k_key_block_bytes;
            const char* const vb = static_cast<const char*>(p.v_cache) +
                                   static_cast<int64_t>(phys) * p.v_page_stride_bytes +
                                   static_cast<int64_t>(g) * Codec::k_val_block_bytes;
            typename Codec::BlockRegs regs;
            regs.template load_k<true, E>(kb, lane, pol);
            regs.template load_v<true, E>(vb, lane, pol);
            const int t_base = bi * k_lb_blk;
            attend_lb_block<Codec, 1>(
                regs, [&](int, int kk, int h) { return qf[kk][h]; },
                [&](int key, int qrow, float sc) -> float {
                    if (qrow >= k_gqa) return -INFINITY;
                    const int kp = t_base + key;
                    if (kp >= pos0) return -INFINITY;
                    const int dist = pos - kp;
                    if (dist < k_rel_extent) {
                        float bias = 0.0f;
#pragma unroll
                        for (int rc = 0; rc < k_rel_dim; ++rc) {
                            bias = fmaf(s_rel[qrow][rc],
                                        ld_ro_weight_f32(p.rel_proj + rc * k_rel_extent + dist),
                                        bias);
                        }
                        sc = fmaf(round_bf16(bias), k_log2e, sc);
                    }
                    return sc;
                },
                st, lane, s_qsum);
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[0][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            st.l[0][h] = l;
        }

        for (int dt = 0; dt < 8; ++dt) {
            const int r0 = 2 * t4;
            const int r1 = 2 * t4 + 1;
            if (r0 < k_gqa) {
                s_red_o[warp][r0][dt * 16 + gid] = voff_add<Codec>(st.acc[dt][0][0], st.l[0][0]);
                s_red_o[warp][r0][dt * 16 + gid + 8] = voff_add<Codec>(st.acc[dt][0][2], st.l[0][0]);
            }
            if (r1 < k_gqa) {
                s_red_o[warp][r1][dt * 16 + gid] = voff_add<Codec>(st.acc[dt][0][1], st.l[0][1]);
                s_red_o[warp][r1][dt * 16 + gid + 8] = voff_add<Codec>(st.acc[dt][0][3], st.l[0][1]);
            }
        }
        if (gid == 0) {
            for (int h = 0; h < 2; ++h) {
                const int r = 2 * t4 + h;
                if (r < k_gqa) {
                    s_red_m[warp][r] = st.m[0][h];
                    s_red_l[warp][r] = st.l[0][h];
                }
            }
        }
        __syncthreads();

        if (warp < k_gqa) {
            const int i = warp;
            if constexpr (SplitK) {
                store_split_partial(s_red_o, s_red_m, s_red_l, partials, row, g, i, splits, sp,
                                    lane);
            } else {
                float mx = s_sink[i] * k_log2e;
#pragma unroll
                for (int w = 0; w < k_pg_nw; ++w) mx = fmaxf(mx, s_red_m[w][i]);
                float l = ex2_approx_ftz(s_sink[i] * k_log2e - mx);
                float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int w = 0; w < k_pg_nw; ++w) {
                    const float f = ex2_approx_ftz(s_red_m[w][i] - mx);
                    l += s_red_l[w][i] * f;
                    const float4 a = reinterpret_cast<const float4*>(&s_red_o[w][i][0])[lane];
                    x[0] = fmaf(a.x, f, x[0]);
                    x[1] = fmaf(a.y, f, x[1]);
                    x[2] = fmaf(a.z, f, x[2]);
                    x[3] = fmaf(a.w, f, x[3]);
                }
                const float inv_l = safe_inv_l(l);
#pragma unroll
                for (int e = 0; e < 4; ++e) x[e] *= inv_l;
                const int hq = g * k_gqa + i;
                auto* const out_ptr = static_cast<__nv_bfloat16*>(p.out) +
                                      (static_cast<int64_t>(row) * k_hq + hq) * k_d;
                write_lb_row<Codec>(
                    x, out_ptr,
                    [&](int dim) {
                        return pdl_load_gpu_relaxed_f32(proj_row + k_off_gate + hq * k_d + dim);
                    },
                    lane);
            }
        }
        if (d + 1 < n_rows) __syncthreads();
    }

    if constexpr (!SplitK) {
        if (!p.read_only_verify) {
            for (int d = warp; d < n_rows; d += k_pg_nw) {
                const int pos = pos0 + d;
                const int lp = pos >> 4;
                if (lp < 0 || lp >= p.max_pages_per_slot) continue;
                const int phys = pdl_load_gpu_relaxed_i32(bt + lp);
                if (phys < 0) continue;
                const int sub = pos & 15;
                char* const k_blk = static_cast<char*>(p.k_cache) +
                                    static_cast<int64_t>(phys) * p.k_page_stride_bytes +
                                    static_cast<int64_t>(g) * Codec::k_key_block_bytes;
                char* const v_blk = static_cast<char*>(p.v_cache) +
                                    static_cast<int64_t>(phys) * p.v_page_stride_bytes +
                                    static_cast<int64_t>(g) * Codec::k_val_block_bytes;
                const int src_blk = d >> 4;
                const int src_sub = d & 15;
                Codec::copy_k_slot(s_kimg + static_cast<std::size_t>(src_blk) * k_kb_stride,
                                   src_sub, k_blk, sub, lane);
                Codec::copy_v_slot(s_vimg + static_cast<std::size_t>(src_blk) * k_vb_stride,
                                   src_sub, v_blk, sub, lane);
            }
        }
        pdl_launch_dependents();
    }
}

template <int BK, int BV, l2::Evict E, bool SplitK>
__global__ void __launch_bounds__(k_pg_nt, 2)
decode_paged_seal_kernel(DecodePaged p, float* __restrict__ partials,
                         uint16_t* __restrict__ kv_cur_stage, int splits, int cap_rows,
                         uint32_t zero_opaque) {
    extern __shared__ __align__(16) char smc[];
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc);
    auto* const s_k_cur = reinterpret_cast<uint16_t*>(smc + k_seal_lut_bytes);
    auto* const s_v_cur = s_k_cur + static_cast<std::size_t>(cap_rows) * k_d;
    __shared__ alignas(16) float s_q[k_gqa][k_d];
    __shared__ alignas(16) float s_rel[k_gqa][k_rel_dim];
    __shared__ float s_sink[k_gqa];
    __shared__ alignas(16) float s_red_o[k_pg_nw][k_gqa][k_d];
    __shared__ float s_red_m[k_pg_nw][k_gqa];
    __shared__ float s_red_l[k_pg_nw][k_gqa];
    __shared__ int s_meta[4];

    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int sp = SplitK ? static_cast<int>(blockIdx.z) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const SlotInput s = p.slots_dev[b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = s.draft_tokens;
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int raw_rows = 1 + (s_meta[3] > 0 ? s_meta[3] : 0);
    const int n_rows = clamp_paged_rows(raw_rows, row0, p.max_rows, cap_rows);
    const ActiveSplitPlan sp_plan =
        SplitK ? plan_decode_paged_active_splits(pos0, splits) : ActiveSplitPlan{1, 0};
    if (slot_id < 0 || row0 < 0 || pos0 < 0 || n_rows <= 0 ||
        (SplitK && sp >= sp_plan.eff_splits)) {
        if constexpr (!SplitK) pdl_launch_dependents();
        return;
    }

    fill_seal_lut(s_lut, tid, k_pg_nt);

    float* const conv_k =
        p.conv_k_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    float* const conv_v =
        p.conv_v_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    auto* const k_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.k_sink_base) + static_cast<int64_t>(slot_id) * p.sink_slot_stride_bytes);
    auto* const v_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.v_sink_base) + static_cast<int64_t>(slot_id) * p.sink_slot_stride_bytes);
    auto* const k_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.k_win_base) + static_cast<int64_t>(slot_id) * p.win_slot_stride_bytes);
    auto* const v_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.v_win_base) + static_cast<int64_t>(slot_id) * p.win_slot_stride_bytes);

    if (!SplitK || sp == 0) {
        if (warp == k_gqa) {
            run_paged_conv_and_stash<true, SplitK>(
                p, conv_k, conv_v, g, row0, n_rows, lane, kv_cur_stage,
                [&](int d, float (&kf)[4], float (&vf)[4]) {
                    rotate_seal(kf, lane);
                    rotate_seal(vf, lane);
                    store_bf16x4(s_k_cur + static_cast<std::size_t>(d) * k_d + 4 * lane, kf);
                    store_bf16x4(s_v_cur + static_cast<std::size_t>(d) * k_d + 4 * lane, vf);
                });
        }
    }
    __syncthreads();

    const int32_t* const bt =
        p.block_tables + static_cast<int64_t>(slot_id) * p.max_pages_per_slot;
    constexpr std::size_t k_kb = static_cast<std::size_t>(BK * 256 + 32);
    constexpr std::size_t k_vb = static_cast<std::size_t>(BV * 256 + 32);
    const int t_beg = SplitK ? (sp * sp_plan.page_chunk * k_pg_page) : 0;
    const int t_end = SplitK ? min((sp + 1) * sp_plan.page_chunk * k_pg_page, pos0) : pos0;
    const uint64_t pol = l2::policy<E>();

    for (int d = 0; d < n_rows; ++d) {
        const int pos = pos0 + d;
        const int boundary = kv::seal_decode_boundary(pos0, pos);
        const int row = row0 + d;
        const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols_full;

        if (warp < k_gqa) {
            const float tau = log_scale_tau(pos, p.log_scaling);
            const int i = warp;
            const float4 qa = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + (g * k_gqa + i) * k_d) + lane);
            const float4 qs = ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(p.q_scale + (g * k_gqa + i) * k_d) + lane);
            float x[4];
            q_post(x, qa, qs, tau, p.log_scaling);
            rotate_seal(x, lane);
            reinterpret_cast<float4*>(&s_q[i][0])[lane] =
                make_float4(x[0] * k_q_scale, x[1] * k_q_scale, x[2] * k_q_scale, x[3] * k_q_scale);
            if constexpr (!SplitK) {
                if (lane == 0) {
                    s_sink[i] = pdl_load_gpu_relaxed_f32(proj_row + k_off_sink + g * k_gqa + i);
                }
            }
            if (lane < k_rel_dim) {
                const float r = pdl_load_gpu_relaxed_f32(
                    proj_row + k_off_rel + (g * k_gqa + i) * k_rel_dim + lane);
                const float rs = ld_ro_weight_f32(p.r_scale + (g * k_gqa + i) * k_rel_dim + lane);
                s_rel[i][lane] = rel_post(r * rs, tau, p.log_scaling);
            }
        }
        __syncthreads();

        float qv[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            const float4 a = reinterpret_cast<const float4*>(&s_q[i][0])[lane];
            qv[i][0] = a.x;
            qv[i][1] = a.y;
            qv[i][2] = a.z;
            qv[i][3] = a.w;
        }

        float mrun[k_gqa];
        float lrun[k_gqa];
        float acc[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            mrun[i] = k_neg_init;
            lrun[i] = 0.0f;
            acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
        }

        auto attend_kv = [&](int dist, const float (&kf)[4], const float (&vf)[4]) {
            const float rp = (dist < k_rel_extent && lane < k_rel_dim)
                                 ? ld_ro_weight_f32(p.rel_proj + lane * k_rel_extent + dist)
                                 : 0.0f;
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                float sc = warp_reduce_sum(fmaf(
                    qv[i][0], kf[0], fmaf(qv[i][1], kf[1], fmaf(qv[i][2], kf[2], qv[i][3] * kf[3]))));
                if (dist < k_rel_extent) {
                    const float rel_term = (lane < k_rel_dim) ? (s_rel[i][lane] * rp) : 0.0f;
                    const float bias = warp_reduce_sum(rel_term);
                    sc = fmaf(round_bf16(bias), k_log2e, sc);
                }
                const float mn = fmaxf(mrun[i], sc);
                const float alpha = ex2_approx_ftz(mrun[i] - mn);
                const float pu = ex2_approx_ftz(sc - mn);
                lrun[i] = lrun[i] * alpha + pu;
                mrun[i] = mn;
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e] * alpha);
            }
        };

        for (int tok = t_beg + warp; tok < t_end; tok += k_pg_nw) {
            float kf[4], vf[4];
            if (tok < k_seal_sink) {
                const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + tok) * k_d;
                load_bf16x4(k_sink + off + 4 * lane, kf);
                load_bf16x4(v_sink + off + 4 * lane, vf);
            } else if (tok >= boundary) {
                const int64_t rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
                const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d;
                load_bf16x4(k_win + off + 4 * lane, kf);
                load_bf16x4(v_win + off + 4 * lane, vf);
            } else {
                const int lp = tok >> 4;
                const int phys = (lp >= 0 && lp < p.max_pages_per_slot)
                                     ? pdl_load_gpu_relaxed_i32(bt + lp)
                                     : 0;
                const int sub = tok & 15;
                const auto* const kc = static_cast<const char*>(p.k_cache) +
                                       static_cast<int64_t>(phys) * p.k_page_stride_bytes +
                                       static_cast<int64_t>(g) * k_kb;
                const auto* const vc = static_cast<const char*>(p.v_cache) +
                                       static_cast<int64_t>(phys) * p.v_page_stride_bytes +
                                       static_cast<int64_t>(g) * k_vb;
                const auto* const ac = static_cast<const char*>(p.aux_cache) +
                                       static_cast<int64_t>(phys) * p.aux_page_stride_bytes +
                                       static_cast<int64_t>(g) * k_seal_aux_bytes;
                float mu_k[4], mu_v[4];
                decode_seal_half_aux(ac, 0, lane, mu_k);
                decode_seal_half_aux(ac, 1, lane, mu_v);
                constexpr int k_nwk = 4 * BK;
                constexpr int k_nwv = 4 * BV;
                auto dec_bits = [&](const char* blk, int bits, int nw_tok, const float (&mu)[4],
                                    float (&out4)[4]) {
                    const auto* const words =
                        reinterpret_cast<const uint32_t*>(blk + sub * bits * 16);
                    const uint32_t w_lane =
                        (lane < nw_tok) ? l2::ld_kv_u32<E>(words + lane, pol) : 0u;
                    const int bit0 = bits * 4 * lane;
                    const int wi0 = bit0 >> 5;
                    const int rel0 = bit0 & 31;
                    const int wi1 = (wi0 + 1 < nw_tok) ? (wi0 + 1) : 0;
                    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_lane, wi0);
                    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_lane, wi1);
                    uint32_t s2 = 0u;
                    if (bits == 3) {
                        const int wi2 = (wi1 + 1 < nw_tok) ? (wi1 + 1) : 0;
                        s2 = __shfl_sync(0xFFFFFFFFu, w_lane, wi2);
                    }
                    const float a_sc = bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(
                        reinterpret_cast<const uint16_t*>(blk + bits * 256) + sub));
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t w10 =
                            (bits == 4) ? extract_w10<4>(s0, s1, s2, rel0 + bits * e)
                                        : ((bits == 3) ? extract_w10<3>(s0, s1, s2, rel0 + bits * e)
                                                       : extract_w10<2>(s0, s1, s2, rel0 + bits * e));
                        const uint16_t h16 = read_seal_lut(s_lut, w10);
                        out4[e] = fmaf(a_sc, __half2float(__ushort_as_half(h16)), mu[e]);
                    }
                };
                dec_bits(kc, BK, k_nwk, mu_k, kf);
                dec_bits(vc, BV, k_nwv, mu_v, vf);
            }
            attend_kv(pos - tok, kf, vf);
        }

        if (!SplitK || sp == 0) {
            for (int j = warp; j <= d; j += k_pg_nw) {
                float kf[4], vf[4];
                load_bf16x4(s_k_cur + static_cast<std::size_t>(j) * k_d + 4 * lane, kf);
                load_bf16x4(s_v_cur + static_cast<std::size_t>(j) * k_d + 4 * lane, vf);
                attend_kv(d - j, kf, vf);
            }
        }

#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            *reinterpret_cast<float4*>(&s_red_o[warp][i][4 * lane]) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            if (lane == 0) {
                s_red_m[warp][i] = mrun[i];
                s_red_l[warp][i] = lrun[i];
            }
        }
        __syncthreads();

        if (warp < k_gqa) {
            const int i = warp;
            if constexpr (SplitK) {
                store_split_partial(s_red_o, s_red_m, s_red_l, partials, row, g, i, splits, sp,
                                    lane);
            } else {
                float mx = s_sink[i] * k_log2e;
#pragma unroll
                for (int w = 0; w < k_pg_nw; ++w) mx = fmaxf(mx, s_red_m[w][i]);
                float l = ex2_approx_ftz(s_sink[i] * k_log2e - mx);
                float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int w = 0; w < k_pg_nw; ++w) {
                    const float f = ex2_approx_ftz(s_red_m[w][i] - mx);
                    l += s_red_l[w][i] * f;
                    const float4 a = reinterpret_cast<const float4*>(&s_red_o[w][i][0])[lane];
                    x[0] = fmaf(a.x, f, x[0]);
                    x[1] = fmaf(a.y, f, x[1]);
                    x[2] = fmaf(a.z, f, x[2]);
                    x[3] = fmaf(a.w, f, x[3]);
                }
                const float inv_l = safe_inv_l(l);
#pragma unroll
                for (int e = 0; e < 4; ++e) x[e] *= inv_l;
                unrotate_seal(x, lane);
                const int hq = g * k_gqa + i;
                const float4 gl = pdl_load_gpu_relaxed_f32x4(
                    reinterpret_cast<const float4*>(proj_row + k_off_gate + hq * k_d) + lane);
                auto* const out_ptr = static_cast<__nv_bfloat16*>(p.out) +
                                      (static_cast<int64_t>(row) * k_hq + hq) * k_d;
                const float4 ov = make_float4(x[0], x[1], x[2], x[3]);
                store_gated_bf16x4(ov, 1.0f, gl, out_ptr + 4 * lane);
            }
        }
        if (d + 1 < n_rows) __syncthreads();
    }

    if constexpr (!SplitK) {
        if (!p.read_only_verify) {
            for (int d = warp; d < n_rows; d += k_pg_nw) {
                const int pos = pos0 + d;
                const uint2 k4 =
                    reinterpret_cast<const uint2*>(s_k_cur + static_cast<std::size_t>(d) * k_d)[lane];
                const uint2 v4 =
                    reinterpret_cast<const uint2*>(s_v_cur + static_cast<std::size_t>(d) * k_d)[lane];
                if (pos < k_seal_sink) {
                    const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + pos) * k_d;
                    reinterpret_cast<uint2*>(k_sink + off)[lane] = k4;
                    reinterpret_cast<uint2*>(v_sink + off)[lane] = v4;
                } else {
                    const int64_t rslot = (pos - k_seal_sink) & (k_seal_ring - 1);
                    const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d;
                    reinterpret_cast<uint2*>(k_win + off)[lane] = k4;
                    reinterpret_cast<uint2*>(v_win + off)[lane] = v4;
                }
            }
        }
        pdl_launch_dependents();
    }
}

struct ReduceStdBf16 {};
struct ReduceStdFp8 {};
struct ReduceSeal {};
template <class CodecT>
struct ReduceLb {
    using Codec = CodecT;
};

template <class CommitTag>
__global__ void __launch_bounds__(k_pg_nt, 2)
decode_paged_reduce_kernel(DecodePaged p, const float* __restrict__ partials,
                           const uint16_t* __restrict__ kv_cur_stage, int splits, int cap_rows,
                           uint32_t zero_opaque) {
    __shared__ int s_meta[4];

    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const SlotInput s = p.slots_dev[b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = s.draft_tokens;
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int raw_rows = 1 + (s_meta[3] > 0 ? s_meta[3] : 0);
    const int n_rows = clamp_paged_rows(raw_rows, row0, p.max_rows, cap_rows);
    if (slot_id < 0 || row0 < 0 || pos0 < 0 || n_rows <= 0) {
        pdl_launch_dependents();
        return;
    }

    const ActiveSplitPlan sp_plan = plan_decode_paged_active_splits(pos0, splits);
    const int eff_splits = sp_plan.eff_splits;

    for (int d = 0; d < n_rows; ++d) {
        const int row = row0 + d;
        const int pos = pos0 + d;

        if (warp < k_gqa) {
            const int hq = g * k_gqa + warp;
            const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols_full;
            const float sink_l2 = pdl_load_gpu_relaxed_f32(proj_row + k_off_sink + hq) * k_log2e;
            const float* const base = partials +
                (static_cast<std::size_t>(row) * k_hq + static_cast<std::size_t>(hq)) *
                    static_cast<std::size_t>(splits) * k_pstr;

            float mx = sink_l2;
            for (int sp = 0; sp < eff_splits; ++sp) {
                const float2 ml = pdl_load_gpu_relaxed_f32x2(
                    reinterpret_cast<const float2*>(base + static_cast<std::size_t>(sp) * k_pstr +
                                                    k_d));
                if (ml.y > 0.0f) mx = fmaxf(mx, ml.x);
            }
            float l = ex2_approx_ftz(sink_l2 - mx);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sp = 0; sp < eff_splits; ++sp) {
                const float* const src = base + static_cast<std::size_t>(sp) * k_pstr;
                const float2 ml =
                    pdl_load_gpu_relaxed_f32x2(reinterpret_cast<const float2*>(src + k_d));
                if (ml.y <= 0.0f) continue;
                const float f = ex2_approx_ftz(ml.x - mx);
                l += ml.y * f;
                const float4 a =
                    pdl_load_gpu_relaxed_f32x4(reinterpret_cast<const float4*>(src) + lane);
                acc[0] = fmaf(a.x, f, acc[0]);
                acc[1] = fmaf(a.y, f, acc[1]);
                acc[2] = fmaf(a.z, f, acc[2]);
                acc[3] = fmaf(a.w, f, acc[3]);
            }

            auto* const out_ptr = static_cast<__nv_bfloat16*>(p.out) +
                                  (static_cast<int64_t>(row) * k_hq + hq) * k_d;
            if constexpr (std::is_same_v<CommitTag, ReduceStdBf16> ||
                          std::is_same_v<CommitTag, ReduceStdFp8>) {
                const float4 gl = pdl_load_gpu_relaxed_f32x4(
                    reinterpret_cast<const float4*>(proj_row + k_off_gate + hq * k_d) + lane);
                store_gated_bf16x4(make_float4(acc[0], acc[1], acc[2], acc[3]), safe_inv_l(l), gl,
                                   out_ptr + 4 * lane);
            } else if constexpr (std::is_same_v<CommitTag, ReduceSeal>) {
                const float inv_l = safe_inv_l(l);
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[e] *= inv_l;
                unrotate_seal(acc, lane);
                const float4 gl = pdl_load_gpu_relaxed_f32x4(
                    reinterpret_cast<const float4*>(proj_row + k_off_gate + hq * k_d) + lane);
                store_gated_bf16x4(make_float4(acc[0], acc[1], acc[2], acc[3]), 1.0f, gl,
                                   out_ptr + 4 * lane);
            } else {
                using Codec = typename CommitTag::Codec;
                const float inv_l = safe_inv_l(l);
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[e] *= inv_l;
                write_lb_row<Codec>(
                    acc, out_ptr,
                    [&](int dim) {
                        return pdl_load_gpu_relaxed_f32(proj_row + k_off_gate + hq * k_d + dim);
                    },
                    lane);
            }
        } else if (!p.read_only_verify) {
            const int64_t r = static_cast<int64_t>(row);
            const uint2 k_u2 = pdl_load_gpu_relaxed_u2(
                kv_cur_stage + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane);
            const uint2 v_u2 = pdl_load_gpu_relaxed_u2(
                kv_cur_stage + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane);
            if constexpr (std::is_same_v<CommitTag, ReduceSeal>) {
                auto* const k_sink = reinterpret_cast<uint16_t*>(
                    static_cast<char*>(p.k_sink_base) +
                    static_cast<int64_t>(slot_id) * p.sink_slot_stride_bytes);
                auto* const v_sink = reinterpret_cast<uint16_t*>(
                    static_cast<char*>(p.v_sink_base) +
                    static_cast<int64_t>(slot_id) * p.sink_slot_stride_bytes);
                auto* const k_win = reinterpret_cast<uint16_t*>(
                    static_cast<char*>(p.k_win_base) +
                    static_cast<int64_t>(slot_id) * p.win_slot_stride_bytes);
                auto* const v_win = reinterpret_cast<uint16_t*>(
                    static_cast<char*>(p.v_win_base) +
                    static_cast<int64_t>(slot_id) * p.win_slot_stride_bytes);
                if (pos < k_seal_sink) {
                    const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + pos) * k_d;
                    reinterpret_cast<uint2*>(k_sink + off)[lane] = k_u2;
                    reinterpret_cast<uint2*>(v_sink + off)[lane] = v_u2;
                } else {
                    const int64_t rslot = (pos - k_seal_sink) & (k_seal_ring - 1);
                    const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d;
                    reinterpret_cast<uint2*>(k_win + off)[lane] = k_u2;
                    reinterpret_cast<uint2*>(v_win + off)[lane] = v_u2;
                }
            } else {
                const int lp = pos >> 4;
                if (lp >= 0 && lp < p.max_pages_per_slot) {
                    const int32_t* const bt =
                        p.block_tables + static_cast<int64_t>(slot_id) * p.max_pages_per_slot;
                    const int phys = pdl_load_gpu_relaxed_i32(bt + lp);
                    if (phys >= 0) {
                        if constexpr (std::is_same_v<CommitTag, ReduceStdBf16>) {
                            const int64_t sub_off =
                                (static_cast<int64_t>(pos & 15) * k_hkv + g) * k_d;
                            auto* const kd =
                                reinterpret_cast<uint16_t*>(
                                    static_cast<char*>(p.k_cache) +
                                    static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                                sub_off;
                            auto* const vd =
                                reinterpret_cast<uint16_t*>(
                                    static_cast<char*>(p.v_cache) +
                                    static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                                sub_off;
                            reinterpret_cast<uint2*>(kd)[lane] = k_u2;
                            reinterpret_cast<uint2*>(vd)[lane] = v_u2;
                        } else if constexpr (std::is_same_v<CommitTag, ReduceStdFp8>) {
                            const int64_t sub_off =
                                (static_cast<int64_t>(pos & 15) * k_hkv + g) * k_d;
                            auto* const kd =
                                reinterpret_cast<uint8_t*>(
                                    static_cast<char*>(p.k_cache) +
                                    static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                                sub_off;
                            auto* const vd =
                                reinterpret_cast<uint8_t*>(
                                    static_cast<char*>(p.v_cache) +
                                    static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                                sub_off;
                            float kf[4], vf[4];
                            unpack_bf16x4(k_u2, kf);
                            unpack_bf16x4(v_u2, vf);
                            reinterpret_cast<uint32_t*>(kd)[lane] =
                                fp8x::f32x4_to_e4m3x4(kf[0], kf[1], kf[2], kf[3]);
                            reinterpret_cast<uint32_t*>(vd)[lane] =
                                fp8x::f32x4_to_e4m3x4(vf[0], vf[1], vf[2], vf[3]);
                        } else {
                            using Codec = typename CommitTag::Codec;
                            const int sub = pos & 15;
                            char* const k_blk = static_cast<char*>(p.k_cache) +
                                                static_cast<int64_t>(phys) * p.k_page_stride_bytes +
                                                static_cast<int64_t>(g) * Codec::k_key_block_bytes;
                            char* const v_blk = static_cast<char*>(p.v_cache) +
                                                static_cast<int64_t>(phys) * p.v_page_stride_bytes +
                                                static_cast<int64_t>(g) * Codec::k_val_block_bytes;
                            float kf[4], vf[4];
                            unpack_bf16x4(k_u2, kf);
                            unpack_bf16x4(v_u2, vf);
                            Codec::pack_k_warp(kf, lane, sub, k_blk);
                            Codec::pack_v_warp(vf, lane, sub, v_blk);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();
}

struct LaunchContext {
    const DecodePaged& a;
    const DecodePagedPath& path;
    float* partials;
    uint16_t* kv_cur_stage;
    int cap_rows;
    std::size_t kv_cur_smem;
    cudaStream_t cu_stream;
};

template <bool IsFp8>
struct LaunchFullStd {
    const LaunchContext& ctx;

    template <l2::Evict E>
    void operator()(std::integral_constant<l2::Evict, E>) const {
        if (ctx.path.splits > 1) {
            const dim3 grid1(static_cast<unsigned>(ctx.a.bucket_slots),
                             static_cast<unsigned>(k_hkv), static_cast<unsigned>(ctx.path.splits));
            auto fn1 = decode_paged_std_kernel<true, IsFp8, E, true>;
            set_dynamic_smem_once(fn1, ctx.kv_cur_smem);
            CUDA_CHECK(pdl_launch(fn1, grid1, dim3(k_pg_nt), ctx.kv_cur_smem, ctx.cu_stream,
                                  ctx.path.use_pdl, ctx.a, ctx.partials, ctx.kv_cur_stage,
                                  ctx.path.splits, ctx.cap_rows, 0u));
            using Tag = std::conditional_t<IsFp8, ReduceStdFp8, ReduceStdBf16>;
            const dim3 grid2(static_cast<unsigned>(ctx.a.bucket_slots),
                             static_cast<unsigned>(k_hkv));
            auto fn2 = decode_paged_reduce_kernel<Tag>;
            CUDA_CHECK(pdl_launch(fn2, grid2, dim3(k_pg_nt), 0, ctx.cu_stream, ctx.path.use_pdl,
                                  ctx.a, ctx.partials, ctx.kv_cur_stage, ctx.path.splits,
                                  ctx.cap_rows, 0u));
        } else {
            const dim3 grid(static_cast<unsigned>(ctx.a.bucket_slots),
                            static_cast<unsigned>(k_hkv));
            auto fn = decode_paged_std_kernel<true, IsFp8, E, false>;
            set_dynamic_smem_once(fn, ctx.kv_cur_smem);
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_pg_nt), ctx.kv_cur_smem, ctx.cu_stream,
                                  ctx.path.use_pdl, ctx.a, nullptr, nullptr, 1, ctx.cap_rows, 0u));
        }
    }
};

template <int BK, int BV>
struct LaunchSeal {
    const LaunchContext& ctx;

    template <l2::Evict E>
    void operator()(std::integral_constant<l2::Evict, E>) const {
        const std::size_t smem = static_cast<std::size_t>(k_seal_lut_bytes) + ctx.kv_cur_smem;
        if (ctx.path.splits > 1) {
            const dim3 grid1(static_cast<unsigned>(ctx.a.bucket_slots),
                             static_cast<unsigned>(k_hkv), static_cast<unsigned>(ctx.path.splits));
            auto fn1 = decode_paged_seal_kernel<BK, BV, E, true>;
            set_dynamic_smem_once(fn1, smem);
            CUDA_CHECK(pdl_launch(fn1, grid1, dim3(k_pg_nt), smem, ctx.cu_stream, ctx.path.use_pdl,
                                  ctx.a, ctx.partials, ctx.kv_cur_stage, ctx.path.splits,
                                  ctx.cap_rows, 0u));
            const dim3 grid2(static_cast<unsigned>(ctx.a.bucket_slots),
                             static_cast<unsigned>(k_hkv));
            auto fn2 = decode_paged_reduce_kernel<ReduceSeal>;
            CUDA_CHECK(pdl_launch(fn2, grid2, dim3(k_pg_nt), 0, ctx.cu_stream, ctx.path.use_pdl,
                                  ctx.a, ctx.partials, ctx.kv_cur_stage, ctx.path.splits,
                                  ctx.cap_rows, 0u));
        } else {
            const dim3 grid(static_cast<unsigned>(ctx.a.bucket_slots),
                            static_cast<unsigned>(k_hkv));
            auto fn = decode_paged_seal_kernel<BK, BV, E, false>;
            set_dynamic_smem_once(fn, smem);
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_pg_nt), smem, ctx.cu_stream, ctx.path.use_pdl,
                                  ctx.a, nullptr, nullptr, 1, ctx.cap_rows, 0u));
        }
    }
};

template <class Codec>
struct LaunchLb {
    const LaunchContext& ctx;

    template <l2::Evict E>
    void operator()(std::integral_constant<l2::Evict, E>) const {
        const std::size_t n_own_blks = static_cast<std::size_t>(ctx.cap_rows / k_lb_blk);
        const std::size_t smem = n_own_blks * (Codec::k_key_block_bytes + Codec::k_val_block_bytes);
        if (ctx.path.splits > 1) {
            const dim3 grid1(static_cast<unsigned>(ctx.a.bucket_slots),
                             static_cast<unsigned>(k_hkv), static_cast<unsigned>(ctx.path.splits));
            auto fn1 = decode_paged_lb_kernel<Codec, E, true>;
            set_dynamic_smem_once(fn1, smem);
            CUDA_CHECK(pdl_launch(fn1, grid1, dim3(k_pg_nt), smem, ctx.cu_stream, ctx.path.use_pdl,
                                  ctx.a, ctx.partials, ctx.kv_cur_stage, ctx.path.splits,
                                  ctx.cap_rows, 0u));
            const dim3 grid2(static_cast<unsigned>(ctx.a.bucket_slots),
                             static_cast<unsigned>(k_hkv));
            auto fn2 = decode_paged_reduce_kernel<ReduceLb<Codec>>;
            CUDA_CHECK(pdl_launch(fn2, grid2, dim3(k_pg_nt), 0, ctx.cu_stream, ctx.path.use_pdl,
                                  ctx.a, ctx.partials, ctx.kv_cur_stage, ctx.path.splits,
                                  ctx.cap_rows, 0u));
        } else {
            const dim3 grid(static_cast<unsigned>(ctx.a.bucket_slots),
                            static_cast<unsigned>(k_hkv));
            auto fn = decode_paged_lb_kernel<Codec, E, false>;
            set_dynamic_smem_once(fn, smem);
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_pg_nt), smem, ctx.cu_stream, ctx.path.use_pdl,
                                  ctx.a, nullptr, nullptr, 1, ctx.cap_rows, 0u));
        }
    }
};

constexpr ModelConfig paged_kv_cfg() noexcept {
    ModelConfig cfg{};
    cfg.kv_heads = k_hkv;
    cfg.head_dim = k_d;
    return cfg;
}

}  // namespace

void decode_paged_impl(const DecodePaged& args, const gpu::Facts& facts, const gpu::Paths& paths,
                       Stream stream) {
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::decode_paged: invalid bucket_slots");
    SEPPIA_CHECK(args.max_rows >= 0 && args.max_rows <= k_pg_max_rows,
                 "attn::decode_paged: invalid max_rows");
    if (args.bucket_slots == 0 || args.max_rows == 0) return;
    SEPPIA_CHECK(args.shape.is_supported_geom(), "attn::decode_paged: unsupported attention shape");
    const DecodePagedPath path = pick_decode_paged_path(
        args.format, args.bucket_slots, args.max_rows, args.window, args.scratch != nullptr, facts,
        paths, args.shape);
    SEPPIA_CHECK(path.kernel != DecodePagedKernel::none,
                 "attn::decode_paged: unsupported dispatch configuration");
    SEPPIA_CHECK(args.proj && args.slots_dev && args.q_scale && args.r_scale && args.rel_proj &&
                     args.k_conv && args.v_conv && args.conv_k_state_base &&
                     args.conv_v_state_base && args.k_cache && args.v_cache && args.out,
                 "attn::decode_paged: null pointer");
    SEPPIA_CHECK(!(args.scratch == nullptr && args.scratch_bytes > 0),
                 "attn::decode_paged: scratch_bytes > 0 with null scratch");

    const int planned_splits =
        plan_decode_paged_splits(args.bucket_slots, args.max_rows, facts.sms, args.window,
                                 args.shape);
    float* partials = nullptr;
    uint16_t* kv_cur_stage = nullptr;
    if (args.scratch != nullptr) {
        SEPPIA_CHECK(math::is_aligned_16(args.scratch),
                     "attn::decode_paged: scratch must be 16-byte aligned");
        const DecodePagedScratchSpec spec =
            decode_paged_scratch_spec(args.max_rows, planned_splits, args.shape);
        SEPPIA_CHECK(args.scratch_bytes >= spec.total_bytes,
                     "attn::decode_paged: undersized scratch buffer");
        if (path.splits > 1) {
            auto* const base = static_cast<char*>(args.scratch);
            partials = reinterpret_cast<float*>(base + spec.partials_offset_bytes);
            kv_cur_stage = reinterpret_cast<uint16_t*>(base + spec.kv_cur_offset_bytes);
        }
    } else if (args.window == 0 && planned_splits > 1) {
        static std::atomic<bool> noted{false};
        if (!noted.exchange(true, std::memory_order_relaxed)) {
            perf::state().note_engine(
                "decode_paged_no_scratch",
                "attn::decode_paged running single-split without scratch workspace");
        }
    }

    DecodePaged a = args;
    constexpr ModelConfig k_kv_cfg = paged_kv_cfg();
    if (a.k_page_stride_bytes <= 0) {
        a.k_page_stride_bytes = static_cast<int64_t>(kv::k_bytes(a.format, k_pg_page, k_kv_cfg));
    }
    if (a.v_page_stride_bytes <= 0) {
        a.v_page_stride_bytes = static_cast<int64_t>(kv::v_bytes(a.format, k_pg_page, k_kv_cfg));
    }
    if (a.aux_page_stride_bytes <= 0) {
        a.aux_page_stride_bytes =
            static_cast<int64_t>(kv::aux_bytes(a.format, k_pg_page, k_kv_cfg));
    }
    if (a.ring_slot_stride_bytes <= 0) {
        a.ring_slot_stride_bytes = static_cast<int64_t>(k_window) * k_hkv * k_d * sizeof(uint16_t);
    }

    auto cu_stream = static_cast<cudaStream_t>(stream);
    const int cap_rows = math::align_up(a.max_rows, k_pg_tile_rows);
    const std::size_t kv_cur_smem =
        static_cast<std::size_t>(cap_rows) * 2u * k_d * sizeof(uint16_t);
    const LaunchContext ctx{a, path, partials, kv_cur_stage, cap_rows, kv_cur_smem, cu_stream};

    auto require_full = [&]() {
        SEPPIA_CHECK(a.block_tables && a.max_pages_per_slot > 0,
                     "attn::decode_paged: full layer requires block_tables");
    };
    auto require_sealed = [&]() {
        require_full();
        SEPPIA_CHECK(a.aux_cache && a.k_sink_base && a.v_sink_base && a.k_win_base && a.v_win_base,
                     "attn::decode_paged: sealed format requires aux/sink/win");
    };

    switch (path.kernel) {
        case DecodePagedKernel::none:
            SEPPIA_CHECK(false, "attn::decode_paged: unsupported dispatch configuration");
            return;
        case DecodePagedKernel::sliding_bf16: {
            SEPPIA_CHECK(a.kpos_base != nullptr,
                         "attn::decode_paged: sliding requires bf16 + kpos_base");
            const dim3 grid(static_cast<unsigned>(a.bucket_slots), static_cast<unsigned>(k_hkv));
            auto fn = decode_paged_std_kernel<false, false, l2::Evict::none, false>;
            set_dynamic_smem_once(fn, kv_cur_smem);
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_pg_nt), kv_cur_smem, cu_stream, path.use_pdl, a,
                                  nullptr, nullptr, 1, cap_rows, 0u));
            return;
        }
        case DecodePagedKernel::full_bf16:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchFullStd<false>{ctx});
            return;
        case DecodePagedKernel::full_fp8:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchFullStd<true>{ctx});
            return;
        case DecodePagedKernel::seal4:
            require_sealed();
            l2::dispatch_evict(path.l2_evict_first, LaunchSeal<4, 4>{ctx});
            return;
        case DecodePagedKernel::seal42:
            require_sealed();
            l2::dispatch_evict(path.l2_evict_first, LaunchSeal<4, 2>{ctx});
            return;
        case DecodePagedKernel::seal3:
            require_sealed();
            l2::dispatch_evict(path.l2_evict_first, LaunchSeal<3, 3>{ctx});
            return;
        case DecodePagedKernel::seal2:
            require_sealed();
            l2::dispatch_evict(path.l2_evict_first, LaunchSeal<2, 2>{ctx});
            return;
        case DecodePagedKernel::lb_int8:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchLb<KvCodec<kv::Format::int8>>{ctx});
            return;
        case DecodePagedKernel::lb_k8v4:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchLb<KvCodec<kv::Format::k8v4>>{ctx});
            return;
        case DecodePagedKernel::lb_int4:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchLb<KvCodec<kv::Format::int4>>{ctx});
            return;
        case DecodePagedKernel::lb_fp4:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchLb<KvCodec<kv::Format::fp4>>{ctx});
            return;
        case DecodePagedKernel::lb_tq4:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchLb<KvCodec<kv::Format::tq4>>{ctx});
            return;
        case DecodePagedKernel::lb_tq3:
            require_full();
            l2::dispatch_evict(path.l2_evict_first, LaunchLb<KvCodec<kv::Format::tq3>>{ctx});
            return;
    }
}

}  // namespace seppia::kernels::attn::detail
