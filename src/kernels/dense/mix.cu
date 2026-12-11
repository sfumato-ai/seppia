#include "kernels/dense/reduce.cuh"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_ref_w = k_h / 4 / 32;
constexpr int k_mix_t_pf = k_ref_w * 32;
constexpr int k_mix_t_dec = 192;
constexpr int k_experts = 128;
constexpr int k_l2_nw = 9;
constexpr int k_l2_nt = 32 * k_l2_nw;
constexpr int k_l2_grps = k_l2_nt / 8;
static_assert(k_h % k_l2_nt == 0 && k_h / k_l2_nt == 8);
static_assert(k_ref_w % k_l2_nw == 0 && k_mix_t_pf == 576);

struct MixKernelArgs {
    const float* const* blocks;
    const float* base;
    const float* write;
    edit::Visit visit;
    float* partial;
    const float* queries;
    const float* norm_w;
    __nv_bfloat16* out_bf16;
    float* out_f32;
    __nv_bfloat16* new_bf16;
    int64_t new_bf16_stride;
    __nv_bfloat16* out_copy;
    int64_t out_copy_stride;
    MixRowCopy copies[2];
    int m;
    uint32_t zero_opaque;
};

struct GateL2Args {
    const float* h;
    bool h_shared;
    const float* msg;
    const void* w_down;
    const void* w_forget;
    const void* w_gain;
    const float* w_down_scales;
    const float* w_forget_scales;
    const float* w_gain_scales;
    const float* norm_w;
    __nv_bfloat16* out_bf16;
    float* out_f32;
    float* ws_down;
    float* ws_ss;
    uint32_t zero_opaque;
};

template <weights::DenseFormat Fmt>
struct GateFmtTraits {
    static constexpr bool k_is_bf16 = (Fmt == weights::DenseFormat::bf16);
    static constexpr std::size_t k_elem_bytes = k_is_bf16 ? sizeof(uint16_t) : std::size_t{1};
    using Vec8 = std::conditional_t<k_is_bf16, uint4, uint2>;

    __device__ __forceinline__ static constexpr float scale_unit() noexcept {
        return (Fmt == weights::DenseFormat::int8) ? k_int8_sm_unit : 1.0f;
    }

    template <l2::Evict Evict>
    __device__ __forceinline__ static Vec8 load8(const void* base, std::size_t elem_off,
                                                 uint64_t wpol) {
        const auto* ptr = static_cast<const uint8_t*>(base) + elem_off * k_elem_bytes;
        if constexpr (k_is_bf16) {
            return l2::ld_stream_256b<Evict>(ptr, wpol);
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint2 r;
            if constexpr (l2::k_hinted<Evict>) {
                asm volatile(
                    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                    : "=r"(r.x), "=r"(r.y)
                    : "l"(ptr), "l"(wpol));
            } else {
                asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                             : "=r"(r.x), "=r"(r.y)
                             : "l"(ptr));
            }
            return r;
#else
            return l2::ld_stream_u2<Evict>(ptr, wpol);
#endif
        }
    }

    __device__ __forceinline__ static void unpack8(const Vec8& v, float (&out)[8]) {
        if constexpr (k_is_bf16) {
            unpack_bf16x8(v, out);
        } else if constexpr (Fmt == weights::DenseFormat::int8) {
            const uint32_t lo0 = i8_sm_lo_to_bf16x2(v.x);
            const uint32_t hi0 = i8_sm_hi_to_bf16x2(v.x);
            const uint32_t lo1 = i8_sm_lo_to_bf16x2(v.y);
            const uint32_t hi1 = i8_sm_hi_to_bf16x2(v.y);
            out[0] = bf16_lo_to_f32(lo0);
            out[1] = bf16_hi_to_f32(lo0);
            out[2] = bf16_lo_to_f32(hi0);
            out[3] = bf16_hi_to_f32(hi0);
            out[4] = bf16_lo_to_f32(lo1);
            out[5] = bf16_hi_to_f32(lo1);
            out[6] = bf16_lo_to_f32(hi1);
            out[7] = bf16_hi_to_f32(hi1);
        } else {
            fp8x::unpack_e4m3x4(v.x, out + 0);
            fp8x::unpack_e4m3x4(v.y, out + 4);
        }
    }

    __device__ __forceinline__ static float load_scale(const float* scales, std::size_t row) {
        if constexpr (k_is_bf16) {
            (void)scales;
            (void)row;
            return 1.0f;
        } else {
            return __ldg(scales + row) * scale_unit();
        }
    }
};

struct RouterL2Args {
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    const float* bias;
    int* idx;
    float* wts;
    float* ws_logits;
    uint32_t zero_opaque;
};

__device__ __forceinline__ float4 u4_to_f4(uint4 u) {
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

// Explicit FMA order matches reference kernel rounding bit-for-bit on output RMS norms.
__device__ __forceinline__ float sumsq4(float4 a) {
    return __fmaf_rn(a.w, a.w, __fmaf_rn(a.z, a.z, __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y))));
}

__device__ __forceinline__ float sumsq4_fma(float4 v) {
    return fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
}

__device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

template <int Ns>
__device__ __forceinline__ void softmax_weights(const float* scores, const float (&rinv)[Ns],
                                                float (&pr)[Ns]) {
    constexpr float k_inv_sqrt_h = 1.0f / 48.0f;
    float lg[Ns];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < Ns; ++i) {
        lg[i] = scores[i] * rinv[i] * k_inv_sqrt_h;
        mx = fmaxf(mx, lg[i]);
    }
    float den = 0.0f;
#pragma unroll
    for (int i = 0; i < Ns; ++i) {
        lg[i] = expf(lg[i] - mx);
        den += lg[i];
    }
#pragma unroll
    for (int i = 0; i < Ns; ++i) pr[i] = lg[i] / den;
}

template <int Kw, int N>
__device__ __forceinline__ void mix_sum_part(float (&v)[N], float* scratch, int u) {
    constexpr int k_s = block_sum_slots<N>();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rw = (static_cast<int>(threadIdx.x) >> 5) + u * Kw;
    if constexpr (k_s == N) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = group_reduce_sum<32>(v[i]);
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < N; ++i) scratch[rw * N + i] = v[i];
        }
    } else {
        scratch[rw * 32 + lane] = reduce_scatter<32, N>(v);
    }
}

template <int N>
__device__ __forceinline__ void mix_sum_total(float (&out)[N], const float* scratch) {
    constexpr int k_s = block_sum_slots<N>();
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float s = 0.0f;
    if (lane < N) {
#pragma unroll
        for (int w = 0; w < k_ref_w; ++w) s += scratch[w * k_s + lane];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = __shfl_sync(0xFFFFFFFFu, s, i);
}

template <int Threads, int Ns, int Q, bool HasCopies, bool HasEdit, bool HasOutBf16,
          bool WriteNormBf16, bool LaunchDep, bool LocalOut = false>
__device__ __forceinline__ void mix_token(const MixKernelArgs& a, int m, float* red1, float* red2,
                                          float* red3, __nv_bfloat16* norm_bf16_dst = nullptr,
                                          std::size_t norm_bf16_slab_stride = 0,
                                          int norm_bf16_max_q = Q, bool do_global = true,
                                          __nv_bfloat16* local_bf16 = nullptr,
                                          float* local_f32 = nullptr) {
    static_assert(Threads == 192 || Threads == 288);
    constexpr int k_w = Threads / 32;
    constexpr int k_v = k_ref_w / k_w;
    constexpr bool k_skip = (Ns == 1 && Q == 1);
    constexpr int k_nv = Ns + Q * Ns;
    constexpr bool k_prefetch_q = !k_skip && (Threads == 192 || Q == 1);
    constexpr bool k_prefetch_g = HasOutBf16 && (Threads == 192 || Q == 1);
    const int t = static_cast<int>(threadIdx.x);
    const std::size_t row = static_cast<std::size_t>(m) * k_h;
    auto ld4 = [](const float* p) { return *reinterpret_cast<const float4*>(p); };
    auto ldg4 = [](const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); };
    auto ch = [t](int u) { return 4 * (t + u * Threads); };

    const bool has_abl = HasEdit && a.visit.has_ablation() && a.visit.ablation_dir != nullptr;
    const bool has_det = HasEdit && has_abl && a.visit.ablation == edit::AblationKind::detected &&
                         a.visit.ablation_detector != nullptr;
    const bool has_steer = HasEdit && a.visit.has_steer();

    float4 s[Ns][k_v];
    float4 q[k_prefetch_q ? Q : 1][k_prefetch_q ? k_v : 1];
    float4 g4[k_prefetch_g ? Q : 1][k_prefetch_g ? k_v : 1];
    float4 r4[HasEdit ? k_v : 1];
    const float* bp[Ns > 1 ? Ns - 1 : 1];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) bp[i] = a.blocks[i];

    float aw = 0.0f, ac = 0.0f, alo = 0.0f, atau = 0.0f;
#pragma unroll
    for (int u = 0; u < k_v; ++u) {
        if constexpr (k_prefetch_q) {
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                q[j][u] = ldg4(a.queries + static_cast<std::size_t>(j) * k_h + ch(u));
            }
        }
        if constexpr (HasEdit) {
            r4[u] = has_abl ? ldg4(a.visit.ablation_dir + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if constexpr (k_prefetch_g) {
            if (a.out_bf16) {
#pragma unroll
                for (int j = 0; j < Q; ++j) {
                    g4[j][u] = ldg4(a.norm_w + static_cast<std::size_t>(j) * k_h + ch(u));
                }
            }
        }
    }
    if constexpr (HasEdit) {
        if (has_abl) {
            const float4 ap = __ldg(reinterpret_cast<const float4*>(a.visit.ablation_params));
            aw = ap.x;
            ac = ap.y;
            alo = ap.z;
            atau = ap.w;
        }
    }

    pdl_wait_fenced(a.zero_opaque);
    if constexpr (LaunchDep) pdl_launch_dependents();

    constexpr int k_cpt = (Threads == 192) ? 2 : 1;
    uint4 cv[HasCopies ? 2 : 1][HasCopies ? k_cpt : 1];
    if constexpr (HasCopies) {
        if (do_global) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const MixRowCopy& cp = a.copies[c];
                if (!cp.dst) continue;
                const float* src = cp.src + m * cp.src_stride;
#pragma unroll
                for (int j = 0; j < k_cpt; ++j) {
                    if (t + j * Threads < cp.cols / 4) {
                        cv[c][j] = pdl_load_dep_u4(src + 4 * (t + j * Threads));
                    }
                }
            }
        }
    }

    float4 nw[k_v];
    float4 y[k_v];
#pragma unroll
    for (int u = 0; u < k_v; ++u) {
#pragma unroll
        for (int i = 0; i < Ns - 1; ++i) s[i][u] = ld4(bp[i] + row + ch(u));
        nw[u] = a.base ? ld4(a.base + row + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a.write) y[u] = ld4(a.write + row + ch(u));
    }

    if constexpr (HasCopies) {
        if (do_global) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const MixRowCopy& cp = a.copies[c];
                if (!cp.dst) continue;
                const auto* src = reinterpret_cast<const float4*>(cp.src + m * cp.src_stride);
                auto* dst = reinterpret_cast<float4*>(cp.dst + m * cp.dst_stride);
#pragma unroll
                for (int j = 0; j < k_cpt; ++j) {
                    if (t + j * Threads < cp.cols / 4) {
                        *reinterpret_cast<uint4*>(dst + t + j * Threads) = cv[c][j];
                    }
                }
                for (int k = t + k_cpt * Threads; k < cp.cols / 4; k += Threads) dst[k] = src[k];
            }
        }
    }

    if (a.write) {
        if constexpr (HasEdit) {
            if (has_abl) {
                float coeff = 0.0f;
                if (has_det) {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        const float4 dt = ldg4(a.visit.ablation_detector + ch(u));
                        float d[2] = {dot4(y[u], r4[u]), dot4(y[u], dt)};
                        mix_sum_part<k_w>(d, red1, u);
                    }
                    float d[2];
                    mix_sum_total<2>(d, red1);
                    coeff = (d[1] > atau) ? (aw * fmaxf(d[0] - ac, alo)) : 0.0f;
                } else {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        float d[1] = {dot4(y[u], r4[u])};
                        mix_sum_part<k_w>(d, red1, u);
                    }
                    float d[1];
                    mix_sum_total<1>(d, red1);
                    coeff = aw * fmaxf(d[0] - ac, alo);
                }
#pragma unroll
                for (int u = 0; u < k_v; ++u) {
                    const float4 r = r4[u];
                    y[u] = make_float4(y[u].x - coeff * r.x, y[u].y - coeff * r.y,
                                       y[u].z - coeff * r.z, y[u].w - coeff * r.w);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            if (a.base) {
                nw[u] = make_float4(nw[u].x + y[u].x, nw[u].y + y[u].y,
                                    nw[u].z + y[u].z, nw[u].w + y[u].w);
            } else {
                nw[u] = y[u];
            }
        }
    }

    if constexpr (HasEdit) {
        if (has_steer) {
            const float sa = a.visit.steer_alpha;
#pragma unroll
            for (int u = 0; u < k_v; ++u) {
                const float4 st = ldg4(a.visit.steer_vec + ch(u));
                nw[u] = make_float4(nw[u].x + sa * st.x, nw[u].y + sa * st.y,
                                    nw[u].z + sa * st.z, nw[u].w + sa * st.w);
            }
        }
    }

    if (do_global) {
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            if (a.partial) *reinterpret_cast<float4*>(a.partial + row + ch(u)) = nw[u];
            if (a.new_bf16) store_bf16x4(a.new_bf16 + m * a.new_bf16_stride + ch(u), nw[u]);
        }
    }

    if constexpr (k_skip) {
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            float ss[1] = {sumsq4(nw[u])};
            mix_sum_part<k_w>(ss, red3, u);
        }
        float ss[1];
        mix_sum_total<1>(ss, red3);
        const float rinv = rsqrtf(ss[0] / k_h + k_eps);
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            if (do_global && a.out_f32) *reinterpret_cast<float4*>(a.out_f32 + row + ch(u)) = nw[u];
            if constexpr (LocalOut) {
                if (local_f32) *reinterpret_cast<float4*>(local_f32 + ch(u)) = nw[u];
            }
            if constexpr (HasOutBf16) {
                if (a.out_bf16) {
                    const float4 g =
                        k_prefetch_g ? g4[0][u] : ldg4(a.norm_w + ch(u));
                    const float4 n = scale4(nw[u], rinv);
                    const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                    if (do_global) {
                        store_bf16x4(a.out_bf16 + row + ch(u), o);
                        if (a.out_copy) store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
                    }
                    if constexpr (LocalOut) {
                        if (local_bf16) store_bf16x4(local_bf16 + ch(u), o);
                    }
                }
            }
            if constexpr (WriteNormBf16) {
                const float4 n = scale4(nw[u], rinv);
                if constexpr (LocalOut) {
                    if (local_bf16) store_bf16x4(local_bf16 + ch(u), n);
                } else {
                    store_bf16x4(norm_bf16_dst + row + ch(u), n);
                }
            }
        }
        return;
    } else {
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            s[Ns - 1][u] = nw[u];
            float p[k_nv];
#pragma unroll
            for (int i = 0; i < Ns; ++i) p[i] = dot4(s[i][u], s[i][u]);
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                const float4 qj = k_prefetch_q
                                      ? q[j][u]
                                      : ldg4(a.queries + static_cast<std::size_t>(j) * k_h + ch(u));
#pragma unroll
                for (int i = 0; i < Ns; ++i) p[Ns + j * Ns + i] = dot4(qj, s[i][u]);
            }
            mix_sum_part<k_w>(p, red2, u);
        }
        float v[k_nv];
        mix_sum_total<k_nv>(v, red2);

        float rinv[Ns];
#pragma unroll
        for (int i = 0; i < Ns; ++i) {
            rinv[i] = rsqrtf(v[i] / k_h + k_eps);
#pragma unroll
            for (int u = 0; u < k_v; ++u) s[i][u] = scale4(s[i][u], rinv[i]);
        }
        {
            float4 mixed[Q][k_v];
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                float pr[Ns];
                softmax_weights<Ns>(v + Ns + j * Ns, rinv, pr);
#pragma unroll
                for (int u = 0; u < k_v; ++u) {
                    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int i = 0; i < Ns; ++i) {
                        o = make_float4(o.x + pr[i] * s[i][u].x, o.y + pr[i] * s[i][u].y,
                                        o.z + pr[i] * s[i][u].z, o.w + pr[i] * s[i][u].w);
                    }
                    mixed[j][u] = o;
                }
            }
            if (do_global && a.out_f32) {
#pragma unroll
                for (int j = 0; j < Q; ++j) {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        *reinterpret_cast<float4*>(a.out_f32 +
                                                   static_cast<std::size_t>(j) * a.m * k_h + row +
                                                   ch(u)) = mixed[j][u];
                    }
                }
            }
            if constexpr (LocalOut) {
                if (local_f32) {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        *reinterpret_cast<float4*>(local_f32 + ch(u)) = mixed[0][u];
                    }
                }
            }
            if constexpr (HasOutBf16 || WriteNormBf16) {
                if constexpr (HasOutBf16 && !WriteNormBf16) {
                    if (!a.out_bf16) return;
                }
    #pragma unroll
                for (int u = 0; u < k_v; ++u) {
                    float p[Q];
    #pragma unroll
                    for (int j = 0; j < Q; ++j) p[j] = sumsq4(mixed[j][u]);
                    mix_sum_part<k_w>(p, red3, u);
                }
                float ms[Q];
                mix_sum_total<Q>(ms, red3);
    #pragma unroll
                for (int j = 0; j < Q; ++j) {
                    const float r = rsqrtf(ms[j] / k_h + k_eps);
                    if constexpr (HasOutBf16) {
#pragma unroll
                        for (int u = 0; u < k_v; ++u) {
                            const float4 g =
                                k_prefetch_g
                                    ? g4[j][u]
                                    : ldg4(a.norm_w + static_cast<std::size_t>(j) * k_h + ch(u));
                            const float4 n = scale4(mixed[j][u], r);
                            const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                            if (do_global) {
                                store_bf16x4(
                                    a.out_bf16 + static_cast<std::size_t>(j) * a.m * k_h + row + ch(u), o);
                                if (j == 0 && a.out_copy) {
                                    store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
                                }
                            }
                            if constexpr (LocalOut) {
                                if (j == 0 && local_bf16) store_bf16x4(local_bf16 + ch(u), o);
                            }
                        }
                    }
                    if constexpr (WriteNormBf16) {
                        if (j < norm_bf16_max_q) {
    #pragma unroll
                            for (int u = 0; u < k_v; ++u) {
                                const float4 n = scale4(mixed[j][u], r);
                                if constexpr (LocalOut) {
                                    if (j == 0 && local_bf16) store_bf16x4(local_bf16 + ch(u), n);
                                } else {
                                    store_bf16x4(norm_bf16_dst +
                                                     static_cast<std::size_t>(j) * norm_bf16_slab_stride +
                                                     row + ch(u),
                                                 n);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int Ns, int Q, bool HasOutBf16, bool HasOutF32>
__device__ __forceinline__ void mix_prefill_one(const MixKernelArgs& a, int m,
                                                const float* const (&bp)[Ns > 1 ? Ns - 1 : 1],
                                                uint64_t pol_first, float* red2, float* red3) {
    constexpr bool k_skip = (Ns == 1 && Q == 1);
    constexpr int k_nv = Ns + Q * Ns;
    constexpr bool k_evict_out_f32 = HasOutF32 && (Q >= 3);
    const int t = static_cast<int>(threadIdx.x);
    const int ch = 4 * t;
    const std::size_t row = static_cast<std::size_t>(m) * k_h;

    float4 s[Ns];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) {
        s[i] = u4_to_f4(l2::ld_stream_256b<l2::Evict::none>(bp[i] + row + ch, 0));
    }
    float4 nw = a.base ? u4_to_f4(l2::ld_stream_256b<l2::Evict::none>(a.base + row + ch, 0))
                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (a.write) {
        const float4 y =
            u4_to_f4(l2::ld_stream_256b<l2::Evict::first>(a.write + row + ch, pol_first));
        nw = a.base ? make_float4(nw.x + y.x, nw.y + y.y, nw.z + y.z, nw.w + y.w) : y;
    }
    if (a.partial) *reinterpret_cast<float4*>(a.partial + row + ch) = nw;

    if constexpr (k_skip) {
        if constexpr (HasOutF32) *reinterpret_cast<float4*>(a.out_f32 + row + ch) = nw;
        if constexpr (HasOutBf16) {
            float ss[1] = {sumsq4(nw)};
            mix_sum_part<k_ref_w>(ss, red3, 0);
            mix_sum_total<1>(ss, red3);
            const float rinv = rsqrtf(ss[0] / k_h + k_eps);
            const float4 g = __ldg(reinterpret_cast<const float4*>(a.norm_w + ch));
            const float4 n = scale4(nw, rinv);
            store_bf16x4(a.out_bf16 + row + ch,
                         make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w));
        }
        return;
    } else {
        s[Ns - 1] = nw;
        float p[k_nv];
#pragma unroll
        for (int i = 0; i < Ns; ++i) p[i] = dot4(s[i], s[i]);
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            const float4 qj = __ldg(
                reinterpret_cast<const float4*>(a.queries + static_cast<std::size_t>(j) * k_h + ch));
#pragma unroll
            for (int i = 0; i < Ns; ++i) p[Ns + j * Ns + i] = dot4(qj, s[i]);
        }
        mix_sum_part<k_ref_w>(p, red2, 0);
        float v[k_nv];
        mix_sum_total<k_nv>(v, red2);

        float rinv[Ns];
#pragma unroll
        for (int i = 0; i < Ns; ++i) {
            rinv[i] = rsqrtf(v[i] / k_h + k_eps);
            s[i] = scale4(s[i], rinv[i]);
        }
        float4 mixed[HasOutBf16 ? Q : 1];
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            float pr[Ns];
            softmax_weights<Ns>(v + Ns + j * Ns, rinv, pr);
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < Ns; ++i) {
                o = make_float4(o.x + pr[i] * s[i].x, o.y + pr[i] * s[i].y,
                                o.z + pr[i] * s[i].z, o.w + pr[i] * s[i].w);
            }
            if constexpr (HasOutBf16) mixed[j] = o;
            if constexpr (HasOutF32) {
                float* dst = a.out_f32 + static_cast<std::size_t>(j) * a.m * k_h + row + ch;
                if constexpr (!HasOutBf16 && k_evict_out_f32) {
                    const uint4 u = make_uint4(__float_as_uint(o.x), __float_as_uint(o.y),
                                               __float_as_uint(o.z), __float_as_uint(o.w));
                    l2::st16<l2::Evict::first>(dst, u, pol_first);
                } else {
                    *reinterpret_cast<float4*>(dst) = o;
                }
            }
        }
        if constexpr (HasOutBf16) {
            float ps[Q];
#pragma unroll
            for (int j = 0; j < Q; ++j) ps[j] = sumsq4(mixed[j]);
            mix_sum_part<k_ref_w>(ps, red3, 0);
            float ms[Q];
            mix_sum_total<Q>(ms, red3);
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                const float r = rsqrtf(ms[j] / k_h + k_eps);
                const float4 g = __ldg(
                    reinterpret_cast<const float4*>(a.norm_w + static_cast<std::size_t>(j) * k_h + ch));
                const float4 n = scale4(mixed[j], r);
                store_bf16x4(
                    a.out_bf16 + static_cast<std::size_t>(j) * a.m * k_h + row + ch,
                    make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w));
            }
        }
    }
}

template <int Ns, int Q, bool HasOutBf16, bool HasOutF32>
__global__ void __launch_bounds__(k_mix_t_pf) mix_prefill_kernel(MixKernelArgs a) {
    constexpr bool k_skip = (Ns == 1 && Q == 1);
    constexpr int k_nv = Ns + Q * Ns;
    __shared__ float red2[k_skip ? 1 : k_ref_w * block_sum_slots<k_nv>()];
    __shared__ float red3[HasOutBf16 ? k_ref_w * block_sum_slots<Q>() : 1];
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const float* bp[Ns > 1 ? Ns - 1 : 1];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) bp[i] = a.blocks[i];
    const int m = static_cast<int>(blockIdx.x);
    if (m < a.m) {
        mix_prefill_one<Ns, Q, HasOutBf16, HasOutF32>(a, m, bp, pol_first, red2, red3);
    }
}

template <int Ns, int Q>
__global__ void __launch_bounds__(k_mix_t_pf) mix_pair_prefill_kernel(MixKernelArgs a, MixKernelArgs b) {
    __shared__ float red2[k_ref_w * 32];
    __shared__ float red3[1];
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const float* bpa[Ns > 1 ? Ns - 1 : 1];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) bpa[i] = a.blocks[i];
    const float* bpb[1] = {b.blocks[0]};
    const int idx = static_cast<int>(blockIdx.x);
    if (idx < a.m) {
        mix_prefill_one<Ns, Q, false, true>(a, idx, bpa, pol_first, red2, red3);
    } else if (idx < 2 * a.m) {
        mix_prefill_one<2, 4, false, true>(b, idx - a.m, bpb, pol_first, red2, red3);
    }
}

template <int M>
__device__ __forceinline__ float reduce_scatter_8(const float (&in)[M]) {
    constexpr int k_pow2 = pow2_ceil(M);
    static_assert(k_pow2 <= 8);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    float t[k_pow2];
#pragma unroll
    for (int i = 0; i < k_pow2; ++i) t[i] = i < M ? in[i] : 0.0f;
#pragma unroll
    for (int o = 4; o >= k_pow2; o >>= 1) {
#pragma unroll
        for (int i = 0; i < k_pow2; ++i) t[i] += __shfl_xor_sync(0xFFFFFFFFu, t[i], o);
    }
    transpose_stage<k_pow2 / 2>(t, 0xFFFFFFFFu, sub);
    return t[0];
}

template <int M>
__device__ __forceinline__ float dot_gall_f32_reduce8(const float (&w)[8],
                                                      const float (*gall)[k_gate_rank], int sub) {
    float d[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float4 g0 = *reinterpret_cast<const float4*>(&gall[m][sub * 8]);
        const float4 g1 = *reinterpret_cast<const float4*>(&gall[m][sub * 8 + 4]);
        d[m] = fmaf(w[0], g0.x,
                    fmaf(w[1], g0.y,
                         fmaf(w[2], g0.z,
                              fmaf(w[3], g0.w,
                                   fmaf(w[4], g1.x,
                                        fmaf(w[5], g1.y, fmaf(w[6], g1.z, w[7] * g1.w)))))));
    }
    return reduce_scatter_8<M>(d);
}

template <weights::DenseFormat Fmt, int M>
__device__ __forceinline__ float dot_gall_reduce8(const typename GateFmtTraits<Fmt>::Vec8& u,
                                                  const float (*gall)[k_gate_rank], int sub) {
    float w[8];
    GateFmtTraits<Fmt>::unpack8(u, w);
    return dot_gall_f32_reduce8<M>(w, gall, sub);
}

template <int B>
__host__ __device__ constexpr int gate_counter_base() noexcept {
    if constexpr (B == 128) return 14;
    if constexpr (B == 64) return 8;
    if constexpr (B == 32) return 16;
    return 24;
}

template <int Cl>
__host__ __device__ constexpr int router_counter_slot() noexcept {
    if constexpr (Cl == 128) return 1;
    if constexpr (Cl == 64) return 2;
    if constexpr (Cl == 32) return 3;
    return 4;
}

template <int Cl>
__host__ __device__ constexpr int mix_router_counter_slot() noexcept {
    if constexpr (Cl == 128) return 5;
    if constexpr (Cl == 64) return 6;
    return 33;
}

template <int B>
__host__ __device__ constexpr int mix_pair_gates_counter_base() noexcept {
    if constexpr (B == 64) return 55;
    if constexpr (B == 32) return 36;
    return 49;
}

template <int B>
__device__ __forceinline__ bool barrier_arrive_mono(uint32_t* cnt, uint32_t& target) {
    static_assert((B & (B - 1)) == 0);
    __syncthreads();
    bool is_last = false;
    if (threadIdx.x == 0) {
        uint32_t ticket;
        // Release-acquire orders prior CTA writes and identifies the B-th arriver.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt)
                     : "memory");
        target = (ticket & ~static_cast<uint32_t>(B - 1)) + static_cast<uint32_t>(B);
        is_last = (ticket + 1u == target);
    }
    return is_last;
}

__device__ __forceinline__ void barrier_wait(uint32_t* cnt, uint32_t target) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        do {
            // Acquire scope orders subsequent cross-CTA reads after all arrivals.
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(cnt) : "memory");
        } while (static_cast<int32_t>(cur - target) < 0);
    }
    __syncthreads();
}

__device__ __forceinline__ void release_prod_counter(uint32_t* cnt_prod) {
    __syncthreads();
    if (threadIdx.x == 0) {
        // Release atomic flushes producer stores to L2 for downstream L2 consumer CTAs.
        asm volatile("atom.add.release.gpu.global.u32 _, [%0], 1;" :: "l"(cnt_prod) : "memory");
    }
}

__device__ __forceinline__ void round_bf16x8(float4 a, float4 b, float s, float (&out)[8]) {
    out[0] = round_bf16(a.x * s);
    out[1] = round_bf16(a.y * s);
    out[2] = round_bf16(a.z * s);
    out[3] = round_bf16(a.w * s);
    out[4] = round_bf16(b.x * s);
    out[5] = round_bf16(b.y * s);
    out[6] = round_bf16(b.z * s);
    out[7] = round_bf16(b.w * s);
}

__device__ __forceinline__ void wait_producers(uint32_t* cnt_prod, uint32_t expected) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        do {
            // Acquire scope makes all producer stores visible in L2 before consumer loads.
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(cnt_prod) : "memory");
        } while (cur < expected);
    }
    __syncthreads();
}

template <int Cl>
__device__ __forceinline__ bool arrive_last_cta_mono(uint32_t* cnt, uint32_t& s_last) {
    static_assert((Cl & (Cl - 1)) == 0);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders all prior ws_logits stores before last-CTA reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt)
                     : "memory");
        s_last = ((ticket & static_cast<uint32_t>(Cl - 1)) == static_cast<uint32_t>(Cl - 1)) ? 1u : 0u;
    }
    __syncthreads();
    return s_last != 0u;
}

__device__ __forceinline__ float dot_f32x8(const float (&a)[8], const float (&b)[8]) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s = fmaf(a[i], b[i], s);
    return s;
}

__device__ __forceinline__ float sum_l2_warps(const float* red, int slot, int stride = 32) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < k_l2_nw; ++w) s += red[w * stride + slot];
    return s;
}

template <int Rpc, l2::Evict Evict>
__device__ __forceinline__ void prefetch_router_weights(const __nv_bfloat16* w, int e0, int col,
                                                        uint64_t wpol, uint4 (&wv)[Rpc]) {
#pragma unroll
    for (int r = 0; r < Rpc; ++r) {
        wv[r] = l2::ld_stream_256b<Evict>(w + static_cast<std::size_t>(e0 + r) * k_h + col, wpol);
    }
}

template <int Cl, int M, bool UseCgX>
__device__ __forceinline__ void router_dot_finish(const RouterL2Args& rt, int rank,
                                                  const __nv_bfloat16* x_src,
                                                  const uint4 (&wv)[k_experts / Cl], float* red,
                                                  uint32_t* cnt_rt, uint32_t& s_last,
                                                  uint32_t* cnt_prod_to_reset) {
    constexpr int k_rpc = k_experts / Cl;
    constexpr int k_n = k_rpc * M;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int col = t * 8;
    const int e0 = rank * k_rpc;

    float acc[k_n];
    if constexpr (M == 1) {
        const auto* xp = reinterpret_cast<const uint4*>(x_src + col);
        const uint4 xv = UseCgX ? __ldcg(xp) : *xp;
        float xf[8];
        unpack_bf16x8(xv, xf);
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            float wf[8];
            unpack_bf16x8(wv[r], wf);
            acc[r] = dot_f32x8(wf, xf);
        }
    } else {
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            float wf[8];
            unpack_bf16x8(wv[r], wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const auto* xp =
                    reinterpret_cast<const uint4*>(x_src + static_cast<std::size_t>(m) * k_h + col);
                const uint4 xv = UseCgX ? __ldcg(xp) : *xp;
                float xf[8];
                unpack_bf16x8(xv, xf);
                acc[r * M + m] = dot_f32x8(wf, xf);
            }
        }
    }

    reduce_to_smem<k_n>(acc, red, warp, lane);
    if (t < k_n) {
        const int r = t / M;
        const int m = t % M;
        __stcg(rt.ws_logits + m * k_experts + e0 + r, sum_l2_warps(red, t));
    }

    if (!arrive_last_cta_mono<Cl>(cnt_rt, s_last)) return;
    if (cnt_prod_to_reset && t == 0) *cnt_prod_to_reset = 0u;
    pdl_launch_dependents();

    if (warp < M) {
        warp_select_top8<true>(warp, rt.ws_logits + warp * k_experts, rt.bias, rt.idx, rt.wts);
    }
}

template <int B, int M>
__device__ __forceinline__ void gates_l2_ss_arrive(float my_sq, float* red, float* ws_ss_g,
                                                   int rank, int t, int warp, int lane,
                                                   uint32_t* cnt_ss, uint32_t& target) {
    my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, 8);
    my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, 16);
    if (lane < M) red[warp * 8 + lane] = my_sq;
    __syncthreads();
    if (t < M) __stcg(ws_ss_g + t * B + rank, sum_l2_warps(red, t, 8));
    (void)barrier_arrive_mono<B>(cnt_ss, target);
}

template <int B, int M, bool LaunchDep>
__device__ __forceinline__ float gates_l2_ss_rinv(const float* ws_ss_g, float (&s_rinv)[M],
                                                  int warp, int lane, int sub, uint32_t* cnt_ss,
                                                  uint32_t target) {
    barrier_wait(cnt_ss, target);
    if (warp < M) {
        float s = 0.0f;
#pragma unroll
        for (int d = lane; d < B; d += 32) s += __ldcg(ws_ss_g + warp * B + d);
        s = warp_reduce_sum(s);
        if (lane == 0) s_rinv[warp] = rsqrtf(s / k_h + k_eps);
    }
    __syncthreads();
    if constexpr (LaunchDep) pdl_launch_dependents();
    return (sub < M) ? s_rinv[sub] : 0.0f;
}

template <int B, int M, bool PreNormBf16, bool FuseRouter, l2::Evict Evict,
          weights::DenseFormat Fmt>
__device__ __forceinline__ void gates_l2_body(const GateL2Args& a, int g, int rank,
                                              const __nv_bfloat16* xh_bf16_g,
                                              const __nv_bfloat16* xm_bf16_g, float* ws_ss_g,
                                              uint32_t* cnt_down, uint32_t* cnt_ss,
                                              uint32_t* cnt_prod, uint32_t expected_prod,
                                              uint32_t* cnt_gate_done, const RouterL2Args* rt,
                                              uint32_t* cnt_xm, uint32_t* cnt_rt,
                                              float (*gall)[k_gate_rank], float* red,
                                              float (&s_rinv)[M], uint32_t& s_last) {
    using Traits = GateFmtTraits<Fmt>;
    using Vec8 = typename Traits::Vec8;
    constexpr bool k_split_down = (B == 128);
    constexpr int k_rpc = k_split_down ? 1 : (k_gate_rank / B);
    constexpr int k_cpc = k_h / B;
    constexpr int k_c_iters = k_split_down ? 1 : (k_cpc / k_l2_grps);
    constexpr int k_n = k_rpc * M;
    static_assert(k_split_down || (k_rpc * B == k_gate_rank && k_c_iters * k_l2_grps == k_cpc));
    static_assert(k_rpc == 1 || k_rpc == 2 || k_rpc == 4);

    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int sub = t & 7;
    const int grp = t >> 3;
    const int col = t * 8;
    const int c_base = rank * k_cpc;
    const uint64_t wpol = l2::policy<Evict>();

    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

    constexpr int k_r_rpc = FuseRouter ? (k_experts / B) : 1;
    uint4 wrv[k_r_rpc];
    uint32_t target = 0u;

    if constexpr (k_split_down) {
        const int down_row = rank >> 1;
        const int down_half = rank & 1;
        const Vec8 wd_half = Traits::template load8<Evict>(
            a.w_down, (static_cast<std::size_t>(down_row) * 2 + down_half) * k_h + col, wpol);
        const bool is_gain = grp >= k_cpc;
        const int dc_self = is_gain ? (grp - k_cpc) : grp;
        const std::size_t fg_off = static_cast<std::size_t>(c_base + dc_self) * k_gate_rank + sub * 8;
        const void* w_fg = is_gain ? a.w_gain : a.w_forget;
        Vec8 ufg_pf{};
        if constexpr (PreNormBf16) {
            ufg_pf = Traits::template load8<Evict>(w_fg, fg_off, wpol);
            if constexpr (FuseRouter) {
                prefetch_router_weights<k_r_rpc, Evict>(rt->w, rank * k_r_rpc, col, wpol, wrv);
            }
        }

        float wf[8];
        Traits::unpack8(wd_half, wf);
        if constexpr (PreNormBf16) {
            wait_producers(cnt_prod, expected_prod);
            const __nv_bfloat16* x_src = (down_half == 0) ? xh_bf16_g : xm_bf16_g;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv =
                    __ldcg(reinterpret_cast<const uint4*>(x_src + static_cast<std::size_t>(m) * k_h + col));
                float xf[8];
                unpack_bf16x8(xv, xf);
                acc[m] = dot_f32x8(wf, xf);
            }
            reduce_to_smem<M>(acc, red, warp, lane);
            if (t < M) {
                __stcg(a.ws_down + (static_cast<std::size_t>(down_half) * M + t) * k_gate_rank + down_row,
                       sum_l2_warps(red, t));
            }
        } else {
            pdl_wait_fenced(a.zero_opaque);
            pdl_launch_dependents();
            const float* src = (down_half == 0) ? hg : mg;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m > 0) __syncthreads();
                const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
                const float4 v0 = *reinterpret_cast<const float4*>(src + off);
                const float4 v1 = *reinterpret_cast<const float4*>(src + off + 4);
                const float ss[1] = {sumsq4_fma(v0) + sumsq4_fma(v1)};
                reduce_to_smem<1>(ss, red, warp, lane);
                const float r_norm = rsqrtf(sum_l2_warps(red, 0) / k_h + k_eps);
                float xf[8];
                round_bf16x8(v0, v1, r_norm, xf);
                const float acc[1] = {dot_f32x8(wf, xf)};
                __syncthreads();
                reduce_to_smem<1>(acc, red, warp, lane);
                if (t == 0) {
                    __stcg(a.ws_down + (static_cast<std::size_t>(down_half) * M + m) * k_gate_rank +
                               down_row,
                           sum_l2_warps(red, 0));
                }
            }
        }

        const bool last_down = barrier_arrive_mono<B>(cnt_down, target);
        if constexpr (PreNormBf16) {
            if (last_down) *cnt_prod = 0u;
        } else {
            ufg_pf = Traits::template load8<Evict>(w_fg, fg_off, wpol);
        }

        float h_reg = 0.0f;
        float m_reg = 0.0f;
        float sfg_reg = 1.0f;
        if (!is_gain && sub < M) {
            const std::size_t off = static_cast<std::size_t>(sub) * k_h + c_base + grp;
            h_reg = PreNormBf16 ? __ldcg(hg + off) : hg[off];
            m_reg = PreNormBf16 ? __ldcg(mg + off) : mg[off];
        }
        if constexpr (!Traits::k_is_bf16) {
            if (sub < M) {
                const float* s_ptr = is_gain ? a.w_gain_scales : a.w_forget_scales;
                sfg_reg = Traits::load_scale(s_ptr, static_cast<std::size_t>(c_base + dc_self));
            }
        }

        float wfg_u[Traits::k_is_bf16 ? 1 : 8];
        if constexpr (!Traits::k_is_bf16) Traits::unpack8(ufg_pf, wfg_u);

        barrier_wait(cnt_down, target);

        constexpr int k_g4 = M * (k_gate_rank / 4);
        if (t < k_g4) {
            const int m = t / (k_gate_rank / 4);
            const int q4 = t % (k_gate_rank / 4);
            const float4 p0 = __ldcg(reinterpret_cast<const float4*>(a.ws_down) + t);
            const float4 p1 = __ldcg(
                reinterpret_cast<const float4*>(a.ws_down + static_cast<std::size_t>(M) * k_gate_rank) +
                t);
            if constexpr (Traits::k_is_bf16) {
                *reinterpret_cast<float4*>(&gall[m][q4 * 4]) = make_float4(
                    round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
                    round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
            } else {
                const float4 sc = __ldg(reinterpret_cast<const float4*>(a.w_down_scales + q4 * 4));
                constexpr float k_u = Traits::scale_unit();
                *reinterpret_cast<float4*>(&gall[m][q4 * 4]) = make_float4(
                    round_bf16((p0.x + p1.x) * (sc.x * k_u)),
                    round_bf16((p0.y + p1.y) * (sc.y * k_u)),
                    round_bf16((p0.z + p1.z) * (sc.z * k_u)),
                    round_bf16((p0.w + p1.w) * (sc.w * k_u)));
            }
        }
        __syncthreads();

        float my_d;
        if constexpr (Traits::k_is_bf16) {
            my_d = dot_gall_reduce8<Fmt, M>(ufg_pf, gall, sub);
        } else {
            my_d = dot_gall_f32_reduce8<M>(wfg_u, gall, sub);
        }
        if (is_gain && sub < M) red[dc_self * 8 + sub] = my_d * sfg_reg;
        __syncthreads();

        float my_sq = 0.0f;
        if (!is_gain && sub < M) {
            const float my_dg = red[grp * 8 + sub];
            const float gv = (1.0f - tanhf(my_d * sfg_reg)) * h_reg + tanhf(my_dg) * m_reg;
            h_reg = gv;
            my_sq = gv * gv;
        }
        __syncthreads();

        gates_l2_ss_arrive<B, M>(my_sq, red, ws_ss_g, rank, t, warp, lane, cnt_ss, target);

        float nw_reg = 0.0f;
        if (!is_gain && sub < M) nw_reg = __ldg(a.norm_w + c_base + grp);

        const float rinv =
            gates_l2_ss_rinv<B, M, !FuseRouter && PreNormBf16>(ws_ss_g, s_rinv, warp, lane, sub,
                                                               cnt_ss, target);

        if (!is_gain && sub < M) {
            const std::size_t out_idx = static_cast<std::size_t>(sub) * k_h + c_base + grp;
            if (a.out_f32) a.out_f32[out_idx] = h_reg;
            a.out_bf16[out_idx] = __float2bfloat16_rn(h_reg * rinv * nw_reg);
        }
    } else {
        Vec8 wdh[k_rpc], wdm[k_rpc];
        constexpr int k_pf = k_c_iters <= 2 ? k_c_iters : 1;
        Vec8 uf_pf[k_pf], ug_pf[k_pf];
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            const std::size_t row_off =
                (static_cast<std::size_t>(g) * k_gate_rank + rank * k_rpc + r) * 2 * k_h;
            wdh[r] = Traits::template load8<Evict>(a.w_down, row_off + col, wpol);
            wdm[r] = Traits::template load8<Evict>(a.w_down, row_off + k_h + col, wpol);
        }
        if constexpr (PreNormBf16) {
#pragma unroll
            for (int it = 0; it < k_pf; ++it) {
                const int c = c_base + it * k_l2_grps + grp;
                const std::size_t woff =
                    (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
                uf_pf[it] = Traits::template load8<Evict>(a.w_forget, woff, wpol);
                ug_pf[it] = Traits::template load8<Evict>(a.w_gain, woff, wpol);
            }
            if constexpr (FuseRouter) {
                prefetch_router_weights<k_r_rpc, Evict>(rt->w, rank * k_r_rpc, col, wpol, wrv);
            }
        }

        float sd_pf = 1.0f;
        if constexpr (!Traits::k_is_bf16 && PreNormBf16) {
            if (t < k_n) {
                const int r = t / M;
                const std::size_t wrow =
                    static_cast<std::size_t>(g) * k_gate_rank + rank * k_rpc + r;
                sd_pf = Traits::load_scale(a.w_down_scales, wrow);
            }
        }

        constexpr bool k_pre_unpack =
            (k_rpc <= 2) &&
            ((M > 1 && (PreNormBf16 || M <= 4)) || (!Traits::k_is_bf16 && PreNormBf16));
        float wfh[k_pre_unpack ? k_rpc : 1][8];
        float wfm[k_pre_unpack ? k_rpc : 1][8];
        if constexpr (k_pre_unpack) {
#pragma unroll
            for (int r = 0; r < k_rpc; ++r) {
                Traits::unpack8(wdh[r], wfh[r]);
                Traits::unpack8(wdm[r], wfm[r]);
            }
        }

        auto dot_wd = [&](int r, const float (&xh)[8], const float (&xm)[8]) {
            float a_val = 0.0f;
            if constexpr (k_pre_unpack) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    a_val = fmaf(wfh[r][e], xh[e], fmaf(wfm[r][e], xm[e], a_val));
                }
            } else {
                float th[8], tm[8];
                Traits::unpack8(wdh[r], th);
                Traits::unpack8(wdm[r], tm);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    a_val = fmaf(th[e], xh[e], fmaf(tm[e], xm[e], a_val));
                }
            }
            return a_val;
        };

        if constexpr (PreNormBf16) {
            wait_producers(cnt_prod, expected_prod);
            float acc[k_n];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
                float xh[8], xm[8];
                const uint4 vh = __ldcg(reinterpret_cast<const uint4*>(xh_bf16_g + off));
                const uint4 vm = __ldcg(reinterpret_cast<const uint4*>(xm_bf16_g + off));
                unpack_bf16x8(vh, xh);
                unpack_bf16x8(vm, xm);
#pragma unroll
                for (int r = 0; r < k_rpc; ++r) acc[r * M + m] = dot_wd(r, xh, xm);
            }
            reduce_to_smem<k_n>(acc, red, warp, lane);
            if (t < k_n) {
                const int r = t / M;
                const int m = t % M;
                __stcg(a.ws_down + (static_cast<std::size_t>(g) * M + m) * k_gate_rank +
                           rank * k_rpc + r,
                       round_bf16(sum_l2_warps(red, t) * sd_pf));
            }
        } else {
            pdl_wait_fenced(a.zero_opaque);
            pdl_launch_dependents();
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m > 0) __syncthreads();
                const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
                const float4 h0 = *reinterpret_cast<const float4*>(hg + off);
                const float4 h1 = *reinterpret_cast<const float4*>(hg + off + 4);
                const float4 m0 = *reinterpret_cast<const float4*>(mg + off);
                const float4 m1 = *reinterpret_cast<const float4*>(mg + off + 4);
                const float ss[2] = {sumsq4_fma(h0) + sumsq4_fma(h1),
                                     sumsq4_fma(m0) + sumsq4_fma(m1)};
                reduce_to_smem<2>(ss, red, warp, lane);
                const float rh = rsqrtf(sum_l2_warps(red, 0) / k_h + k_eps);
                const float rm = rsqrtf(sum_l2_warps(red, 1) / k_h + k_eps);
                float xh[8], xm[8];
                round_bf16x8(h0, h1, rh, xh);
                round_bf16x8(m0, m1, rm, xm);
                float acc[k_rpc];
#pragma unroll
                for (int r = 0; r < k_rpc; ++r) acc[r] = dot_wd(r, xh, xm);
                __syncthreads();
                reduce_to_smem<k_rpc>(acc, red, warp, lane);
                if (t < k_rpc) {
                    const std::size_t wrow =
                        static_cast<std::size_t>(g) * k_gate_rank + rank * k_rpc + t;
                    const float sd = Traits::load_scale(a.w_down_scales, wrow);
                    __stcg(a.ws_down + (static_cast<std::size_t>(g) * M + m) * k_gate_rank +
                               rank * k_rpc + t,
                           round_bf16(sum_l2_warps(red, t) * sd));
                }
            }
        }

        const bool last_down = barrier_arrive_mono<B>(cnt_down, target);
        if constexpr (PreNormBf16) {
            if (last_down) {
                if (cnt_gate_done) {
                    uint32_t gt;
                    // Acq-rel ensures all 3 gates completed cnt_down before resetting shared producer counter.
                    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                                 : "=r"(gt)
                                 : "l"(cnt_gate_done)
                                 : "memory");
                    if (gt == 2u) {
                        *cnt_prod = 0u;
                        *cnt_gate_done = 0u;
                    }
                } else {
                    *cnt_prod = 0u;
                }
            }
        } else {
#pragma unroll
            for (int it = 0; it < k_pf; ++it) {
                const int c = c_base + it * k_l2_grps + grp;
                const std::size_t woff =
                    (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
                uf_pf[it] = Traits::template load8<Evict>(a.w_forget, woff, wpol);
                ug_pf[it] = Traits::template load8<Evict>(a.w_gain, woff, wpol);
            }
        }

        float h_reg[k_c_iters], m_reg[k_c_iters];
        float sf_reg[Traits::k_is_bf16 ? 1 : k_c_iters];
        float sg_reg[Traits::k_is_bf16 ? 1 : k_c_iters];
        if (sub < M) {
            const float* hm = hg + static_cast<std::size_t>(sub) * k_h + c_base;
            const float* mm = mg + static_cast<std::size_t>(sub) * k_h + c_base;
            const std::size_t sbase = static_cast<std::size_t>(g) * k_h + c_base;
#pragma unroll
            for (int it = 0; it < k_c_iters; ++it) {
                const int dc = it * k_l2_grps + grp;
                h_reg[it] = PreNormBf16 ? __ldcg(hm + dc) : hm[dc];
                m_reg[it] = PreNormBf16 ? __ldcg(mm + dc) : mm[dc];
                if constexpr (!Traits::k_is_bf16) {
                    sf_reg[it] = Traits::load_scale(a.w_forget_scales, sbase + dc);
                    sg_reg[it] = Traits::load_scale(a.w_gain_scales, sbase + dc);
                }
            }
        }

        constexpr bool k_pre_unpack_fg = (!Traits::k_is_bf16) && (k_c_iters <= 2) && (M <= 2);
        float wff[k_pre_unpack_fg ? k_pf : 1][8];
        float wfg[k_pre_unpack_fg ? k_pf : 1][8];
        if constexpr (k_pre_unpack_fg) {
#pragma unroll
            for (int it = 0; it < k_pf; ++it) {
                Traits::unpack8(uf_pf[it], wff[it]);
                Traits::unpack8(ug_pf[it], wfg[it]);
            }
        }

        barrier_wait(cnt_down, target);

        const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
        constexpr int k_g4 = M * (k_gate_rank / 4);
        if (t < k_g4) {
            const int m = t / (k_gate_rank / 4);
            const int q4 = t % (k_gate_rank / 4);
            *reinterpret_cast<float4*>(&gall[m][q4 * 4]) =
                __ldcg(reinterpret_cast<const float4*>(down_src) + t);
        }
        __syncthreads();

        float my_sq = 0.0f;
#pragma unroll
        for (int it = 0; it < k_c_iters; ++it) {
            float my_df, my_dg;
            if constexpr (k_pre_unpack_fg) {
                my_df = dot_gall_f32_reduce8<M>(wff[it], gall, sub);
                my_dg = dot_gall_f32_reduce8<M>(wfg[it], gall, sub);
            } else {
                const int dc = it * k_l2_grps + grp;
                const int c = c_base + dc;
                const std::size_t woff =
                    (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
                const Vec8 uf =
                    it < k_pf ? uf_pf[it] : Traits::template load8<Evict>(a.w_forget, woff, wpol);
                const Vec8 ug =
                    it < k_pf ? ug_pf[it] : Traits::template load8<Evict>(a.w_gain, woff, wpol);
                my_df = dot_gall_reduce8<Fmt, M>(uf, gall, sub);
                my_dg = dot_gall_reduce8<Fmt, M>(ug, gall, sub);
            }

            if (sub < M) {
                float gv;
                if constexpr (Traits::k_is_bf16) {
                    gv = (1.0f - tanhf(my_df)) * h_reg[it] + tanhf(my_dg) * m_reg[it];
                } else {
                    gv = (1.0f - tanhf(my_df * sf_reg[it])) * h_reg[it] +
                         tanhf(my_dg * sg_reg[it]) * m_reg[it];
                }
                h_reg[it] = gv;
                my_sq = fmaf(gv, gv, my_sq);
            }
        }

        gates_l2_ss_arrive<B, M>(my_sq, red, ws_ss_g, rank, t, warp, lane, cnt_ss, target);

        float nw_reg[k_c_iters];
        if (sub < M) {
            const float* nw_base = a.norm_w + static_cast<std::size_t>(g) * k_h + c_base;
#pragma unroll
            for (int it = 0; it < k_c_iters; ++it) {
                nw_reg[it] = __ldg(nw_base + it * k_l2_grps + grp);
            }
        }

        const float rinv =
            gates_l2_ss_rinv<B, M, !FuseRouter && PreNormBf16>(ws_ss_g, s_rinv, warp, lane, sub,
                                                               cnt_ss, target);

#pragma unroll
        for (int it = 0; it < k_c_iters; ++it) {
            const float hv = (sub < M) ? h_reg[it] : 0.0f;
            const float ov = (sub < M) ? (hv * rinv * nw_reg[it]) : 0.0f;
            const float o1 = __shfl_down_sync(0xFFFFFFFFu, ov, 8);
            const float o2 = __shfl_down_sync(0xFFFFFFFFu, ov, 16);
            const float o3 = __shfl_down_sync(0xFFFFFFFFu, ov, 24);
            if (a.out_f32) {
                const float h1 = __shfl_down_sync(0xFFFFFFFFu, hv, 8);
                const float h2 = __shfl_down_sync(0xFFFFFFFFu, hv, 16);
                const float h3 = __shfl_down_sync(0xFFFFFFFFu, hv, 24);
                if (lane < M) {
                    const std::size_t out_idx = (static_cast<std::size_t>(g) * M + lane) * k_h +
                                                c_base + it * k_l2_grps + warp * 4;
                    *reinterpret_cast<float4*>(a.out_f32 + out_idx) = make_float4(hv, h1, h2, h3);
                }
            }
            if (lane < M) {
                const std::size_t out_idx = (static_cast<std::size_t>(g) * M + lane) * k_h +
                                            c_base + it * k_l2_grps + warp * 4;
                store_bf16x4(a.out_bf16 + out_idx, make_float4(ov, o1, o2, o3));
            }
        }
    }

    if constexpr (FuseRouter) {
        (void)barrier_arrive_mono<B>(cnt_xm, target);
        barrier_wait(cnt_xm, target);
        router_dot_finish<B, M, true>(*rt, rank, rt->x, wrv, red, cnt_rt, s_last, nullptr);
    }
}

template <int Ns, int Q, bool HasCopies, bool HasEdit>
__global__ void __launch_bounds__(k_mix_t_dec) mix_kernel(MixKernelArgs a) {
    __shared__ float red1[HasEdit ? k_ref_w * block_sum_slots<2>() : 1];
    __shared__ float red2[k_ref_w * block_sum_slots<Ns + Q * Ns>()];
    __shared__ float red3[k_ref_w * block_sum_slots<Q>()];
    mix_token<k_mix_t_dec, Ns, Q, HasCopies, HasEdit, true, false, true>(
        a, static_cast<int>(blockIdx.x), red1, red2, red3);
}

template <int Ns, int Q>
__global__ void __launch_bounds__(k_mix_t_dec) mix_pair_kernel(MixKernelArgs a, MixKernelArgs b) {
    __shared__ float red1[k_ref_w * block_sum_slots<2>()];
    __shared__ float red2[k_ref_w * 32];
    __shared__ float red3[k_ref_w * k_max_mix_queries];
    if (static_cast<int>(blockIdx.x) < a.m) {
        mix_token<k_mix_t_dec, Ns, Q, false, true, false, false, true>(
            a, static_cast<int>(blockIdx.x), red1, red2, red3);
    } else {
        mix_token<k_mix_t_dec, 2, 4, false, true, false, false, true>(
            b, static_cast<int>(blockIdx.x) - a.m, red1, red2, red3);
    }
}

template <int Cl, int M, l2::Evict Evict>
__global__ void __launch_bounds__(k_l2_nt, 2)
router_fast_kernel(RouterL2Args rt, uint32_t* __restrict__ cnt_rt) {
    constexpr int k_rpc = k_experts / Cl;
    static_assert(k_rpc * Cl == k_experts && (k_rpc == 1 || k_rpc == 2 || k_rpc == 4));

    __shared__ float red[k_l2_nw * 32];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int col = t * 8;
    const int e0 = rank * k_rpc;
    const uint64_t wpol = l2::policy<Evict>();

    uint4 wv[k_rpc];
    prefetch_router_weights<k_rpc, Evict>(rt.w, e0, col, wpol, wv);

    pdl_wait_fenced(rt.zero_opaque);

    router_dot_finish<Cl, M, false>(rt, rank, rt.x, wv, red, cnt_rt, s_last, nullptr);
}

template <int B, int M, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(k_l2_nt, (B >= 32 || M <= 1) ? 2 : 1)
gates_l2_fused_kernel(GateL2Args a, uint32_t* __restrict__ counters) {
    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ float red[k_l2_nw * 32];
    __shared__ float s_rinv[M];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x) % B;
    const int g = static_cast<int>(blockIdx.x) / B;
    uint32_t* cnt_down = counters + gate_counter_base<B>() + 2 * g;
    float* ws_ss_g = a.ws_ss + static_cast<std::size_t>(g) * B * M;

    gates_l2_body<B, M, false, false, Evict, Fmt>(a, g, rank, nullptr, nullptr, ws_ss_g, cnt_down,
                                                  cnt_down + 1, nullptr, 0u, nullptr, nullptr,
                                                  nullptr, nullptr, gall, red, s_rinv, s_last);
}

template <int Red2Slots, int Red3Slots>
struct MixSmem {
    float red1[1];
    float red2[k_ref_w * Red2Slots];
    float red3[k_ref_w * Red3Slots];
};

struct RouterSmem {
    float red[k_l2_nw * 32];
    uint32_t s_last;
};

template <int M>
struct GateSmem {
    __align__(16) float gall[M][k_gate_rank];
    float red[k_l2_nw * 32];
    float s_rinv[M];
    uint32_t s_last;
};

template <int Ns, int Cl, int M, l2::Evict Evict>
__global__ void __launch_bounds__(k_l2_nt, 1)
mix_router_local_kernel(MixKernelArgs ma, RouterL2Args rt, uint32_t* __restrict__ counters) {
    constexpr int k_rpc = k_experts / Cl;
    __shared__ __align__(16) __nv_bfloat16 sx[M][k_h];
    __shared__ union {
        MixSmem<block_sum_slots<Ns + Ns>(), block_sum_slots<1>()> mix;
        RouterSmem rt;
    } smem;

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int col = t * 8;
    const int e0 = rank * k_rpc;
    const uint64_t wpol = l2::policy<Evict>();
    uint32_t* cnt_rt = counters + mix_router_counter_slot<Cl>();

    uint4 wv[k_rpc];
    prefetch_router_weights<k_rpc, Evict>(rt.w, e0, col, wpol, wv);

#pragma unroll
    for (int m = 0; m < M; ++m) {
        if (m > 0) __syncthreads();
        mix_token<k_l2_nt, Ns, 1, false, false, true, false, false, true>(
            ma, m, smem.mix.red1, smem.mix.red2, smem.mix.red3, nullptr, 0, 1, rank == 0, sx[m],
            nullptr);
    }
    __syncthreads();

    router_dot_finish<Cl, M, false>(rt, rank, &sx[0][0], wv, smem.rt.red, cnt_rt, smem.rt.s_last,
                                    nullptr);
}

template <int Ns, int Cl, int M, bool HasCopies, l2::Evict Evict>
__global__ void __launch_bounds__(k_l2_nt, 2)
mix_router_kernel(MixKernelArgs ma, RouterL2Args rt, uint32_t* __restrict__ counters) {
    constexpr int k_rpc = k_experts / Cl;
    __shared__ union {
        MixSmem<block_sum_slots<Ns + Ns>(), block_sum_slots<1>()> mix;
        RouterSmem rt;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    uint32_t* cnt_prod = counters + 32;
    uint32_t* cnt_rt = counters + mix_router_counter_slot<Cl>();

    if (bid < M) {
        mix_token<k_l2_nt, Ns, 1, HasCopies, false, true, false, false>(
            ma, bid, smem.mix.red1, smem.mix.red2, smem.mix.red3);
        release_prod_counter(cnt_prod);
        return;
    }

    const int rank = bid - M;
    const int col = t * 8;
    const int e0 = rank * k_rpc;
    const uint64_t wpol = l2::policy<Evict>();

    uint4 wv[k_rpc];
    prefetch_router_weights<k_rpc, Evict>(rt.w, e0, col, wpol, wv);

    wait_producers(cnt_prod, static_cast<uint32_t>(M));
    router_dot_finish<Cl, M, true>(rt, rank, rt.x, wv, smem.rt.red, cnt_rt, smem.rt.s_last, cnt_prod);
}

template <int Ns, int Q, int B, int M, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(k_l2_nt, (B >= 64 || (B == 32 && M <= 4) || M <= 1) ? 2 : 1)
mix_pair_gates_kernel(MixKernelArgs ma, MixKernelArgs mb, GateL2Args ga,
                      __nv_bfloat16* __restrict__ ws_norm, uint32_t* __restrict__ counters) {
    __shared__ union {
        MixSmem<32, k_max_mix_queries> mix;
        GateSmem<M> gate;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const std::size_t slab = static_cast<std::size_t>(M) * k_h;
    uint32_t* cnt_prod = counters + 34;
    uint32_t* cnt_gate_done = counters + 35;

    if (bid < 2 * M) {
        if (bid < M) {
            const std::size_t h_stride = (Q == 1) ? slab : 2 * slab;
            mix_token<k_l2_nt, Ns, Q, false, false, false, true, false>(
                ma, bid, smem.mix.red1, smem.mix.red2, smem.mix.red3, ws_norm, h_stride, Q);
        } else {
            __nv_bfloat16* m_dst = ws_norm + slab;
            const std::size_t m_stride = (Q == 1) ? slab : 2 * slab;
            mix_token<k_l2_nt, 2, 4, false, false, false, true, false>(
                mb, bid - M, smem.mix.red1, smem.mix.red2, smem.mix.red3, m_dst, m_stride, 3);
        }
        release_prod_counter(cnt_prod);
        return;
    }

    const int cid = bid - 2 * M;
    const int rank = cid % B;
    const int g = cid / B;
    uint32_t* cnt_down = counters + mix_pair_gates_counter_base<B>() + 2 * g;

    const __nv_bfloat16* xh_g =
        (Q == 1) ? ws_norm : (ws_norm + static_cast<std::size_t>(2 * g) * slab);
    const __nv_bfloat16* xm_g =
        (Q == 1) ? (ws_norm + static_cast<std::size_t>(1 + g) * slab)
                 : (ws_norm + static_cast<std::size_t>(2 * g + 1) * slab);
    float* ws_ss_g = (Q == 1)
                         ? (reinterpret_cast<float*>(ws_norm + 4 * slab) + static_cast<std::size_t>(g) * B * M)
                         : reinterpret_cast<float*>(ws_norm + static_cast<std::size_t>(2 * g) * slab);

    gates_l2_body<B, M, true, false, Evict, Fmt>(ga, g, rank, xh_g, xm_g, ws_ss_g, cnt_down,
                                                 cnt_down + 1, cnt_prod,
                                                 static_cast<uint32_t>(2 * M), cnt_gate_done,
                                                 nullptr, nullptr, nullptr, smem.gate.gall,
                                                 smem.gate.red, smem.gate.s_rinv, smem.gate.s_last);
}

template <int Ns, int B, int M, bool HasCopies, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(k_l2_nt,
                                  (B == 128 || (B == 64 && M <= 6) || (B == 32 && M <= 2)) ? 2 : 1)
mix_gate_router_kernel(MixKernelArgs ma, GateL2Args ga, RouterL2Args rt,
                       __nv_bfloat16* __restrict__ ws_norm, uint32_t* __restrict__ counters) {
    __shared__ union {
        MixSmem<block_sum_slots<Ns + Ns>(), block_sum_slots<1>()> mix;
        GateSmem<M> gate;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const std::size_t slab = static_cast<std::size_t>(M) * k_h;
    uint32_t* cnt_prod = counters + 42;

    if (bid < M) {
        mix_token<k_l2_nt, Ns, 1, HasCopies, false, false, true, false>(
            ma, bid, smem.mix.red1, smem.mix.red2, smem.mix.red3, ws_norm, slab, 1);
        release_prod_counter(cnt_prod);
        return;
    }

    if (bid < 2 * M) {
        const int m = bid - M;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int col = t * 8;
        pdl_wait_fenced(ga.zero_opaque);
        const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
        const float4 m0 = *reinterpret_cast<const float4*>(ga.msg + off);
        const float4 m1 = *reinterpret_cast<const float4*>(ga.msg + off + 4);
        const float ss[1] = {sumsq4_fma(m0) + sumsq4_fma(m1)};
        reduce_to_smem<1>(ss, smem.gate.red, warp, lane);
        const float rm = rsqrtf(sum_l2_warps(smem.gate.red, 0) / k_h + k_eps);
        __nv_bfloat16* dst = ws_norm + slab + off;
        store_bf16x4(dst, scale4(m0, rm));
        store_bf16x4(dst + 4, scale4(m1, rm));
        release_prod_counter(cnt_prod);
        return;
    }

    const int rank = bid - 2 * M;
    float* ws_ss_g = reinterpret_cast<float*>(ws_norm + 2 * slab);
    gates_l2_body<B, M, true, true, Evict, Fmt>(ga, 0, rank, ws_norm, ws_norm + slab, ws_ss_g,
                                                counters + 43, counters + 44, cnt_prod,
                                                static_cast<uint32_t>(2 * M), nullptr, &rt,
                                                counters + 45, counters + 46, smem.gate.gall,
                                                smem.gate.red, smem.gate.s_rinv, smem.gate.s_last);
}

bool has_visit_edit(const edit::Visit& v) noexcept {
    return (v.has_ablation() && v.ablation_dir != nullptr) || v.has_steer();
}

bool is_fast_m(int m) noexcept {
    return m == 1 || m == 2 || m == 4 || m == 6 || m == 8;
}

template <int Ns, int Q>
void launch_mix_ns_q(int m, const MixKernelArgs& a, bool use_pdl, Stream stream) {
    const bool has_copies = a.copies[0].dst != nullptr || a.copies[1].dst != nullptr;
    const bool has_edit = has_visit_edit(a.visit);
    if (m > k_max_decode_m && !has_copies && !has_edit && !a.new_bf16 && !a.out_copy) {
        dispatch_bool(a.out_bf16 != nullptr, [&](auto bf16_t) {
            dispatch_bool(a.out_f32 != nullptr, [&](auto f32_t) {
                launch_dense(mix_prefill_kernel<Ns, Q, decltype(bf16_t)::value, decltype(f32_t)::value>,
                             dim3(static_cast<unsigned>(m)), k_mix_t_pf, 0, 1, false, false, stream, a);
            });
        });
        return;
    }
    dispatch_bool(has_copies, [&](auto c_tag) {
        dispatch_bool(has_edit, [&](auto e_tag) {
            launch_dense(mix_kernel<Ns, Q, decltype(c_tag)::value, decltype(e_tag)::value>,
                         dim3(static_cast<unsigned>(m)), k_mix_t_dec, 0, 1, false, use_pdl, stream,
                         a);
        });
    });
}

template <int Ns>
void launch_pair_q(int q, int m, const MixKernelArgs& a, const MixKernelArgs& b, bool use_pdl,
                   Stream stream) {
    SEPPIA_CHECK(q == 1 || q == 3, "dense::mix_pair: primary queries_count must be 1 or 3");
    const bool pf = m > k_max_decode_m && !has_visit_edit(a.visit) && !has_visit_edit(b.visit) &&
                    !a.new_bf16 && !b.new_bf16 && !a.out_copy && !b.out_copy &&
                    !a.out_bf16 && !b.out_bf16 && a.out_f32 && b.out_f32;
    dispatch_bool(q == 1, [&](auto q1_c) {
        constexpr int k_q = decltype(q1_c)::value ? 1 : 3;
        if (pf) {
            launch_dense(mix_pair_prefill_kernel<Ns, k_q>, dim3(static_cast<unsigned>(2 * m)),
                         k_mix_t_pf, 0, 1, false, false, stream, a, b);
        } else {
            launch_dense(mix_pair_kernel<Ns, k_q>, dim3(static_cast<unsigned>(2 * m)), k_mix_t_dec,
                         0, 1, false, use_pdl, stream, a, b);
        }
    });
}

MixKernelArgs validate_mix_args(const Mix& p) {
    SEPPIA_CHECK(p.base || p.write, "dense::mix: requires base and/or write");
    SEPPIA_CHECK(p.m >= 1, "dense::mix: m must be >= 1");
    SEPPIA_CHECK(p.nblocks >= 0 && p.nblocks <= k_max_mix_blocks, "dense::mix: nblocks in 0..5");
    SEPPIA_CHECK(p.nblocks == 0 || p.blocks != nullptr, "dense::mix: blocks required");
    SEPPIA_CHECK(p.queries_count >= 1 && p.queries_count <= k_max_mix_queries,
                 "dense::mix: queries_count in 1..4");

    MixKernelArgs a{};
    a.blocks = p.nblocks > 0 ? p.blocks : nullptr;
    a.base = p.base;
    a.write = p.write;
    a.visit = p.visit;
    if (a.visit.has_ablation()) {
        SEPPIA_CHECK(a.visit.ablation_dir != nullptr && a.visit.ablation_params != nullptr,
                     "dense::mix: ablation requires ablation_dir and ablation_params");
        if (a.visit.ablation == edit::AblationKind::detected) {
            SEPPIA_CHECK(a.visit.ablation_detector != nullptr,
                         "dense::mix: detected ablation requires ablation_detector");
        }
    }
    a.partial = p.partial_out;
    const bool skip = (p.nblocks == 0 && p.queries_count == 1);
    a.queries = p.queries;
    SEPPIA_CHECK(skip || a.queries != nullptr, "dense::mix: queries required");
    a.out_f32 = p.out_f32;
    a.out_bf16 = static_cast<__nv_bfloat16*>(p.out_bf16);
    a.norm_w = a.out_bf16 ? p.norm_w : nullptr;
    SEPPIA_CHECK(!a.out_bf16 || a.norm_w != nullptr, "dense::mix: norm_w required with out_bf16");
    a.new_bf16 = static_cast<__nv_bfloat16*>(p.new_bf16);
    a.new_bf16_stride = p.new_bf16_stride;
    a.out_copy = static_cast<__nv_bfloat16*>(p.out_copy);
    a.out_copy_stride = p.out_copy_stride;
    SEPPIA_CHECK((a.new_bf16_stride % 4 == 0) && (a.out_copy_stride % 4 == 0),
                 "dense::mix: bf16 copy strides must be multiples of 4");
    SEPPIA_CHECK(!a.out_copy || (a.out_bf16 && p.queries_count == 1),
                 "dense::mix: out_copy requires out_bf16 and queries_count == 1");
    for (int c = 0; c < 2; ++c) {
        a.copies[c] = p.copies[c];
        SEPPIA_CHECK(!a.copies[c].dst ||
                         (a.copies[c].src && (a.copies[c].cols % 4 == 0) &&
                          (a.copies[c].src_stride % 4 == 0) && (a.copies[c].dst_stride % 4 == 0)),
                     "dense::mix: row copies require 16-byte alignment");
    }
    SEPPIA_CHECK(a.out_f32 || a.out_bf16 || a.partial || a.new_bf16, "dense::mix: no output");
    a.m = p.m;
    a.zero_opaque = 0u;
    return a;
}

GateL2Args make_gate_l2_args(const Gates& args) {
    SEPPIA_CHECK(args.w_down && args.w_forget && args.w_gain, "dense::gates: null weight pointer");
    const bool is_bf16 = (args.weight_format == weights::DenseFormat::bf16);
    const bool is_8bit = (args.weight_format == weights::DenseFormat::int8 ||
                          args.weight_format == weights::DenseFormat::fp8);
    SEPPIA_CHECK(is_bf16 || is_8bit, "dense::gates: unsupported weight format");
    if (is_8bit) {
        SEPPIA_CHECK(args.w_down_scales && args.w_forget_scales && args.w_gain_scales,
                     "dense::gates: quantized weights require scales");
    }
    auto* base = static_cast<uint8_t*>(args.workspace.scratch);
    GateL2Args a{};
    a.h = args.h;
    a.h_shared = args.h_shared;
    a.msg = args.msg;
    a.w_down = args.w_down;
    a.w_forget = args.w_forget;
    a.w_gain = args.w_gain;
    a.w_down_scales = args.w_down_scales;
    a.w_forget_scales = args.w_forget_scales;
    a.w_gain_scales = args.w_gain_scales;
    a.norm_w = args.norm_w;
    a.out_bf16 = static_cast<__nv_bfloat16*>(args.out_bf16);
    a.out_f32 = args.out_f32;
    a.ws_down = reinterpret_cast<float*>(base);
    a.ws_ss = reinterpret_cast<float*>(base + gates_down_bytes(args.m));
    a.zero_opaque = 0u;
    return a;
}

template <class Fn>
void dispatch_gate_fmt(weights::DenseFormat fmt, Fn&& fn) {
    switch (fmt) {
        case weights::DenseFormat::bf16:
            fn(std::integral_constant<weights::DenseFormat, weights::DenseFormat::bf16>{});
            break;
        case weights::DenseFormat::int8:
            fn(std::integral_constant<weights::DenseFormat, weights::DenseFormat::int8>{});
            break;
        case weights::DenseFormat::fp8:
            fn(std::integral_constant<weights::DenseFormat, weights::DenseFormat::fp8>{});
            break;
        default:
            SEPPIA_CHECK(false, "dense::gates: unsupported weight format");
    }
}

RouterL2Args make_router_l2_args(const Router& args) {
    RouterL2Args rt{};
    rt.x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    rt.w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    rt.bias = args.bias;
    rt.idx = args.idx;
    rt.wts = args.wts;
    rt.ws_logits = static_cast<float*>(args.workspace.scratch);
    rt.zero_opaque = 0u;
    return rt;
}

template <class Fn>
void dispatch_ns(int ns, const char* err, Fn&& fn) {
    dispatch_m<1, 6>(ns, err, std::forward<Fn>(fn));
}

template <class Fn>
void dispatch_fast_m(int m, Fn&& fn) {
    switch (m) {
        case 1: fn(std::integral_constant<int, 1>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        case 4: fn(std::integral_constant<int, 4>{}); break;
        case 6: fn(std::integral_constant<int, 6>{}); break;
        case 8: fn(std::integral_constant<int, 8>{}); break;
        default: break;
    }
}

template <class Kernel>
int max_active_blocks_for(Kernel kernel) {
    static std::array<std::atomic<int>, 16> cache{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= static_cast<int>(cache.size())) {
        (void)cudaGetLastError();
        return 1;
    }
    const auto idx = static_cast<std::size_t>(dev);
    int cached = cache[idx].load(std::memory_order_acquire);
    if (cached > 0) return cached;
    int active = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, k_l2_nt, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        active = 1;
    }
    if (active <= 0) active = 1;
    cache[idx].store(active, std::memory_order_release);
    return active;
}

template <int Ns, int M, bool HasCopies, l2::Evict Evict>
void launch_mix_router_cl(int sms, const MixKernelArgs& ma, const RouterL2Args& rt,
                          uint32_t* counters, bool use_pdl, Stream stream) {
    auto go = [&](auto cl_c) {
        constexpr int k_cl = decltype(cl_c)::value;
        if constexpr (M <= 2 && !HasCopies) {
            launch_dense(mix_router_local_kernel<Ns, k_cl, M, Evict>,
                         dim3(static_cast<unsigned>(k_cl)), k_l2_nt, 0, 1, false, use_pdl, stream,
                         ma, rt, counters);
        } else {
            launch_dense(mix_router_kernel<Ns, k_cl, M, HasCopies, Evict>,
                         dim3(static_cast<unsigned>(M + k_cl)), k_l2_nt, 0, 1, false, use_pdl,
                         stream, ma, rt, counters);
        }
    };
    if constexpr (M <= 2 && !HasCopies) {
        (void)sms;
        go(std::integral_constant<int, 32>{});
    } else {
        if (sms >= 160) go(std::integral_constant<int, 128>{});
        else go(std::integral_constant<int, 32>{});
    }
}

template <int M, l2::Evict Evict>
void launch_mix_router_m(int ns, int sms, const MixKernelArgs& ma, const RouterL2Args& rt,
                         uint32_t* counters, bool use_pdl, Stream stream) {
    const bool has_copies = ma.copies[0].dst != nullptr || ma.copies[1].dst != nullptr;
    dispatch_bool(has_copies, [&](auto hc_c) {
        dispatch_ns(ns, "dense::mix_router: invalid nblocks", [&](auto ns_c) {
            launch_mix_router_cl<decltype(ns_c)::value, M, decltype(hc_c)::value, Evict>(
                sms, ma, rt, counters, use_pdl, stream);
        });
    });
}

template <int Ns, int Q, int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_pair_gates_impl(int sms, const MixKernelArgs& ma, const MixKernelArgs& mb,
                                const GateL2Args& ga, __nv_bfloat16* ws_norm, uint32_t* counters,
                                bool use_pdl, Stream stream) {
    if constexpr (Ns >= 2 && Ns <= 5) {
        auto try_b = [&](auto b_c, int min_sms) {
            constexpr int k_b = decltype(b_c)::value;
            const int need = 2 * M + 3 * k_b;
            auto k = mix_pair_gates_kernel<Ns, Q, k_b, M, Evict, Fmt>;
            if (min_sms > 0 && (sms < min_sms || (sms < need && sms * max_active_blocks_for(k) < need))) {
                return false;
            }
            launch_dense(k, dim3(static_cast<unsigned>(need)), k_l2_nt, 0, 1, false, use_pdl,
                         stream, ma, mb, ga, ws_norm, counters);
            return true;
        };
        if (try_b(std::integral_constant<int, 32>{}, 1)) return;
        (void)try_b(std::integral_constant<int, 16>{}, 0);
    } else {
        SEPPIA_CHECK(false, "dense::mix_pair_gates: invalid nblocks");
    }
}

template <int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_pair_gates_m(int ns, int q, int sms, const MixKernelArgs& ma,
                             const MixKernelArgs& mb, const GateL2Args& ga, __nv_bfloat16* ws_norm,
                             uint32_t* counters, bool use_pdl, Stream stream) {
    dispatch_ns(ns, "dense::mix_pair_gates: invalid nblocks", [&](auto ns_c) {
        dispatch_bool(q == 1, [&](auto q1_c) {
            launch_mix_pair_gates_impl<decltype(ns_c)::value, decltype(q1_c)::value ? 1 : 3, M,
                                       Evict, Fmt>(sms, ma, mb, ga, ws_norm, counters, use_pdl,
                                                   stream);
        });
    });
}

template <int Ns, int M, bool HasCopies, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_gate_router_impl(const MixKernelArgs& ma, const GateL2Args& ga,
                                 const RouterL2Args& rt, __nv_bfloat16* ws_norm, uint32_t* counters,
                                 bool use_pdl, Stream stream) {
    if constexpr (Ns >= 2) {
        constexpr int k_b = 32;
        launch_dense(mix_gate_router_kernel<Ns, k_b, M, HasCopies, Evict, Fmt>,
                     dim3(static_cast<unsigned>(2 * M + k_b)), k_l2_nt, 0, 1, false, use_pdl,
                     stream, ma, ga, rt, ws_norm, counters);
    } else {
        SEPPIA_CHECK(false, "dense::mix_gate_router: invalid nblocks");
    }
}

template <int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_gate_router_m(int ns, const MixKernelArgs& ma, const GateL2Args& ga,
                              const RouterL2Args& rt, __nv_bfloat16* ws_norm, uint32_t* counters,
                              bool use_pdl, Stream stream) {
    const bool has_copies = ma.copies[0].dst != nullptr || ma.copies[1].dst != nullptr;
    dispatch_bool(has_copies, [&](auto hc_c) {
        dispatch_ns(ns, "dense::mix_gate_router: invalid nblocks", [&](auto ns_c) {
            launch_mix_gate_router_impl<decltype(ns_c)::value, M, decltype(hc_c)::value, Evict, Fmt>(
                ma, ga, rt, ws_norm, counters, use_pdl, stream);
        });
    });
}

// Explicit __fadd_rn/__fmul_rn and ATen BW = 512 / last_pow2(M) tree preserve bit-exact embed RMS norm.
template <int Bw>
__global__ void __launch_bounds__(Bw) embed_bf16_kernel(const int64_t* __restrict__ tokens,
                                                        const __nv_bfloat16* __restrict__ table,
                                                        const float* __restrict__ norm_w,
                                                        float* __restrict__ out) {
    constexpr int k_nv = k_h / 4;
    constexpr int k_per = (k_nv + Bw - 1) / Bw;
    __shared__ float part[Bw];
    __shared__ float rinv_s;
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    float4 g[k_per];
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) g[k] = *reinterpret_cast<const float4*>(norm_w + 4 * (t + k * Bw));
    }
    pdl_wait();
    pdl_launch_dependents();
    const int64_t tok = pdl_load_dep_i64(tokens + m);
    const __nv_bfloat16* row = table + static_cast<std::size_t>(tok) * k_h;
    float4 v[k_per];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) {
            const uint2 u = *reinterpret_cast<const uint2*>(row + 4 * (t + k * Bw));
            v[k] = make_float4(bf16_lo_to_f32(u.x), bf16_hi_to_f32(u.x),
                               bf16_lo_to_f32(u.y), bf16_hi_to_f32(u.y));
            acc[0] = __fadd_rn(acc[0], __fmul_rn(v[k].x, v[k].x));
            acc[1] = __fadd_rn(acc[1], __fmul_rn(v[k].y, v[k].y));
            acc[2] = __fadd_rn(acc[2], __fmul_rn(v[k].z, v[k].z));
            acc[3] = __fadd_rn(acc[3], __fmul_rn(v[k].w, v[k].w));
        }
    }
    float s = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    if constexpr (Bw > 32) {
        part[t] = s;
#pragma unroll
        for (int o = Bw / 2; o >= 32; o >>= 1) {
            __syncthreads();
            if (t < o) {
                s = __fadd_rn(s, part[t + o]);
                part[t] = s;
            }
        }
        __syncthreads();
    }
    if (t < 32) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xFFFFFFFFu, s, o));
        if (t == 0) rinv_s = rsqrtf(__fadd_rn(__fmul_rn(s, 1.0f / k_h), k_eps));
    }
    __syncthreads();
    const float rinv = rinv_s;
    float* o = out + static_cast<std::size_t>(m) * k_h;
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) {
            const float4 x = v[k];
            const float4 w = g[k];
            *reinterpret_cast<float4*>(o + 4 * (t + k * Bw)) = make_float4(
                round_bf16(__fmul_rn(__fmul_rn(x.x, rinv), w.x)),
                round_bf16(__fmul_rn(__fmul_rn(x.y, rinv), w.y)),
                round_bf16(__fmul_rn(__fmul_rn(x.z, rinv), w.z)),
                round_bf16(__fmul_rn(__fmul_rn(x.w, rinv), w.w)));
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256) embed_quant_kernel(const int64_t* __restrict__ tokens,
                                                          weights::Dense table,
                                                          const float* __restrict__ norm_w,
                                                          float* __restrict__ out) {
    using Tile = WeightTile<Fmt>;
    __shared__ float row_buf[k_h];
    __shared__ float warp_ss[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait();
    pdl_launch_dependents();
    const int tok = static_cast<int>(pdl_load_dep_i64(tokens + m));
    const float rscale = Tile::load_row_scale(table, tok);

    float ss = 0.0f;
    for (int col = tid * 8; col < k_h; col += 256 * 8) {
        const typename Tile::BlockState st =
            Tile::load_block(table, tok, col / Tile::k_block_k);
        float w[8];
        Tile::decode8_f32(st, col % Tile::k_block_k, w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = round_bf16(w[j] * rscale);
            row_buf[col + j] = val;
            ss = __fadd_rn(ss, __fmul_rn(val, val));
        }
    }
    const float total_ss =
        rsqrtf(__fadd_rn(__fmul_rn(block_reduce_sum_256(ss, warp_ss), 1.0f / k_h), k_eps));
    float* dst = out + static_cast<std::size_t>(m) * k_h;
    for (int col = tid * 4; col < k_h; col += 256 * 4) {
        const float4 x = *reinterpret_cast<const float4*>(row_buf + col);
        const float4 nw = *reinterpret_cast<const float4*>(norm_w + col);
        *reinterpret_cast<float4*>(dst + col) = make_float4(
            round_bf16(__fmul_rn(__fmul_rn(x.x, total_ss), nw.x)),
            round_bf16(__fmul_rn(__fmul_rn(x.y, total_ss), nw.y)),
            round_bf16(__fmul_rn(__fmul_rn(x.z, total_ss), nw.z)),
            round_bf16(__fmul_rn(__fmul_rn(x.w, total_ss), nw.w)));
    }
}

}  // namespace

namespace detail {

template <int M, l2::Evict Evict>
void launch_router_fast_l2_impl(const RouterL2Args& rt, uint32_t* counters, int sms, bool use_pdl,
                                Stream stream) {
    auto go = [&](auto cl_c) {
        constexpr int k_cl = decltype(cl_c)::value;
        launch_dense(router_fast_kernel<k_cl, M, Evict>, dim3(static_cast<unsigned>(k_cl)), k_l2_nt,
                     0, 1, false, use_pdl, stream, rt, counters + router_counter_slot<k_cl>());
    };
    if (sms >= 160) go(std::integral_constant<int, 128>{});
    else if (sms >= 112) go(std::integral_constant<int, 64>{});
    else go(std::integral_constant<int, 32>{});
}

void launch_router_fast_l2(const Router& args, int sms, bool use_pdl, bool use_l2, Stream stream) {
    const RouterL2Args rt = make_router_l2_args(args);
    uint32_t* counters = args.workspace.counters;
    dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_router_fast_l2_impl<decltype(mc)::value, decltype(ev_c)::value>(
                rt, counters, sms, use_pdl, stream);
        });
    });
}

template <int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_gates_l2_fused_impl(const GateL2Args& a, int num_gates, int l2_b, uint32_t* counters,
                                bool use_pdl, Stream stream) {
    auto go = [&](auto b_c) {
        constexpr int k_b = decltype(b_c)::value;
        launch_dense(gates_l2_fused_kernel<k_b, M, Evict, Fmt>,
                     dim3(static_cast<unsigned>(num_gates * k_b)), k_l2_nt, 0, 1, false, use_pdl,
                     stream, a, counters);
    };
    if (l2_b == 128) go(std::integral_constant<int, 128>{});
    else if (l2_b == 64) go(std::integral_constant<int, 64>{});
    else if (l2_b == 32) go(std::integral_constant<int, 32>{});
    else go(std::integral_constant<int, 16>{});
}

void launch_gates_l2_fused(const Gates& args, int l2_b, bool use_pdl, bool use_l2, Stream stream) {
    const GateL2Args a = make_gate_l2_args(args);
    uint32_t* counters = args.workspace.counters;
    dispatch_m(args.m, "dense::gates: m must be in 1..8", [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            dispatch_gate_fmt(args.weight_format, [&](auto fmt_c) {
                launch_gates_l2_fused_impl<decltype(mc)::value, decltype(ev_c)::value,
                                           decltype(fmt_c)::value>(a, args.num_gates, l2_b,
                                                                   counters, use_pdl, stream);
            });
        });
    });
}

}  // namespace detail

void mix(const Mix& args, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    dispatch_ns(args.nblocks + 1, "dense::mix: invalid nblocks", [&](auto ns_c) {
        dispatch_m<1, 4>(args.queries_count, "dense::mix: queries_count must be in 1..4",
                         [&](auto q_c) {
                             launch_mix_ns_q<decltype(ns_c)::value, decltype(q_c)::value>(
                                 args.m, a, use_pdl, stream);
                         });
    });
}

void mix_pair(const Mix& primary, const Mix& msg, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(primary);
    const MixKernelArgs b = validate_mix_args(msg);
    SEPPIA_CHECK(msg.nblocks == 1 && msg.queries_count == 4,
                 "dense::mix_pair: msg must have nblocks == 1 and queries_count == 4");
    SEPPIA_CHECK(primary.m == msg.m, "dense::mix_pair: primary.m must equal msg.m");
    SEPPIA_CHECK(!a.copies[0].dst && !a.copies[1].dst && !b.copies[0].dst && !b.copies[1].dst,
                 "dense::mix_pair: row copies not allowed");
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    dispatch_ns(primary.nblocks + 1, "dense::mix_pair: primary nblocks must be in 1..4", [&](auto ns_c) {
        constexpr int k_ns = decltype(ns_c)::value;
        if constexpr (k_ns >= 2 && k_ns <= 5) launch_pair_q<k_ns>(primary.queries_count, primary.m, a, b, use_pdl, stream);
        else SEPPIA_CHECK(false, "dense::mix_pair: primary nblocks must be in 1..4");
    });
}

void mix_router(const Mix& mix_args, const Router& router_args, const gpu::Facts& facts,
                const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = mix_args.visit.has_ablation() || mix_args.visit.has_steer();
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(mix_args.m) && !has_edit &&
        mix_args.m == router_args.m && mix_args.queries_count == 1 &&
        mix_args.out_bf16 != nullptr && mix_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= mix_args.m + 32 &&
        router_args.workspace.scratch != nullptr &&
        router_args.workspace.scratch_bytes >= router_logits_bytes(mix_args.m) &&
        router_args.workspace.counters != nullptr &&
        router_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const RouterL2Args rt = make_router_l2_args(router_args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = router_args.workspace.counters;
    dispatch_fast_m(mix_args.m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_mix_router_m<decltype(mc)::value, decltype(ev_c)::value>(
                ns, facts.sms, ma, rt, counters, use_pdl, stream);
        });
    });
}

void mix_pair_gates(const Mix& primary, const Mix& msg, const Gates& gate_args,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = primary.visit.has_ablation() || primary.visit.has_steer() ||
                          msg.visit.has_ablation() || msg.visit.has_steer();
    const int m = primary.m;
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(m) && !has_edit &&
        msg.m == m && gate_args.m == m && gate_args.num_gates == 3 &&
        (primary.queries_count == 1 || primary.queries_count == 3) &&
        gate_args.h_shared == (primary.queries_count == 1) &&
        primary.nblocks >= 1 && primary.nblocks <= 4 &&
        msg.nblocks == 1 && msg.queries_count == 4 &&
        primary.out_bf16 == nullptr && msg.out_bf16 == nullptr &&
        primary.out_f32 == gate_args.h && msg.out_f32 == gate_args.msg &&
        facts.sms >= 2 * m + 48 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix_pair(primary, msg, paths, stream);
        gates(gate_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(primary);
    const MixKernelArgs mb = validate_mix_args(msg);
    const GateL2Args ga = make_gate_l2_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = primary.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    dispatch_fast_m(m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            dispatch_gate_fmt(gate_args.weight_format, [&](auto fmt_c) {
                launch_mix_pair_gates_m<decltype(mc)::value, decltype(ev_c)::value,
                                        decltype(fmt_c)::value>(
                    ns, primary.queries_count, facts.sms, ma, mb, ga, ws_norm, counters, use_pdl,
                    stream);
            });
        });
    });
}

void mix_gate_router(const Mix& mix_args, const Gates& gate_args, const Router& router_args,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = mix_args.visit.has_ablation() || mix_args.visit.has_steer();
    const int m = mix_args.m;
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(m) && !has_edit &&
        gate_args.m == m && router_args.m == m && gate_args.num_gates == 1 &&
        mix_args.queries_count == 1 && mix_args.nblocks >= 1 && mix_args.nblocks <= 5 &&
        mix_args.out_bf16 == nullptr && mix_args.out_f32 == gate_args.h &&
        gate_args.out_bf16 != nullptr && gate_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= 2 * m + 32 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        gates(gate_args, facts, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const GateL2Args ga = make_gate_l2_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    RouterL2Args rt = make_router_l2_args(router_args);
    rt.ws_logits = ga.ws_down;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    dispatch_fast_m(m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            dispatch_gate_fmt(gate_args.weight_format, [&](auto fmt_c) {
                launch_mix_gate_router_m<decltype(mc)::value, decltype(ev_c)::value,
                                         decltype(fmt_c)::value>(ns, ma, ga, rt, ws_norm, counters,
                                                                 use_pdl, stream);
            });
        });
    });
}

__global__ void __launch_bounds__(256)
embed_bf16_generic_kernel(const int64_t* __restrict__ tokens,
                          const __nv_bfloat16* __restrict__ table,
                          const float* __restrict__ norm_w, int hidden,
                          float* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t tok = tokens[row];
    const __nv_bfloat16* src = table + static_cast<std::size_t>(tok) * hidden;
    float* dst = out + static_cast<std::size_t>(row) * hidden;

    float ss = 0.0f;
    for (int i = tid; i < hidden; i += 256) {
        const float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    __shared__ float sm[8];
    const float inv = rsqrtf(block_reduce_sum_256(ss, sm) / static_cast<float>(hidden) + k_eps);
    for (int i = tid; i < hidden; i += 256) {
        dst[i] = __bfloat162float(src[i]) * inv * norm_w[i];
    }
}

void embed(const int64_t* tokens, int m, const void* table_bf16, const float* norm_w, float* out,
           const gpu::Paths& paths, Stream stream, int hidden) {
    SEPPIA_CHECK(m >= 1 && hidden > 0 && tokens && table_bf16 && norm_w && out,
                 "dense::embed: invalid argument");
    const auto* tbl = static_cast<const __nv_bfloat16*>(table_bf16);
    if (hidden != k_h) {
        embed_bf16_generic_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            tokens, tbl, norm_w, hidden, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    auto go = [&](auto bw_c) {
        constexpr int k_bw = decltype(bw_c)::value;
        launch_dense(embed_bf16_kernel<k_bw>, dim3(static_cast<unsigned>(m)), k_bw, 0, 1, false,
                     use_pdl, stream, tokens, tbl, norm_w, out);
    };
    if (m == 1) go(std::integral_constant<int, 512>{});
    else if (m < 4) go(std::integral_constant<int, 256>{});
    else if (m < 8) go(std::integral_constant<int, 128>{});
    else go(std::integral_constant<int, 64>{});
}

void embed(const int64_t* tokens, int m, const weights::Dense& table, const float* norm_w,
           float* out, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && tokens && table.data && table.cols == k_h && norm_w && out,
                 "dense::embed(Dense): invalid argument");
    if (table.format == weights::DenseFormat::bf16) {
        embed(tokens, m, table.data, norm_w, out, paths, stream);
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    const dim3 grid(static_cast<unsigned>(m));
    dispatch_dense_format(table.format, "dense::embed(Dense): unsupported format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        if constexpr (k_fmt != weights::DenseFormat::bf16) {
            if constexpr (k_fmt == weights::DenseFormat::int4) {
                SEPPIA_CHECK(table.group_elems == 128 && table.scales != nullptr,
                             "dense::embed int4: requires group_elems == 128");
            }
            launch_dense(embed_quant_kernel<k_fmt>, grid, 256, 0, 1, false, use_pdl, stream, tokens,
                         table, norm_w, out);
        }
    });
}

}  // namespace seppia::kernels::dense
