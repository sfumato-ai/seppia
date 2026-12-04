#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/host/math.h"

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_gate_threads = 256;
constexpr int k_warps = 4;
constexpr int k_rows_per_warp = 2;
constexpr int k_cta_rows = k_warps * k_rows_per_warp;
constexpr int k_threads = k_warps * 32;

__global__ void __launch_bounds__(k_gate_threads)
compute_gates_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                     const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                     int total, int v_heads, bool a_is_neg_exp, float* __restrict__ g_out,
                     float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_gate_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int h = idx % v_heads;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float a_val = __bfloat162float(a[idx]) + dt_bias[h];
    g_out[idx] = neg_a * detail::softplus_f32(a_val);
    beta_out[idx] = detail::sigmoid_f32(__bfloat162float(b[idx]));
}

template <int k_head_dim>
struct VecTraits;

template <>
struct VecTraits<128> {
    using Vec = float4;
    static constexpr int k_elems = 4;

    __device__ __forceinline__ static Vec zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

    template <class StateT>
    __device__ __forceinline__ static Vec load_state(const StateT* p) {
        if constexpr (std::is_same_v<StateT, __half>) {
            const uint2 u = *reinterpret_cast<const uint2*>(p);
            const float2 p0 = unpack_f16x2(u.x);
            const float2 p1 = unpack_f16x2(u.y);
            return make_float4(p0.x, p0.y, p1.x, p1.y);
        } else {
            return *reinterpret_cast<const float4*>(p);
        }
    }

    template <class StateT>
    __device__ __forceinline__ static void store_state(StateT* p, Vec v) {
        if constexpr (std::is_same_v<StateT, __half>) {
            *reinterpret_cast<uint2*>(p) =
                make_uint2(pack_f16x2(v.x, v.y), pack_f16x2(v.z, v.w));
        } else {
            *reinterpret_cast<float4*>(p) = v;
        }
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        return detail::load_bf16x4(p);
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) { return detail::dot4(a, b); }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z),
                           fmaf(a.w, b, c.w));
    }
};

template <>
struct VecTraits<64> {
    using Vec = float2;
    static constexpr int k_elems = 2;

    __device__ __forceinline__ static Vec zero() { return make_float2(0.0f, 0.0f); }

    template <class StateT>
    __device__ __forceinline__ static Vec load_state(const StateT* p) {
        if constexpr (std::is_same_v<StateT, __half>) {
            return __half22float2(*reinterpret_cast<const __half2*>(p));
        } else {
            return *reinterpret_cast<const float2*>(p);
        }
    }

    template <class StateT>
    __device__ __forceinline__ static void store_state(StateT* p, Vec v) {
        if constexpr (std::is_same_v<StateT, __half>) {
            *reinterpret_cast<__half2*>(p) = __float22half2_rn(v);
        } else {
            *reinterpret_cast<float2*>(p) = v;
        }
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
        return make_float2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) {
        return fmaf(a.x, b.x, a.y * b.y);
    }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float2(v.x * s, v.y * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float2(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y));
    }
};

template <int k_head_dim, class StateT, class OutT, class SnapT, bool k_tiled_heads,
          bool k_fused_gates>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                      const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
                      const float* __restrict__ g, const float* __restrict__ beta,
                      const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                      const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                      bool a_is_neg_exp, int gate_stride, const StateT* state_in, StateT* state_out,
                      SnapT* __restrict__ state_snapshots, OutT* __restrict__ out, int k_heads,
                      int v_heads, int v_per_k, int tokens, float eps, int eff_commit,
                      int eff_snap) {
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_layer_stride = static_cast<std::size_t>(v_heads) * state_head_stride;
    const std::size_t off0 =
        static_cast<std::size_t>(h) * state_head_stride + static_cast<std::size_t>(j0) * k_head_dim +
        static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    Vec s0 = state_in ? V::template load_state<StateT>(state_in + off0) : V::zero();
    Vec s1 = state_in ? V::template load_state<StateT>(state_in + off1) : V::zero();
    if (eff_commit == 0 && state_out) {
        V::template store_state<StateT>(state_out + off0, s0);
        V::template store_state<StateT>(state_out + off1, s1);
    }

    const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

    for (int t = 0; t < tokens; ++t) {
        Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
        const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
        qv = V::scale(qv, qinv);
        kv = V::scale(kv, kinv);

        const std::size_t gh = static_cast<std::size_t>(t) * gate_stride + h;
        float decay;
        float beta_t;
        if constexpr (k_fused_gates) {
            const float g_val = neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b);
            decay = expf(g_val);
            beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
        } else {
            decay = expf(g[gh]);
            beta_t = beta[gh];
        }

        s0 = V::scale(s0, decay);
        s1 = V::scale(s1, decay);
        const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
        const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
        const std::size_t v_base =
            static_cast<std::size_t>(t) * v_stride + static_cast<std::size_t>(h) * k_head_dim + j0;
        const float delta0 = (__bfloat162float(v[v_base]) - kv_mem0) * beta_t;
        const float delta1 = (__bfloat162float(v[v_base + 1]) - kv_mem1) * beta_t;
        s0 = V::fma(kv, delta0, s0);
        s1 = V::fma(kv, delta1, s1);

        const float o0 = warp_reduce_sum(V::dot(s0, qv));
        const float o1 = warp_reduce_sum(V::dot(s1, qv));
        if (lane == 0) {
            const std::size_t out_base =
                (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j0;
            detail::store_out<OutT>(out + out_base, o0);
            detail::store_out<OutT>(out + out_base + 1, o1);
        }

        if (state_snapshots && t < eff_snap) {
            const std::size_t snap_base = static_cast<std::size_t>(t) * state_layer_stride;
            V::template store_state<SnapT>(state_snapshots + snap_base + off0, s0);
            V::template store_state<SnapT>(state_snapshots + snap_base + off1, s1);
        }
        if (t + 1 == eff_commit && state_out) {
            V::template store_state<StateT>(state_out + off0, s0);
            V::template store_state<StateT>(state_out + off1, s1);
        }
    }
}

template <int k_head_dim, class StateT, class OutT, class SnapT, bool k_tiled_heads,
          bool k_fused_gates>
void dispatch_recurrent_kernel(dim3 grid, const Shape& shape, const __nv_bfloat16* q,
                               const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                               int k_stride, int v_stride, const float* g, const float* beta,
                               const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                               const float* dt_bias, bool a_is_neg_exp, int gate_stride,
                               const StateT* state_in, StateT* state_out, SnapT* state_snapshots,
                               OutT* out, int tokens, int eff_commit, int eff_snap,
                               cudaStream_t stream) {
    recurrent_step_kernel<k_head_dim, StateT, OutT, SnapT, k_tiled_heads, k_fused_gates>
        <<<grid, k_threads, 0, stream>>>(q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
                                         a_log, dt_bias, a_is_neg_exp, gate_stride, state_in,
                                         state_out, state_snapshots, out, shape.k_heads,
                                         shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps,
                                         eff_commit, eff_snap);
    CUDA_CHECK(cudaGetLastError());
}

template <class StateT, class OutT, class SnapT, bool k_fused_gates>
void launch_recurrent(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                      const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                      const float* g, const float* beta, const __nv_bfloat16* a,
                      const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                      bool a_is_neg_exp, const StateT* state_in, StateT* state_out, OutT* out,
                      int tokens, cudaStream_t stream, SnapT* state_snapshots, int commit_tokens,
                      int snap_tokens, int ba_stride = 0) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (commit_tokens > tokens) {
        throw std::invalid_argument("gdn::recurrent_step: commit_tokens exceeds tokens");
    }
    if (snap_tokens > tokens) {
        throw std::invalid_argument("gdn::recurrent_step: snap_tokens exceeds tokens");
    }
    if (tokens == 0) return;
    if constexpr (k_fused_gates) {
        if (!a || !b || !a_log || !dt_bias) {
            throw std::invalid_argument("gdn::recurrent_step_fused: null gate pointer");
        }
    } else {
        if (!g || !beta) {
            throw std::invalid_argument("gdn::recurrent_step: null g or beta pointer");
        }
    }

    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    const int eff_snap = snap_tokens < 0 ? tokens : snap_tokens;
    const int gate_stride = (k_fused_gates && ba_stride > 0) ? ba_stride : shape.v_heads;
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows));
    const bool tiled = (shape.head_map == HeadMap::tiled);

    if (shape.head_dim == 128) {
        if (tiled) {
            dispatch_recurrent_kernel<128, StateT, OutT, SnapT, true, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, eff_snap, stream);
        } else {
            dispatch_recurrent_kernel<128, StateT, OutT, SnapT, false, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, eff_snap, stream);
        }
    } else {
        if (tiled) {
            dispatch_recurrent_kernel<64, StateT, OutT, SnapT, true, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, eff_snap, stream);
        } else {
            dispatch_recurrent_kernel<64, StateT, OutT, SnapT, false, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, eff_snap, stream);
        }
    }
}

}  // namespace

void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                   const float* dt_bias, int tokens, int v_heads, float* g_out, float* beta_out,
                   cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens < 0 || v_heads <= 0) {
        throw std::invalid_argument("gdn::compute_gates: invalid tokens or v_heads");
    }
    if (tokens == 0) return;
    if (!a || !b || !a_log || !dt_bias || !g_out || !beta_out) {
        throw std::invalid_argument("gdn::compute_gates: null pointer");
    }
    const int total = tokens * v_heads;
    const int blocks = math::ceil_div(total, k_gate_threads);
    compute_gates_kernel<<<blocks, k_gate_threads, 0, stream>>>(a, b, a_log, dt_bias, total,
                                                                v_heads, a_is_neg_exp, g_out,
                                                                beta_out);
    CUDA_CHECK(cudaGetLastError());
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    float* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens, int snap_tokens) {
    launch_recurrent<float, float, float, false>(shape, q, k, v, q_stride, k_stride, v_stride, g,
                                                 beta, nullptr, nullptr, nullptr, nullptr, false,
                                                 state_in, state_out, out, tokens, stream,
                                                 state_snapshots, commit_tokens, snap_tokens);
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    __nv_bfloat16* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens, int snap_tokens) {
    launch_recurrent<float, __nv_bfloat16, float, false>(
        shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr, nullptr, nullptr, nullptr,
        false, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens);
}

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const float* state_in,
                           float* state_out, float* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_recurrent<float, float, __half, false>(shape, q, k, v, q_stride, k_stride, v_stride, g,
                                                  beta, nullptr, nullptr, nullptr, nullptr, false,
                                                  state_in, state_out, out, tokens, stream,
                                                  state_snapshots, commit_tokens, snap_tokens);
}

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const float* state_in,
                           float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_recurrent<float, __nv_bfloat16, __half, false>(
        shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr, nullptr, nullptr, nullptr,
        false, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens);
}

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const __half* state_in,
                           __half* state_out, float* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_recurrent<__half, float, __half, false>(shape, q, k, v, q_stride, k_stride, v_stride, g,
                                                   beta, nullptr, nullptr, nullptr, nullptr, false,
                                                   state_in, state_out, out, tokens, stream,
                                                   state_snapshots, commit_tokens, snap_tokens);
}

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const __half* state_in,
                           __half* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_recurrent<__half, __nv_bfloat16, __half, false>(
        shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr, nullptr, nullptr, nullptr,
        false, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int snap_tokens,
                          int ba_stride) {
    launch_recurrent<float, float, float, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int snap_tokens,
                          int ba_stride) {
    launch_recurrent<float, __nv_bfloat16, float, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                                 float* state_out, float* out, int tokens, cudaStream_t stream,
                                 __half* state_snapshots, int commit_tokens, int snap_tokens,
                                 int ba_stride) {
    launch_recurrent<float, float, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                                 float* state_out, __nv_bfloat16* out, int tokens,
                                 cudaStream_t stream, __half* state_snapshots, int commit_tokens,
                                 int snap_tokens, int ba_stride) {
    launch_recurrent<float, __nv_bfloat16, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const __half* state_in,
                                 __half* state_out, float* out, int tokens, cudaStream_t stream,
                                 __half* state_snapshots, int commit_tokens, int snap_tokens,
                                 int ba_stride) {
    launch_recurrent<__half, float, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const __half* state_in,
                                 __half* state_out, __nv_bfloat16* out, int tokens,
                                 cudaStream_t stream, __half* state_snapshots, int commit_tokens,
                                 int snap_tokens, int ba_stride) {
    launch_recurrent<__half, __nv_bfloat16, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

}  // namespace seppia::kernels::gdn
