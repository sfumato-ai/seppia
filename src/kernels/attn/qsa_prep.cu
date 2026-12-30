#include "kernels/attn/qsa_prep.h"

#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_common.cuh"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/norm_rope.cuh"
#include "kernels/common/pdl.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

constexpr int k_threads = 256;

using seppia::kernels::detail::find_slot_row;
using seppia::kernels::detail::rmsnorm_neox_rope_head;
using seppia::kernels::detail::rope_sincos_cody_waite;
using seppia::kernels::detail::slot_rmsnorm_neox_rope;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_ldg_dep_i32;

__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_bf16_kernel(const __nv_bfloat16* __restrict__ qg, int qg_row_stride,
                         const __nv_bfloat16* k_src, int k_row_stride,
                         const __nv_bfloat16* __restrict__ v_src, int v_row_stride,
                         const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                         __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* __restrict__ v_out, int q_heads, int kv_heads,
                         int total_slots, int head_dim, int rotary_dim, float eps,
                         double neg_2_log2_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev, bool apply_rope,
                         const int8_t* __restrict__ tree_depth_dev, QsaDirectKvStore kv_store,
                         float q_scale, bool interleaved_rope, int q_head_stride) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);
    const bool direct_kv = (kv_store.k_cache != nullptr && kv_store.v_cache != nullptr);

    seppia::kernels::pdl_wait();
    auto map_kv_ptok = [&]() -> int64_t {
        const int64_t kv_pos =
            (kv_store.kv_pos_dev != nullptr ? kv_store.kv_pos_dev[0] : kv_store.kv_pos0) + token;
        if (kv_store.block_tables == nullptr) return kv_pos;
        const int lp = static_cast<int>(kv_pos >> 4);
        if (lp < 0 || lp >= kv_store.max_pages_per_slot) return -1;
        const int pp = pdl_ldg_dep_i32(kv_store.block_tables + lp);
        if (pp < 0) return -1;
        return (static_cast<int64_t>(pp) << 4) | (kv_pos & 15);
    };
    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        const __nv_bfloat16 val =
            (tid < head_dim)
                ? __ushort_as_bfloat16(seppia::kernels::pdl_load_gpu_relaxed_u16(
                      reinterpret_cast<const uint16_t*>(
                          v_src + static_cast<std::size_t>(token) * v_row_stride +
                          static_cast<std::size_t>(vh) * head_dim + tid)))
                : __nv_bfloat16{};
        if (direct_kv) {
            const int64_t ptok = map_kv_ptok();
            if (ptok < 0) {
                seppia::kernels::pdl_trigger();
                return;
            }
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + vh;
            if (kv_store.kv_fmt == kv::Format::fp8) {
                detail::gqa_fp8_store_block<k_threads>(
                    tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim, smem,
                    static_cast<uint8_t*>(kv_store.v_cache) + tok_h * head_dim,
                    &(static_cast<float2*>(kv_store.aux_cache)[tok_h].y));
            } else if (kv_store.kv_fmt == kv::Format::int8) {
                const int groups = head_dim >> 5;
                detail::gqa_i8_store_warp32(
                    tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim,
                    static_cast<int8_t*>(kv_store.v_cache) + tok_h * head_dim,
                    static_cast<uint16_t*>(kv_store.aux_cache) + tok_h * (2 * groups) + groups);
            } else if (tid < head_dim) {
                static_cast<__nv_bfloat16*>(kv_store.v_cache)[tok_h * head_dim + tid] = val;
            }
        } else if (tid < head_dim) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * kv_heads + vh) * head_dim + tid;
            v_out[dst_off] = val;
        }
        seppia::kernels::pdl_trigger();
        return;
    }

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    uint8_t* dst_fp8 = nullptr;
    float* dst_fp8_scale = nullptr;
    int8_t* dst_i8 = nullptr;
    uint16_t* dst_i8_scales = nullptr;
    const float* norm_w = nullptr;
    float post_scale = 1.0f;
    if (slot < q_heads) {
        src = qg + static_cast<std::size_t>(token) * qg_row_stride +
              static_cast<std::size_t>(slot) * static_cast<std::size_t>(q_head_stride);
        dst = q_out + (static_cast<std::size_t>(token) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
        post_scale = q_scale;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<std::size_t>(token) * k_row_stride +
              static_cast<std::size_t>(kh) * head_dim;
        if (direct_kv) {
            const int64_t ptok = map_kv_ptok();
            if (ptok < 0) {
                seppia::kernels::pdl_trigger();
                return;
            }
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + kh;
            const std::size_t kv_base = tok_h * head_dim;
            if (kv_store.kv_fmt == kv::Format::fp8) {
                dst_fp8 = static_cast<uint8_t*>(kv_store.k_cache) + kv_base;
                dst_fp8_scale = &(static_cast<float2*>(kv_store.aux_cache)[tok_h].x);
            } else if (kv_store.kv_fmt == kv::Format::int8) {
                const int groups = head_dim >> 5;
                dst_i8 = static_cast<int8_t*>(kv_store.k_cache) + kv_base;
                dst_i8_scales = static_cast<uint16_t*>(kv_store.aux_cache) + tok_h * (2 * groups);
            } else {
                dst = static_cast<__nv_bfloat16*>(kv_store.k_cache) + kv_base;
            }
        } else {
            dst = k_out + (static_cast<std::size_t>(token) * kv_heads + kh) * head_dim;
        }
        norm_w = k_norm_w;
    }

    const int64_t delta =
        tree_depth_dev != nullptr ? static_cast<int64_t>(tree_depth_dev[token])
                                  : static_cast<int64_t>(token);
    const int64_t pos = pos_dev != nullptr ? (pos_dev[0] + delta) : (pos0 + delta);
    rmsnorm_neox_rope_head<k_threads>(src, norm_w, dst, head_dim, rotary_dim, eps,
                                      neg_2_log2_theta_over_d, pos, apply_rope, smem, s_rot,
                                      dst_fp8, dst_fp8_scale, dst_i8, dst_i8_scales, post_scale,
                                      interleaved_rope);
    seppia::kernels::pdl_trigger();
}

template <bool k_apply_rope>
__global__ void __launch_bounds__(128)
qsa_qkv_prep_bf16_hd128_warp_kernel(
    const __nv_bfloat16* __restrict__ qg, int qg_row_stride, const __nv_bfloat16* k_src,
    int k_row_stride, const __nv_bfloat16* __restrict__ v_src, int v_row_stride,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* k_out, __nv_bfloat16* __restrict__ v_out,
    int q_heads, int kv_heads, int total_slots, int total_head_slots, float eps,
    double neg_2_log2_theta_over_d, int64_t pos0, const int64_t* __restrict__ pos_dev,
    const int8_t* __restrict__ tree_depth_dev, QsaDirectKvStore kv_store, float q_scale,
    bool interleaved_rope, int q_head_stride) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int head_slot = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);

    seppia::kernels::pdl_wait();
    if (head_slot < total_head_slots) {
        const int token = head_slot / total_slots;
        const int slot = head_slot - token * total_slots;
        const bool direct_kv = (kv_store.k_cache != nullptr && kv_store.v_cache != nullptr);

        auto map_kv_ptok = [&]() -> int64_t {
            const int64_t kv_pos =
                (kv_store.kv_pos_dev != nullptr ? kv_store.kv_pos_dev[0] : kv_store.kv_pos0) +
                token;
            if (kv_store.block_tables == nullptr) return kv_pos;
            const int lp = static_cast<int>(kv_pos >> 4);
            if (lp < 0 || lp >= kv_store.max_pages_per_slot) return -1;
            const int pp = pdl_ldg_dep_i32(kv_store.block_tables + lp);
            if (pp < 0) return -1;
            return (static_cast<int64_t>(pp) << 4) | (kv_pos & 15);
        };

        auto store_head = [&](__nv_bfloat162 olo, __nv_bfloat162 ohi, __nv_bfloat16* dst,
                              uint8_t* dst_fp8, float* dst_fp8_scale, int8_t* dst_i8,
                              uint16_t* dst_i8_scales) {
            if (dst_fp8 != nullptr) {
                detail::gqa_fp8_store_warp_hd128(
                    __low2float(olo), __high2float(olo), __low2float(ohi), __high2float(ohi), lane,
                    dst_fp8, dst_fp8_scale);
            } else if (dst_i8 != nullptr) {
                detail::gqa_i8_store_warp_hd128(
                    __low2float(olo), __high2float(olo), __low2float(ohi), __high2float(ohi), lane,
                    dst_i8, dst_i8_scales);
            } else if (dst != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(dst + 2 * lane) = olo;
                *reinterpret_cast<__nv_bfloat162*>(dst + 64 + 2 * lane) = ohi;
            }
        };

        const bool is_v = (slot >= q_heads + kv_heads);
        const bool is_q = (slot < q_heads);
        const int kv_h = is_v ? (slot - q_heads - kv_heads) : (slot - q_heads);
        const __nv_bfloat16* src =
            is_q ? (qg + static_cast<std::size_t>(token) * qg_row_stride +
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(q_head_stride))
                 : ((is_v ? v_src : k_src) +
                    static_cast<std::size_t>(token) * (is_v ? v_row_stride : k_row_stride) +
                    static_cast<std::size_t>(kv_h) * 128u);

        __nv_bfloat16* dst = nullptr;
        uint8_t* dst_fp8 = nullptr;
        float* dst_fp8_scale = nullptr;
        int8_t* dst_i8 = nullptr;
        uint16_t* dst_i8_scales = nullptr;
        if (is_q) {
            dst = q_out + (static_cast<std::size_t>(token) * q_heads + slot) * 128u;
        } else if (direct_kv) {
            const int64_t ptok = map_kv_ptok();
            if (ptok >= 0) {
                const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + kv_h;
                void* cache_base = is_v ? kv_store.v_cache : kv_store.k_cache;
                if (kv_store.kv_fmt == kv::Format::fp8) {
                    dst_fp8 = static_cast<uint8_t*>(cache_base) + tok_h * 128u;
                    auto& pair_sc = static_cast<float2*>(kv_store.aux_cache)[tok_h];
                    dst_fp8_scale = is_v ? &pair_sc.y : &pair_sc.x;
                } else if (kv_store.kv_fmt == kv::Format::int8) {
                    dst_i8 = static_cast<int8_t*>(cache_base) + tok_h * 128u;
                    dst_i8_scales =
                        static_cast<uint16_t*>(kv_store.aux_cache) + tok_h * 8u + (is_v ? 4u : 0u);
                } else {
                    dst = static_cast<__nv_bfloat16*>(cache_base) + tok_h * 128u;
                }
            }
        } else {
            dst = (is_v ? v_out : k_out) +
                  (static_cast<std::size_t>(token) * kv_heads + kv_h) * 128u;
        }

        const uint32_t vlo_u =
            seppia::kernels::pdl_load_gpu_relaxed_u32(reinterpret_cast<const uint32_t*>(src + 2 * lane));
        const uint32_t vhi_u = seppia::kernels::pdl_load_gpu_relaxed_u32(
            reinterpret_cast<const uint32_t*>(src + 64 + 2 * lane));
        const __nv_bfloat162 vlo = *reinterpret_cast<const __nv_bfloat162*>(&vlo_u);
        const __nv_bfloat162 vhi = *reinterpret_cast<const __nv_bfloat162*>(&vhi_u);
        if (is_v) {
            store_head(vlo, vhi, dst, dst_fp8, dst_fp8_scale, dst_i8, dst_i8_scales);
        } else {
            float fa0 = __low2float(vlo);
            float fa1 = __high2float(vlo);
            float fb0 = __low2float(vhi);
            float fb1 = __high2float(vhi);
            const float ss = seppia::kernels::warp_reduce_sum(
                fmaf(fa0, fa0, fmaf(fa1, fa1, fmaf(fb0, fb0, fb1 * fb1))));
            float inv_rms = 0.0f;
            if (isfinite(ss)) {
                inv_rms = seppia::kernels::safe_inv_rms(ss * (1.0f / 128.0f), eps);
            } else {
                const float amax = seppia::kernels::warp_reduce_max(
                    fmaxf(fmaxf(fabsf(fa0), fabsf(fa1)), fmaxf(fabsf(fb0), fabsf(fb1))));
                if (amax > 0.0f && isfinite(amax)) {
                    const float inv_m = 1.0f / amax;
                    fa0 *= inv_m;
                    fa1 *= inv_m;
                    fb0 *= inv_m;
                    fb1 *= inv_m;
                    const float sss = seppia::kernels::warp_reduce_sum(
                        fmaf(fa0, fa0, fmaf(fa1, fa1, fmaf(fb0, fb0, fb1 * fb1))));
                    inv_rms = seppia::kernels::safe_inv_rms(sss * (1.0f / 128.0f),
                                                            (eps * inv_m) * inv_m);
                }
            }
            inv_rms *= (is_q ? q_scale : 1.0f);
            const float* norm_w = is_q ? q_norm_w : k_norm_w;
            const float2 wlo = (norm_w != nullptr)
                                   ? *reinterpret_cast<const float2*>(norm_w + 2 * lane)
                                   : make_float2(1.0f, 1.0f);
            const float2 whi = (norm_w != nullptr)
                                   ? *reinterpret_cast<const float2*>(norm_w + 64 + 2 * lane)
                                   : make_float2(1.0f, 1.0f);
            const __nv_bfloat162 nlo =
                __floats2bfloat162_rn(fa0 * inv_rms * wlo.x, fa1 * inv_rms * wlo.y);
            const __nv_bfloat162 nhi =
                __floats2bfloat162_rn(fb0 * inv_rms * whi.x, fb1 * inv_rms * whi.y);
            __nv_bfloat162 olo = nlo;
            __nv_bfloat162 ohi = nhi;
            if constexpr (k_apply_rope) {
                const int64_t delta = tree_depth_dev != nullptr
                                          ? static_cast<int64_t>(tree_depth_dev[token])
                                          : static_cast<int64_t>(token);
                const int64_t pos = pos_dev != nullptr ? (pos_dev[0] + delta) : (pos0 + delta);
                const int pair0 = interleaved_rope ? lane : (2 * lane);
                const int pair1 = interleaved_rope ? (lane + 32) : (2 * lane + 1);
                float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;
                rope_sincos_cody_waite(pair0, pos, neg_2_log2_theta_over_d, s0, c0);
                rope_sincos_cody_waite(pair1, pos, neg_2_log2_theta_over_d, s1, c1);
                const float xa0 = __low2float(nlo), xa1 = __high2float(nlo);
                const float xb0 = __low2float(nhi), xb1 = __high2float(nhi);
                if (interleaved_rope) {
                    olo = __floats2bfloat162_rn(fmaf(xa0, c0, -xa1 * s0), fmaf(xa0, s0, xa1 * c0));
                    ohi = __floats2bfloat162_rn(fmaf(xb0, c1, -xb1 * s1), fmaf(xb0, s1, xb1 * c1));
                } else {
                    olo = __floats2bfloat162_rn(fmaf(xa0, c0, -xb0 * s0), fmaf(xa1, c1, -xb1 * s1));
                    ohi = __floats2bfloat162_rn(fmaf(xa0, s0, xb0 * c0), fmaf(xa1, s1, xb1 * c1));
                }
            }
            store_head(olo, ohi, dst, dst_fp8, dst_fp8_scale, dst_i8, dst_i8_scales);
        }
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_slots_kernel(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                          int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                          const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                          __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                          const kernels::SlotInput* __restrict__ slots_dev,
                          const kernels::TreeSpec* __restrict__ slot_trees_dev,
                          const int64_t* __restrict__ slot_rope_deltas_dev, int bucket_slots,
                          int q_heads, int kv_heads, int total_slots, int head_dim, int rotary_dim,
                          float eps, double neg_2_log2_theta_over_d, bool apply_rope,
                          QsaDirectKvStore kv_store, uint32_t zero_opaque, float q_scale,
                          bool interleaved_rope, int q_head_stride) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];
    __shared__ int64_t s_pos;
    __shared__ int s_phys_page;
    __shared__ int s_kv_sub;

    const int blk = static_cast<int>(blockIdx.x);
    const int row_idx = blk / total_slots;
    const int slot = blk - row_idx * total_slots;
    const int tid = static_cast<int>(threadIdx.x);
    const bool direct_kv = (kv_store.k_cache != nullptr && kv_store.v_cache != nullptr);

    kernels::pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const int b = find_slot_row(slots_dev, bucket_slots, row_idx);
        if (b >= 0) {
            const kernels::SlotInput s = slots_dev[b];
            const int dt = row_idx - s.offset_rows;
            const int pos_off =
                (slot_trees_dev != nullptr && dt >= 0 && dt < kernels::k_max_tree_nodes)
                    ? static_cast<int>(slot_trees_dev[b].depth[dt])
                    : dt;
            const int64_t rope_delta =
                (slot_rope_deltas_dev != nullptr && s.slot_id >= 0)
                    ? slot_rope_deltas_dev[s.slot_id]
                    : 0;
            s_pos = static_cast<int64_t>(s.seq_tokens) + rope_delta + pos_off;
            if (direct_kv) {
                const int64_t kv_pos = static_cast<int64_t>(s.seq_tokens) + dt;
                const int lp = static_cast<int>(kv_pos >> 4);
                s_kv_sub = static_cast<int>(kv_pos & 15);
                s_phys_page =
                    (lp >= 0 && lp < kv_store.max_pages_per_slot)
                        ? kernels::pdl_load_gpu_relaxed_i32(
                              kv_store.block_tables +
                              static_cast<int64_t>(s.slot_id) * kv_store.max_pages_per_slot + lp)
                        : -1;
            } else {
                s_kv_sub = 0;
                s_phys_page = -1;
            }
        } else {
            s_pos = -1;
            s_kv_sub = 0;
            s_phys_page = -1;
        }
    }
    __syncthreads();
    if (s_pos < 0) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int sub = s_kv_sub;
    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        const __nv_bfloat16 val =
            (tid < head_dim)
                ? __ushort_as_bfloat16(kernels::pdl_load_gpu_relaxed_u16(
                      reinterpret_cast<const uint16_t*>(
                          v_src + static_cast<int64_t>(row_idx) * v_row_stride +
                          static_cast<int64_t>(vh) * head_dim + tid)))
                : __nv_bfloat16{};
        if (direct_kv) {
            if (s_phys_page >= 0) {
                char* const v_page = static_cast<char*>(kv_store.v_cache) +
                                     static_cast<int64_t>(s_phys_page) *
                                         kv_store.v_page_stride_bytes;
                const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + vh;
                const int64_t sub_off = sub_tok_h * head_dim;
                if (kv_store.kv_fmt == kv::Format::fp8) {
                    char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                           static_cast<int64_t>(s_phys_page) *
                                               kv_store.aux_page_stride_bytes;
                    detail::gqa_fp8_store_block<k_threads>(
                        tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim, smem,
                        reinterpret_cast<uint8_t*>(v_page) + sub_off,
                        &(reinterpret_cast<float2*>(aux_page)[sub_tok_h].y));
                } else if (kv_store.kv_fmt == kv::Format::int8) {
                    char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                           static_cast<int64_t>(s_phys_page) *
                                               kv_store.aux_page_stride_bytes;
                    const int groups = head_dim >> 5;
                    detail::gqa_i8_store_warp32(
                        tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim,
                        reinterpret_cast<int8_t*>(v_page) + sub_off,
                        reinterpret_cast<uint16_t*>(aux_page) + sub_tok_h * (2 * groups) + groups);
                } else if (tid < head_dim) {
                    reinterpret_cast<__nv_bfloat16*>(v_page)[sub_off + tid] = val;
                }
            }
        } else if (tid < head_dim) {
            const int64_t dst_off =
                (static_cast<int64_t>(row_idx) * kv_heads + vh) * head_dim + tid;
            v_out[dst_off] = val;
        }
        kernels::pdl_launch_dependents();
        return;
    }

    const __nv_bfloat16* src = nullptr;
    void* dst_data = nullptr;
    void* dst_aux = nullptr;
    kv::Format dst_fmt = kv::Format::bf16;
    const float* norm_w = nullptr;
    float post_scale = 1.0f;
    if (slot < q_heads) {
        src = qg + static_cast<int64_t>(row_idx) * qg_row_stride +
              static_cast<int64_t>(slot) * static_cast<int64_t>(q_head_stride);
        dst_data = q_out + (static_cast<int64_t>(row_idx) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
        post_scale = q_scale;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<int64_t>(row_idx) * k_row_stride +
              static_cast<int64_t>(kh) * head_dim;
        if (direct_kv) {
            if (s_phys_page < 0) {
                kernels::pdl_launch_dependents();
                return;
            }
            char* const k_page = static_cast<char*>(kv_store.k_cache) +
                                 static_cast<int64_t>(s_phys_page) * kv_store.k_page_stride_bytes;
            const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + kh;
            const int64_t sub_off = sub_tok_h * head_dim;
            if (kv_store.kv_fmt == kv::Format::fp8) {
                char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                       static_cast<int64_t>(s_phys_page) *
                                           kv_store.aux_page_stride_bytes;
                dst_data = reinterpret_cast<uint8_t*>(k_page) + sub_off;
                dst_aux = &(reinterpret_cast<float2*>(aux_page)[sub_tok_h].x);
                dst_fmt = kv::Format::fp8;
            } else if (kv_store.kv_fmt == kv::Format::int8) {
                char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                       static_cast<int64_t>(s_phys_page) *
                                           kv_store.aux_page_stride_bytes;
                const int groups = head_dim >> 5;
                dst_data = reinterpret_cast<int8_t*>(k_page) + sub_off;
                dst_aux = reinterpret_cast<uint16_t*>(aux_page) + sub_tok_h * (2 * groups);
                dst_fmt = kv::Format::int8;
            } else {
                dst_data = reinterpret_cast<__nv_bfloat16*>(k_page) + sub_off;
            }
        } else {
            dst_data = k_out + (static_cast<int64_t>(row_idx) * kv_heads + kh) * head_dim;
        }
        norm_w = k_norm_w;
    }

    slot_rmsnorm_neox_rope<k_threads>(src, norm_w, dst_data, head_dim, rotary_dim, eps,
                                      neg_2_log2_theta_over_d, s_pos, apply_rope, smem, s_rot,
                                      dst_aux, dst_fmt, post_scale, interleaved_rope);
    kernels::pdl_launch_dependents();
}

}  // namespace

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope, cudaStream_t stream,
                       const int8_t* tree_depth_dev, const QsaDirectKvStore* kv_store,
                       float q_scale, RopeKind rope_kind, int q_head_stride) {
    if (tokens <= 0) return;
    const QsaDirectKvStore kv = kv_store != nullptr ? *kv_store : QsaDirectKvStore{};
    const bool direct_kv = (kv.k_cache != nullptr && kv.v_cache != nullptr);
    SEPPIA_CHECK(qg != nullptr && k_src != nullptr && q_out != nullptr &&
                     (direct_kv || k_out != nullptr),
                 "kernels::attn::qsa_qkv_prep_bf16: null pointer");
    SEPPIA_CHECK(!direct_kv || (v_src != nullptr &&
                                (kv.kv_fmt == kv::Format::bf16 ||
                                 (kv.kv_fmt == kv::Format::fp8 && kv.aux_cache != nullptr) ||
                                 (kv.kv_fmt == kv::Format::int8 && kv.aux_cache != nullptr &&
                                  (head_dim % 32) == 0))),
                 "kernels::attn::qsa_qkv_prep_bf16: invalid direct kv store");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "kernels::attn::qsa_qkv_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!apply_rope || rotary_dim == 0 || rope_theta > 1.0f,
                 "kernels::attn::qsa_qkv_prep_bf16: invalid rope_theta");
    const bool need_v = direct_kv || (v_out != nullptr && v_src != nullptr && v_out != v_src);
    const int total_slots = q_heads + kv_heads + (need_v ? kv_heads : 0);
    if (total_slots <= 0) return;
    const bool do_rope = apply_rope && (rotary_dim > 0);
    const double neg_2_log2_theta_over_d =
        do_rope ? (-2.0 * std::log2(static_cast<double>(rope_theta)) /
                   static_cast<double>(rotary_dim))
                : 0.0;
    const int eff_q_head_stride = q_head_stride > 0 ? q_head_stride : (2 * head_dim);
    const bool interleaved_rope = (rope_kind == RopeKind::interleaved);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    auto is_aligned_8 = [](const void* p) noexcept {
        return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
    };
    const bool use_hd128_warp =
        head_dim == 128 && (!do_rope || rotary_dim == 128) && is_aligned_8(qg) &&
        (qg_row_stride & 3) == 0 && (eff_q_head_stride & 3) == 0 && is_aligned_8(k_src) &&
        (k_row_stride & 3) == 0 && is_aligned_8(q_out) &&
        (q_norm_w == nullptr || is_aligned_8(q_norm_w)) &&
        (k_norm_w == nullptr || is_aligned_8(k_norm_w)) &&
        (direct_kv ? (is_aligned_8(v_src) && (v_row_stride & 3) == 0 && is_aligned_8(kv.k_cache) &&
                      is_aligned_8(kv.v_cache) &&
                      (kv.aux_cache == nullptr || is_aligned_8(kv.aux_cache)))
                   : (is_aligned_8(k_out) && (!need_v || (is_aligned_8(v_src) &&
                                                          (v_row_stride & 3) == 0 &&
                                                          is_aligned_8(v_out)))));
    if (use_hd128_warp) {
        const int total_head_slots = tokens * total_slots;
        const dim3 warp_grid(static_cast<unsigned>(math::ceil_div(total_head_slots, 4)));
        if (do_rope) {
            CUDA_CHECK(seppia::kernels::pdl_launch(
                qsa_qkv_prep_bf16_hd128_warp_kernel<true>, warp_grid, dim3(128), 0, stream, use_pdl,
                qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w,
                q_out, k_out, v_out, q_heads, kv_heads, total_slots, total_head_slots, eps,
                neg_2_log2_theta_over_d, pos0, pos_dev, tree_depth_dev, kv, q_scale,
                interleaved_rope, eff_q_head_stride));
        } else {
            CUDA_CHECK(seppia::kernels::pdl_launch(
                qsa_qkv_prep_bf16_hd128_warp_kernel<false>, warp_grid, dim3(128), 0, stream,
                use_pdl, qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w,
                k_norm_w, q_out, k_out, v_out, q_heads, kv_heads, total_slots, total_head_slots,
                eps, neg_2_log2_theta_over_d, pos0, pos_dev, tree_depth_dev, kv, q_scale,
                interleaved_rope, eff_q_head_stride));
        }
        return;
    }
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    CUDA_CHECK(seppia::kernels::pdl_launch(
        qsa_qkv_prep_bf16_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl, qg,
        qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out, k_out,
        v_out, q_heads, kv_heads, total_slots, head_dim, rotary_dim, eps, neg_2_log2_theta_over_d,
        pos0, pos_dev, apply_rope, tree_depth_dev, kv, q_scale, interleaved_rope,
        eff_q_head_stride));
}

void qsa_qkv_prep_slots_bf16(const __nv_bfloat16* qg, int qg_row_stride,
                             const __nv_bfloat16* k_src, int k_row_stride,
                             const __nv_bfloat16* v_src, int v_row_stride, const float* q_norm_w,
                             const float* k_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int max_rows, int q_heads, int kv_heads,
                             int head_dim, int rotary_dim, float eps, float rope_theta,
                             bool apply_rope, cudaStream_t stream,
                             const QsaDirectKvStore* kv_store,
                             const kernels::TreeSpec* slot_trees_dev,
                             const int64_t* slot_rope_deltas_dev, float q_scale,
                             RopeKind rope_kind, int q_head_stride) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    QsaDirectKvStore kv = kv_store != nullptr ? *kv_store : QsaDirectKvStore{};
    if (kv.k_cache != nullptr && kv.v_cache != nullptr) {
        SEPPIA_CHECK(kv.block_tables != nullptr && kv.max_pages_per_slot > 0 &&
                         (kv.kv_fmt == kv::Format::bf16 ||
                          (kv.kv_fmt == kv::Format::fp8 && kv.aux_cache != nullptr) ||
                          (kv.kv_fmt == kv::Format::int8 && kv.aux_cache != nullptr &&
                           (head_dim % 32) == 0)),
                     "kernels::attn::qsa_qkv_prep_slots_bf16: invalid direct kv store");
        const int64_t default_stride =
            static_cast<int64_t>(gqa_k_bytes(kv.kv_fmt, k_kv_page_tokens, kv_heads, head_dim));
        if (kv.k_page_stride_bytes <= 0) kv.k_page_stride_bytes = default_stride;
        if (kv.v_page_stride_bytes <= 0) kv.v_page_stride_bytes = default_stride;
        if ((kv.kv_fmt == kv::Format::fp8 || kv.kv_fmt == kv::Format::int8) &&
            kv.aux_page_stride_bytes <= 0) {
            kv.aux_page_stride_bytes = static_cast<int64_t>(
                gqa_aux_bytes(kv.kv_fmt, k_kv_page_tokens, kv_heads, head_dim));
        }
    }
    const int total_slots = q_heads + 2 * kv_heads;
    const double neg_2_log2_theta_over_d =
        (apply_rope && rotary_dim > 0)
            ? (-2.0 * std::log2(static_cast<double>(rope_theta)) /
               static_cast<double>(rotary_dim))
            : 0.0;
    const int eff_q_head_stride = q_head_stride > 0 ? q_head_stride : (2 * head_dim);
    const bool interleaved_rope = (rope_kind == RopeKind::interleaved);
    const dim3 grid(static_cast<unsigned>(max_rows * total_slots));
    CUDA_CHECK(kernels::pdl_launch(qsa_qkv_prep_slots_kernel, grid, dim3(k_threads), 0, stream,
                                   kernels::pdl_device_enabled(), qg, qg_row_stride, k_src,
                                   k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
                                   k_out, v_out, slots_dev, slot_trees_dev, slot_rope_deltas_dev,
                                   bucket_slots, q_heads, kv_heads, total_slots, head_dim,
                                   rotary_dim, eps, neg_2_log2_theta_over_d, apply_rope, kv, 0u,
                                   q_scale, interleaved_rope, eff_q_head_stride));
}

}  // namespace seppia::kernels::attn
