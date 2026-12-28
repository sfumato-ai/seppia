#include "models/muse_glimmer/kernels.h"

#include "core/check.h"
#include "cuda/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/numerics.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::models::muse_glimmer::kernels {
namespace {

__device__ __forceinline__ void copy_row_u4_warp(const uint16_t* __restrict__ src,
                                                 uint16_t* __restrict__ dst, int row_elems,
                                                 int lane) {
    const int n_u4 = row_elems >> 3;
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = lane; i < n_u4; i += 32) {
        dst4[i] = src4[i];
    }
    const int tail_start = n_u4 << 3;
    for (int i = tail_start + lane; i < row_elems; i += 32) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ void copy_kv_row_u4(const uint16_t* __restrict__ k_src,
                                               const uint16_t* __restrict__ v_src,
                                               uint16_t* __restrict__ k_dst,
                                               uint16_t* __restrict__ v_dst, int row_elems,
                                               int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    copy_row_u4_warp((warp == 0) ? k_src : v_src, (warp == 0) ? k_dst : v_dst, row_elems, lane);
}

__global__ void __launch_bounds__(64)
swa_ring_write_one_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                          uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                          int64_t pos0, const int64_t* __restrict__ pos_dev, int window,
                          int row_elems) {
    const int64_t p = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p < 0 || window <= 0) return;
    const int64_t slot = p % static_cast<int64_t>(window);
    const int64_t off = slot * static_cast<int64_t>(row_elems);
    copy_kv_row_u4(k_src, v_src, k_ring + off, v_ring + off, row_elems,
                   static_cast<int>(threadIdx.x));
}

__global__ void __launch_bounds__(64)
swa_ring_stage_tail_and_new_kernel(const uint16_t* __restrict__ k_ring,
                                   const uint16_t* __restrict__ v_ring,
                                   const uint16_t* __restrict__ k_new,
                                   const uint16_t* __restrict__ v_new,
                                   uint16_t* __restrict__ k_stage, uint16_t* __restrict__ v_stage,
                                   int64_t pos0, const int64_t* __restrict__ pos_dev,
                                   int64_t* __restrict__ staged_pos_dev, int tokens, int window,
                                   int row_elems) {
    const int64_t p0 = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p0 < 0 || window <= 0) return;
    const int64_t win64 = static_cast<int64_t>(window);
    const int64_t max_tail = win64 - 1;
    const int64_t tail_len = (p0 < max_tail) ? p0 : max_tail;
    if (blockIdx.x == 0 && threadIdx.x == 0 && staged_pos_dev != nullptr) {
        staged_pos_dev[0] = tail_len;
        staged_pos_dev[1] = tail_len;
    }
    const int64_t total_rows = tail_len + static_cast<int64_t>(tokens);
    const int64_t base_slot = (p0 - tail_len) % win64;
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_k = (tid < 32);
    const int lane = tid & 31;
    const uint16_t* const ring_base = is_k ? k_ring : v_ring;
    const uint16_t* const new_base = is_k ? k_new : v_new;
    uint16_t* const stage_base = is_k ? k_stage : v_stage;
    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < total_rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const int64_t dst_off = row * static_cast<int64_t>(row_elems);
        const uint16_t* src = nullptr;
        if (row < tail_len) {
            const int64_t s = base_slot + row;
            const int64_t src_slot = (s >= win64) ? (s - win64) : s;
            src = ring_base + src_slot * static_cast<int64_t>(row_elems);
        } else {
            src = new_base + (row - tail_len) * static_cast<int64_t>(row_elems);
        }
        copy_row_u4_warp(src, stage_base + dst_off, row_elems, lane);
    }
}

__global__ void __launch_bounds__(64)
swa_ring_commit_range_kernel(const uint16_t* __restrict__ k_new,
                             const uint16_t* __restrict__ v_new, uint16_t* __restrict__ k_ring,
                             uint16_t* __restrict__ v_ring, int64_t pos0,
                             const int64_t* __restrict__ pos_dev, int count,
                             const seppia::kernels::TreeCommit* __restrict__ commit_dev, int window,
                             int row_elems) {
    const int64_t p0 = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p0 < 0 || window <= 0) return;
    const int n = (commit_dev != nullptr) ? min(commit_dev->count, count) : count;
    if (n <= 0) return;
    const int start = (n > window) ? (n - window) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = start + static_cast<int>(blockIdx.x); idx < n;
         idx += static_cast<int>(gridDim.x)) {
        const int src_row = (commit_dev != nullptr) ? static_cast<int>(commit_dev->path[idx]) : idx;
        if (src_row < 0) continue;
        const int64_t dst_slot = (p0 + static_cast<int64_t>(idx)) % static_cast<int64_t>(window);
        const int64_t src_off = static_cast<int64_t>(src_row) * static_cast<int64_t>(row_elems);
        const int64_t dst_off = dst_slot * static_cast<int64_t>(row_elems);
        copy_kv_row_u4(k_new + src_off, v_new + src_off, k_ring + dst_off, v_ring + dst_off,
                       row_elems, tid);
    }
}

__global__ void __launch_bounds__(64)
swa_ring_commit_layers_kernel(const SwaLayerRingArgs* __restrict__ descs, int num_layers,
                              int64_t pos0, const int64_t* __restrict__ pos_dev, int count,
                              const seppia::kernels::TreeCommit* __restrict__ commit_dev, int window,
                              int row_elems) {
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= num_layers) return;
    const int64_t p0 = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p0 < 0 || window <= 0) return;
    const int n = (commit_dev != nullptr) ? min(commit_dev->count, count) : count;
    if (n <= 0) return;
    const int start = (n > window) ? (n - window) : 0;
    const int idx = start + static_cast<int>(blockIdx.x);
    if (idx >= n) return;
    const int src_row = (commit_dev != nullptr) ? static_cast<int>(commit_dev->path[idx]) : idx;
    if (src_row < 0) return;
    const SwaLayerRingArgs d = descs[layer];
    const int64_t dst_slot = (p0 + static_cast<int64_t>(idx)) % static_cast<int64_t>(window);
    const int64_t src_off = static_cast<int64_t>(src_row) * static_cast<int64_t>(row_elems);
    const int64_t dst_off = dst_slot * static_cast<int64_t>(row_elems);
    copy_kv_row_u4(static_cast<const uint16_t*>(d.k_stash) + src_off,
                   static_cast<const uint16_t*>(d.v_stash) + src_off,
                   static_cast<uint16_t*>(d.k_ring_base) + dst_off,
                   static_cast<uint16_t*>(d.v_ring_base) + dst_off, row_elems,
                   static_cast<int>(threadIdx.x));
}

__global__ void __launch_bounds__(64)
swa_ring_write_slots_kernel(const uint16_t* __restrict__ k_src,
                            const uint16_t* __restrict__ v_src, char* __restrict__ k_ring_base,
                            char* __restrict__ v_ring_base, int64_t ring_slot_stride_bytes,
                            const seppia::kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                            int max_rows, int window, int row_elems) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= max_rows || window <= 0) return;
    int slot_idx = -1;
    for (int i = 0; i < bucket_slots; ++i) {
        const seppia::kernels::SlotInput s = slots_dev[i];
        if (s.slot_id < 0) continue;
        const int n_rows = 1 + (s.draft_tokens > 0 ? s.draft_tokens : 0);
        if (row >= s.offset_rows && row < s.offset_rows + n_rows) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx < 0) return;
    const seppia::kernels::SlotInput s = slots_dev[slot_idx];
    const int local_row = row - s.offset_rows;
    const int64_t tok_pos = static_cast<int64_t>(s.seq_tokens) + static_cast<int64_t>(local_row);
    const int64_t rslot = tok_pos % static_cast<int64_t>(window);
    const int64_t src_off = static_cast<int64_t>(row) * static_cast<int64_t>(row_elems);
    const int64_t dst_off = rslot * static_cast<int64_t>(row_elems);
    auto* const k_ring = reinterpret_cast<uint16_t*>(
        k_ring_base + static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    auto* const v_ring = reinterpret_cast<uint16_t*>(
        v_ring_base + static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    copy_kv_row_u4(k_src + src_off, v_src + src_off, k_ring + dst_off, v_ring + dst_off, row_elems,
                   static_cast<int>(threadIdx.x));
}

__global__ void __launch_bounds__(64)
swa_ring_commit_slots_layers_kernel(const SwaLayerRingArgs* __restrict__ descs, int num_layers,
                                    int64_t ring_slot_stride_bytes,
                                    const seppia::kernels::SlotInput* __restrict__ slots_dev,
                                    const int32_t* __restrict__ slot_accepted_dev,
                                    const seppia::kernels::SlotTreeCommit* __restrict__ slot_commits_dev,
                                    int bucket_slots, int max_rows, int window, int row_elems) {
    const int layer = static_cast<int>(blockIdx.y);
    const int slot_idx = static_cast<int>(blockIdx.x);
    if (layer >= num_layers || slot_idx >= bucket_slots || window <= 0) return;
    const seppia::kernels::SlotInput s = slots_dev[slot_idx];
    if (s.slot_id < 0) return;
    const int acc = (slot_commits_dev != nullptr && slot_commits_dev[slot_idx].count > 0)
                        ? static_cast<int>(slot_commits_dev[slot_idx].count)
                        : (slot_accepted_dev != nullptr ? slot_accepted_dev[slot_idx] : 1);
    if (acc <= 0) return;
    const SwaLayerRingArgs d = descs[layer];
    auto* const k_ring = reinterpret_cast<uint16_t*>(
        static_cast<char*>(d.k_ring_base) +
        static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    auto* const v_ring = reinterpret_cast<uint16_t*>(
        static_cast<char*>(d.v_ring_base) +
        static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    const auto* const k_st = static_cast<const uint16_t*>(d.k_stash);
    const auto* const v_st = static_cast<const uint16_t*>(d.v_stash);
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = 0; i < acc; ++i) {
        const int local_src =
            (slot_commits_dev != nullptr && slot_commits_dev[slot_idx].count > 0)
                ? static_cast<int>(slot_commits_dev[slot_idx].path[i])
                : i;
        const int src_row = s.offset_rows + local_src;
        if (src_row < 0 || src_row >= max_rows) continue;
        const int64_t rslot =
            (static_cast<int64_t>(s.seq_tokens) + static_cast<int64_t>(i)) %
            static_cast<int64_t>(window);
        const int64_t src_off = static_cast<int64_t>(src_row) * static_cast<int64_t>(row_elems);
        const int64_t dst_off = rslot * static_cast<int64_t>(row_elems);
        copy_kv_row_u4(k_st + src_off, v_st + src_off, k_ring + dst_off, v_ring + dst_off,
                       row_elems, tid);
    }
}

__global__ void __launch_bounds__(512, 2)
post_norm_add_pre_norm_bf16_kernel(const __nv_bfloat16* __restrict__ sub_in,
                                   __nv_bfloat16* __restrict__ res_io,
                                   __nv_bfloat16* __restrict__ next_out,
                                   const float* __restrict__ post_w, float post_eps,
                                   const float* __restrict__ pre_w, float pre_eps, int rows,
                                   int hidden) {
    __shared__ __align__(16) uint16_t s_row[8192];
    __shared__ float s_red[16];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int vecs = hidden >> 2;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const auto* const sub_v = reinterpret_cast<const uint2*>(sub_in + row_off);
    auto* const res_v = reinterpret_cast<uint2*>(res_io + row_off);
    auto* const out_v = reinterpret_cast<uint2*>(next_out + row_off);
    auto* const sm_v = reinterpret_cast<uint2*>(s_row);
    const auto* const pw4 = reinterpret_cast<const float4*>(post_w);
    const auto* const nw4 = reinterpret_cast<const float4*>(pre_w);

    float sq_post = 0.0f;
    for (int i = tid; i < vecs; i += 512) {
        const uint2 v = sub_v[i];
        sm_v[i] = v;
        const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        sq_post = fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, sq_post))));
    }
    const float inv_post = rsqrtf(
        seppia::kernels::block_reduce_sum<512>(sq_post, s_red) / static_cast<float>(hidden) + post_eps);

    float sq_pre = 0.0f;
    for (int i = tid; i < vecs; i += 512) {
        const uint2 sv = sm_v[i];
        const uint2 rv = res_v[i];
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
        const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
        const float4 w = (pw4 != nullptr) ? __ldg(pw4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float n0 = __bfloat162float(__float2bfloat16_rn(s0.x * inv_post * w.x));
        const float n1 = __bfloat162float(__float2bfloat16_rn(s0.y * inv_post * w.y));
        const float n2 = __bfloat162float(__float2bfloat16_rn(s1.x * inv_post * w.z));
        const float n3 = __bfloat162float(__float2bfloat16_rn(s1.y * inv_post * w.w));
        const __nv_bfloat162 out0 = __floats2bfloat162_rn(r0.x + n0, r0.y + n1);
        const __nv_bfloat162 out1 = __floats2bfloat162_rn(r1.x + n2, r1.y + n3);
        const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&out0),
                                        *reinterpret_cast<const uint32_t*>(&out1));
        res_v[i] = packed;
        sm_v[i] = packed;
        const float2 f0 = __bfloat1622float2(out0);
        const float2 f1 = __bfloat1622float2(out1);
        sq_pre = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq_pre))));
    }
    const float inv_pre = rsqrtf(
        seppia::kernels::block_reduce_sum<512>(sq_pre, s_red) / static_cast<float>(hidden) + pre_eps);

    for (int i = tid; i < vecs; i += 512) {
        const uint2 rv = sm_v[i];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
        const float4 w = (nw4 != nullptr) ? __ldg(nw4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * inv_pre * w.x, f0.y * inv_pre * w.y);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * inv_pre * w.z, f1.y * inv_pre * w.w);
        out_v[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0),
                              *reinterpret_cast<const uint32_t*>(&o1));
    }
}

__global__ void __launch_bounds__(256)
apply_edit_bf16_kernel(__nv_bfloat16* __restrict__ x, int rows, int hidden, weights::edit::Visit visit) {
    __shared__ float s_red[8];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* const row_ptr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);

    const bool has_abl = visit.has_ablation() && visit.ablation_dir != nullptr &&
                         visit.ablation_params != nullptr;
    const bool has_det = has_abl && visit.ablation == weights::edit::AblationKind::detected &&
                         visit.ablation_detector != nullptr;
    const bool has_steer = visit.has_steer();

    float coeff = 0.0f;
    if (has_abl) {
        float dot_r = 0.0f;
        float dot_d = 0.0f;
        for (int c = tid; c < hidden; c += 256) {
            const float v = __bfloat162float(row_ptr[c]);
            dot_r += v * visit.ablation_dir[c];
            if (has_det) dot_d += v * visit.ablation_detector[c];
        }
        dot_r = seppia::kernels::block_reduce_sum<256>(dot_r, s_red);
        if (has_det) dot_d = seppia::kernels::block_reduce_sum<256>(dot_d, s_red);
        __shared__ float s_coeff;
        if (tid == 0) {
            const float4 ap = *reinterpret_cast<const float4*>(visit.ablation_params);
            if (has_det) {
                s_coeff = (dot_d > ap.w) ? (ap.x * fmaxf(dot_r - ap.y, ap.z)) : 0.0f;
            } else {
                s_coeff = ap.x * fmaxf(dot_r - ap.y, ap.z);
            }
        }
        __syncthreads();
        coeff = s_coeff;
    }

    const float sa = has_steer ? visit.steer_alpha : 0.0f;
    for (int c = tid; c < hidden; c += 256) {
        float v = __bfloat162float(row_ptr[c]);
        if (has_abl && coeff != 0.0f) v -= coeff * visit.ablation_dir[c];
        if (has_steer) v += sa * visit.steer_vec[c];
        row_ptr[c] = __float2bfloat16(v);
    }
}

}  // namespace

void swa_ring_write_one(const void* k_src_bf16, const void* v_src_bf16, void* k_ring_bf16,
                        void* v_ring_bf16, int64_t pos0, const int64_t* pos_dev, int window,
                        int kv_heads, int head_dim, Stream stream) {
    SEPPIA_CHECK(k_src_bf16 != nullptr && v_src_bf16 != nullptr && k_ring_bf16 != nullptr &&
                     v_ring_bf16 != nullptr,
                 "muse_glimmer::swa_ring_write_one: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_write_one: invalid dims");
    const int row_elems = kv_heads * head_dim;
    swa_ring_write_one_kernel<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_src_bf16), static_cast<const uint16_t*>(v_src_bf16),
        static_cast<uint16_t*>(k_ring_bf16), static_cast<uint16_t*>(v_ring_bf16), pos0, pos_dev,
        window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_stage_tail_and_new(const void* k_ring_bf16, const void* v_ring_bf16,
                                 const void* k_new_bf16, const void* v_new_bf16,
                                 void* k_stage_bf16, void* v_stage_bf16, int64_t pos0,
                                 const int64_t* pos_dev, int64_t* staged_pos_dev, int tokens,
                                 int window, int kv_heads, int head_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(k_ring_bf16 != nullptr && v_ring_bf16 != nullptr && k_new_bf16 != nullptr &&
                     v_new_bf16 != nullptr && k_stage_bf16 != nullptr && v_stage_bf16 != nullptr,
                 "muse_glimmer::swa_ring_stage_tail_and_new: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_stage_tail_and_new: invalid dims");
    const int row_elems = kv_heads * head_dim;
    const int64_t max_tail = static_cast<int64_t>(window - 1);
    const int64_t total_rows =
        (pos_dev != nullptr ? max_tail : std::min(pos0, max_tail)) + static_cast<int64_t>(tokens);
    const unsigned grid = static_cast<unsigned>(std::clamp<int64_t>(total_rows, 1, 512));
    swa_ring_stage_tail_and_new_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_ring_bf16), static_cast<const uint16_t*>(v_ring_bf16),
        static_cast<const uint16_t*>(k_new_bf16), static_cast<const uint16_t*>(v_new_bf16),
        static_cast<uint16_t*>(k_stage_bf16), static_cast<uint16_t*>(v_stage_bf16), pos0, pos_dev,
        staged_pos_dev, tokens, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_commit_range(const void* k_new_bf16, const void* v_new_bf16, void* k_ring_bf16,
                           void* v_ring_bf16, int64_t pos0, const int64_t* pos_dev, int count,
                           const seppia::kernels::TreeCommit* commit_dev, int window, int kv_heads,
                           int head_dim, Stream stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(k_new_bf16 != nullptr && v_new_bf16 != nullptr && k_ring_bf16 != nullptr &&
                     v_ring_bf16 != nullptr,
                 "muse_glimmer::swa_ring_commit_range: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_commit_range: invalid dims");
    const int row_elems = kv_heads * head_dim;
    const unsigned grid = static_cast<unsigned>(std::clamp(std::min(count, window), 1, 512));
    swa_ring_commit_range_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_new_bf16), static_cast<const uint16_t*>(v_new_bf16),
        static_cast<uint16_t*>(k_ring_bf16), static_cast<uint16_t*>(v_ring_bf16), pos0, pos_dev,
        count, commit_dev, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_commit_layers(const SwaLayerRingArgs* descs_dev, int num_layers, int64_t pos0,
                            const int64_t* pos_dev, int count,
                            const seppia::kernels::TreeCommit* commit_dev, int window, int kv_heads,
                            int head_dim, Stream stream) {
    if (num_layers <= 0 || count <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_commit_layers: invalid args");
    const int row_elems = kv_heads * head_dim;
    const dim3 grid(static_cast<unsigned>(std::min(count, window)),
                    static_cast<unsigned>(num_layers));
    swa_ring_commit_layers_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        descs_dev, num_layers, pos0, pos_dev, count, commit_dev, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_write_slots(const void* k_src_bf16, const void* v_src_bf16, void* k_ring_base_bf16,
                          void* v_ring_base_bf16, int64_t ring_slot_stride_bytes,
                          const seppia::kernels::SlotInput* slots_dev, int bucket_slots, int max_rows,
                          int window, int kv_heads, int head_dim, Stream stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(k_src_bf16 != nullptr && v_src_bf16 != nullptr && k_ring_base_bf16 != nullptr &&
                     v_ring_base_bf16 != nullptr && slots_dev != nullptr,
                 "muse_glimmer::swa_ring_write_slots: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_write_slots: invalid dims");
    const int row_elems = kv_heads * head_dim;
    swa_ring_write_slots_kernel<<<static_cast<unsigned>(max_rows), 64, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_src_bf16), static_cast<const uint16_t*>(v_src_bf16),
        static_cast<char*>(k_ring_base_bf16), static_cast<char*>(v_ring_base_bf16),
        ring_slot_stride_bytes, slots_dev, bucket_slots, max_rows, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_commit_slots_layers(const SwaLayerRingArgs* descs_dev, int num_layers,
                                  int64_t ring_slot_stride_bytes,
                                  const seppia::kernels::SlotInput* slots_dev,
                                  const int32_t* slot_accepted_dev,
                                  const seppia::kernels::SlotTreeCommit* slot_commits_dev,
                                  int bucket_slots, int max_rows, int window, int kv_heads,
                                  int head_dim, Stream stream) {
    if (num_layers <= 0 || bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && slots_dev != nullptr && window > 0 && kv_heads > 0 &&
                     head_dim > 0,
                 "muse_glimmer::swa_ring_commit_slots_layers: invalid args");
    const int row_elems = kv_heads * head_dim;
    const dim3 grid(static_cast<unsigned>(bucket_slots), static_cast<unsigned>(num_layers));
    swa_ring_commit_slots_layers_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        descs_dev, num_layers, ring_slot_stride_bytes, slots_dev, slot_accepted_dev,
        slot_commits_dev, bucket_slots, max_rows, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void apply_edit_bf16(void* x_bf16, int rows, int hidden, const weights::edit::Visit& visit, Stream stream) {
    if (rows <= 0 || hidden <= 0 || !visit.is_active()) return;
    SEPPIA_CHECK(x_bf16 != nullptr, "muse_glimmer::apply_edit_bf16: null x_bf16");
    apply_edit_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0,
                             static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(x_bf16), rows, hidden, visit);
    CUDA_CHECK(cudaGetLastError());
}

void post_norm_add_pre_norm_bf16(const void* sub_bf16, void* residual_io_bf16,
                                 void* next_norm_out_bf16, const float* post_w, float post_eps,
                                 const float* pre_w, float pre_eps, int rows, int hidden,
                                 Stream stream) {
    if (rows <= 0 || hidden <= 0) return;
    SEPPIA_CHECK(sub_bf16 != nullptr && residual_io_bf16 != nullptr && next_norm_out_bf16 != nullptr,
                 "muse_glimmer::post_norm_add_pre_norm_bf16: null pointer");
    SEPPIA_CHECK(hidden <= 8192 && (hidden & 3) == 0,
                 "muse_glimmer::post_norm_add_pre_norm_bf16: invalid hidden");
    post_norm_add_pre_norm_bf16_kernel<<<static_cast<unsigned>(rows), 512, 0,
                                         static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(sub_bf16), static_cast<__nv_bfloat16*>(residual_io_bf16),
        static_cast<__nv_bfloat16*>(next_norm_out_bf16), post_w, post_eps, pre_w, pre_eps, rows,
        hidden);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void __launch_bounds__(256)
vit_patchify_bf16_kernel(const float* __restrict__ rgb, __nv_bfloat16* __restrict__ out, int grid_h,
                         int grid_w, int patch_size) {
    const int p = static_cast<int>(blockIdx.x);
    const int n_patches = grid_h * grid_w;
    if (p >= n_patches) return;
    const int pr = p / grid_w;
    const int pc = p % grid_w;
    const int target_w = grid_w * patch_size;
    const int hw = patch_size * patch_size;
    const int patch_elems = 3 * hw;
    __nv_bfloat16* const dst =
        out + static_cast<std::size_t>(p) * static_cast<std::size_t>(patch_elems);
    for (int i = static_cast<int>(threadIdx.x); i < patch_elems; i += 256) {
        const int ch = i / hw;
        const int rem = i - ch * hw;
        const int py = rem / patch_size;
        const int px = rem - py * patch_size;
        const int y = pr * patch_size + py;
        const int x = pc * patch_size + px;
        const std::size_t rgb_idx =
            (static_cast<std::size_t>(y) * static_cast<std::size_t>(target_w) +
             static_cast<std::size_t>(x)) *
                3u +
            static_cast<std::size_t>(ch);
        dst[i] = __float2bfloat16_rn(rgb[rgb_idx]);
    }
}

__global__ void __launch_bounds__(256)
vit_add_pos_emb_bilinear_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ table, int grid_h,
                                     int grid_w, int table_side, int hidden) {
    const int p = static_cast<int>(blockIdx.x);
    if (p >= grid_h * grid_w) return;
    const int r = p / grid_w;
    const int c = p % grid_w;

    const float sy = (static_cast<float>(r) + 0.5f) *
                         (static_cast<float>(table_side) / static_cast<float>(grid_h)) -
                     0.5f;
    const float sx = (static_cast<float>(c) + 0.5f) *
                         (static_cast<float>(table_side) / static_cast<float>(grid_w)) -
                     0.5f;
    const int y0 = static_cast<int>(floorf(sy));
    const int x0 = static_cast<int>(floorf(sx));
    const int y1 = y0 + 1;
    const int x1 = x0 + 1;
    const float wy1 = sy - static_cast<float>(y0);
    const float wy0 = 1.0f - wy1;
    const float wx1 = sx - static_cast<float>(x0);
    const float wx0 = 1.0f - wx1;

    const float w00 = (y0 >= 0 && y0 < table_side && x0 >= 0 && x0 < table_side) ? (wy0 * wx0) : 0.0f;
    const float w01 = (y0 >= 0 && y0 < table_side && x1 >= 0 && x1 < table_side) ? (wy0 * wx1) : 0.0f;
    const float w10 = (y1 >= 0 && y1 < table_side && x0 >= 0 && x0 < table_side) ? (wy1 * wx0) : 0.0f;
    const float w11 = (y1 >= 0 && y1 < table_side && x1 >= 0 && x1 < table_side) ? (wy1 * wx1) : 0.0f;

    const int cy0 = max(0, min(table_side - 1, y0));
    const int cy1 = max(0, min(table_side - 1, y1));
    const int cx0 = max(0, min(table_side - 1, x0));
    const int cx1 = max(0, min(table_side - 1, x1));

    const __nv_bfloat16* const t00 =
        table + static_cast<std::size_t>(cy0 * table_side + cx0) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* const t01 =
        table + static_cast<std::size_t>(cy0 * table_side + cx1) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* const t10 =
        table + static_cast<std::size_t>(cy1 * table_side + cx0) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* const t11 =
        table + static_cast<std::size_t>(cy1 * table_side + cx1) * static_cast<std::size_t>(hidden);
    __nv_bfloat16* const xp = x + static_cast<std::size_t>(p) * static_cast<std::size_t>(hidden);

    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += 256) {
        float pos_v = 0.0f;
        if (w00 != 0.0f) pos_v = fmaf(w00, __bfloat162float(t00[d]), pos_v);
        if (w01 != 0.0f) pos_v = fmaf(w01, __bfloat162float(t01[d]), pos_v);
        if (w10 != 0.0f) pos_v = fmaf(w10, __bfloat162float(t10[d]), pos_v);
        if (w11 != 0.0f) pos_v = fmaf(w11, __bfloat162float(t11[d]), pos_v);
        xp[d] = __float2bfloat16_rn(__bfloat162float(xp[d]) + pos_v);
    }
}

__global__ void __launch_bounds__(128)
vit_rope_2d_axial_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                              int grid_h, int grid_w, int heads, int head_dim, int qkv_stride,
                              float log_theta, bool interleaved_rope) {
    const int p = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (p >= grid_h * grid_w || h >= heads) return;
    const int r = p / grid_w;
    const int c = p % grid_w;
    const int half = head_dim >> 1;
    const int quarter = half >> 1;
    const int idx = static_cast<int>(threadIdx.x);
    if (idx >= half) return;

    const bool is_h = (idx >= quarter);
    const int pair = is_h ? (idx - quarter) : idx;
    const double pos = static_cast<double>(is_h ? (r + 1) : (c + 1));
    constexpr double k_inv_ln2 = 1.442695040888963407359924681001892137;
    const double neg_2_log2_theta_over_d =
        -2.0 * (static_cast<double>(log_theta) * k_inv_ln2) / static_cast<double>(half);
    const double inv_freq = seppia::kernels::rope_base_inv_freq_f64(pair, neg_2_log2_theta_over_d);
    float sv = 0.0f;
    float cv = 0.0f;
    seppia::kernels::rope_sincos_exact(pos * inv_freq, sv, cv);

    const int i0 = interleaved_rope ? (2 * idx) : idx;
    const int i1 = interleaved_rope ? (2 * idx + 1) : (idx + half);
    const std::size_t row_off =
        static_cast<std::size_t>(p) * static_cast<std::size_t>(qkv_stride) +
        static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);

    auto rotate = [&](__nv_bfloat16* ptr) {
        const float x0 = __bfloat162float(ptr[row_off + static_cast<std::size_t>(i0)]);
        const float x1 = __bfloat162float(ptr[row_off + static_cast<std::size_t>(i1)]);
        ptr[row_off + static_cast<std::size_t>(i0)] = __float2bfloat16_rn(x0 * cv - x1 * sv);
        ptr[row_off + static_cast<std::size_t>(i1)] = __float2bfloat16_rn(x1 * cv + x0 * sv);
    };
    rotate(q);
    rotate(k);
}

__device__ __forceinline__ int vit_swizzle96(int row, int chunk) {
    return (row * 12 + (chunk ^ ((row >> 1) & 3))) << 3;
}

__global__ void __launch_bounds__(128, 2)
vit_attn_tc_hd96_bf16_f32accum_kernel(const uint16_t* __restrict__ q,
                                      const uint16_t* __restrict__ k,
                                      const uint16_t* __restrict__ v,
                                      __nv_bfloat16* __restrict__ out, int grid_h, int grid_w,
                                      int heads, int qkv_stride, int window_patches, int n_win_c,
                                      float scale_log2e) {
    constexpr int k_hd = 96;
    constexpr int k_dch = 12;
    constexpr int k_br = 64;
    constexpr int k_bc = 32;
    constexpr int k_nt = 128;

    const int q_tile = static_cast<int>(blockIdx.x);
    const int w_idx = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.z);
    if (h >= heads) return;

    const int wr = (window_patches > 0) ? (w_idx / n_win_c) : 0;
    const int wc = (window_patches > 0) ? (w_idx - wr * n_win_c) : 0;
    const int r0 = (window_patches > 0) ? (wr * window_patches) : 0;
    const int r1 = (window_patches > 0) ? min(grid_h, r0 + window_patches) : grid_h;
    const int c0 = (window_patches > 0) ? (wc * window_patches) : 0;
    const int c1 = (window_patches > 0) ? min(grid_w, c0 + window_patches) : grid_w;
    const int w_w = c1 - c0;
    const int win_len = (r1 - r0) * w_w;
    const int q_base = q_tile * k_br;
    if (q_base >= win_len) return;

    auto patch_of = [&](int local_idx) -> int {
        if (window_patches <= 0) return local_idx;
        const int lr = local_idx / w_w;
        const int lc = local_idx - lr * w_w;
        return (r0 + lr) * grid_w + (c0 + lc);
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const std::size_t in_stride = static_cast<std::size_t>(qkv_stride);
    const std::size_t out_stride = static_cast<std::size_t>(heads) * static_cast<std::size_t>(k_hd);
    const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(k_hd);

    __shared__ __align__(16) uint16_t s_q[k_br * k_hd];
    __shared__ __align__(16) uint16_t s_kv[k_bc * k_hd];

#pragma unroll
    for (int u = 0; u < (k_br * k_dch) / k_nt; ++u) {
        const int id = tid + u * k_nt;
        const int r = id / k_dch;
        const int c = id - r * k_dch;
        const int local_q = min(q_base + r, win_len - 1);
        const int p = patch_of(local_q);
        seppia::kernels::cp_async16(s_q + vit_swizzle96(r, c),
                            q + static_cast<std::size_t>(p) * in_stride + h_off + c * 8);
    }
    seppia::kernels::cp_async_commit();
    seppia::kernels::cp_async_wait<0>();
    __syncthreads();

    float o[k_hd / 8][4];
#pragma unroll
    for (int dt = 0; dt < k_hd / 8; ++dt) {
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    }
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

#pragma unroll 1
    for (int j0 = 0; j0 < win_len; j0 += k_bc) {
#pragma unroll
        for (int u = 0; u < (k_bc * k_dch) / k_nt; ++u) {
            const int id = tid + u * k_nt;
            const int r = id / k_dch;
            const int c = id - r * k_dch;
            const int local_k = min(j0 + r, win_len - 1);
            const int p = patch_of(local_k);
            seppia::kernels::cp_async16(s_kv + vit_swizzle96(r, c),
                                k + static_cast<std::size_t>(p) * in_stride + h_off + c * 8);
        }
        seppia::kernels::cp_async_commit();
        seppia::kernels::cp_async_wait<0>();
        __syncthreads();

        float sc[k_bc / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_bc / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        }
#pragma unroll 2
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t qa[4];
            seppia::kernels::ldmatrix_x4(
                qa, s_q + vit_swizzle96(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            uint32_t kb[2][4];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                seppia::kernels::ldmatrix_x4(
                    kb[np], s_kv + vit_swizzle96(np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                 kk * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                seppia::kernels::mma_m16n8k16_bf16(sc[2 * np], qa, kb[np][0], kb[np][1]);
                seppia::kernels::mma_m16n8k16_bf16(sc[2 * np + 1], qa, kb[np][2], kb[np][3]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < (k_bc * k_dch) / k_nt; ++u) {
            const int id = tid + u * k_nt;
            const int r = id / k_dch;
            const int c = id - r * k_dch;
            const int local_v = min(j0 + r, win_len - 1);
            const int p = patch_of(local_v);
            seppia::kernels::cp_async16(s_kv + vit_swizzle96(r, c),
                                v + static_cast<std::size_t>(p) * in_stride + h_off + c * 8);
        }
        seppia::kernels::cp_async_commit();

        float rmax[2] = {m[0], m[1]};
        const bool tail = (j0 + k_bc > win_len);
        if (!tail) {
#pragma unroll
            for (int nt = 0; nt < k_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float x = sc[nt][e] * scale_log2e;
                    sc[nt][e] = x;
                    rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < k_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int k_tok = j0 + nt * 8 + t4 * 2 + (e & 1);
                    const float x = (k_tok < win_len) ? (sc[nt][e] * scale_log2e) : -INFINITY;
                    sc[nt][e] = x;
                    rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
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
            alpha[r] = (m[r] == -INFINITY) ? 0.0f : seppia::kernels::ex2_approx_ftz(m[r] - mref[r]);
            m[r] = rmax[r];
            l[r] *= alpha[r];
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_hd / 8; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[k_bc / 16][4];
#pragma unroll
        for (int kk = 0; kk < k_bc / 16; ++kk) {
            const float p00 = seppia::kernels::ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
            const float p01 = seppia::kernels::ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
            const float p02 = seppia::kernels::ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
            const float p03 = seppia::kernels::ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
            const float p10 = seppia::kernels::ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
            const float p11 = seppia::kernels::ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
            const float p12 = seppia::kernels::ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
            const float p13 = seppia::kernels::ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[kk][0] = seppia::kernels::pack_bf16x2(p00, p01);
            pa[kk][1] = seppia::kernels::pack_bf16x2(p02, p03);
            pa[kk][2] = seppia::kernels::pack_bf16x2(p10, p11);
            pa[kk][3] = seppia::kernels::pack_bf16x2(p12, p13);
        }

        seppia::kernels::cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < k_bc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < k_hd / 16; ++dp) {
                uint32_t vb[4];
                seppia::kernels::ldmatrix_x4_trans(
                    vb, s_kv + vit_swizzle96(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                             dp * 2 + (lane >> 4)));
                seppia::kernels::mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                seppia::kernels::mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    float inv_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        inv_l[r] = (l[r] > 0.0f) ? __fdividef(1.0f, l[r]) : 0.0f;
    }

    auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_hd;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int dt = 0; dt < k_hd / 8; ++dt) {
            s_out_w[gid * k_hd + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
            s_out_w[gid * k_hd + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
        }
        __syncwarp();
        for (int rr = 0; rr < 8; ++rr) {
            const int local_q = q_base + warp * 16 + r * 8 + rr;
            if (local_q >= win_len) break;
            const float inv_l_row = __shfl_sync(0xFFFFFFFFu, inv_l[r], rr * 4);
            const int p = patch_of(local_q);
            __nv_bfloat16* const op = out + static_cast<std::size_t>(p) * out_stride + h_off;
#pragma unroll
            for (int k_d = 0; k_d < 3; ++k_d) {
                const int d = lane + k_d * 32;
                op[d] = __float2bfloat16_rn(s_out_w[rr * k_hd + d] * inv_l_row);
            }
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(128)
vit_attn_bf16_f32accum_kernel(const __nv_bfloat16* __restrict__ q,
                              const __nv_bfloat16* __restrict__ k,
                              const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                              int grid_h, int grid_w, int heads, int head_dim, int qkv_stride,
                              int window_patches, float scale) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q_row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h = static_cast<int>(blockIdx.y);
    const int n_patches = grid_h * grid_w;
    if (q_row >= n_patches || h >= heads) return;

    const std::size_t in_stride = static_cast<std::size_t>(qkv_stride);
    const std::size_t out_stride = static_cast<std::size_t>(heads) * static_cast<std::size_t>(head_dim);
    const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
    const __nv_bfloat16* const qp = q + static_cast<std::size_t>(q_row) * in_stride + h_off;

    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const float q0 = (d0 < head_dim) ? __bfloat162float(qp[d0]) : 0.0f;
    const float q1 = (d1 < head_dim) ? __bfloat162float(qp[d1]) : 0.0f;
    const float q2 = (d2 < head_dim) ? __bfloat162float(qp[d2]) : 0.0f;
    const float q3 = (d3 < head_dim) ? __bfloat162float(qp[d3]) : 0.0f;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;
    float o3 = 0.0f;

    auto attend_k = [&](int k_row) {
        const __nv_bfloat16* const kp = k + static_cast<std::size_t>(k_row) * in_stride + h_off;
        const __nv_bfloat16* const vp = v + static_cast<std::size_t>(k_row) * in_stride + h_off;
        float dot = 0.0f;
        if (d0 < head_dim) dot = fmaf(q0, __bfloat162float(kp[d0]), dot);
        if (d1 < head_dim) dot = fmaf(q1, __bfloat162float(kp[d1]), dot);
        if (d2 < head_dim) dot = fmaf(q2, __bfloat162float(kp[d2]), dot);
        if (d3 < head_dim) dot = fmaf(q3, __bfloat162float(kp[d3]), dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        const float p_w = expf(score - m_new);
        m_val = m_new;
        l_val = fmaf(l_val, alpha, p_w);
        if (d0 < head_dim) o0 = fmaf(o0, alpha, p_w * __bfloat162float(vp[d0]));
        if (d1 < head_dim) o1 = fmaf(o1, alpha, p_w * __bfloat162float(vp[d1]));
        if (d2 < head_dim) o2 = fmaf(o2, alpha, p_w * __bfloat162float(vp[d2]));
        if (d3 < head_dim) o3 = fmaf(o3, alpha, p_w * __bfloat162float(vp[d3]));
    };

    if (window_patches > 0) {
        const int qr = q_row / grid_w;
        const int qc = q_row % grid_w;
        const int r0 = (qr / window_patches) * window_patches;
        const int c0 = (qc / window_patches) * window_patches;
        const int r1 = min(grid_h, r0 + window_patches);
        const int c1 = min(grid_w, c0 + window_patches);
        for (int kr = r0; kr < r1; ++kr) {
            const int row_base = kr * grid_w;
            for (int kc = c0; kc < c1; ++kc) {
                attend_k(row_base + kc);
            }
        }
    } else {
        for (int k_row = 0; k_row < n_patches; ++k_row) {
            attend_k(k_row);
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    __nv_bfloat16* const op = out + static_cast<std::size_t>(q_row) * out_stride + h_off;
    if (d0 < head_dim) op[d0] = __float2bfloat16_rn(o0 * inv_l);
    if (d1 < head_dim) op[d1] = __float2bfloat16_rn(o1 * inv_l);
    if (d2 < head_dim) op[d2] = __float2bfloat16_rn(o2 * inv_l);
    if (d3 < head_dim) op[d3] = __float2bfloat16_rn(o3 * inv_l);
}

__global__ void __launch_bounds__(256)
vit_pixel_shuffle_2x2_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                  __nv_bfloat16* __restrict__ dst, int grid_h, int grid_w,
                                  int hidden) {
    const int merged_h = grid_h >> 1;
    const int merged_w = grid_w >> 1;
    const int mp = static_cast<int>(blockIdx.x);
    if (mp >= merged_h * merged_w) return;
    const int mr = mp / merged_w;
    const int mc = mp % merged_w;
    const int out_dim = hidden * 4;
    __nv_bfloat16* const dp = dst + static_cast<std::size_t>(mp) * static_cast<std::size_t>(out_dim);
    const __nv_bfloat16* const s00 =
        src + static_cast<std::size_t>((mr * 2 + 0) * grid_w + (mc * 2 + 0)) *
                  static_cast<std::size_t>(hidden);
    const __nv_bfloat16* const s01 =
        src + static_cast<std::size_t>((mr * 2 + 0) * grid_w + (mc * 2 + 1)) *
                  static_cast<std::size_t>(hidden);
    const __nv_bfloat16* const s10 =
        src + static_cast<std::size_t>((mr * 2 + 1) * grid_w + (mc * 2 + 0)) *
                  static_cast<std::size_t>(hidden);
    const __nv_bfloat16* const s11 =
        src + static_cast<std::size_t>((mr * 2 + 1) * grid_w + (mc * 2 + 1)) *
                  static_cast<std::size_t>(hidden);
    for (int c = static_cast<int>(threadIdx.x); c < hidden; c += 256) {
        dp[c * 4 + 0] = s00[c];
        dp[c * 4 + 1] = s01[c];
        dp[c * 4 + 2] = s10[c];
        dp[c * 4 + 3] = s11[c];
    }
}

}  // namespace

void vit_patchify_bf16(const float* rgb_norm_f32, void* patches_bf16, int grid_h, int grid_w,
                       int patch_size, Stream stream) {
    const int n_patches = grid_h * grid_w;
    if (n_patches <= 0) return;
    SEPPIA_CHECK(rgb_norm_f32 != nullptr && patches_bf16 != nullptr && patch_size > 0,
                 "muse_glimmer::vit_patchify_bf16: invalid args");
    vit_patchify_bf16_kernel<<<static_cast<unsigned>(n_patches), 256, 0,
                               static_cast<cudaStream_t>(stream)>>>(
        rgb_norm_f32, static_cast<__nv_bfloat16*>(patches_bf16), grid_h, grid_w, patch_size);
    CUDA_CHECK(cudaGetLastError());
}

void vit_add_pos_emb_bilinear_bf16(void* x_bf16, const void* pos_table_bf16, int grid_h, int grid_w,
                                   int table_side, int hidden, Stream stream) {
    const int n_patches = grid_h * grid_w;
    if (n_patches <= 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && pos_table_bf16 != nullptr && table_side > 0 && hidden > 0,
                 "muse_glimmer::vit_add_pos_emb_bilinear_bf16: invalid args");
    vit_add_pos_emb_bilinear_bf16_kernel<<<static_cast<unsigned>(n_patches), 256, 0,
                                           static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(pos_table_bf16),
        grid_h, grid_w, table_side, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void vit_rope_2d_axial_bf16(void* q_bf16, void* k_bf16, int grid_h, int grid_w, int heads,
                            int head_dim, float rope_theta, bool interleaved_rope, Stream stream,
                            int qkv_stride) {
    const int n_patches = grid_h * grid_w;
    if (n_patches <= 0) return;
    const int stride = (qkv_stride > 0) ? qkv_stride : (heads * head_dim);
    SEPPIA_CHECK(q_bf16 != nullptr && k_bf16 != nullptr && heads > 0 && head_dim > 0 &&
                     (head_dim % 4) == 0 && head_dim <= 256 && stride >= heads * head_dim &&
                     rope_theta > 0.0f,
                 "muse_glimmer::vit_rope_2d_axial_bf16: invalid args");
    const dim3 grid(static_cast<unsigned>(n_patches), static_cast<unsigned>(heads));
    vit_rope_2d_axial_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(q_bf16), static_cast<__nv_bfloat16*>(k_bf16), grid_h, grid_w,
        heads, head_dim, stride, std::log(rope_theta), interleaved_rope);
    CUDA_CHECK(cudaGetLastError());
}

void vit_attn_bf16_f32accum(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                            void* out_bf16, int grid_h, int grid_w, int heads, int head_dim,
                            int window_patches, Stream stream, int qkv_stride) {
    const int n_patches = grid_h * grid_w;
    if (n_patches <= 0) return;
    const int stride = (qkv_stride > 0) ? qkv_stride : (heads * head_dim);
    SEPPIA_CHECK(q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr &&
                     out_bf16 != nullptr && heads > 0 && head_dim > 0 && head_dim <= 128 &&
                     stride >= heads * head_dim,
                 "muse_glimmer::vit_attn_bf16_f32accum: invalid args");
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(q_bf16) |
                             reinterpret_cast<std::uintptr_t>(k_bf16) |
                             reinterpret_cast<std::uintptr_t>(v_bf16)) &
                            15u) == 0u;
    if (head_dim == 96 && (stride % 8) == 0 && aligned16) {
        const int n_win_r =
            (window_patches > 0) ? ((grid_h + window_patches - 1) / window_patches) : 1;
        const int n_win_c =
            (window_patches > 0) ? ((grid_w + window_patches - 1) / window_patches) : 1;
        const int max_win_len =
            (window_patches > 0) ? (window_patches * window_patches) : n_patches;
        const int max_q_tiles = (max_win_len + 63) / 64;
        const dim3 grid(static_cast<unsigned>(max_q_tiles),
                        static_cast<unsigned>(n_win_r * n_win_c), static_cast<unsigned>(heads));
        constexpr float k_log2e = 1.4426950408889634074f;
        vit_attn_tc_hd96_bf16_f32accum_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const uint16_t*>(q_bf16), static_cast<const uint16_t*>(k_bf16),
            static_cast<const uint16_t*>(v_bf16), static_cast<__nv_bfloat16*>(out_bf16), grid_h,
            grid_w, heads, stride, window_patches, n_win_c, scale * k_log2e);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>((n_patches + 3) / 4), static_cast<unsigned>(heads));
    vit_attn_bf16_f32accum_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16), static_cast<__nv_bfloat16*>(out_bf16), grid_h,
        grid_w, heads, head_dim, stride, window_patches, scale);
    CUDA_CHECK(cudaGetLastError());
}

void vit_pixel_shuffle_2x2_bf16(const void* src_bf16, void* dst_bf16, int grid_h, int grid_w,
                                int hidden, Stream stream) {
    if (grid_h <= 0 || grid_w <= 0) return;
    SEPPIA_CHECK(src_bf16 != nullptr && dst_bf16 != nullptr && (grid_h % 2) == 0 &&
                     (grid_w % 2) == 0 && hidden > 0,
                 "muse_glimmer::vit_pixel_shuffle_2x2_bf16: invalid args");
    const int merged = (grid_h / 2) * (grid_w / 2);
    vit_pixel_shuffle_2x2_bf16_kernel<<<static_cast<unsigned>(merged), 256, 0,
                                        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_bf16), grid_h,
        grid_w, hidden);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::muse_glimmer::kernels
