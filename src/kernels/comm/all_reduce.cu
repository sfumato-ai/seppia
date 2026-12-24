#include "kernels/comm/all_reduce.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::comm {
namespace {

constexpr int k_threads = 256;
// occupancy: every cta must be co-resident on every rank; a cta spins only after pushing all of
// its words, and the peer cta with the same index pushes the words it waits for.
constexpr int k_max_blocks = 64;
constexpr unsigned k_tag_bit = 0x8000u;
constexpr unsigned k_timeout_poll_mask = 1023u;

__device__ __forceinline__ uint2 ld_volatile(const uint2* p) {
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_volatile(uint2* p, uint2 v) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y)
                 : "memory");
}

__device__ __forceinline__ std::uint64_t global_ns() {
    std::uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ unsigned bf16_bits(const __nv_bfloat16* in, std::int64_t i) {
    return __bfloat16_as_ushort(in[i]);
}

__device__ __forceinline__ uint2 pack_word(const __nv_bfloat16* in, std::int64_t w,
                                           std::int64_t elems, unsigned tag) {
    unsigned v[k_vals_per_word] = {0u, 0u, 0u};
    const std::int64_t base = w * k_vals_per_word;
#pragma unroll
    for (int e = 0; e < k_vals_per_word; ++e) {
        if (base + e < elems) v[e] = bf16_bits(in, base + e);
    }
    return make_uint2(v[0] | (v[1] << 16), v[2] | (tag << 16));
}

// layout: f32 wire word = {fp32 bits, 32-bit tag}; the tag never equals the cleared value 0.
__device__ __forceinline__ unsigned f32_tag(unsigned seq) { return seq | 0x80000000u; }

__device__ __forceinline__ void accumulate(float (&acc)[k_vals_per_word], uint2 w) {
    acc[0] += __uint_as_float(w.x << 16);
    acc[1] += __uint_as_float(w.x & 0xFFFF0000u);
    acc[2] += __uint_as_float(w.y << 16);
}

template <bool F32Wire>
__device__ __forceinline__ bool tag_matches(uint2 w, unsigned tag) {
    if constexpr (F32Wire) {
        return w.y == tag;
    } else {
        return (w.y >> 16) == tag;
    }
}

template <bool F32Wire>
__device__ uint2 wait_word(const uint2* p, unsigned tag, std::uint64_t timeout_ns) {
    uint2 w = ld_volatile(p);
    if (tag_matches<F32Wire>(w, tag)) return w;
    const std::uint64_t t0 = global_ns();
    for (unsigned spin = 1;; ++spin) {
        w = ld_volatile(p);
        if (tag_matches<F32Wire>(w, tag)) return w;
        if ((spin & k_timeout_poll_mask) == 0 && global_ns() - t0 > timeout_ns) __trap();
    }
}

__device__ __forceinline__ void finish_collective(const RankView& v) {
    __syncthreads();
    if (threadIdx.x != 0) return;
    __threadfence();
    if (atomicAdd(v.arrive, 1u) == gridDim.x - 1) {
        atomicExch(v.arrive, 0u);
        __threadfence();
        atomicAdd(v.seq, 1u);
    }
}

__global__ void __launch_bounds__(k_threads)
all_reduce_kernel(RankView v, const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out_bf16,
                  float* __restrict__ out_f32, std::int64_t elems) {
    const unsigned seq = *static_cast<volatile const unsigned*>(v.seq);
    const unsigned tag = (seq & (k_tag_bit - 1u)) | k_tag_bit;
    const std::int64_t words = (elems + k_vals_per_word - 1) / k_vals_per_word;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t slot_base =
        static_cast<std::int64_t>(seq % k_slots) * v.ranks * v.slot_words;
    const std::int64_t send_base = slot_base + static_cast<std::int64_t>(v.rank) * v.slot_words;

    for (std::int64_t w = first; w < words; w += stride) {
        const uint2 word = pack_word(in, w, elems, tag);
#pragma unroll
        for (int p = 0; p < k_max_ranks; ++p) {
            if (p < v.ranks && p != v.rank) st_volatile(v.peer_recv[p] + send_base + w, word);
        }
    }
    for (std::int64_t w = first; w < words; w += stride) {
        float acc[k_vals_per_word] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int q = 0; q < k_max_ranks; ++q) {
            if (q >= v.ranks) break;
            if (q == v.rank) {
                accumulate(acc, pack_word(in, w, elems, tag));
                continue;
            }
            uint2* src = v.recv + slot_base + static_cast<std::int64_t>(q) * v.slot_words + w;
            accumulate(acc, wait_word<false>(src, tag, v.timeout_ns));
            st_volatile(src, make_uint2(0u, 0u));
        }
        const std::int64_t base = w * k_vals_per_word;
#pragma unroll
        for (int e = 0; e < k_vals_per_word; ++e) {
            if (base + e >= elems) break;
            if (out_f32) out_f32[base + e] = acc[e];
            if (out_bf16) out_bf16[base + e] = __float2bfloat16_rn(acc[e]);
        }
    }
    finish_collective(v);
}

__global__ void __launch_bounds__(k_threads)
all_reduce_f32_kernel(RankView v, const float* __restrict__ in, __nv_bfloat16* __restrict__ out_bf16,
                      float* __restrict__ out_f32, std::int64_t elems) {
    const unsigned seq = *static_cast<volatile const unsigned*>(v.seq);
    const unsigned tag = f32_tag(seq);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t slot_base =
        static_cast<std::int64_t>(seq % k_slots) * v.ranks * v.slot_words;
    const std::int64_t send_base = slot_base + static_cast<std::int64_t>(v.rank) * v.slot_words;

    for (std::int64_t i = first; i < elems; i += stride) {
        const uint2 word = make_uint2(__float_as_uint(in[i]), tag);
#pragma unroll
        for (int p = 0; p < k_max_ranks; ++p) {
            if (p < v.ranks && p != v.rank) st_volatile(v.peer_recv[p] + send_base + i, word);
        }
    }
    for (std::int64_t i = first; i < elems; i += stride) {
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < k_max_ranks; ++q) {
            if (q >= v.ranks) break;
            if (q == v.rank) {
                acc += in[i];
                continue;
            }
            uint2* src = v.recv + slot_base + static_cast<std::int64_t>(q) * v.slot_words + i;
            acc += __uint_as_float(wait_word<true>(src, tag, v.timeout_ns).x);
            st_volatile(src, make_uint2(0u, 0u));
        }
        if (out_f32) out_f32[i] = acc;
        if (out_bf16) out_bf16[i] = __float2bfloat16_rn(acc);
    }
    finish_collective(v);
}

void validate(const RankView& v, const AllReduceArgs& a) {
    SEPPIA_CHECK(v.ranks >= 1 && v.ranks <= k_max_ranks && v.rank >= 0 && v.rank < v.ranks,
                 "comm::all_reduce: invalid rank/ranks");
    SEPPIA_CHECK(v.recv != nullptr && v.seq != nullptr && v.arrive != nullptr && v.slot_words > 0,
                 "comm::all_reduce: view is not bound to a peer group");
    for (int p = 0; p < v.ranks; ++p) {
        SEPPIA_CHECK(v.peer_recv[p] != nullptr, "comm::all_reduce: missing peer receive buffer");
    }
    SEPPIA_CHECK((a.in_bf16 != nullptr) != (a.in_f32 != nullptr),
                 "comm::all_reduce: exactly one of in_bf16/in_f32 must be set");
    SEPPIA_CHECK(a.out_bf16 != nullptr || a.out_f32 != nullptr,
                 "comm::all_reduce: no output buffer");
    SEPPIA_CHECK(a.elems >= 0, "comm::all_reduce: negative elems");
}

void launch_chunks(const RankView& v, const AllReduceArgs& a, cudaStream_t stream) {
    const bool f32_wire = a.in_f32 != nullptr;
    const std::int64_t cap = max_elems_per_collective(v, f32_wire);
    for (std::int64_t off = 0; off < a.elems; off += cap) {
        const std::int64_t n = std::min(cap, a.elems - off);
        const std::int64_t words = f32_wire ? n : words_for(n);
        const std::int64_t blocks = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(math::ceil_div(static_cast<std::size_t>(words),
                                                     static_cast<std::size_t>(k_threads))),
            1, k_max_blocks);
        __nv_bfloat16* out_bf16 = a.out_bf16 ? a.out_bf16 + off : nullptr;
        float* out_f32 = a.out_f32 ? a.out_f32 + off : nullptr;
        if (f32_wire) {
            all_reduce_f32_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(
                v, a.in_f32 + off, out_bf16, out_f32, n);
        } else {
            all_reduce_kernel<<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(
                v, a.in_bf16 + off, out_bf16, out_f32, n);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

std::int64_t max_elems_per_collective(const RankView& view, bool f32_in) noexcept {
    return f32_in ? view.slot_words : view.slot_words * k_vals_per_word;
}

void all_reduce(const RankView& view, const AllReduceArgs& args, cudaStream_t stream) {
    validate(view, args);
    if (args.elems == 0) return;
    launch_chunks(view, args, stream);
}

}  // namespace seppia::kernels::comm
