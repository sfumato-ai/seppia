#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/moe/cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::cache {
namespace {

constexpr int k_fill_threads = 256;
constexpr int k_fill_unroll = 4;
constexpr std::size_t k_chunk_vec = static_cast<std::size_t>(k_fill_threads) * k_fill_unroll;
constexpr int k_fill_blocks_per_sm = 4;
constexpr int k_ctl_words = 4;
constexpr std::size_t k_align_bytes = 256;
constexpr uint64_t k_pinned_key = ~uint64_t{0};

struct AdmitSmem {
    uint64_t key[k_max_experts];
    int32_t slot_of[k_max_experts];
    int32_t victim[k_max_experts];
    uint8_t state[k_max_experts];
    int warp_base[33];
};

__device__ __forceinline__ int block_rank(bool flag, int* warp_base, int& total) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const unsigned ballot = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warp_base[warp] = __popc(ballot);
    __syncthreads();
    if (warp == 0) {
        const int v = lane < warps ? warp_base[lane] : 0;
        int incl = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += u;
        }
        if (lane < warps) warp_base[lane] = incl - v;
        if (lane == 31) warp_base[32] = incl;
    }
    __syncthreads();
    total = warp_base[32];
    const int rank = warp_base[warp] + __popc(ballot & ((1u << lane) - 1u));
    __syncthreads();
    return rank;
}

__global__ void seed_kernel(Table t) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < t.experts) {
        t.expert_slot[tid] = tid < t.slots ? tid : -1;
        t.expert_epoch[tid] = 0;
    }
    if (tid < t.slots) {
        t.slot_expert[tid] = tid;
        t.slot_stamp[tid] = 0;
    }
    if (tid < k_ctl_words) t.ctl[tid] = 0;
    if (tid == 0) *t.stats = Stats{};
}

template <bool kTiles>
__global__ void __launch_bounds__(k_max_experts)
admit_kernel(Table t, const int32_t* __restrict__ idx, int n, const TileDesc* __restrict__ in_tiles,
             const int32_t* __restrict__ in_tiles_n, int pass, int32_t* __restrict__ out_idx,
             TileDesc* __restrict__ out_tiles, int32_t* __restrict__ out_tiles_n) {
    __shared__ AdmitSmem sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const uint32_t clock = t.ctl[0] + 1u;
    const uint32_t epoch = pass == 0 ? t.ctl[1] + 1u : t.ctl[1];
    if (tid < t.experts) sh.state[tid] = 0;
    if (tid < t.slots) {
        sh.key[tid] = (static_cast<uint64_t>(t.slot_stamp[tid]) << 32) | static_cast<uint32_t>(tid);
    }
    __syncthreads();
    int tiles = 0;
    if constexpr (kTiles) {
        tiles = *in_tiles_n;
        for (int i = tid; i < tiles; i += stride) sh.state[in_tiles[i].expert] = 1;
    } else {
        for (int i = tid; i < n; i += stride) sh.state[idx[i]] = 1;
    }
    __syncthreads();

    const int e = tid;
    bool want = false;
    int slot = -1;
    if (e < t.experts) {
        slot = t.expert_slot[e];
        want = sh.state[e] != 0 && (pass == 0 || t.expert_epoch[e] != epoch);
        sh.slot_of[e] = slot;
    }
    const bool hit = want && slot >= 0;
    const bool miss = want && slot < 0;
    if (hit) {
        sh.key[slot] = k_pinned_key;
        t.slot_stamp[slot] = clock;
    }
    int hits = 0;
    (void)block_rank(hit, sh.warp_base, hits);
    int misses = 0;
    const int rank = block_rank(miss, sh.warp_base, misses);
    const int accepted = min(misses, t.slots - hits);
    if (accepted > 0 && tid < t.slots && sh.key[tid] != k_pinned_key) {
        const uint64_t k = sh.key[tid];
        int r = 0;
        for (int j = 0; j < t.slots; ++j) r += sh.key[j] < k ? 1 : 0;
        if (r < accepted) sh.victim[r] = tid;
    }
    __syncthreads();

    const bool take = miss && rank < accepted;
    const int victim = take ? sh.victim[rank] : -1;
    if (take) {
        const int old = t.slot_expert[victim];
        if (old >= 0) {
            t.expert_slot[old] = -1;
            sh.slot_of[old] = -1;
        }
    }
    __syncthreads();
    if (take) {
        t.expert_slot[e] = victim;
        t.slot_expert[victim] = e;
        t.slot_stamp[victim] = clock;
        t.job_slot[rank] = victim;
        t.job_expert[rank] = e;
        sh.slot_of[e] = victim;
    }
    const bool handled = hit || take;
    if (e < t.experts) {
        sh.state[e] = handled ? 2 : 0;
        if (handled) t.expert_epoch[e] = epoch;
    }
    __syncthreads();

    if constexpr (kTiles) {
        int base = 0;
        for (int i0 = 0; i0 < tiles; i0 += stride) {
            const int i = i0 + tid;
            TileDesc td{};
            bool keep = false;
            if (i < tiles) {
                td = in_tiles[i];
                keep = sh.state[td.expert] == 2;
            }
            int count = 0;
            const int pos = block_rank(keep, sh.warp_base, count);
            if (keep) {
                td.expert = sh.slot_of[td.expert];
                out_tiles[base + pos] = td;
            }
            base += count;
        }
        if (tid == 0) *out_tiles_n = base;
    } else {
        for (int i = tid; i < n; i += stride) out_idx[i] = sh.slot_of[idx[i]];
    }
    if (tid == 0) {
        t.ctl[0] = clock;
        t.ctl[1] = epoch;
        t.ctl[2] = static_cast<uint32_t>(accepted);
        t.stats->hits += static_cast<unsigned long long>(hits);
        t.stats->misses += static_cast<unsigned long long>(accepted);
    }
}

__global__ void __launch_bounds__(k_fill_threads) fill_kernel(Table t) {
    const std::size_t jobs = t.ctl[2];
    if (jobs == 0) return;
    const std::size_t tid = threadIdx.x;
    for (int p = 0; p < t.plane_count; ++p) {
        const Plane pl = t.planes[p];
        if ((pl.stride_bytes & 15u) == 0) {
            const std::size_t vec = pl.stride_bytes >> 4;
            const std::size_t chunks = (vec + k_chunk_vec - 1) / k_chunk_vec;
            const std::size_t items = chunks * jobs;
            for (std::size_t it = blockIdx.x; it < items; it += gridDim.x) {
                const std::size_t job = it / chunks;
                const std::size_t v0 = (it - job * chunks) * k_chunk_vec + tid;
                const auto* src = reinterpret_cast<const uint4*>(
                    pl.src + static_cast<std::size_t>(t.job_expert[job]) * pl.stride_bytes);
                auto* dst = reinterpret_cast<uint4*>(
                    pl.dst + static_cast<std::size_t>(t.job_slot[job]) * pl.stride_bytes);
                uint4 r[k_fill_unroll];
#pragma unroll
                for (int u = 0; u < k_fill_unroll; ++u) {
                    const std::size_t v = v0 + static_cast<std::size_t>(u) * k_fill_threads;
                    if (v < vec) r[u] = __ldcs(src + v);
                }
#pragma unroll
                for (int u = 0; u < k_fill_unroll; ++u) {
                    const std::size_t v = v0 + static_cast<std::size_t>(u) * k_fill_threads;
                    if (v < vec) dst[v] = r[u];
                }
            }
        } else {
            for (std::size_t job = blockIdx.x; job < jobs; job += gridDim.x) {
                const std::byte* src =
                    pl.src + static_cast<std::size_t>(t.job_expert[job]) * pl.stride_bytes;
                std::byte* dst = pl.dst + static_cast<std::size_t>(t.job_slot[job]) * pl.stride_bytes;
                for (std::size_t b = tid; b < pl.stride_bytes; b += k_fill_threads) dst[b] = src[b];
            }
        }
    }
}

unsigned block_threads(const Table& t) {
    return static_cast<unsigned>(math::align_up(t.experts, 32));
}

void validate(const Table& t) {
    SEPPIA_CHECK(t.experts > 0 && t.experts <= k_max_experts, "moe::cache: experts out of range");
    SEPPIA_CHECK(t.slots > 0 && t.slots <= t.experts, "moe::cache: slots out of range");
    SEPPIA_CHECK(t.expert_slot != nullptr && t.ctl != nullptr && t.stats != nullptr,
                 "moe::cache: unbound table");
    SEPPIA_CHECK(t.plane_count >= 0 && t.plane_count <= k_max_planes,
                 "moe::cache: plane count out of range");
}

}  // namespace

std::size_t bytes(int experts, int slots) noexcept {
    const auto e = static_cast<std::size_t>(experts);
    const auto s = static_cast<std::size_t>(slots);
    return math::align_up(e * sizeof(int32_t), k_align_bytes) * 2 +
           math::align_up(s * sizeof(int32_t), k_align_bytes) * 4 +
           math::align_up(k_ctl_words * sizeof(uint32_t), k_align_bytes) +
           math::align_up(sizeof(Stats), k_align_bytes);
}

Table bind(void* base, int experts, int slots) {
    SEPPIA_CHECK(base != nullptr, "moe::cache::bind: null base");
    auto* p = static_cast<std::byte*>(base);
    std::size_t off = 0;
    auto take = [&](std::size_t n_bytes) -> void* {
        void* q = p + off;
        off += math::align_up(n_bytes, k_align_bytes);
        return q;
    };
    const auto e = static_cast<std::size_t>(experts);
    const auto s = static_cast<std::size_t>(slots);
    Table t{};
    t.expert_slot = static_cast<int32_t*>(take(e * sizeof(int32_t)));
    t.expert_epoch = static_cast<uint32_t*>(take(e * sizeof(uint32_t)));
    t.slot_expert = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.slot_stamp = static_cast<uint32_t*>(take(s * sizeof(uint32_t)));
    t.job_slot = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.job_expert = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.ctl = static_cast<uint32_t*>(take(k_ctl_words * sizeof(uint32_t)));
    t.stats = static_cast<Stats*>(take(sizeof(Stats)));
    t.experts = experts;
    t.slots = slots;
    return t;
}

void seed(const Table& t, Stream stream) {
    validate(t);
    seed_kernel<<<1, block_threads(t), 0, stream>>>(t);
    CUDA_CHECK(cudaGetLastError());
    for (int p = 0; p < t.plane_count; ++p) {
        const Plane& pl = t.planes[static_cast<std::size_t>(p)];
        SEPPIA_CHECK(pl.src != nullptr && pl.dst != nullptr && pl.stride_bytes > 0,
                     "moe::cache::seed: invalid plane");
        SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(pl.src) & 15u) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(pl.dst) & 15u) == 0,
                     "moe::cache::seed: plane must be 16-byte aligned");
        CUDA_CHECK(cudaMemcpyAsync(pl.dst, pl.src,
                                   static_cast<std::size_t>(t.slots) * pl.stride_bytes,
                                   cudaMemcpyDefault, stream));
    }
}

void remap(const Table& t, const int32_t* idx, int n, int32_t* out, Stream stream) {
    SEPPIA_CHECK(idx != nullptr && out != nullptr && n > 0, "moe::cache::remap: invalid input");
    SEPPIA_CHECK(n <= t.slots || t.slots == t.experts,
                 "moe::cache::remap: active set may exceed slot pool");
    admit_kernel<false><<<1, block_threads(t), 0, stream>>>(t, idx, n, nullptr, nullptr, 0, out,
                                                            nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void admit(const Table& t, const RouteWork& work, int pass, TileDesc* tiles, int32_t* tiles_n,
           Stream stream) {
    SEPPIA_CHECK(work.tiles != nullptr && work.tiles_n != nullptr && tiles != nullptr &&
                     tiles_n != nullptr && pass >= 0,
                 "moe::cache::admit: invalid input");
    admit_kernel<true><<<1, block_threads(t), 0, stream>>>(t, nullptr, 0, work.tiles, work.tiles_n,
                                                           pass, nullptr, tiles, tiles_n);
    CUDA_CHECK(cudaGetLastError());
}

void fill(const Table& t, int sms, Stream stream) {
    const unsigned grid = static_cast<unsigned>((sms > 0 ? sms : 1) * k_fill_blocks_per_sm);
    fill_kernel<<<grid, k_fill_threads, 0, stream>>>(t);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe::cache
