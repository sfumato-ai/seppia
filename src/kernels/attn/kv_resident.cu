#include "kernels/attn/kv_resident.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/pdl.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

inline constexpr int k_resolve_threads = 1024;
inline constexpr int k_copy_block = 256;
inline constexpr int k_invalidate_block = 256;
inline constexpr int k_plan_threads = 256;
inline constexpr int k_plan_bitset_words = k_kv_resident_plan_max_pages / 32;
inline constexpr int k_default_copy_ctas = 128;

__device__ __forceinline__ uint4 load_uva_u4_cs(const uint4* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ uint4 load_uva_u4_cv(const uint4* ptr) {
    return __ldcv(ptr);
}

__device__ __forceinline__ uint32_t load_uva_u32_cs(const uint32_t* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ uint32_t load_uva_u32_cv(const uint32_t* ptr) {
    return __ldcv(ptr);
}

__device__ __forceinline__ uint8_t load_uva_u8_cv(const uint8_t* ptr) {
    return __ldcv(ptr);
}

template <bool UseCv, int Block>
__device__ __forceinline__ void copy_plane_bytes(uint8_t* __restrict__ dst_base,
                                                 const uint8_t* __restrict__ src_base,
                                                 std::size_t copy_bytes, int tid) {
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(src_base) | reinterpret_cast<std::uintptr_t>(dst_base);
    if ((align_mask & std::uintptr_t{15}) == 0u) {
        const std::size_t n_vec = copy_bytes >> 4;
        const auto* const src_v = reinterpret_cast<const uint4*>(src_base);
        auto* const dst_v = reinterpret_cast<uint4*>(dst_base);
        for (std::size_t i = static_cast<std::size_t>(tid); i < n_vec;
             i += static_cast<std::size_t>(Block)) {
            const uint4 val = UseCv ? load_uva_u4_cv(src_v + i) : load_uva_u4_cs(src_v + i);
            __stcs(dst_v + i, val);
        }
        const std::size_t tail_off = n_vec << 4;
        for (std::size_t off = tail_off + static_cast<std::size_t>(tid); off < copy_bytes;
             off += static_cast<std::size_t>(Block)) {
            dst_base[off] = UseCv ? load_uva_u8_cv(src_base + off) : src_base[off];
        }
        return;
    }
    if ((align_mask & std::uintptr_t{3}) == 0u) {
        const std::size_t n_words = copy_bytes >> 2;
        const auto* const src_w = reinterpret_cast<const uint32_t*>(src_base);
        auto* const dst_w = reinterpret_cast<uint32_t*>(dst_base);
        for (std::size_t i = static_cast<std::size_t>(tid); i < n_words;
             i += static_cast<std::size_t>(Block)) {
            const uint32_t val = UseCv ? load_uva_u32_cv(src_w + i) : load_uva_u32_cs(src_w + i);
            __stcs(dst_w + i, val);
        }
        const std::size_t tail_off = n_words << 2;
        for (std::size_t off = tail_off + static_cast<std::size_t>(tid); off < copy_bytes;
             off += static_cast<std::size_t>(Block)) {
            dst_base[off] = UseCv ? load_uva_u8_cv(src_base + off) : src_base[off];
        }
        return;
    }
    for (std::size_t off = static_cast<std::size_t>(tid); off < copy_bytes;
         off += static_cast<std::size_t>(Block)) {
        dst_base[off] = UseCv ? load_uva_u8_cv(src_base + off) : src_base[off];
    }
}

__global__ void __launch_bounds__(k_resolve_threads, 1)
kv_resident_resolve_kernel(KvResidentResolve args, int blocks_per_page, uint32_t zero_opaque) {
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_miss_count;
    __shared__ uint32_t s_hand_base;
    __shared__ uint32_t s_clock_cursor;
    __shared__ uint32_t s_warp_hits[k_resolve_threads >> 5];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);

    KvResidentMap map = args.map;
    const int resident_pages = map.resident_pages;
    const int reserved_max_pages = map.reserved_max_pages;
    const int max_misses = map.max_misses;

    if (tid == 0) {
        const uint32_t next_ep = map.step_epoch[0] + 1u;
        s_epoch = next_ep;
        map.miss_count[0] = 0u;
        map.overflow_flag[0] = 0u;
        s_clock_cursor = 0u;
    }
    __syncthreads();

    if (s_epoch == 0u) {
        for (int i = tid; i < resident_pages; i += k_resolve_threads) {
            map.slot_pin_epoch[i] = 0u;
        }
        __syncthreads();
        if (tid == 0) {
            s_epoch = 1u;
            map.step_epoch[0] = 1u;
        }
        __syncthreads();
    } else if (tid == 0) {
        map.step_epoch[0] = s_epoch;
    }

    const uint32_t cur_epoch = s_epoch;
    uint32_t local_hits = 0u;

    auto probe_hpid = [&](int32_t hpid) {
        if (hpid < 0 || hpid >= reserved_max_pages) return;
        const int32_t cur = __ldcg(&map.page_table[hpid]);
        if (cur == k_kv_resident_pending) return;
        if (cur >= 0) {
            if (__ldcg(&map.slot_pin_epoch[cur]) == cur_epoch) return;
            atomicOr(&map.used_bits[cur >> 5], 1u << (cur & 31));
            if (atomicExch(&map.slot_pin_epoch[cur], cur_epoch) != cur_epoch) {
                ++local_hits;
            }
            return;
        }
        const int32_t prev =
            atomicCAS(&map.page_table[hpid], k_kv_resident_absent, k_kv_resident_pending);
        if (prev >= 0) {
            atomicOr(&map.used_bits[prev >> 5], 1u << (prev & 31));
            if (atomicExch(&map.slot_pin_epoch[prev], cur_epoch) != cur_epoch) {
                ++local_hits;
            }
        } else if (prev == k_kv_resident_absent) {
            const uint32_t idx = atomicAdd(map.miss_count, 1u);
            if (idx < static_cast<uint32_t>(max_misses)) {
                map.miss_hpids[idx] = hpid;
            } else {
                atomicExch(&map.page_table[hpid], k_kv_resident_absent);
                atomicExch(map.overflow_flag, 1u);
            }
        }
    };

    const int page_tokens = args.page_tokens;
    const int compress_ratio = args.sparse_block_tokens;
    const int max_pages_per_slot = args.max_pages_per_slot;

    for (int b = 0; b < args.bucket_slots; ++b) {
        const SlotInput s = args.slots_dev[b];
        if (s.slot_id < 0) continue;
        const int pos0 = s.seq_tokens;
        const int slot_m = 1 + s.draft_tokens;
        const int max_ctx_len = pos0 + slot_m;
        if (max_ctx_len <= 0) continue;

        const int32_t* const bt =
            args.block_tables + static_cast<int64_t>(s.slot_id) * max_pages_per_slot;
        const int min_ctx_len = pos0 + 1;
        const int min_pool_blocks = (args.read_only_verify ? pos0 : min_ctx_len) / compress_ratio;
        const bool is_sparse =
            (args.selected_blocks != nullptr && args.top_blocks > 0 &&
             min_pool_blocks > args.top_blocks);

        if (!is_sparse) {
            const int n_pages =
                min(max_pages_per_slot, (max_ctx_len + page_tokens - 1) / page_tokens);
            for (int lp = tid; lp < n_pages; lp += k_resolve_threads) {
                probe_hpid(bt[lp]);
            }
        } else {
            const int total_sel = slot_m * args.top_blocks;
            const int32_t* const sel_base =
                args.selected_blocks + static_cast<int64_t>(s.offset_rows) * args.top_blocks;
            for (int i = tid; i < total_sel; i += k_resolve_threads) {
                const int32_t blk = sel_base[i];
                if (blk >= 0) {
                    const int lp = blk / blocks_per_page;
                    if (lp < max_pages_per_slot) probe_hpid(bt[lp]);
                }
            }
            const int min_tail_start = min_pool_blocks * compress_ratio;
            const int tail_tok_lo = min(min_tail_start, pos0);
            const int lp_lo = max(0, tail_tok_lo / page_tokens);
            const int lp_hi = min(max_pages_per_slot - 1, (max_ctx_len - 1) / page_tokens);
            for (int lp = lp_lo + tid; lp <= lp_hi; lp += k_resolve_threads) {
                probe_hpid(bt[lp]);
            }
        }
    }

    if (map.hit_count != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_hits += __shfl_xor_sync(0xFFFFFFFFu, local_hits, off);
        }
        if (lane == 0) s_warp_hits[warp] = local_hits;
    }

    __syncthreads();

    if (tid == 0) {
        if (map.hit_count != nullptr) {
            uint64_t cta_hits = 0u;
#pragma unroll
            for (int w = 0; w < (k_resolve_threads >> 5); ++w) {
                cta_hits += s_warp_hits[w];
            }
            map.hit_count[0] += cta_hits;
        }
        const uint32_t raw_miss = map.miss_count[0];
        const uint32_t clamped =
            raw_miss < static_cast<uint32_t>(max_misses) ? raw_miss
                                                         : static_cast<uint32_t>(max_misses);
        map.miss_count[0] = clamped;
        s_miss_count = clamped;
        if (clamped > 0u) {
            s_hand_base = map.clock_hand[0];
            if (map.miss_total != nullptr) {
                map.miss_total[0] += clamped;
            }
        }
    }
    __syncthreads();

    const uint32_t n_misses = s_miss_count;
    if (n_misses == 0u) {
        pdl_launch_dependents();
        return;
    }

    const int max_probes = 2 * resident_pages;
    for (uint32_t m_idx = static_cast<uint32_t>(tid); m_idx < n_misses;
         m_idx += static_cast<uint32_t>(k_resolve_threads)) {
        const int32_t new_hpid = map.miss_hpids[m_idx];
        bool claimed = false;
        for (int probe = 0; probe < max_probes; ++probe) {
            const uint32_t step = atomicAdd(&s_clock_cursor, 1u);
            const int32_t vslot =
                static_cast<int32_t>((s_hand_base + step) % static_cast<uint32_t>(resident_pages));
            const uint32_t ep = atomicOr(&map.slot_pin_epoch[vslot], 0u);
            if (ep == cur_epoch) continue;

            const uint32_t bit = 1u << (vslot & 31);
            const uint32_t old_bits = atomicAnd(&map.used_bits[vslot >> 5], ~bit);
            if ((old_bits & bit) != 0u) continue;

            if (atomicCAS(&map.slot_pin_epoch[vslot], ep, cur_epoch) == ep) {
                const int32_t old_hpid = map.slot_to_hpid[vslot];
                if (old_hpid >= 0 && old_hpid < reserved_max_pages) {
                    atomicExch(&map.page_table[old_hpid], k_kv_resident_absent);
                }
                map.slot_to_hpid[vslot] = new_hpid;
                atomicExch(&map.page_table[new_hpid], vslot);
                map.miss_vslots[m_idx] = vslot;
                claimed = true;
                break;
            }
        }
        if (!claimed) {
            atomicExch(&map.page_table[new_hpid], k_kv_resident_absent);
            map.miss_vslots[m_idx] = k_kv_resident_absent;
            atomicExch(map.overflow_flag, 1u);
        }
    }

    __syncthreads();

    for (uint32_t m_idx = static_cast<uint32_t>(tid); m_idx < n_misses;
         m_idx += static_cast<uint32_t>(k_resolve_threads)) {
        const int32_t vslot = map.miss_vslots[m_idx];
        if (vslot >= 0) {
            atomicOr(&map.used_bits[vslot >> 5], 1u << (vslot & 31));
        }
    }

    __syncthreads();
    // Global fence ensures evicted/installed page_table updates are visible before copy/decode CTAs.
    __threadfence();

    if (tid == 0) {
        map.clock_hand[0] = (s_hand_base + s_clock_cursor) % static_cast<uint32_t>(resident_pages);
        if (map.overflow_total != nullptr && map.overflow_flag[0] != 0u) {
            map.overflow_total[0] += 1u;
        }
    }
    pdl_launch_dependents();
}

template <int NRuns, int Block>
__global__ void __launch_bounds__(Block, 2)
kv_resident_copy_kernel(const uint32_t* __restrict__ miss_count,
                        const int32_t* __restrict__ miss_hpids,
                        const int32_t* __restrict__ miss_vslots,
                        const uint64_t* __restrict__ d_chunks, int slab_pages,
                        FlatRuns<NRuns> runs, uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);

    const uint32_t n_misses = pdl_load_gpu_relaxed_u32(miss_count);
    if (blockIdx.x >= n_misses) {
        pdl_launch_dependents();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    for (uint32_t m = blockIdx.x; m < n_misses; m += gridDim.x) {
        const int32_t hpid = pdl_load_gpu_relaxed_i32(miss_hpids + m);
        const int32_t vslot = pdl_load_gpu_relaxed_i32(miss_vslots + m);
        if (hpid < 0 || vslot < 0) continue;

        const int slab_idx = hpid / slab_pages;
        const int page_in_slab = hpid - slab_idx * slab_pages;
        const auto* const slab_base = reinterpret_cast<const uint8_t*>(d_chunks[slab_idx]);
        if (slab_base == nullptr) continue;

#pragma unroll
        for (int r = 0; r < NRuns; ++r) {
            const KvResidentRun& run = runs.run[r];
            if (run.copy_bytes == 0 || run.vram_base == nullptr) continue;
            const uint8_t* const src =
                slab_base + run.host_slab_offset_bytes +
                static_cast<std::size_t>(page_in_slab) * run.host_page_stride_bytes;
            auto* const dst =
                static_cast<uint8_t*>(run.vram_base) +
                static_cast<std::size_t>(vslot) * run.vram_page_stride_bytes;
            copy_plane_bytes<true, Block>(dst, src, run.copy_bytes, tid);
        }
    }
    pdl_launch_dependents();
}

template <int NRuns, int Block>
__global__ void __launch_bounds__(Block, 4)
kv_resident_stage_prefill_kernel(const int32_t* __restrict__ hpids, int num_pages,
                                 const int32_t* __restrict__ res_table, int reserved_max_pages,
                                 const uint64_t* __restrict__ d_chunks, int slab_pages,
                                 FlatStageRuns<NRuns> runs, uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    for (int p = static_cast<int>(blockIdx.x); p < num_pages; p += static_cast<int>(gridDim.x)) {
        const int32_t hpid = hpids[p];
        if (hpid < 0 || hpid >= reserved_max_pages) continue;

        int32_t vslot = k_kv_resident_absent;
        if (res_table != nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            vslot = pdl_load_gpu_relaxed_i32(res_table + hpid);
#else
            asm("ld.global.s32 %0, [%1];" : "=r"(vslot) : "l"(res_table + hpid));
#endif
        }
        if (vslot >= 0) {
#pragma unroll
            for (int r = 0; r < NRuns; ++r) {
                const KvResidentStageRun& run = runs.run[r];
                if (run.copy_bytes == 0 || run.vram_base == nullptr || run.stage_base == nullptr) {
                    continue;
                }
                const auto* const src =
                    static_cast<const uint8_t*>(run.vram_base) +
                    static_cast<std::size_t>(vslot) * run.vram_page_stride_bytes;
                auto* const dst =
                    static_cast<uint8_t*>(run.stage_base) +
                    static_cast<std::size_t>(p) * run.stage_page_stride_bytes;
                copy_plane_bytes<false, Block>(dst, src, run.copy_bytes, tid);
            }
        } else {
            const int slab_idx = hpid / slab_pages;
            const int page_in_slab = hpid - slab_idx * slab_pages;
            const auto* const slab_base = reinterpret_cast<const uint8_t*>(d_chunks[slab_idx]);
            if (slab_base == nullptr) continue;
#pragma unroll
            for (int r = 0; r < NRuns; ++r) {
                const KvResidentStageRun& run = runs.run[r];
                if (run.copy_bytes == 0 || run.stage_base == nullptr) continue;
                const uint8_t* const src =
                    slab_base + run.host_slab_offset_bytes +
                    static_cast<std::size_t>(page_in_slab) * run.host_page_stride_bytes;
                auto* const dst =
                    static_cast<uint8_t*>(run.stage_base) +
                    static_cast<std::size_t>(p) * run.stage_page_stride_bytes;
                copy_plane_bytes<true, Block>(dst, src, run.copy_bytes, tid);
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_invalidate_block, 4)
kv_resident_invalidate_kernel(KvResidentMap map, const int32_t* __restrict__ hpids, int count,
                              uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);

    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        const int32_t hpid = hpids[i];
        if (hpid >= 0 && hpid < map.reserved_max_pages) {
            const int32_t vslot = atomicExch(&map.page_table[hpid], k_kv_resident_absent);
            if (vslot >= 0 && vslot < map.resident_pages) {
                atomicCAS(&map.slot_to_hpid[vslot], hpid, k_kv_resident_absent);
                atomicAnd(&map.used_bits[vslot >> 5], ~(1u << (vslot & 31)));
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_plan_threads, 1)
kv_resident_plan_prefill_spans_kernel(KvResidentPlanSpans args, int blocks_per_page, int words,
                                      uint32_t zero_opaque) {
    __shared__ uint32_t s_seen[k_plan_bitset_words];
    __shared__ uint32_t s_trial[k_plan_bitset_words];
    __shared__ uint32_t s_warp_counts[k_plan_threads >> 5];
    __shared__ int s_span_start;
    __shared__ int s_span_pages;
    __shared__ int s_row;
    __shared__ int s_group;
    __shared__ int s_num_spans;
    __shared__ int s_action;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);

    for (int w = tid; w < words; w += k_plan_threads) {
        s_seen[w] = 0u;
        s_trial[w] = 0u;
    }
    const int base_align = args.row_align > 0 ? args.row_align : 1;
    if (tid == 0) {
        s_span_start = 0;
        s_span_pages = 0;
        s_row = 0;
        s_group = base_align;
        s_num_spans = 0;
        s_action = 0;
    }
    __syncthreads();

    const int num_rows = args.num_rows;
    const int top_blocks = args.top_blocks;
    const int domain_pages = args.domain_pages;
    const int max_span_pages = args.max_span_pages;
    const int max_out_spans = args.max_out_spans;

    while (true) {
        const int cur_row = s_row;
        if (cur_row >= num_rows) break;
        const int cur_group = s_group;
        const int cur_end = min(num_rows, cur_row + cur_group);
        const int step_rows = cur_end - cur_row;

        uint32_t local_new = 0u;
        auto mark_lp = [&](int lp) {
            if (lp < 0 || lp >= domain_pages) return;
            const int w = lp >> 5;
            const uint32_t bit = 1u << (lp & 31);
            if ((s_seen[w] & bit) != 0u) return;
            const uint32_t prev = atomicOr(&s_trial[w], bit);
            if ((prev & bit) == 0u) ++local_new;
        };

        const int total_sel = step_rows * top_blocks;
        const int32_t* const sel_base =
            args.selected_blocks + static_cast<int64_t>(cur_row) * top_blocks;
        for (int i = tid; i < total_sel; i += k_plan_threads) {
            const int32_t blk = sel_base[i];
            if (blk >= 0) mark_lp(blk / blocks_per_page);
        }

        const int group_pos0 = args.pos0 + cur_row;
        const int min_pool_blocks = (group_pos0 + 1) / args.sparse_block_tokens;
        const int tail_tok_lo = min(min_pool_blocks * args.sparse_block_tokens, group_pos0);
        const int lp_lo = max(0, tail_tok_lo / args.page_tokens);
        const int lp_hi = min(domain_pages - 1, (args.pos0 + cur_end - 1) / args.page_tokens);
        for (int lp = lp_lo + tid; lp <= lp_hi; lp += k_plan_threads) {
            mark_lp(lp);
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_new += __shfl_xor_sync(0xFFFFFFFFu, local_new, off);
        }
        if (lane == 0) s_warp_counts[warp] = local_new;
        __syncthreads();

        if (tid == 0) {
            int trial_new = 0;
#pragma unroll
            for (int w = 0; w < (k_plan_threads >> 5); ++w) {
                trial_new += static_cast<int>(s_warp_counts[w]);
            }
            if (s_span_pages + trial_new <= max_span_pages) {
                s_span_pages += trial_new;
                s_row = cur_end;
                s_action = 0;
            } else if (cur_row > s_span_start) {
                if (s_num_spans < max_out_spans) {
                    args.out_span_ends[s_num_spans] = cur_row;
                }
                ++s_num_spans;
                s_span_start = cur_row;
                s_span_pages = 0;
                s_group = base_align;
                s_action = 1;
            } else if (cur_group > 1) {
                s_group = cur_group >> 1;
                s_action = 2;
            } else {
                if (s_num_spans < max_out_spans) {
                    args.out_span_ends[s_num_spans] = cur_end;
                }
                ++s_num_spans;
                s_row = cur_end;
                s_span_start = cur_end;
                s_span_pages = 0;
                s_group = base_align;
                s_action = 3;
            }
        }
        __syncthreads();

        const int action = s_action;
        if (action == 0) {
            for (int w = tid; w < words; w += k_plan_threads) {
                s_seen[w] |= s_trial[w];
                s_trial[w] = 0u;
            }
        } else if (action == 1 || action == 3) {
            for (int w = tid; w < words; w += k_plan_threads) {
                s_seen[w] = 0u;
                s_trial[w] = 0u;
            }
        } else {
            for (int w = tid; w < words; w += k_plan_threads) {
                s_trial[w] = 0u;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_span_start < num_rows) {
            if (s_num_spans < max_out_spans) {
                args.out_span_ends[s_num_spans] = num_rows;
            }
            ++s_num_spans;
        }
        args.out_num_spans[0] = s_num_spans;
    }
    pdl_launch_dependents();
}

void validate_map(const KvResidentMap& map, const char* caller) {
    SEPPIA_CHECK(map.page_table && map.slot_to_hpid && map.used_bits && map.slot_pin_epoch &&
                     map.clock_hand && map.step_epoch && map.miss_hpids && map.miss_vslots &&
                     map.miss_count && map.overflow_flag,
                 caller);
    SEPPIA_CHECK(map.reserved_max_pages > 0 && map.resident_pages > 0 && map.max_misses >= 0,
                 caller);
}

template <int NRuns>
void launch_copy_n(const KvResidentCopy& args, int grid_ctas, cudaStream_t cu_stream,
                   bool use_pdl) {
    FlatRuns<NRuns> flat{};
    for (int i = 0; i < NRuns; ++i) flat.run[i] = args.runs[i];
    CUDA_CHECK(pdl_launch(kv_resident_copy_kernel<NRuns, k_copy_block>,
                          dim3(static_cast<unsigned>(grid_ctas)), dim3(k_copy_block), 0, cu_stream,
                          use_pdl, args.map.miss_count, args.map.miss_hpids, args.map.miss_vslots,
                          args.d_chunks, args.slab_pages, flat, 0u));
}

template <int NRuns>
void launch_stage_n(const KvResidentStagePrefill& args, int grid_ctas, cudaStream_t cu_stream,
                    bool use_pdl) {
    FlatStageRuns<NRuns> flat{};
    for (int i = 0; i < NRuns; ++i) flat.run[i] = args.runs[i];
    CUDA_CHECK(pdl_launch(kv_resident_stage_prefill_kernel<NRuns, k_copy_block>,
                          dim3(static_cast<unsigned>(grid_ctas)), dim3(k_copy_block), 0, cu_stream,
                          use_pdl, args.hpids, args.num_pages, args.res_table,
                          args.reserved_max_pages, args.d_chunks, args.slab_pages, flat, 0u));
}

}  // namespace

void kv_resident_reset(const KvResidentMap& map, Stream stream) {
    validate_map(map, "attn::kv_resident_reset: invalid map");
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const int used_words = math::ceil_div(map.resident_pages, 32);
    CUDA_CHECK(cudaMemsetAsync(map.page_table, 0xFF,
                               static_cast<std::size_t>(map.reserved_max_pages) * sizeof(int32_t),
                               cu_stream));
    CUDA_CHECK(cudaMemsetAsync(map.slot_to_hpid, 0xFF,
                               static_cast<std::size_t>(map.resident_pages) * sizeof(int32_t),
                               cu_stream));
    CUDA_CHECK(cudaMemsetAsync(map.used_bits, 0,
                               static_cast<std::size_t>(used_words) * sizeof(uint32_t), cu_stream));
    CUDA_CHECK(cudaMemsetAsync(map.slot_pin_epoch, 0,
                               static_cast<std::size_t>(map.resident_pages) * sizeof(uint32_t),
                               cu_stream));
    CUDA_CHECK(cudaMemsetAsync(map.clock_hand, 0, sizeof(uint32_t), cu_stream));
    CUDA_CHECK(cudaMemsetAsync(map.step_epoch, 0, sizeof(uint32_t), cu_stream));
    CUDA_CHECK(cudaMemsetAsync(map.miss_count, 0, sizeof(uint32_t), cu_stream));
    CUDA_CHECK(cudaMemsetAsync(map.overflow_flag, 0, sizeof(uint32_t), cu_stream));
    if (map.hit_count != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(map.hit_count, 0, sizeof(uint64_t), cu_stream));
    }
    if (map.miss_total != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(map.miss_total, 0, sizeof(uint64_t), cu_stream));
    }
    if (map.overflow_total != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(map.overflow_total, 0, sizeof(uint64_t), cu_stream));
    }
}

void kv_resident_invalidate(const KvResidentMap& map, const int32_t* hpids_dev, int count,
                            Stream stream) {
    validate_map(map, "attn::kv_resident_invalidate: invalid map");
    SEPPIA_CHECK(count >= 0, "attn::kv_resident_invalidate: negative count");
    if (count == 0) return;
    SEPPIA_CHECK(hpids_dev != nullptr, "attn::kv_resident_invalidate: null hpids_dev");
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const int blocks = math::ceil_div(count, k_invalidate_block);
    CUDA_CHECK(pdl_launch(kv_resident_invalidate_kernel, dim3(static_cast<unsigned>(blocks)),
                          dim3(k_invalidate_block), 0, cu_stream, pdl_device_enabled(), map,
                          hpids_dev, count, 0u));
}

void kv_resident_resolve(const KvResidentResolve& args, Stream stream) {
    validate_map(args.map, "attn::kv_resident_resolve: invalid map");
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::kv_resident_resolve: invalid bucket_slots");
    if (args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.block_tables && args.max_pages_per_slot > 0,
                 "attn::kv_resident_resolve: null slots_dev or block_tables");
    SEPPIA_CHECK(args.page_tokens > 0 && args.sparse_block_tokens > 0 &&
                     (args.page_tokens % args.sparse_block_tokens) == 0,
                 "attn::kv_resident_resolve: page_tokens must be a multiple of sparse_block_tokens");
    const int blocks_per_page = args.page_tokens / args.sparse_block_tokens;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    CUDA_CHECK(pdl_launch(kv_resident_resolve_kernel, dim3(1), dim3(k_resolve_threads), 0,
                          cu_stream, pdl_device_enabled(), args, blocks_per_page, 0u));
}

void kv_resident_copy(const KvResidentCopy& args, Stream stream) {
    validate_map(args.map, "attn::kv_resident_copy: invalid map");
    SEPPIA_CHECK(args.d_chunks != nullptr && args.slab_pages > 0,
                 "attn::kv_resident_copy: invalid host slab table");
    SEPPIA_CHECK(args.num_runs >= 1 && args.num_runs <= k_kv_resident_max_runs,
                 "attn::kv_resident_copy: invalid num_runs");
    if (args.map.max_misses == 0) return;
    const int want_ctas = args.copy_ctas > 0 ? args.copy_ctas : k_default_copy_ctas;
    const int grid_ctas = std::max(1, std::min(want_ctas, args.map.max_misses));
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    switch (args.num_runs) {
        case 1: launch_copy_n<1>(args, grid_ctas, cu_stream, use_pdl); return;
        case 2: launch_copy_n<2>(args, grid_ctas, cu_stream, use_pdl); return;
        case 3: launch_copy_n<3>(args, grid_ctas, cu_stream, use_pdl); return;
    }
    SEPPIA_UNREACHABLE();
}

void kv_resident_stage_prefill(const KvResidentStagePrefill& args, Stream stream) {
    SEPPIA_CHECK(args.num_pages >= 0, "attn::kv_resident_stage_prefill: negative num_pages");
    if (args.num_pages == 0) return;
    SEPPIA_CHECK(args.hpids != nullptr && args.d_chunks != nullptr &&
                     args.reserved_max_pages > 0 && args.slab_pages > 0,
                 "attn::kv_resident_stage_prefill: invalid arguments");
    SEPPIA_CHECK(args.num_runs >= 1 && args.num_runs <= k_kv_resident_max_runs,
                 "attn::kv_resident_stage_prefill: invalid num_runs");
    const int want_ctas = args.stage_ctas > 0 ? args.stage_ctas : k_default_copy_ctas;
    const int grid_ctas = std::max(1, std::min(want_ctas, args.num_pages));
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    switch (args.num_runs) {
        case 1: launch_stage_n<1>(args, grid_ctas, cu_stream, use_pdl); return;
        case 2: launch_stage_n<2>(args, grid_ctas, cu_stream, use_pdl); return;
        case 3: launch_stage_n<3>(args, grid_ctas, cu_stream, use_pdl); return;
    }
    SEPPIA_UNREACHABLE();
}

void kv_resident_plan_prefill_spans(const KvResidentPlanSpans& args, Stream stream) {
    SEPPIA_CHECK(args.selected_blocks != nullptr && args.out_span_ends != nullptr &&
                     args.out_num_spans != nullptr,
                 "attn::kv_resident_plan_prefill_spans: null buffer");
    SEPPIA_CHECK(args.num_rows > 0 && args.top_blocks > 0 && args.max_span_pages > 0 &&
                     args.max_out_spans >= args.num_rows,
                 "attn::kv_resident_plan_prefill_spans: invalid dimensions");
    SEPPIA_CHECK(args.domain_pages > 0 && args.domain_pages <= k_kv_resident_plan_max_pages,
                 "attn::kv_resident_plan_prefill_spans: domain_pages out of range");
    SEPPIA_CHECK(args.page_tokens > 0 && args.sparse_block_tokens > 0 &&
                     (args.page_tokens % args.sparse_block_tokens) == 0,
                 "attn::kv_resident_plan_prefill_spans: invalid block/page ratio");
    const int blocks_per_page = args.page_tokens / args.sparse_block_tokens;
    const int words = math::ceil_div(args.domain_pages, 32);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    CUDA_CHECK(pdl_launch(kv_resident_plan_prefill_spans_kernel, dim3(1), dim3(k_plan_threads), 0,
                          cu_stream, pdl_device_enabled(), args, blocks_per_page, words, 0u));
}

}  // namespace seppia::kernels::attn
