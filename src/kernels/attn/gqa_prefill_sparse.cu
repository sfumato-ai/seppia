#include "core/perf.h"
#include "kernels/attn/gqa_prefill_device.cuh"
#include "kernels/attn/gqa_prefill_sparse_fp8tc.cuh"
#include "kernels/attn/gqa_prefill_sparse_i8tc.cuh"
#include "seppia/gpu_facts.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

int gqa_device_cc() {
    static std::atomic<int> cached[32]{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 32) return 0;
    int cc = cached[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        int major = 0;
        int minor = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        cc = major * 10 + minor;
        cached[dev].store(cc, std::memory_order_release);
    }
    return cc;
}

template <class Tag, bool RotateQOut = Tag::k_is_seal, bool HasResTable = false>
__global__ void __launch_bounds__(k_pf_nt, 3)
gqa_prefill_sparse_grouped_tc_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int q_heads, int kv_heads, int cache_kv_heads, int qi_offset,
    int pos0, const int64_t* pos_dev, int total_tokens, int kv_len,
    const int32_t* __restrict__ selected_blocks, int top_blocks, int compress_ratio,
    float scale_log2e, uint16_t* __restrict__ out, int kv_head_offset,
    const int32_t* __restrict__ block_table, int max_pages,
    const int32_t* __restrict__ res_table, int res_table_pages) {
    using S = GqaSparseGroupedSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_pf_nt);

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * 4;
    const int n_q = min(4, total_tokens - qi_base);
    const int cache_g = static_cast<int>(blockIdx.y);

    auto* const s_buf_base = reinterpret_cast<uint16_t*>(smc + S::k_buf_off);
    auto* const s_k = s_buf_base;
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    // Stage Q across s_buf_base (16 KB) and hoist into warp registers (32 regs/thread) so
    // s_buf_base becomes free hash-table and 2/3-stage K/V buffers across top_blocks chunks.
    // Stash gqa and g*gqa in unused s_bkt[9..10] to avoid ptxas CSE-hoist spills on sm_120*.
    {
        const int g_pro = kv_head_offset + cache_g;
        const int qg_pro = static_cast<int>(blockIdx.z);
        const int gqa_pro = q_heads / kv_heads;
        if (tid == 0) {
            const int p0_init = (pos_dev != nullptr) ? static_cast<int>(*pos_dev) : pos0;
            const int kvl_init = (pos_dev != nullptr) ? (p0_init + total_tokens) : kv_len;
            const int cr_mask_init = compress_ratio - 1;
            const int min_tail_init = min(p0_init + qi_base + 1, kvl_init) & ~cr_mask_init;
            const int max_kv_end_init = min(p0_init + qi_base + n_q, kvl_init);
            s_bkt[9] = static_cast<uint32_t>(gqa_pro);
            s_bkt[10] = static_cast<uint32_t>(g_pro * gqa_pro);
            s_bkt[11] = static_cast<uint32_t>(p0_init);
            s_bkt[12] = static_cast<uint32_t>(kvl_init);
            s_bkt[13] = static_cast<uint32_t>(min_tail_init);
            s_bkt[14] = static_cast<uint32_t>(max_kv_end_init);
            s_bkt[15] = static_cast<uint32_t>((max_kv_end_init - min_tail_init + 15) >> 4);
        }
        uint16_t* const s_q_stage = s_k;
        for (int r = 0; r < 8; ++r) {
            const int q_local = qg_pro * 8 + r;
            const int row = warp * 8 + r;
            if (warp < n_q && q_local < gqa_pro) {
                const int qi = qi_base + warp;
                const int hq = g_pro * gqa_pro + q_local;
                const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                if constexpr (RotateQOut) {
                    stage_seal_q_row(s_q_stage, row, q + q_off, lane);
                } else {
                    cp_async16(s_q_stage + swizzle_chunk<k_pf_dch>(row, lane), q + q_off + lane * 8);
                }
            } else {
                gqa_tc_store_zero_row(s_q_stage, row, lane);
            }
        }
        if constexpr (!RotateQOut) {
            cp_async_commit();
            cp_async_wait<0>();
        }
        __syncwarp();
    }

    uint32_t qb[k_pf_dch / 2][2];
    {
        const uint16_t* const s_q_w = s_k + warp * 8 * k_gqa_d;
#pragma unroll
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            ldmatrix_x2(qb[kk],
                        s_q_w + swizzle_chunk<k_pf_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        }
    }
    __syncthreads();

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;
    const int blocks_per_tile = 16 >> cr_shift;

    const int ka_row = lane & 15;
    const int ka_c_lo = lane >> 4;
    const int va_row = (lane & 7) + ((lane >> 4) << 3);
    const int va_c_lo = (lane >> 3) & 1;

    for (int b_start = 0; b_start < top_blocks; b_start += k_qsa_grouped_max_top_blocks) {
        const int b_count = min(k_qsa_grouped_max_top_blocks, top_blocks - b_start);
        const bool is_last_chunk = (b_start + b_count >= top_blocks);

        auto* const htbl = reinterpret_cast<uint32_t*>(s_buf_base);
#pragma unroll
        for (int i = tid; i < 4096; i += k_pf_nt) htbl[i] = 0xFFFFFFFFu;
        __syncthreads();

        const int32_t* const sel_row =
            selected_blocks + static_cast<std::size_t>(qi_base + warp) * top_blocks + b_start;
        if (warp < n_q) {
            const uint32_t bit = 1u << warp;
            for (int b_ord = lane; b_ord < b_count; b_ord += 32) {
                const int blk = sel_row[b_ord];
                if (blk < 0 || static_cast<uint32_t>(blk) >= 0x0FFFFFFFu) continue;
                const uint32_t tag = static_cast<uint32_t>(blk) << 4;
                uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) >> 20;
                for (int probe = 0; probe < 4096; ++probe) {
                    const uint32_t cur = atomicCAS(&htbl[slot], 0xFFFFFFFFu, tag | bit);
                    if (cur == 0xFFFFFFFFu) break;
                    if ((cur & ~0xFu) == tag) {
                        atomicOr(&htbl[slot], bit);
                        break;
                    }
                    slot = (slot + 1u) & 4095u;
                }
            }
        }
        __syncthreads();

        // Ranks follow the rows, each holding a block once: the hash slot a block wins is a race.
        auto union_entry = [&](int b_ord) -> uint32_t {
            const int blk = (warp < n_q && b_ord < b_count) ? sel_row[b_ord] : -1;
            if (blk < 0 || static_cast<uint32_t>(blk) >= 0x0FFFFFFFu) return 0u;
            uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) >> 20;
            for (int probe = 0; probe < 4096; ++probe) {
                const uint32_t entry = htbl[slot];
                if (entry == 0xFFFFFFFFu) return 0u;
                if ((entry >> 4) == static_cast<uint32_t>(blk)) return entry;
                slot = (slot + 1u) & 4095u;
            }
            return 0u;
        };
        auto is_lowest_sharer = [&](uint32_t qm) { return __popc(qm) >= 2 && __ffs(qm) - 1 == warp; };
        const uint32_t only_this_query = 1u << warp;

        uint32_t n_shared = 0u, n_single = 0u;
        for (int b_ord = lane; b_ord < b_count; b_ord += 32) {
            const uint32_t qm = union_entry(b_ord) & 0xFu;
            n_shared += is_lowest_sharer(qm);
            n_single += (qm == only_this_query);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            n_shared += __shfl_xor_sync(0xFFFFFFFFu, n_shared, off);
            n_single += __shfl_xor_sync(0xFFFFFFFFu, n_single, off);
        }
        if (lane == 0) {
            s_bkt[warp] = n_shared;
            s_bkt[4 + warp] = n_single;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint32_t c = s_bkt[b];
                s_bkt[b] = acc;
                acc += c;
            }
            s_bkt[8] = acc;
        }
        __syncthreads();

        const int n_unique = static_cast<int>(s_bkt[8]);
        uint32_t pos_shared = s_bkt[warp], pos_single = s_bkt[4 + warp];
        for (int base = 0; base < b_count; base += 32) {
            const uint32_t val = union_entry(base + lane);
            const bool is_shared = is_lowest_sharer(val & 0xFu);
            const bool is_single = (val & 0xFu) == only_this_query;
            const uint32_t bal_shared = __ballot_sync(0xFFFFFFFFu, is_shared);
            const uint32_t bal_single = __ballot_sync(0xFFFFFFFFu, is_single);
            const uint32_t lower_lanes = (1u << lane) - 1u;
            if (is_shared) u_list[pos_shared + __popc(bal_shared & lower_lanes)] = val;
            if (is_single) u_list[pos_single + __popc(bal_single & lower_lanes)] = val;
            pos_shared += __popc(bal_shared);
            pos_single += __popc(bal_single);
        }
        __syncthreads();

        const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
        const int total_tiles = n_u_tiles + (is_last_chunk ? static_cast<int>(s_bkt[15]) : 0);

        auto resolve_row = [&](int tile, int row, uint32_t& qm) -> int {
            const int tok = resolve_grouped_tok(
                tile, row, n_u_tiles, n_unique, blocks_per_tile, cr_shift, cr_mask,
                static_cast<int>(s_bkt[13]), static_cast<int>(s_bkt[14]),
                static_cast<int>(s_bkt[11]), qi_base, n_q, static_cast<int>(s_bkt[12]), u_list, qm);
            if constexpr (HasResTable) {
                if (tok < 0) return -1;
                const int ptok = gqa_map_tok_res<true>(block_table, max_pages, res_table,
                                                       res_table_pages, tok);
                if (ptok < 0) {
                    qm = 0u;
                    return -1;
                }
                return ptok;
            }
            return tok;
        };

        auto tile_row_mask = [&](int tile) -> uint32_t {
            uint32_t qm_lane = 0u;
            if (lane < 16) (void)resolve_row(tile, lane, qm_lane);
            return __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm_lane >> warp) & 1u) != 0u));
        };

        auto compute_qk_softmax = [&](const uint16_t* k_smem, uint32_t my_row_mask, uint32_t& pb0,
                                      uint32_t& pb1) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t ka[4];
            ldmatrix_x4(ka, k_smem + swizzle_chunk<k_pf_dch>(ka_row, ka_c_lo));
#pragma unroll
            for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
                uint32_t ka_nxt[4];
                if (kk + 1 < k_pf_dch / 2) {
                    ldmatrix_x4(ka_nxt,
                                k_smem + swizzle_chunk<k_pf_dch>(ka_row, (kk + 1) * 2 + ka_c_lo));
                }
                if ((kk & 1) == 0) mma_m16n8k16_bf16(s0, ka, qb[kk][0], qb[kk][1]);
                else mma_m16n8k16_bf16(s1, ka, qb[kk][0], qb[kk][1]);
                if (kk + 1 < k_pf_dch / 2) {
                    ka[0] = ka_nxt[0];
                    ka[1] = ka_nxt[1];
                    ka[2] = ka_nxt[2];
                    ka[3] = ka_nxt[3];
                }
            }
            float s[4] = {s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]};
            const bool v0 = ((my_row_mask >> gid) & 1u) != 0u;
            const bool v1 = ((my_row_mask >> (gid + 8)) & 1u) != 0u;
            gqa_sparse_softmax_tile(s, v0, v1, scale_log2e, m0, m1, l0, l1, o, pb0, pb1);
        };

        auto compute_pv = [&](const uint16_t* v_smem, uint32_t pb0, uint32_t pb1) {
            uint32_t va[4];
            ldmatrix_x4_trans(va, v_smem + swizzle_chunk<k_pf_dch>(va_row, va_c_lo));
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                uint32_t va_nxt[4];
                if (dt + 1 < k_gqa_d / 16) {
                    ldmatrix_x4_trans(va_nxt,
                                      v_smem + swizzle_chunk<k_pf_dch>(va_row, (dt + 1) * 2 + va_c_lo));
                }
                mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
                if (dt + 1 < k_gqa_d / 16) {
                    va[0] = va_nxt[0];
                    va[1] = va_nxt[1];
                    va[2] = va_nxt[2];
                    va[3] = va_nxt[3];
                }
            }
        };

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            auto stage_bf16_tile = [&](uint16_t* dst, const void* cache, int tile) {
                const auto* const ptr = static_cast<const uint16_t*>(cache);
                const int row_base = warp * 4;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t qm_dummy = 0u;
                    const int tok = resolve_row(tile, row_base + r, qm_dummy);
                    const int ptok =
                        HasResTable ? tok
                                    : (tok >= 0 ? gqa_map_tok(block_table, max_pages, tok) : -1);
                    const int bytes = ptok >= 0 ? 16 : 0;
                    const int t_safe = ptok >= 0 ? ptok : 0;
                    const uint16_t* const src =
                        ptr + (static_cast<std::size_t>(t_safe) * cache_kv_heads + cache_g) * k_gqa_d +
                        lane * 8;
                    cp_async16(dst + swizzle_chunk<k_pf_dch>(row_base + r, lane), src, bytes);
                }
                cp_async_commit();
            };

            if (total_tiles > 0) {
                stage_bf16_tile(s_buf_base, k_cache, 0);
                stage_bf16_tile(s_buf_base + 16 * k_gqa_d, v_cache, 0);
            }
            uint16_t* buf_k = s_buf_base;
            uint16_t* buf_v = s_buf_base + 16 * k_gqa_d;
            uint16_t* buf_nxt = s_buf_base + 32 * k_gqa_d;

#pragma unroll 1
            for (int tile = 0; tile < total_tiles; ++tile) {
                const bool has_next = (tile + 1 < total_tiles);
                cp_async_wait<1>();
                __syncthreads();

                if (has_next) stage_bf16_tile(buf_nxt, k_cache, tile + 1);

                const uint32_t my_row_mask = tile_row_mask(tile);
                const bool active = (warp < n_q) && (my_row_mask != 0u);

                uint32_t pb0 = 0u;
                uint32_t pb1 = 0u;
                if (active) compute_qk_softmax(buf_k, my_row_mask, pb0, pb1);

                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();

                if (has_next) stage_bf16_tile(buf_k, v_cache, tile + 1);
                if (active) compute_pv(buf_v, pb0, pb1);

                uint16_t* const old_k = buf_k;
                buf_k = buf_nxt;
                buf_nxt = buf_v;
                buf_v = old_k;
            }
        } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
            auto* const s_v = s_buf_base + 16 * k_gqa_d;
            const auto* const a_ptr = static_cast<const float2*>(aux_cache);
            auto fetch_fp8_pair = [&](const void* cache, bool is_v, int tile, uint4& raw0, uint4& raw1,
                                      float& sc0, float& sc1) {
                const auto* const ptr = static_cast<const uint8_t*>(cache);
                const int r0 = tid >> 4;
                const int c = tid & 15;
                uint32_t qm0 = 0u;
                uint32_t qm1 = 0u;
                const int tok0 = resolve_row(tile, r0, qm0);
                const int tok1 = resolve_row(tile, r0 + 8, qm1);
                raw0 = make_uint4(0u, 0u, 0u, 0u);
                raw1 = make_uint4(0u, 0u, 0u, 0u);
                sc0 = 0.0f;
                sc1 = 0.0f;
                if (tok0 >= 0) {
                    const int p0_tok =
                        HasResTable ? tok0 : gqa_map_tok(block_table, max_pages, tok0);
                    const std::size_t tok_h =
                        static_cast<std::size_t>(p0_tok) * cache_kv_heads + cache_g;
                    raw0 = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                    const float2 s2 = __ldg(a_ptr + tok_h);
                    sc0 = is_v ? s2.y : s2.x;
                }
                if (tok1 >= 0) {
                    const int p1_tok =
                        HasResTable ? tok1 : gqa_map_tok(block_table, max_pages, tok1);
                    const std::size_t tok_h =
                        static_cast<std::size_t>(p1_tok) * cache_kv_heads + cache_g;
                    raw1 = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                    const float2 s2 = __ldg(a_ptr + tok_h);
                    sc1 = is_v ? s2.y : s2.x;
                }
            };
            auto store_fp8_pair = [&](uint16_t* dst, const uint4& r0, const uint4& r1, float sc0,
                                      float sc1) {
                store_swizzled_fp8x16_as_bf16(dst, tid >> 4, tid & 15, r0, sc0);
                store_swizzled_fp8x16_as_bf16(dst, (tid >> 4) + 8, tid & 15, r1, sc1);
            };

            if (total_tiles > 0) {
                uint4 rk0, rk1;
                float sk0 = 0.0f;
                float sk1 = 0.0f;
                fetch_fp8_pair(k_cache, false, 0, rk0, rk1, sk0, sk1);
                store_fp8_pair(s_k, rk0, rk1, sk0, sk1);
            }

#pragma unroll 1
            for (int tile = 0; tile < total_tiles; ++tile) {
                __syncthreads();

                uint4 rv0, rv1;
                float sv0 = 0.0f;
                float sv1 = 0.0f;
                fetch_fp8_pair(v_cache, true, tile, rv0, rv1, sv0, sv1);

                const uint32_t my_row_mask = tile_row_mask(tile);
                const bool active = (warp < n_q) && (my_row_mask != 0u);

                uint32_t pb0 = 0u;
                uint32_t pb1 = 0u;
                if (active) compute_qk_softmax(s_k, my_row_mask, pb0, pb1);

                store_fp8_pair(s_v, rv0, rv1, sv0, sv1);
                __syncthreads();

                uint4 rk0{};
                uint4 rk1{};
                float sk0 = 0.0f;
                float sk1 = 0.0f;
                const bool has_next = (tile + 1 < total_tiles);
                if (has_next) fetch_fp8_pair(k_cache, false, tile + 1, rk0, rk1, sk0, sk1);
                if (active) compute_pv(s_v, pb0, pb1);
                if (has_next) store_fp8_pair(s_k, rk0, rk1, sk0, sk1);
            }
        } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
            auto* const s_v = s_buf_base + 16 * k_gqa_d;
            const auto* const a_ptr = static_cast<const uint16_t*>(aux_cache);
            auto fetch_i8_pair = [&](const void* cache, int kv_off, int tile, uint4& raw0, uint4& raw1,
                                     uint16_t& sc0, uint16_t& sc1) {
                const auto* const ptr = static_cast<const uint8_t*>(cache);
                const int r0 = tid >> 4;
                const int c = tid & 15;
                uint32_t qm0 = 0u;
                uint32_t qm1 = 0u;
                const int tok0 = resolve_row(tile, r0, qm0);
                const int tok1 = resolve_row(tile, r0 + 8, qm1);
                raw0 = make_uint4(0u, 0u, 0u, 0u);
                raw1 = make_uint4(0u, 0u, 0u, 0u);
                sc0 = 0u;
                sc1 = 0u;
                if (tok0 >= 0) {
                    const int p0_tok =
                        HasResTable ? tok0 : gqa_map_tok(block_table, max_pages, tok0);
                    const std::size_t tok_h =
                        static_cast<std::size_t>(p0_tok) * cache_kv_heads + cache_g;
                    raw0 = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                    sc0 = __ldg(a_ptr + tok_h * (2 * k_gqa_i8_groups) + kv_off + (c >> 1));
                }
                if (tok1 >= 0) {
                    const int p1_tok =
                        HasResTable ? tok1 : gqa_map_tok(block_table, max_pages, tok1);
                    const std::size_t tok_h =
                        static_cast<std::size_t>(p1_tok) * cache_kv_heads + cache_g;
                    raw1 = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                    sc1 = __ldg(a_ptr + tok_h * (2 * k_gqa_i8_groups) + kv_off + (c >> 1));
                }
            };
            auto store_i8_pair = [&](uint16_t* dst, const uint4& r0, const uint4& r1, uint16_t sc0,
                                     uint16_t sc1) {
                store_swizzled_i8x16_as_bf16(dst, tid >> 4, tid & 15, r0, sc0);
                store_swizzled_i8x16_as_bf16(dst, (tid >> 4) + 8, tid & 15, r1, sc1);
            };

            if (total_tiles > 0) {
                uint4 rk0, rk1;
                uint16_t sk0, sk1;
                fetch_i8_pair(k_cache, 0, 0, rk0, rk1, sk0, sk1);
                store_i8_pair(s_k, rk0, rk1, sk0, sk1);
            }

#pragma unroll 1
            for (int tile = 0; tile < total_tiles; ++tile) {
                __syncthreads();

                uint4 rv0, rv1;
                uint16_t sv0, sv1;
                fetch_i8_pair(v_cache, k_gqa_i8_groups, tile, rv0, rv1, sv0, sv1);

                const uint32_t my_row_mask = tile_row_mask(tile);
                const bool active = (warp < n_q) && (my_row_mask != 0u);

                uint32_t pb0 = 0u;
                uint32_t pb1 = 0u;
                if (active) compute_qk_softmax(s_k, my_row_mask, pb0, pb1);

                store_i8_pair(s_v, rv0, rv1, sv0, sv1);
                __syncthreads();

                uint4 rk0{};
                uint4 rk1{};
                uint16_t sk0 = 0u;
                uint16_t sk1 = 0u;
                const bool has_next = (tile + 1 < total_tiles);
                if (has_next) fetch_i8_pair(k_cache, 0, tile + 1, rk0, rk1, sk0, sk1);
                if (active) compute_pv(s_v, pb0, pb1);
                if (has_next) store_i8_pair(s_k, rk0, rk1, sk0, sk1);
            }
        } else {
            const int boundary = kv::seal_boundary(static_cast<int>(s_bkt[12]));
            auto* const s_v = s_buf_base + 16 * k_gqa_d;
            if (total_tiles > 0) {
                stage_grouped_seal_tile<Tag, false>(s_k, k_cache, aux_cache, k_sink, k_win,
                                                    cache_kv_heads, cache_g, 0, boundary, s_lut, warp,
                                                    lane, resolve_row, block_table, max_pages);
            }

#pragma unroll 1
            for (int tile = 0; tile < total_tiles; ++tile) {
                __syncthreads();

                const uint32_t my_row_mask = tile_row_mask(tile);
                const bool active = (warp < n_q) && (my_row_mask != 0u);

                uint32_t pb0 = 0u;
                uint32_t pb1 = 0u;
                if (active) compute_qk_softmax(s_k, my_row_mask, pb0, pb1);

                stage_grouped_seal_tile<Tag, true>(s_v, v_cache, aux_cache, v_sink, v_win,
                                                   cache_kv_heads, cache_g, tile, boundary, s_lut, warp,
                                                   lane, resolve_row, block_table, max_pages);
                __syncthreads();

                if (active) compute_pv(s_v, pb0, pb1);
                if (tile + 1 < total_tiles) {
                    stage_grouped_seal_tile<Tag, false>(s_k, k_cache, aux_cache, k_sink, k_win,
                                                        cache_kv_heads, cache_g, tile + 1, boundary,
                                                        s_lut, warp, lane, resolve_row, block_table,
                                                        max_pages);
                }
            }
        }
        __syncthreads();
    }

    if (warp >= n_q) return;

    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = static_cast<int>(s_bkt[9]);
    const int g_gqa = static_cast<int>(s_bkt[10]);

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    const int qi = qi_base + warp;
    float* const s_out_w = reinterpret_cast<float*>(s_k) + warp * 2 * k_gqa_d;
#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        if (t4 == pair) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                s_out_w[dt * 16 + gid] = o[dt][0];
                s_out_w[dt * 16 + gid + 8] = o[dt][2];
                s_out_w[k_gqa_d + dt * 16 + gid] = o[dt][1];
                s_out_w[k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
            }
        }
        __syncwarp();
        const float l_pair[2] = {__shfl_sync(0xFFFFFFFFu, l0, pair),
                                 __shfl_sync(0xFFFFFFFFu, l1, pair)};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = qg * 8 + r;
            if (q_local >= gqa) continue;
            const float inv_l = l_pair[sub] > 0.0f ? __fdividef(1.0f, l_pair[sub]) : 0.0f;
            const float* const pw = s_out_w + sub * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int hq = g_gqa + q_local;
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
                       static_cast<std::size_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        }
        __syncwarp();
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal, bool HasResTable = false>
__global__ void __launch_bounds__(k_pf_nt, 2)
gqa_prefill_sparse_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                             int gate_head_stride, int gate_row_stride,
                             const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                             const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                             const void* __restrict__ v_sink, const void* __restrict__ k_win,
                             const void* __restrict__ v_win, int q_heads, int kv_heads,
                             int qi_offset, int pos0, const int64_t* pos_dev, int total_tokens,
                             int kv_len, const int32_t* __restrict__ selected_blocks,
                             int top_blocks, int compress_ratio, float scale_log2e,
                             uint16_t* __restrict__ out,
                             const uint16_t* __restrict__ k_unpacked,
                             const uint16_t* __restrict__ v_unpacked,
                             const int32_t* __restrict__ remapped_blocks,
                             int kv_head_offset, const int32_t* __restrict__ block_table,
                             int max_pages, const int32_t* __restrict__ res_table,
                             int res_table_pages) {
    using S = GqaSparseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_pf_nt);

    const int qi = qi_offset + static_cast<int>(blockIdx.x);
    const int g = kv_head_offset + static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_tok = reinterpret_cast<int*>(smc + S::k_tok_off);

    for (int step = 0; step < 2; ++step) {
        const int r = step * k_pf_nw + warp;
        const int q_local = qg * 8 + r;
        if (q_local < gqa) {
            const int hq = g * gqa + q_local;
            const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            if constexpr (RotateQOut) {
                stage_seal_q_row(s_q, r, q + q_off, lane);
            } else {
                cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, lane), q + q_off + lane * 8);
            }
        } else {
            gqa_tc_store_zero_row(s_q, r, lane);
        }
    }
    if constexpr (!RotateQOut) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int p0 = (pos_dev != nullptr) ? static_cast<int>(*pos_dev) : pos0;
    const int kvl = (pos_dev != nullptr) ? (p0 + total_tokens) : kv_len;
    const int ctx_len = p0 + qi + 1;
    const int kv_end = ctx_len < kvl ? ctx_len : kvl;
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(kvl) : 0;
    const int n_pool_blocks = kv_end / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = kv_end - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = sel_tokens + tail_len;

    uint16_t* const s_kv_w = s_kv + warp * 16 * k_gqa_d;
    int* const s_tok_w = s_tok + warp * 16;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int slot_base = warp * 16; slot_base < total_slots; slot_base += k_pf_nw * 16) {
        if (lane < 16) {
            const int slot = slot_base + lane;
            int tok = -1;
            if (slot < total_slots) {
                if constexpr (Tag::k_is_seal) {
                    if (remapped_blocks != nullptr) {
                        if (slot < sel_tokens) {
                            const int b_ord = slot / compress_ratio;
                            const int b_rem = slot - b_ord * compress_ratio;
                            const int rblk = remapped_blocks
                                [static_cast<std::size_t>(blockIdx.x) * top_blocks + b_ord];
                            if (rblk >= 0) {
                                tok = rblk * compress_ratio + b_rem;
                            } else if (rblk <= -2) {
                                tok = -((-(rblk + 2)) * compress_ratio + b_rem) - 2;
                            }
                        } else {
                            tok = -(tail_start + (slot - sel_tokens)) - 2;
                        }
                    } else if (slot < sel_tokens) {
                        const int b_ord = slot / compress_ratio;
                        const int b_rem = slot - b_ord * compress_ratio;
                        const int blk =
                            selected_blocks[static_cast<std::size_t>(qi) * top_blocks + b_ord];
                        tok = blk >= 0 ? (blk * compress_ratio + b_rem) : -1;
                    } else {
                        tok = tail_start + (slot - sel_tokens);
                    }
                } else {
                    if (slot < sel_tokens) {
                        const int b_ord = slot / compress_ratio;
                        const int b_rem = slot - b_ord * compress_ratio;
                        const int blk =
                            selected_blocks[static_cast<std::size_t>(qi) * top_blocks + b_ord];
                        tok = blk >= 0 ? (blk * compress_ratio + b_rem) : -1;
                    } else {
                        tok = tail_start + (slot - sel_tokens);
                    }
                    if constexpr (HasResTable) {
                        if (tok >= 0 && gqa_map_tok_res<true>(block_table, max_pages, res_table,
                                                              res_table_pages, tok) < 0) {
                            tok = -1;
                        }
                    }
                }
            }
            s_tok_w[lane] = tok;
        }
        __syncwarp();

        if constexpr (Tag::k_is_seal) {
            if (remapped_blocks != nullptr) {
                stage_sparse_kv_warp_cached<Tag, false, true>(
                    s_kv_w, s_tok_w, k_unpacked, k_cache, aux_cache, k_sink, k_win, kv_heads, g,
                    boundary, s_lut, lane, block_table, max_pages);
            } else {
                stage_sparse_kv_warp<Tag, false>(s_kv_w, s_tok_w, k_cache, aux_cache, k_sink, k_win,
                                                 kv_heads, g, boundary, s_lut, lane, block_table,
                                                 max_pages);
            }
        } else {
            stage_sparse_kv_warp<Tag, false, HasResTable>(
                s_kv_w, s_tok_w, k_cache, aux_cache, k_sink, k_win, kv_heads, g, boundary, s_lut,
                lane, block_table, max_pages, res_table, res_table_pages);
            if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        }
        __syncwarp();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t ka[4];
            ldmatrix_x4(ka, s_kv_w + swizzle_chunk<k_pf_dch>(lane & 15, kk * 2 + (lane >> 4)));
            uint32_t qb[2];
            ldmatrix_x2(qb, s_q + swizzle_chunk<k_pf_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
        }
        __syncwarp();

        bool v_async_seal = false;
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_sparse_kv_warp<Tag, true, HasResTable>(
                s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win, kv_heads, g, boundary, s_lut,
                lane, block_table, max_pages, res_table, res_table_pages);
        } else if constexpr (Tag::k_is_seal) {
            if (remapped_blocks != nullptr) {
                __syncwarp();
                v_async_seal = stage_sparse_kv_warp_cached<Tag, true, false>(
                    s_kv_w, s_tok_w, v_unpacked, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                    boundary, s_lut, lane, block_table, max_pages);
            }
        }

        uint32_t pb0 = 0u;
        uint32_t pb1 = 0u;
        gqa_sparse_softmax_tile(s, s_tok_w[gid] != -1, s_tok_w[gid + 8] != -1, scale_log2e, m0, m1,
                                l0, l1, o, pb0, pb1);

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else if constexpr (Tag::k_is_seal) {
            if (remapped_blocks != nullptr) {
                if (v_async_seal) cp_async_wait<0>();
            } else {
                stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                                kv_heads, g, boundary, s_lut, lane, block_table,
                                                max_pages);
            }
        } else {
            stage_sparse_kv_warp<Tag, true, HasResTable>(
                s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win, kv_heads, g, boundary, s_lut,
                lane, block_table, max_pages, res_table, res_table_pages);
        }
        __syncwarp();

#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va[4];
            ldmatrix_x4_trans(
                va, s_kv_w + swizzle_chunk<k_pf_dch>((lane & 7) + ((lane >> 4) << 3),
                                                     dt * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
        }
        __syncwarp();
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    __syncthreads();

    auto* const s_m = reinterpret_cast<float*>(s_q);
    auto* const s_l = s_m + k_pf_nw * 8;
    auto* const s_o = reinterpret_cast<float*>(s_kv);
    if (gid == 0) {
        s_m[warp * 8 + t4 * 2 + 0] = m0;
        s_m[warp * 8 + t4 * 2 + 1] = m1;
        s_l[warp * 8 + t4 * 2 + 0] = l0;
        s_l[warp * 8 + t4 * 2 + 1] = l1;
    }
    float* const s_o_w = s_o + warp * 8 * k_gqa_d;
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid] = o[dt][0];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid] = o[dt][1];
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid + 8] = o[dt][2];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        const int r = warp * 2 + sub;
        const int q_local = qg * 8 + r;
        if (q_local >= gqa) continue;

        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) m_all = fmaxf(m_all, s_m[w * 8 + r]);

        float l_all = 0.0f;
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) {
            const float mw = s_m[w * 8 + r];
            const float aw = (mw == -INFINITY) ? 0.0f : ex2_approx_ftz(mw - m_all);
            l_all += s_l[w * 8 + r] * aw;
            const float* const pw = s_o + (w * 8 + r) * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            o0[0] = fmaf(aw, f0.x, o0[0]);
            o0[1] = fmaf(aw, f0.y, o0[1]);
            o0[2] = fmaf(aw, f0.z, o0[2]);
            o0[3] = fmaf(aw, f0.w, o0[3]);
            o1[0] = fmaf(aw, f1.x, o1[0]);
            o1[1] = fmaf(aw, f1.y, o1[1]);
            o1[2] = fmaf(aw, f1.z, o1[2]);
            o1[3] = fmaf(aw, f1.w, o1[3]);
        }

        const float inv_l = l_all > 0.0f ? __fdividef(1.0f, l_all) : 0.0f;
        const int hq = g * gqa + q_local;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
                   static_cast<std::size_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr =
            out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal, bool HasResTable = false,
          bool HasSealCache = false>
__global__ void __launch_bounds__(k_pf_u8_nt, 1)
gqa_prefill_sparse_grouped_u8_tc_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int q_heads, int kv_heads, int cache_kv_heads, int qi_offset,
    int pos0, int total_tokens, int kv_len, const int32_t* __restrict__ selected_blocks,
    int top_blocks, int compress_ratio, float scale_log2e, uint16_t* __restrict__ out,
    int kv_head_offset, const int32_t* __restrict__ block_table, int max_pages,
    const int32_t* __restrict__ res_table, int res_table_pages,
    const uint16_t* __restrict__ k_unpacked = nullptr,
    const uint16_t* __restrict__ v_unpacked = nullptr,
    const int32_t* __restrict__ blk_to_slot = nullptr) {
    using S = GqaSparseGroupedU8Smem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_pf_u8_nt);

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * k_pf_u8_nw;
    const int n_q = min(k_pf_u8_nw, total_tokens - qi_base);
    const int cache_g = static_cast<int>(blockIdx.y);

    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_buf_off);
    auto* const s_v = s_k + k_pf_u8_kv_tile * k_gqa_d;
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;

    {
        const int g_pro = kv_head_offset + cache_g;
        const int qg_pro = static_cast<int>(blockIdx.z);
        const int gqa_pro = q_heads / kv_heads;
        uint16_t* const s_q_stage = s_k;
        for (int r = 0; r < 8; ++r) {
            const int q_local = qg_pro * 8 + r;
            const int row = warp * 8 + r;
            if (warp < n_q && q_local < gqa_pro) {
                const int qi = qi_base + warp;
                const int hq = g_pro * gqa_pro + q_local;
                const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                if constexpr (RotateQOut) {
                    stage_seal_q_row(s_q_stage, row, q + q_off, lane);
                } else {
                    cp_async16(s_q_stage + swizzle_chunk<k_pf_dch>(row, lane), q + q_off + lane * 8);
                }
            } else {
                gqa_tc_store_zero_row(s_q_stage, row, lane);
            }
        }
        if constexpr (!RotateQOut) {
            cp_async_commit();
            cp_async_wait<0>();
        }
        __syncwarp();
    }

    uint32_t qb[k_pf_dch / 2][2];
    {
        const uint16_t* const s_q_w = s_k + warp * 8 * k_gqa_d;
#pragma unroll
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            ldmatrix_x2(qb[kk],
                        s_q_w + swizzle_chunk<k_pf_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        }
    }
    __syncthreads();

    const int boundary = Tag::k_is_seal ? kv::seal_boundary(kv_len) : 0;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int blocks_per_tile = k_pf_u8_kv_tile >> cr_shift;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int n_tail_tiles = (max_kv_end - min_tail + k_pf_u8_kv_tile - 1) >> 6;

    const int ka_row = lane & 15;
    const int ka_c_lo = lane >> 4;
    const int va_row = (lane & 7) + ((lane >> 4) << 3);
    const int va_c_lo = (lane >> 3) & 1;

    for (int b_start = 0; b_start < top_blocks; b_start += k_qsa_grouped_max_top_blocks) {
        const int b_count = min(k_qsa_grouped_max_top_blocks, top_blocks - b_start);
        const bool is_last_chunk = (b_start + b_count >= top_blocks);
        const int n_unique =
            build_sparse_u8_union_list<k_pf_u8_max_bm_blocks, k_pf_u8_max_unique>(
                reinterpret_cast<uint32_t*>(s_k), u_list, s_bkt, selected_blocks, qi_base, n_q,
                kv_len, top_blocks, cr_shift, cr_mask, tid, warp, lane, b_start, b_count);
        const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
        const int total_tiles = n_u_tiles + (is_last_chunk ? n_tail_tiles : 0);

        auto resolve_row = [&](int tile, int row, uint32_t& qm) -> int {
            const int tok = resolve_grouped_tok_u8(tile, row, n_u_tiles, n_unique, blocks_per_tile,
                                                   cr_shift, cr_mask, min_tail, max_kv_end, pos0,
                                                   qi_base, n_q, kv_len, u_list, qm);
            if constexpr (HasResTable) {
                if (tok < 0) return -1;
                const int ptok = gqa_map_tok_res<true>(block_table, max_pages, res_table,
                                                       res_table_pages, tok);
                if (ptok < 0) {
                    qm = 0u;
                    return -1;
                }
                return ptok;
            }
            return tok;
        };

        auto compute_qk_sub = [&](const uint16_t* k_smem, float (&s)[4]) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t ka[4];
            ldmatrix_x4(ka, k_smem + swizzle_chunk<k_pf_dch>(ka_row, ka_c_lo));
#pragma unroll
            for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
                uint32_t ka_nxt[4];
                if (kk + 1 < k_pf_dch / 2) {
                    ldmatrix_x4(ka_nxt,
                                k_smem + swizzle_chunk<k_pf_dch>(ka_row, (kk + 1) * 2 + ka_c_lo));
                }
                if ((kk & 1) == 0) mma_m16n8k16_bf16(s0, ka, qb[kk][0], qb[kk][1]);
                else mma_m16n8k16_bf16(s1, ka, qb[kk][0], qb[kk][1]);
                if (kk + 1 < k_pf_dch / 2) {
                    ka[0] = ka_nxt[0];
                    ka[1] = ka_nxt[1];
                    ka[2] = ka_nxt[2];
                    ka[3] = ka_nxt[3];
                }
            }
            s[0] = s0[0] + s1[0];
            s[1] = s0[1] + s1[1];
            s[2] = s0[2] + s1[2];
            s[3] = s0[3] + s1[3];
        };

        auto compute_qk_softmax_tile64 = [&](const uint16_t* k_base, const uint32_t (&rmask)[4],
                                             uint32_t (&pb0)[4], uint32_t (&pb1)[4]) {
            float sc[4][4];
            float rm0 = m0;
            float rm1 = m1;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (rmask[sub] != 0u) {
                    compute_qk_sub(k_base + sub * 16 * k_gqa_d, sc[sub]);
                    const bool v0 = ((rmask[sub] >> gid) & 1u) != 0u;
                    const bool v1 = ((rmask[sub] >> (gid + 8)) & 1u) != 0u;
                    sc[sub][0] = v0 ? (sc[sub][0] * scale_log2e) : -INFINITY;
                    sc[sub][1] = v0 ? (sc[sub][1] * scale_log2e) : -INFINITY;
                    sc[sub][2] = v1 ? (sc[sub][2] * scale_log2e) : -INFINITY;
                    sc[sub][3] = v1 ? (sc[sub][3] * scale_log2e) : -INFINITY;
                    rm0 = fmaxf(rm0, fmaxf(sc[sub][0], sc[sub][2]));
                    rm1 = fmaxf(rm1, fmaxf(sc[sub][1], sc[sub][3]));
                } else {
                    sc[sub][0] = sc[sub][1] = sc[sub][2] = sc[sub][3] = -INFINITY;
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 16));

            const float mref0 = (rm0 == -INFINITY) ? 0.0f : rm0;
            const float mref1 = (rm1 == -INFINITY) ? 0.0f : rm1;
            const float a0 = (m0 == -INFINITY) ? 0.0f : ex2_approx_ftz(m0 - mref0);
            const float a1 = (m1 == -INFINITY) ? 0.0f : ex2_approx_ftz(m1 - mref1);
            m0 = rm0;
            m1 = rm1;
            l0 *= a0;
            l1 *= a1;
            if (__any_sync(0xFFFFFFFFu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                    o[dt][0] *= a0;
                    o[dt][2] *= a0;
                    o[dt][1] *= a1;
                    o[dt][3] *= a1;
                }
            }

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (rmask[sub] != 0u) {
                    const float p0_v = ex2_approx_ftz(sc[sub][0] - mref0);
                    const float p1_v = ex2_approx_ftz(sc[sub][1] - mref1);
                    const float p2_v = ex2_approx_ftz(sc[sub][2] - mref0);
                    const float p3_v = ex2_approx_ftz(sc[sub][3] - mref1);
                    l0 += p0_v + p2_v;
                    l1 += p1_v + p3_v;
                    pb0[sub] = movmatrix_x1(pack_bf16x2(p0_v, p1_v));
                    pb1[sub] = movmatrix_x1(pack_bf16x2(p2_v, p3_v));
                } else {
                    pb0[sub] = 0u;
                    pb1[sub] = 0u;
                }
            }
        };

        auto compute_pv_sub = [&](const uint16_t* v_smem, uint32_t pb0, uint32_t pb1) {
            uint32_t va[4];
            ldmatrix_x4_trans(va, v_smem + swizzle_chunk<k_pf_dch>(va_row, va_c_lo));
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                uint32_t va_nxt[4];
                if (dt + 1 < k_gqa_d / 16) {
                    ldmatrix_x4_trans(va_nxt,
                                      v_smem + swizzle_chunk<k_pf_dch>(va_row, (dt + 1) * 2 + va_c_lo));
                }
                mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
                if (dt + 1 < k_gqa_d / 16) {
                    va[0] = va_nxt[0];
                    va[1] = va_nxt[1];
                    va[2] = va_nxt[2];
                    va[3] = va_nxt[3];
                }
            }
        };

        auto build_row_masks = [&](int tile, uint32_t (&rmask)[4]) -> bool {
            uint32_t any = 0u;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t qm_lane = 0u;
                if (lane < 16) (void)resolve_row(tile, sub * 16 + lane, qm_lane);
                rmask[sub] = __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm_lane >> warp) & 1u) != 0u));
                any |= rmask[sub];
            }
            return (warp < n_q) && (any != 0u);
        };

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            auto stage_bf16_tile64 = [&](uint16_t* dst, const void* cache, int tile) {
                const auto* const ptr = static_cast<const uint16_t*>(cache);
                const int row_base = warp * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint32_t qm_dummy = 0u;
                    const int tok = resolve_row(tile, row_base + r, qm_dummy);
                    const int ptok =
                        HasResTable ? tok
                                    : (tok >= 0 ? gqa_map_tok(block_table, max_pages, tok) : -1);
                    const int bytes = ptok >= 0 ? 16 : 0;
                    const int t_safe = ptok >= 0 ? ptok : 0;
                    const uint16_t* const src =
                        ptr + (static_cast<std::size_t>(t_safe) * cache_kv_heads + cache_g) * k_gqa_d +
                        lane * 8;
                    cp_async16(dst + swizzle_chunk<k_pf_dch>(row_base + r, lane), src, bytes);
                }
                cp_async_commit();
            };

            if (total_tiles > 0) stage_bf16_tile64(s_k, k_cache, 0);

#pragma unroll 1
            for (int tile = 0; tile < total_tiles; ++tile) {
                const bool has_next = (tile + 1 < total_tiles);
                cp_async_wait<0>();
                __syncthreads();

                stage_bf16_tile64(s_v, v_cache, tile);

                uint32_t rmask[4];
                uint32_t pb0[4] = {};
                uint32_t pb1[4] = {};
                const bool active = build_row_masks(tile, rmask);
                if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

                cp_async_wait<0>();
                __syncthreads();

                if (has_next) stage_bf16_tile64(s_k, k_cache, tile + 1);
                if (active) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (rmask[sub] != 0u) compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                    }
                }
            }
        } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
            const auto* const a_ptr = static_cast<const float2*>(aux_cache);
            auto fetch_fp8_tile64 = [&](const void* cache, bool is_v, int tile, uint4 (&raw)[4],
                                        float (&sc)[4]) {
                const auto* const ptr = static_cast<const uint8_t*>(cache);
                const int r0 = tid >> 4;
                const int c = tid & 15;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t qm_dummy = 0u;
                    const int tok = resolve_row(tile, r0 + p * 16, qm_dummy);
                    if (tok >= 0) {
                        const int ptok =
                            HasResTable ? tok : gqa_map_tok(block_table, max_pages, tok);
                        const std::size_t tok_h =
                            static_cast<std::size_t>(ptok) * cache_kv_heads + cache_g;
                        raw[p] =
                            __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                        const float2 s2 = __ldg(a_ptr + tok_h);
                        sc[p] = is_v ? s2.y : s2.x;
                    } else {
                        raw[p] = make_uint4(0u, 0u, 0u, 0u);
                        sc[p] = 0.0f;
                    }
                }
            };
            auto store_fp8_tile64 = [&](uint16_t* dst, const uint4 (&raw)[4], const float (&sc)[4]) {
                const int r0 = tid >> 4;
                const int c = tid & 15;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    store_swizzled_fp8x16_as_bf16(dst, r0 + p * 16, c, raw[p], sc[p]);
                }
            };

            if (total_tiles > 0) {
                uint4 rk[4];
                float sk[4];
                fetch_fp8_tile64(k_cache, false, 0, rk, sk);
                store_fp8_tile64(s_k, rk, sk);
            }

#pragma unroll 1
            for (int tile = 0; tile < total_tiles; ++tile) {
                __syncthreads();

                uint4 rv[4];
                float sv[4];
                fetch_fp8_tile64(v_cache, true, tile, rv, sv);

                uint32_t rmask[4];
                uint32_t pb0[4] = {};
                uint32_t pb1[4] = {};
                const bool active = build_row_masks(tile, rmask);
                if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

                store_fp8_tile64(s_v, rv, sv);
                __syncthreads();

                uint4 rk[4];
                float sk[4];
                const bool has_next = (tile + 1 < total_tiles);
                if (has_next) fetch_fp8_tile64(k_cache, false, tile + 1, rk, sk);
                if (active) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (rmask[sub] != 0u) compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                    }
                }
                if (has_next) store_fp8_tile64(s_k, rk, sk);
            }
        } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
            const auto* const a_ptr = static_cast<const uint16_t*>(aux_cache);
            auto fetch_i8_tile64 = [&](const void* cache, int kv_off, int tile, uint4 (&raw)[4],
                                       uint16_t (&sc)[4]) {
                const auto* const ptr = static_cast<const uint8_t*>(cache);
                const int r0 = tid >> 4;
                const int c = tid & 15;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t qm_dummy = 0u;
                    const int tok = resolve_row(tile, r0 + p * 16, qm_dummy);
                    if (tok >= 0) {
                        const int ptok =
                            HasResTable ? tok : gqa_map_tok(block_table, max_pages, tok);
                        const std::size_t tok_h =
                            static_cast<std::size_t>(ptok) * cache_kv_heads + cache_g;
                        raw[p] =
                            __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                        sc[p] = __ldg(a_ptr + tok_h * (2 * k_gqa_i8_groups) + kv_off + (c >> 1));
                    } else {
                        raw[p] = make_uint4(0u, 0u, 0u, 0u);
                        sc[p] = 0u;
                    }
                }
            };
            auto store_i8_tile64 = [&](uint16_t* dst, const uint4 (&raw)[4], const uint16_t (&sc)[4]) {
                const int r0 = tid >> 4;
                const int c = tid & 15;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    store_swizzled_i8x16_as_bf16(dst, r0 + p * 16, c, raw[p], sc[p]);
                }
            };

            if (total_tiles > 0) {
                uint4 rk[4];
                uint16_t sk[4];
                fetch_i8_tile64(k_cache, 0, 0, rk, sk);
                store_i8_tile64(s_k, rk, sk);
            }

#pragma unroll 1
            for (int tile = 0; tile < total_tiles; ++tile) {
                __syncthreads();

                uint4 rv[4];
                uint16_t sv[4];
                fetch_i8_tile64(v_cache, k_gqa_i8_groups, tile, rv, sv);

                uint32_t rmask[4];
                uint32_t pb0[4] = {};
                uint32_t pb1[4] = {};
                const bool active = build_row_masks(tile, rmask);
                if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

                store_i8_tile64(s_v, rv, sv);
                __syncthreads();

                uint4 rk[4];
                uint16_t sk[4];
                const bool has_next = (tile + 1 < total_tiles);
                if (has_next) fetch_i8_tile64(k_cache, 0, tile + 1, rk, sk);
                if (active) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (rmask[sub] != 0u) compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                    }
                }
                if (has_next) store_i8_tile64(s_k, rk, sk);
            }
        } else {
            auto stage_seal_tile64 = [&](uint16_t* dst, bool is_v, int tile) {
                int cached_bi = -1;
                float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int row_base = warp * 8;
                const int seal_g = kv_head_offset + cache_g;
                for (int r = 0; r < 8; ++r) {
                    uint32_t qm_dummy = 0u;
                    const int tok = resolve_row(tile, row_base + r, qm_dummy);
                    if (tok >= 0) {
                        if constexpr (HasSealCache) {
                            const int slot = blk_to_slot[tok >> cr_shift];
                            if (slot >= 0) {
                                const int ctok = (slot << cr_shift) | (tok & cr_mask);
                                const uint16_t* const src =
                                    (is_v ? v_unpacked : k_unpacked) +
                                    static_cast<std::size_t>(ctok) * k_gqa_d + lane * 8;
                                cp_async16(dst + swizzle_chunk<k_pf_dch>(row_base + r, lane), src,
                                           16);
                                continue;
                            }
                        }
                        if (is_v) {
                            load_seal_single_to_smem<Tag, true>(dst, row_base + r, v_cache, aux_cache,
                                                                v_sink, v_win, kv_heads, seal_g,
                                                                tok, boundary, s_lut, lane, cached_bi,
                                                                mu0, mu1, block_table, max_pages);
                        } else {
                            load_seal_single_to_smem<Tag, false>(dst, row_base + r, k_cache, aux_cache,
                                                                 k_sink, k_win, kv_heads, seal_g,
                                                                 tok, boundary, s_lut, lane, cached_bi,
                                                                 mu0, mu1, block_table, max_pages);
                        }
                    } else {
                        if constexpr (HasSealCache) {
                            cp_async16(dst + swizzle_chunk<k_pf_dch>(row_base + r, lane),
                                       is_v ? v_unpacked : k_unpacked, 0);
                        } else {
                            gqa_tc_store_zero_row(dst, row_base + r, lane);
                        }
                    }
                }
                if constexpr (HasSealCache) cp_async_commit();
            };

            if constexpr (HasSealCache) {
                if (total_tiles > 0) stage_seal_tile64(s_k, false, 0);

#pragma unroll 1
                for (int tile = 0; tile < total_tiles; ++tile) {
                    const bool has_next = (tile + 1 < total_tiles);
                    cp_async_wait<0>();
                    __syncthreads();

                    stage_seal_tile64(s_v, true, tile);

                    uint32_t rmask[4];
                    uint32_t pb0[4] = {};
                    uint32_t pb1[4] = {};
                    const bool active = build_row_masks(tile, rmask);
                    if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

                    cp_async_wait<0>();
                    __syncthreads();

                    if (has_next) stage_seal_tile64(s_k, false, tile + 1);
                    if (active) {
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (rmask[sub] != 0u) {
                                compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                            }
                        }
                    }
                }
            } else {
                if (total_tiles > 0) stage_seal_tile64(s_k, false, 0);

#pragma unroll 1
                for (int tile = 0; tile < total_tiles; ++tile) {
                    __syncthreads();

                    uint32_t rmask[4];
                    uint32_t pb0[4] = {};
                    uint32_t pb1[4] = {};
                    const bool active = build_row_masks(tile, rmask);
                    if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

                    stage_seal_tile64(s_v, true, tile);
                    __syncthreads();

                    if (active) {
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (rmask[sub] != 0u) {
                                compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                            }
                        }
                    }
                    if (tile + 1 < total_tiles) stage_seal_tile64(s_k, false, tile + 1);
                }
            }
        }
        __syncthreads();
    }

    if (warp >= n_q) return;

    const int g = kv_head_offset + cache_g;
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    const int qi = qi_base + warp;
    float* const s_out_w = reinterpret_cast<float*>(s_k) + warp * 2 * k_gqa_d;
#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        if (t4 == pair) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                s_out_w[dt * 16 + gid] = o[dt][0];
                s_out_w[dt * 16 + gid + 8] = o[dt][2];
                s_out_w[k_gqa_d + dt * 16 + gid] = o[dt][1];
                s_out_w[k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
            }
        }
        __syncwarp();
        const float l_pair[2] = {__shfl_sync(0xFFFFFFFFu, l0, pair),
                                 __shfl_sync(0xFFFFFFFFu, l1, pair)};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = qg * 8 + r;
            if (q_local >= gqa) continue;
            const float inv_l = l_pair[sub] > 0.0f ? __fdividef(1.0f, l_pair[sub]) : 0.0f;
            const float* const pw = s_out_w + sub * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int hq = g * gqa + q_local;
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
                       static_cast<std::size_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        }
        __syncwarp();
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal>
void run_gqa_prefill_sparse_impl(const GqaPrefill& args, int dense_tokens, int sparse_tokens,
                                 int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                                 cudaStream_t stream) {
    const int q_groups = (args.shape.gqa() + 7) / 8;
    if (can_group_sparse_u8(args, kv_len)) {
        if constexpr (Tag::k_kind == GqaKvKind::fp8 && !RotateQOut) {
            const int cc = args.cc > 0 ? args.cc : gqa_device_cc();
#ifdef SEPPIA_HAS_SM120A
            if (gpu::has_sm120a_image(cc)) {
                launch_gqa_prefill_sparse_grouped_u8_fp8tc_120a(
                    args, dense_tokens, sparse_tokens, kv_len, gate_hs, gate_rs, scale_log2e,
                    stream);
                return;
            }
#endif
            if (cc >= 89) {
                fp8tc::launch_fp8tc_impl(args, dense_tokens, sparse_tokens, kv_len, gate_hs,
                                         gate_rs, scale_log2e, stream);
                return;
            }
        }
        if constexpr (Tag::k_kind == GqaKvKind::int8 && !RotateQOut) {
            const int cc = args.cc > 0 ? args.cc : gqa_device_cc();
            if (cc >= 80 && can_group_sparse_u8_i8(args, kv_len)) {
                i8tc::launch_i8tc_impl(args, dense_tokens, sparse_tokens, kv_len, gate_hs, gate_rs,
                                       scale_log2e, stream);
                return;
            }
            if (cc >= 80) {
                perf::state().note(
                    "gqa_i8tc_fallback",
                    "gqa_prefill_sparse int8 fell back to BF16-dequant u8 (unsupported shape or "
                    "block limit exceeded)");
            }
        }
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaSparseGroupedU8Smem<Tag::k_is_seal>::k_bytes);
        const dim3 grid(static_cast<unsigned>((sparse_tokens + k_pf_u8_nw - 1) / k_pf_u8_nw),
                        static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(q_groups));
        if constexpr (!Tag::k_is_seal && !RotateQOut) {
            if (args.res_table != nullptr) {
                set_dynamic_smem_once(
                    gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, RotateQOut, true>, k_smem, true);
                gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, RotateQOut, true>
                    <<<grid, k_pf_u8_nt, k_smem, stream>>>(
                        static_cast<const uint16_t*>(args.q),
                        static_cast<const uint16_t*>(args.gate), gate_hs, gate_rs, args.k_cache,
                        args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                        args.v_win, args.shape.q_heads, args.shape.kv_heads, args.shape.kv_heads,
                        dense_tokens, args.pos0, args.tokens, kv_len, args.selected_blocks,
                        args.top_blocks, args.compress_ratio, scale_log2e,
                        static_cast<uint16_t*>(args.out), 0, args.block_table, args.max_pages,
                        args.res_table, args.res_table_pages);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        set_dynamic_smem_once(gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, RotateQOut, false>,
                              k_smem, true);
        gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, RotateQOut, false>
            <<<grid, k_pf_u8_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads,
                args.shape.kv_heads, dense_tokens, args.pos0, args.tokens, kv_len,
                args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
                static_cast<uint16_t*>(args.out), 0, args.block_table, args.max_pages, nullptr, 0);
        CUDA_CHECK(cudaGetLastError());
    } else if (can_group_sparse(args)) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaSparseGroupedSmem<Tag::k_is_seal>::k_bytes);
        const dim3 grid(static_cast<unsigned>((sparse_tokens + 3) / 4),
                        static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(q_groups));
        if constexpr (!Tag::k_is_seal && !RotateQOut) {
            if (args.res_table != nullptr) {
                set_dynamic_smem_once(gqa_prefill_sparse_grouped_tc_kernel<Tag, RotateQOut, true>,
                                      k_smem, true);
                gqa_prefill_sparse_grouped_tc_kernel<Tag, RotateQOut, true>
                    <<<grid, k_pf_nt, k_smem, stream>>>(
                        static_cast<const uint16_t*>(args.q),
                        static_cast<const uint16_t*>(args.gate), gate_hs, gate_rs, args.k_cache,
                        args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                        args.v_win, args.shape.q_heads, args.shape.kv_heads, args.shape.kv_heads,
                        dense_tokens, args.pos0, args.pos_dev, args.tokens, kv_len,
                        args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
                        static_cast<uint16_t*>(args.out), 0, args.block_table, args.max_pages,
                        args.res_table, args.res_table_pages);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        set_dynamic_smem_once(gqa_prefill_sparse_grouped_tc_kernel<Tag, RotateQOut, false>, k_smem,
                              true);
        gqa_prefill_sparse_grouped_tc_kernel<Tag, RotateQOut, false>
            <<<grid, k_pf_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads,
                args.shape.kv_heads, dense_tokens, args.pos0, args.pos_dev, args.tokens, kv_len,
                args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
                static_cast<uint16_t*>(args.out), 0, args.block_table, args.max_pages, nullptr, 0);
        CUDA_CHECK(cudaGetLastError());
    } else {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaSparseSmem<Tag::k_is_seal>::k_bytes);
        const dim3 grid(static_cast<unsigned>(sparse_tokens),
                        static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(q_groups));
        if constexpr (!Tag::k_is_seal && !RotateQOut) {
            if (args.res_table != nullptr) {
                set_dynamic_smem_once(gqa_prefill_sparse_tc_kernel<Tag, RotateQOut, true>, k_smem,
                                      true);
                gqa_prefill_sparse_tc_kernel<Tag, RotateQOut, true>
                    <<<grid, k_pf_nt, k_smem, stream>>>(
                        static_cast<const uint16_t*>(args.q),
                        static_cast<const uint16_t*>(args.gate), gate_hs, gate_rs, args.k_cache,
                        args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                        args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
                        args.pos0, args.pos_dev, args.tokens, kv_len, args.selected_blocks,
                        args.top_blocks, args.compress_ratio, scale_log2e,
                        static_cast<uint16_t*>(args.out), nullptr, nullptr, nullptr, 0,
                        args.block_table, args.max_pages, args.res_table, args.res_table_pages);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        set_dynamic_smem_once(gqa_prefill_sparse_tc_kernel<Tag, RotateQOut, false>, k_smem, true);
        gqa_prefill_sparse_tc_kernel<Tag, RotateQOut, false><<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, args.pos_dev, args.tokens, kv_len, args.selected_blocks, args.top_blocks,
            args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out), nullptr, nullptr,
            nullptr, 0, args.block_table, args.max_pages, nullptr, 0);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

void launch_gqa_prefill_sparse(const GqaPrefill& args, bool rotate_q_out, int dense_tokens,
                               int sparse_tokens, int kv_len, int gate_hs, int gate_rs,
                               float scale_log2e, cudaStream_t stream) {
    if (args.res_table != nullptr) {
        SEPPIA_CHECK(!kv::is_sealed(args.format) && !rotate_q_out && args.res_table_pages > 0,
                     "gqa_prefill_sparse: res_table requires unsealed format and positive "
                     "res_table_pages");
    }
    if (rotate_q_out && args.format == kv::Format::bf16) {
        run_gqa_prefill_sparse_impl<GqaFmtTag<GqaKvKind::bf16>, true>(
            args, dense_tokens, sparse_tokens, kv_len, gate_hs, gate_rs, scale_log2e, stream);
        return;
    }
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_prefill_sparse_impl<decltype(tag)>(args, dense_tokens, sparse_tokens, kv_len,
                                                   gate_hs, gate_rs, scale_log2e, stream);
    });
}

void launch_gqa_prefill_sparse_grouped_bf16_rot(const GqaPrefill& args, const uint16_t* k_bf16,
                                                const uint16_t* v_bf16, int out_kv_heads,
                                                int kv_len, int gate_hs, int gate_rs,
                                                float scale_log2e, int g_offset,
                                                cudaStream_t stream) {
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const bool use_u8 = can_group_sparse_u8(args, kv_len) && args.tokens >= k_pf_u8_nw;
    if (use_u8) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaSparseGroupedU8Smem<false>::k_bytes);
        set_dynamic_smem_once(
            gqa_prefill_sparse_grouped_u8_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, true>, k_smem,
            true);
        const dim3 sgrid(static_cast<unsigned>((args.tokens + k_pf_u8_nw - 1) / k_pf_u8_nw),
                         static_cast<unsigned>(out_kv_heads), static_cast<unsigned>(q_groups));
        gqa_prefill_sparse_grouped_u8_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, true, false>
            <<<sgrid, k_pf_u8_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr, nullptr,
                args.shape.q_heads, args.shape.kv_heads, out_kv_heads, 0, args.pos0, args.tokens,
                kv_len, args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
                static_cast<uint16_t*>(args.out), g_offset, nullptr, 0, nullptr, 0);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr std::size_t k_smem =
        static_cast<std::size_t>(GqaSparseGroupedSmem<false>::k_bytes);
    set_dynamic_smem_once(
        gqa_prefill_sparse_grouped_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, true>, k_smem, true);
    const dim3 sgrid(static_cast<unsigned>((args.tokens + 3) / 4),
                     static_cast<unsigned>(out_kv_heads), static_cast<unsigned>(q_groups));
    gqa_prefill_sparse_grouped_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, true, false>
        <<<sgrid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr, nullptr,
            args.shape.q_heads, args.shape.kv_heads, out_kv_heads, 0, args.pos0, nullptr,
            args.tokens, kv_len, args.selected_blocks, args.top_blocks, args.compress_ratio,
            scale_log2e, static_cast<uint16_t*>(args.out), g_offset, nullptr, 0, nullptr, 0);
    CUDA_CHECK(cudaGetLastError());
}

void launch_gqa_prefill_sparse_grouped_u8_seal_cached(const GqaPrefill& args, int kv_len,
                                                      int gate_hs, int gate_rs, float scale_log2e,
                                                      const uint16_t* d_k_bf16,
                                                      const uint16_t* d_v_bf16,
                                                      const int32_t* d_blk_to_slot, int g_offset,
                                                      cudaStream_t stream) {
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const dim3 sgrid(static_cast<unsigned>((args.tokens + k_pf_u8_nw - 1) / k_pf_u8_nw), 1u,
                     static_cast<unsigned>(q_groups));
    dispatch_gqa_format(args.format, [&](auto tag) {
        using Tag = decltype(tag);
        if constexpr (Tag::k_is_seal) {
            constexpr std::size_t k_smem =
                static_cast<std::size_t>(GqaSparseGroupedU8Smem<true>::k_bytes);
            set_dynamic_smem_once(
                gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, true, false, true>, k_smem, true);
            gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, true, false, true>
                <<<sgrid, k_pf_u8_nt, k_smem, stream>>>(
                    static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                    gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                    args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, 1,
                    0, args.pos0, args.tokens, kv_len, args.selected_blocks, args.top_blocks,
                    args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out), g_offset,
                    args.block_table, args.max_pages, nullptr, 0, d_k_bf16, d_v_bf16,
                    d_blk_to_slot);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

void launch_gqa_prefill_sparse_seal_cached(const GqaPrefill& args, int qi_offset, int qb_n,
                                           int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                                           const uint16_t* d_k_bf16, const uint16_t* d_v_bf16,
                                           const int32_t* d_remap, int g_offset,
                                           cudaStream_t stream) {
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const dim3 sgrid(static_cast<unsigned>(qb_n), 1u, static_cast<unsigned>(q_groups));
    dispatch_gqa_format(args.format, [&](auto tag) {
        using Tag = decltype(tag);
        if constexpr (Tag::k_is_seal) {
            constexpr std::size_t k_smem =
                static_cast<std::size_t>(GqaSparseSmem<Tag::k_is_seal>::k_bytes);
            set_dynamic_smem_once(gqa_prefill_sparse_tc_kernel<Tag, true>, k_smem, true);
            gqa_prefill_sparse_tc_kernel<Tag, true, false><<<sgrid, k_pf_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads,
                qi_offset, args.pos0, nullptr, args.tokens, kv_len, args.selected_blocks,
                args.top_blocks, args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out),
                d_k_bf16, d_v_bf16, d_remap, g_offset, args.block_table, args.max_pages, nullptr,
                0);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

}  // namespace seppia::kernels::attn::detail
