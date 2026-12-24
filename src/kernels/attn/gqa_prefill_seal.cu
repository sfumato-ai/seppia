#include "kernels/attn/gqa_prefill_device.cuh"

#include "core/perf.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_unpack_nw = 4;
constexpr int k_unpack_nt = k_unpack_nw * 32;

template <class Tag, int HeadDim>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_to_bf16_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                           const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                           const void* __restrict__ v_sink, const void* __restrict__ k_win,
                           const void* __restrict__ v_win, int kv_heads, int tok_start,
                           int strip_len, int kv_len, int boundary,
                           const int32_t* __restrict__ block_table, int max_pages,
                           uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    constexpr int k_halves = HeadDim / 128;
    __shared__ float s_mu[2][128];
    __shared__ uint16_t s_lut[k_seal_lut_entries];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int idx = static_cast<int>(blockIdx.x);
    const int h = idx % k_halves;
    const int tmp = idx / k_halves;
    const int g = tmp % kv_heads;
    const int bi = (tok_start / k_seal_blk) + (tmp / kv_heads);
    const int t0 = bi * k_seal_blk;
    const int end_tok = min(tok_start + strip_len, kv_len);
    if (t0 >= end_tok) return;

    if (t0 < k_seal_sink) {
        const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * HeadDim + h * 128;
        const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * HeadDim + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= end_tok) break;
            const std::size_t dst_off =
                (static_cast<std::size_t>(t - tok_start) * kv_heads + g) * HeadDim + h * 128 +
                4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(ks + static_cast<std::size_t>(t) * HeadDim + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(vs + static_cast<std::size_t>(t) * HeadDim + 4 * lane));
        }
        return;
    }

    if (t0 >= boundary) {
        const auto* const kw = static_cast<const uint16_t*>(k_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * HeadDim + h * 128;
        const auto* const vw = static_cast<const uint16_t*>(v_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * HeadDim + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= end_tok) break;
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            const std::size_t dst_off =
                (static_cast<std::size_t>(t - tok_start) * kv_heads + g) * HeadDim + h * 128 +
                4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(kw + rslot * HeadDim + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(vw + rslot * HeadDim + 4 * lane));
        }
        return;
    }

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const int phys_bi = gqa_map_block(block_table, max_pages, bi);
    const std::size_t hb = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_halves + h;
    const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
    const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
    const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;

    if (warp < 2) {
        float mu[4];
        decode_seal_half_aux(a_blk, warp, lane, mu);
        *reinterpret_cast<float4*>(&s_mu[warp][4 * lane]) =
            make_float4(mu[0], mu[1], mu[2], mu[3]);
    }
    fill_seal_lut(s_lut, tid, k_unpack_nt);
    __syncthreads();

    const float4 mk4 = *reinterpret_cast<const float4*>(&s_mu[0][4 * lane]);
    const float4 mv4 = *reinterpret_cast<const float4*>(&s_mu[1][4 * lane]);
    const float muk[4] = {mk4.x, mk4.y, mk4.z, mk4.w};
    const float muv[4] = {mv4.x, mv4.y, mv4.z, mv4.w};

    for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
        const int t = t0 + slot;
        if (t >= end_tok) break;
        float xk[4], xv[4];
        decode_seal_half_lut<Tag::k_bk>(k_blk, slot, s_lut, lane, muk, xk);
        decode_seal_half_lut<Tag::k_bv>(v_blk, slot, s_lut, lane, muv, xv);
        const std::size_t dst_off =
            (static_cast<std::size_t>(t - tok_start) * kv_heads + g) * HeadDim + h * 128 +
            4 * lane;
        store_bf16x4(k_out + dst_off, xk);
        store_bf16x4(v_out + dst_off, xv);
    }
}

template <class Tag, int HeadDim>
void run_seal_unpack_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                             float scale_log2e, void* scratch, cudaStream_t stream) {
    constexpr int k_halves = HeadDim / 128;
    const std::size_t half_elems =
        static_cast<std::size_t>(kv_len) * static_cast<std::size_t>(args.shape.kv_heads) * HeadDim;
    auto* const k_bf16 = static_cast<uint16_t*>(scratch);
    auto* const v_bf16 = k_bf16 + half_elems;
    const int n_blocks = (kv_len + k_seal_blk - 1) / k_seal_blk;
    const unsigned grid =
        static_cast<unsigned>(n_blocks * args.shape.kv_heads * k_halves);
    const int boundary = kv::seal_boundary(kv_len);
    seal_unpack_to_bf16_kernel<Tag, HeadDim><<<grid, k_unpack_nt, 0, stream>>>(
        args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
        args.v_win, args.shape.kv_heads, 0, kv_len, kv_len, boundary, args.block_table,
        args.max_pages, k_bf16, v_bf16);
    CUDA_CHECK(cudaGetLastError());

    GqaPrefill bf16_args = args;
    bf16_args.format = kv::Format::bf16;
    bf16_args.k_cache = k_bf16;
    bf16_args.v_cache = v_bf16;
    bf16_args.block_table = nullptr;
    bf16_args.max_pages = 0;
    launch_gqa_prefill_bf16_rot(bf16_args, kv_len, gate_hs, gate_rs, scale_log2e, stream);
}

template <class Tag, int HeadDim>
bool run_seal_dense_strip_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                  float scale_log2e, void* scratch, std::size_t scratch_bytes,
                                  cudaStream_t stream) {
    constexpr int k_halves = HeadDim / 128;
    constexpr int k_min_strip_tokens = 1024;
    auto align256 = [](std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255}; };

    const std::size_t kv_bytes_per_tok =
        std::size_t{2} * static_cast<std::size_t>(args.shape.kv_heads) * HeadDim * sizeof(uint16_t);
    const std::size_t po_bytes_per_q =
        static_cast<std::size_t>(args.shape.q_heads) * HeadDim * sizeof(float);
    const std::size_t pml_bytes_per_q =
        static_cast<std::size_t>(args.shape.q_heads) * sizeof(float2);
    const std::size_t partial_per_q = po_bytes_per_q + pml_bytes_per_q;

    const std::size_t full_q_partial =
        align256(static_cast<std::size_t>(args.tokens) * po_bytes_per_q) +
        align256(static_cast<std::size_t>(args.tokens) * pml_bytes_per_q);

    int q_chunk = 0;
    int strip_tokens = 0;
    if (scratch_bytes >= full_q_partial + static_cast<std::size_t>(4096) * kv_bytes_per_tok + 256u) {
        q_chunk = args.tokens;
        const std::size_t kv_avail = scratch_bytes - full_q_partial - 256u;
        strip_tokens = std::min(k_gqa_prefill_unpack_max_kv,
                                static_cast<int>(kv_avail / kv_bytes_per_tok) & ~31);
    } else {
        const std::size_t target_kv = std::min(
            static_cast<std::size_t>(k_gqa_prefill_unpack_max_kv) * kv_bytes_per_tok,
            scratch_bytes / 2u);
        strip_tokens = static_cast<int>(target_kv / kv_bytes_per_tok) & ~31;
        if (strip_tokens < k_min_strip_tokens) return false;
        const std::size_t kv_bytes = align256(static_cast<std::size_t>(strip_tokens) * kv_bytes_per_tok);
        if (scratch_bytes <= kv_bytes + 512u) return false;
        const std::size_t rem = scratch_bytes - kv_bytes - 512u;
        q_chunk = std::min(args.tokens, static_cast<int>(rem / partial_per_q));
        if (q_chunk <= 0) return false;
    }
    if (strip_tokens < k_min_strip_tokens) return false;

    const std::size_t kv_half_elems =
        static_cast<std::size_t>(strip_tokens) * static_cast<std::size_t>(args.shape.kv_heads) *
        HeadDim;
    const std::size_t kv_bytes = align256(kv_half_elems * 2u * sizeof(uint16_t));
    const std::size_t po_bytes = align256(static_cast<std::size_t>(q_chunk) * po_bytes_per_q);
    auto* const base = static_cast<char*>(scratch);
    auto* const k_bf16 = reinterpret_cast<uint16_t*>(base);
    auto* const v_bf16 = k_bf16 + kv_half_elems;
    auto* const partial_o = reinterpret_cast<float*>(base + kv_bytes);
    auto* const partial_ml = reinterpret_cast<float2*>(base + kv_bytes + po_bytes);
    const int boundary = kv::seal_boundary(kv_len);

    for (int q_off = 0; q_off < args.tokens; q_off += q_chunk) {
        const int q_n = std::min(q_chunk, args.tokens - q_off);
        const int q_pos0 = args.pos0 + q_off;
        const int q_max_kv = std::min(q_pos0 + q_n, kv_len);
        const int q_min_kv =
            (args.window > 0 && q_pos0 - args.window + 1 > 0)
                ? ((q_pos0 - args.window + 1) & ~31)
                : 0;

        GqaPrefill sub = args;
        sub.format = kv::Format::bf16;
        sub.q = static_cast<const uint16_t*>(args.q) +
                static_cast<std::size_t>(q_off) * args.shape.q_heads * HeadDim;
        sub.gate = args.gate != nullptr
                       ? (static_cast<const uint16_t*>(args.gate) +
                          static_cast<std::size_t>(q_off) * gate_rs)
                       : nullptr;
        sub.out = static_cast<uint16_t*>(args.out) +
                  static_cast<std::size_t>(q_off) * args.shape.q_heads * HeadDim;
        sub.k_cache = k_bf16;
        sub.v_cache = v_bf16;
        sub.block_table = nullptr;
        sub.max_pages = 0;
        sub.tokens = q_n;
        sub.pos0 = q_pos0;

        for (int s0 = q_min_kv; s0 < q_max_kv; s0 += strip_tokens) {
            const int s_len = std::min(strip_tokens, q_max_kv - s0);
            const bool is_first = (s0 == q_min_kv);
            const bool is_last = (s0 + s_len >= q_max_kv);
            const int n_blocks = (s_len + k_seal_blk - 1) / k_seal_blk;
            const unsigned grid =
                static_cast<unsigned>(n_blocks * args.shape.kv_heads * k_halves);
            seal_unpack_to_bf16_kernel<Tag, HeadDim><<<grid, k_unpack_nt, 0, stream>>>(
                args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                args.v_win, args.shape.kv_heads, s0, s_len, kv_len, boundary, args.block_table,
                args.max_pages, k_bf16, v_bf16);
            CUDA_CHECK(cudaGetLastError());

            launch_gqa_prefill_bf16_rot_strip(sub, kv_len, gate_hs, gate_rs, scale_log2e, s0,
                                              s_len, is_first, is_last, partial_o, partial_ml,
                                              stream);
        }
    }
    return true;
}

__global__ void __launch_bounds__(256)
seal_sparse_init_tail_kernel(int tail_b0, int n_tail, int32_t* __restrict__ blk_to_slot,
                             int32_t* __restrict__ slot_to_blk, uint32_t* __restrict__ slot_count) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx == 0) *slot_count = static_cast<uint32_t>(n_tail);
    if (idx < n_tail) {
        const int blk = tail_b0 + idx;
        blk_to_slot[blk] = idx;
        slot_to_blk[idx] = blk;
    }
}

__global__ void __launch_bounds__(256)
seal_sparse_collect_kernel(const int32_t* __restrict__ selected_blocks, int n_entries, int tail_b0,
                           int tail_b1, int n_qsa_blocks, int max_slots,
                           int32_t* __restrict__ blk_to_slot, int32_t* __restrict__ slot_to_blk,
                           uint32_t* __restrict__ slot_count) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n_tail = tail_b1 > tail_b0 ? (tail_b1 - tail_b0) : 0;
    int blk = -1;
    if (idx < n_entries) {
        blk = selected_blocks[idx];
    } else if (idx < n_entries + n_tail) {
        blk = tail_b0 + (idx - n_entries);
    } else {
        return;
    }
    if (blk < 0 || blk >= n_qsa_blocks) return;
    if (atomicCAS(blk_to_slot + blk, -1, -2) == -1) {
        const uint32_t slot = atomicAdd(slot_count, 1u);
        if (slot < static_cast<uint32_t>(max_slots)) {
            blk_to_slot[blk] = static_cast<int32_t>(slot);
            slot_to_blk[slot] = blk;
        } else {
            blk_to_slot[blk] = -3;
        }
    }
}

__global__ void __launch_bounds__(256)
seal_sparse_remap_kernel(const int32_t* __restrict__ selected_blocks, int n_entries,
                         int n_qsa_blocks, const int32_t* __restrict__ blk_to_slot,
                         int32_t* __restrict__ remapped_blocks) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int blk = selected_blocks[idx];
    if (blk < 0 || blk >= n_qsa_blocks) {
        remapped_blocks[idx] = -1;
        return;
    }
    const int slot = blk_to_slot[blk];
    remapped_blocks[idx] = slot >= 0 ? slot : -(blk + 2);
}

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_sparse_slots_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                                const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                                const void* __restrict__ v_sink, const void* __restrict__ k_win,
                                const void* __restrict__ v_win, int kv_heads, int g_base,
                                int out_kv_heads, int kv_len, int boundary, int compress_ratio,
                                int max_slots, bool is_block_indexed,
                                const int32_t* __restrict__ slot_to_blk,
                                const uint32_t* __restrict__ slot_count,
                                const int32_t* __restrict__ block_table, int max_pages,
                                uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    __shared__ uint16_t s_lut[k_seal_lut_entries];
    const uint32_t raw_cnt = *slot_count;
    const uint32_t valid_slots =
        raw_cnt < static_cast<uint32_t>(max_slots) ? raw_cnt : static_cast<uint32_t>(max_slots);
    const int slot_base = static_cast<int>(blockIdx.x) * 4;
    if (static_cast<uint32_t>(slot_base) >= valid_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y);
    const int out_g = static_cast<int>(blockIdx.z);
    const int g = g_base + out_g;
    fill_seal_lut(s_lut, tid, k_unpack_nt);
    __syncthreads();

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                           static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
    const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                           static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
    const auto* const kw = static_cast<const uint16_t*>(k_win) +
                           static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
    const auto* const vw = static_cast<const uint16_t*>(v_win) +
                           static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;

    const int slot = slot_base + warp;
    if (static_cast<uint32_t>(slot) >= valid_slots) return;
    const int blk = slot_to_blk[slot];
    const int t0 = blk * compress_ratio;
    if (t0 >= kv_len) return;
    const int dst_t0 = is_block_indexed ? t0 : slot * compress_ratio;

    int cached_bi = -1;
    float muk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float muv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sub = 0; sub < compress_ratio; ++sub) {
        const int t = t0 + sub;
        if (t >= kv_len) break;
        const std::size_t dst_off =
            (static_cast<std::size_t>(dst_t0 + sub) * out_kv_heads + out_g) * k_gqa_d +
            h * 128 + 4 * lane;
        if (t < k_seal_sink) {
            *reinterpret_cast<uint2*>(k_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(ks + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(vs + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
        } else if (t >= boundary) {
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            *reinterpret_cast<uint2*>(k_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(kw + rslot * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(vw + rslot * k_gqa_d + 4 * lane));
        } else {
            const int bi = t >> 4;
            const int phys_bi = gqa_map_block(block_table, max_pages, bi);
            const int s_in = t & 15;
            const std::size_t hb = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves + h;
            const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
            const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
            const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;
            if (bi != cached_bi) {
                decode_seal_half_aux(a_blk, 0, lane, muk);
                decode_seal_half_aux(a_blk, 1, lane, muv);
                cached_bi = bi;
            }
            float xk[4], xv[4];
            decode_seal_half_lut<Tag::k_bk>(k_blk, s_in, s_lut, lane, muk, xk);
            decode_seal_half_lut<Tag::k_bv>(v_blk, s_in, s_lut, lane, muv, xv);
            store_bf16x4(k_out + dst_off, xk);
            store_bf16x4(v_out + dst_off, xv);
        }
    }
}

struct SealSparseLayout {
    static constexpr std::size_t k_count_bytes = 256u;
    int n_qsa_blocks = 0;
    std::size_t b2s_bytes = 0;
    std::size_t full_s2b_bytes = 0;
    std::size_t kv_per_slot_1h_bytes = 0;
    std::size_t need_1h_bytes = 0;
    std::size_t need_all_h_bytes = 0;

    static constexpr std::size_t align256(std::size_t v) noexcept {
        return (v + 255u) & ~std::size_t{255};
    }

    static SealSparseLayout plan(const GqaPrefill& args, int kv_len) noexcept {
        SealSparseLayout l{};
        l.n_qsa_blocks = (kv_len + args.compress_ratio - 1) / args.compress_ratio;
        l.b2s_bytes = align256(static_cast<std::size_t>(l.n_qsa_blocks) * sizeof(int32_t));
        l.full_s2b_bytes = l.b2s_bytes;
        l.kv_per_slot_1h_bytes = std::size_t{2} * static_cast<std::size_t>(args.compress_ratio) *
                                 k_gqa_d * sizeof(uint16_t);
        const std::size_t full_meta_bytes = k_count_bytes + l.b2s_bytes + l.full_s2b_bytes + 256u;
        l.need_1h_bytes =
            full_meta_bytes + static_cast<std::size_t>(l.n_qsa_blocks) * l.kv_per_slot_1h_bytes;
        l.need_all_h_bytes = full_meta_bytes + static_cast<std::size_t>(l.n_qsa_blocks) *
                                                   static_cast<std::size_t>(args.shape.kv_heads) *
                                                   l.kv_per_slot_1h_bytes;
        return l;
    }
};

struct CompactedGroupPlan {
    int qb_n = 0;
    int out_kv_heads = 0;
    int max_slots = 0;
    std::size_t remap_bytes = 0;
    std::size_t s2b_bytes = 0;
};

CompactedGroupPlan plan_compacted_group(const GqaPrefill& args, const SealSparseLayout& l,
                                        std::size_t scratch_bytes) noexcept {
    auto try_heads = [&](int out_kv_heads) -> CompactedGroupPlan {
        const std::size_t fixed = SealSparseLayout::k_count_bytes + l.b2s_bytes + 512u;
        if (scratch_bytes <= fixed) return {};
        const std::size_t per_slot =
            static_cast<std::size_t>(out_kv_heads) * l.kv_per_slot_1h_bytes + sizeof(int32_t);
        const std::size_t per_query =
            static_cast<std::size_t>(args.top_blocks) * (per_slot + sizeof(int32_t));
        if (per_query == 0) return {};

        auto fits = [&](int qb, CompactedGroupPlan& out) -> bool {
            if (qb <= 0) return false;
            const int n_tail_max = (qb + args.compress_ratio - 1) / args.compress_ratio + 2;
            const int slots = std::min(l.n_qsa_blocks, qb * args.top_blocks + n_tail_max);
            const std::size_t remap_b = SealSparseLayout::align256(
                static_cast<std::size_t>(qb) * static_cast<std::size_t>(args.top_blocks) *
                sizeof(int32_t));
            const std::size_t s2b_b =
                SealSparseLayout::align256(static_cast<std::size_t>(slots) * sizeof(int32_t));
            const std::size_t kv_b = static_cast<std::size_t>(slots) *
                                     static_cast<std::size_t>(out_kv_heads) *
                                     l.kv_per_slot_1h_bytes;
            const std::size_t need =
                SealSparseLayout::k_count_bytes + l.b2s_bytes + remap_b + s2b_b + kv_b;
            if (need > scratch_bytes) return false;
            out = {qb, out_kv_heads, slots, remap_b, s2b_b};
            return true;
        };

        int qb = std::min(args.tokens, static_cast<int>((scratch_bytes - fixed) / per_query));
        if (qb > k_pf_u8_nw && qb < args.tokens) qb &= ~(k_pf_u8_nw - 1);
        else if (qb > 4 && qb < args.tokens) qb &= ~3;

        CompactedGroupPlan plan{};
        while (qb > 0) {
            if (fits(qb, plan)) return plan;
            if (qb > k_pf_u8_nw) qb = (qb - 1) & ~(k_pf_u8_nw - 1);
            else if (qb > 4) qb = 4;
            else --qb;
        }
        return {};
    };

    if (args.shape.kv_heads > 1) {
        const CompactedGroupPlan multi = try_heads(args.shape.kv_heads);
        if (multi.qb_n >= std::min(args.tokens, k_pf_u8_nw)) return multi;
    }
    return try_heads(1);
}

template <class Tag>
bool run_seal_sparse_unpack_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                    float scale_log2e, void* scratch, std::size_t scratch_bytes,
                                    cudaStream_t stream) {
    const SealSparseLayout l = SealSparseLayout::plan(args, kv_len);
    const int n_qsa_blocks = l.n_qsa_blocks;
    const int boundary = kv::seal_boundary(kv_len);

    if (can_group_sparse(args) && scratch_bytes >= l.need_1h_bytes) {
        const bool all_heads = (scratch_bytes >= l.need_all_h_bytes);
        const int out_kv_heads = all_heads ? args.shape.kv_heads : 1;
        auto* const base = static_cast<char*>(scratch);
        std::size_t off = 0;
        auto* const d_count = reinterpret_cast<uint32_t*>(base + off);
        off += SealSparseLayout::k_count_bytes;
        auto* const d_b2s = reinterpret_cast<int32_t*>(base + off);
        off += l.b2s_bytes;
        auto* const d_s2b = reinterpret_cast<int32_t*>(base + off);
        off += l.full_s2b_bytes;
        const std::size_t half_elems = static_cast<std::size_t>(n_qsa_blocks) *
                                       static_cast<std::size_t>(args.compress_ratio) *
                                       static_cast<std::size_t>(out_kv_heads) * k_gqa_d;
        auto* const d_k_bf16 = reinterpret_cast<uint16_t*>(base + off);
        auto* const d_v_bf16 = d_k_bf16 + half_elems;

        const int n_entries = args.tokens * args.top_blocks;
        const int tail_b0 = args.pos0 / args.compress_ratio;
        const int tail_b1 = n_qsa_blocks;
        const int n_collect = n_entries + std::max(0, tail_b1 - tail_b0);

        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_b2s, 0xFF,
                                   static_cast<std::size_t>(n_qsa_blocks) * sizeof(int32_t),
                                   stream));

        const unsigned cgrid = static_cast<unsigned>((n_collect + 255) / 256);
        seal_sparse_collect_kernel<<<cgrid, 256, 0, stream>>>(args.selected_blocks, n_entries,
                                                              tail_b0, tail_b1, n_qsa_blocks,
                                                              n_qsa_blocks, d_b2s, d_s2b, d_count);
        CUDA_CHECK(cudaGetLastError());

        const int u_slots = std::min(n_collect, n_qsa_blocks);
        const dim3 ugrid(static_cast<unsigned>((u_slots + 3) / 4),
                         static_cast<unsigned>(k_gqa_halves),
                         static_cast<unsigned>(out_kv_heads));

        for (int g = 0; g < args.shape.kv_heads; g += out_kv_heads) {
            seal_unpack_sparse_slots_kernel<Tag><<<ugrid, k_unpack_nt, 0, stream>>>(
                args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                args.v_win, args.shape.kv_heads, g, out_kv_heads, kv_len, boundary,
                args.compress_ratio, n_qsa_blocks, true, d_s2b, d_count, args.block_table,
                args.max_pages, d_k_bf16, d_v_bf16);
            CUDA_CHECK(cudaGetLastError());

            launch_gqa_prefill_sparse_grouped_bf16_rot(args, d_k_bf16, d_v_bf16, out_kv_heads,
                                                       kv_len, gate_hs, gate_rs, scale_log2e, g,
                                                       stream);
        }
        return true;
    }

    if (can_group_sparse(args)) {
        const CompactedGroupPlan plan = plan_compacted_group(args, l, scratch_bytes);
        if (plan.qb_n > 0) {
            auto* const base = static_cast<char*>(scratch);
            std::size_t off = 0;
            auto* const d_count = reinterpret_cast<uint32_t*>(base + off);
            off += SealSparseLayout::k_count_bytes;
            auto* const d_b2s = reinterpret_cast<int32_t*>(base + off);
            off += l.b2s_bytes;
            auto* const d_remap = reinterpret_cast<int32_t*>(base + off);
            off += plan.remap_bytes;
            auto* const d_s2b = reinterpret_cast<int32_t*>(base + off);
            off += plan.s2b_bytes;
            const std::size_t half_elems = static_cast<std::size_t>(plan.max_slots) *
                                           static_cast<std::size_t>(args.compress_ratio) *
                                           static_cast<std::size_t>(plan.out_kv_heads) * k_gqa_d;
            auto* const d_k_bf16 = reinterpret_cast<uint16_t*>(base + off);
            auto* const d_v_bf16 = d_k_bf16 + half_elems;

            for (int qb0 = 0; qb0 < args.tokens; qb0 += plan.qb_n) {
                const int qb_cur = std::min(plan.qb_n, args.tokens - qb0);
                const int n_entries = qb_cur * args.top_blocks;
                const int32_t* const sel_sub =
                    args.selected_blocks + static_cast<std::size_t>(qb0) * args.top_blocks;

                const int min_kv_end = std::min(args.pos0 + qb0 + 1, kv_len);
                const int tail_tok_base = min_kv_end & ~(args.compress_ratio - 1);
                const int tail_b0 = tail_tok_base / args.compress_ratio;
                const int max_kv_end = std::min(args.pos0 + qb0 + qb_cur, kv_len);
                const int tail_b1 = std::min(
                    n_qsa_blocks, (max_kv_end + args.compress_ratio - 1) / args.compress_ratio);
                const int n_tail = std::max(0, tail_b1 - tail_b0);

                CUDA_CHECK(cudaMemsetAsync(d_b2s, 0xFF,
                                           static_cast<std::size_t>(n_qsa_blocks) * sizeof(int32_t),
                                           stream));
                const unsigned tgrid = static_cast<unsigned>(std::max(1, (n_tail + 255) / 256));
                seal_sparse_init_tail_kernel<<<tgrid, 256, 0, stream>>>(tail_b0, n_tail, d_b2s,
                                                                        d_s2b, d_count);
                CUDA_CHECK(cudaGetLastError());

                const unsigned rgrid = static_cast<unsigned>((n_entries + 255) / 256);
                seal_sparse_collect_kernel<<<rgrid, 256, 0, stream>>>(
                    sel_sub, n_entries, 0, 0, n_qsa_blocks, plan.max_slots, d_b2s, d_s2b, d_count);
                CUDA_CHECK(cudaGetLastError());

                seal_sparse_remap_kernel<<<rgrid, 256, 0, stream>>>(
                    sel_sub, n_entries, n_qsa_blocks, d_b2s, d_remap);
                CUDA_CHECK(cudaGetLastError());

                const int u_slots = std::min(n_tail + n_entries, plan.max_slots);
                const dim3 ugrid(static_cast<unsigned>((u_slots + 3) / 4),
                                 static_cast<unsigned>(k_gqa_halves),
                                 static_cast<unsigned>(plan.out_kv_heads));

                GqaPrefill sub = args;
                sub.q = static_cast<const uint16_t*>(args.q) +
                        static_cast<std::size_t>(qb0) * args.shape.q_heads * k_gqa_d;
                sub.gate = args.gate != nullptr
                               ? (static_cast<const uint16_t*>(args.gate) +
                                  static_cast<std::size_t>(qb0) * gate_rs)
                               : nullptr;
                sub.out = static_cast<uint16_t*>(args.out) +
                          static_cast<std::size_t>(qb0) * args.shape.q_heads * k_gqa_d;
                sub.tokens = qb_cur;
                sub.pos0 = args.pos0 + qb0;
                sub.selected_blocks = d_remap;

                for (int g = 0; g < args.shape.kv_heads; g += plan.out_kv_heads) {
                    seal_unpack_sparse_slots_kernel<Tag><<<ugrid, k_unpack_nt, 0, stream>>>(
                        args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
                        args.k_win, args.v_win, args.shape.kv_heads, g, plan.out_kv_heads, kv_len,
                        boundary, args.compress_ratio, plan.max_slots, false, d_s2b, d_count,
                        args.block_table, args.max_pages, d_k_bf16, d_v_bf16);
                    CUDA_CHECK(cudaGetLastError());

                    launch_gqa_prefill_sparse_grouped_bf16_rot(
                        sub, d_k_bf16, d_v_bf16, plan.out_kv_heads, kv_len, gate_hs, gate_rs,
                        scale_log2e, g, stream, tail_tok_base, plan.max_slots);
                }
            }
            return true;
        }
    }

    constexpr int k_q_batch = 512;
    const std::size_t remap_b =
        SealSparseLayout::align256(static_cast<std::size_t>(k_q_batch) * args.top_blocks *
                                   sizeof(int32_t));
    const std::size_t overhead = SealSparseLayout::k_count_bytes + l.b2s_bytes + remap_b + 256u;
    if (scratch_bytes <= overhead + l.kv_per_slot_1h_bytes * 512u) return false;

    const std::size_t avail = scratch_bytes - overhead;
    const int max_slots = static_cast<int>(avail / (l.kv_per_slot_1h_bytes + sizeof(int32_t)));
    if (max_slots < args.top_blocks) return false;

    perf::state().note(
        "seal_unpack_fallback",
        can_group_sparse(args)
            ? "sparse unpack scratch below 1-head grouped budget; using 1q/CTA k_q_batch=512"
            : "sparse config incompatible with grouped unpack; using 1q/CTA k_q_batch=512");

    auto* const base = static_cast<char*>(scratch);
    std::size_t off = 0;
    auto* const d_count = reinterpret_cast<uint32_t*>(base + off);
    off += SealSparseLayout::k_count_bytes;
    auto* const d_b2s = reinterpret_cast<int32_t*>(base + off);
    off += l.b2s_bytes;
    auto* const d_remap = reinterpret_cast<int32_t*>(base + off);
    off += remap_b;
    auto* const d_s2b = reinterpret_cast<int32_t*>(base + off);
    off += SealSparseLayout::align256(static_cast<std::size_t>(max_slots) * sizeof(int32_t));
    const std::size_t half_elems = static_cast<std::size_t>(max_slots) *
                                   static_cast<std::size_t>(args.compress_ratio) * k_gqa_d;
    auto* const d_k_bf16 = reinterpret_cast<uint16_t*>(base + off);
    auto* const d_v_bf16 = d_k_bf16 + half_elems;

    for (int qb0 = 0; qb0 < args.tokens; qb0 += k_q_batch) {
        const int qb_n = std::min(k_q_batch, args.tokens - qb0);
        const int n_entries = qb_n * args.top_blocks;
        const int32_t* const sel_sub =
            args.selected_blocks + static_cast<std::size_t>(qb0) * args.top_blocks;

        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_b2s, 0xFF,
                                   static_cast<std::size_t>(n_qsa_blocks) * sizeof(int32_t),
                                   stream));

        const unsigned rgrid = static_cast<unsigned>((n_entries + 255) / 256);
        seal_sparse_collect_kernel<<<rgrid, 256, 0, stream>>>(
            sel_sub, n_entries, 0, 0, n_qsa_blocks, max_slots, d_b2s, d_s2b, d_count);
        CUDA_CHECK(cudaGetLastError());

        seal_sparse_remap_kernel<<<rgrid, 256, 0, stream>>>(sel_sub, n_entries, n_qsa_blocks,
                                                            d_b2s, d_remap);
        CUDA_CHECK(cudaGetLastError());

        const int u_slots = std::min(n_entries, max_slots);
        const dim3 ugrid(static_cast<unsigned>((u_slots + 3) / 4),
                         static_cast<unsigned>(k_gqa_halves), 1u);

        for (int g = 0; g < args.shape.kv_heads; ++g) {
            seal_unpack_sparse_slots_kernel<Tag><<<ugrid, k_unpack_nt, 0, stream>>>(
                args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                args.v_win, args.shape.kv_heads, g, 1, kv_len, boundary, args.compress_ratio,
                max_slots, false, d_s2b, d_count, args.block_table, args.max_pages, d_k_bf16,
                d_v_bf16);
            CUDA_CHECK(cudaGetLastError());

            launch_gqa_prefill_sparse_seal_cached(args, qb0, qb_n, kv_len, gate_hs, gate_rs,
                                                  scale_log2e, d_k_bf16, d_v_bf16, d_remap, g,
                                                  stream);
        }
    }
    return true;
}

}  // namespace

bool try_gqa_prefill_seal_unpack(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                 float scale_log2e, cudaStream_t stream) {
    const bool dense_fits_full = (kv_len <= k_gqa_prefill_unpack_max_kv);
    const std::size_t dense_need =
        dense_fits_full ? gqa_prefill_scratch_bytes(args.format, kv_len, args.shape) : 0;
    if (dense_fits_full && dense_need > 0 && args.scratch != nullptr &&
        args.scratch_bytes >= dense_need) {
        dispatch_gqa_head_dim(args.shape.head_dim, [&](auto hd) {
            dispatch_gqa_format(args.format, [&](auto tag) {
                if constexpr (decltype(tag)::k_is_seal) {
                    run_seal_unpack_prefill<decltype(tag), decltype(hd)::value>(
                        args, kv_len, gate_hs, gate_rs, scale_log2e, args.scratch, stream);
                }
            });
        });
        return true;
    }
    const bool dense_strip_eligible =
        !dense_fits_full && (args.selected_blocks == nullptr || args.top_blocks <= 0);
    if (dense_strip_eligible && args.scratch != nullptr && args.scratch_bytes > 0) {
        bool ran = false;
        dispatch_gqa_head_dim(args.shape.head_dim, [&](auto hd) {
            dispatch_gqa_format(args.format, [&](auto tag) {
                if constexpr (decltype(tag)::k_is_seal) {
                    ran = run_seal_dense_strip_prefill<decltype(tag), decltype(hd)::value>(
                        args, kv_len, gate_hs, gate_rs, scale_log2e, args.scratch,
                        args.scratch_bytes, stream);
                }
            });
        });
        if (ran) return true;
    }
    const bool sparse_unpack_eligible =
        args.shape.head_dim == k_gqa_head_dim &&
        args.selected_blocks != nullptr && args.top_blocks > 0 &&
        args.pos0 >= args.budget_tokens && args.tokens >= 1;
    if (sparse_unpack_eligible && args.scratch != nullptr && args.scratch_bytes > 0) {
        bool ran = false;
        dispatch_gqa_format(args.format, [&](auto tag) {
            if constexpr (decltype(tag)::k_is_seal) {
                ran = run_seal_sparse_unpack_prefill<decltype(tag)>(
                    args, kv_len, gate_hs, gate_rs, scale_log2e, args.scratch, args.scratch_bytes,
                    stream);
            }
        });
        if (ran) return true;
    }
    if (dense_fits_full || dense_strip_eligible || sparse_unpack_eligible) {
        perf::state().note("seal_unpack_fallback",
                           "planned unpack scratch missing or undersized; falling back to inline "
                           "sealed prefill");
    }
    return false;
}

}  // namespace seppia::kernels::attn::detail
