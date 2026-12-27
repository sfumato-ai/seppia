#include "models/inkling2/internal.h"

#include "core/cuda_check.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/layout.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

constexpr std::size_t k_ckpt_align_bytes = 256;

void grow_and_zero(cuda::Heap& heap, void* base, std::size_t target_bytes, Stream stream) {
    const std::size_t prev = heap.mapped_bytes();
    heap.grow(target_bytes);
    if (heap.mapped_bytes() > prev) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(base) + prev, 0,
                                   heap.mapped_bytes() - prev, stream));
    }
}

DecodeOut layout_decode_out(Bump& b, int m, bool has_history, const ArchParams& arch) {
    DecodeOut out{};
    out.m = m;
    out.has_history = has_history;
    const std::size_t mh = static_cast<std::size_t>(m) * static_cast<std::size_t>(arch.hidden);
    out.xf = b.alloc<uint16_t>(mh);
    out.logits = b.alloc<float>(static_cast<std::size_t>(m) *
                                static_cast<std::size_t>(arch.logits_stride));
    out.taps = b.alloc<uint16_t>(static_cast<std::size_t>(m) * k_num_taps *
                                 static_cast<std::size_t>(arch.hidden));
    if (has_history) {
        out.hist_attn = b.alloc<float>(static_cast<std::size_t>(arch.visits) * mh);
        out.hist_mlp = b.alloc<float>(static_cast<std::size_t>(arch.visits) * mh);
        out.hist_k = b.alloc<float>(static_cast<std::size_t>(arch.visits) *
                                    static_cast<std::size_t>(m) *
                                    static_cast<std::size_t>(arch.kv_dim()));
        out.hist_v = b.alloc<float>(static_cast<std::size_t>(arch.visits) *
                                    static_cast<std::size_t>(m) *
                                    static_cast<std::size_t>(arch.kv_dim()));
    }
    return out;
}

std::size_t measure_decode_out(int m, bool has_history, const ArchParams& arch) {
    Bump b = Bump::measure();
    (void)layout_decode_out(b, m, has_history, arch);
    return b.used_bytes(ScratchArena::k_align_bytes);
}

std::size_t undo_bytes(const ArchParams& arch) noexcept {
    constexpr std::size_t k_align_bytes = ScratchArena::k_align_bytes;
    const std::size_t conv_row_floats =
        2u * static_cast<std::size_t>(arch.kv_dim()) + 2u * static_cast<std::size_t>(arch.hidden);
    return math::align_up(static_cast<std::size_t>(arch.visits) * conv_row_floats * sizeof(float),
                          k_align_bytes) +
           2 * math::align_up(static_cast<std::size_t>(arch.sliding_visits) *
                                  static_cast<std::size_t>(arch.kv_dim()) * sizeof(uint16_t),
                              k_align_bytes) +
           math::align_up(static_cast<std::size_t>(arch.sliding_visits) * sizeof(int64_t),
                          k_align_bytes);
}

std::size_t backup_bytes(const ArchParams& arch) noexcept {
    constexpr std::size_t k_align_bytes = ScratchArena::k_align_bytes;
    return 2 * math::align_up(static_cast<std::size_t>(arch.visits) * 3u *
                                  static_cast<std::size_t>(arch.kv_dim()) * sizeof(float),
                              k_align_bytes) +
           2 * math::align_up(static_cast<std::size_t>(arch.visits) * 3u *
                                  static_cast<std::size_t>(arch.hidden) * sizeof(float),
                              k_align_bytes) +
           2 * math::align_up(static_cast<std::size_t>(arch.sliding_visits) * 8u *
                                  static_cast<std::size_t>(arch.kv_dim()) * sizeof(uint16_t),
                              k_align_bytes) +
           math::align_up(static_cast<std::size_t>(arch.sliding_visits) * 8u * sizeof(int64_t),
                          k_align_bytes);
}

}  // namespace

std::size_t count_block_ptrs_per_set(const ArchParams& arch) noexcept {
    const int blk = std::max(1, arch.block_layers);
    std::size_t total = 0;
    for (int v = 0; v < arch.visits; ++v) {
        const int l = arch.visit_plan[static_cast<std::size_t>(v)].layer;
        const int nb = l < 1 ? 0 : l <= blk ? 1 : l <= 2 * blk ? 2 : l <= 3 * blk ? 3 : 4;
        total += static_cast<std::size_t>(nb);
        total += static_cast<std::size_t>(nb + (l % blk == 0 ? 1 : 0));
    }
    total += static_cast<std::size_t>(arch.loop_passes) + 4u;
    return total;
}

void fill_block_tables(std::vector<const float*>& host_pool, const float** dev_pool_base,
                       const ResidualBlocks& rb, BlockTables& out, const ArchParams& arch) {
    auto push = [&](std::initializer_list<const float*> ptrs) -> const float* const* {
        if (ptrs.size() == 0) return nullptr;
        const std::size_t idx = host_pool.size();
        for (const float* p : ptrs) host_pool.push_back(p);
        return dev_pool_base + idx;
    };

    const int blk = std::max(1, arch.block_layers);
    const int b2_layer = arch.loop_start + blk;
    const int last_p = std::max(0, arch.loop_passes - 1);
    const float* b2_last = rb.b2[static_cast<std::size_t>(last_p)];
    const float* e_last = rb.e[static_cast<std::size_t>(last_p)];

    for (int v = 0; v < arch.visits; ++v) {
        const auto vu = static_cast<std::size_t>(v);
        const int l = arch.visit_plan[vu].layer;
        const int p = arch.visit_plan[vu].pass;
        const bool boundary = (l % blk == 0);
        const float* visit_hid = v == 0                           ? rb.b0
                                 : (l == arch.loop_start && p > 0) ? rb.b1
                                 : l == arch.loop_start           ? rb.b1
                                 : l == b2_layer                  ? rb.b2[static_cast<std::size_t>(p)]
                                 : l == arch.loop_end             ? e_last
                                                                  : rb.hid;

        if (l < 1) {
            out.attn_blocks_dev[vu] = nullptr;
            out.attn_nblocks[vu] = 0;
            out.mlp_blocks_dev[vu] = boundary ? push({visit_hid}) : nullptr;
            out.mlp_nblocks[vu] = boundary ? 1 : 0;
        } else if (l <= blk) {
            out.attn_blocks_dev[vu] = push({rb.b0});
            out.attn_nblocks[vu] = 1;
            out.mlp_blocks_dev[vu] = boundary ? push({rb.b0, visit_hid}) : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 2 : 1;
        } else if (l <= 2 * blk) {
            out.attn_blocks_dev[vu] = push({rb.b0, rb.b1});
            out.attn_nblocks[vu] = 2;
            out.mlp_blocks_dev[vu] =
                boundary ? push({rb.b0, rb.b1, visit_hid}) : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 3 : 2;
        } else if (l <= 3 * blk) {
            const float* b2p =
                rb.b2[static_cast<std::size_t>(l < arch.loop_end ? p : last_p)];
            out.attn_blocks_dev[vu] = push({rb.b0, rb.b1, b2p});
            out.attn_nblocks[vu] = 3;
            out.mlp_blocks_dev[vu] =
                boundary ? push({rb.b0, rb.b1, b2p, visit_hid}) : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 4 : 3;
        } else {
            out.attn_blocks_dev[vu] = push({rb.b0, rb.b1, b2_last, e_last});
            out.attn_nblocks[vu] = 4;
            out.mlp_blocks_dev[vu] =
                boundary ? push({rb.b0, rb.b1, b2_last, e_last, visit_hid})
                         : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 5 : 4;
        }
    }
    for (int p = 0; p < arch.loop_passes; ++p) {
        out.msg_blocks_dev[static_cast<std::size_t>(p)] =
            push({rb.b2[static_cast<std::size_t>(p)]});
    }
    out.final_blocks_dev = push({rb.b0, rb.b1, b2_last, e_last});
}

State::State() { init_layout(); }

void State::init_layout() {
    const auto fv = static_cast<std::size_t>(std::max(0, arch.full_visits));
    if (k_full.size() != fv) k_full.assign(fv, nullptr);
    if (v_full.size() != fv) v_full.assign(fv, nullptr);
    if (aux_full.size() != fv) aux_full.assign(fv, nullptr);
    if (k_heaps.size() != fv) k_heaps.resize(fv);
    if (v_heaps.size() != fv) v_heaps.resize(fv);
    if (aux_heaps.size() != fv) aux_heaps.resize(fv);

    ring_slot_stride_elems =
        static_cast<int64_t>(arch.sliding_visits) * arch.window * arch.kv_dim();
    ring_pos_slot_stride_elems = static_cast<int64_t>(arch.sliding_visits) * arch.window;
    conv_kv_slot_stride_elems =
        static_cast<int64_t>(arch.visits) * (arch.conv_k - 1) * arch.kv_dim();
    conv_h_slot_stride_elems =
        static_cast<int64_t>(arch.visits) * (arch.conv_k - 1) * arch.hidden;
    seal_sink_slot_stride_elems =
        static_cast<int64_t>(arch.full_visits) * arch.kv_heads * kv::k_seal_sink_tokens *
        arch.head_dim;
    seal_win_slot_stride_elems =
        static_cast<int64_t>(arch.full_visits) * arch.kv_heads * kv::k_seal_ring_tokens *
        arch.head_dim;
}

kernels::control::StatePtrs State::control_ptrs() const noexcept {
    kernels::control::StatePtrs p{};
    p.conv[0] = conv_k;
    p.conv[1] = conv_v;
    p.conv[2] = conv_attn;
    p.conv[3] = conv_mlp;
    p.k_ring = k_ring;
    p.v_ring = v_ring;
    p.ring_pos = ring_pos;
    return p;
}

kv::CacheView State::kv_cache_view() const noexcept {
    kv::CacheView view{};
    for (int i = 0; i < arch.full_visits; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        view.k[i] = k_full[idx];
        view.v[i] = v_full[idx];
        view.aux[i] = aux_full[idx];
        view.k_sink[i] = k_sink_at(i);
        view.v_sink[i] = v_sink_at(i);
        view.k_win[i] = k_win_at(i);
        view.v_win[i] = v_win_at(i);
    }
    view.full_visits = arch.full_visits;
    view.capacity_tokens = max_ctx_tokens;
    view.format = kv_format;
    return view;
}

void State::reallocate_fixed(int total_slots, Stream stream) {
    init_layout();
    const int slots = std::max(1, total_slots);
    const bool sealed = kv::is_sealed(kv_format);
    const std::size_t rb = static_cast<std::size_t>(slots) * ring_bytes();
    const std::size_t pb = static_cast<std::size_t>(slots) * pos_bytes();
    const std::size_t ckb = static_cast<std::size_t>(slots) * conv_kv_bytes();
    const std::size_t chb = static_cast<std::size_t>(slots) * conv_h_bytes();
    const std::size_t sb = sealed ? static_cast<std::size_t>(slots) * seal_sink_bytes() : 0;
    const std::size_t wb = sealed ? static_cast<std::size_t>(slots) * seal_win_bytes() : 0;
    const std::size_t fixed_total =
        math::align_up(rb, 256) * 2 + math::align_up(pb, 256) +
        math::align_up(ckb, 256) * 2 + math::align_up(chb, 256) * 2 +
        (sealed ? (math::align_up(sb, 256) * 2 + math::align_up(wb, 256) * 2) : 0);

    cuda::sync_setup(stream);
    fixed_heap.release();
    fixed_heap.reserve(fixed_total);
    k_ring = static_cast<uint16_t*>(fixed_heap.alloc(rb, 256));
    v_ring = static_cast<uint16_t*>(fixed_heap.alloc(rb, 256));
    ring_pos = static_cast<int64_t*>(fixed_heap.alloc(pb, 256));
    conv_k = static_cast<float*>(fixed_heap.alloc(ckb, 256));
    conv_v = static_cast<float*>(fixed_heap.alloc(ckb, 256));
    conv_attn = static_cast<float*>(fixed_heap.alloc(chb, 256));
    conv_mlp = static_cast<float*>(fixed_heap.alloc(chb, 256));
    if (sealed) {
        k_sink_full = static_cast<uint16_t*>(fixed_heap.alloc(sb, 256));
        v_sink_full = static_cast<uint16_t*>(fixed_heap.alloc(sb, 256));
        k_win_full = static_cast<uint16_t*>(fixed_heap.alloc(wb, 256));
        v_win_full = static_cast<uint16_t*>(fixed_heap.alloc(wb, 256));
    } else {
        k_sink_full = nullptr;
        v_sink_full = nullptr;
        k_win_full = nullptr;
        v_win_full = nullptr;
    }
    CUDA_CHECK(cudaMemsetAsync(k_ring, 0, rb, stream));
    CUDA_CHECK(cudaMemsetAsync(v_ring, 0, rb, stream));
    CUDA_CHECK(cudaMemsetAsync(ring_pos, 0xFF, pb, stream));
    CUDA_CHECK(cudaMemsetAsync(conv_k, 0, ckb, stream));
    CUDA_CHECK(cudaMemsetAsync(conv_v, 0, ckb, stream));
    CUDA_CHECK(cudaMemsetAsync(conv_attn, 0, chb, stream));
    CUDA_CHECK(cudaMemsetAsync(conv_mlp, 0, chb, stream));
    if (sealed) {
        CUDA_CHECK(cudaMemsetAsync(k_sink_full, 0, sb, stream));
        CUDA_CHECK(cudaMemsetAsync(v_sink_full, 0, sb, stream));
        CUDA_CHECK(cudaMemsetAsync(k_win_full, 0, wb, stream));
        CUDA_CHECK(cudaMemsetAsync(v_win_full, 0, wb, stream));
    }
    length = 0;
}

void State::map_ctx(int fitted_ctx_tokens, Stream stream) {
    init_layout();
    SEPPIA_CHECK(fitted_ctx_tokens >= 16 && fitted_ctx_tokens <= cap_ctx_tokens,
                 "State::map_ctx: fitted_ctx_tokens out of [16, cap_ctx_tokens]");
    const ModelConfig mc = arch.to_model_config();
    const int aligned_ctx = math::align_up(fitted_ctx_tokens, k_page_tokens);
    const std::size_t kb = kv::k_bytes(kv_format, aligned_ctx, mc);
    const std::size_t vb = kv::v_bytes(kv_format, aligned_ctx, mc);
    const std::size_t ab = kv::aux_bytes(kv_format, aligned_ctx, mc);

    std::vector<std::size_t> prev_k(static_cast<std::size_t>(arch.full_visits), 0);
    std::vector<std::size_t> prev_v(static_cast<std::size_t>(arch.full_visits), 0);
    std::vector<std::size_t> prev_a(static_cast<std::size_t>(arch.full_visits), 0);
    for (int i = 0; i < arch.full_visits; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        prev_k[idx] = k_heaps[idx].mapped_bytes();
        prev_v[idx] = v_heaps[idx].mapped_bytes();
        prev_a[idx] = aux_heaps[idx].mapped_bytes();
    }

    auto map_plane = [&](cuda::Heap& heap, void*& ptr, std::size_t bytes) {
        if (ptr != nullptr && heap.is_fallback() && bytes > heap.mapped_bytes()) {
            SEPPIA_CHECK(max_ctx_tokens == 0,
                         "inkling2::State::map_ctx: fallback heap cannot reallocate live KV");
            cuda::sync_setup(stream);
            heap.release();
            ptr = nullptr;
        }
        if (ptr == nullptr) {
            heap.reserve(bytes);
            ptr = heap.is_fallback() ? heap.reserve_slice(bytes, 256) : heap.base();
        }
        grow_and_zero(heap, ptr, bytes, stream);
    };
    try {
        for (int i = 0; i < arch.full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            map_plane(k_heaps[idx], k_full[idx], kb);
            map_plane(v_heaps[idx], v_full[idx], vb);
            if (ab > 0) map_plane(aux_heaps[idx], aux_full[idx], ab);
        }
    } catch (...) {
        (void)cudaGetLastError();
        cuda::sync_setup(stream);
        for (int i = 0; i < arch.full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            if (!k_heaps[idx].is_fallback() && k_heaps[idx].mapped_bytes() > prev_k[idx]) {
                k_heaps[idx].shrink(prev_k[idx]);
            }
            if (!v_heaps[idx].is_fallback() && v_heaps[idx].mapped_bytes() > prev_v[idx]) {
                v_heaps[idx].shrink(prev_v[idx]);
            }
            if (ab > 0 && !aux_heaps[idx].is_fallback() &&
                aux_heaps[idx].mapped_bytes() > prev_a[idx]) {
                aux_heaps[idx].shrink(prev_a[idx]);
            }
        }
        throw;
    }
    max_ctx_tokens = fitted_ctx_tokens;
    k_page_stride_bytes = static_cast<int64_t>(kv::k_bytes(kv_format, k_page_tokens, mc));
    v_page_stride_bytes = static_cast<int64_t>(kv::v_bytes(kv_format, k_page_tokens, mc));
    aux_page_stride_bytes = static_cast<int64_t>(kv::aux_bytes(kv_format, k_page_tokens, mc));
}

void State::shrink_ctx(int target_tokens, Stream stream) {
    const int clamped = std::clamp(target_tokens, 16, std::max(16, cap_ctx_tokens));
    if (clamped >= max_ctx_tokens) return;
    const ModelConfig mc = arch.to_model_config();
    const int aligned_ctx = math::align_up(clamped, k_page_tokens);
    const std::size_t kb = kv::k_bytes(kv_format, aligned_ctx, mc);
    const std::size_t vb = kv::v_bytes(kv_format, aligned_ctx, mc);
    const std::size_t ab = kv::aux_bytes(kv_format, aligned_ctx, mc);
    cuda::sync_setup(stream);
    for (int i = 0; i < arch.full_visits; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        k_heaps[idx].shrink(kb);
        v_heaps[idx].shrink(vb);
        if (ab > 0) aux_heaps[idx].shrink(ab);
    }
    max_ctx_tokens = clamped;
}

std::size_t State::per_slot_recurrent_bytes() const noexcept {
    const bool sealed = kv::is_sealed(kv_format);
    return 2u * ring_bytes() + pos_bytes() + 2u * conv_kv_bytes() + 2u * conv_h_bytes() +
           (sealed ? (2u * seal_sink_bytes() + 2u * seal_win_bytes()) : 0u);
}

void State::compact_tree(int pos0, int m, const uint8_t* path, int path_len,
                         const kernels::control::VerifyBackup& backup,
                         const float* const hist[4], Stream stream) {
    if (path_len <= 0 || path_len > m) return;
    bool identity = true;
    for (int k = 0; k < path_len; ++k) {
        if (path[k] != static_cast<uint8_t>(k)) identity = false;
    }
    if (!arch.is_prod()) {
        if (!(identity && path_len == m)) {
            for (int i = 0; i < arch.full_visits; ++i) {
                const auto idx = static_cast<std::size_t>(i);
                dyn::compact_kv_full(kv_format, pos0, m, path, path_len, k_full[idx], v_full[idx],
                                     k_sink_at(i), v_sink_at(i), k_win_at(i), v_win_at(i), arch,
                                     stream);
            }
            dyn::compact_kv_rings(pos0, m, path, path_len, k_ring, v_ring, ring_pos, backup.k,
                                  backup.v, backup.pos, arch, stream);
        }
        float* const dst_conv[4] = {conv_k, conv_v, conv_attn, conv_mlp};
        dyn::compact_conv(dst_conv, backup.conv, hist, m, path, path_len, arch, stream);
        return;
    }
    if (!(identity && path_len == m)) {
        for (int i = 0; i < k_full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            kernels::attn::CompactKv full_args{};
            full_args.format = kv_format;
            full_args.window = 0;
            full_args.pos0 = pos0;
            full_args.m = m;
            full_args.path_len = path_len;
            for (int k = 0; k < path_len; ++k) full_args.path[k] = path[k];
            full_args.k_cache = k_full[idx];
            full_args.v_cache = v_full[idx];
            full_args.k_sink = k_sink_at(i);
            full_args.v_sink = v_sink_at(i);
            full_args.k_win = k_win_at(i);
            full_args.v_win = v_win_at(i);
            kernels::attn::compact_kv(full_args, stream);
        }

        kernels::attn::CompactKv ring_args{};
        ring_args.format = kv::Format::bf16;
        ring_args.window = k_window;
        ring_args.pos0 = pos0;
        ring_args.m = m;
        ring_args.path_len = path_len;
        ring_args.num_rings = k_sliding_visits;
        for (int k = 0; k < path_len; ++k) ring_args.path[k] = path[k];
        ring_args.k_cache = k_ring;
        ring_args.v_cache = v_ring;
        ring_args.kpos = ring_pos;
        ring_args.backup_k = backup.k;
        ring_args.backup_v = backup.v;
        ring_args.backup_pos = backup.pos;
        kernels::attn::compact_kv(ring_args, stream);
    }

    kernels::attn::CompactConv conv_args{};
    conv_args.conv[0] = conv_k;
    conv_args.conv[1] = conv_v;
    conv_args.conv[2] = conv_attn;
    conv_args.conv[3] = conv_mlp;
    for (int t = 0; t < 4; ++t) {
        conv_args.backup[t] = backup.conv[t];
        conv_args.hist[t] = hist[t];
    }
    conv_args.m = m;
    conv_args.path_len = path_len;
    for (int k = 0; k < path_len; ++k) conv_args.path[k] = path[k];
    kernels::attn::compact_conv(conv_args, stream);
}

std::unique_ptr<State> State::create(int cap_ctx_tokens, kv::Format kv_format, Stream stream,
                                     const ArchParams& arch) {
    if (cap_ctx_tokens < 16 || cap_ctx_tokens > (1 << 30)) {
        throw std::invalid_argument("State::create: cap_ctx_tokens must be in 16..2^30");
    }
#ifdef NDEBUG
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 0));
#endif
    auto st = std::make_unique<State>();
    st->arch = arch;
    st->cap_ctx_tokens = cap_ctx_tokens;
    st->max_ctx_tokens = 0;
    st->kv_format = kv_format;
    st->length = 0;
    st->init_layout();

    const std::size_t rb = st->ring_bytes();
    const std::size_t pb = st->pos_bytes();
    const std::size_t ckb = st->conv_kv_bytes();
    const std::size_t chb = st->conv_h_bytes();
    const std::size_t sb = st->seal_sink_bytes();
    const std::size_t wb = st->seal_win_bytes();

    const bool sealed = kv::is_sealed(kv_format);
    const std::size_t fixed_total =
        math::align_up(rb, 256) * 2 + math::align_up(pb, 256) +
        math::align_up(ckb, 256) * 2 + math::align_up(chb, 256) * 2 +
        (sealed ? (math::align_up(sb, 256) * 2 + math::align_up(wb, 256) * 2) : 0);
    st->fixed_heap.reserve(fixed_total);

    st->k_ring = static_cast<uint16_t*>(st->fixed_heap.alloc(rb, 256));
    st->v_ring = static_cast<uint16_t*>(st->fixed_heap.alloc(rb, 256));
    st->ring_pos = static_cast<int64_t*>(st->fixed_heap.alloc(pb, 256));
    st->conv_k = static_cast<float*>(st->fixed_heap.alloc(ckb, 256));
    st->conv_v = static_cast<float*>(st->fixed_heap.alloc(ckb, 256));
    st->conv_attn = static_cast<float*>(st->fixed_heap.alloc(chb, 256));
    st->conv_mlp = static_cast<float*>(st->fixed_heap.alloc(chb, 256));
    if (sealed) {
        st->k_sink_full = static_cast<uint16_t*>(st->fixed_heap.alloc(sb, 256));
        st->v_sink_full = static_cast<uint16_t*>(st->fixed_heap.alloc(sb, 256));
        st->k_win_full = static_cast<uint16_t*>(st->fixed_heap.alloc(wb, 256));
        st->v_win_full = static_cast<uint16_t*>(st->fixed_heap.alloc(wb, 256));
    }

    CUDA_CHECK(cudaMemsetAsync(st->k_ring, 0, rb, stream));
    CUDA_CHECK(cudaMemsetAsync(st->v_ring, 0, rb, stream));
    st->reset(stream);

    if (cuda::vmm_supported()) {
        const ModelConfig mc = arch.to_model_config();
        const int aligned_cap = math::align_up(cap_ctx_tokens, k_page_tokens);
        const std::size_t k_cap_bytes = kv::k_bytes(kv_format, aligned_cap, mc);
        const std::size_t v_cap_bytes = kv::v_bytes(kv_format, aligned_cap, mc);
        const std::size_t aux_cap_bytes = kv::aux_bytes(kv_format, aligned_cap, mc);
        for (int i = 0; i < arch.full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            st->k_heaps[idx].reserve(k_cap_bytes);
            st->k_full[idx] = st->k_heaps[idx].base();
            st->v_heaps[idx].reserve(v_cap_bytes);
            st->v_full[idx] = st->v_heaps[idx].base();
            if (aux_cap_bytes > 0) {
                st->aux_heaps[idx].reserve(aux_cap_bytes);
                st->aux_full[idx] = st->aux_heaps[idx].base();
            }
        }
    }
    return st;
}

void State::reset(Stream stream) {
    const int slots = std::max(1, max_slots + checkpoint_slots);
    CUDA_CHECK(cudaMemsetAsync(ring_pos, 0xFF, static_cast<std::size_t>(slots) * pos_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_k, 0, static_cast<std::size_t>(slots) * conv_kv_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_v, 0, static_cast<std::size_t>(slots) * conv_kv_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_attn, 0, static_cast<std::size_t>(slots) * conv_h_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_mlp, 0, static_cast<std::size_t>(slots) * conv_h_bytes(), stream));
    if (k_sink_full != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(k_sink_full, 0, static_cast<std::size_t>(slots) * seal_sink_bytes(),
                                   stream));
        CUDA_CHECK(cudaMemsetAsync(v_sink_full, 0, static_cast<std::size_t>(slots) * seal_sink_bytes(),
                                   stream));
        CUDA_CHECK(cudaMemsetAsync(k_win_full, 0, static_cast<std::size_t>(slots) * seal_win_bytes(),
                                   stream));
        CUDA_CHECK(cudaMemsetAsync(v_win_full, 0, static_cast<std::size_t>(slots) * seal_win_bytes(),
                                   stream));
    }
    length = 0;
}

void State::reset_slot_state(int slot, Stream stream) {
    CUDA_CHECK(cudaMemsetAsync(ring_pos_at(0, slot), 0xFF, pos_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_k_at(0, slot), 0, conv_kv_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_v_at(0, slot), 0, conv_kv_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_attn_at(0, slot), 0, conv_h_bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_mlp_at(0, slot), 0, conv_h_bytes(), stream));
    if (k_sink_full != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(k_sink_at(0, slot), 0, seal_sink_bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(v_sink_at(0, slot), 0, seal_sink_bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(k_win_at(0, slot), 0, seal_win_bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(v_win_at(0, slot), 0, seal_win_bytes(), stream));
    }
}

std::unique_ptr<ScratchArena> ScratchArena::create(const gpu::Facts& facts,
                                                   const gpu::Profile& profile, const State& state,
                                                   bool enable_spec,
                                                   std::size_t prefill_scratch_bytes,
                                                   std::size_t decode_scratch_bytes,
                                                   Stream stream) {
    const ArchParams& arch = state.arch;
    auto sc = std::make_unique<ScratchArena>();
    sc->arch = arch;
    sc->enable_spec = enable_spec;
    sc->max_prefill_chunk =
        resolve_prefill_chunk_tokens(profile.prefill_chunk_tokens, arch.window);
    const int max_m = enable_spec ? 8 : 1;
    sc->width_enabled = {true, enable_spec, enable_spec, enable_spec, enable_spec};

    const auto attn_wb = kernels::attn::workspace_bytes(facts, profile.precision.paths, max_m,
                                                        state.cap_ctx_tokens, state.kv_format);
    const auto dense_wb = kernels::dense::workspace_bytes(facts, profile.precision.paths, max_m);
    const auto moe_wb = kernels::moe::workspace_bytes(nn::moe_policy(facts, profile.precision.paths), max_m, 0);
    const auto head_wb = kernels::head::workspace_bytes(max_m);

    sc->attn_counter_bytes = math::align_up(attn_wb.counter_bytes, k_align_bytes);
    sc->dense_counter_bytes = math::align_up(dense_wb.counter_bytes, k_align_bytes);
    sc->moe_counter_bytes = math::align_up(moe_wb.counter_bytes, k_align_bytes);
    sc->head_counter_bytes = math::align_up(head_wb.counter_bytes, k_align_bytes);
    sc->counters_total_bytes = sc->attn_counter_bytes + sc->dense_counter_bytes +
                               sc->moe_counter_bytes + sc->head_counter_bytes;

    const std::size_t active_sets = 1 + (enable_spec ? k_decode_widths.size() : 1);
    const std::size_t ptr_pool_bytes = math::align_up(
        active_sets * count_block_ptrs_per_set(arch) * sizeof(const float*), k_align_bytes);

    const std::size_t ctrl_bytes =
        math::align_up(sizeof(int64_t), k_align_bytes) + math::align_up(8 * sizeof(int64_t), k_align_bytes) +
        math::align_up(8 * sizeof(int32_t), k_align_bytes) + math::align_up(sizeof(int32_t), k_align_bytes) +
        math::align_up(sizeof(kernels::head::AcceptResult), k_align_bytes) +
        2 * undo_bytes(arch) + (enable_spec ? backup_bytes(arch) : 0);

    const std::size_t ckpt_logits_bytes =
        math::align_up(static_cast<std::size_t>(arch.logits_stride) * sizeof(float), k_align_bytes);
    sc->bitmask_words = kernels::head::bitmask_words(arch.vocab_unpadded);
    sc->bitmask_stride_words = kernels::head::bitmask_stride_words(arch.vocab_unpadded);
    const std::size_t bitmask_bytes =
        math::align_up(static_cast<std::size_t>(max_m) *
                           static_cast<std::size_t>(sc->bitmask_stride_words) * sizeof(uint32_t),
                       k_align_bytes);
    const std::size_t penalty_bytes =
        math::align_up(penalty_dev_bytes(arch.vocab_unpadded), k_align_bytes);

    std::array<std::size_t, k_decode_widths.size()> dec_out_bytes{};
    for (int s = 0; s < static_cast<int>(k_decode_widths.size()); ++s) {
        if (sc->width_enabled[static_cast<std::size_t>(s)]) {
            dec_out_bytes[static_cast<std::size_t>(s)] =
                measure_decode_out(k_decode_widths[static_cast<std::size_t>(s)], s > 0, arch);
        }
    }

    const std::size_t pf_bytes = math::align_up(prefill_scratch_bytes, k_align_bytes);
    const std::size_t dec_bytes = math::align_up(decode_scratch_bytes, k_align_bytes);

    constexpr int k_life_prefill_end = 10;
    constexpr int k_life_decode_start = 20;
    constexpr int k_life_decode_end = 30;
    constexpr int k_life_inf = 100;

    enum SlotId : int {
        counters = 0,
        ctrl,
        ptrs,
        last_logits,
        bitmask,
        penalty,
        out0,
        out1,
        out2,
        out3,
        out4,
        prefill,
        decode,
        slot_count,
    };

    std::array<layout::Slot, slot_count> slots{};
    slots[counters] = {sc->counters_total_bytes, 0, k_life_inf, k_align_bytes};
    slots[ctrl] = {ctrl_bytes, 0, k_life_inf, k_align_bytes};
    slots[ptrs] = {ptr_pool_bytes, 0, k_life_inf, k_align_bytes};
    slots[last_logits] = {ckpt_logits_bytes, 0, k_life_inf, k_align_bytes};
    slots[bitmask] = {bitmask_bytes, 0, k_life_inf, k_align_bytes};
    slots[penalty] = {penalty_bytes, 0, k_life_inf, k_align_bytes};
    slots[out0] = {dec_out_bytes[0], 0, k_life_inf, k_align_bytes};
    slots[out1] = {dec_out_bytes[1], 0, k_life_inf, k_align_bytes};
    slots[out2] = {dec_out_bytes[2], 0, k_life_inf, k_align_bytes};
    slots[out3] = {dec_out_bytes[3], 0, k_life_inf, k_align_bytes};
    slots[out4] = {dec_out_bytes[4], 0, k_life_inf, k_align_bytes};
    slots[prefill] = {pf_bytes, 0, k_life_prefill_end, k_align_bytes};
    slots[decode] = {dec_bytes, k_life_decode_start, k_life_decode_end, k_align_bytes};

    const layout::Placement placed = layout::pack_slots(slots, k_align_bytes);
    sc->arena.resize(placed, stream);
    CUDA_CHECK(cudaMemsetAsync(sc->arena.data(), 0, sc->arena.capacity_bytes(), stream));

    auto slot_ptr = [&](int id) -> void* { return sc->arena.at(placed.offsets[id]); };

    {
        Bump b = Bump::over(slot_ptr(counters), sc->counters_total_bytes);
        sc->counters_base = static_cast<uint32_t*>(slot_ptr(counters));
        sc->attn_counters = sc->attn_counter_bytes > 0
                                ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(sc->attn_counter_bytes))
                                : nullptr;
        sc->dense_counters =
            sc->dense_counter_bytes > 0
                ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(sc->dense_counter_bytes))
                : nullptr;
        sc->moe_counters = sc->moe_counter_bytes > 0
                               ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(sc->moe_counter_bytes))
                               : nullptr;
        sc->head_counters = sc->head_counter_bytes > 0
                                ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(sc->head_counter_bytes))
                                : nullptr;
    }

    {
        Bump b = Bump::over(slot_ptr(ctrl), ctrl_bytes);
        sc->pos_dev = b.alloc<int64_t>(1);
        sc->token_dev = b.alloc<int64_t>(8);
        sc->sampled_dev = b.alloc<int32_t>(8);
        sc->verify_width_dev = b.alloc<int32_t>(1);
        sc->accept_result_dev = b.alloc<kernels::head::AcceptResult>(1);
        const std::size_t conv_row_floats = 2u * static_cast<std::size_t>(arch.kv_dim()) +
                                            2u * static_cast<std::size_t>(arch.hidden);
        for (int i = 0; i < 2; ++i) {
            sc->undo[static_cast<std::size_t>(i)].conv =
                b.alloc<float>(static_cast<std::size_t>(arch.visits) * conv_row_floats);
            sc->undo[static_cast<std::size_t>(i)].k = b.alloc<uint16_t>(
                static_cast<std::size_t>(arch.sliding_visits) *
                static_cast<std::size_t>(arch.kv_dim()));
            sc->undo[static_cast<std::size_t>(i)].v = b.alloc<uint16_t>(
                static_cast<std::size_t>(arch.sliding_visits) *
                static_cast<std::size_t>(arch.kv_dim()));
            sc->undo[static_cast<std::size_t>(i)].pos =
                b.alloc<int64_t>(static_cast<std::size_t>(arch.sliding_visits));
        }
        if (enable_spec) {
            const std::array<int, 4> conv_cols{arch.kv_dim(), arch.kv_dim(), arch.hidden,
                                               arch.hidden};
            for (int i = 0; i < 4; ++i) {
                sc->backup.conv[i] = b.alloc<float>(static_cast<std::size_t>(arch.visits) * 3u *
                                                    static_cast<std::size_t>(conv_cols[i]));
            }
            sc->backup.k = b.alloc<uint16_t>(static_cast<std::size_t>(arch.sliding_visits) * 8u *
                                             static_cast<std::size_t>(arch.kv_dim()));
            sc->backup.v = b.alloc<uint16_t>(static_cast<std::size_t>(arch.sliding_visits) * 8u *
                                             static_cast<std::size_t>(arch.kv_dim()));
            sc->backup.pos =
                b.alloc<int64_t>(static_cast<std::size_t>(arch.sliding_visits) * 8u);
        }
    }

    sc->last_logits_dev = static_cast<float*>(slot_ptr(last_logits));
    sc->bitmask_dev = static_cast<uint32_t*>(slot_ptr(bitmask));
    bind_penalty_dev(slot_ptr(penalty), arch.vocab_unpadded, sc->penalty_buf);
    sc->block_ptr_pool_dev = static_cast<const float**>(slot_ptr(ptrs));
    sc->prefill_base = slot_ptr(prefill);
    sc->prefill_bytes = pf_bytes;
    sc->decode_base = slot_ptr(decode);
    sc->decode_bytes = dec_bytes;

    for (int s = 0; s < static_cast<int>(k_decode_widths.size()); ++s) {
        const auto su = static_cast<std::size_t>(s);
        if (!sc->width_enabled[su]) continue;
        Bump b = Bump::over(slot_ptr(out0 + s), dec_out_bytes[su]);
        sc->decode_out[su] = layout_decode_out(b, k_decode_widths[su], s > 0, arch);
    }

    std::vector<const float*> host_ptrs;
    host_ptrs.reserve(active_sets * count_block_ptrs_per_set(arch));
    for (int s = 0; s < static_cast<int>(k_decode_widths.size()); ++s) {
        const auto su = static_cast<std::size_t>(s);
        if (!sc->width_enabled[su]) continue;
        nn::Ctx c = nn::Ctx::over(sc->decode_base, sc->decode_bytes, nullptr);
        const ResidualBlocks rb = alloc_residual_blocks(c, k_decode_widths[su], arch);
        fill_block_tables(host_ptrs, sc->block_ptr_pool_dev, rb, sc->decode_tables[su], arch);
    }
    {
        nn::Ctx c = nn::Ctx::over(sc->prefill_base, sc->prefill_bytes, nullptr);
        const ResidualBlocks rb = alloc_residual_blocks(c, sc->max_prefill_chunk, arch);
        fill_block_tables(host_ptrs, sc->block_ptr_pool_dev, rb, sc->prefill_tables, arch);
    }

    const std::size_t pool_upload_bytes = host_ptrs.size() * sizeof(const float*);
    SEPPIA_CHECK(pool_upload_bytes <= ptr_pool_bytes, "ScratchArena: block pointer pool overflow");
    CUDA_CHECK(cudaMemcpyAsync(sc->block_ptr_pool_dev, host_ptrs.data(), pool_upload_bytes,
                               cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);

    constexpr std::size_t k_token_stage_max_bytes = std::size_t{2} << 20;
    const std::size_t tok_stage_bytes = std::min(
        static_cast<std::size_t>(sc->max_prefill_chunk) * sizeof(int32_t), k_token_stage_max_bytes);
    if (auto pin = cuda::try_pin(tok_stage_bytes); pin && pin->is_pinned()) {
        sc->token_stage_host = std::move(*pin);
        sc->token_stage_done = cuda::Event::create(cudaEventDisableTiming);
    }
    {
        const std::size_t pen_host_off = math::align_up(k_align_bytes + bitmask_bytes, k_align_bytes);
        const std::size_t host_bm_bytes = pen_host_off + penalty_host_bytes();
        auto pin = cuda::try_pin(host_bm_bytes);
        if (!pin) {
            perf::state().note("unpinned_host", "inkling2: bitmask buffer fell back to pageable");
        }
        sc->bitmask_host = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bm_bytes);
        std::byte* p = sc->bitmask_host.data();
        sc->bitmask_draft_count_host = reinterpret_cast<int32_t*>(p);
        sc->bitmask_draft_tokens_host = reinterpret_cast<int32_t*>(p + 64);
        sc->bitmask_rows_host = reinterpret_cast<uint32_t*>(p + k_align_bytes);
        bind_penalty_host(p + pen_host_off, sc->penalty_buf);
    }

    sc->assert_invariants();
    return sc;
}

void ScratchArena::reset_counters(Stream stream) {
    if (counters_total_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(counters_base, 0, counters_total_bytes, stream));
    }
}

void ScratchArena::assert_invariants() const {
    SEPPIA_CHECK(!math::overlaps(prefill_base, prefill_bytes, counters_base, counters_total_bytes),
                 "ScratchArena: prefill overlaps persistent counters");
    SEPPIA_CHECK(!math::overlaps(decode_base, decode_bytes, counters_base, counters_total_bytes),
                 "ScratchArena: decode scratch overlaps persistent counters");
    SEPPIA_CHECK(!math::overlaps(prefill_base, prefill_bytes, last_logits_dev,
                                 static_cast<std::size_t>(arch.logits_stride) * sizeof(float)),
                 "ScratchArena: prefill overlaps last logits");
}

const DecodeOut& ScratchArena::out(int m) const {
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled[static_cast<std::size_t>(slot)],
                 "ScratchArena::out: width not enabled");
    return decode_out[static_cast<std::size_t>(slot)];
}

const BlockTables& ScratchArena::tables(int m) const {
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled[static_cast<std::size_t>(slot)],
                 "ScratchArena::tables: width not enabled");
    return decode_tables[static_cast<std::size_t>(slot)];
}

}
