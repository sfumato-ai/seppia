#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/head.h"
#include "models/common/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

void grow_and_zero_heap(cuda::Heap& heap, void* base, std::size_t target_bytes,
                        std::size_t chunk_bytes, Stream stream,
                        cuda::VmmReservoir* reservoir = nullptr) {
    if (heap.is_fallback() || target_bytes <= heap.mapped_bytes()) return;
    const std::size_t prev = heap.mapped_bytes();
    cuda::vmm_grow_elastic(heap, target_bytes, reservoir, chunk_bytes);
    if (heap.mapped_bytes() > prev) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(base) + prev, 0,
                                   heap.mapped_bytes() - prev, stream));
    }
}

void describe_muse_glimmer_segments(const State& st, const ArchParams& arch,
                                    std::span<const int32_t> page_ids,
                                    std::optional<SlotRef> state_slot, cuda::PackPlan& plan) {
    const KvLayerBytes pb =
        single_full_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, arch);
    plan.clear();
    plan.segments.reserve(static_cast<std::size_t>(st.num_full) * 3u +
                          (state_slot.has_value() ? static_cast<std::size_t>(st.num_swa) * 2u : 0u));

    for (int f = 0; f < st.num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (pb.k > 0) {
            cuda::append_coalesced_plane_segments(plan, st.kv_k[fi], pb.k, page_ids,
                                                  st.mapped_kv_pages);
        }
        if (pb.v > 0) {
            cuda::append_coalesced_plane_segments(plan, st.kv_v[fi], pb.v, page_ids,
                                                  st.mapped_kv_pages);
        }
        if (pb.aux > 0) {
            cuda::append_coalesced_plane_segments(plan, st.kv_aux[fi], pb.aux, page_ids,
                                                  st.mapped_kv_pages);
        }
    }

    if (state_slot.has_value()) {
        const int sid = state_slot->kind == SlotKind::checkpoint ? (st.max_slots + state_slot->id)
                                                                 : state_slot->id;
        SEPPIA_CHECK(sid >= 0 && sid < st.max_slots + st.checkpoint_slots,
                     "muse_glimmer::describe_page_segments: state_slot out of range");
        if (st.num_swa > 0 && st.swa_ring_slot_stride_bytes > 0) {
            const std::size_t ring_b = static_cast<std::size_t>(st.swa_ring_slot_stride_bytes);
            const std::size_t off = static_cast<std::size_t>(sid) * ring_b;
            for (int s = 0; s < st.num_swa; ++s) {
                const auto si = static_cast<std::size_t>(s);
                plan.push(static_cast<std::byte*>(st.swa_k_ring[si]) + off, ring_b);
                plan.push(static_cast<std::byte*>(st.swa_v_ring[si]) + off, ring_b);
            }
        }
        if (kv::is_sealed(st.kv_fmt) && st.num_full > 0) {
            const std::size_t sink_b =
                kernels::attn::gqa_seal_sink_bytes(arch.kv_heads, arch.head_dim);
            const std::size_t win_b =
                kernels::attn::gqa_seal_win_bytes(arch.kv_heads, arch.head_dim);
            const std::size_t so =
                static_cast<std::size_t>(sid) * static_cast<std::size_t>(st.sink_slot_stride);
            const std::size_t wo =
                static_cast<std::size_t>(sid) * static_cast<std::size_t>(st.win_slot_stride);
            for (int f = 0; f < st.num_full; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                if (st.kv_k_sink[fi] != nullptr && sink_b > 0) {
                    plan.push(static_cast<std::byte*>(st.kv_k_sink[fi]) + so, sink_b);
                    plan.push(static_cast<std::byte*>(st.kv_v_sink[fi]) + so, sink_b);
                }
                if (st.kv_k_win[fi] != nullptr && win_b > 0) {
                    plan.push(static_cast<std::byte*>(st.kv_k_win[fi]) + wo, win_b);
                    plan.push(static_cast<std::byte*>(st.kv_v_win[fi]) + wo, win_b);
                }
            }
        }
    }
}

}  // namespace

void Runtime::upload_i32_pinned(int32_t* dst_dev, std::span<const int32_t> src_host, Stream s) {
    if (src_host.empty()) return;
    State& st = *state_;
    SEPPIA_CHECK(dst_dev != nullptr && st.host_h2d_i32_ring_pinned != nullptr,
                 "muse_glimmer::upload_i32_pinned: uninitialized staging buffer");
    std::size_t off = 0;
    const std::size_t total = src_host.size();
    while (off < total) {
        const int take = static_cast<int>(
            std::min<std::size_t>(total - off, static_cast<std::size_t>(k_pinned_h2d_i32_ring_cap)));
        if (st.host_h2d_i32_ring_pos + take > k_pinned_h2d_i32_ring_cap) {
            cuda::sync_download(s);
            st.host_h2d_i32_ring_pos = 0;
        }
        int32_t* const stage = st.host_h2d_i32_ring_pinned + st.host_h2d_i32_ring_pos;
        std::copy_n(src_host.data() + off, static_cast<std::size_t>(take), stage);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev + off, stage,
                                   static_cast<std::size_t>(take) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        st.host_h2d_i32_ring_pos += take;
        off += static_cast<std::size_t>(take);
    }
}

void Runtime::flush_pending_swa_if_needed(Stream s) {
    State& st = *state_;
    if (!st.pending_swa.solo_active && !st.pending_swa.batch_active) return;
    const ArchParams& arch = weights_->arch;
    if (st.pending_swa.solo_active) {
        if (st.pending_swa.solo_commit.count > 0) {
            *st.host_swa_flush_commit_pinned = st.pending_swa.solo_commit;
            CUDA_CHECK(cudaMemcpyAsync(st.dev_swa_flush_commit, st.host_swa_flush_commit_pinned,
                                       sizeof(kernels::TreeCommit), cudaMemcpyHostToDevice, s));
            kernels_mg::swa_ring_commit_layers(
                st.dev_swa_descs, st.num_swa, st.pending_swa.solo_pos0, nullptr,
                st.pending_swa.solo_count, st.dev_swa_flush_commit, arch.sliding_window_tokens,
                arch.kv_heads, arch.head_dim, s);
        } else if (st.pending_swa.solo_count > 0) {
            kernels_mg::swa_ring_commit_layers(
                st.dev_swa_descs, st.num_swa, st.pending_swa.solo_pos0, nullptr,
                st.pending_swa.solo_count, nullptr, arch.sliding_window_tokens, arch.kv_heads,
                arch.head_dim, s);
        }
        st.pending_swa.solo_active = false;
    }
    if (st.pending_swa.batch_active) {
        const int bs = st.pending_swa.batch_bucket_slots;
        std::copy_n(st.pending_swa.batch_slots.data(), static_cast<std::size_t>(bs),
                    st.host_swa_flush_slots_pinned);
        std::copy_n(st.pending_swa.batch_accepted.data(), static_cast<std::size_t>(bs),
                    st.host_swa_flush_accepted_pinned);
        std::copy_n(st.pending_swa.batch_commits.data(), static_cast<std::size_t>(bs),
                    st.host_swa_flush_commits_pinned);
        CUDA_CHECK(cudaMemcpyAsync(st.dev_swa_flush_slots, st.host_swa_flush_slots_pinned,
                                   static_cast<std::size_t>(bs) * sizeof(kernels::SlotInput),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_swa_flush_accepted, st.host_swa_flush_accepted_pinned,
                                   static_cast<std::size_t>(bs) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_swa_flush_commits, st.host_swa_flush_commits_pinned,
                                   static_cast<std::size_t>(bs) * sizeof(kernels::SlotTreeCommit),
                                   cudaMemcpyHostToDevice, s));
        kernels_mg::swa_ring_commit_slots_layers(
            st.dev_swa_descs, st.num_swa, st.swa_ring_slot_stride_bytes, st.dev_swa_flush_slots,
            st.dev_swa_flush_accepted, st.dev_swa_flush_commits, bs, st.pending_swa.batch_max_rows,
            arch.sliding_window_tokens, arch.kv_heads, arch.head_dim, s);
        st.pending_swa.batch_active = false;
    }
}

void Runtime::allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                                  int initial_kv_pages, int checkpoint_slots, int max_verify_rows) {
    State& st = *state_;
    const ArchParams& arch = weights_->arch;
    const kv::Format fmt = cfg_.profile.precision.kv;
    const int pt = kernels::attn::k_kv_page_tokens;

    st.kv_fmt = fmt;
    st.num_swa = arch.num_sliding_layers();
    st.num_full = arch.num_full_layers();
    SEPPIA_CHECK(st.num_full <= kv::k_max_full_visits,
                 "muse_glimmer::allocate_state_core: num_full exceeds k_max_full_visits");
    st.max_slots = std::max(1, max_slots);
    st.checkpoint_slots = std::max(0, checkpoint_slots);
    const int total_slots = st.max_slots + st.checkpoint_slots;
    if (cfg_.use_pruned_unembed && model::PrunedHead::supports(weights_->lm_head)) {
        (void)st.pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts,
                                     stream_.get(), std::size_t{64} << 20,
                                     "muse_glimmer: pruned unembed skipped (low VRAM)",
                                     cfg_.vram_floor_bytes);
    }

    const bool vmm_ok = cuda::vmm_supported();
    const int res_pages = std::max(1, reserved_kv_pages);
    const int init_pages =
        std::clamp(initial_kv_pages > 0 ? initial_kv_pages : res_pages, 1, res_pages);
    st.max_kv_pages = res_pages;
    st.init_mapped_pages = vmm_ok ? init_pages : res_pages;
    st.mapped_kv_pages = st.init_mapped_pages;
    st.max_ctx = std::max(max_ctx_tokens, res_pages * pt);
    st.mapped_ctx = st.mapped_kv_pages * pt;
    st.init_mapped_ctx = st.mapped_ctx;
    st.max_pages_per_slot = math::ceil_div(st.max_ctx, pt);
    st.kv_grow_active = cfg_.kv_grow && vmm_ok && (st.init_mapped_pages < res_pages);
    ++st.kv_generation;

    const KvLayerBytes page_b = single_full_layer_kv_bytes(fmt, pt, arch);
    st.kv_k_page_stride = static_cast<int64_t>(page_b.k);
    st.kv_v_page_stride = static_cast<int64_t>(page_b.v);
    st.kv_aux_page_stride = static_cast<int64_t>(page_b.aux);

    const std::size_t res_k_bytes = static_cast<std::size_t>(res_pages) * page_b.k;
    const std::size_t res_v_bytes = static_cast<std::size_t>(res_pages) * page_b.v;
    const std::size_t res_aux_bytes = static_cast<std::size_t>(res_pages) * page_b.aux;
    const std::size_t init_k_bytes = static_cast<std::size_t>(init_pages) * page_b.k;
    const std::size_t init_v_bytes = static_cast<std::size_t>(init_pages) * page_b.v;
    const std::size_t init_aux_bytes = static_cast<std::size_t>(init_pages) * page_b.aux;

    auto init_heap = [&](cuda::Heap& h, std::size_t res_b, std::size_t init_b) -> void* {
        if (res_b == 0) return nullptr;
        h = cuda::vmm_supported() ? cuda::Heap{} : cuda::Heap::make_fallback();
        if (!h.is_fallback()) {
            h.reserve(res_b);
            const std::size_t chunk =
                std::max<std::size_t>(h.granularity_bytes(), std::size_t{2} << 20);
            h.grow(init_b, chunk);
            CUDA_CHECK(cudaMemsetAsync(h.base(), 0, h.mapped_bytes(), stream_.get()));
            return h.base();
        }
        void* p = h.alloc(res_b, k_align);
        CUDA_CHECK(cudaMemsetAsync(p, 0, res_b, stream_.get()));
        return p;
    };

    for (int f = 0; f < kv::k_max_full_visits; ++f) {
        st.kv_k_heaps[static_cast<std::size_t>(f)] = cuda::Heap{};
        st.kv_v_heaps[static_cast<std::size_t>(f)] = cuda::Heap{};
        st.kv_aux_heaps[static_cast<std::size_t>(f)] = cuda::Heap{};
        st.kv_k[f] = nullptr;
        st.kv_v[f] = nullptr;
        st.kv_aux[f] = nullptr;
    }
    st.kv_fixed_arena = cuda::Arena{};
    st.seal_stash_arena = cuda::Arena{};
    st.seal_kv_stash.fill(nullptr);
    st.swa_ring_arena = cuda::Arena{};
    st.swa_stash_arena = cuda::Arena{};
    st.slot_meta_arena = cuda::Arena{};
    st.fixed_io_arena = cuda::Arena{};
    st.decode_scratch = cuda::Arena{};
    st.prefill_chunk_cap = 0;

    for (int f = 0; f < st.num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        st.kv_k[fi] = init_heap(st.kv_k_heaps[fi], res_k_bytes, init_k_bytes);
        st.kv_v[fi] = init_heap(st.kv_v_heaps[fi], res_v_bytes, init_v_bytes);
        st.kv_aux[fi] = init_heap(st.kv_aux_heaps[fi], res_aux_bytes, init_aux_bytes);
    }

    if (kv::is_sealed(fmt) && st.num_full > 0) {
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(arch.kv_heads, arch.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(arch.kv_heads, arch.head_dim);
        st.sink_slot_stride = static_cast<int64_t>(math::align_up(sink_b, k_align));
        st.win_slot_stride = static_cast<int64_t>(math::align_up(win_b, k_align));
        const std::size_t sb =
            static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.sink_slot_stride);
        const std::size_t wb =
            static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.win_slot_stride);
        const std::size_t total_fixed = static_cast<std::size_t>(st.num_full) * 2u * (sb + wb);
        st.kv_fixed_arena = cuda::Arena(total_fixed);
        CUDA_CHECK(cudaMemsetAsync(st.kv_fixed_arena.data(), 0, total_fixed, stream_.get()));
        auto* p = static_cast<std::byte*>(st.kv_fixed_arena.data());
        for (int f = 0; f < st.num_full; ++f) {
            st.kv_k_sink[f] = p; p += sb;
            st.kv_v_sink[f] = p; p += sb;
            st.kv_k_win[f] = p; p += wb;
            st.kv_v_win[f] = p; p += wb;
        }
        const std::size_t seal_row_bytes =
            std::size_t{2} * static_cast<std::size_t>(arch.kv_heads) *
            static_cast<std::size_t>(arch.head_dim) * sizeof(uint16_t);
        const std::size_t seal_layer_bytes =
            math::align_up(static_cast<std::size_t>(k_max_step_rows) * seal_row_bytes, k_align);
        const std::size_t seal_stash_total =
            static_cast<std::size_t>(st.num_full) * seal_layer_bytes;
        st.seal_stash_arena = cuda::Arena(seal_stash_total);
        CUDA_CHECK(cudaMemsetAsync(st.seal_stash_arena.data(), 0, seal_stash_total, stream_.get()));
        auto* sbase = static_cast<std::byte*>(st.seal_stash_arena.data());
        for (int f = 0; f < st.num_full; ++f) {
            st.seal_kv_stash[static_cast<std::size_t>(f)] =
                sbase + static_cast<std::size_t>(f) * seal_layer_bytes;
        }
    } else {
        st.kv_fixed_arena = cuda::Arena{};
        st.seal_stash_arena = cuda::Arena{};
        st.seal_kv_stash.fill(nullptr);
        st.sink_slot_stride = 0;
        st.win_slot_stride = 0;
        for (int f = 0; f < kv::k_max_full_visits; ++f) {
            st.kv_k_sink[f] = nullptr;
            st.kv_v_sink[f] = nullptr;
            st.kv_k_win[f] = nullptr;
            st.kv_v_win[f] = nullptr;
        }
    }

    if (st.num_swa > 0) {
        const std::size_t single_ring_b = static_cast<std::size_t>(arch.sliding_window_tokens) *
                                          static_cast<std::size_t>(arch.kv_heads) *
                                          static_cast<std::size_t>(arch.head_dim) *
                                          sizeof(uint16_t);
        st.swa_ring_slot_stride_bytes = static_cast<int64_t>(single_ring_b);
        const std::size_t per_layer_all_slots =
            static_cast<std::size_t>(total_slots) * single_ring_b;
        const std::size_t total_swa_bytes =
            static_cast<std::size_t>(st.num_swa) * 2u * per_layer_all_slots;
        st.swa_ring_arena = cuda::Arena(total_swa_bytes);
        CUDA_CHECK(cudaMemsetAsync(st.swa_ring_arena.data(), 0, total_swa_bytes, stream_.get()));
        st.swa_k_ring.resize(static_cast<std::size_t>(st.num_swa));
        st.swa_v_ring.resize(static_cast<std::size_t>(st.num_swa));
        auto* p = static_cast<std::byte*>(st.swa_ring_arena.data());
        for (int s = 0; s < st.num_swa; ++s) {
            st.swa_k_ring[static_cast<std::size_t>(s)] = p;
            p += per_layer_all_slots;
            st.swa_v_ring[static_cast<std::size_t>(s)] = p;
            p += per_layer_all_slots;
        }

        st.swa_stash_max_rows = k_max_step_rows;
        const std::size_t stash_plane_b = math::align_up(
            static_cast<std::size_t>(st.swa_stash_max_rows) * static_cast<std::size_t>(arch.kv_dim()) *
                sizeof(uint16_t),
            k_align);
        const std::size_t desc_b = math::align_up(
            static_cast<std::size_t>(st.num_swa) * sizeof(kernels_mg::SwaLayerRingDesc), k_align);
        const std::size_t stash_total =
            static_cast<std::size_t>(st.num_swa) * 2u * stash_plane_b + desc_b +
            math::align_up(sizeof(kernels::TreeCommit), k_align) +
            math::align_up(k_max_active_slots * sizeof(kernels::SlotInput), k_align) +
            math::align_up(k_max_active_slots * sizeof(int32_t), k_align) +
            math::align_up(k_max_active_slots * sizeof(kernels::SlotTreeCommit), k_align);
        st.swa_stash_arena = cuda::Arena(stash_total);
        CUDA_CHECK(cudaMemsetAsync(st.swa_stash_arena.data(), 0, stash_total, stream_.get()));
        st.swa_k_stash.resize(static_cast<std::size_t>(st.num_swa));
        st.swa_v_stash.resize(static_cast<std::size_t>(st.num_swa));
        auto* sp = static_cast<std::byte*>(st.swa_stash_arena.data());
        for (int s = 0; s < st.num_swa; ++s) {
            st.swa_k_stash[static_cast<std::size_t>(s)] = sp;
            sp += stash_plane_b;
            st.swa_v_stash[static_cast<std::size_t>(s)] = sp;
            sp += stash_plane_b;
        }
        st.dev_swa_descs = reinterpret_cast<kernels_mg::SwaLayerRingDesc*>(sp);
        sp += desc_b;
        st.dev_swa_flush_commit = reinterpret_cast<kernels::TreeCommit*>(sp);
        sp += math::align_up(sizeof(kernels::TreeCommit), k_align);
        st.dev_swa_flush_slots = reinterpret_cast<kernels::SlotInput*>(sp);
        sp += math::align_up(k_max_active_slots * sizeof(kernels::SlotInput), k_align);
        st.dev_swa_flush_accepted = reinterpret_cast<int32_t*>(sp);
        sp += math::align_up(k_max_active_slots * sizeof(int32_t), k_align);
        st.dev_swa_flush_commits = reinterpret_cast<kernels::SlotTreeCommit*>(sp);

        std::vector<kernels_mg::SwaLayerRingDesc> h_descs(static_cast<std::size_t>(st.num_swa));
        for (int s = 0; s < st.num_swa; ++s) {
            const auto si = static_cast<std::size_t>(s);
            h_descs[si] = kernels_mg::SwaLayerRingDesc{
                .k_stash = st.swa_k_stash[si],
                .v_stash = st.swa_v_stash[si],
                .k_ring_base = st.swa_k_ring[si],
                .v_ring_base = st.swa_v_ring[si],
            };
        }
        CUDA_CHECK(cudaMemcpyAsync(st.dev_swa_descs, h_descs.data(),
                                   h_descs.size() * sizeof(kernels_mg::SwaLayerRingDesc),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }

    {
        st.host_slot_pages.assign(static_cast<std::size_t>(st.max_slots), {});
        st.host_slot_pos.assign(static_cast<std::size_t>(st.max_slots), 0);

        Bump mb;
        const std::size_t bt_off = model::bump_offset(
            mb, static_cast<std::size_t>(st.max_slots) *
                    static_cast<std::size_t>(st.max_pages_per_slot) * sizeof(int32_t));
        const std::size_t btok_off = model::bump_offset(mb, k_max_step_rows * sizeof(int32_t));
        const std::size_t btree_off =
            model::bump_offset(mb, kernels::k_max_batch_tree_slots * sizeof(kernels::TreeSpec));
        const int bl_rows =
            st.max_slots > 1
                ? static_cast<int>(pick_step_row_bucket(
                      std::clamp(std::max({st.max_slots, max_verify_rows, k_max_decode_m}),
                                 k_max_decode_m, k_max_spec_verify_rows)))
                : k_max_decode_m;
        const std::size_t blog_off = model::bump_offset(
            mb, static_cast<std::size_t>(bl_rows) * static_cast<std::size_t>(model_.vocab_size) *
                    sizeof(float));
        st.slot_meta_arena = cuda::Arena(mb.offset);
        CUDA_CHECK(cudaMemsetAsync(st.slot_meta_arena.data(), 0, mb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(st.slot_meta_arena.data());
        st.dev_block_tables = reinterpret_cast<int32_t*>(base + bt_off);
        st.dev_batch_tokens = reinterpret_cast<int32_t*>(base + btok_off);
        st.dev_batch_slot_trees = reinterpret_cast<kernels::TreeSpec*>(base + btree_off);
        st.dev_batch_logits = reinterpret_cast<float*>(base + blog_off);
        st.batch_logits_rows = bl_rows;
    }

    {
        const int v = model_.vocab_size;
        st.bitmask_words = math::ceil_div(v, 32);
        st.bitmask_stride_words = math::align_up(st.bitmask_words, 8);
        const auto head_ws = kernels::head::workspace_bytes(k_max_step_rows);
        st.head_scratch_bytes = std::max<std::size_t>(head_ws.scratch_bytes, 4096);
        st.head_counter_bytes = std::max<std::size_t>(head_ws.counter_bytes, 256);

        Bump fb;
        const std::size_t in_off = model::bump_offset(fb, sizeof(StepInDev));
        const std::size_t swa_pos_off = model::bump_offset(fb, 2u * sizeof(int64_t));
        const std::size_t emb_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t));
        const std::size_t yf_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t));
        const std::size_t log_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(v) * sizeof(float));
        const std::size_t arg_off = model::bump_offset(fb, k_max_step_rows * sizeof(int32_t));
        const std::size_t topk_id_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       kernels::head::pruned::k_max_top_k * sizeof(int32_t));
        const std::size_t topk_val_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       kernels::head::pruned::k_max_top_k * sizeof(float));
        const std::size_t acc_off = model::bump_offset(fb, sizeof(kernels::head::AcceptResult));
        const std::size_t hws_off = model::bump_offset(fb, st.head_scratch_bytes);
        const std::size_t hcnt_off = model::bump_offset(fb, st.head_counter_bytes);
        const std::size_t vprob_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(v) * sizeof(float));
        const std::size_t vres_off =
            model::bump_offset(fb, static_cast<std::size_t>(v) * sizeof(float));
        const std::size_t prop_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) * sizeof(int32_t));
        const std::size_t bm_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(st.bitmask_stride_words) *
                                       sizeof(uint32_t));
        const std::size_t pen_off = model::bump_offset(fb, models::penalty_dev_bytes(v));
        const std::size_t tspec_off = model::bump_offset(fb, sizeof(kernels::TreeSpec));
        const std::size_t tcom_off = model::bump_offset(fb, sizeof(kernels::TreeCommit));
        const std::size_t temit_off =
            model::bump_offset(fb, kernels::k_max_commit_tokens * sizeof(int32_t));

        st.fixed_io_arena = cuda::Arena(fb.offset);
        CUDA_CHECK(cudaMemsetAsync(st.fixed_io_arena.data(), 0, fb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(st.fixed_io_arena.data());
        st.step_in_dev = reinterpret_cast<StepInDev*>(base + in_off);
        st.dev_swa_staged_pos = reinterpret_cast<int64_t*>(base + swa_pos_off);
        st.dev_embed_stage = reinterpret_cast<__nv_bfloat16*>(base + emb_off);
        st.dev_y_final = reinterpret_cast<__nv_bfloat16*>(base + yf_off);
        st.dev_logits = reinterpret_cast<float*>(base + log_off);
        st.dev_argmax = reinterpret_cast<int32_t*>(base + arg_off);
        st.dev_topk_ids = reinterpret_cast<int32_t*>(base + topk_id_off);
        st.dev_topk_vals = reinterpret_cast<float*>(base + topk_val_off);
        st.dev_accept = reinterpret_cast<kernels::head::AcceptResult*>(base + acc_off);
        st.head_scratch = base + hws_off;
        st.head_counters = reinterpret_cast<uint32_t*>(base + hcnt_off);
        st.verify_probs = reinterpret_cast<float*>(base + vprob_off);
        st.verify_resid = reinterpret_cast<float*>(base + vres_off);
        st.dev_prop_tokens = reinterpret_cast<int32_t*>(base + prop_off);
        st.dev_bitmask = reinterpret_cast<uint32_t*>(base + bm_off);
        models::bind_penalty_dev(base + pen_off, v, st.penalty_buf);
        st.dev_tree_spec = reinterpret_cast<kernels::TreeSpec*>(base + tspec_off);
        st.dev_tree_commit = reinterpret_cast<kernels::TreeCommit*>(base + tcom_off);
        st.dev_tree_emitted = reinterpret_cast<int32_t*>(base + temit_off);

        st.step_io.allocate(false);

        Bump pb;
        const std::size_t out_tok_off = model::bump_offset(pb, sizeof(int32_t) * k_max_step_rows);
        const std::size_t batch_tok_off = model::bump_offset(pb, sizeof(int32_t) * k_max_step_rows);
        const std::size_t h_acc_off = model::bump_offset(pb, sizeof(kernels::head::AcceptResult));
        const std::size_t h_tcom_off = model::bump_offset(pb, sizeof(kernels::TreeCommit));
        const std::size_t h_temit_off =
            model::bump_offset(pb, sizeof(int32_t) * kernels::k_max_commit_tokens);
        const std::size_t h_btrees_off =
            model::bump_offset(pb, sizeof(kernels::TreeSpec) * kernels::k_max_batch_tree_slots);
        const std::size_t h_swa_com_off = model::bump_offset(pb, sizeof(kernels::TreeCommit));
        const std::size_t h_swa_sl_off =
            model::bump_offset(pb, sizeof(kernels::SlotInput) * k_max_active_slots);
        const std::size_t h_swa_acc_off =
            model::bump_offset(pb, sizeof(int32_t) * k_max_active_slots);
        const std::size_t h_swa_cms_off =
            model::bump_offset(pb, sizeof(kernels::SlotTreeCommit) * k_max_active_slots);
        const std::size_t h_ring_off =
            model::bump_offset(pb, sizeof(int32_t) * k_pinned_h2d_i32_ring_cap);
        const std::size_t h_bm_off =
            model::bump_offset(pb, static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(st.bitmask_stride_words) *
                                       sizeof(uint32_t));
        const std::size_t h_pen_off = model::bump_offset(pb, models::penalty_host_bytes());
        auto pinned_opt = cuda::try_pin(pb.offset);
        SEPPIA_CHECK(pinned_opt.has_value(),
                     "muse_glimmer::allocate_state_core: failed to pin host IO buffer");
        st.io_pinned = std::move(*pinned_opt);
        auto* hp = static_cast<std::byte*>(st.io_pinned.data());
        st.host_out_token_pinned = reinterpret_cast<int32_t*>(hp + out_tok_off);
        st.host_batch_tokens_pinned = reinterpret_cast<int32_t*>(hp + batch_tok_off);
        st.host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(hp + h_acc_off);
        st.host_tree_commit_pinned = reinterpret_cast<kernels::TreeCommit*>(hp + h_tcom_off);
        st.host_tree_emitted_pinned = reinterpret_cast<int32_t*>(hp + h_temit_off);
        st.host_batch_slot_trees_pinned = reinterpret_cast<kernels::TreeSpec*>(hp + h_btrees_off);
        st.host_swa_flush_commit_pinned = reinterpret_cast<kernels::TreeCommit*>(hp + h_swa_com_off);
        st.host_swa_flush_slots_pinned = reinterpret_cast<kernels::SlotInput*>(hp + h_swa_sl_off);
        st.host_swa_flush_accepted_pinned = reinterpret_cast<int32_t*>(hp + h_swa_acc_off);
        st.host_swa_flush_commits_pinned =
            reinterpret_cast<kernels::SlotTreeCommit*>(hp + h_swa_cms_off);
        st.host_h2d_i32_ring_pinned = reinterpret_cast<int32_t*>(hp + h_ring_off);
        st.host_h2d_i32_ring_pos = 0;
        st.host_bitmask_pinned = reinterpret_cast<uint32_t*>(hp + h_bm_off);
        models::bind_penalty_host(hp + h_pen_off, st.penalty_buf);
    }

    st.batch_sampler.init(model_.vocab_size, st.max_slots, st.batch_logits_rows, stream_.get(),
                          0.0f, kernels::head::pruned::k_max_batch_rows,
                          kernels::head::pruned::k_max_top_k);

    cuda::sync_setup(stream_.get());
    measure_and_alloc_decode_scratch();
}

void Runtime::ensure_mapped_ctx(int needed_tokens) {
    State& st = *state_;
    if (needed_tokens <= st.mapped_ctx) return;
    SEPPIA_CHECK(needed_tokens <= st.max_ctx, "muse_glimmer: sequence exceeds max_ctx_tokens");
    const int pt = kernels::attn::k_kv_page_tokens;
    const int target_pages = std::min(st.max_kv_pages, math::ceil_div(needed_tokens, pt));
    (void)grow_kv_pages(target_pages);
}

BatchSpec Runtime::batch_spec() const noexcept {
    const State& st = *state_;
    const ArchParams& arch = weights_->arch;
    const int pt = kernels::attn::k_kv_page_tokens;
    const std::size_t page_b =
        static_cast<std::size_t>(st.num_full) * single_full_layer_kv_bytes(st.kv_fmt, pt, arch).sum();
    std::size_t ckpt_b = swa_ring_slot_bytes(arch);
    if (kv::is_sealed(st.kv_fmt)) {
        ckpt_b += static_cast<std::size_t>(st.num_full) *
                  (2u * kernels::attn::gqa_seal_sink_bytes(arch.kv_heads, arch.head_dim) +
                   2u * kernels::attn::gqa_seal_win_bytes(arch.kv_heads, arch.head_dim));
    }
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, st.max_pages_per_slot)) * sizeof(int32_t);
    const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t slot_b = ckpt_b + sampler_slot_b + bt_b + logits_b;
    const int reported_max_slots = st.batch_pool_initialized ? st.max_slots : 32;
    const BranchMode branch_mode = batch_branch_mode(st.num_swa, st.kv_fmt);
    const int reported_ckpt_slots = batch_checkpoint_slots(
        st.batch_pool_initialized, st.checkpoint_slots, st.num_swa, st.kv_fmt);
    const int reported_verify_rows =
        st.batch_pool_initialized ? std::min(st.batch_logits_rows, k_max_spec_verify_rows)
                                  : k_max_spec_verify_rows;
    return BatchSpec{
        .branch_mode = branch_mode,
        .page_tokens = pt,
        .min_prefix_align_tokens = pt,
        .max_slots = reported_max_slots,
        .recommended_max_slots = std::min(reported_max_slots, 32),
        .max_kv_pages = st.max_kv_pages,
        .mapped_kv_pages = st.mapped_kv_pages,
        .checkpoint_slots = reported_ckpt_slots,
        .kv_page_bytes = page_b,
        .slot_state_bytes = slot_b,
        .checkpoint_bytes = ckpt_b,
        .max_neural_spec_slots =
            (drafter_ != nullptr) ? drafter_->slot_caps().max_neural_slots : 0,
        .max_suffix_spec_slots = reported_max_slots,
        .max_spec_verify_rows = reported_verify_rows,
        .spec_verify_row_bytes = models::Sampler::per_verify_row_bytes(model_.vocab_size),
        .packed_prefill_cap_tokens = 0,
        .has_offloaded_experts = false,
        .supports_device_drafts = (weights_ != nullptr && !weights_->embed_on_host),
        .supports_batch_trees = (weights_ != nullptr && !weights_->embed_on_host &&
                                 st.dev_batch_slot_trees != nullptr &&
                                 (!kv::is_sealed(st.kv_fmt) || st.num_full == 0 ||
                                  st.seal_kv_stash[0] != nullptr)),
    };
}

void Runtime::init_batch_pool(const PoolConfig& cfg) {
    flush_pending_swa_if_needed(stream_.get());
    invalidate_step_graphs();
    const int pt = kernels::attn::k_kv_page_tokens;
    const int res_pages = std::max(1, cfg.reserved_kv_pages);
    const int init_pages = cfg.initial_kv_pages > 0 ? cfg.initial_kv_pages : res_pages;
    allocate_state_core(res_pages * pt, std::max(1, cfg.max_slots), res_pages, init_pages,
                        cfg.checkpoint_slots, cfg.max_spec_verify_rows);
    state_->batch_pool_initialized = true;
    ensure_taps_buffers();
}

void Runtime::ensure_taps_buffers() {
    if (state_ == nullptr || drafter_ == nullptr || num_taps_ <= 0) return;
    const int need_rows = std::max(k_max_step_rows, state_->batch_logits_rows);
    if (state_->dev_taps != nullptr && state_->dev_taps_max_rows >= need_rows &&
        state_->dev_taps_num_taps == num_taps_) {
        return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(num_taps_) *
                                  static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const std::size_t taps_b =
        math::align_up(static_cast<std::size_t>(need_rows) * row_bytes, k_align);
    state_->taps_arena = cuda::Arena(taps_b);
    CUDA_CHECK(cudaMemsetAsync(state_->taps_arena.data(), 0, taps_b, stream_.get()));
    state_->dev_taps = static_cast<__nv_bfloat16*>(state_->taps_arena.data());
    state_->dev_taps_max_rows = need_rows;
    state_->dev_taps_num_taps = num_taps_;
}

void Runtime::ensure_prefill_taps_cap(int rows) {
    if (state_ == nullptr || drafter_ == nullptr || num_taps_ <= 0 || rows <= 0) return;
    if (state_->dev_prefill_taps != nullptr && state_->dev_prefill_taps_cap_rows >= rows) return;
    const std::size_t bytes = static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(num_taps_) *
                              static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    state_->prefill_taps_arena = cuda::Arena(bytes);
    state_->dev_prefill_taps = static_cast<__nv_bfloat16*>(state_->prefill_taps_arena.data());
    state_->dev_prefill_taps_cap_rows = rows;
}

int Runtime::grow_kv_pages(int target_pages) {
    State& st = *state_;
    target_pages = std::clamp(target_pages, 1, st.max_kv_pages);
    if (target_pages <= st.mapped_kv_pages || st.num_full == 0 ||
        st.kv_k_heaps[0].is_fallback()) {
        return st.mapped_kv_pages;
    }
    const int prev_pages = st.mapped_kv_pages;
    const KvLayerBytes page_b =
        single_full_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, weights_->arch);
    const std::size_t prev_k = static_cast<std::size_t>(prev_pages) * page_b.k;
    const std::size_t prev_v = static_cast<std::size_t>(prev_pages) * page_b.v;
    const std::size_t prev_aux = static_cast<std::size_t>(prev_pages) * page_b.aux;
    const std::size_t target_k = static_cast<std::size_t>(target_pages) * page_b.k;
    const std::size_t target_v = static_cast<std::size_t>(target_pages) * page_b.v;
    const std::size_t target_aux = static_cast<std::size_t>(target_pages) * page_b.aux;

    const std::size_t delta_bytes =
        static_cast<std::size_t>(st.num_full) *
        ((target_k - prev_k) + (target_v - prev_v) + (target_aux - prev_aux));
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        if (free_bytes < cfg_.vram_floor_bytes + delta_bytes) {
            perf::state().note("kv_grow_vram_floor",
                               "muse_glimmer: kv grow stopped at VRAM floor");
            return st.mapped_kv_pages;
        }
    } else {
        (void)cudaGetLastError();
    }

    int rolled_layers = 0;
    try {
        for (int f = 0; f < st.num_full; ++f) {
            rolled_layers = f + 1;
            const auto fi = static_cast<std::size_t>(f);
            const std::size_t chunk =
                std::max<std::size_t>(st.kv_k_heaps[fi].granularity_bytes(), std::size_t{2} << 20);
            grow_and_zero_heap(st.kv_k_heaps[fi], st.kv_k[fi], target_k, chunk, stream_.get(),
                               &st.kv_reservoir);
            grow_and_zero_heap(st.kv_v_heaps[fi], st.kv_v[fi], target_v, chunk, stream_.get(),
                               &st.kv_reservoir);
            grow_and_zero_heap(st.kv_aux_heaps[fi], st.kv_aux[fi], target_aux, chunk, stream_.get(),
                               &st.kv_reservoir);
        }
    } catch (...) {
        (void)cudaGetLastError();
        for (int f = 0; f < rolled_layers; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (!st.kv_k_heaps[fi].is_fallback()) {
                (void)cuda::vmm_shrink_elastic(st.kv_k_heaps[fi], prev_k, nullptr,
                                               &st.kv_reservoir);
                (void)cuda::vmm_shrink_elastic(st.kv_v_heaps[fi], prev_v, nullptr,
                                               &st.kv_reservoir);
                if (page_b.aux > 0) {
                    (void)cuda::vmm_shrink_elastic(st.kv_aux_heaps[fi], prev_aux, nullptr,
                                                   &st.kv_reservoir);
                }
            }
        }
        perf::state().note("kv_grow_oom_rollback",
                           "muse_glimmer: kv grow OOM rolled back to previous mapped pages");
        return st.mapped_kv_pages;
    }

    st.mapped_kv_pages = target_pages;
    st.mapped_ctx = target_pages * kernels::attn::k_kv_page_tokens;
    ++st.kv_generation;
    invalidate_step_graphs();
    return st.mapped_kv_pages;
}

int Runtime::shrink_kv_pages(int target_pages) {
    State& st = *state_;
    flush_pending_swa_if_needed(stream_.get());
    if (st.num_full == 0 || st.kv_k_heaps[0].is_fallback()) {
        return st.mapped_kv_pages;
    }
    const int min_pages = std::max(1, st.init_mapped_pages);
    target_pages = std::clamp(target_pages, min_pages, st.max_kv_pages);
    if (target_pages >= st.mapped_kv_pages) return st.mapped_kv_pages;
    cuda::sync_setup(stream_.get());
    const KvLayerBytes page_b =
        single_full_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, weights_->arch);
    for (int f = 0; f < st.num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (!st.kv_k_heaps[fi].is_fallback()) {
            (void)cuda::vmm_shrink_elastic(st.kv_k_heaps[fi],
                                           static_cast<std::size_t>(target_pages) * page_b.k,
                                           nullptr, &st.kv_reservoir);
            (void)cuda::vmm_shrink_elastic(st.kv_v_heaps[fi],
                                           static_cast<std::size_t>(target_pages) * page_b.v,
                                           nullptr, &st.kv_reservoir);
            if (page_b.aux > 0) {
                (void)cuda::vmm_shrink_elastic(st.kv_aux_heaps[fi],
                                               static_cast<std::size_t>(target_pages) * page_b.aux,
                                               nullptr, &st.kv_reservoir);
            }
        }
    }
    st.mapped_kv_pages = target_pages;
    st.mapped_ctx = target_pages * kernels::attn::k_kv_page_tokens;
    ++st.kv_generation;
    invalidate_step_graphs();
    return st.mapped_kv_pages;
}

void Runtime::reset_state() {
    reset_slot(0);
    state_->cur_pos = 0;
}

void Runtime::reset_slot(int32_t slot_id) {
    State& st = *state_;
    Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    if (slot_id < 0 || slot_id >= st.max_slots + st.checkpoint_slots) return;
    if (st.num_swa > 0 && st.swa_ring_slot_stride_bytes > 0) {
        const std::size_t ring_b = static_cast<std::size_t>(st.swa_ring_slot_stride_bytes);
        const int64_t off = static_cast<int64_t>(slot_id) * st.swa_ring_slot_stride_bytes;
        for (int swa = 0; swa < st.num_swa; ++swa) {
            const auto si = static_cast<std::size_t>(swa);
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.swa_k_ring[si]) + off, 0, ring_b,
                                       s));
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.swa_v_ring[si]) + off, 0, ring_b,
                                       s));
        }
    }
    if (kv::is_sealed(st.kv_fmt) && st.num_full > 0) {
        const ArchParams& arch = weights_->arch;
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(arch.kv_heads, arch.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(arch.kv_heads, arch.head_dim);
        const int64_t so = static_cast<int64_t>(slot_id) * st.sink_slot_stride;
        const int64_t wo = static_cast<int64_t>(slot_id) * st.win_slot_stride;
        for (int f = 0; f < st.num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (st.kv_k_sink[fi] != nullptr && sink_b > 0) {
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_k_sink[fi]) + so, 0,
                                           sink_b, s));
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_v_sink[fi]) + so, 0,
                                           sink_b, s));
            }
            if (st.kv_k_win[fi] != nullptr && win_b > 0) {
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_k_win[fi]) + wo, 0,
                                           win_b, s));
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_v_win[fi]) + wo, 0,
                                           win_b, s));
            }
        }
    }
    if (slot_id < st.max_slots) {
        st.host_slot_pages[static_cast<std::size_t>(slot_id)].clear();
        st.host_slot_pos[static_cast<std::size_t>(slot_id)] = 0;
    }
}

void Runtime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    State& st = *state_;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < st.max_slots,
                 "muse_glimmer::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= st.max_pages_per_slot,
                 "muse_glimmer::set_slot_pages: page_ids exceeds max_pages_per_slot");
    st.host_slot_pages[static_cast<std::size_t>(slot_id)].assign(page_ids.begin(), page_ids.end());
    if (!page_ids.empty()) {
        int32_t* dst =
            st.dev_block_tables + static_cast<int64_t>(slot_id) * st.max_pages_per_slot;
        upload_i32_pinned(dst, page_ids, stream_.get());
    }
}

void Runtime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                 std::span<const int32_t> history_tokens) {
    state_->batch_sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Runtime::copy_slot(SlotRef dst, SlotRef src) {
    State& st = *state_;
    Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    const int dst_id = dst.kind == SlotKind::checkpoint ? (st.max_slots + dst.id) : dst.id;
    const int src_id = src.kind == SlotKind::checkpoint ? (st.max_slots + src.id) : src.id;
    SEPPIA_CHECK(dst_id >= 0 && dst_id < st.max_slots + st.checkpoint_slots && src_id >= 0 &&
                     src_id < st.max_slots + st.checkpoint_slots,
                 "muse_glimmer::copy_slot: slot_id out of range");
    if (dst_id == src_id) return;
    if (st.num_swa > 0 && st.swa_ring_slot_stride_bytes > 0) {
        const std::size_t ring_b = static_cast<std::size_t>(st.swa_ring_slot_stride_bytes);
        const int64_t doff = static_cast<int64_t>(dst_id) * st.swa_ring_slot_stride_bytes;
        const int64_t soff = static_cast<int64_t>(src_id) * st.swa_ring_slot_stride_bytes;
        for (int swa = 0; swa < st.num_swa; ++swa) {
            const auto si = static_cast<std::size_t>(swa);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.swa_k_ring[si]) + doff,
                                       static_cast<const std::byte*>(st.swa_k_ring[si]) + soff,
                                       ring_b, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.swa_v_ring[si]) + doff,
                                       static_cast<const std::byte*>(st.swa_v_ring[si]) + soff,
                                       ring_b, cudaMemcpyDeviceToDevice, s));
        }
    }
    if (kv::is_sealed(st.kv_fmt) && st.num_full > 0) {
        const ArchParams& arch = weights_->arch;
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(arch.kv_heads, arch.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(arch.kv_heads, arch.head_dim);
        const int64_t ds = static_cast<int64_t>(dst_id) * st.sink_slot_stride;
        const int64_t ss = static_cast<int64_t>(src_id) * st.sink_slot_stride;
        const int64_t dw = static_cast<int64_t>(dst_id) * st.win_slot_stride;
        const int64_t sw = static_cast<int64_t>(src_id) * st.win_slot_stride;
        for (int f = 0; f < st.num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (st.kv_k_sink[fi] != nullptr && sink_b > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_k_sink[fi]) + ds,
                                           static_cast<const std::byte*>(st.kv_k_sink[fi]) + ss,
                                           sink_b, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_v_sink[fi]) + ds,
                                           static_cast<const std::byte*>(st.kv_v_sink[fi]) + ss,
                                           sink_b, cudaMemcpyDeviceToDevice, s));
            }
            if (st.kv_k_win[fi] != nullptr && win_b > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_k_win[fi]) + dw,
                                           static_cast<const std::byte*>(st.kv_k_win[fi]) + sw,
                                           win_b, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_v_win[fi]) + dw,
                                           static_cast<const std::byte*>(st.kv_v_win[fi]) + sw,
                                           win_b, cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

void Runtime::copy_kv_pages(std::span<const int32_t> dst_pages,
                            std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(),
                 "muse_glimmer::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    State& st = *state_;
    const KvLayerBytes pb =
        single_full_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, weights_->arch);
    Stream s = stream_.get();
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        SEPPIA_CHECK(dst_pid >= 0 && dst_pid < st.mapped_kv_pages && src_pid >= 0 &&
                         src_pid < st.mapped_kv_pages,
                     "muse_glimmer::copy_kv_pages: page_id out of range");
        if (dst_pid == src_pid) continue;
        const auto du = static_cast<std::size_t>(dst_pid);
        const auto su = static_cast<std::size_t>(src_pid);
        for (int f = 0; f < st.num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (pb.k > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_k[fi]) + du * pb.k,
                                           static_cast<const std::byte*>(st.kv_k[fi]) + su * pb.k,
                                           pb.k, cudaMemcpyDeviceToDevice, s));
            }
            if (pb.v > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_v[fi]) + du * pb.v,
                                           static_cast<const std::byte*>(st.kv_v[fi]) + su * pb.v,
                                           pb.v, cudaMemcpyDeviceToDevice, s));
            }
            if (pb.aux > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_aux[fi]) + du * pb.aux,
                                           static_cast<const std::byte*>(st.kv_aux[fi]) +
                                               su * pb.aux,
                                           pb.aux, cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

void Runtime::prepare_page_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    if (state_slot.has_value()) {
        flush_pending_swa_if_needed(stream);
    }
}

bool Runtime::describe_page_segments(std::span<const int32_t> page_ids,
                                     std::optional<SlotRef> state_slot,
                                     cuda::PackPlan& plan) const {
    describe_muse_glimmer_segments(*state_, weights_->arch, page_ids, state_slot, plan);
    return true;
}

std::size_t Runtime::pack_pages(std::span<const int32_t> page_ids,
                                std::optional<SlotRef> state_slot, void* dst_dev,
                                std::size_t dst_cap_bytes, std::size_t byte_offset,
                                Stream aux_stream) {
    return pack_runtime_pages(*this, state_->park_dma, page_ids, state_slot, dst_dev, dst_cap_bytes,
                              byte_offset, aux_stream);
}

void Runtime::unpack_pages(std::span<const int32_t> page_ids, std::optional<SlotRef> state_slot,
                           const void* src_dev, std::size_t src_bytes, std::size_t byte_offset,
                           Stream aux_stream) {
    unpack_runtime_pages(*this, state_->park_dma, page_ids, state_slot, src_dev, src_bytes,
                         byte_offset, aux_stream);
}

bool Runtime::sleep_to_ram(std::size_t ram_floor_bytes) {
    flush_pending_swa_if_needed(stream_.get());
    invalidate_step_graphs();
    if (vision_) vision_->release_scratch();
    if (!weights_->heap.can_park_to_host()) return false;
    return weights_->heap.park_to_host(stream_.get(), ram_floor_bytes);
}

std::size_t Runtime::vision_encode_scratch_bytes(
    std::span<const PromptImage> images) const noexcept {
    if (images.empty() || vision_ == nullptr) return 0;
    const image::GridSpec gs = vision_grid();
    std::size_t out_bytes = 0;
    for (const PromptImage& img : images) {
        if (img.height_px <= 0 || img.width_px <= 0) continue;
        const int toks = gs.tokens(img.height_px, img.width_px);
        out_bytes = vram::sat_add(out_bytes, static_cast<std::size_t>(std::max(0, toks)) *
                                                 static_cast<std::size_t>(model_.hidden) *
                                                 sizeof(uint16_t));
    }
    const std::size_t peak = vision_->is_resident() ? (std::size_t{128} << 20)
                                                    : k_vision_dynamic_peak_bytes;
    return vram::sat_add(out_bytes, peak);
}

bool Runtime::wake_from_ram() {
    if (!weights_->heap.is_parked()) return true;
    return weights_->heap.restore_from_host(stream_.get());
}

void Runtime::clear_caches() {
    invalidate_step_graphs();
    if (vision_) vision_->release_scratch();
}

KvMemoryStats Runtime::kv_memory_stats() const noexcept {
    const State& st = *state_;
    std::size_t committed = st.swa_ring_arena.capacity_bytes();
    std::size_t reserved = st.swa_ring_arena.capacity_bytes();
    for (int f = 0; f < st.num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        committed += st.kv_k_heaps[fi].mapped_bytes() + st.kv_v_heaps[fi].mapped_bytes() +
                     st.kv_aux_heaps[fi].mapped_bytes();
        reserved += st.kv_k_heaps[fi].reserved_bytes() + st.kv_v_heaps[fi].reserved_bytes() +
                    st.kv_aux_heaps[fi].reserved_bytes();
    }
    return KvMemoryStats{committed, reserved};
}

}  // namespace seppia::models::muse_glimmer
