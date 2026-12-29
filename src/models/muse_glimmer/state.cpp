#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"
#include "vision/layout.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "weights/layout.h"
#include "seppia/mem.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

constexpr std::size_t k_align = weights::k_align_bytes;
constexpr uint32_t k_state_bundle_magic = 0x4D53474Cu;
constexpr uint32_t k_state_bundle_schema_version = 1u;
constexpr std::size_t k_slot_metadata_words = 6u;

}  // namespace

models::ElasticKvArgs Model::make_elastic_kv_args(std::span<const Stream> aux_streams) {
    const bool is_wddm = cfg_.facts.is_wddm;
    const std::optional<std::size_t> retry_floor =
        cfg_.has_user_vram_limit
            ? std::nullopt
            : std::optional<std::size_t>{
                  mem::steady_floor_bytes(is_wddm, cfg_.facts.vram_bytes)};
    return models::ElasticKvArgs{
        .moe_cache = nullptr,
        .spill_moe = nullptr,
        .model = this,
        .drafter = drafter_,
        .stream = stream_.get(),
        .aux_sync_streams = aux_streams,
        .vram_floor_bytes = cfg_.vram_floor_bytes,
        .retry_vram_floor_bytes = retry_floor,
        .elastic_headroom_bytes = 0,
        .is_wddm = is_wddm,
        .log_prefix = "muse_glimmer",
    };
}

void Model::upload_i32_pinned(int32_t* dst_dev, std::span<const int32_t> src_host, Stream s) {
    if (src_host.empty()) return;
    SEPPIA_CHECK(dst_dev != nullptr && host_h2d_i32_ring_pinned_ != nullptr,
                 "muse_glimmer::upload_i32_pinned: uninitialized staging buffer");
    std::size_t off = 0;
    const std::size_t total = src_host.size();
    while (off < total) {
        const int take = static_cast<int>(std::min<std::size_t>(
            total - off, static_cast<std::size_t>(k_pinned_h2d_i32_ring_cap)));
        if (host_h2d_i32_ring_pos_ + take > k_pinned_h2d_i32_ring_cap) {
            cuda::sync_download(s);
            host_h2d_i32_ring_pos_ = 0;
        }
        int32_t* const stage = host_h2d_i32_ring_pinned_ + host_h2d_i32_ring_pos_;
        std::copy_n(src_host.data() + off, static_cast<std::size_t>(take), stage);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev + off, stage,
                                   static_cast<std::size_t>(take) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        host_h2d_i32_ring_pos_ += take;
        off += static_cast<std::size_t>(take);
    }
}

void Model::flush_pending_swa_if_needed(Stream s) {
    if (!pending_swa_.has_pending()) return;
    if (const auto up = pending_swa_.take_solo(s)) {
        if (num_swa_ <= 0 || up->count <= 0) return;
        const bool use_tree_path =
            up->commit_dev != nullptr && up->count <= seppia::kernels::k_max_tree_nodes;
        kernels::swa_ring_commit_layers(
            dev_swa_descs_, num_swa_, up->pos0, nullptr, up->count,
            use_tree_path ? up->commit_dev : nullptr, arch_.sliding_window_tokens,
            arch_.kv_heads, arch_.head_dim, s);
    } else if (const auto batch = pending_swa_.take_batch(s)) {
        if (num_swa_ <= 0 || batch->bucket_slots <= 0) return;
        kernels::swa_ring_commit_slots_layers(
            dev_swa_descs_, num_swa_, swa_ring_slot_stride_bytes_, batch->slots_dev,
            batch->accepted_dev, batch->commits_dev, batch->bucket_slots, batch->max_rows,
            arch_.sliding_window_tokens, arch_.kv_heads, arch_.head_dim, s);
    }
}

spec::GqaCommitTarget Model::make_gqa_commit_target() const noexcept {
    return spec::GqaCommitTarget{
        .format = kv_.format,
        .num_full_layers = kv_.num_layers,
        .shape = seppia::kernels::attn::GqaShape{arch_.q_heads, arch_.kv_heads, arch_.head_dim},
        .kv_k = kv_.k_ptrs.data(),
        .kv_v = kv_.v_ptrs.data(),
        .kv_aux = kv_.aux_ptrs.data(),
        .kv_k_sink = kv_.k_sink_ptrs.data(),
        .kv_v_sink = kv_.v_sink_ptrs.data(),
        .kv_k_win = kv_.k_win_ptrs.data(),
        .kv_v_win = kv_.v_win_ptrs.data(),
        .seal_kv_stash = kv::is_sealed(kv_.format) ? seal_kv_stash_.data() : nullptr,
        .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
        .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
        .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
        .sink_slot_stride_bytes = static_cast<int64_t>(kv_.sink_slot_stride_bytes),
        .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
    };
}

void Model::allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                                int initial_kv_pages, int checkpoint_slots, int max_verify_rows) {
    const kv::Format fmt = cfg_.profile.precision.kv;
    const int pt = seppia::kernels::attn::k_kv_page_tokens;

    num_swa_ = arch_.num_sliding_layers();
    const int num_full = arch_.num_full_layers();
    SEPPIA_CHECK(num_full <= kv::k_max_full_visits,
                 "muse_glimmer::allocate_state_core: num_full exceeds k_max_full_visits");
    const int clamped_slots = std::max(1, max_slots);
    const int clamped_ckpts = std::max(0, checkpoint_slots);
    const int total_slots = clamped_slots + clamped_ckpts;

    (void)pruned_head_.try_init(cfg_.use_pruned_unembed, lm_head_, model_.vocab_size, cfg_.facts,
                                   stream_.get(), cfg_.vram_floor_bytes,
                                   "muse_glimmer: pruned unembed skipped (low VRAM)");

    const bool vmm_ok = cuda::vmm_supported();
    const int res_pages = std::max(1, reserved_kv_pages);
    const int init_pages =
        std::clamp(initial_kv_pages > 0 ? initial_kv_pages : res_pages, 1, res_pages);
    const int max_pages_per_slot = math::ceil_div(max_ctx_tokens, pt);

    kv_.format = fmt;
    kv_.page_tokens = pt;
    kv_.num_layers = num_full;
    kv_.max_ctx = max_ctx_tokens;
    kv_.max_pages = res_pages;
    kv_.init_mapped_pages = vmm_ok ? init_pages : res_pages;
    kv_.mapped_pages = 0;
    kv_.mapped_ctx = 0;
    kv_.init_mapped_ctx = kv_.init_mapped_pages * pt;
    ++kv_.generation;
    kv_grow_active_ = cfg_.kv_grow && vmm_ok && (kv_.init_mapped_pages < res_pages);

    const KvLayerBytes page_b = single_full_layer_kv_bytes(fmt, pt, arch_);
    kv_.k_page_bytes = page_b.k;
    kv_.v_page_bytes = page_b.v;
    kv_.aux_page_bytes = page_b.aux;
    kv_.index_page_bytes = 0;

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

    kv_.k_heaps.clear();
    kv_.v_heaps.clear();
    kv_.aux_heaps.clear();
    kv_.index_heaps.clear();
    kv_.k_heaps.resize(static_cast<std::size_t>(num_full));
    kv_.v_heaps.resize(static_cast<std::size_t>(num_full));
    kv_.aux_heaps.resize(static_cast<std::size_t>(num_full));
    kv_.k_ptrs.assign(static_cast<std::size_t>(num_full), nullptr);
    kv_.v_ptrs.assign(static_cast<std::size_t>(num_full), nullptr);
    kv_.aux_ptrs.assign(static_cast<std::size_t>(num_full), nullptr);
    kv_.index_ptrs.clear();

    pending_swa_.wait_h2d_done();
    pending_swa_.reset();
    kv_fixed_arena_ = cuda::Arena{};
    seal_stash_arena_ = cuda::Arena{};
    seal_kv_stash_.fill(nullptr);
    swa_ring_arena_ = cuda::Arena{};
    swa_stash_arena_ = cuda::Arena{};
    slot_meta_arena_ = cuda::Arena{};
    fixed_io_arena_ = cuda::Arena{};
    decode_scratch_ = cuda::Arena{};
    prefill_chunk_cap_ = 0;

    for (int f = 0; f < num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        kv_.k_ptrs[fi] = init_heap(kv_.k_heaps[fi], res_k_bytes, init_k_bytes);
        kv_.v_ptrs[fi] = init_heap(kv_.v_heaps[fi], res_v_bytes, init_v_bytes);
        kv_.aux_ptrs[fi] = init_heap(kv_.aux_heaps[fi], res_aux_bytes, init_aux_bytes);
    }
    kv_.mapped_pages = kv_.init_mapped_pages;
    kv_.mapped_ctx = std::min(kv_.max_ctx, kv_.mapped_pages * pt);

    kv_.k_sink_ptrs.assign(static_cast<std::size_t>(num_full), nullptr);
    kv_.v_sink_ptrs.assign(static_cast<std::size_t>(num_full), nullptr);
    kv_.k_win_ptrs.assign(static_cast<std::size_t>(num_full), nullptr);
    kv_.v_win_ptrs.assign(static_cast<std::size_t>(num_full), nullptr);
    kv_.sink_slot_stride_bytes = 0;
    kv_.win_slot_stride_bytes = 0;

    if (kv::is_sealed(fmt) && num_full > 0) {
        const std::size_t sink_b =
            seppia::kernels::attn::gqa_seal_sink_bytes(arch_.kv_heads, arch_.head_dim);
        const std::size_t win_b =
            seppia::kernels::attn::gqa_seal_win_bytes(arch_.kv_heads, arch_.head_dim);
        kv_.sink_slot_stride_bytes = math::align_up(sink_b, k_align);
        kv_.win_slot_stride_bytes = math::align_up(win_b, k_align);
        const std::size_t sb =
            static_cast<std::size_t>(total_slots) * kv_.sink_slot_stride_bytes;
        const std::size_t wb =
            static_cast<std::size_t>(total_slots) * kv_.win_slot_stride_bytes;
        const std::size_t total_fixed = static_cast<std::size_t>(num_full) * 2u * (sb + wb);
        kv_fixed_arena_.resize(total_fixed, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(kv_fixed_arena_.data(), 0, total_fixed, stream_.get()));
        auto* p = static_cast<std::byte*>(kv_fixed_arena_.data());
        for (int f = 0; f < num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            kv_.k_sink_ptrs[fi] = p;
            p += sb;
            kv_.v_sink_ptrs[fi] = p;
            p += sb;
            kv_.k_win_ptrs[fi] = p;
            p += wb;
            kv_.v_win_ptrs[fi] = p;
            p += wb;
        }
        const std::size_t seal_row_bytes =
            std::size_t{2} * static_cast<std::size_t>(arch_.kv_heads) *
            static_cast<std::size_t>(arch_.head_dim) * sizeof(uint16_t);
        const std::size_t seal_layer_bytes =
            math::align_up(static_cast<std::size_t>(k_max_step_rows) * seal_row_bytes, k_align);
        const std::size_t seal_stash_total = estimate_seal_stash_arena_bytes(arch_, kv_.format);
        SEPPIA_CHECK(seal_stash_total == static_cast<std::size_t>(num_full) * seal_layer_bytes,
                     "muse_glimmer: seal_stash_arena SSOT mismatch");
        seal_stash_arena_.resize(seal_stash_total, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(seal_stash_arena_.data(), 0, seal_stash_total, stream_.get()));
        auto* sbase = static_cast<std::byte*>(seal_stash_arena_.data());
        for (int f = 0; f < num_full; ++f) {
            seal_kv_stash_[static_cast<std::size_t>(f)] =
                sbase + static_cast<std::size_t>(f) * seal_layer_bytes;
        }
    }

    if (num_swa_ > 0) {
        const std::size_t single_ring_b = static_cast<std::size_t>(arch_.sliding_window_tokens) *
                                          static_cast<std::size_t>(arch_.kv_heads) *
                                          static_cast<std::size_t>(arch_.head_dim) *
                                          sizeof(uint16_t);
        swa_ring_slot_stride_bytes_ = static_cast<int64_t>(single_ring_b);
        const std::size_t per_layer_all_slots =
            static_cast<std::size_t>(total_slots) * single_ring_b;
        const std::size_t total_swa_bytes =
            static_cast<std::size_t>(num_swa_) * 2u * per_layer_all_slots;
        swa_ring_arena_.resize(total_swa_bytes, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(swa_ring_arena_.data(), 0, total_swa_bytes, stream_.get()));
        swa_k_ring_.resize(static_cast<std::size_t>(num_swa_));
        swa_v_ring_.resize(static_cast<std::size_t>(num_swa_));
        auto* p = static_cast<std::byte*>(swa_ring_arena_.data());
        for (int s = 0; s < num_swa_; ++s) {
            swa_k_ring_[static_cast<std::size_t>(s)] = p;
            p += per_layer_all_slots;
            swa_v_ring_[static_cast<std::size_t>(s)] = p;
            p += per_layer_all_slots;
        }

        swa_stash_max_rows_ = k_max_step_rows;
        const std::size_t stash_plane_b = math::align_up(
            static_cast<std::size_t>(swa_stash_max_rows_) *
                static_cast<std::size_t>(arch_.kv_dim()) * sizeof(uint16_t),
            k_align);
        const std::size_t desc_b = math::align_up(
            static_cast<std::size_t>(num_swa_) * sizeof(kernels::SwaLayerRingArgs), k_align);
        const std::size_t stash_total = estimate_swa_stash_arena_bytes(arch_);
        SEPPIA_CHECK(stash_total == static_cast<std::size_t>(num_swa_) * 2u * stash_plane_b +
                                        desc_b,
                     "muse_glimmer: swa_stash_arena SSOT mismatch");
        swa_stash_arena_.resize(stash_total, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(swa_stash_arena_.data(), 0, stash_total, stream_.get()));
        swa_k_stash_.resize(static_cast<std::size_t>(num_swa_));
        swa_v_stash_.resize(static_cast<std::size_t>(num_swa_));
        auto* sp = static_cast<std::byte*>(swa_stash_arena_.data());
        for (int s = 0; s < num_swa_; ++s) {
            swa_k_stash_[static_cast<std::size_t>(s)] = sp;
            sp += stash_plane_b;
            swa_v_stash_[static_cast<std::size_t>(s)] = sp;
            sp += stash_plane_b;
        }
        dev_swa_descs_ = reinterpret_cast<kernels::SwaLayerRingArgs*>(sp);

        std::vector<kernels::SwaLayerRingArgs> h_descs(static_cast<std::size_t>(num_swa_));
        for (int s = 0; s < num_swa_; ++s) {
            const auto si = static_cast<std::size_t>(s);
            h_descs[si] = kernels::SwaLayerRingArgs{
                .k_stash = swa_k_stash_[si],
                .v_stash = swa_v_stash_[si],
                .k_ring_base = swa_k_ring_[si],
                .v_ring_base = swa_v_ring_[si],
            };
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_swa_descs_, h_descs.data(),
                                   h_descs.size() * sizeof(kernels::SwaLayerRingArgs),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }

    {
        Bump mb;
        const std::size_t bt_off = weights::bump_offset(
            mb, static_cast<std::size_t>(clamped_slots) *
                    static_cast<std::size_t>(max_pages_per_slot) * sizeof(int32_t));
        const std::size_t btok_off = weights::bump_offset(mb, k_max_step_rows * sizeof(int32_t));
        const std::size_t btree_off =
            weights::bump_offset(mb, seppia::kernels::k_max_batch_tree_slots * sizeof(seppia::kernels::TreeSpec));
        const int bl_rows = static_cast<int>(pick_step_row_bucket(
            std::clamp(std::max({clamped_slots, max_verify_rows, k_max_decode_m}), k_max_decode_m,
                       k_max_spec_verify_rows)));
        const std::size_t blog_off = weights::bump_offset(
            mb, static_cast<std::size_t>(bl_rows) * static_cast<std::size_t>(model_.vocab_size) *
                    sizeof(float));
        slot_meta_arena_.resize(mb.offset, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(slot_meta_arena_.data(), 0, mb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(slot_meta_arena_.data());
        auto* const dev_bt = reinterpret_cast<int32_t*>(base + bt_off);
        dev_batch_tokens_ = reinterpret_cast<int32_t*>(base + btok_off);
        dev_batch_slot_trees_ = reinterpret_cast<seppia::kernels::TreeSpec*>(base + btree_off);
        dev_batch_logits_ = reinterpret_cast<float*>(base + blog_off);
        batch_logits_rows_ = bl_rows;
        slots_.init(clamped_slots, clamped_ckpts, max_pages_per_slot, dev_bt);
        pending_swa_.init(clamped_slots, stream_.get());
    }

    {
        const int v = model_.vocab_size;
        bitmask_words_ = math::ceil_div(v, 32);
        bitmask_stride_words_ = math::align_up(bitmask_words_, 8);
        const auto head_ws = seppia::kernels::head::workspace_bytes(k_max_step_rows);
        head_scratch_bytes_ = std::max<std::size_t>(head_ws.scratch_bytes, 4096);
        head_counter_bytes_ = std::max<std::size_t>(head_ws.counter_bytes, 256);

        Bump fb;
        const std::size_t in_off = weights::bump_offset(fb, sizeof(StepInDev));
        const std::size_t swa_pos_off = weights::bump_offset(fb, 2u * sizeof(int64_t));
        const std::size_t emb_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t));
        const std::size_t yf_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t));
        const std::size_t log_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(v) * sizeof(float));
        const std::size_t arg_off = weights::bump_offset(fb, k_max_step_rows * sizeof(int32_t));
        const std::size_t topk_id_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       seppia::kernels::head::pruned::k_max_top_k * sizeof(int32_t));
        const std::size_t topk_val_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       seppia::kernels::head::pruned::k_max_top_k * sizeof(float));
        const std::size_t acc_off = weights::bump_offset(fb, sizeof(seppia::kernels::head::AcceptResult));
        const std::size_t hws_off = weights::bump_offset(fb, head_scratch_bytes_);
        const std::size_t hcnt_off = weights::bump_offset(fb, head_counter_bytes_);
        const std::size_t bm_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(bitmask_stride_words_) *
                                       sizeof(uint32_t));
        const std::size_t tspec_off = weights::bump_offset(fb, sizeof(seppia::kernels::TreeSpec));
        const std::size_t tcom_off = weights::bump_offset(fb, sizeof(seppia::kernels::TreeCommit));
        const std::size_t temit_off =
            weights::bump_offset(fb, seppia::kernels::k_max_commit_tokens * sizeof(int32_t));

        SEPPIA_CHECK(fb.offset == estimate_fixed_io_arena_bytes(arch_),
                     "muse_glimmer: fixed_io_arena SSOT mismatch");
        fixed_io_arena_.resize(fb.offset, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(fixed_io_arena_.data(), 0, fb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(fixed_io_arena_.data());
        step_in_dev_ = reinterpret_cast<StepInDev*>(base + in_off);
        dev_swa_staged_pos_ = reinterpret_cast<int64_t*>(base + swa_pos_off);
        dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(base + emb_off);
        dev_y_final_ = reinterpret_cast<__nv_bfloat16*>(base + yf_off);
        dev_logits_ = reinterpret_cast<float*>(base + log_off);
        dev_argmax_ = reinterpret_cast<int32_t*>(base + arg_off);
        dev_topk_ids_ = reinterpret_cast<int32_t*>(base + topk_id_off);
        dev_topk_vals_ = reinterpret_cast<float*>(base + topk_val_off);
        dev_accept_ = reinterpret_cast<seppia::kernels::head::AcceptResult*>(base + acc_off);
        head_scratch_ = base + hws_off;
        head_counters_ = reinterpret_cast<uint32_t*>(base + hcnt_off);
        dev_bitmask_ = reinterpret_cast<uint32_t*>(base + bm_off);
        dev_tree_spec_ = reinterpret_cast<seppia::kernels::TreeSpec*>(base + tspec_off);
        dev_tree_commit_ = reinterpret_cast<seppia::kernels::TreeCommit*>(base + tcom_off);
        dev_tree_emitted_ = reinterpret_cast<int32_t*>(base + temit_off);

        step_io_.allocate(false, "muse_glimmer: StepIn/StepOut fell back to pageable host memory");

        Bump pb;
        const std::size_t out_tok_off = weights::bump_offset(pb, sizeof(int32_t) * k_max_step_rows);
        const std::size_t batch_tok_off = weights::bump_offset(pb, sizeof(int32_t) * k_max_step_rows);
        const std::size_t h_acc_off = weights::bump_offset(pb, sizeof(seppia::kernels::head::AcceptResult));
        const std::size_t h_tcom_off = weights::bump_offset(pb, sizeof(seppia::kernels::TreeCommit));
        const std::size_t h_temit_off =
            weights::bump_offset(pb, sizeof(int32_t) * seppia::kernels::k_max_commit_tokens);
        const std::size_t h_btrees_off =
            weights::bump_offset(pb, sizeof(seppia::kernels::TreeSpec) * seppia::kernels::k_max_batch_tree_slots);
        const std::size_t h_solo_acc_off = weights::bump_offset(pb, sizeof(int32_t));
        const std::size_t h_solo_err_off = weights::bump_offset(pb, sizeof(SlotError));
        const std::size_t h_ring_off =
            weights::bump_offset(pb, sizeof(int32_t) * k_pinned_h2d_i32_ring_cap);
        const std::size_t h_bm_off =
            weights::bump_offset(pb, static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(bitmask_stride_words_) *
                                       sizeof(uint32_t));
        auto pinned_opt = cuda::try_pin(pb.offset);
        if (!pinned_opt.has_value()) {
            perf::state().note("unpinned_host",
                               "muse_glimmer: IO staging buffer fell back to pageable");
        }
        io_pinned_ = pinned_opt.has_value() ? std::move(*pinned_opt)
                                            : cuda::PinnedHost::unpinned(pb.offset);
        auto* hp = static_cast<std::byte*>(io_pinned_.data());
        host_out_token_pinned_ = reinterpret_cast<int32_t*>(hp + out_tok_off);
        host_batch_tokens_pinned_ = reinterpret_cast<int32_t*>(hp + batch_tok_off);
        host_accept_pinned_ = reinterpret_cast<seppia::kernels::head::AcceptResult*>(hp + h_acc_off);
        host_tree_commit_pinned_ = reinterpret_cast<seppia::kernels::TreeCommit*>(hp + h_tcom_off);
        host_tree_emitted_pinned_ = reinterpret_cast<int32_t*>(hp + h_temit_off);
        host_batch_slot_trees_pinned_ = reinterpret_cast<seppia::kernels::TreeSpec*>(hp + h_btrees_off);
        host_solo_accepted_pinned_ = reinterpret_cast<int32_t*>(hp + h_solo_acc_off);
        host_solo_error_pinned_ = reinterpret_cast<SlotError*>(hp + h_solo_err_off);
        host_h2d_i32_ring_pinned_ = reinterpret_cast<int32_t*>(hp + h_ring_off);
        host_h2d_i32_ring_pos_ = 0;
        host_bitmask_pinned_ = reinterpret_cast<uint32_t*>(hp + h_bm_off);
    }

    const int sampler_rows = std::max(
        batch_logits_rows_,
        models::resolve_sampler_max_rows(slots_.max_slots, max_verify_rows, k_max_decode_m,
                                         drafter_ != nullptr));
    sampler_.init(model_.vocab_size, slots_.max_slots, sampler_rows, stream_.get(),
                  0.0f, seppia::kernels::head::pruned::k_max_batch_rows,
                  seppia::kernels::head::pruned::k_max_top_k);

    cuda::sync_setup(stream_.get());
    measure_and_alloc_decode_scratch();
    ensure_prefill_scratch(effective_prefill_chunk_tokens());
}

void Model::ensure_mapped_ctx(int needed_tokens) {
    if (needed_tokens <= kv_.mapped_ctx) return;
    SEPPIA_CHECK(needed_tokens <= kv_.max_ctx, "muse_glimmer: sequence exceeds max_ctx_tokens");
    const int pt = seppia::kernels::attn::k_kv_page_tokens;
    const int target_pages = std::min(kv_.max_pages, math::ceil_div(needed_tokens, pt));
    (void)grow_kv_pages(target_pages);
}

BatchSpec Model::batch_spec() const noexcept {
    const int pt = seppia::kernels::attn::k_kv_page_tokens;
    const std::size_t page_b =
        static_cast<std::size_t>(kv_.num_layers) *
        single_full_layer_kv_bytes(kv_.format, pt, arch_).sum();
    std::size_t ckpt_b = swa_ring_slot_bytes(arch_);
    if (kv::is_sealed(kv_.format)) {
        ckpt_b += static_cast<std::size_t>(kv_.num_layers) *
                  (2u * seppia::kernels::attn::gqa_seal_sink_bytes(arch_.kv_heads, arch_.head_dim) +
                   2u * seppia::kernels::attn::gqa_seal_win_bytes(arch_.kv_heads, arch_.head_dim));
    }
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, slots_.max_pages_per_slot)) * sizeof(int32_t);
    const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t slot_b = ckpt_b + sampler_slot_b + bt_b + logits_b;
    const int reported_max_slots = batch_pool_initialized_ ? slots_.max_slots : 32;
    const BranchMode branch_mode = batch_branch_mode(num_swa_, kv_.format);
    const int reported_ckpt_slots = batch_checkpoint_slots(
        batch_pool_initialized_, slots_.checkpoint_slots, num_swa_, kv_.format);
    const int reported_verify_rows =
        batch_pool_initialized_ ? std::min(batch_logits_rows_, k_max_spec_verify_rows)
                                : k_max_spec_verify_rows;
    return BatchSpec{
        .branch_mode = branch_mode,
        .page_tokens = pt,
        .min_prefix_align_tokens = pt,
        .max_slots = reported_max_slots,
        .recommended_max_slots = std::min(reported_max_slots, 32),
        .max_kv_pages = kv_.max_pages,
        .mapped_kv_pages = kv_.mapped_pages,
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
        .supports_device_drafts = !embed_on_host_,
        .supports_batch_trees = (!embed_on_host_ && dev_batch_slot_trees_ != nullptr &&
                                 (!kv::is_sealed(kv_.format) || kv_.num_layers == 0 ||
                                  seal_kv_stash_[0] != nullptr)),
    };
}

void Model::init_batch_pool(const PoolConfig& cfg) {
    if (batch_pool_initialized_ && cfg == cfg_.memory_plan.pool) {
        ensure_taps_buffers();
        ensure_prefill_taps_cap(effective_prefill_chunk_tokens());
        return;
    }
    if (cfg.prefill_chunk_tokens > 0) cfg_.profile.prefill_chunk_tokens = cfg.prefill_chunk_tokens;
    flush_pending_swa_if_needed(stream_.get());
    invalidate_step_graphs();
    const int pt = seppia::kernels::attn::k_kv_page_tokens;
    const auto bounds = resolve_elastic_ctx_bounds(cfg, pt);
    allocate_state_core(bounds.reserved_ctx_tokens, cfg.max_slots, bounds.reserved_kv_pages,
                        bounds.initial_kv_pages, cfg.checkpoint_slots, cfg.max_spec_verify_rows);
    cfg_.memory_plan.pool = cfg;
    batch_pool_initialized_ = true;
    ensure_taps_buffers();
    ensure_prefill_taps_cap(effective_prefill_chunk_tokens());
}

void Model::ensure_taps_buffers() {
    if (drafter_ == nullptr || num_taps_ <= 0) return;
    const int need_rows = std::max(k_max_step_rows, batch_logits_rows_);
    if (dev_taps_ != nullptr && dev_taps_max_rows_ >= need_rows &&
        dev_taps_num_taps_ == num_taps_) {
        return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(num_taps_) *
                                  static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const std::size_t taps_b =
        math::align_up(static_cast<std::size_t>(need_rows) * row_bytes, k_align);
    taps_arena_.resize(taps_b, stream_.get());
    CUDA_CHECK(cudaMemsetAsync(taps_arena_.data(), 0, taps_b, stream_.get()));
    dev_taps_ = static_cast<__nv_bfloat16*>(taps_arena_.data());
    dev_taps_max_rows_ = need_rows;
    dev_taps_num_taps_ = num_taps_;
}

void Model::ensure_prefill_taps_cap(int rows) {
    if (drafter_ == nullptr || num_taps_ <= 0 || rows <= 0) return;
    if (dev_prefill_taps_ != nullptr && dev_prefill_taps_cap_rows_ >= rows) return;
    const auto bytes = checked::mul(checked::mul(rows, num_taps_),
                                    checked::mul(model_.hidden, sizeof(uint16_t)));
    prefill_taps_arena_.resize(bytes, stream_.get());
    dev_prefill_taps_ = static_cast<__nv_bfloat16*>(prefill_taps_arena_.data());
    dev_prefill_taps_cap_rows_ = rows;
}

int Model::grow_kv_pages(int target_pages, int min_target_pages) {
    const std::array<Stream, 1> aux{stream_.get()};
    return kv_.grow_pages(target_pages, min_target_pages, make_elastic_kv_args(aux)).mapped_pages;
}

int Model::shrink_kv_pages(int target_pages, bool release_to_driver) {
    flush_pending_swa_if_needed(stream_.get());
    const std::array<Stream, 1> aux{stream_.get()};
    return kv_.shrink_pages(target_pages, release_to_driver, make_elastic_kv_args(aux))
        .mapped_pages;
}

void Model::clamp_max_ctx_tokens(int new_max_ctx_tokens, int checkpoint_tail_pages) {
    kv_.clamp_max_ctx(new_max_ctx_tokens, checkpoint_tail_pages);
}

void Model::reset_state() {
    reset_slot(0);
    cur_pos_ = 0;
}

void Model::reset_slot(int32_t slot_id) {
    const Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    if (slot_id < 0 || slot_id >= slots_.max_slots) return;
    if (num_swa_ > 0 && swa_ring_slot_stride_bytes_ > 0) {
        const std::size_t ring_b = static_cast<std::size_t>(swa_ring_slot_stride_bytes_);
        const int64_t off = static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
        for (int swa = 0; swa < num_swa_; ++swa) {
            const auto si = static_cast<std::size_t>(swa);
            CUDA_CHECK(
                cudaMemsetAsync(static_cast<std::byte*>(swa_k_ring_[si]) + off, 0, ring_b, s));
            CUDA_CHECK(
                cudaMemsetAsync(static_cast<std::byte*>(swa_v_ring_[si]) + off, 0, ring_b, s));
        }
    }
    kv_.reset_seal_slot(slot_id, s);
    slots_.clear_slot(slot_id);
    if (sampler_.is_initialized()) sampler_.reset_slot(slot_id, s);
}

void Model::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    slots_.set_slot_pages(slot_id, page_ids, stream_.get());
}

void Model::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                               std::span<const int32_t> history_tokens) {
    models::set_slot_modifiers(sampler_, slot_id, sampling, history_tokens, stream_.get());
}

void Model::copy_slot(SlotRef dst, SlotRef src) {
    Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    const int dst_id = slots_.resolve_phys_slot(dst);
    const int src_id = slots_.resolve_phys_slot(src);
    if (dst_id == src_id) return;
    if (num_swa_ > 0 && swa_ring_slot_stride_bytes_ > 0) {
        const std::size_t ring_b = static_cast<std::size_t>(swa_ring_slot_stride_bytes_);
        const int64_t doff = static_cast<int64_t>(dst_id) * swa_ring_slot_stride_bytes_;
        const int64_t soff = static_cast<int64_t>(src_id) * swa_ring_slot_stride_bytes_;
        for (int swa = 0; swa < num_swa_; ++swa) {
            const auto si = static_cast<std::size_t>(swa);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(swa_k_ring_[si]) + doff,
                                       static_cast<const std::byte*>(swa_k_ring_[si]) + soff,
                                       ring_b, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(swa_v_ring_[si]) + doff,
                                       static_cast<const std::byte*>(swa_v_ring_[si]) + soff,
                                       ring_b, cudaMemcpyDeviceToDevice, s));
        }
    }
    kv_.copy_seal_slot(dst_id, src_id, s);
    if (dst.kind == SlotKind::active && src.kind == SlotKind::active) {
        slots_.copy_slot_meta(dst.id, src.id);
        if (sampler_.is_initialized()) sampler_.copy_slot(dst.id, src.id, s);
    }
}

void Model::copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages) {
    kv_.copy_kv_pages(dst_pages, src_pages, stream_.get());
}

void Model::prepare_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    if (state_slot.has_value()) {
        flush_pending_swa_if_needed(stream);
    }
}

bool Model::describe_state_bundle(std::span<const int32_t> page_ids,
                                  std::optional<SlotRef> state_slot,
                                  StateBundle& out_bundle) const {
    out_bundle = StateBundle{};
    std::optional<int> phys_slot;
    if (state_slot.has_value()) {
        phys_slot = slots_.resolve_phys_slot(*state_slot);
    }
    out_bundle.vram_segments.segments.reserve(
        static_cast<std::size_t>(kv_.num_layers) * 3u +
        (phys_slot.has_value() ? static_cast<std::size_t>(num_swa_) * 2u : 0u));
    kv_.describe_kv_segments(page_ids, phys_slot, out_bundle.vram_segments);
    if (phys_slot.has_value() && num_swa_ > 0 && swa_ring_slot_stride_bytes_ > 0) {
        const std::size_t ring_b = static_cast<std::size_t>(swa_ring_slot_stride_bytes_);
        const std::size_t off = static_cast<std::size_t>(*phys_slot) * ring_b;
        for (int s = 0; s < num_swa_; ++s) {
            const auto si = static_cast<std::size_t>(s);
            out_bundle.vram_segments.push(static_cast<std::byte*>(swa_k_ring_[si]) + off, ring_b);
            out_bundle.vram_segments.push(static_cast<std::byte*>(swa_v_ring_[si]) + off, ring_b);
        }
    }
    out_bundle.host_mirror_bytes = host_kv_pages_bytes(page_ids);
    out_bundle.requires_host_visible_sync = (out_bundle.host_mirror_bytes > 0);
    out_bundle.family_magic = k_state_bundle_magic;
    out_bundle.schema_version = k_state_bundle_schema_version;
    if (state_slot.has_value()) {
        out_bundle.slot_metadata = {
            static_cast<int32_t>(k_state_bundle_magic),
            static_cast<int32_t>(k_state_bundle_schema_version),
            static_cast<int32_t>(kv_.format),
            num_swa_,
            kv_.num_layers,
            arch_.sliding_window_tokens,
        };
    }
    return !out_bundle.empty();
}

void Model::finalize_unpack(Stream stream, std::optional<SlotRef> state_slot) {
    (void)stream;
    (void)state_slot;
}

bool Model::apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) {
    const int limit =
        state_slot.kind == SlotKind::checkpoint ? slots_.checkpoint_slots : slots_.max_slots;
    if (state_slot.id < 0 || state_slot.id >= limit) {
        return false;
    }
    const bool has_slot_state =
        batch_branch_mode(num_swa_, kv_.format) == BranchMode::checkpointed;
    if (metadata.empty()) return !has_slot_state;
    if (metadata.size() != k_slot_metadata_words) return false;
    if (static_cast<uint32_t>(metadata[0]) != k_state_bundle_magic) return false;
    if (static_cast<uint32_t>(metadata[1]) != k_state_bundle_schema_version) return false;
    if (metadata[2] != static_cast<int32_t>(kv_.format)) return false;
    if (metadata[3] != num_swa_) return false;
    if (metadata[4] != kv_.num_layers) return false;
    if (metadata[5] != arch_.sliding_window_tokens) return false;
    return true;
}

bool Model::sleep_to_ram(std::size_t ram_floor_bytes) {
    if (!weight_heap_.can_park_to_host()) return false;
    const Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    clear_caches();
    cuda::sync_setup(s);
    return weight_heap_.park_to_host(s, ram_floor_bytes);
}

std::size_t Model::vision_encode_scratch_bytes(std::span<const PromptImage> images) const {
    return vision::measure_vision_request(images, vision_.get());
}

bool Model::wake_from_ram() {
    if (!weight_heap_.is_parked()) return true;
    const Stream s = stream_.get();
    const bool ok = weight_heap_.restore_from_host(s);
    if (ok) cuda::sync_setup(s);
    return ok;
}

void Model::clear_caches() {
    invalidate_step_graphs();
    if (vision_) vision_->release_scratch();
    if (drafter_ != nullptr) drafter_->clear_caches();
    prefill_io_arena_.resize(0, stream_.get());
    prefill_tok_dev_ = nullptr;
    prefill_emb_dev_ = nullptr;
    prefill_chunk_cap_ = 0;
    prefill_taps_arena_.resize(0, stream_.get());
    dev_prefill_taps_ = nullptr;
    dev_prefill_taps_cap_rows_ = 0;
}

KvMemoryStats Model::kv_memory_stats() const noexcept {
    const std::size_t swa_bytes = swa_ring_arena_.capacity_bytes();
    return kv_.kv_memory_stats(swa_bytes, swa_bytes);
}

}  // namespace seppia::models::muse_glimmer
