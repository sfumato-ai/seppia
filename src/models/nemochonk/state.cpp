#include "models/nemochonk/state.h"

#include "core/admission.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "seppia/vram.h"
#include "gpu/layout.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "models/common/vision/layout.h"
#include "models/common/vram_reclaim.h"
#include "models/common/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

}  // namespace

std::size_t slot_gdp_bytes(const ArchConfig& arch) noexcept {
    return gdp_state_bytes(arch.schedule.num_gdp, arch.base.gdn_k_heads, arch.base.gdn_head_dim,
                           arch.gdp_v_head_dim, arch.base.gdn_conv_k, arch.num_householder);
}

void clear_slot_gdp_state(State& st, const ArchConfig& arch, int slot_id, Stream stream) {
    if (st.num_gdp <= 0 || slot_id < 0) return;
    const std::size_t conv_bytes =
        gdp_conv_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim,
                             arch.base.gdn_conv_k, arch.num_householder) *
        sizeof(float);
    const std::size_t rec_bytes =
        gdp_rec_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim) *
        sizeof(float);
    for (int g = 0; g < st.num_gdp; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        float* cptr = st.gdp_conv[gi] + static_cast<int64_t>(slot_id) * st.gdp_conv_slot_stride;
        CUDA_CHECK(cudaMemsetAsync(cptr, 0, conv_bytes, stream));
        float* rptr = st.gdp_rec[gi] + static_cast<int64_t>(slot_id) * st.gdp_rec_slot_stride;
        CUDA_CHECK(cudaMemsetAsync(rptr, 0, rec_bytes, stream));
    }
}

void copy_slot_gdp_state(State& st, const ArchConfig& arch, int dst_slot, int src_slot,
                         Stream stream) {
    if (st.num_gdp <= 0 || dst_slot < 0 || src_slot < 0 || dst_slot == src_slot) return;
    const std::size_t conv_bytes =
        gdp_conv_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim,
                             arch.base.gdn_conv_k, arch.num_householder) *
        sizeof(float);
    const std::size_t rec_bytes =
        gdp_rec_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim) *
        sizeof(float);
    for (int g = 0; g < st.num_gdp; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const float* csrc =
            st.gdp_conv[gi] + static_cast<int64_t>(src_slot) * st.gdp_conv_slot_stride;
        float* cdst = st.gdp_conv[gi] + static_cast<int64_t>(dst_slot) * st.gdp_conv_slot_stride;
        CUDA_CHECK(cudaMemcpyAsync(cdst, csrc, conv_bytes, cudaMemcpyDeviceToDevice, stream));
        const float* rsrc =
            st.gdp_rec[gi] + static_cast<int64_t>(src_slot) * st.gdp_rec_slot_stride;
        float* rdst = st.gdp_rec[gi] + static_cast<int64_t>(dst_slot) * st.gdp_rec_slot_stride;
        CUDA_CHECK(cudaMemcpyAsync(rdst, rsrc, rec_bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void NemochonkRuntime::flush_pending_gdp_if_needed(Stream s) {
    State& st = *state_;
    if (!st.pending_gdp.solo_active && !st.pending_gdp.batch_active) return;
    const ArchConfig& arch = weights_->arch;
    const kernels_nc::GdpShape gshape{
        .heads = model_.gdn_k_heads,
        .qk_dim = model_.gdn_head_dim,
        .v_dim = arch.gdp_v_head_dim,
        .num_updates = arch.num_householder,
        .conv_k = model_.gdn_conv_k,
        .rms_eps = model_.rms_norm_eps,
        .decay_min = arch.gdp_decay_min,
    };
    auto wait_flush_h2d = [&]() {
        if (st.flush_h2d_in_flight && st.ev_flush_h2d_done) {
            cuda::sync_stage(st.ev_flush_h2d_done);
            st.flush_h2d_in_flight = false;
        }
    };
    auto record_flush_h2d = [&]() {
        if (!st.ev_flush_h2d_done) return;
        try {
            st.ev_flush_h2d_done.record(s);
            st.flush_h2d_in_flight = true;
        } catch (...) {
            cuda::drain_teardown(s);
            st.flush_h2d_in_flight = false;
            throw;
        }
    };
    if (st.pending_gdp.solo_active) {
        wait_flush_h2d();
        *st.host_flush_tree_commit_pinned = st.pending_gdp.solo_commit;
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_tree_commit, st.host_flush_tree_commit_pinned,
                                   sizeof(kernels::TreeCommit), cudaMemcpyHostToDevice, s));
        record_flush_h2d();
        kernels_nc::gdp_commit_all_layers(st.dev_gdp_commit_descs, st.num_gdp,
                                          st.dev_flush_tree_commit, gshape, s);
        st.pending_gdp.solo_active = false;
    }
    if (st.pending_gdp.batch_active) {
        wait_flush_h2d();
        const int bs = st.pending_gdp.batch_bucket_slots;
        std::copy_n(st.pending_gdp.batch_slots.data(), static_cast<std::size_t>(bs),
                    st.host_flush_slots_pinned);
        std::copy_n(st.pending_gdp.batch_accepted.data(), static_cast<std::size_t>(bs),
                    st.host_flush_accepted_pinned);
        std::copy_n(st.pending_gdp.batch_commits.data(), static_cast<std::size_t>(bs),
                    st.host_flush_commits_pinned);
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_slots, st.host_flush_slots_pinned,
                                   static_cast<std::size_t>(bs) * sizeof(kernels::SlotInput),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_accepted, st.host_flush_accepted_pinned,
                                   static_cast<std::size_t>(bs) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_commits, st.host_flush_commits_pinned,
                                   static_cast<std::size_t>(bs) * sizeof(kernels::SlotTreeCommit),
                                   cudaMemcpyHostToDevice, s));
        record_flush_h2d();
        kernels_nc::gdp_commit_slots_all_layers(st.dev_gdp_commit_descs, st.num_gdp,
                                                st.dev_flush_slots, st.dev_flush_accepted,
                                                st.dev_flush_commits, bs, gshape, s);
        st.pending_gdp.batch_active = false;
    }
}

void NemochonkRuntime::allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                                           int initial_kv_pages, int checkpoint_slots,
                                           int max_verify_rows) {
    State& st = *state_;
    const ArchConfig& arch = weights_->arch;
    const kv::Format fmt = require_kv_format(cfg_.profile.precision.kv);
    const int pt = kernels::attn::k_kv_page_tokens;

    st.kv_fmt = fmt;
    st.num_dsa = arch.schedule.num_dsa;
    st.num_gdp = arch.schedule.num_gdp;
    st.max_slots = std::max(1, max_slots);
    st.checkpoint_slots = std::clamp(checkpoint_slots, 0, models::k_max_checkpoint_slots);
    const int total_slots = st.max_slots + st.checkpoint_slots;
    if (cfg_.use_pruned_unembed && model::PrunedHead::supports(weights_->lm_head)) {
        (void)st.pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts,
                                     stream_.get(), std::size_t{64} << 20,
                                     "nemochonk: pruned unembed skipped (low VRAM)",
                                     cfg_.vram_floor_bytes);
    }

    const int res_pages = std::max(1, reserved_kv_pages);
    const int init_pages = std::clamp(initial_kv_pages > 0 ? initial_kv_pages : res_pages, 1, res_pages);
    st.max_kv_pages = res_pages;
    st.mapped_kv_pages = 0;
    st.max_ctx = max_ctx_tokens;
    st.mapped_ctx = 0;
    st.init_mapped_ctx = std::min(st.max_ctx, init_pages * pt);
    st.max_pages_per_slot = math::ceil_div(st.max_ctx, pt);
    st.kv_grow_active = cfg_.kv_grow && cuda::vmm_supported() && (init_pages < res_pages);

    const KvLayerBytes page_b = single_layer_kv_bytes(fmt, pt, model_);
    st.kv_k_page_stride = static_cast<int64_t>(page_b.k);
    st.kv_v_page_stride = static_cast<int64_t>(page_b.v);
    st.kv_aux_page_stride = static_cast<int64_t>(page_b.aux);

    const bool use_kv_res =
        cfg_.memory_plan.uses_kv_resident() && !kv::is_sealed(fmt) && st.num_dsa > 0;
    const int kv_res_pages = use_kv_res ? cfg_.memory_plan.resident_pages : res_pages;
    const int kv_init_pages = use_kv_res ? cfg_.memory_plan.resident_pages : init_pages;

    const std::size_t res_k_bytes = static_cast<std::size_t>(kv_res_pages) * page_b.k;
    const std::size_t res_v_bytes = static_cast<std::size_t>(kv_res_pages) * page_b.v;
    const std::size_t res_aux_bytes = static_cast<std::size_t>(kv_res_pages) * page_b.aux;
    const std::size_t res_idx_bytes = static_cast<std::size_t>(res_pages) * page_b.pool;

    const std::size_t init_k_bytes = static_cast<std::size_t>(kv_init_pages) * page_b.k;
    const std::size_t init_v_bytes = static_cast<std::size_t>(kv_init_pages) * page_b.v;
    const std::size_t init_aux_bytes = static_cast<std::size_t>(kv_init_pages) * page_b.aux;
    const std::size_t init_idx_bytes = static_cast<std::size_t>(init_pages) * page_b.pool;

    st.kv_resident.release();
    auto init_heap = [&](cuda::Heap& h, std::size_t res_b, std::size_t init_b) -> void* {
        if (res_b == 0) return nullptr;
        h = cuda::vmm_supported() ? cuda::Heap{} : cuda::Heap::make_fallback();
        if (!h.is_fallback()) {
            h.reserve(res_b);
            const std::size_t chunk = std::max<std::size_t>(h.granularity_bytes(), std::size_t{2} << 20);
            h.grow(init_b, chunk);
            CUDA_CHECK(cudaMemsetAsync(h.base(), 0, h.mapped_bytes(), stream_.get()));
            return h.base();
        }
        void* p = h.alloc(res_b, k_align);
        CUDA_CHECK(cudaMemsetAsync(p, 0, res_b, stream_.get()));
        return p;
    };

    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        st.kv_k[fi] = init_heap(st.kv_k_heaps[fi], res_k_bytes, init_k_bytes);
        st.kv_v[fi] = init_heap(st.kv_v_heaps[fi], res_v_bytes, init_v_bytes);
        st.kv_aux[fi] = init_heap(st.kv_aux_heaps[fi], res_aux_bytes, init_aux_bytes);
        st.idx_k_pool[fi] =
            static_cast<uint8_t*>(init_heap(st.idx_pool_heaps[fi], res_idx_bytes, init_idx_bytes));
    }
    if (use_kv_res) {
        const int ratio =
            model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
        const int budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_topk;
        const int top_blocks = std::max(1, budget / std::max(1, ratio));
        const int prefill_cap =
            std::clamp(cfg_.profile.prefill_chunk_tokens, 1, std::max(1, max_ctx_tokens));
        const int stage_pages =
            std::max(math::ceil_div(prefill_cap, pt) + 2, math::ceil_div(budget, pt) + 2);
        std::vector<model::KvResidentPlaneSpec> planes(
            static_cast<std::size_t>(st.num_dsa),
            model::KvResidentPlaneSpec{page_b.k, page_b.v, page_b.aux});
        st.kv_resident.init(
            model::KvResidentConfig{
                .num_layers = st.num_dsa,
                .max_pages = res_pages,
                .resident_pages = cfg_.memory_plan.resident_pages,
                .initial_pages = init_pages,
                .max_active_slots = st.max_slots,
                .sparse_block_tokens = ratio,
                .max_selected_blocks_per_row = top_blocks,
                .max_step_rows = gpu::kv_resident_max_step_rows(max_verify_rows, k_max_step_rows,
                                                                st.max_slots),
                .prefill_stage_pages = stage_pages,
                .planes = planes,
                .headroom_bytes = vram::k_min_host_headroom_bytes,
            },
            stream_.get());
    }
    st.mapped_kv_pages = init_pages;
    st.mapped_ctx = std::min(st.max_ctx, init_pages * pt);
    if (!st.q8_workspace.data()) {
        st.q8_workspace = cuda::DeviceBuffer(kernels::dense::q8_workspace_bytes());
        kernels::dense::init_q8_workspace(st.q8_workspace.data(), st.q8_workspace.bytes(),
                                          stream_.get());
    }

    if (kv::is_sealed(fmt) && st.num_dsa > 0) {
        const std::size_t sink_b = kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
        const std::size_t win_b = kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
        st.sink_slot_stride = static_cast<int64_t>(math::align_up(sink_b, k_align));
        st.win_slot_stride = static_cast<int64_t>(math::align_up(win_b, k_align));
        const std::size_t total_fixed =
            static_cast<std::size_t>(st.num_dsa) * 2u *
            (static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.sink_slot_stride) +
             static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.win_slot_stride));
        st.kv_fixed_arena.resize(total_fixed, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(st.kv_fixed_arena.data(), 0, total_fixed, stream_.get()));
        auto* p = static_cast<std::byte*>(st.kv_fixed_arena.data());
        for (int f = 0; f < st.num_dsa; ++f) {
            const std::size_t sb =
                static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.sink_slot_stride);
            const std::size_t wb =
                static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.win_slot_stride);
            st.kv_k_sink[f] = p; p += sb;
            st.kv_v_sink[f] = p; p += sb;
            st.kv_k_win[f] = p; p += wb;
            st.kv_v_win[f] = p; p += wb;
        }
    }

    if (st.num_gdp > 0) {
        cuda::clear_l2_access_window(stream_.get());
        st.l2_persist.reset();
        st.gdp_rec_slot0_base = nullptr;
        st.gdp_rec_slot0_bytes = 0;

        const std::size_t conv_elems =
            gdp_conv_layer_elems(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim,
                                 model_.gdn_conv_k, arch.num_householder);
        const std::size_t rec_elems =
            gdp_rec_layer_elems(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim);
        const std::size_t rec_layer_stride =
            math::align_up(rec_elems * sizeof(float), k_align) / sizeof(float);
        st.gdp_conv_slot_stride =
            static_cast<int64_t>(math::align_up(conv_elems * sizeof(float), k_align) / sizeof(float));
        st.gdp_rec_slot_stride =
            static_cast<int64_t>(static_cast<std::size_t>(st.num_gdp) * rec_layer_stride);

        const std::size_t conv_layer_bytes =
            static_cast<std::size_t>(total_slots) *
            static_cast<std::size_t>(st.gdp_conv_slot_stride) * sizeof(float);
        const std::size_t rec_slot_bytes =
            static_cast<std::size_t>(st.gdp_rec_slot_stride) * sizeof(float);
        const std::size_t gdp_total =
            static_cast<std::size_t>(total_slots) * rec_slot_bytes +
            static_cast<std::size_t>(st.num_gdp) * conv_layer_bytes;
        st.gdp_arena.resize(gdp_total, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(st.gdp_arena.data(), 0, gdp_total, stream_.get()));

        st.gdp_rec.resize(static_cast<std::size_t>(st.num_gdp));
        st.gdp_conv.resize(static_cast<std::size_t>(st.num_gdp));
        auto* p = static_cast<std::byte*>(st.gdp_arena.data());
        st.gdp_rec_slot0_base = p;
        st.gdp_rec_slot0_bytes = rec_slot_bytes;
        for (int g = 0; g < st.num_gdp; ++g) {
            st.gdp_rec[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(p) + static_cast<std::size_t>(g) * rec_layer_stride;
        }
        p += static_cast<std::size_t>(total_slots) * rec_slot_bytes;
        for (int g = 0; g < st.num_gdp; ++g) {
            st.gdp_conv[static_cast<std::size_t>(g)] = reinterpret_cast<float*>(p);
            p += conv_layer_bytes;
        }

        const std::size_t per_slot_gdp_bytes =
            rec_slot_bytes + static_cast<std::size_t>(st.num_gdp) *
                                 static_cast<std::size_t>(st.gdp_conv_slot_stride) * sizeof(float);
        if (cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state &&
            st.gdp_rec_slot0_base != nullptr && st.gdp_rec_slot0_bytes > 0 &&
            cfg_.facts.persisting_l2_max_bytes > 0 &&
            per_slot_gdp_bytes * 10u <= cfg_.facts.l2_bytes * 9u) {
            const std::size_t max_win = cfg_.facts.access_policy_max_window_bytes > 0
                                            ? cfg_.facts.access_policy_max_window_bytes
                                            : st.gdp_rec_slot0_bytes;
            const std::size_t win_bytes = std::min(st.gdp_rec_slot0_bytes, max_win);
            const std::size_t part_bytes =
                std::min(win_bytes, cfg_.facts.persisting_l2_max_bytes);
            if (part_bytes > 0 && win_bytes > 0) {
                st.l2_persist = cuda::L2PersistPartition(part_bytes);
                const float hit_ratio =
                    std::min(1.0f, static_cast<float>(part_bytes) / static_cast<float>(win_bytes));
                const cuda::L2WindowSpec spec{
                    .base_ptr = st.gdp_rec_slot0_base,
                    .num_bytes = win_bytes,
                    .hit_ratio = hit_ratio,
                    .hit_prop = cudaAccessPropertyPersisting,
                    .miss_prop = cudaAccessPropertyStreaming,
                };
                if (cuda::apply_l2_access_window(stream_.get(), spec)) {
                    perf::state().l2_persist.hit(true);
                } else {
                    st.l2_persist.reset();
                    perf::state().l2_persist.hit(false, "apply_failed", true);
                }
            }
        } else if (cfg_.profile.precision.paths.l2_persist != gpu::L2PersistMode::active_state) {
            perf::state().l2_persist.hit(false, "disabled by profile", false);
        } else if (per_slot_gdp_bytes * 10u > cfg_.facts.l2_bytes * 9u) {
            perf::state().l2_persist.hit(false, "state exceeds L2", false);
        } else {
            perf::state().l2_persist.hit(false, "unavailable", false);
        }

        st.gdp_stash_max_rows = k_max_step_rows;
        const int ch = gdp_channels(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim,
                                    arch.num_householder);
        const std::size_t cin_b = math::align_up(
            static_cast<std::size_t>(st.gdp_stash_max_rows) * ch * sizeof(uint16_t), k_align);
        const std::size_t a_b = math::align_up(
            static_cast<std::size_t>(st.gdp_stash_max_rows) * model_.gdn_k_heads * sizeof(uint16_t),
            k_align);
        const std::size_t b_b = math::align_up(
            static_cast<std::size_t>(st.gdp_stash_max_rows) * arch.num_householder *
                model_.gdn_k_heads * sizeof(uint16_t),
            k_align);
        const std::size_t desc_b = math::align_up(
            static_cast<std::size_t>(st.num_gdp) * sizeof(kernels_nc::GdpCommitLayerArgs), k_align);
        const std::size_t stash_total =
            static_cast<std::size_t>(st.num_gdp) * (cin_b + a_b + b_b) + desc_b +
            math::align_up(sizeof(kernels::TreeCommit), k_align) +
            math::align_up(k_max_active_slots * sizeof(kernels::SlotInput), k_align) +
            math::align_up(k_max_active_slots * sizeof(int32_t), k_align) +
            math::align_up(k_max_active_slots * sizeof(kernels::SlotTreeCommit), k_align);
        st.gdp_stash_arena.resize(stash_total, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(st.gdp_stash_arena.data(), 0, stash_total, stream_.get()));

        auto* sp = static_cast<std::byte*>(st.gdp_stash_arena.data());
        st.gdp_conv_in_stash.resize(static_cast<std::size_t>(st.num_gdp));
        st.gdp_a_stash.resize(static_cast<std::size_t>(st.num_gdp));
        st.gdp_b_stash.resize(static_cast<std::size_t>(st.num_gdp));
        for (int g = 0; g < st.num_gdp; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            st.gdp_conv_in_stash[gi] = reinterpret_cast<__nv_bfloat16*>(sp); sp += cin_b;
            st.gdp_a_stash[gi] = reinterpret_cast<__nv_bfloat16*>(sp); sp += a_b;
            st.gdp_b_stash[gi] = reinterpret_cast<__nv_bfloat16*>(sp); sp += b_b;
        }
        st.dev_gdp_commit_descs = reinterpret_cast<kernels_nc::GdpCommitLayerArgs*>(sp);
        sp += desc_b;
        st.dev_flush_tree_commit = reinterpret_cast<kernels::TreeCommit*>(sp);
        sp += math::align_up(sizeof(kernels::TreeCommit), k_align);
        st.dev_flush_slots = reinterpret_cast<kernels::SlotInput*>(sp);
        sp += math::align_up(k_max_active_slots * sizeof(kernels::SlotInput), k_align);
        st.dev_flush_accepted = reinterpret_cast<int32_t*>(sp);
        sp += math::align_up(k_max_active_slots * sizeof(int32_t), k_align);
        st.dev_flush_commits = reinterpret_cast<kernels::SlotTreeCommit*>(sp);

        std::vector<kernels_nc::GdpCommitLayerArgs> h_descs(
            static_cast<std::size_t>(st.num_gdp));
        for (const LayerWeights& lw : weights_->layers) {
            if (lw.mixer != MixerKind::gdp) continue;
            const auto gi = static_cast<std::size_t>(lw.gdp_index);
            h_descs[gi] = kernels_nc::GdpCommitLayerArgs{
                .a_stash = st.gdp_a_stash[gi],
                .b_stash = st.gdp_b_stash[gi],
                .conv_in_stash = st.gdp_conv_in_stash[gi],
                .conv_w = lw.gdp.conv_w,
                .neg_exp_a = lw.gdp.neg_exp_a,
                .dt_bias = lw.gdp.dt_bias,
                .conv_state = st.gdp_conv[gi],
                .rec_state = st.gdp_rec[gi],
                .conv_slot_stride_elems = st.gdp_conv_slot_stride,
                .rec_slot_stride_elems = st.gdp_rec_slot_stride,
                .a_stride = model_.gdn_k_heads,
                .b_stride = arch.num_householder * model_.gdn_k_heads,
            };
        }
        CUDA_CHECK(cudaMemcpyAsync(st.dev_gdp_commit_descs, h_descs.data(),
                                   h_descs.size() * sizeof(kernels_nc::GdpCommitLayerArgs),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }

    {
        st.host_slot_pages.assign(static_cast<std::size_t>(st.max_slots), {});
        st.host_slot_pos.assign(static_cast<std::size_t>(st.max_slots), 0);
        st.prev_chunk_last_pos.assign(static_cast<std::size_t>(st.max_slots), -1);

        Bump mb;
        const std::size_t bt_off = model::bump_offset(
            mb, static_cast<std::size_t>(st.max_slots) *
                    static_cast<std::size_t>(st.max_pages_per_slot) * sizeof(int32_t));
        const std::size_t btok_off = model::bump_offset(mb, k_max_step_rows * sizeof(int32_t));
        const std::size_t bsl_off =
            model::bump_offset(mb, k_max_active_slots * sizeof(kernels::SlotInput));
        const int bl_rows = static_cast<int>(pick_step_row_bucket(
            std::clamp(std::max({st.max_slots, max_verify_rows, k_max_decode_m}),
                       k_max_decode_m, k_max_step_rows)));
        const std::size_t blog_off = model::bump_offset(
            mb, static_cast<std::size_t>(bl_rows) * static_cast<std::size_t>(model_.vocab_size) *
                    sizeof(float));
        st.slot_meta_arena.resize(mb.offset, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(st.slot_meta_arena.data(), 0, mb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(st.slot_meta_arena.data());
        st.dev_block_tables = reinterpret_cast<int32_t*>(base + bt_off);
        st.dev_batch_tokens = reinterpret_cast<int32_t*>(base + btok_off);
        st.dev_batch_slots = reinterpret_cast<kernels::SlotInput*>(base + bsl_off);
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

        kernels::moe::Shape mshape{
            .hidden = arch.moe_latent_dim,
            .inter = arch.moe_inter_size,
            .experts = model_.experts,
            .top_k = model_.top_k,
            .act = kernels::moe::MoeAct::squared_relu_tanh,
            .act_clamp = arch.act_clamp,
        };
        const int moe_prefill_cap = cfg_.profile.prefill_chunk_tokens;
        const auto moe_ws = kernels::moe::workspace_bytes(
            nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths), k_max_step_rows,
            std::max(moe_prefill_cap, k_max_step_rows), mshape);
        st.moe_scratch_bytes = std::max<std::size_t>(moe_ws.scratch_bytes, 4096);
        st.moe_counter_bytes = std::max<std::size_t>(moe_ws.counter_bytes, 256);
        const auto rws = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths,
            std::max(k_max_decode_m, kernels::dense::k_max_batch_decode_m), model_.experts);
        st.router_scratch_bytes = std::max<std::size_t>(rws.scratch_bytes, 4096);
        st.router_counter_bytes = std::max<std::size_t>(rws.counter_bytes, 256);

        Bump fb;
        const std::size_t in_off = model::bump_offset(fb, sizeof(StepInDev));
        const std::size_t emb_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t yf_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t prev_h_off =
            model::bump_offset(fb, static_cast<std::size_t>(st.max_slots) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t log_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) * v * sizeof(float));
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
            model::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) * v * sizeof(float));
        const std::size_t vres_off =
            model::bump_offset(fb, static_cast<std::size_t>(v) * sizeof(float));
        const std::size_t prop_off = model::bump_offset(fb, k_max_wide_verify_m * sizeof(int32_t));
        const std::size_t bm_off = model::bump_offset(
            fb, static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words * sizeof(uint32_t));
        const std::size_t pen_off = model::bump_offset(fb, penalty_dev_bytes(v));
        const std::size_t mws_off = model::bump_offset(fb, st.moe_scratch_bytes);
        const std::size_t mcnt_off = model::bump_offset(fb, st.moe_counter_bytes);
        const std::size_t rws_off = model::bump_offset(fb, st.router_scratch_bytes);
        const std::size_t rcnt_off = model::bump_offset(fb, st.router_counter_bytes);
        const std::size_t tspec_off = model::bump_offset(fb, sizeof(kernels::TreeSpec));
        const std::size_t tcom_off = model::bump_offset(fb, sizeof(kernels::TreeCommit));
        const std::size_t temit_off =
            model::bump_offset(fb, k_nemochonk_max_tree_nodes * sizeof(int32_t));

        st.fixed_io_arena.resize(fb.offset, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(st.fixed_io_arena.data(), 0, fb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(st.fixed_io_arena.data());
        st.step_in_dev = reinterpret_cast<StepInDev*>(base + in_off);
        st.dev_embed_stage = reinterpret_cast<__nv_bfloat16*>(base + emb_off);
        st.dev_y_final = reinterpret_cast<__nv_bfloat16*>(base + yf_off);
        st.prev_chunk_last_h = reinterpret_cast<__nv_bfloat16*>(base + prev_h_off);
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
        bind_penalty_dev(base + pen_off, v, st.penalty_buf);
        st.moe_scratch = base + mws_off;
        st.moe_counters = reinterpret_cast<uint32_t*>(base + mcnt_off);
        st.router_scratch = base + rws_off;
        st.router_counters = reinterpret_cast<uint32_t*>(base + rcnt_off);
        st.dev_tree_spec = reinterpret_cast<kernels::TreeSpec*>(base + tspec_off);
        st.dev_tree_commit = reinterpret_cast<kernels::TreeCommit*>(base + tcom_off);
        st.dev_tree_emitted = reinterpret_cast<int32_t*>(base + temit_off);

        st.step_io.allocate(false);

        const std::size_t pinned_bytes =
            math::align_up(sizeof(int32_t) * k_max_step_rows, k_align) +
            math::align_up(sizeof(int32_t) * k_max_step_rows, k_align) +
            math::align_up(sizeof(int32_t) * 2u, k_align) +
            math::align_up(sizeof(kernels::head::AcceptResult), k_align) +
            math::align_up(sizeof(kernels::TreeCommit), k_align) +
            math::align_up(sizeof(int32_t) * k_nemochonk_max_tree_nodes, k_align) +
            math::align_up(sizeof(kernels::TreeCommit), k_align) +
            math::align_up(sizeof(kernels::SlotInput) * k_max_active_slots, k_align) +
            math::align_up(sizeof(int32_t) * k_max_active_slots, k_align) +
            math::align_up(sizeof(kernels::SlotTreeCommit) * k_max_active_slots, k_align) +
            math::align_up(static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words *
                               sizeof(uint32_t),
                           k_align) +
            penalty_host_bytes();
        if (st.flush_h2d_in_flight && st.ev_flush_h2d_done) {
            cuda::drain_teardown(st.ev_flush_h2d_done);
            st.flush_h2d_in_flight = false;
        }
        auto pinned_opt = cuda::try_pin(pinned_bytes);
        if (!pinned_opt.has_value()) {
            perf::state().note("unpinned_host",
                               "nemochonk: IO staging buffer fell back to pageable");
        }
        st.io_pinned = pinned_opt.has_value() ? std::move(*pinned_opt)
                                              : cuda::PinnedHost::unpinned(pinned_bytes);
        auto* hp = static_cast<std::byte*>(st.io_pinned.data());
        st.host_out_token_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * k_max_step_rows, k_align);
        st.host_batch_tokens_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * k_max_step_rows, k_align);
        st.host_special_ids_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * 2u, k_align);
        st.host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(hp);
        hp += math::align_up(sizeof(kernels::head::AcceptResult), k_align);
        st.host_tree_commit_pinned = reinterpret_cast<kernels::TreeCommit*>(hp);
        hp += math::align_up(sizeof(kernels::TreeCommit), k_align);
        st.host_tree_emitted_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * k_nemochonk_max_tree_nodes, k_align);
        st.host_flush_tree_commit_pinned = reinterpret_cast<kernels::TreeCommit*>(hp);
        hp += math::align_up(sizeof(kernels::TreeCommit), k_align);
        st.host_flush_slots_pinned = reinterpret_cast<kernels::SlotInput*>(hp);
        hp += math::align_up(sizeof(kernels::SlotInput) * k_max_active_slots, k_align);
        st.host_flush_accepted_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * k_max_active_slots, k_align);
        st.host_flush_commits_pinned = reinterpret_cast<kernels::SlotTreeCommit*>(hp);
        hp += math::align_up(sizeof(kernels::SlotTreeCommit) * k_max_active_slots, k_align);
        st.host_bitmask_pinned = reinterpret_cast<uint32_t*>(hp);
        hp += math::align_up(static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words *
                                 sizeof(uint32_t),
                             k_align);
        bind_penalty_host(hp, st.penalty_buf);
        if (!st.ev_flush_h2d_done) st.ev_flush_h2d_done = cuda::Event::create();
        st.flush_h2d_in_flight = false;
    }

    st.batch_sampler.init(model_.vocab_size, st.max_slots, st.batch_logits_rows, stream_.get(),
                          0.0f, kernels::head::pruned::k_max_batch_rows,
                          kernels::head::pruned::k_max_top_k);

    if (weights_->moe_host_layers > 0 && weights_->spill_moe == nullptr &&
        st.prefetch_stream_.get() == nullptr) {
        st.prefetch_stream_ = cuda::OwnedStream::create(true);
        st.ev_pre_moe_ready_ = cuda::Event::create();
        st.ev_prefetch_done_ = cuda::Event::create();
    }
    if (st.shared_stream_.get() == nullptr) {
        st.shared_stream_ = cuda::OwnedStream::create(true);
        st.ev_shared_start_ = cuda::Event::create();
        st.ev_shared_done_ = cuda::Event::create();
    }

    cuda::sync_setup(stream_.get());
    measure_and_alloc_decode_scratch();
}

void NemochonkRuntime::ensure_mapped_ctx(int needed_tokens, Stream s) {
    State& st = *state_;
    if (needed_tokens <= st.mapped_ctx) return;
    SEPPIA_CHECK(needed_tokens <= st.max_ctx, "nemochonk: sequence exceeds max_ctx_tokens");
    const int pt = kernels::attn::k_kv_page_tokens;
    const int target_pages = std::min(st.max_kv_pages, math::ceil_div(needed_tokens, pt));
    (void)grow_kv_pages(target_pages);
    (void)s;
}

BatchSpec NemochonkRuntime::batch_spec() const noexcept {
    const State& st = *state_;
    const ArchConfig& arch = weights_->arch;
    const int pt = kernels::attn::k_kv_page_tokens;
    const std::size_t page_b =
        static_cast<std::size_t>(st.num_dsa) * single_layer_kv_bytes(st.kv_fmt, pt, model_).sum();
    const bool has_rec = st.num_gdp > 0 || kv::is_sealed(st.kv_fmt);
    const std::size_t seal_ckpt_b =
        kv::is_sealed(st.kv_fmt)
            ? static_cast<std::size_t>(st.num_dsa) *
                  (2u * kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim) +
                   2u * kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim))
            : 0;
    const std::size_t ckpt_b = slot_gdp_bytes(arch) + seal_ckpt_b;
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, st.max_pages_per_slot)) * sizeof(int32_t);
    const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t slot_b = ckpt_b + sampler_slot_b + bt_b + logits_b;
    const int reported_max_slots = st.batch_pool_initialized ? st.max_slots : 32;
    const int reported_ckpt_slots =
        st.batch_pool_initialized ? st.checkpoint_slots
                                  : (has_rec ? models::k_max_checkpoint_slots : 0);
    const int max_verify_cap = k_max_step_rows;
    const int reported_verify_rows =
        st.batch_pool_initialized ? std::min(st.batch_logits_rows, max_verify_cap) : max_verify_cap;
    return BatchSpec{
        .branch_mode = has_rec ? BranchMode::checkpointed : BranchMode::any_page,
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
            (drafter_ != nullptr)
                ? std::min(reported_max_slots, drafter_->slot_caps().max_neural_slots)
                : 0,
        .max_suffix_spec_slots = reported_max_slots,
        .max_spec_verify_rows = reported_verify_rows,
        .spec_verify_row_bytes = models::Sampler::per_verify_row_bytes(model_.vocab_size),
        .packed_prefill_cap_tokens = 0,
        .has_offloaded_experts =
            cfg_.memory_plan.has_spilled_experts || weights_->moe_cache.is_degraded() ||
            (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0),
    };
}

void NemochonkRuntime::init_batch_pool(const PoolConfig& cfg) {
    flush_pending_gdp_if_needed(stream_.get());
    invalidate_step_graphs();
    const int pt = kernels::attn::k_kv_page_tokens;
    const ElasticCtxBounds bounds = resolve_elastic_ctx_bounds(cfg, pt);
    allocate_state_core(bounds.reserved_ctx_tokens, std::max(1, cfg.max_slots),
                        bounds.reserved_kv_pages, bounds.initial_kv_pages, cfg.checkpoint_slots,
                        cfg.max_spec_verify_rows);
    state_->batch_pool_initialized = true;
    ensure_taps_buffers();
    if (weights_->spill_moe == nullptr) {
        const int chunk = cfg.prefill_chunk_tokens > 0 ? cfg.prefill_chunk_tokens
                                                       : cfg_.profile.prefill_chunk_tokens;
        ensure_prefill_scratch(chunk);
        ensure_prefill_taps_cap(chunk);
    }
}

void NemochonkRuntime::ensure_taps_buffers() {
    if (state_ == nullptr || num_taps_ <= 0) return;
    const int need_rows = std::max(k_max_wide_verify_m, state_->batch_logits_rows);
    if (state_->dev_taps != nullptr && state_->dev_taps_max_rows >= need_rows &&
        state_->dev_taps_num_taps == num_taps_) {
        return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(num_taps_) *
                                  static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const std::size_t taps_b = math::align_up(static_cast<std::size_t>(need_rows) * row_bytes, k_align);
    const std::size_t comp_b =
        math::align_up(static_cast<std::size_t>(k_max_wide_verify_m) * row_bytes, k_align);
    state_->taps_arena.resize(taps_b + comp_b, stream_.get());
    CUDA_CHECK(cudaMemsetAsync(state_->taps_arena.data(), 0, taps_b + comp_b, stream_.get()));
    auto* base = static_cast<std::byte*>(state_->taps_arena.data());
    state_->dev_taps = reinterpret_cast<__nv_bfloat16*>(base);
    state_->dev_taps_compact = reinterpret_cast<__nv_bfloat16*>(base + taps_b);
    state_->dev_taps_max_rows = need_rows;
    state_->dev_taps_num_taps = num_taps_;
}

void NemochonkRuntime::ensure_prefill_taps_cap(int rows) {
    if (state_ == nullptr || num_taps_ <= 0 || rows <= 0) return;
    if (state_->dev_prefill_taps != nullptr && state_->dev_prefill_taps_cap_rows >= rows) return;
    const std::size_t bytes = static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(num_taps_) *
                              static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    state_->prefill_taps_arena.resize(bytes, stream_.get());
    state_->dev_prefill_taps = static_cast<__nv_bfloat16*>(state_->prefill_taps_arena.data());
    state_->dev_prefill_taps_cap_rows = rows;
}

namespace {

model::ElasticVmmResult run_nemochonk_elastic_kv(State& st, Weights& weights,
                                                 const ModelConfig& model, const RuntimeConfig& cfg,
                                                 Stream stream, draft::Drafter* drafter,
                                                 int target_pages, int min_target_pages,
                                                 bool is_grow, bool release_to_driver,
                                                 std::function<void()> before_remap) {
    const int pt = kernels::attn::k_kv_page_tokens;
    const KvLayerBytes page_b = single_layer_kv_bytes(st.kv_fmt, pt, model);
    const bool kv_res = st.kv_resident.is_active();
    std::vector<model::KvVmmPlane> planes;
    planes.reserve(static_cast<std::size_t>(st.num_dsa) * (kv_res ? 1u : 4u));
    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (!kv_res) {
            planes.push_back({&st.kv_k_heaps[fi], st.kv_k[fi], page_b.k});
            planes.push_back({&st.kv_v_heaps[fi], st.kv_v[fi], page_b.v});
            if (page_b.aux > 0) {
                planes.push_back({&st.kv_aux_heaps[fi], st.kv_aux[fi], page_b.aux});
            }
        }
        if (page_b.pool > 0) {
            planes.push_back({&st.idx_pool_heaps[fi], st.idx_k_pool[fi], page_b.pool});
        }
    }
    const std::array<Stream, 2> aux_streams{st.prefetch_stream_.get(), st.shared_stream_.get()};
    const bool is_wddm = cfg.facts.is_wddm;
    const std::optional<std::size_t> retry_floor =
        cfg.has_user_vram_limit
            ? std::nullopt
            : std::optional<std::size_t>{vram::steady_floor_bytes(is_wddm, cfg.facts.vram_bytes)};
    const bool any_fallback = std::ranges::any_of(
        planes, [](const model::KvVmmPlane& p) { return p.heap && p.heap->is_fallback(); });
    const int prev_pages = st.mapped_kv_pages;
    const model::ElasticVmmContext ctx{
        .kv_planes = planes,
        .reservoir = &st.kv_reservoir,
        .moe_bank = kv_res ? nullptr : &weights.moe_cache,
        .spill_moe = kv_res ? nullptr : weights.spill_moe.get(),
        .drafter = drafter,
        .stream = stream,
        .aux_sync_streams = aux_streams,
        .vram_floor_bytes = cfg.vram_floor_bytes,
        .retry_vram_floor_bytes = retry_floor,
        .init_mapped_pages = std::max(1, st.init_mapped_ctx / pt),
        .max_pages = st.max_kv_pages,
        .current_mapped_pages = prev_pages,
        .min_target_pages = min_target_pages,
        .is_initial_map = false,
        .is_wddm = is_wddm,
        .release_to_driver = release_to_driver,
        .log_prefix = "nemochonk",
        .before_remap = any_fallback ? before_remap : std::function<void()>{},
        .reclaim_graphs = any_fallback ? std::function<void()>{} : std::move(before_remap),
    };
    const model::ElasticVmmResult res =
        is_grow ? model::elastic_vmm_grow(ctx, target_pages)
                : model::elastic_vmm_shrink(ctx, target_pages);
    if (kv_res && is_grow && res.mapped_pages > prev_pages) {
        try {
            st.kv_resident.ensure_pages(res.mapped_pages, stream);
        } catch (const admission::Exhausted&) {
            model::ElasticVmmContext rb = ctx;
            rb.current_mapped_pages = res.mapped_pages;
            rb.init_mapped_pages = prev_pages;
            rb.before_remap = {};
            rb.reclaim_graphs = {};
            (void)model::elastic_vmm_shrink(rb, prev_pages);
            return model::ElasticVmmResult{.mapped_pages = prev_pages,
                                           .graphs_invalidated = res.graphs_invalidated,
                                           .oom_clamped = true};
        }
    }
    return res;
}

}  // namespace

int NemochonkRuntime::grow_kv_pages(int target_pages, int min_target_pages) {
    State& st = *state_;
    const model::ElasticVmmResult res = run_nemochonk_elastic_kv(
        st, *weights_, model_, cfg_, stream_.get(), drafter_, target_pages, min_target_pages, true,
        false, [this] { invalidate_step_graphs(); });
    st.mapped_kv_pages = res.mapped_pages;
    st.mapped_ctx = std::min(st.max_ctx, res.mapped_pages * kernels::attn::k_kv_page_tokens);
    return st.mapped_kv_pages;
}

int NemochonkRuntime::shrink_kv_pages(int target_pages, bool release_to_driver) {
    State& st = *state_;
    flush_pending_gdp_if_needed(stream_.get());
    const model::ElasticVmmResult res = run_nemochonk_elastic_kv(
        st, *weights_, model_, cfg_, stream_.get(), drafter_, target_pages, 0, false,
        release_to_driver, [this] { invalidate_step_graphs(); });
    st.mapped_kv_pages = res.mapped_pages;
    st.mapped_ctx = std::min(st.max_ctx, res.mapped_pages * kernels::attn::k_kv_page_tokens);
    return st.mapped_kv_pages;
}

void NemochonkRuntime::clamp_max_ctx_tokens(int new_max_ctx_tokens) {
    if (!state_ || new_max_ctx_tokens <= 0 || new_max_ctx_tokens >= state_->max_ctx) return;
    const int pt = kernels::attn::k_kv_page_tokens;
    State& st = *state_;
    st.max_ctx = new_max_ctx_tokens;
    st.max_kv_pages = std::min(st.max_kv_pages, math::ceil_div(st.max_ctx, pt));
    st.mapped_kv_pages = std::min(st.mapped_kv_pages, st.max_kv_pages);
    st.mapped_ctx = std::min(st.max_ctx, st.mapped_kv_pages * pt);
    st.init_mapped_ctx = std::min(st.max_ctx, st.init_mapped_ctx);
}

void NemochonkRuntime::reset_state() {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->recover(stream_.get());
    }
    if (state_->kv_resident.is_active()) {
        state_->kv_resident.reset_maps(stream_.get());
    }
    reset_slot(0);
    state_->cur_pos = 0;
}

void NemochonkRuntime::reset_slot(int32_t slot_id) {
    State& st = *state_;
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    if (slot_id < 0 || slot_id >= st.max_slots + st.checkpoint_slots) return;
    clear_slot_gdp_state(st, weights_->arch, slot_id, s);
    if (kv::is_sealed(st.kv_fmt) && st.num_dsa > 0) {
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
        const int64_t so = static_cast<int64_t>(slot_id) * st.sink_slot_stride;
        const int64_t wo = static_cast<int64_t>(slot_id) * st.win_slot_stride;
        for (int f = 0; f < st.num_dsa; ++f) {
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
        st.prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] = -1;
    }
}

void NemochonkRuntime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    State& st = *state_;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < st.max_slots,
                 "nemochonk::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= st.max_pages_per_slot,
                 "nemochonk::set_slot_pages: page_ids exceeds max_pages_per_slot");
    st.host_slot_pages[static_cast<std::size_t>(slot_id)].assign(page_ids.begin(), page_ids.end());
    if (!page_ids.empty()) {
        int32_t* dst = st.dev_block_tables +
                       static_cast<int64_t>(slot_id) * st.max_pages_per_slot;
        CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), page_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
}

void NemochonkRuntime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                          std::span<const int32_t> history_tokens) {
    state_->batch_sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void NemochonkRuntime::recover() {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->recover(stream_.get());
    }
}

void NemochonkRuntime::copy_slot(SlotRef dst, SlotRef src) {
    State& st = *state_;
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    const int dst_id = dst.kind == SlotKind::checkpoint ? (st.max_slots + dst.id) : dst.id;
    const int src_id = src.kind == SlotKind::checkpoint ? (st.max_slots + src.id) : src.id;
    copy_slot_gdp_state(st, weights_->arch, dst_id, src_id, s);
    if (kv::is_sealed(st.kv_fmt) && st.num_dsa > 0 && dst_id != src_id) {
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
        const int64_t ds = static_cast<int64_t>(dst_id) * st.sink_slot_stride;
        const int64_t ss = static_cast<int64_t>(src_id) * st.sink_slot_stride;
        const int64_t dw = static_cast<int64_t>(dst_id) * st.win_slot_stride;
        const int64_t sw = static_cast<int64_t>(src_id) * st.win_slot_stride;
        for (int f = 0; f < st.num_dsa; ++f) {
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
    if (dst.kind != SlotKind::checkpoint && dst.id >= 0 && dst.id < st.max_slots) {
        st.prev_chunk_last_pos[static_cast<std::size_t>(dst.id)] = -1;
    }
}

void NemochonkRuntime::copy_kv_pages(std::span<const int32_t> dst_pages,
                                     std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "nemochonk::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    State& st = *state_;
    const KvLayerBytes pb =
        single_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    Stream s = stream_.get();
    const bool kv_res = st.kv_resident.is_active();
    if (kv_res) {
        st.kv_resident.copy_pages(dst_pages, src_pages, s);
    }
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        SEPPIA_CHECK(dst_pid >= 0 && dst_pid < st.mapped_kv_pages && src_pid >= 0 &&
                         src_pid < st.mapped_kv_pages,
                     "nemochonk::copy_kv_pages: page_id out of range");
        if (dst_pid == src_pid) continue;
        const auto du = static_cast<std::size_t>(dst_pid);
        const auto su = static_cast<std::size_t>(src_pid);
        for (int f = 0; f < st.num_dsa; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (!kv_res) {
                if (pb.k > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(st.kv_k[fi]) + du * pb.k,
                        static_cast<const std::byte*>(st.kv_k[fi]) + su * pb.k, pb.k,
                        cudaMemcpyDeviceToDevice, s));
                }
                if (pb.v > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(st.kv_v[fi]) + du * pb.v,
                        static_cast<const std::byte*>(st.kv_v[fi]) + su * pb.v, pb.v,
                        cudaMemcpyDeviceToDevice, s));
                }
                if (pb.aux > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(st.kv_aux[fi]) + du * pb.aux,
                        static_cast<const std::byte*>(st.kv_aux[fi]) + su * pb.aux, pb.aux,
                        cudaMemcpyDeviceToDevice, s));
                }
            }
            if (pb.pool > 0) {
                CUDA_CHECK(cudaMemcpyAsync(st.idx_k_pool[fi] + du * pb.pool,
                                           st.idx_k_pool[fi] + su * pb.pool, pb.pool,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

void NemochonkRuntime::invalidate_kv_pages(std::span<const int32_t> page_ids) {
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.invalidate_pages(page_ids, stream_.get());
    }
}

std::size_t NemochonkRuntime::host_kv_pages_bytes(std::span<const int32_t> page_ids) const {
    return (state_ && state_->kv_resident.is_active())
               ? state_->kv_resident.host_pages_bytes(page_ids)
               : 0;
}

void NemochonkRuntime::pack_host_kv_pages(std::span<const int32_t> page_ids,
                                          std::size_t offset_bytes, std::size_t len_bytes,
                                          std::byte* dst) const {
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.pack_host_pages(page_ids, offset_bytes, len_bytes, dst);
    }
}

void NemochonkRuntime::unpack_host_kv_pages(std::span<const int32_t> page_ids,
                                            std::size_t offset_bytes, std::size_t len_bytes,
                                            const std::byte* src) {
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.unpack_host_pages(page_ids, offset_bytes, len_bytes, src,
                                              stream_.get());
    }
}

KvResidentRuntimeStats NemochonkRuntime::kv_resident_stats() const noexcept {
    if (!state_ || !state_->kv_resident.is_active()) return {};
    const model::KvResidentStats st = state_->kv_resident.cached_stats();
    return KvResidentRuntimeStats{
        .is_active = st.is_active,
        .resident_pages = st.resident_pages,
        .hits = st.hits,
        .misses = st.misses,
        .hit_pct = st.hit_pct,
    };
}

void NemochonkRuntime::prepare_page_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    if (state_slot.has_value()) {
        flush_pending_gdp_if_needed(stream);
    }
    if (state_ && state_->kv_resident.is_active()) {
        state_->kv_resident.drain_d2h_host();
        cuda::sync_download(stream);
    }
}

bool NemochonkRuntime::describe_page_segments(std::span<const int32_t> page_ids,
                                              std::optional<SlotRef> state_slot,
                                              cuda::PackPlan& plan) const {
    const State& st = *state_;
    const ArchConfig& arch = weights_->arch;
    const KvLayerBytes pb =
        single_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    plan.clear();
    plan.segments.reserve(static_cast<std::size_t>(st.num_dsa) * 4u +
                          (state_slot.has_value() ? static_cast<std::size_t>(st.num_gdp) * 2u : 0u));
    const bool kv_res = st.kv_resident.is_active();
    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (!kv_res) {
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
        if (pb.pool > 0) {
            cuda::append_coalesced_plane_segments(plan, st.idx_k_pool[fi], pb.pool, page_ids,
                                                  st.mapped_kv_pages);
        }
    }
    if (state_slot.has_value()) {
        const int sid = state_slot->kind == SlotKind::checkpoint ? (st.max_slots + state_slot->id)
                                                                 : state_slot->id;
        if (kv::is_sealed(st.kv_fmt) && st.num_dsa > 0) {
            const std::size_t sink_b =
                kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
            const std::size_t win_b =
                kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
            const std::size_t so =
                static_cast<std::size_t>(sid) * static_cast<std::size_t>(st.sink_slot_stride);
            const std::size_t wo =
                static_cast<std::size_t>(sid) * static_cast<std::size_t>(st.win_slot_stride);
            for (int f = 0; f < st.num_dsa; ++f) {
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
        if (st.num_gdp > 0) {
            const std::size_t conv_b =
                gdp_conv_layer_elems(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim,
                                     model_.gdn_conv_k, arch.num_householder) *
                sizeof(float);
            const std::size_t rec_b =
                gdp_rec_layer_elems(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim) *
                sizeof(float);
            for (int g = 0; g < st.num_gdp; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                plan.push(st.gdp_conv[gi] + static_cast<std::size_t>(sid) *
                                                static_cast<std::size_t>(st.gdp_conv_slot_stride),
                          conv_b);
                plan.push(st.gdp_rec[gi] + static_cast<std::size_t>(sid) *
                                               static_cast<std::size_t>(st.gdp_rec_slot_stride),
                          rec_b);
            }
        }
    }
    return true;
}

void NemochonkRuntime::finalize_page_unpack(Stream, std::optional<SlotRef> state_slot) {
    State& st = *state_;
    if (state_slot.has_value() && state_slot->kind != SlotKind::checkpoint &&
        state_slot->id >= 0 && state_slot->id < st.max_slots) {
        st.prev_chunk_last_pos[static_cast<std::size_t>(state_slot->id)] = -1;
    }
}

bool NemochonkRuntime::sleep_to_ram(std::size_t ram_floor_bytes) {
    flush_pending_gdp_if_needed(stream_.get());
    invalidate_step_graphs();
    if (!weights_->heap.can_park_to_host()) return false;
    return weights_->heap.park_to_host(stream_.get(), ram_floor_bytes);
}

std::size_t NemochonkRuntime::vision_encode_scratch_bytes(
    std::span<const PromptImage> images) const {
    return measure_vision_request(images, vision_.get());
}

bool NemochonkRuntime::wake_from_ram() {
    if (!weights_->heap.is_parked()) return true;
    return weights_->heap.restore_from_host(stream_.get());
}

void NemochonkRuntime::clear_caches() {
    invalidate_step_graphs();
    if (state_) {
        cuda::sync_setup(stream_.get());
        state_->prefill_scratch.resize(0, stream_.get());
        state_->prefill_scratch_hwm = 0;
    }
    if (drafter_) drafter_->clear_caches();
}

KvMemoryStats NemochonkRuntime::kv_memory_stats() const noexcept {
    const State& st = *state_;
    std::size_t committed = 0;
    std::size_t reserved = 0;
    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        committed += st.kv_k_heaps[fi].mapped_bytes() + st.kv_v_heaps[fi].mapped_bytes() +
                     st.kv_aux_heaps[fi].mapped_bytes() + st.idx_pool_heaps[fi].mapped_bytes();
        reserved += st.kv_k_heaps[fi].reserved_bytes() + st.kv_v_heaps[fi].reserved_bytes() +
                    st.kv_aux_heaps[fi].reserved_bytes() + st.idx_pool_heaps[fi].reserved_bytes();
    }
    return KvMemoryStats{committed, reserved};
}

}  // namespace seppia::models::nemochonk
