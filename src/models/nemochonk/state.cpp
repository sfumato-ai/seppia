#include "models/nemochonk/state.h"

#include "mem/admission.h"
#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "seppia/vram.h"
#include "mem/layout.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "models/common/vision/layout.h"
#include "models/common/reclaim.h"
#include "weights/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr std::size_t k_align = weights::k_align_bytes;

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

void Model::flush_pending_gdp_if_needed(Stream s) {
    State& st = *state_;
    if (!st.pending_gdp.has_pending()) return;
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
    st.pending_gdp.flush(
        s,
        [&](const spec::PendingSoloUpload& up) {
            kernels_nc::gdp_commit_all_layers(st.dev_gdp_commit_descs, st.num_gdp, up.commit_dev,
                                              gshape, s);
        },
        [&](const spec::PendingBatchUpload& up) {
            kernels_nc::gdp_commit_slots_all_layers(st.dev_gdp_commit_descs, st.num_gdp,
                                                    up.slots_dev, up.accepted_dev, up.commits_dev,
                                                    up.bucket_slots, gshape, s);
        });
}

void Model::allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                                int initial_kv_pages, int checkpoint_slots, int max_verify_rows) {
    State& st = *state_;
    const ArchConfig& arch = weights_->arch;
    const kv::Format fmt = require_kv_format(cfg_.profile.precision.kv);
    const int pt = kernels::attn::k_kv_page_tokens;

    st.num_dsa = arch.schedule.num_dsa;
    st.num_gdp = arch.schedule.num_gdp;
    const int eff_max_slots = std::max(1, max_slots);
    const int eff_ckpt_slots = std::clamp(checkpoint_slots, 0, models::k_max_checkpoint_slots);
    const int total_slots = eff_max_slots + eff_ckpt_slots;
    (void)pruned_head_.try_init(cfg_.use_pruned_unembed, weights_->lm_head, model_.vocab_size,
                                cfg_.facts, stream_.get(), cfg_.vram_floor_bytes,
                                "nemochonk: pruned unembed skipped (low VRAM)");

    const int res_pages = std::max(1, reserved_kv_pages);
    const int init_pages =
        std::clamp(initial_kv_pages > 0 ? initial_kv_pages : res_pages, 1, res_pages);
    const int max_pages_per_slot = math::ceil_div(max_ctx_tokens, pt);
    st.kv_grow_active = cfg_.kv_grow && cuda::vmm_supported() && (init_pages < res_pages);

    const KvLayerBytes page_b = single_layer_kv_bytes(fmt, pt, model_);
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

    kv_.resident.release();
    kv_.format = fmt;
    kv_.page_tokens = pt;
    kv_.num_layers = st.num_dsa;
    kv_.max_ctx = max_ctx_tokens;
    kv_.init_mapped_ctx = std::min(kv_.max_ctx, init_pages * pt);
    kv_.mapped_ctx = kv_.init_mapped_ctx;
    kv_.max_pages = res_pages;
    kv_.init_mapped_pages = init_pages;
    kv_.mapped_pages = init_pages;
    ++kv_.generation;
    kv_.k_page_bytes = page_b.k;
    kv_.v_page_bytes = page_b.v;
    kv_.aux_page_bytes = page_b.aux;
    kv_.index_page_bytes = page_b.pool;

    const auto n_dsa = static_cast<std::size_t>(st.num_dsa);
    kv_.k_heaps.clear();
    kv_.v_heaps.clear();
    kv_.aux_heaps.clear();
    kv_.index_heaps.clear();
    kv_.k_heaps.resize(n_dsa);
    kv_.v_heaps.resize(n_dsa);
    kv_.aux_heaps.resize(n_dsa);
    kv_.index_heaps.resize(n_dsa);
    kv_.k_ptrs.assign(n_dsa, nullptr);
    kv_.v_ptrs.assign(n_dsa, nullptr);
    kv_.aux_ptrs.assign(n_dsa, nullptr);
    kv_.index_ptrs.assign(n_dsa, nullptr);
    kv_.k_sink_ptrs.assign(n_dsa, nullptr);
    kv_.v_sink_ptrs.assign(n_dsa, nullptr);
    kv_.k_win_ptrs.assign(n_dsa, nullptr);
    kv_.v_win_ptrs.assign(n_dsa, nullptr);
    kv_.sink_slot_stride_bytes = 0;
    kv_.win_slot_stride_bytes = 0;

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

    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        kv_.k_ptrs[fi] = init_heap(kv_.k_heaps[fi], res_k_bytes, init_k_bytes);
        kv_.v_ptrs[fi] = init_heap(kv_.v_heaps[fi], res_v_bytes, init_v_bytes);
        kv_.aux_ptrs[fi] = init_heap(kv_.aux_heaps[fi], res_aux_bytes, init_aux_bytes);
        kv_.index_ptrs[fi] = init_heap(kv_.index_heaps[fi], res_idx_bytes, init_idx_bytes);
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
            n_dsa, model::KvResidentPlaneSpec{page_b.k, page_b.v, page_b.aux});
        kv_.resident.init(
            model::KvResidentConfig{
                .num_layers = st.num_dsa,
                .max_pages = res_pages,
                .resident_pages = cfg_.memory_plan.resident_pages,
                .initial_pages = init_pages,
                .max_active_slots = eff_max_slots,
                .sparse_block_tokens = ratio,
                .max_selected_blocks_per_row = top_blocks,
                .max_step_rows = gpu::kv_resident_max_step_rows(max_verify_rows, k_max_step_rows,
                                                                eff_max_slots),
                .prefill_stage_pages = stage_pages,
                .planes = planes,
                .headroom_bytes = vram::k_min_host_headroom_bytes,
            },
            stream_.get());
    }
    if (!st.q8_workspace.data()) {
        st.q8_workspace = cuda::DeviceBuffer(kernels::dense::q8_workspace_bytes());
        kernels::dense::init_q8_workspace(st.q8_workspace.data(), st.q8_workspace.bytes(),
                                          stream_.get());
    }

    if (kv::is_sealed(fmt) && st.num_dsa > 0) {
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
        kv_.sink_slot_stride_bytes = math::align_up(sink_b, k_align);
        kv_.win_slot_stride_bytes = math::align_up(win_b, k_align);
        const std::size_t total_fixed =
            n_dsa * 2u *
            (static_cast<std::size_t>(total_slots) * kv_.sink_slot_stride_bytes +
             static_cast<std::size_t>(total_slots) * kv_.win_slot_stride_bytes);
        st.kv_fixed_arena.resize(total_fixed, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(st.kv_fixed_arena.data(), 0, total_fixed, stream_.get()));
        auto* p = static_cast<std::byte*>(st.kv_fixed_arena.data());
        for (int f = 0; f < st.num_dsa; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const std::size_t sb =
                static_cast<std::size_t>(total_slots) * kv_.sink_slot_stride_bytes;
            const std::size_t wb =
                static_cast<std::size_t>(total_slots) * kv_.win_slot_stride_bytes;
            kv_.k_sink_ptrs[fi] = p;
            p += sb;
            kv_.v_sink_ptrs[fi] = p;
            p += sb;
            kv_.k_win_ptrs[fi] = p;
            p += wb;
            kv_.v_win_ptrs[fi] = p;
            p += wb;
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
        st.l2_persist.configure(
            l2::PersistBudget{
                .enabled =
                    cfg_.profile.precision.paths.l2_persist_state,
                .l2_bytes = cfg_.facts.l2_bytes,
                .persisting_l2_max_bytes = cfg_.facts.persisting_l2_max_bytes,
                .access_policy_max_window_bytes = cfg_.facts.access_policy_max_window_bytes,
            },
            st.gdp_rec_slot0_base, st.gdp_rec_slot0_bytes, per_slot_gdp_bytes, stream_.get());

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
            static_cast<std::size_t>(st.num_gdp) * (cin_b + a_b + b_b) + desc_b;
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
        st.pending_gdp.init(eff_max_slots, stream_.get());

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
        slots_.drain_uploads();
        st.prev_chunk_last_pos.assign(static_cast<std::size_t>(eff_max_slots), -1);

        Bump mb;
        const std::size_t bt_off = weights::bump_offset(
            mb, static_cast<std::size_t>(eff_max_slots) *
                    static_cast<std::size_t>(max_pages_per_slot) * sizeof(int32_t));
        const std::size_t btok_off = weights::bump_offset(mb, k_max_step_rows * sizeof(int32_t));
        const std::size_t bsl_off =
            weights::bump_offset(mb, k_max_active_slots * sizeof(kernels::SlotInput));
        const int bl_rows = static_cast<int>(pick_step_row_bucket(
            std::clamp(std::max({eff_max_slots, max_verify_rows, k_max_decode_m}),
                       k_max_decode_m, k_max_step_rows)));
        const std::size_t blog_off = weights::bump_offset(
            mb, static_cast<std::size_t>(bl_rows) * static_cast<std::size_t>(model_.vocab_size) *
                    sizeof(float));
        st.slot_meta_arena.resize(mb.offset, stream_.get());
        CUDA_CHECK(cudaMemsetAsync(st.slot_meta_arena.data(), 0, mb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(st.slot_meta_arena.data());
        auto* const dev_bt = reinterpret_cast<int32_t*>(base + bt_off);
        slots_.init(eff_max_slots, eff_ckpt_slots, max_pages_per_slot, dev_bt);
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
            .act = Activation::squared_relu_tanh,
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
        const std::size_t in_off = weights::bump_offset(fb, sizeof(StepInDev));
        const std::size_t emb_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t yf_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t prev_h_off =
            weights::bump_offset(fb, static_cast<std::size_t>(eff_max_slots) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t log_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) * v * sizeof(float));
        const std::size_t arg_off = weights::bump_offset(fb, k_max_step_rows * sizeof(int32_t));
        const std::size_t topk_id_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       kernels::head::pruned::k_max_top_k * sizeof(int32_t));
        const std::size_t topk_val_off =
            weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       kernels::head::pruned::k_max_top_k * sizeof(float));
        const std::size_t acc_off = weights::bump_offset(fb, sizeof(kernels::head::AcceptResult));
        const std::size_t hws_off = weights::bump_offset(fb, st.head_scratch_bytes);
        const std::size_t hcnt_off = weights::bump_offset(fb, st.head_counter_bytes);
        const std::size_t prop_off = weights::bump_offset(fb, k_max_wide_verify_m * sizeof(int32_t));
        const std::size_t bm_off = weights::bump_offset(
            fb, static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words * sizeof(uint32_t));
        const std::size_t mws_off = weights::bump_offset(fb, st.moe_scratch_bytes);
        const std::size_t mcnt_off = weights::bump_offset(fb, st.moe_counter_bytes);
        const std::size_t rws_off = weights::bump_offset(fb, st.router_scratch_bytes);
        const std::size_t rcnt_off = weights::bump_offset(fb, st.router_counter_bytes);
        const std::size_t tspec_off = weights::bump_offset(fb, sizeof(kernels::TreeSpec));
        const std::size_t tcom_off = weights::bump_offset(fb, sizeof(kernels::TreeCommit));
        const std::size_t temit_off =
            weights::bump_offset(fb, k_nemochonk_max_tree_nodes * sizeof(int32_t));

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
        st.dev_prop_tokens = reinterpret_cast<int32_t*>(base + prop_off);
        st.dev_bitmask = reinterpret_cast<uint32_t*>(base + bm_off);
        st.moe_scratch = base + mws_off;
        st.moe_counters = reinterpret_cast<uint32_t*>(base + mcnt_off);
        st.router_scratch = base + rws_off;
        st.router_counters = reinterpret_cast<uint32_t*>(base + rcnt_off);
        st.dev_tree_spec = reinterpret_cast<kernels::TreeSpec*>(base + tspec_off);
        st.dev_tree_commit = reinterpret_cast<kernels::TreeCommit*>(base + tcom_off);
        st.dev_tree_emitted = reinterpret_cast<int32_t*>(base + temit_off);

        step_io_.allocate(false, "nemochonk: StepIn/StepOut fell back to pageable host memory");

        const std::size_t pinned_bytes =
            math::align_up(sizeof(int32_t) * k_max_step_rows, k_align) +
            math::align_up(sizeof(int32_t) * k_max_step_rows, k_align) +
            math::align_up(sizeof(int32_t) * 2u, k_align) +
            math::align_up(sizeof(kernels::head::AcceptResult), k_align) +
            math::align_up(sizeof(kernels::TreeCommit), k_align) +
            math::align_up(sizeof(int32_t) * k_nemochonk_max_tree_nodes, k_align) +
            math::align_up(static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words *
                               sizeof(uint32_t),
                           k_align);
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
        st.host_bitmask_pinned = reinterpret_cast<uint32_t*>(hp);
    }

    sampler_.init(model_.vocab_size, slots_.max_slots, st.batch_logits_rows, stream_.get(), 0.0f,
                  kernels::head::pruned::k_max_batch_rows, kernels::head::pruned::k_max_top_k);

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

void Model::ensure_mapped_ctx(int needed_tokens, Stream) {
    if (needed_tokens <= kv_.mapped_ctx) return;
    SEPPIA_CHECK(needed_tokens <= kv_.max_ctx, "nemochonk: sequence exceeds max_ctx_tokens");
    const int pt = kv_.page_tokens;
    const int target_pages = std::min(kv_.max_pages, math::ceil_div(needed_tokens, pt));
    (void)grow_kv_pages(target_pages);
}

BatchSpec Model::batch_spec() const noexcept {
    const State& st = *state_;
    const ArchConfig& arch = weights_->arch;
    const int pt = kv_.page_tokens;
    const std::size_t page_b =
        static_cast<std::size_t>(st.num_dsa) * single_layer_kv_bytes(kv_.format, pt, model_).sum();
    const bool has_rec = st.num_gdp > 0 || kv::is_sealed(kv_.format);
    const std::size_t seal_ckpt_b =
        kv::is_sealed(kv_.format)
            ? static_cast<std::size_t>(st.num_dsa) *
                  (2u * kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim) +
                   2u * kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim))
            : 0;
    const std::size_t ckpt_b = slot_gdp_bytes(arch) + seal_ckpt_b;
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, slots_.max_pages_per_slot)) * sizeof(int32_t);
    const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t slot_b = ckpt_b + sampler_slot_b + bt_b + logits_b;
    const int reported_max_slots = st.batch_pool_initialized ? slots_.max_slots : 32;
    const int reported_ckpt_slots =
        st.batch_pool_initialized ? slots_.checkpoint_slots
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
        .max_kv_pages = kv_.max_pages,
        .mapped_kv_pages = kv_.mapped_pages,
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

void Model::init_batch_pool(const PoolConfig& cfg) {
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

void Model::ensure_taps_buffers() {
    if (state_ == nullptr || num_taps_ <= 0) return;
    const int need_rows = std::max(k_max_wide_verify_m, state_->batch_logits_rows);
    if (state_->dev_taps != nullptr && state_->dev_taps_max_rows >= need_rows &&
        state_->dev_taps_num_taps == num_taps_) {
        return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(num_taps_) *
                                  static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const std::size_t taps_b =
        math::align_up(static_cast<std::size_t>(need_rows) * row_bytes, k_align);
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

void Model::ensure_prefill_taps_cap(int rows) {
    if (state_ == nullptr || num_taps_ <= 0 || rows <= 0) return;
    if (state_->dev_prefill_taps != nullptr && state_->dev_prefill_taps_cap_rows >= rows) return;
    const std::size_t bytes = static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(num_taps_) *
                              static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    state_->prefill_taps_arena.resize(bytes, stream_.get());
    state_->dev_prefill_taps = static_cast<__nv_bfloat16*>(state_->prefill_taps_arena.data());
    state_->dev_prefill_taps_cap_rows = rows;
}

model::ElasticKvArgs Model::make_elastic_kv_args() {
    const bool is_wddm = cfg_.facts.is_wddm;
    const std::optional<std::size_t> retry_floor =
        cfg_.has_user_vram_limit
            ? std::nullopt
            : std::optional<std::size_t>{vram::steady_floor_bytes(is_wddm, cfg_.facts.vram_bytes)};
    return model::ElasticKvArgs{
        .moe_cache = weights_ ? &weights_->moe_cache : nullptr,
        .spill_moe = weights_ ? weights_->spill_moe.get() : nullptr,
        .model = this,
        .drafter = drafter_,
        .stream = stream_.get(),
        .vram_floor_bytes = cfg_.vram_floor_bytes,
        .retry_vram_floor_bytes = retry_floor,
        .is_wddm = is_wddm,
        .log_prefix = "nemochonk",
    };
}

int Model::grow_kv_pages(int target_pages, int min_target_pages) {
    const std::array<Stream, 2> aux_streams{state_->prefetch_stream_.get(),
                                            state_->shared_stream_.get()};
    model::ElasticKvArgs args = make_elastic_kv_args();
    args.aux_sync_streams = aux_streams;
    return kv_.grow_pages(target_pages, min_target_pages, args).mapped_pages;
}

int Model::shrink_kv_pages(int target_pages, bool release_to_driver) {
    flush_pending_gdp_if_needed(stream_.get());
    const std::array<Stream, 2> aux_streams{state_->prefetch_stream_.get(),
                                            state_->shared_stream_.get()};
    model::ElasticKvArgs args = make_elastic_kv_args();
    args.aux_sync_streams = aux_streams;
    return kv_.shrink_pages(target_pages, release_to_driver, args).mapped_pages;
}

void Model::clamp_max_ctx_tokens(int new_max_ctx_tokens) {
    kv_.clamp_max_ctx(new_max_ctx_tokens);
}

void Model::reset_state() {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->recover(stream_.get());
    }
    if (kv_.resident.is_active()) {
        kv_.resident.reset_maps(stream_.get());
    }
    reset_slot(0);
    state_->cur_pos = 0;
}

void Model::reset_slot(int32_t slot_id) {
    model::reset_slot_lifecycle(
        kv_, slots_, sampler_, slot_id, stream_.get(),
        [this](Stream s) { flush_pending_gdp_if_needed(s); },
        [this](int32_t sid, Stream s) {
            clear_slot_gdp_state(*state_, weights_->arch, sid, s);
            if (sid >= 0 && sid < slots_.max_slots) {
                state_->prev_chunk_last_pos[static_cast<std::size_t>(sid)] = -1;
            }
        });
}

void Model::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    slots_.set_slot_pages(slot_id, page_ids, stream_.get());
}

void Model::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                               std::span<const int32_t> history_tokens) {
    model::set_slot_modifiers(sampler_, slot_id, sampling, history_tokens, stream_.get());
}

void Model::recover() {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->recover(stream_.get());
    }
}

void Model::copy_slot(SlotRef dst, SlotRef src) {
    State& st = *state_;
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    const int dst_id = slots_.resolve_phys_slot(dst);
    const int src_id = slots_.resolve_phys_slot(src);
    copy_slot_gdp_state(st, weights_->arch, dst_id, src_id, s);
    kv_.copy_seal_slot(dst_id, src_id, s);
    if (dst.kind != SlotKind::checkpoint && src.kind != SlotKind::checkpoint) {
        slots_.copy_slot_meta(dst.id, src.id);
    }
    if (dst.kind != SlotKind::checkpoint && dst.id >= 0 && dst.id < slots_.max_slots) {
        st.prev_chunk_last_pos[static_cast<std::size_t>(dst.id)] = -1;
    }
}

void Model::copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages) {
    kv_.copy_kv_pages(dst_pages, src_pages, stream_.get());
}

void Model::invalidate_kv_pages(std::span<const int32_t> page_ids) {
    kv_.invalidate_kv_pages(page_ids, stream_.get());
}

std::size_t Model::host_kv_pages_bytes(std::span<const int32_t> page_ids) const {
    return kv_.host_kv_pages_bytes(page_ids);
}

void Model::pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                               std::size_t len_bytes, std::byte* dst) const {
    kv_.pack_host_kv_pages(page_ids, offset_bytes, len_bytes, dst);
}

void Model::unpack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                                 std::size_t len_bytes, const std::byte* src) {
    kv_.unpack_host_kv_pages(page_ids, offset_bytes, len_bytes, src, stream_.get());
}

KvResidentRuntimeStats Model::kv_resident_stats() const noexcept {
    return kv_.kv_resident_stats();
}

namespace {

constexpr uint32_t k_state_bundle_magic = 0x4E4D434Bu;
constexpr uint32_t k_state_bundle_schema_version = 1u;

bool slot_ref_in_bounds(const model::KvSlots& slots, SlotRef slot) noexcept {
    if (slot.kind == SlotKind::checkpoint) {
        return slot.id >= 0 && slot.id < slots.checkpoint_slots;
    }
    return slot.id >= 0 && slot.id < slots.max_slots;
}

}  // namespace

void Model::prepare_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    if (state_slot.has_value()) {
        flush_pending_gdp_if_needed(stream);
    }
    if (kv_.resident.is_active()) {
        kv_.resident.drain_d2h_host();
        cuda::sync_download(stream);
    }
}

bool Model::describe_state_bundle(std::span<const int32_t> page_ids,
                                  std::optional<SlotRef> state_slot,
                                  StateBundle& out_bundle) const {
    out_bundle = StateBundle{};
    if (!state_ || !weights_) return false;
    const State& st = *state_;
    if (state_slot.has_value() && !slot_ref_in_bounds(slots_, *state_slot)) return false;

    const std::optional<int> phys_slot =
        state_slot.has_value() ? std::optional<int>{slots_.resolve_phys_slot(*state_slot)}
                               : std::nullopt;
    cuda::PackPlan& plan = out_bundle.vram_segments;
    plan.segments.reserve(static_cast<std::size_t>(st.num_dsa) * 4u +
                          (phys_slot.has_value() ? static_cast<std::size_t>(st.num_gdp) * 2u : 0u));
    kv_.describe_kv_segments(page_ids, phys_slot, plan);

    if (phys_slot.has_value()) {
        const ArchConfig& arch = weights_->arch;
        const int sid = *phys_slot;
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
        out_bundle.slot_metadata = {
            static_cast<int32_t>(k_state_bundle_magic),
            static_cast<int32_t>(k_state_bundle_schema_version),
        };
    }
    out_bundle.host_mirror_bytes = host_kv_pages_bytes(page_ids);
    out_bundle.requires_host_visible_sync = (out_bundle.host_mirror_bytes > 0);
    out_bundle.family_magic = k_state_bundle_magic;
    out_bundle.schema_version = k_state_bundle_schema_version;
    return !out_bundle.empty();
}

void Model::finalize_unpack(Stream, std::optional<SlotRef> state_slot) {
    State& st = *state_;
    if (state_slot.has_value() && state_slot->kind != SlotKind::checkpoint &&
        state_slot->id >= 0 && state_slot->id < slots_.max_slots) {
        st.prev_chunk_last_pos[static_cast<std::size_t>(state_slot->id)] = -1;
    }
}

bool Model::apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) {
    if (!state_ || !slot_ref_in_bounds(slots_, state_slot)) return false;
    const bool has_slot_state = state_->num_gdp > 0 || kv::is_sealed(kv_.format);
    if (metadata.empty()) return !has_slot_state;
    if (metadata.size() != 2u) return false;
    return metadata[0] == static_cast<int32_t>(k_state_bundle_magic) &&
           metadata[1] == static_cast<int32_t>(k_state_bundle_schema_version);
}

bool Model::sleep_to_ram(std::size_t ram_floor_bytes) {
    return model::sleep_heap_to_ram(
        weights_->heap, ram_floor_bytes, stream_.get(),
        [this](Stream s) { flush_pending_gdp_if_needed(s); },
        [this] { invalidate_step_graphs(); });
}

std::size_t Model::vision_encode_scratch_bytes(std::span<const PromptImage> images) const {
    return measure_vision_request(images, vision_.get());
}

bool Model::wake_from_ram() {
    return model::wake_heap_from_ram(weights_->heap, stream_.get());
}

void Model::clear_caches() {
    model::clear_runtime_caches(
        [this] { invalidate_step_graphs(); },
        [this] {
            if (vision_) vision_->release_scratch();
        },
        drafter_,
        [this] {
            if (state_) {
                cuda::sync_setup(stream_.get());
                state_->prefill_scratch.resize(0, stream_.get());
                state_->prefill_scratch_hwm = 0;
                state_->wide_verify_buf.reset();
                state_->dev_wide_logits = nullptr;
                state_->wide_verify_rows = 0;
            }
        });
}

KvMemoryStats Model::kv_memory_stats() const noexcept { return kv_.kv_memory_stats(); }

}  // namespace seppia::models::nemochonk
