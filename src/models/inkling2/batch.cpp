#include "models/inkling2/internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "mem/plan.h"
#include "kernels/dense/dense.h"
#include "nn/dispatch.h"
#include "spec/verify.h"
#include "weights/layout.h"
#include "seppia/mem.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace dense = seppia::kernels::dense;

constexpr std::size_t k_align = 256;
constexpr uint32_t k_state_bundle_magic = 0x494E4B32u;
constexpr uint32_t k_state_bundle_schema_version = 1u;
constexpr std::size_t k_slot_metadata_words = 6u;

bool is_valid_slot_ref(const models::KvSlots& slots, nn::SlotRef ref) noexcept {
    if (ref.kind == nn::SlotKind::active) return ref.id >= 0 && ref.id < slots.max_slots;
    if (ref.kind == nn::SlotKind::checkpoint) return ref.id >= 0 && ref.id < slots.checkpoint_slots;
    return false;
}

std::size_t single_layer_page_bytes(kv::Format fmt, const ArchParams& arch) noexcept {
    const ModelConfig mc = arch.to_model_config();
    return kv::k_bytes(fmt, k_page_tokens, mc) + kv::v_bytes(fmt, k_page_tokens, mc) +
           kv::aux_bytes(fmt, k_page_tokens, mc);
}

void describe_inkling2_segments(const State& st, std::span<const int32_t> page_ids,
                                std::optional<nn::SlotRef> state_slot, core::PackPlan& plan) {
    plan.clear();
    plan.segments.reserve(static_cast<std::size_t>(st.arch.full_visits) * 7u + 8u);
    std::optional<int> phys_slot;
    if (state_slot.has_value()) phys_slot = st.slots.resolve_phys_slot(*state_slot);
    st.kv.describe_kv_segments(page_ids, phys_slot, plan);
    if (phys_slot.has_value()) {
        const int slot = *phys_slot;
        auto push_part = [&](void* ptr, std::size_t bytes) {
            if (bytes > 0 && ptr != nullptr) plan.push(ptr, bytes);
        };
        push_part(st.k_ring_at(0, slot), st.ring_bytes());
        push_part(st.v_ring_at(0, slot), st.ring_bytes());
        push_part(st.ring_pos_at(0, slot), st.pos_bytes());
        push_part(st.conv_k_at(0, slot), st.conv_kv_bytes());
        push_part(st.conv_v_at(0, slot), st.conv_kv_bytes());
        push_part(st.conv_attn_at(0, slot), st.conv_h_bytes());
        push_part(st.conv_mlp_at(0, slot), st.conv_h_bytes());
    }
}

}  // namespace

nn::BatchSpec Model::build_batch_spec() const noexcept {
    nn::BatchSpec s{};
    s.branch_mode = nn::BranchMode::checkpointed;
    s.page_tokens = k_page_tokens;
    s.min_prefix_align_tokens = k_page_tokens;
    s.max_slots = state_->batch_pool_initialized ? state_->slots.max_slots : nn::k_max_active_slots;
    s.recommended_max_slots = 16;
    s.max_kv_pages = state_->kv.max_pages;
    s.mapped_kv_pages = state_->kv.mapped_pages;
    s.checkpoint_slots =
        state_->batch_pool_initialized ? state_->slots.checkpoint_slots : nn::k_max_checkpoint_slots;
    s.kv_page_bytes = static_cast<std::size_t>(arch_.full_visits) *
                      single_layer_page_bytes(state_->kv.format, arch_);
    const std::size_t rec_b = state_->per_slot_recurrent_bytes();
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->slots.max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes = rec_b;
    s.slot_state_bytes =
        rec_b + bt_b + nn::SlotSampler::per_slot_state_bytes(arch_.vocab_unpadded);
    s.max_neural_spec_slots =
        (drafter_ != nullptr && drafter_->batch() != nullptr)
            ? std::min(s.max_slots, drafter_->batch()->slot_caps().max_neural_slots)
            : 0;
    s.max_suffix_spec_slots = nn::k_max_active_slots;
    s.max_spec_verify_rows =
        state_->batch_pool_initialized ? state_->fitted_spec_verify_rows : nn::k_max_spec_verify_rows;
    const std::size_t kv_stash_row =
        static_cast<std::size_t>(arch_.visits) * 2u * static_cast<std::size_t>(arch_.kv_dim()) *
        sizeof(uint16_t);
    const std::size_t conv_kv_row =
        static_cast<std::size_t>(arch_.visits) * 2u * static_cast<std::size_t>(arch_.kv_dim()) *
        sizeof(float);
    const std::size_t conv_h_row =
        static_cast<std::size_t>(arch_.visits) * 2u * static_cast<std::size_t>(arch_.hidden) *
        sizeof(uint16_t);
    s.spec_verify_row_bytes =
        static_cast<std::size_t>(arch_.logits_stride) * sizeof(float) +
        static_cast<std::size_t>(k_num_taps) * static_cast<std::size_t>(arch_.hidden) *
            sizeof(uint16_t) +
        kv_stash_row + conv_kv_row + conv_h_row +
        nn::SlotSampler::per_verify_row_bytes(arch_.vocab_unpadded);
    return s;
}

void Model::allocate_batch_state() {
    const int slots = std::max(1, state_->slots.max_slots);
    const int max_rows = std::max(slots, state_->fitted_spec_verify_rows);
    const int pages_per_slot = std::max(1, state_->slots.max_pages_per_slot);
    state_->batch_logits_rows = max_rows;

    const std::size_t batch_scratch_b =
        std::max(measure_batch_scratch_bytes(max_rows), std::size_t{4096});
    state_->batch_scratch_arena.resize(batch_scratch_b, stream_.get());

    int32_t* dev_block_tables = nullptr;
    {
        Bump b = Bump::measure();
        const std::size_t o_bt = weights::bump_offset(
            b, static_cast<std::size_t>(slots) * static_cast<std::size_t>(pages_per_slot) *
                   sizeof(int32_t),
            k_align);
        const std::size_t o_in = weights::bump_offset(b, sizeof(BatchStepIn), k_align);
        const std::size_t o_out = weights::bump_offset(b, sizeof(BatchStepOut), k_align);
        const std::size_t o_solo_xf = weights::bump_offset(
            b, static_cast<std::size_t>(arch_.hidden) * sizeof(uint16_t), k_align);
        const std::size_t o_logits = weights::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(arch_.logits_stride) *
                   sizeof(float),
            k_align);
        const std::size_t o_taps = weights::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_num_taps) *
                   static_cast<std::size_t>(arch_.hidden) * sizeof(uint16_t),
            k_align);
        const std::size_t ptr_set_bytes = count_block_ptrs_per_set(arch_) * sizeof(const float*);
        const std::size_t o_ptrs = weights::bump_offset(b, ptr_set_bytes, k_align);
        const std::size_t o_solo_ptrs = weights::bump_offset(b, ptr_set_bytes, k_align);

        state_->slot_meta_arena.resize(b.used_bytes(k_align), stream_.get());
        if (state_->slot_meta_arena.capacity_bytes() > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->slot_meta_arena.data(), 0,
                                       state_->slot_meta_arena.capacity_bytes(), stream_.get()));
        }
        dev_block_tables = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_bt));
        state_->dev_batch_in = reinterpret_cast<BatchStepIn*>(state_->slot_meta_arena.at(o_in));
        state_->dev_batch_out = reinterpret_cast<BatchStepOut*>(state_->slot_meta_arena.at(o_out));
        state_->dev_batch_tokens = state_->dev_batch_in->tokens;
        state_->dev_batch_pos = &state_->dev_batch_in->pos;
        state_->dev_batch_solo_xf =
            reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_solo_xf));
        state_->dev_batch_logits = reinterpret_cast<float*>(state_->slot_meta_arena.at(o_logits));
        state_->dev_batch_taps = reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_taps));
        state_->batch_block_ptr_pool_dev =
            reinterpret_cast<const float**>(state_->slot_meta_arena.at(o_ptrs));
        state_->batch_solo_block_ptr_pool_dev =
            reinterpret_cast<const float**>(state_->slot_meta_arena.at(o_solo_ptrs));
    }

    {
        std::vector<const float*> host_ptrs;
        host_ptrs.reserve(count_block_ptrs_per_set(arch_));
        nn::Ctx c = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                  state_->batch_scratch_arena.capacity_bytes(), nullptr);
        const ResidualBlocks rb = alloc_residual_blocks(c, max_rows, arch_);
        fill_block_tables(host_ptrs, state_->batch_block_ptr_pool_dev, rb, state_->batch_tables,
                          arch_);
        CUDA_CHECK(cudaMemcpyAsync(state_->batch_block_ptr_pool_dev, host_ptrs.data(),
                                   host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice,
                                   stream_.get()));

        host_ptrs.clear();
        nn::Ctx cs = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                   state_->batch_scratch_arena.capacity_bytes(), nullptr);
        const ResidualBlocks rb_solo = alloc_residual_blocks(cs, 1, arch_);
        fill_block_tables(host_ptrs, state_->batch_solo_block_ptr_pool_dev, rb_solo,
                          state_->batch_solo_tables, arch_);
        CUDA_CHECK(cudaMemcpyAsync(state_->batch_solo_block_ptr_pool_dev, host_ptrs.data(),
                                   host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice,
                                   stream_.get()));
        cuda::sync_setup(stream_.get());
    }

    if (state_->fitted_spec_verify_rows > 0) {
        Bump sb = Bump::measure();
        const std::size_t full_kv_b =
            static_cast<std::size_t>(arch_.full_visits) * static_cast<std::size_t>(max_rows) * 2u *
            static_cast<std::size_t>(arch_.kv_dim()) * sizeof(uint16_t);
        const std::size_t sliding_kv_b =
            static_cast<std::size_t>(arch_.sliding_visits) * static_cast<std::size_t>(max_rows) *
            2u * static_cast<std::size_t>(arch_.kv_dim()) * sizeof(uint16_t);
        const std::size_t conv_kv_b =
            static_cast<std::size_t>(arch_.visits) * static_cast<std::size_t>(max_rows) *
            static_cast<std::size_t>(arch_.kv_dim()) * sizeof(float);
        const std::size_t o_full_kv = weights::bump_offset(sb, full_kv_b, k_align);
        const std::size_t o_sliding_kv = weights::bump_offset(sb, sliding_kv_b, k_align);
        const std::size_t o_conv_k = weights::bump_offset(sb, conv_kv_b, k_align);
        const std::size_t o_conv_v = weights::bump_offset(sb, conv_kv_b, k_align);
        std::vector<std::size_t> ca_off(static_cast<std::size_t>(arch_.visits));
        std::vector<std::size_t> cm_off(static_cast<std::size_t>(arch_.visits));
        const std::size_t conv_b = static_cast<std::size_t>(max_rows) *
                                   static_cast<std::size_t>(arch_.hidden) * sizeof(uint16_t);
        for (int v = 0; v < arch_.visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            ca_off[vu] = weights::bump_offset(sb, conv_b, k_align);
            cm_off[vu] = weights::bump_offset(sb, conv_b, k_align);
        }
        state_->batch_spec_arena.resize(sb.used_bytes(k_align), stream_.get());
        state_->batch_stash_max_rows = max_rows;
        state_->batch_full_kv_stash = state_->batch_spec_arena.at(o_full_kv);
        state_->batch_sliding_kv_stash = state_->batch_spec_arena.at(o_sliding_kv);
        state_->batch_conv_k_stash =
            reinterpret_cast<float*>(state_->batch_spec_arena.at(o_conv_k));
        state_->batch_conv_v_stash =
            reinterpret_cast<float*>(state_->batch_spec_arena.at(o_conv_v));
        state_->batch_conv_attn_stash.resize(static_cast<std::size_t>(arch_.visits));
        state_->batch_conv_mlp_stash.resize(static_cast<std::size_t>(arch_.visits));
        for (int v = 0; v < arch_.visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            state_->batch_conv_attn_stash[vu] =
                reinterpret_cast<uint16_t*>(state_->batch_spec_arena.at(ca_off[vu]));
            state_->batch_conv_mlp_stash[vu] =
                reinterpret_cast<uint16_t*>(state_->batch_spec_arena.at(cm_off[vu]));
        }
    } else {
        state_->batch_stash_max_rows = 0;
        state_->batch_full_kv_stash = nullptr;
        state_->batch_sliding_kv_stash = nullptr;
        state_->batch_conv_k_stash = nullptr;
        state_->batch_conv_v_stash = nullptr;
        state_->batch_conv_attn_stash.clear();
        state_->batch_conv_mlp_stash.clear();
    }

    state_->slots.init(slots, state_->slots.checkpoint_slots, pages_per_slot, dev_block_tables);
    state_->slots.set_identity_pages(0, stream_.get());
    const int sampler_rows = nn::resolve_sampler_max_rows(
        slots, state_->fitted_spec_verify_rows, k_inkling2_max_tree_nodes,
        drafter_ != nullptr || cfg_.enable_spec);
    sampler_.init(arch_.vocab_unpadded, slots, std::max(max_rows, sampler_rows), stream_.get(),
                  0.0f, std::min(std::max(max_rows, sampler_rows), 32),
                  seppia::kernels::head::pruned::k_max_top_k);
}

void Model::init_batch_pool(const mem::PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= nn::k_max_active_slots,
                 "inkling2::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.kv.reserved_pages >= 1, "inkling2::init_batch_pool: reserved_pages < 1");

    const nn::ElasticCtxBounds bounds =
        nn::resolve_elastic_ctx_bounds(cfg, k_page_tokens, cfg_.cap_ctx_tokens);
    state_->slots.max_slots = cfg.max_slots;
    state_->slots.checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, nn::k_max_checkpoint_slots);
    state_->slots.max_pages_per_slot = bounds.reserved_kv_pages;
    state_->kv.max_ctx = bounds.reserved_ctx_tokens;
    state_->kv.max_pages = bounds.reserved_kv_pages;
    state_->kv.init_mapped_pages = bounds.initial_kv_pages;
    state_->kv.init_mapped_ctx = bounds.initial_mapped_ctx_tokens;
    state_->fitted_spec_verify_rows =
        std::clamp(cfg.max_spec_verify_rows, 0, nn::k_max_spec_verify_rows);

    const int total_slots = state_->slots.max_slots + state_->slots.checkpoint_slots;
    if (total_slots > 1) {
        state_->reallocate_fixed(total_slots, stream_.get());
    }
    bind_single_stream(bounds.reserved_ctx_tokens, bounds.initial_kv_pages * k_page_tokens);
    allocate_batch_state();
    state_->batch_pool_initialized = true;
    invalidate_kv_graphs();
    sync_model_info();
}

int Model::resize_kv(const KvResizeRequest& req) {
    if (!state_) return 0;
    switch (req.mode) {
        case KvResizeMode::grow: {
            const models::ElasticVmmOutcome res =
                state_->kv.grow_pages(req.target_pages, req.min_pages, elastic_kv_args());
            sync_model_info();
            return res.mapped_pages;
        }
        case KvResizeMode::shrink: {
            const models::ElasticVmmOutcome res =
                state_->kv.shrink_pages(req.target_pages, req.release_to_driver, elastic_kv_args());
            sync_model_info();
            return res.mapped_pages;
        }
        case KvResizeMode::clamp_ctx:
            if (req.max_ctx_tokens > 0) {
                state_->kv.clamp_max_ctx(req.max_ctx_tokens, req.tail_pages);
                cfg_.max_ctx_tokens = std::min(cfg_.max_ctx_tokens, state_->kv.max_ctx);
                sync_model_info();
            }
            return state_->kv.mapped_pages;
    }
    return state_->kv.mapped_pages;
}

void Model::reset_slot(int32_t slot_id) {
    if (slot_id == k_all_slots) {
        reset_all_state();
        return;
    }
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->slots.max_slots,
                 "inkling2::reset_slot: invalid slot");
    const Stream s = stream_.get();
    if (dflash_tree_.ready) dflash_tree_.join_event.wait(s);
    state_->slots.clear_slot(slot_id);
    if (slot_id == 0 && state_->batch_pool_initialized) state_->slots.set_identity_pages(0, s);
    state_->kv.reset_seal_slot(slot_id, s);
    state_->reset_slot_recurrent_state(slot_id, s);
    if (sampler_.is_initialized()) sampler_.reset_slot(slot_id, s);
}

void Model::update_kv_pages(const KvPageOp& op) {
    if (!state_) return;
    if (dflash_tree_.ready) dflash_tree_.join_event.wait(stream_.get());
    models::apply_paged_kv_op(state_->kv, state_->slots, stream_.get(), op);
}

void Model::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                               std::span<const int32_t> history_tokens) {
    sampler_.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Model::copy_slot(nn::SlotRef dst_ref, nn::SlotRef src_ref) {
    const int dst = state_->slots.resolve_phys_slot(dst_ref);
    const int src = state_->slots.resolve_phys_slot(src_ref);
    if (dst == src) return;
    Stream s = stream_.get();
    CUDA_CHECK(cudaMemcpyAsync(state_->k_ring_at(0, dst), state_->k_ring_at(0, src),
                               state_->ring_bytes(), cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->v_ring_at(0, dst), state_->v_ring_at(0, src),
                               state_->ring_bytes(), cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->ring_pos_at(0, dst), state_->ring_pos_at(0, src),
                               state_->pos_bytes(), cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_k_at(0, dst), state_->conv_k_at(0, src),
                               state_->conv_kv_bytes(), cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_v_at(0, dst), state_->conv_v_at(0, src),
                               state_->conv_kv_bytes(), cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_attn_at(0, dst), state_->conv_attn_at(0, src),
                               state_->conv_h_bytes(), cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_mlp_at(0, dst), state_->conv_mlp_at(0, src),
                               state_->conv_h_bytes(), cudaMemcpyDeviceToDevice, s));
    state_->kv.copy_seal_slot(dst, src, s);
    state_->slots.copy_slot_meta(dst, src);
    if (dst_ref.kind == nn::SlotKind::active && src_ref.kind == nn::SlotKind::active &&
        sampler_.is_initialized()) {
        sampler_.copy_slot(dst_ref.id, src_ref.id, s);
    }
}

nn::SlotSample Model::sample_logits(const SampleRequest& req) {
    return sampler_.sample_row({
        .slot_id = req.slot_id,
        .max_slots = state_->slots.max_slots,
        .logits_dev = req.row_idx >= 0 ? req.logits_dev : state_->dev_batch_logits,
        .fallback_logits_dev =
            req.row_idx >= 0 ? state_->dev_batch_logits : scratch_->last_logits_dev,
        .logits_stride_elems =
            req.logits_stride_elems > 0 ? req.logits_stride_elems : arch_.logits_stride,
        .row_idx = req.row_idx,
        .batch_rows = state_->batch_logits_rows,
        .sampling = req.sampling,
        .bitmask_host = req.bitmask_host,
        .bitmask_stride_words = req.bitmask_stride_words,
        .stream = stream_.get(),
    });
}

bool Model::describe_state_bundle(std::span<const int32_t> page_ids,
                                  std::optional<nn::SlotRef> state_slot, StateBundle& out_bundle,
                                  Stream) {
    out_bundle = StateBundle{};
    if (!state_) return false;
    if (state_slot.has_value() && !is_valid_slot_ref(state_->slots, *state_slot)) return false;
    describe_inkling2_segments(*state_, page_ids, state_slot, out_bundle.vram_segments);
    out_bundle.host_mirror_bytes = host_kv_pages_bytes(page_ids);
    out_bundle.requires_host_visible_sync = (out_bundle.host_mirror_bytes > 0);
    out_bundle.family_magic = k_state_bundle_magic;
    out_bundle.schema_version = k_state_bundle_schema_version;
    if (state_slot.has_value()) {
        out_bundle.slot_metadata = {
            static_cast<int32_t>(k_state_bundle_magic),
            static_cast<int32_t>(k_state_bundle_schema_version),
            static_cast<int32_t>(state_->kv.format),
            static_cast<int32_t>(arch_.full_visits),
            static_cast<int32_t>(arch_.sliding_visits),
            static_cast<int32_t>(arch_.window),
        };
    }
    return !out_bundle.empty();
}

bool Model::restore_slot_state(nn::SlotRef state_slot, std::span<const int32_t> metadata,
                               Stream unpack_stream) {
    if (unpack_stream != nullptr) return true;
    if (!state_ || !is_valid_slot_ref(state_->slots, state_slot)) return false;
    if (metadata.size() != k_slot_metadata_words) return false;
    if (static_cast<uint32_t>(metadata[0]) != k_state_bundle_magic) return false;
    if (static_cast<uint32_t>(metadata[1]) != k_state_bundle_schema_version) return false;
    if (metadata[2] != static_cast<int32_t>(state_->kv.format)) return false;
    if (metadata[3] != static_cast<int32_t>(arch_.full_visits)) return false;
    if (metadata[4] != static_cast<int32_t>(arch_.sliding_visits)) return false;
    if (metadata[5] != static_cast<int32_t>(arch_.window)) return false;
    return true;
}

Model::Model(MeasureOnlyTag, const gpu::Facts& facts, const gpu::Paths& paths, int max_slots,
             int max_rows) {
    cfg_.facts = facts;
    cfg_.profile.precision.paths = paths;
    cfg_.model = ModelConfig::inkling2_mini();
    cfg_.max_ctx_tokens = 4096;
    cfg_.cap_ctx_tokens = 4096;
    arch_ = ArchParams::production();

    weights_ = std::make_unique<Weights>();
    weights_->arch = arch_;
    weights_->layers.resize(static_cast<std::size_t>(arch_.layers));
    auto make_dense_meta = [](int rows, int cols) noexcept {
        weights::Dense w{};
        w.rows = rows;
        w.cols = cols;
        w.format = weights::QuantFormat::bf16;
        w.layout = weights::DenseLayout::row_major;
        return w;
    };
    for (int l = 0; l < arch_.layers; ++l) {
        Layer& lw = weights_->layers[static_cast<std::size_t>(l)];
        lw.idx = l;
        lw.full = arch_.is_full_layer(l);
        lw.loop = is_loop_layer(l);
        lw.wproj = make_dense_meta(arch_.proj_rows(lw.full), arch_.hidden);
        lw.wo = make_dense_meta(arch_.hidden, arch_.q_dim());
        lw.qkv_gate_down = make_dense_meta(arch_.gate_rank, arch_.hidden);
        lw.qkv_gate_forget = make_dense_meta(arch_.hidden, arch_.gate_rank);
        lw.qkv_gate_gain = make_dense_meta(arch_.hidden, arch_.gate_rank);
        lw.mlp1_gate_down = make_dense_meta(arch_.gate_rank, arch_.hidden);
        lw.mlp1_gate_forget = make_dense_meta(arch_.hidden, arch_.gate_rank);
        lw.mlp1_gate_gain = make_dense_meta(arch_.hidden, arch_.gate_rank);
        lw.experts.w13_format = weights::QuantFormat::bf16;
        lw.experts.w2_format = weights::QuantFormat::bf16;
        lw.experts.gate_up = weights::GateUpLayout::interleaved;
        lw.experts.w13_layout = weights::ExpertLayout::row_major;
        lw.experts.w2_layout = weights::ExpertLayout::row_major;
    }
    weights_->unembed = make_dense_meta(arch_.vocab_padded, arch_.hidden);

    state_ = std::make_unique<State>();
    state_->arch = arch_;
    state_->init_layout();
    state_->kv.format = kv::Format::bf16;
    state_->slots.max_slots = max_slots;
    state_->fitted_spec_verify_rows = max_rows;
}

std::size_t Model::measure_batch_step_bytes(std::uint8_t step_kind, nn::HeadSamplePath head_path,
                                            int top_k, bool is_spec, int bucket_slots, int rows) {
    nn::Ctx m = nn::Ctx::measure();
    nn::BatchRequest dummy{};
    dummy.bucket_slots = bucket_slots;
    dummy.verify_bucket_rows = is_spec ? rows : 0;
    dummy.active_slots = bucket_slots;
    dummy.total_rows = rows;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        k_step_flag_record_taps | (is_spec ? k_step_flag_is_spec : 0u));
    const nn::StepKey key =
        make_step_key(step_kind, head_path, bucket_slots, rows, flags, top_k,
                      (step_kind == k_step_batch_solo) ? 0 : -1);
    forward_step(m, key, &dummy);
    return m.total_bytes();
}

std::size_t Model::measure_batch_scratch_bytes(int max_rows) {
    if (max_rows <= 0) return 4096;
    std::size_t peak = 4096;
    const int max_top_k = seppia::kernels::head::pruned::k_max_top_k;
    const int max_slots = state_->slots.max_slots;
    const int max_nonspec = std::min(max_rows, max_slots);
    const auto pairs = seppia::kernels::attn::plan_decode_paged_measure_pairs(
        max_slots, max_rows, cfg_.facts.sms, dense::k_max_decode_m);
    const std::array<std::pair<nn::HeadSamplePath, int>, 4> head_paths = {{
        {nn::HeadSamplePath::dense_logits, 0},
        {nn::HeadSamplePath::pruned_argmax, 1},
        {nn::HeadSamplePath::pruned_topk, max_top_k},
        {nn::HeadSamplePath::s8tc_q6k_topk, max_top_k},
    }};
    for (const auto& [hp, tk] : head_paths) {
        if (hp == nn::HeadSamplePath::s8tc_q6k_topk &&
            !dense::supports_s8tc_q6k_topk(weights_->unembed, 1, max_top_k)) {
            continue;
        }
        peak = std::max(peak, measure_batch_step_bytes(k_step_batch_solo, hp, tk, false, 1, 1));
    }
    for (const auto& pair : pairs) {
        const bool is_full_head_probe =
            (!pair.is_spec && pair.rows == max_nonspec) || (pair.is_spec && pair.rows == max_rows);
        if (is_full_head_probe) {
            for (const auto& [hp, tk] : head_paths) {
                if (hp == nn::HeadSamplePath::s8tc_q6k_topk &&
                    !dense::supports_s8tc_q6k_topk(weights_->unembed, pair.rows, max_top_k)) {
                    continue;
                }
                peak = std::max(
                    peak, measure_batch_step_bytes(k_step_batch_multi, hp, tk, pair.is_spec,
                                                   pair.bucket_slots, pair.rows));
            }
        } else {
            peak = std::max(peak,
                            measure_batch_step_bytes(k_step_batch_multi,
                                                     nn::HeadSamplePath::dense_logits, 0,
                                                     pair.is_spec, pair.bucket_slots, pair.rows));
        }
    }
    return peak;
}

nn::BatchOut Model::step_batch(const nn::BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "inkling2::step_batch: init_batch_pool not called");
    const int B = req.bucket_slots;
    const int R = req.verify_bucket_rows > 0 ? req.verify_bucket_rows : B;
    SEPPIA_CHECK(B >= 1 && B <= state_->slots.max_slots && R >= B && R <= state_->batch_logits_rows,
                 "inkling2::step_batch: bucket dimensions out of range");
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= B,
                 "inkling2::step_batch: active_slots out of range");

    const bool is_solo_c1 =
        (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
         !req.sampling.empty() && req.slots[0].slot_id == 0 && req.slots[0].draft_tokens == 0 &&
         req.slots[0].offset_rows == 0);

    nn::BatchRequest plan_in = req;
    if (is_solo_c1) {
        plan_in.bucket_slots = 1;
        plan_in.verify_bucket_rows = 0;
        plan_in.total_rows = 1;
    }
    const models::BatchStepPlan plan = models::plan_batch_step(
        plan_in, state_->slots.max_slots, state_->batch_logits_rows, false, false);
    const int exec_b = is_solo_c1 ? 1 : B;
    const int exec_r =
        is_solo_c1 ? 1 : (plan.effective_req.is_spec_verify() ? plan.exec_rows : exec_b);
    nn::BatchRequest step_req = plan.effective_req;
    step_req.bucket_slots = exec_b;
    step_req.verify_bucket_rows = plan.effective_req.is_spec_verify() ? exec_r : 0;

    const Stream s = stream_.get();
    const bool supports_s8tc_q6k = dense::supports_s8tc_q6k_topk(weights_->unembed, exec_r, 1);
    const nn::SamplerGraphKey sk = sampler_.pick_graph_key(
        step_req, pruned_head_.ready, supports_s8tc_q6k);
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (step_req.record_taps ? k_step_flag_record_taps : 0u) |
        (step_req.is_spec_verify() ? k_step_flag_is_spec : 0u));
    const int graph_top_k = (sk.head_path == nn::HeadSamplePath::dense_logits)
                                ? 0
                                : ((sk.pruned_top_k <= 1) ? 1 : seppia::kernels::head::pruned::k_max_top_k);
    const nn::StepKey key = make_step_key(
        is_solo_c1 ? k_step_batch_solo : k_step_batch_multi, sk.head_path, exec_b, exec_r, flags,
        graph_top_k, is_solo_c1 ? req.slots[0].slot_id : -1);

    sampler_.stage_request(step_req, s);
    step_io_.wait_in_consumed();
    BatchStepIn* const in_h = step_io_.in_host();
    if (is_solo_c1) {
        in_h->tokens[0] = static_cast<int64_t>(req.slots[0].token_id);
        in_h->pos = static_cast<int64_t>(req.slots[0].seq_tokens);
    } else {
        std::memset(in_h->tokens, 0, static_cast<std::size_t>(exec_r) * sizeof(int64_t));
        for (int b = 0; b < req.active_slots; ++b) {
            const nn::SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            if (si.slot_id < 0) continue;
            in_h->tokens[si.offset_rows] = static_cast<int64_t>(si.token_id);
            const int draft_base = si.offset_rows - b;
            for (int j = 0; j < si.draft_tokens; ++j) {
                in_h->tokens[si.offset_rows + 1 + j] = static_cast<int64_t>(
                    req.draft_token_ids[static_cast<std::size_t>(draft_base + j)]);
            }
        }
    }

    const cuda::GraphOutcome replay =
        dispatch_step_graph(key, step_req.allow_graph, step_req.is_spec_verify(), &step_req);

    for (int b = 0; b < req.active_slots; ++b) {
        const nn::SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        state_->slots.record_page(si.slot_id, si.new_logical_page, si.new_page_id);
    }

    const float* const logits_for_logprobs =
        (sk.head_path == nn::HeadSamplePath::dense_logits) ? state_->dev_batch_logits : nullptr;
    nn::BatchOut res = sampler_.download_and_commit(
        step_req, s, logits_for_logprobs, arch_.logits_stride);
    res.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
    models::attach_batch_taps(res, step_req.record_taps, state_->dev_batch_taps, k_num_taps,
                              nullptr, arch_.hidden);
    return res;
}

void Model::warm_graphs(std::span<const int> slot_buckets, std::span<const int> verify_row_buckets,
                        std::size_t vram_floor_bytes) {
    const bool taps = drafter_ && drafter_->caps().has_taps;
    const bool fast_head =
        pruned_head_.ready || dense::supports_s8tc_q6k_topk(weights_->unembed, 1, 1);
    static_assert(k_decode_widths.back() == seppia::kernels::control::k_max_decode_rows);
    models::WarmFlags warm_flags = k_base_warm_flags;
    if (cfg_.use_cuda_graphs) warm_flags |= models::k_warm_graphs_enabled;
    if (state_->batch_pool_initialized) warm_flags |= models::k_warm_pool_ready;
    if (fast_head) warm_flags |= models::k_warm_fast_head;
    if (taps) warm_flags |= models::k_warm_record_taps;
    if (state_->slots.max_slots > 1) warm_flags |= models::k_warm_second_slot;
    const bool has_suffix = models::has_suffix_drafter(cfg_.profile.drafter, drafter_);
    if (has_suffix) warm_flags |= models::k_warm_suffix_burst;
    const int max_verify_rows = std::min(state_->batch_logits_rows, state_->batch_stash_max_rows);
    const models::WarmGraphPlan plan{
        .flags = warm_flags,
        .max_slots = state_->slots.max_slots,
        .max_verify_rows = max_verify_rows,
        .max_decode_m = seppia::kernels::control::k_max_decode_rows,
        .vram_floor_bytes = vram_floor_bytes,
    };
    const mem::WarmGraphProfile profile = warm_graph_profile({
        .fast_head = fast_head,
        .has_drafter = cfg_.enable_spec,
        .record_taps = taps,
        .use_trees = cfg_.enable_spec && drafter_ != nullptr && drafter_->caps().supports_tree,
        .graph_layers = arch_.visits,
    });
    const mem::PoolConfig warm_pool{
        .max_slots = std::max(1, state_->slots.max_slots),
        .max_spec_verify_rows = std::max(0, max_verify_rows),
        .suffix_slots = has_suffix ? 1 : 0,
    };
    const std::size_t warm_cap = mem::step_graph_cache_capacity(
        mem::count_warm_graphs(profile, warm_pool, cfg_.enable_spec, mem::GraphCostFlags{}),
        false);
    step_graphs_.set_max_entries(std::max(step_graphs_.size(), warm_cap));
    const auto extra_warm = [&] {
        prepare_single_stream_graphs();
        state_->reset(stream_.get());
        scratch_->reset_counters(stream_.get());
        if (drafter_) drafter_->reset(stream_.get());
        cuda::sync_setup(stream_.get());
    };
    models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets,
                                extra_warm);
}

}  // namespace seppia::models::inkling2
