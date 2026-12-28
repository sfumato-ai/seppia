#include "models/inkling2/internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "mem/layout.h"
#include "kernels/dense/dense.h"
#include "nn/dispatch.h"
#include "spec/verify.h"
#include "weights/layout.h"
#include "seppia/vram.h"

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

bool is_valid_slot_ref(const models::KvSlots& slots, SlotRef ref) noexcept {
    if (ref.kind == SlotKind::active) return ref.id >= 0 && ref.id < slots.max_slots;
    if (ref.kind == SlotKind::checkpoint) return ref.id >= 0 && ref.id < slots.checkpoint_slots;
    return false;
}

std::size_t single_layer_page_bytes(kv::Format fmt, const ArchParams& arch) noexcept {
    const ModelConfig mc = arch.to_model_config();
    return kv::k_bytes(fmt, k_page_tokens, mc) + kv::v_bytes(fmt, k_page_tokens, mc) +
           kv::aux_bytes(fmt, k_page_tokens, mc);
}

void describe_inkling2_segments(const State& st, std::span<const int32_t> page_ids,
                                std::optional<SlotRef> state_slot, cuda::PackPlan& plan) {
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

BatchSpec Model::batch_spec() const noexcept {
    BatchSpec s{};
    s.branch_mode = BranchMode::checkpointed;
    s.page_tokens = k_page_tokens;
    s.min_prefix_align_tokens = k_page_tokens;
    s.max_slots = state_->batch_pool_initialized ? state_->slots.max_slots : k_max_active_slots;
    s.recommended_max_slots = 16;
    s.max_kv_pages = state_->kv.max_pages;
    s.mapped_kv_pages = state_->kv.mapped_pages;
    s.checkpoint_slots =
        state_->batch_pool_initialized ? state_->slots.checkpoint_slots : k_max_checkpoint_slots;
    s.kv_page_bytes = static_cast<std::size_t>(arch_.full_visits) *
                      single_layer_page_bytes(state_->kv.format, arch_);
    const std::size_t rec_b = state_->per_slot_recurrent_bytes();
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->slots.max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes = rec_b;
    s.slot_state_bytes =
        rec_b + bt_b + models::Sampler::per_slot_state_bytes(arch_.vocab_unpadded);
    s.max_neural_spec_slots =
        (drafter_ != nullptr) ? std::min(s.max_slots, drafter_->slot_caps().max_neural_slots) : 0;
    s.max_suffix_spec_slots = k_max_active_slots;
    s.max_spec_verify_rows =
        state_->batch_pool_initialized ? state_->fitted_spec_verify_rows : k_max_spec_verify_rows;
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
        models::Sampler::per_verify_row_bytes(arch_.vocab_unpadded);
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
        CUDA_CHECK(cudaMemsetAsync(dev_block_tables, 0,
                                   static_cast<std::size_t>(slots) *
                                       static_cast<std::size_t>(pages_per_slot) * sizeof(int32_t),
                                   stream_.get()));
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
    const int sampler_rows = models::resolve_sampler_max_rows(
        slots, state_->fitted_spec_verify_rows, k_inkling2_max_tree_nodes,
        drafter_ != nullptr || cfg_.enable_spec);
    sampler_.init(arch_.vocab_unpadded, slots, std::max(max_rows, sampler_rows), stream_.get(),
                  0.0f, std::min(std::max(max_rows, sampler_rows), 32),
                  seppia::kernels::head::pruned::k_max_top_k);
}

void Model::init_batch_pool(const PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= k_max_active_slots,
                 "inkling2::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.reserved_kv_pages >= 1, "inkling2::init_batch_pool: reserved_kv_pages < 1");

    const ElasticCtxBounds bounds =
        resolve_elastic_ctx_bounds(cfg, k_page_tokens, cfg_.cap_ctx_tokens);
    state_->slots.max_slots = cfg.max_slots;
    state_->slots.checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    state_->slots.max_pages_per_slot = bounds.reserved_kv_pages;
    state_->kv.max_ctx = bounds.reserved_ctx_tokens;
    state_->kv.max_pages = bounds.reserved_kv_pages;
    state_->kv.init_mapped_pages = bounds.initial_kv_pages;
    state_->kv.init_mapped_ctx = bounds.initial_mapped_ctx_tokens;
    state_->fitted_spec_verify_rows =
        std::clamp(cfg.max_spec_verify_rows, 0, k_max_spec_verify_rows);

    const int total_slots = state_->slots.max_slots + state_->slots.checkpoint_slots;
    if (total_slots > 1) {
        state_->reallocate_fixed(total_slots, stream_.get());
    }
    bind_single_stream(bounds.reserved_ctx_tokens, bounds.initial_mapped_ctx_tokens);
    allocate_batch_state();
    state_->batch_pool_initialized = true;
}

int Model::grow_kv_pages(int target_pages, int min_target_pages) {
    const models::ElasticVmmOutcome res =
        state_->kv.grow_pages(target_pages, min_target_pages, elastic_kv_args());
    return res.mapped_pages;
}

int Model::shrink_kv_pages(int target_pages, bool release_to_driver) {
    const models::ElasticVmmOutcome res =
        state_->kv.shrink_pages(target_pages, release_to_driver, elastic_kv_args());
    return res.mapped_pages;
}

void Model::reset_slot(int32_t slot_id) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->slots.max_slots,
                 "inkling2::reset_slot: invalid slot");
    const Stream s = stream_.get();
    state_->slots.clear_slot(slot_id);
    state_->kv.reset_seal_slot(slot_id, s);
    state_->reset_slot_recurrent_state(slot_id, s);
    if (sampler_.is_initialized()) sampler_.reset_slot(slot_id, s);
}

void Model::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    state_->slots.set_slot_pages(slot_id, page_ids, stream_.get());
}

void Model::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                               std::span<const int32_t> history_tokens) {
    models::set_slot_modifiers(sampler_, slot_id, sampling, history_tokens,
                              stream_.get());
}

void Model::copy_slot(SlotRef dst_ref, SlotRef src_ref) {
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
    if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::active &&
        sampler_.is_initialized()) {
        sampler_.copy_slot(dst_ref.id, src_ref.id, s);
    }
}

void Model::copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages) {
    state_->kv.copy_kv_pages(dst_pages, src_pages, stream_.get());
}

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host,
                                           int bitmask_stride_words) {
    return models::sample_slot_logits(sampler_, slot_id, state_->slots.max_slots,
                                     state_->dev_batch_logits, state_->batch_logits_rows,
                                     scratch_->last_logits_dev, arch_.logits_stride, sampling,
                                     bitmask_host, bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host, int bitmask_stride_words) {
    return models::sample_logits_row(sampler_, slot_id, state_->slots.max_slots,
                                    logits_dev, state_->dev_batch_logits, logits_stride_elems,
                                    arch_.logits_stride, row_idx, sampling, bitmask_host,
                                    bitmask_stride_words, stream_.get());
}

void Model::prepare_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    (void)stream;
    (void)state_slot;
}

bool Model::describe_state_bundle(std::span<const int32_t> page_ids,
                                  std::optional<SlotRef> state_slot,
                                  StateBundle& out_bundle) const {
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

void Model::finalize_unpack(Stream stream, std::optional<SlotRef> state_slot) {
    (void)stream;
    (void)state_slot;
}

bool Model::apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) {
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

std::size_t Model::measure_batch_scratch_bytes(int max_rows) {
    if (max_rows <= 0) return 4096;
    auto measure_one = [&](std::uint8_t step_kind, nn::HeadSamplePath head_path, int top_k, bool is_spec,
                           int rows) {
        nn::Ctx m = nn::Ctx::measure();
        BatchRequest dummy{};
        dummy.bucket_slots =
            (step_kind == k_step_batch_solo) ? 1 : std::min(rows, state_->slots.max_slots);
        dummy.verify_bucket_rows = is_spec ? rows : 0;
        dummy.active_slots = dummy.bucket_slots;
        dummy.total_rows = rows;
        const std::uint8_t flags = static_cast<std::uint8_t>(
            k_step_flag_record_taps | (is_spec ? k_step_flag_is_spec : 0u));
        const models::StepKey key =
            make_step_key(step_kind, head_path, dummy.bucket_slots, rows, flags, top_k,
                          (step_kind == k_step_batch_solo) ? 0 : -1);
        forward_step(m, key, &dummy);
        return m.total_bytes();
    };
    std::size_t peak = 4096;
    const int max_top_k = seppia::kernels::head::pruned::k_max_top_k;
    for (const auto& [hp, tk] : std::array<std::pair<nn::HeadSamplePath, int>, 4>{
             {{nn::HeadSamplePath::dense_logits, 0},
              {nn::HeadSamplePath::pruned_argmax, 1},
              {nn::HeadSamplePath::pruned_topk, max_top_k},
              {nn::HeadSamplePath::s8tc_q6k_topk, max_top_k}}}) {
        if (hp == nn::HeadSamplePath::s8tc_q6k_topk &&
            !dense::supports_s8tc_q6k_topk(weights_->unembed, max_rows, max_top_k)) {
            continue;
        }
        peak = std::max(peak, measure_one(k_step_batch_solo, hp, tk, false, 1));
        peak = std::max(peak, measure_one(k_step_batch_multi, hp, tk, false,
                                          std::min(max_rows, state_->slots.max_slots)));
        if (max_rows > state_->slots.max_slots) {
            peak = std::max(peak, measure_one(k_step_batch_multi, hp, tk, true, max_rows));
        }
    }
    return peak;
}

BatchResult Model::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "inkling2::step_batch: init_batch_pool not called");
    const int B = req.bucket_slots;
    const int R = req.verify_bucket_rows > 0 ? req.verify_bucket_rows : B;
    SEPPIA_CHECK(B >= 1 && B <= state_->slots.max_slots && R >= B && R <= state_->batch_logits_rows,
                 "inkling2::step_batch: bucket dimensions out of range");
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= B,
                 "inkling2::step_batch: active_slots out of range");

    const bool is_solo_c1 =
        (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
         !req.sampling.empty() && req.slots[0].slot_id >= 0 &&
         req.slots[0].slot_id < state_->slots.max_slots && req.slots[0].draft_tokens == 0 &&
         req.slots[0].offset_rows == 0);

    BatchRequest plan_in = req;
    if (is_solo_c1) {
        plan_in.bucket_slots = 1;
        plan_in.verify_bucket_rows = 0;
        plan_in.total_rows = 1;
    }
    const spec::BatchStepPlan plan = spec::plan_batch_step(
        plan_in, state_->slots.max_slots, state_->batch_logits_rows, false, false);
    const int exec_b = is_solo_c1 ? 1 : B;
    const int exec_r =
        is_solo_c1 ? 1 : (plan.effective_req.is_spec_verify() ? plan.exec_rows : exec_b);
    BatchRequest step_req = plan.effective_req;
    step_req.bucket_slots = exec_b;
    step_req.verify_bucket_rows = plan.effective_req.is_spec_verify() ? exec_r : 0;

    const Stream s = stream_.get();
    const bool supports_s8tc_q6k = dense::supports_s8tc_q6k_topk(weights_->unembed, exec_r, 1);
    const models::SamplerGraphKey sk = sampler_.select_graph_key(
        step_req, pruned_unembed_.ready, supports_s8tc_q6k);
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (step_req.record_taps ? k_step_flag_record_taps : 0u) |
        (step_req.is_spec_verify() ? k_step_flag_is_spec : 0u));
    const int graph_top_k = (sk.head_path == nn::HeadSamplePath::dense_logits)
                                ? 0
                                : ((sk.pruned_top_k <= 1) ? 1 : seppia::kernels::head::pruned::k_max_top_k);
    const models::StepKey key = make_step_key(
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
            const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            if (si.slot_id < 0) continue;
            in_h->tokens[si.offset_rows] = static_cast<int64_t>(si.token_id);
            const int draft_base = si.offset_rows - b;
            for (int j = 0; j < si.draft_tokens; ++j) {
                in_h->tokens[si.offset_rows + 1 + j] = static_cast<int64_t>(
                    req.draft_token_ids[static_cast<std::size_t>(draft_base + j)]);
            }
        }
    }

    const models::GraphCaptureResult replay =
        dispatch_step_graph(key, step_req.allow_graph, step_req.is_spec_verify(), &step_req);

    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        if (si.slot_id >= 0 && si.new_page_id >= 0 && si.new_logical_page >= 0 &&
            si.new_logical_page < state_->slots.max_pages_per_slot) {
            auto& pages = state_->slots.host_slot_pages[static_cast<std::size_t>(si.slot_id)];
            if (static_cast<int>(pages.size()) <= si.new_logical_page) {
                pages.resize(static_cast<std::size_t>(si.new_logical_page + 1), -1);
            }
            pages[static_cast<std::size_t>(si.new_logical_page)] = si.new_page_id;
        }
    }

    const float* const logits_for_logprobs =
        (sk.head_path == nn::HeadSamplePath::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult res = sampler_.download_and_commit(
        step_req, s, logits_for_logprobs, arch_.logits_stride);
    res.was_graph_capture = (replay.status == models::GraphReplay::captured);
    if (step_req.record_taps && state_->dev_batch_taps != nullptr) {
        res.verified_taps_bf16_dev = state_->dev_batch_taps;
        res.tap_row_stride_elems = k_num_taps * arch_.hidden;
    }
    return res;
}

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                              std::span<const int> verify_row_buckets,
                              std::size_t vram_floor_bytes) {
    const bool taps = drafter_ && drafter_->has_taps();
    const bool fast_head =
        pruned_unembed_.ready || dense::supports_s8tc_q6k_topk(weights_->unembed, 1, 1);
    const models::WarmGraphPlan plan{
        .graphs_enabled = cfg_.use_cuda_graphs,
        .pool_initialized = state_->batch_pool_initialized,
        .fast_head = fast_head,
        .record_taps = taps,
        .supports_batch_trees = false,
        .warm_second_slot_decode = (state_->slots.max_slots > 1),
        .warm_topk_verify = true,
        .warm_dense_verify_when_slow = true,
        .use_extended_decode_flags = true,
        .max_slots = state_->slots.max_slots,
        .max_verify_rows = std::min(state_->batch_logits_rows, state_->batch_stash_max_rows),
        .max_decode_m = seppia::kernels::control::k_max_decode_rows,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };
    models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
        prepare_single_stream_graphs();
        state_->reset(stream_.get());
        scratch_->reset_counters(stream_.get());
        if (drafter_) drafter_->reset(stream_.get());
        cuda::sync_setup(stream_.get());
    });
}

}  // namespace seppia::models::inkling2
