#include "models/inkling2/internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "seppia/memory_plan.h"
#include "seppia/vram.h"
#include "kernels/dense/dense.h"
#include "models/common/head_policy.h"
#include "models/common/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace dense = kernels::dense;

constexpr std::size_t k_align = 256;

int resolve_phys_slot(const State& st, SlotRef ref) {
    if (ref.kind == SlotKind::active) {
        SEPPIA_CHECK(ref.id >= 0 && ref.id < st.max_slots, "inkling2: active slot out of range");
        return ref.id;
    }
    SEPPIA_CHECK(ref.id >= 0 && ref.id < st.checkpoint_slots,
                 "inkling2: checkpoint slot out of range");
    return st.max_slots + ref.id;
}

std::size_t single_layer_page_bytes(kv::Format fmt) noexcept {
    return kv::k_bytes(fmt, k_page_tokens) + kv::v_bytes(fmt, k_page_tokens) +
           kv::aux_bytes(fmt, k_page_tokens);
}

StepHeadKind head_kind_from_sampler(const models::SamplerGraphKey& sk) noexcept {
    switch (sk.head_path) {
        case models::HeadPath::pruned_argmax: return StepHeadKind::pruned_argmax;
        case models::HeadPath::pruned_topk: return StepHeadKind::pruned_topk;
        case models::HeadPath::s8tc_q6k_topk: return StepHeadKind::s8tc_q6k_topk;
        case models::HeadPath::dense_logits: return StepHeadKind::dense_logits;
    }
    return StepHeadKind::dense_logits;
}

void describe_inkling2_segments(const State& st, std::span<const int32_t> page_ids,
                                std::optional<SlotRef> state_slot, cuda::PackPlan& plan) {
    const std::size_t kp = static_cast<std::size_t>(st.k_page_stride_bytes);
    const std::size_t vp = static_cast<std::size_t>(st.v_page_stride_bytes);
    const std::size_t ap = static_cast<std::size_t>(st.aux_page_stride_bytes);
    plan.clear();
    plan.segments.reserve(static_cast<std::size_t>(k_full_visits) * 3u + 16u);
    for (int f = 0; f < k_full_visits; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        cuda::append_coalesced_plane_segments(plan, st.k_full[fi], kp, page_ids,
                                              st.mapped_kv_pages);
        cuda::append_coalesced_plane_segments(plan, st.v_full[fi], vp, page_ids,
                                              st.mapped_kv_pages);
        if (ap > 0 && st.aux_full[fi] != nullptr) {
            cuda::append_coalesced_plane_segments(plan, st.aux_full[fi], ap, page_ids,
                                                  st.mapped_kv_pages);
        }
    }
    if (state_slot.has_value()) {
        const int slot = resolve_phys_slot(st, *state_slot);
        auto push_part = [&](void* ptr, std::size_t bytes) {
            if (bytes > 0 && ptr != nullptr) plan.push(ptr, bytes);
        };
        push_part(st.k_ring_at(0, slot),
                  static_cast<std::size_t>(st.ring_slot_stride_elems) * sizeof(uint16_t));
        push_part(st.v_ring_at(0, slot),
                  static_cast<std::size_t>(st.ring_slot_stride_elems) * sizeof(uint16_t));
        push_part(st.ring_pos_at(0, slot),
                  static_cast<std::size_t>(st.ring_pos_slot_stride_elems) * sizeof(int64_t));
        push_part(st.conv_k_at(0, slot),
                  static_cast<std::size_t>(st.conv_kv_slot_stride_elems) * sizeof(float));
        push_part(st.conv_v_at(0, slot),
                  static_cast<std::size_t>(st.conv_kv_slot_stride_elems) * sizeof(float));
        push_part(st.conv_attn_at(0, slot),
                  static_cast<std::size_t>(st.conv_h_slot_stride_elems) * sizeof(float));
        push_part(st.conv_mlp_at(0, slot),
                  static_cast<std::size_t>(st.conv_h_slot_stride_elems) * sizeof(float));
        if (st.k_sink_full != nullptr) {
            const std::size_t sb =
                static_cast<std::size_t>(st.seal_sink_slot_stride_elems) * sizeof(uint16_t);
            const std::size_t wb =
                static_cast<std::size_t>(st.seal_win_slot_stride_elems) * sizeof(uint16_t);
            push_part(st.k_sink_at(0, slot), sb);
            push_part(st.v_sink_at(0, slot), sb);
            push_part(st.k_win_at(0, slot), wb);
            push_part(st.v_win_at(0, slot), wb);
        }
    }
}

}  // namespace

BatchSpec Inkling2Runtime::batch_spec() const noexcept {
    BatchSpec s{};
    s.branch_mode = BranchMode::checkpointed;
    s.page_tokens = k_page_tokens;
    s.min_prefix_align_tokens = k_page_tokens;
    s.max_slots = state_->batch_pool_initialized ? state_->max_slots : k_max_active_slots;
    s.recommended_max_slots = 16;
    s.max_kv_pages = state_->max_kv_pages;
    s.mapped_kv_pages = state_->mapped_kv_pages;
    s.checkpoint_slots =
        state_->batch_pool_initialized ? state_->checkpoint_slots : k_max_checkpoint_slots;
    s.kv_page_bytes = static_cast<std::size_t>(k_full_visits) *
                      single_layer_page_bytes(state_->kv_format);
    const std::size_t rec_b = state_->per_slot_recurrent_bytes();
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes = rec_b;
    s.slot_state_bytes = rec_b + bt_b + models::Sampler::per_slot_state_bytes(k_vocab_unpadded);
    s.max_neural_spec_slots =
        (drafter_ != nullptr) ? std::min(s.max_slots, drafter_->slot_caps().max_neural_slots) : 0;
    s.max_suffix_spec_slots = k_max_active_slots;
    s.max_spec_verify_rows =
        state_->batch_pool_initialized ? state_->fitted_spec_verify_rows : 64;
    const std::size_t kv_stash_row =
        static_cast<std::size_t>(k_visits) * 2u * static_cast<std::size_t>(k_kv_dim) *
        sizeof(uint16_t);
    const std::size_t conv_kv_row =
        static_cast<std::size_t>(k_visits) * 2u * static_cast<std::size_t>(k_kv_dim) *
        sizeof(float);
    const std::size_t conv_h_row =
        static_cast<std::size_t>(k_visits) * 2u * static_cast<std::size_t>(k_hidden) *
        sizeof(uint16_t);
    s.spec_verify_row_bytes =
        static_cast<std::size_t>(k_logits_stride) * sizeof(float) +
        static_cast<std::size_t>(k_num_taps) * static_cast<std::size_t>(k_hidden) *
            sizeof(uint16_t) +
        kv_stash_row + conv_kv_row + conv_h_row +
        models::Sampler::per_verify_row_bytes(k_vocab_unpadded);
    return s;
}

void Inkling2Runtime::allocate_batch_state() {
    const int slots = std::max(1, state_->max_slots);
    const int max_rows = std::max(slots, state_->fitted_spec_verify_rows);
    const int pages_per_slot = std::max(1, state_->max_pages_per_slot);
    state_->batch_logits_rows = max_rows;

    const std::size_t batch_scratch_b = std::max(measure_batch_scratch_bytes(max_rows),
                                                 std::size_t{4096});
    state_->batch_scratch_arena.resize(batch_scratch_b);

    {
        Bump b = Bump::measure();
        const std::size_t o_bt = model::bump_offset(
            b, static_cast<std::size_t>(slots) * static_cast<std::size_t>(pages_per_slot) *
                   sizeof(int32_t),
            k_align);
        const std::size_t o_toks =
            model::bump_offset(b, static_cast<std::size_t>(max_rows) * sizeof(int64_t), k_align);
        const std::size_t o_pos = model::bump_offset(b, sizeof(int64_t), k_align);
        const std::size_t o_solo_xf =
            model::bump_offset(b, static_cast<std::size_t>(k_hidden) * sizeof(uint16_t), k_align);
        const std::size_t o_logits = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_logits_stride) *
                   sizeof(float),
            k_align);
        const std::size_t o_taps = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_num_taps) *
                   static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
            k_align);
        const std::size_t ptr_set_bytes = count_block_ptrs_per_set() * sizeof(const float*);
        const std::size_t o_ptrs = model::bump_offset(b, ptr_set_bytes, k_align);
        const std::size_t o_solo_ptrs = model::bump_offset(b, ptr_set_bytes, k_align);

        state_->slot_meta_arena.resize(b.used_bytes(k_align));
        state_->dev_block_tables = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_bt));
        state_->dev_batch_tokens = reinterpret_cast<int64_t*>(state_->slot_meta_arena.at(o_toks));
        state_->dev_batch_pos = reinterpret_cast<int64_t*>(state_->slot_meta_arena.at(o_pos));
        state_->dev_batch_solo_xf =
            reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_solo_xf));
        state_->dev_batch_logits = reinterpret_cast<float*>(state_->slot_meta_arena.at(o_logits));
        state_->dev_batch_taps = reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_taps));
        state_->batch_block_ptr_pool_dev =
            reinterpret_cast<const float**>(state_->slot_meta_arena.at(o_ptrs));
        state_->batch_solo_block_ptr_pool_dev =
            reinterpret_cast<const float**>(state_->slot_meta_arena.at(o_solo_ptrs));
        CUDA_CHECK(cudaMemsetAsync(state_->dev_block_tables, 0,
                                   static_cast<std::size_t>(slots) *
                                       static_cast<std::size_t>(pages_per_slot) * sizeof(int32_t),
                                   stream_.get()));
    }

    {
        std::vector<const float*> host_ptrs;
        host_ptrs.reserve(count_block_ptrs_per_set());
        nn::Ctx c = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                  state_->batch_scratch_arena.capacity_bytes(), nullptr);
        const ResidualBlocks rb = alloc_residual_blocks(c, max_rows);
        fill_block_tables(host_ptrs, state_->batch_block_ptr_pool_dev, rb, state_->batch_tables);
        CUDA_CHECK(cudaMemcpyAsync(state_->batch_block_ptr_pool_dev, host_ptrs.data(),
                                   host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice,
                                   stream_.get()));

        host_ptrs.clear();
        nn::Ctx cs = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                   state_->batch_scratch_arena.capacity_bytes(), nullptr);
        const ResidualBlocks rb_solo = alloc_residual_blocks(cs, 1);
        fill_block_tables(host_ptrs, state_->batch_solo_block_ptr_pool_dev, rb_solo,
                          state_->batch_solo_tables);
        CUDA_CHECK(cudaMemcpyAsync(state_->batch_solo_block_ptr_pool_dev, host_ptrs.data(),
                                   host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice,
                                   stream_.get()));
        cuda::sync_setup(stream_.get());
    }

    {
        const std::size_t hbytes = math::align_up(
            static_cast<std::size_t>(max_rows + 1) * sizeof(int64_t), k_align);
        auto pinned = cuda::try_pin(hbytes);
        state_->batch_io_pinned =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hbytes);
        state_->host_batch_tokens_pinned =
            reinterpret_cast<int64_t*>(state_->batch_io_pinned.data());
    }

    if (state_->fitted_spec_verify_rows > 0) {
        Bump sb = Bump::measure();
        const std::size_t full_kv_b =
            static_cast<std::size_t>(k_full_visits) * static_cast<std::size_t>(max_rows) * 2u *
            static_cast<std::size_t>(k_kv_dim) * sizeof(uint16_t);
        const std::size_t sliding_kv_b =
            static_cast<std::size_t>(k_sliding_visits) * static_cast<std::size_t>(max_rows) * 2u *
            static_cast<std::size_t>(k_kv_dim) * sizeof(uint16_t);
        const std::size_t conv_kv_b =
            static_cast<std::size_t>(k_visits) * static_cast<std::size_t>(max_rows) *
            static_cast<std::size_t>(k_kv_dim) * sizeof(float);
        const std::size_t o_full_kv = model::bump_offset(sb, full_kv_b, k_align);
        const std::size_t o_sliding_kv = model::bump_offset(sb, sliding_kv_b, k_align);
        const std::size_t o_conv_k = model::bump_offset(sb, conv_kv_b, k_align);
        const std::size_t o_conv_v = model::bump_offset(sb, conv_kv_b, k_align);
        std::vector<std::size_t> ca_off(k_visits);
        std::vector<std::size_t> cm_off(k_visits);
        const std::size_t conv_b =
            static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_hidden) *
            sizeof(uint16_t);
        for (int v = 0; v < k_visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            ca_off[vu] = model::bump_offset(sb, conv_b, k_align);
            cm_off[vu] = model::bump_offset(sb, conv_b, k_align);
        }
        state_->batch_spec_arena.resize(sb.used_bytes(k_align));
        state_->batch_stash_max_rows = max_rows;
        state_->batch_full_kv_stash = state_->batch_spec_arena.at(o_full_kv);
        state_->batch_sliding_kv_stash = state_->batch_spec_arena.at(o_sliding_kv);
        state_->batch_conv_k_stash =
            reinterpret_cast<float*>(state_->batch_spec_arena.at(o_conv_k));
        state_->batch_conv_v_stash =
            reinterpret_cast<float*>(state_->batch_spec_arena.at(o_conv_v));
        state_->batch_conv_attn_stash.resize(k_visits);
        state_->batch_conv_mlp_stash.resize(k_visits);
        for (int v = 0; v < k_visits; ++v) {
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

    state_->host_slot_pages.assign(static_cast<std::size_t>(slots), {});
    state_->batch_sampler.init(k_vocab_unpadded, slots, max_rows, stream_.get(), 0.0f,
                               std::min(max_rows, 32), kernels::head::pruned::k_max_top_k);
}

void Inkling2Runtime::init_batch_pool(const PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= k_max_active_slots,
                 "inkling2::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.reserved_kv_pages >= 1, "inkling2::init_batch_pool: reserved_kv_pages < 1");

    const ElasticCtxBounds bounds =
        resolve_elastic_ctx_bounds(cfg, k_page_tokens, cfg_.cap_ctx_tokens);
    state_->max_slots = cfg.max_slots;
    state_->checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    state_->max_kv_pages = bounds.reserved_kv_pages;
    state_->init_mapped_kv_pages = bounds.initial_kv_pages;
    state_->max_pages_per_slot = bounds.reserved_kv_pages;
    state_->fitted_spec_verify_rows = std::clamp(cfg.max_spec_verify_rows, 0, 64);

    const int total_slots = state_->max_slots + state_->checkpoint_slots;
    if (total_slots > 1) {
        state_->reallocate_fixed(total_slots, stream_.get());
    }
    finalize_single_stream_graphs(bounds.reserved_ctx_tokens, bounds.initial_mapped_ctx_tokens);
    allocate_batch_state();
    state_->mapped_kv_pages = state_->max_ctx_tokens / k_page_tokens;
    state_->batch_pool_initialized = true;
}

int Inkling2Runtime::grow_kv_pages(int target_pages) {
    const int cur_pages = std::max(1, state_->max_ctx_tokens / k_page_tokens);
    const int clamped = std::clamp(target_pages, cur_pages, std::max(cur_pages, state_->max_kv_pages));
    if (clamped <= cur_pages) {
        state_->mapped_kv_pages = cur_pages;
        return cur_pages;
    }

    const std::size_t avail_above_floor = vram::usable_bytes_above_floor(-1, cfg_.vram_floor_bytes);
    const std::size_t grow_headroom = gpu::k_kv_grow_headroom_bytes;
    const std::size_t cur_k = kv::k_bytes(state_->kv_format, cur_pages * k_page_tokens);
    const std::size_t cur_v = kv::v_bytes(state_->kv_format, cur_pages * k_page_tokens);
    const std::size_t cur_a = kv::aux_bytes(state_->kv_format, cur_pages * k_page_tokens);
    const std::size_t gran =
        state_->k_heaps[0].is_fallback() ? std::size_t{256}
                                         : std::max<std::size_t>(state_->k_heaps[0].granularity_bytes(),
                                                                 std::size_t{2} << 20);
    auto delta_bytes_for = [&](int pages) noexcept -> std::size_t {
        const int tok = std::min(cfg_.max_ctx_tokens, pages * k_page_tokens);
        const std::size_t nk = kv::k_bytes(state_->kv_format, tok);
        const std::size_t nv = kv::v_bytes(state_->kv_format, tok);
        const std::size_t na = kv::aux_bytes(state_->kv_format, tok);
        const std::size_t dk =
            math::align_up(nk, gran) > math::align_up(cur_k, gran)
                ? (math::align_up(nk, gran) - math::align_up(cur_k, gran))
                : std::size_t{0};
        const std::size_t dv =
            math::align_up(nv, gran) > math::align_up(cur_v, gran)
                ? (math::align_up(nv, gran) - math::align_up(cur_v, gran))
                : std::size_t{0};
        const std::size_t da =
            (na > 0 && math::align_up(na, gran) > math::align_up(cur_a, gran))
                ? (math::align_up(na, gran) - math::align_up(cur_a, gran))
                : std::size_t{0};
        return static_cast<std::size_t>(k_full_visits) * (dk + dv + da);
    };

    const std::size_t budget = vram::sat_sub(avail_above_floor, grow_headroom);
    int fit_pages = cur_pages;
    int lo = cur_pages;
    int hi = clamped;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (delta_bytes_for(mid) <= budget) {
            fit_pages = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    if (fit_pages < clamped) {
        perf::state().note("kv_grow_vram_floor_clamped",
                           "inkling2: VMM KV grow clamped to VRAM floor headroom");
    }

    const int target_tokens = std::min(cfg_.max_ctx_tokens, fit_pages * k_page_tokens);
    if (target_tokens > state_->max_ctx_tokens) {
        const bool va_may_move = state_->k_heaps[0].is_fallback();
        if (va_may_move) invalidate_kv_graphs();
        try {
            state_->map_ctx(target_tokens, stream_.get());
        } catch (...) {
            (void)cudaGetLastError();
            perf::state().note("kv_grow_oom_clamped",
                               "inkling2: VMM KV grow hit VRAM ceiling; kept prior mapping");
        }
    }
    state_->mapped_kv_pages = state_->max_ctx_tokens / k_page_tokens;
    return state_->mapped_kv_pages;
}

int Inkling2Runtime::shrink_kv_pages(int target_pages) {
    const int min_pages = std::max(1, state_->init_mapped_kv_pages);
    const int clamped = std::clamp(target_pages, min_pages, std::max(min_pages, state_->max_kv_pages));
    const int target_tokens = std::min(cfg_.max_ctx_tokens, clamped * k_page_tokens);
    if (target_tokens < state_->max_ctx_tokens) {
        const bool va_may_move = state_->k_heaps[0].is_fallback();
        if (va_may_move) invalidate_kv_graphs();
        state_->shrink_ctx(target_tokens, stream_.get());
    }
    state_->mapped_kv_pages = state_->max_ctx_tokens / k_page_tokens;
    return state_->mapped_kv_pages;
}

void Inkling2Runtime::reset_slot(int32_t slot_id) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots, "inkling2::reset_slot: invalid slot");
    state_->reset_slot_state(slot_id, stream_.get());
    if (state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.reset_slot(slot_id, stream_.get());
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_pages.size()) {
        state_->host_slot_pages[static_cast<std::size_t>(slot_id)].clear();
    }
}

void Inkling2Runtime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "inkling2::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= state_->max_pages_per_slot,
                 "inkling2::set_slot_pages: exceeds max_pages_per_slot");
    state_->host_slot_pages[static_cast<std::size_t>(slot_id)].assign(page_ids.begin(),
                                                                      page_ids.end());
    if (!page_ids.empty() && state_->dev_block_tables != nullptr) {
        int32_t* const dst = state_->dev_block_tables +
                             static_cast<std::size_t>(slot_id) *
                                 static_cast<std::size_t>(state_->max_pages_per_slot);
        CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), page_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
}

void Inkling2Runtime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                         std::span<const int32_t> history_tokens) {
    if (!state_->batch_sampler.is_initialized()) return;
    state_->batch_sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Inkling2Runtime::copy_slot(SlotRef dst_ref, SlotRef src_ref) {
    const int dst = resolve_phys_slot(*state_, dst_ref);
    const int src = resolve_phys_slot(*state_, src_ref);
    if (dst == src) return;
    Stream s = stream_.get();
    const std::size_t ring_b =
        static_cast<std::size_t>(state_->ring_slot_stride_elems) * sizeof(uint16_t);
    const std::size_t pos_b =
        static_cast<std::size_t>(state_->ring_pos_slot_stride_elems) * sizeof(int64_t);
    const std::size_t ckv_b =
        static_cast<std::size_t>(state_->conv_kv_slot_stride_elems) * sizeof(float);
    const std::size_t ch_b =
        static_cast<std::size_t>(state_->conv_h_slot_stride_elems) * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(state_->k_ring_at(0, dst), state_->k_ring_at(0, src), ring_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->v_ring_at(0, dst), state_->v_ring_at(0, src), ring_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->ring_pos_at(0, dst), state_->ring_pos_at(0, src), pos_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_k_at(0, dst), state_->conv_k_at(0, src), ckv_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_v_at(0, dst), state_->conv_v_at(0, src), ckv_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_attn_at(0, dst), state_->conv_attn_at(0, src), ch_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_mlp_at(0, dst), state_->conv_mlp_at(0, src), ch_b,
                               cudaMemcpyDeviceToDevice, s));
    if (state_->k_sink_full != nullptr) {
        const std::size_t sb =
            static_cast<std::size_t>(state_->seal_sink_slot_stride_elems) * sizeof(uint16_t);
        const std::size_t wb =
            static_cast<std::size_t>(state_->seal_win_slot_stride_elems) * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(state_->k_sink_at(0, dst), state_->k_sink_at(0, src), sb,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->v_sink_at(0, dst), state_->v_sink_at(0, src), sb,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->k_win_at(0, dst), state_->k_win_at(0, src), wb,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->v_win_at(0, dst), state_->v_win_at(0, src), wb,
                                   cudaMemcpyDeviceToDevice, s));
    }
    if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::active &&
        state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.copy_slot(dst_ref.id, src_ref.id, s);
    }
}

void Inkling2Runtime::copy_kv_pages(std::span<const int32_t> dst_pages,
                                    std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "inkling2::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    const auto kp = static_cast<std::size_t>(state_->k_page_stride_bytes);
    const auto vp = static_cast<std::size_t>(state_->v_page_stride_bytes);
    const auto ap = static_cast<std::size_t>(state_->aux_page_stride_bytes);
    Stream s = stream_.get();
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        SEPPIA_CHECK(dst_pid >= 0 && dst_pid < state_->mapped_kv_pages && src_pid >= 0 &&
                         src_pid < state_->mapped_kv_pages,
                     "inkling2::copy_kv_pages: page_id out of range");
        if (dst_pid == src_pid) continue;
        const auto du = static_cast<std::size_t>(dst_pid);
        const auto su = static_cast<std::size_t>(src_pid);
        for (int f = 0; f < k_full_visits; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (kp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->k_full[fi]) + du * kp,
                                           static_cast<const std::byte*>(state_->k_full[fi]) + su * kp,
                                           kp, cudaMemcpyDeviceToDevice, s));
            }
            if (vp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->v_full[fi]) + du * vp,
                                           static_cast<const std::byte*>(state_->v_full[fi]) + su * vp,
                                           vp, cudaMemcpyDeviceToDevice, s));
            }
            if (ap > 0 && state_->aux_full[fi] != nullptr) {
                CUDA_CHECK(
                    cudaMemcpyAsync(static_cast<std::byte*>(state_->aux_full[fi]) + du * ap,
                                    static_cast<const std::byte*>(state_->aux_full[fi]) + su * ap,
                                    ap, cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

SlotSampleResult Inkling2Runtime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                     const uint32_t* bitmask_host,
                                                     int bitmask_stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "inkling2::sample_slot_logits: slot_id out of range");
    const float* logits_ptr =
        (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
            ? (state_->dev_batch_logits +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(k_logits_stride))
            : scratch_->last_logits_dev;
    return state_->batch_sampler.sample_single_logits(slot_id, logits_ptr, k_logits_stride,
                                                      sampling, bitmask_host, bitmask_stride_words,
                                                      stream_.get());
}

SlotSampleResult Inkling2Runtime::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                                    int64_t logits_stride_elems, int row_idx,
                                                    const SlotSampling& sampling,
                                                    const uint32_t* bitmask_host,
                                                    int bitmask_stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "inkling2::sample_logits_row: slot_id out of range");
    const float* base = logits_dev != nullptr ? logits_dev : state_->dev_batch_logits;
    const int64_t stride =
        logits_stride_elems > 0 ? logits_stride_elems : static_cast<int64_t>(k_logits_stride);
    SEPPIA_CHECK(base != nullptr && row_idx >= 0, "inkling2::sample_logits_row: invalid logits");
    const float* logits_ptr =
        base + static_cast<std::size_t>(row_idx) * static_cast<std::size_t>(stride);
    return state_->batch_sampler.sample_single_logits(slot_id, logits_ptr,
                                                      static_cast<int>(stride), sampling,
                                                      bitmask_host, bitmask_stride_words,
                                                      stream_.get());
}

bool Inkling2Runtime::describe_page_segments(std::span<const int32_t> page_ids,
                                             std::optional<SlotRef> state_slot,
                                             cuda::PackPlan& plan) const {
    describe_inkling2_segments(*state_, page_ids, state_slot, plan);
    return true;
}

std::size_t Inkling2Runtime::pack_pages(std::span<const int32_t> page_ids,
                                        std::optional<SlotRef> state_slot, void* dst_dev,
                                        std::size_t dst_cap_bytes, std::size_t byte_offset,
                                        Stream aux_stream) {
    return pack_runtime_pages(*this, park_dma_, page_ids, state_slot, dst_dev, dst_cap_bytes,
                              byte_offset, aux_stream);
}

void Inkling2Runtime::unpack_pages(std::span<const int32_t> page_ids,
                                   std::optional<SlotRef> state_slot, const void* src_dev,
                                   std::size_t src_bytes, std::size_t byte_offset,
                                   Stream aux_stream) {
    unpack_runtime_pages(*this, park_dma_, page_ids, state_slot, src_dev, src_bytes, byte_offset,
                         aux_stream);
}

std::size_t Inkling2Runtime::measure_batch_scratch_bytes(int max_rows) {
    if (max_rows <= 0) return 4096;
    auto measure_one = [&](StepKind kind, StepHeadKind head_kind, int top_k, bool is_spec,
                           int rows) {
        nn::Ctx m = nn::Ctx::measure();
        BatchRequest dummy{};
        dummy.bucket_slots = (kind == StepKind::batch_solo) ? 1 : std::min(rows, state_->max_slots);
        dummy.verify_bucket_rows = is_spec ? rows : 0;
        dummy.active_slots = dummy.bucket_slots;
        dummy.total_rows = rows;
        StepGraphKey key{};
        key.kind = kind;
        key.head = head_kind;
        key.kv_format = state_->kv_format;
        key.bucket_slots = dummy.bucket_slots;
        key.rows = rows;
        key.top_k = top_k;
        key.solo_slot_id = (kind == StepKind::batch_solo) ? 0 : -1;
        key.record_taps = true;
        key.is_spec = is_spec;
        forward_step(m, key, &dummy);
        return m.total_bytes();
    };
    std::size_t peak = 4096;
    const int max_top_k = kernels::head::pruned::k_max_top_k;
    for (const auto& [hk, tk] : std::array<std::pair<StepHeadKind, int>, 4>{
             {{StepHeadKind::dense_logits, 0},
              {StepHeadKind::pruned_argmax, 1},
              {StepHeadKind::pruned_topk, max_top_k},
              {StepHeadKind::s8tc_q6k_topk, max_top_k}}}) {
        if (hk == StepHeadKind::s8tc_q6k_topk &&
            !dense::supports_s8tc_q6k_topk(weights_->unembed, max_rows, max_top_k)) {
            continue;
        }
        peak = std::max(peak, measure_one(StepKind::batch_solo, hk, tk, false, 1));
        peak = std::max(peak, measure_one(StepKind::batch_multi, hk, tk, false,
                                          std::min(max_rows, state_->max_slots)));
        if (max_rows > state_->max_slots) {
            peak = std::max(peak, measure_one(StepKind::batch_multi, hk, tk, true, max_rows));
        }
    }
    return peak;
}

BatchResult Inkling2Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "inkling2::step_batch: init_batch_pool not called");
    const int B = req.bucket_slots;
    const int R = req.verify_bucket_rows > 0 ? req.verify_bucket_rows : B;
    SEPPIA_CHECK(B >= 1 && B <= state_->max_slots && R >= B && R <= state_->batch_logits_rows,
                 "inkling2::step_batch: bucket dimensions out of range");

    Stream s = stream_.get();
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= B,
                 "inkling2::step_batch: active_slots out of range");

    const bool is_solo_c1 =
        (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
         !req.sampling.empty() && req.slots[0].slot_id >= 0 &&
         req.slots[0].slot_id < state_->max_slots && req.slots[0].draft_tokens == 0 &&
         req.slots[0].offset_rows == 0);

    BatchRequest effective_req = req;
    int exec_b = B;
    int exec_r = R;
    if (is_solo_c1) {
        effective_req.bucket_slots = 1;
        effective_req.verify_bucket_rows = 0;
        effective_req.total_rows = 1;
        exec_b = 1;
        exec_r = 1;
    }

    const bool supports_s8tc_q6k = dense::supports_s8tc_q6k_topk(weights_->unembed, exec_r, 1);
    const models::SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
        effective_req, pruned_unembed_.ready, supports_s8tc_q6k);
    const StepGraphKey key{
        .kind = is_solo_c1 ? StepKind::batch_solo : StepKind::batch_multi,
        .head = head_kind_from_sampler(sk),
        .kv_format = state_->kv_format,
        .bucket_slots = exec_b,
        .rows = exec_r,
        .top_k = static_cast<int>(sk.pruned_top_k),
        .solo_slot_id = is_solo_c1 ? req.slots[0].slot_id : -1,
        .max_ctx_tokens = cfg_.max_ctx_tokens,
        .history = false,
        .record_taps = effective_req.record_taps,
        .has_modifiers = sk.has_modifiers,
        .has_bitmask = sk.has_bitmask,
        .is_spec = effective_req.is_spec_verify(),
        .pruned_ws = pruned_unembed_.ready ? pruned_unembed_.ws.scratch : nullptr,
    };

    const bool needs_sampler_softcap =
        sk.head_path == models::HeadPath::pruned_topk ||
        (sk.head_path == models::HeadPath::s8tc_q6k_topk && sk.pruned_top_k > 1);
    std::array<SlotSampling, k_max_active_slots> softcapped_sampling{};
    BatchRequest stage_req = effective_req;
    if (needs_sampler_softcap && effective_req.active_slots > 0) {
        for (int b = 0; b < effective_req.active_slots; ++b) {
            SlotSampling ss = effective_req.sampling[static_cast<std::size_t>(b)];
            if (ss.params.softcap <= 0.0f) ss.params.softcap = k_logit_softcap;
            softcapped_sampling[static_cast<std::size_t>(b)] = ss;
        }
        stage_req.sampling = std::span<const SlotSampling>(
            softcapped_sampling.data(), static_cast<std::size_t>(effective_req.active_slots));
    }
    state_->batch_sampler.stage_request(stage_req, s);

    if (is_solo_c1) {
        state_->host_batch_tokens_pinned[0] = static_cast<int64_t>(req.slots[0].token_id);
        state_->host_batch_tokens_pinned[1] = static_cast<int64_t>(req.slots[0].seq_tokens);
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, &state_->host_batch_tokens_pinned[0],
                                   sizeof(int64_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_pos, &state_->host_batch_tokens_pinned[1],
                                   sizeof(int64_t), cudaMemcpyHostToDevice, s));
    } else {
        std::memset(state_->host_batch_tokens_pinned, 0,
                    static_cast<std::size_t>(exec_r) * sizeof(int64_t));
        for (int b = 0; b < req.active_slots; ++b) {
            const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            if (si.slot_id < 0) continue;
            state_->host_batch_tokens_pinned[si.offset_rows] = static_cast<int64_t>(si.token_id);
            const int draft_base = si.offset_rows - b;
            for (int j = 0; j < si.draft_tokens; ++j) {
                state_->host_batch_tokens_pinned[si.offset_rows + 1 + j] =
                    static_cast<int64_t>(
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + j)]);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                                   static_cast<std::size_t>(exec_r) * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, s));
    }

    perf::GraphStats& gate =
        effective_req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph;
    const model::GraphCaptureResult replay =
        run_step_graph(key, effective_req.allow_graph, &effective_req, nullptr, &gate);

    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        if (si.slot_id >= 0 && si.new_page_id >= 0 && si.new_logical_page >= 0 &&
            si.new_logical_page < state_->max_pages_per_slot) {
            auto& pages = state_->host_slot_pages[static_cast<std::size_t>(si.slot_id)];
            if (static_cast<int>(pages.size()) <= si.new_logical_page) {
                pages.resize(static_cast<std::size_t>(si.new_logical_page + 1), -1);
            }
            pages[static_cast<std::size_t>(si.new_logical_page)] = si.new_page_id;
        }
    }

    const float* const logits_for_logprobs =
        (sk.head_path == models::HeadPath::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult res = state_->batch_sampler.download_and_commit(
        effective_req, s, logits_for_logprobs, k_logits_stride);
    res.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (key.record_taps && state_->dev_batch_taps != nullptr) {
        res.verified_taps_bf16_dev = state_->dev_batch_taps;
        res.tap_row_stride_elems = k_num_taps * k_hidden;
    }
    return res;
}

void Inkling2Runtime::warm_batch_graphs(std::span<const int> slot_buckets,
                                        std::span<const int> verify_row_buckets,
                                        std::size_t vram_floor_bytes) {
    if (!cfg_.use_cuda_graphs || !state_->batch_pool_initialized) return;

    constexpr std::size_t k_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor = std::max(vram_floor_bytes, k_min_free_bytes);
    auto has_headroom = [&]() -> bool {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_bytes < stop_floor) {
            perf::state().note("graph_warm_clamped",
                               "inkling2: stopped boot batch graph pre-warm at VRAM floor");
            return false;
        }
        return true;
    };

    std::vector<int> unique_slots;
    for (int s : slot_buckets) {
        if (s <= 0) continue;
        const int sb = models::pick_slot_bucket(s, state_->max_slots);
        if (std::find(unique_slots.begin(), unique_slots.end(), sb) == unique_slots.end()) {
            unique_slots.push_back(sb);
        }
    }
    if (unique_slots.empty()) {
        for (int sb : {1, 2, 4, 8}) {
            if (sb <= state_->max_slots) unique_slots.push_back(sb);
        }
    }

    const bool has_taps = (drafter_ != nullptr && drafter_->has_taps());
    const Stream stream = stream_.get();

    auto warm_entry = [&](StepKind kind, int bucket_slots, int rows, bool is_spec, bool rec_taps,
                          int requested_top_k) -> bool {
        if (bucket_slots < 1 || bucket_slots > state_->max_slots || rows < bucket_slots ||
            rows > state_->batch_logits_rows) {
            return true;
        }
        if (is_spec && rows > state_->batch_stash_max_rows) return true;
        if (step_graphs_.entries.size() >= k_step_graph_cache_cap) return false;

        models::HeadQuery hq{};
        hq.m = rows;
        hq.top_k = requested_top_k;
        hq.has_pruned = pruned_unembed_.ready;
        hq.has_s8tc_q6k = dense::supports_s8tc_q6k_topk(weights_->unembed, rows, 1);
        const models::HeadPath hp = models::select_head_path(hq);
        const models::SamplerGraphKey sk{
            .head_path = hp,
            .pruned_top_k =
                static_cast<uint16_t>(hp == models::HeadPath::dense_logits ? 0 : requested_top_k),
        };
        const StepGraphKey key{
            .kind = kind,
            .head = head_kind_from_sampler(sk),
            .kv_format = state_->kv_format,
            .bucket_slots = bucket_slots,
            .rows = rows,
            .top_k = static_cast<int>(sk.pruned_top_k),
            .solo_slot_id = (kind == StepKind::batch_solo) ? 0 : -1,
            .max_ctx_tokens = cfg_.max_ctx_tokens,
            .history = false,
            .record_taps = rec_taps,
            .has_modifiers = false,
            .has_bitmask = false,
            .is_spec = is_spec,
            .pruned_ws = pruned_unembed_.ready ? pruned_unembed_.ws.scratch : nullptr,
        };
        if (step_graphs_.contains(key)) return true;
        if (!has_headroom()) return false;

        BatchRequest warm_req{};
        warm_req.bucket_slots = bucket_slots;
        warm_req.verify_bucket_rows = is_spec ? rows : 0;
        warm_req.active_slots = bucket_slots;
        warm_req.total_rows = rows;
        warm_req.record_taps = rec_taps;
        warm_req.allow_graph = true;

        StepGraphPayload local_payload{};
        const auto replay = model::capture_only(
            step_graphs_, key, stream,
            [&] {
                nn::Ctx c = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                          state_->batch_scratch_arena.capacity_bytes(), stream);
                forward_step(c, key, &warm_req, &local_payload);
            },
            [&] { return local_payload; });
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("graph_warm_capture_failed",
                               replay.error ? replay.error
                                            : "inkling2: boot batch graph capture fallback");
        }
        return true;
    };

    for (int sb : unique_slots) {
        const StepKind kind = (sb == 1) ? StepKind::batch_solo : StepKind::batch_multi;
        if (!warm_entry(kind, sb, sb, false, false, 1)) return;
        if (!warm_entry(kind, sb, sb, false, false, 0)) return;
        if (has_taps && !warm_entry(kind, sb, sb, false, true, 1)) return;
    }

    for (int sb : unique_slots) {
        for (int r : verify_row_buckets) {
            if (r < sb || r > sb * 8 || r > state_->batch_logits_rows ||
                r > state_->batch_stash_max_rows) {
                continue;
            }
            if (!warm_entry(StepKind::batch_multi, sb, r, true, has_taps, 1)) return;
            if (!warm_entry(StepKind::batch_multi, sb, r, true, has_taps, 0)) return;
        }
    }
}

}  // namespace seppia::models::inkling2
