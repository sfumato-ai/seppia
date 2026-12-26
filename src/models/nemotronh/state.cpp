#include "models/nemotronh/internal.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/dflash2_config.h"

#include <algorithm>
#include <cstring>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::nemotronh {

std::size_t Runtime::kv_bytes_for(int tokens) const noexcept {
    return tokens > 0 ? math::ceil_div(tokens, k_page) * page_layout(kv_format()).bytes() : 0;
}

BatchSpec Runtime::batch_spec() const noexcept {
    const int pages = math::ceil_div(ctx_tokens_, k_page);
    return {.branch_mode = BranchMode::checkpointed,
            .page_tokens = k_page,
            .min_prefix_align_tokens = k_page,
            .max_slots = 1,
            .recommended_max_slots = 1,
            .max_kv_pages = pages,
            .mapped_kv_pages = pages,
            .checkpoint_slots = caches_ ? static_cast<int>(checkpoint_positions_.size())
                                        : k_max_checkpoints,
            .kv_page_bytes = page_layout(kv_format()).bytes(),
            .slot_state_bytes = k_slot_bytes,
            .checkpoint_bytes = checkpoint_bytes(),
            .has_offloaded_experts = spill_.spilled_layers > 0};
}

void Runtime::clamp_max_ctx_tokens(int new_max_ctx_tokens) {
    if (new_max_ctx_tokens <= 0 || new_max_ctx_tokens >= ctx_tokens_) return;
    if (position_ + pending_rows_ > new_max_ctx_tokens) {
        throw std::invalid_argument("nemotronh: context limit below active sequence");
    }
    graphs_.clear(stream());
    ctx_tokens_ = new_max_ctx_tokens;
    if (!page_ids_.empty()) page_ids_ = page_ids_.first(math::ceil_div(ctx_tokens_, k_page));
}

void Runtime::init_batch_pool(const PoolConfig& cfg) {
    const int pages = cfg.reserved_kv_pages;
    if (cfg.max_slots != 1 || cfg.max_spec_verify_rows != 0 ||
        cfg.checkpoint_slots < 0 || cfg.checkpoint_slots > k_max_checkpoints ||
        pages < 1 || pages > k_max_ctx / k_page) {
        throw std::invalid_argument("nemotronh: expected a single fixed KV pool");
    }
    graphs_.clear(stream());
    ctx_tokens_ = pages * k_page;
    checkpoints_ = cuda::DeviceBuffer(checkpoint_bytes() * cfg.checkpoint_slots);
    draft_meta_.assign(cfg.checkpoint_slots, {});
    checkpoint_positions_.assign(cfg.checkpoint_slots, -1);
    const auto page = page_layout(kv_format());
    caches_ = cuda::DeviceBuffer(page.bytes() * pages);
    auto* data = static_cast<std::byte*>(caches_.data());
    for (auto& cache : kv_) {
        cache.k = data;
        data += page.k * pages;
        cache.v = data;
        data += page.v * pages;
        cache.aux = page.aux ? data : nullptr;
        data += page.aux * pages;
    }
    page_table_ = cuda::DeviceBuffer(pages * sizeof(int32_t));
    // Each range has its own fence so token staging never waits on a page upload.
    const auto bytes = inputs_.bytes() + page_table_.bytes();
    if (bytes > staging_.bytes()) {
        if (staging_) {
            cuda::sync_setup(staged_);
            cuda::sync_setup(pages_staged_);
        }
        std::string reason;
        auto pin = cuda::try_pin(bytes, os::host_pin_headroom_bytes(), &reason, nullptr);
        if (!pin) perf::state().note_engine("nemotronh_pageable_io", reason.c_str());
        staging_ = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(bytes);
    }
    page_ids_ = {reinterpret_cast<int32_t*>(staging_.data() + inputs_.bytes()),
                 static_cast<std::size_t>(pages)};
    reset_state();
}

void Runtime::upload_pages(std::size_t first, auto ids) {
    auto dst = page_ids_.subspan(first, std::ranges::size(ids));
    if (!pages_staged_.is_ready()) cuda::sync_stage(pages_staged_);
    std::ranges::copy(ids, dst.begin());
    page_table_.copy_from_host_async(dst.data(), dst.size_bytes(), stream(), first * sizeof(int32_t));
    pages_staged_.record(stream());
}

void Runtime::reset_state() {
    pending_restore_.clear();
    position_ = 0;
    pending_rows_ = 0;
    active_.zero_async(stream());
    if (!page_ids_.empty()) {
        upload_pages(0, std::views::iota(0, static_cast<int>(page_ids_.size())));
    }
    sampler_.reset_slot(0, stream());
}

void Runtime::reset_slot(int32_t id) {
    if (id != 0) throw std::out_of_range("nemotronh: invalid slot");
    reset_state();
}

void* Runtime::state_data(SlotRef ref) const {
    if (ref.kind == SlotKind::active && ref.id == 0) return active_.data();
    if (ref.kind != SlotKind::checkpoint || ref.id < 0 ||
        ref.id >= static_cast<int>(checkpoint_positions_.size())) {
        throw std::out_of_range("nemotronh: invalid checkpoint slot");
    }
    return static_cast<std::byte*>(checkpoints_.data()) + ref.id * checkpoint_bytes();
}

Runtime::StateView Runtime::state_view(SlotRef ref) {
    auto* data = state_data(ref);
    if (ref.kind == SlotKind::active) return {data, position_, pending_restore_};
    return {data, checkpoint_positions_[ref.id], draft_meta_[ref.id]};
}

Runtime::ConstStateView Runtime::state_view(SlotRef ref) const {
    const void* data = state_data(ref);
    if (ref.kind == SlotKind::active) return {data, position_, pending_restore_};
    return {data, checkpoint_positions_[ref.id], draft_meta_[ref.id]};
}

void* Runtime::draft_ring(SlotRef ref) const {
    if (!drafter_) throw std::logic_error("nemotronh: missing bound DFlash2 drafter");
    if (ref.kind == SlotKind::checkpoint) {
        return static_cast<std::byte*>(state_data(ref)) + k_slot_bytes;
    }
    const auto spans = drafter_->checkpoint_write_spans();
    if (spans.size() != 1 || spans[0].rows != 1 || spans[0].row_bytes != ring_bytes_ ||
        !spans[0].ptr) {
        throw std::runtime_error("nemotronh: invalid DFlash2 checkpoint buffer");
    }
    return spans[0].ptr;
}

Runtime::DraftSnapshot Runtime::draft_snapshot(SlotRef ref, Stream save_stream) {
    const auto view = state_view(ref);
    void* ring = draft_ring(ref);
    std::vector<int32_t> meta(view.draft.begin(), view.draft.end());
    if (ref.kind == SlotKind::active && pending_restore_.empty()) {
        prepare_page_transfer(save_stream, ref);
        meta = drafter_->checkpoint_metadata();
    }
    if (meta.size() != drafter_->context_tokens().size() ||
        !dflash2::can_adopt_at(*drafter_, meta, view.pos)) {
        throw std::invalid_argument("nemotronh: invalid DFlash2 checkpoint position or metadata");
    }
    return {ring, std::move(meta)};
}

void Runtime::copy_slot(SlotRef dst, SlotRef src) {
    auto from = state_view(src);
    auto to = state_view(dst);
    if (pending_rows_ != 0 || from.pos <= 0 || from.pos > ctx_tokens_ || from.pos % k_page != 0) {
        throw std::invalid_argument("nemotronh: checkpoint requires a completed page");
    }
    if (dst == src) return;
    if (ring_bytes_) {
        const auto snapshot = draft_snapshot(src, stream());
        void* dest = draft_ring(dst);
        to.pos = -1;
        to.draft.assign(snapshot.meta.begin(), snapshot.meta.end());
        CUDA_CHECK(cudaMemcpyAsync(dest, snapshot.ring, ring_bytes_, cudaMemcpyDeviceToDevice, stream()));
    }
    CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, k_slot_bytes, cudaMemcpyDeviceToDevice, stream()));
    to.pos = from.pos;
}

void Runtime::restore_draft() {
    if (pending_restore_.empty()) return;
    if (!drafter_ || !dflash2::can_adopt_at(*drafter_, pending_restore_, position_) ||
        !drafter_->adopt_checkpoint(pending_restore_, stream())) {
        position_ = -1;
        pending_restore_.clear();
        throw std::runtime_error("nemotronh: cannot restore DFlash2 prefix");
    }
    drafter_->restore_checkpoint(stream());
    pending_restore_.clear();
}

void Runtime::copy_kv_pages(std::span<const int32_t> dst, std::span<const int32_t> src) {
    if (dst.size() != src.size()) throw std::invalid_argument("nemotronh: page count mismatch");
    const int pages = static_cast<int>(page_ids_.size());
    const auto valid = [pages](int id) { return id >= 0 && id < pages; };
    if (!std::ranges::all_of(dst, valid) || !std::ranges::all_of(src, valid)) {
        throw std::out_of_range("nemotronh: invalid physical page");
    }
    const auto page = page_layout(kv_format());
    for (std::size_t i = 0; i < dst.size(); ++i) {
        if (dst[i] == src[i]) continue;
        const auto copy = [&](void* base, std::size_t bytes) {
            auto* data = static_cast<std::byte*>(base);
            CUDA_CHECK(cudaMemcpyAsync(data + dst[i] * bytes, data + src[i] * bytes, bytes,
                                       cudaMemcpyDeviceToDevice, stream()));
        };
        for (auto& cache : kv_) {
            copy(cache.k, page.k);
            copy(cache.v, page.v);
            if (page.aux) copy(cache.aux, page.aux);
        }
    }
}

void Runtime::set_slot_pages(int32_t id, std::span<const int32_t> pages) {
    if (id != 0 || pages.size() > page_ids_.size()) {
        throw std::out_of_range("nemotronh: invalid page list");
    }
    while (!pages.empty() && pages.back() == -1) pages = pages.first(pages.size() - 1);
    if (pages.empty()) return;
    for (const int page : pages) {
        if (page < 0 || page >= static_cast<int>(page_ids_.size())) {
            throw std::out_of_range("nemotronh: invalid physical page");
        }
    }
    if (!std::equal(pages.begin(), pages.end(), page_ids_.begin())) {
        upload_pages(0, pages);
    }
}

void Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    stage_inputs(tokens, position, 1);
}

void Runtime::stage_inputs(std::span<const int32_t> tokens, int position, int max_rows) {
    if (position < 0 || position != position_ || tokens.empty() ||
        tokens.size() > static_cast<std::size_t>(max_rows) ||
        tokens.size() > static_cast<std::size_t>(ctx_tokens_ - position_) || !caches_) {
        throw std::invalid_argument("nemotronh: discontinuous or out-of-range token sequence");
    }
    for (const int token : tokens) {
        if (token < 0 || token >= k_vocab) throw std::invalid_argument("nemotronh: invalid token id");
    }
    if (!staged_.is_ready()) cuda::sync_stage(staged_);
    auto* positions = reinterpret_cast<int64_t*>(staging_.data());
    for (int i = 0; i < k_verify_rows; ++i) positions[i] = position + i;
    std::memcpy(positions + k_verify_rows, tokens.data(), tokens.size_bytes());
    inputs_.copy_from_host_async(positions, k_verify_rows * sizeof(int64_t) + tokens.size_bytes(), stream());
    staged_.record(stream());
    pending_rows_ = static_cast<int>(tokens.size());
}

void Runtime::set_slot_modifiers(int32_t id, const Sampling& sampling,
                                 std::span<const int32_t> history) {
    if (id != 0) throw std::out_of_range("nemotronh: invalid slot");
    restore_draft();
    sampler_.set_slot_modifiers(0, sampling, history, stream());
}

SlotSampleResult Runtime::sample_slot_logits(int32_t id, const SlotSampling& sampling,
                                             const uint32_t* mask, int stride) {
    if (id != 0 || position_ < 0) throw std::out_of_range("nemotronh: invalid slot");
    auto sample = sampler_.sample_single_logits(0, logits(), k_vocab, sampling, mask, stride, stream());
    check_staging();
    return sample;
}

BatchResult Runtime::step_batch(const BatchRequest& req) {
    if (req.active_slots != 1 || req.bucket_slots != 1 || req.total_rows != 1 ||
        req.slots.size() != 1 || req.sampling.size() != 1 || req.slots[0].slot_id != 0 ||
        req.slots[0].offset_rows != 0 || req.slots[0].draft_tokens != 0 ||
        req.verify_bucket_rows != 0 || !req.draft_token_ids.empty() || !req.slot_trees.empty() ||
        req.dev_drafts.tokens_dev || req.dev_drafts.slot_trees_dev || (req.record_taps && !drafter_)) {
        throw std::invalid_argument("nemotronh: expected a single decode slot");
    }
    const auto& slot = req.slots.front();
    if (slot.new_logical_page >= 0) {
        const int pages = static_cast<int>(page_ids_.size());
        if (slot.new_page_id < 0 || slot.new_page_id >= pages || slot.new_logical_page >= pages) {
            throw std::out_of_range("nemotronh: invalid decode page");
        }
        if (page_ids_[slot.new_logical_page] != slot.new_page_id) {
            upload_pages(slot.new_logical_page, std::span{&slot.new_page_id, 1});
        }
    }
    restore_draft();
    sampler_.stage_request(req, stream());
    set_inputs({&slot.token_id, 1}, slot.seq_tokens);
    step(1, true, req.allow_graph);
    if (drafter_) drafter_->note_prompt({&slot.token_id, 1}, taps(), position_ - 1, stream());
    const bool modify = sampler_.select_graph_key(req, false, false).has_modifiers;
    float* row = logits();
    if (modify) {
        row = static_cast<float*>(scratch_.data());
        CUDA_CHECK(cudaMemcpyAsync(row, logits(), k_logits_bytes, cudaMemcpyDeviceToDevice, stream()));
    }
    sampler_.emit_apply_and_sample(row, k_vocab, req, stream(), modify);
    auto result = sampler_.download_and_commit(req, stream(), row, k_vocab);
    check_staging();
    return result;
}

}  // namespace seppia::models::nemotronh
