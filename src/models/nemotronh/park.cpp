#include "models/nemotronh/internal.h"

#include "models/common/dflash2_config.h"

#include <stdexcept>

namespace seppia::models::nemotronh {

void Runtime::prepare_page_transfer(Stream s, std::optional<SlotRef> state) {
    if (!state || state->kind != SlotKind::active || !ring_bytes_ || !drafter_ ||
        !pending_restore_.empty()) {
        return;
    }
    drafter_->save_checkpoint(s != nullptr ? s : stream());
}

void Runtime::finalize_page_unpack(Stream, std::optional<SlotRef>) {}

std::vector<int32_t> Runtime::pack_slot_metadata(SlotRef state) const {
    constexpr int32_t k_magic = 0x4E433344;
    const auto view = state_view(state);
    if (view.pos < 0 || view.pos > ctx_tokens_ || view.pos % k_page != 0) {
        throw std::invalid_argument("nemotronh: parked state is not page-aligned");
    }
    std::vector<int32_t> out;
    out.reserve(3u + view.draft.size());
    out.push_back(k_magic);
    out.push_back(view.pos);
    if (ring_bytes_) {
        if (!drafter_) throw std::logic_error("nemotronh: missing bound DFlash2 drafter");
        const std::vector<int32_t> meta =
            state.kind == SlotKind::active && view.draft.empty()
                ? drafter_->checkpoint_metadata()
                : std::vector<int32_t>(view.draft.begin(), view.draft.end());
        if (!dflash2::can_adopt_at(*drafter_, meta, view.pos)) {
            throw std::invalid_argument("nemotronh: invalid DFlash2 checkpoint position or metadata");
        }
        out.push_back(static_cast<int32_t>(meta.size()));
        out.insert(out.end(), meta.begin(), meta.end());
    }
    return out;
}

void Runtime::unpack_slot_metadata(SlotRef state, std::span<const int32_t> metadata) {
    constexpr int32_t k_magic = 0x4E433344;
    if (metadata.size() < 2 || metadata[0] != k_magic) {
        throw std::invalid_argument("nemotronh: corrupt slot metadata");
    }
    const int position = metadata[1];
    if (position < 0 || position > ctx_tokens_ || position % k_page != 0) {
        throw std::invalid_argument("nemotronh: invalid restored slot position");
    }
    std::span<const int32_t> draft_meta;
    if (ring_bytes_) {
        if (!drafter_ || metadata.size() < 3 || metadata[2] < 0 ||
            static_cast<std::size_t>(metadata[2]) != drafter_->context_tokens().size() ||
            metadata.size() != 3u + static_cast<std::size_t>(metadata[2]) ||
            !dflash2::can_adopt_at(*drafter_, metadata.subspan(3), position)) {
            throw std::invalid_argument("nemotronh: corrupt restored DFlash2 metadata");
        }
        draft_meta = metadata.subspan(3);
    } else if (metadata.size() != 2) {
        throw std::invalid_argument("nemotronh: invalid slot metadata length");
    }
    auto view = state_view(state);
    view.pos = position;
    view.draft.assign(draft_meta.begin(), draft_meta.end());
}

bool Runtime::describe_page_segments(std::span<const int32_t> pages, std::optional<SlotRef> state,
                                     cuda::PackPlan& plan) const {
    if (pages.size() > page_ids_.size()) {
        throw std::out_of_range("nemotronh: too many parked pages");
    }
    const auto page = page_layout(kv_format());
    plan.clear();
    plan.segments.reserve(pages.size() * k_attention_layers * 3 + 2);
    for (int id : pages) {
        if (id < 0 || id >= static_cast<int>(page_ids_.size())) {
            throw std::out_of_range("nemotronh: invalid parked page");
        }
        const auto add = [&](void* ptr, std::size_t bytes) {
            if (bytes) plan.push(static_cast<std::byte*>(ptr) + id * bytes, bytes);
        };
        for (const auto& layer : kv_) {
            add(layer.k, page.k);
            add(layer.v, page.v);
            add(layer.aux, page.aux);
        }
    }
    if (state) {
        plan.push(state_data(*state), k_slot_bytes);
        if (ring_bytes_) {
            plan.push(draft_ring(*state), ring_bytes_);
        }
    }
    return true;
}

}  // namespace seppia::models::nemotronh
