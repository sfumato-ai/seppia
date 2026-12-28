#pragma once

#include "seppia/tier.h"
#include "tier/state.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::tier {

inline bool is_superseded_by(const Entry& existing, const Entry& incoming) noexcept {
    if (existing.tenant_ns != incoming.tenant_ns) return false;
    if (existing.image_digests != incoming.image_digests) return false;
    if (existing.tokens.size() != incoming.tokens.size()) return false;
    return std::equal(existing.tokens.begin(), existing.tokens.end(), incoming.tokens.begin());
}

inline bool same_entry(const Entry& a, const Entry& b) noexcept {
    return is_superseded_by(a, b) && a.runtime_metadata == b.runtime_metadata &&
           a.drafter_context == b.drafter_context && a.warmed_prefix == b.warmed_prefix;
}

inline bool image_digests_match_prefix(std::span<const ImageDigest> stored,
                                       std::span<const ImageDigest> query,
                                       int64_t prefix_tokens) noexcept {
    std::size_t stored_index = 0;
    std::size_t query_index = 0;
    while (stored_index < stored.size() && stored[stored_index].start_token < prefix_tokens) {
        if (query_index >= query.size()) return false;
        if (!(stored[stored_index] == query[query_index])) return false;
        ++stored_index;
        ++query_index;
    }
    if (query_index < query.size() && query[query_index].start_token < prefix_tokens) return false;
    return true;
}

template <class SlotT>
std::optional<PrefixMatch> find_longest_prefix(
    const std::vector<SlotT>& slots, std::span<const int32_t> prompt, int min_tokens,
    Location location, bool allow_equal = false, uint64_t tenant_ns = 0,
    std::span<const ImageDigest> image_digests = {}) noexcept {
    const std::size_t min_len = min_tokens > 0 ? static_cast<std::size_t>(min_tokens) : 0;
    const SlotT* best = nullptr;
    for (const SlotT& slot : slots) {
        if constexpr (requires { slot.state; }) {
            if (!is_restorable_block(slot.state)) continue;
        }
        const Entry& entry = slot.meta->entry;
        if (entry.tenant_ns != tenant_ns) continue;
        const auto& tokens = entry.tokens;
        if (tokens.size() < min_len ||
            (allow_equal ? tokens.size() > prompt.size() : tokens.size() >= prompt.size())) {
            continue;
        }
        if (best && tokens.size() <= best->meta->entry.tokens.size()) continue;
        if (!image_digests_match_prefix(entry.image_digests, image_digests,
                                        static_cast<int64_t>(tokens.size()))) {
            continue;
        }
        if (std::equal(tokens.begin(), tokens.end(), prompt.begin())) {
            best = &slot;
        }
    }
    if (!best) return std::nullopt;
    return PrefixMatch{best->id, static_cast<int>(best->meta->entry.tokens.size()), location};
}

}  // namespace seppia::tier
