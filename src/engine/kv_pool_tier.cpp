#include "engine/kv_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace seppia::engine {

std::vector<int32_t> KvPool::checkpoint_pages_locked(int32_t ckpt_slot) const {
    if (ckpt_slot < 0 || ckpt_slot >= cfg_.checkpoint_slots) return {};
    const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(ckpt_slot)];
    if (!ckpt.is_live()) return {};
    std::vector<int32_t> pages = ckpt.owner_radix_node > 0
                                     ? collect_path_pages_locked(ckpt.owner_radix_node)
                                     : std::vector<int32_t>{};
    pages.insert(pages.end(), ckpt.tail_pages.begin(), ckpt.tail_pages.end());
    return pages;
}

std::vector<int32_t> KvPool::checkpoint_pages(int32_t ckpt_slot) const {
    std::lock_guard lock(mu_);
    return checkpoint_pages_locked(ckpt_slot);
}

std::vector<int32_t> KvPool::collect_path_tokens_locked(int32_t node_id) const {
    std::vector<int32_t> chain;
    for (int32_t n = node_id; n > 0; n = nodes_[static_cast<std::size_t>(n)].parent) {
        chain.push_back(n);
    }
    std::vector<int32_t> tokens;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const RadixNode& node = nodes_[static_cast<std::size_t>(*it)];
        tokens.insert(tokens.end(), node.tokens.begin(), node.tokens.end());
    }
    return tokens;
}

uint64_t KvPool::next_tier_generation() {
    std::lock_guard lock(mu_);
    return tier_index_.next_generation();
}

bool KvPool::attach_tier_entry(std::span<const int32_t> prefix_tokens,
                               std::span<const tier::ImageDigest> images, uint64_t tenant_ns,
                               uint64_t tier_store_id, TierLevel level,
                               uint64_t generation) {
    if (tier_store_id == 0) return false;
    std::lock_guard lock(mu_);
    if (cfg_.isolation == tier::CacheIsolation::off) return false;
    const uint64_t eff_tenant = effective_tenant(tenant_ns);
    if (!tier_index_.attach(prefix_tokens, images, eff_tenant, tier_store_id, level,
                            cfg_.page_tokens, cfg_.min_prefix_align_tokens, generation)) {
        return false;
    }
    const int32_t aligned_tokens =
        align_down_tokens(static_cast<int32_t>(prefix_tokens.size()), cfg_.min_prefix_align_tokens);
    if (aligned_tokens > 0) {
        const std::span<const int32_t> aligned_prefix =
            prefix_tokens.subspan(0, static_cast<std::size_t>(aligned_tokens));
        const int32_t l1_id = find_or_split_node_at_prefix_locked(aligned_prefix, images, eff_tenant);
        if (l1_id > 0) {
            nodes_[static_cast<std::size_t>(l1_id)].last_used_tick = ++lru_clock_;
        }
    }
    return true;
}

uint64_t KvPool::find_tier_entry_id(std::span<const int32_t> prefix_tokens,
                                    std::span<const tier::ImageDigest> images,
                                    uint64_t tenant_ns) const noexcept {
    std::lock_guard lock(mu_);
    if (cfg_.isolation == tier::CacheIsolation::off) return 0;
    return tier_index_.find_exact_id(prefix_tokens, images, effective_tenant(tenant_ns),
                                     cfg_.page_tokens, cfg_.min_prefix_align_tokens);
}

int32_t KvPool::find_checkpoint_slot(std::span<const int32_t> prefix_tokens,
                                     std::span<const tier::ImageDigest> images,
                                     uint64_t tenant_ns) const noexcept {
    std::lock_guard lock(mu_);
    const int32_t prefix_len = static_cast<int32_t>(prefix_tokens.size());
    if (cfg_.isolation == tier::CacheIsolation::off || prefix_len == 0 ||
        (prefix_len % cfg_.page_tokens) != 0) {
        return -1;
    }
    const uint64_t eff_tenant = effective_tenant(tenant_ns);
    if (kv::is_sealed(cfg_.kv_format)) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_restorable() || ckpt.tenant_ns != eff_tenant) continue;
            if (static_cast<int32_t>(ckpt.tokens.size()) != prefix_len) continue;
            if (!std::equal(ckpt.tokens.begin(), ckpt.tokens.end(), prefix_tokens.begin())) {
                continue;
            }
            if (!images_match_prefix(prefix_len, ckpt.images, images)) continue;
            return c;
        }
        return -1;
    }
    const int32_t total_pages = prefix_len / cfg_.page_tokens;
    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t page_idx = 0;
    while (page_idx < total_pages) {
        const int32_t tok_off = page_idx * cfg_.page_tokens;
        const int32_t child_id =
            find_child_at_page_locked(cur, cur_hash, eff_tenant, tok_off, prefix_tokens, images);
        if (child_id == k_invalid_node) return -1;
        const RadixNode& child = nodes_[static_cast<std::size_t>(child_id)];
        const int32_t child_pages = static_cast<int32_t>(child.pages.size());
        if (child_pages > total_pages - page_idx ||
            match_edge_pages_locked(child, tok_off, child_pages, prefix_tokens, images) <
                child_pages) {
            return -1;
        }
        page_idx += child_pages;
        cur = child_id;
        cur_hash = child.page_chain_hashes.back();
    }
    const int32_t ckpt_id = nodes_[static_cast<std::size_t>(cur)].direct_ckpt_slot;
    return (ckpt_id >= 0 && checkpoints_[static_cast<std::size_t>(ckpt_id)].is_restorable())
               ? ckpt_id
               : -1;
}

void KvPool::detach_tier_entry(uint64_t tier_store_id) {
    if (tier_store_id == 0) return;
    std::lock_guard lock(mu_);
    tier_index_.detach(tier_store_id);
}

void KvPool::clear_tier_entries() {
    std::lock_guard lock(mu_);
    tier_index_.clear();
}

std::size_t KvPool::tier_node_count() const {  // dead-wiring-ok: test-hook
    std::lock_guard lock(mu_);
    return tier_index_.node_count();
}

std::vector<KvCachedBranch> KvPool::recent_unparked_branches(int min_tokens,
                                                             std::size_t max_branches,
                                                             int min_page_id) const {
    std::lock_guard lock(mu_);
    std::vector<KvCachedBranch> out;
    if (cfg_.isolation == tier::CacheIsolation::off || max_branches == 0) return out;

    const auto has_page_at_or_above = [min_page_id](const std::vector<int32_t>& pages) noexcept {
        if (min_page_id <= 0) return !pages.empty();
        for (int32_t pid : pages) {
            if (pid >= min_page_id) return true;
        }
        return false;
    };

    const int floor_tokens = std::max(cfg_.min_prefix_align_tokens, min_tokens);
    if (cfg_.branch_mode == models::BranchMode::checkpointed) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_restorable()) continue;
            const int tok_count = static_cast<int>(ckpt.tokens.size());
            if (tok_count < floor_tokens) continue;
            if (tier_index_.find_exact_id(ckpt.tokens, ckpt.images, ckpt.tenant_ns,
                                          cfg_.page_tokens, cfg_.min_prefix_align_tokens) != 0) {
                continue;
            }
            std::vector<int32_t> pages = checkpoint_pages_locked(c);
            if (!has_page_at_or_above(pages)) continue;
            KvCachedBranch branch{};
            branch.checkpoint_slot = c;
            branch.tenant_ns = ckpt.tenant_ns;
            branch.last_used_tick = ckpt.last_used_tick;
            branch.is_intermediate = ckpt.is_intermediate;
            branch.page_ids = std::move(pages);
            branch.tokens = ckpt.tokens;
            branch.image_digests = ckpt.images;
            out.push_back(std::move(branch));
        }
    } else {
        for (int32_t nid = 1; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
            const RadixNode& node = nodes_[static_cast<std::size_t>(nid)];
            if (!node.is_alive || node.child_count > 0) continue;
            std::vector<tier::ImageDigest> ckpt_images;
            if (node.direct_ckpt_slot >= 0 &&
                checkpoints_[static_cast<std::size_t>(node.direct_ckpt_slot)].is_restorable()) {
                ckpt_images =
                    checkpoints_[static_cast<std::size_t>(node.direct_ckpt_slot)].images;
            }
            bool path_has_image = false;
            for (int32_t cur = nid; cur > 0; cur = nodes_[static_cast<std::size_t>(cur)].parent) {
                if (nodes_[static_cast<std::size_t>(cur)].has_any_image) {
                    path_has_image = true;
                    break;
                }
            }
            if (path_has_image && ckpt_images.empty()) continue;
            std::vector<int32_t> pages = collect_path_pages_locked(nid);
            const int tok_count = static_cast<int>(pages.size()) * cfg_.page_tokens;
            if (tok_count < floor_tokens || !has_page_at_or_above(pages)) continue;
            std::vector<int32_t> tokens = collect_path_tokens_locked(nid);
            if (tier_index_.find_exact_id(tokens, ckpt_images, node.tenant_ns, cfg_.page_tokens,
                                          cfg_.min_prefix_align_tokens) != 0) {
                continue;
            }
            KvCachedBranch branch{};
            branch.checkpoint_slot = node.direct_ckpt_slot;
            branch.tenant_ns = node.tenant_ns;
            branch.last_used_tick = node.last_used_tick;
            branch.is_intermediate =
                (node.direct_ckpt_slot >= 0 &&
                 checkpoints_[static_cast<std::size_t>(node.direct_ckpt_slot)].is_intermediate);
            branch.page_ids = std::move(pages);
            branch.tokens = std::move(tokens);
            branch.image_digests = std::move(ckpt_images);
            out.push_back(std::move(branch));
        }
    }
    std::sort(out.begin(), out.end(), [](const KvCachedBranch& a, const KvCachedBranch& b) noexcept {
        return a.last_used_tick > b.last_used_tick;
    });
    if (out.size() > max_branches) out.resize(max_branches);
    return out;
}

}  // namespace seppia::engine
