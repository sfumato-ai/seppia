#include "engine/kv_pool.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace seppia {

std::vector<int32_t> KvPool::checkpoint_pages_locked(int32_t ckpt_slot) const {
    if (ckpt_slot < 0 || ckpt_slot >= cfg_.checkpoint_slots) return {};
    if (kv::is_sealed(cfg_.kv_format)) {
        const SealCheckpoint& ckpt = seal_checkpoints_[static_cast<std::size_t>(ckpt_slot)];
        if (!ckpt.is_alive) return {};
        std::vector<int32_t> pages = ckpt.sealed_node_id > 0
                                         ? collect_path_pages_locked(ckpt.sealed_node_id)
                                         : std::vector<int32_t>{};
        pages.insert(pages.end(), ckpt.tail_pages.begin(), ckpt.tail_pages.end());
        return pages;
    }
    const int32_t owner_id = checkpoint_owner_node_[static_cast<std::size_t>(ckpt_slot)];
    if (owner_id <= 0 || !nodes_[static_cast<std::size_t>(owner_id)].is_alive) return {};
    return collect_path_pages_locked(owner_id);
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

int32_t KvPool::alloc_tier_node_locked() {
    int32_t id = k_invalid_node;
    if (!free_tier_nodes_.empty()) {
        id = free_tier_nodes_.back();
        free_tier_nodes_.pop_back();
        tier_nodes_[static_cast<std::size_t>(id)] = TierNode{};
    } else {
        id = static_cast<int32_t>(tier_nodes_.size());
        tier_nodes_.emplace_back();
    }
    tier_nodes_[static_cast<std::size_t>(id)].is_alive = true;
    return id;
}

void KvPool::prune_tier_node_locked(int32_t node_id) {
    while (node_id > 0 && node_id < static_cast<int32_t>(tier_nodes_.size())) {
        TierNode& node = tier_nodes_[static_cast<std::size_t>(node_id)];
        if (!node.is_alive || node.tier_store_id != 0 || !node.children.empty()) break;
        const int32_t parent_id = node.parent;
        const uint64_t key = node.chain_hash;
        if (parent_id >= 0 && parent_id < static_cast<int32_t>(tier_nodes_.size())) {
            auto& parent_children = tier_nodes_[static_cast<std::size_t>(parent_id)].children;
            auto it = parent_children.find(key);
            if (it != parent_children.end()) {
                auto& bucket = it->second;
                bucket.erase(std::remove(bucket.begin(), bucket.end(), node_id), bucket.end());
                if (bucket.empty()) parent_children.erase(it);
            }
        }
        node = TierNode{};
        free_tier_nodes_.push_back(node_id);
        node_id = parent_id;
    }
}

bool KvPool::attach_tier_entry(std::span<const int32_t> prefix_tokens,
                               std::span<const tier::ImageDigest> images, uint64_t tenant_ns,
                               uint64_t tier_store_id) {
    if (tier_store_id == 0) return false;
    std::lock_guard lock(mu_);
    if (cfg_.isolation == tier::CacheIsolation::off) return false;
    if (detached_tier_ids_.contains(tier_store_id)) return false;
    const int32_t aligned_tokens =
        align_down_tokens(static_cast<int32_t>(prefix_tokens.size()), cfg_.min_prefix_align_tokens);
    if (aligned_tokens <= 0) return false;

    const uint64_t eff_tenant = effective_tenant(tenant_ns);
    const std::span<const int32_t> aligned_prefix =
        prefix_tokens.subspan(0, static_cast<std::size_t>(aligned_tokens));
    const int32_t total_pages = aligned_tokens / cfg_.page_tokens;

    if (tier_nodes_.empty()) {
        tier_nodes_.emplace_back();
        tier_nodes_[0].is_alive = true;
    }
    if (const auto prev_it = tier_store_index_.find(tier_store_id);
        prev_it != tier_store_index_.end()) {
        const int32_t prev_nid = prev_it->second;
        tier_store_index_.erase(prev_it);
        if (prev_nid > 0 && prev_nid < static_cast<int32_t>(tier_nodes_.size()) &&
            tier_nodes_[static_cast<std::size_t>(prev_nid)].tier_store_id == tier_store_id) {
            tier_nodes_[static_cast<std::size_t>(prev_nid)].tier_store_id = 0;
            prune_tier_node_locked(prev_nid);
        }
        for (RadixNode& node : nodes_) {
            if (node.is_alive && node.tier_store_id == tier_store_id) node.tier_store_id = 0;
        }
    }

    int32_t cur = 0;
    uint64_t cur_hash = 0;
    for (int32_t p = 0; p < total_pages; ++p) {
        const int32_t tok_off = p * cfg_.page_tokens;
        const std::span<const int32_t> page_toks =
            aligned_prefix.subspan(static_cast<std::size_t>(tok_off),
                                   static_cast<std::size_t>(cfg_.page_tokens));
        bool has_img = false;
        const std::array<uint64_t, 4> img_dig =
            compute_page_image_digest(tok_off, cfg_.page_tokens, images, has_img);
        const uint64_t h = kv_page_chain_hash(cur_hash, eff_tenant, has_img, img_dig, page_toks);

        int32_t next_id = k_invalid_node;
        const auto it = tier_nodes_[static_cast<std::size_t>(cur)].children.find(h);
        if (it != tier_nodes_[static_cast<std::size_t>(cur)].children.end()) {
            for (int32_t cid : it->second) {
                const TierNode& c = tier_nodes_[static_cast<std::size_t>(cid)];
                if (c.is_alive && c.tenant_ns == eff_tenant && c.has_image == has_img &&
                    (!has_img || c.image_digest == img_dig) &&
                    static_cast<int32_t>(c.tokens.size()) == cfg_.page_tokens &&
                    std::equal(c.tokens.begin(), c.tokens.end(), page_toks.begin())) {
                    next_id = cid;
                    break;
                }
            }
        }
        if (next_id == k_invalid_node) {
            next_id = alloc_tier_node_locked();
            TierNode& node = tier_nodes_[static_cast<std::size_t>(next_id)];
            node.parent = cur;
            node.tenant_ns = eff_tenant;
            node.chain_hash = h;
            node.has_image = has_img;
            node.image_digest = img_dig;
            node.tokens.assign(page_toks.begin(), page_toks.end());
            tier_nodes_[static_cast<std::size_t>(cur)].children[h].push_back(next_id);
        }
        cur = next_id;
        cur_hash = h;
    }
    TierNode& leaf = tier_nodes_[static_cast<std::size_t>(cur)];
    if (leaf.tier_store_id != 0 && leaf.tier_store_id != tier_store_id) {
        constexpr uint64_t k_spill_bit = uint64_t{1} << 63;
        const bool same_tier =
            ((leaf.tier_store_id & k_spill_bit) == (tier_store_id & k_spill_bit));
        if (same_tier && (tier_store_id & ~k_spill_bit) < (leaf.tier_store_id & ~k_spill_bit)) {
            return false;
        }
        const uint64_t old_id = leaf.tier_store_id;
        tier_store_index_.erase(old_id);
        for (RadixNode& node : nodes_) {
            if (node.is_alive && node.tier_store_id == old_id) node.tier_store_id = 0;
        }
    }
    leaf.tier_store_id = tier_store_id;
    tier_store_index_[tier_store_id] = cur;

    const int32_t l1_id = find_or_split_node_at_prefix_locked(aligned_prefix, images, eff_tenant);
    if (l1_id > 0) {
        RadixNode& node = nodes_[static_cast<std::size_t>(l1_id)];
        node.tier_store_id = tier_store_id;
        node.last_used_tick = ++lru_clock_;
    }
    return true;
}

uint64_t KvPool::find_tier_entry_id(std::span<const int32_t> prefix_tokens,
                                    std::span<const tier::ImageDigest> images,
                                    uint64_t tenant_ns) const noexcept {
    std::lock_guard lock(mu_);
    if (cfg_.isolation == tier::CacheIsolation::off) return 0;
    const int32_t aligned_tokens =
        align_down_tokens(static_cast<int32_t>(prefix_tokens.size()), cfg_.min_prefix_align_tokens);
    if (aligned_tokens <= 0) return 0;
    const int32_t need_pages = aligned_tokens / cfg_.page_tokens;
    const auto [matched_pages, store_id] = match_tier_prefix_locked(
        prefix_tokens.subspan(0, static_cast<std::size_t>(aligned_tokens)), images,
        effective_tenant(tenant_ns), need_pages);
    return (matched_pages == need_pages) ? store_id : 0;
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
            const SealCheckpoint& ckpt = seal_checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_alive || ckpt.tenant_ns != eff_tenant) continue;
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
    return nodes_[static_cast<std::size_t>(cur)].checkpoint_slot;
}

void KvPool::detach_tier_entry(uint64_t tier_store_id) {
    if (tier_store_id == 0) return;
    std::lock_guard lock(mu_);
    if (detached_tier_ids_.insert(tier_store_id).second) {
        detached_tier_ring_.push_back(tier_store_id);
        while (detached_tier_ring_.size() > k_max_detached_tier_ids) {
            detached_tier_ids_.erase(detached_tier_ring_.front());
            detached_tier_ring_.pop_front();
        }
    }
    for (RadixNode& node : nodes_) {
        if (node.is_alive && node.tier_store_id == tier_store_id) node.tier_store_id = 0;
    }
    const auto it = tier_store_index_.find(tier_store_id);
    if (it == tier_store_index_.end()) return;
    const int32_t nid = it->second;
    tier_store_index_.erase(it);
    if (nid > 0 && nid < static_cast<int32_t>(tier_nodes_.size())) {
        TierNode& tnode = tier_nodes_[static_cast<std::size_t>(nid)];
        if (tnode.is_alive && tnode.tier_store_id == tier_store_id) {
            tnode.tier_store_id = 0;
            prune_tier_node_locked(nid);
        }
    }
}

void KvPool::clear_tier_entries() {
    std::lock_guard lock(mu_);
    for (RadixNode& node : nodes_) {
        if (node.is_alive) node.tier_store_id = 0;
    }
    tier_nodes_.clear();
    free_tier_nodes_.clear();
    tier_store_index_.clear();
    detached_tier_ids_.clear();
    detached_tier_ring_.clear();
    tier_nodes_.emplace_back();
    tier_nodes_[0].is_alive = true;
}

std::size_t KvPool::tier_node_count() const {  // dead-wiring-ok: test-hook
    std::lock_guard lock(mu_);
    return tier_nodes_.size();
}

std::pair<int32_t, uint64_t> KvPool::match_tier_prefix_locked(
    std::span<const int32_t> prompt, std::span<const tier::ImageDigest> images, uint64_t eff_tenant,
    int32_t max_match_pages) const noexcept {
    if (tier_nodes_.size() <= 1 || max_match_pages <= 0) return {0, 0};

    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t best_pages = 0;
    uint64_t best_id = 0;

    for (int32_t p = 0; p < max_match_pages; ++p) {
        const int32_t tok_off = p * cfg_.page_tokens;
        const std::span<const int32_t> page_toks =
            prompt.subspan(static_cast<std::size_t>(tok_off),
                           static_cast<std::size_t>(cfg_.page_tokens));
        bool has_img = false;
        const std::array<uint64_t, 4> img_dig =
            compute_page_image_digest(tok_off, cfg_.page_tokens, images, has_img);
        const uint64_t h = kv_page_chain_hash(cur_hash, eff_tenant, has_img, img_dig, page_toks);

        const auto it = tier_nodes_[static_cast<std::size_t>(cur)].children.find(h);
        if (it == tier_nodes_[static_cast<std::size_t>(cur)].children.end()) break;

        int32_t next_id = k_invalid_node;
        for (int32_t cid : it->second) {
            const TierNode& c = tier_nodes_[static_cast<std::size_t>(cid)];
            if (c.is_alive && c.tenant_ns == eff_tenant && c.has_image == has_img &&
                (!has_img || c.image_digest == img_dig) &&
                static_cast<int32_t>(c.tokens.size()) == cfg_.page_tokens &&
                std::equal(c.tokens.begin(), c.tokens.end(), page_toks.begin())) {
                next_id = cid;
                break;
            }
        }
        if (next_id == k_invalid_node) break;

        cur = next_id;
        cur_hash = h;
        const TierNode& node = tier_nodes_[static_cast<std::size_t>(cur)];
        const int32_t matched_pages = p + 1;
        if (node.tier_store_id != 0 &&
            ((matched_pages * cfg_.page_tokens) % cfg_.min_prefix_align_tokens) == 0) {
            best_pages = matched_pages;
            best_id = node.tier_store_id;
        }
    }
    return {best_pages, best_id};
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
    if (kv::is_sealed(cfg_.kv_format) && cfg_.branch_mode == models::BranchMode::checkpointed) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const SealCheckpoint& ckpt = seal_checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_alive) continue;
            const int tok_count = static_cast<int>(ckpt.tokens.size());
            if (tok_count < floor_tokens) continue;
            const int32_t need_pages = tok_count / cfg_.page_tokens;
            const auto [matched_pages, tier_id] =
                match_tier_prefix_locked(ckpt.tokens, ckpt.images, ckpt.tenant_ns, need_pages);
            if (matched_pages == need_pages && tier_id != 0) continue;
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
            if (!node.is_alive || node.tier_store_id != 0) continue;
            if (cfg_.branch_mode == models::BranchMode::checkpointed) {
                if (node.checkpoint_slot < 0) continue;
            } else {
                if (node.child_count > 0) continue;
                bool path_has_image = false;
                for (int32_t cur = nid; cur > 0; cur = nodes_[static_cast<std::size_t>(cur)].parent) {
                    if (nodes_[static_cast<std::size_t>(cur)].has_any_image) {
                        path_has_image = true;
                        break;
                    }
                }
                if (path_has_image && node.checkpoint_images.empty()) continue;
            }
            std::vector<int32_t> pages = collect_path_pages_locked(nid);
            const int tok_count = static_cast<int>(pages.size()) * cfg_.page_tokens;
            if (tok_count < floor_tokens || !has_page_at_or_above(pages)) continue;
            KvCachedBranch branch{};
            branch.checkpoint_slot = node.checkpoint_slot;
            branch.tenant_ns = node.tenant_ns;
            branch.last_used_tick = node.last_used_tick;
            branch.is_intermediate = node.is_intermediate_checkpoint;
            branch.page_ids = std::move(pages);
            branch.tokens = collect_path_tokens_locked(nid);
            branch.image_digests = node.checkpoint_images;
            out.push_back(std::move(branch));
        }
    }
    std::sort(out.begin(), out.end(), [](const KvCachedBranch& a, const KvCachedBranch& b) noexcept {
        return a.last_used_tick > b.last_used_tick;
    });
    if (out.size() > max_branches) out.resize(max_branches);
    return out;
}

}  // namespace seppia
