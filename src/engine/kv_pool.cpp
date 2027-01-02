#include "engine/kv_pool.h"

#include "core/math.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace seppia::engine {
namespace {

using detail::require_arg;
using detail::require_logic;

bool any_image_overlaps_range(int start_token, int token_count,
                              std::span<const tier::ImageDigest> images) noexcept {
    if (images.empty() || token_count <= 0) return false;
    const int64_t range_end = static_cast<int64_t>(start_token) + token_count;
    for (const tier::ImageDigest& img : images) {
        if (img.token_count <= 0) continue;
        const int64_t img_end = static_cast<int64_t>(img.start_token) + img.token_count;
        if (img.start_token < range_end && img_end > start_token) return true;
    }
    return false;
}

template <class NodeT>
bool node_page_has_image(const NodeT& node, std::size_t page_idx) noexcept {
    return node.has_any_image && node.page_has_image[page_idx] != 0;
}

template <class NodeT>
void compact_node_images(NodeT& node) noexcept {
    if (!node.has_any_image) return;
    for (uint8_t flag : node.page_has_image) {
        if (flag != 0) return;
    }
    node.has_any_image = false;
    node.page_has_image.clear();
    node.page_image_digests.clear();
}

struct CheckpointVictimCandidate {
    int32_t ckpt_slot = -1;
    uint64_t tenant_ns = 0;
    uint64_t last_used_tick = 0;
    int32_t tokens = 0;
    int32_t redundant_distance_tokens = std::numeric_limits<int32_t>::max();
    bool is_intermediate = false;
    bool is_ancestor = false;
    bool is_redundant = false;
    bool is_slot_prompt_end = false;
};

template <class SharedPrefixFn>
void mark_redundant_candidates(std::span<CheckpointVictimCandidate> candidates,
                               int32_t near_dup_tokens,
                               SharedPrefixFn&& shared_prefix_tokens) {
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].is_ancestor) continue;
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            if (i == j || candidates[i].tenant_ns != candidates[j].tenant_ns) continue;
            const bool j_dominates =
                candidates[j].is_ancestor || candidates[j].tokens > candidates[i].tokens ||
                (candidates[j].tokens == candidates[i].tokens &&
                 candidates[j].last_used_tick > candidates[i].last_used_tick);
            if (!j_dominates) continue;
            if (std::abs(candidates[i].tokens - candidates[j].tokens) > near_dup_tokens) continue;
            const int32_t shared_tokens = shared_prefix_tokens(i, j);
            if (shared_tokens <= 0) continue;
            const int32_t dist_i = candidates[i].tokens - shared_tokens;
            const int32_t dist_j = candidates[j].tokens - shared_tokens;
            if (dist_i <= near_dup_tokens && dist_j <= near_dup_tokens) {
                candidates[i].is_redundant = true;
                candidates[i].redundant_distance_tokens =
                    std::min(candidates[i].redundant_distance_tokens, dist_i + dist_j);
            }
        }
    }
}

int32_t select_checkpoint_victim(std::span<const CheckpointVictimCandidate> candidates,
                                 int32_t target_tokens) {
    if (candidates.empty()) return -1;

    std::vector<std::size_t> ancestor_order;
    ancestor_order.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].is_ancestor) ancestor_order.push_back(i);
    }
    std::sort(ancestor_order.begin(), ancestor_order.end(), [&](std::size_t lhs, std::size_t rhs) {
        if (candidates[lhs].tokens != candidates[rhs].tokens) {
            return candidates[lhs].tokens < candidates[rhs].tokens;
        }
        return candidates[lhs].last_used_tick < candidates[rhs].last_used_tick;
    });

    std::vector<int32_t> merged_gap(candidates.size(), std::numeric_limits<int32_t>::max());
    for (std::size_t k = 0; k < ancestor_order.size(); ++k) {
        const int32_t prev_pos = (k > 0) ? candidates[ancestor_order[k - 1]].tokens : 0;
        const int32_t next_pos =
            (k + 1 < ancestor_order.size()) ? candidates[ancestor_order[k + 1]].tokens : target_tokens;
        merged_gap[ancestor_order[k]] = std::max(0, next_pos - prev_pos);
    }

    std::vector<uint8_t> is_protected(candidates.size(), 0);
    for (std::size_t idx : ancestor_order) {
        if (!candidates[idx].is_intermediate) {
            is_protected[idx] = 1;
            break;
        }
    }
    constexpr std::size_t k_protected_recent_turns = 3;
    std::vector<std::size_t> turn_order;
    turn_order.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const CheckpointVictimCandidate& c = candidates[i];
        if (!c.is_intermediate && !c.is_redundant && !c.is_slot_prompt_end) {
            turn_order.push_back(i);
        }
    }
    std::sort(turn_order.begin(), turn_order.end(), [&](std::size_t lhs, std::size_t rhs) {
        if (candidates[lhs].tenant_ns != candidates[rhs].tenant_ns) {
            return candidates[lhs].tenant_ns < candidates[rhs].tenant_ns;
        }
        if (candidates[lhs].last_used_tick != candidates[rhs].last_used_tick) {
            return candidates[lhs].last_used_tick > candidates[rhs].last_used_tick;
        }
        return candidates[lhs].tokens > candidates[rhs].tokens;
    });
    for (std::size_t i = 0; i < turn_order.size();) {
        const uint64_t tenant = candidates[turn_order[i]].tenant_ns;
        std::size_t kept = 0;
        while (i < turn_order.size() && candidates[turn_order[i]].tenant_ns == tenant) {
            if (kept < k_protected_recent_turns) {
                is_protected[turn_order[i]] = 1;
                ++kept;
            }
            ++i;
        }
    }

    auto victim_tier = [&](std::size_t idx) noexcept -> int {
        const CheckpointVictimCandidate& c = candidates[idx];
        if (c.is_slot_prompt_end) return 6;
        if (!c.is_ancestor) {
            if (c.is_intermediate) return 0;
            if (c.is_redundant) return 1;
            return is_protected[idx] ? 5 : 3;
        }
        if (c.is_intermediate) return 2;
        return is_protected[idx] ? 5 : 4;
    };

    auto tenant_slots = [&](uint64_t tenant_ns) noexcept -> std::size_t {
        std::size_t count = 0;
        for (const CheckpointVictimCandidate& c : candidates) {
            if (c.tenant_ns == tenant_ns) ++count;
        }
        return count;
    };

    std::size_t best_idx = 0;
    int best_tier = victim_tier(0);
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const CheckpointVictimCandidate& cur = candidates[i];
        const CheckpointVictimCandidate& best = candidates[best_idx];
        const int cur_tier = victim_tier(i);
        bool better = false;
        if (cur_tier != best_tier) {
            better = cur_tier < best_tier;
        } else if (cur_tier == 1) {
            if (cur.redundant_distance_tokens != best.redundant_distance_tokens) {
                better = cur.redundant_distance_tokens < best.redundant_distance_tokens;
            } else {
                better = cur.last_used_tick < best.last_used_tick;
            }
        } else if (cur_tier == 2 || cur_tier == 4 || cur_tier == 6) {
            if (merged_gap[i] != merged_gap[best_idx]) {
                better = merged_gap[i] < merged_gap[best_idx];
            } else {
                better = cur.last_used_tick < best.last_used_tick;
            }
        } else if (cur_tier == 5) {
            const std::size_t cur_tc = tenant_slots(cur.tenant_ns);
            const std::size_t best_tc = tenant_slots(best.tenant_ns);
            if (cur_tc != best_tc) {
                better = cur_tc > best_tc;
            } else if (cur.last_used_tick != best.last_used_tick) {
                better = cur.last_used_tick < best.last_used_tick;
            } else {
                better = cur.tokens < best.tokens;
            }
        } else {
            better = cur.last_used_tick < best.last_used_tick;
        }
        if (better) {
            best_idx = i;
            best_tier = cur_tier;
        }
    }
    return candidates[best_idx].ckpt_slot;
}

}  // namespace

KvPool::KvPool(const KvPoolConfig& config) : cfg_(config) {
    require_arg(cfg_.page_tokens > 0, "KvPool: page_tokens must be > 0");
    require_arg(cfg_.min_prefix_align_tokens >= cfg_.page_tokens &&
                    (cfg_.min_prefix_align_tokens % cfg_.page_tokens) == 0,
                "KvPool: min_prefix_align_tokens must be a positive multiple of page_tokens");
    require_arg(cfg_.max_slots > 0 && cfg_.max_slots <= nn::k_max_active_slots,
                "KvPool: max_slots must be in [1, 64]");
    require_arg(cfg_.reserved_max_pages >= 0 && cfg_.mapped_pages >= 0 &&
                    cfg_.mapped_pages <= cfg_.reserved_max_pages,
                "KvPool: invalid mapped_pages / reserved_max_pages");
    require_arg(cfg_.grow_step_pages > 0, "KvPool: grow_step_pages must be > 0");
    require_arg(cfg_.checkpoint_slots >= 0, "KvPool: checkpoint_slots must be >= 0");

    mapped_pages_ = cfg_.mapped_pages;
    pages_.resize(static_cast<std::size_t>(cfg_.reserved_max_pages));
    for (int32_t p = 0; p < mapped_pages_; ++p) {
        pages_[static_cast<std::size_t>(p)].state = PageState::free;
        free_pages_.push(p);
    }
    free_page_count_ = mapped_pages_;
    slots_.resize(static_cast<std::size_t>(cfg_.max_slots));
    nodes_.emplace_back();
    nodes_[0].is_alive = true;
    alive_radix_nodes_ = 1;

    checkpoints_.resize(static_cast<std::size_t>(cfg_.checkpoint_slots));
    free_checkpoint_slots_.reserve(static_cast<std::size_t>(cfg_.checkpoint_slots));
    for (int32_t c = cfg_.checkpoint_slots - 1; c >= 0; --c) free_checkpoint_slots_.push_back(c);
}

bool KvPool::images_match_prefix(int32_t prefix_tokens, std::span<const tier::ImageDigest> expected,
                                 std::span<const tier::ImageDigest> actual) noexcept {
    std::size_t exp_idx = 0;
    const auto next_expected = [&]() noexcept -> const tier::ImageDigest* {
        while (exp_idx < expected.size() && expected[exp_idx].start_token >= prefix_tokens) {
            ++exp_idx;
        }
        return exp_idx < expected.size() ? &expected[exp_idx++] : nullptr;
    };
    for (const tier::ImageDigest& img : actual) {
        if (img.start_token >= prefix_tokens) continue;
        const tier::ImageDigest* exp = next_expected();
        if (exp == nullptr || !(*exp == img)) return false;
    }
    return next_expected() == nullptr;
}

uint64_t KvPool::effective_tenant(uint64_t tenant_ns) const noexcept {
    return tier::effective_tenant_ns(cfg_.isolation, tenant_ns);
}

int32_t KvPool::align_down_tokens(int32_t tokens, int32_t align) const noexcept {
    return tokens <= 0 ? 0 : (tokens / align) * align;
}

int32_t KvPool::align_down_pages(int32_t page_count) const noexcept {
    const int32_t align_pages = cfg_.min_prefix_align_tokens / cfg_.page_tokens;
    return page_count <= 0 ? 0 : (page_count / align_pages) * align_pages;
}

int32_t KvPool::alloc_node_locked() {
    int32_t id = k_invalid_node;
    if (!free_nodes_.empty()) {
        id = free_nodes_.back();
        free_nodes_.pop_back();
        nodes_[static_cast<std::size_t>(id)] = RadixNode{};
    } else {
        id = static_cast<int32_t>(nodes_.size());
        nodes_.emplace_back();
    }
    nodes_[static_cast<std::size_t>(id)].is_alive = true;
    ++alive_radix_nodes_;
    return id;
}

void KvPool::free_node_locked(int32_t node_id) {
    nodes_[static_cast<std::size_t>(node_id)] = RadixNode{};
    free_nodes_.push_back(node_id);
    --alive_radix_nodes_;
}

void KvPool::compact_nodes_if_quiescent_locked() {
    if (active_slot_count_ != 0) return;
    const std::size_t limit =
        static_cast<std::size_t>(std::max(1, alive_radix_nodes_)) * 4u + 256u;
    if (nodes_.size() <= limit) return;
    while (nodes_.size() > 1 && !nodes_.back().is_alive) {
        nodes_.pop_back();
    }
    free_nodes_.clear();
    for (int32_t nid = 1; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
        if (!nodes_[static_cast<std::size_t>(nid)].is_alive) free_nodes_.push_back(nid);
    }
    if (nodes_.capacity() > nodes_.size() * 4u + 256u) {
        nodes_.shrink_to_fit();
    }
}

void KvPool::link_child_locked(int32_t parent_id, int32_t child_id) {
    RadixNode& parent = nodes_[static_cast<std::size_t>(parent_id)];
    RadixNode& child = nodes_[static_cast<std::size_t>(child_id)];
    const uint64_t key = child.page_chain_hashes.front();
    auto it = parent.children.find(key);
    if (it == parent.children.end()) {
        child.hash_next = k_invalid_node;
        parent.children.emplace(key, child_id);
    } else {
        child.hash_next = it->second;
        it->second = child_id;
    }
    child.parent = parent_id;
    ++parent.child_count;
}

void KvPool::unlink_child_locked(int32_t parent_id, int32_t child_id) {
    RadixNode& parent = nodes_[static_cast<std::size_t>(parent_id)];
    RadixNode& child = nodes_[static_cast<std::size_t>(child_id)];
    auto it = parent.children.find(child.page_chain_hashes.front());
    require_logic(it != parent.children.end(), "KvPool: child missing from parent hash bucket");
    int32_t prev = k_invalid_node;
    int32_t cur = it->second;
    while (cur != k_invalid_node && cur != child_id) {
        prev = cur;
        cur = nodes_[static_cast<std::size_t>(cur)].hash_next;
    }
    require_logic(cur == child_id, "KvPool: child missing from parent collision chain");
    if (prev == k_invalid_node) {
        if (child.hash_next == k_invalid_node) parent.children.erase(it);
        else it->second = child.hash_next;
    } else {
        nodes_[static_cast<std::size_t>(prev)].hash_next = child.hash_next;
    }
    child.hash_next = k_invalid_node;
    child.parent = k_invalid_node;
    --parent.child_count;
}

int32_t KvPool::find_child_at_page_locked(int32_t parent_id, uint64_t parent_hash,
                                          uint64_t tenant_ns, int32_t tok_off,
                                          std::span<const int32_t> tokens,
                                          std::span<const tier::ImageDigest> images) const noexcept {
    bool p0_has_img = false;
    const auto p0_digest = compute_page_image_digest(tok_off, cfg_.page_tokens, images, p0_has_img);
    const std::span<const int32_t> p0_toks =
        tokens.subspan(static_cast<std::size_t>(tok_off), static_cast<std::size_t>(cfg_.page_tokens));
    const uint64_t p0_hash =
        kv_page_chain_hash(parent_hash, tenant_ns, p0_has_img, p0_digest, p0_toks);

    const RadixNode& parent = nodes_[static_cast<std::size_t>(parent_id)];
    const auto it = parent.children.find(p0_hash);
    if (it == parent.children.end()) return k_invalid_node;
    const std::size_t page_bytes = static_cast<std::size_t>(cfg_.page_tokens) * sizeof(int32_t);
    for (int32_t cur = it->second; cur != k_invalid_node;
         cur = nodes_[static_cast<std::size_t>(cur)].hash_next) {
        const RadixNode& child = nodes_[static_cast<std::size_t>(cur)];
        if (child.tenant_ns == tenant_ns && node_page_has_image(child, 0) == p0_has_img &&
            (!p0_has_img || child.page_image_digests[0] == p0_digest) &&
            std::memcmp(child.tokens.data(), p0_toks.data(), page_bytes) == 0) {
            return cur;
        }
    }
    return k_invalid_node;
}

int32_t KvPool::match_edge_pages_locked(const RadixNode& child, int32_t tok_off, int32_t edge_limit,
                                        std::span<const int32_t> tokens,
                                        std::span<const tier::ImageDigest> images) const noexcept {
    if (edge_limit <= 1) return 1;
    const bool edge_has_img =
        child.has_any_image ||
        any_image_overlaps_range(tok_off, edge_limit * cfg_.page_tokens, images);
    if (!edge_has_img) {
        const int32_t rem_tokens = (edge_limit - 1) * cfg_.page_tokens;
        const int32_t* lhs = child.tokens.data() + cfg_.page_tokens;
        const int32_t* rhs = tokens.data() + tok_off + cfg_.page_tokens;
        if (std::memcmp(lhs, rhs, static_cast<std::size_t>(rem_tokens) * sizeof(int32_t)) == 0) {
            return edge_limit;
        }
        const auto [m_lhs, m_rhs] = std::mismatch(lhs, lhs + rem_tokens, rhs);
        return 1 + static_cast<int32_t>(m_lhs - lhs) / cfg_.page_tokens;
    }

    const std::size_t page_bytes = static_cast<std::size_t>(cfg_.page_tokens) * sizeof(int32_t);
    int32_t matched = 1;
    for (int32_t k = 1; k < edge_limit; ++k) {
        const int32_t k_tok_off = tok_off + k * cfg_.page_tokens;
        bool k_has_img = false;
        const auto k_digest = compute_page_image_digest(k_tok_off, cfg_.page_tokens, images, k_has_img);
        if (node_page_has_image(child, static_cast<std::size_t>(k)) != k_has_img) break;
        if (k_has_img && child.page_image_digests[static_cast<std::size_t>(k)] != k_digest) break;
        if (std::memcmp(child.tokens.data() + static_cast<std::size_t>(k) * cfg_.page_tokens,
                        tokens.data() + k_tok_off, page_bytes) != 0) {
            break;
        }
        ++matched;
    }
    return matched;
}

void KvPool::release_checkpoint_slot_locked(int32_t ckpt_id) {
    if (ckpt_id < 0 || ckpt_id >= cfg_.checkpoint_slots) return;
    CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(ckpt_id)];
    if (!ckpt.is_live()) return;
    clear_prompt_end_pin_locked(ckpt_id);
    const int32_t owner_id = ckpt.owner_radix_node;
    if (owner_id > 0 && owner_id < static_cast<int32_t>(nodes_.size())) {
        RadixNode& owner = nodes_[static_cast<std::size_t>(owner_id)];
        if (owner.is_alive) {
            if (owner.ckpt_pin_count > 0) --owner.ckpt_pin_count;
            if (owner.direct_ckpt_slot == ckpt_id) owner.direct_ckpt_slot = -1;
        }
    }
    for (int32_t pid : ckpt.tail_pages) {
        PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
        require_logic(ps.checkpoint_slot == ckpt_id && ps.refcount == 0 &&
                          ps.radix_node == k_invalid_node,
                      "KvPool: invalid checkpoint tail page state");
        ps.checkpoint_slot = -1;
        --cached_unpinned_page_count_;
        retire_page_locked(pid);
    }
    const uint64_t next_epoch = ++page_epoch_;
    ckpt = CheckpointSlot{};
    ckpt.epoch = next_epoch;
    free_checkpoint_slots_.push_back(ckpt_id);
    if (owner_id > 0 && owner_id < static_cast<int32_t>(nodes_.size()) &&
        nodes_[static_cast<std::size_t>(owner_id)].is_alive) {
        schedule_evict_if_eligible_locked(owner_id);
    }
}

void KvPool::release_checkpoints_for_node_locked(
    int32_t node_id, std::vector<KvEvictedCheckpoint>* out_evicted) {
    if (node_id <= 0) return;
    for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
        const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
        if (ckpt.is_live() && ckpt.owner_radix_node == node_id) {
            if (out_evicted != nullptr && ckpt.is_restorable()) {
                std::vector<int32_t> evicted_pages = collect_path_pages_locked(node_id);
                evicted_pages.insert(evicted_pages.end(), ckpt.tail_pages.begin(),
                                     ckpt.tail_pages.end());
                out_evicted->push_back(KvEvictedCheckpoint{
                    c, ckpt.tenant_ns, static_cast<int>(ckpt.tokens.size()), ckpt.is_intermediate,
                    std::move(evicted_pages), ckpt.tokens, ckpt.images});
            }
            release_checkpoint_slot_locked(c);
        }
    }
}

bool KvPool::node_has_active_pinned_checkpoint_locked(int32_t node_id) const noexcept {
    if (node_id <= 0) return false;
    const RadixNode& node = nodes_[static_cast<std::size_t>(node_id)];
    if (node.ckpt_pin_count <= 0) return false;
    for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
        const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
        if (ckpt.is_live() && ckpt.owner_radix_node == node_id &&
            (ckpt.state == tier::BlockState::staging || is_checkpoint_in_use_locked(c))) {
            return true;
        }
    }
    return false;
}

int32_t KvPool::node_depth_tokens_locked(int32_t node_id) const noexcept {
    int32_t pages = 0;
    for (int32_t cur = node_id; cur > 0; cur = nodes_[static_cast<std::size_t>(cur)].parent) {
        pages += static_cast<int32_t>(nodes_[static_cast<std::size_t>(cur)].pages.size());
    }
    return pages * cfg_.page_tokens;
}

bool KvPool::is_strict_ancestor_node_locked(int32_t ancestor_id,
                                            int32_t descendant_id) const noexcept {
    if (ancestor_id <= 0 || descendant_id <= 0 || ancestor_id == descendant_id) return false;
    for (int32_t cur = nodes_[static_cast<std::size_t>(descendant_id)].parent; cur > 0;
         cur = nodes_[static_cast<std::size_t>(cur)].parent) {
        if (cur == ancestor_id) return true;
    }
    return false;
}

int32_t KvPool::node_lca_depth_tokens_locked(int32_t a, int32_t b) const {
    if (a <= 0 || b <= 0) return 0;
    std::vector<int32_t> path_a;
    for (int32_t cur = a; cur > 0; cur = nodes_[static_cast<std::size_t>(cur)].parent) {
        path_a.push_back(cur);
    }
    for (int32_t cur = b; cur > 0; cur = nodes_[static_cast<std::size_t>(cur)].parent) {
        if (std::find(path_a.begin(), path_a.end(), cur) != path_a.end()) {
            return node_depth_tokens_locked(cur);
        }
    }
    return 0;
}

int KvPool::evict_one_checkpoint_leaf_locked(int need_pages, int32_t protected_ckpt,
                                             bool skip_active_pinned,
                                             std::vector<KvEvictedCheckpoint>* out_evicted,
                                             int32_t extra_protected_node) {
    if (kv::is_sealed(cfg_.kv_format)) return 0;
    int32_t victim_node = k_invalid_node;
    bool victim_pinned = true;
    bool victim_intermediate = false;
    uint64_t victim_tick = std::numeric_limits<uint64_t>::max();
    for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
        if (c == protected_ckpt) continue;
        const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
        if (!ckpt.is_restorable() || ckpt.owner_radix_node <= 0) continue;
        const int32_t owner_id = ckpt.owner_radix_node;
        if (extra_protected_node > 0 && owner_id == extra_protected_node) continue;
        const RadixNode& owner = nodes_[static_cast<std::size_t>(owner_id)];
        if (!owner.is_alive || owner.child_count > 0 || owner.self_pin_count > 0) continue;
        const bool is_pinned = is_checkpoint_pinned_by_active_slot_locked(c);
        if (skip_active_pinned && is_pinned) continue;
        const bool better =
            (victim_node == k_invalid_node) || (!is_pinned && victim_pinned) ||
            (is_pinned == victim_pinned && ckpt.is_intermediate && !victim_intermediate) ||
            (is_pinned == victim_pinned && ckpt.is_intermediate == victim_intermediate &&
             owner.last_used_tick < victim_tick);
        if (better) {
            victim_node = owner_id;
            victim_pinned = is_pinned;
            victim_intermediate = ckpt.is_intermediate;
            victim_tick = owner.last_used_tick;
        }
    }
    if (victim_node == k_invalid_node) return 0;
    const int node_pages = static_cast<int>(nodes_[static_cast<std::size_t>(victim_node)].pages.size());
    const int reclaimed_before = free_page_count_ + retiring_page_count_;
    if (cfg_.branch_mode == nn::BranchMode::any_page && need_pages < node_pages) {
        trim_leaf_tail_locked(victim_node, need_pages, out_evicted);
    } else {
        evict_leaf_node_locked(victim_node, out_evicted);
    }
    return (free_page_count_ + retiring_page_count_) - reclaimed_before;
}

int KvPool::evict_one_seal_checkpoint_locked(int32_t protected_ckpt, bool skip_active_pinned,
                                             std::vector<KvEvictedCheckpoint>* out_evicted) {
    if (!kv::is_sealed(cfg_.kv_format)) return 0;
    int32_t victim = -1;
    bool victim_pinned = true;
    bool victim_intermediate = false;
    uint64_t victim_tick = std::numeric_limits<uint64_t>::max();
    for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
        if (c == protected_ckpt) continue;
        const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
        if (!ckpt.is_restorable()) continue;
        const bool is_pinned = is_checkpoint_in_use_locked(c);
        if (skip_active_pinned && is_pinned) continue;
        const bool better =
            (victim < 0) || (!is_pinned && victim_pinned) ||
            (is_pinned == victim_pinned && ckpt.is_intermediate && !victim_intermediate) ||
            (is_pinned == victim_pinned && ckpt.is_intermediate == victim_intermediate &&
             ckpt.last_used_tick < victim_tick);
        if (better) {
            victim = c;
            victim_pinned = is_pinned;
            victim_intermediate = ckpt.is_intermediate;
            victim_tick = ckpt.last_used_tick;
        }
    }
    if (victim < 0) return 0;
    const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(victim)];
    if (out_evicted != nullptr) {
        std::vector<int32_t> evicted_pages =
            ckpt.owner_radix_node > 0 ? collect_path_pages_locked(ckpt.owner_radix_node)
                                      : std::vector<int32_t>{};
        evicted_pages.insert(evicted_pages.end(), ckpt.tail_pages.begin(), ckpt.tail_pages.end());
        out_evicted->push_back(KvEvictedCheckpoint{
            victim, ckpt.tenant_ns, static_cast<int>(ckpt.tokens.size()), ckpt.is_intermediate,
            std::move(evicted_pages), ckpt.tokens, ckpt.images});
    }
    const int reclaimed = static_cast<int>(ckpt.tail_pages.size());
    release_checkpoint_slot_locked(victim);
    ++evictions_;
    return reclaimed;
}

int32_t KvPool::split_node_locked(int32_t node_id, int32_t split_pages) {
    const int32_t prefix_id = alloc_node_locked();
    RadixNode& node = nodes_[static_cast<std::size_t>(node_id)];
    RadixNode& prefix = nodes_[static_cast<std::size_t>(prefix_id)];
    const int32_t old_parent = node.parent;
    unlink_child_locked(old_parent, node_id);

    const std::ptrdiff_t sp = static_cast<std::ptrdiff_t>(split_pages);
    const std::ptrdiff_t sp_toks = sp * cfg_.page_tokens;
    prefix.tenant_ns = node.tenant_ns;
    prefix.last_used_tick = node.last_used_tick;
    prefix.pages.assign(node.pages.begin(), node.pages.begin() + sp);
    prefix.tokens.assign(node.tokens.begin(), node.tokens.begin() + sp_toks);
    prefix.page_chain_hashes.assign(node.page_chain_hashes.begin(),
                                    node.page_chain_hashes.begin() + sp);
    if (node.has_any_image) {
        prefix.has_any_image = true;
        prefix.page_has_image.assign(node.page_has_image.begin(), node.page_has_image.begin() + sp);
        prefix.page_image_digests.assign(node.page_image_digests.begin(),
                                         node.page_image_digests.begin() + sp);
        node.page_has_image.erase(node.page_has_image.begin(), node.page_has_image.begin() + sp);
        node.page_image_digests.erase(node.page_image_digests.begin(),
                                      node.page_image_digests.begin() + sp);
        compact_node_images(prefix);
        compact_node_images(node);
    }

    int32_t moved_pins = 0;
    for (int32_t pid : prefix.pages) {
        PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
        ps.radix_node = prefix_id;
        moved_pins += ps.refcount;
    }
    prefix.self_pin_count = moved_pins;
    node.self_pin_count -= moved_pins;
    node.pages.erase(node.pages.begin(), node.pages.begin() + sp);
    node.tokens.erase(node.tokens.begin(), node.tokens.begin() + sp_toks);
    node.page_chain_hashes.erase(node.page_chain_hashes.begin(),
                                 node.page_chain_hashes.begin() + sp);

    link_child_locked(old_parent, prefix_id);
    link_child_locked(prefix_id, node_id);
    schedule_evict_if_eligible_locked(node_id);
    return prefix_id;
}

void KvPool::schedule_evict_if_eligible_locked(int32_t node_id) {
    if (node_id <= 0) return;
    RadixNode& node = nodes_[static_cast<std::size_t>(node_id)];
    if (!node.is_alive || node.child_count > 0 || node.self_pin_count > 0 ||
        node.ckpt_pin_count > 0 || node.is_in_evict_queue) {
        return;
    }
    node.is_in_evict_queue = true;
    evict_heap_.push(EvictEntry{node.last_used_tick, node_id});
    const std::size_t heap_limit =
        static_cast<std::size_t>(std::max(0, alive_radix_nodes_)) * 2u + 64u;
    if (evict_heap_.size() > heap_limit) {
        compact_evict_heap_locked();
    }
}

void KvPool::compact_evict_heap_locked() {
    std::vector<EvictEntry> live;
    live.reserve(static_cast<std::size_t>(std::max(0, alive_radix_nodes_)));
    for (int32_t nid = 1; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
        RadixNode& node = nodes_[static_cast<std::size_t>(nid)];
        if (node.is_alive && node.child_count == 0 && node.self_pin_count == 0 &&
            node.ckpt_pin_count == 0) {
            node.is_in_evict_queue = true;
            live.push_back(EvictEntry{node.last_used_tick, nid});
        } else {
            node.is_in_evict_queue = false;
        }
    }
    evict_heap_ = std::priority_queue<EvictEntry, std::vector<EvictEntry>,
                                      std::greater<EvictEntry>>(
        std::greater<EvictEntry>{}, std::move(live));
}

void KvPool::pin_page_locked(int32_t page_id) {
    PageSlot& ps = pages_[static_cast<std::size_t>(page_id)];
    require_logic(ps.state == PageState::sealed_shared ||
                      ps.state == PageState::active_private,
                  "KvPool: attempted to pin a non-live page");
    if (ps.refcount == 0) {
        require_logic(ps.radix_node != k_invalid_node, "KvPool: unowned page has refcount 0");
        --cached_unpinned_page_count_;
        ++active_page_count_;
    }
    ++ps.refcount;
    if (ps.radix_node != k_invalid_node) {
        ++nodes_[static_cast<std::size_t>(ps.radix_node)].self_pin_count;
    }
}

void KvPool::unpin_page_locked(int32_t page_id) {
    PageSlot& ps = pages_[static_cast<std::size_t>(page_id)];
    require_logic(ps.refcount > 0, "KvPool: page refcount underflow");
    --ps.refcount;
    if (ps.radix_node != k_invalid_node) {
        RadixNode& node = nodes_[static_cast<std::size_t>(ps.radix_node)];
        require_logic(node.self_pin_count > 0, "KvPool: radix node pin underflow");
        --node.self_pin_count;
        if (ps.refcount == 0) {
            --active_page_count_;
            ++cached_unpinned_page_count_;
        }
        schedule_evict_if_eligible_locked(ps.radix_node);
    } else if (ps.refcount == 0) {
        --active_page_count_;
        retire_page_locked(page_id);
    }
}

int32_t KvPool::pop_free_page_locked() {
    require_logic(!free_pages_.empty(), "KvPool: pop_free_page_locked on empty heap");
    const int32_t pid = free_pages_.top();
    free_pages_.pop();
    PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
    require_logic(ps.state == PageState::free, "KvPool: popped non-Free page");
    ps.state = PageState::active_private;
    ps.refcount = 1;
    ps.radix_node = k_invalid_node;
    ps.checkpoint_slot = -1;
    ps.epoch = ++page_epoch_;
    --free_page_count_;
    ++active_page_count_;
    return pid;
}

int32_t KvPool::pop_free_checkpoint_page_locked(int32_t ckpt_id, bool staged) {
    require_logic(!free_pages_.empty(), "KvPool: pop_free_checkpoint_page_locked on empty heap");
    const int32_t pid = free_pages_.top();
    free_pages_.pop();
    PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
    require_logic(ps.state == PageState::free, "KvPool: popped non-Free ckpt page");
    ps.state = staged ? PageState::staging : PageState::active_private;
    ps.refcount = 0;
    ps.radix_node = k_invalid_node;
    ps.checkpoint_slot = ckpt_id;
    ps.epoch = ++page_epoch_;
    --free_page_count_;
    ++cached_unpinned_page_count_;
    return pid;
}

void KvPool::retire_page_locked(int32_t page_id) {
    PageSlot& ps = pages_[static_cast<std::size_t>(page_id)];
    require_logic(ps.state != PageState::free && ps.state != PageState::unmapped &&
                      ps.state != PageState::evicting &&
                      ps.state != PageState::invalidating && ps.refcount == 0 &&
                      ps.radix_node == k_invalid_node && ps.checkpoint_slot < 0,
                  "KvPool: invalid page state retired");
    ps.epoch = ++page_epoch_;
    if (reclaimer_ != nullptr) {
        if (park_read_pending_) {
            ps.state = PageState::evicting;
            evicting_pages_.push_back(page_id);
        } else {
            ps.state = PageState::invalidating;
            invalidating_pages_.push_back(page_id);
        }
        ++retiring_page_count_;
        return;
    }
    ps.state = PageState::free;
    free_pages_.push(page_id);
    if (!ps.is_freed_pending) {
        ps.is_freed_pending = true;
        freed_pages_.push_back(page_id);
    }
    ++free_page_count_;
}

void KvPool::set_reclaimer(KvReclaimer* reclaimer) noexcept {
    std::lock_guard lock(mu_);
    reclaimer_ = reclaimer;
}

void KvPool::set_park_read_pending(bool pending) noexcept {
    std::lock_guard lock(mu_);
    park_read_pending_ = pending;
}

KvPool::ReclaimBatch KvPool::begin_reclaim() {
    std::lock_guard lock(mu_);
    ReclaimBatch batch{};
    batch.need_fence = !evicting_pages_.empty();
    if (!evicting_pages_.empty()) {
        for (int32_t pid : evicting_pages_) {
            PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
            if (ps.state == PageState::evicting) {
                ps.state = PageState::invalidating;
                invalidating_pages_.push_back(pid);
            }
        }
        evicting_pages_.clear();
    }
    batch.pages.swap(invalidating_pages_);
    return batch;
}

void KvPool::finish_reclaim(std::span<const int32_t> pages) {
    std::lock_guard lock(mu_);
    for (int32_t pid : pages) {
        if (pid < 0 || pid >= mapped_pages_) continue;
        PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
        if (ps.state != PageState::invalidating) continue;
        ps.state = PageState::free;
        ps.epoch = ++page_epoch_;
        free_pages_.push(pid);
        --retiring_page_count_;
        ++free_page_count_;
    }
}

bool KvPool::ensure_free_pages_locked(std::unique_lock<std::mutex>& lock, int need_pages,
                                      int32_t protected_ckpt, KvEvictMode evict_policy,
                                      std::vector<KvEvictedCheckpoint>* out_evicted,
                                      int32_t extra_protected_node) {
    auto drain_reclaim = [&]() {
        if (reclaimer_ == nullptr) return;
        if (evicting_pages_.empty() && invalidating_pages_.empty()) return;
        KvReclaimer* const reclaimer = reclaimer_;
        lock.unlock();
        try {
            reclaimer->quiesce_reclaim();
        } catch (...) {
            lock.lock();
            throw;
        }
        lock.lock();
    };

    if (free_page_count_ < need_pages) drain_reclaim();
    if (free_page_count_ < need_pages && evict_policy != KvEvictMode::none) {
        (void)evict_pages_locked(need_pages - free_page_count_, protected_ckpt, evict_policy,
                                 out_evicted, extra_protected_node);
        drain_reclaim();
    }
    return free_page_count_ >= need_pages;
}

std::vector<int32_t> KvPool::take_freed_pages() {
    std::lock_guard lock(mu_);
    std::vector<int32_t> out;
    out.swap(freed_pages_);
    for (int32_t pid : out) {
        if (pid >= 0 && pid < static_cast<int32_t>(pages_.size())) {
            pages_[static_cast<std::size_t>(pid)].is_freed_pending = false;
        }
    }
    return out;
}

std::size_t KvPool::evict_heap_size() const {  // dead-wiring-ok: test-hook
    std::lock_guard lock(mu_);
    return evict_heap_.size();
}

std::size_t KvPool::freed_pages_size() const {  // dead-wiring-ok: test-hook
    std::lock_guard lock(mu_);
    return freed_pages_.size() + evicting_pages_.size() + invalidating_pages_.size();
}

std::size_t KvPool::nodes_vector_size() const {  // dead-wiring-ok: test-hook
    std::lock_guard lock(mu_);
    return nodes_.size();
}

std::array<int, k_page_state_count> KvPool::page_state_counts() const {  // dead-wiring-ok: test-hook
    std::lock_guard lock(mu_);
    std::array<int, k_page_state_count> counts{};
    for (const PageSlot& ps : pages_) {
        ++counts[static_cast<std::size_t>(ps.state)];
    }
    return counts;
}

int KvPool::staging_checkpoint_count() const {  // dead-wiring-ok: test-hook
    std::lock_guard lock(mu_);
    int n = 0;
    for (const CheckpointSlot& ckpt : checkpoints_) {
        if (ckpt.state == tier::BlockState::staging) ++n;
    }
    return n;
}

void KvPool::evict_leaf_node_locked(int32_t node_id,
                                    std::vector<KvEvictedCheckpoint>* out_evicted) {
    RadixNode& node = nodes_[static_cast<std::size_t>(node_id)];
    require_logic(node_id > 0 && node.is_alive && node.child_count == 0 && node.self_pin_count == 0,
                  "KvPool: evict_leaf_node_locked on ineligible node");
    const int32_t parent_id = node.parent;
    unlink_child_locked(parent_id, node_id);
    release_checkpoints_for_node_locked(node_id, out_evicted);
    for (int32_t pid : node.pages) {
        pages_[static_cast<std::size_t>(pid)].radix_node = k_invalid_node;
        --cached_unpinned_page_count_;
        retire_page_locked(pid);
    }
    ++evictions_;
    free_node_locked(node_id);
    schedule_evict_if_eligible_locked(parent_id);
}

void KvPool::trim_leaf_tail_locked(int32_t node_id, int32_t trim_pages,
                                   std::vector<KvEvictedCheckpoint>* out_evicted) {
    RadixNode& node = nodes_[static_cast<std::size_t>(node_id)];
    const int32_t cur_pages = static_cast<int32_t>(node.pages.size());
    require_logic(trim_pages > 0 && trim_pages < cur_pages, "KvPool: invalid trim_pages");
    const int32_t keep_pages = cur_pages - trim_pages;
    release_checkpoints_for_node_locked(node_id, out_evicted);

    for (int32_t i = keep_pages; i < cur_pages; ++i) {
        const int32_t pid = node.pages[static_cast<std::size_t>(i)];
        pages_[static_cast<std::size_t>(pid)].radix_node = k_invalid_node;
        --cached_unpinned_page_count_;
        retire_page_locked(pid);
    }
    node.pages.resize(static_cast<std::size_t>(keep_pages));
    node.tokens.resize(static_cast<std::size_t>(keep_pages) *
                       static_cast<std::size_t>(cfg_.page_tokens));
    node.page_chain_hashes.resize(static_cast<std::size_t>(keep_pages));
    if (node.has_any_image) {
        node.page_has_image.resize(static_cast<std::size_t>(keep_pages));
        node.page_image_digests.resize(static_cast<std::size_t>(keep_pages));
        compact_node_images(node);
    }
    ++evictions_;
    node.is_in_evict_queue = false;
    schedule_evict_if_eligible_locked(node_id);
}

int KvPool::evict_pages_locked(int need_pages, int32_t protected_ckpt, KvEvictMode evict_policy,
                               std::vector<KvEvictedCheckpoint>* out_evicted,
                               int32_t extra_protected_node) {
    if (need_pages <= 0 || evict_policy == KvEvictMode::none) return 0;
    int reclaimed = 0;
    const int32_t protected_node =
        (protected_ckpt >= 0 && protected_ckpt < cfg_.checkpoint_slots &&
         checkpoints_[static_cast<std::size_t>(protected_ckpt)].is_live())
            ? checkpoints_[static_cast<std::size_t>(protected_ckpt)].owner_radix_node
            : k_invalid_node;
    std::vector<EvictEntry> deferred;
    std::vector<EvictEntry> pinned_deferred;
    const auto drain_heap = [&](bool skip_active_pinned) {
        while (reclaimed < need_pages && !evict_heap_.empty()) {
            const EvictEntry top = evict_heap_.top();
            evict_heap_.pop();
            if (top.node_id <= 0 || top.node_id >= static_cast<int32_t>(nodes_.size())) continue;
            RadixNode& node = nodes_[static_cast<std::size_t>(top.node_id)];
            if (!node.is_alive || node.child_count > 0 || node.self_pin_count > 0 ||
                node.ckpt_pin_count > 0) {
                node.is_in_evict_queue = false;
                continue;
            }
            if (top.tick != node.last_used_tick) {
                evict_heap_.push(EvictEntry{node.last_used_tick, top.node_id});
                continue;
            }
            if ((protected_node > 0 && top.node_id == protected_node) ||
                (extra_protected_node > 0 && top.node_id == extra_protected_node)) {
                deferred.push_back(top);
                continue;
            }
            if (skip_active_pinned && node_has_active_pinned_checkpoint_locked(top.node_id)) {
                pinned_deferred.push_back(top);
                continue;
            }
            const int remaining = need_pages - reclaimed;
            const int node_pages = static_cast<int>(node.pages.size());
            const int pool_before = free_page_count_ + retiring_page_count_;
            if (cfg_.branch_mode == nn::BranchMode::any_page && remaining < node_pages) {
                trim_leaf_tail_locked(top.node_id, remaining, out_evicted);
            } else {
                evict_leaf_node_locked(top.node_id, out_evicted);
            }
            reclaimed += (free_page_count_ + retiring_page_count_) - pool_before;
        }
    };

    const auto run_pass = [&](bool skip_active_pinned) {
        while (reclaimed < need_pages) {
            drain_heap(skip_active_pinned);
            if (reclaimed >= need_pages) break;
            const int freed =
                kv::is_sealed(cfg_.kv_format)
                    ? evict_one_seal_checkpoint_locked(protected_ckpt, skip_active_pinned,
                                                       out_evicted)
                    : evict_one_checkpoint_leaf_locked(need_pages - reclaimed, protected_ckpt,
                                                       skip_active_pinned, out_evicted,
                                                       extra_protected_node);
            if (freed <= 0) break;
            reclaimed += freed;
        }
    };

    run_pass(true);
    if (reclaimed < need_pages && evict_policy == KvEvictMode::all) {
        for (const EvictEntry& entry : pinned_deferred) evict_heap_.push(entry);
        pinned_deferred.clear();
        run_pass(false);
    }
    for (const EvictEntry& entry : pinned_deferred) evict_heap_.push(entry);
    for (const EvictEntry& entry : deferred) evict_heap_.push(entry);
    return reclaimed;
}

void KvPool::rebuild_free_heap_locked() {
    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> rebuilt;
    int count = 0;
    for (int32_t p = 0; p < mapped_pages_; ++p) {
        if (pages_[static_cast<std::size_t>(p)].state == PageState::free) {
            rebuilt.push(p);
            ++count;
        }
    }
    free_pages_ = std::move(rebuilt);
    free_page_count_ = count;
}

PrefixMatch KvPool::match_prefix(std::span<const int32_t> prompt,
                                   std::span<const tier::ImageDigest> images, uint64_t tenant_ns) {
    std::lock_guard lock(mu_);
    ++prefix_queries_;
    prefix_query_tokens_ += static_cast<uint64_t>(prompt.size());
    if (cfg_.isolation == tier::CacheIsolation::off || prompt.size() <= 1) return {};

    const uint64_t eff_tenant = effective_tenant(tenant_ns);
    const int32_t max_match_tokens =
        align_down_tokens(static_cast<int32_t>(prompt.size() - 1), cfg_.min_prefix_align_tokens);
    if (max_match_tokens <= 0) return {};
    const int32_t max_match_pages = max_match_tokens / cfg_.page_tokens;

    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t matched_pages = 0;
    std::vector<int32_t> path_pages;
    std::vector<int32_t> path_nodes;
    std::vector<int32_t> path_node_end_pages;
    int32_t best_pages = 0;
    int32_t best_ckpt_slot = -1;
    int32_t best_seal_ckpt = -1;
    uint64_t best_tier_id = 0;

    while (matched_pages < max_match_pages) {
        const int32_t tok_off = matched_pages * cfg_.page_tokens;
        const int32_t child_id =
            find_child_at_page_locked(cur, cur_hash, eff_tenant, tok_off, prompt, images);
        if (child_id == k_invalid_node) break;

        const RadixNode& child = nodes_[static_cast<std::size_t>(child_id)];
        const int32_t child_pages = static_cast<int32_t>(child.pages.size());
        const int32_t edge_matched = match_edge_pages_locked(
            child, tok_off, std::min(child_pages, max_match_pages - matched_pages), prompt, images);
        path_pages.insert(path_pages.end(), child.pages.begin(),
                          child.pages.begin() + static_cast<std::ptrdiff_t>(edge_matched));
        matched_pages += edge_matched;
        path_nodes.push_back(child_id);
        path_node_end_pages.push_back(matched_pages);

        const bool full_edge = (edge_matched == child_pages);
        if (cfg_.branch_mode == nn::BranchMode::any_page) {
            const int32_t aligned = align_down_pages(matched_pages);
            if (aligned > best_pages) {
                best_pages = aligned;
                best_ckpt_slot = -1;
                best_tier_id = 0;
            }
        } else if (full_edge &&
                   ((matched_pages * cfg_.page_tokens) % cfg_.min_prefix_align_tokens) == 0 &&
                   child.direct_ckpt_slot >= 0 &&
                   checkpoints_[static_cast<std::size_t>(child.direct_ckpt_slot)].is_restorable()) {
            best_pages = matched_pages;
            best_ckpt_slot = child.direct_ckpt_slot;
            best_tier_id = 0;
        }
        if (!full_edge) break;
        cur = child_id;
        cur_hash = child.page_chain_hashes.back();
    }
    if (kv::is_sealed(cfg_.kv_format) && cfg_.checkpoint_slots > 0) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_restorable() || ckpt.tenant_ns != eff_tenant) continue;
            const int32_t ckpt_tokens = static_cast<int32_t>(ckpt.tokens.size());
            const int32_t ckpt_pages = ckpt_tokens / cfg_.page_tokens;
            const bool beats_best =
                (ckpt_pages > best_pages) || (ckpt_pages == best_pages && best_ckpt_slot < 0);
            if (ckpt_tokens > max_match_tokens || !beats_best) continue;
            if ((ckpt_tokens % cfg_.min_prefix_align_tokens) != 0) continue;
            if (ckpt.sealed_pages > 0 &&
                (ckpt.owner_radix_node <= 0 ||
                 !nodes_[static_cast<std::size_t>(ckpt.owner_radix_node)].is_alive)) {
                continue;
            }
            if (!std::equal(ckpt.tokens.begin(), ckpt.tokens.end(), prompt.begin())) continue;
            if (!images_match_prefix(ckpt_tokens, ckpt.images, images)) continue;
            best_pages = ckpt_pages;
            best_ckpt_slot = c;
            best_seal_ckpt = c;
            best_tier_id = 0;
        }
    }
    const auto [tier_pages, tier_handle] = tier_index_.match_prefix(
        prompt, images, eff_tenant, max_match_pages, cfg_.page_tokens,
        cfg_.min_prefix_align_tokens);
    if (best_pages <= 0) {
        if (tier_handle.valid() && tier_pages > 0) {
            const int reused_tokens = tier_pages * cfg_.page_tokens;
            prefix_hit_tokens_ += static_cast<uint64_t>(reused_tokens);
            return PrefixMatch{reused_tokens, -1, tier_handle.store_id, {}, {}};
        }
        return {};
    }

    if (tier_handle.valid() && tier_pages > best_pages) {
        const int reused_tokens = tier_pages * cfg_.page_tokens;
        prefix_hit_tokens_ += static_cast<uint64_t>(reused_tokens);
        return PrefixMatch{reused_tokens, -1, tier_handle.store_id, {}, {}};
    }

    const int reused_tokens = best_pages * cfg_.page_tokens;
    prefix_hit_tokens_ += static_cast<uint64_t>(reused_tokens);
    if (best_seal_ckpt >= 0) {
        CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(best_seal_ckpt)];
        const uint64_t tick = ++lru_clock_;
        ckpt.last_used_tick = tick;
        for (int32_t n = ckpt.owner_radix_node; n > 0;
             n = nodes_[static_cast<std::size_t>(n)].parent) {
            nodes_[static_cast<std::size_t>(n)].last_used_tick = tick;
        }
        std::vector<int32_t> sealed_pages =
            ckpt.owner_radix_node > 0 ? collect_path_pages_locked(ckpt.owner_radix_node)
                                      : std::vector<int32_t>{};
        return PrefixMatch{reused_tokens, best_seal_ckpt, 0, std::move(sealed_pages),
                             ckpt.tail_pages, page_epoch_};
    }
    if (cfg_.branch_mode == nn::BranchMode::checkpointed && best_ckpt_slot < 0 &&
        tier_handle.valid() && tier_pages == best_pages) {
        return PrefixMatch{reused_tokens, -1, tier_handle.store_id, {}, {}};
    }
    const uint64_t tick = ++lru_clock_;
    if (best_ckpt_slot >= 0) {
        checkpoints_[static_cast<std::size_t>(best_ckpt_slot)].last_used_tick = tick;
    }
    for (std::size_t i = 0; i < path_nodes.size(); ++i) {
        nodes_[static_cast<std::size_t>(path_nodes[i])].last_used_tick = tick;
        if (path_node_end_pages[i] >= best_pages) break;
    }
    path_pages.resize(static_cast<std::size_t>(best_pages));
    const uint64_t exact_tier_id =
        (tier_handle.valid() && tier_pages == best_pages) ? tier_handle.store_id : best_tier_id;
    return PrefixMatch{reused_tokens, best_ckpt_slot, exact_tier_id, std::move(path_pages), {},
                         page_epoch_};
}

bool KvPool::has_free_slot_locked() const noexcept { return active_slot_count_ < cfg_.max_slots; }

int32_t KvPool::alloc_slot_id_locked(int32_t preferred_slot_id) const noexcept {
    if (preferred_slot_id >= 0 && preferred_slot_id < cfg_.max_slots &&
        !slots_[static_cast<std::size_t>(preferred_slot_id)].is_active) {
        return preferred_slot_id;
    }
    for (int32_t i = 0; i < cfg_.max_slots; ++i) {
        if (!slots_[static_cast<std::size_t>(i)].is_active) return i;
    }
    return -1;
}

void KvPool::check_slot_active_locked(int32_t slot_id, const char* caller) const {
    if (slot_id < 0 || slot_id >= cfg_.max_slots ||
        !slots_[static_cast<std::size_t>(slot_id)].is_active) {
        throw std::invalid_argument(std::string("KvPool::") + caller +
                                    ": invalid or inactive slot_id");
    }
}

int32_t KvPool::admit_slot(uint64_t request_id, const PrefixMatch& match, int initial_extra_pages,
                           uint64_t tenant_ns, int32_t preferred_slot_id,
                           KvEvictMode evict_policy) {
    require_arg(initial_extra_pages >= 0, "KvPool::admit_slot: initial_extra_pages must be >= 0");
    std::unique_lock<std::mutex> lock(mu_);
    if (!has_free_slot_locked()) return -1;

    for (int32_t pid : match.page_ids) {
        if (pid < 0 || pid >= mapped_pages_) return -1;
        const PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
        if (ps.state != PageState::sealed_shared || ps.radix_node == k_invalid_node ||
            ps.epoch > match.match_epoch) {
            return -1;
        }
    }
    const int tail_copy_pages = static_cast<int>(match.checkpoint_tail_pages.size());
    const auto checkpoint_and_tail_valid = [&]() noexcept -> bool {
        if (match.checkpoint_slot >= 0) {
            if (match.checkpoint_slot >= cfg_.checkpoint_slots) return false;
            const CheckpointSlot& ckpt =
                checkpoints_[static_cast<std::size_t>(match.checkpoint_slot)];
            if (!ckpt.is_restorable() || ckpt.epoch > match.match_epoch) return false;
            if (ckpt.sealed_pages > 0 &&
                (ckpt.owner_radix_node <= 0 ||
                 ckpt.owner_radix_node >= static_cast<int32_t>(nodes_.size()) ||
                 !nodes_[static_cast<std::size_t>(ckpt.owner_radix_node)].is_alive)) {
                return false;
            }
        }
        if (tail_copy_pages > 0) {
            if (match.checkpoint_slot < 0) return false;
            for (int32_t pid : match.checkpoint_tail_pages) {
                if (pid < 0 || pid >= mapped_pages_) return false;
                const PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
                if (ps.state != PageState::active_private ||
                    ps.checkpoint_slot != match.checkpoint_slot || ps.epoch > match.match_epoch) {
                    return false;
                }
            }
        }
        return true;
    };
    if (!checkpoint_and_tail_valid()) return -1;

    const int total_extra_pages = tail_copy_pages + initial_extra_pages;
    for (int32_t pid : match.page_ids) pin_page_locked(pid);
    struct PinRollback {
        KvPool& pool;
        std::span<const int32_t> pids;
        bool committed = false;
        ~PinRollback() noexcept {
            if (!committed) {
                for (int32_t pid : pids) pool.unpin_page_locked(pid);
            }
        }
    } pin_rollback{*this, match.page_ids, false};

    if (!ensure_free_pages_locked(lock, total_extra_pages, match.checkpoint_slot, evict_policy)) {
        return -1;
    }
    if (!checkpoint_and_tail_valid()) return -1;

    const int32_t slot_id = alloc_slot_id_locked(preferred_slot_id);
    if (slot_id < 0) return -1;
    ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    slot.is_active = true;
    slot.request_id = request_id;
    slot.admit_order = ++admit_clock_;
    slot.tenant_ns = effective_tenant(tenant_ns);
    slot.sealed_pages = static_cast<int32_t>(match.page_ids.size());
    slot.pages.clear();
    slot.pages.reserve(match.page_ids.size() + static_cast<std::size_t>(total_extra_pages));
    slot.pages.insert(slot.pages.end(), match.page_ids.begin(), match.page_ids.end());
    for (int i = 0; i < total_extra_pages; ++i) slot.pages.push_back(pop_free_page_locked());
    ++active_slot_count_;
    pin_rollback.committed = true;
    return slot_id;
}

void KvPool::rebind_slot_request(int32_t slot_id, uint64_t request_id) {
    std::lock_guard lock(mu_);
    check_slot_active_locked(slot_id, "rebind_slot_request");
    ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    slot.request_id = request_id;
    slot.admit_order = ++admit_clock_;
}

bool KvPool::try_reserve_step(std::span<const KvStepReserveRequest> requests,
                              std::vector<KvStepAllocation>& out_allocs,
                              KvEvictMode evict_policy) {
    std::unique_lock<std::mutex> lock(mu_);
    int total_needed = 0;
    std::vector<std::pair<int32_t, uint64_t>> expected_orders;
    expected_orders.reserve(requests.size());
    for (const KvStepReserveRequest& r : requests) {
        require_arg(r.extra_pages >= 0, "KvPool::try_reserve_step: extra_pages must be >= 0");
        if (r.extra_pages == 0) continue;
        check_slot_active_locked(r.slot_id, "try_reserve_step");
        if (r.extra_pages > std::numeric_limits<int>::max() - total_needed) return false;
        total_needed += r.extra_pages;
        expected_orders.emplace_back(r.slot_id, slots_[static_cast<std::size_t>(r.slot_id)].admit_order);
    }
    if (total_needed == 0) {
        out_allocs.clear();
        return true;
    }
    if (!ensure_free_pages_locked(lock, total_needed, -1, evict_policy)) return false;
    for (const auto& [slot_id, order] : expected_orders) {
        const ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
        if (!slot.is_active || slot.admit_order != order) return false;
    }

    out_allocs.clear();
    out_allocs.reserve(static_cast<std::size_t>(total_needed));
    for (const KvStepReserveRequest& r : requests) {
        if (r.extra_pages == 0) continue;
        ActiveSlot& slot = slots_[static_cast<std::size_t>(r.slot_id)];
        for (int i = 0; i < r.extra_pages; ++i) {
            const int32_t logical_idx = static_cast<int32_t>(slot.pages.size());
            const int32_t pid = pop_free_page_locked();
            slot.pages.push_back(pid);
            out_allocs.push_back(KvStepAllocation{r.slot_id, logical_idx, pid});
        }
    }
    return true;
}

bool KvPool::reserve_slot_pages(int32_t slot_id, int32_t extra_pages,
                                std::vector<int32_t>& out_new_pages,
                                KvEvictMode evict_policy) {
    const KvStepReserveRequest req{slot_id, extra_pages};
    std::vector<KvStepAllocation> allocs;
    if (!try_reserve_step(std::span<const KvStepReserveRequest>(&req, 1), allocs, evict_policy)) {
        return false;
    }
    out_new_pages.clear();
    out_new_pages.reserve(allocs.size());
    for (const KvStepAllocation& a : allocs) out_new_pages.push_back(a.page_id);
    return true;
}

void KvPool::trim_tail_pages(int32_t slot_id, int32_t keep_pages) {
    std::lock_guard lock(mu_);
    check_slot_active_locked(slot_id, "trim_tail_pages");
    ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    const int32_t cur_pages = static_cast<int32_t>(slot.pages.size());
    require_arg(keep_pages >= slot.sealed_pages && keep_pages <= cur_pages,
                "KvPool::trim_tail_pages: keep_pages out of bounds");
    for (int32_t i = keep_pages; i < cur_pages; ++i) {
        unpin_page_locked(slot.pages[static_cast<std::size_t>(i)]);
    }
    slot.pages.resize(static_cast<std::size_t>(keep_pages));
}

CowPlan KvPool::cow_page(int32_t slot_id, int32_t logical_page_idx,
                             KvEvictMode evict_policy) {
    std::unique_lock<std::mutex> lock(mu_);
    check_slot_active_locked(slot_id, "cow_page");
    const uint64_t expected_admit_order = slots_[static_cast<std::size_t>(slot_id)].admit_order;
    const int32_t initial_page_count =
        static_cast<int32_t>(slots_[static_cast<std::size_t>(slot_id)].pages.size());
    if (logical_page_idx < 0 || logical_page_idx >= initial_page_count) {
        throw std::out_of_range("KvPool::cow_page: logical_page_idx out of bounds");
    }

    const auto collect_to_clone = [&]() {
        const ActiveSlot& s = slots_[static_cast<std::size_t>(slot_id)];
        const int32_t count = static_cast<int32_t>(s.pages.size());
        const int32_t end_idx = std::min(count, std::max(logical_page_idx + 1, s.sealed_pages));
        std::vector<int32_t> indices;
        indices.reserve(static_cast<std::size_t>(end_idx - logical_page_idx));
        for (int32_t idx = logical_page_idx; idx < end_idx; ++idx) {
            const int32_t pid = s.pages[static_cast<std::size_t>(idx)];
            const PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
            if (ps.refcount > 1 || ps.radix_node != k_invalid_node) {
                indices.push_back(idx);
            }
        }
        return indices;
    };

    std::vector<int32_t> to_clone = collect_to_clone();
    for (;;) {
        ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
        if (!slot.is_active || slot.admit_order != expected_admit_order ||
            logical_page_idx >= static_cast<int32_t>(slot.pages.size())) {
            return CowPlan{-1, -1, false, false, {}};
        }
        const int32_t first_old_pid = slot.pages[static_cast<std::size_t>(logical_page_idx)];
        if (to_clone.empty()) {
            slot.sealed_pages = std::min(slot.sealed_pages, logical_page_idx);
            return CowPlan{first_old_pid, first_old_pid, false, true, {}};
        }
        const int need = static_cast<int>(to_clone.size());
        if (free_page_count_ >= need) break;
        if (!ensure_free_pages_locked(lock, need, -1, evict_policy)) {
            const ActiveSlot& post = slots_[static_cast<std::size_t>(slot_id)];
            const int32_t pid_after =
                (post.is_active && post.admit_order == expected_admit_order &&
                 logical_page_idx < static_cast<int32_t>(post.pages.size()))
                    ? post.pages[static_cast<std::size_t>(logical_page_idx)]
                    : -1;
            return CowPlan{pid_after, -1, false, false, {}};
        }
        const ActiveSlot& post = slots_[static_cast<std::size_t>(slot_id)];
        if (!post.is_active || post.admit_order != expected_admit_order ||
            logical_page_idx >= static_cast<int32_t>(post.pages.size())) {
            return CowPlan{-1, -1, false, false, {}};
        }
        to_clone = collect_to_clone();
    }

    ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    CowPlan res{};
    res.is_copied = true;
    res.is_ok = true;
    res.copies.reserve(to_clone.size());
    for (int32_t idx : to_clone) {
        const int32_t old_pid = slot.pages[static_cast<std::size_t>(idx)];
        const int32_t new_pid = pop_free_page_locked();
        unpin_page_locked(old_pid);
        slot.pages[static_cast<std::size_t>(idx)] = new_pid;
        res.copies.push_back(CowCopy{old_pid, new_pid});
    }
    res.old_page_id = res.copies.front().old_page_id;
    res.new_page_id = res.copies.front().new_page_id;
    slot.sealed_pages = std::min(slot.sealed_pages, logical_page_idx);
    return res;
}

SealStats KvPool::seal_pages(int32_t slot_id, std::span<const int32_t> all_tokens,
                                std::span<const tier::ImageDigest> images, bool force_seal_tail) {
    std::lock_guard lock(mu_);
    check_slot_active_locked(slot_id, "seal_pages");
    if (cfg_.isolation == tier::CacheIsolation::off) return {};

    ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    int32_t sealable_tokens = static_cast<int32_t>(all_tokens.size());
    if (kv::is_sealed(cfg_.kv_format) && !force_seal_tail) {
        sealable_tokens = std::max(0, sealable_tokens - kv::k_seal_eff_tail_tokens);
    }
    const int32_t full_pages =
        std::min(sealable_tokens / cfg_.page_tokens, static_cast<int32_t>(slot.pages.size()));
    if (full_pages <= slot.sealed_pages) return {};

    const uint64_t eff_tenant = slot.tenant_ns;
    const uint64_t tick = ++lru_clock_;
    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t page_idx = 0;
    if (slot.sealed_pages > 0) {
        const int32_t last_pid = slot.pages[static_cast<std::size_t>(slot.sealed_pages - 1)];
        const int32_t nid = pages_[static_cast<std::size_t>(last_pid)].radix_node;
        if (nid > 0 && nid < static_cast<int32_t>(nodes_.size())) {
            const RadixNode& tail = nodes_[static_cast<std::size_t>(nid)];
            if (tail.is_alive && tail.tenant_ns == eff_tenant && !tail.pages.empty() &&
                tail.pages.back() == last_pid && !tail.page_chain_hashes.empty() &&
                node_depth_tokens_locked(nid) == slot.sealed_pages * cfg_.page_tokens) {
                cur = nid;
                cur_hash = tail.page_chain_hashes.back();
                page_idx = slot.sealed_pages;
                for (int32_t walk = nid; walk > 0;
                     walk = nodes_[static_cast<std::size_t>(walk)].parent) {
                    nodes_[static_cast<std::size_t>(walk)].last_used_tick = tick;
                }
            }
        }
    }
    int dedup_pages = 0;
    int newly_sealed = 0;

    while (page_idx < full_pages) {
        const int32_t tok_off = page_idx * cfg_.page_tokens;
        const int32_t child_id =
            find_child_at_page_locked(cur, cur_hash, eff_tenant, tok_off, all_tokens, images);
        if (child_id == k_invalid_node) break;

        RadixNode& child = nodes_[static_cast<std::size_t>(child_id)];
        child.last_used_tick = tick;
        const int32_t child_pages = static_cast<int32_t>(child.pages.size());
        const int32_t edge_matched = match_edge_pages_locked(
            child, tok_off, std::min(child_pages, full_pages - page_idx), all_tokens, images);
        for (int32_t k = 0; k < edge_matched; ++k) {
            const int32_t logical_i = page_idx + k;
            const int32_t existing_pid = child.pages[static_cast<std::size_t>(k)];
            const int32_t cur_pid = slot.pages[static_cast<std::size_t>(logical_i)];
            if (cur_pid != existing_pid) {
                pin_page_locked(existing_pid);
                unpin_page_locked(cur_pid);
                slot.pages[static_cast<std::size_t>(logical_i)] = existing_pid;
                ++dedup_pages;
            }
        }
        page_idx += edge_matched;
        if (edge_matched < child_pages) {
            cur = split_node_locked(child_id, edge_matched);
            cur_hash = nodes_[static_cast<std::size_t>(cur)].page_chain_hashes.back();
            break;
        }
        cur = child_id;
        cur_hash = child.page_chain_hashes.back();
    }

    if (page_idx < full_pages) {
        const int32_t count = full_pages - page_idx;
        for (int32_t k = 0; k < count; ++k) {
            const int32_t pid = slot.pages[static_cast<std::size_t>(page_idx + k)];
            require_logic(pages_[static_cast<std::size_t>(pid)].radix_node == k_invalid_node,
                          "KvPool::seal_pages: cannot re-seal page in radix tree");
        }
        const int32_t new_node_id = alloc_node_locked();
        RadixNode& node = nodes_[static_cast<std::size_t>(new_node_id)];
        node.tenant_ns = eff_tenant;
        node.last_used_tick = tick;
        node.pages.reserve(static_cast<std::size_t>(count));
        node.tokens.assign(
            all_tokens.begin() + static_cast<std::ptrdiff_t>(page_idx * cfg_.page_tokens),
            all_tokens.begin() + static_cast<std::ptrdiff_t>(full_pages * cfg_.page_tokens));
        node.page_chain_hashes.reserve(static_cast<std::size_t>(count));

        bool any_img = false;
        std::vector<uint8_t> img_flags(static_cast<std::size_t>(count), 0);
        std::vector<std::array<uint64_t, 4>> img_digests(static_cast<std::size_t>(count));
        uint64_t running_hash = cur_hash;
        for (int32_t k = 0; k < count; ++k) {
            const int32_t tok_off = (page_idx + k) * cfg_.page_tokens;
            bool p_has_img = false;
            const auto p_digest =
                compute_page_image_digest(tok_off, cfg_.page_tokens, images, p_has_img);
            if (p_has_img) {
                any_img = true;
                img_flags[static_cast<std::size_t>(k)] = 1;
                img_digests[static_cast<std::size_t>(k)] = p_digest;
            }
            const std::span<const int32_t> p_toks = all_tokens.subspan(
                static_cast<std::size_t>(tok_off), static_cast<std::size_t>(cfg_.page_tokens));
            running_hash =
                kv_page_chain_hash(running_hash, eff_tenant, p_has_img, p_digest, p_toks);
            node.page_chain_hashes.push_back(running_hash);

            const int32_t pid = slot.pages[static_cast<std::size_t>(page_idx + k)];
            node.pages.push_back(pid);
            PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
            ps.state = PageState::sealed_shared;
            ps.radix_node = new_node_id;
            ps.epoch = ++page_epoch_;
            node.self_pin_count += ps.refcount;
        }
        if (any_img) {
            node.has_any_image = true;
            node.page_has_image = std::move(img_flags);
            node.page_image_digests = std::move(img_digests);
        }
        link_child_locked(cur, new_node_id);
        newly_sealed = count;
    }
    slot.sealed_pages = full_pages;
    return SealStats{newly_sealed, dedup_pages};
}

int32_t KvPool::find_or_split_node_at_prefix_locked(std::span<const int32_t> prefix_tokens,
                                                    std::span<const tier::ImageDigest> images,
                                                    uint64_t tenant_ns) {
    if (prefix_tokens.empty() || (static_cast<int32_t>(prefix_tokens.size()) % cfg_.page_tokens) != 0) {
        return k_invalid_node;
    }
    const int32_t total_pages = static_cast<int32_t>(prefix_tokens.size()) / cfg_.page_tokens;
    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t page_idx = 0;
    while (page_idx < total_pages) {
        const int32_t tok_off = page_idx * cfg_.page_tokens;
        const int32_t child_id =
            find_child_at_page_locked(cur, cur_hash, tenant_ns, tok_off, prefix_tokens, images);
        if (child_id == k_invalid_node) return k_invalid_node;
        const RadixNode& child = nodes_[static_cast<std::size_t>(child_id)];
        const int32_t child_pages = static_cast<int32_t>(child.pages.size());
        const int32_t need = std::min(child_pages, total_pages - page_idx);
        if (match_edge_pages_locked(child, tok_off, need, prefix_tokens, images) < need) {
            return k_invalid_node;
        }
        page_idx += need;
        if (need < child_pages) return split_node_locked(child_id, need);
        cur = child_id;
        cur_hash = child.page_chain_hashes.back();
    }
    return cur;
}

std::vector<int32_t> KvPool::collect_path_pages_locked(int32_t node_id) const {
    std::vector<int32_t> chain;
    for (int32_t n = node_id; n > 0; n = nodes_[static_cast<std::size_t>(n)].parent) chain.push_back(n);
    std::vector<int32_t> pages;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const RadixNode& node = nodes_[static_cast<std::size_t>(*it)];
        pages.insert(pages.end(), node.pages.begin(), node.pages.end());
    }
    return pages;
}

bool KvPool::is_checkpoint_pinned_by_active_slot_locked(int32_t ckpt_slot) const noexcept {
    if (ckpt_slot < 0) return false;
    for (const ActiveSlot& s : slots_) {
        if (s.is_active && s.prompt_end_ckpt_slot == ckpt_slot) return true;
    }
    return false;
}

bool KvPool::is_checkpoint_in_use_locked(int32_t ckpt_slot) const noexcept {
    if (ckpt_slot < 0 || ckpt_slot >= cfg_.checkpoint_slots) return false;
    if (is_checkpoint_pinned_by_active_slot_locked(ckpt_slot)) return true;
    const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(ckpt_slot)];
    if (!ckpt.is_live() || ckpt.owner_radix_node <= 0 || ckpt.sealed_pages <= 0) return false;
    const std::size_t last = static_cast<std::size_t>(ckpt.sealed_pages - 1);
    return std::any_of(slots_.begin(), slots_.end(), [&](const ActiveSlot& s) noexcept {
        return s.is_active && last < s.pages.size() &&
               pages_[static_cast<std::size_t>(s.pages[last])].radix_node == ckpt.owner_radix_node;
    });
}

void KvPool::clear_prompt_end_pin_locked(int32_t ckpt_slot) noexcept {
    if (ckpt_slot < 0) return;
    for (ActiveSlot& s : slots_) {
        if (s.prompt_end_ckpt_slot == ckpt_slot) s.prompt_end_ckpt_slot = -1;
    }
}

CheckpointAttach KvPool::attach_seal_checkpoint_locked(
    std::unique_lock<std::mutex>& lock, int32_t slot_id, std::span<const int32_t> prefix_tokens,
    std::span<const tier::ImageDigest> images, bool is_intermediate, bool pin_as_prompt_end,
    KvEvictMode evict_policy, bool stage_only) {
    const int32_t prefix_len = static_cast<int32_t>(prefix_tokens.size());
    if (prefix_len <= 0 || (prefix_len % cfg_.page_tokens) != 0) return {};
    const int32_t total_pages = prefix_len / cfg_.page_tokens;
    const ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    const uint64_t expected_admit_order = slot.admit_order;
    if (static_cast<int32_t>(slot.pages.size()) < total_pages) return {};

    const int32_t sealable_tokens = std::max(0, prefix_len - kv::k_seal_eff_tail_tokens);
    const int32_t sealed_pages = sealable_tokens / cfg_.page_tokens;
    const int32_t tail_count = total_pages - sealed_pages;
    if (tail_count <= 0) return {};

    int32_t sealed_node_id = 0;
    if (sealed_pages > 0) {
        const std::span<const int32_t> sealed_prefix =
            prefix_tokens.subspan(0, static_cast<std::size_t>(sealed_pages * cfg_.page_tokens));
        sealed_node_id = find_or_split_node_at_prefix_locked(sealed_prefix, images, slot.tenant_ns);
        if (sealed_node_id <= 0) return {};
    }

    for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
        CheckpointSlot& existing = checkpoints_[static_cast<std::size_t>(c)];
        if (!existing.is_restorable() || existing.tenant_ns != slot.tenant_ns) continue;
        if (static_cast<int32_t>(existing.tokens.size()) != prefix_len) continue;
        if (!std::equal(existing.tokens.begin(), existing.tokens.end(), prefix_tokens.begin())) {
            continue;
        }
        if (!images_match_prefix(prefix_len, existing.images, images)) continue;
        existing.last_used_tick = ++lru_clock_;
        existing.is_intermediate = existing.is_intermediate && is_intermediate;
        if (pin_as_prompt_end && !is_intermediate) {
            slots_[static_cast<std::size_t>(slot_id)].prompt_end_ckpt_slot = c;
        }
        return CheckpointAttach{c, false, std::nullopt, {}, {}, {}};
    }

    struct NodeCkptPin {
        KvPool& pool;
        int32_t node_id = k_invalid_node;
        bool transferred = false;
        explicit NodeCkptPin(KvPool& p, int32_t nid) noexcept : pool(p), node_id(nid) {
            if (node_id > 0) ++pool.nodes_[static_cast<std::size_t>(node_id)].ckpt_pin_count;
        }
        ~NodeCkptPin() noexcept {
            if (!transferred && node_id > 0 &&
                node_id < static_cast<int32_t>(pool.nodes_.size()) &&
                pool.nodes_[static_cast<std::size_t>(node_id)].is_alive) {
                --pool.nodes_[static_cast<std::size_t>(node_id)].ckpt_pin_count;
                pool.schedule_evict_if_eligible_locked(node_id);
            }
        }
    } sealed_node_pin{*this, sealed_node_id};

    int32_t victim_ckpt = -1;
    int32_t victim_tail_pages = 0;
    if (free_checkpoint_slots_.empty()) {
        std::vector<CheckpointVictimCandidate> candidates;
        candidates.reserve(static_cast<std::size_t>(cfg_.checkpoint_slots));
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& owner = checkpoints_[static_cast<std::size_t>(c)];
            if (!owner.is_restorable()) continue;
            const int32_t owner_len = static_cast<int32_t>(owner.tokens.size());
            const bool is_ancestor =
                owner.tenant_ns == slot.tenant_ns && owner_len < prefix_len &&
                std::equal(owner.tokens.begin(), owner.tokens.end(), prefix_tokens.begin()) &&
                images_match_prefix(owner_len, owner.images, images);
            candidates.push_back(CheckpointVictimCandidate{
                .ckpt_slot = c,
                .tenant_ns = owner.tenant_ns,
                .last_used_tick = owner.last_used_tick,
                .tokens = owner_len,
                .is_intermediate = owner.is_intermediate,
                .is_ancestor = is_ancestor,
                .is_slot_prompt_end = is_checkpoint_pinned_by_active_slot_locked(c) ||
                                      (!is_ancestor && is_checkpoint_in_use_locked(c)),
            });
        }
        mark_redundant_candidates(candidates, 4 * cfg_.page_tokens, [&](std::size_t i, std::size_t j) {
            const CheckpointSlot& ci =
                checkpoints_[static_cast<std::size_t>(candidates[i].ckpt_slot)];
            const CheckpointSlot& cj =
                checkpoints_[static_cast<std::size_t>(candidates[j].ckpt_slot)];
            const int32_t min_len = std::min(candidates[i].tokens, candidates[j].tokens);
            const auto mi = std::mismatch(
                ci.tokens.begin(), ci.tokens.begin() + static_cast<std::ptrdiff_t>(min_len),
                cj.tokens.begin()).first;
            const int32_t lcp = static_cast<int32_t>(mi - ci.tokens.begin());
            return (lcp > 0 && images_match_prefix(lcp, ci.images, cj.images)) ? lcp : 0;
        });
        victim_ckpt = select_checkpoint_victim(candidates, prefix_len);
        if (victim_ckpt < 0) return {};
        victim_tail_pages = static_cast<int32_t>(
            checkpoints_[static_cast<std::size_t>(victim_ckpt)].tail_pages.size());
    }

    CheckpointAttach res{};
    if (free_page_count_ + victim_tail_pages < tail_count) {
        (void)ensure_free_pages_locked(lock, tail_count - victim_tail_pages, victim_ckpt,
                                       evict_policy, &res.extra_evicted, sealed_node_id);
    }
    if (!slots_[static_cast<std::size_t>(slot_id)].is_active ||
        slots_[static_cast<std::size_t>(slot_id)].admit_order != expected_admit_order ||
        static_cast<int32_t>(slots_[static_cast<std::size_t>(slot_id)].pages.size()) < total_pages) {
        return res;
    }
    if (sealed_node_id > 0 &&
        (sealed_node_id >= static_cast<int32_t>(nodes_.size()) ||
         !nodes_[static_cast<std::size_t>(sealed_node_id)].is_alive)) {
        return res;
    }
    const int32_t live_victim_pages =
        (victim_ckpt >= 0 && checkpoints_[static_cast<std::size_t>(victim_ckpt)].is_live())
            ? static_cast<int32_t>(
                  checkpoints_[static_cast<std::size_t>(victim_ckpt)].tail_pages.size())
            : 0;
    if (free_page_count_ + live_victim_pages < tail_count) return res;

    int32_t ckpt_id = -1;
    if (!free_checkpoint_slots_.empty() && free_page_count_ >= tail_count) {
        ckpt_id = free_checkpoint_slots_.back();
        free_checkpoint_slots_.pop_back();
    } else if (victim_ckpt >= 0 && checkpoints_[static_cast<std::size_t>(victim_ckpt)].is_live()) {
        CheckpointSlot& victim = checkpoints_[static_cast<std::size_t>(victim_ckpt)];
        std::vector<int32_t> evicted_pages =
            victim.owner_radix_node > 0 ? collect_path_pages_locked(victim.owner_radix_node)
                                        : std::vector<int32_t>{};
        evicted_pages.insert(evicted_pages.end(), victim.tail_pages.begin(),
                             victim.tail_pages.end());
        res.evicted = KvEvictedCheckpoint{victim_ckpt,
                                          victim.tenant_ns,
                                          static_cast<int>(victim.tokens.size()),
                                          victim.is_intermediate,
                                          std::move(evicted_pages),
                                          victim.tokens,
                                          victim.images};
        release_checkpoint_slot_locked(victim_ckpt);
        if (!free_checkpoint_slots_.empty() && free_checkpoint_slots_.back() == victim_ckpt) {
            free_checkpoint_slots_.pop_back();
        } else {
            auto it = std::find(free_checkpoint_slots_.begin(), free_checkpoint_slots_.end(),
                                victim_ckpt);
            if (it != free_checkpoint_slots_.end()) free_checkpoint_slots_.erase(it);
        }
        if (!ensure_free_pages_locked(lock, tail_count, -1, KvEvictMode::none)) {
            free_checkpoint_slots_.push_back(victim_ckpt);
            return res;
        }
        if (!slots_[static_cast<std::size_t>(slot_id)].is_active ||
            slots_[static_cast<std::size_t>(slot_id)].admit_order != expected_admit_order ||
            static_cast<int32_t>(slots_[static_cast<std::size_t>(slot_id)].pages.size()) <
                total_pages) {
            free_checkpoint_slots_.push_back(victim_ckpt);
            return res;
        }
        ckpt_id = victim_ckpt;
    } else {
        return res;
    }

    CheckpointSlot& target = checkpoints_[static_cast<std::size_t>(ckpt_id)];
    target = CheckpointSlot{};
    target.state = stage_only ? tier::BlockState::staging : tier::BlockState::resident_l1;
    target.epoch = ++page_epoch_;
    target.is_intermediate = is_intermediate;
    target.tenant_ns = slot.tenant_ns;
    target.last_used_tick = ++lru_clock_;
    target.owner_radix_node = sealed_node_id;
    target.sealed_pages = sealed_pages;
    target.tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
    for (const tier::ImageDigest& img : images) {
        if (img.start_token < prefix_len) target.images.push_back(img);
    }
    target.tail_pages.reserve(static_cast<std::size_t>(tail_count));
    res.tail_src_pages.reserve(static_cast<std::size_t>(tail_count));
    res.tail_dst_pages.reserve(static_cast<std::size_t>(tail_count));
    for (int32_t k = 0; k < tail_count; ++k) {
        const int32_t dst_pid = pop_free_checkpoint_page_locked(ckpt_id, stage_only);
        target.tail_pages.push_back(dst_pid);
        res.tail_src_pages.push_back(slot.pages[static_cast<std::size_t>(sealed_pages + k)]);
        res.tail_dst_pages.push_back(dst_pid);
    }
    sealed_node_pin.transferred = true;

    if (pin_as_prompt_end && !is_intermediate) {
        slots_[static_cast<std::size_t>(slot_id)].prompt_end_ckpt_slot = ckpt_id;
    }
    res.checkpoint_slot = ckpt_id;
    res.is_newly_attached = true;
    return res;
}

CheckpointAttach KvPool::attach_checkpoint(int32_t slot_id,
                                             std::span<const int32_t> prefix_tokens,
                                             std::span<const tier::ImageDigest> images,
                                             bool is_intermediate, bool pin_as_prompt_end,
                                             KvEvictMode evict_policy, bool stage_only) {
    std::unique_lock<std::mutex> lock(mu_);
    check_slot_active_locked(slot_id, "attach_checkpoint");
    if (cfg_.isolation == tier::CacheIsolation::off || cfg_.checkpoint_slots == 0) return {};
    if (kv::is_sealed(cfg_.kv_format)) {
        return attach_seal_checkpoint_locked(lock, slot_id, prefix_tokens, images, is_intermediate,
                                             pin_as_prompt_end, evict_policy, stage_only);
    }
    const ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    const int32_t target_id =
        find_or_split_node_at_prefix_locked(prefix_tokens, images, slot.tenant_ns);
    if (target_id <= 0) return {};

    RadixNode& target = nodes_[static_cast<std::size_t>(target_id)];
    target.last_used_tick = ++lru_clock_;
    if (target.direct_ckpt_slot >= 0) {
        CheckpointSlot& existing = checkpoints_[static_cast<std::size_t>(target.direct_ckpt_slot)];
        existing.last_used_tick = target.last_used_tick;
        existing.is_intermediate = existing.is_intermediate && is_intermediate;
        if (pin_as_prompt_end && !is_intermediate) {
            slots_[static_cast<std::size_t>(slot_id)].prompt_end_ckpt_slot =
                target.direct_ckpt_slot;
        }
        return CheckpointAttach{target.direct_ckpt_slot, false, std::nullopt, {}, {}, {}};
    }

    CheckpointAttach res{};
    int32_t ckpt_id = -1;
    if (!free_checkpoint_slots_.empty()) {
        ckpt_id = free_checkpoint_slots_.back();
        free_checkpoint_slots_.pop_back();
    } else {
        std::vector<CheckpointVictimCandidate> candidates;
        std::vector<int32_t> candidate_nodes;
        candidates.reserve(static_cast<std::size_t>(cfg_.checkpoint_slots));
        candidate_nodes.reserve(static_cast<std::size_t>(cfg_.checkpoint_slots));
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_restorable() || ckpt.owner_radix_node <= 0) continue;
            const int32_t owner_id = ckpt.owner_radix_node;
            const RadixNode& owner = nodes_[static_cast<std::size_t>(owner_id)];
            candidates.push_back(CheckpointVictimCandidate{
                .ckpt_slot = c,
                .tenant_ns = owner.tenant_ns,
                .last_used_tick = owner.last_used_tick,
                .tokens = node_depth_tokens_locked(owner_id),
                .is_intermediate = ckpt.is_intermediate,
                .is_ancestor = is_strict_ancestor_node_locked(owner_id, target_id),
                .is_slot_prompt_end = is_checkpoint_pinned_by_active_slot_locked(c),
            });
            candidate_nodes.push_back(owner_id);
        }
        mark_redundant_candidates(candidates, 4 * cfg_.page_tokens, [&](std::size_t i, std::size_t j) {
            return node_lca_depth_tokens_locked(candidate_nodes[i], candidate_nodes[j]);
        });
        const int32_t victim_ckpt =
            select_checkpoint_victim(candidates, static_cast<int32_t>(prefix_tokens.size()));
        if (victim_ckpt < 0) return {};

        CheckpointSlot& victim = checkpoints_[static_cast<std::size_t>(victim_ckpt)];
        const int32_t owner_id = victim.owner_radix_node;
        std::vector<int32_t> evicted_pages = collect_path_pages_locked(owner_id);
        std::vector<int32_t> evicted_tokens = collect_path_tokens_locked(owner_id);
        res.evicted = KvEvictedCheckpoint{victim_ckpt,
                                          victim.tenant_ns,
                                          static_cast<int>(evicted_pages.size()) * cfg_.page_tokens,
                                          victim.is_intermediate,
                                          std::move(evicted_pages),
                                          std::move(evicted_tokens),
                                          victim.images};
        release_checkpoint_slot_locked(victim_ckpt);
        if (!free_checkpoint_slots_.empty() && free_checkpoint_slots_.back() == victim_ckpt) {
            free_checkpoint_slots_.pop_back();
        } else {
            auto it = std::find(free_checkpoint_slots_.begin(), free_checkpoint_slots_.end(),
                                victim_ckpt);
            if (it != free_checkpoint_slots_.end()) free_checkpoint_slots_.erase(it);
        }
        ckpt_id = victim_ckpt;
    }

    CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(ckpt_id)];
    ckpt = CheckpointSlot{};
    ckpt.state = stage_only ? tier::BlockState::staging : tier::BlockState::resident_l1;
    ckpt.epoch = ++page_epoch_;
    ckpt.tenant_ns = target.tenant_ns;
    ckpt.last_used_tick = target.last_used_tick;
    ckpt.owner_radix_node = target_id;
    ckpt.sealed_pages = static_cast<int32_t>(prefix_tokens.size()) / cfg_.page_tokens;
    ckpt.is_intermediate = is_intermediate;
    ckpt.tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
    const int32_t prefix_len = static_cast<int32_t>(prefix_tokens.size());
    for (const tier::ImageDigest& img : images) {
        if (img.start_token < prefix_len) ckpt.images.push_back(img);
    }
    target.direct_ckpt_slot = ckpt_id;
    ++target.ckpt_pin_count;
    if (pin_as_prompt_end && !is_intermediate) {
        slots_[static_cast<std::size_t>(slot_id)].prompt_end_ckpt_slot = ckpt_id;
    }
    res.checkpoint_slot = ckpt_id;
    res.is_newly_attached = true;
    return res;
}

void KvPool::commit_checkpoint(int32_t checkpoint_slot) {
    std::lock_guard lock(mu_);
    require_arg(checkpoint_slot >= 0 && checkpoint_slot < cfg_.checkpoint_slots,
                "KvPool::commit_checkpoint: slot out of range");
    CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(checkpoint_slot)];
    if (ckpt.state == tier::BlockState::staging) {
        ckpt.state = tier::BlockState::resident_l1;
        ckpt.epoch = ++page_epoch_;
        for (int32_t pid : ckpt.tail_pages) {
            PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
            if (ps.state == PageState::staging) {
                ps.state = PageState::active_private;
            }
        }
    }
}

void KvPool::discard_checkpoint(int32_t checkpoint_slot) {
    std::lock_guard lock(mu_);
    require_arg(checkpoint_slot >= 0 && checkpoint_slot < cfg_.checkpoint_slots,
                "KvPool::discard_checkpoint: slot out of range");
    release_checkpoint_slot_locked(checkpoint_slot);
}

void KvPool::release_slot_locked(int32_t slot_id) {
    check_slot_active_locked(slot_id, "release_slot");
    ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    for (int32_t pid : slot.pages) unpin_page_locked(pid);
    slot = ActiveSlot{};
    --active_slot_count_;
    if (active_slot_count_ == 0) compact_nodes_if_quiescent_locked();
}

std::optional<KvPreemptedSlot> KvPool::preempt_slot(int32_t slot_id) {
    std::lock_guard lock(mu_);
    if (active_slot_count_ <= 1 || slot_id < 0 || slot_id >= cfg_.max_slots) return std::nullopt;
    const ActiveSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
    if (!slot.is_active) return std::nullopt;
    const uint64_t req_id = slot.request_id;
    const int reclaimed_before = free_page_count_ + retiring_page_count_;
    release_slot_locked(slot_id);
    ++preemptions_;
    return KvPreemptedSlot{slot_id, req_id,
                           (free_page_count_ + retiring_page_count_) - reclaimed_before};
}

void KvPool::release_slot(int32_t slot_id) {
    std::lock_guard lock(mu_);
    release_slot_locked(slot_id);
}

bool KvPool::release_admission(int32_t slot_id, uint64_t admit_order) {
    std::lock_guard lock(mu_);
    if (slot_id < 0 || slot_id >= cfg_.max_slots) return false;
    const auto& slot = slots_[static_cast<std::size_t>(slot_id)];
    if (!slot.is_active || slot.admit_order != admit_order) return false;
    release_slot_locked(slot_id);
    return true;
}

KvRestoreTarget KvPool::capture_restore(int32_t slot_id) const {
    std::lock_guard lock(mu_);
    check_slot_active_locked(slot_id, "capture_restore");
    const auto& slot = slots_[static_cast<std::size_t>(slot_id)];
    require_logic(!slot.pages.empty() && slot.sealed_pages == 0,
                  "KV restore requires private destination pages");
    return {slot_id, slot.request_id, slot.admit_order, page_epoch_, slot.pages};
}

bool KvPool::owns_restore(const KvRestoreTarget& target) const {
    std::lock_guard lock(mu_);
    if (target.slot_id < 0 || target.slot_id >= cfg_.max_slots) return false;
    const auto& slot = slots_[static_cast<std::size_t>(target.slot_id)];
    if (!slot.is_active || slot.request_id != target.request_id ||
        slot.admit_order != target.admit_order || slot.sealed_pages != 0 ||
        slot.pages.empty() || slot.pages != target.page_ids) return false;
    return std::ranges::all_of(slot.pages, [&](int32_t id) {
        const auto& page = pages_[static_cast<std::size_t>(id)];
        return page.epoch <= target.page_epoch && page.refcount == 1 &&
               page.radix_node == k_invalid_node && page.checkpoint_slot < 0;
    });
}

std::vector<int32_t> KvPool::slot_pages(int32_t slot_id) const {
    std::lock_guard lock(mu_);
    check_slot_active_locked(slot_id, "slot_pages");
    return slots_[static_cast<std::size_t>(slot_id)].pages;
}

std::vector<KvSlotSnapshot> KvPool::active_slot_snapshots() const {
    std::lock_guard lock(mu_);
    std::vector<KvSlotSnapshot> out;
    out.reserve(static_cast<std::size_t>(active_slot_count_));
    for (int32_t i = 0; i < cfg_.max_slots; ++i) {
        const ActiveSlot& s = slots_[static_cast<std::size_t>(i)];
        if (s.is_active) {
            out.push_back(
                KvSlotSnapshot{i, s.request_id, s.admit_order, static_cast<int32_t>(s.pages.size())});
        }
    }
    return out;
}

bool KvPool::is_slot_active(int32_t slot_id) const {
    std::lock_guard lock(mu_);
    return slot_id >= 0 && slot_id < cfg_.max_slots &&
           slots_[static_cast<std::size_t>(slot_id)].is_active;
}

int32_t KvPool::page_refcount(int32_t page_id) const {
    std::lock_guard lock(mu_);
    if (page_id < 0 || page_id >= cfg_.reserved_max_pages) {
        throw std::out_of_range("KvPool::page_refcount: page_id out of bounds");
    }
    return pages_[static_cast<std::size_t>(page_id)].refcount;
}

int KvPool::count_unpinned_pages(std::span<const int32_t> page_ids) const {
    std::lock_guard lock(mu_);
    int unpinned = 0;
    for (int32_t page_id : page_ids) {
        if (page_id >= 0 && page_id < mapped_pages_) {
            const PageSlot& ps = pages_[static_cast<std::size_t>(page_id)];
            if (ps.state != PageState::free && ps.refcount == 0) ++unpinned;
        }
    }
    return unpinned;
}

}  // namespace seppia::engine
