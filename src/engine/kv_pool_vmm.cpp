#include "engine/kv_pool.h"

#include "core/math.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace seppia {
namespace {

void require_logic(bool cond, const char* msg) {
    if (!cond) throw std::logic_error(msg);
}

void require_arg(bool cond, const char* msg) {
    if (!cond) throw std::invalid_argument(msg);
}

}  // namespace

int KvPool::grow_mapped(int new_mapped_pages) {
    std::lock_guard lock(mu_);
    require_arg(new_mapped_pages >= mapped_pages_ && new_mapped_pages <= cfg_.reserved_max_pages,
                "KvPool::grow_mapped: new_mapped_pages out of range");
    for (int32_t p = mapped_pages_; p < new_mapped_pages; ++p) {
        PageSlot& ps = pages_[static_cast<std::size_t>(p)];
        require_logic(ps.state == engine::PageState::Unmapped,
                      "KvPool::grow_mapped: page was not Unmapped");
        ps.state = engine::PageState::Free;
        free_pages_.push(p);
        ++free_page_count_;
    }
    mapped_pages_ = new_mapped_pages;
    return mapped_pages_;
}

void KvPool::clamp_reserved_max_pages(int new_reserved_max_pages) {
    std::lock_guard lock(mu_);
    if (new_reserved_max_pages >= cfg_.reserved_max_pages) return;
    require_arg(new_reserved_max_pages >= std::max(1, mapped_pages_),
                "KvPool::clamp_reserved_max_pages: new_reserved_max_pages below mapped_pages");
    cfg_.reserved_max_pages = new_reserved_max_pages;
    cfg_.grow_step_pages = std::min(cfg_.grow_step_pages, cfg_.reserved_max_pages);
    pages_.resize(static_cast<std::size_t>(cfg_.reserved_max_pages));
}

int KvPool::highest_live_page_id_locked() const noexcept {
    for (int32_t p = mapped_pages_ - 1; p >= 0; --p) {
        const engine::PageState st = pages_[static_cast<std::size_t>(p)].state;
        if (st != engine::PageState::Free && st != engine::PageState::Shrinking) return p;
    }
    return -1;
}

int KvPool::highest_live_page_id() const {
    std::lock_guard lock(mu_);
    return highest_live_page_id_locked();
}

bool KvPool::needs_eviction_park(int extra_pages, bool allow_active_pinned) const {
    std::lock_guard lock(mu_);
    const int reclaimable_free = free_page_count_ + retiring_page_count_;
    if (extra_pages <= reclaimable_free || cached_unpinned_page_count_ <= 0) return false;
    if (cfg_.branch_mode != models::BranchMode::checkpointed) return true;

    std::vector<uint8_t> ckpt_node(nodes_.size(), 0);
    auto mark_ancestors = [&](int32_t nid) noexcept {
        for (int32_t cur = nid; cur > 0 && !ckpt_node[static_cast<std::size_t>(cur)];
             cur = nodes_[static_cast<std::size_t>(cur)].parent) {
            ckpt_node[static_cast<std::size_t>(cur)] = 1;
        }
    };
    int ckpt_unpinned = 0;
    bool has_evictable_ckpt = true;
    if (kv::is_sealed(cfg_.kv_format)) {
        bool has_unpinned_ckpt = false;
        bool has_pinned_ckpt = false;
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_live()) continue;
            if (is_checkpoint_in_use_locked(c) || ckpt.state == tier::BlockState::staging) {
                has_pinned_ckpt = true;
            } else {
                has_unpinned_ckpt = true;
            }
            ckpt_unpinned += static_cast<int>(ckpt.tail_pages.size());
            mark_ancestors(ckpt.owner_radix_node);
        }
        has_evictable_ckpt = has_unpinned_ckpt || (allow_active_pinned && has_pinned_ckpt);
    } else {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (ckpt.is_live() && ckpt.owner_radix_node > 0) mark_ancestors(ckpt.owner_radix_node);
        }
    }
    for (std::size_t nid = 1; nid < nodes_.size(); ++nid) {
        if (nodes_[nid].is_alive && nodes_[nid].self_pin_count > 0) {
            mark_ancestors(static_cast<int32_t>(nid));
        }
    }
    for (std::size_t nid = 1; nid < nodes_.size(); ++nid) {
        if (!ckpt_node[nid] || !nodes_[nid].is_alive) continue;
        for (int32_t pid : nodes_[nid].pages) {
            if (pages_[static_cast<std::size_t>(pid)].refcount == 0) ++ckpt_unpinned;
        }
    }
    const int non_ckpt_evictable = std::max(0, cached_unpinned_page_count_ - ckpt_unpinned);
    return has_evictable_ckpt && (reclaimable_free + non_ckpt_evictable) < extra_pages;
}

int KvPool::evict_cached_above(int page_limit) {
    std::lock_guard lock(mu_);
    int evicted_pages = 0;
    if (kv::is_sealed(cfg_.kv_format)) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_restorable() || is_checkpoint_in_use_locked(c)) continue;
            bool has_high = false;
            for (int32_t pid : ckpt.tail_pages) {
                if (pid >= page_limit) {
                    has_high = true;
                    break;
                }
            }
            if (!has_high) continue;
            evicted_pages += static_cast<int>(ckpt.tail_pages.size());
            release_checkpoint_slot_locked(c);
            ++evictions_;
        }
    }
    const auto node_has_high = [&](int32_t nid) noexcept {
        for (int32_t pid : nodes_[static_cast<std::size_t>(nid)].pages) {
            if (pid >= page_limit) return true;
        }
        return false;
    };
    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (int32_t nid = 1; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
            const RadixNode& leaf = nodes_[static_cast<std::size_t>(nid)];
            if (!leaf.is_alive || leaf.child_count > 0 || leaf.self_pin_count > 0) continue;
            if (node_has_active_pinned_checkpoint_locked(nid)) continue;
            bool blocks = false;
            for (int32_t cur = nid; cur > 0; cur = nodes_[static_cast<std::size_t>(cur)].parent) {
                const RadixNode& cur_node = nodes_[static_cast<std::size_t>(cur)];
                if (cur_node.self_pin_count > 0 || node_has_active_pinned_checkpoint_locked(cur)) {
                    break;
                }
                if (node_has_high(cur)) {
                    blocks = true;
                    break;
                }
            }
            if (!blocks) continue;
            const int pool_before = free_page_count_ + retiring_page_count_;
            evict_leaf_node_locked(nid);
            evicted_pages += (free_page_count_ + retiring_page_count_) - pool_before;
            progressed = true;
        }
    }
    if (evicted_pages > 0) {
        compact_evict_heap_locked();
        compact_nodes_if_quiescent_locked();
    }
    return evicted_pages;
}

int KvPool::evict_unpinned_excluding(std::span<const int32_t> protected_pages) {
    std::lock_guard lock(mu_);
    std::vector<uint8_t> is_protected(static_cast<std::size_t>(std::max(0, mapped_pages_)), 0);
    for (int32_t pid : protected_pages) {
        if (pid >= 0 && pid < mapped_pages_) {
            is_protected[static_cast<std::size_t>(pid)] = 1;
        }
    }
    int evicted_pages = 0;
    if (kv::is_sealed(cfg_.kv_format)) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_restorable() || is_checkpoint_in_use_locked(c)) continue;
            bool overlaps = false;
            for (int32_t pid : ckpt.tail_pages) {
                if (pid >= 0 && pid < mapped_pages_ &&
                    is_protected[static_cast<std::size_t>(pid)]) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) continue;
            evicted_pages += static_cast<int>(ckpt.tail_pages.size());
            release_checkpoint_slot_locked(c);
            ++evictions_;
        }
    }
    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (int32_t nid = 1; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
            const RadixNode& leaf = nodes_[static_cast<std::size_t>(nid)];
            if (!leaf.is_alive || leaf.child_count > 0 || leaf.self_pin_count > 0 ||
                node_has_active_pinned_checkpoint_locked(nid)) {
                continue;
            }
            bool overlaps = false;
            for (int32_t pid : leaf.pages) {
                if (pid >= 0 && pid < mapped_pages_ &&
                    is_protected[static_cast<std::size_t>(pid)]) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) continue;
            const int pool_before = free_page_count_ + retiring_page_count_;
            evict_leaf_node_locked(nid);
            evicted_pages += (free_page_count_ + retiring_page_count_) - pool_before;
            progressed = true;
        }
    }
    if (evicted_pages > 0) {
        compact_evict_heap_locked();
        compact_nodes_if_quiescent_locked();
    }
    return evicted_pages;
}

int KvPool::begin_shrink_mapped(int desired_mapped_pages) {
    std::lock_guard lock(mu_);
    require_logic(shrinking_page_count_ == 0,
                  "KvPool::begin_shrink_mapped: nested shrink in progress");
    const int highest_live = highest_live_page_id_locked();
    const int raw_floor = highest_live >= 0 ? (highest_live + 1) : 0;
    const int actual = std::clamp(desired_mapped_pages, raw_floor, mapped_pages_);
    if (actual == mapped_pages_) return mapped_pages_;

    for (int32_t p = actual; p < mapped_pages_; ++p) {
        PageSlot& ps = pages_[static_cast<std::size_t>(p)];
        require_logic(ps.state == engine::PageState::Free && ps.refcount == 0 &&
                          ps.radix_node == k_invalid_node && ps.checkpoint_slot < 0,
                      "KvPool::begin_shrink_mapped: live page above shrink floor");
        ps.state = engine::PageState::Shrinking;
        ++shrinking_page_count_;
    }
    rebuild_free_heap_locked();
    return actual;
}

void KvPool::commit_shrink_mapped(int target_pages, int rt_after) {
    std::lock_guard lock(mu_);
    require_arg(rt_after >= target_pages && rt_after <= mapped_pages_,
                "KvPool::commit_shrink_mapped: rt_after out of range");
    for (int32_t p = target_pages; p < mapped_pages_; ++p) {
        PageSlot& ps = pages_[static_cast<std::size_t>(p)];
        if (ps.state != engine::PageState::Shrinking) continue;
        --shrinking_page_count_;
        ps.state = (p < rt_after) ? engine::PageState::Free : engine::PageState::Unmapped;
    }
    mapped_pages_ = rt_after;
    rebuild_free_heap_locked();
    compact_evict_heap_locked();
    compact_nodes_if_quiescent_locked();
}

void KvPool::rollback_shrink_mapped(int target_pages) {
    std::lock_guard lock(mu_);
    const int begin = std::clamp(target_pages, 0, mapped_pages_);
    for (int32_t p = begin; p < mapped_pages_; ++p) {
        PageSlot& ps = pages_[static_cast<std::size_t>(p)];
        if (ps.state == engine::PageState::Shrinking) {
            ps.state = engine::PageState::Free;
            --shrinking_page_count_;
        }
    }
    rebuild_free_heap_locked();
}

int KvPool::shrink_mapped(int desired_mapped_pages) {
    const int target = begin_shrink_mapped(desired_mapped_pages);
    commit_shrink_mapped(target, target);
    return target;
}

int KvPool::count_active_pinned_checkpoint_pages_locked() const {
    if (cfg_.checkpoint_slots <= 0 || cached_unpinned_page_count_ <= 0) return 0;
    int pinned_pages = 0;
    std::vector<uint8_t> pinned_node(nodes_.size(), 0);
    const auto mark_ancestors = [&](int32_t nid) noexcept {
        for (int32_t cur = nid; cur > 0 && !pinned_node[static_cast<std::size_t>(cur)];
             cur = nodes_[static_cast<std::size_t>(cur)].parent) {
            pinned_node[static_cast<std::size_t>(cur)] = 1;
        }
    };
    for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
        const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
        if (!ckpt.is_live()) continue;
        if (ckpt.state != tier::BlockState::staging && !is_checkpoint_in_use_locked(c)) continue;
        pinned_pages += static_cast<int>(ckpt.tail_pages.size());
        if (ckpt.owner_radix_node > 0) mark_ancestors(ckpt.owner_radix_node);
    }
    for (std::size_t nid = 1; nid < nodes_.size(); ++nid) {
        if (!pinned_node[nid] || !nodes_[nid].is_alive) continue;
        for (int32_t pid : nodes_[nid].pages) {
            if (pages_[static_cast<std::size_t>(pid)].refcount == 0) ++pinned_pages;
        }
    }
    return std::min(pinned_pages, cached_unpinned_page_count_);
}

KvPoolStats KvPool::stats() const {
    std::lock_guard lock(mu_);
    return KvPoolStats{
        cfg_.reserved_max_pages,
        mapped_pages_ - shrinking_page_count_,
        free_page_count_ + retiring_page_count_,
        active_page_count_,
        cached_unpinned_page_count_,
        active_slot_count_,
        cfg_.max_slots,
        cfg_.checkpoint_slots - static_cast<int>(free_checkpoint_slots_.size()),
        cfg_.checkpoint_slots,
        alive_radix_nodes_,
        prefix_queries_,
        prefix_hit_tokens_,
        prefix_query_tokens_,
        evictions_,
        preemptions_,
        count_active_pinned_checkpoint_pages_locked(),
    };
}

void KvPool::verify_pages_locked() const {
    require_logic(free_page_count_ + active_page_count_ + cached_unpinned_page_count_ +
                          retiring_page_count_ + shrinking_page_count_ ==
                      mapped_pages_,
                  "KvPool::verify_invariants: page conservation violated");
    require_logic(static_cast<int>(free_pages_.size()) == free_page_count_,
                  "KvPool::verify_invariants: free_pages_ heap size mismatch");
    std::vector<int32_t> expected_refs(static_cast<std::size_t>(cfg_.reserved_max_pages), 0);
    int counted_slots = 0;
    for (const ActiveSlot& slot : slots_) {
        if (!slot.is_active) continue;
        ++counted_slots;
        for (int32_t pid : slot.pages) {
            require_logic(pid >= 0 && pid < mapped_pages_,
                          "KvPool::verify_invariants: slot references unmapped page");
            ++expected_refs[static_cast<std::size_t>(pid)];
        }
    }
    require_logic(counted_slots == active_slot_count_,
                  "KvPool::verify_invariants: active_slot_count_ mismatch");
    int counted_free = 0;
    int counted_active = 0;
    int counted_cached = 0;
    int counted_retiring = 0;
    int counted_shrinking = 0;
    for (int32_t p = 0; p < cfg_.reserved_max_pages; ++p) {
        const PageSlot& ps = pages_[static_cast<std::size_t>(p)];
        require_logic(ps.refcount == expected_refs[static_cast<std::size_t>(p)],
                      "KvPool::verify_invariants: refcount mismatch");
        if (p >= mapped_pages_) {
            require_logic(ps.state == engine::PageState::Unmapped && ps.refcount == 0 &&
                              ps.radix_node == k_invalid_node && ps.checkpoint_slot < 0,
                          "KvPool::verify_invariants: unmapped page has live state");
            continue;
        }
        switch (ps.state) {
            case engine::PageState::Unmapped:
                require_logic(false, "KvPool::verify_invariants: mapped page marked Unmapped");
                break;
            case engine::PageState::Free:
                require_logic(ps.refcount == 0 && ps.radix_node == k_invalid_node &&
                                  ps.checkpoint_slot < 0,
                              "KvPool::verify_invariants: free page is pinned or cached");
                ++counted_free;
                break;
            case engine::PageState::Evicting:
            case engine::PageState::Invalidating:
                require_logic(ps.refcount == 0 && ps.radix_node == k_invalid_node &&
                                  ps.checkpoint_slot < 0,
                              "KvPool::verify_invariants: retiring page is pinned or cached");
                ++counted_retiring;
                break;
            case engine::PageState::Shrinking:
                require_logic(ps.refcount == 0 && ps.radix_node == k_invalid_node &&
                                  ps.checkpoint_slot < 0,
                              "KvPool::verify_invariants: shrinking page is pinned or cached");
                ++counted_shrinking;
                break;
            case engine::PageState::Staging:
            case engine::PageState::ActivePrivate:
            case engine::PageState::SealedShared:
                if (ps.refcount > 0) {
                    require_logic(ps.checkpoint_slot < 0,
                                  "KvPool::verify_invariants: active page owned by checkpoint");
                    ++counted_active;
                } else {
                    const bool in_radix = ps.radix_node != k_invalid_node;
                    const bool in_ckpt = ps.checkpoint_slot >= 0;
                    require_logic(
                        in_radix != in_ckpt,
                        "KvPool::verify_invariants: cached page must have exactly one owner");
                    ++counted_cached;
                }
                break;
            case engine::PageState::Poisoned:
                require_logic(false, "KvPool::verify_invariants: unexpected poisoned page");
                break;
        }
    }
    require_logic(counted_free == free_page_count_ && counted_active == active_page_count_ &&
                      counted_cached == cached_unpinned_page_count_ &&
                      counted_retiring == retiring_page_count_ &&
                      counted_shrinking == shrinking_page_count_,
                  "KvPool::verify_invariants: page bucket count mismatch");
}

void KvPool::verify_nodes_locked() const {
    int counted_nodes = 0;
    int counted_ckpts = 0;
    std::vector<int32_t> expected_ckpt_pins(nodes_.size(), 0);
    for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
        const CheckpointSlot& ckpt = checkpoints_[static_cast<std::size_t>(c)];
        if (!ckpt.is_live()) continue;
        ++counted_ckpts;
        if (ckpt.owner_radix_node > 0) {
            require_logic(ckpt.owner_radix_node < static_cast<int32_t>(nodes_.size()) &&
                              nodes_[static_cast<std::size_t>(ckpt.owner_radix_node)].is_alive,
                          "KvPool::verify_invariants: checkpoint owner_radix_node invalid");
            ++expected_ckpt_pins[static_cast<std::size_t>(ckpt.owner_radix_node)];
        } else {
            require_logic(kv::is_sealed(cfg_.kv_format) && ckpt.sealed_pages == 0 &&
                              ckpt.owner_radix_node == 0,
                          "KvPool::verify_invariants: non-sealed checkpoint has root owner");
        }
        const int32_t expected_pages = static_cast<int32_t>(ckpt.tokens.size()) / cfg_.page_tokens;
        require_logic(ckpt.sealed_pages + static_cast<int32_t>(ckpt.tail_pages.size()) ==
                          expected_pages,
                      "KvPool::verify_invariants: checkpoint page count mismatch");
        for (int32_t pid : ckpt.tail_pages) {
            require_logic(pid >= 0 && pid < mapped_pages_,
                          "KvPool::verify_invariants: checkpoint tail page out of range");
            const PageSlot& ps = pages_[static_cast<std::size_t>(pid)];
            require_logic(ps.checkpoint_slot == c && ps.refcount == 0 &&
                              ps.radix_node == k_invalid_node,
                          "KvPool::verify_invariants: checkpoint tail back-pointer mismatch");
        }
    }
    for (int32_t nid = 0; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
        const RadixNode& node = nodes_[static_cast<std::size_t>(nid)];
        if (!node.is_alive) continue;
        ++counted_nodes;
        if (nid == 0) continue;
        int32_t pin_sum = 0;
        for (int32_t pid : node.pages) {
            require_logic(pages_[static_cast<std::size_t>(pid)].radix_node == nid,
                          "KvPool::verify_invariants: radix_node back-pointer mismatch");
            pin_sum += pages_[static_cast<std::size_t>(pid)].refcount;
        }
        require_logic(pin_sum == node.self_pin_count,
                      "KvPool::verify_invariants: node self_pin_count mismatch");
        require_logic(node.ckpt_pin_count == expected_ckpt_pins[static_cast<std::size_t>(nid)],
                      "KvPool::verify_invariants: node ckpt_pin_count mismatch");
        if (node.direct_ckpt_slot >= 0) {
            require_logic(
                checkpoints_[static_cast<std::size_t>(node.direct_ckpt_slot)].owner_radix_node ==
                    nid,
                "KvPool::verify_invariants: direct_ckpt_slot owner mismatch");
        }
    }
    require_logic(counted_nodes == alive_radix_nodes_,
                  "KvPool::verify_invariants: alive_radix_nodes_ mismatch");
    require_logic(counted_ckpts + static_cast<int>(free_checkpoint_slots_.size()) ==
                      cfg_.checkpoint_slots,
                  "KvPool::verify_invariants: checkpoint slot conservation violated");
    tier_index_.verify_invariants();
}

void KvPool::verify_invariants() const {
    std::lock_guard lock(mu_);
    verify_pages_locked();
    verify_nodes_locked();
}

}  // namespace seppia
