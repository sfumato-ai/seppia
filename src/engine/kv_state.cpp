#include "engine/kv_state.h"

#include "core/check.h"
#include "core/perf.h"
#include "engine/kv_pool.h"
#include "engine/loop.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace seppia::engine {
namespace {

void require_logic(bool cond, const char* msg) {
    if (!cond) throw std::logic_error(msg);
}

}  // namespace

void note_reuse_miss(ReuseMissReason reason, const char* detail) {
    switch (reason) {
        case ReuseMissReason::none_cold:
        case ReuseMissReason::hit_l1_extend:
        case ReuseMissReason::hit_l1_checkpoint:
        case ReuseMissReason::hit_l2_ram:
        case ReuseMissReason::hit_l3_disk:
        case ReuseMissReason::isolation_off:
        case ReuseMissReason::unaligned_prefix:
        case ReuseMissReason::cache_disabled_req:
        case ReuseMissReason::vmm_shrunk_evicted:
        case ReuseMissReason::tier_evicted_before_restore:
        case ReuseMissReason::restore_cancelled:
            return;
        case ReuseMissReason::tier_eio_quarantined:
            perf::state().note("tier_disk_io_error",
                               detail ? detail : "disk KV entry quarantined after I/O error");
            return;
        case ReuseMissReason::tier_enospc_unparked:
            perf::state().note("tier_disk_enospc",
                               detail ? detail : "disk KV park skipped due to ENOSPC/EDQUOT");
            return;
        case ReuseMissReason::tier_checksum_corrupt:
            perf::state().note("tier_checksum_corrupt",
                               detail ? detail : "tier KV checksum mismatch; entry poisoned");
            return;
        case ReuseMissReason::tier_metadata_mismatch:
            perf::state().note("tier_metadata_mismatch",
                               detail ? detail : "tier KV slot metadata magic/version mismatch");
            return;
        case ReuseMissReason::restore_host_pin_oom:
            perf::state().note("tier_restore_pressure",
                               detail ? detail : "tier KV restore failed under host pin pressure");
            return;
        case ReuseMissReason::bundle_unsupported:
            perf::state().note("tier_bundle_unsupported",
                               detail ? detail : "model runtime state bundle unsupported");
            return;
    }
}

void invalidate_restored_host_pages(models::Model& runtime,
                                    std::span<const int32_t> page_ids) {
    if (!page_ids.empty()) runtime.invalidate_kv_pages(page_ids);
}

TierIndex::TierIndex() {
    nodes_.emplace_back();
    nodes_[0].is_alive = true;
    alive_nodes_ = 1;
}

int32_t TierIndex::alloc_node() {
    int32_t id = k_invalid_node;
    if (!free_nodes_.empty()) {
        id = free_nodes_.back();
        free_nodes_.pop_back();
        nodes_[static_cast<std::size_t>(id)] = Node{};
    } else {
        id = static_cast<int32_t>(nodes_.size());
        nodes_.emplace_back();
    }
    nodes_[static_cast<std::size_t>(id)].is_alive = true;
    ++alive_nodes_;
    return id;
}

void TierIndex::prune_node(int32_t node_id) {
    while (node_id > 0 && node_id < static_cast<int32_t>(nodes_.size())) {
        Node& node = nodes_[static_cast<std::size_t>(node_id)];
        if (!node.is_alive || node.handle.valid() || !node.children.empty()) break;
        const int32_t parent_id = node.parent;
        const uint64_t key = node.chain_hash;
        if (parent_id >= 0 && parent_id < static_cast<int32_t>(nodes_.size())) {
            auto& parent_children = nodes_[static_cast<std::size_t>(parent_id)].children;
            auto it = parent_children.find(key);
            if (it != parent_children.end()) {
                auto& bucket = it->second;
                bucket.erase(std::remove(bucket.begin(), bucket.end(), node_id), bucket.end());
                if (bucket.empty()) parent_children.erase(it);
            }
        }
        node = Node{};
        free_nodes_.push_back(node_id);
        --alive_nodes_;
        node_id = parent_id;
    }
    compact_trailing_nodes();
}

void TierIndex::compact_trailing_nodes() {
    if (nodes_.size() <= static_cast<std::size_t>(std::max<int32_t>(1, alive_nodes_)) * 4 + 256) {
        return;
    }
    while (nodes_.size() > 1 && !nodes_.back().is_alive) {
        nodes_.pop_back();
    }
    free_nodes_.clear();
    for (int32_t i = 1; i < static_cast<int32_t>(nodes_.size()); ++i) {
        if (!nodes_[static_cast<std::size_t>(i)].is_alive) free_nodes_.push_back(i);
    }
    if (nodes_.capacity() > nodes_.size() * 4u + 256u) {
        nodes_.shrink_to_fit();
    }
}

bool TierIndex::attach(std::span<const int32_t> prefix_tokens,
                       std::span<const tier::ImageDigest> images, uint64_t eff_tenant,
                       uint64_t store_id, TierLevel level, int32_t page_tokens,
                       int32_t min_prefix_align_tokens, uint64_t generation) {
    if (store_id == 0 || level == TierLevel::none || page_tokens <= 0 ||
        min_prefix_align_tokens <= 0) {
        return false;
    }
    if (detached_ids_.contains(store_id)) return false;
    const uint64_t effective_gen = generation != 0 ? generation : next_generation_++;
    if (effective_gen <= clear_watermark_) return false;
    if (effective_gen >= next_generation_) next_generation_ = effective_gen + 1;

    const int32_t raw_len = static_cast<int32_t>(prefix_tokens.size());
    const int32_t aligned_tokens =
        raw_len <= 0 ? 0 : (raw_len / min_prefix_align_tokens) * min_prefix_align_tokens;
    if (aligned_tokens <= 0) return false;

    const std::span<const int32_t> aligned_prefix =
        prefix_tokens.subspan(0, static_cast<std::size_t>(aligned_tokens));
    const int32_t total_pages = aligned_tokens / page_tokens;

    if (nodes_.empty()) {
        nodes_.emplace_back();
        nodes_[0].is_alive = true;
        alive_nodes_ = 1;
    }

    if (const auto prev_it = store_index_.find(store_id); prev_it != store_index_.end()) {
        const int32_t prev_nid = prev_it->second;
        store_index_.erase(prev_it);
        if (prev_nid > 0 && prev_nid < static_cast<int32_t>(nodes_.size()) &&
            nodes_[static_cast<std::size_t>(prev_nid)].handle.store_id == store_id) {
            nodes_[static_cast<std::size_t>(prev_nid)].handle = {};
            prune_node(prev_nid);
        }
    }

    int32_t cur = 0;
    uint64_t cur_hash = 0;
    for (int32_t p = 0; p < total_pages; ++p) {
        const int32_t tok_off = p * page_tokens;
        const std::span<const int32_t> page_toks = aligned_prefix.subspan(
            static_cast<std::size_t>(tok_off), static_cast<std::size_t>(page_tokens));
        bool has_img = false;
        const std::array<uint64_t, 4> img_dig =
            compute_page_image_digest(tok_off, page_tokens, images, has_img);
        const uint64_t h = kv_page_chain_hash(cur_hash, eff_tenant, has_img, img_dig, page_toks);

        int32_t next_id = k_invalid_node;
        const auto it = nodes_[static_cast<std::size_t>(cur)].children.find(h);
        if (it != nodes_[static_cast<std::size_t>(cur)].children.end()) {
            for (int32_t cid : it->second) {
                const Node& c = nodes_[static_cast<std::size_t>(cid)];
                if (c.is_alive && c.tenant_ns == eff_tenant && c.has_image == has_img &&
                    (!has_img || c.image_digest == img_dig) &&
                    static_cast<int32_t>(c.tokens.size()) == page_tokens &&
                    std::equal(c.tokens.begin(), c.tokens.end(), page_toks.begin())) {
                    next_id = cid;
                    break;
                }
            }
        }
        if (next_id == k_invalid_node) {
            next_id = alloc_node();
            Node& node = nodes_[static_cast<std::size_t>(next_id)];
            node.parent = cur;
            node.tenant_ns = eff_tenant;
            node.chain_hash = h;
            node.has_image = has_img;
            node.image_digest = img_dig;
            node.tokens.assign(page_toks.begin(), page_toks.end());
            nodes_[static_cast<std::size_t>(cur)].children[h].push_back(next_id);
        }
        cur = next_id;
        cur_hash = h;
    }

    Node& leaf = nodes_[static_cast<std::size_t>(cur)];
    if (leaf.handle.valid() && leaf.handle.store_id != store_id) {
        if (generation != 0) {
            if (effective_gen < leaf.handle.generation) {
                return false;
            }
        } else if (leaf.handle.level == level && store_id < leaf.handle.store_id) {
            return false;
        }
        store_index_.erase(leaf.handle.store_id);
    }
    leaf.handle = TierHandle{effective_gen, store_id, level};
    store_index_[store_id] = cur;
    return true;
}

std::pair<int32_t, TierHandle> TierIndex::match_prefix(
    std::span<const int32_t> prompt, std::span<const tier::ImageDigest> images, uint64_t eff_tenant,
    int32_t max_match_pages, int32_t page_tokens,
    int32_t min_prefix_align_tokens) const noexcept {
    if (nodes_.size() <= 1 || max_match_pages <= 0 || page_tokens <= 0 ||
        min_prefix_align_tokens <= 0) {
        return {0, TierHandle{}};
    }

    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t best_pages = 0;
    TierHandle best_handle{};

    for (int32_t p = 0; p < max_match_pages; ++p) {
        const int32_t tok_off = p * page_tokens;
        const std::span<const int32_t> page_toks = prompt.subspan(
            static_cast<std::size_t>(tok_off), static_cast<std::size_t>(page_tokens));
        bool has_img = false;
        const std::array<uint64_t, 4> img_dig =
            compute_page_image_digest(tok_off, page_tokens, images, has_img);
        const uint64_t h = kv_page_chain_hash(cur_hash, eff_tenant, has_img, img_dig, page_toks);

        const auto it = nodes_[static_cast<std::size_t>(cur)].children.find(h);
        if (it == nodes_[static_cast<std::size_t>(cur)].children.end()) break;

        int32_t next_id = k_invalid_node;
        for (int32_t cid : it->second) {
            const Node& c = nodes_[static_cast<std::size_t>(cid)];
            if (c.is_alive && c.tenant_ns == eff_tenant && c.has_image == has_img &&
                (!has_img || c.image_digest == img_dig) &&
                static_cast<int32_t>(c.tokens.size()) == page_tokens &&
                std::equal(c.tokens.begin(), c.tokens.end(), page_toks.begin())) {
                next_id = cid;
                break;
            }
        }
        if (next_id == k_invalid_node) break;

        cur = next_id;
        cur_hash = h;
        const Node& node = nodes_[static_cast<std::size_t>(cur)];
        const int32_t matched_pages = p + 1;
        if (node.handle.valid() && ((matched_pages * page_tokens) % min_prefix_align_tokens) == 0) {
            best_pages = matched_pages;
            best_handle = node.handle;
        }
    }
    return {best_pages, best_handle};
}

uint64_t TierIndex::find_exact_id(std::span<const int32_t> prefix_tokens,
                                  std::span<const tier::ImageDigest> images, uint64_t eff_tenant,
                                  int32_t page_tokens,
                                  int32_t min_prefix_align_tokens) const noexcept {
    const int32_t raw_len = static_cast<int32_t>(prefix_tokens.size());
    const int32_t aligned_tokens =
        raw_len <= 0 ? 0 : (raw_len / min_prefix_align_tokens) * min_prefix_align_tokens;
    if (aligned_tokens <= 0 || page_tokens <= 0) return 0;
    const int32_t need_pages = aligned_tokens / page_tokens;
    const auto [matched_pages, handle] = match_prefix(
        prefix_tokens.subspan(0, static_cast<std::size_t>(aligned_tokens)), images, eff_tenant,
        need_pages, page_tokens, min_prefix_align_tokens);
    return (matched_pages == need_pages && handle.valid()) ? handle.store_id : 0;
}

void TierIndex::detach(uint64_t store_id) {
    if (store_id == 0) return;
    if (detached_ids_.insert(store_id).second) {
        detached_ring_.push_back(store_id);
        while (detached_ring_.size() > k_max_detached_ids) {
            detached_ids_.erase(detached_ring_.front());
            detached_ring_.pop_front();
        }
    }
    const auto it = store_index_.find(store_id);
    if (it == store_index_.end()) return;
    const int32_t nid = it->second;
    store_index_.erase(it);
    if (nid > 0 && nid < static_cast<int32_t>(nodes_.size())) {
        Node& node = nodes_[static_cast<std::size_t>(nid)];
        if (node.is_alive && node.handle.store_id == store_id) {
            node.handle = {};
            prune_node(nid);
        }
    }
}

void TierIndex::clear() {
    clear_watermark_ = next_generation_++;
    nodes_.clear();
    free_nodes_.clear();
    store_index_.clear();
    detached_ids_.clear();
    detached_ring_.clear();
    nodes_.emplace_back();
    nodes_[0].is_alive = true;
    alive_nodes_ = 1;
}

void TierIndex::verify_invariants() const {
    int32_t counted_alive = 0;
    std::size_t counted_handles = 0;
    for (int32_t nid = 0; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
        const Node& node = nodes_[static_cast<std::size_t>(nid)];
        if (!node.is_alive) continue;
        ++counted_alive;
        if (node.handle.valid()) {
            ++counted_handles;
            const auto it = store_index_.find(node.handle.store_id);
            require_logic(it != store_index_.end() && it->second == nid,
                          "TierIndex::verify_invariants: store_index_ mismatch");
            require_logic(node.handle.generation > clear_watermark_,
                          "TierIndex::verify_invariants: handle generation <= clear_watermark_");
        }
    }
    require_logic(counted_alive == alive_nodes_,
                  "TierIndex::verify_invariants: alive_nodes_ mismatch");
    require_logic(counted_handles == store_index_.size(),
                  "TierIndex::verify_invariants: handle count mismatch");
}

KvState::KvState(KvPool& pool, models::Model& runtime, LoopDevice* device)
    : pool_(pool),
      runtime_(runtime),
      device_(device) {
    pool_.set_reclaimer(this);
}

KvState::~KvState() noexcept {
    pool_.set_reclaimer(nullptr);
}

void KvState::quiesce_reclaim() {
    KvPool::ReclaimBatch batch = pool_.begin_reclaim();
    if (batch.need_fence || park_read_pending_) {
        fence_park_reads();
    }
    if (!batch.pages.empty()) {
        runtime_.invalidate_kv_pages(batch.pages);
        pool_.finish_reclaim(batch.pages);
    }
}

void KvState::fence_park_reads() noexcept {
    if (!park_read_pending_) return;
    park_read_active_mask_ = 0;
    park_read_ckpt_mask_ = 0;
    park_read_pending_ = false;
    park_read_overflow_ = false;
    pool_.set_park_read_pending(false);
    if (device_ == nullptr) return;
    try {
        device_->sync(true);
    } catch (const std::exception& error) {
        perf::state().note("park_read_fence_error", error.what());
    } catch (...) {
        perf::state().note("park_read_fence_error", "unknown error while fencing KV park reads");
    }
}

void KvState::force_fence_park_reads() {
    park_read_active_mask_ = 0;
    park_read_ckpt_mask_ = 0;
    park_read_pending_ = false;
    park_read_overflow_ = false;
    pool_.set_park_read_pending(false);
    if (device_ != nullptr) device_->sync(true);
}

void KvState::record_park_read(std::optional<nn::SlotRef> state_slot) noexcept {
    park_read_pending_ = true;
    pool_.set_park_read_pending(true);
    if (!state_slot.has_value()) return;
    if (state_slot->id < 0 || state_slot->id >= 64) {
        park_read_overflow_ = true;
        return;
    }
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(state_slot->id);
    if (state_slot->kind == nn::SlotKind::checkpoint) {
        park_read_ckpt_mask_ |= bit;
    } else {
        park_read_active_mask_ |= bit;
    }
}

void KvState::fence_park_slot(nn::SlotRef dst_slot) noexcept {
    if (!park_read_pending_) return;
    const uint64_t mask = (dst_slot.kind == nn::SlotKind::checkpoint)
                              ? park_read_ckpt_mask_
                              : park_read_active_mask_;
    const bool overlaps = park_read_overflow_ ||
                          ((dst_slot.id < 0 || dst_slot.id >= 64)
                               ? (mask != 0)
                               : ((mask & (uint64_t{1} << static_cast<unsigned>(dst_slot.id))) !=
                                  0));
    if (overlaps) fence_park_reads();
}

void KvState::AdmitScope::commit() noexcept {
    slot_id_ = -1;
}

bool KvState::AdmitScope::discard() noexcept {
    if (state_ == nullptr || slot_id_ < 0) return false;
    const int32_t sid = slot_id_;
    slot_id_ = -1;
    try {
        if (restore_order != 0) {
            return state_->release_admission(sid, restore_order);
        }
        state_->release_slot(sid);
        return true;
    } catch (...) {
        return false;
    }
}

KvState::AdmitScope KvState::kv_admit(int32_t slot_id) {
    return AdmitScope(*this, slot_id);
}

void KvState::CheckpointScope::commit() noexcept {
    if (state_ != nullptr && ckpt_slot_ >= 0) {
        try {
            state_->pool_.commit_checkpoint(ckpt_slot_);
        } catch (...) {
        }
    }
    ckpt_slot_ = -1;
}

void KvState::CheckpointScope::rollback() noexcept {
    if (state_ == nullptr || ckpt_slot_ < 0) return;
    const int32_t cid = ckpt_slot_;
    ckpt_slot_ = -1;
    try {
        state_->pool_.discard_checkpoint(cid);
        state_->quiesce_reclaim();
    } catch (...) {
    }
}

KvState::CheckpointScope KvState::kv_checkpoint(int32_t ckpt_slot) {
    return CheckpointScope(*this, ckpt_slot);
}

int KvState::kv_shrink(int desired_pages, bool release_to_driver) {
    quiesce_reclaim();
    fence_park_reads();
    const int target = pool_.begin_shrink_mapped(desired_pages);
    struct ShrinkRollback {
        KvPool& pool;
        int target = 0;
        bool committed = false;
        ~ShrinkRollback() noexcept {
            if (!committed) {
                try {
                    pool.rollback_shrink_mapped(target);
                } catch (...) {
                }
                try {
                    perf::state().note("kv_vmm_shrink_rollback",
                                       "VMM shrink threw; rolled back Shrinking pages to Free");
                } catch (...) {
                }
            }
        }
    } rollback{pool_, target, false};
    const int rt_after = runtime_.shrink_kv_pages(target, release_to_driver);
    SEPPIA_CHECK(rt_after >= target,
                 "engine::KvState: runtime shrank below KvPool live page floor");
    pool_.commit_shrink_mapped(target, rt_after);
    rollback.committed = true;
    return rt_after;
}

void KvState::restore_expert_cache(int mapped_pages) {
    if (!runtime_.cache_summary().is_degraded() ||
        pool_.stats().mapped_pages != mapped_pages) {
        return;
    }
    fence_park_reads();
    if (runtime_.shrink_kv_pages(mapped_pages, true) != mapped_pages ||
        runtime_.batch_spec().mapped_kv_pages != mapped_pages) {
        throw std::logic_error("expert restoration changed the committed KV mapping");
    }
}

void KvState::release_slot(int32_t slot_id) {
    pool_.release_slot(slot_id);
    quiesce_reclaim();
}

bool KvState::release_admission(int32_t slot_id, uint64_t admit_order) {
    const bool released = pool_.release_admission(slot_id, admit_order);
    if (released) {
        quiesce_reclaim();
    }
    return released;
}

std::optional<KvPreemptedSlot> KvState::preempt_slot(int32_t slot_id) {
    auto res = pool_.preempt_slot(slot_id);
    if (res.has_value()) {
        quiesce_reclaim();
    }
    return res;
}

void KvState::trim_tail_pages(int32_t slot_id, int32_t keep_pages) {
    pool_.trim_tail_pages(slot_id, keep_pages);
    quiesce_reclaim();
}

int KvState::evict_cached_above(int page_limit) {
    const int n = pool_.evict_cached_above(page_limit);
    quiesce_reclaim();
    return n;
}

int KvState::evict_unpinned_excluding(std::span<const int32_t> protected_pages) {
    const int n = pool_.evict_unpinned_excluding(protected_pages);
    quiesce_reclaim();
    return n;
}

CowPlan KvState::cow_page(int32_t slot_id, int32_t logical_page_idx,
                            KvEvictMode evict_policy) {
    CowPlan res = pool_.cow_page(slot_id, logical_page_idx, evict_policy);
    quiesce_reclaim();
    return res;
}

void KvState::enter_idle_warm(WarmSlot warm) noexcept {
    warm_slot_ = std::move(warm);
    warm_slot_.active = true;
}

WarmSlot KvState::take_idle_warm() noexcept {
    WarmSlot out = std::move(warm_slot_);
    warm_slot_ = {};
    return out;
}

void KvState::clear_idle_warm_metadata() noexcept {
    warm_slot_ = {};
}

}  // namespace seppia::engine
