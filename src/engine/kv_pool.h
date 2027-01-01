#pragma once

#include "engine/kv_state.h"
#include "nn/batch.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/tier.h"
#include "seppia/vision.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace seppia::engine {

struct KvPoolConfig {
    int page_tokens = 16;
    int min_prefix_align_tokens = 16;
    int max_slots = 1;
    int reserved_max_pages = 0;
    int mapped_pages = 0;
    int grow_step_pages = 512;
    int checkpoint_slots = 0;
    nn::BranchMode branch_mode = nn::BranchMode::any_page;
    tier::CacheIsolation isolation = tier::CacheIsolation::global;
    kv::Format kv_format = kv::Format::fp8;
};

struct PrefixMatch {
    int reused_tokens = 0;
    int32_t checkpoint_slot = -1;
    uint64_t tier_store_id = 0;
    std::vector<int32_t> page_ids;
    std::vector<int32_t> checkpoint_tail_pages;
    uint64_t match_epoch = 0;
};

struct KvRestoreTarget {
    int32_t slot_id = -1;
    uint64_t request_id = 0;
    uint64_t admit_order = 0;
    uint64_t page_epoch = 0;
    std::vector<int32_t> page_ids;
};

struct KvStepReserveRequest {
    int32_t slot_id = -1;
    int32_t extra_pages = 0;
};

struct KvStepAllocation {
    int32_t slot_id = -1;
    int32_t logical_page_idx = -1;
    int32_t page_id = -1;
};

struct SealStats {
    int newly_sealed_pages = 0;
    int deduplicated_pages = 0;
};

enum class KvEvictMode : uint8_t {
    none = 0,
    unpinned = 1,
    all = 2,
};

struct CowCopy {
    int32_t old_page_id = -1;
    int32_t new_page_id = -1;
};

struct CowPlan {
    int32_t old_page_id = -1;
    int32_t new_page_id = -1;
    bool is_copied = false;
    bool is_ok = false;
    std::vector<CowCopy> copies;
};

struct KvEvictedCheckpoint {
    int32_t checkpoint_slot = -1;
    uint64_t tenant_ns = 0;
    int matched_tokens = 0;
    bool is_intermediate = false;
    std::vector<int32_t> page_ids;
    std::vector<int32_t> tokens;
    std::vector<tier::ImageDigest> image_digests;
};

struct KvCachedBranch {
    int32_t checkpoint_slot = -1;
    uint64_t tenant_ns = 0;
    uint64_t last_used_tick = 0;
    bool is_intermediate = false;
    std::vector<int32_t> page_ids;
    std::vector<int32_t> tokens;
    std::vector<tier::ImageDigest> image_digests;
};

struct CheckpointAttach {
    int32_t checkpoint_slot = -1;
    bool is_newly_attached = false;
    std::optional<KvEvictedCheckpoint> evicted;
    std::vector<KvEvictedCheckpoint> extra_evicted;
    std::vector<int32_t> tail_src_pages;
    std::vector<int32_t> tail_dst_pages;
};

struct KvPreemptedSlot {
    int32_t slot_id = -1;
    uint64_t request_id = 0;
    int freed_pages = 0;
};

struct KvSlotSnapshot {
    int32_t slot_id = -1;
    uint64_t request_id = 0;
    uint64_t admit_order = 0;
    int32_t page_count = 0;
};

struct KvPoolStats {
    int reserved_max_pages = 0;
    int mapped_pages = 0;
    int free_pages = 0;
    int active_pages = 0;
    int cached_unpinned_pages = 0;
    int active_slots = 0;
    int max_slots = 0;
    int checkpoint_slots_used = 0;
    int checkpoint_slots_total = 0;
    int radix_nodes = 0;
    uint64_t prefix_queries = 0;
    uint64_t prefix_hit_tokens = 0;
    uint64_t prefix_query_tokens = 0;
    uint64_t evictions = 0;
    uint64_t preemptions = 0;
    int active_pinned_checkpoint_pages = 0;

    int evictable_unpinned_pages() const noexcept {
        return cached_unpinned_pages > active_pinned_checkpoint_pages
                   ? (cached_unpinned_pages - active_pinned_checkpoint_pages)
                   : 0;
    }
};

std::array<uint64_t, 4> sha256_bytes(std::span<const uint8_t> data) noexcept;

std::array<uint64_t, 4> compute_image_rgb_digest(int width_px, int height_px,
                                                 std::span<const uint8_t> rgb,
                                                 const vision::GridSpec& grid) noexcept;

std::vector<tier::ImageDigest> compute_image_digests(std::span<const PromptImage> images,
                                                     const vision::GridSpec& grid);

std::array<uint64_t, 4> compute_page_image_digest(int page_start_token, int page_tokens,
                                                  std::span<const tier::ImageDigest> images,
                                                  bool& has_image_out) noexcept;

uint64_t kv_page_chain_hash(uint64_t parent_hash, uint64_t tenant_ns, bool has_image,
                            const std::array<uint64_t, 4>& image_digest,
                            std::span<const int32_t> tokens) noexcept;

class KvPool {
  public:
    explicit KvPool(const KvPoolConfig& config);
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    PrefixMatch match_prefix(std::span<const int32_t> prompt,
                               std::span<const tier::ImageDigest> images = {},
                               uint64_t tenant_ns = 0);

    int32_t admit_slot(uint64_t request_id, const PrefixMatch& match, int initial_extra_pages,
                       uint64_t tenant_ns = 0, int32_t preferred_slot_id = -1,
                       KvEvictMode evict_policy = KvEvictMode::all);

    void rebind_slot_request(int32_t slot_id, uint64_t request_id);

    bool try_reserve_step(std::span<const KvStepReserveRequest> requests,
                          std::vector<KvStepAllocation>& out_allocs,
                          KvEvictMode evict_policy = KvEvictMode::all);

    bool reserve_slot_pages(int32_t slot_id, int32_t extra_pages,
                            std::vector<int32_t>& out_new_pages,
                            KvEvictMode evict_policy = KvEvictMode::all);

    void trim_tail_pages(int32_t slot_id, int32_t keep_pages);

    CowPlan cow_page(int32_t slot_id, int32_t logical_page_idx,
                         KvEvictMode evict_policy = KvEvictMode::all);

    SealStats seal_pages(int32_t slot_id, std::span<const int32_t> all_tokens,
                            std::span<const tier::ImageDigest> images = {},
                            bool force_seal_tail = false);

    CheckpointAttach attach_checkpoint(int32_t slot_id, std::span<const int32_t> prefix_tokens,
                                         std::span<const tier::ImageDigest> images = {},
                                         bool is_intermediate = false,
                                         bool pin_as_prompt_end = false,
                                         KvEvictMode evict_policy = KvEvictMode::all,
                                         bool stage_only = false);

    void commit_checkpoint(int32_t checkpoint_slot);
    void discard_checkpoint(int32_t checkpoint_slot);

    uint64_t next_tier_generation();

    bool attach_tier_entry(std::span<const int32_t> prefix_tokens,
                           std::span<const tier::ImageDigest> images, uint64_t tenant_ns,
                           uint64_t tier_store_id,
                           TierLevel level = TierLevel::l2_ram,
                           uint64_t generation = 0);

    uint64_t find_tier_entry_id(std::span<const int32_t> prefix_tokens,
                                std::span<const tier::ImageDigest> images,
                                uint64_t tenant_ns) const noexcept;

    int32_t find_checkpoint_slot(std::span<const int32_t> prefix_tokens,
                                 std::span<const tier::ImageDigest> images,
                                 uint64_t tenant_ns) const noexcept;

    void detach_tier_entry(uint64_t tier_store_id);
    void clear_tier_entries();
    std::size_t tier_node_count() const;

    std::vector<KvCachedBranch> recent_unparked_branches(int min_tokens,
                                                         std::size_t max_branches = 8,
                                                         int min_page_id = 0) const;

    std::optional<KvPreemptedSlot> preempt_slot(int32_t slot_id);
    void release_slot(int32_t slot_id);
    bool release_admission(int32_t slot_id, uint64_t admit_order);

    KvRestoreTarget capture_restore(int32_t slot_id) const;
    bool owns_restore(const KvRestoreTarget& target) const;
    std::vector<int32_t> slot_pages(int32_t slot_id) const;
    std::vector<int32_t> checkpoint_pages(int32_t ckpt_slot) const;
    std::vector<KvSlotSnapshot> active_slot_snapshots() const;
    bool is_slot_active(int32_t slot_id) const;
    int32_t page_refcount(int32_t page_id) const;
    int count_unpinned_pages(std::span<const int32_t> page_ids) const;

    int grow_mapped(int new_mapped_pages);
    void clamp_reserved_max_pages(int new_reserved_max_pages);
    int highest_live_page_id() const;
    bool needs_eviction_park(int extra_pages, bool allow_active_pinned = false) const;
    int evict_cached_above(int page_limit);
    int evict_unpinned_excluding(std::span<const int32_t> protected_pages);
    int shrink_mapped(int desired_mapped_pages);
    int begin_shrink_mapped(int desired_mapped_pages);
    void commit_shrink_mapped(int target_pages, int rt_after);
    void rollback_shrink_mapped(int target_pages);

    struct ReclaimBatch {
        bool need_fence = false;
        std::vector<int32_t> pages;
    };

    void set_reclaimer(KvReclaimer* reclaimer) noexcept;
    void set_park_read_pending(bool pending) noexcept;
    ReclaimBatch begin_reclaim();
    void finish_reclaim(std::span<const int32_t> pages);

    KvPoolStats stats() const;
    std::vector<int32_t> take_freed_pages();
    std::size_t evict_heap_size() const;
    std::size_t freed_pages_size() const;
    std::size_t nodes_vector_size() const;
    std::array<int, k_page_state_count> page_state_counts() const;
    int staging_checkpoint_count() const;
    const KvPoolConfig& config() const noexcept { return cfg_; }
    void verify_invariants() const;

  private:
    friend struct KvPoolEvictTestAccess;
    static constexpr int32_t k_invalid_node = -1;

    struct PageSlot {
        PageState state = PageState::unmapped;
        int32_t refcount = 0;
        int32_t radix_node = k_invalid_node;
        int32_t checkpoint_slot = -1;
        uint64_t epoch = 0;
        bool is_freed_pending = false;
    };

    struct CheckpointSlot {
        tier::BlockState state = tier::BlockState::empty;
        uint64_t epoch = 0;
        uint64_t tenant_ns = 0;
        uint64_t last_used_tick = 0;
        int32_t owner_radix_node = k_invalid_node;
        int32_t sealed_pages = 0;
        bool is_intermediate = false;
        std::vector<int32_t> tail_pages;
        std::vector<int32_t> tokens;
        std::vector<tier::ImageDigest> images;

        bool is_live() const noexcept {
            return state == tier::BlockState::staging || state == tier::BlockState::resident_l1;
        }
        bool is_restorable() const noexcept { return state == tier::BlockState::resident_l1; }
    };

    struct RadixNode {
        int32_t parent = k_invalid_node;
        int32_t hash_next = k_invalid_node;
        int32_t child_count = 0;
        int32_t self_pin_count = 0;
        int32_t ckpt_pin_count = 0;
        int32_t direct_ckpt_slot = -1;
        uint64_t tenant_ns = 0;
        uint64_t last_used_tick = 0;
        bool is_alive = false;
        bool is_in_evict_queue = false;
        bool has_any_image = false;
        std::vector<int32_t> pages;
        std::vector<int32_t> tokens;
        std::vector<uint64_t> page_chain_hashes;
        std::vector<uint8_t> page_has_image;
        std::vector<std::array<uint64_t, 4>> page_image_digests;
        std::unordered_map<uint64_t, int32_t> children;
    };

    struct ActiveSlot {
        bool is_active = false;
        uint64_t request_id = 0;
        uint64_t admit_order = 0;
        uint64_t tenant_ns = 0;
        int32_t sealed_pages = 0;
        int32_t prompt_end_ckpt_slot = -1;
        std::vector<int32_t> pages;
    };

    struct EvictEntry {
        uint64_t tick = 0;
        int32_t node_id = k_invalid_node;

        bool operator>(const EvictEntry& other) const noexcept {
            if (tick != other.tick) return tick > other.tick;
            return node_id > other.node_id;
        }
    };

    uint64_t effective_tenant(uint64_t tenant_ns) const noexcept;
    int32_t align_down_tokens(int32_t tokens, int32_t align) const noexcept;
    int32_t align_down_pages(int32_t page_count) const noexcept;

    int32_t alloc_node_locked();
    void free_node_locked(int32_t node_id);
    void compact_nodes_if_quiescent_locked();
    void link_child_locked(int32_t parent_id, int32_t child_id);
    void unlink_child_locked(int32_t parent_id, int32_t child_id);
    int32_t find_child_at_page_locked(int32_t parent_id, uint64_t parent_hash, uint64_t tenant_ns,
                                      int32_t tok_off, std::span<const int32_t> tokens,
                                      std::span<const tier::ImageDigest> images) const noexcept;
    int32_t match_edge_pages_locked(const RadixNode& child, int32_t tok_off, int32_t edge_limit,
                                    std::span<const int32_t> tokens,
                                    std::span<const tier::ImageDigest> images) const noexcept;
    static bool images_match_prefix(int32_t prefix_tokens,
                                    std::span<const tier::ImageDigest> expected,
                                    std::span<const tier::ImageDigest> actual) noexcept;
    void release_checkpoint_slot_locked(int32_t ckpt_id);
    void release_checkpoints_for_node_locked(
        int32_t node_id, std::vector<KvEvictedCheckpoint>* out_evicted = nullptr);
    bool node_has_active_pinned_checkpoint_locked(int32_t node_id) const noexcept;
    int32_t node_depth_tokens_locked(int32_t node_id) const noexcept;
    bool is_strict_ancestor_node_locked(int32_t ancestor_id, int32_t descendant_id) const noexcept;
    int32_t node_lca_depth_tokens_locked(int32_t a, int32_t b) const;
    int evict_one_checkpoint_leaf_locked(int need_pages, int32_t protected_ckpt,
                                         bool skip_active_pinned,
                                         std::vector<KvEvictedCheckpoint>* out_evicted = nullptr,
                                         int32_t extra_protected_node = k_invalid_node);
    int evict_one_seal_checkpoint_locked(int32_t protected_ckpt, bool skip_active_pinned,
                                         std::vector<KvEvictedCheckpoint>* out_evicted = nullptr);
    CheckpointAttach attach_seal_checkpoint_locked(std::unique_lock<std::mutex>& lock,
                                                     int32_t slot_id,
                                                     std::span<const int32_t> prefix_tokens,
                                                     std::span<const tier::ImageDigest> images,
                                                     bool is_intermediate,
                                                     bool pin_as_prompt_end,
                                                     KvEvictMode evict_policy, bool stage_only);
    bool is_checkpoint_pinned_by_active_slot_locked(int32_t ckpt_slot) const noexcept;
    bool is_checkpoint_in_use_locked(int32_t ckpt_slot) const noexcept;
    int count_active_pinned_checkpoint_pages_locked() const;
    void clear_prompt_end_pin_locked(int32_t ckpt_slot) noexcept;
    int32_t split_node_locked(int32_t node_id, int32_t split_pages);
    void schedule_evict_if_eligible_locked(int32_t node_id);
    void pin_page_locked(int32_t page_id);
    void unpin_page_locked(int32_t page_id);
    int32_t pop_free_page_locked();
    int32_t pop_free_checkpoint_page_locked(int32_t ckpt_id, bool staged);
    void retire_page_locked(int32_t page_id);
    bool ensure_free_pages_locked(std::unique_lock<std::mutex>& lock, int need_pages,
                                  int32_t protected_ckpt = -1,
                                  KvEvictMode evict_policy = KvEvictMode::all,
                                  std::vector<KvEvictedCheckpoint>* out_evicted = nullptr,
                                  int32_t extra_protected_node = k_invalid_node);
    int evict_pages_locked(int need_pages, int32_t protected_ckpt = -1,
                           KvEvictMode evict_policy = KvEvictMode::all,
                           std::vector<KvEvictedCheckpoint>* out_evicted = nullptr,
                           int32_t extra_protected_node = k_invalid_node);
    void compact_evict_heap_locked();
    void evict_leaf_node_locked(int32_t node_id,
                                std::vector<KvEvictedCheckpoint>* out_evicted = nullptr);
    void trim_leaf_tail_locked(int32_t node_id, int32_t trim_pages,
                               std::vector<KvEvictedCheckpoint>* out_evicted = nullptr);
    void rebuild_free_heap_locked();
    int32_t find_or_split_node_at_prefix_locked(std::span<const int32_t> prefix_tokens,
                                                std::span<const tier::ImageDigest> images,
                                                uint64_t tenant_ns);
    std::vector<int32_t> collect_path_pages_locked(int32_t node_id) const;
    std::vector<int32_t> checkpoint_pages_locked(int32_t ckpt_slot) const;
    std::vector<int32_t> collect_path_tokens_locked(int32_t node_id) const;
    void release_slot_locked(int32_t slot_id);
    int highest_live_page_id_locked() const noexcept;
    bool has_free_slot_locked() const noexcept;
    int32_t alloc_slot_id_locked(int32_t preferred_slot_id) const noexcept;
    void check_slot_active_locked(int32_t slot_id, const char* caller) const;
    void verify_pages_locked() const;
    void verify_nodes_locked() const;

    KvPoolConfig cfg_{};
    mutable std::mutex mu_;
    int mapped_pages_ = 0;
    int free_page_count_ = 0;
    int active_page_count_ = 0;
    int cached_unpinned_page_count_ = 0;
    int retiring_page_count_ = 0;
    int shrinking_page_count_ = 0;
    int active_slot_count_ = 0;
    int alive_radix_nodes_ = 0;
    uint64_t lru_clock_ = 0;
    uint64_t admit_clock_ = 0;
    uint64_t page_epoch_ = 1;
    uint64_t prefix_queries_ = 0;
    uint64_t prefix_hit_tokens_ = 0;
    uint64_t prefix_query_tokens_ = 0;
    uint64_t evictions_ = 0;
    uint64_t preemptions_ = 0;
    bool park_read_pending_ = false;
    KvReclaimer* reclaimer_ = nullptr;

    std::vector<PageSlot> pages_;
    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> free_pages_;
    std::vector<int32_t> evicting_pages_;
    std::vector<int32_t> invalidating_pages_;
    std::vector<int32_t> freed_pages_;
    std::vector<ActiveSlot> slots_;
    std::vector<RadixNode> nodes_;
    std::vector<int32_t> free_nodes_;
    std::priority_queue<EvictEntry, std::vector<EvictEntry>, std::greater<EvictEntry>> evict_heap_;
    std::vector<int32_t> free_checkpoint_slots_;
    std::vector<CheckpointSlot> checkpoints_;
    TierIndex tier_index_;
};

namespace detail {

inline void require_logic(bool cond, const char* msg) {
    if (!cond) throw std::logic_error(msg);
}

inline void require_arg(bool cond, const char* msg) {
    if (!cond) throw std::invalid_argument(msg);
}

}  // namespace detail

}  // namespace seppia::engine
