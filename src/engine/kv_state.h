#pragma once

#include "models/common/model.h"
#include "seppia/tier.h"
#include "tier/state.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia {

class KvPool;
struct KvCowResult;
struct KvPreemptedSlot;
enum class KvEvictMode : uint8_t;

namespace engine {

using tier::BlockState;
using tier::k_block_state_count;

enum class PageState : uint8_t {
    Unmapped = 0,
    Free = 1,
    Staging = 2,
    ActivePrivate = 3,
    SealedShared = 4,
    Evicting = 5,
    Invalidating = 6,
    Shrinking = 7,
    Poisoned = 8,
};

inline constexpr std::size_t k_page_state_count = 9;
static_assert(static_cast<uint8_t>(PageState::Unmapped) == 0);
static_assert(static_cast<uint8_t>(PageState::Poisoned) + 1 == k_page_state_count);
static_assert(static_cast<uint8_t>(BlockState::empty) == 0);
static_assert(static_cast<uint8_t>(BlockState::poisoned) + 1 == k_block_state_count);

enum class SlotState : uint8_t {
    Free = 0,
    Admitting = 1,
    Prefilling = 2,
    Decoding = 3,
    IdleWarm = 4,
    Preempting = 5,
    Releasing = 6,
};

inline constexpr std::size_t k_slot_state_count = 7;
static_assert(static_cast<uint8_t>(SlotState::Free) == 0);
static_assert(static_cast<uint8_t>(SlotState::Releasing) + 1 == k_slot_state_count);

enum class TierLevel : uint8_t {
    none = 0,
    l1_vram = 1,
    l2_ram = 2,
    l3_disk = 3,
};

struct TierHandle {
    uint64_t generation = 0;
    uint64_t store_id = 0;
    TierLevel level = TierLevel::none;

    constexpr bool valid() const noexcept {
        return generation != 0 && store_id != 0 && level != TierLevel::none;
    }
    constexpr bool operator==(const TierHandle&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<TierHandle>);

enum class ReuseMissReason : uint8_t {
    none_cold = 0,
    hit_l1_extend = 1,
    hit_l1_checkpoint = 2,
    hit_l2_ram = 3,
    hit_l3_disk = 4,
    isolation_off = 5,
    unaligned_prefix = 6,
    cache_disabled_req = 7,
    vmm_shrunk_evicted = 8,
    tier_evicted_before_restore = 9,
    tier_eio_quarantined = 10,
    tier_enospc_unparked = 11,
    tier_checksum_corrupt = 12,
    tier_metadata_mismatch = 13,
    restore_cancelled = 14,
    restore_host_pin_oom = 15,
    bundle_unsupported = 16,
};

inline constexpr std::size_t k_reuse_miss_reason_count = 17;
static_assert(static_cast<uint8_t>(ReuseMissReason::none_cold) == 0);
static_assert(static_cast<uint8_t>(ReuseMissReason::bundle_unsupported) + 1 ==
              k_reuse_miss_reason_count);

constexpr TierLevel tier_level_of(tier::Location loc) noexcept {
    switch (loc) {
        case tier::Location::host_ram:
            return TierLevel::l2_ram;
        case tier::Location::disk:
            return TierLevel::l3_disk;
    }
    return TierLevel::none;
}

void note_reuse_miss(ReuseMissReason reason, const char* detail = nullptr);

class TierIndex {
  public:
    TierIndex();

    uint64_t next_generation() noexcept { return next_generation_++; }

    bool attach(std::span<const int32_t> prefix_tokens, std::span<const tier::ImageDigest> images,
                uint64_t eff_tenant, uint64_t store_id, TierLevel level, int32_t page_tokens,
                int32_t min_prefix_align_tokens, uint64_t generation = 0);

    std::pair<int32_t, TierHandle> match_prefix(std::span<const int32_t> prompt,
                                                std::span<const tier::ImageDigest> images,
                                                uint64_t eff_tenant, int32_t max_match_pages,
                                                int32_t page_tokens,
                                                int32_t min_prefix_align_tokens) const noexcept;

    uint64_t find_exact_id(std::span<const int32_t> prefix_tokens,
                           std::span<const tier::ImageDigest> images, uint64_t eff_tenant,
                           int32_t page_tokens, int32_t min_prefix_align_tokens) const noexcept;

    void detach(uint64_t store_id);
    void clear();
    std::size_t node_count() const noexcept { return nodes_.size(); }
    void verify_invariants() const;

  private:
    static constexpr int32_t k_invalid_node = -1;
    static constexpr std::size_t k_max_detached_ids = 4096;

    struct Node {
        int32_t parent = k_invalid_node;
        uint64_t tenant_ns = 0;
        uint64_t chain_hash = 0;
        TierHandle handle{};
        bool is_alive = false;
        bool has_image = false;
        std::array<uint64_t, 4> image_digest{};
        std::vector<int32_t> tokens;
        std::unordered_map<uint64_t, std::vector<int32_t>> children;
    };

    int32_t alloc_node();
    void prune_node(int32_t node_id);
    void compact_trailing_nodes();

    uint64_t next_generation_ = 1;
    uint64_t clear_watermark_ = 0;
    int32_t alive_nodes_ = 0;
    std::vector<Node> nodes_;
    std::vector<int32_t> free_nodes_;
    std::unordered_map<uint64_t, int32_t> store_index_;
    std::unordered_set<uint64_t> detached_ids_;
    std::deque<uint64_t> detached_ring_;
};

struct WarmSlot {
    bool active = false;
    uint64_t tenant_ns = 0;
    int prompt_tokens = 0;
    int saved_split = 0;
    std::vector<int32_t> tokens;
    std::vector<tier::ImageDigest> image_digests;
    bool drafter_synced = false;
};

void invalidate_restored_host_pages(models::Model& runtime,
                                    std::span<const int32_t> page_ids);

class KvState {
  public:
    class AdmitScope {
      public:
        AdmitScope(KvState& state, int32_t slot_id,
                   std::function<void(int32_t, bool)> on_discard = {}) noexcept
            : state_(&state), slot_id_(slot_id), on_discard_(std::move(on_discard)) {}
        ~AdmitScope() noexcept { discard(); }

        AdmitScope(const AdmitScope&) = delete;
        AdmitScope& operator=(const AdmitScope&) = delete;
        AdmitScope(AdmitScope&& other) noexcept
            : spec_bound(std::exchange(other.spec_bound, false)),
              restore_order(std::exchange(other.restore_order, 0)),
              state_(std::exchange(other.state_, nullptr)),
              slot_id_(std::exchange(other.slot_id_, -1)),
              on_discard_(std::move(other.on_discard_)) {}
        AdmitScope& operator=(AdmitScope&&) = delete;

        void commit(SlotState next_state = SlotState::Prefilling) noexcept;
        void discard() noexcept;
        int32_t slot_id() const noexcept { return slot_id_; }

        bool spec_bound = false;
        uint64_t restore_order = 0;

      private:
        KvState* state_ = nullptr;
        int32_t slot_id_ = -1;
        std::function<void(int32_t, bool)> on_discard_;
    };

    class CheckpointScope {
      public:
        CheckpointScope(KvState& state, int32_t ckpt_slot) noexcept
            : state_(&state), ckpt_slot_(ckpt_slot) {}
        ~CheckpointScope() noexcept { rollback(); }

        CheckpointScope(const CheckpointScope&) = delete;
        CheckpointScope& operator=(const CheckpointScope&) = delete;
        CheckpointScope(CheckpointScope&& other) noexcept
            : state_(std::exchange(other.state_, nullptr)),
              ckpt_slot_(std::exchange(other.ckpt_slot_, -1)) {}
        CheckpointScope& operator=(CheckpointScope&&) = delete;

        void commit() noexcept;
        void rollback() noexcept;
        int32_t slot() const noexcept { return ckpt_slot_; }

      private:
        KvState* state_ = nullptr;
        int32_t ckpt_slot_ = -1;
    };

    KvState(KvPool& pool, models::Model& runtime,
            std::function<void()> fence_park_reads_fn = {});

    KvState(const KvState&) = delete;
    KvState& operator=(const KvState&) = delete;

    void quiesce_reclaim();
    void fence_park_reads() noexcept;
    void force_fence_park_reads();
    void fence_park_slot(models::SlotRef dst_slot) noexcept;
    void record_park_read(std::optional<models::SlotRef> state_slot) noexcept;

    AdmitScope kv_admit(int32_t slot_id, std::function<void(int32_t, bool)> on_discard = {});
    CheckpointScope kv_checkpoint(int32_t ckpt_slot);
    int kv_shrink(int desired_pages, bool release_to_driver = false);
    void restore_expert_cache(int mapped_pages);

    void release_slot(int32_t slot_id);
    bool release_admission(int32_t slot_id, uint64_t admit_order);
    std::optional<KvPreemptedSlot> preempt_slot(int32_t slot_id);
    void trim_tail_pages(int32_t slot_id, int32_t keep_pages);
    int evict_cached_above(int page_limit);
    int evict_unpinned_excluding(std::span<const int32_t> protected_pages);
    KvCowResult cow_page(int32_t slot_id, int32_t logical_page_idx, KvEvictMode evict_policy);

    SlotState slot_state(int32_t slot_id) const noexcept;
    void set_slot_state(int32_t slot_id, SlotState state) noexcept;

    bool has_idle_warm() const noexcept { return warm_slot_.active; }
    const WarmSlot& idle_warm() const noexcept { return warm_slot_; }
    void enter_idle_warm(WarmSlot warm) noexcept;
    WarmSlot take_idle_warm() noexcept;
    void clear_idle_warm_metadata() noexcept;

  private:
    KvPool& pool_;
    models::Model& runtime_;
    std::function<void()> fence_park_reads_fn_;
    std::vector<SlotState> slot_states_;
    WarmSlot warm_slot_{};
    uint64_t park_read_active_mask_ = 0;
    uint64_t park_read_ckpt_mask_ = 0;
    bool park_read_pending_ = false;
    bool park_read_overflow_ = false;
};

}  // namespace engine
}  // namespace seppia
