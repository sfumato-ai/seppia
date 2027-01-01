#pragma once

#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "nn/batch.h"
#include "seppia/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace seppia::spec {

struct PendingSoloUpload {
    const kernels::TreeCommit* commit_dev = nullptr;
    int bank = 0;
    int64_t pos0 = 0;
    int count = 0;
};
static_assert(std::is_trivially_copyable_v<PendingSoloUpload>);

struct PendingBatchUpload {
    const kernels::SlotInput* slots_dev = nullptr;
    const int32_t* accepted_dev = nullptr;
    const kernels::SlotTreeCommit* commits_dev = nullptr;
    int bank = 0;
    int bucket_slots = 0;
    int active_count = 0;
    int max_rows = 0;
    bool has_trees = false;
    std::span<const kernels::SlotInput> host_slots{};
    std::span<const int32_t> host_accepted{};
};

class PendingCommits {
  public:
    PendingCommits() noexcept = default;
    ~PendingCommits() noexcept { drain_h2d(); }

    PendingCommits(const PendingCommits&) = delete;
    PendingCommits& operator=(const PendingCommits&) = delete;

    PendingCommits(PendingCommits&& other) noexcept
        : pinned_(std::move(other.pinned_)),
          dev_(std::move(other.dev_)),
          h2d_done_(std::move(other.h2d_done_)),
          h2d_in_flight_(std::exchange(other.h2d_in_flight_, false)),
          max_slots_(std::exchange(other.max_slots_, 0)),
          host_solo_(std::exchange(other.host_solo_, nullptr)),
          host_slots_(std::exchange(other.host_slots_, nullptr)),
          host_accepted_(std::exchange(other.host_accepted_, nullptr)),
          host_commits_(std::exchange(other.host_commits_, nullptr)),
          dev_solo_(std::exchange(other.dev_solo_, nullptr)),
          dev_slots_(std::exchange(other.dev_slots_, nullptr)),
          dev_accepted_(std::exchange(other.dev_accepted_, nullptr)),
          dev_commits_(std::exchange(other.dev_commits_, nullptr)),
          solo_active_(std::exchange(other.solo_active_, false)),
          batch_active_(std::exchange(other.batch_active_, false)),
          batch_has_trees_(std::exchange(other.batch_has_trees_, false)),
          cur_bank_(std::exchange(other.cur_bank_, 0)),
          batch_bucket_slots_(std::exchange(other.batch_bucket_slots_, 0)),
          batch_active_count_(std::exchange(other.batch_active_count_, 0)),
          batch_max_rows_(std::exchange(other.batch_max_rows_, 0)),
          solo_pos0_(std::exchange(other.solo_pos0_, 0)),
          solo_commit_(std::exchange(other.solo_commit_, kernels::TreeCommit{})),
          batch_slots_(other.batch_slots_),
          batch_accepted_(other.batch_accepted_),
          batch_commits_(other.batch_commits_) {}

    PendingCommits& operator=(PendingCommits&& other) noexcept {
        if (this == &other) return *this;
        drain_h2d();
        pinned_ = std::move(other.pinned_);
        dev_ = std::move(other.dev_);
        h2d_done_ = std::move(other.h2d_done_);
        h2d_in_flight_ = std::exchange(other.h2d_in_flight_, false);
        max_slots_ = std::exchange(other.max_slots_, 0);
        host_solo_ = std::exchange(other.host_solo_, nullptr);
        host_slots_ = std::exchange(other.host_slots_, nullptr);
        host_accepted_ = std::exchange(other.host_accepted_, nullptr);
        host_commits_ = std::exchange(other.host_commits_, nullptr);
        dev_solo_ = std::exchange(other.dev_solo_, nullptr);
        dev_slots_ = std::exchange(other.dev_slots_, nullptr);
        dev_accepted_ = std::exchange(other.dev_accepted_, nullptr);
        dev_commits_ = std::exchange(other.dev_commits_, nullptr);
        solo_active_ = std::exchange(other.solo_active_, false);
        batch_active_ = std::exchange(other.batch_active_, false);
        batch_has_trees_ = std::exchange(other.batch_has_trees_, false);
        cur_bank_ = std::exchange(other.cur_bank_, 0);
        batch_bucket_slots_ = std::exchange(other.batch_bucket_slots_, 0);
        batch_active_count_ = std::exchange(other.batch_active_count_, 0);
        batch_max_rows_ = std::exchange(other.batch_max_rows_, 0);
        solo_pos0_ = std::exchange(other.solo_pos0_, 0);
        solo_commit_ = std::exchange(other.solo_commit_, kernels::TreeCommit{});
        batch_slots_ = other.batch_slots_;
        batch_accepted_ = other.batch_accepted_;
        batch_commits_ = other.batch_commits_;
        return *this;
    }

    void reset() noexcept {
        solo_active_ = false;
        batch_active_ = false;
        batch_has_trees_ = false;
        cur_bank_ = 0;
        batch_bucket_slots_ = 0;
        batch_active_count_ = 0;
        batch_max_rows_ = 0;
        solo_pos0_ = 0;
        solo_commit_ = {};
    }

    void discard_slot(int32_t phys_slot) noexcept {
        if (solo_active_) {
            if (phys_slot == 0) {
                solo_active_ = false;
                solo_pos0_ = 0;
                solo_commit_ = {};
            }
            return;
        }
        if (!batch_active_) return;
        int remaining = 0;
        for (int i = 0; i < batch_bucket_slots_; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            if (batch_slots_[idx].slot_id == phys_slot) {
                batch_slots_[idx] = kernels::SlotInput{};
                batch_accepted_[idx] = 0;
                batch_commits_[idx] = kernels::SlotTreeCommit{};
            } else if (batch_slots_[idx].slot_id >= 0 && batch_accepted_[idx] > 0) {
                ++remaining;
            }
        }
        batch_active_count_ = remaining;
        if (remaining == 0) {
            batch_active_ = false;
            batch_has_trees_ = false;
            batch_bucket_slots_ = 0;
            batch_max_rows_ = 0;
        }
    }

    bool has_pending() const noexcept { return solo_active_ || batch_active_; }
    bool solo_active() const noexcept { return solo_active_; }
    bool batch_active() const noexcept { return batch_active_; }
    bool batch_has_trees() const noexcept { return batch_has_trees_; }
    int cur_bank() const noexcept { return cur_bank_; }
    int next_bank() const noexcept { return cur_bank_ ^ 1; }
    int batch_bucket_slots() const noexcept { return batch_bucket_slots_; }
    const kernels::TreeCommit& solo_commit() const noexcept { return solo_commit_; }

    std::span<const kernels::SlotInput> batch_slots() const noexcept {
        return {batch_slots_.data(), static_cast<std::size_t>(batch_bucket_slots_)};
    }

    bool can_fold_batch(std::span<const kernels::SlotInput> next_slots, bool next_has_trees,
                        int max_tree_nodes) const noexcept {
        if (!batch_active_) return true;
        if (batch_has_trees_ && !next_has_trees) return false;
        for (int pi = 0; pi < batch_bucket_slots_; ++pi) {
            const int32_t slot_id = batch_slots_[static_cast<std::size_t>(pi)].slot_id;
            const int32_t acc = batch_accepted_[static_cast<std::size_t>(pi)];
            if (slot_id < 0 || acc <= 0) continue;
            if (next_has_trees && max_tree_nodes > 0 && acc > max_tree_nodes) return false;
            bool found = false;
            for (const auto& ns : next_slots) {
                if (ns.slot_id == slot_id) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        if ((cur_bank_ & 1) == 1) {
            for (const auto& ns : next_slots) {
                if (ns.slot_id < 0) continue;
                bool was_present = false;
                for (int pi = 0; pi < batch_bucket_slots_; ++pi) {
                    if (batch_slots_[static_cast<std::size_t>(pi)].slot_id == ns.slot_id) {
                        was_present = true;
                        break;
                    }
                }
                if (!was_present) return false;
            }
        }
        return true;
    }

    void arm_solo(int bank, const kernels::TreeCommit& commit, int64_t pos0 = 0) noexcept {
        solo_active_ = commit.count > 0;
        batch_active_ = false;
        batch_has_trees_ = false;
        cur_bank_ = bank & 1;
        batch_bucket_slots_ = 0;
        batch_active_count_ = 0;
        batch_max_rows_ = 0;
        solo_pos0_ = pos0;
        solo_commit_ = commit;
    }

    void arm_batch(int bank, int bucket_slots, int active_count, bool has_trees, int max_rows,
                   std::span<const kernels::SlotInput> slots, std::span<const int32_t> accepted,
                   std::span<const kernels::SlotTreeCommit> commits) noexcept {
        solo_active_ = false;
        const int n = std::clamp(bucket_slots, 0, nn::k_max_active_slots);
        batch_active_ = (n > 0);
        batch_has_trees_ = has_trees && !commits.empty();
        cur_bank_ = bank & 1;
        batch_bucket_slots_ = n;
        batch_active_count_ = std::max(0, active_count);
        batch_max_rows_ = std::max(0, max_rows);
        solo_pos0_ = 0;
        solo_commit_ = {};
        for (int i = 0; i < n; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            batch_slots_[idx] = idx < slots.size() ? slots[idx] : kernels::SlotInput{};
            batch_accepted_[idx] = idx < accepted.size() ? accepted[idx] : 0;
            batch_commits_[idx] =
                (batch_has_trees_ && idx < commits.size()) ? commits[idx] : kernels::SlotTreeCommit{};
        }
    }

    void fill_folded_batch_inputs(int32_t* prev_offsets, int32_t* prev_accepted,
                                  kernels::SlotTreeCommit* prev_commits,
                                  int max_tree_nodes) const noexcept {
        if (!batch_active_) return;
        for (int pi = 0; pi < batch_bucket_slots_; ++pi) {
            const auto idx = static_cast<std::size_t>(pi);
            const kernels::SlotInput& ps = batch_slots_[idx];
            const int32_t acc = batch_accepted_[idx];
            if (ps.slot_id < 0 || ps.slot_id >= nn::k_max_active_slots || acc <= 0) continue;
            const auto sid = static_cast<std::size_t>(ps.slot_id);
            if (prev_offsets != nullptr) prev_offsets[sid] = ps.offset_rows;
            if (prev_accepted != nullptr) prev_accepted[sid] = acc;
            if (prev_commits != nullptr) {
                if (batch_has_trees_) {
                    prev_commits[sid] = batch_commits_[idx];
                } else {
                    kernels::SlotTreeCommit linear{};
                    const int cap =
                        max_tree_nodes > 0
                            ? std::min({acc, max_tree_nodes, kernels::k_max_tree_nodes})
                            : std::min(acc, kernels::k_max_tree_nodes);
                    linear.count = static_cast<int32_t>(cap);
                    for (int k = 0; k < cap; ++k) linear.path[k] = static_cast<int8_t>(k);
                    prev_commits[sid] = linear;
                }
            }
        }
    }

    void init(int max_slots, Stream stream);
    void wait_h2d_done();
    bool is_initialized() const noexcept { return max_slots_ > 0; }
    std::optional<PendingSoloUpload> take_solo(Stream stream);
    std::optional<PendingBatchUpload> take_batch(Stream stream);
    void arm_or_copy_batch_gdn(const nn::BatchRequest& req, const nn::BatchOut& result,
                               int capture_slots, int max_rows, int next_gdn_bank,
                               bool use_batch_tree, int max_tree_nodes,
                               std::span<float* const> conv_bank0,
                               std::span<float* const> conv_bank1,
                               std::size_t conv_slot_stride_elems, std::size_t conv_copy_bytes,
                               Stream stream);

  private:
    void drain_h2d() noexcept {
        if (h2d_in_flight_ && h2d_done_) cuda::drain_teardown(h2d_done_);
        h2d_in_flight_ = false;
    }

    static constexpr std::size_t k_align_bytes = 256;

    cuda::PinnedHost pinned_;
    cuda::Arena dev_;
    cuda::Event h2d_done_;
    bool h2d_in_flight_ = false;
    int max_slots_ = 0;

    kernels::TreeCommit* host_solo_ = nullptr;
    kernels::SlotInput* host_slots_ = nullptr;
    int32_t* host_accepted_ = nullptr;
    kernels::SlotTreeCommit* host_commits_ = nullptr;

    kernels::TreeCommit* dev_solo_ = nullptr;
    kernels::SlotInput* dev_slots_ = nullptr;
    int32_t* dev_accepted_ = nullptr;
    kernels::SlotTreeCommit* dev_commits_ = nullptr;

    bool solo_active_ = false;
    bool batch_active_ = false;
    bool batch_has_trees_ = false;
    int cur_bank_ = 0;
    int batch_bucket_slots_ = 0;
    int batch_active_count_ = 0;
    int batch_max_rows_ = 0;
    int64_t solo_pos0_ = 0;
    kernels::TreeCommit solo_commit_{};
    std::array<kernels::SlotInput, nn::k_max_active_slots> batch_slots_{};
    std::array<int32_t, nn::k_max_active_slots> batch_accepted_{};
    std::array<kernels::SlotTreeCommit, nn::k_max_active_slots> batch_commits_{};
};

}  // namespace seppia::spec
