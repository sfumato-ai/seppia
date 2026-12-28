#include "spec/pending_commits.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "weights/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace seppia::spec {

void PendingCommits::init(int max_slots, Stream stream) {
    const int capped = std::clamp(max_slots, 1, models::k_max_active_slots);
    if (max_slots_ >= capped) return;

    Bump b = Bump::measure();
    const std::size_t off_solo = weights::bump_offset(b, sizeof(kernels::TreeCommit), k_align_bytes);
    const std::size_t off_slots = weights::bump_offset(
        b, static_cast<std::size_t>(capped) * sizeof(kernels::SlotInput), k_align_bytes);
    const std::size_t off_acc = weights::bump_offset(
        b, static_cast<std::size_t>(capped) * sizeof(int32_t), k_align_bytes);
    const std::size_t off_commits = weights::bump_offset(
        b, static_cast<std::size_t>(capped) * sizeof(kernels::SlotTreeCommit), k_align_bytes);
    const std::size_t total_bytes = b.used_bytes(k_align_bytes);

    cuda::Arena next_dev;
    next_dev.resize(total_bytes, stream);
    auto pin = cuda::try_pin(total_bytes, os::host_pin_headroom_bytes(), nullptr, "unpinned_host");
    if (!pin.has_value()) {
        perf::state().note("unpinned_host",
                           "spec::PendingCommits staging fell back to pageable memory");
    }
    cuda::PinnedHost next_pinned =
        pin.has_value() ? std::move(*pin) : cuda::PinnedHost::unpinned(total_bytes);
    std::memset(next_pinned.data(), 0, total_bytes);
    cuda::Event next_ev = cuda::Event::create();

    drain_h2d();
    dev_ = std::move(next_dev);
    pinned_ = std::move(next_pinned);
    h2d_done_ = std::move(next_ev);
    max_slots_ = capped;

    std::byte* const hbase = pinned_.data();
    std::byte* const dbase = static_cast<std::byte*>(dev_.data());
    host_solo_ = reinterpret_cast<kernels::TreeCommit*>(hbase + off_solo);
    host_slots_ = reinterpret_cast<kernels::SlotInput*>(hbase + off_slots);
    host_accepted_ = reinterpret_cast<int32_t*>(hbase + off_acc);
    host_commits_ = reinterpret_cast<kernels::SlotTreeCommit*>(hbase + off_commits);

    dev_solo_ = reinterpret_cast<kernels::TreeCommit*>(dbase + off_solo);
    dev_slots_ = reinterpret_cast<kernels::SlotInput*>(dbase + off_slots);
    dev_accepted_ = reinterpret_cast<int32_t*>(dbase + off_acc);
    dev_commits_ = reinterpret_cast<kernels::SlotTreeCommit*>(dbase + off_commits);
}

void PendingCommits::wait_h2d_done() {
    if (h2d_in_flight_ && h2d_done_) {
        cuda::sync_stage(h2d_done_);
        h2d_in_flight_ = false;
    }
}

std::optional<PendingSoloUpload> PendingCommits::take_solo(Stream stream) {
    if (!solo_active_) return std::nullopt;
    const int bank = cur_bank_ & 1;
    const int64_t pos0 = solo_pos0_;
    const kernels::TreeCommit commit = solo_commit_;
    reset();
    if (commit.count <= 0) return std::nullopt;

    SEPPIA_CHECK(max_slots_ > 0, "spec::PendingCommits::take_solo: not initialized");
    wait_h2d_done();
    *host_solo_ = commit;
    CUDA_CHECK(cudaMemcpyAsync(dev_solo_, host_solo_, sizeof(kernels::TreeCommit),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    h2d_done_.record(stream);
    h2d_in_flight_ = true;
    return PendingSoloUpload{
        .commit_dev = dev_solo_,
        .bank = bank,
        .pos0 = pos0,
        .count = commit.count,
    };
}

std::optional<PendingBatchUpload> PendingCommits::take_batch(Stream stream) {
    if (!batch_active_) return std::nullopt;
    const bool has_trees = batch_has_trees_;
    const int bank = cur_bank_ & 1;
    const int bucket_slots = batch_bucket_slots_;
    const int active_count = batch_active_count_;
    const int max_rows = batch_max_rows_;
    std::array<kernels::SlotInput, models::k_max_active_slots> slots{};
    std::array<int32_t, models::k_max_active_slots> accepted{};
    std::array<kernels::SlotTreeCommit, models::k_max_active_slots> commits{};
    if (bucket_slots > 0) {
        const auto n = static_cast<std::size_t>(bucket_slots);
        for (std::size_t i = 0; i < n; ++i) {
            slots[i] = batch_slots_[i];
            accepted[i] = batch_accepted_[i];
            if (has_trees) commits[i] = batch_commits_[i];
        }
    }
    reset();
    if (bucket_slots <= 0) return std::nullopt;

    SEPPIA_CHECK(max_slots_ > 0, "spec::PendingCommits::take_batch: not initialized");
    SEPPIA_CHECK(bucket_slots <= max_slots_,
                 "spec::PendingCommits::take_batch: bucket_slots out of range");
    wait_h2d_done();

    const auto n = static_cast<std::size_t>(bucket_slots);
    std::memcpy(host_slots_, slots.data(), n * sizeof(kernels::SlotInput));
    std::memcpy(host_accepted_, accepted.data(), n * sizeof(int32_t));
    auto s = static_cast<cudaStream_t>(stream);
    CUDA_CHECK(cudaMemcpyAsync(dev_slots_, host_slots_, n * sizeof(kernels::SlotInput),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(dev_accepted_, host_accepted_, n * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    const kernels::SlotTreeCommit* commits_dev = nullptr;
    if (has_trees) {
        std::memcpy(host_commits_, commits.data(), n * sizeof(kernels::SlotTreeCommit));
        CUDA_CHECK(cudaMemcpyAsync(dev_commits_, host_commits_, n * sizeof(kernels::SlotTreeCommit),
                                   cudaMemcpyHostToDevice, s));
        commits_dev = dev_commits_;
    }
    h2d_done_.record(stream);
    h2d_in_flight_ = true;

    return PendingBatchUpload{
        .slots_dev = dev_slots_,
        .accepted_dev = dev_accepted_,
        .commits_dev = commits_dev,
        .bank = bank,
        .bucket_slots = bucket_slots,
        .active_count = active_count,
        .max_rows = max_rows,
        .has_trees = commits_dev != nullptr,
        .host_slots = std::span<const kernels::SlotInput>(host_slots_, n),
        .host_accepted = std::span<const int32_t>(host_accepted_, n),
    };
}

void PendingCommits::arm_or_copy_batch_gdn(
    const models::BatchRequest& req, const models::BatchResult& result, int capture_slots,
    int max_rows, int next_gdn_bank, bool use_batch_tree, int max_tree_nodes,
    std::span<float* const> conv_bank0, std::span<float* const> conv_bank1,
    std::size_t conv_slot_stride_elems, std::size_t conv_copy_bytes, Stream stream) {
    if (conv_bank0.empty()) return;
    std::array<kernels::SlotInput, models::k_max_active_slots> p_slots{};
    std::array<int32_t, models::k_max_active_slots> p_acc{};
    std::array<kernels::SlotTreeCommit, models::k_max_active_slots> p_commits{};
    bool any_accepted = false;
    const int capped_slots = std::clamp(capture_slots, 0, models::k_max_active_slots);
    for (int b = 0; b < capped_slots; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        if (b < req.active_slots) {
            p_slots[bu] = req.slots[bu];
            const int32_t acc = b < static_cast<int>(result.slot_accepted_tokens.size())
                                    ? result.slot_accepted_tokens[bu]
                                    : 0;
            p_acc[bu] = acc;
            if (use_batch_tree && b < static_cast<int>(result.slot_tree_commits.size())) {
                p_commits[bu] = result.slot_tree_commits[bu];
            } else {
                kernels::SlotTreeCommit lin{};
                lin.count = static_cast<decltype(lin.count)>(std::min(acc, max_tree_nodes));
                for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                    lin.path[j] = static_cast<int8_t>(j);
                }
                p_commits[bu] = lin;
            }
            if (p_slots[bu].slot_id >= 0 && acc > 0) any_accepted = true;
        } else {
            p_slots[bu] = kernels::SlotInput{};
            p_slots[bu].slot_id = -1;
        }
    }
    if (any_accepted) {
        const auto n = static_cast<std::size_t>(capped_slots);
        arm_batch(next_gdn_bank, capped_slots, req.active_slots, use_batch_tree, max_rows,
                  std::span<const kernels::SlotInput>(p_slots.data(), n),
                  std::span<const int32_t>(p_acc.data(), n),
                  use_batch_tree ? std::span<const kernels::SlotTreeCommit>(p_commits.data(), n)
                                 : std::span<const kernels::SlotTreeCommit>{});
        return;
    }
    if (next_gdn_bank == 1) {
        const std::size_t n_layers = std::min(conv_bank0.size(), conv_bank1.size());
        for (int b = 0; b < req.active_slots; ++b) {
            const int32_t slot_id = req.slots[static_cast<std::size_t>(b)].slot_id;
            if (slot_id < 0) continue;
            const std::size_t off = static_cast<std::size_t>(slot_id) * conv_slot_stride_elems;
            for (std::size_t g = 0; g < n_layers; ++g) {
                CUDA_CHECK(cudaMemcpyAsync(conv_bank0[g] + off, conv_bank1[g] + off,
                                           conv_copy_bytes, cudaMemcpyDeviceToDevice,
                                           static_cast<cudaStream_t>(stream)));
            }
        }
    }
    reset();
}

}  // namespace seppia::spec
