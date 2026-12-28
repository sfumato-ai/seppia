#include "models/common/spec/pending_commits.h"

#include "cuda/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "weights/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace seppia::models::spec {

struct PendingCommitStaging {
    static constexpr std::size_t k_align_bytes = 256;

    cuda::PinnedHost pinned;
    cuda::Arena dev;
    cuda::Event h2d_done;
    bool h2d_in_flight = false;
    int max_slots = 0;

    kernels::TreeCommit* host_solo = nullptr;
    kernels::SlotInput* host_slots = nullptr;
    int32_t* host_accepted = nullptr;
    kernels::SlotTreeCommit* host_commits = nullptr;

    kernels::TreeCommit* dev_solo = nullptr;
    kernels::SlotInput* dev_slots = nullptr;
    int32_t* dev_accepted = nullptr;
    kernels::SlotTreeCommit* dev_commits = nullptr;

    ~PendingCommitStaging() noexcept {
        if (h2d_in_flight && h2d_done) {
            cuda::drain_teardown(h2d_done);
        }
        h2d_in_flight = false;
    }

    void wait_h2d_done() {
        if (h2d_in_flight && h2d_done) {
            cuda::sync_stage(h2d_done);
            h2d_in_flight = false;
        }
    }
};

namespace {

void destroy_pending_staging(PendingCommitStaging* ptr) noexcept { delete ptr; }

}  // namespace

void PendingCommits::init(int max_slots, Stream stream) {
    const int capped = std::clamp(max_slots, 1, k_max_active_slots);
    if (staging_ != nullptr && staging_->max_slots >= capped) return;

    auto next = std::make_unique<PendingCommitStaging>();
    next->max_slots = capped;

    Bump b = Bump::measure();
    const std::size_t off_solo =
        weights::bump_offset(b, sizeof(kernels::TreeCommit), PendingCommitStaging::k_align_bytes);
    const std::size_t off_slots = weights::bump_offset(
        b, static_cast<std::size_t>(capped) * sizeof(kernels::SlotInput),
        PendingCommitStaging::k_align_bytes);
    const std::size_t off_acc = weights::bump_offset(
        b, static_cast<std::size_t>(capped) * sizeof(int32_t),
        PendingCommitStaging::k_align_bytes);
    const std::size_t off_commits = weights::bump_offset(
        b, static_cast<std::size_t>(capped) * sizeof(kernels::SlotTreeCommit),
        PendingCommitStaging::k_align_bytes);
    const std::size_t total_bytes = b.used_bytes(PendingCommitStaging::k_align_bytes);

    next->dev.resize(total_bytes, stream);
    auto pin = cuda::try_pin(total_bytes, os::host_pin_headroom_bytes(), nullptr,
                             "unpinned_host");
    if (!pin.has_value()) {
        perf::state().note("unpinned_host",
                           "spec::PendingCommits staging fell back to pageable memory");
    }
    next->pinned =
        pin.has_value() ? std::move(*pin) : cuda::PinnedHost::unpinned(total_bytes);
    std::memset(next->pinned.data(), 0, total_bytes);
    next->h2d_done = cuda::Event::create();

    std::byte* const hbase = next->pinned.data();
    std::byte* const dbase = static_cast<std::byte*>(next->dev.data());
    next->host_solo = reinterpret_cast<kernels::TreeCommit*>(hbase + off_solo);
    next->host_slots = reinterpret_cast<kernels::SlotInput*>(hbase + off_slots);
    next->host_accepted = reinterpret_cast<int32_t*>(hbase + off_acc);
    next->host_commits = reinterpret_cast<kernels::SlotTreeCommit*>(hbase + off_commits);

    next->dev_solo = reinterpret_cast<kernels::TreeCommit*>(dbase + off_solo);
    next->dev_slots = reinterpret_cast<kernels::SlotInput*>(dbase + off_slots);
    next->dev_accepted = reinterpret_cast<int32_t*>(dbase + off_acc);
    next->dev_commits = reinterpret_cast<kernels::SlotTreeCommit*>(dbase + off_commits);

    release_staging();
    staging_ = next.release();
    destroy_staging_ = &destroy_pending_staging;
}

void PendingCommits::wait_h2d_done() {
    if (staging_ != nullptr) staging_->wait_h2d_done();
}

PendingSoloUpload PendingCommits::upload_solo(Stream stream, int bank,
                                              const kernels::TreeCommit& commit, int64_t pos0) {
    SEPPIA_CHECK(staging_ != nullptr, "spec::PendingCommits::upload_solo: not initialized");
    staging_->wait_h2d_done();
    *staging_->host_solo = commit;
    CUDA_CHECK(cudaMemcpyAsync(staging_->dev_solo, staging_->host_solo, sizeof(kernels::TreeCommit),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    staging_->h2d_done.record(stream);
    staging_->h2d_in_flight = true;
    return PendingSoloUpload{
        .commit_dev = staging_->dev_solo,
        .bank = bank,
        .pos0 = pos0,
        .count = commit.count,
    };
}

PendingBatchUpload PendingCommits::upload_batch(Stream stream, int bank, int bucket_slots,
                                                int active_count, int max_rows, bool has_trees,
                                                std::span<const kernels::SlotInput> slots,
                                                std::span<const int32_t> accepted,
                                                std::span<const kernels::SlotTreeCommit> commits) {
    SEPPIA_CHECK(staging_ != nullptr, "spec::PendingCommits::upload_batch: not initialized");
    SEPPIA_CHECK(bucket_slots > 0 && bucket_slots <= staging_->max_slots,
                 "spec::PendingCommits::upload_batch: bucket_slots out of range");
    staging_->wait_h2d_done();

    const auto n = static_cast<std::size_t>(bucket_slots);
    std::memcpy(staging_->host_slots, slots.data(), n * sizeof(kernels::SlotInput));
    std::memcpy(staging_->host_accepted, accepted.data(), n * sizeof(int32_t));
    auto s = static_cast<cudaStream_t>(stream);
    CUDA_CHECK(cudaMemcpyAsync(staging_->dev_slots, staging_->host_slots,
                               n * sizeof(kernels::SlotInput), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(staging_->dev_accepted, staging_->host_accepted,
                               n * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    const kernels::SlotTreeCommit* commits_dev = nullptr;
    if (has_trees && !commits.empty()) {
        std::memcpy(staging_->host_commits, commits.data(), n * sizeof(kernels::SlotTreeCommit));
        CUDA_CHECK(cudaMemcpyAsync(staging_->dev_commits, staging_->host_commits,
                                   n * sizeof(kernels::SlotTreeCommit), cudaMemcpyHostToDevice, s));
        commits_dev = staging_->dev_commits;
    }
    staging_->h2d_done.record(stream);
    staging_->h2d_in_flight = true;

    return PendingBatchUpload{
        .slots_dev = staging_->dev_slots,
        .accepted_dev = staging_->dev_accepted,
        .commits_dev = commits_dev,
        .bank = bank,
        .bucket_slots = bucket_slots,
        .active_count = active_count,
        .max_rows = max_rows,
        .has_trees = commits_dev != nullptr,
        .host_slots = std::span<const kernels::SlotInput>(staging_->host_slots, n),
        .host_accepted = std::span<const int32_t>(staging_->host_accepted, n),
    };
}

}  // namespace seppia::models::spec
