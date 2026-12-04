#include "core/cuda/uploader.h"

#include "core/cuda/check.h"
#include "core/host/os.h"
#include "core/host/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace seppia::cuda {
namespace {

constexpr std::size_t k_read_stripe_bytes = std::size_t{4} << 20;

struct FdTable {
    std::unordered_map<std::string, os::FileHandle> by_path;

    ~FdTable() noexcept {
        for (auto& [path, fh] : by_path) os::close_file(fh);
    }

    os::FileHandle open_readonly(const std::filesystem::path& path) {
        const std::string key = path.string();
        if (const auto it = by_path.find(key); it != by_path.end()) return it->second;
        const os::FileHandle fh = os::open_readonly(path);
        by_path.emplace(key, fh);
        return fh;
    }
};

struct BatchCopy {
    os::FileHandle file = os::k_invalid_file;
    const std::byte* mapped_src = nullptr;
    uint64_t file_offset_bytes = 0;
    std::size_t bounce_offset_bytes = 0;
    std::size_t size_bytes = 0;
    void* dst_dev = nullptr;
};

}  // namespace

Uploader::Uploader(std::size_t bounce_bytes, int reader_threads) {
    if (bounce_bytes == 0 || reader_threads <= 0) {
        throw std::invalid_argument("cuda::Uploader: bounce_bytes and reader_threads must be positive");
    }

    const std::array<std::size_t, 3> candidates = {
        bounce_bytes,
        std::min(bounce_bytes, std::size_t{16} << 20),
        std::min(bounce_bytes, std::size_t{4} << 20),
    };

    bool allocated = false;
    for (std::size_t size : candidates) {
        std::optional<PinnedHost> b0 = try_pin(size);
        std::optional<PinnedHost> b1 = (b0 && b0->is_pinned()) ? try_pin(size) : std::nullopt;
        if (b0 && b1 && b0->is_pinned() && b1->is_pinned()) {
            slots_[0].buffer = std::move(*b0);
            slots_[1].buffer = std::move(*b1);
            bounce_bytes_ = size;
            allocated = true;
            if (size < bounce_bytes) {
                perf::state().note("uploader_small_bounce", "host RAM tight; reduced upload bounce size");
            }
            break;
        }
    }
    if (!allocated) {
        const std::size_t fallback_bytes = candidates.back();
        slots_[0].buffer = PinnedHost::unpinned(fallback_bytes);
        slots_[1].buffer = PinnedHost::unpinned(fallback_bytes);
        bounce_bytes_ = fallback_bytes;
        perf::state().note("uploader_pageable", "pinned_alloc_failed");
    }

    for (BounceSlot& slot : slots_) {
        slot.dma_done = Event::create(cudaEventDisableTiming);
    }

    workers_.reserve(static_cast<std::size_t>(reader_threads));
    try {
        for (int i = 0; i < reader_threads; ++i) {
            workers_.emplace_back([this] { worker_main(); });
        }
    } catch (...) {
        stop_workers();
        throw;
    }
}

void Uploader::stop_workers() noexcept {
    {
        std::lock_guard lock(mu_);
        stopping_ = true;
    }
    work_cv_.notify_all();
    for (std::thread& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void Uploader::drain_slots(bool is_nothrow) {
    for (BounceSlot& slot : slots_) {
        if (!slot.inflight) continue;
        if (is_nothrow) {
            slot.dma_done.sync_noexcept();
        } else {
            slot.dma_done.sync();
        }
        slot.inflight = false;
    }
}

Uploader::~Uploader() noexcept {
    stop_workers();
    drain_slots(true);
}

void Uploader::worker_main() {
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock lock(mu_);
            work_cv_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
        }
        try {
            for (;;) {
                ReadTask task{};
                {
                    std::lock_guard lock(mu_);
                    if (error_ || next_task_ >= tasks_.size()) break;
                    task = tasks_[next_task_++];
                }
                if (task.file != os::k_invalid_file) {
                    os::pread_all(task.file, task.file_offset_bytes, task.size_bytes, task.bounce_dst);
                } else {
                    std::memcpy(task.bounce_dst, task.mapped_src + task.file_offset_bytes,
                                task.size_bytes);
                }
            }
        } catch (...) {
            std::lock_guard lock(mu_);
            if (!error_) error_ = std::current_exception();
        }
        {
            std::lock_guard lock(mu_);
            if (--active_workers_ == 0) done_cv_.notify_all();
        }
    }
}

void Uploader::dispatch_reads(std::vector<ReadTask> tasks) {
    if (tasks.empty()) return;
    std::exception_ptr err;
    {
        std::unique_lock lock(mu_);
        tasks_ = std::move(tasks);
        next_task_ = 0;
        error_ = nullptr;
        active_workers_ = static_cast<int>(workers_.size());
        ++generation_;
        work_cv_.notify_all();
        done_cv_.wait(lock, [this] { return active_workers_ == 0; });
        tasks_.clear();
        err = std::exchange(error_, nullptr);
    }
    if (err) std::rethrow_exception(err);
}

UploadStats Uploader::upload(std::span<const UploadSlice> slices, Stream stream) {
    perf::Range range("uploader::upload");
    const auto t0 = std::chrono::steady_clock::now();

    FdTable fds;
    std::vector<std::vector<BatchCopy>> batches;
    std::vector<BatchCopy> current;
    std::size_t current_bytes = 0;
    UploadStats stats{};

    for (const UploadSlice& s : slices) {
        if (s.size_bytes == 0) continue;
        if (s.dst_dev == nullptr) {
            throw std::invalid_argument("cuda::Uploader::upload: null device destination");
        }
        if (s.path.empty() && s.mapped_src == nullptr) {
            throw std::invalid_argument("cuda::Uploader::upload: slice needs file path or mapped_src");
        }
        const os::FileHandle fh = s.path.empty() ? os::k_invalid_file : fds.open_readonly(s.path);
        std::size_t done = 0;
        while (done < s.size_bytes) {
            if (current_bytes == bounce_bytes_) {
                batches.push_back(std::move(current));
                current.clear();
                current_bytes = 0;
            }
            const std::size_t take = std::min(s.size_bytes - done, bounce_bytes_ - current_bytes);
            current.push_back(BatchCopy{
                fh,
                s.mapped_src,
                s.file_offset_bytes + done,
                current_bytes,
                take,
                static_cast<std::byte*>(s.dst_dev) + done,
            });
            current_bytes += take;
            done += take;
        }
        stats.bytes += s.size_bytes;
    }
    if (!current.empty()) batches.push_back(std::move(current));
    if (batches.empty()) return stats;

    try {
        for (std::size_t b = 0; b < batches.size(); ++b) {
            BounceSlot& slot = slots_[b % static_cast<std::size_t>(k_bounce_count)];
            if (slot.inflight) {
                slot.dma_done.sync();
                slot.inflight = false;
            }
            std::vector<ReadTask> reads;
            for (const BatchCopy& copy : batches[b]) {
                for (std::size_t off = 0; off < copy.size_bytes; off += k_read_stripe_bytes) {
                    const std::size_t len = std::min(k_read_stripe_bytes, copy.size_bytes - off);
                    reads.push_back(ReadTask{
                        copy.file,
                        copy.mapped_src,
                        copy.file_offset_bytes + off,
                        len,
                        slot.buffer.data() + copy.bounce_offset_bytes + off,
                    });
                }
            }
            dispatch_reads(std::move(reads));

            for (const BatchCopy& copy : batches[b]) {
                CUDA_CHECK(cudaMemcpyAsync(copy.dst_dev,
                                           slot.buffer.data() + copy.bounce_offset_bytes,
                                           copy.size_bytes, cudaMemcpyHostToDevice, stream));
            }
            slot.dma_done.record(stream);
            slot.inflight = true;
        }
        drain_slots(false);
    } catch (...) {
        drain_slots(true);
        drain_teardown(stream);
        throw;
    }

    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

}  // namespace seppia::cuda
