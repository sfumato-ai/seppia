#pragma once

#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "seppia/types.h"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace seppia::cuda {

struct UploadSlice {
    std::filesystem::path path;
    uint64_t file_offset_bytes = 0;
    std::size_t size_bytes = 0;
    void* dst_dev = nullptr;
    const std::byte* mapped_src = nullptr;
};

struct UploadStats {
    std::size_t bytes = 0;
    double elapsed_s = 0.0;
};

class Uploader {
  public:
    static constexpr int k_bounce_count = 2;
    static constexpr std::size_t k_bounce_bytes = std::size_t{64} << 20;
    static constexpr int k_reader_threads = 4;

    explicit Uploader(std::size_t bounce_bytes = k_bounce_bytes,
                      int reader_threads = k_reader_threads);
    ~Uploader() noexcept;

    Uploader(const Uploader&) = delete;
    Uploader& operator=(const Uploader&) = delete;

    UploadStats upload(std::span<const UploadSlice> slices, Stream stream);

  private:
    using FileHandle = std::intptr_t;
    static constexpr FileHandle k_invalid_file = -1;

    struct ReadTask {
        FileHandle file = k_invalid_file;
        const std::byte* mapped_src = nullptr;
        uint64_t file_offset_bytes = 0;
        std::size_t size_bytes = 0;
        std::byte* bounce_dst = nullptr;
    };

    struct BounceSlot {
        PinnedHost buffer;
        Event dma_done;
        bool inflight = false;
    };

    void worker_main();
    void stop_workers() noexcept;
    void drain_slots(bool is_nothrow);
    void dispatch_reads(std::vector<ReadTask> tasks);

    std::size_t bounce_bytes_ = 0;
    std::array<BounceSlot, k_bounce_count> slots_{};
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    bool stopping_ = false;
    uint64_t generation_ = 0;
    int active_workers_ = 0;
    std::vector<ReadTask> tasks_;
    std::size_t next_task_ = 0;
    std::exception_ptr error_;
};

}  // namespace seppia::cuda
