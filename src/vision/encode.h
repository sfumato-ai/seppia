#pragma once

#include "core/os.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "vision/layout.h"
#include "weights/io/checkpoint.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>

namespace seppia::vision {

struct EncodedImage {
    cuda::DeviceBuffer embeddings;
    int begin_pos = 0;
    int end_pos = 0;
    int merged_h = 0;
    int merged_w = 0;
    int total_tokens = 0;
};

void drain_scratch_teardown(Stream stream) noexcept;

template <class Encoder>
class ScratchScope {
  public:
    ScratchScope(Encoder* encoder, Stream stream, bool release_on_exit = true) noexcept
        : encoder_(encoder), stream_(stream), release_on_exit_(release_on_exit) {}
    ~ScratchScope() noexcept {
        if (release_on_exit_) release();
    }
    ScratchScope(const ScratchScope&) = delete;
    ScratchScope& operator=(const ScratchScope&) = delete;

    void release() noexcept {
        if (encoder_ == nullptr) return;
        if (stream_ != nullptr) drain_scratch_teardown(stream_);
        if constexpr (requires(Encoder& e) { e.release_scratch(); }) {
            encoder_->release_scratch();
        }
        encoder_ = nullptr;
    }

  private:
    Encoder* encoder_ = nullptr;
    Stream stream_ = nullptr;
    bool release_on_exit_ = true;
};

struct StageBuffer {
    std::byte* base = nullptr;
    std::size_t slot_stride_bytes = 0;
    std::size_t total_bytes = 0;

    std::byte* slot(int idx) const noexcept {
        return base != nullptr ? (base + static_cast<std::size_t>(idx) * slot_stride_bytes)
                               : nullptr;
    }
};

struct WeightStorage {
    cuda::PinnedHost host_pinned;
    std::vector<std::byte> host_fallback;
    cuda::DeviceBuffer device_resident;
    std::size_t total_bytes = 0;

    std::byte* alloc_host(std::size_t bytes, const char* note_reason, bool zero_init = false);
    void promote_resident(Stream stream);

    const std::byte* host_base() const noexcept {
        return host_pinned ? static_cast<const std::byte*>(host_pinned.data())
                           : host_fallback.data();
    }
    const std::byte* resident_base() const noexcept {
        return device_resident ? static_cast<const std::byte*>(device_resident.data()) : nullptr;
    }
    bool is_resident() const noexcept { return static_cast<bool>(device_resident); }
};

class LayerStreamer {
  public:
    class [[nodiscard]] Pin {
      public:
        Pin() noexcept = default;
        ~Pin() noexcept;

        Pin(const Pin&) = delete;
        Pin& operator=(const Pin&) = delete;
        Pin(Pin&& other) noexcept;
        Pin& operator=(Pin&& other) noexcept;

        const std::byte* data() const noexcept { return ptr_; }
        explicit operator bool() const noexcept { return ptr_ != nullptr; }

      private:
        friend class LayerStreamer;
        enum class Kind : uint8_t { none = 0, slot0 = 1, slot1 = 2, epilogue = 3, resident = 4 };

        Pin(LayerStreamer* owner, const std::byte* ptr, Kind kind, Stream stream) noexcept;
        void release() noexcept;

        LayerStreamer* owner_ = nullptr;
        const std::byte* ptr_ = nullptr;
        Stream compute_stream_ = nullptr;
        Kind kind_ = Kind::none;
        int uncaught_on_create_ = 0;
    };

    LayerStreamer();
    ~LayerStreamer() noexcept;
    LayerStreamer(const LayerStreamer&) = delete;
    LayerStreamer& operator=(const LayerStreamer&) = delete;

    void drain() noexcept;

    [[nodiscard]] Pin begin_prologue_and_layer0(const WeightStorage& st, const StageBuffer& stage,
                                                std::size_t pro_off, std::size_t pro_bytes,
                                                std::size_t layers_off,
                                                std::size_t layer_stride_bytes, int num_layers,
                                                Stream compute_stream);
    [[nodiscard]] Pin acquire_layer(const WeightStorage& st, int i, int num_layers,
                                    const StageBuffer& stage, std::size_t layers_off,
                                    std::size_t layer_stride_bytes, Stream compute_stream);
    [[nodiscard]] Pin acquire_epilogue(const WeightStorage& st, const StageBuffer& stage,
                                       std::size_t ep_off, std::size_t ep_bytes,
                                       Stream compute_stream);

  private:
    void wait_epilogue_if_recorded();
    void release_pin(Pin::Kind kind, Stream compute_stream) noexcept;
    void check_pending_error();

    cuda::OwnedStream copy_stream_;
    std::array<cuda::Event, 2> h2d_done_;
    std::array<cuda::Event, 2> compute_done_;
    cuda::Event epilogue_done_;
    cudaError_t pending_release_error_ = cudaSuccess;
    bool epilogue_recorded_ = false;
    bool has_active_pin_ = false;
};

const weights::checkpoint::TensorInfo& require_first(const weights::checkpoint::Bundle& b,
                                                     std::initializer_list<std::string_view> names,
                                                     const char* prefix);
std::vector<float> read_f32(const weights::checkpoint::Bundle& b,
                            std::initializer_list<std::string_view> names,
                            std::size_t expected_numel, const char* prefix);
void copy_f32_padded(std::byte* base, std::size_t off, const std::vector<float>& vals,
                     std::size_t padded_count) noexcept;

void quantize_row_8bit(const float* src, std::size_t cols, weights::QuantFormat fmt, uint8_t* dst,
                       float* out_scales) noexcept;
void quantize_row_fp8_per_row(const float* src, std::size_t cols, uint8_t* dst,
                              float& out_row_scale) noexcept;
void quantize_row_mxfp8(const float* src, std::size_t cols, uint8_t* dst, uint8_t* out_ue8m0,
                        float& out_row_scale, float& out_inv_row_scale) noexcept;
void quantize_row_nvfp4(const float* src, std::size_t cols, uint8_t* dst, uint8_t* out_e4m3_scales,
                        float& out_row_scale, float& out_inv_row_scale) noexcept;
void quantize_row_int4(const float* src, std::size_t cols, uint8_t* dst, float* out_group_scales,
                       float& out_row_scale, float& out_inv_row_scale) noexcept;

void pack_matrix(const weights::checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                 std::size_t src_rows, std::size_t src_cols, std::size_t dst_rows,
                 std::size_t dst_cols, weights::QuantFormat fmt, std::byte* dst_w, float* dst_scale,
                 float* dst_row_scale, float* dst_inv_row_scale, const char* prefix);

template <class LoadLayerFn, class LoadEpilogueFn>
void run_parallel_load(int num_layers, LoadLayerFn&& load_layer, LoadEpilogueFn&& load_epilogue) {
    const unsigned n_threads =
        std::min<unsigned>(8u, static_cast<unsigned>(std::max(1, os::effective_cpu_count())));
    std::atomic<int> next_job{0};
    std::mutex err_mu;
    std::exception_ptr err_ptr;
    {
        std::vector<std::jthread> workers;
        workers.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                try {
                    for (;;) {
                        const int job = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (job < num_layers) {
                            load_layer(job);
                        } else if (job == num_layers) {
                            load_epilogue();
                        } else {
                            break;
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err_ptr) err_ptr = std::current_exception();
                }
            });
        }
    }
    if (err_ptr) std::rethrow_exception(err_ptr);
}

}  // namespace seppia::vision
