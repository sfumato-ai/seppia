#pragma once

#include "core/admission.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/stream.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::cuda {

enum class PinMode : uint8_t {
    require_pinned = 0,
    allow_unpinned = 1,
    allow_empty = 2,
};

template <class T = std::byte>
class PinnedRing;

template <class T = std::byte>
class [[nodiscard]] DmaSlot {
  public:
    static_assert(std::is_trivially_copyable_v<T>);

    DmaSlot() noexcept = default;
    ~DmaSlot() noexcept { release(); }

    DmaSlot(const DmaSlot&) = delete;
    DmaSlot& operator=(const DmaSlot&) = delete;

    DmaSlot(DmaSlot&& other) noexcept
        : ring_(std::exchange(other.ring_, nullptr)),
          slot_(std::exchange(other.slot_, 0)),
          stream_(std::exchange(other.stream_, nullptr)),
          state_(std::exchange(other.state_, State::empty)) {}

    DmaSlot& operator=(DmaSlot&& other) noexcept {
        if (this != &other) {
            release();
            ring_ = std::exchange(other.ring_, nullptr);
            slot_ = std::exchange(other.slot_, 0);
            stream_ = std::exchange(other.stream_, nullptr);
            state_ = std::exchange(other.state_, State::empty);
        }
        return *this;
    }

    std::span<T> span() noexcept {
        if (ring_ == nullptr) return {};
        return {data(), size()};
    }

    T* data() noexcept {
        if (ring_ == nullptr) return nullptr;
        return reinterpret_cast<T*>(ring_->slot_bytes_ptr(slot_));
    }

    std::size_t size() const noexcept { return ring_ != nullptr ? ring_->slot_elems() : 0; }
    std::size_t size_bytes() const noexcept { return ring_ != nullptr ? ring_->slot_bytes() : 0; }
    std::size_t slot_index() const noexcept { return slot_; }
    explicit operator bool() const noexcept { return ring_ != nullptr; }

    void enqueue_h2d_bytes(void* dst_dev, std::size_t nbytes, Stream stream,
                           std::size_t src_offset_bytes = 0) {
        require_active("enqueue_h2d_bytes", src_offset_bytes, nbytes);
        if (nbytes == 0) return;
        SEPPIA_CHECK(dst_dev != nullptr, "cuda::DmaSlot::enqueue_h2d_bytes: null dst_dev");
        require_uncaptured(stream, "enqueue_h2d_bytes");
        DeviceGuard guard(ring_->device());
        state_ = State::queued;
        stream_ = stream;
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, ring_->slot_bytes_ptr(slot_) + src_offset_bytes,
                                   nbytes, cudaMemcpyHostToDevice, stream));
    }

    void enqueue_h2d(void* dst_dev, std::size_t count_elems, Stream stream,
                     std::size_t src_offset_elems = 0) {
        enqueue_h2d_bytes(dst_dev, checked::mul(count_elems, sizeof(T)), stream,
                          checked::mul(src_offset_elems, sizeof(T)));
    }

    void enqueue_2d_h2d_bytes(void* dst_dev, std::size_t dst_pitch_bytes, std::size_t row_bytes,
                              std::size_t rows, Stream stream, std::size_t src_offset_bytes = 0) {
        const std::size_t nbytes = checked::mul(row_bytes, rows);
        require_active("enqueue_2d_h2d_bytes", src_offset_bytes, nbytes);
        if (nbytes == 0) return;
        SEPPIA_CHECK(dst_dev != nullptr, "cuda::DmaSlot::enqueue_2d_h2d_bytes: null dst_dev");
        require_uncaptured(stream, "enqueue_2d_h2d_bytes");
        DeviceGuard guard(ring_->device());
        state_ = State::queued;
        stream_ = stream;
        CUDA_CHECK(cudaMemcpy2DAsync(dst_dev, dst_pitch_bytes,
                                     ring_->slot_bytes_ptr(slot_) + src_offset_bytes, row_bytes,
                                     row_bytes, rows, cudaMemcpyHostToDevice, stream));
    }

    void enqueue_d2h_bytes(const void* src_dev, std::size_t nbytes, Stream stream,
                           std::size_t dst_offset_bytes = 0) {
        require_active("enqueue_d2h_bytes", dst_offset_bytes, nbytes);
        if (nbytes == 0) return;
        SEPPIA_CHECK(src_dev != nullptr, "cuda::DmaSlot::enqueue_d2h_bytes: null src_dev");
        require_uncaptured(stream, "enqueue_d2h_bytes");
        DeviceGuard guard(ring_->device());
        state_ = State::queued;
        stream_ = stream;
        CUDA_CHECK(cudaMemcpyAsync(ring_->slot_bytes_ptr(slot_) + dst_offset_bytes, src_dev,
                                   nbytes, cudaMemcpyDeviceToHost, stream));
    }

    void enqueue_d2h(const void* src_dev, std::size_t count_elems, Stream stream,
                     std::size_t dst_offset_elems = 0) {
        enqueue_d2h_bytes(src_dev, checked::mul(count_elems, sizeof(T)), stream,
                          checked::mul(dst_offset_elems, sizeof(T)));
    }

    void enqueue_2d_d2h_bytes(const void* src_dev, std::size_t src_pitch_bytes,
                              std::size_t row_bytes, std::size_t rows, Stream stream,
                              std::size_t dst_offset_bytes = 0) {
        const std::size_t nbytes = checked::mul(row_bytes, rows);
        require_active("enqueue_2d_d2h_bytes", dst_offset_bytes, nbytes);
        if (nbytes == 0) return;
        SEPPIA_CHECK(src_dev != nullptr, "cuda::DmaSlot::enqueue_2d_d2h_bytes: null src_dev");
        require_uncaptured(stream, "enqueue_2d_d2h_bytes");
        DeviceGuard guard(ring_->device());
        state_ = State::queued;
        stream_ = stream;
        CUDA_CHECK(cudaMemcpy2DAsync(ring_->slot_bytes_ptr(slot_) + dst_offset_bytes, row_bytes,
                                     src_dev, src_pitch_bytes, row_bytes, rows,
                                     cudaMemcpyDeviceToHost, stream));
    }

    void commit(Stream stream) {
        SEPPIA_CHECK(ring_ != nullptr, "cuda::DmaSlot::commit: empty slot");
        require_uncaptured(stream, "commit");
        PinnedRing<T>* const owner = ring_;
        const std::size_t idx = slot_;
        try {
            DeviceGuard guard(owner->device());
            owner->record_slot_event(idx, stream);
            owner->release_lease(idx);
            ring_ = nullptr;
            stream_ = nullptr;
            state_ = State::committed;
        } catch (...) {
            NothrowDeviceGuard guard(owner->device());
            drain_teardown(stream);
            owner->clear_slot_armed(idx);
            owner->release_lease(idx);
            ring_ = nullptr;
            stream_ = nullptr;
            state_ = State::empty;
            throw;
        }
    }

    void copy_h2d_bytes_and_commit(void* dst_dev, std::size_t nbytes, Stream stream,
                                   std::size_t src_offset_bytes = 0) {
        enqueue_h2d_bytes(dst_dev, nbytes, stream, src_offset_bytes);
        commit(stream);
    }

    void copy_h2d_and_commit(void* dst_dev, std::size_t count_elems, Stream stream,
                             std::size_t src_offset_elems = 0) {
        enqueue_h2d(dst_dev, count_elems, stream, src_offset_elems);
        commit(stream);
    }

    void copy_2d_h2d_bytes_and_commit(void* dst_dev, std::size_t dst_pitch_bytes,
                                      std::size_t row_bytes, std::size_t rows, Stream stream) {
        enqueue_2d_h2d_bytes(dst_dev, dst_pitch_bytes, row_bytes, rows, stream);
        commit(stream);
    }

    void copy_d2h_bytes_and_commit(const void* src_dev, std::size_t nbytes, Stream stream,
                                   std::size_t dst_offset_bytes = 0) {
        enqueue_d2h_bytes(src_dev, nbytes, stream, dst_offset_bytes);
        commit(stream);
    }

    void copy_d2h_and_commit(const void* src_dev, std::size_t count_elems, Stream stream,
                             std::size_t dst_offset_elems = 0) {
        enqueue_d2h(src_dev, count_elems, stream, dst_offset_elems);
        commit(stream);
    }

    void copy_2d_d2h_bytes_and_commit(const void* src_dev, std::size_t src_pitch_bytes,
                                      std::size_t row_bytes, std::size_t rows, Stream stream) {
        enqueue_2d_d2h_bytes(src_dev, src_pitch_bytes, row_bytes, rows, stream);
        commit(stream);
    }

    void wait_download() {
        SEPPIA_CHECK(ring_ != nullptr, "cuda::DmaSlot::wait_download: empty slot");
        if (state_ == State::queued) {
            DeviceGuard guard(ring_->device());
            sync_download(stream_);
            state_ = State::acquired;
            stream_ = nullptr;
        }
    }

    void release() noexcept {
        if (ring_ == nullptr) return;
        PinnedRing<T>* const owner = std::exchange(ring_, nullptr);
        const std::size_t idx = std::exchange(slot_, 0);
        const Stream pending_stream = std::exchange(stream_, nullptr);
        const State prev = std::exchange(state_, State::empty);
        if (prev == State::queued && pending_stream != nullptr) {
            NothrowDeviceGuard guard(owner->device());
            drain_teardown(pending_stream);
            owner->clear_slot_armed(idx);
        }
        owner->release_lease(idx);
    }

  private:
    friend class PinnedRing<T>;

    enum class State : uint8_t { empty = 0, acquired = 1, queued = 2, committed = 3 };

    DmaSlot(PinnedRing<T>* ring, std::size_t slot) noexcept
        : ring_(ring), slot_(slot), state_(State::acquired) {}

    void require_active(const char* op, std::size_t offset_bytes, std::size_t nbytes) const {
        SEPPIA_CHECK(ring_ != nullptr, std::string("cuda::DmaSlot::") + op + ": empty slot");
        const std::size_t cap = ring_->slot_bytes();
        if (offset_bytes > cap || nbytes > cap - offset_bytes) {
            throw std::out_of_range(std::string("cuda::DmaSlot::") + op + ": range out of bounds");
        }
    }

    static void require_uncaptured(Stream stream, const char* op) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone) {
            throw std::logic_error(std::string("cuda::DmaSlot::") + op +
                                   ": cannot stage host DMA during stream capture");
        }
    }

    PinnedRing<T>* ring_ = nullptr;
    std::size_t slot_ = 0;
    Stream stream_ = nullptr;
    State state_ = State::empty;
};

template <class T>
class PinnedRing {
  public:
    static_assert(std::is_trivially_copyable_v<T>);

    PinnedRing() noexcept = default;
    ~PinnedRing() noexcept { reset(); }

    PinnedRing(const PinnedRing&) = delete;
    PinnedRing& operator=(const PinnedRing&) = delete;

    PinnedRing(PinnedRing&& other) noexcept
        : device_(std::exchange(other.device_, -1)),
          slot_elems_(std::exchange(other.slot_elems_, 0)),
          slots_(std::move(other.slots_)),
          cursor_(std::exchange(other.cursor_, 0)) {}

    PinnedRing& operator=(PinnedRing&& other) noexcept {
        if (this != &other) {
            reset();
            device_ = std::exchange(other.device_, -1);
            slot_elems_ = std::exchange(other.slot_elems_, 0);
            slots_ = std::move(other.slots_);
            cursor_ = std::exchange(other.cursor_, 0);
        }
        return *this;
    }

    static PinnedRing create(std::size_t slot_count, std::size_t slot_elems, int device_id = -1,
                             PinMode mode = PinMode::require_pinned,
                             std::size_t headroom_bytes = 0,
                             const char* perf_key = "host_pin_pageable",
                             std::string* error_out = nullptr) {
        if (error_out != nullptr) error_out->clear();
        if (slot_count == 0 || slot_elems == 0) return {};
        const std::size_t bytes = checked::mul(slot_elems, sizeof(T));
        int target_device = device_id;
        if (target_device < 0) CUDA_CHECK(cudaGetDevice(&target_device));
        DeviceGuard guard(target_device);

        const std::size_t effective_headroom =
            headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes();
        PinnedRing ring;
        ring.device_ = target_device;
        ring.slot_elems_ = slot_elems;
        ring.slots_.reserve(slot_count);

        for (std::size_t i = 0; i < slot_count; ++i) {
            std::optional<PinnedHost> pinned =
                try_pin(bytes, effective_headroom, error_out, perf_key);
            PinnedHost buf;
            if (pinned.has_value() && pinned->is_pinned()) {
                buf = std::move(*pinned);
            } else if (mode == PinMode::require_pinned) {
                throw admission::Exhausted(admission::Resource{admission::ResourceKind::pin},
                                           "cuda::PinnedRing::create");
            } else if (mode == PinMode::allow_empty) {
                ring.reset();
                return {};
            } else {
                buf = PinnedHost::unpinned(bytes);
            }
            Slot s{};
            s.buf = std::move(buf);
            s.done = Event::create(cudaEventDisableTiming);
            ring.slots_.push_back(std::move(s));
        }
        return ring;
    }

    void ensure_capacity(std::size_t slot_count, std::size_t slot_elems, int device_id = -1,
                         PinMode mode = PinMode::allow_unpinned, std::size_t headroom_bytes = 0,
                         const char* perf_key = "host_pin_pageable",
                         std::string* error_out = nullptr) {
        if (slots_.size() == slot_count && slot_elems_ >= slot_elems &&
            (device_id < 0 || device_ == device_id)) {
            return;
        }
        drain_all();
        *this = create(slot_count, slot_elems, device_id >= 0 ? device_id : device_, mode,
                       headroom_bytes, perf_key, error_out);
    }

    [[nodiscard]] DmaSlot<T> acquire() {
        SEPPIA_CHECK(!slots_.empty(), "cuda::PinnedRing::acquire: empty ring");
        const std::size_t idx = cursor_ % slots_.size();
        Slot& s = slots_[idx];
        SEPPIA_CHECK(!s.leased, "cuda::PinnedRing::acquire: slot already leased");
        if (s.armed) {
            DeviceGuard guard(device_);
            sync_stage(s.done);
            s.armed = false;
        }
        s.leased = true;
        cursor_ = (idx + 1) % slots_.size();
        return DmaSlot<T>(this, idx);
    }

    [[nodiscard]] std::vector<DmaSlot<T>> acquire_batch(std::size_t count) {
        SEPPIA_CHECK(!slots_.empty(), "cuda::PinnedRing::acquire_batch: empty ring");
        const std::size_t take = std::min(count, slots_.size());
        std::vector<DmaSlot<T>> out;
        out.reserve(take);
        for (std::size_t i = 0; i < take; ++i) {
            out.push_back(acquire());
        }
        return out;
    }

    std::span<const T> wait_slot_read(std::size_t idx) {
        SEPPIA_CHECK(idx < slots_.size(), "cuda::PinnedRing::wait_slot_read: index out of range");
        Slot& s = slots_[idx];
        SEPPIA_CHECK(!s.leased, "cuda::PinnedRing::wait_slot_read: slot is leased");
        if (s.armed) {
            DeviceGuard guard(device_);
            sync_download(s.done);
            s.armed = false;
        }
        return {reinterpret_cast<const T*>(s.buf.data()), slot_elems_};
    }

    std::size_t ready_count() const noexcept {
        if (slots_.empty()) return 0;
        std::size_t ready = 0;
        for (std::size_t k = 0; k < slots_.size(); ++k) {
            const std::size_t idx = (cursor_ + k) % slots_.size();
            const Slot& s = slots_[idx];
            if (s.leased) break;
            if (s.armed) {
                try {
                    if (!s.done.is_ready()) break;
                } catch (...) {
                    break;
                }
            }
            ++ready;
        }
        return ready;
    }

    void drain_all() noexcept {
        if (slots_.empty()) return;
        NothrowDeviceGuard guard(device_);
        const bool fatal = is_fatal_error(cudaPeekAtLastError());
        for (Slot& s : slots_) {
            if (s.armed && s.done) {
                if (!fatal) drain_teardown(s.done);
                s.armed = false;
            }
        }
    }

    void reset() noexcept {
        drain_all();
        NothrowDeviceGuard guard(device_);
        slots_.clear();
        slot_elems_ = 0;
        cursor_ = 0;
        device_ = -1;
    }

    bool empty() const noexcept { return slots_.empty(); }
    explicit operator bool() const noexcept { return !slots_.empty(); }
    int device() const noexcept { return device_; }
    std::size_t slot_count() const noexcept { return slots_.size(); }
    std::size_t slot_elems() const noexcept { return slot_elems_; }
    std::size_t slot_bytes() const noexcept { return slot_elems_ * sizeof(T); }
    bool is_pinned() const noexcept {
        return !slots_.empty() && std::all_of(slots_.begin(), slots_.end(),
                                              [](const Slot& s) { return s.buf.is_pinned(); });
    }

  private:
    friend class DmaSlot<T>;

    struct Slot {
        PinnedHost buf;
        Event done;
        bool armed = false;
        bool leased = false;
    };

    std::byte* slot_bytes_ptr(std::size_t idx) noexcept { return slots_[idx].buf.data(); }

    void record_slot_event(std::size_t idx, Stream stream) {
        slots_[idx].done.record(stream);
        slots_[idx].armed = true;
    }

    void clear_slot_armed(std::size_t idx) noexcept { slots_[idx].armed = false; }
    void release_lease(std::size_t idx) noexcept { slots_[idx].leased = false; }

    int device_ = -1;
    std::size_t slot_elems_ = 0;
    std::vector<Slot> slots_;
    std::size_t cursor_ = 0;
};

static_assert(!std::is_polymorphic_v<DmaSlot<std::byte>>);
static_assert(!std::is_polymorphic_v<PinnedRing<std::byte>>);

}  // namespace seppia::cuda
