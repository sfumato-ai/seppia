#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/layout.h"
#include "core/memory.h"
#include "seppia/types.h"

#include <cstddef>

namespace seppia::cuda {

class Arena {
  public:
    Arena() noexcept = default;
    explicit Arena(std::size_t bytes) : storage_(bytes) {}

    void resize(std::size_t bytes, Stream stream) {
        if (bytes == storage_.bytes()) return;
        if (storage_) {
            if (stream != nullptr) cuda::sync_setup(stream);
            storage_.reset();
        }
        if (bytes > 0) storage_ = DeviceBuffer(bytes);
    }
    void resize(const layout::Placement& placement, Stream stream) {
        resize(placement.total_bytes, stream);
    }
    void resize(std::size_t bytes) {
        SEPPIA_CHECK(!storage_ || bytes == storage_.bytes(),
                     "cuda::Arena::resize: pass Stream when resizing non-empty arena");
        if (bytes != storage_.bytes()) {
            storage_.reset();
            if (bytes > 0) storage_ = DeviceBuffer(bytes);
        }
    }
    void resize(const layout::Placement& placement) { resize(placement.total_bytes); }
    void release() noexcept { storage_.reset(); }

    std::byte* at(std::size_t offset_bytes) const noexcept {
        return static_cast<std::byte*>(storage_.data()) + offset_bytes;
    }
    void* data() const noexcept { return storage_.data(); }
    std::size_t capacity_bytes() const noexcept { return storage_.bytes(); }
    explicit operator bool() const noexcept { return bool(storage_); }

  private:
    DeviceBuffer storage_;
};

}  // namespace seppia::cuda
