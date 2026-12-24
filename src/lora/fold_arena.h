#pragma once

#include "core/cuda_check.h"
#include "core/memory.h"
#include "lora/fold_layout.h"

namespace seppia::lora {

class FoldArena {
  public:
    FoldLayout::Buffers bind(const FoldLayout& layout, Stream stream) {
        const auto bytes = layout.bytes();
        if (storage_.bytes() < bytes) {
            if (storage_) {
                cuda::sync_setup(stream);
                storage_.reset();
            }
            storage_ = cuda::DeviceBuffer(bytes);
        }
        auto bump = Bump::over(storage_.data(), bytes);
        return layout.bind(bump);
    }

    void finish(const FoldLayout& layout, std::size_t retain_limit, Stream stream) {
        if (std::max({layout.bf16_bytes, layout.raw_bytes, layout.factor_bytes}) > retain_limit) {
            cuda::sync_setup(stream);
            reset();
        }
    }

    explicit operator bool() const noexcept { return bool(storage_); }
    void reset() noexcept { storage_.reset(); }

  private:
    cuda::DeviceBuffer storage_;
};

}  // namespace seppia::lora
