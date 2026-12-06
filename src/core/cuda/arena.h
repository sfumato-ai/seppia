#pragma once

#include "core/host/layout.h"

#include <cstddef>

namespace seppia::cuda {

class Arena {
  public:
    Arena() noexcept = default;
    explicit Arena(std::size_t bytes);
    ~Arena() noexcept;

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&& other) noexcept;
    Arena& operator=(Arena&& other) noexcept;

    void resize(std::size_t bytes);
    void resize(const layout::Placement& placement);
    void release() noexcept;

    std::byte* at(std::size_t offset_bytes) const noexcept { return base_ + offset_bytes; }
    void* data() const noexcept { return base_; }
    std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    explicit operator bool() const noexcept { return base_ != nullptr; }

  private:
    std::byte* base_ = nullptr;
    std::size_t capacity_bytes_ = 0;
};

}  // namespace seppia::cuda
