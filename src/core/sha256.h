#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace seppia::math {

using Sha256Digest = std::array<uint8_t, 32>;

class Sha256 {
  public:
    Sha256() noexcept;
    void update(const void* data, std::size_t bytes) noexcept;
    void update_u32_le(uint32_t value) noexcept;
    void update_u64_le(uint64_t value) noexcept;
    Sha256Digest finalize() const noexcept;
    std::array<uint64_t, 4> finalize_u64x4() const noexcept;
    static Sha256Digest hash(const void* data, std::size_t bytes) noexcept;

  private:
    void compress_block(const uint8_t block[64]) noexcept;
    Sha256 padded_copy() const noexcept;

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t total_bytes_ = 0;
    std::size_t buf_len_ = 0;
};

}  // namespace seppia::math
