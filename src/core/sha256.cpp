#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace seppia::math {
namespace {

constexpr std::array<uint32_t, 64> k_sha256_round = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u,
};

void store_be32(uint8_t* dst, uint32_t value) noexcept {
    dst[0] = static_cast<uint8_t>(value >> 24u);
    dst[1] = static_cast<uint8_t>(value >> 16u);
    dst[2] = static_cast<uint8_t>(value >> 8u);
    dst[3] = static_cast<uint8_t>(value);
}

void store_be64(uint8_t* dst, uint64_t value) noexcept {
    store_be32(dst, static_cast<uint32_t>(value >> 32u));
    store_be32(dst + 4, static_cast<uint32_t>(value));
}

}  // namespace

Sha256::Sha256() noexcept
    : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

void Sha256::compress_block(const uint8_t block[64]) noexcept {
    std::array<uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i) {
        const uint8_t* p = block + i * 4;
        w[i] = (static_cast<uint32_t>(p[0]) << 24u) | (static_cast<uint32_t>(p[1]) << 16u) |
               (static_cast<uint32_t>(p[2]) << 8u) | static_cast<uint32_t>(p[3]);
    }
    for (std::size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (std::size_t i = 0; i < 64; ++i) {
        const uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + k_sha256_round[i] + w[i];
        const uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const void* data, std::size_t bytes) noexcept {
    if (data == nullptr || bytes == 0) return;
    const auto* src = static_cast<const uint8_t*>(data);
    total_bytes_ += static_cast<uint64_t>(bytes);

    if (buf_len_ > 0) {
        const std::size_t take = std::min(bytes, std::size_t{64} - buf_len_);
        std::memcpy(buf_.data() + buf_len_, src, take);
        buf_len_ += take;
        src += take;
        bytes -= take;
        if (buf_len_ == 64) {
            compress_block(buf_.data());
            buf_len_ = 0;
        }
    }
    while (bytes >= 64) {
        compress_block(src);
        src += 64;
        bytes -= 64;
    }
    if (bytes > 0) {
        std::memcpy(buf_.data(), src, bytes);
        buf_len_ = bytes;
    }
}

void Sha256::update_u32_le(uint32_t value) noexcept {
    const std::array<uint8_t, 4> bytes = {
        static_cast<uint8_t>(value & 0xFFu),
        static_cast<uint8_t>((value >> 8) & 0xFFu),
        static_cast<uint8_t>((value >> 16) & 0xFFu),
        static_cast<uint8_t>((value >> 24) & 0xFFu),
    };
    update(bytes.data(), bytes.size());
}

void Sha256::update_u64_le(uint64_t value) noexcept {
    update_u32_le(static_cast<uint32_t>(value & 0xFFFFFFFFULL));
    update_u32_le(static_cast<uint32_t>(value >> 32));
}

Sha256 Sha256::padded_copy() const noexcept {
    Sha256 copy = *this;
    const uint64_t bit_len = copy.total_bytes_ * 8ULL;

    const uint8_t pad_one = 0x80u;
    copy.update(&pad_one, 1);

    const std::size_t zero_bytes =
        (copy.buf_len_ <= 56) ? (56 - copy.buf_len_) : (120 - copy.buf_len_);
    std::array<uint8_t, 64> zeros{};
    std::size_t rem = zero_bytes;
    while (rem > 0) {
        const std::size_t chunk = std::min(rem, zeros.size());
        copy.update(zeros.data(), chunk);
        rem -= chunk;
    }

    uint8_t len_be[8];
    store_be64(len_be, bit_len);
    copy.update(len_be, sizeof(len_be));
    return copy;
}

Sha256Digest Sha256::finalize() const noexcept {
    const Sha256 copy = padded_copy();
    Sha256Digest out{};
    for (std::size_t i = 0; i < 8; ++i) {
        store_be32(out.data() + i * 4, copy.state_[i]);
    }
    return out;
}

std::array<uint64_t, 4> Sha256::finalize_u64x4() const noexcept {
    const Sha256 copy = padded_copy();
    std::array<uint64_t, 4> out{};
    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = (static_cast<uint64_t>(copy.state_[i * 2]) << 32) |
                 static_cast<uint64_t>(copy.state_[i * 2 + 1]);
    }
    return out;
}

Sha256Digest Sha256::hash(const void* data, std::size_t bytes) noexcept {
    Sha256 h;
    h.update(data, bytes);
    return h.finalize();
}

}  // namespace seppia::math
