#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace seppia::models::inkling2::kernels {

struct Philox {
    static __host__ __device__ __forceinline__ void round(uint32_t (&c)[4],
                                                          const uint32_t (&k)[2]) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c[0];
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c[2];
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c[0] = hi1 ^ c[1] ^ k[0];
        c[1] = lo1;
        c[2] = hi0 ^ c[3] ^ k[1];
        c[3] = lo0;
    }

    static __host__ __device__ __forceinline__ void generate(uint32_t (&c)[4], uint64_t seed) {
        uint32_t k[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            round(c, k);
            k[0] += 0x9E3779B9u;
            k[1] += 0xBB67AE85u;
        }
    }
};

__host__ __device__ __forceinline__ float gumbel_from_bits(uint64_t k) {
#ifdef __CUDA_ARCH__
    const int z = min(__clzll(static_cast<long long>(k)), 40);
#else
    const int z = std::min(std::countl_zero(k), 40);
#endif
    const float m =
        static_cast<float>(static_cast<uint32_t>(k >> (40 - z))) + (z == 40 ? 0.5f : 0.0f);
#ifdef __CUDA_ARCH__
    const float v = m * __int_as_float((127 - 24 - z) << 23);
#else
    const float v = m * std::bit_cast<float>((127 - 24 - z) << 23);
#endif
    const float e = v < 0.5f ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

__host__ __device__ __forceinline__ float gumbel(uint64_t seed, uint64_t stream_id, uint32_t a,
                                                 uint32_t b) {
    uint32_t c[4] = {static_cast<uint32_t>(stream_id), static_cast<uint32_t>(stream_id >> 32), a,
                     b};
    Philox::generate(c, seed);
    return gumbel_from_bits((static_cast<uint64_t>(c[0]) << 32) | c[1]);
}

}  // namespace seppia::models::inkling2::kernels
