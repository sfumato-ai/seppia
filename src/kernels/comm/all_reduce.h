#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::comm {

inline constexpr int k_max_ranks = 4;
// No race on slot reuse: a rank runs at most one collective ahead, so 4 slots suffice.
inline constexpr int k_slots = 4;
// One 8-byte LL word published by a single store: three bf16 values and a 16-bit tag, or one
// fp32 value and a 32-bit tag.
inline constexpr int k_vals_per_word = 3;
inline constexpr std::uint64_t k_default_timeout_ns = 10'000'000'000ULL;

constexpr std::int64_t words_for(std::int64_t elems) noexcept {
    return (elems + k_vals_per_word - 1) / k_vals_per_word;
}

struct RankView {
    // recv layout: [k_slots][ranks][slot_words] in this rank's memory; peer_recv[p] is rank p's
    // recv layout mapped for peer stores (peer_recv[rank] == recv).
    uint2* recv = nullptr;
    uint2* peer_recv[k_max_ranks] = {};
    unsigned* seq = nullptr;
    unsigned* arrive = nullptr;
    std::int64_t slot_words = 0;
    std::uint64_t timeout_ns = k_default_timeout_ns;
    int rank = 0;
    int ranks = 1;
};

struct AllReduceArgs {
    const __nv_bfloat16* in_bf16 = nullptr;
    const float* in_f32 = nullptr;
    __nv_bfloat16* out_bf16 = nullptr;
    float* out_f32 = nullptr;
    std::int64_t elems = 0;
};

static_assert(std::is_trivially_copyable_v<RankView>);
static_assert(std::is_trivially_copyable_v<AllReduceArgs>);

// out = sum over ranks of in, summed in fp32 in rank order 0..ranks-1, so every rank gets
// bit-identical results. bf16 inputs travel three per LL word; f32 inputs travel unrounded, one
// per LL word. Exactly one input and at least one output must be set. Every rank must issue the
// same sequence of collectives with the same elems and input type; sizes above one slot run as
// consecutive collectives. No host sync; safe inside CUDA graph capture.
void all_reduce(const RankView& view, const AllReduceArgs& args, cudaStream_t stream);

std::int64_t max_elems_per_collective(const RankView& view, bool f32_in = false) noexcept;

}  // namespace seppia::kernels::comm
