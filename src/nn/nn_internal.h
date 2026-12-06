#pragma once

#include "core/cuda/check.h"
#include "nn/ctx.h"
#include "nn/norm.h"
#include "seppia/gpu_facts.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace seppia::nn::detail {

enum class NormKind : std::uint8_t { none, rms_bf16, rms_f32 };
enum class OutKind : std::uint8_t { write_y, add_h };

struct NormSpec {
    NormKind kind = NormKind::none;
    const RmsNorm<__nv_bfloat16>* rms_bf16 = nullptr;
    const RmsNorm<__nv_bfloat16, float>* rms_f32 = nullptr;

    constexpr bool active() const noexcept { return kind != NormKind::none; }

    void apply(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> out) const {
        if (kind == NormKind::rms_bf16) rms_bf16->forward(c, x, out);
        else if (kind == NormKind::rms_f32) rms_f32->forward(c, x, out);
    }

    static constexpr NormSpec from(const RmsNorm<__nv_bfloat16>& n) noexcept {
        return {NormKind::rms_bf16, &n, nullptr};
    }
    static constexpr NormSpec from(const RmsNorm<__nv_bfloat16, float>& n) noexcept {
        return {NormKind::rms_f32, nullptr, &n};
    }
};

constexpr int effective_chunk(int rows, int chunk_rows) noexcept {
    return (chunk_rows > 0 && chunk_rows < rows) ? chunk_rows : rows;
}

inline const gpu::Facts& resolve_facts(const gpu::Facts* facts) noexcept {
    static const gpu::Facts k_default{};
    return facts ? *facts : k_default;
}

inline const gpu::Paths& resolve_paths(const gpu::Paths* paths) noexcept {
    static const gpu::Paths k_default{};
    return paths ? *paths : k_default;
}

template <class Ws, class Wb>
bool bind_scratch(Ctx& c, Ws& ws, const Wb& wb) {
    if (ws.scratch != nullptr) return !c.is_measuring();
    auto scratch = c.alloc_ws(wb.scratch_bytes);
    Workspace ctr{};
    const bool alloc_ctr = (ws.counters == nullptr && wb.counter_bytes > 0);
    if (alloc_ctr) ctr = c.alloc_ws(wb.counter_bytes);
    if (c.is_measuring()) return false;
    if (alloc_ctr) CUDA_CHECK(cudaMemsetAsync(ctr.data, 0, ctr.bytes, c.stream));
    ws.scratch = scratch.data;
    ws.scratch_bytes = scratch.bytes;
    if (alloc_ctr) {
        ws.counters = static_cast<std::uint32_t*>(ctr.data);
        ws.counter_bytes = ctr.bytes;
    }
    return true;
}

}
