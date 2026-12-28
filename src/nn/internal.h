#pragma once

#include "cuda/check.h"
#include "nn/ctx.h"
#include "nn/norm.h"
#include "seppia/gpu_facts.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace seppia::nn::detail {

enum class OutKind : std::uint8_t { write_y, add_h };

inline __nv_bfloat16* as_bf16(Bf16* p) noexcept { return reinterpret_cast<__nv_bfloat16*>(p); }
inline const __nv_bfloat16* as_bf16(const Bf16* p) noexcept {
    return reinterpret_cast<const __nv_bfloat16*>(p);
}
inline __half* as_f16(F16* p) noexcept { return reinterpret_cast<__half*>(p); }
inline const __half* as_f16(const F16* p) noexcept { return reinterpret_cast<const __half*>(p); }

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

}  // namespace seppia::nn::detail
