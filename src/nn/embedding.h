#pragma once

#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <span>
#include <type_traits>

namespace seppia::nn {

struct Embedding {
    weights::Dense table{};
    const float* norm_w = nullptr;
    const gpu::Paths* paths = nullptr;
    float norm_eps = 1e-6f;

    constexpr int vocab_size() const noexcept { return table.rows; }
    constexpr int dim() const noexcept { return table.cols; }
    constexpr bool has_norm() const noexcept { return norm_w != nullptr; }

    Tensor<__nv_bfloat16> operator()(Ctx& c, const std::int32_t* token_ids, int tokens) const {
        auto out = c.alloc<__nv_bfloat16>(tokens, dim());
        forward(c, token_ids, tokens, out);
        return out;
    }
    void forward(Ctx& c, const std::int32_t* token_ids, int tokens,
                 Tensor<__nv_bfloat16> out) const;

    Tensor<float> operator()(Ctx& c, const std::int64_t* token_ids, int tokens) const {
        auto out = c.alloc<float>(tokens, dim());
        forward(c, token_ids, tokens, out);
        return out;
    }
    void forward(Ctx& c, const std::int64_t* token_ids, int tokens, Tensor<float> out) const;

    Tensor<__nv_bfloat16> forward_host(Ctx& c,
                                       std::span<const std::int32_t> host_token_ids) const {
        auto out = c.alloc<__nv_bfloat16>(static_cast<int>(host_token_ids.size()), dim());
        forward_host(c, host_token_ids, out);
        return out;
    }
    void forward_host(Ctx& c, std::span<const std::int32_t> host_token_ids,
                      Tensor<__nv_bfloat16> out) const;
};

static_assert(std::is_trivially_copyable_v<Embedding>);
static_assert(!std::is_polymorphic_v<Embedding>);

void release_host_embed_staging() noexcept;

}
