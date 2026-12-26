#pragma once

#include "kernels/moe/cache.h"
#include "models/nemotronh/arch.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace seppia::models::nemotronh {

struct ExpertWindow {
    ExpertWindow() = default;
    ExpertWindow(const ExpertWindow&) = delete;
    ExpertWindow& operator=(const ExpertWindow&) = delete;

    std::array<std::array<const std::byte*, k_experts>, kernels::moe::cache::k_max_planes> sources{};

    void init(const kernels::moe::cache::Table& table, std::byte* pinned, std::size_t bytes,
              std::atomic_bool& failed);
    void stage_all(cudaStream_t stream) const;
    void stage_misses(cudaStream_t stream) const;

  private:
    static void CUDART_CB copy_all(void* ctx) noexcept;
    static void CUDART_CB copy_misses(void* ctx) noexcept;
    void copy_experts(const int32_t* ids, int count) const noexcept;

    const kernels::moe::cache::Table* table_ = nullptr;
    std::byte* pinned_ = nullptr;
    std::atomic_bool* failed_ = nullptr;
};

}  // namespace seppia::models::nemotronh
