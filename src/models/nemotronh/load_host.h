#pragma once

#include "core/checkpoint.h"
#include "models/nemotronh/arch.h"
#include "gpu/layout.h"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace seppia::models::nemotronh {

struct MatrixLayout {
    std::size_t trellis = 0;
    std::size_t suh = 0;
    std::size_t svh = 0;
    int inputs = 0;
    int outputs = 0;
    int tile_words = 0;
    std::size_t host_offset = 0;

    constexpr std::array<std::size_t, 3> strides() const noexcept {
        return {std::size_t(inputs / 16) * (outputs / 16) * tile_words * sizeof(uint32_t),
                std::size_t(inputs) * sizeof(uint16_t), std::size_t(outputs) * sizeof(uint16_t)};
    }
    constexpr std::size_t bytes() const noexcept {
        const auto s = strides();
        return s[0] + s[1] + s[2];
    }
};

struct LayerLayout {
    std::size_t norm = 0;
    MatrixLayout in;
    MatrixLayout out;
    MatrixLayout k;
    MatrixLayout v;
    MatrixLayout shared_up;
    MatrixLayout shared_down;
    std::size_t gate = 0;
    int live_slots = k_experts;
    std::size_t correction = 0;
    std::size_t conv = 0;
    std::size_t bias = 0;
    std::size_t a_log = 0;
    std::size_t d = 0;
    std::size_t dt_bias = 0;
    std::size_t group_norm = 0;
};

struct WeightLayout {
    std::size_t embeddings = 0;
    std::array<LayerLayout, k_layers> layers{};
    std::size_t final_norm = 0;
    MatrixLayout head;
    std::size_t bytes = 0;
    std::size_t host_bytes = 0;
    std::size_t stage_bytes = 0;
};

struct Transfer {
    const checkpoint::TensorInfo* tensor;
    std::size_t offset;
    int spill_layer = -1;
    int plane = 0;
    int expert = 0;
};

int expert_slots(const gpu::LayerExpertPlan& p, int layer, int verify_rows);
WeightLayout plan_weights(const checkpoint::Bundle& bundle, std::vector<Transfer>* transfers = nullptr,
                          std::span<const gpu::LayerExpertPlan> placement = {}, int verify_rows = 1);

}  // namespace seppia::models::nemotronh
