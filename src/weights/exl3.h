#pragma once

#include "seppia/weights.h"
#include "weights/io/checkpoint.h"
#include "weights/tile_layout.h"

#include <cstddef>
#include <string_view>

namespace seppia::weights {

constexpr bool is_supported_exl3_bits(int bits) noexcept {
    return bits == 2 || bits == 3 || bits == 4 || bits == 6 || bits == 8;
}

constexpr std::size_t exl3_trellis_bytes(int rows, int cols, int bits) noexcept {
    if (rows <= 0 || cols <= 0 || (rows % 128) != 0 || (cols % 128) != 0 ||
        !is_supported_exl3_bits(bits)) {
        return 0;
    }
    const std::size_t kt = static_cast<std::size_t>(cols / 16);
    const std::size_t nt = static_cast<std::size_t>(rows / 16);
    return kt * nt * static_cast<std::size_t>(bits * 16) * sizeof(int16_t);
}

bool has_exl3_module(const checkpoint::Bundle& bundle, std::string_view stem);

Exl3Codebook detect_exl3_codebook(const checkpoint::Bundle& bundle, std::string_view stem);

Dense exl3_dense_layout(const checkpoint::Bundle& bundle, std::string_view stem, int rows,
                        int cols);

int parse_exl3_trellis_bits(const checkpoint::TensorInfo& tr, int rows, int cols,
                            std::string_view tag);

void check_exl3_vec(const checkpoint::TensorInfo& t, int expect_len, std::string_view tag);

}  // namespace seppia::weights
