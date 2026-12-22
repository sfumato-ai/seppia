#pragma once

#include "seppia/engine.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <span>
#include <vector>

namespace seppia::cli {

inline constexpr std::array<char, 8> k_logits_magic = {'S', 'E', 'P', 'L', 'O', 'G', '1', '\0'};
inline constexpr std::uint64_t k_max_logits_header_bytes = std::uint64_t{64} << 20;
inline constexpr std::size_t k_max_logits_vocab_size = std::size_t{16} << 20;

struct StageMetrics {
    double kl = 0.0;
    double max_diff = 0.0;
    double rmse = 0.0;
    double cosine = 0.0;
    bool top1 = false;
};

struct LogitsBinaryHeader {
    std::size_t vocab_size = 0;
    nlohmann::json doc;
};

Options make_phase2_logits_options(const Options& base);
gpu::CtxLimit compute_path_ctx(const Options& opt, std::size_t longest_prompt, int path_tokens);
int32_t argmax_token(std::span<const float> logits);
StageMetrics compare_golden_logits(const nlohmann::json& golden, std::span<const float> logits);
LogitsBinaryHeader read_logits_binary_header(std::istream& in);

}  // namespace seppia::cli
