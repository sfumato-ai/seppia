#pragma once

#include "text/chat.h"

#include "seppia/engine.h"
#include "seppia/gpu.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli::validate_core {

inline constexpr std::array<char, 8> k_logits_magic = {'S', 'E', 'P', 'L', 'O', 'G', '1', '\0'};
inline constexpr int k_default_fingerprint_top_k = 16;

enum class LogitsFileFormat : uint8_t {
    binary_seplog1,
    json_golden,
};

struct StageMetrics {
    double kl = 0.0;
    double max_diff = 0.0;
    double rmse = 0.0;
    double cosine = 0.0;
    bool top1 = false;
    bool non_finite = false;
};

struct Totals {
    int stages = 0;
    int top1 = 0;
    int non_finite_stages = 0;
    double max_kl = 0.0;
    double sum_kl = 0.0;
    double sum_rmse = 0.0;
    double max_rmse = 0.0;
    double sum_cosine = 0.0;
    double min_cosine = 1.0;
    double max_diff = 0.0;

    void add(const StageMetrics& stage) noexcept;
    double top1_rate() const noexcept;
    double mean_kl() const noexcept;
    double mean_rmse() const noexcept;
    double mean_cosine() const noexcept;
    bool passes(double max_kl_limit, double max_mean_kl_limit, double min_top1_limit,
                bool check_kl = true) const noexcept;
};

struct Thresholds {
    double max_kl = 0.15;
    double max_mean_kl = 0.02;
    double min_top1 = 0.99;
};

struct GoldenDecodeStep {
    int32_t input_token = 0;
    int pos = 0;
    nlohmann::json fingerprint;
};

struct GoldenCase {
    std::string name;
    std::optional<nlohmann::ordered_json> messages;
    std::string effort;
    std::vector<int32_t> prompt_ids;
    nlohmann::json prefill;
    std::vector<GoldenDecodeStep> decode;
    std::vector<nlohmann::json> verify_m8;
    std::vector<int32_t> greedy_tokens;
};

struct GoldenDocument {
    int schema_version = 1;
    std::string family;
    std::string checkpoint_id;
    std::string reference_oracle;
    std::string prompts_sha256;
    double max_kl_budget = 0.05;
    std::optional<double> max_mean_kl_budget;
    double min_top1_agreement = 1.0;
    std::vector<GoldenCase> cases;
};

int32_t argmax_token(std::span<const float> logits);
double argmax_logit_gap(std::span<const float> logits, int32_t token_id);
StageMetrics compare_logits(const nlohmann::json& golden, std::span<const float> logits);
StageMetrics compare_full_logits(std::span<const float> ref, std::span<const float> cand);
nlohmann::ordered_json make_stage_fingerprint(std::span<const float> logits,
                                              int top_k_count = k_default_fingerprint_top_k);
LogitsFileFormat sniff_logits_format(const std::filesystem::path& path);
bool has_json_extension(const std::filesystem::path& path);
GoldenDocument parse_golden_document(const nlohmann::json& root);
Thresholds resolve_thresholds(const GoldenDocument& doc, bool has_max_kl_override,
                              double max_kl_override, bool has_max_mean_kl_override,
                              double max_mean_kl_override, bool has_min_top1_override,
                              double min_top1_override) noexcept;
bool verify_case_prompt_ids(const text::ChatFormat& fmt, const GoldenCase& item,
                            const std::string& default_effort,
                            std::vector<int32_t>* rendered_out = nullptr);
nlohmann::ordered_json build_summary_json(bool pass, const Totals& totals,
                                          bool prompt_ids_match,
                                          std::string_view reference_oracle,
                                          nlohmann::ordered_json shapes = nlohmann::ordered_json(),
                                          nlohmann::ordered_json cases = nlohmann::ordered_json());

}  // namespace seppia::cli::validate_core

namespace seppia::cli {

using validate_core::k_logits_magic;
inline constexpr std::uint64_t k_max_logits_header_bytes = std::uint64_t{64} << 20;
inline constexpr std::size_t k_max_logits_vocab_size = std::size_t{16} << 20;

using StageMetrics = validate_core::StageMetrics;

struct LogitsBinaryHeader {
    std::size_t vocab_size = 0;
    nlohmann::json doc;
};

Options make_phase2_logits_options(const Options& base);
gpu::CtxLimit compute_path_ctx(const Options& opt, std::size_t longest_prompt, int path_tokens);
int32_t argmax_token(std::span<const float> logits);
double argmax_logit_gap(std::span<const float> logits, int32_t token_id);
StageMetrics compare_golden_logits(const nlohmann::json& golden, std::span<const float> logits);
LogitsBinaryHeader read_logits_binary_header(std::istream& in);

}  // namespace seppia::cli
