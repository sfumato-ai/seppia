#pragma once

#include "seppia/engine.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli::ppl_eval {

struct KahanSum {
    double sum = 0.0;
    double comp = 0.0;

    void add(double x) noexcept {
        const double y = x - comp;
        const double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
};

struct CorpusDoc {
    std::string id;
    std::string domain;
    std::string text;
    std::vector<int32_t> token_ids;
    bool has_token_ids = false;
    std::size_t eval_start = 1;
};

struct EvalSpan {
    std::size_t win_start = 0;
    std::size_t start_t = 0;
    std::size_t win_end = 0;
};

struct WindowPlan {
    std::size_t window_tokens = 2;
    std::size_t stride_tokens = 1;
    std::size_t prefill_eval_stride = 0;
    std::size_t prefill_tail_tokens = 0;
    std::size_t max_tokens = 0;
};

std::vector<std::string> split_csv(std::string_view csv);
bool domain_selected(std::string_view domain, std::span<const std::string> filters);
std::vector<CorpusDoc> parse_json_docs(const nlohmann::json& root);
std::vector<CorpusDoc> load_corpus(const std::filesystem::path& path);
double cross_entropy_nll(std::span<const float> logits, int32_t target);
uint64_t digest_tokens(std::span<const int32_t> ids) noexcept;
std::string format_hex64(uint64_t value);
std::vector<EvalSpan> plan_spans(std::size_t seq_tokens, std::size_t eval_start,
                                 const WindowPlan& plan);
Options make_ppl_options(const Options& base, bool vision_flag_given,
                         bool vision_path_flag_given);

}  // namespace seppia::cli::ppl_eval
