#include "cli/ppl_eval.h"

#include "core/math.h"
#include "core/os.h"
#include "core/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace seppia::cli::ppl_eval {
namespace {

const nlohmann::json* find_doc_array(const nlohmann::json& root) {
    if (root.is_array()) return &root;
    if (!root.is_object()) return nullptr;
    for (const char* key : {"documents", "items", "samples"}) {
        if (root.contains(key) && root.at(key).is_array()) return &root.at(key);
    }
    return nullptr;
}

CorpusDoc parse_single_doc(const nlohmann::json& item, std::size_t idx) {
    CorpusDoc doc;
    doc.id = std::to_string(idx);
    doc.domain = "default";
    if (item.is_string()) {
        doc.text = item.get<std::string>();
        return doc;
    }
    if (!item.is_object()) {
        throw std::runtime_error("corpus entry " + std::to_string(idx) +
                                 " must be an object or string");
    }
    if (item.contains("id") && !item.at("id").is_null()) {
        doc.id = item.at("id").is_string() ? item.at("id").get<std::string>() : item.at("id").dump();
    } else if (item.contains("name") && item.at("name").is_string()) {
        doc.id = item.at("name").get<std::string>();
    }
    if (item.contains("domain") && item.at("domain").is_string()) {
        doc.domain = item.at("domain").get<std::string>();
    }
    if (item.contains("token_ids") && item.at("token_ids").is_array()) {
        doc.token_ids = item.at("token_ids").get<std::vector<int32_t>>();
        doc.has_token_ids = true;
    } else if (item.contains("text") && item.at("text").is_string()) {
        doc.text = item.at("text").get<std::string>();
    } else {
        throw std::runtime_error("corpus entry " + std::to_string(idx) +
                                 " missing string 'text' or integer array 'token_ids'");
    }
    if (item.contains("eval_start")) {
        const int64_t es = item.at("eval_start").get<int64_t>();
        doc.eval_start = es > 1 ? static_cast<std::size_t>(es) : std::size_t{1};
    }
    return doc;
}

}  // namespace

std::vector<std::string> split_csv(std::string_view csv) {
    std::vector<std::string> out;
    for (std::string_view raw : parse::split(csv, ',')) {
        const std::string_view part = parse::trim_ascii(raw);
        if (!part.empty()) out.emplace_back(part);
    }
    return out;
}

bool domain_selected(std::string_view domain, std::span<const std::string> filters) {
    if (filters.empty()) return true;
    for (const std::string& f : filters) {
        if (domain.find(f) != std::string_view::npos) return true;
    }
    return false;
}

std::vector<CorpusDoc> parse_json_docs(const nlohmann::json& root) {
    const nlohmann::json* arr = find_doc_array(root);
    if (arr == nullptr) {
        throw std::runtime_error(
            "JSON corpus must be an array of {domain, text|token_ids} objects "
            "(or an object with a documents/items/samples array)");
    }
    std::vector<CorpusDoc> docs;
    docs.reserve(arr->size());
    for (std::size_t i = 0; i < arr->size(); ++i) {
        docs.push_back(parse_single_doc((*arr)[i], i));
    }
    return docs;
}

std::vector<CorpusDoc> load_corpus(const std::filesystem::path& path) {
    const std::string raw = os::read_text(path);
    const std::string ext = parse::ascii_lower(path.extension().string());
    if (ext == ".json") return parse_json_docs(parse::json_checked<nlohmann::json>(raw));
    const auto first_ws = raw.find_first_not_of(" \t\r\n");
    if (first_ws != std::string::npos && (raw[first_ws] == '[' || raw[first_ws] == '{')) {
        if (const auto parsed = parse::try_json_checked<nlohmann::json>(raw);
            parsed.has_value() && find_doc_array(*parsed) != nullptr) {
            return parse_json_docs(*parsed);
        }
    }
    CorpusDoc single;
    single.id = path.filename().string();
    single.domain = "default";
    single.text = raw;
    return {std::move(single)};
}

double cross_entropy_nll(std::span<const float> logits, int32_t target) {
    if (target < 0 || static_cast<std::size_t>(target) >= logits.size()) {
        throw std::out_of_range("target token id " + std::to_string(target) +
                                " out of vocab range " + std::to_string(logits.size()));
    }
    double max_v = -std::numeric_limits<double>::infinity();
    for (float v : logits) {
        const double d = static_cast<double>(v);
        if (!std::isfinite(d)) throw std::runtime_error("non-finite logit in cross_entropy_nll");
        if (d > max_v) max_v = d;
    }
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v) - max_v);
    const double lse = max_v + std::log(sum_exp);
    return lse - static_cast<double>(logits[static_cast<std::size_t>(target)]);
}

uint64_t digest_tokens(std::span<const int32_t> ids) noexcept {
    uint64_t h = math::k_fnv1a64_offset;
    for (int32_t v : ids) {
        const auto u = static_cast<uint32_t>(v);
        const uint8_t b[4] = {static_cast<uint8_t>(u & 0xFFu),
                              static_cast<uint8_t>((u >> 8) & 0xFFu),
                              static_cast<uint8_t>((u >> 16) & 0xFFu),
                              static_cast<uint8_t>((u >> 24) & 0xFFu)};
        h = math::fnv1a64(b, sizeof(b), h);
    }
    return h;
}

std::string format_hex64(uint64_t value) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return std::string(buf, 16);
}

std::vector<EvalSpan> plan_spans(std::size_t seq_tokens, std::size_t eval_start,
                                 const WindowPlan& plan) {
    if (plan.window_tokens < 2 || plan.stride_tokens < 1 ||
        plan.stride_tokens >= plan.window_tokens) {
        throw std::invalid_argument(
            "ppl: window must be >= 2 and stride must be in [1, window - 1]");
    }
    if (plan.prefill_eval_stride > 0 && plan.prefill_tail_tokens > 0) {
        throw std::invalid_argument("ppl: --prefill-eval and --prefill-tail are mutually exclusive");
    }
    if (seq_tokens < 2) return {};
    const std::size_t start = std::clamp<std::size_t>(eval_start, 1, seq_tokens);
    if (start >= seq_tokens) return {};

    std::size_t remaining =
        plan.max_tokens > 0 ? plan.max_tokens : std::numeric_limits<std::size_t>::max();
    std::vector<EvalSpan> spans;

    if (plan.prefill_eval_stride > 0) {
        for (std::size_t t = start; t < seq_tokens && remaining > 0; t += plan.prefill_eval_stride) {
            const std::size_t ws = t > plan.window_tokens ? (t - plan.window_tokens) : 0;
            spans.push_back({ws, t, t + 1});
            --remaining;
        }
        return spans;
    }

    if (plan.prefill_tail_tokens > 0) {
        const std::size_t tail = std::min(plan.prefill_tail_tokens, plan.window_tokens - 1);
        const std::size_t s = seq_tokens > tail ? std::max(start, seq_tokens - tail) : start;
        const std::size_t we = s + std::min(seq_tokens - s, remaining);
        if (we > s) {
            const std::size_t ws = we > plan.window_tokens ? (we - plan.window_tokens) : 0;
            spans.push_back({ws, s, we});
        }
        return spans;
    }

    std::size_t next_t = start;
    while (next_t < seq_tokens && remaining > 0) {
        std::size_t we = next_t < plan.window_tokens
                             ? std::min(seq_tokens, plan.window_tokens)
                             : std::min(seq_tokens, next_t + plan.stride_tokens);
        we = next_t + std::min(we - next_t, remaining);
        const std::size_t ws = we > plan.window_tokens ? (we - plan.window_tokens) : 0;
        spans.push_back({ws, next_t, we});
        remaining -= (we - next_t);
        next_t = we;
    }
    return spans;
}

Options make_ppl_options(const Options& base, bool vision_flag_given,
                         bool vision_path_flag_given) {
    Options opt = base;
    opt.overrides.drafter = draft::Kind::none;
    opt.drafter.weights_path.reset();
    opt.drafter.suffix_corpus_path.reset();
    if (!vision_flag_given && !vision_path_flag_given && !opt.vision_path.has_value()) {
        opt.overrides.vision_preference = gpu::VisionPreference::off;
    }
    return opt;
}

}  // namespace seppia::cli::ppl_eval
