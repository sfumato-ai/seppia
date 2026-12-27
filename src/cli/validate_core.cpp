#include "cli/validate_core.h"

#include "core/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <istream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace seppia::cli::validate_core {
namespace {

StageMetrics non_finite_metrics() noexcept {
    constexpr double k_inf = std::numeric_limits<double>::infinity();
    return StageMetrics{
        .kl = k_inf,
        .max_diff = k_inf,
        .rmse = k_inf,
        .cosine = 0.0,
        .top1 = false,
        .non_finite = true,
    };
}

bool all_finite(std::span<const float> values) noexcept {
    for (float v : values) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

}  // namespace

bool has_json_extension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".json";
}

void Totals::add(const StageMetrics& stage) noexcept {
    ++stages;
    top1 += stage.top1 ? 1 : 0;
    if (stage.non_finite || !std::isfinite(stage.kl)) {
        ++non_finite_stages;
        max_kl = std::numeric_limits<double>::infinity();
        sum_kl = std::numeric_limits<double>::infinity();
        max_diff = std::numeric_limits<double>::infinity();
        if (!std::isfinite(stage.rmse)) {
            max_rmse = std::numeric_limits<double>::infinity();
            sum_rmse = std::numeric_limits<double>::infinity();
        }
        return;
    }
    sum_kl += stage.kl;
    if (std::isfinite(max_kl)) {
        max_kl = std::max(max_kl, stage.kl);
    }
    sum_rmse += stage.rmse;
    if (std::isfinite(max_rmse)) {
        max_rmse = std::max(max_rmse, stage.rmse);
    }
    sum_cosine += stage.cosine;
    min_cosine = (stages == 1) ? stage.cosine : std::min(min_cosine, stage.cosine);
    if (std::isfinite(max_diff)) {
        max_diff = std::max(max_diff, stage.max_diff);
    }
}

double Totals::top1_rate() const noexcept {
    return stages > 0 ? static_cast<double>(top1) / static_cast<double>(stages) : 0.0;
}

double Totals::mean_kl() const noexcept {
    if (stages <= 0) return 0.0;
    if (non_finite_stages > 0) return std::numeric_limits<double>::infinity();
    return sum_kl / static_cast<double>(stages);
}

double Totals::mean_rmse() const noexcept {
    if (stages <= 0) return 0.0;
    if (!std::isfinite(sum_rmse)) return std::numeric_limits<double>::infinity();
    return sum_rmse / static_cast<double>(stages);
}

double Totals::mean_cosine() const noexcept {
    return stages > 0 ? sum_cosine / static_cast<double>(stages) : 0.0;
}

bool Totals::passes(double max_kl_limit, double max_mean_kl_limit, double min_top1_limit,
                    bool check_kl) const noexcept {
    if (stages <= 0 || non_finite_stages > 0) return false;
    const double mean = mean_kl();
    if (check_kl) {
        if (!std::isfinite(max_kl) || !std::isfinite(mean)) return false;
        if (max_kl > max_kl_limit || mean > max_mean_kl_limit) return false;
    }
    return top1_rate() >= min_top1_limit;
}

int32_t argmax_token(std::span<const float> logits) {
    if (logits.empty()) throw std::invalid_argument("empty logits vector");
    if (!all_finite(logits)) throw std::invalid_argument("non-finite value in logits vector");
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

double argmax_logit_gap(std::span<const float> logits, int32_t token_id) {
    const int32_t best = argmax_token(logits);
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= logits.size()) {
        throw std::out_of_range("emitted token id " + std::to_string(token_id) +
                                " out of logits range [0, " + std::to_string(logits.size()) + ")");
    }
    if (best == token_id) return 0.0;
    return static_cast<double>(logits[static_cast<std::size_t>(best)]) -
           static_cast<double>(logits[static_cast<std::size_t>(token_id)]);
}

StageMetrics compare_logits(const nlohmann::json& golden, std::span<const float> logits) {
    if (logits.empty()) throw std::invalid_argument("empty logits vector");
    if (!golden.is_object() || !golden.contains("logsumexp") || !golden.contains("top_ids") ||
        !golden.contains("top_logits")) {
        throw std::invalid_argument("golden stage missing required keys (logsumexp, top_ids, top_logits)");
    }
    const auto& ids = golden.at("top_ids");
    const auto& vals = golden.at("top_logits");
    if (!ids.is_array() || !vals.is_array()) {
        throw std::invalid_argument("golden top_ids and top_logits must be arrays");
    }
    if (ids.empty()) {
        throw std::invalid_argument("golden top_ids must not be empty");
    }
    if (ids.size() != vals.size()) {
        throw std::invalid_argument("golden top_ids and top_logits size mismatch");
    }

    std::vector<int32_t> top_ids;
    std::vector<double> top_vals;
    top_ids.reserve(ids.size());
    top_vals.reserve(vals.size());
    for (std::size_t k = 0; k < ids.size(); ++k) {
        if (!ids[k].is_number_integer()) {
            throw std::invalid_argument("golden top_ids entries must be integers");
        }
        const int64_t raw_id = ids[k].get<int64_t>();
        if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= logits.size()) {
            throw std::out_of_range("golden top_ids index out of logits bounds: " +
                                    std::to_string(raw_id));
        }
        top_ids.push_back(static_cast<int32_t>(raw_id));
        if (vals[k].is_null()) return non_finite_metrics();
        if (!vals[k].is_number()) {
            throw std::invalid_argument("golden top_logits entries must be numbers");
        }
        const double gv = vals[k].get<double>();
        if (!std::isfinite(gv)) return non_finite_metrics();
        top_vals.push_back(gv);
    }

    if (golden.at("logsumexp").is_null()) return non_finite_metrics();
    if (!golden.at("logsumexp").is_number()) {
        throw std::invalid_argument("golden logsumexp must be a number");
    }
    const double lse_g = golden.at("logsumexp").get<double>();
    if (!std::isfinite(lse_g) || !all_finite(logits)) {
        return non_finite_metrics();
    }

    const int32_t arg = static_cast<int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    const double mx = static_cast<double>(logits[static_cast<std::size_t>(arg)]);
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v) - mx);
    const double lse_c = mx + std::log(sum_exp);
    if (!std::isfinite(lse_c)) return non_finite_metrics();

    StageMetrics st{};
    double p_in = 0.0;
    double q_in = 0.0;
    for (std::size_t k = 0; k < top_ids.size(); ++k) {
        const std::size_t id = static_cast<std::size_t>(top_ids[k]);
        const double cand_v = static_cast<double>(logits[id]);
        const double lp = top_vals[k] - lse_g;
        const double lq = cand_v - lse_c;
        const double p = std::exp(lp);
        st.kl += p * (lp - lq);
        p_in += p;
        q_in += std::exp(lq);
        st.max_diff = std::max(st.max_diff, std::fabs(top_vals[k] - cand_v));
    }
    const double p_rem = std::max(0.0, 1.0 - p_in);
    const double q_rem = std::max(1e-30, 1.0 - q_in);
    if (p_rem > 0.0) st.kl += p_rem * std::log(p_rem / q_rem);
    if (!std::isfinite(st.kl) || !std::isfinite(st.max_diff)) {
        return non_finite_metrics();
    }
    st.kl = std::max(0.0, st.kl);
    st.top1 = (arg == top_ids[0]);
    return st;
}

StageMetrics compare_full_logits(std::span<const float> ref, std::span<const float> cand) {
    if (ref.size() != cand.size() || ref.empty()) {
        throw std::invalid_argument("logit vector size mismatch");
    }
    if (!all_finite(ref) || !all_finite(cand)) {
        return non_finite_metrics();
    }

    double max_r = -std::numeric_limits<double>::infinity();
    double max_c = -std::numeric_limits<double>::infinity();
    std::size_t arg_r = 0;
    std::size_t arg_c = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double vr = static_cast<double>(ref[i]);
        const double vc = static_cast<double>(cand[i]);
        if (vr > max_r) {
            max_r = vr;
            arg_r = i;
        }
        if (vc > max_c) {
            max_c = vc;
            arg_c = i;
        }
    }
    double sum_r = 0.0;
    double sum_c = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        sum_r += std::exp(static_cast<double>(ref[i]) - max_r);
        sum_c += std::exp(static_cast<double>(cand[i]) - max_c);
    }
    const double lse_r = max_r + std::log(sum_r);
    const double lse_c = max_c + std::log(sum_c);
    if (!std::isfinite(lse_r) || !std::isfinite(lse_c)) {
        return non_finite_metrics();
    }

    StageMetrics st{};
    double sq_err = 0.0;
    double dot = 0.0;
    double nr = 0.0;
    double nc = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double vr = static_cast<double>(ref[i]);
        const double vc = static_cast<double>(cand[i]);
        const double lp = vr - lse_r;
        const double lq = vc - lse_c;
        st.kl += std::exp(lp) * (lp - lq);
        const double d = vc - vr;
        sq_err += d * d;
        st.max_diff = std::max(st.max_diff, std::fabs(d));
        dot += vr * vc;
        nr += vr * vr;
        nc += vc * vc;
    }
    if (!std::isfinite(st.kl) || !std::isfinite(sq_err)) {
        return non_finite_metrics();
    }
    st.kl = std::max(0.0, st.kl);
    st.rmse = std::sqrt(sq_err / static_cast<double>(ref.size()));
    st.cosine = (nr > 0.0 && nc > 0.0) ? (dot / std::sqrt(nr * nc)) : 0.0;
    st.top1 = (arg_r == arg_c);
    return st;
}

nlohmann::ordered_json make_stage_fingerprint(std::span<const float> logits, int top_k_count) {
    if (logits.empty()) throw std::invalid_argument("empty logits vector");
    if (top_k_count <= 0) throw std::invalid_argument("top_k_count must be positive");
    if (!all_finite(logits)) throw std::invalid_argument("non-finite logits cannot be fingerprinted");

    const std::size_t k = std::min<std::size_t>(static_cast<std::size_t>(top_k_count), logits.size());
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                      [&](int32_t a, int32_t b) {
                          const float va = logits[static_cast<std::size_t>(a)];
                          const float vb = logits[static_cast<std::size_t>(b)];
                          return va != vb ? va > vb : a < b;
                      });

    const double mx = static_cast<double>(logits[static_cast<std::size_t>(order[0])]);
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v) - mx);
    const double lse = mx + std::log(sum_exp);

    nlohmann::ordered_json ids = nlohmann::ordered_json::array();
    nlohmann::ordered_json vals = nlohmann::ordered_json::array();
    for (std::size_t i = 0; i < k; ++i) {
        const int32_t id = order[i];
        ids.push_back(id);
        vals.push_back(static_cast<double>(logits[static_cast<std::size_t>(id)]));
    }

    nlohmann::ordered_json out;
    out["logsumexp"] = lse;
    out["top_ids"] = std::move(ids);
    out["top_logits"] = std::move(vals);
    return out;
}

LogitsFileFormat sniff_logits_format(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::array<char, 64> buf{};
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::size_t n = static_cast<std::size_t>(in.gcount());
    if (n >= k_logits_magic.size() &&
        std::equal(k_logits_magic.begin(), k_logits_magic.end(), buf.begin())) {
        return LogitsFileFormat::binary_seplog1;
    }
    std::size_t pos = 0;
    if (n >= 3 && static_cast<unsigned char>(buf[0]) == 0xEF &&
        static_cast<unsigned char>(buf[1]) == 0xBB &&
        static_cast<unsigned char>(buf[2]) == 0xBF) {
        pos = 3;
    }
    while (pos < n && std::isspace(static_cast<unsigned char>(buf[pos]))) ++pos;
    if (pos < n && buf[pos] == '{') {
        return LogitsFileFormat::json_golden;
    }
    if (has_json_extension(path)) {
        return LogitsFileFormat::json_golden;
    }
    throw std::runtime_error("unrecognized logits reference format (expected SEPLOG1 or JSON): " +
                             path.string());
}

GoldenDocument parse_golden_document(const nlohmann::json& root) {
    if (!root.is_object()) throw std::invalid_argument("golden JSON root must be an object");
    if (!root.contains("cases") || !root.at("cases").is_array() || root.at("cases").empty()) {
        throw std::invalid_argument("golden JSON must contain a non-empty 'cases' array");
    }

    GoldenDocument doc{};
    doc.schema_version = root.value("schema_version", 1);
    if (doc.schema_version != 1) {
        throw std::invalid_argument("unsupported golden schema_version: " +
                                    std::to_string(doc.schema_version));
    }
    doc.family = root.value("family", std::string{});
    doc.checkpoint_id = root.value("checkpoint_id", std::string{});
    doc.reference_oracle = root.value("reference_oracle", std::string{"unknown"});
    doc.prompts_sha256 = root.value("prompts_sha256", std::string{});

    if (root.contains("max_kl_budget")) {
        if (!root.at("max_kl_budget").is_number()) {
            throw std::invalid_argument("golden max_kl_budget must be a number");
        }
        doc.max_kl_budget = root.at("max_kl_budget").get<double>();
        if (!std::isfinite(doc.max_kl_budget) || doc.max_kl_budget < 0.0) {
            throw std::invalid_argument("golden max_kl_budget must be finite and non-negative");
        }
    }
    if (root.contains("max_mean_kl_budget") && !root.at("max_mean_kl_budget").is_null()) {
        if (!root.at("max_mean_kl_budget").is_number()) {
            throw std::invalid_argument("golden max_mean_kl_budget must be a number");
        }
        const double v = root.at("max_mean_kl_budget").get<double>();
        if (!std::isfinite(v) || v < 0.0) {
            throw std::invalid_argument("golden max_mean_kl_budget must be finite and non-negative");
        }
        doc.max_mean_kl_budget = v;
    }
    if (root.contains("min_top1_agreement")) {
        if (!root.at("min_top1_agreement").is_number()) {
            throw std::invalid_argument("golden min_top1_agreement must be a number");
        }
        doc.min_top1_agreement = root.at("min_top1_agreement").get<double>();
        if (!std::isfinite(doc.min_top1_agreement) || doc.min_top1_agreement < 0.0 ||
            doc.min_top1_agreement > 1.0) {
            throw std::invalid_argument("golden min_top1_agreement must be in [0, 1]");
        }
    }

    doc.cases.reserve(root.at("cases").size());
    for (const auto& item : root.at("cases")) {
        if (!item.is_object()) throw std::invalid_argument("golden case entry must be an object");
        GoldenCase gc{};
        gc.name = item.at("name").get<std::string>();
        gc.effort = item.value("effort", std::string{});
        gc.prompt_ids = item.at("prompt_ids").get<std::vector<int32_t>>();
        if (gc.prompt_ids.empty()) {
            throw std::invalid_argument("golden case '" + gc.name + "' has empty prompt_ids");
        }
        if (item.contains("messages") && !item.at("messages").is_null()) {
            if (!item.at("messages").is_array()) {
                throw std::invalid_argument("golden case '" + gc.name + "' messages must be an array");
            }
            gc.messages = parse::json_checked<nlohmann::ordered_json>(item.at("messages").dump());
        }
        gc.prefill = item.at("prefill");
        if (item.contains("decode")) {
            if (!item.at("decode").is_array()) {
                throw std::invalid_argument("golden case '" + gc.name + "' decode must be an array");
            }
            const auto& dec = item.at("decode");
            gc.decode.reserve(dec.size());
            for (std::size_t i = 0; i < dec.size(); ++i) {
                const auto& step = dec[i];
                if (!step.is_object()) {
                    throw std::invalid_argument("golden decode step must be an object");
                }
                GoldenDecodeStep ds{};
                ds.input_token = step.at("input_token").get<int32_t>();
                ds.pos = step.value("pos", static_cast<int>(gc.prompt_ids.size() + i));
                ds.fingerprint = step;
                gc.decode.push_back(std::move(ds));
            }
        }
        if (item.contains("verify_m8") && !item.at("verify_m8").is_null()) {
            if (!item.at("verify_m8").is_array()) {
                throw std::invalid_argument("golden case '" + gc.name + "' verify_m8 must be an array");
            }
            for (const auto& vstep : item.at("verify_m8")) {
                gc.verify_m8.push_back(vstep);
            }
        }
        if (item.contains("greedy_tokens") && !item.at("greedy_tokens").is_null()) {
            gc.greedy_tokens = item.at("greedy_tokens").get<std::vector<int32_t>>();
        }
        doc.cases.push_back(std::move(gc));
    }
    return doc;
}

Thresholds resolve_thresholds(const GoldenDocument& doc, bool has_max_kl_override,
                              double max_kl_override, bool has_max_mean_kl_override,
                              double max_mean_kl_override, bool has_min_top1_override,
                              double min_top1_override) noexcept {
    Thresholds out{};
    out.max_kl = has_max_kl_override ? max_kl_override : doc.max_kl_budget;
    out.max_mean_kl = has_max_mean_kl_override
                          ? max_mean_kl_override
                          : doc.max_mean_kl_budget.value_or(doc.max_kl_budget);
    out.min_top1 = has_min_top1_override ? min_top1_override : doc.min_top1_agreement;
    return out;
}

bool verify_case_prompt_ids(const text::ChatFormat& fmt, const GoldenCase& item,
                            const std::string& default_effort,
                            std::vector<int32_t>* rendered_out) {
    if (!item.messages.has_value()) return true;
    text::ChatOptions chat_opts;
    const std::string eff = item.effort.empty() ? default_effort : item.effort;
    if (!eff.empty()) chat_opts.reasoning_effort = eff;
    const text::RenderedPrompt rendered = fmt.render(*item.messages, nlohmann::ordered_json(), chat_opts);
    if (rendered_out != nullptr) *rendered_out = rendered.ids;
    return rendered.ids == item.prompt_ids;
}

nlohmann::ordered_json build_summary_json(bool pass, const Totals& totals,
                                          bool prompt_ids_match,
                                          std::string_view reference_oracle,
                                          nlohmann::ordered_json shapes,
                                          nlohmann::ordered_json cases) {
    auto finite_or_null = [](double v) -> nlohmann::ordered_json {
        return std::isfinite(v) ? nlohmann::ordered_json(v) : nlohmann::ordered_json(nullptr);
    };
    nlohmann::ordered_json doc;
    doc["pass"] = pass;
    doc["max_kl"] = finite_or_null(totals.max_kl);
    doc["mean_kl"] = finite_or_null(totals.mean_kl());
    doc["top1_rate"] = finite_or_null(totals.top1_rate());
    doc["non_finite_stages"] = totals.non_finite_stages;
    doc["prompt_ids_match"] = prompt_ids_match;
    doc["reference_oracle"] = std::string(reference_oracle);
    doc["stages"] = totals.stages;
    doc["top1_matches"] = totals.top1;
    doc["mean_rmse"] = finite_or_null(totals.mean_rmse());
    doc["max_rmse"] = finite_or_null(totals.max_rmse);
    doc["mean_cosine"] = finite_or_null(totals.mean_cosine());
    doc["min_cosine"] = finite_or_null(totals.min_cosine);
    doc["max_abs_diff"] = finite_or_null(totals.max_diff);
    if (!shapes.is_null() && !shapes.empty()) doc["shapes"] = std::move(shapes);
    if (!cases.is_null() && !cases.empty()) doc["cases"] = std::move(cases);
    return doc;
}

}  // namespace seppia::cli::validate_core

namespace seppia::cli {

Options make_phase2_logits_options(const Options& base) {
    Options out = base;
    out.overrides.drafter = draft::Kind::none;
    out.drafter.weights_path.reset();
    out.drafter.suffix_corpus_path.reset();
    return out;
}

gpu::CtxLimit compute_path_ctx(const Options& opt, std::size_t longest_prompt, int path_tokens) {
    const std::size_t total =
        longest_prompt + static_cast<std::size_t>(std::max(0, path_tokens)) + 64u;
    const int needed = static_cast<int>(((total + 4095u) / 4096u) * 4096u);
    if (opt.overrides.ctx.has_value() && opt.overrides.ctx->mode == gpu::CtxMode::auto_fit) {
        if (opt.overrides.ctx->is_uncapped_auto()) return gpu::CtxLimit::auto_uncapped();
        return gpu::CtxLimit{gpu::CtxMode::auto_fit, std::max(opt.overrides.ctx->tokens, needed)};
    }
    const int cur = opt.overrides.ctx.has_value() ? opt.overrides.ctx->tokens : 8192;
    return gpu::CtxLimit{gpu::CtxMode::fixed, std::max(cur, needed)};
}

int32_t argmax_token(std::span<const float> logits) {
    return validate_core::argmax_token(logits);
}

double argmax_logit_gap(std::span<const float> logits, int32_t token_id) {
    return validate_core::argmax_logit_gap(logits, token_id);
}

StageMetrics compare_golden_logits(const nlohmann::json& golden, std::span<const float> logits) {
    return validate_core::compare_logits(golden, logits);
}

LogitsBinaryHeader read_logits_binary_header(std::istream& in) {
    std::array<char, 8> magic{};
    in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (!in || magic != validate_core::k_logits_magic) {
        throw std::runtime_error("invalid logits file header");
    }
    std::uint64_t header_bytes = 0;
    in.read(reinterpret_cast<char*>(&header_bytes), sizeof(header_bytes));
    if (!in || header_bytes == 0 || header_bytes > k_max_logits_header_bytes) {
        throw std::runtime_error("invalid logits file header length");
    }
    std::string header_str(static_cast<std::size_t>(header_bytes), '\0');
    in.read(header_str.data(), static_cast<std::streamsize>(header_bytes));
    if (!in) throw std::runtime_error("truncated logits file header");

    nlohmann::json doc = parse::json_checked<nlohmann::json>(header_str);
    if (!doc.is_object() || !doc.contains("vocab_size") || !doc.contains("cases") ||
        !doc.at("cases").is_array()) {
        throw std::runtime_error("invalid logits file header schema");
    }
    const std::size_t vocab_size = doc.at("vocab_size").get<std::size_t>();
    if (vocab_size == 0 || vocab_size > k_max_logits_vocab_size) {
        throw std::runtime_error("invalid logits vocab_size");
    }
    return LogitsBinaryHeader{vocab_size, std::move(doc)};
}

}  // namespace seppia::cli
