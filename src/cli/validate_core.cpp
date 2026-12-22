#include "cli/validate_core.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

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
        return gpu::CtxLimit{gpu::CtxMode::auto_fit, std::max(opt.overrides.ctx->tokens, needed)};
    }
    const int cur = opt.overrides.ctx.has_value() ? opt.overrides.ctx->tokens : 8192;
    return gpu::CtxLimit{gpu::CtxMode::fixed, std::max(cur, needed)};
}

int32_t argmax_token(std::span<const float> logits) {
    if (logits.empty()) throw std::runtime_error("empty logits vector");
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

StageMetrics compare_golden_logits(const nlohmann::json& golden, std::span<const float> logits) {
    const int32_t arg = argmax_token(logits);
    const double mx = static_cast<double>(logits[static_cast<std::size_t>(arg)]);
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v) - mx);
    const double lse_c = mx + std::log(sum_exp);
    const double lse_g = golden.at("logsumexp").get<double>();
    const auto& ids = golden.at("top_ids");
    const auto& vals = golden.at("top_logits");
    if (!ids.is_array() || !vals.is_array() || ids.empty() || ids.size() != vals.size()) {
        throw std::runtime_error("invalid golden top_ids/top_logits arrays");
    }

    StageMetrics st;
    double p_in = 0.0;
    double q_in = 0.0;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        const int64_t id = ids[k].get<int64_t>();
        if (id < 0 || static_cast<std::size_t>(id) >= logits.size()) {
            throw std::out_of_range("golden token id " + std::to_string(id) +
                                    " out of logits range [0, " + std::to_string(logits.size()) +
                                    ")");
        }
        const double lp = vals[k].get<double>() - lse_g;
        const double lq = static_cast<double>(logits[static_cast<std::size_t>(id)]) - lse_c;
        const double p = std::exp(lp);
        st.kl += p * (lp - lq);
        p_in += p;
        q_in += std::exp(lq);
        st.max_diff = std::max(
            st.max_diff,
            std::fabs(vals[k].get<double>() - static_cast<double>(logits[static_cast<std::size_t>(id)])));
    }
    const double p_rem = std::max(0.0, 1.0 - p_in);
    const double q_rem = std::max(1e-30, 1.0 - q_in);
    if (p_rem > 0.0) st.kl += p_rem * std::log(p_rem / q_rem);
    st.top1 = static_cast<int64_t>(arg) == ids[0].get<int64_t>();
    return st;
}

LogitsBinaryHeader read_logits_binary_header(std::istream& in) {
    std::array<char, 8> magic{};
    in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (!in || magic != k_logits_magic) {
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

    nlohmann::json doc = nlohmann::json::parse(header_str);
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
