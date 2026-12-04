#include "models/common/dflash2.h"

#include "core/host/check.h"
#include "core/host/os.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace seppia::dflash2 {
namespace {

float splitmix_uniform(uint64_t seed, int slot) noexcept {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(slot) + 1ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

bool is_dflash2_arch_name(std::string_view arch) noexcept {
    return arch == "DFlash2DraftModel" || arch == "DFlash2BeamDraftModel" ||
           arch == "MiniMaxDFlash2DraftModel";
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    SEPPIA_CHECK(in.good(), "dflash2: failed to open " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}

int Config::effective_ring_slots(int max_ctx_tokens) const noexcept {
    const int base = std::max(max_ctx_tokens, block_size);
    if (use_sliding_window && sliding_window > 0) return sliding_window;
    return base;
}

void Config::validate() const {
    SEPPIA_CHECK(hidden_size > 0 && (hidden_size % 8) == 0,
                 "dflash2: hidden_size must be positive and divisible by 8");
    SEPPIA_CHECK(intermediate_size > 0, "dflash2: intermediate_size must be positive");
    SEPPIA_CHECK(num_layers > 0, "dflash2: num_layers must be positive");
    SEPPIA_CHECK(num_attention_heads > 0 && num_kv_heads > 0 &&
                     (num_attention_heads % num_kv_heads) == 0,
                 "dflash2: invalid attention head counts");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128,
                 "dflash2: head_dim must be 64 or 128");
    SEPPIA_CHECK(vocab_size > 0, "dflash2: vocab_size must be positive");
    SEPPIA_CHECK(block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2: block_size out of supported range [2, 16]");
    SEPPIA_CHECK(mask_token_id >= 0 && mask_token_id < vocab_size,
                 "dflash2: mask_token_id out of vocab range");
    SEPPIA_CHECK(rms_norm_eps > 0.0f, "dflash2: rms_norm_eps must be positive");
    SEPPIA_CHECK(rope_theta > 1.0f, "dflash2: rope_theta must be > 1");
    SEPPIA_CHECK(!target_layer_ids.empty(), "dflash2: target_layer_ids must not be empty");
    if (conv_kernel_size > 0) {
        SEPPIA_CHECK(conv_kernel_size <= k_max_conv_taps,
                     "dflash2: conv_kernel_size exceeds max supported taps");
        SEPPIA_CHECK(conv_group_size > 0 && (hidden_size % conv_group_size) == 0,
                     "dflash2: conv_group_size must divide hidden_size");
    }
    SEPPIA_CHECK(selector_rank > 0 && selector_rank <= k_max_selector_rank,
                 "dflash2: selector_rank out of supported range");
    SEPPIA_CHECK(selector_top_k >= 1 && selector_top_k <= k_max_top_k,
                 "dflash2: selector_top_k out of supported range");
}

Config parse_config_json(std::string_view json_text) {
    const nlohmann::json j = nlohmann::json::parse(json_text.begin(), json_text.end());
    Config cfg{};
    cfg.hidden_size = j.at("hidden_size").get<int>();
    cfg.intermediate_size = j.at("intermediate_size").get<int>();
    cfg.num_layers = j.at("num_hidden_layers").get<int>();
    cfg.num_attention_heads = j.at("num_attention_heads").get<int>();
    cfg.num_kv_heads = j.value("num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim = j.value("head_dim", cfg.hidden_size / std::max(cfg.num_attention_heads, 1));
    cfg.vocab_size = j.at("vocab_size").get<int>();
    cfg.num_target_layers = j.value("num_target_layers", 0);
    cfg.sliding_window = j.value("sliding_window", 0);
    cfg.use_sliding_window = j.value("use_sliding_window", cfg.sliding_window > 0);
    cfg.is_causal = j.value("is_causal", false);
    cfg.rms_norm_eps = j.value("rms_norm_eps", 1e-6f);

    if (j.contains("rope_parameters") && j["rope_parameters"].is_object() &&
        j["rope_parameters"].contains("rope_theta")) {
        cfg.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
    } else if (j.contains("rope_theta")) {
        cfg.rope_theta = j["rope_theta"].get<float>();
    }

    const nlohmann::json& dc = j.at("dflash_config");
    cfg.block_size = dc.value("block_size", 8);
    cfg.mask_token_id = dc.at("mask_token_id").get<int32_t>();
    cfg.conv_kernel_size = dc.value("conv_kernel_size", 0);
    cfg.conv_group_size = dc.value("conv_group_size", 0);
    cfg.selector_rank = dc.value("selector_rank", 0);
    cfg.selector_top_k = dc.value("selector_top_k", 16);
    if (dc.contains("final_logit_softcapping") && !dc["final_logit_softcapping"].is_null()) {
        cfg.final_logit_softcapping = dc["final_logit_softcapping"].get<float>();
    }
    cfg.output_multiplier = dc.value("output_multiplier", 1.0f);
    cfg.shift_label = dc.value("shift_label", false);
    if (dc.contains("valid_vocab_size") && !dc["valid_vocab_size"].is_null()) {
        cfg.valid_vocab_size = dc["valid_vocab_size"].get<int>();
    }
    const std::string mode = dc.value("selector_softcap_mode", std::string("before_correction"));
    if (mode == "after_correction") {
        cfg.softcap_mode = SoftcapMode::after_correction;
    } else if (mode == "before_correction") {
        cfg.softcap_mode = SoftcapMode::before_correction;
    } else {
        throw std::invalid_argument("dflash2: unknown selector_softcap_mode  + mode + ");
    }
    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
        cfg.target_layer_ids = dc["target_layer_ids"].get<std::vector<int>>();
    }
    cfg.validate();
    return cfg;
}

Config load_config(const std::filesystem::path& checkpoint_dir) {
    return parse_config_json(read_text_file(checkpoint_dir / "config.json"));
}

std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return std::nullopt;
    std::filesystem::path dir = path;
    if (std::filesystem::is_regular_file(path, ec)) {
        dir = path.parent_path();
    }
    if (!std::filesystem::is_directory(dir, ec)) return std::nullopt;
    if (!std::filesystem::is_regular_file(dir / "config.json", ec)) return std::nullopt;
    return dir;
}

bool is_dflash2_checkpoint(const std::filesystem::path& path) {
    const auto dir = resolve_checkpoint_dir(path);
    if (!dir.has_value()) return false;
    try {
        const nlohmann::json j = nlohmann::json::parse(read_text_file(*dir / "config.json"));
        if (j.contains("architectures") && j["architectures"].is_array()) {
            for (const auto& a : j["architectures"]) {
                if (a.is_string() && is_dflash2_arch_name(a.get<std::string>())) return true;
            }
        }
        if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
            const auto& dc = j["dflash_config"];
            if (dc.value("selector_rank", 0) > 0) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

std::vector<double> grouped_conv_ref(std::span<const double> x, std::span<const double> delta,
                                     std::span<const double> base, int tokens, int hidden,
                                     int block_size, int taps, int group_size, int delta_row_stride,
                                     int delta_side_offset) {
    SEPPIA_CHECK(tokens >= 0 && hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv_ref: invalid shape");
    const int num_groups = hidden / group_size;
    std::vector<double> out(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden),
                            0.0);
    for (int r = 0; r < tokens; ++r) {
        const int pos_in_block = r % block_size;
        const std::size_t d_row =
            static_cast<std::size_t>(r) * static_cast<std::size_t>(delta_row_stride) +
            static_cast<std::size_t>(delta_side_offset);
        for (int c = 0; c < hidden; ++c) {
            const int g = c / group_size;
            double acc = (base[static_cast<std::size_t>(c)] +
                          delta[d_row + static_cast<std::size_t>(g)]) *
                         x[static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden) +
                           static_cast<std::size_t>(c)];
            for (int t = 1; t < taps; ++t) {
                if (pos_in_block >= t) {
                    const double coef =
                        base[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
                             static_cast<std::size_t>(c)] +
                        delta[d_row +
                              static_cast<std::size_t>(t) * static_cast<std::size_t>(num_groups) +
                              static_cast<std::size_t>(g)];
                    acc += coef *
                           x[static_cast<std::size_t>(r - t) * static_cast<std::size_t>(hidden) +
                             static_cast<std::size_t>(c)];
                }
            }
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden) +
                static_cast<std::size_t>(c)] = acc;
        }
    }
    return out;
}

std::vector<double> block_attention_ref(std::span<const double> q, std::span<const double> k_blk,
                                        std::span<const double> v_blk,
                                        std::span<const double> k_ring,
                                        std::span<const double> v_ring, int block_size,
                                        int q_heads, int kv_heads, int head_dim,
                                        int64_t prefix_len, int ring_slots, int sliding_window) {
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     head_dim > 0 && prefix_len >= 0 && ring_slots > 0,
                 "dflash2::block_attention_ref: invalid shape");
    const int gqa = q_heads / kv_heads;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> out(static_cast<std::size_t>(block_size) * static_cast<std::size_t>(q_dim),
                            0.0);

    for (int qi = 0; qi < block_size; ++qi) {
        const int64_t q_pos = prefix_len + qi;
        int64_t k_min = 0;
        if (sliding_window > 0) {
            k_min = std::max<int64_t>(0, q_pos - static_cast<int64_t>(sliding_window - 1));
        }
        k_min = std::max<int64_t>(k_min, prefix_len - static_cast<int64_t>(ring_slots));
        const int64_t ctx_count = std::max<int64_t>(0, prefix_len - k_min);
        const int64_t total_k = ctx_count + block_size;
        std::vector<double> scores(static_cast<std::size_t>(total_k));

        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / gqa;
            const std::size_t q_off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * static_cast<std::size_t>(head_dim);

            double max_s = -std::numeric_limits<double>::infinity();
            for (int64_t t = 0; t < total_k; ++t) {
                const double* k_ptr = nullptr;
                if (t < ctx_count) {
                    const int64_t slot = (k_min + t) % ring_slots;
                    k_ptr = k_ring.data() +
                            static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                            static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                } else {
                    const int64_t bi = t - ctx_count;
                    k_ptr = k_blk.data() +
                            static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) +
                            static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                }
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += q[q_off + static_cast<std::size_t>(d)] * k_ptr[d];
                const double s = dot * scale;
                scores[static_cast<std::size_t>(t)] = s;
                if (s > max_s) max_s = s;
            }

            double sum_w = 0.0;
            for (int64_t t = 0; t < total_k; ++t) {
                const double w = std::exp(scores[static_cast<std::size_t>(t)] - max_s);
                scores[static_cast<std::size_t>(t)] = w;
                sum_w += w;
            }
            const double inv_sum = 1.0 / sum_w;

            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int64_t t = 0; t < total_k; ++t) {
                    const double* v_ptr = nullptr;
                    if (t < ctx_count) {
                        const int64_t slot = (k_min + t) % ring_slots;
                        v_ptr = v_ring.data() +
                                static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                                static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                    } else {
                        const int64_t bi = t - ctx_count;
                        v_ptr = v_blk.data() +
                                static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) +
                                static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
                    }
                    acc += scores[static_cast<std::size_t>(t)] * v_ptr[d];
                }
                out[q_off + static_cast<std::size_t>(d)] = acc * inv_sum;
            }
        }
    }
    return out;
}

SelectorRefResult selector_walk_ref(std::span<const int32_t> cand_ids,
                                    std::span<const double> unary_logits,
                                    std::span<const double> h_sel,
                                    std::span<const double> pred_codebook,
                                    std::span<const double> succ_codebook, int32_t anchor_token,
                                    int slots, int top_k, int rank, double post_softcap,
                                    double temperature, uint64_t seed) {
    SEPPIA_CHECK(slots > 0 && top_k > 0 && rank > 0, "dflash2::selector_walk_ref: invalid shape");
    SelectorRefResult res{};
    res.tokens.resize(static_cast<std::size_t>(slots));
    res.scores.resize(static_cast<std::size_t>(slots) * static_cast<std::size_t>(top_k));

    int32_t pred_tok = anchor_token;
    std::vector<double> probs(static_cast<std::size_t>(top_k));

    for (int s = 0; s < slots; ++s) {
        const std::size_t h_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
        const std::size_t p_off = static_cast<std::size_t>(pred_tok) * static_cast<std::size_t>(rank);
        const std::size_t c_base = static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k);

        for (int c = 0; c < top_k; ++c) {
            const int32_t cand_tok = cand_ids[c_base + static_cast<std::size_t>(c)];
            const std::size_t k_off =
                static_cast<std::size_t>(cand_tok) * static_cast<std::size_t>(rank);
            double dot = 0.0;
            for (int r = 0; r < rank; ++r) {
                dot += (pred_codebook[p_off + static_cast<std::size_t>(r)] *
                        h_sel[h_off + static_cast<std::size_t>(r)]) *
                       succ_codebook[k_off + static_cast<std::size_t>(r)];
            }
            double score = unary_logits[c_base + static_cast<std::size_t>(c)] + dot;
            if (post_softcap > 0.0) score = post_softcap * std::tanh(score / post_softcap);
            res.scores[c_base + static_cast<std::size_t>(c)] = score;
        }

        int best_idx = 0;
        if (temperature <= 0.0) {
            double best_val = -std::numeric_limits<double>::infinity();
            bool has_nan = false;
            for (int c = 0; c < top_k; ++c) {
                const double v = res.scores[c_base + static_cast<std::size_t>(c)];
                if (std::isnan(v)) {
                    best_idx = c;
                    has_nan = true;
                    break;
                }
                if (c == 0 || v > best_val) {
                    best_val = v;
                    best_idx = c;
                }
            }
            (void)has_nan;
        } else {
            double max_s = res.scores[c_base];
            for (int c = 1; c < top_k; ++c) {
                max_s = std::max(max_s, res.scores[c_base + static_cast<std::size_t>(c)]);
            }
            double sum_p = 0.0;
            for (int c = 0; c < top_k; ++c) {
                probs[static_cast<std::size_t>(c)] =
                    std::exp((res.scores[c_base + static_cast<std::size_t>(c)] - max_s) /
                             temperature);
                sum_p += probs[static_cast<std::size_t>(c)];
            }
            const double u = static_cast<double>(splitmix_uniform(seed, s));
            double cum = 0.0;
            best_idx = top_k - 1;
            for (int c = 0; c < top_k; ++c) {
                cum += probs[static_cast<std::size_t>(c)] / sum_p;
                if (u < cum) {
                    best_idx = c;
                    break;
                }
            }
        }
        pred_tok = cand_ids[c_base + static_cast<std::size_t>(best_idx)];
        res.tokens[static_cast<std::size_t>(s)] = pred_tok;
    }
    return res;
}

}
