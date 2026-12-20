#include "models/common/dflash2_config.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::dflash2 {
namespace {

bool is_dflash2_arch_name(std::string_view arch) noexcept {
    return arch.ends_with("DFlash2DraftModel") || arch.ends_with("DFlash2BeamDraftModel");
}

template <class T>
T json_opt(const nlohmann::json& obj, const char* key, T fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    return it->get<T>();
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
    cfg.num_kv_heads = json_opt<int>(j, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim =
        json_opt<int>(j, "head_dim", cfg.hidden_size / std::max(cfg.num_attention_heads, 1));
    cfg.vocab_size = j.at("vocab_size").get<int>();
    cfg.num_target_layers = json_opt<int>(j, "num_target_layers", 0);
    cfg.sliding_window = json_opt<int>(j, "sliding_window", 0);
    cfg.use_sliding_window = json_opt<bool>(j, "use_sliding_window", cfg.sliding_window > 0);
    cfg.is_causal = json_opt<bool>(j, "is_causal", false);
    cfg.rms_norm_eps = json_opt<float>(j, "rms_norm_eps", 1e-6f);

    if (j.contains("rope_parameters") && j["rope_parameters"].is_object() &&
        j["rope_parameters"].contains("rope_theta") &&
        !j["rope_parameters"]["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
    } else if (j.contains("rope_theta") && !j["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_theta"].get<float>();
    }

    const nlohmann::json& dc = j.at("dflash_config");
    cfg.block_size = json_opt<int>(dc, "block_size", json_opt<int>(j, "block_size", 8));
    cfg.mask_token_id = dc.at("mask_token_id").get<int32_t>();
    cfg.conv_kernel_size = json_opt<int>(dc, "conv_kernel_size", 0);
    cfg.conv_group_size = json_opt<int>(dc, "conv_group_size", 0);
    cfg.selector_rank = json_opt<int>(dc, "selector_rank", 0);
    cfg.selector_top_k = json_opt<int>(dc, "selector_top_k", 16);
    cfg.final_logit_softcapping = json_opt<float>(dc, "final_logit_softcapping", 0.0f);
    cfg.output_multiplier = json_opt<float>(dc, "output_multiplier", 1.0f);
    cfg.shift_label = json_opt<bool>(dc, "shift_label", false);
    cfg.valid_vocab_size = json_opt<int>(dc, "valid_vocab_size", 0);
    if (cfg.num_target_layers == 0) {
        cfg.num_target_layers = json_opt<int>(dc, "num_target_layers", 0);
    }
    const std::string mode =
        json_opt<std::string>(dc, "selector_softcap_mode", std::string("before_correction"));
    if (mode == "after_correction") {
        cfg.softcap_mode = SoftcapMode::after_correction;
    } else if (mode == "before_correction") {
        cfg.softcap_mode = SoftcapMode::before_correction;
    } else {
        throw std::invalid_argument("dflash2: unknown selector_softcap_mode: " + mode);
    }
    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
        cfg.target_layer_ids = dc["target_layer_ids"].get<std::vector<int>>();
    }
    cfg.validate();
    return cfg;
}

Config parse_config_gguf(const gguf::File& file) {
    const auto arch = file.kv_string("general.architecture");
    SEPPIA_CHECK(arch.has_value() && *arch == "dflash",
                 "dflash2: GGUF general.architecture must be 'dflash'");

    auto req_int = [&](std::string_view key) -> int {
        if (const auto v = file.kv_i64(key); v.has_value()) {
            SEPPIA_CHECK(*v >= 0 && *v <= std::numeric_limits<int>::max(),
                         "dflash2: GGUF integer out of range for " + std::string(key));
            return static_cast<int>(*v);
        }
        throw std::invalid_argument("dflash2: missing required GGUF key " + std::string(key));
    };
    auto opt_int = [&](std::string_view key, int fallback) -> int {
        if (const auto v = file.kv_i64(key); v.has_value()) {
            SEPPIA_CHECK(*v >= 0 && *v <= std::numeric_limits<int>::max(),
                         "dflash2: GGUF integer out of range for " + std::string(key));
            return static_cast<int>(*v);
        }
        return fallback;
    };
    auto opt_float = [&](std::string_view key, float fallback) -> float {
        if (const auto v = file.kv_f64(key); v.has_value()) {
            return static_cast<float>(*v);
        }
        return fallback;
    };

    Config cfg{};
    cfg.hidden_size = req_int("dflash.embedding_length");
    cfg.intermediate_size = req_int("dflash.feed_forward_length");
    cfg.num_layers = req_int("dflash.block_count");
    cfg.num_attention_heads = req_int("dflash.attention.head_count");
    cfg.num_kv_heads = opt_int("dflash.attention.head_count_kv", cfg.num_attention_heads);
    cfg.head_dim = opt_int("dflash.attention.key_length",
                           cfg.hidden_size / std::max(cfg.num_attention_heads, 1));
    cfg.num_target_layers = opt_int("dflash.num_target_layers", 0);
    cfg.sliding_window = opt_int("dflash.attention.sliding_window", 0);
    cfg.use_sliding_window =
        file.kv_bool("dflash.attention.use_sliding_window").value_or(cfg.sliding_window > 0);
    cfg.is_causal = file.kv_bool("dflash.attention.causal").value_or(false);
    cfg.rms_norm_eps = opt_float("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_theta = opt_float("dflash.rope.freq_base", 10000.0f);

    cfg.block_size = opt_int("dflash.block_size", 8);
    cfg.conv_kernel_size = opt_int("dflash.conv_kernel_size", 0);
    cfg.conv_group_size = opt_int("dflash.conv_group_size", 0);
    cfg.selector_rank = opt_int("dflash.selector_rank", 0);
    cfg.selector_top_k = opt_int("dflash.selector_top_k", 16);
    cfg.final_logit_softcapping = opt_float("dflash.final_logit_softcapping", 0.0f);
    cfg.output_multiplier = opt_float("dflash.output_multiplier", 1.0f);
    cfg.shift_label = file.kv_bool("dflash.shift_label").value_or(false);
    cfg.valid_vocab_size = opt_int("dflash.valid_vocab_size", 0);

    int vocab = opt_int("dflash.vocab_size", 0);
    if (vocab <= 0) {
        if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens")) {
            vocab = static_cast<int>(toks->size());
        } else if (const auto* pred = file.find("selector_predecessor.weight");
                   pred != nullptr && pred->ne.size() == 2) {
            vocab = static_cast<int>(pred->ne[1]);
        } else if (const auto* succ = file.find("selector_successor.weight");
                   succ != nullptr && succ->ne.size() == 2) {
            vocab = static_cast<int>(succ->ne[1]);
        }
    }
    cfg.vocab_size = vocab;

    if (const auto m = file.kv_i64("dflash.mask_token_id"); m.has_value()) {
        SEPPIA_CHECK(*m >= 0 && *m <= std::numeric_limits<int32_t>::max(),
                     "dflash2: GGUF dflash.mask_token_id out of range");
        cfg.mask_token_id = static_cast<int32_t>(*m);
    } else if (const auto tm = file.kv_i64("tokenizer.ggml.mask_token_id"); tm.has_value()) {
        SEPPIA_CHECK(*tm >= 0 && *tm <= std::numeric_limits<int32_t>::max(),
                     "dflash2: GGUF tokenizer.ggml.mask_token_id out of range");
        cfg.mask_token_id = static_cast<int32_t>(*tm);
    } else {
        throw std::invalid_argument(
            "dflash2: missing GGUF dflash.mask_token_id / tokenizer.ggml.mask_token_id");
    }

    if (const auto mode = file.kv_string("dflash.selector_softcap_mode"); mode.has_value()) {
        if (*mode == "after_correction") {
            cfg.softcap_mode = SoftcapMode::after_correction;
        } else if (*mode == "before_correction") {
            cfg.softcap_mode = SoftcapMode::before_correction;
        } else {
            throw std::invalid_argument("dflash2: unknown selector_softcap_mode: " +
                                        std::string(*mode));
        }
    }

    const gguf::Array* layers_arr = file.kv_array("dflash.target_layers");
    SEPPIA_CHECK(layers_arr != nullptr, "dflash2: missing required GGUF key dflash.target_layers");
    auto push_one_based_layer = [&](int64_t raw_id) {
        SEPPIA_CHECK(raw_id >= 1 && (cfg.num_target_layers <= 0 || raw_id <= cfg.num_target_layers),
                     "dflash2: GGUF dflash.target_layers entry out of 1-based range");
        cfg.target_layer_ids.push_back(static_cast<int>(raw_id - 1));
    };
    if (const auto* v = std::get_if<std::vector<int32_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v->size());
        for (int32_t id : *v) push_one_based_layer(id);
    } else if (const auto* v = std::get_if<std::vector<uint32_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v->size());
        for (uint32_t id : *v) push_one_based_layer(static_cast<int64_t>(id));
    } else if (const auto* v = std::get_if<std::vector<int64_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v->size());
        for (int64_t id : *v) push_one_based_layer(id);
    } else if (const auto* v = std::get_if<std::vector<uint64_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v->size());
        for (uint64_t id : *v) {
            SEPPIA_CHECK(id <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                         "dflash2: GGUF dflash.target_layers entry overflows int");
            push_one_based_layer(static_cast<int64_t>(id));
        }
    } else {
        throw std::invalid_argument("dflash2: GGUF dflash.target_layers must be an integer array");
    }

    cfg.validate();
    return cfg;
}

Config load_config(const std::filesystem::path& checkpoint_path) {
    const auto resolved = resolve_checkpoint_path(checkpoint_path);
    if (resolved.has_value() && checkpoint::is_gguf_file(*resolved)) {
        const gguf::File gf(*resolved);
        return parse_config_gguf(gf);
    }
    const std::filesystem::path dir = resolved.value_or(checkpoint_path);
    return parse_config_json(os::read_text(dir / "config.json"));
}

std::optional<std::filesystem::path> resolve_checkpoint_path(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return std::nullopt;
    if (std::filesystem::is_regular_file(path, ec)) {
        if (checkpoint::is_gguf_file(path)) return path;
        const std::filesystem::path dir = path.parent_path();
        if (std::filesystem::is_directory(dir, ec) &&
            std::filesystem::is_regular_file(dir / "config.json", ec)) {
            return dir;
        }
        return std::nullopt;
    }
    if (!std::filesystem::is_directory(path, ec)) return std::nullopt;
    if (std::filesystem::is_regular_file(path / "config.json", ec)) return path;
    return std::nullopt;
}

std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path) {
    const auto resolved = resolve_checkpoint_path(path);
    if (!resolved.has_value()) return std::nullopt;
    std::error_code ec;
    if (!std::filesystem::is_directory(*resolved, ec)) return std::nullopt;
    return resolved;
}

bool is_dflash2_checkpoint(const std::filesystem::path& path) {
    const auto resolved = resolve_checkpoint_path(path);
    if (!resolved.has_value()) return false;
    try {
        if (checkpoint::is_gguf_file(*resolved)) {
            const gguf::File gf(*resolved);
            const auto arch = gf.kv_string("general.architecture");
            return arch.has_value() && *arch == "dflash";
        }
        const nlohmann::json j = nlohmann::json::parse(os::read_text(*resolved / "config.json"));
        if (j.contains("architectures") && j["architectures"].is_array()) {
            for (const auto& a : j["architectures"]) {
                if (a.is_string() && is_dflash2_arch_name(a.get<std::string>())) return true;
            }
        }
        if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
            const auto& dc = j["dflash_config"];
            if (json_opt<int>(dc, "selector_rank", 0) > 0) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

CodebookLayout plan_codebook_layout(int rows, int cols, weights::DenseFormat fmt) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "dflash2: invalid codebook dimensions");
    constexpr std::size_t k_align_bytes = 256;
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t c = static_cast<std::size_t>(cols);
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
    if (fmt == weights::DenseFormat::bf16) {
        data_bytes = r * c * sizeof(uint16_t);
    } else if (fmt == weights::DenseFormat::int8) {
        data_bytes = r * c;
        scale_bytes = r * sizeof(float);
    } else if (fmt == weights::DenseFormat::int4) {
        SEPPIA_CHECK((cols % 128) == 0, "dflash2: int4 codebooks require cols % 128 == 0");
        data_bytes = r * (c / 2u);
        scale_bytes = r * (c / 128u) * sizeof(uint16_t);
    } else {
        throw std::invalid_argument("dflash2: only bf16, int8, and int4 codebooks supported");
    }

    CodebookLayout out{};
    out.scale_bytes = scale_bytes;
    std::size_t cur = 0;
    auto advance_off = [&](std::size_t bytes) {
        const std::size_t off = cur;
        cur = math::align_up(cur + bytes, k_align_bytes);
        return off;
    };
    out.pred_data_off_bytes = advance_off(data_bytes);
    if (scale_bytes > 0) out.pred_scale_off_bytes = advance_off(scale_bytes);
    out.succ_data_off_bytes = advance_off(data_bytes);
    if (scale_bytes > 0) out.succ_scale_off_bytes = advance_off(scale_bytes);
    out.total_bytes = cur;
    return out;
}

std::optional<std::filesystem::path> discover_checkpoint(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (model_path.empty()) return std::nullopt;
    std::error_code ec;
    const fs::path abs = fs::absolute(model_path, ec).lexically_normal();
    const bool is_file = fs::is_regular_file(abs, ec);
    fs::path dir = fs::is_directory(abs, ec) ? abs : abs.parent_path();
    if (dir.filename().empty()) dir = dir.parent_path();
    const std::string dir_stem = parse::ascii_lower(os::path_utf8(dir.filename()));
    const std::string file_stem = is_file ? parse::ascii_lower(os::path_utf8(abs.stem())) : dir_stem;
    const fs::path parent = dir.parent_path();

    std::vector<std::pair<fs::path, std::string>> wanted_dirs;
    wanted_dirs.reserve(10);
    wanted_dirs.emplace_back(dir, "dflash2");
    if (is_file) {
        wanted_dirs.emplace_back(dir, file_stem + "-dflash2");
        wanted_dirs.emplace_back(dir, file_stem + "_dflash2");
        wanted_dirs.emplace_back(dir, file_stem + "-assistant");
    }
    wanted_dirs.emplace_back(parent, file_stem + "-dflash2");
    wanted_dirs.emplace_back(parent, file_stem + "_dflash2");
    wanted_dirs.emplace_back(parent, file_stem + "-assistant");
    if (dir_stem != file_stem) {
        wanted_dirs.emplace_back(parent, dir_stem + "-dflash2");
        wanted_dirs.emplace_back(parent, dir_stem + "_dflash2");
        wanted_dirs.emplace_back(parent, dir_stem + "-assistant");
    }
    wanted_dirs.emplace_back(parent, "dflash2");

    for (const auto& [root, name] : wanted_dirs) {
        if (root.empty() || name.empty()) continue;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec)) continue;
            if (parse::ascii_lower(os::path_utf8(it->path().filename())) != name) continue;
            if (is_dflash2_checkpoint(it->path())) return it->path();
        }
        ec.clear();
    }

    auto scan_gguf_root = [&](const fs::path& root) -> std::optional<fs::path> {
        if (root.empty()) return std::nullopt;
        const std::string exact_file = "dflash-" + file_stem + ".gguf";
        const std::string exact_dir = "dflash-" + dir_stem + ".gguf";
        std::vector<fs::path> exact_hits;
        std::vector<fs::path> prefix_hits;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            if (is_file && it->path() == abs) continue;
            const std::string fname = parse::ascii_lower(os::path_utf8(it->path().filename()));
            if (!fname.starts_with("dflash-") || !fname.ends_with(".gguf")) continue;
            if (fname == exact_file || fname == exact_dir) {
                exact_hits.push_back(it->path());
            } else {
                prefix_hits.push_back(it->path());
            }
        }
        ec.clear();
        auto cmp = [](const fs::path& a, const fs::path& b) {
            return os::path_utf8(a) < os::path_utf8(b);
        };
        std::sort(exact_hits.begin(), exact_hits.end(), cmp);
        std::sort(prefix_hits.begin(), prefix_hits.end(), cmp);
        for (const fs::path& p : exact_hits) {
            if (is_dflash2_checkpoint(p)) return p;
        }
        for (const fs::path& p : prefix_hits) {
            if (is_dflash2_checkpoint(p)) return p;
        }
        return std::nullopt;
    };

    if (auto hit = scan_gguf_root(dir)) return hit;
    return std::nullopt;
}

bool wants_hybrid_dflash2(draft::Kind kind, const draft::Settings& settings,
                          const std::filesystem::path& model_path) {
    if (kind == draft::Kind::dflash2) return settings.has_dflash2_suffix;
    if (kind != draft::Kind::hybrid) return false;
    if (settings.weights_path.has_value()) {
        return is_dflash2_checkpoint(*settings.weights_path);
    }
    return discover_checkpoint(model_path).has_value() || is_dflash2_checkpoint(model_path);
}

TreeSuffixPlan plan_tree_suffix(const draft::SuffixIndex& suffix, int tree_wide_win,
                                int wide_max_tokens, std::span<int32_t> out_tokens,
                                int32_t placeholder_id, int vocab_size) noexcept {
    TreeSuffixPlan plan{};
    const int wide_cap = static_cast<int>(
        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(std::max(0, wide_max_tokens))));
    constexpr int k_hint_cap = seppia::kernels::k_max_tree_nodes - 1;
    const int probe_cap =
        (wide_cap >= 15)
            ? std::min(wide_cap, draft::k_suffix_wide_max_tokens)
            : std::min(static_cast<int>(out_tokens.size()), k_hint_cap);
    if (probe_cap <= 0) return plan;

    const draft::SuffixWideMatch m =
        suffix.lookup_wide(out_tokens.first(static_cast<std::size_t>(probe_cap)));
    if (wide_cap >= 15) {
        const bool trigger =
            (m.count >= 8) &&
            (m.from_corpus
                 ? (m.match_len >= k_suffix_wide_min_match_len)
                 : (m.match_len >= k_suffix_wide_min_match_len ||
                    (tree_wide_win >= 16 && m.match_len >= k_suffix_hint_min_match_len)));
        if (trigger) {
            int eff_win = tree_wide_win;
            if (!m.from_corpus && m.match_len >= k_suffix_wide_min_match_len && m.count >= 16) {
                eff_win = std::max(eff_win, std::min(32, wide_cap + 1));
            }
            int k = 0;
            if (eff_win >= 128 && m.count >= 64 && wide_cap >= 127) k = 127;
            else if (eff_win >= 64 && m.count >= 32 && wide_cap >= 63) k = 63;
            else if (eff_win >= 32 && m.count >= 16 && wide_cap >= 31) k = 31;
            else if (eff_win >= 16 && m.count >= 8 && wide_cap >= 15) k = 15;
            else if (m.match_len >= k_suffix_wide_min_match_len && m.count >= 8 && wide_cap >= 15) {
                k = 15;
            }
            if (k >= 15) {
                const int32_t pad_tok = out_tokens[static_cast<std::size_t>(m.count - 1)];
                for (int i = m.count; i < k; ++i) {
                    out_tokens[static_cast<std::size_t>(i)] = pad_tok;
                }
                plan.wide_tokens = k;
                return plan;
            }
        }
    }

    if (m.count > 0 && m.match_len >= k_suffix_hint_min_match_len) {
        const int n = std::min(m.count, k_hint_cap);
        plan.hint.match_len = m.match_len;
        plan.hint.count = n;
        for (int i = 0; i < n; ++i) {
            int32_t tok = draft::sanitize_token_id(out_tokens[static_cast<std::size_t>(i)],
                                                   placeholder_id);
            if (vocab_size > 0 && tok >= vocab_size) tok = placeholder_id;
            plan.hint.tokens[i] = tok;
        }
    }
    return plan;
}

}
