#include "models/common/registry.h"

#include "core/host/gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace seppia::models {
namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

bool has_extension_ci(const std::filesystem::path& p, std::string_view ext) {
    return to_lower_ascii(p.extension().string()) == ext;
}

std::optional<std::filesystem::path> find_single_gguf(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) return std::nullopt;
    std::optional<std::filesystem::path> found;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        if (!has_extension_ci(entry.path(), ".gguf")) continue;
        if (!found || entry.path().filename().string() < found->filename().string()) {
            found = entry.path();
        }
    }
    return found;
}

int json_int(const nlohmann::json& j, const char* key, int fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) return fallback;
    return it->get<int>();
}

float json_float(const nlohmann::json& j, const char* key, float fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return fallback;
    return it->get<float>();
}

void parse_json_config(const nlohmann::json& root, DetectedModel& out) {
    const nlohmann::json& text =
        (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"]
                                                                          : root;

    std::string arch_str;
    if (auto it = root.find("model_type"); it != root.end() && it->is_string()) {
        arch_str = it->get<std::string>();
    }
    if (classify_arch(arch_str) == ArchFamily::unknown) {
        if (auto it = text.find("model_type"); it != text.end() && it->is_string()) {
            const std::string sub = it->get<std::string>();
            if (classify_arch(sub) != ArchFamily::unknown) arch_str = sub;
        }
    }
    if (classify_arch(arch_str) == ArchFamily::unknown) {
        if (auto it = root.find("architectures");
            it != root.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
            arch_str = (*it)[0].get<std::string>();
        }
    }

    out.arch_name = arch_str;
    out.family = classify_arch(arch_str);

    ModelConfig cfg = (out.family == ArchFamily::inkling2) ? ModelConfig::inkling2_mini()
                                                           : ModelConfig{};
    cfg.hidden = json_int(text, "hidden_size", cfg.hidden);
    cfg.num_layers = json_int(text, "num_hidden_layers", cfg.num_layers);
    cfg.q_heads = json_int(text, "num_attention_heads", cfg.q_heads);
    cfg.kv_heads = json_int(text, "num_key_value_heads", cfg.kv_heads > 0 ? cfg.kv_heads : cfg.q_heads);
    const int derived_hd = (cfg.q_heads > 0 && cfg.hidden > 0) ? (cfg.hidden / cfg.q_heads) : 0;
    cfg.head_dim = json_int(text, "head_dim", cfg.head_dim > 0 ? cfg.head_dim : derived_hd);
    cfg.inter_size = json_int(text, "moe_intermediate_size",
                              json_int(text, "intermediate_size", cfg.inter_size));
    cfg.experts = json_int(text, "num_experts",
                           json_int(text, "num_local_experts",
                                    json_int(text, "n_routed_experts", cfg.experts)));
    cfg.top_k = json_int(text, "num_experts_per_tok", cfg.top_k);
    cfg.vocab_size = json_int(text, "vocab_size", cfg.vocab_size);
    if (out.family != ArchFamily::inkling2 && cfg.vocab_padded == 0) {
        cfg.vocab_padded = cfg.vocab_size;
    }
    cfg.sliding_window = json_int(text, "sliding_window", cfg.sliding_window);
    cfg.rope_theta = json_float(text, "rope_theta", cfg.rope_theta);
    cfg.rms_norm_eps = json_float(text, "rms_norm_eps", cfg.rms_norm_eps);
    cfg.loop_start = json_int(text, "loop_start", cfg.loop_start);
    cfg.loop_end = json_int(text, "loop_end", cfg.loop_end);
    cfg.loop_passes = json_int(text, "loop_passes", cfg.loop_passes);
    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        cfg.has_vision = true;
    }
    if (out.family != ArchFamily::inkling2) {
        cfg.num_visits = cfg.num_layers;
        cfg.full_visits = cfg.num_layers;
        cfg.sliding_visits = 0;
        cfg.rope_kind = RopeKind::neox;
    }
    out.config = cfg;
}

void parse_gguf_config(const std::filesystem::path& gguf_path, DetectedModel& out) {
    const gguf::File file(gguf_path);
    const std::string arch(file.kv_string("general.architecture").value_or(""));
    out.arch_name = arch;
    out.family = classify_arch(arch);

    ModelConfig cfg = (out.family == ArchFamily::inkling2) ? ModelConfig::inkling2_mini()
                                                           : ModelConfig{};
    const std::string pfx = arch.empty() ? std::string() : arch + ".";
    auto kv_i = [&](std::string_view suffix, int fallback) -> int {
        if (pfx.empty()) return fallback;
        if (auto v = file.kv_u64(pfx + std::string(suffix))) return static_cast<int>(*v);
        if (auto v = file.kv_i64(pfx + std::string(suffix))) return static_cast<int>(*v);
        return fallback;
    };
    auto kv_f = [&](std::string_view suffix, float fallback) -> float {
        if (pfx.empty()) return fallback;
        if (auto v = file.kv_f64(pfx + std::string(suffix))) return static_cast<float>(*v);
        return fallback;
    };

    cfg.hidden = kv_i("embedding_length", cfg.hidden);
    cfg.num_layers = kv_i("block_count", cfg.num_layers);
    cfg.q_heads = kv_i("attention.head_count", cfg.q_heads);
    cfg.kv_heads = kv_i("attention.head_count_kv", cfg.kv_heads > 0 ? cfg.kv_heads : cfg.q_heads);
    const int derived_hd = (cfg.q_heads > 0 && cfg.hidden > 0) ? (cfg.hidden / cfg.q_heads) : 0;
    cfg.head_dim = kv_i("attention.key_length", cfg.head_dim > 0 ? cfg.head_dim : derived_hd);
    cfg.inter_size = kv_i("expert_feed_forward_length",
                          kv_i("feed_forward_length", cfg.inter_size));
    cfg.experts = kv_i("expert_count", cfg.experts);
    cfg.top_k = kv_i("expert_used_count", cfg.top_k);
    cfg.rope_theta = kv_f("rope.freq_base", cfg.rope_theta);
    cfg.rms_norm_eps = kv_f("attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    cfg.sliding_window = kv_i("attention.sliding_window", cfg.sliding_window);
    if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens");
        toks != nullptr && !toks->empty() && cfg.vocab_size == 0) {
        cfg.vocab_size = static_cast<int>(toks->size());
    }
    if (auto v = kv_i("vocab_size", 0); v > 0) cfg.vocab_size = v;
    if (out.family != ArchFamily::inkling2) {
        if (cfg.vocab_padded == 0) cfg.vocab_padded = cfg.vocab_size;
        cfg.num_visits = cfg.num_layers;
        cfg.full_visits = cfg.num_layers;
        cfg.sliding_visits = 0;
        cfg.rope_kind = RopeKind::neox;
    }
    out.config = cfg;
}

struct RegistryState {
    std::mutex mu;
    std::array<RuntimeFactory, 8> factories{};
};

RegistryState& registry_state() {
    static RegistryState state;
    return state;
}

}

ArchFamily classify_arch(std::string_view name) noexcept {
    if (name.empty()) return ArchFamily::unknown;
    const std::string low = to_lower_ascii(name);
    if (low.find("inkling") != std::string::npos) return ArchFamily::inkling2;
    if (low.find("qwen3") != std::string::npos) return ArchFamily::qwen3;
    if (low.find("llama") != std::string::npos) return ArchFamily::llama;
    if (low.find("gemma") != std::string::npos) return ArchFamily::gemma;
    if (low.find("deepseek") != std::string::npos) return ArchFamily::deepseek;
    return ArchFamily::unknown;
}

DetectedModel detect_model(const std::filesystem::path& model_path) {
    DetectedModel out{};
    if (model_path.empty()) {
        throw std::invalid_argument("models::detect_model: empty model_path");
    }

    if (std::filesystem::is_regular_file(model_path) && has_extension_ci(model_path, ".gguf")) {
        parse_gguf_config(model_path, out);
        return out;
    }

    const std::filesystem::path dir =
        std::filesystem::is_directory(model_path) ? model_path : model_path.parent_path();
    const std::filesystem::path cfg_path = dir / "config.json";
    if (std::filesystem::is_regular_file(cfg_path)) {
        std::ifstream f(cfg_path);
        if (!f) throw std::runtime_error("models::detect_model: cannot open " + cfg_path.string());
        nlohmann::json j = nlohmann::json::parse(f);
        parse_json_config(j, out);
        return out;
    }

    if (auto gguf = find_single_gguf(dir)) {
        parse_gguf_config(*gguf, out);
        return out;
    }

    out.family = ArchFamily::inkling2;
    out.arch_name = "inkling2";
    out.config = ModelConfig::inkling2_mini();
    return out;
}

void register_factory(ArchFamily family, RuntimeFactory factory) {
    const auto idx = static_cast<std::size_t>(family);
    auto& st = registry_state();
    std::lock_guard lock(st.mu);
    if (idx < st.factories.size()) st.factories[idx] = factory;
}

bool has_factory(ArchFamily family) noexcept {
    const auto idx = static_cast<std::size_t>(family);
    auto& st = registry_state();
    std::lock_guard lock(st.mu);
    return idx < st.factories.size() && st.factories[idx] != nullptr;
}

std::unique_ptr<ModelRuntime> open_model(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    const DetectedModel detected = detect_model(cfg.model_path);
    RuntimeFactory fn = nullptr;
    {
        const auto idx = static_cast<std::size_t>(detected.family);
        auto& st = registry_state();
        std::lock_guard lock(st.mu);
        if (idx < st.factories.size()) fn = st.factories[idx];
    }
    if (fn == nullptr) {
        const std::string label =
            detected.arch_name.empty() ? std::string(name_of(detected.family)) : detected.arch_name;
        throw std::runtime_error("models::open_model: unsupported model architecture '" + label + "'");
    }
    RuntimeConfig effective = cfg;
    if (effective.model.hidden == 0) effective.model = detected.config;
    return fn(effective, std::move(edit_plan));
}

}
