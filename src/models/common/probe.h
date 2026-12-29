#pragma once

#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "models/common/registry.h"
#include "spec/dflash2/config.h"
#include "vision/probe.h"
#include "weights/layout.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models {

struct JsonProbeView {
    const nlohmann::json& root;
    const nlohmann::json& text;
};

inline int json_int(const nlohmann::json& j, const char* key, int fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) return fallback;
    return it->get<int>();
}

inline int json_int_or_first(const nlohmann::json& j, const char* key, int fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end()) return fallback;
    if (it->is_number_integer()) return it->get<int>();
    if (it->is_array() && !it->empty() && (*it)[0].is_number_integer()) {
        return (*it)[0].get<int>();
    }
    return fallback;
}

inline float json_float(const nlohmann::json& j, const char* key, float fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return fallback;
    return it->get<float>();
}

inline int gguf_int(const weights::gguf::File& file, std::string_view prefix, std::string_view suffix, int fallback) {
    if (prefix.empty()) return fallback;
    const std::string key = std::string(prefix) + std::string(suffix);
    if (auto v = file.kv_u64(key)) return static_cast<int>(*v);
    if (auto v = file.kv_i64(key)) return static_cast<int>(*v);
    return fallback;
}

inline float gguf_float(const weights::gguf::File& file, std::string_view prefix, std::string_view suffix, float fallback) {
    if (prefix.empty()) return fallback;
    if (auto v = file.kv_f64(std::string(prefix) + std::string(suffix))) return static_cast<float>(*v);
    return fallback;
}

inline std::vector<uint64_t> gguf_u64_arr(const weights::gguf::File& file, std::string_view prefix,
                                          std::string_view suffix) {
    if (prefix.empty()) return {};
    return weights::gguf_u64_array(file, std::string(prefix) + std::string(suffix));
}

inline void parse_common_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    cfg.hidden = json_int(text, "hidden_size", cfg.hidden);
    cfg.num_layers = json_int(text, "num_hidden_layers", cfg.num_layers);
    cfg.q_heads = json_int(text, "num_attention_heads", cfg.q_heads);
    cfg.kv_heads = json_int(text, "num_key_value_heads", cfg.kv_heads > 0 ? cfg.kv_heads : cfg.q_heads);
    const int derived_hd = (cfg.q_heads > 0 && cfg.hidden > 0) ? (cfg.hidden / cfg.q_heads) : 0;
    cfg.head_dim = json_int(text, "head_dim", cfg.head_dim > 0 ? cfg.head_dim : derived_hd);
    cfg.inter_size = json_int(text, "moe_intermediate_size", json_int(text, "intermediate_size", cfg.inter_size));
    cfg.experts = json_int(text, "num_experts",
                           json_int(text, "num_local_experts", json_int(text, "n_routed_experts", cfg.experts)));
    cfg.top_k = json_int(text, "num_experts_per_tok", cfg.top_k);
    cfg.vocab_size = json_int(text, "vocab_size", cfg.vocab_size);
    cfg.max_position_embeddings =
        json_int(text, "max_position_embeddings", cfg.max_position_embeddings);
    cfg.sliding_window = json_int(text, "sliding_window", cfg.sliding_window);
    cfg.rope_theta = json_float(text, "rope_theta", cfg.rope_theta);
    float partial_rotary = json_float(text, "partial_rotary_factor", 0.0f);
    if (auto it = text.find("rope_parameters"); it != text.end() && it->is_object()) {
        cfg.rope_theta = json_float(*it, "rope_theta", cfg.rope_theta);
        partial_rotary = json_float(*it, "partial_rotary_factor", partial_rotary);
    }
    if (partial_rotary > 0.0f && cfg.head_dim > 0) {
        cfg.rotary_dim = static_cast<int>(partial_rotary * static_cast<float>(cfg.head_dim) + 0.5f);
    }
    cfg.rms_norm_eps = json_float(text, "rms_norm_eps", cfg.rms_norm_eps);
    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        cfg.has_vision = true;
    }
}

inline void parse_common_gguf(const weights::gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    cfg.hidden = gguf_int(file, pfx, "embedding_length", cfg.hidden);
    cfg.num_layers = gguf_int(file, pfx, "block_count", cfg.num_layers);
    cfg.q_heads = gguf_int(file, pfx, "attention.head_count", cfg.q_heads);
    cfg.kv_heads = gguf_int(file, pfx, "attention.head_count_kv", cfg.kv_heads > 0 ? cfg.kv_heads : cfg.q_heads);
    const int derived_hd = (cfg.q_heads > 0 && cfg.hidden > 0) ? (cfg.hidden / cfg.q_heads) : 0;
    cfg.head_dim = gguf_int(file, pfx, "attention.key_length", cfg.head_dim > 0 ? cfg.head_dim : derived_hd);
    cfg.inter_size = gguf_int(file, pfx, "expert_feed_forward_length",
                              gguf_int(file, pfx, "feed_forward_length", cfg.inter_size));
    cfg.experts = gguf_int(file, pfx, "expert_count", cfg.experts);
    cfg.top_k = gguf_int(file, pfx, "expert_used_count", cfg.top_k);
    cfg.rope_theta = gguf_float(file, pfx, "rope.freq_base", cfg.rope_theta);
    cfg.rms_norm_eps = gguf_float(file, pfx, "attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    cfg.sliding_window = gguf_int(file, pfx, "attention.sliding_window", cfg.sliding_window);
    cfg.max_position_embeddings =
        gguf_int(file, pfx, "context_length", cfg.max_position_embeddings);
    if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens");
        toks != nullptr && !toks->empty() && cfg.vocab_size == 0) {
        cfg.vocab_size = static_cast<int>(toks->size());
    }
    if (auto v = gguf_int(file, pfx, "vocab_size", 0); v > 0) cfg.vocab_size = v;
    cfg.rotary_dim = gguf_int(file, pfx, "rope.dimension_count", cfg.rotary_dim);
}

inline void finalize_standard_transformer(const JsonProbeView* view, ModelConfig& cfg) {
    if (cfg.vocab_padded == 0) cfg.vocab_padded = cfg.vocab_size;
    cfg.num_visits = cfg.num_layers;
    int full_cnt = cfg.num_layers;
    if (view != nullptr) {
        const nlohmann::json& text = view->text;
        if (auto it = text.find("layer_types"); it != text.end() && it->is_array() && !it->empty()) {
            full_cnt = 0;
            for (const auto& lt : *it) {
                if (lt.is_string() && lt.get<std::string>() == "full_attention") ++full_cnt;
            }
        } else if (cfg.full_attn_interval > 0) {
            full_cnt = cfg.num_layers / cfg.full_attn_interval;
        }
    } else if (cfg.full_attn_interval > 0) {
        full_cnt = cfg.num_layers / cfg.full_attn_interval;
    }
    cfg.full_visits = full_cnt;
    cfg.sliding_visits = 0;
    cfg.rope_kind = RopeKind::neox;
}

inline vision::Layout probe_vision_merger(const weights::checkpoint::Bundle& bundle,
                                          const FootprintProbeInput& in) {
    return vision::probe_merger(bundle, in.config.hidden, in.profile.precision.vision,
                                in.facts.has_fp8);
}

inline spec::Kind dflash2_drafter_for_path(const std::filesystem::path& path) {
    return spec::dflash2::is_dflash2_checkpoint(path) ? spec::Kind::dflash2 : spec::Kind::none;
}

template <spec::Kind (*SidecarFn)(const weights::checkpoint::Bundle&)>
inline spec::Kind sidecar_drafter_for_path(const std::filesystem::path& path) {
    if (spec::dflash2::is_dflash2_checkpoint(path)) return spec::Kind::dflash2;
    if (path.empty()) return spec::Kind::none;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return spec::Kind::none;
    try {
        return SidecarFn(weights::checkpoint::Bundle(path));
    } catch (...) {
        return spec::Kind::none;
    }
}

}  // namespace seppia::models
