#include "spec/dflash2/config.h"

#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "weights/io/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "core/json.h"
#include "weights/bundle.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::spec::dflash2 {
namespace {

std::size_t ring_row_bytes(const Config& cfg) {
    SEPPIA_CHECK(cfg.num_kv_heads > 0 && cfg.head_dim > 0 &&
                     cfg.num_kv_heads <= std::numeric_limits<int>::max() / cfg.head_dim,
                 "dflash2: invalid KV width");
    return 2u * static_cast<std::size_t>(cfg.kv_dim()) * sizeof(uint16_t);
}

std::size_t with_checkpoint(std::size_t base, std::size_t ring_bytes) {
    SEPPIA_CHECK(ring_bytes <= (std::numeric_limits<std::size_t>::max() - base) / 2u,
                 "dflash2: KV checkpoint size overflow");
    return base + 2u * ring_bytes;
}

bool is_dflash2_arch_name(std::string_view arch) noexcept {
    return arch.ends_with("DFlash2DraftModel") || arch.ends_with("DFlash2BeamDraftModel");
}

std::string parse_dflash2_arch_prefix(std::string_view arch) {
    constexpr std::string_view k_sfxs[] = {"DFlash2BeamDraftModel", "DFlash2DraftModel"};
    for (const std::string_view sfx : k_sfxs) {
        if (arch.ends_with(sfx) && arch.size() > sfx.size()) {
            return parse::ascii_lower(arch.substr(0, arch.size() - sfx.size()));
        }
    }
    return {};
}

bool is_dflash_sidecar_gguf(std::string_view lower_filename) noexcept {
    return lower_filename.starts_with("dflash") && lower_filename.ends_with(".gguf");
}

template <class T>
T json_opt(const nlohmann::json& obj, const char* key, T fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    return it->get<T>();
}

}

int Config::effective_ring_slots_for(int layer, int max_ctx_tokens,
                                     int full_ring_cap) const noexcept {
    const int base = std::max(max_ctx_tokens, block_size);
    if (is_sliding_layer(layer) && sliding_window > 0) return sliding_window;
    if (full_ring_cap > 0) return std::max(block_size, std::min(base, full_ring_cap));
    return base;
}

int Config::effective_ring_slots(int max_ctx_tokens, int full_ring_cap) const noexcept {
    int max_slots = std::max(block_size, 1);
    const int layers = std::max(num_layers, 1);
    for (int l = 0; l < layers; ++l) {
        max_slots = std::max(max_slots, effective_ring_slots_for(l, max_ctx_tokens, full_ring_cap));
    }
    return max_slots;
}

std::size_t Config::full_attention_ring_bytes_per_token() const {
    const std::size_t row = ring_row_bytes(*this);
    std::size_t bytes = 0;
    for (int l = 0; l < num_layers; ++l) {
        if (!is_sliding_layer(l)) bytes = with_checkpoint(bytes, row);
    }
    return bytes;
}

std::size_t Config::total_kv_ring_bytes(int max_ctx_tokens, int full_ring_cap,
                                        std::span<int> slots,
                                        std::span<RingOffsets> offsets) const {
    SEPPIA_CHECK(slots.size() == offsets.size() &&
                     (slots.empty() || slots.size() == static_cast<std::size_t>(num_layers)),
                 "dflash2: KV ring layout extent mismatch");
    const std::size_t row = ring_row_bytes(*this);
    std::size_t total = 0;
    for (int l = 0; l < num_layers; ++l) {
        const int count = effective_ring_slots_for(l, max_ctx_tokens, full_ring_cap);
        SEPPIA_CHECK(count > 0 && static_cast<std::size_t>(count) <=
                                      (std::numeric_limits<std::size_t>::max() - total) / row,
                     "dflash2: KV ring size overflow");
        const auto layer_bytes = static_cast<std::size_t>(count) * row;
        if (!slots.empty()) {
            const auto idx = static_cast<std::size_t>(l);
            slots[idx] = count;
            offsets[idx] = {total, total + layer_bytes / 2u};
        }
        total += layer_bytes;
    }
    return total;
}

spec::Placement resize_placement(const Config& cfg, spec::Placement choice, int max_ctx_tokens) {
    SEPPIA_CHECK(max_ctx_tokens > 0 && choice.full_ring_cap >= 0,
                 "dflash2: invalid placement context");
    const auto old = with_checkpoint(0, choice.neural_slot_bytes);
    const auto slot = cfg.total_kv_ring_bytes(max_ctx_tokens, choice.full_ring_cap);
    SEPPIA_CHECK(old > 0 && slot > 0 && old <= choice.device_bytes &&
                     choice.device_bytes <= choice.load_peak_bytes &&
                     (choice.neural_slot_bytes % 256u) == 0 && (slot % 256u) == 0,
                 "dflash2: invalid ring placement");
    choice.device_bytes = with_checkpoint(choice.device_bytes - old, slot);
    choice.load_peak_bytes = with_checkpoint(choice.load_peak_bytes - old, slot);
    choice.neural_slot_bytes = slot;
    return choice;
}

std::optional<std::size_t> readmit_placement(std::span<const spec::Placement> layout,
                                             const spec::Placement& grant,
                                             bool allow_host_codebooks) noexcept {
    for (std::size_t i = 0; i < layout.size(); ++i) {
        const spec::Placement& c = layout[i];
        if ((!allow_host_codebooks && c.host_codebooks) || c.source_id != grant.source_id ||
            c.format != grant.format || c.full_ring_cap != grant.full_ring_cap ||
            c.neural_slot_bytes != grant.neural_slot_bytes ||
            c.max_neural_slots != grant.max_neural_slots) {
            continue;
        }
        if (c.device_bytes <= grant.device_bytes && c.load_peak_bytes <= grant.load_peak_bytes &&
            c.pinned_host_bytes <= grant.pinned_host_bytes) {
            return i;
        }
    }
    return std::nullopt;
}

PlacementMatch pick_placement(std::span<const spec::Placement> layout,
                              std::span<const spec::Placement> alt_layout,
                              const spec::Placement& grant,
                              bool runtime_embed_on_host) noexcept {
    for (std::size_t i = 0; i < layout.size(); ++i) {
        if (layout[i] == grant) {
            return {PlacementMatchKind::exact, i};
        }
    }
    if (runtime_embed_on_host == grant.embed_on_host) {
        return {};
    }
    const bool authentic = std::ranges::any_of(
        alt_layout, [&](const spec::Placement& c) noexcept { return c == grant; });
    if (!authentic) {
        return {};
    }
    if (!runtime_embed_on_host && grant.embed_on_host) {
        for (std::size_t i = 0; i < layout.size(); ++i) {
            const spec::Placement& c = layout[i];
            if (c.source_id == grant.source_id && c.format == grant.format &&
                c.codebook_format == grant.codebook_format &&
                c.host_codebooks == grant.host_codebooks &&
                c.compact_tier == grant.compact_tier &&
                c.full_ring_cap == grant.full_ring_cap &&
                c.neural_slot_bytes == grant.neural_slot_bytes &&
                c.max_neural_slots == grant.max_neural_slots &&
                c.device_bytes <= grant.device_bytes &&
                c.load_peak_bytes <= grant.load_peak_bytes &&
                c.pinned_host_bytes <= grant.pinned_host_bytes) {
                return {PlacementMatchKind::uva_subset, i};
            }
        }
        return {};
    }
    if (const auto idx = readmit_placement(layout, grant, true)) {
        return {PlacementMatchKind::embed_stage_readmit, *idx};
    }
    return {};
}

void Config::validate() const {
    SEPPIA_CHECK(hidden_size > 0 && (hidden_size % 8) == 0,
                 "dflash2: hidden_size must be positive and divisible by 8");
    SEPPIA_CHECK(intermediate_size > 0 && intermediate_size <= std::numeric_limits<int>::max() / 2,
                 "dflash2: invalid gated projection width");
    SEPPIA_CHECK(num_layers > 0, "dflash2: num_layers must be positive");
    SEPPIA_CHECK(num_attention_heads > 0 && num_kv_heads > 0 &&
                     (num_attention_heads % num_kv_heads) == 0,
                 "dflash2: invalid attention head counts");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128,
                 "dflash2: head_dim must be 64 or 128");
    SEPPIA_CHECK(num_attention_heads + 2LL * num_kv_heads <=
                     std::numeric_limits<int>::max() / head_dim,
                 "dflash2: attention projection width overflow");
    SEPPIA_CHECK(kv_dim() <= std::numeric_limits<int>::max() / (2 * k_max_batch_draft_rows),
                 "dflash2: KV projection stride overflow");
    SEPPIA_CHECK(vocab_size > 0, "dflash2: vocab_size must be positive");
    SEPPIA_CHECK(block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2: block_size out of supported range [2, 16]");
    SEPPIA_CHECK(mask_token_id >= 0 && mask_token_id < vocab_size,
                 "dflash2: mask_token_id out of vocab range");
    SEPPIA_CHECK(rms_norm_eps > 0.0f, "dflash2: rms_norm_eps must be positive");
    SEPPIA_CHECK(rope_theta > 1.0f, "dflash2: rope_theta must be > 1");
    SEPPIA_CHECK(!target_layer_ids.empty() &&
                     target_layer_ids.size() <= static_cast<std::size_t>(
                         std::numeric_limits<int>::max() / hidden_size),
                 "dflash2: invalid tap projection width");
    if (!layer_is_sliding.empty()) {
        SEPPIA_CHECK(static_cast<int>(layer_is_sliding.size()) == num_layers,
                     "dflash2: layer_types length must match num_hidden_layers");
        for (uint8_t s : layer_is_sliding) {
            if (s != 0u) {
                SEPPIA_CHECK(sliding_window > 0,
                             "dflash2: sliding_attention layer requires positive sliding_window");
            }
        }
    }
    if (!layer_uses_rope.empty()) {
        SEPPIA_CHECK(static_cast<int>(layer_uses_rope.size()) == num_layers,
                     "dflash2: layer_uses_rope length must match num_hidden_layers");
    }
    if (conv_kernel_size > 0) {
        SEPPIA_CHECK(conv_kernel_size <= k_max_conv_taps,
                     "dflash2: conv_kernel_size exceeds max supported taps");
        SEPPIA_CHECK(conv_group_size > 0 && (hidden_size % conv_group_size) == 0,
                     "dflash2: conv_group_size must divide hidden_size");
        SEPPIA_CHECK(conv_num_groups() <= std::numeric_limits<int>::max() / (2 * conv_kernel_size),
                     "dflash2: convolution projection width overflow");
    }
    SEPPIA_CHECK(selector_rank > 0 && selector_rank <= k_max_selector_rank,
                 "dflash2: selector_rank out of supported range");
    SEPPIA_CHECK(selector_top_k >= 1 && selector_top_k <= k_max_top_k,
                 "dflash2: selector_top_k out of supported range");
}

Config parse_config_json(std::string_view json_text) {
    const nlohmann::json j = parse::json_checked<nlohmann::json>(json_text);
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

    const std::string tap_mode_str = json_opt<std::string>(
        dc, "tap_mode", json_opt<std::string>(j, "tap_mode", std::string("hidden")));
    if (tap_mode_str == "hidden") {
        cfg.tap_mode = TapMode::hidden;
    } else if (tap_mode_str == "block_readout") {
        cfg.tap_mode = TapMode::block_readout;
    } else {
        throw std::invalid_argument("dflash2: unknown tap_mode: " + tap_mode_str);
    }

    if (j.contains("layer_types") && !j["layer_types"].is_null()) {
        SEPPIA_CHECK(j["layer_types"].is_array(), "dflash2: layer_types must be an array");
        const auto& lt = j["layer_types"];
        SEPPIA_CHECK(static_cast<int>(lt.size()) == cfg.num_layers,
                     "dflash2: layer_types length mismatch");
        cfg.layer_is_sliding.reserve(lt.size());
        for (const auto& entry : lt) {
            SEPPIA_CHECK(entry.is_string(), "dflash2: layer_types entry must be a string");
            const std::string s = entry.get<std::string>();
            if (s == "sliding_attention") {
                cfg.layer_is_sliding.push_back(1u);
            } else if (s == "full_attention") {
                cfg.layer_is_sliding.push_back(0u);
            } else {
                throw std::invalid_argument("dflash2: unknown layer_type: " + s);
            }
        }
    }

    cfg.layer_uses_rope.assign(static_cast<std::size_t>(std::max(0, cfg.num_layers)), 1u);
    const nlohmann::json* no_rope_arr = nullptr;
    if (j.contains("no_rope_layers") && !j["no_rope_layers"].is_null()) {
        no_rope_arr = &j["no_rope_layers"];
    } else if (dc.contains("no_rope_layers") && !dc["no_rope_layers"].is_null()) {
        no_rope_arr = &dc["no_rope_layers"];
    }
    if (no_rope_arr != nullptr) {
        SEPPIA_CHECK(no_rope_arr->is_array(), "dflash2: no_rope_layers must be an array");
        for (const auto& entry : *no_rope_arr) {
            const int idx = entry.get<int>();
            SEPPIA_CHECK(idx >= 0 && idx < cfg.num_layers,
                         "dflash2: no_rope_layers index out of range");
            cfg.layer_uses_rope[static_cast<std::size_t>(idx)] = 0u;
        }
    }

    for (const nlohmann::json* obj : {&dc, &j}) {
        for (const char* key : {"target_architecture", "target_model_type"}) {
            if (obj->contains(key) && (*obj)[key].is_string()) {
                cfg.target_architecture = parse::ascii_lower((*obj)[key].get<std::string>());
                break;
            }
        }
        if (!cfg.target_architecture.empty()) break;
    }
    if (cfg.target_architecture.empty() && j.contains("architectures") &&
        j["architectures"].is_array()) {
        for (const auto& a : j["architectures"]) {
            if (!a.is_string()) continue;
            std::string pfx = parse_dflash2_arch_prefix(a.get<std::string>());
            if (!pfx.empty()) {
                cfg.target_architecture = std::move(pfx);
                break;
            }
        }
    }

    cfg.validate();
    return cfg;
}

Config parse_config_gguf(const weights::gguf::File& file) {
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
                   pred != nullptr && weights::squeeze_trailing_ones(pred->ne, 2).size() == 2) {
            vocab = static_cast<int>(pred->ne[1]);
        } else if (const auto* succ = file.find("selector_successor.weight");
                   succ != nullptr && weights::squeeze_trailing_ones(succ->ne, 2).size() == 2) {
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

    const weights::gguf::Array* layers_arr = file.kv_array("dflash.target_layers");
    SEPPIA_CHECK(layers_arr != nullptr, "dflash2: missing required GGUF key dflash.target_layers");
    auto push_one_based_layer = [&](int64_t raw_id) {
        SEPPIA_CHECK(raw_id >= 1 && (cfg.num_target_layers <= 0 || raw_id <= cfg.num_target_layers),
                     "dflash2: GGUF dflash.target_layers entry out of 1-based range");
        cfg.target_layer_ids.push_back(static_cast<int>(raw_id - 1));
    };
    if (const auto* v_i32 = std::get_if<std::vector<int32_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v_i32->size());
        for (int32_t id : *v_i32) push_one_based_layer(id);
    } else if (const auto* v_u32 = std::get_if<std::vector<uint32_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v_u32->size());
        for (uint32_t id : *v_u32) push_one_based_layer(static_cast<int64_t>(id));
    } else if (const auto* v_i64 = std::get_if<std::vector<int64_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v_i64->size());
        for (int64_t id : *v_i64) push_one_based_layer(id);
    } else if (const auto* v_u64 = std::get_if<std::vector<uint64_t>>(&layers_arr->data)) {
        cfg.target_layer_ids.reserve(v_u64->size());
        for (uint64_t id : *v_u64) {
            SEPPIA_CHECK(id <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                         "dflash2: GGUF dflash.target_layers entry overflows int");
            push_one_based_layer(static_cast<int64_t>(id));
        }
    } else {
        throw std::invalid_argument("dflash2: GGUF dflash.target_layers must be an integer array");
    }

    if (const auto tm = file.kv_string("dflash.tap_mode"); tm.has_value()) {
        if (*tm == "hidden") {
            cfg.tap_mode = TapMode::hidden;
        } else if (*tm == "block_readout") {
            cfg.tap_mode = TapMode::block_readout;
        } else {
            throw std::invalid_argument("dflash2: unknown GGUF dflash.tap_mode: " + std::string(*tm));
        }
    }

    if (const weights::gguf::Array* swp = file.kv_array("dflash.attention.sliding_window_pattern")) {
        if (const auto* bv = std::get_if<std::vector<bool>>(&swp->data)) {
            SEPPIA_CHECK(static_cast<int>(bv->size()) == cfg.num_layers,
                         "dflash2: GGUF sliding_window_pattern length mismatch");
            cfg.layer_is_sliding.reserve(bv->size());
            for (bool b : *bv) cfg.layer_is_sliding.push_back(b ? 1u : 0u);
        }
    }

    cfg.layer_uses_rope.assign(static_cast<std::size_t>(std::max(0, cfg.num_layers)), 1u);
    if (const weights::gguf::Array* nr = file.kv_array("dflash.no_rope_layers")) {
        auto clear_rope = [&](int64_t idx) {
            SEPPIA_CHECK(idx >= 0 && idx < cfg.num_layers,
                         "dflash2: GGUF dflash.no_rope_layers index out of range");
            cfg.layer_uses_rope[static_cast<std::size_t>(idx)] = 0u;
        };
        if (const auto* nr_i32 = std::get_if<std::vector<int32_t>>(&nr->data)) {
            for (int32_t id : *nr_i32) clear_rope(id);
        } else if (const auto* nr_u32 = std::get_if<std::vector<uint32_t>>(&nr->data)) {
            for (uint32_t id : *nr_u32) clear_rope(static_cast<int64_t>(id));
        } else if (const auto* nr_i64 = std::get_if<std::vector<int64_t>>(&nr->data)) {
            for (int64_t id : *nr_i64) clear_rope(id);
        } else if (const auto* nr_u64 = std::get_if<std::vector<uint64_t>>(&nr->data)) {
            for (uint64_t id : *nr_u64) clear_rope(static_cast<int64_t>(id));
        }
    }

    if (const auto ta = file.kv_string("dflash.target_architecture"); ta.has_value() && !ta->empty()) {
        cfg.target_architecture = parse::ascii_lower(*ta);
    } else if (const auto tm = file.kv_string("dflash.target_model_type");
               tm.has_value() && !tm->empty()) {
        cfg.target_architecture = parse::ascii_lower(*tm);
    }

    cfg.validate();
    return cfg;
}

std::size_t estimate_dflash2_vram_bytes(const Config& cfg, weights::QuantFormat weight_fmt,
                                        int max_ctx_tokens, bool host_codebooks, int full_ring_cap,
                                        const WeightFormatSpec* format_spec) {
    auto mat_bytes = [](int rows, int cols, weights::QuantFormat fmt, int group_elems = 128) noexcept
        -> std::size_t {
        if (rows <= 0 || cols <= 0) return 0;
        const std::size_t r = static_cast<std::size_t>(rows);
        const std::size_t c = static_cast<std::size_t>(cols);
        std::size_t data_b = 0;
        std::size_t scale_b = 0;
        if (fmt == weights::QuantFormat::bf16) {
            data_b = r * c * sizeof(uint16_t);
        } else if (fmt == weights::QuantFormat::int8 || fmt == weights::QuantFormat::fp8) {
            data_b = r * c;
            scale_b = r * sizeof(float);
        } else if (fmt == weights::QuantFormat::int4) {
            const std::size_t grp = (group_elems == 32) ? 32u : 128u;
            data_b = r * (c / 2u);
            scale_b = r * ((c + grp - 1u) / grp) * sizeof(uint16_t);
        } else if (fmt == weights::QuantFormat::nvfp4) {
            data_b = r * (c / 2u);
            scale_b = r * (c / 16u);
        } else {
            const weights::FormatSpec spec = weights::format_spec(fmt);
            if (spec.block_bytes > 0 && spec.qk > 0) {
                data_b = r * (c / static_cast<std::size_t>(spec.qk)) * spec.block_bytes;
            }
        }
        return math::align_up(data_b, std::size_t{256}) +
               math::align_up(scale_b, std::size_t{256});
    };

    const int hidden = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;
    if (hidden <= 0 || inter <= 0 || cfg.num_layers <= 0) return 0;

    weights::QuantFormat eff_fmt = weight_fmt;
    if (eff_fmt == weights::QuantFormat::int4 &&
        ((hidden % 128) != 0 || (q_dim % 128) != 0 || (inter % 128) != 0)) {
        eff_fmt = weights::QuantFormat::int8;
    }
    const bool use_int4_g32_heavy =
        eff_fmt != weights::QuantFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        (inter % 128) == 0;
    const weights::QuantFormat fc_fmt = format_spec ? format_spec->fc : eff_fmt;
    const weights::QuantFormat qkv_fmt = format_spec ? format_spec->qkv : eff_fmt;
    const weights::QuantFormat heavy_fmt =
        format_spec ? format_spec->heavy
                    : (use_int4_g32_heavy ? weights::QuantFormat::int4 : eff_fmt);
    const int heavy_grp =
        format_spec ? format_spec->heavy_group_elems : (use_int4_g32_heavy ? 32 : 128);
    const weights::QuantFormat conv_fmt = format_spec ? format_spec->conv_proj : eff_fmt;
    const weights::QuantFormat sel_fmt = format_spec ? format_spec->selector_proj : eff_fmt;

    std::size_t total = 0;
    total += mat_bytes(hidden, tap_cols, fc_fmt);
    total += mat_bytes(cfg.selector_rank, hidden, sel_fmt);
    total += 2u * math::align_up(static_cast<std::size_t>(hidden) * sizeof(uint16_t),
                                 std::size_t{256});

    std::size_t per_layer = mat_bytes(q_dim + 2 * kv_dim, hidden, qkv_fmt);
    per_layer += mat_bytes(hidden, q_dim, heavy_fmt, heavy_grp);
    per_layer += mat_bytes(2 * inter, hidden, heavy_fmt, heavy_grp);
    per_layer += mat_bytes(hidden, inter, heavy_fmt, heavy_grp);
    per_layer += 2u * math::align_up(static_cast<std::size_t>(hidden) * sizeof(uint16_t),
                                     std::size_t{256});
    per_layer += 2u * math::align_up(static_cast<std::size_t>(cfg.head_dim) * sizeof(uint16_t),
                                     std::size_t{256});
    if (cfg.conv_kernel_size > 0) {
        per_layer += 2u * mat_bytes(cfg.conv_proj_out(), hidden, conv_fmt);
        const std::size_t base_bytes =
            2u * static_cast<std::size_t>(cfg.conv_kernel_size) *
            static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        per_layer += 2u * math::align_up(base_bytes, std::size_t{256});
    }
    total += static_cast<std::size_t>(cfg.num_layers) * per_layer;

    if (!host_codebooks && cfg.vocab_size > 0 && cfg.selector_rank > 0) {
        const weights::QuantFormat cb_fmt =
            (eff_fmt == weights::QuantFormat::int4 && (cfg.selector_rank % 128) == 0)
                ? weights::QuantFormat::int4
                : (eff_fmt == weights::QuantFormat::bf16 ? weights::QuantFormat::bf16
                                                         : weights::QuantFormat::int8);
        total += plan_codebook_layout(cfg.vocab_size, cfg.selector_rank, cb_fmt).total_bytes;
    }

    if (max_ctx_tokens > 0) {
        return with_checkpoint(total, cfg.total_kv_ring_bytes(max_ctx_tokens, full_ring_cap));
    }
    return total;
}

void ShortlistTierPlan::fill_map(std::span<int32_t> map) const {
    SEPPIA_CHECK(map.size() == map_elems, "dflash2: shortlist map extent mismatch");
    for (int t = 0; t < count - 1; ++t) {
        const int length = map_length(static_cast<std::size_t>(t));
        const int hot = length - hot_slots();
        const int prefix = hot - tail_count();
        SEPPIA_CHECK(prefix > 0 && static_cast<std::size_t>(length) <= map.size(),
                     "dflash2: invalid shortlist tier");
        std::iota(map.data(), map.data() + prefix, 0);
        std::iota(map.data() + prefix, map.data() + hot, total_strips - tail_count());
        std::iota(map.data() + hot, map.data() + length, prefix);
        map = map.subspan(static_cast<std::size_t>(length));
    }
    SEPPIA_CHECK(map.empty(), "dflash2: unused shortlist map capacity");
}

RuntimeFootprint estimate_dflash2_runtime_footprint(
    const Config& cfg, weights::QuantFormat weight_fmt, ShortlistMode mode, int vocab_override,
    int target_vocab, int max_ctx_tokens, int full_ring_cap) {
    RuntimeFootprint out{};
    if (cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.num_layers <= 0) return out;

    const int ctx = max_ctx_tokens > 0 ? max_ctx_tokens : k_min_full_ring_tokens;
    out.neural_slot_bytes = cfg.total_kv_ring_bytes(ctx, full_ring_cap);
    out.max_neural_slots = k_max_batch_draft_slots;
    std::size_t total = estimate_dflash2_vram_bytes(cfg, weight_fmt, 0, false);

    const std::size_t hidden = static_cast<std::size_t>(cfg.hidden_size);
    const std::size_t inter = static_cast<std::size_t>(cfg.intermediate_size);
    const std::size_t q_dim = static_cast<std::size_t>(cfg.q_dim());
    const std::size_t kv_dim = static_cast<std::size_t>(cfg.kv_dim());
    const std::size_t tap_cols = static_cast<std::size_t>(cfg.num_taps()) * hidden;
    const std::size_t stage_rows =
        static_cast<std::size_t>(std::max(cfg.block_size, k_max_batch_draft_rows));
    const std::size_t commit_taps_stage_bytes =
        math::align_up(stage_rows * tap_cols * sizeof(uint16_t), std::size_t{256});
    const std::size_t ctx_kv_proj_bytes = math::align_up(
        static_cast<std::size_t>(cfg.num_layers) * stage_rows * 2u * kv_dim * sizeof(uint16_t),
        std::size_t{256});
    constexpr std::size_t k_blas_ws = std::size_t{4} << 20;
    const std::size_t commit_ws_est =
        static_cast<std::size_t>(k_ctx_chunk_rows) *
            (tap_cols + 4u * hidden + q_dim + 2u * kv_dim + 2u * inter) * sizeof(uint16_t) +
        k_blas_ws;
    const std::size_t topk_stage_bytes =
        static_cast<std::size_t>(k_q6k_topk_max_blocks) * stage_rows *
        static_cast<std::size_t>(std::max(1, cfg.selector_top_k)) *
        (sizeof(float) + sizeof(int32_t));
    const std::size_t draft_ws_est =
        stage_rows * (4u * hidden + q_dim + 2u * kv_dim + 2u * inter) * sizeof(uint16_t) +
        topk_stage_bytes + k_blas_ws;
    total += commit_taps_stage_bytes + ctx_kv_proj_bytes + std::max(commit_ws_est, draft_ws_est);

    const ShortlistTierPlan shortlist = plan_shortlist_tiers(
        cfg.effective_vocab(target_vocab), cfg.selector_top_k, cfg.hidden_size, vocab_override, mode);
    out.bytes = with_checkpoint(total + shortlist.map_bytes(), out.neural_slot_bytes);
    out.headroom_bytes = shortlist.preferred().bytes;
    return out;
}

Config load_config(const std::filesystem::path& checkpoint_path) {
    const weights::checkpoint::Meta meta = weights::checkpoint::read_meta(checkpoint_path);
    return std::visit(
        [](const auto& m) -> Config {
            using T = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<T, weights::checkpoint::GgufMeta>) {
                return parse_config_gguf(*m.gguf);
            } else {
                return parse_config_json(m.text);
            }
        },
        meta);
}

bool is_dflash2_checkpoint(const std::filesystem::path& path) {
    const auto meta = weights::checkpoint::try_read_meta(path);
    if (!meta.has_value()) return false;
    return std::visit(
        [](const auto& m) -> bool {
            using T = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<T, weights::checkpoint::GgufMeta>) {
                const auto arch = m.gguf->kv_string("general.architecture");
                return arch.has_value() && *arch == "dflash";
            } else {
                const nlohmann::json j = parse::json_checked<nlohmann::json>(m.text);
                if (j.contains("architectures") && j["architectures"].is_array()) {
                    for (const auto& a : j["architectures"]) {
                        if (a.is_string() && is_dflash2_arch_name(a.get<std::string>())) {
                            return true;
                        }
                    }
                }
                if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
                    const auto& dc = j["dflash_config"];
                    if (json_opt<int>(dc, "selector_rank", 0) > 0) return true;
                }
                return false;
            }
        },
        *meta);
}

CodebookLayout plan_codebook_layout(int rows, int cols, weights::QuantFormat fmt) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "dflash2: invalid codebook dimensions");
    constexpr std::size_t k_align_bytes = 256;
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t c = static_cast<std::size_t>(cols);
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
    if (fmt == weights::QuantFormat::bf16) {
        data_bytes = r * c * sizeof(uint16_t);
    } else if (fmt == weights::QuantFormat::int8) {
        data_bytes = r * c;
        scale_bytes = r * sizeof(float);
    } else if (fmt == weights::QuantFormat::int4) {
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

bool is_compatible(const Config& cfg, const ModelConfig& model_cfg,
                   ArchMatcherFn arch_matcher) noexcept {
    if (arch_matcher != nullptr && !cfg.target_architecture.empty()) {
        if (!arch_matcher(cfg.target_architecture)) return false;
    }
    if (model_cfg.hidden > 0 && cfg.hidden_size != model_cfg.hidden) {
        return false;
    }
    const int target_vocab = model_cfg.vocab_size;
    const int target_embed_rows =
        model_cfg.vocab_padded > 0 ? std::max(model_cfg.vocab_padded, target_vocab) : target_vocab;
    if (target_vocab > 0) {
        if (cfg.vocab_size < target_vocab) return false;
        if (cfg.mask_token_id < 0 || cfg.mask_token_id >= target_embed_rows) return false;
        if (cfg.valid_vocab_size > 0 && cfg.valid_vocab_size != target_vocab &&
            cfg.valid_vocab_size != target_embed_rows) {
            return false;
        }
        const int pad_slack = std::min(4096, target_embed_rows / 32);
        if (cfg.vocab_size > target_embed_rows + pad_slack) return false;
    }
    if (model_cfg.num_layers > 0) {
        const int target_layers = model_cfg.num_layers;
        const int target_visits = model_cfg.effective_visits();
        if (cfg.num_target_layers > 0 && cfg.num_target_layers != target_layers &&
            cfg.num_target_layers != target_visits) {
            return false;
        }
        const int max_tap_id =
            (target_visits > target_layers) ? target_visits : (target_layers - 1);
        for (const int lid : cfg.target_layer_ids) {
            if (lid < 0 || lid > max_tap_id) return false;
        }
    }
    return true;
}

std::optional<std::filesystem::path> discover_checkpoint(const std::filesystem::path& model_path,
                                                         const ModelConfig* model_cfg,
                                                         ArchMatcherFn arch_matcher) {
    namespace fs = std::filesystem;
    if (model_path.empty()) return std::nullopt;
    const weights::checkpoint::SidecarSearchDirs dirs = weights::checkpoint::sidecar_search_dirs(model_path);
    const fs::path& dir = dirs.primary_dir;
    if (dir.empty()) return std::nullopt;
    const fs::path& parent = dirs.parent_dir;
    const bool is_file = !dirs.model_file.empty();
    const std::string dir_stem = parse::ascii_lower(os::path_utf8(dir.filename()));
    const std::string file_stem =
        is_file ? parse::ascii_lower(os::path_utf8(dirs.model_file.stem())) : dir_stem;

    auto accept_candidate = [&](const fs::path& cand) -> bool {
        try {
            if (!is_dflash2_checkpoint(cand)) return false;
            if (model_cfg == nullptr) return true;
            const Config dcfg = load_config(cand);
            return is_compatible(dcfg, *model_cfg, arch_matcher);
        } catch (const std::runtime_error&) {
            return false;
        }
    };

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

    std::error_code ec;
    for (const auto& [root, name] : wanted_dirs) {
        if (root.empty() || name.empty()) continue;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code d_ec;
            if (!it->is_directory(d_ec) || d_ec) continue;
            if (parse::ascii_lower(os::path_utf8(it->path().filename())) != name) continue;
            if (accept_candidate(it->path())) return it->path();
        }
        ec.clear();
    }

    const std::string exact_file = "dflash-" + file_stem + ".gguf";
    const std::string exact_dir = "dflash-" + dir_stem + ".gguf";
    const std::vector<fs::path> gguf_cands =
        weights::checkpoint::probe_sidecar_ggufs(model_path, &is_dflash_sidecar_gguf, true);
    for (const fs::path& p : gguf_cands) {
        const std::string fname = parse::ascii_lower(os::path_utf8(p.filename()));
        if ((fname == exact_file || fname == exact_dir) && accept_candidate(p)) return p;
    }
    for (const fs::path& p : gguf_cands) {
        const std::string fname = parse::ascii_lower(os::path_utf8(p.filename()));
        if (fname != exact_file && fname != exact_dir && accept_candidate(p)) return p;
    }
    return std::nullopt;
}

bool wants_hybrid_dflash2(spec::Kind kind, const spec::Settings& settings,
                          const std::filesystem::path& model_path) {
    if (kind == spec::Kind::dflash2) return settings.has_dflash2_suffix;
    if (kind != spec::Kind::hybrid) return false;
    if (settings.weights_path.has_value()) {
        return is_dflash2_checkpoint(*settings.weights_path);
    }
    return discover_checkpoint(model_path).has_value() || is_dflash2_checkpoint(model_path);
}

TreeSuffixPlan plan_tree_suffix(const SuffixIndex& suffix, int tree_wide_win,
                                int wide_max_tokens, std::span<int32_t> out_tokens,
                                int32_t placeholder_id, int vocab_size,
                                bool allow_fast_jump) noexcept {
    TreeSuffixPlan plan{};
    const int wide_cap = static_cast<int>(
        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(std::max(0, wide_max_tokens))));
    constexpr int k_hint_cap = k_max_suffix_hint_tokens;
    const int probe_cap =
        (wide_cap >= 15)
            ? std::min(wide_cap, k_suffix_wide_max_tokens)
            : std::min(static_cast<int>(out_tokens.size()), k_hint_cap);
    if (probe_cap <= 0) return plan;

    const SuffixWideMatch m =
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
            if (allow_fast_jump && !m.from_corpus &&
                m.match_len >= k_suffix_wide_min_match_len) {
                if (m.count >= 64) {
                    eff_win = std::max(eff_win, std::min(128, wide_cap + 1));
                } else if (m.count >= 32) {
                    eff_win = std::max(eff_win, std::min(64, wide_cap + 1));
                } else if (m.count >= 16) {
                    eff_win = std::max(eff_win, std::min(32, wide_cap + 1));
                }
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
            int32_t tok = sanitize_token_id(out_tokens[static_cast<std::size_t>(i)],
                                            placeholder_id);
            if (vocab_size > 0 && tok >= vocab_size) tok = placeholder_id;
            plan.hint.tokens[i] = tok;
        }
    }
    return plan;
}

namespace {

std::optional<std::string> gguf_name_for_logical(std::string_view name) {
    if (name == "fc.weight") return std::string("fc.weight");
    if (name == "hidden_norm.weight") return std::string("enc.output_norm.weight");
    if (name == "norm.weight") return std::string("output_norm.weight");
    if (name == "candidate_selector.hidden_projection.weight") {
        return std::string("selector_hidden.weight");
    }
    if (name == "candidate_selector.predecessor_codebook") {
        return std::string("selector_predecessor.weight");
    }
    if (name == "candidate_selector.successor_codebook") {
        return std::string("selector_successor.weight");
    }
    constexpr std::string_view k_layers_pfx = "layers.";
    if (!name.starts_with(k_layers_pfx)) return std::nullopt;
    const std::size_t dot = name.find('.', k_layers_pfx.size());
    if (dot == std::string_view::npos) return std::nullopt;
    const std::string_view layer_idx = name.substr(k_layers_pfx.size(), dot - k_layers_pfx.size());
    const std::string_view field = name.substr(dot + 1);
    const std::string pfx = "blk." + std::string(layer_idx) + ".";
    if (field == "input_layernorm.weight") return pfx + "attn_norm.weight";
    if (field == "post_attention_layernorm.weight") return pfx + "ffn_norm.weight";
    if (field == "self_attn.q_norm.weight") return pfx + "attn_q_norm.weight";
    if (field == "self_attn.k_norm.weight") return pfx + "attn_k_norm.weight";
    if (field == "self_attn.q_proj.weight") return pfx + "attn_q.weight";
    if (field == "self_attn.k_proj.weight") return pfx + "attn_k.weight";
    if (field == "self_attn.v_proj.weight") return pfx + "attn_v.weight";
    if (field == "self_attn.o_proj.weight") return pfx + "attn_output.weight";
    if (field == "mlp.gate_proj.weight") return pfx + "ffn_gate.weight";
    if (field == "mlp.up_proj.weight") return pfx + "ffn_up.weight";
    if (field == "mlp.down_proj.weight") return pfx + "ffn_down.weight";
    if (field == "attention_conv.base_kernel") return pfx + "attn_conv_base";
    if (field == "attention_conv.kernel_projection.weight") return pfx + "attn_conv_proj.weight";
    if (field == "mlp_conv.base_kernel") return pfx + "ffn_conv_base";
    if (field == "mlp_conv.kernel_projection.weight") return pfx + "ffn_conv_proj.weight";
    return std::nullopt;
}

}  // namespace

const weights::checkpoint::TensorInfo* find_tensor(const weights::checkpoint::Bundle& bundle, std::string_view name) {
    if (const auto* t = bundle.find(name)) return t;
    const std::string prefixed = std::string("model.") + std::string(name);
    if (const auto* t = bundle.find(prefixed)) return t;
    if (name == "fc.weight") {
        if (const auto* t = bundle.find("encoder.fc.weight")) return t;
    } else if (name == "hidden_norm.weight") {
        if (const auto* t = bundle.find("encoder.output_norm_enc.weight")) return t;
    }
    if (const auto gname = gguf_name_for_logical(name); gname.has_value()) {
        if (const auto* t = bundle.find(*gname)) return t;
    }
    return nullptr;
}

const weights::checkpoint::TensorInfo& require_tensor(const weights::checkpoint::Bundle& bundle,
                                             std::string_view name) {
    if (const auto* t = find_tensor(bundle, name)) return *t;
    throw std::runtime_error("dflash2: missing required tensor " + std::string(name));
}

void check_tensor_shape(const weights::checkpoint::TensorInfo& info, std::initializer_list<int64_t> want) {
    const std::span<const int64_t> shape = weights::effective_tensor_shape(info, want.size());
    SEPPIA_CHECK(shape.size() == want.size(),
                 "dflash2: tensor rank mismatch for " + info.name);
    SEPPIA_CHECK(weights::tensor_shape_matches(info, want),
                 "dflash2: tensor shape mismatch for " + info.name);
}

void read_tensor_bf16_into(const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& t,
                           uint16_t* dst, std::size_t expect_elems) {
    SEPPIA_CHECK(dst != nullptr || expect_elems == 0, "dflash2: null bf16 destination");
    const std::vector<float> vals = weights::read_tensor_f32(bundle, t);
    SEPPIA_CHECK(vals.size() == expect_elems, "dflash2: float element count mismatch");
    for (std::size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16(vals[i]);
}

std::optional<spec::Footprint> probe_draft_footprint(
    const std::filesystem::path& drafter_path, weights::QuantFormat weight_fmt,
    bool use_strips_shortlist, int vocab_override, int target_vocab, int ctx_tokens) {
    if (!is_dflash2_checkpoint(drafter_path)) return std::nullopt;
    const Config cfg = load_config(drafter_path);
    const ShortlistMode mode =
        use_strips_shortlist ? ShortlistMode::strips : ShortlistMode::compact_q4;
    const RuntimeFootprint sizes = estimate_dflash2_runtime_footprint(
        cfg, weight_fmt, mode, vocab_override, target_vocab, ctx_tokens);
    return spec::Footprint{
        .bytes = sizes.bytes,
        .headroom_bytes = sizes.headroom_bytes,
        .neural_slot_bytes = sizes.neural_slot_bytes,
        .max_neural_slots = sizes.max_neural_slots,
        .tap_count = cfg.num_taps(),
    };
}

}  // namespace seppia::spec::dflash2
