#include "lora/lora.h"
#include "lora/stack_types.h"

#include "core/os.h"
#include "core/json.h"
#include "weights/io/checkpoint.h"
#include "weights/io/safetensors.h"
#include "weights/bundle.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace seppia::lora {
namespace {

template <class T>
const T* shift_ptr(const T* p, std::intptr_t delta_bytes) noexcept {
    return p ? reinterpret_cast<const T*>(reinterpret_cast<std::uintptr_t>(p) + delta_bytes)
             : nullptr;
}

double read_scalar_f64(const weights::safetensors::File& map, const std::filesystem::path& path,
                       std::string_view name) {
    const weights::safetensors::TensorInfo& t = map.require(name);
    if (t.numel() != 1) {
        throw std::runtime_error(os::path_utf8(path) + ": scalar tensor '" + std::string(name) +
                                 "' has numel " + std::to_string(t.numel()));
    }
    const std::vector<float> vals = map.read_f32(name);
    return static_cast<double>(vals[0]);
}

}  // namespace

namespace detail {

std::optional<double> metadata_alpha(const weights::safetensors::File& map,
                                     const std::filesystem::path& path) {
    static constexpr std::string_view k_alpha_keys[] = {
        "lora_alpha",
        "alpha",
        "ss_network_alpha",
    };
    const auto& meta = map.metadata();
    for (const std::string_view key : k_alpha_keys) {
        const auto it = meta.find(key);
        if (it == meta.end() || it->second.empty()) continue;
        try {
            std::size_t end = 0;
            const double v = std::stod(it->second, &end);
            if (end != it->second.size() || !std::isfinite(v)) {
                throw std::invalid_argument("invalid");
            }
            return v;
        } catch (const std::exception&) {
            throw std::runtime_error(os::path_utf8(path) + ": invalid __metadata__." +
                                     std::string(key) + " '" + it->second + "'");
        }
    }
    return std::nullopt;
}

double read_alpha_checked(const weights::safetensors::File& map, const std::filesystem::path& path,
                          std::string_view name) {
    const double v = read_scalar_f64(map, path, name);
    if (!std::isfinite(v)) {
        throw std::runtime_error(os::path_utf8(path) + ": non-finite LoRA alpha in '" +
                                 std::string(name) + "'");
    }
    return v;
}

AdapterConfig read_adapter_config(const std::filesystem::path& weights_path) {
    constexpr uint64_t k_max_adapter_config_bytes = uint64_t{1} << 20;
    AdapterConfig cfg{};
    const std::filesystem::path cfg_path = weights_path.parent_path() / "adapter_config.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cfg_path, ec)) return cfg;
    const uint64_t cfg_size = std::filesystem::file_size(cfg_path, ec);
    if (ec || cfg_size > k_max_adapter_config_bytes) {
        throw std::runtime_error(os::path_utf8(cfg_path) +
                                 ": adapter_config.json exceeds 1 MiB limit");
    }

    const std::string raw = os::read_text(cfg_path);
    if (raw.size() > k_max_adapter_config_bytes) {
        throw std::runtime_error(os::path_utf8(cfg_path) +
                                 ": adapter_config.json exceeds 1 MiB limit");
    }
    nlohmann::json j;
    try {
        j = parse::json_checked<nlohmann::json>(raw, 32, k_max_adapter_config_bytes);
    } catch (const std::exception& e) {
        throw std::runtime_error(os::path_utf8(cfg_path) + ": invalid adapter_config.json: " + e.what());
    }
    if (!j.is_object()) {
        throw std::runtime_error(os::path_utf8(cfg_path) + ": adapter_config.json must be a JSON object");
    }
    if (const auto it = j.find("lora_alpha"); it != j.end() && !it->is_null()) {
        if (!it->is_number()) {
            throw std::runtime_error(os::path_utf8(cfg_path) + ": lora_alpha must be numeric");
        }
        const double a = it->get<double>();
        if (!std::isfinite(a)) {
            throw std::runtime_error(os::path_utf8(cfg_path) + ": non-finite lora_alpha");
        }
        cfg.lora_alpha = a;
    }
    if (const auto it = j.find("use_rslora"); it != j.end() && it->is_boolean()) {
        cfg.use_rslora = it->get<bool>();
    }
    if (const auto it = j.find("alpha_pattern"); it != j.end() && it->is_object()) {
        for (auto pit = it->begin(); pit != it->end(); ++pit) {
            if (!pit.value().is_number()) {
                throw std::runtime_error(os::path_utf8(cfg_path) + ": non-numeric alpha_pattern for '" +
                                         pit.key() + "'");
            }
            const double a = pit.value().get<double>();
            if (!std::isfinite(a)) {
                throw std::runtime_error(os::path_utf8(cfg_path) + ": non-finite alpha_pattern for '" +
                                         pit.key() + "'");
            }
            cfg.alpha_pattern.emplace(pit.key(), a);
        }
    }
    return cfg;
}

std::optional<double> config_alpha_for(const AdapterConfig& cfg, std::string_view stem) noexcept {
    if (!cfg.alpha_pattern.empty()) {
        const std::string_view bare = strip_prefixes(stem);
        for (const auto& [pat, val] : cfg.alpha_pattern) {
            if (stem == pat || bare == pat) return val;
            if (stem.ends_with(pat) &&
                (stem.size() == pat.size() || stem[stem.size() - pat.size() - 1] == '.')) {
                return val;
            }
            if (bare.ends_with(pat) &&
                (bare.size() == pat.size() || bare[bare.size() - pat.size() - 1] == '.')) {
                return val;
            }
        }
    }
    return cfg.lora_alpha;
}

}  // namespace detail

std::string_view strip_prefixes(std::string_view sv) noexcept {
    static constexpr std::string_view k_prefixes[] = {
        "base_model.", "model.", "language_model.", "llm.", "diffusion_model.", "transformer.",
        "unet.",
    };
    bool changed = true;
    while (changed) {
        changed = false;
        for (const std::string_view pfx : k_prefixes) {
            if (sv.starts_with(pfx)) {
                sv.remove_prefix(pfx.size());
                changed = true;
            }
        }
    }
    return sv;
}

bool parse_layer_key(std::string_view key, int layers, int& layer, std::string_view& part) noexcept {
    if (key.starts_with("blk.")) key.remove_prefix(4);
    else if (key.starts_with("layers.")) key.remove_prefix(7);
    else return false;
    const auto dot = key.find('.');
    if (dot == 0 || dot == std::string_view::npos || dot + 1 == key.size()) return false;
    int index = 0;
    const auto* end = key.data() + dot;
    const auto [pos, error] = std::from_chars(key.data(), end, index);
    if (error != std::errc{} || pos != end || key.front() == '-' || index >= layers) return false;
    layer = index;
    part = key.substr(dot + 1);
    return true;
}

std::optional<ParsedKey> parse_adapter_key(std::string_view name) noexcept {
    struct SuffixRule {
        std::string_view suffix;
        KeyRole role;
    };
    static constexpr SuffixRule k_suffixes[] = {
        {".lora_linear_layer.down.weight", KeyRole::lora_down},
        {".lora_linear_layer.up.weight", KeyRole::lora_up},
        {".lora_down.weight", KeyRole::lora_down},
        {".lora_up.weight", KeyRole::lora_up},
        {".lora_mid.weight", KeyRole::lora_mid},
        {".lora_A.weight", KeyRole::lora_down},
        {".lora_B.weight", KeyRole::lora_up},
        {".lora.down.weight", KeyRole::lora_down},
        {".lora.up.weight", KeyRole::lora_up},
        {"_lora.down.weight", KeyRole::lora_down},
        {"_lora.up.weight", KeyRole::lora_up},
        {".lora_A", KeyRole::lora_down},
        {".lora_B", KeyRole::lora_up},
        {".lora_a", KeyRole::lora_down},
        {".lora_b", KeyRole::lora_up},
        {".lokr_w1_a", KeyRole::lokr_w1_a},
        {".lokr_w1_b", KeyRole::lokr_w1_b},
        {".lokr_w2_a", KeyRole::lokr_w2_a},
        {".lokr_w2_b", KeyRole::lokr_w2_b},
        {".lokr_t2", KeyRole::lokr_t2},
        {".lokr_w1", KeyRole::lokr_w1},
        {".lokr_w2", KeyRole::lokr_w2},
        {".hada_w1_a", KeyRole::hada_w1_a},
        {".hada_w1_b", KeyRole::hada_w1_b},
        {".hada_w2_a", KeyRole::hada_w2_a},
        {".hada_w2_b", KeyRole::hada_w2_b},
        {".hada_t1", KeyRole::hada_t1},
        {".hada_t2", KeyRole::hada_t2},
        {".diff_b", KeyRole::diff_b},
        {".diff", KeyRole::diff},
        {".dora_scale", KeyRole::dora_scale},
        {".lora_magnitude_vector.weight", KeyRole::dora_scale},
        {".lora_magnitude_vector", KeyRole::dora_scale},
        {".alpha", KeyRole::alpha},
    };
    for (const SuffixRule& r : k_suffixes) {
        if (name.ends_with(r.suffix) && name.size() > r.suffix.size()) {
            return ParsedKey{name.substr(0, name.size() - r.suffix.size()), {}, r.role};
        }
    }
    constexpr std::string_view k_w = ".weight";
    if (name.ends_with(k_w)) {
        const std::string_view no_w = name.substr(0, name.size() - k_w.size());
        static constexpr SuffixRule k_infixes[] = {
            {".lora_A.", KeyRole::lora_down},
            {".lora_B.", KeyRole::lora_up},
            {".lora_down.", KeyRole::lora_down},
            {".lora_up.", KeyRole::lora_up},
            {".lora_mid.", KeyRole::lora_mid},
            {".lora_magnitude_vector.", KeyRole::dora_scale},
        };
        for (const SuffixRule& r : k_infixes) {
            const std::size_t pos = no_w.rfind(r.suffix);
            if (pos == std::string_view::npos || pos == 0) continue;
            const std::string_view adapter = no_w.substr(pos + r.suffix.size());
            if (!adapter.empty() && adapter.find('.') == std::string_view::npos) {
                return ParsedKey{no_w.substr(0, pos), adapter, r.role};
            }
        }
    }
    return std::nullopt;
}

std::optional<Alias> AliasTable::resolve(std::string_view raw_key) const {
    if (!exact_aliases.empty()) {
        if (const auto it = exact_aliases.find(std::string(raw_key)); it != exact_aliases.end()) {
            return it->second;
        }
        const std::string_view stripped = strip_prefixes(raw_key);
        if (stripped != raw_key) {
            if (const auto it = exact_aliases.find(std::string(stripped));
                it != exact_aliases.end()) {
                return it->second;
            }
        }
        if (!stripped.ends_with(".weight")) {
            if (const auto it = exact_aliases.find(std::string(stripped) + ".weight");
                it != exact_aliases.end()) {
                return it->second;
            }
        }
        const std::string_view bare = strip_weight_suffix(stripped);
        if (bare != stripped) {
            if (const auto it = exact_aliases.find(std::string(bare));
                it != exact_aliases.end()) {
                return it->second;
            }
        }
    }
    const std::string_view key = strip_prefixes(strip_weight_suffix(raw_key));
    for (const GlobalAliasRule& g : globals) {
        if (key == g.alias) return Alias{g.canonical, g.row_offset, g.swap_up_halves};
    }
    int il = 0;
    std::string_view part;
    if (!parse_layer_key(key, num_layers, il, part)) return std::nullopt;
    const std::uint32_t kind_bit =
        (il >= 0 && static_cast<std::size_t>(il) < layer_kinds.size())
            ? layer_kinds[static_cast<std::size_t>(il)]
            : 0u;
    const std::string gp = "blk." + std::to_string(il) + ".";
    const std::string hp = hf_prefix + "layers." + std::to_string(il) + ".";
    for (const LayerAliasRule& r : layer_rules) {
        if (part != r.alias) continue;
        if (r.layer_mask_bit != 0u && (r.layer_mask_bit & kind_bit) == 0u) continue;
        const bool try_fuse =
            !r.fused_name.empty() && ((is_gguf && r.fuse_on_gguf) || (!is_gguf && r.fuse_on_hf));
        if (try_fuse && bundle != nullptr) {
            const std::string fused_full = (is_gguf ? gp : hp) + r.fused_name;
            if (always_fuse || weights::has_weight_stem(*bundle, fused_full)) {
                return Alias{fused_full, r.fused_row_offset, false, always_fuse ? r.fused_rows : 0};
            }
        }
        const bool use_gguf = is_gguf || r.force_gguf_prefix;
        const std::string& leaf = use_gguf ? r.gguf_name : r.hf_name;
        if (leaf.empty()) return std::nullopt;
        return Alias{(use_gguf ? gp : hp) + leaf, r.row_offset, false};
    }
    return std::nullopt;
}

float resolve_scale(const weights::safetensors::File& map, const std::filesystem::path& path,
                    std::string_view stem, std::string_view adapter_name, int rank,
                    float strength) {
    if (rank <= 0) {
        throw std::runtime_error(os::path_utf8(path) + ": LoRA rank must be positive for '" +
                                 std::string(stem) + "'");
    }
    if (!std::isfinite(strength)) {
        throw std::runtime_error(os::path_utf8(path) + ": non-finite LoRA strength");
    }
    double alpha = static_cast<double>(rank);
    const std::string peft_alpha = adapter_name.empty()
                                       ? std::string{}
                                       : (std::string(stem) + "." + std::string(adapter_name) + ".alpha");
    const std::string plain_alpha = std::string(stem) + ".alpha";
    if (!peft_alpha.empty() && map.contains(peft_alpha)) {
        alpha = detail::read_alpha_checked(map, path, peft_alpha);
    } else if (map.contains(plain_alpha)) {
        alpha = detail::read_alpha_checked(map, path, plain_alpha);
    } else if (const auto meta = detail::metadata_alpha(map, path)) {
        alpha = *meta;
    }
    return static_cast<float>(static_cast<double>(strength) * (alpha / static_cast<double>(rank)));
}

Factors rebase(Factors f, std::uintptr_t old_base, std::uintptr_t new_base) noexcept {
    const std::intptr_t delta =
        static_cast<std::intptr_t>(new_base) - static_cast<std::intptr_t>(old_base);
    f.dora_scale = shift_ptr(f.dora_scale, delta);
    switch (f.kind) {
        case AdapterKind::lora:
            f.lora.a = shift_ptr(f.lora.a, delta);
            f.lora.b = shift_ptr(f.lora.b, delta);
            break;
        case AdapterKind::kron:
            f.kron.w1 = shift_ptr(f.kron.w1, delta);
            f.kron.w2 = shift_ptr(f.kron.w2, delta);
            break;
        case AdapterKind::loha:
            f.loha.w1_a = shift_ptr(f.loha.w1_a, delta);
            f.loha.w1_b = shift_ptr(f.loha.w1_b, delta);
            f.loha.w2_a = shift_ptr(f.loha.w2_a, delta);
            f.loha.w2_b = shift_ptr(f.loha.w2_b, delta);
            break;
        case AdapterKind::diff:
            f.diff.delta = shift_ptr(f.diff.delta, delta);
            break;
    }
    return f;
}

uint64_t hash(const Factors& f) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    auto mix_ptr = [&](const void* p) {
        mix(static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(p)));
    };
    mix(static_cast<uint64_t>(f.kind));
    mix((static_cast<uint64_t>(static_cast<uint32_t>(f.out_rows)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(f.row_offset)));
    mix((static_cast<uint64_t>(std::bit_cast<uint32_t>(f.scale)) << 32) |
        static_cast<uint64_t>(std::bit_cast<uint32_t>(f.alpha_scale)));
    mix((static_cast<uint64_t>(std::bit_cast<uint32_t>(f.strength)) << 1) |
        static_cast<uint64_t>(f.dora_input_axis));
    mix_ptr(f.dora_scale);
    switch (f.kind) {
        case AdapterKind::lora:
            mix_ptr(f.lora.a);
            mix_ptr(f.lora.b);
            mix(static_cast<uint64_t>(f.lora.rank));
            break;
        case AdapterKind::kron:
            mix_ptr(f.kron.w1);
            mix_ptr(f.kron.w2);
            mix((static_cast<uint64_t>(f.kron.r1) << 32) | static_cast<uint64_t>(f.kron.c1));
            mix((static_cast<uint64_t>(f.kron.r2) << 32) | static_cast<uint64_t>(f.kron.c2));
            mix(static_cast<uint64_t>(f.kron.swap_halves));
            break;
        case AdapterKind::loha:
            mix_ptr(f.loha.w1_a);
            mix_ptr(f.loha.w1_b);
            mix_ptr(f.loha.w2_a);
            mix_ptr(f.loha.w2_b);
            mix((static_cast<uint64_t>(f.loha.r1) << 32) | static_cast<uint64_t>(f.loha.r2));
            break;
        case AdapterKind::diff:
            mix_ptr(f.diff.delta);
            break;
    }
    return h;
}

bool try_slice_factors(std::span<const Factors> src, int row_begin, int count,
                       std::vector<Factors>& dst) {
    dst.clear();
    if (count <= 0) return true;
    for (const Factors& f : src) {
        if (f.strength == 0.0f || (f.dora_scale == nullptr && f.scale == 0.0f)) continue;
        if (f.dora_scale != nullptr ||
            (f.kind != AdapterKind::lora && f.kind != AdapterKind::kron)) {
            dst.clear();
            return false;
        }
        const int lo = std::max(row_begin, f.row_offset);
        const int hi = std::min(row_begin + count, f.row_offset + f.out_rows);
        if (lo >= hi) continue;
        const int rel_lo = lo - f.row_offset;
        const int rel_len = hi - lo;
        Factors sf = f;
        sf.out_rows = rel_len;
        sf.row_offset = lo - row_begin;
        if (f.kind == AdapterKind::kron) {
            if (f.kron.swap_halves || f.kron.r2 <= 0 || (rel_lo % f.kron.r2) != 0 ||
                (rel_len % f.kron.r2) != 0) {
                dst.clear();
                return false;
            }
            sf.kron.w1 = f.kron.w1 + static_cast<std::size_t>(rel_lo / f.kron.r2) *
                                         static_cast<std::size_t>(f.kron.c1);
            sf.kron.r1 = rel_len / f.kron.r2;
        } else {
            if (f.lora.rank <= 0 || f.lora.a == nullptr || f.lora.b == nullptr) continue;
            sf.lora.b = f.lora.b +
                        static_cast<std::size_t>(rel_lo) * static_cast<std::size_t>(f.lora.rank);
        }
        dst.push_back(sf);
    }
    return true;
}

uint32_t seed_of(std::string_view key) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (const char byte : key) {
        crc ^= static_cast<unsigned char>(byte);
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

}  // namespace seppia::lora
