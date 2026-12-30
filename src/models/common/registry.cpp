#include "core/os.h"
#include "models/common/registry.h"

#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "core/json.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "text/chat.h"

#include "probe_headers.inc"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models {
namespace {

void standard_transformer_json(const JsonProbeView& view, ModelConfig& cfg) {
    finalize_standard_transformer(&view, cfg);
}

void standard_transformer_gguf(const weights::gguf::File&, std::string_view, ModelConfig& cfg) {
    finalize_standard_transformer(nullptr, cfg);
}

std::string resolve_json_arch(const nlohmann::json& root, const nlohmann::json& text) {
    std::string arch_str;
    if (auto it = root.find("model_type"); it != root.end() && it->is_string()) {
        arch_str = it->get<std::string>();
    }
    if (probe_family(arch_str) == nullptr) {
        if (auto it = text.find("model_type"); it != text.end() && it->is_string()) {
            const std::string sub = it->get<std::string>();
            if (probe_family(sub) != nullptr) arch_str = sub;
        }
    }
    if (probe_family(arch_str) == nullptr) {
        if (auto it = root.find("architectures");
            it != root.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
            arch_str = (*it)[0].get<std::string>();
        }
    }
    return arch_str;
}

void parse_json_config(const nlohmann::json& root, DetectedModel& out) {
    const nlohmann::json& text =
        (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"] : root;
    const JsonProbeView view{root, text};

    out.arch_name = resolve_json_arch(root, text);
    const Family* fam = probe_family(out.arch_name);
    if (fam == nullptr) {
        for (const Family& cand : families()) {
            if (cand.matches_json != nullptr && cand.matches_json(view)) {
                fam = &cand;
                if (out.arch_name.empty()) out.arch_name = std::string(cand.name);
                break;
            }
        }
    }
    out.family = fam != nullptr ? fam->id : ArchFamily::unknown;

    ModelConfig cfg = (fam != nullptr && fam->default_config != nullptr) ? fam->default_config() : ModelConfig{};
    parse_common_json(view, cfg);
    if (fam == nullptr) {
        finalize_standard_transformer(&view, cfg);
    } else if (fam->parse_json != nullptr) {
        fam->parse_json(view, cfg);
    }
    out.config = cfg;
}

void parse_gguf_config(const weights::gguf::File& file, DetectedModel& out) {
    const std::string arch(file.kv_string("general.architecture").value_or(""));
    out.arch_name = arch;
    const Family* fam = probe_family(arch);
    out.family = fam != nullptr ? fam->id : ArchFamily::unknown;

    ModelConfig cfg = (fam != nullptr && fam->default_config != nullptr) ? fam->default_config() : ModelConfig{};
    const std::string pfx = arch.empty() ? std::string() : arch + ".";
    parse_common_gguf(file, pfx, cfg);
    if (fam == nullptr) {
        finalize_standard_transformer(nullptr, cfg);
    } else if (fam->parse_gguf != nullptr) {
        fam->parse_gguf(file, pfx, cfg);
    }
    out.config = cfg;
}

std::vector<text::ChatDialect> registered_dialects(ArchFamily preferred) {
    std::vector<text::ChatDialect> out;
    if (const Family* fam = find_family(preferred); fam != nullptr && fam->chat_dialect != nullptr) {
        out.push_back(fam->chat_dialect());
    }
    for (const Family& fam : families()) {
        if (fam.id == preferred || fam.chat_dialect == nullptr) continue;
        out.push_back(fam.chat_dialect());
    }
    return out;
}

struct RegistryState {
    std::mutex mu;
    std::array<MakeRuntimeFn, k_arch_family_names.size()> factories{};
};

std::optional<std::filesystem::path> scan_sidecar_drafter_dir(
    const std::filesystem::path& root, const std::filesystem::path& model_file,
    const Family& family) {
    namespace fs = std::filesystem;
    if (root.empty()) return std::nullopt;
    std::error_code dir_ec;
    if (!fs::is_directory(root, dir_ec) || dir_ec) return std::nullopt;

    std::vector<fs::path> matches;
    for (fs::directory_iterator it(root, dir_ec), end; !dir_ec && it != end; it.increment(dir_ec)) {
        std::error_code entry_ec;
        const bool is_file = it->is_regular_file(entry_ec) && !entry_ec;
        entry_ec.clear();
        const bool is_dir = !is_file && it->is_directory(entry_ec) && !entry_ec;
        if (!is_file && !is_dir) continue;

        const fs::path candidate = it->path();
        if (!model_file.empty() && is_file) {
            std::error_code eq_ec;
            if (candidate == model_file || (fs::equivalent(candidate, model_file, eq_ec) && !eq_ec)) {
                continue;
            }
        }
        const std::string name = parse::ascii_lower(os::path_utf8(candidate.filename()));
        if (weights::checkpoint::is_sidecar_drafter_entry(name, is_file)) {
            matches.push_back(candidate);
        }
    }

    std::sort(matches.begin(), matches.end(), [](const fs::path& a, const fs::path& b) {
        const int rank_a = weights::checkpoint::sidecar_quant_rank(a);
        const int rank_b = weights::checkpoint::sidecar_quant_rank(b);
        return rank_a != rank_b ? (rank_a < rank_b)
                                : (os::path_utf8(a.filename()) < os::path_utf8(b.filename()));
    });
    for (const fs::path& candidate : matches) {
        spec::Kind kind = spec::Kind::none;
        try {
            kind = family.drafter_for_path(candidate);
        } catch (const std::runtime_error&) {
            continue;
        }
        if (kind != spec::Kind::none && kind != spec::Kind::dflash2) {
            return candidate;
        }
    }
    return std::nullopt;
}

RegistryState& registry_state() {
    static RegistryState state;
    return state;
}

}

std::span<const Family> families() noexcept {
    static const Family k_families[] = {
#include "probe_entries.inc"
        Family{
            .id = ArchFamily::qwen3,
            .name = "qwen3",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("qwen3") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::llama,
            .name = "llama",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("llama") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::gemma,
            .name = "gemma",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("gemma") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
    };
    static_assert(std::size(k_families) + 1 == k_arch_family_names.size());
    return k_families;
}

const Family* find_family(ArchFamily id) noexcept {
    for (const Family& fam : families()) {
        if (fam.id == id) return &fam;
    }
    return nullptr;
}

const Family* probe_family(std::string_view arch_name) noexcept {
    if (arch_name.empty()) return nullptr;
    const std::string low = parse::ascii_lower(arch_name);
    for (const Family& fam : families()) {
        if (fam.matches_arch != nullptr && fam.matches_arch(low)) return &fam;
    }
    return nullptr;
}

bool has_runtime(ArchFamily id) noexcept {
    const Family* fam = find_family(id);
    return fam != nullptr && fam->caps.has_runtime;
}

ArchFamily classify_arch(std::string_view name) noexcept {
    const Family* fam = probe_family(name);
    return fam != nullptr ? fam->id : ArchFamily::unknown;
}

DetectedModel detect_model(const std::filesystem::path& model_path) {
    DetectedModel out{};
    if (model_path.empty()) {
        throw std::invalid_argument("models::detect_model: empty model_path");
    }

    const std::filesystem::path resolved = weights::checkpoint::resolve_model_path(model_path);
    if (auto pg = weights::checkpoint::open_gguf_meta(resolved)) {
        parse_gguf_config(**pg, out);
        return out;
    }

    if (const auto cfg_text = weights::checkpoint::read_optional_meta_text(resolved, "config.json")) {
        nlohmann::json j = parse::json_checked<nlohmann::json>(*cfg_text);
        parse_json_config(j, out);
        return out;
    }

    if (const auto params_text = weights::checkpoint::read_optional_meta_text(resolved, "params.json")) {
        nlohmann::json j = parse::json_checked<nlohmann::json>(*params_text);
        parse_json_config(j, out);
        return out;
    }

    return out;
}

std::optional<std::filesystem::path> discover_sidecar_drafter(
    ArchFamily family, const std::filesystem::path& model_path) {
    if (model_path.empty()) return std::nullopt;
    const Family* fam = find_family(family);
    if (fam == nullptr || fam->drafter_for_path == nullptr) return std::nullopt;

    const weights::checkpoint::SidecarSearchDirs dirs = weights::checkpoint::sidecar_search_dirs(model_path);
    if (dirs.primary_dir.empty()) return std::nullopt;

    if (auto found = scan_sidecar_drafter_dir(dirs.primary_dir, dirs.model_file, *fam)) {
        return found;
    }
    if (!dirs.parent_dir.empty()) {
        if (auto found = scan_sidecar_drafter_dir(dirs.parent_dir, dirs.model_file, *fam)) {
            return found;
        }
    }
    return std::nullopt;
}

VisionSource resolve_vision(ArchFamily family, const FootprintProbeInput& in) {
    if (in.profile.vision_mode == gpu::VisionMode::off) return {};
    const auto* fam = find_family(family);
    if (!fam || !fam->probe_vision) {
        if (in.vision_path) throw std::invalid_argument("model does not support vision");
        return {};
    }
    const auto inspect = [&](const std::filesystem::path& path, bool optional = false) -> VisionSource {
        weights::checkpoint::Bundle bundle;
        try {
            bundle = weights::checkpoint::Bundle(path);
        } catch (const std::runtime_error&) {
            if (optional) return {};
            throw;
        }
        const auto layout = fam->probe_vision(bundle, in);
        if (!layout.resident_bytes) return {};
        const auto fmt = in.profile.precision.vision;
        if (fmt.has_value() && fmt != layout.format) {
            throw std::invalid_argument("requested vision format unsupported by model");
        }
        return {path, layout};
    };
    if (in.vision_path) {
        if (in.vision_path->empty()) throw std::invalid_argument("empty vision path");
        auto source = inspect(*in.vision_path);
        if (!source.path) throw std::invalid_argument("incompatible vision checkpoint");
        return source;
    }
    if (in.model_path.empty()) return {};
    const auto model = weights::checkpoint::resolve_model_path(in.model_path);
    if (auto source = inspect(model); source.path) return source;
    for (const auto& candidate :
         weights::checkpoint::probe_sidecar_ggufs(model, &weights::checkpoint::is_mmproj_gguf, true)) {
        if (auto source = inspect(candidate, true); source.path) return source;
    }
    return {};
}

mem::ModelFootprint probe_footprint(const DetectedModel& detected, const FootprintProbeInput& in) {
    FootprintProbeInput effective = in;
    if (effective.config.hidden == 0) effective.config = detected.config;
    return probe_footprint(detected, effective, resolve_vision(detected.family, effective));
}

mem::ModelFootprint probe_footprint(const DetectedModel& detected, const FootprintProbeInput& in,
                                    const VisionSource& vision) {
    const Family* fam = find_family(detected.family);
    SEPPIA_CHECK(fam != nullptr && fam->probe_footprint != nullptr,
                 "no memory layout provider registered for model family");
    mem::ModelFootprint fp = fam->probe_footprint(in);
    fp.supports_tier_parking = fam->caps.supports_tier_parking;
    fp.vision_bytes = vision.layout.resident_bytes;
    fp.vision_dynamic_peak_bytes = vision.layout.stage_bytes;
    return fp;
}

text::ChatFormat load_chat_format(const std::filesystem::path& model_path,
                                  std::string_view template_override) {
    const std::filesystem::path resolved = weights::checkpoint::resolve_model_path(model_path);
    ArchFamily preferred = ArchFamily::unknown;
    try {
        preferred = detect_model(resolved).family;
    } catch (...) {
    }
    const std::vector<text::ChatDialect> dialects = registered_dialects(preferred);
    return text::ChatFormat::load(resolved, dialects, template_override);
}

void register_factory(ArchFamily family, MakeRuntimeFn factory) {
    const auto idx = static_cast<std::size_t>(family);
    auto& st = registry_state();
    SEPPIA_CHECK(idx < st.factories.size(), "models::register_factory: family index out of range");
    std::lock_guard lock(st.mu);
    st.factories[idx] = factory;
}

void validate_family_plan(ArchFamily family, const mem::MemoryPlan& plan) {
    const Family* fam = find_family(family);
    if (fam == nullptr) return;
    if (!fam->caps.supports_peer_vram_experts) {
        for (const mem::LayerExpertPlan& lp : plan.expert_layers) {
            if (lp.peer_vram_slots > 0) {
                throw std::invalid_argument(
                    "models::validate_family_plan: family '" + std::string(fam->name) +
                    "' does not support peer GPU expert placement (layer " +
                    std::to_string(lp.layer) + " requested peer_vram_slots=" +
                    std::to_string(lp.peer_vram_slots) + ")");
            }
        }
    }
    if (fam->caps.supported_kv_mask != 0 &&
        ((kv::is_sealed(plan.resolved_kv_format) && !fam->caps.supports_sealkv()) ||
         !fam->caps.supports_kv(plan.resolved_kv_format))) {
        throw std::invalid_argument(
            "models::validate_family_plan: family '" + std::string(fam->name) +
            "' does not support KV format '" + std::string(kv::name_of(plan.resolved_kv_format)) +
            "'");
    }
    if (plan.vision_mode != gpu::VisionMode::off && fam->probe_vision == nullptr) {
        throw std::invalid_argument("models::validate_family_plan: family '" +
                                    std::string(fam->name) + "' does not support vision");
    }
    if (plan.spec_plan.has_value() && fam->caps.supported_drafter_mask != 0 &&
        !fam->caps.supports_drafter(plan.spec_plan->kind)) {
        throw std::invalid_argument(
            "models::validate_family_plan: family '" + std::string(fam->name) +
            "' does not support drafter '" +
            std::string(spec::name_of(plan.spec_plan->kind)) + "'");
    }
}

void validate_family_plan(ArchFamily family, const mem::MemoryPlan& plan,
                          const weights::Policy& policy, weights::QuantFormat base_dense) {
    validate_family_plan(family, plan);
    const Family* fam = find_family(family);
    if (fam == nullptr) return;
    if (!fam->caps.supports_quant_override_dir && policy.quant_override_dir.has_value() &&
        !policy.quant_override_dir->empty()) {
        throw std::invalid_argument(std::string(fam->name) +
                                    ": --quant-override-dir is not supported on this model family");
    }
    if (!fam->caps.supports_embed_policy && policy.embed != weights::QuantFormat::bf16) {
        throw std::invalid_argument(
            std::string(fam->name) +
            ": --layer-policy embed override is not supported on this model family");
    }
    if (!fam->caps.supports_per_layer_policy) {
        const auto has_override = [&](const std::vector<weights::QuantFormat>& fmts) {
            return std::any_of(fmts.begin(), fmts.end(),
                               [&](weights::QuantFormat f) { return f != base_dense; });
        };
        if (has_override(policy.wproj) || has_override(policy.wo)) {
            throw std::invalid_argument(
                std::string(fam->name) +
                ": per-layer --layer-policy overrides are not supported on this model family "
                "(only head:<fmt> is supported)");
        }
    }
}

std::unique_ptr<Model> open_model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan) {
    const DetectedModel detected = detect_model(cfg.model_path);
    const Family* fam = find_family(detected.family);
    if (fam == nullptr || !fam->caps.has_runtime) {
        const std::string label =
            detected.arch_name.empty() ? std::string(name_of(detected.family)) : detected.arch_name;
        throw std::runtime_error("models::open_model: unsupported model architecture '" + label + "'");
    }
    RuntimeConfig effective = cfg;
    if (effective.model.hidden == 0) effective.model = detected.config;
    if (!effective.loras.empty() && !fam->caps.supports_lora) {
        throw std::invalid_argument("models::open_model: family '" + std::string(fam->name) +
                                    "' does not support LoRA adapters");
    }
    if (fam->caps.supported_kv_mask != 0 && !fam->caps.supports_kv(effective.profile.precision.kv)) {
        throw std::invalid_argument(
            "models::open_model: family '" + std::string(fam->name) +
            "' does not support KV format '" +
            std::string(kv::name_of(effective.profile.precision.kv)) + "'");
    }
    if (effective.profile.drafter != spec::Kind::none && fam->caps.supported_drafter_mask != 0 &&
        !fam->caps.supports_drafter(effective.profile.drafter)) {
        throw std::invalid_argument(
            "models::open_model: family '" + std::string(fam->name) +
            "' does not support drafter '" +
            std::string(spec::name_of(effective.profile.drafter)) + "'");
    }
    if (effective.vision_mode != gpu::VisionMode::off && !effective.vision_layout) {
        FootprintProbeInput in{};
        in.model_path = effective.model_path;
        in.vision_path = effective.vision_path;
        in.config = effective.model;
        in.profile = effective.profile;
        in.profile.vision_mode = effective.vision_mode;
        in.facts = effective.facts;
        const auto source = resolve_vision(detected.family, in);
        if (!source.path && effective.is_vision_explicit) {
            throw std::invalid_argument("requested vision unavailable: no compatible checkpoint");
        }
        effective.vision_path = source.path;
        if (source.path) {
            effective.vision_layout = source.layout;
            effective.profile.precision.vision = source.layout.format;
        } else {
            effective.vision_mode = gpu::VisionMode::off;
        }
    }
    validate_family_plan(detected.family, effective.memory_plan, effective.policy,
                         effective.profile.precision.dense);
    MakeRuntimeFn fn = nullptr;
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
    return fn(effective, std::move(edit_plan));
}

}
