#include "engine/options.h"

#include "core/checked.h"
#include "core/json.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/schedule.h"
#include "moe/isa.h"
#include "seppia/mem.h"
#include "spec/dflash2/config.h"
#include "spec/plan/mtp.h"
#include "spec/plan/timing.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace seppia::engine {
namespace {

constexpr int k_min_ctx_tokens = 16;
constexpr int k_max_draft_tokens = 16;

constexpr std::pair<std::string_view, bool> k_l2_hint_names[] = {
    {"off", false},
    {"evict_first", true},
};

constexpr std::pair<std::string_view, bool> k_pdl_names[] = {
    {"off", false},
    {"on", true},
};

constexpr std::pair<std::string_view, gpu::MoeMmaPath> k_moe_mma_names[] = {
    {"bf16_dequant", gpu::MoeMmaPath::bf16_dequant},
    {"block_scaled_120a", gpu::MoeMmaPath::block_scaled_120a},
};

constexpr std::array<std::pair<std::string_view, weights::QuantFormat>, 3> k_drafter_quant_names{{
    {"int4", weights::QuantFormat::int4},
    {"int8", weights::QuantFormat::int8},
    {"bf16", weights::QuantFormat::bf16},
}};

std::size_t parse_unit_bytes(std::string_view key, std::string_view spec, bool allow_off,
                             std::size_t max_bytes) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty size");
    if (allow_off && is_off_token(lower)) return 0;
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail(key, spec, "explicit unit suffix required (e.g. 512M, 4G, 16GiB)");
    }
    return parse::bytes(key, spec, parse::ByteLimits{.max_bytes = max_bytes});
}

std::optional<std::size_t> parse_unit_auto_off_bytes(std::string_view key, std::string_view spec,
                                                     std::size_t max_bytes) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty budget");
    if (lower == "auto") return std::nullopt;
    if (is_off_token(lower)) return std::size_t{0};
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail(key, spec, "explicit unit suffix required (e.g. 512M, 4G, 16GiB)");
    }
    return parse::bytes(key, spec, parse::ByteLimits{.max_bytes = max_bytes});
}

bool parse_env_bool(const char* name) {
    const std::optional<bool> parsed = env::flag(name);
    if (!parsed.has_value()) {
        parse::fail(name, env::str(name), "expected boolean (0/1, true/false, on/off, yes/no)");
    }
    return *parsed;
}

template <class Target, class ParseFn>
void apply_env_enum(const char* name, Target& dst, ParseFn parse_fn, std::string_view err_msg) {
    if (const std::string v = env::str(name); !v.empty()) {
        const auto parsed = parse_fn(parse::ascii_lower(parse::trim_ascii(v)));
        if (!parsed.has_value()) parse::fail(name, v, err_msg);
        dst = *parsed;
    }
}

template <class Target, class Table>
void apply_env_named(const char* name, Target& dst, const Table& table) {
    if (const std::string v = env::str(name); !v.empty()) {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(v));
        dst = parse::named(name, v, table, lower);
    }
}

std::string first_non_empty_env(const char* a, const char* b) {
    if (std::string v = env::str(a); !v.empty()) return v;
    return env::str(b);
}

std::optional<std::size_t> parse_auto_off_mib_bytes(std::string_view key, std::string_view spec,
                                                    std::string_view empty_label,
                                                    std::size_t max_bytes) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, empty_label);
    if (lower == "auto") return std::nullopt;
    if (is_off_token(lower)) return std::size_t{0};
    const bool is_mib = std::isdigit(static_cast<unsigned char>(lower.back())) != 0;
    const std::optional<std::size_t> bytes = parse::try_bytes(is_mib ? lower + "mb" : lower);
    if (!bytes.has_value() || *bytes > max_bytes) {
        parse::fail(key, spec, "wanted auto, off, MiB, or a bounded size with a unit (e.g. 512, 1gb)");
    }
    return *bytes;
}

bool looks_like_vision_path(std::string_view trimmed) noexcept {
    if (trimmed.find('/') != std::string_view::npos ||
        trimmed.find('\\') != std::string_view::npos) {
        return true;
    }
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower.ends_with(".gguf") || lower.ends_with(".safetensors") ||
        lower.ends_with(".seppia") || lower.ends_with(".basalt")) {
        return true;
    }
    std::error_code ec;
    return std::filesystem::exists(os::path_from_utf8(trimmed), ec);
}

}  // namespace

bool is_off_token(std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    return lower == "off" || lower == "none" || lower == "0" || lower == "false";
}

std::filesystem::path default_kv_disk_dir() {
    if (const std::string env_dir = env::str("SEPPIA_KV_DISK_DIR"); !env_dir.empty()) {
        const std::string_view trimmed = parse::trim_ascii(env_dir);
        const std::string lower = parse::ascii_lower(trimmed);
        if (!trimmed.empty() && !is_off_token(trimmed) && lower != "auto") {
            return os::path_from_utf8(trimmed);
        }
    }
    if (const std::string xdg = env::str("XDG_CACHE_HOME"); !xdg.empty()) {
        const std::string_view trimmed = parse::trim_ascii(xdg);
        if (!trimmed.empty()) {
            const std::filesystem::path xdg_path = os::path_from_utf8(trimmed);
            if (xdg_path.is_absolute()) {
                return xdg_path / "seppia" / "kv";
            }
        }
    }
    const std::filesystem::path home = os::home_dir();
    if (home.empty() || !home.is_absolute()) {
        throw std::invalid_argument(
            "cannot resolve default KV disk cache directory: neither XDG_CACHE_HOME nor HOME is "
            "set to an absolute path; pass --kv-disk DIR or SEPPIA_KV_DISK_DIR");
    }
    return home / ".cache" / "seppia" / "kv";
}

PathWithScale parse_scale_suffix(std::string_view key, std::string_view raw, bool require_scale) {
    const std::string_view part = parse::trim_ascii(raw);
    if (part.empty()) parse::fail(key, raw, "empty path entry");
    const std::size_t colon = part.rfind(':');
    bool has_scale = false;
    if (colon != std::string_view::npos) {
        const bool is_drive =
            colon == 1 && std::isalpha(static_cast<unsigned char>(part[0])) != 0;
        const std::string_view tail = part.substr(colon + 1);
        const bool has_sep = tail.find('/') != std::string_view::npos ||
                             tail.find('\\') != std::string_view::npos;
        has_scale = !is_drive && !has_sep;
    }
    if (has_scale) {
        const std::string_view path_sv = parse::trim_ascii(part.substr(0, colon));
        const std::string_view scale_sv = parse::trim_ascii(part.substr(colon + 1));
        if (path_sv.empty()) parse::fail(key, raw, "empty path before scale");
        const float scale = parse::number<float>(key, raw, scale_sv);
        if (!std::isfinite(scale)) parse::fail(key, raw, "scale must be finite");
        return PathWithScale{os::path_from_utf8(path_sv), scale, true};
    }
    if (require_scale) parse::fail(key, raw, "expected PATH:SCALE");
    return PathWithScale{os::path_from_utf8(part), 1.0f, false};
}

kv::Format parse_kv_format(std::string_view key, std::string_view raw, std::string_view value) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(value));
    if (const std::string_view hint = kv::removed_format_hint(lower); !hint.empty()) {
        parse::fail(key, raw,
                    "KV format '" + lower + "' was removed; use '" + std::string(hint) +
                        "' (supported: " + std::string(kv::k_supported_format_list) + ")");
    }
    if (const auto parsed = kv::parse(lower); parsed.has_value()) return *parsed;
    return parse::named(key, raw, kv::k_format_names, lower);
}

void apply_quant_spec(std::string_view key, std::string_view raw, mem::Overrides& overrides) {
    for (const std::string_view item : parse::split(raw, ',')) {
        const std::string_view part = parse::trim_ascii(item);
        if (part.empty()) parse::fail(key, raw, "empty entry in quantization spec");
        const std::size_t eq = part.find('=');
        if (eq == std::string_view::npos) {
            parse::fail(key, raw,
                        "expected component=format (dense, exl3-dense, drafter, kv, vision)");
        }
        std::string comp = parse::ascii_lower(parse::trim_ascii(part.substr(0, eq)));
        std::replace(comp.begin(), comp.end(), '_', '-');
        const std::string fmt = parse::ascii_lower(parse::trim_ascii(part.substr(eq + 1)));
        if (comp == "dense") {
            if (fmt == "native") {
                overrides.dense.reset();
                overrides.dense_repack = mem::DenseRepackMode::native;
            } else if (fmt == "auto") {
                overrides.dense.reset();
                overrides.dense_repack = mem::DenseRepackMode::auto_pick;
            } else {
                const auto parsed_dense = weights::parse_dense(fmt);
                if (!parsed_dense.has_value()) {
                    parse::fail(key, raw, "unknown dense format '" + fmt + "'");
                }
                const weights::QuantFormat df = *parsed_dense;
                overrides.dense = df;
                overrides.dense_repack = (df == weights::QuantFormat::fp8)
                                             ? mem::DenseRepackMode::fp8
                                             : mem::DenseRepackMode::native;
            }
        } else if (comp == "exl3-dense") {
            overrides.exl3_dense = parse::named(key, raw, weights::k_exl3_dense_names, fmt);
        } else if (comp == "drafter" || comp == "draft") {
            overrides.draft = parse::named(key, raw, k_drafter_quant_names, fmt);
        } else if (comp == "kv") {
            overrides.kv = parse_kv_format(key, raw, fmt);
        } else if (comp == "vision") {
            const auto parsed_vision = mem::parse_vision(fmt);
            if (!parsed_vision.has_value()) {
                parse::fail(key, raw,
                            "unknown vision format '" + fmt +
                                "' (expected auto, bf16, fp8, mxfp8, nvfp4, int8, int4)");
            }
            overrides.vision = parsed_vision->format;
        } else {
            parse::fail(key, raw,
                        "unknown component '" + comp +
                            "' (expected dense, exl3-dense, drafter, kv, vision)");
        }
    }
}

mem::CtxLimit parse_ctx_limit(std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail("ctx", spec, "empty context limit");
    if (lower == "auto") {
        return mem::CtxLimit::auto_uncapped();
    }
    if (lower.starts_with("auto:")) {
        const std::string_view cap_str = std::string_view(lower).substr(5);
        const int cap = parse::number<int>("ctx", spec, cap_str);
        if (cap < k_min_ctx_tokens) parse::fail("ctx", spec, "auto cap must be >= 16");
        return mem::CtxLimit{mem::CtxMode::auto_fit, cap};
    }
    const int tokens = parse::number<int>("ctx", spec, lower);
    if (tokens < k_min_ctx_tokens) parse::fail("ctx", spec, "must be >= 16 or 'auto'");
    return mem::CtxLimit{mem::CtxMode::fixed, tokens};
}

void parse_kv_resident(std::string_view key, std::string_view spec,
                       gpu::KvResidentMode& mode_out, int& tokens_out) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty value; expected auto, off, or positive tokens");
    if (lower == "auto") {
        mode_out = gpu::KvResidentMode::auto_pick;
        tokens_out = 0;
        return;
    }
    if (lower == "off" || lower == "false" || lower == "none") {
        mode_out = gpu::KvResidentMode::off;
        tokens_out = 0;
        return;
    }
    const int tokens = parse::number<int>(key, spec, lower);
    if (tokens <= 0) parse::fail(key, spec, "must be positive, auto, or off");
    mode_out = gpu::KvResidentMode::fixed;
    tokens_out = tokens;
}

void parse_host_budget(std::string_view spec, tier::Settings& tier) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail("--kv-host-budget", spec, "empty budget");
    if (lower == "auto") {
        tier.host_mode = tier::HostMode::auto_size;
        tier.host_budget_bytes = 0;
        return;
    }
    if (is_off_token(lower)) {
        tier.host_mode = tier::HostMode::disabled;
        tier.host_budget_bytes = 0;
        return;
    }
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail("--kv-host-budget", spec,
                    "explicit unit suffix required (e.g. 512M, 4G, 16GiB, auto, or off)");
    }
    const std::size_t bytes = parse::bytes("--kv-host-budget", spec);
    if (bytes > k_max_ram_budget_bytes) {
        parse::fail("--kv-host-budget", spec, "exceeds maximum allowed size");
    }
    if (bytes == 0) {
        tier.host_mode = tier::HostMode::disabled;
        tier.host_budget_bytes = 0;
        return;
    }
    tier.host_mode = tier::HostMode::fixed_bytes;
    tier.host_budget_bytes = bytes;
}

std::size_t parse_disk_budget(std::string_view key, std::string_view spec) {
    const std::size_t bytes = parse_unit_bytes(key, spec, false, k_max_disk_budget_bytes);
    if (bytes == 0) parse::fail(key, spec, "must be positive");
    return bytes;
}

std::optional<int> parse_checkpoint_slots(std::string_view key, std::string_view spec) {
    const std::string value = parse::ascii_lower(parse::trim_ascii(spec));
    if (value == "auto") return std::nullopt;
    return parse::number<int>(key, spec, value);
}

std::size_t parse_vram_budget(std::string_view key, std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty VRAM budget");
    if (lower == "auto" || is_off_token(lower)) return 0;
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail(key, spec, "wanted auto or a size with a unit (e.g. 8gb, 12gb, 16gb, 12288mb)");
    }
    const std::optional<std::size_t> bytes = parse::try_bytes(lower);
    if (!bytes.has_value() || *bytes == 0 || *bytes > k_max_vram_budget_bytes) {
        parse::fail(key, spec, "wanted auto or a size in (0, 1024gb] (e.g. 8gb, 12gb, 16gb, 12288mb)");
    }
    return *bytes;
}

std::size_t parse_vram_reserve(std::string_view key, std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty VRAM reserve");
    if (is_off_token(lower)) return 0;
    const bool is_mib = std::isdigit(static_cast<unsigned char>(lower.back())) != 0;
    const std::optional<std::size_t> bytes = parse::try_bytes(is_mib ? lower + "mb" : lower);
    if (!bytes.has_value() || *bytes > k_max_vram_budget_bytes) {
        parse::fail(key, spec, "wanted MiB integer or size in [0, 1024gb]");
    }
    return *bytes;
}

std::optional<std::size_t> parse_moe_host(std::string_view key, std::string_view spec) {
    return parse_auto_off_mib_bytes(key, spec, "empty MoE host budget", k_max_ram_budget_bytes);
}

std::vector<int> parse_peer_gpus(std::string_view key, std::string_view spec) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    if (trimmed.empty()) parse::fail(key, spec, "empty peer GPU list");
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower == "none" || lower == "off") return {};
    std::vector<int> out;
    std::unordered_set<int> seen;
    for (const std::string_view item : parse::split(trimmed, ',')) {
        const std::string_view tok = parse::trim_ascii(item);
        if (tok.empty()) parse::fail(key, spec, "empty entry in peer GPU list");
        const int id = parse::number<int>(key, spec, tok);
        if (id < 0) parse::fail(key, spec, "peer GPU index must be non-negative");
        if (!seen.insert(id).second) parse::fail(key, spec, "duplicate peer GPU index");
        out.push_back(id);
    }
    return out;
}

std::pair<int, std::size_t> parse_plan_reclaim(std::string_view key, std::string_view spec) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    const std::size_t colon = trimmed.find(':');
    if (colon == std::string_view::npos ||
        trimmed.find(':', colon + 1) != std::string_view::npos) {
        parse::fail(key, spec, "expected CARD:MIB (e.g. 0:2048)");
    }
    const int card = parse::number<int>(key, spec, parse::trim_ascii(trimmed.substr(0, colon)));
    if (card < 0) parse::fail(key, spec, "card index must be non-negative");
    const std::size_t bytes =
        parse_vram_reserve(key, parse::trim_ascii(trimmed.substr(colon + 1)));
    return {card, bytes};
}

void parse_vision_spec(std::string_view key, std::string_view spec,
                       gpu::VisionPreference& pref_out,
                       std::optional<std::filesystem::path>& path_out) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower.empty()) parse::fail(key, spec, "empty vision specification");
    if (lower == "auto") {
        pref_out = gpu::VisionPreference::auto_pick;
        return;
    }
    if (lower == "off" || lower == "0" || lower == "false" || lower == "no") {
        pref_out = gpu::VisionPreference::off;
        return;
    }
    if (lower == "on" || lower == "1" || lower == "true" || lower == "yes") {
        pref_out = gpu::VisionPreference::enabled;
        return;
    }
    if (lower == "resident") {
        pref_out = gpu::VisionPreference::resident;
        return;
    }
    if (lower == "dynamic") {
        pref_out = gpu::VisionPreference::dynamic;
        return;
    }
    if (!looks_like_vision_path(trimmed)) {
        parse::fail(key, spec,
                    "expected auto, on, off, resident, dynamic, or a vision weights path");
    }
    path_out = os::path_from_utf8(trimmed);
    if (pref_out == gpu::VisionPreference::auto_pick || pref_out == gpu::VisionPreference::off) {
        pref_out = gpu::VisionPreference::enabled;
    }
}

PleIoPreference parse_ple_io(std::string_view key, std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty PLE I/O mode");
    return parse::named(key, spec, k_ple_io_names, lower);
}

std::optional<std::size_t> parse_ple_cache(std::string_view key, std::string_view spec) {
    return parse_auto_off_mib_bytes(key, spec, "empty PLE cache budget", k_max_ram_budget_bytes);
}

weights::edit::ControlVector parse_control_vector_item(std::string_view key, std::string_view raw,
                                              bool require_scale) {
    const PathWithScale parsed = parse_scale_suffix(key, raw, require_scale);
    return weights::edit::ControlVector{parsed.path, parsed.scale};
}

void append_control_vectors(std::string_view key, std::string_view spec,
                            std::vector<weights::edit::ControlVector>& out, bool require_scale) {
    for (const std::string_view item : parse::split(spec, ',')) {
        out.push_back(parse_control_vector_item(key, item, require_scale));
    }
}

std::pair<int, int> parse_control_layer_range(std::string_view key, std::string_view spec) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    const std::size_t colon = trimmed.find(':');
    if (colon == std::string_view::npos ||
        trimmed.find(':', colon + 1) != std::string_view::npos) {
        parse::fail(key, spec, "expected START:END (e.g. 1:39 or 10:25)");
    }
    const int start = parse::number<int>(key, spec, trimmed.substr(0, colon));
    const int end = parse::number<int>(key, spec, trimmed.substr(colon + 1));
    if (start > 0 && end > 0 && start > end) {
        parse::fail(key, spec, "start layer must be <= end layer");
    }
    return {start, end};
}

Options options_from_env(Options base) {
    if (base.model_path.empty()) {
        const std::string model = first_non_empty_env("SEPPIA_MODEL", "SEPPIA_MODEL_PATH");
        if (!model.empty()) base.model_path = os::path_from_utf8(model);
    }
    if (!base.vision_path.has_value()) {
        if (const std::string v = env::str("SEPPIA_VISION_PATH"); !v.empty()) {
            base.vision_path = os::path_from_utf8(v);
        }
    }
    if (!base.ple_path.has_value()) {
        if (const std::string v = env::str("SEPPIA_PLE_PATH"); !v.empty()) {
            base.ple_path = os::path_from_utf8(v);
        }
    }
    if (const std::string v = env::str("SEPPIA_PLE_IO"); !v.empty()) {
        base.ple_io = parse_ple_io("SEPPIA_PLE_IO", v);
    }
    if (const std::string v = env::str("SEPPIA_PLE_CACHE"); !v.empty()) {
        base.ple_cache_bytes = parse_ple_cache("SEPPIA_PLE_CACHE", v);
    }
    if (const std::string v = env::str("SEPPIA_DEVICE"); !v.empty()) {
        base.device_index = parse::number<int>("SEPPIA_DEVICE", v, v);
    }
    apply_env_enum("SEPPIA_PROFILE", base.preset, mem::parse,
                   "must be one of auto, 3090, 4090, 4090d, 5090, none");
    if (const std::string v = env::str("SEPPIA_QUANT"); !v.empty()) {
        apply_quant_spec("SEPPIA_QUANT", v, base.overrides);
    }
    if (const std::string v = env::str("SEPPIA_DENSE"); !v.empty()) {
        const std::string lo = parse::ascii_lower(parse::trim_ascii(v));
        if (lo == "native") {
            base.overrides.dense.reset();
            base.overrides.dense_repack = mem::DenseRepackMode::native;
        } else if (lo == "auto") {
            base.overrides.dense.reset();
            base.overrides.dense_repack = mem::DenseRepackMode::auto_pick;
        } else {
            const auto parsed = weights::parse_dense(lo);
            if (!parsed.has_value()) parse::fail("SEPPIA_DENSE", v, "unknown dense weight format");
            base.overrides.dense = *parsed;
            base.overrides.dense_repack = (*parsed == weights::QuantFormat::fp8)
                                              ? mem::DenseRepackMode::fp8
                                              : mem::DenseRepackMode::native;
        }
    }
    apply_env_named("SEPPIA_EXL3_DENSE", base.overrides.exl3_dense, weights::k_exl3_dense_names);
    apply_env_named("SEPPIA_DRAFT_QUANT", base.overrides.draft, k_drafter_quant_names);
    apply_env_named("SEPPIA_DRAFTER_QUANT", base.overrides.draft, k_drafter_quant_names);
    if (const std::string v = env::str("SEPPIA_KV"); !v.empty()) {
        base.overrides.kv = parse_kv_format("SEPPIA_KV", v, v);
    }
    if (const std::string v = env::str("SEPPIA_VISION_QUANT"); !v.empty()) {
        const auto parsed = mem::parse_vision(parse::ascii_lower(parse::trim_ascii(v)));
        if (!parsed.has_value()) {
            parse::fail("SEPPIA_VISION_QUANT", v, "unknown vision format");
        }
        base.overrides.vision = parsed->format;
    }
    if (const std::string v = env::str("SEPPIA_CTX"); !v.empty()) {
        base.overrides.ctx = parse_ctx_limit(v);
    }
    if (const std::string v = env::str("SEPPIA_PREFILL_CHUNK"); !v.empty()) {
        base.overrides.prefill_chunk_tokens = parse::number<int>("SEPPIA_PREFILL_CHUNK", v, v);
    }
    if (const std::string v = env::str("SEPPIA_DRAFTER"); !v.empty()) {
        if (parse::ascii_lower(v) == "auto") {
            base.overrides.drafter.reset();
        } else {
            const auto parsed = spec::parse(v);
            if (!parsed.has_value()) {
                parse::fail("SEPPIA_DRAFTER", v,
                            "must be one of auto, none, dspark, dflash2, mtp, suffix, hybrid");
            }
            base.overrides.drafter = *parsed;
        }
    }
    if (const std::string v = env::str("SEPPIA_DRAFTER_PATH"); !v.empty()) {
        base.drafter.weights_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_SHORTLIST"); !v.empty()) {
        base.drafter.shortlist_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_SUFFIX_CORPUS"); !v.empty()) {
        base.drafter.suffix_corpus_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_MIN_CONFIDENCE"); !v.empty()) {
        base.drafter.min_confidence = parse::number<float>("SEPPIA_MIN_CONFIDENCE", v, v);
        base.drafter.min_confidence_explicit = true;
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_TOKENS"); !v.empty()) {
        base.drafter.max_tokens = parse::number<int>("SEPPIA_DRAFT_TOKENS", v, v);
        base.drafter.max_tokens_explicit = true;
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_EXPERTS"); !v.empty()) {
        base.drafter.max_active_experts = parse::number<int>("SEPPIA_DRAFT_EXPERTS", v, v);
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_PROFILE"); !v.empty()) {
        base.drafter.expert_profile_path = os::path_from_utf8(v);
    }
    if (!env::str("SEPPIA_PROMPT_SKIP").empty()) {
        base.allow_prompt_skip = parse_env_bool("SEPPIA_PROMPT_SKIP");
    }
    if (const std::string v = env::str("SEPPIA_DFLASH2_VOCAB"); !v.empty()) {
        base.drafter.vocab_override =
            std::max(0, parse::number<int>("SEPPIA_DFLASH2_VOCAB", v, v));
    }
    if (const std::string v = env::str("SEPPIA_DFLASH2_HOST_CODEBOOKS"); !v.empty()) {
        if (parse::ascii_lower(parse::trim_ascii(v)) == "auto") {
            base.drafter.host_codebooks.reset();
        } else {
            base.drafter.host_codebooks = parse_env_bool("SEPPIA_DFLASH2_HOST_CODEBOOKS");
        }
    }
    if (!env::str("SEPPIA_DFLASH2_SUFFIX").empty()) {
        base.drafter.has_dflash2_suffix = parse_env_bool("SEPPIA_DFLASH2_SUFFIX");
    }
    if (const std::string v = env::str("SEPPIA_EMBED_HOST"); !v.empty()) {
        if (parse::ascii_lower(v) == "auto") {
            base.overrides.is_embed_host.reset();
        } else {
            base.overrides.is_embed_host = parse_env_bool("SEPPIA_EMBED_HOST");
        }
    }
    if (const std::string v = env::str("SEPPIA_VISION"); !v.empty()) {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(v));
        if (lower == "auto") {
            base.overrides.vision_preference = gpu::VisionPreference::auto_pick;
        } else if (lower == "resident") {
            base.overrides.vision_preference = gpu::VisionPreference::resident;
        } else if (lower == "dynamic") {
            base.overrides.vision_preference = gpu::VisionPreference::dynamic;
        } else {
            base.overrides.vision_preference = parse_env_bool("SEPPIA_VISION")
                                                   ? gpu::VisionPreference::enabled
                                                   : gpu::VisionPreference::off;
        }
    }
    if (!env::str("SEPPIA_VISION_RESIDENT").empty()) {
        base.prefer_vision_resident = parse_env_bool("SEPPIA_VISION_RESIDENT");
    }
    if (const std::string v = env::str("SEPPIA_VRAM_BUDGET"); !v.empty()) {
        base.vram_budget_bytes = parse_vram_budget("SEPPIA_VRAM_BUDGET", v);
    }
    if (const std::string v = env::str("SEPPIA_VRAM_RESERVE_MIB"); !v.empty()) {
        base.vram_reserve_bytes = parse_vram_reserve("SEPPIA_VRAM_RESERVE_MIB", v);
    }
    if (const std::string v = env::str("SEPPIA_VRAM_RESERVE"); !v.empty()) {
        base.vram_reserve_bytes =
            parse_unit_bytes("SEPPIA_VRAM_RESERVE", v, true, k_max_vram_budget_bytes);
    }
    if (const std::string v = env::str("SEPPIA_MOE_HOST_MB"); !v.empty()) {
        base.moe_host_bytes = parse_moe_host("SEPPIA_MOE_HOST_MB", v);
    }
    if (const std::string v = env::str("SEPPIA_MOE_HOST_BUDGET"); !v.empty()) {
        base.moe_host_bytes =
            parse_unit_auto_off_bytes("SEPPIA_MOE_HOST_BUDGET", v, k_max_ram_budget_bytes);
    }
    apply_env_named("SEPPIA_SPILL_MODE", base.spill_mode, k_spill_mode_names);
    if (!env::str("SEPPIA_LM_HEAD_Q6").empty()) {
        base.lm_head_q6 = parse_env_bool("SEPPIA_LM_HEAD_Q6");
    }
    if (const std::string v = env::str("SEPPIA_PEER_GPUS"); !v.empty()) {
        base.peer_gpu_ids = parse_peer_gpus("SEPPIA_PEER_GPUS", v);
    }
    if (!env::str("SEPPIA_VERIFY_PACK").empty()) {
        base.verify_pack = parse_env_bool("SEPPIA_VERIFY_PACK");
    }
    if (const std::string v = env::str("SEPPIA_LAYER_POLICY"); !v.empty()) {
        weights::validate_overrides_syntax(v);
        base.layer_policy_spec = v;
    }
    if (const std::string v = env::str("SEPPIA_QUANT_OVERRIDE_DIR"); !v.empty()) {
        base.weight_overrides.quant_override_dir = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_ABLATE"); !v.empty()) {
        base.edit.ablation_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_STEER"); !v.empty()) {
        base.edit.steer_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_STEER_SCALE"); !v.empty()) {
        base.edit.steer_scale = parse::number<float>("SEPPIA_STEER_SCALE", v, v);
    }
    if (const std::string v = env::str("SEPPIA_CONTROL_VECTOR"); !v.empty()) {
        append_control_vectors("SEPPIA_CONTROL_VECTOR", v, base.edit.control_vectors);
    }
    if (const std::string v = env::str("SEPPIA_CONTROL_VECTOR_LAYER_RANGE"); !v.empty()) {
        const auto [lo, hi] = parse_control_layer_range("SEPPIA_CONTROL_VECTOR_LAYER_RANGE", v);
        base.edit.control_layer_start = lo;
        base.edit.control_layer_end = hi;
    }
    if (const std::string v = env::str("SEPPIA_KV_HOST_BUDGET"); !v.empty()) {
        parse_host_budget(v, base.tier);
    }
    if (const std::string v = env::str("SEPPIA_KV_DISK_DIR"); !v.empty()) {
        const std::string_view trimmed = parse::trim_ascii(v);
        const std::string lo = parse::ascii_lower(trimmed);
        if (trimmed.empty() || is_off_token(lo)) {
            base.tier.disk_dir.reset();
            base.tier.disk_budget_bytes.reset();
        } else if (lo == "auto") {
            base.tier.disk_dir = default_kv_disk_dir();
        } else {
            base.tier.disk_dir = os::path_from_utf8(trimmed);
        }
    }
    if (const std::string v = env::str("SEPPIA_KV_DISK_BUDGET"); !v.empty()) {
        base.tier.disk_budget_bytes = parse_disk_budget("SEPPIA_KV_DISK_BUDGET", v);
    }
    if (const std::string v = env::str("SEPPIA_MIN_PARK_TOKENS"); !v.empty()) {
        base.tier.min_park_tokens = parse::number<int>("SEPPIA_MIN_PARK_TOKENS", v, v);
    }
    if (!env::str("SEPPIA_CUDA_GRAPHS").empty()) {
        base.use_cuda_graphs = parse_env_bool("SEPPIA_CUDA_GRAPHS");
    }
    if (!env::str("SEPPIA_STRICT_FASTPATH").empty()) {
        base.strict_fastpath = parse_env_bool("SEPPIA_STRICT_FASTPATH");
    }
    if (!env::str("SEPPIA_MULTI_SLOT_SPEC").empty()) {
        base.use_multi_slot_spec = parse_env_bool("SEPPIA_MULTI_SLOT_SPEC");
    }
    if (!env::str("SEPPIA_KV_GROW").empty()) {
        base.kv_grow = parse_env_bool("SEPPIA_KV_GROW");
    }
    if (const std::string v = env::str("SEPPIA_KV_POOL_TOKENS"); !v.empty()) {
        const std::string_view trimmed = parse::trim_ascii(v);
        if (is_off_token(trimmed)) {
            base.kv_pool_tokens.reset();
        } else {
            base.kv_pool_tokens = parse::number<int>("SEPPIA_KV_POOL_TOKENS", v, trimmed);
        }
    }
    if (const std::string v = env::str("SEPPIA_KV_POOL_FLOOR_TOKENS"); !v.empty()) {
        base.kv_pool_floor_tokens =
            parse::number<int>("SEPPIA_KV_POOL_FLOOR_TOKENS", v, parse::trim_ascii(v));
    }
    if (const std::string v = env::str("SEPPIA_KV_RESIDENT"); !v.empty()) {
        parse_kv_resident("SEPPIA_KV_RESIDENT", v, base.kv_resident_mode,
                          base.kv_resident_tokens);
    }
    if (!env::str("SEPPIA_PRUNED_UNEMBED").empty()) {
        base.use_pruned_unembed = parse_env_bool("SEPPIA_PRUNED_UNEMBED");
    }
    if (const std::string v = env::str("SEPPIA_MAX_BATCH"); !v.empty()) {
        if (parse::ascii_lower(parse::trim_ascii(v)) == "auto") {
            base.max_batch_slots = 0;
        } else {
            base.max_batch_slots = parse::number<int>("SEPPIA_MAX_BATCH", v, v);
        }
    }
    if (const std::string v = env::str("SEPPIA_CHECKPOINT_SLOTS"); !v.empty()) {
        base.checkpoint_slots = parse_checkpoint_slots("SEPPIA_CHECKPOINT_SLOTS", v);
    }
    if (const std::string v = env::str("SEPPIA_CACHE_ISOLATION"); !v.empty()) {
        const auto parsed = tier::parse_cache_isolation(parse::ascii_lower(parse::trim_ascii(v)));
        if (!parsed.has_value()) {
            throw std::invalid_argument("SEPPIA_CACHE_ISOLATION must be global, tenant, or off");
        }
        base.cache_isolation = *parsed;
    }
    if (const std::string v = env::str("SEPPIA_ITL_TARGET_MS"); !v.empty()) {
        base.itl_target_ms = parse::number<int>("SEPPIA_ITL_TARGET_MS", v, v);
    }
    if (const std::string v = env::str("SEPPIA_KV_IDLE_RECLAIM_MS"); !v.empty()) {
        base.kv_idle_reclaim_ms = parse::number<int>("SEPPIA_KV_IDLE_RECLAIM_MS", v, v);
    }
    apply_env_named("SEPPIA_L2_HINTS", base.overrides.paths.l2_evict_first, k_l2_hint_names);
    apply_env_named("SEPPIA_PDL", base.overrides.paths.pdl, k_pdl_names);
    apply_env_named("SEPPIA_MOE_MMA", base.overrides.paths.moe_mma, k_moe_mma_names);
    return base;
}

void validate_options(const Options& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("--device must be non-negative");
    }
    if (options.max_batch_slots < 0 || options.max_batch_slots > 64) {
        throw std::invalid_argument("--max-batch must be in [0, 64] (0 = auto)");
    }
    if (options.checkpoint_slots && (*options.checkpoint_slots < 0 || *options.checkpoint_slots > 32)) {
        throw std::invalid_argument("--checkpoint-slots must be auto or 0..32");
    }
    if (options.itl_target_ms < 0) {
        throw std::invalid_argument("--itl-target-ms must be non-negative");
    }
    if (options.kv_idle_reclaim_ms < 0) {
        throw std::invalid_argument("--kv-idle-reclaim-ms must be non-negative");
    }
    if (options.cache_isolation != tier::CacheIsolation::global &&
        options.cache_isolation != tier::CacheIsolation::tenant &&
        options.cache_isolation != tier::CacheIsolation::off) {
        throw std::invalid_argument("--cache-isolation must be global, tenant, or off");
    }
    if (options.vram_budget_bytes > k_max_vram_budget_bytes) {
        throw std::invalid_argument("--vram-budget exceeds maximum allowed bound");
    }
    if (options.vram_reserve_bytes.has_value() &&
        *options.vram_reserve_bytes > k_max_vram_budget_bytes) {
        throw std::invalid_argument("--vram-reserve exceeds maximum allowed bound");
    }
    if (options.moe_host_bytes.has_value() && *options.moe_host_bytes > k_max_ram_budget_bytes) {
        throw std::invalid_argument("--moe-host-budget exceeds maximum allowed bound");
    }
    if (options.ple_cache_bytes.has_value() && *options.ple_cache_bytes > k_max_ram_budget_bytes) {
        throw std::invalid_argument("--ple-cache exceeds maximum allowed bound");
    }
    if (options.vision_path.has_value() &&
        options.overrides.vision_preference == gpu::VisionPreference::off) {
        throw std::invalid_argument("--vision-path cannot be combined with --vision off");
    }
    if (options.layer_policy_spec.has_value()) {
        weights::validate_overrides_syntax(*options.layer_policy_spec);
    }
    std::unordered_set<int> peer_seen;
    for (int pid : options.peer_gpu_ids) {
        if (pid < 0) throw std::invalid_argument("--peer-gpus indices must be non-negative");
        if (pid == options.device_index) {
            throw std::invalid_argument("--peer-gpus must not include primary --device");
        }
        if (!peer_seen.insert(pid).second) {
            throw std::invalid_argument("--peer-gpus contains duplicate device id");
        }
    }
    std::unordered_set<int> reclaim_seen;
    for (const auto& [card, bytes] : options.plan_reclaim_bytes) {
        if (card < 0) throw std::invalid_argument("--plan-reclaim card index must be non-negative");
        if (bytes > k_max_vram_budget_bytes) {
            throw std::invalid_argument("--plan-reclaim exceeds maximum allowed bound");
        }
        if (!reclaim_seen.insert(card).second) {
            throw std::invalid_argument("--plan-reclaim contains duplicate card index");
        }
    }
    if (options.overrides.kv.has_value() && !kv::is_supported_format(*options.overrides.kv)) {
        throw std::invalid_argument("unsupported KV format (supported: " +
                                    std::string(kv::k_supported_format_list) + ")");
    }
    if (options.kv_resident_mode == gpu::KvResidentMode::fixed) {
        if (options.kv_resident_tokens <= 0) {
            throw std::invalid_argument("--kv-resident tokens must be positive");
        }
        if (options.overrides.kv.has_value() && kv::is_sealed(*options.overrides.kv)) {
            throw std::invalid_argument("--kv-resident cannot be combined with sealed KV format");
        }
    }
    if (options.kv_pool_tokens.has_value() && *options.kv_pool_tokens < k_min_ctx_tokens) {
        throw std::invalid_argument("kv_pool_tokens must be >= 16");
    }
    if (options.kv_pool_floor_tokens < 0) {
        throw std::invalid_argument("kv_pool_floor_tokens must be non-negative");
    }
    if (options.kv_pool_tokens.has_value() &&
        options.kv_pool_floor_tokens > *options.kv_pool_tokens) {
        throw std::invalid_argument("kv_pool_floor_tokens must be <= kv_pool_tokens");
    }
    if (options.overrides.ctx.has_value() && !options.overrides.ctx->is_uncapped_auto() &&
        options.overrides.ctx->tokens < k_min_ctx_tokens) {
        throw std::invalid_argument("--ctx tokens must be >= 16");
    }
    if (options.overrides.prefill_chunk_tokens.has_value() &&
        *options.overrides.prefill_chunk_tokens <= 0) {
        throw std::invalid_argument("--prefill-chunk must be positive");
    }
    if (options.overrides.draft || options.drafter.weight_format_explicit) {
        const auto df = options.overrides.draft.value_or(options.drafter.weight_format);
        if (df != weights::QuantFormat::int4 && df != weights::QuantFormat::int8 &&
            df != weights::QuantFormat::bf16) {
            throw std::invalid_argument("--quant drafter=... must be int4, int8, or bf16");
        }
    }
    if (options.drafter.weights_path.has_value()) {
        const auto& p = *options.drafter.weights_path;
        if (options.overrides.drafter == spec::Kind::none) {
            throw std::invalid_argument("--drafter-path cannot be used with --drafter none");
        }
        std::error_code ec;
        if (p.empty() || !std::filesystem::exists(p, ec)) {
            throw std::invalid_argument("--drafter-path does not exist: " + os::path_utf8(p));
        }
    }
    if (!std::isfinite(options.drafter.min_confidence) ||
        options.drafter.min_confidence < 0.0f || options.drafter.min_confidence > 1.0f) {
        throw std::invalid_argument("--min-confidence must be in [0, 1]");
    }
    if (options.drafter.max_tokens < 1 || options.drafter.max_tokens > k_max_draft_tokens) {
        throw std::invalid_argument("--draft-tokens must be in [1, 16]");
    }
    if (options.drafter.max_active_experts != 0 &&
        (options.drafter.max_active_experts < 3 || options.drafter.max_active_experts > 128)) {
        throw std::invalid_argument("--draft-experts must be 0 or in [3, 128]");
    }
    if (options.drafter.expert_profile_path.has_value()) {
        const auto& p = *options.drafter.expert_profile_path;
        std::error_code ec;
        if (p.empty() || !std::filesystem::is_regular_file(p, ec)) {
            throw std::invalid_argument("--draft-profile does not exist: " + os::path_utf8(p));
        }
        std::ifstream f(p);
        if (!f) {
            throw std::invalid_argument("--draft-profile cannot be opened: " + os::path_utf8(p));
        }
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::string_view trimmed = parse::trim_ascii(content);
        if (trimmed.empty()) {
            throw std::invalid_argument("--draft-profile is empty");
        }
        std::vector<int> ids;
        if (trimmed.front() == '[' || trimmed.front() == '{') {
            nlohmann::json j;
            try {
                j = parse::json_checked<nlohmann::json>(trimmed);
            } catch (const std::exception& e) {
                throw std::invalid_argument(std::string("--draft-profile invalid JSON: ") +
                                            e.what());
            }
            const nlohmann::json* arr = nullptr;
            if (j.is_array()) {
                arr = &j;
            } else if (j.is_object() && j.contains("experts") && j["experts"].is_array()) {
                arr = &j["experts"];
            }
            if (arr == nullptr || arr->empty()) {
                throw std::invalid_argument("--draft-profile missing expert ID list");
            }
            for (const auto& elem : *arr) {
                if (!elem.is_number_integer()) {
                    throw std::invalid_argument("--draft-profile non-integer expert ID");
                }
                ids.push_back(elem.get<int>());
            }
        } else {
            std::size_t pos = 0;
            while (pos < trimmed.size()) {
                while (pos < trimmed.size() &&
                       (trimmed[pos] == ' ' || trimmed[pos] == '\t' || trimmed[pos] == '\r' ||
                        trimmed[pos] == '\n' || trimmed[pos] == ',')) {
                    ++pos;
                }
                if (pos >= trimmed.size()) break;
                std::size_t end = pos;
                while (end < trimmed.size() && trimmed[end] != ' ' && trimmed[end] != '\t' &&
                       trimmed[end] != '\r' && trimmed[end] != '\n' && trimmed[end] != ',') {
                    ++end;
                }
                ids.push_back(parse::number<int>("--draft-profile",
                                                 trimmed.substr(pos, end - pos),
                                                 trimmed.substr(pos, end - pos)));
                pos = end;
            }
        }
        if (ids.empty()) {
            throw std::invalid_argument("--draft-profile contains no expert IDs");
        }
        std::unordered_set<int> seen;
        seen.reserve(ids.size());
        for (int id : ids) {
            if (id < 0 || id >= 128) {
                throw std::invalid_argument("--draft-profile expert ID out of range [0, 128)");
            }
            if (!seen.insert(id).second) {
                throw std::invalid_argument("--draft-profile contains duplicate expert ID");
            }
        }
        if (options.drafter.max_active_experts > 0 &&
            static_cast<int>(ids.size()) < options.drafter.max_active_experts) {
            throw std::invalid_argument("--draft-profile has fewer IDs than --draft-experts");
        }
    }
    if (options.tier.min_park_tokens < 0) {
        throw std::invalid_argument("--min-park-tokens must be non-negative");
    }
    if (options.tier.host_mode == tier::HostMode::fixed_bytes &&
        (options.tier.host_budget_bytes == 0 ||
         options.tier.host_budget_bytes > k_max_ram_budget_bytes)) {
        throw std::invalid_argument(
            "--kv-host-budget must be in (0, 16384gb] for fixed_bytes mode");
    }
    if (options.tier.disk_budget_bytes.has_value() &&
        (*options.tier.disk_budget_bytes == 0 ||
         *options.tier.disk_budget_bytes > k_max_disk_budget_bytes)) {
        throw std::invalid_argument("--kv-disk-budget must be in (0, 65536gb] when set");
    }
    if (!std::isfinite(options.edit.steer_scale)) {
        throw std::invalid_argument("--steer-scale must be finite");
    }
    for (const weights::edit::ControlVector& cv : options.edit.control_vectors) {
        if (cv.path.empty()) {
            throw std::invalid_argument("--control-vector: path must be non-empty");
        }
        if (!std::isfinite(cv.scale)) {
            throw std::invalid_argument("--control-vector: scale must be finite");
        }
    }
    if (options.edit.control_layer_start > 0 && options.edit.control_layer_end > 0 &&
        options.edit.control_layer_start > options.edit.control_layer_end) {
        throw std::invalid_argument("--control-vector-layer-range start layer must be <= end layer");
    }
    for (const LoraAdapterSpec& lora : options.loras) {
        if (lora.path.empty()) {
            throw std::invalid_argument("--lora path must be non-empty");
        }
        if (!std::isfinite(lora.strength)) {
            throw std::invalid_argument("--lora scale must be finite");
        }
    }
    for (const std::filesystem::path& extra : options.extra_weights) {
        if (extra.empty()) {
            throw std::invalid_argument("--extra-weights path must be non-empty");
        }
        std::error_code ec;
        if (!std::filesystem::exists(extra, ec)) {
            throw std::invalid_argument("--extra-weights path does not exist: " +
                                        os::path_utf8(extra));
        }
    }
}

weights::Policy resolve_weight_policy(const Options& options, weights::QuantFormat base_dense,
                                      bool is_embed_host, const ModelConfig& model) {
    const ModelConfig eff_model =
        model.num_layers > 0 ? model : ModelConfig::inkling2_mini();
    weights::LayerOverrides eff_overrides = options.weight_overrides;
    if (options.layer_policy_spec.has_value()) {
        auto saved_dir = eff_overrides.quant_override_dir;
        eff_overrides = weights::parse_overrides(*options.layer_policy_spec, eff_model);
        if (!eff_overrides.quant_override_dir.has_value()) {
            eff_overrides.quant_override_dir = std::move(saved_dir);
        }
    }
    if (options.lm_head_q6 && !eff_overrides.head.has_value()) {
        eff_overrides.head = weights::QuantFormat::q6_k;
    }
    return weights::resolve(base_dense, is_embed_host, eff_overrides, eff_model);
}

ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts,
                                const ModelConfig& model) {
    validate_options(options);
    const std::optional<std::size_t> vram_budget =
        options.vram_budget_bytes > 0 ? std::optional<std::size_t>(options.vram_budget_bytes)
                                      : std::nullopt;
    const mem::Profile profile =
        mem::pick(facts, options.preset, options.overrides, model, vram_budget);
    if (options.drafter.suffix_corpus_path.has_value() && profile.drafter == spec::Kind::none) {
        throw std::invalid_argument(
            "--suffix-corpus needs a drafter: use --drafter auto|suffix|hybrid|dflash2, "
            "not --drafter none or --profile none");
    }
    const weights::Policy policy =
        resolve_weight_policy(options, profile.precision.dense, profile.is_embed_host, model);
    spec::SpecMode spec_mode = spec::SpecMode::auto_pick;
    if (const std::string v = env::str("SEPPIA_SPEC_MODE"); !v.empty()) {
        const auto parsed = spec::parse_spec_mode(v);
        if (!parsed.has_value()) {
            parse::fail("SEPPIA_SPEC_MODE", v, "must be one of auto, loopy, fixed");
        }
        spec_mode = *parsed;
    }
    return ResolvedOptions{options, profile, policy, spec_mode};
}

std::optional<std::filesystem::path> discover_drafter_path(const ResolvedOptions& resolved,
                                                           const models::DetectedModel& detected,
                                                           bool has_drafter, bool has_native_mtp) {
    const Options& options = resolved.options;
    if (options.drafter.weights_path.has_value() && !options.drafter.weights_path->empty()) {
        return options.drafter.weights_path;
    }
    if (!has_drafter || resolved.profile.drafter == spec::Kind::none) {
        return std::nullopt;
    }
    const models::Family* fam = models::find_family(detected.family);
    const std::optional<spec::Kind> requested = options.overrides.drafter;
    const bool allow_dflash2 = !requested.has_value() || *requested == spec::Kind::dflash2 ||
                               *requested == spec::Kind::hybrid;
    if (allow_dflash2) {
        const spec::dflash2::ArchMatcherFn arch_matcher = fam != nullptr ? fam->matches_arch : nullptr;
        if (auto path = spec::dflash2::discover_checkpoint(options.model_path, &detected.config,
                                                           arch_matcher);
            path.has_value()) {
            return path;
        }
    }
    const bool allow_sidecar = !has_native_mtp &&
                               (!requested.has_value() || *requested == spec::Kind::mtp ||
                                *requested == spec::Kind::dspark ||
                                *requested == spec::Kind::hybrid);
    if (allow_sidecar) {
        if (auto path = models::discover_sidecar_drafter(detected.family, options.model_path);
            path.has_value()) {
            return path;
        }
    }
    return std::nullopt;
}

models::FootprintProbeInput make_footprint_probe_input(const ResolvedOptions& resolved,
                                                        const models::DetectedModel& detected,
                                                        bool has_drafter) {
    const Options& options = resolved.options;
    const bool has_embedded_mtp =
        detected.config.has_mtp || detected.config.num_nextn_predict_layers > 0;
    std::optional<std::filesystem::path> drafter_path =
        discover_drafter_path(resolved, detected, has_drafter, has_embedded_mtp);
    std::vector<lora::File> probe_loras;
    probe_loras.reserve(options.loras.size());
    for (const LoraAdapterSpec& lora : options.loras) {
        probe_loras.push_back({lora.path, lora.strength});
    }
    return models::FootprintProbeInput{
        .model_path = options.model_path,
        .vision_path = options.vision_path,
        .host_table_path = options.ple_path,
        .drafter_path = std::move(drafter_path),
        .probe_draft_footprint = &spec::dflash2::probe_draft_footprint,
        .extra_weights = options.extra_weights,
        .loras = std::move(probe_loras),
        .config = detected.config,
        .profile = resolved.profile,
        .has_drafter = has_drafter,
        .use_pruned_unembed = options.use_pruned_unembed,
        .drafter_vocab_override = options.drafter.vocab_override,
        .dense_repack = options.overrides.dense_repack,
        .weight_policy = resolved.weight_policy,
    };
}

DrafterResolution resolve_drafter(const ResolvedOptions& resolved,
                                  const models::DetectedModel& detected,
                                  const spec::Settings& draft_settings, bool has_dflash2_path,
                                  bool has_native_mtp, bool has_shared_embed,
                                  bool dropped_for_vram) {
    const std::optional<spec::Kind> requested = resolved.options.overrides.drafter;
    if (requested.has_value() && *requested == spec::Kind::none) {
        return {spec::Kind::none, {}};
    }
    if (!requested.has_value() && resolved.profile.drafter == spec::Kind::none) {
        return {spec::Kind::none, "profile none"};
    }
    if (!requested.has_value() && dropped_for_vram) {
        return {spec::Kind::none, "insufficient VRAM"};
    }
    const auto is_neural_drafter = [](spec::Kind k) noexcept {
        return k == spec::Kind::dspark || k == spec::Kind::dflash2 || k == spec::Kind::mtp ||
               k == spec::Kind::hybrid;
    };
    spec::Kind kind = requested.value_or(resolved.profile.drafter);
    std::string off_reason;
    if (!requested.has_value() && kind != spec::Kind::none) {
        if (has_dflash2_path) {
            kind = spec::Kind::dflash2;
        } else {
            const models::Family* fam = models::find_family(detected.family);
            spec::Kind path_kind = spec::Kind::none;
            const bool has_path =
                draft_settings.weights_path.has_value() && !draft_settings.weights_path->empty();
            if (fam != nullptr && fam->drafter_for_path != nullptr && has_path) {
                try {
                    path_kind = fam->drafter_for_path(*draft_settings.weights_path);
                } catch (const std::runtime_error&) {
                    path_kind = spec::Kind::none;
                }
            }
            spec::Kind family_default = spec::Kind::none;
            if (path_kind != spec::Kind::none) {
                family_default = path_kind;
            } else if (fam != nullptr && fam->caps.default_drafter != spec::Kind::none) {
                if (!fam->caps.default_drafter_requires_mtp || has_native_mtp) {
                    family_default = fam->caps.default_drafter;
                }
            }
            if (family_default != spec::Kind::none) {
                kind = family_default;
            } else if (is_neural_drafter(kind)) {
                kind = spec::Kind::none;
                off_reason = has_path ? "unsupported drafter" : "no drafter found";
            }
        }
    }
    if (kind == spec::Kind::dflash2 && has_dflash2_path && draft_settings.has_dflash2_suffix) {
        kind = spec::Kind::hybrid;
    }
    if (draft_settings.suffix_corpus_path.has_value() &&
        (kind == spec::Kind::dflash2 || kind == spec::Kind::dspark || kind == spec::Kind::mtp)) {
        kind = spec::Kind::hybrid;
    }
    if (!has_shared_embed && is_neural_drafter(kind)) {
        kind = spec::Kind::none;
        off_reason = "no shared embeddings";
    }
    return {kind, std::move(off_reason)};
}

mem::PlanRequest make_plan_request(const ResolvedOptions& resolved, bool has_drafter) {
    mem::PlanRequest req{};
    req.ctx = resolved.profile.ctx;
    req.is_max_batch_explicit = resolved.options.max_batch_slots > 0;
    req.max_batch_slots =
        req.is_max_batch_explicit ? resolved.options.max_batch_slots : 64;
    req.max_decode_m = has_drafter ? mem::default_warm_graph_profile(true).max_decode_m : 1;
    req.kv_format = resolved.profile.precision.kv;
    req.is_kv_format_explicit = resolved.options.overrides.kv.has_value();
    req.kv_grow = resolved.options.kv_grow;
    req.kv_resident_mode = resolved.options.kv_resident_mode;
    req.kv_resident_tokens = resolved.options.kv_resident_tokens;
    req.kv_pool_tokens = resolved.options.kv_pool_tokens;
    req.kv_pool_floor_tokens = resolved.options.kv_pool_floor_tokens;
    req.kv_host_mode = resolved.options.tier.host_mode;
    req.kv_host_budget_bytes = resolved.options.tier.host_budget_bytes;
    if (resolved.options.vram_budget_bytes > 0) {
        req.vram_budget_bytes = resolved.options.vram_budget_bytes;
    }
    req.vram_reserve_bytes = resolved.options.vram_reserve_bytes;
    req.moe_host_bytes = resolved.options.moe_host_bytes;
    req.spill_mode = resolved.options.spill_mode;
    req.lm_head_q6 = resolved.weight_policy.head == weights::QuantFormat::q6_k &&
                     (resolved.options.lm_head_q6 ||
                      resolved.profile.precision.dense != weights::QuantFormat::q6_k);
    req.has_dynamic_moe_lora = std::any_of(
        resolved.options.loras.begin(), resolved.options.loras.end(),
        [](const LoraAdapterSpec& l) noexcept { return l.mode == LoraMode::dynamic; });
    req.is_embed_host = resolved.options.overrides.is_embed_host;
    if (resolved.profile.vision_mode == gpu::VisionMode::off) {
        req.vision_preference = gpu::VisionPreference::off;
    } else if (resolved.options.overrides.vision_preference != gpu::VisionPreference::auto_pick) {
        req.vision_preference = resolved.options.overrides.vision_preference;
    } else if (resolved.options.vision_path.has_value() && !resolved.options.vision_path->empty()) {
        req.vision_preference = gpu::VisionPreference::enabled;
    } else {
        req.vision_preference = gpu::VisionPreference::auto_pick;
    }
    req.has_drafter = has_drafter;
    req.dense_repack = resolved.options.overrides.dense_repack;
    req.ple_io = resolved.options.ple_io;
    req.ple_cache_bytes = resolved.options.ple_cache_bytes;
    req.peer_gpu_ids = resolved.options.peer_gpu_ids;
    req.reclaim_bytes = resolved.options.plan_reclaim_bytes;
    req.use_cuda_graphs = resolved.options.use_cuda_graphs;
    req.charge_park_bounce = resolved.options.cache_isolation != tier::CacheIsolation::off &&
                             resolved.options.tier.host_mode != tier::HostMode::disabled;
    req.charge_blas_workspace = true;
    return req;
}

models::RuntimeConfig plan_runtime_config(const PlannedMemory& selection,
                                          bool allow_pruned_unembed, bool enable_multi_shape) {
    if (selection.resolved.options.kv_grow && !selection.vmm_supported) {
        static std::once_flag vmm_warn_once;
        std::call_once(vmm_warn_once, [] {
            log::info("cuda: VMM unavailable on device (e.g. Windows TCC); disabling --kv-grow "
                      "and using contiguous cudaMalloc fallback");
        });
        perf::state().note("vmm_fallback",
                           "cuda: VMM unavailable on device; disabled --kv-grow");
    }
    if (selection.drafter_measurement_deferred) {
        throw std::runtime_error("DFlash2 placement requires a runtime measurement provider");
    }
    selection.sources.revalidate();
    const ResolvedOptions& resolved = selection.resolved;
    const mem::MemoryPlan& memory_plan = selection.plan;
    models::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.host_table_path = resolved.options.ple_path;
    cfg.drafter_path = resolved.options.drafter.weights_path;
    cfg.ple_io = (memory_plan.resolved_ple_io != PleIoPreference::auto_pick)
                     ? memory_plan.resolved_ple_io
                     : resolved.options.ple_io;
    cfg.ple_cache_bytes = resolved.options.ple_cache_bytes;
    cfg.loras.reserve(resolved.options.loras.size());
    for (const LoraAdapterSpec& lora : resolved.options.loras) {
        cfg.loras.push_back({lora.path, lora.strength});
    }
    cfg.vision_mode = memory_plan.vision_mode;
    if (cfg.vision_mode != gpu::VisionMode::off && selection.footprint.vision_bytes) {
        cfg.vision_layout = vision::Layout{selection.footprint.vision_bytes,
                                                       selection.footprint.vision_dynamic_peak_bytes,
                                                       resolved.profile.precision.vision};
    }
    cfg.is_vision_explicit =
        (resolved.options.overrides.vision_preference != gpu::VisionPreference::auto_pick &&
         resolved.options.overrides.vision_preference != gpu::VisionPreference::off) ||
        (resolved.options.vision_path.has_value() && !resolved.options.vision_path->empty());
    cfg.allow_prompt_skip = resolved.options.allow_prompt_skip;
    cfg.model = selection.detected.config;
    cfg.facts = selection.facts;
    cfg.profile = resolved.profile;
    if (memory_plan.pool.prefill_chunk_tokens > 0) {
        cfg.profile.prefill_chunk_tokens = memory_plan.pool.prefill_chunk_tokens;
    }
    cfg.policy = resolved.weight_policy;
    cfg.memory_plan = memory_plan;
    cfg.has_user_vram_limit = resolved.options.vram_budget_bytes > 0 ||
                              resolved.options.vram_reserve_bytes.has_value();
    cfg.has_explicit_vram_reserve = resolved.options.vram_reserve_bytes.has_value();
    if (cfg.has_user_vram_limit && memory_plan.cards.empty()) {
        throw std::invalid_argument("runtime: missing planned VRAM floor");
    }
    cfg.vram_floor_bytes =
        !memory_plan.cards.empty() ? memory_plan.cards[0].vram_floor_bytes : std::size_t{0};
    const bool is_wddm = memory_plan.is_wddm || selection.facts.is_wddm;
    const std::size_t raw_steady_floor = mem::steady_floor_bytes(
        is_wddm, selection.facts.vram_bytes, resolved.options.vram_reserve_bytes);
    cfg.steady_vram_floor_bytes =
        cfg.vram_floor_bytes > 0 ? std::min(cfg.vram_floor_bytes, raw_steady_floor)
                                 : raw_steady_floor;
    const int ctx_tokens =
        memory_plan.pool.kv.ctx_tokens > 0
            ? memory_plan.pool.kv.ctx_tokens
            : (resolved.profile.ctx.is_uncapped_auto()
                   ? (cfg.model.max_position_embeddings > 0 ? cfg.model.max_position_embeddings
                                                            : 65536)
                   : resolved.profile.ctx.tokens);
    cfg.max_ctx_tokens = ctx_tokens;
    const int64_t kv_cap_tokens64 = memory_plan.pool.kv.reserved_capacity_tokens();
    const int kv_cap_tokens =
        kv_cap_tokens64 > 0 ? checked::narrow<int>(kv_cap_tokens64) : ctx_tokens;
    cfg.cap_ctx_tokens = std::max(ctx_tokens, kv_cap_tokens);
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    cfg.use_pruned_unembed = allow_pruned_unembed;
    cfg.kv_grow = resolved.options.kv_grow && selection.vmm_supported &&
                  selection.footprint.supports_kv_grow();
    cfg.enable_spec = selection.has_drafter() || enable_multi_shape;
    cfg.extra_weights = resolved.options.extra_weights;
    cfg.verify_pack = resolved.options.verify_pack;
    return cfg;
}

namespace {

bool requires_drafter(const Options& options) {
    const spec::Settings& s = options.drafter;
    return (options.overrides.drafter && *options.overrides.drafter != spec::Kind::none) ||
           options.overrides.draft || s.weights_path || s.weight_format_explicit ||
           s.host_codebooks || s.max_tokens_explicit || s.suffix_corpus_path || s.shortlist_path ||
           s.max_active_experts > 0 || s.expert_profile_path || s.vocab_override > 0 ||
           s.min_confidence_explicit || s.tree_mode != spec::TreeMode::auto_pick || s.tree_nodes > 0;
}

mem::MemoryPlan place_dflash2(const PlanHardware& hw, mem::ModelFootprint& fp,
                              const mem::PlanRequest& req, const spec::Settings& settings,
                              int target_vocab, const spec::dflash2::Config& config) {
    const auto limit = req.context_limit(fp, hw.devices.front().total_vram_bytes);
    spec::dflash2::PlacementInput input{
        .drafter_path = *settings.weights_path,
        .facts = hw.devices.front().facts,
        .unembed = fp.drafter.unembed,
        .target_vocab = target_vocab,
        .max_ctx_tokens = limit.tokens,
        .host_codebooks = settings.host_codebooks,
        .max_tokens = settings.max_tokens_explicit ? settings.max_tokens : 0,
        .vocab_override = settings.vocab_override,
    };
    if (req.lm_head_q6 && fp.lm_head_q6_bytes > 0 && fp.lm_head_q6_bytes < fp.lm_head_bytes) {
        input.unembed = {.rows = fp.drafter.unembed.rows,
                         .cols = fp.drafter.unembed.cols,
                         .format = weights::QuantFormat::q6_k};
    }
    fp.drafter.storage = {};
    const int cap = std::min(limit.tokens, input.full_ring_cap);
    mem::MemoryPlan rejected{};
    const bool can_host_embed = fp.supports_embed_host && fp.embed_bytes > 0;
    const bool measure_host_embed =
        can_host_embed && (!req.is_embed_host.has_value() || *req.is_embed_host);
    const bool measure_gpu_embed =
        !req.is_embed_host.has_value() || !*req.is_embed_host || !can_host_embed;
    for (const auto format : spec::dflash2_formats(settings.weight_format,
                                                   settings.weight_format_explicit)) {
        input.format = format;
        std::vector<spec::Placement> choices;
        if (measure_gpu_embed) {
            input.embed_on_host = false;
            auto gpu_choices = hw.measure_drafter(input);
            choices.insert(choices.end(), gpu_choices.begin(), gpu_choices.end());
        }
        if (measure_host_embed) {
            input.embed_on_host = true;
            auto host_choices = hw.measure_drafter(input);
            choices.insert(choices.end(), host_choices.begin(), host_choices.end());
        }
        if (choices.empty()) continue;
        const bool has_host_embed_choices =
            std::ranges::any_of(choices, &spec::Placement::embed_on_host);
        fp.drafter.choices = std::move(choices);
        auto plan = mem::plan(hw.devices, hw.host, fp, req);
        if (limit.is_auto() && config.has_full_attention_layer() &&
            (!plan.is_feasible || plan.pool.kv.ctx_tokens < cap)) {
            auto trial = req;
            mem::MemoryPlan resized_best{};
            const mem::Interval span{k_min_ctx_tokens, cap, true};
            const auto fits_tokens = [&](int tokens) {
                trial.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, tokens};
                for (auto& choice : fp.drafter.choices) {
                    choice = spec::dflash2::resize_placement(config, choice, tokens);
                }
                auto resized = mem::plan(hw.devices, hw.host, fp, trial);
                if (resized.is_feasible && resized.pool.kv.ctx_tokens == tokens) {
                    resized_best = std::move(resized);
                    return true;
                }
                return false;
            };
            const auto best_tokens = mem::largest_fitting({&span, 1}, fits_tokens);
            if (best_tokens) {
                plan = std::move(resized_best);
            } else if (plan.is_feasible) {
                throw std::logic_error("DFlash2: no feasible ring for the fitted context");
            }
        }
        if (!plan.is_feasible) {
            if (rejected.reject_reason.empty()) rejected = std::move(plan);
            continue;
        }
        const auto& choice = plan.drafter_placement;
        if (!choice || choice->format != format ||
            (input.host_codebooks && choice->host_codebooks != *input.host_codebooks) ||
            ((has_host_embed_choices || !plan.is_embed_host) &&
             choice->embed_on_host != plan.is_embed_host)) {
            throw std::logic_error("DFlash2: selected placement differs from request");
        }
        return plan;
    }
    if (fp.drafter.choices.empty()) {
        rejected.reject_reason = "DFlash2: unsupported " +
                                 std::string(weights::name_of(settings.weight_format)) + " layout";
    }
    return rejected;
}

}  // namespace

uint64_t PlanHardware::snapshot_id() const noexcept {
    uint64_t id = math::k_fnv1a64_offset;
    const auto mix = [&](auto value) { id = math::hash_combine(id, static_cast<uint64_t>(value)); };
    for (const auto& device : devices) {
        mix(device.device_id);
        mix(device.total_vram_bytes);
        mix(device.cuda_free_bytes);
        mix(device.has_nvml_free);
        if (device.has_nvml_free) mix(device.nvml_free_bytes);
        mix(device.vmm_granularity_bytes);
        mix(device.supports_p2p_to_primary);
        mix(device.supports_nvfp4_gemm);
        mix(device.is_unified_memory);
        mix(device.is_wddm);
    }
    mix(vmm_supported);
    mix(host.mem.total_bytes);
    mix(host.mem.available_bytes);
    mix(host.mem.commit_available_bytes);
    mix(host.mem.reclaimable_ws_bytes);
    mix(host.pinned_bytes);
    mix(host.pin_limit_bytes);
    mix(host.pin_headroom_bytes);
    mix(host.page_bytes);
    mix(host.has_pin_limit_override);
    mix(host.is_windows);
    mix(host.is_wddm_host);
    mix(host.supports_avx2);
    mix(host.usable_physical_cores);
    mix(host.platform_pin_budget_bytes.has_value());
    if (host.platform_pin_budget_bytes.has_value()) mix(*host.platform_pin_budget_bytes);
    return id;
}

PlannedMemory plan_model_memory(const Options& options, models::DetectedModel detected,
                                   const PlanHardware& hardware, bool enable_spec) {
    if (hardware.devices.empty()) throw std::invalid_argument("plan_model_memory: no devices");
    const auto& primary = hardware.devices.front();
    PlannedMemory out{};
    out.detected = std::move(detected);
    out.facts = primary.facts;
    if (primary.total_vram_bytes > 0) out.facts.vram_bytes = primary.total_vram_bytes;
    out.vmm_supported = hardware.vmm_supported;
    const ModelConfig& model = out.detected.config;
    ResolvedOptions& resolved = out.resolved;
    resolved = resolve_options(options, out.facts, model);
    spec::Settings& settings = resolved.options.drafter;
    settings.max_tokens_explicit =
        settings.max_tokens_explicit || settings.max_tokens != spec::Settings{}.max_tokens;
    out.drafter_required = enable_spec && requires_drafter(resolved.options);
    const bool wants_drafter = enable_spec && resolved.profile.drafter != spec::Kind::none;
    auto probe = make_footprint_probe_input(resolved, out.detected, wants_drafter);
    probe.facts = out.facts;
    probe.supports_nvfp4_gemm = primary.supports_nvfp4_gemm;
    probe.host = hardware.host;
    if (resolved.options.vram_budget_bytes > 0) {
        probe.vram_budget_bytes = resolved.options.vram_budget_bytes;
    }
    const auto vision = models::resolve_vision(out.detected.family, probe);
    if (!vision.path) {
        if (options.overrides.vision_preference != gpu::VisionPreference::auto_pick &&
            options.overrides.vision_preference != gpu::VisionPreference::off) {
            throw std::invalid_argument("requested vision unavailable: no compatible checkpoint");
        }
        resolved.profile.vision_mode = gpu::VisionMode::off;
        resolved.options.overrides.vision_preference = gpu::VisionPreference::off;
    } else {
        const auto* family = models::find_family(out.detected.family);
        if (options.overrides.vision_preference == gpu::VisionPreference::auto_pick &&
            options.prefer_vision_resident && family && family->caps.supports_vision_resident) {
            resolved.options.overrides.vision_preference = gpu::VisionPreference::resident;
            resolved.profile.vision_mode = gpu::VisionMode::resident;
        }
        resolved.profile.precision.vision = vision.layout.format;
    }
    if (!wants_drafter) probe.drafter_path.reset();
    settings.weights_path = probe.drafter_path;
    out.sources = Sources::capture(resolved, probe, vision);
    out.edit = weights::edit::parse(resolved.options.edit, model);
    out.has_dflash2_path = settings.weights_path &&
                           spec::dflash2::is_dflash2_checkpoint(*settings.weights_path);
    std::optional<spec::dflash2::Config> dflash2_cfg;
    if (out.has_dflash2_path) {
        dflash2_cfg = spec::dflash2::load_config(*settings.weights_path);
        probe.drafter_tap_count = dflash2_cfg->num_taps();
    }
    if (out.has_dflash2_path && hardware.measure_drafter) {
        probe.profile.drafter = spec::Kind::dflash2;
        probe.drafter_path.reset();
    }
    const auto measure = [&](bool with_drafter) {
        if (!with_drafter) {
            probe.has_drafter = false;
            probe.profile.drafter = spec::Kind::none;
            probe.drafter_path.reset();
            probe.drafter_tap_count = 0;
        }
        auto fp = models::probe_footprint(out.detected, probe, vision);
        if (fp.num_layers <= 0) fp.num_layers = model.num_layers;
        fp.static_dense_bytes = checked::add(fp.static_dense_bytes, out.edit.blob.size());
        return fp;
    };
    const bool declared = model.has_mtp || model.num_nextn_predict_layers > 0;
    const bool may_have_weights = declared || settings.weights_path || !probe.model_path.empty() ||
                                  !probe.extra_weights.empty() || options.overrides.drafter;
    out.footprint = measure(wants_drafter && may_have_weights);
    const bool known_source = !probe.model_path.empty() || settings.weights_path.has_value();
    const auto native = out.footprint.drafter.native;
    DrafterResolution choice{};
    if (enable_spec) {
        const bool available = known_source ? native != spec::Kind::none : declared;
        choice = resolve_drafter(resolved, out.detected, settings, out.has_dflash2_path, available);
        std::optional<std::string> safetensors_reason;
        if (options.drafter.weights_path && settings.weights_path && !out.has_dflash2_path &&
            native == spec::Kind::none &&
            parse::ascii_lower(os::path_utf8(settings.weights_path->extension())) ==
                ".safetensors") {
            const auto meta = weights::checkpoint::try_read_meta(*settings.weights_path);
            safetensors_reason =
                meta.has_value()
                    ? "directory config.json is not a DFlash2 config (place DFlash2 "
                      "model.safetensors + config.json in their own folder, or use a DFlash2 .gguf)"
                    : "safetensors drafter requires sibling config.json in the same directory "
                      "(or use a self-contained DFlash2 .gguf)";
        }
        if (known_source && !out.has_dflash2_path && choice.uses_native_loader(false)) {
            const auto* family = models::find_family(out.detected.family);
            const auto requested = options.overrides.drafter.value_or(choice.kind);
            if (native == spec::Kind::none ||
                (requested != spec::Kind::hybrid && requested != native) ||
                (choice.kind == spec::Kind::hybrid && !family->caps.supports_native_hybrid)) {
                choice = {spec::Kind::none,
                          safetensors_reason.value_or("incompatible native weights")};
            }
        } else if (safetensors_reason &&
                   (choice.kind == spec::Kind::none || choice.kind == spec::Kind::dflash2)) {
            choice = {spec::Kind::none, *safetensors_reason};
        }
    }
    resolved.profile.drafter = choice.kind;
    if (out.drafter_required && !out.has_drafter()) {
        if (choice.off_reason.empty()) choice.off_reason = "drafter disabled";
        throw std::invalid_argument("requested drafter unavailable: " + choice.off_reason);
    }
    if (probe.has_drafter && !out.has_drafter()) {
        out.footprint = measure(false);
        settings.weights_path.reset();
    }
    if (choice.kind == spec::Kind::dflash2 && !out.has_dflash2_path) {
        throw std::invalid_argument("requested DFlash2 checkpoint unavailable");
    }
    const bool dflash = out.has_dflash2_path &&
                        (choice.kind == spec::Kind::dflash2 || choice.kind == spec::Kind::hybrid);
    if (out.has_dflash2_path && !dflash) {
        throw std::invalid_argument("DFlash2 checkpoint incompatible with requested drafter");
    }
    using weights::QuantFormat;
    const auto* family = models::find_family(out.detected.family);
    const bool mtp = choice.kind == spec::Kind::mtp ||
                     (choice.kind == spec::Kind::hybrid && !dflash && family != nullptr &&
                      family->caps.supports_drafter(spec::Kind::mtp));
    const auto preferred = mtp ? QuantFormat::int4
                               : resolved.profile.precision.dense == QuantFormat::bf16
                                     ? QuantFormat::bf16 : QuantFormat::int8;
    if (options.overrides.draft) {
        settings.weight_format = *options.overrides.draft;
        settings.weight_format_explicit = true;
    } else if (!settings.weight_format_explicit) {
        settings.weight_format = preferred;
    }
    auto request = [&](bool with_drafter, const mem::ModelFootprint& fp) {
        auto req = make_plan_request(resolved, with_drafter);
        req.vram_budget_bytes = mem::effective_vram_budget(primary, req);
        req.kv_grow = req.kv_grow && hardware.vmm_supported;
        req.pressures = hardware.pressures;
        req.preferred_prefill_tokens = resolved.profile.prefill_chunk_tokens;
        if (!family) throw std::invalid_argument("missing runtime geometry");
        const int resolved_max_decode_m =
            fp.warm_graphs.max_decode_m > 0
                ? fp.warm_graphs.max_decode_m
                : (family->caps.max_verify_nodes > 0
                       ? family->caps.max_verify_nodes
                       : mem::default_warm_graph_profile(with_drafter).max_decode_m);
        req.max_decode_m = with_drafter ? std::max(1, resolved_max_decode_m) : 1;
        const auto& batch = family->caps.batch;
        mem::PoolLimitsInput lim_in{
            .max_slots = batch.max_slots,
            .recommended_max_slots = batch.recommended_max_slots,
            .checkpoint_slots = batch.checkpoint_slots,
            .max_spec_verify_rows =
                std::min(batch.max_spec_verify_rows, spec::k_batch_max_verify_rows),
            .requested_max_batch_slots = resolved.options.max_batch_slots,
            .requested_checkpoint_slots = resolved.options.checkpoint_slots,
            .cache_isolation_enabled = resolved.options.cache_isolation != tier::CacheIsolation::off,
            .use_multi_slot_spec = resolved.options.use_multi_slot_spec,
            .hybrid_max_decode_rows = moe::k_spill_max_decode_rows,
            .auto_expand_slots = resolved.options.max_batch_slots == 0,
            .max_decode_m = resolved_max_decode_m,
            .min_verify_rows = fp.min_verify_rows,
        };
        if (enable_spec && with_drafter && batch.max_spec_verify_rows > 0) {
            const bool has_suffix =
                choice.kind == spec::Kind::suffix || choice.kind == spec::Kind::hybrid ||
                (choice.kind == spec::Kind::dflash2 && settings.has_dflash2_suffix);
            req.solo_wide = mem::plan_solo_wide_mode(
                choice.kind, has_suffix, family->caps.max_dflash2_cascade_passes);
            if (choice.kind != spec::Kind::suffix) {
                lim_in.max_neural_slots =
                    mtp ? spec::k_mtp_max_neural_slots : fp.drafter.max_neural_slots;
                lim_in.use_drafter_placement_neural_cap = true;
            }
            if (has_suffix) {
                lim_in.max_suffix_slots = batch.max_slots;
            }
        }
        req.pool_limits = mem::make_pool_limits(lim_in);
        return req;
    };
    mem::MemoryPlan& plan = out.plan;
    const auto req = request(out.has_drafter(), out.footprint);
    int block_size = 0;
    if (dflash) {
        const spec::dflash2::Config& config =
            dflash2_cfg ? *dflash2_cfg
                        : dflash2_cfg.emplace(spec::dflash2::load_config(*settings.weights_path));
        if (!spec::dflash2::is_compatible(config, model, family ? family->matches_arch : nullptr)) {
            throw std::invalid_argument("DFlash2 checkpoint incompatible with target model");
        }
        block_size = config.block_size;
        out.drafter_measurement_deferred = hardware.measure_drafter == nullptr;
        if (hardware.measure_drafter) {
            plan = place_dflash2(hardware, out.footprint, req, settings, model.vocab_size, config);
        }
    }
    if (!dflash || !hardware.measure_drafter) {
        plan = mem::plan(hardware.devices, hardware.host, out.footprint, req);
    }
    if (!plan.is_feasible && out.has_drafter() && !out.drafter_required) {
        auto footprint = measure(false);
        auto retry =
            mem::plan(hardware.devices, hardware.host, footprint, request(false, footprint));
        if (retry.is_feasible) {
            plan = std::move(retry);
            out.drafter_dropped_for_vram =
                !dflash || !hardware.measure_drafter || !out.footprint.drafter.choices.empty();
            out.footprint = std::move(footprint);
            resolved.profile.drafter = spec::Kind::none;
            out.has_dflash2_path = false;
            out.drafter_measurement_deferred = false;
            settings.weights_path.reset();
            choice = {spec::Kind::none, out.drafter_dropped_for_vram
                                              ? "insufficient VRAM" : "unsupported drafter layout"};
        }
    }
    resolved.profile.is_embed_host = plan.is_embed_host;
    resolved.profile.vision_mode = plan.vision_mode;
    if (plan.vision_mode != gpu::VisionMode::off) resolved.options.vision_path = vision.path;
    resolved.profile.precision.kv = plan.resolved_kv_format;
    resolved.weight_policy = resolve_weight_policy(
        options, resolved.profile.precision.dense, plan.is_embed_host, model);
    resolved.weight_policy.dense_fp8_repack = plan.dense_fp8_repack;
    models::validate_family_plan(out.detected.family, plan, resolved.weight_policy,
                                 resolved.profile.precision.dense);
    out.sources.revalidate();
    plan.source_id = out.sources.id();
    plan.snapshot_id = hardware.snapshot_id();
    if (options.vram_budget_bytes) plan.vram_budget_bytes = options.vram_budget_bytes;
    plan.has_unresolved_costs = out.drafter_measurement_deferred;
    plan.mem_bw_gbps = out.facts.mem_bw_gbps;
    if (!plan.is_feasible) {
        plan.resident_ratio = 0.0;
        return out;
    }
    if (!enable_spec) return out;
    settings.placement = plan.drafter_placement;
    if (settings.placement) {
        out.reduced_draft_format = settings.weight_format != settings.placement->format;
        settings.weight_format = settings.placement->format;
    }
    if (out.has_drafter()) resolved.profile.precision.draft = settings.weight_format;
    const auto spec = plan_auto_spec(resolved, out.detected, choice, block_size);
    settings.max_verify_nodes = spec.max_verify_nodes;
    settings.initial_mtp_depth = spec.initial_mtp_depth;
    plan.spec_plan = mem::SpecPlanSummary{spec.is_auto, choice.kind, spec.max_verify_nodes,
                                          spec.initial_mtp_depth, spec.drafter_format,
                                          spec.summary_label};
    return out;
}

DrafterResolution validate_runtime_drafter(const PlannedMemory& selection,
                                           bool has_native_mtp, bool has_shared_embed) {
    const DrafterResolution choice{selection.plan.spec_plan.value().kind, {}};
    if (choice.kind == spec::Kind::none || choice.kind == spec::Kind::suffix) return choice;
    const auto& options = selection.resolved.options;
    const bool needs_native = choice.uses_native_loader(selection.has_dflash2_path);
    if (has_shared_embed && (!needs_native || has_native_mtp || options.drafter.weights_path)) {
        return choice;
    }
    const std::string reason = has_shared_embed ? "no native MTP weights" : "no shared embeddings";
    if (selection.drafter_required) throw std::runtime_error("requested drafter: " + reason);
    return {spec::Kind::none, reason};
}

spec::AutoSpecPlan plan_auto_spec(const ResolvedOptions& resolved,
                                  const models::DetectedModel& detected,
                                  const DrafterResolution& choice, int dflash2_block_size) {
    const auto* family = models::find_family(detected.family);
    const auto& settings = resolved.options.drafter;
    spec::AutoSpecInput in{};
    in.drafter_kind = choice.kind;
    in.has_dflash2_checkpoint = dflash2_block_size > 0;
    in.checkpoint_block_size = dflash2_block_size;
    if (family) {
        in.max_dflash2_cascade_passes = family->caps.max_dflash2_cascade_passes;
        in.model_max_verify_nodes = family->caps.max_verify_nodes;
    }
    in.model_max_mtp_depth = detected.config.max_mtp_depth;
    in.drafter_format = settings.weight_format;
    in.drafter_kind_explicit = resolved.options.overrides.drafter.has_value();
    in.weight_format_explicit = settings.weight_format_explicit;
    in.max_tokens_explicit = settings.max_tokens_explicit;
    in.explicit_max_tokens = settings.max_tokens;
    in.off_reason = choice.off_reason;
    return spec::plan_auto_spec_budget(in);
}

}  // namespace seppia::engine
