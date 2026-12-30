#include "cli/models_preset.h"

#include "core/os.h"
#include "core/json.h"
#include "vision/image.h"
#include "models/common/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace seppia::cli {
namespace {

constexpr auto k_sampling_flags = std::to_array<std::string_view>({
    "--temperature", "--top-p", "--top-k", "--min-p", "--presence-penalty", "--frequency-penalty",
    "--repeat-penalty", "--repeat-last-n", "--max-model-len", "--chat-template",
});

constexpr auto k_rejected_flags = std::to_array<std::string_view>({"--gpu-plan", "--qcache", "--qcache-dir"});

constexpr auto k_per_model_only_keys = std::to_array<std::string_view>({"model", "id", "alias", "cards"});

constexpr std::string_view k_load_on_startup = "load-on-startup";

constexpr auto k_global_only_keys = std::to_array<std::string_view>({k_load_on_startup, "cache-isolation"});
constexpr std::uintmax_t k_max_preset_file_bytes = 4u * 1024u * 1024u;

template <class Range>
bool contains(const Range& r, std::string_view v) {
    return std::find(r.begin(), r.end(), v) != r.end();
}

std::string normalize_key(std::string_view raw) {
    std::string_view k = parse::trim_ascii(raw);
    while (!k.empty() && k.front() == '-') k.remove_prefix(1);
    std::string out = parse::ascii_lower(k);
    std::replace(out.begin(), out.end(), '_', '-');
    return out;
}

std::string unquote(std::string_view v) {
    if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) {
        v = v.substr(1, v.size() - 2);
    }
    return std::string(v);
}

struct Layered {
    std::string name;
    std::string value;
    bool from_global = false;
};

const PresetEntry* last_entry(const PresetSection& s, std::string_view key) {
    const PresetEntry* found = nullptr;
    for (const PresetEntry& e : s.entries) {
        if (normalize_key(e.key) == key) found = &e;
    }
    return found;
}

std::optional<std::string> section_value(const PresetSection& sec, std::string_view key) {
    const PresetEntry* e = last_entry(sec, key);
    return e != nullptr ? std::optional<std::string>(e->value) : std::nullopt;
}

}  // namespace

PresetFile parse_preset_ini(std::string_view text) {
    PresetFile file;
    PresetSection* current = nullptr;
    bool top_level = true;
    bool saw_global = false;
    if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
    int line_no = 0;
    for (const std::string_view raw_line : parse::split(text, '\n')) {
        ++line_no;
        const std::string_view line = parse::trim_ascii(raw_line);
        const std::string where = "--models-preset line " + std::to_string(line_no) + ": ";
        if (raw_line.find('\0') != std::string_view::npos) throw std::invalid_argument(where + "embedded NUL byte");
        if (line.empty() || line.front() == ';' || line.front() == '#') continue;
        if (line.front() == '[') {
            if (line.back() != ']') throw std::invalid_argument(where + "unterminated section header");
            const std::string name(parse::trim_ascii(line.substr(1, line.size() - 2)));
            if (name.empty()) throw std::invalid_argument(where + "empty section name");
            for (const unsigned char ch : name) {
                if (ch < 0x20 || ch == 0x7F || ch == '[' || ch == ']') {
                    throw std::invalid_argument(where + "invalid character in section header");
                }
            }
            top_level = false;
            if (name == "*") {
                if (saw_global) throw std::invalid_argument(where + "duplicate section [*]");
                saw_global = true;
                current = &file.global;
                continue;
            }
            for (const PresetSection& s : file.models) {
                if (s.name == name) throw std::invalid_argument(where + "duplicate section [" + name + "]");
            }
            file.models.push_back(PresetSection{name, {}});
            current = &file.models.back();
            continue;
        }
        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            throw std::invalid_argument(where + "expected 'key = value' or [section]");
        }
        const std::string key = normalize_key(line.substr(0, eq));
        if (key.empty()) throw std::invalid_argument(where + "empty key");
        const std::string value = unquote(parse::trim_ascii(line.substr(eq + 1)));
        if (top_level) {
            if (key != "version") throw std::invalid_argument(where + "key '" + key + "' outside a section");
            if (value != "1") throw std::invalid_argument(where + "unsupported preset version '" + value + "'");
            continue;
        }
        if (key == "version") throw std::invalid_argument(where + "'version' is only valid before the first section");
        current->entries.push_back(PresetEntry{key, value});
    }
    if (file.models.empty()) throw std::invalid_argument("--models-preset defines no model sections");
    return file;
}

PresetFile load_preset_file(const std::filesystem::path& path) {
    std::error_code ec;
    const std::uintmax_t file_bytes = std::filesystem::file_size(path, ec);
    if (!ec && file_bytes > k_max_preset_file_bytes) {
        throw std::invalid_argument("--models-preset file exceeds 4 MiB limit (" +
                                    std::to_string(file_bytes) + " bytes)");
    }
    return parse_preset_ini(os::read_text(path));
}

PresetPlan resolve_preset(const PresetFile& file, const ArgParser& cli) {
    EngineFlags probe_flags;
    ArgParser probe("probe", "");
    add_engine_flags(probe, probe_flags);

    const auto canonical_flag = [&](const std::string& key, const std::string& where) {
        const std::string flag = probe.canonical_name("--" + key);
        const bool known = (probe.has_option(flag) || contains(k_sampling_flags, flag)) &&
                           !contains(k_rejected_flags, flag);
        if (!known) {
            const bool server_wide = cli.has_option(flag) || contains(k_rejected_flags, flag);
            throw std::invalid_argument(
                where + "key '" + key +
                (server_wide ? "' is a process-wide option, not per-model (set it on the command line)"
                             : "' is not a known option"));
        }
        return flag;
    };

    for (const PresetEntry& e : file.global.entries) {
        if (contains(k_per_model_only_keys, normalize_key(e.key))) {
            throw std::invalid_argument("--models-preset [*]: key '" + e.key +
                                        "' is only valid inside a model section");
        }
    }

    PresetPlan plan;
    if (const PresetEntry* e = last_entry(file.global, k_load_on_startup)) plan.load_on_startup = e->value;
    if (const PresetEntry* e = last_entry(file.global, "cache-isolation")) {
        plan.cache_isolation = tier::parse_cache_isolation(parse::ascii_lower(parse::trim_ascii(e->value)));
        if (!plan.cache_isolation.has_value()) {
            throw std::invalid_argument("--models-preset [*]: cache-isolation must be global, tenant, or off");
        }
    }
    std::vector<PresetModel>& out = plan.models;
    std::unordered_set<std::string> seen_ids;
    for (const PresetSection& sec : file.models) {
        const std::string where = "--models-preset [" + sec.name + "]: ";
        for (const PresetEntry& e : sec.entries) {
            if (contains(k_global_only_keys, normalize_key(e.key))) {
                throw std::invalid_argument(where + "key '" + e.key + "' is only valid in [*]");
            }
        }
        const auto id_val = section_value(sec, "id");
        const auto alias_val = section_value(sec, "alias");
        if (id_val.has_value() && alias_val.has_value()) {
            throw std::invalid_argument(where + "'id' and 'alias' cannot both be set");
        }
        PresetModel pm;
        pm.id = id_val.has_value() ? *id_val : (alias_val.has_value() ? *alias_val : sec.name);
        if (pm.id.empty()) throw std::invalid_argument(where + "empty id");
        if (!seen_ids.insert(pm.id).second) {
            throw std::invalid_argument(where + "duplicate model id '" + pm.id + "'");
        }
        const auto model = section_value(sec, "model");
        if (!model.has_value() || model->empty()) throw std::invalid_argument(where + "missing 'model = PATH'");
        if (model->front() == '-') throw std::invalid_argument(where + "model path must not start with '-'");
        pm.model = *model;
        if (const auto cards = section_value(sec, "cards")) {
            for (const PresetEntry& e : sec.entries) {
                if (probe.canonical_name("--" + normalize_key(e.key)) == "--device") {
                    throw std::invalid_argument(where + "'cards' and 'device' cannot both be set");
                }
            }
            for (const std::string_view item : parse::split(*cards, ',')) {
                pm.cards.push_back(parse::number<int>("cards", *cards, parse::trim_ascii(item)));
            }
            if (pm.cards.size() != 1 || pm.cards[0] < 0) {
                throw std::invalid_argument(where + "'cards' must specify a single non-negative device index");
            }
        }

        std::vector<Layered> merged;
        const auto add_layer = [&](const PresetSection& layer, bool from_global) {
            for (const PresetEntry& e : layer.entries) {
                const std::string key = normalize_key(e.key);
                if (contains(k_per_model_only_keys, key) || key == k_load_on_startup) continue;
                const std::string flag = canonical_flag(key, from_global ? "--models-preset [*]: " : where);
                const bool repeatable = probe.is_repeatable_option(flag);
                const std::vector<std::string> rivals =
                    from_global ? std::vector<std::string>{} : probe.conflicts_with(flag);
                std::erase_if(merged, [&](const Layered& m) {
                    return (!repeatable && m.name == flag) ||
                           (m.from_global &&
                            std::find(rivals.begin(), rivals.end(), m.name) != rivals.end());
                });
                std::string value =
                    flag == "--cache-isolation" ? parse::ascii_lower(parse::trim_ascii(e.value)) : e.value;
                merged.push_back(Layered{flag, std::move(value), from_global});
            }
        };
        add_layer(file.global, true);
        add_layer(sec, false);

        for (const Layered& m : merged) {
            bool cli_wins = !probe.is_repeatable_option(m.name) && cli.given(m.name);
            for (const std::string& rival : probe.conflicts_with(m.name)) cli_wins = cli_wins || cli.given(rival);
            if (cli_wins) continue;
            if (probe.is_flag_option(m.name)) {
                if (parse_toggle_bool(m.name, m.value)) pm.tokens.push_back(m.name);
            } else {
                pm.tokens.push_back(m.name + "=" + m.value);
            }
        }
        out.push_back(std::move(pm));
    }
    if (!plan.load_on_startup.empty() &&
        std::none_of(out.begin(), out.end(), [&](const PresetModel& m) { return m.id == plan.load_on_startup; })) {
        throw std::invalid_argument("--models-preset [*]: load-on-startup names unknown model '" +
                                    plan.load_on_startup + "'");
    }
    return plan;
}

std::vector<std::string> strip_catalog_args(int argc, char** argv) {
    std::vector<std::string> out;
    for (int i = 1; i < argc; ++i) {
        const std::string_view tok = argv[i];
        if (tok.substr(0, tok.find('=')) != "--models-preset") {
            out.emplace_back(tok);
            continue;
        }
        if (tok.find('=') == std::string_view::npos) ++i;
    }
    return out;
}

ResolvedSampling resolve_sampling(const ArgParser& ap, const ServeFlags& f, const Options& opts) {
    ResolvedSampling r;
    if (!opts.model_path.empty()) {
        r.model = sampling::load(opts.model_path);
        if (r.model.origin == sampling::Origin::builtin) {
            try {
                const models::DetectedModel det = models::detect_model(opts.model_path);
                if (const models::Family* fam = models::find_family(det.family);
                    fam != nullptr && fam->default_sampling != nullptr) {
                    r.model.values = fam->default_sampling();
                }
            } catch (...) {
            }
        }
    }
    r.values = r.model.values;
    if (ap.given("--temperature")) r.values.temperature = static_cast<float>(f.temperature);
    if (ap.given("--top-p")) r.values.top_p = static_cast<float>(f.top_p);
    if (ap.given("--top-k")) r.values.top_k = f.top_k > 0 ? std::optional<int>(f.top_k) : std::nullopt;
    if (ap.given("--min-p")) r.values.min_p = static_cast<float>(f.min_p);
    if (ap.given("--presence-penalty")) r.values.presence_penalty = static_cast<float>(f.presence_penalty);
    if (ap.given("--frequency-penalty")) r.values.frequency_penalty = static_cast<float>(f.frequency_penalty);
    if (ap.given("--repeat-penalty")) r.values.repeat_penalty = static_cast<float>(f.repeat_penalty);
    if (ap.given("--repeat-last-n")) r.values.repeat_last_n = f.repeat_last_n;
    r.cli = ap.given("--temperature") || ap.given("--top-p") || ap.given("--top-k") || ap.given("--min-p") ||
            ap.given("--presence-penalty") || ap.given("--frequency-penalty") ||
            ap.given("--repeat-penalty") || ap.given("--repeat-last-n");
    return r;
}

void apply_zdr(Options& opts) {
    opts.tier.host_mode = tier::HostMode::disabled;
    opts.tier.host_budget_bytes = 0;
    opts.tier.disk_dir.reset();
    opts.tier.disk_budget_bytes.reset();
    opts.checkpoint_slots = 0;
    opts.cache_isolation = tier::CacheIsolation::off;
}

serve::ModelSpec parse_model_cli_spec(std::string_view raw, const ArgParser& ap,
                                      const ServeFlags& f, const Options& base_opts) {
    const std::size_t eq = raw.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1 >= raw.size()) {
        throw std::invalid_argument("--model expects ID=PATH[:cards=0]");
    }
    serve::ModelSpec spec;
    spec.id = std::string(parse::trim_ascii(raw.substr(0, eq)));
    if (spec.id.empty()) throw std::invalid_argument("--model id must not be empty");
    std::string_view rest = parse::trim_ascii(raw.substr(eq + 1));
    spec.engine_options = base_opts;
    spec.device_indices = {base_opts.device_index};
    spec.max_model_len = f.max_model_len;

    const std::size_t cards_pos = rest.rfind(":cards=");
    if (cards_pos != std::string_view::npos) {
        const std::string_view cards_sv = rest.substr(cards_pos + 7);
        rest = rest.substr(0, cards_pos);
        spec.device_indices.clear();
        for (const std::string_view item : parse::split(cards_sv, ',')) {
            const int card = parse::number<int>("--model", raw, parse::trim_ascii(item));
            if (card < 0) throw std::invalid_argument("--model :cards index must be non-negative");
            spec.device_indices.push_back(card);
        }
    }
    if (rest.empty()) throw std::invalid_argument("--model path must not be empty");
    spec.engine_options.model_path = os::path_from_utf8(rest);
    if (!spec.device_indices.empty()) spec.engine_options.device_index = spec.device_indices[0];
    spec.sampling_defaults = resolve_sampling(ap, f, spec.engine_options).values;
    spec.chat_template_override = f.chat_template;
    return spec;
}

std::vector<serve::ModelSpec> load_models_config_file(const std::string& path_str,
                                                      const ArgParser& ap, const ServeFlags& f,
                                                      const Options& base_opts) {
    const std::string content = os::read_text(os::path_from_utf8(path_str));
    const auto doc = parse::json_checked<nlohmann::json>(content);
    const nlohmann::json& arr = doc.is_object() && doc.contains("models") ? doc.at("models") : doc;
    if (!arr.is_array() || arr.empty()) {
        throw std::invalid_argument("--models-config must be a non-empty JSON array or {models:[...]}");
    }
    std::vector<serve::ModelSpec> specs;
    std::unordered_set<std::string> seen_ids;
    for (const auto& entry : arr) {
        if (!entry.is_object()) throw std::invalid_argument("--models-config entry must be an object");
        serve::ModelSpec spec;
        spec.id = std::string(parse::trim_ascii(entry.at("id").get<std::string>()));
        if (spec.id.empty()) throw std::invalid_argument("--models-config entry id must not be empty");
        if (!seen_ids.insert(spec.id).second) {
            throw std::invalid_argument("--models-config duplicate model id '" + spec.id + "'");
        }
        const std::string raw_path =
            std::string(parse::trim_ascii(entry.at("path").get<std::string>()));
        if (raw_path.empty()) {
            throw std::invalid_argument("--models-config entry path must not be empty");
        }
        spec.engine_options = base_opts;
        spec.engine_options.model_path = os::path_from_utf8(raw_path);
        spec.max_model_len = entry.value("max_model_len", f.max_model_len);
        if (spec.max_model_len < 0) {
            throw std::invalid_argument("--models-config max_model_len must be non-negative");
        }
        spec.device_indices = {base_opts.device_index};
        if (entry.contains("cards") && entry.at("cards").is_array()) {
            spec.device_indices.clear();
            for (const auto& d : entry.at("cards")) {
                const int card = d.get<int>();
                if (card < 0) {
                    throw std::invalid_argument("--models-config cards index must be non-negative");
                }
                spec.device_indices.push_back(card);
            }
            if (spec.device_indices.empty()) {
                throw std::invalid_argument("--models-config cards must not be empty");
            }
        } else if (entry.contains("device")) {
            const int dev = entry.at("device").get<int>();
            if (dev < 0) {
                throw std::invalid_argument("--models-config device index must be non-negative");
            }
            spec.device_indices = {dev};
        }
        spec.engine_options.device_index = spec.device_indices[0];
        spec.sampling_defaults = resolve_sampling(ap, f, spec.engine_options).values;
        if (entry.contains("chat_template") && !entry.at("chat_template").is_null()) {
            if (!entry.at("chat_template").is_string()) {
                throw std::invalid_argument("--models-config chat_template must be a string");
            }
            const std::string tmpl =
                std::string(parse::trim_ascii(entry.at("chat_template").get<std::string>()));
            if (tmpl.empty()) {
                throw std::invalid_argument("--models-config chat_template must not be empty");
            }
            spec.chat_template_override = tmpl;
        } else {
            spec.chat_template_override = f.chat_template;
        }
        specs.push_back(std::move(spec));
    }
    return specs;
}

HudTarget pick_hud_target(std::span<const serve::ModelSnapshot> snaps,
                          std::string_view fallback_id, int fallback_device) {
    const serve::ModelSnapshot* best = nullptr;
    for (const serve::ModelSnapshot& s : snaps) {
        if (s.phase != serve::ModelPhase::ready) continue;
        if (best == nullptr || s.active_pins > best->active_pins ||
            (s.active_pins == best->active_pins && s.id == fallback_id)) {
            best = &s;
        }
    }
    if (best == nullptr) {
        for (const serve::ModelSnapshot& s : snaps) {
            if (s.id == fallback_id) {
                best = &s;
                break;
            }
        }
    }
    if (best == nullptr && !snaps.empty()) best = &snaps.front();

    HudTarget target{};
    target.model_id = best != nullptr ? best->id : std::string(fallback_id);
    target.device_index =
        (best != nullptr && !best->device_indices.empty()) ? best->device_indices[0] : fallback_device;
    if (best != nullptr && best->live.has_value()) target.live = best->live;
    return target;
}

namespace {

bool is_zdr_overridden_preset_token(std::string_view tok) noexcept {
    const std::string_view name = tok.substr(0, tok.find('='));
    return name == "--kv-disk" || name == "--kv-disk-budget" || name == "--kv-host-budget" ||
           name == "--checkpoint-slots" || name == "--cache-isolation";
}

serve::ModelSpec plan_preset_spec(const PresetModel& pm, const std::vector<std::string>& cli_tokens,
                                  const ArgParser& cli, bool zdr) {
    ServeFlags sf;
    ArgParser sap("seppia serve", "per-model preset");
    add_flags(sap, sf);
    std::vector<std::string> args{"seppia serve", pm.model};
    for (std::size_t i = 0; i < pm.tokens.size(); ++i) {
        const std::string_view tok = pm.tokens[i];
        if (zdr && is_zdr_overridden_preset_token(tok)) {
            if (tok.find('=') == std::string_view::npos && i + 1 < pm.tokens.size()) ++i;
            continue;
        }
        args.push_back(pm.tokens[i]);
    }
    for (std::size_t i = 0; i < cli_tokens.size(); ++i) {
        const std::string_view tok = cli_tokens[i];
        if (tok.substr(0, tok.find('=')) == "--models-preset") {
            if (tok.find('=') == std::string_view::npos) ++i;
            continue;
        }
        args.push_back(cli_tokens[i]);
    }
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& a : args) argv.push_back(a.data());
    try {
        sap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
        check_flags(sap, sf, vision::k_max_tokens);
        serve::ModelSpec spec;
        spec.id = pm.id;
        spec.engine_options = build_engine_options(sap, sf.engine);
        spec.engine_options.model_path = os::path_from_utf8(pm.model);
        if (zdr) apply_zdr(spec.engine_options);
        spec.sampling_defaults = resolve_sampling(sap, sf, spec.engine_options).values;
        spec.max_model_len = sf.max_model_len;
        spec.chat_template_override = sf.chat_template;
        spec.device_indices = (pm.cards.empty() || cli.given("--device"))
                                  ? std::vector<int>{spec.engine_options.device_index}
                                  : pm.cards;
        spec.engine_options.device_index = spec.device_indices[0];
        return spec;
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument("--models-preset [" + pm.id + "]: " + e.what());
    }
}

}  // namespace

std::vector<serve::ModelSpec> plan_preset_specs(const PresetPlan& plan, const ArgParser& cli,
                                                const std::vector<std::string>& cli_tokens,
                                                bool zdr) {
    std::vector<serve::ModelSpec> specs;
    for (const PresetModel& pm : plan.models) specs.push_back(plan_preset_spec(pm, cli_tokens, cli, zdr));
    return specs;
}

}  // namespace seppia::cli
