#include "cli/args.h"

#include "core/host/os.h"
#include "core/host/parse.h"
#include "engine/host/options.h"
#include "models/common/qcache.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <utility>

namespace seppia::cli {
namespace {

std::string upper_metavar(std::string_view name) {
    if (name.starts_with("--")) name.remove_prefix(2);
    std::string out = parse::ascii_upper(name);
    std::replace(out.begin(), out.end(), '-', '_');
    return out;
}

template <class Enum, std::size_t N>
std::vector<std::string> enum_choices(const std::array<std::pair<std::string_view, Enum>, N>& table) {
    std::vector<std::string> out;
    out.reserve(N);
    for (const auto& [name, val] : table) {
        (void)val;
        out.emplace_back(name);
    }
    return out;
}

template <class Enum, std::size_t N>
std::string join_names(const std::array<std::pair<std::string_view, Enum>, N>& table) {
    std::string out;
    for (std::size_t i = 0; i < N; ++i) {
        if (i > 0) out += ',';
        out += table[i].first;
    }
    return out;
}

std::string format_help_row(const std::string& left, const std::string& help) {
    std::string out = "  " + left;
    if (out.size() <= 22) out.resize(24, ' ');
    else out += "\n" + std::string(24, ' ');
    out += help;
    out += '\n';
    return out;
}

std::size_t edit_distance(std::string_view a, std::string_view b) {
    std::vector<std::size_t> row(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (std::size_t i = 1; i <= a.size(); ++i) {
        std::size_t diag = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const std::size_t up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0u : 1u)});
            diag = up;
        }
    }
    return row[b.size()];
}

bool is_option_token(std::string_view token) noexcept {
    if (token.size() < 2 || token[0] != '-') return false;
    const unsigned char next = static_cast<unsigned char>(token[1]);
    return !std::isdigit(next) && next != '.';
}

bool one_of(std::string_view value, std::initializer_list<std::string_view> names) {
    const std::string lower = parse::ascii_lower(value);
    return std::find(names.begin(), names.end(), lower) != names.end();
}

}

ArgParser::ArgParser(std::string prog, std::string description)
    : prog_(std::move(prog)), description_(std::move(description)) {}

void ArgParser::positional(std::string metavar, std::string help, std::string* out, bool required) {
    positionals_.push_back(Positional{std::move(metavar), std::move(help), out, required, false});
}

void ArgParser::section(std::string heading) {
    sections_.emplace_back(args_.size(), std::move(heading));
}

void ArgParser::add_option(std::string name, std::string metavar, std::string help, Target target,
                           std::vector<std::string> choices, bool required) {
    if (!std::holds_alternative<bool*>(target) && metavar.empty()) metavar = upper_metavar(name);
    Arg arg;
    arg.name = std::move(name);
    arg.metavar = std::move(metavar);
    arg.help = std::move(help);
    arg.target = target;
    arg.choices = std::move(choices);
    arg.required = required;
    args_.push_back(std::move(arg));
}

void ArgParser::flag(std::string name, std::string help, bool* out) {
    add_option(std::move(name), {}, std::move(help), out, {}, false);
}

void ArgParser::advanced_flag(std::string name, std::string help, bool* out) {
    flag(std::move(name), std::move(help), out);
    args_.back().advanced = true;
}

void ArgParser::option(std::string name, std::string metavar, std::string help, std::string* out,
                       std::vector<std::string> choices, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, std::move(choices), required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help,
                       std::vector<std::string>* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help, int* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help, double* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::toggle(std::string name, std::string metavar, std::string help, std::string* out,
                       std::string bare, Accepts accepts) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, false);
    args_.back().bare = std::move(bare);
    args_.back().accepts = std::move(accepts);
}

void ArgParser::alias(std::string alias, std::string name, std::optional<std::string> value) {
    aliases_.push_back(Alias{std::move(alias), std::move(name), std::move(value)});
}

void ArgParser::exclusive(std::vector<std::string> names) {
    groups_.push_back(Group{std::move(names)});
}

const ArgParser::Arg* ArgParser::lookup(std::string_view name) const noexcept {
    for (const Arg& a : args_) {
        if (a.name == name) return &a;
    }
    if (const Alias* al = find_alias(name)) {
        for (const Arg& a : args_) {
            if (a.name == al->canonical) return &a;
        }
    }
    return nullptr;
}

ArgParser::Arg* ArgParser::find(std::string_view name) noexcept {
    for (Arg& a : args_) {
        if (a.name == name) return &a;
    }
    return nullptr;
}

const ArgParser::Alias* ArgParser::find_alias(std::string_view name) const noexcept {
    for (const Alias& a : aliases_) {
        if (a.name == name) return &a;
    }
    return nullptr;
}

std::string ArgParser::suggest(std::string_view token) const {
    std::string best;
    std::size_t best_dist = std::max<std::size_t>(2, token.size() / 3) + 1;
    auto consider = [&](const std::string& name, bool visible) {
        if (!visible) return;
        const std::size_t d = edit_distance(token, name);
        if (d < best_dist) {
            best_dist = d;
            best = name;
        }
    };
    for (const Arg& a : args_) {
        if (a.name.starts_with(token) && token.size() > 2) return a.name;
    }
    for (const Arg& a : args_) consider(a.name, true);
    for (const Alias& a : aliases_) consider(a.name, a.name.starts_with("--"));
    for (const std::string_view builtin : {"--help", "--help-all"}) consider(std::string(builtin), true);
    return best;
}

void ArgParser::store(Arg& arg, const std::string& value) {
    std::visit(
        [&](auto* ptr) {
            using Ptr = std::decay_t<decltype(ptr)>;
            if constexpr (std::is_same_v<Ptr, bool*>) {
                *ptr = true;
            } else if constexpr (std::is_same_v<Ptr, std::string*>) {
                if (!arg.choices.empty() &&
                    std::find(arg.choices.begin(), arg.choices.end(), value) == arg.choices.end()) {
                    std::string list;
                    for (const std::string& c : arg.choices) {
                        if (!list.empty()) list += ", ";
                        list += '\'';
                        list += c;
                        list += '\'';
                    }
                    throw ArgError("argument " + arg.name + ": invalid choice '" + value +
                                   "' (choose from " + list + ")");
                }
                *ptr = value;
            } else if constexpr (std::is_same_v<Ptr, std::vector<std::string>*>) {
                ptr->push_back(value);
            } else if constexpr (std::is_same_v<Ptr, int*> || std::is_same_v<Ptr, double*>) {
                using T = std::remove_pointer_t<Ptr>;
                try {
                    *ptr = parse::number<T>(arg.name, value, value);
                } catch (const std::invalid_argument&) {
                    const char* kind = std::is_same_v<T, int> ? "int" : "float";
                    throw ArgError("argument " + arg.name + ": invalid " + kind + " value '" + value + "'");
                }
            }
        },
        arg.target);
}

void ArgParser::check_groups(const Arg& arg) const {
    for (const Group& g : groups_) {
        if (std::find(g.names.begin(), g.names.end(), arg.name) == g.names.end()) continue;
        for (const std::string& other : g.names) {
            const Arg* o = lookup(other);
            if (other != arg.name && o && o->given) {
                throw ArgError("argument " + arg.name + ": not allowed with argument " + other);
            }
        }
    }
}

void ArgParser::parse_or_throw(int argc, char** argv) {
    std::vector<std::string> unrecognized;
    std::size_t next_pos = 0;
    bool only_positionals = false;

    for (int i = 1; i < argc; ++i) {
        std::string token = argv[i];
        if (!only_positionals && (token == "-h" || token == "--help")) throw HelpRequested{};
        if (!only_positionals && token == "--help-all") {
            HelpRequested all;
            all.all = true;
            throw all;
        }
        if (!only_positionals && token == "--") {
            only_positionals = true;
            continue;
        }
        if (only_positionals || !is_option_token(token)) {
            if (next_pos < positionals_.size()) {
                *positionals_[next_pos].out = token;
                positionals_[next_pos].given = true;
                ++next_pos;
            } else {
                unrecognized.push_back(token);
            }
            continue;
        }

        std::optional<std::string> inline_value;
        if (const std::size_t eq = token.find('='); token.starts_with("--") && eq != std::string::npos) {
            inline_value = token.substr(eq + 1);
            token.resize(eq);
        }
        Arg* arg = find(token);
        std::optional<std::string> forced;
        bool aliased = false;
        if (!arg) {
            if (const Alias* al = find_alias(token)) {
                arg = find(al->canonical);
                forced = al->value;
                aliased = true;
            }
        }
        if (!arg) {
            unrecognized.push_back(argv[i]);
            continue;
        }
        if (forced.has_value()) {
            if (inline_value.has_value()) {
                throw ArgError("argument " + token + ": ignored explicit argument '" + *inline_value + "'");
            }
            store(*arg, *forced);
        } else if (is_flag(*arg)) {
            if (inline_value.has_value()) {
                throw ArgError("argument " + arg->name + ": ignored explicit argument '" + *inline_value + "'");
            }
            *std::get<bool*>(arg->target) = true;
        } else if (inline_value.has_value()) {
            store(*arg, *inline_value);
        } else if (arg->bare.has_value() && !aliased) {
            if (i + 1 < argc && arg->accepts && arg->accepts(argv[i + 1])) {
                store(*arg, argv[++i]);
            } else {
                store(*arg, *arg->bare);
            }
        } else {
            const bool missing_val = i + 1 >= argc || is_option_token(argv[i + 1]);
            if (missing_val) throw ArgError("argument " + token + ": expected one argument");
            store(*arg, argv[++i]);
        }
        check_groups(*arg);
        arg->given = true;
    }
    finish(unrecognized);
}

void ArgParser::finish(const std::vector<std::string>& unrecognized) const {
    for (const Positional& p : positionals_) {
        if (p.required && !p.given) {
            throw ArgError("missing required positional argument: " + p.metavar);
        }
    }
    std::string missing;
    for (const Arg& a : args_) {
        if (a.required && !a.given) {
            if (!missing.empty()) missing += ", ";
            missing += a.name;
        }
    }
    if (!missing.empty()) throw ArgError("the following arguments are required: " + missing);

    if (unrecognized.empty()) return;
    std::string list;
    std::string hint;
    for (const std::string& u : unrecognized) {
        if (!list.empty()) list += ' ';
        list += u;
        if (hint.empty() && is_option_token(u)) {
            const std::string name = u.substr(0, u.find('='));
            const std::string guess = suggest(name);
            if (!guess.empty()) hint = " (did you mean " + guess + "?)";
        }
    }
    throw ArgError("unrecognized arguments: " + list + hint);
}

void ArgParser::parse(int argc, char** argv) {
    try {
        parse_or_throw(argc, argv);
    } catch (const HelpRequested& h) {
        std::cout << help(h.all);
        std::exit(0);
    } catch (const ArgError& e) {
        std::cerr << usage() << prog_ << ": error: " << e.what() << "\n";
        std::exit(2);
    }
}

bool ArgParser::given(std::string_view name) const noexcept {
    const Arg* a = lookup(name);
    return a != nullptr && a->given;
}

std::string ArgParser::usage() const {
    std::string out = "usage: " + prog_;
    for (const Positional& p : positionals_) {
        out += p.required ? (" " + p.metavar) : (" [" + p.metavar + "]");
    }
    if (!args_.empty()) out += " [options]";
    out += '\n';
    return out;
}

std::string ArgParser::help(bool all) const {
    std::string out = usage() + "\n" + description_ + "\n";
    if (!positionals_.empty()) {
        out += "\npositional arguments:\n";
        for (const Positional& p : positionals_) {
            out += format_help_row(p.metavar, p.help);
        }
    }
    out += "\noptions:\n";
    out += format_help_row("-h, --help", "show common options and exit");
    out += format_help_row("--help-all", "show every option, including advanced ones");

    std::size_t hidden = 0;
    std::size_t next_sec = 0;
    std::string pending_heading;
    for (std::size_t i = 0; i < args_.size(); ++i) {
        while (next_sec < sections_.size() && sections_[next_sec].first == i) {
            pending_heading = sections_[next_sec].second;
            ++next_sec;
        }
        const Arg& a = args_[i];
        if (a.advanced && !all) {
            ++hidden;
            continue;
        }
        if (!pending_heading.empty()) {
            out += "\n" + pending_heading + ":\n";
            pending_heading.clear();
        }
        const std::string left = is_flag(a) ? a.name
                                 : a.bare.has_value() ? a.name + " [" + a.metavar + "]"
                                                      : a.name + " " + a.metavar;
        out += format_help_row(left, a.help);
    }
    if (hidden > 0) {
        out += "\n" + std::to_string(hidden) + " advanced options hidden; run '" + prog_ +
               " --help-all' to list them.\n";
    }
    return out;
}

std::filesystem::path default_kv_disk_dir() {
    if (const std::string env_dir = os::env_var("SEPPIA_KV_DISK_DIR"); !env_dir.empty()) return env_dir;
    return os::home_dir() / ".cache" / "seppia" / "kv";
}

void add_engine_flags(ArgParser& ap, EngineFlags& f) {
    ap.positional("MODEL", "model checkpoint directory (Safetensors) or .gguf file", &f.model, false);
    ap.section("engine options");
    ap.option("--quant", "COMP=FMT[,...]",
              "quantization spec (repeatable):\n"
              "                        dense={" + join_names(weights::k_dense_names) + "}\n"
              "                        exl3_dense={" + join_names(weights::k_exl3_dense_names) + "}\n"
              "                        draft={int4,int8,bf16}\n"
              "                        kv={" + join_names(kv::k_format_names) + "}\n"
              "                        vision={" + join_names(gpu::k_vision_format_names) + "}",
              &f.quant);
    ap.option("--ctx", "N|auto", "maximum context tokens or 'auto'", &f.ctx);
    std::vector<std::string> drafters = enum_choices(draft::k_kind_names);
    drafters.insert(drafters.begin(), "auto");
    ap.option("--drafter", "{auto," + join_names(draft::k_kind_names) + "}",
              "speculative drafter (auto: profile default + DFlash2 discovery)", &f.drafter,
              std::move(drafters));
    ap.flag("--spec", "shorthand for --drafter dspark", &f.spec);
    ap.exclusive({"--drafter", "--spec"});
    ap.option("--drafter-path", "PATH", "drafter weights (default: <MODEL>/dflash2 or <MODEL>-DFlash2)",
              &f.drafter_path);
    ap.option("--suffix-corpus", "PATH", "Tier-2 suffix corpus from 'seppia suffix-build' (.bin)",
              &f.suffix_corpus);
    ap.toggle("--vision", "auto|on|off|PATH", "vision tower; PATH selects an mmproj-*.gguf sidecar",
              &f.vision, "on", [](std::string_view v) {
                  if (one_of(v, {"auto", "on", "off"})) return true;
                  std::error_code ec;
                  return parse::ascii_lower(v).ends_with(".gguf") ||
                         std::filesystem::is_regular_file(std::filesystem::path(v), ec);
              });
    ap.alias("--no-vision", "--vision", "off");
    ap.alias("--vision-path", "--vision");
    ap.alias("--mmproj", "--vision");
    ap.toggle("--embed-host", "auto|on|off", "BF16 embedding table in pinned host RAM (bare: on)",
              &f.embed_host, "on", [](std::string_view v) { return one_of(v, {"auto", "on", "off"}); });
    ap.alias("--no-embed-host", "--embed-host", "off");
    ap.toggle("--kv-grow", "on|off", "grow KV cache on demand via CUDA VMM (default: on, bare: on)",
              &f.kv_grow, "on", [](std::string_view v) { return one_of(v, {"on", "off"}); });
    ap.alias("--no-kv-grow", "--kv-grow", "off");
    ap.option("--kv-host-budget", "SIZE|auto|off", "pinned host-RAM KV parking budget", &f.kv_host_budget);
    ap.option("--vram-budget", "SIZE|auto",
              "VRAM cap, e.g. 8gb, 12gb, 16gb (auto: free VRAM); MoE experts spill to pinned host RAM",
              &f.vram_budget);
    ap.option("--kv-disk", "off|auto|DIR",
              "NVMe KV parking (auto: $SEPPIA_KV_DISK_DIR or ~/.cache/seppia/kv)", &f.kv_disk);
    ap.alias("--kv-disk-dir", "--kv-disk");
    ap.option("--kv-disk-budget", "SIZE", "NVMe KV parking budget (default: 16gb with --kv-disk)",
              &f.kv_disk_budget);
    ap.option("--device", "N", "CUDA device index (default: 0)", &f.device);

    ap.section("advanced engine options");
    ap.advanced_option("--profile", "{" + join_names(gpu::k_preset_names) + "}",
                       "GPU serving profile (default: auto)", &f.profile,
                       enum_choices(gpu::k_preset_names));
    ap.advanced_option("--prefill-chunk", "N", "prompt tokens per prefill chunk", &f.prefill_chunk);
    ap.advanced_option("--moe-host-mb", "MiB|SIZE|auto|off",
                       "MoE expert bytes kept in pinned host RAM (auto: fit --vram-budget)",
                       &f.moe_host_mb);
    ap.advanced_option("--min-confidence", "F",
                       "minimum draft token probability threshold [0, 1] (0 disables adaptive cutoff)",
                       &f.min_confidence);
    ap.advanced_option("--draft-tokens", "N",
                       "maximum speculative draft tokens per round [1, 16]",
                       &f.draft_tokens);
    ap.advanced_option("--draft-shortlist", "PATH", "custom uint32 draft shortlist binary for DSpark",
                       &f.draft_shortlist);
    ap.advanced_option("--ple-path", "PATH", "external PLE n-gram table checkpoint", &f.ple_path);
    ap.advanced_option("--layer-policy", "SPEC", "per-layer dense weight policy override", &f.layer_policy);
    ap.advanced_option("--quant-override-dir", "DIR", "directory with GPTQ INT4 safetensors overrides",
                       &f.quant_override_dir);
    ap.advanced_option("--ablate", "PATH", "ablation safetensors path", &f.ablate);
    ap.advanced_option("--steer", "PATH", "steering vector safetensors path", &f.steer);
    ap.advanced_option("--steer-scale", "F", "multiplier for steering alphas (default: 1.0)", &f.steer_scale);
    ap.advanced_option("--min-park-tokens", "N", "minimum prompt length for KV parking (default: 256)",
                       &f.min_park_tokens);
    ap.advanced_option("--qcache-dir", "DIR", "on-disk quantized dense weight cache directory", &f.qcache_dir);
    ap.advanced_flag("--no-qcache", "disable on-disk quantized dense weight cache", &f.no_qcache);
    ap.advanced_flag("--no-cuda-graphs", "disable CUDA graph capture and replay", &f.no_cuda_graphs);
}

Options build_engine_options(const ArgParser& ap, const EngineFlags& f) {
    Options opt = options_from_env();

    if (!f.model.empty()) opt.model_path = f.model;
    if (ap.given("--profile")) {
        opt.preset = parse::named("--profile", f.profile, gpu::k_preset_names);
    }
    for (const std::string& raw : f.quant) {
        for (const std::string_view item : parse::split(raw, ',')) {
            const std::string_view part = parse::trim_ascii(item);
            if (part.empty()) parse::fail("--quant", raw, "empty entry in quantization spec");
            const std::size_t eq = part.find('=');
            if (eq == std::string_view::npos) {
                parse::fail("--quant", raw,
                            "expected component=format (dense, exl3_dense, draft, kv, vision)");
            }
            const std::string comp = parse::ascii_lower(parse::trim_ascii(part.substr(0, eq)));
            const std::string fmt = parse::ascii_lower(parse::trim_ascii(part.substr(eq + 1)));
            if (comp == "dense") {
                opt.overrides.dense = parse::named("--quant", raw, weights::k_dense_names, fmt);
            } else if (comp == "exl3_dense") {
                opt.overrides.exl3_dense =
                    parse::named("--quant", raw, weights::k_exl3_dense_names, fmt);
            } else if (comp == "draft") {
                opt.overrides.draft = parse::named("--quant", raw, weights::k_dense_names, fmt);
            } else if (comp == "kv") {
                opt.overrides.kv = parse::named("--quant", raw, kv::k_format_names, fmt);
            } else if (comp == "vision") {
                opt.overrides.vision = parse::named("--quant", raw, gpu::k_vision_format_names, fmt);
            } else {
                parse::fail("--quant", raw,
                            "unknown component '" + comp +
                                "' (expected dense, exl3_dense, draft, kv, vision)");
            }
        }
    }
    if (ap.given("--ctx")) opt.overrides.ctx = parse_ctx_limit(f.ctx);
    if (ap.given("--prefill-chunk")) opt.overrides.prefill_chunk_tokens = f.prefill_chunk;
    if (ap.given("--drafter") && f.drafter != "auto") {
        opt.overrides.drafter = parse::named("--drafter", f.drafter, draft::k_kind_names);
    } else if (f.spec) {
        opt.overrides.drafter = draft::Kind::dspark;
    }
    if (ap.given("--drafter-path")) opt.drafter.weights_path = f.drafter_path;
    if (ap.given("--draft-shortlist")) opt.drafter.shortlist_path = f.draft_shortlist;
    if (ap.given("--suffix-corpus")) opt.drafter.suffix_corpus_path = f.suffix_corpus;
    if (opt.drafter.suffix_corpus_path.has_value() && opt.overrides.drafter == draft::Kind::none) {
        throw ArgError("--suffix-corpus needs a drafter: use --drafter auto|suffix|hybrid|dflash2, "
                       "not --drafter none");
    }
    if (ap.given("--min-confidence")) {
        opt.drafter.min_confidence = static_cast<float>(f.min_confidence);
        opt.drafter.min_confidence_explicit = true;
    }
    if (ap.given("--draft-tokens")) {
        opt.drafter.max_tokens = f.draft_tokens;
        opt.drafter.max_tokens_explicit = true;
    }
    if (ap.given("--embed-host")) {
        const std::string v = parse::ascii_lower(f.embed_host);
        if (v == "on") opt.overrides.is_embed_host = true;
        else if (v == "off") opt.overrides.is_embed_host = false;
        else if (v == "auto") opt.overrides.is_embed_host.reset();
        else parse::fail("--embed-host", f.embed_host, "expected auto, on, or off");
    }
    if (ap.given("--kv-grow")) {
        const std::string v = parse::ascii_lower(f.kv_grow);
        if (v == "on") opt.kv_grow = true;
        else if (v == "off") opt.kv_grow = false;
        else parse::fail("--kv-grow", f.kv_grow, "expected on or off");
    }
    if (ap.given("--vision")) {
        const std::string v = parse::ascii_lower(f.vision);
        if (v == "on") opt.overrides.has_vision = true;
        else if (v == "off") opt.overrides.has_vision = false;
        else if (v == "auto") opt.overrides.has_vision.reset();
        else opt.vision_path = f.vision;
    }
    if (ap.given("--ple-path")) opt.ple_path = f.ple_path;
    if (ap.given("--layer-policy")) {
        auto saved_dir = opt.weight_overrides.quant_override_dir;
        opt.weight_overrides = weights::parse_overrides(f.layer_policy);
        if (!opt.weight_overrides.quant_override_dir.has_value()) {
            opt.weight_overrides.quant_override_dir = std::move(saved_dir);
        }
    }
    if (ap.given("--quant-override-dir")) opt.weight_overrides.quant_override_dir = f.quant_override_dir;
    if (ap.given("--ablate")) opt.edit.ablation_path = f.ablate;
    if (ap.given("--steer")) opt.edit.steer_path = f.steer;
    if (ap.given("--steer-scale")) opt.edit.steer_scale = static_cast<float>(f.steer_scale);
    if (ap.given("--kv-host-budget")) parse_host_budget(f.kv_host_budget, opt.tier);
    if (ap.given("--vram-budget")) opt.vram_budget_bytes = parse_vram_budget("--vram-budget", f.vram_budget);
    if (ap.given("--moe-host-mb")) opt.moe_host_bytes = parse_moe_host("--moe-host-mb", f.moe_host_mb);
    if (ap.given("--kv-disk")) {
        const std::string v = parse::ascii_lower(f.kv_disk);
        if (v == "off") {
            opt.tier.disk_dir.reset();
            opt.tier.disk_budget_bytes.reset();
        } else {
            opt.tier.disk_dir = v == "auto" ? default_kv_disk_dir() : std::filesystem::path(f.kv_disk);
        }
    }
    if (ap.given("--kv-disk-budget")) opt.tier.disk_budget_bytes = parse::bytes("--kv-disk-budget", f.kv_disk_budget);
    if (opt.tier.disk_dir.has_value() && !opt.tier.disk_budget_bytes.has_value()) {
        opt.tier.disk_budget_bytes = tier::k_default_disk_budget_bytes;
    }
    if (ap.given("--min-park-tokens")) opt.tier.min_park_tokens = f.min_park_tokens;
    if (f.no_cuda_graphs) opt.use_cuda_graphs = false;
    if (ap.given("--device")) opt.device_index = f.device;

    qcache::Config qc{};
    qc.enabled = !env::flag("SEPPIA_NO_QCACHE").value_or(false);
    qc.dir = qcache::default_dir();
    if (ap.given("--qcache-dir")) qc.dir = f.qcache_dir;
    if (f.no_qcache) qc.enabled = false;
    qcache::configure(std::move(qc));

    validate_options(opt);
    return opt;
}

}
