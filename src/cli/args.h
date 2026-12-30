#pragma once

#include "seppia/engine.h"
#include "seppia/types.h"
#include "text/grammar.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::engine {
struct PlanHardware;
}

namespace seppia::cli {

struct ArgError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct HelpRequested : std::exception {
    bool all = false;
    const char* what() const noexcept override { return "help"; }
};

class ArgParser {
  public:
    using Target = std::variant<bool*, std::string*, std::vector<std::string>*, int*, double*>;
    using Accepts = bool (*)(std::string_view);

    enum class ValueKind : uint8_t {
        flag = 0,
        string,
        string_list,
        integer,
        floating,
    };

    struct Option {
        std::string name;
        std::string metavar;
        std::string help;
        Target target;
        std::vector<std::string> choices;
        bool required = false;
        bool given = false;
        bool advanced = false;
        std::optional<std::string> bare;
        Accepts accepts;
        Accepts positional_accepts;

        ValueKind value_kind() const noexcept {
            if (std::holds_alternative<bool*>(target)) return ValueKind::flag;
            if (std::holds_alternative<std::string*>(target)) return ValueKind::string;
            if (std::holds_alternative<std::vector<std::string>*>(target)) {
                return ValueKind::string_list;
            }
            if (std::holds_alternative<int*>(target)) return ValueKind::integer;
            return ValueKind::floating;
        }
        bool is_toggle() const noexcept { return bare.has_value(); }
    };

    struct Alias {
        std::string name;
        std::string canonical;
        std::optional<std::string> value;
    };

    struct Positional {
        std::string metavar;
        std::string help;
        std::string* out = nullptr;
        bool required = false;
        bool given = false;
    };

    struct ExclusiveGroup {
        std::vector<std::string> names;
    };

    ArgParser(std::string prog, std::string description);

    void positional(std::string metavar, std::string help, std::string* out, bool required = false);
    void section(std::string heading);
    void flag(std::string name, std::string help, bool* out);
    void option(std::string name, std::string metavar, std::string help, std::string* out,
                std::vector<std::string> choices = {}, bool required = false);
    void option(std::string name, std::string metavar, std::string help,
                std::vector<std::string>* out, bool required = false);
    void option(std::string name, std::string metavar, std::string help, int* out,
                bool required = false);
    void option(std::string name, std::string metavar, std::string help, double* out,
                bool required = false);
    void toggle(std::string name, std::string metavar, std::string help, std::string* out,
                std::string bare, Accepts accepts, Accepts positional_accepts = {});

    void advanced_flag(std::string name, std::string help, bool* out);
    void advanced_toggle(std::string name, std::string metavar, std::string help, std::string* out,
                         std::string bare, Accepts accepts) {
        toggle(std::move(name), std::move(metavar), std::move(help), out, std::move(bare),
               std::move(accepts));
        args_.back().advanced = true;
    }
    template <class... A>
    void advanced_option(A&&... a) {
        option(std::forward<A>(a)...);
        args_.back().advanced = true;
    }

    void alias(std::string alias, std::string name, std::optional<std::string> value = std::nullopt);
    void exclusive(std::vector<std::string> names);
    void positional_exclusive(std::vector<std::string> names);

    void parse_or_throw(int argc, char** argv);
    void parse(int argc, char** argv);
    bool given(std::string_view name) const noexcept;
    bool has_option(std::string_view name) const noexcept;
    std::string canonical_name(std::string_view name) const;
    bool is_flag_option(std::string_view name) const noexcept;
    bool is_repeatable_option(std::string_view name) const noexcept;
    std::vector<std::string> conflicts_with(std::string_view name) const;

    std::string usage() const;
    std::string help(bool all = false) const;
    std::string suggest(std::string_view token) const;

    std::string_view prog() const noexcept { return prog_; }
    std::string_view description() const noexcept { return description_; }
    std::span<const Option> options() const noexcept { return args_; }
    std::span<const Alias> aliases() const noexcept { return aliases_; }
    std::span<const Positional> positionals() const noexcept { return positionals_; }
    std::span<const ExclusiveGroup> exclusive_groups() const noexcept { return groups_; }
    std::span<const std::string> positional_exclusives() const noexcept {
        return positional_exclusive_;
    }

  private:
    struct ResolvedOption {
        Option* arg = nullptr;
        std::optional<std::string> forced;
        bool aliased = false;
    };

    static bool is_flag(const Option& arg) noexcept { return arg.value_kind() == ValueKind::flag; }
    void add_option(std::string name, std::string metavar, std::string help, Target target,
                    std::vector<std::string> choices, bool required);
    const Option* lookup(std::string_view name) const noexcept;
    Option* find(std::string_view name) noexcept;
    const Option* find(std::string_view name) const noexcept;
    const Alias* find_alias(std::string_view name) const noexcept;
    ResolvedOption resolve_option(std::string_view token) noexcept;
    void store(Option& arg, const std::string& value);
    void check_groups(const Option& arg) const;
    void finish(const std::vector<std::string>& unrecognized) const;

    std::string prog_;
    std::string description_;
    std::vector<Positional> positionals_;
    std::vector<Option> args_;
    std::vector<Alias> aliases_;
    std::vector<std::pair<std::size_t, std::string>> sections_;
    std::vector<ExclusiveGroup> groups_;
    std::vector<std::string> positional_exclusive_;
};

struct EngineFlags {
    std::string model;
    std::string profile = "auto";
    std::vector<std::string> quant;
    std::string ctx;
    int prefill_chunk = 0;
    std::string drafter;
    bool spec = false;
    std::string drafter_path;
    std::string draft_shortlist;
    std::string suffix_corpus;
    double min_confidence = 0.8;
    int draft_tokens = 7;
    int draft_experts = 0;
    std::string draft_profile;
    std::string prompt_skip;
    std::string embed_host;
    std::string kv_grow;
    std::string kv_resident;
    std::string vision;
    std::string vision_path;
    std::string ple_path;
    std::string ple_io;
    std::string ple_cache;
    std::vector<std::string> extra_weights;
    bool verify_pack = false;
    std::vector<std::string> lora;
    std::string lora_mode;
    std::string layer_policy;
    std::string quant_override_dir;
    std::string ablate;
    std::string steer;
    double steer_scale = 1.0;
    std::vector<std::string> control_vector;
    std::string control_layer_range;
    std::string kv_host_budget;
    std::string kv_pool_tokens;
    std::string kv_pool_floor_tokens;
    std::string vram_budget;
    std::string vram_reserve;
    std::string vram_reserve_mib;
    std::string moe_host_budget;
    std::string moe_host_mb;
    std::string spill_mode;
    std::string lm_head_q6;
    std::string peer_gpus;
    std::vector<std::string> plan_reclaim;
    std::vector<std::string> plan_reclaim_mib;
    bool gpu_plan = false;
    std::string kv_disk;
    std::string kv_disk_budget;
    int min_park_tokens = 256;
    std::string max_batch;
    std::string checkpoint_slots;
    std::string cache_isolation;
    int itl_target_ms = 0;
    int kv_idle_reclaim_ms = 60000;
    std::string multi_slot_spec;
    std::string qcache_dir;
    std::string qcache;
    std::string cuda_graphs;
    std::string strict_fastpath;
    int device = 0;
};

struct ServeFlags {
    EngineFlags engine;
    std::string host = "127.0.0.1";
    std::string listen;
    std::string admin_host = "127.0.0.1";
    std::string model_id;
    std::vector<std::string> models;
    std::string models_config;
    std::string models_preset;
    std::string chat_template;
    std::string model_cache;
    std::string log_level = "INFO";
    std::string structured_outputs_opt = "on";
    std::string thinking_loop_guard_opt = "off";
    std::string default_effort;
    std::string thinking_close_note{text::k_default_thinking_close_note};
    std::string thinking_loop_note{text::k_default_thinking_loop_note};
    std::string api_key;
    std::string api_key_file;
    std::string admin_api_key;
    std::string admin_api_key_file;
    std::string lora_dir;
    std::string log_format = "text";
    std::string lang = "en";
    std::string cors_origin = "*";
    int port = 8003;
    int admin_port = 0;
    int stats_history = 240;
    int rpm_limit = 0;
    int tpm_limit = 0;
    int max_queue = 64;
    int max_connections = 1024;
    int max_loaded_models = 1;
    double queue_timeout_s = 60.0;
    double drain_timeout_s = 30.0;
    int max_model_len = 0;
    int thinking_answer_reserve_tokens = 512;
    int thinking_max_tokens = 0;
    int image_max_tokens = 4096;
    int max_images = 16;
    int max_image_tokens = 32768;
    double temperature = -1.0;
    double top_p = -1.0;
    int top_k = -1;
    double min_p = 0.0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    double repeat_penalty = 1.0;
    int repeat_last_n = 0;
    std::string banner = "on";
    bool hud = false;
    bool zdr = false;
    bool unsafe_admin_no_auth = false;
};

struct BenchFlags {
    EngineFlags engine;
    int tokens = 512;
    int runs = 3;
    int repeat_long = 1;
    int limit = 0;
    double temperature = 0.0;
    std::string effort;
    std::string suite_spec = "v3";
    std::string bench_dir;
    std::string lengths_spec;
    std::string concurrency;
    int requests = 0;
    bool mixed_prefill = false;
    bool par_test = false;
    std::string json_out;
};

struct ValidateFlags {
    EngineFlags engine;
    std::string golden = "tests/golden/model";
    std::string cases_filter;
    std::string prompts_path;
    std::string record_logits_path;
    std::string compare_logits_path;
    std::string verify_path_file;
    std::string json_out;
    std::string effort;
    int decode_steps = 8;
    int gen_tokens = 0;
    double temperature = 0.0;
    bool generate_mode = false;
    int path_tokens = 0;
    double tie_margin = 0.5;
    double max_gap_rate = -1.0;
    double max_kl = 0.25;
    double max_mean_kl = 0.01;
    double min_top1 = 0.95;
};

struct WarmupFlags {
    EngineFlags engine;
    std::string preset = "opencode";
    std::string messages;
    std::string effort;
    bool dry_run = false;
};

struct DoctorFlags {
    std::string model;
    int device = 0;
    bool json_out = false;
};

struct PplFlags {
    EngineFlags engine;
    std::string corpus_path;
    std::string out_path;
    std::string domains_filter;
    int window = 0;
    int stride = 0;
    int max_tokens = 0;
    int prefill_eval_stride = 0;
    int prefill_tail_tokens = 0;
    bool add_bos = false;
    bool allow_special = false;
};

struct SuffixBuildFlags {
    std::string model;
    std::string out_path;
    std::vector<std::string> inputs;
    std::vector<std::string> sources;
    std::string since = "90d";
    std::string max_tokens = "16M";
    bool no_tools = false;
    bool thinking = false;
    bool stats = false;
};

struct PlanFlags {
    EngineFlags engine;
    bool as_json = false;
};

enum class CommandId : uint8_t {
    serve = 0,
    bench,
    ppl,
    validate,
    warmup,
    suffix_build,
    doctor,
    plan,
};

inline constexpr std::size_t k_command_count = static_cast<std::size_t>(CommandId::plan) + 1;

struct CommandSchema {
    using FlagsStorage = std::variant<ServeFlags, BenchFlags, PplFlags, ValidateFlags,
                                      WarmupFlags, SuffixBuildFlags, DoctorFlags, PlanFlags>;
    CommandId id = CommandId::serve;
    std::string_view name;
    std::string_view description;
    std::unique_ptr<FlagsStorage> storage;
    ArgParser parser;
};

bool is_toggle_token(std::string_view value);
bool parse_toggle_bool(std::string_view key, std::string_view value);
std::size_t parse_model_cache_bytes(std::string_view spec);
std::vector<int> parse_concurrency_list(std::string_view spec);
void validate_effort_value(std::string_view key, std::string_view value);
void check_range(double v, double lo, double hi, const char* msg);

std::filesystem::path default_kv_disk_dir();
void add_engine_flags(ArgParser& ap, EngineFlags& flags);
Options build_engine_options(const ArgParser& ap, const EngineFlags& flags, bool default_kv_disk = false);
void use_offline_lora(Options& options);
std::string served_model_name(const Options& options, const Engine& engine);

struct ServeEnvConfig {
    std::string api_key;
    std::string admin_api_key;
    std::string resolved_lang;
};

void add_flags(ArgParser& ap, ServeFlags& flags);
ServeEnvConfig resolve_serve_env(const ArgParser& ap, ServeFlags& flags);
void check_flags(const ArgParser& ap, const ServeFlags& flags, int max_single_image_tokens);
int parse_thinking_loop_guard(std::string_view value);
std::pair<std::string, int> parse_listen_addr(std::string_view addr);

void add_flags(ArgParser& ap, BenchFlags& flags);
void check_flags(const BenchFlags& flags);

void add_flags(ArgParser& ap, ValidateFlags& flags);
void check_flags(const ArgParser& ap, const ValidateFlags& flags);

void add_flags(ArgParser& ap, WarmupFlags& flags);
void check_flags(const ArgParser& ap, const WarmupFlags& flags, const Options& opt);

void add_flags(ArgParser& ap, DoctorFlags& flags);
void check_flags(const DoctorFlags& flags);

void add_flags(ArgParser& ap, PplFlags& flags);
void check_flags(const PplFlags& flags, const Options& opt, bool gpu_plan);

void add_flags(ArgParser& ap, SuffixBuildFlags& flags);
void check_flags(const SuffixBuildFlags& flags);

void add_flags(ArgParser& ap, PlanFlags& f);

int run_plan_options(const Options& options, bool as_json, const engine::PlanHardware& hw,
                     std::ostream& out = std::cout, std::ostream& err = std::cerr);

int run_plan(int argc, char** argv, const engine::PlanHardware& hw, std::ostream& out = std::cout,
             std::ostream& err = std::cerr);

std::vector<CommandSchema> all_command_schemas();

}
