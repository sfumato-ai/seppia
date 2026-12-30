#include "cli/args.h"
#include "core/os.h"
#include "engine/options.h"
#include "matrix_ledger.h"
#include "seppia/engine.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;

struct ArgvBuf {
    std::vector<std::string> storage;
    std::vector<char*> argv;

    explicit ArgvBuf(const std::vector<std::string>& args) {
        storage = args;
        argv.reserve(storage.size());
        for (std::string& s : storage) argv.push_back(s.data());
    }

    int argc() const noexcept { return static_cast<int>(argv.size()); }
    char** data() noexcept { return argv.data(); }
};

cli::CommandSchema fresh_schema(cli::CommandId id) {
    for (cli::CommandSchema& sc : cli::all_command_schemas()) {
        if (sc.id == id) return std::move(sc);
    }
    throw Failure("unknown CommandId");
}

std::string sample_value_for(const cli::ArgParser::Option& opt) {
    if (!opt.choices.empty()) return opt.choices.front();
    if (opt.bare.has_value()) return *opt.bare;
    switch (opt.value_kind()) {
        case cli::ArgParser::ValueKind::flag:
            return {};
        case cli::ArgParser::ValueKind::integer:
            return "1";
        case cli::ArgParser::ValueKind::floating:
            return "0.5";
        case cli::ArgParser::ValueKind::string:
        case cli::ArgParser::ValueKind::string_list:
            return "sample_val";
    }
    return "sample_val";
}

std::vector<std::string> base_required_argv(const cli::ArgParser& ap,
                                            std::string_view skip_opt = {}) {
    std::vector<std::string> args = {std::string(ap.prog())};
    for (const cli::ArgParser::Positional& pos : ap.positionals()) {
        if (pos.required) args.push_back("model_dir");
    }
    for (const cli::ArgParser::Option& opt : ap.options()) {
        if (!opt.required || opt.name == skip_opt) continue;
        args.push_back(opt.name);
        if (opt.value_kind() != cli::ArgParser::ValueKind::flag) {
            args.push_back(sample_value_for(opt));
        }
    }
    return args;
}

void append_option_tokens(std::vector<std::string>& args, const cli::ArgParser::Option& opt) {
    args.push_back(opt.name);
    if (opt.value_kind() != cli::ArgParser::ValueKind::flag) {
        args.push_back(sample_value_for(opt));
    }
}

void test_all_eight_subcommands(MatrixLedger& ledger) {
    const std::vector<cli::CommandSchema> schemas = cli::all_command_schemas();
    SEPPIA_TEST_EQ(schemas.size(), cli::k_command_count);
    SEPPIA_TEST_EQ(schemas.size(), std::size_t{8});

    static constexpr std::array<std::string_view, 8> k_expected_cmds{{
        "serve",
        "bench",
        "ppl",
        "validate",
        "warmup",
        "suffix-build",
        "doctor",
        "plan",
    }};

    for (std::size_t ci = 0; ci < schemas.size(); ++ci) {
        const cli::CommandSchema& sc = schemas[ci];
        SEPPIA_TEST_EQ(sc.name, k_expected_cmds[ci]);
        SEPPIA_TEST_CHECK(!sc.parser.help(false).empty());
        SEPPIA_TEST_CHECK(!sc.parser.help(true).empty());
        SEPPIA_TEST_CHECK(sc.parser.help(true).size() >= sc.parser.help(false).size());

        int assertions = 3;

        {
            cli::CommandSchema probe = fresh_schema(sc.id);
            ArgvBuf h1({std::string(sc.parser.prog()), "--help"});
            SEPPIA_TEST_THROWS(probe.parser.parse_or_throw(h1.argc(), h1.data()),
                               cli::HelpRequested);
            ArgvBuf h2({std::string(sc.parser.prog()), "--help-all"});
            SEPPIA_TEST_THROWS(probe.parser.parse_or_throw(h2.argc(), h2.data()),
                               cli::HelpRequested);
            assertions += 2;
        }

        for (const cli::ArgParser::Positional& pos : sc.parser.positionals()) {
            if (pos.required) {
                cli::CommandSchema probe = fresh_schema(sc.id);
                std::vector<std::string> missing = {std::string(sc.parser.prog())};
                ArgvBuf av(missing);
                SEPPIA_TEST_THROWS(probe.parser.parse_or_throw(av.argc(), av.data()),
                                   cli::ArgError);
                ++assertions;
            }
        }

        for (const cli::ArgParser::Option& opt : sc.parser.options()) {
            cli::CommandSchema probe = fresh_schema(sc.id);
            std::vector<std::string> ok_args = base_required_argv(sc.parser, opt.name);
            append_option_tokens(ok_args, opt);
            ArgvBuf av_ok(ok_args);
            probe.parser.parse_or_throw(av_ok.argc(), av_ok.data());
            SEPPIA_TEST_CHECK(probe.parser.given(opt.name));
            ++assertions;

            if (opt.value_kind() == cli::ArgParser::ValueKind::flag) {
                cli::CommandSchema bad = fresh_schema(sc.id);
                std::vector<std::string> bad_args = base_required_argv(sc.parser, opt.name);
                bad_args.push_back(opt.name + "=unexpected");
                ArgvBuf av_bad(bad_args);
                SEPPIA_TEST_THROWS(bad.parser.parse_or_throw(av_bad.argc(), av_bad.data()),
                                   cli::ArgError);
                ++assertions;
            } else if (!opt.is_toggle()) {
                cli::CommandSchema miss = fresh_schema(sc.id);
                std::vector<std::string> miss_args = base_required_argv(sc.parser, opt.name);
                miss_args.push_back(opt.name);
                ArgvBuf av_miss(miss_args);
                SEPPIA_TEST_THROWS(miss.parser.parse_or_throw(av_miss.argc(), av_miss.data()),
                                   cli::ArgError);
                ++assertions;
            } else {
                cli::CommandSchema bare = fresh_schema(sc.id);
                std::vector<std::string> bare_args = base_required_argv(sc.parser, opt.name);
                bare_args.push_back(opt.name);
                ArgvBuf av_bare(bare_args);
                bare.parser.parse_or_throw(av_bare.argc(), av_bare.data());
                SEPPIA_TEST_CHECK(bare.parser.given(opt.name));
                ++assertions;
            }

            if (!opt.choices.empty()) {
                cli::CommandSchema bad = fresh_schema(sc.id);
                std::vector<std::string> bad_args = base_required_argv(sc.parser, opt.name);
                bad_args.push_back(opt.name);
                bad_args.push_back("__invalid_choice_xyz__");
                ArgvBuf av_bad(bad_args);
                SEPPIA_TEST_THROWS(bad.parser.parse_or_throw(av_bad.argc(), av_bad.data()),
                                   cli::ArgError);
                ++assertions;
            } else if (opt.value_kind() == cli::ArgParser::ValueKind::integer ||
                       opt.value_kind() == cli::ArgParser::ValueKind::floating) {
                cli::CommandSchema bad = fresh_schema(sc.id);
                std::vector<std::string> bad_args = base_required_argv(sc.parser, opt.name);
                bad_args.push_back(opt.name);
                bad_args.push_back("not_a_number");
                ArgvBuf av_bad(bad_args);
                SEPPIA_TEST_THROWS(bad.parser.parse_or_throw(av_bad.argc(), av_bad.data()),
                                   cli::ArgError);
                ++assertions;
            } else if (opt.value_kind() == cli::ArgParser::ValueKind::string_list) {
                cli::CommandSchema rep = fresh_schema(sc.id);
                std::vector<std::string> rep_args = base_required_argv(sc.parser, opt.name);
                append_option_tokens(rep_args, opt);
                append_option_tokens(rep_args, opt);
                ArgvBuf av_rep(rep_args);
                rep.parser.parse_or_throw(av_rep.argc(), av_rep.data());
                SEPPIA_TEST_CHECK(rep.parser.given(opt.name));
                ++assertions;
            }
        }

        for (const cli::ArgParser::Alias& al : sc.parser.aliases()) {
            SEPPIA_TEST_CHECK(sc.parser.has_option(al.canonical));
            const cli::ArgParser::Option* target_opt = nullptr;
            for (const cli::ArgParser::Option& o : sc.parser.options()) {
                if (o.name == al.canonical) {
                    target_opt = &o;
                    break;
                }
            }
            SEPPIA_TEST_CHECK(target_opt != nullptr);
            cli::CommandSchema probe = fresh_schema(sc.id);
            std::vector<std::string> args = base_required_argv(sc.parser, al.canonical);
            args.push_back(al.name);
            if (!al.value.has_value() &&
                target_opt->value_kind() != cli::ArgParser::ValueKind::flag) {
                args.push_back(sample_value_for(*target_opt));
            }
            ArgvBuf av(args);
            probe.parser.parse_or_throw(av.argc(), av.data());
            SEPPIA_TEST_CHECK(probe.parser.given(al.canonical));
            ++assertions;

            if (al.value.has_value()) {
                cli::CommandSchema bad = fresh_schema(sc.id);
                std::vector<std::string> bad_args = base_required_argv(sc.parser, al.canonical);
                bad_args.push_back(al.name + "=extra");
                ArgvBuf av_bad(bad_args);
                SEPPIA_TEST_THROWS(bad.parser.parse_or_throw(av_bad.argc(), av_bad.data()),
                                   cli::ArgError);
                ++assertions;
            }
        }

        for (const cli::ArgParser::ExclusiveGroup& grp : sc.parser.exclusive_groups()) {
            for (std::size_t i = 0; i < grp.names.size(); ++i) {
                for (std::size_t j = i + 1; j < grp.names.size(); ++j) {
                    const cli::ArgParser::Option* a = nullptr;
                    const cli::ArgParser::Option* b = nullptr;
                    for (const cli::ArgParser::Option& o : sc.parser.options()) {
                        if (o.name == grp.names[i]) a = &o;
                        if (o.name == grp.names[j]) b = &o;
                    }
                    SEPPIA_TEST_CHECK(a != nullptr && b != nullptr);
                    cli::CommandSchema conflict = fresh_schema(sc.id);
                    std::vector<std::string> args = base_required_argv(sc.parser);
                    append_option_tokens(args, *a);
                    append_option_tokens(args, *b);
                    ArgvBuf av(args);
                    SEPPIA_TEST_THROWS(conflict.parser.parse_or_throw(av.argc(), av.data()),
                                       cli::ArgError);
                    ++assertions;
                }
            }
        }

        ledger.record_positive("M3", "cmd:" + std::string(sc.name), "schema_full_sweep",
                               "roundtrip", assertions);
    }
}

void test_env_precedence_and_cache_isolation(MatrixLedger& ledger) {
    TempDir tmp("cli_flag_contract");
    auto make_file = [&](std::string_view name, std::string_view content = "0\n1\n") {
        const std::filesystem::path p = tmp.child(name);
        write_text_file(p, content);
        return os::path_utf8(p);
    };
    auto make_dir = [&](std::string_view name) {
        const std::filesystem::path p = tmp.child(name);
        std::filesystem::create_directories(p);
        return os::path_utf8(p);
    };

    const std::string env_draft = make_dir("env_draft");
    const std::string cli_draft = make_dir("cli_draft");
    const std::string env_sl = make_file("env_sl.bin");
    const std::string cli_sl = make_file("cli_sl.bin");
    const std::string env_corp = make_file("env_corp.bin");
    const std::string cli_corp = make_file("cli_corp.bin");
    const std::string env_prof = make_file("env_prof.txt");
    const std::string cli_prof = make_file("cli_prof.txt");
    const std::string env_qdir = make_dir("env_qdir");
    const std::string cli_qdir = make_dir("cli_qdir");
    const std::string env_ab = make_file("env_ab.st");
    const std::string cli_ab = make_file("cli_ab.st");
    const std::string env_st = make_file("env_st.st");
    const std::string cli_st = make_file("cli_st.st");
    const std::string env_cv = make_file("env_cv.gguf");
    const std::string cli_cv = make_file("cli_cv.gguf");
    const std::string env_cv_spec = env_cv + ":0.5";
    const std::string cli_cv_spec = cli_cv + ":1.2";

    struct EnvCase {
        std::string env_name;
        std::string env_val;
        std::vector<std::string> cli_override;
        std::function<bool(const Options&)> check_env;
        std::function<bool(const Options&)> check_cli;
    };

    const std::vector<EnvCase> cases = {
        {"SEPPIA_MODEL", "env_model_path", {"cli_model_path"},
         [](const Options& o) { return os::path_utf8(o.model_path) == "env_model_path"; },
         [](const Options& o) { return os::path_utf8(o.model_path) == "cli_model_path"; }},
        {"SEPPIA_VISION_PATH", "env_vision.gguf", {"--vision-path", "cli_vision.gguf"},
         [](const Options& o) {
             return o.vision_path.has_value() && os::path_utf8(*o.vision_path) == "env_vision.gguf";
         },
         [](const Options& o) {
             return o.vision_path.has_value() && os::path_utf8(*o.vision_path) == "cli_vision.gguf";
         }},
        {"SEPPIA_PLE_PATH", "env_ple.gguf", {"--ple-path", "cli_ple.gguf"},
         [](const Options& o) {
             return o.ple_path.has_value() && os::path_utf8(*o.ple_path) == "env_ple.gguf";
         },
         [](const Options& o) {
             return o.ple_path.has_value() && os::path_utf8(*o.ple_path) == "cli_ple.gguf";
         }},
        {"SEPPIA_PLE_IO", "mmap", {"--ple-io", "direct"},
         [](const Options& o) { return o.ple_io == PleIoPreference::mmap; },
         [](const Options& o) { return o.ple_io == PleIoPreference::direct; }},
        {"SEPPIA_PLE_CACHE", "512mb", {"--ple-cache", "1gb"},
         [](const Options& o) {
             return o.ple_cache_bytes.has_value() && *o.ple_cache_bytes == (std::size_t{512} << 20);
         },
         [](const Options& o) {
             return o.ple_cache_bytes.has_value() && *o.ple_cache_bytes == (std::size_t{1} << 30);
         }},
        {"SEPPIA_DEVICE", "2", {"--device", "3"},
         [](const Options& o) { return o.device_index == 2; },
         [](const Options& o) { return o.device_index == 3; }},
        {"SEPPIA_PROFILE", "4090", {"--profile", "5090"},
         [](const Options& o) { return o.preset == mem::Preset::rtx_4090; },
         [](const Options& o) { return o.preset == mem::Preset::rtx_5090; }},
        {"SEPPIA_QUANT", "kv=k8v4", {"--quant", "kv=bf16"},
         [](const Options& o) { return o.overrides.kv == kv::Format::k8v4; },
         [](const Options& o) { return o.overrides.kv == kv::Format::bf16; }},
        {"SEPPIA_CTX", "4096", {"--ctx", "8192"},
         [](const Options& o) {
             return o.overrides.ctx.has_value() && o.overrides.ctx->tokens == 4096;
         },
         [](const Options& o) {
             return o.overrides.ctx.has_value() && o.overrides.ctx->tokens == 8192;
         }},
        {"SEPPIA_PREFILL_CHUNK", "256", {"--prefill-chunk", "512"},
         [](const Options& o) { return o.overrides.prefill_chunk_tokens == 256; },
         [](const Options& o) { return o.overrides.prefill_chunk_tokens == 512; }},
        {"SEPPIA_DRAFTER", "suffix", {"--drafter", "none"},
         [](const Options& o) { return o.overrides.drafter == spec::Kind::suffix; },
         [](const Options& o) { return o.overrides.drafter == spec::Kind::none; }},
        {"SEPPIA_DRAFTER_PATH", env_draft, {"--drafter-path", cli_draft},
         [&](const Options& o) {
             return o.drafter.weights_path.has_value() &&
                    os::path_utf8(*o.drafter.weights_path) == env_draft;
         },
         [&](const Options& o) {
             return o.drafter.weights_path.has_value() &&
                    os::path_utf8(*o.drafter.weights_path) == cli_draft;
         }},
        {"SEPPIA_DRAFT_SHORTLIST", env_sl, {"--draft-shortlist", cli_sl},
         [&](const Options& o) {
             return o.drafter.shortlist_path.has_value() &&
                    os::path_utf8(*o.drafter.shortlist_path) == env_sl;
         },
         [&](const Options& o) {
             return o.drafter.shortlist_path.has_value() &&
                    os::path_utf8(*o.drafter.shortlist_path) == cli_sl;
         }},
        {"SEPPIA_SUFFIX_CORPUS", env_corp, {"--suffix-corpus", cli_corp},
         [&](const Options& o) {
             return o.drafter.suffix_corpus_path.has_value() &&
                    os::path_utf8(*o.drafter.suffix_corpus_path) == env_corp;
         },
         [&](const Options& o) {
             return o.drafter.suffix_corpus_path.has_value() &&
                    os::path_utf8(*o.drafter.suffix_corpus_path) == cli_corp;
         }},
        {"SEPPIA_MIN_CONFIDENCE", "0.4", {"--min-confidence", "0.75"},
         [](const Options& o) { return o.drafter.min_confidence_explicit; },
         [](const Options& o) { return o.drafter.min_confidence > 0.7f; }},
        {"SEPPIA_DRAFT_TOKENS", "5", {"--draft-tokens", "7"},
         [](const Options& o) { return o.drafter.max_tokens == 5; },
         [](const Options& o) { return o.drafter.max_tokens == 7; }},
        {"SEPPIA_DRAFT_EXPERTS", "4", {"--draft-experts", "8"},
         [](const Options& o) { return o.drafter.max_active_experts == 4; },
         [](const Options& o) { return o.drafter.max_active_experts == 8; }},
        {"SEPPIA_DRAFT_PROFILE", env_prof, {"--draft-profile", cli_prof},
         [&](const Options& o) {
             return o.drafter.expert_profile_path.has_value() &&
                    os::path_utf8(*o.drafter.expert_profile_path) == env_prof;
         },
         [&](const Options& o) {
             return o.drafter.expert_profile_path.has_value() &&
                    os::path_utf8(*o.drafter.expert_profile_path) == cli_prof;
         }},
        {"SEPPIA_PROMPT_SKIP", "off", {"--prompt-skip", "on"},
         [](const Options& o) { return !o.allow_prompt_skip; },
         [](const Options& o) { return o.allow_prompt_skip; }},
        {"SEPPIA_EMBED_HOST", "on", {"--embed-host", "off"},
         [](const Options& o) { return o.overrides.is_embed_host == true; },
         [](const Options& o) { return o.overrides.is_embed_host == false; }},
        {"SEPPIA_VISION", "dynamic", {"--vision", "off"},
         [](const Options& o) { return o.overrides.vision_preference == gpu::VisionPreference::dynamic; },
         [](const Options& o) { return o.overrides.vision_preference == gpu::VisionPreference::off; }},
        {"SEPPIA_VRAM_BUDGET", "12gb", {"--vram-budget", "16gb"},
         [](const Options& o) { return o.vram_budget_bytes == (std::size_t{12} << 30); },
         [](const Options& o) { return o.vram_budget_bytes == (std::size_t{16} << 30); }},
        {"SEPPIA_VRAM_RESERVE", "512M", {"--vram-reserve", "1G"},
         [](const Options& o) {
             return o.vram_reserve_bytes.has_value() &&
                    *o.vram_reserve_bytes == (std::size_t{512} << 20);
         },
         [](const Options& o) {
             return o.vram_reserve_bytes.has_value() &&
                    *o.vram_reserve_bytes == (std::size_t{1} << 30);
         }},
        {"SEPPIA_MOE_HOST_BUDGET", "2G", {"--moe-host-budget", "4G"},
         [](const Options& o) {
             return o.moe_host_bytes.has_value() && *o.moe_host_bytes == (std::size_t{2} << 30);
         },
         [](const Options& o) {
             return o.moe_host_bytes.has_value() && *o.moe_host_bytes == (std::size_t{4} << 30);
         }},
        {"SEPPIA_SPILL_MODE", "hybrid", {"--spill-mode", "gpu"},
         [](const Options& o) { return o.spill_mode == SpillMode::hybrid; },
         [](const Options& o) { return o.spill_mode == SpillMode::gpu; }},
        {"SEPPIA_LM_HEAD_Q6", "on", {"--lm-head-q6", "off"},
         [](const Options& o) { return o.lm_head_q6; },
         [](const Options& o) { return !o.lm_head_q6; }},
        {"SEPPIA_PEER_GPUS", "1,2", {"--peer-gpus", "3"},
         [](const Options& o) { return o.peer_gpu_ids.size() == 2 && o.peer_gpu_ids[0] == 1; },
         [](const Options& o) { return o.peer_gpu_ids.size() == 1 && o.peer_gpu_ids[0] == 3; }},
        {"SEPPIA_VERIFY_PACK", "1", {"--verify-pack"},
         [](const Options& o) { return o.verify_pack; },
         [](const Options& o) { return o.verify_pack; }},
        {"SEPPIA_LAYER_POLICY", "l0:bf16", {"--layer-policy", "l0:fp8"},
         [](const Options& o) { return o.layer_policy_spec == std::optional<std::string>("l0:bf16"); },
         [](const Options& o) { return o.layer_policy_spec == std::optional<std::string>("l0:fp8"); }},
        {"SEPPIA_QUANT_OVERRIDE_DIR", env_qdir, {"--quant-override-dir", cli_qdir},
         [&](const Options& o) {
             return o.weight_overrides.quant_override_dir.has_value() &&
                    os::path_utf8(*o.weight_overrides.quant_override_dir) == env_qdir;
         },
         [&](const Options& o) {
             return o.weight_overrides.quant_override_dir.has_value() &&
                    os::path_utf8(*o.weight_overrides.quant_override_dir) == cli_qdir;
         }},
        {"SEPPIA_ABLATE", env_ab, {"--ablate", cli_ab},
         [&](const Options& o) {
             return o.edit.ablation_path.has_value() &&
                    os::path_utf8(*o.edit.ablation_path) == env_ab;
         },
         [&](const Options& o) {
             return o.edit.ablation_path.has_value() &&
                    os::path_utf8(*o.edit.ablation_path) == cli_ab;
         }},
        {"SEPPIA_STEER", env_st, {"--steer", cli_st},
         [&](const Options& o) {
             return o.edit.steer_path.has_value() &&
                    os::path_utf8(*o.edit.steer_path) == env_st;
         },
         [&](const Options& o) {
             return o.edit.steer_path.has_value() &&
                    os::path_utf8(*o.edit.steer_path) == cli_st;
         }},
        {"SEPPIA_STEER_SCALE", "0.5", {"--steer-scale", "1.5"},
         [](const Options& o) { return o.edit.steer_scale > 0.4f && o.edit.steer_scale < 0.6f; },
         [](const Options& o) { return o.edit.steer_scale > 1.4f && o.edit.steer_scale < 1.6f; }},
        {"SEPPIA_CONTROL_VECTOR", env_cv_spec, {"--control-vector", cli_cv_spec},
         [&](const Options& o) {
             return o.edit.control_vectors.size() == 1 &&
                    os::path_utf8(o.edit.control_vectors[0].path) == env_cv;
         },
         [&](const Options& o) {
             return o.edit.control_vectors.size() == 1 &&
                    os::path_utf8(o.edit.control_vectors[0].path) == cli_cv;
         }},
        {"SEPPIA_CONTROL_VECTOR_LAYER_RANGE", "2:10", {"--control-vector-layer-range", "4:12"},
         [](const Options& o) {
             return o.edit.control_layer_start == 2 && o.edit.control_layer_end == 10;
         },
         [](const Options& o) {
             return o.edit.control_layer_start == 4 && o.edit.control_layer_end == 12;
         }},
        {"SEPPIA_KV_HOST_BUDGET", "1G", {"--kv-host-budget", "2G"},
         [](const Options& o) { return o.tier.host_budget_bytes == (std::size_t{1} << 30); },
         [](const Options& o) { return o.tier.host_budget_bytes == (std::size_t{2} << 30); }},
        {"SEPPIA_KV_DISK_DIR", "env_kvd", {"--kv-disk", "cli_kvd"},
         [](const Options& o) {
             return o.tier.disk_dir.has_value() && os::path_utf8(*o.tier.disk_dir) == "env_kvd";
         },
         [](const Options& o) {
             return o.tier.disk_dir.has_value() && os::path_utf8(*o.tier.disk_dir) == "cli_kvd";
         }},
        {"SEPPIA_MIN_PARK_TOKENS", "512", {"--min-park-tokens", "1024"},
         [](const Options& o) { return o.tier.min_park_tokens == 512; },
         [](const Options& o) { return o.tier.min_park_tokens == 1024; }},
        {"SEPPIA_CUDA_GRAPHS", "off", {"--cuda-graphs", "on"},
         [](const Options& o) { return !o.use_cuda_graphs; },
         [](const Options& o) { return o.use_cuda_graphs; }},
        {"SEPPIA_STRICT_FASTPATH", "on", {"--strict-fastpath", "off"},
         [](const Options& o) { return o.strict_fastpath; },
         [](const Options& o) { return !o.strict_fastpath; }},
        {"SEPPIA_MULTI_SLOT_SPEC", "off", {"--multi-slot-spec", "on"},
         [](const Options& o) { return !o.use_multi_slot_spec; },
         [](const Options& o) { return o.use_multi_slot_spec; }},
        {"SEPPIA_KV_GROW", "off", {"--kv-grow", "on"},
         [](const Options& o) { return !o.kv_grow; },
         [](const Options& o) { return o.kv_grow; }},
        {"SEPPIA_KV_POOL_TOKENS", "65536", {"--kv-pool-tokens", "32768"},
         [](const Options& o) { return o.kv_pool_tokens == std::optional<int>(65536); },
         [](const Options& o) { return o.kv_pool_tokens == std::optional<int>(32768); }},
        {"SEPPIA_KV_POOL_FLOOR_TOKENS", "2048", {"--kv-pool-floor-tokens", "4096"},
         [](const Options& o) { return o.kv_pool_floor_tokens == 2048; },
         [](const Options& o) { return o.kv_pool_floor_tokens == 4096; }},
        {"SEPPIA_KV_RESIDENT", "2048", {"--kv-resident", "off"},
         [](const Options& o) {
             return o.kv_resident_mode == gpu::KvResidentMode::fixed &&
                    o.kv_resident_tokens == 2048;
         },
         [](const Options& o) { return o.kv_resident_mode == gpu::KvResidentMode::off; }},
        {"SEPPIA_MAX_BATCH", "8", {"--max-batch", "4"},
         [](const Options& o) { return o.max_batch_slots == 8; },
         [](const Options& o) { return o.max_batch_slots == 4; }},
        {"SEPPIA_CHECKPOINT_SLOTS", "2", {"--checkpoint-slots", "4"},
         [](const Options& o) { return o.checkpoint_slots == std::optional<int>(2); },
         [](const Options& o) { return o.checkpoint_slots == std::optional<int>(4); }},
        {"SEPPIA_CACHE_ISOLATION", "tenant", {"--cache-isolation", "global"},
         [](const Options& o) { return o.cache_isolation == tier::CacheIsolation::tenant; },
         [](const Options& o) { return o.cache_isolation == tier::CacheIsolation::global; }},
        {"SEPPIA_ITL_TARGET_MS", "25", {"--itl-target-ms", "40"},
         [](const Options& o) { return o.itl_target_ms == 25; },
         [](const Options& o) { return o.itl_target_ms == 40; }},
        {"SEPPIA_KV_IDLE_RECLAIM_MS", "5000", {"--kv-idle-reclaim-ms", "15000"},
         [](const Options& o) { return o.kv_idle_reclaim_ms == 5000; },
         [](const Options& o) { return o.kv_idle_reclaim_ms == 15000; }},
        {"SEPPIA_IDLE_CLOCK_HOLD_MS", "5000", {"--idle-clock-hold-ms", "15000"},
         [](const Options& o) { return o.idle_clock_hold_ms == 5000; },
         [](const Options& o) { return o.idle_clock_hold_ms == 15000; }},
    };

    for (const EnvCase& tc : cases) {
        ScopedEnv guard(tc.env_name.c_str(), tc.env_val.c_str());
        {
            cli::EngineFlags ef;
            cli::ArgParser ap("seppia serve", "test");
            cli::add_engine_flags(ap, ef);
            ArgvBuf av({"seppia serve"});
            ap.parse_or_throw(av.argc(), av.data());
            const Options opt = cli::build_engine_options(ap, ef);
            SEPPIA_TEST_CHECK(tc.check_env(opt));
        }
        {
            cli::EngineFlags ef;
            cli::ArgParser ap("seppia serve", "test");
            cli::add_engine_flags(ap, ef);
            std::vector<std::string> argv = {"seppia serve"};
            for (const std::string& tok : tc.cli_override) argv.push_back(tok);
            ArgvBuf av(argv);
            ap.parse_or_throw(av.argc(), av.data());
            const Options opt = cli::build_engine_options(ap, ef);
            SEPPIA_TEST_CHECK(tc.check_cli(opt));
        }
        ledger.record_positive("M3", std::string("env:") + tc.env_name, "cli_gt_env_precedence",
                               "roundtrip", 2);
    }

    {
        ScopedEnv d1("SEPPIA_KV_DISK_DIR", "env_disk_dir");
        ScopedEnv d2("SEPPIA_KV_DISK_BUDGET", "4G");
        cli::EngineFlags ef;
        cli::ArgParser ap("seppia serve", "test");
        cli::add_engine_flags(ap, ef);
        ArgvBuf av({"seppia serve"});
        ap.parse_or_throw(av.argc(), av.data());
        const Options env_opt = cli::build_engine_options(ap, ef);
        SEPPIA_TEST_EQ(*env_opt.tier.disk_budget_bytes, std::size_t{4} << 30);

        cli::EngineFlags ef2;
        cli::ArgParser ap2("seppia serve", "test");
        cli::add_engine_flags(ap2, ef2);
        ArgvBuf av2({"seppia serve", "--kv-disk-budget", "8G"});
        ap2.parse_or_throw(av2.argc(), av2.data());
        const Options cli_opt = cli::build_engine_options(ap2, ef2);
        SEPPIA_TEST_EQ(*cli_opt.tier.disk_budget_bytes, std::size_t{8} << 30);
        ledger.record_positive("M3", "env:SEPPIA_KV_DISK_BUDGET", "cli_gt_env_precedence",
                               "roundtrip", 2);
    }

    {
        ScopedEnv e_pool("SEPPIA_KV_POOL_TOKENS", "65536");
        cli::EngineFlags ef;
        cli::ArgParser ap("seppia serve", "test");
        cli::add_engine_flags(ap, ef);
        ArgvBuf av({"seppia serve", "--kv-pool-tokens", "off"});
        ap.parse_or_throw(av.argc(), av.data());
        const Options opt = cli::build_engine_options(ap, ef);
        SEPPIA_TEST_CHECK(!opt.kv_pool_tokens.has_value());
        ledger.record_positive("M3", "flag:--kv-pool-tokens", "off_clears_env_override",
                               "roundtrip", 1);
    }

    {
        cli::ServeFlags sf_default;
        SEPPIA_TEST_EQ(sf_default.thinking_loop_guard_opt, std::string("off"));
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(sf_default.thinking_loop_guard_opt), 0);

        cli::ServeFlags sf_bare;
        cli::ArgParser ap_bare("seppia serve", "test");
        cli::add_flags(ap_bare, sf_bare);
        ArgvBuf av_bare({"seppia serve", "--thinking-loop-guard"});
        ap_bare.parse_or_throw(av_bare.argc(), av_bare.data());
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(sf_bare.thinking_loop_guard_opt), 32);

        cli::ServeFlags sf_num;
        cli::ArgParser ap_num("seppia serve", "test");
        cli::add_flags(ap_num, sf_num);
        ArgvBuf av_num({"seppia serve", "--thinking-loop-guard", "16"});
        ap_num.parse_or_throw(av_num.argc(), av_num.data());
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(sf_num.thinking_loop_guard_opt), 16);

        cli::ServeFlags sf_off;
        cli::ArgParser ap_off("seppia serve", "test");
        cli::add_flags(ap_off, sf_off);
        ArgvBuf av_off({"seppia serve", "--no-thinking-loop-guard"});
        ap_off.parse_or_throw(av_off.argc(), av_off.data());
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(sf_off.thinking_loop_guard_opt), 0);

        SEPPIA_TEST_THROWS((void)cli::parse_thinking_loop_guard("4"), std::invalid_argument);
        ledger.record_positive("M3", "flag:--thinking-loop-guard", "default_off_and_bounds",
                               "roundtrip", 6);
    }

    {
        ScopedEnv e_prof("SEPPIA_PROFILE", "4090");
        ScopedEnv e_kv("SEPPIA_KV", "bf16");
        const Options opt = engine::options_from_env();
        SEPPIA_TEST_EQ(opt.preset, mem::Preset::rtx_4090);
        SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::bf16);
        ledger.record_positive("M3", "env:SEPPIA_KV", "env_gt_profile_precedence", "roundtrip", 2);
    }

    {
        ScopedEnv e_key("SEPPIA_API_KEY", "env-pub-key");
        ScopedEnv e_adm("SEPPIA_ADMIN_API_KEY", "env-adm-key");
        ScopedEnv e_lang("SEPPIA_LANG", "ja");
        ScopedEnv e_listen("SEPPIA_LISTEN", "127.0.0.1:9001");
        ScopedEnv e_cors("SEPPIA_CORS_ORIGIN", "https://env.example");
        ScopedEnv e_preset("SEPPIA_MODELS_PRESET", "env_preset.ini");

        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, sf);
        ArgvBuf av({"seppia serve"});
        ap.parse_or_throw(av.argc(), av.data());
        const cli::ServeEnvConfig env_cfg = cli::resolve_serve_env(ap, sf);
        SEPPIA_TEST_EQ(env_cfg.api_key, std::string("env-pub-key"));
        SEPPIA_TEST_EQ(env_cfg.admin_api_key, std::string("env-adm-key"));
        SEPPIA_TEST_EQ(env_cfg.resolved_lang, std::string("ja"));
        SEPPIA_TEST_EQ(sf.listen, std::string("127.0.0.1:9001"));
        SEPPIA_TEST_EQ(sf.cors_origin, std::string("https://env.example"));
        SEPPIA_TEST_EQ(sf.models_preset, std::string("env_preset.ini"));

        cli::ServeFlags sf2;
        cli::ArgParser ap2("seppia serve", "test");
        cli::add_flags(ap2, sf2);
        ArgvBuf av2({"seppia serve", "--api-key", "cli-pub-key", "--admin-api-key", "cli-adm-key",
                     "--lang", "de", "--listen", "127.0.0.1:9002", "--cors-origin", "off"});
        ap2.parse_or_throw(av2.argc(), av2.data());
        const cli::ServeEnvConfig cli_cfg = cli::resolve_serve_env(ap2, sf2);
        SEPPIA_TEST_EQ(cli_cfg.api_key, std::string("cli-pub-key"));
        SEPPIA_TEST_EQ(cli_cfg.admin_api_key, std::string("cli-adm-key"));
        SEPPIA_TEST_EQ(cli_cfg.resolved_lang, std::string("de"));
        SEPPIA_TEST_EQ(sf2.listen, std::string("127.0.0.1:9002"));
        SEPPIA_TEST_EQ(sf2.cors_origin, std::string("off"));

        for (const char* name : {"SEPPIA_API_KEY", "SEPPIA_ADMIN_API_KEY", "SEPPIA_LANG",
                                 "SEPPIA_LISTEN", "SEPPIA_CORS_ORIGIN", "SEPPIA_MODELS_PRESET"}) {
            ledger.record_positive("M3", std::string("env:") + name, "cli_gt_env_precedence",
                                   "roundtrip", 2);
        }
    }

    {
        ScopedEnv bad_ci("SEPPIA_CACHE_ISOLATION", "bogus");
        SEPPIA_TEST_THROWS((void)engine::options_from_env(), std::invalid_argument);
        ledger.record_negative("M7", "cache_isolation", "invalid_env_reject", "exception", 1);
    }

    {
        cli::EngineFlags ef;
        cli::ArgParser ap("seppia serve", "test");
        cli::add_engine_flags(ap, ef);
        ArgvBuf av({"seppia serve", "--cache-isolation", "tenant"});
        ap.parse_or_throw(av.argc(), av.data());
        const Options opt = cli::build_engine_options(ap, ef);
        SEPPIA_TEST_EQ(opt.cache_isolation, tier::CacheIsolation::tenant);
        ledger.record_positive("M7", "cache_isolation", "tenant_mode", "roundtrip", 1);
    }

    for (const std::vector<std::string>& bad_combo : {
             std::vector<std::string>{"seppia serve", "--cache-isolation", "off",
                                      "--kv-host-budget", "1G"},
             std::vector<std::string>{"seppia serve", "--cache-isolation", "off", "--kv-disk",
                                      "kv_tmp"},
             std::vector<std::string>{"seppia serve", "--cache-isolation", "off",
                                      "--checkpoint-slots", "2"},
         }) {
        cli::EngineFlags ef;
        cli::ArgParser ap("seppia serve", "test");
        cli::add_engine_flags(ap, ef);
        ArgvBuf av(bad_combo);
        ap.parse_or_throw(av.argc(), av.data());
        SEPPIA_TEST_THROWS((void)cli::build_engine_options(ap, ef), cli::ArgError);
    }
    ledger.record_negative("M7", "cache_isolation", "off_conflicts_reject", "exception", 3);
}

struct OptionBinding {
    std::string_view field_name;
    std::string_view cli_flag;
    std::string_view env_var;
};

struct InternalOption {
    std::string_view field_name;
    std::string_view rationale;
};

void assert_options_aggregate_arity() {
    static_assert(std::is_aggregate_v<Options>);
    Options probe{};
    const auto& [f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14, f15, f16,
                 f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31, f32,
                 f33, f34, f35, f36, f37, f38, f39, f40] = probe;
    (void)f01; (void)f02; (void)f03; (void)f04; (void)f05; (void)f06; (void)f07; (void)f08;
    (void)f09; (void)f10; (void)f11; (void)f12; (void)f13; (void)f14; (void)f15; (void)f16;
    (void)f17; (void)f18; (void)f19; (void)f20; (void)f21; (void)f22; (void)f23; (void)f24;
    (void)f25; (void)f26; (void)f27; (void)f28; (void)f29; (void)f30; (void)f31; (void)f32;
    (void)f33; (void)f34; (void)f35; (void)f36; (void)f37; (void)f38; (void)f39; (void)f40;
}

void test_options_completeness_ratchet(MatrixLedger& ledger) {
    assert_options_aggregate_arity();

    static constexpr std::array<OptionBinding, 35> k_option_bindings{{
        {"model_path", "MODEL", "SEPPIA_MODEL"},
        {"vision_path", "--vision-path", "SEPPIA_VISION_PATH"},
        {"ple_path", "--ple-path", "SEPPIA_PLE_PATH"},
        {"ple_io", "--ple-io", "SEPPIA_PLE_IO"},
        {"ple_cache_bytes", "--ple-cache", "SEPPIA_PLE_CACHE"},
        {"device_index", "--device", "SEPPIA_DEVICE"},
        {"use_cuda_graphs", "--cuda-graphs", "SEPPIA_CUDA_GRAPHS"},
        {"strict_fastpath", "--strict-fastpath", "SEPPIA_STRICT_FASTPATH"},
        {"kv_grow", "--kv-grow", "SEPPIA_KV_GROW"},
        {"kv_pool_tokens", "--kv-pool-tokens", "SEPPIA_KV_POOL_TOKENS"},
        {"kv_pool_floor_tokens", "--kv-pool-floor-tokens", "SEPPIA_KV_POOL_FLOOR_TOKENS"},
        {"kv_resident_mode", "--kv-resident", "SEPPIA_KV_RESIDENT"},
        {"kv_resident_tokens", "--kv-resident", "SEPPIA_KV_RESIDENT"},
        {"allow_prompt_skip", "--prompt-skip", "SEPPIA_PROMPT_SKIP"},
        {"max_batch_slots", "--max-batch", "SEPPIA_MAX_BATCH"},
        {"cache_isolation", "--cache-isolation", "SEPPIA_CACHE_ISOLATION"},
        {"itl_target_ms", "--itl-target-ms", "SEPPIA_ITL_TARGET_MS"},
        {"kv_idle_reclaim_ms", "--kv-idle-reclaim-ms", "SEPPIA_KV_IDLE_RECLAIM_MS"},
        {"idle_clock_hold_ms", "--idle-clock-hold-ms", "SEPPIA_IDLE_CLOCK_HOLD_MS"},
        {"use_multi_slot_spec", "--multi-slot-spec", "SEPPIA_MULTI_SLOT_SPEC"},
        {"vram_budget_bytes", "--vram-budget", "SEPPIA_VRAM_BUDGET"},
        {"vram_reserve_bytes", "--vram-reserve", "SEPPIA_VRAM_RESERVE"},
        {"moe_host_bytes", "--moe-host-budget", "SEPPIA_MOE_HOST_BUDGET"},
        {"spill_mode", "--spill-mode", "SEPPIA_SPILL_MODE"},
        {"lm_head_q6", "--lm-head-q6", "SEPPIA_LM_HEAD_Q6"},
        {"peer_gpu_ids", "--peer-gpus", "SEPPIA_PEER_GPUS"},
        {"preset", "--profile", "SEPPIA_PROFILE"},
        {"overrides", "--quant", "SEPPIA_QUANT"},
        {"layer_policy_spec", "--layer-policy", "SEPPIA_LAYER_POLICY"},
        {"weight_overrides", "--quant-override-dir", "SEPPIA_QUANT_OVERRIDE_DIR"},
        {"drafter", "--drafter-path", "SEPPIA_DRAFTER_PATH"},
        {"tier", "--kv-host-budget", "SEPPIA_KV_HOST_BUDGET"},
        {"edit", "--ablate", "SEPPIA_ABLATE"},
        {"verify_pack", "--verify-pack", "SEPPIA_VERIFY_PACK"},
        {"checkpoint_slots", "--checkpoint-slots", "SEPPIA_CHECKPOINT_SLOTS"},
    }};

    static constexpr std::array<InternalOption, 5> k_internal_options{{
        {"loras", "repeatable CLI-only --lora PATH[:SCALE] adapter list"},
        {"use_pruned_unembed", "expert-only SEPPIA_PRUNED_UNEMBED env toggle"},
        {"plan_reclaim_bytes", "repeatable dry-run CLI-only --plan-reclaim CARD:SIZE"},
        {"extra_weights", "repeatable CLI-only --extra-weights PATH overlay list"},
        {"prefer_vision_resident", "expert-only SEPPIA_VISION_RESIDENT env toggle"},
    }};

    static_assert(k_option_bindings.size() + k_internal_options.size() == 40);

    const cli::CommandSchema serve = fresh_schema(cli::CommandId::serve);
    std::unordered_set<std::string_view> seen;
    for (const OptionBinding& b : k_option_bindings) {
        SEPPIA_TEST_CHECK(seen.insert(b.field_name).second);
        SEPPIA_TEST_CHECK(!b.cli_flag.empty() && !b.env_var.empty());
        if (b.cli_flag == "MODEL") {
            SEPPIA_TEST_CHECK(!serve.parser.positionals().empty() &&
                              serve.parser.positionals()[0].metavar == "MODEL");
        } else {
            SEPPIA_TEST_CHECK(serve.parser.has_option(b.cli_flag));
        }
        ledger.record_positive("M3", "option:" + std::string(b.field_name), "options_ratchet",
                               "state_conservation", 2);
    }
    for (const InternalOption& io : k_internal_options) {
        SEPPIA_TEST_CHECK(seen.insert(io.field_name).second);
        SEPPIA_TEST_CHECK(!io.rationale.empty());
        ledger.record_positive("M3", "option:" + std::string(io.field_name), "options_ratchet",
                               "state_conservation", 1);
    }
    SEPPIA_TEST_EQ(seen.size(), std::size_t{40});
}

}  // namespace

int main() {
    return seppia::test::run("cli_flag_contract", [] {
        MatrixLedger ledger("cli_flag_contract");
        test_all_eight_subcommands(ledger);
        test_env_precedence_and_cache_isolation(ledger);
        test_options_completeness_ratchet(ledger);
        ledger.flush();
    });
}
