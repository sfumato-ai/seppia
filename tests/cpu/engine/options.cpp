#include "cli/args.h"
#include "serve/auth.h"
#include "cli/doctor.h"
#include "cli/models_preset.h"
#include "cli/opencode.h"
#include "cli/warm.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/scope.h"
#include "weights/io/safetensors.h"
#include "cli/args.h"
#include "mem/plan.h"
#include "engine/options.h"
#include "gguf_writer.h"
#include "inkling2_chat_fixture.h"
#include "plan_fixtures.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::engine;

gpu::Facts make_gpu(const char* name, int maj, int min, int sms, std::size_t vram_gb,
                    bool fp8, bool pdl = false, bool graph_cond = false, bool blk_mma = false) {
    gpu::Facts f{};
    std::strncpy(f.name.data(), name, f.name.size() - 1);
    f.cc_major = maj;
    f.cc_minor = min;
    f.sms = sms;
    f.vram_bytes = vram_gb << 30;
    f.has_fp8 = fp8;
    f.has_pdl = pdl;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = graph_cond;
    f.has_block_scaled_mma = blk_mma;
    return f;
}

gpu::Facts make_4090_facts() { return make_gpu("NVIDIA GeForce RTX 4090", 8, 9, 128, 24, true); }
gpu::Facts make_3090_facts() { return make_gpu("NVIDIA GeForce RTX 3090", 8, 6, 82, 24, false); }
gpu::Facts make_5090_facts() { return make_gpu("NVIDIA GeForce RTX 5090", 12, 0, 170, 32, true, true, true, true); }

void parse_argv_with(cli::ArgParser& ap, const std::vector<const char*>& args) {
    std::vector<std::string> storage(args.begin(), args.end());
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (std::string& s : storage) argv.push_back(s.data());
    ap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
}

Options parse_engine_args(const std::vector<const char*>& args) {
    cli::ArgParser ap("seppia", "test");
    cli::EngineFlags flags{};
    cli::add_engine_flags(ap, flags);
    parse_argv_with(ap, args);
    return cli::build_engine_options(ap, flags);
}

void test_ctx_and_budget_parsers() {
    SEPPIA_TEST_CHECK(parse_ctx_limit("auto") == mem::CtxLimit::auto_uncapped());
    SEPPIA_TEST_CHECK(parse_ctx_limit("auto").is_uncapped_auto());
    struct CtxCase { const char* s; mem::CtxMode mode; int tokens; };
    for (const CtxCase& tc : {CtxCase{"auto:131072", mem::CtxMode::auto_fit, 131072},
                              {"65536", mem::CtxMode::fixed, 65536}}) {
        const auto c = parse_ctx_limit(tc.s);
        SEPPIA_TEST_CHECK(c.mode == tc.mode);
        SEPPIA_TEST_CHECK(!c.is_uncapped_auto());
        SEPPIA_TEST_EQ(c.tokens, tc.tokens);
    }
    for (const char* bad : {"0", "15", "-16", "auto:0", "auto:15", "auto:-1", "bogus"}) {
        SEPPIA_TEST_THROWS(parse_ctx_limit(bad), std::invalid_argument);
    }
    {
        Options bad_opt{};
        bad_opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 0};
        SEPPIA_TEST_THROWS(validate_options(bad_opt), std::invalid_argument);
        bad_opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 15};
        SEPPIA_TEST_THROWS(validate_options(bad_opt), std::invalid_argument);
        bad_opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 0};
        SEPPIA_TEST_THROWS(validate_options(bad_opt), std::invalid_argument);
        bad_opt.overrides.ctx = mem::CtxLimit::auto_uncapped();
        validate_options(bad_opt);
    }

    tier::Settings t{};
    struct HostCase { const char* s; tier::HostMode mode; std::optional<std::size_t> bytes; };
    for (const HostCase& tc : {
             HostCase{"off", tier::HostMode::disabled, std::size_t{0}},
             {"auto", tier::HostMode::auto_size, std::nullopt},
             {"16G", tier::HostMode::fixed_bytes, std::size_t{16} << 30},
             {"0", tier::HostMode::disabled, std::nullopt},
         }) {
        parse_host_budget(tc.s, t);
        SEPPIA_TEST_CHECK(t.host_mode == tc.mode);
        if (tc.bytes) SEPPIA_TEST_EQ(t.host_budget_bytes, *tc.bytes);
    }
    SEPPIA_TEST_THROWS(parse_host_budget("not-a-size", t), std::invalid_argument);
}

void test_env_parsing() {
    test::ScopedEnv e_model("SEPPIA_MODEL", "/tmp/inkling-test");
    test::ScopedEnv e_vp("SEPPIA_VISION_PATH", "/tmp/mmproj.gguf");
    test::ScopedEnv e_dev("SEPPIA_DEVICE", "1");
    test::ScopedEnv e_prof("SEPPIA_PROFILE", "4090");
    test::ScopedEnv e_dense("SEPPIA_DENSE", "int8");
    test::ScopedEnv e_kv("SEPPIA_KV", "seal4");
    test::ScopedEnv e_ctx("SEPPIA_CTX", "auto:262144");
    test::ScopedEnv e_chunk("SEPPIA_PREFILL_CHUNK", "1024");
    test::ScopedEnv e_checkpoint("SEPPIA_CHECKPOINT_SLOTS", "3");
    test::ScopedEnv e_draft("SEPPIA_DRAFTER", "dspark");
    test::ScopedEnv e_conf("SEPPIA_MIN_CONFIDENCE", "0.75");
    test::ScopedEnv e_embed("SEPPIA_EMBED_HOST", "true");
    test::ScopedEnv e_vis("SEPPIA_VISION", "false");
    test::ScopedEnv e_steer("SEPPIA_STEER_SCALE", "1.5");
    test::ScopedEnv e_host("SEPPIA_KV_HOST_BUDGET", "8G");
    test::ScopedEnv e_ddir("SEPPIA_KV_DISK_DIR", "/tmp/kv-disk");
    test::ScopedEnv e_db("SEPPIA_KV_DISK_BUDGET", "64G");
    test::ScopedEnv e_park("SEPPIA_MIN_PARK_TOKENS", "512");
    test::ScopedEnv e_graphs("SEPPIA_CUDA_GRAPHS", "0");
    test::ScopedEnv e_cb("SEPPIA_DFLASH2_HOST_CODEBOOKS", nullptr);
    test::ScopedEnv e_suf("SEPPIA_DFLASH2_SUFFIX", nullptr);
    test::ScopedEnv e_pool("SEPPIA_KV_POOL_TOKENS", "65536");
    test::ScopedEnv e_pool_floor("SEPPIA_KV_POOL_FLOOR_TOKENS", "4096");

    const Options opt = options_from_env();
    SEPPIA_TEST_EQ(opt.checkpoint_slots.value_or(-1), 3);
    SEPPIA_TEST_CHECK(opt.kv_pool_tokens.has_value());
    SEPPIA_TEST_EQ(*opt.kv_pool_tokens, 65536);
    SEPPIA_TEST_EQ(opt.kv_pool_floor_tokens, 4096);
    SEPPIA_TEST_EQ(opt.model_path.string(), std::string("/tmp/inkling-test"));
    SEPPIA_TEST_CHECK(opt.vision_path == std::filesystem::path("/tmp/mmproj.gguf"));
    SEPPIA_TEST_EQ(opt.device_index, 1);
    SEPPIA_TEST_CHECK(opt.preset == mem::Preset::rtx_4090);
    SEPPIA_TEST_CHECK(opt.overrides.dense == weights::QuantFormat::int8);
    SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::seal4);
    SEPPIA_TEST_CHECK(opt.overrides.ctx.has_value() && opt.overrides.ctx->mode == mem::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(opt.overrides.ctx->tokens, 262144);
    SEPPIA_TEST_EQ(opt.overrides.prefill_chunk_tokens.value_or(0), 1024);
    SEPPIA_TEST_CHECK(opt.overrides.drafter == spec::Kind::dspark);
    SEPPIA_TEST_NEAR(opt.drafter.min_confidence, 0.75, 1e-6);
    SEPPIA_TEST_CHECK(opt.overrides.is_embed_host == true &&
                      opt.overrides.vision_preference == gpu::VisionPreference::off);
    SEPPIA_TEST_NEAR(opt.edit.steer_scale, 1.5, 1e-6);
    SEPPIA_TEST_CHECK(opt.tier.host_mode == tier::HostMode::fixed_bytes);
    SEPPIA_TEST_EQ(opt.tier.host_budget_bytes, std::size_t{8} << 30);
    SEPPIA_TEST_CHECK(opt.tier.disk_dir == std::filesystem::path("/tmp/kv-disk"));
    SEPPIA_TEST_EQ(opt.tier.disk_budget_bytes.value_or(0), std::size_t{64} << 30);
    SEPPIA_TEST_EQ(opt.tier.min_park_tokens, 512);
    SEPPIA_TEST_CHECK(!opt.use_cuda_graphs && !opt.drafter.host_codebooks.has_value() && opt.drafter.has_dflash2_suffix);

    for (const auto& tc :
         {std::pair{"0", std::optional<bool>{false}}, {"1", std::optional<bool>{true}}, {"auto", std::nullopt}}) {
        test::ScopedEnv g("SEPPIA_DFLASH2_HOST_CODEBOOKS", tc.first);
        Options base;
        base.drafter.host_codebooks = true;
        SEPPIA_TEST_CHECK(options_from_env(base).drafter.host_codebooks == tc.second);
    }
    for (const auto& tc : {std::pair{"0", false}, {"1", true}}) {
        test::ScopedEnv g("SEPPIA_DFLASH2_SUFFIX", tc.first);
        SEPPIA_TEST_EQ(options_from_env().drafter.has_dflash2_suffix, tc.second);
    }
    for (const auto& bad : {
             std::pair{"SEPPIA_DFLASH2_HOST_CODEBOOKS", "bogus"},
             {"SEPPIA_DFLASH2_SUFFIX", "bogus"},
             {"SEPPIA_PROFILE", "bogus"},
         }) {
        test::ScopedEnv g(bad.first, bad.second);
        SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
    }
}

void test_validation_and_resolve() {
    for (const std::function<void(Options&)>& mutate : std::vector<std::function<void(Options&)>>{
             [](Options& o) { o.device_index = -1; },
             [](Options& o) { o.drafter.min_confidence = 1.5f; },
             [](Options& o) { o.drafter.max_tokens = 0; },
             [](Options& o) { o.tier.host_mode = tier::HostMode::fixed_bytes; o.tier.host_budget_bytes = 0; },
             [](Options& o) { o.edit.steer_scale = std::numeric_limits<float>::quiet_NaN(); },
         }) {
        Options bad;
        mutate(bad);
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }

    const gpu::Facts f4090 = make_4090_facts();
    const gpu::Facts f3090 = make_3090_facts();
    const gpu::Facts f5090 = make_5090_facts();

    {
        Options opt;
        opt.preset = mem::Preset::none;
        const ResolvedOptions res = resolve_options(opt, f4090);
        SEPPIA_TEST_CHECK(res.profile.vision_mode == gpu::VisionMode::resident &&
                          res.profile.precision.dense == weights::QuantFormat::bf16 &&
                          res.profile.precision.kv == kv::Format::fp8);
    }
    {
        Options opt;
        opt.preset = mem::Preset::none;
        opt.overrides.vision_preference = gpu::VisionPreference::off;
        const ResolvedOptions res = resolve_options(opt, f3090);
        SEPPIA_TEST_CHECK(res.profile.vision_mode == gpu::VisionMode::off &&
                          res.profile.precision.kv == kv::Format::int8);
    }
    {
        Options opt;
        opt.preset = mem::Preset::auto_pick;
        const ResolvedOptions res = resolve_options(opt, f5090);
        SEPPIA_TEST_CHECK(res.profile.vision_mode == gpu::VisionMode::resident &&
                          res.profile.precision.dense == weights::QuantFormat::fp8 &&
                          res.profile.precision.kv == kv::Format::fp8 &&
                          res.weight_policy.wproj[0] == weights::QuantFormat::fp8);
    }
}

void test_cli_quant_flags() {
    {
        const Options opt = parse_engine_args(
            {"seppia", "model", "--quant", "dense=int8", "--quant", "kv=seal4", "--quant", "vision=fp8"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::QuantFormat::int8 &&
                          opt.overrides.kv == kv::Format::seal4 &&
                          opt.overrides.vision == weights::QuantFormat::fp8);
    }
    {
        const Options opt = parse_engine_args({"seppia", "model", "--quant=dense=bf16,kv=fp8,vision=bf16"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::QuantFormat::bf16 &&
                          opt.overrides.dense_repack == mem::DenseRepackMode::native &&
                          opt.overrides.kv == kv::Format::fp8 &&
                          opt.overrides.vision == weights::QuantFormat::bf16);
    }
    {
        const Options opt_mx = parse_engine_args({"seppia", "model", "--quant", "vision=mxfp8"});
        SEPPIA_TEST_CHECK(opt_mx.overrides.vision == weights::QuantFormat::mxfp8);
        const Options opt_nv4 = parse_engine_args({"seppia", "model", "--quant", "vision=nvfp4"});
        SEPPIA_TEST_CHECK(opt_nv4.overrides.vision == weights::QuantFormat::nvfp4);
        const Options opt_w4a8 = parse_engine_args({"seppia", "model", "--quant", "vision=w4a8"});
        SEPPIA_TEST_CHECK(opt_w4a8.overrides.vision == weights::QuantFormat::int4);
        {
            test::ScopedEnv env_q("SEPPIA_QUANT", "vision=w4a8");
            const Options opt_env = parse_engine_args({"seppia", "model"});
            SEPPIA_TEST_CHECK(opt_env.overrides.vision == weights::QuantFormat::int4);
        }
    }
    {
        const Options opt_def = parse_engine_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(!opt_def.overrides.dense.has_value() &&
                          opt_def.overrides.dense_repack == mem::DenseRepackMode::auto_pick);

        const Options opt_native = parse_engine_args({"seppia", "model", "--quant", "dense=native"});
        SEPPIA_TEST_CHECK(!opt_native.overrides.dense.has_value() &&
                          opt_native.overrides.dense_repack == mem::DenseRepackMode::native);

        const Options opt_fp8 = parse_engine_args({"seppia", "model", "--quant", "dense=fp8"});
        SEPPIA_TEST_CHECK(opt_fp8.overrides.dense == weights::QuantFormat::fp8 &&
                          opt_fp8.overrides.dense_repack == mem::DenseRepackMode::fp8);

        const Options opt_auto =
            parse_engine_args({"seppia", "model", "--quant", "dense=fp8", "--quant", "dense=auto"});
        SEPPIA_TEST_CHECK(!opt_auto.overrides.dense.has_value() &&
                          opt_auto.overrides.dense_repack == mem::DenseRepackMode::auto_pick);

        const gpu::Facts f5090 = make_5090_facts();
        SEPPIA_TEST_CHECK(make_plan_request(resolve_options(opt_native, f5090), false).dense_repack ==
                          mem::DenseRepackMode::native);
        SEPPIA_TEST_CHECK(make_plan_request(resolve_options(opt_fp8, f5090), false).dense_repack ==
                          mem::DenseRepackMode::fp8);
        SEPPIA_TEST_CHECK(make_plan_request(resolve_options(opt_auto, f5090), false).dense_repack ==
                          mem::DenseRepackMode::auto_pick);
    }
    {
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--quant", "kv=tq4"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--quant", "kv=tq3"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--quant", "kv=k8v4"}),
                           std::invalid_argument);
        SEPPIA_TEST_CHECK(parse_engine_args({"seppia", "model", "--quant", "kv=q8_0"}).overrides.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(kv::parse("q8_0") == kv::Format::int8);
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        const std::string h = ap.help();
        SEPPIA_TEST_CHECK(h.find("seal4") != std::string::npos && h.find("seal2") != std::string::npos);
        SEPPIA_TEST_CHECK(h.find("k8v4") == std::string::npos && h.find("tq4") == std::string::npos &&
                          h.find("tq3") == std::string::npos);
    }
    {
        const gpu::Facts f3090 = make_3090_facts();
        const gpu::Facts f4090 = make_4090_facts();
        for (const auto& args : std::vector<std::vector<const char*>>{
                 {"seppia", "model"}, {"seppia", "model", "--quant", "vision=auto"}}) {
            const Options o = parse_engine_args(args);
            SEPPIA_TEST_CHECK(!resolve_options(o, f4090).profile.precision.vision.has_value());
            SEPPIA_TEST_CHECK(!resolve_options(o, f3090).profile.precision.vision.has_value());
        }
        SEPPIA_TEST_CHECK(!mem::pick(f4090, mem::Preset::auto_pick).precision.vision.has_value());
        SEPPIA_TEST_THROWS((void)resolve_options(parse_engine_args({"seppia", "model", "--quant", "vision=fp8"}), f3090),
                           std::invalid_argument);
    }
    {
        const Options opt_mtp = parse_engine_args({"seppia", "model", "--drafter", "mtp"});
        SEPPIA_TEST_CHECK(opt_mtp.overrides.drafter == spec::Kind::mtp);
        validate_options(opt_mtp);
        test::TempDir df_tmp("seppia_test_dflash2_path");
        const std::string df_dir = df_tmp.path().string();
        const Options opt_df =
            parse_engine_args({"seppia", "model", "--drafter", "dflash2", "--drafter-path", df_dir.c_str()});
        SEPPIA_TEST_CHECK(opt_df.overrides.drafter == spec::Kind::dflash2 &&
                          opt_df.drafter.weights_path == df_tmp.path() &&
                          !opt_df.drafter.min_confidence_explicit && !opt_df.drafter.max_tokens_explicit &&
                          opt_df.drafter.max_tokens == 7);
        const Options opt_d4 = parse_engine_args(
            {"seppia", "model", "--quant", "draft=int4", "--min-confidence", "0.35", "--draft-tokens", "4"});
        SEPPIA_TEST_CHECK(opt_d4.overrides.draft == weights::QuantFormat::int4 &&
                          opt_d4.drafter.min_confidence_explicit && opt_d4.drafter.max_tokens_explicit &&
                          opt_d4.drafter.max_tokens == 4);
        SEPPIA_TEST_NEAR(opt_d4.drafter.min_confidence, 0.35f, 1e-6);
        validate_options(opt_d4);
        const Options opt_mc0 = parse_engine_args({"seppia", "model", "--min-confidence", "0"});
        SEPPIA_TEST_CHECK(opt_mc0.drafter.min_confidence_explicit);
        SEPPIA_TEST_NEAR(opt_mc0.drafter.min_confidence, 0.0f, 1e-6);

        const Options opt_suf =
            parse_engine_args({"seppia", "model", "--drafter", "suffix", "--suffix-corpus", "/tmp/corpus.bin"});
        SEPPIA_TEST_CHECK(opt_suf.overrides.drafter == spec::Kind::suffix &&
                          opt_suf.drafter.suffix_corpus_path == std::filesystem::path("/tmp/corpus.bin"));
        const Options opt_hyb = parse_engine_args({"seppia", "model", "--drafter", "hybrid",
                                                   "--suffix-corpus", "/tmp/c2.bin", "--draft-shortlist", "/tmp/sl.bin"});
        SEPPIA_TEST_CHECK(opt_hyb.overrides.drafter == spec::Kind::hybrid &&
                          opt_hyb.drafter.suffix_corpus_path == std::filesystem::path("/tmp/c2.bin") &&
                          opt_hyb.drafter.shortlist_path == std::filesystem::path("/tmp/sl.bin"));
    }
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--draft-tokens", "0"},
             {"seppia", "model", "--draft-tokens", "17"},
             {"seppia", "model", "--quant", "draft=fp8"},
             {"seppia", "model", "--drafter", "ngram"},
             {"seppia", "model", "--dense", "int8"},
             {"seppia", "model", "--kv", "k8v4"},
             {"seppia", "model", "--quant", "bad=fp8"},
             {"seppia", "model", "--quant", "vision=q4_0"},
             {"seppia", "model", "--quant", "dense"},
         }) {
        SEPPIA_TEST_THROWS((void)parse_engine_args(bad), std::exception);
    }
}

void test_arg_parser() {
    auto parse = [](std::initializer_list<const char*> args) {
        return parse_engine_args(std::vector<const char*>(args));
    };
    auto error_of = [&](std::initializer_list<const char*> args) -> std::string {
        try {
            (void)parse(args);
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    };

    {
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        const std::string common = ap.help();
        const std::string all = ap.help(true);
        for (const char* s : {"--kv-disk ", "--vision", "--help-all", "advanced options hidden"}) {
            SEPPIA_TEST_CHECK(common.find(s) != std::string::npos);
        }
        for (const char* s : {"--steer-scale", "--no-cuda-graphs", "--mmproj"}) {
            SEPPIA_TEST_CHECK(common.find(s) == std::string::npos);
        }
        for (const char* name : {"--profile", "--prefill-chunk", "--min-confidence", "--draft-tokens",
                                 "--draft-shortlist", "--ple-path", "--lora", "--layer-policy",
                                 "--quant-override-dir", "--ablate", "--steer", "--steer-scale",
                                 "--min-park-tokens", "--qcache-dir", "--no-qcache", "--no-cuda-graphs"}) {
            SEPPIA_TEST_CHECK(common.find(std::string(name) + " ") == std::string::npos &&
                              all.find(name) != std::string::npos);
        }
        SEPPIA_TEST_CHECK(all.find("advanced options hidden") == std::string::npos);
        bool saw_all = false;
        try {
            parse_argv_with(ap, {"seppia", "--help-all"});
        } catch (const cli::HelpRequested& h) {
            saw_all = h.all;
        }
        SEPPIA_TEST_CHECK(saw_all);
    }
    {
        SEPPIA_TEST_CHECK(error_of({"seppia", "model", "--kv-disk-dri", "/tmp/kv"}).find("did you mean --kv-disk-dir") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(error_of({"seppia", "model", "--suffix-corpse", "/tmp/c.bin"}).find("did you mean --suffix-corpus") !=
                          std::string::npos);
        for (const auto& bad : std::vector<std::vector<const char*>>{
                 {"seppia", "model", "--suffix", "/tmp/c.bin"},
                 {"seppia", "model", "--drafter-p", "/tmp/d"},
                 {"seppia", "model", "-x"},
             }) {
            SEPPIA_TEST_THROWS((void)parse_engine_args(bad), cli::ArgError);
        }
    }
    {
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision"}).overrides.vision_preference ==
                          gpu::VisionPreference::enabled);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "on"}).overrides.vision_preference ==
                          gpu::VisionPreference::enabled);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "resident"}).overrides.vision_preference ==
                          gpu::VisionPreference::resident);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "dynamic"}).overrides.vision_preference ==
                          gpu::VisionPreference::dynamic);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "off"}).overrides.vision_preference ==
                          gpu::VisionPreference::off);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--no-vision"}).overrides.vision_preference ==
                          gpu::VisionPreference::off);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "auto"}).overrides.vision_preference ==
                          gpu::VisionPreference::auto_pick);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision=/m/mmproj-f16.gguf"}).vision_path ==
                          std::filesystem::path("/m/mmproj-f16.gguf"));
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision-path", "/m/side"}).vision_path ==
                          std::filesystem::path("/m/side"));
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--mmproj=/m/mmproj.gguf"}).vision_path ==
                          std::filesystem::path("/m/mmproj.gguf"));
        const Options bare = parse({"seppia", "--vision", "model"});
        SEPPIA_TEST_CHECK(bare.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          bare.model_path == std::filesystem::path("model"));
    }
    {
        const Options d0 = parse({"seppia", "model", "--draft-experts", "0"});
        SEPPIA_TEST_EQ(d0.drafter.max_active_experts, 0);
        validate_options(d0);
        const Options d32 = parse({"seppia", "model", "--draft-experts", "32"});
        SEPPIA_TEST_EQ(d32.drafter.max_active_experts, 32);
        validate_options(d32);
        for (int bad_e : {-1, 2, 129}) {
            Options bad;
            bad.drafter.max_active_experts = bad_e;
            SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
        }
        const Options nps = parse({"seppia", "model", "--no-prompt-skip"});
        SEPPIA_TEST_CHECK(!nps.allow_prompt_skip);
        test::TempDir ptmp("seppia_test_draft_profile");
        const auto good_p = ptmp.path() / "good.json";
        {
            std::ofstream out(good_p);
            out << "[0, 1, 2, 3]";
        }
        Options ok_p;
        ok_p.drafter.max_active_experts = 4;
        ok_p.drafter.expert_profile_path = good_p;
        validate_options(ok_p);
        Options missing_p;
        missing_p.drafter.expert_profile_path = ptmp.path() / "missing.json";
        SEPPIA_TEST_THROWS(validate_options(missing_p), std::invalid_argument);
        const auto corrupt_p = ptmp.path() / "corrupt.json";
        {
            std::ofstream out(corrupt_p);
            out << "[0, \"bad\"]";
        }
        Options bad_corrupt;
        bad_corrupt.drafter.expert_profile_path = corrupt_p;
        SEPPIA_TEST_THROWS(validate_options(bad_corrupt), std::invalid_argument);
        const auto dupe_p = ptmp.path() / "dupe.json";
        {
            std::ofstream out(dupe_p);
            out << "[1, 2, 1]";
        }
        Options bad_dupe;
        bad_dupe.drafter.expert_profile_path = dupe_p;
        SEPPIA_TEST_THROWS(validate_options(bad_dupe), std::invalid_argument);
        const auto oob_p = ptmp.path() / "oob.json";
        {
            std::ofstream out(oob_p);
            out << "[0, 1, 128]";
        }
        Options bad_oob;
        bad_oob.drafter.expert_profile_path = oob_p;
        SEPPIA_TEST_THROWS(validate_options(bad_oob), std::invalid_argument);
    }
    {
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--embed-host"}).overrides.is_embed_host == true);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--embed-host", "off"}).overrides.is_embed_host == false);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--no-embed-host"}).overrides.is_embed_host == false);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--embed-host=on"}).overrides.is_embed_host == true);
        SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--embed-host", "auto"}).overrides.is_embed_host.has_value());
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "--embed-host=maybe"}), std::invalid_argument);
    }
    {
        const Options legacy = parse({"seppia", "model", "--kv-disk-dir", "/tmp/kv"});
        SEPPIA_TEST_CHECK(legacy.tier.disk_dir == std::filesystem::path("/tmp/kv") &&
                          legacy.tier.disk_budget_bytes == tier::k_default_disk_budget_bytes);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--kv-disk", "/tmp/kv", "--kv-disk-budget", "2gb"})
                              .tier.disk_budget_bytes == (std::size_t{2} << 30));
        {
            test::ScopedEnv g("SEPPIA_KV_DISK_DIR", "/tmp/seppia-kv-env");
            SEPPIA_TEST_CHECK(parse({"seppia", "model", "--kv-disk", "auto"}).tier.disk_dir ==
                              std::filesystem::path("/tmp/seppia-kv-env"));
            SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--kv-disk", "off"}).tier.disk_dir.has_value());
        }
        SEPPIA_TEST_CHECK(cli::default_kv_disk_dir().filename() == "kv");
    }
    {
        const Options lo = parse({"seppia", "model", "--lora", "/tmp/a.gguf", "--lora", "D:\\l\\b.gguf:0.5",
                                  "--lora", "C:\\l\\c.gguf", "--lora", "/tmp/peft_dir:-0.25"});
        const std::pair<const char*, float> want[] = {
            {"/tmp/a.gguf", 1.0f}, {"D:\\l\\b.gguf", 0.5f}, {"C:\\l\\c.gguf", 1.0f}, {"/tmp/peft_dir", -0.25f}};
        SEPPIA_TEST_EQ(lo.loras.size(), std::size_t{4});
        for (std::size_t i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(lo.loras[i].path == std::filesystem::path(want[i].first));
            SEPPIA_TEST_NEAR(lo.loras[i].strength, want[i].second, 1e-6f);
        }
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "--lora", "/tmp/a.gguf:nan"}), std::invalid_argument);
    }
    {
        SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--drafter", "auto"}).overrides.drafter.has_value());
        SEPPIA_TEST_CHECK(error_of({"seppia", "model", "--drafter", "none", "--suffix-corpus", "/tmp/c.bin"})
                              .find("--suffix-corpus needs a drafter") != std::string::npos);
        const Options df = parse({"seppia", "model", "--drafter", "dflash2", "--suffix-corpus", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(df.overrides.drafter == spec::Kind::dflash2 &&
                          df.drafter.suffix_corpus_path == std::filesystem::path("/tmp/c.bin"));
    }
    {
        std::string out;
        cli::ArgParser ap("seppia suffix-build", "test");
        ap.option("--out", "PATH", "output", &out, {}, true);
        ap.alias("-o", "--out");
        parse_argv_with(ap, {"seppia", "-o", "/tmp/out.bin"});
        SEPPIA_TEST_CHECK(out == "/tmp/out.bin" && ap.given("--out"));
    }
}

void test_warm_prefix() {
    const text::ChatFormat fmt = test::make_inkling2_chat_format(
        "{%- if tools -%}[tools]{{ tools | tojson }}[/tools]{%- endif -%}"
        "{%- for m in messages -%}[{{ m.role }}]{{ m.content }}[/]{%- endfor -%}");
    using Json = cli::warm::Json;

    const cli::warm::Plan build = cli::warm::preset("opencode");
    const cli::warm::Plan plan = cli::warm::preset("opencode-plan");
    SEPPIA_TEST_EQ(build.tools.size(), std::size_t{12});
    SEPPIA_TEST_EQ(plan.tools.size(), std::size_t{10});
    std::vector<std::string> names;
    for (const Json& t : build.tools) names.push_back(t["function"]["name"].get<std::string>());
    for (const char* want : {"bash", "read", "write", "edit", "glob", "grep", "list", "webfetch",
                             "todowrite", "todoread", "question", "task"}) {
        SEPPIA_TEST_CHECK(std::find(names.begin(), names.end(), want) != names.end());
    }
    SEPPIA_TEST_CHECK(build.messages[0]["content"].get<std::string>().starts_with("You are opencode"));

    const std::vector<int32_t> ids = cli::warm::prefix(fmt, build);
    const std::string warmed = fmt.decode(ids);
    SEPPIA_TEST_CHECK(warmed.starts_with("[tools]") &&
                      warmed.find(std::string(cli::opencode::system_prompt())) != std::string::npos);

    const std::string system = build.messages[0]["content"].get<std::string>();
    for (const Json& msgs : {
             Json::array({Json{{"role", "system"}, {"content", system}}, Json{{"role", "user"}, {"content", "hi"}}}),
             Json::array({Json{{"role", "system"}, {"content", system + "\nHere is some useful information"}},
                          Json{{"role", "user"}, {"content", "fix the bug"}}}),
         }) {
        const auto turn1 = fmt.render(msgs, build.tools, text::ChatOptions{}).ids;
        SEPPIA_TEST_CHECK(ids.size() < turn1.size() && std::equal(ids.begin(), ids.end(), turn1.begin()));
    }
    SEPPIA_TEST_CHECK(cli::warm::digest(ids) == cli::warm::digest(cli::warm::prefix(fmt, build)));
    SEPPIA_TEST_CHECK(cli::warm::digest(ids) != cli::warm::digest(cli::warm::prefix(fmt, plan)));
    SEPPIA_TEST_THROWS((void)cli::warm::prefix(fmt, cli::warm::preset("none")), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::warm::preset("cursor"), std::invalid_argument);

    test::TempDir warm_tmp("seppia_warm_messages");
    const auto file = warm_tmp.child("messages.json");
    test::write_text_file(
        file,
        R"({"messages":[{"role":"system","content":"You are a careful agent."},)"
        R"({"role":"user","content":"read main.cpp"},{"role":"assistant","content":"ok"}],)"
        R"("tools":[{"type":"function","function":{"name":"read","parameters":{}}}]})");
    const std::string custom_text = fmt.decode(cli::warm::prefix(fmt, cli::warm::load(file)));
    SEPPIA_TEST_CHECK(custom_text.find("[assistant]ok[/]") != std::string::npos && custom_text.ends_with("[user]"));
}

void test_vram_budget_and_moe_host() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    for (const auto& tc : {
             std::pair{"auto", std::size_t{0}}, {"off", std::size_t{0}}, {"0", std::size_t{0}},
             {"8gb", 8 * k_gib}, {"12gb", 12 * k_gib}, {"16GiB", 16 * k_gib},
             {"24gb", 24 * k_gib}, {"12288mb", 12288 * k_mib},
         }) {
        SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", tc.first), tc.second);
    }
    for (const char* bad : {"", "12", "2048gb"}) {
        SEPPIA_TEST_THROWS((void)parse_vram_budget("--vram-budget", bad), std::invalid_argument);
    }

    SEPPIA_TEST_CHECK(!parse_moe_host("--moe-host-mb", "auto").has_value());
    for (const auto& tc : {
             std::pair{"off", std::size_t{0}}, {"0", std::size_t{0}}, {"4096", 4096 * k_mib}, {"6gb", 6 * k_gib}}) {
        SEPPIA_TEST_EQ(parse_moe_host("--moe-host-mb", tc.first).value(), tc.second);
    }
    SEPPIA_TEST_THROWS((void)parse_moe_host("--moe-host-mb", "bogus"), std::invalid_argument);

    for (const auto& tc : {
             std::pair{"0", std::size_t{0}}, {"512", 512 * k_mib}, {"2048", 2048 * k_mib},
             {"1gb", 1 * k_gib}}) {
        SEPPIA_TEST_EQ(parse_vram_reserve("--vram-reserve-mib", tc.first), tc.second);
    }
    for (const char* bad : {"", "-1", "abc", "2048gb"}) {
        SEPPIA_TEST_THROWS((void)parse_vram_reserve("--vram-reserve-mib", bad), std::invalid_argument);
    }

    SEPPIA_TEST_CHECK(parse_peer_gpus("--peer-gpus", "1,2") == (std::vector<int>{1, 2}));
    SEPPIA_TEST_CHECK(parse_peer_gpus("--peer-gpus", " 3 ") == (std::vector<int>{3}));
    for (const char* bad : {"", "1,1", "-1", "0,abc", "1,"}) {
        SEPPIA_TEST_THROWS((void)parse_peer_gpus("--peer-gpus", bad), std::invalid_argument);
    }

    const auto r0 = parse_plan_reclaim("--plan-reclaim-mib", "0:1024");
    SEPPIA_TEST_EQ(r0.first, 0);
    SEPPIA_TEST_EQ(r0.second, 1024 * k_mib);
    const auto r1 = parse_plan_reclaim("--plan-reclaim-mib", "2:2048");
    SEPPIA_TEST_EQ(r1.first, 2);
    SEPPIA_TEST_EQ(r1.second, 2048 * k_mib);
    for (const char* bad : {"", "1024", "-1:512", "0:", ":512", "1:abc", "1:2:3"}) {
        SEPPIA_TEST_THROWS((void)parse_plan_reclaim("--plan-reclaim-mib", bad), std::invalid_argument);
    }

    {
        test::ScopedEnv g1("SEPPIA_VRAM_BUDGET", "12gb");
        test::ScopedEnv g2("SEPPIA_MOE_HOST_MB", "4096");
        test::ScopedEnv g3("SEPPIA_VRAM_RESERVE_MIB", "768");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_EQ(env_opt.vram_budget_bytes, 12 * k_gib);
        SEPPIA_TEST_CHECK(env_opt.moe_host_bytes == 4096 * k_mib);
        SEPPIA_TEST_CHECK(env_opt.vram_reserve_bytes == 768 * k_mib);
    }

    {
        Options bad_peer;
        bad_peer.device_index = 0;
        bad_peer.peer_gpu_ids = {0};
        SEPPIA_TEST_THROWS(validate_options(bad_peer), std::invalid_argument);
        bad_peer.peer_gpu_ids = {1, 1};
        SEPPIA_TEST_THROWS(validate_options(bad_peer), std::invalid_argument);
        bad_peer.peer_gpu_ids = {-1};
        SEPPIA_TEST_THROWS(validate_options(bad_peer), std::invalid_argument);
    }

    {
        cli::EngineFlags flags;
        cli::ArgParser ap("seppia test", "test");
        cli::add_engine_flags(ap, flags);
        SEPPIA_TEST_CHECK(ap.help(false).find("--vram-budget") != std::string::npos &&
                          ap.help(false).find("--gpu-plan") != std::string::npos &&
                          ap.help(false).find("--moe-host-mb") == std::string::npos &&
                          ap.help(true).find("--moe-host-mb") != std::string::npos &&
                          ap.help(true).find("mutually exclusive with --moe-host-mb") !=
                              std::string::npos &&
                          ap.help(true).find("mutually exclusive with --moe-host-budget") !=
                              std::string::npos &&
                          ap.help(true).find("--vram-reserve-mib") != std::string::npos &&
                          ap.help(true).find("--peer-gpus") != std::string::npos &&
                          ap.help(true).find("--plan-reclaim-mib") != std::string::npos);
        parse_argv_with(ap, {"seppia", "model", "--vram-budget", "16gb", "--moe-host-mb", "6144",
                             "--vram-reserve-mib", "512", "--peer-gpus", "1,2",
                             "--plan-reclaim-mib", "0:1024", "--plan-reclaim-mib", "1:512",
                             "--gpu-plan"});
        SEPPIA_TEST_CHECK(flags.gpu_plan);
        const Options parsed = cli::build_engine_options(ap, flags);
        SEPPIA_TEST_EQ(parsed.vram_budget_bytes, 16 * k_gib);
        SEPPIA_TEST_CHECK(parsed.moe_host_bytes == 6144 * k_mib);
        SEPPIA_TEST_CHECK(parsed.vram_reserve_bytes == 512 * k_mib);
        SEPPIA_TEST_CHECK(parsed.peer_gpu_ids == (std::vector<int>{1, 2}));
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes.size(), std::size_t{2});
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[0].first, 0);
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[0].second, 1024 * k_mib);
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[1].first, 1);
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[1].second, 512 * k_mib);
    }
}

void test_doctor_build_info() {
    const cli::doctor::BuildInfo on = cli::doctor::BuildInfo::from(13040, true);
    SEPPIA_TEST_CHECK(on.cuda_toolkit == "13.4" && on.l2_hints && on.l2_hints_reason.empty() && on.l2_status() == "on");
    const auto j_on = on.to_json();
    SEPPIA_TEST_CHECK(j_on["cuda_toolkit"] == "13.4" && j_on["l2_hints"] == true && !j_on.contains("l2_hints_reason"));

    const cli::doctor::BuildInfo off = cli::doctor::BuildInfo::from(12080, false);
    SEPPIA_TEST_CHECK(off.cuda_toolkit == "12.8" && !off.l2_hints &&
                      off.l2_hints_reason == "built with CUDA 12.8, needs 13.4+" &&
                      off.l2_status() == "off (built with CUDA 12.8, needs 13.4+)");
    const auto j_off = off.to_json();
    SEPPIA_TEST_CHECK(j_off["cuda_toolkit"] == "12.8" && j_off["l2_hints"] == false &&
                      j_off["l2_hints_reason"] == "built with CUDA 12.8, needs 13.4+");

    const cli::doctor::BuildInfo dis = cli::doctor::BuildInfo::from(13040, false);
    SEPPIA_TEST_CHECK(dis.l2_hints_reason == "disabled at build time (SEPPIA_L2_HINTS=0)" &&
                      dis.to_json()["l2_hints_reason"] == "disabled at build time (SEPPIA_L2_HINTS=0)");
}

void test_doctor_report_and_format() {
    cli::doctor::Report r{};
    r.version = "0.1.0";
    r.build = cli::doctor::BuildInfo::from(13040, true);
    r.cuda_ok = true;
    r.device = 0;
    r.gpu_name = "RTX 4090";
    r.cc = 89;
    r.sms = 128;
    r.support_status = "supported";
    r.vram_free_bytes = std::uint64_t{20} << 30;
    r.vram_total_bytes = std::uint64_t{24} << 30;
    r.driver_version = 13040;
    r.runtime_version = 13040;
    r.has_fp8 = true;
    r.has_l2_evict_first = true;
    r.l2_bytes = std::uint64_t{72} << 20;
    r.mem_bw_gbps = 1008;
    r.ram_total_bytes = std::uint64_t{64} << 30;
    r.ram_avail_bytes = std::uint64_t{48} << 30;
    r.caches.push_back({
        .key = "kv_disk", .label = "kv disk", .dir = std::filesystem::path("/tmp/seppia\"cache\\kv"),
        .exists = true, .writable = true, .total_bytes = std::uint64_t{2} << 30,
        .free_bytes = std::uint64_t{100} << 30,
        .files = {{"slot_a.kv", std::uint64_t{1} << 30}, {"slot_b.kv", std::uint64_t{1} << 30}},
    });
    r.history.opencode_dir = std::filesystem::path("/tmp/opencode");
    r.history.opencode_schema = cli::history::OpencodeSchema::db_v2;
    r.history.has_opencode_db = true;
    r.history.claude_dir = std::filesystem::path("/tmp/claude");
    r.history.has_claude = false;
    SEPPIA_TEST_CHECK(r.is_healthy());

    {
        cli::doctor::Report no_gpu = r;
        no_gpu.cuda_ok = false;
        no_gpu.gpu_error = "no CUDA device";
        SEPPIA_TEST_CHECK(!no_gpu.is_healthy());
        const auto j = cli::doctor::to_json(no_gpu);
        SEPPIA_TEST_CHECK(j["ok"] == false && j["gpu"]["ok"] == false && j["gpu"]["error"] == "no CUDA device");
        SEPPIA_TEST_CHECK(cli::doctor::format_text(no_gpu, false).find("not detected (no CUDA device)") != std::string::npos);
    }
    {
        cli::doctor::Report bad = r;
        bad.model.requested = true;
        bad.model.exists = false;
        bad.model.ok = false;
        bad.model.requested_path = std::filesystem::path("/no/such/model");
        bad.model.error = "not found";
        SEPPIA_TEST_CHECK(!bad.is_healthy());
        const auto j = cli::doctor::to_json(bad);
        SEPPIA_TEST_CHECK(j["ok"] == false && j["model"]["ok"] == false && j["model"]["exists"] == false);
        SEPPIA_TEST_CHECK(cli::doctor::format_text(bad, false).find("/no/such/model (not found)") != std::string::npos);
    }
    r.model.requested = true;
    r.model.exists = true;
    r.model.ok = true;
    r.model.is_gguf = false;
    r.model.resolved_path = std::filesystem::path("/models/Inkling-2-Mini");
    r.model.family = "inkling2";
    r.model.has_config = true;
    r.model.has_tokenizer = true;
    r.model.tokenizer = "tokenizer.json";
    r.model.chat_template = "chat_template.jinja";
    r.model.has_mtp = true;
    r.model.mtp = "mtp.safetensors";
    r.model.dflash2_path = std::filesystem::path("/models/Inkling-2-Mini-DFlash2");
    SEPPIA_TEST_CHECK(r.is_healthy());

    const auto reparsed = nlohmann::json::parse(cli::doctor::to_json(r).dump());
    SEPPIA_TEST_CHECK(reparsed["ok"] == true && reparsed["version"] == "0.1.0" &&
                      reparsed["build"]["cuda_toolkit"] == "13.4" && reparsed["build"]["l2_hints"] == true &&
                      reparsed["gpu"]["ok"] == true && reparsed["gpu"]["name"] == "RTX 4090" &&
                      reparsed["gpu"]["cc"] == 89 && reparsed["gpu"]["support"] == "supported" &&
                      reparsed["gpu"]["vram_free_mb"] == (std::uint64_t{20} << 10) &&
                      reparsed["gpu"]["vram_total_mb"] == (std::uint64_t{24} << 10) &&
                      reparsed["gpu"]["vram_free_bytes"] == (std::uint64_t{20} << 30) &&
                      reparsed["gpu"]["vram_total_bytes"] == (std::uint64_t{24} << 30) &&
                      reparsed["gpu"]["cuda_driver"] == "13.4" && reparsed["gpu"]["cuda_runtime"] == "13.4" &&
                      reparsed["gpu"]["fp8"] == true && reparsed["gpu"]["pdl"] == false &&
                      reparsed["gpu"]["mem_bw_gbps"] == 1008 &&
                      reparsed["host"]["ram_total_mb"] == (std::uint64_t{64} << 10) &&
                      reparsed["host"]["ram_avail_mb"] == (std::uint64_t{48} << 10) &&
                      reparsed["model"]["ok"] == true && reparsed["model"]["family"] == "inkling2" &&
                      reparsed["caches"]["kv_disk"]["dir"] == "/tmp/seppia\"cache\\kv" &&
                      reparsed["caches"]["kv_disk"]["writable"] == true &&
                      reparsed["caches"]["kv_disk"]["free_bytes"] == (std::uint64_t{100} << 30) &&
                      reparsed["history"]["opencode"]["ok"] == true &&
                      reparsed["history"]["opencode"]["schema"] == "db_v2" &&
                      reparsed["history"]["opencode"]["db"] == true &&
                      reparsed["history"]["claude"]["exists"] == false);

    const std::string plain = cli::doctor::format_text(r, false);
    for (const char* s : {
             "  .:=#  sfumato - seppia doctor  v0.1.0\n",
             "RTX 4090 (sm_89) | 20.0 GB / 24.0 GB free | supported",
             "CUDA 13.4 | l2_hints=on | driver 13.4",
             "48.0 GB / 64.0 GB free RAM",
             "writable | 2 files (2.0 GB) | 100.0 GB free [slot_a.kv, slot_b.kv]",
             "opencode=ok (db_v2) | claude=none",
         }) {
        SEPPIA_TEST_CHECK(plain.find(s) != std::string::npos);
    }
    SEPPIA_TEST_CHECK(plain.find('\x1b') == std::string::npos);

    const std::string colour = cli::doctor::format_text(r, true);
    for (std::string_view s : {std::string_view(cli::palette::sfumato_mark),
                               std::string_view("sfumato \xc2\xb7 seppia doctor"),
                               std::string_view(" \xc2\xb7 "),
                               std::string_view(cli::palette::bone100)}) {
        SEPPIA_TEST_CHECK(colour.find(s) != std::string::npos);
    }
}

void test_perf_state_and_graph_stats() {
    perf::Metrics ps{};
    SEPPIA_TEST_EQ(ps.decode_graph().format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.spec_graph().format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.mega_graph().format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.wide_suffix().format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.batch_tree().format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.l2_hints().format(), std::string("N/A"));

    {
        const std::string na_line = ps.format_summary(perf::Summary{});
        SEPPIA_TEST_CHECK(na_line.find("mega_graph=N/A wide_suffix=N/A batch_tree=N/A") !=
                          std::string::npos);
    }

    ps.l2_hints().hit(true);
    ps.prefill_gemm_pin().hit(true);
    ps.sliding_l2_split().hit(false, "whole chunk", false);
    ps.moe_mma().hit(false, "bf16 dequant MMA", false);
    ps.decode_graph().hit(true);
    ps.spec_graph().hit(false, "disabled by config", false);
    for (int i = 0; i < 3; ++i) ps.record_mega_graph(true);
    ps.record_wide_suffix(false, "short_context", false);
    ps.record_batch_tree(false, "capture_failed", true);
    SEPPIA_TEST_EQ(ps.decode_graph().format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.spec_graph().format(), std::string("OFF(disabled by config)"));
    SEPPIA_TEST_EQ(ps.mega_graph().format(), std::string("ON(replays=3)"));
    SEPPIA_TEST_EQ(ps.wide_suffix().format(), std::string("OFF(short_context)"));
    SEPPIA_TEST_EQ(ps.batch_tree().format(), std::string("OFF(capture_failed)"));

    ps.decode_graph().record_capture();
    for (int i = 0; i < 12; ++i) ps.decode_graph().record_replay();
    SEPPIA_TEST_EQ(ps.decode_graph().format(), std::string("ON(replays=12)"));
    ps.decode_graph().record_off("capture_error", true);
    SEPPIA_TEST_EQ(ps.decode_graph().format(), std::string("ON(replays=12,partial=capture_error)"));
    ps.note("logprobs_no_spec", "bypassing spec");
    const std::string warns = ps.format_warnings();
    SEPPIA_TEST_CHECK(warns.find("decode_graph=OFF(capture_error)") != std::string::npos &&
                      warns.find("batch_tree=OFF(capture_failed)") != std::string::npos &&
                      warns.find("wide_suffix=OFF") == std::string::npos &&
                      warns.find("logprobs_no_spec(x1: bypassing spec)") != std::string::npos);

    const std::string active_line = ps.format_summary(perf::Summary{});
    SEPPIA_TEST_CHECK(
        active_line.find("mega_graph=ON(replays=3) wide_suffix=OFF(short_context) "
                         "batch_tree=OFF(capture_failed)") != std::string::npos);

    ps.reset_request();
    SEPPIA_TEST_EQ(ps.decode_graph().replays.load(), 0);
    SEPPIA_TEST_EQ(ps.decode_graph().captures.load(), 0);
    SEPPIA_TEST_EQ(ps.mega_graph().replays.load(), 0);
    SEPPIA_TEST_EQ(ps.decode_graph().format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.spec_graph().format(), std::string("OFF(disabled by config)"));
    SEPPIA_TEST_EQ(ps.mega_graph().format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.wide_suffix().format(), std::string("OFF(short_context)"));
    SEPPIA_TEST_EQ(ps.batch_tree().format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.l2_hints().format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.prefill_gemm_pin().format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.sliding_l2_split().format(), std::string("OFF(whole chunk)"));
    SEPPIA_TEST_EQ(ps.moe_mma().format(), std::string("OFF(bf16 dequant MMA)"));
    SEPPIA_TEST_CHECK(ps.format_warnings().empty());

    {
        perf::state().reset();
        perf::Metrics ep;
        perf::RequestScope sc(&ep);
        perf::state().record_mega_graph(true);
        perf::state().record_mega_graph(true);
        perf::state().record_wide_suffix(false, "disabled", false);
        const std::string scoped_line = perf::format_summary(sc, perf::Summary{});
        SEPPIA_TEST_CHECK(
            scoped_line.find("mega_graph=ON(replays=2) wide_suffix=OFF(disabled) batch_tree=N/A") !=
            std::string::npos);
        perf::state().record_batch_tree(false, "tree_fallback", true);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).find("batch_tree=OFF(tree_fallback)") !=
                          std::string::npos);
        perf::state().reset();
    }

    const std::string long_reason(640, 'x');
    ps.sliding_l2_split().reset();
    ps.sliding_l2_split().hit(false, long_reason, false);
    perf::Summary sum{};
    sum.kv_format = "seal4"; sum.reuse_mode = "extend"; sum.prompt_tokens = 128; sum.reused_tokens = 64;
    sum.generated_tokens = 32; sum.prefill_s = 0.05; sum.decode_s = 0.25; sum.ttft_s = 0.05;
    sum.vram_used_bytes = std::size_t{12} << 30; sum.vram_total_bytes = std::size_t{24} << 30;
    const std::string line = ps.format_summary(sum);
    SEPPIA_TEST_CHECK(line.size() > 700 && line.find(long_reason) != std::string::npos &&
                      line.find("vram=12.00/24.00GiB") != std::string::npos);

    log::clear_recent();
    log::set_console_echo(false);
    perf::set_console_echo(false);
    ps.note("hud_warn_probe", "pageable_stage");
    ps.emit(sum);
    perf::set_console_echo(true);
    log::set_console_echo(true);
    const auto entries = log::recent(16);
    SEPPIA_TEST_CHECK(std::any_of(entries.begin(), entries.end(), [](const log::Entry& e) {
        return e.level == "warn" && e.message.find("[seppia:perf:warn]") != std::string::npos &&
               e.message.find("hud_warn_probe") != std::string::npos;
    }));

    ps.reset();
    std::vector<std::thread> workers;
    std::exception_ptr thread_err;
    std::mutex err_mu;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t] {
            try {
                for (int i = 0; i < 200; ++i) {
                    ps.decode_graph().record_replay();
                    ps.l2_hints().hit(true);
                    if ((i & 31) == 0) ps.note(t % 2 == 0 ? "tag_a" : "tag_b", "reason");
                    (void)ps.decode_graph().format();
                    (void)ps.format_warnings();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!thread_err) thread_err = std::current_exception();
            }
        });
    }
    for (std::thread& w : workers) w.join();
    if (thread_err) std::rethrow_exception(thread_err);
    SEPPIA_TEST_EQ(ps.decode_graph().replays.load(), 800);
    SEPPIA_TEST_EQ(ps.decode_graph().format(), std::string("ON(replays=800)"));
}

void test_cli_flag_fixes_and_subcommands() {
    const gpu::Facts f4090 = make_4090_facts();
    const gpu::Facts f3090 = make_3090_facts();

    {
        test::TempDir tmp("seppia_test_vision_dir");
        const std::string dir_str = tmp.path().string();
        test::ScopedEnv e_vis_off("SEPPIA_VISION", "off");
        const Options vp = parse_engine_args({"seppia", "model", "--vision-path", dir_str.c_str()});
        SEPPIA_TEST_CHECK(vp.vision_path == tmp.path() &&
                          vp.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          resolve_options(vp, f4090).profile.vision_mode == gpu::VisionMode::resident &&
                          resolve_options(vp, f3090).profile.vision_mode == gpu::VisionMode::resident);
        const Options vp_gguf = parse_engine_args({"seppia", "model", "--vision=/m/mmproj.gguf"});
        SEPPIA_TEST_CHECK(vp_gguf.vision_path == std::filesystem::path("/m/mmproj.gguf") &&
                          vp_gguf.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          resolve_options(vp_gguf, f4090).profile.vision_mode == gpu::VisionMode::resident);
    }
    {
        test::ScopedEnv e_draft("SEPPIA_DRAFTER", "dspark");
        SEPPIA_TEST_CHECK(!parse_engine_args({"seppia", "model", "--drafter", "auto"}).overrides.drafter.has_value());
    }
    {
        test::ScopedEnv e1("SEPPIA_DRAFTER", "auto"), e2("SEPPIA_VISION", "auto"), e3("SEPPIA_EMBED_HOST", "auto"),
            e4("SEPPIA_DRAFT_TOKENS", "5"), e5("SEPPIA_KV_DISK_DIR", "auto");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(!env_opt.overrides.drafter.has_value() &&
                          env_opt.overrides.vision_preference == gpu::VisionPreference::auto_pick &&
                          !env_opt.overrides.is_embed_host.has_value() && env_opt.drafter.max_tokens_explicit &&
                          env_opt.drafter.max_tokens == 5 && env_opt.tier.disk_dir.has_value() &&
                          env_opt.tier.disk_dir->filename().string() == "kv" &&
                          cli::default_kv_disk_dir().filename().string() == "kv");
    }
    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "off");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(!env_opt.tier.disk_dir.has_value() && !env_opt.tier.disk_budget_bytes.has_value() &&
                          cli::default_kv_disk_dir().filename().string() == "kv");
    }
    {
        SEPPIA_TEST_THROWS(
            (void)parse_engine_args({"seppia", "model", "--profile", "none", "--suffix-corpus", "/tmp/c.bin"}),
            std::invalid_argument);
        Options prog;
        prog.preset = mem::Preset::none;
        prog.drafter.suffix_corpus_path = "/tmp/c.bin";
        SEPPIA_TEST_THROWS((void)resolve_options(prog, f4090), std::invalid_argument);
        const Options ok = parse_engine_args(
            {"seppia", "model", "--profile", "none", "--drafter", "suffix", "--suffix-corpus", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(resolve_options(ok, f4090).profile.drafter == spec::Kind::suffix);
    }
    {
        test::ScopedEnv e_q6("SEPPIA_LM_HEAD_Q6", "");
        const Options def = parse_engine_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(!def.lm_head_q6);
        SEPPIA_TEST_CHECK(!make_plan_request(resolve_options(def, f4090), false).lm_head_q6);

        const Options on = parse_engine_args({"seppia", "model", "--lm-head-q6"});
        SEPPIA_TEST_CHECK(on.lm_head_q6);
        const ResolvedOptions on_res = resolve_options(on, f4090);
        SEPPIA_TEST_CHECK(on_res.weight_policy.head == weights::QuantFormat::q6_k);
        SEPPIA_TEST_CHECK(make_plan_request(on_res, false).lm_head_q6);

        const Options off = parse_engine_args({"seppia", "model", "--lm-head-q6", "--no-lm-head-q6"});
        SEPPIA_TEST_CHECK(!off.lm_head_q6);
        SEPPIA_TEST_CHECK(!make_plan_request(resolve_options(off, f4090), false).lm_head_q6);

        const Options override_bf16 =
            parse_engine_args({"seppia", "model", "--lm-head-q6", "--layer-policy", "head:bf16"});
        const ResolvedOptions ov_res = resolve_options(override_bf16, f4090);
        SEPPIA_TEST_CHECK(ov_res.weight_policy.head == weights::QuantFormat::bf16);
        SEPPIA_TEST_CHECK(!make_plan_request(ov_res, false).lm_head_q6);
        Options policy{};
        policy.weight_overrides.head = weights::QuantFormat::q6_k;
        SEPPIA_TEST_CHECK(make_plan_request(resolve_options(policy, f4090), false).lm_head_q6);
    }
    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "");
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--kv-disk-budget", "4gb"}), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--kv-disk", "off", "--kv-disk-budget", "4gb"}),
                           std::invalid_argument);
    }
    {
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags ef{};
        cli::add_engine_flags(ap, ef);
        const std::string h = ap.help();
        SEPPIA_TEST_CHECK(h.find("--no-vision") != std::string::npos &&
                          h.find("--no-kv-grow") != std::string::npos &&
                          h.find("--mmproj") == std::string::npos &&
                          h.find("dense={auto,native,bf16,fp8,mxfp8,int8,int4}") != std::string::npos &&
                          h.find("q4_0") == std::string::npos);

        cli::ArgParser ap_sb("seppia suffix-build", "test");
        std::string out;
        bool no_tools = false;
        ap_sb.option("--out", "PATH", "output", &out, {}, true);
        ap_sb.alias("-o", "--out");
        ap_sb.flag("--include-tools", "include", nullptr);
        ap_sb.flag("--no-tools", "drop", &no_tools);
        ap_sb.exclusive({"--include-tools", "--no-tools"});
        SEPPIA_TEST_CHECK(ap_sb.help().find("-o, --out PATH") != std::string::npos);
        parse_argv_with(ap_sb, {"seppia", "-o", "/tmp/x.bin", "--include-tools"});
        SEPPIA_TEST_CHECK(ap_sb.given("--include-tools") && !no_tools);
    }

    auto parse_serve = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(ap, f, 4096);
        return f;
    };
    (void)parse_serve({"seppia", "model", "--cors-origin", "https://example.com", "--max-model-len", "0"});
    {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        f.cors_origin = std::string("https://a") + '\0' + "b";
        SEPPIA_TEST_THROWS(cli::check_flags(ap, f, 4096), std::invalid_argument);
    }
    const std::string def_note{text::k_default_thinking_close_note};
    const std::string def_loop_note{text::k_default_thinking_loop_note};
    struct ServeGuardCase {
        std::vector<const char*> args;
        int expect_reserve;
        int expect_guard;
        std::string expect_note;
        std::string expect_loop_note;
    };
    for (const ServeGuardCase& tc : {
             ServeGuardCase{{"seppia", "model"}, 512, 0, def_note, def_loop_note},
             {{"seppia", "--thinking-loop-guard", "model"}, 512, 32, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-answer-reserve", "512", "--thinking-loop-guard", "on"},
              512, 32, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-answer-reserve", "0", "--thinking-loop-guard", "off"},
              0, 0, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard", "0"}, 512, 0, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard", "8"}, 512, 8, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard=64"}, 512, 64, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard", "128"}, 512, 128, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-close-note", "Stop now."},
              512, 0, "Stop now.", def_loop_note},
             {{"seppia", "model", "--thinking-close-note="}, 512, 0, "", def_loop_note},
             {{"seppia", "model", "--thinking-close-note", ""}, 512, 0, "", def_loop_note},
             {{"seppia", "model", "--thinking-loop-note", "Loop stop."},
              512, 0, def_note, "Loop stop."},
             {{"seppia", "model", "--thinking-loop-note="}, 512, 0, def_note, ""},
             {{"seppia", "model", "--thinking-loop-note", ""}, 512, 0, def_note, ""},
         }) {
        const cli::ServeFlags f = parse_serve(tc.args);
        SEPPIA_TEST_EQ(f.engine.model, std::string("model"));
        SEPPIA_TEST_EQ(f.thinking_answer_reserve_tokens, tc.expect_reserve);
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(f.thinking_loop_guard_opt), tc.expect_guard);
        SEPPIA_TEST_EQ(f.thinking_close_note, tc.expect_note);
        SEPPIA_TEST_EQ(f.thinking_loop_note, tc.expect_loop_note);
    }
    for (const auto& tc : {
             std::pair<std::vector<const char*>, std::pair<std::string, int>>{
                 {"seppia", "model"}, {"", 0}},
             {{"seppia", "model", "--default-effort", "low", "--thinking-max-tokens", "1536"},
              {"low", 1536}},
             {{"seppia", "model", "--default-effort", "none", "--thinking-max-tokens", "0"},
              {"none", 0}},
             {{"seppia", "model", "--default-effort", "off"}, {"off", 0}},
             {{"seppia", "model", "--default-effort", "medium"}, {"medium", 0}},
             {{"seppia", "model", "--default-effort", "high"}, {"high", 0}},
             {{"seppia", "model", "--default-effort", "xhigh"}, {"xhigh", 0}},
             {{"seppia", "model", "--default-effort", "max"}, {"max", 0}},
         }) {
        const cli::ServeFlags f = parse_serve(tc.first);
        SEPPIA_TEST_EQ(f.default_effort, tc.second.first);
        SEPPIA_TEST_EQ(f.thinking_max_tokens, tc.second.second);
    }
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--cors-origin", "*\r\nX-Injected: 1"},
             {"seppia", "model", "--cors-origin", "https://a\nb"},
             {"seppia", "model", "--max-model-len", "-1"},
             {"seppia", "model", "--default-effort", ""},
             {"seppia", "model", "--default-effort", "bogus"},
             {"seppia", "model", "--default-effort", "0.5"},
             {"seppia", "model", "--thinking-max-tokens", "-1"},
             {"seppia", "model", "--thinking-max-tokens", "bogus"},
             {"seppia", "model", "--thinking-answer-reserve", "-1"},
             {"seppia", "model", "--thinking-answer-reserve", "bogus"},
             {"seppia", "model", "--thinking-loop-guard", "-1"},
             {"seppia", "model", "--thinking-loop-guard", "7"},
             {"seppia", "model", "--thinking-loop-guard", "129"},
             {"seppia", "model", "--thinking-loop-guard=7"},
             {"seppia", "model", "--thinking-loop-guard=129"},
             {"seppia", "model", "--thinking-loop-guard=bogus"},
             {"seppia", "model", "--thinking-loop-guard", "bogus"},
             {"seppia", "model", "--thinking-close-note"},
             {"seppia", "model", "--thinking-loop-note"},
         }) {
        SEPPIA_TEST_THROWS((void)parse_serve(bad), std::invalid_argument);
    }

    auto run_bench = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia bench", "test");
        cli::BenchFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(f);
    };
    run_bench({"seppia", "model", "--tokens", "64", "--runs", "1", "--repeat-long", "1", "--limit", "0", "--temperature", "0.7"});
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--tokens", "0"}, {"seppia", "model", "--runs", "0"},
             {"seppia", "model", "--repeat-long", "0"}, {"seppia", "model", "--limit", "-1"},
             {"seppia", "model", "--temperature", "-0.1"}, {"seppia", "model", "--temperature", "2.5"},
         }) {
        SEPPIA_TEST_THROWS(run_bench(bad), std::invalid_argument);
    }

    auto run_validate = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia validate", "test");
        cli::ValidateFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(ap, f);
    };
    run_validate({"seppia", "model", "--decode-steps", "0", "--max-gap-rate", "0.5", "--min-top1", "0.95"});
    for (const auto& conflict : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--record-logits", "a", "--compare-logits", "b"},
             {"seppia", "model", "--generate", "--path", "16"},
             {"seppia", "model", "--gen-tokens", "8", "--verify-path", "f.json"},
         }) {
        SEPPIA_TEST_THROWS(run_validate(conflict), cli::ArgError);
    }
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--decode-steps", "-1"}, {"seppia", "model", "--gen-tokens", "0"},
             {"seppia", "model", "--path", "0"}, {"seppia", "model", "--temperature", "2.5"},
             {"seppia", "model", "--tie-margin", "-0.1"}, {"seppia", "model", "--max-gap-rate", "-0.5"},
             {"seppia", "model", "--max-gap-rate", "nan"}, {"seppia", "model", "--max-kl", "-0.1"},
             {"seppia", "model", "--max-mean-kl", "-0.1"}, {"seppia", "model", "--min-top1", "1.1"},
         }) {
        SEPPIA_TEST_THROWS(run_validate(bad), std::invalid_argument);
    }

    auto run_doctor = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia doctor", "test");
        cli::DoctorFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(f);
    };
    run_doctor({"seppia", "--device", "0"});
    SEPPIA_TEST_THROWS(run_doctor({"seppia", "--device", "-1"}), std::invalid_argument);

    auto run_warmup = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia warmup", "test");
        cli::WarmupFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        const Options opt = cli::build_engine_options(ap, f.engine, true);
        cli::check_flags(ap, f, opt);
        return opt;
    };
    {
        cli::ArgParser ap("seppia warmup", "test");
        cli::WarmupFlags f{};
        cli::add_flags(ap, f);
        SEPPIA_TEST_CHECK(ap.help().find("opencode-build") != std::string::npos);
    }
    {
        test::ScopedEnv e_model("SEPPIA_MODEL", "/tmp/env-model");
        SEPPIA_TEST_EQ(run_warmup({"seppia", "--dry-run"}).model_path.string(), std::string("/tmp/env-model"));
    }
    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "");
        const Options opt = run_warmup({"seppia", "model", "--kv-disk-budget", "32gb"});
        SEPPIA_TEST_CHECK(opt.tier.disk_dir.has_value() && opt.tier.disk_dir->filename().string() == "kv" &&
                          opt.tier.disk_budget_bytes == (std::size_t{32} << 30));
    }
    SEPPIA_TEST_THROWS((void)run_warmup({"seppia", "model", "--preset", "opencode", "--messages", "req.json"}), cli::ArgError);
    SEPPIA_TEST_THROWS((void)run_warmup({"seppia", "model", "--kv-disk", "off"}), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)run_warmup({"seppia", "model", "--kv-disk", "off", "--kv-disk-budget", "32gb"}),
                       std::invalid_argument);
}

void test_control_vector_cli_and_env() {
    struct CvCase { const char* raw; const char* path; float scale; };
    for (const CvCase& tc : {
             CvCase{"/tmp/v.gguf", "/tmp/v.gguf", 1.0f},
             {"/tmp/v.gguf:-1.5", "/tmp/v.gguf", -1.5f},
             {R"(C:\models\v.gguf)", R"(C:\models\v.gguf)", 1.0f},
             {R"(C:\models\v.gguf:0.75)", R"(C:\models\v.gguf)", 0.75f},
             {R"(C:\models\v.gguf:-2.25)", R"(C:\models\v.gguf)", -2.25f},
             {"/tmp/dir:v1/vec.gguf", "/tmp/dir:v1/vec.gguf", 1.0f},
             {"/tmp/dir:v1/vec.gguf:0.5", "/tmp/dir:v1/vec.gguf", 0.5f},
         }) {
        const auto item = parse_control_vector_item("--control-vector", tc.raw);
        SEPPIA_TEST_EQ(item.path.string(), std::string(tc.path));
        SEPPIA_TEST_NEAR(item.scale, tc.scale, 1e-6f);
    }
    for (const char* bad : {"/tmp/v.gguf:abc", ":1.0", ""}) {
        SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector", bad), std::invalid_argument);
    }
    SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector-scaled", "/tmp/v.gguf", true), std::invalid_argument);

    for (const auto& tc : {std::tuple{"5:30", 5, 30}, {"-1:-1", -1, -1}}) {
        const auto [s, e] = parse_control_layer_range("--control-vector-layer-range", std::get<0>(tc));
        SEPPIA_TEST_EQ(s, std::get<1>(tc));
        SEPPIA_TEST_EQ(e, std::get<2>(tc));
    }
    for (const char* bad : {"20:10", "10", "1:2:3"}) {
        SEPPIA_TEST_THROWS(parse_control_layer_range("--control-vector-layer-range", bad), std::invalid_argument);
    }
    {
        test::ScopedEnv e_cv("SEPPIA_CONTROL_VECTOR", R"(C:\a.gguf:0.5,/tmp/b.gguf:-1.0)");
        test::ScopedEnv e_lr("SEPPIA_CONTROL_VECTOR_LAYER_RANGE", "10:25");
        const Options opt = options_from_env();
        SEPPIA_TEST_EQ(opt.edit.control_vectors.size(), std::size_t{2});
        SEPPIA_TEST_EQ(opt.edit.control_vectors[0].path.string(), std::string(R"(C:\a.gguf)"));
        SEPPIA_TEST_NEAR(opt.edit.control_vectors[0].scale, 0.5f, 1e-6f);
        SEPPIA_TEST_EQ(opt.edit.control_vectors[1].path.string(), std::string("/tmp/b.gguf"));
        SEPPIA_TEST_NEAR(opt.edit.control_vectors[1].scale, -1.0f, 1e-6f);
        SEPPIA_TEST_EQ(opt.edit.control_layer_start, 10);
        SEPPIA_TEST_EQ(opt.edit.control_layer_end, 25);
    }
    {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, {"seppia", "/tmp/qwen4.gguf", "--control-vector", "/tmp/a.gguf:1.5,/tmp/b.gguf",
                             "--control-vector-scaled", R"(C:\vecs\c.gguf:-0.75)", "--control-vector-layer-range", "8:32"});
        const Options opt = cli::build_engine_options(ap, f.engine);
        const std::pair<const char*, float> want[] = {
            {"/tmp/a.gguf", 1.5f}, {"/tmp/b.gguf", 1.0f}, {R"(C:\vecs\c.gguf)", -0.75f}};
        SEPPIA_TEST_EQ(opt.edit.control_vectors.size(), std::size_t{3});
        for (std::size_t i = 0; i < 3; ++i) {
            SEPPIA_TEST_EQ(opt.edit.control_vectors[i].path.string(), std::string(want[i].first));
            SEPPIA_TEST_NEAR(opt.edit.control_vectors[i].scale, want[i].second, 1e-6f);
        }
        SEPPIA_TEST_EQ(opt.edit.control_layer_start, 8);
        SEPPIA_TEST_EQ(opt.edit.control_layer_end, 32);
    }
}

void test_ple_io_and_cache_cli_and_env() {
    for (const auto& tc : {
             std::pair{"auto", PleIoPreference::auto_pick}, {"DIRECT", PleIoPreference::direct},
             {"mmap", PleIoPreference::mmap}, {"ram", PleIoPreference::ram}}) {
        SEPPIA_TEST_CHECK(parse_ple_io("--ple-io", tc.first) == tc.second);
    }
    for (const char* bad : {"bogus", ""}) {
        SEPPIA_TEST_THROWS(parse_ple_io("--ple-io", bad), std::invalid_argument);
    }
    SEPPIA_TEST_CHECK(!parse_ple_cache("--ple-cache", "auto").has_value());
    for (const auto& tc : {
             std::pair{"off", std::size_t{0}}, {"none", std::size_t{0}}, {"0", std::size_t{0}},
             {"512", std::size_t{512} << 20}, {"512mb", std::size_t{512} << 20},
             {"1gb", std::size_t{1} << 30}, {"2gb", std::size_t{2} << 30}}) {
        SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", tc.first).value(), tc.second);
    }
    for (const char* bad : {"bogus", ""}) {
        SEPPIA_TEST_THROWS(parse_ple_cache("--ple-cache", bad), std::invalid_argument);
    }
    {
        test::ScopedEnv e_io("SEPPIA_PLE_IO", "direct"), e_cache("SEPPIA_PLE_CACHE", "1gb");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(env_opt.ple_io == PleIoPreference::direct && env_opt.ple_cache_bytes == (std::size_t{1} << 30));
        const Options cli_opt = parse_engine_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(cli_opt.ple_io == PleIoPreference::direct && cli_opt.ple_cache_bytes == (std::size_t{1} << 30));
        const Options cli_ov = parse_engine_args({"seppia", "model", "--ple-io", "mmap", "--ple-cache", "off"});
        SEPPIA_TEST_CHECK(cli_ov.ple_io == PleIoPreference::mmap && cli_ov.ple_cache_bytes == std::size_t{0});
    }
    {
        test::ScopedEnv e_io("SEPPIA_PLE_IO", "ram"), e_cache("SEPPIA_PLE_CACHE", "0");
        const Options cli_auto = parse_engine_args({"seppia", "model", "--ple-io", "direct", "--ple-cache", "auto"});
        SEPPIA_TEST_CHECK(cli_auto.ple_io == PleIoPreference::direct && !cli_auto.ple_cache_bytes.has_value());
    }
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--ple-io", "invalid"}), cli::ArgError);
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--ple-cache", "invalid"}), std::invalid_argument);
}

void test_extra_weights_and_verify_pack_cli() {
    test::TempDir tmp("seppia_extra_opts");
    const auto e1 = tmp.child("extra1.gguf");
    const auto e2 = tmp.child("extra2.safetensors");
    test::write_text_file(e1, "stub1");
    test::write_text_file(e2, "stub2");

    const Options def = parse_engine_args({"seppia", "model"});
    SEPPIA_TEST_CHECK(def.extra_weights.empty());
    SEPPIA_TEST_CHECK(!def.verify_pack);

    const std::string s1 = os::path_utf8(e1);
    const std::string s2 = os::path_utf8(e2);
    const Options parsed = parse_engine_args(
        {"seppia", "model", "--extra-weights", s1.c_str(), "--extra-weights", s2.c_str(),
         "--verify-pack"});
    SEPPIA_TEST_EQ(parsed.extra_weights.size(), std::size_t{2});
    SEPPIA_TEST_EQ(parsed.extra_weights[0], e1);
    SEPPIA_TEST_EQ(parsed.extra_weights[1], e2);
    SEPPIA_TEST_CHECK(parsed.verify_pack);

    const std::string missing = os::path_utf8(tmp.child("does_not_exist.gguf"));
    SEPPIA_TEST_THROWS(
        (void)parse_engine_args({"seppia", "model", "--extra-weights", missing.c_str()}),
        std::invalid_argument);
}

void test_serve_cli_flags_and_listen_parse() {
    const auto [h1, p1] = cli::parse_listen_addr("127.0.0.1:8003");
    SEPPIA_TEST_EQ(h1, std::string("127.0.0.1"));
    SEPPIA_TEST_EQ(p1, 8003);

    const auto [h2, p2] = cli::parse_listen_addr("[::1]:9000");
    SEPPIA_TEST_EQ(h2, std::string("::1"));
    SEPPIA_TEST_EQ(p2, 9000);

    SEPPIA_TEST_THROWS((void)cli::parse_listen_addr("bad-no-port"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_listen_addr("127.0.0.1:99999"), std::invalid_argument);

    cli::ServeFlags sf;
    cli::ArgParser ap("seppia serve", "test serve");
    cli::add_flags(ap, sf);
    parse_argv_with(ap, {"seppia", "model-a", "--listen", "0.0.0.0:8080", "--admin-port", "9090",
                         "--max-loaded-models", "2", "--model-cache", "4gb", "--queue-timeout-s",
                         "15", "--drain-timeout-s", "10", "--max-connections", "1024", "--zdr"});
    SEPPIA_TEST_EQ(sf.listen, std::string("0.0.0.0:8080"));
    SEPPIA_TEST_EQ(sf.admin_port, 9090);
    SEPPIA_TEST_EQ(sf.max_loaded_models, 2);
    SEPPIA_TEST_EQ(sf.model_cache, std::string("4gb"));
    SEPPIA_TEST_EQ(sf.queue_timeout_s, 15.0);
    SEPPIA_TEST_EQ(sf.drain_timeout_s, 10.0);
    SEPPIA_TEST_EQ(sf.max_connections, 1024);
    SEPPIA_TEST_CHECK(sf.zdr);

    {
        cli::ServeFlags sf2;
        cli::ArgParser ap2("seppia serve", "test r9 flags");
        cli::add_flags(ap2, sf2);
        parse_argv_with(ap2, {"seppia", "model-a", "--admin-api-key", "adm-secret",
                              "--stats-history", "512", "--log-format", "json", "--lang", "ja",
                              "--rpm-limit", "120", "--tpm-limit", "50000",
                              "--unsafe-admin-no-auth"});
        cli::check_flags(ap2, sf2, 4096);
        SEPPIA_TEST_EQ(sf2.admin_api_key, std::string("adm-secret"));
        SEPPIA_TEST_EQ(sf2.stats_history, 512);
        SEPPIA_TEST_EQ(sf2.log_format, std::string("json"));
        SEPPIA_TEST_EQ(sf2.lang, std::string("ja"));
        SEPPIA_TEST_EQ(sf2.rpm_limit, 120);
        SEPPIA_TEST_EQ(sf2.tpm_limit, 50000);
        SEPPIA_TEST_CHECK(sf2.unsafe_admin_no_auth);
    }
    {
        cli::ServeFlags bad;
        cli::ArgParser apb("seppia serve", "bad lang");
        cli::add_flags(apb, bad);
        parse_argv_with(apb, {"seppia", "model-a", "--lang", "xx-INVALID"});
        SEPPIA_TEST_THROWS(cli::check_flags(apb, bad, 4096), std::invalid_argument);
    }
    {
        cli::ServeFlags bad;
        cli::ArgParser apb("seppia serve", "bad history");
        cli::add_flags(apb, bad);
        parse_argv_with(apb, {"seppia", "model-a", "--stats-history", "9999"});
        SEPPIA_TEST_THROWS(cli::check_flags(apb, bad, 4096), std::invalid_argument);
    }
    SEPPIA_TEST_CHECK(serve::is_loopback_host("127.0.0.1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("127.255.255.254"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("localhost"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("::1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("[::1]"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("127.999.0.1"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("127..1"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("127.0.0.1.2"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("0.0.0.0"));
}

void test_r3_batching_cli_flags() {
    const Options o1 = parse_engine_args({"seppia", "model", "--max-batch", "16",
                                          "--cache-isolation", "tenant", "--itl-target-ms", "45",
                                          "--no-multi-slot-spec"});
    SEPPIA_TEST_EQ(o1.max_batch_slots, 16);
    test::ScopedEnv env_slots("SEPPIA_CHECKPOINT_SLOTS", "3");
    const auto inherited = parse_engine_args({"seppia", "model"});
    SEPPIA_TEST_EQ(inherited.checkpoint_slots.value_or(-1), 3);
    const auto automatic = parse_engine_args({"seppia", "model", "--checkpoint-slots", "auto"});
    SEPPIA_TEST_CHECK(!automatic.checkpoint_slots);
    const auto off = parse_engine_args({"seppia", "model", "--checkpoint-slots", "0"});
    SEPPIA_TEST_EQ(off.checkpoint_slots.value_or(-1), 0);
    const auto opt = parse_engine_args({"seppia", "model", "--checkpoint-slots", "4"});
    SEPPIA_TEST_EQ(opt.checkpoint_slots.value_or(-1), 4);
    for (const char* bad : {"-1", "33", "bad", "2147483648"}) {
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--checkpoint-slots", bad}),
                           std::invalid_argument);
    }
    {
        test::ScopedEnv bad_env("SEPPIA_CHECKPOINT_SLOTS", "invalid");
        SEPPIA_TEST_THROWS((void)options_from_env(), std::invalid_argument);
    }
    SEPPIA_TEST_CHECK(o1.cache_isolation == tier::CacheIsolation::tenant);
    SEPPIA_TEST_EQ(o1.itl_target_ms, 45);
    SEPPIA_TEST_CHECK(!o1.use_multi_slot_spec);

    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--cache-isolation", "invalid"}),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--max-batch", "0"}),
                       std::invalid_argument);
}

void test_tela_cli_ux_and_safety() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    auto err_engine = [](const std::vector<const char*>& args) -> std::string {
        try {
            (void)parse_engine_args(args);
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    };
    auto parse_serve = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(ap, f, 4096);
        return f;
    };

    {
        const Options q1 = parse_engine_args(
            {"seppia", "model", "--quant", "drafter=int4,exl3-dense=q8_0"});
        SEPPIA_TEST_CHECK(q1.overrides.draft == weights::QuantFormat::int4 &&
                          q1.overrides.exl3_dense == weights::Exl3DenseMode::q8_0);
        const Options q2 = parse_engine_args(
            {"seppia", "model", "--quant", "draft=bf16,exl3_dense=native"});
        SEPPIA_TEST_CHECK(q2.overrides.draft == weights::QuantFormat::bf16 &&
                          q2.overrides.exl3_dense == weights::Exl3DenseMode::native);
        const std::string bad_dq = err_engine({"seppia", "model", "--quant", "drafter=fp8"});
        SEPPIA_TEST_CHECK(bad_dq.find("--quant") != std::string::npos &&
                          bad_dq.find("overrides.draft") == std::string::npos);

        test::ScopedEnv e_q("SEPPIA_QUANT", "dense=int8,kv=seal4,drafter=int4,exl3-dense=q8_0");
        const Options eq = options_from_env();
        SEPPIA_TEST_CHECK(eq.overrides.dense == weights::QuantFormat::int8 &&
                          eq.overrides.kv == kv::Format::seal4 &&
                          eq.overrides.draft == weights::QuantFormat::int4 &&
                          eq.overrides.exl3_dense == weights::Exl3DenseMode::q8_0);

        const Options u_norm =
            parse_engine_args({"seppia", "model", "--vram_budget", "16gb", "--max_batch", "8",
                               "--drafter-tokens", "5", "--drafter-min-confidence", "0.5"});
        SEPPIA_TEST_EQ(u_norm.vram_budget_bytes, 16 * k_gib);
        SEPPIA_TEST_EQ(u_norm.max_batch_slots, 8);
        SEPPIA_TEST_EQ(u_norm.drafter.max_tokens, 5);
        SEPPIA_TEST_NEAR(u_norm.drafter.min_confidence, 0.5f, 1e-6f);
    }

    {
        for (const auto& bad : std::vector<std::vector<const char*>>{
                 {"seppia", "model", "--kv-host-budget", "4096"},
                 {"seppia", "model", "--kv-disk", "/tmp/kv", "--kv-disk-budget", "4096"},
                 {"seppia", "model", "--vram-reserve", "512"},
                 {"seppia", "model", "--moe-host-budget", "4096"},
                 {"seppia", "model", "--plan-reclaim", "0:1024"},
                 {"seppia", "model", "--vram-reserve", "512M", "--vram-reserve-mib", "512"},
                 {"seppia", "model", "--moe-host-budget", "4G", "--moe-host-mb", "4096"},
                 {"seppia", "model", "--plan-reclaim", "0:1G", "--plan-reclaim-mib", "0:1024"},
             }) {
            SEPPIA_TEST_THROWS((void)parse_engine_args(bad), std::exception);
        }
        {
            test::ScopedEnv e_bad_hb("SEPPIA_KV_HOST_BUDGET", "4096");
            SEPPIA_TEST_THROWS((void)options_from_env(), std::invalid_argument);
        }
        {
            test::ScopedEnv e_bad_db("SEPPIA_KV_DISK_BUDGET", "4096");
            SEPPIA_TEST_THROWS((void)options_from_env(), std::invalid_argument);
        }
        SEPPIA_TEST_THROWS((void)parse_serve({"seppia", "model", "--model-cache", "4096"}),
                           std::invalid_argument);
        const cli::ServeFlags mc_ok = parse_serve({"seppia", "model", "--model-cache", "4G"});
        SEPPIA_TEST_EQ(cli::parse_model_cache_bytes(mc_ok.model_cache), 4 * k_gib);
        SEPPIA_TEST_EQ(cli::parse_model_cache_bytes("off"), std::size_t{0});

        const Options ok_b = parse_engine_args(
            {"seppia", "model", "--kv-host-budget", "4G", "--kv-disk", "/tmp/kv",
             "--kv-disk-budget", "16G", "--vram-reserve", "512M", "--moe-host-budget", "6G",
             "--plan-reclaim", "0:2G"});
        SEPPIA_TEST_EQ(ok_b.tier.host_budget_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(ok_b.tier.disk_budget_bytes.value_or(0), 16 * k_gib);
        SEPPIA_TEST_EQ(ok_b.vram_reserve_bytes.value_or(0), 512 * k_mib);
        SEPPIA_TEST_EQ(ok_b.moe_host_bytes.value_or(0), 6 * k_gib);
        SEPPIA_TEST_EQ(ok_b.plan_reclaim_bytes.size(), std::size_t{1});
        SEPPIA_TEST_EQ(ok_b.plan_reclaim_bytes[0].second, 2 * k_gib);
    }

    {
        const Options vg = parse_engine_args({"seppia", "--vision", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(vg.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          vg.model_path == std::filesystem::path("/path/to/model.gguf") &&
                          !vg.vision_path.has_value());

        test::TempDir mdir("seppia_test_vision_model_dir");
        const std::string mdir_s = mdir.path().string();
        const Options vd = parse_engine_args({"seppia", "--vision", mdir_s.c_str()});
        SEPPIA_TEST_CHECK(vd.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          vd.model_path == mdir.path() && !vd.vision_path.has_value());

        const Options vt = parse_engine_args({"seppia", "--vision", "true", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(vt.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          vt.model_path == std::filesystem::path("/path/to/model.gguf"));
        const Options vf = parse_engine_args({"seppia", "--vision", "0", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(vf.overrides.vision_preference == gpu::VisionPreference::off &&
                          vf.model_path == std::filesystem::path("/path/to/model.gguf"));
        const Options vdp = parse_engine_args(
            {"seppia", "model", "--vision", "dynamic", "--vision-path", "/m/mmproj.gguf"});
        SEPPIA_TEST_CHECK(vdp.overrides.vision_preference == gpu::VisionPreference::dynamic &&
                          vdp.vision_path == std::filesystem::path("/m/mmproj.gguf"));
        const Options vsp_before = parse_engine_args(
            {"seppia", "--vision", "/path/to/mmproj.gguf", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(vsp_before.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          vsp_before.vision_path == std::filesystem::path("/path/to/mmproj.gguf") &&
                          vsp_before.model_path == std::filesystem::path("/path/to/model.gguf"));
        const Options vsp_after = parse_engine_args(
            {"seppia", "/path/to/model.gguf", "--vision", "/path/to/mmproj.gguf"});
        SEPPIA_TEST_CHECK(vsp_after.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          vsp_after.vision_path == std::filesystem::path("/path/to/mmproj.gguf") &&
                          vsp_after.model_path == std::filesystem::path("/path/to/model.gguf"));
        const Options vsp_dir = parse_engine_args(
            {"seppia", "/path/to/model.gguf", "--vision", mdir_s.c_str()});
        SEPPIA_TEST_CHECK(vsp_dir.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          vsp_dir.vision_path == mdir.path() &&
                          vsp_dir.model_path == std::filesystem::path("/path/to/model.gguf"));
        const Options von_model = parse_engine_args({"seppia", "--vision", "on", "model.gguf"});
        SEPPIA_TEST_CHECK(von_model.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          !von_model.vision_path.has_value() &&
                          von_model.model_path == std::filesystem::path("model.gguf"));
        const Options voff_model = parse_engine_args({"seppia", "--vision", "off", "model.gguf"});
        SEPPIA_TEST_CHECK(voff_model.overrides.vision_preference == gpu::VisionPreference::off &&
                          !voff_model.vision_path.has_value() &&
                          voff_model.model_path == std::filesystem::path("model.gguf"));
        const Options vauto_model = parse_engine_args({"seppia", "--vision", "auto", "model.gguf"});
        SEPPIA_TEST_CHECK(vauto_model.overrides.vision_preference == gpu::VisionPreference::auto_pick &&
                          !vauto_model.vision_path.has_value() &&
                          vauto_model.model_path == std::filesystem::path("model.gguf"));
        const Options vdyn_model = parse_engine_args({"seppia", "--vision", "dynamic", "model.gguf"});
        SEPPIA_TEST_CHECK(vdyn_model.overrides.vision_preference == gpu::VisionPreference::dynamic &&
                          !vdyn_model.vision_path.has_value() &&
                          vdyn_model.model_path == std::filesystem::path("model.gguf"));
        const Options vbare_guard_u = parse_engine_args(
            {"seppia", "--vision", "/path/to/model.gguf", "--prefill_chunk", "512"});
        SEPPIA_TEST_CHECK(vbare_guard_u.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          !vbare_guard_u.vision_path.has_value() &&
                          vbare_guard_u.model_path == std::filesystem::path("/path/to/model.gguf") &&
                          vbare_guard_u.overrides.prefill_chunk_tokens == 512);
        const Options veq_path = parse_engine_args(
            {"seppia", "--vision=/path/to/mmproj.gguf", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(veq_path.overrides.vision_preference == gpu::VisionPreference::enabled &&
                          veq_path.vision_path == std::filesystem::path("/path/to/mmproj.gguf") &&
                          veq_path.model_path == std::filesystem::path("/path/to/model.gguf"));
        SEPPIA_TEST_THROWS(
            (void)parse_engine_args({"seppia", "model", "--vision", "off", "--vision-path", "/m/mmproj.gguf"}),
            cli::ArgError);
    }

    {
        test::ScopedEnv e_cg("SEPPIA_CUDA_GRAPHS", "0");
        test::ScopedEnv e_ps("SEPPIA_PROMPT_SKIP", "0");
        test::ScopedEnv e_ms("SEPPIA_MULTI_SLOT_SPEC", "0");
        const Options re_on = parse_engine_args(
            {"seppia", "model", "--cuda-graphs", "on", "--prompt-skip", "1",
             "--multi-slot-spec", "true", "--kv-grow", "0", "--embed-host", "1"});
        SEPPIA_TEST_CHECK(re_on.use_cuda_graphs && re_on.allow_prompt_skip &&
                          re_on.use_multi_slot_spec && !re_on.kv_grow &&
                          re_on.overrides.is_embed_host == true);

        const cli::ServeFlags sf_t = parse_serve(
            {"seppia", "model", "--structured-outputs", "false", "--banner", "0",
             "--thinking-loop-guard", "false"});
        SEPPIA_TEST_CHECK(!cli::parse_toggle_bool("--structured-outputs", sf_t.structured_outputs_opt) &&
                          !cli::parse_toggle_bool("--banner", sf_t.banner) &&
                          cli::parse_thinking_loop_guard(sf_t.thinking_loop_guard_opt) == 0);
        const cli::ServeFlags sf_hp = parse_serve({"seppia", "model", "--host", "0.0.0.0", "--port", "8080"});
        SEPPIA_TEST_EQ(sf_hp.host, std::string("0.0.0.0"));
        SEPPIA_TEST_EQ(sf_hp.port, 8080);
        for (const auto& conflict : std::vector<std::vector<const char*>>{
                 {"seppia", "model", "--listen", "0.0.0.0:8080", "--host", "127.0.0.1"},
                 {"seppia", "model", "--listen", "0.0.0.0:8080", "--port", "8003"},
                 {"seppia", "model", "--api-key", "k1", "--api-key-file", "/tmp/k"},
                 {"seppia", "model", "--model", "m1=/tmp/m1"},
             }) {
            SEPPIA_TEST_THROWS((void)parse_serve(conflict), std::invalid_argument);
        }
    }

    {
        test::TempDir df_dir("seppia_test_drafter_none");
        const std::string df_s = df_dir.path().string();
        const std::string err_none =
            err_engine({"seppia", "model", "--drafter", "none", "--drafter-path", df_s.c_str()});
        SEPPIA_TEST_CHECK(err_none.find("--drafter-path") != std::string::npos &&
                          err_none.find("--drafter none") != std::string::npos);
        const std::string err_missing = err_engine(
            {"seppia", "model", "--drafter-path", "/nonexistent/seppia/dflash2_weights"});
        SEPPIA_TEST_CHECK(err_missing.find("--drafter-path does not exist") != std::string::npos);

        auto val_err = [](auto mut) -> std::string {
            Options o;
            mut(o);
            try {
                validate_options(o);
            } catch (const std::invalid_argument& e) {
                return e.what();
            }
            return {};
        };
        SEPPIA_TEST_CHECK(val_err([](Options& o) { o.device_index = -1; }).find("--device") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(val_err([](Options& o) { o.checkpoint_slots = 33; })
                              .find("--checkpoint-slots") != std::string::npos);
        SEPPIA_TEST_CHECK(val_err([](Options& o) { o.max_batch_slots = 99; }).find("--max-batch") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(
            val_err([](Options& o) { o.overrides.draft = weights::QuantFormat::fp8; })
                .find("--quant drafter=") != std::string::npos);
        SEPPIA_TEST_CHECK(
            val_err([](Options& o) { o.drafter.min_confidence = 2.0f; }).find("--min-confidence") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            val_err([](Options& o) { o.tier.min_park_tokens = -1; }).find("--min-park-tokens") !=
            std::string::npos);
    }
}


void test_models_preset() {
    const cli::PresetFile file = cli::parse_preset_ini(
        "version = 1\n"
        "; comment\n"
        "[*]\n"
        "ctx = 8192\n"
        "quant = kv=seal4\n"
        "temperature = 0.3\n"
        "load-on-startup = big-model\n"
        "cache-isolation = tenant\n"
        "\n"
        "[fast]\n"
        "model = /m/a\n"
        "ctx = 4096\n"
        "spec = true\n"
        "cards = 1\n"
        "[big]\n"
        "model = /m/b\n"
        "id = big-model\n"
        "drafter = none\n"
        "ple = /m/ngram\n"
        "drafter-tokens = 5\n"
        "cuda_graphs = off\n"
        "top-p = 0.8\n"
        "temperature = 0.6\n");
    SEPPIA_TEST_EQ(file.models.size(), std::size_t{2});

    const auto resolve = [&](std::initializer_list<const char*> cli_args) {
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        std::vector<const char*> av{"seppia"};
        av.insert(av.end(), cli_args.begin(), cli_args.end());
        ap.parse_or_throw(static_cast<int>(av.size()), const_cast<char**>(av.data()));
        return cli::resolve_preset(file, ap);
    };
    const auto has = [](const cli::PresetModel& m, const std::string& tok) {
        return std::find(m.tokens.begin(), m.tokens.end(), tok) != m.tokens.end();
    };

    const cli::PresetPlan plan = resolve({"--models-preset", "x.ini"});
    SEPPIA_TEST_EQ(plan.load_on_startup, std::string("big-model"));
    SEPPIA_TEST_CHECK(plan.cache_isolation == tier::CacheIsolation::tenant);
    auto m = plan.models;
    SEPPIA_TEST_EQ(m.size(), std::size_t{2});
    SEPPIA_TEST_EQ(m[0].id, std::string("fast"));
    SEPPIA_TEST_EQ(m[1].id, std::string("big-model"));
    SEPPIA_TEST_CHECK(has(m[0], "--ctx=4096") && !has(m[0], "--ctx=8192"));
    SEPPIA_TEST_CHECK(has(m[1], "--ctx=8192"));
    SEPPIA_TEST_CHECK(has(m[0], "--quant=kv=seal4") && has(m[0], "--spec"));
    SEPPIA_TEST_CHECK(has(m[1], "--drafter=none") && has(m[1], "--cuda-graphs=off"));
    SEPPIA_TEST_CHECK(has(m[1], "--ple-path=/m/ngram") && has(m[1], "--draft-tokens=5"));
    SEPPIA_TEST_EQ(m[0].cards, (std::vector<int>{1}));
    SEPPIA_TEST_CHECK(has(m[0], "--temperature=0.3") && has(m[0], "--cache-isolation=tenant"));
    SEPPIA_TEST_CHECK(has(m[1], "--temperature=0.6") && !has(m[1], "--temperature=0.3"));
    SEPPIA_TEST_CHECK(has(m[1], "--top-p=0.8") && !has(m[0], "--top-p=0.8"));

    m = resolve({"--temperature", "1.0", "--cache-isolation", "off"}).models;
    SEPPIA_TEST_CHECK(!has(m[0], "--temperature=0.3") && !has(m[1], "--temperature=0.6"));
    SEPPIA_TEST_CHECK(!has(m[0], "--cache-isolation=tenant") && has(m[1], "--top-p=0.8"));

    m = resolve({"--ctx", "2048", "--drafter", "dspark"}).models;
    SEPPIA_TEST_CHECK(!has(m[0], "--ctx=4096") && !has(m[1], "--ctx=8192"));
    SEPPIA_TEST_CHECK(!has(m[1], "--drafter=none") && !has(m[0], "--spec"));

    m = resolve({"--quant", "dense=q4"}).models;
    SEPPIA_TEST_CHECK(has(m[0], "--quant=kv=seal4") && has(m[1], "--quant=kv=seal4"));
    SEPPIA_TEST_CHECK(has(m[0], "--ctx=4096"));

    m = resolve({"--ple", "/cli/ngram"}).models;
    SEPPIA_TEST_CHECK(!has(m[1], "--ple-path=/m/ngram"));

    {
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        const cli::PresetPlan lazy = cli::resolve_preset(cli::parse_preset_ini("[a]\nmodel=/m\n"), ap);
        SEPPIA_TEST_CHECK(lazy.load_on_startup.empty() && !lazy.cache_isolation.has_value());
    }

    const auto bad = [](const char* text) {
        const cli::PresetFile f = cli::parse_preset_ini(text);
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        (void)cli::resolve_preset(f, ap);
    };
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nport=9\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nnonsense=1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nqcache=on\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nno-prompt-skip=true\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nctx=1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[*]\nmodel=/m\n[a]\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nspec=maybe\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nload-on-startup=a\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncache-isolation=tenant\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncards=1\ndevice=0\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[*]\nload-on-startup=nope\n[a]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[*]\ncache-isolation=bogus\n[a]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nid=x\nalias=y\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m/1\n[b]\nmodel=/m/2\nid=a\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m/1\nid=dup\n[b]\nmodel=/m/2\nalias=dup\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncards=0,1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncards=-1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ndefault-effort=low\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nthinking-max-tokens=512\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini(""), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]\n[a]\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a[b]]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]b]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a\x01" "b]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a\tb]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]\njunk\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("x=1\n[a]\n"), std::invalid_argument);

    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini(std::string("[a]\nmodel=/m/abc") + '\0' + "def\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[*]\nctx=1\n[a]\nmodel=/m\n[*]\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]\nmodel=/m\nversion=1\n"), std::invalid_argument);
    const cli::PresetFile bom = cli::parse_preset_ini("\xEF\xBB\xBFversion = 1\r\n[a]\r\nmodel = /m\r\n");
    SEPPIA_TEST_EQ(bom.models.size(), std::size_t{1});
    SEPPIA_TEST_EQ(bom.models[0].entries[0].value, std::string("/m"));

    {
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        const cli::PresetFile pf = cli::parse_preset_ini(
            "[*]\n"
            "cache-isolation = TENANT\n"
            "spec = true\n"
            "spec = false\n"
            "[a]\n"
            "model = /m/caf\xC3\xA9.gguf\n"
            "spec = true\n"
            "spec = false\n"
            "[b]\n"
            "model = /m/b.gguf\n"
            "spec = false\n"
            "spec = true\n");
        const cli::PresetPlan toggle_plan = cli::resolve_preset(pf, ap);
        SEPPIA_TEST_CHECK(toggle_plan.cache_isolation == tier::CacheIsolation::tenant);
        SEPPIA_TEST_CHECK(has(toggle_plan.models[0], "--cache-isolation=tenant"));
        SEPPIA_TEST_CHECK(!has(toggle_plan.models[0], "--cache-isolation=TENANT"));
        SEPPIA_TEST_CHECK(!has(toggle_plan.models[0], "--spec"));
        SEPPIA_TEST_CHECK(has(toggle_plan.models[1], "--spec"));
        const auto specs = cli::plan_preset_specs(toggle_plan, ap, {}, false);
        SEPPIA_TEST_EQ(specs.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(specs[0].engine_options.cache_isolation == tier::CacheIsolation::tenant);
        SEPPIA_TEST_EQ(specs[0].engine_options.model_path, os::path_from_utf8("/m/caf\xC3\xA9.gguf"));
        SEPPIA_TEST_CHECK(!specs[0].engine_options.overrides.drafter.has_value());
        SEPPIA_TEST_CHECK(specs[1].engine_options.overrides.drafter.has_value());
    }

    {
        test::TempDir tmp("seppia_preset_cap");
        const auto small_p = tmp.child("ok.ini");
        {
            std::ofstream ofs(small_p, std::ios::binary);
            ofs << "[a]\nmodel = /m/a\n";
        }
        const cli::PresetFile ok_pf = cli::load_preset_file(small_p);
        SEPPIA_TEST_EQ(ok_pf.models.size(), std::size_t{1});

        const auto big_p = tmp.child("huge.gguf");
        {
            std::ofstream ofs(big_p, std::ios::binary);
            ofs.seekp(static_cast<std::streamoff>(4u * 1024u * 1024u));
            ofs.put('\n');
        }
        SEPPIA_TEST_THROWS((void)cli::load_preset_file(big_p), std::invalid_argument);
    }

    {
        const cli::PresetFile pf = cli::parse_preset_ini(
            "[*]\nctx = 4096\n[a]\nmodel = /nonexistent/a.gguf\ntemperature = 0.3\ncards = 1\n"
            "[b]\nmodel = /nonexistent/b.gguf\ntemperature = 0.6\ntop-k = 40\n");
        const auto specs_for = [&](std::initializer_list<const char*> cli_args, bool zdr = false) {
            cli::ServeFlags sf;
            cli::ArgParser ap("seppia serve", "t");
            cli::add_flags(ap, sf);
            std::vector<const char*> av{"seppia"};
            av.insert(av.end(), cli_args.begin(), cli_args.end());
            ap.parse_or_throw(static_cast<int>(av.size()), const_cast<char**>(av.data()));
            std::vector<std::string> tokens;
            for (const char* a : cli_args) tokens.emplace_back(a);
            return cli::plan_preset_specs(cli::resolve_preset(pf, ap), ap, tokens, zdr);
        };
        auto specs = specs_for({"--models-preset", "x.ini"});
        SEPPIA_TEST_EQ(specs.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(std::abs(specs[0].sampling_defaults.temperature - 0.3f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::abs(specs[1].sampling_defaults.temperature - 0.6f) < 1e-6f);
        SEPPIA_TEST_CHECK(!specs[0].sampling_defaults.top_k.has_value());
        SEPPIA_TEST_EQ(specs[1].sampling_defaults.top_k.value_or(0), 40);
        SEPPIA_TEST_EQ(specs[0].device_indices, (std::vector<int>{1}));
        SEPPIA_TEST_EQ(specs[0].engine_options.device_index, 1);
        SEPPIA_TEST_EQ(specs[1].device_indices, (std::vector<int>{0}));

        specs = specs_for({"--models-preset", "x.ini", "--temperature", "1.0", "--device", "0"});
        SEPPIA_TEST_CHECK(std::abs(specs[0].sampling_defaults.temperature - 1.0f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::abs(specs[1].sampling_defaults.temperature - 1.0f) < 1e-6f);
        SEPPIA_TEST_EQ(specs[0].device_indices, (std::vector<int>{0}));

        specs = specs_for({"--models-preset", "x.ini"}, true);
        SEPPIA_TEST_CHECK(specs[0].engine_options.cache_isolation == tier::CacheIsolation::off);
        SEPPIA_TEST_CHECK(specs[0].engine_options.tier.host_mode == tier::HostMode::disabled);
    }

    char a0[] = "seppia", a1[] = "--models-preset=f.ini", a2[] = "--ctx", a3[] = "1k", a4[] = "--models-preset",
         a5[] = "g.ini";
    char* av[] = {a0, a1, a2, a3, a4, a5};
    SEPPIA_TEST_EQ(cli::strip_catalog_args(6, av), (std::vector<std::string>{"--ctx", "1k"}));
}

void test_auto_batch_kv_budget_and_elastic_spec_parity() {
    constexpr std::size_t k_kib = std::size_t{1} << 10;
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;

    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 2131 * k_mib;
    fp.embed_bytes = 500 * k_mib;
    fp.lm_head_bytes = 200 * k_mib;
    fp.drafter.storage = mem::WorkingSet{336 * k_mib};
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.prefill = mem::WorkingSet{256 * k_mib};
    fp.bytes_per_slot_state = 64 * k_mib;
    fp.bytes_per_checkpoint = 64 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.kv_backing = mem::KvBacking::vmm;
    fp.supports_nvme_experts = false;
    fp.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_fallback[i] = kv::Format::fp8;
    }
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 179 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
    fp.moe_layers.reserve(40);
    for (int l = 0; l < 40; ++l) {
        fp.moe_layers.push_back(mem::LayerExpertFootprint{
            .layer = l,
            .experts = 256,
            .top_k = 8,
            .expert_slab_bytes = 1664 * k_kib,
            .size_class_id = 0,
        });
    }

    mem::DeviceSnapshot dev{};
    dev.device_id = 0;
    dev.total_vram_bytes = 24 * k_gib;
    dev.cuda_free_bytes = 23 * k_gib;
    dev.is_blas_prewarmed = true;
    dev.facts = make_gpu("RTX 4090", 8, 9, 128, 24, true, false, true, false);
    dev.facts.mem_bw_gbps = 1008;
    dev.vmm_granularity_bytes = 2 * k_mib;

    mem::HostSnapshot host{};
    host.mem.total_bytes = 64 * k_gib;
    host.mem.available_bytes = 48 * k_gib;
    host.mem.commit_available_bytes = 48 * k_gib;
    host.pin_limit_bytes = 32 * k_gib;
    host.pin_headroom_bytes = 1 * k_gib;

    Options opts{};
    opts.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
    opts.kv_grow = true;
    opts.max_batch_slots = 0;
    opts.overrides.kv = kv::Format::int8;
    opts.overrides.drafter = spec::Kind::hybrid;
    const ResolvedOptions resolved = resolve_options(opts, dev.facts);

    const std::array<mem::DeviceSnapshot, 1> devs{dev};
    const mem::PlanRequest auto_req = make_plan_request(resolved, true);
    const mem::MemoryPlan auto_plan = mem::plan(devs, host, fp, auto_req);
    SEPPIA_TEST_CHECK(auto_plan.is_feasible);
    SEPPIA_TEST_CHECK(!auto_plan.has_spilled_experts);
    SEPPIA_TEST_EQ(auto_plan.expert_ram_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(auto_plan.expert_backing, mem::ExpertBacking::none);
    for (const mem::LayerExpertPlan& lp : auto_plan.expert_layers) {
        SEPPIA_TEST_EQ(lp.primary_vram_slots, 256);
        SEPPIA_TEST_EQ(lp.ram_slots, 0);
    }

    Options exp_opts = opts;
    exp_opts.max_batch_slots = 64;
    const ResolvedOptions exp_resolved = resolve_options(exp_opts, dev.facts);
    const mem::PlanRequest exp_req = make_plan_request(exp_resolved, true);
    const mem::MemoryPlan exp_plan = mem::plan(devs, host, fp, exp_req);
    SEPPIA_TEST_CHECK(exp_plan.is_feasible);
    SEPPIA_TEST_EQ(exp_plan.pool.max_slots, 64);
    SEPPIA_TEST_CHECK(exp_plan.has_spilled_experts);
    SEPPIA_TEST_CHECK(exp_plan.expert_ram_bytes > 0);
    SEPPIA_TEST_CHECK(exp_plan.kv_elastic_reclaimable_bytes > 0);

    ModelConfig mcfg{};
    mcfg.num_layers = 40;
    mcfg.experts = 256;
    mcfg.top_k = 8;
    SEPPIA_TEST_CHECK(exp_plan.has_spilled_experts);
    SEPPIA_TEST_CHECK(exp_plan.resident_layers < 40);
    SEPPIA_TEST_EQ(exp_plan.total_layers, 40);

    auto frozen = exp_resolved;
    frozen.options.drafter.weight_format = weights::QuantFormat::int8;
    const auto elastic_spec =
        plan_auto_spec(frozen, {.config = mcfg}, {spec::Kind::hybrid, {}}, 8);
    SEPPIA_TEST_EQ(elastic_spec.drafter_format, weights::QuantFormat::int8);
    SEPPIA_TEST_EQ(elastic_spec.max_verify_nodes, 8);
}

void test_zdr_kv_disk_conflict_rejected() {
    auto run_check = [](std::initializer_list<const char*> args) {
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        std::vector<const char*> av{"seppia"};
        av.insert(av.end(), args.begin(), args.end());
        ap.parse_or_throw(static_cast<int>(av.size()), const_cast<char**>(av.data()));
        cli::check_flags(ap, sf, 4096);
    };

    SEPPIA_TEST_THROWS(run_check({"model.gguf", "--zdr", "--kv-disk", "on"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(run_check({"model.gguf", "--zdr", "--kv-disk", "auto"}),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(run_check({"model.gguf", "--zdr", "--kv-disk", "/mnt/stash4t/tmp/kv"}),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(run_check({"model.gguf", "--zdr", "--kv-disk-budget", "4gb"}),
                       std::invalid_argument);
    run_check({"model.gguf", "--zdr", "--kv-disk", "off"});
    run_check({"model.gguf", "--zdr"});
}

void test_v26_all_env_vars_models_config_and_peer_gpus() {
    const gpu::Facts f4090 = make_4090_facts();
    {
        test::ScopedEnv e1("SEPPIA_PRUNED_UNEMBED", "0");
        test::ScopedEnv e2("SEPPIA_L2_HINTS", "off");
        test::ScopedEnv e3("SEPPIA_PDL", "off");
        test::ScopedEnv e4("SEPPIA_MOE_MMA", "bf16_dequant");
        test::ScopedEnv e5("SEPPIA_DFLASH2_HOST_CODEBOOKS", "1");
        test::ScopedEnv e6("SEPPIA_DFLASH2_SUFFIX", "0");
        test::ScopedEnv e7("SEPPIA_STRICT_FASTPATH", "1");
        test::ScopedEnv e8("SEPPIA_MULTI_SLOT_SPEC", "0");
        test::ScopedEnv e9("SEPPIA_KV_GROW", "0");
        test::ScopedEnv e10("SEPPIA_PROMPT_SKIP", "0");
        test::ScopedEnv e11("SEPPIA_ITL_TARGET_MS", "75");
        test::ScopedEnv e12("SEPPIA_CACHE_ISOLATION", "tenant");
        test::ScopedEnv e13("SEPPIA_MODEL_PATH", "/tmp/fallback_model.gguf");
        test::ScopedEnv e14("SEPPIA_MODEL", "/tmp/primary_model.gguf");

        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(!env_opt.use_pruned_unembed);
        SEPPIA_TEST_EQ(env_opt.overrides.paths.l2_evict_first, false);
        SEPPIA_TEST_EQ(env_opt.overrides.paths.pdl, false);
        SEPPIA_TEST_EQ(env_opt.overrides.paths.moe_mma, gpu::MoeMmaPath::bf16_dequant);
        SEPPIA_TEST_CHECK(env_opt.drafter.host_codebooks.has_value() && *env_opt.drafter.host_codebooks);
        SEPPIA_TEST_CHECK(!env_opt.drafter.has_dflash2_suffix);
        SEPPIA_TEST_CHECK(env_opt.strict_fastpath);
        SEPPIA_TEST_CHECK(!env_opt.use_multi_slot_spec);
        SEPPIA_TEST_CHECK(!env_opt.kv_grow);
        SEPPIA_TEST_CHECK(!env_opt.allow_prompt_skip);
        SEPPIA_TEST_EQ(env_opt.itl_target_ms, 75);
        SEPPIA_TEST_EQ(env_opt.cache_isolation, tier::CacheIsolation::tenant);
        SEPPIA_TEST_EQ(env_opt.model_path, std::filesystem::path("/tmp/primary_model.gguf"));

        const Options cli_over = parse_engine_args(
            {"seppia", "/tmp/cli_model.gguf", "--kv-grow", "on", "--cache-isolation", "global"});
        SEPPIA_TEST_EQ(cli_over.model_path, std::filesystem::path("/tmp/cli_model.gguf"));
        SEPPIA_TEST_CHECK(cli_over.kv_grow);
        SEPPIA_TEST_EQ(cli_over.cache_isolation, tier::CacheIsolation::global);
        (void)resolve_options(cli_over, f4090);
    }

    {
        const Options peer_ok = parse_engine_args({"seppia", "model.gguf", "--device", "0", "--peer-gpus", "1,2"});
        SEPPIA_TEST_EQ(peer_ok.peer_gpu_ids.size(), std::size_t{2});
        SEPPIA_TEST_EQ(peer_ok.peer_gpu_ids[0], 1);
        SEPPIA_TEST_EQ(peer_ok.peer_gpu_ids[1], 2);

        SEPPIA_TEST_THROWS(
            (void)resolve_options(
                parse_engine_args({"seppia", "model.gguf", "--device", "0", "--peer-gpus", "0"}),
                f4090),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            (void)resolve_options(
                parse_engine_args({"seppia", "model.gguf", "--device", "0", "--peer-gpus", "1,1"}),
                f4090),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            (void)parse_engine_args({"seppia", "model.gguf", "--device", "0", "--peer-gpus", "-1"}),
            std::invalid_argument);
    }

    {
        test::TempDir tmp("seppia_models_cfg");
        const auto m1 = tmp.child("m1.gguf");
        const auto m2 = tmp.child("m2.gguf");
        test::write_text_file(m1, "GGUF");
        test::write_text_file(m2, "GGUF");

        const auto good_json = tmp.child("models.json");
        test::write_text_file(
            good_json,
            nlohmann::json::array({{{"id", "alpha"}, {"model", m1.string()}},
                                   {{"id", "beta"}, {"model", m2.string()}}})
                .dump());
        {
            cli::ArgParser ap("seppia serve", "test");
            cli::ServeFlags f{};
            cli::add_flags(ap, f);
            const std::string cfg_s = good_json.string();
            parse_argv_with(ap, {"seppia", "--models-config", cfg_s.c_str()});
            cli::check_flags(ap, f, 4096);
            SEPPIA_TEST_EQ(f.models_config, cfg_s);
        }
        {
            cli::ArgParser ap("seppia serve", "test");
            cli::ServeFlags f{};
            cli::add_flags(ap, f);
            const std::string spec_a = "alpha=" + m1.string();
            const std::string spec_b = "beta=" + m2.string();
            parse_argv_with(ap, {"seppia", "--model", spec_a.c_str(), "--model", spec_b.c_str()});
            cli::check_flags(ap, f, 4096);
            SEPPIA_TEST_EQ(f.models.size(), std::size_t{2});
        }
        {
            cli::ArgParser ap("seppia serve", "test");
            cli::ServeFlags f{};
            cli::add_flags(ap, f);
            const std::string m1_s = m1.string();
            const std::string spec_a = "alpha=" + m1.string();
            parse_argv_with(ap, {"seppia", m1_s.c_str(), "--model", spec_a.c_str()});
            SEPPIA_TEST_THROWS(cli::check_flags(ap, f, 4096), std::invalid_argument);
        }
    }
}

void test_sidecar_mtp_auto_discovery_and_off_reasons() {
    auto write_nemochonk_base_gguf = [](const std::filesystem::path& p) {
        test::GgufWriter w;
        w.header(1, 6);
        w.kv_str("general.architecture", "nemochonk");
        w.kv_u32("nemochonk.embedding_length", 256);
        w.kv_u32("nemochonk.block_count", 4);
        w.kv_u32("nemochonk.attention.head_count", 4);
        w.kv_u32("nemochonk.attention.head_count_kv", 1);
        w.kv_str("nemochonk.hybrid_layer_pattern", "M-ME*EM-");
        const std::vector<float> dummy(4, 1.0f);
        w.add_f32_tensor("output_norm.weight", {4}, dummy);
        w.emit_tensors(32);
        w.write_to(p);
    };
    auto write_nemochonk_mtp_gguf = [](const std::filesystem::path& p,
                                        std::string_view name = "mtp.eh_proj.weight") {
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", "nemochonk");
        const std::array<float, 4> dummy{1, 1, 1, 1};
        w.add_f32_tensor(name, {2, 2}, dummy);
        w.emit_tensors(32);
        w.write_to(p);
    };

    const gpu::Facts f4090 = make_4090_facts();

    {
        test::TempDir tmp("nemochonk_wrong_provider");
        const auto model = tmp.child("nemochonk-Q4_K_M.gguf");
        const auto mtp = tmp.child("mtp-Q8_0.gguf");
        write_nemochonk_base_gguf(model);
        const auto det = models::detect_model(model);
        const PlanHardware hw{{test_fixtures::make_gpu_by_vram(24)}, test_fixtures::make_host()};
        Options options{};
        options.model_path = model;
        options.overrides.ctx = parse_ctx_limit("1024");
        options.max_batch_slots = 1;
        for (const auto* decoy : {"mtp.enorm.weight", "blk.99.nextn.eh_proj.weight"}) {
            write_nemochonk_mtp_gguf(mtp, decoy);
            const auto automatic = plan_model_memory(options, det, hw);
            SEPPIA_TEST_CHECK(automatic.plan.is_feasible && !automatic.has_drafter());
            SEPPIA_TEST_EQ(automatic.footprint.drafter.storage.minimum_bytes, 0u);
            SEPPIA_TEST_CHECK(!plan_runtime_config(automatic, false).drafter_path);
            for (const auto kind : {spec::Kind::mtp, spec::Kind::hybrid}) {
                auto requested = options;
                requested.drafter.weights_path = mtp;
                requested.overrides.drafter = kind;
                SEPPIA_TEST_THROWS((void)plan_model_memory(requested, det, hw), std::invalid_argument);
            }
        }
    }

    {
        test::TempDir tmp("seppia_planned_sidecar");
        const auto model = tmp.child("nemochonk-Q4_K_M.gguf");
        const auto mtp = tmp.child("mtp-Q8_0.gguf");
        write_nemochonk_base_gguf(model);
        write_nemochonk_mtp_gguf(mtp);
        Options options{};
        options.model_path = model;
        options.overrides.ctx = parse_ctx_limit("1024");
        options.max_batch_slots = 1;
        const auto det = models::detect_model(model);
        const PlanHardware hardware{{test_fixtures::make_gpu_by_vram(24)},
                                    test_fixtures::make_host()};
        const auto selected = plan_model_memory(options, det, hardware);
        SEPPIA_TEST_CHECK(selected.plan.is_feasible);
        SEPPIA_TEST_CHECK(selected.has_drafter() && !selected.has_dflash2_path);
        SEPPIA_TEST_EQ(selected.plan.spec_plan.value().kind, spec::Kind::hybrid);
        SEPPIA_TEST_EQ(selected.resolved.options.drafter.weights_path.value(), mtp);
        SEPPIA_TEST_CHECK(!options.drafter.weights_path.has_value());
        const auto replacement = tmp.child("mtp-BF16.gguf");
        write_nemochonk_mtp_gguf(replacement);
        SEPPIA_TEST_EQ(discover_drafter_path(resolve_options(options, f4090, det.config), det,
                                            true, false).value(), replacement);
        const auto cfg = plan_runtime_config(selected, false);
        SEPPIA_TEST_EQ(cfg.drafter_path.value(), mtp);
        SEPPIA_TEST_EQ(validate_runtime_drafter(selected, false, true).kind, spec::Kind::hybrid);
        SEPPIA_TEST_EQ(validate_runtime_drafter(selected, true, true).kind, spec::Kind::hybrid);
        const auto missing = validate_runtime_drafter(selected, true, false);
        SEPPIA_TEST_EQ(missing.kind, spec::Kind::none);
        SEPPIA_TEST_EQ(missing.off_reason, std::string("no shared embeddings"));
        options.overrides.drafter = spec::Kind::mtp;
        const auto forced = plan_model_memory(options, det, hardware);
        SEPPIA_TEST_EQ(validate_runtime_drafter(forced, false, true).kind, spec::Kind::mtp);
        SEPPIA_TEST_THROWS((void)validate_runtime_drafter(forced, false, false), std::runtime_error);
        const auto validation = plan_model_memory(options, det, hardware, false);
        SEPPIA_TEST_CHECK(validation.plan.is_feasible && !validation.has_drafter());
        SEPPIA_TEST_CHECK(!validation.plan.spec_plan);
        SEPPIA_TEST_CHECK(!validation.resolved.options.drafter.weights_path);
        SEPPIA_TEST_CHECK(!plan_runtime_config(validation, false).enable_spec);
        SEPPIA_TEST_CHECK(plan_runtime_config(validation, false, true).enable_spec);
        SEPPIA_TEST_THROWS((void)plan_model_memory(options, det, {}),
                           std::invalid_argument);
    }

    {
        test::TempDir tmp("seppia_issue498_sibling_same_dir");
        const auto model_dir = tmp.child("UD-Q4_K_XL");
        std::filesystem::create_directories(model_dir);
        const auto model_gguf = model_dir / "NemoChonk-Nano-UD-Q4_K_XL-00001-of-00002.gguf";
        const auto mtp_gguf = model_dir / "mtp-Q8_0.gguf";
        const auto junk_mtp = model_dir / "mtp-BF16.gguf";
        const auto wrong_arch_mtp = model_dir / "mtp-F16.gguf";
        const auto unrelated_gguf = tmp.child("other-model.gguf");
        const auto mmproj_gguf = model_dir / "mmproj-BF16.gguf";
        write_nemochonk_base_gguf(model_gguf);
        test::write_text_file(junk_mtp, "not a gguf");
        {
            test::GgufWriter w;
            w.header(1, 1);
            w.kv_str("general.architecture", "llama");
            const std::vector<float> dummy(4, 1.0f);
            w.add_f32_tensor("blk.0.attn_q.weight", {4}, dummy);
            w.emit_tensors(32);
            w.write_to(wrong_arch_mtp);
        }
        write_nemochonk_base_gguf(unrelated_gguf);
        write_nemochonk_base_gguf(mmproj_gguf);
        write_nemochonk_mtp_gguf(mtp_gguf);

        const models::DetectedModel det = models::detect_model(model_gguf);
        SEPPIA_TEST_CHECK(det.family == models::ArchFamily::nemochonk);
        SEPPIA_TEST_CHECK(!det.config.has_mtp);

        const models::DetectedModel det_dir = models::detect_model(model_dir);
        SEPPIA_TEST_CHECK(det_dir.family == models::ArchFamily::nemochonk);

        write_nemochonk_base_gguf(model_dir / "sibling-other.gguf");

        Options opt_auto{};
        opt_auto.model_path = model_gguf;
        const ResolvedOptions res_auto = resolve_options(opt_auto, f4090, det.config);
        const models::FootprintProbeInput pin =
            make_footprint_probe_input(res_auto, det, true);
        SEPPIA_TEST_CHECK(pin.drafter_path.has_value());
        SEPPIA_TEST_CHECK(pin.weight_policy == res_auto.weight_policy);
        SEPPIA_TEST_EQ(pin.dense_repack, opt_auto.overrides.dense_repack);
        SEPPIA_TEST_EQ(std::filesystem::weakly_canonical(*pin.drafter_path),
                       std::filesystem::weakly_canonical(mtp_gguf));

        spec::Settings ds = res_auto.options.drafter;
        ds.weights_path = pin.drafter_path;
        const DrafterResolution dres = resolve_drafter(res_auto, det, ds, false, false, true);
        SEPPIA_TEST_EQ(dres.kind, spec::Kind::hybrid);
        SEPPIA_TEST_CHECK(dres.off_reason.empty());

        Options opt_none = opt_auto;
        opt_none.overrides.drafter = spec::Kind::none;
        const ResolvedOptions res_none = resolve_options(opt_none, f4090, det.config);
        const models::FootprintProbeInput pin_none =
            make_footprint_probe_input(res_none, det, true);
        SEPPIA_TEST_CHECK(!pin_none.drafter_path.has_value());
        const DrafterResolution dres_none =
            resolve_drafter(res_none, det, res_none.options.drafter, false, false, true);
        SEPPIA_TEST_EQ(dres_none.kind, spec::Kind::none);
        SEPPIA_TEST_CHECK(dres_none.off_reason.empty());

        Options opt_explicit_path = opt_auto;
        const auto ext_mtp = tmp.child("custom-sidecar.gguf");
        write_nemochonk_mtp_gguf(ext_mtp);
        opt_explicit_path.drafter.weights_path = ext_mtp;
        const ResolvedOptions res_exp = resolve_options(opt_explicit_path, f4090, det.config);
        const auto found_exp = discover_drafter_path(res_exp, det, true, false);
        SEPPIA_TEST_CHECK(found_exp.has_value());
        SEPPIA_TEST_EQ(*found_exp, ext_mtp);
        const DrafterResolution dres_exp =
            resolve_drafter(res_exp, det, res_exp.options.drafter, false, false, true);
        SEPPIA_TEST_EQ(dres_exp.kind, spec::Kind::hybrid);
        SEPPIA_TEST_CHECK(dres_exp.off_reason.empty());
    }

    {
        test::TempDir tmp("seppia_issue498_sibling_parent_dir");
        const auto shard_dir = tmp.child("UD-Q4_K_XL");
        std::filesystem::create_directories(shard_dir);
        const auto model_gguf = shard_dir / "NemoChonk-Nano-UD-Q4_K_XL-00001-of-00002.gguf";
        const auto mtp_q8 = tmp.child("mtp-Q8_0.gguf");
        const auto mtp_bf16 = tmp.child("mtp-BF16.gguf");
        write_nemochonk_base_gguf(model_gguf);
        write_nemochonk_mtp_gguf(mtp_q8);

        const models::DetectedModel det = models::detect_model(model_gguf);
        Options opt{};
        opt.model_path = model_gguf;
        const ResolvedOptions res = resolve_options(opt, f4090, det.config);
        const auto found_q8 = discover_drafter_path(res, det, true, false);
        SEPPIA_TEST_CHECK(found_q8.has_value());
        SEPPIA_TEST_EQ(std::filesystem::weakly_canonical(*found_q8),
                       std::filesystem::weakly_canonical(mtp_q8));

        write_nemochonk_mtp_gguf(mtp_bf16);
        const auto found_bf16 = discover_drafter_path(res, det, true, false);
        SEPPIA_TEST_CHECK(found_bf16.has_value());
        SEPPIA_TEST_EQ(std::filesystem::weakly_canonical(*found_bf16),
                       std::filesystem::weakly_canonical(mtp_bf16));

        const auto found_embedded = discover_drafter_path(res, det, true, true);
        SEPPIA_TEST_CHECK(!found_embedded.has_value());

        const auto found_from_dir = models::discover_sidecar_drafter(det.family, shard_dir);
        SEPPIA_TEST_CHECK(found_from_dir.has_value());
        SEPPIA_TEST_EQ(std::filesystem::weakly_canonical(*found_from_dir),
                       std::filesystem::weakly_canonical(mtp_bf16));
    }

    {
        test::TempDir tmp("seppia_issue498_no_sibling");
        const auto isolated = tmp.child("isolated");
        std::filesystem::create_directories(isolated);
        const auto model_gguf = isolated / "NemoChonk-Nano.gguf";
        const auto bogus_path = isolated / "not-a-drafter.gguf";
        write_nemochonk_base_gguf(model_gguf);
        test::write_text_file(bogus_path, "invalid");

        const models::DetectedModel det = models::detect_model(model_gguf);
        Options opt{};
        opt.model_path = model_gguf;
        const ResolvedOptions res = resolve_options(opt, f4090, det.config);
        SEPPIA_TEST_CHECK(!discover_drafter_path(res, det, true, false).has_value());

        const DrafterResolution no_found =
            resolve_drafter(res, det, res.options.drafter, false, false, true, false);
        SEPPIA_TEST_EQ(no_found.kind, spec::Kind::none);
        SEPPIA_TEST_EQ(no_found.off_reason, std::string("no drafter found"));

        const DrafterResolution no_vram =
            resolve_drafter(res, det, res.options.drafter, false, false, true, true);
        SEPPIA_TEST_EQ(no_vram.kind, spec::Kind::none);
        SEPPIA_TEST_EQ(no_vram.off_reason, std::string("insufficient VRAM"));

        spec::Settings bogus_ds = res.options.drafter;
        bogus_ds.weights_path = bogus_path;
        const DrafterResolution unsupported =
            resolve_drafter(res, det, bogus_ds, false, false, true, false);
        SEPPIA_TEST_EQ(unsupported.kind, spec::Kind::none);
        SEPPIA_TEST_EQ(unsupported.off_reason, std::string("unsupported drafter"));

        Options opt_prof_none = opt;
        opt_prof_none.preset = mem::Preset::none;
        const ResolvedOptions res_prof_none = resolve_options(opt_prof_none, f4090, det.config);
        const DrafterResolution prof_none = resolve_drafter(
            res_prof_none, det, res_prof_none.options.drafter, false, false, true, false);
        SEPPIA_TEST_EQ(prof_none.kind, spec::Kind::none);
        SEPPIA_TEST_EQ(prof_none.off_reason, std::string("profile none"));
    }

    {
        for (const models::Family& fam : models::families()) {
            models::DetectedModel det{};
            det.family = fam.id;
            det.arch_name = std::string(fam.name);
            det.config = fam.default_config != nullptr ? fam.default_config() : ModelConfig{};
            Options opt{};
            const ResolvedOptions res = resolve_options(opt, f4090, det.config);

            const DrafterResolution with_mtp =
                resolve_drafter(res, det, res.options.drafter, false, true, true, false);
            if (fam.caps.default_drafter != spec::Kind::none) {
                SEPPIA_TEST_EQ(with_mtp.kind, fam.caps.default_drafter);
                SEPPIA_TEST_CHECK(with_mtp.off_reason.empty());
            } else {
                SEPPIA_TEST_EQ(with_mtp.kind, spec::Kind::none);
                SEPPIA_TEST_EQ(with_mtp.off_reason, std::string("no drafter found"));
            }

            const DrafterResolution without_mtp =
                resolve_drafter(res, det, res.options.drafter, false, false, true, false);
            if (fam.caps.default_drafter != spec::Kind::none &&
                !fam.caps.default_drafter_requires_mtp) {
                SEPPIA_TEST_EQ(without_mtp.kind, fam.caps.default_drafter);
                SEPPIA_TEST_CHECK(without_mtp.off_reason.empty());
            } else {
                SEPPIA_TEST_EQ(without_mtp.kind, spec::Kind::none);
                SEPPIA_TEST_EQ(without_mtp.off_reason, std::string("no drafter found"));
            }

            const DrafterResolution with_dflash =
                resolve_drafter(res, det, res.options.drafter, true, false, true, false);
            SEPPIA_TEST_EQ(with_dflash.kind, spec::Kind::hybrid);
            SEPPIA_TEST_CHECK(with_dflash.off_reason.empty());

            const DrafterResolution vram_drop =
                resolve_drafter(res, det, res.options.drafter, true, true, true, true);
            SEPPIA_TEST_EQ(vram_drop.kind, spec::Kind::none);
            SEPPIA_TEST_EQ(vram_drop.off_reason, std::string("insufficient VRAM"));

            const DrafterResolution no_embed =
                resolve_drafter(res, det, res.options.drafter, true, true, false, false);
            SEPPIA_TEST_EQ(no_embed.kind, spec::Kind::none);
            SEPPIA_TEST_EQ(no_embed.off_reason, std::string("no shared embeddings"));

            Options opt_off = opt;
            opt_off.overrides.drafter = spec::Kind::none;
            const ResolvedOptions res_off = resolve_options(opt_off, f4090, det.config);
            const DrafterResolution user_off =
                resolve_drafter(res_off, det, res_off.options.drafter, true, true, true, false);
            SEPPIA_TEST_EQ(user_off.kind, spec::Kind::none);
            SEPPIA_TEST_CHECK(user_off.off_reason.empty());

            Options opt_df = opt;
            opt_df.overrides.drafter = spec::Kind::dflash2;
            const ResolvedOptions res_df = resolve_options(opt_df, f4090, det.config);

            spec::Settings df_suf = res_df.options.drafter;
            df_suf.has_dflash2_suffix = true;
            const DrafterResolution exp_df_hybrid =
                resolve_drafter(res_df, det, df_suf, true, false, true, false);
            SEPPIA_TEST_EQ(exp_df_hybrid.kind, spec::Kind::hybrid);
            SEPPIA_TEST_CHECK(exp_df_hybrid.off_reason.empty());

            spec::Settings df_no_suf = res_df.options.drafter;
            df_no_suf.has_dflash2_suffix = false;
            const DrafterResolution exp_df_plain =
                resolve_drafter(res_df, det, df_no_suf, true, false, true, false);
            SEPPIA_TEST_EQ(exp_df_plain.kind, spec::Kind::dflash2);
            SEPPIA_TEST_CHECK(exp_df_plain.off_reason.empty());

            const DrafterResolution exp_df_no_path =
                resolve_drafter(res_df, det, df_suf, false, false, true, false);
            SEPPIA_TEST_EQ(exp_df_no_path.kind, spec::Kind::dflash2);
            SEPPIA_TEST_CHECK(exp_df_no_path.off_reason.empty());
        }
    }
}

void test_cli_mutual_exclusion_help_parity() {
    auto check_pair_in_help = [](const cli::ArgParser& ap, std::string_view a, std::string_view b) {
        const auto ca = ap.conflicts_with(a);
        const auto cb = ap.conflicts_with(b);
        SEPPIA_TEST_CHECK(std::find(ca.begin(), ca.end(), b) != ca.end());
        SEPPIA_TEST_CHECK(std::find(cb.begin(), cb.end(), a) != cb.end());
        const std::string help_all = ap.help(true);
        SEPPIA_TEST_CHECK(help_all.find("mutually exclusive with " + std::string(b)) !=
                              std::string::npos ||
                          help_all.find(", " + std::string(b)) != std::string::npos);
        SEPPIA_TEST_CHECK(help_all.find("mutually exclusive with " + std::string(a)) !=
                              std::string::npos ||
                          help_all.find(", " + std::string(a)) != std::string::npos);
    };

    {
        cli::EngineFlags flags{};
        cli::ArgParser ap("seppia", "test");
        cli::add_engine_flags(ap, flags);
        check_pair_in_help(ap, "--moe-host-budget", "--moe-host-mb");
        check_pair_in_help(ap, "--vram-reserve", "--vram-reserve-mib");
        check_pair_in_help(ap, "--plan-reclaim", "--plan-reclaim-mib");
        check_pair_in_help(ap, "--drafter", "--spec");

        const std::vector<std::vector<const char*>> bad_combos = {
            {"seppia", "m", "--moe-host-budget", "4G", "--moe-host-mb", "4096"},
            {"seppia", "m", "--vram-reserve", "512M", "--vram-reserve-mib", "512"},
            {"seppia", "m", "--plan-reclaim", "0:512M", "--plan-reclaim-mib", "0:512"},
            {"seppia", "m", "--drafter", "mtp", "--spec"},
        };
        for (const auto& combo : bad_combos) {
            cli::EngineFlags f_try{};
            cli::ArgParser ap_try("seppia", "test");
            cli::add_engine_flags(ap_try, f_try);
            SEPPIA_TEST_THROWS(parse_argv_with(ap_try, combo), cli::ArgError);
        }
    }

    {
        cli::ServeFlags sflags{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, sflags);
        check_pair_in_help(ap, "--listen", "--host");
        check_pair_in_help(ap, "--listen", "--port");
        check_pair_in_help(ap, "--api-key", "--api-key-file");
        check_pair_in_help(ap, "--admin-api-key", "--admin-api-key-file");

        const std::vector<std::vector<const char*>> bad_serve_combos = {
            {"seppia", "m", "--listen", "127.0.0.1:8080", "--host", "127.0.0.1"},
            {"seppia", "m", "--listen", "127.0.0.1:8080", "--port", "8080"},
            {"seppia", "m", "--api-key", "secret", "--api-key-file", "/tmp/k"},
            {"seppia", "m", "--admin-api-key", "secret", "--admin-api-key-file", "/tmp/k"},
        };
        for (const auto& combo : bad_serve_combos) {
            cli::ServeFlags sf_try{};
            cli::ArgParser ap_try("seppia serve", "test");
            cli::add_flags(ap_try, sf_try);
            SEPPIA_TEST_THROWS(parse_argv_with(ap_try, combo), cli::ArgError);
        }
    }
}

void test_dense_native_policy_resolution() {
    const gpu::Facts f4060ti = make_gpu("NVIDIA GeForce RTX 4060 Ti", 8, 9, 34, 16, true);
    const std::vector<std::pair<gpu::Facts, weights::QuantFormat>> gpus = {
        {make_3090_facts(), weights::QuantFormat::int8},
        {make_4090_facts(), weights::QuantFormat::int8},
        {f4060ti, weights::QuantFormat::int8},
        {make_5090_facts(), weights::QuantFormat::fp8},
    };

    const Options opt_auto = parse_engine_args({"seppia", "model"});
    const Options opt_native = parse_engine_args({"seppia", "model", "--quant", "dense=native"});
    const Options opt_int8_then_native =
        parse_engine_args({"seppia", "model", "--quant", "dense=int8", "--quant", "dense=native"});
    const Options opt_native_then_int8 =
        parse_engine_args({"seppia", "model", "--quant", "dense=native", "--quant", "dense=int8"});

    for (const auto& [facts, auto_dense] : gpus) {
        const ResolvedOptions r_auto = resolve_options(opt_auto, facts);
        SEPPIA_TEST_CHECK(r_auto.profile.precision.dense == auto_dense);

        const ResolvedOptions r_native = resolve_options(opt_native, facts);
        SEPPIA_TEST_CHECK(r_native.profile.precision.dense == weights::QuantFormat::bf16);
        SEPPIA_TEST_CHECK(make_plan_request(r_native, false).dense_repack ==
                          mem::DenseRepackMode::native);

        const weights::Policy wp = weights::resolve(r_native.profile.precision.dense, false, {},
                                                    ModelConfig::inkling2_mini());
        SEPPIA_TEST_CHECK(wp.embed == weights::QuantFormat::bf16);
        SEPPIA_TEST_CHECK(wp.head == weights::QuantFormat::bf16);
        for (std::size_t i = 0; i < wp.wproj.size(); ++i) {
            SEPPIA_TEST_CHECK(wp.wproj[i] == weights::QuantFormat::bf16);
            SEPPIA_TEST_CHECK(wp.wo[i] == weights::QuantFormat::bf16);
        }

        const ResolvedOptions r_override_back = resolve_options(opt_int8_then_native, facts);
        SEPPIA_TEST_CHECK(r_override_back.profile.precision.dense == weights::QuantFormat::bf16);
        SEPPIA_TEST_CHECK(make_plan_request(r_override_back, false).dense_repack ==
                          mem::DenseRepackMode::native);

        const ResolvedOptions r_override_int8 = resolve_options(opt_native_then_int8, facts);
        SEPPIA_TEST_CHECK(r_override_int8.profile.precision.dense == weights::QuantFormat::int8);
        SEPPIA_TEST_CHECK(make_plan_request(r_override_int8, false).dense_repack ==
                          mem::DenseRepackMode::native);
    }

    {
        struct EnvGuard {
            const char* name;
            std::optional<std::string> prev;
            EnvGuard(const char* n, const char* val) : name(n) {
                if (const char* cur = std::getenv(n)) prev = cur;
                os::set_env(n, val);
            }
            ~EnvGuard() {
                if (prev.has_value()) os::set_env(name, prev->c_str());
                else os::unset_env(name);
            }
        };
        {
            EnvGuard g("SEPPIA_DENSE", "native");
            const Options opt = options_from_env();
            SEPPIA_TEST_CHECK(!opt.overrides.dense.has_value() &&
                              opt.overrides.dense_repack == mem::DenseRepackMode::native);
            SEPPIA_TEST_CHECK(resolve_options(opt, f4060ti).profile.precision.dense ==
                              weights::QuantFormat::bf16);
        }
        {
            EnvGuard g("SEPPIA_QUANT", "dense=native");
            const Options opt = options_from_env();
            SEPPIA_TEST_CHECK(!opt.overrides.dense.has_value() &&
                              opt.overrides.dense_repack == mem::DenseRepackMode::native);
            SEPPIA_TEST_CHECK(resolve_options(opt, f4060ti).profile.precision.dense ==
                              weights::QuantFormat::bf16);
        }
    }
}

std::vector<spec::Placement> measure_fixture_drafter(const spec::dflash2::PlacementInput& in) {
    using weights::QuantFormat;
    const std::size_t base_mib = in.format == QuantFormat::bf16 ? 384u :
                                 in.format == QuantFormat::int8 ? 192u : 96u;
    const int ring = std::min(in.full_ring_cap, in.max_ctx_tokens);
    const auto slot = static_cast<std::size_t>(ring) * 2u * 2u * 64u * 4u;
    const auto bytes = base_mib * test_fixtures::k_mib + 2u * slot;
    const bool host = in.host_codebooks.value_or(false);
    return {{.format = in.format,
             .codebook_format = in.format,
             .host_codebooks = host,
             .embed_on_host = in.embed_on_host,
             .full_ring_cap = in.full_ring_cap,
             .device_bytes = bytes,
             .load_peak_bytes = bytes + test_fixtures::k_mib,
             .pinned_host_bytes = host ? test_fixtures::k_mib : 0u,
             .neural_slot_bytes = slot,
             .max_neural_slots = 1,
             .source_id = static_cast<uint64_t>(in.max_tokens) +
                          static_cast<uint64_t>(in.vocab_override) * 32u}};
}

std::vector<spec::Placement> measure_compact_drafter(const spec::dflash2::PlacementInput& in) {
    auto choices = measure_fixture_drafter(in);
    auto& compact = choices.front();
    compact.compact_tier = 1;
    compact.device_bytes += test_fixtures::k_mib;
    compact.load_peak_bytes += test_fixtures::k_mib;
    return choices;
}

void write_drafter_config(const std::filesystem::path& dir, const ModelConfig& model) {
    nlohmann::json config = {
        {"architectures", {"DFlash2DraftModel"}},
        {"hidden_size", model.hidden},
        {"intermediate_size", 2 * model.hidden},
        {"num_hidden_layers", 2},
        {"num_attention_heads", 4},
        {"num_key_value_heads", 2},
        {"head_dim", 64},
        {"vocab_size", model.vocab_size},
        {"num_target_layers", model.num_layers},
        {"dflash_config", {{"block_size", 8}, {"mask_token_id", 1}, {"selector_rank", 128},
                            {"selector_top_k", 16}, {"target_layer_ids", {0, 1}}}},
    };
    test::write_text_file(dir / "config.json", config.dump());
}

void test_nvfp4_snapshot() {
    using weights::Storage;
    test::TempDir tmp("seppia_nvfp4_snapshot");
    Options opts{};
    opts.model_path = tmp.child("checkpoint/scaled.safetensors");
    std::filesystem::create_directories(opts.model_path.parent_path());
    opts.overrides.ctx = parse_ctx_limit("1024");
    const std::string stem = "model.layers.0.self_attn.o_proj.";
    const std::vector<std::byte> codes(128u * 96u / 2u);
    const std::vector<std::byte> scales(128u * 96u / 16u);
    const float one = 1.0f;
    const auto scalar = std::as_bytes(std::span{&one, 1u});
    const std::vector<weights::safetensors::WriteTensor> tensors{
        {stem + "weight", Storage::u8, {128, 48}, codes},
        {stem + "weight_scale", Storage::fp8_e4m3, {128, 6}, scales},
        {stem + "weight_scale_2", Storage::f32, {}, scalar},
        {stem + "input_scale", Storage::f32, {}, scalar}};
    weights::safetensors::write_file(opts.model_path, tensors);
    PlanHardware hw{{test_fixtures::make_gpu_by_vram(96)}, test_fixtures::make_host()};
    for (const auto id : {models::ArchFamily::qwen4, models::ArchFamily::qwen35}) {
        const auto* family = models::find_family(id);
        const models::DetectedModel detected{.family = id, .config = family->default_config()};
        for (const bool ready : {false, true}) {
            hw.devices.front().supports_nvfp4_gemm = ready;
            const auto planned = plan_model_memory(opts, detected, hw, false);
            SEPPIA_TEST_EQ(planned.footprint.static_dense_bytes,
                           codes.size() + scales.size() + (ready ? 1024u : 0u));
        }
    }
}

void test_planned_drafter_runtime_contract() {
    test::TempDir tmp("seppia_planned_dflash");
    const auto dir = tmp.child("config.json").parent_path();
    PlanHardware hw{{test_fixtures::make_gpu_by_vram(96)}, test_fixtures::make_host(), true,
                    measure_fixture_drafter};
    int limited_families = 0;
    int repacked_heads = 0;
    for (const auto& family : models::families()) {
        if (!family.caps.has_runtime) continue;
        SEPPIA_TEST_CHECK(family.default_config != nullptr);
        models::DetectedModel detected{};
        detected.family = family.id;
        detected.config = family.default_config();
        detected.config.has_mtp = true;
        write_drafter_config(dir, detected.config);
        {
            auto capped = detected;
            capped.config.max_position_embeddings = 877;
            Options automatic{};
            automatic.drafter.weights_path = dir;
            automatic.overrides.ctx = parse_ctx_limit("auto:8192");
            automatic.max_batch_slots = 1;
            const auto planned = plan_model_memory(automatic, capped, hw);
            SEPPIA_TEST_CHECK(planned.plan.is_feasible);
            if (planned.footprint.max_position_embeddings == 877) {
                ++limited_families;
                SEPPIA_TEST_EQ(planned.plan.pool.kv.ctx_tokens, 877);
                SEPPIA_TEST_EQ(planned.plan.drafter_placement.value().neural_slot_bytes, 877u * 1024u);
            }
            if (planned.footprint.lm_head_q6_bytes > 0) {
                ++repacked_heads;
                auto q6 = hw;
                q6.measure_drafter = [](const spec::dflash2::PlacementInput& in) {
                    SEPPIA_TEST_EQ(in.unembed.format, weights::QuantFormat::q6_k);
                    SEPPIA_TEST_EQ(in.unembed.layout, weights::DenseLayout::row_major);
                    SEPPIA_TEST_EQ(in.unembed.rows, in.target_vocab);
                    SEPPIA_TEST_EQ(in.unembed.group_elems, 0);
                    SEPPIA_TEST_EQ(in.unembed.exl3_bits, 0);
                    SEPPIA_TEST_EQ(in.unembed.exl3_codebook, 0);
                    return measure_fixture_drafter(in);
                };
                Options repack = automatic;
                repack.weight_overrides.head = weights::QuantFormat::q6_k;
                const auto choice = plan_model_memory(repack, capped, q6);
                SEPPIA_TEST_CHECK(choice.plan.is_feasible && choice.plan.lm_head_q6);
            }
            automatic.kv_pool_tokens = 333;
            const auto explicit_pool = plan_model_memory(automatic, capped, hw);
            SEPPIA_TEST_CHECK(explicit_pool.plan.is_feasible);
            SEPPIA_TEST_EQ(explicit_pool.plan.pool.kv.ctx_tokens, 333);
            SEPPIA_TEST_EQ(explicit_pool.plan.drafter_placement.value().neural_slot_bytes,
                           333u * 1024u);
        }
        for (const bool vmm : {false, true}) {
            hw.vmm_supported = vmm;
            Options opts{};
            opts.overrides.ctx = parse_ctx_limit("1024");
            opts.kv_grow = true;
            opts.max_batch_slots = 1;
            const auto planned = plan_model_memory(opts, detected, hw);
            SEPPIA_TEST_CHECK(planned.plan.is_feasible);
            const auto kind = family.caps.default_drafter;
            SEPPIA_TEST_EQ(planned.plan.spec_plan.value().kind, kind);
            SEPPIA_TEST_EQ(validate_runtime_drafter(planned, true, true).kind, kind);
            const auto missing = validate_runtime_drafter(planned, false, true);
            SEPPIA_TEST_EQ(missing.kind, spec::Kind::none);
            SEPPIA_TEST_EQ(!missing.off_reason.empty(), kind != spec::Kind::none);
            for (const auto fixed : {spec::Kind::none, spec::Kind::suffix, spec::Kind::mtp}) {
                opts.overrides.drafter = fixed;
                const auto chosen = plan_model_memory(opts, detected, hw);
                SEPPIA_TEST_EQ(chosen.plan.spec_plan.value().kind, fixed);
                if (fixed == spec::Kind::mtp) {
                    SEPPIA_TEST_THROWS((void)validate_runtime_drafter(chosen, false, true),
                                       std::runtime_error);
                } else {
                    SEPPIA_TEST_EQ(validate_runtime_drafter(chosen, false, false).kind, fixed);
                }
            }
            opts.overrides.drafter.reset();
            opts.drafter.weights_path = dir;
            for (const auto fmt : {weights::QuantFormat::bf16, weights::QuantFormat::int8,
                                   weights::QuantFormat::int4}) {
                opts.overrides.draft = fmt;
                for (int tokens = 1; tokens <= 16; ++tokens) {
                    opts.drafter.max_tokens = tokens;
                    opts.drafter.max_tokens_explicit = true;
                    opts.drafter.has_dflash2_suffix = tokens % 2 == 0;
                    const auto selected = plan_model_memory(opts, detected, hw);
                    SEPPIA_TEST_CHECK(selected.plan.is_feasible && selected.has_dflash2_path);
                    SEPPIA_TEST_CHECK(!selected.drafter_measurement_deferred);
                    const auto cfg = plan_runtime_config(selected, false);
                    const auto& spec = cfg.memory_plan.spec_plan.value();
                    const auto& settings = selected.resolved.options.drafter;
                    const auto expected = opts.drafter.has_dflash2_suffix ? spec::Kind::hybrid
                                                                        : spec::Kind::dflash2;
                    SEPPIA_TEST_EQ(spec.kind, expected);
                    SEPPIA_TEST_EQ(cfg.profile.drafter, expected);
                    SEPPIA_TEST_EQ(validate_runtime_drafter(selected, false, true).kind, expected);
                    SEPPIA_TEST_CHECK(!spec.is_auto && cfg.enable_spec);
                    SEPPIA_TEST_EQ(spec.drafter_format, fmt);
                    SEPPIA_TEST_EQ(spec.max_verify_nodes,
                                   std::min(tokens + 1, family.caps.max_verify_nodes));
                    SEPPIA_TEST_EQ(spec.initial_mtp_depth, 0);
                    SEPPIA_TEST_EQ(settings.weight_format, spec.drafter_format);
                    SEPPIA_TEST_EQ(settings.placement, cfg.memory_plan.drafter_placement);
                    SEPPIA_TEST_EQ(settings.placement.value().format, fmt);
                    SEPPIA_TEST_EQ(settings.placement->source_id, static_cast<uint64_t>(tokens));
                    SEPPIA_TEST_EQ(cfg.profile.precision.draft.value(), fmt);
                    SEPPIA_TEST_CHECK(settings.weight_format_explicit);
                    SEPPIA_TEST_EQ(settings.max_verify_nodes, spec.max_verify_nodes);
                    SEPPIA_TEST_EQ(settings.initial_mtp_depth, spec.initial_mtp_depth);
                    SEPPIA_TEST_EQ(cfg.drafter_path, opts.drafter.weights_path);
                    SEPPIA_TEST_EQ(cfg.facts.vram_bytes, hw.devices.front().total_vram_bytes);
                    SEPPIA_TEST_EQ(cfg.model.hidden, detected.config.hidden);
                    SEPPIA_TEST_EQ(cfg.kv_grow, vmm && selected.footprint.supports_kv_grow());
                    if (!cfg.kv_grow) {
                        SEPPIA_TEST_EQ(cfg.memory_plan.pool.kv.initial_mapped_pages,
                                       cfg.memory_plan.pool.kv.reserved_pages);
                    }
                    SEPPIA_TEST_EQ(cfg.profile.precision.kv, selected.plan.resolved_kv_format);
                    SEPPIA_TEST_EQ(cfg.profile.is_embed_host, selected.plan.is_embed_host);
                    SEPPIA_TEST_EQ(cfg.profile.vision_mode, selected.plan.vision_mode);
                    SEPPIA_TEST_EQ(cfg.max_ctx_tokens, selected.plan.pool.kv.ctx_tokens);
                    const auto json = nlohmann::json::parse(mem::format_plan(selected.plan, true));
                    const auto& preview = json.at("layout_v1");
                    SEPPIA_TEST_EQ(preview.at("stage"), "preview");
                    SEPPIA_TEST_EQ(preview.at("generation"), 0);
                    SEPPIA_TEST_EQ(preview.at("snapshot_id"), hw.snapshot_id());
                    SEPPIA_TEST_EQ(preview.at("shape").at("ctx_tokens"), cfg.max_ctx_tokens);
                    SEPPIA_TEST_EQ(preview.at("shape").at("mapped_pages"),
                                   cfg.memory_plan.pool.kv.initial_mapped_pages);
                    SEPPIA_TEST_EQ(preview.at("shape").at("prefill_chunk_tokens"),
                                   cfg.profile.prefill_chunk_tokens);
                    const auto& printed = json.at("spec");
                    SEPPIA_TEST_EQ(printed.at("kind").get<std::string>(), spec::name_of(expected));
                    SEPPIA_TEST_EQ(printed.at("drafter_format").get<std::string>(),
                                   weights::name_of(fmt));
                    SEPPIA_TEST_EQ(printed.at("max_verify_nodes"), settings.max_verify_nodes);
                    SEPPIA_TEST_EQ(printed.at("summary"), spec.label);
                }
            }
        }
    }
    SEPPIA_TEST_CHECK(limited_families > 0 && repacked_heads > 0);
}

void test_embedded_drafter_discovery() {
    test::TempDir tmp("seppia_hidden_mtp");
    const auto* family = models::find_family(models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(family && family->default_config);
    models::DetectedModel detected{.family = family->id, .config = family->default_config()};
    const auto prefix = "blk." + std::to_string(detected.config.num_layers) + ".nextn.";
    const auto corpus = tmp.child("suffix.txt");
    test::write_text_file(corpus, "one two three four one two four\n");
    const PlanHardware hw{{test_fixtures::make_gpu_by_vram(24)}, test_fixtures::make_host()};
    for (unsigned mask = 0; mask < 16; ++mask) {
        detected.config.has_mtp = (mask & 8u) != 0;
        detected.config.num_nextn_predict_layers = detected.config.has_mtp ? 1 : 0;
        const bool embedded = (mask & 3u) == 3u;
        const auto count = static_cast<std::size_t>(std::popcount(mask & 7u));
        Options opts{};
        opts.model_path = tmp.child("model.gguf");
        opts.overrides.ctx = parse_ctx_limit("auto:8192");
        opts.max_batch_slots = 1;
        test::GgufWriter w;
        w.header(count + 1, 1);
        w.kv_str("general.architecture", "qwen35");
        const std::array<float, 4> values{1, 1, 1, 1};
        w.add_f32_tensor("output_norm.weight", {4}, values);
        if (mask & 1u) w.add_f32_tensor(prefix + "eh_proj.weight", {2, 2}, values);
        if (mask & 2u) w.add_f32_tensor(prefix + "enorm.weight", {4}, values);
        if (mask & 4u) w.add_f32_tensor("mtp.enorm.weight", {4}, values);
        w.emit_tensors(32);
        w.write_to(opts.model_path);
        const auto automatic = plan_model_memory(opts, detected, hw);
        auto off = opts;
        off.overrides.drafter = spec::Kind::none;
        const auto disabled = plan_model_memory(off, detected, hw);
        SEPPIA_TEST_CHECK(automatic.plan.is_feasible && disabled.plan.is_feasible);
        SEPPIA_TEST_EQ(automatic.has_drafter(), embedded);
        if (!embedded) {
            SEPPIA_TEST_EQ(automatic.footprint.drafter.storage.minimum_bytes, 0u);
        } else if (!detected.config.has_mtp) {
            SEPPIA_TEST_EQ(automatic.footprint.drafter.storage.minimum_bytes, 256u * count);
        } else {
            SEPPIA_TEST_CHECK(automatic.footprint.drafter.storage.minimum_bytes > 256u * count);
        }
        SEPPIA_TEST_EQ(disabled.footprint.drafter.storage.minimum_bytes, 0u);
        for (const bool with_suffix : {false, true}) {
            auto requested = opts;
            if (with_suffix) requested.drafter.suffix_corpus_path = corpus;
            requested.overrides.drafter = spec::Kind::dspark;
            SEPPIA_TEST_THROWS((void)plan_model_memory(requested, detected, hw), std::invalid_argument);
            requested.overrides.drafter = spec::Kind::mtp;
            if (embedded) {
                const auto selected = plan_model_memory(requested, detected, hw);
                SEPPIA_TEST_EQ(selected.resolved.profile.drafter,
                               with_suffix ? spec::Kind::hybrid : spec::Kind::mtp);
            } else {
                SEPPIA_TEST_THROWS((void)plan_model_memory(requested, detected, hw), std::invalid_argument);
            }
        }
        if (embedded) {
            SEPPIA_TEST_CHECK(automatic.footprint.drafter.storage.minimum_bytes > 0);
        } else {
            SEPPIA_TEST_EQ(automatic.plan.cards.front().scratch_and_graph_bytes,
                           disabled.plan.cards.front().scratch_and_graph_bytes);
            SEPPIA_TEST_EQ(automatic.plan.pool.kv.ctx_tokens, disabled.plan.pool.kv.ctx_tokens);
            opts.overrides.draft = weights::QuantFormat::int8;
            SEPPIA_TEST_THROWS((void)plan_model_memory(opts, detected, hw), std::invalid_argument);
        }
    }
}

void test_drafter_candidate_boundaries() {
    using weights::QuantFormat;
    test::TempDir tmp("seppia_candidate_caps");
    const auto dir = tmp.child("config.json").parent_path();
    const auto* family = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(family && family->default_config);
    const models::DetectedModel detected{.family = family->id, .config = family->default_config()};
    write_drafter_config(dir, detected.config);
    const PlanHardware hw{{test_fixtures::make_gpu_by_vram(24)}, test_fixtures::make_host(), true,
                          measure_fixture_drafter};
    Options opts{};
    opts.max_batch_slots = 1;
    opts.kv_grow = false;
    opts.overrides.dense = QuantFormat::bf16;
    opts.overrides.is_embed_host = false;
    opts.overrides.ctx = parse_ctx_limit("1024");
    opts.drafter.weights_path = dir;
    const auto plan = [&](const Options& options) {
        return plan_model_memory(options, detected, hw);
    };
    const auto minimum_budget = [&](Options options, std::size_t high) {
        std::size_t low = 1;
        while (low < high) {
            options.vram_budget_bytes = low + (high - low) / 2;
            if (plan(options).plan.is_feasible) high = options.vram_budget_bytes;
            else low = options.vram_budget_bytes + 1;
        }
        return low;
    };
    constexpr std::array formats{QuantFormat::bf16, QuantFormat::int8, QuantFormat::int4};
    for (const bool host : {false, true}) {
        opts.drafter.host_codebooks = host;
        std::size_t previous = hw.devices.front().cuda_free_bytes;
        for (std::size_t i = 0; i < formats.size(); ++i) {
            opts.overrides.draft = formats[i];
            const auto low = minimum_budget(opts, previous);
            SEPPIA_TEST_CHECK(low > 1 && low < previous);
            previous = low;
            for (std::size_t cap : {low - 1, low, low + 1}) {
                opts.vram_budget_bytes = cap;
                const auto forced = plan(opts);
                SEPPIA_TEST_EQ(forced.plan.is_feasible, cap >= low);
                SEPPIA_TEST_CHECK(!forced.drafter_dropped_for_vram);
                if (cap == low) {
                    Options auto_ctx = opts;
                    auto_ctx.overrides.ctx = parse_ctx_limit("auto:4096");
                    const auto fitted = plan(auto_ctx);
                    SEPPIA_TEST_CHECK(fitted.plan.is_feasible);
                    SEPPIA_TEST_EQ(fitted.plan.pool.kv.ctx_tokens, 1024);
                    SEPPIA_TEST_EQ(fitted.plan.drafter_placement, forced.plan.drafter_placement);
                    auto_ctx.kv_pool_floor_tokens = 16;
                    PlanHardware tiered = hw;
                    tiered.measure_drafter = measure_compact_drafter;
                    const auto shorter = plan_model_memory(auto_ctx, detected, tiered);
                    SEPPIA_TEST_CHECK(shorter.plan.is_feasible);
                    SEPPIA_TEST_CHECK(shorter.plan.pool.kv.ctx_tokens < 1024);
                    tiered.measure_drafter = [](const spec::dflash2::PlacementInput& in) {
                        auto choices = measure_compact_drafter(in);
                        choices.push_back(measure_fixture_drafter(in).front());
                        return choices;
                    };
                    const auto best = plan_model_memory(auto_ctx, detected, tiered);
                    SEPPIA_TEST_EQ(best.plan.pool.kv.ctx_tokens, 1024);
                    SEPPIA_TEST_EQ(best.plan.drafter_placement, forced.plan.drafter_placement);
                    auto_ctx.vram_budget_bytes += test_fixtures::k_mib;
                    auto_ctx.overrides.ctx = parse_ctx_limit("auto:1024");
                    const auto tie = plan_model_memory(auto_ctx, detected, tiered);
                    SEPPIA_TEST_EQ(tie.plan.pool.kv.ctx_tokens, 1024);
                    SEPPIA_TEST_EQ(tie.plan.drafter_placement.value().compact_tier, 1);
                }
                Options automatic = opts;
                automatic.overrides.draft.reset();
                const auto selected = plan(automatic);
                const std::size_t expected = i + (cap < low);
                SEPPIA_TEST_EQ(selected.plan.is_feasible, expected < formats.size());
                SEPPIA_TEST_CHECK(!selected.drafter_dropped_for_vram);
                if (expected == formats.size()) continue;
                const auto& placement = selected.plan.drafter_placement.value();
                SEPPIA_TEST_EQ(placement.format, formats[expected]);
                SEPPIA_TEST_EQ(placement.host_codebooks, host);
                SEPPIA_TEST_EQ(selected.reduced_draft_format, expected != 0);
                SEPPIA_TEST_EQ(selected.plan.spec_plan->drafter_format, placement.format);
                SEPPIA_TEST_EQ(selected.resolved.options.drafter.placement.value(), placement);
            }
        }
    }

    opts.vram_budget_bytes = 0;
    opts.overrides.draft.reset();
    opts.drafter.host_codebooks.reset();
    for (const int first : {16, 1008, 4080}) {
        for (int tokens = first; tokens < first + 33; ++tokens) {
            Options fixed = opts;
            fixed.overrides.draft = QuantFormat::int8;
            fixed.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, tokens};
            fixed.vram_budget_bytes = minimum_budget(fixed, hw.devices.front().cuda_free_bytes);
            const auto exact = plan(fixed);
            SEPPIA_TEST_CHECK(exact.plan.is_feasible);
            const auto& placement = exact.plan.drafter_placement.value();
            const auto rows = static_cast<std::size_t>(std::min(4096, tokens));
            SEPPIA_TEST_EQ(placement.neural_slot_bytes, rows * 1024u);
            SEPPIA_TEST_EQ(placement.device_bytes, 192u * test_fixtures::k_mib + rows * 2048u);
            fixed.overrides.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, tokens + 1};
            const auto fitted = plan(fixed);
            SEPPIA_TEST_CHECK(fitted.plan.is_feasible);
            const bool same_page = tokens % 16 != 0;
            const int expected = tokens + static_cast<int>(tokens >= 4096 && same_page);
            SEPPIA_TEST_EQ(fitted.plan.pool.kv.ctx_tokens, expected);
            SEPPIA_TEST_EQ(fitted.plan.drafter_placement.value(), placement);
        }
    }
    {
        test::ScopedEnv env("SEPPIA_DFLASH2_VOCAB", "127");
        const auto frozen = options_from_env(opts);
        SEPPIA_TEST_EQ(frozen.drafter.vocab_override, 127);
        test::ScopedEnv changed("SEPPIA_DFLASH2_VOCAB", "4096");
        const auto selected = plan(frozen);
        SEPPIA_TEST_EQ(selected.plan.drafter_placement.value().source_id, uint64_t{127 * 32});
        const auto probe = make_footprint_probe_input(selected.resolved, detected, true);
        SEPPIA_TEST_EQ(probe.drafter_vocab_override, 127);
    }
    {
        Options custom = opts;
        custom.drafter.max_tokens = 3;
        const auto selected = plan(custom);
        SEPPIA_TEST_EQ(selected.plan.drafter_placement.value().source_id, uint64_t{3});
        SEPPIA_TEST_EQ(selected.plan.spec_plan.value().max_verify_nodes, 4);
        SEPPIA_TEST_CHECK(!selected.plan.spec_plan->is_auto);
    }
    {
        Options forced = opts;
        forced.drafter.host_codebooks = false;
        std::size_t lo = 1;
        std::size_t hi = test_fixtures::k_gib;
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            PlanHardware probe_hw = hw;
            probe_hw.host.has_pin_limit_override = true;
            probe_hw.host.pin_limit_bytes = mid;
            if (plan_model_memory(forced, detected, probe_hw).plan.is_feasible) hi = mid;
            else lo = mid + 1;
        }
        PlanHardware tight = hw;
        tight.host.has_pin_limit_override = true;
        tight.host.pin_limit_bytes = lo;
        forced.drafter.host_codebooks = true;
        const auto rejected = plan_model_memory(forced, detected, tight);
        SEPPIA_TEST_CHECK(!rejected.plan.is_feasible && !rejected.drafter_dropped_for_vram);
        forced.drafter.host_codebooks = false;
        const auto gpu_only = plan_model_memory(forced, detected, tight);
        SEPPIA_TEST_CHECK(gpu_only.plan.is_feasible);
        SEPPIA_TEST_CHECK(!gpu_only.plan.drafter_placement.value().host_codebooks);
    }
    {
        PlanHardware drift = hw;
        drift.measure_drafter = [](const spec::dflash2::PlacementInput& in) {
            auto choices = measure_fixture_drafter(in);
            choices.front().format = QuantFormat::int4;
            return choices;
        };
        SEPPIA_TEST_THROWS((void)plan_model_memory(opts, detected, drift), std::logic_error);
    }
    PlanHardware no_provider = hw;
    no_provider.measure_drafter = nullptr;
    const auto deferred = plan_model_memory(opts, detected, no_provider);
    SEPPIA_TEST_CHECK(deferred.drafter_measurement_deferred);
    SEPPIA_TEST_CHECK(!deferred.plan.drafter_placement);
    SEPPIA_TEST_THROWS((void)plan_runtime_config(deferred, false), std::runtime_error);
    PlanHardware unavailable = hw;
    unavailable.measure_drafter = [](const spec::dflash2::PlacementInput&) {
        return std::vector<spec::Placement>{};
    };
    const auto rejected = plan_model_memory(opts, detected, unavailable);
    SEPPIA_TEST_CHECK(!rejected.plan.is_feasible && !rejected.drafter_dropped_for_vram);
    SEPPIA_TEST_CHECK(rejected.plan.reject_reason.find("unsupported") != std::string::npos);
    {
        const auto model = tmp.child("model.gguf");
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", "qwen4");
        w.add_f32_tensor("output_norm.weight", {4}, std::vector<float>(4, 1.0f));
        w.emit_tensors(32);
        w.write_to(model);
        const auto path = tmp.child("dflash2");
        std::filesystem::create_directories(path);
        write_drafter_config(path, detected.config);
        Options automatic = opts;
        automatic.model_path = model;
        automatic.drafter.weights_path.reset();
        const auto discovered = plan(automatic);
        SEPPIA_TEST_CHECK(discovered.has_dflash2_path && !discovered.drafter_required);
        const auto unsupported = plan_model_memory(automatic, detected, unavailable);
        SEPPIA_TEST_CHECK(unsupported.plan.is_feasible && !unsupported.has_drafter());
        SEPPIA_TEST_CHECK(!unsupported.drafter_dropped_for_vram);
        SEPPIA_TEST_EQ(unsupported.plan.spec_plan.value().label,
                       std::string("off (unsupported drafter layout)"));
        for (const auto& force : std::array<void (*)(Options&), 9>{
                 [](Options& o) { o.overrides.drafter = spec::Kind::dflash2; },
                 [](Options& o) { o.overrides.draft = QuantFormat::int4; },
                 [](Options& o) { o.drafter.weight_format_explicit = true; },
                 [](Options& o) { o.drafter.host_codebooks = false; },
                 [](Options& o) { o.drafter.max_tokens_explicit = true; },
                 [](Options& o) { o.drafter.min_confidence_explicit = true; },
                 [](Options& o) { o.drafter.tree_mode = spec::TreeMode::off; },
                 [](Options& o) { o.drafter.tree_nodes = 4; },
                 [](Options& o) { o.drafter.vocab_override = 1024; },
             }) {
            Options required = automatic;
            force(required);
            const auto result = plan_model_memory(required, detected, unavailable);
            SEPPIA_TEST_CHECK(result.drafter_required && !result.plan.is_feasible);
            SEPPIA_TEST_CHECK(!result.drafter_dropped_for_vram);
        }
    }
    test::write_text_file(dir / "config.json", R"({"architectures":["DFlash2DraftModel"]})");
    SEPPIA_TEST_THROWS((void)plan(opts), std::exception);
}

void test_runtime_vram_floor() {
    for (std::size_t budget : {0u, 1024u}) {
        for (const auto& reserve : std::array<std::optional<std::size_t>, 3>{std::nullopt, 0, 256}) {
            PlannedMemory selected{};
            selected.resolved.options.vram_budget_bytes = budget;
            selected.resolved.options.vram_reserve_bytes = reserve;
            if (budget || reserve) {
                SEPPIA_TEST_THROWS((void)plan_runtime_config(selected, false), std::invalid_argument);
            }
            for (std::size_t floor : {0u, 1u, 256u, 2048u}) {
                selected.plan.cards = {{.vram_floor_bytes = floor}};
                const auto cfg = plan_runtime_config(selected, false);
                SEPPIA_TEST_EQ(cfg.vram_floor_bytes, floor);
                SEPPIA_TEST_EQ(cfg.required_vram_floor().has_value(), budget > 0 || reserve.has_value());
                if (budget || reserve) SEPPIA_TEST_EQ(cfg.required_vram_floor().value(), floor);
            }
        }
    }
}

void test_build_runtime_config_ple_io_propagation() {
    const gpu::Facts f4090 = make_4090_facts();
    Options opt{};
    opt.ple_io = PleIoPreference::auto_pick;
    const ResolvedOptions res = resolve_options(opt, f4090);

    for (PleIoPreference resolved_io :
         {PleIoPreference::ram, PleIoPreference::mmap, PleIoPreference::direct}) {
        mem::MemoryPlan plan{};
        plan.resolved_ple_io = resolved_io;
        const models::RuntimeConfig cfg = plan_runtime_config(
            {.plan = plan, .resolved = res, .facts = f4090, .vmm_supported = true}, true);
        SEPPIA_TEST_EQ(cfg.ple_io, resolved_io);
    }

    for (PleIoPreference opt_io : {PleIoPreference::auto_pick, PleIoPreference::ram,
                                   PleIoPreference::mmap, PleIoPreference::direct}) {
        Options o{};
        o.ple_io = opt_io;
        const ResolvedOptions r = resolve_options(o, f4090);
        mem::MemoryPlan plan{};
        plan.resolved_ple_io = PleIoPreference::auto_pick;
        const models::RuntimeConfig cfg = plan_runtime_config(
            {.plan = plan, .resolved = r, .facts = f4090, .vmm_supported = true}, true);
        SEPPIA_TEST_EQ(cfg.ple_io, opt_io);
    }
}


void test_kv_resident_cli_and_options() {
    {
        const Options o = parse_engine_args({"seppia", "--kv-resident", "auto"});
        SEPPIA_TEST_CHECK(o.kv_resident_mode == gpu::KvResidentMode::auto_pick);
        SEPPIA_TEST_EQ(o.kv_resident_tokens, 0);
        validate_options(o);
    }
    {
        const Options o = parse_engine_args({"seppia", "--kv-resident", "off"});
        SEPPIA_TEST_CHECK(o.kv_resident_mode == gpu::KvResidentMode::off);
        SEPPIA_TEST_EQ(o.kv_resident_tokens, 0);
        validate_options(o);
    }
    {
        const Options o = parse_engine_args({"seppia", "--kv-resident", "32768"});
        SEPPIA_TEST_CHECK(o.kv_resident_mode == gpu::KvResidentMode::fixed);
        SEPPIA_TEST_EQ(o.kv_resident_tokens, 32768);
        validate_options(o);
    }
    for (const char* bad : {"0", "-1", "abc", ""}) {
        gpu::KvResidentMode mode = gpu::KvResidentMode::auto_pick;
        int tokens = 0;
        SEPPIA_TEST_THROWS(parse_kv_resident("--kv-resident", bad, mode, tokens),
                           std::invalid_argument);
    }
    SEPPIA_TEST_THROWS(
        (void)parse_engine_args({"seppia", "--kv-resident", "32768", "--quant", "kv=seal4"}),
        std::invalid_argument);
    {
        Options o = parse_engine_args({"seppia", "--kv-resident", "32768"});
        const ResolvedOptions r = resolve_options(o, make_4090_facts());
        const mem::PlanRequest req = make_plan_request(r, false);
        SEPPIA_TEST_CHECK(req.kv_resident_mode == gpu::KvResidentMode::fixed);
        SEPPIA_TEST_EQ(req.kv_resident_tokens, 32768);
    }
}

void test_safetensors_drafter_diagnostics() {
    test::TempDir tmp("seppia_issue637_safetensors_drafter");
    const auto* family = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(family && family->default_config);
    const models::DetectedModel detected{.family = family->id, .config = family->default_config()};
    const PlanHardware hw{{test_fixtures::make_gpu_by_vram(24)}, test_fixtures::make_host(), true,
                          measure_fixture_drafter};

    const auto write_dummy_safetensors = [](const std::filesystem::path& path) {
        const std::array<float, 4> vals{1.0f, 2.0f, 3.0f, 4.0f};
        const weights::safetensors::WriteTensor tensor{
            .name = "fc.weight",
            .storage = weights::Storage::f32,
            .shape = {2, 2},
            .data = std::as_bytes(std::span<const float>(vals)),
        };
        const StringMap<std::string> meta{{"format", "pt"}};
        weights::safetensors::write_file(path, std::span<const weights::safetensors::WriteTensor>(&tensor, 1), meta);
    };

    const auto model = tmp.child("Qwen4-35B-A3B.gguf");
    {
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", "qwen4");
        w.add_f32_tensor("output_norm.weight", {4}, std::vector<float>(4, 1.0f));
        w.emit_tensors(32);
        w.write_to(model);
    }

    auto make_base_opts = [&](const std::filesystem::path& drafter_path) {
        Options opts{};
        opts.model_path = model;
        opts.max_batch_slots = 1;
        opts.kv_grow = false;
        opts.overrides.ctx = parse_ctx_limit("1024");
        opts.drafter.weights_path = drafter_path;
        return opts;
    };

    const auto expect_error_contains = [&](const Options& opts,
                                           std::initializer_list<std::string_view> needles) {
        bool threw = false;
        try {
            (void)plan_model_memory(opts, detected, hw);
        } catch (const std::invalid_argument& e) {
            threw = true;
            const std::string_view msg = e.what();
            for (const std::string_view needle : needles) {
                if (msg.find(needle) == std::string_view::npos) {
                    throw std::runtime_error("unexpected error '" + std::string(msg) +
                                             "': missing '" + std::string(needle) + "'");
                }
            }
        }
        SEPPIA_TEST_CHECK(threw);
    };

    {
        const auto valid_dir = tmp.child("valid_renamed");
        std::filesystem::create_directories(valid_dir);
        write_drafter_config(valid_dir, detected.config);
        const auto renamed = valid_dir / "Qwen4-35B-A3B-Dflash2.safetensors";
        write_dummy_safetensors(renamed);
        SEPPIA_TEST_CHECK(spec::dflash2::is_dflash2_checkpoint(renamed));
        const auto meta = weights::checkpoint::try_read_meta(renamed);
        SEPPIA_TEST_CHECK(meta.has_value());
        const auto resolved = std::visit([](const auto& m) { return m.path; }, *meta);
        SEPPIA_TEST_CHECK(resolved == valid_dir);
        const weights::checkpoint::Bundle bundle(resolved);
        SEPPIA_TEST_CHECK(bundle.find("fc.weight") != nullptr);
        for (const auto mode : {spec::Kind::hybrid, spec::Kind::dflash2}) {
            Options opts = make_base_opts(renamed);
            opts.overrides.drafter = mode;
            const auto planned = plan_model_memory(opts, detected, hw);
            SEPPIA_TEST_CHECK(planned.plan.is_feasible && planned.has_dflash2_path &&
                              planned.has_drafter());
        }
    }

    {
        const auto missing_dir = tmp.child("missing_config");
        std::filesystem::create_directories(missing_dir);
        const auto standalone = missing_dir / "Qwen4-35B-A3B-Dflash2.safetensors";
        const auto upper = missing_dir / "Qwen4-35B-A3B-Dflash2.SAFETENSORS";
        write_dummy_safetensors(standalone);
        write_dummy_safetensors(upper);
        SEPPIA_TEST_CHECK(!spec::dflash2::is_dflash2_checkpoint(standalone));
        SEPPIA_TEST_CHECK(!weights::checkpoint::try_read_meta(standalone).has_value());
        for (const std::optional<spec::Kind> mode :
             {std::optional<spec::Kind>{spec::Kind::hybrid},
              std::optional<spec::Kind>{spec::Kind::dflash2}, std::optional<spec::Kind>{}}) {
            Options opts = make_base_opts(standalone);
            opts.overrides.drafter = mode;
            expect_error_contains(opts, {"sibling config.json", ".gguf"});
        }
        Options upper_opts = make_base_opts(upper);
        upper_opts.overrides.drafter = spec::Kind::hybrid;
        expect_error_contains(upper_opts, {"sibling config.json", ".gguf"});
    }

    {
        const auto non_dflash_dir = tmp.child("non_dflash_config");
        std::filesystem::create_directories(non_dflash_dir);
        test::write_text_file(
            non_dflash_dir / "config.json",
            R"({"architectures":["Qwen4MoeForCausalLM"],"hidden_size":2048})");
        const auto st = non_dflash_dir / "Qwen4-35B-A3B-Dflash2.safetensors";
        write_dummy_safetensors(st);
        SEPPIA_TEST_CHECK(!spec::dflash2::is_dflash2_checkpoint(st));
        for (const std::optional<spec::Kind> mode :
             {std::optional<spec::Kind>{spec::Kind::hybrid},
              std::optional<spec::Kind>{spec::Kind::dflash2}, std::optional<spec::Kind>{}}) {
            Options opts = make_base_opts(st);
            opts.overrides.drafter = mode;
            expect_error_contains(opts, {"not a DFlash2 config", "config.json", ".gguf"});
        }
    }
}

void test_resolve_options_vram_budget_prefill_chunk() {
    gpu::Facts f5090 = test_fixtures::make_gpu_by_vram(32).facts;
    gpu::Facts fpro6000 = test_fixtures::make_gpu_by_vram(96).facts;
    for (const gpu::Facts& facts : {f5090, fpro6000}) {
        Options opts{};
        const ResolvedOptions unbudgeted = resolve_options(opts, facts);
        SEPPIA_TEST_EQ(unbudgeted.profile.prefill_chunk_tokens, 8192);

        opts.vram_budget_bytes = std::size_t{20} << 30;
        const ResolvedOptions budgeted = resolve_options(opts, facts);
        SEPPIA_TEST_EQ(budgeted.profile.prefill_chunk_tokens, 2048);

        opts.overrides.prefill_chunk_tokens = 4096;
        const ResolvedOptions explicit_chunk = resolve_options(opts, facts);
        SEPPIA_TEST_EQ(explicit_chunk.profile.prefill_chunk_tokens, 4096);
    }
}

void test_place_dflash2_embed_on_host_matrix_and_resize_loop() {
    test::TempDir tmp("seppia_726_place_dflash2_embed_host");
    const auto draft_dir = tmp.child("dflash2");
    std::filesystem::create_directories(draft_dir);
    const models::Family* mg_fam = models::find_family(models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(mg_fam != nullptr && mg_fam->default_config != nullptr);
    ModelConfig model = mg_fam->default_config();
    model.num_layers = 4;
    model.hidden = 256;
    model.q_heads = 4;
    model.kv_heads = 2;
    model.head_dim = 64;
    model.inter_size = 512;
    model.vocab_size = 1024;
    write_drafter_config(draft_dir, model);

    models::DetectedModel detected{};
    detected.family = models::ArchFamily::muse_glimmer;
    detected.arch_name = "muse_glimmer";
    detected.config = model;

    static thread_local std::vector<bool>* g_seen_embed_modes = nullptr;
    auto make_hw = [](std::size_t vram_gib, spec::dflash2::MeasurePlacementsFn measure_fn) {
        return PlanHardware{
            .devices = {test_fixtures::make_dev_gib(0, vram_gib, vram_gib - 1, false, false, true)},
            .host = test_fixtures::make_host(64, 48, false),
            .vmm_supported = true,
            .measure_drafter = measure_fn,
        };
    };

    const auto record_measure = [](const spec::dflash2::PlacementInput& in) {
        if (g_seen_embed_modes != nullptr) g_seen_embed_modes->push_back(in.embed_on_host);
        auto choices = measure_fixture_drafter(in);
        if (in.embed_on_host) {
            choices.front().device_bytes += 2 * test_fixtures::k_mib;
            choices.front().load_peak_bytes += 2 * test_fixtures::k_mib;
            choices.front().pinned_host_bytes += 4 * test_fixtures::k_mib;
        }
        return choices;
    };

    Options base{};
    base.overrides.drafter = spec::Kind::dflash2;
    base.drafter.weights_path = draft_dir;
    base.drafter.weight_format = weights::QuantFormat::bf16;
    base.drafter.weight_format_explicit = true;
    base.overrides.ctx = parse_ctx_limit("512");
    base.use_cuda_graphs = false;

    std::vector<bool> seen;
    g_seen_embed_modes = &seen;
    const core::ScopeExit reset_seen_embed_modes(
        []() noexcept { g_seen_embed_modes = nullptr; });

    {
        seen.clear();
        const auto planned = plan_model_memory(base, detected, make_hw(24, record_measure));
        SEPPIA_TEST_CHECK(planned.plan.is_feasible && planned.plan.drafter_placement.has_value());
        SEPPIA_TEST_EQ(seen.size(), std::size_t{2});
        SEPPIA_TEST_EQ(seen[0], false);
        SEPPIA_TEST_EQ(seen[1], true);
        SEPPIA_TEST_EQ(planned.plan.drafter_placement->embed_on_host, planned.plan.is_embed_host);
    }

    {
        seen.clear();
        Options host_only = base;
        host_only.overrides.is_embed_host = true;
        const auto planned = plan_model_memory(host_only, detected, make_hw(24, record_measure));
        SEPPIA_TEST_CHECK(planned.plan.is_feasible && planned.plan.drafter_placement.has_value());
        SEPPIA_TEST_EQ(seen.size(), std::size_t{1});
        SEPPIA_TEST_EQ(seen[0], true);
        SEPPIA_TEST_CHECK(planned.plan.is_embed_host);
        SEPPIA_TEST_CHECK(planned.plan.drafter_placement->embed_on_host);
    }

    {
        seen.clear();
        Options gpu_only = base;
        gpu_only.overrides.is_embed_host = false;
        const auto planned = plan_model_memory(gpu_only, detected, make_hw(24, record_measure));
        SEPPIA_TEST_CHECK(planned.plan.is_feasible && planned.plan.drafter_placement.has_value());
        SEPPIA_TEST_EQ(seen.size(), std::size_t{1});
        SEPPIA_TEST_EQ(seen[0], false);
        SEPPIA_TEST_CHECK(!planned.plan.is_embed_host);
        SEPPIA_TEST_CHECK(!planned.plan.drafter_placement->embed_on_host);
    }

    {
        seen.clear();
        models::DetectedModel deepseek_det{};
        deepseek_det.family = models::ArchFamily::deepseek;
        deepseek_det.arch_name = "deepseek";
        deepseek_det.config = model;
        const auto planned = plan_model_memory(base, deepseek_det, make_hw(24, record_measure));
        SEPPIA_TEST_EQ(seen.size(), std::size_t{1});
        SEPPIA_TEST_EQ(seen[0], false);
        SEPPIA_TEST_CHECK(planned.plan.is_feasible);
    }

    {
        Options auto_resize = base;
        auto_resize.overrides.ctx = parse_ctx_limit("auto:4096");
        auto_resize.overrides.is_embed_host = true;
        auto_resize.kv_pool_floor_tokens = 16;
        auto_resize.vram_budget_bytes = 900 * test_fixtures::k_mib;
        const auto planned = plan_model_memory(auto_resize, detected, make_hw(24, record_measure));
        SEPPIA_TEST_CHECK(planned.plan.is_feasible && planned.plan.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(planned.plan.is_embed_host);
        SEPPIA_TEST_CHECK(planned.plan.drafter_placement->embed_on_host);
    }

    {
        Options fallback_opts = base;
        fallback_opts.drafter.weight_format_explicit = false;
        fallback_opts.overrides.is_embed_host = true;
        fallback_opts.vram_budget_bytes = 720 * test_fixtures::k_mib;
        const auto planned =
            plan_model_memory(fallback_opts, detected, make_hw(24, record_measure));
        SEPPIA_TEST_CHECK(planned.plan.is_feasible && planned.plan.drafter_placement.has_value());
        SEPPIA_TEST_EQ(planned.plan.drafter_placement->format, weights::QuantFormat::int8);
        SEPPIA_TEST_CHECK(planned.plan.drafter_placement->embed_on_host);
    }

    {
        auto legacy_mock = [](const spec::dflash2::PlacementInput& in) {
            auto choices = measure_fixture_drafter(in);
            choices.front().embed_on_host = false;
            return choices;
        };
        Options host_only = base;
        host_only.overrides.is_embed_host = true;
        const auto planned = plan_model_memory(host_only, detected, make_hw(24, legacy_mock));
        SEPPIA_TEST_CHECK(planned.plan.is_feasible && planned.plan.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(planned.plan.is_embed_host);
    }
}

}  // namespace

int main() {
    return seppia::test::run("engine_options", [] {
        test_ctx_and_budget_parsers();
        test_env_parsing();
        test_validation_and_resolve();
        test_cli_quant_flags();
        test_arg_parser();
        test_warm_prefix();
        test_vram_budget_and_moe_host();
        test_doctor_build_info();
        test_doctor_report_and_format();
        test_perf_state_and_graph_stats();
        test_cli_flag_fixes_and_subcommands();
        test_control_vector_cli_and_env();
        test_ple_io_and_cache_cli_and_env();
        test_extra_weights_and_verify_pack_cli();
        test_serve_cli_flags_and_listen_parse();
        test_r3_batching_cli_flags();
        test_tela_cli_ux_and_safety();
        test_models_preset();
        test_auto_batch_kv_budget_and_elastic_spec_parity();
        test_zdr_kv_disk_conflict_rejected();
        test_v26_all_env_vars_models_config_and_peer_gpus();
        test_sidecar_mtp_auto_discovery_and_off_reasons();
        test_cli_mutual_exclusion_help_parity();
        test_dense_native_policy_resolution();
        test_nvfp4_snapshot();
        test_planned_drafter_runtime_contract();
        test_embedded_drafter_discovery();
        test_drafter_candidate_boundaries();
        test_runtime_vram_floor();
        test_build_runtime_config_ple_io_propagation();
        test_kv_resident_cli_and_options();
        test_safetensors_drafter_diagnostics();
        test_resolve_options_vram_budget_prefill_chunk();
        test_place_dflash2_embed_on_host_matrix_and_resize_loop();
    });
}
