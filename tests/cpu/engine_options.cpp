#include "cli/args.h"
#include "cli/doctor.h"
#include "cli/opencode.h"
#include "cli/warm.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/options.h"
#include "models/qwen4/placement.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "inkling2_chat_fixture.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

gpu::Facts make_4090_facts() {
    gpu::Facts f{};
    const char* name = "NVIDIA GeForce RTX 4090";
    for (std::size_t i = 0; name[i] != '\0'; ++i) f.name[i] = name[i];
    f.cc_major = 8;
    f.cc_minor = 9;
    f.sms = 128;
    f.vram_bytes = std::size_t{24} << 30;
    f.has_fp8 = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    return f;
}

gpu::Facts make_3090_facts() {
    gpu::Facts f{};
    const char* name = "NVIDIA GeForce RTX 3090";
    for (std::size_t i = 0; name[i] != '\0'; ++i) f.name[i] = name[i];
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.vram_bytes = std::size_t{24} << 30;
    f.has_fp8 = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    return f;
}

gpu::Facts make_5090_facts() {
    gpu::Facts f{};
    const char* name = "NVIDIA GeForce RTX 5090";
    for (std::size_t i = 0; name[i] != '\0'; ++i) f.name[i] = name[i];
    f.cc_major = 12;
    f.cc_minor = 0;
    f.sms = 170;
    f.vram_bytes = std::size_t{32} << 30;
    f.has_fp8 = true;
    f.has_pdl = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = true;
    return f;
}

void test_ctx_and_budget_parsers() {
    const auto a = parse_ctx_limit("auto");
    SEPPIA_TEST_CHECK(a.mode == gpu::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(a.tokens, 512000);

    const auto a2 = parse_ctx_limit("auto:131072");
    SEPPIA_TEST_CHECK(a2.mode == gpu::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(a2.tokens, 131072);

    const auto f = parse_ctx_limit("65536");
    SEPPIA_TEST_CHECK(f.mode == gpu::CtxMode::fixed);
    SEPPIA_TEST_EQ(f.tokens, 65536);

    SEPPIA_TEST_THROWS(parse_ctx_limit("0"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ctx_limit("-16"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ctx_limit("auto:0"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ctx_limit("bogus"), std::invalid_argument);

    tier::Settings t{};
    parse_host_budget("off", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::disabled);
    SEPPIA_TEST_EQ(t.host_budget_bytes, std::size_t{0});

    parse_host_budget("auto", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::auto_size);

    parse_host_budget("16G", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::fixed_bytes);
    SEPPIA_TEST_EQ(t.host_budget_bytes, std::size_t{16} << 30);

    parse_host_budget("0", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::disabled);

    SEPPIA_TEST_THROWS(parse_host_budget("not-a-size", t), std::invalid_argument);
}

void test_env_parsing() {
    test::ScopedEnv e_model("SEPPIA_MODEL", "/tmp/inkling-test");
    test::ScopedEnv e_vision_path("SEPPIA_VISION_PATH", "/tmp/mmproj.gguf");
    test::ScopedEnv e_dev("SEPPIA_DEVICE", "1");
    test::ScopedEnv e_profile("SEPPIA_PROFILE", "4090");
    test::ScopedEnv e_dense("SEPPIA_DENSE", "int8");
    test::ScopedEnv e_kv("SEPPIA_KV", "k8v4");
    test::ScopedEnv e_ctx("SEPPIA_CTX", "auto:262144");
    test::ScopedEnv e_chunk("SEPPIA_PREFILL_CHUNK", "1024");
    test::ScopedEnv e_drafter("SEPPIA_DRAFTER", "dspark");
    test::ScopedEnv e_conf("SEPPIA_MIN_CONFIDENCE", "0.75");
    test::ScopedEnv e_embed("SEPPIA_EMBED_HOST", "true");
    test::ScopedEnv e_vis("SEPPIA_VISION", "false");
    test::ScopedEnv e_steer("SEPPIA_STEER_SCALE", "1.5");
    test::ScopedEnv e_host("SEPPIA_KV_HOST_BUDGET", "8G");
    test::ScopedEnv e_disk_dir("SEPPIA_KV_DISK_DIR", "/tmp/kv-disk");
    test::ScopedEnv e_disk_b("SEPPIA_KV_DISK_BUDGET", "64G");
    test::ScopedEnv e_park("SEPPIA_MIN_PARK_TOKENS", "512");
    test::ScopedEnv e_graphs("SEPPIA_CUDA_GRAPHS", "0");
    test::ScopedEnv e_cb_unset("SEPPIA_DFLASH2_HOST_CODEBOOKS", nullptr);
    test::ScopedEnv e_suf_unset("SEPPIA_DFLASH2_SUFFIX", nullptr);

    const Options opt = options_from_env();
    SEPPIA_TEST_EQ(opt.model_path.string(), std::string("/tmp/inkling-test"));
    SEPPIA_TEST_CHECK(opt.vision_path.has_value());
    SEPPIA_TEST_EQ(opt.vision_path->string(), std::string("/tmp/mmproj.gguf"));
    SEPPIA_TEST_EQ(opt.device_index, 1);
    SEPPIA_TEST_CHECK(opt.preset == gpu::Preset::rtx_4090);
    SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::int8);
    SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::k8v4);
    SEPPIA_TEST_CHECK(opt.overrides.ctx.has_value());
    SEPPIA_TEST_CHECK(opt.overrides.ctx->mode == gpu::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(opt.overrides.ctx->tokens, 262144);
    SEPPIA_TEST_EQ(opt.overrides.prefill_chunk_tokens.value_or(0), 1024);
    SEPPIA_TEST_CHECK(opt.overrides.drafter == draft::Kind::dspark);
    SEPPIA_TEST_NEAR(opt.drafter.min_confidence, 0.75, 1e-6);
    SEPPIA_TEST_CHECK(opt.overrides.is_embed_host == true);
    SEPPIA_TEST_CHECK(opt.overrides.has_vision == false);
    SEPPIA_TEST_NEAR(opt.edit.steer_scale, 1.5, 1e-6);
    SEPPIA_TEST_CHECK(opt.tier.host_mode == tier::HostMode::fixed_bytes);
    SEPPIA_TEST_EQ(opt.tier.host_budget_bytes, std::size_t{8} << 30);
    SEPPIA_TEST_CHECK(opt.tier.disk_dir.has_value());
    SEPPIA_TEST_EQ(opt.tier.disk_dir->string(), std::string("/tmp/kv-disk"));
    SEPPIA_TEST_EQ(opt.tier.disk_budget_bytes.value_or(0), std::size_t{64} << 30);
    SEPPIA_TEST_EQ(opt.tier.min_park_tokens, 512);
    SEPPIA_TEST_CHECK(!opt.use_cuda_graphs);
    SEPPIA_TEST_CHECK(!opt.drafter.host_codebooks.has_value());
    SEPPIA_TEST_CHECK(opt.drafter.has_dflash2_suffix);

    {
        test::ScopedEnv e_cb0("SEPPIA_DFLASH2_HOST_CODEBOOKS", "0");
        const auto cb = options_from_env().drafter.host_codebooks;
        SEPPIA_TEST_CHECK(cb.has_value() && !*cb);
    }
    {
        test::ScopedEnv e_cb1("SEPPIA_DFLASH2_HOST_CODEBOOKS", "1");
        const auto cb = options_from_env().drafter.host_codebooks;
        SEPPIA_TEST_CHECK(cb.has_value() && *cb);
    }
    {
        test::ScopedEnv e_cb_auto("SEPPIA_DFLASH2_HOST_CODEBOOKS", "auto");
        Options base;
        base.drafter.host_codebooks = true;
        SEPPIA_TEST_CHECK(!options_from_env(base).drafter.host_codebooks.has_value());
    }
    {
        test::ScopedEnv e_cb_bad("SEPPIA_DFLASH2_HOST_CODEBOOKS", "bogus");
        SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
    }
    {
        test::ScopedEnv e_suf0("SEPPIA_DFLASH2_SUFFIX", "0");
        SEPPIA_TEST_CHECK(!options_from_env().drafter.has_dflash2_suffix);
    }
    {
        test::ScopedEnv e_suf1("SEPPIA_DFLASH2_SUFFIX", "1");
        SEPPIA_TEST_CHECK(options_from_env().drafter.has_dflash2_suffix);
    }
    {
        test::ScopedEnv e_suf_bad("SEPPIA_DFLASH2_SUFFIX", "bogus");
        SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
    }

    test::ScopedEnv e_bad("SEPPIA_PROFILE", "bogus");
    SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
}

void test_validation_and_resolve() {
    {
        Options bad;
        bad.device_index = -1;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.drafter.min_confidence = 1.5f;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.drafter.max_tokens = 0;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.tier.host_mode = tier::HostMode::fixed_bytes;
        bad.tier.host_budget_bytes = 0;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.edit.steer_scale = std::numeric_limits<float>::quiet_NaN();
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }

    const gpu::Facts f4090 = make_4090_facts();
    const gpu::Facts f3090 = make_3090_facts();
    const gpu::Facts f5090 = make_5090_facts();

    {
        Options none_opt;
        none_opt.preset = gpu::Preset::none;
        const ResolvedOptions res = resolve_options(none_opt, f4090);
        SEPPIA_TEST_CHECK(res.profile.has_vision);
        SEPPIA_TEST_CHECK(res.profile.precision.dense == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::fp8);
    }
    {
        Options none_3090;
        none_3090.preset = gpu::Preset::none;
        none_3090.overrides.has_vision = false;
        const ResolvedOptions res = resolve_options(none_3090, f3090);
        SEPPIA_TEST_CHECK(!res.profile.has_vision);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::int8);
    }
    {
        Options auto_5090;
        auto_5090.preset = gpu::Preset::auto_pick;
        const ResolvedOptions res = resolve_options(auto_5090, f5090);
        SEPPIA_TEST_CHECK(res.profile.has_vision);
        SEPPIA_TEST_CHECK(res.profile.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(res.weight_policy.wproj[0] == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(!res.profile.precision.paths.fp8_fast_accum);

        test::ScopedEnv fa_env("SEPPIA_FP8_FAST_ACCUM", "1");
        const Options env_opts = options_from_env(auto_5090);
        const ResolvedOptions res_fa = resolve_options(env_opts, f5090);
        SEPPIA_TEST_CHECK(res_fa.profile.precision.paths.fp8_fast_accum);
    }
}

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

void test_cli_quant_flags() {
    auto parse_args = [](const std::vector<const char*>& args) { return parse_engine_args(args); };

    {
        const Options opt = parse_args(
            {"seppia", "model", "--quant", "dense=int8", "--quant", "kv=k8v4", "--quant", "vision=fp8"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(opt.overrides.vision == gpu::VisionFormat::fp8);
    }
    {
        const Options opt = parse_args(
            {"seppia", "model", "--quant=dense=bf16,kv=fp8,vision=bf16"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(opt.overrides.vision == gpu::VisionFormat::bf16);
    }
    {
        const Options opt_tq4 = parse_args({"seppia", "model", "--quant", "kv=tq4"});
        SEPPIA_TEST_CHECK(opt_tq4.overrides.kv == kv::Format::tq4);
        const Options opt_tq3 = parse_args({"seppia", "model", "--quant", "kv=tq3"});
        SEPPIA_TEST_CHECK(opt_tq3.overrides.kv == kv::Format::tq3);

        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        const std::string h = ap.help();
        SEPPIA_TEST_CHECK(h.find("tq4") != std::string::npos);
        SEPPIA_TEST_CHECK(h.find("tq3") != std::string::npos);
    }
    {
        const gpu::Facts f3090 = make_3090_facts();
        const gpu::Facts f4090 = make_4090_facts();
        Options o_default = parse_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(resolve_options(o_default, f4090).profile.precision.vision == gpu::VisionFormat::auto_pick);
        SEPPIA_TEST_CHECK(resolve_options(o_default, f3090).profile.precision.vision == gpu::VisionFormat::auto_pick);
        SEPPIA_TEST_CHECK(gpu::pick(f4090, gpu::Preset::auto_pick).precision.vision == gpu::VisionFormat::auto_pick);
        Options o_auto = parse_args({"seppia", "model", "--quant", "vision=auto"});
        SEPPIA_TEST_CHECK(resolve_options(o_auto, f4090).profile.precision.vision == gpu::VisionFormat::auto_pick);
        SEPPIA_TEST_CHECK(resolve_options(o_auto, f3090).profile.precision.vision == gpu::VisionFormat::auto_pick);

        Options o_fp8 = parse_args({"seppia", "model", "--quant", "vision=fp8"});
        SEPPIA_TEST_THROWS((void)resolve_options(o_fp8, f3090), std::invalid_argument);
    }
    {
        const Options opt_mtp = parse_args({"seppia", "model", "--drafter", "mtp"});
        SEPPIA_TEST_CHECK(opt_mtp.overrides.drafter == draft::Kind::mtp);
        validate_options(opt_mtp);
        const Options opt_df = parse_args(
            {"seppia", "model", "--drafter", "dflash2", "--drafter-path", "/tmp/dflash2"});
        SEPPIA_TEST_CHECK(opt_df.overrides.drafter == draft::Kind::dflash2);
        SEPPIA_TEST_CHECK(opt_df.drafter.weights_path == std::filesystem::path("/tmp/dflash2"));
        SEPPIA_TEST_CHECK(!opt_df.drafter.min_confidence_explicit);
        SEPPIA_TEST_CHECK(!opt_df.drafter.max_tokens_explicit);
        SEPPIA_TEST_CHECK(opt_df.drafter.max_tokens == 7);
        const Options opt_d4 = parse_args({"seppia", "model", "--quant", "draft=int4",
                                           "--min-confidence", "0.35", "--draft-tokens", "4"});
        SEPPIA_TEST_CHECK(opt_d4.overrides.draft == weights::DenseFormat::int4);
        SEPPIA_TEST_CHECK(opt_d4.drafter.min_confidence_explicit);
        SEPPIA_TEST_NEAR(opt_d4.drafter.min_confidence, 0.35f, 1e-6);
        SEPPIA_TEST_CHECK(opt_d4.drafter.max_tokens_explicit);
        SEPPIA_TEST_CHECK(opt_d4.drafter.max_tokens == 4);
        validate_options(opt_d4);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--draft-tokens", "0"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--draft-tokens", "17"}),
                           std::invalid_argument);
        const Options opt_mc0 = parse_args({"seppia", "model", "--min-confidence", "0"});
        SEPPIA_TEST_CHECK(opt_mc0.drafter.min_confidence_explicit);
        SEPPIA_TEST_NEAR(opt_mc0.drafter.min_confidence, 0.0f, 1e-6);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--quant", "draft=fp8"}),
                           std::invalid_argument);

        const Options opt_suf = parse_args(
            {"seppia", "model", "--drafter", "suffix", "--suffix-corpus", "/tmp/corpus.bin"});
        SEPPIA_TEST_CHECK(opt_suf.overrides.drafter == draft::Kind::suffix);
        SEPPIA_TEST_CHECK(opt_suf.drafter.suffix_corpus_path == std::filesystem::path("/tmp/corpus.bin"));

        const Options opt_hyb = parse_args({"seppia", "model", "--drafter", "hybrid",
                                            "--suffix-corpus", "/tmp/c2.bin",
                                            "--draft-shortlist", "/tmp/sl.bin"});
        SEPPIA_TEST_CHECK(opt_hyb.overrides.drafter == draft::Kind::hybrid);
        SEPPIA_TEST_CHECK(opt_hyb.drafter.suffix_corpus_path == std::filesystem::path("/tmp/c2.bin"));
        SEPPIA_TEST_CHECK(opt_hyb.drafter.shortlist_path == std::filesystem::path("/tmp/sl.bin"));
    }
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--drafter", "ngram"},
             {"seppia", "model", "--dense", "int8"},
             {"seppia", "model", "--kv", "k8v4"},
             {"seppia", "model", "--quant", "bad=fp8"},
             {"seppia", "model", "--quant", "vision=q4_0"},
             {"seppia", "model", "--quant", "dense"},
         }) {
        SEPPIA_TEST_THROWS((void)parse_args(bad), std::exception);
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
        SEPPIA_TEST_CHECK(common.find("--kv-disk ") != std::string::npos);
        SEPPIA_TEST_CHECK(common.find("--vision") != std::string::npos);
        SEPPIA_TEST_CHECK(common.find("--steer-scale") == std::string::npos);
        SEPPIA_TEST_CHECK(common.find("--no-cuda-graphs") == std::string::npos);
        SEPPIA_TEST_CHECK(common.find("--help-all") != std::string::npos);
        SEPPIA_TEST_CHECK(common.find("advanced options hidden") != std::string::npos);
        SEPPIA_TEST_CHECK(common.find("--mmproj") == std::string::npos);
        for (const char* name : {"--profile", "--prefill-chunk", "--min-confidence", "--draft-tokens",
                                 "--draft-shortlist",
                                 "--ple-path", "--lora", "--layer-policy", "--quant-override-dir", "--ablate",
                                 "--steer", "--steer-scale", "--min-park-tokens", "--qcache-dir",
                                 "--no-qcache", "--no-cuda-graphs"}) {
            SEPPIA_TEST_CHECK(common.find(std::string(name) + " ") == std::string::npos);
            SEPPIA_TEST_CHECK(all.find(name) != std::string::npos);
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
        const std::string typo = error_of({"seppia", "model", "--kv-disk-dri", "/tmp/kv"});
        SEPPIA_TEST_CHECK(typo.find("did you mean --kv-disk-dir") != std::string::npos);
        const std::string near = error_of({"seppia", "model", "--suffix-corpse", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(near.find("did you mean --suffix-corpus") != std::string::npos);
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "--suffix", "/tmp/c.bin"}), cli::ArgError);
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "--drafter-p", "/tmp/d"}), cli::ArgError);
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "-x"}), cli::ArgError);
    }
    {
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision"}).overrides.has_vision == true);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "off"}).overrides.has_vision == false);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--no-vision"}).overrides.has_vision == false);
        SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--vision", "auto"}).overrides.has_vision.has_value());
        const Options vp = parse({"seppia", "model", "--vision", "/m/mmproj-f16.gguf"});
        SEPPIA_TEST_CHECK(vp.vision_path == std::filesystem::path("/m/mmproj-f16.gguf"));
        const Options legacy = parse({"seppia", "model", "--vision-path", "/m/side"});
        SEPPIA_TEST_CHECK(legacy.vision_path == std::filesystem::path("/m/side"));
        const Options mm = parse({"seppia", "model", "--mmproj=/m/mmproj.gguf"});
        SEPPIA_TEST_CHECK(mm.vision_path == std::filesystem::path("/m/mmproj.gguf"));
        const Options bare_then_model = parse({"seppia", "--vision", "model"});
        SEPPIA_TEST_CHECK(bare_then_model.overrides.has_vision == true);
        SEPPIA_TEST_CHECK(bare_then_model.model_path == std::filesystem::path("model"));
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
        SEPPIA_TEST_CHECK(legacy.tier.disk_dir == std::filesystem::path("/tmp/kv"));
        SEPPIA_TEST_CHECK(legacy.tier.disk_budget_bytes == tier::k_default_disk_budget_bytes);
        const Options sized = parse({"seppia", "model", "--kv-disk", "/tmp/kv", "--kv-disk-budget", "2gb"});
        SEPPIA_TEST_CHECK(sized.tier.disk_budget_bytes == (std::size_t{2} << 30));
        os::set_env("SEPPIA_KV_DISK_DIR", "/tmp/seppia-kv-env");
        const Options autod = parse({"seppia", "model", "--kv-disk", "auto"});
        SEPPIA_TEST_CHECK(autod.tier.disk_dir == std::filesystem::path("/tmp/seppia-kv-env"));
        const Options off = parse({"seppia", "model", "--kv-disk", "off"});
        SEPPIA_TEST_CHECK(!off.tier.disk_dir.has_value());
        os::unset_env("SEPPIA_KV_DISK_DIR");
        SEPPIA_TEST_CHECK(cli::default_kv_disk_dir().filename() == "kv");
    }
    {
        const Options lo = parse({"seppia", "model", "--lora", "/tmp/a.gguf", "--lora",
                                  "D:\\l\\b.gguf:0.5", "--lora", "C:\\l\\c.gguf", "--lora",
                                  "/tmp/peft_dir:-0.25"});
        SEPPIA_TEST_EQ(lo.loras.size(), std::size_t{4});
        SEPPIA_TEST_CHECK(lo.loras[0].first == std::filesystem::path("/tmp/a.gguf"));
        SEPPIA_TEST_NEAR(lo.loras[0].second, 1.0f, 1e-6f);
        SEPPIA_TEST_CHECK(lo.loras[1].first == std::filesystem::path("D:\\l\\b.gguf"));
        SEPPIA_TEST_NEAR(lo.loras[1].second, 0.5f, 1e-6f);
        SEPPIA_TEST_CHECK(lo.loras[2].first == std::filesystem::path("C:\\l\\c.gguf"));
        SEPPIA_TEST_NEAR(lo.loras[2].second, 1.0f, 1e-6f);
        SEPPIA_TEST_CHECK(lo.loras[3].first == std::filesystem::path("/tmp/peft_dir"));
        SEPPIA_TEST_NEAR(lo.loras[3].second, -0.25f, 1e-6f);
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "--lora", "/tmp/a.gguf:nan"}),
                           std::invalid_argument);
    }
    {
        SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--drafter", "auto"}).overrides.drafter.has_value());
        const std::string trap = error_of({"seppia", "model", "--drafter", "none", "--suffix-corpus", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(trap.find("--suffix-corpus needs a drafter") != std::string::npos);
        const Options df = parse({"seppia", "model", "--drafter", "dflash2", "--suffix-corpus", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(df.overrides.drafter == draft::Kind::dflash2);
        SEPPIA_TEST_CHECK(df.drafter.suffix_corpus_path == std::filesystem::path("/tmp/c.bin"));
    }
    {
        std::string out;
        cli::ArgParser ap("seppia suffix-build", "test");
        ap.option("--out", "PATH", "output", &out, {}, true);
        ap.alias("-o", "--out");
        parse_argv_with(ap, {"seppia", "-o", "/tmp/out.bin"});
        SEPPIA_TEST_CHECK(out == "/tmp/out.bin");
        SEPPIA_TEST_CHECK(ap.given("--out"));
    }
}

text::ChatFormat make_byte_format() {
    return test::make_inkling2_chat_format(
        "{%- if tools -%}[tools]{{ tools | tojson }}[/tools]{%- endif -%}"
        "{%- for m in messages -%}[{{ m.role }}]{{ m.content }}[/]{%- endfor -%}");
}

void test_warm_prefix() {
    const text::ChatFormat fmt = make_byte_format();
    using Json = cli::warm::Json;

    const cli::warm::Plan build = cli::warm::preset("opencode");
    const cli::warm::Plan plan = cli::warm::preset("opencode-plan");
    SEPPIA_TEST_CHECK(build.tools.size() == 12);
    SEPPIA_TEST_CHECK(plan.tools.size() == 10);
    std::vector<std::string> names;
    for (const Json& t : build.tools) names.push_back(t["function"]["name"].get<std::string>());
    for (const char* want : {"bash", "read", "write", "edit", "glob", "grep", "list", "webfetch", "todowrite",
                             "todoread", "question", "task"}) {
        SEPPIA_TEST_CHECK(std::find(names.begin(), names.end(), want) != names.end());
    }
    SEPPIA_TEST_CHECK(build.messages[0]["content"].get<std::string>().starts_with("You are opencode"));

    const std::vector<int32_t> ids = cli::warm::prefix(fmt, build);
    const std::string warmed = fmt.decode(ids);
    SEPPIA_TEST_CHECK(warmed.starts_with("[tools]"));
    SEPPIA_TEST_CHECK(warmed.find(std::string(cli::opencode::system_prompt())) != std::string::npos);

    const std::string system = build.messages[0]["content"].get<std::string>();
    for (const Json& msgs : {
             Json::array({Json{{"role", "system"}, {"content", system}}, Json{{"role", "user"}, {"content", "hi"}}}),
             Json::array({Json{{"role", "system"}, {"content", system + "\nHere is some useful information"}},
                          Json{{"role", "user"}, {"content", "fix the bug"}}}),
         }) {
        const std::vector<int32_t> turn1 = fmt.render(msgs, build.tools, text::ChatOptions{}).ids;
        SEPPIA_TEST_CHECK(ids.size() < turn1.size());
        SEPPIA_TEST_CHECK(std::equal(ids.begin(), ids.end(), turn1.begin()));
    }
    SEPPIA_TEST_CHECK(cli::warm::digest(ids) == cli::warm::digest(cli::warm::prefix(fmt, build)));
    SEPPIA_TEST_CHECK(cli::warm::digest(ids) != cli::warm::digest(cli::warm::prefix(fmt, plan)));

    SEPPIA_TEST_THROWS((void)cli::warm::prefix(fmt, cli::warm::preset("none")), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::warm::preset("cursor"), std::invalid_argument);

    test::TempDir warm_tmp("seppia_warm_messages");
    const std::filesystem::path file = warm_tmp.child("messages.json");
    test::write_text_file(
        file,
        R"({"messages":[{"role":"system","content":"You are a careful agent."},)"
        R"({"role":"user","content":"read main.cpp"},{"role":"assistant","content":"ok"}],)"
        R"("tools":[{"type":"function","function":{"name":"read","parameters":{}}}]})");
    const cli::warm::Plan custom = cli::warm::load(file);
    const std::vector<int32_t> custom_ids = cli::warm::prefix(fmt, custom);
    const std::string custom_text = fmt.decode(custom_ids);
    SEPPIA_TEST_CHECK(custom_text.find("[assistant]ok[/]") != std::string::npos);
    SEPPIA_TEST_CHECK(custom_text.ends_with("[user]"));
}

void test_vram_budget_and_moe_host() {
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "auto"), std::size_t{0});
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "off"), std::size_t{0});
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "0"), std::size_t{0});
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "8gb"), std::size_t{8} << 30);
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "12gb"), std::size_t{12} << 30);
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "16GiB"), std::size_t{16} << 30);
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "24gb"), std::size_t{24} << 30);
    SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", "12288mb"), std::size_t{12288} << 20);
    SEPPIA_TEST_THROWS((void)parse_vram_budget("--vram-budget", ""), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_vram_budget("--vram-budget", "12"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_vram_budget("--vram-budget", "2048gb"), std::invalid_argument);

    SEPPIA_TEST_CHECK(!parse_moe_host("--moe-host-mb", "auto").has_value());
    SEPPIA_TEST_EQ(parse_moe_host("--moe-host-mb", "off").value(), std::size_t{0});
    SEPPIA_TEST_EQ(parse_moe_host("--moe-host-mb", "0").value(), std::size_t{0});
    SEPPIA_TEST_EQ(parse_moe_host("--moe-host-mb", "4096").value(), std::size_t{4096} << 20);
    SEPPIA_TEST_EQ(parse_moe_host("--moe-host-mb", "6gb").value(), std::size_t{6} << 30);
    SEPPIA_TEST_THROWS((void)parse_moe_host("--moe-host-mb", "bogus"), std::invalid_argument);

    const std::size_t free16 = std::size_t{16} << 30;
    const std::size_t free24 = std::size_t{24} << 30;
    SEPPIA_TEST_EQ(effective_vram_budget(0, free16), free16 - k_vram_margin_bytes);
    SEPPIA_TEST_EQ(effective_vram_budget(std::size_t{12} << 30, free24), std::size_t{12} << 30);
    SEPPIA_TEST_EQ(effective_vram_budget(std::size_t{20} << 30, free16),
                   free16 - k_vram_margin_bytes);

    {
        test::ScopedEnv g1("SEPPIA_VRAM_BUDGET", "12gb");
        test::ScopedEnv g2("SEPPIA_MOE_HOST_MB", "4096");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_EQ(env_opt.vram_budget_bytes, std::size_t{12} << 30);
        SEPPIA_TEST_CHECK(env_opt.moe_host_bytes.has_value());
        SEPPIA_TEST_EQ(*env_opt.moe_host_bytes, std::size_t{4096} << 20);
    }

    const gpu::Facts f4090 = make_4090_facts();
    {
        Options opt;
        opt.vram_budget_bytes = std::size_t{12} << 30;
        const ResolvedOptions res = resolve_options(opt, f4090, free24);
        SEPPIA_TEST_EQ(res.vram_budget_bytes, std::size_t{12} << 30);
        SEPPIA_TEST_CHECK(res.profile.is_embed_host);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::seal2);
    }
    {
        Options opt;
        opt.vram_budget_bytes = std::size_t{12} << 30;
        opt.overrides.is_embed_host = false;
        opt.overrides.kv = kv::Format::bf16;
        const ResolvedOptions res = resolve_options(opt, f4090, free24);
        SEPPIA_TEST_CHECK(!res.profile.is_embed_host);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::bf16);
    }
    {
        Options opt;
        const ResolvedOptions res = resolve_options(opt, f4090, free16);
        SEPPIA_TEST_EQ(res.vram_budget_bytes, free16 - k_vram_margin_bytes);
        SEPPIA_TEST_CHECK(res.profile.is_embed_host);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::seal2);
    }
    {
        Options opt;
        const ResolvedOptions res = resolve_options(opt, f4090, free24);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::k8v4);
    }

    {
        cli::EngineFlags flags;
        cli::ArgParser ap("seppia test", "test");
        cli::add_engine_flags(ap, flags);
        const std::string help_std = ap.help(false);
        const std::string help_all = ap.help(true);
        SEPPIA_TEST_CHECK(help_std.find("--vram-budget") != std::string::npos);
        SEPPIA_TEST_CHECK(help_std.find("--moe-host-mb") == std::string::npos);
        SEPPIA_TEST_CHECK(help_all.find("--moe-host-mb") != std::string::npos);

        std::vector<std::string> storage = {"seppia", "model", "--vram-budget", "16gb",
                                            "--moe-host-mb", "6144"};
        std::vector<char*> argv;
        for (std::string& s : storage) argv.push_back(s.data());
        ap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
        const Options parsed = cli::build_engine_options(ap, flags);
        SEPPIA_TEST_EQ(parsed.vram_budget_bytes, std::size_t{16} << 30);
        SEPPIA_TEST_CHECK(parsed.moe_host_bytes.has_value());
        SEPPIA_TEST_EQ(*parsed.moe_host_bytes, std::size_t{6144} << 20);
    }

    {
        namespace mh = models::qwen4::moe_host;
        std::vector<std::size_t> layers(40, std::size_t{420} << 20);
        const std::size_t resident = std::size_t{4600} << 20;
        const auto p24 = mh::plan(layers, 256, 64, resident, std::size_t{23} << 30, std::nullopt);
        SEPPIA_TEST_EQ(p24.host_layers, 0);
        SEPPIA_TEST_EQ(p24.cache_layers, 0);
        SEPPIA_TEST_EQ(p24.host_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(p24.slots_of(0), 256);

        const auto p16 = mh::plan(layers, 256, 64, resident, std::size_t{15} << 30, std::nullopt);
        SEPPIA_TEST_EQ(p16.host_layers, 0);
        SEPPIA_TEST_EQ(p16.cache_layers, 40);
        SEPPIA_TEST_CHECK(p16.is_cached(0) && p16.is_cached(39));
        SEPPIA_TEST_CHECK(p16.slots_of(0) >= 160 && p16.slots_of(0) <= 168);
        std::size_t pool16 = 0;
        for (int s : p16.slots) pool16 += static_cast<std::size_t>(s) * ((std::size_t{420} << 20) / 256);
        SEPPIA_TEST_CHECK(resident + pool16 <= (std::size_t{15} << 30));

        const auto p12 = mh::plan(layers, 256, 64, resident, std::size_t{11} << 30, std::nullopt);
        SEPPIA_TEST_EQ(p12.cache_layers, 40);
        SEPPIA_TEST_CHECK(p12.slots_of(0) >= 64 && p12.slots_of(0) < p16.slots_of(0));

        const auto p8 = mh::plan(layers, 256, 64, resident, std::size_t{8} << 30, std::nullopt);
        SEPPIA_TEST_CHECK(p8.host_layers > 0 && p8.cache_layers > 0);
        SEPPIA_TEST_EQ(p8.host_layers + p8.cache_layers, 40);
        SEPPIA_TEST_EQ(p8.slots_of(0), 64);
        SEPPIA_TEST_CHECK(p8.is_host(39));

        const auto p_explicit =
            mh::plan(layers, 256, 64, resident, std::size_t{11} << 30, std::size_t{0});
        SEPPIA_TEST_EQ(p_explicit.host_layers + p_explicit.cache_layers, 0);
    }
    {
        namespace mh = models::qwen4::moe_host;
        constexpr std::size_t k_mib = std::size_t{1} << 20;
        const std::vector<std::size_t> layers(40, std::size_t{416} * k_mib);
        const std::size_t non_expert = std::size_t{1939} * k_mib;
        const std::size_t kv_1m_seal2 = std::size_t{3087} * k_mib;
        const std::size_t kv_128k_seal2 = std::size_t{392} * k_mib;
        const std::size_t budget_24g = std::size_t{23312} * k_mib;
        const auto p1m = mh::plan(layers, 256, 64, mh::reserve_bytes(non_expert, kv_1m_seal2, true),
                                  budget_24g, std::nullopt);
        SEPPIA_TEST_EQ(p1m.host_layers + p1m.cache_layers, 0);
        SEPPIA_TEST_EQ(p1m.slots_of(39), 256);

        for (const std::size_t budget : {std::size_t{11516} * k_mib, std::size_t{15612} * k_mib}) {
            const std::size_t reserve = mh::reserve_bytes(non_expert, kv_128k_seal2, true);
            const auto p = mh::plan(layers, 256, 64, reserve, budget, std::nullopt);
            SEPPIA_TEST_EQ(p.cache_layers, 40);
            std::size_t pools = 0;
            for (const int s : p.slots) {
                pools += static_cast<std::size_t>(s) * math::ceil_div(layers[0], std::size_t{256});
            }
            SEPPIA_TEST_CHECK(reserve + pools <= budget);
        }
    }
    {
        namespace mh = models::qwen4::moe_host;
        constexpr std::size_t k_mib = std::size_t{1} << 20;
        constexpr std::size_t k_gib = std::size_t{1} << 30;
        const std::size_t layer_b = std::size_t{418} * k_mib;
        const std::vector<std::size_t> layers(40, layer_b);
        const std::size_t total_b = 40 * layer_b;
        const std::size_t resident = std::size_t{5000} * k_mib;
        const std::size_t budget_20g = resident + total_b - (std::size_t{3} * k_gib);
        const std::size_t pin_32g_win = std::size_t{14} * k_gib;

        const auto p_win32 = mh::plan(layers, 256, 64, resident, budget_20g, std::nullopt, pin_32g_win);
        SEPPIA_TEST_CHECK(!p_win32.infeasible);
        SEPPIA_TEST_CHECK(p_win32.backed_bytes <= pin_32g_win);
        SEPPIA_TEST_CHECK(p_win32.host_bytes >= std::size_t{3} * k_gib);
        SEPPIA_TEST_EQ(p_win32.host_layers, 0);
        SEPPIA_TEST_CHECK(p_win32.cache_layers > 0 && p_win32.cache_layers < 40);
        SEPPIA_TEST_EQ(p_win32.slots_of(0), 256);
        SEPPIA_TEST_CHECK(!p_win32.is_cached(0) && !p_win32.is_host(0));
        SEPPIA_TEST_CHECK(p_win32.is_cached(39));
        SEPPIA_TEST_CHECK(p_win32.slots_of(39) >= 180 && p_win32.slots_of(39) < 256);
        std::size_t vram_win32 = resident;
        for (int s : p_win32.slots) {
            vram_win32 += static_cast<std::size_t>(s) * math::ceil_div(layer_b, std::size_t{256});
        }
        SEPPIA_TEST_CHECK(vram_win32 <= budget_20g);

        for (const std::size_t pin_cap : {std::size_t{48} * k_gib, pin_32g_win}) {
            const auto p_256 = mh::plan(layers, 256, 64, resident, budget_20g,
                                        std::size_t{256} * k_mib, pin_cap);
            SEPPIA_TEST_CHECK(!p_256.infeasible);
            SEPPIA_TEST_EQ(p_256.cache_layers, 1);
            SEPPIA_TEST_EQ(p_256.host_layers, 0);
            SEPPIA_TEST_EQ(p_256.backed_bytes, layer_b);
            SEPPIA_TEST_EQ(p_256.slots_of(0), 256);
            SEPPIA_TEST_CHECK(p_256.is_cached(39));
            SEPPIA_TEST_CHECK(p_256.host_bytes >= std::size_t{256} * k_mib);
        }

        const auto p_4g = mh::plan(layers, 256, 64, resident, budget_20g,
                                   std::size_t{4096} * k_mib, std::size_t{48} * k_gib);
        SEPPIA_TEST_CHECK(!p_4g.infeasible);
        SEPPIA_TEST_CHECK(p_4g.backed_bytes <= std::size_t{8192} * k_mib);
        SEPPIA_TEST_CHECK(p_4g.cache_layers > 0 && p_4g.cache_layers < 40);
        SEPPIA_TEST_EQ(p_4g.host_layers, 0);
        SEPPIA_TEST_CHECK(p_4g.host_bytes >= std::size_t{4096} * k_mib);

        const std::size_t pin_64g = std::size_t{48} * k_gib;
        for (const std::size_t b : {std::size_t{11} * k_gib, std::size_t{15} * k_gib}) {
            const auto p_unlim = mh::plan(layers, 256, 64, resident, b, std::nullopt);
            const auto p_lim = mh::plan(layers, 256, 64, resident, b, std::nullopt, pin_64g);
            SEPPIA_TEST_CHECK(!p_lim.infeasible);
            SEPPIA_TEST_EQ(p_lim.cache_layers, 40);
            SEPPIA_TEST_EQ(p_lim.host_layers, 0);
            SEPPIA_TEST_EQ(p_lim.backed_bytes, total_b);
            SEPPIA_TEST_CHECK(p_lim.slots == p_unlim.slots);
            SEPPIA_TEST_EQ(p_lim.host_bytes, p_unlim.host_bytes);
        }

        const std::size_t budget_tight = resident + total_b - (std::size_t{10} * k_gib);
        const auto p_imposs =
            mh::plan(layers, 256, 64, resident, budget_tight, std::nullopt, std::size_t{8} * k_gib);
        SEPPIA_TEST_CHECK(p_imposs.infeasible);
        SEPPIA_TEST_EQ(p_imposs.backed_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(p_imposs.host_layers + p_imposs.cache_layers, 0);

        const auto p_zero_pin =
            mh::plan(layers, 256, 64, resident, budget_20g, std::nullopt, std::size_t{0});
        SEPPIA_TEST_CHECK(p_zero_pin.infeasible);
        SEPPIA_TEST_EQ(p_zero_pin.backed_bytes, std::size_t{0});

        const auto p_sublayer_pin = mh::plan(layers, 256, 64, resident, budget_20g,
                                             std::size_t{256} * k_mib, std::size_t{300} * k_mib);
        SEPPIA_TEST_CHECK(p_sublayer_pin.infeasible);
        SEPPIA_TEST_EQ(p_sublayer_pin.backed_bytes, std::size_t{0});

        const auto p_no_offload = mh::plan(layers, 256, 64, resident, resident + total_b,
                                           std::nullopt, std::size_t{0});
        SEPPIA_TEST_CHECK(!p_no_offload.infeasible);
        SEPPIA_TEST_EQ(p_no_offload.backed_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(p_no_offload.slots_of(0), 256);
    }
}

void test_doctor_build_info() {
    const cli::BuildInfo on = cli::BuildInfo::from(13040, true);
    SEPPIA_TEST_CHECK(on.cuda_toolkit == "13.4");
    SEPPIA_TEST_CHECK(on.l2_hints);
    SEPPIA_TEST_CHECK(on.l2_hints_reason.empty());
    SEPPIA_TEST_CHECK(on.l2_status() == "on");
    const auto j_on = on.to_json();
    SEPPIA_TEST_CHECK(j_on["cuda_toolkit"] == "13.4");
    SEPPIA_TEST_CHECK(j_on["l2_hints"] == true);
    SEPPIA_TEST_CHECK(!j_on.contains("l2_hints_reason"));

    const cli::BuildInfo off = cli::BuildInfo::from(12080, false);
    SEPPIA_TEST_CHECK(off.cuda_toolkit == "12.8");
    SEPPIA_TEST_CHECK(!off.l2_hints);
    SEPPIA_TEST_CHECK(off.l2_hints_reason == "built with CUDA 12.8, needs 13.4+");
    SEPPIA_TEST_CHECK(off.l2_status() == "off (built with CUDA 12.8, needs 13.4+)");
    const auto j_off = off.to_json();
    SEPPIA_TEST_CHECK(j_off["cuda_toolkit"] == "12.8");
    SEPPIA_TEST_CHECK(j_off["l2_hints"] == false);
    SEPPIA_TEST_CHECK(j_off["l2_hints_reason"] == "built with CUDA 12.8, needs 13.4+");

    const cli::BuildInfo disabled = cli::BuildInfo::from(13040, false);
    SEPPIA_TEST_CHECK(disabled.l2_hints_reason == "disabled at build time (SEPPIA_L2_HINTS=0)");
    SEPPIA_TEST_CHECK(disabled.to_json()["l2_hints_reason"] ==
                      "disabled at build time (SEPPIA_L2_HINTS=0)");
}

void test_doctor_report_and_format() {
    cli::DoctorReport r{};
    r.version = "0.1.0";
    r.build = cli::BuildInfo::from(13040, true);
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
    r.has_pdl = false;
    r.has_sm120a = false;
    r.has_l2_evict_first = true;
    r.l2_bytes = std::uint64_t{72} << 20;
    r.mem_bw_gbps = 1008;
    r.ram_total_bytes = std::uint64_t{64} << 30;
    r.ram_avail_bytes = std::uint64_t{48} << 30;
    r.caches.push_back({
        .key = "kv_disk",
        .label = "kv disk",
        .dir = std::filesystem::path("/tmp/seppia\"cache\\kv"),
        .exists = true,
        .writable = true,
        .total_bytes = std::uint64_t{2} << 30,
        .free_bytes = std::uint64_t{100} << 30,
        .files = {{"slot_a.kv", std::uint64_t{1} << 30}, {"slot_b.kv", std::uint64_t{1} << 30}},
    });
    r.history.opencode_dir = std::filesystem::path("/tmp/opencode");
    r.history.has_opencode_db = true;
    r.history.sqlite_ok = true;
    r.history.claude_dir = std::filesystem::path("/tmp/claude");
    r.history.has_claude = false;

    SEPPIA_TEST_CHECK(r.is_healthy());
    {
        cli::DoctorReport no_gpu = r;
        no_gpu.cuda_ok = false;
        no_gpu.gpu_error = "no CUDA device";
        SEPPIA_TEST_CHECK(!no_gpu.is_healthy());
        const auto j = cli::to_json(no_gpu);
        SEPPIA_TEST_CHECK(j["ok"] == false);
        SEPPIA_TEST_CHECK(j["gpu"]["ok"] == false);
        SEPPIA_TEST_CHECK(j["gpu"]["error"] == "no CUDA device");
        const std::string txt = cli::format_doctor_text(no_gpu, false);
        SEPPIA_TEST_CHECK(txt.find("not detected (no CUDA device)") != std::string::npos);
    }
    {
        cli::DoctorReport bad_model = r;
        bad_model.model.requested = true;
        bad_model.model.exists = false;
        bad_model.model.ok = false;
        bad_model.model.requested_path = std::filesystem::path("/no/such/model");
        bad_model.model.error = "not found";
        SEPPIA_TEST_CHECK(!bad_model.is_healthy());
        const auto j = cli::to_json(bad_model);
        SEPPIA_TEST_CHECK(j["ok"] == false);
        SEPPIA_TEST_CHECK(j["model"]["ok"] == false);
        SEPPIA_TEST_CHECK(j["model"]["exists"] == false);
        const std::string txt = cli::format_doctor_text(bad_model, false);
        SEPPIA_TEST_CHECK(txt.find("/no/such/model (not found)") != std::string::npos);
    }
    {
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
    }

    const auto doc = cli::to_json(r);
    const auto reparsed = nlohmann::json::parse(doc.dump());
    SEPPIA_TEST_CHECK(reparsed["ok"] == true);
    SEPPIA_TEST_CHECK(reparsed["version"] == "0.1.0");
    SEPPIA_TEST_CHECK(reparsed["build"]["cuda_toolkit"] == "13.4");
    SEPPIA_TEST_CHECK(reparsed["build"]["l2_hints"] == true);
    SEPPIA_TEST_CHECK(reparsed["gpu"]["ok"] == true);
    SEPPIA_TEST_CHECK(reparsed["gpu"]["name"] == "RTX 4090");
    SEPPIA_TEST_CHECK(reparsed["gpu"]["cc"] == 89);
    SEPPIA_TEST_CHECK(reparsed["gpu"]["support"] == "supported");
    SEPPIA_TEST_CHECK(reparsed["gpu"]["vram_free_mb"] == (std::uint64_t{20} << 10));
    SEPPIA_TEST_CHECK(reparsed["gpu"]["vram_total_mb"] == (std::uint64_t{24} << 10));
    SEPPIA_TEST_CHECK(reparsed["gpu"]["vram_free_bytes"] == (std::uint64_t{20} << 30));
    SEPPIA_TEST_CHECK(reparsed["gpu"]["vram_total_bytes"] == (std::uint64_t{24} << 30));
    SEPPIA_TEST_CHECK(reparsed["gpu"]["cuda_driver"] == "13.4");
    SEPPIA_TEST_CHECK(reparsed["gpu"]["cuda_runtime"] == "13.4");
    SEPPIA_TEST_CHECK(reparsed["gpu"]["fp8"] == true);
    SEPPIA_TEST_CHECK(reparsed["gpu"]["pdl"] == false);
    SEPPIA_TEST_CHECK(reparsed["gpu"]["mem_bw_gbps"] == 1008);
    SEPPIA_TEST_CHECK(reparsed["host"]["ram_total_mb"] == (std::uint64_t{64} << 10));
    SEPPIA_TEST_CHECK(reparsed["host"]["ram_avail_mb"] == (std::uint64_t{48} << 10));
    SEPPIA_TEST_CHECK(reparsed["model"]["ok"] == true);
    SEPPIA_TEST_CHECK(reparsed["model"]["family"] == "inkling2");
    SEPPIA_TEST_CHECK(reparsed["caches"]["kv_disk"]["dir"] == "/tmp/seppia\"cache\\kv");
    SEPPIA_TEST_CHECK(reparsed["caches"]["kv_disk"]["writable"] == true);
    SEPPIA_TEST_CHECK(reparsed["caches"]["kv_disk"]["free_bytes"] == (std::uint64_t{100} << 30));
    SEPPIA_TEST_CHECK(reparsed["history"]["opencode"]["db"] == true);
    SEPPIA_TEST_CHECK(reparsed["history"]["claude"]["exists"] == false);

    const std::string plain = cli::format_doctor_text(r, false);
    SEPPIA_TEST_CHECK(plain.find("  .:=#  sfumato - seppia doctor  v0.1.0\n") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("RTX 4090 (sm_89) | 20.0 GB / 24.0 GB free | supported") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("CUDA 13.4 | l2_hints=on | driver 13.4") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("48.0 GB / 64.0 GB free RAM") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("writable | 2 files (2.0 GB) | 100.0 GB free [slot_a.kv, slot_b.kv]") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("opencode=ok (db) | claude=none") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find('\x1b') == std::string::npos);

    const std::string colour = cli::format_doctor_text(r, true);
    SEPPIA_TEST_CHECK(colour.find(cli::palette::sfumato_mark) != std::string::npos);
    SEPPIA_TEST_CHECK(colour.find("sfumato \xc2\xb7 seppia doctor") != std::string::npos);
    SEPPIA_TEST_CHECK(colour.find(" \xc2\xb7 ") != std::string::npos);
    SEPPIA_TEST_CHECK(colour.find(cli::palette::bone100) != std::string::npos);
}

void test_perf_state_and_graph_stats() {
    perf::State ps{};
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.l2_hints.format(), std::string("N/A"));

    ps.l2_hints.hit(true);
    ps.prefill_gemm_pin.hit(true);
    ps.sliding_l2_split.hit(false, "whole chunk", false);
    ps.moe_mma.hit(false, "bf16 dequant MMA", false);
    ps.decode_graph.hit(true);
    ps.spec_graph.hit(false, "disabled by config", false);

    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.spec_graph.format(), std::string("OFF(disabled by config)"));

    ps.decode_graph.record_capture();
    for (int i = 0; i < 12; ++i) ps.decode_graph.record_replay();
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON(replays=12)"));

    ps.decode_graph.record_off("capture_error", true);
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON(replays=12,partial=capture_error)"));
    ps.note("logprobs_no_spec", "bypassing spec");
    SEPPIA_TEST_CHECK(ps.format_warnings().find("decode_graph=OFF(capture_error)") != std::string::npos);
    SEPPIA_TEST_CHECK(ps.format_warnings().find("logprobs_no_spec(x1: bypassing spec)") !=
                      std::string::npos);

    ps.reset_request();
    SEPPIA_TEST_EQ(ps.decode_graph.replays.load(), 0);
    SEPPIA_TEST_EQ(ps.decode_graph.captures.load(), 0);
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.spec_graph.format(), std::string("OFF(disabled by config)"));
    SEPPIA_TEST_EQ(ps.l2_hints.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.prefill_gemm_pin.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.sliding_l2_split.format(), std::string("OFF(whole chunk)"));
    SEPPIA_TEST_EQ(ps.moe_mma.format(), std::string("OFF(bf16 dequant MMA)"));
    SEPPIA_TEST_CHECK(ps.format_warnings().empty());

    const std::string long_reason(640, 'x');
    ps.sliding_l2_split.reset();
    ps.sliding_l2_split.hit(false, long_reason, false);
    perf::Summary sum{};
    sum.kv_format = "k8v4";
    sum.reuse_mode = "extend";
    sum.prompt_tokens = 128;
    sum.reused_tokens = 64;
    sum.generated_tokens = 32;
    sum.prefill_s = 0.05;
    sum.decode_s = 0.25;
    sum.ttft_s = 0.05;
    sum.vram_used_bytes = std::size_t{12} << 30;
    sum.vram_total_bytes = std::size_t{24} << 30;
    const std::string line = ps.format_summary(sum);
    SEPPIA_TEST_CHECK(line.size() > 700);
    SEPPIA_TEST_CHECK(line.find(long_reason) != std::string::npos);
    SEPPIA_TEST_CHECK(line.find("vram=12.00/24.00GiB") != std::string::npos);

    log::clear_recent();
    log::set_console_echo(false);
    perf::set_console_echo(false);
    ps.note("hud_warn_probe", "pageable_stage");
    ps.emit(sum);
    perf::set_console_echo(true);
    log::set_console_echo(true);
    const auto entries = log::recent(16);
    bool found_warn = false;
    for (const log::Entry& e : entries) {
        if (e.level == "warn" && e.message.find("[seppia:perf:warn]") != std::string::npos &&
            e.message.find("hud_warn_probe") != std::string::npos) {
            found_warn = true;
        }
    }
    SEPPIA_TEST_CHECK(found_warn);

    ps.reset();
    std::vector<std::thread> workers;
    std::exception_ptr thread_err;
    std::mutex err_mu;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t] {
            try {
                for (int i = 0; i < 200; ++i) {
                    ps.decode_graph.record_replay();
                    ps.l2_hints.hit(true);
                    if ((i & 31) == 0) ps.note(t % 2 == 0 ? "tag_a" : "tag_b", "reason");
                    (void)ps.decode_graph.format();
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
    SEPPIA_TEST_EQ(ps.decode_graph.replays.load(), 800);
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON(replays=800)"));
}

void test_cli_flag_fixes_and_subcommands() {
    auto parse_argv = [](cli::ArgParser& ap, const std::vector<const char*>& args) {
        parse_argv_with(ap, args);
    };
    auto parse_engine = [](const std::vector<const char*>& args) { return parse_engine_args(args); };

    const gpu::Facts f4090 = make_4090_facts();
    const gpu::Facts f3090 = make_3090_facts();

    {
        test::TempDir tmp("seppia_test_vision_dir");
        const std::string dir_str = tmp.path().string();
        test::ScopedEnv e_vis_off("SEPPIA_VISION", "off");
        const Options vp = parse_engine({"seppia", "model", "--vision", dir_str.c_str()});
        SEPPIA_TEST_CHECK(vp.vision_path == tmp.path());
        SEPPIA_TEST_CHECK(vp.overrides.has_vision == true);
        SEPPIA_TEST_CHECK(resolve_options(vp, f4090).profile.has_vision);
        SEPPIA_TEST_CHECK(resolve_options(vp, f3090).profile.has_vision);

        const Options vp_gguf = parse_engine({"seppia", "model", "--vision", "/m/mmproj.gguf"});
        SEPPIA_TEST_CHECK(vp_gguf.vision_path == std::filesystem::path("/m/mmproj.gguf"));
        SEPPIA_TEST_CHECK(vp_gguf.overrides.has_vision == true);
        SEPPIA_TEST_CHECK(resolve_options(vp_gguf, f4090).profile.has_vision);
    }

    {
        test::ScopedEnv e_draft("SEPPIA_DRAFTER", "dspark");
        const Options overridden = parse_engine({"seppia", "model", "--drafter", "auto"});
        SEPPIA_TEST_CHECK(!overridden.overrides.drafter.has_value());
    }

    {
        test::ScopedEnv e_draft("SEPPIA_DRAFTER", "auto");
        test::ScopedEnv e_vis("SEPPIA_VISION", "auto");
        test::ScopedEnv e_embed("SEPPIA_EMBED_HOST", "auto");
        test::ScopedEnv e_dtok("SEPPIA_DRAFT_TOKENS", "5");
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "auto");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(!env_opt.overrides.drafter.has_value());
        SEPPIA_TEST_CHECK(!env_opt.overrides.has_vision.has_value());
        SEPPIA_TEST_CHECK(!env_opt.overrides.is_embed_host.has_value());
        SEPPIA_TEST_CHECK(env_opt.drafter.max_tokens_explicit);
        SEPPIA_TEST_EQ(env_opt.drafter.max_tokens, 5);
        SEPPIA_TEST_CHECK(env_opt.tier.disk_dir.has_value());
        SEPPIA_TEST_EQ(env_opt.tier.disk_dir->filename().string(), std::string("kv"));
        SEPPIA_TEST_EQ(cli::default_kv_disk_dir().filename().string(), std::string("kv"));
    }

    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "off");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(!env_opt.tier.disk_dir.has_value());
        SEPPIA_TEST_CHECK(!env_opt.tier.disk_budget_bytes.has_value());
        SEPPIA_TEST_EQ(cli::default_kv_disk_dir().filename().string(), std::string("kv"));
    }

    {
        SEPPIA_TEST_THROWS(
            (void)parse_engine({"seppia", "model", "--profile", "none", "--suffix-corpus", "/tmp/c.bin"}),
            std::invalid_argument);
        Options prog;
        prog.preset = gpu::Preset::none;
        prog.drafter.suffix_corpus_path = "/tmp/c.bin";
        SEPPIA_TEST_THROWS((void)resolve_options(prog, f4090), std::invalid_argument);

        const Options ok = parse_engine(
            {"seppia", "model", "--profile", "none", "--drafter", "suffix", "--suffix-corpus", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(resolve_options(ok, f4090).profile.drafter == draft::Kind::suffix);
    }

    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "");
        SEPPIA_TEST_THROWS((void)parse_engine({"seppia", "model", "--kv-disk-budget", "4gb"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(
            (void)parse_engine({"seppia", "model", "--kv-disk", "off", "--kv-disk-budget", "4gb"}),
            std::invalid_argument);
    }

    {
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags ef{};
        cli::add_engine_flags(ap, ef);
        const std::string h = ap.help();
        SEPPIA_TEST_CHECK(h.find("--no-vision") != std::string::npos);
        SEPPIA_TEST_CHECK(h.find("--no-kv-grow") != std::string::npos);
        SEPPIA_TEST_CHECK(h.find("--mmproj") == std::string::npos);
        SEPPIA_TEST_CHECK(h.find("dense={bf16,fp8,int8,int4}") != std::string::npos);
        SEPPIA_TEST_CHECK(h.find("q4_0") == std::string::npos);

        cli::ArgParser ap_sb("seppia suffix-build", "test");
        std::string out;
        bool no_tools = false;
        ap_sb.option("--out", "PATH", "output", &out, {}, true);
        ap_sb.alias("-o", "--out");
        ap_sb.flag("--include-tools", "include", nullptr);
        ap_sb.flag("--no-tools", "drop", &no_tools);
        ap_sb.exclusive({"--include-tools", "--no-tools"});
        SEPPIA_TEST_CHECK(ap_sb.help().find("-o, --out PATH") != std::string::npos);
        parse_argv(ap_sb, {"seppia", "-o", "/tmp/x.bin", "--include-tools"});
        SEPPIA_TEST_CHECK(ap_sb.given("--include-tools") && !no_tools);
    }

    auto run_serve = [&](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        parse_argv(ap, args);
        cli::check_flags(ap, f, 4096);
    };
    run_serve({"seppia", "model", "--cors-origin", "https://example.com", "--max-model-len", "0"});
    SEPPIA_TEST_THROWS(run_serve({"seppia", "model", "--cors-origin", "*\r\nX-Injected: 1"}),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(run_serve({"seppia", "model", "--cors-origin", "https://a\nb"}),
                       std::invalid_argument);
    {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        f.cors_origin = std::string("https://a") + '\0' + "b";
        SEPPIA_TEST_THROWS(cli::check_flags(ap, f, 4096), std::invalid_argument);
    }
    SEPPIA_TEST_THROWS(run_serve({"seppia", "model", "--max-model-len", "-1"}), std::invalid_argument);

    {
        auto parse_serve = [&](const std::vector<const char*>& args) {
            cli::ArgParser ap("seppia serve", "test");
            cli::ServeFlags f{};
            cli::add_flags(ap, f);
            parse_argv(ap, args);
            cli::check_flags(ap, f, 4096);
            return f;
        };

        const cli::ServeFlags def = parse_serve({"seppia", "model"});
        SEPPIA_TEST_EQ(def.thinking_answer_reserve_tokens, 0);
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(def.thinking_loop_guard_opt), 0);

        const cli::ServeFlags bare = parse_serve({"seppia", "--thinking-loop-guard", "model"});
        SEPPIA_TEST_EQ(bare.engine.model, std::string("model"));
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(bare.thinking_loop_guard_opt), 32);

        const cli::ServeFlags on = parse_serve(
            {"seppia", "model", "--thinking-answer-reserve", "512", "--thinking-loop-guard", "on"});
        SEPPIA_TEST_EQ(on.thinking_answer_reserve_tokens, 512);
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(on.thinking_loop_guard_opt), 32);

        const cli::ServeFlags off = parse_serve(
            {"seppia", "model", "--thinking-answer-reserve", "0", "--thinking-loop-guard", "off"});
        SEPPIA_TEST_EQ(off.thinking_answer_reserve_tokens, 0);
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(off.thinking_loop_guard_opt), 0);

        SEPPIA_TEST_EQ(
            cli::parse_thinking_loop_guard(
                parse_serve({"seppia", "model", "--thinking-loop-guard", "0"}).thinking_loop_guard_opt),
            0);
        SEPPIA_TEST_EQ(
            cli::parse_thinking_loop_guard(
                parse_serve({"seppia", "model", "--thinking-loop-guard", "8"}).thinking_loop_guard_opt),
            8);
        SEPPIA_TEST_EQ(
            cli::parse_thinking_loop_guard(
                parse_serve({"seppia", "model", "--thinking-loop-guard=64"}).thinking_loop_guard_opt),
            64);
        SEPPIA_TEST_EQ(
            cli::parse_thinking_loop_guard(
                parse_serve({"seppia", "model", "--thinking-loop-guard", "128"}).thinking_loop_guard_opt),
            128);

        for (const auto& bad : std::vector<std::vector<const char*>>{
                 {"seppia", "model", "--thinking-answer-reserve", "-1"},
                 {"seppia", "model", "--thinking-answer-reserve", "bogus"},
                 {"seppia", "model", "--thinking-loop-guard", "-1"},
                 {"seppia", "model", "--thinking-loop-guard", "7"},
                 {"seppia", "model", "--thinking-loop-guard", "129"},
                 {"seppia", "model", "--thinking-loop-guard=7"},
                 {"seppia", "model", "--thinking-loop-guard=129"},
                 {"seppia", "model", "--thinking-loop-guard=bogus"},
                 {"seppia", "model", "--thinking-loop-guard", "bogus"},
             }) {
            SEPPIA_TEST_THROWS((void)parse_serve(bad), std::invalid_argument);
        }
    }

    auto run_bench = [&](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia bench", "test");
        cli::BenchFlags f{};
        cli::add_flags(ap, f);
        parse_argv(ap, args);
        cli::check_flags(f);
    };
    run_bench({"seppia", "model", "--tokens", "64", "--runs", "1", "--repeat-long", "1", "--limit", "0",
               "--temperature", "0.7"});
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--tokens", "0"},
             {"seppia", "model", "--runs", "0"},
             {"seppia", "model", "--repeat-long", "0"},
             {"seppia", "model", "--limit", "-1"},
             {"seppia", "model", "--temperature", "-0.1"},
             {"seppia", "model", "--temperature", "2.5"},
         }) {
        SEPPIA_TEST_THROWS(run_bench(bad), std::invalid_argument);
    }

    auto run_validate = [&](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia validate", "test");
        cli::ValidateFlags f{};
        cli::add_flags(ap, f);
        parse_argv(ap, args);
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
             {"seppia", "model", "--decode-steps", "-1"},
             {"seppia", "model", "--gen-tokens", "0"},
             {"seppia", "model", "--path", "0"},
             {"seppia", "model", "--temperature", "2.5"},
             {"seppia", "model", "--tie-margin", "-0.1"},
             {"seppia", "model", "--max-gap-rate", "-0.5"},
             {"seppia", "model", "--max-gap-rate", "nan"},
             {"seppia", "model", "--max-kl", "-0.1"},
             {"seppia", "model", "--max-mean-kl", "-0.1"},
             {"seppia", "model", "--min-top1", "1.1"},
         }) {
        SEPPIA_TEST_THROWS(run_validate(bad), std::invalid_argument);
    }

    auto run_doctor = [&](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia doctor", "test");
        cli::DoctorFlags f{};
        cli::add_flags(ap, f);
        parse_argv(ap, args);
        cli::check_flags(f);
    };
    run_doctor({"seppia", "--device", "0"});
    SEPPIA_TEST_THROWS(run_doctor({"seppia", "--device", "-1"}), std::invalid_argument);

    auto run_warmup = [&](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia warmup", "test");
        cli::WarmupFlags f{};
        cli::add_flags(ap, f);
        parse_argv(ap, args);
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
        const Options opt = run_warmup({"seppia", "--dry-run"});
        SEPPIA_TEST_EQ(opt.model_path.string(), std::string("/tmp/env-model"));
    }
    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "");
        const Options opt = run_warmup({"seppia", "model", "--kv-disk-budget", "32gb"});
        SEPPIA_TEST_CHECK(opt.tier.disk_dir.has_value());
        SEPPIA_TEST_EQ(opt.tier.disk_dir->filename().string(), std::string("kv"));
        SEPPIA_TEST_CHECK(opt.tier.disk_budget_bytes == (std::size_t{32} << 30));
    }
    SEPPIA_TEST_THROWS(
        (void)run_warmup({"seppia", "model", "--preset", "opencode", "--messages", "req.json"}),
        cli::ArgError);
    SEPPIA_TEST_THROWS((void)run_warmup({"seppia", "model", "--kv-disk", "off"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)run_warmup({"seppia", "model", "--kv-disk", "off", "--kv-disk-budget", "32gb"}),
        std::invalid_argument);
}

void test_control_vector_cli_and_env() {
    {
        const auto a = parse_control_vector_item("--control-vector", "/tmp/v.gguf");
        SEPPIA_TEST_EQ(a.path.string(), std::string("/tmp/v.gguf"));
        SEPPIA_TEST_NEAR(a.scale, 1.0f, 1e-6f);

        const auto b = parse_control_vector_item("--control-vector", "/tmp/v.gguf:-1.5");
        SEPPIA_TEST_EQ(b.path.string(), std::string("/tmp/v.gguf"));
        SEPPIA_TEST_NEAR(b.scale, -1.5f, 1e-6f);

        const auto w1 = parse_control_vector_item("--control-vector", R"(C:\models\v.gguf)");
        SEPPIA_TEST_EQ(w1.path.string(), std::string(R"(C:\models\v.gguf)"));
        SEPPIA_TEST_NEAR(w1.scale, 1.0f, 1e-6f);

        const auto w2 = parse_control_vector_item("--control-vector", R"(C:\models\v.gguf:0.75)");
        SEPPIA_TEST_EQ(w2.path.string(), std::string(R"(C:\models\v.gguf)"));
        SEPPIA_TEST_NEAR(w2.scale, 0.75f, 1e-6f);

        const auto w3 = parse_control_vector_item("--control-vector", R"(C:\models\v.gguf:-2.25)");
        SEPPIA_TEST_EQ(w3.path.string(), std::string(R"(C:\models\v.gguf)"));
        SEPPIA_TEST_NEAR(w3.scale, -2.25f, 1e-6f);

        const auto d1 = parse_control_vector_item("--control-vector", "/tmp/dir:v1/vec.gguf");
        SEPPIA_TEST_EQ(d1.path.string(), std::string("/tmp/dir:v1/vec.gguf"));
        SEPPIA_TEST_NEAR(d1.scale, 1.0f, 1e-6f);

        const auto d2 = parse_control_vector_item("--control-vector", "/tmp/dir:v1/vec.gguf:0.5");
        SEPPIA_TEST_EQ(d2.path.string(), std::string("/tmp/dir:v1/vec.gguf"));
        SEPPIA_TEST_NEAR(d2.scale, 0.5f, 1e-6f);

        SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector", "/tmp/v.gguf:abc"),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector", ":1.0"),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector", ""),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector-scaled", "/tmp/v.gguf", true),
                           std::invalid_argument);
    }

    {
        const auto [s1, e1] = parse_control_layer_range("--control-vector-layer-range", "5:30");
        SEPPIA_TEST_EQ(s1, 5);
        SEPPIA_TEST_EQ(e1, 30);

        const auto [s2, e2] = parse_control_layer_range("--control-vector-layer-range", "-1:-1");
        SEPPIA_TEST_EQ(s2, -1);
        SEPPIA_TEST_EQ(e2, -1);

        SEPPIA_TEST_THROWS(parse_control_layer_range("--control-vector-layer-range", "20:10"),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(parse_control_layer_range("--control-vector-layer-range", "10"),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(parse_control_layer_range("--control-vector-layer-range", "1:2:3"),
                           std::invalid_argument);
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
        std::vector<std::string> owned = {
            "seppia",
            "/tmp/qwen4.gguf",
            "--control-vector",
            "/tmp/a.gguf:1.5,/tmp/b.gguf",
            "--control-vector-scaled",
            R"(C:\vecs\c.gguf:-0.75)",
            "--control-vector-layer-range",
            "8:32",
        };
        std::vector<char*> argv;
        for (std::string& s : owned) argv.push_back(s.data());
        ap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
        const Options opt = cli::build_engine_options(ap, f.engine);
        SEPPIA_TEST_EQ(opt.edit.control_vectors.size(), std::size_t{3});
        SEPPIA_TEST_EQ(opt.edit.control_vectors[0].path.string(), std::string("/tmp/a.gguf"));
        SEPPIA_TEST_NEAR(opt.edit.control_vectors[0].scale, 1.5f, 1e-6f);
        SEPPIA_TEST_EQ(opt.edit.control_vectors[1].path.string(), std::string("/tmp/b.gguf"));
        SEPPIA_TEST_NEAR(opt.edit.control_vectors[1].scale, 1.0f, 1e-6f);
        SEPPIA_TEST_EQ(opt.edit.control_vectors[2].path.string(), std::string(R"(C:\vecs\c.gguf)"));
        SEPPIA_TEST_NEAR(opt.edit.control_vectors[2].scale, -0.75f, 1e-6f);
        SEPPIA_TEST_EQ(opt.edit.control_layer_start, 8);
        SEPPIA_TEST_EQ(opt.edit.control_layer_end, 32);
    }
}

void test_ple_io_and_cache_cli_and_env() {
    SEPPIA_TEST_CHECK(parse_ple_io("--ple-io", "auto") == PleIoPreference::auto_pick);
    SEPPIA_TEST_CHECK(parse_ple_io("--ple-io", "DIRECT") == PleIoPreference::direct);
    SEPPIA_TEST_CHECK(parse_ple_io("--ple-io", "mmap") == PleIoPreference::mmap);
    SEPPIA_TEST_CHECK(parse_ple_io("--ple-io", "ram") == PleIoPreference::ram);
    SEPPIA_TEST_THROWS(parse_ple_io("--ple-io", "bogus"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ple_io("--ple-io", ""), std::invalid_argument);

    SEPPIA_TEST_CHECK(!parse_ple_cache("--ple-cache", "auto").has_value());
    SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", "off").value(), std::size_t{0});
    SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", "none").value(), std::size_t{0});
    SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", "0").value(), std::size_t{0});
    SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", "512").value(), std::size_t{512} << 20);
    SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", "512mb").value(), std::size_t{512} << 20);
    SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", "1gb").value(), std::size_t{1} << 30);
    SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", "2gb").value(), std::size_t{2} << 30);
    SEPPIA_TEST_THROWS(parse_ple_cache("--ple-cache", "bogus"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ple_cache("--ple-cache", ""), std::invalid_argument);

    {
        test::ScopedEnv e_io("SEPPIA_PLE_IO", "direct");
        test::ScopedEnv e_cache("SEPPIA_PLE_CACHE", "1gb");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(env_opt.ple_io == PleIoPreference::direct);
        SEPPIA_TEST_CHECK(env_opt.ple_cache_bytes.has_value());
        SEPPIA_TEST_EQ(*env_opt.ple_cache_bytes, std::size_t{1} << 30);

        const Options cli_opt = parse_engine_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(cli_opt.ple_io == PleIoPreference::direct);
        SEPPIA_TEST_EQ(cli_opt.ple_cache_bytes.value_or(0), std::size_t{1} << 30);

        const Options cli_override =
            parse_engine_args({"seppia", "model", "--ple-io", "mmap", "--ple-cache", "off"});
        SEPPIA_TEST_CHECK(cli_override.ple_io == PleIoPreference::mmap);
        SEPPIA_TEST_CHECK(cli_override.ple_cache_bytes.has_value());
        SEPPIA_TEST_EQ(*cli_override.ple_cache_bytes, std::size_t{0});
    }
    {
        test::ScopedEnv e_io("SEPPIA_PLE_IO", "ram");
        test::ScopedEnv e_cache("SEPPIA_PLE_CACHE", "0");
        const Options cli_auto =
            parse_engine_args({"seppia", "model", "--ple-io", "direct", "--ple-cache", "auto"});
        SEPPIA_TEST_CHECK(cli_auto.ple_io == PleIoPreference::direct);
        SEPPIA_TEST_CHECK(!cli_auto.ple_cache_bytes.has_value());
    }
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--ple-io", "invalid"}),
                       cli::ArgError);
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--ple-cache", "invalid"}),
                       std::invalid_argument);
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
    });
}
