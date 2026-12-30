#include "cli/args.h"
#include "cli/doctor.h"
#include "cli/models_preset.h"
#include "cli/ppl_eval.h"
#include "cli/logits_eval.h"
#include "core/log.h"
#include "core/os.h"
#include "engine/options.h"
#include "gguf_writer.h"
#include "models/common/registry.h"
#include "seppia/gpu.h"
#include "seppia/weights_policy.h"
#include "serve/telemetry.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

struct ArgvBuf {
    std::vector<std::string> storage;
    std::vector<char*> argv;

    explicit ArgvBuf(std::initializer_list<std::string_view> args) {
        storage.reserve(args.size());
        for (std::string_view s : args) storage.emplace_back(s);
        argv.reserve(storage.size());
        for (std::string& s : storage) argv.push_back(s.data());
    }

    int argc() const noexcept { return static_cast<int>(argv.size()); }
    char** data() noexcept { return argv.data(); }
};

void write_minimal_gguf(const std::filesystem::path& path, bool with_tokenizer = false,
                        bool with_chat_template = false) {
    test::GgufWriter w;
    uint64_t kv_count = 1;
    if (with_tokenizer) kv_count += 2;
    if (with_chat_template) kv_count += 1;
    w.header(0, kv_count);
    w.kv_str("general.architecture", "qwen3");
    if (with_tokenizer) {
        w.kv_str("tokenizer.ggml.model", "gpt2");
        const std::vector<std::string> toks = {"<pad>", "hi"};
        w.kv_str_array("tokenizer.ggml.tokens", toks);
    }
    if (with_chat_template) {
        w.kv_str("tokenizer.chat_template", "{{ messages[0].content }}");
    }
    w.write_to(path);
}

void test_validate_and_ppl_option_shaping() {
    Options base{};
    base.model_path = "/tmp/fake-model";
    base.overrides.drafter = spec::Kind::hybrid;
    base.drafter.weights_path = "/tmp/fake-drafter";
    base.drafter.suffix_corpus_path = "/tmp/fake-corpus.jsonl";
    base.overrides.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 0};

    const Options phase2 = cli::make_phase2_logits_options(base);
    SEPPIA_TEST_CHECK(phase2.overrides.drafter.has_value());
    SEPPIA_TEST_EQ(*phase2.overrides.drafter, spec::Kind::none);
    SEPPIA_TEST_CHECK(!phase2.drafter.weights_path.has_value());
    SEPPIA_TEST_CHECK(!phase2.drafter.suffix_corpus_path.has_value());
    SEPPIA_TEST_CHECK(phase2.overrides.ctx.has_value());
    SEPPIA_TEST_EQ(phase2.overrides.ctx->mode, mem::CtxMode::auto_fit);

    const mem::CtxLimit auto_ctx = cli::plan_path_ctx(base, 512, 64);
    SEPPIA_TEST_EQ(auto_ctx.mode, mem::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(auto_ctx.tokens, 4096);

    Options fixed_base = base;
    fixed_base.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 256};
    const mem::CtxLimit expanded_ctx = cli::plan_path_ctx(fixed_base, 512, 64);
    SEPPIA_TEST_EQ(expanded_ctx.mode, mem::CtxMode::fixed);
    SEPPIA_TEST_EQ(expanded_ctx.tokens, 4096);

    const Options ppl_default = cli::ppl_eval::make_ppl_options(base, false, false);
    SEPPIA_TEST_CHECK(ppl_default.overrides.drafter.has_value());
    SEPPIA_TEST_EQ(*ppl_default.overrides.drafter, spec::Kind::none);
    SEPPIA_TEST_EQ(ppl_default.overrides.vision_preference, gpu::VisionPreference::off);

    Options with_vp = base;
    with_vp.vision_path = "/tmp/custom-mmproj.gguf";
    const Options ppl_vision_path = cli::ppl_eval::make_ppl_options(with_vp, false, true);
    SEPPIA_TEST_EQ(ppl_vision_path.overrides.vision_preference, gpu::VisionPreference::auto_pick);
    SEPPIA_TEST_CHECK(ppl_vision_path.vision_path.has_value());
    SEPPIA_TEST_EQ(*ppl_vision_path.vision_path, *with_vp.vision_path);

    const Options ppl_env_vp = cli::ppl_eval::make_ppl_options(with_vp, false, false);
    SEPPIA_TEST_EQ(ppl_env_vp.overrides.vision_preference, gpu::VisionPreference::auto_pick);
    SEPPIA_TEST_CHECK(ppl_env_vp.vision_path.has_value());
    SEPPIA_TEST_EQ(*ppl_env_vp.vision_path, *with_vp.vision_path);
}

void test_validate_logits_bounds_and_binary_header() {
    {
        const Json golden = {
            {"logsumexp", 3.5},
            {"top_ids", {0, 1, 99}},
            {"top_logits", {1.0f, 2.0f, 3.0f}},
        };
        const std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f};
        SEPPIA_TEST_THROWS((void)cli::logits::compare_logits(golden, logits), std::out_of_range);
    }
    {
        const Json golden = {
            {"logsumexp", 3.5},
            {"top_ids", {-1, 1}},
            {"top_logits", {1.0f, 2.0f}},
        };
        const std::vector<float> logits = {1.0f, 2.0f, 3.0f};
        SEPPIA_TEST_THROWS((void)cli::logits::compare_logits(golden, logits), std::out_of_range);
    }
    {
        const std::vector<float> logits = {1.0f, 4.0f, 2.0f, 0.5f};
        double sum_exp = 0.0;
        for (float v : logits) sum_exp += std::exp(static_cast<double>(v) - 4.0);
        const Json golden = {
            {"logsumexp", 4.0 + std::log(sum_exp)},
            {"top_ids", {1, 2, 0}},
            {"top_logits", {4.0f, 2.0f, 1.0f}},
        };
        const cli::StageMetrics m = cli::logits::compare_logits(golden, logits);
        SEPPIA_TEST_CHECK(m.top1);
        SEPPIA_TEST_CHECK(m.max_diff < 1e-6);
    }

    auto write_u64 = [](std::string& buf, uint64_t v) {
        const std::size_t off = buf.size();
        buf.resize(off + sizeof(v));
        std::memcpy(buf.data() + off, &v, sizeof(v));
    };

    {
        std::string raw = "BADMAGIC";
        write_u64(raw, 2);
        raw += "{}";
        std::istringstream in(raw, std::ios::binary);
        SEPPIA_TEST_THROWS((void)cli::read_logits_binary_header(in), std::runtime_error);
    }
    {
        std::string raw(cli::k_logits_magic.data(), cli::k_logits_magic.size());
        write_u64(raw, cli::k_max_logits_header_bytes + 1);
        std::istringstream in(raw, std::ios::binary);
        SEPPIA_TEST_THROWS((void)cli::read_logits_binary_header(in), std::runtime_error);
    }
    {
        std::string raw(cli::k_logits_magic.data(), cli::k_logits_magic.size());
        write_u64(raw, 64);
        raw += "{}";
        std::istringstream in(raw, std::ios::binary);
        SEPPIA_TEST_THROWS((void)cli::read_logits_binary_header(in), std::runtime_error);
    }
    {
        std::string raw(cli::k_logits_magic.data(), cli::k_logits_magic.size());
        const std::string body = R"({"vocab_size":0})";
        write_u64(raw, body.size());
        raw += body;
        std::istringstream in(raw, std::ios::binary);
        SEPPIA_TEST_THROWS((void)cli::read_logits_binary_header(in), std::runtime_error);
    }
    {
        std::string raw(cli::k_logits_magic.data(), cli::k_logits_magic.size());
        const std::string body = R"({"vocab_size":1024,"cases":[]})";
        write_u64(raw, body.size());
        raw += body;
        std::istringstream in(raw, std::ios::binary);
        const cli::LogitsBinaryHeader h = cli::read_logits_binary_header(in);
        SEPPIA_TEST_EQ(h.vocab_size, std::size_t{1024});
        SEPPIA_TEST_CHECK(h.doc.contains("cases"));
    }
}

void test_doctor_mmproj_and_split_gguf_checks() {
    test::TempDir tmp("wave_r3_doctor");

    const auto mm_dir = tmp.child("mm_rank");
    std::filesystem::create_directories(mm_dir);
    write_minimal_gguf(mm_dir / "model-q4.gguf", true, true);
    write_minimal_gguf(mm_dir / "custom-mmproj-q8_0.gguf");
    write_minimal_gguf(mm_dir / "custom-mmproj-bf16.gguf");
    write_minimal_gguf(mm_dir / "custom-mmproj-f16.gguf");
    const cli::doctor::ModelReport r_mm = cli::doctor::probe_model(mm_dir / "model-q4.gguf");
    SEPPIA_TEST_CHECK(r_mm.has_tokenizer);
    SEPPIA_TEST_EQ(r_mm.chat_template, std::string("gguf"));
    SEPPIA_TEST_EQ(r_mm.mmproj_path, mm_dir / "custom-mmproj-bf16.gguf");
    SEPPIA_TEST_CHECK(r_mm.error.empty());

    const auto split_dir = tmp.child("split_missing");
    std::filesystem::create_directories(split_dir);
    write_minimal_gguf(split_dir / "big-00001-of-00002.gguf", false, false);
    const cli::doctor::ModelReport r_split =
        cli::doctor::probe_model(split_dir / "big-00001-of-00002.gguf");
    SEPPIA_TEST_CHECK(!r_split.has_tokenizer);
    SEPPIA_TEST_EQ(r_split.chat_template, std::string("builtin"));
    SEPPIA_TEST_CHECK(r_split.error.find("00002-of-00002") != std::string::npos);
}

void test_serve_env_fail_fast_and_dead_combos() {
    auto parse_serve = [](std::initializer_list<std::string_view> args) {
        ArgvBuf buf(args);
        cli::ServeFlags f{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        const cli::ServeEnvConfig env = cli::resolve_serve_env(ap, f);
        cli::check_flags(ap, f, 4096);
        return std::pair{std::move(f), std::move(env)};
    };

    {
        test::ScopedEnv listen("SEPPIA_LISTEN", "127.0.0.1:notaport");
        SEPPIA_TEST_THROWS((void)parse_serve({"seppia", "/tmp/m"}), std::invalid_argument);
    }
    {
        test::ScopedEnv key("SEPPIA_API_KEY", "   \t  ");
        SEPPIA_TEST_THROWS((void)parse_serve({"seppia", "/tmp/m"}), std::invalid_argument);
    }
    {
        test::ScopedEnv akey("SEPPIA_ADMIN_API_KEY", "  ");
        SEPPIA_TEST_THROWS((void)parse_serve({"seppia", "/tmp/m"}), std::invalid_argument);
    }
    {
        test::ScopedEnv cors("SEPPIA_CORS_ORIGIN", "https://good.example\r\nX-Inject: 1");
        SEPPIA_TEST_THROWS((void)parse_serve({"seppia", "/tmp/m"}), std::invalid_argument);
    }
    {
        test::ScopedEnv lang("SEPPIA_LANG", "klingon");
        SEPPIA_TEST_THROWS((void)parse_serve({"seppia", "/tmp/m"}), std::invalid_argument);
    }
    {
        test::ScopedEnv lang("SEPPIA_LANG", "en");
        auto [f, env] = parse_serve({"seppia", "/tmp/m"});
        SEPPIA_TEST_EQ(env.resolved_lang, std::string("en"));
    }

    SEPPIA_TEST_THROWS(
        (void)parse_serve({"seppia", "/tmp/m", "--admin-host", "0.0.0.0"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)parse_serve({"seppia", "--model", "a=/tmp/a", "--model-id", "x"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)parse_serve({"seppia", "/tmp/m", "--zdr", "--kv-host-budget", "4G"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)parse_serve({"seppia", "/tmp/m", "--zdr", "--kv-disk", "/tmp/kvd"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)parse_serve({"seppia", "/tmp/m", "--zdr", "--checkpoint-slots", "4"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)parse_serve({"seppia", "/tmp/m", "--zdr", "--cache-isolation", "shared"}),
        std::invalid_argument);

    {
        cli::BenchFlags bf{};
        cli::ArgParser ap("seppia bench", "test");
        cli::add_flags(ap, bf);
        ArgvBuf bad_mixed({"seppia", "/tmp/m", "--mixed-prefill"});
        ap.parse_or_throw(bad_mixed.argc(), bad_mixed.data());
        SEPPIA_TEST_THROWS(cli::check_flags(bf), std::invalid_argument);
    }
    {
        cli::BenchFlags bf{};
        cli::ArgParser ap("seppia bench", "test");
        cli::add_flags(ap, bf);
        ArgvBuf bad_conc({"seppia", "/tmp/m", "--concurrency", "4,abc"});
        ap.parse_or_throw(bad_conc.argc(), bad_conc.data());
        SEPPIA_TEST_THROWS(cli::check_flags(bf), std::invalid_argument);
    }
    {
        cli::BenchFlags bf{};
        cli::ArgParser ap("seppia bench", "test");
        cli::add_flags(ap, bf);
        ArgvBuf bad_eff({"seppia", "/tmp/m", "--effort", "ultra"});
        ap.parse_or_throw(bad_eff.argc(), bad_eff.data());
        SEPPIA_TEST_THROWS(cli::check_flags(bf), std::invalid_argument);
    }
    {
        cli::ValidateFlags vf{};
        cli::ArgParser ap("seppia validate", "test");
        cli::add_flags(ap, vf);
        ArgvBuf bad_eff({"seppia", "/tmp/m", "--effort", "turbo"});
        ap.parse_or_throw(bad_eff.argc(), bad_eff.data());
        SEPPIA_TEST_THROWS(cli::check_flags(ap, vf), std::invalid_argument);
    }
    {
        cli::WarmupFlags wf{};
        cli::ArgParser ap("seppia warmup", "test");
        cli::add_flags(ap, wf);
        ArgvBuf bad_eff({"seppia", "/tmp/m", "--effort", "bogus"});
        ap.parse_or_throw(bad_eff.argc(), bad_eff.data());
        SEPPIA_TEST_THROWS(cli::check_flags(ap, wf, Options{}), std::invalid_argument);
    }
}

void test_off_tokens_budgets_xdg_vision_scales_and_idle_reclaim() {
    auto build_opts = [](std::initializer_list<std::string_view> args,
                         bool default_kv_disk = false) {
        ArgvBuf buf(args);
        cli::EngineFlags f{};
        cli::ArgParser ap("seppia", "test");
        cli::add_engine_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        return cli::build_engine_options(ap, f, default_kv_disk);
    };

    for (std::string_view off_tok : {"off", "none", "0", "false", "  OFF  ", "\tFalse\n"}) {
        SEPPIA_TEST_CHECK(engine::is_off_token(off_tok));
        const std::string tok(off_tok);
        const Options opt = build_opts({"seppia", "/tmp/m", "--kv-disk", tok}, true);
        SEPPIA_TEST_CHECK(!opt.tier.disk_dir.has_value());
        const Options opt_b = build_opts({"seppia", "/tmp/m", "--kv-host-budget", tok});
        SEPPIA_TEST_EQ(opt_b.tier.host_budget_bytes, std::size_t{0});
    }

    SEPPIA_TEST_THROWS(
        (void)build_opts({"seppia", "/tmp/m", "--vram-budget", "99999999999999G"}),
        std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)build_opts({"seppia", "/tmp/m", "--kv-host-budget", "99999999999999G"}),
        std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)build_opts({"seppia", "/tmp/m", "--kv-disk-budget", "99999999999999G"}),
        std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)build_opts({"seppia", "/tmp/m", "--moe-host-budget", "99999999999999G"}),
        std::invalid_argument);

    {
        const Options opt = build_opts(
            {"seppia", "/tmp/m", "--kv-pool-tokens", "65536", "--kv-pool-floor-tokens", "4096"});
        SEPPIA_TEST_CHECK(opt.kv_pool_tokens.has_value());
        SEPPIA_TEST_EQ(*opt.kv_pool_tokens, 65536);
        SEPPIA_TEST_EQ(opt.kv_pool_floor_tokens, 4096);
        const Options opt_off = build_opts({"seppia", "/tmp/m", "--kv-pool-tokens", "off"});
        SEPPIA_TEST_CHECK(!opt_off.kv_pool_tokens.has_value());
        SEPPIA_TEST_THROWS(
            (void)build_opts({"seppia", "/tmp/m", "--kv-pool-floor-tokens", "-1"}),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            (void)build_opts({"seppia", "/tmp/m", "--kv-pool-tokens", "8"}),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            (void)build_opts(
                {"seppia", "/tmp/m", "--kv-pool-tokens", "1024", "--kv-pool-floor-tokens", "2048"}),
            std::invalid_argument);
    }

    {
        test::TempDir tmp("wave_r3_xdg");
        const auto xdg = tmp.child("xdg_cache");
        test::ScopedEnv clear_dir("SEPPIA_KV_DISK_DIR", nullptr);
        test::ScopedEnv set_xdg("XDG_CACHE_HOME", xdg.string().c_str());
        test::ScopedEnv clear_home("HOME", "");
        test::ScopedEnv clear_up("USERPROFILE", "");
        const std::filesystem::path resolved = cli::default_kv_disk_dir();
        SEPPIA_TEST_CHECK(resolved.is_absolute());
        SEPPIA_TEST_EQ(resolved, xdg / "seppia" / "kv");

        test::ScopedEnv set_auto("SEPPIA_KV_DISK_DIR", "auto");
        const Options opt_auto = build_opts({"seppia", "/tmp/m"}, true);
        SEPPIA_TEST_CHECK(opt_auto.tier.disk_dir.has_value());
        SEPPIA_TEST_EQ(*opt_auto.tier.disk_dir, xdg / "seppia" / "kv");
    }
    {
        test::ScopedEnv clear_dir("SEPPIA_KV_DISK_DIR", nullptr);
        test::ScopedEnv clear_xdg("XDG_CACHE_HOME", "");
        test::ScopedEnv clear_home("HOME", "");
        test::ScopedEnv clear_up("USERPROFILE", "");
        test::ScopedEnv clear_hd("HOMEDRIVE", "");
        test::ScopedEnv clear_hp("HOMEPATH", "");
        SEPPIA_TEST_THROWS((void)cli::default_kv_disk_dir(), std::invalid_argument);
    }

    SEPPIA_TEST_THROWS((void)build_opts({"seppia", "/tmp/m", "--vision=TYPO"}), std::invalid_argument);
    SEPPIA_TEST_THROWS(
        (void)build_opts({"seppia", "/tmp/m", "--vision", "off", "--vision-path", "/tmp/mm.gguf"}),
        std::invalid_argument);

    {
        ArgvBuf buf({"seppia", "--model", "a=/tmp/a.gguf", "--vision", "/tmp/mmproj.gguf"});
        cli::ServeFlags f{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        SEPPIA_TEST_EQ(f.engine.model, std::string(""));
        SEPPIA_TEST_EQ(f.models.size(), std::size_t{1});
        SEPPIA_TEST_EQ(f.engine.vision, std::string("/tmp/mmproj.gguf"));
    }

    {
        const engine::PathWithScale p_win = engine::parse_scale_suffix("--lora", R"(C:\adapters\foo.gguf)");
        SEPPIA_TEST_EQ(p_win.path.string(), std::string(R"(C:\adapters\foo.gguf)"));
        SEPPIA_TEST_CHECK(std::abs(p_win.scale - 1.0f) < 1e-6f);
        SEPPIA_TEST_CHECK(!p_win.has_scale);

        const engine::PathWithScale p_scaled = engine::parse_scale_suffix("--lora", R"(D:\adapters\bar.gguf:0.5)");
        SEPPIA_TEST_EQ(p_scaled.path.string(), std::string(R"(D:\adapters\bar.gguf)"));
        SEPPIA_TEST_CHECK(std::abs(p_scaled.scale - 0.5f) < 1e-6f);
        SEPPIA_TEST_CHECK(p_scaled.has_scale);

        SEPPIA_TEST_THROWS((void)engine::parse_scale_suffix("--lora", "foo.gguf:abc"),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)build_opts({"seppia", "/tmp/m", "--lora", "foo.gguf:abc"}),
                           std::invalid_argument);
    }

    {
        const Options def = build_opts({"seppia", "/tmp/m"});
        SEPPIA_TEST_EQ(def.kv_idle_reclaim_ms, 60000);

        const Options dis = build_opts({"seppia", "/tmp/m", "--kv-idle-reclaim-ms", "0"});
        SEPPIA_TEST_EQ(dis.kv_idle_reclaim_ms, 0);

        SEPPIA_TEST_THROWS((void)build_opts({"seppia", "/tmp/m", "--kv-idle-reclaim-ms", "-1"}),
                           std::invalid_argument);

        test::ScopedEnv idle_env("SEPPIA_KV_IDLE_RECLAIM_MS", "1250");
        const Options from_env = build_opts({"seppia", "/tmp/m"});
        SEPPIA_TEST_EQ(from_env.kv_idle_reclaim_ms, 1250);
    }

    {
        SEPPIA_TEST_THROWS(
            (void)build_opts({"seppia", "/tmp/m", "--cache-isolation", "off", "--kv-host-budget",
                              "2G"}),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            (void)build_opts({"seppia", "/tmp/m", "--cache-isolation", "off", "--checkpoint-slots",
                              "4"}),
            std::invalid_argument);
    }
}

void test_layer_policy_over_24_layers() {
    ArgvBuf buf({"seppia", "/tmp/m", "--layer-policy", "l30:fp8,l40-50:int8"});
    cli::EngineFlags f{};
    cli::ArgParser ap("seppia", "test");
    cli::add_engine_flags(ap, f);
    ap.parse_or_throw(buf.argc(), buf.data());
    const Options opt = cli::build_engine_options(ap, f, false);
    SEPPIA_TEST_CHECK(opt.layer_policy_spec.has_value());
    SEPPIA_TEST_EQ(*opt.layer_policy_spec, std::string("l30:fp8,l40-50:int8"));

    ModelConfig cfg61{};
    cfg61.num_layers = 61;
    gpu::Facts f4090{};
    f4090.cc_major = 8;
    f4090.cc_minor = 9;
    f4090.sms = 128;
    f4090.vram_bytes = std::size_t{24} << 30;
    f4090.has_fp8 = true;
    const engine::ResolvedOptions res = engine::resolve_options(opt, f4090, cfg61);
    const weights::Policy pol =
        engine::resolve_weight_policy(res.options, res.profile.precision.dense, false, cfg61);
    SEPPIA_TEST_EQ(pol.num_layers(), 61);
    SEPPIA_TEST_EQ(pol.wproj[30], weights::QuantFormat::fp8);
    SEPPIA_TEST_EQ(pol.wproj[45], weights::QuantFormat::int8);
    SEPPIA_TEST_EQ(pol.wo[45], weights::QuantFormat::int8);
}

void test_zdr_central_logging_suppression() {
    struct Guard {
        Guard() {
            log::set_sink(nullptr);
            log::set_entry_sink(nullptr);
            log::set_zdr(false);
            log::init(log::Level::info);
            log::clear_recent();
        }
        ~Guard() {
            log::set_sink(nullptr);
            log::set_entry_sink(nullptr);
            log::set_zdr(false);
            log::clear_recent();
        }
    } guard;

    int legacy_hits = 0;
    int entry_hits = 0;
    log::set_sink([&](std::string_view, std::string_view) { ++legacy_hits; });
    log::set_entry_sink([&](const log::Entry&) { ++entry_hits; });

    log::set_zdr(true);
    {
        log::Scope ctx(log::Fields{
            .request_id = "req-secret-42",
            .trace_id = "deadbeefdeadbeefdeadbeefdeadbeef",
            .span_id = "0123456789abcdef",
            .model = "private-model",
        });
        log::emit("req", "prompt_tokens=999 secret=abc");
        log::info("user prompt failure");
        log::warn("user prompt warning");
        log::error("user prompt error");
        log::record("ERROR", "user prompt record");
        log::progress("req", "pct=50");
    }

    SEPPIA_TEST_EQ(legacy_hits, 0);
    SEPPIA_TEST_EQ(entry_hits, 0);
    SEPPIA_TEST_CHECK(log::recent(64).empty());

    log::info("boot ready message outside request scope");
    SEPPIA_TEST_EQ(entry_hits, 1);
    SEPPIA_TEST_EQ(log::recent(64).size(), std::size_t{1});
}

void test_multimodel_sampling_zdr_precedence_hud_and_help() {
    test::TempDir tmp("wave_r3_catalog");
    const auto mdir = tmp.child("m_custom");
    std::filesystem::create_directories(mdir);
    test::write_text_file(
        mdir / "config.json",
        R"({"model_type":"qwen3_5","hidden_size":1024,"num_hidden_layers":4,
            "num_attention_heads":8,"num_key_value_heads":2,"head_dim":128,
            "intermediate_size":2048,"vocab_size":1024})");
    test::write_text_file(
        mdir / "generation_config.json",
        R"({"temperature":0.42,"top_p":0.88,"top_k":33})");

    {
        ArgvBuf buf({"seppia", "--model", "m=" + mdir.string()});
        cli::ServeFlags f{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        const Options base = cli::build_engine_options(ap, f.engine, true);
        const serve::ModelSpec spec = cli::parse_model_cli_spec(f.models[0], ap, f, base);
        SEPPIA_TEST_CHECK(std::abs(spec.sampling_defaults.temperature - 0.42f) < 1e-4f);
        SEPPIA_TEST_CHECK(std::abs(spec.sampling_defaults.top_p - 0.88f) < 1e-4f);
        SEPPIA_TEST_EQ(spec.sampling_defaults.top_k, 33);
    }

    {
        const auto cfg_path = tmp.child("models.json");
        test::write_text_file(cfg_path,
                              Json({{"models",
                                     Json::array({{{"id", "mc"}, {"path", mdir.string()}}})}})
                                  .dump());
        ArgvBuf buf({"seppia", "--models-config", cfg_path.string()});
        cli::ServeFlags f{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        const Options base = cli::build_engine_options(ap, f.engine, true);
        const auto specs = cli::load_models_config_file(f.models_config, ap, f, base);
        SEPPIA_TEST_EQ(specs.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(std::abs(specs[0].sampling_defaults.temperature - 0.42f) < 1e-4f);
        SEPPIA_TEST_CHECK(std::abs(specs[0].sampling_defaults.top_p - 0.88f) < 1e-4f);
        SEPPIA_TEST_EQ(specs[0].sampling_defaults.top_k, 33);

        SEPPIA_TEST_THROWS((void)cli::parse_model_cli_spec("  =/tmp/m", ap, f, base),
                           std::invalid_argument);
        for (const std::string& bad_json : {
                 Json({{"models", Json::array({{{"id", " "}, {"path", mdir.string()}}})}}).dump(),
                 Json({{"models", Json::array({{{"id", "a"}, {"path", mdir.string()}, {"cards", Json::array()}}})}}).dump(),
                 Json({{"models", Json::array({{{"id", "a"}, {"path", mdir.string()}, {"cards", {-1}}}})}}).dump(),
                 Json({{"models", Json::array({{{"id", "a"}, {"path", mdir.string()}, {"device", -1}}})}}).dump(),
                 Json({{"models", Json::array({{{"id", "dup"}, {"path", mdir.string()}}, {{"id", "dup"}, {"path", mdir.string()}}})}}).dump(),
             }) {
            const auto bad_cfg = tmp.child("bad_models.json");
            test::write_text_file(bad_cfg, bad_json);
            SEPPIA_TEST_THROWS((void)cli::load_models_config_file(bad_cfg.string(), ap, f, base),
                               std::invalid_argument);
        }
    }

    {
        const std::string ini =
            "[*]\n"
            "kv-host-budget = 4G\n"
            "chat-template = builtin\n"
            "[m1]\n"
            "model = " +
            mdir.string() + "\n";
        const cli::PresetFile pf = cli::parse_preset_ini(ini);
        ArgvBuf buf({"seppia", "--zdr"});
        cli::ServeFlags f{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        const cli::PresetPlan plan = cli::resolve_preset(pf, ap);
        const auto zspecs = cli::plan_preset_specs(plan, ap, {"--zdr"}, true);
        SEPPIA_TEST_EQ(zspecs.size(), std::size_t{1});
        SEPPIA_TEST_EQ(zspecs[0].engine_options.tier.host_budget_bytes, std::size_t{0});
        SEPPIA_TEST_CHECK(!zspecs[0].engine_options.tier.disk_dir.has_value());
        SEPPIA_TEST_EQ(zspecs[0].engine_options.checkpoint_slots.value_or(-1), 0);
        SEPPIA_TEST_EQ(zspecs[0].engine_options.cache_isolation, tier::CacheIsolation::off);
        SEPPIA_TEST_EQ(zspecs[0].chat_template_override, std::string("builtin"));
    }

    {
        const auto tmpl_file = tmp.child("override.jinja");
        test::write_text_file(tmpl_file, "{{ messages[0].content }}");

        auto parse_check = [](std::initializer_list<std::string_view> args) {
            ArgvBuf buf(args);
            cli::ServeFlags f{};
            cli::ArgParser ap("seppia serve", "test");
            cli::add_flags(ap, f);
            ap.parse_or_throw(buf.argc(), buf.data());
            cli::check_flags(ap, f, 4096);
            return f;
        };
        const std::string tmpl_utf8 = os::path_utf8(tmpl_file);
        const std::string missing_utf8 = os::path_utf8(tmp.child("no_such.jinja"));
        SEPPIA_TEST_EQ(parse_check({"seppia", "/tmp/m", "--chat-template", "builtin"}).chat_template,
                       std::string("builtin"));
        SEPPIA_TEST_EQ(parse_check({"seppia", "/tmp/m", "--chat-template", tmpl_utf8}).chat_template,
                       tmpl_utf8);
        SEPPIA_TEST_THROWS((void)parse_check({"seppia", "/tmp/m", "--chat-template", "   "}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_check({"seppia", "/tmp/m", "--chat-template", missing_utf8}),
                           std::invalid_argument);

        ArgvBuf buf({"seppia", "--model", "m=" + mdir.string(), "--chat-template", "builtin"});
        cli::ServeFlags f{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        const Options base = cli::build_engine_options(ap, f.engine, true);
        const serve::ModelSpec cli_spec = cli::parse_model_cli_spec(f.models[0], ap, f, base);
        SEPPIA_TEST_EQ(cli_spec.chat_template_override, std::string("builtin"));

        const auto cfg_path = tmp.child("models_tmpl.json");
        test::write_text_file(
            cfg_path,
            Json({{"models", Json::array({{{"id", "mt"},
                                           {"path", mdir.string()},
                                           {"chat_template", tmpl_utf8}}})}})
                .dump());
        const auto cfg_specs = cli::load_models_config_file(cfg_path.string(), ap, f, base);
        SEPPIA_TEST_EQ(cfg_specs.size(), std::size_t{1});
        SEPPIA_TEST_EQ(cfg_specs[0].chat_template_override, tmpl_utf8);

        const auto bad_cfg_path = tmp.child("models_bad_tmpl.json");
        test::write_text_file(
            bad_cfg_path,
            Json({{"models", Json::array({{{"id", "mt"},
                                           {"path", mdir.string()},
                                           {"chat_template", "  "}}})}})
                .dump());
        SEPPIA_TEST_THROWS((void)cli::load_models_config_file(bad_cfg_path.string(), ap, f, base),
                           std::invalid_argument);
    }

    {
        std::vector<serve::ModelSnapshot> snaps(2);
        snaps[0].id = "cold";
        snaps[0].phase = serve::ModelPhase::unloaded;
        snaps[0].device_indices = {0};
        snaps[1].id = "hot";
        snaps[1].phase = serve::ModelPhase::ready;
        snaps[1].device_indices = {2, 3};
        LiveStats ls{};
        ls.model_id = "hot";
        ls.gpu_pci_bus_id = "0000:81:00.0";
        snaps[1].live = ls;

        const cli::HudTarget ht = cli::pick_hud_target(snaps, "fallback", 0);
        SEPPIA_TEST_EQ(ht.model_id, std::string("hot"));
        SEPPIA_TEST_EQ(ht.device_index, 2);
        SEPPIA_TEST_CHECK(ht.live.has_value());
        SEPPIA_TEST_EQ(ht.live->gpu_pci_bus_id, std::string("0000:81:00.0"));
    }

    {
        cli::ServeFlags f{};
        cli::ArgParser ap("seppia serve", "test");
        cli::add_flags(ap, f);
        const std::string help_txt = ap.help(true);
        SEPPIA_TEST_CHECK(help_txt.find("mutually exclusive with") != std::string::npos);
        SEPPIA_TEST_CHECK(help_txt.find("--models-preset") != std::string::npos);
    }

    {
        const std::vector<std::string> ids = {"0000:01:00.0", "0000:81:00.0"};
        serve::telemetry::set_device_pci_bus_ids(ids);
        SEPPIA_TEST_EQ(serve::telemetry::device_pci_bus_id(0).value_or(""),
                       std::string("0000:01:00.0"));
        SEPPIA_TEST_EQ(serve::telemetry::device_pci_bus_id(1).value_or(""),
                       std::string("0000:81:00.0"));
        SEPPIA_TEST_CHECK(!serve::telemetry::device_pci_bus_id(2).has_value());
        serve::telemetry::set_device_pci_bus_ids({});
    }
}

void test_args_cpp_uses_utf8_path_conversion() {
    {
        const std::string utf8_model = "/tmp/モデル/weights_é";
        const std::string utf8_vision = "/tmp/モデル/mmproj_é.gguf";
        const std::string utf8_ple = "/tmp/モデル/ple_é";
        const std::string utf8_qdir = "/tmp/モデル/qdir_é";
        ArgvBuf buf({"seppia", utf8_model, "--vision-path", utf8_vision, "--ple-path", utf8_ple,
                     "--quant-override-dir", utf8_qdir});
        cli::EngineFlags f{};
        cli::ArgParser ap("seppia", "test");
        cli::add_engine_flags(ap, f);
        ap.parse_or_throw(buf.argc(), buf.data());
        const Options opt = cli::build_engine_options(ap, f, false);
        SEPPIA_TEST_EQ(os::path_utf8(opt.model_path), utf8_model);
        SEPPIA_TEST_EQ(os::path_utf8(*opt.vision_path), utf8_vision);
        SEPPIA_TEST_EQ(os::path_utf8(*opt.ple_path), utf8_ple);
        SEPPIA_TEST_EQ(os::path_utf8(*opt.weight_overrides.quant_override_dir), utf8_qdir);
    }

    const std::filesystem::path args_src =
        std::filesystem::path(SEPPIA_SOURCE_DIR) / "src" / "cli" / "args.cpp";
    std::ifstream in(args_src);
    SEPPIA_TEST_CHECK(in.good());
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    SEPPIA_TEST_CHECK(text.find("os::path_from_utf8(f.model)") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("os::path_from_utf8(f.vision_path)") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("os::path_from_utf8(f.ple_path)") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("os::path_from_utf8(f.qcache_dir)") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("os::path_from_utf8(f.quant_override_dir)") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("opt.model_path = f.model;") == std::string::npos);
    SEPPIA_TEST_CHECK(text.find("opt.vision_path = f.vision_path;") == std::string::npos);
    SEPPIA_TEST_CHECK(text.find("opt.ple_path = f.ple_path;") == std::string::npos);
    SEPPIA_TEST_CHECK(text.find("qc.dir = f.qcache_dir;") == std::string::npos);
}

}  // namespace

int main() {
    return seppia::test::run("cli_subcommands_contract", [] {
        test_validate_and_ppl_option_shaping();
        test_validate_logits_bounds_and_binary_header();
        test_doctor_mmproj_and_split_gguf_checks();
        test_serve_env_fail_fast_and_dead_combos();
        test_off_tokens_budgets_xdg_vision_scales_and_idle_reclaim();
        test_layer_policy_over_24_layers();
        test_zdr_central_logging_suppression();
        test_multimodel_sampling_zdr_precedence_hud_and_help();
        test_args_cpp_uses_utf8_path_conversion();
    });
}
