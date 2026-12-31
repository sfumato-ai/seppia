#include "cli/args.h"
#include "cli/banner.h"
#include "cli/doctor.h"
#include "cli/args.h"
#include "engine/options.h"
#include "cli/sfumato_ui.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "spec/gate.h"
#include "seppia/spec.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "mem/plan.h"
#include "seppia/mem.h"
#include "seppia/version.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

constexpr std::size_t k_gib = std::size_t{1} << 30;

bool is_pure_ascii(std::string_view text) {
    for (unsigned char c : text) {
        if (c == '\x1b' || c >= 0x80) return false;
    }
    return true;
}

std::string strip_ansi(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        if (text[i] == '\x1b' && i + 1 < text.size() && text[i + 1] == '[') {
            i += 2;
            while (i < text.size() && !(text[i] >= '@' && text[i] <= '~')) ++i;
            if (i < text.size()) ++i;
            continue;
        }
        out += text[i++];
    }
    return out;
}

std::vector<std::string> split_lines(std::string_view text) {
    std::vector<std::string> lines;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) {
            lines.emplace_back(text.substr(pos));
            break;
        }
        lines.emplace_back(text.substr(pos, nl - pos));
        pos = nl + 1;
    }
    return lines;
}

LiveStats make_pro6000_resident_stats() {
    LiveStats s{};
    s.model_id = "NemoChonk-95B";
    s.gpu_name = "NVIDIA RTX PRO 6000";
    s.gpu_cc = 120;
    s.gpu_has_sm120a = true;
    s.gpu_sms = 188;
    s.mem_bw_gbps = 1792;
    s.vram_total_bytes = 96 * k_gib;
    s.vram_used_bytes = 58 * k_gib;
    s.ready_s = 3.4;
    s.dense_summary = "mxfp4";
    s.resident_layers = 40;
    s.total_layers = 40;
    s.kv_format = kv::Format::k8v4;
    s.max_ctx_tokens = 131072;
    s.drafter = spec::Kind::hybrid;
    s.drafter_is_auto = true;
    s.drafter_label = "Tree-DFlash2 (bf16 \xc2\xb7 T<=8 auto) + Suffix";
    return s;
}

LiveStats make_4090_spilled_stats() {
    LiveStats s{};
    s.model_id = "NemoChonk-95B";
    s.gpu_name = "NVIDIA GeForce RTX 4090";
    s.gpu_cc = 89;
    s.gpu_has_sm120a = false;
    s.gpu_sms = 128;
    s.mem_bw_gbps = 1008;
    s.vram_total_bytes = 24 * k_gib;
    s.vram_used_bytes = 22 * k_gib;
    s.ready_s = 4.1;
    s.dense_summary = "ud-q4_k_xl";
    s.resident_layers = 14;
    s.total_layers = 40;
    s.spill.is_active = true;
    s.kv_format = kv::Format::k8v4;
    s.max_ctx_tokens = 65536;
    s.drafter = spec::Kind::hybrid;
    s.drafter_is_auto = true;
    s.drafter_label = "Adaptive MTP-2 (q4 \xc2\xb7 auto) + Suffix";
    s.parking.host = tier::Usage{.slots_used = 0, .used_bytes = 0, .budget_bytes = 32 * k_gib};
    return s;
}

void test_resident_pro6000_banner() {
    const LiveStats stats = make_pro6000_resident_stats();
    const std::string ver(seppia::k_version);

    const std::string tty = cli::format_banner(stats, "http://127.0.0.1:8080", true);
    SEPPIA_TEST_CHECK(tty.find(cli::palette::bone_bold) != std::string::npos);
    SEPPIA_TEST_CHECK(tty.find(cli::palette::smoke500) != std::string::npos);
    SEPPIA_TEST_CHECK(tty.find(cli::palette::smoke400) != std::string::npos);
    SEPPIA_TEST_CHECK(tty.find(cli::palette::bone100) != std::string::npos);
    SEPPIA_TEST_CHECK(tty.find(cli::palette::reset) != std::string::npos);

    const std::vector<std::string> tty_lines = split_lines(strip_ansi(tty));
    SEPPIA_TEST_EQ(tty_lines.size(), std::size_t{6});
    SEPPIA_TEST_EQ(
        tty_lines[0],
        "  \xc2\xb7 \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "sfumato \xc2\xb7 seppia v" + ver + "  ready in 3.4 s");
    SEPPIA_TEST_EQ(
        tty_lines[1],
        "   \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "model      NemoChonk-95B \xc2\xb7 MXFP4 \xc2\xb7 kv k8v4 \xc2\xb7 resident (40/40)");
    SEPPIA_TEST_EQ(
        tty_lines[2],
        "  \xc2\xb7 \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "gpu        RTX PRO 6000 (sm_120a, 96.0 GB \xc2\xb7 1.8 TB/s) \xc2\xb7 131,072 tok");
    SEPPIA_TEST_EQ(
        tty_lines[3],
        "   \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "drafter    Tree-DFlash2 (bf16 \xc2\xb7 T\xe2\x89\xa4" "8 auto) + Suffix \xc2\xb7 parking off");
    SEPPIA_TEST_EQ(
        tty_lines[4],
        "  \xc2\xb7 \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "listen     http://127.0.0.1:8080");
    SEPPIA_TEST_EQ(
        tty_lines[5],
        "               license    BUSL-1.1 (free < $1M) \xc2\xb7 enterprise@scrapegraphai.com");

    const std::string ascii = cli::format_banner(stats, "http://127.0.0.1:8080", false);
    SEPPIA_TEST_CHECK(is_pure_ascii(ascii));
    const std::vector<std::string> ascii_lines = split_lines(ascii);
    SEPPIA_TEST_EQ(ascii_lines.size(), std::size_t{6});
    SEPPIA_TEST_EQ(ascii_lines[0],
                   "  . : = +###   sfumato - seppia v" + ver + "  ready in 3.4 s");
    SEPPIA_TEST_EQ(
        ascii_lines[1],
        "   : = +####   model      NemoChonk-95B | MXFP4 | kv k8v4 | resident (40/40)");
    SEPPIA_TEST_EQ(
        ascii_lines[2],
        "  . : = +###   gpu        RTX PRO 6000 (sm_120a, 96.0 GB | 1.8 TB/s) | 131,072 tok");
    SEPPIA_TEST_EQ(
        ascii_lines[3],
        "   : = +####   drafter    Tree-DFlash2 (bf16 | T<=8 auto) + Suffix | parking off");
    SEPPIA_TEST_EQ(ascii_lines[4], "  . : = +###   listen     http://127.0.0.1:8080");
    SEPPIA_TEST_EQ(
        ascii_lines[5],
        "               license    BUSL-1.1 (free < $1M) | enterprise@scrapegraphai.com");
}

void test_spilled_4090_banner() {
    const LiveStats stats = make_4090_spilled_stats();
    const std::string ver(seppia::k_version);

    const std::string tty = cli::format_banner(stats, "http://127.0.0.1:8080", true);
    const std::vector<std::string> tty_lines = split_lines(strip_ansi(tty));
    SEPPIA_TEST_EQ(tty_lines.size(), std::size_t{6});
    SEPPIA_TEST_EQ(
        tty_lines[0],
        "  \xc2\xb7 \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "sfumato \xc2\xb7 seppia v" + ver + "  ready in 4.1 s");
    SEPPIA_TEST_EQ(
        tty_lines[1],
        "   \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "model      NemoChonk-95B \xc2\xb7 UD-Q4_K_XL \xc2\xb7 kv k8v4 \xc2\xb7 spilled (14/40 VRAM)");
    SEPPIA_TEST_EQ(
        tty_lines[2],
        "  \xc2\xb7 \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "gpu        RTX 4090 (sm_89, 24.0 GB \xc2\xb7 1.0 TB/s) \xc2\xb7 65,536 tok");
    SEPPIA_TEST_EQ(
        tty_lines[3],
        "   \xe2\x96\x91 \xe2\x96\x92 \xe2\x96\x93\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88   "
        "drafter    Adaptive MTP-2 (q4 \xc2\xb7 auto) + Suffix \xc2\xb7 parking 32.0 GB");

    const std::string ascii = cli::format_banner(stats, "http://127.0.0.1:8080", false);
    SEPPIA_TEST_CHECK(is_pure_ascii(ascii));
    SEPPIA_TEST_CHECK(ascii.find("spilled (14/40 VRAM)") != std::string::npos);
    SEPPIA_TEST_CHECK(ascii.find("RTX 4090 (sm_89, 24.0 GB | 1.0 TB/s) | 65,536 tok") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(ascii.find("Adaptive MTP-2 (q4 | auto) + Suffix | parking 32.0 GB") !=
                      std::string::npos);
}

void test_dense_16g_embed_host_and_sub_tb_bw() {
    LiveStats stats{};
    stats.model_id = "Dense-27B";
    stats.gpu_name = "NVIDIA GeForce RTX 4080";
    stats.gpu_cc = 89;
    stats.mem_bw_gbps = 716;
    stats.vram_total_bytes = 16 * k_gib;
    stats.ready_s = 1.9;
    stats.dense_summary = "int4";
    stats.resident_layers = 32;
    stats.total_layers = 32;
    stats.embed_on_host = true;
    stats.kv_format = kv::Format::int8;
    stats.max_ctx_tokens = 32768;
    stats.drafter = spec::Kind::suffix;
    stats.drafter_label = "Suffix (auto)";

    const std::string tty = strip_ansi(cli::format_banner(stats, "http://127.0.0.1:8080", true));
    SEPPIA_TEST_CHECK(tty.find("Dense-27B \xc2\xb7 INT4 \xc2\xb7 kv int8 \xc2\xb7 resident (32/32, embed host)") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tty.find("RTX 4080 (sm_89, 16.0 GB \xc2\xb7 716 GB/s) \xc2\xb7 32,768 tok") !=
                      std::string::npos);

    const std::string ascii = cli::format_banner(stats, "", false);
    SEPPIA_TEST_CHECK(is_pure_ascii(ascii));
    SEPPIA_TEST_CHECK(ascii.find("resident (32/32, embed host)") != std::string::npos);
    SEPPIA_TEST_CHECK(ascii.find("716 GB/s") != std::string::npos);
    SEPPIA_TEST_CHECK(ascii.find("listen") == std::string::npos);
    SEPPIA_TEST_EQ(split_lines(ascii).size(), std::size_t{5});
}

void test_user_override_and_spec_off() {
    spec::AutoSpecInput user_in{};
    user_in.drafter_kind = spec::Kind::hybrid;
    user_in.has_dflash2_checkpoint = true;
    user_in.checkpoint_block_size = 8;
    user_in.model_max_verify_nodes = 8;
    user_in.weight_format_explicit = true;
    user_in.drafter_format = weights::QuantFormat::int8;
    user_in.max_tokens_explicit = true;
    user_in.explicit_max_tokens = 5;
    const spec::AutoSpecPlan user_plan = spec::plan_auto_spec_budget(user_in);
    SEPPIA_TEST_CHECK(!user_plan.is_auto);

    LiveStats stats = make_pro6000_resident_stats();
    stats.drafter_is_auto = user_plan.is_auto;
    stats.drafter_label = user_plan.summary_label;
    const std::string tty_user =
        strip_ansi(cli::format_banner(stats, "http://127.0.0.1:8080", true));
    SEPPIA_TEST_CHECK(tty_user.find("DFlash2 (int8 \xc2\xb7 T\xe2\x89\xa4" "6 user) + Suffix") !=
                      std::string::npos);
    const std::string ascii_user = cli::format_banner(stats, "http://127.0.0.1:8080", false);
    SEPPIA_TEST_CHECK(is_pure_ascii(ascii_user));
    SEPPIA_TEST_CHECK(ascii_user.find("DFlash2 (int8 | T<=6 user) + Suffix") != std::string::npos);

    LiveStats off_user = make_pro6000_resident_stats();
    off_user.drafter = spec::Kind::none;
    off_user.drafter_is_auto = false;
    off_user.drafter_label.clear();
    const std::string tty_off_user =
        strip_ansi(cli::format_banner(off_user, "http://127.0.0.1:8080", true));
    SEPPIA_TEST_CHECK(tty_off_user.find("drafter    off (user) \xc2\xb7 parking off") !=
                      std::string::npos);

    LiveStats off_auto = off_user;
    off_auto.drafter_is_auto = true;
    const std::string ascii_off_auto = cli::format_banner(off_auto, "http://127.0.0.1:8080", false);
    SEPPIA_TEST_CHECK(is_pure_ascii(ascii_off_auto));
    SEPPIA_TEST_CHECK(ascii_off_auto.find("drafter    off | parking off") != std::string::npos);
}

void test_no_color_env() {
    {
        test::ScopedEnv clear_no_color("NO_COLOR", nullptr);
        SEPPIA_TEST_CHECK(cli::banner_uses_colour(true));
        SEPPIA_TEST_CHECK(!cli::banner_uses_colour(false));
    }
    {
        test::ScopedEnv set_no_color("NO_COLOR", "1");
        SEPPIA_TEST_CHECK(!cli::banner_uses_colour(true));
        SEPPIA_TEST_CHECK(!cli::banner_uses_colour(false));
        const std::string out = cli::format_banner(make_pro6000_resident_stats(),
                                                   "http://127.0.0.1:8080",
                                                   cli::banner_uses_colour(true));
        SEPPIA_TEST_CHECK(is_pure_ascii(out));
        SEPPIA_TEST_CHECK(out.find('\x1b') == std::string::npos);
    }
}

void test_summarize_residency() {
    mem::MemoryPlan res_plan{};
    res_plan.has_spilled_experts = false;
    const mem::ResidencySummary r_full = mem::summarize_residency(res_plan, 40, 512);
    SEPPIA_TEST_EQ(r_full.resident_layers, 40);
    SEPPIA_TEST_EQ(r_full.total_layers, 40);
    SEPPIA_TEST_CHECK(!r_full.is_spilled);
    SEPPIA_TEST_CHECK(r_full.resident_ratio > 0.999);

    mem::MemoryPlan spill_plan{};
    spill_plan.has_spilled_experts = true;
    for (int l = 0; l < 40; ++l) {
        spill_plan.expert_layers.push_back(mem::LayerExpertPlan{
            .layer = l,
            .primary_vram_slots = 179,
            .ram_slots = 333,
        });
    }
    const mem::ResidencySummary r_spill = mem::summarize_residency(spill_plan, 40, 512);
    SEPPIA_TEST_EQ(r_spill.resident_layers, 14);
    SEPPIA_TEST_EQ(r_spill.total_layers, 40);
    SEPPIA_TEST_CHECK(r_spill.is_spilled);
    SEPPIA_TEST_CHECK(r_spill.resident_ratio > 0.34 && r_spill.resident_ratio < 0.36);

    mem::MemoryPlan near_full{};
    near_full.has_spilled_experts = true;
    for (int l = 0; l < 40; ++l) {
        near_full.expert_layers.push_back(mem::LayerExpertPlan{
            .layer = l,
            .primary_vram_slots = 511,
            .ram_slots = 1,
        });
    }
    const mem::ResidencySummary r_near = mem::summarize_residency(near_full, 40, 512);
    SEPPIA_TEST_EQ(r_near.resident_layers, 39);
    SEPPIA_TEST_EQ(r_near.total_layers, 40);
}

void test_plan_cli_json_and_text_fields() {
    test::TempDir tmp("seppia_wave_f_plan");
    const auto model_dir = tmp.child("dense_model");
    test::write_text_file(
        model_dir / "config.json",
        R"({"model_type":"muse_glimmer","hidden_size":1536,"num_hidden_layers":12,"num_attention_heads":12,
            "num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"vocab_size":262144})");
    const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
    const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16, {16, 16},
                                      dummy_embed};
    weights::safetensors::write_file(model_dir / "model.safetensors", std::span(&wt, 1));

    const auto dflash_dir = model_dir / "dflash2";
    test::write_text_file(
        dflash_dir / "config.json",
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":1536,"intermediate_size":3072,
            "num_hidden_layers":4,"num_attention_heads":12,"num_key_value_heads":2,"head_dim":128,
            "vocab_size":262144,"num_target_layers":12,
            "dflash_config":{"block_size":8,"mask_token_id":0,"selector_rank":16,"selector_top_k":16,"target_layer_ids":[0,4,8,11]}})");
    const weights::safetensors::WriteTensor dwt{"fc.weight", weights::Storage::bf16, {16, 16}, dummy_embed};
    weights::safetensors::write_file(dflash_dir / "model.safetensors", std::span(&dwt, 1));

    const engine::PlanHardware hw_96g = [] {
        mem::DeviceSnapshot dev{};
        dev.device_id = 0;
        dev.total_vram_bytes = 96 * k_gib;
        dev.cuda_free_bytes = 92 * k_gib;
        dev.is_blas_prewarmed = true;
        dev.facts.cc_major = 12;
        dev.facts.cc_minor = 0;
        dev.facts.sms = 188;
        dev.facts.vram_bytes = 96 * k_gib;
        dev.facts.mem_bw_gbps = 1792;
        dev.facts.has_fp8 = true;
        dev.facts.has_pdl = true;
        dev.facts.has_block_scaled_mma = true;
        dev.facts.has_l2_evict_first = true;
        dev.facts.has_coop_launch = true;

        mem::HostSnapshot host{};
        host.mem.total_bytes = 128 * k_gib;
        host.mem.available_bytes = 96 * k_gib;
        host.mem.commit_available_bytes = 96 * k_gib;
        host.pin_limit_bytes = 64 * k_gib;
        host.pin_headroom_bytes = k_gib;
        host.page_bytes = 4096;
        return engine::PlanHardware{{dev}, host};
    }();

    auto run_cli = [&](std::vector<std::string> args) {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& a : args) argv.push_back(a.data());
        const int rc =
            cli::run_plan(static_cast<int>(argv.size()), argv.data(), hw_96g, out, err);
        SEPPIA_TEST_EQ(rc, 0);
        return out.str();
    };

    const auto j_auto = nlohmann::json::parse(run_cli({"seppia", model_dir.string(), "--json"}));
    SEPPIA_TEST_CHECK(j_auto.at("is_feasible").get<bool>());
    SEPPIA_TEST_EQ(j_auto.at("mem_bw_gbps").get<std::size_t>(), std::size_t{1792});
    SEPPIA_TEST_EQ(j_auto.at("resident_layers").get<int>(), 12);
    SEPPIA_TEST_EQ(j_auto.at("total_layers").get<int>(), 12);
    SEPPIA_TEST_CHECK(j_auto.at("resident_ratio").get<double>() > 0.999);
    SEPPIA_TEST_CHECK(j_auto.contains("spec"));
    SEPPIA_TEST_EQ(j_auto.at("spec").at("kind").get<std::string>(), std::string("hybrid"));
    SEPPIA_TEST_CHECK(j_auto.at("spec").at("is_auto").get<bool>());
    SEPPIA_TEST_CHECK(j_auto.at("spec").at("max_verify_nodes").get<int>() >= 8);
    SEPPIA_TEST_CHECK(
        j_auto.at("spec").at("summary").get<std::string>().find("Tree-DFlash2") !=
        std::string::npos);

    const std::string text_auto = run_cli({"seppia", model_dir.string()});
    SEPPIA_TEST_CHECK(is_pure_ascii(text_auto));
    SEPPIA_TEST_CHECK(text_auto.find("residency: resident (12/12)") != std::string::npos);
    SEPPIA_TEST_CHECK(text_auto.find("bw=1.8 TB/s") != std::string::npos);
    SEPPIA_TEST_CHECK(text_auto.find("spec: Tree-DFlash2") != std::string::npos);

    const auto j_off = nlohmann::json::parse(
        run_cli({"seppia", model_dir.string(), "--drafter", "none", "--json"}));
    SEPPIA_TEST_EQ(j_off.at("spec").at("kind").get<std::string>(), std::string("none"));
    SEPPIA_TEST_CHECK(!j_off.at("spec").at("is_auto").get<bool>());
    const std::string text_off = run_cli({"seppia", model_dir.string(), "--drafter", "none"});
    SEPPIA_TEST_CHECK(text_off.find("spec: off (user)") != std::string::npos);

    const engine::PlanHardware tiny_hw = [] {
        mem::DeviceSnapshot tiny{};
        tiny.device_id = 0;
        tiny.total_vram_bytes = std::size_t{128} << 20;
        tiny.cuda_free_bytes = std::size_t{64} << 20;
        tiny.facts.cc_major = 8;
        tiny.facts.cc_minor = 9;
        tiny.facts.sms = 128;
        tiny.facts.vram_bytes = tiny.total_vram_bytes;
        tiny.facts.mem_bw_gbps = 1008;
        tiny.facts.has_fp8 = true;
        mem::HostSnapshot host{};
        host.mem.total_bytes = 4 * k_gib;
        host.mem.available_bytes = 2 * k_gib;
        host.mem.commit_available_bytes = 2 * k_gib;
        host.pin_limit_bytes = k_gib;
        host.page_bytes = 4096;
        return engine::PlanHardware{{tiny}, host};
    }();
    {
        std::ostringstream out_j;
        std::ostringstream err_j;
        std::vector<std::string> args_j{"seppia", model_dir.string(), "--json"};
        std::vector<char*> argv_j;
        for (auto& a : args_j) argv_j.push_back(a.data());
        SEPPIA_TEST_EQ(cli::run_plan(static_cast<int>(argv_j.size()), argv_j.data(), tiny_hw,
                                     out_j, err_j),
                       2);
        const auto j_bad = nlohmann::json::parse(out_j.str());
        SEPPIA_TEST_CHECK(!j_bad.at("is_feasible").get<bool>());
        SEPPIA_TEST_EQ(j_bad.at("mem_bw_gbps").get<std::size_t>(), std::size_t{1008});
        SEPPIA_TEST_EQ(j_bad.at("resident_layers").get<int>(), 0);
        SEPPIA_TEST_EQ(j_bad.at("total_layers").get<int>(), 0);
        SEPPIA_TEST_EQ(j_bad.at("resident_ratio").get<double>(), 0.0);
        SEPPIA_TEST_CHECK(!j_bad.contains("spec"));

        std::ostringstream out_t;
        std::ostringstream err_t;
        std::vector<std::string> args_t{"seppia", model_dir.string()};
        std::vector<char*> argv_t;
        for (auto& a : args_t) argv_t.push_back(a.data());
        SEPPIA_TEST_EQ(cli::run_plan(static_cast<int>(argv_t.size()), argv_t.data(), tiny_hw,
                                     out_t, err_t),
                       2);
        SEPPIA_TEST_CHECK(out_t.str().find("INFEASIBLE") != std::string::npos);
        SEPPIA_TEST_CHECK(out_t.str().find("residency:") == std::string::npos);
        SEPPIA_TEST_CHECK(out_t.str().find("spec:") == std::string::npos);
    }

    const auto q4_dir = tmp.child("qwen4_mtp_model");
    test::write_text_file(
        q4_dir / "config.json",
        R"({"model_type":"qwen4_moe","hidden_size":256,"num_hidden_layers":4,"num_attention_heads":8,
            "num_key_value_heads":2,"head_dim":32,"intermediate_size":512,"vocab_size":1024,
            "mtp":{"num_nextn_predict_layers":1}})");
    weights::safetensors::write_file(q4_dir / "model.safetensors", std::span(&wt, 1));
    const auto metadata_only = nlohmann::json::parse(run_cli({"seppia", q4_dir.string(), "--json"}));
    SEPPIA_TEST_EQ(metadata_only.at("spec").at("kind").get<std::string>(), std::string("none"));
    const std::array<weights::safetensors::WriteTensor, 4> q4_tensors{{
        wt,
        {"mtp.fc_embedding.weight", weights::Storage::bf16, {16, 16}, dummy_embed},
        {"mtp.fc_hidden.weight", weights::Storage::bf16, {16, 16}, dummy_embed},
        {"mtp.layers.0.self_attn.q_proj.weight", weights::Storage::bf16, {16, 16}, dummy_embed},
    }};
    weights::safetensors::write_file(q4_dir / "model.safetensors", q4_tensors);
    const auto j_q4 = nlohmann::json::parse(run_cli({"seppia", q4_dir.string(), "--json"}));
    SEPPIA_TEST_CHECK(j_q4.at("is_feasible").get<bool>());
    SEPPIA_TEST_EQ(j_q4.at("spec").at("kind").get<std::string>(), std::string("mtp"));
    SEPPIA_TEST_CHECK(j_q4.at("spec").at("is_auto").get<bool>());
    SEPPIA_TEST_CHECK(j_q4.at("spec").at("summary").get<std::string>().find("MTP-") !=
                      std::string::npos);

    const auto ink_dir = tmp.child("inkling2_dspark_model");
    test::write_text_file(
        ink_dir / "config.json",
        R"({"model_type":"inkling2","hidden_size":256,"num_hidden_layers":4,"num_attention_heads":8,
            "num_key_value_heads":2,"head_dim":32,"intermediate_size":512,"vocab_size":1024})");
    weights::safetensors::write_file(ink_dir / "model.safetensors", std::span(&wt, 1));
    {
        const std::vector<std::byte> ds_gate(4u * 2304u * 2u, std::byte{0});
        const std::vector<std::byte> ds_fuse(16u * 2u, std::byte{0});
        const std::array<weights::safetensors::WriteTensor, 2> ds_tensors{{
            {"layers.0.mlp.gate_proj.weight", weights::Storage::bf16, {4, 2304}, ds_gate},
            {"fuse_weight", weights::Storage::bf16, {16}, ds_fuse},
        }};
        weights::safetensors::write_file(ink_dir / "mtp.safetensors", ds_tensors);
    }
    const auto j_ink = nlohmann::json::parse(run_cli({"seppia", ink_dir.string(), "--json"}));
    SEPPIA_TEST_CHECK(j_ink.at("is_feasible").get<bool>());
    SEPPIA_TEST_EQ(j_ink.at("spec").at("kind").get<std::string>(), std::string("dspark"));
    SEPPIA_TEST_CHECK(j_ink.at("spec").at("is_auto").get<bool>());
}

void test_doctor_bandwidth_and_sm120a() {
    cli::doctor::Report r{};
    r.version = std::string(seppia::k_version);
    r.build = cli::doctor::BuildInfo::from(13040, true);
    r.cuda_ok = true;
    r.gpu_name = "RTX PRO 6000";
    r.cc = 120;
    r.has_sm120a = true;
    r.support_status = "supported";
    r.vram_free_bytes = 92 * k_gib;
    r.vram_total_bytes = 96 * k_gib;
    r.mem_bw_gbps = 1792;
    r.ram_total_bytes = 128 * k_gib;
    r.ram_avail_bytes = 96 * k_gib;

    const std::string plain = cli::doctor::format_text(r, false);
    SEPPIA_TEST_CHECK(is_pure_ascii(plain));
    SEPPIA_TEST_CHECK(plain.find("RTX PRO 6000 (sm_120a) | 92.0 GB / 96.0 GB free | supported | 1.8 TB/s") !=
                      std::string::npos);

    const std::string col = strip_ansi(cli::doctor::format_text(r, true));
    SEPPIA_TEST_CHECK(col.find("RTX PRO 6000 (sm_120a) \xc2\xb7 92.0 GB / 96.0 GB free \xc2\xb7 supported \xc2\xb7 1.8 TB/s") !=
                      std::string::npos);
}

void test_sidecar_mtp_plan_and_off_reason_banner() {
    test::TempDir tmp("seppia_issue498_plan_banner");
    const auto quant_dir = tmp.child("UD-Q4_K_XL");
    std::filesystem::create_directories(quant_dir);
    const auto model_gguf = quant_dir / "NemoChonk-Nano-UD-Q4_K_XL-00001-of-00002.gguf";
    const auto mtp_gguf = tmp.child("mtp-Q8_0.gguf");

    {
        test::GgufWriter w;
        w.header(1, 7);
        w.kv_str("general.architecture", "nemochonk");
        w.kv_u32("nemochonk.embedding_length", 256);
        w.kv_u32("nemochonk.block_count", 4);
        w.kv_u32("nemochonk.attention.head_count", 4);
        w.kv_u32("nemochonk.attention.head_count_kv", 1);
        w.kv_u32("nemochonk.vocab_size", 1024);
        w.kv_str("nemochonk.hybrid_layer_pattern", "M-ME*EM-");
        const std::vector<float> dummy(1024, 1.0f);
        w.add_f32_tensor("output_norm.weight", {1024}, dummy);
        w.emit_tensors(32);
        w.write_to(model_gguf);
    }

    auto make_hw = [](std::size_t vram_bytes) {
        mem::DeviceSnapshot dev{};
        dev.device_id = 0;
        dev.total_vram_bytes = vram_bytes;
        dev.cuda_free_bytes = vram_bytes;
        dev.is_blas_prewarmed = true;
        dev.facts.cc_major = 8;
        dev.facts.cc_minor = 9;
        dev.facts.sms = 128;
        dev.facts.vram_bytes = vram_bytes;
        dev.facts.mem_bw_gbps = 1008;
        dev.facts.has_fp8 = true;
        dev.facts.has_l2_evict_first = true;
        dev.facts.has_coop_launch = true;

        mem::HostSnapshot host{};
        host.mem.total_bytes = 64 * k_gib;
        host.mem.available_bytes = 48 * k_gib;
        host.mem.commit_available_bytes = 48 * k_gib;
        host.pin_limit_bytes = 32 * k_gib;
        host.pin_headroom_bytes = k_gib;
        host.page_bytes = 4096;
        return engine::PlanHardware{{dev}, host};
    };

    auto run_cli_rc = [](std::vector<std::string> args, const engine::PlanHardware& hw,
                         std::string& out_str) {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& a : args) argv.push_back(a.data());
        const int rc = cli::run_plan(static_cast<int>(argv.size()), argv.data(), hw, out, err);
        out_str = out.str();
        return rc;
    };

    {
        std::string out_json;
        SEPPIA_TEST_EQ(
            run_cli_rc({"seppia", model_gguf.string(), "--json"}, make_hw(24 * k_gib), out_json),
            0);
        const auto j = nlohmann::json::parse(out_json);
        SEPPIA_TEST_CHECK(j.at("is_feasible").get<bool>());
        SEPPIA_TEST_EQ(j.at("spec").at("kind").get<std::string>(), std::string("none"));
        SEPPIA_TEST_CHECK(j.at("spec").at("is_auto").get<bool>());
        SEPPIA_TEST_EQ(j.at("spec").at("summary").get<std::string>(),
                       std::string("off (no drafter found)"));

        std::string out_text;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", model_gguf.string()}, make_hw(24 * k_gib), out_text),
                       0);
        SEPPIA_TEST_CHECK(out_text.find("spec: off (no drafter found)") != std::string::npos);

        LiveStats banner_stats = make_pro6000_resident_stats();
        banner_stats.drafter = spec::Kind::none;
        banner_stats.drafter_is_auto = true;
        banner_stats.drafter_label = j.at("spec").at("summary").get<std::string>();
        const std::string banner = cli::format_banner(banner_stats, "", false);
        SEPPIA_TEST_CHECK(banner.find("drafter    off (no drafter found) | parking off") !=
                          std::string::npos);
    }

    {
        test::GgufWriter w;
        w.header(2, 1);
        w.kv_str("general.architecture", "nemochonk");
        const std::vector<float> projection(512u * 256u, 0.0f);
        w.add_f32_tensor("mtp.eh_proj.weight", {512, 256}, projection);
        const std::vector<float> big_mtp(8u << 20, 0.0f);
        w.add_f32_tensor("mtp.enorm.weight", {static_cast<uint64_t>(big_mtp.size())}, big_mtp);
        w.emit_tensors(32);
        w.write_to(mtp_gguf);
    }

    {
        std::string out_json;
        SEPPIA_TEST_EQ(
            run_cli_rc({"seppia", model_gguf.string(), "--json"}, make_hw(24 * k_gib), out_json),
            0);
        const auto j = nlohmann::json::parse(out_json);
        SEPPIA_TEST_CHECK(j.at("is_feasible").get<bool>());
        SEPPIA_TEST_EQ(j.at("spec").at("kind").get<std::string>(), std::string("hybrid"));
        SEPPIA_TEST_CHECK(j.at("spec").at("is_auto").get<bool>());
        SEPPIA_TEST_CHECK(j.at("spec").at("summary").get<std::string>().find("Adaptive MTP-") !=
                          std::string::npos);

        std::string out_none;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", model_gguf.string(), "--drafter", "none"},
                                  make_hw(24 * k_gib), out_none),
                       0);
        SEPPIA_TEST_CHECK(out_none.find("spec: off (user)") != std::string::npos);
    }

    {
        std::string base_json;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", model_gguf.string(), "--drafter", "none",
                                   "--moe-host-budget", "off", "--vram-reserve", "off", "--kv-grow",
                                   "off", "--max-batch", "1", "--ctx", "16", "--json"},
                                  make_hw(24 * k_gib), base_json),
                       0);
        const auto jb = nlohmann::json::parse(base_json);
        const auto& c0 = jb.at("cards").at(0);
        const std::size_t base_need =
            c0.at("static_weights_bytes").get<std::size_t>() +
            c0.at("expert_vram_bytes").get<std::size_t>() +
            c0.at("kv_initial_mapped_bytes").get<std::size_t>() +
            c0.at("scratch_and_graph_bytes").get<std::size_t>();
        const std::string tight_budget =
            std::to_string((base_need + (std::size_t{12} << 20)) >> 20) +
            "M";

        std::string tight_json;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", model_gguf.string(), "--moe-host-budget", "off",
                                   "--vram-reserve", "off", "--vram-budget", tight_budget,
                                   "--kv-grow", "off", "--max-batch", "1", "--ctx", "16", "--json"},
                                  make_hw(24 * k_gib), tight_json),
                       0);
        const auto jt = nlohmann::json::parse(tight_json);
        SEPPIA_TEST_CHECK(jt.at("is_feasible").get<bool>());
        SEPPIA_TEST_EQ(jt.at("spec").at("kind").get<std::string>(), std::string("none"));
        SEPPIA_TEST_CHECK(jt.at("spec").at("is_auto").get<bool>());
        SEPPIA_TEST_EQ(jt.at("spec").at("summary").get<std::string>(),
                       std::string("off (insufficient VRAM)"));

        std::string tight_text;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", model_gguf.string(), "--moe-host-budget", "off",
                                   "--vram-reserve", "off", "--vram-budget", tight_budget,
                                   "--kv-grow", "off", "--max-batch", "1", "--ctx", "16"},
                                  make_hw(24 * k_gib), tight_text),
                       0);
        SEPPIA_TEST_CHECK(tight_text.find("spec: off (insufficient VRAM)") != std::string::npos);

        LiveStats banner_stats = make_pro6000_resident_stats();
        banner_stats.drafter = spec::Kind::none;
        banner_stats.drafter_is_auto = true;
        banner_stats.drafter_label = jt.at("spec").at("summary").get<std::string>();
        const std::string banner = cli::format_banner(banner_stats, "", false);
        SEPPIA_TEST_CHECK(banner.find("drafter    off (insufficient VRAM) | parking off") !=
                          std::string::npos);

        std::string explicit_fail;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", model_gguf.string(), "--drafter", "mtp",
                                   "--moe-host-budget", "off", "--vram-reserve", "off",
                                   "--vram-budget", tight_budget, "--kv-grow", "off",
                                   "--max-batch", "1", "--ctx", "16", "--json"},
                                  make_hw(24 * k_gib), explicit_fail),
                       2);
    }

    {
        const auto dense_dir = tmp.child("dense_tight");
        test::write_text_file(
            dense_dir / "config.json",
            R"({"model_type":"muse_glimmer","hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,
                "num_key_value_heads":2,"head_dim":128,"intermediate_size":8192,"vocab_size":1024})");
        const std::vector<std::byte> small_embed(16 * 16 * 2, std::byte{0});
        const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16,
                                          {16, 16}, small_embed};
        weights::safetensors::write_file(dense_dir / "model.safetensors", std::span(&wt, 1));

        std::string no_df_json;
        SEPPIA_TEST_EQ(
            run_cli_rc({"seppia", dense_dir.string(), "--json"}, make_hw(24 * k_gib), no_df_json),
            0);
        const auto j_no_df = nlohmann::json::parse(no_df_json);
        SEPPIA_TEST_EQ(j_no_df.at("spec").at("kind").get<std::string>(), std::string("none"));
        SEPPIA_TEST_EQ(j_no_df.at("spec").at("summary").get<std::string>(),
                       std::string("off (no drafter found)"));

        const auto df_dir = dense_dir / "dflash2";
        test::write_text_file(
            df_dir / "config.json",
            R"({"architectures":["DFlash2DraftModel"],"hidden_size":2048,"intermediate_size":8192,
                "num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
                "vocab_size":1024,"num_target_layers":4,
                "dflash_config":{"block_size":8,"mask_token_id":0,"selector_rank":16,"selector_top_k":16,"target_layer_ids":[0,3]}})");
        const std::vector<std::byte> big_df(std::size_t{32} << 20, std::byte{0});
        const weights::safetensors::WriteTensor dwt{"fc.weight", weights::Storage::bf16, {4096, 4096},
                                           big_df};
        weights::safetensors::write_file(df_dir / "model.safetensors", std::span(&dwt, 1));

        std::string df_ok_json;
        SEPPIA_TEST_EQ(
            run_cli_rc({"seppia", dense_dir.string(), "--json"}, make_hw(24 * k_gib), df_ok_json),
            0);
        const auto j_df_ok = nlohmann::json::parse(df_ok_json);
        SEPPIA_TEST_EQ(j_df_ok.at("spec").at("kind").get<std::string>(), std::string("hybrid"));

        std::string df_base_json;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", dense_dir.string(), "--drafter", "none",
                                   "--vram-reserve", "off", "--kv-grow", "off", "--max-batch", "1",
                                   "--ctx", "16", "--json"},
                                  make_hw(24 * k_gib), df_base_json),
                       0);
        const auto j_dfb = nlohmann::json::parse(df_base_json);
        const auto& dc0 = j_dfb.at("cards").at(0);
        const std::size_t d_need =
            dc0.at("static_weights_bytes").get<std::size_t>() +
            dc0.at("kv_initial_mapped_bytes").get<std::size_t>() +
            dc0.at("scratch_and_graph_bytes").get<std::size_t>();
        const std::string d_tight_budget =
            std::to_string((d_need + (std::size_t{12} << 20)) >> 20) +
            "M";

        std::string df_tight_json;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", dense_dir.string(), "--vram-reserve", "off",
                                   "--vram-budget", d_tight_budget, "--kv-grow", "off",
                                   "--max-batch", "1", "--ctx", "16", "--json"},
                                  make_hw(24 * k_gib), df_tight_json),
                       0);
        const auto j_dft = nlohmann::json::parse(df_tight_json);
        SEPPIA_TEST_CHECK(j_dft.at("is_feasible").get<bool>());
        SEPPIA_TEST_EQ(j_dft.at("spec").at("kind").get<std::string>(), std::string("none"));
        SEPPIA_TEST_EQ(j_dft.at("spec").at("summary").get<std::string>(),
                       std::string("off (insufficient VRAM)"));

        std::string df_exp_fail;
        SEPPIA_TEST_EQ(run_cli_rc({"seppia", dense_dir.string(), "--drafter", "dflash2",
                                   "--vram-reserve", "off", "--vram-budget", d_tight_budget,
                                   "--kv-grow", "off", "--max-batch", "1", "--ctx", "16", "--json"},
                                  make_hw(24 * k_gib), df_exp_fail),
                       2);
    }
}

void test_dense_vs_moe_banner_precision_matrix() {
    auto make_facts = [](int major, int minor, bool sm120a) {
        gpu::Facts f{};
        f.cc_major = major;
        f.cc_minor = minor;
        f.sms = major >= 12 ? 170 : (minor >= 9 ? 128 : 82);
        f.vram_bytes = major >= 12 ? (32 * k_gib) : (24 * k_gib);
        f.l2_bytes = 64ULL << 20;
        f.persisting_l2_max_bytes = 32ULL << 20;
        f.access_policy_max_window_bytes = 128ULL << 20;
        f.cuda_runtime_version = 13040;
        f.cuda_driver_version = 13040;
        f.has_fp8 = (major * 10 + minor) >= 89;
        f.has_pdl = major >= 9;
        f.has_l2_evict_first = true;
        f.has_coop_launch = true;
        f.has_block_scaled_mma = sm120a;
        return f;
    };

    const std::array<gpu::Facts, 3> gpus = {
        make_facts(8, 6, false),
        make_facts(8, 9, false),
        make_facts(12, 0, true),
    };

    ModelConfig muse_glimmer{};
    muse_glimmer.num_layers = 52;
    muse_glimmer.experts = 0;

    ModelConfig dense_qwen35 = ModelConfig::qwen35_35b_a3b();
    dense_qwen35.experts = 0;
    dense_qwen35.top_k = 0;

    ModelConfig dense_qwen4 = ModelConfig::qwen4_35b_a3b();
    dense_qwen4.experts = 0;
    dense_qwen4.top_k = 0;

    ModelConfig dense_inkling2 = ModelConfig::inkling2_mini();
    dense_inkling2.experts = 0;
    dense_inkling2.top_k = 0;

    struct DenseCase {
        const char* id;
        ModelConfig cfg;
        const char* override_spec;
        weights::QuantFormat base_dense;
    };
    const std::array<DenseCase, 5> dense_cases = {{
        {"MuseGlimmer-27B", muse_glimmer, "L0-51:q5_k,head:q6_k,embed:q5_k",
         weights::QuantFormat::q5_k},
        {"Qwen35-Dense", dense_qwen35, "L0-39:q4_k,head:q6_k", weights::QuantFormat::q4_k},
        {"Qwen4-Dense", dense_qwen4, "L0-39:int8,head:bf16", weights::QuantFormat::int8},
        {"Inkling2-Dense", dense_inkling2, "L0-23:q5_k,head:q6_k", weights::QuantFormat::q5_k},
        {"MuseGlimmer-EXL3", muse_glimmer, "", weights::QuantFormat::exl3},
    }};

    for (const gpu::Facts& facts : gpus) {
        for (const DenseCase& dc : dense_cases) {
            const weights::LayerOverrides ov =
                std::string_view(dc.override_spec).empty()
                    ? weights::LayerOverrides{}
                    : weights::parse_overrides(dc.override_spec, dc.cfg);
            const weights::Policy pol =
                weights::resolve(dc.base_dense, false, ov, dc.cfg);
            SEPPIA_TEST_CHECK(pol.w13_expert.empty());
            SEPPIA_TEST_CHECK(pol.w2_expert.empty());

            mem::Profile prof = mem::pick(facts, mem::Preset::auto_pick, {}, dc.cfg);
            prof.precision.dense = pol.wproj[0];
            prof.precision.is_moe = false;

            LiveStats st{};
            st.model_id = dc.id;
            st.gpu_name = "NVIDIA GeForce RTX 4090";
            st.gpu_cc = facts.cc();
            st.gpu_has_sm120a = facts.has_block_scaled_mma;
            st.vram_total_bytes = facts.vram_bytes;
            st.kv_format = prof.precision.kv;
            st.max_ctx_tokens = 65536;
            st.precision_name = mem::describe(prof.precision);
            st.dense_summary = weights::summarize(pol);

            for (const bool tty : {true, false}) {
                const std::string rendered =
                    strip_ansi(cli::format_banner(st, "http://127.0.0.1:8080", tty));
                SEPPIA_TEST_CHECK(rendered.find("expert=") == std::string::npos);
                SEPPIA_TEST_CHECK(rendered.find("[sm120a]") == std::string::npos);
                if (!std::string_view(dc.override_spec).empty()) {
                    const std::string expect_dense =
                        "dense=" + std::string(weights::name_of(dc.base_dense));
                    SEPPIA_TEST_CHECK(rendered.find(expect_dense) != std::string::npos);
                }
            }
        }
    }

    ModelConfig nemochonk{};
    nemochonk.num_layers = 40;
    nemochonk.experts = 512;
    nemochonk.top_k = 22;

    ModelConfig deepseek{};
    deepseek.num_layers = 61;
    deepseek.experts = 256;
    deepseek.top_k = 8;

    struct MoeCase {
        const char* id;
        ModelConfig cfg;
        weights::QuantFormat dense;
        weights::QuantFormat w13;
        weights::QuantFormat w2;
        const char* expect_expert;
    };
    const std::array<MoeCase, 6> moe_cases = {{
        {"Qwen4-35B-A3B", ModelConfig::qwen4_35b_a3b(), weights::QuantFormat::int8,
         weights::QuantFormat::nvfp4, weights::QuantFormat::nvfp4, "expert=nvfp4"},
        {"Qwen35-35B-A3B", ModelConfig::qwen35_35b_a3b(), weights::QuantFormat::q4_k,
         weights::QuantFormat::q4_k, weights::QuantFormat::q6_k, "expert=q4_k/q6_k"},
        {"NemoChonk-95B", nemochonk, weights::QuantFormat::int8, weights::QuantFormat::mxfp4,
         weights::QuantFormat::mxfp4, "expert=mxfp4"},
        {"DeepSeek-V3", deepseek, weights::QuantFormat::fp8, weights::QuantFormat::fp8,
         weights::QuantFormat::fp8, "expert=fp8"},
        {"Qwen4-EXL3", ModelConfig::qwen4_35b_a3b(), weights::QuantFormat::int8,
         weights::QuantFormat::exl3, weights::QuantFormat::exl3, "expert=exl3"},
        {"Inkling2-Mini", ModelConfig::inkling2_mini(), weights::QuantFormat::int8,
         weights::QuantFormat::nvfp4, weights::QuantFormat::nvfp4, "expert=nvfp4"},
    }};

    for (const gpu::Facts& facts : gpus) {
        for (const MoeCase& mc : moe_cases) {
            mem::Profile prof = mem::pick(facts, mem::Preset::auto_pick, {}, mc.cfg);
            SEPPIA_TEST_CHECK(prof.precision.is_moe);
            prof.precision.dense = mc.dense;
            prof.precision.w13_expert = mc.w13;
            prof.precision.w2_expert = mc.w2;

            LiveStats st{};
            st.model_id = mc.id;
            st.gpu_name = "NVIDIA RTX PRO 6000";
            st.gpu_cc = facts.cc();
            st.gpu_has_sm120a = facts.has_block_scaled_mma;
            st.vram_total_bytes = facts.vram_bytes;
            st.kv_format = prof.precision.kv;
            st.max_ctx_tokens = 65536;
            st.precision_name = mem::describe(prof.precision);
            st.dense_summary = "L0-39:int8,head:q6_k";

            for (const bool tty : {true, false}) {
                const std::string rendered =
                    strip_ansi(cli::format_banner(st, "http://127.0.0.1:8080", tty));
                SEPPIA_TEST_CHECK(rendered.find(mc.expect_expert) != std::string::npos);
                if (facts.has_block_scaled_mma && st.precision_name.size() <= 36) {
                    SEPPIA_TEST_CHECK(rendered.find("[sm120a]") != std::string::npos);
                }
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("cli_banner", [] {
        test_resident_pro6000_banner();
        test_spilled_4090_banner();
        test_dense_16g_embed_host_and_sub_tb_bw();
        test_user_override_and_spec_off();
        test_no_color_env();
        test_summarize_residency();
        test_plan_cli_json_and_text_fields();
        test_doctor_bandwidth_and_sm120a();
        test_sidecar_mtp_plan_and_off_reason_banner();
        test_dense_vs_moe_banner_precision_matrix();
    });
}
