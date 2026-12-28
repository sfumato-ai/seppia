#include "cli/plan_core.h"
#include "weights/io/safetensors.h"
#include "models/common/registry.h"
#include "plan_fixtures.h"
#include "seppia/vram.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using test_fixtures::k_gib;
using test_fixtures::k_mib;
using weights::QuantFormat;

std::size_t write_checkpoints(const std::filesystem::path& target,
                              const std::filesystem::path& drafter) {
    std::filesystem::create_directories(target);
    std::filesystem::create_directories(drafter);
    test::write_text_file(target / "config.json",
        R"({"model_type":"qwen35","hidden_size":256,"intermediate_size":512,)"
        R"("num_hidden_layers":40,"num_attention_heads":2,"num_key_value_heads":1,)"
        R"("head_dim":128,"full_attention_interval":4,"vocab_size":512,"mtp_num_hidden_layers":0})");
    test::write_text_file(drafter / "config.json",
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":512,)"
        R"("num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,)"
        R"("head_dim":128,"vocab_size":512,"dflash_config":{"block_size":8,)"
        R"("target_layer_ids":[0],"mask_token_id":1,"selector_rank":128,"selector_top_k":16}})");
    std::vector<std::byte> data(512 * 256 * 2);
    std::vector<weights::safetensors::WriteTensor> tensors;
    std::size_t payload = 0;
    const auto add = [&](const char* name, std::vector<int64_t> shape) {
        std::size_t bytes = 2;
        for (auto dim : shape) bytes *= static_cast<std::size_t>(dim);
        tensors.push_back({name, weights::Storage::bf16, shape, std::span(data).first(bytes)});
        payload += bytes;
    };
    add("model.embed_tokens.weight", {512, 256});
    add("lm_head.weight", {512, 256});
    weights::safetensors::write_file(target / "model.safetensors", tensors);
    tensors.clear();
    payload = 0;
    add("fc.weight", {256, 256});
    add("hidden_norm.weight", {256});
    add("norm.weight", {256});
    add("candidate_selector.hidden_projection.weight", {128, 256});
    add("candidate_selector.predecessor_codebook", {512, 128});
    add("candidate_selector.successor_codebook", {512, 128});
    add("layers.0.input_layernorm.weight", {256});
    add("layers.0.post_attention_layernorm.weight", {256});
    add("layers.0.self_attn.q_norm.weight", {128});
    add("layers.0.self_attn.k_norm.weight", {128});
    add("layers.0.self_attn.q_proj.weight", {256, 256});
    add("layers.0.self_attn.k_proj.weight", {128, 256});
    add("layers.0.self_attn.v_proj.weight", {128, 256});
    add("layers.0.self_attn.o_proj.weight", {256, 256});
    add("layers.0.mlp.gate_proj.weight", {512, 256});
    add("layers.0.mlp.up_proj.weight", {512, 256});
    add("layers.0.mlp.down_proj.weight", {256, 512});
    weights::safetensors::write_file(drafter / "model.safetensors", tensors);
    return payload;
}

cli::PlanHardware hardware(const Options&) {
    cli::PlanHardware hw;
    hw.devices.push_back(test_fixtures::make_gpu_by_vram(24));
    hw.host = test_fixtures::make_host();
    return hw;
}

nlohmann::json plan(const Options& options) {
    std::ostringstream out;
    std::ostringstream err;
    const int rc = cli::run_plan_options(options, true, hardware, out, err);
    if (rc != 0) std::fprintf(stderr, "%s%s", err.str().c_str(), out.str().c_str());
    SEPPIA_TEST_EQ(rc, 0);
    const auto result = nlohmann::json::parse(out.str());
    SEPPIA_TEST_CHECK(result.at("is_feasible").get<bool>());
    return result;
}

std::size_t static_bytes(const Options& options) {
    return plan(options).at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
}

void check_auto_boundary(const cli::PlanHardware& hw) {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.decode_scratch_bytes = 151;
    fp.prefill = gpu::WorkingSet{73};
    gpu::PlanRequest req{};
    req.ctx = {gpu::CtxMode::auto_fit, 65536};
    req.kv_grow = false;
    req.kv_pool_floor_tokens = 16;
    req.vram_reserve_bytes = 0;
    req.kv_host_mode = tier::HostMode::disabled;
    for (int width : {1, 3, 7, 16, 29}) {
        for (std::size_t stride : {13u, 256u, 1023u}) {
            fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {width, stride, 137};
            for (int pages : {32, 63, 64, 65, 257}) {
                for (int edge : {-1, 0, 1}) {
                    const auto threshold = fp.static_dense_bytes +
                                           151 + 73 + 137 + pages * stride;
                    req.vram_budget_bytes = edge < 0 ? threshold - 1 : threshold + edge;
                    const auto p = gpu::plan_memory(hw.devices, hw.host, fp, req);
                    SEPPIA_TEST_CHECK(p.is_feasible);
                    const int expected = pages - (edge < 0);
                    SEPPIA_TEST_EQ(p.fitted_ctx_tokens, expected * width);
                    SEPPIA_TEST_EQ(p.kv_reserved_pages, expected);
                }
            }
        }
    }
}

void check_suffix(const cli::PlanHardware& hw) {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 65536, 0};
    fp.moe_layers.push_back({.layer = 0, .experts = 64, .top_k = 1,
                             .expert_slab_bytes = 128 * k_mib});
    gpu::PlanRequest req{};
    req.ctx = {gpu::CtxMode::auto_fit, 4096};
    req.kv_pool_floor_tokens = 16;
    req.vram_reserve_bytes = 0;
    req.vram_budget_bytes = 9 * k_gib;
    req.kv_host_mode = tier::HostMode::disabled;
    req.spill_mode = SpillMode::gpu;
    const auto plain = gpu::plan_memory(hw.devices, hw.host, fp, req);
    req.has_drafter = true;
    const auto suffix = gpu::plan_memory(hw.devices, hw.host, fp, req);
    SEPPIA_TEST_CHECK(plain.is_feasible && suffix.is_feasible);
    SEPPIA_TEST_EQ(plain.expert_layers.size(), 1u);
    SEPPIA_TEST_EQ(suffix.expert_layers.size(), 1u);
    SEPPIA_TEST_CHECK(plain.expert_layers.front().primary_vram_slots < 64);
    SEPPIA_TEST_EQ(suffix.expert_layers.front().primary_vram_slots,
                   plain.expert_layers.front().primary_vram_slots);
    SEPPIA_TEST_EQ(suffix.cards.front().expert_vram_bytes, plain.cards.front().expert_vram_bytes);
}

void admission_regressions() {
    test::TempDir tmp("admission");
    const auto target = tmp.child("target");
    const auto drafter = tmp.child("neural");
    const auto payload = write_checkpoints(target, drafter);
    Options options{};
    options.model_path = target;
    options.max_batch_slots = 1;
    options.overrides.dense = QuantFormat::bf16;
    options.overrides.is_embed_host = false;
    options.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
    options.kv_grow = false;
    options.kv_pool_floor_tokens = 16;
    options.vram_reserve_bytes = 0;
    auto off = options;
    off.overrides.drafter = draft::Kind::none;
    auto df = options;
    df.overrides.drafter = draft::Kind::dflash2;
    df.overrides.draft = QuantFormat::bf16;
    df.drafter.weights_path = drafter;
    df.drafter.has_dflash2_suffix = false;
    const auto hw = hardware(options);
    const auto detected = models::detect_model(target);
    models::FootprintProbeInput in{};
    in.model_path = target;
    in.config = detected.config;
    in.facts = hw.devices.front().facts;
    in.profile = gpu::pick(in.facts, gpu::Preset::auto_pick, {}, in.config);
    in.profile.drafter = draft::Kind::dflash2;
    in.has_drafter = true;
    int failures = 0;
    const auto check = [&](const char* name, auto fn) {
        const int status = test::run(name, fn);
        std::fprintf(stderr, "ADMISSION %s %s\n", name, status == 0 ? "PASS" : "FAIL");
        failures += status != 0;
    };
    check("valid_source", [&] {
        in.drafter_path = drafter;
        (void)models::probe_footprint(detected, in);
        SEPPIA_TEST_EQ(plan(df).at("spec").at("kind"), "dflash2");
        SEPPIA_TEST_EQ(plan(off).at("spec").at("kind"), "none");
    });
    constexpr std::size_t k_ring_pair_bytes_per_token = 2 * 2 * 1 * 128 * 2;
    check("checkpoint_and_both_rings", [&] {
        const auto plain = static_bytes(off);
        const auto attached = static_bytes(df);
        SEPPIA_TEST_CHECK(attached >= plain);
        const auto charged = attached - plain;
        const auto required = payload + 4096 * k_ring_pair_bytes_per_token;
        std::fprintf(stderr, "drafter bytes charged=%zu payload=%zu required=%zu\n",
                     charged, payload, required);
        SEPPIA_TEST_CHECK(charged >= required);
    });
    check("exact_ring_slope", [&] {
        for (auto fmt : {QuantFormat::bf16, QuantFormat::int8, QuantFormat::int4}) {
            auto opt = df;
            opt.overrides.draft = fmt;
            opt.overrides.ctx->tokens = 16;
            const auto base = static_bytes(opt);
            for (int ctx : {17, 255, 1024, 4095, 4096, 4097, 8192}) {
                opt.overrides.ctx->tokens = ctx;
                SEPPIA_TEST_EQ(static_bytes(opt), base + (std::min(ctx, 4096) - 16) *
                                                         k_ring_pair_bytes_per_token);
            }
        }
    });
    check("ring_cap", [&] {
        auto opt = df;
        opt.overrides.ctx->tokens = 4097;
        SEPPIA_TEST_EQ(static_bytes(opt), static_bytes(df));
    });
    test::write_text_file(tmp.child("zero.gguf"), "");
    test::write_text_file(tmp.child("broken.gguf"), "GGUF");
    for (const char* name : {"missing", "zero.gguf", "broken.gguf"}) {
        check(name, [&] {
            in.drafter_path = tmp.child(name);
            SEPPIA_TEST_THROWS((void)models::probe_footprint(detected, in), std::exception);
        });
    }
    check("forced_without_source", [&] {
        auto forced = options;
        forced.overrides.draft = QuantFormat::int8;
        std::ostringstream out;
        std::ostringstream err;
        SEPPIA_TEST_EQ(cli::run_plan_options(forced, true, hardware, out, err), 2);
        SEPPIA_TEST_CHECK(err.str().find("drafter") != std::string::npos);
    });
    check("resolved_graph", [&] {
        const auto automatic = plan(options);
        const auto plain = plan(off);
        SEPPIA_TEST_EQ(automatic.at("spec").at("kind"), "none");
        SEPPIA_TEST_EQ(automatic.at("cards").at(0).at("scratch_and_graph_bytes"),
                       plain.at("cards").at(0).at("scratch_and_graph_bytes"));
        SEPPIA_TEST_EQ(automatic.at("fitted_ctx_tokens"), plain.at("fitted_ctx_tokens"));
    });
    check("resolved_auto_context", [&] {
        auto bounded = options;
        bounded.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 512000};
        bounded.overrides.kv = kv::Format::fp8;
        bounded.vram_budget_bytes = k_gib;
        const auto automatic = plan(bounded);
        bounded.overrides.drafter = draft::Kind::none;
        const auto plain = plan(bounded);
        const auto expected = plain.at("fitted_ctx_tokens").get<int>();
        SEPPIA_TEST_CHECK(expected >= 16 && expected < bounded.overrides.ctx->tokens);
        SEPPIA_TEST_EQ(automatic.at("spec").at("kind"), "none");
        SEPPIA_TEST_EQ(automatic.at("fitted_ctx_tokens"), expected);
    });
    check("suffix_has_no_device_charge", [&] { check_suffix(hw); });
    check("auto_page_boundaries", [&] { check_auto_boundary(hw); });
    SEPPIA_TEST_EQ(failures, 0);
}

}  // namespace

int main() {
    return seppia::test::run("gpu_admission_regressions", admission_regressions);
}
