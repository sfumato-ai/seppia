#include "cli/plan_core.h"
#include "models/common/registry.h"
#include "plan_fixtures.h"
#include "seppia/vram.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

using namespace seppia;
using gpu::VisionFormat;
using gpu::VisionMode;
using models::ArchFamily;
namespace fs = std::filesystem;

struct SparseTensors {
    nlohmann::json header;
    std::size_t next = 0;

    void add(const std::string& name, std::initializer_list<int> shape) {
        std::size_t bytes = 2;
        for (int d : shape) bytes *= static_cast<std::size_t>(d);
        header[name] = {{"dtype", "BF16"}, {"shape", shape}, {"data_offsets", {next, next + bytes}}};
        next += bytes;
    }

    void write(const fs::path& dir) const {
        fs::create_directories(dir);
        std::ofstream out(dir / "model.safetensors", std::ios::binary);
        auto text = header.dump();
        while (text.size() % 8) text.push_back(' ');
        const uint64_t len = text.size();
        for (int i = 0; i < 8; ++i) out.put(static_cast<char>(len >> (i * 8)));
        out << text;
        out.seekp(static_cast<std::streamoff>(next - 1), std::ios::cur);
        out.put(0);
        out.close();
        SEPPIA_TEST_CHECK(out.good());
    }
};

void write_merger(const fs::path& path) {
    SparseTensors weights;
    const auto linear = [&](const std::string& name, int rows, int cols) {
        weights.add("visual." + name + ".weight", {rows, cols});
        weights.add("visual." + name + ".bias", {rows});
    };
    const auto norm = [&](const std::string& name) {
        for (const char* suffix : {".weight", ".bias"}) {
            weights.add("visual." + name + suffix, {1152});
        }
    };
    weights.add("visual.patch_embed.proj.weight", {1152, 3, 2, 16, 16});
    weights.add("visual.patch_embed.proj.bias", {1152});
    weights.add("visual.pos_embed.weight", {2304, 1152});
    for (int i = 0; i < 27; ++i) {
        const auto layer = "blocks." + std::to_string(i) + ".";
        norm(layer + "norm1");
        norm(layer + "norm2");
        linear(layer + "attn.qkv", 3456, 1152);
        linear(layer + "attn.proj", 1152, 1152);
        linear(layer + "mlp.linear_fc1", 4304, 1152);
        linear(layer + "mlp.linear_fc2", 1152, 4304);
    }
    norm("merger.norm");
    linear("merger.linear_fc1", 4608, 4608);
    linear("merger.linear_fc2", 2048, 4608);
    weights.write(path);
}

void write_inkling(const fs::path& path) {
    SparseTensors weights;
    const auto linear = [&](const std::string& name, int rows, int cols) {
        weights.add(name + ".weight", {rows, cols});
        weights.add(name + ".bias", {rows});
    };
    const std::string base = "model.visual.backbone.";
    weights.add(base + "embeddings.patch_embedding.weight", {1024, 3, 20, 20});
    weights.add(base + "embeddings.position_embedding", {1024, 1024});
    for (const char* name : {"embeddings.class_embedding", "embeddings.cls_position_embedding",
                             "ln_pre.weight", "ln_pre.bias"}) {
        weights.add(base + name, {1024});
    }
    for (int i = 0; i < 23; ++i) {
        const auto layer = base + "layers." + std::to_string(i) + ".";
        for (const char* name : {"ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias",
                                 "ls_1.gamma", "ls_2.gamma"}) {
            weights.add(layer + name, {1024});
        }
        for (const char* name : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
            linear(layer + "self_attn." + name, 1024, 1024);
        }
        linear(layer + "mlp.c_fc", 4096, 1024);
        linear(layer + "mlp.c_proj", 1024, 4096);
    }
    weights.add("model.visual.proj_in.weight", {4096, 4096});
    weights.add("model.visual.proj_out.weight", {2304, 4096});
    weights.write(path);
}

struct Expected {
    std::size_t resident;
    std::size_t staged;
};

Expected expected_merger(VisionFormat fmt) {
    const auto matrix = [fmt](std::size_t rows, std::size_t cols) {
        const auto n = rows * cols;
        switch (fmt) {
            case VisionFormat::bf16: return 2 * n;
            case VisionFormat::int8: return n + 4 * (n / 128);
            case VisionFormat::fp8: return n + 4 * rows;
            case VisionFormat::mxfp8: return n + n / 32 + 8 * rows;
            case VisionFormat::nvfp4: return n / 2 + n / 16 + 8 * rows;
            case VisionFormat::int4: return n / 2 + 4 * (n / 32) + 8 * rows;
            case VisionFormat::auto_pick: break;
        }
        throw std::invalid_argument("unresolved format");
    };
    constexpr std::size_t prologue = 1152 * (768 * 2 + 4 + 2304 * 4) + 256;
    const auto layer = 4 * (9 * 1152 + 4352) + matrix(3456, 1152) + matrix(1152, 1152) +
                       matrix(4352, 1152) + matrix(1152, 4352);
    const auto epilogue = 4 * (2 * 1152 + 4608 + 2048) + matrix(4608, 4608) + matrix(2048, 4608);
    return {prologue + 27 * layer + epilogue, std::max(2 * std::max(prologue, layer), epilogue)};
}

void check_admission(const gpu::ModelFootprint& measured, const Expected& expected) {
    const std::array devices{test_fixtures::make_gpu_by_vram(24)};
    const auto host = test_fixtures::make_host();
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = test_fixtures::k_gib;
    fp.vision_bytes = measured.vision_bytes;
    fp.vision_dynamic_peak_bytes = measured.vision_dynamic_peak_bytes;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 512, 0};
    gpu::PlanRequest req{};
    req.ctx = {gpu::CtxMode::fixed, 16};
    req.kv_grow = false;
    req.kv_host_mode = tier::HostMode::disabled;
    req.vram_reserve_bytes = 0;
    const auto base = fp.static_dense_bytes + 512;
    for (const auto mode : {VisionMode::resident, VisionMode::dynamic}) {
        req.vision_preference = gpu::vision_preference_from_mode(mode);
        const auto threshold = base + (mode == VisionMode::resident ? expected.resident : expected.staged);
        for (const auto budget : {threshold - 1, threshold, threshold + 1}) {
            req.vram_budget_bytes = budget;
            const auto plan = gpu::plan_memory(devices, host, fp, req);
            SEPPIA_TEST_EQ(plan.is_feasible, budget >= threshold);
            if (!plan.is_feasible) continue;
            SEPPIA_TEST_EQ(plan.vision_mode, mode);
            SEPPIA_TEST_EQ(plan.cards.at(0).static_weights_bytes,
                           fp.static_dense_bytes + (mode == VisionMode::resident ? expected.resident : 0));
        }
    }
}

void check_inkling(const fs::path& model, const fs::path& tower) {
    const auto* provider = models::find_family(ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(provider && provider->default_config);
    models::DetectedModel detected{};
    detected.family = ArchFamily::inkling2;
    detected.config = provider->default_config();
    models::FootprintProbeInput in{};
    in.model_path = model;
    in.vision_path = tower;
    in.config = detected.config;
    for (auto mode : {VisionMode::resident, VisionMode::dynamic}) {
        in.profile.vision_mode = mode;
        for (auto fmt : {VisionFormat::bf16, VisionFormat::fp8, VisionFormat::int8}) {
            in.profile.precision.vision = fmt;
            const auto measured = models::probe_footprint(detected, in);
            const auto bytes = [fmt](std::size_t n) {
                return fmt == VisionFormat::bf16 ? 2 * n : n + 4 * (n / 128);
            };
            constexpr std::size_t prologue = 1024 * (1200 * 2 + 1024 * 4 + 3 * 4);
            const auto layer = 4 * (11 * 1024 + 4096) + bytes(12 * 1024 * 1024);
            const auto epilogue = bytes((4096 + 2304) * 4096);
            const Expected expected{prologue + 23 * layer + epilogue, std::max(2 * layer, epilogue)};
            SEPPIA_TEST_EQ(measured.vision_bytes, expected.resident);
            SEPPIA_TEST_EQ(measured.vision_dynamic_peak_bytes, expected.staged);
            check_admission(measured, expected);
        }
        for (auto fmt : {VisionFormat::nvfp4, VisionFormat::int4, VisionFormat::mxfp8}) {
            in.profile.precision.vision = fmt;
            SEPPIA_TEST_THROWS((void)models::probe_footprint(detected, in), std::invalid_argument);
        }
    }
}

void check_formats(const fs::path& model, const fs::path& tower) {
    for (auto family : {ArchFamily::qwen4, ArchFamily::qwen35}) {
        const auto* provider = models::find_family(family);
        SEPPIA_TEST_CHECK(provider && provider->default_config);
        models::DetectedModel detected{};
        detected.family = family;
        detected.config = provider->default_config();
        models::FootprintProbeInput in{};
        in.model_path = model;
        in.vision_path = tower;
        in.config = detected.config;
        in.profile.vision_mode = VisionMode::dynamic;
        for (auto fmt : {VisionFormat::bf16, VisionFormat::fp8, VisionFormat::int8,
                         VisionFormat::int4, VisionFormat::mxfp8, VisionFormat::nvfp4}) {
            in.profile.precision.vision = fmt;
            const auto measured = models::probe_footprint(detected, in);
            const auto expected = expected_merger(fmt);
            SEPPIA_TEST_EQ(measured.vision_bytes, expected.resident);
            SEPPIA_TEST_EQ(measured.vision_dynamic_peak_bytes, expected.staged);
            check_admission(measured, expected);
        }
    }
}

void check_explicit(const fs::path& model, const fs::path& tower) {
    const auto probe = [](const Options&) {
        cli::PlanHardware hardware{};
        hardware.devices.push_back(test_fixtures::make_gpu_by_vram(24));
        hardware.host = test_fixtures::make_host();
        return hardware;
    };
    Options options{};
    options.model_path = model;
    options.overrides.drafter = draft::Kind::none;
    options.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
    for (const auto mode : {VisionMode::dynamic, VisionMode::resident}) {
        options.overrides.vision_preference = gpu::vision_preference_from_mode(mode);
        for (const auto& source : {tower, model, fs::path{}}) {
            if (source.empty()) options.vision_path.reset();
            else options.vision_path = source;
            std::ostringstream out;
            std::ostringstream err;
            const int rc = cli::run_plan_options(options, true, probe, out, err);
            SEPPIA_TEST_EQ(rc, source == tower ? 0 : 2);
            if (rc == 0) {
                SEPPIA_TEST_EQ(
                    nlohmann::json::parse(out.str()).at("vision_mode").get<std::string>(),
                    gpu::name_of(mode));
            } else {
                SEPPIA_TEST_CHECK(err.str().find("vision") != std::string::npos);
            }
        }
    }
}

void test_vision_admission() {
    test::TempDir tmp("vision_admission");
    const auto tower = tmp.child("tower");
    const auto model = tmp.child("model");
    write_merger(tower);
    const auto inkling = tmp.child("inkling");
    write_inkling(inkling);
    SparseTensors target;
    target.add("model.embed_tokens.weight", {256, 2048});
    target.add("lm_head.weight", {256, 2048});
    target.write(model);
    test::write_text_file(model / "config.json",
        R"({"model_type":"qwen35","hidden_size":2048,"intermediate_size":1024,)"
        R"("num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":1,)"
        R"("head_dim":128,"full_attention_interval":4,"vocab_size":256,"mtp_num_hidden_layers":0})");
    const int layouts = test::run("packed_and_staged_bytes", [&] { check_formats(model, tower); });
    const int source = test::run("explicit_source_binding", [&] { check_explicit(model, tower); });
    const int leases = test::run("inkling_resident_and_dynamic", [&] { check_inkling(model, inkling); });
    SEPPIA_TEST_EQ(layouts + source + leases, 0);
}

}  // namespace

int main() {
    return seppia::test::run("models_vision_admission", test_vision_admission);
}
