#include "weights/io/checkpoint.h"
#include "core/os.h"
#include "weights/io/safetensors.h"
#include "engine/options.h"
#include "gguf_writer.h"
#include "plan_fixtures.h"
#include "test_support.h"

#include <array>
#include <filesystem>
#include <span>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::engine;
namespace fs = std::filesystem;

enum class Role { target, overlay, drafter };

void write_tensor(const fs::path& path, Role role, bool reshaped, float value) {
    const std::vector<float> payload(256, value);
    if (role == Role::overlay) {
        const weights::safetensors::WriteTensor tensor{
            .name = "blk.0.attn_q.weight",
            .storage = weights::Storage::f32,
            .shape = reshaped ? std::vector<int64_t>{4, 64} : std::vector<int64_t>{8, 32},
            .data = std::as_bytes(std::span(payload))};
        weights::safetensors::write_file(path, std::span(&tensor, 1));
        return;
    }
    const bool is_target = role == Role::target;
    test::GgufWriter writer;
    writer.header(1, is_target ? 6 : 1);
    writer.kv_str("general.architecture", "nemochonk");
    if (is_target) {
        writer.kv_u32("nemochonk.embedding_length", 256);
        writer.kv_u32("nemochonk.block_count", 4);
        writer.kv_u32("nemochonk.attention.head_count", 4);
        writer.kv_u32("nemochonk.attention.head_count_kv", 1);
        writer.kv_str("nemochonk.hybrid_layer_pattern", "M-ME*EM-");
    }
    const auto* name = is_target ? "output_norm.weight" : "mtp.eh_proj.weight";
    if (reshaped) writer.add_f32_tensor(name, {64, 4}, payload);
    else writer.add_f32_tensor(name, {32, 8}, payload);
    writer.emit_tensors(32);
    writer.write_to(path);
}

void replace_file(const fs::path& original, const fs::path& replacement) {
    SEPPIA_TEST_EQ(fs::file_size(replacement), fs::file_size(original));
    const auto stamp = fs::last_write_time(original);
    fs::last_write_time(replacement, stamp);
    os::atomic_replace(replacement, original);
    SEPPIA_TEST_EQ(fs::last_write_time(original), stamp);
}

void test_handoff() {
    constexpr std::array k_roles{Role::target, Role::overlay, Role::drafter};
    test::TempDir tmp("checkpoint_handoff");
    const std::array paths{tmp.child("nemo.gguf"), tmp.child("override.safetensors"),
                           tmp.child("mtp-Q8_0.gguf")};
    Options options{};
    options.model_path = paths[0];
    options.extra_weights.push_back(paths[1]);
    options.drafter.weights_path = paths[2];
    options.overrides.drafter = draft::Kind::mtp;
    options.overrides.ctx = parse_ctx_limit("1024");
    options.max_batch_slots = 1;
    const PlanHardware hardware{{test_fixtures::make_gpu_by_vram(24)}, test_fixtures::make_host()};
    for (std::size_t i = 0; i < k_roles.size(); ++i) {
        for (bool reshape : {false, true}) {
            for (std::size_t j = 0; j < paths.size(); ++j) {
                write_tensor(paths[j], k_roles[j], false, 1.0f);
            }
            const auto detected = models::detect_model(options.model_path);
            const auto selected = plan_model_memory(options, detected, hardware);
            SEPPIA_TEST_CHECK(selected.plan.is_feasible && selected.has_drafter());
            const auto cfg = plan_runtime_config(selected, false);
            SEPPIA_TEST_EQ(cfg.model_path, paths[0]);
            SEPPIA_TEST_EQ(cfg.extra_weights.at(0), paths[1]);
            SEPPIA_TEST_EQ(cfg.drafter_path.value(), paths[2]);
            const auto replacement = tmp.child("new" + paths[i].extension().string());
            write_tensor(replacement, k_roles[i], reshape, reshape ? 1.0f : 2.0f);
            replace_file(paths[i], replacement);
            SEPPIA_TEST_THROWS((void)plan_runtime_config(selected, false), std::runtime_error);
        }
    }
}

void test_side_inputs() {
    test::TempDir tmp("source_generation");
    const auto adapter = tmp.child("adapter");
    const auto file = [&](const char* name) {
        const auto path = tmp.child(name);
        test::write_text_file(path, "old");
        return path;
    };
    ResolvedOptions options;
    auto& edit = options.options.edit;
    edit.ablation_path = file("ablation");
    edit.steer_path = file("steering");
    edit.control_vectors.push_back({file("control"), 1.0f});
    auto& draft = options.options.drafter;
    draft.shortlist_path = file("shortlist");
    draft.suffix_corpus_path = file("suffix");
    draft.expert_profile_path = file("profile");
    models::FootprintProbeInput probe;
    probe.model_path = file("target.gguf");
    probe.host_table_path = file("ple.gguf");
    probe.has_drafter = true;
    const auto weights = file("adapter/adapter_model.safetensors");
    const auto config = file("adapter/adapter_config.json");
    probe.loras.push_back({adapter, 1.0f});
    models::VisionSource vision;
    vision.path = file("vision.gguf");
    for (const auto& path : {*vision.path, *probe.host_table_path, weights, config,
                             *edit.ablation_path, *edit.steer_path, edit.control_vectors[0].path,
                             *draft.shortlist_path, *draft.suffix_corpus_path, *draft.expert_profile_path}) {
        const auto frozen = Sources::capture(options, probe, vision);
        const auto next = file("replacement");
        frozen.revalidate();
        test::write_text_file(next, "new");
        replace_file(path, next);
        SEPPIA_TEST_THROWS(frozen.revalidate(), std::runtime_error);
        const auto current = Sources::capture(options, probe, vision);
        SEPPIA_TEST_CHECK(current.id() != frozen.id());
        current.revalidate();
    }
}

}  // namespace

int main() {
    return seppia::test::run("engine_sources", [] {
        test_handoff();
        test_side_inputs();
    });
}
