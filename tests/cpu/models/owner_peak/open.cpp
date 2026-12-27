#include "core/safetensors.h"
#include "engine/options.h"
#include "models/common/registry.h"
#include "models/owner_peak/owner_peak.h"
#include "plan_fixtures.h"
#include "test_support.h"

#include <array>
#include <span>
#include <stdexcept>
#include <string_view>

namespace {

using namespace seppia;

template <class Exception, class Action>
void require_error(std::string_view expected, Action action) {
    try {
        action();
    } catch (const Exception& e) {
        if (std::string_view(e.what()).find(expected) != std::string_view::npos) return;
        throw;
    }
    test::fail_at(__FILE__, __LINE__, "expected error " + std::string(expected));
}

void check_family() {
    test::TempDir tmp("seppia_owner_peak");
    test::write_text_file(tmp.child("config.json"), R"({"model_type":"owner_peak"})");
    std::array<float, 34 * 64> table{};
    for (std::size_t i = 0; i < table.size(); ++i) table[i] = static_cast<float>(i / 64 + 1);
    std::array<safetensors::WriteTensor, 1> source{{
        {"pair.weight", weights::Storage::f32, {34, 64}, std::as_bytes(std::span(table))},
    }};
    safetensors::write_file(tmp.child("model.safetensors"), source);
    const auto detected = models::detect_model(tmp.path());
    SEPPIA_TEST_EQ(detected.family, models::ArchFamily::owner_peak);
    SEPPIA_TEST_CHECK(models::has_runtime(detected.family));
    SEPPIA_TEST_EQ(models::name_of(detected.family), "owner_peak");

    Options options{};
    options.model_path = tmp.path();
    options.kv_grow = false;
    options.overrides.drafter = draft::Kind::none;
    options.overrides.vision_preference = gpu::VisionPreference::off;
    options.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 34};
    options.overrides.kv = kv::Format::bf16;
    const PlanHardware hardware{{test_fixtures::make_gpu_by_vram(24)},
                                test_fixtures::make_host(64, 48)};
    const auto plan = [&] { return plan_model_memory(options, detected, hardware, false); };
    const auto selected = plan();
    if (!selected.plan.is_feasible) throw std::runtime_error(selected.plan.reject_reason);
    auto config = build_runtime_config(selected, false);
    SEPPIA_TEST_EQ(config.max_ctx_tokens, 34);
    SEPPIA_TEST_EQ(config.memory_plan.cards.at(0).scratch_and_graph_bytes, 17u * 17 * 64 * 4);

    const auto open = [&] { return models::open_model(config, {}); };
    require_error<std::runtime_error>("unsupported model architecture", open);
    models::owner_peak::register_family();
    {
        auto runtime = open();
        SEPPIA_TEST_EQ(runtime->family_name(), "owner_peak");
        for (int width = 1; width <= 33; ++width) {
            SEPPIA_TEST_CHECK(runtime->has_width(width));
            const int left = width * (width + 1) / 2;
            const int right = 34 * 35 / 2 - left;
            SEPPIA_TEST_EQ(runtime->run_step_eager(width)[0], static_cast<float>(64 * left * right));
        }
    }

    auto& bytes = config.memory_plan.cards.at(0).scratch_and_graph_bytes;
    --bytes;
    {
        auto runtime = open();
        for (int width = 1; width <= 33; ++width) {
            if (width == 17) {
                require_error<std::runtime_error>("bump: overflow", [&] { runtime->run_step(width); });
            } else {
                (void)runtime->run_step(width);
            }
        }
    }
    ++bytes;
    test::TempDir bad("seppia_owner_peak_bad_shape");
    test::write_text_file(bad.child("config.json"), R"({"model_type":"owner_peak"})");
    source[0].shape = {64, 34};
    safetensors::write_file(bad.child("model.safetensors"), source);
    options.model_path = bad.path();
    require_error<std::invalid_argument>("pair.weight", [&] {
        plan_model_memory(options, models::detect_model(options.model_path), hardware, false);
    });
}

}  // namespace

int main() { return seppia::test::run("models_owner_peak", check_family); }
