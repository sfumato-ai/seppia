#if defined(_WIN32)
#ifdef NOMINMAX
#undef NOMINMAX
#endif
#include <windows.h>
#if !defined(min) || !defined(max)
#error "Expected <windows.h> without NOMINMAX to define min/max macros"
#endif
#else
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif

#include "seppia/admission.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/edit_visit.h"
#include "seppia/engine.h"
#include "seppia/expert_types.h"
#include "seppia/gpu.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/memory_cost.h"
#include "seppia/memory_plan.h"
#include "seppia/model_config.h"
#include "seppia/tier.h"
#include "seppia/types.h"
#include "seppia/vram.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#undef min
#undef max

#include "test_support.h"

namespace {

void test_grid_spec_under_minmax_macros() {
    seppia::image::GridSpec smart{};
    smart.tile_px = 28;
    smart.max_tokens = 16;
    smart.resize_policy = seppia::image::ResizePolicy::smart_resize_deferred;

    const auto wide = smart.dims(280, 1120);
    SEPPIA_TEST_CHECK(wide.rows > 0 && wide.cols > 0);
    SEPPIA_TEST_CHECK(static_cast<int64_t>(wide.rows) * wide.cols <= smart.max_tokens);

    const auto tall = smart.dims(1120, 280);
    SEPPIA_TEST_CHECK(tall.rows > 0 && tall.cols > 0);
    SEPPIA_TEST_CHECK(static_cast<int64_t>(tall.rows) * tall.cols <= smart.max_tokens);

    seppia::image::GridSpec bounded{};
    bounded.tile_px = 40;
    bounded.max_side_px = 160;
    const auto clamped = bounded.dims(400, 200);
    SEPPIA_TEST_CHECK(clamped.rows == 4 && clamped.cols == 2 && clamped.tokens == 8);
}

void test_vram_and_host_mem_helpers() {
    const seppia::HostMemInfo mem{
        .total_bytes = std::size_t{32} << 30,
        .available_bytes = std::size_t{20} << 30,
        .commit_available_bytes = std::size_t{16} << 30,
    };
    SEPPIA_TEST_CHECK(mem.effective_available_bytes() == (std::size_t{16} << 30));
    SEPPIA_TEST_CHECK(seppia::default_host_pin_limit_bytes(mem.total_bytes, false) > 0);
    SEPPIA_TEST_CHECK(seppia::default_host_pin_limit_bytes(mem.total_bytes, true) > 0);

    const std::size_t avail = seppia::vram::usable_above_floor(
        std::size_t{12} << 30, std::size_t{10} << 30, true, std::size_t{1} << 30);
    SEPPIA_TEST_CHECK(avail == (std::size_t{9} << 30));

    const std::size_t uma = seppia::vram::usable_above_floor_uma(
        std::size_t{12} << 30, std::size_t{10} << 30, true, std::size_t{8} << 30, true,
        std::size_t{1} << 30);
    SEPPIA_TEST_CHECK(uma == (std::size_t{7} << 30));

    const std::size_t budget = seppia::vram::probe_host_budget(
        mem, std::size_t{1} << 30, std::size_t{12} << 30, std::size_t{1} << 30, false, true, true,
        false, std::size_t{8} << 30);
    SEPPIA_TEST_CHECK(budget > 0 && budget <= (std::size_t{8} << 30));

    const std::size_t kv_pin = seppia::vram::avail_pin_for_host_kv(std::size_t{4} << 30);
    SEPPIA_TEST_CHECK(kv_pin == (std::size_t{4} << 30) - seppia::vram::k_host_kv_runtime_pin_reserve_bytes);

    const std::size_t auto_kv = seppia::vram::auto_host_kv_budget_bytes(
        mem.total_bytes, std::size_t{1} << 30, std::size_t{8} << 30, std::size_t{512} << 20,
        std::size_t{64} << 20);
    SEPPIA_TEST_CHECK(auto_kv == (std::size_t{8} << 30));

    const auto table = seppia::vram::resolve_host_table_cache_bytes(
        std::size_t{2} << 30, std::nullopt, mem);
    SEPPIA_TEST_CHECK(table.bytes == (std::size_t{2} << 30) && !table.clamped);

    const std::size_t bounce =
        seppia::vram::choose_vram_park_bounce_bytes(std::size_t{256} << 20, std::size_t{4} << 30);
    SEPPIA_TEST_CHECK(bounce == (std::size_t{64} << 20));
}

void test_gpu_facts_and_weights_abi() {
    SEPPIA_TEST_CHECK(!seppia::gpu::has_sm120a_image(80));
    SEPPIA_TEST_CHECK(!seppia::gpu::has_sm120a_image(86));
    SEPPIA_TEST_CHECK(!seppia::gpu::has_sm120a_image(89));

    seppia::gpu::Facts facts{};
    facts.cc_major = 8;
    facts.cc_minor = 9;
    facts.sms = 128;
    facts.vram_bytes = std::size_t{24} << 30;
    seppia::gpu::compute_facts_flags(
        facts, seppia::gpu::FactsFlagInput{
                   .cc_major = 8,
                   .cc_minor = 9,
                   .cuda_toolkit_version = 13040,
                   .cuda_runtime_version = 13040,
                   .cuda_driver_version = 13040,
                   .has_coop_launch = true,
                   .has_l2_hints_compiled = true,
                   .has_sm120a_image = false,
               });
    SEPPIA_TEST_CHECK(facts.has_fp8);
    SEPPIA_TEST_CHECK(!facts.has_block_scaled_mma);

    const auto bytes = seppia::weights::storage_bytes(seppia::weights::Storage::q8_0, 256, 4);
    SEPPIA_TEST_CHECK(bytes.has_value() && *bytes == std::size_t{4} * 8 * 34);

    const auto cfg = seppia::ModelConfig::qwen4_35b_a3b();
    const auto prof = seppia::gpu::pick(facts, seppia::gpu::Preset::auto_pick, {}, cfg);
    const auto pol =
        seppia::weights::resolve(prof.precision.dense, false, seppia::weights::LayerOverrides{}, cfg);
    SEPPIA_TEST_CHECK(seppia::weights::hash(pol) != 0);
}

}  // namespace

int main() {
    return seppia::test::run("sdk_headers_abi", [] {
        test_grid_spec_under_minmax_macros();
        test_vram_and_host_mem_helpers();
        test_gpu_facts_and_weights_abi();
    });
}
