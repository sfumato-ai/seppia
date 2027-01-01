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

#include "seppia/edit.h"
#include "seppia/edit_visit.h"
#include "seppia/engine.h"
#include "seppia/function_ref.h"
#include "seppia/gpu.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/mem.h"
#include "seppia/memory_cost.h"
#include "seppia/model_config.h"
#include "seppia/sampling.h"
#include "seppia/spec.h"
#include "seppia/tier.h"
#include "seppia/types.h"
#include "seppia/version.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#undef min
#undef max

#include "test_support.h"

namespace {

void test_grid_spec_under_minmax_macros() {
    seppia::vision::GridSpec smart{};
    smart.tile_px = 28;
    smart.max_tokens = 16;
    smart.resize_policy = seppia::vision::ResizePolicy::smart_resize_deferred;

    const auto wide = smart.dims(280, 1120);
    SEPPIA_TEST_CHECK(wide.rows > 0 && wide.cols > 0);
    SEPPIA_TEST_CHECK(static_cast<int64_t>(wide.rows) * wide.cols <= smart.max_tokens);

    const auto tall = smart.dims(1120, 280);
    SEPPIA_TEST_CHECK(tall.rows > 0 && tall.cols > 0);
    SEPPIA_TEST_CHECK(static_cast<int64_t>(tall.rows) * tall.cols <= smart.max_tokens);

    seppia::vision::GridSpec bounded{};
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

    const std::size_t avail = seppia::mem::usable_above_floor(
        std::size_t{12} << 30, std::size_t{10} << 30, true, std::size_t{1} << 30);
    SEPPIA_TEST_CHECK(avail == (std::size_t{9} << 30));

    const std::size_t budget = seppia::mem::probe_host_budget(
        mem, std::size_t{1} << 30, std::size_t{12} << 30, std::size_t{1} << 30, false, true, true,
        false, std::size_t{8} << 30);
    SEPPIA_TEST_CHECK(budget > 0 && budget <= (std::size_t{8} << 30));

    const std::size_t kv_pin = seppia::mem::avail_pin_for_host_kv(std::size_t{4} << 30);
    SEPPIA_TEST_CHECK(kv_pin == (std::size_t{4} << 30) - seppia::mem::k_host_kv_runtime_pin_reserve_bytes);

    const std::size_t auto_kv = seppia::mem::auto_host_kv_budget_bytes(
        mem.total_bytes, std::size_t{1} << 30, std::size_t{8} << 30, std::size_t{512} << 20,
        std::size_t{64} << 20);
    SEPPIA_TEST_CHECK(auto_kv == (std::size_t{8} << 30));

    const auto table = seppia::mem::plan_host_table_cache_bytes(
        std::size_t{2} << 30, std::nullopt, mem);
    SEPPIA_TEST_CHECK(table.bytes == (std::size_t{2} << 30) && !table.clamped);

    const std::size_t bounce =
        seppia::mem::pick_vram_park_bounce_bytes(std::size_t{256} << 20, std::size_t{4} << 30);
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
    seppia::gpu::fill_facts_flags(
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

    const auto spec = seppia::weights::format_spec(seppia::weights::QuantFormat::q8_0);
    SEPPIA_TEST_CHECK(spec.qk == 32 && spec.block_bytes == 34);
    SEPPIA_TEST_CHECK(
        seppia::weights::expert_scale_plane_bytes(seppia::weights::QuantFormat::nvfp4, 128, 256) ==
        128u * 16u);

    const auto cfg = seppia::ModelConfig::qwen4_35b_a3b();
    const auto prof = seppia::mem::pick(facts, seppia::mem::Preset::auto_pick, {}, cfg);
    const auto pol =
        seppia::weights::resolve(prof.precision.dense, false, seppia::weights::LayerOverrides{}, cfg);
    SEPPIA_TEST_CHECK(seppia::weights::hash(pol) != 0);
}

int add_one(int x) noexcept { return x + 1; }

void test_function_ref_contracts() {
    seppia::FunctionRef<int(int)> empty;
    SEPPIA_TEST_CHECK(!empty);

    int (*null_fp)(int) = nullptr;
    seppia::FunctionRef<int(int)> from_null_fp(null_fp);
    SEPPIA_TEST_CHECK(!from_null_fp);

    seppia::FunctionRef<int(int)> from_fp(&add_one);
    SEPPIA_TEST_CHECK(static_cast<bool>(from_fp));
    SEPPIA_TEST_CHECK(from_fp(41) == 42);

    seppia::FunctionRef<int(int)> from_bare_fn(add_one);
    SEPPIA_TEST_CHECK(static_cast<bool>(from_bare_fn));
    SEPPIA_TEST_CHECK(from_bare_fn(9) == 10);

    int side = 0;
    auto ret_nonvoid = [&side]() -> int {
        side += 3;
        return side;
    };
    seppia::FunctionRef<void()> void_ref(ret_nonvoid);
    void_ref();
    SEPPIA_TEST_CHECK(side == 3);

    int base = 10;
    auto cap = [&base](int x) { return base + x; };
    static_assert(!std::is_constructible_v<seppia::FunctionRef<int(int)>, decltype(cap)&&>);
    seppia::FunctionRef<int(int)> from_cap(cap);
    SEPPIA_TEST_CHECK(from_cap(5) == 15);
    base = 20;
    SEPPIA_TEST_CHECK(from_cap(5) == 25);

    seppia::FunctionRef<int(int)> copy(from_cap);
    SEPPIA_TEST_CHECK(copy(7) == 27);

    std::function<int(int)> empty_fn;
    seppia::FunctionRef<int(int)> from_empty_fn(empty_fn);
    SEPPIA_TEST_CHECK(!from_empty_fn);
    SEPPIA_TEST_CHECK(from_empty_fn == nullptr);

    std::function<int(int)> live_fn = [](int x) { return x * 3; };
    seppia::FunctionRef<int(int)> from_live_fn(live_fn);
    SEPPIA_TEST_CHECK(static_cast<bool>(from_live_fn));
    SEPPIA_TEST_CHECK(from_live_fn(6) == 18);
}

void test_spec_header_abi_and_minmax() {
    static_assert(std::is_trivially_copyable_v<seppia::spec::TreeCut>);
    static_assert(std::is_trivially_copyable_v<seppia::spec::TreeNodeStats>);
    static_assert(std::is_trivially_copyable_v<seppia::spec::PassStats>);
    static_assert(std::is_trivially_copyable_v<seppia::spec::SlotCaps>);

    seppia::spec::TreeCut cut{};
    cut.target_nodes = 16;
    cut.alt_nodes = 8;
    cut.max_width = 4;
    cut.min_node_prob = 0.05f;
    SEPPIA_TEST_CHECK(cut.target_nodes == 16 && cut.alt_nodes == 8);

    seppia::spec::Caps caps{};
    caps.kind = seppia::spec::Kind::dflash2;
    caps.name = "abi-test";
    caps.max_tokens = 15;
    caps.max_verify_nodes = 16;
    caps.bg_ctx_proj_max_rows = 16;
    SEPPIA_TEST_CHECK(caps.supports_bg_ctx_proj(16));
    SEPPIA_TEST_CHECK(!caps.supports_bg_ctx_proj(17));
    SEPPIA_TEST_CHECK(caps.effective_verify_nodes() == 16);

    bool invoked = false;
    auto cont = [&](const seppia::spec::PassStats& ps) -> bool {
        invoked = true;
        return ps.pass_idx < 2;
    };
    seppia::spec::DraftArgs args{};
    SEPPIA_TEST_EQ(args.rng_counter, 0ULL);
    args.rng_counter = 19ULL;
    args.commit_only = true;
    args.should_continue = cont;
    seppia::spec::PassStats ps{.pass_idx = 1, .nodes = 4, .tail_prob = 0.9f};
    SEPPIA_TEST_EQ(args.rng_counter, 19ULL);
    SEPPIA_TEST_CHECK(args.commit_only);
    SEPPIA_TEST_CHECK(args.should_continue(ps));
    SEPPIA_TEST_CHECK(invoked);

    const uint64_t seed_val = 7ULL;
    const uint64_t ctr_val = 11ULL;
    seppia::spec::GraphStepIo gio{};
    SEPPIA_TEST_CHECK(gio.rng_seed_dev == nullptr);
    SEPPIA_TEST_CHECK(gio.rng_counter_dev == nullptr);
    gio.rng_seed_dev = &seed_val;
    gio.rng_counter_dev = &ctr_val;
    SEPPIA_TEST_CHECK(gio.rng_seed_dev == &seed_val);
    SEPPIA_TEST_CHECK(gio.rng_counter_dev == &ctr_val);
}

}  // namespace

int main() {
    return seppia::test::run("sdk_headers_abi", [] {
        test_grid_spec_under_minmax_macros();
        test_vram_and_host_mem_helpers();
        test_gpu_facts_and_weights_abi();
        test_function_ref_contracts();
        test_spec_header_abi_and_minmax();
    });
}
