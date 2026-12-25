#include "engine/options.h"
#include "engine/plan.h"
#include "gpu/layout.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/vram.h"
#include "tier/budget.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>

namespace {

using namespace seppia;

constexpr std::size_t k_kib = std::size_t{1} << 10;
constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;

gpu::DeviceSnapshot make_device(std::size_t total_gib, std::size_t free_gib, bool is_wddm) {
    gpu::DeviceSnapshot d{};
    d.device_id = 0;
    d.facts.cc_major = 8;
    d.facts.cc_minor = 9;
    d.facts.sms = 128;
    d.facts.vram_bytes = total_gib * k_gib;
    d.facts.is_wddm = is_wddm;
    d.facts.is_unified_memory = false;
    d.cuda_free_bytes = free_gib * k_gib;
    d.nvml_free_bytes = free_gib * k_gib;
    d.has_nvml_free = true;
    d.total_vram_bytes = total_gib * k_gib;
    d.is_wddm = is_wddm;
    d.is_unified_memory = false;
    d.vmm_granularity_bytes = 2 * k_mib;
    return d;
}

gpu::ModelFootprint make_small_dense_footprint() {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.embed_bytes = 256 * k_mib;
    fp.lm_head_bytes = 256 * k_mib;
    fp.decode_scratch_bytes = 64 * k_mib;
    fp.prefill = gpu::WorkingSet{128 * k_mib};
    fp.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_by_format[i] = {16, 64 * k_kib, 4 * k_mib};
    }
    return fp;
}

void test_resolve_is_wddm_truth_table() {
    SEPPIA_TEST_CHECK(!gpu::resolve_is_wddm(false, false, false, 0));
    SEPPIA_TEST_CHECK(!gpu::resolve_is_wddm(false, false, true, 0));
    SEPPIA_TEST_CHECK(gpu::resolve_is_wddm(true, false, false, 0));
    SEPPIA_TEST_CHECK(!gpu::resolve_is_wddm(true, false, false, 1));
    SEPPIA_TEST_CHECK(gpu::resolve_is_wddm(false, true, false, 0));
    SEPPIA_TEST_CHECK(!gpu::resolve_is_wddm(true, false, true, 0));
    SEPPIA_TEST_CHECK(!gpu::resolve_is_wddm(false, true, true, 0));
}

void test_startup_and_steady_floor_matrix() {
    struct TierExpect {
        std::size_t vram_gib;
        std::size_t wddm_steady_mib;
    };
    constexpr std::array<TierExpect, 10> k_tiers{{
        {4, 448},
        {6, 640},
        {8, 640},
        {10, 960},
        {12, 960},
        {15, 1280},
        {16, 1280},
        {24, 1280},
        {32, 1280},
        {96, 1280},
    }};

    for (const TierExpect& t : k_tiers) {
        const std::size_t total_bytes = t.vram_gib * k_gib;
        const std::size_t expected_wddm_steady = t.wddm_steady_mib * k_mib;
        SEPPIA_TEST_EQ(vram::wddm_steady_floor_bytes(total_bytes), expected_wddm_steady);
        SEPPIA_TEST_EQ(vram::steady_floor_bytes(true, total_bytes), expected_wddm_steady);
        SEPPIA_TEST_EQ(vram::steady_floor_bytes(false, total_bytes), vram::k_min_safety_bytes);
        SEPPIA_TEST_EQ(engine::compute_steady_vram_floor(true, total_bytes), expected_wddm_steady);
        SEPPIA_TEST_EQ(engine::compute_steady_vram_floor(false, total_bytes),
                       vram::k_min_safety_bytes);

        for (std::size_t free_bytes : {2 * k_gib, total_bytes / 2, total_bytes}) {
            const std::size_t wddm_startup =
                vram::startup_floor_bytes(true, free_bytes, total_bytes);
            const std::size_t wddm_steady = engine::compute_steady_vram_floor(true, total_bytes);
            SEPPIA_TEST_CHECK(wddm_startup >= wddm_steady);
            SEPPIA_TEST_EQ(wddm_startup,
                           std::max(vram::safety_bytes(free_bytes), expected_wddm_steady));

            const std::size_t linux_startup =
                vram::startup_floor_bytes(false, free_bytes, total_bytes);
            SEPPIA_TEST_EQ(linux_startup, vram::safety_bytes(free_bytes));
            SEPPIA_TEST_CHECK(linux_startup >= engine::compute_steady_vram_floor(false, total_bytes));
        }

        for (std::size_t explicit_bytes : {std::size_t{0}, 256 * k_mib, 2048 * k_mib}) {
            SEPPIA_TEST_EQ(vram::steady_floor_bytes(true, total_bytes, explicit_bytes),
                           explicit_bytes);
            SEPPIA_TEST_EQ(vram::steady_floor_bytes(false, total_bytes, explicit_bytes),
                           explicit_bytes);
            SEPPIA_TEST_EQ(engine::compute_steady_vram_floor(true, total_bytes, explicit_bytes),
                           explicit_bytes);
            SEPPIA_TEST_EQ(engine::compute_steady_vram_floor(false, total_bytes, explicit_bytes),
                           explicit_bytes);
            SEPPIA_TEST_EQ(
                vram::startup_floor_bytes(true, total_bytes, total_bytes, explicit_bytes),
                explicit_bytes);
            SEPPIA_TEST_EQ(
                vram::startup_floor_bytes(false, total_bytes, total_bytes, explicit_bytes),
                explicit_bytes);
        }
    }

    const gpu::ModelFootprint fp = make_small_dense_footprint();
    gpu::HostSnapshot host{};
    host.mem = HostMemInfo{64 * k_gib, 48 * k_gib, 48 * k_gib, 0};
    host.pin_limit_bytes = default_host_pin_limit_bytes(64 * k_gib, true);
    host.pin_headroom_bytes = 2 * k_gib;
    host.page_bytes = 4096;
    host.is_windows = false;
    host.is_wddm_host = true;

    gpu::PlanRequest req{};
    req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;

    const std::array<gpu::DeviceSnapshot, 1> dev_wsl2{make_device(24, 23, true)};
    const gpu::MemoryPlan plan_wsl2 = gpu::plan_memory(dev_wsl2, host, fp, req);
    SEPPIA_TEST_CHECK(plan_wsl2.is_feasible);
    SEPPIA_TEST_EQ(plan_wsl2.cards[0].vram_floor_bytes, 1280 * k_mib);
    SEPPIA_TEST_CHECK(plan_wsl2.cards[0].vram_floor_bytes >=
                      engine::compute_steady_vram_floor(true, 24 * k_gib));

    const std::array<gpu::DeviceSnapshot, 1> dev_linux{make_device(24, 23, false)};
    host.is_wddm_host = false;
    const gpu::MemoryPlan plan_linux = gpu::plan_memory(dev_linux, host, fp, req);
    SEPPIA_TEST_CHECK(plan_linux.is_feasible);
    SEPPIA_TEST_EQ(plan_linux.cards[0].vram_floor_bytes, 512 * k_mib);
}

void test_orthogonal_host_pin_limit_and_tier_parity() {
    for (std::size_t ram_gib :
         {std::size_t{8}, std::size_t{16}, std::size_t{32}, std::size_t{64}, std::size_t{128}}) {
        const std::size_t total = ram_gib * k_gib;
        const std::size_t expected_reserve =
            std::clamp(total / 16, std::size_t{1} << 30, std::size_t{2} << 30);
        const std::size_t wddm_lim = default_host_pin_limit_bytes(total, true);
        const std::size_t linux_lim = default_host_pin_limit_bytes(total, false);
        SEPPIA_TEST_EQ(wddm_lim, total / 2 - expected_reserve);
        SEPPIA_TEST_CHECK(wddm_lim < linux_lim);
    }

    const HostMemInfo mem64{64 * k_gib, 52 * k_gib, 52 * k_gib, 0};
    const std::size_t wddm_pin_limit = default_host_pin_limit_bytes(64 * k_gib, true);
    const std::size_t linux_pin_limit = default_host_pin_limit_bytes(64 * k_gib, false);
    SEPPIA_TEST_EQ(wddm_pin_limit, 30 * k_gib);
    SEPPIA_TEST_EQ(linux_pin_limit, 48 * k_gib);

    SEPPIA_TEST_EQ(
        vram::probe_host_budget(mem64, 0, wddm_pin_limit, 2 * k_gib, false, false, true, false),
        wddm_pin_limit);
    SEPPIA_TEST_CHECK(
        vram::probe_host_budget(mem64, 0, wddm_pin_limit, 2 * k_gib, false, false, true, false) <
        vram::probe_host_budget(mem64, 0, linux_pin_limit, 2 * k_gib, false, false, false, false));

    const HostMemInfo wsl_tight{64 * k_gib, 6 * k_gib, 6 * k_gib, 0};
    SEPPIA_TEST_EQ(
        vram::probe_host_budget(wsl_tight, 0, wddm_pin_limit, 1 * k_gib, false, false, true, false),
        2 * k_gib);
    SEPPIA_TEST_EQ(
        vram::probe_host_budget(wsl_tight, 0, linux_pin_limit, 1 * k_gib, false, false, false, false),
        4 * k_gib);

    const HostMemInfo mem32{32 * k_gib, 28 * k_gib, 28 * k_gib, 0};
    const std::size_t win32_lim = default_host_pin_limit_bytes(32 * k_gib, true);
    SEPPIA_TEST_EQ(win32_lim, 14 * k_gib);
    SEPPIA_TEST_EQ(
        vram::probe_host_budget(mem32, 0, win32_lim, 2 * k_gib, false, true, true, false,
                                std::nullopt),
        win32_lim);

    const std::size_t platform_tight = 6 * k_gib;
    SEPPIA_TEST_EQ(
        vram::probe_host_budget(mem32, 0, win32_lim, 2 * k_gib, false, true, true, false,
                                platform_tight),
        platform_tight);

    const std::size_t platform_roomy = 12 * k_gib;
    SEPPIA_TEST_EQ(
        vram::probe_host_budget(mem32, 0, win32_lim, 2 * k_gib, false, true, true, false,
                                platform_roomy),
        platform_roomy);

    const std::size_t platform_huge = 24 * k_gib;
    SEPPIA_TEST_EQ(
        vram::probe_host_budget(mem32, 0, win32_lim, 2 * k_gib, false, true, true, false,
                                platform_huge),
        win32_lim);

    SEPPIA_TEST_EQ(
        vram::probe_host_budget(mem32, 0, 20 * k_gib, 2 * k_gib, true, true, true, false,
                                platform_tight),
        20 * k_gib);

    SEPPIA_TEST_EQ(
        vram::probe_host_budget(mem32, 0, win32_lim, 2 * k_gib, false, true, true, true,
                                platform_roomy),
        std::size_t{0});

    const gpu::ModelFootprint fp = make_small_dense_footprint();
    const std::array<gpu::DeviceSnapshot, 1> dev_wddm{make_device(24, 23, true)};

    struct AxisCase {
        bool is_windows;
        bool is_wddm_host;
        std::optional<std::size_t> platform_budget;
    };
    constexpr std::array<AxisCase, 3> k_cases{{
        {false, false, std::nullopt},
        {false, true, std::nullopt},
        {true, true, 6 * k_gib},
    }};
    for (const AxisCase& tc : k_cases) {
        gpu::HostSnapshot host{};
        host.mem = HostMemInfo{64 * k_gib, 10 * k_gib, 10 * k_gib, 0};
        host.pin_limit_bytes = default_host_pin_limit_bytes(64 * k_gib, tc.is_wddm_host);
        host.pin_headroom_bytes = vram::host_pin_headroom_bytes(64 * k_gib, 0, tc.is_wddm_host);
        host.page_bytes = 4096;
        host.is_windows = tc.is_windows;
        host.is_wddm_host = tc.is_wddm_host;
        host.platform_pin_budget_bytes = tc.platform_budget;

        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;

        const gpu::MemoryPlan plan = gpu::plan_memory(dev_wddm, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        const auto pin_lim = std::ranges::find(
            plan.observed.limits, admission::Resource{admission::ResourceKind::pin},
            &admission::Limit::resource);
        SEPPIA_TEST_CHECK(pin_lim != plan.observed.limits.end());

        const std::size_t tier_budget = tier::detail::resolve_auto_host_budget(
            tier::detail::AutoHostBudgetInput{
                .mem = host.mem,
                .currently_pinned_bytes = 0,
                .pin_limit_bytes = host.pin_limit_bytes,
                .pin_headroom_bytes = host.pin_headroom_bytes,
                .page_bytes = host.page_bytes,
                .full_snapshot_bytes = 512 * k_mib,
                .planned_budget_bytes = 64 * k_gib,
                .has_pin_limit_override = false,
                .is_windows = tc.is_windows,
                .is_wddm_host = tc.is_wddm_host,
                .platform_pin_budget_bytes = tc.platform_budget,
            });
        SEPPIA_TEST_EQ(tier_budget, (pin_lim->account.free_bytes / host.page_bytes) * host.page_bytes);
    }

    PlanHardware hw_a{};
    hw_a.devices.push_back(dev_wddm[0]);
    hw_a.host.is_windows = false;
    hw_a.host.is_wddm_host = false;
    PlanHardware hw_b = hw_a;
    hw_b.host.is_wddm_host = true;
    SEPPIA_TEST_CHECK(hw_a.snapshot_id() != hw_b.snapshot_id());
    PlanHardware hw_c = hw_b;
    hw_c.host.platform_pin_budget_bytes = 6 * k_gib;
    SEPPIA_TEST_CHECK(hw_b.snapshot_id() != hw_c.snapshot_id());
}

}  // namespace

int main() {
    return seppia::test::run("gpu_wsl2_wddm_matrix", [] {
        test_resolve_is_wddm_truth_table();
        test_startup_and_steady_floor_matrix();
        test_orthogonal_host_pin_limit_and_tier_parity();
    });
}
