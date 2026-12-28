#include "mem/admission.h"
#include "mem/layout.h"
#include "mem/plan.h"
#include "models/common/model.h"
#include "models/common/reclaim.h"
#include "plan_fixtures.h"
#include "seppia/memory_cost.h"
#include "seppia/vram.h"
#include "test_support.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {

using namespace seppia;
using test_fixtures::k_gib;
using test_fixtures::k_mib;

void test_bug1_steady_floor_after_load() {
    models::RuntimeConfig config{};
    config.vram_floor_bytes = 2560 * k_mib;
    config.steady_vram_floor_bytes = 512 * k_mib;
    config.has_explicit_vram_reserve = false;
    SEPPIA_TEST_EQ(config.inference_vram_floor_bytes(), 512 * k_mib);

    config.has_explicit_vram_reserve = true;
    SEPPIA_TEST_EQ(config.inference_vram_floor_bytes(), 2560 * k_mib);

    const vram::VramHeadroom wddm = vram::compute_headroom(vram::VramProbeInput{
        .cuda_free_bytes = 24 * k_gib,
        .total_vram_bytes = 24 * k_gib,
        .is_wddm = true,
        .has_explicit_reserve = false,
    });
    SEPPIA_TEST_CHECK(wddm.steady_floor_bytes <= wddm.startup_floor_bytes);
    SEPPIA_TEST_EQ(wddm.startup_floor_bytes,
                   vram::startup_floor_bytes(true, 24 * k_gib, 24 * k_gib));
    SEPPIA_TEST_EQ(wddm.steady_floor_bytes, vram::steady_floor_bytes(true, 24 * k_gib));
}

void test_bug2_shared_effective_vram_budget() {
    gpu::DeviceSnapshot dev = test_fixtures::make_device(0, 24, 22 * 1024, 8, 9, 128, 1008);
    dev.process_used_bytes = 512 * k_mib;

    gpu::PlanRequest request{};
    request.vram_budget_bytes = 16 * k_gib;
    const std::optional<std::size_t> effective = gpu::effective_vram_budget(dev, request);
    SEPPIA_TEST_CHECK(effective.has_value());
    SEPPIA_TEST_EQ(*effective, 16 * k_gib - 512 * k_mib - vram::k_min_safety_bytes);

    request.vram_reserve_bytes = 0;
    const std::optional<std::size_t> effective_zero_reserve =
        gpu::effective_vram_budget(dev, request);
    SEPPIA_TEST_CHECK(effective_zero_reserve.has_value());
    SEPPIA_TEST_EQ(*effective_zero_reserve, 16 * k_gib - 512 * k_mib);
    request.vram_reserve_bytes.reset();

    gpu::PlanRequest empty_request{};
    SEPPIA_TEST_CHECK(!gpu::effective_vram_budget(dev, empty_request).has_value());

    dev.process_used_bytes = 16 * k_gib;
    const std::optional<std::size_t> effective_clamped = gpu::effective_vram_budget(dev, request);
    SEPPIA_TEST_CHECK(effective_clamped.has_value());
    SEPPIA_TEST_EQ(*effective_clamped, std::size_t{1});
}

void test_bug3_reconcile_pages_aligned_slabs_ram_and_no_wddm_cushion() {
    gpu::KvFormatFootprint layout{};
    layout.page_tokens = 16;
    layout.vmm_grow_chunk_bytes = 2 * k_mib;
    layout.granularity_bytes = 2 * k_mib;
    layout.keys = {4096, 32};
    layout.values = {4096, 32};
    layout.index = {1024, 32};

    mem::ReconcileInput base{};
    base.planned_reserved_pages = 2048;
    base.initial_mapped_pages = 512;
    base.free_vram_bytes = 2 * k_gib;
    base.steady_floor_bytes = 512 * k_mib;
    base.vmm_granularity_bytes = 2 * k_mib;
    base.kv_layout = layout;
    base.uses_kv_resident = true;
    base.host_pin_headroom_bytes = 16 * k_gib;
    base.host_ram_headroom_bytes = 16 * k_gib;
    base.host_page_bytes = 4096;
    base.is_auto_ctx = true;

    const int plenty = mem::reconcile_pages(base);
    SEPPIA_TEST_EQ(plenty, 2048);

    const auto extent_for = [](std::size_t pages) {
        return vram::compute_kv_extent(vram::KvExtentInput{
            .pages = pages,
            .granularity_bytes = 2 * k_mib,
            .k_stride_bytes = 4096,
            .k_copies = 32,
            .v_stride_bytes = 4096,
            .v_copies = 32,
            .index_stride_bytes = 1024,
            .index_copies = 32,
            .uses_kv_resident = true,
            .host_page_bytes = 4096,
        });
    };
    const std::size_t one_slab = extent_for(1024).host_bytes - extent_for(512).host_bytes;
    SEPPIA_TEST_CHECK(one_slab > 0);
    SEPPIA_TEST_EQ(one_slab % 4096, std::size_t{0});

    const vram::KvExtent fixed_resident = vram::compute_kv_extent(vram::KvExtentInput{
        .pages = 512,
        .fixed_bytes = 64 * k_mib,
        .granularity_bytes = 2 * k_mib,
        .k_stride_bytes = 4096,
        .k_copies = 32,
        .v_stride_bytes = 4096,
        .v_copies = 32,
        .index_stride_bytes = 1024,
        .index_copies = 32,
        .uses_kv_resident = true,
        .host_page_bytes = 4096,
    });
    SEPPIA_TEST_CHECK(fixed_resident.valid);
    SEPPIA_TEST_CHECK(fixed_resident.vram_bytes >= 64 * k_mib);

    mem::ReconcileInput ram_tight = base;
    ram_tight.host_pin_headroom_bytes = 16 * k_gib;
    ram_tight.host_ram_headroom_bytes = one_slab + 4096;
    const int ram_clamped = mem::reconcile_pages(ram_tight);
    SEPPIA_TEST_EQ(ram_clamped, 1024);

    mem::ReconcileInput slab_edge = base;
    slab_edge.host_pin_headroom_bytes = one_slab - 1;
    slab_edge.host_ram_headroom_bytes = one_slab - 1;
    const int edge_clamped = mem::reconcile_pages(slab_edge);
    SEPPIA_TEST_EQ(edge_clamped, 512);
}

void test_bug4_and_bug6_reclaim_modes_and_order() {
    using models::ReclaimAction;
    using models::ReclaimMode;
    using models::ReclaimState;
    using models::ReclaimStep;
    using models::next_reclaim_step;

    const ReclaimStep s1 = next_reclaim_step(ReclaimState{
        .free_vram_bytes = 64 * k_mib,
        .need_bytes = 128 * k_mib,
        .reservoir_bytes = 32 * k_mib,
        .can_release_scratch = true,
        .can_clear_caches = true,
        .can_lend_moe = true,
        .mode = ReclaimMode::strict_floor,
        .floor_bytes = 128 * k_mib,
    });
    SEPPIA_TEST_EQ(s1.action, ReclaimAction::clear_reservoir);
    SEPPIA_TEST_EQ(s1.deficit_bytes, 192 * k_mib);

    const ReclaimStep s2 = next_reclaim_step(ReclaimState{
        .free_vram_bytes = 64 * k_mib,
        .need_bytes = 128 * k_mib,
        .reservoir_bytes = 0,
        .can_release_scratch = true,
        .can_clear_caches = true,
        .can_lend_moe = true,
        .mode = ReclaimMode::advisory,
        .floor_bytes = 128 * k_mib,
    });
    SEPPIA_TEST_EQ(s2.action, ReclaimAction::release_scratch);
    SEPPIA_TEST_EQ(s2.deficit_bytes, 192 * k_mib);

    const ReclaimStep adv_exhaust = next_reclaim_step(ReclaimState{
        .free_vram_bytes = 64 * k_mib,
        .need_bytes = 128 * k_mib,
        .mode = ReclaimMode::advisory,
        .floor_bytes = 128 * k_mib,
    });
    SEPPIA_TEST_EQ(adv_exhaust.action, ReclaimAction::none);
    SEPPIA_TEST_EQ(adv_exhaust.deficit_bytes, 192 * k_mib);

    const ReclaimStep adv_sat = next_reclaim_step(ReclaimState{
        .free_vram_bytes = 64 * k_mib,
        .need_bytes = vram::k_size_max - 16,
        .can_lend_moe = true,
        .prev_lent_bytes = vram::k_size_max - 8,
        .mode = ReclaimMode::advisory,
        .floor_bytes = 128 * k_mib,
    });
    SEPPIA_TEST_EQ(adv_sat.action, ReclaimAction::lend_moe);
    SEPPIA_TEST_EQ(adv_sat.target_lent_bytes, vram::k_size_max);

    SEPPIA_TEST_THROWS(
        (void)next_reclaim_step(ReclaimState{
            .free_vram_bytes = 64 * k_mib,
            .need_bytes = 128 * k_mib,
            .mode = ReclaimMode::strict_floor,
            .floor_bytes = 128 * k_mib,
        }),
        std::runtime_error);
}

void test_bug5_explicit_reserve_ssot() {
    const vram::VramHeadroom explicit_res = vram::compute_headroom(vram::VramProbeInput{
        .cuda_free_bytes = 20 * k_gib,
        .total_vram_bytes = 24 * k_gib,
        .is_wddm = true,
        .explicit_reserve_bytes = 768 * k_mib,
        .has_explicit_reserve = true,
    });
    SEPPIA_TEST_EQ(explicit_res.startup_floor_bytes, 768 * k_mib);
    SEPPIA_TEST_EQ(explicit_res.steady_floor_bytes, 768 * k_mib);
    SEPPIA_TEST_EQ(explicit_res.usable_steady_bytes, 20 * k_gib - 768 * k_mib);
}

void test_bug7_pin_budget_ssot() {
    const vram::HostPinBudget win_b = vram::compute_pin_budget(vram::PinBudgetInput{
        .total_ram_bytes = 64 * k_gib,
        .available_ram_bytes = 32 * k_gib,
        .effective_available_ram_bytes = 32 * k_gib,
        .commit_available_bytes = 40 * k_gib,
        .pinned_bytes = 2 * k_gib,
        .pin_limit_bytes = 48 * k_gib,
        .pin_headroom_bytes = 2 * k_gib,
        .has_pin_limit_override = false,
        .is_windows = true,
        .is_wddm_host = true,
        .is_unified_memory = false,
        .platform_pin_budget_bytes = 16 * k_gib,
        .has_platform_pin_budget = true,
    });
    SEPPIA_TEST_EQ(win_b.usable_bytes, 16 * k_gib);
    SEPPIA_TEST_EQ(win_b.effective_cap_bytes, 18 * k_gib);

    const vram::HostPinBudget uma_b = vram::compute_pin_budget(vram::PinBudgetInput{
        .total_ram_bytes = 64 * k_gib,
        .available_ram_bytes = 32 * k_gib,
        .effective_available_ram_bytes = 32 * k_gib,
        .pin_limit_bytes = 48 * k_gib,
        .is_unified_memory = true,
    });
    SEPPIA_TEST_EQ(uma_b.usable_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(uma_b.effective_cap_bytes, std::size_t{0});
}

void test_bug8_kv_disable_reason_enum() {
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::none), std::string_view{""});
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::kv_resident_active),
                   std::string_view{"kv_resident_active"});
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::unsupported_model),
                   std::string_view{"unsupported_model"});
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::user_disabled),
                   std::string_view{"user_disabled"});
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::unified_memory),
                   std::string_view{"unified_memory"});
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::insufficient_free_ram),
                   std::string_view{"insufficient_free_ram"});
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::no_mapped_host_memory),
                   std::string_view{"no_mapped_host_memory"});
    SEPPIA_TEST_EQ(gpu::name_of(gpu::KvDisableReason::sealed_unsupported),
                   std::string_view{"kv_resident_sealed_unsupported"});
}

}  // namespace

int main() {
    return seppia::test::run("mem_memory_bugs", [] {
        test_bug1_steady_floor_after_load();
        test_bug2_shared_effective_vram_budget();
        test_bug3_reconcile_pages_aligned_slabs_ram_and_no_wddm_cushion();
        test_bug4_and_bug6_reclaim_modes_and_order();
        test_bug5_explicit_reserve_ssot();
        test_bug7_pin_budget_ssot();
        test_bug8_kv_disable_reason_enum();
    });
}
