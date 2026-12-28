#include "core/perf.h"
#include "models/common/pruned_head.h"
#include "seppia/kv.h"
#include "cli/plan_format.h"
#include "mem/layout.h"
#include "seppia/vram.h"
#include "test_support.h"
#include "tier/budget.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

constexpr std::size_t k_kib = std::size_t{1} << 10;
constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;
constexpr std::size_t k_page_bytes = 4096;

gpu::DeviceSnapshot make_device(std::size_t total_gib, std::size_t free_gib,
                                bool is_unified_memory) {
    gpu::DeviceSnapshot d{};
    d.device_id = 0;
    std::snprintf(d.facts.name.data(), d.facts.name.size(), "%s",
                  is_unified_memory ? "Unified-Test" : "Discrete-Test");
    d.facts.cc_major = 8;
    d.facts.cc_minor = 6;
    d.facts.sms = 82;
    d.facts.vram_bytes = total_gib * k_gib;
    d.facts.has_fp8 = false;
    d.facts.has_l2_evict_first = true;
    d.cuda_free_bytes = free_gib * k_gib;
    d.nvml_free_bytes = free_gib * k_gib;
    d.has_nvml_free = true;
    d.total_vram_bytes = total_gib * k_gib;
    d.is_unified_memory = is_unified_memory;
    return d;
}

gpu::HostSnapshot make_host(std::size_t total_gib, std::size_t avail_gib,
                            std::size_t pinned_gib, bool is_windows) {
    gpu::HostSnapshot h{};
    h.mem.total_bytes = total_gib * k_gib;
    h.mem.available_bytes = avail_gib * k_gib;
    h.mem.commit_available_bytes = avail_gib * k_gib;
    h.pinned_bytes = pinned_gib * k_gib;
    h.pin_limit_bytes = (total_gib / 2) * k_gib;
    h.pin_headroom_bytes = 512 * k_mib;
    h.page_bytes = k_page_bytes;
    h.is_windows = is_windows;
    h.supports_avx2 = true;
    h.usable_physical_cores = 16;
    return h;
}

gpu::ModelFootprint make_spilled_moe_footprint() {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = 3 * k_gib;
    fp.embed_bytes = 1 * k_gib;
    fp.lm_head_bytes = 1 * k_gib;
    fp.pruned_unembed_bytes = 96 * k_mib;
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.prefill = gpu::WorkingSet{256 * k_mib};
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.bytes_per_checkpoint = 16 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.default_kv_format = kv::Format::k8v4;
    fp.moe_layers.resize(40);
    for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
        gpu::LayerExpertFootprint& layer = fp.moe_layers[i];
        layer.layer = static_cast<int>(i);
        layer.experts = 256;
        layer.top_k = 8;
        layer.expert_slab_bytes = 1536 * k_kib;
    }
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_by_format[i] = {16, 64 * k_kib, 4 * k_mib};
    }
    return fp;
}

gpu::ModelFootprint make_dense_footprint() {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = 6 * k_gib;
    fp.embed_bytes = 512 * k_mib;
    fp.lm_head_bytes = 512 * k_mib;
    fp.pruned_unembed_bytes = 64 * k_mib;
    fp.decode_scratch_bytes = 96 * k_mib;
    fp.prefill = gpu::WorkingSet{192 * k_mib};
    fp.bytes_per_slot_state = 8 * k_mib;
    fp.bytes_per_checkpoint = 8 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.default_kv_format = kv::Format::k8v4;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_by_format[i] = {16, 128 * k_kib, 4 * k_mib};
    }
    return fp;
}

struct MatrixRow {
    const char* name;
    bool is_moe;
    bool is_windows;
    bool is_unified_memory;
    std::size_t vram_gib;
    std::size_t ram_total_gib;
    std::size_t ram_avail_gib;
    std::size_t pre_pinned_gib;
    int ctx_tokens;
    tier::HostMode kv_host_mode;
    bool expect_enabled;
    const char* expect_disable_reason;
    std::size_t max_expected_bytes;
};

constexpr std::array<MatrixRow, 10> k_matrix_rows{{
    {"linux_3090_moe_high_pinned_small_ctx", true, false, false, 20, 64, 52, 0, 8192,
     tier::HostMode::auto_size, true, "", 16 * k_gib},
    {"linux_3090_moe_high_pinned_large_ctx", true, false, false, 20, 64, 52, 0, 262144,
     tier::HostMode::auto_size, true, "", 16 * k_gib},
    {"linux_dense_low_pinned_small_ctx", false, false, false, 24, 64, 56, 0, 8192,
     tier::HostMode::auto_size, true, "", 32 * k_gib},
    {"windows_moe_high_pinned_small_ctx", true, true, false, 20, 64, 54, 0, 8192,
     tier::HostMode::auto_size, true, "", 16 * k_gib},
    {"windows_dense_moderate_ram_small_ctx", false, true, false, 24, 32, 24, 0, 8192,
     tier::HostMode::auto_size, true, "", 16 * k_gib},
    {"unified_memory_dense_auto_disabled", false, false, true, 24, 32, 28, 0, 8192,
     tier::HostMode::auto_size, false, "unified_memory", 0},
    {"linux_user_disabled", false, false, false, 24, 64, 56, 0, 8192,
     tier::HostMode::disabled, false, "user_disabled", 0},
    {"windows_user_disabled", false, true, false, 24, 64, 56, 0, 8192,
     tier::HostMode::disabled, false, "user_disabled", 0},
    {"linux_low_free_ram_disabled", false, false, false, 24, 32, 2, 0, 8192,
     tier::HostMode::auto_size, false, "insufficient_free_ram", 0},
    {"windows_low_free_ram_disabled", false, true, false, 24, 32, 4, 0, 8192,
     tier::HostMode::auto_size, false, "insufficient_free_ram", 0},
}};

void verify_matrix_pass(const gpu::ModelFootprint& moe_fp, const gpu::ModelFootprint& dense_fp,
                        bool check_json) {
    for (const MatrixRow& row : k_matrix_rows) {
        const gpu::ModelFootprint& fp = row.is_moe ? moe_fp : dense_fp;
        const gpu::DeviceSnapshot dev =
            make_device(row.vram_gib, row.vram_gib - 1, row.is_unified_memory);
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        const gpu::HostSnapshot host =
            make_host(row.ram_total_gib, row.ram_avail_gib, row.pre_pinned_gib, row.is_windows);

        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, row.ctx_tokens};
        req.kv_format = kv::Format::k8v4;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.kv_host_mode = row.kv_host_mode;
        req.is_embed_host = row.is_moe && !row.is_unified_memory;

        const gpu::MemoryPlan plan = gpu::plan_memory(devs, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);

        if (check_json) {
            const nlohmann::json j = nlohmann::json::parse(cli::format_plan(plan, true));
            SEPPIA_TEST_EQ(j.at("host_kv_budget_bytes").get<std::size_t>(),
                           plan.host_kv_budget_bytes);
            SEPPIA_TEST_EQ(j.at("host_kv_disable_reason").get<std::string>(),
                           std::string(gpu::name_of(plan.host_kv_disable_reason)));
        }

        const std::size_t already_pinned = vram::sat_add(
            vram::sat_add(host.pinned_bytes, plan.is_embed_host ? fp.embed_bytes : 0),
            vram::sat_add(plan.expert_ram_bytes, plan.ple_host_ram_bytes));
        const std::size_t full_snapshot =
            vram::sat_add(plan.cards[0].kv_reserved_bytes, fp.bytes_per_checkpoint);

        if (row.expect_enabled) {
            SEPPIA_TEST_CHECK(plan.host_kv_budget_bytes > 0);
            SEPPIA_TEST_CHECK(plan.host_kv_budget_bytes <= row.max_expected_bytes);
            SEPPIA_TEST_EQ(plan.host_kv_disable_reason, gpu::KvDisableReason::none);

            const std::size_t stage2_unplanned = tier::detail::resolve_auto_host_budget(
                tier::detail::AutoHostBudgetInput{
                    .mem = host.mem,
                    .currently_pinned_bytes = already_pinned,
                    .pin_limit_bytes = host.pin_limit_bytes,
                    .pin_headroom_bytes = host.pin_headroom_bytes,
                    .page_bytes = host.page_bytes,
                    .full_snapshot_bytes = full_snapshot,
                    .planned_budget_bytes = std::nullopt,
                    .has_pin_limit_override = host.has_pin_limit_override,
                    .is_windows = host.is_windows,
                });
            SEPPIA_TEST_CHECK(plan.host_kv_budget_bytes <= stage2_unplanned);
            if (!row.is_windows) {
                SEPPIA_TEST_EQ(plan.host_kv_budget_bytes, stage2_unplanned);
            }

            const std::size_t stage2_handoff = tier::detail::resolve_auto_host_budget(
                tier::detail::AutoHostBudgetInput{
                    .mem = host.mem,
                    .currently_pinned_bytes = already_pinned,
                    .pin_limit_bytes = host.pin_limit_bytes,
                    .pin_headroom_bytes = host.pin_headroom_bytes,
                    .page_bytes = host.page_bytes,
                    .full_snapshot_bytes = full_snapshot,
                    .planned_budget_bytes = plan.host_kv_budget_bytes,
                    .has_pin_limit_override = host.has_pin_limit_override,
                    .is_windows = host.is_windows,
                });
            SEPPIA_TEST_EQ(stage2_handoff, plan.host_kv_budget_bytes);

            std::size_t prepare_pin_bytes = 0;
            for (const auto& cost : plan.selected.prepare) {
                if (cost.phase == gpu::Phase::prepare &&
                    cost.resource.kind == gpu::ResourceKind::pin) {
                    prepare_pin_bytes += cost.acquire_bytes;
                }
            }
            SEPPIA_TEST_EQ(prepare_pin_bytes, std::size_t{0});
            std::size_t grow_pin_bytes = 0;
            for (const auto& cost : plan.selected.protected_path) {
                if (cost.phase == gpu::Phase::grow &&
                    cost.resource.kind == gpu::ResourceKind::pin) {
                    grow_pin_bytes += cost.acquire_bytes;
                }
            }
            SEPPIA_TEST_EQ(grow_pin_bytes, plan.host_kv_budget_bytes);
        } else {
            SEPPIA_TEST_EQ(plan.host_kv_budget_bytes, std::size_t{0});
            SEPPIA_TEST_EQ(std::string(gpu::name_of(plan.host_kv_disable_reason)),
                           std::string(row.expect_disable_reason));

            const std::size_t stage2_zero = tier::detail::resolve_auto_host_budget(
                tier::detail::AutoHostBudgetInput{
                    .mem = host.mem,
                    .currently_pinned_bytes = already_pinned,
                    .pin_limit_bytes = host.pin_limit_bytes,
                    .pin_headroom_bytes = host.pin_headroom_bytes,
                    .page_bytes = host.page_bytes,
                    .full_snapshot_bytes = full_snapshot,
                    .planned_budget_bytes = plan.host_kv_budget_bytes,
                    .has_pin_limit_override = host.has_pin_limit_override,
                    .is_windows = host.is_windows,
                });
            SEPPIA_TEST_EQ(stage2_zero, std::size_t{0});
        }
    }
}

void test_host_kv_budget_matrix() {
    const gpu::ModelFootprint moe_fp = make_spilled_moe_footprint();
    const gpu::ModelFootprint dense_fp = make_dense_footprint();

    verify_matrix_pass(moe_fp, dense_fp, true);

    {
        constexpr std::size_t k_total_ram = 64 * k_gib;
        constexpr std::size_t k_pinned = 36 * k_gib;
        constexpr std::size_t k_avail_pin = 10 * k_gib;
        constexpr std::size_t k_snap = 3 * k_gib;
        const std::size_t budget = vram::auto_host_kv_budget_bytes(
            k_total_ram, k_pinned, k_avail_pin, k_snap, k_page_bytes);
        SEPPIA_TEST_EQ(budget, 2 * k_snap);

        SEPPIA_TEST_EQ(vram::auto_host_kv_budget_bytes(128 * k_gib, 0, 100 * k_gib, 1 * k_gib,
                                                       k_page_bytes),
                       64 * k_gib);

        const std::size_t tight_avail = 64 * k_mib;
        const std::size_t tight_budget = vram::auto_host_kv_budget_bytes(
            k_total_ram, k_pinned, tight_avail, k_snap, k_page_bytes);
        SEPPIA_TEST_EQ(tight_budget, tight_avail);

        SEPPIA_TEST_EQ(vram::auto_host_kv_budget_bytes(0, 0, 0, k_snap, k_page_bytes),
                       std::size_t{0});
        SEPPIA_TEST_EQ(vram::auto_host_kv_budget_bytes(k_total_ram, 0, 12345, k_snap, 0),
                       std::size_t{12345});
        SEPPIA_TEST_EQ(vram::auto_host_kv_budget_bytes(k_total_ram, 0, 12345, k_snap, k_page_bytes),
                       std::size_t{12288});

        constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
        SEPPIA_TEST_EQ(vram::auto_host_kv_budget_bytes(k_max, k_max, k_avail_pin, k_max, k_page_bytes),
                       k_avail_pin);

        const gpu::DeviceSnapshot dev = make_device(24, 23, false);
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        gpu::HostSnapshot win_commit_tight = make_host(32, 24, 0, true);
        win_commit_tight.mem.commit_available_bytes = 4 * k_gib;
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
        req.kv_format = kv::Format::k8v4;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.kv_host_mode = tier::HostMode::auto_size;
        const gpu::MemoryPlan win_plan = gpu::plan_memory(devs, win_commit_tight, dense_fp, req);
        SEPPIA_TEST_CHECK(win_plan.is_feasible);
        SEPPIA_TEST_EQ(win_plan.host_kv_budget_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(win_plan.host_kv_disable_reason,
                       gpu::KvDisableReason::insufficient_free_ram);
        SEPPIA_TEST_CHECK(cli::format_plan(win_plan, false).find("kv_budget=0.00 GiB (insufficient_free_ram)") !=
                          std::string::npos);
    }
}

void test_host_kv_budget_matrix_8_thread_concurrent() {
    constexpr int k_threads = 8;
    const gpu::ModelFootprint moe_fp = make_spilled_moe_footprint();
    const gpu::ModelFootprint dense_fp = make_dense_footprint();

    std::barrier sync_point(k_threads);
    std::atomic<int> completed{0};
    std::mutex err_mu;
    std::exception_ptr first_err;

    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&] {
            try {
                sync_point.arrive_and_wait();
                for (int iter = 0; iter < 4; ++iter) {
                    verify_matrix_pass(moe_fp, dense_fp, iter == 0);
                }
                completed.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                std::lock_guard lock(err_mu);
                if (!first_err) first_err = std::current_exception();
            }
        });
    }
    for (std::thread& w : workers) w.join();
    if (first_err) std::rethrow_exception(first_err);
    SEPPIA_TEST_EQ(completed.load(std::memory_order_relaxed), k_threads);
}

void test_pruned_head_ordering_and_non_silent_oom() {
    constexpr std::size_t k_idx_bytes = 96 * k_mib;
    constexpr std::size_t k_ws_bytes = 16 * k_mib;
    constexpr std::size_t k_vram_floor = 768 * k_mib;
    constexpr std::size_t k_headroom = 256 * k_mib;
    constexpr std::size_t k_free_before_pool = 1280 * k_mib;
    constexpr std::size_t k_batch_and_scratch = 460 * k_mib;

    SEPPIA_TEST_CHECK(model::PrunedHead::fits_vram(
        k_free_before_pool, k_free_before_pool, true, k_vram_floor, k_headroom, k_idx_bytes,
        k_ws_bytes));
    SEPPIA_TEST_CHECK(!model::PrunedHead::fits_vram(
        k_free_before_pool - k_batch_and_scratch, k_free_before_pool - k_batch_and_scratch, true,
        k_vram_floor, k_headroom, k_idx_bytes, k_ws_bytes));

    perf::state().reset();
    perf::EnginePerf engine_perf{};
    {
        perf::RequestScope init_scope(&engine_perf);
        model::PrunedHead::report_oom("test: pruned unembed OOM inside init_scope");
    }
    SEPPIA_TEST_EQ(engine_perf.engine_note_count("pruned_unembed_oom"), std::size_t{1});
    {
        perf::RequestScope req_scope(&engine_perf);
        SEPPIA_TEST_EQ(perf::state().engine_note_count("pruned_unembed_oom"), std::size_t{1});
        SEPPIA_TEST_CHECK(perf::format_warnings(req_scope).find("pruned_unembed_oom") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(perf::format_warnings(req_scope).find("init_scope") !=
                          std::string::npos);
    }
    SEPPIA_TEST_EQ(test::perf_engine_note_count("pruned_unembed_oom"), std::size_t{0});
    model::PrunedHead::report_oom("test: pruned unembed OOM outside scope");
    SEPPIA_TEST_EQ(test::perf_engine_note_count("pruned_unembed_oom"), std::size_t{1});
    SEPPIA_TEST_CHECK(test::perf_engine_note_reason("pruned_unembed_oom").find("outside scope") !=
                      std::string::npos);
    perf::state().reset_request();
    SEPPIA_TEST_EQ(test::perf_engine_note_count("pruned_unembed_oom"), std::size_t{1});
    perf::state().reset();
}

void test_windows_live_pin_budget_no_cliff_and_commit_bound() {
    std::size_t prev_win = 0;
    for (std::size_t total_gib : {16u, 32u, 48u, 64u, 128u, 256u, 512u}) {
        const std::size_t total = total_gib * k_gib;
        const std::size_t avail = total - 8 * k_gib;
        const HostMemInfo wm{total, avail, avail, 0};
        const std::size_t limit = default_host_pin_limit_bytes(total, true);
        const std::size_t got =
            vram::probe_host_budget(wm, 0, limit, 2 * k_gib, false, true, false);
        SEPPIA_TEST_CHECK(got >= prev_win);
        SEPPIA_TEST_CHECK(got <= limit);
        prev_win = got;
    }

    std::size_t prev_linux = 0;
    for (std::size_t total_gib : {32u, 64u, 128u, 512u}) {
        const std::size_t total = total_gib * k_gib;
        const std::size_t avail = total - 8 * k_gib;
        const HostMemInfo lm{total, avail, avail, 0};
        const std::size_t limit = default_host_pin_limit_bytes(total, false);
        const std::size_t got =
            vram::probe_host_budget(lm, 0, limit, 1 * k_gib, false, false, false);
        SEPPIA_TEST_CHECK(got >= prev_linux);
        SEPPIA_TEST_CHECK(got <= limit);
        prev_linux = got;
    }

    const HostMemInfo win48{48 * k_gib, 40 * k_gib, 44 * k_gib, 0};
    SEPPIA_TEST_EQ(vram::probe_host_budget(win48, 0, 24 * k_gib, 2 * k_gib, false, true, false),
                   24 * k_gib);
    SEPPIA_TEST_EQ(vram::probe_host_budget(win48, 0, 48 * k_gib, 2 * k_gib, true, true, false),
                   36 * k_gib);

    const HostMemInfo win64_commit_tight{64 * k_gib, 56 * k_gib, 10 * k_gib, 0};
    SEPPIA_TEST_EQ(
        vram::probe_host_budget(win64_commit_tight, 0, 32 * k_gib, 2 * k_gib, false, true, false),
        10 * k_gib - 4352 * k_mib);

    const HostMemInfo win128{128 * k_gib, 100 * k_gib, 110 * k_gib, 0};
    SEPPIA_TEST_EQ(vram::probe_host_budget(win128, 0, 64 * k_gib, 2 * k_gib, false, true, false),
                   64 * k_gib);

    const HostMemInfo commit_zero{64 * k_gib, 56 * k_gib, 4352 * k_mib, 0};
    SEPPIA_TEST_EQ(vram::probe_host_budget(commit_zero, 0, 32 * k_gib, 2 * k_gib, false, true, false),
                   std::size_t{0});
    const HostMemInfo avail_zero{64 * k_gib, 4 * k_gib, 56 * k_gib, 0};
    SEPPIA_TEST_EQ(vram::probe_host_budget(avail_zero, 0, 32 * k_gib, 2 * k_gib, false, true, false),
                   std::size_t{0});
    SEPPIA_TEST_EQ(vram::probe_host_budget(win48, 24 * k_gib, 24 * k_gib, 2 * k_gib, false, true, false),
                   std::size_t{0});
    SEPPIA_TEST_EQ(vram::probe_host_budget(win48, 0, 24 * k_gib, 2 * k_gib, false, true, true),
                   std::size_t{0});
    SEPPIA_TEST_EQ(vram::host_pin_headroom_bytes(0, 2 * k_gib, true), std::size_t{0});
    SEPPIA_TEST_EQ(vram::host_pin_headroom_bytes(2 * k_gib, 0, true), 512 * k_mib);
    SEPPIA_TEST_EQ(vram::host_pin_headroom_bytes(8 * k_mib, 2 * k_mib, false), 2 * k_mib);
    const HostMemInfo tiny_linux{8 * k_mib, 2 * k_mib, 2 * k_mib, 0};
    SEPPIA_TEST_EQ(vram::probe_host_budget(tiny_linux, 0, 4 * k_mib, 2 * k_mib, false, false, false),
                   std::size_t{0});

    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    const HostMemInfo max_mem{k_max, k_max, k_max, 0};
    SEPPIA_TEST_CHECK(vram::probe_host_budget(max_mem, 0, k_max, 2 * k_gib, false, true, false) > 0);
}

void test_host_pin_headroom_ssot() {
    SEPPIA_TEST_EQ(vram::host_pin_headroom_bytes(64 * k_gib, 2 * k_gib, false), 2 * k_gib);
    SEPPIA_TEST_EQ(vram::host_pin_headroom_bytes(16 * k_gib, 1 * k_gib, false), 1 * k_gib);
    SEPPIA_TEST_EQ(vram::host_pin_headroom_bytes(64 * k_gib, 2 * k_gib, true), 4 * k_gib);
    HostMemInfo mem{};
    mem.total_bytes = 64 * k_gib;
    mem.available_bytes = 10 * k_gib;
    mem.commit_available_bytes = 10 * k_gib;
    SEPPIA_TEST_EQ(vram::probe_host_budget(mem, 0, 32 * k_gib, 2 * k_gib, false, false, false),
                   8 * k_gib);
}

}  // namespace

int main() {
    return test::run("host_kv_budget_matrix", [] {
        test_host_kv_budget_matrix();
        test_host_kv_budget_matrix_8_thread_concurrent();
        test_pruned_head_ordering_and_non_silent_oom();
        test_windows_live_pin_budget_no_cliff_and_commit_bound();
        test_host_pin_headroom_ssot();
    });
}
