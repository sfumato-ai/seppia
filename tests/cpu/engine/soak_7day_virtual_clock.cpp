#include "contract_runtime.h"
#include "core/fault.h"
#include "core/os.h"
#include "engine/kv_pool.h"
#include "engine/loop.h"
#include "serve/admin.h"
#include "test_support.h"
#include "tier/disk.h"
#include "tier/slab.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

constexpr int64_t k_seven_days_s = 7LL * 86400LL;
constexpr int k_steps = 1008;
constexpr int64_t k_step_s = k_seven_days_s / k_steps;
static_assert(k_step_s * k_steps == k_seven_days_s);

std::size_t count_tmp_files(const fs::path& dir) {
    std::size_t n = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!ec && os::path_utf8(e.path().filename()).find(".kv.tmp.") != std::string::npos) ++n;
    }
    return n;
}

void test_soak_7day_virtual_clock() {
    const auto epoch = std::chrono::steady_clock::now();
    std::atomic<int64_t> virtual_s{0};
    auto steady_clock_fn = [&]() -> std::chrono::steady_clock::time_point {
        return epoch + std::chrono::seconds(virtual_s.load(std::memory_order_acquire));
    };
    auto ms_clock_fn = [&]() -> int64_t {
        return virtual_s.load(std::memory_order_acquire) * 1000LL;
    };

    test::TempDir tmp("soak_7day_disk");
    tier::Fingerprint fp{};
    fp.model_hash = 0x50A407D1ULL;
    fp.kv_page_tokens = 16;
    constexpr std::size_t k_disk_budget_bytes = std::size_t{128} << 10;
    auto disk_store = tier::disk::open(tmp.path(), k_disk_budget_bytes, fp);
    constexpr std::size_t k_slab_budget_bytes = std::size_t{128} << 10;
    tier::Slab slab(k_slab_budget_bytes, 64);
    serve::RateLimiter limiter(60, 10000, ms_clock_fn);

    test::ContractConfig cfg{};
    cfg.model_id = "soak-7day";
    cfg.max_ctx_tokens = 1024;
    cfg.max_batch_slots = 4;
    cfg.max_batch = 4;
    cfg.default_tokens = {41, 42, 43};
    test::ContractRuntime rt(cfg);

    engine::LoopHostOps ops{};
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t>,
                         std::optional<models::SlotRef>, uint64_t protected_id,
                         uint64_t& out_id) -> bool {
        const std::vector<std::byte> blob(256, std::byte{0x44});
        auto id = disk_store->park_bytes(entry, blob, protected_id);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t>,
                            std::optional<models::SlotRef>, CancelToken) -> bool {
        std::vector<std::byte> out(256);
        return disk_store->restore_bytes(id, out);
    };

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 64;
    lcfg.min_park_tokens = 16;
    lcfg.idle_vmm_reclaim_ms = 60000;
    lcfg.sync_bg_park = true;
    engine::Loop loop(rt, nullptr, disk_store.get(), lcfg, std::move(ops), steady_clock_fn);

    const uint64_t baseline_fds = os::fd_limit_info().open_fds;
    const test::Timer wall_timer;
    const std::vector<std::byte> disk_blob(1024, std::byte{0x7E});

    for (int step = 0; step < k_steps; ++step) {
        virtual_s.store(static_cast<int64_t>(step) * k_step_s, std::memory_order_release);

        if ((step % 16) == 0) {
            std::vector<int32_t> pids(32);
            for (int k = 0; k < 32; ++k) {
                pids[static_cast<std::size_t>(k)] = (k < 16) ? (k + 1) : ((step + k) % 512);
            }
            Prompt p{};
            p.ids = pids;
            p.tenant_ns = static_cast<uint64_t>(step % 4);
            const GenerateStats st = loop.generate(
                p, 3, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
            SEPPIA_TEST_EQ(st.generated_tokens, 3);
        }

        const auto rl = limiter.try_admit(16);
        SEPPIA_TEST_CHECK(rl.allowed);

        tier::Entry e{};
        e.tokens = {step % 32, (step / 32) % 32, step % 16};
        e.tenant_ns = static_cast<uint64_t>(step % 4);
        std::vector<tier::SlabEvicted> ev;
        if (auto alloc = slab.alloc(e, 2048, &ev)) {
            slab.mark_restorable(alloc->id);
        }
        if ((step % 8) == 0) {
            (void)tier::disk::put(*disk_store, e, disk_blob);
        }
        if ((step % 252) == 126) {
            fault::Scope f(fault::Rule{.point = fault::Point::clock_jump, .param = 3600});
            (void)fault::should_fail(fault::Point::clock_jump);
        }

        const KvPoolStats ks = loop.kv_pool().stats();
        SEPPIA_TEST_CHECK(ks.radix_nodes <= ks.reserved_max_pages * 4 + 64);
        SEPPIA_TEST_CHECK(loop.kv_pool().evict_heap_size() <=
                          static_cast<std::size_t>(ks.reserved_max_pages) * 4 + 64);
        SEPPIA_TEST_CHECK(loop.kv_pool().freed_pages_size() <=
                          static_cast<std::size_t>(ks.reserved_max_pages) + 64);
        SEPPIA_TEST_CHECK(slab.usage().used_bytes <= k_slab_budget_bytes);
        SEPPIA_TEST_CHECK(disk_store->stats().disk->used_bytes <= k_disk_budget_bytes);
    }

    virtual_s.store(k_seven_days_s, std::memory_order_release);
    SEPPIA_TEST_EQ(virtual_s.load(std::memory_order_acquire), k_seven_days_s);

    loop.clear_caches(tier::TierMask::all);
    (void)slab.clear();
    const engine::LoopStats final_ls = loop.stats();
    SEPPIA_TEST_EQ(final_ls.active_slots, 0);
    SEPPIA_TEST_EQ(final_ls.kv.active_pages, 0);
    SEPPIA_TEST_EQ(slab.usage().used_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(disk_store->stats().disk->used_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
    SEPPIA_TEST_CHECK(loop.max_zero_progress_streak() <= 16);
    loop.stop();

    const uint64_t final_fds = os::fd_limit_info().open_fds;
    SEPPIA_TEST_CHECK(final_fds <= baseline_fds + 4);
    SEPPIA_TEST_CHECK(wall_timer.elapsed_s() < 8.0);

    test::emit_matrix_ledger("soak_7day_virtual_clock", "M5", "soak_7day_virtual_clock",
                             "604800s_o1_ceilings_zero_leak", true, "state_conservation", k_steps);
}

}  // namespace

int main() {
    return seppia::test::run("soak_7day_virtual_clock", [] { test_soak_7day_virtual_clock(); });
}
