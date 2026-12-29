#include "contract_runtime.h"
#include "core/fault.h"
#include "core/os.h"
#include "engine/kv_pool.h"
#include "engine/loop.h"
#include "qwen4_chat_fixture.h"
#include "serve/admin.h"
#include "serve/router.h"
#include "test_support.h"
#include "tier/disk.h"
#include "tier/slab.h"

#include <array>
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
        int64_t jump_s = 0;
        const int64_t base_s = virtual_s.load(std::memory_order_acquire);
        if (fault::should_fail(fault::Point::clock_jump, 0, &jump_s)) {
            return (base_s + jump_s) * 1000LL;
        }
        return base_s * 1000LL;
    };

    test::TempDir tmp("soak_7day_disk");
    tier::Fingerprint fp{};
    fp.model_hash = 0x50A407D1ULL;
    fp.kv_page_tokens = 16;
    constexpr std::size_t k_disk_budget_bytes = std::size_t{32} << 10;
    auto disk_store = tier::disk::open(tmp.path(), k_disk_budget_bytes, fp);
    constexpr std::size_t k_slab_budget_bytes = std::size_t{128} << 10;
    tier::Slab slab(k_slab_budget_bytes, 64);
    serve::RateLimit limiter(60, 10000, ms_clock_fn);

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ModelSpec spec_a{};
    spec_a.id = "soak-router-a";
    spec_a.device_indices = {0};
    spec_a.max_model_len = 1024;
    serve::RouterOptions ropts{};
    ropts.max_loaded_models = 1;
    if (os::supports_vmm_ram_parking()) ropts.ram_park_budget_bytes = std::size_t{2} << 30;
    serve::ModelRouter router({spec_a}, ropts, [&](const serve::ModelSpec& s) {
        test::ContractConfig mc{};
        mc.model_id = s.id;
        mc.max_ctx_tokens = s.max_model_len;
        mc.supports_ram_park = os::supports_vmm_ram_parking();
        mc.resident_vram_bytes = std::size_t{64} << 20;
        mc.default_tokens = {51, 52};
        return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(mc)), fmt};
    });

    test::ContractConfig cfg{};
    cfg.model_id = "soak-7day";
    cfg.max_ctx_tokens = 1024;
    cfg.max_batch_slots = 4;
    cfg.max_batch = 4;
    cfg.default_tokens = {41, 42, 43};
    test::ContractRuntime rt(cfg);

    struct SoakDevice final : engine::LoopDevice {
        tier::Store* store = nullptr;
        explicit SoakDevice(tier::Store* s) : store(s) {}
        bool transfer_pages(engine::PageTransfer& req) override {
            if (req.probe_only) {
                return req.kind == engine::PageTransfer::Kind::park ||
                       req.kind == engine::PageTransfer::Kind::restore;
            }
            if (req.kind == engine::PageTransfer::Kind::park) {
                const std::vector<std::byte> blob(256, std::byte{0x44});
                auto id = store->park_bytes(*req.entry, blob, req.id);
                if (!id.has_value()) return false;
                req.id = *id;
                return true;
            }
            if (req.kind == engine::PageTransfer::Kind::restore) {
                std::vector<std::byte> out(256);
                return store->restore_bytes(req.id, out);
            }
            return false;
        }
    };

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 64;
    lcfg.min_park_tokens = 16;
    lcfg.idle_vmm_reclaim_ms = 60000;
    lcfg.sync_bg_park = true;
    engine::Loop loop(rt, nullptr, disk_store.get(), lcfg,
                      std::make_unique<SoakDevice>(disk_store.get()), steady_clock_fn);

    uint64_t baseline_fds = 0;
    const test::Timer wall_timer;
    const std::vector<std::byte> disk_blob(1024, std::byte{0x7E});
    const uint64_t clock_triggers_before = fault::stats(fault::Point::clock_jump).triggers;
    const uint64_t eacces_triggers_before = fault::stats(fault::Point::disk_eacces_unlink).triggers;
    uint64_t last_disk_id = 0;

    for (int step = 0; step < k_steps; ++step) {
        virtual_s.store(static_cast<int64_t>(step) * k_step_s, std::memory_order_release);
        const bool inject_clock = ((step % 252) == 128);
        fault::Scope clock_scope =
            inject_clock
                ? fault::Scope(fault::Rule{.point = fault::Point::clock_jump, .param = 3600})
                : fault::Scope{};

        if ((step % 16) == 0) {
            std::vector<int32_t> pids(32);
            for (int k = 0; k < 32; ++k) {
                pids[static_cast<std::size_t>(k)] = (k < 16) ? (k + 1) : ((step + k) % 512);
            }
            Prompt p{};
            p.ids = pids;
            p.tenant_ns = static_cast<uint64_t>(step % 4);
            struct SinkStream final : engine::TokenStream {
                bool on_tokens(std::span<const int32_t>) override { return true; }
            } sink{};
            const GenerateStats st = loop.generate(p, 3, Sampling{}, {}, sink);
            SEPPIA_TEST_EQ(st.generated_tokens, 3);
        }

        if ((step % 64) == 0) {
            auto acq = router.acquire(spec_a.id);
            SEPPIA_TEST_CHECK(acq.status.ok() && acq.pin);
            const std::array<int32_t, 4> rids{1, 2, 3, step};
            Prompt rp{};
            rp.ids = rids;
            const GenerateStats rst = acq.pin->engine->generate(
                rp, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
            SEPPIA_TEST_EQ(rst.generated_tokens, 2);
            acq.pin.release();
            if (os::supports_vmm_ram_parking() && (step % 128) == 0) {
                SEPPIA_TEST_CHECK(router.sleep(spec_a.id).ok());
                SEPPIA_TEST_CHECK(router.wake(spec_a.id).ok());
            }
        }

        const auto rl = limiter.try_admit(16);
        SEPPIA_TEST_CHECK(rl.allowed);

        tier::Entry e{};
        e.tokens = {step % 32, (step / 32) % 32, step % 16};
        e.tenant_ns = static_cast<uint64_t>(step % 4);
        std::vector<tier::SlabEvicted> ev;
        if (auto alloc = slab.alloc(e, 2048, &ev)) {
            slab.commit_resident(alloc->id);
        }
        if ((step % 8) == 0) {
            if ((step % 160) == 80) {
                fault::Scope eacces(fault::Point::disk_eacces_unlink);
                if (last_disk_id != 0) disk_store->remove(last_disk_id);
                if (const auto id = disk_store->park_bytes(e, disk_blob)) {
                    last_disk_id = *id;
                }
            } else if (const auto id = disk_store->park_bytes(e, disk_blob)) {
                last_disk_id = *id;
            }
        }

        const engine::KvPoolStats ks = loop.kv_pool().stats();
        SEPPIA_TEST_CHECK(ks.radix_nodes <= ks.reserved_max_pages * 4 + 64);
        SEPPIA_TEST_CHECK(loop.kv_pool().evict_heap_size() <=
                          static_cast<std::size_t>(ks.radix_nodes) * 2 + 64);
        SEPPIA_TEST_CHECK(loop.kv_pool().freed_pages_size() <=
                          static_cast<std::size_t>(ks.reserved_max_pages) + 64);
        SEPPIA_TEST_CHECK(slab.usage().used_bytes <= k_slab_budget_bytes);
        SEPPIA_TEST_CHECK(disk_store->stats().disk->used_bytes <= k_disk_budget_bytes);
        SEPPIA_TEST_CHECK(disk_store->stats().disk->slots_used <=
                          static_cast<int>(k_disk_budget_bytes / 256) + 8);
        if (step == 32) {
            if (last_disk_id != 0) {
                std::vector<std::byte> warm_out(disk_blob.size());
                (void)disk_store->restore_bytes(last_disk_id, warm_out);
            }
            (void)count_tmp_files(tmp.path());
            baseline_fds = os::fd_limit_info().open_fds;
        }
    }

    SEPPIA_TEST_CHECK(fault::stats(fault::Point::clock_jump).triggers > clock_triggers_before);
    SEPPIA_TEST_CHECK(fault::stats(fault::Point::disk_eacces_unlink).triggers >
                      eacces_triggers_before);
    virtual_s.store(k_seven_days_s, std::memory_order_release);
    SEPPIA_TEST_EQ(virtual_s.load(std::memory_order_acquire), k_seven_days_s);

    router.close();
    loop.clear_caches(tier::TierMask::all);
    (void)slab.clear();
    const engine::LoopStats final_ls = loop.stats();
    SEPPIA_TEST_EQ(final_ls.active_slots, 0);
    SEPPIA_TEST_EQ(final_ls.kv.active_pages, 0);
    SEPPIA_TEST_EQ(final_ls.kv.radix_nodes, 1);
    SEPPIA_TEST_CHECK(loop.kv_pool().evict_heap_size() <= std::size_t{66});
    SEPPIA_TEST_CHECK(loop.kv_pool().nodes_vector_size() <= std::size_t{260});
    SEPPIA_TEST_EQ(slab.usage().used_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(disk_store->stats().disk->used_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(disk_store->stats().disk->slots_used, 0);
    SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
    SEPPIA_TEST_CHECK(loop.max_zero_progress_streak() <= 16);
    loop.stop();

    const uint64_t final_fds = os::fd_limit_info().open_fds;
    SEPPIA_TEST_CHECK(final_fds <= baseline_fds + 4);
    SEPPIA_TEST_CHECK(wall_timer.elapsed_s() < 8.0);

    test::emit_matrix_ledger("soak_7day_virtual_clock", "M5", "soak_7day_virtual_clock",
                             "VOPR-KV-13:604800s_o1_ceilings_zero_leak", true,
                             "state_conservation", k_steps);
}

}  // namespace

int main() {
    return seppia::test::run("soak_7day_virtual_clock", [] { test_soak_7day_virtual_clock(); });
}
