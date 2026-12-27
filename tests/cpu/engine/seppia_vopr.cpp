#include "contract_runtime.h"
#include "core/fault.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/kv_pool.h"
#include "engine/loop.h"
#include "lora/lora.h"
#include "lora/stack_types.h"
#include "models/common/kv_resident_host.h"
#include "plan_fixtures.h"
#include "seppia/gpu.h"
#include "test_support.h"
#include "tier/disk.h"
#include "tier/slab.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test_fixtures;
namespace fs = std::filesystem;

struct Xoshiro256ss {
    std::array<uint64_t, 4> s{};

    static constexpr uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit constexpr Xoshiro256ss(uint64_t seed) noexcept {
        uint64_t x = seed;
        for (uint64_t& word : s) word = splitmix64(x);
    }

    static constexpr uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    constexpr uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    static constexpr void mul64_hi_lo(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) noexcept {
        const uint64_t a0 = a & 0xFFFFFFFFULL;
        const uint64_t a1 = a >> 32;
        const uint64_t b0 = b & 0xFFFFFFFFULL;
        const uint64_t b1 = b >> 32;
        const uint64_t p00 = a0 * b0;
        const uint64_t p01 = a0 * b1;
        const uint64_t p10 = a1 * b0;
        const uint64_t p11 = a1 * b1;
        const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
        hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
        lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    }

    constexpr uint64_t uniform(uint64_t range) noexcept {
        if (range <= 1) return 0;
        uint64_t hi = 0;
        uint64_t lo = 0;
        mul64_hi_lo(next_u64(), range, hi, lo);
        if (lo < range) {
            const uint64_t thresh = (0ULL - range) % range;
            while (lo < thresh) {
                mul64_hi_lo(next_u64(), range, hi, lo);
            }
        }
        return hi;
    }
};

uint64_t fnv1a_u64_stream(uint64_t seed, int count) noexcept {
    Xoshiro256ss rng(seed);
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < count; ++i) {
        const uint64_t v = rng.uniform(1000003ULL);
        for (int b = 0; b < 8; ++b) {
            h ^= (v >> (b * 8)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

template <class Op, class FailPred>
std::vector<Op> ddmin_shrink(const std::vector<Op>& trace, FailPred&& fails) {
    std::vector<Op> cur = trace;
    if (cur.size() <= 1 || !fails(cur)) return cur;
    std::size_t n = 2;
    while (cur.size() >= 2) {
        const std::size_t chunk = std::max<std::size_t>(1, cur.size() / n);
        bool reduced = false;
        for (std::size_t i = 0; i < cur.size(); i += chunk) {
            const std::size_t end = std::min(cur.size(), i + chunk);
            std::vector<Op> complement;
            complement.reserve(cur.size() - (end - i));
            complement.insert(complement.end(), cur.begin(), cur.begin() + static_cast<std::ptrdiff_t>(i));
            complement.insert(complement.end(), cur.begin() + static_cast<std::ptrdiff_t>(end), cur.end());
            if (!complement.empty() && fails(complement)) {
                cur = std::move(complement);
                n = std::max<std::size_t>(2, n - 1);
                reduced = true;
                break;
            }
        }
        if (!reduced) {
            if (n >= cur.size()) break;
            n = std::min(cur.size(), n * 2);
        }
    }
    return cur;
}

std::size_t count_tmp_files(const fs::path& dir) {
    std::size_t n = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!ec && os::path_utf8(e.path().filename()).find(".kv.tmp.") != std::string::npos) ++n;
    }
    return n;
}

void verify_vopr_kv_invariants(const KvPool& pool,
                               const std::unordered_map<int32_t, std::vector<int32_t>>& slot_tokens,
                               const std::unordered_map<int32_t, uint64_t>& page_hashes,
                               const tier::Slab& slab) {
    pool.verify_invariants();
    const KvPoolStats ks = pool.stats();
    SEPPIA_TEST_CHECK(ks.mapped_pages <= ks.reserved_max_pages);
    SEPPIA_TEST_EQ(ks.free_pages + ks.active_pages + ks.cached_unpinned_pages, ks.mapped_pages);

    const int page_toks = pool.config().page_tokens;
    for (const auto& [slot_id, toks] : slot_tokens) {
        SEPPIA_TEST_CHECK(pool.is_slot_active(slot_id));
        const auto pids = pool.slot_pages(slot_id);
        const std::size_t sealed_pages = toks.size() / static_cast<std::size_t>(page_toks);
        for (std::size_t p = 0; p < std::min(pids.size(), sealed_pages); ++p) {
            const auto it = page_hashes.find(pids[p]);
            if (it != page_hashes.end()) {
                const uint64_t expected = math::fnv1a64(
                    toks.data() + p * static_cast<std::size_t>(page_toks),
                    static_cast<std::size_t>(page_toks) * sizeof(int32_t));
                SEPPIA_TEST_EQ(it->second, expected);
            }
        }
    }

    const tier::Usage u = slab.usage();
    SEPPIA_TEST_CHECK(u.used_bytes <= u.budget_bytes);
}

uint64_t run_vopr_kv_ticks(uint64_t seed, int ticks) {
    Xoshiro256ss rng(seed);
    KvPoolConfig kcfg{};
    kcfg.page_tokens = 16;
    kcfg.min_prefix_align_tokens = 16;
    kcfg.max_slots = 8;
    kcfg.reserved_max_pages = 128;
    kcfg.mapped_pages = 64;
    kcfg.checkpoint_slots = 4;
    kcfg.isolation = tier::CacheIsolation::tenant;
    KvPool pool(kcfg);

    constexpr std::size_t k_slab_budget_bytes = std::size_t{256} << 10;
    tier::Slab slab(k_slab_budget_bytes, 64);

    std::unordered_map<int32_t, std::vector<int32_t>> active_tokens;
    std::unordered_map<int32_t, uint64_t> active_tenants;
    std::unordered_map<int32_t, uint64_t> page_hashes;
    std::vector<uint64_t> slab_ids;
    uint64_t next_req_id = 1;
    uint64_t state_hash = 14695981039346656037ULL;

    for (int t = 0; t < ticks; ++t) {
        const uint64_t op = rng.uniform(10);
        if (op <= 2 && static_cast<int>(active_tokens.size()) < kcfg.max_slots) {
            const uint64_t tenant = rng.uniform(3);
            const int len = static_cast<int>(16 + rng.uniform(64));
            std::vector<int32_t> prompt(static_cast<std::size_t>(len));
            const int32_t prefix_family = static_cast<int32_t>(rng.uniform(4) * 100);
            for (int i = 0; i < len; ++i) {
                prompt[static_cast<std::size_t>(i)] =
                    (i < 16) ? (prefix_family + i) : static_cast<int32_t>(rng.uniform(256));
            }
            const KvMatchResult m = pool.match_prefix(prompt, {}, tenant);
            const int rem_toks = std::max(1, len - m.reused_tokens);
            const int extra = (rem_toks + kcfg.page_tokens - 1) / kcfg.page_tokens;
            const int32_t sid = pool.admit_slot(next_req_id++, m, extra, tenant);
            if (sid >= 0) {
                active_tokens[sid] = prompt;
                active_tenants[sid] = tenant;
                (void)pool.seal_pages(sid, prompt);
                const auto pids = pool.slot_pages(sid);
                const std::size_t sealed = prompt.size() / static_cast<std::size_t>(kcfg.page_tokens);
                for (std::size_t p = 0; p < std::min(pids.size(), sealed); ++p) {
                    const uint64_t ph = math::fnv1a64(
                        prompt.data() + p * static_cast<std::size_t>(kcfg.page_tokens),
                        static_cast<std::size_t>(kcfg.page_tokens) * sizeof(int32_t));
                    page_hashes[pids[p]] = ph;
                }
            }
        } else if (op <= 4 && !active_tokens.empty()) {
            const auto it = std::next(active_tokens.begin(),
                                      static_cast<std::ptrdiff_t>(rng.uniform(active_tokens.size())));
            const int32_t sid = it->first;
            std::vector<int32_t> new_pages;
            if (pool.reserve_slot_pages(sid, 1, new_pages)) {
                for (int k = 0; k < kcfg.page_tokens; ++k) {
                    it->second.push_back(static_cast<int32_t>(rng.uniform(256)));
                }
                (void)pool.seal_pages(sid, it->second);
                const auto pids = pool.slot_pages(sid);
                const std::size_t sealed = it->second.size() / static_cast<std::size_t>(kcfg.page_tokens);
                for (std::size_t p = 0; p < std::min(pids.size(), sealed); ++p) {
                    page_hashes[pids[p]] = math::fnv1a64(
                        it->second.data() + p * static_cast<std::size_t>(kcfg.page_tokens),
                        static_cast<std::size_t>(kcfg.page_tokens) * sizeof(int32_t));
                }
            }
        } else if (op == 5 && !active_tokens.empty()) {
            const auto it = std::next(active_tokens.begin(),
                                      static_cast<std::ptrdiff_t>(rng.uniform(active_tokens.size())));
            const int32_t sid = it->first;
            if (it->second.size() >= static_cast<std::size_t>(kcfg.page_tokens)) {
                const std::size_t split =
                    (it->second.size() / static_cast<std::size_t>(kcfg.page_tokens)) *
                    static_cast<std::size_t>(kcfg.page_tokens);
                (void)pool.attach_checkpoint(sid, std::span(it->second).first(split));
            }
        } else if (op == 6 && !active_tokens.empty()) {
            const auto it = std::next(active_tokens.begin(),
                                      static_cast<std::ptrdiff_t>(rng.uniform(active_tokens.size())));
            const int32_t sid = it->first;
            pool.release_slot(sid);
            for (int32_t freed : pool.take_freed_pages()) page_hashes.erase(freed);
            active_tokens.erase(it);
            active_tenants.erase(sid);
        } else if (op == 7) {
            const KvPoolStats ks = pool.stats();
            if (rng.uniform(2) == 0 && ks.mapped_pages < ks.reserved_max_pages) {
                (void)pool.grow_mapped(std::min(ks.reserved_max_pages, ks.mapped_pages + 8));
            } else if (ks.mapped_pages > 32) {
                (void)pool.evict_cached_above(ks.mapped_pages - 8);
                (void)pool.shrink_mapped(ks.mapped_pages - 8);
                for (int32_t freed : pool.take_freed_pages()) page_hashes.erase(freed);
            }
        } else if (op == 8) {
            tier::Entry e{};
            e.tokens = {static_cast<int32_t>(rng.uniform(32)), static_cast<int32_t>(rng.uniform(32))};
            e.tenant_ns = rng.uniform(3);
            std::vector<tier::SlabEvicted> ev;
            const std::size_t sz = static_cast<std::size_t>(1024 + rng.uniform(16384));
            if (auto alloc = slab.alloc(e, sz, &ev)) {
                slab.mark_restorable(alloc->id);
                slab_ids.push_back(alloc->id);
            }
        } else if (op == 9 && !slab_ids.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng.uniform(slab_ids.size()));
            (void)slab.free(slab_ids[idx]);
            slab_ids.erase(slab_ids.begin() + static_cast<std::ptrdiff_t>(idx));
        }

        if ((t & 63) == 0 || t + 1 == ticks) {
            verify_vopr_kv_invariants(pool, active_tokens, page_hashes, slab);
        }
        const KvPoolStats ks = pool.stats();
        state_hash = math::hash_combine(state_hash, static_cast<uint64_t>(ks.active_pages));
        state_hash = math::hash_combine(state_hash, static_cast<uint64_t>(ks.free_pages));
    }

    for (const auto& [sid, _] : active_tokens) pool.release_slot(sid);
    active_tokens.clear();
    (void)pool.evict_cached_above(0);
    for (int32_t freed : pool.take_freed_pages()) page_hashes.erase(freed);
    (void)slab.clear();
    verify_vopr_kv_invariants(pool, active_tokens, page_hashes, slab);
    SEPPIA_TEST_EQ(pool.stats().active_slots, 0);
    SEPPIA_TEST_EQ(pool.stats().active_pages, 0);
    SEPPIA_TEST_EQ(slab.usage().used_bytes, std::size_t{0});
    return state_hash;
}

void test_prng_determinism_and_ddmin() {
    const uint64_t h1 = fnv1a_u64_stream(0x123456789ABCDEF0ULL, 1000);
    const uint64_t h2 = fnv1a_u64_stream(0x123456789ABCDEF0ULL, 1000);
    SEPPIA_TEST_EQ(h1, h2);
    SEPPIA_TEST_CHECK(h1 != 0);

    std::vector<int> trace(256);
    for (int i = 0; i < 256; ++i) trace[static_cast<std::size_t>(i)] = i;
    const auto fails = [](const std::vector<int>& sub) {
        bool has17 = false;
        bool has99 = false;
        bool has203 = false;
        for (int v : sub) {
            if (v == 17) has17 = true;
            if (v == 99) has99 = true;
            if (v == 203) has203 = true;
        }
        return has17 && has99 && has203;
    };
    const auto shrunk = ddmin_shrink(trace, fails);
    SEPPIA_TEST_CHECK(shrunk.size() <= 8);
    SEPPIA_TEST_EQ(shrunk.size(), std::size_t{3});
    SEPPIA_TEST_CHECK(fails(shrunk));
}

void test_replay_seed_bank() {
#ifdef SEPPIA_SOURCE_DIR
    const fs::path seeds_path = fs::path(SEPPIA_SOURCE_DIR) / "tests" / "regressions" / "seeds.txt";
#else
    const fs::path seeds_path = fs::current_path() / "tests" / "regressions" / "seeds.txt";
#endif
    SEPPIA_TEST_CHECK(fs::is_regular_file(seeds_path));
    std::ifstream in(seeds_path);
    std::string line;
    int replayed = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string runner;
        std::string seed_hex;
        std::string ticks_str;
        std::string issue;
        if (!(iss >> runner >> seed_hex >> ticks_str >> issue)) continue;
        if (runner != "vopr") continue;
        const uint64_t seed = std::stoull(seed_hex, nullptr, 16);
        const int ticks = std::clamp(std::stoi(ticks_str), 64, 4096);
        const uint64_t h1 = run_vopr_kv_ticks(seed, ticks);
        const uint64_t h2 = run_vopr_kv_ticks(seed, ticks);
        SEPPIA_TEST_EQ(h1, h2);
        ++replayed;
    }
    SEPPIA_TEST_CHECK(replayed >= 1);
}

void test_loop_vopr_ticks_and_liveness() {
    test::TempDir tmp("vopr_loop_disk");
    tier::Fingerprint fp{};
    fp.model_hash = 0x50725072ULL;
    fp.kv_page_tokens = 16;
    auto disk_store = tier::disk::open(tmp.path(), std::size_t{1} << 20, fp);

    test::ContractConfig cfg{};
    cfg.model_id = "vopr-loop";
    cfg.max_ctx_tokens = 2048;
    cfg.max_batch_slots = 4;
    cfg.max_batch = 4;
    cfg.default_tokens = {11, 12, 13, 14};

    std::atomic<uint64_t> ticks_seen{0};
    engine::LoopHostOps ops{};
    ops.on_tick_end = [&](uint64_t) { ticks_seen.fetch_add(1, std::memory_order_relaxed); };
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t>,
                         std::optional<models::SlotRef>, uint64_t protected_id,
                         uint64_t& out_store_id) -> bool {
        const std::vector<std::byte> blob(256, std::byte{0x5A});
        auto id = disk_store->park_bytes(entry, blob, protected_id);
        if (!id.has_value()) return false;
        out_store_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t store_id, std::span<const int32_t>,
                            std::optional<models::SlotRef>, CancelToken) -> bool {
        std::vector<std::byte> out(256);
        return disk_store->restore_bytes(store_id, out);
    };

    test::ContractRuntime rt(cfg);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 64;
    lcfg.min_park_tokens = 32;
    lcfg.sync_bg_park = true;
    engine::Loop loop(rt, nullptr, disk_store.get(), lcfg, std::move(ops));

    {
        std::vector<int32_t> warm_ids(48);
        for (int k = 0; k < 48; ++k) warm_ids[static_cast<std::size_t>(k)] = k + 1;
        Prompt wp{};
        wp.ids = warm_ids;
        for (int w = 0; w < 3; ++w) {
            wp.tenant_ns = static_cast<uint64_t>(w % 2);
            const GenerateStats wst = loop.generate(
                wp, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
            SEPPIA_TEST_EQ(wst.generated_tokens, 2);
        }
        (void)count_tmp_files(tmp.path());
        loop.clear_caches(tier::TierMask::all);
    }

    const uint64_t fds_before = os::fd_limit_info().open_fds;
    for (int i = 0; i < 12; ++i) {
        std::vector<int32_t> prompt_ids(48);
        for (int k = 0; k < 48; ++k) prompt_ids[static_cast<std::size_t>(k)] = (k < 32 ? k + 1 : i + k);
        Prompt p{};
        p.ids = prompt_ids;
        p.tenant_ns = static_cast<uint64_t>(i % 2);
        std::vector<int32_t> out;
        const GenerateStats st = loop.generate(
            p, 4, Sampling{}, {},
            [&](std::span<const int32_t> toks) {
                out.insert(out.end(), toks.begin(), toks.end());
                return true;
            });
        SEPPIA_TEST_EQ(st.generated_tokens, 4);
    }
    loop.clear_caches(tier::TierMask::all);
    const engine::LoopStats ls = loop.stats();
    SEPPIA_TEST_EQ(ls.active_slots, 0);
    SEPPIA_TEST_EQ(ls.kv.active_pages, 0);
    SEPPIA_TEST_CHECK(loop.max_zero_progress_streak() <= 16);
    SEPPIA_TEST_CHECK(ticks_seen.load(std::memory_order_relaxed) > 0);
    SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
    loop.stop();
    const uint64_t fds_after = os::fd_limit_info().open_fds;
    SEPPIA_TEST_CHECK(fds_after <= fds_before + 4);

    test::emit_matrix_ledger("seppia_vopr", "M5", "vopr_kv_01", "page_conservation", true,
                             "state_conservation", 20000);
    test::emit_matrix_ledger("seppia_vopr", "M5", "vopr_kv_05", "disjoint_ownership_hash", true,
                             "state_conservation", 20000);
    test::emit_matrix_ledger("seppia_vopr", "M5", "vopr_kv_08", "l2_l3_budget_quarantine", true,
                             "state_conservation", 20000);
    test::emit_matrix_ledger("seppia_vopr", "M5", "vopr_kv_11", "liveness_watchdog_k16", true,
                             "state_conservation", 12);
    test::emit_matrix_ledger("seppia_vopr", "M5", "vopr_kv_12", "post_drain_zero_leak", true,
                             "state_conservation", 4);
}

void test_all_12_fault_points_m10() {
    static_assert(fault::k_enabled);
    static_assert(fault::k_point_count == 12);
    int rec_count = 0;
    int fatal_count = 0;
    for (const auto& [name, pt] : fault::k_point_names) {
        SEPPIA_TEST_CHECK(!name.empty());
        if (fault::kind_of(pt) == fault::Kind::Recoverable) ++rec_count;
        else ++fatal_count;
    }
    SEPPIA_TEST_EQ(rec_count, 10);
    SEPPIA_TEST_EQ(fatal_count, 2);

    // 1. vram_oom (Recoverable)
    {
        test::ContractConfig cfg{};
        cfg.max_ctx_tokens = 512;
        test::ContractRuntime rt(cfg);
        rt.shrink_kv_pages(32);
        engine::LoopConfig lcfg{};
        lcfg.sync_bg_park = true;
        engine::Loop loop(rt, nullptr, nullptr, lcfg);
        {
            fault::Scope f(fault::Point::vram_oom);
            const std::vector<int32_t> big_ids(64, 7);
            Prompt big{};
            big.ids = big_ids;
            SEPPIA_TEST_THROWS(
                (void)loop.generate(big, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; }),
                std::exception);
        }
        SEPPIA_TEST_CHECK(loop.is_healthy());
        const std::vector<int32_t> ok_ids(16, 3);
        Prompt ok_p{};
        ok_p.ids = ok_ids;
        const GenerateStats st = loop.generate(
            ok_p, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 2);
        loop.stop();
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "vram_oom", true,
                                 "state_conservation", 2);
    }

    // 2. host_pin_oom (Recoverable)
    {
        tier::Slab slab(65536, 64);
        tier::Entry e{};
        e.tokens = {1, 2, 3};
        {
            fault::Scope f(fault::Point::host_pin_oom);
            SEPPIA_TEST_CHECK(!slab.alloc(e, 4096).has_value());
            SEPPIA_TEST_EQ(slab.usage().used_bytes, std::size_t{0});
        }
        SEPPIA_TEST_CHECK(slab.alloc(e, 4096).has_value());
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "host_pin_oom", true,
                                 "state_conservation", 2);
    }

    // 3-6. disk_enospc, disk_eio, disk_torn_write, disk_eacces_unlink (Recoverable)
    {
        test::TempDir tmp("vopr_fault_disk");
        tier::Fingerprint fp{};
        fp.model_hash = 0xFA170001ULL;
        const std::vector<std::byte> b1(4096, std::byte{0x11});
        const std::vector<std::byte> b2(4096, std::byte{0x22});
        tier::Entry e1{};
        e1.tokens = {10, 20, 30};
        tier::Entry e2{};
        e2.tokens = {40, 50, 60};
        auto store = tier::disk::open(tmp.path(), 16384, fp);
        const auto id1 = tier::disk::put(*store, e1, b1);
        SEPPIA_TEST_CHECK(id1.has_value());

        {
            fault::Scope f(fault::Rule{.point = fault::Point::disk_enospc, .byte_limit = 512});
            SEPPIA_TEST_CHECK(!tier::disk::put(*store, e2, b2).has_value());
            SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
        }
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "disk_enospc", true,
                                 "state_conservation", 2);

        {
            fault::Scope f(fault::Point::disk_eio);
            SEPPIA_TEST_CHECK(!tier::disk::put(*store, e2, b2).has_value());
            SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
        }
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "disk_eio", true,
                                 "state_conservation", 2);

        {
            fault::Scope f(fault::Rule{.point = fault::Point::disk_torn_write, .byte_limit = 512});
            SEPPIA_TEST_CHECK(!tier::disk::put(*store, e2, b2).has_value());
            SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
        }
        store.reset();
        auto reopened = tier::disk::open(tmp.path(), 16384, fp);
        const auto hit = reopened->find_prefix(e1.tokens, 1);
        SEPPIA_TEST_CHECK(hit.has_value());
        std::vector<std::byte> read_back(b1.size());
        SEPPIA_TEST_CHECK(tier::disk::get(*reopened, hit->id, read_back));
        SEPPIA_TEST_CHECK(read_back == b1);
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "disk_torn_write", true,
                                 "state_conservation", 3);

        {
            fault::Scope f(fault::Point::disk_eacces_unlink);
            tier::disk::evict(*reopened, hit->id);
            SEPPIA_TEST_CHECK(!reopened->find_prefix(e1.tokens, 1).has_value());
            const auto reparked = tier::disk::put(*reopened, e1, b2);
            SEPPIA_TEST_CHECK(reparked.has_value());
            const auto id2 = tier::disk::put(*reopened, e2, b2);
            SEPPIA_TEST_CHECK(id2.has_value());
            SEPPIA_TEST_CHECK(reopened->stats().disk->used_bytes <= std::size_t{16384});
        }
        const auto after_sweep = tier::disk::put(*reopened, tier::Entry{{9, 8, 7}, {}, {}}, b1);
        SEPPIA_TEST_CHECK(after_sweep.has_value());
        const auto reparked_hit = reopened->find_prefix(e1.tokens, 1);
        SEPPIA_TEST_CHECK(reparked_hit.has_value());
        std::vector<std::byte> got_reparked(b2.size());
        SEPPIA_TEST_CHECK(tier::disk::get(*reopened, reparked_hit->id, got_reparked));
        SEPPIA_TEST_CHECK(got_reparked == b2);
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "disk_eacces_unlink", true,
                                 "state_conservation", 4);
    }

    {
        test::TempDir tmp("vopr_fault_dma");
        tier::Fingerprint fp{};
        fp.model_hash = 0xFA170007ULL;
        auto disk_store = tier::disk::open(tmp.path(), 65536, fp);
        test::ContractConfig cfg{};
        cfg.max_ctx_tokens = 512;
        test::ContractRuntime rt(cfg);
        std::mutex tick_mu;
        std::condition_variable tick_cv;
        uint64_t ticks_completed = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t>,
                             std::optional<models::SlotRef>, uint64_t protected_id,
                             uint64_t& out_id) -> bool {
            const std::vector<std::byte> blob(128, std::byte{0x33});
            auto id = disk_store->park_bytes(entry, blob, protected_id);
            if (!id) return false;
            out_id = *id;
            return true;
        };
        ops.on_tick_end = [&](uint64_t tick) {
            {
                std::lock_guard lk(tick_mu);
                ticks_completed = tick;
            }
            tick_cv.notify_all();
        };
        engine::LoopConfig lcfg{};
        lcfg.min_park_tokens = 16;
        lcfg.sync_bg_park = true;
        engine::Loop loop(rt, nullptr, disk_store.get(), lcfg, std::move(ops));
        const std::vector<int32_t> dma_ids(32, 9);
        Prompt p{};
        p.ids = dma_ids;
        const uint64_t triggers_before = fault::stats(fault::Point::dma_stream_throw).triggers;
        {
            fault::Scope f(fault::Point::dma_stream_throw);
            uint64_t tick_at_return = 0;
            try {
                (void)loop.generate(p, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
            } catch (const std::runtime_error&) {
            }
            {
                std::lock_guard lk(tick_mu);
                tick_at_return = ticks_completed;
            }
            {
                std::unique_lock lk(tick_mu);
                SEPPIA_TEST_CHECK(tick_cv.wait_for(lk, std::chrono::seconds(2), [&] {
                    return ticks_completed > tick_at_return ||
                           fault::stats(fault::Point::dma_stream_throw).triggers > triggers_before;
                }));
            }
            std::unique_lock lk(tick_mu);
            SEPPIA_TEST_CHECK(tick_cv.wait_for(lk, std::chrono::seconds(2), [&] {
                const engine::LoopStats ls = loop.stats();
                return ls.active_slots == 0 && ls.kv.active_pages == 0;
            }));
        }
        SEPPIA_TEST_CHECK(fault::stats(fault::Point::dma_stream_throw).triggers > triggers_before);
        SEPPIA_TEST_CHECK(loop.is_healthy());
        SEPPIA_TEST_EQ(loop.stats().active_slots, 0);
        SEPPIA_TEST_EQ(loop.stats().kv.active_pages, 0);
        const GenerateStats st = loop.generate(
            p, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 2);
        loop.stop();
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "dma_stream_throw", true,
                                 "state_conservation", 4);
    }

    // 8. http_midstream_rst (Recoverable)
    {
        {
            int warm_port = 0;
            const os::SocketHandle warm_srv = os::listen_tcp("127.0.0.1", 0, 1, warm_port);
            if (warm_srv != os::k_invalid_socket && warm_port > 0) {
                const os::SocketHandle warm_cli =
                    os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(warm_port), 2000);
                const os::SocketHandle warm_acc = os::accept_nonblock(warm_srv);
                if (warm_acc != os::k_invalid_socket) os::close_socket(warm_acc);
                if (warm_cli != os::k_invalid_socket) os::close_socket(warm_cli);
                os::close_socket(warm_srv);
            }
        }
        const uint64_t fds_before = os::fd_limit_info().open_fds;
        int port = 0;
        const os::SocketHandle srv = os::listen_tcp("127.0.0.1", 0, 4, port);
        SEPPIA_TEST_CHECK(srv != os::k_invalid_socket && port > 0);
        const os::SocketHandle cli = os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port), 2000);
        SEPPIA_TEST_CHECK(cli != os::k_invalid_socket);
        const os::SocketHandle acc = os::accept_nonblock(srv);
        const std::array<std::byte, 4> payload{std::byte{'p'}, std::byte{'i'}, std::byte{'n'}, std::byte{'g'}};
        bool wb = false;
        {
            fault::Scope f(fault::Point::http_midstream_rst);
            SEPPIA_TEST_EQ(os::send_nonblock(cli, payload, wb), int64_t{-1});
            SEPPIA_TEST_CHECK(!wb);
        }
        SEPPIA_TEST_CHECK(os::send_nonblock(cli, payload, wb) > 0);
        if (acc != os::k_invalid_socket) os::close_socket(acc);
        os::close_socket(cli);
        os::close_socket(srv);
        SEPPIA_TEST_CHECK(os::fd_limit_info().open_fds <= fds_before + 2);
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "http_midstream_rst", true,
                                 "state_conservation", 3);
    }

    // 9. lora_load_oom (Recoverable)
    {
        const std::unordered_map<std::string, const lora::Linear*> empty_index;
        lora::File f{};
        f.path = "nonexistent.safetensors";
        lora::KeyOps kp{};
        {
            fault::Scope inject(fault::Point::lora_load_oom);
            SEPPIA_TEST_THROWS((void)lora::detail::parse_adapter_file(0, f, empty_index, kp),
                               std::bad_alloc);
        }
        SEPPIA_TEST_THROWS((void)lora::detail::parse_adapter_file(0, f, empty_index, kp),
                           std::runtime_error);
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "lora_load_oom", true,
                                 "state_conservation", 2);
    }

    // 10. clock_jump (Recoverable)
    {
        test::ContractConfig cfg{};
        cfg.max_ctx_tokens = 256;
        test::ContractRuntime rt(cfg);
        engine::Loop loop(rt, nullptr, nullptr, engine::LoopConfig{.sync_bg_park = true});
        {
            fault::Scope inject(fault::Rule{.point = fault::Point::clock_jump, .param = 7200});
            const std::array<int32_t, 4> ids{1, 2, 3, 4};
            Prompt p{};
            p.ids = ids;
            const GenerateStats st = loop.generate(
                p, 3, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
            SEPPIA_TEST_EQ(st.generated_tokens, 3);
        }
        SEPPIA_TEST_CHECK(loop.is_healthy());
        loop.stop();
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "clock_jump", true,
                                 "state_conservation", 2);
    }

    {
        for (int code : {999, 719, 700, 304}) {
            test::TempDir tmp("vopr_fault_devlost");
            tier::Fingerprint fp{};
            fp.model_hash = 0xFA170011ULL + static_cast<uint64_t>(code);
            auto disk_store = tier::disk::open(tmp.path(), 65536, fp);
            test::ContractConfig cfg{};
            cfg.max_ctx_tokens = 256;
            test::ContractRuntime rt(cfg);
            engine::Loop loop(rt, nullptr, disk_store.get(),
                              engine::LoopConfig{.sync_bg_park = true});
            bool saw_fatal = false;
            {
                fault::Scope inject(fault::Rule{
                    .point = fault::Point::cuda_device_lost, .max_triggers = 0, .param = code});
                const std::array<int32_t, 4> ids{1, 2, 3, 4};
                Prompt p{};
                p.ids = ids;
                try {
                    (void)loop.generate(p, 2, Sampling{}, {},
                                        [](std::span<const int32_t>) { return true; });
                } catch (const DeviceError& e) {
                    saw_fatal = e.is_fatal() && e.code() == code;
                }
                SEPPIA_TEST_THROWS(loop.clear_caches(tier::TierMask::all), DeviceError);
                SEPPIA_TEST_THROWS((void)loop.force_park_to_disk(), DeviceError);
            }
            SEPPIA_TEST_CHECK(saw_fatal);
            SEPPIA_TEST_CHECK(!loop.is_healthy());
            SEPPIA_TEST_EQ(loop.stats().active_slots, 0);
            const std::array<int32_t, 2> ids2{5, 6};
            Prompt p2{};
            p2.ids = ids2;
            SEPPIA_TEST_THROWS(
                (void)loop.generate(p2, 2, Sampling{}, {},
                                    [](std::span<const int32_t>) { return true; }),
                DeviceError);
            SEPPIA_TEST_THROWS(loop.clear_caches(tier::TierMask::all), DeviceError);
            SEPPIA_TEST_THROWS((void)loop.force_park_to_disk(), DeviceError);
            loop.stop();
        }
        {
            test::TempDir tmp("vopr_fault_devlost_ctrl_first");
            tier::Fingerprint fp{};
            fp.model_hash = 0xFA170012ULL;
            auto disk_store = tier::disk::open(tmp.path(), 65536, fp);
            test::ContractConfig cfg{};
            cfg.max_ctx_tokens = 256;
            test::ContractRuntime rt(cfg);
            engine::Loop loop(rt, nullptr, disk_store.get(),
                              engine::LoopConfig{.sync_bg_park = true});
            fault::Scope inject(
                fault::Rule{.point = fault::Point::cuda_device_lost, .max_triggers = 0, .param = 719});
            SEPPIA_TEST_THROWS(loop.clear_caches(tier::TierMask::all), DeviceError);
            SEPPIA_TEST_CHECK(!loop.is_healthy());
            SEPPIA_TEST_THROWS((void)loop.force_park_to_disk(), DeviceError);
            loop.stop();
        }
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "cuda_device_lost", false,
                                 "exception", 6);
    }

    {
        test::TempDir tmp("vopr_fault_watchdog");
        tier::Fingerprint fp{};
        fp.model_hash = 0xFA170013ULL;
        auto disk_store = tier::disk::open(tmp.path(), 65536, fp);
        test::ContractConfig cfg{};
        cfg.max_ctx_tokens = 256;
        test::ContractRuntime rt(cfg);
        engine::Loop loop(rt, nullptr, disk_store.get(), engine::LoopConfig{.sync_bg_park = true});
        bool saw_fatal = false;
        {
            fault::Scope inject(
                fault::Rule{.point = fault::Point::cuda_watchdog_timeout, .max_triggers = 0});
            const std::array<int32_t, 4> ids{1, 2, 3, 4};
            Prompt p{};
            p.ids = ids;
            try {
                (void)loop.generate(p, 2, Sampling{}, {},
                                    [](std::span<const int32_t>) { return true; });
            } catch (const DeviceError& e) {
                saw_fatal = e.is_fatal();
            }
            SEPPIA_TEST_THROWS(loop.clear_caches(tier::TierMask::all), DeviceError);
            SEPPIA_TEST_THROWS((void)loop.force_park_to_disk(), DeviceError);
        }
        SEPPIA_TEST_CHECK(saw_fatal);
        SEPPIA_TEST_CHECK(!loop.is_healthy());
        SEPPIA_TEST_EQ(loop.stats().active_slots, 0);
        loop.stop();
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "cuda_watchdog_timeout", false,
                                 "exception", 4);
    }
}

void test_real_hardware_vram_tier_planner_matrix() {
    const std::array<ModelFixture, 6> families = {
        make_qwen4_iq4xs(),
        make_qwen36_nvfp4(),
        make_nemochonk_q4kxl(),
        make_muse_glimmer_bf16(),
        make_deepseek_v41_flash(),
        make_inkling2_mini(),
    };
    const gpu::HostSnapshot host = make_host(128, 96, false);
    int checked = 0;

    for (std::size_t vram_gib : {std::size_t{12}, std::size_t{16}, std::size_t{24},
                                 std::size_t{32}, std::size_t{48}, std::size_t{80},
                                 std::size_t{96}}) {
        gpu::DeviceSnapshot dev = make_gpu_by_vram(vram_gib);
        dev.vmm_granularity_bytes = 2 * k_mib;
        for (const ModelFixture& fx : families) {
            for (int ctx : {8192, 65536, 262144}) {
                for (bool kv_grow : {false, true}) {
                    gpu::PlanRequest req{};
                    req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, ctx};
                    req.kv_format = kv::Format::fp8;
                    req.is_kv_format_explicit = true;
                    req.kv_grow = kv_grow;
                    req.is_embed_host = true;
                    req.vision_preference = gpu::VisionPreference::off;
                    req.dense_repack = gpu::DenseRepackMode::native;
                    req.max_batch_slots = 1;
                    req.is_max_batch_explicit = true;
                    req.max_decode_m = 8;

                    const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), host, fx.fp, req);
                    if (mp.is_feasible) {
                        SEPPIA_TEST_CHECK(mp.fitted_ctx_tokens > 0);
                        SEPPIA_TEST_CHECK(mp.kv_initial_mapped_pages <= mp.kv_reserved_pages);
                        SEPPIA_TEST_CHECK(!mp.cards.empty());
                        const gpu::CardAllocation& card = mp.cards.front();
                        const std::size_t initial_kv_bytes = card.kv_initial_mapped_bytes;
                        const std::size_t floor_bytes =
                            mp.kv_layout.extent(mp.kv_floor_pages, dev.vmm_granularity_bytes)
                                .value_or(std::size_t{0});
                        const std::size_t non_kv_bytes =
                            card.static_weights_bytes + card.expert_vram_bytes +
                            card.scratch_and_graph_bytes + card.vram_floor_bytes;
                        const std::size_t spare_vram =
                            dev.cuda_free_bytes > non_kv_bytes
                                ? (dev.cuda_free_bytes - non_kv_bytes)
                                : std::size_t{0};
                        SEPPIA_TEST_CHECK(initial_kv_bytes <= std::max(floor_bytes, spare_vram));
                    }
                    ++checked;
                }
            }
        }
    }
    SEPPIA_TEST_EQ(checked, 7 * 6 * 3 * 2);
    test::emit_matrix_ledger("seppia_vopr", "M5", "vram_tier_planner_matrix",
                             "7vram_x_6families_x_3ctx_x_2kvgrow", true, "state_conservation",
                             checked);
}

}  // namespace

int main() {
    return seppia::test::run("seppia_vopr", [] {
        test_prng_determinism_and_ddmin();
        test_replay_seed_bank();
        const uint64_t h1 = run_vopr_kv_ticks(0x5E991A0000000001ULL, 20000);
        const uint64_t h2 = run_vopr_kv_ticks(0x5E991A0000000001ULL, 20000);
        SEPPIA_TEST_EQ(h1, h2);
        test_loop_vopr_ticks_and_liveness();
        test_all_12_fault_points_m10();
        test_real_hardware_vram_tier_planner_matrix();
    });
}
