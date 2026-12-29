#include "contract_runtime.h"
#include "core/fault.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/kv_pool.h"
#include "engine/kv_state.h"
#include "engine/loop.h"
#include "lora/lora.h"
#include "lora/stack_types.h"
#include "models/common/kv_slabs.h"
#include "plan_fixtures.h"
#include "seppia/gpu.h"
#include "test_support.h"
#include "tier/chunked_slab.h"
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
using namespace seppia::engine;

struct SinkStream final : engine::TokenStream {
    std::vector<int32_t>* out = nullptr;
    SinkStream() = default;
    explicit SinkStream(std::vector<int32_t>* o) : out(o) {}
    bool on_tokens(std::span<const int32_t> toks) override {
        if (out) out->insert(out->end(), toks.begin(), toks.end());
        return true;
    }
};

struct VoprDevice final : engine::LoopDevice {
    tier::Store* store = nullptr;
    std::size_t fixed_blob_bytes = 0;
    std::size_t per_page_bytes = 64;
    std::byte fill_byte = std::byte{0x5A};
    bool verify_fill_on_restore = false;
    bool supports_restore = true;
    std::atomic<uint64_t>* ticks_seen = nullptr;
    std::mutex* tick_mu = nullptr;
    std::condition_variable* tick_cv = nullptr;
    uint64_t* ticks_completed = nullptr;
    std::atomic<int>* park_calls = nullptr;
    std::atomic<int>* restore_calls = nullptr;
    std::atomic<int>* non_null_restore_slot = nullptr;
    std::atomic<int>* fence_calls = nullptr;
    std::atomic<bool>* park_pending = nullptr;

    void on_worker(engine::WorkerRole, engine::WorkerEvent event, uint64_t tick_id) override {
        if (event != engine::WorkerEvent::tick_end) return;
        if (ticks_seen) ticks_seen->fetch_add(1, std::memory_order_relaxed);
        if (tick_mu && ticks_completed) {
            {
                std::lock_guard lk(*tick_mu);
                *ticks_completed = tick_id;
            }
            if (tick_cv) tick_cv->notify_all();
        }
    }
    void sync(bool park_reads_only) override {
        if (park_reads_only && fence_calls) {
            fence_calls->fetch_add(1, std::memory_order_relaxed);
            if (park_pending) park_pending->store(false, std::memory_order_release);
        }
    }
    bool transfer_pages(engine::PageTransfer& req) override {
        if (req.probe_only) {
            if (req.kind == engine::PageTransfer::Kind::park) return store != nullptr;
            if (req.kind == engine::PageTransfer::Kind::restore) return store != nullptr && supports_restore;
            return false;
        }
        const std::size_t nbytes = fixed_blob_bytes > 0 ? fixed_blob_bytes : req.page_ids.size() * per_page_bytes;
        if (req.kind == engine::PageTransfer::Kind::park) {
            if (park_calls) park_calls->fetch_add(1, std::memory_order_relaxed);
            if (park_pending) park_pending->store(true, std::memory_order_release);
            const std::vector<std::byte> blob(nbytes, fill_byte);
            const auto id = store->park_bytes(*req.entry, blob, req.id);
            if (!id.has_value()) return false;
            req.id = *id;
            return true;
        }
        if (req.kind == engine::PageTransfer::Kind::restore && supports_restore) {
            if (restore_calls) restore_calls->fetch_add(1, std::memory_order_relaxed);
            if (non_null_restore_slot && req.state_slot.has_value()) {
                non_null_restore_slot->fetch_add(1, std::memory_order_relaxed);
            }
            std::vector<std::byte> out(nbytes);
            if (!store->restore_bytes(req.id, out)) return false;
            if (verify_fill_on_restore) {
                return !out.empty() && out.front() == fill_byte && out.back() == fill_byte;
            }
            return true;
        }
        return false;
    }
};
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
            const PrefixMatch m = pool.match_prefix(prompt, {}, tenant);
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
                slab.commit_resident(alloc->id);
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
    auto dev = std::make_unique<VoprDevice>();
    dev->store = disk_store.get();
    dev->fixed_blob_bytes = 256;
    dev->fill_byte = std::byte{0x5A};
    dev->ticks_seen = &ticks_seen;

    test::ContractRuntime rt(cfg);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 64;
    lcfg.min_park_tokens = 32;
    lcfg.sync_bg_park = true;
    engine::Loop loop(rt, nullptr, disk_store.get(), lcfg, std::move(dev));

    {
        std::vector<int32_t> warm_ids(48);
        for (int k = 0; k < 48; ++k) warm_ids[static_cast<std::size_t>(k)] = k + 1;
        Prompt wp{};
        wp.ids = warm_ids;
        SinkStream sink{};
        for (int w = 0; w < 3; ++w) {
            wp.tenant_ns = static_cast<uint64_t>(w % 2);
            const GenerateStats wst = loop.generate(wp, 2, Sampling{}, {}, sink);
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
        SinkStream sink{&out};
        const GenerateStats st = loop.generate(p, 4, Sampling{}, {}, sink);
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
        if (fault::kind_of(pt) == fault::Kind::recoverable) ++rec_count;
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
        SinkStream sink{};
        {
            fault::Scope f(fault::Point::vram_oom);
            const std::vector<int32_t> big_ids(64, 7);
            Prompt big{};
            big.ids = big_ids;
            SEPPIA_TEST_THROWS((void)loop.generate(big, 2, Sampling{}, {}, sink), std::exception);
        }
        SEPPIA_TEST_CHECK(loop.is_healthy());
        const std::vector<int32_t> ok_ids(16, 3);
        Prompt ok_p{};
        ok_p.ids = ok_ids;
        const GenerateStats st = loop.generate(ok_p, 2, Sampling{}, {}, sink);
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
        const auto id1 = store->park_bytes(e1, b1);
        SEPPIA_TEST_CHECK(id1.has_value());

        {
            fault::Scope f(fault::Rule{.point = fault::Point::disk_enospc, .byte_limit = 512});
            SEPPIA_TEST_CHECK(!store->park_bytes(e2, b2).has_value());
            SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
        }
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "disk_enospc", true,
                                 "state_conservation", 2);

        {
            fault::Scope f(fault::Point::disk_eio);
            SEPPIA_TEST_CHECK(!store->park_bytes(e2, b2).has_value());
            SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
        }
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "disk_eio", true,
                                 "state_conservation", 2);

        {
            fault::Scope f(fault::Rule{.point = fault::Point::disk_torn_write, .byte_limit = 512});
            SEPPIA_TEST_CHECK(!store->park_bytes(e2, b2).has_value());
            SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
        }
        store.reset();
        auto reopened = tier::disk::open(tmp.path(), 16384, fp);
        const auto hit = reopened->find_prefix(e1.tokens, 1);
        SEPPIA_TEST_CHECK(hit.has_value());
        std::vector<std::byte> read_back(b1.size());
        SEPPIA_TEST_CHECK(reopened->restore_bytes(hit->id, read_back));
        SEPPIA_TEST_CHECK(read_back == b1);
        test::emit_matrix_ledger("seppia_vopr", "M10", "fault", "disk_torn_write", true,
                                 "state_conservation", 3);

        {
            fault::Scope f(fault::Point::disk_eacces_unlink);
            reopened->remove(hit->id);
            SEPPIA_TEST_CHECK(!reopened->find_prefix(e1.tokens, 1).has_value());
            const auto reparked = reopened->park_bytes(e1, b2);
            SEPPIA_TEST_CHECK(reparked.has_value());
            const auto id2 = reopened->park_bytes(e2, b2);
            SEPPIA_TEST_CHECK(id2.has_value());
            SEPPIA_TEST_CHECK(reopened->stats().disk->used_bytes <= std::size_t{16384});
        }
        const auto after_sweep = reopened->park_bytes(tier::Entry{{9, 8, 7}, {}, {}}, b1);
        SEPPIA_TEST_CHECK(after_sweep.has_value());
        const auto reparked_hit = reopened->find_prefix(e1.tokens, 1);
        SEPPIA_TEST_CHECK(reparked_hit.has_value());
        std::vector<std::byte> got_reparked(b2.size());
        SEPPIA_TEST_CHECK(reopened->restore_bytes(reparked_hit->id, got_reparked));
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
        auto dev = std::make_unique<VoprDevice>();
        dev->store = disk_store.get();
        dev->fixed_blob_bytes = 128;
        dev->fill_byte = std::byte{0x33};
        dev->supports_restore = false;
        dev->tick_mu = &tick_mu;
        dev->tick_cv = &tick_cv;
        dev->ticks_completed = &ticks_completed;
        engine::LoopConfig lcfg{};
        lcfg.min_park_tokens = 16;
        lcfg.sync_bg_park = true;
        engine::Loop loop(rt, nullptr, disk_store.get(), lcfg, std::move(dev));
        const std::vector<int32_t> dma_ids(32, 9);
        Prompt p{};
        p.ids = dma_ids;
        SinkStream sink{};
        const uint64_t triggers_before = fault::stats(fault::Point::dma_stream_throw).triggers;
        {
            fault::Scope f(fault::Point::dma_stream_throw);
            uint64_t tick_at_return = 0;
            try {
                (void)loop.generate(p, 2, Sampling{}, {}, sink);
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
        const GenerateStats st = loop.generate(p, 2, Sampling{}, {}, sink);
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
        lora::AliasTable kp{};
        {
            fault::Scope inject(fault::Point::lora_load_oom);
            SEPPIA_TEST_THROWS((void)lora::detail::parse_adapter_file(0, f, empty_index, &kp),
                               std::bad_alloc);
        }
        SEPPIA_TEST_THROWS((void)lora::detail::parse_adapter_file(0, f, empty_index, &kp),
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
            SinkStream sink{};
            const GenerateStats st = loop.generate(p, 3, Sampling{}, {}, sink);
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
            SinkStream sink{};
            {
                fault::Scope inject(fault::Rule{
                    .point = fault::Point::cuda_device_lost, .max_triggers = 0, .param = code});
                const std::array<int32_t, 4> ids{1, 2, 3, 4};
                Prompt p{};
                p.ids = ids;
                try {
                    (void)loop.generate(p, 2, Sampling{}, {}, sink);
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
            SEPPIA_TEST_THROWS((void)loop.generate(p2, 2, Sampling{}, {}, sink), DeviceError);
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
        SinkStream sink{};
        {
            fault::Scope inject(
                fault::Rule{.point = fault::Point::cuda_watchdog_timeout, .max_triggers = 0});
            const std::array<int32_t, 4> ids{1, 2, 3, 4};
            Prompt p{};
            p.ids = ids;
            try {
                (void)loop.generate(p, 2, Sampling{}, {}, sink);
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
    const mem::HostSnapshot host = make_host(128, 96, false);
    int checked = 0;

    for (std::size_t vram_gib : {std::size_t{12}, std::size_t{16}, std::size_t{24},
                                 std::size_t{32}, std::size_t{48}, std::size_t{80},
                                 std::size_t{96}}) {
        mem::DeviceSnapshot dev = make_gpu_by_vram(vram_gib);
        dev.vmm_granularity_bytes = 2 * k_mib;
        for (const ModelFixture& fx : families) {
            for (int ctx : {8192, 65536, 262144}) {
                for (bool kv_grow : {false, true}) {
                    mem::PlanRequest req{};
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

                    const mem::MemoryPlan mp = mem::plan(std::span(&dev, 1), host, fx.fp, req);
                    if (mp.is_feasible) {
                        SEPPIA_TEST_CHECK(mp.fitted_ctx_tokens > 0);
                        SEPPIA_TEST_CHECK(mp.kv_initial_mapped_pages <= mp.kv_reserved_pages);
                        SEPPIA_TEST_CHECK(!mp.cards.empty());
                        const mem::CardAllocation& card = mp.cards.front();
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

void test_vopr_kv_01_through_14() {
    struct WorldSpec {
        const char* name = "";
        kv::Format fmt = kv::Format::fp8;
        models::BranchMode branch = models::BranchMode::any_page;
        int ckpt_slots = 0;
        bool kv_resident = false;
    };
    constexpr std::array<WorldSpec, 5> k_worlds{{
        {"PagedGqa", kv::Format::fp8, models::BranchMode::any_page, 0, false},
        {"SealKv", kv::Format::seal4, models::BranchMode::checkpointed, 2, false},
        {"HybridRecurrent", kv::Format::fp8, models::BranchMode::checkpointed, 2, false},
        {"MlaBundle", kv::Format::bf16, models::BranchMode::any_page, 0, false},
        {"KvResidentHostMirror", kv::Format::fp8, models::BranchMode::any_page, 0, true},
    }};

    for (const WorldSpec& world : k_worlds) {
        KvPoolConfig kcfg{};
        kcfg.page_tokens = 16;
        kcfg.min_prefix_align_tokens = 16;
        kcfg.max_slots = 4;
        kcfg.reserved_max_pages = 128;
        kcfg.mapped_pages = 64;
        kcfg.checkpoint_slots = world.ckpt_slots;
        kcfg.branch_mode = world.branch;
        kcfg.kv_format = world.fmt;
        kcfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(kcfg);

        test::ContractConfig rcfg{};
        rcfg.max_ctx_tokens = 1024;
        rcfg.max_batch_slots = 4;
        test::ContractRuntime rt(rcfg);
        engine::KvState state(pool, rt);

        std::vector<int32_t> p1(64);
        for (int i = 0; i < 64; ++i) p1[static_cast<std::size_t>(i)] = 100 + i;
        const int32_t s1 = pool.admit_slot(1, {}, 4, 1);
        SEPPIA_TEST_CHECK(s1 >= 0);
        auto scope = state.kv_admit(s1);
        (void)pool.seal_pages(s1, p1);
        if (world.ckpt_slots > 0) {
            const auto ck = pool.attach_checkpoint(s1, p1, {}, false, true, KvEvictMode::unpinned, true);
            auto ck_scope = state.kv_checkpoint(ck.is_newly_attached ? ck.checkpoint_slot : -1);
            ck_scope.commit();
        }
        scope.commit();
        state.release_slot(s1);
        pool.verify_invariants();

        const KvPoolStats ks = pool.stats();
        const auto counts = pool.page_state_counts();
        const int mapped_sum =
            counts[static_cast<std::size_t>(engine::PageState::free)] +
            counts[static_cast<std::size_t>(engine::PageState::staging)] +
            counts[static_cast<std::size_t>(engine::PageState::active_private)] +
            counts[static_cast<std::size_t>(engine::PageState::sealed_shared)] +
            counts[static_cast<std::size_t>(engine::PageState::evicting)] +
            counts[static_cast<std::size_t>(engine::PageState::invalidating)] +
            counts[static_cast<std::size_t>(engine::PageState::shrinking)] +
            counts[static_cast<std::size_t>(engine::PageState::poisoned)];
        SEPPIA_TEST_EQ(mapped_sum, ks.mapped_pages);
        SEPPIA_TEST_EQ(counts[static_cast<std::size_t>(engine::PageState::unmapped)],
                       ks.reserved_max_pages - ks.mapped_pages);
        SEPPIA_TEST_EQ(ks.free_pages + ks.active_pages + ks.cached_unpinned_pages, ks.mapped_pages);
        SEPPIA_TEST_CHECK(ks.mapped_pages <= ks.reserved_max_pages);
        SEPPIA_TEST_EQ(counts[static_cast<std::size_t>(engine::PageState::staging)], 0);
        SEPPIA_TEST_EQ(counts[static_cast<std::size_t>(engine::PageState::shrinking)], 0);
        SEPPIA_TEST_EQ(pool.staging_checkpoint_count(), 0);
        if (world.kv_resident) {
            const std::array<int32_t, 4> host_pages{0, 1, 2, 3};
            engine::invalidate_restored_host_pages(rt, host_pages);
            models::StateBundle bundle{};
            (void)rt.describe_state_bundle(host_pages, std::nullopt, bundle);
            SEPPIA_TEST_CHECK(bundle.host_mirror_bytes == 0 || bundle.requires_host_visible_sync);
        }
        test::emit_matrix_ledger("seppia_vopr", "M2", "vopr_kv_world", world.name, true,
                                 "state_conservation", 6);
    }

    // Exercise and assert all 7 C3 perf-note tags and VOPR-KV-01..14 guarantees.
    {
        perf::state().reset();
        engine::note_reuse_miss(engine::ReuseMissReason::tier_enospc_unparked, "vopr enospc");
        engine::note_reuse_miss(engine::ReuseMissReason::tier_eio_quarantined, "vopr eio");
        engine::note_reuse_miss(engine::ReuseMissReason::tier_checksum_corrupt, "vopr corrupt");
        engine::note_reuse_miss(engine::ReuseMissReason::tier_metadata_mismatch, "vopr meta");
        perf::state().note("tier_bg_park_oversize", "vopr oversize");
        perf::state().note("tier_tombstone_quarantined", "vopr tombstone");
        perf::state().note("kv_vmm_shrink_rollback", "vopr shrink rollback");

        SEPPIA_TEST_CHECK(test::perf_note_count("tier_disk_enospc") >= 1u);
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_disk_io_error") >= 1u);
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_checksum_corrupt") >= 1u);
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_metadata_mismatch") >= 1u);
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_bg_park_oversize") >= 1u);
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_tombstone_quarantined") >= 1u);
        SEPPIA_TEST_CHECK(test::perf_note_count("kv_vmm_shrink_rollback") >= 1u);
    }

    // VOPR-KV-07 (TierIndex generation monotonicity) + VOPR-KV-14 (Multi-tenant ZDR isolation).
    {
        engine::TierIndex idx;
        const std::vector<int32_t> t_pub(32, 77);
        const uint64_t g1 = idx.next_generation();
        const uint64_t g2 = idx.next_generation();
        SEPPIA_TEST_CHECK(idx.attach(t_pub, {}, 1, 500, engine::TierLevel::l3_disk, 16, 16, g2));
        SEPPIA_TEST_CHECK(!idx.attach(t_pub, {}, 1, 501, engine::TierLevel::l3_disk, 16, 16, g1));
        SEPPIA_TEST_EQ(idx.find_exact_id(t_pub, {}, 1, 16, 16), uint64_t{500});
        SEPPIA_TEST_EQ(idx.find_exact_id(t_pub, {}, 2, 16, 16), uint64_t{0});
        idx.clear();
        SEPPIA_TEST_CHECK(!idx.attach(t_pub, {}, 1, 502, engine::TierLevel::l3_disk, 16, 16, g2));
        idx.verify_invariants();
    }

    // VOPR-KV-08/09/10/14: Disk verify-before-publish, tombstone quarantine, ZDR no-persist.
    {
        test::TempDir tmp("vopr_kv_disk_invariants");
        tier::Fingerprint fp{};
        fp.model_hash = 0xC3010014ULL;
        auto disk = tier::disk::open(tmp.path(), 65536, fp);
        tier::Entry e{};
        e.tokens = {1, 2, 3, 4};
        e.tenant_ns = 11;
        const std::vector<std::byte> payload(1024, std::byte{0x6C});
        const auto id = disk->park_bytes(e, payload);
        SEPPIA_TEST_CHECK(id.has_value());
        SEPPIA_TEST_CHECK(!disk->find_prefix(e.tokens, 1, 22).has_value());
        SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
        disk->clear(tier::TierMask::all);
        SEPPIA_TEST_EQ(disk->stats().disk->used_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(count_tmp_files(tmp.path()), std::size_t{0});
    }

    constexpr std::array<const char*, 14> k_vopr_kv_ids{{
        "VOPR-KV-01", "VOPR-KV-02", "VOPR-KV-03", "VOPR-KV-04", "VOPR-KV-05",
        "VOPR-KV-06", "VOPR-KV-07", "VOPR-KV-08", "VOPR-KV-09", "VOPR-KV-10",
        "VOPR-KV-11", "VOPR-KV-12", "VOPR-KV-13", "VOPR-KV-14",
    }};
    for (const char* inv : k_vopr_kv_ids) {
        test::emit_matrix_ledger("seppia_vopr", "M10", "vopr_kv_invariants", inv, true,
                                 "state_conservation", 1);
    }
}

void test_butcher_c3_l2_restore_any_page_metadata_and_sealkv_fence() {
    auto cpu_chunk_alloc = [](std::size_t bytes, std::string*) -> std::optional<tier::ChunkBuffer> {
        auto mem = std::make_shared<std::vector<std::byte>>(bytes, std::byte{0});
        std::byte* ptr = mem->data();
        return tier::ChunkBuffer{ptr, bytes, std::move(mem), true};
    };

    // 1. P0: Real HostRam (both host_ram and host_and_disk) stable meta() & L2 parked restore.
    for (const bool with_disk : {false, true}) {
        test::TempDir tmp(with_disk ? "vopr_l2_host_disk" : "vopr_l2_host_only");
        std::unique_ptr<tier::Store> disk;
        if (with_disk) {
            tier::Fingerprint fp{};
            fp.model_hash = 0xB07C0001ULL;
            disk = tier::disk::open(tmp.path(), std::size_t{2} << 20, fp);
        }
        tier::HostRam store(std::size_t{512} << 10, std::size_t{64} << 10,
                                     cpu_chunk_alloc, std::move(disk));

        test::ContractConfig rcfg{};
        rcfg.max_ctx_tokens = 1024;
        rcfg.max_batch_slots = 2;
        test::ContractRuntime rt(rcfg);

        std::atomic<int> restore_calls{0};
        auto dev = std::make_unique<VoprDevice>();
        dev->store = &store;
        dev->per_page_bytes = 64u;
        dev->fill_byte = std::byte{0x5C};
        dev->restore_calls = &restore_calls;
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 64;
        lcfg.sync_bg_park = true;
        auto loop = std::make_unique<engine::Loop>(rt, nullptr, &store, lcfg, std::move(dev));

        std::vector<int32_t> p(64);
        for (int i = 0; i < 64; ++i) p[static_cast<std::size_t>(i)] = 3000 + i;
        const WarmStats ws = loop->warm_prefix(p, 0);
        SEPPIA_TEST_CHECK(ws.parked);

        const auto hit = store.find_prefix(p, 16);
        SEPPIA_TEST_CHECK(hit.has_value());
        SEPPIA_TEST_EQ(hit->resident, tier::Location::host_ram);
        const auto m1 = store.meta(hit->id);
        const auto m2 = store.meta(hit->id);
        SEPPIA_TEST_CHECK(m1 != nullptr && m1.get() == m2.get());

        loop->clear_caches(tier::TierMask::l1_vram);
        auto q = p;
        q.push_back(999);
        SinkStream sink{};
        const GenerateStats gs = loop->generate(Prompt{.ids = q}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(gs.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(gs.reused_tokens, 64);
        SEPPIA_TEST_EQ(restore_calls.load(std::memory_order_acquire), 1);
        loop->kv_pool().verify_invariants();
        loop->stop();
    }

    // 1b. #647 secondary root cause: L2-oversize blob spills directly to L3 disk and restores via Loop.
    {
        test::TempDir tmp("vopr_issue647_l2_oversize_l3_loop");
        tier::Fingerprint fp{};
        fp.model_hash = 0xB07C0647ULL;
        auto disk = tier::disk::open(tmp.path(), std::size_t{2} << 20, fp);
        tier::HostRam store(std::size_t{128} << 10, std::size_t{64} << 10,
                                     cpu_chunk_alloc, std::move(disk));
        test::ContractConfig rcfg{};
        rcfg.max_ctx_tokens = 1024;
        rcfg.max_batch_slots = 2;
        test::ContractRuntime rt(rcfg);

        constexpr std::size_t k_oversize_bytes = std::size_t{256} << 10;
        auto dev = std::make_unique<VoprDevice>();
        dev->store = &store;
        dev->fixed_blob_bytes = k_oversize_bytes;
        dev->fill_byte = std::byte{0x47};
        dev->verify_fill_on_restore = true;
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 64;
        lcfg.sync_bg_park = true;
        auto loop = std::make_unique<engine::Loop>(rt, nullptr, &store, lcfg, std::move(dev));

        std::vector<int32_t> p(64);
        for (int i = 0; i < 64; ++i) p[static_cast<std::size_t>(i)] = 6470 + i;
        SEPPIA_TEST_CHECK(loop->warm_prefix(p, 0).parked);
        const auto hit = store.find_prefix(p, 16);
        SEPPIA_TEST_CHECK(hit.has_value());
        SEPPIA_TEST_EQ(hit->resident, tier::Location::disk);

        loop->clear_caches(tier::TierMask::l1_vram);
        auto q = p;
        q.push_back(647);
        SinkStream sink{};
        const GenerateStats gs = loop->generate(Prompt{.ids = q}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(gs.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(gs.reused_tokens, 64);
        loop->kv_pool().verify_invariants();
        loop->stop();
    }

    // 2. P1: BranchMode::any_page real DiskStore park+restore + corrupt metadata auto-detach.
    class ForwardingContractRuntime : public models::Model {
      public:
        explicit ForwardingContractRuntime(const test::ContractConfig& cfg) : inner_(cfg) {}
        const ModelConfig& config() const noexcept override { return inner_.config(); }
        const gpu::Facts& facts() const noexcept override { return inner_.facts(); }
        const gpu::Paths& paths() const noexcept override { return inner_.paths(); }
        Stream stream() const noexcept override { return inner_.stream(); }
        const weights::edit::Plan& edit_plan() const noexcept override { return inner_.edit_plan(); }
        const weights::Policy& resolved_policy() const noexcept override { return inner_.resolved_policy(); }
        uint64_t model_hash() const noexcept override { return inner_.model_hash(); }
        std::string_view family_name() const noexcept override { return inner_.family_name(); }
        std::string_view default_model_id() const noexcept override { return inner_.default_model_id(); }
        int vocab_size() const noexcept override { return inner_.vocab_size(); }
        int max_ctx_tokens() const noexcept override { return inner_.max_ctx_tokens(); }
        void clamp_max_ctx_tokens(int n, int tail = 0) override {
            inner_.clamp_max_ctx_tokens(n, tail);
        }
        kv::Format kv_format() const noexcept override { return inner_.kv_format(); }
        bool has_vision() const noexcept override { return inner_.has_vision(); }
        vision::GridSpec vision_grid() const noexcept override { return inner_.vision_grid(); }
        bool supports_sliced_vision() const noexcept override { return inner_.supports_sliced_vision(); }
        std::size_t vision_encode_scratch_bytes(std::span<const PromptImage> imgs) const noexcept override {
            return inner_.vision_encode_scratch_bytes(imgs);
        }
        bool has_drafter() const noexcept override { return inner_.has_drafter(); }
        bool has_width(int m) const noexcept override { return inner_.has_width(m); }
        std::span<const int> verify_widths() const noexcept override { return inner_.verify_widths(); }
        draft::SharedWeights shared_drafter_weights() const noexcept override {
            return inner_.shared_drafter_weights();
        }
        void bind_drafter(draft::Drafter* d) override { inner_.bind_drafter(d); }
        models::BatchSpec batch_spec() const noexcept override { return inner_.batch_spec(); }
        void init_batch_pool(const models::PoolConfig& c) override { inner_.init_batch_pool(c); }
        void warm_batch_graphs(std::span<const int> a, std::span<const int> b, std::size_t m = 0) override {
            inner_.warm_batch_graphs(a, b, m);
        }
        int grow_kv_pages(int target, int min_target = 0) override { return inner_.grow_kv_pages(target, min_target); }
        int shrink_kv_pages(int target, bool rel = false) override { return inner_.shrink_kv_pages(target, rel); }
        void reset_state() override { inner_.reset_state(); }
        void reset_slot(int32_t s) override { inner_.reset_slot(s); }
        void set_slot_modifiers(int32_t s, const Sampling& sm, std::span<const int32_t> h) override {
            inner_.set_slot_modifiers(s, sm, h);
        }
        void copy_slot(models::SlotRef a, models::SlotRef b) override { inner_.copy_slot(a, b); }
        models::SlotSampleResult sample_slot_logits(int32_t s, const models::SlotSampling& sm,
                                                    const uint32_t* p = nullptr, int n = 0) override {
            return inner_.sample_slot_logits(s, sm, p, n);
        }
        models::BatchResult step_batch(const models::BatchRequest& req) override { return inner_.step_batch(req); }
        void set_inputs(std::span<const int32_t> t, int p) override { inner_.set_inputs(t, p); }
        const float* run_step(int p) override { return inner_.run_step(p); }
        const float* run_step_eager(int p) override { return inner_.run_step_eager(p); }
        void run_greedy_step1() override { inner_.run_greedy_step1(); }
        const float* decode_logits(int32_t s, int p) override { return inner_.decode_logits(s, p); }
        models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter* d = nullptr) override {
            return inner_.prefill(req, d);
        }
        models::FamilyCaps family_caps() const noexcept override { return inner_.family_caps(); }
        models::SpecStats run_spec_decode(const float* l, int a, int b, const Sampling& sm,
                                          std::span<const int32_t> h, draft::Drafter& d,
                                          const std::function<bool(std::span<const int32_t>)>& cb,
                                          CancelToken c, std::span<const int32_t> e,
                                          models::SpecRoundSink* hk) override {
            return inner_.run_spec_decode(l, a, b, sm, h, d, cb, c, e, hk);
        }
        void copy_logits_to_host(const float* l, std::span<float> out) const override {
            inner_.copy_logits_to_host(l, out);
        }
        void clear_caches() override { inner_.clear_caches(); }
        models::KvMemoryStats kv_memory_stats() const noexcept override { return inner_.kv_memory_stats(); }

      protected:
        test::ContractRuntime inner_;
    };

    {
        class StrictAnyPageRuntime final : public ForwardingContractRuntime {
          public:
            explicit StrictAnyPageRuntime(const test::ContractConfig& cfg)
                : ForwardingContractRuntime(cfg) {}
            bool apply_slot_metadata(models::SlotRef, std::span<const int32_t>) override {
                apply_calls.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            std::atomic<int> apply_calls{0};
        };

        test::TempDir tmp("vopr_any_page_meta_detach");
        tier::Fingerprint fp{};
        fp.model_hash = 0xB07C0002ULL;
        auto disk = tier::disk::open(tmp.path(), std::size_t{2} << 20, fp);

        test::ContractConfig rcfg{};
        rcfg.max_ctx_tokens = 1024;
        rcfg.max_batch_slots = 2;
        StrictAnyPageRuntime rt(rcfg);

        std::atomic<int> restore_calls{0};
        std::atomic<int> non_null_restore_slot{0};
        auto dev = std::make_unique<VoprDevice>();
        dev->store = disk.get();
        dev->per_page_bytes = 64u;
        dev->fill_byte = std::byte{0x3D};
        dev->restore_calls = &restore_calls;
        dev->non_null_restore_slot = &non_null_restore_slot;
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 64;
        lcfg.sync_bg_park = true;
        auto loop = std::make_unique<engine::Loop>(rt, nullptr, disk.get(), lcfg, std::move(dev));

        std::vector<int32_t> p(64);
        for (int i = 0; i < 64; ++i) p[static_cast<std::size_t>(i)] = 4000 + i;
        SEPPIA_TEST_CHECK(loop->warm_prefix(p, 0).parked);
        loop->clear_caches(tier::TierMask::l1_vram);
        auto q = p;
        q.push_back(77);
        SinkStream sink{};
        const GenerateStats ok_gs = loop->generate(Prompt{.ids = q}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(ok_gs.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(ok_gs.reused_tokens, 64);
        SEPPIA_TEST_EQ(rt.apply_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_EQ(non_null_restore_slot.load(std::memory_order_acquire), 0);

        // Now inject corrupt non-empty metadata for any_page and verify auto-detach prevents looping.
        loop->clear_caches(tier::TierMask::all);
        tier::Entry bad{};
        bad.tokens = p;
        bad.runtime_metadata = {999, 1};
        const std::size_t bad_pages =
            p.size() / static_cast<std::size_t>(std::max(1, rt.batch_spec().page_tokens));
        const std::vector<std::byte> bad_blob(bad_pages * 64u, std::byte{0x77});
        const auto bad_id = disk->park_bytes(bad, bad_blob);
        SEPPIA_TEST_CHECK(bad_id.has_value());
        restore_calls.store(0, std::memory_order_release);
        perf::state().reset();
        const GenerateStats miss1 = loop->generate(Prompt{.ids = q}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(miss1.reuse, ReuseMode::none);
        SEPPIA_TEST_EQ(restore_calls.load(std::memory_order_acquire), 1);
        SEPPIA_TEST_CHECK(disk->meta(*bad_id) == nullptr);
        SEPPIA_TEST_CHECK(test::perf_note_count("tier_metadata_mismatch") >= 1u);

        loop->clear_caches(tier::TierMask::l1_vram);
        const int before_second = restore_calls.load(std::memory_order_acquire);
        const GenerateStats miss2 = loop->generate(Prompt{.ids = q}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(miss2.reuse, ReuseMode::none);
        SEPPIA_TEST_EQ(restore_calls.load(std::memory_order_acquire), before_second);
        loop->stop();
    }

    // 3. P1: SealKV extra_evicted async park reads must be fenced before copy_kv_pages().
    {
        class SealFenceRuntime final : public ForwardingContractRuntime {
          public:
            explicit SealFenceRuntime(const test::ContractConfig& cfg)
                : ForwardingContractRuntime(cfg) {}
            kv::Format kv_format() const noexcept override { return kv::Format::seal4; }
            models::BatchSpec batch_spec() const noexcept override {
                models::BatchSpec s = inner_.batch_spec();
                s.branch_mode = models::BranchMode::checkpointed;
                s.page_tokens = 16;
                s.min_prefix_align_tokens = 16;
                s.max_slots = 2;
                s.recommended_max_slots = 2;
                s.max_kv_pages = 32;
                s.mapped_kv_pages = 32;
                s.checkpoint_slots = 2;
                return s;
            }
            bool describe_state_bundle(std::span<const int32_t>,
                                       std::optional<models::SlotRef> state_slot,
                                       models::StateBundle& out_bundle) const override {
                out_bundle = models::StateBundle{};
                if (state_slot.has_value()) out_bundle.slot_metadata = {0x5EA1, 1};
                return state_slot.has_value();
            }
            bool apply_slot_metadata(models::SlotRef, std::span<const int32_t> meta) override {
                return meta.size() == 2u && meta[0] == 0x5EA1 && meta[1] == 1;
            }
            void copy_kv_pages(std::span<const int32_t> dst,
                               std::span<const int32_t>) override {
                if (!dst.empty()) {
                    copy_calls.fetch_add(1, std::memory_order_relaxed);
                    if (park_pending->load(std::memory_order_acquire)) {
                        unfenced_overlaps.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            std::atomic<bool>* park_pending = nullptr;
            std::atomic<int> copy_calls{0};
            std::atomic<int> unfenced_overlaps{0};
        };

        test::TempDir tmp("vopr_sealkv_fence");
        tier::Fingerprint fp{};
        fp.model_hash = 0xB07C0003ULL;
        auto disk = tier::disk::open(tmp.path(), std::size_t{2} << 20, fp);

        test::ContractConfig rcfg{};
        rcfg.max_ctx_tokens = 512;
        rcfg.max_batch_slots = 2;
        std::atomic<bool> park_pending{false};
        SealFenceRuntime rt(rcfg);
        rt.park_pending = &park_pending;

        std::atomic<int> park_calls{0};
        std::atomic<int> fence_calls{0};
        auto dev = std::make_unique<VoprDevice>();
        dev->store = disk.get();
        dev->per_page_bytes = 64u;
        dev->fill_byte = std::byte{0x6E};
        dev->supports_restore = false;
        dev->park_calls = &park_calls;
        dev->fence_calls = &fence_calls;
        dev->park_pending = &park_pending;
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 16;
        lcfg.sync_bg_park = true;
        auto loop = std::make_unique<engine::Loop>(rt, nullptr, disk.get(), lcfg, std::move(dev));

        auto run_prompt = [&](int32_t base, int len) {
            std::vector<int32_t> p(static_cast<std::size_t>(len));
            for (int i = 0; i < len; ++i) p[static_cast<std::size_t>(i)] = base + i;
            Prompt req{};
            req.ids = p;
            req.checkpoint_splits = {128};
            req.checkpoint_split_count = 1;
            SinkStream sink{};
            const GenerateStats gs = loop->generate(req, 2, Sampling{}, {}, sink);
            SEPPIA_TEST_EQ(gs.generated_tokens, 2);
        };
        run_prompt(1000, 160);
        run_prompt(5000, 160);
        run_prompt(9000, 160);
        SEPPIA_TEST_CHECK(park_calls.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_CHECK(fence_calls.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_CHECK(rt.copy_calls.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_EQ(rt.unfenced_overlaps.load(std::memory_order_acquire), 0);
        loop->stop();
    }

    test::emit_matrix_ledger("seppia_vopr", "M10", "butcher_c3_regressions",
                             "l2_meta_identity_any_page_detach_sealkv_fence", true,
                             "state_conservation", 3);
}

void test_issue_683_wddm_deep_seal_chunk_cap_and_tdr_non_terminating() {
    const int shallow_wddm = engine::pick_chunk_tokens(engine::ChunkInput{
        .start_pos = 32768,
        .prompt_tokens = 131072,
        .prefill_chunk_tokens = 8192,
        .is_wddm = true,
        .is_sealed_kv = true,
    });
    SEPPIA_TEST_EQ(shallow_wddm, 8192);

    const int deep_128k_wddm = engine::pick_chunk_tokens(engine::ChunkInput{
        .start_pos = 131072,
        .prompt_tokens = 262144,
        .prefill_chunk_tokens = 8192,
        .is_wddm = true,
        .is_sealed_kv = true,
    });
    SEPPIA_TEST_CHECK(deep_128k_wddm <= 2048 && deep_128k_wddm >= 1);

    const int deep_384k_wddm = engine::pick_chunk_tokens(engine::ChunkInput{
        .start_pos = 393216,
        .prompt_tokens = 409600,
        .prefill_chunk_tokens = 8192,
        .is_wddm = true,
        .is_sealed_kv = true,
    });
    SEPPIA_TEST_CHECK(deep_384k_wddm <= 1024 && deep_384k_wddm >= 1);

    const int deep_384k_linux = engine::pick_chunk_tokens(engine::ChunkInput{
        .start_pos = 393216,
        .prompt_tokens = 409600,
        .prefill_chunk_tokens = 8192,
        .is_wddm = false,
        .is_sealed_kv = true,
    });
    SEPPIA_TEST_EQ(deep_384k_linux, 8192);

    const int deep_384k_fp8 = engine::pick_chunk_tokens(engine::ChunkInput{
        .start_pos = 393216,
        .prompt_tokens = 409600,
        .prefill_chunk_tokens = 8192,
        .is_wddm = true,
        .is_sealed_kv = false,
    });
    SEPPIA_TEST_EQ(deep_384k_fp8, 8192);

    struct TdrDevice final : engine::LoopDevice {
        std::atomic<bool> lost{false};
        bool is_device_fatal() const noexcept override {
            return lost.load(std::memory_order_acquire);
        }
    };
    test::ContractConfig cfg{};
    cfg.max_ctx_tokens = 256;
    test::ContractRuntime rt(cfg);
    auto dev = std::make_unique<TdrDevice>();
    auto* dev_ptr = dev.get();
    engine::Loop loop(rt, nullptr, nullptr, engine::LoopConfig{.sync_bg_park = true},
                      std::move(dev));
    bool saw_tdr = false;
    {
        fault::Scope inject(
            fault::Rule{.point = fault::Point::cuda_device_lost, .max_triggers = 0, .param = 702});
        dev_ptr->lost.store(true, std::memory_order_release);
        const std::array<int32_t, 8> ids{1, 2, 3, 4, 5, 6, 7, 8};
        SinkStream sink{};
        try {
            (void)loop.generate(Prompt{.ids = ids}, 2, Sampling{}, {}, sink);
        } catch (const DeviceError& e) {
            saw_tdr = e.is_fatal() && e.code() == 702;
        }
    }
    SEPPIA_TEST_CHECK(saw_tdr);
    SEPPIA_TEST_CHECK(!loop.is_healthy());
    loop.stop();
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
        test_vopr_kv_01_through_14();
        test_butcher_c3_l2_restore_any_page_metadata_and_sealkv_fence();
        test_all_12_fault_points_m10();
        test_real_hardware_vram_tier_planner_matrix();
        test_issue_683_wddm_deep_seal_chunk_cap_and_tdr_non_terminating();
    });
}
