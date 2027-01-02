#include "core/math.h"
#include "engine/kv_pool.h"
#include "engine/schedule.h"
#include "nn/batch.h"
#include "models/common/model.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace seppia::engine {

struct KvPoolEvictTestAccess {
    static int evict_pages(KvPool& pool, int need_pages, int32_t protected_ckpt,
                           KvEvictMode evict_policy,
                           std::vector<KvEvictedCheckpoint>* out_evicted,
                           int32_t extra_protected_node) {
        std::lock_guard lock(pool.mu_);
        return pool.evict_pages_locked(need_pages, protected_ckpt, evict_policy, out_evicted,
                                       extra_protected_node);
    }

    static int32_t checkpoint_owner_node(const KvPool& pool, int32_t ckpt_slot) {
        std::lock_guard lock(pool.mu_);
        return pool.checkpoints_[static_cast<std::size_t>(ckpt_slot)].owner_radix_node;
    }
};

}  // namespace seppia::engine

namespace {

using namespace seppia;
using namespace seppia::engine;

constexpr uint64_t splitmix64_inverse(uint64_t z) noexcept {
    constexpr uint64_t k_inv_mul2 = 0x319642b2d24d8ec3ULL;
    constexpr uint64_t k_inv_mul1 = 0x96de1b173f119089ULL;
    static_assert(0x94d049bb133111ebULL * k_inv_mul2 == 1ULL);
    static_assert(0xbf58476d1ce4e5b9ULL * k_inv_mul1 == 1ULL);

    z ^= z >> 31;
    z ^= z >> 62;
    z *= k_inv_mul2;
    z ^= z >> 27;
    z ^= z >> 54;
    z *= k_inv_mul1;
    z ^= z >> 30;
    z ^= z >> 60;
    return z - 0x9e3779b97f4a7c15ULL;
}

static_assert(math::splitmix64(splitmix64_inverse(0x0123456789abcdefULL)) ==
              0x0123456789abcdefULL);

std::vector<int32_t> make_tokens(int count, int32_t seed = 100) {
    std::vector<int32_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out[static_cast<std::size_t>(i)] = seed + i;
    }
    return out;
}

PromptImage make_prompt_image(int token_pos, int width_px, int height_px, uint8_t fill,
                              uint8_t accent) {
    auto rgb = std::make_shared<std::vector<uint8_t>>(
        static_cast<std::size_t>(width_px) * static_cast<std::size_t>(height_px) * 3, fill);
    if (!rgb->empty()) {
        (*rgb)[rgb->size() / 2] = accent;
    }
    return PromptImage{token_pos, height_px, width_px, std::move(rgb)};
}

void insert_prompt(KvPool& pool, uint64_t req_id, std::span<const int32_t> tokens,
                   std::span<const tier::ImageDigest> images = {}, uint64_t tenant_ns = 0,
                   bool attach_ckpt = false, bool is_intermediate = false,
                   uint64_t tier_id = 0) {
    const PrefixMatch match = pool.match_prefix(tokens, images, tenant_ns);
    const int page_tokens = pool.config().page_tokens;
    const int total_pages = math::ceil_div(static_cast<int>(tokens.size()), page_tokens);
    const int extra_pages = std::max(0, total_pages - static_cast<int>(match.page_ids.size()));
    const int32_t slot = pool.admit_slot(req_id, match, extra_pages, tenant_ns);
    SEPPIA_TEST_CHECK(slot >= 0);
    (void)pool.seal_pages(slot, tokens, images);
    const int full_tokens = (static_cast<int>(tokens.size()) / page_tokens) * page_tokens;
    if (attach_ckpt && full_tokens > 0) {
        const auto ckpt = pool.attach_checkpoint(
            slot, tokens.first(static_cast<std::size_t>(full_tokens)), images, is_intermediate);
        SEPPIA_TEST_CHECK(ckpt.checkpoint_slot >= 0);
    }
    if (tier_id != 0 && full_tokens > 0) {
        SEPPIA_TEST_CHECK(pool.attach_tier_entry(
            tokens.first(static_cast<std::size_t>(full_tokens)), images, tenant_ns, tier_id));
    }
    pool.release_slot(slot);
}

void test_sha256_nist_vectors() {
    const auto empty_digest = sha256_bytes({});
    SEPPIA_TEST_EQ(empty_digest[0], 0xe3b0c44298fc1c14ULL);
    SEPPIA_TEST_EQ(empty_digest[1], 0x9afbf4c8996fb924ULL);
    SEPPIA_TEST_EQ(empty_digest[2], 0x27ae41e4649b934cULL);
    SEPPIA_TEST_EQ(empty_digest[3], 0xa495991b7852b855ULL);

    constexpr std::string_view k_abc = "abc";
    const auto abc_digest = sha256_bytes(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(k_abc.data()), k_abc.size()));
    SEPPIA_TEST_EQ(abc_digest[0], 0xba7816bf8f01cfeaULL);
    SEPPIA_TEST_EQ(abc_digest[1], 0x414140de5dae2223ULL);
    SEPPIA_TEST_EQ(abc_digest[2], 0xb00361a396177a9cULL);
    SEPPIA_TEST_EQ(abc_digest[3], 0xb410ff61f20015adULL);

    constexpr std::string_view k_long =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    const auto long_digest = sha256_bytes(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(k_long.data()), k_long.size()));
    SEPPIA_TEST_EQ(long_digest[0], 0x248d6a61d20638b8ULL);
    SEPPIA_TEST_EQ(long_digest[1], 0xe5c026930c3e6039ULL);
    SEPPIA_TEST_EQ(long_digest[2], 0xa33ce45964ff2167ULL);
    SEPPIA_TEST_EQ(long_digest[3], 0xf6ecedd419db06c1ULL);
}

void test_batch_contracts_and_defaults() {
    nn::BatchSpec spec{};
    SEPPIA_TEST_CHECK(!spec.supports_batching());
    SEPPIA_TEST_CHECK(!spec.supports_spec_verify());
    SEPPIA_TEST_CHECK(spec.branch_mode == nn::BranchMode::any_page);
    SEPPIA_TEST_EQ(spec.page_tokens, 16);
    SEPPIA_TEST_EQ(spec.max_slots, 1);

    spec.max_slots = 64;
    spec.max_neural_spec_slots = 32;
    spec.max_suffix_spec_slots = 64;
    spec.max_spec_verify_rows = 1;
    SEPPIA_TEST_CHECK(!spec.supports_spec_verify());
    spec.max_spec_verify_rows = 2;
    SEPPIA_TEST_CHECK(spec.supports_spec_verify());
    spec.max_spec_verify_rows = 128;
    SEPPIA_TEST_CHECK(spec.supports_batching());
    SEPPIA_TEST_CHECK(spec.supports_spec_verify());

    nn::PageKey a{};
    a.tokens = {1, 2, 3};
    nn::PageKey b = a;
    SEPPIA_TEST_CHECK(a == b);
    b.tenant_ns = 1;
    SEPPIA_TEST_CHECK(!(a == b));

    models::PrefillRequest req{};
    SEPPIA_TEST_EQ(req.slot_id, 0);
    SEPPIA_TEST_CHECK(req.page_ids.empty());
    SEPPIA_TEST_EQ(req.total_seq_tokens, 0);
    SEPPIA_TEST_CHECK(req.wants_logits);

    SEPPIA_TEST_EQ(tier::name_of(tier::CacheIsolation::global), std::string_view("global"));
    SEPPIA_TEST_EQ(tier::name_of(tier::CacheIsolation::tenant), std::string_view("tenant"));
    SEPPIA_TEST_EQ(tier::name_of(tier::CacheIsolation::off), std::string_view("off"));
    SEPPIA_TEST_CHECK(tier::parse_cache_isolation("tenant") == tier::CacheIsolation::tenant);
    SEPPIA_TEST_CHECK(!tier::parse_cache_isolation("bogus").has_value());
}

void test_forced_splitmix64_inverse_collision() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 64;
    cfg.mapped_pages = 64;
    cfg.grow_step_pages = 16;
    KvPool pool(cfg);

    std::vector<int32_t> prompt_a = make_tokens(32, 1000);
    insert_prompt(pool, 1, prompt_a);

    const std::array<uint64_t, 4> no_img{};
    const uint64_t target_hash =
        kv_page_chain_hash(0, 0, false, no_img, std::span<const int32_t>(prompt_a.data(), 16));

    std::vector<int32_t> prompt_b(32, 0);
    for (int i = 0; i < 14; ++i) {
        prompt_b[static_cast<std::size_t>(i)] = 90000 + i;
    }
    const uint64_t prev_hash =
        kv_page_chain_hash(0, 0, false, no_img, std::span<const int32_t>(prompt_b.data(), 14));
    const uint64_t forged_word = splitmix64_inverse(target_hash) ^ prev_hash;
    prompt_b[14] = static_cast<int32_t>(static_cast<uint32_t>(forged_word & 0xFFFFFFFFULL));
    prompt_b[15] = static_cast<int32_t>(static_cast<uint32_t>(forged_word >> 32));
    for (int i = 16; i < 32; ++i) {
        prompt_b[static_cast<std::size_t>(i)] = 50000 + i;
    }

    const uint64_t forged_hash =
        kv_page_chain_hash(0, 0, false, no_img, std::span<const int32_t>(prompt_b.data(), 16));
    SEPPIA_TEST_EQ(forged_hash, target_hash);
    SEPPIA_TEST_CHECK(std::vector<int32_t>(prompt_a.begin(), prompt_a.begin() + 16) !=
                      std::vector<int32_t>(prompt_b.begin(), prompt_b.begin() + 16));

    const PrefixMatch miss = pool.match_prefix(prompt_b);
    SEPPIA_TEST_EQ(miss.reused_tokens, 0);
    SEPPIA_TEST_CHECK(miss.page_ids.empty());

    insert_prompt(pool, 2, prompt_b);

    std::vector<int32_t> query_a = prompt_a;
    query_a.push_back(777);
    const PrefixMatch hit_a = pool.match_prefix(query_a);
    SEPPIA_TEST_EQ(hit_a.reused_tokens, 32);

    std::vector<int32_t> query_b = prompt_b;
    query_b.push_back(888);
    const PrefixMatch hit_b = pool.match_prefix(query_b);
    SEPPIA_TEST_EQ(hit_b.reused_tokens, 32);
    SEPPIA_TEST_CHECK(hit_a.page_ids[0] != hit_b.page_ids[0]);

    pool.verify_invariants();
}

void test_two_image_identical_placeholder_isolation() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 128;
    cfg.mapped_pages = 128;
    cfg.grow_step_pages = 16;
    KvPool pool(cfg);

    constexpr vision::GridSpec k_grid{.tile_px = 40};
    const PromptImage img1 = make_prompt_image(16, 160, 160, 0x10, 0xAA);
    const PromptImage img2 = make_prompt_image(16, 160, 160, 0x10, 0xBB);
    const auto dig1 = compute_image_digests(std::span<const PromptImage>(&img1, 1), k_grid);
    const auto dig2 = compute_image_digests(std::span<const PromptImage>(&img2, 1), k_grid);
    SEPPIA_TEST_EQ(dig1.size(), std::size_t{1});
    SEPPIA_TEST_EQ(dig1[0].token_count, 16);
    SEPPIA_TEST_CHECK(dig1[0].sha256 != dig2[0].sha256);

    std::vector<int32_t> prompt(64, 0);
    for (int i = 0; i < 16; ++i) prompt[static_cast<std::size_t>(i)] = 100 + i;
    for (int i = 16; i < 32; ++i) prompt[static_cast<std::size_t>(i)] = -1;
    for (int i = 32; i < 64; ++i) prompt[static_cast<std::size_t>(i)] = 200 + i;

    insert_prompt(pool, 1, prompt, dig1);

    std::vector<int32_t> prompt_ext = prompt;
    prompt_ext.push_back(999);

    const PrefixMatch same_img = pool.match_prefix(prompt_ext, dig1);
    SEPPIA_TEST_EQ(same_img.reused_tokens, 64);

    const PrefixMatch other_img = pool.match_prefix(prompt_ext, dig2);
    SEPPIA_TEST_EQ(other_img.reused_tokens, 16);

    const PrefixMatch text_only = pool.match_prefix(prompt_ext, {});
    SEPPIA_TEST_EQ(text_only.reused_tokens, 16);

    const PromptImage img_at_0_a = make_prompt_image(0, 160, 160, 0x20, 0x01);
    const PromptImage img_at_0_b = make_prompt_image(0, 160, 160, 0x20, 0x02);
    const auto d0_a =
        compute_image_digests(std::span<const PromptImage>(&img_at_0_a, 1), k_grid);
    const auto d0_b =
        compute_image_digests(std::span<const PromptImage>(&img_at_0_b, 1), k_grid);

    std::vector<int32_t> p0(48, -1);
    for (int i = 16; i < 48; ++i) p0[static_cast<std::size_t>(i)] = 300 + i;
    insert_prompt(pool, 2, p0, d0_a);

    std::vector<int32_t> p0_ext = p0;
    p0_ext.push_back(42);
    SEPPIA_TEST_EQ(pool.match_prefix(p0_ext, d0_a).reused_tokens, 48);
    SEPPIA_TEST_EQ(pool.match_prefix(p0_ext, d0_b).reused_tokens, 0);

    pool.verify_invariants();
}

void test_tenant_isolation_modes() {
    const auto base = make_tokens(64, 500);
    auto query = base;
    query.push_back(999);

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::global;
        KvPool pool(cfg);

        insert_prompt(pool, 1, base, {}, 0u);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 0u).reused_tokens, 64);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 101u).reused_tokens, 0);

        insert_prompt(pool, 2, base, {}, 101u);
        const auto m0 = pool.match_prefix(query, {}, 0u);
        const auto m1 = pool.match_prefix(query, {}, 101u);
        SEPPIA_TEST_EQ(m0.reused_tokens, 64);
        SEPPIA_TEST_EQ(m1.reused_tokens, 64);
        SEPPIA_TEST_CHECK(m0.page_ids[0] != m1.page_ids[0]);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 202u).reused_tokens, 0);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(cfg);

        insert_prompt(pool, 1, base, {}, 101u);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 101u).reused_tokens, 64);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 202u).reused_tokens, 0);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 0u).reused_tokens, 0);

        insert_prompt(pool, 2, base, {}, 202u);
        const auto m1 = pool.match_prefix(query, {}, 101u);
        const auto m2 = pool.match_prefix(query, {}, 202u);
        SEPPIA_TEST_EQ(m1.reused_tokens, 64);
        SEPPIA_TEST_EQ(m2.reused_tokens, 64);
        SEPPIA_TEST_CHECK(m1.page_ids[0] != m2.page_ids[0]);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::off;
        KvPool pool(cfg);

        insert_prompt(pool, 1, base, {}, 101u);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 101u).reused_tokens, 0);
        SEPPIA_TEST_EQ(pool.stats().cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(pool.stats().free_pages, 64);
        pool.verify_invariants();
    }
}

void test_leave_one_token_and_checkpointed_branch_mode() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 128;
    cfg.mapped_pages = 128;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 2;
    cfg.branch_mode = nn::BranchMode::checkpointed;
    KvPool pool(cfg);

    const auto p64 = make_tokens(64, 10);
    insert_prompt(pool, 1, p64, {}, 0, false);
    auto q65 = p64;
    q65.push_back(999);
    SEPPIA_TEST_EQ(pool.match_prefix(q65).reused_tokens, 0);

    const int32_t slot = pool.admit_slot(2, {}, 4, 0);
    SEPPIA_TEST_CHECK(slot >= 0);
    (void)pool.seal_pages(slot, p64);
    const auto ck32 =
        pool.attach_checkpoint(slot, std::span<const int32_t>(p64.data(), 32), {}, true);
    SEPPIA_TEST_CHECK(ck32.checkpoint_slot >= 0);
    const auto ck64 = pool.attach_checkpoint(slot, p64, {}, false);
    SEPPIA_TEST_CHECK(ck64.checkpoint_slot >= 0);
    SEPPIA_TEST_CHECK(ck64.checkpoint_slot != ck32.checkpoint_slot);
    pool.release_slot(slot);

    const auto exact64 = pool.match_prefix(p64);
    SEPPIA_TEST_EQ(exact64.reused_tokens, 32);
    SEPPIA_TEST_EQ(exact64.checkpoint_slot, ck32.checkpoint_slot);

    const auto plus1 = pool.match_prefix(q65);
    SEPPIA_TEST_EQ(plus1.reused_tokens, 64);
    SEPPIA_TEST_EQ(plus1.checkpoint_slot, ck64.checkpoint_slot);

    const auto tiny = make_tokens(1, 10);
    SEPPIA_TEST_EQ(pool.match_prefix(tiny).reused_tokens, 0);

    const auto other_p = make_tokens(32, 9000);
    const int32_t slot3 = pool.admit_slot(3, {}, 2, 0);
    SEPPIA_TEST_CHECK(slot3 >= 0);
    (void)pool.seal_pages(slot3, other_p);
    const auto ck_other = pool.attach_checkpoint(slot3, other_p, {}, false);
    SEPPIA_TEST_CHECK(ck_other.checkpoint_slot == ck32.checkpoint_slot);
    SEPPIA_TEST_CHECK(ck_other.evicted.has_value());
    SEPPIA_TEST_EQ(ck_other.evicted->checkpoint_slot, ck32.checkpoint_slot);
    SEPPIA_TEST_EQ(ck_other.evicted->matched_tokens, 32);
    pool.release_slot(slot3);

    SEPPIA_TEST_EQ(pool.match_prefix(p64).reused_tokens, 0);

    SEPPIA_TEST_CHECK(
        pool.attach_tier_entry(std::span<const int32_t>(p64.data(), 32), {}, 0, 777u));
    const auto l2_hit = pool.match_prefix(p64);
    SEPPIA_TEST_EQ(l2_hit.reused_tokens, 32);
    SEPPIA_TEST_EQ(l2_hit.checkpoint_slot, -1);
    SEPPIA_TEST_EQ(l2_hit.tier_store_id, uint64_t{777});

    pool.detach_tier_entry(777u);
    SEPPIA_TEST_EQ(pool.match_prefix(p64).reused_tokens, 0);
    pool.verify_invariants();
}

void test_32k_radix_lookup_latency() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 4096;
    cfg.mapped_pages = 4096;
    cfg.grow_step_pages = 512;
    KvPool pool(cfg);

    constexpr int k_prompt_tokens = 32768;
    const auto cached = make_tokens(k_prompt_tokens, 10000);
    insert_prompt(pool, 1, cached);

    auto query = cached;
    query.push_back(42);

    const PrefixMatch warm = pool.match_prefix(query);
    SEPPIA_TEST_EQ(warm.reused_tokens, k_prompt_tokens);

    constexpr int k_iters = 500;
    const auto t0 = std::chrono::steady_clock::now();
    int64_t total_reused = 0;
    for (int i = 0; i < k_iters; ++i) {
        const PrefixMatch m = pool.match_prefix(query);
        total_reused += m.reused_tokens;
    }
    const auto t1 = std::chrono::steady_clock::now();
    SEPPIA_TEST_EQ(total_reused, static_cast<int64_t>(k_iters) * k_prompt_tokens);

    const double avg_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(k_iters);

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define SEPPIA_TEST_HAS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define SEPPIA_TEST_HAS_SANITIZER 1
#endif
#endif

#if defined(NDEBUG) && !defined(SEPPIA_TEST_HAS_SANITIZER)
    SEPPIA_TEST_CHECK(avg_us < 10.0);
#else
    SEPPIA_TEST_CHECK(avg_us < 500.0);
#endif
    pool.verify_invariants();
}

void test_64_active_slots_and_preferred_slot() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = nn::k_max_active_slots;
    cfg.reserved_max_pages = 512;
    cfg.mapped_pages = 512;
    cfg.grow_step_pages = 64;
    KvPool pool(cfg);

    const auto shared = make_tokens(32, 700);
    insert_prompt(pool, 1, shared);

    std::vector<int32_t> slots;
    slots.reserve(static_cast<std::size_t>(nn::k_max_active_slots));
    for (int i = 0; i < nn::k_max_active_slots; ++i) {
        auto prompt = shared;
        prompt.push_back(10000 + i);
        const PrefixMatch m = pool.match_prefix(prompt);
        SEPPIA_TEST_EQ(m.reused_tokens, 32);
        const int32_t preferred = (i == 0) ? 5 : -1;
        const int32_t sid = pool.admit_slot(static_cast<uint64_t>(100 + i), m, 1, 0, preferred);
        SEPPIA_TEST_CHECK(sid >= 0);
        if (i == 0) SEPPIA_TEST_EQ(sid, 5);
        slots.push_back(sid);
    }

    SEPPIA_TEST_EQ(pool.stats().active_slots, nn::k_max_active_slots);
    SEPPIA_TEST_EQ(pool.admit_slot(999, {}, 1, 0), -1);

    const auto snaps = pool.active_slot_snapshots();
    SEPPIA_TEST_EQ(static_cast<int>(snaps.size()), nn::k_max_active_slots);
    const int32_t vid = engine::pick_victim(snaps);
    SEPPIA_TEST_EQ(vid, slots.back());
    const auto preempted = pool.preempt_slot(vid);
    SEPPIA_TEST_CHECK(preempted.has_value());
    SEPPIA_TEST_EQ(preempted->slot_id, vid);
    slots.pop_back();

    for (int32_t sid : slots) pool.release_slot(sid);
    SEPPIA_TEST_EQ(pool.stats().active_slots, 0);
    pool.verify_invariants();
}

void test_50k_op_fuzz_cow_lifo_preempt_and_monotonic_shrink() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 8;
    cfg.reserved_max_pages = 256;
    cfg.mapped_pages = 64;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 4;
    cfg.branch_mode = nn::BranchMode::any_page;
    KvPool pool(cfg);

    struct LiveReq {
        int32_t slot_id = -1;
        uint64_t req_id = 0;
        uint64_t admit_order = 0;
        std::vector<int32_t> tokens;
    };

    std::mt19937_64 rng(0x5E991A2026ULL);
    std::vector<LiveReq> live;
    uint64_t next_req_id = 1;
    uint64_t next_order = 1;

    constexpr int k_num_prefixes = 6;
    std::vector<std::vector<int32_t>> shared_prefixes(k_num_prefixes);
    for (int i = 0; i < k_num_prefixes; ++i) {
        shared_prefixes[static_cast<std::size_t>(i)] = make_tokens(32 + i * 16, 1000 * (i + 1));
    }

    int cow_copies = 0;
    int preempts = 0;
    int shrinks = 0;
    int grows = 0;

    constexpr int k_ops = 50000;
    for (int op = 0; op < k_ops; ++op) {
        const uint32_t roll = static_cast<uint32_t>(rng() % 100u);

        if (roll < 28u && static_cast<int>(live.size()) < cfg.max_slots) {
            const auto& base = shared_prefixes[static_cast<std::size_t>(rng() % k_num_prefixes)];
            std::vector<int32_t> prompt = base;
            const int tail = static_cast<int>(1 + (rng() % 48u));
            for (int k = 0; k < tail; ++k) {
                prompt.push_back(static_cast<int32_t>(rng() % 32u));
            }
            const PrefixMatch match = pool.match_prefix(prompt);
            SEPPIA_TEST_CHECK(match.reused_tokens <= static_cast<int>(prompt.size()) - 1);
            const int total_pages =
                math::ceil_div(static_cast<int>(prompt.size()), cfg.page_tokens);
            const int extra = std::max(0, total_pages - static_cast<int>(match.page_ids.size()));
            const uint64_t req_id = next_req_id++;
            const int32_t sid = pool.admit_slot(req_id, match, extra, 0);
            if (sid >= 0) {
                live.push_back(LiveReq{sid, req_id, next_order++, std::move(prompt)});
            }
        } else if (roll < 52u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            LiveReq& r = live[idx];
            const int32_t extra = static_cast<int32_t>(1 + (rng() % 3u));
            const KvStepReserveRequest req{r.slot_id, extra};
            std::vector<KvStepAllocation> allocs;
            if (pool.try_reserve_step(std::span<const KvStepReserveRequest>(&req, 1), allocs)) {
                SEPPIA_TEST_EQ(static_cast<int32_t>(allocs.size()), extra);
                for (int k = 0; k < extra * cfg.page_tokens; ++k) {
                    r.tokens.push_back(static_cast<int32_t>(rng() % 64u));
                }
            } else if (live.size() >= 2) {
                auto oldest_it = std::min_element(
                    live.begin(), live.end(),
                    [](const LiveReq& a, const LiveReq& b) { return a.admit_order < b.admit_order; });
                auto newest_it = std::max_element(
                    live.begin(), live.end(),
                    [](const LiveReq& a, const LiveReq& b) { return a.admit_order < b.admit_order; });
                const auto snaps = pool.active_slot_snapshots();
                const int32_t vid = engine::pick_victim(snaps);
                const auto victim = pool.preempt_slot(vid);
                SEPPIA_TEST_CHECK(victim.has_value());
                SEPPIA_TEST_EQ(victim->slot_id, newest_it->slot_id);
                SEPPIA_TEST_EQ(victim->request_id, newest_it->req_id);
                SEPPIA_TEST_CHECK(victim->slot_id != oldest_it->slot_id);
                live.erase(newest_it);
                ++preempts;
            }
        } else if (roll < 70u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            LiveReq& r = live[idx];
            (void)pool.seal_pages(r.slot_id, r.tokens);
            const int full_toks =
                (static_cast<int>(r.tokens.size()) / cfg.page_tokens) * cfg.page_tokens;
            if (full_toks > 0 && (rng() % 4u) == 0u) {
                (void)pool.attach_checkpoint(
                    r.slot_id,
                    std::span<const int32_t>(r.tokens.data(), static_cast<std::size_t>(full_toks)),
                    {}, (rng() % 2u) == 0u);
            }
        } else if (roll < 80u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            LiveReq& r = live[idx];
            const auto pages = pool.slot_pages(r.slot_id);
            if (!pages.empty()) {
                const int32_t last_idx = static_cast<int32_t>(pages.size()) - 1;
                const CowPlan cow = pool.cow_page(r.slot_id, last_idx);
                if (cow.is_ok && cow.is_copied) {
                    SEPPIA_TEST_CHECK(cow.new_page_id != cow.old_page_id);
                    SEPPIA_TEST_EQ(pool.page_refcount(cow.new_page_id), 1);
                    ++cow_copies;
                }
            }
        } else if (roll < 92u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            pool.release_slot(live[idx].slot_id);
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (roll < 96u) {
            const int cur_mapped = pool.stats().mapped_pages;
            if (cur_mapped < cfg.reserved_max_pages) {
                const int next_mapped =
                    std::min(cfg.reserved_max_pages, cur_mapped + cfg.grow_step_pages);
                SEPPIA_TEST_EQ(pool.grow_mapped(next_mapped), next_mapped);
                ++grows;
            }
        } else {
            const int before = pool.stats().mapped_pages;
            const int target = cfg.grow_step_pages * static_cast<int>(1 + (rng() % 4u));
            (void)pool.evict_cached_above(target);
            const int highest = pool.highest_live_page_id();
            const int after = pool.shrink_mapped(target);
            SEPPIA_TEST_CHECK(after <= before);
            SEPPIA_TEST_CHECK(after >= highest + 1);
            if (after < before) ++shrinks;
        }

        if ((op % 1000) == 0) {
            pool.verify_invariants();
        }
    }

    for (const LiveReq& r : live) {
        pool.release_slot(r.slot_id);
    }
    live.clear();
    pool.verify_invariants();

    (void)pool.evict_cached_above(0);
    SEPPIA_TEST_EQ(pool.highest_live_page_id(), -1);
    SEPPIA_TEST_EQ(pool.shrink_mapped(0), 0);
    SEPPIA_TEST_EQ(pool.stats().active_pages, 0);
    SEPPIA_TEST_EQ(pool.stats().cached_unpinned_pages, 0);
    SEPPIA_TEST_EQ(pool.stats().free_pages, 0);
    SEPPIA_TEST_CHECK(cow_copies > 0);
    SEPPIA_TEST_CHECK(preempts > 0);
    SEPPIA_TEST_CHECK(grows > 0);
    SEPPIA_TEST_CHECK(shrinks > 0);
    pool.verify_invariants();
}

void test_min_heap_lowest_page_allocation_and_tail_trim() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 64;
    cfg.mapped_pages = 32;
    cfg.grow_step_pages = 16;
    KvPool pool(cfg);

    const int32_t s1 = pool.admit_slot(1, {}, 4, 0);
    const int32_t s2 = pool.admit_slot(2, {}, 4, 0);
    SEPPIA_TEST_CHECK(s1 >= 0 && s2 >= 0);
    const auto p1 = pool.slot_pages(s1);
    const auto p2 = pool.slot_pages(s2);
    SEPPIA_TEST_CHECK((p1 == std::vector<int32_t>{0, 1, 2, 3}));
    SEPPIA_TEST_CHECK((p2 == std::vector<int32_t>{4, 5, 6, 7}));

    pool.trim_tail_pages(s2, 2);
    SEPPIA_TEST_CHECK((pool.slot_pages(s2) == std::vector<int32_t>{4, 5}));
    SEPPIA_TEST_EQ(pool.page_refcount(6), 0);
    SEPPIA_TEST_EQ(pool.page_refcount(7), 0);

    pool.release_slot(s1);
    std::vector<int32_t> reallocated;
    SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s2, 3, reallocated));
    SEPPIA_TEST_CHECK((reallocated == std::vector<int32_t>{0, 1, 2}));

    pool.release_slot(s2);
    SEPPIA_TEST_EQ(pool.shrink_mapped(16), 16);
    pool.verify_invariants();
}

void test_concurrent_readers_and_writers_tsan() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 8;
    cfg.reserved_max_pages = 128;
    cfg.mapped_pages = 128;
    cfg.grow_step_pages = 32;
    KvPool pool(cfg);

    std::atomic<bool> stop{false};
    std::exception_ptr worker_err;
    std::exception_ptr reader_err;

    std::thread reader([&] {
        try {
            const auto probe = make_tokens(64, 100);
            while (!stop.load(std::memory_order_relaxed)) {
                const KvPoolStats st = pool.stats();
                SEPPIA_TEST_EQ(st.free_pages + st.active_pages + st.cached_unpinned_pages,
                               st.mapped_pages);
                (void)pool.match_prefix(probe);
            }
        } catch (...) {
            reader_err = std::current_exception();
        }
    });

    std::thread writer([&] {
        try {
            for (int iter = 0; iter < 500; ++iter) {
                const auto toks = make_tokens(48 + (iter % 4) * 16, 100 + (iter % 3));
                const PrefixMatch m = pool.match_prefix(toks);
                const int need = std::max(0, math::ceil_div(static_cast<int>(toks.size()), 16) -
                                                 static_cast<int>(m.page_ids.size()));
                const int32_t sid = pool.admit_slot(static_cast<uint64_t>(iter + 1), m, need, 0);
                if (sid >= 0) {
                    (void)pool.seal_pages(sid, toks);
                    pool.release_slot(sid);
                }
            }
        } catch (...) {
            worker_err = std::current_exception();
        }
        stop.store(true, std::memory_order_relaxed);
    });

    writer.join();
    reader.join();
    if (worker_err) std::rethrow_exception(worker_err);
    if (reader_err) std::rethrow_exception(reader_err);
    pool.verify_invariants();
}

void test_cold_tier_radix_index_and_recent_branches() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 32;
    cfg.mapped_pages = 32;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 2;
    cfg.branch_mode = nn::BranchMode::checkpointed;
    cfg.isolation = tier::CacheIsolation::tenant;
    KvPool pool(cfg);

    const auto p32 = make_tokens(32, 300);
    const auto p48 = make_tokens(48, 300);
    const auto q49 = make_tokens(49, 300);

    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p48, {}, 42, 9001));
    const PrefixMatch cold_hit = pool.match_prefix(q49, {}, 42);
    SEPPIA_TEST_EQ(cold_hit.reused_tokens, 48);
    SEPPIA_TEST_EQ(cold_hit.tier_store_id, uint64_t{9001});
    SEPPIA_TEST_CHECK(cold_hit.page_ids.empty());
    SEPPIA_TEST_EQ(pool.match_prefix(q49, {}, 99).reused_tokens, 0);

    tier::ImageDigest img_a{0, 16, {1ULL, 2ULL, 3ULL, 4ULL}};
    tier::ImageDigest img_b{0, 16, {5ULL, 6ULL, 7ULL, 8ULL}};
    const std::array<tier::ImageDigest, 1> ia{img_a};
    const std::array<tier::ImageDigest, 1> ib{img_b};
    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p32, ia, 42, 9002));
    const PrefixMatch img_hit = pool.match_prefix(q49, ia, 42);
    SEPPIA_TEST_EQ(img_hit.reused_tokens, 32);
    SEPPIA_TEST_EQ(img_hit.tier_store_id, uint64_t{9002});
    SEPPIA_TEST_EQ(pool.match_prefix(q49, ib, 42).reused_tokens, 0);

    const int32_t s0 = pool.admit_slot(1, {}, 2, 42);
    SEPPIA_TEST_CHECK(s0 >= 0);
    (void)pool.seal_pages(s0, p32);
    const auto ck = pool.attach_checkpoint(s0, p32);
    SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
    pool.release_slot(s0);

    const auto unparked = pool.recent_unparked_branches(16, 4);
    SEPPIA_TEST_EQ(unparked.size(), std::size_t{1});
    SEPPIA_TEST_EQ(unparked[0].tokens.size(), std::size_t{32});
    SEPPIA_TEST_EQ(unparked[0].checkpoint_slot, ck.checkpoint_slot);

    const PrefixMatch deeper_tier = pool.match_prefix(q49, {}, 42);
    SEPPIA_TEST_EQ(deeper_tier.reused_tokens, 48);
    SEPPIA_TEST_EQ(deeper_tier.tier_store_id, uint64_t{9001});
    SEPPIA_TEST_CHECK(deeper_tier.page_ids.empty());

    pool.detach_tier_entry(9001);
    const PrefixMatch l1_hit = pool.match_prefix(q49, {}, 42);
    SEPPIA_TEST_EQ(l1_hit.reused_tokens, 32);
    SEPPIA_TEST_EQ(l1_hit.checkpoint_slot, ck.checkpoint_slot);
    SEPPIA_TEST_EQ(l1_hit.page_ids.size(), std::size_t{2});

    pool.clear_tier_entries();
    SEPPIA_TEST_EQ(pool.match_prefix(q49, ia, 42).reused_tokens, 0);
    pool.verify_invariants();
}

void test_tier_index_longest_prefix_isolation_and_tsan_hammer() {
    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.branch_mode = nn::BranchMode::any_page;
        cfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(cfg);

        const auto p32 = make_tokens(32, 700);
        const auto p64 = make_tokens(64, 700);
        const auto p96 = make_tokens(96, 700);
        auto q97 = p96;
        q97.push_back(42);

        SEPPIA_TEST_CHECK(pool.attach_tier_entry(p32, {}, 11, 1001));
        SEPPIA_TEST_CHECK(pool.attach_tier_entry(p64, {}, 11, 1002));
        SEPPIA_TEST_CHECK(pool.attach_tier_entry(p96, {}, 11, 1003));
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(p64, {}, 11), uint64_t{1002});
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(p64, {}, 22), uint64_t{0});

        const PrefixMatch m96 = pool.match_prefix(q97, {}, 11);
        SEPPIA_TEST_EQ(m96.reused_tokens, 96);
        SEPPIA_TEST_EQ(m96.tier_store_id, uint64_t{1003});
        SEPPIA_TEST_CHECK(m96.page_ids.empty());

        insert_prompt(pool, 1, p64, {}, 11);
        const PrefixMatch deeper_tier = pool.match_prefix(q97, {}, 11);
        SEPPIA_TEST_EQ(deeper_tier.reused_tokens, 96);
        SEPPIA_TEST_EQ(deeper_tier.tier_store_id, uint64_t{1003});
        SEPPIA_TEST_CHECK(deeper_tier.page_ids.empty());

        pool.detach_tier_entry(1003);
        const PrefixMatch l1_equal_wins = pool.match_prefix(q97, {}, 11);
        SEPPIA_TEST_EQ(l1_equal_wins.reused_tokens, 64);
        SEPPIA_TEST_EQ(l1_equal_wins.page_ids.size(), std::size_t{4});

        auto q65 = p64;
        q65.push_back(77);
        SEPPIA_TEST_EQ(pool.match_prefix(q65, {}, 22).reused_tokens, 0);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 32;
        cfg.mapped_pages = 32;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::off;
        KvPool pool(cfg);

        const auto p32 = make_tokens(32, 800);
        SEPPIA_TEST_CHECK(!pool.attach_tier_entry(p32, {}, 11, 555));
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(p32, {}, 11), uint64_t{0});
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 8;
        cfg.reserved_max_pages = 128;
        cfg.mapped_pages = 128;
        cfg.grow_step_pages = 32;
        cfg.checkpoint_slots = 4;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(cfg);

        constexpr int k_threads = 8;
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<int> errors{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);

        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    ready.fetch_add(1, std::memory_order_acq_rel);
                    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                    const uint64_t tenant = static_cast<uint64_t>(1 + (t % 3));
                    for (int i = 0; i < 60; ++i) {
                        const auto toks =
                            make_tokens(32 + (i % 3) * 16, 1000 + (t % 4) * 50 + (i % 2) * 10);
                        const PrefixMatch m = pool.match_prefix(toks, {}, tenant);
                        const int need =
                            std::max(0, math::ceil_div(static_cast<int>(toks.size()), 16) -
                                            static_cast<int>(m.page_ids.size()));
                        const int32_t sid = pool.admit_slot(
                            static_cast<uint64_t>(t * 1000 + i + 1), m, need, tenant);
                        if (sid >= 0) {
                            (void)pool.seal_pages(sid, toks);
                            const int aligned = (static_cast<int>(toks.size()) / 16) * 16;
                            (void)pool.attach_checkpoint(
                                sid,
                                std::span<const int32_t>(toks.data(),
                                                         static_cast<std::size_t>(aligned)));
                            pool.release_slot(sid);
                        }
                        const uint64_t tid = static_cast<uint64_t>(t * 1000 + i + 10);
                        (void)pool.attach_tier_entry(toks, {}, tenant, tid);
                        (void)pool.find_tier_entry_id(toks, {}, tenant);
                        if ((i & 3) == 0) pool.detach_tier_entry(tid);
                        if (t == 0 && (i % 15) == 0) pool.clear_tier_entries();
                        (void)pool.recent_unparked_branches(16, 4);
                        const KvPoolStats st = pool.stats();
                        if (st.free_pages + st.active_pages + st.cached_unpinned_pages !=
                            st.mapped_pages) {
                            errors.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                } catch (...) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < k_threads) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (std::thread& w : workers) w.join();

        SEPPIA_TEST_EQ(errors.load(std::memory_order_acquire), 0);
        pool.verify_invariants();
    }
}

void test_checkpoint_lifecycle_all_kv_formats() {
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 512;
        cfg.mapped_pages = 512;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = fmt;
        KvPool pool(cfg);

        const int initial_free = pool.stats().free_pages;
        SEPPIA_TEST_EQ(initial_free, 512);

        const auto short_p = make_tokens(64, 100);
        const int32_t s_short = pool.admit_slot(1, {}, 4, 0);
        SEPPIA_TEST_CHECK(s_short >= 0);
        (void)pool.seal_pages(s_short, short_p);
        const auto ck_short = pool.attach_checkpoint(s_short, short_p, {}, true);
        SEPPIA_TEST_CHECK(ck_short.checkpoint_slot >= 0);
        SEPPIA_TEST_CHECK(ck_short.is_newly_attached);
        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_EQ(ck_short.tail_src_pages.size(), std::size_t{4});
            SEPPIA_TEST_EQ(ck_short.tail_dst_pages.size(), std::size_t{4});
        } else {
            SEPPIA_TEST_CHECK(ck_short.tail_dst_pages.empty());
        }
        pool.release_slot(s_short);
        pool.verify_invariants();

        auto q_short = short_p;
        q_short.push_back(999);
        const PrefixMatch m_short = pool.match_prefix(q_short);
        SEPPIA_TEST_EQ(m_short.reused_tokens, 64);
        SEPPIA_TEST_EQ(m_short.checkpoint_slot, ck_short.checkpoint_slot);
        SEPPIA_TEST_EQ(m_short.page_ids.size() + m_short.checkpoint_tail_pages.size(),
                       std::size_t{4});

        const auto long_p = make_tokens(1024, 2000);
        const int32_t s_long = pool.admit_slot(2, {}, 64, 0);
        SEPPIA_TEST_CHECK(s_long >= 0);
        (void)pool.seal_pages(s_long, long_p);
        const auto ck_long = pool.attach_checkpoint(s_long, long_p, {}, false);
        SEPPIA_TEST_CHECK(ck_long.checkpoint_slot >= 0);
        SEPPIA_TEST_CHECK(ck_long.checkpoint_slot != ck_short.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.stats().checkpoint_slots_used, 2);
        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_EQ(ck_long.tail_dst_pages.size(), std::size_t{15});
        }
        pool.release_slot(s_long);
        pool.verify_invariants();

        auto q_long = long_p;
        q_long.push_back(777);
        const PrefixMatch m_long = pool.match_prefix(q_long);
        SEPPIA_TEST_EQ(m_long.reused_tokens, 1024);
        SEPPIA_TEST_EQ(m_long.checkpoint_slot, ck_long.checkpoint_slot);
        SEPPIA_TEST_EQ(m_long.page_ids.size() + m_long.checkpoint_tail_pages.size(),
                       std::size_t{64});

        const int32_t c1 = pool.admit_slot(3, m_long, 2, 0);
        const int32_t c2 = pool.admit_slot(4, m_long, 2, 0);
        SEPPIA_TEST_CHECK(c1 >= 0 && c2 >= 0 && c1 != c2);
        const auto p_c1 = pool.slot_pages(c1);
        const auto p_c2 = pool.slot_pages(c2);
        SEPPIA_TEST_EQ(p_c1.size(), std::size_t{66});
        SEPPIA_TEST_EQ(p_c2.size(), std::size_t{66});
        for (std::size_t i = 0; i < m_long.page_ids.size(); ++i) {
            SEPPIA_TEST_EQ(p_c1[i], p_c2[i]);
        }
        if (kv::is_sealed(fmt)) {
            for (std::size_t i = m_long.page_ids.size(); i < 64; ++i) {
                SEPPIA_TEST_CHECK(p_c1[i] != p_c2[i]);
                SEPPIA_TEST_EQ(pool.page_refcount(p_c1[i]), 1);
                SEPPIA_TEST_EQ(pool.page_refcount(p_c2[i]), 1);
            }
        }
        pool.release_slot(c1);
        pool.release_slot(c2);
        pool.verify_invariants();

        const auto third_p = make_tokens(512, 9000);
        const int32_t s3 = pool.admit_slot(5, {}, 32, 0);
        SEPPIA_TEST_CHECK(s3 >= 0);
        (void)pool.seal_pages(s3, third_p);
        const auto ck_third = pool.attach_checkpoint(s3, third_p, {}, false);
        SEPPIA_TEST_EQ(ck_third.checkpoint_slot, ck_short.checkpoint_slot);
        SEPPIA_TEST_CHECK(ck_third.evicted.has_value());
        SEPPIA_TEST_EQ(ck_third.evicted->matched_tokens, 64);
        SEPPIA_TEST_EQ(ck_third.evicted->page_ids.size(), std::size_t{4});
        pool.release_slot(s3);
        pool.verify_invariants();

        (void)pool.evict_cached_above(0);
        const KvPoolStats cleared = pool.stats();
        SEPPIA_TEST_EQ(cleared.free_pages, initial_free);
        SEPPIA_TEST_EQ(cleared.active_pages, 0);
        SEPPIA_TEST_EQ(cleared.cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(cleared.checkpoint_slots_used, 0);
        pool.verify_invariants();
    }
}

void test_checkpoint_ancestry_ladder_and_evict_queue_skip() {
    for (const kv::Format fmt : {kv::Format::fp8, kv::Format::seal4}) {
        {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 4;
            cfg.reserved_max_pages = 512;
            cfg.mapped_pages = 512;
            cfg.grow_step_pages = 64;
            cfg.checkpoint_slots = 2;
            cfg.branch_mode = nn::BranchMode::checkpointed;
            cfg.kv_format = fmt;
            KvPool pool(cfg);

            const auto other = make_tokens(512, 8000);
            insert_prompt(pool, 1, other, {}, 0, true, false);

            const auto long_prompt = make_tokens(2048, 100);
            const int32_t slot = pool.admit_slot(2, {}, 128, 0);
            SEPPIA_TEST_CHECK(slot >= 0);
            (void)pool.seal_pages(slot, long_prompt);
            const auto ck_anc = pool.attach_checkpoint(
                slot, std::span<const int32_t>(long_prompt.data(), 1024), {}, true);
            SEPPIA_TEST_CHECK(ck_anc.checkpoint_slot >= 0);
            SEPPIA_TEST_CHECK(!ck_anc.evicted.has_value());

            const auto ck_desc = pool.attach_checkpoint(slot, long_prompt, {}, true);
            SEPPIA_TEST_CHECK(ck_desc.checkpoint_slot >= 0);
            SEPPIA_TEST_CHECK(ck_desc.evicted.has_value());
            SEPPIA_TEST_EQ(ck_desc.evicted->matched_tokens, 1024);
            SEPPIA_TEST_EQ(ck_desc.checkpoint_slot, ck_anc.checkpoint_slot);
            pool.release_slot(slot);

            auto q_other = other;
            q_other.push_back(99);
            const PrefixMatch other_hit = pool.match_prefix(q_other);
            SEPPIA_TEST_EQ(other_hit.reused_tokens, 512);
            SEPPIA_TEST_CHECK(other_hit.checkpoint_slot >= 0);
            pool.verify_invariants();
        }

        {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 4;
            cfg.reserved_max_pages = 512;
            cfg.mapped_pages = 512;
            cfg.grow_step_pages = 64;
            cfg.checkpoint_slots = 3;
            cfg.branch_mode = nn::BranchMode::checkpointed;
            cfg.kv_format = fmt;
            KvPool pool(cfg);

            const auto distinct_a = make_tokens(512, 1000);
            insert_prompt(pool, 1, distinct_a, {}, 0, true, false);

            const auto near_b = make_tokens(528, 5000);
            const int32_t sb = pool.admit_slot(2, {}, 33, 0);
            SEPPIA_TEST_CHECK(sb >= 0);
            (void)pool.seal_pages(sb, near_b);
            const auto ck_b1 =
                pool.attach_checkpoint(sb, std::span<const int32_t>(near_b.data(), 512), {}, false);
            const auto ck_b2 = pool.attach_checkpoint(sb, near_b, {}, false);
            SEPPIA_TEST_CHECK(ck_b1.checkpoint_slot >= 0 && ck_b2.checkpoint_slot >= 0);
            pool.release_slot(sb);

            const auto distinct_c = make_tokens(512, 9000);
            const int32_t sc = pool.admit_slot(3, {}, 32, 0);
            SEPPIA_TEST_CHECK(sc >= 0);
            (void)pool.seal_pages(sc, distinct_c);
            const auto ck_c = pool.attach_checkpoint(sc, distinct_c, {}, false);
            SEPPIA_TEST_CHECK(ck_c.evicted.has_value());
            SEPPIA_TEST_EQ(ck_c.evicted->checkpoint_slot, ck_b1.checkpoint_slot);
            pool.release_slot(sc);

            auto q_a = distinct_a;
            q_a.push_back(77);
            SEPPIA_TEST_EQ(pool.match_prefix(q_a).reused_tokens, 512);
            pool.verify_invariants();
        }

        {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 4;
            cfg.reserved_max_pages = 512;
            cfg.mapped_pages = 512;
            cfg.grow_step_pages = 64;
            cfg.checkpoint_slots = 3;
            cfg.branch_mode = nn::BranchMode::checkpointed;
            cfg.kv_format = fmt;
            KvPool pool(cfg);

            const auto ladder = make_tokens(3072, 200);
            const int32_t slot = pool.admit_slot(1, {}, 192, 0);
            SEPPIA_TEST_CHECK(slot >= 0);
            (void)pool.seal_pages(slot, ladder);
            for (int pos : {512, 1024, 1536, 2048, 2560, 3072}) {
                const auto ck = pool.attach_checkpoint(
                    slot, std::span<const int32_t>(ladder.data(), static_cast<std::size_t>(pos)),
                    {}, pos < 3072);
                SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
            }
            pool.release_slot(slot);

            std::vector<int32_t> mid_query(ladder.begin(), ladder.begin() + 1800);
            const PrefixMatch mid_hit = pool.match_prefix(mid_query);
            SEPPIA_TEST_CHECK(mid_hit.reused_tokens >= 512);
            SEPPIA_TEST_CHECK(mid_hit.checkpoint_slot >= 0);
            pool.verify_invariants();
        }
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 10;
        cfg.mapped_pages = 10;
        cfg.grow_step_pages = 4;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        const auto ckpt_prompt = make_tokens(64, 100);
        insert_prompt(pool, 1, ckpt_prompt, {}, 0, true, false);
        const auto plain_prompt = make_tokens(64, 5000);
        insert_prompt(pool, 2, plain_prompt, {}, 0, false, false);
        SEPPIA_TEST_EQ(pool.stats().free_pages, 2);

        const int32_t s3 = pool.admit_slot(3, {}, 6, 0);
        SEPPIA_TEST_CHECK(s3 >= 0);
        auto q_ckpt = ckpt_prompt;
        q_ckpt.push_back(999);
        const PrefixMatch preserved = pool.match_prefix(q_ckpt);
        SEPPIA_TEST_EQ(preserved.reused_tokens, 64);
        SEPPIA_TEST_CHECK(preserved.checkpoint_slot >= 0);
        pool.release_slot(s3);

        const int32_t s4 = pool.admit_slot(4, {}, 10, 0);
        SEPPIA_TEST_CHECK(s4 >= 0);
        SEPPIA_TEST_EQ(pool.stats().checkpoint_slots_used, 0);
        pool.release_slot(s4);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 512;
        cfg.mapped_pages = 512;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 3;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::seal4;
        KvPool pool(cfg);

        const auto distinct_a = make_tokens(512, 1000);
        insert_prompt(pool, 1, distinct_a, {}, 0, true, false);

        auto branch_b1 = make_tokens(512, 5000);
        auto branch_b2 = branch_b1;
        for (int i = 0; i < 16; ++i) {
            branch_b1[static_cast<std::size_t>(496 + i)] = 6000 + i;
            branch_b2[static_cast<std::size_t>(496 + i)] = 7000 + i;
        }
        branch_b2.resize(528, 7100);
        const std::vector<tier::ImageDigest> b1_imgs = {
            tier::ImageDigest{496, 16, {1, 2, 3, 4}},
        };

        const int32_t s1 = pool.admit_slot(2, {}, 32, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, branch_b1, b1_imgs);
        const auto ck_b1 = pool.attach_checkpoint(s1, branch_b1, b1_imgs, false);
        pool.release_slot(s1);

        const int32_t s2 = pool.admit_slot(3, {}, 33, 0);
        SEPPIA_TEST_CHECK(s2 >= 0);
        (void)pool.seal_pages(s2, branch_b2);
        const auto ck_b2 = pool.attach_checkpoint(s2, branch_b2, {}, false);
        SEPPIA_TEST_CHECK(ck_b1.checkpoint_slot >= 0 && ck_b2.checkpoint_slot >= 0);
        pool.release_slot(s2);

        const auto distinct_c = make_tokens(512, 9000);
        const int32_t s3 = pool.admit_slot(4, {}, 32, 0);
        SEPPIA_TEST_CHECK(s3 >= 0);
        (void)pool.seal_pages(s3, distinct_c);
        const auto ck_c = pool.attach_checkpoint(s3, distinct_c, {}, false);
        SEPPIA_TEST_CHECK(ck_c.evicted.has_value());
        SEPPIA_TEST_EQ(ck_c.evicted->checkpoint_slot, ck_b1.checkpoint_slot);
        pool.release_slot(s3);
        pool.verify_invariants();
    }

    for (kv::Format fmt : {kv::Format::fp8, kv::Format::seal2}) {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 512;
        cfg.mapped_pages = 512;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = fmt;
        KvPool pool(cfg);

        const auto prompt_a = make_tokens(1024, 100);
        const auto inter_b = make_tokens(1024, 5000);
        const auto prompt_c = make_tokens(1024, 9000);

        const int32_t s0 = pool.admit_slot(1, {}, 64, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, prompt_a);
        const auto ck_a = pool.attach_checkpoint(s0, prompt_a, {}, false, true);
        SEPPIA_TEST_CHECK(ck_a.checkpoint_slot >= 0);

        const int32_t s1 = pool.admit_slot(2, {}, 64, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, inter_b);
        const auto ck_b = pool.attach_checkpoint(s1, inter_b, {}, false, false);
        SEPPIA_TEST_CHECK(ck_b.checkpoint_slot >= 0);
        pool.release_slot(s1);

        const int32_t s2 = pool.admit_slot(3, {}, 64, 0);
        SEPPIA_TEST_CHECK(s2 >= 0);
        (void)pool.seal_pages(s2, prompt_c);
        const auto ck_c = pool.attach_checkpoint(s2, prompt_c, {}, false, false);
        SEPPIA_TEST_CHECK(ck_c.evicted.has_value());
        SEPPIA_TEST_EQ(ck_c.evicted->checkpoint_slot, ck_b.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(prompt_a, {}, 0), ck_a.checkpoint_slot);
        pool.release_slot(s2);
        pool.release_slot(s0);
        pool.verify_invariants();
    }
}

void test_wave_r2_tier_node_leak_bound_and_atomic_cow() {
    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(cfg);

        for (int i = 0; i < 2000; ++i) {
            const auto prefix = make_tokens(64, 10000 + i * 7);
            const uint64_t id_a = static_cast<uint64_t>(20000 + i * 2);
            const uint64_t id_b = id_a + 1;
            SEPPIA_TEST_CHECK(pool.attach_tier_entry(prefix, {}, 1, id_a));
            SEPPIA_TEST_CHECK(pool.attach_tier_entry(prefix, {}, 1, id_b));
            pool.detach_tier_entry(id_a);
            SEPPIA_TEST_EQ(pool.find_tier_entry_id(prefix, {}, 1), id_b);
            pool.detach_tier_entry(id_b);
            SEPPIA_TEST_EQ(pool.find_tier_entry_id(prefix, {}, 1), uint64_t{0});
        }
        SEPPIA_TEST_CHECK(pool.tier_node_count() <= std::size_t{64});
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 8;
        cfg.mapped_pages = 8;
        cfg.grow_step_pages = 4;
        cfg.branch_mode = nn::BranchMode::any_page;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        const auto toks64 = make_tokens(64, 500);
        const int32_t s0 = pool.admit_slot(1, {}, 4, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, toks64);
        const auto s0_pages_before = pool.slot_pages(s0);

        auto query = toks64;
        query.push_back(999);
        const PrefixMatch m = pool.match_prefix(query);
        SEPPIA_TEST_EQ(m.page_ids.size(), std::size_t{4});
        const int32_t s1 = pool.admit_slot(2, m, 0, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        SEPPIA_TEST_EQ(pool.stats().free_pages, 4);

        const CowPlan cow = pool.cow_page(s1, 1, KvEvictMode::none);
        SEPPIA_TEST_CHECK(cow.is_ok && cow.is_copied);
        SEPPIA_TEST_EQ(cow.copies.size(), std::size_t{3});
        const auto s0_pages_after = pool.slot_pages(s0);
        const auto s1_pages_after = pool.slot_pages(s1);
        SEPPIA_TEST_CHECK(s0_pages_before == s0_pages_after);
        SEPPIA_TEST_EQ(s1_pages_after[0], s0_pages_after[0]);
        for (int p = 1; p < 4; ++p) {
            SEPPIA_TEST_CHECK(s1_pages_after[static_cast<std::size_t>(p)] !=
                              s0_pages_after[static_cast<std::size_t>(p)]);
            SEPPIA_TEST_EQ(pool.page_refcount(s1_pages_after[static_cast<std::size_t>(p)]), 1);
            SEPPIA_TEST_EQ(cow.copies[static_cast<std::size_t>(p - 1)].old_page_id,
                           s0_pages_after[static_cast<std::size_t>(p)]);
            SEPPIA_TEST_EQ(cow.copies[static_cast<std::size_t>(p - 1)].new_page_id,
                           s1_pages_after[static_cast<std::size_t>(p)]);
        }
        pool.verify_invariants();

        auto mod_toks = toks64;
        mod_toks[20] = 8888;
        const SealStats sr = pool.seal_pages(s1, mod_toks);
        SEPPIA_TEST_EQ(sr.newly_sealed_pages, 3);
        pool.verify_invariants();

        std::vector<int32_t> extra;
        SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s1, 1, extra, KvEvictMode::none));
        SEPPIA_TEST_EQ(pool.stats().free_pages, 0);
        const auto s0_snap = pool.slot_pages(s0);
        const CowPlan oom = pool.cow_page(s0, 1, KvEvictMode::none);
        SEPPIA_TEST_CHECK(!oom.is_ok && !oom.is_copied && oom.copies.empty());
        SEPPIA_TEST_CHECK(pool.slot_pages(s0) == s0_snap);
        pool.verify_invariants();

        pool.release_slot(s1);
        pool.release_slot(s0);
        pool.verify_invariants();
    }
}

void test_admit_slot_rejects_stale_match_aba_and_allows_radix_split() {
    for (kv::Format fmt : {kv::Format::fp8, kv::Format::seal4}) {
        const bool is_sealed = kv::is_sealed(fmt);
        const int prompt_toks = is_sealed ? 512 : 64;
        const int prompt_pages = prompt_toks / 16;
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = prompt_pages;
        cfg.mapped_pages = prompt_pages;
        cfg.grow_step_pages = prompt_pages;
        cfg.branch_mode = nn::BranchMode::any_page;
        cfg.kv_format = fmt;
        KvPool pool(cfg);

        const auto prompt_a = make_tokens(prompt_toks, 1000);
        const int32_t s0 = pool.admit_slot(1, {}, prompt_pages, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, prompt_a);
        pool.release_slot(s0);

        auto query_a = prompt_a;
        query_a.push_back(9999);
        const PrefixMatch stale_match = pool.match_prefix(query_a);
        SEPPIA_TEST_CHECK(!stale_match.page_ids.empty());

        const auto prompt_b = make_tokens(prompt_toks, 50000);
        const int32_t s1 = pool.admit_slot(2, {}, prompt_pages, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, prompt_b);
        pool.release_slot(s1);

        const int32_t stale_slot = pool.admit_slot(3, stale_match, 0, 0);
        SEPPIA_TEST_EQ(stale_slot, -1);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 80;
        cfg.mapped_pages = 80;
        cfg.grow_step_pages = 32;
        cfg.checkpoint_slots = 1;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::seal4;
        KvPool pool(cfg);

        const auto prompt_a = make_tokens(512, 2000);
        const int32_t s0 = pool.admit_slot(1, {}, 32, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, prompt_a);
        const auto ck_a = pool.attach_checkpoint(s0, prompt_a, {}, false, false);
        SEPPIA_TEST_EQ(ck_a.checkpoint_slot, 0);
        pool.release_slot(s0);

        auto query_a = prompt_a;
        query_a.push_back(7777);
        const PrefixMatch stale_seal_match = pool.match_prefix(query_a);
        SEPPIA_TEST_EQ(stale_seal_match.checkpoint_slot, 0);
        SEPPIA_TEST_CHECK(!stale_seal_match.checkpoint_tail_pages.empty());

        pool.discard_checkpoint(0);
        const auto prompt_b = make_tokens(512, 60000);
        const int32_t s1 = pool.admit_slot(2, {}, 32, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, prompt_b);
        const auto ck_b = pool.attach_checkpoint(s1, prompt_b, {}, false, false);
        SEPPIA_TEST_EQ(ck_b.checkpoint_slot, 0);
        pool.release_slot(s1);

        const int32_t stale_slot = pool.admit_slot(3, stale_seal_match, 0, 0);
        SEPPIA_TEST_EQ(stale_slot, -1);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 32;
        cfg.mapped_pages = 32;
        cfg.grow_step_pages = 16;
        cfg.checkpoint_slots = 1;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        const auto prompt_a = make_tokens(64, 3000);
        const int32_t s0 = pool.admit_slot(1, {}, 4, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, prompt_a);
        const auto ck_a = pool.attach_checkpoint(s0, prompt_a, {}, false, false);
        SEPPIA_TEST_EQ(ck_a.checkpoint_slot, 0);
        pool.release_slot(s0);

        auto query_a = prompt_a;
        query_a.push_back(8888);
        const PrefixMatch stale_ckpt_match = pool.match_prefix(query_a);
        SEPPIA_TEST_EQ(stale_ckpt_match.checkpoint_slot, 0);
        SEPPIA_TEST_EQ(stale_ckpt_match.page_ids.size(), std::size_t{4});

        const auto prompt_b = make_tokens(64, 70000);
        const int32_t s1 = pool.admit_slot(2, {}, 4, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, prompt_b);
        const auto ck_b = pool.attach_checkpoint(s1, prompt_b, {}, false, false);
        SEPPIA_TEST_EQ(ck_b.checkpoint_slot, 0);
        pool.release_slot(s1);

        const int32_t stale_slot = pool.admit_slot(3, stale_ckpt_match, 1, 0);
        SEPPIA_TEST_EQ(stale_slot, -1);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 32;
        cfg.mapped_pages = 32;
        cfg.grow_step_pages = 16;
        cfg.branch_mode = nn::BranchMode::any_page;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        const auto prompt_a = make_tokens(64, 4000);
        const int32_t s0 = pool.admit_slot(1, {}, 4, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, prompt_a);
        pool.release_slot(s0);

        auto query_a = prompt_a;
        for (int i = 0; i < 16; ++i) query_a.push_back(9000 + i);
        const PrefixMatch split_match = pool.match_prefix(query_a);
        SEPPIA_TEST_EQ(split_match.page_ids.size(), std::size_t{4});

        auto branch = prompt_a;
        for (int i = 32; i < 64; ++i) branch[static_cast<std::size_t>(i)] = 80000 + i;
        const int32_t s_branch = pool.admit_slot(2, {}, 4, 0);
        SEPPIA_TEST_CHECK(s_branch >= 0);
        (void)pool.seal_pages(s_branch, branch);
        pool.release_slot(s_branch);

        const int32_t s_admit = pool.admit_slot(3, split_match, 1, 0);
        SEPPIA_TEST_CHECK(s_admit >= 0);
        const SealStats sr = pool.seal_pages(s_admit, query_a);
        SEPPIA_TEST_EQ(sr.newly_sealed_pages, 1);
        pool.release_slot(s_admit);
        pool.verify_invariants();
    }
}


void test_take_freed_pages_tracks_release_trim_and_evict() {
    KvPoolConfig cfg{};
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 16;
    cfg.mapped_pages = 16;
    cfg.page_tokens = 16;
    KvPool pool(cfg);
    SEPPIA_TEST_CHECK(pool.take_freed_pages().empty());

    std::vector<int32_t> tokens(48);
    for (int i = 0; i < 48; ++i) tokens[static_cast<std::size_t>(i)] = 100 + i;
    const PrefixMatch m = pool.match_prefix(tokens);
    const int32_t slot = pool.admit_slot(0, m, 3, 0);
    SEPPIA_TEST_CHECK(slot >= 0);
    pool.trim_tail_pages(slot, 1);
    const std::vector<int32_t> after_trim = pool.take_freed_pages();
    SEPPIA_TEST_EQ(after_trim.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(pool.take_freed_pages().empty());

    pool.release_slot(slot);
    const std::vector<int32_t> after_release = pool.take_freed_pages();
    SEPPIA_TEST_EQ(after_release.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(pool.take_freed_pages().empty());
}

void test_checkpointed_multiturn_cow_shrink_tier_and_12thread_tsan() {
    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 8;
        cfg.reserved_max_pages = 128;
        cfg.mapped_pages = 32;
        cfg.grow_step_pages = 16;
        cfg.checkpoint_slots = 8;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        const auto turn1 = make_tokens(64, 5000);
        const int32_t s0 = pool.admit_slot(1, {}, 4, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, turn1);
        const CheckpointAttach ck1 = pool.attach_checkpoint(s0, turn1, {}, false, false);
        SEPPIA_TEST_CHECK(ck1.checkpoint_slot >= 0);
        pool.release_slot(s0);

        auto turn2a = turn1;
        for (int i = 0; i < 32; ++i) turn2a.push_back(6000 + i);
        auto turn2b = turn1;
        for (int i = 0; i < 32; ++i) turn2b.push_back(7000 + i);

        const PrefixMatch m2a = pool.match_prefix(turn2a);
        SEPPIA_TEST_EQ(m2a.reused_tokens, 64);
        SEPPIA_TEST_EQ(m2a.checkpoint_slot, ck1.checkpoint_slot);
        const int32_t s2a = pool.admit_slot(2, m2a, 2, 0);
        SEPPIA_TEST_CHECK(s2a >= 0);

        const PrefixMatch m2b = pool.match_prefix(turn2b);
        SEPPIA_TEST_EQ(m2b.reused_tokens, 64);
        const int32_t s2b = pool.admit_slot(3, m2b, 2, 0);
        SEPPIA_TEST_CHECK(s2b >= 0);

        const CowPlan cow = pool.cow_page(s2b, 3);
        SEPPIA_TEST_CHECK(cow.is_ok);
        SEPPIA_TEST_CHECK(cow.is_copied);
        SEPPIA_TEST_CHECK(cow.new_page_id != pool.slot_pages(s2a)[3]);

        (void)pool.seal_pages(s2a, turn2a);
        const CheckpointAttach ck2a = pool.attach_checkpoint(s2a, turn2a, {}, false, false);
        SEPPIA_TEST_CHECK(ck2a.checkpoint_slot >= 0);
        pool.release_slot(s2a);
        pool.release_slot(s2b);

        SEPPIA_TEST_CHECK(pool.attach_tier_entry(turn2a, {}, 0, 9001u));
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(turn2a, {}, 0), 9001u);

        SEPPIA_TEST_EQ(pool.grow_mapped(64), 64);
        (void)pool.evict_cached_above(16);
        const int shrunk = pool.shrink_mapped(16);
        SEPPIA_TEST_CHECK(shrunk <= 64);
        pool.detach_tier_entry(9001u);
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(turn2a, {}, 0), 0u);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 12;
        cfg.reserved_max_pages = 256;
        cfg.mapped_pages = 192;
        cfg.grow_step_pages = 32;
        cfg.checkpoint_slots = 8;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        constexpr int k_threads = 12;
        std::barrier start_gate(k_threads);
        std::array<std::exception_ptr, k_threads> errs{};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    start_gate.arrive_and_wait();
                    for (int iter = 0; iter < 80; ++iter) {
                        const int base_seed = 10000 + (iter % 4) * 100;
                        auto toks = make_tokens(48 + (t % 3) * 16, base_seed);
                        toks.back() += t * 17 + iter;
                        const PrefixMatch m = pool.match_prefix(toks);
                        const int total_pages = math::ceil_div(static_cast<int>(toks.size()), 16);
                        const int extra =
                            std::max(1, total_pages - static_cast<int>(m.page_ids.size()));
                        const uint64_t req_id =
                            static_cast<uint64_t>(t + 1) * 10000u + static_cast<uint64_t>(iter + 1);
                        const int32_t sid = pool.admit_slot(req_id, m, extra, 0);
                        if (sid >= 0) {
                            (void)pool.seal_pages(sid, toks);
                            if ((iter & 3) == 0) {
                                (void)pool.attach_checkpoint(sid, toks, {}, false, false);
                            }
                            if ((iter & 7) == 0 && !pool.slot_pages(sid).empty()) {
                                (void)pool.cow_page(sid, 0);
                            }
                            pool.release_slot(sid);
                        }
                        const uint64_t tier_id =
                            static_cast<uint64_t>(t + 1) * 1000u + static_cast<uint64_t>(iter & 3);
                        if ((iter & 1) == 0) {
                            (void)pool.attach_tier_entry(toks, {}, 0, tier_id);
                        } else {
                            (void)pool.find_tier_entry_id(toks, {}, 0);
                            pool.detach_tier_entry(tier_id);
                        }
                        const KvPoolStats st = pool.stats();
                        SEPPIA_TEST_EQ(st.free_pages + st.active_pages + st.cached_unpinned_pages,
                                       st.mapped_pages);
                    }
                } catch (...) {
                    errs[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
        for (auto& w : workers) w.join();
        for (const auto& ep : errs) {
            if (ep) std::rethrow_exception(ep);
        }
        pool.verify_invariants();
    }
}

void test_issue647_alternating_ab_ckpt2_and_c3_state_invariants() {
    for (const kv::Format fmt : {kv::Format::fp8, kv::Format::seal4}) {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 1024;
        cfg.mapped_pages = 1024;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = fmt;
        KvPool pool(cfg);

        const auto conv_a = make_tokens(4096, 10000);
        const auto conv_b = make_tokens(2048, 50000);

        auto run_turn = [&](uint64_t req_id, const std::vector<int32_t>& prompt, int inter_split,
                            int expected_reuse) {
            auto query = prompt;
            query.push_back(static_cast<int32_t>(900000 + req_id));
            const PrefixMatch m = pool.match_prefix(query);
            SEPPIA_TEST_EQ(m.reused_tokens, expected_reuse);
            const int total_pages = math::ceil_div(static_cast<int>(query.size()), 16);
            const int extra = std::max(1, total_pages - static_cast<int>(m.page_ids.size()));
            const int32_t sid = pool.admit_slot(req_id, m, extra, 0);
            SEPPIA_TEST_CHECK(sid >= 0);
            (void)pool.seal_pages(sid, prompt);
            if (m.reused_tokens < inter_split) {
                (void)pool.attach_checkpoint(
                    sid, std::span<const int32_t>(prompt.data(), static_cast<std::size_t>(inter_split)),
                    {}, true, false);
            }
            const auto ck_end = pool.attach_checkpoint(sid, prompt, {}, false, true);
            SEPPIA_TEST_CHECK(ck_end.checkpoint_slot >= 0);
            pool.release_slot(sid);
            pool.verify_invariants();
        };

        run_turn(1, conv_a, 2048, 0);
        run_turn(2, conv_b, 1024, 0);
        run_turn(3, conv_a, 2048, 4096);
        run_turn(4, conv_b, 1024, 2048);
        run_turn(5, conv_a, 2048, 4096);
        run_turn(6, conv_b, 1024, 2048);
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 2;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        KvPool pool(cfg);

        const auto toks = make_tokens(64, 7000);
        const uint64_t g1 = pool.next_tier_generation();
        const uint64_t g2 = pool.next_tier_generation();
        SEPPIA_TEST_CHECK(pool.attach_tier_entry(toks, {}, 0, 1001, engine::TierLevel::l3_disk, g2));
        SEPPIA_TEST_CHECK(
            !pool.attach_tier_entry(toks, {}, 0, 1000, engine::TierLevel::l3_disk, g1));
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(toks, {}, 0), uint64_t{1001});

        const uint64_t g_before_clear = pool.next_tier_generation();
        pool.clear_tier_entries();
        SEPPIA_TEST_CHECK(!pool.attach_tier_entry(toks, {}, 0, 1002, engine::TierLevel::l3_disk,
                                                  g_before_clear));
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(toks, {}, 0), uint64_t{0});
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 2;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 32;
        KvPool pool(cfg);
        const int target = pool.begin_shrink_mapped(16);
        SEPPIA_TEST_EQ(target, 16);
        const KvPoolStats mid = pool.stats();
        SEPPIA_TEST_EQ(mid.mapped_pages, 16);
        SEPPIA_TEST_EQ(mid.free_pages + mid.active_pages + mid.cached_unpinned_pages,
                       mid.mapped_pages);
        pool.rollback_shrink_mapped(target);
        SEPPIA_TEST_EQ(pool.stats().mapped_pages, 32);
        SEPPIA_TEST_EQ(pool.stats().free_pages, 32);
        pool.verify_invariants();
    }
}

void test_non_sealed_checkpoint_eviction_protection_and_out_evicted() {
    for (const nn::BranchMode mode : {nn::BranchMode::checkpointed, nn::BranchMode::any_page}) {
        auto make_two_ckpt_pool = [&]() {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 4;
            cfg.reserved_max_pages = 16;
            cfg.mapped_pages = 16;
            cfg.checkpoint_slots = 4;
            cfg.branch_mode = mode;
            cfg.kv_format = kv::Format::fp8;
            return KvPool(cfg);
        };

        const auto toks_a = make_tokens(48, 1000);
        const auto toks_b = make_tokens(48, 5000);

        {
            KvPool pool = make_two_ckpt_pool();
            insert_prompt(pool, 1, toks_a, {}, 0, true);
            insert_prompt(pool, 2, toks_b, {}, 0, true);

            const int32_t ckpt_a = pool.find_checkpoint_slot(toks_a, {}, 0);
            const int32_t ckpt_b = pool.find_checkpoint_slot(toks_b, {}, 0);
            SEPPIA_TEST_CHECK(ckpt_a >= 0 && ckpt_b >= 0 && ckpt_a != ckpt_b);

            std::vector<KvEvictedCheckpoint> evicted;
            const int freed = KvPoolEvictTestAccess::evict_pages(
                pool, 1, ckpt_a, KvEvictMode::all, &evicted, -1);
            SEPPIA_TEST_CHECK(freed >= 1);
            SEPPIA_TEST_EQ(pool.find_checkpoint_slot(toks_a, {}, 0), ckpt_a);
            SEPPIA_TEST_EQ(pool.find_checkpoint_slot(toks_b, {}, 0), int32_t{-1});
            SEPPIA_TEST_EQ(evicted.size(), std::size_t{1});
            SEPPIA_TEST_EQ(evicted[0].checkpoint_slot, ckpt_b);
            SEPPIA_TEST_EQ(evicted[0].matched_tokens, 48);
            SEPPIA_TEST_EQ(evicted[0].page_ids.size(), std::size_t{3});
            SEPPIA_TEST_CHECK(evicted[0].tokens == toks_b);
            pool.verify_invariants();
        }

        {
            KvPool pool = make_two_ckpt_pool();
            insert_prompt(pool, 1, toks_a, {}, 0, true);
            insert_prompt(pool, 2, toks_b, {}, 0, true);

            const int32_t ckpt_a = pool.find_checkpoint_slot(toks_a, {}, 0);
            const int32_t ckpt_b = pool.find_checkpoint_slot(toks_b, {}, 0);
            const int32_t node_a = KvPoolEvictTestAccess::checkpoint_owner_node(pool, ckpt_a);
            SEPPIA_TEST_CHECK(ckpt_a >= 0 && ckpt_b >= 0 && node_a > 0);

            std::vector<KvEvictedCheckpoint> evicted;
            const int freed = KvPoolEvictTestAccess::evict_pages(
                pool, 2, -1, KvEvictMode::all, &evicted, node_a);
            SEPPIA_TEST_CHECK(freed >= 2);
            SEPPIA_TEST_EQ(pool.find_checkpoint_slot(toks_a, {}, 0), ckpt_a);
            SEPPIA_TEST_EQ(pool.find_checkpoint_slot(toks_b, {}, 0), int32_t{-1});
            SEPPIA_TEST_EQ(evicted.size(), std::size_t{1});
            SEPPIA_TEST_EQ(evicted[0].checkpoint_slot, ckpt_b);
            SEPPIA_TEST_EQ(evicted[0].matched_tokens, 48);
            SEPPIA_TEST_CHECK(evicted[0].tokens == toks_b);
            pool.verify_invariants();
        }

        {
            KvPool pool = make_two_ckpt_pool();
            insert_prompt(pool, 1, toks_a, {}, 0, true);
            insert_prompt(pool, 2, toks_b, {}, 0, true);

            const int32_t ckpt_a = pool.find_checkpoint_slot(toks_a, {}, 0);
            const int32_t ckpt_b = pool.find_checkpoint_slot(toks_b, {}, 0);
            const int32_t node_b = KvPoolEvictTestAccess::checkpoint_owner_node(pool, ckpt_b);
            SEPPIA_TEST_CHECK(ckpt_a >= 0 && ckpt_b >= 0 && node_b > 0);

            std::vector<KvEvictedCheckpoint> evicted;
            const int freed = KvPoolEvictTestAccess::evict_pages(
                pool, 2, ckpt_a, KvEvictMode::all, &evicted, node_b);
            SEPPIA_TEST_EQ(freed, 0);
            SEPPIA_TEST_CHECK(evicted.empty());
            SEPPIA_TEST_EQ(pool.find_checkpoint_slot(toks_a, {}, 0), ckpt_a);
            SEPPIA_TEST_EQ(pool.find_checkpoint_slot(toks_b, {}, 0), ckpt_b);
            pool.verify_invariants();
        }
    }
}

void test_kv_pool_reclaim_unlock_toctou_admit_cow_and_reserve() {
    struct HookReclaimer final : KvReclaimer {
        KvPool* pool = nullptr;
        std::function<void()> on_quiesce;
        int calls = 0;

        void quiesce_reclaim() override {
            ++calls;
            auto hook = std::move(on_quiesce);
            on_quiesce = nullptr;
            if (hook) {
                std::exception_ptr err;
                std::thread mutator([&] {
                    try {
                        hook();
                    } catch (...) {
                        err = std::current_exception();
                    }
                });
                mutator.join();
                if (err) std::rethrow_exception(err);
            }
            const auto batch = pool->begin_reclaim();
            if (!batch.pages.empty()) pool->finish_reclaim(batch.pages);
        }
    };

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 16;
        cfg.mapped_pages = 16;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::seal4;
        KvPool pool(cfg);
        HookReclaimer reclaimer;
        reclaimer.pool = &pool;
        pool.set_reclaimer(&reclaimer);

        const auto toks_a = make_tokens(64, 2000);
        const int32_t s_init = pool.admit_slot(1, PrefixMatch{}, 4, 0);
        SEPPIA_TEST_CHECK(s_init >= 0);
        (void)pool.seal_pages(s_init, toks_a);
        const auto attached = pool.attach_checkpoint(s_init, toks_a, {}, false, false);
        SEPPIA_TEST_CHECK(attached.checkpoint_slot >= 0);
        pool.release_slot(s_init);
        reclaimer.quiesce_reclaim();

        const int avail = pool.stats().free_pages;
        SEPPIA_TEST_CHECK(avail > 0);
        const int32_t s_drain = pool.admit_slot(2, PrefixMatch{}, avail, 0);
        SEPPIA_TEST_CHECK(s_drain >= 0);
        pool.release_slot(s_drain);
        SEPPIA_TEST_EQ(pool.page_state_counts()[static_cast<std::size_t>(PageState::free)], 0);
        SEPPIA_TEST_CHECK(
            pool.page_state_counts()[static_cast<std::size_t>(PageState::invalidating)] > 0);

        auto query = toks_a;
        query.push_back(9999);
        const PrefixMatch match = pool.match_prefix(query);
        SEPPIA_TEST_EQ(match.checkpoint_slot, attached.checkpoint_slot);
        SEPPIA_TEST_CHECK(!match.checkpoint_tail_pages.empty());

        reclaimer.calls = 0;
        reclaimer.on_quiesce = [&] { pool.discard_checkpoint(attached.checkpoint_slot); };
        const int32_t admitted = pool.admit_slot(3, match, 1, 0);
        SEPPIA_TEST_EQ(admitted, int32_t{-1});
        SEPPIA_TEST_CHECK(reclaimer.calls >= 1);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 4;
        cfg.mapped_pages = 4;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);
        HookReclaimer reclaimer;
        reclaimer.pool = &pool;
        pool.set_reclaimer(&reclaimer);

        const auto toks = make_tokens(32, 3000);
        const int32_t s0 = pool.admit_slot(1, PrefixMatch{}, 2, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, toks);

        const int32_t s1 = pool.admit_slot(2, PrefixMatch{}, 2, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        pool.release_slot(s1);
        SEPPIA_TEST_EQ(pool.page_state_counts()[static_cast<std::size_t>(PageState::free)], 0);
        SEPPIA_TEST_CHECK(
            pool.page_state_counts()[static_cast<std::size_t>(PageState::invalidating)] > 0);

        reclaimer.calls = 0;
        reclaimer.on_quiesce = [&] { pool.release_slot(s0); };
        const CowPlan plan = pool.cow_page(s0, 0);
        SEPPIA_TEST_CHECK(!plan.is_ok);
        SEPPIA_TEST_CHECK(!plan.is_copied);
        SEPPIA_TEST_CHECK(!pool.is_slot_active(s0));
        SEPPIA_TEST_CHECK(reclaimer.calls >= 1);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 4;
        cfg.mapped_pages = 4;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);
        HookReclaimer reclaimer;
        reclaimer.pool = &pool;
        pool.set_reclaimer(&reclaimer);

        const auto toks = make_tokens(48, 4000);
        const int32_t s0 = pool.admit_slot(1, PrefixMatch{}, 3, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, std::span<const int32_t>(toks.data(), 16));

        const int32_t s1 = pool.admit_slot(2, PrefixMatch{}, 1, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        pool.release_slot(s1);
        SEPPIA_TEST_EQ(pool.page_state_counts()[static_cast<std::size_t>(PageState::free)], 0);
        SEPPIA_TEST_CHECK(
            pool.page_state_counts()[static_cast<std::size_t>(PageState::invalidating)] > 0);

        reclaimer.calls = 0;
        reclaimer.on_quiesce = [&] { (void)pool.seal_pages(s0, toks); };
        const CowPlan plan = pool.cow_page(s0, 0);
        SEPPIA_TEST_CHECK(!plan.is_ok);
        SEPPIA_TEST_CHECK(reclaimer.calls >= 1);
        pool.release_slot(s0);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 4;
        cfg.mapped_pages = 4;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);
        HookReclaimer reclaimer;
        reclaimer.pool = &pool;
        pool.set_reclaimer(&reclaimer);

        const int32_t s0 = pool.admit_slot(1, PrefixMatch{}, 2, 0);
        const int32_t s1 = pool.admit_slot(2, PrefixMatch{}, 2, 0);
        SEPPIA_TEST_CHECK(s0 >= 0 && s1 >= 0);
        pool.release_slot(s1);
        SEPPIA_TEST_EQ(pool.page_state_counts()[static_cast<std::size_t>(PageState::free)], 0);
        SEPPIA_TEST_CHECK(
            pool.page_state_counts()[static_cast<std::size_t>(PageState::invalidating)] > 0);

        reclaimer.calls = 0;
        reclaimer.on_quiesce = [&] { pool.release_slot(s0); };
        std::vector<KvStepAllocation> allocs;
        const KvStepReserveRequest req{s0, 1};
        SEPPIA_TEST_CHECK(
            !pool.try_reserve_step(std::span<const KvStepReserveRequest>(&req, 1), allocs));
        SEPPIA_TEST_CHECK(!pool.is_slot_active(s0));
        SEPPIA_TEST_CHECK(reclaimer.calls >= 1);
        pool.verify_invariants();
    }
}

void test_w2d_soft_root_recent_protection_and_incremental_seal_parity() {
    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 1024;
        cfg.mapped_pages = 1024;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 6;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        std::vector<int32_t> chat;
        std::vector<int32_t> turn_lens;
        for (int turn = 0; turn < 20; ++turn) {
            const int delta = (turn < 10) ? 256 : 64;
            const auto add = make_tokens(delta, 1000 + turn * 300);
            chat.insert(chat.end(), add.begin(), add.end());
            turn_lens.push_back(static_cast<int32_t>(chat.size()));
            const int32_t pages_need = static_cast<int32_t>(chat.size()) / cfg.page_tokens;
            const PrefixMatch m = pool.match_prefix(chat);
            const int32_t extra = pages_need - static_cast<int32_t>(m.page_ids.size());
            const int32_t s = pool.admit_slot(static_cast<uint64_t>(turn + 1), m,
                                              std::max(0, extra), 0);
            SEPPIA_TEST_CHECK(s >= 0);
            (void)pool.seal_pages(s, chat);
            const auto ck = pool.attach_checkpoint(s, chat, {}, false);
            SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
            pool.release_slot(s);
        }

        const std::span<const int32_t> root_span(
            chat.data(), static_cast<std::size_t>(turn_lens.front()));
        SEPPIA_TEST_CHECK(pool.find_checkpoint_slot(root_span, {}, 0) >= 0);
        for (int recent = 17; recent < 20; ++recent) {
            const std::span<const int32_t> recent_span(
                chat.data(), static_cast<std::size_t>(turn_lens[static_cast<std::size_t>(recent)]));
            SEPPIA_TEST_CHECK(pool.find_checkpoint_slot(recent_span, {}, 0) >= 0);
        }
        pool.verify_invariants();
    }

    for (int ckpt_slots : {2, 3, 4}) {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 512;
        cfg.mapped_pages = 512;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = ckpt_slots;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        std::vector<int32_t> chat;
        int32_t prev_len = 0;
        for (int turn = 0; turn < 10; ++turn) {
            const auto add = make_tokens(turn < 5 ? 128 : 32, 5000 + turn * 200);
            prev_len = static_cast<int32_t>(chat.size());
            chat.insert(chat.end(), add.begin(), add.end());
            const int32_t pages_need = static_cast<int32_t>(chat.size()) / cfg.page_tokens;
            const PrefixMatch m = pool.match_prefix(chat);
            const int32_t extra = pages_need - static_cast<int32_t>(m.page_ids.size());
            const int32_t s = pool.admit_slot(static_cast<uint64_t>(turn + 1), m,
                                              std::max(0, extra), 0);
            SEPPIA_TEST_CHECK(s >= 0);
            (void)pool.seal_pages(s, chat);
            const auto ck = pool.attach_checkpoint(s, chat, {}, false);
            SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
            pool.release_slot(s);
        }
        SEPPIA_TEST_CHECK(pool.find_checkpoint_slot(chat, {}, 0) >= 0);
        if (ckpt_slots >= 2) {
            const std::span<const int32_t> prev_span(chat.data(), static_cast<std::size_t>(prev_len));
            SEPPIA_TEST_CHECK(pool.find_checkpoint_slot(prev_span, {}, 0) >= 0);
        }
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 512;
        cfg.mapped_pages = 512;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 6;
        cfg.branch_mode = nn::BranchMode::checkpointed;
        cfg.isolation = tier::CacheIsolation::tenant;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        const auto b1 = make_tokens(128, 90000);
        auto b2 = b1;
        const auto b2_ext = make_tokens(128, 91000);
        b2.insert(b2.end(), b2_ext.begin(), b2_ext.end());
        insert_prompt(pool, 1, b1, {}, 200, true, false);
        insert_prompt(pool, 2, b2, {}, 200, true, false);

        std::vector<int32_t> a_chat;
        for (int turn = 0; turn < 12; ++turn) {
            const auto add = make_tokens(64, 10000 + turn * 200);
            a_chat.insert(a_chat.end(), add.begin(), add.end());
            const int32_t pages_need = static_cast<int32_t>(a_chat.size()) / cfg.page_tokens;
            const PrefixMatch m = pool.match_prefix(a_chat, {}, 100);
            const int32_t extra = pages_need - static_cast<int32_t>(m.page_ids.size());
            const int32_t s = pool.admit_slot(static_cast<uint64_t>(10 + turn), m,
                                              std::max(0, extra), 100);
            SEPPIA_TEST_CHECK(s >= 0);
            (void)pool.seal_pages(s, a_chat);
            const auto ck = pool.attach_checkpoint(s, a_chat, {}, false);
            SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
            pool.release_slot(s);
        }

        SEPPIA_TEST_CHECK(pool.find_checkpoint_slot(b1, {}, 200) >= 0);
        SEPPIA_TEST_CHECK(pool.find_checkpoint_slot(b2, {}, 200) >= 0);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 256;
        cfg.mapped_pages = 256;
        cfg.grow_step_pages = 32;
        cfg.checkpoint_slots = 4;
        cfg.isolation = tier::CacheIsolation::tenant;
        cfg.kv_format = kv::Format::fp8;

        KvPool inc_pool(cfg);
        KvPool ref_pool(cfg);

        const auto full = make_tokens(256, 3000);
        const std::vector<tier::ImageDigest> imgs = {
            tier::ImageDigest{32, 16, {11, 22, 33, 44}},
            tier::ImageDigest{160, 16, {55, 66, 77, 88}},
        };

        const int32_t ref_s = ref_pool.admit_slot(1, PrefixMatch{}, 16, 42);
        SEPPIA_TEST_CHECK(ref_s >= 0);
        const SealStats ref_st = ref_pool.seal_pages(ref_s, full, imgs);
        SEPPIA_TEST_EQ(ref_st.newly_sealed_pages, 16);
        ref_pool.release_slot(ref_s);

        const int32_t inc_s = inc_pool.admit_slot(1, PrefixMatch{}, 16, 42);
        SEPPIA_TEST_CHECK(inc_s >= 0);
        int total_sealed = 0;
        for (int len : {32, 48, 96, 176, 256}) {
            const SealStats st = inc_pool.seal_pages(
                inc_s, std::span<const int32_t>(full.data(), static_cast<std::size_t>(len)), imgs);
            total_sealed += st.newly_sealed_pages;
        }
        SEPPIA_TEST_EQ(total_sealed, 16);

        const CowPlan cow = inc_pool.cow_page(inc_s, 10);
        SEPPIA_TEST_CHECK(cow.is_ok);
        auto diverged = full;
        diverged[160] += 777;
        const std::vector<tier::ImageDigest> imgs_first_only = {imgs[0]};
        const SealStats after_cow = inc_pool.seal_pages(inc_s, diverged, imgs_first_only);
        SEPPIA_TEST_EQ(after_cow.newly_sealed_pages, 6);
        inc_pool.release_slot(inc_s);

        auto mid_split = full;
        mid_split[64] += 555;
        const int32_t split_s = inc_pool.admit_slot(2, inc_pool.match_prefix(mid_split, imgs, 42),
                                                    12, 42);
        SEPPIA_TEST_CHECK(split_s >= 0);
        const SealStats mid_st = inc_pool.seal_pages(split_s, mid_split, imgs);
        SEPPIA_TEST_CHECK(mid_st.newly_sealed_pages > 0);
        inc_pool.release_slot(split_s);

        auto q_full = full;
        q_full.push_back(9999);
        SEPPIA_TEST_EQ(inc_pool.match_prefix(q_full, imgs, 42).reused_tokens,
                       ref_pool.match_prefix(q_full, imgs, 42).reused_tokens);
        SEPPIA_TEST_EQ(inc_pool.match_prefix(q_full, imgs, 99).reused_tokens, 0);

        auto q_div = diverged;
        q_div.push_back(8888);
        SEPPIA_TEST_EQ(inc_pool.match_prefix(q_div, imgs_first_only, 42).reused_tokens, 256);

        auto q_mid = mid_split;
        q_mid.push_back(7777);
        SEPPIA_TEST_EQ(inc_pool.match_prefix(q_mid, imgs, 42).reused_tokens, 256);

        inc_pool.verify_invariants();
        ref_pool.verify_invariants();
    }
}

}  // namespace

int main() {
    return seppia::test::run("models_kv_pool", [] {
        test_sha256_nist_vectors();
        test_batch_contracts_and_defaults();
        test_forced_splitmix64_inverse_collision();
        test_two_image_identical_placeholder_isolation();
        test_tenant_isolation_modes();
        test_leave_one_token_and_checkpointed_branch_mode();
        test_32k_radix_lookup_latency();
        test_64_active_slots_and_preferred_slot();
        test_min_heap_lowest_page_allocation_and_tail_trim();
        test_50k_op_fuzz_cow_lifo_preempt_and_monotonic_shrink();
        test_concurrent_readers_and_writers_tsan();
        test_cold_tier_radix_index_and_recent_branches();
        test_tier_index_longest_prefix_isolation_and_tsan_hammer();
        test_checkpoint_lifecycle_all_kv_formats();
        test_checkpoint_ancestry_ladder_and_evict_queue_skip();
        test_wave_r2_tier_node_leak_bound_and_atomic_cow();
        test_admit_slot_rejects_stale_match_aba_and_allows_radix_split();
        test_take_freed_pages_tracks_release_trim_and_evict();
        test_checkpointed_multiturn_cow_shrink_tier_and_12thread_tsan();
        test_issue647_alternating_ab_ckpt2_and_c3_state_invariants();
        test_non_sealed_checkpoint_eviction_protection_and_out_evicted();
        test_kv_pool_reclaim_unlock_toctou_admit_cow_and_reserve();
        test_w2d_soft_root_recent_protection_and_incremental_seal_parity();
    });
}
