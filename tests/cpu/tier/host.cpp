#include "core/memory.h"
#include "seppia/vram.h"
#include "tier/budget.h"
#include "tier/disk.h"
#include "tier/slab.h"
#include "test_support.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

seppia::tier::Entry make_entry(std::initializer_list<int32_t> toks) {
    return seppia::tier::Entry{std::vector<int32_t>(toks), {}};
}

void test_auto_host_budget_and_retry() {
    using namespace seppia::tier::detail;

    constexpr std::size_t k_page_bytes = 4096;
    constexpr std::size_t k_win_total_bytes = std::size_t{8340749} * k_page_bytes;
    constexpr std::size_t k_win_half_bytes = k_win_total_bytes / 2;
    constexpr std::size_t k_pinned_bytes = std::size_t{2898176} * k_page_bytes;
    constexpr std::size_t k_one_full_bytes = std::size_t{2850} << 20;

    const seppia::HostMemInfo win_mem{
        k_win_total_bytes,
        std::size_t{20} << 30,
        std::size_t{20} << 30,
        0,
    };
    const std::size_t pin_cap_bytes = seppia::vram::probe_host_budget(
        win_mem, k_pinned_bytes, k_win_half_bytes, std::size_t{2} << 30, false, true, false);
    const std::size_t auto_budget_bytes =
        align_down_pages(std::min(pin_cap_bytes, std::max(k_one_full_bytes * 2,
                                                          std::min(k_win_total_bytes / 4,
                                                                   std::size_t{32} << 30))),
                         k_page_bytes);
    SEPPIA_TEST_EQ(auto_budget_bytes % k_page_bytes, std::size_t{0});
    SEPPIA_TEST_CHECK(auto_budget_bytes < k_win_half_bytes - k_pinned_bytes);
    SEPPIA_TEST_CHECK(seppia::cuda::detail::fits_pin_quota(auto_budget_bytes, k_pinned_bytes,
                                                           k_win_half_bytes, k_page_bytes));

    {
        constexpr std::size_t k_wddm_cap_bytes = std::size_t{4456} << 20;
        std::vector<std::size_t> tried_bytes;
        std::size_t chosen_bytes = 0;
        std::string last_err;
        auto chosen = retry_auto_host(
            auto_budget_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                if (budget_bytes > k_wddm_cap_bytes) {
                    throw std::runtime_error("cudaHostRegister failed: cudaErrorMemoryAllocation");
                }
                return budget_bytes;
            },
            &chosen_bytes, &last_err);
        SEPPIA_TEST_CHECK(chosen.has_value());
        SEPPIA_TEST_EQ(tried_bytes.size(), std::size_t{2});
        SEPPIA_TEST_EQ(tried_bytes[0], auto_budget_bytes);
        SEPPIA_TEST_EQ(chosen_bytes, *chosen);
        SEPPIA_TEST_CHECK(chosen_bytes >= k_one_full_bytes);
        SEPPIA_TEST_CHECK(chosen_bytes <= k_wddm_cap_bytes);
        SEPPIA_TEST_EQ(chosen_bytes % k_page_bytes, std::size_t{0});
        SEPPIA_TEST_CHECK(last_err.find("cudaErrorMemoryAllocation") != std::string::npos);
    }

    {
        constexpr std::size_t k_initial_bytes = std::size_t{4000} << 20;
        constexpr std::size_t k_tight_cap_bytes = k_one_full_bytes + k_page_bytes;
        std::vector<std::size_t> tried_bytes;
        std::size_t chosen_bytes = 0;
        auto chosen = retry_auto_host(
            k_initial_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                if (budget_bytes > k_tight_cap_bytes) {
                    throw std::runtime_error("cap exceeded");
                }
                return budget_bytes;
            },
            &chosen_bytes);
        SEPPIA_TEST_CHECK(chosen.has_value());
        SEPPIA_TEST_EQ(chosen_bytes, k_one_full_bytes);
        SEPPIA_TEST_CHECK(tried_bytes.size() >= std::size_t{2});
    }

    {
        std::vector<std::size_t> tried_bytes;
        std::size_t chosen_bytes = 123;
        std::string last_err;
        auto chosen = retry_auto_host(
            auto_budget_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                throw std::runtime_error("below one snapshot");
            },
            &chosen_bytes, &last_err);
        SEPPIA_TEST_CHECK(!chosen.has_value());
        SEPPIA_TEST_EQ(chosen_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(tried_bytes.back(), k_one_full_bytes);
        SEPPIA_TEST_EQ(last_err, std::string("below one snapshot"));
    }

    {
        constexpr std::size_t k_small_initial_bytes = std::size_t{1024} << 20;
        std::vector<std::size_t> tried_bytes;
        auto chosen = retry_auto_host(
            k_small_initial_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                throw std::runtime_error("small initial failed");
            });
        SEPPIA_TEST_CHECK(!chosen.has_value());
        SEPPIA_TEST_EQ(tried_bytes.size(), std::size_t{1});
        SEPPIA_TEST_EQ(tried_bytes[0], k_small_initial_bytes);
    }

    SEPPIA_TEST_EQ(step_auto_host_bytes(k_page_bytes, 0, k_page_bytes), std::size_t{0});

    {
        constexpr std::size_t k_gib = std::size_t{1} << 30;
        const seppia::HostMemInfo linux_mem{
            .total_bytes = 64 * k_gib,
            .available_bytes = 40 * k_gib,
            .commit_available_bytes = 40 * k_gib,
            .reclaimable_ws_bytes = 0,
        };
        constexpr std::size_t k_pin_limit = 32 * k_gib;
        constexpr std::size_t k_embed_pinned = 4 * k_gib;
        constexpr std::size_t k_stale_planned = 30 * k_gib;

        const std::size_t resolved = resolve_auto_host_budget(AutoHostBudgetInput{
            .mem = linux_mem,
            .currently_pinned_bytes = k_embed_pinned,
            .pin_limit_bytes = k_pin_limit,
            .pin_headroom_bytes = std::size_t{512} << 20,
            .page_bytes = k_page_bytes,
            .full_snapshot_bytes = 2 * k_gib,
            .planned_budget_bytes = k_stale_planned,
            .has_pin_limit_override = false,
            .is_windows = false,
        });
        SEPPIA_TEST_EQ(resolved, k_pin_limit - k_embed_pinned);
        SEPPIA_TEST_CHECK(seppia::cuda::detail::fits_pin_quota(resolved, k_embed_pinned,
                                                               k_pin_limit, k_page_bytes));

        std::vector<std::size_t> attempts;
        std::size_t chosen_bytes = 0;
        auto picked = retry_auto_host(
            resolved, 2 * k_gib, k_page_bytes,
            [&](std::size_t b) -> std::optional<std::size_t> {
                attempts.push_back(b);
                if (!seppia::cuda::detail::fits_pin_quota(b, k_embed_pinned, k_pin_limit,
                                                          k_page_bytes)) {
                    throw std::runtime_error("exceeds host pin limit");
                }
                return b;
            },
            &chosen_bytes);
        SEPPIA_TEST_CHECK(picked.has_value());
        SEPPIA_TEST_EQ(attempts.size(), std::size_t{1});
        SEPPIA_TEST_EQ(chosen_bytes, resolved);

        const std::size_t zero_planned = resolve_auto_host_budget(AutoHostBudgetInput{
            .mem = linux_mem,
            .currently_pinned_bytes = k_embed_pinned,
            .pin_limit_bytes = k_pin_limit,
            .pin_headroom_bytes = std::size_t{512} << 20,
            .page_bytes = k_page_bytes,
            .full_snapshot_bytes = 2 * k_gib,
            .planned_budget_bytes = std::size_t{0},
            .has_pin_limit_override = false,
            .is_windows = false,
        });
        SEPPIA_TEST_EQ(zero_planned, std::size_t{0});

        const std::size_t exhausted = resolve_auto_host_budget(AutoHostBudgetInput{
            .mem = linux_mem,
            .currently_pinned_bytes = k_pin_limit,
            .pin_limit_bytes = k_pin_limit,
            .pin_headroom_bytes = std::size_t{512} << 20,
            .page_bytes = k_page_bytes,
            .full_snapshot_bytes = 2 * k_gib,
            .planned_budget_bytes = k_stale_planned,
            .has_pin_limit_override = false,
            .is_windows = false,
        });
        SEPPIA_TEST_EQ(exhausted, std::size_t{0});
    }
}

void test_slab_churn_longest_prefix_and_bounds() {
    using namespace seppia::tier;

    {
        Slab zero_slab(0, 256);
        Entry e = make_entry({1, 2, 3});
        SEPPIA_TEST_CHECK(!zero_slab.alloc(e, 1).has_value());
        SEPPIA_TEST_EQ(e.tokens.size(), std::size_t{3});
        SEPPIA_TEST_EQ(zero_slab.usage().slots_used, 0);
        SEPPIA_TEST_EQ(zero_slab.usage().used_bytes, std::size_t{0});
    }

    {
        Slab slab(2048, 256);
        SEPPIA_TEST_THROWS((void)Slab(1024, 300), std::invalid_argument);
        Entry overflow_entry = make_entry({9, 9});
        SEPPIA_TEST_CHECK(
            !slab.alloc(overflow_entry, std::numeric_limits<std::size_t>::max()).has_value());
        SEPPIA_TEST_EQ(overflow_entry.tokens.size(), std::size_t{2});

        const auto p3 = slab.alloc(make_entry({1, 2, 3}), 256);
        const auto p6 = slab.alloc(make_entry({1, 2, 3, 4, 5, 6}), 256);
        SEPPIA_TEST_CHECK(p3.has_value() && p6.has_value());
        SEPPIA_TEST_CHECK(slab.meta(p3->id) != nullptr);

        const auto branch_a = slab.alloc(make_entry({1, 2, 3, 4, 5, 6, 7, 8, 9}), 256);
        const auto branch_b = slab.alloc(make_entry({1, 2, 3, 99, 100}), 256);
        SEPPIA_TEST_CHECK(branch_a.has_value() && branch_b.has_value());

        const std::vector<int32_t> query_long{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const auto hit_long = slab.find_prefix(query_long, 3);
        SEPPIA_TEST_CHECK(hit_long.has_value());
        SEPPIA_TEST_EQ(hit_long->id, branch_a->id);
        SEPPIA_TEST_EQ(hit_long->matched_tokens, 9);

        const std::vector<int32_t> query_branch{1, 2, 3, 99, 100, 101};
        const auto hit_branch = slab.find_prefix(query_branch, 3);
        SEPPIA_TEST_CHECK(hit_branch.has_value());
        SEPPIA_TEST_EQ(hit_branch->id, branch_b->id);
        SEPPIA_TEST_EQ(hit_branch->matched_tokens, 5);

        Entry img_entry = make_entry({50, 51, 52, 53});
        img_entry.image_digests.push_back(ImageDigest{1, 2, {1ULL, 2ULL, 3ULL, 4ULL}});
        const auto img_alloc = slab.alloc(img_entry, 256);
        SEPPIA_TEST_CHECK(img_alloc.has_value());
        const std::vector<int32_t> img_query{50, 51, 52, 53, 54};
        SEPPIA_TEST_CHECK(!slab.find_prefix(img_query, 2).has_value());
        const ImageDigest wrong_img{1, 2, {9ULL, 8ULL, 7ULL, 6ULL}};
        SEPPIA_TEST_CHECK(
            !slab.find_prefix(img_query, 2, 0, std::span<const ImageDigest>(&wrong_img, 1))
                 .has_value());
        const ImageDigest right_img{1, 2, {1ULL, 2ULL, 3ULL, 4ULL}};
        const auto img_hit =
            slab.find_prefix(img_query, 2, 0, std::span<const ImageDigest>(&right_img, 1));
        SEPPIA_TEST_CHECK(img_hit.has_value() && img_hit->id == img_alloc->id);
    }

    {
        Slab churn(2048, 256);
        std::vector<uint64_t> live_ids;
        for (int step = 0; step < 64; ++step) {
            const std::size_t payload_bytes = 128u + static_cast<std::size_t>((step % 4) * 192u);
            Entry e = make_entry({1000 + step, 2000 + step, 3000 + step});
            std::vector<SlabEvicted> evicted;
            const auto alloc = churn.alloc(e, payload_bytes, &evicted);
            SEPPIA_TEST_CHECK(alloc.has_value());
            SEPPIA_TEST_CHECK(alloc->offset_bytes % 256u == 0u);
            SEPPIA_TEST_CHECK(alloc->offset_bytes + alloc->aligned_bytes <= churn.budget_bytes());
            SEPPIA_TEST_CHECK(churn.usage().used_bytes <= churn.budget_bytes());

            live_ids.push_back(alloc->id);
            for (const SlabEvicted& ev : evicted) {
                live_ids.erase(std::remove(live_ids.begin(), live_ids.end(), ev.id),
                               live_ids.end());
            }

            if ((step % 5) == 0 && !live_ids.empty()) {
                churn.touch(live_ids.front());
                const auto mru = churn.list_mru();
                SEPPIA_TEST_CHECK(!mru.empty());
                SEPPIA_TEST_EQ(mru.front().id, live_ids.front());
            }

            const auto mru = churn.list_mru();
            std::vector<std::pair<std::size_t, std::size_t>> ranges;
            ranges.reserve(mru.size());
            std::size_t sum_bytes = 0;
            for (const SlabAllocation& a : mru) {
                ranges.emplace_back(a.offset_bytes, a.offset_bytes + a.aligned_bytes);
                sum_bytes += a.aligned_bytes;
            }
            SEPPIA_TEST_EQ(sum_bytes, churn.usage().used_bytes);
            std::sort(ranges.begin(), ranges.end());
            for (std::size_t i = 1; i < ranges.size(); ++i) {
                SEPPIA_TEST_CHECK(ranges[i - 1].second <= ranges[i].first);
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("tier_host", [] {
    using namespace seppia::tier;

    Slab slab(1024, 256);

    const auto a = slab.alloc(make_entry({1, 2, 3}), 200);
    SEPPIA_TEST_CHECK(a.has_value());
    SEPPIA_TEST_CHECK(a->offset_bytes == 0);
    SEPPIA_TEST_CHECK(a->aligned_bytes == 256);

    const auto b = slab.alloc(make_entry({10, 20, 30}), 256);
    SEPPIA_TEST_CHECK(b.has_value());
    SEPPIA_TEST_CHECK(b->offset_bytes == 256);

    const auto c = slab.alloc(make_entry({100, 200, 300}), 256);
    SEPPIA_TEST_CHECK(c.has_value());
    SEPPIA_TEST_CHECK(c->offset_bytes == 512);
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 3);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 768);

    const auto freed_b = slab.free(b->id);
    SEPPIA_TEST_CHECK(freed_b.has_value());
    SEPPIA_TEST_CHECK(freed_b->id == b->id);

    const auto d = slab.alloc(make_entry({40, 50, 60}), 200);
    SEPPIA_TEST_CHECK(d.has_value());
    SEPPIA_TEST_CHECK(d->offset_bytes == 256);

    {
        const std::vector<int32_t> exact_prompt = {1, 2, 3};
        const auto em = slab.find_prefix(exact_prompt, 2);
        SEPPIA_TEST_CHECK(em.has_value());
        SEPPIA_TEST_CHECK(em->id == a->id);
        SEPPIA_TEST_CHECK(em->matched_tokens == 3);

        const std::vector<int32_t> ext_prompt = {1, 2, 3, 4};
        const auto m = slab.find_prefix(ext_prompt, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        SEPPIA_TEST_CHECK(m->id == a->id);
        SEPPIA_TEST_CHECK(m->matched_tokens == 3);

        SEPPIA_TEST_CHECK(!slab.find_prefix(ext_prompt, 4).has_value());
    }

    {
        std::vector<SlabEvicted> evicted;
        const auto a_ext = slab.alloc(make_entry({1, 2, 3, 4, 5}), 256, &evicted);
        SEPPIA_TEST_CHECK(a_ext.has_value());
        SEPPIA_TEST_CHECK(slab.meta(a->id) != nullptr);

        evicted.clear();
        const auto a_exact = slab.alloc(make_entry({1, 2, 3}), 256, &evicted);
        SEPPIA_TEST_CHECK(a_exact.has_value());
        SEPPIA_TEST_EQ(evicted.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(evicted[0].id == a->id);
        SEPPIA_TEST_CHECK(evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(a->id) == nullptr);
        SEPPIA_TEST_CHECK(slab.meta(a_ext->id) != nullptr);
        SEPPIA_TEST_CHECK(a_exact->offset_bytes == 0);
    }

    {
        const auto m_c = slab.meta(c->id);
        SEPPIA_TEST_CHECK(m_c != nullptr);
        slab.touch(c->id);

        std::vector<SlabEvicted> evicted;
        const auto big = slab.alloc(make_entry({7, 8, 9}), 512, &evicted);
        SEPPIA_TEST_CHECK(big.has_value());
        SEPPIA_TEST_CHECK(!evicted.empty());
        SEPPIA_TEST_CHECK(evicted[0].id == d->id);
        SEPPIA_TEST_CHECK(!evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(c->id) != nullptr);
    }

    {
        const Usage before = slab.usage();
        Entry oversize{{9, 8, 7, 6}, {42, 43}};
        SEPPIA_TEST_CHECK(!slab.alloc(oversize, 2048).has_value());
        SEPPIA_TEST_EQ(oversize.tokens.size(), std::size_t{4});
        SEPPIA_TEST_EQ(oversize.tokens[0], 9);
        SEPPIA_TEST_EQ(oversize.drafter_context.size(), std::size_t{2});
        SEPPIA_TEST_EQ(oversize.drafter_context[0], 42);
        SEPPIA_TEST_CHECK(slab.usage().slots_used == before.slots_used);
        SEPPIA_TEST_CHECK(slab.usage().used_bytes == before.used_bytes);

        seppia::test::TempDir spill_tmp("seppia_test_tier_spill");
        {
            Fingerprint fp{};
            fp.model_hash = 0x1234u;
            fp.policy_hash = 0x5678u;
            auto disk = disk::open(spill_tmp.path(), 64 * 1024, fp);
            std::vector<std::byte> payload(2048, std::byte{0x5A});
            const auto disk_id = disk->park_bytes(std::move(oversize), payload);
            SEPPIA_TEST_CHECK(disk_id.has_value());
            const auto meta = disk->meta(*disk_id);
            SEPPIA_TEST_CHECK(meta != nullptr);
            SEPPIA_TEST_EQ(meta->entry.tokens.size(), std::size_t{4});
            SEPPIA_TEST_EQ(meta->entry.tokens[3], 6);
            SEPPIA_TEST_EQ(meta->entry.drafter_context.size(), std::size_t{2});
            SEPPIA_TEST_EQ(meta->entry.drafter_context[1], 43);
            std::vector<std::byte> restored(payload.size());
            SEPPIA_TEST_CHECK(disk->restore_bytes(*disk_id, restored));
            SEPPIA_TEST_CHECK(restored == payload);
        }
    }

    {
        Slab prot_slab(1024, 256);
        const auto s1 = prot_slab.alloc(make_entry({1, 2}), 256);
        const auto s2 = prot_slab.alloc(make_entry({3, 4}), 256);
        const auto s3 = prot_slab.alloc(make_entry({5, 6}), 256);
        SEPPIA_TEST_CHECK(s1.has_value() && s2.has_value() && s3.has_value());

        std::vector<SlabEvicted> ev;
        const auto s4 = prot_slab.alloc(make_entry({7, 8}), 512, &ev, s1->id);
        SEPPIA_TEST_CHECK(s4.has_value());
        SEPPIA_TEST_CHECK(prot_slab.meta(s1->id) != nullptr);
        SEPPIA_TEST_CHECK(prot_slab.meta(s2->id) == nullptr);

        ev.clear();
        const auto sup = prot_slab.alloc(make_entry({1, 2, 3, 4}), 256, &ev, s1->id);
        SEPPIA_TEST_CHECK(sup.has_value());
        SEPPIA_TEST_CHECK(prot_slab.meta(s1->id) != nullptr);

        Slab frag_slab(1024, 256);
        const auto f1 = frag_slab.alloc(make_entry({10, 11}), 256);
        const auto f2 = frag_slab.alloc(make_entry({20, 21}), 256);
        const auto f3 = frag_slab.alloc(make_entry({30, 31}), 256);
        SEPPIA_TEST_CHECK(f1.has_value() && f2.has_value() && f3.has_value());
        ev.clear();
        const auto too_wide = frag_slab.alloc(make_entry({40, 41}), 768, &ev, f2->id);
        SEPPIA_TEST_CHECK(!too_wide.has_value());
        SEPPIA_TEST_CHECK(ev.empty());
        SEPPIA_TEST_CHECK(frag_slab.meta(f1->id) != nullptr);
        SEPPIA_TEST_CHECK(frag_slab.meta(f2->id) != nullptr);
        SEPPIA_TEST_CHECK(frag_slab.meta(f3->id) != nullptr);
    }

    const auto all_cleared = slab.clear();
    SEPPIA_TEST_CHECK(!all_cleared.empty());
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 0);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 0);

    {
        Slab tenant_slab(1024, 256);
        Entry t1 = make_entry({10, 20, 30, 40});
        t1.tenant_ns = 111;
        Entry t2 = make_entry({10, 20, 30, 40});
        t2.tenant_ns = 222;
        const auto a1 = tenant_slab.alloc(t1, 256);
        const auto a2 = tenant_slab.alloc(t2, 256);
        SEPPIA_TEST_CHECK(a1.has_value() && a2.has_value());
        const std::vector<int32_t> q{10, 20, 30, 40, 50};
        const auto m1 = tenant_slab.find_prefix(q, 2, 111);
        const auto m2 = tenant_slab.find_prefix(q, 2, 222);
        const auto m0 = tenant_slab.find_prefix(q, 2, 0);
        SEPPIA_TEST_CHECK(m1.has_value() && m1->id == a1->id);
        SEPPIA_TEST_CHECK(m2.has_value() && m2->id == a2->id);
        SEPPIA_TEST_CHECK(!m0.has_value());
    }

    test_auto_host_budget_and_retry();
    test_slab_churn_longest_prefix_and_bounds();

    {
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l1_vram"), seppia::tier::TierMask::l1_vram);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l2_ram"), seppia::tier::TierMask::l2_ram);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l3_disk"), seppia::tier::TierMask::l3_disk);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("all"), seppia::tier::TierMask::all);
        SEPPIA_TEST_CHECK(!seppia::tier::parse_tier_mask("bogus").has_value());

        seppia::test::TempDir mask_tmp("seppia_tier_mask_test");
        auto disk =
            seppia::tier::disk::open(mask_tmp.path(), std::size_t{4} << 20, seppia::tier::Fingerprint{});
        const std::vector<std::byte> payload(4096, std::byte{0x42});
        const auto id = disk->park_bytes(make_entry({1, 2, 3, 4}), payload, 0);
        SEPPIA_TEST_CHECK(id.has_value());
        disk->clear(seppia::tier::TierMask::l2_ram);
        SEPPIA_TEST_CHECK(disk->stats().disk.has_value());
        SEPPIA_TEST_EQ(disk->stats().disk->slots_used, 1);
        disk->clear(seppia::tier::TierMask::l3_disk);
        SEPPIA_TEST_EQ(disk->stats().disk->slots_used, 0);
    }

    {
        std::mutex mu;
        Slab pin_slab(1024, 256);
        std::vector<uint64_t> ids;
        for (int i = 0; i < 4; ++i) {
            const auto slot = pin_slab.alloc(make_entry({100 + i, 200 + i}), 256);
            SEPPIA_TEST_CHECK(slot.has_value());
            ids.push_back(slot->id);
        }
        {
            SlabPinGuard guard(pin_slab, ids[0]);
            SEPPIA_TEST_CHECK(static_cast<bool>(guard));
            SEPPIA_TEST_EQ(pin_slab.pin_count(ids[0]), uint32_t{1});
            SEPPIA_TEST_CHECK(!pin_slab.free(ids[0]));
            const auto cleared = pin_slab.clear();
            SEPPIA_TEST_EQ(pin_slab.usage().slots_used, 1);
            SEPPIA_TEST_CHECK(pin_slab.meta(ids[0]) != nullptr);
            SEPPIA_TEST_EQ(cleared.size(), std::size_t{3});
        }
        SEPPIA_TEST_EQ(pin_slab.pin_count(ids[0]), uint32_t{0});
        SEPPIA_TEST_CHECK(pin_slab.free(ids[0]));
        SEPPIA_TEST_EQ(pin_slab.usage().slots_used, 0);

        std::atomic<int> violations{0};
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                for (int i = 0; i < 120; ++i) {
                    if ((t & 1) == 0) {
                        uint64_t pinned_id = 0;
                        {
                            std::lock_guard lk(mu);
                            auto m = pin_slab.find_prefix(
                                std::vector<int32_t>{10 + (i % 4), 20 + (i % 4), 30}, 2);
                            if (m.has_value() && pin_slab.pin(m->id)) pinned_id = m->id;
                        }
                        if (pinned_id != 0) {
                            std::this_thread::yield();
                            std::lock_guard lk(mu);
                            if (pin_slab.meta(pinned_id) == nullptr) {
                                violations.fetch_add(1, std::memory_order_relaxed);
                            }
                            pin_slab.unpin(pinned_id);
                        }
                    } else {
                        std::lock_guard lk(mu);
                        const int k = i % 4;
                        std::vector<SlabEvicted> ev;
                        (void)pin_slab.alloc(make_entry({10 + k, 20 + k}), 256, &ev);
                        if ((i % 19) == 0) (void)pin_slab.clear();
                    }
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();
        SEPPIA_TEST_EQ(violations.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(!pin_slab.has_pinned_slots());
    }

    });
}
