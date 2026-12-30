#include "mem/admission.h"
#include "cuda/error.h"
#include "cuda/heap.h"
#include "core/bump.h"
#include "core/checked.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <limits>
#include <thread>

namespace {

using namespace seppia;
using namespace seppia::mem;

void test_geometry() {
    constexpr auto k_max = std::numeric_limits<std::size_t>::max();
    static_assert(checked::add(k_max, 0) == k_max);
    static_assert(checked::mul(k_max, 0) == 0);
    static_assert(checked::ceil_div(k_max, 2) == k_max / 2 + 1);
    static_assert(checked::align_up(17, 16) == 32);
    static_assert(checked::round_up(37, 36) == 72);
    SEPPIA_TEST_THROWS(checked::add(k_max, 1), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::add(-1, 0), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::mul(k_max, 2), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::mul(-1, 0), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::narrow<int>(k_max), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::ceil_div(0, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(checked::align_up(0, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(checked::align_up(8, 3), std::invalid_argument);
    SEPPIA_TEST_THROWS(checked::round_up(k_max, 2), std::overflow_error);

    auto cursor = Bump::measure();
    cursor.alloc(k_max, 1);
    SEPPIA_TEST_THROWS(cursor.alloc(1, 1), std::overflow_error);
    SEPPIA_TEST_THROWS(cursor.alloc(1, 2), std::overflow_error);
    SEPPIA_TEST_THROWS(cursor.alloc<int>(k_max, 1), std::overflow_error);
    SEPPIA_TEST_EQ(cursor.offset, k_max);
}

void test_account() {
    Account a{.free_bytes = 10, .floor_bytes = 20, .owned_bytes = 41, .cap_bytes = 44,
              .pending_owned_bytes = 2, .returned_bytes = 15};
    SEPPIA_TEST_EQ(a.check(5, 1).physical_shortfall_bytes, 0u);
    SEPPIA_TEST_EQ(a.check(6, 1).physical_shortfall_bytes, 1u);
    SEPPIA_TEST_EQ(a.check(5, 1).ownership_shortfall_bytes, 0u);
    SEPPIA_TEST_EQ(a.check(5, 2).ownership_shortfall_bytes, 1u);
    a.pending_bytes = 2;
    a.charged_bytes = 3;
    a.cap_bytes = 0;
    SEPPIA_TEST_EQ(a.check(1, 0).physical_shortfall_bytes, 1u);
    SEPPIA_TEST_EQ(a.check(0, 0).ownership_shortfall_bytes, 43u);
    a.cap_bytes.reset();
    SEPPIA_TEST_EQ(a.check(1, 100).ownership_shortfall_bytes, 0u);
    constexpr auto k_max = std::numeric_limits<std::size_t>::max();
    SEPPIA_TEST_THROWS((void)a.check(0, k_max), std::overflow_error);
    SEPPIA_TEST_THROWS((void)a.check(k_max, 0), std::overflow_error);
    a.returned_bytes = k_max;
    SEPPIA_TEST_THROWS((void)a.check(0, 0), std::overflow_error);
}

void test_account_cross_product() {
    constexpr int k_limit = 4;
    constexpr auto k_max = std::numeric_limits<std::size_t>::max();
    std::array<int, 9> counts{};
    const auto next = [&] {
        for (int& count : counts) {
            if (++count <= k_limit) return true;
            count = 0;
        }
        return false;
    };
    for (const std::size_t unit : {std::size_t{1}, k_max / (4 * k_limit)}) {
        const auto bytes = [unit](int n) { return static_cast<std::size_t>(n) * unit; };
        do {
            const auto [free, floor, held, pending, reserved, taken, returned, need, acquire] = counts;
            const int balance = free - floor - pending - taken + returned - need;
            const auto missing = bytes(std::max(0, -balance));
            Account account{.free_bytes = bytes(free),
                            .floor_bytes = bytes(floor),
                            .owned_bytes = bytes(held),
                            .pending_bytes = bytes(pending),
                            .pending_owned_bytes = bytes(reserved),
                            .charged_bytes = bytes(taken),
                            .returned_bytes = bytes(returned)};
            for (int cap = -1; cap <= k_limit; ++cap) {
                if (cap >= 0) account.cap_bytes = bytes(cap);
                const int excess = cap < 0 ? 0 : std::max(0, held + reserved + acquire - cap);
                const auto result = account.check(bytes(need), bytes(acquire));
                SEPPIA_TEST_EQ(result.physical_shortfall_bytes, missing);
                SEPPIA_TEST_EQ(result.ownership_shortfall_bytes, bytes(excess));
            }
        } while (next());
    }
}

void test_scopes() {
    constexpr Limit k_gpu{{ResourceKind::device, 2}, {}};
    constexpr Limit k_uma{{ResourceKind::device, 1}, {}, true, true};
    static_assert(applies(k_gpu, {ResourceKind::device, 2}));
    static_assert(applies(k_gpu, {ResourceKind::process, 2}));
    static_assert(!applies(k_gpu, {ResourceKind::process, 1}));
    static_assert(!applies(k_gpu, {ResourceKind::ram, 0}));
    static_assert(applies(k_uma, {ResourceKind::ram, 0}));
    static_assert(applies(k_uma, {ResourceKind::cgroup, 0}));
    static_assert(applies(k_uma, {ResourceKind::commit, 0}));
    static_assert(!applies(k_uma, {ResourceKind::pin, 0}));
    static_assert(!applies(k_uma, {ResourceKind::device, 2}));
}

constexpr Resource k_gpu{ResourceKind::device, 2};
constexpr Resource k_process{ResourceKind::process, 2};
constexpr Resource k_ram{ResourceKind::ram};

void test_initial_balances() {
    for (auto scope : {k_ram, k_process}) {
        for (auto field : {&Account::owned_bytes, &Account::pending_bytes,
                           &Account::pending_owned_bytes}) {
            Account device{.free_bytes = 32};
            device.*field = 16;
            std::vector<Limit> limits{{k_gpu, device, true, scope == k_ram},
                                      {scope, Account{.free_bytes = 32, .cap_bytes = 32}}};
            SEPPIA_TEST_THROWS((void)Ledger(limits), std::invalid_argument);
            limits.back().account.*field = 16;
            Ledger ledger(limits);
            auto grant = ledger.reserve(std::array{Amount{k_gpu, 16}});
            grant.commit([] {});
            ledger.verify();
            grant.release([] {});
        }
    }
}

void test_overlap() {
    static int discovered = 0;
    discovered = 0;
    Ledger ledger({{k_ram, Account{.free_bytes = 40}}}, [](Resource id) {
        ++discovered;
        return Limit{id, Account{.free_bytes = 32}, true, true};
    });
    const CeilingScope first(ledger, {{k_gpu, 4, 20}});
    const auto twenty = std::array{Amount{k_gpu, 20}};
    auto retained = ledger.reserve(twenty);
    retained.commit([] {});
    {
        const CeilingScope second(ledger, {{k_gpu, 0, 19}});
        SEPPIA_TEST_THROWS(ledger.verify(), Exhausted);
        SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.floor_bytes, 4u);
        retained.release([] {});
        SEPPIA_TEST_THROWS((void)ledger.reserve(twenty), Exhausted);
    }
    auto pending = ledger.reserve(twenty);
    {
        const CeilingScope second(ledger, {{k_gpu, 13, 30}});
        ledger.refresh([](const Limit&) { return Reading{.free_bytes = 32}; });
        SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.floor_bytes, 13u);
        SEPPIA_TEST_THROWS(pending.commit([] {}), Exhausted);
    }
    ledger.verify();
    SEPPIA_TEST_EQ(discovered, 1);
    SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.cap_bytes.value(), 20u);
    SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.pending_bytes, 0u);
}

void test_scoped_refresh() {
    constexpr Resource k_pin{ResourceKind::pin};
    Ledger ledger({{k_gpu, Account{.free_bytes = 40, .floor_bytes = 2, .cap_bytes = 31}},
                   {k_ram, Account{.free_bytes = 60, .floor_bytes = 3, .cap_bytes = 42}},
                   {k_pin, Account{.free_bytes = 16, .cap_bytes = 16}}});
    SEPPIA_TEST_CHECK(!ledger.probe(k_process));
    auto active = ledger.reserve(std::array{Amount{k_gpu, 12}, Amount{k_ram, 11}});
    active.commit([] {});
    auto pending = ledger.reserve(std::array{Amount{k_ram, 5}});
    {
        const CeilingScope budget(ledger, {{k_gpu, 4, 28}, {k_ram, 7, 36}, {k_pin, 0, 4}});
        int samples = 0;
        const auto probe = [&](const Limit& limit) {
            ++samples;
            if (limit.resource == k_pin) return Reading{.free_bytes = 8, .cap_bytes = 8};
            SEPPIA_TEST_EQ(limit.resource, k_ram);
            return Reading{.free_bytes = 49};
        };
        ledger.refresh(probe, false, std::array{k_ram, k_pin});
        SEPPIA_TEST_EQ(samples, 2);
        SEPPIA_TEST_EQ(ledger.probe(k_gpu)->account.charged_bytes, 12u);
        SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.charged_bytes, 0u);
        SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.pending_owned_bytes, 5u);
        SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.floor_bytes, 7u);
        SEPPIA_TEST_EQ(ledger.probe(k_pin)->account.cap_bytes.value(), 4u);
        SEPPIA_TEST_THROWS(ledger.refresh(probe, false, std::array{k_process}), std::invalid_argument);
    }
    SEPPIA_TEST_EQ(ledger.probe(k_gpu)->account.floor_bytes, 2u);
    SEPPIA_TEST_EQ(ledger.probe(k_gpu)->account.cap_bytes.value(), 31u);
    SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.floor_bytes, 3u);
    SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.cap_bytes.value(), 42u);
    SEPPIA_TEST_EQ(ledger.probe(k_pin)->account.cap_bytes.value(), 8u);
    pending.commit([] {});
    pending.release([] {});
    active.release([] {});
    ledger.verify();
}

void test_grant_lifetime() {
    const std::vector<Limit> limits{{k_gpu, Account{.free_bytes = 16}}};
    const std::array demand{Amount{k_gpu, 8}};
    std::optional<Ledger> slot;
    auto& first = slot.emplace(limits);
    auto stale = first.reserve(demand);
    auto retained = first.reserve(demand);
    retained.commit([] {});
    auto& second = slot.emplace(limits);
    auto fresh = second.reserve(demand);
    bool called = false;
    SEPPIA_TEST_THROWS(stale.commit([&] { called = true; }), std::logic_error);
    SEPPIA_TEST_CHECK(!called);
    retained.release([&] { called = true; });
    SEPPIA_TEST_CHECK(called);
    SEPPIA_TEST_EQ(second.snapshot().limits[0].account.pending_bytes, 8u);
    SEPPIA_TEST_EQ(second.snapshot().limits[0].account.owned_bytes, 0u);
    fresh.commit([] {});
    fresh.release([] {});
    SEPPIA_TEST_EQ(second.snapshot().limits[0].account.pending_bytes, 0u);
    SEPPIA_TEST_EQ(second.snapshot().limits[0].account.owned_bytes, 0u);
}

void test_transactions() {
    Ledger ledger({{k_gpu, Account{.free_bytes = 40, .owned_bytes = 4, .cap_bytes = 20}, true, true},
                   {k_ram, Account{.free_bytes = 30, .owned_bytes = 4}}});
    const std::array valid{Amount{k_gpu, 12}, Amount{k_ram, 18}};
    const std::array over{Amount{k_gpu, 12}, Amount{k_ram, 19}};
    const std::array empty{Amount{k_gpu, 0}};
    SEPPIA_TEST_THROWS((void)ledger.reserve(over), Exhausted);
    SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.pending_bytes, 0u);
    {
        auto canceled = ledger.reserve(valid);
        SEPPIA_TEST_THROWS((void)ledger.reserve(valid), Exhausted);
        auto moved = std::move(canceled);
        SEPPIA_TEST_THROWS(canceled.commit([] {}), std::logic_error);
        SEPPIA_TEST_THROWS(moved.commit([] { throw std::runtime_error("acquire"); }), std::runtime_error);
        SEPPIA_TEST_THROWS(moved.commit([] {}), std::logic_error);
    }
    {
        bool acquired = false;
        auto partial = ledger.reserve(valid);
        SEPPIA_TEST_THROWS(partial.commit([&] {
            acquired = true;
            throw std::runtime_error("access");
        }, [&] {
            SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.pending_bytes, 12u);
            acquired = false;
        }), std::runtime_error);
        SEPPIA_TEST_CHECK(!acquired);
        SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.pending_bytes, 0u);
        auto abandoned = Ledger(ledger.snapshot().limits);
        auto uncertain = abandoned.reserve(valid);
        SEPPIA_TEST_THROWS(uncertain.commit([] { throw std::runtime_error("map"); },
                                        [] { throw std::logic_error("unmap"); }), std::logic_error);
        SEPPIA_TEST_CHECK(!abandoned.snapshot().healthy);
        SEPPIA_TEST_EQ(abandoned.snapshot().limits[0].account.pending_bytes, 12u);
    }
    auto grant = ledger.reserve(valid);
    ledger.refresh([](const Limit&) { return Reading{.free_bytes = 30}; }, true);
    bool invoked = false;
    SEPPIA_TEST_THROWS(grant.commit([&] { invoked = true; }), std::logic_error);
    SEPPIA_TEST_CHECK(!invoked);
    grant = ledger.reserve(valid);
    grant.commit([] {});
    SEPPIA_TEST_THROWS(grant.commit([] {}), std::logic_error);
    auto charged = ledger.snapshot();
    SEPPIA_TEST_EQ(charged.limits[0].account.owned_bytes, 16u);
    SEPPIA_TEST_EQ(charged.limits[1].account.charged_bytes, 30u);
    SEPPIA_TEST_EQ(charged.limits[1].account.pending_owned_bytes, 0u);
    {
        const CeilingScope floor_budget(ledger, {{k_gpu, 1, {}}});
        ledger.refresh([](const Limit&) { return Reading{.free_bytes = 0}; });
        SEPPIA_TEST_THROWS((void)ledger.reserve(empty), Exhausted);
        grant.release([] {});
        SEPPIA_TEST_THROWS(grant.release([] {}), std::logic_error);
        (void)ledger.reserve(empty);
    }
    auto retained = ledger.reserve(std::array{Amount{k_gpu, 1}});
    retained.commit([] {});
    SEPPIA_TEST_THROWS(retained.release([] { throw std::runtime_error("fence lost"); }),
                       std::runtime_error);
    SEPPIA_TEST_CHECK(!ledger.snapshot().healthy);
    SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.owned_bytes, 5u);
    SEPPIA_TEST_THROWS(ledger.verify(), std::runtime_error);
    SEPPIA_TEST_THROWS((void)ledger.reserve(empty), std::runtime_error);
}

template <class FenceFn, class ProbeFn, class OpFn>
void run_scoped_op(Ledger& ledger, FenceFn&& fence, ProbeFn&& probe, OpFn&& op,
                   std::optional<Resource> target = std::nullopt, bool is_release = false) {
    auto scope = ledger.lock_scope(target);
    fence();
    scope.sample(probe, false);
    if (!is_release) scope.verify();
    std::exception_ptr op_err;
    try {
        op();
    } catch (...) {
        op_err = std::current_exception();
    }
    try {
        fence();
        scope.sample(probe, false);
    } catch (...) {
        scope.poison();
        if (op_err) std::rethrow_exception(op_err);
        throw;
    }
    if (op_err) {
        if (is_release) scope.poison();
        std::rethrow_exception(op_err);
    }
    if (!is_release) scope.verify();
}

void test_opaque_charge_attribution() {
    for (const int external : {-32, 0, 32}) {
        Ledger ledger({{k_gpu, Account{.free_bytes = 128, .owned_bytes = 48, .cap_bytes = 64}},
                       {k_process, Account{.free_bytes = 16, .owned_bytes = 48, .cap_bytes = 64,
                                           .observed_used_bytes = 48}}});
        int fences = 0;
        bool called = false;
        const auto probe = [&](const Limit& limit) -> std::optional<Reading> {
            if (limit.resource == k_gpu) {
                return Reading{.free_bytes = std::size_t(128 + (called ? external : 0))};
            }
            const std::size_t used = called ? 80u : 48u;
            return Reading{.free_bytes = used < 64u ? 64u - used : 0u, .used_bytes = used};
        };
        try {
            run_scoped_op(ledger, [&] { ++fences; }, probe, [&] {
                SEPPIA_TEST_EQ(fences, 1);
                SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.owned_bytes, 48u);
                called = true;
            });
            SEPPIA_TEST_CHECK(false);
        } catch (const Exhausted& e) {
            SEPPIA_TEST_EQ(e.resource, k_process);
            SEPPIA_TEST_EQ(e.shortfall_bytes.value(), 16u);
        }
        SEPPIA_TEST_EQ(fences, 2);
        SEPPIA_TEST_CHECK(called);
        SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.owned_bytes, 48u);
        SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.floor_bytes, 0u);
        called = false;
        const auto missing = [](const Limit&) -> std::optional<Reading> { return {}; };
        SEPPIA_TEST_THROWS(run_scoped_op(ledger, [] {}, missing, [&] { called = true; }), std::runtime_error);
        SEPPIA_TEST_CHECK(!called);
        struct LaunchError {};
        SEPPIA_TEST_THROWS(run_scoped_op(ledger, [&] { ++fences; }, probe, [&] {
            called = true;
            throw LaunchError{};
        }), LaunchError);
        SEPPIA_TEST_EQ(fences, 4);
        SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.floor_bytes, 0u);
        SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.observed_used_bytes, 80u);
    }
}

void test_opaque_recovery() {
    Ledger ledger({{k_ram, Account{.free_bytes = 64}}}, [](Resource device) {
        return Limit{device, Account{.free_bytes = 32, .floor_bytes = 16}};
    });
    auto pending = ledger.reserve(std::array{Amount{k_ram, 12}});
    int fences = 0;
    std::size_t free_bytes = 32;
    const auto fence = [&] { ++fences; };
    const auto probe = [&](const Limit& limit) {
        if (limit.resource == k_gpu) return Reading{.free_bytes = free_bytes};
        return Reading{.free_bytes = 64};
    };
    SEPPIA_TEST_THROWS(run_scoped_op(ledger, fence, probe, [&] {
        SEPPIA_TEST_EQ(fences, 1);
        free_bytes = 15;
    }, k_gpu), Exhausted);
    SEPPIA_TEST_EQ(fences, 2);
    SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.free_bytes, 15u);
    SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.floor_bytes, 16u);
    run_scoped_op(ledger, fence, probe, [&] {
        SEPPIA_TEST_EQ(fences, 3);
        SEPPIA_TEST_EQ(ledger.snapshot().limits[0].account.pending_bytes, 12u);
        free_bytes = 24;
    }, std::nullopt, true);
    SEPPIA_TEST_EQ(fences, 4);
    ledger.verify();
    const auto recovered = ledger.snapshot();
    SEPPIA_TEST_EQ(recovered.limits[1].account.free_bytes, 24u);
    SEPPIA_TEST_EQ(recovered.limits[1].account.returned_bytes, 0u);
    SEPPIA_TEST_EQ(recovered.limits[1].account.owned_bytes, 0u);
    SEPPIA_TEST_EQ(recovered.limits[0].account.pending_bytes, 12u);
    struct ReleaseError {};
    SEPPIA_TEST_THROWS(run_scoped_op(ledger, fence, probe, [&] {
        free_bytes = 20;
        throw ReleaseError{};
    }, std::nullopt, true), ReleaseError);
    SEPPIA_TEST_EQ(fences, 6);
    SEPPIA_TEST_EQ(ledger.snapshot().limits[1].account.free_bytes, 20u);
    SEPPIA_TEST_CHECK(!ledger.snapshot().healthy);
    SEPPIA_TEST_THROWS(ledger.verify(), std::runtime_error);
}

void test_ledger_multidevice_and_reentrancy() {
    constexpr Resource k_gpu0{ResourceKind::device, 0};
    constexpr Resource k_gpu1{ResourceKind::device, 1};
    constexpr Resource k_pin{ResourceKind::pin, 0};
    Ledger ledger({
        {k_gpu0, Account{.free_bytes = 1024, .floor_bytes = 64}},
        {k_gpu1, Account{.free_bytes = 1024, .floor_bytes = 64}},
        {k_pin, Account{.free_bytes = 512, .floor_bytes = 32}},
    });

    std::atomic<std::size_t> gpu0_free{1024};
    std::atomic<std::size_t> gpu1_free{1024};
    const auto probe = [&](const Limit& limit) -> std::optional<Reading> {
        if (limit.resource == k_gpu0) return Reading{.free_bytes = gpu0_free.load()};
        if (limit.resource == k_gpu1) return Reading{.free_bytes = gpu1_free.load()};
        return Reading{.free_bytes = 512};
    };

    std::barrier sync_point(2);
    std::exception_ptr err0;
    std::exception_ptr err1;
    std::thread t0([&] {
        try {
            run_scoped_op(ledger, [] {}, probe, [&] {
                sync_point.arrive_and_wait();
                const auto snap = ledger.snapshot();
                SEPPIA_TEST_EQ(snap.limits.size(), 3u);
                auto pin_grant = ledger.reserve(std::array{Amount{k_pin, 64}});
                pin_grant.commit([&] {
                    const auto cur = ledger.probe(k_gpu1);
                    SEPPIA_TEST_CHECK(cur.has_value());
                });
                pin_grant.release([] {});
                gpu0_free.store(900);
            }, k_gpu0);
        } catch (...) {
            err0 = std::current_exception();
        }
    });
    std::thread t1([&] {
        try {
            run_scoped_op(ledger, [] {}, probe, [&] {
                sync_point.arrive_and_wait();
                auto g1 = ledger.reserve(std::array{Amount{k_pin, 32}});
                g1.commit([&] { SEPPIA_TEST_CHECK(ledger.probe(k_gpu0).has_value()); });
                g1.release([&] { SEPPIA_TEST_CHECK(ledger.probe(k_pin).has_value()); });
                gpu1_free.store(800);
            }, k_gpu1);
        } catch (...) {
            err1 = std::current_exception();
        }
    });
    t0.join();
    t1.join();
    if (err0) std::rethrow_exception(err0);
    if (err1) std::rethrow_exception(err1);
    ledger.verify();
    SEPPIA_TEST_EQ(ledger.probe(k_gpu0)->account.free_bytes, 900u);
    SEPPIA_TEST_EQ(ledger.probe(k_gpu1)->account.free_bytes, 800u);
    SEPPIA_TEST_EQ(ledger.probe(k_pin)->account.owned_bytes, 0u);
}

void test_vmm_grow_step_wddm_cap() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_2m = 2 * k_mib;
    constexpr std::size_t k_4m = 4 * k_mib;
    constexpr std::size_t k_16m = 16 * k_mib;
    constexpr std::size_t k_64m = 64 * k_mib;

    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(0, k_16m, k_2m, false), 0u);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_16m, 0, true), 0u);

    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, 0, k_2m, false), k_2m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_16m, k_2m, false), k_16m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_64m, k_2m, false), k_64m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_16m, k_64m, k_2m, false), k_16m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, 3 * k_mib, k_2m, false), k_4m);

    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, 0, k_2m, true), k_2m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_16m, k_2m, true), k_2m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_64m, k_2m, true), k_2m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_16m, k_4m, true), k_4m);

    const std::size_t huge = std::numeric_limits<std::size_t>::max();
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(huge, huge, k_2m, true), k_2m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(huge, huge, k_2m, false), huge);
}

void test_scoped_verify_and_opaque_isolation() {
    constexpr Resource k_gpu0{ResourceKind::device, 0};
    constexpr Resource k_ram_res{ResourceKind::ram};
    Ledger ledger({
        {k_gpu0, Account{.free_bytes = 1024, .floor_bytes = 64}},
        {k_ram_res, Account{.free_bytes = 16, .floor_bytes = 64}},
    });
    SEPPIA_TEST_THROWS(ledger.verify(), Exhausted);
    ledger.verify(std::array{k_gpu0});

    std::size_t gpu_free = 1024;
    const auto probe = [&](const Limit& limit) -> std::optional<Reading> {
        if (limit.resource == k_gpu0) return Reading{.free_bytes = gpu_free};
        return Reading{.free_bytes = 16};
    };
    run_scoped_op(ledger, [] {}, probe, [&] { gpu_free = 512; }, k_gpu0);
    SEPPIA_TEST_EQ(ledger.probe(k_gpu0)->account.free_bytes, 512u);

    try {
        run_scoped_op(ledger, [] {}, probe, [&] {
            gpu_free = 32;
            throw Exhausted(k_gpu0, "gpu0 oom", 32, 100);
        }, k_gpu0);
        SEPPIA_TEST_CHECK(false);
    } catch (const Exhausted& e) {
        SEPPIA_TEST_EQ(e.resource, k_gpu0);
    }
}

void test_sample_preserves_budget_cap() {
    constexpr Resource k_gpu0{ResourceKind::device, 0};
    Ledger ledger({{k_gpu0, Account{.free_bytes = 256, .cap_bytes = 256}}});
    const CeilingScope budget(ledger, {{k_gpu0, 0, 64}});
    std::optional<std::size_t> seen_cap;
    ledger.refresh([&](const Limit& copy) {
        seen_cap = copy.account.cap_bytes;
        return Reading{.free_bytes = 200};
    });
    SEPPIA_TEST_CHECK(seen_cap.has_value());
    SEPPIA_TEST_EQ(*seen_cap, 64u);
    SEPPIA_TEST_EQ(ledger.probe(k_gpu0)->account.cap_bytes.value(), 64u);
}

void test_per_op_floor_no_cross_thread_contamination() {
    constexpr Resource k_ram_res{ResourceKind::ram};
    Ledger ledger({{k_ram_res, Account{.free_bytes = 1024, .floor_bytes = 64}}});

    {
        const CeilingScope budget(ledger, {{k_ram_res, 256, {}}});
        SEPPIA_TEST_THROWS((void)ledger.reserve(std::array{Amount{k_ram_res, 800, 128}}),
                           Exhausted);
        auto ok = ledger.reserve(std::array{Amount{k_ram_res, 700, 128}});
        ok.commit([] {});
        ok.release([] {});
    }

    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> low_floor_failures{0};
    std::atomic<int> high_floor_passes{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 64; ++i) {
                    if (t % 2 == 0) {
                        try {
                            auto g = ledger.reserve(std::array{Amount{k_ram_res, 16, 1024}});
                            high_floor_passes.fetch_add(1, std::memory_order_relaxed);
                            g.commit([] {});
                            g.release([] {});
                        } catch (const Exhausted&) {
                        }
                    } else {
                        try {
                            auto g = ledger.reserve(std::array{Amount{k_ram_res, 16, 0}});
                            g.commit([] {});
                            g.release([] {});
                        } catch (...) {
                            low_floor_failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            } catch (...) {
                low_floor_failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    SEPPIA_TEST_EQ(high_floor_passes.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(low_floor_failures.load(std::memory_order_acquire), 0);
    ledger.verify();
}

void test_gate_rejects_shared_to_exclusive_upgrade() {
    constexpr Resource k_gpu0{ResourceKind::device, 0};
    Ledger ledger({{k_gpu0, Account{.free_bytes = 1024}}});
    auto grant = ledger.reserve(std::array{Amount{k_gpu0, 64}});
    bool rejected = false;
    SEPPIA_TEST_THROWS(grant.commit([&] {
        try {
            ledger.refresh([](const Limit&) { return Reading{.free_bytes = 1024}; }, false,
                           std::array{k_gpu0});
        } catch (const std::logic_error& e) {
            rejected = std::string_view(e.what()).find("cannot upgrade shared ledger gate") !=
                       std::string_view::npos;
            throw;
        }
    }), std::logic_error);
    SEPPIA_TEST_CHECK(rejected);
    ledger.verify();
}

void test_exhausted_normalizes_zero_shortfall_and_is_ownership() {
    constexpr Resource k_gpu0{ResourceKind::device, 0};
    const Exhausted zero_sf(k_gpu0, "op", std::size_t{0}, 100, true);
    SEPPIA_TEST_CHECK(!zero_sf.shortfall_bytes.has_value());
    SEPPIA_TEST_CHECK(zero_sf.is_ownership);

    const Exhausted nonzero_sf(k_gpu0, "op", std::size_t{12}, 100, false);
    SEPPIA_TEST_EQ(nonzero_sf.shortfall_bytes.value(), 12u);
    SEPPIA_TEST_CHECK(!nonzero_sf.is_ownership);

    Ledger cap_ledger({{k_gpu0, Account{.free_bytes = 1024, .cap_bytes = 64}}});
    try {
        (void)cap_ledger.reserve(std::array{Amount{k_gpu0, 128}});
        SEPPIA_TEST_CHECK(false);
    } catch (const Exhausted& e) {
        SEPPIA_TEST_CHECK(e.is_ownership);
        SEPPIA_TEST_EQ(e.shortfall_bytes.value(), 64u);
    }

    Ledger phys_ledger({{k_gpu0, Account{.free_bytes = 64, .cap_bytes = 1024}}});
    try {
        (void)phys_ledger.reserve(std::array{Amount{k_gpu0, 128}});
        SEPPIA_TEST_CHECK(false);
    } catch (const Exhausted& e) {
        SEPPIA_TEST_CHECK(!e.is_ownership);
        SEPPIA_TEST_EQ(e.shortfall_bytes.value(), 64u);
    }
}

void test_observe_device_reading_wddm_wsl2_uma_and_linux() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;

    const auto wddm_spill = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 6 * k_gib,
        .nvml_free_bytes = 6 * k_gib,
        .total_bytes = 24 * k_gib,
        .owned_bytes = 20 * k_gib,
        .nvml_process_usage_bytes = 25 * k_gib + 30 * k_mib,
        .is_wddm = true,
    });
    SEPPIA_TEST_EQ(wddm_spill.free_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(wddm_spill.cap_bytes.value(), 24 * k_gib);
    SEPPIA_TEST_EQ(wddm_spill.used_bytes, 25 * k_gib + 30 * k_mib);

    const auto wddm_7g_lag = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 2 * k_gib,
        .nvml_free_bytes = 9 * k_gib,
        .total_bytes = 24 * k_gib,
        .owned_bytes = 14 * k_gib,
        .nvml_process_usage_bytes = 14 * k_gib + 256 * k_mib,
        .external_baseline_used_bytes = 768 * k_mib,
        .is_wddm = true,
        .is_unified_memory = false,
    });
    SEPPIA_TEST_EQ(wddm_7g_lag.free_bytes, 9 * k_gib);
    SEPPIA_TEST_EQ(wddm_7g_lag.cap_bytes.value(), 24 * k_gib);
    SEPPIA_TEST_EQ(wddm_7g_lag.accounted_used_bytes.value(), 14 * k_gib + 256 * k_mib);

    const auto wddm_7g_lag_cap_bound = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 2 * k_gib,
        .nvml_free_bytes = 9 * k_gib,
        .total_bytes = 24 * k_gib,
        .owned_bytes = 14 * k_gib,
        .nvml_process_usage_bytes = 18 * k_gib,
        .is_wddm = true,
        .is_unified_memory = false,
    });
    SEPPIA_TEST_EQ(wddm_7g_lag_cap_bound.free_bytes, 6 * k_gib);

    const auto linux_keeps_min = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 2 * k_gib,
        .nvml_free_bytes = 9 * k_gib,
        .total_bytes = 24 * k_gib,
        .owned_bytes = 14 * k_gib,
        .nvml_process_usage_bytes = 14 * k_gib,
        .is_wddm = false,
        .is_unified_memory = false,
    });
    SEPPIA_TEST_EQ(linux_keeps_min.free_bytes, 2 * k_gib);

    const auto uma_keeps_min = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 20 * k_gib,
        .nvml_free_bytes = 27 * k_gib,
        .total_bytes = 128 * k_gib,
        .owned_bytes = 16 * k_gib,
        .is_wddm = true,
        .is_unified_memory = true,
        .host_total_ram_bytes = 64 * k_gib,
    });
    SEPPIA_TEST_EQ(uma_keeps_min.free_bytes, 20 * k_gib);

    const auto peer_isolated = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 12 * k_gib,
        .total_bytes = 24 * k_gib,
        .owned_bytes = 2 * k_gib,
        .nvml_process_usage_bytes = 2 * k_gib + 200 * k_mib,
    });
    SEPPIA_TEST_EQ(peer_isolated.free_bytes, 12 * k_gib);
    SEPPIA_TEST_EQ(peer_isolated.used_bytes, 2 * k_gib + 200 * k_mib);

    const auto pool_accounted = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 22 * k_gib,
        .total_bytes = 24 * k_gib,
        .owned_bytes = 2 * k_gib,
        .nvml_process_usage_bytes = std::nullopt,
        .graph_pool_reserved_bytes = 1 * k_gib,
        .default_mempool_reserved_bytes = 512 * k_mib,
    });
    SEPPIA_TEST_EQ(pool_accounted.used_bytes, 3 * k_gib + 512 * k_mib);
    SEPPIA_TEST_EQ(pool_accounted.free_bytes, 22 * k_gib);

    const auto moe_16gb_issue_687 = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 10 * k_gib,
        .total_bytes = 16 * k_gib,
        .owned_bytes = 4 * k_gib,
        .nvml_process_usage_bytes = std::nullopt,
        .graph_pool_reserved_bytes = 1536 * k_mib,
        .default_mempool_reserved_bytes = 512 * k_mib,
    });
    SEPPIA_TEST_EQ(moe_16gb_issue_687.used_bytes, 6 * k_gib);
    SEPPIA_TEST_EQ(moe_16gb_issue_687.free_bytes, 10 * k_gib);

    const auto pidns_delta = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 78 * k_gib,
        .total_bytes = 96 * k_gib,
        .owned_bytes = 15 * k_gib,
        .nvml_process_usage_bytes = std::nullopt,
        .external_baseline_used_bytes = 1 * k_gib,
        .graph_pool_reserved_bytes = 0,
        .default_mempool_reserved_bytes = 0,
    });
    SEPPIA_TEST_EQ(pidns_delta.used_bytes, 17 * k_gib);
    SEPPIA_TEST_EQ(pidns_delta.free_bytes, 78 * k_gib);

    const auto pre_ctx_baseline = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 96 * k_gib - (16 * k_gib + 641 * k_mib),
        .total_bytes = 96 * k_gib,
        .owned_bytes = 16 * k_gib,
        .nvml_process_usage_bytes = std::nullopt,
        .external_baseline_used_bytes = 1 * k_mib,
        .graph_pool_reserved_bytes = 0,
        .default_mempool_reserved_bytes = 0,
    });
    SEPPIA_TEST_EQ(pre_ctx_baseline.used_bytes, 16 * k_gib + 640 * k_mib);
    SEPPIA_TEST_EQ(pre_ctx_baseline.accounted_used_bytes.value(), 16 * k_gib + 640 * k_mib);

    const auto uma = observe_device_reading(DeviceObservationInput{
        .cuda_free_bytes = 80 * k_gib,
        .total_bytes = 128 * k_gib,
        .owned_bytes = 16 * k_gib,
        .is_unified_memory = true,
        .host_total_ram_bytes = 64 * k_gib,
    });
    SEPPIA_TEST_EQ(uma.cap_bytes.value(), 64 * k_gib);
    SEPPIA_TEST_EQ(uma.free_bytes, 48 * k_gib);

    const os::HostMemInfo mem{64 * k_gib, 32 * k_gib, 28 * k_gib, 0};
    SEPPIA_TEST_EQ(available_ram_above_floor(nullptr, mem, 4 * k_gib), 24 * k_gib);
    Ledger host_ledger({
        {Resource{ResourceKind::ram}, Account{.free_bytes = 20 * k_gib, .floor_bytes = 2 * k_gib}},
        {Resource{ResourceKind::commit}, Account{.free_bytes = 18 * k_gib}},
    });
    SEPPIA_TEST_EQ(available_ram_above_floor(&host_ledger, mem, 4 * k_gib), 14 * k_gib);
}

void test_launch_timeout_pin_status_and_vmm_classifiers() {
    SEPPIA_TEST_CHECK(cuda::is_fatal_cuda_error_code(702));
    SEPPIA_TEST_CHECK(cuda::is_fatal_cuda_error_code(700));
    for (int fatal : {3, 4, 35, 127, 803, 805, 806, 807, 808, 809, 810}) {
        SEPPIA_TEST_CHECK(cuda::is_fatal_cuda_error_code(fatal));
    }
    SEPPIA_TEST_CHECK(!cuda::is_fatal_cuda_error_code(2));
    SEPPIA_TEST_CHECK(!cuda::is_fatal_cuda_error_code(0));

    SEPPIA_TEST_EQ(cuda::classify_pin_status(0), cuda::PinStatus::ok);
    SEPPIA_TEST_EQ(cuda::classify_pin_status(2), cuda::PinStatus::exhausted);
    SEPPIA_TEST_EQ(cuda::classify_pin_status(304), cuda::PinStatus::error);
    SEPPIA_TEST_EQ(cuda::classify_pin_status(304, true), cuda::PinStatus::exhausted);
    SEPPIA_TEST_EQ(cuda::classify_pin_status(801), cuda::PinStatus::unavailable);
    SEPPIA_TEST_EQ(cuda::classify_pin_status(100), cuda::PinStatus::unavailable);
    SEPPIA_TEST_EQ(cuda::classify_pin_status(35), cuda::PinStatus::unavailable);
    SEPPIA_TEST_EQ(cuda::classify_pin_status(700), cuda::PinStatus::error);

    SEPPIA_TEST_EQ(cuda::classify_vmm_error(0), cuda::VmmErrorKind::ok);
    SEPPIA_TEST_EQ(cuda::classify_vmm_error(2), cuda::VmmErrorKind::exhausted);
    SEPPIA_TEST_EQ(cuda::classify_vmm_error(304), cuda::VmmErrorKind::error);
    SEPPIA_TEST_EQ(cuda::classify_vmm_error(304, true), cuda::VmmErrorKind::exhausted);
    SEPPIA_TEST_EQ(cuda::classify_vmm_error(801), cuda::VmmErrorKind::unsupported);
    SEPPIA_TEST_EQ(cuda::classify_vmm_error(700), cuda::VmmErrorKind::error);

    SEPPIA_TEST_CHECK(cuda::nvml_available_status(0));
    for (int soft : {1, 2, 3, 4, 6, 9, 15, 16, 999}) {
        SEPPIA_TEST_CHECK(!cuda::nvml_available_status(soft));
    }
}

void test_vmm_wddm_step_alignment() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    const std::size_t k_2m = 2 * k_mib;
    const std::size_t k_3m = 3 * k_mib;
    const std::size_t k_64m = 64 * k_mib;

    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_64m, k_2m, true, true), 2 * k_mib);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_64m, k_2m, true, false), 32 * k_mib);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_64m, k_3m, true, false), 30 * k_mib);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_64m, k_3m, true, true), k_3m);
    SEPPIA_TEST_EQ(cuda::choose_vmm_grow_step_bytes(k_64m, k_64m, k_3m, true, false) % k_3m, 0u);
}

}  // namespace

int main() {
    return seppia::test::run("core_admission", [] {
        test_geometry();
        test_account();
        test_account_cross_product();
        test_scopes();
        test_initial_balances();
        test_overlap();
        test_scoped_refresh();
        test_grant_lifetime();
        test_transactions();
        test_opaque_charge_attribution();
        test_opaque_recovery();
        test_ledger_multidevice_and_reentrancy();
        test_vmm_grow_step_wddm_cap();
        test_scoped_verify_and_opaque_isolation();
        test_sample_preserves_budget_cap();
        test_per_op_floor_no_cross_thread_contamination();
        test_gate_rejects_shared_to_exclusive_upgrade();
        test_exhausted_normalizes_zero_shortfall_and_is_ownership();
        test_observe_device_reading_wddm_wsl2_uma_and_linux();
        test_launch_timeout_pin_status_and_vmm_classifiers();
        test_vmm_wddm_step_alignment();
    });
}
