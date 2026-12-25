#include "seppia/memory_plan.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>

namespace {

using namespace seppia::gpu;
using seppia::admission::Account;

constexpr Resource k_device{ResourceKind::device, 3};
constexpr Resource k_ram{ResourceKind::ram};
constexpr Resource k_pin{ResourceKind::pin};

void test_chronology() {
    Snapshot snapshot{{{k_device, Account{.free_bytes = 10, .floor_bytes = 20, .owned_bytes = 15}}}};
    std::array costs{
        PhaseCost{Phase::release, 1, k_device, 0, 15},
        PhaseCost{Phase::prepare, 2, k_device, 5},
    };
    const auto fit = plan_memory(snapshot, costs);
    SEPPIA_TEST_CHECK(fit);
    const auto& account = fit.projection.limits.front().account;
    SEPPIA_TEST_EQ(account.owned_bytes, 5u);
    SEPPIA_TEST_EQ(account.returned_bytes, 15u);
    SEPPIA_TEST_EQ(account.charged_bytes, 5u);
    SEPPIA_TEST_EQ(snapshot.limits.front().account.owned_bytes, 15u);
    costs[1].acquire_bytes = 6;
    auto failed = plan_memory(snapshot, costs);
    SEPPIA_TEST_EQ(failed.status, FitStatus::exhausted);
    SEPPIA_TEST_EQ(failed.step, 2u);
    SEPPIA_TEST_EQ(failed.shortfall_bytes, 1u);
    SEPPIA_TEST_CHECK(failed.projection.limits.empty());
    costs[0].return_bytes = 4;
    SEPPIA_TEST_CHECK(plan_memory(snapshot, std::span(costs).first(1)));
    costs[1].acquire_bytes = 0;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).shortfall_bytes, 6u);
    costs[0].return_bytes = 0;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).shortfall_bytes, 10u);
    costs[0].return_bytes = 16;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::invalid);
}

void test_ownership() {
    static_assert(!std::is_constructible_v<PhaseCost, Phase, uint64_t, Resource, std::size_t,
                                           std::size_t, std::size_t>);
    const Snapshot no_cap{{{k_device, Account{.free_bytes = 1, .cap_bytes = 0}}}};
    std::array cost{PhaseCost{Phase::prepare, 1, k_device, 1}};
    const auto denied = plan_memory(no_cap, cost);
    SEPPIA_TEST_EQ(denied.status, FitStatus::exhausted);
    SEPPIA_TEST_CHECK(denied.is_ownership);
    const Snapshot empty{{{k_device, Account{.free_bytes = 0, .cap_bytes = 16}}}};
    const std::array unsupported{PhaseCost{Phase::prepare, 1, k_device},
                                 PhaseCost{Phase::release, 2, k_device, 0, 16},
                                 PhaseCost{Phase::fill, 3, k_device, 16}};
    const auto invalid = plan_memory(empty, unsupported);
    SEPPIA_TEST_EQ(invalid.status, FitStatus::invalid);
    SEPPIA_TEST_EQ(invalid.step, 2u);
    const Snapshot retained{{{k_device, Account{.free_bytes = 0, .owned_bytes = 16}}}};
    SEPPIA_TEST_EQ(plan_memory(retained, cost).shortfall_bytes, 1u);
    cost[0].acquire_bytes = 0;
    SEPPIA_TEST_CHECK(plan_memory(retained, cost));
}

void test_scope() {
    constexpr Resource k_process{ResourceKind::process, 3};
    constexpr Resource k_other{ResourceKind::device, 4};
    Snapshot snapshot{{
        {k_device, Account{.free_bytes = 96, .owned_bytes = 48, .cap_bytes = 64}},
        {k_process, Account{.free_bytes = 96, .owned_bytes = 80, .cap_bytes = 64}},
        {k_other, Account{.free_bytes = 80}},
    }};
    std::array costs{PhaseCost{Phase::prepare, 24, k_device}};
    const auto denied = plan_memory(snapshot, costs);
    SEPPIA_TEST_EQ(denied.status, FitStatus::exhausted);
    SEPPIA_TEST_EQ(denied.resource, k_process);
    SEPPIA_TEST_EQ(denied.shortfall_bytes, 16u);
    SEPPIA_TEST_CHECK(denied.is_ownership);
    snapshot.limits[1].account.free_bytes += 32;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).shortfall_bytes, 16u);
    snapshot.limits[1].is_resolved = false;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::unresolved);
    costs[0].resource = k_other;
    SEPPIA_TEST_CHECK(plan_memory(snapshot, costs));
    costs[0].resource = k_device;
    snapshot.limits[1].is_resolved = true;
    snapshot.limits[1].account.cap_bytes = 128;
    costs[0].acquire_bytes = 16;
    SEPPIA_TEST_CHECK(plan_memory(snapshot, costs));
    snapshot.limits[0].account.pending_owned_bytes = 1;
    snapshot.limits[1].account.pending_owned_bytes = 1;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).shortfall_bytes, 1u);
    snapshot.limits[0].account.cap_bytes = 0;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).shortfall_bytes, 65u);
}

void test_uma() {
    constexpr Resource k_other{ResourceKind::device, 4};
    constexpr Resource k_commit{ResourceKind::commit};
    Snapshot snapshot{{
        {k_device, Account{.free_bytes = 100}, true, true},
        {k_other, Account{.free_bytes = 100}, true, true},
        {k_ram, Account{.free_bytes = 100, .floor_bytes = 10}},
        {k_commit, Account{.free_bytes = 100}},
        {k_pin, Account{.free_bytes = 4096}},
    }};
    std::array costs{
        PhaseCost{Phase::load, 1, k_ram, 20},
        PhaseCost{Phase::load, 1, k_commit, 20},
        PhaseCost{Phase::load, 1, k_pin, 4096},
        PhaseCost{Phase::load, 2, k_other, 40},
        PhaseCost{Phase::prefill, 3, k_device, 30},
    };
    const auto fit = plan_memory(snapshot, costs);
    SEPPIA_TEST_CHECK(fit);
    SEPPIA_TEST_EQ(fit.projection.limits[2].account.charged_bytes, 90u);
    SEPPIA_TEST_EQ(fit.projection.limits[4].account.charged_bytes, 4096u);
    snapshot.limits[2].account.pending_bytes = 1;
    auto result = plan_memory(snapshot, costs);
    SEPPIA_TEST_EQ(result.resource, k_ram);
    SEPPIA_TEST_EQ(result.phase, Phase::prefill);
    SEPPIA_TEST_EQ(result.shortfall_bytes, 1u);
    snapshot.limits[2].account.pending_bytes = 0;
    snapshot.limits[3].account.free_bytes = 89;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).resource, k_commit);
    snapshot.limits[3].account.free_bytes = 100;
    snapshot.limits[4].account.free_bytes = 4095;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).resource, k_pin);
    snapshot.limits.resize(2);
    result = plan_memory(snapshot, std::span(costs).last(1));
    SEPPIA_TEST_EQ(result.status, FitStatus::unresolved);
    SEPPIA_TEST_EQ(result.resource, k_ram);
}

void test_shared_returns() {
    constexpr Resource k_other{ResourceKind::device, 4};
    constexpr Resource k_process{ResourceKind::process, 3};
    for (const Resource scope : {k_ram, Resource{ResourceKind::commit},
                                 Resource{ResourceKind::cgroup}, k_process}) {
        Snapshot snapshot{{{k_device, Account{.free_bytes = 64}, true, true},
                           {k_other, Account{.free_bytes = 64}, true, true},
                           {k_ram, Account{.free_bytes = 64}}}};
        if (scope != k_ram) snapshot.limits.push_back({scope, Account{.free_bytes = 64}});
        auto& aggregate = snapshot.limits.back().account;
        aggregate.cap_bytes = 16;
        std::array costs{PhaseCost{Phase::prepare, 1, k_device, 16},
                         PhaseCost{Phase::release, 2, scope, 0, 16},
                         PhaseCost{Phase::prepare, 3, k_device, 16}};
        const auto unbacked = plan_memory(snapshot, costs);
        SEPPIA_TEST_EQ(unbacked.status, FitStatus::invalid);
        SEPPIA_TEST_EQ(unbacked.step, 2u);
        costs[1].resource = k_device;
        SEPPIA_TEST_CHECK(plan_memory(snapshot, costs));
        costs[1].resource = k_other;
        SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::invalid);
        for (const bool reverse : {true, false}) {
            if (reverse) std::reverse(snapshot.limits.begin(), snapshot.limits.end());
            const std::array mixed{PhaseCost{Phase::load, 1, scope, 4},
                                   PhaseCost{Phase::prepare, 2, k_device, 8},
                                   PhaseCost{Phase::prepare, 3, k_other, 4}};
            auto prepared = plan_memory(snapshot, mixed);
            SEPPIA_TEST_CHECK(prepared);
            std::array returns{PhaseCost{Phase::release, 4, scope, 5, 5},
                               PhaseCost{Phase::release, 5, k_other, 0, 4},
                               PhaseCost{Phase::release, 6, k_device, 0, 8}};
            SEPPIA_TEST_EQ(plan_memory(prepared.projection, returns).status, FitStatus::invalid);
            returns[0] = {Phase::release, 4, scope, 0, 4};
            if (reverse) std::swap(returns[1], returns[2]);
            const auto released = plan_memory(prepared.projection, returns);
            SEPPIA_TEST_CHECK(released);
            for (const auto& limit : released.projection.limits) {
                SEPPIA_TEST_EQ(limit.account.owned_bytes, 0u);
            }
        }
        std::ranges::find(snapshot.limits, k_device, &Limit::resource)->account.owned_bytes = 100;
        SEPPIA_TEST_EQ(plan_memory(snapshot, {}).status, FitStatus::invalid);
    }
}

void test_capacity() {
    std::size_t trials = 0;
    for (int available = 0; available <= 16; ++available) {
        for (int floor = 0; floor <= 8; ++floor) {
            for (int cap = 0; cap <= 16; ++cap) {
                for (int release = 0; release <= 4; ++release) {
                    for (int increase = 0; increase <= 9; ++increase) {
                        Account account{};
                        account.free_bytes = available;
                        account.floor_bytes = floor;
                        account.cap_bytes = cap;
                        account.pending_bytes = 2;
                        account.pending_owned_bytes = 1;
                        account.owned_bytes = 4;
                        account.charged_bytes = 1;
                        const Snapshot snapshot{{{k_device, account}}};
                        const std::array costs{
                            PhaseCost{Phase::release, 1, k_device, 0, std::size_t(release)},
                            PhaseCost{Phase::prepare, 2, k_device, std::size_t(increase)},
                        };
                        const int physical = floor + 1 + 2 + increase - available - release;
                        const int owned = 4 + 1 + increase - release - cap;
                        const int deficit = std::max({0, physical, owned});
                        const auto result = plan_memory(snapshot, costs);
                        SEPPIA_TEST_EQ(bool(result), deficit == 0);
                        const int before = release == 0 ? std::max({0, physical - increase,
                                                                    owned - increase}) : 0;
                        SEPPIA_TEST_EQ(result.shortfall_bytes, std::size_t(before ? before : deficit));
                        ++trials;
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(trials, 130050u);
}

void test_invalid() {
    constexpr auto k_max = std::numeric_limits<std::size_t>::max();
    Snapshot snapshot{{{k_device, Account{.free_bytes = k_max}}}};
    std::array costs{PhaseCost{Phase::load, 0, k_device, k_max},
                     PhaseCost{Phase::load, 1, k_device, 1}};
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::overflow);
    costs[1].acquire_bytes = 0;
    SEPPIA_TEST_CHECK(plan_memory(snapshot, costs));
    snapshot.limits[0].account.returned_bytes = 1;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::overflow);
    snapshot.limits[0].account.returned_bytes = 0;
    costs[0].phase = static_cast<Phase>(255);
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::invalid);
    costs[0].phase = Phase::load;
    costs[0].resource = {ResourceKind::device, -1};
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::invalid);
    costs[0].resource = {static_cast<ResourceKind>(255), 0};
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::invalid);
    costs[0].resource = k_ram;
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::unresolved);
    snapshot.limits.push_back(snapshot.limits[0]);
    SEPPIA_TEST_EQ(plan_memory(snapshot, costs).status, FitStatus::invalid);
    SEPPIA_TEST_EQ(plan_memory({}, costs).status, FitStatus::invalid);
}

void test_observed_used_bytes_projection() {
    Snapshot snapshot{{{k_device, Account{.free_bytes = 200,
                                          .owned_bytes = 40,
                                          .cap_bytes = 100,
                                          .observed_used_bytes = 70}}}};
    const std::array costs{
        PhaseCost{Phase::release, 1, k_device, 0, 20},
        PhaseCost{Phase::prepare, 2, k_device, 50},
    };
    const auto fit = plan_memory(snapshot, costs);
    SEPPIA_TEST_CHECK(fit);
    const auto& acct = fit.projection.limits.front().account;
    SEPPIA_TEST_EQ(acct.owned_bytes, 70u);
    SEPPIA_TEST_EQ(acct.observed_used_bytes, 100u);

    const std::array over_cap{
        PhaseCost{Phase::release, 1, k_device, 0, 20},
        PhaseCost{Phase::prepare, 2, k_device, 51},
    };
    const auto denied = plan_memory(snapshot, over_cap);
    SEPPIA_TEST_EQ(denied.status, FitStatus::exhausted);
    SEPPIA_TEST_CHECK(denied.is_ownership);
    SEPPIA_TEST_EQ(denied.shortfall_bytes, 1u);
}

}  // namespace

int main() {
    return seppia::test::run("gpu_fit", [] {
        test_chronology();
        test_ownership();
        test_scope();
        test_uma();
        test_shared_returns();
        test_capacity();
        test_invalid();
        test_observed_used_bytes_projection();
    });
}
