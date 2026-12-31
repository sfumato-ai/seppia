#include "mem/fit.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

namespace {

using namespace seppia::mem;

constexpr Resource k_device{ResourceKind::device, 2};

void test_schedule() {
    constexpr std::array k_layers{
        CacheLayer{4, 0, 3, 1},
        CacheLayer{2, 1, 4, 2},
        CacheLayer{5, 0, 0, 1},
    };
    const CacheSchedule cache(k_layers);
    SEPPIA_TEST_EQ(cache.extra_slots(), 6u);
    const std::array expected{
        std::vector{0, 1, 0}, std::vector{0, 2, 0}, std::vector{1, 2, 0}, std::vector{1, 3, 0},
        std::vector{1, 4, 0}, std::vector{2, 4, 0}, std::vector{3, 4, 0},
    };
    for (auto i : {6u, 3u, 2u, 0u, 1u, 3u, 4u, 5u, 6u}) {
        SEPPIA_TEST_EQ(cache.prefix(i), expected[i]);
    }
    SEPPIA_TEST_THROWS(cache.prefix(7), std::out_of_range);
    constexpr int k_last = std::numeric_limits<int>::max();
    constexpr auto k_weight = std::numeric_limits<uint32_t>::max();
    const CacheSchedule close(std::array{CacheLayer{0, k_last - 1, k_last, k_weight - 1},
                                         CacheLayer{1, k_last - 1, k_last, k_weight}});
    SEPPIA_TEST_EQ(close.prefix(1), (std::vector{k_last - 1, k_last}));
    auto bad = k_layers;
    bad[0].weight = 0;
    SEPPIA_TEST_THROWS((void)CacheSchedule(bad), std::invalid_argument);
    bad[0] = bad[1];
    SEPPIA_TEST_THROWS((void)CacheSchedule(bad), std::invalid_argument);
    bad[0] = {.layer = 3, .floor_slots = 2, .max_slots = 1};
    SEPPIA_TEST_THROWS((void)CacheSchedule(bad), std::invalid_argument);
}

void test_intervals() {
    const std::array ranges{Interval{17, 29, false}, Interval{0, 16, true}, Interval{30, 55, true}};
    auto result = largest_fitting(ranges, +[](int n) { return n == 28 || n == 22 || n < 16; });
    SEPPIA_TEST_EQ(result, 28);
    SEPPIA_TEST_CHECK(!largest_fitting(ranges, +[](int) { return false; }));
    int probes = 0;
    const auto full = std::array{Interval{0, std::numeric_limits<int>::max(), true}};
    const auto fits_probe = [&](int n) { ++probes; return n <= 512001; };
    const auto last = largest_fitting(full, fits_probe);
    SEPPIA_TEST_EQ(last, 512001);
    SEPPIA_TEST_CHECK(probes <= 32);
    for (int cap = 0; cap <= 56; ++cap) {
        const auto fits_cap = [&](int n) { return n <= cap; };
        const auto limit = largest_fitting(ranges, fits_cap);
        SEPPIA_TEST_EQ(limit, std::min(cap, 55));
    }
    const auto bad = std::array{Interval{2, 0, false}};
    SEPPIA_TEST_THROWS(largest_fitting(bad, +[](int) { return true; }), std::invalid_argument);
}

Choice prepare(uint64_t path, int id, std::size_t weights, std::size_t working) {
    Choice choice{};
    choice.id = {PathId{.policy_index = path}, PreparationId{.ctx_tokens = id}, 0};
    choice.preference.ctx_tokens = 4096;
    choice.prepare = {{Phase::load, 5, k_device, weights},
                      {Phase::prepare, 7, k_device, working}};
    return choice;
}

void test_fill() {
    const Snapshot initial{{{k_device, Account{.free_bytes = 100, .floor_bytes = 10}}}};
    auto choice = prepare(1, 1, 50, 18);
    choice.protected_path = {{Phase::grow, 8, k_device, 22}};
    Frontier dry(initial);
    const auto base = dry.consider(choice);
    SEPPIA_TEST_CHECK(base);
    SEPPIA_TEST_EQ(base.projection.limits[0].account.charged_bytes, 68u);
    choice.protected_path.front().acquire_bytes = 23;
    const auto denied = dry.consider(choice);
    SEPPIA_TEST_EQ(denied.phase, Phase::grow);
    SEPPIA_TEST_EQ(denied.shortfall_bytes, 1u);
    SEPPIA_TEST_EQ(dry.winner()->protected_path[0].acquire_bytes, 22u);

    const Snapshot warm{{{k_device, Account{.free_bytes = 24, .floor_bytes = 10, .owned_bytes = 68,
                                              .cap_bytes = 82, .pending_owned_bytes = 1}}}};
    Frontier fill(warm);
    choice.prepare.clear();
    choice.protected_path.clear();
    for (int extra = 0; extra <= 5; ++extra) {
        choice.id.extension = extra;
        choice.capacity.active_slots = 1 + extra;
        choice.fill = {{Phase::fill, 9, k_device, std::size_t(extra) * 4}};
        const auto fit = fill.consider(choice);
        SEPPIA_TEST_EQ(bool(fit), extra <= 3);
        if (fit) {
            const auto& account = fit.projection.limits.front().account;
            SEPPIA_TEST_EQ(account.owned_bytes, 68u + std::size_t(extra) * 4);
            SEPPIA_TEST_EQ(account.pending_owned_bytes, 1u);
        }
    }
    SEPPIA_TEST_EQ(fill.winner()->capacity.active_slots, 4);
    choice.fill = {{Phase::fill, 10, k_device, 1, 1}};
    SEPPIA_TEST_EQ(fill.consider(choice).status, FitStatus::invalid);
    choice.fill = {{Phase::prepare, 10, k_device, 1}};
    SEPPIA_TEST_EQ(fill.consider(choice).status, FitStatus::invalid);
    choice.fill = {{Phase::fill, 10, k_device, 13}, {Phase::fill, 11, k_device, 0, 1}};
    choice.filled_path = {{Phase::prefill, 12, k_device, 2}};
    SEPPIA_TEST_EQ(fill.consider(choice).shortfall_bytes, 1u);
    choice.filled_path.front().acquire_bytes = 1;
    SEPPIA_TEST_CHECK(fill.consider(choice));
    choice.base.checkpoint_slots = 1;
    SEPPIA_TEST_EQ(fill.consider(choice).status, FitStatus::invalid);
}

void test_base_ownership() {
    const Resource ram{ResourceKind::ram};
    const Resource process{ResourceKind::process, k_device.id};
    for (auto scope : {ram, process}) {
        const Snapshot initial{{{k_device, Account{.free_bytes = 32}, true, scope == ram},
                                {scope, Account{.free_bytes = 32}}}};
        auto choice = prepare(1, 1, 0, 0);
        choice.prepare = {{Phase::prepare, 1, scope, 16}};
        choice.fill = {{Phase::fill, 2, k_device, 16}, {Phase::fill, 3, scope, 0, 16}};
        Frontier frontier(initial);
        SEPPIA_TEST_EQ(frontier.consider(choice).status, FitStatus::invalid);
        SEPPIA_TEST_CHECK(!frontier.winner());
        choice.fill.back().resource = k_device;
        SEPPIA_TEST_CHECK(frontier.consider(choice));

        const std::array merged{PhaseCost{Phase::prepare, 1, k_device, 16},
                                PhaseCost{Phase::fill, 2, k_device, 0, 16},
                                PhaseCost{Phase::fill, 3, k_device, 16}};
        SEPPIA_TEST_EQ(simulate(initial, merged).status, FitStatus::invalid);
        const auto base = simulate(initial, std::span(merged).first(1));
        SEPPIA_TEST_CHECK(base);
        SEPPIA_TEST_EQ(simulate(base.projection, std::span(merged).subspan(1)).status,
                       FitStatus::invalid);
    }
}

void test_pressure() {
    const Snapshot snapshot{{{k_device, Account{.free_bytes = 100, .floor_bytes = 10}}}};
    const auto failed = prepare(1, 1, 40, 30);
    auto pressure = record_pressure(snapshot, failed, Phase::prepare, 7, k_device, 6).value();
    SEPPIA_TEST_EQ(pressure.demand_bytes, 70u);
    auto changed = prepare(1, 2, 50, 15);
    auto cheaper = prepare(1, 3, 54, 10);
    auto retry = failed;
    retry.id.extension = 2;
    Frontier known(snapshot, std::span(&pressure, 1));
    SEPPIA_TEST_EQ(known.consider(retry).status, FitStatus::unresolved);
    SEPPIA_TEST_EQ(known.consider(changed).status, FitStatus::unresolved);
    SEPPIA_TEST_CHECK(known.consider(cheaper));
    SEPPIA_TEST_EQ(known.winner()->id.preparation.ctx_tokens, 3);
    auto different = prepare(2, 1, 10, 70);
    SEPPIA_TEST_EQ(known.consider(different).status, FitStatus::unresolved);
    different.prepare.back().step = 8;
    SEPPIA_TEST_CHECK(known.consider(different));
    different.id.path.policy_index = 1;
    SEPPIA_TEST_EQ(known.consider(different).status, FitStatus::unresolved);
    pressure.shortfall_bytes.reset();
    Frontier opaque(snapshot, std::span(&pressure, 1));
    SEPPIA_TEST_CHECK(opaque.consider(changed));
    SEPPIA_TEST_CHECK(opaque.consider(cheaper));
    const auto smallest = prepare(1, 4, 50, 8);
    SEPPIA_TEST_CHECK(opaque.consider(smallest));
    SEPPIA_TEST_CHECK(opaque.consider(changed));
    SEPPIA_TEST_EQ(opaque.winner()->id.preparation.ctx_tokens, 4);
    auto other = prepare(2, 2, 45, 20);
    other.preference.ctx_tokens = 4097;
    SEPPIA_TEST_CHECK(opaque.consider(other));
    SEPPIA_TEST_EQ(opaque.winner()->id.path.policy_index, 2u);
    other.prepare.push_back({Phase::prepare, 9, k_device, 10});
    other.prepare.push_back({Phase::prepare, 10, k_device, 0, 10});
    SEPPIA_TEST_EQ(record_pressure(snapshot, other, Phase::prepare, 0, k_device, {})->demand_bytes, 75u);
    SEPPIA_TEST_CHECK(!record_pressure(snapshot, other, Phase::prepare, 99, k_device, {}));
}

void test_rank() {
    std::array<Choice, 19> choices{};
    choices.fill(prepare(2, 2, 10, 10));
    for (auto& choice : choices) {
        choice.preference = {4096, 1, 1, 1, 1};
        choice.preference.protected_work = {4096, 4, 1, 128, 4, 4, 512};
        choice.preference.vision_order = 1;
        choice.base = choice.capacity = {true, 20, 2, 2, 1};
        choice.id.extension = 1;
    }
    choices[0].preference.ctx_tokens = 4095;
    choices[1].preference.profile_order = 2;
    choices[2].preference.uses_kv_resident = true;
    choices[3].capacity.is_fully_resident = false;
    choices[4].preference.protected_work[2] = 0;
    choices[5].preference.protected_work[3] = 64;
    choices[6].preference.tier_order = 2;
    choices[7].preference.allows_direct_dispatch = false;
    choices[8].preference.working_set_order = 2;
    choices[9].capacity.resident_experts = 19;
    choices[10].capacity.min_cached_slots = 1;
    choices[11].preference.vision_order = 2;
    choices[12].capacity.active_slots = 1;
    choices[13].preference.upgrade_order = 2;
    choices[14].capacity.checkpoint_slots = 0;
    choices[15].id.path.policy_index = 3;
    choices[16].id.preparation.ctx_tokens = 3;
    choices[17].id.extension = 2;
    for (auto& choice : choices) choice.base = choice.capacity;
    for (std::size_t i = 0; i < choices.size(); ++i) {
        for (std::size_t j = 0; j < choices.size(); ++j) {
            SEPPIA_TEST_EQ(outranks(choices[i], choices[j]), i > j);
        }
    }
    Frontier frontier(Snapshot{{{k_device, Account{.free_bytes = 100}}}});
    for (auto it = choices.rbegin(); it != choices.rend(); ++it) {
        SEPPIA_TEST_CHECK(frontier.consider(*it));
    }
    SEPPIA_TEST_EQ(frontier.winner()->id, choices.back().id);
}

template <class PlanFn, class RunFn, class OnExhaustedFn>
auto retry_on_pressure(PlanFn&& plan_fn, RunFn&& run_fn, OnExhaustedFn&& on_exhausted) {
    std::vector<Pressure> history;
    std::string adjustment;
    for (int attempt = 0; attempt < 32; ++attempt) {
        auto candidate = plan_fn(std::span<const Pressure>(history));
        if (!candidate.is_feasible) {
            throw std::runtime_error(candidate.reject_reason.empty() ? "no feasible candidate"
                                                                     : candidate.reject_reason);
        }
        Phase phase = Phase::prepare;
        try {
            return run_fn(candidate, adjustment, phase);
        } catch (const Exhausted& e) {
            on_exhausted();
            const auto p = record_pressure(candidate.observed, candidate.selected, phase, 0,
                                           e.resource, e.shortfall_bytes, e.is_ownership,
                                           e.demand_bytes);
            if (!p.has_value()) throw;
            const bool duplicate = std::any_of(history.begin(), history.end(), [&](const Pressure& h) {
                return h.resource == p->resource && h.demand_bytes == p->demand_bytes &&
                       h.shortfall_bytes == p->shortfall_bytes && h.is_ownership == p->is_ownership;
            });
            if (duplicate) throw;
            history.push_back(*p);
            adjustment = (phase == Phase::prepare ? "prepare pressure" : "grow pressure");
        }
    }
    throw std::runtime_error("pressure retry limit exceeded");
}

void test_pressure_retry_loop() {
    struct Candidate {
        bool is_feasible = false;
        std::string reject_reason;
        Snapshot observed{};
        Choice selected{};
    };
    const Snapshot snapshot{{{k_device, Account{.free_bytes = 100}}}};
    Choice big = prepare(1, 8, 60, 20);
    big.preference.ctx_tokens = 8;
    Choice small = prepare(1, 4, 30, 10);
    small.preference.ctx_tokens = 4;

    int plan_calls = 0;
    int exhaust_hooks = 0;
    const int winner_ctx = retry_on_pressure(
        [&](std::span<const Pressure> history) {
            ++plan_calls;
            Frontier frontier(snapshot, history);
            (void)frontier.consider(big);
            (void)frontier.consider(small);
            Candidate out{.observed = snapshot};
            if (frontier.winner()) {
                out.is_feasible = true;
                out.selected = *frontier.winner();
            } else {
                out.reject_reason = "no feasible candidate";
            }
            return out;
        },
        [&](Candidate& candidate, const std::string& adjustment, Phase& phase) -> int {
            phase = Phase::prepare;
            if (candidate.selected.id.preparation.ctx_tokens == 8) {
                throw seppia::mem::Exhausted(k_device, "graph prepare", 16, 80);
            }
            SEPPIA_TEST_CHECK(adjustment.find("prepare pressure") != std::string::npos);
            return candidate.selected.id.preparation.ctx_tokens;
        },
        [&] { ++exhaust_hooks; });
    SEPPIA_TEST_EQ(winner_ctx, 4);
    SEPPIA_TEST_EQ(plan_calls, 2);
    SEPPIA_TEST_EQ(exhaust_hooks, 1);

    int non_exhausted_attempts = 0;
    SEPPIA_TEST_THROWS(
        (void)retry_on_pressure(
            [&](std::span<const Pressure>) {
                ++non_exhausted_attempts;
                return Candidate{.is_feasible = true, .observed = snapshot, .selected = big};
            },
            [](Candidate&, const std::string&, Phase&) -> int {
                throw std::runtime_error("corrupt checkpoint tensor");
            },
            [] { SEPPIA_TEST_CHECK(false); }),
        std::runtime_error);
    SEPPIA_TEST_EQ(non_exhausted_attempts, 1);

    int repeat_attempts = 0;
    SEPPIA_TEST_THROWS(
        (void)retry_on_pressure(
            [&](std::span<const Pressure>) {
                ++repeat_attempts;
                return Candidate{.is_feasible = true, .observed = snapshot, .selected = big};
            },
            [](Candidate&, const std::string&, Phase& phase) -> int {
                phase = Phase::prepare;
                throw seppia::mem::Exhausted(k_device, "stuck prepare", 16, 80);
            },
            [] {}),
        seppia::mem::Exhausted);
    SEPPIA_TEST_EQ(repeat_attempts, 2);
}

void test_calibrated_pressure_skips_micro_steps() {
    struct Candidate {
        bool is_feasible = false;
        std::string reject_reason;
        Snapshot observed{};
        Choice selected{};
    };
    const Snapshot snapshot{{{k_device, Account{.free_bytes = 100}}}};
    Choice big = prepare(1, 8, 60, 20);
    big.preference.ctx_tokens = 8;
    Choice micro = prepare(1, 6, 55, 15);
    micro.preference.ctx_tokens = 6;
    Choice fitting = prepare(1, 4, 38, 10);
    fitting.preference.ctx_tokens = 4;

    const auto direct = record_pressure(snapshot, big, Phase::prepare, 0, k_device, 5, false, 105);
    SEPPIA_TEST_CHECK(direct.has_value() && direct->shortfall_bytes.has_value());
    SEPPIA_TEST_EQ(direct->demand_bytes, 80u);
    SEPPIA_TEST_EQ(*direct->shortfall_bytes, 30u);

    int plan_calls = 0;
    const int winner_ctx = retry_on_pressure(
        [&](std::span<const Pressure> history) {
            ++plan_calls;
            Frontier frontier(snapshot, history);
            (void)frontier.consider(big);
            (void)frontier.consider(micro);
            (void)frontier.consider(fitting);
            Candidate out{.observed = snapshot};
            if (frontier.winner()) {
                out.is_feasible = true;
                out.selected = *frontier.winner();
            } else {
                out.reject_reason = "no feasible candidate";
            }
            return out;
        },
        [&](Candidate& candidate, const std::string&, Phase& phase) -> int {
            phase = Phase::prepare;
            const int ctx = candidate.selected.id.preparation.ctx_tokens;
            SEPPIA_TEST_CHECK(ctx != 6);
            if (ctx == 8) {
                throw seppia::mem::Exhausted(k_device, "underestimated prepare", 5, 105);
            }
            return ctx;
        },
        [] {});
    SEPPIA_TEST_EQ(winner_ctx, 4);
    SEPPIA_TEST_EQ(plan_calls, 2);
}

void test_observed_used_and_fallback_pressure_symmetry() {
    constexpr Resource k_ram{ResourceKind::ram};
    constexpr Resource k_pin{ResourceKind::pin};
    constexpr Resource k_cgroup{ResourceKind::cgroup};
    constexpr Resource k_graph_keys{ResourceKind::graph_keys, k_device.id};

    const Snapshot snapshot{{
        {k_device, Account{.free_bytes = 200, .owned_bytes = 10, .observed_used_bytes = 50}},
        {k_ram, Account{.free_bytes = 200, .owned_bytes = 20}},
        {k_pin, Account{.free_bytes = 200, .owned_bytes = 0}},
    }};

    Choice c = prepare(1, 1, 20, 30);
    c.prepare.push_back({Phase::prepare, 8, k_ram, 40});
    c.protected_path = {{Phase::grow, 9, k_pin, 64}};

    const auto obs_p = record_pressure(snapshot, c, Phase::prepare, 0, k_device, 10, true);
    SEPPIA_TEST_CHECK(obs_p.has_value());
    SEPPIA_TEST_EQ(obs_p->demand_bytes, 100u);
    SEPPIA_TEST_CHECK(obs_p->is_ownership);

    const auto cg_p = record_pressure(snapshot, c, Phase::prepare, 0, k_cgroup, 8);
    SEPPIA_TEST_CHECK(cg_p.has_value());
    SEPPIA_TEST_EQ(cg_p->resource, k_ram);
    SEPPIA_TEST_EQ(cg_p->demand_bytes, 60u);

    const auto gk_p = record_pressure(snapshot, c, Phase::prepare, 0, k_graph_keys, 5);
    SEPPIA_TEST_CHECK(gk_p.has_value());
    SEPPIA_TEST_EQ(gk_p->resource, k_device);
    SEPPIA_TEST_EQ(gk_p->demand_bytes, 100u);

    const auto pin_p = record_pressure(snapshot, c, Phase::prepare, 0, k_pin, 12);
    SEPPIA_TEST_CHECK(pin_p.has_value());
    SEPPIA_TEST_EQ(pin_p->resource, k_pin);
    SEPPIA_TEST_EQ(pin_p->demand_bytes, 64u);

    struct Candidate {
        bool is_feasible = false;
        std::string reject_reason;
        Snapshot observed{};
        Choice selected{};
    };
    bool saw_ownership = false;
    Choice small = prepare(1, 2, 10, 10);
    const int res = retry_on_pressure(
        [&](std::span<const Pressure> history) {
            if (!history.empty()) saw_ownership = history.back().is_ownership;
            Frontier f(snapshot, history);
            (void)f.consider(c);
            (void)f.consider(small);
            Candidate out{.observed = snapshot};
            if (f.winner()) {
                out.is_feasible = true;
                out.selected = *f.winner();
            }
            return out;
        },
        [&](Candidate& cand, const std::string&, Phase& phase) -> int {
            phase = Phase::prepare;
            if (cand.selected.id.preparation.ctx_tokens == 1) {
                throw seppia::mem::Exhausted(k_device, "vram cap", 10, 100, true);
            }
            return cand.selected.id.preparation.ctx_tokens;
        },
        [] {});
    SEPPIA_TEST_EQ(res, 2);
    SEPPIA_TEST_CHECK(saw_ownership);
}

void test_m2_frontier_outranks_resident_over_hybrid() {
    const Snapshot snapshot{{{k_device, Account{.free_bytes = 1000}}}};
    Frontier f(snapshot);
    Choice hybrid = prepare(1, 4096, 100, 100);
    hybrid.preference = {.ctx_tokens = 4096, .tier_order = 0, .upgrade_order = 0};
    hybrid.base = hybrid.capacity = {.is_fully_resident = false,
                                     .resident_experts = 16,
                                     .min_cached_slots = 1,
                                     .active_slots = 1,
                                     .checkpoint_slots = 0};

    Choice resident = prepare(2, 4096, 100, 100);
    resident.preference = {.ctx_tokens = 4096, .tier_order = 1, .upgrade_order = 2};
    resident.base = resident.capacity = {.is_fully_resident = true,
                                         .resident_experts = 16,
                                         .min_cached_slots = 1,
                                         .active_slots = 1,
                                         .checkpoint_slots = 0};

    SEPPIA_TEST_CHECK(f.consider(hybrid));
    SEPPIA_TEST_CHECK(f.consider(resident));
    SEPPIA_TEST_CHECK(f.winner().has_value());
    SEPPIA_TEST_CHECK(f.winner()->capacity.is_fully_resident);
}

}  // namespace

int main() {
    return seppia::test::run("gpu_placement", [] {
        test_schedule();
        test_intervals();
        test_fill();
        test_base_ownership();
        test_pressure();
        test_rank();
        test_pressure_retry_loop();
        test_calibrated_pressure_skips_micro_steps();
        test_observed_used_and_fallback_pressure_symmetry();
        test_m2_frontier_outranks_resident_over_hybrid();
    });
}
