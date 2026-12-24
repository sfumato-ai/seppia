#include "core/bump.h"
#include "gpu/layout.h"
#include "gpu/placement.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <string_view>

namespace {

using namespace seppia::gpu;
using seppia::admission::Account;

constexpr Resource k_device{ResourceKind::device, 2};
constexpr Resource k_ram{ResourceKind::ram};
constexpr Resource k_pin{ResourceKind::pin};
constexpr std::array k_origins{k_device, Resource{ResourceKind::device, 7},
                               Resource{ResourceKind::process, 2}, Resource{ResourceKind::process, 7},
                               k_ram, Resource{ResourceKind::commit}, Resource{ResourceKind::cgroup},
                               k_pin};
using Occupancy = std::array<unsigned, k_origins.size()>;

struct Byte {
    std::size_t origin = 0;
    bool protected_base = false;
    bool live = false;
};

struct Lifetime {
    std::array<Byte, k_origins.size() + 3> bytes{};
    std::size_t next = 0;

    bool apply(std::size_t origin, bool take, bool give, bool filling) {
        if (give) {
            const auto gone = std::ranges::find_if(bytes, [&](const Byte& byte) {
                return byte.live && byte.origin == origin && !(filling && byte.protected_base);
            });
            if (gone == bytes.end()) return false;
            gone->live = false;
        }
        if (take) bytes.at(next++) = {origin, !filling, true};
        return true;
    }

    Occupancy count(const Occupancy& affected) const {
        Occupancy used{};
        for (const auto& byte : bytes) {
            if (!byte.live) continue;
            for (std::size_t i = 0; i < used.size(); ++i) {
                if (affected[byte.origin] & (1u << i)) ++used[i];
            }
        }
        return used;
    }
};

std::size_t check_scopes(unsigned topology, bool reverse, int guard) {
    constexpr unsigned k_shared = 16 | 32 | 64;
    const Occupancy affected{1u | 4u | ((topology & 1) ? k_shared : 0u),
                             2u | 8u | ((topology & 2) ? k_shared : 0u), 4, 8, 16, 32, 64, 128};
    Lifetime start{};
    for (std::size_t i = 0; i < k_origins.size(); ++i) start.apply(i, true, false, false);
    const auto before = start.count(affected);
    const auto extra = guard == 0 ? 4u : (guard % 2 == 1 ? 1u : 2u);
    Snapshot snapshot{};
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto n = before[i];
        const Account account{.free_bytes = 2 + 2 * n + (guard >= 3 ? 5 : extra),
                              .floor_bytes = 2,
                              .owned_bytes = n,
                              .cap_bytes = 4 * n + (guard <= 2 ? 5 : extra),
                              .pending_bytes = 2 * n,
                              .pending_owned_bytes = 3 * n};
        snapshot.limits.push_back({k_origins[i], account, true, i < 2 && bool(topology & (1u << i))});
    }
    if (reverse) std::ranges::reverse(snapshot.limits);
    std::size_t cases = 0;
    for (unsigned sequence = 0; sequence < 24 * 24 * 24; ++sequence) {
        for (unsigned protected_steps = 0; protected_steps <= 3; ++protected_steps) {
            Lifetime live = start;
            Occupancy used = before;
            std::array<PhaseCost, 3> costs{};
            auto digits = sequence;
            bool expected = true;
            for (std::size_t j = 0; j < costs.size(); ++j) {
                const auto code = digits % 24;
                digits /= 24;
                const auto origin = code % 8;
                const bool acquire = code / 8 != 1;
                const bool release = code / 8 != 0;
                const bool filling = j >= protected_steps;
                costs[j] = {filling ? Phase::fill : Phase::prepare, j + 1, k_origins[origin],
                            acquire, release};
                expected = expected && live.apply(origin, acquire, release, filling);
                if (!expected) continue;
                used = live.count(affected);
                for (std::size_t i = 0; i < used.size(); ++i) {
                    if (used[i] > before[i] + extra) expected = false;
                }
            }
            const auto fit = plan_memory(snapshot, costs);
            if (bool(fit) != expected) {
                std::fprintf(stderr, "topology=%u reverse=%d guard=%d sequence=%u protected=%u\n",
                             topology, int(reverse), guard, sequence, protected_steps);
                SEPPIA_TEST_EQ(bool(fit), expected);
            }
            if (fit) {
                for (std::size_t i = 0; i < used.size(); ++i) {
                    const auto position = reverse ? used.size() - 1 - i : i;
                    const auto& a = fit.projection.limits.at(position).account;
                    SEPPIA_TEST_EQ(a.owned_bytes, used[i]);
                    SEPPIA_TEST_EQ(a.pending_bytes, 2u * before[i]);
                    SEPPIA_TEST_EQ(a.pending_owned_bytes, 3u * before[i]);
                    SEPPIA_TEST_EQ(a.returned_bytes + used[i], a.charged_bytes + before[i]);
                }
            }
            ++cases;
        }
    }
    return cases;
}

void check_fill_balance() {
    const Snapshot base{{{k_device, Account{.free_bytes = 12, .owned_bytes = 4}, true, true},
                         {k_ram, Account{.free_bytes = 12, .owned_bytes = 8}}}};
    for (auto scope : {k_device, k_ram}) {
        std::array costs{PhaseCost{Phase::fill, 1, scope, 4},
                         PhaseCost{Phase::fill, 2, scope, 3},
                         PhaseCost{Phase::fill, 3, scope, 0, 6},
                         PhaseCost{Phase::fill, 4, scope, 0, 1},
                         PhaseCost{Phase::fill, 5, scope, 0, 1}};
        auto released = plan_memory(base, std::span(costs).first(4));
        SEPPIA_TEST_CHECK(released);
        SEPPIA_TEST_EQ(released.projection.limits.at(1).account.owned_bytes, 8u);
        SEPPIA_TEST_EQ(plan_memory(base, costs).status, FitStatus::invalid);
        costs[2].return_bytes = 4;
        costs[3].return_bytes = 3;
        SEPPIA_TEST_CHECK(plan_memory(base, std::span(costs).first(4)));
        costs[3].return_bytes = 4;
        const auto excess = plan_memory(base, std::span(costs).first(4));
        SEPPIA_TEST_EQ(excess.status, FitStatus::invalid);
        SEPPIA_TEST_EQ(excess.step, 4u);
        const std::array interrupted{PhaseCost{Phase::fill, 1, scope, 1},
                                     PhaseCost{Phase::decode, 2, scope},
                                     PhaseCost{Phase::fill, 3, scope, 0, 1}};
        SEPPIA_TEST_EQ(plan_memory(base, interrupted).status, FitStatus::invalid);
    }
}

struct Geometry {
    bool unified;
    int rows, layers, first, last;
    std::size_t unit, key, value, aux, table;
};

struct Trial {
    Choice choice;
    std::size_t host, peak, resident;
};

Trial read_trial(const Geometry& layout, int index) {
    const auto [uma, rows, layers, first, end, unit, key, value, aux, table] = layout;
    const int slots = index == 2 ? rows + 1 : rows;
    const int last = index == 0 ? first : end;
    const auto extra = index == 3 ? 2 * unit : 0;
    const auto encoder = layers * (key + value + 2 * aux);
    const auto host = encoder + (key + value) * last;
    const auto upload = (key + 2 * value) * 4;
    const auto seed = unit * 2 + 1;
    auto model = seppia::Bump::measure();
    model.alloc(encoder, 1);
    model.alloc(slots * (key + 1), 64);
    auto arena = seppia::Bump::measure();
    arena.alloc(slots * (aux + 4 * value), 1);
    arena.alloc(1, 256);
    auto kv = KvFormatFootprint::layered(16, layers, key, value, aux, table);
    kv.granularity_bytes = unit;
    const auto initial = kv.mapped_bytes(first);
    const auto later = kv.mapped_bytes(last);
    Trial trial{};
    auto& c = trial.choice;
    c.id = {PathId{.policy_index = 1}, PreparationId{.ctx_tokens = index == 3 ? 1 : index},
            uint64_t(index == 3)};
    c.preference.ctx_tokens = 16 * last - 1;
    c.base.active_slots = c.capacity.active_slots = slots;
    c.base.checkpoint_slots = c.capacity.checkpoint_slots = 1;
    c.base.resident_experts = 1;
    c.capacity.resident_experts = extra ? 2 : 1;
    c.prepare = {{Phase::load, 0, k_ram, host}, {Phase::load, 1, k_pin, host},
                 {Phase::load, 2, k_device, model.used_bytes(1)}, {Phase::load, 3, k_device, upload},
                 {Phase::load, 4, k_device, 0, upload}, {Phase::prepare, 5, k_device, initial},
                 {Phase::prepare, 6, k_device, arena.used_bytes(1)}};
    c.protected_path = {{Phase::grow, 7, k_device, later - initial},
                        {Phase::prefill, 8, k_device, aux + 11},
                        {Phase::decode, 9, k_device, 0, aux + 11},
                        {Phase::shrink, 10, k_device, 0, later - initial}};
    if (extra) {
        c.fill = {{Phase::fill, 11, k_device, extra}, {Phase::fill, 12, k_device, seed},
                  {Phase::fill, 13, k_device, 0, seed}};
        c.filled_path = {{Phase::grow, 14, k_device, later - initial},
                         {Phase::prefill, 15, k_device, aux + 1},
                         {Phase::shrink, 16, k_device, 0, later - initial + aux + 1}};
    }
    std::size_t fixed, workspace, mapped, grown;
    std::cin >> fixed >> workspace >> mapped >> grown >> trial.host >> trial.peak >> trial.resident;
    SEPPIA_TEST_CHECK(std::cin.good());
    SEPPIA_TEST_EQ(model.used_bytes(1), fixed);
    SEPPIA_TEST_EQ(arena.used_bytes(1), workspace);
    SEPPIA_TEST_EQ(initial, mapped);
    SEPPIA_TEST_EQ(later, grown);
    SEPPIA_TEST_EQ(host, trial.host);
    return trial;
}

void check_frontier() {
    std::size_t count = 0;
    std::array<std::size_t, 5> winners{};
    Geometry g{};
    while (std::cin >> g.unified >> g.rows >> g.layers >> g.first >> g.last >> g.unit >> g.key >>
           g.value >> g.aux >> g.table) {
        const std::array trials{read_trial(g, 0), read_trial(g, 1), read_trial(g, 2), read_trial(g, 3)};
        std::array<std::size_t, 12> device{}, ram{};
        for (auto& bytes : device) std::cin >> bytes;
        for (auto& bytes : ram) std::cin >> bytes;
        SEPPIA_TEST_CHECK(!std::cin.fail());
        const auto floor = 2 * g.unit;
        for (auto free : device) for (auto cap : device) for (auto host : ram) {
            const auto shared = std::size_t(g.unified);
            const Snapshot snapshot{{
                {k_device, Account{.free_bytes = free + floor + 7, .floor_bytes = floor,
                                   .owned_bytes = 3, .cap_bytes = cap + 8, .pending_bytes = 7,
                                   .pending_owned_bytes = 5}, true, g.unified},
                {k_ram, Account{.free_bytes = host + 9 + 7 * shared, .floor_bytes = 5,
                                .owned_bytes = 3 * shared, .pending_bytes = 4 + 7 * shared,
                                .pending_owned_bytes = 5 * shared}},
                {k_pin, Account{.free_bytes = trials[1].host}},
            }};
            Frontier frontier(snapshot);
            int best = -1;
            for (std::size_t offset = 0; offset < trials.size(); ++offset) {
                const auto index = (count + offset) % trials.size();
                const auto& trial = trials[index];
                const bool feasible = trial.peak <= free && trial.peak <= cap &&
                                      trial.host + shared * trial.peak <= host;
                if (feasible) best = std::max(best, static_cast<int>(index));
                const auto fit = frontier.consider(trial.choice);
                if (bool(fit) != feasible || (!fit && fit.status != FitStatus::exhausted)) {
                    std::fprintf(stderr, "input=%zu choice=%zu free=%zu cap=%zu host=%zu peak=%zu\n",
                                 count, index, free, cap, host, trial.peak);
                    SEPPIA_TEST_EQ(fit.status, feasible ? FitStatus::fits : FitStatus::exhausted);
                }
                if (!fit) continue;
                const auto& limits = fit.projection.limits;
                SEPPIA_TEST_EQ(limits.at(0).account.owned_bytes, trial.resident + 3);
                SEPPIA_TEST_EQ(limits.at(0).account.pending_owned_bytes, 5u);
                SEPPIA_TEST_EQ(limits.at(1).account.owned_bytes, trial.host + shared * (3 + trial.resident));
                SEPPIA_TEST_EQ(limits.at(2).account.owned_bytes, trial.host);
            }
            const auto& result = frontier.winner();
            SEPPIA_TEST_EQ(result.has_value(), best >= 0);
            if (result) SEPPIA_TEST_EQ(result->id, trials.at(static_cast<std::size_t>(best)).choice.id);
            ++winners.at(static_cast<std::size_t>(best + 1));
            ++count;
        }
    }
    SEPPIA_TEST_EQ(count, 7077888u);
    for (auto hits : winners) SEPPIA_TEST_CHECK(hits > 0);
    std::printf("normalized=%zu choices=%zu infeasible=%zu short=%zu base=%zu active=%zu experts=%zu\n",
                count, 4 * count, winners[0], winners[1], winners[2], winners[3], winners[4]);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--matrix") {
        return seppia::test::run("placement_frontier", check_frontier);
    }
    return seppia::test::run("ledger_origins", [] {
        check_fill_balance();
        std::size_t count = 0;
        for (unsigned topology = 0; topology < 4; ++topology) {
            for (bool reverse : {false, true}) {
                for (int guard = 0; guard < 5; ++guard) count += check_scopes(topology, reverse, guard);
            }
        }
        SEPPIA_TEST_EQ(count, 2211840u);
        std::printf("tagged lifetimes=%zu\n", count);
    });
}
