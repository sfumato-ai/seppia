#include "core/fault.h"

#include <limits>
#include <mutex>
#include <vector>

namespace seppia::fault::detail {

std::atomic<uint64_t> g_active_mask{0};

namespace {

struct Slot {
    std::atomic<uint64_t> active{0};
    std::atomic<uint64_t> skip_remaining{0};
    std::atomic<uint64_t> triggers_remaining{0};
    std::atomic<uint64_t> byte_limit{0};
    std::atomic<int64_t> param{0};
    std::atomic<uint64_t> thread_filter{0};
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> triggers{0};
};

struct SavedEntry {
    uint64_t token = 0;
    Rule rule{};
    uint64_t thread_filter = 0;
};

std::array<Slot, k_point_count> g_slots{};
std::mutex g_install_mu;
std::array<std::vector<SavedEntry>, k_point_count> g_stacks{};
std::atomic<uint64_t> g_next_token{1};
std::atomic<uint64_t> g_next_tid{1};

uint64_t current_thread_token() noexcept {
    thread_local const uint64_t tid = g_next_tid.fetch_add(1, std::memory_order_relaxed);
    return tid;
}

void publish_top_locked(std::size_t idx) noexcept {
    Slot& slot = g_slots[idx];
    const auto& stack = g_stacks[idx];
    if (stack.empty()) {
        slot.active.store(0, std::memory_order_release);
        slot.thread_filter.store(0, std::memory_order_release);
        slot.byte_limit.store(0, std::memory_order_release);
        slot.param.store(0, std::memory_order_release);
        slot.skip_remaining.store(0, std::memory_order_release);
        slot.triggers_remaining.store(0, std::memory_order_release);
        g_active_mask.fetch_and(~(uint64_t{1} << idx), std::memory_order_release);
        return;
    }
    const SavedEntry& top = stack.back();
    const uint64_t max_tr =
        top.rule.max_triggers == 0 ? std::numeric_limits<uint64_t>::max() : top.rule.max_triggers;
    slot.skip_remaining.store(top.rule.trigger_after_hits, std::memory_order_release);
    slot.triggers_remaining.store(max_tr, std::memory_order_release);
    slot.byte_limit.store(static_cast<uint64_t>(top.rule.byte_limit), std::memory_order_release);
    slot.param.store(top.rule.param, std::memory_order_release);
    slot.thread_filter.store(top.thread_filter, std::memory_order_release);
    slot.active.store(1, std::memory_order_release);
    g_active_mask.fetch_or(uint64_t{1} << idx, std::memory_order_release);
}

bool try_decrement_nonzero(std::atomic<uint64_t>& counter) noexcept {
    uint64_t cur = counter.load(std::memory_order_acquire);
    while (cur > 0) {
        if (counter.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

}  // namespace

bool eval_slow(Point point, std::size_t bytes, int64_t* out_param) noexcept {
    const auto idx = static_cast<std::size_t>(point);
    if (idx >= k_point_count) return false;
    Slot& slot = g_slots[idx];
    if (slot.active.load(std::memory_order_acquire) == 0) return false;

    const uint64_t tf = slot.thread_filter.load(std::memory_order_acquire);
    if (tf != 0 && tf != current_thread_token()) return false;

    const uint64_t limit = slot.byte_limit.load(std::memory_order_acquire);
    if (limit > 0 && static_cast<uint64_t>(bytes) <= limit) return false;

    slot.hits.fetch_add(1, std::memory_order_relaxed);
    if (try_decrement_nonzero(slot.skip_remaining)) return false;

    const uint64_t rem = slot.triggers_remaining.load(std::memory_order_acquire);
    if (rem != std::numeric_limits<uint64_t>::max()) {
        if (!try_decrement_nonzero(slot.triggers_remaining)) return false;
    }

    slot.triggers.fetch_add(1, std::memory_order_relaxed);
    if (out_param != nullptr) {
        *out_param = slot.param.load(std::memory_order_acquire);
    }
    return true;
}

uint64_t install_rule(const Rule& rule) noexcept {
    const auto idx = static_cast<std::size_t>(rule.point);
    if (idx >= k_point_count) return 0;
    const uint64_t token = g_next_token.fetch_add(1, std::memory_order_relaxed);
    const uint64_t tf = rule.thread_local_only ? current_thread_token() : 0;
    std::lock_guard lock(g_install_mu);
    g_stacks[idx].push_back(SavedEntry{token, rule, tf});
    publish_top_locked(idx);
    return token;
}

void uninstall_rule(Point point, uint64_t token) noexcept {
    const auto idx = static_cast<std::size_t>(point);
    if (idx >= k_point_count || token == 0) return;
    std::lock_guard lock(g_install_mu);
    auto& stack = g_stacks[idx];
    for (std::size_t i = stack.size(); i > 0; --i) {
        if (stack[i - 1].token == token) {
            stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(i - 1));
            break;
        }
    }
    publish_top_locked(idx);
}

Stats point_stats(Point point) noexcept {
    const auto idx = static_cast<std::size_t>(point);
    if (idx >= k_point_count) return {};
    const Slot& slot = g_slots[idx];
    return Stats{
        slot.hits.load(std::memory_order_relaxed),
        slot.triggers.load(std::memory_order_relaxed),
    };
}

}  // namespace seppia::fault::detail
