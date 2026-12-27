#include "core/fault.h"

#include <limits>
#include <mutex>
#include <vector>

namespace seppia::fault::detail {

std::atomic<uint64_t> g_active_mask{0};

namespace {

struct SavedEntry {
    uint64_t token = 0;
    Rule rule{};
    uint64_t thread_filter = 0;
    uint64_t skip_remaining = 0;
    uint64_t triggers_remaining = 0;
};

std::mutex g_install_mu;
std::array<std::vector<SavedEntry>, k_point_count> g_stacks{};
std::array<Stats, k_point_count> g_stats{};
std::atomic<uint64_t> g_next_token{1};
std::atomic<uint64_t> g_next_tid{1};

uint64_t current_thread_token() noexcept {
    thread_local const uint64_t tid = g_next_tid.fetch_add(1, std::memory_order_relaxed);
    return tid;
}

void sync_mask_locked(std::size_t idx) noexcept {
    const uint64_t bit = uint64_t{1} << idx;
    if (g_stacks[idx].empty()) {
        g_active_mask.fetch_and(~bit, std::memory_order_release);
    } else {
        g_active_mask.fetch_or(bit, std::memory_order_release);
    }
}

}  // namespace

bool eval_slow(Point point, std::size_t bytes, int64_t* out_param) noexcept {
    const auto idx = static_cast<std::size_t>(point);
    if (idx >= k_point_count) return false;
    const uint64_t tid = current_thread_token();
    std::lock_guard lock(g_install_mu);
    auto& stack = g_stacks[idx];
    for (std::size_t i = stack.size(); i > 0; --i) {
        SavedEntry& entry = stack[i - 1];
        if (entry.thread_filter != 0 && entry.thread_filter != tid) continue;
        if (entry.rule.byte_limit > 0 && bytes <= entry.rule.byte_limit) return false;

        ++g_stats[idx].hits;
        if (entry.skip_remaining > 0) {
            --entry.skip_remaining;
            return false;
        }
        if (entry.triggers_remaining != std::numeric_limits<uint64_t>::max()) {
            if (entry.triggers_remaining == 0) return false;
            --entry.triggers_remaining;
        }
        ++g_stats[idx].triggers;
        if (out_param != nullptr) {
            *out_param = entry.rule.param;
        }
        return true;
    }
    return false;
}

uint64_t install_rule(const Rule& rule) noexcept {
    const auto idx = static_cast<std::size_t>(rule.point);
    if (idx >= k_point_count) return 0;
    const uint64_t token = g_next_token.fetch_add(1, std::memory_order_relaxed);
    const uint64_t tf = rule.thread_local_only ? current_thread_token() : 0;
    const uint64_t max_tr =
        rule.max_triggers == 0 ? std::numeric_limits<uint64_t>::max() : rule.max_triggers;
    std::lock_guard lock(g_install_mu);
    g_stacks[idx].push_back(SavedEntry{token, rule, tf, rule.trigger_after_hits, max_tr});
    sync_mask_locked(idx);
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
    sync_mask_locked(idx);
}

Stats point_stats(Point point) noexcept {
    const auto idx = static_cast<std::size_t>(point);
    if (idx >= k_point_count) return {};
    std::lock_guard lock(g_install_mu);
    return g_stats[idx];
}

}  // namespace seppia::fault::detail
