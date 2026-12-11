#include "models/qwen4/placement.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace seppia::models::qwen4::moe_host {
namespace {

std::size_t offload_target(std::span<const std::size_t> expert_bytes, std::size_t resident_bytes,
                           std::size_t budget_bytes,
                           std::optional<std::size_t> host_request_bytes) {
    if (host_request_bytes.has_value()) return *host_request_bytes;
    if (budget_bytes == 0) return 0;
    const std::size_t need =
        std::accumulate(expert_bytes.begin(), expert_bytes.end(), resident_bytes);
    return need > budget_bytes ? need - budget_bytes : 0;
}

std::size_t per_expert(std::size_t layer_bytes, int experts) noexcept {
    const auto e = static_cast<std::size_t>(experts);
    return (layer_bytes + e - 1) / e;
}

std::vector<std::size_t> select_backed(std::span<const std::size_t> expert_bytes,
                                       std::size_t required_offload, bool has_request,
                                       std::size_t max_host_pin_bytes, std::size_t& backed_total) {
    std::size_t pin_cap = max_host_pin_bytes;
    if (has_request) {
        std::size_t min_needed = 0;
        for (std::size_t i = expert_bytes.size(); i-- > 0;) {
            const std::size_t b = expert_bytes[i];
            if (b == 0) continue;
            min_needed += b;
            if (min_needed >= required_offload) break;
        }
        const std::size_t two_target =
            required_offload <= (std::numeric_limits<std::size_t>::max() / 2)
                ? required_offload * 2
                : std::numeric_limits<std::size_t>::max();
        pin_cap = std::min(max_host_pin_bytes, std::max(min_needed, two_target));
    }

    std::vector<std::size_t> indices;
    indices.reserve(expert_bytes.size());
    backed_total = 0;
    for (std::size_t i = expert_bytes.size(); i-- > 0;) {
        const std::size_t b = expert_bytes[i];
        if (b > 0 && b <= pin_cap - backed_total) {
            indices.push_back(i);
            backed_total += b;
        }
    }
    std::reverse(indices.begin(), indices.end());
    return indices;
}

}  // namespace

Plan plan(std::span<const std::size_t> expert_bytes, int experts, int min_slots,
          std::size_t resident_bytes, std::size_t budget_bytes,
          std::optional<std::size_t> host_request_bytes, std::size_t max_host_pin_bytes) {
    Plan p;
    p.experts = experts;
    p.slots.assign(expert_bytes.size(), experts);
    const std::size_t target =
        offload_target(expert_bytes, resident_bytes, budget_bytes, host_request_bytes);
    p.target_bytes = target;
    if (target == 0 || experts <= 1) return p;

    const std::size_t total =
        std::accumulate(expert_bytes.begin(), expert_bytes.end(), std::size_t{0});
    if (total == 0) return p;

    const std::size_t required_offload = std::min(target, total);
    std::size_t backed_total = 0;
    const std::vector<std::size_t> backed_indices = select_backed(
        expert_bytes, required_offload, host_request_bytes.has_value(), max_host_pin_bytes,
        backed_total);
    if (backed_total < required_offload) {
        p.infeasible = true;
        return p;
    }

    std::size_t per_slot_sum = 0;
    for (const std::size_t i : backed_indices) {
        per_slot_sum += per_expert(expert_bytes[i], experts);
    }

    const std::size_t keep = backed_total > target ? backed_total - target : 0;
    const int uniform = static_cast<int>(
        std::min<std::size_t>(keep / per_slot_sum, static_cast<std::size_t>(experts - 1)));
    const int floor_slots = std::clamp(min_slots, 1, experts - 1);

    std::size_t kept = 0;
    for (const std::size_t i : backed_indices) {
        const std::size_t b = expert_bytes[i];
        const std::size_t slot_bytes = per_expert(b, experts);
        int s = uniform;
        if (uniform < floor_slots) {
            const std::size_t cost = static_cast<std::size_t>(floor_slots) * slot_bytes;
            s = kept + cost <= keep ? floor_slots : 0;
        }
        p.slots[i] = s;
        const std::size_t pool = static_cast<std::size_t>(s) * slot_bytes;
        kept += pool;
        p.host_bytes += b > pool ? b - pool : 0;
        p.backed_bytes += b;
        if (s == 0) {
            ++p.host_layers;
        } else {
            ++p.cache_layers;
        }
    }
    return p;
}

}  // namespace seppia::models::qwen4::moe_host
