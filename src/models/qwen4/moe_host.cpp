#include "models/qwen4/moe_host.h"

#include <algorithm>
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

}  // namespace

Plan plan(std::span<const std::size_t> expert_bytes, int experts, int min_slots,
          std::size_t resident_bytes, std::size_t budget_bytes,
          std::optional<std::size_t> host_request_bytes) {
    Plan p;
    p.experts = experts;
    p.slots.assign(expert_bytes.size(), experts);
    const std::size_t target =
        offload_target(expert_bytes, resident_bytes, budget_bytes, host_request_bytes);
    if (target == 0 || experts <= 1) return p;

    std::size_t total = 0;
    std::size_t per_slot_sum = 0;
    for (const std::size_t b : expert_bytes) {
        total += b;
        if (b > 0) per_slot_sum += per_expert(b, experts);
    }
    if (per_slot_sum == 0) return p;
    const std::size_t keep = total > target ? total - target : 0;
    const int uniform = static_cast<int>(
        std::min<std::size_t>(keep / per_slot_sum, static_cast<std::size_t>(experts - 1)));
    const int floor_slots = std::clamp(min_slots, 1, experts - 1);

    std::size_t kept = 0;
    for (std::size_t i = 0; i < expert_bytes.size(); ++i) {
        const std::size_t b = expert_bytes[i];
        if (b == 0) continue;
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
        if (s == 0) {
            ++p.host_layers;
        } else {
            ++p.cache_layers;
        }
    }
    return p;
}

}  // namespace seppia::models::qwen4::moe_host
