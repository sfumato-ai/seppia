#include "models/qwen4/moe_host.h"

#include <numeric>

namespace seppia::models::qwen4::moe_host {

Plan plan(std::span<const std::size_t> expert_bytes, std::size_t resident_bytes,
          std::size_t budget_bytes, std::optional<std::size_t> host_request_bytes) {
    Plan p;
    p.on_host.assign(expert_bytes.size(), 0);
    std::size_t target = 0;
    if (host_request_bytes.has_value()) {
        target = *host_request_bytes;
    } else if (budget_bytes > 0) {
        const std::size_t need = std::accumulate(expert_bytes.begin(), expert_bytes.end(),
                                                 resident_bytes);
        target = need > budget_bytes ? need - budget_bytes : 0;
    }
    for (std::size_t i = expert_bytes.size(); i-- > 0 && p.host_bytes < target;) {
        if (expert_bytes[i] == 0) continue;
        p.on_host[i] = 1;
        p.host_bytes += expert_bytes[i];
        ++p.host_layers;
    }
    return p;
}

}  // namespace seppia::models::qwen4::moe_host
