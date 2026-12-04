#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::qwen4::moe_host {

struct Plan {
    std::vector<uint8_t> on_host;
    std::size_t host_bytes = 0;
    int host_layers = 0;

    bool is_host(int layer) const noexcept {
        return layer >= 0 && static_cast<std::size_t>(layer) < on_host.size() &&
               on_host[static_cast<std::size_t>(layer)] != 0;
    }
};

Plan plan(std::span<const std::size_t> expert_bytes, std::size_t resident_bytes,
          std::size_t budget_bytes, std::optional<std::size_t> host_request_bytes);

}  // namespace seppia::models::qwen4::moe_host
