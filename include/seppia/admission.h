#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace seppia::admission {
inline namespace v084 {

enum class ResourceKind : uint8_t {
    device, process, ram, pageable, file, commit, cgroup, pin, disk, descriptors, address, graph_keys,
};

struct Resource {
    ResourceKind kind = ResourceKind::device;
    int id = 0;
    bool operator==(const Resource&) const = default;
};

struct Shortfall {
    std::size_t physical_shortfall_bytes = 0;
    std::size_t ownership_shortfall_bytes = 0;
};

struct Account {
    std::size_t free_bytes = 0;
    std::size_t floor_bytes = 0;
    std::size_t owned_bytes = 0;
    std::optional<std::size_t> cap_bytes{};
    std::size_t pending_bytes = 0;
    std::size_t pending_owned_bytes = 0;
    std::size_t charged_bytes = 0;
    std::size_t returned_bytes = 0;
    std::size_t observed_used_bytes = 0;

    [[nodiscard]] Shortfall check(std::size_t physical_bytes, std::size_t ownership_bytes) const;
    [[nodiscard]] std::size_t headroom_bytes(std::size_t extra_floor_bytes = 0) const noexcept;
};

struct Limit {
    Resource resource;
    Account account;
    bool is_resolved = true;
    bool is_unified_memory = false;
};

constexpr bool applies(const Limit& source, Resource scope) noexcept {
    if (source.resource == scope) return true;
    if (source.resource.kind != ResourceKind::device) return false;
    if (scope.kind == ResourceKind::process) return source.resource.id == scope.id;
    return source.is_unified_memory && scope.id == 0 &&
           (scope.kind == ResourceKind::ram || scope.kind == ResourceKind::commit ||
            scope.kind == ResourceKind::cgroup);
}

}  // namespace v084
}  // namespace seppia::admission
