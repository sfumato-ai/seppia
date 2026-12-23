#pragma once

#include <type_traits>

namespace seppia::gpu {
inline namespace v084 {

struct PoolConfig {
    int max_slots = 1;
    int reserved_kv_pages = 0;
    int initial_kv_pages = 0;
    int checkpoint_slots = 0;
    int max_spec_verify_rows = 0;
    int ctx_tokens = 0;
    int neural_slots = 0;
    int suffix_slots = 0;
    int prefill_chunk_tokens = 0;

    constexpr bool operator==(const PoolConfig&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<PoolConfig>);
static_assert(!std::is_polymorphic_v<PoolConfig>);

}  // namespace v084
}  // namespace seppia::gpu
