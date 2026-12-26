#pragma once

#include "seppia/expert_types.h"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::routing {

struct alignas(16) TileArgs {
    int32_t expert = 0;
    int32_t pair_begin = 0;
    int32_t pairs = 0;
    int32_t pad = 0;
};

struct RouteWork {
    int32_t* counts = nullptr;
    int32_t* tiles_n = nullptr;
    TileArgs* tiles = nullptr;
    int32_t* pair_token = nullptr;
    int32_t* pair_dst = nullptr;
    int max_tiles = 0;
    int tile_rows = 0;
    MoeShape shape{};
};

static_assert(sizeof(TileArgs) == 16 && alignof(TileArgs) == 16);
static_assert(std::is_trivially_copyable_v<TileArgs>);
static_assert(std::is_trivially_copyable_v<RouteWork>);

}  // namespace seppia::kernels::routing
