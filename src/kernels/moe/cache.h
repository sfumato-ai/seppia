#pragma once

#include "core/bump.h"
#include "kernels/moe/moe.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace seppia::kernels::moe::cache {

inline constexpr int k_ctl_words = 4;
inline constexpr int k_max_experts = 1024;
inline constexpr int k_max_planes = 6;
inline constexpr int k_max_stage_planes = 4;

struct Plane {
    const std::byte* src = nullptr;
    std::byte* dst = nullptr;
    std::size_t stride_bytes = 0;
};

struct StagePlanes {
    Plane planes[k_max_stage_planes]{};
    int plane_count = 0;
};

struct Stats {
    unsigned long long hits = 0;
    unsigned long long misses = 0;
};

struct Table {
    int32_t* expert_slot = nullptr;
    int32_t* slot_expert = nullptr;
    uint32_t* slot_stamp = nullptr;
    int32_t* job_slot = nullptr;
    int32_t* job_expert = nullptr;
    uint32_t* ctl = nullptr;
    Stats* stats = nullptr;
    int experts = 0;
    int slots = 0;
    int live_slots = 0;
    int fetch_scratch_slots = 0;
    int min_occupied_slots = 0;
    bool has_remapped = false;
    Plane planes[k_max_planes]{};
    int plane_count = 0;

    bool is_backed() const noexcept { return slots > 0 || fetch_scratch_slots > 0; }
    bool active() const noexcept {
        return is_backed() && (live_slots < experts || has_remapped || fetch_scratch_slots > 0);
    }
};

static_assert(std::is_trivially_copyable_v<Table>);
static_assert(std::is_trivially_copyable_v<StagePlanes>);

inline Table pack(Bump& b, int experts, int slots, int fetch, std::optional<int> initial = {}) {
    const int live = initial.value_or(slots);
    if (experts < 1 || experts > k_max_experts || slots < 0 || slots > experts || fetch < 0 ||
        (fetch && fetch >= experts - slots) || live < (fetch ? 0 : 1) || live > slots) {
        throw std::invalid_argument("invalid expert cache geometry");
    }
    const int storage = (std::max)(1, slots);
    Table t{};
    t.expert_slot = b.alloc<int32_t>(experts);
    t.slot_expert = b.alloc<int32_t>(storage);
    t.slot_stamp = b.alloc<uint32_t>(storage);
    t.job_slot = b.alloc<int32_t>(slots + fetch);
    t.job_expert = b.alloc<int32_t>(slots + fetch);
    t.ctl = b.alloc<uint32_t>(k_ctl_words);
    t.stats = b.alloc<Stats>(1);
    t.experts = experts;
    t.slots = slots;
    t.live_slots = live;
    t.fetch_scratch_slots = fetch;
    t.min_occupied_slots = live;
    t.has_remapped = live < experts || fetch > 0;
    return t;
}

inline std::size_t bytes(int experts, int slots, int fetch = 0) {
    auto b = Bump::measure();
    pack(b, experts, slots, fetch);
    return b.used_bytes();
}

inline Table bind(void* base, int experts, int slots, int fetch = 0,
                  std::optional<int> initial = {}) {
    auto b = Bump::over(base, bytes(experts, slots, fetch));
    auto t = pack(b, experts, slots, fetch, initial);
    if (b.used_bytes() != b.limit) throw std::logic_error("expert table extent changed");
    return t;
}

void seed(const Table& t, Stream stream);
void resize(Table& t, int live_slots, Stream stream);
void remap(const Table& t, const int32_t* idx, int n, int32_t* out, Stream stream,
           bool enable_pdl = false);
void split_tiles(const Table& t, const RouteWork& work, TileArgs* hit_tiles, int32_t* hit_n,
                 TileArgs* miss_tiles, int32_t* miss_n, int32_t* miss_experts, int32_t* miss_exp_n,
                 Stream stream);
void split_tiles_by_slot_map(const int32_t* slot_table_dev, const int32_t* miss_slot_map_dev,
                             int experts, const RouteWork& work, TileArgs* hit_tiles,
                             int32_t* hit_n, TileArgs* miss_tiles, int32_t* miss_n, Stream stream);
void filter_miss_tiles_wave(const RouteWork& miss_work, int wave_start, int wave_slots,
                            TileArgs* wave_tiles, int32_t* wave_n, Stream stream);
void stage_batch(int experts, const TileArgs* miss_tiles, const int32_t* miss_n,
                 const int32_t* miss_experts, const int32_t* miss_exp_n, int start, int cap,
                 TileArgs* out_tiles, int32_t* out_n, int32_t* batch_count,
                 const StagePlanes& stage, int sms, Stream stream);
void fill(const Table& t, int sms, Stream stream, bool enable_pdl = false);
void fill_split(const Table& t, int sms, Stream stream, Stream aux, Event up_ready,
                Event down_ready);

}  // namespace seppia::kernels::moe::cache
