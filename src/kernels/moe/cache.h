#pragma once

#include "kernels/moe/cache_host.h"
#include "kernels/moe/moe.h"
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::cache {

void seed(const Table& t, cudaStream_t stream);
void resize(Table& t, int live_slots, cudaStream_t stream);
void remap(const Table& t, const int32_t* idx, int n, int32_t* out, cudaStream_t stream,
           bool enable_pdl = false);
void split_tiles(const Table& t, const RouteWork& work, TileDesc* hit_tiles, int32_t* hit_n,
                 TileDesc* miss_tiles, int32_t* miss_n, int32_t* miss_experts, int32_t* miss_exp_n,
                 cudaStream_t stream);
void split_tiles_by_slot_map(const int32_t* slot_table_dev, const int32_t* miss_slot_map_dev,
                             int experts, const RouteWork& work, TileDesc* hit_tiles,
                             int32_t* hit_n, TileDesc* miss_tiles, int32_t* miss_n,
                             cudaStream_t stream);
void filter_miss_tiles_wave(const RouteWork& miss_work, int wave_start, int wave_slots,
                            TileDesc* wave_tiles, int32_t* wave_n, cudaStream_t stream);
void stage_batch(int experts, const TileDesc* miss_tiles, const int32_t* miss_n,
                 const int32_t* miss_experts, const int32_t* miss_exp_n, int start, int cap,
                 TileDesc* out_tiles, int32_t* out_n, int32_t* batch_count,
                 const StagePlanes& stage, int sms, cudaStream_t stream);
void fill(const Table& t, int sms, cudaStream_t stream, bool enable_pdl = false);
void fill_split(const Table& t, int sms, cudaStream_t stream, cudaStream_t aux,
                cudaEvent_t up_ready, cudaEvent_t down_ready);

}  // namespace seppia::kernels::moe::cache
