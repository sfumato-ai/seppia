#pragma once

#include "kernels/common/slot_input.h"
#include "seppia/memory_cost.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn {

inline constexpr int k_kv_resident_slab_pages = vram::k_kv_resident_slab_pages;
inline constexpr int k_kv_resident_page_tokens = 16;
inline constexpr int32_t k_kv_resident_absent = -1;
inline constexpr int32_t k_kv_resident_pending = -2;
inline constexpr int k_kv_resident_max_runs = 3;
inline constexpr int k_kv_resident_min_pages_floor = 1024;
inline constexpr int k_kv_resident_max_plan_spans = 4096;
inline constexpr int k_kv_resident_plan_max_pages = 131072;

constexpr int kv_resident_min_max_misses(int max_step_rows, int max_selected_blocks_per_row,
                                         int resident_pages) noexcept {
    if (max_step_rows <= 0) return 0;
    const int pages_per_row =
        (max_selected_blocks_per_row > 0 ? max_selected_blocks_per_row : 0) + 2;
    const std::int64_t raw =
        static_cast<std::int64_t>(max_step_rows) * static_cast<std::int64_t>(pages_per_row);
    if (resident_pages > 0 && raw > static_cast<std::int64_t>(resident_pages)) {
        return resident_pages;
    }
    return static_cast<int>(raw);
}

constexpr int kv_resident_min_resident_pages(int max_active_slots,
                                             int max_selected_blocks_per_row) noexcept {
    const int pages_per_row =
        (max_selected_blocks_per_row > 0 ? max_selected_blocks_per_row : 0) + 2;
    const std::int64_t need =
        static_cast<std::int64_t>(max_active_slots > 0 ? max_active_slots : 1) *
        static_cast<std::int64_t>(pages_per_row);
    return need > k_kv_resident_min_pages_floor ? static_cast<int>(need)
                                                : k_kv_resident_min_pages_floor;
}

struct KvResidentMap {
    int32_t* page_table = nullptr;
    int32_t* slot_to_hpid = nullptr;
    uint32_t* used_bits = nullptr;
    uint32_t* slot_pin_epoch = nullptr;
    uint32_t* clock_hand = nullptr;
    uint32_t* step_epoch = nullptr;
    int32_t* miss_hpids = nullptr;
    int32_t* miss_vslots = nullptr;
    uint32_t* miss_count = nullptr;
    uint32_t* overflow_flag = nullptr;
    uint64_t* hit_count = nullptr;
    uint64_t* miss_total = nullptr;
    uint64_t* overflow_total = nullptr;
    int reserved_max_pages = 0;
    int resident_pages = 0;
    int max_misses = 0;
};
static_assert(std::is_trivially_copyable_v<KvResidentMap>);
static_assert(!std::is_polymorphic_v<KvResidentMap>);

struct KvResidentResolve {
    KvResidentMap map{};
    const SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    const int32_t* selected_blocks = nullptr;
    int top_blocks = 0;
    int sparse_block_tokens = 4;
    int page_tokens = k_kv_resident_page_tokens;
    bool read_only_verify = false;
};
static_assert(std::is_trivially_copyable_v<KvResidentResolve>);
static_assert(!std::is_polymorphic_v<KvResidentResolve>);

struct KvResidentRun {
    void* vram_base = nullptr;
    std::size_t vram_page_stride_bytes = 0;
    std::size_t host_slab_offset_bytes = 0;
    std::size_t host_page_stride_bytes = 0;
    std::size_t copy_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvResidentRun>);
static_assert(!std::is_polymorphic_v<KvResidentRun>);

template <int NRuns>
struct FlatRuns {
    KvResidentRun run[NRuns]{};
};
static_assert(std::is_trivially_copyable_v<FlatRuns<k_kv_resident_max_runs>>);
static_assert(!std::is_polymorphic_v<FlatRuns<k_kv_resident_max_runs>>);

struct KvResidentCopy {
    KvResidentMap map{};
    const uint64_t* d_chunks = nullptr;
    int slab_pages = k_kv_resident_slab_pages;
    int num_runs = 0;
    KvResidentRun runs[k_kv_resident_max_runs]{};
    int copy_ctas = 0;
};
static_assert(std::is_trivially_copyable_v<KvResidentCopy>);
static_assert(!std::is_polymorphic_v<KvResidentCopy>);

struct KvResidentStageRun {
    const void* vram_base = nullptr;
    std::size_t vram_page_stride_bytes = 0;
    std::size_t host_slab_offset_bytes = 0;
    std::size_t host_page_stride_bytes = 0;
    void* stage_base = nullptr;
    std::size_t stage_page_stride_bytes = 0;
    std::size_t copy_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvResidentStageRun>);
static_assert(!std::is_polymorphic_v<KvResidentStageRun>);

template <int NRuns>
struct FlatStageRuns {
    KvResidentStageRun run[NRuns]{};
};
static_assert(std::is_trivially_copyable_v<FlatStageRuns<k_kv_resident_max_runs>>);
static_assert(!std::is_polymorphic_v<FlatStageRuns<k_kv_resident_max_runs>>);

struct KvResidentStagePrefill {
    const int32_t* hpids = nullptr;
    int num_pages = 0;
    const int32_t* res_table = nullptr;
    int reserved_max_pages = 0;
    const uint64_t* d_chunks = nullptr;
    int slab_pages = k_kv_resident_slab_pages;
    int num_runs = 0;
    KvResidentStageRun runs[k_kv_resident_max_runs]{};
    int stage_ctas = 0;
};
static_assert(std::is_trivially_copyable_v<KvResidentStagePrefill>);
static_assert(!std::is_polymorphic_v<KvResidentStagePrefill>);

void kv_resident_reset(const KvResidentMap& map, Stream stream);
void kv_resident_invalidate(const KvResidentMap& map, const int32_t* hpids_dev, int count,
                            Stream stream);
void kv_resident_resolve(const KvResidentResolve& args, Stream stream);
void kv_resident_copy(const KvResidentCopy& args, Stream stream);
struct KvResidentPlanSpans {
    const int32_t* selected_blocks = nullptr;
    int num_rows = 0;
    int top_blocks = 0;
    int pos0 = 0;
    int domain_pages = 0;
    int sparse_block_tokens = 4;
    int page_tokens = k_kv_resident_page_tokens;
    int max_span_pages = 0;
    int row_align = 8;
    int32_t* out_span_ends = nullptr;
    int32_t* out_num_spans = nullptr;
    int max_out_spans = k_kv_resident_max_plan_spans;
};
static_assert(std::is_trivially_copyable_v<KvResidentPlanSpans>);
static_assert(!std::is_polymorphic_v<KvResidentPlanSpans>);

void kv_resident_stage_prefill(const KvResidentStagePrefill& args, Stream stream);
void kv_resident_plan_prefill_spans(const KvResidentPlanSpans& args, Stream stream);

}  // namespace seppia::kernels::attn
