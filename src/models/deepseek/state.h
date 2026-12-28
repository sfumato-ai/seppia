#pragma once

#include "cuda/arena.h"
#include "cuda/dma.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "kernels/attn/mla.h"
#include "kernels/common/slot_input.h"
#include "models/common/batch.h"
#include "models/common/elastic.h"
#include "models/common/graph.h"
#include "weights/host_table.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/kv_resident.h"
#include "models/common/pruned_head.h"
#include "models/common/step_graph.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/probe.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::draft {
class Drafter;
}

namespace seppia::models::deepseek {

inline constexpr int k_step_batch_tokens = 8;
inline constexpr int k_max_step_rows =
    k_max_active_slots > k_step_batch_tokens ? k_max_active_slots : k_step_batch_tokens;
inline constexpr uint32_t k_state_bundle_magic = 0x44534D4Cu;
inline constexpr uint32_t k_state_bundle_schema_version = 1u;
inline constexpr int32_t k_slot_meta_magic = static_cast<int32_t>(k_state_bundle_magic);
inline constexpr int32_t k_slot_meta_schema_version =
    static_cast<int32_t>(k_state_bundle_schema_version);

struct StepIn {
    std::array<int32_t, k_max_step_rows> tokens{};
    std::array<uint8_t, k_max_step_rows> image_mask{};
    std::array<int32_t, k_max_step_rows> pos{};
    std::array<int64_t, k_max_step_rows> pos64{};
    std::array<int32_t, k_max_step_rows> batch_slot_ids{};
    std::array<kernels::SlotInput, k_max_step_rows> slots{};
};
static_assert(std::is_trivially_copyable_v<StepIn>);
static_assert(!std::is_polymorphic_v<StepIn>);

struct StepOut {
    int32_t argmax_token = 0;
};
static_assert(std::is_trivially_copyable_v<StepOut>);
static_assert(!std::is_polymorphic_v<StepOut>);

struct RuntimeStateConfig {
    int max_ctx_tokens = 0;
    int max_batch = k_step_batch_tokens;
    int prefill_chunk_tokens = k_prefill_chunk_tokens;
    int max_slots = 1;
    int checkpoint_slots = 1;
    int max_kv_pages = 1;
    int init_mapped_pages = 1;
    int resident_pages = 0;
    std::size_t scratch_bytes = 0;
    std::size_t vram_floor_bytes = 0;
    std::optional<std::size_t> retry_vram_floor_bytes{};
    bool is_wddm = false;
};

struct KvSourceCache {
    int layer_id = -1;
    int ratio = 2;
    int rows_per_page = 8;
    int max_comp_rows = 0;
    std::size_t comp_page_stride_bytes = 0;
    std::size_t idx_page_stride_bytes = 0;
    std::vector<int> compress_lens;

    cuda::Heap compressed_kv_heap;
    cuda::Heap indexer_k_heap;

    cuda::DeviceBuffer state_kv;
    cuda::DeviceBuffer state_score;
    cuda::DeviceBuffer state_valid;
    cuda::DeviceBuffer scratch_kv;
    cuda::DeviceBuffer scratch_score;
    cuda::DeviceBuffer scratch_valid;
    cuda::DeviceBuffer verify_hist_kv;
    cuda::DeviceBuffer verify_hist_score;
    int verify_hist_cap = 0;
    cuda::DeviceBuffer compress_len_dev;
    cuda::DeviceBuffer post_compress_len_dev;
    cuda::DeviceBuffer comp_pos_i64_dev;

    void* compressed_kv_data() const noexcept { return compressed_kv_heap.base(); }
    void* indexer_k_data() const noexcept { return indexer_k_heap.base(); }

    kernels::attn::mla::CompressState compress_state_for_slot(int phys_slot, int dim,
                                                              bool record_verify = false) noexcept {
        const auto su = static_cast<std::size_t>(phys_slot);
        const auto du = static_cast<std::size_t>(dim);
        const std::size_t hist_off = su * static_cast<std::size_t>(verify_hist_cap) * du;
        return kernels::attn::mla::CompressState{
            .state_kv = static_cast<float*>(state_kv.data()) + su * du,
            .state_score = static_cast<float*>(state_score.data()) + su * du,
            .state_valid = static_cast<int32_t*>(state_valid.data()) + su,
            .dim = dim,
            .verify_hist_kv =
                record_verify ? (static_cast<float*>(verify_hist_kv.data()) + hist_off) : nullptr,
            .verify_hist_score =
                record_verify ? (static_cast<float*>(verify_hist_score.data()) + hist_off)
                              : nullptr,
            .verify_hist_cap = record_verify ? verify_hist_cap : 0,
        };
    }

    kernels::attn::mla::CompressState compress_state_base(int dim) noexcept {
        return kernels::attn::mla::CompressState{
            .state_kv = static_cast<float*>(state_kv.data()),
            .state_score = static_cast<float*>(state_score.data()),
            .state_valid = static_cast<int32_t*>(state_valid.data()),
            .dim = dim,
            .verify_hist_kv = nullptr,
            .verify_hist_score = nullptr,
            .verify_hist_cap = 0,
        };
    }
};

struct DraftCheckpoint {
    int start_pos = 0;
    int saved_count = 0;
    std::vector<int32_t> saved_recent_tokens;
    std::vector<int> saved_compress_lens;
    bool active = false;
};

struct RuntimeState {
    ModelConfig cfg{};
    Schedule schedule{};
    kernels::attn::mla::LatentKvFormat kv_fmt = kernels::attn::mla::LatentKvFormat::fp8_fp4;
    int page_tokens = 16;
    int max_ctx = 0;
    int max_batch = k_step_batch_tokens;
    int max_slots = 1;
    int checkpoint_slots = 1;
    int max_kv_pages = 1;
    int init_mapped_pages = 1;
    int mapped_kv_pages = 0;
    int max_pages_per_slot = 1;
    int step_rows_cap = k_step_batch_tokens;
    int prefill_chunk_tokens = k_prefill_chunk_tokens;
    int ring_slots = k_window_ring_slots;
    std::size_t window_slot_stride_bytes = 0;
    int l20_block_mask_stride = 0;
    uint32_t kv_generation = 0;

    cuda::VmmReservoir kv_reservoir;
    std::unique_ptr<model::KvResident> kv_resident;

    std::vector<cuda::DeviceBuffer> window_rings;
    std::vector<KvSourceCache> kv_sources;
    std::vector<EngramStageBuffer> engram_stages;

    cuda::OwnedStream side_stream;
    cuda::DeviceBuffer side_q8_workspace;
    cuda::Event fork_ev;
    cuda::Event join_ev;
    cuda::Event shared_fork_ev;
    cuda::OwnedStream engram_copy_stream;
    std::array<cuda::Event, k_default_engram_layers.size()> engram_ready_ev;
    std::array<cuda::Event, k_default_engram_layers.size()> engram_consumed_ev;
    std::array<bool, k_default_engram_layers.size()> engram_consumed_armed{};
    weights::HostTablePrefetchWorker engram_worker;

    cuda::Arena scratch;
    cuda::Arena prefill_io_arena;
    cuda::DeviceBuffer block_tables_dev;
    model::StepIo<StepIn, StepOut> step_io;
    cuda::DeviceBuffer step_in_dev;
    cuda::DeviceBuffer step_out_dev;
    cuda::DeviceBuffer taps_dev;
    cuda::DeviceBuffer logits_dev;
    cuda::DeviceBuffer ckpt_logits_dev;
    cuda::DeviceBuffer carry_x_dev;
    cuda::DeviceBuffer carry_pre_dev;
    cuda::DeviceBuffer l20_block_mask_dev;
    cuda::DeviceBuffer draft_win_backup;
    std::vector<DraftCheckpoint> draft_ckpts;
    cuda::PinnedHost host_top_idx_pinned;
    std::vector<int32_t> host_top_idx_fallback;
    cuda::PinnedHost host_slot_idx_pinned;
    std::vector<int32_t> host_slot_idx_fallback;
    cuda::PinnedHost nvme_wave_stage_pinned;
    cuda::Event nvme_wave_stage_done;
    bool nvme_wave_stage_busy = false;
    bool nvme_wave_stage_tried = false;
    cuda::DeviceBuffer nvme_slot_idx_dev;
    model::StepGraphCache<std::monostate, 128> graphs;
    model::PrunedHead pruned_head;

    model::KvSlots slots;
    std::vector<std::vector<int32_t>> slot_recent_tokens;
    Stream main_stream = nullptr;
    bool kv_fallback_noted = false;

    RuntimeState(const ModelConfig& cfg, const Schedule& sched, kv::Format req_fmt,
                 const RuntimeStateConfig& state_cfg, Stream main_stream);
    ~RuntimeState() noexcept;
    RuntimeState(const RuntimeState&) = delete;
    RuntimeState& operator=(const RuntimeState&) = delete;

    StepIn* step_in_ptr() const noexcept { return static_cast<StepIn*>(step_in_dev.data()); }
    StepOut* step_out_ptr() const noexcept { return static_cast<StepOut*>(step_out_dev.data()); }
    int total_slots() const noexcept { return max_slots + checkpoint_slots; }
    int resolve_phys_slot(SlotRef ref) const { return slots.resolve_phys_slot(ref); }
    void* window_ring_ptr(int layer, int phys_slot) const noexcept;
    const int32_t* slot_block_table_dev(int slot_id) const noexcept;
    bool slot_has_pages(int slot_id) const noexcept;
    bool kv_resident_active() const noexcept { return kv_resident && kv_resident->is_active(); }

    void reserve_engram_stages(std::span<const std::size_t> row_bytes_per_table);
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids, Stream stream);
    void set_slot_page(int32_t slot_id, int32_t logical_page, int32_t physical_page, Stream stream);
    void ensure_default_pages(int32_t slot_id, int needed_tokens, Stream stream);
    void copy_slot(SlotRef dst, SlotRef src, Stream stream);
    void copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages,
                       Stream stream);
    void save_draft_checkpoint(int slot_id, int start_pos, int count, Stream stream);
    void rollback_draft_checkpoint(int slot_id, int start_pos, int total_verified, int n_accepted,
                                   Stream stream);

    int grow_kv_pages(int target_pages, int min_target_pages, std::size_t vram_floor_bytes,
                      std::optional<std::size_t> retry_vram_floor_bytes, bool is_wddm,
                      models::Model* model, draft::Drafter* drafter, Stream stream);
    int shrink_kv_pages(int target_pages, bool release_to_driver, std::size_t vram_floor_bytes,
                        std::optional<std::size_t> retry_vram_floor_bytes, bool is_wddm,
                        models::Model* model, draft::Drafter* drafter, Stream stream);

    bool describe_state_bundle(std::span<const int32_t> page_ids,
                               std::optional<SlotRef> state_slot, std::size_t host_mirror_bytes,
                               StateBundle& out_bundle) const;
    bool apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata, Stream stream);

    int32_t* host_top_idx_buf(std::size_t count);
    int32_t* host_slot_idx_buf(std::size_t count);
    void stage_nvme_wave_h2d(void* dev_dst, const void* host_src, std::size_t bytes,
                             Stream stream);

    void reset_slot_family(int32_t slot_id, Stream stream);
    void reset_slot(int32_t slot_id, Stream stream);
    void reset(Stream stream);
    void clear_graphs(Stream stream) noexcept { graphs.clear(stream); }
};

}  // namespace seppia::models::deepseek
