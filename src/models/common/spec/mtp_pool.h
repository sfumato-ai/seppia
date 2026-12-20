#pragma once

#include "core/arena.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/common/slot_input.h"
#include "models/common/spec/window.h"
#include "seppia/draft.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models {

inline constexpr int k_mtp_staging_max_steps = 7;

struct MtpSlotView {
    void* kv_k = nullptr;
    void* kv_v = nullptr;
    void* kv_aux = nullptr;
    void* extra_plane = nullptr;
    uint16_t* pending_h_bf16 = nullptr;
    MtpWindow window{};
    int pending_h_pos = -1;
    int base_page = 0;
};
static_assert(!std::is_polymorphic_v<MtpSlotView>);

class MtpSlotPool {
  public:
    MtpSlotPool() = default;
    MtpSlotPool(const MtpSlotPool&) = delete;
    MtpSlotPool& operator=(const MtpSlotPool&) = delete;
    MtpSlotPool(MtpSlotPool&&) noexcept = default;
    MtpSlotPool& operator=(MtpSlotPool&&) noexcept = default;

    void init(const MtpSlotPoolSpec& spec, int requested_slots, std::size_t usable_vram_bytes,
              Stream stream);
    void reset_slot(int32_t slot_id, Stream stream) noexcept;
    void zero_slot_kv(int32_t slot_id, Stream stream);
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, const uint16_t* last_h_bf16_dev,
                            Stream stream);

    bool initialized() const noexcept { return initialized_; }
    int slot_count() const noexcept { return slot_count_; }
    draft::SlotCaps slot_caps() const noexcept { return caps_; }
    const MtpSlotPoolSpec& spec() const noexcept { return spec_; }
    MtpSlotView& slot(int32_t slot_id) noexcept {
        return slots_[static_cast<std::size_t>(slot_id)];
    }
    const MtpSlotView& slot(int32_t slot_id) const noexcept {
        return slots_[static_cast<std::size_t>(slot_id)];
    }

    void* kv_k_slab() const noexcept { return kv_k_slab_; }
    void* kv_v_slab() const noexcept { return kv_v_slab_; }
    void* kv_aux_slab() const noexcept { return kv_aux_slab_; }
    void* extra_plane_slab() const noexcept { return extra_plane_slab_; }
    uint16_t* pending_h_table_dev() const noexcept { return pending_h_table_dev_; }
    const int32_t* block_tables_dev() const noexcept { return block_tables_dev_; }

    int max_pages_per_slot() const noexcept { return max_pages_per_slot_; }
    int slot0_pages() const noexcept { return slot0_pages_; }
    int extra_slot_pages() const noexcept { return extra_slot_pages_; }
    int64_t k_page_stride_bytes() const noexcept { return k_page_stride_bytes_; }
    int64_t v_page_stride_bytes() const noexcept { return v_page_stride_bytes_; }
    int64_t aux_page_stride_bytes() const noexcept { return aux_page_stride_bytes_; }
    int64_t extra_plane_page_stride_bytes() const noexcept {
        return extra_plane_page_stride_bytes_;
    }
    std::size_t pool_bytes() const noexcept { return arena_.capacity_bytes(); }

  private:
    MtpSlotPoolSpec spec_{};
    draft::SlotCaps caps_{};
    bool initialized_ = false;
    int slot_count_ = 0;
    int slot0_pages_ = 0;
    int extra_slot_pages_ = 0;
    int max_pages_per_slot_ = 0;
    int64_t k_page_stride_bytes_ = 0;
    int64_t v_page_stride_bytes_ = 0;
    int64_t aux_page_stride_bytes_ = 0;
    int64_t extra_plane_page_stride_bytes_ = 0;
    cuda::Arena arena_;
    void* kv_k_slab_ = nullptr;
    void* kv_v_slab_ = nullptr;
    void* kv_aux_slab_ = nullptr;
    void* extra_plane_slab_ = nullptr;
    uint16_t* pending_h_table_dev_ = nullptr;
    int32_t* block_tables_dev_ = nullptr;
    std::vector<MtpSlotView> slots_;
};

struct MtpBatchDeviceInputs {
    int32_t active_slots = 0;
    int32_t exec_slots = 0;
    int32_t steps = 0;
    int32_t anchor_tokens[k_mtp_max_batch_slots]{};
    int32_t pending_h_slots[k_mtp_max_batch_slots]{};
    int64_t slot_rope_pos_offset[k_mtp_max_neural_slots]{};
    int32_t top_k[k_mtp_max_batch_slots]{};
    float temperature[k_mtp_max_batch_slots]{};
    float top_p[k_mtp_max_batch_slots]{};
    uint64_t seed[k_mtp_max_batch_slots]{};
    kernels::SlotInput step_slots[k_mtp_staging_max_steps][k_mtp_max_batch_slots]{};
};

struct MtpBatchDeviceOutputs {
    int32_t draft_tokens[k_mtp_max_batch_slots * k_mtp_staging_max_steps]{};
    int32_t draft_counts[k_mtp_max_batch_slots]{};
};

struct MtpBatchParams {
    MtpBatchDeviceInputs in{};
    MtpBatchDeviceOutputs out{};
};
static_assert(std::is_trivially_copyable_v<MtpBatchParams>);
static_assert(!std::is_polymorphic_v<MtpBatchParams>);

class MtpBatchStaging {
  public:
    static constexpr int k_max_batch_slots = k_mtp_max_batch_slots;
    static constexpr int k_max_steps = k_mtp_staging_max_steps;

    MtpBatchStaging() = default;
    ~MtpBatchStaging() noexcept { drain_in_flight(true); }
    MtpBatchStaging(const MtpBatchStaging&) = delete;
    MtpBatchStaging& operator=(const MtpBatchStaging&) = delete;
    MtpBatchStaging(MtpBatchStaging&& other) noexcept;
    MtpBatchStaging& operator=(MtpBatchStaging&& other) noexcept;

    void init(Stream stream);
    bool initialized() const noexcept { return dev_params_ != nullptr; }
    void drain_in_flight(bool teardown = false) noexcept;

    struct FilteredBatch {
        int active_count = 0;
        int exec_slots = 0;
        int max_effective_steps = 0;
        bool has_stochastic = false;
        std::array<int, k_max_batch_slots> request_indices{};
        std::array<int, k_max_batch_slots> effective_steps{};
    };
    static_assert(std::is_trivially_copyable_v<FilteredBatch>);

    FilteredBatch filter_slots(std::span<const draft::ProposeSlot> slots, const MtpSlotPool& pool,
                               int max_steps) const noexcept;

    MtpBatchParams* host_params() noexcept {
        return reinterpret_cast<MtpBatchParams*>(params_pinned_.data());
    }
    const MtpBatchParams* host_params() const noexcept {
        return reinterpret_cast<const MtpBatchParams*>(params_pinned_.data());
    }
    MtpBatchParams* device_params() const noexcept { return dev_params_; }
    int32_t* step_tokens_dev() const noexcept { return dev_step_tokens_; }

    void upload_inputs(Stream stream);
    draft::BatchProposeHandle launch_d2h_and_build_handle(const FilteredBatch& batch,
                                                          Stream stream);
    void finish_outputs(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                        std::span<float> out_confidences, std::span<int32_t> out_counts,
                        int slot_stride_tokens, float default_confidence = 0.75f);
    void consume_device_draft(const draft::BatchProposeHandle& handle) noexcept;
    std::size_t workspace_bytes() const noexcept { return dev_arena_.capacity_bytes(); }

    template <class BeginFn, class EndFn>
    static void run_chunked_propose(std::span<const draft::ProposeSlot> slots,
                                    std::span<int32_t> out_tokens, std::span<float> out_confidences,
                                    std::span<int32_t> out_counts, int slot_stride_tokens,
                                    BeginFn&& begin_fn, EndFn&& end_fn) {
        std::fill(out_counts.begin(), out_counts.end(), 0);
        if (slots.empty() || slot_stride_tokens <= 0) return;
        for (std::size_t off = 0; off < slots.size(); off += k_max_batch_slots) {
            const std::size_t n = std::min<std::size_t>(k_max_batch_slots, slots.size() - off);
            const draft::BatchProposeHandle h = begin_fn(slots.subspan(off, n));
            if (!h.pending) continue;
            const std::size_t tok_off = off * static_cast<std::size_t>(slot_stride_tokens);
            const std::size_t tok_n = n * static_cast<std::size_t>(slot_stride_tokens);
            end_fn(
                h,
                tok_off < out_tokens.size()
                    ? out_tokens.subspan(tok_off, std::min(tok_n, out_tokens.size() - tok_off))
                    : std::span<int32_t>{},
                tok_off < out_confidences.size()
                    ? out_confidences.subspan(tok_off,
                                              std::min(tok_n, out_confidences.size() - tok_off))
                    : std::span<float>{},
                off < out_counts.size()
                    ? out_counts.subspan(off, std::min(n, out_counts.size() - off))
                    : std::span<int32_t>{});
        }
    }

  private:
    cuda::Arena dev_arena_;
    MtpBatchParams* dev_params_ = nullptr;
    int32_t* dev_step_tokens_ = nullptr;
    cuda::PinnedHost params_pinned_;
    cuda::Event h2d_done_;
    cuda::Event draft_done_;
    bool h2d_in_flight_ = false;
    bool draft_in_flight_ = false;
    int pending_slots_ = 0;
    std::array<int, k_max_batch_slots> request_indices_{};
    std::array<int, k_max_batch_slots> max_draft_tokens_{};
};

}  // namespace seppia::models
