#pragma once

#include "core/arena.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/stream.h"
#include "kernels/common/slot_input.h"
#include "models/common/graph.h"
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
    void append_slot0_checkpoint_spans(std::vector<ConstDeviceSpan>& out) const;
    static std::vector<DeviceSpan> to_write_spans(std::span<const ConstDeviceSpan> rd);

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
    ~MtpBatchStaging() noexcept { drain_teardown(); }
    MtpBatchStaging(const MtpBatchStaging&) = delete;
    MtpBatchStaging& operator=(const MtpBatchStaging&) = delete;
    MtpBatchStaging(MtpBatchStaging&& other) noexcept;
    MtpBatchStaging& operator=(MtpBatchStaging&& other) noexcept;

    void init(Stream stream);
    bool initialized() const noexcept { return dev_params_ != nullptr; }
    void drain_in_flight();
    void drain_teardown() noexcept;

    struct FilteredBatch {
        int active_count = 0;
        int exec_slots = 0;
        int max_effective_steps = 0;
        bool has_stochastic = false;
        std::array<int, k_max_batch_slots> request_indices{};
        std::array<int, k_max_batch_slots> effective_steps{};
    };
    static_assert(std::is_trivially_copyable_v<FilteredBatch>);

    struct ObservePlan {
        int valid_slots = 0;
        int total_rows = 0;
        bool can_batch = false;
    };
    static_assert(std::is_trivially_copyable_v<ObservePlan>);

    FilteredBatch filter_slots(std::span<const draft::ProposeSlot> slots, const MtpSlotPool& pool,
                               int max_steps) const noexcept;
    ObservePlan analyze_observe_slots(std::span<const draft::ObserveSlot> slots,
                                      std::span<const int32_t> accepted_token_ids,
                                      const MtpSlotPool& pool, int tap_row_stride_elems,
                                      int row_elems, bool extra_can_batch) const noexcept;

    static int collect_warm_buckets(std::span<const int> slot_counts,
                                    std::span<const int> base_buckets, int pool_slots,
                                    std::span<int> out_buckets) noexcept;
    static bool has_warm_vram_headroom(std::size_t vram_floor_bytes,
                                       const char* clamped_reason) noexcept;
    void stage_warm_inputs_and_upload(int exec_slots, int steps, Stream stream);
    void clear_device_params(Stream stream);

    template <class Cache, class KeyFn, class EmitFn>
    void warm_batch_graphs(Cache& cache, std::span<const int> slot_counts,
                           std::span<const int> base_buckets, int pool_slots, int steps,
                           std::size_t vram_floor_bytes, const char* clamped_reason, Stream stream,
                           KeyFn&& make_key, EmitFn&& emit_pass) {
        std::array<int, 8> bucket_list{};
        const int bucket_count =
            collect_warm_buckets(slot_counts, base_buckets, pool_slots, bucket_list);
        if (bucket_count == 0) return;

        auto s = static_cast<cudaStream_t>(stream);
        bool warmed_any = false;
        for (int bi = 0; bi < bucket_count; ++bi) {
            const int exec_slots = bucket_list[static_cast<std::size_t>(bi)];
            const auto key = make_key(exec_slots);
            if (cache.contains(key)) continue;
            if (!has_warm_vram_headroom(vram_floor_bytes, clamped_reason)) break;

            stage_warm_inputs_and_upload(exec_slots, steps, stream);
            auto run_pass = [&]() { emit_pass(exec_slots); };
            run_pass();
            cuda::sync_setup(stream);
            const auto replay = model::capture_only(cache, key, s, run_pass);
            if (replay.status == model::GraphReplay::fallback) {
                perf::state().note("mtp_batch_graph_fallback",
                                   replay.error ? replay.error : "warm_capture_fallback");
            }
            warmed_any = true;
        }
        if (warmed_any) clear_device_params(stream);
    }

    int stage_propose_inputs(std::span<const draft::ProposeSlot> slots, const FilteredBatch& batch,
                             const MtpSlotPool& pool, std::span<const int64_t> rope_pos_deltas,
                             int32_t sanitize_placeholder_id, Stream stream);
    int stage_observe_batch(std::span<const draft::ObserveSlot> slots,
                            std::span<const int32_t> accepted_token_ids,
                            const uint16_t* taps_bf16_dev, int row_elems, MtpSlotPool& pool,
                            std::span<const int64_t> rope_pos_deltas,
                            int32_t sanitize_placeholder_id, void* h_in_bf16_dev,
                            int32_t* host_toks_out, Stream stream,
                            bool* out_touched_slot0 = nullptr);
    void gather_slot_hidden(const MtpSlotPool& pool, int exec_slots, int row_elems,
                            void* first_h_bf16_dev, Stream stream) const;
    const int32_t* prepare_step_tokens(int exec_slots, int step_idx, Stream stream) const;
    void download_step_tokens(int exec_slots, int step_idx, int32_t* host_stage,
                              Stream stream) const;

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

    template <class BeginFn, class EndFn>
    static void dispatch_propose_slots(draft::Source source,
                                       std::span<const draft::ProposeSlot> slots,
                                       std::span<int32_t> out_tokens,
                                       std::span<float> out_confidences,
                                       std::span<int32_t> out_counts, int slot_stride_tokens,
                                       const char* chunk_note_msg, BeginFn&& begin_fn,
                                       EndFn&& end_fn) {
        if (slots.size() > k_max_batch_slots) {
            perf::state().note("mtp_batch_slot_chunk_fallback", chunk_note_msg);
        }
        if (source != draft::Source::neural) {
            std::fill(out_counts.begin(), out_counts.end(), 0);
            return;
        }
        run_chunked_propose(slots, out_tokens, out_confidences, out_counts, slot_stride_tokens,
                            std::forward<BeginFn>(begin_fn), std::forward<EndFn>(end_fn));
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
