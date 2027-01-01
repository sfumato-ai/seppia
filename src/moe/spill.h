#pragma once

#include "moe/cache.h"
#include "moe/cpu_pool.h"
#include "moe/isa.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"
#include "seppia/mem.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::os {
class MappedFile;
}

namespace seppia::cuda {
class PinnedHost;
class VmmReservoir;
}

namespace seppia::moe {

struct SpillLayerSpec {
    int layer = 0;
    int vram_slots = 0;
    float slot_weight = 1.0f;
    std::size_t w13_stride_bytes = 0;
    std::size_t w2_stride_bytes = 0;
    std::array<std::size_t, k_spill_planes> plane_strides{};
    weights::Expert host_experts{};
    weights::MoeShape shape{};
    const os::MappedFile* w13_file = nullptr;
    const os::MappedFile* w2_file = nullptr;
    std::array<const os::MappedFile*, k_spill_planes> plane_files{};
    bool is_host_unpinned = false;
    bool is_drafter_layer = false;
    int initial_slots = 0;
};

struct PinnedSpillLayerBinding {
    int layer_id = 0;
    weights::Expert* experts = nullptr;
    int* spill_index = nullptr;
};
static_assert(std::is_trivially_copyable_v<PinnedSpillLayerBinding>);

struct SpillConfig {
    int device_id = 0;
    int max_decode_rows = 32;
    bool use_l2_prefetch = true;
    bool use_vmm = true;
    bool require_profitable = false;
    LruConfig policy{};
    std::vector<SpillLayerSpec> layers;
    std::vector<std::shared_ptr<const void>> host_owners;
};

struct SpillLayerInfo {
    int layer = 0;
    int experts = 0;
    int floor_slots = 0;
    int live_slots = 0;
    int max_slots = 0;
    int restore_target_slots = -1;
};
static_assert(std::is_trivially_copyable_v<SpillLayerInfo>);

class Spill {
  public:
    class PrefillScope {
      public:
        PrefillScope() noexcept = default;
        ~PrefillScope() noexcept;
        PrefillScope(PrefillScope&& other) noexcept;
        PrefillScope& operator=(PrefillScope&& other) noexcept;
        PrefillScope(const PrefillScope&) = delete;
        PrefillScope& operator=(const PrefillScope&) = delete;

        bool is_staged() const noexcept { return is_staged_; }
        const PrefillSpanPlan& span_plan() const noexcept { return span_plan_; }
        weights::PrefillMissStage stage_layer(int layer_index, Stream compute_stream);
        void prefetch_pass_start(Stream compute_stream);
        void record_pe128(int layer_index, int tokens, const int32_t* ids_dev,
                          Stream compute_stream);

      private:
        friend class Spill;
        PrefillScope(Spill* owner, Stream stream, bool is_staged,
                     PrefillSpanPlan span_plan = {}) noexcept
            : owner_(owner), stream_(stream), is_staged_(is_staged), span_plan_(span_plan) {}

        Spill* owner_ = nullptr;
        Stream stream_ = nullptr;
        bool is_staged_ = false;
        PrefillSpanPlan span_plan_{};
    };

    Spill() noexcept;
    ~Spill() noexcept;
    Spill(const Spill&) = delete;
    Spill& operator=(const Spill&) = delete;

    static std::unique_ptr<Spill> create(const SpillConfig& cfg, const gpu::Facts& facts,
                                            Stream setup_stream,
                                            cuda::VmmReservoir* reservoir = nullptr);

    weights::Expert layer_gpu_view(int layer_index) const noexcept;
    void start_window(Stream compute_stream);
    void record_layer_ring(int layer_index, int rows, const int32_t* ids_dev,
                           int32_t* remapped_ids_dev, const uint16_t* x_bf16_dev,
                           Stream moe_stream, bool enable_pdl, bool record_log = true);
    void record_layer_merge(int layer_index, int rows, const int32_t* ids_dev, const float* wts_dev,
                            float* out_f32_dev, bool is_per_slot_output,
                            const void* next_dense_weight, std::size_t next_dense_bytes,
                            Stream moe_stream, bool enable_pdl, bool record_done_event = true);
    void after_graph_launch(Stream compute_stream);
    void settle_accepted(int accepted_rows);
    void settle_accepted(std::span<const int32_t> accepted_row_indices);
    PrefillScope start_prefill(int prompt_tokens, std::size_t need_scratch_bytes,
                               Stream compute_stream, int chunk_tokens = 0,
                               std::size_t per_token_state_bytes = 0);
    void abort() noexcept;
    void recover(Stream compute_stream);

    std::size_t set_kv_lend_bytes(std::size_t target_lent_bytes, Stream compute_stream);
    CacheView cache_view(bool startup = false);
    void fill(Stream stream);
    void finalize_floor_slots();
    void fence_lending(Stream stream = nullptr);
    void commit_slots(std::span<const int> counts, Stream stream);
    void set_reservoir(cuda::VmmReservoir* reservoir) noexcept;
    SpillStats stats() const noexcept;
    CacheSummary cache_summary() const noexcept;

    int layer_count() const noexcept { return static_cast<int>(layers_info_.size()); }
    int layer_id(int i) const noexcept {
        return (i >= 0 && static_cast<std::size_t>(i) < layers_info_.size())
                   ? layers_info_[static_cast<std::size_t>(i)].layer
                   : 0;
    }
    int num_experts(int i) const noexcept {
        return (i >= 0 && static_cast<std::size_t>(i) < layers_info_.size())
                   ? layers_info_[static_cast<std::size_t>(i)].experts
                   : 0;
    }
    int live_slots(int i) const noexcept {
        return (i >= 0 && static_cast<std::size_t>(i) < layers_info_.size())
                   ? layers_info_[static_cast<std::size_t>(i)].live_slots
                   : 0;
    }
    int max_slots(int i) const noexcept {
        return (i >= 0 && static_cast<std::size_t>(i) < layers_info_.size())
                   ? layers_info_[static_cast<std::size_t>(i)].max_slots
                   : 0;
    }
    int restore_target_slots(int i) const noexcept {
        return (i >= 0 && static_cast<std::size_t>(i) < layers_info_.size())
                   ? layers_info_[static_cast<std::size_t>(i)].restore_target_slots
                   : -1;
    }
    bool is_degraded() const noexcept {
        for (const SpillLayerInfo& info : layers_info_) {
            const int target =
                info.restore_target_slots >= 0
                    ? std::clamp(info.restore_target_slots, info.floor_slots, info.max_slots)
                    : info.max_slots;
            if (info.live_slots < target) return true;
        }
        return false;
    }
    int crossover_tokens() const noexcept { return crossover_tokens_; }
    double measured_pcie_gbps() const noexcept { return measured_pcie_gbps_; }
    std::size_t lent_bytes() const noexcept { return lent_bytes_; }
    std::size_t live_vram_bytes() const noexcept { return live_vram_bytes_; }
    std::size_t live_reclaimable_bytes() const noexcept;
    bool is_fallback_vmm() const noexcept { return is_fallback_vmm_; }

  private:
    void sync_summary() noexcept;
    void restore_slots(std::span<const int> counts, Stream stream, cuda::VmmReservoir* reservoir);
    void lend_slots(const CacheView& view, std::span<const int> counts, Stream stream,
                    cuda::VmmReservoir* reservoir);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::mutex summary_mu_;
    std::vector<SpillLayerInfo> layers_info_;
    int crossover_tokens_ = 0;
    double measured_pcie_gbps_ = 0.0;
    std::size_t lent_bytes_ = 0;
    std::size_t live_vram_bytes_ = 0;
    bool is_fallback_vmm_ = true;
};

class SpillWindow {
  public:
    SpillWindow(Spill* spill, Stream stream, int* pending_settle_rows = nullptr);
    ~SpillWindow() noexcept;
    SpillWindow(const SpillWindow&) = delete;
    SpillWindow& operator=(const SpillWindow&) = delete;

    void commit(int next_pending_settle_rows = 0);

  private:
    Spill* spill_ = nullptr;
    Stream stream_ = nullptr;
    int* pending_settle_rows_ = nullptr;
    int uncaught_on_enter_ = 0;
    bool committed_ = false;
};

bool resolve_pinned_host_experts(std::span<const cuda::PinnedHost> pinned,
                                 const weights::Expert& dev_expert, const weights::MoeShape& shape,
                                 weights::Expert& host_expert_out,
                                 std::array<std::size_t, k_spill_planes>& plane_strides_out);

std::unique_ptr<Spill> try_create_pinned_hybrid_spill(
    const mem::MemoryPlan& plan, const weights::MoeShape& shape,
    std::span<const cuda::PinnedHost> moe_pinned, std::span<const PinnedSpillLayerBinding> layers,
    bool use_vmm, const gpu::Facts& facts, Stream stream, std::string_view log_prefix);

}  // namespace seppia::moe
