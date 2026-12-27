#pragma once

#include "seppia/expert_types.h"
#include "models/common/spill/host.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"
#include "seppia/memory_plan.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::cuda {
class PinnedHost;
class VmmReservoir;
}

namespace seppia::model {
struct MoeCacheView;
}

namespace seppia::os {
class MappedFile;
}  // namespace seppia::os

namespace seppia::models {

struct PrefillSpanPlan {
    int span_tokens = 0;
    int chunk_tokens = 0;
    int chunks_per_span = 0;
    std::size_t state_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<PrefillSpanPlan>);

struct ContiguousRun {
    std::size_t dst_offset = 0;
    std::size_t src_offset = 0;
    std::size_t count = 0;
};
static_assert(std::is_trivially_copyable_v<ContiguousRun>);

constexpr PrefillSpanPlan plan_prefill_span(int prompt_tokens, int chunk_tokens,
                                            std::size_t per_token_state_bytes,
                                            std::size_t available_span_bytes) noexcept {
    PrefillSpanPlan plan{};
    if (prompt_tokens <= 0 || chunk_tokens <= 0) return plan;
    const int base_chunk = std::min(prompt_tokens, chunk_tokens);
    plan.chunk_tokens = base_chunk;
    if (prompt_tokens <= base_chunk || per_token_state_bytes == 0 || available_span_bytes == 0) {
        plan.span_tokens = base_chunk;
        plan.chunks_per_span = 1;
        return plan;
    }
    const std::size_t fit_raw = available_span_bytes / per_token_state_bytes;
    const int fit_tokens =
        fit_raw >= static_cast<std::size_t>(prompt_tokens) ? prompt_tokens
                                                           : static_cast<int>(fit_raw);
    if (fit_tokens <= base_chunk) {
        plan.span_tokens = base_chunk;
        plan.chunks_per_span = 1;
        return plan;
    }
    const int passes = (prompt_tokens + fit_tokens - 1) / fit_tokens;
    const int balanced = (prompt_tokens + passes - 1) / passes;
    const int aligned_up = ((balanced + base_chunk - 1) / base_chunk) * base_chunk;
    const int chosen =
        (aligned_up <= fit_tokens) ? std::min(prompt_tokens, aligned_up) : balanced;
    plan.span_tokens = std::clamp(chosen, base_chunk, prompt_tokens);
    plan.chunks_per_span = (plan.span_tokens + base_chunk - 1) / base_chunk;
    plan.state_bytes = (plan.chunks_per_span >= 2)
                           ? (static_cast<std::size_t>(plan.span_tokens) * per_token_state_bytes)
                           : std::size_t{0};
    return plan;
}

struct PrefillBorrowInput {
    int prompt_tokens = 0;
    int chunk_tokens = 0;
    std::size_t per_token_state_bytes = 0;
    std::size_t free_span_bytes = 0;
    std::size_t net_borrowable_vmm_bytes = 0;
    std::size_t off_gpu_pass_bytes = 0;
    std::size_t layer_count = 0;
};
static_assert(std::is_trivially_copyable_v<PrefillBorrowInput>);

constexpr PrefillSpanPlan plan_prefill_span_with_vmm_borrow(
    const PrefillBorrowInput& in) noexcept {
    const PrefillSpanPlan base = plan_prefill_span(
        in.prompt_tokens, in.chunk_tokens, in.per_token_state_bytes, in.free_span_bytes);
    if (base.span_tokens <= 0 || in.prompt_tokens <= base.chunk_tokens ||
        in.per_token_state_bytes == 0 || in.net_borrowable_vmm_bytes == 0 ||
        in.layer_count <= 2u) {
        return base;
    }
    const int base_passes = (in.prompt_tokens + base.span_tokens - 1) / base.span_tokens;
    if (base_passes <= 1) return base;

    const std::size_t max_budget_bytes =
        in.free_span_bytes <=
                (std::numeric_limits<std::size_t>::max() - in.net_borrowable_vmm_bytes)
            ? (in.free_span_bytes + in.net_borrowable_vmm_bytes)
            : std::numeric_limits<std::size_t>::max();
    const std::size_t max_fit_raw = max_budget_bytes / in.per_token_state_bytes;
    const int max_fit_tokens =
        max_fit_raw >= static_cast<std::size_t>(in.prompt_tokens)
            ? in.prompt_tokens
            : static_cast<int>(max_fit_raw);
    if (max_fit_tokens <= base.span_tokens) return base;

    PrefillSpanPlan best = base;
    double best_cost =
        static_cast<double>(base_passes) * static_cast<double>(in.off_gpu_pass_bytes);

    for (int passes = base_passes - 1; passes >= 1; --passes) {
        const int balanced = (in.prompt_tokens + passes - 1) / passes;
        if (balanced > max_fit_tokens) break;
        const int aligned_up =
            ((balanced + base.chunk_tokens - 1) / base.chunk_tokens) * base.chunk_tokens;
        const int chosen =
            (aligned_up <= max_fit_tokens) ? std::min(in.prompt_tokens, aligned_up) : balanced;
        const int span_tokens = std::clamp(chosen, base.chunk_tokens, in.prompt_tokens);
        const int chunks_per_span = (span_tokens + base.chunk_tokens - 1) / base.chunk_tokens;
        const std::size_t state_bytes =
            (chunks_per_span >= 2)
                ? (static_cast<std::size_t>(span_tokens) * in.per_token_state_bytes)
                : std::size_t{0};
        const std::size_t net_borrow_bytes =
            state_bytes > in.free_span_bytes ? (state_bytes - in.free_span_bytes) : std::size_t{0};
        const double gross_borrow_bytes =
            (static_cast<double>(net_borrow_bytes) * static_cast<double>(in.layer_count)) /
            static_cast<double>(in.layer_count - 2u);
        const double cost =
            static_cast<double>(passes) *
                (static_cast<double>(in.off_gpu_pass_bytes) + gross_borrow_bytes) +
            gross_borrow_bytes;
        if (cost < best_cost) {
            best_cost = cost;
            best.span_tokens = span_tokens;
            best.chunk_tokens = base.chunk_tokens;
            best.chunks_per_span = chunks_per_span;
            best.state_bytes = state_bytes;
        }
    }
    return best;
}

constexpr int compute_spilled_prefill_split_tokens(std::size_t off_gpu_expert_bytes,
                                                   double pcie_gbps) noexcept {
    if (off_gpu_expert_bytes == 0) return 0;
    const double bw = (pcie_gbps > 0.5 && pcie_gbps < 1e6) ? pcie_gbps : 12.0;
    const double stream_ms = static_cast<double>(off_gpu_expert_bytes) / (bw * 1e6);
    constexpr double k_tokens_per_stream_ms = 24.0;
    constexpr int k_min_split_tokens = 4096;
    constexpr int k_max_split_tokens = 65536;
    const double raw = stream_ms * k_tokens_per_stream_ms;
    if (raw <= static_cast<double>(k_min_split_tokens)) return k_min_split_tokens;
    int stride = k_min_split_tokens;
    while (stride < k_max_split_tokens && static_cast<double>(stride) < raw) {
        stride <<= 1;
    }
    return stride;
}

constexpr std::size_t prefill_span_borrow_cap_bytes(std::size_t lendable_vmm_bytes,
                                                    std::size_t current_mapped_bytes,
                                                    std::size_t off_gpu_bytes) noexcept {
    if (lendable_vmm_bytes == 0) return 0;
    const std::size_t divisor = (off_gpu_bytes > current_mapped_bytes) ? std::size_t{4}
                                                                       : std::size_t{8};
    return lendable_vmm_bytes / divisor;
}

template <class Fn>
void for_each_contiguous_run(std::span<const int32_t> ids, Fn&& fn) {
    std::size_t i = 0;
    while (i < ids.size()) {
        const int32_t start_id = ids[i];
        std::size_t run = 1;
        while (i + run < ids.size() &&
               static_cast<int64_t>(ids[i + run]) ==
                   static_cast<int64_t>(start_id) + static_cast<int64_t>(run)) {
            ++run;
        }
        fn(ContiguousRun{
            .dst_offset = i,
            .src_offset = static_cast<std::size_t>(start_id),
            .count = run,
        });
        i += run;
    }
}

struct SpillLayerSpec {
    int layer = 0;
    int vram_slots = 0;
    float slot_weight = 1.0f;
    std::size_t w13_stride_bytes = 0;
    std::size_t w2_stride_bytes = 0;
    std::array<std::size_t, k_spill_planes> plane_strides{};
    kernels::Expert host_experts{};
    kernels::MoeShape shape{};
    const os::MappedFile* w13_file = nullptr;
    const os::MappedFile* w2_file = nullptr;
    std::array<const os::MappedFile*, k_spill_planes> plane_files{};
    bool is_host_unpinned = false;
    bool is_drafter_layer = false;
    int initial_slots = 0;
};

bool resolve_pinned_host_experts(std::span<const cuda::PinnedHost> pinned,
                                 const kernels::Expert& dev_expert, const kernels::MoeShape& shape,
                                 kernels::Expert& host_expert_out,
                                 std::array<std::size_t, k_spill_planes>& plane_strides_out);

struct PinnedSpillLayerBinding {
    int layer_id = 0;
    kernels::Expert* experts = nullptr;
    int* spill_index = nullptr;
};
static_assert(std::is_trivially_copyable_v<PinnedSpillLayerBinding>);

class SpillMoe;

std::unique_ptr<SpillMoe> try_create_pinned_hybrid_spill(
    const gpu::MemoryPlan& plan, const kernels::MoeShape& shape,
    std::span<const cuda::PinnedHost> moe_pinned, std::span<const PinnedSpillLayerBinding> layers,
    bool use_vmm, const gpu::Facts& facts, Stream stream, std::string_view log_prefix);

struct SpillMoeConfig {
    int device_id = 0;
    int max_decode_rows = 32;
    bool use_l2_prefetch = true;
    bool use_vmm = true;
    bool require_profitable = false;
    LruConfig policy{};
    std::vector<SpillLayerSpec> layers;
    std::vector<std::shared_ptr<const void>> host_owners;
};

class SpillMoe {
  public:
    class PrefillGuard {
      public:
        PrefillGuard() noexcept = default;
        ~PrefillGuard() noexcept;
        PrefillGuard(PrefillGuard&& other) noexcept;
        PrefillGuard& operator=(PrefillGuard&& other) noexcept;
        PrefillGuard(const PrefillGuard&) = delete;
        PrefillGuard& operator=(const PrefillGuard&) = delete;

        bool is_staged() const noexcept { return is_staged_; }
        const PrefillSpanPlan& span_plan() const noexcept { return span_plan_; }
        kernels::PrefillMissStage stage_layer(int layer_index, Stream compute_stream);
        void prefetch_pass_start(Stream compute_stream);
        void record_pe128(int layer_index, int tokens, const int32_t* ids_dev,
                          Stream compute_stream);

      private:
        friend class SpillMoe;
        PrefillGuard(SpillMoe* owner, Stream stream, bool is_staged,
                     PrefillSpanPlan span_plan = {}) noexcept
            : owner_(owner), stream_(stream), is_staged_(is_staged), span_plan_(span_plan) {}

        SpillMoe* owner_ = nullptr;
        Stream stream_ = nullptr;
        bool is_staged_ = false;
        PrefillSpanPlan span_plan_{};
    };

    SpillMoe() noexcept;
    ~SpillMoe() noexcept;
    SpillMoe(const SpillMoe&) = delete;
    SpillMoe& operator=(const SpillMoe&) = delete;

    static std::unique_ptr<SpillMoe> create(const SpillMoeConfig& cfg, const gpu::Facts& facts,
                                            Stream setup_stream,
                                            cuda::VmmReservoir* reservoir = nullptr);

    kernels::Expert layer_gpu_view(int layer_index) const noexcept;
    void begin_window(Stream compute_stream);
    void record_layer_ring(int layer_index, int rows, const int32_t* ids_dev,
                           int32_t* remapped_ids_dev, const uint16_t* x_bf16_dev,
                           Stream moe_stream, bool enable_pdl, bool record_log = true);
    void record_layer_merge(int layer_index, int rows, const int32_t* ids_dev, const float* wts_dev,
                            float* out_f32_dev, bool is_per_slot_output,
                            const void* next_dense_weight, std::size_t next_dense_bytes,
                            Stream moe_stream, bool enable_pdl, bool record_done_event = true);
    void after_graph_launch(Stream compute_stream);
    void settle_accepted(int accepted_rows);
    PrefillGuard begin_prefill(int prompt_tokens, std::size_t need_scratch_bytes,
                               Stream compute_stream, int chunk_tokens = 0,
                               std::size_t per_token_state_bytes = 0);
    void abort() noexcept;
    void recover(Stream compute_stream);

    std::size_t set_kv_lend_bytes(std::size_t target_lent_bytes, Stream compute_stream);
    model::MoeCacheView cache_view(bool startup = false);
    void fill(Stream stream);
    void finalize_floor_slots();
    void fence_lending(Stream stream = nullptr);
    void commit_slots(std::span<const int> counts, Stream stream);
    void set_reservoir(cuda::VmmReservoir* reservoir) noexcept;
    SpillStats stats() const noexcept;

    int layer_count() const noexcept;
    int layer_id(int layer_index) const noexcept;
    int num_experts(int layer_index) const noexcept;
    int live_slots(int layer_index) const noexcept;
    int max_slots(int layer_index) const noexcept;
    int crossover_tokens() const noexcept;
    double measured_pcie_gbps() const noexcept;
    std::size_t lent_bytes() const noexcept;
    bool is_fallback_vmm() const noexcept;

  private:
    static kernels::Expert prepare_prefill_wave_cb(void* ctx, int wave_idx, Stream stream);
    static void finish_prefill_wave_cb(void* ctx, int wave_idx, Stream stream);
    void restore_slots(std::span<const int> counts, Stream stream, cuda::VmmReservoir* reservoir);
    void lend_slots(const model::MoeCacheView& view, std::span<const int> counts, Stream stream,
                    cuda::VmmReservoir* reservoir);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

static_assert(!std::is_polymorphic_v<SpillMoe>);

}  // namespace seppia::models
