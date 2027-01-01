#pragma once

#include "mem/graph_cost.h"
#include "mem/pool.h"
#include "mem/fit.h"
#include "seppia/function_ref.h"
#include "seppia/gpu.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/mem.h"
#include "seppia/spec.h"
#include "seppia/tier.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::mem {

enum class ExpertBacking : uint8_t {
    none = 0,
    pinned_ram = 1,
    file_mmap = 2,
};

inline constexpr auto k_expert_backing_names =
    std::to_array<std::pair<std::string_view, ExpertBacking>>({
        {"none", ExpertBacking::none},
        {"pinned_ram", ExpertBacking::pinned_ram},
        {"file_mmap", ExpertBacking::file_mmap},
    });

constexpr std::string_view name_of(ExpertBacking backing) noexcept {
    return lookup_name(k_expert_backing_names, backing);
}

enum class KvDisableReason : uint8_t {
    none = 0,
    kv_resident_active = 1,
    unsupported_model = 2,
    user_disabled = 3,
    unified_memory = 4,
    insufficient_free_ram = 5,
    no_mapped_host_memory = 6,
    sealed_unsupported = 7,
};

constexpr std::string_view name_of(KvDisableReason reason) noexcept {
    switch (reason) {
        case KvDisableReason::none: return "";
        case KvDisableReason::kv_resident_active: return "kv_resident_active";
        case KvDisableReason::unsupported_model: return "unsupported_model";
        case KvDisableReason::user_disabled: return "user_disabled";
        case KvDisableReason::unified_memory: return "unified_memory";
        case KvDisableReason::insufficient_free_ram: return "insufficient_free_ram";
        case KvDisableReason::no_mapped_host_memory: return "no_mapped_host_memory";
        case KvDisableReason::sealed_unsupported: return "kv_resident_sealed_unsupported";
    }
    return "";
}

struct DeviceSnapshot {
    int device_id = 0;
    gpu::Facts facts{};
    std::size_t cuda_free_bytes = 0;
    std::size_t nvml_free_bytes = 0;
    bool has_nvml_free = false;
    std::size_t total_vram_bytes = 0;
    std::size_t process_used_bytes = 0;
    bool is_wddm = false;
    bool is_unified_memory = false;
    bool supports_p2p_to_primary = false;
    bool is_blas_prewarmed = false;
    bool supports_nvfp4_gemm = false;
    std::size_t vmm_granularity_bytes = 0;
    std::array<char, 8> luid{};
    uint32_t luid_node_mask = 0;
    bool has_luid = false;
};

struct HostSnapshot {
    HostMemInfo mem{};
    std::size_t pinned_bytes = 0;
    std::size_t pin_limit_bytes = 0;
    std::size_t pin_headroom_bytes = 0;
    std::size_t page_bytes = 4096;
    bool has_pin_limit_override = false;
    bool is_windows = false;
    bool is_wddm_host = false;
    bool supports_avx2 = false;
    int usable_physical_cores = 1;
    std::optional<std::size_t> platform_pin_budget_bytes;
};

struct KvFormatFootprint {
    struct Plane {
        std::size_t stride_bytes = 0;
        std::size_t copies = 1;
    };

    int page_tokens = 0;
    std::size_t fixed_bytes = 0;
    std::size_t granularity_bytes = 0;
    Plane keys{}, values{}, auxiliary{}, index{};
    std::optional<bool> has_slot_checkpoints{};
    std::size_t bytes_per_slot_state = 0;
    std::size_t bytes_per_checkpoint = 0;
    std::size_t bytes_per_verify_row = 0;
    std::size_t vmm_grow_chunk_bytes = 0;
    std::size_t prefill_scratch_bytes_per_page = 0;

    constexpr KvFormatFootprint() = default;
    constexpr KvFormatFootprint(int tokens, std::size_t stride, std::size_t fixed = 0) noexcept
        : page_tokens(tokens), fixed_bytes(fixed), keys{stride, 1} {}

    static constexpr KvFormatFootprint layered(int tokens, std::size_t layers, std::size_t k,
                                               std::size_t v, std::size_t aux = 0,
                                               std::size_t pool = 0) noexcept {
        KvFormatFootprint result;
        result.page_tokens = tokens;
        result.keys = {k, layers};
        result.values = {v, layers};
        result.auxiliary = {aux, layers};
        result.index = {pool, layers};
        return result;
    }

    static constexpr std::optional<std::size_t> planes_extent(
        int pages, std::size_t granularity, std::size_t base_bytes,
        std::initializer_list<Plane> planes) noexcept {
        if (pages < 0) return std::nullopt;
        const auto count = static_cast<std::size_t>(pages);
        std::size_t total = base_bytes;
        for (const Plane& plane : planes) {
            if (!add_aligned_plane(count, plane.stride_bytes, plane.copies, granularity, total)) {
                return std::nullopt;
            }
        }
        return total;
    }

    constexpr std::optional<std::size_t> extent(int pages, std::size_t granularity) const noexcept {
        return planes_extent(pages, granularity, fixed_bytes, {keys, values, auxiliary, index});
    }

    constexpr std::optional<std::size_t> kv_planes_extent(int pages,
                                                          std::size_t granularity) const noexcept {
        return planes_extent(pages, granularity, fixed_bytes, {keys, values, auxiliary});
    }

    constexpr std::optional<std::size_t> index_plane_extent(int pages,
                                                            std::size_t granularity) const noexcept {
        return planes_extent(pages, granularity, 0, {index});
    }

    constexpr std::size_t bytes_per_page() const noexcept {
        const auto bytes = extent(1, 0);
        return bytes ? *bytes - fixed_bytes : 0;
    }

    constexpr std::size_t mapped_bytes(int pages) const noexcept {
        return extent(pages, granularity_bytes).value_or(k_size_max);
    }

    constexpr int fitting_pages(std::size_t budget, int cap) const noexcept {
        const auto stride = bytes_per_page();
        if (cap <= 0 || stride == 0 || budget <= fixed_bytes) return 0;
        const auto raw = (budget - fixed_bytes) / stride;
        int hi = raw < static_cast<std::size_t>(cap) ? static_cast<int>(raw) : cap;
        if (granularity_bytes <= 1) return hi;
        int lo = 0;
        while (lo < hi) {
            const int mid = hi - (hi - lo) / 2;
            const auto bytes = extent(mid, granularity_bytes);
            if (bytes && *bytes <= budget) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }

    constexpr KvExtentInput extent_input(int pages, std::size_t granularity,
                                         bool uses_kv_resident,
                                         std::size_t host_page_bytes = 4096,
                                         int resident_pages = 0,
                                         int max_selected_blocks_per_row = 0,
                                         int sparse_block_tokens = 1,
                                         int max_step_rows = 1,
                                         int prefill_chunk_tokens = 1) const noexcept {
        KvExtentInput in{};
        in.pages = pages > 0 ? static_cast<std::size_t>(pages) : 0;
        in.fixed_bytes = fixed_bytes;
        in.granularity_bytes = granularity;
        in.k_stride_bytes = keys.stride_bytes;
        in.k_copies = keys.copies;
        in.v_stride_bytes = values.stride_bytes;
        in.v_copies = values.copies;
        in.aux_stride_bytes = auxiliary.stride_bytes;
        in.aux_copies = auxiliary.copies;
        in.index_stride_bytes = index.stride_bytes;
        in.index_copies = index.copies;
        in.uses_kv_resident = uses_kv_resident;
        in.resident_slab_pages = static_cast<std::size_t>(k_kv_resident_slab_pages);
        in.resident_plane_align_bytes = k_kv_resident_plane_align_bytes;
        in.host_page_bytes = host_page_bytes;
        in.resident_pages = resident_pages > 0 ? static_cast<std::size_t>(resident_pages) : 0;
        in.page_tokens = static_cast<std::size_t>(page_tokens > 0 ? page_tokens : 16);
        in.max_selected_blocks_per_row =
            max_selected_blocks_per_row > 0 ? static_cast<std::size_t>(max_selected_blocks_per_row) : 0;
        in.sparse_block_tokens =
            static_cast<std::size_t>(sparse_block_tokens > 0 ? sparse_block_tokens : 1);
        in.max_step_rows = static_cast<std::size_t>(max_step_rows > 0 ? max_step_rows : 1);
        in.prefill_chunk_tokens =
            static_cast<std::size_t>(prefill_chunk_tokens > 0 ? prefill_chunk_tokens : 1);
        return in;
    }
};

struct TierBytes {
    std::size_t device_bytes = 0;
    std::size_t pinned_bytes = 0;
    std::size_t shared_stage_bytes = 0;
    std::size_t shared_pinned_stage_bytes = 0;
};

struct LayerExpertFootprint {
    int layer = 0;
    int experts = 0;
    int top_k = 0;
    std::size_t expert_slab_bytes = 0;
    uint16_t size_class_id = 0;
    float slot_weight = 1.0f;
    std::array<std::size_t, 6> plane_strides{};
    int fetch_slots = 0;
    bool resident_only = false;
    bool supports_peer_vram = true;
    TierBytes (*measure_tier)(const LayerExpertFootprint&, int, int, std::size_t,
                              std::size_t) = nullptr;
};

struct WorkingSet {
    std::size_t minimum_bytes = 0;
    std::size_t preferred_bytes = 0;

    constexpr WorkingSet() = default;
    constexpr explicit WorkingSet(std::size_t fixed) noexcept : WorkingSet(fixed, fixed) {}
    constexpr WorkingSet(std::size_t minimum, std::size_t preferred) noexcept
        : minimum_bytes(minimum), preferred_bytes(preferred) {}
};

struct DrafterLayout {
    WorkingSet storage{};
    std::size_t neural_slot_bytes = 0;
    std::size_t neural_extra_budget_bytes = 0;
    std::size_t neural_slot_min_bytes = 0;
    int max_neural_slots = 0;
    int tap_count = 0;
    weights::Dense unembed{};
    std::vector<spec::Placement> choices;
    spec::Kind native = spec::Kind::none;
};

enum class KvBacking : uint8_t { linear, vmm, vmm_when_growing };

struct KvResidentCapability {
    bool supported = false;
    int sparse_block_tokens = 1;
    int max_selected_blocks_per_row = 0;
    int min_resident_pages = 1024;
};
static_assert(std::is_trivially_copyable_v<KvResidentCapability>);

struct ModelFootprint {
    std::size_t static_dense_bytes = 0;
    std::size_t embed_bytes = 0;
    std::size_t lm_head_bytes = 0;
    std::size_t lm_head_q6_bytes = 0;
    std::size_t pruned_unembed_bytes = 0;
    std::size_t vision_bytes = 0;
    std::size_t vision_dynamic_peak_bytes = 0;
    DrafterLayout drafter{};
    std::size_t lora_stage_bytes = 0;
    std::size_t aux_pinned_ram_bytes = 0;
    std::size_t aux_mmap_bytes = 0;
    std::size_t embed_host_payload_bytes = 0;
    bool supports_ple_ram = true;

    constexpr std::size_t embed_host_bytes(std::size_t page_bytes) const noexcept {
        const auto payload = embed_host_payload_bytes ? embed_host_payload_bytes : embed_bytes;
        return pin_charge(payload, page_bytes);
    }

    std::vector<LayerExpertFootprint> moe_layers;
    std::array<KvFormatFootprint, kv::k_format_count> kv_by_format{};
    kv::Format default_kv_format = kv::Format::fp8;
    bool prefer_default_kv_format = false;
    std::array<kv::Format, kv::k_format_count> kv_fallback{};
    bool has_slot_checkpoints = false;
    std::size_t bytes_per_slot_state = 0;
    std::size_t bytes_per_checkpoint = 0;
    std::size_t bytes_per_verify_row = 0;
    WorkingSet prefill{};
    std::size_t decode_scratch_bytes = 0;
    bool aliases_prefill_decode_scratch = false;
    bool has_lowbit_gguf_dense = false;
    bool has_gguf_quant_dense = false;
    std::size_t dense_fp8_repack_delta_bytes = 0;
    bool supports_nvme_experts = false;
    bool supports_mmap_experts = false;
    bool supports_cpu_miss_compute = false;
    bool has_exl3_split_gu_moe = false;
    bool has_moe_lora = false;
    std::size_t (*measure_hybrid_stage_bytes)(std::span<const LayerExpertFootprint>,
                                              std::span<const int>) = nullptr;
    KvBacking kv_backing = KvBacking::vmm;
    KvResidentCapability kv_resident{};

    constexpr bool supports_kv_grow() const noexcept { return kv_backing != KvBacking::linear; }
    constexpr bool uses_vmm(bool grow) const noexcept {
        return kv_backing == KvBacking::vmm || (grow && kv_backing == KvBacking::vmm_when_growing);
    }

    bool supports_embed_host = true;
    bool supports_tier_parking = true;
    int max_position_embeddings = 0;
    int num_layers = 0;
    int max_prefill_chunk_tokens = 0;
    int min_prefill_chunk_tokens = 0;
    int staged_aux_prefill_chunk_tokens = 0;
    int min_verify_rows = 0;
    WarmGraphProfile warm_graphs{};

    constexpr bool format_has_slot_checkpoints(kv::Format fmt) const noexcept {
        const auto& kv = kv_by_format[static_cast<std::size_t>(fmt)];
        return kv.has_slot_checkpoints.value_or(has_slot_checkpoints);
    }

    constexpr std::size_t format_bytes_per_slot_state(kv::Format fmt) const noexcept {
        const auto& kv = kv_by_format[static_cast<std::size_t>(fmt)];
        return kv.bytes_per_slot_state ? kv.bytes_per_slot_state : bytes_per_slot_state;
    }

    constexpr std::size_t format_bytes_per_checkpoint(kv::Format fmt) const noexcept {
        const auto& kv = kv_by_format[static_cast<std::size_t>(fmt)];
        if (kv.has_slot_checkpoints.has_value() && !*kv.has_slot_checkpoints) return 0;
        return kv.bytes_per_checkpoint ? kv.bytes_per_checkpoint : bytes_per_checkpoint;
    }

    constexpr std::size_t format_bytes_per_verify_row(kv::Format fmt) const noexcept {
        const auto& kv = kv_by_format[static_cast<std::size_t>(fmt)];
        return kv.bytes_per_verify_row ? kv.bytes_per_verify_row : bytes_per_verify_row;
    }
};

struct MemoryPlan;

struct PlanRequest {
    mem::CtxLimit ctx{};
    int max_batch_slots = 1;
    bool is_max_batch_explicit = false;
    int max_decode_m = 1;
    kv::Format kv_format = kv::Format::fp8;
    bool is_kv_format_explicit = false;
    bool kv_grow = true;
    gpu::KvResidentMode kv_resident_mode = gpu::KvResidentMode::auto_pick;
    int kv_resident_tokens = 0;
    std::optional<int> kv_pool_tokens;
    int kv_pool_floor_tokens = 0;
    tier::HostMode kv_host_mode = tier::HostMode::auto_size;
    std::size_t kv_host_budget_bytes = 0;
    std::optional<std::size_t> vram_budget_bytes;
    std::optional<std::size_t> vram_reserve_bytes;
    std::optional<std::size_t> moe_host_bytes;
    std::optional<bool> is_embed_host;
    gpu::VisionPreference vision_preference = gpu::VisionPreference::off;
    bool has_drafter = false;
    SoloWideMode solo_wide = SoloWideMode::none;
    mem::DenseRepackMode dense_repack = mem::DenseRepackMode::auto_pick;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    std::optional<std::size_t> ple_cache_bytes;
    std::vector<int> peer_gpu_ids;
    std::vector<std::pair<int, std::size_t>> reclaim_bytes;
    SpillMode spill_mode = SpillMode::auto_pick;
    bool has_dynamic_moe_lora = false;
    bool lm_head_q6 = false;
    std::optional<PoolLimits> pool_limits;
    std::span<const Pressure> pressures{};
    int preferred_prefill_tokens = 0;
    bool use_cuda_graphs = false;
    bool charge_park_bounce = false;
    bool charge_blas_workspace = false;

    constexpr mem::CtxLimit context_limit(const ModelFootprint& fp,
                                          std::size_t primary_vram_bytes = 0) const noexcept {
        if (kv_pool_tokens) return {mem::CtxMode::fixed, *kv_pool_tokens};
        if (ctx.is_uncapped_auto()) {
            if (fp.max_position_embeddings > 0) {
                return {mem::CtxMode::auto_fit, fp.max_position_embeddings};
            }
            int vram_cap_tokens = 0;
            if (primary_vram_bytes > 0) {
                for (const KvFormatFootprint& kv : fp.kv_by_format) {
                    if (kv.page_tokens <= 0 || kv.bytes_per_page() == 0) continue;
                    const int max_pages = std::numeric_limits<int>::max() / kv.page_tokens;
                    const int fit_pages = kv.fitting_pages(primary_vram_bytes, max_pages);
                    vram_cap_tokens = std::max(vram_cap_tokens, fit_pages * kv.page_tokens);
                }
            }
            return {mem::CtxMode::auto_fit, std::max(16, vram_cap_tokens)};
        }
        if (ctx.mode == mem::CtxMode::auto_fit && fp.max_position_embeddings > 0 &&
            fp.max_position_embeddings < ctx.tokens) {
            return {mem::CtxMode::auto_fit, fp.max_position_embeddings};
        }
        return ctx;
    }
};

constexpr std::optional<std::size_t> effective_vram_budget(
    const DeviceSnapshot& dev, std::optional<std::size_t> requested_budget_bytes,
    std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
    if (!requested_budget_bytes.has_value() || *requested_budget_bytes == 0) return std::nullopt;
    const std::size_t cap_safety =
        explicit_reserve_bytes.has_value()
            ? min_size(*explicit_reserve_bytes, k_min_safety_bytes)
            : k_min_safety_bytes;
    return effective_vram_budget_bytes(*requested_budget_bytes, dev.process_used_bytes, cap_safety);
}

constexpr std::optional<std::size_t> effective_vram_budget(const DeviceSnapshot& dev,
                                                           const PlanRequest& req) noexcept {
    return effective_vram_budget(dev, req.vram_budget_bytes, req.vram_reserve_bytes);
}

struct LayerExpertPlan {
    int layer = 0;
    int fetch_scratch_slots = 0;
    int primary_vram_slots = 0;
    int peer_device_id = -1;
    int peer_vram_slots = 0;
    int ram_slots = 0;
    int nvme_slots = 0;
    bool is_elastic = false;
};

struct CardAllocation {
    int device_id = 0;
    std::size_t vram_floor_bytes = 0;
    std::size_t static_weights_bytes = 0;
    std::size_t expert_vram_bytes = 0;
    std::size_t kv_reserved_bytes = 0;
    std::size_t kv_initial_mapped_bytes = 0;
    std::size_t scratch_and_graph_bytes = 0;
    std::size_t estimated_free_vram_bytes = 0;
    int expert_slots_total = 0;
};

struct SpecPlanSummary {
    bool is_auto = true;
    spec::Kind kind = spec::Kind::none;
    int max_verify_nodes = 1;
    int initial_mtp_depth = 0;
    weights::QuantFormat drafter_format = weights::QuantFormat::bf16;
    std::string label;
};

struct Backing {
    const void* base = nullptr;
    std::size_t bytes = 0;

    bool operator==(const Backing&) const = default;
};

struct MemoryPlan {
    PoolConfig pool{};
    uint64_t source_id = 0;
    uint64_t snapshot_id = 0;
    std::optional<std::size_t> vram_budget_bytes{};
    bool has_unresolved_costs = false;
    bool is_feasible = false;
    std::optional<spec::Placement> drafter_placement;
    std::string reject_reason;
    kv::Format resolved_kv_format = kv::Format::fp8;
    bool is_embed_host = false;
    bool dense_fp8_repack = false;
    std::size_t dense_fp8_repack_bytes = 0;
    gpu::VisionMode vision_mode = gpu::VisionMode::off;
    std::size_t mem_bw_gbps = 0;
    int resident_layers = 0;
    int total_layers = 0;
    double resident_ratio = 1.0;
    std::vector<CardAllocation> cards;
    std::vector<LayerExpertPlan> expert_layers;
    std::size_t expert_ram_bytes = 0;
    std::size_t expert_mmap_bytes = 0;
    std::size_t expert_disjoint_host_bytes = 0;
    ExpertBacking expert_backing = ExpertBacking::none;
    bool lm_head_q6 = false;
    PleIoPreference resolved_ple_io = PleIoPreference::auto_pick;
    std::size_t ple_host_ram_bytes = 0;
    int resident_pages = 0;
    KvDisableReason kv_resident_disable_reason = KvDisableReason::none;
    std::size_t kv_elastic_reclaimable_bytes = 0;

    constexpr bool uses_kv_resident() const noexcept { return resident_pages > 0; }
    KvFormatFootprint kv_layout{};
    int recommended_max_slots = 1;
    std::size_t host_kv_budget_bytes = 0;
    KvDisableReason host_kv_disable_reason = KvDisableReason::none;
    bool is_wddm = false;
    bool vmm_ram_parking = false;
    std::size_t host_pin_limit_bytes = 0;
    std::size_t runtime_pin_overhead_bytes = 0;
    SpillMode resolved_spill_mode = SpillMode::gpu;
    bool spill_mode_explicit = false;
    bool gpu_floor_fits_reserved_kv = false;
    bool has_spilled_experts = false;
    bool allow_dual_dispatch = false;
    std::string spill_mode_fallback_reason;
    std::array<int, kv::k_format_count> max_startable_ctx_by_fmt{};
    std::optional<SpecPlanSummary> spec_plan;
    Snapshot observed{};
    Choice selected{};
    Fit refusal{};
    std::string adjustment;
};

struct PoolLimitsInput {
    int max_slots = 1;
    int recommended_max_slots = 1;
    int checkpoint_slots = 0;
    int max_spec_verify_rows = 0;
    int requested_max_batch_slots = 0;
    std::optional<int> requested_checkpoint_slots{};
    bool cache_isolation_enabled = true;
    bool use_multi_slot_spec = true;
    int max_neural_slots = 0;
    int max_suffix_slots = 0;
    int hybrid_max_decode_rows = 0;
    bool auto_expand_slots = false;
    bool use_drafter_placement_neural_cap = false;
    int max_decode_m = 0;
    int min_verify_rows = 0;
};
#ifndef __CUDACC__
static_assert(std::is_trivially_copyable_v<PoolLimitsInput>);
#endif

constexpr PoolLimits make_pool_limits(const PoolLimitsInput& in) noexcept {
    const int target_checkpoints =
        !in.cache_isolation_enabled
            ? 0
            : std::min(in.checkpoint_slots, in.requested_checkpoint_slots.value_or(1));
    return PoolLimits{
        .max_slots = in.max_slots,
        .recommended_max_slots = in.recommended_max_slots,
        .target_active_slots = in.requested_max_batch_slots ? in.requested_max_batch_slots : 2,
        .checkpoint_slots = in.checkpoint_slots,
        .target_checkpoint_slots = target_checkpoints,
        .max_spec_verify_rows = in.max_spec_verify_rows,
        .max_neural_slots = in.max_neural_slots,
        .max_suffix_slots = in.max_suffix_slots,
        .hybrid_max_decode_rows = in.hybrid_max_decode_rows,
        .auto_expand_slots = in.auto_expand_slots,
        .use_multi_slot_spec = in.use_multi_slot_spec,
        .use_drafter_placement_neural_cap = in.use_drafter_placement_neural_cap,
        .checkpoint_slots_explicit = in.requested_checkpoint_slots.has_value(),
        .max_decode_m = in.max_decode_m,
        .min_verify_rows = in.min_verify_rows,
    };
}

constexpr int kv_resident_max_step_rows(int verify_rows, int max_decode_m,
                                        int max_slots) noexcept {
    return std::max({1, verify_rows, max_decode_m, max_slots});
}

struct ReconcileInput {
    int planned_reserved_pages = 0;
    int initial_mapped_pages = 1;
    std::size_t free_vram_bytes = 0;
    std::size_t steady_floor_bytes = 0;
    std::optional<std::size_t> cap_bytes{};
    std::size_t observed_used_bytes = 0;
    std::size_t vmm_granularity_bytes = 0;
    std::size_t elastic_reclaimable_bytes = 0;
    KvFormatFootprint kv_layout{};
    bool uses_kv_resident = false;
    int resident_pages = 0;
    KvResidentCapability kv_resident{};
    int max_step_rows = 1;
    int prefill_chunk_tokens = 1;
    std::size_t host_pin_headroom_bytes = 0;
    std::size_t host_ram_headroom_bytes = k_size_max;
    std::size_t host_page_bytes = 4096;
    bool is_auto_ctx = false;
};

int reconcile_pages(const ReconcileInput& in) noexcept;

std::size_t kv_resident_grow_vram_bytes(const MemoryPlan& plan, std::size_t vmm_granularity_bytes,
                                        const KvResidentCapability& kv_resident, int max_decode_m,
                                        std::size_t host_page_bytes) noexcept;

DeviceSnapshot snapshot_device(int device_id, int primary_device_id = 0,
                               bool is_blas_prewarmed = false);

void apply_residency(MemoryPlan& plan, const ModelFootprint& footprint) noexcept;

PoolConfig pick_pool(const PoolLimits& limits, const MemoryPlan& plan, int prefill_chunk_tokens,
                     FunctionRef<bool(const PoolConfig&)> accepts,
                     bool prepare_only = false);

MemoryPlan plan(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                const ModelFootprint& footprint, const PlanRequest& request);

std::string format_layout(const MemoryPlan& plan, std::string_view stage, uint64_t generation,
                          std::span<const Backing> arenas, const Account& account);

std::string format_plan(const MemoryPlan& plan, bool as_json = false);

inline LayerExpertPlan layer_expert_plan_for(const MemoryPlan& plan, int layer,
                                             int experts) noexcept {
    for (const LayerExpertPlan& entry : plan.expert_layers) {
        if (entry.layer == layer) return entry;
    }
    return LayerExpertPlan{.layer = layer, .primary_vram_slots = experts};
}

constexpr bool is_layer_host_backed(const LayerExpertPlan& entry, int experts) noexcept {
    return entry.peer_vram_slots == 0 && (entry.primary_vram_slots < experts || entry.ram_slots > 0);
}

}  // namespace seppia::mem
