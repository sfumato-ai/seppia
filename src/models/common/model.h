#pragma once

#include "core/dma_wave.h"
#include "core/math.h"
#include "core/perf.h"
#include "lora/lora.h"
#include "mem/plan.h"
#include "models/common/kv_slabs.h"
#include "moe/cache_plan.h"
#include "nn/batch.h"
#include "seppia/edit.h"
#include "seppia/engine.h"
#include "seppia/function_ref.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/spec.h"
#include "seppia/types.h"
#include "seppia/weights_policy.h"
#include "vision/layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::cuda {
class Arena;
class Heap;
template <class Key, class Payload>
struct GraphCache;
}  // namespace seppia::cuda

namespace seppia::nn {
class SlotSampler;
}

namespace seppia::spec {
struct DraftBudget;
struct RoundSink;
class SuffixPool;
}  // namespace seppia::spec

namespace seppia::moe {
struct Cache;
class Spill;
}  // namespace seppia::moe

namespace seppia::models {

struct PagedKv;
class KvResident;

enum class ArchFamily : uint8_t {
    unknown = 0,
    inkling2,
    qwen3,
    qwen35,
    qwen4,
    llama,
    gemma,
    deepseek,
    nemochonk,
    muse_glimmer,
};

inline constexpr auto k_arch_family_names = std::to_array<std::pair<std::string_view, ArchFamily>>({
    {"unknown", ArchFamily::unknown},
    {"inkling2", ArchFamily::inkling2},
    {"qwen3", ArchFamily::qwen3},
    {"qwen35", ArchFamily::qwen35},
    {"qwen4", ArchFamily::qwen4},
    {"llama", ArchFamily::llama},
    {"gemma", ArchFamily::gemma},
    {"deepseek", ArchFamily::deepseek},
    {"nemochonk", ArchFamily::nemochonk},
    {"muse_glimmer", ArchFamily::muse_glimmer},
});

constexpr std::string_view name_of(ArchFamily family) noexcept {
    return lookup_name(k_arch_family_names, family);
}

static_assert(kv::k_format_count < 64u);
static_assert(spec::k_kind_names.size() < 64u);

constexpr uint64_t drafter_mask_bit(spec::Kind kind) noexcept {
    const auto idx = static_cast<unsigned>(kind);
    return idx < 64u ? (uint64_t{1} << idx) : uint64_t{0};
}

template <class... Formats>
constexpr uint64_t kv_mask(Formats... fmts) noexcept {
    return (uint64_t{0} | ... | kv::format_bit(fmts));
}

template <class... Kinds>
constexpr uint64_t drafter_mask(Kinds... kinds) noexcept {
    return (uint64_t{0} | ... | drafter_mask_bit(kinds));
}

inline constexpr uint64_t k_gqa_kv_mask = kv::k_all_format_mask;

inline constexpr uint64_t k_sealkv_mask =
    kv_mask(kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2);

struct FamilyCaps {
    bool has_runtime = false;
    bool supports_lora = false;
    bool supports_logprobs = false;
    spec::Kind default_drafter = spec::Kind::none;
    bool default_drafter_requires_mtp = false;
    uint64_t supported_kv_mask = 0;
    uint64_t supported_drafter_mask = 0;
    bool supports_native_hybrid = false;
    bool supports_peer_vram_experts = false;
    bool supports_ablation = false;
    bool supports_vision_resident = false;
    bool supports_tier_parking = true;
    bool supports_per_layer_policy = false;
    bool supports_embed_policy = false;
    bool supports_quant_override_dir = false;
    int max_verify_nodes = 16;
    int max_dflash2_cascade_passes = 1;
    nn::BatchSpec batch{};

    constexpr bool supports_kv(kv::Format fmt) const noexcept {
        return (supported_kv_mask & kv::format_bit(fmt)) != 0;
    }

    constexpr bool supports_drafter(spec::Kind kind) const noexcept {
        return (supported_drafter_mask & drafter_mask_bit(kind)) != 0;
    }

    constexpr bool supports_sealkv() const noexcept {
        return (supported_kv_mask & k_sealkv_mask) != 0;
    }
};

static_assert(std::is_trivially_copyable_v<FamilyCaps>);

struct DetectedModel {
    ArchFamily family = ArchFamily::unknown;
    std::string arch_name;
    ModelConfig config{};
};

struct RuntimeConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> host_table_path;
    std::optional<std::filesystem::path> drafter_path;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    std::optional<std::size_t> ple_cache_bytes;
    std::vector<lora::File> loras;
    gpu::VisionMode vision_mode = gpu::VisionMode::resident;
    bool is_vision_explicit = false;
    std::optional<vision::Layout> vision_layout;
    ModelConfig model{};
    gpu::Facts facts{};
    mem::Profile profile{};
    weights::Policy policy{};
    mem::MemoryPlan memory_plan{};
    std::size_t vram_floor_bytes = 0;
    std::size_t steady_vram_floor_bytes = 0;
    bool has_user_vram_limit = false;
    bool has_explicit_vram_reserve = false;
    int max_ctx_tokens = 65536;
    int cap_ctx_tokens = 65536;
    bool use_cuda_graphs = true;
    bool use_pruned_unembed = true;
    bool kv_grow = true;
    bool allow_prompt_skip = true;
    bool enable_spec = false;
    std::vector<std::filesystem::path> extra_weights;
    bool verify_pack = false;

    constexpr std::size_t inference_vram_floor_bytes() const noexcept {
        if (has_explicit_vram_reserve) return vram_floor_bytes;
        return steady_vram_floor_bytes > 0 ? steady_vram_floor_bytes : vram_floor_bytes;
    }

    constexpr std::optional<std::size_t> required_vram_floor() const noexcept {
        if (has_user_vram_limit) return vram_floor_bytes;
        return std::nullopt;
    }

    constexpr std::optional<std::size_t> inference_required_floor() const noexcept {
        if (has_user_vram_limit) return inference_vram_floor_bytes();
        return std::nullopt;
    }

    std::size_t planned_runtime_vram_reserve_bytes() const noexcept {
        if (memory_plan.cards.empty()) return 0;
        const mem::CardAllocation& card = memory_plan.cards.front();
        return mem::sat_add(card.kv_initial_mapped_bytes, card.scratch_and_graph_bytes);
    }
};

constexpr std::size_t weight_heap_reserve_bytes(std::size_t vram_bytes,
                                                std::size_t est_weights_bytes,
                                                std::size_t swizzle_bytes = 0) noexcept {
    constexpr std::size_t k_va_granularity_bytes = std::size_t{256} << 20;
    const std::size_t need = mem::sat_add(est_weights_bytes, swizzle_bytes);
    const std::size_t padded =
        mem::align_up_sat(mem::sat_add(need, mem::safety_bytes(vram_bytes)), k_va_granularity_bytes);
    return std::max(vram_bytes, padded);
}

constexpr bool can_pre_swizzle_nvfp4(std::size_t avail_above_floor_bytes,
                                     std::size_t est_weights_bytes, std::size_t swizzle_bytes,
                                     std::size_t runtime_reserve_bytes) noexcept {
    const std::size_t reserve =
        std::max(runtime_reserve_bytes, mem::safety_bytes(avail_above_floor_bytes));
    return avail_above_floor_bytes >=
           mem::sat_add(mem::sat_add(est_weights_bytes, swizzle_bytes), reserve);
}

constexpr std::size_t prefill_transient_vram_budget_bytes(
    std::size_t avail_above_floor_bytes, std::size_t fixed_chunk_bytes) noexcept {
    const std::size_t usable =
        mem::sat_sub(avail_above_floor_bytes, mem::safety_bytes(avail_above_floor_bytes));
    return mem::sat_sub(usable, fixed_chunk_bytes);
}

struct PrefillRequest {
    std::span<const int32_t> tokens;
    std::span<const PromptImage> images;
    int start_pos = 0;
    bool record_taps = false;
    CancelToken cancel{};
    int slot_id = 0;
    std::span<const int32_t> page_ids{};
    int total_seq_tokens = 0;
    bool wants_logits = true;
};

struct PrefillOut {
    const float* last_logits_dev = nullptr;
    int processed_tokens = 0;
    bool cancelled = false;
};

struct SampleRequest {
    int32_t slot_id = 0;
    const float* logits_dev = nullptr;
    int64_t logits_stride_elems = 0;
    int row_idx = -1;
    nn::SlotSampling sampling{};
    const uint32_t* bitmask_host = nullptr;
    int bitmask_stride_words = 0;
};

struct SpecRequest {
    const float* first_logits_dev = nullptr;
    int start_pos = 0;
    int max_new_tokens = 0;
    Sampling sampling{};
    std::span<const int32_t> stop_ids{};
    spec::Drafter* drafter = nullptr;
    spec::SuffixPool* suffix = nullptr;
    spec::DraftBudget* budget = nullptr;
    CancelToken cancel{};
    std::span<const int32_t> prompt_ids{};
    spec::RoundSink* sink = nullptr;
};

enum class KvResizeMode : uint8_t {
    grow = 0,
    shrink = 1,
    clamp_ctx = 2,
};

struct KvResizeRequest {
    KvResizeMode mode = KvResizeMode::grow;
    int target_pages = 0;
    int min_pages = 0;
    int tail_pages = 0;
    int max_ctx_tokens = 0;
    bool release_to_driver = false;
};

enum class KvPageOpKind : uint8_t {
    set_slot = 0,
    copy = 1,
    invalidate = 2,
};

struct KvPageOp {
    KvPageOpKind kind = KvPageOpKind::set_slot;
    int32_t slot_id = 0;
    std::span<const int32_t> pages{};
    std::span<const int32_t> src_pages{};
};

struct KvMemoryStats {
    std::size_t committed_bytes = 0;
    std::size_t reserved_bytes = 0;
    std::size_t reservoir_bytes = 0;
};

static_assert(std::is_trivially_copyable_v<KvMemoryStats>);

struct StateBundle {
    core::PackPlan vram_segments;
    std::size_t host_mirror_bytes = 0;
    bool requires_host_visible_sync = false;
    uint32_t family_magic = 0;
    uint32_t schema_version = 1;
    std::vector<int32_t> slot_metadata;

    std::size_t total_bytes() const noexcept {
        return vram_segments.total_bytes + host_mirror_bytes;
    }
    bool empty() const noexcept { return total_bytes() == 0; }
};

struct ModelInfo {
    const ModelConfig* config = nullptr;
    gpu::Facts facts{};
    gpu::Paths paths{};
    Stream stream = nullptr;
    const weights::edit::Plan* edit_plan = nullptr;
    const weights::Policy* resolved_policy = nullptr;
    uint64_t model_hash = 0;
    std::string_view family_name{};
    std::string_view default_model_id{};
    FamilyCaps caps{};
    int vocab_size = 0;
    int logits_row_stride = 0;
    int max_ctx_tokens = 0;
    kv::Format kv_format = kv::Format::bf16;
    std::size_t kv_bytes_per_page = 0;
    std::size_t kv_fixed_bytes = 0;
    int kv_page_tokens = 16;
    bool has_vision = false;
    vision::GridSpec vision_grid{};
    bool supports_sliced_vision = false;
    tier::RecurrentStateDtype recurrent_state_dtype = tier::RecurrentStateDtype::fp32;
    bool has_drafter = false;
    bool has_native_mtp = false;
    bool pruned_unembed_active = false;
    bool supports_paged_solo_spec = false;
    bool kv_resident_active = false;
    std::span<const int> verify_widths{};
    spec::SharedWeights shared_weights{};
    nn::BatchSpec batch_spec{};
};

struct MoeTier {
    moe::Cache* cache = nullptr;
    moe::Spill* spill = nullptr;
    const mem::MemoryPlan* plan = nullptr;
    cuda::GraphCache<nn::StepKey, std::monostate>* graphs = nullptr;
    Stream stream = nullptr;
    bool direct_experts = false;

    SpillStats spill_stats() const noexcept {
        std::lock_guard<std::mutex> lock(stats_mu_);
        return cached_spill_;
    }

    moe::CacheSummary cache_summary() const noexcept {
        std::lock_guard<std::mutex> lock(stats_mu_);
        return cached_summary_;
    }

    void set_cached_stats(const moe::CacheSummary& summary, const SpillStats& spill_st) noexcept {
        std::lock_guard<std::mutex> lock(stats_mu_);
        cached_summary_ = summary;
        cached_spill_ = spill_st;
    }

    bool has_remapped_experts() const noexcept {
        return has_remapped_experts_.load(std::memory_order_acquire);
    }

    void refresh_stats() noexcept;
    void bind_expert_dispatch(bool direct, bool trim_inactive = false, bool will_rewarm = false);

  private:
    mutable std::mutex stats_mu_;
    std::atomic<bool> has_remapped_experts_{false};
    moe::CacheSummary cached_summary_{};
    SpillStats cached_spill_{};
};

inline void init_perf_gates(const gpu::Facts& facts, const gpu::Paths& paths, bool graphs_enabled,
                            bool has_s8tc_moe, bool is_moe = true) {
    auto& perf = perf::state();
    perf.decode_graph().hit(graphs_enabled, "disabled by config", false);
    const bool l2_on = (paths.l2_evict_first) &&
                       facts.has_l2_evict_first && facts.has_l2_hints_compiled;
    const std::string_view l2_mode = l2_on ? std::string_view("cache_hint") : std::string_view{};
    perf.l2_hints().hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(facts), false,
                        l2_mode);
    if (paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo) {
        perf.prefill_gemm_pin().hit(true);
    } else if (gpu::prefers_pinned_prefill_gemm(facts)) {
        perf.prefill_gemm_pin().hit(false, "heuristic cuBLASLt", false);
    }
    if (is_moe) {
        perf.moe_mma().hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a || has_s8tc_moe,
                           "bf16 dequant MMA", false);
    } else {
        perf.moe_mma().hit(false, "dense model", false);
    }
}

inline void validate_mlp_steer_only(const weights::edit::Plan& edit_plan,
                                    std::string_view family_label) {
    if (!edit_plan.is_active()) return;
    if (edit_plan.kind != weights::edit::Kind::steer) {
        throw std::invalid_argument(std::string(family_label) +
                                    ": --ablate is not supported on this model family");
    }
    for (const weights::edit::Visit& v : edit_plan.attn) {
        if (v.is_active()) {
            throw std::invalid_argument(
                std::string(family_label) +
                ": attention-branch steering is not supported on this model family");
        }
    }
    for (const weights::edit::Visit& v : edit_plan.mlp) {
        if (v.has_ablation()) {
            throw std::invalid_argument(std::string(family_label) +
                                        ": --ablate is not supported on this model family");
        }
        if (v.has_steer() && v.steer_alpha != 1.0f) {
            throw std::invalid_argument(
                std::string(family_label) +
                ": only pre-scaled GGUF control vectors are supported");
        }
    }
}

class Model {
  public:
    static constexpr int32_t k_all_slots = -1;

    virtual ~Model() = default;

    virtual void prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                         spec::Drafter* drafter = nullptr) = 0;
    virtual nn::BatchOut step_batch(const nn::BatchRequest& req) = 0;
    virtual const float* step_logits(std::span<const int32_t> tokens, int pos) = 0;
    virtual nn::SlotSample sample_logits(const SampleRequest& req) = 0;
    virtual void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                    std::span<const int32_t> history_tokens) {
        (void)slot_id;
        (void)sampling;
        (void)history_tokens;
    }

    virtual spec::Stats run_spec_decode(const SpecRequest& req,
                                        FunctionRef<bool(std::span<const int32_t>)> on_tokens) = 0;
    virtual bool supports_solo_fastpath(const spec::Drafter& drafter,
                                        const Sampling& sampling) const noexcept {
        (void)drafter;
        (void)sampling;
        return !info_.kv_resident_active;
    }
    virtual std::unique_ptr<spec::Drafter> make_native_drafter(spec::Kind, const spec::Settings&,
                                                               int) {
        return nullptr;
    }
    virtual void bind_drafter(spec::Drafter* drafter) {
        info_.has_drafter = (drafter != nullptr);
    }

    virtual void init_batch_pool(const mem::PoolConfig& cfg) = 0;
    virtual void warm_graphs(std::span<const int> slot_buckets,
                             std::span<const int> verify_row_buckets,
                             std::size_t vram_floor_bytes = 0) = 0;
    virtual void clear_caches(bool graphs_only = false) = 0;
    virtual void recover() {}
    virtual std::size_t vision_encode_scratch_bytes(std::span<const PromptImage> images) const {
        if (images.empty() || !info_.has_vision) return 0;
        throw std::logic_error("vision: missing image memory layout provider");
    }
    virtual std::size_t deferred_working_bytes() const noexcept { return 0; }

    virtual int resize_kv(const KvResizeRequest& req) {
        (void)req;
        return info_.batch_spec.mapped_kv_pages;
    }
    virtual void reset_slot(int32_t slot_id) = 0;
    virtual void copy_slot(nn::SlotRef dst, nn::SlotRef src) = 0;
    virtual void update_kv_pages(const KvPageOp& op) { (void)op; }
    virtual bool describe_state_bundle(std::span<const int32_t> page_ids,
                                       std::optional<nn::SlotRef> state_slot,
                                       StateBundle& out_bundle,
                                       Stream prepare_stream = nullptr) {
        (void)page_ids;
        (void)state_slot;
        (void)prepare_stream;
        out_bundle = StateBundle{};
        return false;
    }
    virtual bool restore_slot_state(nn::SlotRef state_slot, std::span<const int32_t> metadata,
                                    Stream unpack_stream = nullptr) {
        (void)state_slot;
        (void)unpack_stream;
        return metadata.empty();
    }

    const ModelInfo& info() const noexcept { return info_; }
    PagedKv* kv_pool() noexcept { return kv_pool_; }
    const PagedKv* kv_pool() const noexcept { return kv_pool_; }
    MoeTier* moe() noexcept { return moe_; }
    const MoeTier* moe() const noexcept { return moe_; }
    nn::SlotSampler* sampler() noexcept { return slot_sampler_; }
    const nn::SlotSampler* sampler() const noexcept { return slot_sampler_; }

    const ModelConfig& config() const noexcept { return *info_.config; }
    const gpu::Facts& facts() const noexcept { return info_.facts; }
    const gpu::Paths& paths() const noexcept { return info_.paths; }
    Stream stream() const noexcept { return info_.stream; }
    const weights::edit::Plan& edit_plan() const noexcept { return *info_.edit_plan; }
    const weights::Policy& resolved_policy() const noexcept { return *info_.resolved_policy; }
    uint64_t model_hash() const noexcept { return info_.model_hash; }
    std::string_view family_name() const noexcept { return info_.family_name; }
    std::string_view default_model_id() const noexcept { return info_.default_model_id; }
    FamilyCaps family_caps() const noexcept { return info_.caps; }
    int vocab_size() const noexcept { return info_.vocab_size; }
    int logits_row_stride() const noexcept {
        return info_.logits_row_stride > 0 ? info_.logits_row_stride : info_.vocab_size;
    }
    int max_ctx_tokens() const noexcept { return info_.max_ctx_tokens; }
    kv::Format kv_format() const noexcept { return info_.kv_format; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept {
        if (ctx_tokens <= 0) return 0;
        if (info_.kv_bytes_per_page > 0 && info_.kv_page_tokens > 0) {
            const std::size_t pages =
                static_cast<std::size_t>(math::ceil_div(ctx_tokens, info_.kv_page_tokens));
            return pages * info_.kv_bytes_per_page + info_.kv_fixed_bytes;
        }
        return info_.config ? kv::total_bytes(info_.kv_format, ctx_tokens, *info_.config) : 0u;
    }
    bool has_vision() const noexcept { return info_.has_vision; }
    vision::GridSpec vision_grid() const noexcept { return info_.vision_grid; }
    bool supports_sliced_vision() const noexcept { return info_.supports_sliced_vision; }
    tier::RecurrentStateDtype recurrent_state_dtype() const noexcept {
        return info_.recurrent_state_dtype;
    }
    bool has_drafter() const noexcept { return info_.has_drafter; }
    bool has_native_mtp() const noexcept { return info_.has_native_mtp; }
    bool pruned_unembed_active() const noexcept { return info_.pruned_unembed_active; }
    bool has_width(int m) const noexcept {
        return m == 1 || std::ranges::find(info_.verify_widths, m) != info_.verify_widths.end();
    }
    std::span<const int> verify_widths() const noexcept { return info_.verify_widths; }
    spec::SharedWeights shared_weights() const noexcept { return info_.shared_weights; }
    nn::BatchSpec batch_spec() const noexcept { return info_.batch_spec; }
    std::vector<mem::Backing> working_arenas() const;
    bool supports_logprobs() const noexcept { return info_.caps.supports_logprobs; }
    bool supports_paged_solo_spec() const noexcept { return info_.supports_paged_solo_spec; }
    bool kv_resident_active() const noexcept { return info_.kv_resident_active; }
    int effective_prefill_chunk_tokens() const noexcept {
        return effective_prefill_chunk_tokens_.load(std::memory_order_acquire);
    }

    PrefillOut prefill(const PrefillRequest& req, spec::Drafter* drafter = nullptr) {
        PrefillOut out{};
        prefill(std::span<const PrefillRequest>(&req, 1), std::span<PrefillOut>(&out, 1), drafter);
        return out;
    }

    void invalidate_graphs() { clear_caches(true); }
    void reset_state() { reset_slot(k_all_slots); }

    int grow_kv_pages(int target_pages, int min_target_pages = 0) {
        return resize_kv({
            .mode = KvResizeMode::grow,
            .target_pages = target_pages,
            .min_pages = min_target_pages,
        });
    }
    int shrink_kv_pages(int target_pages, bool release_to_driver = false) {
        return resize_kv({
            .mode = KvResizeMode::shrink,
            .target_pages = target_pages,
            .release_to_driver = release_to_driver,
        });
    }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens, int checkpoint_tail_pages = 0) {
        (void)resize_kv({
            .mode = KvResizeMode::clamp_ctx,
            .tail_pages = checkpoint_tail_pages,
            .max_ctx_tokens = new_max_ctx_tokens,
        });
    }

    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
        update_kv_pages({KvPageOpKind::set_slot, slot_id, page_ids, {}});
    }
    void copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages) {
        update_kv_pages({KvPageOpKind::copy, 0, dst_pages, src_pages});
    }
    void invalidate_kv_pages(std::span<const int32_t> page_ids) {
        update_kv_pages({KvPageOpKind::invalidate, 0, page_ids, {}});
    }

    KvMemoryStats kv_memory_stats() const noexcept {
        return KvMemoryStats{
            kv_committed_bytes_.load(std::memory_order_acquire),
            kv_reserved_bytes_.load(std::memory_order_acquire),
            kv_reservoir_bytes_.load(std::memory_order_acquire),
        };
    }

    void set_kv_reservoir_bytes(std::size_t bytes) noexcept {
        kv_reservoir_bytes_.store(bytes, std::memory_order_release);
    }

    SpillStats spill_stats() const noexcept {
        return moe_ != nullptr ? moe_->spill_stats() : SpillStats{};
    }
    moe::Cache* expert_cache() noexcept {
        return moe_ != nullptr ? moe_->cache : nullptr;
    }
    moe::CacheSummary cache_summary() const noexcept {
        return moe_ != nullptr ? moe_->cache_summary() : moe::CacheSummary{};
    }

    void download_logits(const float* logits_dev, std::span<float> out_host) const;
    bool can_sleep_to_ram() const noexcept;
    bool sleep_to_ram(std::size_t ram_floor_bytes);
    bool wake_from_ram();
    std::size_t host_kv_pages_bytes(std::span<const int32_t> page_ids) const;
    void pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                            std::size_t len_bytes, std::byte* dst) const;
    void unpack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                              std::size_t len_bytes, const std::byte* src);
    KvResidentStats kv_resident_stats() const noexcept;

  protected:
    void set_kv_memory_stats(KvMemoryStats stats) noexcept {
        kv_committed_bytes_.store(stats.committed_bytes, std::memory_order_release);
        kv_reserved_bytes_.store(stats.reserved_bytes, std::memory_order_release);
        kv_reservoir_bytes_.store(stats.reservoir_bytes, std::memory_order_release);
    }

    void set_effective_prefill_chunk_tokens(int tokens) noexcept {
        effective_prefill_chunk_tokens_.store(tokens, std::memory_order_release);
    }

    void register_working_arenas(std::initializer_list<const cuda::Arena*> arenas) noexcept {
        working_arena_count_ = 0;
        for (const cuda::Arena* a : arenas) {
            if (a != nullptr && working_arena_count_ < working_arenas_.size()) {
                working_arenas_[working_arena_count_++] = a;
            }
        }
    }

    ModelInfo info_{};
    std::array<const cuda::Arena*, 4> working_arenas_{};
    uint8_t working_arena_count_ = 0;
    std::atomic<int> effective_prefill_chunk_tokens_{0};
    std::atomic<std::size_t> kv_committed_bytes_{0};
    std::atomic<std::size_t> kv_reserved_bytes_{0};
    std::atomic<std::size_t> kv_reservoir_bytes_{0};
    PagedKv* kv_pool_ = nullptr;
    KvResident* kv_resident_ = nullptr;
    MoeTier* moe_ = nullptr;
    nn::SlotSampler* slot_sampler_ = nullptr;
    cuda::Heap* weight_heap_ = nullptr;
};

}  // namespace seppia::models
