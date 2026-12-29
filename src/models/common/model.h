#pragma once

#include "cuda/dma.h"
#include "core/perf.h"
#include "lora/lora.h"
#include "models/common/batch.h"
#include "models/common/kv_slabs.h"
#include "vision/layout.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "mem/plan.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights_policy.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::spec {
class SpecGate;
}

namespace seppia::models {

struct MoeCache;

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
static_assert(draft::k_kind_names.size() < 64u);

constexpr uint64_t kv_mask_bit(kv::Format fmt) noexcept {
    const auto idx = static_cast<unsigned>(fmt);
    return idx < 64u ? (uint64_t{1} << idx) : uint64_t{0};
}

constexpr uint64_t drafter_mask_bit(draft::Kind kind) noexcept {
    const auto idx = static_cast<unsigned>(kind);
    return idx < 64u ? (uint64_t{1} << idx) : uint64_t{0};
}

template <class... Formats>
constexpr uint64_t kv_mask(Formats... fmts) noexcept {
    return (uint64_t{0} | ... | kv_mask_bit(fmts));
}

template <class... Kinds>
constexpr uint64_t drafter_mask(Kinds... kinds) noexcept {
    return (uint64_t{0} | ... | drafter_mask_bit(kinds));
}

inline constexpr uint64_t k_all_kv_mask = (uint64_t{1} << kv::k_format_count) - uint64_t{1};

inline constexpr uint64_t k_gqa_kv_mask =
    kv_mask(kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
            kv::Format::seal42, kv::Format::seal3, kv::Format::seal2);

inline constexpr uint64_t k_sealkv_mask =
    kv_mask(kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2);

struct FamilyCaps {
    bool has_runtime = false;
    bool supports_lora = false;
    bool supports_logprobs = false;
    draft::Kind default_drafter = draft::Kind::none;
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
    BatchSpec batch{};

    constexpr bool supports_kv(kv::Format fmt) const noexcept {
        return (supported_kv_mask & kv_mask_bit(fmt)) != 0;
    }

    constexpr bool supports_drafter(draft::Kind kind) const noexcept {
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
    gpu::Profile profile{};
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
};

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

struct SpecRoundSink {
    virtual ~SpecRoundSink() = default;
    virtual bool before_round(int /*pos_tokens*/, int /*max_verify_tokens*/) { return true; }
    virtual bool after_round(int /*new_pos_tokens*/,
                             std::span<const int32_t> /*committed_tokens*/) {
        return true;
    }
    virtual std::chrono::steady_clock::time_point now() {
        return std::chrono::steady_clock::now();
    }
    virtual spec::SpecGate* gate() noexcept { return nullptr; }
};

struct PrefillResult {
    const float* last_logits_dev = nullptr;
    int processed_tokens = 0;
    bool cancelled = false;
};

struct KvMemoryStats {
    std::size_t committed_bytes = 0;
    std::size_t reserved_bytes = 0;
};

static_assert(std::is_trivially_copyable_v<KvMemoryStats>);

struct StateBundle {
    cuda::PackPlan vram_segments;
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

struct ElasticCacheState {
    int live_slots = 0;
    int max_slots = 0;
    std::size_t moe_vram_used_bytes = 0;
    std::size_t spill_lent_bytes = 0;
    bool partial = false;
    std::vector<LayerResidency> layer_residency;
    int direct_experts = 0;

    bool is_degraded() const noexcept {
        return partial || (max_slots > 0 && live_slots < max_slots) || spill_lent_bytes > 0;
    }
};

struct SpecStats {
    int generated_tokens = 0;
    int rounds = 0;
    int draft_tokens = 0;
    int accepted_tokens = 0;
    FinishReason finish = FinishReason::stop;
    bool drafter_synced = true;
};

constexpr FinishReason finish_reason_of(bool cancel, bool stop, bool len,
                                        bool ctx = false) noexcept {
    return stop   ? FinishReason::stop
         : len    ? FinishReason::length
         : ctx    ? FinishReason::ctx_limit
         : cancel ? FinishReason::cancelled
                  : FinishReason::ctx_limit;
}

inline void init_perf_gates(const gpu::Facts& facts, const gpu::Paths& paths, bool graphs_enabled,
                            bool has_s8tc_moe, bool is_moe = true) {
    auto& ps = perf::state();
    ps.decode_graph().hit(graphs_enabled, "disabled by config", false);
    const bool l2_on = (paths.l2_evict_first) &&
                       facts.has_l2_evict_first && facts.has_l2_hints_compiled;
    const std::string_view l2_mode = l2_on ? std::string_view("cache_hint") : std::string_view{};
    ps.l2_hints().hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(facts), false, l2_mode);
    if (paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo) {
        ps.prefill_gemm_pin().hit(true);
    } else if (gpu::prefers_pinned_prefill_gemm(facts)) {
        ps.prefill_gemm_pin().hit(false, "heuristic cuBLASLt", false);
    }
    if (is_moe) {
        ps.moe_mma().hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a || has_s8tc_moe,
                         "bf16 dequant MMA", false);
    } else {
        ps.moe_mma().hit(false, "dense model", false);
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

inline std::vector<mem::Backing> arena_backings(const auto&... arenas) {
    return {{arenas.data(), arenas.capacity_bytes()}...};
}

class Model {
  public:
    virtual ~Model() = default;

    virtual const ModelConfig& config() const noexcept = 0;
    virtual const gpu::Facts& facts() const noexcept = 0;
    virtual const gpu::Paths& paths() const noexcept = 0;
    virtual Stream stream() const noexcept = 0;
    virtual void sync_pending_draft_prompt() noexcept {}
    virtual void recover() {}
    virtual const weights::edit::Plan& edit_plan() const noexcept = 0;
    virtual const weights::Policy& resolved_policy() const noexcept = 0;
    virtual uint64_t model_hash() const noexcept = 0;
    virtual std::string_view family_name() const noexcept = 0;
    virtual std::string_view default_model_id() const noexcept = 0;
    virtual FamilyCaps family_caps() const noexcept { return {}; }
    draft::Kind default_drafter_kind() const noexcept {
        const FamilyCaps caps = family_caps();
        if (caps.default_drafter == draft::Kind::none) return draft::Kind::none;
        if (caps.default_drafter_requires_mtp && !has_native_mtp()) return draft::Kind::none;
        return caps.default_drafter;
    }
    virtual int vocab_size() const noexcept = 0;
    virtual int logits_row_stride() const noexcept { return vocab_size(); }
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual void clamp_max_ctx_tokens(int new_max_ctx_tokens, int checkpoint_tail_pages = 0) = 0;
    virtual kv::Format kv_format() const noexcept = 0;
    virtual std::size_t kv_bytes_for(int ctx_tokens) const noexcept {
        return kv::total_bytes(kv_format(), ctx_tokens, config());
    }
    virtual bool has_vision() const noexcept = 0;
    virtual vision::GridSpec vision_grid() const noexcept { return vision::GridSpec{}; }
    virtual bool supports_sliced_vision() const noexcept { return false; }
    virtual int vision_tile_px() const noexcept { return vision_grid().tile_px; }
    virtual std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const {
        if (images.empty() || !has_vision()) return 0;
        throw std::logic_error("vision: missing image memory layout provider");
    }
    virtual tier::RecurrentStateDtype recurrent_state_dtype() const noexcept {
        return tier::RecurrentStateDtype::fp32;
    }
    virtual bool has_drafter() const noexcept = 0;
    virtual bool has_native_mtp() const noexcept { return false; }
    virtual bool pruned_unembed_active() const noexcept { return false; }
    virtual bool has_width(int m) const noexcept = 0;
    virtual std::span<const int> verify_widths() const noexcept = 0;

    virtual draft::SharedWeights shared_drafter_weights() const noexcept = 0;
    virtual std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind, const draft::Settings&, int) {
        return nullptr;
    }
    virtual void bind_drafter(draft::Drafter* drafter) = 0;
    virtual BatchSpec batch_spec() const noexcept = 0;
    virtual std::vector<mem::Backing> working_arenas() const { return {}; }
    virtual void init_batch_pool(const PoolConfig& cfg) = 0;
    virtual void warm_batch_graphs(std::span<const int> slot_buckets,
                                   std::span<const int> verify_row_buckets,
                                   std::size_t vram_floor_bytes = 0) = 0;
    virtual int grow_kv_pages(int target_pages, int min_target_pages = 0) {
        (void)target_pages;
        (void)min_target_pages;
        return batch_spec().mapped_kv_pages;
    }
    virtual int shrink_kv_pages(int target_pages, bool release_to_driver = false) {
        (void)target_pages;
        (void)release_to_driver;
        return batch_spec().mapped_kv_pages;
    }
    virtual void reset_state() = 0;
    virtual void reset_slot(int32_t slot_id) = 0;
    virtual void set_slot_pages(int32_t /*slot_id*/, std::span<const int32_t> /*page_ids*/) {}
    virtual void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                    std::span<const int32_t> history_tokens) = 0;
    virtual bool slot_has_modifiers(int32_t /*slot_id*/) const noexcept { return false; }
    virtual void commit_slot_tokens(int32_t /*slot_id*/,
                                    std::span<const int32_t> /*tokens*/) {}
    virtual void copy_slot(SlotRef dst, SlotRef src) = 0;
    virtual void copy_kv_pages(std::span<const int32_t> /*dst_pages*/,
                               std::span<const int32_t> /*src_pages*/) {}
    virtual void invalidate_kv_pages(std::span<const int32_t> /*page_ids*/) {}
    virtual std::size_t host_kv_pages_bytes(std::span<const int32_t> /*page_ids*/) const {
        return 0;
    }
    virtual void pack_host_kv_pages(std::span<const int32_t> /*page_ids*/,
                                    std::size_t /*offset_bytes*/, std::size_t /*len_bytes*/,
                                    std::byte* /*dst*/) const {}
    virtual void unpack_host_kv_pages(std::span<const int32_t> /*page_ids*/,
                                      std::size_t /*offset_bytes*/, std::size_t /*len_bytes*/,
                                      const std::byte* /*src*/) {}
    virtual KvResidentStats kv_resident_stats() const noexcept { return {}; }
    virtual SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                const uint32_t* bitmask_host = nullptr,
                                                int bitmask_stride_words = 0) = 0;
    virtual SlotSampleResult sample_logits_row(int32_t /*slot_id*/, const float* /*logits_dev*/,
                                               int64_t /*logits_stride_elems*/, int /*row_idx*/,
                                               const SlotSampling& /*sampling*/,
                                               const uint32_t* /*bitmask_host*/ = nullptr,
                                               int /*bitmask_stride_words*/ = 0) {
        return {};
    }
    virtual BatchResult step_batch(const BatchRequest& req) = 0;
    virtual void prepare_transfer(Stream /*stream*/, std::optional<SlotRef> /*state_slot*/) {}
    virtual bool describe_state_bundle(std::span<const int32_t> /*page_ids*/,
                                       std::optional<SlotRef> /*state_slot*/,
                                       StateBundle& out_bundle) const {
        out_bundle = StateBundle{};
        return false;
    }
    virtual void finalize_unpack(Stream /*stream*/, std::optional<SlotRef> /*state_slot*/) {}
    virtual bool apply_slot_metadata(SlotRef /*state_slot*/,
                                     std::span<const int32_t> metadata) {
        return metadata.empty();
    }

    virtual void set_inputs(std::span<const int32_t> tokens, int position) = 0;
    virtual const float* run_step(int m) = 0;
    virtual const float* run_step_eager(int m) = 0;
    virtual void run_greedy_step1() = 0;
    virtual const float* decode_logits(int32_t token, int position) = 0;

    virtual PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) = 0;
    virtual std::vector<PrefillResult> prefill_batch(std::span<const PrefillRequest> reqs,
                                                     draft::Drafter* drafter = nullptr) {
        std::vector<PrefillResult> out;
        out.reserve(reqs.size());
        for (const PrefillRequest& req : reqs) {
            out.push_back(prefill(req, drafter));
        }
        return out;
    }
    bool supports_logprobs() const noexcept { return family_caps().supports_logprobs; }
    virtual bool supports_paged_solo_spec() const noexcept { return false; }

    virtual SpecStats run_spec_decode(const float* first_logits_dev, int start_pos,
                                      int max_new_tokens, const Sampling& sampling,
                                      std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                                      SpecRoundSink* sink = nullptr) = 0;

    virtual void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const = 0;

    virtual bool can_sleep_to_ram() const noexcept { return false; }
    virtual bool sleep_to_ram(std::size_t /*ram_floor_bytes*/) { return false; }
    virtual bool wake_from_ram() { return false; }
    virtual void clear_caches() = 0;
    virtual void invalidate_graphs() {}
    virtual KvMemoryStats kv_memory_stats() const noexcept = 0;
    virtual SpillStats spill_stats() const noexcept { return {}; }
    virtual MoeCache* expert_cache() noexcept { return nullptr; }
    virtual void bind_expert_dispatch(bool /*direct*/, bool /*trim_inactive*/ = false) {
        throw std::logic_error("no expert cache");
    }
    virtual ElasticCacheState elastic_cache_state() const noexcept { return {}; }
    virtual int effective_prefill_chunk_tokens() const noexcept { return 0; }
};

inline uint64_t resolve_seed(std::optional<uint64_t> seed) {
    if (seed.has_value()) return *seed;
    thread_local std::mt19937_64 rng([] {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd()};
        return std::mt19937_64(seq);
    }());
    return rng();
}

}
