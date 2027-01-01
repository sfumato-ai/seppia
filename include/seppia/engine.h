#pragma once

#include "seppia/edit.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/mem.h"
#include "seppia/sampling.h"
#include "seppia/spec.h"
#include "seppia/tier.h"
#include "seppia/types.h"
#include "seppia/vision.h"
#include "seppia/weights_policy.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia {

struct PromptImageDigest {
    vision::GridSpec grid{};
    std::array<uint64_t, 4> sha256{};
    bool valid = false;
};

struct PromptImage {
    int token_pos = 0;
    int height_px = 0;
    int width_px = 0;
    std::shared_ptr<const std::vector<uint8_t>> rgb;
    PromptImageDigest cached_digest{};
};

struct Prompt {
    std::span<const int32_t> ids;
    std::span<const PromptImage> images;
    std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
    int checkpoint_split_count = 0;
    uint64_t tenant_ns = 0;
    bool cache_parkable = true;
    bool cache_prompt = true;

    constexpr tier::TenantKey tenant_key() const noexcept {
        return tier::TenantKey{tenant_ns, cache_parkable};
    }
};

enum class ReuseMode : uint8_t {
    none,
    extend,
    checkpoint,
    parked,
};

inline constexpr auto k_reuse_names = std::to_array<std::pair<std::string_view, ReuseMode>>({
    {"none", ReuseMode::none},
    {"extend", ReuseMode::extend},
    {"checkpoint", ReuseMode::checkpoint},
    {"parked", ReuseMode::parked},
});

constexpr std::string_view name_of(ReuseMode m) noexcept { return lookup_name(k_reuse_names, m); }

struct GenerateStats {
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int cache_created_tokens = 0;
    int generated_tokens = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
    double queue_wait_s = 0.0;
    int spec_rounds = 0;
    int spec_plain_rounds = 0;
    int spec_draft_tokens = 0;
    int spec_accepted_tokens = 0;
    float spec_cal = 1.0f;
    ReuseMode reuse = ReuseMode::none;
    tier::Location reuse_location = tier::Location::host_ram;
    FinishReason finish = FinishReason::stop;
};

struct WarmStats {
    int prefix_tokens = 0;
    int reused_tokens = 0;
    ReuseMode reuse = ReuseMode::none;
    double prefill_s = 0.0;
    bool parked = false;
    tier::Fingerprint fingerprint{};
    tier::Stats parking{};
};

enum class LoraMode : uint8_t {
    folded,
    dynamic,
};

inline constexpr auto k_lora_mode_names = std::to_array<std::pair<std::string_view, LoraMode>>({
    {"folded", LoraMode::folded},
    {"dynamic", LoraMode::dynamic},
});

constexpr std::string_view name_of(LoraMode m) noexcept {
    return lookup_name(k_lora_mode_names, m);
}

struct LoraAdapterSpec {
    std::string id;
    std::filesystem::path path;
    float strength = 1.0f;
    LoraMode mode = LoraMode::folded;
};

struct LoraAdapterInfo {
    std::string id;
    std::string path_utf8;
    float strength = 1.0f;
    LoraMode mode = LoraMode::folded;
};

struct PerfGates {
    std::string decode_graph;
    std::string spec_graph;
    std::string mega_graph;
    std::string wide_suffix;
    std::string batch_tree;
    std::string l2_hints;
    std::string l2_persist;
    std::string prefill_gemm_pin;
    std::string sliding_l2_split;
    std::string moe_mma;
    uint64_t live_graph_inst_count = 0;
    std::vector<std::pair<std::string, uint64_t>> fallback_notes;
};

struct SpillStats {
    bool is_active = false;
    SpillMode mode = SpillMode::gpu;
    double hit_pct = 0.0;
    uint64_t cpu_misses = 0;
    uint64_t promotions = 0;
    int crossover_tokens = 0;
    float miss_frac_ema = 0.0f;
    double measured_pcie_gbps = 0.0;
    std::size_t off_gpu_expert_bytes = 0;
    int elastic_layers = 0;
    int spilled_layers = 0;
    int min_layer_live_slots = 0;
    int max_layer_slots = 0;
    int direct_experts = 0;
};

static_assert(std::is_trivially_copyable_v<SpillStats>);

enum class MemoryTier : uint8_t { vram = 0, pinned_ram = 1, system_ram = 2, disk = 3 };

constexpr std::string_view name_of(MemoryTier tier) noexcept {
    switch (tier) {
        case MemoryTier::vram: return "vram";
        case MemoryTier::pinned_ram: return "pinned_ram";
        case MemoryTier::system_ram: return "system_ram";
        case MemoryTier::disk: return "disk";
    }
    return "unknown";
}

struct MemoryTierBudget {
    MemoryTier tier = MemoryTier::vram;
    std::string label;
    uint64_t total_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t budget_cap_bytes = 0;
    uint64_t floor_bytes = 0;
    uint64_t pinned_bytes = 0;
};

struct MemorySegment {
    MemoryTier tier = MemoryTier::vram;
    std::string kind;
    std::string owner;
    std::string label;
    uint64_t used_bytes = 0;
    uint64_t reserved_bytes = 0;
    uint64_t slots_used = 0;
    uint64_t slots_max = 0;
};

struct LayerResidency {
    uint16_t layer_idx = 0;
    uint16_t gpu_slots = 0;
    uint16_t total_slots = 0;
};

struct MemoryMap {
    std::vector<MemoryTierBudget> tiers;
    std::vector<MemorySegment> segments;
    std::vector<LayerResidency> layers;
};

static_assert(std::is_trivially_copyable_v<LayerResidency>);

struct LiveStats {
    std::string model_id;
    std::string gpu_name;
    std::string gpu_pci_bus_id;
    int gpu_cc = 0;
    bool gpu_has_sm120a = false;
    int gpu_sms = 0;
    std::size_t mem_bw_gbps = 0;
    std::size_t vram_used_bytes = 0;
    std::size_t vram_total_bytes = 0;
    double ready_s = 0.0;
    std::string precision_name;
    std::string dense_summary;
    int resident_layers = 0;
    int total_layers = 0;
    bool embed_on_host = false;
    kv::Format kv_format = kv::Format::int8;
    std::size_t kv_bytes = 0;
    std::size_t kv_vmm_committed_bytes = 0;
    std::size_t kv_vmm_reserved_bytes = 0;
    std::size_t kv_vmm_reservoir_bytes = 0;
    int kv_mapped_pages = 0;
    int kv_reserved_pages = 0;
    bool kv_resident_active = false;
    int kv_resident_pages = 0;
    double kv_resident_hit_pct = 0.0;
    int moe_cache_live_slots = 0;
    int moe_cache_max_slots = 0;
    int moe_cache_direct_experts = 0;
    std::size_t moe_vram_used_bytes = 0;
    double live_prefill_tok_s = 0.0;
    double live_decode_tok_s = 0.0;
    int live_spec_draft_k = 0;
    double live_spec_tokens_per_round = 0.0;
    int max_ctx_tokens = 0;
    int used_ctx_tokens = 0;
    int prefill_chunk_tokens = 0;
    int active_slots = 0;
    int max_slots = 1;
    spec::Kind drafter = spec::Kind::none;
    std::string drafter_label;
    bool drafter_is_auto = true;
    float drafter_min_confidence = 0.0f;
    std::size_t drafter_workspace_bytes = 0;
    weights::edit::Kind edit_kind = weights::edit::Kind::none;
    bool has_vision = false;
    bool pruned_unembed_active = false;
    int batch_size_current = 0;
    int batch_size_max = 1;
    uint64_t preemptions = 0;
    int parked_requests = 0;
    PerfGates perf_gates{};
    SpillStats spill{};
    std::vector<LoraAdapterInfo> active_loras;
    tier::Stats parking{};
    GenerateStats last_request{};
    MemoryMap memory_map{};
};

struct Options {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    std::optional<std::size_t> ple_cache_bytes;
    std::vector<LoraAdapterSpec> loras;
    int device_index = 0;
    bool use_cuda_graphs = true;
    bool strict_fastpath = false;
    bool use_pruned_unembed = true;
    bool kv_grow = true;
    gpu::KvResidentMode kv_resident_mode = gpu::KvResidentMode::auto_pick;
    int kv_resident_tokens = 0;
    bool allow_prompt_skip = true;
    int max_batch_slots = 0;
    tier::CacheIsolation cache_isolation = tier::CacheIsolation::global;
    int itl_target_ms = 0;
    int kv_idle_reclaim_ms = 60000;
    bool use_multi_slot_spec = true;
    std::size_t vram_budget_bytes = 0;
    std::optional<std::size_t> vram_reserve_bytes;
    std::optional<std::size_t> moe_host_bytes;
    SpillMode spill_mode = SpillMode::auto_pick;
    bool lm_head_q6 = false;
    std::vector<int> peer_gpu_ids;
    std::vector<std::pair<int, std::size_t>> plan_reclaim_bytes;
    std::optional<int> kv_pool_tokens;
    int kv_pool_floor_tokens = 0;
    mem::Preset preset = mem::Preset::auto_pick;
    mem::Overrides overrides{};
    std::optional<std::string> layer_policy_spec;
    weights::LayerOverrides weight_overrides{};
    spec::Settings drafter{};
    tier::Settings tier{};
    weights::edit::Settings edit{};
    std::vector<std::filesystem::path> extra_weights;
    bool verify_pack = false;
    bool prefer_vision_resident = false;
    std::optional<int> checkpoint_slots{};
};

class TokenStream {
  public:
    virtual ~TokenStream() = default;
    virtual bool on_tokens(std::span<const int32_t> tokens) = 0;
    virtual void on_prefill(int /*reused_tokens*/, int /*cache_created_tokens*/) {}
    virtual void on_token_logprobs(std::span<const TokenLogprob> /*logprobs*/) {}
    virtual void on_prefill_progress(int /*done*/, int /*total*/) {}
};

struct NullTokenStream final : TokenStream {
    bool on_tokens(std::span<const int32_t>) override { return true; }
};

class Engine {
  public:
    virtual ~Engine() = default;

    virtual std::string_view model_id() const noexcept = 0;
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual bool has_vision() const noexcept = 0;
    virtual bool supports_logprobs() const noexcept { return false; }
    virtual bool supports_prompt_logprobs() const noexcept { return false; }
    virtual bool supports_batched_submit() const noexcept { return max_batch_slots() > 1; }
    virtual int max_batch_slots() const noexcept { return 1; }
    virtual vision::GridSpec vision_grid() const noexcept { return vision::GridSpec{}; }
    virtual bool supports_sliced_vision() const noexcept { return false; }
    virtual int vision_tile_px() const noexcept { return vision_grid().tile_px; }
    virtual std::span<const int> device_indices() const noexcept {
        return std::span<const int>(&device_index_, 1);
    }
    virtual std::size_t resident_vram_bytes() const noexcept { return 0; }
    virtual bool can_sleep_to_ram() const noexcept { return false; }
    virtual bool sleep_to_ram(std::size_t /*ram_floor_bytes*/) { return false; }
    virtual bool wake_from_ram() { return false; }
    virtual bool is_parked() const noexcept { return false; }
    virtual void clear_caches(tier::TierMask /*mask*/ = tier::TierMask::all) {}
    virtual std::size_t flush_kv_to_disk() { return 0; }
    virtual int max_batch() const noexcept { return 1; }
    virtual bool set_max_batch_limit(int max_batch) noexcept { return max_batch == 1; }
    virtual bool is_healthy() const noexcept { return true; }
    virtual LiveStats live_stats() const = 0;
    virtual MemoryMap memory_map() const { return {}; }

    virtual GenerateStats generate(const Prompt& prompt, int max_new_tokens,
                                   const Sampling& sampling,
                                   std::span<const int32_t> stop_ids, TokenStream& stream,
                                   CancelToken cancel = {}) = 0;

    virtual WarmStats warm_prefix(std::span<const int32_t> prefix) {
        NullTokenStream sink{};
        const GenerateStats g = generate(Prompt{prefix, {}}, 0, Sampling{}, {}, sink);
        WarmStats out;
        out.prefix_tokens = g.prompt_tokens;
        out.reused_tokens = g.reused_tokens;
        out.reuse = g.reuse;
        out.prefill_s = g.prefill_s;
        out.parking = live_stats().parking;
        return out;
    }

  protected:
    int device_index_ = 0;
};

template <class Fn>
    requires std::invocable<Fn&, std::span<const int32_t>>
inline GenerateStats generate_tokens(Engine& engine, const Prompt& prompt, int max_new_tokens,
                                     const Sampling& sampling, std::span<const int32_t> stop_ids,
                                     Fn&& on_tokens, CancelToken cancel = {}) {
    struct LambdaStream final : TokenStream {
        Fn& fn;
        explicit LambdaStream(Fn& f) noexcept : fn(f) {}
        bool on_tokens(std::span<const int32_t> tokens) override {
            if constexpr (std::is_void_v<std::invoke_result_t<Fn&, std::span<const int32_t>>>) {
                fn(tokens);
                return true;
            } else {
                return static_cast<bool>(fn(tokens));
            }
        }
    };
    LambdaStream stream(on_tokens);
    return engine.generate(prompt, max_new_tokens, sampling, stop_ids, stream, cancel);
}

std::unique_ptr<Engine> open_engine(const Options& options);

}  // namespace seppia
