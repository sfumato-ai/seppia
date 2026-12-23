#pragma once

#include "core/dma_batch.h"
#include "core/perf.h"
#include "models/common/batch.h"
#include "models/common/vision/layout.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "gpu/layout.h"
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

namespace seppia::model {
struct MoeCacheBank;
}

namespace seppia::draft {
class SpecPolicy;
}

namespace seppia::models {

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

struct DetectedModel {
    ArchFamily family = ArchFamily::unknown;
    std::string arch_name;
    ModelConfig config{};
};

inline namespace v084 {

struct RuntimeConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    std::optional<std::filesystem::path> drafter_path;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    std::optional<std::size_t> ple_cache_bytes;
    std::vector<std::pair<std::filesystem::path, float>> loras;
    gpu::VisionMode vision_mode = gpu::VisionMode::resident;
    bool is_vision_explicit = false;
    std::optional<vision_host::Layout> vision_layout;
    ModelConfig model = ModelConfig::inkling2_mini();
    gpu::Facts facts{};
    gpu::Profile profile{};
    weights::Policy policy{};
    gpu::MemoryPlan memory_plan{};
    std::size_t vram_floor_bytes = 0;
    bool has_user_vram_limit = false;
    int max_ctx_tokens = 65536;
    int cap_ctx_tokens = 65536;
    bool use_cuda_graphs = true;
    bool use_pruned_unembed = true;
    bool kv_grow = true;
    bool allow_prompt_skip = true;
    bool enable_spec = false;
    std::vector<std::filesystem::path> extra_weights;
    bool verify_pack = false;

    std::optional<std::size_t> required_vram_floor() const noexcept {
        if (has_user_vram_limit) return vram_floor_bytes;
        return std::nullopt;
    }
};

}  // namespace v084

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

struct SpecRoundHook {
    std::function<bool(int pos_tokens, int max_verify_tokens)> before_round;
    std::function<bool(int new_pos_tokens, std::span<const int32_t> committed_tokens)> after_round;
    draft::SpecPolicy* spec_policy = nullptr;
    std::function<std::chrono::steady_clock::time_point()> clock;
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

static_assert(std::is_trivially_copyable_v<KvMemoryStats> &&
              !std::is_polymorphic_v<KvMemoryStats>);

struct ElasticCacheState {
    int live_slots = 0;
    int max_slots = 0;
    std::size_t spill_lent_bytes = 0;
    bool partial = false;

    constexpr bool is_degraded() const noexcept {
        return partial || (max_slots > 0 && live_slots < max_slots) || spill_lent_bytes > 0;
    }
};

static_assert(std::is_trivially_copyable_v<ElasticCacheState> &&
              !std::is_polymorphic_v<ElasticCacheState>);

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
    ps.decode_graph.hit(graphs_enabled, "disabled by config", false);
    const bool l2_on = paths.l2_hints == gpu::L2HintMode::evict_first;
    ps.l2_hints.hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(facts), false);
    if (paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo) {
        ps.prefill_gemm_pin.hit(true);
    } else if (gpu::prefers_pinned_prefill_gemm(facts)) {
        ps.prefill_gemm_pin.hit(false, "heuristic cuBLASLt", false);
    }
    if (is_moe) {
        ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a || has_s8tc_moe,
                       "bf16 dequant MMA", false);
    } else {
        ps.moe_mma.hit(false, "dense model", false);
    }
}

inline std::vector<gpu::Backing> arena_backings(const auto&... arenas) {
    return {{arenas.data(), arenas.capacity_bytes()}...};
}

class ModelRuntime {
  public:
    virtual ~ModelRuntime() = default;

    virtual const ModelConfig& config() const noexcept = 0;
    virtual const gpu::Facts& facts() const noexcept = 0;
    virtual const gpu::Paths& paths() const noexcept = 0;
    virtual Stream stream() const noexcept = 0;
    virtual void sync_pending_draft_prompt() noexcept {}
    virtual void recover() {}
    virtual const edit::Plan& edit_plan() const noexcept = 0;
    virtual const weights::Policy& resolved_policy() const noexcept = 0;
    virtual uint64_t model_hash() const noexcept = 0;
    virtual std::string_view family_name() const noexcept = 0;
    virtual std::string_view default_model_id() const noexcept = 0;
    virtual draft::Kind default_drafter_kind() const noexcept { return draft::Kind::none; }
    virtual int vocab_size() const noexcept = 0;
    virtual int logits_row_stride() const noexcept { return vocab_size(); }
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual kv::Format kv_format() const noexcept = 0;
    virtual std::size_t kv_bytes_for(int ctx_tokens) const noexcept {
        return kv::total_bytes(kv_format(), ctx_tokens, config());
    }
    virtual bool has_vision() const noexcept = 0;
    virtual image::GridSpec vision_grid() const noexcept { return image::GridSpec{}; }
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
    virtual std::size_t finalize_reserve_bytes() const noexcept = 0;
    virtual BatchSpec batch_spec() const noexcept = 0;
    virtual std::vector<gpu::Backing> working_arenas() const { return {}; }
    virtual void init_batch_pool(const PoolConfig& cfg) = 0;
    virtual void warm_batch_graphs(std::span<const int> slot_buckets,
                                   std::span<const int> verify_row_buckets,
                                   std::size_t vram_floor_bytes = 0) = 0;
    void finalize_ctx_and_graphs(int fitted_ctx_tokens, int initial_mapped_ctx_tokens = 0) {
        const BatchSpec spec = batch_spec();
        const int pt = spec.page_tokens > 0 ? spec.page_tokens : 16;
        const int pages = (fitted_ctx_tokens + pt - 1) / pt;
        const int init_pages = initial_mapped_ctx_tokens > 0
                                   ? std::clamp((initial_mapped_ctx_tokens + pt - 1) / pt, 1, pages)
                                   : pages;
        PoolConfig cfg{};
        cfg.max_slots = 1;
        cfg.reserved_kv_pages = pages;
        cfg.initial_kv_pages = init_pages;
        cfg.checkpoint_slots = 0;
        cfg.max_spec_verify_rows = 0;
        init_batch_pool(cfg);
    }
    virtual int grow_kv_pages(int target_pages) {
        (void)target_pages;
        return batch_spec().mapped_kv_pages;
    }
    virtual int shrink_kv_pages(int target_pages) {
        (void)target_pages;
        return batch_spec().mapped_kv_pages;
    }
    virtual void reset_state() = 0;
    virtual void reset_slot(int32_t slot_id) = 0;
    virtual void set_slot_pages(int32_t /*slot_id*/, std::span<const int32_t> /*page_ids*/) {}
    virtual void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                    std::span<const int32_t> history_tokens) = 0;
    virtual void copy_slot(SlotRef dst, SlotRef src) = 0;
    virtual void copy_kv_pages(std::span<const int32_t> /*dst_pages*/,
                               std::span<const int32_t> /*src_pages*/) {}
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
    virtual void prepare_page_transfer(Stream /*stream*/, std::optional<SlotRef> /*state_slot*/) {}
    virtual bool describe_page_segments(std::span<const int32_t> /*page_ids*/,
                                        std::optional<SlotRef> /*state_slot*/,
                                        cuda::PackPlan& /*plan*/) const {
        return false;
    }
    virtual void finalize_page_unpack(Stream /*stream*/, std::optional<SlotRef> /*state_slot*/) {}
    virtual std::size_t pack_pages(std::span<const int32_t> /*page_ids*/,
                                   std::optional<SlotRef> /*state_slot*/, void* /*dst_dev*/,
                                   std::size_t /*dst_cap_bytes*/,
                                   std::size_t /*byte_offset*/ = 0,
                                   Stream /*aux_stream*/ = nullptr) {
        return 0;
    }
    virtual void unpack_pages(std::span<const int32_t> /*page_ids*/,
                              std::optional<SlotRef> /*state_slot*/, const void* /*src_dev*/,
                              std::size_t /*src_bytes*/, std::size_t /*byte_offset*/ = 0,
                              Stream /*aux_stream*/ = nullptr) {}
    virtual std::vector<int32_t> pack_slot_metadata(SlotRef /*state_slot*/) const { return {}; }
    virtual void unpack_slot_metadata(SlotRef /*state_slot*/,
                                      std::span<const int32_t> /*metadata*/) {}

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
    virtual bool supports_logprobs() const noexcept { return false; }
    virtual bool supports_paged_solo_spec() const noexcept { return false; }

    virtual SpecStats run_spec_decode(const float* first_logits_dev, int start_pos,
                                      int max_new_tokens, const Sampling& sampling,
                                      std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                                      const SpecRoundHook* hook = nullptr) = 0;

    virtual void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const = 0;

    virtual bool can_sleep_to_ram() const noexcept { return false; }
    virtual bool sleep_to_ram(std::size_t /*ram_floor_bytes*/) { return false; }
    virtual bool wake_from_ram() { return false; }
    virtual void clear_caches() = 0;
    virtual KvMemoryStats kv_memory_stats() const noexcept = 0;
    virtual SpillStats spill_stats() const noexcept { return {}; }
    virtual model::MoeCacheBank* expert_cache() noexcept { return nullptr; }
    virtual void bind_expert_dispatch(bool) { throw std::logic_error("no expert cache"); }
    virtual ElasticCacheState elastic_cache_state() const noexcept { return {}; }
    virtual int effective_prefill_chunk_tokens() const noexcept { return 0; }
};

inline std::size_t pack_runtime_pages(ModelRuntime& rt, cuda::DmaBatch& dma,
                                      std::span<const int32_t> page_ids,
                                      std::optional<SlotRef> state_slot, void* dst_dev,
                                      std::size_t dst_cap_bytes, std::size_t byte_offset = 0,
                                      Stream aux_stream = nullptr) {
    const bool measure_only = (dst_dev == nullptr || dst_cap_bytes == 0);
    if (!measure_only && (aux_stream == nullptr || aux_stream == rt.stream())) {
        rt.prepare_page_transfer(rt.stream(), state_slot);
    }
    cuda::PackPlan plan;
    if (!rt.describe_page_segments(page_ids, state_slot, plan)) return 0;
    if (measure_only) return plan.total_bytes;
    Stream s = aux_stream != nullptr ? aux_stream : rt.stream();
    return cuda::pack_segments_window(dma, plan.segments, dst_dev, dst_cap_bytes, byte_offset, s);
}

inline void unpack_runtime_pages(ModelRuntime& rt, cuda::DmaBatch& dma,
                                 std::span<const int32_t> page_ids,
                                 std::optional<SlotRef> state_slot, const void* src_dev,
                                 std::size_t src_bytes, std::size_t byte_offset = 0,
                                 Stream aux_stream = nullptr) {
    if (aux_stream == nullptr || aux_stream == rt.stream()) {
        rt.prepare_page_transfer(rt.stream(), state_slot);
    }
    cuda::PackPlan plan;
    if (!rt.describe_page_segments(page_ids, state_slot, plan)) return;
    Stream s = aux_stream != nullptr ? aux_stream : rt.stream();
    cuda::unpack_segments_window(dma, plan.segments, src_dev, src_bytes, byte_offset, s);
    if (byte_offset + src_bytes >= plan.total_bytes) {
        rt.finalize_page_unpack(s, state_slot);
    }
}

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
