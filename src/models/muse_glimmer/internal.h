#pragma once

#include "core/arena.h"
#include "core/dma_batch.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/stream.h"
#include "core/vmm.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/sampler.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/kernels.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::muse_glimmer {

class VisionEncoder;

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_max_decode_m = 16;
inline constexpr int k_max_step_rows = 128;
inline constexpr int k_step_graph_cache_cap = 128;
inline constexpr int k_pinned_h2d_i32_ring_cap = 16384;

constexpr uint8_t pick_step_row_bucket(int rows) noexcept {
    if (rows <= 1) return 1;
    if (rows <= 2) return 2;
    if (rows <= 4) return 4;
    if (rows <= 8) return 8;
    if (rows <= 12) return 12;
    if (rows <= 16) return 16;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    if (rows <= 48) return 48;
    if (rows <= 64) return 64;
    if (rows <= 96) return 96;
    return 128;
}

enum class StepHeadKind : uint8_t {
    pruned_argmax = 0,
    pruned_topk = 1,
    dense_logits = 2,
    prefill_last = 3,
    none = 4,
};

enum class StepKind : uint8_t {
    linear_decode = 0,
    wide_verify = 1,
    batch_decode = 2,
};

enum StepFlags : uint16_t {
    k_step_paged_kv = 1u << 0,
    k_step_has_edit = 1u << 1,
    k_step_has_modifiers = 1u << 2,
    k_step_has_bitmask = 1u << 3,
    k_step_defer_swa = 1u << 4,
    k_step_tree_verify = 1u << 5,
    k_step_record_taps = 1u << 6,
    k_step_swa_staged = 1u << 7,
    k_step_batch_tree = 1u << 8,
};

struct StepGraphKey {
    uint8_t bucket_rows = 0;
    uint8_t bucket_slots = 0;
    StepHeadKind head_kind = StepHeadKind::dense_logits;
    StepKind step_kind = StepKind::linear_decode;
    uint16_t flags = 0;
    uint32_t kv_generation = 0;
    uint64_t edit_plan_hash = 0;

    constexpr bool operator==(const StepGraphKey&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<StepGraphKey>);
static_assert(!std::is_polymorphic_v<StepGraphKey>);

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t active_rows = 1;
    int32_t active_slots = 1;
    const int32_t* dev_draft_tokens = nullptr;
    int32_t dev_draft_stride = 0;
    const kernels::TreeSpec* dev_draft_slot_trees = nullptr;
    int8_t draft_src_idx[k_max_active_slots]{};
};
static_assert(std::is_trivially_copyable_v<StepInDev>);
static_assert(!std::is_polymorphic_v<StepInDev>);

struct StepOutDev {
    int32_t argmax_tokens[k_max_step_rows]{};
    kernels::TreeCommit tree_commit{};
};
static_assert(std::is_trivially_copyable_v<StepOutDev>);
static_assert(!std::is_polymorphic_v<StepOutDev>);

struct StepIoHostBlock {
    StepInDev in{};
    StepOutDev out{};
};
static_assert(std::is_trivially_copyable_v<StepIoHostBlock>);
static_assert(!std::is_polymorphic_v<StepIoHostBlock>);

struct StepIoBuffer {
    cuda::MappedHost mapped;
    std::vector<std::byte> pageable;
    StepIoHostBlock* host_block = nullptr;
    StepIoHostBlock* mapped_dev_block = nullptr;
    bool is_mapped = false;

    void allocate(bool force_fallback = false) {
        mapped.reset();
        pageable.clear();
        host_block = nullptr;
        mapped_dev_block = nullptr;
        is_mapped = false;
        if (!force_fallback) {
            if (auto m = cuda::try_map(sizeof(StepIoHostBlock))) {
                mapped = std::move(*m);
                host_block = static_cast<StepIoHostBlock*>(mapped.data());
                mapped_dev_block = static_cast<StepIoHostBlock*>(mapped.device_ptr());
                *host_block = {};
                is_mapped = (host_block != nullptr && mapped_dev_block != nullptr);
                if (is_mapped) return;
                mapped.reset();
                host_block = nullptr;
                mapped_dev_block = nullptr;
            }
        }
        perf::state().note("mapped_io_fallback",
                           "muse_glimmer: StepIn/StepOut fell back to pageable host memory");
        pageable.assign(sizeof(StepIoHostBlock), std::byte{0});
        host_block = reinterpret_cast<StepIoHostBlock*>(pageable.data());
    }

    StepInDev* in_host() noexcept { return host_block ? &host_block->in : nullptr; }
    StepOutDev* out_host() noexcept { return host_block ? &host_block->out : nullptr; }
    const StepInDev* in_mapped_dev() const noexcept {
        return mapped_dev_block ? &mapped_dev_block->in : nullptr;
    }
    StepOutDev* out_mapped_dev() noexcept {
        return mapped_dev_block ? &mapped_dev_block->out : nullptr;
    }
};

struct BlockWeights {
    const float* attn_norm = nullptr;
    const float* post_attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* post_ffn_norm = nullptr;

    weights::Dense qkvg{};
    weights::Dense w_q{};
    weights::Dense w_k{};
    weights::Dense w_v{};
    weights::Dense w_gate{};
    weights::Dense o_proj{};

    nn::Mlp mlp{};

    bool is_sliding = true;
    float rope_theta = 0.0f;
    int swa_idx = -1;
    int full_idx = -1;
};

struct Weights {
    ArchParams arch{};
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    weights::Dense embed{};
    bool embed_on_host = false;
    bool embed_uva_mapped = false;
    const float* output_norm = nullptr;
    weights::Dense lm_head{};
    std::vector<BlockWeights> blocks;
    weights::Policy resolved_policy{};
    uint64_t hash = 0;
    bool has_vision = false;
};

struct PendingSwaState {
    bool solo_active = false;
    bool batch_active = false;
    int64_t solo_pos0 = 0;
    int solo_count = 0;
    kernels::TreeCommit solo_commit{};
    int batch_bucket_slots = 0;
    int batch_max_rows = 0;
    std::array<kernels::SlotInput, k_max_active_slots> batch_slots{};
    std::array<int32_t, k_max_active_slots> batch_accepted{};
    std::array<kernels::SlotTreeCommit, k_max_active_slots> batch_commits{};
};

struct State {
    kv::Format kv_fmt = kv::Format::fp8;
    int max_ctx = 0;
    int mapped_ctx = 0;
    int init_mapped_ctx = 0;
    int num_swa = 0;
    int num_full = 0;
    bool kv_grow_active = false;
    uint32_t kv_generation = 0;

    cuda::Arena swa_ring_arena;
    std::vector<void*> swa_k_ring;
    std::vector<void*> swa_v_ring;
    int64_t swa_ring_slot_stride_bytes = 0;

    cuda::Arena swa_stash_arena;
    std::vector<void*> swa_k_stash;
    std::vector<void*> swa_v_stash;
    kernels_mg::SwaLayerRingDesc* dev_swa_descs = nullptr;
    kernels::TreeCommit* dev_swa_flush_commit = nullptr;
    kernels::SlotInput* dev_swa_flush_slots = nullptr;
    int32_t* dev_swa_flush_accepted = nullptr;
    kernels::SlotTreeCommit* dev_swa_flush_commits = nullptr;
    int swa_stash_max_rows = 0;
    PendingSwaState pending_swa{};

    cuda::Arena kv_fixed_arena;
    cuda::Arena seal_stash_arena;
    cuda::VmmReservoir kv_reservoir;
    cuda::DmaBatch park_dma;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_k_heaps;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_v_heaps;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_aux_heaps;
    void* kv_k[kv::k_max_full_visits]{};
    void* kv_v[kv::k_max_full_visits]{};
    void* kv_aux[kv::k_max_full_visits]{};
    void* kv_k_sink[kv::k_max_full_visits]{};
    void* kv_v_sink[kv::k_max_full_visits]{};
    void* kv_k_win[kv::k_max_full_visits]{};
    void* kv_v_win[kv::k_max_full_visits]{};
    std::array<void*, kv::k_max_full_visits> seal_kv_stash{};

    int max_slots = 1;
    int max_kv_pages = 0;
    int mapped_kv_pages = 0;
    int init_mapped_pages = 0;
    int max_pages_per_slot = 0;
    int checkpoint_slots = 0;
    bool batch_pool_initialized = false;
    int64_t kv_k_page_stride = 0;
    int64_t kv_v_page_stride = 0;
    int64_t kv_aux_page_stride = 0;
    int64_t sink_slot_stride = 0;
    int64_t win_slot_stride = 0;

    cuda::Arena slot_meta_arena;
    int32_t* dev_block_tables = nullptr;
    int32_t* dev_batch_tokens = nullptr;
    kernels::TreeSpec* dev_batch_slot_trees = nullptr;
    float* dev_batch_logits = nullptr;
    int batch_logits_rows = 0;
    std::vector<std::vector<int32_t>> host_slot_pages;
    std::vector<int> host_slot_pos{1, 0};
    models::Sampler batch_sampler;

    cuda::Arena fixed_io_arena;
    StepInDev* step_in_dev = nullptr;
    int64_t* dev_swa_staged_pos = nullptr;
    StepIoBuffer step_io;
    __nv_bfloat16* dev_embed_stage = nullptr;
    __nv_bfloat16* dev_y_final = nullptr;
    float* dev_logits = nullptr;
    int32_t* dev_argmax = nullptr;
    int32_t* dev_topk_ids = nullptr;
    float* dev_topk_vals = nullptr;
    kernels::head::AcceptResult* dev_accept = nullptr;
    void* head_scratch = nullptr;
    std::size_t head_scratch_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;
    float* verify_probs = nullptr;
    float* verify_resid = nullptr;
    int32_t* dev_prop_tokens = nullptr;
    uint32_t* dev_bitmask = nullptr;
    int bitmask_words = 0;
    int bitmask_stride_words = 0;
    models::PenaltyBuf penalty_buf{};
    kernels::TreeSpec* dev_tree_spec = nullptr;
    kernels::TreeCommit* dev_tree_commit = nullptr;
    int32_t* dev_tree_emitted = nullptr;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_io_arena;
    int32_t* prefill_tok_dev = nullptr;
    __nv_bfloat16* prefill_emb_dev = nullptr;
    int prefill_chunk_cap = 0;

    cuda::PinnedHost io_pinned;
    int32_t* host_out_token_pinned = nullptr;
    int32_t* host_batch_tokens_pinned = nullptr;
    kernels::head::AcceptResult* host_accept_pinned = nullptr;
    kernels::TreeCommit* host_tree_commit_pinned = nullptr;
    int32_t* host_tree_emitted_pinned = nullptr;
    kernels::TreeSpec* host_batch_slot_trees_pinned = nullptr;
    kernels::TreeCommit* host_swa_flush_commit_pinned = nullptr;
    kernels::SlotInput* host_swa_flush_slots_pinned = nullptr;
    int32_t* host_swa_flush_accepted_pinned = nullptr;
    kernels::SlotTreeCommit* host_swa_flush_commits_pinned = nullptr;
    int32_t* host_h2d_i32_ring_pinned = nullptr;
    int host_h2d_i32_ring_pos = 0;
    uint32_t* host_bitmask_pinned = nullptr;

    cuda::Arena taps_arena;
    __nv_bfloat16* dev_taps = nullptr;
    int dev_taps_max_rows = 0;
    int dev_taps_num_taps = 0;
    cuda::Arena prefill_taps_arena;
    __nv_bfloat16* dev_prefill_taps = nullptr;
    int dev_prefill_taps_cap_rows = 0;

    model::PrunedHead pruned_unembed;

    int cur_pos = 0;
    std::array<int32_t, k_max_step_rows> last_set_tokens{};
};

struct KvLayerBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    constexpr std::size_t sum() const noexcept { return k + v + aux; }
};

inline KvLayerBytes single_full_layer_kv_bytes(kv::Format fmt, int tokens,
                                               const ArchParams& arch) noexcept {
    return KvLayerBytes{
        .k = kernels::attn::gqa_k_bytes(fmt, tokens, arch.kv_heads, arch.head_dim),
        .v = kernels::attn::gqa_v_bytes(fmt, tokens, arch.kv_heads, arch.head_dim),
        .aux = kernels::attn::gqa_aux_bytes(fmt, tokens, arch.kv_heads, arch.head_dim),
    };
}

class Runtime final : public ModelRuntime {
  public:
    Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Runtime() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const ArchParams& arch() const noexcept { return weights_->arch; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return k_family_name; }
    std::string_view default_model_id() const noexcept override {
        return "muse-glimmer-1.5-30b";
    }
    draft::Kind default_drafter_kind() const noexcept override { return draft::Kind::none; }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override;
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool pruned_unembed_active() const noexcept override {
        return state_ != nullptr && state_->pruned_unembed.ready;
    }
    image::GridSpec vision_grid() const noexcept override;
    std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const override;
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override;
    void bind_drafter(draft::Drafter* drafter) override;
    std::size_t finalize_reserve_bytes() const noexcept override;

    BatchSpec batch_spec() const noexcept override;
    std::vector<gpu::Backing> working_arenas() const override {
        return arena_backings(state_->decode_scratch, state_->prefill_io_arena,
                              state_->prefill_taps_arena, state_->fixed_io_arena);
    }
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages) override;
    int shrink_kv_pages(int target_pages) override;

    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    void copy_slot(SlotRef dst, SlotRef src) override;
    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    SlotSampleResult sample_logits_row(int32_t slot_id, const float* logits_dev,
                                       int64_t logits_stride_elems, int row_idx,
                                       const SlotSampling& sampling,
                                       const uint32_t* bitmask_host = nullptr,
                                       int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;
    void prepare_page_transfer(Stream stream, std::optional<SlotRef> state_slot) override;
    bool describe_page_segments(std::span<const int32_t> page_ids,
                                std::optional<SlotRef> state_slot,
                                cuda::PackPlan& plan) const override;
    std::size_t pack_pages(std::span<const int32_t> page_ids, std::optional<SlotRef> state_slot,
                           void* dst_dev, std::size_t dst_cap_bytes, std::size_t byte_offset = 0,
                           Stream aux_stream = nullptr) override;
    void unpack_pages(std::span<const int32_t> page_ids, std::optional<SlotRef> state_slot,
                      const void* src_dev, std::size_t src_bytes, std::size_t byte_offset = 0,
                      Stream aux_stream = nullptr) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;
    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    bool supports_logprobs() const noexcept override { return true; }
    bool supports_paged_solo_spec() const noexcept override { return true; }
    bool supports_sliced_vision() const noexcept override { return true; }

    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                              const SpecRoundHook* hook = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    bool can_sleep_to_ram() const noexcept override {
        return weights_ != nullptr && weights_->heap.can_park_to_host();
    }
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    void clear_caches() override;
    KvMemoryStats kv_memory_stats() const noexcept override;

    void flush_pending_swa_if_needed(Stream s);
    void invalidate_step_graphs() noexcept { step_graphs_.clear(); }
    uint64_t step_graph_captures() const noexcept { return step_graph_captures_; }
    std::size_t step_graph_cache_size() const noexcept { return step_graphs_.entries.size(); }

    void forward_step(nn::Ctx& c, const StepGraphKey& key, int rows, int pos0,
                      const int64_t* pos_dev, const int32_t* tok_dev,
                      const __nv_bfloat16* embed_override, const kernels::SlotInput* slots_dev,
                      int bucket_slots, bool is_prefill, bool defer_swa, const int32_t* block_table,
                      int max_pages, float* logits_out, __nv_bfloat16* y_final_out, int slot_id = 0,
                      __nv_bfloat16* taps_out = nullptr,
                      const kernels::TreeSpec* tree_spec_dev = nullptr,
                      bool embed_already_normed = false) const;

    void run_or_replay_step(const StepGraphKey& key, const std::function<void(nn::Ctx&)>& emit);
    void stage_step_in(Stream s);
    void upload_i32_pinned(int32_t* dst_dev, std::span<const int32_t> src_host, Stream s);

  private:
    std::unique_ptr<Weights> load_weights_impl();
    void allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                             int initial_kv_pages, int checkpoint_slots, int max_verify_rows = 0);
    void ensure_mapped_ctx(int needed_tokens);
    int effective_prefill_chunk_tokens() const noexcept override;
    std::size_t measure_prefill_scratch_bytes(int target) const;
    void ensure_prefill_scratch(int chunk_tokens);
    void measure_and_alloc_decode_scratch();
    void embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                              std::span<const int32_t> host_tokens, int rows,
                              nn::Tensor<__nv_bfloat16> out) const;
    void ensure_taps_buffers();
    void ensure_prefill_taps_cap(int rows);

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    edit::Plan edit_plan_{};
    cuda::OwnedStream stream_{};
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool graphs_enabled_ = true;
    std::array<int, 16> verify_widths_{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    model::GraphCache<StepGraphKey, std::monostate, k_step_graph_cache_cap> step_graphs_;
    uint64_t step_graph_captures_ = 0;
};

}  // namespace seppia::models::muse_glimmer
