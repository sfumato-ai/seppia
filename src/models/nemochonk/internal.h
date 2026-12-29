#pragma once

#include "cuda/arena.h"
#include "cuda/dma.h"
#include "cuda/heap.h"
#include "cuda/l2_window.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/elastic.h"
#include "nn/step_graph_cache.h"
#include "nn/dispatch.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/kv_resident.h"
#include "models/common/model.h"
#include "nn/pruned_head.h"
#include "models/common/registry.h"
#include "nn/sampler.h"
#include "spec/pending_commits.h"
#include "spec/gate.h"
#include "spec/verify.h"
#include "models/common/spill_moe.h"
#include "models/common/step_graph.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/probe.h"
#include "models/nemochonk/vision.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"
#include "seppia/spec.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cuda_bf16.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::nemochonk {

class NemochonkVerify;

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_kv_grow_step_tokens = 8192;
inline constexpr int k_nemochonk_max_tree_nodes = 8;
inline constexpr int k_max_step_rows = 128;
static_assert(k_max_step_rows == nn::k_max_spec_verify_rows);
inline constexpr int k_step_graph_cache_cap = 256;
inline constexpr int k_dsa_select_subchunk = 64;

inline constexpr std::array<uint8_t, 13> k_step_row_buckets{
    1, 4, 8, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};

constexpr uint8_t pick_step_row_bucket(int rows) noexcept {
    for (uint8_t b : k_step_row_buckets) {
        if (rows <= static_cast<int>(b)) return b;
    }
    return k_step_row_buckets.back();
}

inline constexpr uint8_t k_head_none = 0xFEu;
inline constexpr uint8_t k_head_prefill_last = 0xFFu;

enum StepFlags : uint8_t {
    k_step_paged_kv = 1u << 0,
    k_step_sparse_dsa = 1u << 1,
    k_step_has_edit = 1u << 2,
    k_step_defer_gdp = 1u << 3,
    k_step_tree_verify = 1u << 4,
    k_step_record_taps = 1u << 5,
    k_step_kv_resident = 1u << 6,
    k_step_device_handoff = 1u << 7,
};

constexpr uint8_t pick_dsa_horizon_bucket(int needed_tokens, int max_ctx) noexcept {
    const int capped = needed_tokens < max_ctx ? needed_tokens : max_ctx;
    int lim = 4096;
    uint8_t b = 0;
    while (lim < capped && b < 10) {
        lim <<= 1;
        ++b;
    }
    return b;
}

constexpr int dsa_horizon_from_bucket(uint8_t bucket, int max_ctx) noexcept {
    const int lim = 4096 << (bucket < 10 ? bucket : 10);
    return lim < max_ctx ? lim : max_ctx;
}

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t active_rows = 1;
    int32_t active_slots = 1;
};
static_assert(std::is_trivially_copyable_v<StepInDev>);

struct StepOutDev {
    int32_t argmax_tokens[k_max_step_rows]{};
    int32_t mtp_draft_tokens[k_max_decode_m]{};
    seppia::kernels::TreeCommit tree_commit{};
};
static_assert(std::is_trivially_copyable_v<StepOutDev>);

struct ProjSlice {
    int run_idx = 0;
    int row_offset_in_run = 0;
    int rows = 0;
    int global_row_offset = 0;
};

struct StackedProjGroup {
    std::vector<weights::Dense> runs;
    std::vector<int> run_global_row_offset;
    std::vector<ProjSlice> slices;
    int total_rows = 0;

    bool empty() const noexcept { return runs.empty(); }

    bool any_run_uses_q8(int rows) const noexcept;
    bool any_run_needs_sum(int rows) const noexcept;

    void forward(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const gpu::Facts& facts,
                 const gpu::Paths& paths, std::span<__nv_bfloat16*> out_slices,
                 int contiguous_prefix_slices = 0,
                 const seppia::kernels::dense::Q8Scratch* q8_in = nullptr) const;
};

struct WideResWeights {
    const float* read = nullptr;
    const float* write = nullptr;
    const float* mix = nullptr;
};

struct GdpWeights {
    StackedProjGroup in_proj;
    weights::Dense wo{};
    const float* conv_w = nullptr;
    const float* neg_exp_a = nullptr;
    const float* dt_bias = nullptr;
    const float* o_norm = nullptr;
    bool v_needs_runtime_reorder = false;
};

struct DsaWeights {
    StackedProjGroup in_proj;
    weights::Dense wo{};
    weights::Dense idx_wq_b{};
    const float* idx_q_norm_w = nullptr;
    const float* idx_q_norm_b = nullptr;
    const float* idx_k_norm_w = nullptr;
    const float* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    weights::Dense w1{};
    weights::Dense w2{};
};

struct LatentMoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    const float* router_bias = nullptr;
    weights::Dense latent_down{};
    weights::Dense latent_up{};
    const float* routed_norm = nullptr;
    weights::Expert experts{};
    seppia::kernels::moe::ExpertLora expert_lora{};
    seppia::kernels::moe::cache::Table cache{};
    int spill_index = -1;
    weights::Dense shared_w1{};
    weights::Dense shared_w2{};
};

struct LayerWeights {
    int block_idx = 0;
    MixerKind mixer = MixerKind::gdp;
    FfnKind ffn = FfnKind::none;
    int gdp_index = -1;
    int dsa_index = -1;
    int moe_index = -1;

    WideResWeights hc_attn{};
    WideResWeights hc_ffn{};
    const float* hc_moe_read = nullptr;

    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_pre_exp_norm = nullptr;

    GdpWeights gdp{};
    DsaWeights dsa{};
    DenseFfnWeights dense_ffn{};
    LatentMoeWeights moe{};
};

struct Weights {
    ArchConfig arch{};
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    EmbedResidency embed_residency = EmbedResidency::vram;
    std::vector<cuda::PinnedHost> moe_pinned;
    std::unique_ptr<SpillMoe> spill_moe;
    models::MoeCache moe_cache;
    int mtp_spill_index = -1;
    std::filesystem::path mtp_spill_source_path;
    int moe_host_layers = 0;
    std::size_t moe_host_bytes = 0;

    weights::Dense embed{};
    bool embed_on_host = false;
    weights::Dense lm_head{};
    const float* output_norm = nullptr;
    const float* hc_head_read = nullptr;
    std::vector<LayerWeights> layers;

    bool has_embedded_mtp = false;
    bool qat_mxfp8_active = false;
    weights::Policy resolved_policy{};
    uint64_t active_lora_hash = 0;
    uint64_t hash = 0;
};

struct PrefetchJoinScope {
    Stream main_stream = nullptr;
    cudaEvent_t done_event = nullptr;
    bool armed = false;

    void join() noexcept {
        if (!armed) return;
        armed = false;
        if (main_stream != nullptr && done_event != nullptr) {
            const cudaError_t err =
                cudaStreamWaitEvent(static_cast<cudaStream_t>(main_stream), done_event, 0);
            if (err != cudaSuccess) (void)cudaGetLastError();
        }
    }

    ~PrefetchJoinScope() noexcept { join(); }

    PrefetchJoinScope() = default;
    PrefetchJoinScope(Stream s, cudaEvent_t ev) noexcept
        : main_stream(s), done_event(ev), armed(s != nullptr && ev != nullptr) {}
    PrefetchJoinScope(const PrefetchJoinScope&) = delete;
    PrefetchJoinScope& operator=(const PrefetchJoinScope&) = delete;
};

struct LatentMoeFork {
    nn::Tensor<int32_t> idx_raw{};
    nn::Tensor<int32_t> idx_remap{};
    nn::Tensor<float> wts{};
    nn::Tensor<__nv_bfloat16> x_lat{};
    nn::Tensor<float> lat_out_f32{};
    std::optional<PrefetchJoinScope> join_guard;
    bool use_remapped_idx = false;
};

struct State {
    int num_dsa = 0;
    int num_gdp = 0;
    bool kv_grow_active = false;

    cuda::Arena kv_fixed_arena;
    cuda::DmaBatch park_dma;

    cuda::Arena gdp_arena;
    std::vector<float*> gdp_conv;
    std::vector<float*> gdp_rec;
    int64_t gdp_conv_slot_stride = 0;
    int64_t gdp_rec_slot_stride = 0;
    cuda::L2Persist l2_persist;
    void* gdp_rec_slot0_base = nullptr;
    std::size_t gdp_rec_slot0_bytes = 0;

    cuda::Arena gdp_stash_arena;
    int gdp_stash_max_rows = 0;
    std::vector<__nv_bfloat16*> gdp_conv_in_stash;
    std::vector<__nv_bfloat16*> gdp_a_stash;
    std::vector<__nv_bfloat16*> gdp_b_stash;
    kernels::GdpCommitLayerArgs* dev_gdp_commit_descs = nullptr;
    spec::PendingCommits pending_gdp;

    cuda::OwnedStream prefetch_stream_;
    cuda::Event ev_pre_moe_ready_;
    cuda::Event ev_prefetch_done_;

    cuda::OwnedStream shared_stream_;
    cuda::Event ev_shared_start_;
    cuda::Event ev_shared_done_;

    bool batch_pool_initialized = false;

    cuda::Arena slot_meta_arena;
    cuda::DeviceBuffer q8_workspace;
    int32_t* dev_batch_tokens = nullptr;
    seppia::kernels::SlotInput* dev_batch_slots = nullptr;
    float* dev_batch_logits = nullptr;
    int batch_logits_rows = 0;

    cuda::Arena fixed_io_arena;
    StepInDev* step_in_dev = nullptr;
    __nv_bfloat16* dev_embed_stage = nullptr;
    __nv_bfloat16* dev_y_final = nullptr;
    __nv_bfloat16* prev_chunk_last_h = nullptr;
    std::vector<int> prev_chunk_last_pos{1, -1};
    float* dev_logits = nullptr;
    int32_t* dev_argmax = nullptr;
    int32_t* dev_topk_ids = nullptr;
    float* dev_topk_vals = nullptr;
    seppia::kernels::head::Acceptance* dev_accept = nullptr;
    void* head_scratch = nullptr;
    std::size_t head_scratch_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;
    int32_t* dev_prop_tokens = nullptr;
    uint32_t* dev_bitmask = nullptr;
    int bitmask_words = 0;
    int bitmask_stride_words = 0;
    void* moe_scratch = nullptr;
    std::size_t moe_scratch_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    void* router_scratch = nullptr;
    std::size_t router_scratch_bytes = 0;
    uint32_t* router_counters = nullptr;
    std::size_t router_counter_bytes = 0;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_scratch;
    cuda::Arena prefill_io_arena;
    int32_t* prefill_tok_dev = nullptr;
    __nv_bfloat16* prefill_emb_dev = nullptr;
    __nv_bfloat16* prefill_y_dev = nullptr;
    __nv_bfloat16* vision_break_emb_dev = nullptr;
    __nv_bfloat16* vision_end_emb_dev = nullptr;
    int32_t* vision_special_tok_dev = nullptr;
    int prefill_scratch_hwm = 0;
    std::atomic<int> prefill_chunk_ceiling{0};

    cuda::PinnedHost io_pinned;
    int32_t* host_out_token_pinned = nullptr;
    int32_t* host_batch_tokens_pinned = nullptr;
    int32_t* host_special_ids_pinned = nullptr;
    seppia::kernels::head::Acceptance* host_accept_pinned = nullptr;
    seppia::kernels::TreeCommit* host_tree_commit_pinned = nullptr;
    int32_t* host_tree_emitted_pinned = nullptr;
    uint32_t* host_bitmask_pinned = nullptr;

    cuda::DeviceBuffer wide_verify_buf;
    float* dev_wide_logits = nullptr;
    int wide_verify_rows = 0;

    cuda::Arena taps_arena;
    __nv_bfloat16* dev_taps = nullptr;
    __nv_bfloat16* dev_taps_compact = nullptr;
    int dev_taps_max_rows = 0;
    int dev_taps_num_taps = 0;
    cuda::Arena prefill_taps_arena;
    __nv_bfloat16* dev_prefill_taps = nullptr;
    int dev_prefill_taps_cap_rows = 0;
    seppia::kernels::TreeSpec* dev_tree_spec = nullptr;
    seppia::kernels::TreeCommit* dev_tree_commit = nullptr;
    int32_t* dev_tree_emitted = nullptr;

    SpillMoe::PrefillScope* active_spill_prefill = nullptr;
    int pending_spill_settle_rows = 0;

    int cur_pos = 0;
    std::array<int32_t, k_max_step_rows> last_set_tokens{};
};

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const ArchConfig& arch() const noexcept { return weights_->arch; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const weights::edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "nemochonk"; }
    std::string_view default_model_id() const noexcept override {
        return model_.hidden >= 5000 ? "nemochonk-flash-422b-a24b" : "nemochonk-nano-95b-a7b";
    }
    FamilyCaps family_caps() const noexcept override { return family().caps; }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return kv_.max_ctx; }
    kv::Format kv_format() const noexcept override { return kv_.format; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override;
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool pruned_unembed_active() const noexcept override { return pruned_head_.ready; }
    vision::GridSpec vision_grid() const noexcept override {
        return vision_grid_spec(vision_ != nullptr ? vision_->config() : weights_->arch.vision);
    }
    bool supports_sliced_vision() const noexcept override { return true; }
    std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const override;
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override { return weights_->has_embedded_mtp; }
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    spec::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<spec::Drafter> make_native_drafter(spec::Kind kind,
                                                        const spec::Settings& settings,
                                                        int max_ctx_tokens) override;
    void bind_drafter(spec::Drafter* drafter) override;

    nn::BatchSpec batch_spec() const noexcept override;
    std::vector<mem::Backing> working_arenas() const override {
        return arena_backings(state_->decode_scratch, state_->prefill_scratch,
                              state_->prefill_io_arena, state_->prefill_taps_arena);
    }
    void init_batch_pool(const mem::PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages, int min_target_pages = 0) override;
    int shrink_kv_pages(int target_pages, bool release_to_driver = false) override;
    void clamp_max_ctx_tokens(int new_max_ctx_tokens, int checkpoint_tail_pages = 0) override;

    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void recover() override;
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    bool slot_has_modifiers(int32_t slot_id) const noexcept override {
        return sampler_.is_initialized() && sampler_.slot_has_modifiers(slot_id);
    }
    void commit_slot_tokens(int32_t slot_id, std::span<const int32_t> tokens) override {
        if (sampler_.is_initialized()) sampler_.commit_slot_tokens(slot_id, tokens, stream_.get());
    }
    void copy_slot(nn::SlotRef dst, nn::SlotRef src) override;
    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override;
    void invalidate_kv_pages(std::span<const int32_t> page_ids) override;
    std::size_t host_kv_pages_bytes(std::span<const int32_t> page_ids) const override;
    void pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                            std::size_t len_bytes, std::byte* dst) const override;
    void unpack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                              std::size_t len_bytes, const std::byte* src) override;
    KvResidentStats kv_resident_stats() const noexcept override;
    nn::SlotSample sample_slot_logits(int32_t slot_id, const nn::SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    nn::SlotSample sample_logits_row(int32_t slot_id, const float* logits_dev,
                                       int64_t logits_stride_elems, int row_idx,
                                       const nn::SlotSampling& sampling,
                                       const uint32_t* bitmask_host = nullptr,
                                       int bitmask_stride_words = 0) override;
    nn::BatchOut step_batch(const nn::BatchRequest& req) override;
    void prepare_transfer(Stream stream, std::optional<nn::SlotRef> state_slot) override;
    bool describe_state_bundle(std::span<const int32_t> page_ids,
                               std::optional<nn::SlotRef> state_slot,
                               StateBundle& out_bundle) const override;
    void finalize_unpack(Stream stream, std::optional<nn::SlotRef> state_slot) override;
    bool apply_slot_metadata(nn::SlotRef state_slot, std::span<const int32_t> metadata) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillOut prefill(const PrefillRequest& req, spec::Drafter* drafter = nullptr) override;
    bool supports_paged_solo_spec() const noexcept override { return !kv_.resident.is_active(); }

    spec::Stats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                const Sampling& sampling, std::span<const int32_t> stop_ids,
                                spec::Drafter& drafter,
                                FunctionRef<bool(std::span<const int32_t>)> on_tokens,
                                CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                                spec::RoundSink* sink = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    bool can_sleep_to_ram() const noexcept override {
        return weights_ != nullptr && weights_->heap.can_park_to_host();
    }
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    void clear_caches() override;
    void invalidate_graphs() override { invalidate_step_graphs(); }
    KvMemoryStats kv_memory_stats() const noexcept override;
    SpillStats spill_stats() const noexcept override;
    void bind_expert_dispatch(bool direct, bool trim_inactive = false) override {
        step_graphs_.bind_experts(direct, stream_.get(), trim_inactive);
    }
    models::MoeCache* expert_cache() noexcept override {
        return weights_ ? &weights_->moe_cache : nullptr;
    }
    ElasticCacheState elastic_cache_state() const noexcept override {
        return weights_ ? models::summarize_elastic_cache_state(weights_->moe_cache,
                                                               weights_->spill_moe.get())
                        : ElasticCacheState{};
    }
    int effective_prefill_chunk_tokens() const noexcept override {
        const int base = std::max(1, cfg_.profile.prefill_chunk_tokens);
        const int ceil = state_ ? state_->prefill_chunk_ceiling.load(std::memory_order_acquire) : 0;
        return ceil > 0 ? std::min(base, ceil) : base;
    }

    Weights& weights_mut() noexcept { return *weights_; }
    const Weights& weights() const noexcept { return *weights_; }
    State& state_mut() noexcept { return *state_; }
    const State& state() const noexcept { return *state_; }
    const models::PagedKv& kv() const noexcept { return kv_; }
    const models::KvSlots& slots() const noexcept { return slots_; }
    const nn::PrunedHead& pruned_head() const noexcept { return pruned_head_; }
    const RuntimeConfig& runtime_cfg() const noexcept { return cfg_; }
    bool graphs_enabled() const noexcept { return graphs_enabled_; }
    uint64_t step_graph_captures() const noexcept { return step_graph_captures_; }
    std::size_t step_graph_cache_size() const noexcept { return step_graphs_.size(); }  // dead-wiring-ok: test-hook

    nn::StepKey make_step_key(int bucket_rows, int bucket_slots, uint8_t head_kind,
                                 uint8_t step_kind, uint8_t flags,
                                 uint64_t family_bits = 0) const noexcept {
        return nn::StepKey{
            .bucket_rows = static_cast<uint16_t>(bucket_rows),
            .bucket_slots = static_cast<uint16_t>(bucket_slots),
            .head_kind = head_kind,
            .step_kind = step_kind,
            .kv_format = static_cast<uint8_t>(kv_.format),
            .flags = static_cast<uint8_t>(
                flags |
                (kv_.resident.is_active() ? static_cast<uint8_t>(k_step_kv_resident) : uint8_t{0})),
            .kv_generation = kv_.generation,
            .device_index = cfg_.memory_plan.cards.empty() ? 0 : cfg_.memory_plan.cards[0].device_id,
            .active_lora_hash = weights_ ? weights_->active_lora_hash : uint64_t{0},
            .edit_plan_hash = edit_plan_.hash,
            .family_bits = family_bits,
        };
    }

    nn::LmHead make_lm_head(const weights::Dense* head_override = nullptr) const noexcept {
        return nn::LmHead{
            .w = head_override != nullptr ? *head_override : weights_->lm_head,
            .facts = &facts(),
            .paths = &paths(),
            .blas_workspace_bytes = seppia::kernels::blas::k_default_workspace_bytes,
            .output_multiplier = 1.0f,
            .softcap = weights_->arch.softmax_tanh_gating,
            .valid_vocab = head_override != nullptr ? head_override->rows : model_.vocab_size,
        };
    }

    spec::GqaCommitTarget make_gqa_commit_target() const noexcept {
        return spec::GqaCommitTarget{
            .format = kv_.format,
            .num_full_layers = state_ != nullptr ? state_->num_dsa : 0,
            .shape = seppia::kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim},
            .kv_k = kv_.k_ptrs.data(),
            .kv_v = kv_.v_ptrs.data(),
            .kv_aux = kv_.aux_ptrs.data(),
            .kv_k_sink = kv_.k_sink_ptrs.data(),
            .kv_v_sink = kv_.v_sink_ptrs.data(),
            .kv_k_win = kv_.k_win_ptrs.data(),
            .kv_v_win = kv_.v_win_ptrs.data(),
            .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
            .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
            .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
            .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
        };
    }

    int ensure_wide_verify_ready(int want_tokens);
    void flush_pending_gdp_if_needed(Stream s);
    void invalidate_step_graphs() noexcept {
        step_graphs_.clear(stream_.get());
    }

    void emit_step_body(nn::Ctx& c, const nn::StepKey& key, int rows, int pos0,
                        const int64_t* pos_dev, const int32_t* tok_dev,
                        const __nv_bfloat16* embed_override, const seppia::kernels::SlotInput* slots_dev,
                        int bucket_slots, bool is_prefill, bool defer_gdp,
                        const int32_t* block_table, int max_pages, float* logits_out,
                        __nv_bfloat16* y_final_out, int slot_id = 0,
                        __nv_bfloat16* taps_out = nullptr,
                        const seppia::kernels::TreeSpec* tree_spec_dev = nullptr);

    void run_or_replay_step(const nn::StepKey& key, bool emit_step_io,
                            FunctionRef<void(nn::Ctx&)> emit);

    void stage_step_in(Stream s);

    void fork_latent_moe(nn::Ctx& c, const LatentMoeWeights& moe_w,
                         nn::Tensor<const __nv_bfloat16> x_routed, int rows, bool is_prefill,
                         LatentMoeFork& out);

    void run_latent_moe_exec(nn::Ctx& c, const LatentMoeWeights& moe_w,
                             nn::Tensor<const __nv_bfloat16> x_shared,
                             nn::Tensor<const __nv_bfloat16> x_routed,
                             nn::Tensor<__nv_bfloat16> shared_out,
                             nn::Tensor<__nv_bfloat16> routed_out, int rows, bool is_prefill,
                             LatentMoeFork* pre = nullptr,
                             const seppia::kernels::dense::Q8Scratch* x_shared_q8 = nullptr,
                             const void* next_dense_weight = nullptr,
                             std::size_t next_dense_bytes = 0);

  private:
    models::ElasticKvArgs make_elastic_kv_args();
    void allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                             int initial_kv_pages, int checkpoint_slots,
                             int max_verify_rows = 0);
    void ensure_mapped_ctx(int needed_tokens, Stream s);
    std::size_t measure_prefill_scratch_bytes(int target) const;
    void ensure_prefill_scratch(int chunk_tokens);
    void measure_and_alloc_decode_scratch();
    void embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                              std::span<const int32_t> host_tokens, int rows,
                              nn::Tensor<__nv_bfloat16> out);
    void ensure_taps_buffers();
    void ensure_prefill_taps_cap(int rows);
    void emit_transformer_block(nn::Ctx& c, int block_idx, nn::Tensor<float> streams,
                                nn::Tensor<__nv_bfloat16> x_mixer,
                                nn::Tensor<__nv_bfloat16> mixer_out,
                                nn::Tensor<__nv_bfloat16> x_ffn,
                                nn::Tensor<__nv_bfloat16> x_moe_pre,
                                nn::Tensor<__nv_bfloat16> ffn_out,
                                nn::Tensor<__nv_bfloat16> moe_routed_out, int rows, int pos0,
                                const int64_t* pos_dev, bool is_prefill, bool defer_gdp,
                                bool sparse_dsa, const int32_t* block_table, int max_pages,
                                const seppia::kernels::SlotInput* slots_dev, int bucket_slots, int slot_id,
                                bool pre_loaded_x = false,
                                const seppia::kernels::dense::Q8Scratch* x_q8_buf = nullptr,
                                const LayerWeights* next_lw = nullptr,
                                nn::Tensor<__nv_bfloat16> final_y_out = {},
                                __nv_bfloat16* taps_out = nullptr,
                                const seppia::kernels::TreeSpec* tree_spec_dev = nullptr);
    void run_gdp_block(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> out, int rows, bool is_prefill, bool defer_gdp,
                       const seppia::kernels::SlotInput* slots_dev, int bucket_slots, int slot_id,
                       const seppia::kernels::dense::Q8Scratch* x_q8 = nullptr,
                       const seppia::kernels::TreeSpec* tree_spec_dev = nullptr);
    void run_dsa_block(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> out, int rows, int pos0, const int64_t* pos_dev,
                       bool is_prefill, bool sparse_dsa, const int32_t* block_table, int max_pages,
                       const seppia::kernels::SlotInput* slots_dev, int bucket_slots, int slot_id,
                       const seppia::kernels::dense::Q8Scratch* x_q8 = nullptr,
                       const seppia::kernels::TreeSpec* tree_spec_dev = nullptr);

    friend class NemochonkVerify;

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    weights::edit::Plan edit_plan_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<VisionEncoder> vision_;
    models::PagedKv kv_;
    models::KvSlots slots_;
    mutable nn::SlotSampler sampler_;
    nn::PrunedHead pruned_head_;
    models::StepIo<StepInDev, StepOutDev> step_io_;
    std::unique_ptr<State> state_;
    spec::Drafter* drafter_ = nullptr;
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool graphs_enabled_ = true;
    std::array<int, 8> verify_widths_{1, 2, 3, 4, 5, 6, 7, 8};
    nn::StepGraphCache<> step_graphs_{2 * k_step_graph_cache_cap};
    uint64_t step_graph_captures_ = 0;
};

constexpr seppia::kernels::moe::Shape make_latent_moe_shape(const ArchConfig& arch,
                                                            const ModelConfig& model) noexcept {
    return seppia::kernels::moe::Shape{
        .hidden = arch.moe_latent_dim,
        .inter = arch.moe_inter_size,
        .experts = model.experts,
        .top_k = model.top_k,
        .softcap_act = false,
        .swiglu_limit = 0.0f,
        .act = Activation::squared_relu_tanh,
        .act_clamp = arch.act_clamp,
    };
}

inline nn::MoE make_latent_moe(const LatentMoeWeights& moe_w,
                               const seppia::kernels::moe::Shape& mshape,
                               const gpu::Facts& facts, const gpu::Paths& paths,
                               const ModelConfig& model, bool with_lora = false) noexcept {
    return nn::MoE{
        .experts = moe_w.experts,
        .router_w = nullptr,
        .router_bias = moe_w.router_bias,
        .facts = &facts,
        .paths = &paths,
        .shape = mshape,
        .blas_workspace_bytes = seppia::kernels::blas::k_default_workspace_bytes,
        .lora = (with_lora && !moe_w.expert_lora.empty()) ? &moe_w.expert_lora : nullptr,
        .router_score = model.router_score,
        .routed_scaling_factor = model.routed_scaling_factor,
        .router_bias_alt = nullptr,
    };
}

void run_sqrelu_mlp(nn::Ctx& c, const weights::Dense& w1, const weights::Dense& w2, float act_clamp,
                    nn::Tensor<const __nv_bfloat16> x, const seppia::kernels::dense::Q8Scratch* x_q8,
                    nn::Tensor<__nv_bfloat16> out, const gpu::Facts& facts,
                    const gpu::Paths& paths);

}  // namespace seppia::models::nemochonk
