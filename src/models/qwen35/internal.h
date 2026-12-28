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
#include "models/common/graph.h"
#include "models/common/hybrid.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/sampler.h"
#include "models/common/spec/pending_commits.h"
#include "models/common/spec/policy.h"
#include "models/common/spec/verify.h"
#include "models/common/spill_moe.h"
#include "models/common/step_graph.h"
#include "models/common/vision/vit_merger.h"
#include "models/qwen35/arch.h"
#include "models/qwen35/probe.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::qwen35 {

inline constexpr int k_max_checkpoint_slots = models::k_max_checkpoint_slots;
inline constexpr int k_qwen35_max_tree_nodes = 8;
inline constexpr int k_max_total_slots = k_max_active_slots + k_max_checkpoint_slots;
inline constexpr int k_evict_tree_m = draft::DraftCostModel::k_evict_tree_rows;
inline constexpr int k_step_graph_cache_cap = 256;
inline constexpr std::array<uint8_t, 19> k_step_row_buckets = {
    1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};
static_assert(k_step_row_buckets.back() == k_max_step_rows);

constexpr uint8_t step_row_bucket_for(int rows) noexcept {
    if (rows <= 1) return 1;
    if (rows <= k_max_decode_m) return static_cast<uint8_t>(rows);
    if (rows <= 12) return 12;
    if (rows <= 16) return 16;
    if (rows <= 20) return 20;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    if (rows <= 48) return 48;
    if (rows <= 64) return 64;
    if (rows <= 80) return 80;
    if (rows <= 96) return 96;
    if (rows <= 112) return 112;
    return 128;
}

inline constexpr uint8_t k_step_flag_paged = 1u << 0;
inline constexpr uint8_t k_step_flag_cvec_steer = 1u << 1;
inline constexpr uint8_t k_step_flag_batch_tree = 1u << 2;
inline constexpr uint8_t k_step_flag_draft_ctx_proj = 1u << 3;
inline constexpr uint8_t k_step_flag_solo_tree = 1u << 4;
inline constexpr uint8_t k_step_flag_prefill_last = 1u << 5;

constexpr bool has_step_flag(const model::StepKey& k, uint8_t bit) noexcept {
    return (k.flags & bit) != 0u;
}

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t cur_gdn_bank = 0;
    int32_t active_rows = 1;
    int32_t active_slots = 1;
    int32_t prev_slot_offsets[k_max_active_slots]{};
    int32_t prev_slot_accepted[k_max_active_slots]{};
    kernels::SlotTreeCommit prev_slot_commits[k_max_active_slots]{};
    kernels::TreeCommit prev_tree_commit{};
    hybrid_ops::SoloStepArgs solo_args{};
    const int32_t* dev_draft_tokens = nullptr;
    const kernels::TreeSpec* dev_draft_slot_trees = nullptr;
    int32_t dev_draft_stride = 0;
    int8_t draft_src_idx[k_max_active_slots]{};
    int64_t slot_rope_deltas[k_max_active_slots]{};
};
static_assert(std::is_trivially_copyable_v<StepInDev>);
static_assert(!std::is_polymorphic_v<StepInDev>);

struct StepOutDev {
    int32_t argmax_tokens[k_max_step_rows]{};
    hybrid_ops::SoloStepOut solo_out{};
    kernels::TreeCommit tree_commit{};
};
static_assert(std::is_trivially_copyable_v<StepOutDev>);
static_assert(!std::is_polymorphic_v<StepOutDev>);

struct PrefillSlotSlice {
    int32_t slot_id = 0;
    int offset = 0;
    int tokens = 0;
    int start_pos = 0;
    const int32_t* block_table = nullptr;
};
static_assert(std::is_trivially_copyable_v<PrefillSlotSlice>);
static_assert(!std::is_polymorphic_v<PrefillSlotSlice>);

struct BatchStepSlots {
    const kernels::SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    const kernels::TreeSpec* slot_trees_dev = nullptr;
    const int64_t* slot_rope_deltas_dev = nullptr;
};

struct GdnWeights {
    weights::Dense qkv{};
    weights::Dense z{};
    weights::Dense qkv_z{};
    weights::Dense b{};
    weights::Dense a{};
    weights::Dense ba{};
    const float* conv_w = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* norm_w = nullptr;
    weights::Dense out{};
    bool qkv_z_has_ba = false;
    bool a_is_neg_exp = false;
    kernels::gdn::HeadMap head_map = kernels::gdn::HeadMap::grouped;
};

struct FullAttnWeights {
    weights::Dense qkv{};
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;

    bool has_fused_qkv() const noexcept { return qkv.data != nullptr; }
};

struct MoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    weights::Expert experts{};
    kernels::moe::ExpertLora expert_lora{};
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Dense shared_gate_inp{};
    kernels::moe::cache::Table cache{};
    int spill_index = -1;
};

struct LayerWeights {
    int idx = 0;
    bool full_attn = false;
    const float* input_norm = nullptr;
    const float* post_norm = nullptr;
    GdnWeights gdn{};
    FullAttnWeights attn{};
    MoeWeights moe{};
};

struct Weights {
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    bool embed_on_host = false;
    std::vector<cuda::PinnedHost> moe_pinned;
    std::unique_ptr<SpillMoe> spill_moe;
    model::MoeCache moe_cache;
    int moe_host_layers = 0;
    weights::Dense embed{};
    const float* final_norm = nullptr;
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;
    weights::Policy resolved_policy{};
    bool has_mtp_tensors = false;
    uint64_t hash = 0;
};

inline kernels::gdn::Shape make_gdn_shape(const ModelConfig& model, std::size_t num_gdn_layers,
                                          std::size_t l2_bytes, kernels::gdn::HeadMap head_map,
                                          int active_slots = 1,
                                          bool l2_persist_enabled = true) noexcept {
    kernels::gdn::Shape shape{
        .k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model.rms_norm_eps,
        .head_map = head_map,
        .gate_act = kernels::gdn::GateAct::silu,
    };
    const std::size_t slots_u = static_cast<std::size_t>(active_slots > 1 ? active_slots : 1);
    const std::size_t per_slot_bytes =
        num_gdn_layers * (shape.recurrent_state_elems() + shape.conv_state_elems()) * sizeof(float);
    shape.persist_state_l2 =
        l2_persist_enabled && l2_bytes > 0 && slots_u * per_slot_bytes * 10u <= l2_bytes * 9u;
    return shape;
}

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const weights::edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "qwen35"; }
    std::string_view default_model_id() const noexcept override { return "qwen3.6-35b-a3b"; }
    FamilyCaps family_caps() const noexcept override { return family().caps; }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int logits_row_stride() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return kv_.max_ctx; }
    kv::Format kv_format() const noexcept override { return kv_.format; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override {
        return total_kv_bytes(kv_.format, ctx_tokens, model_);
    }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool pruned_unembed_active() const noexcept override { return pruned_head_.ready; }
    image::GridSpec vision_grid() const noexcept override {
        return image::GridSpec{.tile_px = vision_kernels::k_tile_px};
    }
    std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const override;
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override;
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(draft::Kind kind,
                                                        const draft::Settings& settings,
                                                        int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    BatchSpec batch_spec() const noexcept override;
    std::vector<gpu::Backing> working_arenas() const override {
        return arena_backings(decode_scratch_, prefill_scratch_, fixed_arena_);
    }
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages, int min_target_pages = 0) override;
    int shrink_kv_pages(int target_pages, bool release_to_driver = false) override;
    void clamp_max_ctx_tokens(int new_max_ctx_tokens) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void recover() override;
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
    void prepare_transfer(Stream stream, std::optional<SlotRef> state_slot) override;
    bool describe_state_bundle(std::span<const int32_t> page_ids,
                               std::optional<SlotRef> state_slot,
                               StateBundle& out_bundle) const override;
    void finalize_unpack(Stream stream, std::optional<SlotRef> state_slot) override;
    bool apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;
    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    std::vector<PrefillResult> prefill_batch(std::span<const PrefillRequest> reqs,
                                             draft::Drafter* drafter = nullptr) override;
    bool supports_paged_solo_spec() const noexcept override { return true; }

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
    void invalidate_graphs() override { clear_all_graphs(); }
    KvMemoryStats kv_memory_stats() const noexcept override;
    SpillStats spill_stats() const noexcept override;
    void bind_expert_dispatch(bool direct, bool trim_inactive = false) override {
        step_graphs_.bind_experts(direct, stream_.get(), trim_inactive);
    }
    model::MoeCache* expert_cache() noexcept override {
        return weights_ ? &weights_->moe_cache : nullptr;
    }
    ElasticCacheState elastic_cache_state() const noexcept override {
        return weights_ ? model::summarize_elastic_cache_state(weights_->moe_cache,
                                                               weights_->spill_moe.get())
                        : ElasticCacheState{};
    }
    int effective_prefill_chunk_tokens() const noexcept override { return prefill_chunk_cap(); }

    const Weights& weights() const noexcept { return *weights_; }
    const RuntimeConfig& runtime_config() const noexcept { return cfg_; }
    const __nv_bfloat16* final_hidden_dev() const noexcept { return dev_final_h_; }
    const model::PrunedHead& pruned_head() const noexcept { return pruned_head_; }
    const cuda::DeviceBuffer& q8_workspace() const noexcept { return q8_workspace_; }
    std::span<const int64_t> rope_pos_delta() const noexcept { return rope_pos_delta_; }

    void run_dense_proj(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const weights::Dense& w,
                        nn::Tensor<__nv_bfloat16> out, bool x_q8_ready = false,
                        int q8_slot = 0) const;
    void run_moe_block(nn::Ctx& c, const MoeWeights& mw, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> h, const float* next_norm_w,
                       nn::Tensor<__nv_bfloat16> next_norm_out, bool is_prefill,
                       const int32_t* active_rows_dev, bool want_next_q8, bool& next_q8_ready,
                       const float* cvec_dir = nullptr) const;

  private:
    std::size_t kv_page_bytes_total() const noexcept;
    std::size_t measure_slot_state_bytes() const noexcept;
    std::size_t measure_spec_verify_row_bytes() const noexcept;
    std::size_t pruned_unembed_reserve_bytes() const noexcept;
    std::size_t measure_fixed_overhead_bytes() const noexcept;
    int prefill_chunk_cap() const noexcept;
    bool can_overlap_draft_ctx_proj(int rows) const noexcept;
    uint8_t current_step_flags(bool paged, bool draft_ctx_proj = false) const noexcept;
    model::StepKey make_step_key(uint16_t bucket_rows, uint16_t bucket_slots,
                                 model::StepHeadKind head_kind, model::StepKind step_kind,
                                 uint8_t flags) const noexcept;
    model::ElasticKvArgs elastic_kv_args(bool invalidate_graphs);
    void clear_all_graphs() noexcept;
    void set_l2_window_suspended(bool suspend) noexcept;
    void drain_prefill_tok_ring();
    void reset_gdn_slot(int32_t slot_id, Stream stream);
    void allocate_gdn_stash(int max_rows);
    void upload_gdn_commit_descs(Stream stream);
    std::size_t measure_decode_scratch_bytes(int max_rows);
    void ensure_decode_scratch();
    std::size_t measure_prefill_scratch_bytes(int chunk_tokens, int max_kv_len) const;
    void allocate_scratch();
    void ensure_prefill_scratch(int chunk_tokens, int max_kv_len);
    void ensure_taps_capacity(int rows, int slots);
    void ensure_pool_initialized();
    void ensure_unpaged_kv_pages(int needed_tokens);
    void stage_embed_if_host(std::span<const int32_t> tokens, Stream stream);
    void flush_pending_gdn_if_needed(Stream stream);
    spec::GqaCommitTarget gqa_commit_target() const noexcept;
    BatchResult step_solo_linear_t1(const BatchRequest& req);
    void arm_batch_gdn_commits(const spec::BatchStepPlan& plan, const BatchResult& result,
                               int next_gdn_bank, Stream stream);
    spec::VerifyCaps spec_verify_caps(const Sampling& s, bool has_modifiers) const noexcept;
    void reset_spec_session_state(draft::Drafter* d) noexcept;
    PrefillResult spec_prefill_forced(std::span<const int32_t> feed_tokens, int pos0,
                                      bool record_taps, bool wants_logits, CancelToken c,
                                      draft::Drafter* d);
    spec::VerifyStepOutcome spec_verify_step(const spec::VerifyStepRequest& req,
                                             draft::Drafter& drafter);
    void spec_commit_or_rollback(const spec::StateCommit& sc);
    model::GraphCaptureResult run_step_graph(const model::StepKey& key, bool allow_graph,
                                             const BatchStepSlots* bs,
                                             const BatchRequest* sample_req);
    void run_linear_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_idx,
                          nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                          nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                          const BatchStepSlots* bs, bool is_solo_deferred,
                          const kernels::TreeSpec* solo_tree_spec, bool x_q8_ready,
                          bool& post_q8_ready,
                          std::span<const PrefillSlotSlice> pf_slices = {}) const;
    void run_full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_idx,
                             nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                             nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                             int64_t pos0, const int64_t* pos_dev, int kv_len,
                             const int32_t* block_table, const BatchStepSlots* bs,
                             const kernels::TreeSpec* solo_tree_spec,
                             const int32_t* mrope_thw_dev, bool x_q8_ready, bool& post_q8_ready,
                             std::span<const PrefillSlotSlice> pf_slices = {}) const;
    void forward_step(nn::Ctx& c, const model::StepKey& key, const BatchStepSlots* bs);
    void run_prefill_chunk(std::span<const int32_t> tokens, std::span<const PrefillSlotSlice> slices,
                           const uint16_t* vision_embeds_dev,
                           std::span<const int32_t> vision_dst_rows,
                           const int32_t* mrope_thw_dev, bool wants_logits, bool record_taps,
                           draft::Drafter* active_drafter = nullptr);

    RuntimeConfig cfg_;
    ModelConfig model_;
    weights::edit::Plan edit_plan_;
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<vision::VitMergerEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    nn::LmHead lm_head_{};

    model::PagedKv kv_;
    model::KvSlots slots_{};
    model::StepIo<StepInDev, StepOutDev> step_io_{};
    model::PrunedHead pruned_head_{};
    models::Sampler sampler_{};
    model::StepGraphCache<std::monostate, 2 * k_step_graph_cache_cap> step_graphs_{};

    int num_full_ = 0;
    int num_gdn_ = 0;
    bool kv_vmm_ = false;
    bool batch_pool_initialized_ = false;
    int total_slots_ = 1;
    int fitted_spec_verify_rows_ = 0;
    int batch_logits_rows_ = 0;
    int32_t device_index_ = 0;
    uint64_t lora_hash_ = 0;
    uint64_t edit_plan_hash_ = 0;

    cuda::Arena kv_arena_;
    cuda::Arena seal_arena_;
    cuda::Arena seal_stash_arena_;
    std::vector<void*> seal_kv_stash_;

    int64_t gdn_conv_slot_stride_elems_ = 0;
    int64_t gdn_rec_layer_stride_elems_ = 0;
    int64_t gdn_rec_slot_stride_elems_ = 0;
    cuda::Arena gdn_arena_;
    std::array<std::vector<float*>, 2> gdn_conv_;
    float* gdn_rec_base_ = nullptr;
    std::vector<float*> gdn_rec_;

    cuda::Arena gdn_stash_arena_;
    int gdn_stash_max_rows_ = 0;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_qkv_conv_stash_;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_conv_in_stash_;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_a_stash_;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_b_stash_;
    std::array<kernels::gdn::CommitLayerArgs*, 2> dev_gdn_commit_descs_{nullptr, nullptr};
    spec::PendingCommits pending_gdn_{};
    kernels::gdn::HeadMap gdn_head_map_ = kernels::gdn::HeadMap::grouped;

    cuda::Arena fixed_arena_;
    cuda::DeviceBuffer q8_workspace_;
    StepInDev* dev_step_in_ = nullptr;
    StepOutDev* dev_step_out_ = nullptr;
    float* dev_batch_logits_ = nullptr;
    __nv_bfloat16* dev_final_h_ = nullptr;
    __nv_bfloat16* dev_embed_stage_ = nullptr;
    int32_t* dev_block_tables_ = nullptr;
    kernels::SlotInput* dev_batch_slots_ = nullptr;
    kernels::TreeSpec* dev_batch_trees_ = nullptr;
    kernels::TreeSpec* dev_tree_spec_ = nullptr;
    int32_t* dev_gdn_head_counters_ = nullptr;
    void* router_scratch_ = nullptr;
    std::size_t router_scratch_bytes_ = 0;
    uint32_t* router_counters_ = nullptr;
    std::size_t router_counter_bytes_ = 0;
    void* moe_scratch_ = nullptr;
    std::size_t moe_scratch_bytes_ = 0;
    uint32_t* moe_counters_ = nullptr;
    std::size_t moe_counter_bytes_ = 0;
    int32_t* dev_topk_ids_ = nullptr;
    float* dev_topk_vals_ = nullptr;
    cuda::Arena taps_arena_;
    uint16_t* dev_taps_ = nullptr;
    int taps_capacity_rows_ = 0;
    int taps_capacity_slots_ = 0;
    cuda::Arena mrope_arena_;

    cuda::PinnedHost prefill_tok_pinned_;
    std::array<int32_t*, 2> host_prefill_tokens_{nullptr, nullptr};
    std::array<cuda::Event, 2> ev_prefill_tok_done_;
    std::array<bool, 2> prefill_tok_in_flight_{false, false};
    int prefill_tok_ring_slot_ = 0;
    int prefill_tok_cap_ = 0;
    cuda::PinnedHost prefill_embed_pinned_;
    cuda::Event ev_prefill_embed_done_;
    bool prefill_embed_in_flight_ = false;
    std::size_t prefill_embed_cap_bytes_ = 0;
    cuda::PinnedHost spec_io_pinned_;
    int32_t* host_draft_count_ = nullptr;
    int32_t* host_draft_tokens_ = nullptr;
    kernels::TreeSpec* host_batch_trees_ = nullptr;
    draft::TreeDraftMeta* host_tree_meta_ = nullptr;
    int32_t* host_page_updates_ = nullptr;
    std::vector<uint32_t> host_spec_bitmask_;
    std::array<int64_t, k_max_total_slots> rope_pos_delta_{};
    int32_t solo_linear_token_ = 0;
    int32_t solo_linear_accepted_ = 0;
    SlotError solo_linear_error_ = SlotError::none;
    draft::Drafter* active_spec_drafter_ = nullptr;
    const uint16_t* spec_last_taps_dev_ = nullptr;
    int spec_last_ctx_preproj_rows_ = 0;
    int spec_last_next_gdn_bank_ = 0;
    int spec_last_batch_armed_rows_ = 0;
    bool spec_last_used_deferred_ = false;
    bool spec_last_step_committed_modifiers_ = false;
    bool spec_tree_meta_queued_ = false;
    bool spec_has_before_round_hook_ = false;

    cuda::Arena decode_scratch_;
    cuda::Arena prefill_scratch_;
    std::size_t prefill_scratch_cap_bytes_ = 0;
    int prefill_chunk_cap_ = 0;
    int prefill_scratch_hwm_ = 0;
    int prefill_measured_kv_len_ = 0;

    cuda::OwnedStream aux_stream_;
    mutable cuda::Event fork_event_;
    mutable cuda::Event join_event_;
    cuda::OwnedStream draft_bg_stream_;
    cuda::Event draft_fork_event_;
    cuda::Event draft_join_event_;
    std::array<Stream, 1> aux_sync_streams_{nullptr};

    cuda::DmaBatch dma_batch_;
    SpillMoe::PrefillGuard* active_spill_prefill_ = nullptr;
    int pending_spill_settle_rows_ = 0;
    l2::Persist l2_persist_;

    std::vector<int> verify_widths_;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_final_h_ = false;
    bool graphs_enabled_ = true;
    int last_input_pos_ = 0;
    std::array<int32_t, k_max_step_rows> last_input_tokens_{};
    draft::DraftCostModel solo_draft_policy_{};
};

}  // namespace seppia::models::qwen35
