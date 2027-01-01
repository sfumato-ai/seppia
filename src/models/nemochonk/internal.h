#pragma once

#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/graph_cache.h"
#include "cuda/heap.h"
#include "cuda/l2_window.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/elastic.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/kv_resident.h"
#include "models/common/model.h"
#include "models/common/prefill_stage.h"
#include "models/common/registry.h"
#include "models/common/step.h"
#include "models/common/warm.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/probe.h"
#include "models/nemochonk/vision.h"
#include "moe/spill.h"
#include "nn/batch.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"
#include "nn/pruned_head.h"
#include "nn/sampler.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/spec.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"
#include "spec/gate.h"
#include "spec/pending_commits.h"
#include "spec/verify.h"
#include "weights/io/checkpoint.h"

#include <cuda_bf16.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models::nemochonk {

class NemochonkVerify;

inline constexpr int k_step_graph_cache_cap = 256;
inline constexpr int k_dsa_select_subchunk = 64;

inline constexpr uint8_t k_head_none = 0xFEu;
inline constexpr uint8_t k_head_prefill_last = 0xFFu;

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
                 const seppia::kernels::dense::Q8Scratch* q8_in = nullptr,
                 bool prefer_a16_decode = false) const;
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
    std::unique_ptr<moe::Spill> spill_moe;
    moe::Cache moe_cache;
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

struct LatentMoeFork {
    nn::Tensor<int32_t> idx_raw{};
    nn::Tensor<int32_t> idx_remap{};
    nn::Tensor<float> wts{};
    nn::Tensor<__nv_bfloat16> x_lat{};
    nn::Tensor<float> lat_out_f32{};
    std::optional<cuda::StreamFork> fork;
    bool use_remapped_idx = false;
};

struct State {
    int num_dsa = 0;
    int num_gdp = 0;

    cuda::Arena kv_fixed_arena;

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
    models::PinnedTokenRing prefill_tok_ring;
    int32_t* prefill_tok_dev = nullptr;
    __nv_bfloat16* prefill_emb_dev = nullptr;
    __nv_bfloat16* prefill_y_dev = nullptr;
    __nv_bfloat16* vision_break_emb_dev = nullptr;
    __nv_bfloat16* vision_end_emb_dev = nullptr;
    int32_t* vision_special_tok_dev = nullptr;
    int prefill_scratch_hwm = 0;
    std::size_t deferred_prefill_base_bytes = 0;
    std::atomic<int> prefill_chunk_ceiling{0};

    cuda::PinnedHost io_pinned;
    int32_t* host_out_token_pinned = nullptr;
    nn::SlotError* host_solo_error_pinned = nullptr;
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

    moe::Spill::PrefillScope* active_spill_prefill = nullptr;
    int pending_spill_settle_rows = 0;

    int cur_pos = 0;
    std::array<int32_t, k_max_step_rows> last_set_tokens{};
};

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    const ArchConfig& arch() const noexcept { return weights_->arch; }
    std::size_t vision_encode_scratch_bytes(std::span<const PromptImage> images) const override;
    std::size_t deferred_working_bytes() const noexcept override;
    std::unique_ptr<spec::Drafter> make_native_drafter(spec::Kind kind,
                                                       const spec::Settings& settings,
                                                       int max_ctx_tokens) override;
    void bind_drafter(spec::Drafter* drafter) override;
    void init_batch_pool(const mem::PoolConfig& cfg) override;
    void warm_graphs(std::span<const int> slot_buckets, std::span<const int> verify_row_buckets,
                     std::size_t vram_floor_bytes = 0) override;
    int resize_kv(const KvResizeRequest& req) override;
    void reset_slot(int32_t slot_id) override;
    void recover() override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    void copy_slot(nn::SlotRef dst, nn::SlotRef src) override;
    void update_kv_pages(const KvPageOp& op) override;
    nn::SlotSample sample_logits(const SampleRequest& req) override;
    nn::BatchOut step_batch(const nn::BatchRequest& req) override;
    bool describe_state_bundle(std::span<const int32_t> page_ids,
                               std::optional<nn::SlotRef> state_slot, StateBundle& out_bundle,
                               Stream prepare_stream = nullptr) override;
    bool restore_slot_state(nn::SlotRef state_slot, std::span<const int32_t> metadata,
                            Stream unpack_stream = nullptr) override;
    const float* step_logits(std::span<const int32_t> tokens, int pos) override;
    void prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                 spec::Drafter* drafter = nullptr) override;
    using models::Model::prefill;
    spec::Stats run_spec_decode(const SpecRequest& req,
                                FunctionRef<bool(std::span<const int32_t>)> on_tokens) override;
    void clear_caches(bool graphs_only = false) override;

    void set_inputs(std::span<const int32_t> tokens, int position);
    const float* run_step(int m);
    PrefillOut prefill_one(const PrefillRequest& req, spec::Drafter* drafter);
    void sync_model_info() noexcept;
    nn::BatchSpec build_batch_spec() const noexcept;
    void reset_all_state();

    Weights& weights_mut() noexcept { return *weights_; }
    const Weights& weights() const noexcept { return *weights_; }
    State& state_mut() noexcept { return *state_; }
    const State& state() const noexcept { return *state_; }
    const models::PagedKv& kv() const noexcept { return kv_; }
    const models::KvSlots& slots() const noexcept { return slots_; }
    const nn::PrunedHead& pruned_head() const noexcept { return pruned_head_; }
    const RuntimeConfig& runtime_cfg() const noexcept { return cfg_; }
    bool graphs_enabled() const noexcept { return graphs_enabled_; }
    std::size_t step_graph_cache_size() const noexcept { return step_graphs_.size(); }  // dead-wiring-ok: test-hook

    float* solo_logits_dst(int rows, bool is_dense) const {
        if (!is_dense) return nullptr;
        if (rows <= k_max_decode_m) {
            SEPPIA_CHECK(state_->dev_logits != nullptr,
                         "nemochonk::solo_logits_dst: null dev_logits");
            return state_->dev_logits;
        }
        const std::size_t need_bytes = static_cast<std::size_t>(rows) *
                                       static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
        if (state_->dev_batch_logits != nullptr && rows <= state_->batch_logits_rows) {
            SEPPIA_CHECK(
                static_cast<std::size_t>(state_->batch_logits_rows) *
                        static_cast<std::size_t>(model_.vocab_size) * sizeof(float) >=
                    need_bytes,
                "nemochonk::solo_logits_dst: batch logits buffer too small");
            return state_->dev_batch_logits;
        }
        SEPPIA_CHECK(state_->dev_wide_logits != nullptr && rows <= state_->wide_verify_rows &&
                         static_cast<const void*>(state_->dev_wide_logits) ==
                             state_->wide_verify_buf.data() &&
                         state_->wide_verify_buf.bytes() >= need_bytes,
                     "nemochonk::solo_logits_dst: wide logits buffer missing or undersized");
        return state_->dev_wide_logits;
    }

    nn::StepKey make_step_key(int bucket_rows, int bucket_slots, uint8_t head_kind,
                                 uint8_t step_kind, uint8_t flags,
                                 uint64_t family_bits = 0) const noexcept {
        return nemochonk::make_step_key(
            StepKeyContext{
                .kv_format = kv_.format,
                .kv_resident = kv_.resident.is_active(),
                .kv_generation = kv_.generation,
                .device_index =
                    cfg_.memory_plan.cards.empty() ? 0 : cfg_.memory_plan.cards[0].device_id,
                .active_lora_hash = weights_ ? weights_->active_lora_hash : uint64_t{0},
                .edit_plan_hash = edit_plan_.hash,
                .direct_experts = moe_tier_.direct_experts,
            },
            bucket_rows, bucket_slots, head_kind, step_kind, flags, family_bits);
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
        return kv_.gqa_commit_target({}, {model_.q_heads, model_.kv_heads, model_.head_dim});
    }

    const int32_t* slot0_block_table() const noexcept {
        if (!state_->batch_pool_initialized || slots_.dev_block_tables == nullptr ||
            slots_.max_pages_per_slot <= 0 || slots_.host_slot_pages.empty() ||
            slots_.host_slot_pages[0].empty()) {
            return nullptr;
        }
        return slots_.dev_block_tables;
    }

    int ensure_wide_verify_ready(int want_tokens);
    void flush_pending_gdp_if_needed(Stream s);
    void invalidate_step_graphs() noexcept { step_graphs_.clear(stream_.get()); }

    void emit_step_body(nn::Ctx& c, const nn::StepKey& key, int rows, int pos0,
                        const int64_t* pos_dev, const int32_t* tok_dev,
                        const __nv_bfloat16* embed_override,
                        const seppia::kernels::SlotInput* slots_dev, int bucket_slots,
                        bool is_prefill, bool defer_gdp, const int32_t* block_table, int max_pages,
                        float* logits_out, __nv_bfloat16* y_final_out, int slot_id = 0,
                        __nv_bfloat16* taps_out = nullptr,
                        const seppia::kernels::TreeSpec* tree_spec_dev = nullptr);

    cuda::GraphOutcome run_step_graphed(const nn::StepKey& key, bool allow_graph,
                                        bool emit_step_io, FunctionRef<void(nn::Ctx&)> emit);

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
    std::size_t measure_prefill_scratch_bytes(int target);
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
    models::StepIo<StepInDev, int32_t> step_io_;
    std::unique_ptr<State> state_;
    spec::Drafter* drafter_ = nullptr;
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool graphs_enabled_ = true;
    static constexpr std::array<int, 8> k_verify_widths{1, 2, 3, 4, 5, 6, 7, 8};
    static_assert(k_verify_widths.back() == k_max_decode_m);
    models::MoeTier moe_tier_{};
    cuda::GraphCache<nn::StepKey> step_graphs_{2 * k_step_graph_cache_cap};
};

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);
bool can_stack_same_storage(const weights::Dense& a, const weights::Dense& b) noexcept;
StackedProjGroup build_stacked_proj_group(
    cuda::Heap& heap, const std::vector<std::pair<weights::Dense, bool>>& items,
    const std::vector<std::vector<uint8_t>>& mxfp8_linear_scales, Stream stream);

void clear_slot_gdp_state(State& st, const ArchConfig& arch, int slot_id, Stream stream);
void copy_slot_gdp_state(State& st, const ArchConfig& arch, int dst_slot, int src_slot,
                         Stream stream);
std::size_t slot_gdp_bytes(const ArchConfig& arch) noexcept;

}  // namespace seppia::models::nemochonk
