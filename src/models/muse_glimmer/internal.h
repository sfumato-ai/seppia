#pragma once

#include "cuda/arena.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "cuda/graph_cache.h"
#include "nn/batch.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/model.h"
#include "models/common/prefill_stage.h"
#include "models/common/step.h"
#include "models/common/warm.h"
#include "nn/attn.h"
#include "nn/pruned_head.h"
#include "nn/sampler.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/probe.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "seppia/spec.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"
#include "spec/gate.h"
#include "spec/pending_commits.h"
#include "spec/verify.h"
#include "vision/image.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::muse_glimmer {

class VisionEncoder;
class MuseGlimmerVerify;

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_step_graph_cache_cap = 320;

struct StepOutDev {
    int32_t argmax_tokens[k_max_step_rows]{};
    seppia::kernels::TreeCommit tree_commit{};
};
static_assert(std::is_trivially_copyable_v<StepOutDev>);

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

struct KvLayerBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    constexpr std::size_t sum() const noexcept { return k + v + aux; }
};

inline KvLayerBytes single_full_layer_kv_bytes(kv::Format fmt, int tokens,
                                               const ArchParams& arch) noexcept {
    return KvLayerBytes{
        .k = seppia::kernels::attn::gqa_k_bytes(fmt, tokens, arch.kv_heads, arch.head_dim),
        .v = seppia::kernels::attn::gqa_v_bytes(fmt, tokens, arch.kv_heads, arch.head_dim),
        .aux = seppia::kernels::attn::gqa_aux_bytes(fmt, tokens, arch.kv_heads, arch.head_dim),
    };
}

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    const ArchParams& arch() const noexcept { return arch_; }
    std::size_t vision_encode_scratch_bytes(std::span<const PromptImage> images) const override;
    void bind_drafter(spec::Drafter* drafter) override;
    void init_batch_pool(const mem::PoolConfig& cfg) override;
    void warm_graphs(std::span<const int> slot_buckets, std::span<const int> verify_row_buckets,
                     std::size_t vram_floor_bytes = 0) override;
    int resize_kv(const KvResizeRequest& req) override;
    void reset_slot(int32_t slot_id) override;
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

    void flush_pending_swa_if_needed(Stream s);
    spec::GqaCommitTarget make_gqa_commit_target() const noexcept;
    void invalidate_step_graphs() noexcept { step_graphs_.clear(stream_.get()); }
    uint64_t step_graph_captures() const noexcept { return step_graph_captures_; }
    std::size_t step_graph_cache_size() const noexcept { return step_graphs_.size(); }

    nn::LmHead make_lm_head() const noexcept {
        return nn::LmHead{
            .w = lm_head_,
            .facts = &facts(),
            .paths = &paths(),
            .output_multiplier = arch_.output_multiplier,
            .softcap = arch_.final_logit_softcapping,
            .valid_vocab = arch_.vocab_size,
        };
    }

    nn::StepKey make_step_key(int bucket_rows, int bucket_slots, nn::HeadSamplePath head_path,
                                 nn::StepKind step_kind, uint8_t flags,
                                 uint64_t family_bits = 0) const noexcept {
        return muse_glimmer::make_step_key(
            StepKeyContext{
                .kv_format = kv_.format,
                .kv_generation = kv_.generation,
                .device_index = device_index_,
                .active_lora_hash = active_lora_hash_,
                .edit_plan_hash = edit_plan_.hash,
            },
            bucket_rows, bucket_slots, head_path, step_kind, flags, family_bits);
    }

    void forward_step(nn::Ctx& c, uint8_t step_flags, int rows, int pos0, const int64_t* pos_dev,
                      const int32_t* tok_dev, const __nv_bfloat16* embed_override,
                      const seppia::kernels::SlotInput* slots_dev, int bucket_slots, bool is_prefill,
                      bool defer_swa, const int32_t* block_table, int max_pages, bool skip_head,
                      bool prefill_last, const LmHeadEmitArgs& head_args,
                      __nv_bfloat16* y_final_out, int slot_id = 0,
                      __nv_bfloat16* taps_out = nullptr,
                      const seppia::kernels::TreeSpec* tree_spec_dev = nullptr,
                      bool embed_already_normed = false) const;

    cuda::GraphOutcome run_or_replay_step(const nn::StepKey& key, bool allow_graph,
                                                  bool emit_step_io,
                                                  FunctionRef<void(nn::Ctx&)> emit);
    void stage_step_in(Stream s);

  private:
    friend class MuseGlimmerVerify;

    void load_weights();
    void allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                             int initial_kv_pages, int checkpoint_slots, int max_verify_rows = 0);
    void ensure_mapped_ctx(int needed_tokens);
    std::size_t measure_prefill_scratch_bytes(int target) const;
    void ensure_prefill_scratch(int chunk_tokens);
    void measure_and_alloc_decode_scratch();
    void embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                              std::span<const int32_t> host_tokens, int rows,
                              nn::Tensor<__nv_bfloat16> out) const;
    void ensure_taps_buffers();
    void ensure_prefill_taps_cap(int rows);
    const int32_t* slot0_block_table() const noexcept;
    models::ElasticKvArgs make_elastic_kv_args(std::span<const Stream> aux_streams);

    RuntimeConfig cfg_{};
    ArchParams arch_{};
    ModelConfig model_{};
    weights::edit::Plan edit_plan_{};
    cuda::OwnedStream stream_{};
    int32_t device_index_ = 0;

    cuda::Heap weight_heap_{};
    cuda::MappedHost embed_mapped_{};
    cuda::PinnedHost embed_pinned_{};
    weights::Dense embed_{};
    bool embed_on_host_ = false;
    bool embed_uva_mapped_ = false;
    const float* output_norm_ = nullptr;
    weights::Dense lm_head_{};
    std::vector<BlockWeights> blocks_{};
    weights::Policy resolved_policy_{};
    uint64_t model_hash_ = 0;
    uint64_t active_lora_hash_ = 0;
    bool has_vision_weights_ = false;

    models::PagedKv kv_;
    models::KvSlots slots_{};
    int num_swa_ = 0;
    bool kv_grow_active_ = false;
    bool batch_pool_initialized_ = false;

    cuda::Arena swa_ring_arena_{};
    std::vector<void*> swa_k_ring_{};
    std::vector<void*> swa_v_ring_{};
    int64_t swa_ring_slot_stride_bytes_ = 0;

    cuda::Arena swa_stash_arena_{};
    std::vector<void*> swa_k_stash_{};
    std::vector<void*> swa_v_stash_{};
    kernels::SwaLayerRingArgs* dev_swa_descs_ = nullptr;
    int swa_stash_max_rows_ = 0;
    spec::PendingCommits pending_swa_{};

    cuda::Arena kv_fixed_arena_{};
    cuda::Arena seal_stash_arena_{};
    std::array<void*, kv::k_max_full_visits> seal_kv_stash_{};

    cuda::Arena slot_meta_arena_{};
    cuda::DeviceBuffer q8_workspace_{};
    std::size_t decode_scratch_min_bytes_ = 0;
    int32_t* dev_batch_tokens_ = nullptr;
    seppia::kernels::TreeSpec* dev_batch_slot_trees_ = nullptr;
    float* dev_batch_logits_ = nullptr;
    int batch_logits_rows_ = 0;
    mutable nn::SlotSampler sampler_{};

    cuda::Arena fixed_io_arena_{};
    StepInDev* step_in_dev_ = nullptr;
    int64_t* dev_swa_staged_pos_ = nullptr;
    mutable models::StepIo<StepInDev, StepOutDev> step_io_{};
    __nv_bfloat16* dev_embed_stage_ = nullptr;
    __nv_bfloat16* dev_y_final_ = nullptr;
    float* dev_logits_ = nullptr;
    int32_t* dev_argmax_ = nullptr;
    int32_t* dev_topk_ids_ = nullptr;
    float* dev_topk_vals_ = nullptr;
    seppia::kernels::head::Acceptance* dev_accept_ = nullptr;
    void* head_scratch_ = nullptr;
    std::size_t head_scratch_bytes_ = 0;
    uint32_t* head_counters_ = nullptr;
    std::size_t head_counter_bytes_ = 0;
    uint32_t* dev_bitmask_ = nullptr;
    int bitmask_words_ = 0;
    int bitmask_stride_words_ = 0;
    seppia::kernels::TreeSpec* dev_tree_spec_ = nullptr;
    seppia::kernels::TreeCommit* dev_tree_commit_ = nullptr;
    int32_t* dev_tree_emitted_ = nullptr;

    cuda::Arena decode_scratch_{};
    cuda::Arena prefill_io_arena_{};
    int32_t* prefill_tok_dev_ = nullptr;
    __nv_bfloat16* prefill_emb_dev_ = nullptr;
    int prefill_chunk_cap_ = 0;

    cuda::PinnedHost io_pinned_{};
    int32_t* host_out_token_pinned_ = nullptr;
    int32_t* host_batch_tokens_pinned_ = nullptr;
    seppia::kernels::head::Acceptance* host_accept_pinned_ = nullptr;
    seppia::kernels::TreeCommit* host_tree_commit_pinned_ = nullptr;
    int32_t* host_tree_emitted_pinned_ = nullptr;
    seppia::kernels::TreeSpec* host_batch_slot_trees_pinned_ = nullptr;
    int32_t* host_solo_accepted_pinned_ = nullptr;
    nn::SlotError* host_solo_error_pinned_ = nullptr;
    models::PinnedTokenRing prefill_tok_ring_{};
    uint32_t* host_bitmask_pinned_ = nullptr;
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_{};

    cuda::Arena taps_arena_{};
    __nv_bfloat16* dev_taps_ = nullptr;
    int dev_taps_max_rows_ = 0;
    int dev_taps_num_taps_ = 0;
    cuda::Arena prefill_taps_arena_{};
    __nv_bfloat16* dev_prefill_taps_ = nullptr;
    int dev_prefill_taps_cap_rows_ = 0;

    nn::PrunedHead pruned_head_{};

    int cur_pos_ = 0;
    std::array<int32_t, k_max_step_rows> last_set_tokens_{};

    std::unique_ptr<VisionEncoder> vision_{};
    spec::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_{};
    int num_taps_ = 0;
    bool graphs_enabled_ = true;
    std::array<int, 16> verify_widths_{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    cuda::GraphCache<nn::StepKey> step_graphs_{k_step_graph_cache_cap};
    uint64_t step_graph_captures_ = 0;
};

}  // namespace seppia::models::muse_glimmer
