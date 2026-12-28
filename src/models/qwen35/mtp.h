#pragma once

#include "cuda/arena.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "models/common/spec/mtp.h"
#include "models/common/spec/mtp_ops.h"
#include "models/common/spec/mtp_pool.h"
#include "models/common/spec/suffix_hybrid.h"
#include "models/qwen35/internal.h"
#include "seppia/draft.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace seppia::models::qwen35 {

inline constexpr int k_default_mtp_steps = 2;
inline constexpr int k_max_mtp_steps = k_max_decode_m - 1;
inline constexpr int k_mtp_kv_chunk = 128;
inline constexpr int k_mtp_sparse_k = kernels::head::k_max_sparse_topk;
inline constexpr int k_default_mtp_vocab = 65536;
inline constexpr int k_mtp_vocab_tier1 = 98304;
inline constexpr int k_mtp_vocab_tier2 = 151648;
static_assert(k_max_mtp_steps <= MtpBatchStaging::k_max_steps);

struct MtpWeights {
    cuda::Heap heap;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    weights::Dense eh_proj{};
    const float* head_norm = nullptr;
    LayerWeights layer{};
    uint64_t hash = 0;
};

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream);

struct MtpSoloSamplingStage {
    int32_t top_k = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 0;
};
static_assert(std::is_trivially_copyable_v<MtpSoloSamplingStage>);
static_assert(!std::is_polymorphic_v<MtpSoloSamplingStage>);

class MtpBackend {
  public:
    MtpBackend(Model& rt, const draft::Settings& settings);
    ~MtpBackend() noexcept;

    MtpBackend(const MtpBackend&) = delete;
    MtpBackend& operator=(const MtpBackend&) = delete;

    void bind_host(const spec::MtpHost* host) noexcept { host_ = host; }
    spec::MtpOps make_ops() noexcept;

    spec::MtpConfig config() const noexcept;
    MtpSlotPoolSpec make_pool_spec(int slot0_ctx, std::size_t usable_vram_bytes,
                                   int requested_slots) const noexcept;
    void on_pool_rebuilt(const MtpSlotPool& pool);
    void observe_tokens(std::span<const int32_t> tokens) noexcept;
    int active_draft_vocab() const noexcept;
    void set_sampling(int32_t top_k, float top_p) noexcept;
    void stage_solo_sampling(float temperature, uint64_t seed, Stream stream);
    void stage_host_embed(nn::Ctx& c, std::span<const int32_t> toks, nn::TapScalar* dst_dev) const;
    void emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                           std::span<const int32_t> host_tokens,
                           nn::Tensor<const nn::TapScalar> h_in, int pos0, int rope_pos0,
                           const int64_t* pos_dev) const;
    void emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots, const int32_t* tok_dev,
                            nn::Tensor<const nn::TapScalar> h_in,
                            const kernels::SlotInput* slots_dev,
                            const int64_t* rope_off_dev) const;
    void emit_step(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                   const nn::TapScalar* host_emb_dev, nn::Tensor<const nn::TapScalar> h_in,
                   const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                   const int64_t* batch_rope_off_dev, int draft_vocab, bool stochastic) const;
    draft::Proposal make_proposal(int produced, bool stochastic, int draft_vocab) const noexcept;
    nn::Ctx scratch_ctx(Stream s) noexcept {
        return nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s, {},
                             {rt_.q8_workspace().data(), rt_.q8_workspace().bytes()});
    }
    std::size_t extra_workspace_bytes() const noexcept {
        return fixed_arena_.capacity_bytes() + scratch_arena_.capacity_bytes();
    }
    void on_reset() noexcept;

    Model& rt() noexcept { return rt_; }
    const Model& rt() const noexcept { return rt_; }
    int32_t* dev_draft_tokens() noexcept { return dev_draft_tokens_; }
    nn::TapScalar* dev_h_cur() noexcept { return reinterpret_cast<nn::TapScalar*>(dev_h_cur_); }
    nn::TapScalar* dev_embed_stage() noexcept {
        return reinterpret_cast<nn::TapScalar*>(dev_embed_stage_);
    }

  private:
    int32_t image_token_id() const noexcept;
    void allocate_fixed_buffers();
    void allocate_scratch(const MtpSlotPool& pool);
    void emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                         std::span<const int32_t> host_tokens, const __nv_bfloat16* host_emb_dev,
                         nn::Tensor<const __nv_bfloat16> h_in,
                         nn::Tensor<__nv_bfloat16> h_out) const;
    void emit_layer(nn::Ctx& c, nn::Tensor<__nv_bfloat16> h, int pos0, int rope_pos0,
                    const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                    const int64_t* batch_rope_off_dev) const;
    void emit_head(nn::Ctx& c, int rows, int step_idx, nn::Tensor<const __nv_bfloat16> final_h,
                   int draft_vocab, bool stochastic, bool batched) const;

    Model& rt_;
    std::unique_ptr<MtpWeights> weights_;
    kv::Format kv_fmt_ = kv::Format::fp8;
    int max_steps_ = k_default_mtp_steps;
    int vocab_override_ = 0;
    bool graphs_enabled_ = true;
    uint64_t fingerprint_hash_ = 0;

    uint64_t obs_total_ = 0;
    uint64_t obs_gt_t0_ = 0;
    uint64_t obs_gt_t1_ = 0;
    uint64_t obs_gt_t2_ = 0;

    const MtpSlotPool* pool_ = nullptr;
    const spec::MtpHost* host_ = nullptr;
    int max_ctx_tokens_ = 0;

    cuda::Arena fixed_arena_;
    cuda::Arena scratch_arena_;
    __nv_bfloat16* dev_h_cur_ = nullptr;
    __nv_bfloat16* dev_embed_stage_ = nullptr;
    int32_t* dev_draft_tokens_ = nullptr;
    int32_t* dev_sparse_ids_ = nullptr;
    float* dev_sparse_probs_ = nullptr;
    MtpSoloSamplingStage* dev_sampling_stage_ = nullptr;

    cuda::PinnedHost sampling_pinned_;
    MtpSoloSamplingStage* host_sampling_stage_ = nullptr;
    cuda::Event sampling_stage_done_;
    bool sampling_stage_in_flight_ = false;
    int32_t sampling_top_k_ = 0;
    float sampling_top_p_ = 1.0f;
};
static_assert(!std::is_polymorphic_v<MtpBackend>);

std::unique_ptr<draft::Drafter> make_mtp_drafter(Model& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens);

}  // namespace seppia::models::qwen35
