#pragma once

#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/heap.h"
#include "cuda/stream.h"
#include "models/qwen4/internal.h"
#include "seppia/spec.h"
#include "spec/mtp.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace seppia::models::qwen4 {

inline constexpr int k_default_mtp_steps = 2;
inline constexpr int k_max_mtp_steps = k_max_decode_m - 1;
inline constexpr int k_mtp_kv_chunk = 128;
inline constexpr int k_mtp_sparse_k = seppia::kernels::head::k_max_sparse_topk;
inline constexpr int k_default_mtp_vocab = 65536;
inline constexpr int k_mtp_vocab_tier1 = 98304;
inline constexpr int k_mtp_vocab_tier2 = 151648;
inline constexpr int k_mtp_vocab_min = 1024;
static_assert(spec::k_mtp_max_batch_slots == spec::k_max_handle_slots);
static_assert(k_max_mtp_steps <= spec::MtpBatchStaging::k_max_steps);

struct MtpWeights {
    cuda::Heap heap;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    weights::Dense eh_proj{};
    weights::Dense fc_embedding{};
    weights::Dense fc_hidden{};
    LayerWeights layer{};
    HcWeights hc_head{};
    uint64_t hash = 0;

    bool has_fused_eh() const noexcept { return eh_proj.data != nullptr; }
};

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream);

struct MtpSoloSampleParams {
    int32_t top_k = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 0;
    uint64_t rng_counter = 0;
};
static_assert(std::is_trivially_copyable_v<MtpSoloSampleParams>);

class MtpBackend final : public spec::MtpBackend {
  public:
    MtpBackend(Model& rt, spec::Kind kind, const spec::Settings& settings, int max_ctx_tokens);
    ~MtpBackend() noexcept override;

    MtpBackend(const MtpBackend&) = delete;
    MtpBackend& operator=(const MtpBackend&) = delete;

    spec::MtpSlotPoolSpec plan_pool(int ctx_tokens, std::size_t usable_vram_bytes,
                                    int target_slots) const noexcept override;
    void bind_pool(const spec::MtpSlotPool& rebuilt) override;
    void emit_kv_only(nn::Ctx& c, const spec::MtpKvArgs& args) override;
    void emit_step(nn::Ctx& c, const spec::MtpStepArgs& args) override;

    spec::MtpGraphPlan plan_graph(int steps, bool stochastic, int max_end_cell) override;
    void observe_tokens(std::span<const int32_t> tokens) noexcept override;
    void stage_host_embed(nn::Ctx& c, std::span<const int32_t> toks,
                          nn::TapScalar* dst_dev) override;
    void stage_solo_sampling(float temperature, uint64_t seed, uint64_t rng_counter, int steps,
                             int32_t top_k, float top_p, Stream stream) override;
    void on_reset(Stream stream) noexcept override;
    void on_clear_caches() noexcept override;
    spec::MtpBuffers buffers() const noexcept override;

    void set_fitted_ctx(int fitted_ctx_tokens) noexcept {
        fitted_ctx_tokens_ = std::max(16, fitted_ctx_tokens);
    }
    int max_ctx() const noexcept { return max_ctx_tokens_; }
    Stream stream() const noexcept { return rt_.stream(); }
    int max_steps() const noexcept { return max_steps_; }
    int32_t image_token_id() const noexcept;

  private:
    int hc_dim() const noexcept;
    int active_draft_vocab() const noexcept;
    void allocate_fixed_buffers();
    void allocate_scratch(const spec::MtpSlotPool& pool);
    void refresh_buffers() noexcept;
    void wait_sample_stage();
    void emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                         std::span<const int32_t> host_tokens, const __nv_bfloat16* host_emb_dev,
                         nn::Tensor<const __nv_bfloat16> hc_in,
                         nn::Tensor<__nv_bfloat16> hc_out) const;
    void emit_head(nn::Ctx& c, int rows, int step_idx, nn::Tensor<const __nv_bfloat16> final_h,
                   int draft_vocab, bool stochastic, bool batched) const;
    void emit_step_impl(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                        const __nv_bfloat16* host_emb_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                        const int64_t* solo_pos_dev, const seppia::kernels::SlotInput* batch_slots_dev,
                        const int64_t* batch_rope_off_dev, int draft_vocab, bool stochastic,
                        bool batched) const;
    void emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                           std::span<const int32_t> host_tokens,
                           nn::Tensor<const __nv_bfloat16> hc_in, int pos0, int rope_pos0,
                           const int64_t* pos_dev) const;
    void emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots, const int32_t* tok_dev,
                            nn::Tensor<const __nv_bfloat16> hc_in,
                            const seppia::kernels::SlotInput* slots_dev,
                            const int64_t* rope_off_dev) const;

    Model& rt_;
    std::unique_ptr<MtpWeights> weights_;
    const spec::MtpSlotPool* pool_ = nullptr;
    kv::Format kv_fmt_ = kv::Format::fp8;
    int fitted_ctx_tokens_ = 16;
    int max_ctx_tokens_ = 16;
    int max_steps_ = k_default_mtp_steps;
    int suffix_max_tokens_ = 0;
    bool suffix_by_default_ = false;
    int vocab_override_ = 0;
    bool graphs_enabled_ = true;
    uint64_t fingerprint_hash_ = 0;

    uint64_t obs_total_ = 0;
    uint64_t obs_gt_t0_ = 0;
    uint64_t obs_gt_t1_ = 0;
    uint64_t obs_gt_t2_ = 0;

    cuda::Arena fixed_arena_;
    cuda::Arena scratch_arena_;
    cuda::PinnedHost sample_pinned_;
    cuda::Event sample_h2d_done_;
    bool sample_h2d_in_flight_ = false;

    __nv_bfloat16* dev_hc_cur_ = nullptr;
    __nv_bfloat16* dev_embed_stage_ = nullptr;
    int32_t* dev_draft_tokens_ = nullptr;
    int32_t* dev_sparse_ids_ = nullptr;
    float* dev_sparse_probs_ = nullptr;
    MtpSoloSampleParams* dev_solo_sampling_ = nullptr;
    MtpSoloSampleParams* host_solo_sampling_ = nullptr;
};

std::unique_ptr<spec::Drafter> make_mtp_drafter(Model& rt, spec::Kind kind,
                                                 const spec::Settings& settings,
                                                 int max_ctx_tokens);

}  // namespace seppia::models::qwen4
