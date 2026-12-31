#pragma once

#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/graph_cache.h"
#include "cuda/heap.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "kernels/attn/mla.h"
#include "kernels/common/slot_input.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/elastic.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/kv_resident.h"
#include "models/common/model.h"
#include "models/common/prefill_stage.h"
#include "models/common/step.h"
#include "models/common/warm.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/deepseek.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/engram_table.h"
#include "models/deepseek/probe.h"
#include "models/deepseek/vision.h"
#include "moe/cache.h"
#include "nn/batch.h"
#include "nn/ctx.h"
#include "nn/sampler.h"
#include "seppia/edit.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "spec/verify.h"
#include "vision/encode.h"
#include "weights/host_table.h"
#include "weights/io/checkpoint.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::spec {
class Drafter;
}

namespace seppia::models::deepseek {

inline constexpr int k_step_batch_tokens = 8;
inline constexpr int k_max_step_rows =
    nn::k_max_active_slots > k_step_batch_tokens ? nn::k_max_active_slots : k_step_batch_tokens;
inline constexpr uint32_t k_state_bundle_magic = 0x44534D4Cu;
inline constexpr uint32_t k_state_bundle_schema_version = 1u;
inline constexpr int32_t k_slot_meta_magic = static_cast<int32_t>(k_state_bundle_magic);
inline constexpr int32_t k_slot_meta_schema_version =
    static_cast<int32_t>(k_state_bundle_schema_version);

inline void push_recent_tokens(std::vector<int32_t>& recent,
                               std::span<const int32_t> tokens) {
    for (int32_t tok : tokens) {
        recent.push_back(tok);
        if (recent.size() > 8u) recent.erase(recent.begin());
    }
}

struct LayerWeights {
    weights::Dense hc_attn_fn{};
    const float* hc_attn_bias = nullptr;
    const float* hc_attn_scale = nullptr;
    weights::Dense hc_ffn_fn{};
    const float* hc_ffn_bias = nullptr;
    const float* hc_ffn_scale = nullptr;

    const float* input_norm = nullptr;
    const float* post_attn_norm = nullptr;

    weights::Dense wq_a{};
    const float* q_norm = nullptr;
    weights::Dense wq_b{};
    weights::Dense wkv_a{};
    const float* kv_norm = nullptr;
    weights::Dense wo_a{};
    weights::Dense wo_b{};
    const float* attn_sink = nullptr;

    weights::Dense compress_kv{};
    weights::Dense compress_gate_mat{};
    const float* compress_gate = nullptr;
    const float* compress_norm = nullptr;
    weights::Dense indexer_wq{};
    weights::Dense indexer_wk{};
    weights::Dense indexer_w_proj{};
    const float* indexer_k_norm_w = nullptr;
    const float* indexer_k_norm_b = nullptr;

    const void* router_w = nullptr;
    const float* router_bias = nullptr;
    const float* router_bias_vl = nullptr;
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Expert experts{};
    seppia::kernels::moe::ExpertLora expert_lora{};
    bool experts_offloaded = false;
    bool experts_in_graph_cache = false;
    int expert_tier_index = -1;
    seppia::kernels::moe::cache::Table moe_cache{};

    bool has_engram = false;
    EngramGpuWeights engram_gpu{};
    EngramTable engram;
};

struct LoadedWeights {
    ModelConfig cfg{};
    Schedule schedule{};
    weights::Dense embed{};
    const float* final_norm = nullptr;
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;
    cuda::Heap weight_heap;
    std::unique_ptr<weights::checkpoint::Bundle> backing_bundle;
    std::unique_ptr<moe::ExpertTier> expert_tier;
    bool has_offloaded_experts = false;
    bool supports_in_graph_experts = true;
    bool has_dspark_weights = false;
    uint64_t active_lora_hash = 0;
    weights::Policy resolved_policy{};

    std::size_t resident_vram_bytes() const noexcept { return weight_heap.mapped_bytes(); }
};

std::unique_ptr<LoadedWeights> load_weights(const RuntimeConfig& cfg, const Schedule& sched,
                                            const gpu::Facts& facts, Stream stream);

struct StepIn {
    std::array<int32_t, k_max_step_rows> tokens{};
    std::array<uint8_t, k_max_step_rows> image_mask{};
    std::array<int32_t, k_max_step_rows> pos{};
    std::array<int64_t, k_max_step_rows> pos64{};
    std::array<int32_t, k_max_step_rows> batch_slot_ids{};
    std::array<seppia::kernels::SlotInput, k_max_step_rows> slots{};
};
static_assert(std::is_trivially_copyable_v<StepIn>);

struct RuntimeStateConfig {
    int max_ctx_tokens = 0;
    int max_batch = k_step_batch_tokens;
    int prefill_chunk_tokens = k_prefill_chunk_tokens;
    int max_slots = 1;
    int checkpoint_slots = 1;
    int max_kv_pages = 1;
    int init_mapped_pages = 1;
    int resident_pages = 0;
    std::size_t scratch_bytes = 0;
    std::size_t vram_floor_bytes = 0;
    std::optional<std::size_t> retry_vram_floor_bytes{};
    bool is_wddm = false;
};

struct KvSourceCache {
    int layer_id = -1;
    int ratio = 2;
    int rows_per_page = 8;
    int max_comp_rows = 0;
    std::size_t comp_page_stride_bytes = 0;
    std::size_t idx_page_stride_bytes = 0;
    std::vector<int> compress_lens;

    cuda::Heap compressed_kv_heap;
    cuda::Heap indexer_k_heap;

    cuda::DeviceBuffer state_kv;
    cuda::DeviceBuffer state_score;
    cuda::DeviceBuffer state_valid;
    cuda::DeviceBuffer scratch_kv;
    cuda::DeviceBuffer scratch_score;
    cuda::DeviceBuffer scratch_valid;
    cuda::DeviceBuffer verify_hist_kv;
    cuda::DeviceBuffer verify_hist_score;
    int verify_hist_cap = 0;
    cuda::DeviceBuffer compress_len_dev;
    cuda::DeviceBuffer post_compress_len_dev;
    cuda::DeviceBuffer comp_pos_i64_dev;

    void* compressed_kv_data() const noexcept { return compressed_kv_heap.base(); }
    void* indexer_k_data() const noexcept { return indexer_k_heap.base(); }

    seppia::kernels::attn::mla::CompressState compress_state_for_slot(
        int phys_slot, int dim, bool record_verify = false) noexcept {
        const auto su = static_cast<std::size_t>(phys_slot);
        const auto du = static_cast<std::size_t>(dim);
        const std::size_t hist_off = su * static_cast<std::size_t>(verify_hist_cap) * du;
        return seppia::kernels::attn::mla::CompressState{
            .state_kv = static_cast<float*>(state_kv.data()) + su * du,
            .state_score = static_cast<float*>(state_score.data()) + su * du,
            .state_valid = static_cast<int32_t*>(state_valid.data()) + su,
            .dim = dim,
            .verify_hist_kv =
                record_verify ? (static_cast<float*>(verify_hist_kv.data()) + hist_off) : nullptr,
            .verify_hist_score =
                record_verify ? (static_cast<float*>(verify_hist_score.data()) + hist_off)
                              : nullptr,
            .verify_hist_cap = record_verify ? verify_hist_cap : 0,
        };
    }

    seppia::kernels::attn::mla::CompressState compress_state_base(int dim) noexcept {
        return seppia::kernels::attn::mla::CompressState{
            .state_kv = static_cast<float*>(state_kv.data()),
            .state_score = static_cast<float*>(state_score.data()),
            .state_valid = static_cast<int32_t*>(state_valid.data()),
            .dim = dim,
        };
    }
};

struct DraftCheckpoint {
    int start_pos = 0;
    int saved_count = 0;
    std::vector<int32_t> saved_recent_tokens;
    std::vector<int> saved_compress_lens;
    bool active = false;
};

struct RuntimeState {
    ModelConfig cfg{};
    Schedule schedule{};
    seppia::kernels::attn::mla::LatentKvFormat kv_fmt =
        seppia::kernels::attn::mla::LatentKvFormat::fp8_fp4;
    int page_tokens = 16;
    int max_ctx = 0;
    int max_batch = k_step_batch_tokens;
    int max_slots = 1;
    int checkpoint_slots = 1;
    int max_kv_pages = 1;
    int init_mapped_pages = 1;
    int mapped_kv_pages = 0;
    int max_pages_per_slot = 1;
    int step_rows_cap = k_step_batch_tokens;
    int prefill_chunk_tokens = k_prefill_chunk_tokens;
    int ring_slots = k_window_ring_slots;
    std::size_t window_slot_stride_bytes = 0;
    int l20_block_mask_stride = 0;
    uint32_t kv_generation = 0;

    cuda::VmmReservoir kv_reservoir;
    std::unique_ptr<models::KvResident> kv_resident;

    std::vector<cuda::DeviceBuffer> window_rings;
    std::vector<KvSourceCache> kv_sources;
    std::vector<EngramStageBuffer> engram_stages;

    cuda::OwnedStream side_stream;
    cuda::DeviceBuffer side_q8_workspace;
    cuda::Event fork_ev;
    cuda::Event join_ev;
    cuda::Event shared_fork_ev;
    cuda::OwnedStream engram_copy_stream;
    std::array<cuda::Event, k_default_engram_layers.size()> engram_ready_ev;
    std::array<cuda::Event, k_default_engram_layers.size()> engram_consumed_ev;
    std::array<bool, k_default_engram_layers.size()> engram_consumed_armed{};
    weights::HostTablePrefetchWorker engram_worker;

    cuda::Arena scratch;
    cuda::Arena prefill_io_arena;
    cuda::DeviceBuffer block_tables_dev;
    models::StepIo<StepIn, int32_t> step_io;
    cuda::DeviceBuffer step_in_dev;
    cuda::DeviceBuffer taps_dev;
    cuda::DeviceBuffer logits_dev;
    cuda::DeviceBuffer ckpt_logits_dev;
    cuda::DeviceBuffer carry_x_dev;
    cuda::DeviceBuffer carry_pre_dev;
    cuda::DeviceBuffer l20_block_mask_dev;
    cuda::DeviceBuffer draft_win_backup;
    std::vector<DraftCheckpoint> draft_ckpts;
    cuda::PinnedHost host_top_idx_pinned;
    std::vector<int32_t> host_top_idx_fallback;
    cuda::PinnedHost host_slot_idx_pinned;
    std::vector<int32_t> host_slot_idx_fallback;
    cuda::PinnedHost nvme_wave_stage_pinned;
    cuda::Event nvme_wave_stage_done;
    bool nvme_wave_stage_busy = false;
    bool nvme_wave_stage_tried = false;

    models::KvSlots slots;
    std::vector<std::vector<int32_t>> slot_recent_tokens;
    Stream main_stream = nullptr;
    bool kv_fallback_noted = false;

    RuntimeState(const ModelConfig& cfg, const Schedule& sched, kv::Format req_fmt,
                 const RuntimeStateConfig& state_cfg, Stream main_stream);
    ~RuntimeState() noexcept;
    RuntimeState(const RuntimeState&) = delete;
    RuntimeState& operator=(const RuntimeState&) = delete;

    StepIn* step_in_ptr() const noexcept { return static_cast<StepIn*>(step_in_dev.data()); }
    int total_slots() const noexcept { return max_slots + checkpoint_slots; }
    int resolve_phys_slot(nn::SlotRef ref) const { return slots.resolve_phys_slot(ref); }
    void* window_ring_ptr(int layer, int phys_slot) const noexcept;
    const int32_t* slot_block_table_dev(int slot_id) const noexcept;
    bool kv_resident_active() const noexcept { return kv_resident && kv_resident->is_active(); }

    void reserve_engram_stages(std::span<const std::size_t> row_bytes_per_table);
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids, Stream stream);
    void set_slot_page(int32_t slot_id, int32_t logical_page, int32_t physical_page, Stream stream);
    void ensure_default_pages(int32_t slot_id, int needed_tokens, Stream stream);
    void copy_slot(nn::SlotRef dst, nn::SlotRef src, Stream stream);
    void copy_kv_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages,
                       Stream stream);
    void save_draft_checkpoint(int slot_id, int start_pos, int count, Stream stream);
    void rollback_draft_checkpoint(int slot_id, int start_pos, int total_verified, int n_accepted,
                                   Stream stream);

    int grow_kv_pages(int target_pages, int min_target_pages, std::size_t vram_floor_bytes,
                      std::optional<std::size_t> retry_vram_floor_bytes, bool is_wddm,
                      models::Model* model, spec::Drafter* drafter, Stream stream);
    int shrink_kv_pages(int target_pages, bool release_to_driver, std::size_t vram_floor_bytes,
                        std::optional<std::size_t> retry_vram_floor_bytes, bool is_wddm,
                        models::Model* model, spec::Drafter* drafter, Stream stream);

    bool describe_state_bundle(std::span<const int32_t> page_ids,
                               std::optional<nn::SlotRef> state_slot, std::size_t host_mirror_bytes,
                               StateBundle& out_bundle) const;
    bool apply_slot_metadata(nn::SlotRef state_slot, std::span<const int32_t> metadata,
                             Stream stream);

    int32_t* host_top_idx_buf(std::size_t count);
    int32_t* host_slot_idx_buf(std::size_t count);
    void stage_nvme_wave_h2d(void* dev_dst, const void* host_src, std::size_t bytes,
                             Stream stream);

    void reset_slot_family(int32_t slot_id, Stream stream);
    void reset_slot(int32_t slot_id, Stream stream);
    void reset(Stream stream);

  private:
    int run_elastic_kv(bool is_grow, int clamped_target, int min_target_pages,
                       bool release_to_driver, std::size_t vram_floor_bytes,
                       std::optional<std::size_t> retry_vram_floor_bytes, bool is_wddm,
                       models::Model* model, spec::Drafter* drafter, Stream stream);
};

struct ForwardArgs {
    int tokens = 0;
    int pos_base = 0;
    int slot_id = 0;
    int batch_bucket_slots = 1;
    int start_layer = 0;
    int end_layer = -1;
    ForwardFlags flags = k_fwd_embed | k_fwd_head;
    std::uint32_t force_l2_source_mask = 0u;
    const int32_t* pos_dev = nullptr;
    const int64_t* pos_i64_dev = nullptr;
    const int32_t* tok_dev = nullptr;
    const int32_t* batch_slot_ids_dev = nullptr;
    const seppia::kernels::SlotInput* step_slots_dev = nullptr;
    const __nv_bfloat16* embed_override_dev = nullptr;
    const uint8_t* image_mask_dev = nullptr;
    __nv_bfloat16* carry_x_dev = nullptr;
    float* carry_pre_dev = nullptr;
    int32_t* ext_shared_sel_dev = nullptr;
    uint8_t* ext_l20_block_mask_dev = nullptr;
    int ext_l20_block_mask_stride = 0;
    std::span<const int32_t> host_tokens{};
    std::span<const int32_t> prev_tokens{};
    int max_ctx_tokens = 0;
    __nv_bfloat16* taps_out_dev = nullptr;
    float* logits_out_dev = nullptr;
    std::vector<int64_t>* expert_freq_out = nullptr;
    int total_prompt_tokens = 0;
    int chunk_prompt_offset = 0;
};

std::size_t measure_scratch_bytes(const LoadedWeights& weights, const gpu::Facts& facts,
                                  const gpu::Paths& paths, int max_chunk_tokens,
                                  int max_ctx_tokens = 0, int max_step_rows = k_step_batch_tokens,
                                  bool kv_resident_active = false);

void run_forward(nn::Ctx& c, const LoadedWeights& weights, RuntimeState& state,
                 const weights::edit::Plan& edit_plan, const gpu::Facts& facts,
                 const gpu::Paths& paths, const ForwardArgs& args);

void run_layer_kv_warm(nn::Ctx& c, const LoadedWeights& weights, RuntimeState& state, int layer,
                       int tokens, int pos_base, const __nv_bfloat16* carry_x_dev,
                       const float* carry_pre_dev, const gpu::Facts& facts,
                       const gpu::Paths& paths, int slot_id = 0);

class DeepseekVerify;

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    std::size_t vision_encode_scratch_bytes(std::span<const PromptImage> images) const override;
    std::unique_ptr<spec::Drafter> make_native_drafter(spec::Kind kind,
                                                       const spec::Settings& settings,
                                                       int max_ctx_tokens) override;
    void bind_drafter(spec::Drafter* drafter) override {
        drafter_ = drafter;
        sync_model_info();
    }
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

    std::size_t graph_cache_size() const noexcept {  // dead-wiring-ok: test-hook
        return step_graphs_.size();
    }

  private:
    friend class DeepseekVerify;

    void sync_model_info() noexcept;
    nn::BatchSpec build_batch_spec() const noexcept;
    KvMemoryStats compute_kv_memory_stats() const noexcept;
    void reset_all_state();
    void ensure_slot_pages(int32_t slot_id, int needed_tokens, Stream stream);
    PrefillOut prefill_one(const PrefillRequest& req, spec::Drafter* drafter);
    void set_inputs(std::span<const int32_t> tokens, int position);
    const float* run_step(int m);
    const float* run_step_eager(int m);
    const float* run_step_impl(int m, bool allow_graph, bool record_verify_history = false);
    cuda::GraphOutcome run_step_graphed(const nn::StepKey& key, bool allow_graph,
                                        bool emit_step_io, const char* fallback_reason,
                                        FunctionRef<void(nn::Ctx&)> emit);
    bool prepare_batch_step_state(const spec::BatchStepPlan& plan, Stream s);
    spec::VerifyStepOutcome spec_verify_step(const spec::VerifyStepRequest& req);
    PrefillOut prefill_layer_major(const PrefillRequest& req,
                                   const std::vector<vision::EncodedImage>& img_embs);
    nn::StepKey make_step_key(const StepKeySpec& spec) const noexcept;
    int max_compress_ratio() const noexcept;
    std::size_t estimate_slot_state_bytes(bool bf16_kv) const noexcept;
    std::size_t estimate_checkpoint_slot_bytes(bool bf16_kv) const noexcept;
    void reserve_state_engram_stages();
    void ensure_state();
    void ensure_spec_buffers();

    RuntimeConfig cfg_{};
    weights::edit::Plan edit_plan_{};
    Schedule schedule_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<LoadedWeights> weights_;
    std::unique_ptr<RuntimeState> state_;
    std::unique_ptr<VisionEncoder> vision_;
    spec::Drafter* drafter_ = nullptr;
    kv::Format kv_format_ = kv::Format::fp8;
    int max_ctx_ = 0;
    uint64_t model_hash_ = 0;
    std::vector<int> verify_widths_{1, 2, 3, 4, 5};
    std::vector<int32_t> pending_tokens_;
    int pending_pos_ = 0;
    std::vector<int32_t> h_comp_len_stage_;
    std::vector<int32_t> h_post_comp_len_stage_;
    std::array<int64_t, 8> h_comp_pos64_stage_{};
    std::vector<int32_t> h_prefill_safe_toks_;
    std::vector<uint8_t> h_prefill_mask_;
    models::PinnedTokenRing prefill_tok_ring_;
    cuda::DeviceBuffer q8_workspace_;
    mutable nn::SlotSampler sampler_;
    cuda::GraphCache<nn::StepKey> step_graphs_{128};
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_;
    cuda::Arena spec_buf_dev_;
    cuda::PinnedHost spec_buf_host_;
    std::vector<std::byte> spec_buf_pageable_;
    nn::BitmaskBuf bitmask_buf_{};
    int32_t* spec_out_tokens_host_ = nullptr;
    int32_t* spec_out_accepted_host_ = nullptr;
    nn::SlotError* spec_out_error_host_ = nullptr;
    int max_slots_ = 1;
    int checkpoint_slots_ = 1;
    int reserved_kv_pages_ = 0;
    int init_kv_pages_ = 0;
    int mapped_kv_pages_ = 0;
    int device_index_ = 0;
    std::uint32_t force_l2_source_mask_ = 0u;
    bool batch_pool_initialized_ = false;
};

}  // namespace seppia::models::deepseek
