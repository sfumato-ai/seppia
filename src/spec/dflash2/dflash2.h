#pragma once

#include "cuda/buffer.h"
#include "cuda/graph.h"
#include "cuda/graph_cache.h"
#include "cuda/stream.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "spec/dflash2/config.h"
#include "spec/dflash2/kernels.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::spec::dflash2 {

struct LayerWeights {
    nn::RmsNorm<Bf16> input_norm{};
    nn::RmsNorm<Bf16> post_attn_norm{};
    nn::RmsNorm<Bf16> q_norm{};
    nn::RmsNorm<Bf16> k_norm{};
    nn::Linear qkv_proj{};
    nn::Linear kv_proj{};
    nn::Linear q_proj{};
    nn::Linear k_proj{};
    nn::Linear v_proj{};
    nn::Linear o_proj{};
    nn::Mlp mlp{};
    nn::Linear attn_conv_proj{};
    nn::Linear mlp_conv_proj{};
    const __nv_bfloat16* attn_conv_base = nullptr;
    const __nv_bfloat16* mlp_conv_base = nullptr;
    __nv_bfloat16* k_ring = nullptr;
    __nv_bfloat16* v_ring = nullptr;

    bool has_split_qkv() const noexcept { return q_proj.out_features() > 0; }
};

static_assert(std::is_trivially_copyable_v<LayerWeights>);

struct WeightSet {
    nn::Linear fc{};
    nn::RmsNorm<Bf16> hidden_norm{};
    nn::RmsNorm<Bf16> final_norm{};
    nn::Linear selector_proj{};
    std::vector<LayerWeights> layers;
};

struct DeviceParams {
    int32_t block_ids[k_max_block_size];
    int64_t prefix_len;
    int64_t rope_pos_offset;
    int64_t commit_start_pos;
    float temperature;
    int32_t top_k;
    float top_p;
    uint64_t seed;
    int32_t draft_tokens[k_max_block_size];
    float draft_confidences[k_max_block_size];
    int32_t sparse_ids[k_max_block_size * k_max_top_k];
    float sparse_probs[k_max_block_size * k_max_top_k];
    int32_t draft_count;
    seppia::kernels::TreeSpec tree_spec;
    seppia::kernels::TreeSpec tree_spec_evict;
    spec::TreeDraftMeta tree_meta;
    SuffixHint suffix_hint;
    float tree_temp;
    float tree_depth_decay;
    int32_t tree_max_width;
    int32_t tree_target_nodes;
    int32_t tree_evict_nodes;
    int32_t tree_exhausted;
};

static_assert(std::is_trivially_copyable_v<DeviceParams>);

struct BatchCommitSegment {
    int32_t slot_id = -1;
    int32_t row_offset = 0;
    int32_t row_count = 0;
    int64_t start_pos = 0;
    uint8_t has_tree_path = 0;
    int8_t tree_path[seppia::kernels::k_max_tree_nodes]{};
};

static_assert(std::is_trivially_copyable_v<BatchCommitSegment>);

struct BatchCommitRings {
    __nv_bfloat16* k_rings[k_max_batch_draft_slots];
    __nv_bfloat16* v_rings[k_max_batch_draft_slots];
    BatchCommitSegment segments[k_max_batch_draft_slots];
    int32_t segment_count;
};

static_assert(std::is_trivially_copyable_v<BatchCommitRings>);

struct BatchDeviceInputs {
    int32_t block_ids[k_max_batch_draft_rows];
    int64_t prefix_lens[k_max_batch_draft_slots];
    int32_t anchor_tokens[k_max_batch_draft_slots];
    float temperatures[k_max_batch_draft_slots];
    uint64_t rng_seeds[k_max_batch_draft_slots];
    uint64_t rng_counters[k_max_batch_draft_slots];
    uint8_t has_gumbel[k_max_batch_draft_slots];
    const __nv_bfloat16* k_rings[k_max_batch_layers][k_max_batch_draft_slots];
    const __nv_bfloat16* v_rings[k_max_batch_layers][k_max_batch_draft_slots];
    int32_t num_slots;
    int32_t block_size;
    int32_t tree_target_nodes;
};

static_assert(std::is_trivially_copyable_v<BatchDeviceInputs>);

struct BatchDeviceOutputs {
    int32_t draft_tokens[k_max_batch_draft_slots * k_max_block_size];
    float draft_confidences[k_max_batch_draft_slots * k_max_block_size];
    int32_t draft_counts[k_max_batch_draft_slots];
    seppia::kernels::TreeSpec slot_trees[seppia::kernels::k_max_batch_tree_slots];
};

static_assert(std::is_trivially_copyable_v<BatchDeviceOutputs>);

struct BatchDeviceParams {
    BatchDeviceInputs in;
    BatchDeviceOutputs out;
    BatchCommitRings commit_rings[k_max_batch_layers];
};

static_assert(std::is_trivially_copyable_v<BatchDeviceParams>);

enum class DFlashGraphKind : uint8_t {
    solo_draft,
    solo_tree,
    solo_commit,
    batch_draft,
    batch_commit,
};

struct DFlashGraphKey {
    DFlashGraphKind kind = DFlashGraphKind::solo_draft;
    int num_slots = 0;
    int block_size = 0;
    int tier_idx = 0;
    int rows = 0;
    int target_nodes = 0;
    bool flag = false;
    bool operator==(const DFlashGraphKey&) const noexcept = default;
};

inline constexpr std::size_t k_max_dflash_graphs = 128;

std::size_t measure_draft_scratch_bytes(const Config& cfg, weights::QuantFormat weight_format,
                                        const weights::Dense& unembed, int valid_vocab = 0,
                                        bool with_strip_map = false, int map_strips = 0,
                                        int batch_num_slots = 0, int batch_block_size = 0,
                                        bool with_compact_q4 = false,
                                        const WeightFormatSpec* format_spec = nullptr);

std::size_t measure_commit_scratch_bytes(const Config& cfg, weights::QuantFormat weight_format,
                                         int max_chunk_rows = k_ctx_chunk_rows,
                                         const WeightFormatSpec* format_spec = nullptr);

class DFlash2 final : public spec::Drafter {
  public:
    DFlash2(const spec::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
            const std::filesystem::path& model_path, const spec::SharedWeights& shared_weights,
            int max_ctx_tokens, Stream stream);
    ~DFlash2() noexcept override;

    DFlash2(const DFlash2&) = delete;
    DFlash2& operator=(const DFlash2&) = delete;

    spec::Kind kind() const noexcept override { return spec::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override {
        return cfg_.target_layer_ids;
    }
    int last_tap_layer() const noexcept override;
    bool supports_bg_context_proj(int rows) const noexcept override;
    void emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) override;
    void note_context_preprojected(const uint16_t* taps_dev, int rows,
                                   std::span<const int16_t> row_indices = {}) noexcept override;
    bool emit_graph_draft_step(const spec::GraphStepIo& io, Stream stream) override;
    int max_tokens() const noexcept override { return max_tokens_; }
    int max_verify_nodes() const noexcept override {
        return max_verify_nodes_ > 0 ? max_verify_nodes_ : (max_tokens_ + 1);
    }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    spec::Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    spec::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    spec::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override;

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override;
    std::vector<DeviceSpan> checkpoint_write_spans() override;
    std::span<const int32_t> context_tokens() const noexcept override;
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override;
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    const Config& config() const noexcept { return cfg_; }
    std::size_t kv_ring_bytes() const noexcept { return kv_ring_bytes_; }
    std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
    bool codebooks_on_host() const noexcept { return codebooks_on_host_; }
    std::size_t codebook_bytes() const noexcept { return codebook_bytes_; }
    std::size_t heap_bytes() const noexcept { return arena_.bytes(); }
    std::size_t workspace_bytes() const noexcept override {
        return arena_.bytes() + compact_q4_buf_.bytes();
    }
    int length() const noexcept { return length_; }
    int slot_length(int32_t slot_id) const noexcept {
        return (slot_id >= 0 && slot_id < k_max_batch_draft_slots)
                   ? slot_lengths_[static_cast<std::size_t>(slot_id)]
                   : 0;
    }
    int compact_q4_vocab() const noexcept { return compact_q4_vocab_; }
    int num_shortlist_tiers() const noexcept { return num_tiers_; }

    void commit_taps_only(const uint16_t* taps_bf16_dev, int rows, int start_pos,
                          Stream stream) override;
    spec::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream) override;
    void set_sampling(int32_t top_k, float top_p) noexcept override;
    bool supports_tree_mode() const noexcept override { return cfg_.supports_tree_mode(); }
    void set_tree_config(const spec::TreeConfig& cfg) noexcept override;
    void set_max_verify_nodes(int max_nodes) noexcept override;
    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override;
    int cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset, float temperature,
                             uint64_t seed, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream stream) override;

    spec::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;
    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override;
    void observe_slots(std::span<const spec::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override;
    spec::BatchProposeHandle propose_slots_begin(spec::Source source,
                                                  std::span<const spec::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override;
    void propose_slots_end(const spec::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override;
    void consume_pending_device_draft(const spec::BatchProposeHandle& handle,
                                      Stream stream) override;
    void clear_caches() override;

  private:
    struct ShortlistTier {
        int vocab = 0;
        int hot_offset = 0;
        int32_t* row_map_dev = nullptr;
        uint32_t synced_gen = 0;
        int prefix_strips = 0;
        int map_strips = 0;
        int32_t* strip_map_dev = nullptr;
    };

    void init_shortlist(const ShortlistTierPlan& plan, CompactQ4 chosen, Stream stream);
    void observe_tokens(std::span<const int32_t> tokens) noexcept;
    void sync_active_shortlist(Stream stream);
    void run_draft_pass(nn::Ctx& c, int tier_idx, bool tree_mode = false, int num_slots = 0,
                        int block_size = 0, int tree_target_nodes = 0) const;
    void run_commit_proj(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows) const;
    void run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                    const int64_t* start_pos_dev, int64_t start_pos);
    void run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int total_rows,
                    const BatchCommitSegment* segments, int segment_count);
    void upload_commit_rings(std::span<const BatchCommitSegment> segments, int layer_begin,
                             int layer_count, Stream stream);
    void store_preprojected_commit_rings(std::span<const BatchCommitSegment> segments,
                                         int max_row_end, Stream stream);
    void clear_preprojected() noexcept {
        preprojected_taps_dev_ = nullptr;
        preprojected_rows_ = 0;
        preprojected_row_index_count_ = 0;
    }
    void set_slot_length(int32_t slot_id, int len) noexcept {
        const int clamped = len > 0 ? len : 0;
        if (slot_id >= 0 && slot_id < k_max_batch_draft_slots) {
            slot_lengths_[static_cast<std::size_t>(slot_id)] = clamped;
        }
        if (slot_id == 0) length_ = clamped;
    }
    int min_layer_ring_slots() const noexcept {
        int min_slots = ring_slots_;
        for (int count : layer_ring_slots_) {
            if (count > 0 && (min_slots <= 0 || count < min_slots)) min_slots = count;
        }
        return min_slots;
    }
    void reset_staged_embed_anchors(Stream stream);
    std::byte* slot_ring_base(int32_t slot_id) const noexcept;
    __nv_bfloat16* slot_layer_k_ring(int32_t slot_id, int layer) const noexcept;
    __nv_bfloat16* slot_layer_v_ring(int32_t slot_id, int layer) const noexcept;
    spec::Proposal make_proposal(bool stochastic) const noexcept;
    int resolved_tree_target_nodes() const noexcept;
    int resolved_tree_evict_nodes(int target_nodes) const noexcept;
    void launch_draft(int32_t anchor_token, const int32_t* anchor_dev, int token_pos,
                      float temperature, uint64_t seed, Stream stream);
    void prepare_draft_buckets(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                               std::size_t vram_floor_bytes);
    void prepare_commit_buckets(int verify_row_cap, Stream stream);
    void ensure_graph(Stream stream, std::size_t vram_floor_bytes);
    void ensure_tree_graph(Stream stream, int max_nodes_tier, bool& warm_middle_tiers);
    void launch_commit_graph(int rows, Stream stream);
    void launch_draft_graph(Stream stream);
    void launch_tree_graph(int max_nodes_tier, int target_nodes, Stream stream);

    Config cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    bool use_cuda_graphs_ = true;
    weights::QuantFormat weight_format_ = weights::QuantFormat::bf16;
    float min_confidence_ = 0.0f;
    float step_cost_ratio_ = 0.0f;
    float c0_ratio_ = 0.0f;
    int ring_slots_ = 0;
    int full_ring_cap_ = 0;
    std::vector<int> layer_ring_slots_;
    std::vector<RingOffsets> layer_ring_offsets_;
    int max_tokens_ = 0;
    int base_max_tokens_ = 0;
    int max_verify_nodes_ = 0;
    int valid_vocab_ = 0;
    int length_ = 0;
    int checkpoint_length_ = 0;
    bool has_checkpoint_ = false;
    int32_t sampling_top_k_ = 0;
    float sampling_top_p_ = 1.0f;
    uint64_t fingerprint_hash_ = 0;
    cuda::OwnedStream trim_stream_;
    cuda::Event activity_done_;
    bool activity_armed_ = false;

    cuda::DeviceBuffer arena_;
    cuda::DeviceBuffer q8_workspace_owned_;
    cuda::PinnedHost codebooks_host_{};
    bool codebooks_on_host_ = false;
    std::size_t codebook_bytes_ = 0;
    spec::SharedWeights shared_{};
    WeightSet w_{};
    weights::Dense pred_codebook_{};
    weights::Dense succ_codebook_{};

    std::byte* kv_ring_base_ = nullptr;
    std::size_t kv_ring_bytes_ = 0;
    std::byte* checkpoint_buf_ = nullptr;
    void* scratch_base_ = nullptr;
    std::size_t scratch_bytes_ = 0;
    DeviceParams* params_dev_ = nullptr;
    __nv_bfloat16* embed_stage_dev_ = nullptr;
    __nv_bfloat16* commit_taps_stage_dev_ = nullptr;
    __nv_bfloat16* ctx_kv_proj_dev_ = nullptr;
    int ctx_kv_proj_layer_stride_elems_ = 0;
    int ctx_kv_proj_max_rows_ = 0;
    const uint16_t* preprojected_taps_dev_ = nullptr;
    int preprojected_rows_ = 0;
    bool embed_on_host_ = false;

    std::array<ShortlistTier, k_max_shortlist_tiers> tiers_{};
    int num_tiers_ = 0;
    int active_tier_ = 0;
    bool exl3_strip_mode_ = false;
    int total_strips_ = 0;
    int pinned_tail_begin_ = 0;
    int pinned_tail_count_ = 0;
    int shortlist_pin_phase_ = 0;
    int32_t* shortlist_map_dev_ = nullptr;
    cuda::PinnedHost shortlist_hot_pinned_{};
    static constexpr std::size_t k_shortlist_pin_events = 2u * (k_max_shortlist_tiers - 1u);
    std::array<cuda::Event, k_shortlist_pin_events> shortlist_h2d_ev_{};
    std::array<bool, k_shortlist_pin_events> shortlist_h2d_inflight_{};
    std::vector<uint8_t> hot_mask_;
    std::array<std::array<int32_t, k_shortlist_hot_slots>, k_max_shortlist_tiers - 1> hot_ring_{};
    std::array<int, k_max_shortlist_tiers - 1> hot_cursor_{};
    std::array<uint32_t, k_max_shortlist_tiers - 1> hot_gen_{};
    int obs_count_ = 0;
    int win_pos_ = 0;
    std::array<uint32_t, k_max_shortlist_tiers - 1> miss_mask_{};

    struct ShortlistState {
        int active_tier = 0;
        int obs_count = 0;
        int win_pos = 0;
        std::array<uint32_t, k_max_shortlist_tiers - 1> miss_mask{};
        std::array<int, k_max_shortlist_tiers - 1> hot_cursor{};
        std::array<std::array<int32_t, k_shortlist_hot_slots>, k_max_shortlist_tiers - 1>
            hot_ring{};
    };

    void rebuild_hot_mask() noexcept;
    bool parse_checkpoint_meta(std::span<const int32_t> ctx_tokens, int& out_length,
                               ShortlistState& out_state) const noexcept;

    ShortlistState ckpt_shortlist_{};
    std::vector<int32_t> ckpt_ctx_meta_;

    cuda::GraphCache<DFlashGraphKey> graphs_{k_max_dflash_graphs};
    bool graph_ready_ = false;
    bool solo_graphs_armed_ = false;
    std::array<bool, 2> tree_graph_ready_{};

    bool tree_mode_ = false;
    float tree_temp_ = 0.0f;
    float tree_depth_decay_ = 0.95f;
    int32_t tree_max_width_ = 4;
    int32_t tree_target_nodes_ = 0;
    int32_t tree_evict_nodes_ = 0;
    SuffixHint suffix_hint_{};

    cuda::DeviceBuffer compact_q4_buf_;
    int compact_q4_vocab_ = 0;

    int slot_count_ = 1;
    bool slots_initialized_ = false;
    std::vector<cuda::DeviceBuffer> extra_kv_rings_;
    BatchDeviceParams* batch_params_dev_ = nullptr;
    cuda::PinnedHost batch_io_pinned_{};
    cuda::PinnedHost cascade_io_pinned_{};
    cuda::PinnedHost batch_embed_host_stage_{};
    cuda::Event batch_draft_done_{};
    cuda::Event batch_commit_h2d_done_{};
    cuda::Event batch_draft_h2d_done_{};
    bool batch_commit_h2d_inflight_ = false;
    bool batch_draft_h2d_inflight_ = false;
    std::array<int, k_max_batch_draft_slots> batch_request_indices_{};
    std::array<int, k_max_batch_draft_slots> batch_max_draft_tokens_{};
    std::array<int, k_max_batch_draft_slots> slot_lengths_{};
    int batch_pending_slots_ = 0;
    int staged_embed_block_tokens_ = 0;
    int staged_embed_slot_count_ = 0;
    std::array<int16_t, k_max_block_size> preprojected_row_indices_{};
    int preprojected_row_index_count_ = 0;
};

std::unique_ptr<spec::Drafter> make_dflash2(const spec::Settings& settings,
                                             const gpu::Facts& facts, bool use_cuda_graphs,
                                             const std::filesystem::path& model_path,
                                             const spec::SharedWeights& shared_weights,
                                             int max_ctx_tokens, Stream stream);

std::unique_ptr<spec::Drafter> make_hybrid_dflash2(const spec::Settings& settings,
                                                    const gpu::Facts& facts, bool use_cuda_graphs,
                                                    const std::filesystem::path& model_path,
                                                    const spec::SharedWeights& shared_weights,
                                                    int max_ctx_tokens, Stream stream);

}  // namespace seppia::spec::dflash2
