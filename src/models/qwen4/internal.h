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
#include "cuda/graph_cache.h"
#include "nn/batch.h"
#include "weights/host_table_uva.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/kv_resident.h"
#include "models/common/model.h"
#include "models/common/prefill_stage.h"
#include "models/common/reclaim.h"
#include "nn/gdn.h"
#include "nn/moe.h"
#include "nn/pruned_head.h"
#include "nn/sampler.h"
#include "moe/spill.h"
#include "models/common/step.h"
#include "models/common/warm.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/kernels/ple_tree.h"
#include "models/qwen4/lora.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/probe.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/low_rank.h"
#include "seppia/spec.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"
#include "spec/gate.h"
#include "spec/pending_commits.h"
#include "spec/verify.h"
#include "vision/vit_merger.h"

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

namespace seppia::models::qwen4 {

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_kv_grow_step_tokens = 8192;
inline constexpr int k_max_total_slots = nn::k_max_active_slots + nn::k_max_checkpoint_slots;
inline constexpr int k_lm_head_strip_rows = 8;
inline constexpr int k_evict_tree_m = spec::DraftCostModel::k_evict_tree_rows;
inline constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;
inline constexpr int k_step_graph_cache_cap = 256;
inline constexpr int k_ple_prev_ring_slots = 64;
static_assert((k_ple_prev_ring_slots & (k_ple_prev_ring_slots - 1)) == 0);

struct PlePrevRing {
    PlePrevRing() = default;
    ~PlePrevRing() noexcept { teardown(); }

    PlePrevRing(const PlePrevRing&) = delete;
    PlePrevRing& operator=(const PlePrevRing&) = delete;
    PlePrevRing(PlePrevRing&&) noexcept = default;
    PlePrevRing& operator=(PlePrevRing&&) noexcept = default;

    int32_t* host_buf = nullptr;
    std::array<cuda::Event, k_ple_prev_ring_slots> done;
    std::array<bool, k_ple_prev_ring_slots> in_flight{};
    int next_slot = 0;

    void bind(int32_t* pinned_buf) {
        drain();
        host_buf = pinned_buf;
        next_slot = 0;
        for (auto& ev : done) {
            if (!ev) ev = cuda::Event::create();
        }
    }

    void upload(int32_t* dst_dev, std::span<const int32_t> src, Stream stream) {
        if (src.empty() || dst_dev == nullptr || host_buf == nullptr) return;
        SEPPIA_CHECK(src.size() <= static_cast<std::size_t>(k_max_ple_ngram),
                     "qwen4::PlePrevRing: source exceeds k_max_ple_ngram");
        const int ring = next_slot;
        next_slot = (ring + 1) & (k_ple_prev_ring_slots - 1);
        const auto idx = static_cast<std::size_t>(ring);
        if (in_flight[idx] && done[idx]) {
            cuda::sync_stage(done[idx]);
            in_flight[idx] = false;
        }
        int32_t* const host_prev = host_buf + idx * static_cast<std::size_t>(k_max_ple_ngram);
        std::copy_n(src.data(), src.size(), host_prev);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, host_prev, src.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (done[idx]) {
            done[idx].record(stream);
            in_flight[idx] = true;
        }
    }

    void drain() {
        for (std::size_t i = 0; i < done.size(); ++i) {
            if (in_flight[i] && done[i]) {
                cuda::sync_stage(done[i]);
                in_flight[i] = false;
            }
        }
    }

    void teardown() noexcept {
        for (std::size_t i = 0; i < done.size(); ++i) {
            if (in_flight[i] && done[i]) {
                cuda::drain_teardown(done[i]);
                in_flight[i] = false;
            }
        }
        host_buf = nullptr;
        next_slot = 0;
    }
};

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t ple_prev[k_max_ple_ngram]{};
    int32_t cur_gdn_bank = 0;
    int32_t active_rows = 1;
    int32_t active_slots = 1;
    seppia::kernels::TreeSpec tree_spec{};
    seppia::kernels::TreeCommit prev_tree_commit{};
    kernels::SoloStepArgs solo_args{};
    int32_t prev_slot_offsets[nn::k_max_active_slots]{};
    int32_t prev_slot_accepted[nn::k_max_active_slots]{};
    seppia::kernels::SlotTreeCommit prev_slot_commits[nn::k_max_active_slots]{};
    const int32_t* dev_draft_tokens = nullptr;
    const seppia::kernels::TreeSpec* dev_draft_slot_trees = nullptr;
    int32_t dev_draft_stride = 0;
    int8_t draft_src_idx[nn::k_max_active_slots]{};
    int64_t slot_rope_deltas[nn::k_max_active_slots]{};
    float lora_scales[k_max_dynamic_loras][k_max_step_rows]{};
};
static_assert(std::is_trivially_copyable_v<StepInDev>);

struct StepOutDev {
    kernels::SoloStepOut solo_out{};
    seppia::kernels::TreeCommit tree_commit{};
    int32_t argmax_tokens[k_max_step_rows]{};
};
static_assert(std::is_trivially_copyable_v<StepOutDev>);

using nn::PrefillSlotSlice;

struct BatchStepSlots {
    const seppia::kernels::SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    const seppia::kernels::TreeSpec* slot_trees_dev = nullptr;
    const int64_t* slot_rope_deltas_dev = nullptr;
};

struct HcPrefillCache {
    float* rs = nullptr;
    void* xq = nullptr;
    float* xs = nullptr;
    float* inj[2] = {nullptr, nullptr};
    __nv_bfloat16* xn_bf16 = nullptr;
    int inj_slot = 0;
    int m_pad = 0;
    int mode_tokens = 0;
    bool enabled = false;
    bool valid = false;
};
static_assert(std::is_trivially_copyable_v<HcPrefillCache>);

inline int eff_hc_count(const ModelConfig& m) noexcept {
    return m.hc_count > 0 ? m.hc_count : k_hc_count;
}

inline int eff_hc_lowrank(const ModelConfig& m) noexcept {
    return m.hc_lowrank > 0 ? m.hc_lowrank : k_hc_lowrank;
}

inline int eff_full_interval(const ModelConfig& m) noexcept {
    return m.full_attn_interval > 0 ? m.full_attn_interval : k_full_interval;
}

struct HcWeights {
    const float* norm = nullptr;
    weights::Dense down{};
    weights::Dense up{};
    weights::Dense inject{};
    weights::Dense down_inject{};

    bool has_merged_down_inject() const noexcept { return down_inject.data != nullptr; }
    bool has_inject() const noexcept { return down_inject.data != nullptr || inject.data != nullptr; }
};

inline constexpr int k_hc_prefill_min_tokens = 9;

struct HcPrefillPlan {
    weights::Dense down_w{};
    weights::Dense inj_w{};
    kernels::HcPrefillQuant quant_mode = kernels::HcPrefillQuant::none;
    bool fuse_inject = false;
    bool sep_inject_linear = false;
    bool supported = false;
};

HcPrefillPlan plan_hc_prefill(const HcWeights& hc, bool need_inject, int tokens, int hidden,
                              int hc_count, int hc_lowrank, const gpu::Facts& facts,
                              const gpu::Paths& paths, int mode_tokens = -1) noexcept;

inline bool hc_down_is_dp4a(const HcWeights& hc, int tokens) noexcept {
    if (tokens <= 0 || tokens > seppia::kernels::dense::k_max_batch_decode_m) return false;
    const weights::Dense& w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    return seppia::kernels::dense::can_prepare_q8_1(w, tokens);
}

inline seppia::kernels::gdn::Shape make_gdn_shape(const ModelConfig& model,
                                                  std::size_t num_gdn_layers, std::size_t l2_bytes,
                                                  seppia::kernels::gdn::HeadMap head_map,
                                                  int active_slots = 1,
                                                  bool l2_persist_enabled = true) noexcept {
    return seppia::kernels::gdn::make_shape(model.gdn_k_heads, model.gdn_v_heads,
                                            model.gdn_head_dim, model.gdn_conv_k,
                                            model.rms_norm_eps, num_gdn_layers, l2_bytes, head_map,
                                            seppia::kernels::gdn::GateAct::sigmoid, active_slots,
                                            l2_persist_enabled);
}

struct QsaWeights {
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense qkv{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    weights::Dense idx_q{};
    weights::Dense idx_k{};
    weights::Dense idx_qk{};
    const float* idx_q_norm = nullptr;
    const float* idx_k_norm = nullptr;
};

struct PleWeights {
    weights::Dense key{};
    weights::Dense value{};
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const float* conv_w = nullptr;

    bool valid() const noexcept { return key.data != nullptr && value.data != nullptr; }
};

struct LoraSet {
    struct Layer {
        std::vector<nn::LowRank> in;
        std::vector<nn::LowRank> out;
    };

    cuda::Heap heap;
    std::vector<Layer> layers;
    std::size_t count = 0;
};

struct LayerWeights {
    int idx = 0;
    bool full_attn = false;
    bool has_ple = false;
    HcWeights hc_attn{};
    HcWeights hc_mlp{};
    nn::GdnLayerWeights gdn{};
    QsaWeights qsa{};
    PleWeights ple{};
    nn::MoeLayerWeights moe{};
};

struct Weights {
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    std::vector<cuda::PinnedHost> moe_pinned;
    std::unique_ptr<moe::Spill> spill_moe;
    moe::Cache moe_cache;
    int moe_host_layers = 0;
    std::size_t moe_host_bytes = 0;

    weights::Dense embed{};
    bool embed_on_host = false;

    HcWeights hc_head{};
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;

    weights::HostTableUvaSlices ple_uva;
    kernels::PleDeviceParams ple_dev_params{};
    PleTable ple_table;
    bool has_ple_table = false;
    bool has_mtp_tensors = false;

    weights::Policy resolved_policy{};
    uint64_t hash = 0;
    LoraSet loras;
    bool exl3_lru_disabled = false;
    bool exl3_mtp_disabled = false;
};

inline seppia::kernels::gdn::HeadMap first_gdn_head_map(const Weights& w) noexcept {
    for (const LayerWeights& lw : w.layers) {
        if (!lw.full_attn) return lw.gdn.head_map;
    }
    return seppia::kernels::gdn::HeadMap::grouped;
}

struct State {
    models::PagedKv kv;
    models::KvSlots slots;
    int max_qsa_blocks = 0;
    int num_gdn = 0;
    bool has_ple = false;
    bool kv_grow_active = false;

    cuda::Arena kv_fixed_arena;
    moe::Spill::PrefillScope* active_spill_prefill = nullptr;
    int pending_spill_settle_rows = 0;
    cuda::DmaBatch park_dma;

    cuda::Arena qsa_tail_arena;
    float* qsa_k_tail[kv::k_max_full_visits]{};

    cuda::Arena gdn_arena;
    std::array<std::vector<float*>, 2> gdn_conv{};
    std::vector<float*> gdn_rec;
    float* gdn_rec_base = nullptr;
    int64_t gdn_rec_layer_stride = 0;
    cuda::L2Persist l2_persist;

    cuda::Arena ple_state_arena;
    float* ple_conv = nullptr;

    cuda::Arena gdn_stash_arena;
    int gdn_stash_max_rows = 0;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_qkv_stash{};
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_conv_in_stash{};
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_a_stash{};
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_b_stash{};
    std::array<seppia::kernels::gdn::CommitLayerArgs*, 2> dev_gdn_commit_descs{};
    __nv_bfloat16* ple_conv_in_stash = nullptr;
    std::array<__nv_bfloat16*, kv::k_max_full_visits> qsa_k_idx_stash{};
    std::array<void*, kv::k_max_full_visits> seal_kv_stash{};
    uint16_t** dev_qsa_k_idx_ptrs = nullptr;
    seppia::kernels::TreeCommit* dev_flush_tree_commit = nullptr;
    seppia::kernels::SlotInput* dev_flush_gdn_slots = nullptr;
    int32_t* dev_flush_gdn_accepted = nullptr;
    spec::PendingCommits pending_gdn{};

    bool has_solo_stash(int rows) const noexcept {
        if (rows < 1 || rows > gdn_stash_max_rows || kv.num_layers < 1 ||
            kv.num_layers > static_cast<int>(seal_kv_stash.size()) || !slots.dev_block_tables ||
            slots.max_pages_per_slot < 1 || !dev_flush_gdn_slots ||
            !host_flush_gdn_slots_pinned || !dev_flush_gdn_accepted ||
            !host_flush_gdn_accepted_pinned) {
            return false;
        }
        for (int i = 0; i < kv.num_layers; ++i) {
            if (!seal_kv_stash[static_cast<std::size_t>(i)]) return false;
        }
        return true;
    }

    int fitted_spec_verify_rows = 0;
    bool batch_pool_initialized = false;
    int64_t qsa_tail_slot_stride = 0;
    int64_t gdn_conv_slot_stride = 0;
    int64_t gdn_rec_slot_stride = 0;
    int64_t ple_conv_slot_stride = 0;

    cuda::Arena slot_meta_arena;
    cuda::PinnedHost batch_io_pinned;
    int32_t* host_batch_tokens_pinned = nullptr;
    int32_t* host_slot_ple_prev_pinned = nullptr;
    __nv_bfloat16* host_batch_embed_stage_pinned = nullptr;
    seppia::kernels::SlotInput* host_flush_gdn_slots_pinned = nullptr;
    int32_t* host_flush_gdn_accepted_pinned = nullptr;
    seppia::kernels::TreeSpec* host_batch_slot_trees_pinned = nullptr;
    seppia::kernels::TreeCommit* host_flush_tree_commit_pinned = nullptr;
    models::PinnedTokenRing prefill_tok_ring;
    cuda::Event ev_ple_prev_done;
    bool ple_prev_in_flight = false;
    int32_t* dev_slot_ple_prev = nullptr;
    int32_t* dev_batch_tokens = nullptr;
    seppia::kernels::TreeSpec* dev_batch_slot_trees = nullptr;
    __nv_bfloat16* dev_batch_embed_stage = nullptr;
    float* dev_batch_logits = nullptr;
    uint16_t* dev_batch_taps = nullptr;
    int batch_logits_rows = 0;

    std::vector<int32_t> batch_ple_row_ids;
    cuda::Arena mega_rollback_arena;
    float* mega_ple_conv_bak = nullptr;
    std::array<float*, kv::k_max_full_visits> mega_qsa_tail_bak{};
    void* mega_seal_win_bak = nullptr;

    std::vector<std::array<int32_t, k_max_ple_ngram - 1>> host_slot_ple_prev{1, {-1, -1}};

    cuda::Arena fixed_io_arena;
    cuda::DeviceBuffer q8_workspace;
    StepInDev* step_in_dev = nullptr;
    StepOutDev* step_out_dev = nullptr;
    seppia::kernels::TreeSpec* dev_tree_spec = nullptr;
    models::StepIo<StepInDev, StepOutDev> step_io;
    __nv_bfloat16* dev_embed_stage = nullptr;
    __nv_bfloat16* dev_hc_mid = nullptr;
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
    uint16_t* dev_taps = nullptr;
    void* moe_scratch = nullptr;
    std::size_t moe_scratch_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    void* router_scratch = nullptr;
    std::size_t router_scratch_bytes = 0;
    uint32_t* router_counters = nullptr;
    std::size_t router_counter_bytes = 0;
    int32_t* gdn_norm_counters = nullptr;
    std::size_t gdn_norm_counter_bytes = 0;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_scratch;
    int prefill_chunk_cap = 0;

    cuda::OwnedStream aux_stream;
    cuda::Event fork_event;
    cuda::Event join_event;
    cuda::OwnedStream draft_bg_stream;
    cuda::Event draft_fork_event;
    cuda::Event draft_join_event;
    cuda::Event ev_flush_gdn_h2d_done;
    bool flush_gdn_h2d_in_flight = false;
    cuda::Event prefill_draft_event;
    bool prefill_draft_pending = false;

    cuda::OwnedStream ple_copy_stream;
    std::array<cuda::Event, 2> ple_ready_event;
    std::array<cuda::Event, 2> ple_consumed_event;
    std::array<cuda::Event, 2> ple_host_done;
    std::array<cuda::Event, 2> tree_spec_ready_ev;
    std::array<cuda::Event, 2> tree_spec_d2h_ev;
    std::array<const void*, 2> tree_spec_shadow_src = {nullptr, nullptr};
    std::array<cuda::PinnedHost, 2> ple_host_ring;
    std::array<cuda::DeviceBuffer, 2> ple_dev_raw;
    std::array<cuda::PinnedHost, 2> ple_inv_host;
    std::array<cuda::DeviceBuffer, 2> ple_inv_dev;
    PleStagingRing ple_ring;
    int ple_device_id = 0;
    int ple_max_stage_tokens = 0;
    std::size_t ple_row_bytes = 0;
    weights::HostTablePrefetchWorker ple_prefetch{&weights::cuda_host_table_stage};

    bool has_ple_staging_ring() const noexcept {
        return static_cast<bool>(ple_host_ring[0]) && static_cast<bool>(ple_host_ring[1]) &&
               static_cast<bool>(ple_dev_raw[0]) && static_cast<bool>(ple_dev_raw[1]);
    }

    cuda::PinnedHost io_pinned;
    spec::TreeDraftMeta* host_tree_meta_pinned = nullptr;
    std::array<seppia::kernels::TreeSpec*, 2> host_tree_spec_ring = {nullptr, nullptr};
    PlePrevRing ple_prev_ring;
    int32_t* host_out_token_pinned = nullptr;
    seppia::kernels::head::Acceptance* host_accept_pinned = nullptr;
    int32_t* host_draft_count_pinned = nullptr;
    int32_t* host_draft_tokens_pinned = nullptr;
    uint32_t* host_bitmask_pinned = nullptr;

    nn::PrunedHead pruned_head;

    int cur_pos = 0;
    std::array<int64_t, k_max_total_slots> rope_pos_delta{};
    std::vector<int32_t> slot_loras = std::vector<int32_t>(k_max_total_slots, k_no_lora);
    std::array<int32_t, k_max_step_rows> last_set_tokens{};
    int32_t solo_linear_token = 0;
    int32_t solo_linear_accepted = 0;
    nn::SlotError solo_linear_error = nn::SlotError::none;
};

inline int ple_prev_count(const Weights& w) noexcept {
    return std::min(k_max_ple_ngram - 1, std::max(0, w.ple_table.params.ngram_size - 1));
}

inline void fill_ple_prev_slot0(const State& st, const Weights& w, int32_t* dst) noexcept {
    for (int i = 0; i < k_max_ple_ngram; ++i) dst[i] = -1;
    if (!st.has_ple || st.host_slot_ple_prev.empty()) return;
    const int n_prev = ple_prev_count(w);
    const auto& src = st.host_slot_ple_prev[0];
    for (int i = 0; i < n_prev; ++i) dst[i] = src[static_cast<std::size_t>(i)];
}

inline seppia::kernels::attn::GqaShape gqa_shape_of(const ModelConfig& m) noexcept {
    return {m.q_heads, m.kv_heads, m.head_dim};
}

LoraSet load_loras(const Weights& w, const RuntimeConfig& cfg, const ModelConfig& model,
                   const weights::checkpoint::Bundle& bundle, Stream stream);
std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    std::size_t vision_encode_scratch_bytes(std::span<const PromptImage> images) const override;
    std::unique_ptr<spec::Drafter> make_native_drafter(spec::Kind kind,
                                                       const spec::Settings& settings,
                                                       int max_ctx_tokens) override;
    void bind_drafter(spec::Drafter* drafter) override;
    void reset_slot(int32_t slot_id) override;
    void recover() override;
    void init_batch_pool(const mem::PoolConfig& cfg) override;
    void warm_graphs(std::span<const int> slot_buckets, std::span<const int> verify_row_buckets,
                     std::size_t vram_floor_bytes = 0) override;
    int resize_kv(const KvResizeRequest& req) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    void set_slot_lora(int32_t slot_id, int32_t lora) override;
    void copy_slot(nn::SlotRef dst, nn::SlotRef src) override;
    void update_kv_pages(const KvPageOp& op) override;
    nn::SlotSample sample_logits(const SampleRequest& req) override;
    nn::BatchOut step_batch(const nn::BatchRequest& req) override;
    nn::BatchOut step_solo_linear_t1(const nn::BatchRequest& req, bool use_uva_ple);
    void stage_batch_ple(const spec::BatchStepPlan& plan, std::span<const nn::SlotInput> active_slots,
                         bool use_uva_ple, Stream stream);
    void advance_batch_slots(const nn::BatchRequest& req, const nn::BatchOut& result);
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
    bool supports_solo_fastpath(const spec::Drafter& drafter,
                                const Sampling& sampling) const noexcept override;
    void clear_caches(bool graphs_only = false) override;

    std::size_t measure_prefill_scratch_bytes(int m_chunk, int hc_mode_tokens = -1) const;
    std::size_t measure_step_scratch_bytes(const nn::StepKey& key) const;

  private:
    friend class MtpBackend;
    friend class Qwen4Verify;

    void sync_model_info() noexcept;
    SoloTreeVerifyInput solo_tree_verify_input(const spec::Drafter& drafter,
                                               const Sampling& sampling,
                                               bool has_modifiers) const noexcept;
    nn::BatchSpec build_batch_spec() const noexcept;
    void reset_all_state();
    PrefillOut prefill_one(const PrefillRequest& req, spec::Drafter* drafter);
    void set_inputs(std::span<const int32_t> tokens, int position);
    const float* run_step(int m);

    nn::StepKey make_step_key(int bucket_rows, uint8_t head_kind, nn::StepKind mode,
                              uint8_t flags, int bucket_slots = 1,
                              uint8_t ple_active_slot = 0) const noexcept {
        return nn::StepKey{
            .bucket_rows = static_cast<uint16_t>(bucket_rows),
            .bucket_slots = static_cast<uint16_t>(bucket_slots),
            .head_kind = head_kind,
            .step_kind = static_cast<uint8_t>(mode),
            .kv_format = static_cast<uint8_t>(state_->kv.format),
            .flags = flags,
            .kv_generation = state_->kv.generation,
            .device_index = state_->ple_device_id,
            .active_lora_hash = weights_ ? weights_->hash : 0u,
            .edit_plan_hash = edit_plan_.is_active() ? 1u : 0u,
            .family_bits = static_cast<uint64_t>(ple_active_slot),
            .direct_experts = moe_tier_.direct_experts,
        };
    }
    models::ElasticKvArgs make_elastic_kv_args(std::array<Stream, 2>& aux_streams) noexcept;

    nn::Linear make_linear(const weights::Dense& w, int chunk_rows = 0,
                           bool allow_native_wide = true) const noexcept;
    void add_lora(nn::Ctx& c, const LayerWeights& lw, std::vector<nn::LowRank> LoraSet::Layer::* part,
                  nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> y,
                  std::span<const nn::LowRankRows> lora_rows) const;
    nn::LmHead make_lm_head() const noexcept;
    int prefill_chunk_cap() const noexcept;
    void run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                  nn::Tensor<const __nv_bfloat16> x,
                                  nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                  const nn::QuantAct* prefill_act = nullptr, int q8_slot = 0,
                                  bool is_prefill = true) const;
    nn::Tensor<__nv_bfloat16> run_linear_bf16_prepared(
        nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
        const nn::QuantAct* prefill_act = nullptr, int q8_slot = 0, bool is_prefill = true) const;
    const float* next_layer_norm_w(int layer_idx, int end_layer, bool fuse_head_norm,
                                   int tokens = 0) const noexcept;
    bool next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                int tokens) const noexcept;

    void allocate_state(int ctx_tokens, int initial_ctx_tokens = 0,
                        int reserved_pages_override = 0, int initial_pages_override = 0);
    void allocate_gdn_stash(int max_rows);
    void populate_gdn_commit_descs();
    void allocate_scratch();
    void clear_all_graphs() noexcept { step_graphs_.clear(stream_.get()); }
    bool can_use_pruned_unembed() const noexcept;
    void init_pruned_unembed();
    void ensure_kv_capacity(int needed_tokens);
    void stage_ple_from_slot(int slot, int slot_id, std::span<const int32_t> tokens);
    void stage_ple_rows_deduped(int slot, std::span<const int32_t> row_ids, int n_tokens,
                                Stream copy_stream);
    void stage_ple_slot0_for_step(std::span<const int32_t> tokens);
    bool allow_staged_ple_graph() const noexcept;
    void drain_ple_staging() noexcept;
    std::size_t effective_vram_bytes() const noexcept {
        return cfg_.memory_plan.vram_budget_bytes
                   ? std::min(cfg_.facts.vram_bytes, *cfg_.memory_plan.vram_budget_bytes)
                   : cfg_.facts.vram_bytes;
    }
    void submit_ple_prefetch_rows(int slot, std::vector<int32_t> row_ids);
    void submit_ple_prefetch(int slot, std::span<const int32_t> tokens,
                             std::span<const int32_t> prev_tokens);
    struct PrefillImageSpan {
        int begin = 0;
        int end = 0;
        const void* emb_dev = nullptr;
    };
    struct PrefillSlice {
        PrefillSlotSlice kv{};
        std::span<const int32_t> raw_tokens{};
        std::span<const int32_t> safe_tokens{};
        bool record_taps = false;
        bool wants_logits = false;
        float* logits_out = nullptr;
    };
    void upload_prefill_tokens_ring(std::span<const PrefillSlice> slices, bool use_safe_tokens,
                                    int32_t* dev_tokens_dst, bool upload_ple_prev,
                                    cudaStream_t stream);
    void emit_prefill_logits(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> hc_state,
                             std::span<PrefillSlice> slices) const;
    void run_prefill_chunk(std::span<PrefillSlice> slices, bool packed_slices, int total_tokens,
                           bool use_ple_async, bool ple_uva, int chunk_ple_slot,
                           FunctionRef<void()> on_ple_consumed, const int32_t* mrope_host,
                           std::span<const PrefillImageSpan> image_spans,
                           spec::Drafter* active_drafter, bool async_solo_draft, bool paged_solo);
    void emit_attn_out(nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> in,
                       nn::Tensor<__nv_bfloat16> out, bool in_q8_ready,
                       const kernels::HcWriteSpec* hc_write,
                       const nn::QuantAct* prefill_act = nullptr, bool is_prefill = true) const;
    void shift_slot_ple_prev(int slot_id, std::span<const int32_t> tokens) noexcept;
    void stage_embed_if_host(std::span<const int32_t> tokens);
    void stage_batch_host_embed(int exec_rows, Stream stream);
    void upload_slot_ple_prev_table(std::span<const int32_t> slot_ids, Stream stream);
    ReclaimTargets make_reclaim_targets(bool include_prefill_scratch = false) noexcept;
    void wait_step_in_consumed() noexcept;

    HcPrefillCache init_hc_prefill_cache(nn::Ctx& c, int tokens, int mode_tokens = -1) const;
    void emit_hc_read_prefill(nn::Ctx& c, kernels::HcReadPrefillArgs ra,
                              HcPrefillCache& hc_cache, const HcWeights* next_hc,
                              bool need_next_inject, bool flip_inj_slot,
                              float* explicit_inj_out = nullptr) const;
    const HcWeights* next_layer_hc(int layer_idx, int end_layer) const noexcept;

    nn::Tensor<__nv_bfloat16> run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                         nn::Tensor<const __nv_bfloat16> hc_state,
                                         nn::Tensor<const __nv_bfloat16> pre_normed,
                                         float* inject_out, bool xn_q8_ready, bool emit_x_q8,
                                         uint16_t* taps, int num_taps, int tap_slot,
                                         bool& x_q8_ready, HcPrefillCache* hc_cache = nullptr,
                                         bool is_prefill = true) const;

    struct DeferredStash {
        bool use_banks = false;
        bool solo_stash = false;
        __nv_bfloat16* ple_conv_in = nullptr;
        __nv_bfloat16* const* qsa_k_idx = nullptr;
        const seppia::kernels::TreeSpec* tree_spec = nullptr;
    };

    void run_ple_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<__nv_bfloat16> hc_state,
                       int tokens, const DeferredStash* deferred, const int32_t* ple_tokens_dev,
                       int slot_id = 0, std::span<const PrefillSlotSlice> prefill_slices = {},
                       const BatchStepSlots* batch_slots = nullptr, bool is_prefill = true) const;
    nn::Tensor<__nv_bfloat16> run_gdn_layer(
        nn::Ctx& c, const LayerWeights& lw, int gdn_idx, nn::Tensor<const __nv_bfloat16> x,
        bool x_q8_ready, bool is_prefill, const DeferredStash* deferred, int slot_id = 0,
        std::span<const PrefillSlotSlice> prefill_slices = {},
        const BatchStepSlots* batch_slots = nullptr,
        const kernels::HcWriteSpec* hc_write = nullptr,
        std::span<const nn::LowRankRows> lora_rows = {}) const;
    nn::Tensor<__nv_bfloat16> run_qsa_layer(
        nn::Ctx& c, const LayerWeights& lw, int full_idx, nn::Tensor<const __nv_bfloat16> x,
        bool x_q8_ready, int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
        bool is_prefill, bool sparse_qsa, const DeferredStash* deferred = nullptr, int slot_id = 0,
        const int32_t* block_table = nullptr,
        std::span<const PrefillSlotSlice> prefill_slices = {},
        const BatchStepSlots* batch_slots = nullptr,
        const kernels::HcWriteSpec* hc_write = nullptr,
        std::span<const nn::LowRankRows> lora_rows = {}) const;
    void run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                             bool x_q8_ready, nn::Tensor<__nv_bfloat16> hc_state,
                             const float* inject_w, const float* next_norm_w,
                             nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                             bool& next_hc_q8_ready, bool is_prefill,
                             const float* cvec_dir = nullptr, bool mask_inactive_rows = false,
                             HcPrefillCache* hc_cache = nullptr,
                             const HcWeights* next_hc = nullptr) const;
    void run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                   nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid, bool& hc_q8_valid,
                   const float* next_norm_w, bool want_next_hc_q8, int pos0,
                   const int64_t* pos_dev, const int32_t* mrope_thw, bool is_prefill,
                   bool sparse_qsa, const DeferredStash* deferred, uint16_t* taps_out,
                   const int32_t* ple_tokens_dev = nullptr, int slot_id = 0,
                   const int32_t* block_table = nullptr,
                   std::span<const PrefillSlotSlice> prefill_slices = {},
                   const BatchStepSlots* batch_slots = nullptr,
                   HcPrefillCache* hc_cache = nullptr,
                   const HcWeights* next_hc = nullptr,
                   std::span<const nn::LowRankRows> lora_rows = {}) const;

    void forward_step(nn::Ctx& c, const nn::StepKey& key,
                      const nn::BatchRequest* batch_req = nullptr) const;
    void warm_step_graphs(std::span<const int> slot_buckets,
                          std::span<const int> verify_row_buckets, std::size_t vram_floor_bytes);
    cuda::GraphOutcome run_step_graph(nn::StepKey key, bool allow_graph,
                                      const nn::BatchRequest* batch_req = nullptr,
                                      int solo_slot = 0);
    void flush_pending_gdn_if_needed(Stream stream = nullptr);
    void commit_solo_non_gdn_deferred(int keep_tokens, int round_pos, bool compact_tree,
                                      bool need_dflash_taps, Stream s);
    void ensure_mega_rollback_arena();
    void snapshot_mega_rollback_state(int round_pos, int tree_m, Stream s);
    void rollback_mega_truncated_state(const seppia::kernels::TreeCommit& keep_commit, int keep_tokens,
                                       int raw_tokens, int round_pos, Stream s);
    std::size_t measure_decode_scratch_bytes(int max_batch_rows) const;
    std::size_t measure_slot_state_bytes() const noexcept;
    std::size_t measure_spec_verify_row_bytes() const noexcept;
    std::size_t kv_page_bytes_total() const noexcept;
    void allocate_batch_state(const mem::PoolConfig& cfg);
    void seal_step_all_layers(int m, const int32_t* block_table, cudaStream_t stream) const;
    const int32_t* slot0_block_table() const noexcept;
    bool wants_sparse_qsa(int max_kv_tokens) const noexcept;
    bool can_overlap_draft_ctx_proj(int rows) const noexcept;
    uint8_t current_step_flags(bool paged, bool sparse_qsa = false,
                               bool draft_ctx_proj = false) const noexcept;
    void set_l2_window_suspended(bool suspend) noexcept;
    void sync_pending_draft_prompt() noexcept;

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    weights::edit::Plan edit_plan_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<vision::VitMergerEncoder> vision_;
    mutable nn::SlotSampler sampler_;
    spec::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_raw_hc_ = false;
    models::MoeTier moe_tier_{};
    cuda::GraphCache<nn::StepKey> step_graphs_{4 * k_step_graph_cache_cap};
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_{};
    std::vector<int> verify_widths_;
    bool graphs_enabled_ = true;
    bool force_sparse_qsa_warmup_ = false;
};

}  // namespace seppia::models::qwen4
