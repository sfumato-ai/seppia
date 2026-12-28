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
#include "models/common/graph.h"
#include "weights/host_table_uva.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/kv_resident.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/sampler.h"
#include "models/common/spill_moe.h"
#include "models/common/step_graph.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/kernels/ple_tree.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/probe.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "seppia/draft.h"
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
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::qwen4 {

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_kv_grow_step_tokens = 8192;
inline constexpr int k_max_checkpoint_slots = models::k_max_checkpoint_slots;
inline constexpr int k_max_total_slots = k_max_active_slots + k_max_checkpoint_slots;
inline constexpr int k_lm_head_strip_rows = 8;
inline constexpr int k_evict_tree_m = spec::DraftCostModel::k_evict_tree_rows;
inline constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;
inline constexpr int k_step_graph_cache_cap = 256;
inline constexpr int k_short_prefill_tokens = 16;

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
    int32_t prev_slot_offsets[k_max_active_slots]{};
    int32_t prev_slot_accepted[k_max_active_slots]{};
    seppia::kernels::SlotTreeCommit prev_slot_commits[k_max_active_slots]{};
    const int32_t* dev_draft_tokens = nullptr;
    const seppia::kernels::TreeSpec* dev_draft_slot_trees = nullptr;
    int32_t dev_draft_stride = 0;
    int8_t draft_src_idx[k_max_active_slots]{};
    int64_t slot_rope_deltas[k_max_active_slots]{};
};
static_assert(std::is_trivially_copyable_v<StepInDev>);

struct StepOutDev {
    kernels::SoloStepOut solo_out{};
    seppia::kernels::TreeCommit tree_commit{};
    int32_t argmax_tokens[k_max_step_rows]{};
};
static_assert(std::is_trivially_copyable_v<StepOutDev>);

class Qwen4L2SuspendGuard {
  public:
    Qwen4L2SuspendGuard(Stream main_stream, Stream aux_stream, Stream bg_stream) noexcept
        : main_aux_(main_stream, aux_stream), bg_(bg_stream, nullptr) {}

  private:
    cuda::L2PersistSuspendGuard main_aux_;
    cuda::L2PersistSuspendGuard bg_;
};

struct PrefillSlotSlice {
    int32_t slot_id = 0;
    int offset = 0;
    int tokens = 0;
    int start_pos = 0;
    const int32_t* block_table = nullptr;
};
static_assert(std::is_trivially_copyable_v<PrefillSlotSlice>);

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

inline bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > seppia::kernels::dense::k_max_batch_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && w->data != nullptr && seppia::kernels::dense::can_prepare_q8_1(*w, tokens)) {
            return true;
        }
    }
    return false;
}

inline seppia::kernels::gdn::Shape make_gdn_shape(const ModelConfig& model, std::size_t num_gdn_layers,
                                          std::size_t l2_bytes, seppia::kernels::gdn::HeadMap head_map,
                                          int active_slots = 1,
                                          bool l2_persist_enabled = true) noexcept {
    seppia::kernels::gdn::Shape shape{
        .k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model.rms_norm_eps,
        .head_map = head_map,
    };
    const std::size_t slots_u = static_cast<std::size_t>(active_slots > 1 ? active_slots : 1);
    const std::size_t per_slot_gdn_state_bytes =
        num_gdn_layers * (shape.recurrent_state_elems() + shape.conv_state_elems()) * sizeof(float);
    shape.persist_state_l2 = l2_persist_enabled && l2_bytes > 0 &&
                             slots_u * per_slot_gdn_state_bytes * 10u <= l2_bytes * 9u;
    return shape;
}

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
    seppia::kernels::gdn::HeadMap head_map = seppia::kernels::gdn::HeadMap::grouped;
};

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

struct MoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    weights::Expert experts{};
    seppia::kernels::moe::ExpertLora expert_lora{};
    seppia::kernels::moe::cache::Table cache{};
    int spill_index = -1;
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Dense shared_gate_inp{};
};

struct LayerWeights {
    int idx = 0;
    bool full_attn = false;
    bool has_ple = false;
    HcWeights hc_attn{};
    HcWeights hc_mlp{};
    GdnWeights gdn{};
    QsaWeights qsa{};
    PleWeights ple{};
    MoeWeights moe{};
};

struct Weights {
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    std::vector<cuda::PinnedHost> moe_pinned;
    std::unique_ptr<SpillMoe> spill_moe;
    models::MoeCache moe_cache;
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
    SpillMoe::PrefillGuard* active_spill_prefill = nullptr;
    int pending_spill_settle_rows = 0;
    cuda::DmaBatch park_dma;

    cuda::Arena qsa_tail_arena;
    float* qsa_k_tail[kv::k_max_full_visits]{};

    cuda::Arena gdn_arena;
    std::array<std::vector<float*>, 2> gdn_conv{};
    std::vector<float*> gdn_rec;
    float* gdn_rec_base = nullptr;
    int64_t gdn_rec_layer_stride = 0;
    l2::Persist l2_persist;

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
    int prefill_tok_ring_cap = 0;
    std::array<int32_t*, 2> host_prefill_tokens_pinned = {nullptr, nullptr};
    std::array<int32_t*, 2> host_prefill_ple_prev_pinned = {nullptr, nullptr};
    std::array<cuda::Event, 2> prefill_tok_done;
    std::array<bool, 2> prefill_tok_in_flight = {false, false};
    int prefill_tok_ring_slot = 0;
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
    seppia::kernels::head::AcceptResult* dev_accept = nullptr;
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
    draft::TreeDraftMeta* host_tree_meta_pinned = nullptr;
    std::array<seppia::kernels::TreeSpec*, 2> host_tree_spec_ring = {nullptr, nullptr};
    int32_t* host_ple_prev_ring = nullptr;
    int ple_prev_ring_slot = 0;
    int32_t* host_out_token_pinned = nullptr;
    seppia::kernels::head::AcceptResult* host_accept_pinned = nullptr;
    int32_t* host_draft_count_pinned = nullptr;
    int32_t* host_draft_tokens_pinned = nullptr;
    uint32_t* host_bitmask_pinned = nullptr;

    models::PrunedHead pruned_unembed;

    int cur_pos = 0;
    std::array<int64_t, k_max_total_slots> rope_pos_delta{};
    std::array<int32_t, k_max_step_rows> last_set_tokens{};
    int32_t solo_linear_token = 0;
    int32_t solo_linear_accepted = 0;
    SlotError solo_linear_error = SlotError::none;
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

inline void record_host_slot_page(State& st, int slot_id, int logical_page, int page_id) {
    if (slot_id < 0 || page_id < 0 || logical_page < 0 ||
        logical_page >= st.slots.max_pages_per_slot ||
        static_cast<std::size_t>(slot_id) >= st.slots.host_slot_pages.size()) {
        return;
    }
    auto& pages = st.slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(pages.size()) <= logical_page) {
        pages.resize(static_cast<std::size_t>(logical_page + 1), -1);
    }
    pages[static_cast<std::size_t>(logical_page)] = page_id;
}

inline spec::GqaCommitTarget make_gqa_commit_target(const State& st,
                                                    const ModelConfig& model) noexcept {
    return spec::GqaCommitTarget{
        .format = st.kv.format,
        .num_full_layers = st.kv.num_layers,
        .shape = {model.q_heads, model.kv_heads, model.head_dim},
        .kv_k = st.kv.k_ptrs.data(),
        .kv_v = st.kv.v_ptrs.data(),
        .kv_aux = st.kv.aux_ptrs.data(),
        .kv_k_sink = st.kv.k_sink_ptrs.data(),
        .kv_v_sink = st.kv.v_sink_ptrs.data(),
        .kv_k_win = st.kv.k_win_ptrs.data(),
        .kv_v_win = st.kv.v_win_ptrs.data(),
        .seal_kv_stash = kv::is_sealed(st.kv.format) ? st.seal_kv_stash.data() : nullptr,
        .k_page_stride_bytes = static_cast<int64_t>(st.kv.k_page_bytes),
        .v_page_stride_bytes = static_cast<int64_t>(st.kv.v_page_bytes),
        .aux_page_stride_bytes = static_cast<int64_t>(st.kv.aux_page_bytes),
        .sink_slot_stride_bytes = static_cast<int64_t>(st.kv.sink_slot_stride_bytes),
        .win_slot_stride_bytes = static_cast<int64_t>(st.kv.win_slot_stride_bytes),
    };
}

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const weights::edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "qwen4"; }
    std::string_view default_model_id() const noexcept override { return "qwen4-35b-a3b"; }
    FamilyCaps family_caps() const noexcept override { return family().caps; }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->kv.max_ctx; }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens) override;
    kv::Format kv_format() const noexcept override { return state_->kv.format; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override {
        return kv_cache_bytes(state_->kv.format, ctx_tokens, model_);
    }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool pruned_unembed_active() const noexcept override {
        return state_ != nullptr && state_->pruned_unembed.ready;
    }
    vision::GridSpec vision_grid() const noexcept override {
        return vision::GridSpec{
            .tile_px = vision_ != nullptr ? vision_->config().tile_px()
                                          : vision::Config::standard_27l().tile_px()};
    }
    std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const override;
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override;
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void recover() override;
    bool can_sleep_to_ram() const noexcept override {
        return weights_ != nullptr && weights_->heap.can_park_to_host();
    }
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;

    BatchSpec batch_spec() const noexcept override;
    std::vector<gpu::Backing> working_arenas() const override {
        return arena_backings(state_->decode_scratch, state_->prefill_scratch,
                              state_->fixed_io_arena);
    }
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages, int min_target_pages = 0) override;
    int shrink_kv_pages(int target_pages, bool release_to_driver = false) override;
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    bool slot_has_modifiers(int32_t slot_id) const noexcept override {
        return sampler_.is_initialized() && sampler_.slot_has_modifiers(slot_id);
    }
    void commit_slot_tokens(int32_t slot_id, std::span<const int32_t> tokens) override {
        if (sampler_.is_initialized()) sampler_.commit_slot_tokens(slot_id, tokens, stream_.get());
    }
    void copy_slot(SlotRef dst, SlotRef src) override;
    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override;
    void invalidate_kv_pages(std::span<const int32_t> page_ids) override;
    std::size_t host_kv_pages_bytes(std::span<const int32_t> page_ids) const override;
    void pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                            std::size_t len_bytes, std::byte* dst) const override;
    void unpack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                              std::size_t len_bytes, const std::byte* src) override;
    KvResidentStats kv_resident_stats() const noexcept override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    SlotSampleResult sample_logits_row(int32_t slot_id, const float* logits_dev,
                                       int64_t logits_stride_elems, int row_idx,
                                       const SlotSampling& sampling,
                                       const uint32_t* bitmask_host = nullptr,
                                       int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;
    BatchResult step_solo_linear_t1(const BatchRequest& req, bool use_uva_ple);
    void stage_batch_ple(const spec::BatchStepPlan& plan, std::span<const SlotInput> active_slots,
                         bool use_uva_ple, Stream stream);
    void advance_batch_slots(const BatchRequest& req, const BatchResult& result);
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
    bool supports_paged_solo_spec() const noexcept override {
        return !(state_ && state_->kv.resident.is_active());
    }

    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {},
                              SpecRoundSink* sink = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    void clear_caches() override;
    void invalidate_graphs() override { clear_all_graphs(); }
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
        return state_ ? state_->prefill_chunk_cap : 0;
    }
    std::size_t measure_prefill_scratch_bytes(int m_chunk, int hc_mode_tokens = -1) const;
    std::size_t measure_step_scratch_bytes(const models::StepKey& key) const;
    KvMemoryStats kv_memory_stats() const noexcept override {
        return state_ ? state_->kv.kv_memory_stats() : KvMemoryStats{};
    }

  private:
    friend class MtpBackend;
    friend class Qwen4Verify;

    models::StepKey make_step_key(int bucket_rows, uint8_t head_kind, models::StepKind mode,
                                  uint8_t flags, int bucket_slots = 1,
                                  uint8_t ple_active_slot = 0) const noexcept {
        return models::StepKey{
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
        };
    }
    models::ElasticKvArgs make_elastic_kv_args(std::array<Stream, 2>& aux_streams) noexcept;

    nn::Linear make_linear(const weights::Dense& w, int chunk_rows = 0,
                           bool allow_native_wide = true) const noexcept;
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

    void allocate_state(int ctx_tokens, int initial_ctx_tokens = 0);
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
                           const std::function<void()>& on_ple_consumed, const int32_t* mrope_host,
                           std::span<const PrefillImageSpan> image_spans,
                           draft::Drafter* active_drafter, bool async_solo_draft, bool paged_solo);
    void emit_attn_out(nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> in,
                       nn::Tensor<__nv_bfloat16> out, bool in_q8_ready,
                       const kernels::HcWriteSpec* hc_write,
                       const nn::QuantAct* prefill_act = nullptr, bool is_prefill = true) const;
    void shift_slot_ple_prev(int slot_id, std::span<const int32_t> tokens) noexcept;
    void stage_embed_if_host(std::span<const int32_t> tokens);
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
        const kernels::HcWriteSpec* hc_write = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_qsa_layer(
        nn::Ctx& c, const LayerWeights& lw, int full_idx, nn::Tensor<const __nv_bfloat16> x,
        bool x_q8_ready, int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
        bool is_prefill, bool sparse_qsa, const DeferredStash* deferred = nullptr, int slot_id = 0,
        const int32_t* block_table = nullptr,
        std::span<const PrefillSlotSlice> prefill_slices = {},
        const BatchStepSlots* batch_slots = nullptr,
        const kernels::HcWriteSpec* hc_write = nullptr) const;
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
                   const HcWeights* next_hc = nullptr) const;

    void forward_step(nn::Ctx& c, const models::StepKey& key,
                      const BatchRequest* batch_req = nullptr) const;
    models::GraphCaptureResult run_step_graph(const models::StepKey& key, bool allow_graph,
                                              const BatchRequest* batch_req = nullptr);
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
    void allocate_batch_state(const PoolConfig& cfg);
    void seal_step_all_layers(int m, const int32_t* block_table, cudaStream_t stream) const;
    const int32_t* slot0_block_table() const noexcept;
    bool wants_sparse_qsa(int max_kv_tokens) const noexcept;
    bool can_overlap_draft_ctx_proj(int rows) const noexcept;
    uint8_t current_step_flags(bool paged, bool sparse_qsa = false,
                               bool draft_ctx_proj = false) const noexcept;
    void set_l2_window_suspended(bool suspend) noexcept;
    void sync_pending_draft_prompt() noexcept override;

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    weights::edit::Plan edit_plan_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<vision::VitMergerEncoder> vision_;
    mutable models::Sampler sampler_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_raw_hc_ = false;
    models::StepGraphCache<std::monostate, 2 * k_step_graph_cache_cap> step_graphs_;
    spec::DraftCostModel solo_draft_cost_{};
    std::vector<int> verify_widths_;
    bool graphs_enabled_ = true;
    bool force_sparse_qsa_warmup_ = false;
};

}  // namespace seppia::models::qwen4
