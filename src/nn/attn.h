#pragma once

#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "nn/batch.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace seppia::nn {

struct KvView {
    void* k = nullptr;
    void* v = nullptr;
    void* aux = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    std::int64_t* kpos = nullptr;
    kv::Format format = kv::Format::bf16;
    std::int64_t capacity_rows = 0;
    int window = 0;
    const std::int32_t* block_table = nullptr;
    int max_pages = 0;

    constexpr bool is_sliding() const noexcept { return window > 0; }
    constexpr bool is_sealed() const noexcept { return kv::is_sealed(format); }

    static constexpr KvView from_cache(const kv::CacheView& cache, int full_visit_idx) noexcept {
        KvView view{};
        view.k = cache.k[full_visit_idx];
        view.v = cache.v[full_visit_idx];
        view.aux = cache.aux[full_visit_idx];
        view.k_sink = cache.k_sink[full_visit_idx];
        view.v_sink = cache.v_sink[full_visit_idx];
        view.k_win = cache.k_win[full_visit_idx];
        view.v_win = cache.v_win[full_visit_idx];
        view.format = cache.format;
        view.capacity_rows = cache.capacity_tokens;
        return view;
    }
};

struct Attention {
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::attn::Shape shape{};
    int max_ctx_tokens = 0;
    int window = 0;
    bool log_scaling = false;

    kernels::attn::WorkspaceBytes workspace_bytes(int max_m, kv::Format format) const noexcept;

    void decode(Ctx& c, const kernels::attn::Decode& args) const;
    void decode(Ctx& c, const kernels::attn::Decode& args, const KvView& kv,
                std::uint32_t* counters = nullptr, std::size_t counter_bytes = 0) const;

    void prefill(Ctx& c, const kernels::attn::Prefill& args) const;
    void prefill(Ctx& c, const kernels::attn::Prefill& args, const KvView& kv) const;
};

static_assert(std::is_trivially_copyable_v<KvView>);
static_assert(std::is_trivially_copyable_v<Attention>);

enum class GqaGateLayout : std::uint8_t {
    none = 0,
    interleaved_q = 1,
    separate = 2,
};

struct GqaLayerWeights {
    weights::Dense qkv{};
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense gate{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;

    constexpr bool has_fused_qkv() const noexcept { return qkv.data != nullptr; }
};

struct GqaKvTarget {
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    void* seal_kv_stash = nullptr;
    kv::Format format = kv::Format::bf16;
    std::int64_t k_page_stride_bytes = 0;
    std::int64_t v_page_stride_bytes = 0;
    std::int64_t aux_page_stride_bytes = 0;
    std::int64_t sink_slot_stride_bytes = 0;
    std::int64_t win_slot_stride_bytes = 0;
    int max_ctx_tokens = 0;
    int mapped_ctx_tokens = 0;
};

struct GqaRopeConfig {
    float theta = 10000.0f;
    int rotary_dim = 0;
    float qk_scale_factor = 1.0f;
    RopeKind kind = RopeKind::neox;
    bool apply_rope = true;
    const std::int32_t* mrope_thw_dev = nullptr;
    std::span<const std::int64_t> slot_rope_deltas_host{};
    const std::int64_t* slot_rope_deltas_dev = nullptr;
};

struct GqaQkvProjOut {
    Tensor<Bf16> q{};
    Tensor<Bf16> k{};
    Tensor<Bf16> v{};
    const Bf16* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    bool direct_kv_stored = false;
};

enum class GqaPhase : std::uint8_t { decode, prefill };
enum class GqaTail : std::uint8_t { full, skip_last, crop_last };

struct GqaLayerArgs {
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::attn::GqaShape shape{};
    float rms_norm_eps = 1e-6f;
    GqaGateLayout gate_layout = GqaGateLayout::none;
    GqaRopeConfig rope{};
    GqaKvTarget kv{};

    Tensor<const Bf16> x_norm{};
    Tensor<Bf16> h{};
    Tensor<Bf16> o_out{};
    const float* post_norm_w = nullptr;
    Tensor<Bf16> post_norm_out{};

    GqaPhase phase = GqaPhase::decode;
    GqaTail tail = GqaTail::full;
    Q8Input q8_in = Q8Input::none;
    bool allow_direct_kv_store = true;
    bool want_post_q8 = false;

    std::int64_t pos0 = 0;
    const std::int64_t* pos_dev = nullptr;
    const std::int64_t* rope_pos_dev = nullptr;
    int kv_len = 0;
    int slot_id = 0;
    const std::int32_t* block_table = nullptr;
    int max_pages = 0;
    const kernels::SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    const kernels::TreeSpec* slot_trees_dev = nullptr;
    const kernels::TreeSpec* solo_tree_spec = nullptr;
    std::span<const PrefillSlotSlice> pf_slices{};

    bool* post_q8_ready_out = nullptr;
    int* active_rows_out = nullptr;
    bool* cropped_last_out = nullptr;
};

struct GqaSwaAttnArgs {
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    int window_tokens = 0;
    std::int64_t ring_slot_stride_bytes = 0;
    std::int64_t staged_pos0 = 0;
    const std::int64_t* staged_pos_dev = nullptr;
    int staged_kv_len = 0;
    bool use_prefill_kernel = false;
};

GqaQkvProjOut project_gqa_qkv(Ctx& c, const GqaLayerWeights& w, const GqaLayerArgs& args,
                              bool is_sliding = false);

void run_gqa_swa_attn(Ctx& c, const GqaQkvProjOut& qkv, const GqaLayerArgs& args,
                      const GqaSwaAttnArgs& swa, Tensor<Bf16> attn_out);

void finish_gqa_o_proj(Ctx& c, const GqaLayerWeights& w, const GqaLayerArgs& args,
                       Tensor<const Bf16> attn_out, bool o_q8_ready);

void run_gqa_layer(Ctx& c, const GqaLayerWeights& w, const GqaLayerArgs& args);

}  // namespace seppia::nn
