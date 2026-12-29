#pragma once

#include "cuda/arena.h"
#include "core/check.h"
#include "cuda/dma.h"
#include "cuda/graph.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "kernels/attn/attn.h"
#include "kernels/blas/blas.h"
#include "kernels/control/control.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/moe.h"
#include "models/common/batch.h"
#include "models/common/graph.h"
#include "nn/dispatch.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/sampler.h"
#include "spec/verify.h"
#include "spec/round.h"
#include "models/common/step_graph.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/dspark.h"
#include "models/inkling2/kernels.h"
#include "models/inkling2/probe.h"
#include "models/inkling2/vision.h"
#include "nn/ctx.h"
#include "nn/head.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::inkling2 {

inline constexpr int k_max_checkpoint_slots = models::k_max_checkpoint_slots;

struct Layer {
    int idx = 0;
    bool full = false;
    bool loop = false;

    const float* attn_norm3 = nullptr;
    const float* mlp_norm = nullptr;

    weights::Dense wproj{};
    weights::Dense wo{};

    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* k_static = nullptr;
    const float* v_static = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    const float* attn_conv = nullptr;
    const float* mlp_conv = nullptr;
    const float* router_bias = nullptr;
    const uint16_t* router_bf16 = nullptr;
    const float* attn_query = nullptr;
    int attn_query_count = 0;
    const float* mlp_query = nullptr;

    weights::Dense qkv_gate_down{};
    weights::Dense qkv_gate_forget{};
    weights::Dense qkv_gate_gain{};
    weights::Dense mlp1_gate_down{};
    weights::Dense mlp1_gate_forget{};
    weights::Dense mlp1_gate_gain{};

    weights::Expert experts{};
    seppia::kernels::moe::ExpertLora experts_lora{};
};

struct Weights {
    ArchParams arch = ArchParams::production();
    std::vector<Layer> layers;
    weights::Dense embed{};
    const float* embed_norm = nullptr;
    const float* final_query = nullptr;
    const float* final_norm = nullptr;
    weights::Dense unembed{};
    const float* message_queries = nullptr;
    weights::Policy resolved_policy{};
    weights::Container container = weights::Container::safetensors;
    uint64_t model_hash = 0;
    cuda::Heap heap;
    cuda::MappedHost embed_host;
};

std::unique_ptr<Weights> load_weights(
    const std::filesystem::path& model_path, const weights::Policy& policy, Stream stream,
    std::span<const lora::File> loras = {},
    std::span<const std::filesystem::path> extra_weights = {}, bool verify_pack = false,
    const ModelConfig& model_cfg = ModelConfig::inkling2_mini());

struct MappedControlBlock {
    int32_t chain_tokens[2]{};
    int32_t selected_width = 0;
    seppia::kernels::control::VerifyRecord verify_record{};
    int32_t verified_tokens[8]{};
    int32_t forced_window[8]{};
};

struct BlockTables {
    std::array<const float* const*, k_max_visits> attn_blocks_dev{};
    std::array<int, k_max_visits> attn_nblocks{};
    std::array<const float* const*, k_max_visits> mlp_blocks_dev{};
    std::array<int, k_max_visits> mlp_nblocks{};
    std::array<const float* const*, k_max_loop_passes> msg_blocks_dev{};
    const float* const* final_blocks_dev = nullptr;
};

struct ResidualBlocks {
    float* b0 = nullptr;
    float* b1 = nullptr;
    std::array<float*, k_max_loop_passes> b2{};
    std::array<float*, k_max_loop_passes> e{};
    float* hid = nullptr;
};

struct VisitInputs {
    float* hid = nullptr;
    const float* base = nullptr;
    const float* write = nullptr;
};

inline ResidualBlocks alloc_residual_blocks(nn::Ctx& c, int rows,
                                            const ArchParams& arch = ArchParams::production()) {
    ResidualBlocks rb{};
    rb.b0 = c.alloc<float>(rows, arch.hidden).data;
    rb.b1 = c.alloc<float>(rows, arch.hidden).data;
    for (int p = 0; p < arch.loop_passes; ++p) {
        rb.b2[static_cast<std::size_t>(p)] = c.alloc<float>(rows, arch.hidden).data;
        rb.e[static_cast<std::size_t>(p)] = c.alloc<float>(rows, arch.hidden).data;
    }
    rb.hid = c.alloc<float>(rows, arch.hidden).data;
    return rb;
}

inline VisitInputs visit_inputs(const ArchParams& arch, const ResidualBlocks& rb, float* part,
                                float* y2, int v, int l, int p) noexcept {
    if (v == 0) return {rb.b0, rb.b0, nullptr};
    if (l == arch.loop_start && p > 0) return {rb.b1, rb.b1, nullptr};
    const int b2_layer = arch.loop_start + arch.block_layers;
    const int last_p = std::max(0, arch.loop_passes - 1);
    float* hid = l == arch.loop_start ? rb.b1
                 : l == b2_layer      ? rb.b2[static_cast<std::size_t>(p)]
                 : l == arch.loop_end ? rb.e[static_cast<std::size_t>(last_p)]
                                      : rb.hid;
    return {hid, part, y2};
}

inline seppia::kernels::control::Widths pack_verify_widths(std::span<const int> widths) {
    SEPPIA_CHECK(widths.size() <= seppia::kernels::control::k_max_verify_widths,
                 "inkling2: too many verify widths");
    seppia::kernels::control::Widths w{};
    w.n = static_cast<int>(widths.size());
    for (int i = 0; i < w.n; ++i) w.w[i] = widths[static_cast<std::size_t>(i)];
    return w;
}

struct DecodeOut {
    int m = 0;
    bool has_history = false;
    uint16_t* xf = nullptr;
    float* logits = nullptr;
    uint16_t* taps = nullptr;
    float* hist_attn = nullptr;
    float* hist_mlp = nullptr;
    float* hist_k = nullptr;
    float* hist_v = nullptr;
};

inline constexpr std::uint8_t k_step_solo_decode =
    static_cast<std::uint8_t>(models::StepKind::linear_decode);
inline constexpr std::uint8_t k_step_dflash_tree =
    static_cast<std::uint8_t>(models::StepKind::wide_verify);
inline constexpr std::uint8_t k_step_batch_solo =
    static_cast<std::uint8_t>(models::StepKind::solo_verify_only);
inline constexpr std::uint8_t k_step_batch_multi =
    static_cast<std::uint8_t>(models::StepKind::batch_verify);

inline constexpr std::uint8_t k_step_flag_history = 1u << 0;
inline constexpr std::uint8_t k_step_flag_record_taps = 1u << 1;
inline constexpr std::uint8_t k_step_flag_is_spec = 1u << 2;
inline constexpr std::uint8_t k_step_flag_copy_in_graph = 1u << 3;
inline constexpr std::uint8_t k_step_flag_pruned_ready = 1u << 4;

struct BatchStepIn {
    std::int64_t tokens[models::k_max_spec_verify_rows]{};
    std::int64_t pos = 0;
};
struct BatchStepOut {
    std::int32_t status = 0;
};
static_assert(std::is_trivially_copyable_v<BatchStepIn>);
static_assert(std::is_trivially_copyable_v<BatchStepOut>);

constexpr std::uint64_t pack_step_family_bits(int top_k, int solo_slot_id,
                                              int max_ctx_tokens) noexcept {
    return static_cast<std::uint64_t>(static_cast<std::uint16_t>(top_k)) |
           (static_cast<std::uint64_t>(static_cast<std::uint16_t>(solo_slot_id + 1)) << 16) |
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(max_ctx_tokens)) << 32);
}

constexpr int unpack_step_top_k(std::uint64_t bits) noexcept {
    return static_cast<int>(static_cast<std::uint16_t>(bits & 0xFFFFu));
}

constexpr int unpack_step_solo_slot(std::uint64_t bits) noexcept {
    return static_cast<int>(static_cast<std::uint16_t>((bits >> 16) & 0xFFFFu)) - 1;
}

struct State {
    ArchParams arch = ArchParams::production();
    cuda::Heap fixed_heap;
    models::PagedKv kv;
    models::KvSlots slots{};
    int length = 0;

    uint16_t* k_ring = nullptr;
    uint16_t* v_ring = nullptr;
    int64_t* ring_pos = nullptr;
    float* conv_k = nullptr;
    float* conv_v = nullptr;
    float* conv_attn = nullptr;
    float* conv_mlp = nullptr;

    cuda::DeviceBuffer q8_workspace;

    int fitted_spec_verify_rows = 0;
    bool batch_pool_initialized = false;

    int64_t ring_slot_stride_elems = 0;
    int64_t ring_pos_slot_stride_elems = 0;
    int64_t conv_kv_slot_stride_elems = 0;
    int64_t conv_h_slot_stride_elems = 0;
    int64_t seal_sink_slot_stride_elems = 0;
    int64_t seal_win_slot_stride_elems = 0;

    std::size_t ring_bytes() const noexcept {
        return static_cast<std::size_t>(ring_slot_stride_elems) * sizeof(uint16_t);
    }
    std::size_t pos_bytes() const noexcept {
        return static_cast<std::size_t>(ring_pos_slot_stride_elems) * sizeof(int64_t);
    }
    std::size_t conv_kv_bytes() const noexcept {
        return static_cast<std::size_t>(conv_kv_slot_stride_elems) * sizeof(float);
    }
    std::size_t conv_h_bytes() const noexcept {
        return static_cast<std::size_t>(conv_h_slot_stride_elems) * sizeof(float);
    }
    std::size_t seal_sink_bytes() const noexcept {
        return static_cast<std::size_t>(arch.full_visits) * kv.sink_slot_stride_bytes;
    }
    std::size_t seal_win_bytes() const noexcept {
        return static_cast<std::size_t>(arch.full_visits) * kv.win_slot_stride_bytes;
    }

    cuda::Arena slot_meta_arena;
    BatchStepIn* dev_batch_in = nullptr;
    BatchStepOut* dev_batch_out = nullptr;
    int64_t* dev_batch_tokens = nullptr;
    int64_t* dev_batch_pos = nullptr;
    uint16_t* dev_batch_solo_xf = nullptr;
    float* dev_batch_logits = nullptr;
    uint16_t* dev_batch_taps = nullptr;
    const float** batch_block_ptr_pool_dev = nullptr;
    const float** batch_solo_block_ptr_pool_dev = nullptr;
    BlockTables batch_tables{};
    BlockTables batch_solo_tables{};
    int batch_logits_rows = 0;
    cuda::Arena batch_scratch_arena;
    cuda::Arena batch_spec_arena;
    int batch_stash_max_rows = 0;
    void* batch_full_kv_stash = nullptr;
    void* batch_sliding_kv_stash = nullptr;
    float* batch_conv_k_stash = nullptr;
    float* batch_conv_v_stash = nullptr;
    std::vector<uint16_t*> batch_conv_attn_stash;
    std::vector<uint16_t*> batch_conv_mlp_stash;

    void* full_kv_stash_at(int fi) const noexcept {
        if (batch_full_kv_stash == nullptr || batch_stash_max_rows <= 0) return nullptr;
        return static_cast<uint16_t*>(batch_full_kv_stash) +
               static_cast<std::size_t>(fi) * static_cast<std::size_t>(batch_stash_max_rows) * 2u *
                   static_cast<std::size_t>(arch.kv_dim());
    }
    void* sliding_kv_stash_at(int ri) const noexcept {
        if (batch_sliding_kv_stash == nullptr || batch_stash_max_rows <= 0) return nullptr;
        return static_cast<uint16_t*>(batch_sliding_kv_stash) +
               static_cast<std::size_t>(ri) * static_cast<std::size_t>(batch_stash_max_rows) * 2u *
                   static_cast<std::size_t>(arch.kv_dim());
    }
    float* conv_k_stash_at(int v) const noexcept {
        if (batch_conv_k_stash == nullptr || batch_stash_max_rows <= 0) return nullptr;
        return batch_conv_k_stash +
               static_cast<std::size_t>(v) * static_cast<std::size_t>(batch_stash_max_rows) *
                   static_cast<std::size_t>(arch.kv_dim());
    }
    float* conv_v_stash_at(int v) const noexcept {
        if (batch_conv_v_stash == nullptr || batch_stash_max_rows <= 0) return nullptr;
        return batch_conv_v_stash +
               static_cast<std::size_t>(v) * static_cast<std::size_t>(batch_stash_max_rows) *
                   static_cast<std::size_t>(arch.kv_dim());
    }

    uint16_t* k_sink_at(int fi, int slot = 0) const noexcept {
        const auto idx = static_cast<std::size_t>(fi);
        return (idx < kv.k_sink_ptrs.size() && kv.k_sink_ptrs[idx] != nullptr)
                   ? static_cast<uint16_t*>(kv.k_sink_ptrs[idx]) +
                         static_cast<std::size_t>(slot) *
                             static_cast<std::size_t>(seal_sink_slot_stride_elems)
                   : nullptr;
    }
    uint16_t* v_sink_at(int fi, int slot = 0) const noexcept {
        const auto idx = static_cast<std::size_t>(fi);
        return (idx < kv.v_sink_ptrs.size() && kv.v_sink_ptrs[idx] != nullptr)
                   ? static_cast<uint16_t*>(kv.v_sink_ptrs[idx]) +
                         static_cast<std::size_t>(slot) *
                             static_cast<std::size_t>(seal_sink_slot_stride_elems)
                   : nullptr;
    }
    uint16_t* k_win_at(int fi, int slot = 0) const noexcept {
        const auto idx = static_cast<std::size_t>(fi);
        return (idx < kv.k_win_ptrs.size() && kv.k_win_ptrs[idx] != nullptr)
                   ? static_cast<uint16_t*>(kv.k_win_ptrs[idx]) +
                         static_cast<std::size_t>(slot) *
                             static_cast<std::size_t>(seal_win_slot_stride_elems)
                   : nullptr;
    }
    uint16_t* v_win_at(int fi, int slot = 0) const noexcept {
        const auto idx = static_cast<std::size_t>(fi);
        return (idx < kv.v_win_ptrs.size() && kv.v_win_ptrs[idx] != nullptr)
                   ? static_cast<uint16_t*>(kv.v_win_ptrs[idx]) +
                         static_cast<std::size_t>(slot) *
                             static_cast<std::size_t>(seal_win_slot_stride_elems)
                   : nullptr;
    }
    uint16_t* k_ring_at(int ring, int slot = 0) const noexcept {
        return k_ring + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(ring_slot_stride_elems) +
               static_cast<std::size_t>(ring) * static_cast<std::size_t>(arch.window) *
                   static_cast<std::size_t>(arch.kv_dim());
    }
    uint16_t* v_ring_at(int ring, int slot = 0) const noexcept {
        return v_ring + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(ring_slot_stride_elems) +
               static_cast<std::size_t>(ring) * static_cast<std::size_t>(arch.window) *
                   static_cast<std::size_t>(arch.kv_dim());
    }
    int64_t* ring_pos_at(int ring, int slot = 0) const noexcept {
        return ring_pos + static_cast<std::size_t>(slot) *
                              static_cast<std::size_t>(ring_pos_slot_stride_elems) +
               static_cast<std::size_t>(ring) * static_cast<std::size_t>(arch.window);
    }
    float* conv_k_at(int visit, int slot = 0) const noexcept {
        return conv_k + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(conv_kv_slot_stride_elems) +
               static_cast<std::size_t>(visit) * static_cast<std::size_t>(arch.conv_k - 1) *
                   static_cast<std::size_t>(arch.kv_dim());
    }
    float* conv_v_at(int visit, int slot = 0) const noexcept {
        return conv_v + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(conv_kv_slot_stride_elems) +
               static_cast<std::size_t>(visit) * static_cast<std::size_t>(arch.conv_k - 1) *
                   static_cast<std::size_t>(arch.kv_dim());
    }
    float* conv_attn_at(int visit, int slot = 0) const noexcept {
        return conv_attn + static_cast<std::size_t>(slot) *
                               static_cast<std::size_t>(conv_h_slot_stride_elems) +
               static_cast<std::size_t>(visit) * static_cast<std::size_t>(arch.conv_k - 1) *
                   static_cast<std::size_t>(arch.hidden);
    }
    float* conv_mlp_at(int visit, int slot = 0) const noexcept {
        return conv_mlp + static_cast<std::size_t>(slot) *
                              static_cast<std::size_t>(conv_h_slot_stride_elems) +
               static_cast<std::size_t>(visit) * static_cast<std::size_t>(arch.conv_k - 1) *
                   static_cast<std::size_t>(arch.hidden);
    }

    State();
    void init_layout();
    seppia::kernels::control::StatePtrs control_ptrs() const noexcept;
    kv::CacheView kv_cache_view() const noexcept;
    void reallocate_fixed(int total_slots, Stream stream);
    void map_ctx(int fitted_ctx_tokens, Stream stream);
    void shrink_ctx(int target_tokens, Stream stream);
    std::size_t per_slot_recurrent_bytes() const noexcept;
    void compact_tree(int pos0, int m, const uint8_t* path, int path_len,
                      const seppia::kernels::control::VerifyBackup& backup,
                      const float* const hist[4], Stream stream);
    static std::unique_ptr<State> create(int cap_ctx_tokens, kv::Format kv_format, Stream stream,
                                         const ArchParams& arch = ArchParams::production());
    void reset(Stream stream);
    void reset_slot_recurrent_state(int slot, Stream stream);
};

struct ScratchArena {
    static constexpr std::size_t k_align_bytes = 256;

    ArchParams arch = ArchParams::production();
    cuda::Arena arena;
    cuda::PinnedHost token_stage_host;
    cuda::Event token_stage_done;
    bool token_stage_busy = false;
    bool enable_spec = false;
    int max_prefill_chunk = 0;

    uint32_t* counters_base = nullptr;
    std::size_t counters_total_bytes = 0;
    uint32_t* attn_counters = nullptr;
    std::size_t attn_counter_bytes = 0;
    uint32_t* dense_counters = nullptr;
    std::size_t dense_counter_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;

    int64_t* pos_dev = nullptr;
    int64_t* token_dev = nullptr;
    int32_t* sampled_dev = nullptr;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;
    int32_t* verify_width_dev = nullptr;
    seppia::kernels::head::AcceptResult* accept_result_dev = nullptr;
    std::array<seppia::kernels::control::StepUndo, 2> undo{};
    seppia::kernels::control::VerifyBackup backup{};
    float* last_logits_dev = nullptr;
    const float** block_ptr_pool_dev = nullptr;
    uint32_t* bitmask_dev = nullptr;
    cuda::PinnedHost bitmask_host;
    int32_t* bitmask_draft_count_host = nullptr;
    int32_t* bitmask_draft_tokens_host = nullptr;
    uint32_t* bitmask_rows_host = nullptr;
    int bitmask_words = 0;
    int bitmask_stride_words = 0;

    std::array<DecodeOut, k_decode_widths.size()> decode_out{};
    std::array<BlockTables, k_decode_widths.size()> decode_tables{};
    std::array<bool, k_decode_widths.size()> width_enabled{};
    BlockTables prefill_tables{};

    void* prefill_base = nullptr;
    std::size_t prefill_bytes = 0;
    void* decode_base = nullptr;
    std::size_t decode_bytes = 0;

    cuda::Graph greedy_accept_graph;
    bool greedy_accept_forced = false;
    bool has_greedy_accept_graph = false;

    ~ScratchArena() noexcept {
        if (token_stage_busy) cuda::drain_teardown(token_stage_done);
    }

    static std::unique_ptr<ScratchArena> create(const gpu::Facts& facts, const gpu::Profile& profile,
                                                const State& state, bool enable_spec,
                                                std::size_t prefill_scratch_bytes,
                                                std::size_t decode_scratch_bytes, Stream stream);

    void reset_counters(Stream stream);
    void assert_invariants() const;

    const DecodeOut& out(int m) const;
    const BlockTables& tables(int m) const;
};

std::size_t count_block_ptrs_per_set(const ArchParams& arch = ArchParams::production()) noexcept;
void fill_block_tables(std::vector<const float*>& host_pool, const float** dev_pool_base,
                       const ResidualBlocks& rb, BlockTables& out,
                       const ArchParams& arch = ArchParams::production());

struct ChunkImageSpan {
    const PromptImage* img = nullptr;
    int local_row = 0;
    int token_count = 0;
};

struct DensePart {
    int begin;
    int end;
    int input;
};

struct PagedSlotBind {
    int slot_id = 0;
    const seppia::kernels::SlotInput* slots_dev = nullptr;
    const int64_t* token_dev = nullptr;
};

struct TreeSpecRuntime {
    cuda::Graph verify_graph;
    cuda::Graph accept_graph;
    cuda::MappedHost record_host;
    cuda::DeviceBuffer dev_buf;
    bool verify_ready = false;
    bool accept_ready = false;
    const void* bound_prop = nullptr;

    int32_t* branch_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()); }
    int32_t* argmax_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()) + 4; }
    void* record_host_ptr() noexcept { return record_host.data(); }
    void* record_dev_ptr() const noexcept { return record_host.device_ptr(); }
    void reset_graphs() noexcept {
        verify_graph.reset();
        accept_graph.reset();
        verify_ready = false;
        accept_ready = false;
        bound_prop = nullptr;
    }
};

inline constexpr int k_inkling2_max_tree_nodes = 8;

struct DFlashTreeOut {
    seppia::kernels::head::AcceptResult accept;
    seppia::kernels::TreeCommit commit;
    int32_t emitted[k_inkling2_max_tree_nodes];
};

struct DFlashTreeRuntime {
    cuda::DeviceBuffer dev_buf;
    cuda::PinnedHost host_buf;
    int32_t* argmax_dev = nullptr;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;
    DFlashTreeOut* out_dev = nullptr;
    DFlashTreeOut* out_host = nullptr;
    const seppia::kernels::TreeSpec* bound_tree_spec = nullptr;
    cuda::Event fork_event;
    cuda::Event join_event;
    bool ready = false;
    bool host_pinned = false;
    bool warmed = false;
    kv::Format warmed_kv = kv::Format::bf16;
};

struct WideVerifyRuntime {
    ArchParams arch = ArchParams::production();
    cuda::DeviceBuffer dev_buf;
    cuda::PinnedHost host_buf;
    int max_tokens = 0;
    bool initialized = false;
    bool is_sealed = false;
    BlockTables tables{};
    const float** block_ptr_pool_dev = nullptr;
    void* scratch_base = nullptr;
    std::size_t scratch_bytes = 0;
    uint16_t* xf_dev = nullptr;
    uint16_t* taps_dev = nullptr;
    uint16_t* hist_k_base = nullptr;
    uint16_t* hist_v_base = nullptr;
    uint16_t* hist_attn_base = nullptr;
    uint16_t* hist_mlp_base = nullptr;
    uint16_t* ring_k_base = nullptr;
    uint16_t* ring_v_base = nullptr;
    uint16_t* full_k_base = nullptr;
    uint16_t* full_v_base = nullptr;
    uint16_t* seal_win_k_base = nullptr;
    uint16_t* seal_win_v_base = nullptr;
    int32_t* argmax_dev = nullptr;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;
    int32_t* results_host = nullptr;

    uint16_t* hist_k(int v) const noexcept {
        return hist_k_base + static_cast<std::size_t>(v) * max_tokens *
                                 static_cast<std::size_t>(arch.kv_dim());
    }
    uint16_t* hist_v(int v) const noexcept {
        return hist_v_base + static_cast<std::size_t>(v) * max_tokens *
                                 static_cast<std::size_t>(arch.kv_dim());
    }
    uint16_t* hist_attn(int v) const noexcept {
        return hist_attn_base + static_cast<std::size_t>(v) * max_tokens *
                                    static_cast<std::size_t>(arch.hidden);
    }
    uint16_t* hist_mlp(int v) const noexcept {
        return hist_mlp_base + static_cast<std::size_t>(v) * max_tokens *
                                   static_cast<std::size_t>(arch.hidden);
    }
    uint16_t* ring_k(int ri) const noexcept {
        return ring_k_base + static_cast<std::size_t>(ri) * max_tokens *
                                 static_cast<std::size_t>(arch.kv_dim());
    }
    uint16_t* ring_v(int ri) const noexcept {
        return ring_v_base + static_cast<std::size_t>(ri) * max_tokens *
                                 static_cast<std::size_t>(arch.kv_dim());
    }
    uint16_t* full_k(int fi) const noexcept {
        return full_k_base + static_cast<std::size_t>(fi) * max_tokens *
                                 static_cast<std::size_t>(arch.kv_dim());
    }
    uint16_t* full_v(int fi) const noexcept {
        return full_v_base + static_cast<std::size_t>(fi) * max_tokens *
                                 static_cast<std::size_t>(arch.kv_dim());
    }
};

inline seppia::kernels::dense::Mix make_mix_args(int m, const float* const* blocks, int nblocks,
                                         const float* base, const float* write,
                                         const weights::edit::Visit& visit, float* partial_out,
                                         const float* queries, int q_count, const float* norm_w,
                                         void* out_bf16, float* out_f32) noexcept {
    seppia::kernels::dense::Mix p{};
    p.blocks = nblocks > 0 ? blocks : nullptr;
    p.nblocks = nblocks;
    p.base = base;
    p.write = write;
    p.visit = write != nullptr ? visit : weights::edit::Visit{};
    p.partial_out = partial_out;
    p.queries = queries;
    p.queries_count = q_count;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = out_f32;
    p.m = m;
    return p;
}

inline void hist_ptrs_for(const DecodeOut& out, const float* (&ptrs)[4]) noexcept {
    ptrs[0] = out.hist_k;
    ptrs[1] = out.hist_v;
    ptrs[2] = out.hist_attn;
    ptrs[3] = out.hist_mlp;
}

inline uint32_t* measure_counter_sentinel() noexcept {
    static uint32_t dummy = 0;
    return &dummy;
}

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() override;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const weights::edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return resolved_policy_; }
    uint64_t model_hash() const noexcept override { return model_hash_; }
    std::string_view family_name() const noexcept override { return "inkling2"; }
    std::string_view default_model_id() const noexcept override { return "inkling-2-mini"; }
    FamilyCaps family_caps() const noexcept override { return family().caps; }
    int vocab_size() const noexcept override { return arch_.vocab_unpadded; }
    int logits_row_stride() const noexcept override { return arch_.logits_stride; }
    int max_ctx_tokens() const noexcept override { return cfg_.max_ctx_tokens; }
    int cap_ctx_tokens() const noexcept { return state_ ? state_->kv.max_ctx : cfg_.cap_ctx_tokens; }
    kv::Format kv_format() const noexcept override { return state_->kv.format; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool pruned_unembed_active() const noexcept override { return pruned_head_.ready; }
    vision::GridSpec vision_grid() const noexcept override {
        return vision::GridSpec{
            .tile_px = vision_ ? vision_->tile_px() : VisionArch::production().tile_px(),
        };
    }
    std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const override;
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override;
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;
    seppia::kernels::head::pruned::Handle pruned_unembed() const noexcept;
    void bind_drafter(draft::Drafter* drafter) override;
    BatchSpec batch_spec() const noexcept override;
    std::vector<mem::Backing> working_arenas() const override {
        return arena_backings(scratch_->arena, state_->batch_scratch_arena, state_->batch_spec_arena);
    }
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages, int min_target_pages = 0) override;
    int shrink_kv_pages(int target_pages, bool release_to_driver = false) override;
    void clamp_max_ctx_tokens(int new_max_ctx_tokens, int checkpoint_tail_pages = 0) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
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

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter) override;

    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {},
                              SpecRoundSink* sink = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    bool can_sleep_to_ram() const noexcept override;
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    void clear_caches() override;
    void invalidate_graphs() override { invalidate_kv_graphs(); }
    int effective_prefill_chunk_tokens() const noexcept override {
        return scratch_ ? scratch_->max_prefill_chunk
                        : resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens,
                                                       arch_.window);
    }
    std::size_t step_graph_cache_size() const noexcept { return step_graphs_.entries.size(); }  // dead-wiring-ok: test-hook
    KvMemoryStats kv_memory_stats() const noexcept override {
        return state_ ? state_->kv.kv_memory_stats() : KvMemoryStats{};
    }

  private:
    void init_segments();
    nn::LmHead make_lm_head(const gpu::Paths* paths_override = nullptr) const noexcept;
    models::ElasticKvArgs elastic_kv_args();
    models::StepKey make_step_key(std::uint8_t step_kind, nn::HeadSamplePath head_path, int bucket_slots,
                                 int rows, std::uint8_t flags, int top_k = 0,
                                 int solo_slot_id = -1) const noexcept;
    void emit_topk_head1(nn::Ctx& c, int top_k, bool use_pruned);
    void run_topk_step1(int top_k, bool use_pruned, const seppia::kernels::head::SamplingParams& params,
                        seppia::kernels::head::SamplerRng& rng);
    void argmax_logits(const float* logits_dev, int rows, int32_t* out_dev, Stream s);
    void verify_logits(const float* logits_dev, int m, const draft::Proposal& prop,
                       const seppia::kernels::head::SamplingParams& sp, seppia::kernels::head::SamplerRng& rng,
                       const int32_t* forced_target_dev, seppia::kernels::head::AcceptResult* out_dev,
                       Stream s);

    void run_dense_prefill(nn::Ctx& c, const weights::Dense& w, const uint16_t* x_bf16, int x_slots,
                           uint16_t* y_bf16, int ldy, int m, const DensePart* parts, int nparts,
                           bool multi_wproj_scale, void* blas_ws, std::size_t blas_ws_bytes);
    bool prefill_embed_chunk(nn::Ctx& c, int t_len, const ResidualBlocks& rb,
                             const std::vector<ChunkImageSpan>& chunk_imgs,
                             std::span<const int32_t> chunk_tokens, const gpu::Paths& no_pdl_paths,
                             CancelToken cancel = {});
    void prefill_visit_attn(nn::Ctx& c, int v, int l, int p, int t_len, int pos0, int kpos_rows,
                            const Layer& layer, const ResidualBlocks& rb, const BlockTables* bt,
                            const float* part, const float* y2, float* hid, const float* base,
                            const float* write, const weights::edit::Visit& prev_mlp_edit, bool msgs,
                            bool record_taps, int& tap, uint16_t* taps, float* msgs_buf,
                            float* y, const nn::Workspace& blas_ws, const gpu::Paths& paths,
                            const gpu::Paths& no_pdl_paths, const WideVerifyRuntime* wide,
                            int slot_id = 0, const int32_t* block_table = nullptr);
    void prefill_visit_moe(nn::Ctx& c, int v, int t_len, const Layer& layer, const BlockTables* bt,
                           const float* hid, bool boundary, bool msgs, const float* msgs_buf,
                           const float* y, float* part, float* y2, const nn::Workspace& blas_ws,
                           const gpu::Paths& paths, const WideVerifyRuntime* wide, int slot_id = 0);
    bool run_chunk_pass(nn::Ctx& c, int max_chunk, int t_len, int pos0, bool record_taps,
                        const std::vector<ChunkImageSpan>& chunk_imgs,
                        std::span<const int32_t> chunk_tokens, const BlockTables* bt,
                        const WideVerifyRuntime* wide, uint16_t*& taps_io, uint16_t*& xf_io,
                        int slot_id = 0, const int32_t* block_table = nullptr,
                        CancelToken cancel = {});
    bool prefill_chunk(nn::Ctx& c, int max_chunk, int t_len, int pos0, bool record_taps,
                       const std::vector<ChunkImageSpan>& chunk_imgs,
                       std::span<const int32_t> chunk_tokens, draft::Drafter* drafter,
                       bool emit_last_logits, int slot_id = 0,
                       const int32_t* block_table = nullptr, float* logits_dst = nullptr,
                       CancelToken cancel = {});
    std::size_t measure_prefill_scratch(int max_chunk);
    void bind_single_stream(int reserved_ctx_tokens, int initial_mapped_ctx_tokens);
    void prepare_single_stream_graphs();
    void invalidate_kv_graphs();
    void allocate_batch_state();
    std::size_t measure_batch_scratch_bytes(int max_rows);

    void decode_visit_attn(nn::Ctx& c, int v, int l, int p, int m, const Layer& layer,
                           const ResidualBlocks& rb, const DecodeOut* out, const BlockTables* bt,
                           const float* part, const float* y2, float* hid, const float* base,
                           const float* write, const weights::edit::Visit& prev_mlp_edit, bool msgs,
                           bool history, bool record_taps, int& tap, const int64_t* pos_dev,
                           const uint64_t* tree_mask_dev, const int8_t* pos_delta_dev,
                           const seppia::kernels::dense::WorkspaceBytes& dense_wb, float* msgs_buf,
                           float* proj_out, float* y, const PagedSlotBind* paged_slot = nullptr);
    void decode_visit_moe(nn::Ctx& c, int v, int m, int r_rows, const Layer& layer,
                          const DecodeOut* out, const BlockTables* bt, const float* hid,
                          bool boundary, bool msgs, bool history, const uint64_t* tree_mask_dev,
                          const seppia::kernels::dense::WorkspaceBytes& dense_wb, const float* msgs_buf,
                          const float* proj_out, const float* y, float* part, float* y2,
                          int slot_id = 0);
    void decode_pass(nn::Ctx& c, int m, const DecodeOut* out, const BlockTables* bt,
                     const int64_t* pos_dev, bool history, bool record_taps,
                     const uint64_t* tree_mask_dev, const int8_t* pos_delta_dev, bool emit_logits,
                     const PagedSlotBind* paged_slot = nullptr);
    void emit_batch_head_and_commit(nn::Ctx& c, const BatchRequest& req,
                                    const models::StepKey& key, const uint16_t* xf_dev);
    void emit_batch_multi(nn::Ctx& c, const BatchRequest& req, const models::StepKey& key);
    void forward_step(nn::Ctx& c, const models::StepKey& key,
                      const BatchRequest* batch_req = nullptr,
                      const seppia::kernels::TreeSpec* tree_spec_dev = nullptr);
    models::GraphCaptureResult dispatch_step_graph(const models::StepKey& key, bool allow_graph,
                                                  bool is_spec_metric,
                                                  const BatchRequest* batch_req = nullptr,
                                                  const seppia::kernels::TreeSpec* tree_spec_dev = nullptr,
                                                  const char* fallback_note = "decode_graph_fallback");
    void run_decode(int m, const int64_t* pos_dev, bool history, bool record_taps, Stream s,
                    const uint64_t* tree_mask_dev = nullptr, const int8_t* pos_delta_dev = nullptr,
                    bool emit_logits = true);
    std::size_t measure_decode_scratch(int max_m);

    void emit_greedy_verify_branch(Stream cs, int m, const draft::Proposal& branch_prop,
                                   int32_t* argmax_dst, bool is_forced,
                                   MappedControlBlock* dev_blk);
    void prepare_spec_graphs(bool use_greedy_switch, bool use_tree_spec, bool use_device_overlap,
                             bool forced, const seppia::kernels::control::Widths& widths,
                             const draft::Proposal& fixed_prop, draft::Drafter& drafter,
                             MappedControlBlock* dev_blk, Stream s);

    void ensure_dflash_tree(Stream s);
    void verify_dflash_tree_round(const seppia::kernels::TreeSpec* tree_spec_dev, bool is_greedy,
                                  bool record_taps, const seppia::kernels::head::SamplingParams& sp,
                                  seppia::kernels::head::SamplerRng& rng, Stream s, int& acc_out,
                                  std::span<int32_t> round_tokens,
                                  std::array<uint8_t, 8>& round_path);

    bool ensure_wide_verify(Stream s);
    std::size_t measure_wide_scratch(int max_t, const WideVerifyRuntime& probe);
    void verify_wide_round(std::span<const int32_t> batch_tokens, int pos0, bool record_taps,
                           bool is_greedy, bool use_pruned_topk,
                           const seppia::kernels::head::SamplingParams& sp, seppia::kernels::head::SamplerRng& rng,
                           TokenConstraint* constraint, Stream s, int& acc_out,
                           int32_t& next_tok_out);
    void commit_wide_state(int pos0, int t_len, int commit_len, Stream s);
    int finish_linear_verify(int m, MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
                             std::span<int32_t> round_tokens, Stream s);
    int verify_logits_with_sampler(float* logits_dev, int m, int pos,
                                   std::span<const int32_t> draft_tokens,
                                   const seppia::kernels::head::SamplingParams& sp,
                                   seppia::kernels::head::SamplerRng& rng, bool has_modifiers,
                                   MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
                                   std::span<int32_t> emitted_out, Stream s);
    void verify_constrained_round(std::span<const int32_t> batch_in, int pos, int rem_ctx,
                                  const draft::Proposal& prop,
                                  const seppia::kernels::head::SamplingParams& sp,
                                  seppia::kernels::head::SamplerRng& rng, bool has_modifiers,
                                  TokenConstraint* constraint, MappedControlBlock* host_blk,
                                  MappedControlBlock* dev_blk, Stream s, int& m_out, int& acc_out,
                                  std::span<int32_t> round_tokens);
    void verify_linear_round(int rem_ctx, bool can_switch, bool greedy, bool forced,
                             bool has_modifiers, bool use_pruned_topk, int generated_tokens,
                             std::span<const int32_t> forced_tokens,
                             const seppia::kernels::control::Widths& widths, const draft::Proposal& prop,
                             const seppia::kernels::head::SamplingParams& sp,
                             const seppia::kernels::head::SamplingParams& sp_topk,
                             seppia::kernels::head::SamplerRng& rng, MappedControlBlock* host_blk,
                             MappedControlBlock* dev_blk, Stream s, int& m_out, int& acc_out,
                             std::span<int32_t> round_tokens);

    friend class Inkling2Verify;

    RuntimeConfig cfg_;
    ArchParams arch_ = ArchParams::production();
    weights::Policy resolved_policy_;
    uint64_t model_hash_ = 0;
    uint64_t edit_plan_hash_ = 0;
    cuda::OwnedStream stream_;
    cuda::OwnedStream capture_stream_;
    std::unique_ptr<Weights> weights_;
    weights::edit::Plan edit_plan_;
    std::unique_ptr<State> state_;
    std::unique_ptr<ScratchArena> scratch_;
    std::unique_ptr<VisionEncoder> vision_;
    cuda::DmaBatch park_dma_;
    draft::Drafter* drafter_ = nullptr;
    mutable models::Sampler sampler_;
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_;
    models::PrunedHead pruned_head_{};

    cuda::DeviceBuffer segments_buf_;
    const int* seg_sliding_single_ = nullptr;
    const int* seg_sliding_multi_ = nullptr;
    const int* seg_full_ = nullptr;
    TreeSpecRuntime tree_spec_{};

    cuda::MappedHost chain_host_;
    std::array<cuda::Event, 2> chain_done_;
    models::StepIo<BatchStepIn, BatchStepOut> step_io_{};
    static constexpr std::size_t k_step_graph_cache_cap = 320;
    models::StepGraphCache<std::monostate, k_step_graph_cache_cap> step_graphs_;
    cuda::Graph verify_switch_graph_;
    bool has_verify_switch_ = false;
    std::array<bool, k_decode_widths.size()> width_enabled_{true, false, false, false, false};
    std::array<bool, k_decode_widths.size()> step_has_history_{false, true, true, true, true};
    std::vector<int> verify_widths_;
    DFlashTreeRuntime dflash_tree_{};
    WideVerifyRuntime wide_{};
};

inline constexpr std::size_t k_wide_align_bytes = 256;

void layout_wide_buffers_ctx(nn::Ctx& c, int max_t, std::size_t scratch_bytes, bool is_sealed,
                             WideVerifyRuntime& w);

template <class MeasureFn, class BindFn>
bool init_wide_verify_runtime(WideVerifyRuntime& wide, int chunk_cap, bool is_sealed,
                              std::size_t vram_floor_bytes, Stream s, MeasureFn&& measure_scratch,
                              BindFn&& bind_block_tables) {
    if (wide.initialized) return wide.max_tokens > 0;
    const spec::WideVerifyPlan plan{
        .chunk_cap = chunk_cap,
        .vram_floor_bytes = vram_floor_bytes,
        .headroom_bytes = 0,
        .align_bytes = k_wide_align_bytes,
        .oom_note_detail = "inkling2: insufficient free VRAM for wide suffix verify buffers",
    };

    WideVerifyRuntime next{};
    next.arch = wide.arch;
    next.is_sealed = is_sealed;
    cuda::DeviceBuffer next_buf;
    std::size_t chosen_sc_bytes = 0;

    const int chosen = spec::init_wide_verify(
        plan, s, next_buf,
        [&](nn::Ctx& c, int cand) {
            WideVerifyRuntime probe{};
            probe.arch = wide.arch;
            probe.is_sealed = is_sealed;
            chosen_sc_bytes = measure_scratch(cand, probe);
            layout_wide_buffers_ctx(c, cand, chosen_sc_bytes, is_sealed, probe);
        },
        [&](int cand, nn::Ctx& c) {
            next = WideVerifyRuntime{};
            next.arch = wide.arch;
            next.is_sealed = is_sealed;
            next.max_tokens = cand;
            layout_wide_buffers_ctx(c, cand, chosen_sc_bytes, is_sealed, next);
            if (next.arch.is_prod()) {
                SEPPIA_CHECK(
                    static_cast<std::size_t>(reinterpret_cast<const std::byte*>(next.ring_k_base) -
                                             reinterpret_cast<const std::byte*>(next.hist_k_base)) >=
                        static_cast<std::size_t>(k_window) * k_kv_dim * sizeof(uint16_t),
                    "inkling2::ensure_wide_verify: ring_k prefix too small for ring_update");
            }
            bind_block_tables(next, s);
            const std::size_t host_bytes =
                math::align_up(static_cast<std::size_t>(cand) * sizeof(int32_t), k_wide_align_bytes);
            auto pin = cuda::try_pin(host_bytes);
            if (!pin) {
                perf::state().note("unpinned_host",
                                   "inkling2: wide verify host results fell back to pageable");
            }
            next.host_buf = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
            next.results_host = reinterpret_cast<int32_t*>(next.host_buf.data());
            next.initialized = true;
        });

    if (chosen <= 0) {
        const ArchParams keep_arch = wide.arch;
        wide = {};
        wide.arch = keep_arch;
        wide.initialized = true;
        wide.is_sealed = is_sealed;
        return false;
    }

    next.dev_buf = std::move(next_buf);
    wide = std::move(next);
    return true;
}

}  // namespace seppia::models::inkling2
