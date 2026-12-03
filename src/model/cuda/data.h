#pragma once

#include "core/cuda/graph.h"
#include "core/cuda/heap.h"
#include "core/cuda/memory.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/attn/attn.h"
#include "kernels/control/control.h"
#include "model/host/name_map.h"
#include "seppia/arch.h"
#include "seppia/edit.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace seppia::draft {
class Drafter;
}

namespace seppia::model {

struct PrefillRequest;
struct PrefillResult;
struct Workspace;
class VisionEncoder;

inline constexpr int k_hidden = arch::k_hidden;
inline constexpr int k_q_heads = arch::k_q_heads;
inline constexpr int k_kv_heads = arch::k_kv_heads;
inline constexpr int k_head_dim = arch::k_head_dim;
inline constexpr int k_kv_dim = k_kv_heads * k_head_dim;
inline constexpr int k_d_rel = kernels::attn::k_rel_dim;
inline constexpr int k_rel_extent = kernels::attn::k_rel_extent;
inline constexpr int k_window = kernels::attn::k_window;
inline constexpr int k_inter = arch::k_inter;
inline constexpr int k_experts = arch::k_experts;
inline constexpr int k_top_k = arch::k_top_k;
inline constexpr int k_conv_k = 4;
inline constexpr int k_block_layers = 6;
inline constexpr int k_gate_rank = 64;
inline constexpr int k_vocab_padded = arch::k_vocab_padded;
inline constexpr int k_vocab_unpadded = arch::k_vocab_unpadded;
inline constexpr int k_logits_stride = math::align_up(k_vocab_unpadded, 16);
inline constexpr int k_unembed_slice_rows = 16384;
inline constexpr int k_num_taps = 4;
inline constexpr std::array<int, 3> k_tap_visits = {5, 23, 41};
inline constexpr std::array<int, 4> k_decode_widths = {1, 2, 4, 8};
inline constexpr std::array<int, 3> k_verify_widths = {2, 4, 8};

struct Visit {
    int layer = 0;
    int pass = 0;
};

inline constexpr std::array<Visit, arch::k_visits> k_visits = [] {
    std::array<Visit, arch::k_visits> plan{};
    int v = 0;
    for (int l = 0; l < arch::k_loop_start; ++l) plan[v++] = {l, 0};
    for (int p = 0; p < arch::k_loop_passes; ++p) {
        for (int l = arch::k_loop_start; l < arch::k_loop_end; ++l) plan[v++] = {l, p};
    }
    for (int l = arch::k_loop_end; l < arch::k_layers; ++l) plan[v++] = {l, 0};
    return plan;
}();

inline constexpr std::array<int, arch::k_visits> k_ring_index = [] {
    std::array<int, arch::k_visits> out{};
    int n = 0;
    for (int v = 0; v < arch::k_visits; ++v) {
        out[v] = is_full_layer(k_visits[v].layer) ? -1 : n++;
    }
    return out;
}();

inline constexpr std::array<int, arch::k_visits> k_full_index = [] {
    std::array<int, arch::k_visits> out{};
    int n = 0;
    for (int v = 0; v < arch::k_visits; ++v) {
        out[v] = is_full_layer(k_visits[v].layer) ? n++ : -1;
    }
    return out;
}();

enum Seg : int {
    k_seg_q = 0,
    k_seg_gate = 1,
    k_seg_rel = 2,
    k_seg_sink = 3,
    k_seg_k = 4,
    k_seg_v = 5,
    k_seg_k_dyn = 6,
    k_seg_v_dyn = 7,
    k_num_segs = 8,
};

inline constexpr std::array<int, k_num_segs> k_seg_rows = {
    k_q_heads * k_head_dim,
    k_q_heads * k_head_dim,
    k_q_heads * k_d_rel,
    k_q_heads,
    k_kv_dim,
    k_kv_dim,
    k_kv_heads * k_conv_k,
    k_kv_heads * k_conv_k,
};

inline constexpr std::array<int, k_num_segs> k_seg_input = {0, 0, 0, 0, 1, 2, 1, 2};

inline constexpr std::array<int, k_num_segs + 1> k_seg_begin = [] {
    std::array<int, k_num_segs + 1> b{};
    for (int s = 0; s < k_num_segs; ++s) b[s + 1] = b[s] + k_seg_rows[s];
    return b;
}();

inline constexpr int k_proj_rows_sliding = k_seg_begin[k_seg_k_dyn];
inline constexpr int k_proj_rows_full = k_seg_begin[k_num_segs];

constexpr int num_segs(bool full) noexcept { return full ? k_num_segs : k_seg_k_dyn; }
constexpr int proj_rows(bool full) noexcept { return full ? k_proj_rows_full : k_proj_rows_sliding; }

constexpr int width_slot(int m) noexcept {
    switch (m) {
        case 1: return 0;
        case 2: return 1;
        case 4: return 2;
        case 8: return 3;
        default: return -1;
    }
}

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

    const uint16_t* qkv_gate_down = nullptr;
    const uint16_t* qkv_gate_forget = nullptr;
    const uint16_t* qkv_gate_gain = nullptr;
    const uint16_t* mlp1_gate_down = nullptr;
    const uint16_t* mlp1_gate_forget = nullptr;
    const uint16_t* mlp1_gate_gain = nullptr;

    weights::Expert experts{};
};

struct Weights {
    std::array<Layer, arch::k_layers> layers{};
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

struct State {
    int max_ctx_tokens = 0;
    int cap_ctx_tokens = 0;
    kv::Format kv_format = kv::Format::int8;
    int length = 0;

    uint16_t* k_ring = nullptr;
    uint16_t* v_ring = nullptr;
    int64_t* ring_pos = nullptr;
    float* conv_k = nullptr;
    float* conv_v = nullptr;
    float* conv_attn = nullptr;
    float* conv_mlp = nullptr;

    std::array<void*, arch::k_full_visits> k_full{};
    std::array<void*, arch::k_full_visits> v_full{};
    std::array<void*, arch::k_full_visits> aux_full{};
    uint16_t* k_sink_full = nullptr;
    uint16_t* v_sink_full = nullptr;
    uint16_t* k_win_full = nullptr;
    uint16_t* v_win_full = nullptr;

    cuda::Heap fixed_heap;
    std::array<cuda::Heap, arch::k_full_visits> k_heaps{};
    std::array<cuda::Heap, arch::k_full_visits> v_heaps{};
    std::array<cuda::Heap, arch::k_full_visits> aux_heaps{};

    uint16_t* k_sink_at(int fi) const noexcept {
        return k_sink_full ? k_sink_full + static_cast<std::size_t>(fi) * k_kv_heads *
                                               kv::k_seal_sink_tokens * k_head_dim
                           : nullptr;
    }
    uint16_t* v_sink_at(int fi) const noexcept {
        return v_sink_full ? v_sink_full + static_cast<std::size_t>(fi) * k_kv_heads *
                                               kv::k_seal_sink_tokens * k_head_dim
                           : nullptr;
    }
    uint16_t* k_win_at(int fi) const noexcept {
        return k_win_full ? k_win_full + static_cast<std::size_t>(fi) * k_kv_heads *
                                             kv::k_seal_ring_tokens * k_head_dim
                          : nullptr;
    }
    uint16_t* v_win_at(int fi) const noexcept {
        return v_win_full ? v_win_full + static_cast<std::size_t>(fi) * k_kv_heads *
                                             kv::k_seal_ring_tokens * k_head_dim
                          : nullptr;
    }
    uint16_t* k_ring_at(int ring) const noexcept {
        return k_ring + static_cast<std::size_t>(ring) * k_window * k_kv_dim;
    }
    uint16_t* v_ring_at(int ring) const noexcept {
        return v_ring + static_cast<std::size_t>(ring) * k_window * k_kv_dim;
    }
    int64_t* ring_pos_at(int ring) const noexcept {
        return ring_pos + static_cast<std::size_t>(ring) * k_window;
    }
    float* conv_k_at(int visit) const noexcept {
        return conv_k + static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_kv_dim;
    }
    float* conv_v_at(int visit) const noexcept {
        return conv_v + static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_kv_dim;
    }
    float* conv_attn_at(int visit) const noexcept {
        return conv_attn + static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_hidden;
    }
    float* conv_mlp_at(int visit) const noexcept {
        return conv_mlp + static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_hidden;
    }

    kernels::control::StatePtrs control_ptrs() const noexcept;
    kv::CacheView kv_cache_view() const noexcept;
    void map_ctx(int fitted_ctx_tokens, Stream stream);
    std::size_t checkpoint_bytes() const noexcept;
    void save_checkpoint(void* dst_dev, Stream stream) const;
    void restore_checkpoint(const void* src_dev, Stream stream);
    std::vector<ConstDeviceSpan> park_read_spans(const void* ckpt_dev, int tokens) const;
    std::vector<DeviceSpan> park_write_spans(void* ckpt_dev, int tokens);
    void compact_tree(int pos0, int m, const uint8_t* path, int path_len,
                      const kernels::control::VerifyBackup& backup,
                      const float* const hist[4], Stream stream);
};

struct BlockTables {
    std::array<const float* const*, arch::k_visits> attn_blocks_dev{};
    std::array<int, arch::k_visits> attn_nblocks{};
    std::array<const float* const*, arch::k_visits> mlp_blocks_dev{};
    std::array<int, arch::k_visits> mlp_nblocks{};
    std::array<const float* const*, arch::k_loop_passes> msg_blocks_dev{};
    const float* const* final_blocks_dev = nullptr;
};

struct VisitInputs {
    float* hid = nullptr;
    const float* base = nullptr;
    const float* write = nullptr;
};

template <class Buf>
inline VisitInputs visit_inputs(const Buf& b, int v, int l, int p) noexcept {
    if (v == 0) return {b.b0, b.b0, nullptr};
    if (l == arch::k_loop_start && p > 0) return {b.b1, b.b1, nullptr};
    float* hid = l == 6    ? b.b1
                 : l == 12 ? b.b2[static_cast<std::size_t>(p)]
                 : l == 18 ? b.e[2]
                           : b.hid;
    return {hid, b.part, b.y2};
}

inline kernels::control::Widths pack_verify_widths(std::span<const int> widths) {
    SEPPIA_CHECK(widths.size() <= 3, "model: too many verify widths");
    kernels::control::Widths w{};
    w.n = static_cast<int>(widths.size());
    for (int i = 0; i < w.n; ++i) w.w[i] = widths[static_cast<std::size_t>(i)];
    return w;
}

struct Buffers {
    int m = 0;
    bool has_history = false;
    int64_t* token = nullptr;
    float* b0 = nullptr;
    float* b1 = nullptr;
    std::array<float*, arch::k_loop_passes> b2{};
    std::array<float*, arch::k_loop_passes> e{};
    float* hid = nullptr;
    float* part = nullptr;
    float* y = nullptr;
    float* y2 = nullptr;
    uint16_t* xin = nullptr;
    float* mixf = nullptr;
    float* msgs = nullptr;
    uint16_t* xm = nullptr;
    float* mixm = nullptr;
    float* proj_sliding = nullptr;
    float* proj_full = nullptr;
    uint16_t* attn_out = nullptr;
    int32_t* idx = nullptr;
    float* wts = nullptr;
    uint16_t* act = nullptr;
    uint16_t* xf = nullptr;
    float* logits = nullptr;
    uint16_t* taps = nullptr;
    float* hist_attn = nullptr;
    float* hist_mlp = nullptr;
    float* hist_k = nullptr;
    float* hist_v = nullptr;
    BlockTables block_tables{};
};

struct TreeSpecRuntime {
    cuda::Graph verify_graph;
    cuda::Graph accept_graph;
    cuda::MappedHost record_host;
    cuda::DeviceBuffer dev_buf;
    bool verify_ready = false;
    bool accept_ready = false;
    const void* bound_prop = nullptr;

    int32_t* branch_dev() const noexcept {
        return static_cast<int32_t*>(dev_buf.data());
    }
    int32_t* argmax_dev() const noexcept {
        return static_cast<int32_t*>(dev_buf.data()) + 4;
    }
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

class Decoder {
  public:
    Decoder(const Weights& weights, const edit::Plan& edit_plan, State& state, Workspace& ws,
            const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
    ~Decoder();

    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    void decode(const Buffers& b, const int64_t* pos_dev, bool history, bool record_taps,
                Stream stream, const uint8_t* tree_mask_dev = nullptr,
                const int8_t* pos_delta_dev = nullptr, bool emit_logits = true);

    TreeSpecRuntime& tree_spec() noexcept { return tree_spec_; }

  private:
    const Weights& weights_;
    const edit::Plan& edit_;
    State& state_;
    Workspace& ws_;
    gpu::Facts facts_;
    gpu::Paths paths_;
    cuda::DeviceBuffer segments_buf_;
    const int* seg_sliding_single_ = nullptr;
    const int* seg_sliding_multi_ = nullptr;
    const int* seg_full_ = nullptr;
    TreeSpecRuntime tree_spec_{};
};

std::unique_ptr<Weights> load_weights(const std::filesystem::path& model_path,
                                      const weights::Policy& policy, Stream stream);

std::unique_ptr<State> make_state(int cap_ctx_tokens, kv::Format kv_format, Stream stream);

void reset_state(State& state, Stream stream);

PrefillResult run_prefill(const Weights& weights, const edit::Plan& edit_plan, State& state,
                          Workspace& ws, const gpu::Facts& facts, const gpu::Profile& profile,
                          VisionEncoder* vision, const PrefillRequest& req,
                          draft::Drafter* drafter, Stream stream);

}  // namespace seppia::model
