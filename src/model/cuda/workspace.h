#pragma once

#include "core/cuda/arena.h"
#include "core/cuda/check.h"
#include "core/cuda/graph.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "core/host/bump.h"
#include "core/host/check.h"
#include "core/host/layout.h"
#include "core/host/math.h"
#include "kernels/attn/attn.h"
#include "kernels/blas/blas.h"
#include "kernels/control/control.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "model/cuda/data.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::model {

inline constexpr float k_default_spec_threshold = 0.8f;

struct MappedControlBlock {
    int32_t chain_tokens[2]{};
    int32_t selected_width = 0;
    kernels::control::VerifyRecord verify_record{};
    int32_t verified_tokens[8]{};
    int32_t forced_window[8]{};
};

struct PrefillSlice {
    int max_chunk = 0;
    int kpos_rows = 0;
    void* base = nullptr;
    std::size_t bytes = 0;

    float* b0 = nullptr;
    float* b1 = nullptr;
    std::array<float*, arch::k_loop_passes> b2{};
    std::array<float*, arch::k_loop_passes> e{};
    float* hid = nullptr;
    float* part = nullptr;
    float* y = nullptr;
    float* y2 = nullptr;
    uint16_t* xin = nullptr;
    uint16_t* xf = nullptr;
    float* mixf = nullptr;
    float* msgs = nullptr;
    uint16_t* proj = nullptr;
    uint16_t* q = nullptr;
    uint16_t* rel16 = nullptr;
    uint16_t* rel = nullptr;
    uint16_t* krows = nullptr;
    uint16_t* vrows = nullptr;
    int32_t* kpos = nullptr;
    void* bounds = nullptr;
    uint16_t* g16 = nullptr;
    float* router_logits = nullptr;
    float* wts = nullptr;
    int32_t* idx = nullptr;
    uint16_t* act = nullptr;
    int64_t* ids = nullptr;
    int32_t* tokens_i32 = nullptr;
    uint16_t* taps = nullptr;
    uint16_t* wscratch = nullptr;
    void* moe_route_scratch = nullptr;
    std::size_t moe_route_bytes = 0;
    void* blas_ws = nullptr;
    std::size_t blas_ws_bytes = 0;

    uint16_t* attn_out = nullptr;
    float* mixm = nullptr;
    uint16_t* xm = nullptr;
    uint16_t* moe_sum = nullptr;
    uint16_t* wo_out = nullptr;
    uint16_t* gin = nullptr;
    uint16_t* down = nullptr;
    float* fpre = nullptr;
    float* gpre = nullptr;

    BlockTables block_tables{};
};

struct CheckpointSlice {
    void* ptr = nullptr;
    std::size_t bytes = 0;
};

struct DecodeSlice {
    void* base = nullptr;
    std::size_t bytes = 0;
    kernels::attn::Workspace attn{};
    kernels::dense::Workspace dense{};
    kernels::moe::Workspace moe{};
    kernels::head::Workspace head{};
    float* verify_probs = nullptr;
    float* verify_resid = nullptr;
};

struct Workspace {
    static constexpr std::size_t k_align = 256;
    static constexpr int k_life_prefill_end = 10;
    static constexpr int k_life_ckpt_start = 10;
    static constexpr int k_life_decode_start = 20;
    static constexpr int k_life_decode_end = 30;
    static constexpr int k_life_inf = 100;

    cuda::Arena arena;
    cuda::PinnedHost token_stage_host;
    cuda::Event token_stage_done;
    bool token_stage_busy = false;
    bool enable_spec = false;

    ~Workspace() noexcept {
        if (token_stage_busy) token_stage_done.sync_noexcept();
    }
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
    int32_t* verify_width_dev = nullptr;
    kernels::head::AcceptResult* accept_result_dev = nullptr;
    std::array<kernels::control::StepUndo, 2> undo{};
    kernels::control::VerifyBackup backup{};
    float* checkpoint_logits_dev = nullptr;
    const float** block_ptr_pool_dev = nullptr;

    std::array<Buffers, 4> decode_buffers{};
    std::array<bool, 4> width_enabled{};

    PrefillSlice prefill{};
    CheckpointSlice checkpoint{};
    DecodeSlice decode{};

    cuda::Graph greedy_accept_graph;
    bool greedy_accept_forced = false;
    bool has_greedy_accept_graph = false;

    static std::size_t count_block_ptrs_per_set() noexcept {
        std::size_t total = 0;
        for (int v = 0; v < arch::k_visits; ++v) {
            const int l = k_visits[v].layer;
            const int nb = l < 1 ? 0 : l < 7 ? 1 : l < 13 ? 2 : l < 19 ? 3 : 4;
            total += static_cast<std::size_t>(nb);
            total += static_cast<std::size_t>(nb + (l % k_block_layers == 0 ? 1 : 0));
        }
        total += arch::k_loop_passes + 4;
        return total;
    }

    static Buffers layout_decode_buffers(Bump& b, int m, bool has_history, int64_t* shared_token) {
        Buffers out{};
        out.m = m;
        out.has_history = has_history;
        out.token = shared_token;
        const std::size_t mh = static_cast<std::size_t>(m) * k_hidden;
        out.b0 = b.alloc<float>(mh);
        out.b1 = b.alloc<float>(mh);
        for (int p = 0; p < arch::k_loop_passes; ++p) {
            out.b2[p] = b.alloc<float>(mh);
            out.e[p] = b.alloc<float>(mh);
        }
        out.hid = b.alloc<float>(mh);
        out.part = b.alloc<float>(mh);
        out.y = b.alloc<float>(mh);
        out.y2 = b.alloc<float>(mh);
        out.xin = b.alloc<uint16_t>(3 * mh);
        out.mixf = b.alloc<float>(3 * mh);
        out.msgs = b.alloc<float>(4 * mh);
        out.xm = b.alloc<uint16_t>(mh);
        out.mixm = b.alloc<float>(mh);
        out.proj_sliding = b.alloc<float>(static_cast<std::size_t>(m) * k_proj_rows_sliding);
        out.proj_full = b.alloc<float>(static_cast<std::size_t>(m) * k_proj_rows_full);
        out.attn_out = b.alloc<uint16_t>(static_cast<std::size_t>(m) * k_q_heads * k_head_dim);
        out.idx = b.alloc<int32_t>(static_cast<std::size_t>(m) * k_top_k);
        out.wts = b.alloc<float>(static_cast<std::size_t>(m) * k_top_k);
        out.act = b.alloc<uint16_t>(static_cast<std::size_t>(m) * k_top_k * k_inter);
        out.xf = b.alloc<uint16_t>(mh);
        out.logits = b.alloc<float>(static_cast<std::size_t>(m) * k_logits_stride);
        out.taps = b.alloc<uint16_t>(static_cast<std::size_t>(m) * k_num_taps * k_hidden);
        if (has_history) {
            out.hist_attn = b.alloc<float>(static_cast<std::size_t>(arch::k_visits) * mh);
            out.hist_mlp = b.alloc<float>(static_cast<std::size_t>(arch::k_visits) * mh);
            out.hist_k = b.alloc<float>(static_cast<std::size_t>(arch::k_visits) * m * k_kv_dim);
            out.hist_v = b.alloc<float>(static_cast<std::size_t>(arch::k_visits) * m * k_kv_dim);
        }
        return out;
    }

    static std::size_t measure_decode_buffers(int m, bool has_history) {
        Bump b = Bump::measure();
        (void)layout_decode_buffers(b, m, has_history, nullptr);
        return b.used_bytes(k_align);
    }

    static Buffers bind_decode_buffers(void* base, std::size_t bytes, int m, bool has_history,
                                       int64_t* shared_token) {
        Bump b = Bump::over(base, bytes);
        return layout_decode_buffers(b, m, has_history, shared_token);
    }

    static PrefillSlice layout_prefill(Bump& b, int max_chunk, int kpos_rows, bool need_wscratch,
                                       bool need_taps) {
        const std::size_t c = static_cast<std::size_t>(max_chunk);
        PrefillSlice pf{};
        pf.max_chunk = max_chunk;
        pf.kpos_rows = kpos_rows;
        pf.b0 = b.alloc<float>(c * k_hidden);
        pf.b1 = b.alloc<float>(c * k_hidden);
        for (int p = 0; p < arch::k_loop_passes; ++p) {
            pf.b2[p] = b.alloc<float>(c * k_hidden);
            pf.e[p] = b.alloc<float>(c * k_hidden);
        }
        pf.hid = b.alloc<float>(c * k_hidden);
        pf.part = b.alloc<float>(c * k_hidden);
        pf.y = b.alloc<float>(c * k_hidden);
        pf.y2 = b.alloc<float>(c * k_hidden);
        pf.xin = b.alloc<uint16_t>(3 * c * k_hidden);
        pf.xf = b.alloc<uint16_t>(c * k_hidden);
        pf.mixf = b.alloc<float>(3 * c * k_hidden);
        pf.msgs = b.alloc<float>(4 * c * k_hidden);
        pf.proj = b.alloc<uint16_t>(c * k_proj_rows_full);
        pf.q = b.alloc<uint16_t>(c * k_q_heads * k_head_dim);
        pf.rel16 = b.alloc<uint16_t>(c * k_q_heads * k_d_rel);
        pf.rel = b.alloc<uint16_t>(c * k_q_heads * k_rel_extent);
        pf.krows = b.alloc<uint16_t>(static_cast<std::size_t>(kpos_rows) * k_kv_dim);
        pf.vrows = b.alloc<uint16_t>(static_cast<std::size_t>(kpos_rows) * k_kv_dim);
        pf.kpos = b.alloc<int32_t>(static_cast<std::size_t>(kpos_rows));
        pf.bounds = b.alloc<std::byte>(
            static_cast<std::size_t>(kpos_rows / kernels::attn::k_prefill_key_tile) * 16);
        pf.g16 = b.alloc<uint16_t>(c * k_gate_rank);
        pf.router_logits = b.alloc<float>(c * k_experts);
        pf.wts = b.alloc<float>(c * k_top_k);
        pf.idx = b.alloc<int32_t>(c * k_top_k);
        pf.act = b.alloc<uint16_t>(c * k_top_k * k_inter);
        pf.ids = b.alloc<int64_t>(c);
        pf.tokens_i32 = b.alloc<int32_t>(c);
        if (need_taps) pf.taps = b.alloc<uint16_t>(c * k_num_taps * k_hidden);
        const std::size_t wrows =
            std::max(static_cast<std::size_t>(k_proj_rows_full) * k_hidden,
                     static_cast<std::size_t>(k_hidden) * k_q_heads * k_head_dim);
        if (need_wscratch) {
            pf.wscratch = wrows <= c * k_q_heads * k_rel_extent ? pf.rel : b.alloc<uint16_t>(wrows);
        }
        pf.moe_route_bytes = kernels::moe::route_scratch_bytes(max_chunk);
        pf.moe_route_scratch = b.alloc<std::byte>(pf.moe_route_bytes);
        pf.blas_ws_bytes = kernels::blas::k_default_workspace_bytes;
        pf.blas_ws = b.alloc<std::byte>(pf.blas_ws_bytes);
        return pf;
    }

    static std::size_t measure_prefill(int max_chunk, bool need_wscratch, bool need_taps) {
        const int kpos_rows = math::align_up(k_window + max_chunk, kernels::attn::k_prefill_key_tile);
        Bump b = Bump::measure();
        (void)layout_prefill(b, max_chunk, kpos_rows, need_wscratch, need_taps);
        return b.used_bytes(k_align);
    }

    static PrefillSlice bind_prefill(void* base, std::size_t bytes, int max_chunk,
                                     bool need_wscratch, bool need_taps) {
        const int kpos_rows = math::align_up(k_window + max_chunk, kernels::attn::k_prefill_key_tile);
        SEPPIA_CHECK(kpos_rows / kernels::attn::k_prefill_key_tile <=
                         kernels::attn::k_prefill_max_tiles,
                     "workspace: prefill_chunk_tokens exceeds attention key-tile limit");
        Bump b = Bump::over(base, bytes);
        PrefillSlice pf = layout_prefill(b, max_chunk, kpos_rows, need_wscratch, need_taps);
        pf.base = base;
        pf.bytes = bytes;

        static_assert(k_q_heads * k_head_dim * 2 <= k_hidden * 4);
        static_assert(2 * k_hidden * 2 <= k_hidden * 4);
        static_assert(k_hidden <= k_q_heads * k_head_dim);
        static_assert(3 * 2 * k_hidden * 2 <= k_q_heads * k_rel_extent * 2);
        static_assert(k_top_k * k_hidden * 2 <= k_q_heads * k_rel_extent * 2);
        static_assert(2 * k_hidden * 4 <= k_top_k * k_inter * 2);

        const std::size_t c = static_cast<std::size_t>(max_chunk);
        pf.attn_out = reinterpret_cast<uint16_t*>(pf.mixf + 2 * c * k_hidden);
        pf.mixm = pf.mixf;
        pf.xm = reinterpret_cast<uint16_t*>(pf.mixf + c * k_hidden);
        pf.moe_sum = pf.xm + c * k_hidden;
        pf.wo_out = pf.q;
        pf.gin = pf.rel;
        pf.down = pf.rel;
        pf.fpre = reinterpret_cast<float*>(pf.act);
        pf.gpre = pf.fpre + c * k_hidden;
        return pf;
    }

    static std::size_t undo_bytes() noexcept {
        return math::align_up(
                   static_cast<std::size_t>(arch::k_visits) * kernels::control::k_conv_row_floats *
                       sizeof(float),
                   k_align) +
               2 * math::align_up(static_cast<std::size_t>(arch::k_sliding_visits) * k_kv_dim *
                                      sizeof(uint16_t),
                                  k_align) +
               math::align_up(static_cast<std::size_t>(arch::k_sliding_visits) * sizeof(int64_t),
                              k_align);
    }

    static std::size_t backup_bytes() noexcept {
        return 2 * math::align_up(static_cast<std::size_t>(arch::k_visits) * 3 * k_kv_dim *
                                      sizeof(float),
                                  k_align) +
               2 * math::align_up(static_cast<std::size_t>(arch::k_visits) * 3 * k_hidden *
                                      sizeof(float),
                                  k_align) +
               2 * math::align_up(static_cast<std::size_t>(arch::k_sliding_visits) * 8 * k_kv_dim *
                                      sizeof(uint16_t),
                                  k_align) +
               math::align_up(static_cast<std::size_t>(arch::k_sliding_visits) * 8 *
                                  sizeof(int64_t),
                              k_align);
    }

    static void fill_block_tables(std::vector<const float*>& host_pool,
                                  const float** dev_pool_base, const float* b0, const float* b1,
                                  const std::array<float*, arch::k_loop_passes>& b2,
                                  const std::array<float*, arch::k_loop_passes>& e,
                                  const float* hid, BlockTables& out) {
        auto push = [&](std::initializer_list<const float*> ptrs) -> const float* const* {
            if (ptrs.size() == 0) return nullptr;
            const std::size_t idx = host_pool.size();
            for (const float* p : ptrs) host_pool.push_back(p);
            return dev_pool_base + idx;
        };

        for (int v = 0; v < arch::k_visits; ++v) {
            const int l = k_visits[v].layer;
            const int p = k_visits[v].pass;
            const bool boundary = (l % k_block_layers == 0);
            const float* visit_hid =
                v == 0 ? b0
                : (l == arch::k_loop_start && p > 0) ? b1
                : l == 6 ? b1
                : l == 12 ? b2[static_cast<std::size_t>(p)]
                : l == 18 ? e[2]
                          : hid;

            if (l < 1) {
                out.attn_blocks_dev[v] = nullptr;
                out.attn_nblocks[v] = 0;
                out.mlp_blocks_dev[v] = boundary ? push({visit_hid}) : nullptr;
                out.mlp_nblocks[v] = boundary ? 1 : 0;
            } else if (l < 7) {
                out.attn_blocks_dev[v] = push({b0});
                out.attn_nblocks[v] = 1;
                out.mlp_blocks_dev[v] = boundary ? push({b0, visit_hid}) : out.attn_blocks_dev[v];
                out.mlp_nblocks[v] = boundary ? 2 : 1;
            } else if (l < 13) {
                out.attn_blocks_dev[v] = push({b0, b1});
                out.attn_nblocks[v] = 2;
                out.mlp_blocks_dev[v] =
                    boundary ? push({b0, b1, visit_hid}) : out.attn_blocks_dev[v];
                out.mlp_nblocks[v] = boundary ? 3 : 2;
            } else if (l < 19) {
                const float* b2p = b2[static_cast<std::size_t>(l < arch::k_loop_end ? p : 2)];
                out.attn_blocks_dev[v] = push({b0, b1, b2p});
                out.attn_nblocks[v] = 3;
                out.mlp_blocks_dev[v] =
                    boundary ? push({b0, b1, b2p, visit_hid}) : out.attn_blocks_dev[v];
                out.mlp_nblocks[v] = boundary ? 4 : 3;
            } else {
                out.attn_blocks_dev[v] = push({b0, b1, b2[2], e[2]});
                out.attn_nblocks[v] = 4;
                out.mlp_blocks_dev[v] =
                    boundary ? push({b0, b1, b2[2], e[2], visit_hid}) : out.attn_blocks_dev[v];
                out.mlp_nblocks[v] = boundary ? 5 : 4;
            }
        }
        for (int p = 0; p < arch::k_loop_passes; ++p) {
            out.msg_blocks_dev[static_cast<std::size_t>(p)] =
                push({b2[static_cast<std::size_t>(p)]});
        }
        out.final_blocks_dev = push({b0, b1, b2[2], e[2]});
    }

    static std::unique_ptr<Workspace> create(const gpu::Facts& facts, const gpu::Profile& profile,
                                             const Weights& weights, const State& state,
                                             bool enable_spec, Stream stream) {
        auto ws = std::make_unique<Workspace>();
        ws->enable_spec = enable_spec;
        ws->max_prefill_chunk = std::max(1, profile.prefill_chunk_tokens);
        const int max_m = enable_spec ? 8 : 1;

        ws->width_enabled = {true, enable_spec, enable_spec, enable_spec};

        bool any_non_bf16 = false;
        for (int l = 0; l < arch::k_layers; ++l) {
            if (weights.layers[static_cast<std::size_t>(l)].wproj.format !=
                    weights::DenseFormat::bf16 ||
                weights.layers[static_cast<std::size_t>(l)].wo.format !=
                    weights::DenseFormat::bf16) {
                any_non_bf16 = true;
                break;
            }
        }

        const auto attn_wb = kernels::attn::workspace_bytes(facts, profile.precision.paths, max_m,
                                                            state.cap_ctx_tokens, state.kv_format);
        const auto dense_wb =
            kernels::dense::workspace_bytes(facts, profile.precision.paths, max_m);
        const auto moe_wb =
            kernels::moe::workspace_bytes(facts, profile.precision.paths, max_m, 0);
        const auto head_wb = kernels::head::workspace_bytes(max_m);

        ws->attn_counter_bytes = math::align_up(attn_wb.counter_bytes, k_align);
        ws->dense_counter_bytes = math::align_up(dense_wb.counter_bytes, k_align);
        ws->moe_counter_bytes = math::align_up(moe_wb.counter_bytes, k_align);
        ws->head_counter_bytes = math::align_up(head_wb.counter_bytes, k_align);
        ws->counters_total_bytes = ws->attn_counter_bytes + ws->dense_counter_bytes +
                                   ws->moe_counter_bytes + ws->head_counter_bytes;

        const std::size_t active_sets = 1 + (enable_spec ? 4 : 1);
        const std::size_t ptr_pool_bytes = math::align_up(
            active_sets * count_block_ptrs_per_set() * sizeof(const float*), k_align);

        const std::size_t ctrl_bytes =
            math::align_up(sizeof(int64_t), k_align) +
            math::align_up(8 * sizeof(int64_t), k_align) +
            math::align_up(8 * sizeof(int32_t), k_align) +
            math::align_up(sizeof(int32_t), k_align) +
            math::align_up(sizeof(kernels::head::AcceptResult), k_align) + 2 * undo_bytes() +
            (enable_spec ? backup_bytes() : 0);

        const std::size_t ckpt_logits_bytes =
            math::align_up(static_cast<std::size_t>(k_logits_stride) * sizeof(float), k_align);

        std::array<std::size_t, 4> dec_buf_bytes{};
        for (int s = 0; s < 4; ++s) {
            if (ws->width_enabled[s]) {
                dec_buf_bytes[s] = measure_decode_buffers(k_decode_widths[s], s > 0);
            }
        }

        const std::size_t prefill_bytes =
            measure_prefill(ws->max_prefill_chunk, any_non_bf16, enable_spec);
        const std::size_t ckpt_bytes = math::align_up(state.checkpoint_bytes(), k_align);

        const std::size_t attn_s = math::align_up(attn_wb.scratch_bytes, k_align);
        const std::size_t dense_s = math::align_up(dense_wb.scratch_bytes, k_align);
        const std::size_t moe_s = math::align_up(moe_wb.scratch_bytes, k_align);
        const std::size_t head_s = math::align_up(head_wb.scratch_bytes, k_align);
        const std::size_t verify_p =
            enable_spec ? kernels::head::verify_probs_bytes(max_m, k_vocab_unpadded) : 0;
        const std::size_t verify_r =
            enable_spec ? kernels::head::verify_resid_bytes(k_vocab_unpadded) : 0;
        const std::size_t decode_scratch_bytes =
            attn_s + dense_s + moe_s + head_s + verify_p + verify_r;

        enum SlotId : int {
            k_slot_counters = 0,
            k_slot_ctrl,
            k_slot_ptrs,
            k_slot_ckpt_logits,
            k_slot_dec0,
            k_slot_dec1,
            k_slot_dec2,
            k_slot_dec3,
            k_slot_prefill,
            k_slot_ckpt,
            k_slot_decode_scratch,
            k_slot_count,
        };

        std::array<layout::Slot, k_slot_count> slots{};
        slots[k_slot_counters] = {ws->counters_total_bytes, 0, k_life_inf, k_align};
        slots[k_slot_ctrl] = {ctrl_bytes, 0, k_life_inf, k_align};
        slots[k_slot_ptrs] = {ptr_pool_bytes, 0, k_life_inf, k_align};
        slots[k_slot_ckpt_logits] = {ckpt_logits_bytes, 0, k_life_inf, k_align};
        slots[k_slot_dec0] = {dec_buf_bytes[0], 0, k_life_inf, k_align};
        slots[k_slot_dec1] = {dec_buf_bytes[1], 0, k_life_inf, k_align};
        slots[k_slot_dec2] = {dec_buf_bytes[2], 0, k_life_inf, k_align};
        slots[k_slot_dec3] = {dec_buf_bytes[3], 0, k_life_inf, k_align};
        slots[k_slot_prefill] = {prefill_bytes, 0, k_life_prefill_end, k_align};
        slots[k_slot_ckpt] = {ckpt_bytes, k_life_ckpt_start, k_life_decode_end, k_align};
        slots[k_slot_decode_scratch] = {decode_scratch_bytes, k_life_decode_start,
                                        k_life_decode_end, k_align};

        const layout::Placement placed = layout::pack_slots(slots, k_align);
        ws->arena.resize(placed);
        CUDA_CHECK(cudaMemsetAsync(ws->arena.data(), 0, ws->arena.capacity_bytes(), stream));

        auto slot_ptr = [&](int id) -> void* { return ws->arena.at(placed.offsets[id]); };

        {
            Bump b = Bump::over(slot_ptr(k_slot_counters), ws->counters_total_bytes);
            ws->counters_base = static_cast<uint32_t*>(slot_ptr(k_slot_counters));
            ws->attn_counters =
                ws->attn_counter_bytes > 0
                    ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(ws->attn_counter_bytes))
                    : nullptr;
            ws->dense_counters =
                ws->dense_counter_bytes > 0
                    ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(ws->dense_counter_bytes))
                    : nullptr;
            ws->moe_counters =
                ws->moe_counter_bytes > 0
                    ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(ws->moe_counter_bytes))
                    : nullptr;
            ws->head_counters =
                ws->head_counter_bytes > 0
                    ? reinterpret_cast<uint32_t*>(b.alloc<std::byte>(ws->head_counter_bytes))
                    : nullptr;
        }

        {
            Bump b = Bump::over(slot_ptr(k_slot_ctrl), ctrl_bytes);
            ws->pos_dev = b.alloc<int64_t>(1);
            ws->token_dev = b.alloc<int64_t>(8);
            ws->sampled_dev = b.alloc<int32_t>(8);
            ws->verify_width_dev = b.alloc<int32_t>(1);
            ws->accept_result_dev = b.alloc<kernels::head::AcceptResult>(1);
            for (int i = 0; i < 2; ++i) {
                ws->undo[i].conv = b.alloc<float>(static_cast<std::size_t>(arch::k_visits) *
                                                  kernels::control::k_conv_row_floats);
                ws->undo[i].k =
                    b.alloc<uint16_t>(static_cast<std::size_t>(arch::k_sliding_visits) * k_kv_dim);
                ws->undo[i].v =
                    b.alloc<uint16_t>(static_cast<std::size_t>(arch::k_sliding_visits) * k_kv_dim);
                ws->undo[i].pos = b.alloc<int64_t>(static_cast<std::size_t>(arch::k_sliding_visits));
            }
            if (enable_spec) {
                for (int i = 0; i < 4; ++i) {
                    ws->backup.conv[i] =
                        b.alloc<float>(static_cast<std::size_t>(arch::k_visits) * 3 *
                                       kernels::control::k_conv_cols[i]);
                }
                ws->backup.k = b.alloc<uint16_t>(static_cast<std::size_t>(arch::k_sliding_visits) *
                                                 8 * k_kv_dim);
                ws->backup.v = b.alloc<uint16_t>(static_cast<std::size_t>(arch::k_sliding_visits) *
                                                 8 * k_kv_dim);
                ws->backup.pos =
                    b.alloc<int64_t>(static_cast<std::size_t>(arch::k_sliding_visits) * 8);
            }
        }

        ws->checkpoint_logits_dev = static_cast<float*>(slot_ptr(k_slot_ckpt_logits));
        ws->block_ptr_pool_dev = static_cast<const float**>(slot_ptr(k_slot_ptrs));

        for (int s = 0; s < 4; ++s) {
            if (!ws->width_enabled[s]) continue;
            ws->decode_buffers[s] =
                bind_decode_buffers(slot_ptr(k_slot_dec0 + s), dec_buf_bytes[s], k_decode_widths[s],
                                    s > 0, ws->token_dev);
        }

        ws->prefill = bind_prefill(slot_ptr(k_slot_prefill), prefill_bytes, ws->max_prefill_chunk,
                                   any_non_bf16, enable_spec);
        ws->checkpoint = CheckpointSlice{slot_ptr(k_slot_ckpt), state.checkpoint_bytes()};

        {
            void* ds_base = slot_ptr(k_slot_decode_scratch);
            ws->decode.base = ds_base;
            ws->decode.bytes = decode_scratch_bytes;
            Bump b = Bump::over(ds_base, decode_scratch_bytes);
            ws->decode.attn.scratch = attn_s > 0 ? b.alloc<std::byte>(attn_s) : nullptr;
            ws->decode.attn.scratch_bytes = attn_s;
            ws->decode.attn.counters = ws->attn_counters;
            ws->decode.attn.counter_bytes = ws->attn_counter_bytes;

            ws->decode.dense.scratch = dense_s > 0 ? b.alloc<std::byte>(dense_s) : nullptr;
            ws->decode.dense.scratch_bytes = dense_s;
            ws->decode.dense.counters = ws->dense_counters;
            ws->decode.dense.counter_bytes = ws->dense_counter_bytes;

            ws->decode.moe.scratch = moe_s > 0 ? b.alloc<std::byte>(moe_s) : nullptr;
            ws->decode.moe.scratch_bytes = moe_s;
            ws->decode.moe.counters = ws->moe_counters;
            ws->decode.moe.counter_bytes = ws->moe_counter_bytes;

            ws->decode.head.scratch = head_s > 0 ? b.alloc<std::byte>(head_s) : nullptr;
            ws->decode.head.scratch_bytes = head_s;
            ws->decode.head.counters = ws->head_counters;
            ws->decode.head.counter_bytes = ws->head_counter_bytes;

            if (enable_spec) {
                ws->decode.verify_probs =
                    reinterpret_cast<float*>(b.alloc<std::byte>(verify_p));
                ws->decode.verify_resid =
                    reinterpret_cast<float*>(b.alloc<std::byte>(verify_r));
            }
        }

        std::vector<const float*> host_ptrs;
        host_ptrs.reserve(active_sets * count_block_ptrs_per_set());
        for (int s = 0; s < 4; ++s) {
            if (!ws->width_enabled[s]) continue;
            Buffers& db = ws->decode_buffers[s];
            fill_block_tables(host_ptrs, ws->block_ptr_pool_dev, db.b0, db.b1, db.b2, db.e, db.hid,
                              db.block_tables);
        }
        fill_block_tables(host_ptrs, ws->block_ptr_pool_dev, ws->prefill.b0, ws->prefill.b1,
                          ws->prefill.b2, ws->prefill.e, ws->prefill.hid, ws->prefill.block_tables);

        const std::size_t pool_upload_bytes = host_ptrs.size() * sizeof(const float*);
        SEPPIA_CHECK(pool_upload_bytes <= ptr_pool_bytes, "workspace: block pointer pool overflow");
        CUDA_CHECK(cudaMemcpyAsync(ws->block_ptr_pool_dev, host_ptrs.data(), pool_upload_bytes,
                                   cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);

        if (auto pin = cuda::try_pin(static_cast<std::size_t>(ws->max_prefill_chunk) *
                                     sizeof(int32_t))) {
            ws->token_stage_host = std::move(*pin);
            ws->token_stage_done = cuda::Event::create(cudaEventDisableTiming);
        }

        ws->assert_invariants();
        return ws;
    }

    void assert_invariants() const {
        SEPPIA_CHECK(!math::overlaps(prefill.base, prefill.bytes, counters_base,
                                     counters_total_bytes),
                     "workspace: prefill overlaps persistent counters");
        SEPPIA_CHECK(!math::overlaps(checkpoint.ptr, checkpoint.bytes, counters_base,
                                     counters_total_bytes),
                     "workspace: checkpoint overlaps persistent counters");
        SEPPIA_CHECK(!math::overlaps(decode.base, decode.bytes, counters_base,
                                     counters_total_bytes),
                     "workspace: decode scratch overlaps persistent counters");
        SEPPIA_CHECK(!math::overlaps(checkpoint.ptr, checkpoint.bytes, decode.base, decode.bytes),
                     "workspace: checkpoint overlaps decode scratch");
        SEPPIA_CHECK(!math::overlaps(prefill.base, prefill.bytes, checkpoint_logits_dev,
                                     static_cast<std::size_t>(k_logits_stride) * sizeof(float)),
                     "workspace: prefill overlaps checkpoint logits");
        SEPPIA_CHECK(!math::overlaps(checkpoint.ptr, checkpoint.bytes, checkpoint_logits_dev,
                                     static_cast<std::size_t>(k_logits_stride) * sizeof(float)),
                     "workspace: checkpoint overlaps checkpoint logits");
        for (int s = 0; s < 4; ++s) {
            if (!width_enabled[s]) continue;
            const std::size_t db_bytes = measure_decode_buffers(k_decode_widths[s], s > 0);
            SEPPIA_CHECK(!math::overlaps(prefill.base, prefill.bytes, decode_buffers[s].b0,
                                         db_bytes),
                         "workspace: prefill overlaps decode buffers");
            SEPPIA_CHECK(!math::overlaps(checkpoint.ptr, checkpoint.bytes, decode_buffers[s].b0,
                                         db_bytes),
                         "workspace: checkpoint overlaps decode buffers");
        }
    }

    void reset_counters(Stream stream) {
        if (counters_total_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(counters_base, 0, counters_total_bytes, stream));
        }
    }

    Buffers& buffers(int m) {
        const int slot = width_slot(m);
        SEPPIA_CHECK(slot >= 0 && width_enabled[slot], "workspace: width not enabled");
        return decode_buffers[slot];
    }

    const Buffers& buffers(int m) const {
        const int slot = width_slot(m);
        SEPPIA_CHECK(slot >= 0 && width_enabled[slot], "workspace: width not enabled");
        return decode_buffers[slot];
    }

    const PrefillSlice& borrow_prefill() const {
        assert_invariants();
        return prefill;
    }

    const CheckpointSlice& borrow_checkpoint() const {
        assert_invariants();
        return checkpoint;
    }

    const DecodeSlice& borrow_decode() const {
        assert_invariants();
        return decode;
    }
};

}  // namespace seppia::model
