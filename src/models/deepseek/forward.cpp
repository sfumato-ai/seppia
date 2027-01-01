#include "nn/dispatch.h"
#include "models/common/step.h"
#include "models/deepseek/internal.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
#include "models/deepseek/engram.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mla.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace seppia::models::deepseek {
namespace {

int count_kv_sources(const Schedule& sched, int num_layers) noexcept {
    int count = 0;
    for (int l = 0; l < num_layers; ++l) {
        if (sched.is_kv_source(l)) ++count;
    }
    return count;
}

int find_engram_stage_index(const Schedule& sched, int layer_id) noexcept {
    for (std::size_t i = 0; i < sched.engram_layer_ids.size(); ++i) {
        if (sched.engram_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
}

bool edit_active_after_layer(const weights::edit::Plan& plan, int after_layer) noexcept {
    const std::size_t start = static_cast<std::size_t>(std::max(0, after_layer + 1));
    for (std::size_t i = start; i < plan.attn.size(); ++i) {
        if (plan.attn[i].has_steer()) return true;
    }
    for (std::size_t i = start; i < plan.mlp.size(); ++i) {
        if (plan.mlp[i].has_steer()) return true;
    }
    return false;
}

seppia::kernels::attn::mla::RopeSpec layer_rope_spec(const ModelConfig& cfg, int layer_id) noexcept {
    seppia::kernels::attn::mla::RopeSpec r{};
    r.rotary_dim = cfg.rotary_dim > 0 ? cfg.rotary_dim : k_rope_dim;
    if (layer_id < 2) {
        r.theta = cfg.rope_theta > 0.0f ? cfg.rope_theta : k_rope_theta_local;
        r.scale = 1.0f;
        r.yarn_attn_scale = 1.0f;
        r.yarn_beta_fast = cfg.yarn_beta_fast;
        r.yarn_beta_slow = cfg.yarn_beta_slow;
        r.orig_max_pos = 0;
    } else {
        r.theta = cfg.yarn_rope_theta > 0.0f ? cfg.yarn_rope_theta : k_rope_theta_yarn;
        r.scale = cfg.yarn_factor > 0.0f ? cfg.yarn_factor : k_yarn_factor;
        r.yarn_attn_scale = cfg.yarn_mscale > 0.0f ? cfg.yarn_mscale : k_yarn_mscale;
        r.yarn_beta_fast = cfg.yarn_beta_fast > 0.0f ? cfg.yarn_beta_fast : k_yarn_beta_fast;
        r.yarn_beta_slow = cfg.yarn_beta_slow > 0.0f ? cfg.yarn_beta_slow : k_yarn_beta_slow;
        r.orig_max_pos = cfg.orig_max_pos > 0 ? cfg.orig_max_pos : k_orig_max_pos;
    }
    return r;
}

std::optional<cuda::StreamFork> fork_side_mhc(
    nn::Ctx& c, RuntimeState* state, const void* x_bf16, int tokens, const weights::Dense& hc_fn,
    const float* hc_scale, const float* hc_bias, float* pre_out, float* post_out, float* comb_out,
    const seppia::kernels::norm::mhc::Params& params) {
    if (c.is_measuring()) return std::nullopt;
    std::optional<cuda::StreamFork> fork;
    Stream exec_stream = c.stream;
    if (state != nullptr && state->side_stream && state->side_stream.get() != c.stream &&
        state->fork_ev && state->join_ev) {
        fork.emplace(c.stream, state->side_stream.get(), state->fork_ev, state->join_ev);
        exec_stream = fork->stream();
    }
    seppia::kernels::norm::mhc::compute_mixes(x_bf16, tokens, hc_fn.data, hc_scale, hc_bias,
                                              pre_out, post_out, comb_out, params, exec_stream);
    if (fork) fork->mark_done();
    return fork;
}

void accumulate_expert_freq(std::vector<int64_t>* freq_out, const int32_t* host_idx, int tokens,
                            int top_k, int experts, int chunk_offset, int total_prompt) {
    if (freq_out == nullptr) return;
    if (static_cast<int>(freq_out->size()) < experts) {
        freq_out->assign(static_cast<std::size_t>(experts), 0);
    }
    const int recency_cut = std::max(0, total_prompt - 32);
    const int64_t boost = static_cast<int64_t>(std::max(1, total_prompt)) * 6;
    for (int t = 0; t < tokens; ++t) {
        const int64_t w = (total_prompt > 0 && (chunk_offset + t) >= recency_cut) ? (1 + boost) : 1;
        for (int k = 0; k < top_k; ++k) {
            const int32_t eid = host_idx[static_cast<std::size_t>(t) * top_k + k];
            if (eid >= 0 && eid < experts) (*freq_out)[static_cast<std::size_t>(eid)] += w;
        }
    }
}

void run_router_proj(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const void* router_w_ptr,
                     int experts, int hidden, float* logits_out, const gpu::Facts& facts,
                     const gpu::Paths& paths) {
    const int tokens = x.rows;
    const weights::Dense router_w{.data = router_w_ptr,
                                  .rows = experts,
                                  .cols = hidden,
                                  .format = weights::QuantFormat::bf16};
    if (tokens >= 1 && seppia::kernels::dense::supports_gemv(router_w, tokens)) {
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv(
                x.data, tokens, hidden, router_w, logits_out, facts, paths, c.stream, c.q8_ws,
                seppia::kernels::dense::DenseEpilogue{.preserve_f32 = true});
        }
        return;
    }
    auto blas_scope = c.scope();
    auto blas_ws = c.alloc_ws(seppia::kernels::blas::k_default_workspace_bytes);
    if (!c.is_measuring()) {
        seppia::kernels::blas::bf16_gemm(x.data, hidden, router_w_ptr, hidden, logits_out, experts, true,
                                 tokens, experts, hidden, blas_ws.data, blas_ws.bytes, c.stream,
                                 paths.prefill_gemm, facts.sms);
    }
}

bool run_layer_moe(nn::Ctx& c, const LoadedWeights& weights, RuntimeState* state,
                   const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                   const uint8_t* image_mask_dev, nn::Tensor<__nv_bfloat16> out,
                   const gpu::Facts& facts, const gpu::Paths& paths, bool is_prefill,
                   std::vector<int64_t>* expert_freq_out, int chunk_prompt_offset,
                   int total_prompt_tokens) {
    const ModelConfig& cfg = weights.cfg;
    const int tokens = x.rows;
    const int hidden = cfg.hidden;
    auto tmp = c.scope();

    const bool has_shared = lw.shared_gate.data != nullptr && lw.shared_up.data != nullptr &&
                            lw.shared_down.data != nullptr;
    nn::Mlp shared_mlp{};
    if (has_shared) {
        const bool prefer_a16_decode = !is_prefill;
        shared_mlp.fc1 = nn::Linear{.w = lw.shared_gate,
                                    .facts = &facts,
                                    .paths = &paths,
                                    .prefer_a16_decode = prefer_a16_decode};
        shared_mlp.up = nn::Linear{.w = lw.shared_up,
                                   .facts = &facts,
                                   .paths = &paths,
                                   .prefer_a16_decode = prefer_a16_decode};
        shared_mlp.fc2 = nn::Linear{.w = lw.shared_down,
                                    .facts = &facts,
                                    .paths = &paths,
                                    .prefer_a16_decode = prefer_a16_decode};
        shared_mlp.act = Activation::swiglu;
    }

    nn::MoE moe_layer{};
    moe_layer.experts = lw.experts;
    moe_layer.router_w = static_cast<const Bf16*>(lw.router_w);
    moe_layer.router_bias = lw.router_bias;
    moe_layer.router_bias_alt = lw.router_bias_vl;
    moe_layer.facts = &facts;
    moe_layer.paths = &paths;
    moe_layer.shape = nn::moe_shape(cfg, false);
    moe_layer.lora = lw.expert_lora.empty() ? nullptr : &lw.expert_lora;
    moe_layer.router_score = cfg.router_score;
    moe_layer.routed_scaling_factor = cfg.routed_scaling_factor;

    const bool enable_pdl = paths.pdl && facts.has_pdl;
    const bool use_nvme_tier =
        lw.experts_offloaded && !lw.experts_in_graph_cache && weights.expert_tier != nullptr &&
        lw.expert_tier_index >= 0;
    const bool has_lora_up = moe_layer.lora != nullptr && moe_layer.lora->has_up();
    const bool has_lora_down = moe_layer.lora != nullptr && moe_layer.lora->has_down();
    const int max_decode_rows = seppia::kernels::moe::decode_chunk_limit(
        lw.experts, moe_layer.shape,
        {.has_lora_up = has_lora_up, .has_lora_down = has_lora_down});

    const bool has_side_stream = state != nullptr && state->side_stream.get() != nullptr &&
                                 state->side_q8_workspace.data() != nullptr &&
                                 state->shared_fork_ev.get() != nullptr &&
                                 state->join_ev.get() != nullptr &&
                                 state->side_stream.get() != c.stream;
    const bool overlap_shared = has_shared && has_side_stream;
    const bool fused_s8tc =
        tokens <= max_decode_rows && lw.experts.w13 != nullptr && !has_lora_down &&
        seppia::kernels::moe::supports_fused_s8tc_decode(lw.experts, tokens, moe_layer.shape);
    const bool split_moe_fill =
        tokens <= max_decode_rows && lw.experts.w13 != nullptr && lw.experts_in_graph_cache &&
        lw.moe_cache.active() &&
        nn::can_split_moe_fill(
            tokens, lw.moe_cache, lw.experts,
            {.fused_s8tc = fused_s8tc, .aux_ready = has_side_stream, .pdl = enable_pdl});

    nn::Tensor<__nv_bfloat16> shared_out{};
    nn::Workspace side_ws{};
    std::optional<cuda::StreamFork> shared_fork;
    if (has_shared && (overlap_shared || c.is_measuring())) {
        shared_out = c.alloc<__nv_bfloat16>(tokens, hidden);
        nn::Ctx side_m = nn::Ctx::measure();
        shared_mlp.forward(side_m, x, shared_out);
        side_ws = c.alloc_ws(side_m.total_bytes());
        if (overlap_shared && !c.is_measuring()) {
            shared_fork.emplace(c.stream, state->side_stream.get(), state->shared_fork_ev,
                                state->join_ev);
            const weights::Q8WorkspaceView side_q8{state->side_q8_workspace.data(),
                                                   state->side_q8_workspace.bytes()};
            nn::Ctx side_c =
                nn::Ctx::over(side_ws.data, side_ws.bytes, shared_fork->stream(), {}, side_q8);
            shared_mlp.forward(side_c, x, shared_out);
            if (!split_moe_fill) shared_fork->mark_done();
        }
    }

    cudaEvent_t down_ready = nullptr;
    if (tokens <= max_decode_rows && lw.experts.w13 != nullptr) {
        auto logits = c.alloc<float>(tokens, cfg.experts);
        auto idx = c.alloc<int32_t>(tokens, cfg.top_k);
        auto slot_idx = c.alloc<int32_t>(tokens, cfg.top_k);
        auto wts = c.alloc<float>(tokens, cfg.top_k);
        auto out_f32 = c.alloc<float>(tokens, hidden);
        run_router_proj(c, x, lw.router_w, cfg.experts, hidden, logits.data, facts, paths);
        const int32_t* active_idx = idx.data;
        if (!c.is_measuring()) {
            seppia::kernels::moe::topk(logits.data, lw.router_bias, tokens, idx.data, wts.data, nullptr,
                               c.stream, moe_layer.shape, cfg.router_score,
                               cfg.routed_scaling_factor, lw.router_bias_vl, image_mask_dev);
            if (lw.experts_in_graph_cache && lw.moe_cache.active()) {
                seppia::kernels::moe::cache::remap(lw.moe_cache, idx.data, tokens * cfg.top_k,
                                           slot_idx.data, c.stream, enable_pdl);
                if (split_moe_fill) {
                    seppia::kernels::moe::cache::fill_split(lw.moe_cache, facts.sms, c.stream,
                                                    state->side_stream.get(),
                                                    state->shared_fork_ev.get(),
                                                    state->join_ev.get());
                    down_ready = state->join_ev.get();
                } else {
                    seppia::kernels::moe::cache::fill(lw.moe_cache, facts.sms, c.stream, enable_pdl);
                }
                active_idx = slot_idx.data;
            } else if (use_nvme_tier && state != nullptr) {
                const std::size_t n_sel = static_cast<std::size_t>(tokens) * cfg.top_k;
                int32_t* h_idx = state->host_top_idx_buf(n_sel);
                int32_t* h_slot = state->host_slot_idx_buf(n_sel);
                CUDA_CHECK(cudaMemcpyAsync(h_idx, idx.data, n_sel * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, c.stream));
                cuda::sync_download(c.stream);
                accumulate_expert_freq(expert_freq_out, h_idx, tokens, cfg.top_k, cfg.experts,
                                       chunk_prompt_offset, total_prompt_tokens);
                weights.expert_tier->resolve_and_fetch_nvme(
                    static_cast<std::size_t>(lw.expert_tier_index),
                    std::span<const int32_t>(h_idx, n_sel), std::span<int32_t>(h_slot, n_sel),
                    c.stream);
                CUDA_CHECK(cudaMemcpyAsync(slot_idx.data, h_slot, n_sel * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, c.stream));
                active_idx = slot_idx.data;
            }
        }
        moe_layer.decode(c,
                         nn::MoeDecodeArgs{
                             .x = x,
                             .idx = active_idx,
                             .wts = wts.data,
                             .out_f32 = out_f32.data,
                             .down_ready = down_ready,
                         });
        if (shared_fork && down_ready != nullptr) shared_fork->release_join();
        if (!c.is_measuring()) {
            seppia::kernels::norm::f32_to_bf16(out_f32.data, out.data,
                                       static_cast<std::size_t>(tokens) * hidden, c.stream);
        }
    } else if (lw.experts.w13 != nullptr && use_nvme_tier && (state != nullptr || c.is_measuring())) {
        auto logits = c.alloc<float>(tokens, cfg.experts);
        auto idx = c.alloc<int32_t>(tokens, cfg.top_k);
        auto wts = c.alloc<float>(tokens, cfg.top_k);
        auto act = c.alloc<__nv_bfloat16>(tokens * cfg.top_k, cfg.inter_size);
        auto down_buf = c.alloc<__nv_bfloat16>(tokens * cfg.top_k, hidden);
        auto route_ws_raw = c.alloc_ws(seppia::kernels::moe::route_scratch_bytes(tokens, moe_layer.shape));
        run_router_proj(c, x, lw.router_w, cfg.experts, hidden, logits.data, facts, paths);
        if (!c.is_measuring()) {
            seppia::kernels::moe::topk(logits.data, lw.router_bias, tokens, idx.data, wts.data, nullptr,
                               c.stream, moe_layer.shape, cfg.router_score,
                               cfg.routed_scaling_factor, lw.router_bias_vl, image_mask_dev);
            const std::size_t n_sel = static_cast<std::size_t>(tokens) * cfg.top_k;
            int32_t* h_idx = state->host_top_idx_buf(n_sel);
            CUDA_CHECK(cudaMemcpyAsync(h_idx, idx.data, n_sel * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, c.stream));
            cuda::sync_download(c.stream);
            accumulate_expert_freq(expert_freq_out, h_idx, tokens, cfg.top_k, cfg.experts,
                                   chunk_prompt_offset, total_prompt_tokens);

            std::vector<int> exp_counts(static_cast<std::size_t>(cfg.experts), 0);
            for (std::size_t i = 0; i < n_sel; ++i) {
                const int32_t e = h_idx[i];
                if (e >= 0 && e < cfg.experts) ++exp_counts[static_cast<std::size_t>(e)];
            }
            std::vector<int> exp_offs(static_cast<std::size_t>(cfg.experts), 0);
            std::vector<int32_t> active_experts;
            active_experts.reserve(static_cast<std::size_t>(cfg.experts));
            int cursor = 0;
            for (int e = 0; e < cfg.experts; ++e) {
                exp_offs[static_cast<std::size_t>(e)] = cursor;
                const int cnt = exp_counts[static_cast<std::size_t>(e)];
                if (cnt > 0) {
                    active_experts.push_back(e);
                    cursor += cnt;
                }
            }
            std::vector<int> exp_write = exp_offs;
            std::vector<int32_t> h_pair_tok(n_sel, 0);
            std::vector<int32_t> h_pair_dst(n_sel, 0);
            for (int t = 0; t < tokens; ++t) {
                for (int k = 0; k < cfg.top_k; ++k) {
                    const std::size_t p = static_cast<std::size_t>(t) * cfg.top_k + k;
                    const int32_t e = h_idx[p];
                    if (e < 0 || e >= cfg.experts) continue;
                    const int pos = exp_write[static_cast<std::size_t>(e)]++;
                    h_pair_tok[static_cast<std::size_t>(pos)] = t;
                    h_pair_dst[static_cast<std::size_t>(pos)] = static_cast<int32_t>(p);
                }
            }

            seppia::kernels::moe::Workspace rws{route_ws_raw.data, route_ws_raw.bytes, nullptr, 0};
            seppia::kernels::moe::RouteWork work = seppia::kernels::moe::bind_route_work(rws, tokens, moe_layer.shape);
            state->stage_nvme_wave_h2d(work.pair_token, h_pair_tok.data(),
                                       n_sel * sizeof(int32_t), c.stream);
            state->stage_nvme_wave_h2d(work.pair_dst, h_pair_dst.data(),
                                       n_sel * sizeof(int32_t), c.stream);

            const std::size_t tier_idx = static_cast<std::size_t>(lw.expert_tier_index);
            const int avail_slots = std::max(
                1, weights.expert_tier->live_slots(tier_idx) +
                       weights.expert_tier->fetch_scratch_slots(tier_idx));
            const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
            const seppia::kernels::moe::LaunchConfig pol = nn::moe_launch_config(facts, paths);
            const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
            auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
            auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_buf.data);

            std::vector<int32_t> wave_slots(static_cast<std::size_t>(avail_slots), 0);
            std::vector<seppia::kernels::moe::TileArgs> wave_tiles;
            for (std::size_t w0 = 0; w0 < active_experts.size();
                 w0 += static_cast<std::size_t>(avail_slots)) {
                const std::size_t wn =
                    std::min(static_cast<std::size_t>(avail_slots), active_experts.size() - w0);
                weights.expert_tier->resolve_and_fetch_nvme(
                    tier_idx, std::span<const int32_t>(active_experts.data() + w0, wn),
                    std::span<int32_t>(wave_slots.data(), wn), c.stream);
                wave_tiles.clear();
                for (std::size_t j = 0; j < wn; ++j) {
                    const int32_t e = active_experts[w0 + j];
                    const int32_t slot = wave_slots[j];
                    const int cnt = exp_counts[static_cast<std::size_t>(e)];
                    const int off0 = exp_offs[static_cast<std::size_t>(e)];
                    for (int o = 0; o < cnt; o += tr) {
                        wave_tiles.push_back(seppia::kernels::moe::TileArgs{
                            slot, off0 + o, std::min(tr, cnt - o), 0});
                    }
                }
                if (wave_tiles.empty()) continue;
                const int32_t n_tiles = static_cast<int32_t>(wave_tiles.size());
                SEPPIA_CHECK(n_tiles <= work.max_tiles,
                             "deepseek::run_layer_moe: wave tiles exceed RouteWork capacity");
                state->stage_nvme_wave_h2d(work.tiles, wave_tiles.data(),
                                           wave_tiles.size() * sizeof(seppia::kernels::moe::TileArgs),
                                           c.stream);
                state->stage_nvme_wave_h2d(work.tiles_n, &n_tiles, sizeof(int32_t), c.stream);
                seppia::kernels::moe::wgemm_gate_up(lw.experts, x_u16, tokens, work, act_u16, pol,
                                            c.stream);
                seppia::kernels::moe::wgemm_down(lw.experts, act_u16, tokens, work, down_u16, pol,
                                         c.stream);
            }
            seppia::kernels::moe::combine(down_u16, wts.data, tokens,
                                  reinterpret_cast<std::uint16_t*>(out.data), c.stream,
                                  moe_layer.shape);
        }
    } else if (lw.experts.w13 != nullptr) {
        const seppia::kernels::moe::cache::Table* cache_ptr =
            (lw.experts_in_graph_cache && lw.moe_cache.is_backed()) ? &lw.moe_cache : nullptr;
        moe_layer.prefill(c,
                          nn::MoePrefillArgs{
                              .x = x,
                              .out = out,
                              .cache = cache_ptr,
                              .score = cfg.router_score,
                              .alt_bias_mask = image_mask_dev,
                          });
    } else if (!c.is_measuring()) {
        CUDA_CHECK(cudaMemsetAsync(out.data, 0,
                                   static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
                                   c.stream));
    }

    if (has_shared) {
        if (overlap_shared) {
            if (!c.is_measuring()) {
                if (shared_fork) shared_fork->join();
                seppia::kernels::norm::add_inplace(out.data, shared_out.data,
                                                   static_cast<std::size_t>(tokens) * hidden,
                                                   c.stream);
            }
            return true;
        }
        shared_mlp.add_to(c, x, out);
    }
    return down_ready != nullptr;
}

struct KvResidentHookContext final : nn::MlaResidentHooks {
    RuntimeState* state = nullptr;
    int kv_src_idx = -1;
    int slot_id = 0;
    int batch_bucket_slots = 1;
    int idx_topk = k_indexer_topk;
    const seppia::kernels::SlotInput* step_slots_dev = nullptr;
    bool read_only_verify = false;
    bool prefill_mode = false;
    bool resolve_before_attn = false;

    bool on_compressed_ready(const void* comp_bf16, int count, int prev_comp_row,
                             Stream stream) override {
        if (!prefill_mode) return false;
        RuntimeState& st = *state;
        KvSourceCache& kv_src = st.kv_sources[static_cast<std::size_t>(kv_src_idx)];
        const int rpp = kv_src.rows_per_page;
        const int p_first = prev_comp_row / rpp;
        const int p_last = (prev_comp_row + count - 1) / rpp;
        const int n_pages = p_last - p_first + 1;
        const auto& host_pages = st.slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
        const int32_t* bt_dev = st.slot_block_table_dev(slot_id);
        st.kv_resident->prefill_stage_and_d2h(
            kv_src_idx, p_first, n_pages, (prev_comp_row % rpp) != 0, bt_dev, host_pages,
            kv_src.compressed_kv_data(), nullptr, nullptr, stream,
            [&](const models::KvResidentStageTarget& target) {
                if (st.kv_fmt == seppia::kernels::attn::mla::LatentKvFormat::fp16) {
                    seppia::kernels::attn::mla::pack_compressed_fp16(
                        comp_bf16, count, prev_comp_row % rpp, target.k,
                        target.identity_block_table, rpp, stream);
                } else {
                    seppia::kernels::attn::mla::pack_compressed_fp4(
                        comp_bf16, count, prev_comp_row % rpp, target.k,
                        target.identity_block_table, rpp, stream);
                }
            });
        return true;
    }

    void on_before_attn(const std::int32_t* selected_indices, int tokens, int top_k,
                        nn::DualLatentCacheView& view, Stream stream) override {
        if (!resolve_before_attn) return;
        RuntimeState& st = *state;
        KvSourceCache& kv_src = st.kv_sources[static_cast<std::size_t>(kv_src_idx)];
        if (step_slots_dev != nullptr) {
            st.kv_resident->resolve_and_copy(
                kv_src_idx, step_slots_dev, batch_bucket_slots,
                static_cast<const int32_t*>(st.block_tables_dev.data()), st.max_pages_per_slot,
                selected_indices, selected_indices != nullptr ? top_k : 0, read_only_verify,
                kv_src.compressed_kv_data(), nullptr, nullptr, stream);
        } else {
            st.kv_resident->resolve_and_copy_solo(
                kv_src_idx, st.slots.host_slot_pos[static_cast<std::size_t>(slot_id)], tokens,
                st.slot_block_table_dev(slot_id), st.max_pages_per_slot, selected_indices,
                selected_indices != nullptr ? top_k : 0, read_only_verify,
                kv_src.compressed_kv_data(), nullptr, nullptr, stream);
        }
        view.res_table = st.kv_resident->res_table(kv_src_idx);
        view.res_table_pages = st.kv_resident->max_pages();
    }

    bool on_run_prefill(const seppia::kernels::attn::mla::DualBranchArgs& args, nn::Ctx& c) override {
        if (!prefill_mode) return false;
        RuntimeState& st = *state;
        KvSourceCache& kv_src = st.kv_sources[static_cast<std::size_t>(kv_src_idx)];
        const int q_dim = args.q_heads * args.head_dim;
        const int kv_len = args.pos_base + args.batch;
        const int top_blocks = args.selected_indices != nullptr ? args.max_selected : 0;
        const int budget_tokens = top_blocks * std::max(1, args.compress_ratio);
        st.kv_resident->run_prefill_staged(
            kv_src_idx, args.pos_base, args.batch, kv_len, args.block_table, st.max_pages_per_slot,
            args.selected_indices, top_blocks, budget_tokens, kv_src.compressed_kv_data(), nullptr,
            nullptr, c, [&](const models::KvResidentPrefillSlice& slice) {
                seppia::kernels::attn::mla::DualBranchArgs dargs = args;
                dargs.q_bf16 = static_cast<const __nv_bfloat16*>(args.q_bf16) +
                               static_cast<std::size_t>(slice.row_offset) *
                                   static_cast<std::size_t>(q_dim);
                dargs.out_bf16 = static_cast<__nv_bfloat16*>(args.out_bf16) +
                                 static_cast<std::size_t>(slice.row_offset) *
                                     static_cast<std::size_t>(q_dim);
                dargs.batch = slice.num_rows;
                dargs.pos_base = args.pos_base + slice.row_offset;
                dargs.compressed_cache = slice.k_cache;
                if (slice.is_linear_staged) {
                    dargs.block_table = nullptr;
                    dargs.res_table = nullptr;
                    dargs.res_table_pages = 0;
                } else {
                    dargs.res_table = slice.res_table;
                    dargs.res_table_pages = slice.res_table_pages;
                }
                if (slice.is_dense_prefix) {
                    dargs.selected_indices = nullptr;
                } else if (args.selected_indices != nullptr) {
                    dargs.selected_indices = args.selected_indices +
                                             static_cast<std::size_t>(slice.row_offset) *
                                                 static_cast<std::size_t>(args.max_selected);
                }
                if (dargs.batch == 1) {
                    seppia::kernels::attn::mla::dual_branch_decode(dargs, c.stream);
                } else {
                    seppia::kernels::attn::mla::dual_branch_prefill(dargs, c.stream);
                }
            });
        return true;
    }
};

void emit_forward(nn::Ctx& c, const LoadedWeights& weights, RuntimeState* state,
                  const weights::edit::Plan& edit_plan, const gpu::Facts& facts, const gpu::Paths& paths,
                  const ForwardArgs& args) {
    const ModelConfig& cfg = weights.cfg;
    const Schedule& sched = weights.schedule;
    const int tokens = args.tokens;
    if (tokens <= 0) return;

    const int hidden = cfg.hidden;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int num_layers = cfg.num_layers;
    const int start_layer = std::max(0, args.start_layer);
    const int end_layer = (args.end_layer >= 0) ? std::min(num_layers, args.end_layer) : num_layers;
    const int idx_topk = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_indexer_topk;
    const int last_kv_src =
        sched.kv_source_layer_ids.empty() ? -1 : sched.kv_source_layer_ids.back();

    const bool do_embed = has_forward_flag(args.flags, k_fwd_embed);
    const bool do_head = has_forward_flag(args.flags, k_fwd_head);
    const bool use_preuploaded_engram = has_forward_flag(args.flags, k_fwd_preuploaded_engram);
    const bool record_verify_history = has_forward_flag(args.flags, k_fwd_record_verify_history);
    const bool skip_ffn = has_forward_flag(args.flags, k_fwd_skip_ffn);
    const bool is_prefill = has_forward_flag(args.flags, k_fwd_prefill);
    const bool record_taps = has_forward_flag(args.flags, k_fwd_record_taps);
    const bool logits_last_row_only = has_forward_flag(args.flags, k_fwd_logits_last_row_only);
    const bool allow_prompt_skip = has_forward_flag(args.flags, k_fwd_allow_prompt_skip);
    const bool wants_logits = args.logits_out_dev != nullptr || c.is_measuring();

    auto frame = c.scope();

    auto x_a = c.alloc<__nv_bfloat16>(tokens * hc_count, hidden);
    auto x_b = c.alloc<__nv_bfloat16>(tokens * hc_count, hidden);
    auto pre_a = c.alloc<float>(tokens, hc_count);
    auto pre_b = c.alloc<float>(tokens, hc_count);
    auto post_mix = c.alloc<float>(tokens, hc_count);
    auto comb_mix = c.alloc<float>(tokens, hc_count * hc_count);
    auto norm_in = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto sub_out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto sub_in = sub_out;
    nn::Tensor<__nv_bfloat16> tap_tmp{};
    if (record_taps) {
        tap_tmp = c.alloc<__nv_bfloat16>(tokens, hidden);
    }

    const int n_kv_src = count_kv_sources(sched, num_layers);
    std::vector<nn::Tensor<int32_t>> shared_sel(static_cast<std::size_t>(n_kv_src));
    for (int si = 0; si < n_kv_src; ++si) {
        shared_sel[static_cast<std::size_t>(si)] = c.alloc<int32_t>(tokens, idx_topk);
    }

    const std::size_t x_bytes =
        static_cast<std::size_t>(tokens) * hc_count * hidden * sizeof(__nv_bfloat16);
    const std::size_t pre_bytes =
        static_cast<std::size_t>(tokens) * hc_count * sizeof(float);

    if (do_embed) {
        auto emb_scope = c.scope();
        auto embed_buf = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (!c.is_measuring()) {
            if (args.embed_override_dev != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    embed_buf.data, args.embed_override_dev,
                    static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            } else {
                nn::Embedding emb{.table = weights.embed};
                emb.forward(c, args.tok_dev, tokens, embed_buf);
            }
            kernels::repeat_streams_bf16(embed_buf.data, x_a.data, tokens, hidden, hc_count, c.stream);
            kernels::init_pre_mix_f32(pre_a.data, tokens, hc_count, c.stream);
        } else {
            nn::Embedding emb{.table = weights.embed};
            emb.forward(c, nullptr, tokens, embed_buf);
        }
    } else if (!c.is_measuring()) {
        SEPPIA_CHECK(args.carry_x_dev != nullptr && args.carry_pre_dev != nullptr,
                     "deepseek::emit_forward: carry_x_dev and carry_pre_dev required when !do_embed");
        CUDA_CHECK(cudaMemcpyAsync(x_a.data, args.carry_x_dev, x_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
        CUDA_CHECK(cudaMemcpyAsync(pre_a.data, args.carry_pre_dev, pre_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
    }

    const seppia::kernels::norm::mhc::Params mhc_params{
        .hidden = hidden,
        .hc_count = hc_count,
        .sinkhorn_iters =
            cfg.hc_sinkhorn_iters > 0 ? cfg.hc_sinkhorn_iters : k_hc_sinkhorn_iters,
        .rms_eps = k_mhc_rms_eps,
        .sinkhorn_eps = cfg.hc_eps > 0.0f ? cfg.hc_eps : k_hc_eps,
    };

    const bool can_skip =
        allow_prompt_skip && !record_taps && !wants_logits &&
        !edit_active_after_layer(edit_plan, k_prompt_skip_layer) &&
        num_layers > k_prompt_skip_layer;

    nn::Tensor<__nv_bfloat16> x_cur = x_a;
    nn::Tensor<__nv_bfloat16> x_nxt = x_b;
    nn::Tensor<float> cur_pre = pre_a;
    nn::Tensor<float> nxt_pre = pre_b;

    const int tap_first_layer = std::max(0, num_layers - 3);
    const int num_taps = num_layers - tap_first_layer;

    for (int l = start_layer; l < end_layer; ++l) {
        const LayerWeights& lw = weights.layers[static_cast<std::size_t>(l)];

        if (lw.has_engram) {
            auto eng_scope = c.scope();
            const int eng_dim = lw.engram_gpu.embed_dim;
            auto eng_emb = c.alloc<__nv_bfloat16>(tokens, eng_dim);
            auto eng_kv = c.alloc<__nv_bfloat16>(tokens, (hc_count + 1) * hidden);
            auto eng_blas = c.alloc_ws(seppia::kernels::blas::k_default_workspace_bytes);
            if (!c.is_measuring() && state != nullptr && lw.engram.table.loaded()) {
                const int st_idx = find_engram_stage_index(sched, l);
                if (st_idx >= 0 &&
                    static_cast<std::size_t>(st_idx) < state->engram_stages.size()) {
                    if (use_preuploaded_engram) {
                        execute_engram_layer_preuploaded_bf16(
                            lw.engram, lw.engram_gpu,
                            state->engram_stages[static_cast<std::size_t>(st_idx)].device_data(),
                            tokens, args.image_mask_dev, x_cur.data, eng_emb.data, eng_kv.data,
                            eng_blas.data, eng_blas.bytes, facts, paths, c.stream, c.q8_ws);
                    } else if (!args.host_tokens.empty()) {
                        execute_engram_layer_bf16(
                            lw.engram, lw.engram_gpu,
                            state->engram_stages[static_cast<std::size_t>(st_idx)],
                            args.host_tokens, args.prev_tokens, args.image_mask_dev, x_cur.data,
                            eng_emb.data, eng_kv.data, eng_blas.data, eng_blas.bytes, facts, paths,
                            c.stream, c.q8_ws);
                    }
                }
            }
        }

        if (record_taps && args.taps_out_dev != nullptr && l >= tap_first_layer &&
            !c.is_measuring()) {
            seppia::kernels::norm::mhc::mean_streams(x_cur.data, tokens, hidden, hc_count, tap_tmp.data,
                                             c.stream);
            kernels::write_tap_slice_bf16(tap_tmp.data, args.taps_out_dev, tokens, hidden,
                                     l - tap_first_layer, num_taps, c.stream);
        }

        auto attn_mhc_fork =
            fork_side_mhc(c, state, x_cur.data, tokens, lw.hc_attn_fn, lw.hc_attn_scale,
                          lw.hc_attn_bias, nxt_pre.data, post_mix.data, comb_mix.data, mhc_params);

        if (!c.is_measuring()) {
            seppia::kernels::norm::mhc::pre_collapse(x_cur.data, cur_pre.data, tokens, hidden, hc_count,
                                             sub_in.data, c.stream);
            seppia::kernels::norm::rms_norm(sub_in.data, lw.input_norm, tokens, hidden, cfg.rms_norm_eps,
                                    norm_in.data, c.stream);
        }

        const int kv_src_layer = sched.kv_source_of(l);
        const int kv_src_idx = kv_src_layer >= 0 ? sched.kv_source_slot(kv_src_layer) : -1;
        const bool is_kv_src = sched.is_kv_source(l);
        const int idx_src_layer = sched.index_source_of(l);
        const bool is_idx_src = (idx_src_layer == l);

        nn::DualLatentAttention attn{};
        attn.wq_a = lw.wq_a;
        attn.wq_b = lw.wq_b;
        attn.wkv_a = lw.wkv_a;
        attn.wo_a = lw.wo_a;
        attn.wo_b = lw.wo_b;
        attn.compress_kv_w = lw.compress_kv;
        attn.compress_gate_w_mat = lw.compress_gate_mat;
        attn.q_norm_w = lw.q_norm;
        attn.kv_norm_w = lw.kv_norm;
        attn.compress_gate_w = lw.compress_gate;
        attn.compress_norm_w = lw.compress_norm;
        attn.attn_sink = lw.attn_sink;
        attn.indexer_wq = lw.indexer_wq;
        attn.indexer_wk = lw.indexer_wk;
        attn.indexer_w_proj = lw.indexer_w_proj;
        attn.indexer_k_norm_w = lw.indexer_k_norm_w;
        attn.indexer_k_norm_b = lw.indexer_k_norm_b;
        attn.facts = &facts;
        attn.paths = &paths;
        attn.rope = layer_rope_spec(cfg, l);
        attn.hidden = hidden;
        attn.q_heads = cfg.q_heads;
        attn.head_dim = cfg.head_dim;
        attn.rope_dim = cfg.rotary_dim > 0 ? cfg.rotary_dim : k_rope_dim;
        attn.q_lora_rank = cfg.q_lora_rank > 0 ? cfg.q_lora_rank : k_q_lora_rank;
        attn.o_lora_rank = cfg.o_lora_rank > 0 ? cfg.o_lora_rank : k_o_lora_rank;
        attn.o_groups = cfg.o_groups > 0 ? cfg.o_groups : k_o_groups;
        attn.window_size = cfg.sliding_window > 0 ? cfg.sliding_window : k_window_tokens;
        attn.indexer_heads =
            cfg.indexer_q_heads > 0 ? cfg.indexer_q_heads : k_indexer_heads;
        attn.indexer_head_dim =
            cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_indexer_head_dim;
        attn.indexer_topk = idx_topk;
        attn.candidate_block_size =
            cfg.candidate_block_size > 0 ? cfg.candidate_block_size : k_candidate_block_size;
        attn.candidate_topk_blocks =
            cfg.candidate_topk_blocks > 0 ? cfg.candidate_topk_blocks : k_candidate_topk_blocks;
        attn.rms_eps = cfg.rms_norm_eps;
        attn.is_kv_source = is_kv_src;
        attn.is_index_source = is_idx_src;

        const bool is_multi_slot = (args.batch_slot_ids_dev != nullptr);
        const int active_slot = is_multi_slot ? 0 : args.slot_id;
        const bool kv_res = (!c.is_measuring() && state != nullptr && state->kv_resident_active());

        nn::DualLatentCacheView cache_view{};
        cache_view.window_ring =
            (c.is_measuring() || state == nullptr)
                ? nullptr
                : (is_multi_slot ? state->window_rings[static_cast<std::size_t>(l)].data()
                                 : state->window_ring_ptr(l, active_slot));
        cache_view.ring_slots = state != nullptr ? state->ring_slots : k_window_ring_slots;
        cache_view.kv_format =
            state != nullptr ? state->kv_fmt : seppia::kernels::attn::mla::LatentKvFormat::fp8_fp4;
        cache_view.batch_slot_ids = args.batch_slot_ids_dev;
        cache_view.window_slot_stride_bytes =
            (is_multi_slot && state != nullptr) ? state->window_slot_stride_bytes : 0;
        cache_view.block_table_stride =
            (is_multi_slot && state != nullptr) ? state->max_pages_per_slot : 0;

        KvResidentHookContext kv_res_ctx{};
        const int32_t* ext_sel = nullptr;
        int32_t* out_sel = nullptr;
        const uint8_t* cand_mask_in = nullptr;
        uint8_t* cand_mask_out = nullptr;
        int cand_mask_stride = 0;

        if (kv_src_idx >= 0) {
            if (!c.is_measuring() && state != nullptr) {
                KvSourceCache& kv_src = state->kv_sources[static_cast<std::size_t>(kv_src_idx)];
                cache_view.compressed_kv = kv_src.compressed_kv_data();
                cache_view.indexer_k = kv_src.indexer_k_data();
                cache_view.page_tokens = kv_src.rows_per_page;
                cache_view.block_table =
                    is_multi_slot ? static_cast<const int32_t*>(state->block_tables_dev.data())
                                  : state->slot_block_table_dev(active_slot);
                cache_view.compress_ratio = kv_src.ratio;
                cache_view.max_compress_len = kv_src.max_comp_rows;

                if (is_multi_slot) {
                    cache_view.compress_state = kv_src.compress_state_base(cfg.head_dim);
                    cache_view.state_kv_slot_stride_elems = static_cast<std::size_t>(cfg.head_dim);
                    cache_view.state_score_slot_stride_elems =
                        static_cast<std::size_t>(cfg.head_dim);
                    cache_view.compress_len = kv_src.max_comp_rows;
                    cache_view.compress_len_dev =
                        static_cast<const int32_t*>(kv_src.compress_len_dev.data());
                    cache_view.post_compress_len_dev =
                        static_cast<const int32_t*>(kv_src.post_compress_len_dev.data());
                    cache_view.post_compress_len_mut_dev =
                        static_cast<int32_t*>(kv_src.post_compress_len_dev.data());
                } else {
                    const auto su = static_cast<std::size_t>(active_slot);
                    cache_view.compress_state = kv_src.compress_state_for_slot(
                        active_slot, cfg.head_dim, record_verify_history);
                    const int l2_thresh = l2_select_threshold(cfg);
                    const bool force_l2 =
                        (kv_src_idx < 16) &&
                        (((args.force_l2_source_mask >>
                           (static_cast<unsigned>(kv_src_idx) * 2u)) &
                          3u) != 0u);
                    cache_view.compress_len =
                        force_l2 ? (l2_thresh + 1) : kv_src.compress_lens[su];
                    cache_view.compress_len_dev =
                        static_cast<const int32_t*>(kv_src.compress_len_dev.data()) + su;
                    cache_view.post_compress_len_dev =
                        static_cast<const int32_t*>(kv_src.post_compress_len_dev.data()) + su;
                    cache_view.comp_pos_i64_dev =
                        static_cast<const int64_t*>(kv_src.comp_pos_i64_dev.data());
                }

                if (kv_res) {
                    const models::KvResidentPackView pv = state->kv_resident->pack_view(kv_src_idx);
                    cache_view.res_table = pv.res_table;
                    cache_view.res_table_pages = pv.res_table_pages;
                    kv_res_ctx.state = state;
                    kv_res_ctx.kv_src_idx = kv_src_idx;
                    kv_res_ctx.slot_id = active_slot;
                    kv_res_ctx.batch_bucket_slots = args.batch_bucket_slots;
                    kv_res_ctx.idx_topk = idx_topk;
                    kv_res_ctx.step_slots_dev = args.step_slots_dev;
                    kv_res_ctx.read_only_verify = record_verify_history;
                    kv_res_ctx.prefill_mode = is_prefill && !is_multi_slot;
                    kv_res_ctx.resolve_before_attn =
                        !kv_res_ctx.prefill_mode && (is_idx_src || l == kv_src_layer);
                    if (!kv_res_ctx.prefill_mode) {
                        cache_view.resident_write = seppia::kernels::attn::mla::KvResidentWrite{
                            .res_table = pv.res_table,
                            .res_table_pages = pv.res_table_pages,
                            .host_chunks = pv.host_chunks,
                            .host_slab_pages = pv.host_slab_pages,
                            .host_slab_offset_bytes = pv.host_k_slab_offset_bytes,
                            .host_page_stride_bytes = pv.host_k_page_stride_bytes,
                        };
                    }
                    if (kv_res_ctx.prefill_mode || kv_res_ctx.resolve_before_attn) {
                        cache_view.resident_hooks = &kv_res_ctx;
                    }
                }

                uint8_t* mask_ptr = args.ext_l20_block_mask_dev != nullptr
                                        ? args.ext_l20_block_mask_dev
                                        : static_cast<uint8_t*>(state->l20_block_mask_dev.data());
                const int mask_stride = args.ext_l20_block_mask_dev != nullptr
                                            ? args.ext_l20_block_mask_stride
                                            : state->l20_block_mask_stride;
                if (mask_ptr != nullptr && mask_stride > 0) {
                    if (is_idx_src && l == last_kv_src) {
                        cand_mask_out = mask_ptr;
                        cand_mask_stride = mask_stride;
                    } else if (is_idx_src && !is_kv_src && last_kv_src >= 0 && l > last_kv_src) {
                        cand_mask_in = mask_ptr;
                        cand_mask_stride = mask_stride;
                    }
                }
            } else {
                cache_view.compress_ratio =
                    (static_cast<std::size_t>(l) < sched.compress_ratios.size())
                        ? sched.compress_ratios[static_cast<std::size_t>(l)]
                        : 2;
                if (args.max_ctx_tokens > 0 && cache_view.compress_ratio > 0) {
                    cache_view.compress_len =
                        (args.max_ctx_tokens + cache_view.compress_ratio - 1) /
                        cache_view.compress_ratio;
                    cache_view.max_compress_len = cache_view.compress_len;
                }
                if (c.is_measuring() && has_forward_flag(args.flags, k_fwd_kv_resident) &&
                    is_prefill) {
                    cache_view.kv_resident_prefill_stage_bytes =
                        models::KvResident::k_transient_prefill_stage_budget_bytes;
                }
            }
            int32_t* sel_slot = args.ext_shared_sel_dev != nullptr
                                    ? args.ext_shared_sel_dev
                                    : shared_sel[static_cast<std::size_t>(kv_src_idx)].data;
            if (is_idx_src) {
                out_sel = sel_slot;
            } else if (idx_src_layer >= 0) {
                ext_sel = sel_slot;
            }
        }

        attn.forward(c, norm_in, cache_view, sub_out,
                     nn::MlaForwardArgs{
                         .pos_base = args.pos_base,
                         .pos_dev = args.pos_dev,
                         .pos_i64_dev = args.pos_i64_dev,
                         .external_selected_indices = ext_sel,
                         .out_selected_indices = out_sel,
                         .update_cache = true,
                         .candidate_block_mask = cand_mask_in,
                         .out_candidate_block_mask = cand_mask_out,
                         .candidate_mask_stride = cand_mask_stride,
                         .prefer_a16_decode = !is_prefill,
                     });

        if (!c.is_measuring() && state != nullptr && !is_multi_slot && is_kv_src &&
            kv_src_idx >= 0) {
            state->kv_sources[static_cast<std::size_t>(kv_src_idx)]
                .compress_lens[static_cast<std::size_t>(active_slot)] = cache_view.compress_len;
        }

        if (!c.is_measuring()) {
            const weights::edit::Visit attn_edit = edit_plan.attn_at(l);
            if (attn_edit.has_steer()) {
                kernels::add_steer_bf16(sub_out.data, attn_edit.steer_vec, tokens, hidden, c.stream);
            }
        }

        if (attn_mhc_fork) attn_mhc_fork->join();

        if (can_skip && l == k_prompt_skip_layer) {
            return;
        }

        if (!c.is_measuring()) {
            seppia::kernels::norm::mhc::post_expand(sub_out.data, x_cur.data, post_mix.data, comb_mix.data,
                                            tokens, hidden, hc_count, x_nxt.data, c.stream);
        }

        if (skip_ffn) {
            std::swap(x_cur, x_nxt);
            std::swap(cur_pre, nxt_pre);
            continue;
        }

        auto ffn_mhc_fork =
            fork_side_mhc(c, state, x_nxt.data, tokens, lw.hc_ffn_fn, lw.hc_ffn_scale,
                          lw.hc_ffn_bias, cur_pre.data, post_mix.data, comb_mix.data, mhc_params);

        if (!c.is_measuring()) {
            seppia::kernels::norm::mhc::pre_collapse(x_nxt.data, nxt_pre.data, tokens, hidden, hc_count,
                                             sub_in.data, c.stream);
            seppia::kernels::norm::rms_norm(sub_in.data, lw.post_attn_norm, tokens, hidden,
                                    cfg.rms_norm_eps, norm_in.data, c.stream);
        }

        const bool joined_side = run_layer_moe(
            c, weights, state, lw, norm_in, args.image_mask_dev, sub_out, facts, paths, is_prefill,
            args.expert_freq_out, args.chunk_prompt_offset, args.total_prompt_tokens);

        if (!c.is_measuring()) {
            const weights::edit::Visit mlp_edit = edit_plan.mlp_at(l);
            if (mlp_edit.has_steer()) {
                kernels::add_steer_bf16(sub_out.data, mlp_edit.steer_vec, tokens, hidden, c.stream);
            }
        }

        if (ffn_mhc_fork) {
            if (joined_side) {
                ffn_mhc_fork->release_join();
            } else {
                ffn_mhc_fork->join();
            }
        }

        if (!c.is_measuring()) {
            seppia::kernels::norm::mhc::post_expand(sub_out.data, x_nxt.data, post_mix.data, comb_mix.data,
                                            tokens, hidden, hc_count, x_cur.data, c.stream);
        }
    }

    if (!c.is_measuring() && args.carry_x_dev != nullptr && args.carry_pre_dev != nullptr &&
        !do_head) {
        CUDA_CHECK(cudaMemcpyAsync(args.carry_x_dev, x_cur.data, x_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
        CUDA_CHECK(cudaMemcpyAsync(args.carry_pre_dev, cur_pre.data, pre_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
    }

    if (do_head) {
        if (!c.is_measuring()) {
            seppia::kernels::norm::mhc::pre_collapse(x_cur.data, cur_pre.data, tokens, hidden, hc_count,
                                             sub_in.data, c.stream);
            seppia::kernels::norm::rms_norm(sub_in.data, weights.final_norm, tokens, hidden,
                                    cfg.rms_norm_eps, norm_in.data, c.stream);
        }

        if (wants_logits) {
            nn::LmHead head{.w = weights.lm_head, .facts = &facts, .paths = &paths};
            nn::Tensor<__nv_bfloat16> head_in =
                (logits_last_row_only && tokens > 1)
                    ? nn::Tensor<__nv_bfloat16>{
                          norm_in.data +
                              static_cast<std::size_t>(tokens - 1) * static_cast<std::size_t>(hidden),
                          1, hidden}
                    : norm_in;
            emit_lm_head(c, head, head_in,
                         LmHeadEmitArgs{
                             .path = nn::HeadSamplePath::dense_logits,
                             .logits_dev = args.logits_out_dev,
                         });
        }
    }
}

}  // namespace

void run_layer_kv_warm(nn::Ctx& c, const LoadedWeights& weights, RuntimeState& state, int layer,
                       int tokens, int pos_base, const __nv_bfloat16* carry_x_dev,
                       const float* carry_pre_dev, const gpu::Facts& facts,
                       const gpu::Paths& paths, int slot_id) {
    if (tokens <= 0) return;
    const ModelConfig& cfg = weights.cfg;
    const LayerWeights& lw = weights.layers[static_cast<std::size_t>(layer)];
    const int hidden = cfg.hidden;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    auto scope = c.scope();

    auto sub_in = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto norm_in = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto kv_raw = c.alloc<__nv_bfloat16>(tokens, cfg.head_dim);
    auto kv_normed = c.alloc<__nv_bfloat16>(tokens, cfg.head_dim);

    if (!c.is_measuring()) {
        seppia::kernels::norm::mhc::pre_collapse(carry_x_dev, carry_pre_dev, tokens, hidden, hc_count,
                                         sub_in.data, c.stream);
        seppia::kernels::norm::rms_norm(sub_in.data, lw.input_norm, tokens, hidden, cfg.rms_norm_eps,
                                norm_in.data, c.stream);
    }
    nn::Linear wkv_op{.w = lw.wkv_a, .facts = &facts, .paths = &paths, .prefer_a16_decode = false};
    wkv_op.forward(c, norm_in, kv_raw);
    if (!c.is_measuring()) {
        seppia::kernels::norm::rms_norm(kv_raw.data, lw.kv_norm, tokens, cfg.head_dim, cfg.rms_norm_eps,
                                kv_normed.data, c.stream);
        void* ring = state.window_ring_ptr(layer, slot_id);
        if (state.kv_fmt == seppia::kernels::attn::mla::LatentKvFormat::fp16) {
            seppia::kernels::attn::mla::pack_window_fp16(kv_normed.data, tokens, pos_base, state.ring_slots,
                                                 ring, c.stream, nullptr);
        } else {
            seppia::kernels::attn::mla::pack_window_fp8(kv_normed.data, tokens, pos_base, state.ring_slots,
                                                ring, c.stream, nullptr);
        }
    }
}

std::size_t measure_scratch_bytes(const LoadedWeights& weights, const gpu::Facts& facts,
                                  const gpu::Paths& paths, int max_chunk_tokens,
                                  int max_ctx_tokens, int max_step_rows, bool kv_resident_active) {
    SEPPIA_CHECK(max_chunk_tokens > 0, "deepseek::measure_scratch_bytes: max_chunk_tokens <= 0");
    weights::edit::Plan empty_edit{};
    auto probe = [&](int t, bool is_prefill, bool last_row_only) -> std::size_t {
        nn::Ctx c = nn::Ctx::measure();
        ForwardArgs args{};
        args.tokens = t;
        args.max_ctx_tokens = max_ctx_tokens;
        args.flags = k_fwd_embed | k_fwd_head | k_fwd_record_taps |
                     (is_prefill ? k_fwd_prefill : k_fwd_none) |
                     ((is_prefill && kv_resident_active) ? k_fwd_kv_resident : k_fwd_none) |
                     (last_row_only ? k_fwd_logits_last_row_only : k_fwd_none);
        emit_forward(c, weights, nullptr, empty_edit, facts, paths, args);
        return c.total_bytes();
    };
    const int step_rows = std::max(seppia::kernels::dense::k_max_decode_m, std::max(1, max_step_rows));
    std::size_t peak = probe(step_rows, false, false);
    for (int g : nn::prefill_measure_grid(max_chunk_tokens)) {
        peak = std::max(peak, probe(g, true, g > step_rows));
    }
    return peak;
}

void run_forward(nn::Ctx& c, const LoadedWeights& weights, RuntimeState& state,
                 const weights::edit::Plan& edit_plan, const gpu::Facts& facts, const gpu::Paths& paths,
                 const ForwardArgs& args) {
    emit_forward(c, weights, &state, edit_plan, facts, paths, args);
}

}  // namespace seppia::models::deepseek
