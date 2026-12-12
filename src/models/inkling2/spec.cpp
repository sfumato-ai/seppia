#include "models/inkling2/runtime_internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "nn/head.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace attn = kernels::attn;
namespace blas = kernels::blas;
namespace ctrl = kernels::control;
namespace dense = kernels::dense;
namespace head = kernels::head;

constexpr float k_logit_softcap = 30.0f;
constexpr std::size_t k_wide_align_bytes = 256;
constexpr std::size_t k_wide_headroom_bytes = std::size_t{64} << 20;
constexpr std::size_t k_max_block_ptrs =
    static_cast<std::size_t>(k_visits) * 9 + k_loop_passes + 4;

int pick_host_width(int draft_count, int rem_ctx, std::span<const int> verify_widths) noexcept {
    if (draft_count <= 0 || rem_ctx < 2 || verify_widths.empty()) return 1;
    const int want = std::min(draft_count + 1, rem_ctx);
    int chosen = 1;
    for (int w : verify_widths) {
        if (w > rem_ctx) break;
        chosen = w;
        if (w >= want) return w;
    }
    return chosen;
}

ctrl::VerifyRecord unpack_verify_record(const MappedControlBlock* host_blk,
                                        std::span<int32_t> round_tokens) noexcept {
    ctrl::VerifyRecord rec{};
    std::memcpy(&rec, &host_blk->verify_record, sizeof(rec));
    for (int i = 0; i < rec.accepted; ++i) {
        round_tokens[static_cast<std::size_t>(i)] = rec.drafts[i];
    }
    round_tokens[static_cast<std::size_t>(rec.accepted)] = rec.next;
    return rec;
}

void build_block_tables(std::vector<const float*>& host_pool, const float** dev_pool_base,
                        const ResidualBlocks& rb, BlockTables& out) {
    auto push = [&](std::initializer_list<const float*> ptrs) -> const float* const* {
        if (ptrs.size() == 0) return nullptr;
        const std::size_t idx = host_pool.size();
        for (const float* p : ptrs) host_pool.push_back(p);
        return dev_pool_base + idx;
    };

    for (int v = 0; v < k_visits; ++v) {
        const auto vu = static_cast<std::size_t>(v);
        const int l = k_visit_plan[vu].layer;
        const int p = k_visit_plan[vu].pass;
        const bool boundary = (l % k_block_layers == 0);
        const float* visit_hid = v == 0                        ? rb.b0
                                 : (l == k_loop_start && p > 0) ? rb.b1
                                 : l == 6                      ? rb.b1
                                 : l == 12                     ? rb.b2[static_cast<std::size_t>(p)]
                                 : l == 18                     ? rb.e[2]
                                                               : rb.hid;

        if (l < 1) {
            out.attn_blocks_dev[vu] = nullptr;
            out.attn_nblocks[vu] = 0;
            out.mlp_blocks_dev[vu] = boundary ? push({visit_hid}) : nullptr;
            out.mlp_nblocks[vu] = boundary ? 1 : 0;
        } else if (l < 7) {
            out.attn_blocks_dev[vu] = push({rb.b0});
            out.attn_nblocks[vu] = 1;
            out.mlp_blocks_dev[vu] = boundary ? push({rb.b0, visit_hid}) : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 2 : 1;
        } else if (l < 13) {
            out.attn_blocks_dev[vu] = push({rb.b0, rb.b1});
            out.attn_nblocks[vu] = 2;
            out.mlp_blocks_dev[vu] =
                boundary ? push({rb.b0, rb.b1, visit_hid}) : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 3 : 2;
        } else if (l < 19) {
            const float* b2p = rb.b2[static_cast<std::size_t>(l < k_loop_end ? p : 2)];
            out.attn_blocks_dev[vu] = push({rb.b0, rb.b1, b2p});
            out.attn_nblocks[vu] = 3;
            out.mlp_blocks_dev[vu] =
                boundary ? push({rb.b0, rb.b1, b2p, visit_hid}) : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 4 : 3;
        } else {
            out.attn_blocks_dev[vu] = push({rb.b0, rb.b1, rb.b2[2], rb.e[2]});
            out.attn_nblocks[vu] = 4;
            out.mlp_blocks_dev[vu] =
                boundary ? push({rb.b0, rb.b1, rb.b2[2], rb.e[2], visit_hid})
                         : out.attn_blocks_dev[vu];
            out.mlp_nblocks[vu] = boundary ? 5 : 4;
        }
    }
    for (int p = 0; p < k_loop_passes; ++p) {
        out.msg_blocks_dev[static_cast<std::size_t>(p)] =
            push({rb.b2[static_cast<std::size_t>(p)]});
    }
    out.final_blocks_dev = push({rb.b0, rb.b1, rb.b2[2], rb.e[2]});
}

void layout_wide_buffers(Bump& b, int max_t, std::size_t scratch_bytes, bool is_sealed,
                         WideVerifyRuntime& w) {
    const auto mt = static_cast<std::size_t>(max_t);
    w.hist_k_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_kv_dim);
    w.hist_v_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_kv_dim);
    w.hist_attn_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_hidden);
    w.hist_mlp_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_hidden);
    w.ring_k_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_sliding_visits) * mt * k_kv_dim);
    w.ring_v_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_sliding_visits) * mt * k_kv_dim);
    if (is_sealed) {
        w.full_k_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_full_visits) * mt * k_kv_dim);
        w.full_v_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_full_visits) * mt * k_kv_dim);
        const std::size_t win_elems =
            static_cast<std::size_t>(k_full_visits) * k_kv_heads * kv::k_seal_ring_tokens *
            k_head_dim;
        w.seal_win_k_base = b.alloc<uint16_t>(win_elems);
        w.seal_win_v_base = b.alloc<uint16_t>(win_elems);
    } else {
        w.full_k_base = nullptr;
        w.full_v_base = nullptr;
        w.seal_win_k_base = nullptr;
        w.seal_win_v_base = nullptr;
    }
    w.xf_dev = b.alloc<uint16_t>(mt * k_hidden);
    w.taps_dev = b.alloc<uint16_t>(mt * k_num_taps * k_hidden);
    w.argmax_dev = b.alloc<int32_t>(mt);
    w.topk_ids_dev = b.alloc<int32_t>(static_cast<std::size_t>(8) * head::pruned::k_max_top_k);
    w.topk_vals_dev = b.alloc<float>(static_cast<std::size_t>(8) * head::pruned::k_max_top_k);
    w.block_ptr_pool_dev = b.alloc<const float*>(k_max_block_ptrs);
    w.scratch_base = b.alloc<std::byte>(scratch_bytes);
    w.scratch_bytes = scratch_bytes;
}

void compact_tree_taps(uint16_t* taps_dev, std::span<const uint8_t> path, int path_len, Stream s) {
    if (taps_dev == nullptr || path_len <= 1) return;
    const std::size_t row_elems = static_cast<std::size_t>(k_num_taps) * k_hidden;
    const std::size_t row_bytes = row_elems * sizeof(uint16_t);
    for (int k = 1; k < path_len; ++k) {
        const int src = static_cast<int>(path[static_cast<std::size_t>(k)]);
        if (src != k) {
            CUDA_CHECK(cudaMemcpyAsync(taps_dev + static_cast<std::size_t>(k) * row_elems,
                                       taps_dev + static_cast<std::size_t>(src) * row_elems,
                                       row_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }
}

}  // namespace

void Inkling2Runtime::emit_greedy_verify_branch(Stream cs, int m,
                                                const draft::Proposal& branch_prop,
                                                int32_t* argmax_dst, bool is_forced,
                                                MappedControlBlock* dev_blk) {
    const DecodeOut& out = scratch_->out(m);
    if (pruned_unembed_.ready && !is_forced) {
        head::pruned::argmax(out.xf, m, pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                             argmax_dst, pruned_unembed_.ws, cs);
        head::verify_accept_greedy(argmax_dst, m, branch_prop, scratch_->accept_result_dev, cs);
    } else {
        if (!is_forced) {
            dense::head(out.xf, m, weights_->unembed, out.logits, cfg_.facts,
                        cfg_.profile.precision.paths, cs);
        }
        const head::SamplingParams greedy_sp{0.0f, 0, 1.0f, 0.0f};
        head::SamplerRng dummy_rng{};
        verify_logits(out.logits, m, branch_prop, greedy_sp, dummy_rng,
                      is_forced ? dev_blk->forced_window : nullptr, scratch_->accept_result_dev,
                      cs);
    }
    const float* hist[4]{};
    hist_ptrs_for(out, hist);
    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, scratch_->pos_dev, 0,
                          &scratch_->accept_result_dev->accepted, 0, m, cs);
}

void Inkling2Runtime::prepare_spec_graphs(bool use_greedy_switch, bool use_tree_spec,
                                          bool use_device_overlap, bool forced,
                                          const ctrl::Widths& widths,
                                          const draft::Proposal& fixed_prop,
                                          draft::Drafter& drafter, MappedControlBlock* dev_blk,
                                          Stream s) {
#if CUDART_VERSION >= 12080
    if (use_greedy_switch &&
        (!scratch_->has_greedy_accept_graph || scratch_->greedy_accept_forced != forced)) {
        scratch_->greedy_accept_graph.reset();
        scratch_->greedy_accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, widths.n,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                ctrl::width_select(&dev_blk->selected_width, widths,
                                   static_cast<ctrl::ConditionalHandle>(h), cs);
            },
            [&](Stream cs, int branch_idx) {
                const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                emit_greedy_verify_branch(cs, m, fixed_prop, scratch_->sampled_dev, forced,
                                          dev_blk);
                ctrl::verify_publish(&dev_blk->selected_width,
                                     &scratch_->accept_result_dev->accepted,
                                     &scratch_->accept_result_dev->next, scratch_->token_dev,
                                     &dev_blk->verify_record, cs);
            });
        scratch_->greedy_accept_forced = forced;
        scratch_->has_greedy_accept_graph = true;
    }

    if (use_tree_spec && !tree_spec_.accept_ready) {
        const auto* tprop =
            static_cast<const kernels::draft::TreeProposal*>(drafter.native_tree_proposal_dev());
        tree_spec_.accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, 5,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                kernels::draft::tree_branch_select(tree_spec_.branch_dev(),
                                                   static_cast<uint64_t>(h), cs);
            },
            [&](Stream cs, int br) {
                const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                const DecodeOut& out = scratch_->out(bm);
                if (br < 3) {
                    draft::Proposal tree_lin_prop = fixed_prop;
                    tree_lin_prop.tokens_dev = tprop->tokens + 1;
                    emit_greedy_verify_branch(cs, bm, tree_lin_prop, tree_spec_.argmax_dev(), false,
                                              dev_blk);
                    kernels::draft::tree_publish_linear(
                        &dev_blk->selected_width, &scratch_->accept_result_dev->accepted,
                        &scratch_->accept_result_dev->next, scratch_->token_dev,
                        static_cast<kernels::draft::TreeAcceptRecord*>(tree_spec_.record_dev_ptr()),
                        cs);
                } else {
                    if (pruned_unembed_.ready) {
                        head::pruned::argmax(out.xf, bm, pruned_unembed_.unpadded_weights,
                                             pruned_unembed_.index, tree_spec_.argmax_dev(),
                                             pruned_unembed_.ws, cs);
                    } else {
                        dense::head(out.xf, bm, weights_->unembed, out.logits, cfg_.facts,
                                    cfg_.profile.precision.paths, cs);
                        nn::Ctx c =
                            nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, cs);
                        nn::Sampler sampler{};
                        head::Workspace hws{};
                        hws.counters = scratch_->head_counters;
                        hws.counter_bytes = scratch_->head_counter_bytes;
                        sampler.argmax(c, {out.logits, bm, k_vocab_unpadded},
                                       tree_spec_.argmax_dev(), k_logits_stride, hws);
                    }
                    kernels::draft::tree_greedy_accept(
                        tprop, bm, tree_spec_.argmax_dev(), drafter.has_taps() ? out.taps : nullptr,
                        &scratch_->accept_result_dev->accepted, &scratch_->accept_result_dev->next,
                        static_cast<kernels::draft::TreeAcceptRecord*>(tree_spec_.record_dev_ptr()),
                        cs);
                }
            });
        tree_spec_.accept_ready = true;
    }
#else
    (void)use_greedy_switch;
    (void)use_tree_spec;
    (void)forced;
    (void)fixed_prop;
    (void)s;
#endif

    if (use_device_overlap) {
        draft::RoundBinding rb{};
        rb.num_widths = widths.n;
        for (int i = 0; i < widths.n; ++i) {
            rb.widths[i] = widths.w[i];
            rb.taps_bf16[i] = scratch_->out(widths.w[i]).taps;
        }
        rb.width_dev = &dev_blk->selected_width;
        rb.accepted_dev = &scratch_->accept_result_dev->accepted;
        rb.next_greedy_dev = &scratch_->accept_result_dev->next;
        rb.next_sampled_dev = &scratch_->accept_result_dev->next;
        if (!drafter.has_round_binding(rb)) {
            drafter.bind_round(rb, capture_stream_.get());
        }
    }
}

void Inkling2Runtime::ensure_dflash_tree(Stream s) {
    if (dflash_tree_.ready) return;
    Bump b = Bump::measure();
    (void)b.alloc<int32_t>(kernels::k_max_tree_nodes);
    (void)b.alloc<int32_t>(static_cast<std::size_t>(kernels::k_max_tree_nodes) *
                           head::pruned::k_max_top_k);
    (void)b.alloc<float>(static_cast<std::size_t>(kernels::k_max_tree_nodes) *
                         head::pruned::k_max_top_k);
    (void)b.alloc<DFlashTreeOut>(1);
    const std::size_t dev_bytes = b.used_bytes(k_wide_align_bytes);
    dflash_tree_.dev_buf = cuda::DeviceBuffer(dev_bytes);
    CUDA_CHECK(cudaMemsetAsync(dflash_tree_.dev_buf.data(), 0, dev_bytes, s));

    Bump bd = Bump::over(dflash_tree_.dev_buf.data(), dev_bytes);
    dflash_tree_.argmax_dev = bd.alloc<int32_t>(kernels::k_max_tree_nodes);
    dflash_tree_.topk_ids_dev = bd.alloc<int32_t>(
        static_cast<std::size_t>(kernels::k_max_tree_nodes) * head::pruned::k_max_top_k);
    dflash_tree_.topk_vals_dev = bd.alloc<float>(
        static_cast<std::size_t>(kernels::k_max_tree_nodes) * head::pruned::k_max_top_k);
    dflash_tree_.out_dev = bd.alloc<DFlashTreeOut>(1);

    const std::size_t host_bytes = math::align_up(sizeof(DFlashTreeOut), k_wide_align_bytes);
    auto pin = cuda::try_pin(host_bytes);
    if (!pin) {
        perf::state().note("unpinned_host", "inkling2: dflash2 tree host staging fell back to pageable");
    }
    dflash_tree_.host_pinned = static_cast<bool>(pin);
    dflash_tree_.host_buf = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
    std::memset(dflash_tree_.host_buf.data(), 0, host_bytes);
    dflash_tree_.out_host = reinterpret_cast<DFlashTreeOut*>(dflash_tree_.host_buf.data());
    dflash_tree_.fork_event = cuda::Event::create();
    dflash_tree_.join_event = cuda::Event::create();
    dflash_tree_.ready = true;
}

void Inkling2Runtime::verify_dflash_tree_round(const kernels::TreeSpec* tree_spec_dev,
                                               bool is_greedy, bool record_taps,
                                               const head::SamplingParams& sp,
                                               head::SamplerRng& rng, Stream s, int& acc_out,
                                               std::span<int32_t> round_tokens,
                                               std::array<uint8_t, 8>& round_path) {
    ensure_dflash_tree(s);
    constexpr int k_m = kernels::k_max_tree_nodes;
    const DecodeOut& out8 = scratch_->out(k_m);
    const bool use_pruned = pruned_unembed_.ready;
    const bool copy_in_graph = is_greedy && dflash_tree_.host_pinned;

    auto emit = [&] {
        dense::widen_ids(tree_spec_dev->tokens, k_m, scratch_->token_dev,
                         k_image_placeholder_token_id, s);
        ctrl::verify_save(state_->control_ptrs(), scratch_->backup, scratch_->pos_dev, 0, k_m, s);
        run_decode(k_m, scratch_->pos_dev, true, record_taps, s, tree_spec_dev->attn_mask,
                   tree_spec_dev->depth, !use_pruned);
        if (is_greedy) {
            if (use_pruned) {
                head::pruned::argmax(out8.xf, k_m, pruned_unembed_.unpadded_weights,
                                     pruned_unembed_.index, dflash_tree_.argmax_dev,
                                     pruned_unembed_.ws, s);
            } else {
                nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
                nn::Sampler sampler{};
                head::Workspace hws{};
                hws.counters = scratch_->head_counters;
                hws.counter_bytes = scratch_->head_counter_bytes;
                sampler.argmax(c, {out8.logits, k_m, k_vocab_unpadded}, dflash_tree_.argmax_dev,
                               k_logits_stride, hws);
            }
            head::verify_accept_tree_greedy(dflash_tree_.argmax_dev, tree_spec_dev,
                                            &dflash_tree_.out_dev->accept,
                                            &dflash_tree_.out_dev->commit,
                                            dflash_tree_.out_dev->emitted, s);
            if (copy_in_graph) {
                CUDA_CHECK(cudaMemcpyAsync(dflash_tree_.out_host, dflash_tree_.out_dev,
                                           sizeof(DFlashTreeOut), cudaMemcpyDeviceToHost, s));
            }
        } else {
            head::pruned::topk(out8.xf, k_m, sp.top_k, pruned_unembed_.unpadded_weights,
                               pruned_unembed_.index, dflash_tree_.topk_ids_dev,
                               dflash_tree_.topk_vals_dev, pruned_unembed_.ws, s, nullptr, true);
        }
    };

    const bool warmed_ok = dflash_tree_.warmed && (dflash_tree_.warmed_kv == state_->kv_format);
    if (cfg_.use_cuda_graphs && warmed_ok) {
        const DFlashTreeGraphKey key{
            .tree_spec_dev = tree_spec_dev,
            .pruned_ws = use_pruned ? pruned_unembed_.ws.scratch : nullptr,
            .top_k = is_greedy ? 0 : sp.top_k,
            .max_ctx_tokens = state_->max_ctx_tokens,
            .kv_format = state_->kv_format,
            .is_greedy = is_greedy,
            .record_taps = record_taps,
        };
        const model::GraphCaptureResult res =
            model::capture_or_replay(dflash_tree_.graphs, key, s, emit);
        if (res.status == model::GraphReplay::fallback) {
            perf::state().note("dflash_tree_graph_fallback",
                               res.error ? res.error : "dflash2 tree graph capture failed");
            emit();
        }
    } else {
        emit();
        dflash_tree_.warmed = true;
        dflash_tree_.warmed_kv = state_->kv_format;
    }

    if (!is_greedy) {
        head::SamplingParams sp_topk = sp;
        sp_topk.softcap = k_logit_softcap;
        head::verify_accept_tree_topk(dflash_tree_.topk_ids_dev, dflash_tree_.topk_vals_dev,
                                      sp.top_k, tree_spec_dev, sp_topk, rng.seed, rng.counter,
                                      &dflash_tree_.out_dev->accept, &dflash_tree_.out_dev->commit,
                                      dflash_tree_.out_dev->emitted, s);
    }

    if (!copy_in_graph) {
        CUDA_CHECK(cudaMemcpyAsync(dflash_tree_.out_host, dflash_tree_.out_dev,
                                   sizeof(DFlashTreeOut), cudaMemcpyDeviceToHost, s));
    }
    cuda::sync_download(s);

    acc_out = std::clamp(dflash_tree_.out_host->accept.accepted, 0, k_m - 1);
    if (!is_greedy) {
        rng.counter += static_cast<uint64_t>(acc_out + 1);
    }
    const int path_len = std::clamp(dflash_tree_.out_host->commit.count, 1, k_m);
    for (int k = 0; k < path_len; ++k) {
        round_path[static_cast<std::size_t>(k)] =
            static_cast<uint8_t>(dflash_tree_.out_host->commit.path[k]);
    }
    for (int k = 0; k <= acc_out; ++k) {
        round_tokens[static_cast<std::size_t>(k)] = dflash_tree_.out_host->emitted[k];
    }
}

void Inkling2Runtime::wide_visit_attn(
    nn::Ctx& c, int v, int l, int p, int t_len, int pos0, int kpos_rows, const Layer& layer,
    const ResidualBlocks& rb, const BlockTables* bt, const float* part, const float* y2, float* hid,
    const float* base, const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
    bool record_taps, int& tap, uint16_t* taps, float* msgs_buf, float* y,
    const nn::Workspace& blas_ws, const gpu::Paths& paths, const gpu::Paths& no_pdl_paths) {
    auto attn_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const std::size_t slab = static_cast<std::size_t>(t_len) * k_hidden;
    const float* attn_q = l > 0 ? layer.attn_query : nullptr;
    const int attn_nq = l > 0 ? layer.attn_query_count : 1;
    float* partial_out = hid != base ? hid : nullptr;

    const int r_rows = proj_rows(layer.full);
    const bool single = !layer.full && !msgs;
    auto proj = c.alloc<uint16_t>(t_len, r_rows);

    {
        auto proj_scope = c.scope();
        auto xin = c.alloc<uint16_t>((single ? 1 : 3) * t_len, k_hidden);
        if (msgs) {
            auto mixf = c.alloc<float>(3 * t_len, k_hidden);
            if (!c.is_measuring()) {
                const int i = l - k_loop_start;
                const auto pm1 = static_cast<std::size_t>(p - 1);
                const float* src_base = i == 0 ? part : rb.e[pm1];
                const float* src_write = i == 0 ? y2 : nullptr;
                dense::Mix msg_mix = make_mix_args(
                    t_len, bt->msg_blocks_dev[pm1], 1, src_base, src_write, prev_mlp_edit,
                    i == 0 ? rb.e[pm1] : nullptr,
                    weights_->message_queries + static_cast<std::size_t>(i) * 4 * k_hidden, 4,
                    nullptr, nullptr, msgs_buf);
                if (i == 0) write = nullptr;
                dense::Mix attn_mix = make_mix_args(
                    t_len, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                    prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr, mixf.data);
                dense::mix_pair(attn_mix, msg_mix, no_pdl_paths, c.stream);
            }
            dense::GateRows grows{};
            for (int g = 0; g < 3; ++g) {
                grows.h[g] = mixf.data + (layer.full ? static_cast<std::size_t>(g) : 0u) * slab;
                grows.msg[g] = msgs_buf + static_cast<std::size_t>(g) * slab;
            }
            prefill_gates(c, grows, 3, t_len, layer.qkv_gate_down, layer.qkv_gate_forget,
                          layer.qkv_gate_gain, layer.attn_norm3, xin.data, blas_ws);
        } else if (!c.is_measuring()) {
            dense::Mix ap = make_mix_args(t_len, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu],
                                          base, write, prev_mlp_edit, partial_out, attn_q, attn_nq,
                                          layer.attn_norm3, xin.data, nullptr);
            dense::block_residual_prefill(ap, c.stream);
        }

        if (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]) {
            if (record_taps && !c.is_measuring()) {
                dense::store_tap(hid, t_len, taps + static_cast<std::size_t>(tap) * k_hidden,
                                 static_cast<int64_t>(k_num_taps) * k_hidden, c.stream);
            }
            ++tap;
        }

        constexpr DensePart k_wproj_parts[5] = {
            {k_seg_begin[seg_index(Seg::q)], k_seg_begin[seg_index(Seg::k)], 0},
            {k_seg_begin[seg_index(Seg::k)], k_seg_begin[seg_index(Seg::v)], 1},
            {k_seg_begin[seg_index(Seg::v)], k_seg_begin[seg_index(Seg::k_dyn)], 2},
            {k_seg_begin[seg_index(Seg::k_dyn)], k_seg_begin[seg_index(Seg::v_dyn)], 1},
            {k_seg_begin[seg_index(Seg::v_dyn)], k_seg_begin[k_num_segs], 2},
        };
        const DensePart single_part{0, r_rows, 0};
        const int n_wproj_parts = single ? 1 : (layer.full ? 5 : 3);
        run_dense_prefill(c, layer.wproj, xin.data, single ? 1 : 3, proj.data, r_rows, t_len,
                          single ? &single_part : k_wproj_parts, n_wproj_parts, !single,
                          blas_ws.data, blas_ws.bytes);
    }

    auto attn_out = c.alloc<uint16_t>(t_len, k_q_heads * k_head_dim);
    {
        auto fa_scope = c.scope();
        auto q = c.alloc<uint16_t>(t_len, k_q_heads * k_head_dim);
        auto rel16 = c.alloc<uint16_t>(t_len, k_q_heads * k_d_rel);
        const bool packed_lb = layer.full && kv::is_low_bit(state_->kv_format);
        const bool need_kv_rows = !layer.full || packed_lb;
        const int kv_rows = !layer.full ? kpos_rows : t_len;
        auto krows = need_kv_rows ? c.alloc<uint16_t>(kv_rows, k_kv_dim) : nn::Tensor<uint16_t>{};
        auto vrows = need_kv_rows ? c.alloc<uint16_t>(kv_rows, k_kv_dim) : nn::Tensor<uint16_t>{};
        auto kpos = !layer.full ? c.alloc<int32_t>(kpos_rows, 1) : nn::Tensor<int32_t>{};
        auto bounds = !layer.full
                          ? c.alloc_ws(static_cast<std::size_t>(
                                           kpos_rows / attn::k_prefill_key_tile) *
                                       16)
                          : nn::Workspace{};

        if (!c.is_measuring()) {
            const std::size_t kv_row_bytes = static_cast<std::size_t>(k_kv_dim) * sizeof(uint16_t);
            const std::size_t proj_pitch_bytes = static_cast<std::size_t>(r_rows) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpy2DAsync(wide_.hist_k(v), kv_row_bytes,
                                         proj.data + k_seg_begin[seg_index(Seg::k)],
                                         proj_pitch_bytes, kv_row_bytes,
                                         static_cast<std::size_t>(t_len),
                                         cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemcpy2DAsync(wide_.hist_v(v), kv_row_bytes,
                                         proj.data + k_seg_begin[seg_index(Seg::v)],
                                         proj_pitch_bytes, kv_row_bytes,
                                         static_cast<std::size_t>(t_len),
                                         cudaMemcpyDeviceToDevice, c.stream));

            if (!layer.full) {
                const int tail_rows = kpos_rows - (k_window + t_len);
                if (tail_rows > 0) {
                    const std::size_t tail_off =
                        static_cast<std::size_t>(k_window + t_len) * k_kv_dim;
                    const std::size_t tail_bytes =
                        static_cast<std::size_t>(tail_rows) * k_kv_dim * sizeof(uint16_t);
                    CUDA_CHECK(cudaMemsetAsync(krows.data + tail_off, 0, tail_bytes, c.stream));
                    CUDA_CHECK(cudaMemsetAsync(vrows.data + tail_off, 0, tail_bytes, c.stream));
                }
            }

            attn::Prep ap{};
            ap.proj = proj.data;
            ap.proj_ld = r_rows;
            ap.tokens = t_len;
            ap.pos0 = pos0;
            ap.full = layer.full;
            ap.q_scale = layer.q_scale;
            ap.r_scale = layer.r_scale;
            ap.k_conv = layer.full ? layer.k_static : layer.k_conv;
            ap.v_conv = layer.full ? layer.v_static : layer.v_conv;
            ap.conv_k_state = state_->conv_k_at(v);
            ap.conv_v_state = state_->conv_v_at(v);
            ap.q_out = q.data;
            ap.rel_out = rel16.data;

            attn::Prefill at{};
            at.q = q.data;
            at.tokens = t_len;
            at.pos0 = pos0;
            at.proj = proj.data;
            at.proj_ld = r_rows;
            at.out = attn_out.data;

            if (packed_lb) {
                const int fi = k_full_index[vu];
                const auto fiu = static_cast<std::size_t>(fi);
                ap.k_out = krows.data;
                ap.v_out = vrows.data;
                ap.out_fp8 = false;
                attn::prep(ap, c.stream);
                if (kv::is_sealed(state_->kv_format)) {
                    const std::size_t full_bytes =
                        static_cast<std::size_t>(t_len) * k_kv_dim * sizeof(uint16_t);
                    CUDA_CHECK(cudaMemcpyAsync(wide_.full_k(fi), krows.data, full_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                    CUDA_CHECK(cudaMemcpyAsync(wide_.full_v(fi), vrows.data, full_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
                attn::pack_kv(state_->kv_cache_view(), fi, krows.data, vrows.data, t_len, pos0,
                              c.stream);
                at.k = state_->k_full[fiu];
                at.v = state_->v_full[fiu];
                at.aux = state_->aux_full[fiu];
                if (kv::is_sealed(state_->kv_format)) {
                    at.k_sink = state_->k_sink_at(fi);
                    at.v_sink = state_->v_sink_at(fi);
                    at.k_win = state_->k_win_at(fi);
                    at.v_win = state_->v_win_at(fi);
                }
                at.format = state_->kv_format;
                at.kv_len = pos0 + t_len;
                at.window = 0;
            } else if (layer.full) {
                const auto fi = static_cast<std::size_t>(k_full_index[vu]);
                const bool fp8 = state_->kv_format == kv::Format::fp8;
                const std::size_t off =
                    static_cast<std::size_t>(pos0) * k_kv_dim * (fp8 ? 1u : 2u);
                ap.k_out = static_cast<std::byte*>(state_->k_full[fi]) + off;
                ap.v_out = static_cast<std::byte*>(state_->v_full[fi]) + off;
                ap.out_fp8 = fp8;
                attn::prep(ap, c.stream);
                at.k = state_->k_full[fi];
                at.v = state_->v_full[fi];
                at.format = state_->kv_format;
                at.kv_len = pos0 + t_len;
                at.window = 0;
            } else {
                const int ri = k_ring_index[vu];
                uint16_t* k_ring = state_->k_ring_at(ri);
                uint16_t* v_ring = state_->v_ring_at(ri);
                int64_t* rpos = state_->ring_pos_at(ri);
                attn::ring_gather(k_ring, v_ring, rpos, pos0, t_len, krows.data, vrows.data,
                                  kpos.data, kpos_rows, c.stream);
                uint16_t* const new_k = krows.data + static_cast<std::size_t>(k_window) * k_kv_dim;
                uint16_t* const new_v = vrows.data + static_cast<std::size_t>(k_window) * k_kv_dim;
                ap.k_out = new_k;
                ap.v_out = new_v;
                ap.out_fp8 = false;
                attn::prep(ap, c.stream);
                const std::size_t ring_bytes =
                    static_cast<std::size_t>(t_len) * k_kv_dim * sizeof(uint16_t);
                CUDA_CHECK(cudaMemcpyAsync(wide_.ring_k(ri), new_k, ring_bytes,
                                           cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(wide_.ring_v(ri), new_v, ring_bytes,
                                           cudaMemcpyDeviceToDevice, c.stream));
                attn::key_tile_bounds(kpos.data, k_window + t_len, bounds.data, c.stream);
                at.k = krows.data;
                at.v = vrows.data;
                at.format = kv::Format::bf16;
                at.kpos = kpos.data;
                at.bounds = bounds.data;
                at.kv_len = k_window + t_len;
                at.window = k_window;
            }

            at.rel = rel16.data;
            at.rel_proj = layer.rel_proj;
            gpu::Paths attn_paths = paths;
            attn_paths.sliding_prefill = gpu::SlidingPrefillPath::whole_chunk;
            attn::prefill(at, cfg_.facts, attn_paths, c.stream);
        }
    }

    auto wo_out = c.alloc<uint16_t>(t_len, k_hidden);
    const DensePart wo_part{0, k_hidden, 0};
    run_dense_prefill(c, layer.wo, attn_out.data, 1, wo_out.data, k_hidden, t_len, &wo_part, 1,
                      false, blas_ws.data, blas_ws.bytes);
    if (!c.is_measuring()) {
        dense::static_conv(wo_out.data, k_hidden, t_len, k_hidden, layer.attn_conv,
                           state_->conv_attn_at(v), y, c.stream);
        CUDA_CHECK(cudaMemcpyAsync(wide_.hist_attn(v), wo_out.data,
                                   static_cast<std::size_t>(t_len) * k_hidden * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, c.stream));
    }
}

void Inkling2Runtime::wide_visit_moe(nn::Ctx& c, int v, int t_len, const Layer& layer,
                                     const BlockTables* bt, const float* hid, bool boundary,
                                     bool msgs, const float* msgs_buf, const float* y, float* part,
                                     float* y2, const nn::Workspace& blas_ws,
                                     const gpu::Paths& paths) {
    auto mlp_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const std::size_t slab = static_cast<std::size_t>(t_len) * k_hidden;
    auto xm = c.alloc<__nv_bfloat16>(t_len, k_hidden);
    const float* mbase = boundary ? nullptr : hid;
    if (msgs) {
        auto mixm = c.alloc<float>(t_len, k_hidden);
        if (!c.is_measuring()) {
            dense::Mix mp = make_mix_args(t_len, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase,
                                          y, edit_.attn_at(v), part, layer.mlp_query, 1, nullptr,
                                          nullptr, mixm.data);
            dense::block_residual_prefill(mp, c.stream);
        }
        dense::GateRows grows{};
        grows.h[0] = mixm.data;
        grows.msg[0] = msgs_buf + 3 * slab;
        prefill_gates(c, grows, 1, t_len, layer.mlp1_gate_down, layer.mlp1_gate_forget,
                      layer.mlp1_gate_gain, layer.mlp_norm, reinterpret_cast<uint16_t*>(xm.data),
                      blas_ws);
    } else if (!c.is_measuring()) {
        dense::Mix mp = make_mix_args(t_len, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y,
                                      edit_.attn_at(v), part, layer.mlp_query, 1, layer.mlp_norm,
                                      xm.data, nullptr);
        dense::block_residual_prefill(mp, c.stream);
    }

    auto router_logits = c.alloc<float>(t_len, k_experts);
    auto moe_sum = c.alloc<__nv_bfloat16>(t_len, k_hidden);
    if (!c.is_measuring()) {
        blas::bf16_gemm(xm.data, k_hidden, layer.router_bf16, k_hidden, router_logits.data,
                        k_experts, true, t_len, k_experts, k_hidden, blas_ws.data, blas_ws.bytes,
                        c.stream, paths.prefill_gemm, cfg_.facts.sms);
    }
    nn::MoE moe_layer{};
    moe_layer.experts = layer.experts;
    moe_layer.lora = layer.experts_lora.empty() ? nullptr : &layer.experts_lora;
    moe_layer.router_w = reinterpret_cast<const __nv_bfloat16*>(layer.router_bf16);
    moe_layer.router_bias = layer.router_bias;
    moe_layer.facts = &cfg_.facts;
    moe_layer.paths = &paths;
    moe_layer.prefill(c, xm, router_logits.data, moe_sum);
    if (!c.is_measuring()) {
        dense::static_conv(reinterpret_cast<const uint16_t*>(moe_sum.data), k_hidden, t_len,
                           k_hidden, layer.mlp_conv, state_->conv_mlp_at(v), y2, c.stream);
        CUDA_CHECK(cudaMemcpyAsync(wide_.hist_mlp(v), moe_sum.data,
                                   static_cast<std::size_t>(t_len) * k_hidden * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, c.stream));
    }
}

void Inkling2Runtime::wide_pass(nn::Ctx& c, int max_t, int t_len, int pos0, bool record_taps,
                                std::span<const int32_t> batch_tokens) {
    const ResidualBlocks rb = alloc_residual_blocks(c, max_t);
    auto part = c.alloc<float>(t_len, k_hidden);
    auto y = c.alloc<float>(t_len, k_hidden);
    auto y2 = c.alloc<float>(t_len, k_hidden);
    auto blas_ws = c.alloc_ws(blas::k_default_workspace_bytes);

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    gpu::Paths no_pdl_paths = paths;
    no_pdl_paths.pdl = gpu::PdlMode::off;

    const std::vector<ChunkImageSpan> empty_imgs;
    prefill_embed_chunk(c, t_len, rb, empty_imgs, batch_tokens, no_pdl_paths);

    const BlockTables* bt = c.is_measuring() ? nullptr : &wide_.tables;
    const int kpos_rows = math::align_up(k_window + t_len, attn::k_prefill_key_tile);
    SEPPIA_CHECK(kpos_rows / attn::k_prefill_key_tile <= attn::k_prefill_max_tiles,
                 "inkling2::wide_pass: t_len exceeds attention key-tile limit");

    if (!c.is_measuring() && wide_.is_sealed) {
        const std::size_t win_bytes =
            static_cast<std::size_t>(k_full_visits) * kv::seal_win_visit_bytes();
        CUDA_CHECK(cudaMemcpyAsync(wide_.seal_win_k_base, state_->k_win_full, win_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
        CUDA_CHECK(cudaMemcpyAsync(wide_.seal_win_v_base, state_->v_win_full, win_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
    }

    int prev_v = -1;
    int tap = 0;

    for (int v = 0; v < k_visits; ++v) {
        auto visit_scope = c.scope();
        const auto vu = static_cast<std::size_t>(v);
        const int l = k_visit_plan[vu].layer;
        const int p = k_visit_plan[vu].pass;
        const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
        const bool msgs = layer.loop && p > 0;
        const bool boundary = (l % k_block_layers == 0);

        auto [hid, base, write] = visit_inputs(rb, part.data, y2.data, v, l, p);
        const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};
        auto msgs_buf = msgs ? c.alloc<float>(4 * t_len, k_hidden) : nn::Tensor<float>{};

        wide_visit_attn(c, v, l, p, t_len, pos0, kpos_rows, layer, rb, bt, part.data, y2.data, hid,
                        base, write, prev_mlp_edit, msgs, record_taps, tap, wide_.taps_dev,
                        msgs_buf.data, y.data, blas_ws, paths, no_pdl_paths);
        wide_visit_moe(c, v, t_len, layer, bt, hid, boundary, msgs, msgs_buf.data, y.data,
                       part.data, y2.data, blas_ws, paths);
        prev_v = v;
    }

    if (c.is_measuring()) return;

    dense::Mix fp = make_mix_args(t_len, bt->final_blocks_dev, 4, part.data, y2.data,
                                  edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                  weights_->final_norm, wide_.xf_dev, nullptr);
    dense::block_residual_prefill(fp, c.stream);

    if (record_taps) {
        CUDA_CHECK(cudaMemcpy2DAsync(
            wide_.taps_dev + static_cast<std::size_t>(k_num_taps - 1) * k_hidden,
            static_cast<std::size_t>(k_num_taps) * k_hidden * sizeof(uint16_t), wide_.xf_dev,
            static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
            static_cast<std::size_t>(k_hidden) * sizeof(uint16_t), static_cast<std::size_t>(t_len),
            cudaMemcpyDeviceToDevice, c.stream));
    }
}

std::size_t Inkling2Runtime::measure_wide_scratch(int max_t) {
    nn::Ctx m = nn::Ctx::measure();
    wide_pass(m, max_t, max_t, 1, cfg_.enable_spec, {});
    return math::align_up(m.total_bytes(), k_wide_align_bytes);
}

bool Inkling2Runtime::ensure_wide_verify(Stream s) {
    if (wide_.initialized) return wide_.max_tokens > 0;
    wide_.initialized = true;
    wide_.is_sealed = kv::is_sealed(state_->kv_format);

    const int chunk_cap =
        std::min(draft::k_suffix_wide_max_tokens + 1, scratch_->max_prefill_chunk);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    int chosen_t = 0;
    std::size_t chosen_scratch = 0;
    std::size_t chosen_total = 0;
    for (int cand : {128, 64, 32, 16}) {
        if (cand > chunk_cap) continue;
        const std::size_t sc_bytes = measure_wide_scratch(cand);
        Bump b = Bump::measure();
        WideVerifyRuntime probe{};
        layout_wide_buffers(b, cand, sc_bytes, wide_.is_sealed, probe);
        const std::size_t need = b.used_bytes(k_wide_align_bytes);
        if (free_bytes >= need + k_wide_headroom_bytes) {
            chosen_t = cand;
            chosen_scratch = sc_bytes;
            chosen_total = need;
            break;
        }
    }

    if (chosen_t == 0) {
        perf::state().note("wide_verify_oom",
                           "inkling2: insufficient free VRAM for wide suffix verify buffers");
        wide_.max_tokens = 0;
        return false;
    }

    wide_.max_tokens = chosen_t;
    wide_.dev_buf = cuda::DeviceBuffer(chosen_total);
    CUDA_CHECK(cudaMemsetAsync(wide_.dev_buf.data(), 0, chosen_total, s));

    Bump bd = Bump::over(wide_.dev_buf.data(), chosen_total);
    layout_wide_buffers(bd, chosen_t, chosen_scratch, wide_.is_sealed, wide_);
    SEPPIA_CHECK(
        static_cast<std::size_t>(reinterpret_cast<const std::byte*>(wide_.ring_k_base) -
                                 static_cast<const std::byte*>(wide_.dev_buf.data())) >=
            static_cast<std::size_t>(k_window) * k_kv_dim * sizeof(uint16_t),
        "inkling2::ensure_wide_verify: ring_k prefix too small for ring_update");

    std::vector<const float*> host_ptrs;
    host_ptrs.reserve(k_max_block_ptrs);
    {
        nn::Ctx c = nn::Ctx::over(wide_.scratch_base, wide_.scratch_bytes, nullptr);
        const ResidualBlocks rb = alloc_residual_blocks(c, chosen_t);
        build_block_tables(host_ptrs, wide_.block_ptr_pool_dev, rb, wide_.tables);
    }
    SEPPIA_CHECK(host_ptrs.size() <= k_max_block_ptrs,
                 "inkling2::ensure_wide_verify: block pointer pool overflow");
    CUDA_CHECK(cudaMemcpyAsync(wide_.block_ptr_pool_dev, host_ptrs.data(),
                               host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice, s));
    cuda::sync_setup(s);

    const std::size_t host_bytes =
        math::align_up(static_cast<std::size_t>(chosen_t) * sizeof(int32_t), k_wide_align_bytes);
    auto pin = cuda::try_pin(host_bytes);
    if (!pin) {
        perf::state().note("unpinned_host", "inkling2: wide verify host results fell back to pageable");
    }
    wide_.host_buf = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
    wide_.results_host = reinterpret_cast<int32_t*>(wide_.host_buf.data());
    return true;
}

void Inkling2Runtime::verify_wide_round(std::span<const int32_t> batch_tokens, int pos0,
                                        bool record_taps, bool is_greedy, bool use_pruned_topk,
                                        const head::SamplingParams& sp, head::SamplerRng& rng,
                                        const LogitModifier& modifier, TokenConstraint* constraint,
                                        draft::Drafter& drafter, Stream s, int& acc_out,
                                        int32_t& next_tok_out) {
    const int m = static_cast<int>(batch_tokens.size());
    const int k_draft = m - 1;
    SEPPIA_CHECK(m >= 16 && m <= wide_.max_tokens, "inkling2::verify_wide_round: invalid batch size");

    nn::Ctx c = nn::Ctx::over(wide_.scratch_base, wide_.scratch_bytes, s);
    wide_pass(c, wide_.max_tokens, m, pos0, record_taps, batch_tokens);

    const bool constrain_active = (constraint != nullptr && constraint->is_active());
    const bool fast_greedy =
        is_greedy && !modifier.is_active() && !constrain_active && pruned_unembed_.ready;
    const bool fast_topk =
        !is_greedy && !modifier.is_active() && !constrain_active && use_pruned_topk;
    const uint64_t rng_start = rng.counter;
    const int c_mark = constrain_active ? constraint->checkpoint() : 0;

    acc_out = 0;
    next_tok_out = 0;

    if (fast_greedy || fast_topk) {
        head::SamplingParams sp_topk = sp;
        sp_topk.softcap = k_logit_softcap;
        for (int off = 0; off < m; off += 8) {
            const int slice_m = std::min(8, m - off);
            const uint16_t* const xf_slice = wide_.xf_dev + static_cast<std::size_t>(off) * k_hidden;
            if (fast_greedy) {
                head::pruned::argmax(xf_slice, slice_m, pruned_unembed_.unpadded_weights,
                                     pruned_unembed_.index, wide_.argmax_dev + off,
                                     pruned_unembed_.ws, s);
            } else {
                head::pruned::topk(xf_slice, slice_m, sp.top_k, pruned_unembed_.unpadded_weights,
                                   pruned_unembed_.index, wide_.topk_ids_dev, wide_.topk_vals_dev,
                                   pruned_unembed_.ws, s, nullptr, true);
                head::SamplerRng slice_rng{rng.seed, rng_start + static_cast<uint64_t>(off)};
                head::sample_topk(wide_.topk_ids_dev, wide_.topk_vals_dev, slice_m, sp.top_k,
                                  sp_topk, slice_rng, wide_.argmax_dev + off, s);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(wide_.results_host, wide_.argmax_dev,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);

        for (int r = 0; r < m; ++r) {
            const int32_t target_tok = wide_.results_host[r];
            if (r < k_draft) {
                if (target_tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                    acc_out = r + 1;
                } else {
                    next_tok_out = target_tok;
                    break;
                }
            } else {
                next_tok_out = target_tok;
            }
        }
    } else {
        const DecodeOut& out8 = scratch_->out(8);
        const BitmaskBuf bm{scratch_->bitmask_rows_host, scratch_->bitmask_dev,
                            scratch_->bitmask_words, scratch_->bitmask_stride_words};
        head::Workspace hws{};
        hws.counters = scratch_->head_counters;
        hws.counter_bytes = scratch_->head_counter_bytes;
        nn::Sampler sampler{sp};
        bool mismatch = false;
        for (int off = 0; off < m && !mismatch; off += 8) {
            const int slice_m = std::min(8, m - off);
            const uint16_t* const xf_slice = wide_.xf_dev + static_cast<std::size_t>(off) * k_hidden;
            dense::head(xf_slice, slice_m, weights_->unembed, out8.logits, cfg_.facts,
                        cfg_.profile.precision.paths, s);
            const float* slice_logits =
                modifier.apply(out8.logits, out8.logits, nullptr, slice_m, k_logits_stride, s);
            if (constrain_active) {
                const std::span<const int32_t> slice_draft =
                    slice_m > 1 ? batch_tokens.subspan(static_cast<std::size_t>(off + 1),
                                                       static_cast<std::size_t>(slice_m - 1))
                                : std::span<const int32_t>{};
                apply_batch_bitmask(bm, out8.logits, k_vocab_unpadded, k_logits_stride, slice_draft,
                                    constraint, s);
                slice_logits = out8.logits;
            }
            nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
            if (is_greedy) {
                sampler.argmax(hc, {slice_logits, slice_m, k_vocab_unpadded}, wide_.argmax_dev,
                               k_logits_stride, hws);
            } else {
                head::SamplerRng slice_rng{rng.seed, rng_start + static_cast<uint64_t>(off)};
                for (int j = 0; j < slice_m; ++j) {
                    sampler.sample(
                        hc,
                        {slice_logits + static_cast<std::size_t>(j) * k_logits_stride, 1,
                         k_vocab_unpadded},
                        slice_rng, wide_.argmax_dev + j, k_logits_stride, hws);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(wide_.results_host, wide_.argmax_dev,
                                       static_cast<std::size_t>(slice_m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);

            for (int j = 0; j < slice_m; ++j) {
                const int r = off + j;
                const int32_t target_tok = wide_.results_host[j];
                if (r < k_draft) {
                    if (target_tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                        acc_out = r + 1;
                    } else {
                        next_tok_out = target_tok;
                        mismatch = true;
                        break;
                    }
                } else {
                    next_tok_out = target_tok;
                }
            }
            if (!mismatch && constrain_active && off + slice_m < m) {
                for (int j = 0; j < slice_m; ++j) {
                    constraint->accept(batch_tokens[static_cast<std::size_t>(off + j + 1)]);
                }
            }
        }
    }

    if (!is_greedy) {
        rng.counter = rng_start + static_cast<uint64_t>(acc_out + 1);
    }
    if (constrain_active) constraint->rollback_to(c_mark);
    drafter.on_wide_round(k_draft, acc_out);
}

void Inkling2Runtime::commit_wide_state(int pos0, int t_len, int commit_len, Stream s) {
    SEPPIA_CHECK(commit_len >= 1 && commit_len <= t_len,
                 "inkling2::commit_wide_state: commit_len out of range");
    for (int v = 0; v < k_visits; ++v) {
        dense::conv_state_update(state_->conv_k_at(v), wide_.hist_k(v), k_kv_dim, commit_len,
                                 k_kv_dim, s);
        dense::conv_state_update(state_->conv_v_at(v), wide_.hist_v(v), k_kv_dim, commit_len,
                                 k_kv_dim, s);
        dense::conv_state_update(state_->conv_attn_at(v), wide_.hist_attn(v), k_hidden, commit_len,
                                 k_hidden, s);
        dense::conv_state_update(state_->conv_mlp_at(v), wide_.hist_mlp(v), k_hidden, commit_len,
                                 k_hidden, s);
    }

    const std::size_t ring_bias = static_cast<std::size_t>(k_window) * k_kv_dim;
    for (int ri = 0; ri < k_sliding_visits; ++ri) {
        attn::ring_update(wide_.ring_k(ri) - ring_bias, wide_.ring_v(ri) - ring_bias, pos0,
                          commit_len, state_->k_ring_at(ri), state_->v_ring_at(ri),
                          state_->ring_pos_at(ri), s);
    }

    if (wide_.is_sealed && commit_len < t_len) {
        const std::size_t win_bytes =
            static_cast<std::size_t>(k_full_visits) * kv::seal_win_visit_bytes();
        CUDA_CHECK(cudaMemcpyAsync(state_->k_win_full, wide_.seal_win_k_base, win_bytes,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->v_win_full, wide_.seal_win_v_base, win_bytes,
                                   cudaMemcpyDeviceToDevice, s));
        const kv::CacheView kv_view = state_->kv_cache_view();
        for (int fi = 0; fi < k_full_visits; ++fi) {
            attn::pack_kv(kv_view, fi, wide_.full_k(fi), wide_.full_v(fi), commit_len, pos0, s);
        }
    }
}

SpecStats Inkling2Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "inkling2::run_spec_decode: null logits");
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);

    if (!cfg_.enable_spec || verify_widths_.empty()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel, prompt_ids);
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }

    const Stream s = stream_.get();
    auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    const head::SamplingParams sp = to_sampling_params(sampling);
    head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    LogitModifier modifier;
    modifier.begin(scratch_->penalty_buf, sampling, prompt_ids, s);
    const bool has_modifiers = modifier.is_active();
    auto next_draft_seed = [&]() noexcept {
        return math::splitmix64(rng.seed ^ math::splitmix64(rng.counter++));
    };

    const bool forced = !sampling.forced.empty();
    const bool greedy = (sp.temperature <= 0.0f) || forced;
    const ctrl::Widths widths = pack_verify_widths(verify_widths_);
    const int max_verify_w = verify_widths_.back();
    const int pruned_topk_limit =
        (weights_->unembed.format == weights::DenseFormat::bf16) ? head::pruned::k_max_top_k : 8;
    const bool supports_pruned_topk = !greedy && !forced && !has_modifiers &&
                                      pruned_unembed_.ready && sp.top_k >= 1 &&
                                      sp.top_k <= pruned_topk_limit;
    head::SamplingParams sp_topk = sp;
    sp_topk.softcap = k_logit_softcap;

    TokenConstraint* constraint = sampling.constraint.get();
    int32_t anchor = 0;
    if (forced) {
        chain_done_[0].record(s);
        chain_done_[0].sync();
        anchor = sampling.forced[0];
    } else {
        const float* modified_first = modifier.apply(first_logits_dev, scratch_->out(1).logits,
                                                     nullptr, 1, k_logits_stride, s);
        const BitmaskBuf bm{scratch_->bitmask_rows_host, scratch_->bitmask_dev,
                            scratch_->bitmask_words, scratch_->bitmask_stride_words};
        const float* masked_first = apply_single_bitmask(bm, modified_first,
                                                         scratch_->out(1).logits, k_vocab_unpadded,
                                                         k_logits_stride, constraint, s);
        anchor = sample_host_token(masked_first, sp, rng, host_blk, dev_blk, chain_done_[0], s);
        if (constraint != nullptr) constraint->accept(anchor);
    }
    modifier.commit(std::span<const int32_t>(&anchor, 1), s);

    ++stats.generated_tokens;
    const bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor, 1));
    if (!go_initial || cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (start_pos >= cfg_.max_ctx_tokens) {
        stats.finish = FinishReason::ctx_limit;
        return stats;
    }

    const draft::Proposal fixed_prop = drafter.proposal_buffers();
    const bool use_greedy_switch = has_verify_switch_ && greedy && !has_modifiers &&
                                   (drafter_ == &drafter) && (fixed_prop.tokens_dev != nullptr);
    const bool use_device_overlap =
        use_greedy_switch && !forced && drafter.supports_device_overlap();
    const bool use_tree_spec = use_device_overlap && tree_spec_.verify_ready &&
                               (tree_spec_.bound_prop != nullptr) &&
                               (tree_spec_.bound_prop == drafter.native_tree_proposal_dev()) &&
                               (tree_spec_.record_host.data() != nullptr);

    const bool can_wide_verify = !forced && !modifier.has_penalties() && has_width(8) &&
                                 (scratch_->max_prefill_chunk >= 16);
    const WideVerifyPolicy wide_policy{8, 15, draft::k_suffix_wide_max_tokens, true};

    const bool supports_dflash_tree =
        drafter.supports_tree_mode() && has_width(kernels::k_max_tree_nodes) && !forced &&
        !has_modifiers && (greedy || supports_pruned_topk);
    const float tree_temp = greedy ? 1.25f : 1.60f;
    struct TreeModeGuard {
        draft::Drafter& d;
        ~TreeModeGuard() noexcept { d.set_tree_mode(false, 0.0f, 0.95f, 4); }
    } tree_guard{drafter};
    bool dflash_tree_enabled = false;
    auto sync_tree_mode = [&](int cur_pos, int cur_gen) noexcept {
        const bool constrain_now = (constraint != nullptr && constraint->is_active());
        const int rem_ctx_now = cfg_.max_ctx_tokens - cur_pos;
        const int rem_gen_now = max_new_tokens - cur_gen;
        const bool hybrid_wide_ok =
            (drafter.kind() != draft::Kind::hybrid) ||
            (can_wide_verify && (!wide_.initialized || wide_.max_tokens >= 16) &&
             rem_ctx_now >= 16 && rem_gen_now >= 16);
        const bool want = supports_dflash_tree && !constrain_now &&
                          (rem_ctx_now >= kernels::k_max_tree_nodes) && hybrid_wide_ok;
        if (want == dflash_tree_enabled) return;
        drafter.set_tree_mode(want, want ? tree_temp : 0.0f, 0.95f, 4);
        dflash_tree_enabled = want;
    };

    prepare_spec_graphs(use_greedy_switch, use_tree_spec, use_device_overlap, forced, widths,
                        fixed_prop, drafter, dev_blk, s);

    int pos = start_pos;
    sync_tree_mode(pos, stats.generated_tokens);
    drafter.set_sampling(sp.top_k, sp.top_p);
    draft::Proposal prop = drafter.propose(anchor, pos, sp.temperature, next_draft_seed(), s);
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> wide_batch{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> round_tokens{};
    bool tree_commit_pending = false;
    auto flush_pending_tree_commit = [&]() {
        if (!tree_commit_pending) return;
        dflash_tree_.join_event.wait(s);
        tree_commit_pending = false;
    };
    struct PendingTreeCommitGuard {
        DFlashTreeRuntime* rt;
        Stream main_s;
        bool* pending;
        ~PendingTreeCommitGuard() noexcept {
            if (*pending && rt->join_event) {
                (void)cudaStreamWaitEvent(main_s, rt->join_event.get(), 0);
            }
            *pending = false;
        }
    } pending_commit_guard{&dflash_tree_, s, &tree_commit_pending};

    for (;;) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int rem_ctx = cfg_.max_ctx_tokens - pos;
        if (rem_ctx <= 0) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        flush_pending_tree_commit();

        const bool constrain_round = (constraint != nullptr && constraint->is_active());

        int wide_raw = 0;
        int wide_k = 0;
        if (can_wide_verify) {
            const int cap_t =
                wide_.initialized
                    ? std::min(wide_.max_tokens, scratch_->max_prefill_chunk)
                    : std::min(draft::k_suffix_wide_max_tokens + 1, scratch_->max_prefill_chunk);
            if (cap_t >= 16) {
                wide_k = wide_policy.plan(
                    drafter,
                    std::span<int32_t>(wide_batch.data() + 1,
                                       static_cast<std::size_t>(draft::k_suffix_wide_max_tokens)),
                    cap_t, rem_ctx, rem_gen, sp.temperature, constrain_round ? constraint : nullptr,
                    wide_raw);
                if (wide_k > 0) {
                    if (ensure_wide_verify(s)) {
                        const int max_d =
                            std::min(wide_.max_tokens, scratch_->max_prefill_chunk) - 1;
                        wide_k = wide_policy.bucket_draft_tokens(std::min(wide_k, max_d));
                    } else {
                        wide_k = 0;
                    }
                }
            }
        }

        const bool is_wide = wide_k > 0;
        const bool is_dflash_tree = !is_wide && !constrain_round && supports_dflash_tree &&
                                    (prop.tree_spec_dev != nullptr) &&
                                    (rem_ctx >= kernels::k_max_tree_nodes);

        int m = 1;
        int acc = 0;
        bool round_is_tree = false;
        bool round_is_dflash_tree = false;
        bool overlap = false;
        std::array<uint8_t, 8> round_path{};

        if (is_wide) {
            m = wide_k + 1;
            wide_batch[0] = anchor;
            int32_t next_tok = 0;
            verify_wide_round(
                std::span<const int32_t>(wide_batch.data(), static_cast<std::size_t>(m)), pos,
                drafter.has_taps(), greedy, supports_pruned_topk, sp, rng, modifier,
                constrain_round ? constraint : nullptr, drafter, s, acc, next_tok);
            for (int i = 0; i < acc; ++i) {
                round_tokens[static_cast<std::size_t>(i)] =
                    wide_batch[static_cast<std::size_t>(i + 1)];
            }
            round_tokens[static_cast<std::size_t>(acc)] = next_tok;
        } else if (is_dflash_tree) {
            const int32_t anchor_in[1] = {anchor};
            ctrl::set_step_inputs(anchor_in, 1, pos, scratch_->token_dev, scratch_->pos_dev, s);
            m = kernels::k_max_tree_nodes;
            verify_dflash_tree_round(static_cast<const kernels::TreeSpec*>(prop.tree_spec_dev),
                                     greedy, drafter.has_taps(), sp, rng, s, acc, round_tokens,
                                     round_path);
            round_is_tree = true;
            round_is_dflash_tree = true;
        } else {
            const int32_t anchor_in[1] = {anchor};
            ctrl::set_step_inputs(anchor_in, 1, pos, scratch_->token_dev, scratch_->pos_dev, s);

            if (forced) {
                for (int i = 0; i < 8; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(stats.generated_tokens + i);
                    host_blk->forced_window[i] =
                        idx < sampling.forced.size() ? sampling.forced[idx] : 0;
                }
            }

            const bool can_switch = !constrain_round && has_verify_switch_ &&
                                    (drafter_ == &drafter) && (rem_ctx >= max_verify_w) &&
                                    (prop.host_count < 0);
            const bool crossing_tree_edge =
                use_device_overlap && !drafter.native_tree_enabled_at(pos) &&
                drafter.native_tree_enabled_at(pos + max_verify_w + draft::Dspark::k_block);
            overlap = (constraint == nullptr) && can_switch && use_greedy_switch &&
                      use_device_overlap && !crossing_tree_edge &&
                      (rem_ctx >= max_verify_w + draft::Dspark::k_block);
            const bool round_tree_active = !constrain_round && use_tree_spec &&
                                           tree_spec_.accept_ready &&
                                           drafter.native_tree_enabled_at(pos);
            const bool use_linear_pruned_topk =
                supports_pruned_topk && (prop.mode != draft::Mode::distribution ||
                                         prop.sparse_ids_dev != nullptr);

            if (constrain_round) {
                const int max_d =
                    std::min({prop.max_tokens, ctrl::k_max_draft_tokens, std::max(0, rem_ctx - 1)});
                const int k_draft = download_draft_tokens(
                    prop, max_d, scratch_->bitmask_draft_count_host,
                    scratch_->bitmask_draft_tokens_host, s);

                int k_valid = clip_constrained_draft(
                    constraint, std::span<const int32_t>(scratch_->bitmask_draft_tokens_host,
                                                         static_cast<std::size_t>(k_draft)));
                m = k_valid > 0 ? pick_host_width(k_valid, rem_ctx, verify_widths_) : 1;
                k_valid = std::min(k_valid, m - 1);

                std::array<int32_t, ctrl::k_max_draft_tokens + 1> batch_tokens{};
                batch_tokens[0] = anchor;
                for (int i = 0; i < k_valid; ++i) {
                    batch_tokens[static_cast<std::size_t>(i + 1)] =
                        scratch_->bitmask_draft_tokens_host[i];
                }
                ctrl::set_step_inputs(batch_tokens.data(), m, pos, scratch_->token_dev,
                                      scratch_->pos_dev, s);
                host_blk->selected_width = m;
                if (m > 1) {
                    ctrl::verify_save(state_->control_ptrs(), scratch_->backup, scratch_->pos_dev,
                                      0, m, s);
                }
                (void)run_step(m);

                const DecodeOut& out_m = scratch_->out(m);
                (void)modifier.apply(out_m.logits, out_m.logits, m > 1 ? prop.tokens_dev : nullptr,
                                     m, k_logits_stride, s);
                const BitmaskBuf bm{scratch_->bitmask_rows_host, scratch_->bitmask_dev,
                                    scratch_->bitmask_words, scratch_->bitmask_stride_words};
                apply_batch_bitmask(bm, out_m.logits, k_vocab_unpadded, k_logits_stride,
                                    std::span<const int32_t>(scratch_->bitmask_draft_tokens_host,
                                                             static_cast<std::size_t>(k_valid)),
                                    constraint, s);

                if (m == 1) {
                    round_tokens[0] = sample_host_token(out_m.logits, sp, rng, host_blk, dev_blk,
                                                        chain_done_[0], s);
                    acc = 0;
                } else {
                    draft::Proposal clipped = prop;
                    clipped.max_tokens = k_valid;
                    clipped.host_count = k_valid;
                    clipped.count_dev = nullptr;
                    verify_logits(out_m.logits, m, clipped, sp, rng, nullptr,
                                  scratch_->accept_result_dev, s);
                    const float* hist[4]{};
                    hist_ptrs_for(out_m, hist);
                    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist,
                                          scratch_->pos_dev, 0,
                                          &scratch_->accept_result_dev->accepted, 0, m, s);
                    ctrl::verify_publish(&dev_blk->selected_width,
                                         &scratch_->accept_result_dev->accepted,
                                         &scratch_->accept_result_dev->next, scratch_->token_dev,
                                         &dev_blk->verify_record, s);
                    chain_done_[0].record(s);
                    chain_done_[0].sync();

                    const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                    acc = std::clamp(rec.accepted, 0, k_valid);
                }
            } else if (can_switch && round_tree_active) {
                tree_spec_.verify_graph.launch(s);
                tree_spec_.accept_graph.launch(s);
                chain_done_[0].record(s);
                if (overlap) prop = drafter.advance_device(pos, s);
                chain_done_[0].sync();

                kernels::draft::TreeAcceptRecord trec{};
                std::memcpy(&trec, tree_spec_.record_host_ptr(), sizeof(trec));
                m = trec.m;
                acc = trec.accepted;
                round_is_tree = (trec.is_tree != 0);
                for (int k = 0; k < trec.path_len; ++k) {
                    round_path[static_cast<std::size_t>(k)] = trec.path[k];
                }
                for (int k = 0; k <= acc; ++k) {
                    round_tokens[static_cast<std::size_t>(k)] = trec.tokens[k];
                }
            } else if (can_switch && use_greedy_switch) {
                verify_switch_graph_.launch(s);
                scratch_->greedy_accept_graph.launch(s);
                chain_done_[0].record(s);
                if (overlap) prop = drafter.advance_device(pos, s);
                chain_done_[0].sync();

                const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                m = rec.m;
                acc = rec.accepted;
            } else {
                bool used_pruned = false;
                bool used_pruned_topk = false;
                int32_t* topk_ids_dev = nullptr;
                float* topk_vals_dev = nullptr;
                if (can_switch) {
                    verify_switch_graph_.launch(s);
                    chain_done_[0].record(s);
                    chain_done_[0].sync();
                    m = static_cast<const volatile int32_t&>(host_blk->selected_width);
                    const DecodeOut& out_m = scratch_->out(m);
                    if (use_linear_pruned_topk) {
                        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
                        auto ids = c.alloc<int32_t>(m, sp.top_k);
                        auto vals = c.alloc<float>(m, sp.top_k);
                        topk_ids_dev = ids.data;
                        topk_vals_dev = vals.data;
                        head::pruned::topk(out_m.xf, m, sp.top_k, pruned_unembed_.unpadded_weights,
                                           pruned_unembed_.index, topk_ids_dev, topk_vals_dev,
                                           pruned_unembed_.ws, s, nullptr, true);
                        used_pruned_topk = true;
                    } else {
                        dense::head(out_m.xf, m, weights_->unembed, out_m.logits, cfg_.facts,
                                    cfg_.profile.precision.paths, s);
                    }
                } else {
                    if (prop.host_count >= 0) {
                        m = pick_host_width(prop.host_count, rem_ctx, verify_widths_);
                        if (m > 1 && prop.tokens_dev != nullptr) {
                            const int n_d = std::min(m - 1, prop.max_tokens);
                            ctrl::verify_select(nullptr, prop.tokens_dev, prop.count_dev, n_d,
                                                k_default_spec_threshold, widths,
                                                scratch_->token_dev, scratch_->verify_width_dev, 0,
                                                s);
                        }
                    } else if (rem_ctx >= 2 && prop.tokens_dev != nullptr && prop.max_tokens >= 1) {
                        const int max_d = std::min(prop.max_tokens, ctrl::k_max_draft_tokens);
                        ctrl::verify_select(prop.confidences_dev, prop.tokens_dev, prop.count_dev,
                                            max_d, k_default_spec_threshold, widths,
                                            scratch_->token_dev, &dev_blk->selected_width, 0, s);
                        chain_done_[0].record(s);
                        chain_done_[0].sync();
                        m = static_cast<const volatile int32_t&>(host_blk->selected_width);
                        while (m > rem_ctx) {
                            int smaller = 1;
                            for (int w : verify_widths_) {
                                if (w < m && w <= rem_ctx) smaller = w;
                            }
                            m = smaller;
                        }
                    } else {
                        m = 1;
                    }

                    host_blk->selected_width = m;
                    if (m > 1) {
                        ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                          scratch_->pos_dev, 0, m, s);
                    }
                    if (greedy && !forced && !has_modifiers && pruned_unembed_.ready &&
                        !cfg_.use_cuda_graphs) {
                        const int slot = width_slot(m);
                        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
                        const DecodeOut& out_m = scratch_->out(m);
                        run_decode(m, scratch_->pos_dev,
                                   step_has_history_[static_cast<std::size_t>(slot)], record_taps,
                                   s, nullptr, nullptr, false);
                        head::pruned::argmax(out_m.xf, m, pruned_unembed_.unpadded_weights,
                                             pruned_unembed_.index, scratch_->sampled_dev,
                                             pruned_unembed_.ws, s);
                        used_pruned = true;
                    } else if (greedy && !forced && !has_modifiers && pruned_unembed_.ready &&
                               m == 1) {
                        run_greedy_step1();
                        used_pruned = true;
                    } else if (use_linear_pruned_topk && m == 1) {
                        run_topk_step1(sp.top_k, true, sp, rng);
                        used_pruned = true;
                    } else if (use_linear_pruned_topk && !cfg_.use_cuda_graphs) {
                        const int slot = width_slot(m);
                        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
                        const DecodeOut& out_m = scratch_->out(m);
                        run_decode(m, scratch_->pos_dev,
                                   step_has_history_[static_cast<std::size_t>(slot)], record_taps,
                                   s, nullptr, nullptr, false);
                        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
                        auto ids = c.alloc<int32_t>(m, sp.top_k);
                        auto vals = c.alloc<float>(m, sp.top_k);
                        topk_ids_dev = ids.data;
                        topk_vals_dev = vals.data;
                        head::pruned::topk(out_m.xf, m, sp.top_k, pruned_unembed_.unpadded_weights,
                                           pruned_unembed_.index, topk_ids_dev, topk_vals_dev,
                                           pruned_unembed_.ws, s, nullptr, true);
                        used_pruned_topk = true;
                    } else {
                        (void)run_step(m);
                    }
                }

                const DecodeOut& out_m = scratch_->out(m);
                if (!used_pruned && !used_pruned_topk) {
                    (void)modifier.apply(out_m.logits, out_m.logits,
                                         m > 1 ? prop.tokens_dev : nullptr, m, k_logits_stride, s);
                }
                if (m == 1) {
                    if (forced &&
                        static_cast<std::size_t>(stats.generated_tokens) < sampling.forced.size()) {
                        round_tokens[0] =
                            sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
                    } else if (used_pruned) {
                        CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                        chain_done_[0].record(s);
                        chain_done_[0].sync();
                        round_tokens[0] =
                            static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
                    } else if (used_pruned_topk) {
                        head::sample_topk(topk_ids_dev, topk_vals_dev, 1, sp.top_k, sp_topk, rng,
                                          &dev_blk->chain_tokens[0], s);
                        chain_done_[0].record(s);
                        chain_done_[0].sync();
                        round_tokens[0] =
                            static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
                    } else {
                        round_tokens[0] = sample_host_token(out_m.logits, sp, rng, host_blk,
                                                            dev_blk, chain_done_[0], s);
                    }
                    acc = 0;
                } else {
                    if (used_pruned) {
                        head::verify_accept_greedy(scratch_->sampled_dev, m, prop,
                                                   scratch_->accept_result_dev, s);
                    } else if (used_pruned_topk) {
                        head::verify_accept_topk(topk_ids_dev, topk_vals_dev, m, sp.top_k, prop,
                                                 sp_topk, rng, scratch_->accept_result_dev, s);
                    } else {
                        verify_logits(out_m.logits, m, prop, sp, rng,
                                      forced ? dev_blk->forced_window : nullptr,
                                      scratch_->accept_result_dev, s);
                    }
                    const float* hist[4]{};
                    hist_ptrs_for(out_m, hist);
                    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist,
                                          scratch_->pos_dev, 0,
                                          &scratch_->accept_result_dev->accepted, 0, m, s);
                    ctrl::verify_publish(&dev_blk->selected_width,
                                         &scratch_->accept_result_dev->accepted,
                                         &scratch_->accept_result_dev->next, scratch_->token_dev,
                                         &dev_blk->verify_record, s);
                    chain_done_[0].record(s);
                    chain_done_[0].sync();

                    const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                    acc = rec.accepted;
                }
            }
        }

        const int raw_round_len = acc + 1;
        int round_len = raw_round_len;
        if (constraint != nullptr && !constrain_round) {
            for (int i = 0; i < raw_round_len; ++i) {
                constraint->accept(round_tokens[static_cast<std::size_t>(i)]);
                if (constraint->is_active() && i + 1 < raw_round_len) {
                    round_len = i + 1;
                    break;
                }
            }
        }
        if (round_len < raw_round_len && !greedy && (is_wide || round_is_dflash_tree)) {
            rng.counter -= static_cast<uint64_t>(raw_round_len - round_len);
        }

        const int keep_round_acc = round_len - 1;
        ++stats.rounds;
        stats.accepted_tokens += keep_round_acc;

        int emit_n = 0;
        bool hit_stop = false;
        bool hit_len = false;
        while (emit_n < round_len) {
            const int32_t tok = round_tokens[static_cast<std::size_t>(emit_n)];
            ++emit_n;
            ++stats.generated_tokens;
            if (is_stop_token(tok, stop_ids)) {
                hit_stop = true;
                break;
            }
            if (stats.generated_tokens >= max_new_tokens) {
                hit_len = true;
                break;
            }
        }

        const bool keep_going =
            !on_tokens ||
            on_tokens(std::span<const int32_t>(round_tokens.data(),
                                               static_cast<std::size_t>(emit_n)));
        const bool hit_cancel = !keep_going || cancel.is_requested();
        const bool hit_ctx = (pos + emit_n >= cfg_.max_ctx_tokens);
        const bool terminal = hit_stop || hit_len || hit_cancel || hit_ctx;

        uint16_t* taps_m = drafter.has_taps()
                               ? (is_wide ? wide_.taps_dev : scratch_->out(m).taps)
                               : nullptr;
        auto compact_tree_path = [&](int path_len) {
            const float* hist[4]{};
            hist_ptrs_for(scratch_->out(m), hist);
            state_->compact_tree(pos, m, round_path.data(), path_len, scratch_->backup, hist, s);
            if (round_is_dflash_tree) {
                compact_tree_taps(taps_m, round_path, path_len, s);
            }
        };

        if (terminal) {
            const int keep_acc = emit_n - 1;
            if (is_wide) {
                commit_wide_state(pos, m, keep_acc + 1, s);
            } else if (round_is_tree) {
                compact_tree_path(keep_acc + 1);
            } else if (m > 1 && keep_acc < acc) {
                const float* hist[4]{};
                hist_ptrs_for(scratch_->out(m), hist);
                ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, nullptr, pos,
                                      nullptr, keep_acc + 1, m, s);
            }
            if (overlap && keep_acc == acc) {
                drafter.finish_overlapped(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    keep_acc + 1, s);
            } else {
                const int32_t* dev_acc = nullptr;
                if (!is_wide && keep_acc > 0 && keep_acc <= 8) {
                    for (int i = 0; i < keep_acc; ++i) {
                        host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
                    }
                    dev_acc = dev_blk->verified_tokens;
                }
                drafter.finish_round(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    dev_acc, taps_m, pos + 1, s);
            }
            state_->length = pos + keep_acc + 1;
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
            break;
        }

        if (constraint != nullptr && constrain_round) {
            for (int i = 0; i < round_len; ++i) {
                constraint->accept(round_tokens[static_cast<std::size_t>(i)]);
            }
        }
        modifier.commit(
            std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)), s);
        if (is_wide) {
            commit_wide_state(pos, m, round_len, s);
        } else if (round_is_dflash_tree && !overlap && capture_stream_.get() != nullptr) {
            compact_tree_taps(taps_m, round_path, round_len, s);
            const float* hist[4]{};
            hist_ptrs_for(scratch_->out(m), hist);
            dflash_tree_.fork_event.record(s);
            dflash_tree_.fork_event.wait(capture_stream_.get());
            state_->compact_tree(pos, m, round_path.data(), round_len, scratch_->backup, hist,
                                 capture_stream_.get());
            dflash_tree_.join_event.record(capture_stream_.get());
            tree_commit_pending = true;
        } else if (round_is_tree) {
            compact_tree_path(round_len);
        } else if (m > 1 && keep_round_acc < acc) {
            const float* hist[4]{};
            hist_ptrs_for(scratch_->out(m), hist);
            ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, nullptr, pos,
                                  nullptr, keep_round_acc + 1, m, s);
        }

        const int next_pos = pos + round_len;
        sync_tree_mode(next_pos, stats.generated_tokens);

        if (overlap) {
            drafter.finish_overlapped(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                round_len, s);
        } else {
            const int32_t* dev_ver = nullptr;
            if (!is_wide && round_len <= 8) {
                for (int i = 0; i < round_len; ++i) {
                    host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
                }
                dev_ver = dev_blk->verified_tokens;
            }
            prop = drafter.advance(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                dev_ver, taps_m, pos + 1, sp.temperature, next_draft_seed(), s);
        }

        pos = next_pos;
        state_->length = pos;
        anchor = round_tokens[static_cast<std::size_t>(round_len - 1)];
    }

    return stats;
}

}  // namespace seppia::models::inkling2
