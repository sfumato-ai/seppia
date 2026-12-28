#include "models/inkling2/internal.h"

#include "core/bump.h"
#include "cuda/probe.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/spec/verify.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace attn = kernels::attn;
namespace ctrl = kernels::control;
namespace dense = kernels::dense;
namespace head = kernels::head;

constexpr std::size_t k_wide_align_bytes = 256;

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

int32_t read_chain_token(const MappedControlBlock* host_blk, cuda::Event& done, Stream s) {
    done.record(s);
    cuda::sync_download(done);
    return static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
}

const int32_t* stage_verified_tokens(MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
                                     bool is_wide, std::span<const int32_t> tokens,
                                     int count) noexcept {
    if (is_wide || count <= 0 || count > 8) return nullptr;
    for (int i = 0; i < count; ++i) {
        host_blk->verified_tokens[i] = tokens[static_cast<std::size_t>(i)];
    }
    return dev_blk->verified_tokens;
}

void layout_dflash_tree(Bump& b, DFlashTreeRuntime& dt) {
    constexpr auto k_nodes = static_cast<std::size_t>(k_inkling2_max_tree_nodes);
    dt.argmax_dev = b.alloc<int32_t>(k_nodes);
    dt.topk_ids_dev = b.alloc<int32_t>(k_nodes * head::pruned::k_max_top_k);
    dt.topk_vals_dev = b.alloc<float>(k_nodes * head::pruned::k_max_top_k);
    dt.out_dev = b.alloc<DFlashTreeOut>(1);
}

void layout_wide_buffers_ctx(nn::Ctx& c, int max_t, std::size_t scratch_bytes, bool is_sealed,
                             WideVerifyRuntime& w) {
    const ArchParams& arch = w.arch;
    const int kv_dim = arch.kv_dim();
    const int hid = arch.hidden;
    w.hist_k_base = c.alloc<uint16_t>(arch.visits * max_t, kv_dim).data;
    w.hist_v_base = c.alloc<uint16_t>(arch.visits * max_t, kv_dim).data;
    w.hist_attn_base = c.alloc<uint16_t>(arch.visits * max_t, hid).data;
    w.hist_mlp_base = c.alloc<uint16_t>(arch.visits * max_t, hid).data;
    w.ring_k_base = c.alloc<uint16_t>(arch.sliding_visits * max_t, kv_dim).data;
    w.ring_v_base = c.alloc<uint16_t>(arch.sliding_visits * max_t, kv_dim).data;
    if (is_sealed) {
        w.full_k_base = c.alloc<uint16_t>(arch.full_visits * max_t, kv_dim).data;
        w.full_v_base = c.alloc<uint16_t>(arch.full_visits * max_t, kv_dim).data;
        const int win_rows = arch.full_visits * arch.kv_heads * kv::k_seal_ring_tokens;
        w.seal_win_k_base = c.alloc<uint16_t>(win_rows, arch.head_dim).data;
        w.seal_win_v_base = c.alloc<uint16_t>(win_rows, arch.head_dim).data;
    } else {
        w.full_k_base = nullptr;
        w.full_v_base = nullptr;
        w.seal_win_k_base = nullptr;
        w.seal_win_v_base = nullptr;
    }
    w.xf_dev = c.alloc<uint16_t>(max_t, hid).data;
    w.taps_dev = c.alloc<uint16_t>(max_t * k_num_taps, hid).data;
    w.argmax_dev = c.alloc<int32_t>(max_t, 1).data;
    w.topk_ids_dev = c.alloc<int32_t>(8, head::pruned::k_max_top_k).data;
    w.topk_vals_dev = c.alloc<float>(8, head::pruned::k_max_top_k).data;
    w.block_ptr_pool_dev =
        c.alloc<const float*>(static_cast<int>(count_block_ptrs_per_set(arch)), 1).data;
    w.scratch_base = c.alloc_ws(scratch_bytes).data;
    w.scratch_bytes = scratch_bytes;
}

void compact_tree_taps(uint16_t* taps_dev, std::span<const uint8_t> path, int path_len, int hidden,
                       Stream s) {
    if (taps_dev == nullptr || path_len <= 1) return;
    const std::size_t row_elems =
        static_cast<std::size_t>(k_num_taps) * static_cast<std::size_t>(hidden);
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

void save_verify_state(const State& st, const ctrl::VerifyBackup& backup, const int64_t* pos_dev,
                       int m, const ArchParams& arch, Stream s) {
    if (arch.is_prod()) {
        ctrl::verify_save(st.control_ptrs(), backup, pos_dev, 0, m, s);
    } else {
        dyn::verify_save(st.control_ptrs(), backup, pos_dev, 0, m, arch, s);
    }
}

void rollback_verify_state(const State& st, const ctrl::VerifyBackup& backup,
                           const DecodeOut& out_m, const int64_t* pos_dev, int pos,
                           const int32_t* acc_dev, int keep, int m, const ArchParams& arch,
                           Stream s) {
    const float* hist[4]{};
    hist_ptrs_for(out_m, hist);
    if (arch.is_prod()) {
        ctrl::verify_rollback(st.control_ptrs(), backup, hist, pos_dev, pos, acc_dev, keep, m, s);
    } else {
        dyn::verify_rollback(st.control_ptrs(), backup, hist, pos_dev, pos, acc_dev, keep, m, arch,
                             s);
    }
}

}  // namespace

void Model::emit_greedy_verify_branch(Stream cs, int m, const draft::Proposal& branch_prop,
                                      int32_t* argmax_dst, bool is_forced,
                                      MappedControlBlock* dev_blk) {
    const DecodeOut& out = scratch_->out(m);
    if (pruned_unembed_.ready && !is_forced) {
        nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, cs, {}, {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
        const auto ph = pruned_unembed_.handle();
        make_lm_head().topk(
            hc, {reinterpret_cast<const __nv_bfloat16*>(out.xf), m, arch_.hidden},
            nn::HeadTopkArgs{
                .mode = nn::FastHeadMode::pruned_argmax,
                .top_k = 1,
                .ids_out = argmax_dst,
                .pruned = &ph,
            });
        head::verify_accept_greedy(argmax_dst, m, branch_prop, scratch_->accept_result_dev, cs);
    } else {
        if (!is_forced) {
            nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, cs, {}, {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
            make_lm_head().forward(
                hc, {reinterpret_cast<const __nv_bfloat16*>(out.xf), m, arch_.hidden},
                {out.logits, m, arch_.logits_stride});
        }
        const head::SamplingParams greedy_sp{0.0f, 0, 1.0f, 0.0f};
        head::SamplerRng dummy_rng{};
        verify_logits(out.logits, m, branch_prop, greedy_sp, dummy_rng,
                      is_forced ? dev_blk->forced_window : nullptr, scratch_->accept_result_dev,
                      cs);
    }
    rollback_verify_state(*state_, scratch_->backup, out, scratch_->pos_dev, 0,
                          &scratch_->accept_result_dev->accepted, 0, m, arch_, cs);
}

void Model::prepare_spec_graphs(bool use_greedy_switch, bool use_tree_spec,
                                bool use_device_overlap, bool forced, const ctrl::Widths& widths,
                                const draft::Proposal& fixed_prop, draft::Drafter& drafter,
                                MappedControlBlock* dev_blk, Stream s) {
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
                        nn::Ctx hc =
                            nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, cs, {}, {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
                        const auto ph = pruned_unembed_.handle();
                        make_lm_head().topk(
                            hc, {reinterpret_cast<const __nv_bfloat16*>(out.xf), bm, arch_.hidden},
                            nn::HeadTopkArgs{
                                .mode = nn::FastHeadMode::pruned_argmax,
                                .top_k = 1,
                                .ids_out = tree_spec_.argmax_dev(),
                                .pruned = &ph,
                            });
                    } else {
                        nn::Ctx hc =
                            nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, cs, {}, {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
                        make_lm_head().forward(
                            hc, {reinterpret_cast<const __nv_bfloat16*>(out.xf), bm, arch_.hidden},
                            {out.logits, bm, arch_.logits_stride});
                        argmax_logits(out.logits, bm, tree_spec_.argmax_dev(), cs);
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

void Model::ensure_dflash_tree(Stream s) {
    if (dflash_tree_.ready) return;
    Bump b = Bump::measure();
    DFlashTreeRuntime probe{};
    layout_dflash_tree(b, probe);
    const std::size_t dev_bytes = b.used_bytes(k_wide_align_bytes);
    dflash_tree_.dev_buf = cuda::DeviceBuffer(dev_bytes);
    CUDA_CHECK(cudaMemsetAsync(dflash_tree_.dev_buf.data(), 0, dev_bytes, s));

    Bump bd = Bump::over(dflash_tree_.dev_buf.data(), dev_bytes);
    layout_dflash_tree(bd, dflash_tree_);

    const std::size_t host_bytes = math::align_up(sizeof(DFlashTreeOut), k_wide_align_bytes);
    auto pin = cuda::try_pin(host_bytes);
    if (!pin) {
        perf::state().note("unpinned_host", "inkling2: dflash2 tree host staging fell back to pageable");
    }
    dflash_tree_.host_pinned = static_cast<bool>(pin);
    dflash_tree_.host_buf = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
    std::memset(dflash_tree_.host_buf.data(), 0, host_bytes);
    dflash_tree_.out_host = reinterpret_cast<DFlashTreeOut*>(dflash_tree_.host_buf.data());
    dflash_tree_.fork_event = cuda::Event::create(cudaEventDisableTiming);
    dflash_tree_.join_event = cuda::Event::create(cudaEventDisableTiming);
    dflash_tree_.ready = true;
}

void Model::verify_dflash_tree_round(const kernels::TreeSpec* tree_spec_dev, bool is_greedy,
                                     bool record_taps, const head::SamplingParams& sp,
                                     head::SamplerRng& rng, Stream s, int& acc_out,
                                     std::span<int32_t> round_tokens,
                                     std::array<uint8_t, 8>& round_path) {
    ensure_dflash_tree(s);
    constexpr int k_m = k_inkling2_max_tree_nodes;
    const bool use_pruned = pruned_unembed_.ready;
    const bool copy_in_graph = is_greedy && dflash_tree_.host_pinned;
    if (dflash_tree_.bound_tree_spec != nullptr && dflash_tree_.bound_tree_spec != tree_spec_dev) {
        step_graphs_.trim_where(
            [](const auto& entry) { return entry.key.step_kind == k_step_dflash_tree; }, s);
        dflash_tree_.warmed = false;
    }
    dflash_tree_.bound_tree_spec = tree_spec_dev;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        k_step_flag_history | (record_taps ? k_step_flag_record_taps : 0u) |
        (copy_in_graph ? k_step_flag_copy_in_graph : 0u));
    const HeadPath hp =
        is_greedy ? (use_pruned ? HeadPath::pruned_argmax : HeadPath::dense_logits)
                  : HeadPath::pruned_topk;
    const model::StepKey key =
        make_step_key(k_step_dflash_tree, hp, 1, k_m, flags, is_greedy ? 0 : sp.top_k);

    const bool warmed_ok = dflash_tree_.warmed && (dflash_tree_.warmed_kv == state_->kv.format);
    if (cfg_.use_cuda_graphs && warmed_ok) {
        (void)dispatch_step_graph(key, true, true, nullptr, tree_spec_dev,
                                  "dflash_tree_graph_fallback");
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s, {},
              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
        forward_step(c, key, nullptr, tree_spec_dev);
        dflash_tree_.warmed = true;
        dflash_tree_.warmed_kv = state_->kv.format;
    }

    if (!is_greedy) {
        head::SamplingParams sp_topk = sp;
        sp_topk.softcap = 0.0f;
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
    if (!is_greedy) rng.counter += static_cast<uint64_t>(acc_out + 1);
    const int path_len = std::clamp(dflash_tree_.out_host->commit.count, 1, k_m);
    for (int k = 0; k < path_len; ++k) {
        round_path[static_cast<std::size_t>(k)] =
            static_cast<uint8_t>(dflash_tree_.out_host->commit.path[k]);
    }
    for (int k = 0; k <= acc_out; ++k) {
        round_tokens[static_cast<std::size_t>(k)] = dflash_tree_.out_host->emitted[k];
    }
}

std::size_t Model::measure_wide_scratch(int max_t, const WideVerifyRuntime& probe) {
    nn::Ctx m = nn::Ctx::measure();
    const std::vector<ChunkImageSpan> empty_imgs;
    uint16_t* taps_ptr = nullptr;
    uint16_t* xf_ptr = nullptr;
    run_chunk_pass(m, max_t, max_t, 1, cfg_.enable_spec, empty_imgs, {}, nullptr, &probe, taps_ptr,
                   xf_ptr);
    return math::align_up(m.total_bytes(), k_wide_align_bytes);
}

bool init_wide_verify_runtime(
    WideVerifyRuntime& wide, int chunk_cap, bool is_sealed, std::size_t vram_floor_bytes, Stream s,
    const std::function<std::size_t(int, const WideVerifyRuntime&)>& measure_scratch,
    const std::function<void(WideVerifyRuntime&, Stream)>& bind_block_tables) {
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

bool Model::ensure_wide_verify(Stream s) {
    wide_.arch = arch_;
    const int chunk_cap =
        std::min(draft::k_suffix_wide_max_tokens + 1, scratch_->max_prefill_chunk);
    const bool is_sealed = kv::is_sealed(state_->kv.format);
    return init_wide_verify_runtime(
        wide_, chunk_cap, is_sealed, cfg_.vram_floor_bytes, s,
        [this](int cand, const WideVerifyRuntime& probe) {
            return measure_wide_scratch(cand, probe);
        },
        [this](WideVerifyRuntime& next, Stream st) {
            const std::size_t max_ptrs = count_block_ptrs_per_set(arch_);
            std::vector<const float*> host_ptrs;
            host_ptrs.reserve(max_ptrs);
            {
                nn::Ctx c = nn::Ctx::over(next.scratch_base, next.scratch_bytes, nullptr);
                const ResidualBlocks rb = alloc_residual_blocks(c, next.max_tokens, arch_);
                fill_block_tables(host_ptrs, next.block_ptr_pool_dev, rb, next.tables, arch_);
            }
            SEPPIA_CHECK(host_ptrs.size() <= max_ptrs,
                         "inkling2::ensure_wide_verify: block pointer pool overflow");
            CUDA_CHECK(cudaMemcpyAsync(next.block_ptr_pool_dev, host_ptrs.data(),
                                       host_ptrs.size() * sizeof(const float*),
                                       cudaMemcpyHostToDevice, st));
            cuda::sync_setup(st);
        });
}

void Model::verify_wide_round(std::span<const int32_t> batch_tokens, int pos0, bool record_taps,
                              bool is_greedy, bool use_pruned_topk,
                              const head::SamplingParams& sp, head::SamplerRng& rng,
                              TokenConstraint* constraint, Stream s, int& acc_out,
                              int32_t& next_tok_out) {
    const int m = static_cast<int>(batch_tokens.size());
    SEPPIA_CHECK(m >= 16 && m <= wide_.max_tokens, "inkling2::verify_wide_round: invalid batch size");

    nn::Ctx c = nn::Ctx::over(wide_.scratch_base, wide_.scratch_bytes, s, {},
                              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
    const std::vector<ChunkImageSpan> empty_imgs;
    uint16_t* taps_ptr = wide_.taps_dev;
    uint16_t* xf_ptr = wide_.xf_dev;
    run_chunk_pass(c, wide_.max_tokens, m, pos0, record_taps, empty_imgs, batch_tokens,
                   &wide_.tables, &wide_, taps_ptr, xf_ptr);

    const bool constrain_active = (constraint != nullptr && constraint->is_active());
    const bool fast_greedy = is_greedy && !constrain_active && pruned_unembed_.ready;
    const bool fast_topk = !is_greedy && !constrain_active && use_pruned_topk;
    const uint64_t rng_start = rng.counter;
    const int c_mark = constrain_active ? constraint->checkpoint() : 0;

    acc_out = 0;
    next_tok_out = 0;

    if (fast_greedy || fast_topk) {
        head::SamplingParams sp_topk = sp;
        sp_topk.softcap = 0.0f;
        const auto ph = pruned_unembed_.handle();
        for (int off = 0; off < m; off += 8) {
            const int slice_m = std::min(8, m - off);
            const auto* const xf_slice = reinterpret_cast<const __nv_bfloat16*>(
                wide_.xf_dev +
                static_cast<std::size_t>(off) * static_cast<std::size_t>(arch_.hidden));
            nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s, {},
              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
            if (fast_greedy) {
                make_lm_head().topk(
                    hc, {xf_slice, slice_m, arch_.hidden},
                    nn::HeadTopkArgs{
                        .mode = nn::FastHeadMode::pruned_argmax,
                        .top_k = 1,
                        .ids_out = wide_.argmax_dev + off,
                        .pruned = &ph,
                    });
            } else {
                make_lm_head().topk(
                    hc, {xf_slice, slice_m, arch_.hidden},
                    nn::HeadTopkArgs{
                        .mode = nn::FastHeadMode::pruned_topk,
                        .top_k = sp.top_k,
                        .ids_out = wide_.topk_ids_dev,
                        .vals_out = wide_.topk_vals_dev,
                        .pruned = &ph,
                        .round_bf16_out = true,
                    });
                head::SamplerRng slice_rng{rng.seed, rng_start + static_cast<uint64_t>(off)};
                head::sample_topk(wide_.topk_ids_dev, wide_.topk_vals_dev, slice_m, sp.top_k,
                                  sp_topk, slice_rng, wide_.argmax_dev + off, s);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(wide_.results_host, wide_.argmax_dev,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        (void)match_wide_slice(
            std::span<const int32_t>(wide_.results_host, static_cast<std::size_t>(m)), batch_tokens,
            0, acc_out, next_tok_out);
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
            const uint16_t* const xf_slice =
                wide_.xf_dev + static_cast<std::size_t>(off) * static_cast<std::size_t>(arch_.hidden);
            {
                nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s, {},
              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
                make_lm_head().forward(
                    hc, {reinterpret_cast<const __nv_bfloat16*>(xf_slice), slice_m, arch_.hidden},
                    {out8.logits, slice_m, arch_.logits_stride});
            }
            if (constrain_active) {
                const std::span<const int32_t> slice_draft =
                    slice_m > 1 ? batch_tokens.subspan(static_cast<std::size_t>(off + 1),
                                                       static_cast<std::size_t>(slice_m - 1))
                                : std::span<const int32_t>{};
                apply_batch_bitmask(bm, out8.logits, arch_.vocab_unpadded, arch_.logits_stride,
                                    slice_draft, constraint, s);
            }
            if (is_greedy) {
                argmax_logits(out8.logits, slice_m, wide_.argmax_dev, s);
            } else {
                nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s, {},
              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
                head::SamplerRng slice_rng{rng.seed, rng_start + static_cast<uint64_t>(off)};
                for (int j = 0; j < slice_m; ++j) {
                    sampler.sample(
                        hc,
                        {out8.logits + static_cast<std::size_t>(j) * arch_.logits_stride, 1,
                         arch_.vocab_unpadded},
                        slice_rng, wide_.argmax_dev + j, arch_.logits_stride, hws);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(wide_.results_host, wide_.argmax_dev,
                                       static_cast<std::size_t>(slice_m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);

            mismatch = match_wide_slice(
                std::span<const int32_t>(wide_.results_host, static_cast<std::size_t>(slice_m)),
                batch_tokens, off, acc_out, next_tok_out);
            if (!mismatch && constrain_active && off + slice_m < m) {
                for (int j = 0; j < slice_m; ++j) {
                    constraint->accept(batch_tokens[static_cast<std::size_t>(off + j + 1)]);
                }
            }
        }
    }

    if (!is_greedy) rng.counter = rng_start + static_cast<uint64_t>(acc_out + 1);
    if (constrain_active) constraint->rollback_to(c_mark);
}

void Model::commit_wide_state(int pos0, int t_len, int commit_len, Stream s) {
    SEPPIA_CHECK(commit_len >= 1 && commit_len <= t_len,
                 "inkling2::commit_wide_state: commit_len out of range");
    const int kv_dim = arch_.kv_dim();
    const int hid = arch_.hidden;
    for (int v = 0; v < arch_.visits; ++v) {
        dense::conv_state_update(state_->conv_k_at(v), wide_.hist_k(v), kv_dim, commit_len, kv_dim,
                                 s);
        dense::conv_state_update(state_->conv_v_at(v), wide_.hist_v(v), kv_dim, commit_len, kv_dim,
                                 s);
        dense::conv_state_update(state_->conv_attn_at(v), wide_.hist_attn(v), hid, commit_len, hid,
                                 s);
        dense::conv_state_update(state_->conv_mlp_at(v), wide_.hist_mlp(v), hid, commit_len, hid,
                                 s);
    }

    if (arch_.is_prod()) {
        const std::size_t ring_bias = static_cast<std::size_t>(k_window) * k_kv_dim;
        for (int ri = 0; ri < k_sliding_visits; ++ri) {
            attn::ring_update(wide_.ring_k(ri) - ring_bias, wide_.ring_v(ri) - ring_bias, pos0,
                              commit_len, state_->k_ring_at(ri), state_->v_ring_at(ri),
                              state_->ring_pos_at(ri), s);
        }
    } else {
        for (int ri = 0; ri < arch_.sliding_visits; ++ri) {
            dyn::attn_ring_update(wide_.ring_k(ri), wide_.ring_v(ri), pos0, nullptr, commit_len,
                                  state_->k_ring_at(ri), state_->v_ring_at(ri),
                                  state_->ring_pos_at(ri), arch_, s);
        }
    }

    if (wide_.is_sealed && commit_len < t_len) {
        const std::size_t win_visit_bytes = state_->kv.win_slot_stride_bytes;
        const std::size_t win_visit_elems =
            static_cast<std::size_t>(state_->seal_win_slot_stride_elems);
        for (int fi = 0; fi < arch_.full_visits; ++fi) {
            const auto fiu = static_cast<std::size_t>(fi);
            CUDA_CHECK(cudaMemcpyAsync(state_->k_win_at(fi, 0),
                                       wide_.seal_win_k_base + fiu * win_visit_elems,
                                       win_visit_bytes, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(state_->v_win_at(fi, 0),
                                       wide_.seal_win_v_base + fiu * win_visit_elems,
                                       win_visit_bytes, cudaMemcpyDeviceToDevice, s));
        }
        const kv::CacheView kv_view = state_->kv_cache_view();
        for (int fi = 0; fi < arch_.full_visits; ++fi) {
            if (arch_.is_prod()) {
                attn::pack_kv(kv_view, fi, wide_.full_k(fi), wide_.full_v(fi), commit_len, pos0, s);
            } else {
                const auto fiu = static_cast<std::size_t>(fi);
                dyn::attn_pack_kv(state_->kv.format, wide_.full_k(fi), wide_.full_v(fi), commit_len,
                                  pos0, nullptr, state_->kv.k_ptrs[fiu], state_->kv.v_ptrs[fiu],
                                  state_->k_sink_at(fi), state_->v_sink_at(fi),
                                  state_->k_win_at(fi), state_->v_win_at(fi), arch_, s);
            }
        }
    }
}

int Model::finish_linear_verify(int m, MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
                                std::span<int32_t> round_tokens, Stream s) {
    rollback_verify_state(*state_, scratch_->backup, scratch_->out(m), scratch_->pos_dev, 0,
                          &scratch_->accept_result_dev->accepted, 0, m, arch_, s);
    ctrl::verify_publish(&dev_blk->selected_width, &scratch_->accept_result_dev->accepted,
                         &scratch_->accept_result_dev->next, scratch_->token_dev,
                         &dev_blk->verify_record, s);
    chain_done_[0].record(s);
    cuda::sync_download(chain_done_[0]);
    return unpack_verify_record(host_blk, round_tokens).accepted;
}

int Model::verify_logits_with_sampler(float* logits_dev, int m, int pos,
                                      std::span<const int32_t> draft_tokens,
                                      const head::SamplingParams& sp, head::SamplerRng& rng,
                                      bool has_modifiers, MappedControlBlock* host_blk,
                                      MappedControlBlock* dev_blk, std::span<int32_t> emitted_out,
                                      Stream s) {
    const int k_draft = std::min(std::max(0, m - 1), static_cast<int>(draft_tokens.size()));
    const int active_rows = k_draft + 1;
    SlotInput si{};
    si.slot_id = 0;
    si.offset_rows = 0;
    si.draft_tokens = k_draft;
    SlotSampling ss{};
    ss.params = sp;
    ss.rng_seed = rng.seed;
    ss.rng_counter = rng.counter;
    ss.has_modifiers = has_modifiers;

    BatchRequest sreq{};
    sreq.bucket_slots = 1;
    sreq.verify_bucket_rows = (active_rows > 1) ? active_rows : 0;
    sreq.active_slots = 1;
    sreq.total_rows = active_rows;
    sreq.slots = std::span<const SlotInput>(&si, 1);
    sreq.sampling = std::span<const SlotSampling>(&ss, 1);
    sreq.draft_token_ids = draft_tokens.subspan(0, static_cast<std::size_t>(k_draft));

    state_->batch_sampler.stage_request(sreq, s);
    state_->batch_sampler.emit_apply_and_sample(logits_dev, arch_.logits_stride, sreq, s,
                                                has_modifiers);
    CUDA_CHECK(cudaMemcpyAsync(dev_blk->verified_tokens, state_->batch_sampler.sampled_tokens_dev(),
                               static_cast<std::size_t>(active_rows) * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0],
                               state_->batch_sampler.slot_accepted_tokens_dev(), sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[1], state_->batch_sampler.slot_errors_dev(),
                               sizeof(SlotError), cudaMemcpyDeviceToDevice, s));
    chain_done_[0].record(s);
    cuda::sync_download(chain_done_[0]);

    const auto err =
        static_cast<SlotError>(static_cast<const volatile int32_t*>(host_blk->chain_tokens)[1]);
    if (err != SlotError::none) throw std::runtime_error("invalid_logits");
    const int emitted_val = static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
    const int raw_emitted = std::clamp(emitted_val, 1, active_rows);
    for (int i = 0; i < raw_emitted; ++i) {
        emitted_out[static_cast<std::size_t>(i)] =
            static_cast<const volatile int32_t*>(host_blk->verified_tokens)[i];
    }
    const int acc = raw_emitted - 1;
    if (m > 1) {
        rollback_verify_state(*state_, scratch_->backup, scratch_->out(m), nullptr, pos, nullptr,
                              raw_emitted, m, arch_, s);
    }
    if (sp.temperature > 0.0f) rng.counter += static_cast<uint64_t>(raw_emitted);
    return acc;
}

void Model::verify_constrained_round(std::span<const int32_t> batch_in, int pos, int rem_ctx,
                                     const draft::Proposal& prop, const head::SamplingParams& sp,
                                     head::SamplerRng& rng, bool has_modifiers,
                                     TokenConstraint* constraint, MappedControlBlock* host_blk,
                                     MappedControlBlock* dev_blk, Stream s, int& m_out,
                                     int& acc_out, std::span<int32_t> round_tokens) {
    const int k_in = std::max(0, static_cast<int>(batch_in.size()) - 1);
    const int m = k_in > 0 ? pick_host_width(k_in, rem_ctx, verify_widths_) : 1;
    const int k_valid = std::min(k_in, m - 1);
    m_out = m;

    std::array<int32_t, ctrl::k_max_draft_tokens + 1> padded{};
    padded[0] = batch_in[0];
    for (int i = 0; i < k_valid; ++i) {
        padded[static_cast<std::size_t>(i + 1)] = batch_in[static_cast<std::size_t>(i + 1)];
    }
    ctrl::set_step_inputs(padded.data(), m, pos, scratch_->token_dev, scratch_->pos_dev, s);
    host_blk->selected_width = m;
    if (m > 1) save_verify_state(*state_, scratch_->backup, scratch_->pos_dev, m, arch_, s);
    (void)run_step(m);

    const DecodeOut& out_m = scratch_->out(m);
    const std::span<const int32_t> valid_drafts(padded.data() + 1,
                                                static_cast<std::size_t>(k_valid));
    const BitmaskBuf bm{scratch_->bitmask_rows_host, scratch_->bitmask_dev, scratch_->bitmask_words,
                        scratch_->bitmask_stride_words};
    apply_batch_bitmask(bm, out_m.logits, arch_.vocab_unpadded, arch_.logits_stride, valid_drafts,
                        constraint, s);

    if (m == 1 || has_modifiers) {
        acc_out = verify_logits_with_sampler(out_m.logits, m, pos, valid_drafts, sp, rng,
                                             has_modifiers, host_blk, dev_blk, round_tokens, s);
        return;
    }

    draft::Proposal clipped = prop;
    clipped.max_tokens = k_valid;
    clipped.host_count = k_valid;
    clipped.count_dev = nullptr;
    verify_logits(out_m.logits, m, clipped, sp, rng, nullptr, scratch_->accept_result_dev, s);
    acc_out = std::clamp(finish_linear_verify(m, host_blk, dev_blk, round_tokens, s), 0, k_valid);
}

void Model::verify_linear_round(int rem_ctx, bool can_switch, bool greedy, bool forced,
                                bool has_modifiers, bool use_pruned_topk, int generated_tokens,
                                std::span<const int32_t> forced_tokens, const ctrl::Widths& widths,
                                const draft::Proposal& prop, const head::SamplingParams& sp,
                                const head::SamplingParams& sp_topk, head::SamplerRng& rng,
                                MappedControlBlock* host_blk, MappedControlBlock* dev_blk, Stream s,
                                int& m_out, int& acc_out, std::span<int32_t> round_tokens) {
    int m = 1;
    bool used_pruned = false;
    bool used_pruned_topk = false;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;

    auto run_pruned_topk_head = [&](int width) {
        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s, {},
              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
        auto ids = c.alloc<int32_t>(width, sp.top_k);
        auto vals = c.alloc<float>(width, sp.top_k);
        topk_ids_dev = ids.data;
        topk_vals_dev = vals.data;
        const auto ph = pruned_unembed_.handle();
        make_lm_head().topk(
            c, {reinterpret_cast<const __nv_bfloat16*>(scratch_->out(width).xf), width, arch_.hidden},
            nn::HeadTopkArgs{
                .mode = nn::FastHeadMode::pruned_topk,
                .top_k = sp.top_k,
                .ids_out = topk_ids_dev,
                .vals_out = topk_vals_dev,
                .pruned = &ph,
                .round_bf16_out = true,
            });
        used_pruned_topk = true;
    };

    if (can_switch) {
        verify_switch_graph_.launch(s);
        perf::state().spec_graph.record_replay();
        chain_done_[0].record(s);
        cuda::sync_download(chain_done_[0]);
        m = static_cast<const volatile int32_t&>(host_blk->selected_width);
        if (use_pruned_topk) {
            run_pruned_topk_head(m);
        } else {
            const DecodeOut& out_m = scratch_->out(m);
            nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s, {},
              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
            make_lm_head().forward(
                hc, {reinterpret_cast<const __nv_bfloat16*>(out_m.xf), m, arch_.hidden},
                {out_m.logits, m, arch_.logits_stride});
        }
    } else {
        if (prop.host_count >= 0) {
            m = pick_host_width(prop.host_count, rem_ctx, verify_widths_);
            if (m > 1 && prop.tokens_dev != nullptr) {
                const int n_d = std::min(m - 1, prop.max_tokens);
                ctrl::verify_select(nullptr, prop.tokens_dev, prop.count_dev, n_d,
                                    k_default_spec_threshold, widths, scratch_->token_dev,
                                    scratch_->verify_width_dev, 0, s);
            }
        } else if (rem_ctx >= 2 && prop.tokens_dev != nullptr && prop.max_tokens >= 1) {
            const int max_d = std::min(prop.max_tokens, ctrl::k_max_draft_tokens);
            ctrl::verify_select(prop.confidences_dev, prop.tokens_dev, prop.count_dev, max_d,
                                k_default_spec_threshold, widths, scratch_->token_dev,
                                &dev_blk->selected_width, 0, s);
            chain_done_[0].record(s);
            cuda::sync_download(chain_done_[0]);
            m = static_cast<const volatile int32_t&>(host_blk->selected_width);
            while (m > rem_ctx) {
                int smaller = 1;
                for (int w : verify_widths_) {
                    if (w < m && w <= rem_ctx) smaller = w;
                }
                m = smaller;
            }
        }

        host_blk->selected_width = m;
        if (m > 1) save_verify_state(*state_, scratch_->backup, scratch_->pos_dev, m, arch_, s);

        const bool want_pruned_greedy =
            greedy && !forced && !has_modifiers && pruned_unembed_.ready;
        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
        auto run_eager_no_head = [&](int width) {
            const int slot = width_slot(width);
            run_decode(width, scratch_->pos_dev, step_has_history_[static_cast<std::size_t>(slot)],
                       record_taps, s, nullptr, nullptr, false);
        };

        if (want_pruned_greedy && !cfg_.use_cuda_graphs) {
            run_eager_no_head(m);
            nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s, {},
              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
            const auto ph = pruned_unembed_.handle();
            make_lm_head().topk(
                hc, {reinterpret_cast<const __nv_bfloat16*>(scratch_->out(m).xf), m, arch_.hidden},
                nn::HeadTopkArgs{
                    .mode = nn::FastHeadMode::pruned_argmax,
                    .top_k = 1,
                    .ids_out = scratch_->sampled_dev,
                    .pruned = &ph,
                });
            used_pruned = true;
        } else if (want_pruned_greedy && m == 1) {
            run_greedy_step1();
            used_pruned = true;
        } else if (use_pruned_topk && m == 1) {
            run_topk_step1(sp.top_k, true, sp, rng);
            used_pruned = true;
        } else if (use_pruned_topk && !cfg_.use_cuda_graphs) {
            run_eager_no_head(m);
            run_pruned_topk_head(m);
        } else {
            (void)run_step(m);
        }
    }

    m_out = m;
    const DecodeOut& out_m = scratch_->out(m);

    if (m == 1) {
        if (forced && static_cast<std::size_t>(generated_tokens) < forced_tokens.size()) {
            round_tokens[0] = forced_tokens[static_cast<std::size_t>(generated_tokens)];
        } else if (used_pruned) {
            CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                       sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
            round_tokens[0] = read_chain_token(host_blk, chain_done_[0], s);
        } else if (used_pruned_topk) {
            head::sample_topk(topk_ids_dev, topk_vals_dev, 1, sp.top_k, sp_topk, rng,
                              &dev_blk->chain_tokens[0], s);
            round_tokens[0] = read_chain_token(host_blk, chain_done_[0], s);
        } else {
            (void)verify_logits_with_sampler(out_m.logits, 1, state_->length, {}, sp, rng,
                                             has_modifiers, host_blk, dev_blk, round_tokens, s);
        }
        acc_out = 0;
        return;
    }

    if (has_modifiers && !forced) {
        const int n_d = std::min(m - 1, prop.max_tokens);
        std::array<int32_t, ctrl::k_max_draft_tokens> d_host{};
        const int downloaded = download_draft_tokens(prop, n_d, scratch_->bitmask_draft_count_host,
                                                     scratch_->bitmask_draft_tokens_host, s);
        const int k_d = std::min(downloaded, m - 1);
        for (int i = 0; i < k_d; ++i) {
            d_host[static_cast<std::size_t>(i)] = scratch_->bitmask_draft_tokens_host[i];
        }
        acc_out = verify_logits_with_sampler(
            out_m.logits, m, state_->length,
            std::span<const int32_t>(d_host.data(), static_cast<std::size_t>(k_d)), sp, rng, true,
            host_blk, dev_blk, round_tokens, s);
        return;
    }

    if (used_pruned) {
        head::verify_accept_greedy(scratch_->sampled_dev, m, prop, scratch_->accept_result_dev, s);
    } else if (used_pruned_topk) {
        head::verify_accept_topk(topk_ids_dev, topk_vals_dev, m, sp.top_k, prop, sp_topk, rng,
                                 scratch_->accept_result_dev, s);
    } else {
        verify_logits(out_m.logits, m, prop, sp, rng, forced ? dev_blk->forced_window : nullptr,
                      scratch_->accept_result_dev, s);
    }
    acc_out = finish_linear_verify(m, host_blk, dev_blk, round_tokens, s);
}

struct Model::SpecSession {
    Model* model = nullptr;
    draft::Drafter* drafter = nullptr;
    MappedControlBlock* host_blk = nullptr;
    MappedControlBlock* dev_blk = nullptr;
    Stream stream = nullptr;
    ctrl::Widths widths{};
    int max_verify_w = 1;
    bool forced = false;
    bool greedy = false;
    bool has_modifiers = false;
    bool supports_pruned_topk = false;
    bool can_wide_verify = false;
    bool use_greedy_switch = false;
    bool use_device_overlap = false;
    bool use_tree_spec = false;
    bool tree_commit_pending = false;
    bool last_is_dflash_tree = false;
    uint16_t* last_taps_dev = nullptr;

    void wait_pending_tree_commit() noexcept {
        if (!tree_commit_pending) return;
        if (model->dflash_tree_.join_event) {
            const cudaError_t err =
                cudaStreamWaitEvent(stream, model->dflash_tree_.join_event.get(), 0);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                char msg[192];
                std::snprintf(msg, sizeof(msg),
                              "inkling2: pending tree commit wait failed: %s",
                              cudaGetErrorString(err));
                try {
                    log::warn(msg);
                } catch (...) {
                }
            }
        }
        tree_commit_pending = false;
    }
};

struct Model::SpecHooks {
    static spec::VerifyCaps verify_caps(void* p, const Sampling& sampling, bool has_modifiers,
                                        const draft::Drafter& drafter) noexcept {
        auto* s = static_cast<SpecSession*>(p);
        Model* m = s->model;
        const head::SamplingParams sp = to_sampling_params(sampling);
        const bool forced = !sampling.forced.empty();
        const bool greedy = (sp.temperature <= 0.0f) || forced;
        const int topk_limit = (m->weights_->unembed.format == weights::QuantFormat::bf16)
                                   ? head::pruned::k_max_top_k
                                   : 8;
        s->forced = forced;
        s->greedy = greedy;
        s->has_modifiers = has_modifiers;
        s->supports_pruned_topk = !greedy && !forced && !has_modifiers && m->pruned_unembed_.ready &&
                                  sp.top_k >= 1 && sp.top_k <= topk_limit;
        s->can_wide_verify =
            !forced && !has_modifiers && m->has_width(8) && (m->scratch_->max_prefill_chunk >= 16);

        const draft::Proposal fixed_prop = drafter.proposal_buffers();
        s->use_greedy_switch = m->has_verify_switch_ && greedy && !has_modifiers &&
                               (m->drafter_ == &drafter) && (fixed_prop.tokens_dev != nullptr);
        s->use_device_overlap =
            s->use_greedy_switch && !forced && drafter.supports_device_overlap();
        s->use_tree_spec = s->use_device_overlap && m->tree_spec_.verify_ready &&
                           (m->tree_spec_.bound_prop != nullptr) &&
                           (m->tree_spec_.bound_prop == drafter.native_tree_proposal_dev()) &&
                           (m->tree_spec_.record_host.data() != nullptr);

        try {
            m->prepare_spec_graphs(s->use_greedy_switch, s->use_tree_spec, s->use_device_overlap,
                                   forced, s->widths, fixed_prop, *s->drafter, s->dev_blk,
                                   s->stream);
        } catch (...) {
            s->use_greedy_switch = false;
            s->use_tree_spec = false;
            s->use_device_overlap = false;
        }

        spec::VerifyCaps caps = spec::VerifyCaps::none;
        if (drafter.supports_tree_mode() && m->has_width(k_inkling2_max_tree_nodes) &&
            !has_modifiers && !forced) {
            if (greedy) caps = caps | spec::VerifyCaps::tree_greedy;
            if (s->supports_pruned_topk) caps = caps | spec::VerifyCaps::tree_topk;
        }
        if (s->can_wide_verify) {
            caps = caps | spec::VerifyCaps::wide_linear_verify | spec::VerifyCaps::wide_sampled;
        }
        if (m->has_verify_switch_ && m->drafter_ == &drafter && fixed_prop.tokens_dev != nullptr &&
            !forced) {
            caps = caps | spec::VerifyCaps::device_overlap;
        }
        return caps;
    }

    static int live_max_ctx(void* p) noexcept {
        return static_cast<SpecSession*>(p)->model->state_->kv.mapped_ctx;
    }

    static void update_slot0_pos(void* p, int pos) noexcept {
        static_cast<SpecSession*>(p)->model->state_->length = pos;
    }

    static void on_spec_exit(void* p) noexcept {
        auto* s = static_cast<SpecSession*>(p);
        try {
            s->wait_pending_tree_commit();
        } catch (...) {
            s->tree_commit_pending = false;
        }
    }

    static bool allow_branching_tree(void* p, int pos) noexcept {
        auto* s = static_cast<SpecSession*>(p);
        Model* m = s->model;
        const int rem_ctx = m->state_->kv.mapped_ctx - pos;
        if (rem_ctx < k_inkling2_max_tree_nodes) return false;
        if (s->drafter->kind() == draft::Kind::hybrid) {
            return s->can_wide_verify && (!m->wide_.initialized || m->wide_.max_tokens >= 16) &&
                   rem_ctx >= 16;
        }
        return true;
    }

    static int prepare_wide_verify(void* p, int) {
        auto* s = static_cast<SpecSession*>(p);
        Model* m = s->model;
        if (!m->ensure_wide_verify(s->stream)) return 0;
        return std::min(m->wide_.max_tokens, m->scratch_->max_prefill_chunk);
    }

    static int download_draft(void* p, const draft::Proposal& prop, int max_tokens,
                              std::span<int32_t> out_tokens) {
        auto* s = static_cast<SpecSession*>(p);
        Model* m = s->model;
        const int cap = std::min({max_tokens, ctrl::k_max_draft_tokens,
                                  static_cast<int>(out_tokens.size())});
        if (cap <= 0) return 0;
        const int k = download_draft_tokens(prop, cap, m->scratch_->bitmask_draft_count_host,
                                            m->scratch_->bitmask_draft_tokens_host, s->stream);
        for (int i = 0; i < k; ++i) {
            out_tokens[static_cast<std::size_t>(i)] = m->scratch_->bitmask_draft_tokens_host[i];
        }
        return k;
    }

    static const float* decode_single_logits(void* p, int32_t anchor, int pos) {
        auto* s = static_cast<SpecSession*>(p);
        s->wait_pending_tree_commit();
        s->last_taps_dev = s->drafter->has_taps() ? s->model->scratch_->out(1).taps : nullptr;
        return s->model->decode_logits(anchor, pos);
    }

    static PrefillResult prefill_forced(void* p, std::span<const int32_t> feed, int start_pos,
                                        bool record_taps, bool wants_logits, CancelToken cancel,
                                        draft::Drafter* drafter) {
        auto* s = static_cast<SpecSession*>(p);
        Model* m = s->model;
        s->wait_pending_tree_commit();
        std::vector<int32_t> pages_copy;
        if (m->state_->batch_pool_initialized && !m->state_->slots.host_slot_pages.empty()) {
            pages_copy = m->state_->slots.host_slot_pages[0];
        }
        return m->prefill(PrefillRequest{.tokens = feed,
                                         .start_pos = start_pos,
                                         .record_taps = record_taps,
                                         .cancel = cancel,
                                         .slot_id = 0,
                                         .page_ids = pages_copy,
                                         .total_seq_tokens =
                                             start_pos + static_cast<int>(feed.size()),
                                         .wants_logits = wants_logits},
                          drafter);
    }

    static const uint16_t* taps_dev(void* p) noexcept {
        auto* s = static_cast<SpecSession*>(p);
        return s->last_taps_dev;
    }

    static spec::VerifyStepOutcome verify_step(void* p, const spec::VerifyStepRequest& req,
                                               draft::Drafter& drafter) {
        auto* s = static_cast<SpecSession*>(p);
        Model* m = s->model;
        s->wait_pending_tree_commit();
        s->last_is_dflash_tree = false;

        spec::VerifyStepOutcome out{};
        head::SamplerRng rng = req.rng;
        head::SamplingParams sp_topk = req.sampling;
        sp_topk.softcap = 0.0f;
        const int rem_ctx = m->state_->kv.mapped_ctx - req.pos;
        const draft::Proposal& prop = *req.proposal;
        std::array<uint8_t, 8> round_path{};
        int verified_m = req.m;
        int acc = 0;

        if (req.is_wide) {
            int32_t next_tok = 0;
            m->verify_wide_round(req.tokens, req.pos, req.record_taps, s->greedy,
                                 s->supports_pruned_topk, req.sampling, rng,
                                 req.constrain_round ? req.constraint : nullptr, s->stream, acc,
                                 next_tok);
            for (int i = 0; i < acc; ++i) {
                out.emitted[static_cast<std::size_t>(i)] =
                    req.tokens[static_cast<std::size_t>(i + 1)];
            }
            out.emitted[static_cast<std::size_t>(acc)] = next_tok;
            out.emitted_filled = true;
            out.verified_rows = static_cast<int>(req.tokens.size());
            out.taps_dev = req.record_taps ? m->wide_.taps_dev : nullptr;
        } else if (req.is_tree) {
            const int32_t anchor_in[1] = {req.tokens[0]};
            ctrl::set_step_inputs(anchor_in, 1, req.pos, m->scratch_->token_dev,
                                  m->scratch_->pos_dev, s->stream);
            verified_m = k_inkling2_max_tree_nodes;
            m->verify_dflash_tree_round(static_cast<const kernels::TreeSpec*>(req.tree_spec_dev),
                                        s->greedy, req.record_taps, req.sampling, rng, s->stream,
                                        acc, out.emitted, round_path);
            s->last_is_dflash_tree = true;
            out.is_tree_actual = true;
            out.emitted_filled = true;
            out.verified_rows = verified_m;
            out.commit.count = acc + 1;
            for (int k = 0; k <= acc; ++k) {
                out.commit.path[static_cast<std::size_t>(k)] =
                    static_cast<int16_t>(round_path[static_cast<std::size_t>(k)]);
            }
            out.taps_dev = req.record_taps ? m->scratch_->out(verified_m).taps : nullptr;
        } else if (req.constrain_round) {
            m->verify_constrained_round(req.tokens, req.pos, rem_ctx, prop, req.sampling, rng,
                                        req.has_modifiers, req.constraint, s->host_blk, s->dev_blk,
                                        s->stream, verified_m, acc, out.emitted);
            out.emitted_filled = true;
            out.verified_rows = verified_m;
            out.taps_dev = req.record_taps ? m->scratch_->out(verified_m).taps : nullptr;
        } else {
            const int32_t anchor_in[1] = {req.tokens[0]};
            ctrl::set_step_inputs(anchor_in, 1, req.pos, m->scratch_->token_dev,
                                  m->scratch_->pos_dev, s->stream);
            if (req.is_forced) {
                for (int i = 0; i < 8; ++i) {
                    const std::size_t idx =
                        static_cast<std::size_t>(req.generated_tokens + i);
                    s->host_blk->forced_window[i] =
                        idx < req.forced_tokens.size() ? req.forced_tokens[idx] : 0;
                }
            }

            const bool can_switch = req.is_device_overlap ||
                                    (req.is_forced && s->use_greedy_switch &&
                                     rem_ctx >= s->max_verify_w && prop.host_count < 0);
            const bool crossing_tree_edge =
                s->use_device_overlap && !drafter.native_tree_enabled_at(req.pos) &&
                drafter.native_tree_enabled_at(req.pos + s->max_verify_w + draft::Dspark::k_block);
            const bool do_overlap =
                req.is_device_overlap && s->use_device_overlap && !crossing_tree_edge &&
                (rem_ctx >= s->max_verify_w + draft::Dspark::k_block);
            const bool round_tree_active = can_switch && s->use_tree_spec &&
                                           m->tree_spec_.accept_ready &&
                                           drafter.native_tree_enabled_at(req.pos);

            if (round_tree_active) {
                m->tree_spec_.verify_graph.launch(s->stream);
                m->tree_spec_.accept_graph.launch(s->stream);
                perf::state().spec_graph.record_replay();
                m->chain_done_[0].record(s->stream);
                if (do_overlap) {
                    out.overlapped_prop = drafter.advance_device(req.pos, s->stream);
                    out.used_device_overlap = true;
                }
                cuda::sync_download(m->chain_done_[0]);

                kernels::draft::TreeAcceptRecord trec{};
                std::memcpy(&trec, m->tree_spec_.record_host_ptr(), sizeof(trec));
                verified_m = trec.m;
                acc = trec.accepted;
                out.is_tree_actual = (trec.is_tree != 0);
                out.commit.count = trec.path_len;
                for (int k = 0; k < trec.path_len; ++k) {
                    out.commit.path[static_cast<std::size_t>(k)] =
                        static_cast<int16_t>(trec.path[k]);
                }
                for (int k = 0; k <= acc; ++k) {
                    out.emitted[static_cast<std::size_t>(k)] = trec.tokens[k];
                }
            } else if (can_switch && s->use_greedy_switch) {
                m->verify_switch_graph_.launch(s->stream);
                m->scratch_->greedy_accept_graph.launch(s->stream);
                perf::state().spec_graph.record_replay();
                m->chain_done_[0].record(s->stream);
                if (do_overlap) {
                    out.overlapped_prop = drafter.advance_device(req.pos, s->stream);
                    out.used_device_overlap = true;
                }
                cuda::sync_download(m->chain_done_[0]);

                const ctrl::VerifyRecord rec = unpack_verify_record(s->host_blk, out.emitted);
                verified_m = rec.m;
                acc = rec.accepted;
            } else {
                const bool use_linear_pruned_topk =
                    s->supports_pruned_topk &&
                    (prop.mode != draft::Mode::distribution || prop.sparse_ids_dev != nullptr);
                m->verify_linear_round(rem_ctx, can_switch, s->greedy, req.is_forced,
                                       req.has_modifiers, use_linear_pruned_topk,
                                       req.generated_tokens, req.forced_tokens, s->widths, prop,
                                       req.sampling, sp_topk, rng, s->host_blk, s->dev_blk,
                                       s->stream, verified_m, acc, out.emitted);
            }
            out.emitted_filled = true;
            out.verified_rows = verified_m;
            out.taps_dev = req.record_taps ? m->scratch_->out(verified_m).taps : nullptr;
        }

        out.accepted = acc;
        out.next_token = out.emitted[static_cast<std::size_t>(std::max(0, acc))];
        out.rng_counter_after = rng.counter;
        s->last_taps_dev = const_cast<uint16_t*>(out.taps_dev);
        return out;
    }

    static void commit_or_rollback(void* p, const spec::StateCommit& sc) {
        auto* s = static_cast<SpecSession*>(p);
        Model* m = s->model;
        std::array<uint8_t, 8> path{};
        const int path_n = std::clamp(sc.tree_commit.count, 0, 8);
        for (int k = 0; k < path_n; ++k) {
            path[static_cast<std::size_t>(k)] =
                static_cast<uint8_t>(sc.tree_commit.path[static_cast<std::size_t>(k)]);
        }
        uint16_t* const taps_m =
            sc.record_taps
                ? (sc.is_wide ? m->wide_.taps_dev : m->scratch_->out(sc.verified_rows).taps)
                : nullptr;
        if (sc.is_wide) {
            m->commit_wide_state(sc.round_pos, sc.verified_rows, sc.keep_rows, s->stream);
        } else if (sc.is_tree) {
            const float* hist[4]{};
            hist_ptrs_for(m->scratch_->out(sc.verified_rows), hist);
            if (s->last_is_dflash_tree) {
                compact_tree_taps(taps_m, path, sc.keep_rows, m->arch_.hidden, s->stream);
            }
            if (!sc.is_terminal && !sc.used_device_overlap && s->last_is_dflash_tree &&
                m->capture_stream_.get() != nullptr) {
                m->dflash_tree_.fork_event.record(s->stream);
                m->dflash_tree_.fork_event.wait(m->capture_stream_.get());
                m->state_->compact_tree(sc.round_pos, sc.verified_rows, path.data(), sc.keep_rows,
                                        m->scratch_->backup, hist, m->capture_stream_.get());
                m->dflash_tree_.join_event.record(m->capture_stream_.get());
                s->tree_commit_pending = true;
            } else {
                m->state_->compact_tree(sc.round_pos, sc.verified_rows, path.data(), sc.keep_rows,
                                        m->scratch_->backup, hist, s->stream);
            }
        } else if (sc.verified_rows > 1 && sc.keep_rows < sc.raw_accepted_rows) {
            rollback_verify_state(*m->state_, m->scratch_->backup,
                                  m->scratch_->out(sc.verified_rows), nullptr, sc.round_pos,
                                  nullptr, sc.keep_rows, sc.verified_rows, m->arch_, s->stream);
        }

        if (sc.used_device_overlap) {
            if (sc.is_terminal) {
                const int keep_acc = std::max(0, sc.keep_rows - 1);
                const std::span<const int32_t> acc_span =
                    sc.committed_tokens.subspan(0, static_cast<std::size_t>(keep_acc));
                if (!sc.truncated) {
                    s->drafter->finish_overlapped(acc_span, keep_acc + 1, s->stream);
                } else {
                    const int32_t* dev_acc = stage_verified_tokens(
                        s->host_blk, s->dev_blk, sc.is_wide, sc.committed_tokens, keep_acc);
                    s->drafter->finish_round(acc_span, dev_acc, taps_m, sc.round_pos + 1,
                                             s->stream);
                }
            } else {
                s->drafter->finish_overlapped(sc.committed_tokens, sc.keep_rows, s->stream);
            }
        }
    }
};

SpecStats Model::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "inkling2::run_spec_decode: null logits");
    if (state_->kv.mapped_ctx == 0) bind_single_stream(cfg_.max_ctx_tokens, cfg_.max_ctx_tokens);
    SEPPIA_CHECK(cfg_.enable_spec && !verify_widths_.empty(),
                 "inkling2::run_spec_decode: speculation not enabled");

    const Stream s = stream_.get();
    if (!state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.init(arch_.vocab_unpadded, 1, k_inkling2_max_tree_nodes, s, 0.0f,
                                   k_inkling2_max_tree_nodes, head::pruned::k_max_top_k);
    }
    SpecSession sess{};
    sess.model = this;
    sess.drafter = &drafter;
    sess.host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    sess.dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    sess.stream = s;
    sess.widths = pack_verify_widths(verify_widths_);
    sess.max_verify_w = verify_widths_.back();

    spec::Target target{};
    target.self = &sess;
    target.stream = s;
    target.vocab_size = arch_.vocab_unpadded;
    target.max_ctx_tokens = state_->kv.mapped_ctx;
    target.max_decode_m = sess.max_verify_w;
    target.max_wide_rows =
        std::min(draft::k_suffix_wide_max_tokens + 1, scratch_->max_prefill_chunk);
    target.max_tree_nodes = k_inkling2_max_tree_nodes;
    target.has_taps = drafter.has_taps();
    spec::bind_sampler_slot0(target, state_->batch_sampler, arch_.logits_stride);
    target.verify_caps = &SpecHooks::verify_caps;
    target.decode_single_logits = &SpecHooks::decode_single_logits;
    target.prefill_forced = &SpecHooks::prefill_forced;
    target.verify_step = &SpecHooks::verify_step;
    target.commit_or_rollback = &SpecHooks::commit_or_rollback;
    target.download_draft = &SpecHooks::download_draft;
    target.taps_dev = &SpecHooks::taps_dev;
    target.live_max_ctx_tokens = &SpecHooks::live_max_ctx;
    target.on_spec_exit = &SpecHooks::on_spec_exit;
    target.prepare_wide_verify = &SpecHooks::prepare_wide_verify;
    target.allow_branching_tree = &SpecHooks::allow_branching_tree;
    target.update_slot0_pos = &SpecHooks::update_slot0_pos;

    SpecRoundHook auto_grow_hook{};
    if (hook == nullptr) {
        auto_grow_hook.before_round = [this](int pos, int max_toks) {
            const int want = std::min(cfg_.max_ctx_tokens, pos + max_toks);
            if (want > state_->kv.mapped_ctx) {
                (void)grow_kv_pages(math::ceil_div(want, k_page_tokens));
            }
            return true;
        };
        hook = &auto_grow_hook;
    }

    return spec::Verify::run(target, first_logits_dev, start_pos, max_new_tokens, sampling,
                             stop_ids, drafter, on_tokens, cancel, prompt_ids, hook);
}

}  // namespace seppia::models::inkling2
