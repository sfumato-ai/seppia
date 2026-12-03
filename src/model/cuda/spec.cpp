#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/control/control.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "model/cuda/data.h"
#include "model/cuda/runtime.h"
#include "model/cuda/workspace.h"
#include "draft/cuda/dspark.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace seppia::model {
namespace {

namespace ctrl = kernels::control;
namespace dense = kernels::dense;
namespace head = kernels::head;

bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

head::SamplingParams make_sampling_params(const Sampling& sampling) noexcept {
    head::SamplingParams p{};
    p.temperature = sampling.temperature;
    p.top_k = sampling.top_k.value_or(0);
    p.top_p = sampling.top_p;
    p.softcap = 0.0f;
    return p;
}

void sample_one_logit_row(const float* logits_dev, const head::SamplingParams& params,
                          head::SamplerRng& rng, int32_t* out_dev, const head::Workspace& ws,
                          Stream stream) {
    if (params.temperature <= 0.0f) {
        head::argmax(logits_dev, 1, k_vocab_unpadded, k_logits_stride, out_dev, ws, stream);
    } else {
        head::sample(logits_dev, 1, k_vocab_unpadded, k_logits_stride, params, rng, out_dev, ws,
                     stream);
    }
}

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

void hist_ptrs_for(const Buffers& b, const float* (&out)[4]) noexcept {
    out[0] = b.hist_k;
    out[1] = b.hist_v;
    out[2] = b.hist_attn;
    out[3] = b.hist_mlp;
}

int32_t sample_host_token(const float* logits_dev, const head::SamplingParams& sp,
                          head::SamplerRng& rng, MappedControlBlock* host_blk,
                          MappedControlBlock* dev_blk, cuda::Event& done,
                          const head::Workspace& ws, Stream stream) {
    sample_one_logit_row(logits_dev, sp, rng, &dev_blk->chain_tokens[0], ws, stream);
    done.record(stream);
    done.sync();
    return static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
}

ctrl::VerifyRecord unpack_verify_record(const MappedControlBlock* host_blk,
                                        std::array<int32_t, 8>& round_tokens) noexcept {
    ctrl::VerifyRecord rec{};
    std::memcpy(&rec, &host_blk->verify_record, sizeof(rec));
    for (int i = 0; i < rec.accepted; ++i) {
        round_tokens[static_cast<std::size_t>(i)] = rec.drafts[i];
    }
    round_tokens[static_cast<std::size_t>(rec.accepted)] = rec.next;
    return rec;
}

FinishReason finish_reason_of(bool cancel, bool stop, bool len) noexcept {
    return cancel ? FinishReason::cancelled
           : stop ? FinishReason::stop
           : len  ? FinishReason::length
                  : FinishReason::ctx_limit;
}

}  // namespace

SpecStats Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "Runtime::run_plain_decode: null first_logits_dev");
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);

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
    const DecodeSlice& ds = ws_->borrow_decode();
    auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    const head::SamplingParams sp = make_sampling_params(sampling);
    head::SamplerRng rng{sampling.seed.value_or(0x9e3779b97f4a7c15ULL), 0};
    const bool forced = !sampling.forced.empty();

    if (forced) {
        int pos = start_pos;
        const float* cur_logits = first_logits_dev;
        for (int i = 0; i < max_new_tokens; ++i) {
            if (cancel.is_requested()) {
                stats.finish = FinishReason::cancelled;
                break;
            }
            int32_t tok = 0;
            if (static_cast<std::size_t>(i) < sampling.forced.size()) {
                if (i == 0) {
                    chain_done_[0].record(s);
                    chain_done_[0].sync();
                }
                tok = sampling.forced[static_cast<std::size_t>(i)];
            } else {
                tok = sample_host_token(cur_logits, sp, rng, host_blk, dev_blk, chain_done_[0],
                                        ds.head, s);
            }
            ++stats.generated_tokens;
            const bool keep_going = !on_tokens || on_tokens(std::span<const int32_t>(&tok, 1));
            if (!keep_going) {
                stats.finish = FinishReason::cancelled;
                break;
            }
            if (is_stop_token(tok, stop_ids)) {
                stats.finish = FinishReason::stop;
                break;
            }
            if (stats.generated_tokens >= max_new_tokens) {
                stats.finish = FinishReason::length;
                break;
            }
            if (pos >= cfg_.max_ctx_tokens) {
                stats.finish = FinishReason::ctx_limit;
                break;
            }
            cur_logits = decode_logits(tok, pos);
            ++pos;
            state_->length = pos;
        }
        return stats;
    }

    sample_one_logit_row(first_logits_dev, sp, rng, ws_->sampled_dev, ds.head, s);

    const bool use_pruned_greedy = (sp.temperature <= 0.0f) && pruned_unembed_.ready;
    int pos = start_pos;
    bool inflight_step = false;
    int inflight_pos = -1;

    auto launch_speculative_step = [&](int step_pos) {
        const int slot = step_pos & 1;
        ctrl::chain_advance(ws_->sampled_dev, ws_->token_dev, ws_->pos_dev, step_pos,
                            &dev_blk->chain_tokens[slot], state_->control_ptrs(), ws_->undo[slot],
                            s);
        chain_done_[slot].record(s);
        if (use_pruned_greedy) {
            run_greedy_step1();
        } else {
            const float* next_logits = run_step(1);
            sample_one_logit_row(next_logits, sp, rng, ws_->sampled_dev, ds.head, s);
        }
        inflight_step = true;
        inflight_pos = step_pos;
    };

    if (max_new_tokens > 1 && pos < cfg_.max_ctx_tokens) {
        launch_speculative_step(pos);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], ws_->sampled_dev, sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, s));
        chain_done_[0].record(s);
        inflight_step = false;
    }

    for (int i = 0; i < max_new_tokens; ++i) {
        const int slot = inflight_step ? (inflight_pos & 1) : 0;
        chain_done_[slot].sync();
        const int32_t tok = static_cast<const volatile int32_t*>(host_blk->chain_tokens)[slot];
        ++stats.generated_tokens;

        const bool keep_going = !on_tokens || on_tokens(std::span<const int32_t>(&tok, 1));
        const bool hit_stop = is_stop_token(tok, stop_ids);
        const bool hit_len = (stats.generated_tokens >= max_new_tokens);
        const bool hit_cancel = !keep_going || cancel.is_requested();
        const bool hit_ctx = (pos >= cfg_.max_ctx_tokens);

        if (hit_cancel || hit_stop || hit_len || hit_ctx) {
            if (inflight_step) {
                ctrl::chain_undo(state_->control_ptrs(), ws_->undo[inflight_pos & 1], inflight_pos,
                                 s);
                inflight_step = false;
            }
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
            state_->length = pos;
            break;
        }

        ++pos;
        state_->length = pos;

        if (stats.generated_tokens + 1 < max_new_tokens && pos < cfg_.max_ctx_tokens) {
            launch_speculative_step(pos);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], ws_->sampled_dev, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
            chain_done_[0].record(s);
            inflight_step = false;
        }
    }

    return stats;
}

SpecStats Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "Runtime::run_spec_decode: null first_logits_dev");
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);

    if (!cfg_.enable_spec || verify_widths_.empty()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel);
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
    const DecodeSlice& ds = ws_->borrow_decode();
    auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    const head::SamplingParams sp = make_sampling_params(sampling);
    head::SamplerRng rng{sampling.seed.value_or(0x9e3779b97f4a7c15ULL), 0};
    auto next_draft_seed = [&]() noexcept {
        return math::splitmix64(rng.seed ^ math::splitmix64(rng.counter++));
    };

    const bool forced = !sampling.forced.empty();
    const bool greedy = (sp.temperature <= 0.0f) || forced;
    const ctrl::Widths widths = pack_verify_widths(verify_widths_);
    const int max_verify_w = verify_widths_.back();

    int32_t initial = 0;
    if (forced) {
        chain_done_[0].record(s);
        chain_done_[0].sync();
        initial = sampling.forced[0];
    } else {
        initial = sample_host_token(first_logits_dev, sp, rng, host_blk, dev_blk, chain_done_[0],
                                    ds.head, s);
    }
    int32_t anchor = initial;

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
    const bool use_greedy_switch =
        has_verify_switch_ && greedy && (drafter_ == &drafter) &&
        (fixed_prop.tokens_dev != nullptr);

#if CUDART_VERSION >= 12080
    auto emit_greedy_verify_branch = [&](Stream cs, int m, const draft::Proposal& branch_prop,
                                         int32_t* argmax_dst, bool is_forced) {
        const Buffers& b = ws_->buffers(m);
        if (pruned_unembed_.ready && !is_forced) {
            head::pruned::argmax(b.xf, m, pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                                 argmax_dst, pruned_unembed_.ws, cs);
            head::verify_accept_greedy(argmax_dst, m, branch_prop, ws_->accept_result_dev, cs);
        } else {
            if (!is_forced) {
                dense::head(b.xf, m, weights_->unembed, b.logits, cfg_.facts,
                            cfg_.profile.precision.paths, cs);
            }
            const head::SamplingParams greedy_sp{0.0f, 0, 1.0f, 0.0f};
            head::SamplerRng dummy_rng{};
            head::VerifyScratch vsc{};
            vsc.probs_f32 = ds.verify_probs;
            vsc.resid_f32 = ds.verify_resid;
            vsc.forced_target_dev = is_forced ? dev_blk->forced_window : nullptr;
            head::verify_accept(b.logits, m, k_vocab_unpadded, k_logits_stride, branch_prop,
                                greedy_sp, dummy_rng, vsc, ws_->accept_result_dev, ds.head, cs);
        }
        const float* hist[4]{};
        hist_ptrs_for(b, hist);
        ctrl::verify_rollback(state_->control_ptrs(), ws_->backup, hist, ws_->pos_dev, 0,
                              &ws_->accept_result_dev->accepted, 0, m, cs);
    };

    if (use_greedy_switch &&
        (!ws_->has_greedy_accept_graph || ws_->greedy_accept_forced != forced)) {
        ws_->greedy_accept_graph.reset();
        ws_->greedy_accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, widths.n,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                ctrl::width_select(&dev_blk->selected_width, widths,
                                   static_cast<ctrl::ConditionalHandle>(h), cs);
            },
            [&](Stream cs, int branch_idx) {
                const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                emit_greedy_verify_branch(cs, m, fixed_prop, ws_->sampled_dev, forced);
                ctrl::verify_publish(&dev_blk->selected_width, &ws_->accept_result_dev->accepted,
                                     &ws_->accept_result_dev->next, ws_->token_dev,
                                     &dev_blk->verify_record, cs);
            });
        ws_->greedy_accept_forced = forced;
        ws_->has_greedy_accept_graph = true;
    }
#endif

    draft::DeviceDrafter* dspark =
        (use_greedy_switch && !forced &&
         (drafter.kind() == draft::Kind::dspark || drafter.kind() == draft::Kind::hybrid))
            ? static_cast<draft::DeviceDrafter*>(&drafter)
            : nullptr;
    const bool use_tree_spec =
        (dspark != nullptr) && decoder_->tree_spec().verify_ready &&
        (decoder_->tree_spec().bound_prop == dspark->tree_proposal_dev()) &&
        (decoder_->tree_spec().record_host.data() != nullptr);
#if CUDART_VERSION >= 12080
    if (use_tree_spec && !decoder_->tree_spec().accept_ready) {
        auto& ts = decoder_->tree_spec();
        const auto* tprop = dspark->tree_proposal_dev();
        ts.accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, 5,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                kernels::draft::tree_branch_select(ts.branch_dev(), static_cast<uint64_t>(h), cs);
            },
            [&](Stream cs, int br) {
                const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                const Buffers& b = ws_->buffers(bm);
                if (br < 3) {
                    draft::Proposal tree_lin_prop = fixed_prop;
                    tree_lin_prop.tokens_dev = tprop->tokens + 1;
                    emit_greedy_verify_branch(cs, bm, tree_lin_prop, ts.argmax_dev(), false);
                    kernels::draft::tree_publish_linear(
                        &dev_blk->selected_width, &ws_->accept_result_dev->accepted,
                        &ws_->accept_result_dev->next, ws_->token_dev,
                        static_cast<kernels::draft::TreeAcceptRecord*>(ts.record_dev_ptr()), cs);
                } else {
                    if (pruned_unembed_.ready) {
                        head::pruned::argmax(b.xf, bm, pruned_unembed_.unpadded_weights,
                                             pruned_unembed_.index, ts.argmax_dev(),
                                             pruned_unembed_.ws, cs);
                    } else {
                        dense::head(b.xf, bm, weights_->unembed, b.logits, cfg_.facts,
                                    cfg_.profile.precision.paths, cs);
                        head::argmax(b.logits, bm, k_vocab_unpadded, k_logits_stride,
                                     ts.argmax_dev(), ds.head, cs);
                    }
                    kernels::draft::tree_greedy_accept(
                        tprop, bm, ts.argmax_dev(), drafter.has_taps() ? b.taps : nullptr,
                        &ws_->accept_result_dev->accepted, &ws_->accept_result_dev->next,
                        static_cast<kernels::draft::TreeAcceptRecord*>(ts.record_dev_ptr()), cs);
                }
            });
        ts.accept_ready = true;
    }
#endif
    if (dspark != nullptr) {
        kernels::draft::RoundInputs ri{};
        ri.num_widths = widths.n;
        for (int i = 0; i < widths.n; ++i) {
            ri.widths[i] = widths.w[i];
            ri.taps_bf16[i] = ws_->buffers(widths.w[i]).taps;
        }
        ri.width_dev = &dev_blk->selected_width;
        ri.accepted_dev = &ws_->accept_result_dev->accepted;
        ri.next_greedy_dev = &ws_->accept_result_dev->next;
        ri.next_sampled_dev = &ws_->accept_result_dev->next;
        if (!dspark->has_round_binding(ri)) {
            dspark->bind_round(ri, capture_stream_.get());
        }
    }

    int pos = start_pos;
    draft::Proposal prop = drafter.propose(anchor, pos, sp.temperature, next_draft_seed(), s);
    std::array<int32_t, 8> round_tokens{};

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

        const int32_t anchor_in[1] = {anchor};
        ctrl::set_step_inputs(anchor_in, 1, pos, ws_->token_dev, ws_->pos_dev, s);

        if (forced) {
            for (int i = 0; i < 8; ++i) {
                const std::size_t idx = static_cast<std::size_t>(stats.generated_tokens + i);
                host_blk->forced_window[i] = idx < sampling.forced.size() ? sampling.forced[idx] : 0;
            }
        }

        const bool can_switch = has_verify_switch_ && (drafter_ == &drafter) &&
                                (rem_ctx >= max_verify_w) && (prop.host_count < 0);

        int m = 1;
        int acc = 0;
        int32_t bonus = 0;
        bool round_is_tree = false;
        std::array<uint8_t, 8> round_path{};

        const bool crossing_tree_edge = (dspark != nullptr) && !dspark->tree_enabled_at(pos) && dspark->tree_enabled_at(pos + max_verify_w + draft::Dspark::k_block);
        const bool overlap = can_switch && use_greedy_switch && (dspark != nullptr) && !crossing_tree_edge &&
                             (rem_ctx >= max_verify_w + draft::Dspark::k_block);
        const bool round_tree_active = use_tree_spec && decoder_->tree_spec().accept_ready && dspark->tree_enabled_at(pos);
        if (can_switch && round_tree_active) {
            auto& ts = decoder_->tree_spec();
            ts.verify_graph.launch(s);
            ts.accept_graph.launch(s);
            chain_done_[0].record(s);
            if (overlap) prop = dspark->advance_device(pos, s);
            chain_done_[0].sync();

            kernels::draft::TreeAcceptRecord trec{};
            std::memcpy(&trec, ts.record_host_ptr(), sizeof(trec));
            m = trec.m;
            acc = trec.accepted;
            bonus = trec.next;
            round_is_tree = (trec.is_tree != 0);
            for (int k = 0; k < trec.path_len; ++k) {
                round_path[static_cast<std::size_t>(k)] = trec.path[k];
            }
            for (int k = 0; k <= acc; ++k) {
                round_tokens[static_cast<std::size_t>(k)] = trec.tokens[k];
            }
        } else if (can_switch && use_greedy_switch) {
            verify_switch_graph_.launch(s);
            ws_->greedy_accept_graph.launch(s);
            chain_done_[0].record(s);
            if (overlap) prop = dspark->advance_device(pos, s);
            chain_done_[0].sync();

            const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
            m = rec.m;
            acc = rec.accepted;
            bonus = rec.next;
        } else {
            bool used_pruned = false;
            if (can_switch) {
                verify_switch_graph_.launch(s);
                chain_done_[0].record(s);
                chain_done_[0].sync();
                m = static_cast<const volatile int32_t&>(host_blk->selected_width);
                const Buffers& buf_m = ws_->buffers(m);
                dense::head(buf_m.xf, m, weights_->unembed, buf_m.logits, cfg_.facts,
                            cfg_.profile.precision.paths, s);
            } else {
                if (prop.host_count >= 0) {
                    m = pick_host_width(prop.host_count, rem_ctx, verify_widths_);
                    if (m > 1 && prop.tokens_dev != nullptr) {
                        const int n_d = std::min(m - 1, prop.max_tokens);
                        ctrl::verify_select(nullptr, prop.tokens_dev, prop.count_dev, n_d,
                                            k_default_spec_threshold, widths, ws_->token_dev,
                                            ws_->verify_width_dev, 0, s);
                    }
                } else if (rem_ctx >= 2 && prop.tokens_dev != nullptr && prop.max_tokens >= 1) {
                    const int max_d = std::min(prop.max_tokens, ctrl::k_max_draft_tokens);
                    ctrl::verify_select(prop.confidences_dev, prop.tokens_dev, prop.count_dev,
                                        max_d, k_default_spec_threshold, widths, ws_->token_dev,
                                        &dev_blk->selected_width, 0, s);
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
                    ctrl::verify_save(state_->control_ptrs(), ws_->backup, ws_->pos_dev, 0, m, s);
                }
                if (greedy && !forced && pruned_unembed_.ready && !cfg_.use_cuda_graphs) {
                    const int slot = width_slot(m);
                    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
                    const Buffers& bm = ws_->buffers(m);
                    decoder_->decode(bm, ws_->pos_dev, step_has_history_[static_cast<std::size_t>(slot)],
                                     record_taps, s, nullptr, nullptr, false);
                    head::pruned::argmax(bm.xf, m, pruned_unembed_.unpadded_weights,
                                         pruned_unembed_.index, ws_->sampled_dev,
                                         pruned_unembed_.ws, s);
                    used_pruned = true;
                } else if (greedy && !forced && pruned_unembed_.ready && m == 1) {
                    run_greedy_step1();
                    used_pruned = true;
                } else {
                    (void)run_step(m);
                }
            }

            const Buffers& buf_m = ws_->buffers(m);
            if (m == 1) {
                if (forced && static_cast<std::size_t>(stats.generated_tokens) <
                                  sampling.forced.size()) {
                    bonus = sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
                } else if (used_pruned) {
                    CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], ws_->sampled_dev,
                                               sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                    chain_done_[0].record(s);
                    chain_done_[0].sync();
                    bonus = static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
                } else {
                    bonus = sample_host_token(buf_m.logits, sp, rng, host_blk, dev_blk,
                                              chain_done_[0], ds.head, s);
                }
                acc = 0;
                round_tokens[0] = bonus;
            } else {
                if (used_pruned) {
                    head::verify_accept_greedy(ws_->sampled_dev, m, prop, ws_->accept_result_dev,
                                               s);
                } else {
                    head::VerifyScratch vsc{};
                    vsc.probs_f32 = ds.verify_probs;
                    vsc.resid_f32 = ds.verify_resid;
                    vsc.forced_target_dev = forced ? dev_blk->forced_window : nullptr;
                    head::verify_accept(buf_m.logits, m, k_vocab_unpadded, k_logits_stride, prop,
                                        sp, rng, vsc, ws_->accept_result_dev, ds.head, s);
                }
                const float* hist[4]{};
                hist_ptrs_for(buf_m, hist);
                ctrl::verify_rollback(state_->control_ptrs(), ws_->backup, hist, ws_->pos_dev, 0,
                                      &ws_->accept_result_dev->accepted, 0, m, s);
                ctrl::verify_publish(&dev_blk->selected_width, &ws_->accept_result_dev->accepted,
                                     &ws_->accept_result_dev->next, ws_->token_dev,
                                     &dev_blk->verify_record, s);
                chain_done_[0].record(s);
                chain_done_[0].sync();

                const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                acc = rec.accepted;
                bonus = rec.next;
            }
        }

        ++stats.rounds;
        stats.accepted_tokens += acc;

        const int round_len = acc + 1;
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

        const uint16_t* taps_m = drafter.has_taps() ? ws_->buffers(m).taps : nullptr;
        auto compact_tree_path = [&](int path_len) {
            const float* hist[4]{};
            hist_ptrs_for(ws_->buffers(m), hist);
            state_->compact_tree(pos, m, round_path.data(), path_len, ws_->backup, hist, s);
        };

        if (terminal) {
            const int keep_acc = emit_n - 1;
            if (round_is_tree) {
                compact_tree_path(keep_acc + 1);
            } else if (m > 1 && keep_acc < acc) {
                const float* hist[4]{};
                hist_ptrs_for(ws_->buffers(m), hist);
                ctrl::verify_rollback(state_->control_ptrs(), ws_->backup, hist, nullptr, pos,
                                      nullptr, keep_acc + 1, m, s);
            }
            if (overlap && keep_acc == acc) {
                dspark->finish_overlapped(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    keep_acc + 1, s);
            } else {
                for (int i = 0; i < keep_acc; ++i) {
                    host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
                }
                drafter.finish_round(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    keep_acc > 0 ? dev_blk->verified_tokens : nullptr, taps_m, pos + 1, s);
            }
            state_->length = pos + keep_acc + 1;
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
            break;
        }

        if (round_is_tree) compact_tree_path(acc + 1);

        if (overlap) {
            dspark->finish_overlapped(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                round_len, s);
        } else {
            for (int i = 0; i < round_len; ++i) {
                host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
            }
            prop = drafter.advance(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                dev_blk->verified_tokens, taps_m, pos + 1, sp.temperature, next_draft_seed(), s);
        }

        pos += round_len;
        state_->length = pos;
        anchor = bonus;
    }

    return stats;
}

}  // namespace seppia::model
