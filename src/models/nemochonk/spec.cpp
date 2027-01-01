#include "models/nemochonk/internal.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/mtp.h"

#include "core/check.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "nn/dispatch.h"
#include "spec/dflash2/config.h"
#include "spec/verify.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace seppia::models::nemochonk {

class NemochonkVerify final : public models::ModelVerify {
  public:
    NemochonkVerify(Model& model, const std::vector<int32_t>* slot0_pages,
                    const spec::Drafter* drafter) noexcept
        : models::ModelVerify(model, slot0_pages), m_(model), drafter_(drafter) {}

    spec::VerifyCaps caps(const Sampling& s, bool has_modifiers) const noexcept override {
        const State& st = m_.state();
        const bool greedy_plain =
            (s.temperature <= 0.0f) && !has_modifiers && s.forced.empty() && m_.pruned_head().ready;
        const bool seal_wide_ready = !kv::is_sealed(m_.kv_.format);
        spec::VerifyCaps out =
            seal_wide_ready ? spec::VerifyCaps::sealed_kv_wide : spec::VerifyCaps::none;
        if (greedy_plain) {
            if (seal_wide_ready) {
                out = out | spec::VerifyCaps::wide_linear_verify;
            }
            if (!m_.weights().embed_on_host) {
                out = out | spec::VerifyCaps::device_draft_handoff;
            }
            const bool use_taps = (m_.num_taps_ > 0 && st.dev_taps != nullptr);
            if (use_taps && drafter_ != nullptr && drafter_->caps().supports_tree &&
                m_.weights().moe_host_layers == 0 && !m_.weights().embed_on_host &&
                st.dev_tree_spec != nullptr && st.dev_tree_commit != nullptr &&
                st.dev_tree_emitted != nullptr && st.dev_taps_compact != nullptr) {
                out = out | spec::VerifyCaps::tree_greedy;
            }
        }
        return out;
    }

    int prepare_wide(int want_rows) override {
        if (kv::is_sealed(m_.kv_.format)) return k_max_decode_m;
        return want_rows > k_max_decode_m ? m_.ensure_wide_verify_ready(want_rows) : k_max_decode_m;
    }

    spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                        spec::Drafter*) override {
        State& st = m_.state_mut();
        const Stream s = m_.stream();
        const int rows = req.m;
        const int k_draft = std::max(0, rows - 1);
        const int vocab = m_.config().vocab_size;
        SEPPIA_CHECK(
            !kv::is_sealed(m_.kv_.format) || rows <= k_max_decode_m,
            "nemochonk::verify_step: sealed KV verify width exceeds k_max_decode_m");

        m_.flush_pending_gdp_if_needed(s);
        m_.ensure_mapped_ctx(req.pos + rows, s);

        const bool is_tree = spec::is_tree_path(req.path);
        const bool is_forced = (req.path == spec::VerifyPath::forced);
        const bool is_device_handoff = (req.delivery == spec::DraftDelivery::device_handoff);
        const bool use_step_io = !is_device_handoff;
        if (is_tree) {
            CUDA_CHECK(cudaMemcpyAsync(st.dev_tree_spec, req.tree_spec_dev,
                                       sizeof(seppia::kernels::TreeSpec), cudaMemcpyDeviceToDevice,
                                       s));
            m_.set_inputs(req.tokens.subspan(0, 1), req.pos);
            m_.step_io_.in_host()->active_rows = rows;
        } else if (is_device_handoff) {
            m_.set_inputs(req.tokens.subspan(0, 1), req.pos);
            m_.step_io_.in_host()->active_rows = rows;
            m_.stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(st.step_in_dev->tokens + 1, req.dev_draft_tokens,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else {
            m_.set_inputs(req.tokens, req.pos);
            if (m_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(st.decode_scratch.data(),
                                           st.decode_scratch.capacity_bytes(), s);
                nn::Embedding{m_.weights().embed, nullptr, &m_.paths(), m_.config().rms_norm_eps}
                    .forward_host(ec, req.tokens,
                                  nn::Tensor<__nv_bfloat16>{st.dev_embed_stage, rows,
                                                            m_.config().hidden});
            }
        }

        const int32_t* const bt = m_.slot0_block_table();
        const bool sparse = (req.pos + rows > m_.config().indexer_budget);
        const bool defer_gdp = (rows > 1);
        const bool record_dflash_taps =
            req.record_taps && m_.num_taps_ > 0 && st.dev_taps != nullptr;
        const bool fast_greedy_eligible =
            (req.sampling.temperature <= 0.0f) && !req.has_modifiers && !req.constrain_round() &&
            !is_forced && m_.pruned_head().ready;
        const nn::HeadSamplePath head_path =
            is_tree ? req.head_path
                    : nn::pick_head_path(nn::HeadSampleQuery{
                          .m = rows,
                          .top_k = fast_greedy_eligible ? 1 : 0,
                          .pruned_max_m = seppia::kernels::head::pruned::k_max_rows,
                          .pruned_max_k = seppia::kernels::head::pruned::k_max_top_k,
                          .has_pruned = m_.pruned_head().ready,
                      });
        const bool fast_greedy_verify = (head_path == nn::HeadSamplePath::pruned_argmax);
        float* const logits_dst =
            m_.solo_logits_dst(rows, head_path == nn::HeadSamplePath::dense_logits);

        const uint8_t flags = make_solo_step_flags(
            bt != nullptr, sparse, m_.edit_plan_.is_active(), rows, record_dflash_taps, is_tree,
            is_device_handoff);
        const nn::StepKey key = m_.make_step_key(
            rows, 1, static_cast<uint8_t>(head_path),
            static_cast<uint8_t>(rows > 1 ? nn::StepKind::wide_verify
                                          : nn::StepKind::linear_decode),
            flags);
        const int32_t* const tok_dev =
            is_tree ? st.dev_tree_spec->tokens : st.step_in_dev->tokens;

        auto emit_verify = [&](nn::Ctx& c) {
            m_.emit_step_body(c, key, rows, req.pos, st.step_in_dev->pos, tok_dev,
                              m_.weights().embed_on_host ? st.dev_embed_stage : nullptr, nullptr, 1,
                              false, defer_gdp, bt,
                              bt != nullptr ? m_.slots().max_pages_per_slot : 0, logits_dst,
                              st.dev_y_final, 0, record_dflash_taps ? st.dev_taps : nullptr,
                              is_tree ? st.dev_tree_spec : nullptr);
        };
        const cuda::GraphOutcome replay =
            m_.run_step_graphed(key, true, use_step_io, emit_verify);

        spec::VerifyStepOutcome out{};
        out.verified_rows = rows;
        out.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
        out.is_tree_actual = is_tree;
        out.rng_counter_after = req.rng.counter;
        out.taps_dev =
            record_dflash_taps
                ? reinterpret_cast<const uint16_t*>(is_tree ? st.dev_taps_compact : st.dev_taps)
                : reinterpret_cast<const uint16_t*>(st.dev_y_final);

        if (is_tree) {
            seppia::kernels::head::verify_accept_tree_greedy(
                st.dev_argmax, st.dev_tree_spec, st.dev_accept, st.dev_tree_commit,
                st.dev_tree_emitted, s);
            if (record_dflash_taps) {
                kernels::compact_taps_rows_bf16(st.dev_taps, st.dev_taps_compact,
                                                st.dev_tree_commit,
                                                m_.num_taps_ * m_.config().hidden, s);
            }
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(seppia::kernels::head::Acceptance),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(st.host_tree_commit_pinned, st.dev_tree_commit,
                                       sizeof(seppia::kernels::TreeCommit), cudaMemcpyDeviceToHost,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(st.host_tree_emitted_pinned, st.dev_tree_emitted,
                                       static_cast<std::size_t>(rows) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            out.accepted = std::clamp(st.host_accept_pinned->accepted, 0, rows - 1);
            out.next_token = st.host_accept_pinned->next;
            out.commit = *st.host_tree_commit_pinned;
            for (int i = 0; i < out.accepted; ++i) {
                out.emitted[static_cast<std::size_t>(i)] = st.host_tree_emitted_pinned[i];
            }
            out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
            out.emitted_filled = true;
            if (req.sampling.temperature > 0.0f) {
                out.rng_counter_after = req.rng.counter + static_cast<uint64_t>(out.accepted + 1);
            }
            return out;
        }

        if (fast_greedy_verify) {
            if (k_draft == 0) {
                CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                out.next_token = *st.host_out_token_pinned;
                return out;
            }
            const int32_t* prop_toks_dev = req.dev_draft_tokens;
            if (!is_device_handoff) {
                std::copy_n(req.tokens.data() + 1, k_draft, st.host_batch_tokens_pinned);
                CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_batch_tokens_pinned,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
                prop_toks_dev = st.dev_prop_tokens;
            }
            spec::Proposal ver_prop{};
            ver_prop.tokens_dev = const_cast<int32_t*>(prop_toks_dev);
            ver_prop.max_tokens = k_draft;
            ver_prop.host_count = k_draft;
            seppia::kernels::head::verify_accept_greedy(st.dev_argmax, rows, ver_prop,
                                                        st.dev_accept, s);
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(seppia::kernels::head::Acceptance),
                                       cudaMemcpyDeviceToHost, s));
            if (is_device_handoff) {
                CUDA_CHECK(cudaMemcpyAsync(st.host_batch_tokens_pinned, req.dev_draft_tokens,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
            }
            cuda::sync_download(s);
            out.accepted = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
            out.next_token = st.host_accept_pinned->next;
            if (is_device_handoff) {
                for (int i = 0; i < out.accepted; ++i) {
                    out.emitted[static_cast<std::size_t>(i)] = st.host_batch_tokens_pinned[i];
                }
                out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
                out.emitted_filled = true;
            }
            return out;
        }

        if (is_forced && spec::match_forced_draft(req.tokens, k_draft, req.forced_tokens,
                                                  req.generated_tokens, out)) {
            return out;
        }

        m_.sampler_.ensure_spec_rows(vocab, std::max(1, m_.slots_.max_slots), rows, s, 0.0f,
                                     seppia::kernels::head::pruned::k_max_top_k,
                                     [this] { m_.invalidate_step_graphs(); });

        const nn::BitmaskBuf bm{st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words,
                                st.bitmask_stride_words};
        const nn::SlotSampler::SoloVerifyOut res =
            m_.sampler_.verify_solo(nn::SlotSampler::SoloVerifyArgs{
                .logits_dev = logits_dst,
                .logits_stride_elems = vocab,
                .pos = req.pos,
                .rows = rows,
                .tokens = req.tokens,
                .sampling = req.sampling,
                .rng = req.rng,
                .has_modifiers = req.has_modifiers,
                .constraint = req.constraint,
                .bitmask = bm,
                .stream = s,
            });
        if (is_forced) {
            out.next_token = res.emitted[static_cast<std::size_t>(out.accepted)];
            out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
            out.emitted_filled = true;
            out.rng_counter_after = res.rng_counter_after;
            return out;
        }
        out.accepted = res.accepted;
        out.next_token = res.next_token;
        out.rng_counter_after = res.rng_counter_after;
        return out;
    }

    void commit_and_overlap(const spec::StateCommit& sc,
                            FunctionRef<void()> overlap_fn) override {
        State& st = m_.state_mut();
        const Stream s = m_.stream();
        const int32_t* const bt = m_.slot0_block_table();
        const int max_pages = bt != nullptr ? m_.slots().max_pages_per_slot : 0;

        if (sc.verified_rows > 1 && st.num_gdp > 0) {
            st.pending_gdp.arm_solo(0, sc.tree_commit, sc.round_pos);
            m_.flush_pending_gdp_if_needed(s);
        }
        const bool is_tree = spec::is_tree_path(sc.path);
        const bool need_seal = (sc.verified_rows > 1) || is_tree;
        models::commit_gqa_solo(m_.make_gqa_commit_target(), sc.round_pos, st.step_in_dev->pos,
                              sc.keep_rows, is_tree, need_seal,
                              is_tree ? st.dev_tree_commit : nullptr, bt, max_pages, s);
        if (is_tree && st.num_dsa > 0) {
            std::array<uint8_t*, kv::k_max_full_visits> idx_pools{};
            for (int f = 0; f < st.num_dsa; ++f) {
                idx_pools[static_cast<std::size_t>(f)] =
                    static_cast<uint8_t*>(m_.kv_.index_ptrs[static_cast<std::size_t>(f)]);
            }
            kernels::compact_qsa_idx_pool(idx_pools.data(), st.num_dsa, sc.round_pos,
                                          m_.config().indexer_head_dim, bt, max_pages,
                                          st.dev_tree_commit, s);
        }
        if (overlap_fn) overlap_fn();
    }

  private:
    Model& m_;
    const spec::Drafter* drafter_ = nullptr;
};

std::unique_ptr<spec::Drafter> Model::make_native_drafter(spec::Kind kind,
                                                           const spec::Settings& settings,
                                                           int max_ctx_tokens) {
    if (kind == spec::Kind::dspark) {
        throw std::invalid_argument(
            "nemochonk: --drafter " + std::string(spec::name_of(kind)) +
            " is unsupported (use mtp, dflash2, suffix, hybrid, or none)");
    }
    if (kind == spec::Kind::dflash2) return nullptr;
    const bool has_dflash2_src =
        settings.weights_path.has_value() && !settings.weights_path->empty() &&
        spec::dflash2::is_dflash2_checkpoint(*settings.weights_path);
    if (kind == spec::Kind::hybrid && has_dflash2_src) return nullptr;
    const bool has_mtp_src =
        weights_->has_embedded_mtp ||
        (settings.weights_path.has_value() && !settings.weights_path->empty());
    if (kind == spec::Kind::mtp) {
        SEPPIA_CHECK(has_mtp_src,
                     "nemochonk: --drafter mtp requires embedded MTP weights or --drafter-path");
        return make_mtp_drafter(*this, settings, max_ctx_tokens);
    }
    if (kind == spec::Kind::hybrid) {
        if (!has_mtp_src) return nullptr;
        return make_mtp_drafter(*this, settings, max_ctx_tokens);
    }
    return nullptr;
}

void Model::bind_drafter(spec::Drafter* drafter) {
    drafter_ = drafter;
    tap_slot_.clear();
    num_taps_ = 0;
    if (drafter != nullptr) {
        const auto tap_layers = drafter->caps().tap_layers;
        if (!tap_layers.empty()) {
            const int n_blocks = static_cast<int>(weights_->layers.size());
            tap_slot_.assign(static_cast<std::size_t>(n_blocks), -1);
            for (int lid : tap_layers) {
                SEPPIA_CHECK(lid >= 0 && lid < n_blocks,
                             "nemochonk::bind_drafter: tap layer out of range");
                SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(lid)] < 0,
                             "nemochonk::bind_drafter: duplicate tap layer");
                tap_slot_[static_cast<std::size_t>(lid)] = num_taps_++;
            }
        }
    }
    if (state_ != nullptr && state_->batch_pool_initialized) {
        state_->prefill_scratch_hwm = 0;
        ensure_taps_buffers();
        measure_and_alloc_decode_scratch();
    }
    sync_model_info();
}

int Model::ensure_wide_verify_ready(int want_tokens) {
    SEPPIA_CHECK(state_ != nullptr && state_->batch_pool_initialized,
                 "nemochonk: init_batch_pool must be called first");
    if (want_tokens <= k_max_decode_m) return k_max_decode_m;
    if (pruned_head_.ready) {
        return std::min(k_max_wide_verify_m, seppia::kernels::head::pruned::k_max_rows);
    }
    const int capped = std::min(want_tokens, k_max_wide_verify_m);
    if (state_->dev_batch_logits != nullptr && state_->batch_logits_rows >= capped) {
        return std::min(k_max_wide_verify_m, state_->batch_logits_rows);
    }
    if (state_->wide_verify_rows >= capped && state_->dev_wide_logits != nullptr) {
        return state_->wide_verify_rows;
    }
    const spec::WideVerifyPlan plan{
        .chunk_cap = k_max_wide_verify_m,
        .vram_floor_bytes = cfg_.vram_floor_bytes,
    };
    state_->dev_wide_logits = nullptr;
    const auto measure_wide = [this](nn::Ctx& c, int cand) {
        (void)c.alloc<float>(cand, model_.vocab_size);
    };
    const auto bind_wide = [this](int cand, nn::Ctx& c) {
        state_->dev_wide_logits = c.alloc<float>(cand, model_.vocab_size).data;
    };
    state_->wide_verify_rows =
        spec::init_wide_verify(plan, stream_.get(), state_->wide_verify_buf, measure_wide, bind_wide);
    return state_->wide_verify_rows;
}

spec::Stats Model::run_spec_decode(const SpecRequest& req,
                                   FunctionRef<bool(std::span<const int32_t>)> on_tokens) {
    SEPPIA_CHECK(state_ != nullptr && state_->batch_pool_initialized,
                 "nemochonk: init_batch_pool must be called first");
    SEPPIA_CHECK(req.drafter != nullptr || req.suffix != nullptr,
                 "nemochonk::run_spec_decode: null drafter and suffix");
    sampler_.ensure_spec_rows(model_.vocab_size, std::max(1, slots_.max_slots),
                              std::max(k_max_decode_m, state_->batch_logits_rows), stream_.get(),
                              0.0f, seppia::kernels::head::pruned::k_max_top_k,
                              [this] { invalidate_step_graphs(); });

    const std::vector<int32_t>* slot0_pages = nullptr;
    if (state_->batch_pool_initialized && !slots_.host_slot_pages.empty()) {
        slot0_pages = &slots_.host_slot_pages[0];
    }
    const uint16_t* taps_ptr =
        (num_taps_ > 0 && state_->dev_taps != nullptr)
            ? reinterpret_cast<const uint16_t*>(state_->dev_taps)
            : reinterpret_cast<const uint16_t*>(state_->dev_y_final);
    const spec::VerifyConfig cfg{
        .sampler = &sampler_,
        .budget = req.budget,
        .spill_moe = weights_->spill_moe.get(),
        .pending_spill_settle_rows = &state_->pending_spill_settle_rows,
        .slot0_pos = !slots_.host_slot_pos.empty() ? &slots_.host_slot_pos[0] : nullptr,
        .cur_pos = &state_->cur_pos,
        .taps_dev = taps_ptr,
        .stream = stream_.get(),
        .vocab_size = model_.vocab_size,
        .max_ctx_tokens = kv_.max_ctx,
        .logits_stride_elems = model_.vocab_size,
        .max_decode_m = k_max_decode_m,
        .max_wide_rows = kv::is_sealed(kv_.format) ? k_max_decode_m : k_max_wide_verify_m,
        .max_tree_nodes = k_nemochonk_max_tree_nodes,
        .evict_tree_nodes = 0,
        .has_taps = req.drafter != nullptr && req.drafter->caps().has_taps,
        .seal_wide_ready = !kv::is_sealed(kv_.format),
        .has_offloaded_experts = (weights_->moe_host_layers > 0),
        .use_decode_logits_for_m1 = true,
    };
    struct SessionScope {
        Model& rt;
        explicit SessionScope(Model& m) : rt(m) {
            rt.flush_pending_gdp_if_needed(rt.stream());
        }
        ~SessionScope() noexcept {
            try {
                rt.flush_pending_gdp_if_needed(rt.stream());
            } catch (...) {
                if (rt.state_) rt.state_->pending_gdp.reset();
            }
            if (rt.state_ && rt.state_->pending_spill_settle_rows > 0) {
                if (rt.weights_ && rt.weights_->spill_moe != nullptr) {
                    rt.weights_->spill_moe->settle_accepted(rt.state_->pending_spill_settle_rows);
                }
                rt.state_->pending_spill_settle_rows = 0;
            }
            rt.moe_tier_.refresh_stats();
        }
    } session(*this);

    NemochonkVerify vm(*this, slot0_pages, req.drafter);
    return spec::run_verify(vm, cfg, req.first_logits_dev, req.start_pos, req.max_new_tokens,
                            req.sampling, req.stop_ids, spec::Sources{req.drafter, req.suffix},
                            on_tokens, req.cancel, req.prompt_ids, req.sink, &draft_host_io_);
}

}  // namespace seppia::models::nemochonk
