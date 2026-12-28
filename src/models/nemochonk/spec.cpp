#include "models/nemochonk/internal.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/mtp.h"

#include "core/check.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/dflash2_config.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/verify.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

const int32_t* slot0_block_table_of(const State& st, const model::KvSlots& slots) noexcept {
    if (!st.batch_pool_initialized || slots.host_slot_pages.empty() ||
        slots.host_slot_pages[0].empty()) {
        return nullptr;
    }
    return slots.dev_block_tables;
}

}  // namespace

struct NemochonkSpecOps {
    static spec::VerifyCaps verify_caps(void* self, const Sampling& s, bool has_modifiers,
                                        const draft::Drafter& d) noexcept {
        auto& m = *static_cast<Model*>(self);
        const State& st = m.state();
        const bool greedy_plain =
            (s.temperature <= 0.0f) && !has_modifiers && s.forced.empty() && m.pruned_head().ready;
        spec::VerifyCaps caps = spec::VerifyCaps::sealed_kv_wide;
        if (greedy_plain) {
            caps = caps | spec::VerifyCaps::wide_linear_verify;
            if (!m.weights().embed_on_host) {
                caps = caps | spec::VerifyCaps::device_draft_handoff;
            }
            const bool use_taps = (m.num_taps_ > 0 && st.dev_taps != nullptr);
            if (use_taps && d.supports_tree_mode() && m.weights().moe_host_layers == 0 &&
                !m.weights().embed_on_host && st.dev_tree_spec != nullptr &&
                st.dev_tree_commit != nullptr && st.dev_tree_emitted != nullptr &&
                st.dev_taps_compact != nullptr) {
                caps = caps | spec::VerifyCaps::tree_greedy;
            }
        }
        return caps;
    }

    static const float* decode_single_logits(void* self, int32_t anchor, int pos) {
        return static_cast<Model*>(self)->decode_logits(anchor, pos);
    }

    static PrefillResult prefill_forced(void* self, std::span<const int32_t> feed, int start_pos,
                                        bool record_taps, bool wants_logits, CancelToken cancel,
                                        draft::Drafter* drafter) {
        auto& m = *static_cast<Model*>(self);
        m.flush_pending_gdp_if_needed(m.stream());
        std::vector<int32_t> pages_copy;
        if (m.state().batch_pool_initialized && !m.slots().host_slot_pages.empty()) {
            pages_copy = m.slots().host_slot_pages[0];
        }
        return m.prefill(
            PrefillRequest{
                .tokens = feed,
                .start_pos = start_pos,
                .record_taps = record_taps,
                .cancel = cancel,
                .slot_id = 0,
                .page_ids = pages_copy,
                .total_seq_tokens = start_pos + static_cast<int>(feed.size()),
                .wants_logits = wants_logits,
            },
            drafter);
    }

    static int download_draft(void* self, const draft::Proposal& prop, int max_tokens,
                              std::span<int32_t> out_tokens) {
        auto& m = *static_cast<Model*>(self);
        int32_t count_tmp = 0;
        const int lim = std::min<int>(max_tokens, static_cast<int>(out_tokens.size()));
        return download_draft_tokens(prop, lim, &count_tmp, out_tokens.data(), m.stream());
    }

    static const uint16_t* taps_dev(void* self) noexcept {
        auto& m = *static_cast<Model*>(self);
        const State& st = m.state();
        if (m.num_taps_ > 0 && st.dev_taps != nullptr) {
            return reinterpret_cast<const uint16_t*>(st.dev_taps);
        }
        return reinterpret_cast<const uint16_t*>(st.dev_y_final);
    }

    static int live_max_ctx(void* self) noexcept {
        return static_cast<Model*>(self)->kv_.max_ctx;
    }

    static int prepare_wide(void* self, int want_tokens) {
        return static_cast<Model*>(self)->ensure_wide_verify_ready(want_tokens);
    }

    static draft::DraftCostModel* solo_draft_cost(void* self) noexcept {
        return &static_cast<Model*>(self)->solo_draft_policy_;
    }

    static float observe_spill_miss_rate(void* self, int accepted_tokens) {
        auto& m = *static_cast<Model*>(self);
        if (m.weights().spill_moe == nullptr || m.state().pending_spill_settle_rows <= 0) {
            return -1.0f;
        }
        m.weights().spill_moe->settle_accepted(accepted_tokens);
        m.state_mut().pending_spill_settle_rows = 0;
        return m.weights().spill_moe->stats().miss_frac_ema;
    }

    static void update_slot0_pos(void* self, int pos) noexcept {
        auto& m = *static_cast<Model*>(self);
        m.state_mut().cur_pos = pos;
        if (!m.slots_.host_slot_pos.empty()) m.slots_.host_slot_pos[0] = pos;
    }

    static spec::VerifyStepOutcome verify_step(void* self, const spec::VerifyStepRequest& req,
                                               draft::Drafter&) {
        auto& m = *static_cast<Model*>(self);
        State& st = m.state_mut();
        const Stream s = m.stream();
        const int rows = req.m;
        const int k_draft = std::max(0, rows - 1);
        const int vocab = m.config().vocab_size;

        m.flush_pending_gdp_if_needed(s);
        m.ensure_mapped_ctx(req.pos + rows, s);

        if (req.is_tree) {
            CUDA_CHECK(cudaMemcpyAsync(st.dev_tree_spec, req.tree_spec_dev,
                                       sizeof(kernels::TreeSpec), cudaMemcpyDeviceToDevice, s));
            m.set_inputs(req.tokens.subspan(0, 1), req.pos);
            m.step_io_.in_host()->active_rows = rows;
            m.stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(st.step_in_dev->tokens, st.dev_tree_spec->tokens,
                                       static_cast<std::size_t>(rows) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else if (req.is_device_handoff) {
            m.set_inputs(req.tokens.subspan(0, 1), req.pos);
            m.step_io_.in_host()->active_rows = rows;
            m.stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(st.step_in_dev->tokens + 1, req.dev_draft_tokens,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else {
            m.set_inputs(req.tokens, req.pos);
            if (m.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(st.decode_scratch.data(),
                                           st.decode_scratch.capacity_bytes(), s);
                nn::Embedding{m.weights().embed, nullptr, &m.paths(), m.config().rms_norm_eps}
                    .forward_host(ec, req.tokens,
                                  nn::Tensor<__nv_bfloat16>{st.dev_embed_stage, rows,
                                                            m.config().hidden});
            }
            m.stage_step_in(s);
        }

        const int32_t* const bt = slot0_block_table_of(st, m.slots());
        const bool sparse = (req.pos + rows > m.config().indexer_budget);
        const bool defer_gdp = (rows > 1);
        const bool record_dflash_taps =
            req.record_taps && m.num_taps_ > 0 && st.dev_taps != nullptr;
        const bool fast_greedy_eligible =
            (req.sampling.temperature <= 0.0f) && !req.has_modifiers && !req.constrain_round &&
            !req.is_forced && m.pruned_head().ready;
        const HeadPath head_path =
            req.is_tree ? req.head_path
                        : select_head_path(HeadQuery{
                              .m = rows,
                              .top_k = fast_greedy_eligible ? 1 : 0,
                              .pruned_max_m = kernels::head::pruned::k_max_rows,
                              .pruned_max_k = kernels::head::pruned::k_max_top_k,
                              .has_pruned = m.pruned_head().ready,
                          });
        const bool fast_greedy_verify = (head_path == HeadPath::pruned_argmax);
        float* const logits_dst =
            (rows > k_max_decode_m && !fast_greedy_verify && st.dev_wide_logits != nullptr)
                ? st.dev_wide_logits
                : st.dev_logits;

        const uint8_t flags =
            (bt != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
            (sparse ? static_cast<uint8_t>(k_step_sparse_dsa) : uint8_t{0}) |
            (m.edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
            (defer_gdp ? static_cast<uint8_t>(k_step_defer_gdp) : uint8_t{0}) |
            (record_dflash_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
            (req.is_tree ? static_cast<uint8_t>(k_step_tree_verify) : uint8_t{0});
        const model::StepKey key = m.make_step_key(
            rows, 1, static_cast<uint8_t>(head_path),
            static_cast<uint8_t>(rows > 1 ? model::StepKind::wide_verify
                                          : model::StepKind::linear_decode),
            flags);

        const uint64_t caps_before = m.step_graph_captures();
        m.run_or_replay_step(key, [&](nn::Ctx& c) {
            m.emit_step_body(c, key, rows, req.pos, st.step_in_dev->pos, st.step_in_dev->tokens,
                             m.weights().embed_on_host ? st.dev_embed_stage : nullptr, nullptr, 1,
                             false, defer_gdp, bt, bt != nullptr ? m.slots().max_pages_per_slot : 0,
                             logits_dst, st.dev_y_final, 0,
                             record_dflash_taps ? st.dev_taps : nullptr,
                             req.is_tree ? st.dev_tree_spec : nullptr);
        });

        spec::VerifyStepOutcome out{};
        out.verified_rows = rows;
        out.was_graph_capture = (m.step_graph_captures() != caps_before);
        out.is_tree_actual = req.is_tree;
        out.rng_counter_after = req.rng.counter;
        out.taps_dev =
            record_dflash_taps
                ? reinterpret_cast<const uint16_t*>(req.is_tree ? st.dev_taps_compact : st.dev_taps)
                : reinterpret_cast<const uint16_t*>(st.dev_y_final);

        if (req.is_tree) {
            kernels::head::verify_accept_tree_greedy(st.dev_argmax, st.dev_tree_spec, st.dev_accept,
                                                     st.dev_tree_commit, st.dev_tree_emitted, s);
            if (record_dflash_taps) {
                kernels_nc::compact_taps_rows_bf16(st.dev_taps, st.dev_taps_compact,
                                                   st.dev_tree_commit,
                                                   m.num_taps_ * m.config().hidden, s);
            }
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(st.host_tree_commit_pinned, st.dev_tree_commit,
                                       sizeof(kernels::TreeCommit), cudaMemcpyDeviceToHost, s));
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
            if (!req.is_device_handoff) {
                std::copy_n(req.tokens.data() + 1, k_draft, st.host_batch_tokens_pinned);
                CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_batch_tokens_pinned,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
                prop_toks_dev = st.dev_prop_tokens;
            }
            draft::Proposal ver_prop{};
            ver_prop.tokens_dev = const_cast<int32_t*>(prop_toks_dev);
            ver_prop.max_tokens = k_draft;
            ver_prop.host_count = k_draft;
            kernels::head::verify_accept_greedy(st.dev_argmax, rows, ver_prop, st.dev_accept, s);
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            if (req.is_device_handoff) {
                CUDA_CHECK(cudaMemcpyAsync(st.host_batch_tokens_pinned, req.dev_draft_tokens,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
            }
            cuda::sync_download(s);
            out.accepted = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
            out.next_token = st.host_accept_pinned->next;
            if (req.is_device_handoff) {
                for (int i = 0; i < out.accepted; ++i) {
                    out.emitted[static_cast<std::size_t>(i)] = st.host_batch_tokens_pinned[i];
                }
                out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
                out.emitted_filled = true;
            }
            return out;
        }

        if (req.is_forced && spec::match_forced_draft(req.tokens, k_draft, req.forced_tokens,
                                                      req.generated_tokens, out)) {
            return out;
        }

        const std::span<const int32_t> draft_span =
            k_draft > 0 ? req.tokens.subspan(1, static_cast<std::size_t>(k_draft))
                        : std::span<const int32_t>{};
        if (req.constraint != nullptr && req.constraint->is_active()) {
            const BitmaskBuf bm{st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words,
                                st.bitmask_stride_words};
            apply_batch_bitmask(bm, logits_dst, vocab, vocab, draft_span, req.constraint, s);
        }

        const std::array<SlotInput, 1> s_in{{SlotInput{
            .slot_id = 0,
            .token_id = req.tokens[0],
            .seq_tokens = req.pos,
            .draft_tokens = k_draft,
            .offset_rows = 0,
        }}};
        const std::array<SlotSampling, 1> s_samp{{SlotSampling{
            .params = req.sampling,
            .rng_seed = req.rng.seed,
            .rng_counter = req.rng.counter,
            .has_bitmask = false,
            .has_modifiers = req.has_modifiers,
        }}};
        const BatchRequest sreq{
            .bucket_slots = 1,
            .verify_bucket_rows = k_draft > 0 ? rows : 0,
            .active_slots = 1,
            .total_rows = rows,
            .slots = s_in,
            .sampling = s_samp,
            .draft_token_ids = draft_span,
        };
        m.sampler_.stage_request(sreq, s);
        m.sampler_.emit_apply_and_sample(logits_dst, vocab, sreq, s, req.has_modifiers);
        CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, m.sampler_.sampled_tokens_dev(),
                                   static_cast<std::size_t>(rows) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        int32_t acc_count = 1;
        CUDA_CHECK(cudaMemcpyAsync(st.host_batch_tokens_pinned,
                                   m.sampler_.slot_accepted_tokens_dev(), sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        if (req.is_forced) {
            out.next_token = st.host_out_token_pinned[out.accepted];
            out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
            out.emitted_filled = true;
            return out;
        }
        acc_count = std::clamp(st.host_batch_tokens_pinned[0], 1, rows);
        out.accepted = acc_count - 1;
        out.next_token = st.host_out_token_pinned[acc_count - 1];
        if (req.sampling.temperature > 0.0f) {
            out.rng_counter_after = req.rng.counter + static_cast<uint64_t>(acc_count);
        }
        return out;
    }

    static void commit_or_rollback(void* self, const spec::StateCommit& sc) {
        auto& m = *static_cast<Model*>(self);
        State& st = m.state_mut();
        const Stream s = m.stream();
        const int32_t* const bt = slot0_block_table_of(st, m.slots());
        const int max_pages = bt != nullptr ? m.slots().max_pages_per_slot : 0;

        if (sc.verified_rows > 1 && st.num_gdp > 0) {
            st.pending_gdp.arm_solo(0, sc.tree_commit, sc.round_pos);
            m.flush_pending_gdp_if_needed(s);
        }
        const bool need_seal = (sc.verified_rows > 1) || sc.is_tree;
        spec::commit_gqa_solo(m.make_gqa_commit_target(), sc.round_pos, st.step_in_dev->pos,
                              sc.keep_rows, sc.is_tree, need_seal,
                              sc.is_tree ? st.dev_tree_commit : nullptr, bt, max_pages, s);
        if (sc.is_tree && st.num_dsa > 0) {
            std::array<uint8_t*, kv::k_max_full_visits> idx_pools{};
            for (int f = 0; f < st.num_dsa; ++f) {
                idx_pools[static_cast<std::size_t>(f)] =
                    static_cast<uint8_t*>(m.kv_.index_ptrs[static_cast<std::size_t>(f)]);
            }
            kernels_nc::compact_qsa_idx_pool(idx_pools.data(), st.num_dsa, sc.round_pos,
                                             m.config().indexer_head_dim, bt, max_pages,
                                             st.dev_tree_commit, s);
        }
    }
};

std::unique_ptr<draft::Drafter> Model::make_native_drafter(draft::Kind kind,
                                                           const draft::Settings& settings,
                                                           int max_ctx_tokens) {
    if (kind == draft::Kind::dspark) {
        throw std::invalid_argument(
            "nemochonk: --drafter " + std::string(draft::name_of(kind)) +
            " is unsupported (use mtp, dflash2, suffix, hybrid, or none)");
    }
    if (kind == draft::Kind::dflash2) return nullptr;
    const bool has_dflash2_src =
        settings.weights_path.has_value() && !settings.weights_path->empty() &&
        dflash2::is_dflash2_checkpoint(*settings.weights_path);
    if (kind == draft::Kind::hybrid && has_dflash2_src) return nullptr;
    const bool has_mtp_src =
        weights_->has_embedded_mtp ||
        (settings.weights_path.has_value() && !settings.weights_path->empty());
    if (kind == draft::Kind::mtp) {
        SEPPIA_CHECK(has_mtp_src,
                     "nemochonk: --drafter mtp requires embedded MTP weights or --drafter-path");
        return make_mtp_drafter(*this, settings, max_ctx_tokens);
    }
    if (kind == draft::Kind::hybrid) {
        if (!has_mtp_src) return nullptr;
        return make_mtp_hybrid_drafter(*this, settings, max_ctx_tokens);
    }
    return nullptr;
}

void Model::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    tap_slot_.clear();
    num_taps_ = 0;
    if (drafter != nullptr) {
        const auto tap_layers = drafter->requested_tap_layers();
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
            if (drafter->max_verify_nodes() > k_max_decode_m) {
                drafter->set_max_verify_nodes(k_max_decode_m);
            }
        }
    }
    if (state_ != nullptr) {
        state_->prefill_scratch_hwm = 0;
        ensure_taps_buffers();
        measure_and_alloc_decode_scratch();
    }
}

int Model::ensure_wide_verify_ready(int want_tokens) {
    if (want_tokens <= k_max_decode_m) return k_max_decode_m;
    if (pruned_head_.ready) {
        return std::min(k_max_wide_verify_m, kernels::head::pruned::k_max_rows);
    }
    if (state_->wide_verify_rows >= want_tokens && state_->dev_wide_logits != nullptr) {
        return state_->wide_verify_rows;
    }
    const spec::WideVerifyPlan plan{
        .chunk_cap = k_max_wide_verify_m,
        .vram_floor_bytes = cfg_.vram_floor_bytes,
    };
    state_->dev_wide_logits = nullptr;
    state_->wide_verify_rows = spec::init_wide_verify(
        plan, stream_.get(), state_->wide_verify_buf,
        [this](nn::Ctx& c, int cand) { (void)c.alloc<float>(cand, model_.vocab_size); },
        [this](int cand, nn::Ctx& c) {
            state_->dev_wide_logits = c.alloc<float>(cand, model_.vocab_size).data;
        });
    return state_->wide_verify_rows;
}

SpecStats Model::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    spec::Target target{};
    target.self = this;
    target.stream = stream_.get();
    target.vocab_size = model_.vocab_size;
    target.max_ctx_tokens = kv_.max_ctx;
    target.max_decode_m = k_max_decode_m;
    target.max_wide_rows = k_max_wide_verify_m;
    target.max_tree_nodes = k_nemochonk_max_tree_nodes;
    target.evict_tree_nodes = 0;
    target.has_taps = drafter.has_taps();
    target.seal_wide_ready = true;
    target.has_offloaded_experts = (weights_->moe_host_layers > 0);
    spec::bind_sampler_slot0(target, sampler_, model_.vocab_size);

    target.verify_caps = &NemochonkSpecOps::verify_caps;
    target.decode_single_logits = &NemochonkSpecOps::decode_single_logits;
    target.prefill_forced = &NemochonkSpecOps::prefill_forced;
    target.verify_step = &NemochonkSpecOps::verify_step;
    target.commit_or_rollback = &NemochonkSpecOps::commit_or_rollback;
    target.download_draft = &NemochonkSpecOps::download_draft;
    target.taps_dev = &NemochonkSpecOps::taps_dev;
    target.live_max_ctx_tokens = &NemochonkSpecOps::live_max_ctx;
    target.prepare_wide_verify = &NemochonkSpecOps::prepare_wide;
    target.solo_draft_cost = &NemochonkSpecOps::solo_draft_cost;
    target.observe_spill_miss_rate = &NemochonkSpecOps::observe_spill_miss_rate;
    target.update_slot0_pos = &NemochonkSpecOps::update_slot0_pos;

    return spec::Verify::run(target, first_logits_dev, start_pos, max_new_tokens, sampling,
                             stop_ids, drafter, on_tokens, cancel, prompt_ids, hook);
}

}  // namespace seppia::models::nemochonk
