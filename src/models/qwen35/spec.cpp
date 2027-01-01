#include "models/qwen35/internal.h"

#include "core/check.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/common/tree_spec.h"
#include "nn/dispatch.h"
#include "spec/plan.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <vector>

namespace seppia::models::qwen35 {

spec::VerifyStepOutcome Model::spec_verify_step(const spec::VerifyStepRequest& req,
                                                spec::Drafter*) {
    Stream stream = stream_.get();
    spec_last_used_deferred_ = false;
    spec_last_ctx_preproj_rows_ = 0;
    spec_last_taps_dev_ = nullptr;
    if (!spec_has_before_round_sink_) ensure_unpaged_kv_pages(req.pos + req.m);
    const bool is_tree = spec::is_tree_path(req.path);
    const bool is_mega = (req.path == spec::VerifyPath::mega);
    const bool is_forced = (req.path == spec::VerifyPath::forced);
    if (req.path == spec::VerifyPath::wide) perf::state().record_wide_suffix(true);

    const uint16_t* const solo_taps_dev =
        (req.record_taps && num_taps_ > 0 && dev_taps_ != nullptr)
            ? dev_taps_
            : ((req.record_taps && wants_final_h_ && dev_final_h_ != nullptr)
                   ? reinterpret_cast<const uint16_t*>(dev_final_h_)
                   : nullptr);

    spec::VerifyStepOutcome outcome{};
    outcome.verified_rows = req.m;
    outcome.taps_dev = solo_taps_dev;

    if (is_tree) {
        if (pending_gdn_.batch_active()) flush_pending_gdn_if_needed(stream);
        const int next_gdn_bank = pending_gdn_.next_bank();
        step_io_.wait_in_consumed();

        StepInDev in{};
        in.pos[0] = static_cast<int64_t>(req.pos);
        in.pos[1] = static_cast<int64_t>(req.pos) + rope_pos_delta_[0];
        in.cur_gdn_bank = next_gdn_bank;
        in.active_rows = req.m;
        in.active_slots = 1;
        std::ranges::fill(in.draft_src_idx, -1);
        if (pending_gdn_.solo_active()) in.prev_tree_commit = pending_gdn_.solo_commit();
        in.solo_args.verify_pos[0] = in.pos[0];
        in.solo_args.verify_pos[1] = in.pos[1];
        in.solo_args.commit_pos0 = static_cast<int64_t>(req.pos);
        in.solo_args.rng_seed = req.rng.seed;
        in.solo_args.rng_counter = req.rng.counter;
        in.solo_args.temperature = req.sampling.temperature;
        in.solo_args.top_p = req.sampling.top_p;
        in.solo_args.min_p = req.sampling.min_p;
        in.solo_args.softcap = req.sampling.softcap;
        in.solo_args.top_k = req.sampling.top_k;
        *step_io_.in_host() = in;

        CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, req.tree_spec_dev, sizeof(kernels::TreeSpec),
                                   cudaMemcpyDeviceToDevice, stream));

        const nn::StepHeadKind tree_head =
            (req.head_path == nn::HeadSamplePath::pruned_argmax)
                ? nn::StepHeadKind::pruned_argmax
                : (req.head_path == nn::HeadSamplePath::pruned_topk
                       ? nn::StepHeadKind::pruned_topk
                       : nn::StepHeadKind::dense_logits);
        const bool run_mega = is_mega && (tree_head != nn::StepHeadKind::dense_logits);
        const bool overlap_ctx_proj =
            req.allow_bg_ctx_proj && num_taps_ > 0 && can_overlap_draft_ctx_proj(req.m);
        const uint8_t tree_flags = static_cast<uint8_t>(
            current_step_flags(true, overlap_ctx_proj) | k_step_flag_solo_tree);
        const nn::StepKey key = make_step_key(
            static_cast<uint16_t>(req.m), 1u, tree_head,
            run_mega ? nn::StepKind::solo_drafter_mega : nn::StepKind::solo_verify_only,
            tree_flags);

        const cuda::GraphOutcome replay =
            run_step_graph(key, graphs_enabled_, nullptr, nullptr);
        if (!run_mega) {
            if (tree_head == nn::StepHeadKind::dense_logits) {
                kernels::head::SamplerRng rng = req.rng;
                kernels::head::sample(dev_batch_logits_, req.m, model_.vocab_size,
                                      model_.vocab_size, req.sampling, rng,
                                      dev_step_out_->argmax_tokens, sampler_.head_workspace(),
                                      stream);
                kernels::head::verify_accept_tree_greedy(
                    dev_step_out_->argmax_tokens, dev_tree_spec_, &dev_step_out_->solo_out.accept,
                    &dev_step_out_->tree_commit, dev_step_out_->solo_out.emitted, stream);
            } else if (tree_head == nn::StepHeadKind::pruned_argmax) {
                kernels::head::verify_accept_tree_greedy(
                    dev_step_out_->argmax_tokens, dev_tree_spec_, &dev_step_out_->solo_out.accept,
                    &dev_step_out_->tree_commit, dev_step_out_->solo_out.emitted, stream);
            } else {
                kernels::control::verify_accept_tree_topk_dev(
                    dev_topk_ids_, dev_topk_vals_, k_graph_top_k, dev_tree_spec_,
                    &dev_step_in_->solo_args, &dev_step_out_->solo_out.accept,
                    &dev_step_out_->tree_commit, dev_step_out_->solo_out.emitted, stream);
            }
            if (num_taps_ > 0 && dev_taps_ != nullptr) {
                kernels::control::compact_rows_u16(dev_taps_, num_taps_ * model_.hidden,
                                                   &dev_step_out_->tree_commit, stream);
            }
            if (num_full_ > 0 && !kv::is_sealed(kv_.format)) {
                models::commit_gqa_solo(gqa_commit_target(), 0, &dev_step_in_->solo_args.commit_pos0,
                                      0, true, false, &dev_step_out_->tree_commit,
                                      dev_block_tables_, slots_.max_pages_per_slot, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(step_io_.out_host(), dev_step_out_, sizeof(StepOutDev),
                                       cudaMemcpyDeviceToHost, stream));
        }
        cuda::sync_download(stream);
        step_io_.in_flight = false;

        const StepOutDev& sout = *step_io_.out_host();
        const int accepted = std::clamp(sout.solo_out.accept.accepted, 0, req.m - 1);
        outcome.accepted = accepted;
        outcome.next_token = sout.solo_out.accept.next;
        outcome.emitted_filled = true;
        for (int i = 0; i < accepted; ++i) {
            outcome.emitted[static_cast<std::size_t>(i)] = sout.solo_out.emitted[i];
        }
        outcome.emitted[static_cast<std::size_t>(accepted)] = outcome.next_token;
        outcome.commit = sout.tree_commit;
        outcome.is_tree_actual = true;
        outcome.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
        outcome.rng_counter_after =
            req.rng.counter +
            (req.sampling.temperature > 0.0f ? static_cast<uint64_t>(accepted + 1) : 0ULL);
        spec_last_used_deferred_ = true;
        spec_last_next_gdn_bank_ = next_gdn_bank;
        if (overlap_ctx_proj) {
            spec_last_ctx_preproj_rows_ = req.m;
            spec_last_taps_dev_ = solo_taps_dev;
        }
        return outcome;
    }

    const bool fast_greedy =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, req.m, 1)) &&
        !req.has_modifiers && req.sampling.temperature <= 0.0f;
    const bool fast_topk =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, req.m, k_graph_top_k)) &&
        !req.has_modifiers && req.sampling.temperature > 0.0f && req.sampling.top_k >= 1 &&
        req.sampling.top_k <= k_graph_top_k;
    const bool is_constrained =
        req.constrain_round || (req.constraint != nullptr && req.constraint->is_active());
    const bool use_solo_linear =
        !is_forced && !is_constrained && !req.has_modifiers && !weights_->embed_on_host &&
        !kv::is_sealed(kv_.format) && req.m <= gdn_stash_max_rows_ && req.m <= batch_logits_rows_ &&
        (req.path == spec::VerifyPath::wide || req.path == spec::VerifyPath::cascade ||
         (req.m > 1 && fast_greedy));

    if (use_solo_linear) {
        const uint8_t bucket_rows =
            (req.path == spec::VerifyPath::wide || req.path == spec::VerifyPath::cascade)
                ? static_cast<uint8_t>(req.exec_rows)
                : step_row_bucket_for(req.m);
        const int exec_rows = static_cast<int>(bucket_rows);
        if (pending_gdn_.batch_active()) flush_pending_gdn_if_needed(stream);
        const int next_gdn_bank = pending_gdn_.next_bank();
        step_io_.wait_in_consumed();

        StepInDev in{};
        for (int i = 0; i < req.m; ++i) in.tokens[i] = req.tokens[static_cast<std::size_t>(i)];
        in.pos[0] = static_cast<int64_t>(req.pos);
        in.pos[1] = static_cast<int64_t>(req.pos) + rope_pos_delta_[0];
        in.cur_gdn_bank = next_gdn_bank;
        in.active_rows = req.m;
        in.active_slots = 1;
        std::ranges::fill(in.draft_src_idx, -1);
        if (pending_gdn_.solo_active()) in.prev_tree_commit = pending_gdn_.solo_commit();
        *step_io_.in_host() = in;

        const bool overlap_ctx_proj =
            req.allow_bg_ctx_proj && num_taps_ > 0 && can_overlap_draft_ctx_proj(exec_rows);
        const nn::StepHeadKind head =
            fast_greedy ? nn::StepHeadKind::pruned_argmax
                        : (fast_topk ? nn::StepHeadKind::pruned_topk
                                     : nn::StepHeadKind::dense_logits);
        const nn::StepKey key = make_step_key(bucket_rows, 1u, head,
                                                  nn::StepKind::solo_verify_only,
                                                  current_step_flags(true, overlap_ctx_proj));
        const cuda::GraphOutcome replay =
            run_step_graph(key, graphs_enabled_, nullptr, nullptr);
        int accepted = 0;
        int32_t next_tok = 0;
        uint64_t rng_after = req.rng.counter;
        if (head == nn::StepHeadKind::dense_logits) {
            const nn::SlotSampler::SoloVerifyOut res =
                sampler_.verify_solo(nn::SlotSampler::SoloVerifyArgs{
                    .logits_dev = dev_batch_logits_,
                    .logits_stride_elems = model_.vocab_size,
                    .pos = req.pos,
                    .rows = req.m,
                    .tokens = std::span<const int32_t>(in.tokens, static_cast<std::size_t>(req.m)),
                    .sampling = req.sampling,
                    .rng = req.rng,
                    .has_modifiers = false,
                    .stream = stream,
                });
            step_io_.in_flight = false;
            accepted = res.accepted;
            next_tok = res.next_token;
            rng_after = res.rng_counter_after;
        } else {
            if (head == nn::StepHeadKind::pruned_topk) {
                kernels::head::SamplerRng rng = req.rng;
                kernels::head::sample_topk(dev_topk_ids_, dev_topk_vals_, req.m, k_graph_top_k,
                                           req.sampling, rng, dev_step_out_->argmax_tokens, stream);
                CUDA_CHECK(cudaMemcpyAsync(step_io_.out_host()->argmax_tokens,
                                           dev_step_out_->argmax_tokens,
                                           static_cast<std::size_t>(req.m) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            }
            cuda::sync_download(stream);
            step_io_.in_flight = false;
            const StepOutDev& sout = *step_io_.out_host();
            next_tok = sout.argmax_tokens[0];
            (void)spec::match_wide_slice(
                std::span<const int32_t>(sout.argmax_tokens, static_cast<std::size_t>(req.m)),
                std::span<const int32_t>(in.tokens, static_cast<std::size_t>(req.m)), 0, accepted,
                next_tok);
            rng_after = req.rng.counter +
                        (req.sampling.temperature > 0.0f ? static_cast<uint64_t>(accepted + 1)
                                                         : 0ULL);
        }
        outcome.accepted = accepted;
        outcome.next_token = next_tok;
        outcome.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
        outcome.rng_counter_after = rng_after;
        spec_last_used_deferred_ = true;
        spec_last_next_gdn_bank_ = next_gdn_bank;
        if (overlap_ctx_proj) {
            spec_last_ctx_preproj_rows_ = exec_rows;
            spec_last_taps_dev_ = solo_taps_dev;
        }
        return outcome;
    }

    const int bm_words = sampler_.bitmask_words();
    const int bm_stride = sampler_.bitmask_stride_words();
    if (is_constrained && host_spec_bitmask_.size() < static_cast<std::size_t>(bm_stride)) {
        host_spec_bitmask_.assign(static_cast<std::size_t>(bm_stride), 0u);
    }
    const bool masked = is_constrained && req.constraint != nullptr &&
                        req.constraint->is_active() &&
                        req.constraint->fill_bitmask(host_spec_bitmask_.data(), bm_words);
    const int eff_m = is_constrained ? 1 : req.m;
    const int k_draft = std::max(0, eff_m - 1);
    outcome.verified_rows = eff_m;
    const nn::SlotInput slot{
        .slot_id = 0,
        .token_id = req.tokens[0],
        .seq_tokens = req.pos,
        .new_page_id = -1,
        .new_logical_page = -1,
        .draft_tokens = k_draft,
        .offset_rows = 0,
    };
    nn::SlotSampling ss{};
    ss.params = req.sampling;
    ss.rng_seed = req.rng.seed;
    ss.rng_counter = req.rng.counter;
    ss.forced_token_id =
        (is_forced && k_draft == 0 &&
         static_cast<std::size_t>(req.generated_tokens) < req.forced_tokens.size())
            ? req.forced_tokens[static_cast<std::size_t>(req.generated_tokens)]
            : -1;
    ss.has_bitmask = masked;
    ss.has_modifiers = req.has_modifiers;
    ss.has_gumbel_coupling = (ss.params.temperature > 0.0f);

    const nn::BatchRequest breq{
        .bucket_slots = 1,
        .verify_bucket_rows = k_draft > 0 ? static_cast<int>(step_row_bucket_for(eff_m)) : 0,
        .active_slots = 1,
        .total_rows = eff_m,
        .slots = std::span<const nn::SlotInput>(&slot, 1),
        .sampling = std::span<const nn::SlotSampling>(&ss, 1),
        .draft_token_ids =
            k_draft > 0 ? req.tokens.subspan(1, static_cast<std::size_t>(k_draft))
                        : std::span<const int32_t>{},
        .bitmasks_host = masked ? host_spec_bitmask_.data() : nullptr,
        .bitmask_stride_words = masked ? bm_stride : 0,
        .record_taps = req.record_taps,
        .allow_graph = graphs_enabled_,
    };
    const nn::BatchOut br = step_batch(breq);
    if (!br.slot_errors.empty() && br.slot_errors[0] != nn::SlotError::none) {
        throw std::runtime_error("invalid_logits");
    }
    spec_last_batch_armed_rows_ =
        !br.slot_accepted_tokens.empty() ? std::clamp(br.slot_accepted_tokens[0], 1, eff_m) : 1;

    if (is_forced && k_draft > 0) {
        if (!spec::match_forced_draft(req.tokens, k_draft, req.forced_tokens, req.generated_tokens,
                                      outcome)) {
            const int idx = std::min(outcome.accepted,
                                     std::max(0, static_cast<int>(br.sampled_tokens.size()) - 1));
            outcome.next_token = br.sampled_tokens[static_cast<std::size_t>(idx)];
            outcome.emitted[static_cast<std::size_t>(outcome.accepted)] = outcome.next_token;
            outcome.emitted_filled = true;
        }
        outcome.was_graph_capture = br.was_graph_capture;
        outcome.taps_dev = br.verified_taps_bf16_dev;
        return outcome;
    }

    const int raw_acc = spec_last_batch_armed_rows_;
    outcome.accepted = raw_acc - 1;
    outcome.emitted_filled = true;
    for (int i = 0; i < raw_acc; ++i) {
        outcome.emitted[static_cast<std::size_t>(i)] =
            br.sampled_tokens[static_cast<std::size_t>(i)];
    }
    outcome.next_token = outcome.emitted[static_cast<std::size_t>(outcome.accepted)];
    outcome.rng_counter_after =
        req.rng.counter +
        (req.sampling.temperature > 0.0f ? static_cast<uint64_t>(raw_acc) : 0ULL);
    outcome.was_graph_capture = br.was_graph_capture;
    outcome.taps_dev = br.verified_taps_bf16_dev;
    return outcome;
}

void Model::spec_commit_and_overlap(const spec::StateCommit& sc, FunctionRef<void()> overlap_fn) {
    Stream stream = stream_.get();
    if (spec_last_used_deferred_) {
        if (num_gdn_ > 0) {
            pending_gdn_.arm_solo(spec_last_next_gdn_bank_, sc.tree_commit, sc.round_pos);
        }
        if (sc.is_terminal) flush_pending_gdn_if_needed(stream);
    } else if (pending_gdn_.batch_active()) {
        if (sc.truncated || sc.keep_rows != spec_last_batch_armed_rows_) {
            std::array<kernels::SlotInput, 1> s0{pending_gdn_.batch_slots()[0]};
            std::array<int32_t, 1> a0{sc.keep_rows};
            kernels::SlotTreeCommit c0{};
            c0.count =
                static_cast<decltype(c0.count)>(std::min(sc.keep_rows, k_qwen35_max_tree_nodes));
            for (int j = 0; j < static_cast<int>(c0.count); ++j) c0.path[j] = static_cast<int8_t>(j);
            std::array<kernels::SlotTreeCommit, 1> ca0{c0};
            pending_gdn_.arm_batch(pending_gdn_.cur_bank(), 1, 1, pending_gdn_.batch_has_trees(),
                                   sc.verified_rows, s0, a0, ca0);
        }
        if (sc.is_terminal) flush_pending_gdn_if_needed(stream);
    }
    if (spec_last_ctx_preproj_rows_ > 0 && active_spec_drafter_ != nullptr &&
        spec_last_taps_dev_ != nullptr) {
        active_spec_drafter_->note_context_preprojected(
            spec_last_taps_dev_, spec_last_ctx_preproj_rows_,
            std::span<const int16_t>(sc.tree_commit.path, static_cast<std::size_t>(sc.keep_rows)));
        spec_last_ctx_preproj_rows_ = 0;
    }
    if (overlap_fn) overlap_fn();
}

spec::VerifyCaps Model::spec_verify_caps(const Sampling& s, bool has_modifiers) const noexcept {
    spec::VerifyCaps caps = spec::VerifyCaps::none;
    if (has_modifiers || weights_->embed_on_host || kv::is_sealed(kv_.format)) return caps;
    const kernels::head::SamplingParams sp = spec::to_sampling_params(s);
    const bool fast_greedy =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, 1)) &&
        sp.temperature <= 0.0f;
    const bool fast_topk =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, k_graph_top_k)) &&
        sp.temperature > 0.0f && sp.top_k >= 1 && sp.top_k <= k_graph_top_k;
    const bool dense_tree =
        dev_batch_logits_ != nullptr && sampler_.head_workspace().scratch != nullptr;
    if (dev_tree_spec_ != nullptr) {
        if (fast_greedy) {
            caps = caps | spec::VerifyCaps::tree_greedy | spec::VerifyCaps::solo_mega_graph;
        }
        if (fast_topk) {
            caps = caps | spec::VerifyCaps::tree_topk | spec::VerifyCaps::solo_mega_graph;
        }
        if (dense_tree) caps = caps | spec::VerifyCaps::tree_dense;
    }
    if (fast_greedy || fast_topk || dense_tree) {
        caps = caps | spec::VerifyCaps::wide_linear_verify | spec::VerifyCaps::cascade_two_pass;
        if (fast_topk || dense_tree) caps = caps | spec::VerifyCaps::wide_sampled;
    }
    return caps;
}

void Model::reset_spec_session_state(spec::Drafter* d) noexcept {
    active_spec_drafter_ = d;
    spec_last_used_deferred_ = false;
    spec_last_next_gdn_bank_ = 0;
    spec_last_batch_armed_rows_ = 0;
    spec_last_ctx_preproj_rows_ = 0;
    spec_last_taps_dev_ = nullptr;
    if (d == nullptr) spec_has_before_round_sink_ = false;
}

spec::Stats Model::run_spec_decode(const SpecRequest& req,
                                   FunctionRef<bool(std::span<const int32_t>)> on_tokens) {
    SEPPIA_CHECK(req.drafter != nullptr || req.suffix != nullptr,
                 "qwen35::run_spec_decode: null drafter and suffix");
    ensure_pool_initialized();
    spec_has_before_round_sink_ = (req.sink != nullptr);

    class Qwen35Verify final : public models::ModelVerify {
      public:
        Qwen35Verify(Model& self, const std::vector<int32_t>* slot0_pages,
                     int /*max_wide_rows*/) noexcept
            : models::ModelVerify(self, slot0_pages), self_(self) {}

        spec::VerifyCaps caps(const Sampling& s, bool has_modifiers) const noexcept override {
            return self_.spec_verify_caps(s, has_modifiers);
        }

        spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                            spec::Drafter* d) override {
            return self_.spec_verify_step(req, d);
        }

        void commit_and_overlap(const spec::StateCommit& sc,
                                FunctionRef<void()> overlap_fn) override {
            self_.spec_commit_and_overlap(sc, overlap_fn);
        }

      private:
        Model& self_;
    };

    struct SessionScope {
        Model& self;
        SessionScope(Model& m, spec::Drafter* d) : self(m) {
            self.flush_pending_gdn_if_needed(self.stream_.get());
            const int need_rows = std::max(k_max_decode_m, self.gdn_stash_max_rows_);
            (void)self.sampler_.ensure_spec_rows(
                self.model_.vocab_size, std::max(1, self.slots_.max_slots), need_rows,
                self.stream_.get(), 0.0f, k_graph_top_k, [&] { self.clear_all_graphs(); });
            self.reset_spec_session_state(d);
        }
        ~SessionScope() noexcept {
            try {
                self.flush_pending_gdn_if_needed(self.stream_.get());
            } catch (...) {
                self.pending_gdn_.reset();
            }
            if (self.pending_spill_settle_rows_ > 0) {
                if (self.weights_ && self.weights_->spill_moe != nullptr) {
                    self.weights_->spill_moe->settle_accepted(self.pending_spill_settle_rows_);
                }
                self.pending_spill_settle_rows_ = 0;
            }
            self.reset_spec_session_state(nullptr);
        }
    } session(*this, req.drafter);

    const uint16_t* const taps_ptr =
        (num_taps_ > 0 && dev_taps_ != nullptr)
            ? dev_taps_
            : ((wants_final_h_ && dev_final_h_ != nullptr)
                   ? reinterpret_cast<const uint16_t*>(dev_final_h_)
                   : nullptr);
    const std::vector<int32_t>* slot0_pages =
        !slots_.host_slot_pages.empty() ? &slots_.host_slot_pages[0] : nullptr;

    const mem::SoloWideMode solo_wide = mem::plan_solo_wide_mode(
        req.drafter != nullptr ? req.drafter->caps().kind : spec::Kind::suffix,
        req.suffix != nullptr, family().caps.max_dflash2_cascade_passes);
    const int raw_wide_cap =
        kv::is_sealed(kv_.format)
            ? k_max_decode_m
            : std::min({gdn_stash_max_rows_, batch_logits_rows_, k_max_step_rows});
    const int max_wide_rows =
        kv::is_sealed(kv_.format)
            ? k_max_decode_m
            : mem::floor_solo_wide_bucket_rows(solo_wide, raw_wide_cap, k_max_decode_m);
    const spec::VerifyConfig cfg{
        .sampler = &sampler_,
        .budget = req.budget,
        .spill_moe = weights_->spill_moe.get(),
        .pending_spill_settle_rows = &pending_spill_settle_rows_,
        .taps_dev = taps_ptr,
        .stream = stream_.get(),
        .vocab_size = model_.vocab_size,
        .max_ctx_tokens = kv_.max_ctx,
        .max_decode_m = k_max_decode_m,
        .max_wide_rows = max_wide_rows,
        .max_tree_nodes = k_qwen35_max_tree_nodes,
        .evict_tree_nodes = k_evict_tree_m,
        .has_taps = req.drafter != nullptr && req.drafter->caps().has_taps,
        .seal_wide_ready = !kv::is_sealed(kv_.format),
        .has_offloaded_experts = batch_spec().has_offloaded_experts,
    };

    Qwen35Verify vm(*this, slot0_pages, max_wide_rows);
    const spec::Stats stats = spec::run_verify(
        vm, cfg, req.first_logits_dev, req.start_pos, req.max_new_tokens, req.sampling,
        req.stop_ids, spec::Sources{req.drafter, req.suffix}, on_tokens, req.cancel, req.prompt_ids,
        req.sink, &draft_host_io_);
    moe_tier_.refresh_stats();
    return stats;
}

}  // namespace seppia::models::qwen35
