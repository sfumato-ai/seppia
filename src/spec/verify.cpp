#include "spec/verify.h"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "cuda/stream.h"
#include "mem/admission.h"
#include "nn/sampler.h"
#include "seppia/mem.h"
#include "spec/dflash2/dflash2.h"
#include "spec/suffix.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::spec {
namespace {

int query_max_ctx(const VerifyModel& vm, const VerifyConfig& cfg) noexcept {
    const int live_ctx = vm.max_ctx_tokens();
    return live_ctx > 0 ? live_ctx : cfg.max_ctx_tokens;
}

nn::HeadSamplePath pick_tree_head_path(VerifyCaps caps, float temperature) noexcept {
    if (temperature <= 0.0f && has_cap(caps, VerifyCaps::tree_greedy)) {
        return nn::HeadSamplePath::pruned_argmax;
    }
    if (temperature > 0.0f && has_cap(caps, VerifyCaps::tree_topk)) {
        return nn::HeadSamplePath::pruned_topk;
    }
    return nn::HeadSamplePath::dense_logits;
}

void update_slot0_positions(const VerifyConfig& cfg, int pos) noexcept {
    if (cfg.slot0_pos != nullptr) *cfg.slot0_pos = pos;
    if (cfg.cur_pos != nullptr) *cfg.cur_pos = pos;
}

int32_t sample_single_slot0(const VerifyConfig& cfg, const float* logits_dev,
                            const kernels::head::SamplingParams& sp, kernels::head::SamplerRng& rng,
                            TokenConstraint* constraint, bool has_modifiers) {
    if (cfg.sampler == nullptr && cfg.stream == nullptr && logits_dev != nullptr &&
        sp.temperature <= 0.0f && constraint == nullptr && !has_modifiers) {
        int32_t best = 0;
        for (int i = 1; i < cfg.vocab_size; ++i) {
            if (logits_dev[i] > logits_dev[best]) best = i;
        }
        return best;
    }
    SEPPIA_CHECK(cfg.sampler != nullptr, "spec::run_verify: missing sampler for sampling");
    return cfg.sampler->sample_solo_single(logits_dev, cfg.logits_stride_elems, sp, rng,
                                           constraint, has_modifiers, cfg.stream);
}

void start_slot0_modifiers(const VerifyConfig& cfg, const Sampling& sampling,
                           std::span<const int32_t> prompt_ids) {
    const std::span<const int32_t> seed_hist =
        (sampling.repeat_last_n == -1) ? prompt_ids : std::span<const int32_t>{};
    if (cfg.sampler != nullptr) {
        cfg.sampler->set_slot_modifiers(0, sampling, seed_hist, cfg.stream);
    }
}

bool slot0_has_modifiers(const VerifyConfig& cfg) noexcept {
    return cfg.sampler != nullptr && cfg.sampler->slot_has_modifiers(0);
}

void commit_slot0_modifiers(const VerifyConfig& cfg, std::span<const int32_t> tokens) {
    if (tokens.empty()) return;
    if (cfg.sampler != nullptr) {
        cfg.sampler->commit_slot_tokens(0, tokens, cfg.stream);
    }
}

enum class PhaseStep : uint8_t {
    none = 0,
    continue_loop = 1,
    break_loop = 2,
};

struct VerifySession {
    VerifyModel& vm;
    const VerifyConfig& cfg;
    Drafter* neural;
    SuffixPool* suffix;
    TokenConstraint* constraint;
    const kernels::head::SamplingParams& sp;
    kernels::head::SamplerRng& rng;
    bool has_modifiers;
    std::span<const int32_t> stop_ids;
    int max_new_tokens;
    FunctionRef<bool(std::span<const int32_t>)> on_tokens;
    CancelToken cancel;
    RoundSink* sink;
    DraftBudget& budget;
    int& pos;
    int32_t& anchor;
    int& high_accept_streak;
    Stats& stats;
};

PhaseStep run_pending_forced_step(VerifySession& s, int32_t suffix_placeholder, int round_pos,
                                  int rem_gen, int rem_ctx,
                                  FunctionRef<void(int32_t, int)> propose_round) {
    if (s.constraint == nullptr || s.constraint->pending_forced_tokens().empty()) {
        return PhaseStep::none;
    }
    const std::span<const int32_t> forced_view = s.constraint->pending_forced_tokens();
    const int raw_pending = static_cast<int>(forced_view.size());
    const int take = std::min({raw_pending, rem_gen, rem_ctx});
    if (take <= 0) return PhaseStep::none;

    int emit_force = 0;
    bool force_hit_stop = false;
    for (int i = 0; i < take; ++i) {
        ++emit_force;
        if (is_stop_token(forced_view[static_cast<std::size_t>(i)], s.stop_ids)) {
            force_hit_stop = true;
            break;
        }
    }
    const bool sample_post = !force_hit_stop && emit_force == raw_pending && rem_gen > emit_force &&
                             rem_ctx > emit_force && !s.cancel.is_requested() &&
                             s.cfg.sampler != nullptr;
    const int round_budget = sample_post ? (emit_force + 1) : emit_force;
    if (s.sink != nullptr && !s.sink->before_round(round_pos, round_budget)) {
        s.stats.drafter_synced = false;
        s.stats.finish = FinishReason::cancelled;
        return PhaseStep::break_loop;
    }
    const int c_mark = s.constraint->checkpoint();
    bool forced_prefill_ok = false;
    const core::ScopeExit rollback_forced{[&]() noexcept {
        if (!forced_prefill_ok) {
            try {
                s.constraint->rollback_to(c_mark);
            } catch (...) {
            }
        }
    }};
    const PendingForcedStep pf =
        take_pending_forced_tokens(s.constraint, s.anchor, rem_gen, rem_ctx, s.stop_ids);
    if (pf.emitted.empty()) return PhaseStep::none;

    const int n_f = static_cast<int>(pf.emitted.size());
    std::vector<int32_t> prefill_tokens;
    if (sample_post) {
        prefill_tokens.reserve(static_cast<std::size_t>(n_f + 1));
        prefill_tokens.push_back(s.anchor);
        prefill_tokens.insert(prefill_tokens.end(), pf.emitted.begin(), pf.emitted.end());
    }
    const std::span<const int32_t> feed_span =
        sample_post ? std::span<const int32_t>(prefill_tokens) : std::span<const int32_t>(pf.feed);
    const float* prefill_last_logits_dev = nullptr;
    if (!s.vm.prefill_forced(feed_span, round_pos, s.cfg.has_taps, s.cancel, s.neural,
                             sample_post ? &prefill_last_logits_dev : nullptr)) {
        s.stats.drafter_synced = false;
        s.stats.finish = FinishReason::cancelled;
        return PhaseStep::break_loop;
    }
    forced_prefill_ok = true;
    commit_slot0_modifiers(s.cfg, pf.emitted);
    std::vector<int32_t> emitted_forced = pf.emitted;
    bool hit_stop = pf.hit_stop;
    int n_emitted = n_f;
    if (sample_post) {
        SEPPIA_CHECK(prefill_last_logits_dev != nullptr,
                     "spec::run_verify: prefill returned null logits for sample_post");
        const int32_t post_tok = sample_single_slot0(s.cfg, prefill_last_logits_dev, s.sp, s.rng,
                                                     s.constraint, s.has_modifiers);
        validate_sampled_token(post_tok, s.cfg.vocab_size);
        s.constraint->accept(post_tok);
        s.constraint->commit();
        emitted_forced.push_back(post_tok);
        hit_stop = is_stop_token(post_tok, s.stop_ids);
        n_emitted = n_f + 1;
    }
    s.vm.sync_pending_draft_prompt();
    if (s.suffix != nullptr && n_emitted > 1) {
        s.suffix->slot(0).append(
            round_pos + 1,
            std::span<const int32_t>(emitted_forced.data(),
                                     static_cast<std::size_t>(n_emitted - 1)));
    }
    s.pos = round_pos + n_emitted;
    update_slot0_positions(s.cfg, s.pos);
    s.anchor = emitted_forced.back();
    s.stats.generated_tokens += n_emitted;
    ++s.stats.rounds;
    const bool hit_len = s.stats.generated_tokens >= s.max_new_tokens;
    const bool hit_ctx = s.pos >= query_max_ctx(s.vm, s.cfg);
    const bool pre_cancel = s.cancel.is_requested();
    if (pre_cancel || hit_stop || hit_len || hit_ctx) {
        if (s.suffix != nullptr) {
            const int32_t safe_anchor = sanitize_token_id(s.anchor, suffix_placeholder);
            s.suffix->slot(0).append(s.pos, std::span<const int32_t>(&safe_anchor, 1));
        }
        const bool hit_cancel = pre_cancel || (s.on_tokens && !s.on_tokens(emitted_forced));
        s.stats.drafter_synced = !hit_cancel;
        s.stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
        return PhaseStep::break_loop;
    }
    propose_round(s.anchor, s.pos);
    s.high_accept_streak = 0;
    if ((s.on_tokens && !s.on_tokens(emitted_forced)) ||
        (s.sink != nullptr && !s.sink->after_round(s.pos, emitted_forced))) {
        s.stats.drafter_synced = false;
        s.stats.finish = FinishReason::cancelled;
        return PhaseStep::break_loop;
    }
    return PhaseStep::continue_loop;
}

int try_wide_suffix_draft(VerifyModel& vm, const VerifyConfig& cfg,
                          std::span<const int32_t> host_suffix_draft, int host_suffix_k,
                          int post_hook_rem_ctx, int rem_spec, TokenConstraint* constraint,
                          std::span<int32_t> draft_host) {
    const int max_wide_rows = cfg.max_wide_rows;
    const int max_wide_draft = std::min(max_wide_rows - 1, k_max_spec_step_rows - 1);
    const int avail =
        std::min({host_suffix_k, max_wide_draft, post_hook_rem_ctx - 1, rem_spec - 1});
    if (avail < k_min_wide_draft_tokens) return 0;
    std::copy_n(host_suffix_draft.data(), avail, draft_host.data());
    int raw_k = avail;
    if (constraint != nullptr) {
        raw_k = clip_constrained_draft(
            constraint, std::span<const int32_t>(draft_host.data(), static_cast<std::size_t>(avail)));
    }
    int wide_k = bucket_wide_draft_tokens(raw_k, max_wide_rows);
    if (wide_k >= k_min_wide_draft_tokens) {
        const int prepared_rows = vm.prepare_wide(wide_k + 1);
        if (prepared_rows >= 0) {
            wide_k = (prepared_rows > cfg.max_decode_m)
                         ? bucket_wide_draft_tokens(wide_k, prepared_rows)
                         : 0;
        }
    }
    return wide_k >= k_min_wide_draft_tokens ? wide_k : 0;
}

bool try_cascade_draft(VerifySession& s, DraftHostIo& io, TreeMetaEma& tree_meta,
                       bool& tree_stats_queued, uint64_t draft_seed, uint64_t draft_counter,
                       int round_pos, int active_full_tree, int cascade_cap, int post_hook_rem_ctx,
                       int rem_spec, std::span<int32_t> draft_host, int& out_cascade_k,
                       int& out_pass1_depth) {
    constexpr int k_cascade_bucket = Timing::k_cascade_bucket_rows;
    const bool stochastic = (s.sp.temperature > 0.0f);
    spec::TreeNodeStats fresh{};
    if (io.sync_and_read_tree_stats(fresh, s.cfg.stream)) {
        tree_stats_queued = false;
        tree_meta.harvest(fresh, s.cfg.evict_tree_nodes);
    }
    const spec::TreeNodeStats& ts = tree_meta.last;
    const float meta_full = TreeMetaEma::meta_full_exp(ts);
    const float deep_p = tree_deep_prob(ts);
    const int pass1_depth = ts.spine_len - 1;
    if (ts.spine_len < 6 || ts.spine_len > s.cfg.max_decode_m ||
        !should_try_cascade(s.budget, deep_p, meta_full, active_full_tree, k_cascade_bucket,
                            stochastic)) {
        return false;
    }
    std::array<int32_t, 16> pass2_toks{};
    std::array<float, 16> pass2_confs{};
    const int pass2_cap = std::min<int>(static_cast<int>(pass2_toks.size()), s.cfg.max_decode_m);
    const DraftArgs cascade_args{
        .temperature = s.sp.temperature,
        .top_k = s.sp.top_k,
        .top_p = s.sp.top_p,
        .seed = draft_seed,
        .rng_counter = draft_counter + static_cast<uint64_t>(pass1_depth),
    };
    const int k2 = s.neural->cascade_draft_tokens(
        ts.spine_tokens[pass1_depth], round_pos, pass1_depth, cascade_args,
        std::span<int32_t>(pass2_toks.data(), static_cast<std::size_t>(pass2_cap)),
        std::span<float>(pass2_confs.data(), static_cast<std::size_t>(pass2_cap)), s.cfg.stream);
    const int max_k2 =
        std::min({k2, cascade_cap - ts.spine_len, post_hook_rem_ctx - ts.spine_len,
                  rem_spec - ts.spine_len});
    const int total_draft_k = pass1_depth + max_k2;
    if (max_k2 < 2 || total_draft_k < s.cfg.max_decode_m) return false;
    float cum_p2 = 1.0f;
    float sum_p2 = 0.0f;
    for (int i = 0; i < max_k2; ++i) {
        cum_p2 *= k_cascade_pass2_discount *
                  std::clamp(pass2_confs[static_cast<std::size_t>(i)], 0.0f, 1.0f);
        sum_p2 += cum_p2;
    }
    const float spine_e = tree_exp_spine(ts);
    const float base_spine_e = spine_e > 0.0f ? spine_e : meta_full;
    const float exp_cascade = base_spine_e + deep_p * sum_p2;
    if (!should_commit_cascade(s.budget, meta_full, exp_cascade, active_full_tree,
                               k_cascade_bucket)) {
        return false;
    }
    out_cascade_k = total_draft_k;
    out_pass1_depth = pass1_depth;
    for (int i = 0; i < pass1_depth; ++i) {
        draft_host[static_cast<std::size_t>(i)] =
            ts.spine_tokens[static_cast<std::size_t>(i + 1)];
    }
    for (int i = 0; i < max_k2; ++i) {
        draft_host[static_cast<std::size_t>(pass1_depth + i)] =
            pass2_toks[static_cast<std::size_t>(i)];
    }
    return true;
}

PhaseStep run_m1_decode_step(
    VerifySession& s, const float* m1_logits, std::span<const int32_t> forced_tokens, int round_pos,
    std::chrono::steady_clock::time_point round_t0,
    std::chrono::steady_clock::time_point& prev_round_end, double& non_compute_ms,
    bool& prev_round_was_plain, FunctionRef<std::chrono::steady_clock::time_point()> clock_now,
    FunctionRef<void(std::span<const int32_t>, const uint16_t*, int, int)> advance_round) {
    const bool forced_mode = !forced_tokens.empty();
    const int32_t single_tok =
        forced_mode ? forced_tokens[static_cast<std::size_t>(s.stats.generated_tokens)]
                    : sample_single_slot0(s.cfg, m1_logits, s.sp, s.rng, s.constraint,
                                          s.has_modifiers);
    validate_sampled_token(single_tok, s.cfg.vocab_size);
    if (s.constraint != nullptr) {
        s.constraint->accept(single_tok);
        s.constraint->commit();
    }
    if (forced_mode) {
        commit_slot0_modifiers(s.cfg, std::span<const int32_t>(&single_tok, 1));
    }
    const auto round_t1 = clock_now();
    constexpr double k_max_plain_gap_ms = 50.0;
    const double raw_ms =
        std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
    const double full_plain_ms =
        std::chrono::duration<double, std::milli>(round_t1 - prev_round_end).count() -
        non_compute_ms;
    prev_round_end = round_t1;
    non_compute_ms = 0.0;
    const double measured_plain_ms =
        (prev_round_was_plain && full_plain_ms >= raw_ms &&
         full_plain_ms <= raw_ms + k_max_plain_gap_ms)
            ? full_plain_ms
            : 0.0;
    const float plain_ms =
        measured_plain_ms >= k_min_gate_timing_ms ? static_cast<float>(measured_plain_ms) : 0.0f;
    prev_round_was_plain = true;
    observe_round(s.budget, RoundObs{
                                .slots = 1,
                                .verify_rows = 1,
                                .draft_tokens = 0,
                                .accepted_tokens = 0,
                                .round_ms = plain_ms,
                                .verify_ms = plain_ms,
                                .kind = RoundKind::plain,
                                .stochastic = s.sp.temperature > 0.0f,
                            });

    s.pos = round_pos + 1;
    update_slot0_positions(s.cfg, s.pos);
    ++s.stats.generated_tokens;
    ++s.stats.plain_rounds;

    const std::array<int32_t, 1> verified{single_tok};
    const bool hit_stop = is_stop_token(single_tok, s.stop_ids);
    const bool forced_done =
        forced_mode &&
        static_cast<std::size_t>(s.stats.generated_tokens) >= forced_tokens.size();
    const bool hit_len = s.stats.generated_tokens >= s.max_new_tokens || forced_done;
    const bool hit_ctx = s.pos >= query_max_ctx(s.vm, s.cfg);
    const bool pre_cancel = s.cancel.is_requested();
    const uint16_t* const taps = s.cfg.taps_dev;
    if (pre_cancel || hit_stop || hit_len || hit_ctx) {
        if (s.neural != nullptr) {
            s.neural->finish_round({}, nullptr, taps, round_pos + 1, s.cfg.stream);
        }
        const bool hit_cancel = pre_cancel || (s.on_tokens && !s.on_tokens(verified));
        s.stats.drafter_synced = !hit_cancel;
        s.stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
        return PhaseStep::break_loop;
    }
    s.anchor = single_tok;
    advance_round(verified, taps, round_pos + 1, s.pos);
    s.high_accept_streak = 0;
    const auto cb_t0 = clock_now();
    const bool keep = (!s.on_tokens || s.on_tokens(verified)) &&
                      (s.sink == nullptr || s.sink->after_round(s.pos, verified));
    non_compute_ms +=
        std::max(0.0, std::chrono::duration<double, std::milli>(clock_now() - cb_t0).count());
    if (!keep) {
        s.stats.drafter_synced = false;
        s.stats.finish = FinishReason::cancelled;
        return PhaseStep::break_loop;
    }
    return PhaseStep::continue_loop;
}

}  // namespace

void DraftHostIo::ensure_pinned() {
    if (block_ != nullptr) return;
    auto pin = cuda::try_pin(sizeof(Block), os::host_pin_headroom_bytes(), nullptr, "unpinned_host");
    if (!pin.has_value()) {
        perf::state().note("unpinned_host", "spec::DraftHostIo fell back to pageable memory");
    }
    pinned_ = pin.has_value() ? std::move(*pin) : cuda::PinnedHost::unpinned(sizeof(Block));
    std::memset(pinned_.data(), 0, sizeof(Block));
    block_ = reinterpret_cast<Block*>(pinned_.data());
}

int DraftHostIo::download_draft(const spec::Proposal& prop, int max_tokens,
                                std::span<int32_t> out_tokens, Stream stream) {
    const int lim = std::min({max_tokens, static_cast<int>(out_tokens.size()), k_max_spec_step_rows});
    if (lim <= 0 || prop.tokens_dev == nullptr) return 0;
    if (stream != nullptr) {
        ensure_pinned();
        if (prop.host_count >= 0) {
            const int k = std::min(prop.host_count, lim);
            if (k > 0) {
                CUDA_CHECK(cudaMemcpyAsync(block_->tokens, prop.tokens_dev,
                                           static_cast<std::size_t>(k) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
                cuda::sync_download(stream);
                std::copy_n(block_->tokens, k, out_tokens.data());
            }
            return k;
        }
        if (prop.count_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(&block_->count, prop.count_dev, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
        }
        CUDA_CHECK(cudaMemcpyAsync(block_->tokens, prop.tokens_dev,
                                   static_cast<std::size_t>(lim) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
        cuda::sync_download(stream);
        const int dev_k = prop.count_dev != nullptr ? block_->count : lim;
        const int k = std::clamp(dev_k, 0, lim);
        if (k > 0) std::copy_n(block_->tokens, k, out_tokens.data());
        return k;
    }
    const int k = prop.host_count >= 0 ? std::min(prop.host_count, lim)
                                       : (prop.count_dev != nullptr ? std::clamp(*prop.count_dev, 0, lim) : lim);
    if (k > 0) std::copy_n(prop.tokens_dev, k, out_tokens.data());
    return k;
}

DraftHostIo::~DraftHostIo() noexcept {
    drain_tree_stats();
}

DraftHostIo::DraftHostIo(DraftHostIo&& other) noexcept
    : pinned_(std::move(other.pinned_)),
      block_(std::exchange(other.block_, nullptr)),
      last_tree_stats_dev_(std::exchange(other.last_tree_stats_dev_, nullptr)),
      tree_stats_queued_(std::exchange(other.tree_stats_queued_, false)),
      tree_stats_done_(std::move(other.tree_stats_done_)),
      tree_stats_in_flight_(std::exchange(other.tree_stats_in_flight_, false)) {}

DraftHostIo& DraftHostIo::operator=(DraftHostIo&& other) noexcept {
    if (this == &other) return *this;
    drain_tree_stats();
    pinned_ = std::move(other.pinned_);
    block_ = std::exchange(other.block_, nullptr);
    last_tree_stats_dev_ = std::exchange(other.last_tree_stats_dev_, nullptr);
    tree_stats_queued_ = std::exchange(other.tree_stats_queued_, false);
    tree_stats_done_ = std::move(other.tree_stats_done_);
    tree_stats_in_flight_ = std::exchange(other.tree_stats_in_flight_, false);
    return *this;
}

void DraftHostIo::drain_tree_stats() noexcept {
    if (tree_stats_in_flight_ && tree_stats_done_) {
        cuda::drain_teardown(tree_stats_done_);
    }
    tree_stats_in_flight_ = false;
}

void DraftHostIo::queue_tree_stats(const spec::Proposal& prop, Stream stream) {
    tree_stats_queued_ = false;
    last_tree_stats_dev_ = prop.tree_stats_dev;
    if (prop.tree_stats_dev == nullptr) return;
    if (stream != nullptr) {
        ensure_pinned();
        if (!tree_stats_done_) tree_stats_done_ = cuda::Event::create(cudaEventDisableTiming);
        CUDA_CHECK(cudaMemcpyAsync(&block_->tree_stats, prop.tree_stats_dev,
                                   sizeof(spec::TreeNodeStats), cudaMemcpyDeviceToHost,
                                   static_cast<cudaStream_t>(stream)));
        try {
            tree_stats_done_.record(stream);
        } catch (...) {
            cuda::drain_teardown(stream);
            throw;
        }
        tree_stats_in_flight_ = true;
        tree_stats_queued_ = true;
        return;
    }
    tree_stats_queued_ = true;
}

bool DraftHostIo::sync_and_read_tree_stats(spec::TreeNodeStats& out, Stream stream) {
    if (last_tree_stats_dev_ == nullptr) return false;
    if (stream != nullptr) {
        ensure_pinned();
        if (!tree_stats_queued_) {
            CUDA_CHECK(cudaMemcpyAsync(&block_->tree_stats, last_tree_stats_dev_,
                                       sizeof(spec::TreeNodeStats), cudaMemcpyDeviceToHost,
                                       static_cast<cudaStream_t>(stream)));
        }
        cuda::sync_download(stream);
        tree_stats_in_flight_ = false;
        out = block_->tree_stats;
        tree_stats_queued_ = false;
        return true;
    }
    out = *last_tree_stats_dev_;
    tree_stats_queued_ = false;
    return true;
}

Stats run_verify(VerifyModel& vm, const VerifyConfig& cfg, const float* first_logits_dev,
                 int start_pos, int max_new_tokens, const Sampling& sampling,
                 std::span<const int32_t> stop_ids, Sources sources,
                 FunctionRef<bool(std::span<const int32_t>)> on_tokens, CancelToken cancel,
                 std::span<const int32_t> prompt_ids, RoundSink* sink, DraftHostIo* host_io) {
    SEPPIA_CHECK(cfg.vocab_size > 0 && cfg.max_decode_m >= 1,
                 "spec::run_verify: invalid VerifyConfig");
    SEPPIA_CHECK(!sources.empty(), "spec::run_verify: at least one draft source is required");

    Drafter* const neural = sources.neural;
    SuffixPool* const suffix = sources.suffix;
    const Caps ncaps = neural != nullptr ? neural->caps() : Caps{};

    DraftHostIo owned_io;
    DraftHostIo& io = host_io != nullptr ? *host_io : owned_io;

    Timing local_timing{};
    DraftBudget local_budget{};
    DraftBudget* budget = cfg.budget;
    if (budget == nullptr) {
        local_timing.configure(false, cfg.has_offloaded_experts);
        local_budget.timing = &local_timing;
        local_budget.stops =
            make_stop_config(SpecMode::auto_pick, std::max({cfg.max_wide_rows, cfg.max_decode_m, 16}));
        budget = &local_budget;
    } else if (budget->timing == nullptr) {
        local_timing.configure(false, cfg.has_offloaded_experts);
        budget->timing = &local_timing;
    } else if (!budget->timing->is_configured()) {
        budget->timing->configure(false, cfg.has_offloaded_experts);
    }
    if (!budget->stops.valid()) {
        budget->stops = make_stop_config(
            SpecMode::auto_pick, std::max({cfg.max_wide_rows, cfg.max_decode_m, 16}));
    }
    const core::ScopeExit restore_budget_timing([budget, &local_timing]() noexcept {
        if (budget->timing == &local_timing) budget->timing = nullptr;
    });
    update_slot0_positions(cfg, start_pos);

    Stats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const bool forced_mode = !sampling.forced.empty();
    kernels::head::SamplingParams sp = to_sampling_params(sampling);
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0ULL};
    start_slot0_modifiers(cfg, sampling, prompt_ids);
    const bool has_modifiers = slot0_has_modifiers(cfg);

    TokenConstraint* const constraint = sampling.constraint.get();
    int32_t anchor = 0;
    if (forced_mode) {
        anchor = sampling.forced[0];
    } else {
        anchor = sample_single_slot0(cfg, first_logits_dev, sp, rng, constraint, has_modifiers);
    }
    validate_sampled_token(anchor, cfg.vocab_size);
    if (constraint != nullptr) {
        constraint->accept(anchor);
        constraint->commit();
    }
    if (forced_mode) {
        commit_slot0_modifiers(cfg, std::span<const int32_t>(&anchor, 1));
    }
    stats.generated_tokens = 1;

    const bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor, 1));
    vm.sync_pending_draft_prompt();

    const bool hit_stop0 = is_stop_token(anchor, stop_ids);
    const bool hit_forced_done0 = forced_mode && sampling.forced.size() <= 1u;
    const bool hit_len0 = stats.generated_tokens >= max_new_tokens || hit_forced_done0;
    const bool hit_ctx0 = start_pos >= query_max_ctx(vm, cfg);
    const bool hit_cancel0 = !go_initial || cancel.is_requested();
    if (hit_stop0 || hit_len0 || hit_ctx0 || hit_cancel0) {
        stats.finish = finish_reason_of(hit_cancel0, hit_stop0, hit_len0, hit_ctx0);
        return stats;
    }

    int pos = start_pos;
    auto clock_now = [&]() {
        return sink != nullptr ? sink->now() : std::chrono::steady_clock::now();
    };

    vm.prepare_session(sampling, neural);
    const VerifyCaps caps = vm.caps(sampling, has_modifiers);
    const bool greedy_det = (sp.temperature <= 0.0f);
    const bool stochastic = !greedy_det;
    const bool supports_tree =
        neural != nullptr && ncaps.supports_tree &&
        (has_cap(caps, VerifyCaps::tree_greedy) || has_cap(caps, VerifyCaps::tree_topk) ||
         has_cap(caps, VerifyCaps::tree_dense));
    const int full_tree_nodes = cfg.max_tree_nodes > 0 ? cfg.max_tree_nodes : cfg.max_decode_m;
    const int evict_tree_nodes = cfg.evict_tree_nodes;
    const int32_t suffix_placeholder =
        neural != nullptr ? ncaps.placeholder_token_id
                          : (suffix != nullptr ? suffix->placeholder_id() : k_suffix_placeholder_sentinel);
    const int tree_vocab_size =
        neural != nullptr && ncaps.vocab_size > 0 ? ncaps.vocab_size : cfg.vocab_size;

    TreeMetaEma tree_meta{};
    auto build_tree_cut = [&](int next_pos) noexcept -> TreeCut {
        if (budget->cooldown_rounds > 0 || (constraint != nullptr && constraint->is_active())) {
            return TreeCut{};
        }
        const VerifyCaps effective_caps =
            (!supports_tree || !vm.allow_branching_tree(next_pos)) ? VerifyCaps::none : caps;
        return pick_tree_cut(*budget, effective_caps, greedy_det, full_tree_nodes, evict_tree_nodes,
                             cfg.tree_max_width, cfg.tree_temp_greedy, cfg.tree_temp_sampled,
                             cfg.tree_depth_decay);
    };

    auto chain_continue = [&](const PassStats& ps) noexcept -> bool {
        if (budget->timing == nullptr || ps.step_prob_count <= 0) return true;
        float run_prob = 1.0f;
        float exp_tok = 1.0f;
        for (int i = 0; i < ps.step_prob_count; ++i) {
            run_prob *= budget->timing->chain_chance_rate(
                i, ps.step_probs[static_cast<std::size_t>(i)], stochastic);
            exp_tok += run_prob;
        }
        if (ps.step_prob_count >= ncaps.max_tokens) return false;
        const RoundState cur{
            .slots = 1,
            .width = ps.step_prob_count + 1,
            .exp_tokens = exp_tok,
            .draft_ms = ps.draft_ms,
            .is_tree = false,
        };
        const NextStep next{
            .add_rows = 1,
            .marginal_prob = run_prob * budget->timing->best_chained_rate(stochastic),
            .step_prob = run_prob,
            .extra_draft_ms = budget->timing->chain_step_cost_ms(),
            .is_tree = false,
        };
        return should_continue(*budget, next, cur);
    };

    auto make_draft_args = [&](int next_pos) -> DraftArgs {
        DraftArgs args{};
        args.temperature = sp.temperature;
        args.top_k = sp.top_k;
        args.top_p = sp.top_p;
        args.seed = rng.seed;
        args.rng_counter = rng.counter;
        args.tree_cut = build_tree_cut(next_pos);
        if (ncaps.supports_calibrated_chain && budget->timing != nullptr && greedy_det) {
            args.should_continue = chain_continue;
        }
        return args;
    };

    std::array<int32_t, k_max_spec_step_rows> host_suffix_draft{};
    std::array<int32_t, k_suffix_wide_max_tokens> suffix_probe_buf{};
    int host_suffix_k = 0;
    bool has_host_suffix = false;
    bool planned_wide_suffix = false;
    bool tree_stats_queued = false;
    spec::Proposal prop{};

    auto queue_proposal_sidecars = [&](const spec::Proposal& p) {
        tree_stats_queued = false;
        if (supports_tree && p.tree_stats_dev != nullptr) {
            io.queue_tree_stats(p, cfg.stream);
            tree_stats_queued = true;
        }
    };

    auto plan_suffix_round = [&](int next_pos, bool can_wide_now,
                                 const TreeCut& tree_cut,
                                 SuffixWideMatch& out_match) noexcept -> RoundPlan {
        out_match = {};
        const int live_rem_ctx = std::max(0, query_max_ctx(vm, cfg) - next_pos);
        const int live_rem_gen = std::max(0, max_new_tokens - stats.generated_tokens);
        const int probe_cap =
            (suffix != nullptr)
                ? std::min<int>({suffix->wide_max_tokens(), k_suffix_wide_max_tokens,
                                 static_cast<int>(suffix_probe_buf.size())})
                : 0;
        if (suffix != nullptr && probe_cap > 0) {
            out_match = suffix->slot(0).lookup_wide(
                std::span<int32_t>(suffix_probe_buf.data(), static_cast<std::size_t>(probe_cap)));
        }
        const int max_m =
            neural != nullptr ? std::min(cfg.max_decode_m, ncaps.max_tokens + 1)
                              : std::min(cfg.max_decode_m, suffix->max_tokens() + 1);
        int max_suf_k = 0;
        if (suffix != nullptr) {
            const int cap_from_neural =
                (neural != nullptr && ncaps.suffix_max_tokens > 0)
                    ? std::min(ncaps.suffix_max_tokens, suffix->max_tokens())
                    : suffix->max_tokens();
            max_suf_k = std::max(0, std::min(cfg.max_decode_m - 1, cap_from_neural));
        }
        const float neural_exp =
            tree_meta.has_meta ? std::max(1.5f, tree_meta.ema_exp_full)
                               : (tree_cut.target_nodes >= 4
                                      ? 3.5f
                                      : std::max(1.0f, 1.0f + budget->neural_accept_ema));
        const RoundInput in{
            .has_neural = neural != nullptr,
            .neural_supports_tree = neural != nullptr && ncaps.supports_tree &&
                                    tree_cut.target_nodes >= 4,
            .neural_allows_stochastic_suffix = neural != nullptr && ncaps.allow_stochastic_suffix,
            .can_wide_verify = can_wide_now,
            .stochastic = sp.temperature > 0.0f,
            .max_decode_m = max_m,
            .max_suffix_k = max_suf_k,
            .max_wide_rows = cfg.max_wide_rows,
            .rem_ctx_tokens = live_rem_ctx,
            .rem_gen_tokens = live_rem_gen,
            .min_stochastic_suffix_len =
                neural != nullptr ? ncaps.min_stochastic_suffix_len : 8,
            .neural_exp_tokens = neural_exp,
            .suffix_match = out_match,
        };
        return pick_round(*budget, in);
    };

    auto emit_round_proposal = [&](int next_pos, FunctionRef<Proposal(const DraftArgs&)> emit_neural) {
        has_host_suffix = false;
        planned_wide_suffix = false;
        host_suffix_k = 0;

        DraftArgs args = make_draft_args(next_pos);
        const bool can_wide_now =
            suffix != nullptr && !forced_mode &&
            has_cap(caps, VerifyCaps::wide_linear_verify) && cfg.seal_wide_ready &&
            cfg.max_wide_rows > cfg.max_decode_m &&
            (constraint == nullptr || (!constraint->is_active() &&
                                       constraint->pending_forced_tokens().empty() &&
                                       !constraint->may_activate_within(k_min_wide_draft_tokens)));
        SuffixWideMatch sm{};
        const RoundPlan rplan = plan_suffix_round(next_pos, can_wide_now, args.tree_cut, sm);

        if (rplan.choice == RoundChoice::plain) {
            if (neural != nullptr) {
                (void)emit_neural(DraftArgs{.commit_only = true});
            }
            prop = Proposal{.mode = Mode::greedy_only, .max_tokens = 0, .host_count = 0};
            queue_proposal_sidecars(prop);
            return;
        }

        if (neural != nullptr && ncaps.supports_graft_suffix) {
            if (suffix != nullptr && sp.temperature <= 0.0f) {
                const SuffixMatch graft_m =
                    suffix->slot(0).lookup(std::min(ncaps.max_tokens, k_suffix_max_tokens));
                if (graft_m.is_strong()) {
                    args.suffix_hint_len = graft_m.match_len;
                    args.suffix_hint_tokens = std::span<const int32_t>(
                        graft_m.tokens, static_cast<std::size_t>(graft_m.count));
                }
            }
            prop = emit_neural(args);
            queue_proposal_sidecars(prop);
            return;
        }

        if (suffix != nullptr &&
            (rplan.choice == RoundChoice::suffix_wide || rplan.choice == RoundChoice::suffix_short)) {
            const int max_copy =
                std::min({rplan.draft_tokens, sm.count, static_cast<int>(host_suffix_draft.size())});
            host_suffix_k = max_copy;
            if (host_suffix_k > 0) {
                std::copy_n(suffix_probe_buf.data(), host_suffix_k, host_suffix_draft.data());
            }
            has_host_suffix = true;
            planned_wide_suffix = (rplan.choice == RoundChoice::suffix_wide &&
                                   host_suffix_k >= k_min_wide_draft_tokens);
            if (neural != nullptr && rplan.commit_neural_only) {
                (void)emit_neural(DraftArgs{.commit_only = true});
            }
            prop = Proposal{.mode = Mode::greedy_only,
                            .max_tokens = host_suffix_k,
                            .host_count = host_suffix_k};
            queue_proposal_sidecars(prop);
            return;
        }

        if (neural == nullptr) {
            has_host_suffix = true;
            prop = Proposal{.mode = Mode::greedy_only, .max_tokens = 0, .host_count = 0};
            queue_proposal_sidecars(prop);
            return;
        }

        if (suffix != nullptr && rplan.pass_suffix_hint && sm.count > 0) {
            const int hint_cap = std::max(0, ncaps.max_suffix_hint_tokens);
            const int hint_n = std::min(sm.count, hint_cap);
            for (int i = 0; i < hint_n; ++i) {
                int32_t t = sanitize_token_id(suffix_probe_buf[static_cast<std::size_t>(i)],
                                              suffix_placeholder);
                if (tree_vocab_size > 0 && t >= tree_vocab_size) t = suffix_placeholder;
                suffix_probe_buf[static_cast<std::size_t>(i)] = t;
            }
            args.suffix_hint_len = sm.match_len;
            args.suffix_hint_tokens =
                std::span<const int32_t>(suffix_probe_buf.data(), static_cast<std::size_t>(hint_n));
        }
        prop = emit_neural(args);
        queue_proposal_sidecars(prop);
    };

    auto propose_round = [&](int32_t tok, int next_pos) {
        if (suffix != nullptr) {
            const int32_t safe_tok = sanitize_token_id(tok, suffix_placeholder);
            suffix->slot(0).append(next_pos, std::span<const int32_t>(&safe_tok, 1));
        }
        auto emit_fn = [&](const DraftArgs& args) {
            return neural->propose(tok, next_pos, args, cfg.stream);
        };
        emit_round_proposal(next_pos, emit_fn);
    };

    auto advance_round = [&](std::span<const int32_t> committed_span, const uint16_t* taps,
                             int first_verified_pos, int next_pos) {
        if (suffix != nullptr && !committed_span.empty()) {
            suffix->slot(0).append(first_verified_pos, committed_span);
        }
        auto emit_fn = [&](const DraftArgs& args) {
            return neural->advance(committed_span, nullptr, taps, first_verified_pos, args,
                                   cfg.stream);
        };
        emit_round_proposal(next_pos, emit_fn);
    };

    auto prev_round_end = clock_now();
    double non_compute_ms = 0.0;
    bool prev_round_was_plain = false;
    auto time_non_compute = [&](auto&& fn) -> bool {
        const auto t0 = clock_now();
        const bool keep = fn();
        non_compute_ms +=
            std::max(0.0, std::chrono::duration<double, std::milli>(clock_now() - t0).count());
        return keep;
    };

    propose_round(anchor, pos);

    int high_accept_streak = 0;
    VerifySession session{vm,          cfg,        neural,
                          suffix,      constraint, sp,
                          rng,         has_modifiers,
                          stop_ids,    max_new_tokens,
                          on_tokens,   cancel,     sink,
                          *budget,     pos,        anchor,
                          high_accept_streak,      stats};
    const int max_before_round_tokens = std::max(cfg.max_wide_rows, cfg.max_decode_m);
    std::array<int32_t, k_max_spec_step_rows + 1> batch_tokens{};
    std::array<int32_t, k_max_spec_step_rows> draft_host{};
    std::array<int32_t, k_max_spec_step_rows + 1> committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int live_max_ctx = query_max_ctx(vm, cfg);
        if (pos >= live_max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        int rem_gen = max_new_tokens - stats.generated_tokens;
        if (forced_mode) {
            rem_gen = std::min(rem_gen, static_cast<int>(sampling.forced.size()) -
                                            stats.generated_tokens);
            if (rem_gen <= 0) {
                stats.finish = FinishReason::length;
                break;
            }
        }
        const int rem_ctx = live_max_ctx - pos;
        const int round_pos = pos;

        if (!forced_mode) {
            const PhaseStep pf_step = run_pending_forced_step(
                session, suffix_placeholder, round_pos, rem_gen, rem_ctx, propose_round);
            if (pf_step == PhaseStep::break_loop) break;
            if (pf_step == PhaseStep::continue_loop) {
                prev_round_was_plain = false;
                prev_round_end = clock_now();
                non_compute_ms = 0.0;
                continue;
            }
        }

        if (sink != nullptr &&
            !time_non_compute([&] { return sink->before_round(round_pos, max_before_round_tokens); })) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }

        const int post_hook_rem_ctx = query_max_ctx(vm, cfg) - round_pos;
        if (post_hook_rem_ctx <= 0) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int budget_nodes = neural != nullptr ? ncaps.effective_verify_nodes()
                                                   : (suffix->max_tokens() + 1);
        constexpr int k_cascade_bucket = Timing::k_cascade_bucket_rows;
        const int cascade_cap =
            (budget_nodes > cfg.max_decode_m) ? std::min(budget_nodes, k_cascade_bucket) : 0;
        const SoloConstraintGate pre_gate = eval_solo_constraint_gate(
            constraint, rem_gen, full_tree_nodes, k_min_wide_draft_tokens, k_cascade_bucket);
        const bool constrain_round = pre_gate.constrain_round;
        const bool gate_spec = (budget->cooldown_rounds <= 0);

        int wide_k = 0;
        const int max_wide_rows = cfg.max_wide_rows;
        const bool can_wide =
            gate_spec && suffix != nullptr && !forced_mode &&
            has_cap(caps, VerifyCaps::wide_linear_verify) && pre_gate.allow_wide &&
            cfg.seal_wide_ready && max_wide_rows > cfg.max_decode_m;
        if (can_wide && planned_wide_suffix && host_suffix_k >= k_min_wide_draft_tokens) {
            wide_k = try_wide_suffix_draft(vm, cfg, host_suffix_draft, host_suffix_k,
                                           post_hook_rem_ctx, pre_gate.rem_spec, constraint,
                                           draft_host);
        }
        const bool is_wide = (wide_k >= k_min_wide_draft_tokens);

        bool is_tree = gate_spec && !forced_mode && !is_wide && !has_host_suffix &&
                       !constrain_round && supports_tree && prop.tree_spec_dev != nullptr &&
                       post_hook_rem_ctx >= full_tree_nodes &&
                       (pre_gate.rem_force < 0 || pre_gate.rem_force >= 2);
        const int active_full_tree =
            (prop.host_count >= 3 && prop.host_count + 1 <= full_tree_nodes)
                ? (prop.host_count + 1)
                : full_tree_nodes;
        int tree_m = active_full_tree;
        if (is_tree && prop.tree_spec_evict_dev != nullptr && evict_tree_nodes >= 4 &&
            evict_tree_nodes < active_full_tree && tree_meta.has_meta && budget->timing != nullptr) {
            tree_m = budget->timing->pick_solo_tree_rows(tree_meta.ema_exp_alt,
                                                         tree_meta.ema_exp_full, evict_tree_nodes,
                                                         active_full_tree,
                                                         budget->spill_miss_rate);
        }

        bool is_cascade = false;
        int cascade_k = 0;
        int cascade_pass1_depth = 0;
        const bool want_cascade_probe =
            is_tree && neural != nullptr && ncaps.supports_cascade &&
            has_cap(caps, VerifyCaps::cascade_two_pass) && cascade_cap >= 12 &&
            pre_gate.allow_cascade && cfg.seal_wide_ready && max_wide_rows >= cascade_cap &&
            post_hook_rem_ctx >= cascade_cap && prop.tree_stats_dev != nullptr &&
            budget->timing != nullptr && high_accept_streak >= 2 && tree_meta.has_meta &&
            should_try_cascade(*budget, tree_meta.ema_deep_prob, tree_meta.ema_exp_full,
                               active_full_tree, k_cascade_bucket, stochastic);
        if (want_cascade_probe &&
            try_cascade_draft(session, io, tree_meta, tree_stats_queued, rng.seed, rng.counter,
                              round_pos, active_full_tree, cascade_cap, post_hook_rem_ctx,
                              pre_gate.rem_spec, draft_host, cascade_k, cascade_pass1_depth)) {
            is_tree = false;
            is_cascade = true;
        }

        const SoloConstraintGate mega_gate =
            (tree_m == full_tree_nodes)
                ? pre_gate
                : eval_solo_constraint_gate(constraint, rem_gen, tree_m, k_min_wide_draft_tokens,
                                            k_cascade_bucket);
        const bool use_mega = is_tree && has_cap(caps, VerifyCaps::solo_mega_graph) &&
                              mega_gate.allow_mega && rem_gen >= tree_m &&
                              post_hook_rem_ctx >= tree_m;
        const bool snap_mega_rollback = use_mega && (!stop_ids.empty() || constraint != nullptr);

        int k_draft = 0;
        bool use_device_handoff = false;
        const bool use_device_overlap =
            gate_spec && !is_wide && !is_cascade && !is_tree && !has_host_suffix &&
            !constrain_round && !forced_mode && has_cap(caps, VerifyCaps::device_overlap) &&
            constraint == nullptr && prop.host_count < 0 && post_hook_rem_ctx >= cfg.max_decode_m &&
            pre_gate.rem_spec >= cfg.max_decode_m;

        if (is_tree) {
            k_draft = std::max(0, tree_m - 1);
        } else if (is_wide) {
            k_draft = wide_k;
        } else if (is_cascade) {
            k_draft = cascade_k;
        } else if (gate_spec && !use_device_overlap) {
            const int max_k_bound =
                std::min({cfg.max_decode_m - 1, post_hook_rem_ctx - 1, pre_gate.rem_spec - 1});
            if (has_host_suffix) {
                k_draft = std::min(host_suffix_k, max_k_bound);
                if (k_draft > 0) {
                    std::copy_n(host_suffix_draft.data(), k_draft, draft_host.data());
                    const bool may_activate_linear =
                        constraint != nullptr && constraint->may_activate_within(k_draft);
                    if (constraint != nullptr && (constrain_round || may_activate_linear)) {
                        k_draft = clip_constrained_draft(
                            constraint,
                            std::span<const int32_t>(draft_host.data(),
                                                     static_cast<std::size_t>(k_draft)));
                    }
                }
            } else {
                const int max_k = std::min(prop.max_tokens, max_k_bound);
                if (max_k > 0 && prop.tree_spec_dev == nullptr && prop.tokens_dev != nullptr) {
                    if (has_cap(caps, VerifyCaps::device_draft_handoff) && !constrain_round &&
                        !has_modifiers && constraint == nullptr && prop.host_count > 0 &&
                        prop.host_count <= max_k) {
                        k_draft = prop.host_count;
                        use_device_handoff = true;
                    } else {
                        k_draft = io.download_draft(prop, max_k, draft_host, cfg.stream);
                        const bool may_activate_linear =
                            constraint != nullptr && constraint->may_activate_within(k_draft);
                        if (constraint != nullptr && (constrain_round || may_activate_linear) &&
                            k_draft > 0) {
                            k_draft = clip_constrained_draft(
                                constraint,
                                std::span<const int32_t>(draft_host.data(),
                                                         static_cast<std::size_t>(k_draft)));
                        }
                    }
                }
            }
        }

        const auto round_t0 = clock_now();
        const float* const m1_logits =
            (!is_tree && !is_wide && !is_cascade && !use_device_overlap && k_draft == 0 &&
             cfg.use_decode_logits_for_m1)
                ? vm.decode_logits(anchor, round_pos)
                : nullptr;
        if (m1_logits != nullptr) {
            const PhaseStep m1_step = run_m1_decode_step(
                session, m1_logits, sampling.forced, round_pos, round_t0, prev_round_end,
                non_compute_ms, prev_round_was_plain, clock_now, advance_round);
            if (m1_step == PhaseStep::break_loop) break;
            continue;
        }

        const int m = is_tree ? tree_m : (k_draft + 1);
        const int exec_rows =
            is_tree ? tree_m
                    : ((is_wide || is_cascade)
                           ? mem::pick_wide_solo_bucket_rows(m, cfg.max_wide_rows)
                           : mem::pick_verify_bucket_rows(m));
        batch_tokens[0] = anchor;
        if (!is_tree && !use_device_handoff && !use_device_overlap) {
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    draft_host[static_cast<std::size_t>(i)];
            }
        }

        VerifyStepRequest req{};
        req.pos = round_pos;
        req.m = m;
        req.exec_rows = exec_rows;
        req.generated_tokens = stats.generated_tokens;
        req.tokens =
            (!is_tree && !use_device_handoff && !use_device_overlap)
                ? std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m))
                : std::span<const int32_t>(&anchor, 1);
        req.dev_draft_tokens = has_host_suffix ? nullptr : prop.tokens_dev;
        const bool used_evict_tree =
            is_tree && (tree_m == evict_tree_nodes) && (prop.tree_spec_evict_dev != nullptr);
        req.tree_spec_dev =
            is_tree ? (used_evict_tree ? prop.tree_spec_evict_dev : prop.tree_spec_dev) : nullptr;
        req.proposal = &prop;
        req.path = use_mega
                       ? VerifyPath::mega
                       : (is_tree
                              ? VerifyPath::tree
                              : (is_wide
                                     ? VerifyPath::wide
                                     : (is_cascade
                                            ? VerifyPath::cascade
                                            : (forced_mode ? VerifyPath::forced
                                                           : VerifyPath::linear))));
        req.delivery = use_device_overlap
                           ? DraftDelivery::device_overlap
                           : (use_device_handoff ? DraftDelivery::device_handoff
                                                 : DraftDelivery::host);
        req.record_taps = cfg.has_taps;
        req.allow_bg_ctx_proj = cfg.has_taps;
        req.snap_mega_rollback = snap_mega_rollback;
        req.has_modifiers = has_modifiers;
        req.head_path =
            is_tree ? pick_tree_head_path(caps, sp.temperature) : nn::HeadSamplePath::dense_logits;
        req.sampling = sp;
        req.rng = rng;
        req.constraint = constraint;
        req.forced_tokens = sampling.forced;

        const auto verify_t0 = clock_now();
        const VerifyStepOutcome out = vm.verify_step(req, neural);
        const auto verify_t1 = clock_now();

        if (out.tree_stats_ready) {
            tree_stats_queued = false;
            tree_meta.harvest(out.tree_stats, evict_tree_nodes);
        } else if (tree_stats_queued) {
            spec::TreeNodeStats fresh{};
            if (io.sync_and_read_tree_stats(fresh, cfg.stream)) {
                tree_meta.harvest(fresh, evict_tree_nodes);
            }
            tree_stats_queued = false;
        }

        const int verified_rows = out.verified_rows > 0 ? out.verified_rows : m;
        const int accepted = std::clamp(out.accepted, 0, std::max(0, verified_rows - 1));
        const int raw_acc_rows = accepted + 1;

        if (out.emitted_filled) {
            for (int i = 0; i < raw_acc_rows; ++i) {
                committed[static_cast<std::size_t>(i)] = out.emitted[static_cast<std::size_t>(i)];
            }
            for (int i = 0; i < accepted; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    out.emitted[static_cast<std::size_t>(i)];
            }
        } else {
            for (int i = 0; i < accepted; ++i) {
                committed[static_cast<std::size_t>(i)] =
                    batch_tokens[static_cast<std::size_t>(i + 1)];
            }
            committed[static_cast<std::size_t>(accepted)] = out.next_token;
        }
        validate_sampled_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc_rows)),
            cfg.vocab_size);

        if (out.rng_counter_after > rng.counter) {
            rng.counter = out.rng_counter_after;
        }

        const SpecRoundCommit rc = commit_spec_round_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc_rows)),
            rem_gen, stop_ids, constraint, constrain_round);
        const int kept = rc.emit_tokens;
        const int committed_rows = rc.round_tokens;
        const bool forced_done =
            forced_mode &&
            static_cast<std::size_t>(stats.generated_tokens + kept) >= sampling.forced.size();
        const bool will_terminate =
            rc.hit_stop || forced_done || (stats.generated_tokens + kept >= max_new_tokens) ||
            (round_pos + kept >= query_max_ctx(vm, cfg));
        const int keep_rows = will_terminate ? std::max(1, kept) : std::max(1, committed_rows);
        const bool truncated = (keep_rows < raw_acc_rows);
        if (truncated && sp.temperature > 0.0f &&
            rng.counter >= static_cast<uint64_t>(raw_acc_rows - keep_rows)) {
            rng.counter -= static_cast<uint64_t>(raw_acc_rows - keep_rows);
        }

        kernels::TreeCommit sc_commit = out.commit;
        if (sc_commit.count <= 0) {
            sc_commit = {};
            const int lim = std::min(keep_rows, static_cast<int>(std::size(sc_commit.path)));
            for (int i = 0; i < lim; ++i) sc_commit.path[i] = static_cast<int16_t>(i);
        }
        sc_commit.count = keep_rows;

        const VerifyPath commit_path =
            use_mega
                ? VerifyPath::mega
                : ((is_tree || out.is_tree_actual)
                       ? VerifyPath::tree
                       : (is_wide ? VerifyPath::wide
                                  : (is_cascade ? VerifyPath::cascade
                                                : (forced_mode ? VerifyPath::forced
                                                               : VerifyPath::linear))));
        const bool pre_cancel = cancel.is_requested();
        const bool is_terminal = will_terminate || pre_cancel;
        const StateCommit sc{
            .round_pos = round_pos,
            .verified_rows = verified_rows,
            .raw_accepted_rows = raw_acc_rows,
            .keep_rows = keep_rows,
            .keep_emitted = kept,
            .path = commit_path,
            .is_terminal = is_terminal,
            .record_taps = req.record_taps,
            .truncated = truncated,
            .used_device_overlap = out.used_device_overlap,
            .tree_commit = sc_commit,
            .batch_tokens =
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(keep_rows)),
            .committed_tokens =
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_rows)),
        };

        float obs_spill_miss = -1.0f;
        if (cfg.spill_moe != nullptr) {
            cfg.spill_moe->settle_accepted(raw_acc_rows);
            if (cfg.pending_spill_settle_rows != nullptr) *cfg.pending_spill_settle_rows = 0;
            obs_spill_miss = cfg.spill_moe->stats().miss_frac_ema;
        }

        constexpr double k_max_round_gap_ms = 50.0;
        const int round_draft_tokens = std::max(0, verified_rows - 1);
        const double raw_verify_ms =
            std::chrono::duration<double, std::milli>(verify_t1 - verify_t0).count();
        const double full_round_ms =
            std::chrono::duration<double, std::milli>(verify_t1 - prev_round_end).count() -
            non_compute_ms;
        const bool use_full_plain =
            (round_draft_tokens == 0) && prev_round_was_plain &&
            full_round_ms >= raw_verify_ms && full_round_ms <= raw_verify_ms + k_max_round_gap_ms;
        const double raw_round_ms =
            ((round_draft_tokens > 0 || use_full_plain) && full_round_ms >= raw_verify_ms &&
             full_round_ms <= raw_verify_ms + k_max_round_gap_ms)
                ? full_round_ms
                : std::chrono::duration<double, std::milli>(verify_t1 - round_t0).count();
        prev_round_end = verify_t1;
        non_compute_ms = 0.0;
        const float round_ms =
            (!out.was_graph_capture && raw_round_ms >= k_min_gate_timing_ms)
                ? static_cast<float>(raw_round_ms)
                : 0.0f;
        const double obs_raw_verify_ms =
            (round_draft_tokens == 0) ? (use_full_plain ? full_round_ms : 0.0) : raw_verify_ms;
        const float verify_ms =
            (!out.was_graph_capture && obs_raw_verify_ms >= k_min_gate_timing_ms)
                ? static_cast<float>(obs_raw_verify_ms)
                : 0.0f;
        prev_round_was_plain = !out.was_graph_capture && (round_draft_tokens == 0);
        std::span<const float> chain_probs{};
        if (!is_wide && !is_tree && !has_host_suffix && round_draft_tokens > 0 &&
            prop.pass_stats.step_prob_count > 0) {
            chain_probs = std::span<const float>(
                prop.pass_stats.step_probs.data(),
                static_cast<std::size_t>(prop.pass_stats.step_prob_count));
        }
        if (is_cascade && budget->timing != nullptr) {
            budget->timing->observe_cascade_gain(std::max(0, accepted - cascade_pass1_depth),
                                                 stochastic);
        }
        const int obs_verify_rows =
            (is_tree || out.is_tree_actual)
                ? std::max(exec_rows, verified_rows)
                : ((verified_rows > exec_rows) ? mem::pick_verify_bucket_rows(verified_rows)
                                               : exec_rows);
        const RoundKind obs_kind =
            (round_draft_tokens <= 0)
                ? RoundKind::plain
                : ((is_tree || out.is_tree_actual)
                       ? RoundKind::neural_tree
                       : (is_wide ? RoundKind::suffix_wide
                                  : (has_host_suffix ? RoundKind::suffix_short
                                                     : RoundKind::neural_linear)));
        observe_round(*budget, RoundObs{
                                   .slots = 1,
                                   .verify_rows = obs_verify_rows,
                                   .draft_tokens = round_draft_tokens,
                                   .accepted_tokens = accepted,
                                   .round_ms = round_ms,
                                   .verify_ms = verify_ms,
                                   .draft_ms = (use_mega || out.used_device_overlap)
                                                   ? 0.0f
                                                   : prop.pass_stats.draft_ms,
                                   .draft_step_ms = prop.pass_stats.draft_step_ms,
                                   .spill_miss_rate = obs_spill_miss,
                                   .kind = obs_kind,
                                   .stochastic = stochastic,
                                   .was_graph_capture = out.was_graph_capture,
                                   .chain_step_probs = chain_probs,
                               });

        pos = round_pos + keep_rows;
        update_slot0_positions(cfg, pos);
        stats.generated_tokens += kept;
        if (round_draft_tokens > 0) {
            ++stats.rounds;
        } else {
            ++stats.plain_rounds;
        }
        stats.draft_tokens += round_draft_tokens;
        stats.accepted_tokens += std::min(accepted, std::max(0, committed_rows - 1));
        high_accept_streak =
            (accepted >= std::max(1, cfg.max_decode_m - 2)) ? (high_accept_streak + 1) : 0;

        const uint16_t* const taps = out.taps_dev != nullptr ? out.taps_dev : cfg.taps_dev;
        if (!is_terminal) {
            anchor = committed[static_cast<std::size_t>(keep_rows - 1)];
        }

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(kept));
        bool modifiers_committed = false;
        auto overlap_fn = [&]() {
            if (kept > 0 && !modifiers_committed) {
                commit_slot0_modifiers(cfg, emit_span);
                modifiers_committed = true;
            }
            if (is_terminal) {
                const int fin_acc = std::max(0, keep_rows - 1);
                const std::span<const int32_t> acc_span(committed.data(),
                                                        static_cast<std::size_t>(fin_acc));
                if (suffix != nullptr && !acc_span.empty() && !out.used_device_overlap) {
                    suffix->slot(0).append(round_pos + 1, acc_span);
                }
                if (neural != nullptr && !out.used_device_overlap) {
                    neural->finish_round(acc_span, nullptr, taps, round_pos + 1, cfg.stream);
                }
                return;
            }
            if (out.used_device_overlap) {
                prop = out.overlapped_prop;
                has_host_suffix = false;
                host_suffix_k = 0;
                queue_proposal_sidecars(prop);
            } else {
                advance_round(
                    std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_rows)),
                    taps, round_pos + 1, pos);
            }
        };
        vm.commit_and_overlap(sc, overlap_fn);
        if (kept > 0 && !modifiers_committed) commit_slot0_modifiers(cfg, emit_span);

        if (is_terminal) {
            const bool hit_cancel = pre_cancel || (on_tokens && !on_tokens(emit_span));
            const bool hit_len = stats.generated_tokens >= max_new_tokens || forced_done;
            const bool hit_ctx = pos >= query_max_ctx(vm, cfg);
            stats.drafter_synced = !hit_cancel;
            stats.finish = finish_reason_of(hit_cancel, rc.hit_stop, hit_len, hit_ctx);
            break;
        }

        if (!time_non_compute([&] {
                return (!on_tokens || on_tokens(emit_span)) &&
                       (sink == nullptr ||
                        sink->after_round(pos, emit_span, round_draft_tokens));
            })) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    return stats;
}

int init_wide_verify(const WideVerifyPlan& plan, Stream stream, cuda::DeviceBuffer& out_buf,
                     FunctionRef<void(nn::Ctx&, int)> measure_fn,
                     FunctionRef<void(int, nn::Ctx&)> bind_fn) {
    SEPPIA_CHECK(measure_fn && bind_fn, "spec::init_wide_verify: measure_fn and bind_fn required");
    const std::size_t avail_bytes = cuda::available_vram_above_floor(-1, plan.vram_floor_bytes);
    const std::size_t align_bytes = std::max<std::size_t>(256u, plan.align_bytes);

    for (int cand : {128, 64, 32, 16}) {
        if (cand > plan.chunk_cap) continue;
        nn::Ctx measure_ctx = nn::Ctx::measure();
        {
            auto scope = measure_ctx.scope();
            measure_fn(measure_ctx, cand);
        }
        const std::size_t need = math::align_up(measure_ctx.total_bytes(), align_bytes);
        if (need == 0 || avail_bytes < mem::sat_add(need, plan.headroom_bytes)) continue;

        cuda::DeviceBuffer next_buf;
        try {
            next_buf = cuda::DeviceBuffer(need);
            next_buf.zero_async(stream);
            nn::Ctx bind_ctx = nn::Ctx::over(next_buf.data(), need, stream);
            {
                auto scope = bind_ctx.scope();
                bind_fn(cand, bind_ctx);
            }
        } catch (const mem::Exhausted&) {
            next_buf.reset();
            continue;
        }
        out_buf = std::move(next_buf);
        return cand;
    }

    out_buf.reset();
    perf::state().note("wide_verify_oom", plan.oom_note_detail);
    return 0;
}

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream) {
    switch (kind) {
        case Kind::none:
        case Kind::suffix:
            return nullptr;
        case Kind::dspark:
            throw std::invalid_argument(
                "spec::make: family-native drafter must be created via Model::make_native_drafter");
        case Kind::dflash2:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "spec::make: DFlash2 requires shared target weights");
            return spec::dflash2::make_dflash2(settings, facts, use_cuda_graphs, model_path,
                                               *shared_weights, max_ctx_tokens, stream);
        case Kind::mtp:
            throw std::invalid_argument("spec::make: mtp requires a model with native MTP weights");
        case Kind::hybrid:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "spec::make: hybrid requires shared target weights");
            if (spec::dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return spec::dflash2::make_dflash2(settings, facts, use_cuda_graphs, model_path,
                                                   *shared_weights, max_ctx_tokens, stream);
            }
            throw std::invalid_argument(
                "spec::make: non-DFlash2 hybrid requires Model::make_native_drafter");
    }
    throw std::invalid_argument("spec::make: unknown drafter kind");
}

}  // namespace seppia::spec
