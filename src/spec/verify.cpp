#include "spec/verify.h"
#include "spec/mtp.h"
#include "spec/suffix_hybrid.h"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/pinned_ring.h"
#include "cuda/probe.h"
#include "cuda/stream.h"
#include "kernels/control/spec.h"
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
    return sample_slot0_single(*cfg.sampler, cfg.vocab_size, cfg.logits_stride_elems, logits_dev,
                               sp, rng, constraint, has_modifiers, cfg.stream);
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
    drain_tree_meta();
}

DraftHostIo::DraftHostIo(DraftHostIo&& other) noexcept
    : pinned_(std::move(other.pinned_)),
      block_(std::exchange(other.block_, nullptr)),
      last_tree_meta_dev_(std::exchange(other.last_tree_meta_dev_, nullptr)),
      tree_meta_queued_(std::exchange(other.tree_meta_queued_, false)),
      tree_meta_done_(std::move(other.tree_meta_done_)),
      tree_meta_in_flight_(std::exchange(other.tree_meta_in_flight_, false)) {}

DraftHostIo& DraftHostIo::operator=(DraftHostIo&& other) noexcept {
    if (this == &other) return *this;
    drain_tree_meta();
    pinned_ = std::move(other.pinned_);
    block_ = std::exchange(other.block_, nullptr);
    last_tree_meta_dev_ = std::exchange(other.last_tree_meta_dev_, nullptr);
    tree_meta_queued_ = std::exchange(other.tree_meta_queued_, false);
    tree_meta_done_ = std::move(other.tree_meta_done_);
    tree_meta_in_flight_ = std::exchange(other.tree_meta_in_flight_, false);
    return *this;
}

void DraftHostIo::drain_tree_meta() noexcept {
    if (tree_meta_in_flight_ && tree_meta_done_) {
        cuda::drain_teardown(tree_meta_done_);
    }
    tree_meta_in_flight_ = false;
}

void DraftHostIo::queue_tree_meta(const spec::Proposal& prop, Stream stream) {
    tree_meta_queued_ = false;
    last_tree_meta_dev_ = prop.tree_meta_dev;
    if (prop.tree_meta_dev == nullptr) return;
    if (stream != nullptr) {
        ensure_pinned();
        if (!tree_meta_done_) tree_meta_done_ = cuda::Event::create(cudaEventDisableTiming);
        CUDA_CHECK(cudaMemcpyAsync(&block_->tree_meta, prop.tree_meta_dev,
                                   sizeof(spec::TreeDraftMeta), cudaMemcpyDeviceToHost,
                                   static_cast<cudaStream_t>(stream)));
        try {
            tree_meta_done_.record(stream);
        } catch (...) {
            cuda::drain_teardown(stream);
            throw;
        }
        tree_meta_in_flight_ = true;
        tree_meta_queued_ = true;
        return;
    }
    tree_meta_queued_ = true;
}

bool DraftHostIo::sync_and_read_tree_meta(spec::TreeDraftMeta& out, Stream stream,
                                          bool already_synced) {
    if (last_tree_meta_dev_ == nullptr) return false;
    if (stream != nullptr) {
        ensure_pinned();
        const bool was_queued = tree_meta_queued_;
        if (!was_queued) {
            CUDA_CHECK(cudaMemcpyAsync(&block_->tree_meta, last_tree_meta_dev_,
                                       sizeof(spec::TreeDraftMeta), cudaMemcpyDeviceToHost,
                                       static_cast<cudaStream_t>(stream)));
        }
        if (!already_synced || !was_queued) {
            cuda::sync_download(stream);
        }
        tree_meta_in_flight_ = false;
        out = block_->tree_meta;
        tree_meta_queued_ = false;
        return true;
    }
    out = *last_tree_meta_dev_;
    tree_meta_queued_ = false;
    return true;
}

Stats run_verify(VerifyModel& vm, const VerifyConfig& cfg, const float* first_logits_dev,
                 int start_pos, int max_new_tokens, const Sampling& sampling,
                 std::span<const int32_t> stop_ids, spec::Drafter& drafter,
                 FunctionRef<bool(std::span<const int32_t>)> on_tokens, CancelToken cancel,
                 std::span<const int32_t> prompt_ids, RoundSink* sink, DraftHostIo* host_io) {
    SEPPIA_CHECK(cfg.vocab_size > 0 && cfg.max_decode_m >= 1,
                 "spec::run_verify: invalid VerifyConfig");

    DraftHostIo owned_io;
    DraftHostIo& io = host_io != nullptr ? *host_io : owned_io;

    DraftCostModel* const cost_model = cfg.solo_draft_cost;
    if (cost_model != nullptr &&
        (!cost_model->is_configured() ||
         cost_model->has_offloaded_experts() != cfg.has_offloaded_experts)) {
        cost_model->configure(cfg.has_offloaded_experts);
    }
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
    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    auto clock_now = [&]() {
        return sink != nullptr ? sink->now() : std::chrono::steady_clock::now();
    };
    SpecGate* const spec_gate = (cfg.use_spec_gate && sink != nullptr) ? sink->gate() : nullptr;

    const VerifyMode init_mode = vm.mode(sampling, has_modifiers, drafter, pos, 0);
    const VerifyCaps caps = init_mode.caps;
    const bool greedy_det = (sp.temperature <= 0.0f);
    const bool supports_tree =
        drafter.supports_tree_mode() &&
        (has_cap(caps, VerifyCaps::tree_greedy) || has_cap(caps, VerifyCaps::tree_topk) ||
         has_cap(caps, VerifyCaps::tree_dense));
    const int full_tree_nodes = cfg.max_tree_nodes > 0 ? cfg.max_tree_nodes : cfg.max_decode_m;
    const int evict_tree_nodes = cfg.evict_tree_nodes;
    const float tree_temp = greedy_det ? cfg.tree_temp_greedy : cfg.tree_temp_sampled;

    const TreeModeScope tree_scope{drafter};
    MtpDrafter* const mtp_drafter = [&]() noexcept -> MtpDrafter* {
        if (auto* m = dynamic_cast<MtpDrafter*>(&drafter)) return m;
        if (auto* h = dynamic_cast<SuffixHybridDrafter*>(&drafter)) {
            return dynamic_cast<MtpDrafter*>(&h->inner());
        }
        return nullptr;
    }();
    struct ChainCostScope {
        MtpDrafter* mtp = nullptr;
        ChainCostScope(MtpDrafter* d, const DraftCostModel* cost, bool det) noexcept : mtp(d) {
            if (mtp != nullptr) mtp->set_chain_cost_model(cost, det);
        }
        ~ChainCostScope() noexcept {
            if (mtp != nullptr) mtp->set_chain_cost_model(nullptr, true);
        }
    } chain_cost_scope{mtp_drafter, cost_model, greedy_det};
    bool tree_mode_enabled = false;
    auto sync_tree_mode = [&](int next_pos) {
        bool want = supports_tree && !(constraint != nullptr && constraint->is_active());
        if (want) {
            want = vm.mode(sampling, has_modifiers, drafter, next_pos, 0).allow_branching_tree;
        }
        if (want == tree_mode_enabled) return;
        drafter.set_tree_config(spec::TreeConfig{
            .enabled = want,
            .target_nodes = want ? full_tree_nodes : 0,
            .evict_nodes = want ? evict_tree_nodes : 0,
            .temp = want ? tree_temp : 0.0f,
            .depth_decay = cfg.tree_depth_decay,
            .max_width = cfg.tree_max_width,
        });
        tree_mode_enabled = want;
    };

    sync_tree_mode(pos);
    drafter.set_sampling(sp.top_k, sp.top_p);
    spec::Proposal prop =
        drafter.propose(anchor, pos, sp.temperature, next_draft_seed(), cfg.stream);
    bool tree_meta_queued = false;
    auto queue_proposal_sidecars = [&](const spec::Proposal& p) {
        tree_meta_queued = false;
        if (supports_tree && p.tree_meta_dev != nullptr) {
            io.queue_tree_meta(p, cfg.stream);
            tree_meta_queued = true;
        }
    };
    queue_proposal_sidecars(prop);

    TreeMetaEma tree_meta{};
    int high_accept_streak = 0;
    int cold_offloaded_spec_skips = cfg.has_offloaded_experts ? 4 : 0;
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

        if (!forced_mode && constraint != nullptr && !constraint->pending_forced_tokens().empty()) {
            const std::span<const int32_t> forced_view = constraint->pending_forced_tokens();
            const int raw_pending = static_cast<int>(forced_view.size());
            const int take = std::min({raw_pending, rem_gen, rem_ctx});
            if (take > 0) {
                int emit_force = 0;
                bool force_hit_stop = false;
                for (int i = 0; i < take; ++i) {
                    ++emit_force;
                    if (is_stop_token(forced_view[static_cast<std::size_t>(i)], stop_ids)) {
                        force_hit_stop = true;
                        break;
                    }
                }
                const bool sample_post =
                    !force_hit_stop && emit_force == raw_pending && rem_gen > emit_force &&
                    rem_ctx > emit_force && !cancel.is_requested() && cfg.sampler != nullptr;
                const int round_budget = sample_post ? (emit_force + 1) : emit_force;
                if (sink != nullptr && !sink->before_round(round_pos, round_budget)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                const PendingForcedStep pf =
                    take_pending_forced_tokens(constraint, anchor, rem_gen, rem_ctx, stop_ids);
                if (!pf.emitted.empty()) {
                    const int n_f = static_cast<int>(pf.emitted.size());
                    std::vector<int32_t> prefill_tokens;
                    if (sample_post) {
                        prefill_tokens.reserve(static_cast<std::size_t>(n_f + 1));
                        prefill_tokens.push_back(anchor);
                        prefill_tokens.insert(prefill_tokens.end(), pf.emitted.begin(),
                                              pf.emitted.end());
                    }
                    const std::span<const int32_t> feed_span =
                        sample_post ? std::span<const int32_t>(prefill_tokens)
                                    : std::span<const int32_t>(pf.feed);
                    const float* prefill_last_logits_dev = nullptr;
                    if (!vm.prefill_forced(feed_span, round_pos, cfg.has_taps, cancel, drafter,
                                           sample_post ? &prefill_last_logits_dev : nullptr)) {
                        stats.drafter_synced = false;
                        stats.finish = FinishReason::cancelled;
                        break;
                    }
                    commit_slot0_modifiers(cfg, pf.emitted);
                    std::vector<int32_t> emitted_forced = pf.emitted;
                    bool hit_stop = pf.hit_stop;
                    int n_emitted = n_f;
                    if (sample_post) {
                        SEPPIA_CHECK(prefill_last_logits_dev != nullptr,
                                     "spec::run_verify: prefill returned null logits for sample_post");
                        const int32_t post_tok = sample_single_slot0(
                            cfg, prefill_last_logits_dev, sp, rng, constraint, has_modifiers);
                        validate_sampled_token(post_tok, cfg.vocab_size);
                        constraint->accept(post_tok);
                        constraint->commit();
                        emitted_forced.push_back(post_tok);
                        hit_stop = is_stop_token(post_tok, stop_ids);
                        n_emitted = n_f + 1;
                    }
                    vm.sync_pending_draft_prompt();
                    pos = round_pos + n_emitted;
                    update_slot0_positions(cfg, pos);
                    anchor = emitted_forced.back();
                    stats.generated_tokens += n_emitted;
                    ++stats.rounds;
                    const bool hit_len = stats.generated_tokens >= max_new_tokens;
                    const bool hit_ctx = pos >= query_max_ctx(vm, cfg);
                    const bool pre_cancel = cancel.is_requested();
                    if (pre_cancel || hit_stop || hit_len || hit_ctx) {
                        const bool hit_cancel =
                            pre_cancel || (on_tokens && !on_tokens(emitted_forced));
                        stats.drafter_synced = !hit_cancel;
                        stats.finish =
                            finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
                        break;
                    }
                    sync_tree_mode(pos);
                    prop = drafter.propose(anchor, pos, sp.temperature, next_draft_seed(),
                                           cfg.stream);
                    queue_proposal_sidecars(prop);
                    high_accept_streak = 0;
                    if ((on_tokens && !on_tokens(emitted_forced)) ||
                        (sink != nullptr && !sink->after_round(pos, emitted_forced))) {
                        stats.drafter_synced = false;
                        stats.finish = FinishReason::cancelled;
                        break;
                    }
                    continue;
                }
            }
        }

        if (sink != nullptr && !sink->before_round(round_pos, max_before_round_tokens)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }

        const int post_hook_rem_ctx = query_max_ctx(vm, cfg) - round_pos;
        if (post_hook_rem_ctx <= 0) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int budget_nodes = drafter.max_verify_nodes();
        constexpr int k_cascade_bucket = DraftCostModel::k_cascade_bucket_rows;
        const int cascade_cap =
            (budget_nodes > cfg.max_decode_m) ? std::min(budget_nodes, k_cascade_bucket) : 0;
        const SoloConstraintGate pre_gate = eval_solo_constraint_gate(
            constraint, rem_gen, full_tree_nodes, k_min_wide_draft_tokens, k_cascade_bucket);
        const bool constrain_round = pre_gate.constrain_round;
        const bool gate_spec =
            !cfg.use_spec_gate || (spec_gate == nullptr) || spec_gate->should_speculate();

        int wide_k = 0;
        int wide_proposed = 0;
        const int max_wide_rows = cfg.max_wide_rows;
        const bool can_wide =
            gate_spec && !forced_mode && has_cap(caps, VerifyCaps::wide_linear_verify) &&
            pre_gate.allow_wide && cfg.seal_wide_ready && max_wide_rows > cfg.max_decode_m;
        if (can_wide) {
            const WideVerifyConfig wide_cfg{
                .max_decode_m = cfg.max_decode_m,
                .min_wide_draft_tokens = k_min_wide_draft_tokens,
                .max_wide_draft_tokens = std::min(max_wide_rows - 1, k_max_spec_step_rows - 1),
                .allow_sampled = has_cap(caps, VerifyCaps::wide_sampled),
            };
            wide_k = wide_cfg.plan(drafter, draft_host, max_wide_rows, post_hook_rem_ctx,
                                   pre_gate.rem_spec, sp.temperature, constraint);
            if (wide_k >= k_min_wide_draft_tokens) {
                const int prepared_rows =
                    vm.mode(sampling, has_modifiers, drafter, round_pos, wide_k + 1)
                        .prepared_wide_rows;
                if (prepared_rows >= 0) {
                    if (prepared_rows > cfg.max_decode_m) {
                        wide_k = wide_cfg.bucket_draft_tokens(std::min(wide_k, prepared_rows - 1));
                    } else {
                        wide_k = 0;
                    }
                }
            }
        }
        const bool is_wide = (wide_k >= k_min_wide_draft_tokens);
        if (is_wide) wide_proposed = wide_k;

        bool is_tree = gate_spec && !forced_mode && !is_wide && !constrain_round && supports_tree &&
                       prop.tree_spec_dev != nullptr && post_hook_rem_ctx >= full_tree_nodes &&
                       (pre_gate.rem_force < 0 || pre_gate.rem_force >= 2);
        int tree_m = full_tree_nodes;
        if (is_tree && prop.tree_spec_evict_dev != nullptr && evict_tree_nodes > 0 &&
            tree_meta.has_meta && cost_model != nullptr) {
            tree_m = cost_model->pick_solo_tree_rows(tree_meta.ema_exp_5, tree_meta.ema_exp_8,
                                                     greedy_det);
        }

        bool is_cascade = false;
        int cascade_k = 0;
        const bool want_cascade_probe =
            is_tree && has_cap(caps, VerifyCaps::cascade_two_pass) && cascade_cap >= 12 &&
            pre_gate.allow_cascade && cfg.seal_wide_ready && max_wide_rows >= cascade_cap &&
            post_hook_rem_ctx >= cascade_cap && prop.tree_meta_dev != nullptr &&
            cost_model != nullptr && high_accept_streak >= 2 && tree_meta.has_meta &&
            tree_meta.last.deep_prob >= 0.45f &&
            cost_model->should_try_solo_cascade(tree_meta.ema_depth7, tree_meta.ema_exp_8,
                                                greedy_det);
        if (want_cascade_probe) {
            spec::TreeDraftMeta fresh{};
            if (io.sync_and_read_tree_meta(fresh, cfg.stream)) {
                tree_meta_queued = false;
                tree_meta.harvest(fresh);
            }
            const spec::TreeDraftMeta& meta = tree_meta.last;
            const float meta_full = TreeMetaEma::meta_full_exp(meta);
            const int pass1_depth = meta.spine_len - 1;
            if (meta.spine_len >= 6 && meta.spine_len <= cfg.max_decode_m &&
                cost_model->should_try_solo_cascade(meta.deep_prob, meta_full, greedy_det)) {
                std::array<int32_t, 16> pass2_toks{};
                std::array<float, 16> pass2_confs{};
                const int pass2_cap =
                    std::min<int>(static_cast<int>(pass2_toks.size()), cfg.max_decode_m);
                const int k2 = drafter.cascade_draft_tokens(
                    meta.spine_tokens[pass1_depth], round_pos, pass1_depth, sp.temperature,
                    next_draft_seed(),
                    std::span<int32_t>(pass2_toks.data(), static_cast<std::size_t>(pass2_cap)),
                    std::span<float>(pass2_confs.data(), static_cast<std::size_t>(pass2_cap)),
                    cfg.stream);
                const int max_k2 = std::min({k2, cascade_cap - meta.spine_len,
                                             post_hook_rem_ctx - meta.spine_len,
                                             pre_gate.rem_spec - meta.spine_len});
                const int total_draft_k = pass1_depth + max_k2;
                if (max_k2 >= 2 && total_draft_k >= cfg.max_decode_m) {
                    float cum_p2 = 1.0f;
                    float sum_p2 = 0.0f;
                    for (int i = 0; i < max_k2; ++i) {
                        cum_p2 *= k_cascade_pass2_discount *
                                  std::clamp(pass2_confs[static_cast<std::size_t>(i)], 0.0f, 1.0f);
                        sum_p2 += cum_p2;
                    }
                    const float base_spine_e = meta.exp_spine > 0.0f ? meta.exp_spine : meta_full;
                    const float exp_cascade = base_spine_e + meta.deep_prob * sum_p2;
                    if (cost_model->should_commit_solo_cascade(meta_full, exp_cascade,
                                                               k_cascade_bucket, greedy_det)) {
                        is_tree = false;
                        is_cascade = true;
                        cascade_k = total_draft_k;
                        for (int i = 0; i < pass1_depth; ++i) {
                            draft_host[static_cast<std::size_t>(i)] =
                                meta.spine_tokens[static_cast<std::size_t>(i + 1)];
                        }
                        for (int i = 0; i < max_k2; ++i) {
                            draft_host[static_cast<std::size_t>(pass1_depth + i)] =
                                pass2_toks[static_cast<std::size_t>(i)];
                        }
                    }
                }
            }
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
            gate_spec && !is_wide && !is_cascade && !is_tree && !constrain_round && !forced_mode &&
            has_cap(caps, VerifyCaps::device_overlap) && constraint == nullptr &&
            prop.host_count < 0 && post_hook_rem_ctx >= cfg.max_decode_m &&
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

        const auto round_t0 = clock_now();
        const float* const m1_logits =
            (!is_tree && !is_wide && !is_cascade && !use_device_overlap && k_draft == 0 &&
             cfg.use_decode_logits_for_m1)
                ? vm.decode_logits(anchor, round_pos)
                : nullptr;
        if (m1_logits != nullptr) {
            const float* logits = m1_logits;
            int32_t single_tok = 0;
            if (forced_mode) {
                single_tok = sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
            } else {
                single_tok = sample_single_slot0(cfg, logits, sp, rng, constraint, has_modifiers);
            }
            validate_sampled_token(single_tok, cfg.vocab_size);
            if (constraint != nullptr) {
                constraint->accept(single_tok);
                constraint->commit();
            }
            if (forced_mode) {
                commit_slot0_modifiers(cfg, std::span<const int32_t>(&single_tok, 1));
            }
            const int32_t prev_anchor = anchor;
            const uint16_t* const taps = cfg.taps_dev;
            if (round_pos > 0) {
                drafter.commit_pending_kv(prev_anchor, round_pos - 1, cfg.stream);
            }
            drafter.finish_round({}, nullptr, taps, round_pos + 1, cfg.stream);

            const auto round_t1 = clock_now();
            const double raw_ms =
                std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
            const double plain_ms = raw_ms >= k_min_gate_timing_ms ? raw_ms : 0.0;
            if (plain_ms > 0.0 && cost_model != nullptr) cost_model->observe_cost(1, plain_ms);
            if (spec_gate != nullptr) spec_gate->observe_plain_round(1, plain_ms);

            pos = round_pos + 1;
            update_slot0_positions(cfg, pos);
            ++stats.generated_tokens;
            ++stats.plain_rounds;

            const std::array<int32_t, 1> verified{single_tok};
            const bool hit_stop = is_stop_token(single_tok, stop_ids);
            const bool forced_done =
                forced_mode &&
                static_cast<std::size_t>(stats.generated_tokens) >= sampling.forced.size();
            const bool hit_len = stats.generated_tokens >= max_new_tokens || forced_done;
            const bool hit_ctx = pos >= query_max_ctx(vm, cfg);
            const bool pre_cancel = cancel.is_requested();
            if (pre_cancel || hit_stop || hit_len || hit_ctx) {
                const bool hit_cancel = pre_cancel || (on_tokens && !on_tokens(verified));
                stats.drafter_synced = !hit_cancel;
                stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
                break;
            }
            anchor = single_tok;
            sync_tree_mode(pos);
            const bool next_gate_spec =
                !cfg.use_spec_gate || (spec_gate == nullptr) || spec_gate->should_speculate();
            if (next_gate_spec) {
                prop = drafter.propose(single_tok, round_pos + 1, sp.temperature, next_draft_seed(),
                                       cfg.stream);
                queue_proposal_sidecars(prop);
            } else {
                drafter.observe_slot(0, round_pos + 1, verified, nullptr, cfg.stream);
                prop = {};
                tree_meta_queued = false;
            }
            high_accept_streak = 0;
            if ((on_tokens && !on_tokens(verified)) ||
                (sink != nullptr && !sink->after_round(pos, verified))) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                break;
            }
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
        req.dev_draft_tokens = prop.tokens_dev;
        req.tree_spec_dev = is_tree ? ((tree_m == evict_tree_nodes &&
                                        prop.tree_spec_evict_dev != nullptr)
                                           ? prop.tree_spec_evict_dev
                                           : prop.tree_spec_dev)
                                    : nullptr;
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
        req.is_device_handoff = use_device_handoff;
        req.is_device_overlap = use_device_overlap;
        req.record_taps = cfg.has_taps;
        req.allow_bg_ctx_proj = cfg.has_taps;
        req.snap_mega_rollback = snap_mega_rollback;
        req.constrain_round = constrain_round;
        req.has_modifiers = has_modifiers;
        req.head_path =
            is_tree ? pick_tree_head_path(caps, sp.temperature) : nn::HeadSamplePath::dense_logits;
        req.sampling = sp;
        req.rng = rng;
        req.constraint = constraint;
        req.forced_tokens = sampling.forced;

        const auto verify_t0 = clock_now();
        const VerifyStepOutcome out = vm.verify_step(req, drafter);
        const auto verify_t1 = clock_now();

        if (out.tree_meta_ready) {
            tree_meta_queued = false;
            tree_meta.harvest(out.tree_meta);
        } else if (tree_meta_queued) {
            spec::TreeDraftMeta fresh{};
            if (io.sync_and_read_tree_meta(fresh, cfg.stream, out.stream_synced)) {
                tree_meta.harvest(fresh);
            }
            tree_meta_queued = false;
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
        const StateCommit sc{
            .round_pos = round_pos,
            .verified_rows = verified_rows,
            .raw_accepted_rows = raw_acc_rows,
            .keep_rows = keep_rows,
            .keep_emitted = kept,
            .path = commit_path,
            .is_terminal = will_terminate,
            .record_taps = req.record_taps,
            .truncated = truncated,
            .used_device_overlap = out.used_device_overlap,
            .tree_commit = sc_commit,
            .batch_tokens =
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(keep_rows)),
            .committed_tokens =
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_rows)),
        };
        vm.commit_or_rollback(sc);

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(kept));
        if (kept > 0) commit_slot0_modifiers(cfg, emit_span);

        if (cfg.spill_moe != nullptr) {
            cfg.spill_moe->settle_accepted(raw_acc_rows);
            if (cfg.pending_spill_settle_rows != nullptr) *cfg.pending_spill_settle_rows = 0;
            const float miss_ema = cfg.spill_moe->stats().miss_frac_ema;
            if (cost_model != nullptr) cost_model->observe_spill_miss_rate(miss_ema);
            if (spec_gate != nullptr) spec_gate->observe_spill_miss_rate(miss_ema);
        }

        const double raw_round_ms =
            std::chrono::duration<double, std::milli>(verify_t1 - round_t0).count();
        const double raw_verify_ms =
            std::chrono::duration<double, std::milli>(verify_t1 - verify_t0).count();
        const double round_ms =
            (!out.was_graph_capture && raw_round_ms >= k_min_gate_timing_ms) ? raw_round_ms : 0.0;
        const double verify_ms =
            (!out.was_graph_capture && raw_verify_ms >= k_min_gate_timing_ms) ? raw_verify_ms : 0.0;
        if (verify_ms > 0.0 && cost_model != nullptr) {
            cost_model->observe_cost(exec_rows, verify_ms);
        }
        const int round_draft_tokens = std::max(0, verified_rows - 1);
        const uint16_t* const taps = out.taps_dev != nullptr ? out.taps_dev : cfg.taps_dev;
        if (round_draft_tokens == 0 && round_pos > 0) {
            drafter.commit_pending_kv(batch_tokens[0], round_pos - 1, cfg.stream);
        }
        if (spec_gate != nullptr) {
            if (round_draft_tokens > 0) {
                double gate_round_ms = round_ms;
                if (cold_offloaded_spec_skips > 0) {
                    --cold_offloaded_spec_skips;
                    gate_round_ms = 0.0;
                }
                spec_gate->observe_spec_round(round_draft_tokens, accepted, gate_round_ms);
            } else if (!(out.was_graph_capture && spec_gate->is_probing_plain())) {
                spec_gate->observe_plain_round(keep_rows, round_ms);
            }
        }
        if (is_wide) drafter.on_wide_round(wide_proposed, accepted);
        if (mtp_drafter != nullptr && cost_model != nullptr && !is_wide && !is_tree &&
            round_draft_tokens > 0) {
            const std::span<const float> step_probs = mtp_drafter->last_step_probs();
            if (!step_probs.empty()) {
                const int chain_acc = std::min(accepted, static_cast<int>(step_probs.size()));
                cost_model->observe_chain(step_probs, chain_acc,
                                          mtp_drafter->last_draft_step_ms());
            }
        }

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

        const bool pre_cancel = cancel.is_requested();

        if (pre_cancel || will_terminate) {
            if (!out.used_device_overlap) {
                const int fin_acc = std::max(0, keep_rows - 1);
                drafter.finish_round(
                    std::span<const int32_t>(committed.data(), static_cast<std::size_t>(fin_acc)),
                    nullptr, taps, round_pos + 1, cfg.stream);
            }
            const bool hit_cancel = pre_cancel || (on_tokens && !on_tokens(emit_span));
            const bool hit_len = stats.generated_tokens >= max_new_tokens || forced_done;
            const bool hit_ctx = pos >= query_max_ctx(vm, cfg);
            stats.drafter_synced = !hit_cancel;
            stats.finish = finish_reason_of(hit_cancel, rc.hit_stop, hit_len, hit_ctx);
            break;
        }

        anchor = committed[static_cast<std::size_t>(keep_rows - 1)];
        sync_tree_mode(pos);
        const bool next_gate_spec =
            !cfg.use_spec_gate || (spec_gate == nullptr) || spec_gate->should_speculate();
        if (out.used_device_overlap) {
            prop = out.overlapped_prop;
            queue_proposal_sidecars(prop);
        } else if (!next_gate_spec) {
            const int fin_acc = std::max(0, keep_rows - 1);
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(fin_acc)),
                nullptr, taps, round_pos + 1, cfg.stream);
            drafter.observe_slot(0, round_pos + keep_rows,
                                 std::span<const int32_t>(&anchor, 1), nullptr, cfg.stream);
            prop = {};
            tree_meta_queued = false;
        } else {
            prop = drafter.advance(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_rows)),
                nullptr, taps, round_pos + 1, sp.temperature, next_draft_seed(), cfg.stream);
            queue_proposal_sidecars(prop);
        }

        if ((on_tokens && !on_tokens(emit_span)) ||
            (sink != nullptr && !sink->after_round(pos, emit_span))) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    return stats;
}

int32_t sample_slot0_single(nn::SlotSampler& sampler, int vocab_size, int64_t logits_stride_elems,
                            const float* logits_dev, const kernels::head::SamplingParams& sp,
                            kernels::head::SamplerRng& rng, TokenConstraint* constraint,
                            bool has_modifiers, Stream stream) {
    std::vector<uint32_t> mask_words;
    const uint32_t* mask_ptr = nullptr;
    int stride_words = 0;
    if (constraint != nullptr && constraint->is_active()) {
        stride_words = sampler.bitmask_stride_words();
        mask_words.assign(static_cast<std::size_t>(stride_words), 0u);
        if (nn::fill_constrained_bitmasks(constraint, {}, mask_words.data(),
                                          sampler.bitmask_words(), stride_words)) {
            mask_ptr = mask_words.data();
        }
    }
    nn::SlotSampling ss{};
    ss.params = sp;
    ss.rng_seed = rng.seed;
    ss.rng_counter = rng.counter;
    ss.has_bitmask = (mask_ptr != nullptr);
    ss.has_modifiers = has_modifiers;
    const int64_t stride =
        logits_stride_elems > 0 ? logits_stride_elems : static_cast<int64_t>(vocab_size);
    const nn::SlotSample sr =
        sampler.sample_single_logits(0, logits_dev, stride, ss, mask_ptr, stride_words, stream);
    if (sp.temperature > 0.0f) rng.counter += 1ULL;
    if (sr.error != nn::SlotError::none) throw std::runtime_error("invalid_logits");
    return sr.token_id;
}

void commit_gqa_solo(const GqaCommitTarget& tgt, int64_t pos0, const int64_t* pos_dev,
                     int keep_rows, bool compact_tree, bool seal_step,
                     const kernels::TreeCommit* tc_dev, const int32_t* bt_dev, int max_pages,
                     Stream stream) {
    if (tgt.num_full_layers <= 0) return;
    SEPPIA_CHECK(tgt.num_full_layers <= kv::k_max_full_visits,
                 "spec::commit_gqa_solo: num_full_layers exceeds k_max_full_visits");
    const int n = tgt.num_full_layers;
    if (compact_tree && tc_dev != nullptr) {
        kernels::attn::GqaCompactKv ck{};
        ck.format = tgt.format;
        ck.pos0 = pos0;
        ck.pos_dev = pos_dev;
        ck.layers = n;
        ck.block_table = bt_dev;
        ck.max_pages = max_pages;
        ck.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ck.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ck.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ck.aux_cache);
        if (tgt.kv_k_sink != nullptr) std::copy_n(tgt.kv_k_sink, n, ck.k_sink);
        if (tgt.kv_v_sink != nullptr) std::copy_n(tgt.kv_v_sink, n, ck.v_sink);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ck.k_win);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ck.v_win);
        kernels::attn::gqa_compact_kv(ck, tc_dev, stream);
    }
    if ((seal_step || compact_tree) && kv::is_sealed(tgt.format) && keep_rows > 0) {
        kernels::attn::GqaSealStep ss{};
        ss.format = tgt.format;
        ss.pos = pos_dev;
        ss.m = keep_rows;
        ss.layers = n;
        ss.block_table = bt_dev;
        ss.max_pages = max_pages;
        ss.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ss.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ss.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ss.aux_cache);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ss.k_win);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ss.v_win);
        kernels::attn::gqa_seal_step(ss, stream);
    }
}

void commit_gqa_batch(const GqaCommitTarget& tgt, const kernels::SlotInput* slots_dev,
                      const int32_t* accepted_dev, const kernels::SlotTreeCommit* commits_dev,
                      int bucket_slots, bool use_batch_tree, const int32_t* bt_dev, int max_pages,
                      Stream stream) {
    if (tgt.num_full_layers <= 0 || bucket_slots <= 0) return;
    SEPPIA_CHECK(tgt.num_full_layers <= kv::k_max_full_visits,
                 "spec::commit_gqa_batch: num_full_layers exceeds k_max_full_visits");
    const int n = tgt.num_full_layers;
    if (use_batch_tree && !kv::is_sealed(tgt.format) && commits_dev != nullptr) {
        kernels::attn::GqaCompactKvSlots ck{};
        ck.format = tgt.format;
        ck.layers = n;
        ck.slots_dev = slots_dev;
        ck.slot_commits_dev = commits_dev;
        ck.bucket_slots = bucket_slots;
        ck.block_tables = bt_dev;
        ck.max_pages_per_slot = max_pages;
        ck.k_page_stride_bytes = tgt.k_page_stride_bytes;
        ck.v_page_stride_bytes = tgt.v_page_stride_bytes;
        ck.aux_page_stride_bytes = tgt.aux_page_stride_bytes;
        ck.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ck.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ck.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ck.aux_cache);
        kernels::attn::gqa_compact_kv_slots(ck, stream);
    }
    if (kv::is_sealed(tgt.format) && accepted_dev != nullptr) {
        kernels::attn::GqaSealStepSlots ss{};
        ss.format = tgt.format;
        ss.layers = n;
        ss.slots_dev = slots_dev;
        ss.slot_accepted_dev = accepted_dev;
        ss.bucket_slots = bucket_slots;
        ss.block_tables = bt_dev;
        ss.max_pages_per_slot = max_pages;
        ss.k_page_stride_bytes = tgt.k_page_stride_bytes;
        ss.v_page_stride_bytes = tgt.v_page_stride_bytes;
        ss.aux_page_stride_bytes = tgt.aux_page_stride_bytes;
        ss.win_slot_stride_bytes = tgt.win_slot_stride_bytes;
        ss.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ss.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ss.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ss.aux_cache);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ss.k_win_base);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ss.v_win_base);
        kernels::attn::gqa_seal_step_slots(ss, stream);

        if (tgt.seal_kv_stash != nullptr) {
            kernels::attn::GqaSealCommitSlots sc{};
            sc.layers = n;
            sc.slots_dev = slots_dev;
            sc.slot_accepted_dev = accepted_dev;
            sc.slot_commits_dev = use_batch_tree ? commits_dev : nullptr;
            sc.bucket_slots = bucket_slots;
            sc.sink_slot_stride_bytes = tgt.sink_slot_stride_bytes;
            sc.win_slot_stride_bytes = tgt.win_slot_stride_bytes;
            sc.shape = tgt.shape;
            std::copy_n(tgt.seal_kv_stash, n, sc.seal_kv_stash);
            if (tgt.kv_k_sink != nullptr) std::copy_n(tgt.kv_k_sink, n, sc.k_sink_base);
            if (tgt.kv_v_sink != nullptr) std::copy_n(tgt.kv_v_sink, n, sc.v_sink_base);
            if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, sc.k_win_base);
            if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, sc.v_win_base);
            kernels::attn::gqa_seal_commit_slots(sc, stream);
        }
    }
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

void stage_batch_step_inputs(const BatchStepPlan& plan, const BatchStepStage& stage) {
    auto s = static_cast<cudaStream_t>(stage.stream);
    const bool upload_trees = fill_batch_step_host_inputs(
        plan, stage.host_tokens_pinned, stage.host_trees_pinned, stage.max_tree_nodes);
    if (stage.host_tokens_pinned != nullptr && stage.dev_tokens != nullptr && plan.exec_rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(stage.dev_tokens, stage.host_tokens_pinned,
                                   static_cast<std::size_t>(plan.exec_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
    }
    if (upload_trees && stage.host_trees_pinned != nullptr && stage.dev_trees != nullptr &&
        plan.capture_slots > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            stage.dev_trees, stage.host_trees_pinned,
            static_cast<std::size_t>(plan.capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, s));
    }
}

void emit_batch_step_patch(const BatchStepPlan& plan, const BatchStepStage& stage) {
    SEPPIA_CHECK(stage.sampler != nullptr, "spec::emit_batch_step_patch: missing sampler");
    auto s = static_cast<cudaStream_t>(stage.stream);
    if (plan.use_device_trees && stage.dev_tokens != nullptr && stage.dev_trees != nullptr &&
        stage.dev_src_trees_ptr != nullptr && stage.dev_src_slot_idx != nullptr) {
        kernels::control::patch_batch_tree_specs(
            stage.dev_tokens, stage.dev_trees, stage.sampler->slot_inputs_dev(), plan.capture_slots,
            stage.dev_src_trees_ptr, stage.dev_src_slot_idx, plan.exec_rows, s);
    } else if (plan.use_device_drafts && stage.dev_tokens != nullptr &&
               stage.dev_src_tokens_ptr != nullptr && stage.dev_src_stride != nullptr &&
               stage.dev_src_slot_idx != nullptr) {
        kernels::control::patch_batch_draft_tokens(
            stage.dev_tokens, stage.sampler->draft_token_ids_dev_mut(),
            stage.sampler->slot_inputs_dev(), plan.capture_slots, stage.dev_src_tokens_ptr,
            stage.dev_src_stride, stage.dev_src_slot_idx, plan.exec_rows, s);
    }
}

nn::BatchOut finalize_batch_step(const BatchStepPlan& plan, nn::SlotSampler& sampler,
                                 nn::HeadSamplePath head_path, const int32_t* argmax_dev,
                                 const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                                 float* logits_dev, int64_t logits_stride_elems, bool has_modifiers,
                                 const kernels::TreeSpec* slot_trees_dev, Stream stream) {
    const kernels::TreeSpec* const trees = plan.use_batch_tree ? slot_trees_dev : nullptr;
    switch (head_path) {
        case nn::HeadSamplePath::pruned_argmax:
            sampler.emit_sample_argmax(argmax_dev, plan.effective_req, stream, trees);
            return sampler.download_and_commit(plan.effective_req, stream);
        case nn::HeadSamplePath::pruned_topk:
        case nn::HeadSamplePath::s8tc_q6k_topk:
        case nn::HeadSamplePath::exl3_gemv_topk:
        case nn::HeadSamplePath::gemv_topk:
            sampler.emit_sample_topk(topk_ids_dev, topk_vals_dev, top_k, plan.effective_req, stream,
                                     trees);
            return sampler.download_and_commit(plan.effective_req, stream);
        case nn::HeadSamplePath::dense_logits:
            sampler.emit_apply_and_sample(logits_dev, logits_stride_elems, plan.effective_req,
                                          stream, has_modifiers, trees);
            return sampler.download_and_commit(plan.effective_req, stream, logits_dev,
                                               logits_stride_elems);
    }
    SEPPIA_CHECK(false, "spec::finalize_batch_step: unhandled HeadSamplePath");
    return {};
}

namespace {

class SuffixDrafter final : public spec::Drafter {
  public:
    SuffixDrafter(const spec::Settings& settings, int max_ctx_tokens, Stream stream,
                  int vocab_size)
        : max_tokens_(std::clamp(settings.max_tokens, 1, k_suffix_max_tokens)),
          wide_max_tokens_(wide_max_tokens(settings.max_tokens_explicit, settings.max_tokens)),
          slot_pool_(k_suffix_placeholder_sentinel,
                     std::max(max_ctx_tokens, k_suffix_min_hist_tokens)),
          buf_dev_(static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t)),
          activity_done_(cuda::Event::create(cudaEventDisableTiming)) {
        if (vocab_size > 0) slot_pool_.slot(0).set_vocab_size(vocab_size);
        if (settings.suffix_corpus_path.has_value()) {
            slot_pool_.slot(0).load_corpus(*settings.suffix_corpus_path, vocab_size);
        }
        stage_ring_ = cuda::PinnedRing<int32_t>::create(
            2, static_cast<std::size_t>(max_tokens_ + 1), -1, cuda::PinMode::allow_unpinned, 0,
            "suffix_pageable_stage");
        if (!stage_ring_.is_pinned()) {
            perf::state().note("suffix_pageable_stage",
                               "host RAM tight; suffix staging fell back to pageable RAM");
        }
        buf_dev_.zero_async(stream);
        activity_done_.record(stream);
        activity_armed_ = true;

        uint64_t fp = math::fnv1a64("seppia.draft.suffix.v1");
        fp = math::hash_combine(fp, static_cast<uint64_t>(spec::Kind::suffix));
        fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
        fp = math::hash_combine(fp, slot_pool_.slot(0).corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    ~SuffixDrafter() noexcept override {
        stage_ring_.reset();
        if (activity_armed_ && activity_done_) cuda::drain_teardown(activity_done_);
    }

    spec::Kind kind() const noexcept override { return spec::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    spec::Proposal proposal_buffers() const noexcept override { return make_proposal(-1); }

    spec::SlotCaps slot_caps() const noexcept override {
        const int suffix_max = slot_pool_.multi_slot_initialized() ? slot_pool_.slot_count()
                                                                   : nn::k_max_active_slots;
        return spec::SlotCaps{0, suffix_max, 0};
    }

    void init_slots(int /*neural_slots*/, int suffix_slots, Stream /*stream*/) override {
        (void)slot_pool_.init(suffix_slots);
    }

    void reset_slot(int32_t slot_id, Stream /*stream*/) override {
        if (slot_id == 0) aimd_.reset();
        slot_pool_.reset_slot(slot_id);
    }

    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream /*stream*/) override {
        if (slot_id == 0) aimd_.reset();
        slot_pool_.retain_slot_prefix(slot_id, prefix_tokens);
    }

    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t* /*taps_bf16_dev*/, Stream /*stream*/) override {
        if (!tokens.empty()) slot_pool_.observe_slot(slot_id, start_pos, tokens);
    }

    void propose_slots(spec::Source source, std::span<const spec::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream /*stream*/) override {
        if (source != spec::Source::suffix) {
            for (int32_t& c : out_counts) c = 0;
            return;
        }
        slot_pool_.propose_slots(slots, out_tokens, out_confs, out_counts, slot_stride_tokens);
    }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        return lookup_wide_suffix(slot_pool_.slot(0), aimd_, wide_max_tokens_, out_tokens,
                                  temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        aimd_.on_round(proposed_tokens, accepted_tokens);
    }

    void reset(Stream /*stream*/) override {
        slot_pool_.reset_all();
        aimd_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* /*taps_bf16_dev*/,
                     int start_token_pos, Stream /*stream*/) override {
        slot_pool_.slot(0).append(start_token_pos, tokens);
    }

    spec::Proposal propose(int32_t anchor_token, int token_pos, float /*temperature*/,
                            uint64_t /*seed*/, Stream stream) override {
        const int32_t safe = sanitize_token_id(anchor_token, k_suffix_placeholder_sentinel);
        slot_pool_.slot(0).append(token_pos, std::span<const int32_t>(&safe, 1));
        return match_and_upload(stream);
    }

    spec::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* /*verified_tokens_dev*/,
                            const uint16_t* /*verified_taps_bf16_dev*/, int first_verified_pos,
                            float /*temperature*/, uint64_t /*seed*/, Stream stream) override {
        SEPPIA_CHECK(!verified_tokens.empty(), "spec::SuffixDrafter::advance: empty tokens");
        slot_pool_.slot(0).append(first_verified_pos, verified_tokens);
        return match_and_upload(stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* /*accepted_tokens_dev*/,
                      const uint16_t* /*verified_taps_bf16_dev*/, int first_accepted_pos,
                      Stream /*stream*/) override {
        if (!accepted_tokens.empty()) slot_pool_.slot(0).append(first_accepted_pos, accepted_tokens);
    }

    void save_checkpoint(Stream /*stream*/) override { slot_pool_.slot(0).save_checkpoint(); }

    void restore_checkpoint(Stream /*stream*/) override {
        slot_pool_.slot(0).restore_checkpoint();
        aimd_.reset();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override {
        return slot_pool_.slot(0).tokens();
    }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream /*stream*/) override {
        slot_pool_.slot(0).reset();
        if (!ctx_tokens.empty()) slot_pool_.slot(0).append(0, ctx_tokens);
        slot_pool_.slot(0).save_checkpoint();
        aimd_.reset();
        return true;
    }

  private:
    spec::Proposal make_proposal(int host_count) const noexcept {
        const auto* base = static_cast<const int32_t*>(buf_dev_.data());
        return spec::Proposal{
            .mode = spec::Mode::greedy_only,
            .tokens_dev = base,
            .logits_dev = nullptr,
            .confidences_dev = nullptr,
            .count_dev = base + max_tokens_,
            .logits_stride_elems = 0,
            .max_tokens = max_tokens_,
            .host_count = host_count,
        };
    }

    spec::Proposal match_and_upload(Stream stream) {
        const SuffixMatch m = slot_pool_.slot(0).lookup(max_tokens_);
        const int min_ml = m.from_corpus ? 5 : 3;
        if (m.count <= 0 || m.match_len < min_ml) return make_proposal(0);

        const int w8_ml = m.from_corpus ? 7 : 5;
        const int width_cap = m.match_len >= w8_ml ? max_tokens_ : std::min(max_tokens_, 3);
        const int n = std::min(m.count, width_cap);
        auto slot = stage_ring_.acquire();
        int32_t* stage = slot.data();
        for (int i = 0; i < max_tokens_; ++i) stage[i] = i < n ? m.tokens[i] : 0;
        stage[max_tokens_] = n;
        slot.copy_h2d(buf_dev_.data(), static_cast<std::size_t>(max_tokens_ + 1), stream);
        slot.commit(stream);
        return make_proposal(-1);
    }

    int max_tokens_ = k_suffix_max_tokens;
    int wide_max_tokens_ = k_suffix_wide_max_tokens;
    uint64_t fingerprint_hash_ = 0;
    SuffixSlotPool slot_pool_;
    SuffixAimd aimd_{};
    cuda::DeviceBuffer buf_dev_;
    cuda::PinnedRing<int32_t> stage_ring_;
    cuda::Event activity_done_;
    bool activity_armed_ = false;
};

}  // namespace

std::unique_ptr<spec::Drafter> make_suffix_drafter(const spec::Settings& settings,
                                                    int max_ctx_tokens, Stream stream,
                                                    int vocab_size) {
    return std::make_unique<SuffixDrafter>(settings, max_ctx_tokens, stream, vocab_size);
}

}  // namespace seppia::spec

namespace seppia::spec {

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream) {
    switch (kind) {
        case Kind::none:
            return nullptr;
        case Kind::dspark:
            throw std::invalid_argument(
                "spec::make: family-native drafter must be created via Model::make_native_drafter");
        case Kind::dflash2:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "spec::make: DFlash2 requires shared target weights");
            if (spec::dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return spec::dflash2::make_hybrid_dflash2(
                    settings, facts, use_cuda_graphs, model_path, *shared_weights, max_ctx_tokens,
                    stream);
            }
            return spec::dflash2::make_dflash2(settings, facts, use_cuda_graphs, model_path,
                                               *shared_weights, max_ctx_tokens, stream);
        case Kind::mtp:
            throw std::invalid_argument("spec::make: mtp requires a model with native MTP weights");
        case Kind::suffix: {
            const int vocab_size =
                (shared_weights != nullptr)
                    ? (shared_weights->valid_vocab_size > 0 ? shared_weights->valid_vocab_size
                                                            : shared_weights->embed.rows)
                    : 0;
            return spec::make_suffix_drafter(settings, max_ctx_tokens, stream, vocab_size);
        }
        case Kind::hybrid:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "spec::make: hybrid requires shared target weights");
            if (spec::dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return spec::dflash2::make_hybrid_dflash2(
                    settings, facts, use_cuda_graphs, model_path, *shared_weights, max_ctx_tokens,
                    stream);
            }
            throw std::invalid_argument(
                "spec::make: non-DFlash2 hybrid requires Model::make_native_drafter");
    }
    throw std::invalid_argument("spec::make: unknown drafter kind");
}

}  // namespace seppia::spec
