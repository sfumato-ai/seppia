#include "spec/suffix_hybrid.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/slot_input.h"
#include "spec/dflash2/config.h"

#include <algorithm>
#include <array>

namespace seppia::spec {

SuffixHybridDrafter::SuffixHybridDrafter(std::unique_ptr<spec::Drafter> inner,
                                         std::string_view display_name, std::string_view fp_tag,
                                         const HybridConfig& cfg, const spec::Settings& settings,
                                         int max_ctx_tokens, int32_t placeholder_id)
    : inner_(std::move(inner)),
      display_name_(display_name),
      cfg_(cfg),
      suffix_pool_(placeholder_id, std::max(max_ctx_tokens, k_suffix_min_hist_tokens)),
      placeholder_id_(placeholder_id),
      wide_max_tokens_(wide_max_tokens(settings.max_tokens_explicit, settings.max_tokens)) {
    SEPPIA_CHECK(inner_ != nullptr, "spec::SuffixHybridDrafter: null inner drafter");
    if (settings.suffix_corpus_path.has_value()) {
        solo_suffix().load_corpus(*settings.suffix_corpus_path);
    }
    uint64_t fp = math::fnv1a64(fp_tag);
    fp = math::hash_combine(fp, inner_->fingerprint_hash());
    fp = math::hash_combine(fp, solo_suffix().corpus_fingerprint());
    fingerprint_hash_ = fp;
}

void SuffixHybridDrafter::set_tree_config(const spec::TreeConfig& cfg) noexcept {
    if (cfg_.override_mode == HybridOverride::tree_hint_or_wide &&
        cfg.enabled != tree_mode_enabled_) {
        tree_wide_win_ = 8;
    }
    tree_mode_enabled_ = cfg.enabled;
    inner_->set_tree_config(cfg);
}

int SuffixHybridDrafter::wide_draft_tokens(std::span<int32_t> out_tokens,
                                           float temperature) const noexcept {
    if (cfg_.override_mode == HybridOverride::tree_hint_or_wide && tree_mode_enabled_ &&
        inner_->supports_tree_mode()) {
        const bool allow_fast_jump = (temperature >= 0.0f);
        return dflash2::plan_tree_suffix(solo_suffix(), tree_wide_win_, wide_max_tokens_,
                                         out_tokens, placeholder_id_, cfg_.tree_vocab_size,
                                         allow_fast_jump)
            .wide_tokens;
    }
    return lookup_wide_suffix(solo_suffix(), aimd_, wide_max_tokens_, out_tokens, temperature);
}

void SuffixHybridDrafter::on_wide_round(int proposed_tokens, int accepted_tokens) noexcept {
    if (cfg_.override_mode == HybridOverride::tree_hint_or_wide && tree_mode_enabled_ &&
        inner_->supports_tree_mode()) {
        const int t_round = proposed_tokens + 1;
        const int n_acc = accepted_tokens + 1;
        if (n_acc >= t_round) {
            tree_wide_win_ =
                std::min(k_suffix_wide_max_tokens + 1, std::max(tree_wide_win_, t_round) * 2);
        } else if (n_acc * 2 < t_round) {
            tree_wide_win_ = std::max(8, std::min(tree_wide_win_, t_round) / 2);
        } else {
            tree_wide_win_ = std::max(tree_wide_win_, t_round);
        }
        return;
    }
    aimd_.on_round(proposed_tokens, accepted_tokens);
}

void SuffixHybridDrafter::reset(Stream stream) {
    inner_->reset(stream);
    suffix_pool_.reset_all();
    aimd_.reset();
    tree_wide_win_ = 8;
    last_grafted_ = false;
}

void SuffixHybridDrafter::note_prompt(std::span<const int32_t> tokens,
                                      const uint16_t* taps_bf16_dev, int start_token_pos,
                                      Stream stream) {
    if (!tokens.empty()) solo_suffix().append(start_token_pos, tokens);
    inner_->note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
}

bool SuffixHybridDrafter::is_strong_override(const SuffixMatch& m, bool stochastic) const noexcept {
    if (!stochastic) return m.is_strong();
    return cfg_.allow_stochastic_suffix && m.count >= 2 && m.match_len >= cfg_.min_t1_suffix_len;
}

bool SuffixHybridDrafter::should_bypass_with_suffix(const SuffixMatch& m, double p_neural_ema,
                                                    int neural_kd, double t_suf_ms,
                                                    double t_neural_ms) const noexcept {
    const double p_suf_eff = suffix_effective_prob(m);
    if (p_suf_eff <= 0.0 || !(t_suf_ms > 0.0) || !(t_neural_ms > 0.0)) return false;
    const int suf_kd = std::min(m.count, inner_->max_tokens());
    if (suf_kd <= 0) return false;
    const double suf_rate = geom_emit(p_suf_eff, suf_kd) / t_suf_ms;
    const double neural_rate = geom_emit(p_neural_ema, std::max(0, neural_kd)) / t_neural_ms;
    return suf_rate > neural_rate;
}

std::optional<SuffixMatch> SuffixHybridDrafter::strong_suffix_match(
    float temperature) const noexcept {
    if (temperature > 0.0f) return std::nullopt;
    const SuffixMatch m =
        solo_suffix().lookup(std::min(inner_->max_tokens(), k_suffix_max_tokens));
    if (m.is_strong()) return m;
    return std::nullopt;
}

void SuffixHybridDrafter::maybe_graft(Stream stream) {
    last_grafted_ = false;
    const auto m = strong_suffix_match(last_temperature_);
    if (!m.has_value()) return;
    last_grafted_ = inner_->graft_suffix(
        std::span<const int32_t>(m->tokens, static_cast<std::size_t>(m->count)), m->match_len,
        stream);
}

spec::Proposal SuffixHybridDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                             uint64_t seed, Stream stream) {
    last_temperature_ = temperature;
    const int32_t safe_anchor = sanitize_token_id(anchor_token, placeholder_id_);
    solo_suffix().append(token_pos, std::span<const int32_t>(&safe_anchor, 1));

    if (cfg_.override_mode == HybridOverride::graft_after_neural) {
        spec::Proposal prop = inner_->propose(anchor_token, token_pos, temperature, seed, stream);
        maybe_graft(stream);
        return prop;
    }

    if (cfg_.override_mode == HybridOverride::tree_hint_or_wide) {
        if (tree_mode_enabled_ && inner_->supports_tree_mode()) {
            std::array<int32_t, k_suffix_wide_max_tokens> wide_probe{};
            const dflash2::TreeSuffixPlan plan =
                dflash2::plan_tree_suffix(solo_suffix(), tree_wide_win_, wide_max_tokens_,
                                          wide_probe, placeholder_id_, cfg_.tree_vocab_size);
            if (plan.wide_tokens >= 15) {
                return inner_->override_proposal(
                    std::span<const int32_t>(
                        wide_probe.data(),
                        static_cast<std::size_t>(std::min(plan.wide_tokens, inner_->max_tokens()))),
                    stream);
            }
            tree_wide_win_ = 8;
            inner_->set_suffix_hint(
                plan.hint.match_len,
                std::span<const int32_t>(plan.hint.tokens,
                                         static_cast<std::size_t>(plan.hint.count)));
            return inner_->propose(anchor_token, token_pos, temperature, seed, stream);
        }
        std::array<int32_t, 16> wide_probe{};
        const int wide_k =
            lookup_wide_suffix(solo_suffix(), aimd_, wide_max_tokens_, wide_probe, 0.0f);
        if (wide_k >= 15) {
            return inner_->override_proposal(
                std::span<const int32_t>(
                    wide_probe.data(),
                    static_cast<std::size_t>(std::min(wide_k, inner_->max_tokens()))),
                stream);
        }
    }

    const bool stochastic = temperature > 0.0f;
    const int lookup_cap =
        std::min({cfg_.suffix_max_tokens, inner_->max_tokens(), k_suffix_max_tokens});
    const SuffixMatch m = solo_suffix().lookup(lookup_cap);
    const bool strong = is_strong_override(m, stochastic);
    const bool cost_bypass =
        !strong && cfg_.use_cost_bypass && !stochastic && m.count >= 2 &&
        should_bypass_with_suffix(m, 0.55, inner_->max_tokens(), cfg_.default_suf_ms,
                                  cfg_.default_neural_ms);
    if (strong || cost_bypass) {
        inner_->commit_pending_kv(anchor_token, token_pos - 1, stream);
        const spec::Proposal ov = inner_->override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
        if (ov.tokens_dev != nullptr || ov.host_count > 0) return ov;
    }

    return inner_->propose(anchor_token, token_pos, temperature, seed, stream);
}

spec::Proposal SuffixHybridDrafter::advance(std::span<const int32_t> verified_tokens,
                                             const int32_t* verified_tokens_dev,
                                             const uint16_t* verified_taps_bf16_dev,
                                             int first_verified_pos, float temperature, uint64_t seed,
                                             Stream stream) {
    last_temperature_ = temperature;
    if (!verified_tokens.empty()) solo_suffix().append(first_verified_pos, verified_tokens);

    if (cfg_.override_mode == HybridOverride::graft_after_neural) {
        spec::Proposal prop =
            inner_->advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                            first_verified_pos, temperature, seed, stream);
        maybe_graft(stream);
        return prop;
    }

    if (cfg_.override_mode == HybridOverride::tree_hint_or_wide) {
        SEPPIA_CHECK(!verified_tokens.empty(),
                     "spec::SuffixHybridDrafter::advance: verified_tokens is empty");
        const int commit_rows = static_cast<int>(verified_tokens.size());
        const int commit_start = first_verified_pos - 1;
        if (tree_mode_enabled_ && inner_->supports_tree_mode()) {
            std::array<int32_t, k_suffix_wide_max_tokens> wide_probe{};
            const dflash2::TreeSuffixPlan plan =
                dflash2::plan_tree_suffix(solo_suffix(), tree_wide_win_, wide_max_tokens_,
                                          wide_probe, placeholder_id_, cfg_.tree_vocab_size);
            if (plan.wide_tokens >= 15) {
                if (verified_taps_bf16_dev != nullptr) {
                    inner_->commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start,
                                             stream);
                }
                return inner_->override_proposal(
                    std::span<const int32_t>(
                        wide_probe.data(),
                        static_cast<std::size_t>(std::min(plan.wide_tokens, inner_->max_tokens()))),
                    stream);
            }
            tree_wide_win_ = 8;
            inner_->set_suffix_hint(
                plan.hint.match_len,
                std::span<const int32_t>(plan.hint.tokens,
                                         static_cast<std::size_t>(plan.hint.count)));
            return inner_->advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                                   first_verified_pos, temperature, seed, stream);
        }
        std::array<int32_t, 16> wide_probe{};
        const int wide_k =
            lookup_wide_suffix(solo_suffix(), aimd_, wide_max_tokens_, wide_probe, 0.0f);
        if (wide_k >= 15) {
            if (verified_taps_bf16_dev != nullptr) {
                inner_->commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
            }
            return inner_->override_proposal(
                std::span<const int32_t>(
                    wide_probe.data(),
                    static_cast<std::size_t>(std::min(wide_k, inner_->max_tokens()))),
                stream);
        }
    }

    const bool stochastic = temperature > 0.0f;
    const int lookup_cap =
        std::min({cfg_.suffix_max_tokens, inner_->max_tokens(), k_suffix_max_tokens});
    const SuffixMatch m = solo_suffix().lookup(lookup_cap);
    if (is_strong_override(m, stochastic)) {
        if (cfg_.override_mode == HybridOverride::tree_hint_or_wide) {
            if (verified_taps_bf16_dev != nullptr && !verified_tokens.empty()) {
                inner_->commit_taps_only(verified_taps_bf16_dev,
                                         static_cast<int>(verified_tokens.size()),
                                         first_verified_pos - 1, stream);
            }
        } else {
            inner_->commit_verified_kv(verified_tokens, verified_taps_bf16_dev,
                                       first_verified_pos - 1, stream);
        }
        const spec::Proposal ov = inner_->override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
        if (ov.tokens_dev != nullptr || ov.host_count > 0) return ov;
    }

    return inner_->advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                           first_verified_pos, temperature, seed, stream);
}

void SuffixHybridDrafter::finish_round(std::span<const int32_t> accepted_tokens,
                                       const int32_t* accepted_tokens_dev,
                                       const uint16_t* verified_taps_bf16_dev,
                                       int first_accepted_pos, Stream stream) {
    last_grafted_ = false;
    if (!accepted_tokens.empty()) solo_suffix().append(first_accepted_pos, accepted_tokens);
    inner_->finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                         first_accepted_pos, stream);
}

void SuffixHybridDrafter::finish_overlapped(std::span<const int32_t> tokens, int committed_rows,
                                            Stream stream) {
    const int first_pos = inner_->draft_length() + 1;
    inner_->finish_overlapped(tokens, committed_rows, stream);
    last_grafted_ = false;
    if (!tokens.empty()) {
        solo_suffix().append(first_pos, tokens);
        if (cfg_.override_mode == HybridOverride::graft_after_neural &&
            static_cast<int>(tokens.size()) == committed_rows) {
            maybe_graft(stream);
        }
    }
}

void SuffixHybridDrafter::save_checkpoint(Stream stream) {
    inner_->save_checkpoint(stream);
    solo_suffix().save_checkpoint();
}

void SuffixHybridDrafter::restore_checkpoint(Stream stream) {
    inner_->restore_checkpoint(stream);
    solo_suffix().restore_checkpoint();
    aimd_.reset();
    tree_wide_win_ = 8;
    last_grafted_ = false;
}

bool SuffixHybridDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    if (!inner_->adopt_checkpoint(ctx_tokens, stream)) return false;
    solo_suffix().reset();
    solo_suffix().save_checkpoint();
    aimd_.reset();
    tree_wide_win_ = 8;
    last_grafted_ = false;
    return true;
}

spec::SlotCaps SuffixHybridDrafter::slot_caps() const noexcept {
    spec::SlotCaps caps = inner_->slot_caps();
    caps.max_suffix_slots = suffix_pool_.multi_slot_initialized() ? suffix_pool_.slot_count()
                                                                  : kernels::k_max_active_slots;
    return caps;
}

void SuffixHybridDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    inner_->init_slots(neural_slots, 0, stream);
    (void)suffix_pool_.init(suffix_slots);
}

void SuffixHybridDrafter::reset_slot(int32_t slot_id, Stream stream) {
    inner_->reset_slot(slot_id, stream);
    if (slot_id == 0) {
        aimd_.reset();
        tree_wide_win_ = 8;
    }
    suffix_pool_.reset_slot(slot_id);
}

void SuffixHybridDrafter::observe_slot(int32_t slot_id, int start_token_pos,
                                       std::span<const int32_t> tokens,
                                       const uint16_t* taps_bf16_dev, Stream stream) {
    if (!tokens.empty()) suffix_pool_.observe_slot(slot_id, start_token_pos, tokens);
    inner_->observe_slot(slot_id, start_token_pos, tokens, taps_bf16_dev, stream);
}

void SuffixHybridDrafter::observe_slots(std::span<const spec::ObserveSlot> slots,
                                        std::span<const int32_t> accepted_token_ids,
                                        const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                                        Stream stream) {
    for (const auto& s : slots) {
        if (s.slot_id < 0 || s.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(s.offset_rows);
        const auto cnt = static_cast<std::size_t>(s.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        suffix_pool_.observe_slot(s.slot_id, s.start_pos, accepted_token_ids.subspan(off, cnt));
    }
    inner_->observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems, stream);
}

spec::BatchProposeHandle SuffixHybridDrafter::propose_slots_begin(
    spec::Source source, std::span<const spec::ProposeSlot> slots, int verify_row_cap,
    Stream stream) {
    if (source == spec::Source::neural) {
        return inner_->propose_slots_begin(source, slots, verify_row_cap, stream);
    }
    return {};
}

void SuffixHybridDrafter::propose_slots(spec::Source source,
                                        std::span<const spec::ProposeSlot> slots,
                                        std::span<int32_t> out_tokens, std::span<float> out_confs,
                                        std::span<int32_t> out_counts, int slot_stride_tokens,
                                        Stream stream) {
    if (source == spec::Source::suffix) {
        suffix_pool_.propose_slots(slots, out_tokens, out_confs, out_counts, slot_stride_tokens);
        return;
    }
    if (source == spec::Source::neural) {
        inner_->propose_slots(source, slots, out_tokens, out_confs, out_counts, slot_stride_tokens,
                              stream);
        return;
    }
    std::fill(out_counts.begin(), out_counts.end(), 0);
}

}  // namespace seppia::spec
