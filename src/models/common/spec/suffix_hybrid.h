#pragma once

#include "core/math.h"
#include "kernels/common/slot_input.h"
#include "models/common/spec/suffix.h"
#include "seppia/draft.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

template <class Inner, class Base = draft::Drafter>
class SuffixHybridMixin : public Base {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return inner_.has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return inner_.requested_tap_layers();
    }
    int max_tokens() const noexcept override { return inner_.max_tokens(); }
    int max_verify_nodes() const noexcept override { return inner_.max_verify_nodes(); }
    std::size_t workspace_bytes() const noexcept override { return inner_.workspace_bytes(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override { return inner_.proposal_buffers(); }

    bool supports_tree_mode() const noexcept override { return inner_.supports_tree_mode(); }

    void set_tree_config(const draft::TreeConfig& cfg) noexcept override {
        tree_mode_enabled_ = cfg.enabled;
        inner_.set_tree_config(cfg);
    }

    void set_max_verify_nodes(int max_nodes) noexcept override {
        inner_.set_max_verify_nodes(max_nodes);
    }

    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override {
        inner_.set_suffix_hint(match_len, tokens);
    }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        return draft::lookup_wide_suffix(solo_suffix(), aimd_, wide_max_tokens_, out_tokens,
                                         temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        aimd_.on_round(proposed_tokens, accepted_tokens);
    }

    int cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset, float temperature,
                             uint64_t seed, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream stream) override {
        return inner_.cascade_draft_tokens(anchor_token, base_pos, rope_offset, temperature, seed,
                                           out_tokens, out_confs, stream);
    }

    void reset(Stream stream) override {
        inner_.reset(stream);
        suffix_pool_.reset_all();
        aimd_.reset();
    }

    void clear_caches() override { inner_.clear_caches(); }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        if (!tokens.empty()) solo_suffix().append(start_token_pos, tokens);
        inner_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        if (!accepted_tokens.empty()) solo_suffix().append(first_accepted_pos, accepted_tokens);
        inner_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                            first_accepted_pos, stream);
    }

    void save_checkpoint(Stream stream) override {
        inner_.save_checkpoint(stream);
        solo_suffix().save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        inner_.restore_checkpoint(stream);
        solo_suffix().restore_checkpoint();
        aimd_.reset();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return inner_.checkpoint_read_spans();
    }

    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return inner_.checkpoint_write_spans();
    }

    std::span<const int32_t> context_tokens() const noexcept override {
        return inner_.context_tokens();
    }

    std::vector<int32_t> checkpoint_metadata() const override {
        return inner_.checkpoint_metadata();
    }

    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override {
        return inner_.can_adopt_checkpoint(ctx_tokens);
    }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        if (!inner_.adopt_checkpoint(ctx_tokens, stream)) return false;
        solo_suffix().reset();
        solo_suffix().save_checkpoint();
        aimd_.reset();
        return true;
    }

    draft::SlotCaps slot_caps() const noexcept override {
        draft::SlotCaps caps = inner_.slot_caps();
        caps.max_suffix_slots =
            suffix_pool_.multi_slot_initialized() ? suffix_pool_.slot_count()
                                                  : kernels::k_max_active_slots;
        return caps;
    }

    void init_slots(int neural_slots, int suffix_slots, Stream stream) override {
        inner_.init_slots(neural_slots, 0, stream);
        (void)suffix_pool_.init(suffix_slots);
    }

    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override {
        inner_.warm_slots(slot_counts, verify_row_cap, stream, vram_floor_bytes);
    }

    void reset_slot(int32_t slot_id, Stream stream) override {
        inner_.reset_slot(slot_id, stream);
        if (slot_id == 0) aimd_.reset();
        suffix_pool_.reset_slot(slot_id);
    }

    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override {
        inner_.retain_slot_prefix(slot_id, prefix_tokens, stream);
    }

    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override {
        if (!tokens.empty()) suffix_pool_.observe_slot(slot_id, start_token_pos, tokens);
        inner_.observe_slot(slot_id, start_token_pos, tokens, taps_bf16_dev, stream);
    }

    void observe_slots(std::span<const draft::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override {
        for (const auto& s : slots) {
            if (s.slot_id < 0 || s.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(s.offset_rows);
            const auto cnt = static_cast<std::size_t>(s.accepted_tokens);
            if (off + cnt > accepted_token_ids.size()) continue;
            suffix_pool_.observe_slot(s.slot_id, s.start_pos, accepted_token_ids.subspan(off, cnt));
        }
        inner_.observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems,
                             stream);
    }

    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override {
        if (source == draft::Source::neural) {
            return inner_.propose_slots_begin(source, slots, verify_row_cap, stream);
        }
        return {};
    }

    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override {
        inner_.propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens,
                                 stream);
    }

    void consume_pending_device_draft(const draft::BatchProposeHandle& handle,
                                      Stream stream) override {
        inner_.consume_pending_device_draft(handle, stream);
    }

    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override {
        if (source == draft::Source::suffix) {
            suffix_pool_.propose_slots(slots, out_tokens, out_confs, out_counts,
                                       slot_stride_tokens);
            return;
        }
        if (source == draft::Source::neural) {
            inner_.propose_slots(source, slots, out_tokens, out_confs, out_counts,
                                 slot_stride_tokens, stream);
            return;
        }
        std::fill(out_counts.begin(), out_counts.end(), 0);
    }

    int extend_slot_suffix(int32_t slot_id, std::span<const int32_t> neural_draft,
                           std::span<int32_t> out_extra,
                           std::span<float> out_confs) const noexcept override {
        return suffix_pool_.extend_slot(slot_id, neural_draft, out_extra, out_confs);
    }

    static constexpr double geom_emit(double p, int k) noexcept {
        if (k <= 0) return 1.0;
        const double pc = std::clamp(p, 0.0, 1.0);
        double emit = 1.0;
        double pow_p = 1.0;
        for (int j = 1; j <= k; ++j) {
            pow_p *= pc;
            emit += pow_p;
        }
        return emit;
    }

    static constexpr double suffix_effective_prob(const draft::SuffixMatch& m) noexcept {
        if (m.count <= 0) return 0.0;
        if (m.total_ties >= 3 && m.is_unanimous()) return 0.95;
        if (m.total_ties >= 2 && m.is_unanimous()) return 0.90;
        if (m.match_len >= 14) return 0.88;
        return 0.0;
    }

    bool should_bypass_with_suffix(const draft::SuffixMatch& m, double p_neural_ema, int neural_kd,
                                   double t_suf_ms, double t_neural_ms) const noexcept {
        const double p_suf_eff = suffix_effective_prob(m);
        if (p_suf_eff <= 0.0 || !(t_suf_ms > 0.0) || !(t_neural_ms > 0.0)) return false;
        const int suf_kd = std::min(m.count, inner_.max_tokens());
        if (suf_kd <= 0) return false;
        const double suf_rate = geom_emit(p_suf_eff, suf_kd) / t_suf_ms;
        const double neural_rate = geom_emit(p_neural_ema, std::max(0, neural_kd)) / t_neural_ms;
        return suf_rate > neural_rate;
    }

    int extend_neural_draft(std::span<const int32_t> neural_draft, int max_add, double p_neural_ema,
                            double t_base_ms, double t_ext_ms,
                            std::span<int32_t> out_extra) const noexcept {
        if (neural_draft.empty() || max_add <= 0 || out_extra.empty() || !(t_base_ms > 0.0) ||
            !(t_ext_ms > 0.0)) {
            return 0;
        }
        const int cap = std::min<int>({max_add, 4, static_cast<int>(out_extra.size())});
        const draft::SuffixMatch ext = solo_suffix().lookup_with_extra(neural_draft, cap, true);
        if (ext.count < 2 || !(ext.is_unanimous() || ext.match_len >= 14)) return 0;
        const double p_ext = suffix_effective_prob(ext);
        if (p_ext <= 0.0) return 0;
        const int base_kd = static_cast<int>(neural_draft.size());
        const double p_n = std::clamp(p_neural_ema, 0.0, 1.0);
        const double e_base = geom_emit(p_n, base_kd);
        double reach = 1.0;
        for (int i = 0; i < base_kd; ++i) reach *= p_n;
        const int add = std::min(ext.count, cap);
        double e_tot = e_base;
        double tail_p = reach;
        for (int j = 0; j < add; ++j) {
            tail_p *= p_ext;
            e_tot += tail_p;
        }
        if ((e_tot / t_ext_ms) <= (e_base / t_base_ms) * 1.015) return 0;
        for (int j = 0; j < add; ++j) out_extra[static_cast<std::size_t>(j)] = ext.tokens[j];
        return add;
    }

  protected:
    template <class... Args>
    SuffixHybridMixin(std::string_view fp_tag, const draft::Settings& settings, int max_ctx_tokens,
                      int32_t placeholder_id, Args&&... inner_args)
        : inner_(std::forward<Args>(inner_args)...),
          suffix_pool_(placeholder_id,
                       std::max(max_ctx_tokens, draft::k_suffix_min_hist_tokens)),
          placeholder_id_(placeholder_id),
          wide_max_tokens_(draft::wide_max_tokens(settings.max_tokens_explicit,
                                                  settings.max_tokens)) {
        if (settings.suffix_corpus_path.has_value()) {
            solo_suffix().load_corpus(*settings.suffix_corpus_path);
        }
        uint64_t fp = math::fnv1a64(fp_tag);
        fp = math::hash_combine(fp, inner_.fingerprint_hash());
        fp = math::hash_combine(fp, solo_suffix().corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    draft::SuffixIndex& solo_suffix() noexcept { return suffix_pool_.slot(0); }
    const draft::SuffixIndex& solo_suffix() const noexcept { return suffix_pool_.slot(0); }

    std::optional<draft::SuffixMatch> strong_suffix_match(float temperature) const noexcept {
        if (temperature > 0.0f) return std::nullopt;
        const draft::SuffixMatch m =
            solo_suffix().lookup(std::min(inner_.max_tokens(), draft::k_suffix_max_tokens));
        if (m.is_strong()) return m;
        return std::nullopt;
    }

    Inner inner_;
    draft::SuffixSlotPool suffix_pool_;
    draft::SuffixAimd aimd_{};
    int32_t placeholder_id_ = 0;
    int wide_max_tokens_ = draft::k_suffix_wide_max_tokens;
    uint64_t fingerprint_hash_ = 0;
    bool tree_mode_enabled_ = false;
};

}  // namespace seppia::models
