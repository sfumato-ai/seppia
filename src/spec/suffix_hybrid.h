#pragma once

#include "spec/suffix.h"
#include "seppia/spec.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

namespace seppia::spec {

enum class HybridOverride : uint8_t {
    strong_or_cost = 0,
    tree_hint_or_wide = 1,
    graft_after_neural = 2,
};

struct HybridConfig {
    HybridOverride override_mode = HybridOverride::strong_or_cost;
    bool use_cost_bypass = false;
    bool allow_stochastic_suffix = false;
    int min_t1_suffix_len = 14;
    int suffix_max_tokens = k_suffix_max_tokens;
    int tree_vocab_size = 0;
    double default_suf_ms = 1.0;
    double default_neural_ms = 1.35;
    spec::Kind kind = spec::Kind::hybrid;
};
static_assert(std::is_trivially_copyable_v<HybridConfig>);

class SuffixHybridDrafter final : public spec::Drafter {
  public:
    SuffixHybridDrafter(std::unique_ptr<spec::Drafter> inner, std::string_view display_name,
                        std::string_view fp_tag, const HybridConfig& cfg,
                        const spec::Settings& settings, int max_ctx_tokens,
                        int32_t placeholder_id);

    spec::Kind kind() const noexcept override { return cfg_.kind; }
    std::string_view display_name() const noexcept override { return display_name_; }
    bool has_taps() const noexcept override { return inner_->has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return inner_->requested_tap_layers();
    }
    int last_tap_layer() const noexcept override { return inner_->last_tap_layer(); }
    bool supports_bg_context_proj(int rows) const noexcept override {
        return inner_->supports_bg_context_proj(rows);
    }
    void emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) override {
        inner_->emit_graph_context_proj(taps_dev, rows, bg_stream);
    }
    void note_context_preprojected(const uint16_t* taps_dev, int rows,
                                   std::span<const int16_t> row_indices = {}) noexcept override {
        inner_->note_context_preprojected(taps_dev, rows, row_indices);
    }
    bool emit_graph_draft_step(const spec::GraphStepIo& io, Stream stream) override {
        return inner_->emit_graph_draft_step(io, stream);
    }
    int max_tokens() const noexcept override { return inner_->max_tokens(); }
    int max_verify_nodes() const noexcept override { return inner_->max_verify_nodes(); }
    std::size_t workspace_bytes() const noexcept override { return inner_->workspace_bytes(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    spec::Proposal proposal_buffers() const noexcept override {
        return inner_->proposal_buffers();
    }

    void set_sampling(int32_t top_k, float top_p) noexcept override {
        inner_->set_sampling(top_k, top_p);
    }
    bool supports_tree_mode() const noexcept override { return inner_->supports_tree_mode(); }
    void set_tree_config(const spec::TreeConfig& cfg) noexcept override;
    void set_max_verify_nodes(int max_nodes) noexcept override {
        inner_->set_max_verify_nodes(max_nodes);
    }
    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override {
        inner_->set_suffix_hint(match_len, tokens);
    }

    bool supports_device_overlap() const noexcept override {
        return inner_->supports_device_overlap();
    }
    const void* native_tree_proposal_dev() const noexcept override {
        return inner_->native_tree_proposal_dev();
    }
    bool native_tree_enabled_at(int pos) const noexcept override {
        return last_grafted_ || inner_->native_tree_enabled_at(pos);
    }
    bool has_round_binding(const spec::RoundBinding& in) const noexcept override {
        return inner_->has_round_binding(in);
    }
    void bind_round(const spec::RoundBinding& in, Stream stream) override {
        inner_->bind_round(in, stream);
    }
    spec::Proposal advance_device(int round_start_pos, Stream stream) override {
        return inner_->advance_device(round_start_pos, stream);
    }
    void finish_overlapped(std::span<const int32_t> tokens, int committed_rows,
                           Stream stream) override;

    int wide_draft_tokens(std::span<int32_t> out_tokens, float temperature) const noexcept override;
    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override;
    int cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset, float temperature,
                             uint64_t seed, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream stream) override {
        return inner_->cascade_draft_tokens(anchor_token, base_pos, rope_offset, temperature, seed,
                                            out_tokens, out_confs, stream);
    }

    void reset(Stream stream) override;
    void clear_caches() override { inner_->clear_caches(); }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    spec::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    spec::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override;
    void commit_pending_kv(int32_t anchor_token, int abs_pos0, Stream stream) override {
        inner_->commit_pending_kv(anchor_token, abs_pos0, stream);
    }

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return inner_->checkpoint_read_spans();
    }
    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return inner_->checkpoint_write_spans();
    }
    std::span<const int32_t> context_tokens() const noexcept override {
        return inner_->context_tokens();
    }
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override {
        return inner_->can_adopt_checkpoint(ctx_tokens);
    }
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    spec::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override {
        inner_->warm_slots(slot_counts, verify_row_cap, stream, vram_floor_bytes);
    }
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override {
        inner_->retain_slot_prefix(slot_id, prefix_tokens, stream);
        if (slot_id == 0) aimd_.reset();
        suffix_pool_.retain_slot_prefix(slot_id, prefix_tokens);
    }
    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override;
    void observe_slots(std::span<const spec::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override;
    spec::BatchProposeHandle propose_slots_begin(spec::Source source,
                                                  std::span<const spec::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override;
    void propose_slots_end(const spec::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override {
        inner_->propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens,
                                  stream);
    }
    void consume_pending_device_draft(const spec::BatchProposeHandle& handle,
                                      Stream stream) override {
        inner_->consume_pending_device_draft(handle, stream);
    }
    void propose_slots(spec::Source source, std::span<const spec::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override;
    int extend_slot_suffix(int32_t slot_id, std::span<const int32_t> neural_draft,
                           std::span<int32_t> out_extra,
                           std::span<float> out_confs) const noexcept override {
        return suffix_pool_.extend_slot(slot_id, neural_draft, out_extra, out_confs);
    }

    const HybridConfig& config() const noexcept { return cfg_; }
    spec::Drafter& inner() noexcept { return *inner_; }
    const spec::Drafter& inner() const noexcept { return *inner_; }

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

    static constexpr double suffix_effective_prob(const SuffixMatch& m) noexcept {
        if (m.count <= 0) return 0.0;
        if (m.total_ties >= 3 && m.is_unanimous()) return 0.95;
        if (m.total_ties >= 2 && m.is_unanimous()) return 0.90;
        if (m.match_len >= 14) return 0.88;
        return 0.0;
    }

  private:
    SuffixIndex& solo_suffix() noexcept { return suffix_pool_.slot(0); }
    const SuffixIndex& solo_suffix() const noexcept { return suffix_pool_.slot(0); }

    bool is_strong_override(const SuffixMatch& m, bool stochastic) const noexcept;
    bool should_bypass_with_suffix(const SuffixMatch& m, double p_neural_ema, int neural_kd,
                                   double t_suf_ms, double t_neural_ms) const noexcept;
    std::optional<SuffixMatch> strong_suffix_match(float temperature) const noexcept;
    void maybe_graft(Stream stream);

    std::unique_ptr<spec::Drafter> inner_;
    std::string_view display_name_{};
    HybridConfig cfg_{};
    SuffixSlotPool suffix_pool_;
    SuffixAimd aimd_{};
    int32_t placeholder_id_ = 0;
    int wide_max_tokens_ = k_suffix_wide_max_tokens;
    uint64_t fingerprint_hash_ = 0;
    bool tree_mode_enabled_ = false;
    int tree_wide_win_ = 8;
    float last_temperature_ = 0.0f;
    bool last_grafted_ = false;
};

}  // namespace seppia::spec
