#pragma once

#include "core/os.h"
#include "seppia/spec.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::spec {

inline constexpr int k_suffix_max_tokens = 7;
inline constexpr int k_suffix_wide_max_tokens = 127;
inline constexpr int k_suffix_aimd_min_tokens = 8;
inline constexpr int k_suffix_aimd_init_tokens = 16;
inline constexpr int k_suffix_max_match = 64;
inline constexpr int k_suffix_buckets = 65536;
inline constexpr int k_suffix_max_probe = 64;
inline constexpr int k_suffix_min_hist_tokens = 4096;
inline constexpr int k_suffix_hist_cap = 524288;
inline constexpr int k_slot_suffix_hist_tokens = 32768;

struct SuffixPoolSizing {
    int solo_cap_tokens = k_suffix_min_hist_tokens;
    int slot_cap_tokens = k_suffix_min_hist_tokens;
    int fitted_slots = 1;
};
static_assert(std::is_trivially_copyable_v<SuffixPoolSizing>);

constexpr std::size_t suffix_index_ram_bytes(int cap_tokens) noexcept {
    const std::size_t toks = static_cast<std::size_t>(cap_tokens > 0 ? cap_tokens : 0);
    return toks * (2u * sizeof(int32_t)) +
           static_cast<std::size_t>(k_suffix_buckets) * (sizeof(int32_t) + sizeof(uint32_t));
}

constexpr SuffixPoolSizing plan_suffix_pool_sizing(int max_ctx_tokens, int requested_slots,
                                                   std::size_t avail_ram_bytes) noexcept {
    const int req_slots = std::clamp(requested_slots, 1, 64);
    const int target_ctx = std::max(max_ctx_tokens, k_suffix_min_hist_tokens);
    constexpr std::size_t k_ram_headroom = std::size_t{4} << 20;
    constexpr std::size_t k_bucket_bytes =
        static_cast<std::size_t>(k_suffix_buckets) * (sizeof(int32_t) + sizeof(uint32_t));
    constexpr std::size_t k_per_tok_bytes = 2u * sizeof(int32_t);

    if (avail_ram_bytes == 0) {
        return SuffixPoolSizing{
            .solo_cap_tokens = target_ctx,
            .slot_cap_tokens = target_ctx,
            .fitted_slots = req_slots,
        };
    }
    const std::size_t usable =
        avail_ram_bytes > k_ram_headroom ? (avail_ram_bytes - k_ram_headroom) : 0u;
    const std::size_t pool_budget = usable / 8u;
    const std::size_t min_slot_bytes = suffix_index_ram_bytes(k_suffix_min_hist_tokens);
    const std::size_t solo_budget = std::max(pool_budget / 2u, min_slot_bytes);

    int solo_cap = target_ctx;
    if (suffix_index_ram_bytes(solo_cap) > solo_budget) {
        const std::size_t tok_budget =
            solo_budget > k_bucket_bytes ? (solo_budget - k_bucket_bytes) : 0u;
        const std::size_t fit_tokens = std::clamp<std::size_t>(
            tok_budget / k_per_tok_bytes, static_cast<std::size_t>(k_suffix_min_hist_tokens),
            static_cast<std::size_t>(target_ctx));
        solo_cap = static_cast<int>(fit_tokens);
    }

    if (req_slots <= 1) {
        return SuffixPoolSizing{
            .solo_cap_tokens = solo_cap,
            .slot_cap_tokens = solo_cap,
            .fitted_slots = 1,
        };
    }

    const std::size_t solo_bytes = suffix_index_ram_bytes(solo_cap);
    const std::size_t extra_budget = pool_budget > solo_bytes ? (pool_budget - solo_bytes) : 0u;
    const std::size_t extra_slots = static_cast<std::size_t>(req_slots - 1);

    int fitted = req_slots;
    if (extra_slots * min_slot_bytes > extra_budget) {
        const std::size_t fit_extra =
            extra_budget / std::max<std::size_t>(min_slot_bytes, 1u);
        fitted = std::max(1, 1 + static_cast<int>(std::min(fit_extra, extra_slots)));
    }
    int slot_cap = solo_cap;
    if (fitted > 1) {
        const std::size_t per_slot_budget =
            extra_budget / static_cast<std::size_t>(fitted - 1);
        const std::size_t tok_budget =
            per_slot_budget > k_bucket_bytes ? (per_slot_budget - k_bucket_bytes) : 0u;
        const std::size_t fit_tokens = std::clamp<std::size_t>(
            tok_budget / k_per_tok_bytes, static_cast<std::size_t>(k_suffix_min_hist_tokens),
            static_cast<std::size_t>(solo_cap));
        slot_cap = static_cast<int>(fit_tokens);
    }
    return SuffixPoolSizing{
        .solo_cap_tokens = solo_cap,
        .slot_cap_tokens = slot_cap,
        .fitted_slots = fitted,
    };
}
inline constexpr uint32_t k_suffix_corpus_version = 1;
inline constexpr uint32_t k_suffix_endian_tag = 0x01020304u;
inline constexpr int32_t k_suffix_placeholder_sentinel = std::numeric_limits<int32_t>::max();

struct SuffixWideMatch {
    int count = 0;
    int match_len = 0;
    bool from_corpus = false;
    int support = 0;
    int total_ties = 0;

    constexpr bool is_strong() const noexcept {
        return count > 0 && (from_corpus ? (match_len >= 8) : (match_len >= 7));
    }

    constexpr bool is_strong_wide(int aimd_window = k_suffix_aimd_min_tokens) const noexcept {
        if (count < k_suffix_aimd_min_tokens) return false;
        if (from_corpus) return match_len >= 10;
        return match_len >= 10 || (match_len >= 8 && count >= 16) ||
               (aimd_window >= 16 && match_len >= 6);
    }

    constexpr bool is_d1_candidate(int min_tokens = 2) const noexcept {
        if (count < min_tokens) return false;
        const int min_len = from_corpus ? 5 : 3;
        if (match_len < min_len) return false;
        return total_ties <= 1 || support * 2 >= total_ties;
    }

    constexpr bool is_unanimous() const noexcept {
        return count > 0 && total_ties >= 2 && support == total_ties;
    }

    constexpr bool is_consensus_short() const noexcept {
        return count > 0 && !from_corpus &&
               ((match_len == 2 && total_ties >= 3 && support == total_ties) ||
                (match_len == 1 && total_ties >= 4 && support == total_ties));
    }
};

struct SuffixMatch : SuffixWideMatch {
    int32_t tokens[k_suffix_max_tokens] = {};
};

static_assert(std::is_trivially_copyable_v<SuffixWideMatch>);
static_assert(std::is_trivially_copyable_v<SuffixMatch>);

class SuffixAimd {
  public:
    constexpr void reset() noexcept { window_tokens_ = k_suffix_aimd_init_tokens; }
    constexpr int window_tokens() const noexcept { return window_tokens_; }

    constexpr void on_round(int proposed_tokens, int accepted_tokens) noexcept {
        if (proposed_tokens < k_suffix_aimd_min_tokens) return;
        const int64_t prop = proposed_tokens;
        const int64_t acc = std::clamp(accepted_tokens, 0, proposed_tokens);
        if (acc * 4 >= prop * 3) {
            window_tokens_ = std::min(k_suffix_wide_max_tokens, window_tokens_ * 2);
        } else if (acc * 2 < prop) {
            window_tokens_ = std::max(k_suffix_aimd_min_tokens, window_tokens_ / 2);
        }
    }

  private:
    int window_tokens_ = k_suffix_aimd_init_tokens;
};

static_assert(std::is_trivially_copyable_v<SuffixAimd>);

struct SuffixCorpusHeader {
    char magic[8] = {'S', 'E', 'P', 'S', 'U', 'F', '0', '1'};
    uint32_t version = k_suffix_corpus_version;
    uint32_t endian_tag = k_suffix_endian_tag;
    uint32_t flags = 0;
    uint32_t max_depth = k_suffix_max_match;
    uint64_t num_tokens = 0;
    uint64_t num_entries = 0;
    uint64_t tokens_offset = 64;
    uint64_t sa_offset = 64;
    uint64_t reserved = 0;
};

static_assert(sizeof(SuffixCorpusHeader) == 64);

struct SuffixCorpusInfo {
    uint64_t num_tokens = 0;
    uint64_t num_entries = 0;
    uint64_t file_bytes = 0;
};

SuffixCorpusInfo probe_suffix_corpus(const std::filesystem::path& path);

class SuffixIndex {
  public:
    explicit SuffixIndex(int cap_tokens = k_suffix_hist_cap,
                         int32_t placeholder_id = k_suffix_placeholder_sentinel);

    void load_corpus(const std::filesystem::path& path, int vocab_size = 0);
    void set_vocab_size(int vocab_size) noexcept { vocab_size_ = vocab_size; }
    void share_corpus_from(const SuffixIndex& other) noexcept;
    bool has_corpus() const noexcept { return corpus_entries_ > 0; }
    uint64_t corpus_fingerprint() const noexcept { return corpus_fp_; }

    void reset() noexcept;
    void truncate(int prefix_tokens) noexcept;
    void append(int start_pos, std::span<const int32_t> tokens);
    void save_checkpoint();
    void restore_checkpoint();

    std::size_t size() const noexcept { return hist_.size(); }
    std::size_t capacity() const noexcept { return hist_.capacity(); }
    int origin_pos() const noexcept { return origin_pos_; }
    std::span<const int32_t> tokens() const noexcept { return hist_; }

    SuffixMatch lookup(int max_tokens = k_suffix_max_tokens) const noexcept;
    SuffixMatch lookup(std::span<const int32_t> context,
                       int max_tokens = k_suffix_max_tokens) const noexcept;
    SuffixMatch lookup_with_extra(std::span<const int32_t> extra_tokens,
                                  int max_tokens = k_suffix_max_tokens,
                                  bool unanimous_only = false) const noexcept;
    SuffixWideMatch lookup_wide(std::span<int32_t> out_tokens) const noexcept;
    SuffixWideMatch lookup_wide(std::span<const int32_t> context,
                                std::span<int32_t> out_tokens) const noexcept;

    static void write_corpus_file(const std::filesystem::path& out_path,
                                  std::span<const int32_t> tokens);

  private:
    struct VirtualCtx {
        std::span<const int32_t> base;
        std::span<const int32_t> extra;

        constexpr std::size_t size() const noexcept { return base.size() + extra.size(); }

        constexpr int32_t at_rev(std::size_t d, int32_t placeholder_id) const noexcept {
            const int32_t raw = (d < extra.size())
                                    ? extra[extra.size() - 1 - d]
                                    : base[base.size() - 1 - (d - extra.size())];
            return raw < 0 ? placeholder_id : raw;
        }
    };

    void bump_gen() noexcept;
    void index_pos(int idx) noexcept;
    void index_short(int idx) noexcept;
    void rebuild_index() noexcept;
    SuffixWideMatch lookup_tier1_ctx(const VirtualCtx& ctx,
                                     std::span<int32_t> out_tokens,
                                     bool unanimous_only = false) const noexcept;
    SuffixWideMatch lookup_short_ctx(const VirtualCtx& ctx,
                                     std::span<int32_t> out_tokens) const noexcept;
    SuffixWideMatch lookup_tier2_ctx(const VirtualCtx& ctx,
                                     std::span<int32_t> out_tokens,
                                     bool unanimous_only = false) const noexcept;
    SuffixWideMatch lookup_wide_ctx(const VirtualCtx& ctx,
                                    std::span<int32_t> out_tokens,
                                    bool unanimous_only = false) const noexcept;

    int cap_tokens_ = k_suffix_hist_cap;
    int32_t placeholder_id_ = k_suffix_placeholder_sentinel;
    int origin_pos_ = 0;
    uint32_t gen_ = 1;
    std::vector<int32_t> hist_;
    std::vector<int32_t> prev_;
    std::vector<int32_t> head_;
    std::vector<uint32_t> head_gen_;
    int short_buckets2_ = 0;
    int short_buckets1_ = 0;
    int short_win_ = 0;
    std::vector<int32_t> head2_;
    std::vector<uint32_t> head2_gen_;
    std::vector<int32_t> prev2_;
    std::vector<int32_t> head1_;
    std::vector<uint32_t> head1_gen_;
    std::vector<int32_t> prev1_;
    std::vector<int32_t> ckpt_hist_;
    int ckpt_origin_pos_ = 0;

    os::MappedFile corpus_file_;
    const int32_t* corpus_tokens_ = nullptr;
    const uint32_t* corpus_sa_ = nullptr;
    uint64_t corpus_tokens_n_ = 0;
    uint64_t corpus_entries_ = 0;
    uint64_t corpus_fp_ = 0;
    int vocab_size_ = 0;
};

class SuffixSlotPool {
  public:
    explicit SuffixSlotPool(int32_t placeholder_id = k_suffix_placeholder_sentinel,
                            int solo_cap_tokens = k_suffix_hist_cap,
                            std::optional<std::size_t> avail_ram_bytes = std::nullopt);

    int init(int requested_slots, const SuffixIndex* corpus_owner = nullptr,
             std::optional<std::size_t> avail_ram_bytes = std::nullopt);
    int slot_count() const noexcept { return static_cast<int>(slots_.size()); }
    int solo_cap_tokens() const noexcept { return solo_cap_tokens_; }
    int slot_cap_tokens() const noexcept { return slot_cap_tokens_; }
    bool multi_slot_initialized() const noexcept { return initialized_; }
    SuffixIndex& slot(int32_t slot_id) noexcept { return slots_[static_cast<std::size_t>(slot_id)]; }
    const SuffixIndex& slot(int32_t slot_id) const noexcept {
        return slots_[static_cast<std::size_t>(slot_id)];
    }
    void reset_slot(int32_t slot_id) noexcept;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens) noexcept;
    void reset_all() noexcept;
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens);
    void propose_slots(std::span<const spec::ProposeSlot> reqs, std::span<int32_t> out_tokens,
                       std::span<float> out_confs, std::span<int32_t> out_counts,
                       int slot_stride_tokens) const noexcept;
    int extend_slot(int32_t slot_id, std::span<const int32_t> neural_draft,
                    std::span<int32_t> out_extra, std::span<float> out_confs) const noexcept;
    std::size_t slot_capacity(int32_t slot_id) const noexcept;

  private:
    int32_t placeholder_id_ = k_suffix_placeholder_sentinel;
    int solo_cap_tokens_ = k_suffix_hist_cap;
    int slot_cap_tokens_ = k_slot_suffix_hist_tokens;
    bool initialized_ = false;
    std::vector<SuffixIndex> slots_;
};

constexpr int32_t sanitize_token_id(int32_t token_id, int32_t placeholder_id) noexcept {
    return token_id < 0 ? placeholder_id : token_id;
}

inline bool has_negative_tokens(std::span<const int32_t> tokens) noexcept {
    for (int32_t id : tokens) {
        if (id < 0) return true;
    }
    return false;
}

inline void sanitize_tokens(std::span<const int32_t> src, std::vector<int32_t>& dst,
                            int32_t placeholder_id) {
    dst.resize(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = sanitize_token_id(src[i], placeholder_id);
    }
}

constexpr int wide_max_tokens(bool max_tokens_explicit, int max_tokens) noexcept {
    if (!max_tokens_explicit) return k_suffix_wide_max_tokens;
    return std::min(max_tokens, k_suffix_wide_max_tokens);
}

inline int lookup_wide_suffix(const SuffixIndex& suffix, const SuffixAimd& aimd, int max_tokens,
                              std::span<int32_t> out_tokens, float temperature) noexcept {
    if (temperature > 0.0f || max_tokens < k_suffix_aimd_min_tokens) return 0;
    const bool sampled_wide = (temperature < 0.0f);
    const int base_win = aimd.window_tokens();
    const int fast_win =
        sampled_wide ? base_win : std::min(max_tokens, std::max(base_win, k_suffix_wide_max_tokens));
    const int probe_cap = static_cast<int>(
        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(fast_win)));
    if (probe_cap < k_suffix_aimd_min_tokens) return 0;
    const SuffixWideMatch m =
        suffix.lookup_wide(out_tokens.first(static_cast<std::size_t>(probe_cap)));
    if (!m.is_strong_wide(base_win) || m.count < k_suffix_aimd_min_tokens) return 0;
    const int eff_win = sampled_wide
                            ? base_win
                            : ((!m.from_corpus && m.match_len >= 12 && m.count >= 64)
                                   ? fast_win
                                   : ((!m.from_corpus && m.match_len >= 8 && m.count >= 32)
                                          ? std::min(fast_win, std::max(base_win, 32))
                                          : base_win));
    const int cap = std::min(probe_cap, std::min(max_tokens, eff_win));
    return std::min(m.count, cap);
}

constexpr spec::Proposal bind_verify_proposal(const spec::Proposal& prop,
                                               const int32_t* dev_draft_tokens, int draft_tokens,
                                               bool from_host_suffix) noexcept {
    spec::Proposal out = from_host_suffix ? spec::Proposal{} : prop;
    out.tokens_dev = dev_draft_tokens;
    out.max_tokens = draft_tokens;
    out.host_count = draft_tokens;
    out.count_dev = nullptr;
    return out;
}

}  // namespace seppia::spec
