#pragma once

#include "core/math.h"
#include "seppia/spec.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <type_traits>

namespace seppia::spec {

inline constexpr int k_mtp_max_batch_slots = 64;
inline constexpr int k_mtp_max_neural_slots = 64;
inline constexpr int k_mtp_max_batch_observe_rows = 128;
inline constexpr std::size_t k_mtp_pool_align_bytes = 256;

inline spec::Proposal make_greedy_proposal(const int32_t* tokens_dev, int count) noexcept {
    spec::Proposal p{};
    p.mode = spec::Mode::greedy_only;
    p.tokens_dev = tokens_dev;
    p.max_tokens = count;
    p.host_count = count;
    return p;
}

enum class MtpGraphMode : uint8_t {
    advance_full = 0,
    propose_full = 1,
    advance_d1 = 2,
    propose_d1 = 3,
    tail_after_d1 = 4,
    commit_kv = 5,
    batch_propose = 6,
    step_calibrated = 7,
};

struct MtpGraphPlan {
    uint64_t flags = 0;
    int draft_vocab = 0;
    uint8_t extra_bucket = 0;
};

struct MtpGraphKey {
    MtpGraphMode mode = MtpGraphMode::advance_full;
    int accepted = 0;
    int steps = 0;
    int draft_vocab = 0;
    const void* taps_ptr = nullptr;
    int exec_slots = 1;
    bool stochastic = false;
    uint16_t flags = 0;
    uint8_t extra_bucket = 0;
    const void* anchor_taps_ptr = nullptr;
    bool operator==(const MtpGraphKey&) const noexcept = default;
};

inline constexpr std::size_t k_mtp_max_warm_graph_plans = 16;

constexpr MtpGraphKey make_mtp_batch_graph_key(int steps, int exec_slots, bool stochastic,
                                               const MtpGraphPlan& plan) noexcept {
    return MtpGraphKey{
        MtpGraphMode::batch_propose,
        0,
        steps,
        plan.draft_vocab,
        nullptr,
        exec_slots,
        stochastic,
        static_cast<uint16_t>(plan.flags & 0xFFFFu),
        plan.extra_bucket,
    };
}

inline std::size_t dedup_mtp_warm_plans(std::span<const MtpGraphPlan> plans, int steps,
                                        bool stochastic,
                                        std::span<MtpGraphPlan> out) noexcept {
    std::size_t written = 0;
    for (const MtpGraphPlan& plan : plans) {
        const MtpGraphKey key = make_mtp_batch_graph_key(steps, 1, stochastic, plan);
        bool seen = false;
        for (std::size_t j = 0; j < written; ++j) {
            if (make_mtp_batch_graph_key(steps, 1, stochastic, out[j]) == key) {
                seen = true;
                break;
            }
        }
        if (!seen && written < out.size()) {
            out[written++] = plan;
        }
    }
    return written;
}

inline constexpr std::array<int, 10> k_mtp_batch_slot_buckets = {
    1, 2, 4, 8, 12, 16, 24, 32, 48, k_mtp_max_batch_slots,
};

constexpr int bucket_mtp_batch_slots(int active) noexcept {
    if (active <= 1) return 1;
    if (active <= 2) return 2;
    if (active <= 4) return 4;
    if (active <= 8) return 8;
    if (active <= 12) return 12;
    if (active <= 16) return 16;
    if (active <= 24) return 24;
    if (active <= 32) return 32;
    if (active <= 48) return 48;
    return k_mtp_max_batch_slots;
}

constexpr std::size_t mtp_slot_caps_bytes(std::size_t per_k, std::size_t per_v,
                                          std::size_t per_aux, std::size_t hidden_bytes,
                                          std::size_t align) noexcept {
    return math::align_up(per_k, align) + math::align_up(per_v, align) +
           (per_aux > 0 ? math::align_up(per_aux, align) : std::size_t{0}) +
           math::align_up(hidden_bytes, align);
}

struct MtpPlaneBytes {
    std::size_t k_bytes = 0;
    std::size_t v_bytes = 0;
    std::size_t aux_bytes = 0;
    std::size_t extra_plane_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MtpPlaneBytes>);

struct MtpRingSizing {
    int slot0_ctx_tokens = 0;
    int extra_slot_ctx_tokens = 0;
    std::size_t extra_vram_budget_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MtpRingSizing>);

constexpr MtpRingSizing plan_mtp_ring_ctx(int fitted_ctx_tokens, int min_ctx_tokens,
                                          int page_tokens, std::size_t bytes_per_page,
                                          std::size_t usable_vram_bytes,
                                          std::size_t total_vram_bytes,
                                          int target_extra_slots = 15,
                                          std::size_t fixed_extra_slot_bytes = 0,
                                          std::size_t page_table_entry_bytes = 0) noexcept {
    const int eff_page = page_tokens > 0 ? page_tokens : 16;
    const int eff_min = math::align_up(std::max(min_ctx_tokens, eff_page), eff_page);
    const int eff_max = math::align_up(std::max(fitted_ctx_tokens, eff_min), eff_page);
    const int min_pages = std::max(1, eff_min / eff_page);
    const int max_pages = std::max(min_pages, eff_max / eff_page);

    if (bytes_per_page == 0 || (usable_vram_bytes == 0 && total_vram_bytes == 0)) {
        return MtpRingSizing{
            .slot0_ctx_tokens = max_pages * eff_page,
            .extra_slot_ctx_tokens = max_pages * eff_page,
            .extra_vram_budget_bytes = 0,
        };
    }

    const std::size_t slot0_budget = usable_vram_bytes / 4u;
    const std::size_t fit0 = slot0_budget / bytes_per_page;
    const int slot0_pages = static_cast<int>(
        std::clamp<std::size_t>(fit0, static_cast<std::size_t>(min_pages),
                                static_cast<std::size_t>(max_pages)));
    const std::size_t slot0_bytes = static_cast<std::size_t>(slot0_pages) * bytes_per_page;
    const std::size_t rem_vram =
        (usable_vram_bytes > slot0_bytes) ? (usable_vram_bytes - slot0_bytes) : 0u;
    const std::size_t extra_budget = rem_vram / 3u;

    const int eff_extra_slots = std::max(1, target_extra_slots);
    const std::size_t per_slot_budget = extra_budget / static_cast<std::size_t>(eff_extra_slots);
    const std::size_t fixed_aligned =
        fixed_extra_slot_bytes > 0
            ? math::align_up(fixed_extra_slot_bytes, k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t block_table_bytes =
        page_table_entry_bytes > 0
            ? math::align_up(static_cast<std::size_t>(slot0_pages) * page_table_entry_bytes,
                             k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t plane_align_slack = 4u * k_mtp_pool_align_bytes;
    const std::size_t per_slot_fixed = fixed_aligned + block_table_bytes + plane_align_slack;
    const std::size_t per_slot_kv_budget =
        (per_slot_budget > per_slot_fixed) ? (per_slot_budget - per_slot_fixed) : 0u;
    const std::size_t fit_extra = per_slot_kv_budget / bytes_per_page;
    const int extra_pages = static_cast<int>(
        std::clamp<std::size_t>(fit_extra, static_cast<std::size_t>(min_pages),
                                static_cast<std::size_t>(slot0_pages)));
    return MtpRingSizing{
        .slot0_ctx_tokens = slot0_pages * eff_page,
        .extra_slot_ctx_tokens = extra_pages * eff_page,
        .extra_vram_budget_bytes = extra_budget,
    };
}

struct MtpFootprintSpec {
    int fitted_ctx_tokens = 0;
    int min_ctx_tokens = 16;
    int page_tokens = 16;
    std::size_t bytes_per_page = 0;
    std::size_t fixed_extra_slot_bytes = 0;
    std::size_t page_table_entry_bytes = 0;
    int requested_slots = k_mtp_max_neural_slots;
    std::size_t usable_vram_bytes = 0;
    std::size_t total_vram_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MtpFootprintSpec>);

struct MtpFootprintPlan {
    MtpRingSizing ring{};
    std::size_t slot0_bytes = 0;
    std::size_t extra_slot_bytes = 0;
    int max_neural_slots = 1;
};
static_assert(std::is_trivially_copyable_v<MtpFootprintPlan>);

constexpr MtpFootprintPlan plan_mtp_footprint(const MtpFootprintSpec& in) noexcept {
    const int eff_req = std::clamp(in.requested_slots, 1, k_mtp_max_neural_slots);
    const int extra_slots = std::max(1, eff_req - 1);
    const MtpRingSizing ring = plan_mtp_ring_ctx(
        in.fitted_ctx_tokens, in.min_ctx_tokens, in.page_tokens, in.bytes_per_page,
        in.usable_vram_bytes, in.total_vram_bytes, extra_slots, in.fixed_extra_slot_bytes,
        in.page_table_entry_bytes);
    const int eff_page = in.page_tokens > 0 ? in.page_tokens : 16;
    const int slot0_pages = std::max(1, ring.slot0_ctx_tokens / eff_page);
    const int extra_pages = std::max(1, ring.extra_slot_ctx_tokens / eff_page);
    const std::size_t fixed_aligned =
        in.fixed_extra_slot_bytes > 0
            ? math::align_up(in.fixed_extra_slot_bytes, k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t bt_bytes =
        in.page_table_entry_bytes > 0
            ? math::align_up(static_cast<std::size_t>(slot0_pages) * in.page_table_entry_bytes,
                             k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t slot0_bytes =
        static_cast<std::size_t>(slot0_pages) * in.bytes_per_page + fixed_aligned + bt_bytes +
        4u * k_mtp_pool_align_bytes;
    const std::size_t per_extra =
        static_cast<std::size_t>(extra_pages) * in.bytes_per_page + fixed_aligned + bt_bytes +
        4u * k_mtp_pool_align_bytes;
    return MtpFootprintPlan{
        .ring = ring,
        .slot0_bytes = slot0_bytes,
        .extra_slot_bytes = per_extra,
        .max_neural_slots = eff_req,
    };
}

struct MtpSlotPoolSpec {
    int max_slots = k_mtp_max_neural_slots;
    int min_slots = 2;
    int slot0_ctx_tokens = 4096;
    int extra_slot_ctx_tokens = 4096;
    MtpPlaneBytes slot0_planes{};
    MtpPlaneBytes extra_planes{};
    std::size_t pending_h_bytes = 0;
    std::size_t extra_vram_budget_bytes = 0;
    bool paged_kv = false;
    int kv_page_tokens = 16;
};
static_assert(std::is_trivially_copyable_v<MtpSlotPoolSpec>);

constexpr std::size_t mtp_plane_aligned_bytes(
    const MtpPlaneBytes& planes, std::size_t pending_h_bytes,
    std::size_t align_bytes = k_mtp_pool_align_bytes) noexcept {
    return (planes.k_bytes > 0 ? math::align_up(planes.k_bytes, align_bytes) : std::size_t{0}) +
           (planes.v_bytes > 0 ? math::align_up(planes.v_bytes, align_bytes) : std::size_t{0}) +
           (planes.aux_bytes > 0 ? math::align_up(planes.aux_bytes, align_bytes) : std::size_t{0}) +
           (planes.extra_plane_bytes > 0 ? math::align_up(planes.extra_plane_bytes, align_bytes)
                                         : std::size_t{0}) +
           (pending_h_bytes > 0 ? math::align_up(pending_h_bytes, align_bytes) : std::size_t{0});
}

constexpr std::size_t mtp_extra_slot_bytes(
    const MtpSlotPoolSpec& spec, std::size_t align_bytes = k_mtp_pool_align_bytes) noexcept {
    std::size_t bytes = mtp_plane_aligned_bytes(spec.extra_planes, spec.pending_h_bytes, align_bytes);
    if (spec.paged_kv && spec.kv_page_tokens > 0) {
        const int max_ctx = std::max(spec.slot0_ctx_tokens, spec.extra_slot_ctx_tokens);
        const int max_pages = std::max(1, math::ceil_div(std::max(1, max_ctx), spec.kv_page_tokens));
        bytes += math::align_up(static_cast<std::size_t>(max_pages) * sizeof(int32_t), align_bytes);
    }
    return bytes;
}

constexpr spec::SlotCaps plan_mtp_slot_caps(const MtpSlotPoolSpec& spec, int requested_slots,
                                             std::size_t usable_vram_bytes,
                                             int& out_slot_count) noexcept {
    const int max_slots = std::clamp(spec.max_slots, 1, k_mtp_max_neural_slots);
    const int min_slots = std::clamp(spec.min_slots, 1, max_slots);
    const int target_max =
        (requested_slots > 0) ? std::clamp(requested_slots, 1, max_slots) : max_slots;
    const int floor_slots = std::min(min_slots, target_max);

    const std::size_t per_extra = mtp_extra_slot_bytes(spec);
    int fitted = target_max;
    if (target_max > 1 && per_extra > 0) {
        const std::size_t budget =
            (spec.extra_vram_budget_bytes > 0)
                ? std::min(usable_vram_bytes, spec.extra_vram_budget_bytes)
                : usable_vram_bytes;
        const std::size_t extra_fit = budget / per_extra;
        const std::size_t clamped_extra =
            std::min(extra_fit, static_cast<std::size_t>(target_max - 1));
        fitted = 1 + static_cast<int>(clamped_extra);
    }
    out_slot_count = std::clamp(fitted, floor_slots, target_max);

    spec::SlotCaps caps{};
    caps.max_neural_slots = out_slot_count;
    caps.max_suffix_slots = 0;
    caps.neural_slot_bytes = per_extra;
    return caps;
}

struct MtpWindow {
    int max_ctx = 0;
    int pos_base = 0;

    int cell_of(int abs_pos) const noexcept { return abs_pos - pos_base; }

    bool contains(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return c >= 0 && c < max_ctx;
    }

    int remaining_from(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return (c >= 0 && c < max_ctx) ? (max_ctx - c) : 0;
    }

    void reset() noexcept { pos_base = 0; }

    int reanchor_for_prompt(int start_token_pos, int count) noexcept {
        if (max_ctx <= 0 || count <= 0) return 0;
        const int end_pos = start_token_pos + count - 1;
        if (start_token_pos >= pos_base && end_pos < pos_base + max_ctx) return 0;
        if (count <= max_ctx) {
            pos_base = std::max(0, start_token_pos);
            return 0;
        }
        const int keep = std::max(1, max_ctx / 2);
        const int skip = count - keep;
        pos_base = std::max(0, start_token_pos + skip);
        return skip;
    }

    void reanchor_at(int abs_pos) noexcept { pos_base = std::max(0, abs_pos); }

    std::array<int32_t, 2> encode_meta(int pending_hidden_pos) const noexcept {
        return {pending_hidden_pos, pos_base};
    }

    bool can_adopt_meta(std::span<const int32_t> meta) const noexcept {
        if (max_ctx <= 0 || meta.size() != 2) return false;
        const int pos = meta[0];
        const int base = meta[1];
        if (base < 0) return false;
        if (pos == -1) return base == 0;
        return pos >= base && (pos - base) < max_ctx;
    }

    bool decode_meta(std::span<const int32_t> meta, int& out_pos, int& out_base) const noexcept {
        if (!can_adopt_meta(meta)) return false;
        out_pos = meta[0];
        out_base = meta[1];
        return true;
    }
};

constexpr auto mtp_kv_scratch_probe_tokens(int chunk_cap) noexcept {
    return std::views::iota(1, std::max(0, chunk_cap) + 1);
}

}  // namespace seppia::spec
