#include "engine/plan.h"

#include "core/math.h"
#include "models/common/model.h"
#include "models/common/spec/policy.h"
#include "gpu/placement.h"
#include "gpu/layout.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace seppia::plan {
namespace {

constexpr int k_default_mixed_itl_ms = 100;
constexpr int k_min_explicit_itl_chunk_tokens = 128;
constexpr int k_min_auto_itl_chunk_tokens = 256;
constexpr int k_cold_start_mixed_chunk_tokens = 512;
constexpr int k_itl_chunk_align_tokens = 128;

}  // namespace

models::PoolConfig target_pool(const models::BatchSpec& limits, const draft::SlotCaps& caps,
                               const gpu::MemoryPlan& layout, const Options& options,
                               int prefill_chunk_tokens,
                               const std::function<bool(const models::PoolConfig&)>& accepts,
                               bool prepare_only) {
    if (options.max_batch_slots < 0) {
        throw std::invalid_argument("invalid target pool dimensions");
    }
    const gpu::PoolLimits pool_limits = gpu::build_pool_limits(gpu::PoolLimitsInput{
        .max_slots = limits.max_slots,
        .recommended_max_slots = limits.recommended_max_slots,
        .checkpoint_slots = limits.checkpoint_slots,
        .max_spec_verify_rows =
            std::min(limits.max_spec_verify_rows, draft::k_batch_max_verify_rows),
        .requested_max_batch_slots = options.max_batch_slots,
        .requested_checkpoint_slots = options.checkpoint_slots,
        .cache_isolation_enabled = options.cache_isolation != tier::CacheIsolation::off,
        .use_multi_slot_spec = options.use_multi_slot_spec,
        .max_neural_slots = caps.max_neural_slots,
        .max_suffix_slots = caps.max_suffix_slots,
        .auto_expand_slots = static_cast<bool>(accepts) && options.max_batch_slots == 0,
    });
    return gpu::select_pool(pool_limits, layout, prefill_chunk_tokens, accepts, prepare_only);
}

int reconcile_post_capture_pages(const PostCaptureReconcileInput& in) noexcept {
    const int floor_pages = std::max(1, in.initial_mapped_pages);
    if (!in.is_auto_ctx || in.planned_reserved_pages <= floor_pages) {
        return in.planned_reserved_pages;
    }
    std::size_t raw_free = vram::sat_sub(in.free_vram_bytes, in.steady_floor_bytes);
    if (in.cap_bytes.has_value()) {
        const std::size_t cap_headroom = vram::sat_sub(*in.cap_bytes, in.observed_used_bytes);
        raw_free = std::min(raw_free, cap_headroom);
    }
    if (in.is_wddm) {
        constexpr std::size_t k_wddm_cushion_bytes = std::size_t{64} << 20;
        raw_free = vram::sat_sub(raw_free, k_wddm_cushion_bytes);
    }
    const std::size_t avail_vram = vram::sat_add(raw_free, in.elastic_reclaimable_bytes);
    const std::size_t eff_gran =
        std::max(in.vmm_granularity_bytes, in.kv_layout.vmm_grow_chunk_bytes);

    auto extent_vram = [&](int pages) noexcept -> std::optional<std::size_t> {
        return in.uses_kv_resident ? in.kv_layout.index_plane_extent(pages, eff_gran)
                                   : in.kv_layout.extent(pages, eff_gran);
    };
    const auto base_vram = extent_vram(floor_pages);
    if (!base_vram.has_value()) return floor_pages;

    std::optional<std::size_t> base_host = std::nullopt;
    if (in.uses_kv_resident) {
        base_host = in.kv_layout.kv_planes_extent(floor_pages, 0);
        if (!base_host.has_value()) return floor_pages;
    }

    auto fits = [&](int pages) noexcept -> bool {
        const auto next_vram = extent_vram(pages);
        if (!next_vram.has_value()) return false;
        const std::size_t delta_vram = vram::sat_sub(*next_vram, *base_vram);
        if (delta_vram > avail_vram) return false;
        if (in.uses_kv_resident) {
            const auto next_host = in.kv_layout.kv_planes_extent(pages, 0);
            if (!next_host.has_value()) return false;
            const std::size_t delta_host = vram::sat_sub(*next_host, *base_host);
            if (delta_host > in.host_pin_headroom_bytes) return false;
        }
        return true;
    };

    if (fits(in.planned_reserved_pages)) return in.planned_reserved_pages;
    int lo = floor_pages;
    int hi = in.planned_reserved_pages;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

void validate_bound_pool(const models::ModelRuntime& runtime, const draft::Drafter* drafter,
                         const models::PoolConfig& pool) {
    const auto bound = runtime.batch_spec();
    const auto draft = drafter ? drafter->slot_caps() : draft::SlotCaps{};
    const int chunk = runtime.effective_prefill_chunk_tokens();
    if (bound.max_slots != pool.max_slots || bound.max_kv_pages != pool.reserved_kv_pages ||
        bound.mapped_kv_pages != pool.initial_kv_pages ||
        bound.checkpoint_slots != pool.checkpoint_slots ||
        bound.max_spec_verify_rows < pool.max_spec_verify_rows ||
        draft.max_neural_slots < pool.neural_slots || draft.max_suffix_slots < pool.suffix_slots ||
        (chunk && chunk < pool.prefill_chunk_tokens)) {
        throw std::logic_error(
            "bound capacity differs from selected pool: slots=" + std::to_string(bound.max_slots) +
            "/" + std::to_string(pool.max_slots) +
            " reserved_kv=" + std::to_string(bound.max_kv_pages) + "/" +
            std::to_string(pool.reserved_kv_pages) +
            " mapped_kv=" + std::to_string(bound.mapped_kv_pages) + "/" +
            std::to_string(pool.initial_kv_pages) +
            " ckpt=" + std::to_string(bound.checkpoint_slots) + "/" +
            std::to_string(pool.checkpoint_slots) +
            " verify_rows=" + std::to_string(bound.max_spec_verify_rows) + "/" +
            std::to_string(pool.max_spec_verify_rows) +
            " neural=" + std::to_string(draft.max_neural_slots) + "/" +
            std::to_string(pool.neural_slots) +
            " suffix=" + std::to_string(draft.max_suffix_slots) + "/" +
            std::to_string(pool.suffix_slots) +
            " chunk=" + std::to_string(chunk) + "/" + std::to_string(pool.prefill_chunk_tokens));
    }
}

void bind_pool(models::ModelRuntime& runtime, draft::Drafter* drafter, const models::PoolConfig& pool) {
    const auto limits = runtime.batch_spec();
    if (const char* reason = models::validate_batch_spec(limits)) {
        throw std::invalid_argument(reason);
    }
    const auto draft = drafter ? drafter->slot_caps() : draft::SlotCaps{};
    if (pool.max_slots < 1 || pool.max_slots > limits.max_slots ||
        pool.checkpoint_slots < 0 || pool.checkpoint_slots > limits.checkpoint_slots ||
        pool.max_spec_verify_rows < 0 || pool.max_spec_verify_rows > limits.max_spec_verify_rows ||
        pool.neural_slots < 0 || pool.neural_slots > std::min(pool.max_slots, draft.max_neural_slots) ||
        pool.suffix_slots < 0 || pool.suffix_slots > std::min(pool.max_slots, draft.max_suffix_slots) ||
        pool.ctx_tokens < 1 || pool.prefill_chunk_tokens < 1 ||
        pool.initial_kv_pages < 1 || pool.initial_kv_pages > pool.reserved_kv_pages ||
        math::ceil_div(pool.ctx_tokens, limits.page_tokens) != pool.reserved_kv_pages) {
        throw std::logic_error("selected pool exceeds owner capacity");
    }
    runtime.init_batch_pool(pool);
    if (drafter) drafter->init_slots(pool.neural_slots, pool.suffix_slots, runtime.stream());
    validate_bound_pool(runtime, drafter, pool);
}

void validate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
              int max_ctx_tokens, int prefill_chunk_tokens, bool has_vision,
              const image::GridSpec& vision_grid, bool supports_logprobs,
              bool allow_sliced_vision) {
    if (prompt.ids.empty()) {
        throw std::invalid_argument("plan::validate: prompt is empty");
    }
    if (max_new_tokens < 0) {
        throw std::invalid_argument("plan::validate: max_new_tokens must be non-negative");
    }
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt_tokens >= max_ctx_tokens) {
        throw std::invalid_argument("plan::validate: prompt of " + std::to_string(prompt_tokens) +
                                    " tokens does not fit max_ctx " +
                                    std::to_string(max_ctx_tokens));
    }
    if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0f) {
        throw std::invalid_argument("plan::validate: temperature must be finite and >= 0");
    }
    if (!std::isfinite(sampling.top_p) || sampling.top_p <= 0.0f || sampling.top_p > 1.0f) {
        throw std::invalid_argument("plan::validate: top_p must be in (0, 1]");
    }
    if (!std::isfinite(sampling.min_p) || sampling.min_p < 0.0f || sampling.min_p > 1.0f) {
        throw std::invalid_argument("plan::validate: min_p must be in [0, 1]");
    }
    if (sampling.logprobs && !supports_logprobs) {
        throw std::invalid_argument("plan::validate: logprobs is not supported by this model");
    }

    if (!prompt.images.empty() && !has_vision) {
        throw std::invalid_argument("plan::validate: prompt has images but vision is disabled");
    }
    int64_t prev_end = 0;
    int64_t total_img_tokens = 0;
    for (const PromptImage& img : prompt.images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 ||
            img.rgb->size() != static_cast<std::size_t>(img.height_px) *
                                   static_cast<std::size_t>(img.width_px) * 3) {
            throw std::invalid_argument("plan::validate: invalid prompt image dimensions");
        }
        const int img_toks = vision_grid.tokens(img.height_px, img.width_px);
        if (img_toks <= 0) {
            throw std::invalid_argument("plan::validate: invalid prompt image token count");
        }
        if (!allow_sliced_vision && prefill_chunk_tokens > 0 && img_toks > prefill_chunk_tokens) {
            throw std::invalid_argument(
                "plan::validate: single prompt image exceeds prefill_chunk_tokens");
        }
        if (img.token_pos < prev_end || static_cast<int64_t>(img.token_pos) + img_toks > prompt_tokens) {
            throw std::invalid_argument("plan::validate: prompt images overlap or out of bounds");
        }
        prev_end = static_cast<int64_t>(img.token_pos) + img_toks;
        total_img_tokens += img_toks;
    }

    int64_t negative_count = 0;
    for (int32_t id : prompt.ids) {
        if (id < 0) ++negative_count;
    }
    bool covered = (negative_count == total_img_tokens);
    for (const PromptImage& img : prompt.images) {
        const int img_toks = vision_grid.tokens(img.height_px, img.width_px);
        for (int k = 0; covered && k < img_toks; ++k) {
            covered = prompt.ids[static_cast<std::size_t>(img.token_pos + k)] < 0;
        }
    }
    if (!covered) {
        throw std::invalid_argument(
            "plan::validate: negative token ids do not match prompt image spans");
    }
}

bool can_admit(const KvPoolStats& stats, int page_tokens, int unmatched_tokens, int headroom_tokens,
               double max_active_kv_ratio, int active_pending_pages,
               int newly_pinned_pages) noexcept {
    if (stats.active_slots >= stats.max_slots || page_tokens <= 0) return false;
    const int64_t pending_pages = std::max<int64_t>(0, active_pending_pages);
    const int64_t pin_pages = std::max<int64_t>(0, newly_pinned_pages);
    const int64_t unmatched_clamped = static_cast<int64_t>(std::max(0, unmatched_tokens));
    const int64_t headroom_clamped = static_cast<int64_t>(std::max(0, headroom_tokens));
    const int64_t incoming_pages =
        math::ceil_div(unmatched_clamped, static_cast<int64_t>(page_tokens));
    const int64_t need_pages =
        pending_pages + pin_pages +
        math::ceil_div(unmatched_clamped + headroom_clamped, static_cast<int64_t>(page_tokens));
    const int64_t avail_pages =
        static_cast<int64_t>(stats.free_pages) + static_cast<int64_t>(stats.evictable_unpinned_pages());
    if (avail_pages < need_pages) return false;
    if (stats.active_slots > 0 && stats.mapped_pages > 0) {
        const int64_t projected_active_pages =
            static_cast<int64_t>(stats.active_pages) + pending_pages + pin_pages + incoming_pages;
        const double ratio =
            static_cast<double>(projected_active_pages) / static_cast<double>(stats.mapped_pages);
        if (ratio >= max_active_kv_ratio) return false;
    }
    return true;
}

int32_t slot(int max_slots, std::span<const bool> slot_occupied) noexcept {
    const int n = std::min(max_slots, static_cast<int>(slot_occupied.size()));
    for (int i = 0; i < n; ++i) {
        if (!slot_occupied[static_cast<std::size_t>(i)]) return i;
    }
    return -1;
}

int chunk_tokens(const ChunkInput& in) noexcept {
    const int rem = in.prompt_tokens - in.start_pos;
    if (rem <= 0) return 0;
    const int base_cap = std::max(1, in.prefill_chunk_tokens);
    int cap = base_cap;
    if (in.active_decode_slots >= 1) {
        const int eff_itl_ms = in.itl_target_ms > 0 ? in.itl_target_ms : k_default_mixed_itl_ms;
        const int min_chunk =
            in.itl_target_ms > 0 ? k_min_explicit_itl_chunk_tokens : k_min_auto_itl_chunk_tokens;
        if (std::isfinite(in.measured_prefill_tok_s) && in.measured_prefill_tok_s > 0.0) {
            const double raw_d =
                (static_cast<double>(eff_itl_ms) * in.measured_prefill_tok_s) / 1000.0;
            const int raw = std::isfinite(raw_d)
                                ? static_cast<int>(std::clamp(raw_d, 0.0,
                                                              static_cast<double>(base_cap)))
                                : base_cap;
            const int aligned = (raw / k_itl_chunk_align_tokens) * k_itl_chunk_align_tokens;
            cap = std::clamp(aligned, std::min(min_chunk, base_cap), base_cap);
        } else {
            cap = std::min(base_cap, k_cold_start_mixed_chunk_tokens);
        }
    }

    int end = std::min(in.prompt_tokens, in.start_pos + cap);
    for (const PromptImage& img : in.images) {
        const int img_toks = in.vision_grid.tokens(img.height_px, img.width_px);
        if (img_toks <= 0) continue;
        const int img_start = img.token_pos;
        const int img_end = img.token_pos + img_toks;
        if (img_start < end && end < img_end) {
            if (in.allow_sliced_vision) {
                if (img_toks <= cap) {
                    if (img_start > in.start_pos) {
                        end = img_start;
                    } else {
                        end = std::min(in.prompt_tokens, img_end);
                    }
                }
            } else if (img_start > in.start_pos) {
                end = img_start;
            } else {
                end = std::min(in.prompt_tokens, img_end);
            }
            break;
        }
    }
    return std::max(1, end - in.start_pos);
}

int snap_split_before_images(int split_pos, int align_tokens,
                             std::span<const PromptImage> images,
                             const image::GridSpec& vision_grid,
                             bool allow_sliced_vision) noexcept {
    if (align_tokens <= 0 || split_pos <= 0) return 0;
    int snapped = (split_pos / align_tokens) * align_tokens;
    if (allow_sliced_vision || images.empty() || snapped <= 0) return snapped;
    for (;;) {
        bool adjusted = false;
        for (const PromptImage& img : images) {
            const int img_toks = vision_grid.tokens(img.height_px, img.width_px);
            if (img_toks <= 0) continue;
            const int img_start = img.token_pos;
            const int img_end = img_start + img_toks;
            if (img_start < snapped && snapped < img_end) {
                snapped = img_start > 0 ? (img_start / align_tokens) * align_tokens : 0;
                adjusted = true;
                break;
            }
        }
        if (!adjusted || snapped <= 0) break;
    }
    return snapped;
}

bool should_yield(int active_remaining_tokens, int waiting_min_tokens, int yields_so_far,
                  int max_yields) noexcept {
    if (yields_so_far >= max_yields) return false;
    if (active_remaining_tokens <= 0 || waiting_min_tokens <= 0) return false;
    return waiting_min_tokens * 2 < active_remaining_tokens;
}

int32_t victim(std::span<const KvSlotSnapshot> active_slots) noexcept {
    if (active_slots.size() <= 1) return -1;
    int32_t newest_slot = -1;
    uint64_t newest_order = 0;
    for (const KvSlotSnapshot& s : active_slots) {
        if (newest_slot < 0 || s.admit_order > newest_order) {
            newest_slot = s.slot_id;
            newest_order = s.admit_order;
        }
    }
    return newest_slot;
}

std::vector<int32_t> resume_penalties(std::span<const int32_t> prompt_ids,
                                      std::span<const int32_t> committed_gen,
                                      int repeat_last_n) {
    std::vector<int32_t> out;
    if (repeat_last_n == -1) {
        out.reserve(prompt_ids.size() + committed_gen.size());
        out.insert(out.end(), prompt_ids.begin(), prompt_ids.end());
        out.insert(out.end(), committed_gen.begin(), committed_gen.end());
    } else if (repeat_last_n == 0) {
        out.assign(committed_gen.begin(), committed_gen.end());
    } else if (repeat_last_n > 0) {
        const std::size_t keep =
            std::min(committed_gen.size(), static_cast<std::size_t>(repeat_last_n));
        out.assign(committed_gen.end() - static_cast<std::ptrdiff_t>(keep), committed_gen.end());
    }
    return out;
}

}  // namespace seppia::plan

namespace seppia::engine {

std::size_t compute_steady_vram_floor(bool is_wddm, std::size_t vram_bytes,
                                      std::optional<std::size_t> explicit_reserve_bytes) noexcept {
    return vram::steady_floor_bytes(is_wddm, vram_bytes, explicit_reserve_bytes);
}

}  // namespace seppia::engine
