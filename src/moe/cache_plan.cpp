#include "moe/cache_plan.h"

#include "core/os.h"
#include "seppia/mem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::moe {
namespace {

constexpr std::array<uint8_t, 8> k_profile_magic = {'S', 'E', 'P', 'E', 'U', 'P', '0', '1'};
constexpr uint32_t k_profile_version = 1;

uint32_t crc32_ieee(std::span<const std::byte> data) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (const std::byte b : data) {
        crc ^= static_cast<uint32_t>(std::to_integer<uint8_t>(b));
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = (crc & 1u) ? 0xFFFFFFFFu : 0u;
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

template <class T>
void append_le(std::vector<std::byte>& out, T v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        out.push_back(static_cast<std::byte>((bits >> (i * 8u)) & 0xFFu));
    }
}

template <class T>
bool read_le(std::span<const std::byte> buf, std::size_t& off, T& out) noexcept {
    if (buf.size() - off < sizeof(T)) return false;
    uint64_t bits = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        bits |= static_cast<uint64_t>(std::to_integer<uint8_t>(buf[off + i])) << (i * 8u);
    }
    off += sizeof(T);
    std::memcpy(&out, &bits, sizeof(T));
    return true;
}

}  // namespace

void finalize_startup_fill_max_slots(std::span<mem::CacheLayer> layers,
                                     std::span<const int> committed_counts) {
    if (layers.size() != committed_counts.size()) {
        throw std::invalid_argument("VMM: startup fill layer count mismatch");
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (committed_counts[i] < layers[i].floor_slots ||
            committed_counts[i] > layers[i].max_slots) {
            throw std::invalid_argument("VMM: committed startup slots outside bounds");
        }
        layers[i].max_slots = committed_counts[i];
    }
}

std::size_t plane_target_bytes(const PlaneSpec& plane, int slots) {
    if (plane.is_fallback) return plane.mapped_bytes;
    if (slots < 0 || plane.fetch_scratch_slots < 0 || plane.max_slots < 0) {
        throw std::invalid_argument("VMM: negative slot count");
    }
    if (plane.stride_bytes == 0) return plane.mapped_bytes;
    const int capped = plane.max_slots > 0 ? std::min(slots, plane.max_slots) : slots;
    const auto count =
        static_cast<std::size_t>(capped) + static_cast<std::size_t>(plane.fetch_scratch_slots);
    const std::size_t bytes = std::max(checked::mul(count, plane.stride_bytes), plane.used_bytes);
    const std::size_t target =
        checked::round_up(bytes, plane.is_fallback ? 1 : plane.granularity_bytes);
    if (target > plane.reserved_bytes) throw std::length_error("VMM: plane exceeds reservation");
    if (target >= plane.mapped_bytes || plane.chunks.empty()) return target;
    std::size_t retained = plane.mapped_bytes;
    for (auto it = plane.chunks.rbegin(); it != plane.chunks.rend(); ++it) {
        if (*it > retained - target) break;
        retained -= *it;
    }
    return retained;
}

std::size_t bytes_to_full_direct(std::span<const PlaneSpec> planes) {
    std::size_t total = 0;
    for (const auto& plane : planes) {
        const std::size_t target = plane_target_bytes(plane, plane.max_slots);
        if (target > plane.mapped_bytes) total = mem::sat_add(total, target - plane.mapped_bytes);
    }
    return total;
}

std::vector<int> fit_cache_prefix(const mem::Snapshot& snapshot, int device,
                                  std::span<const mem::CacheLayer> layers,
                                  std::span<const PlaneSpec> planes) {
    const mem::CacheSchedule schedule(layers);
    const mem::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
    const auto fits_prefix = [&](int n) {
        const auto counts = schedule.prefix(static_cast<std::size_t>(n));
        mem::PhaseCost cost{mem::Phase::fill, 1, {mem::ResourceKind::device, device}};
        for (const auto& plane : planes) {
            const auto idx = plane.layer_index;
            if (idx >= layers.size() || plane.max_slots != layers[idx].max_slots ||
                plane_target_bytes(plane, layers[idx].floor_slots) > plane.mapped_bytes) {
                throw std::logic_error("unbacked expert cache floor");
            }
            const auto target = plane_target_bytes(plane, counts[idx]);
            if (target > plane.mapped_bytes) {
                cost.acquire_bytes = checked::add(cost.acquire_bytes, target - plane.mapped_bytes);
            }
        }
        const auto fit = mem::simulate(snapshot, std::span(&cost, 1));
        if (fit.status == mem::FitStatus::exhausted) return false;
        if (!fit) throw std::runtime_error("invalid expert cache constraints");
        return true;
    };
    const auto best = mem::largest_fitting(std::span(&range, 1), fits_prefix);
    if (!best) throw mem::Exhausted({mem::ResourceKind::device, device}, "expert cache floor");
    return schedule.prefix(static_cast<std::size_t>(*best));
}

BorrowPlan plan_borrow_counts(std::span<const mem::CacheLayer> layers,
                                     std::span<const int> live,
                                     std::span<const PlaneSpec> planes,
                                     std::size_t need_bytes) {
    BorrowPlan out{};
    out.counts.assign(live.begin(), live.end());
    if (need_bytes == 0 || layers.empty() || planes.empty()) return out;
    if (layers.size() != live.size()) throw std::logic_error("incomplete cache counts");

    std::size_t live_prefix = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (live[i] < layers[i].floor_slots || live[i] > layers[i].max_slots) {
            throw std::logic_error("cache occupancy outside admitted bounds");
        }
        live_prefix = checked::add(live_prefix, live[i] - layers[i].floor_slots);
    }
    if (live_prefix == 0) return out;

    const mem::CacheSchedule schedule(layers);
    const auto freed_for_counts = [&](std::span<const int> counts) {
        std::size_t freed = 0;
        for (const auto& plane : planes) {
            if (plane.is_fallback) continue;
            const std::size_t target = plane_target_bytes(plane, counts[plane.layer_index]);
            if (target < plane.mapped_bytes) freed = checked::add(freed, plane.mapped_bytes - target);
        }
        return freed;
    };

    const mem::Interval range{0, checked::narrow<int>(live_prefix), true};
    const auto fits = [&](int prefix) {
        return freed_for_counts(schedule.prefix(static_cast<std::size_t>(prefix))) >= need_bytes;
    };
    const auto best = mem::largest_fitting(std::span(&range, 1), fits);
    out.counts = schedule.prefix(best ? static_cast<std::size_t>(*best) : std::size_t{0});
    out.freed_bytes = freed_for_counts(out.counts);
    return out;
}

std::vector<int> plan_restore_counts(std::span<const mem::CacheLayer> layers,
                                         std::span<const int> live,
                                         std::span<const int> desired,
                                         std::span<const PlaneSpec> planes,
                                         std::size_t initial_vmm_bytes,
                                         std::size_t target_lent_bytes) {
    if (layers.size() != live.size() || layers.size() != desired.size()) {
        throw std::logic_error("incomplete restore cache counts");
    }
    std::vector<mem::CacheLayer> capped(layers.begin(), layers.end());
    std::vector<int> out(live.begin(), live.end());
    if (layers.empty()) return out;
    for (std::size_t i = 0; i < capped.size(); ++i) {
        capped[i].max_slots = std::max(capped[i].floor_slots, std::min(capped[i].max_slots, desired[i]));
        out[i] = std::min(out[i], capped[i].max_slots);
    }
    if (target_lent_bytes == 0) {
        for (std::size_t i = 0; i < capped.size(); ++i) out[i] = capped[i].max_slots;
        return out;
    }
    const mem::CacheSchedule schedule(capped);
    const std::size_t max_bytes = mem::sat_sub(initial_vmm_bytes, target_lent_bytes);
    const auto mapped_for = [&](std::span<const int> counts) {
        std::size_t total = 0;
        for (const auto& plane : planes) {
            if (plane.is_fallback) continue;
            total = checked::add(total, plane_target_bytes(plane, counts[plane.layer_index]));
        }
        return total;
    };
    const mem::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
    const auto fits = [&](int prefix) {
        return mapped_for(schedule.prefix(static_cast<std::size_t>(prefix))) <= max_bytes;
    };
    const auto best = mem::largest_fitting(std::span(&range, 1), fits);
    const auto target = schedule.prefix(static_cast<std::size_t>(best.value_or(0)));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = std::max(out[i], target[i]);
    return out;
}

SpillStats summarize_spill_stats_plan(const CacheSnapshot& cache,
                                      const SpillStats* spill_moe_stats,
                                      const mem::MemoryPlan& plan) noexcept {
    int elastic = 0;
    int planned_spilled = 0;
    for (const mem::LayerExpertPlan& lp : plan.expert_layers) {
        if (lp.is_elastic) ++elastic;
        else if (lp.peer_vram_slots == 0 && (lp.ram_slots > 0 || lp.nvme_slots > 0)) ++planned_spilled;
    }
    if (spill_moe_stats != nullptr) {
        SpillStats s = *spill_moe_stats;
        s.elastic_layers = elastic;
        return s;
    }
    SpillStats s{};
    const bool cache_spilled = plan.has_spilled_experts || cache.is_degraded;
    s.is_active = cache_spilled;
    s.mode = SpillMode::gpu;
    s.elastic_layers = elastic;
    if (cache.is_degraded) {
        s.spilled_layers = std::max(planned_spilled, cache.table_count);
    } else if (plan.has_spilled_experts) {
        s.spilled_layers = planned_spilled > 0 ? planned_spilled : cache.table_count;
    }
    if (cache.has_planes || cache.table_count > 0) {
        s.min_layer_live_slots = cache.live_slots;
        s.max_layer_slots = cache.max_slots;
        s.direct_experts = cache.direct_experts;
    }
    if (s.is_active) {
        s.off_gpu_expert_bytes = cache.off_gpu_expert_bytes > 0 ? cache.off_gpu_expert_bytes
                                                                : plan.expert_disjoint_host_bytes;
    }
    return s;
}

ExpertTierSchedule::ExpertTierSchedule(std::span<const int> experts_per_layer, uint64_t model_hash) {
    reset(experts_per_layer, model_hash);
}

void ExpertTierSchedule::reset(std::span<const int> experts_per_layer, uint64_t model_hash) {
    std::lock_guard lock(mu_);
    model_hash_ = model_hash;
    total_tokens_ = 0;
    swap_state_ = SwapState::idle;
    vmm_reclaim_active_ = false;
    layers_.clear();
    layers_.reserve(experts_per_layer.size());
    for (int count : experts_per_layer) {
        if (count <= 0 || static_cast<uint32_t>(count) > k_max_profile_experts) {
            throw std::invalid_argument("ExpertTierSchedule::reset: expert count out of range");
        }
        LayerEma le;
        le.ema_short.assign(static_cast<std::size_t>(count), 0.0f);
        le.ema_long.assign(static_cast<std::size_t>(count), 0.0f);
        layers_.push_back(std::move(le));
    }
}

void ExpertTierSchedule::record_hits(int layer, std::span<const int32_t> expert_ids,
                                     uint64_t tokens) {
    std::lock_guard lock(mu_);
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) return;
    LayerEma& le = layers_[static_cast<std::size_t>(layer)];
    const float fs = static_cast<float>(
        tokens == 1 ? k_ema_decay_short : std::pow(k_ema_decay_short, static_cast<double>(tokens)));
    const float fl = static_cast<float>(
        tokens == 1 ? k_ema_decay_long : std::pow(k_ema_decay_long, static_cast<double>(tokens)));
    const float inc_s = static_cast<float>(1.0 - k_ema_decay_short);
    const float inc_l = static_cast<float>(1.0 - k_ema_decay_long);
    for (float& v : le.ema_short) v *= fs;
    for (float& v : le.ema_long) v *= fl;
    for (int32_t id : expert_ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < le.ema_short.size()) {
            le.ema_short[static_cast<std::size_t>(id)] += inc_s;
            le.ema_long[static_cast<std::size_t>(id)] += inc_l;
        }
    }
    if (layer == 0) total_tokens_ += tokens;
}

float ExpertTierSchedule::combined_score(int layer, int expert) const {
    std::lock_guard lock(mu_);
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) return 0.0f;
    const LayerEma& le = layers_[static_cast<std::size_t>(layer)];
    if (expert < 0 || static_cast<std::size_t>(expert) >= le.ema_short.size()) return 0.0f;
    const auto idx = static_cast<std::size_t>(expert);
    return 0.65f * le.ema_short[idx] + 0.35f * le.ema_long[idx];
}

uint64_t ExpertTierSchedule::total_tokens() const noexcept {
    std::lock_guard lock(mu_);
    return total_tokens_;
}

// dead-wiring-ok: renamed existing public tier API exercised by tests
std::vector<ExpertSwapCandidate> ExpertTierSchedule::pick_swaps(
    int layer, std::span<const uint8_t> is_resident, int max_swaps, int active_rows) const {
    std::lock_guard lock(mu_);
    if (max_swaps <= 0 || layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) return {};
    const LayerEma& le = layers_[static_cast<std::size_t>(layer)];
    if (is_resident.size() != le.ema_short.size()) return {};

    std::vector<std::pair<float, int>> cold_res;
    std::vector<std::pair<float, int>> hot_off;
    for (std::size_t e = 0; e < le.ema_short.size(); ++e) {
        const float score = 0.65f * le.ema_short[e] + 0.35f * le.ema_long[e];
        if (is_resident[e] != 0) cold_res.emplace_back(score, static_cast<int>(e));
        else hot_off.emplace_back(score, static_cast<int>(e));
    }
    std::sort(cold_res.begin(), cold_res.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first < b.first : a.second < b.second;
    });
    std::sort(hot_off.begin(), hot_off.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });

    const std::size_t limit =
        std::min({static_cast<std::size_t>(max_swaps), cold_res.size(), hot_off.size()});
    std::vector<ExpertSwapCandidate> out;
    out.reserve(limit);
    for (std::size_t i = 0; i < limit; ++i) {
        const float delta = hot_off[i].first - cold_res[i].first;
        if (delta <= 0.0f) break;
        out.push_back(ExpertSwapCandidate{
            .layer = layer,
            .promote_expert = hot_off[i].second,
            .demote_expert = cold_res[i].second,
            .active_rows = active_rows,
            .score_delta = delta,
        });
    }
    return out;
}

SwapState ExpertTierSchedule::swap_state() const noexcept {
    std::lock_guard lock(mu_);
    return swap_state_;
}

// dead-wiring-ok: renamed existing public tier API exercised by tests
bool ExpertTierSchedule::try_start_swap() {
    std::lock_guard lock(mu_);
    if (vmm_reclaim_active_ || swap_state_ != SwapState::idle) return false;
    swap_state_ = SwapState::usage_in_flight;
    return true;
}

bool ExpertTierSchedule::advance_swap(SwapState expected, SwapState next) {
    std::lock_guard lock(mu_);
    if (vmm_reclaim_active_ || swap_state_ != expected) return false;
    swap_state_ = next;
    return true;
}

void ExpertTierSchedule::unwind_swap() noexcept {
    std::lock_guard lock(mu_);
    swap_state_ = SwapState::idle;
}

bool ExpertTierSchedule::start_vmm_reclaim() {
    std::lock_guard lock(mu_);
    if (vmm_reclaim_active_) return false;
    vmm_reclaim_active_ = true;
    swap_state_ = SwapState::idle;
    return true;
}

void ExpertTierSchedule::end_vmm_reclaim() noexcept {
    std::lock_guard lock(mu_);
    vmm_reclaim_active_ = false;
}

bool ExpertTierSchedule::is_vmm_reclaim_active() const noexcept {
    std::lock_guard lock(mu_);
    return vmm_reclaim_active_;
}

ExpertUsageProfile ExpertTierSchedule::snapshot_profile() const {
    std::lock_guard lock(mu_);
    ExpertUsageProfile prof{};
    prof.model_hash = model_hash_;
    prof.total_tokens = total_tokens_;
    prof.scores.resize(layers_.size());
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const LayerEma& le = layers_[l];
        prof.scores[l].resize(le.ema_short.size());
        for (std::size_t e = 0; e < le.ema_short.size(); ++e) {
            prof.scores[l][e] = 0.65f * le.ema_short[e] + 0.35f * le.ema_long[e];
        }
    }
    return prof;
}

void ExpertTierSchedule::apply_profile(const ExpertUsageProfile& profile) {
    std::lock_guard lock(mu_);
    if (profile.model_hash != model_hash_ || profile.scores.size() != layers_.size()) {
        throw std::invalid_argument("ExpertTierSchedule::apply_profile: hash or layer mismatch");
    }
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        if (profile.scores[l].size() != layers_[l].ema_short.size()) {
            throw std::invalid_argument("ExpertTierSchedule::apply_profile: expert count mismatch");
        }
        for (float v : profile.scores[l]) {
            if (!std::isfinite(v) || v < 0.0f) {
                throw std::invalid_argument(
                    "ExpertTierSchedule::apply_profile: non-finite or negative score");
            }
        }
    }
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        layers_[l].ema_short = profile.scores[l];
        layers_[l].ema_long = profile.scores[l];
    }
    total_tokens_ = profile.total_tokens;
}

std::vector<ExpertSwapCandidate> bus_by_rows(std::span<const ExpertSwapCandidate> candidates) {
    std::vector<ExpertSwapCandidate> out(candidates.begin(), candidates.end());
    std::stable_sort(out.begin(), out.end(),
                     [](const ExpertSwapCandidate& a, const ExpertSwapCandidate& b) {
                         if (a.active_rows != b.active_rows) return a.active_rows > b.active_rows;
                         if (a.score_delta != b.score_delta) return a.score_delta > b.score_delta;
                         return a.layer < b.layer;
                     });
    return out;
}

std::vector<int> compute_size_class_floor(std::span<const SizeClassFloorInput> layers,
                                          std::size_t budget_bytes) {
    std::vector<int> slots(layers.size(), 0);
    std::map<uint16_t, std::vector<std::size_t>> classes;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].max_extra_slots > 0 && layers[i].slab_bytes > 0) {
            classes[layers[i].size_class_id].push_back(i);
        }
    }
    std::size_t rem = budget_bytes;
    for (const auto& [cls, members] : classes) {
        (void)cls;
        std::size_t cost = 0;
        bool overflow = false;
        for (std::size_t idx : members) {
            if (layers[idx].slab_bytes > std::numeric_limits<std::size_t>::max() - cost) {
                overflow = true;
                break;
            }
            cost += layers[idx].slab_bytes;
        }
        if (!overflow && cost <= rem) {
            for (std::size_t idx : members) slots[idx] = 1;
            rem -= cost;
        }
    }
    return slots;
}

bool save_usage_profile(const std::filesystem::path& path, const ExpertUsageProfile& profile) {
    if (profile.total_tokens < k_min_profile_tokens) return false;
    if (profile.scores.empty() || profile.scores.size() > k_max_profile_layers) {
        throw std::invalid_argument("save_usage_profile: invalid layer count");
    }

    std::vector<std::byte> payload;
    payload.reserve(32 + profile.scores.size() * 256);
    for (uint8_t b : k_profile_magic) payload.push_back(static_cast<std::byte>(b));
    append_le<uint32_t>(payload, k_profile_version);
    append_le<uint64_t>(payload, profile.model_hash);
    append_le<uint32_t>(payload, static_cast<uint32_t>(profile.scores.size()));
    append_le<uint64_t>(payload, profile.total_tokens);

    for (const std::vector<float>& row : profile.scores) {
        if (row.empty() || row.size() > k_max_profile_experts) {
            throw std::invalid_argument("save_usage_profile: invalid expert count");
        }
        append_le<uint32_t>(payload, static_cast<uint32_t>(row.size()));
        for (float v : row) {
            if (!std::isfinite(v) || v < 0.0f) {
                throw std::invalid_argument("save_usage_profile: non-finite or negative score");
            }
            append_le<float>(payload, v);
        }
    }
    append_le<uint32_t>(payload, crc32_ieee(payload));

    const std::filesystem::path tmp_path = os::unique_temp_path(path);
    std::FILE* fp = os::open_file_write(tmp_path);
    if (fp == nullptr) {
        throw std::runtime_error("save_usage_profile: failed to open temp file " +
                                 os::path_utf8(tmp_path));
    }
    os::AtomicFile out(tmp_path, fp);
    if (std::fwrite(payload.data(), 1, payload.size(), out.file()) != payload.size()) {
        throw std::runtime_error("save_usage_profile: fwrite failed");
    }
    if (std::fflush(out.file()) != 0) throw std::runtime_error("save_usage_profile: fflush failed");
    out.commit(path);
    return true;
}

ExpertUsageProfile load_usage_profile(const std::filesystem::path& path,
                                      uint64_t expected_model_hash,
                                      std::span<const int> expected_experts_per_layer) {
    const std::vector<std::byte> raw = os::read_file(path);
    constexpr std::size_t k_header_bytes = 8 + 4 + 8 + 4 + 8;
    constexpr std::size_t k_crc_bytes = 4;
    if (raw.size() < k_header_bytes + k_crc_bytes) {
        throw std::runtime_error("load_usage_profile: truncated profile");
    }
    for (std::size_t i = 0; i < k_profile_magic.size(); ++i) {
        if (std::to_integer<uint8_t>(raw[i]) != k_profile_magic[i]) {
            throw std::runtime_error("load_usage_profile: bad magic");
        }
    }
    const std::span<const std::byte> body(raw.data(), raw.size() - k_crc_bytes);
    std::size_t crc_off = raw.size() - k_crc_bytes;
    uint32_t stored_crc = 0;
    if (!read_le<uint32_t>(raw, crc_off, stored_crc) || stored_crc != crc32_ieee(body)) {
        throw std::runtime_error("load_usage_profile: CRC32 mismatch");
    }

    std::size_t off = k_profile_magic.size();
    uint32_t version = 0;
    uint64_t model_hash = 0;
    uint32_t num_layers = 0;
    uint64_t total_tokens = 0;
    if (!read_le<uint32_t>(body, off, version) || !read_le<uint64_t>(body, off, model_hash) ||
        !read_le<uint32_t>(body, off, num_layers) || !read_le<uint64_t>(body, off, total_tokens)) {
        throw std::runtime_error("load_usage_profile: corrupt header");
    }
    if (version != k_profile_version) {
        throw std::runtime_error("load_usage_profile: unsupported version");
    }
    if (model_hash != expected_model_hash) {
        throw std::runtime_error("load_usage_profile: model_hash mismatch");
    }
    if (num_layers == 0 || num_layers > k_max_profile_layers) {
        throw std::runtime_error("load_usage_profile: num_layers out of bounds");
    }
    if (!expected_experts_per_layer.empty() &&
        static_cast<std::size_t>(num_layers) != expected_experts_per_layer.size()) {
        throw std::runtime_error("load_usage_profile: layer count mismatch");
    }

    ExpertUsageProfile prof{};
    prof.model_hash = model_hash;
    prof.total_tokens = total_tokens;
    prof.scores.resize(num_layers);
    for (uint32_t l = 0; l < num_layers; ++l) {
        uint32_t num_experts = 0;
        if (!read_le<uint32_t>(body, off, num_experts)) {
            throw std::runtime_error("load_usage_profile: truncated layer header");
        }
        if (num_experts == 0 || num_experts > k_max_profile_experts) {
            throw std::runtime_error("load_usage_profile: expert count out of bounds");
        }
        if (!expected_experts_per_layer.empty() &&
            static_cast<int>(num_experts) != expected_experts_per_layer[l]) {
            throw std::runtime_error("load_usage_profile: expert count mismatch on layer " +
                                     std::to_string(l));
        }
        if (body.size() - off < static_cast<std::size_t>(num_experts) * sizeof(float)) {
            throw std::runtime_error("load_usage_profile: truncated layer payload");
        }
        prof.scores[l].resize(num_experts);
        for (uint32_t e = 0; e < num_experts; ++e) {
            float val = 0.0f;
            if (!read_le<float>(body, off, val) || !std::isfinite(val) || val < 0.0f) {
                throw std::runtime_error("load_usage_profile: invalid score value");
            }
            prof.scores[l][e] = val;
        }
    }
    if (off != body.size()) {
        throw std::runtime_error("load_usage_profile: trailing bytes after payload");
    }
    return prof;
}

}  // namespace seppia::moe
