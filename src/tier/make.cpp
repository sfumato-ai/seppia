#include "seppia/tier.h"

#include "cuda/check.h"
#include "core/log.h"
#include "cuda/buffer.h"
#include "cuda/probe.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/pinned_ring.h"
#include "cuda/stream.h"
#include "seppia/mem.h"
#include "tier/budget.h"
#include "tier/internal.h"
#include "tier/disk.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::tier {
namespace {

constexpr std::size_t k_disk_stage_min_bytes = std::size_t{4} << 20;

cuda::PinnedRing<std::byte> try_pin_stage_ring(
    std::size_t total_bytes, std::optional<std::size_t> platform_pin_budget_bytes) {
    if (total_bytes == 0) return {};
    const std::size_t avail_pin_bytes = mem::probe_host_budget(
        os::host_mem_info(), cuda::PinnedHost::total_pinned_bytes(), os::host_pin_limit_bytes(),
        os::host_pin_headroom_bytes(), os::has_host_pin_limit_override(), os::k_is_windows,
        os::is_wddm_host(), false, platform_pin_budget_bytes);
    const std::size_t floor_bytes = std::min(total_bytes, k_disk_stage_min_bytes);
    std::size_t want = detail::pick_host_stage_bytes(total_bytes, avail_pin_bytes);
    if (want == 0) want = floor_bytes;
    while (want >= floor_bytes) {
        if (want >= 2 * k_disk_stage_min_bytes && total_bytes > want / 2) {
            const std::size_t half = want / 2;
            if (auto ring = cuda::PinnedRing<std::byte>::create(2, half, -1,
                                                                cuda::PinMode::allow_empty)) {
                return ring;
            }
            if (auto ring = cuda::PinnedRing<std::byte>::create(1, half, -1,
                                                                cuda::PinMode::allow_empty)) {
                return ring;
            }
        } else if (auto ring = cuda::PinnedRing<std::byte>::create(1, want, -1,
                                                                   cuda::PinMode::allow_empty)) {
            return ring;
        }
        if (want <= floor_bytes) break;
        want = std::max(want / 2, floor_bytes);
    }
    return {};
}

class CudaDisk final : public Store {
  public:
    CudaDisk(std::unique_ptr<Store> inner, std::optional<std::size_t> platform_pin_budget_bytes)
        : inner_(std::move(inner)), platform_pin_budget_bytes_(platform_pin_budget_bytes) {}

    Kind kind() const noexcept override { return inner_->kind(); }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const override {
        return inner_->find_prefix(prompt, min_tokens, tenant_ns, images);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override { return inner_->meta(id); }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream, uint64_t protected_id = 0) override {
        const std::size_t total_bytes = validate_spans(src, "CudaDisk", "park");
        if (total_bytes == 0) {
            return inner_->park_bytes(std::move(entry), {}, protected_id);
        }
        if (auto pinned = cuda::try_pin(total_bytes)) {
            cuda::StreamDrain drain(stream);
            copy_spans<true>(pinned->data(), src, stream);
            cuda::sync_download(stream);
            drain.disarm();
            return inner_->park_bytes(std::move(entry),
                                      std::span<const std::byte>(pinned->data(), total_bytes),
                                      protected_id);
        }
        const std::size_t stage_bytes = std::min(total_bytes, k_disk_stage_min_bytes);
        if (cuda::available_ram_above_floor() < stage_bytes) {
            perf::state().note("tier_disk_host_ram_low",
                               "disk KV park skipped: host RAM below staging floor");
            return std::nullopt;
        }
        auto stage = try_pin_stage_ring(stage_bytes, platform_pin_budget_bytes_);
        bool noted_pageable = false;
        return inner_->park_chunked(
            std::move(entry), total_bytes,
            [&](std::size_t off, std::size_t len, std::byte* dst, bool, Stream s) -> bool {
                if (stage) {
                    const std::size_t cap = stage.slot_bytes();
                    for (std::size_t sub = 0; sub < len;) {
                        const std::size_t take = std::min(cap, len - sub);
                        auto slot = stage.acquire();
                        const std::size_t idx = slot.slot_index();
                        cuda::StreamDrain drain(s);
                        copy_spans_slice<true>(slot.data(), off + sub, take, src, s);
                        slot.commit(s);
                        drain.disarm();
                        const auto ready = stage.wait_slot_read(idx);
                        std::memcpy(dst + sub, ready.data(), take);
                        sub += take;
                    }
                    return true;
                }
                if (!noted_pageable) {
                    noted_pageable = true;
                    perf::state().note("tier_disk_pageable_d2h",
                                       "disk KV park copies via pageable host buffer");
                }
                cuda::StreamDrain drain(s);
                copy_spans_slice<true>(dst, off, len, src, s);
                cuda::sync_download(s);
                drain.disarm();
                return true;
            },
            stream, protected_id);
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "CudaDisk", "restore");
        const auto m = inner_->meta(id);
        if (!m) return false;
        if (dst_bytes != m->payload_bytes) {
            throw std::invalid_argument("tier::CudaDisk::restore: dst bytes mismatch payload_bytes");
        }
        auto restore_bytes_toctou_safe = [&](std::span<std::byte> buf) -> bool {
            try {
                return inner_->restore_bytes(id, buf);
            } catch (const std::invalid_argument&) {
                return false;
            }
        };
        if (dst_bytes == 0) {
            return restore_bytes_toctou_safe({});
        }
        if (auto pinned = cuda::try_pin(dst_bytes)) {
            const std::span<std::byte> buf(pinned->data(), dst_bytes);
            if (!restore_bytes_toctou_safe(buf)) return false;
            cuda::StreamDrain drain(stream);
            copy_spans<false>(buf.data(), dst, stream);
            cuda::sync_setup(stream);
            drain.disarm();
            return true;
        }
        const std::size_t stage_bytes = std::min(dst_bytes, k_disk_stage_min_bytes);
        if (cuda::available_ram_above_floor() < stage_bytes) {
            perf::state().note("tier_disk_host_ram_low",
                               "disk KV restore skipped: host RAM below staging floor");
            return false;
        }
        auto stage = try_pin_stage_ring(stage_bytes, platform_pin_budget_bytes_);
        bool noted_pageable = false;
        try {
            return inner_->restore_chunked(
                id, dst_bytes,
                [&](std::size_t off, std::size_t len, const std::byte* src_buf, bool,
                    Stream s) -> bool {
                    if (stage) {
                        const std::size_t cap = stage.slot_bytes();
                        for (std::size_t sub = 0; sub < len;) {
                            const std::size_t take = std::min(cap, len - sub);
                            auto slot = stage.acquire();
                            std::memcpy(slot.data(), src_buf + sub, take);
                            cuda::StreamDrain drain(s);
                            copy_spans_slice<false>(slot.data(), off + sub, take, dst, s);
                            slot.commit(s);
                            drain.disarm();
                            sub += take;
                        }
                        for (std::size_t i = 0; i < stage.slot_count(); ++i) {
                            (void)stage.wait_slot_read(i);
                        }
                        return true;
                    }
                    if (!noted_pageable) {
                        noted_pageable = true;
                        perf::state().note("tier_disk_pageable_h2d",
                                           "disk KV restore copies via pageable host buffer");
                    }
                    cuda::StreamDrain drain(s);
                    copy_spans_slice<false>(src_buf, off, len, dst, s);
                    cuda::sync_setup(s);
                    drain.disarm();
                    return true;
                },
                stream);
        } catch (const std::invalid_argument&) {
            return false;
        }
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        return inner_->park_bytes(std::move(entry), blob, protected_id);
    }

    std::optional<uint64_t> park_chunks(Entry entry,
                                        std::span<const std::span<const std::byte>> chunks,
                                        uint64_t protected_id = 0) override {
        return inner_->park_chunks(std::move(entry), chunks, protected_id);
    }

    std::optional<uint64_t> park_chunked(Entry entry, std::size_t total_bytes,
                                         const ChunkWriter& write_chunk, Stream stream,
                                         uint64_t protected_id = 0) override {
        const auto disk_stats = inner_->stats().disk;
        if (disk_stats.has_value() && total_bytes > disk_stats->budget_bytes) {
            return std::nullopt;
        }
        if (total_bytes == 0) {
            return inner_->park_bytes(std::move(entry), {}, protected_id);
        }
        const std::size_t stage_bytes = std::min(total_bytes, k_disk_stage_min_bytes);
        if (cuda::available_ram_above_floor() < stage_bytes) {
            perf::state().note("tier_disk_host_ram_low",
                               "disk KV chunked park skipped: host RAM below staging floor");
            return std::nullopt;
        }
        auto stage = try_pin_stage_ring(stage_bytes, platform_pin_budget_bytes_);
        return inner_->park_chunked(
            std::move(entry), total_bytes,
            [&](std::size_t off, std::size_t len, std::byte* dst, bool, Stream s) -> bool {
                if (stage) {
                    const std::size_t cap = stage.slot_bytes();
                    for (std::size_t sub = 0; sub < len;) {
                        const std::size_t take = std::min(cap, len - sub);
                        auto slot = stage.acquire();
                        cuda::StreamDrain drain(s);
                        if (!write_chunk(off + sub, take, slot.data(), true, s)) return false;
                        cuda::sync_download(s);
                        drain.disarm();
                        std::memcpy(dst + sub, slot.data(), take);
                        sub += take;
                    }
                    return true;
                }
                cuda::StreamDrain drain(s);
                if (!write_chunk(off, len, dst, false, s)) return false;
                cuda::sync_download(s);
                drain.disarm();
                return true;
            },
            stream, protected_id);
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        return inner_->restore_bytes(id, out_blob);
    }

    bool restore_chunked(uint64_t id, std::size_t total_bytes, const ChunkReader& read_chunk,
                         Stream stream, CancelToken cancel = {},
                         bool requires_host_visible_sync = false) override {
        return inner_->restore_chunked(id, total_bytes, read_chunk, stream, cancel,
                                       requires_host_visible_sync);
    }

    void remove(uint64_t id) override { inner_->remove(id); }
    void clear(TierMask mask = TierMask::all) override { inner_->clear(mask); }
    Stats stats() const override { return inner_->stats(); }
    std::vector<std::shared_ptr<const Meta>> list_entries() const override {
        return inner_->list_entries();
    }
    std::size_t flush_to_disk() override { return inner_->flush_to_disk(); }
    void drain_evicted_ids(std::vector<uint64_t>& out) override { inner_->drain_evicted_ids(out); }

  private:
    std::unique_ptr<Store> inner_;
    std::optional<std::size_t> platform_pin_budget_bytes_;
};

detail::AutoHostBudgetInput live_host_budget_input(
    std::size_t full_snapshot_bytes, std::optional<std::size_t> planned_budget_bytes,
    std::optional<std::size_t> platform_pin_budget_bytes) {
    return detail::AutoHostBudgetInput{
        .mem = os::host_mem_info(),
        .currently_pinned_bytes = cuda::PinnedHost::total_pinned_bytes(),
        .pin_limit_bytes = os::host_pin_limit_bytes(),
        .pin_headroom_bytes = os::host_pin_headroom_bytes(),
        .page_bytes = os::page_size_bytes(),
        .full_snapshot_bytes = full_snapshot_bytes,
        .planned_budget_bytes = planned_budget_bytes,
        .has_pin_limit_override = os::has_host_pin_limit_override(),
        .is_windows = os::k_is_windows,
        .is_wddm_host = os::is_wddm_host(),
        .platform_pin_budget_bytes = platform_pin_budget_bytes,
    };
}

}  // namespace

std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes) {
    const std::size_t disk_budget_bytes = settings.disk_budget_bytes.value_or(k_default_disk_budget_bytes);
    const bool has_disk = settings.disk_dir.has_value() && !settings.disk_dir->empty() && disk_budget_bytes > 0;
    if (settings.host_mode == HostMode::disabled && !has_disk) return nullptr;

    auto make_disk_tier = [&]() -> std::unique_ptr<Store> {
        if (!has_disk) return nullptr;
        return std::make_unique<CudaDisk>(
            disk::open(*settings.disk_dir, disk_budget_bytes, fingerprint),
            settings.platform_pin_budget_bytes);
    };

    if (settings.host_mode == HostMode::fixed_bytes) {
        if (settings.host_budget_bytes == 0) return make_disk_tier();
        const std::size_t safe_cap = detail::plan_auto_host_budget(live_host_budget_input(
            full_snapshot_bytes, settings.host_budget_bytes, settings.platform_pin_budget_bytes));
        if (safe_cap == 0) {
            throw std::runtime_error(
                "tier::make: --kv-host-budget " +
                cuda::detail::format_mib(settings.host_budget_bytes) +
                " MiB exceeds host pin limit (live host pin budget is 0; lower --kv-host-budget, "
                "raise SEPPIA_HOST_PIN_LIMIT_MB, or pass --kv-host-budget off)");
        }
        if (safe_cap < settings.host_budget_bytes) {
            const std::string msg =
                "fixed --kv-host-budget clamped from " +
                cuda::detail::format_mib(settings.host_budget_bytes) + " MiB to " +
                cuda::detail::format_mib(safe_cap) + " MiB (live host pin budget)";
            log::warn(msg);
            perf::state().note_engine("tier_host_budget_clamped", msg.c_str());
        }
        return open_host(safe_cap, make_disk_tier());
    }
    if (settings.host_mode != HostMode::auto_size) return make_disk_tier();

    const std::size_t initial_budget_bytes = detail::plan_auto_host_budget(live_host_budget_input(
        full_snapshot_bytes, settings.planned_host_budget_bytes,
        settings.platform_pin_budget_bytes));
    if (initial_budget_bytes == 0) {
        const char* msg = settings.planned_host_budget_bytes.has_value() &&
                                  *settings.planned_host_budget_bytes == 0
                              ? "planned host KV budget is 0; host tier skipped"
                              : "safe host pin budget is 0; host tier skipped";
        log::info(std::string("auto host KV parking disabled (") + msg + ")");
        perf::state().note_engine("tier_host_disabled", msg);
        return make_disk_tier();
    }
    return open_host(initial_budget_bytes, make_disk_tier());
}

}
