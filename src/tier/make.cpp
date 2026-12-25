#include "seppia/tier.h"

#include "core/cuda_check.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/stream.h"
#include "seppia/vram.h"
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

struct StagedRing {
    std::array<cuda::PinnedHost, 2> slots;
    std::size_t count = 0;

    explicit operator bool() const noexcept { return count > 0; }
    std::size_t slot_bytes() const noexcept { return count > 0 ? slots[0].bytes() : 0; }
};

StagedRing try_pin_stage_ring(std::size_t total_bytes,
                              std::optional<std::size_t> platform_pin_budget_bytes) {
    StagedRing ring{};
    if (total_bytes == 0) return ring;
    const std::size_t avail_pin_bytes = vram::probe_host_budget(
        os::host_mem_info(), cuda::PinnedHost::total_pinned_bytes(), os::host_pin_limit_bytes(),
        os::host_pin_headroom_bytes(), os::has_host_pin_limit_override(), os::k_is_windows,
        os::is_wddm_host(), false, platform_pin_budget_bytes);
    const std::size_t floor_bytes = std::min(total_bytes, k_disk_stage_min_bytes);
    std::size_t want = detail::choose_host_stage_bytes(total_bytes, avail_pin_bytes);
    if (want == 0) want = floor_bytes;
    while (want >= floor_bytes) {
        if (want >= 2 * k_disk_stage_min_bytes && total_bytes > want / 2) {
            const std::size_t half = want / 2;
            auto s0 = cuda::try_pin(half);
            auto s1 = s0 ? cuda::try_pin(half) : std::nullopt;
            if (s0 && s1) {
                ring.slots[0] = std::move(*s0);
                ring.slots[1] = std::move(*s1);
                ring.count = 2;
                return ring;
            }
            if (s0) {
                ring.slots[0] = std::move(*s0);
                ring.count = 1;
                return ring;
            }
        } else if (auto s0 = cuda::try_pin(want)) {
            ring.slots[0] = std::move(*s0);
            ring.count = 1;
            return ring;
        }
        if (want <= floor_bytes) break;
        want = std::max(want / 2, floor_bytes);
    }
    return ring;
}

template <bool k_d2h, class HostPtr, class SpanT>
void copy_spans_staged(HostPtr host, std::span<const SpanT> spans, StagedRing& ring,
                       Stream stream) {
    using DevPtr = std::conditional_t<k_d2h, const std::byte*, std::byte*>;
    const std::size_t cap = ring.slot_bytes();
    const std::size_t n_slots = ring.count;

    std::array<cuda::Event, 2> ev{
        cuda::Event::create(cudaEventDisableTiming),
        cuda::Event::create(cudaEventDisableTiming),
    };
    struct PendingCopy {
        HostPtr dst = nullptr;
        std::size_t bytes = 0;
        bool armed = false;
    };
    std::array<PendingCopy, 2> pending{};
    struct DrainGuard {
        std::array<cuda::Event, 2>& events;
        std::array<PendingCopy, 2>& pend;
        std::size_t slots = 0;
        ~DrainGuard() noexcept {
            for (std::size_t i = 0; i < slots; ++i) {
                if (pend[i].armed) cuda::drain_teardown(events[i]);
            }
        }
    } drain_guard{ev, pending, n_slots};

    std::size_t cur = 0;
    auto drain_slot = [&](std::size_t idx) {
        if (!pending[idx].armed) return;
        if constexpr (k_d2h) {
            cuda::sync_download(ev[idx]);
            std::memcpy(pending[idx].dst, ring.slots[idx].data(), pending[idx].bytes);
        } else {
            cuda::sync_stage(ev[idx]);
        }
        pending[idx].armed = false;
    };

    auto xfer_1d = [&](DevPtr dev_ptr, HostPtr host_ptr, std::size_t bytes) {
        drain_slot(cur);
        std::byte* const buf = ring.slots[cur].data();
        if constexpr (k_d2h) {
            CUDA_CHECK(cudaMemcpyAsync(buf, dev_ptr, bytes, cudaMemcpyDefault, stream));
            ev[cur].record(stream);
            pending[cur] = PendingCopy{host_ptr, bytes, true};
        } else {
            std::memcpy(buf, host_ptr, bytes);
            CUDA_CHECK(cudaMemcpyAsync(dev_ptr, buf, bytes, cudaMemcpyDefault, stream));
            ev[cur].record(stream);
            pending[cur] = PendingCopy{nullptr, bytes, true};
        }
        cur = (cur + 1) % n_slots;
    };
    auto xfer_2d = [&](DevPtr dev_ptr, std::size_t stride, HostPtr host_ptr, std::size_t row_bytes,
                       std::size_t n_rows) {
        const std::size_t bytes = n_rows * row_bytes;
        drain_slot(cur);
        std::byte* const buf = ring.slots[cur].data();
        if constexpr (k_d2h) {
            CUDA_CHECK(cudaMemcpy2DAsync(buf, row_bytes, dev_ptr, stride, row_bytes, n_rows,
                                         cudaMemcpyDefault, stream));
            ev[cur].record(stream);
            pending[cur] = PendingCopy{host_ptr, bytes, true};
        } else {
            std::memcpy(buf, host_ptr, bytes);
            CUDA_CHECK(cudaMemcpy2DAsync(dev_ptr, stride, buf, row_bytes, row_bytes, n_rows,
                                         cudaMemcpyDefault, stream));
            ev[cur].record(stream);
            pending[cur] = PendingCopy{nullptr, bytes, true};
        }
        cur = (cur + 1) % n_slots;
    };
    for (const SpanT& s : spans) {
        const std::size_t packed = s.packed_bytes();
        if (packed == 0) continue;
        const auto dev = static_cast<DevPtr>(s.ptr);
        const std::size_t stride = s.effective_stride_bytes();
        if (s.rows == 1 || stride == s.row_bytes) {
            for (std::size_t off = 0; off < packed;) {
                const std::size_t chunk = std::min(packed - off, cap);
                xfer_1d(dev + off, host + off, chunk);
                off += chunk;
            }
        } else if (s.row_bytes <= cap) {
            const std::size_t rows_per_chunk = std::max<std::size_t>(1, cap / s.row_bytes);
            for (std::size_t row = 0; row < s.rows;) {
                const std::size_t n_rows = std::min(s.rows - row, rows_per_chunk);
                xfer_2d(dev + row * stride, stride, host + row * s.row_bytes, s.row_bytes, n_rows);
                row += n_rows;
            }
        } else {
            for (std::size_t row = 0; row < s.rows; ++row) {
                for (std::size_t off = 0; off < s.row_bytes;) {
                    const std::size_t chunk = std::min(s.row_bytes - off, cap);
                    xfer_1d(dev + row * stride + off, host + row * s.row_bytes + off, chunk);
                    off += chunk;
                }
            }
        }
        host += packed;
    }
    for (std::size_t i = 0; i < n_slots; ++i) {
        const std::size_t idx = (cur + i) % n_slots;
        if (!pending[idx].armed) continue;
        if constexpr (k_d2h) {
            cuda::sync_download(ev[idx]);
            std::memcpy(pending[idx].dst, ring.slots[idx].data(), pending[idx].bytes);
        } else {
            cuda::sync_setup(ev[idx]);
        }
        pending[idx].armed = false;
    }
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
        struct StreamDrainGuard {
            Stream stream = nullptr;
            bool armed = true;
            ~StreamDrainGuard() noexcept {
                if (armed) cuda::drain_teardown(stream);
            }
        };
        if (auto pinned = cuda::try_pin(total_bytes)) {
            StreamDrainGuard drain{stream, true};
            copy_spans_d2h(pinned->data(), src, stream);
            cuda::sync_download(stream);
            drain.armed = false;
            return inner_->park_bytes(std::move(entry),
                                      std::span<const std::byte>(pinned->data(), total_bytes),
                                      protected_id);
        }
        std::vector<std::byte> host(total_bytes);
        if (auto stage = try_pin_stage_ring(total_bytes, platform_pin_budget_bytes_)) {
            copy_spans_staged<true>(host.data(), src, stage, stream);
        } else {
            perf::state().note("tier_disk_pageable_d2h", "disk KV park copies via pageable host buffer");
            StreamDrainGuard drain{stream, true};
            copy_spans_d2h(host.data(), src, stream);
            cuda::sync_download(stream);
            drain.armed = false;
        }
        return inner_->park_bytes(std::move(entry), host, protected_id);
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
        struct StreamDrainGuard {
            Stream stream = nullptr;
            bool armed = true;
            ~StreamDrainGuard() noexcept {
                if (armed) cuda::drain_teardown(stream);
            }
        };
        if (auto pinned = cuda::try_pin(dst_bytes)) {
            const std::span<std::byte> buf(pinned->data(), dst_bytes);
            if (!restore_bytes_toctou_safe(buf)) return false;
            StreamDrainGuard drain{stream, true};
            copy_spans_h2d(buf.data(), dst, stream);
            cuda::sync_setup(stream);
            drain.armed = false;
            return true;
        }
        std::vector<std::byte> host(dst_bytes);
        if (!restore_bytes_toctou_safe(host)) return false;
        if (auto stage = try_pin_stage_ring(dst_bytes, platform_pin_budget_bytes_)) {
            copy_spans_staged<false>(host.data(), dst, stage, stream);
        } else {
            perf::state().note("tier_disk_pageable_h2d", "disk KV restore copies via pageable host buffer");
            StreamDrainGuard drain{stream, true};
            copy_spans_h2d(host.data(), dst, stream);
            cuda::sync_setup(stream);
            drain.armed = false;
        }
        return true;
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

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        return inner_->restore_bytes(id, out_blob);
    }

    bool restore_chunked(uint64_t id, std::size_t total_bytes, const ChunkReader& read_chunk,
                         Stream stream, CancelToken cancel = {}) override {
        return inner_->restore_chunked(id, total_bytes, read_chunk, stream, cancel);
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
        const std::size_t page_bytes = os::page_size_bytes();
        const std::size_t safe_cap = detail::resolve_auto_host_budget(detail::AutoHostBudgetInput{
            .mem = os::host_mem_info(),
            .currently_pinned_bytes = cuda::PinnedHost::total_pinned_bytes(),
            .pin_limit_bytes = os::host_pin_limit_bytes(),
            .pin_headroom_bytes = os::host_pin_headroom_bytes(),
            .page_bytes = page_bytes,
            .full_snapshot_bytes = full_snapshot_bytes,
            .planned_budget_bytes = settings.host_budget_bytes,
            .has_pin_limit_override = os::has_host_pin_limit_override(),
            .is_windows = os::k_is_windows,
            .is_wddm_host = os::is_wddm_host(),
            .platform_pin_budget_bytes = settings.platform_pin_budget_bytes,
        });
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

    const std::size_t page_bytes = os::page_size_bytes();
    const std::size_t initial_budget_bytes = detail::resolve_auto_host_budget(
        detail::AutoHostBudgetInput{
            .mem = os::host_mem_info(),
            .currently_pinned_bytes = cuda::PinnedHost::total_pinned_bytes(),
            .pin_limit_bytes = os::host_pin_limit_bytes(),
            .pin_headroom_bytes = os::host_pin_headroom_bytes(),
            .page_bytes = page_bytes,
            .full_snapshot_bytes = full_snapshot_bytes,
            .planned_budget_bytes = settings.planned_host_budget_bytes,
            .has_pin_limit_override = os::has_host_pin_limit_override(),
            .is_windows = os::k_is_windows,
            .is_wddm_host = os::is_wddm_host(),
            .platform_pin_budget_bytes = settings.platform_pin_budget_bytes,
        });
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
