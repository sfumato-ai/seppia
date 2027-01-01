#include "seppia/tier.h"

#include "cuda/check.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "cuda/stream.h"
#include "tier/chunked_slab.h"
#include "tier/internal.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::tier {
namespace {

AllocChunkFn make_cuda_chunk_allocator() {
    return [](std::size_t bytes, std::string* error_out) -> std::optional<ChunkBuffer> {
        if (auto pinned = cuda::try_pin(bytes, os::host_pin_headroom_bytes(), error_out,
                                        "tier_host_pin_fallback")) {
            auto holder = std::make_shared<cuda::PinnedHost>(std::move(*pinned));
            return ChunkBuffer{holder->data(), holder->bytes(), std::move(holder), true};
        }
        try {
            auto holder = std::make_shared<cuda::PinnedHost>(cuda::PinnedHost::unpinned(bytes));
            return ChunkBuffer{holder->data(), holder->bytes(), std::move(holder), false};
        } catch (const mem::Exhausted& err) {
            if (error_out != nullptr) *error_out = err.what();
            return std::nullopt;
        }
    };
}

class CudaSlotFence : public SlotFence {
  public:
    void record(uint64_t id, Stream stream, const Slab& slab) override {
        auto& evs = events_[id];
        std::erase_if(evs, [](const cuda::Event& ev) noexcept {
            const cudaError_t q = cudaEventQuery(ev.get());
            if (q == cudaSuccess) return true;
            if (q != cudaErrorNotReady) (void)cudaGetLastError();
            return false;
        });
        cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
        ev.record(stream);
        evs.push_back(std::move(ev));
        const std::size_t max_event_slots =
            static_cast<std::size_t>(std::max(0, slab.usage().slots_used)) + 16u;
        if (events_.size() > max_event_slots) {
            for (auto it = events_.begin(); it != events_.end();) {
                if (it->first != id && !slab.contains_slot(it->first)) {
                    for (auto& stale_ev : it->second) cuda::drain_teardown(stale_ev);
                    it = events_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    void sync(uint64_t id) override {
        if (auto it = events_.find(id); it != events_.end()) {
            for (auto& ev : it->second) cuda::sync_download(ev);
            it->second.clear();
        }
    }

    void drain(uint64_t id) noexcept override {
        if (id == 0) {
            for (auto& [slot_id, evs] : events_) {
                (void)slot_id;
                for (auto& ev : evs) cuda::drain_teardown(ev);
            }
            events_.clear();
            return;
        }
        if (auto it = events_.find(id); it != events_.end()) {
            for (auto& e : it->second) cuda::drain_teardown(e);
            events_.erase(it);
        }
    }

    void drain_stream(Stream stream) noexcept override { cuda::drain_teardown(stream); }

  private:
    std::unordered_map<uint64_t, std::vector<cuda::Event>> events_;
};

class CudaHostRam final : private CudaSlotFence, public HostRam {
  public:
    CudaHostRam(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier)
        : CudaSlotFence(),
          HostRam(budget_bytes, pick_host_chunk_bytes(budget_bytes, os::page_size_bytes()),
                  make_cuda_chunk_allocator(), std::move(spill_tier), 256,
                  ChunkedSlab::k_default_pin_clamp_cooldown, static_cast<SlotFence*>(this)) {}

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream, uint64_t protected_id = 0) override {
        const std::size_t total_bytes = validate_spans(src, "HostRam", "park");
        return park_chunked(
            std::move(entry), total_bytes,
            [&src](std::size_t offset_bytes, std::size_t chunk_bytes, std::byte* host_dst,
                   bool host_is_pinned, Stream s) {
                cuda::StreamDrain drain(s);
                copy_spans_slice<true>(host_dst, offset_bytes, chunk_bytes, src, s);
                if (!host_is_pinned) cuda::sync_download(s);
                drain.disarm();
                return true;
            },
            stream, protected_id);
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "HostRam", "restore");
        return restore_chunked(
            id, dst_bytes,
            [&dst](std::size_t offset_bytes, std::size_t chunk_bytes, const std::byte* host_src,
                   bool host_is_pinned, Stream s) {
                cuda::StreamDrain drain(s);
                copy_spans_slice<false>(host_src, offset_bytes, chunk_bytes, dst, s);
                if (!host_is_pinned) cuda::sync_setup(s);
                drain.disarm();
                return true;
            },
            stream);
    }
};

}  // namespace

std::unique_ptr<Store> open_host(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier) {
    return std::make_unique<CudaHostRam>(budget_bytes, std::move(spill_tier));
}

}  // namespace seppia::tier
