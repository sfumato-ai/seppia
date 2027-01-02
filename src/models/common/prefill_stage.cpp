#include "models/common/prefill_stage.h"

#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "weights/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

namespace seppia::models {

PinnedTokenRing::~PinnedTokenRing() noexcept { teardown(); }

PinnedTokenRing::PinnedTokenRing(PinnedTokenRing&& other) noexcept
    : buf_(std::move(other.buf_)),
      slots_(std::exchange(other.slots_, {nullptr, nullptr})),
      done_(std::move(other.done_)),
      in_flight_(std::exchange(other.in_flight_, {false, false})),
      next_slot_(std::exchange(other.next_slot_, 0)),
      cap_tokens_(std::exchange(other.cap_tokens_, 0)) {}

PinnedTokenRing& PinnedTokenRing::operator=(PinnedTokenRing&& other) noexcept {
    if (this == &other) return *this;
    teardown();
    buf_ = std::move(other.buf_);
    slots_ = std::exchange(other.slots_, {nullptr, nullptr});
    done_ = std::move(other.done_);
    in_flight_ = std::exchange(other.in_flight_, {false, false});
    next_slot_ = std::exchange(other.next_slot_, 0);
    cap_tokens_ = std::exchange(other.cap_tokens_, 0);
    return *this;
}

void PinnedTokenRing::drain() {
    for (std::size_t i = 0; i < done_.size(); ++i) {
        if (in_flight_[i] && done_[i]) {
            cuda::sync_stage(done_[i]);
            in_flight_[i] = false;
        }
    }
    next_slot_ = 0;
}

void PinnedTokenRing::teardown() noexcept {
    for (std::size_t i = 0; i < done_.size(); ++i) {
        if (in_flight_[i] && done_[i]) {
            cuda::drain_teardown(done_[i]);
            in_flight_[i] = false;
        }
    }
    next_slot_ = 0;
}

void PinnedTokenRing::init(int cap_tokens, const char* fallback_note) {
    drain();
    slots_ = {nullptr, nullptr};
    cap_tokens_ = 0;
    const int cap = std::max(64, cap_tokens);
    const std::size_t slot_bytes =
        math::align_up(static_cast<std::size_t>(cap) * sizeof(std::int32_t), weights::k_align_bytes);
    if (auto p = cuda::try_pin(2u * slot_bytes)) {
        buf_ = std::move(*p);
        auto* base = buf_.data();
        slots_[0] = reinterpret_cast<std::int32_t*>(base);
        slots_[1] = reinterpret_cast<std::int32_t*>(base + slot_bytes);
        cap_tokens_ = cap;
        if (!done_[0]) done_[0] = cuda::Event::create();
        if (!done_[1]) done_[1] = cuda::Event::create();
    } else {
        buf_.reset();
        perf::state().note("unpinned_host", fallback_note);
    }
}

void PinnedTokenRing::upload(std::int32_t* dst_dev, std::span<const std::int32_t> tokens,
                             Stream stream, const char* fallback_note) {
    const std::array<std::span<const std::int32_t>, 1> one{tokens};
    upload_slices(dst_dev, one, stream, fallback_note);
}

void PinnedTokenRing::upload_slices(std::int32_t* dst_dev,
                                    std::span<const std::span<const std::int32_t>> slices,
                                    Stream stream, const char* fallback_note) {
    std::size_t total = 0;
    for (const auto slice : slices) total += slice.size();
    if (total == 0) return;

    if (is_ready()) {
        std::size_t slice_idx = 0;
        std::size_t slice_off = 0;
        std::size_t dev_off = 0;
        while (dev_off < total) {
            const std::size_t chunk =
                std::min(static_cast<std::size_t>(cap_tokens_), total - dev_off);
            const auto ring_idx = static_cast<std::size_t>(next_slot_ & 1);
            next_slot_ ^= 1;
            if (in_flight_[ring_idx] && done_[ring_idx]) {
                cuda::sync_stage(done_[ring_idx]);
                in_flight_[ring_idx] = false;
            }
            std::int32_t* const host_toks = slots_[ring_idx];
            std::size_t packed = 0;
            while (packed < chunk && slice_idx < slices.size()) {
                const auto cur = slices[slice_idx];
                const std::size_t avail = cur.size() - slice_off;
                if (avail == 0) {
                    ++slice_idx;
                    slice_off = 0;
                    continue;
                }
                const std::size_t take = std::min(chunk - packed, avail);
                std::memcpy(host_toks + packed, cur.data() + slice_off,
                            take * sizeof(std::int32_t));
                packed += take;
                slice_off += take;
                if (slice_off == cur.size()) {
                    ++slice_idx;
                    slice_off = 0;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(dst_dev + dev_off, host_toks,
                                       chunk * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       stream));
            if (done_[ring_idx]) {
                done_[ring_idx].record(stream);
                in_flight_[ring_idx] = true;
            }
            dev_off += chunk;
        }
        return;
    }

    perf::state().note("pageable_h2d", fallback_note);
    std::size_t dev_off = 0;
    for (const auto slice : slices) {
        if (slice.empty()) continue;
        CUDA_CHECK(cudaMemcpyAsync(dst_dev + dev_off, slice.data(),
                                   slice.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   stream));
        dev_off += slice.size();
    }
    cuda::sync_setup(stream);
}

void notify_drafter_prefill(const DrafterPrefillArgs& args) {
    if (args.drafter == nullptr || args.tokens.empty()) return;

    auto feed = [&](int slot_id, bool use_slot, std::span<const std::int32_t> toks,
                    const std::uint16_t* taps_ptr, int p0) {
        if (use_slot) {
            if (auto* b = args.drafter->batch()) {
                b->observe_slot(slot_id, p0, toks, taps_ptr, args.stream);
            }
        } else {
            args.drafter->note_prompt(toks, taps_ptr, p0, args.stream);
        }
    };

    if (!args.slices.empty()) {
        if (args.slices.size() == 1 && args.slices[0].slot_id == 0 && !args.force_slot_api) {
            args.drafter->note_prompt(args.tokens, args.taps_dev, args.slices[0].start_pos,
                                      args.stream);
            return;
        }
        spec::BatchDrafter* const bd = args.drafter->batch();
        if (bd == nullptr) return;
        for (const nn::PrefillSlotSlice& sl : args.slices) {
            if (sl.tokens <= 0) continue;
            const std::uint16_t* sl_taps =
                args.taps_dev != nullptr
                    ? (args.taps_dev +
                       static_cast<std::size_t>(sl.offset) *
                           static_cast<std::size_t>(args.tap_row_elems))
                    : nullptr;
            bd->observe_slot(sl.slot_id, sl.start_pos,
                             args.tokens.subspan(static_cast<std::size_t>(sl.offset),
                                                 static_cast<std::size_t>(sl.tokens)),
                             sl_taps, args.stream);
        }
        return;
    }

    const int len = static_cast<int>(args.tokens.size());
    const int c1 = args.pos0 + len;
    const bool use_slot = args.force_slot_api || args.slot_id > 0;
    if (args.tail_begin <= 0 || args.pos0 >= args.tail_begin) {
        feed(args.slot_id, use_slot, args.tokens, args.taps_dev, args.pos0);
    } else if (c1 <= args.tail_begin) {
        feed(args.slot_id, use_slot, args.tokens, nullptr, args.pos0);
    } else {
        const int skip = args.tail_begin - args.pos0;
        const int keep = len - skip;
        if (skip > 0) {
            feed(args.slot_id, use_slot, args.tokens.subspan(0, static_cast<std::size_t>(skip)),
                 nullptr, args.pos0);
        }
        const std::uint16_t* const sliced_taps =
            args.taps_dev != nullptr
                ? (args.taps_dev +
                   static_cast<std::size_t>(skip) * static_cast<std::size_t>(args.tap_row_elems))
                : nullptr;
        feed(args.slot_id, use_slot,
             args.tokens.subspan(static_cast<std::size_t>(skip), static_cast<std::size_t>(keep)),
             sliced_taps, args.tail_begin);
    }
}

}  // namespace seppia::models
