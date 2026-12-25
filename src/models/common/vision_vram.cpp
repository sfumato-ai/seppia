#include "models/common/vision_vram.h"

#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "core/vmm.h"
#include "models/common/elastic_vmm.h"
#include "models/common/spill_moe.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

namespace seppia::models {
namespace {

std::optional<std::size_t> query_free_vram(const VisionVramReclaimContext& ctx) noexcept {
    if (ctx.query_free_vram_bytes) {
        try {
            return ctx.query_free_vram_bytes();
        } catch (...) {
            return std::nullopt;
        }
    }
    const auto vram_info = cuda::try_device_vram_info();
    if (!vram_info) return std::nullopt;
    return vram_info->free_bytes;
}

std::optional<std::size_t> query_ownership_headroom(const VisionVramReclaimContext& ctx) noexcept {
    if (ctx.query_ownership_headroom_bytes) {
        try {
            return ctx.query_ownership_headroom_bytes();
        } catch (...) {
            return std::nullopt;
        }
    }
    try {
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
            (void)cudaGetLastError();
            return std::nullopt;
        }
        auto& ledger = cuda::memory_ledger();
        const admission::Resource target{admission::ResourceKind::device, device};
        if (!ledger.inspect(target)) return std::nullopt;
        ledger.refresh(cuda::observe_memory, false, std::span(&target, 1));
        const auto current = ledger.inspect(target);
        if (!current || !current->is_resolved || !current->account.cap_bytes) return std::nullopt;
        const auto& account = current->account;
        const std::size_t owned = vram::sat_add(
            std::max(account.owned_bytes, account.observed_used_bytes),
            account.pending_owned_bytes);
        return vram::sat_sub(*account.cap_bytes, owned);
    } catch (...) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
}

}  // namespace

VisionVramGuard::~VisionVramGuard() noexcept { release(); }

VisionVramGuard::VisionVramGuard(VisionVramGuard&& other) noexcept
    : spill_moe_(std::exchange(other.spill_moe_, nullptr)),
      moe_bank_(std::exchange(other.moe_bank_, nullptr)),
      prev_moe_counts_(std::move(other.prev_moe_counts_)),
      stream_(std::exchange(other.stream_, nullptr)),
      prev_lent_bytes_(std::exchange(other.prev_lent_bytes_, 0)),
      lent_bytes_(std::exchange(other.lent_bytes_, 0)),
      armed_(std::exchange(other.armed_, false)) {}

VisionVramGuard& VisionVramGuard::operator=(VisionVramGuard&& other) noexcept {
    if (this == &other) return *this;
    release();
    spill_moe_ = std::exchange(other.spill_moe_, nullptr);
    moe_bank_ = std::exchange(other.moe_bank_, nullptr);
    prev_moe_counts_ = std::move(other.prev_moe_counts_);
    stream_ = std::exchange(other.stream_, nullptr);
    prev_lent_bytes_ = std::exchange(other.prev_lent_bytes_, 0);
    lent_bytes_ = std::exchange(other.lent_bytes_, 0);
    armed_ = std::exchange(other.armed_, false);
    return *this;
}

void VisionVramGuard::release() noexcept {
    if (!armed_) return;
    armed_ = false;
    try {
        if (spill_moe_ != nullptr) {
            (void)spill_moe_->set_kv_lend_bytes(prev_lent_bytes_, stream_);
        } else if (moe_bank_ != nullptr && !prev_moe_counts_.empty()) {
            moe_bank_->restore_borrowed(prev_moe_counts_, stream_);
        }
    } catch (...) {
        (void)cudaGetLastError();
    }
    spill_moe_ = nullptr;
    moe_bank_ = nullptr;
    prev_moe_counts_.clear();
    stream_ = nullptr;
    prev_lent_bytes_ = 0;
    lent_bytes_ = 0;
}

VisionVramGuard VisionVramGuard::acquire(const VisionVramReclaimContext& ctx,
                                         std::size_t need_bytes) {
    VisionVramGuard guard{};
    if (need_bytes == 0) return guard;
    bool reservoir_cleared = false;
    bool scratch_released = false;
    bool spill_borrowed = false;
    for (;;) {
        const auto free_now = query_free_vram(ctx);
        const auto ownership_headroom = query_ownership_headroom(ctx);
        const std::size_t reservoir_bytes =
            (!reservoir_cleared && ctx.reservoir != nullptr) ? ctx.reservoir->cached_bytes() : 0;
        const bool can_release_scratch =
            !scratch_released && static_cast<bool>(ctx.release_prefill_scratch);
        const bool has_spill = ctx.spill_moe != nullptr && !ctx.spill_moe->is_fallback_vmm();
        const bool has_moe_bank = !has_spill && ctx.moe_bank != nullptr && ctx.moe_bank->has_planes();
        const bool can_borrow_spill = !spill_borrowed && (has_spill || has_moe_bank);
        const std::size_t prev_lent = (can_borrow_spill && has_spill) ? ctx.spill_moe->lent_bytes() : 0;
        const VisionVramStep step = next_vision_vram_step(
            free_now, need_bytes, reservoir_bytes, can_release_scratch, can_borrow_spill,
            prev_lent, ctx.required_floor, ownership_headroom);
        switch (step.action) {
            case VisionReclaimAction::none:
                if (step.deficit_bytes > 0) {
                    perf::state().note("vision_vram_tight",
                                       "vision VRAM reclaim exhausted; proceeding under tight VRAM");
                }
                return guard;
            case VisionReclaimAction::clear_reservoir:
                ctx.reservoir->clear();
                reservoir_cleared = true;
                break;
            case VisionReclaimAction::release_scratch:
                if (ctx.stream != nullptr) cuda::sync_setup(ctx.stream);
                ctx.release_prefill_scratch();
                scratch_released = true;
                break;
            case VisionReclaimAction::borrow_spill: {
                spill_borrowed = true;
                if (has_spill) {
                    if (ctx.pending_spill_settle_rows != nullptr &&
                        *ctx.pending_spill_settle_rows > 0) {
                        ctx.spill_moe->settle_accepted(*ctx.pending_spill_settle_rows);
                        *ctx.pending_spill_settle_rows = 0;
                    }
                    const std::size_t actual_lent =
                        ctx.spill_moe->set_kv_lend_bytes(step.target_spill_lent_bytes, ctx.stream);
                    if (actual_lent > prev_lent) {
                        guard.spill_moe_ = ctx.spill_moe;
                        guard.stream_ = ctx.stream;
                        guard.prev_lent_bytes_ = prev_lent;
                        guard.lent_bytes_ = actual_lent;
                        guard.armed_ = true;
                    }
                } else if (has_moe_bank) {
                    std::vector<int> prev_counts;
                    const std::size_t freed = ctx.moe_bank->borrow_for_headroom(
                        step.deficit_bytes, ctx.stream, prev_counts, ctx.before_moe_remap);
                    if (freed > 0 && !prev_counts.empty()) {
                        guard.moe_bank_ = ctx.moe_bank;
                        guard.prev_moe_counts_ = std::move(prev_counts);
                        guard.stream_ = ctx.stream;
                        guard.prev_lent_bytes_ = 0;
                        guard.lent_bytes_ = freed;
                        guard.armed_ = true;
                    }
                }
                if (ctx.reservoir != nullptr && ctx.reservoir->cached_bytes() > 0) {
                    ctx.reservoir->clear();
                }
                break;
            }
        }
    }
}

}  // namespace seppia::models
