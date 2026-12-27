#include "models/common/vram_reclaim.h"

#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/graph.h"
#include "core/perf.h"
#include "core/vmm.h"
#include "models/common/elastic_vmm.h"
#include "models/common/spill_moe.h"

#include <cuda_runtime.h>

#include <utility>

namespace seppia::models {

VramLoan::~VramLoan() noexcept { release(); }

VramLoan::VramLoan(VramLoan&& other) noexcept
    : moe_bank_(std::exchange(other.moe_bank_, nullptr)),
      spill_moe_(std::exchange(other.spill_moe_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      prev_lent_bytes_(std::exchange(other.prev_lent_bytes_, 0)),
      lent_bytes_(std::exchange(other.lent_bytes_, 0)),
      armed_(std::exchange(other.armed_, false)),
      did_reclaim_(std::exchange(other.did_reclaim_, false)) {}

VramLoan& VramLoan::operator=(VramLoan&& other) noexcept {
    if (this == &other) return *this;
    release();
    moe_bank_ = std::exchange(other.moe_bank_, nullptr);
    spill_moe_ = std::exchange(other.spill_moe_, nullptr);
    stream_ = std::exchange(other.stream_, nullptr);
    prev_lent_bytes_ = std::exchange(other.prev_lent_bytes_, 0);
    lent_bytes_ = std::exchange(other.lent_bytes_, 0);
    armed_ = std::exchange(other.armed_, false);
    did_reclaim_ = std::exchange(other.did_reclaim_, false);
    return *this;
}

void VramLoan::release() noexcept {
    if (!armed_) {
        did_reclaim_ = false;
        return;
    }
    armed_ = false;
    did_reclaim_ = false;
    try {
        if (spill_moe_ != nullptr) {
            if (spill_moe_->lent_bytes() > prev_lent_bytes_) {
                (void)spill_moe_->set_kv_lend_bytes(prev_lent_bytes_, stream_);
            }
        } else if (moe_bank_ != nullptr) {
            if (moe_bank_->lent_bytes() > prev_lent_bytes_) {
                moe_bank_->restore_vram(prev_lent_bytes_, stream_);
            }
        }
    } catch (...) {
        (void)cudaGetLastError();
    }
    moe_bank_ = nullptr;
    spill_moe_ = nullptr;
    stream_ = nullptr;
    prev_lent_bytes_ = 0;
    lent_bytes_ = 0;
}

VramLoan reclaim_vram(const ReclaimTargets& targets, std::size_t need_bytes) {
    VramLoan loan{};
    if (need_bytes == 0) return loan;

    SpillMoe* const spill = targets.spill_moe
                                ? targets.spill_moe
                                : (targets.moe_bank ? targets.moe_bank->spill : nullptr);
    model::MoeCache* const bank =
        (spill == nullptr && targets.moe_bank && targets.moe_bank->has_planes())
            ? targets.moe_bank
            : nullptr;

    const bool custom_query = static_cast<bool>(targets.query_free_vram_bytes);
    const std::size_t effective_floor =
        targets.required_floor.value_or(targets.vram_floor_bytes);
    const std::optional<std::size_t> step_floor =
        custom_query ? targets.required_floor
                     : (targets.required_floor ? std::optional<std::size_t>{0} : std::nullopt);

    ReclaimHostOps ops{};
    ops.query_free_vram_bytes = [&]() -> std::optional<std::size_t> {
        if (custom_query) {
            try {
                return targets.query_free_vram_bytes();
            } catch (...) {
                return std::nullopt;
            }
        }
        return cuda::try_available_vram_above_floor(-1, effective_floor);
    };
    if (targets.reservoir != nullptr) {
        ops.reservoir_bytes = [&] { return targets.reservoir->cached_bytes(); };
        ops.clear_reservoir = [&] { targets.reservoir->clear(); };
    }
    if (targets.release_scratch) {
        ops.release_scratch = [&] {
            if (targets.stream != nullptr) cuda::sync_setup(targets.stream);
            targets.release_scratch();
        };
    }
    if (targets.clear_caches) {
        ops.clear_caches = [&] {
            if (targets.stream != nullptr) cuda::sync_setup(targets.stream);
            targets.clear_caches();
            cuda::trim_device_mem_pools(targets.stream);
        };
    }
    if (spill != nullptr && !spill->is_fallback_vmm()) {
        ops.can_lend_moe = [&] { return !spill->is_fallback_vmm(); };
        ops.current_lent_bytes = [&] { return spill->lent_bytes(); };
        ops.lend_moe = [&](std::size_t target_lent) {
            if (targets.pending_spill_settle_rows != nullptr &&
                *targets.pending_spill_settle_rows > 0) {
                spill->settle_accepted(*targets.pending_spill_settle_rows);
                *targets.pending_spill_settle_rows = 0;
            }
            const std::size_t prev_lent = spill->lent_bytes();
            const std::size_t actual = spill->set_kv_lend_bytes(target_lent, targets.stream);
            if (actual > prev_lent) {
                loan.spill_moe_ = spill;
                loan.moe_bank_ = nullptr;
                loan.stream_ = targets.stream;
                loan.prev_lent_bytes_ = prev_lent;
                loan.lent_bytes_ = actual;
                loan.armed_ = true;
            }
            return actual;
        };
    } else if (bank != nullptr) {
        ops.can_lend_moe = [&] { return bank->has_planes(); };
        ops.current_lent_bytes = [&] { return bank->lent_bytes(); };
        ops.lend_moe = [&](std::size_t target_lent) {
            const std::size_t prev_lent = bank->lent_bytes();
            const std::size_t actual = bank->lend_vram(target_lent, targets.stream, targets.reservoir);
            if (actual > prev_lent) {
                loan.spill_moe_ = nullptr;
                loan.moe_bank_ = bank;
                loan.stream_ = targets.stream;
                loan.prev_lent_bytes_ = prev_lent;
                loan.lent_bytes_ = actual;
                loan.armed_ = true;
            }
            return actual;
        };
    }
    ops.on_tight = [](std::size_t) {
        perf::state().note("vram_reclaim_tight",
                           "VRAM reclaim exhausted; proceeding under tight VRAM");
    };

    const ReclaimHostResult result = reclaim_vram_host(ops, need_bytes, step_floor);
    loan.did_reclaim_ = result.did_reclaim;
    return loan;
}

}  // namespace seppia::models
