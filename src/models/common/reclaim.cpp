#include "models/common/reclaim.h"

#include "core/perf.h"
#include "cuda/arena.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "cuda/vmm.h"
#include "models/common/elastic.h"
#include "models/common/model.h"
#include "models/common/spill_moe.h"
#include "seppia/draft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

namespace seppia::models {

void drain_reclaim_teardown(Stream stream) noexcept { cuda::drain_teardown(stream); }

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

    SpillMoe* const spill =
        targets.spill_moe ? targets.spill_moe
                          : (targets.moe_bank ? targets.moe_bank->spill : nullptr);
    model::MoeCache* const bank =
        (spill == nullptr && targets.moe_bank && targets.moe_bank->has_planes())
            ? targets.moe_bank
            : nullptr;

    const auto has_live_scratch = [&]() noexcept {
        return std::ranges::any_of(targets.scratch_arenas, [](const cuda::Arena* a) noexcept {
            return a != nullptr && a->capacity_bytes() > 0;
        });
    };

    bool reservoir_cleared = false;
    bool scratch_released = false;
    bool caches_cleared = false;
    bool moe_lent = false;

    for (;;) {
        const std::optional<std::size_t> free_above_floor =
            cuda::try_available_vram_above_floor(-1, targets.vram_floor_bytes);
        const std::size_t res_bytes =
            (!reservoir_cleared && targets.reservoir != nullptr) ? targets.reservoir->cached_bytes()
                                                                 : std::size_t{0};
        const bool can_scratch = !scratch_released && has_live_scratch();
        const bool can_caches =
            !caches_cleared && (targets.model != nullptr || targets.drafter != nullptr);
        const bool can_moe =
            !moe_lent && ((spill != nullptr && !spill->is_fallback_vmm()) ||
                          (bank != nullptr && bank->has_planes()));
        const std::size_t prev_lent =
            can_moe ? (spill != nullptr ? spill->lent_bytes() : bank->lent_bytes())
                    : std::size_t{0};

        const ReclaimStep step = next_reclaim_step(ReclaimState{
            .free_vram_bytes = free_above_floor,
            .need_bytes = need_bytes,
            .reservoir_bytes = res_bytes,
            .can_release_scratch = can_scratch,
            .can_clear_caches = can_caches,
            .can_lend_moe = can_moe,
            .prev_lent_bytes = prev_lent,
            .mode = targets.mode,
            .floor_bytes = 0,
        });

        switch (step.action) {
            case ReclaimAction::none:
                if (step.deficit_bytes > 0) {
                    perf::state().note("vram_reclaim_tight",
                                       "VRAM reclaim exhausted; proceeding under tight VRAM");
                }
                return loan;

            case ReclaimAction::clear_reservoir:
                targets.reservoir->clear();
                reservoir_cleared = true;
                loan.did_reclaim_ = true;
                break;

            case ReclaimAction::release_scratch:
                if (targets.stream != nullptr) cuda::sync_setup(targets.stream);
                for (cuda::Arena* arena : targets.scratch_arenas) {
                    if (arena != nullptr && arena->capacity_bytes() > 0) {
                        arena->resize(0, targets.stream);
                    }
                }
                scratch_released = true;
                loan.did_reclaim_ = true;
                break;

            case ReclaimAction::lend_moe: {
                moe_lent = true;
                std::size_t actual = prev_lent;
                if (spill != nullptr) {
                    if (targets.pending_spill_settle_rows != nullptr &&
                        *targets.pending_spill_settle_rows > 0) {
                        spill->settle_accepted(*targets.pending_spill_settle_rows);
                        *targets.pending_spill_settle_rows = 0;
                    }
                    actual = spill->set_kv_lend_bytes(step.target_lent_bytes, targets.stream);
                    if (actual > prev_lent) {
                        loan.spill_moe_ = spill;
                        loan.moe_bank_ = nullptr;
                        loan.stream_ = targets.stream;
                        loan.prev_lent_bytes_ = prev_lent;
                        loan.lent_bytes_ = actual;
                        loan.armed_ = true;
                        loan.did_reclaim_ = true;
                    }
                } else if (bank != nullptr) {
                    actual = bank->lend_vram(step.target_lent_bytes, targets.stream,
                                             targets.reservoir);
                    if (actual > prev_lent) {
                        loan.spill_moe_ = nullptr;
                        loan.moe_bank_ = bank;
                        loan.stream_ = targets.stream;
                        loan.prev_lent_bytes_ = prev_lent;
                        loan.lent_bytes_ = actual;
                        loan.armed_ = true;
                        loan.did_reclaim_ = true;
                    }
                }
                if (targets.reservoir != nullptr && targets.reservoir->cached_bytes() > 0) {
                    targets.reservoir->clear();
                    reservoir_cleared = true;
                    loan.did_reclaim_ = true;
                }
                break;
            }

            case ReclaimAction::clear_caches:
                if (targets.stream != nullptr) cuda::sync_setup(targets.stream);
                if (targets.model != nullptr) targets.model->clear_caches();
                if (targets.drafter != nullptr) targets.drafter->clear_caches();
                cuda::trim_device_mem_pools(targets.stream);
                caches_cleared = true;
                loan.did_reclaim_ = true;
                break;
        }
    }
}

VramLoan grow_arena(cuda::Arena& arena, std::size_t need_bytes, const ReclaimTargets& targets) {
    if (need_bytes <= arena.capacity_bytes()) return {};
    const std::size_t delta = need_bytes - arena.capacity_bytes();
    ReclaimTargets local_targets = targets;
    for (cuda::Arena*& scratch : local_targets.scratch_arenas) {
        if (scratch == &arena) scratch = nullptr;
    }
    VramLoan loan = reclaim_vram(local_targets, delta);
    arena.resize(need_bytes, targets.stream);
    return loan;
}

}  // namespace seppia::models
