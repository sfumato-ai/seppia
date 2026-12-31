#include "models/common/reclaim.h"

#include "core/perf.h"
#include "cuda/arena.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "cuda/vmm.h"
#include "models/common/elastic.h"
#include "models/common/model.h"
#include "moe/cache.h"
#include "moe/spill.h"
#include "seppia/spec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

namespace seppia::models {

VramLoan::~VramLoan() noexcept { release(); }

VramLoan::VramLoan(VramLoan&& other) noexcept
    : moe_cache_(std::exchange(other.moe_cache_, nullptr)),
      spill_moe_(std::exchange(other.spill_moe_, nullptr)),
      model_(std::exchange(other.model_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      prev_lent_bytes_(std::exchange(other.prev_lent_bytes_, 0)),
      lent_bytes_(std::exchange(other.lent_bytes_, 0)),
      armed_(std::exchange(other.armed_, false)),
      did_reclaim_(std::exchange(other.did_reclaim_, false)) {}

VramLoan& VramLoan::operator=(VramLoan&& other) noexcept {
    if (this == &other) return *this;
    release();
    moe_cache_ = std::exchange(other.moe_cache_, nullptr);
    spill_moe_ = std::exchange(other.spill_moe_, nullptr);
    model_ = std::exchange(other.model_, nullptr);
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
        } else if (moe_cache_ != nullptr) {
            if (moe_cache_->lent_bytes() > prev_lent_bytes_) {
                const auto bind_dispatch = [m = model_](bool direct, bool trim_inactive) {
                    if (m != nullptr && m->moe() != nullptr) m->moe()->bind_expert_dispatch(direct, trim_inactive);
                };
                moe_cache_->restore_vram(prev_lent_bytes_, stream_, bind_dispatch);
            }
        }
        if (model_ != nullptr && model_->moe() != nullptr) model_->moe()->refresh_stats();
    } catch (...) {
        (void)cudaGetLastError();
    }
    moe_cache_ = nullptr;
    spill_moe_ = nullptr;
    model_ = nullptr;
    stream_ = nullptr;
    prev_lent_bytes_ = 0;
    lent_bytes_ = 0;
}

VramLoan reclaim_vram(const ReclaimTargets& targets, std::size_t need_bytes) {
    VramLoan loan{};
    if (need_bytes == 0) return loan;

    moe::Spill* const spill =
        targets.spill_moe ? targets.spill_moe
                          : (targets.moe_cache ? targets.moe_cache->spill : nullptr);
    moe::Cache* const cache =
        (spill == nullptr && targets.moe_cache && targets.moe_cache->has_planes())
            ? targets.moe_cache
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
                          (cache != nullptr && cache->has_planes()));
        const std::size_t prev_lent =
            can_moe ? (spill != nullptr ? spill->lent_bytes() : cache->lent_bytes())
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
                if (targets.model != nullptr) targets.model->set_kv_reservoir_bytes(0);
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
                        loan.moe_cache_ = nullptr;
                        loan.stream_ = targets.stream;
                        loan.prev_lent_bytes_ = prev_lent;
                        loan.lent_bytes_ = actual;
                        loan.armed_ = true;
                        loan.did_reclaim_ = true;
                    }
                } else if (cache != nullptr) {
                    const auto bind_dispatch = [m = targets.model](bool direct, bool trim_inactive) {
                        if (m != nullptr && m->moe() != nullptr) m->moe()->bind_expert_dispatch(direct, trim_inactive);
                    };
                    actual = cache->lend_vram(step.target_lent_bytes, targets.stream,
                                              targets.reservoir, bind_dispatch);
                    if (actual > prev_lent) {
                        loan.spill_moe_ = nullptr;
                        loan.moe_cache_ = cache;
                        loan.model_ = targets.model;
                        loan.stream_ = targets.stream;
                        loan.prev_lent_bytes_ = prev_lent;
                        loan.lent_bytes_ = actual;
                        loan.armed_ = true;
                        loan.did_reclaim_ = true;
                    }
                }
                if (targets.model != nullptr && targets.model->moe() != nullptr) {
                    targets.model->moe()->refresh_stats();
                }
                if (targets.reservoir != nullptr && targets.reservoir->cached_bytes() > 0) {
                    targets.reservoir->clear();
                    reservoir_cleared = true;
                    loan.did_reclaim_ = true;
                }
                if (targets.model != nullptr && targets.reservoir != nullptr) {
                    targets.model->set_kv_reservoir_bytes(targets.reservoir->cached_bytes());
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
