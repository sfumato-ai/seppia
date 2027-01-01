#include "models/common/elastic.h"

#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "models/common/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace seppia::models {
namespace {

bool debug_poison_kv_enabled() noexcept {
    static const bool enabled = env::flag("SEPPIA_DEBUG_POISON_KV").value_or(false);
    return enabled;
}

std::vector<KvPlaneSpec> snapshot_kv_specs(std::span<const KvVmmPlane> planes) {
    std::vector<KvPlaneSpec> specs;
    specs.reserve(planes.size());
    for (const KvVmmPlane& p : planes) {
        specs.push_back(KvPlaneSpec{
            .mapped_bytes = p.heap ? p.heap->mapped_bytes() : 0,
            .page_stride_bytes = p.heap ? p.page_stride_bytes : 0,
            .granularity_bytes = p.heap ? p.heap->granularity_bytes() : 0,
            .is_fallback = (p.heap == nullptr) || p.heap->is_fallback(),
            .used_bytes = p.heap ? p.heap->used_bytes() : 0,
            .chunks = p.heap ? p.heap->chunk_sizes() : std::span<const std::size_t>{},
            .reserved_bytes = p.heap ? p.heap->reserved_bytes() : 0,
        });
    }
    return specs;
}

struct PoolReturnScope {
    cuda::VmmReservoir* reservoir = nullptr;
    std::vector<cuda::VmmChunk>* pool = nullptr;
    std::size_t pre_pool_size = 0;
    bool release_donated = false;
    bool release_all_pool = false;
    bool active = true;

    ~PoolReturnScope() noexcept { release(); }

    void release() noexcept {
        if (!active || pool == nullptr) return;
        active = false;
        if (reservoir != nullptr) {
            if (release_all_pool) pool->clear();
            else if (release_donated && pool->size() > pre_pool_size) pool->resize(pre_pool_size);
            reservoir->deposit(std::move(*pool));
        } else {
            pool->clear();
        }
    }
};

struct ElasticDriverRefs {
    std::span<const KvVmmPlane> kv_planes{};
    moe::Cache* moe_cache = nullptr;
    moe::Spill* spill_moe = nullptr;
    Model* model = nullptr;
    spec::Drafter* drafter = nullptr;
    std::uint32_t* kv_generation = nullptr;
    std::unique_ptr<mem::CeilingScope>* budget = nullptr;
    std::size_t* floor_bytes = nullptr;
    Stream stream = nullptr;
    bool invalidate_before_remap = false;
};

ElasticOutcome apply_elastic(ElasticRequest req, const moe::CacheView& cache,
                             std::span<const KvPlaneSpec> initial_kv,
                             std::span<cuda::Heap* const> ordered, cuda::VmmReservoir* reservoir,
                             ElasticDriverRefs& driver) {
    for (const auto* heap : ordered) {
        if (heap && !heap->is_fallback() && heap->device() != req.device) {
            throw std::invalid_argument("VMM plane device mismatch");
        }
    }
    auto& ledger = cuda::memory_ledger();
    const mem::Resource dev_res{mem::ResourceKind::device, req.device};
    req.layers = cache.layers;
    req.live = cache.live;
    req.invalidate_before_remap = driver.invalidate_before_remap;

    std::vector<cuda::VmmChunk> pool =
        reservoir ? reservoir->take_all() : std::vector<cuda::VmmChunk>{};
    PoolReturnScope pool_scope{reservoir, &pool, pool.size(), false, false, true};

    auto extents_of = [&]() {
        std::vector<cuda::VmmExtent> out;
        out.reserve(pool.size());
        for (const auto& chunk : pool) out.push_back({chunk.bytes, chunk.device});
        return out;
    };
    auto refresh_budget = [&]() {
        ledger.refresh(cuda::observe_memory, false, std::span(&dev_res, 1));
        auto snap = ledger.snapshot();
        return mem::Snapshot{std::move(snap.limits), snap.epoch};
    };
    auto invalidate_graphs = [&]() {
        if (driver.kv_generation != nullptr) ++(*driver.kv_generation);
        if (driver.model != nullptr) driver.model->invalidate_graphs();
    };
    auto snapshot_kv = [&]() -> std::vector<KvPlaneSpec> {
        if (!driver.kv_planes.empty()) return snapshot_kv_specs(driver.kv_planes);
        return std::vector<KvPlaneSpec>(initial_kv.begin(), initial_kv.end());
    };
    auto snapshot_moe = [&]() -> std::vector<moe::PlaneSpec> {
        std::vector<moe::PlaneSpec> specs;
        if (driver.spill_moe != nullptr && !driver.spill_moe->is_fallback_vmm()) {
            specs = driver.spill_moe->cache_view().planes;
        } else if (driver.moe_cache != nullptr && driver.moe_cache->has_planes()) {
            specs = driver.moe_cache->plane_specs();
        } else {
            return cache.planes;
        }
        for (auto& mp : specs) {
            if (mp.layer_index < cache.layers.size()) {
                mp.max_slots = std::min(mp.max_slots, cache.layers[mp.layer_index].max_slots);
            }
        }
        return specs;
    };

    std::vector<KvPlaneSpec> kv_specs(initial_kv.begin(), initial_kv.end());
    std::vector<moe::PlaneSpec> moe_specs = cache.planes;
    std::vector<cuda::VmmExtent> pool_extents = extents_of();

    ElasticState state{};
    state.budget = refresh_budget();
    state.pool = pool_extents;
    state.kv_planes = kv_specs;
    state.moe_planes = moe_specs;

    for (;;) {
        const ElasticCmd cmd = step_elastic(req, state);
        state.vmm_commit_failed = false;
        state.failed_resource = {};
        state.failed_shortfall_bytes.reset();

        switch (cmd.kind) {
            case ElasticCmdKind::done: {
                pool_scope.release_donated = cmd.release_donated;
                pool_scope.release_all_pool = cmd.release_all_pool;
                pool_scope.release();
                if (cmd.trim_pools) cuda::trim_device_mem_pools(driver.stream);
                return std::move(state.outcome);
            }
            case ElasticCmdKind::fail_oom: {
                pool_scope.release_donated = false;
                pool_scope.release_all_pool = false;
                pool_scope.release();
                return std::move(state.outcome);
            }
            case ElasticCmdKind::reclaim: {
                if (cmd.invalidate_before_remap) invalidate_graphs();
                if (cmd.trim_pools) cuda::trim_device_mem_pools(driver.stream);
                if (!cmd.drop_pool_indices.empty()) {
                    std::vector<uint8_t> drop_mask(pool.size(), 0);
                    for (std::size_t idx : cmd.drop_pool_indices) {
                        if (idx < drop_mask.size()) drop_mask[idx] = 1;
                    }
                    std::vector<cuda::VmmChunk> kept;
                    kept.reserve(pool.size());
                    for (std::size_t i = 0; i < pool.size(); ++i) {
                        if (!drop_mask[i]) kept.push_back(std::move(pool[i]));
                    }
                    pool = std::move(kept);
                    pool_scope.pre_pool_size = pool.size();
                }
                if (cmd.retry_floor_bytes && driver.budget != nullptr &&
                    driver.floor_bytes != nullptr && *cmd.retry_floor_bytes < *driver.floor_bytes) {
                    *driver.floor_bytes = *cmd.retry_floor_bytes;
                    driver.budget->reset();
                    *driver.budget = std::make_unique<mem::CeilingScope>(
                        ledger, std::vector<mem::Ceiling>{{dev_res, *driver.floor_bytes, {}}});
                }
                if (cmd.reclaim_caches) {
                    if (!driver.invalidate_before_remap) invalidate_graphs();
                    if (driver.drafter != nullptr) driver.drafter->clear_caches();
                    cuda::trim_device_mem_pools(driver.stream);
                }
                pool_extents = extents_of();
                state.budget = refresh_budget();
                state.pool = pool_extents;
                break;
            }
            case ElasticCmdKind::settle_wddm: {
                if (driver.stream != nullptr) cuda::sync_setup(driver.stream);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                state.budget = refresh_budget();
                break;
            }
            case ElasticCmdKind::commit_vmm: {
                if (req.shrink && !req.is_initial_map &&
                    req.current_mapped_pages == state.outcome.plan.clamped_target_pages &&
                    !cache.layers.empty() && state.outcome.plan.counts.size() == cache.live.size()) {
                    std::size_t total_live = 0;
                    std::size_t total_next = 0;
                    std::size_t total_max = 0;
                    for (std::size_t i = 0; i < cache.layers.size(); ++i) {
                        total_live += static_cast<std::size_t>(std::max(0, cache.live[i]));
                        total_next +=
                            static_cast<std::size_t>(std::max(0, state.outcome.plan.counts[i]));
                        total_max +=
                            static_cast<std::size_t>(std::max(0, cache.layers[i].max_slots));
                    }
                    if (total_next > total_live && total_next < total_max &&
                        (total_next - total_live) * 16u < total_max) {
                        state.outcome.plan.is_noop = true;
                        state.outcome.applied = false;
                        return state.outcome;
                    }
                }
                if (cmd.prepare_remap) invalidate_graphs();
                try {
                    cuda::transfer_vmm(ordered, cmd.targets, pool);
                } catch (const mem::Exhausted& e) {
                    if (!ledger.snapshot().healthy) {
                        throw std::logic_error("failed VMM backing cleanup");
                    }
                    pool_scope.pre_pool_size = std::min(pool_scope.pre_pool_size, pool.size());
                    state.vmm_commit_failed = true;
                    state.failed_resource = e.resource;
                    state.failed_shortfall_bytes = e.shortfall_bytes;
                }
                kv_specs = snapshot_kv();
                moe_specs = snapshot_moe();
                pool_extents = extents_of();
                state.budget = refresh_budget();
                state.pool = pool_extents;
                state.kv_planes = kv_specs;
                state.moe_planes = moe_specs;
                break;
            }
        }
    }
}

ElasticVmmOutcome resize_kv(const ElasticVmmContext& ctx, int target_pages, bool shrink) {
    auto* cache_ptr = ctx.moe_cache;
    auto* spill = ctx.spill_moe ? ctx.spill_moe : (cache_ptr ? cache_ptr->spill : nullptr);
    const int cur = std::max(0, ctx.current_mapped_pages);
    const int prior = cache_ptr ? cache_ptr->live_slots : 0;
    ElasticVmmOutcome result{cur, prior, prior};

    moe::CacheView cache;
    if (!ctx.is_initial_map) {
        if (spill && !spill->is_fallback_vmm()) cache = spill->cache_view();
        else if (cache_ptr && cache_ptr->has_planes()) cache = cache_ptr->cache_view();
    }
    std::vector<cuda::Heap*> heaps;
    heaps.reserve(ctx.kv_planes.size() + cache.heaps.size());
    for (const auto& p : ctx.kv_planes) heaps.push_back(p.page_stride_bytes ? p.heap : nullptr);
    heaps.insert(heaps.end(), cache.heaps.begin(), cache.heaps.end());

    int device = -1;
    for (cuda::Heap* h : heaps) {
        if (h != nullptr && h->device() >= 0) {
            device = h->device();
            break;
        }
    }
    if (device < 0) CUDA_CHECK(cudaGetDevice(&device));
    cuda::DeviceScope guard(device);
    auto& ledger = cuda::memory_ledger();
    const mem::Resource resource{mem::ResourceKind::device, device};
    std::size_t floor_bytes = ctx.vram_floor_bytes;
    if (!ctx.is_initial_map) {
        if (const auto active = ledger.probe(resource); active && active->account.floor_bytes > 0) {
            floor_bytes = std::min(floor_bytes, active->account.floor_bytes);
        }
        if (shrink && ctx.retry_vram_floor_bytes) {
            floor_bytes = std::min(floor_bytes, *ctx.retry_vram_floor_bytes);
        }
    }
    auto budget = std::make_unique<mem::CeilingScope>(
        ledger, std::vector<mem::Ceiling>{{resource, floor_bytes, {}}});

    const auto kv = snapshot_kv_specs(ctx.kv_planes);
    cuda::sync_setup(ctx.stream);
    for (Stream aux : ctx.aux_sync_streams) {
        if (aux != nullptr && aux != ctx.stream) cuda::sync_setup(aux);
    }
    if (spill) spill->fence_lending(ctx.stream);
    const std::size_t elastic_headroom_bytes =
        (!ctx.is_initial_map && !cache.layers.empty()) ? ctx.elastic_headroom_bytes
                                                       : std::size_t{0};
    const ElasticRequest req{
        .current_mapped_pages = cur,
        .init_mapped_pages = ctx.init_mapped_pages,
        .max_pages = ctx.max_pages,
        .target_pages = target_pages,
        .min_target_pages = ctx.min_target_pages,
        .shrink = shrink,
        .is_initial_map = ctx.is_initial_map,
        .is_wddm = ctx.is_wddm,
        .release_to_driver = ctx.release_to_driver,
        .invalidate_before_remap = ctx.invalidate_before_remap,
        .device = device,
        .retry_vram_floor_bytes = ctx.retry_vram_floor_bytes,
        .elastic_headroom_bytes = elastic_headroom_bytes,
    };

    ElasticDriverRefs driver{
        .kv_planes = ctx.kv_planes,
        .moe_cache = cache_ptr,
        .spill_moe = spill,
        .model = ctx.model,
        .drafter = ctx.drafter,
        .kv_generation = ctx.kv_generation,
        .budget = &budget,
        .floor_bytes = &floor_bytes,
        .stream = ctx.stream,
        .invalidate_before_remap = ctx.invalidate_before_remap,
    };
    const ElasticOutcome applied = apply_elastic(req, cache, kv, heaps, ctx.reservoir, driver);
    if (ctx.model != nullptr && ctx.reservoir != nullptr) {
        ctx.model->set_kv_reservoir_bytes(ctx.reservoir->cached_bytes());
    }
    const bool reclaimed_graphs =
        applied.caches_reclaimed && !ctx.invalidate_before_remap &&
        (ctx.model != nullptr || ctx.kv_generation != nullptr);
    result.graphs_invalidated = applied.graphs_invalidated || reclaimed_graphs;
    result.oom_clamped = applied.oom_clamped;
    if (applied.plan.is_noop && !applied.applied) return result;

    if (!applied.applied) {
        if (ctx.is_initial_map) {
            throw mem::Exhausted(applied.plan.fit.resource, "initial VMM backing",
                                 applied.shortfall_bytes, applied.plan.cold_bytes);
        }
        if (!shrink) {
            result.oom_clamped = true;
            perf::state().note("kv_grow_oom_clamped", "VMM KV growth exceeds the admitted budget");
        }
        return result;
    }

    auto commit_moe_counts = [&](std::span<const int> counts) {
        if (counts.size() == cache.live.size() && !std::ranges::equal(counts, cache.live)) {
            if (spill) {
                spill->commit_slots(counts, ctx.stream);
            } else if (cache_ptr) {
                const auto bind_dispatch = [m = ctx.model](bool direct, bool trim_inactive) {
                    if (m != nullptr && m->moe() != nullptr) {
                        m->moe()->bind_expert_dispatch(direct, trim_inactive);
                    }
                };
                cache_ptr->commit_slots(counts, ctx.stream, bind_dispatch);
            }
        }
        if (ctx.model != nullptr && ctx.model->moe() != nullptr) {
            ctx.model->moe()->refresh_stats();
        }
        result.next_moe_slots = cache_ptr ? cache_ptr->live_slots : 0;
        if (cache_ptr && result.next_moe_slots != prior) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "%s: kv-%s %d -> %d pages, moe-cache %d -> %d/%d slots",
                          ctx.log_prefix ? ctx.log_prefix : "vmm", shrink ? "shrink" : "grow", cur,
                          result.mapped_pages, prior, result.next_moe_slots, cache_ptr->max_slots);
            log::info(msg);
        }
    };

    const int fill_byte = debug_poison_kv_enabled() ? 0xFF : 0x00;
    try {
        for (std::size_t i = 0; i < kv.size(); ++i) {
            auto* heap = heaps[i];
            if (!heap) continue;
            const auto before = kv[i].mapped_bytes;
            const auto target = applied.plan.targets[i].bytes;
            if (heap->is_fallback() && target > before) heap->grow(target);
            if (target > before && ctx.kv_planes[i].base) {
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(ctx.kv_planes[i].base) + before,
                                           fill_byte, target - before, ctx.stream));
            }
        }
        result.mapped_pages = applied.plan.clamped_target_pages;
        commit_moe_counts(applied.plan.counts);
    } catch (...) {
        cuda::drain_teardown(ctx.stream);
        for (std::size_t i = 0; i < kv.size(); ++i) {
            auto* heap = heaps[i];
            if (!heap || heap->is_fallback()) continue;
            if (heap->mapped_bytes() > kv[i].mapped_bytes) {
                try {
                    heap->shrink(kv[i].mapped_bytes);
                } catch (...) {
                }
            }
        }
        throw;
    }

    if (shrink && !cache.layers.empty() &&
        applied.plan.clamped_target_pages <= std::max(1, ctx.init_mapped_pages)) {
        bool still_degraded = false;
        for (std::size_t i = 0; i < cache.layers.size(); ++i) {
            const int cur_slots =
                i < applied.plan.counts.size() ? applied.plan.counts[i] : cache.live[i];
            still_degraded |= cur_slots < cache.layers[i].effective_restore_target();
        }
        if (still_degraded) {
            perf::state().note("expert_restore_pressure", "retained the backed cache prefix");
        }
    }
    return result;
}

}  // namespace

ElasticVmmOutcome elastic_vmm_grow(const ElasticVmmContext& ctx, int target_pages) {
    return resize_kv(ctx, target_pages, false);
}

ElasticVmmOutcome elastic_vmm_shrink(const ElasticVmmContext& ctx, int target_pages) {
    return resize_kv(ctx, target_pages, true);
}

}  // namespace seppia::models
