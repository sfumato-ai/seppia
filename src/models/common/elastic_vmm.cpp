#include "models/common/elastic_vmm.h"

#include "core/capacity.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/perf.h"
#include "kernels/moe/cache.h"
#include "models/common/model.h"
#include "models/common/spill_moe.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

namespace seppia::model {
namespace {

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

void grow_and_zero_plane(const KvVmmPlane& plane, std::size_t target_bytes, Stream stream,
                         cuda::VmmReservoir* reservoir) {
    if (plane.heap == nullptr || target_bytes <= plane.heap->mapped_bytes()) {
        return;
    }
    const std::size_t prev = plane.heap->mapped_bytes();
    cuda::vmm_grow_elastic(*plane.heap, target_bytes, reservoir, plane.chunk_bytes);
    if (plane.heap->mapped_bytes() > prev && plane.base != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(plane.base) + prev, 0,
                                   plane.heap->mapped_bytes() - prev,
                                   static_cast<cudaStream_t>(stream)));
    }
}

std::vector<MoePlaneSpec> snapshot_moe_specs(const MoeCacheBank& bank) {
    std::vector<MoePlaneSpec> specs;
    specs.reserve(bank.planes.size());
    for (const MoeCachePlane& mp : bank.planes) specs.push_back(mp.spec());
    return specs;
}

}  // namespace

std::size_t MoeCacheBank::add_layer(int id, int experts, int slots, int fetch, int floor,
                                    bool elastic, kernels::Expert& ex,
                                    kernels::moe::cache::Table& table,
                                    std::span<const cuda::PinnedHost> pinned,
                                    cuda::Heap& storage, Stream stream) {
    namespace cache = kernels::moe::cache;
    const auto metadata = cache::bytes(experts, slots, fetch);
    const auto count = checked::add(slots, fetch);
    std::array<const void*, cache::k_max_planes> pointers{
        ex.w13, ex.w13_scale, ex.w13_factor, ex.w2, ex.w2_scale, ex.w2_factor};
    std::array<std::size_t, cache::k_max_planes> stride{};
    for (std::size_t i = 0; i < pointers.size(); ++i) {
        if (!pointers[i]) continue;
        if (i == 2 || i == 5) {
            stride[i] = sizeof(float);
            continue;
        }
        const auto source = std::ranges::find_if(
            pinned, [&](const auto& allocation) { return allocation.device_ptr() == pointers[i]; });
        if (source == pinned.end() || source->bytes() == 0 || source->bytes() % experts) return 0;
        stride[i] = source->bytes() / experts;
    }
    const auto granularity = elastic ? cuda::vmm_granularity_bytes() : 0;
    const auto can_lend = [&](std::size_t step) {
        return granularity && checked::mul(count, step) >= granularity;
    };
    const int live = std::ranges::any_of(stride, can_lend) ? floor : slots;
    table = cache::bind(storage.alloc(metadata, 256), experts, slots, fetch, live);
    auto backed = metadata;
    for (std::size_t i = 0; i < pointers.size(); ++i) {
        if (!pointers[i]) continue;
        const auto total = checked::mul(count, stride[i]);
        void* dst;
        if (can_lend(stride[i])) {
            auto& plane = planes.emplace_back();
            plane.layer_index = layers.size();
            plane.max_slots = slots;
            plane.fetch_scratch_slots = fetch;
            plane.stride_bytes = stride[i];
            plane.chunk_bytes = granularity;
            plane.heap.reserve(total);
            const auto base = checked::mul(checked::add(fetch, live), stride[i]);
            plane.heap.grow(base, checked::round_up(base, granularity));
            dst = plane.heap.base();
            backed = checked::add(backed, plane.heap.mapped_bytes());
        } else {
            dst = storage.alloc(total, 256);
            backed = checked::add(backed, total);
        }
        table.planes[table.plane_count++] = {
            static_cast<const std::byte*>(pointers[i]), static_cast<std::byte*>(dst), stride[i]};
        pointers[i] = dst;
    }
    ex.w13 = pointers[0];
    ex.w13_scale = pointers[1];
    ex.w13_factor = static_cast<const float*>(pointers[2]);
    ex.w2 = pointers[3];
    ex.w2_scale = pointers[4];
    ex.w2_factor = static_cast<const float*>(pointers[5]);
    cache::seed(table, stream);
    floor_slots = live_slots = tables.empty() ? live : std::min(live_slots, live);
    max_slots = tables.empty() ? slots : std::min(max_slots, slots);
    layers.push_back({id, live, slots, 1});
    tables.push_back(&table);
    return backed;
}

void MoeCacheBank::report(std::span<gpu::LayerExpertPlan> placement) const {
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto layer = std::ranges::find(placement, layers[i].layer, &gpu::LayerExpertPlan::layer);
        if (layer == placement.end()) throw std::logic_error("unplanned expert layer");
        layer->primary_vram_slots = tables.at(i)->live_slots;
        layer->fetch_scratch_slots = tables.at(i)->fetch_scratch_slots;
    }
}

void MoeCacheBank::fill(int device, Stream stream,
                        const std::function<void(bool)>& bind_dispatch) {
    if (planes.empty() || layers.empty()) return;
    namespace cache = kernels::moe::cache;
    auto& ledger = cuda::memory_ledger();
    const auto verify = [&] {
        cuda::sync_setup(stream);
        ledger.refresh(cuda::observe_memory);
        ledger.verify();
    };
    verify();
    const auto base = snapshot_moe_specs(*this);
    const auto snapshot = ledger.snapshot();
    auto counts = fit_cache_prefix({snapshot.limits, snapshot.epoch}, device, layers, base);
    const auto seed = [&] {
        for (std::size_t i = 0; i < tables.size(); ++i) {
            auto& table = *tables[i];
            if (table.live_slots == counts[i]) continue;
            cache::resize(table, counts[i], stream);
            cache::seed(table, stream);
        }
    };
    try {
        for (auto& plane : planes) {
            const auto target = moe_plane_target_bytes(plane.spec(), counts.at(plane.layer_index));
            if (target > plane.heap.mapped_bytes()) plane.heap.grow(target, plane.chunk_bytes);
        }
        seed();
        verify();
        const bool direct = std::ranges::all_of(tables, [](const auto* table) {
            return table->live_slots == table->experts && !table->fetch_scratch_slots;
        });
        if (direct) {
            for (auto* table : tables) {
                table->has_remapped = false;
                table->min_occupied_slots = table->experts;
            }
            try {
                bind_dispatch(true);
                verify();
            } catch (const admission::Exhausted&) {
                cuda::sync_setup(stream);
                bind_dispatch(false);
                for (std::size_t i = 0; i < tables.size(); ++i) {
                    auto& table = *tables[i];
                    table.min_occupied_slots = layers[i].floor_slots;
                    table.has_remapped = table.min_occupied_slots < table.experts;
                }
                verify();
                perf::state().note_engine("expert_dispatch_pressure",
                                          "retained the prepared remapping graphs");
            }
        }
    } catch (const admission::Exhausted&) {
        cuda::sync_setup(stream);
        for (std::size_t i = 0; i < layers.size(); ++i) counts[i] = layers[i].floor_slots;
        seed();
        cuda::sync_setup(stream);
        for (std::size_t i = 0; i < planes.size(); ++i) {
            auto& heap = planes[i].heap;
            if (heap.mapped_bytes() > base[i].mapped_bytes) heap.shrink(base[i].mapped_bytes);
            if (heap.mapped_bytes() != base[i].mapped_bytes) {
                throw std::logic_error("failed to restore the protected cache");
            }
        }
        verify();
        perf::state().note_engine("expert_fill_pressure", "retained the prepared cache");
    }
    for (std::size_t i = 0; i < layers.size(); ++i) layers[i].max_slots = counts[i];
    live_slots = max_slots = *std::ranges::min_element(counts);
}

bool MoeCacheBank::set_slots(int target_slots, Stream stream, cuda::VmmReservoir* reservoir,
                             Stream aux_sync_stream) {
    if (!has_planes()) return false;
    target_slots = std::clamp(target_slots, floor_slots, max_slots);
    if (target_slots == live_slots) return false;

    struct Resize {
        std::size_t previous_bytes;
        std::size_t target_bytes;
    };
    std::vector<Resize> sizes;
    sizes.reserve(planes.size());
    for (const auto& mp : planes) {
        sizes.push_back({mp.heap.mapped_bytes(), moe_plane_target_bytes(mp.spec(), target_slots)});
    }

    auto any_active = [&]() noexcept {
        for (const kernels::moe::cache::Table* t : tables) {
            if (t != nullptr && t->active()) return true;
        }
        return false;
    };
    const bool was_active = any_active();

    if (target_slots < live_slots) {
        for (kernels::moe::cache::Table* t : tables) {
            if (t != nullptr && t->is_backed()) {
                const int lt = std::min(target_slots, t->slots);
                kernels::moe::cache::resize(*t, lt, static_cast<cudaStream_t>(stream));
            }
        }
        cuda::sync_setup(stream);
        if (aux_sync_stream != nullptr) cuda::sync_setup(aux_sync_stream);
        for (std::size_t i = 0; i < planes.size(); ++i) {
            (void)cuda::vmm_shrink_elastic(planes[i].heap, sizes[i].target_bytes, nullptr, reservoir);
        }
        live_slots = target_slots;
    } else {
        std::size_t grown = 0;
        try {
            for (; grown < planes.size(); ++grown) {
                MoeCachePlane& mp = planes[grown];
                cuda::vmm_grow_elastic(mp.heap, sizes[grown].target_bytes, reservoir, mp.chunk_bytes);
            }
        } catch (...) {
            (void)cudaGetLastError();
            for (std::size_t i = 0; i <= grown && i < planes.size(); ++i) {
                MoeCachePlane& mp = planes[i];
                (void)cuda::vmm_shrink_elastic(mp.heap, sizes[i].previous_bytes, nullptr, reservoir);
            }
            return false;
        }
        for (kernels::moe::cache::Table* t : tables) {
            if (t != nullptr && t->is_backed()) {
                const int lt = std::min(target_slots, t->slots);
                kernels::moe::cache::resize(*t, lt, static_cast<cudaStream_t>(stream));
            }
        }
        live_slots = target_slots;
    }
    return was_active != any_active();
}

ElasticVmmResult ElasticVmmController::grow(const ElasticVmmContext& ctx, int target_pages) {
    const int cur_pages = std::max(0, ctx.current_mapped_pages);
    const int prev_moe = ctx.moe_bank ? ctx.moe_bank->live_slots : 0;
    const std::vector<KvPlaneSpec> kv_specs = snapshot_kv_specs(ctx.kv_planes);
    const std::vector<MoePlaneSpec> moe_specs =
        (ctx.moe_bank != nullptr && ctx.moe_bank->has_planes()) ? snapshot_moe_specs(*ctx.moe_bank)
                                                                : std::vector<MoePlaneSpec>{};
    const std::size_t prev_spill_lent = ctx.spill_moe ? ctx.spill_moe->lent_bytes() : 0;

    ElasticStepInput step_in{};
    step_in.current_mapped_pages = cur_pages;
    step_in.init_mapped_pages = ctx.init_mapped_pages;
    step_in.max_pages = ctx.max_pages;
    step_in.target_pages = target_pages;
    step_in.is_initial_map = ctx.is_initial_map;
    step_in.usable_vram_above_floor_bytes =
        ctx.is_initial_map ? 0 : vram::usable_bytes_above_floor(-1, ctx.vram_floor_bytes);
    step_in.reservoir_cached_bytes = ctx.reservoir ? ctx.reservoir->cached_bytes() : 0;
    step_in.spill_lent_bytes = prev_spill_lent;
    step_in.has_spill_moe = (ctx.spill_moe != nullptr);
    step_in.moe_live_slots = prev_moe;
    step_in.moe_floor_slots = ctx.moe_bank ? ctx.moe_bank->floor_slots : 0;
    step_in.moe_max_slots = ctx.moe_bank ? ctx.moe_bank->max_slots : 0;

    ElasticStepPlan step = plan_elastic_grow_step(step_in, kv_specs, moe_specs);
    if (step.is_noop) {
        return ElasticVmmResult{
            .mapped_pages = cur_pages,
            .prev_moe_slots = prev_moe,
            .next_moe_slots = prev_moe,
            .graphs_invalidated = false,
            .oom_clamped = false,
        };
    }
    const int target = step.clamped_target_pages;

    bool graphs_invalidated = false;
    if (!ctx.is_initial_map && step.kv_delta_bytes > 0) {
        if (ctx.spill_moe != nullptr && step.next_spill_lent_bytes > prev_spill_lent) {
            (void)ctx.spill_moe->set_kv_lend_bytes(step.next_spill_lent_bytes, ctx.stream);
            step_in.usable_vram_above_floor_bytes =
                vram::usable_bytes_above_floor(-1, ctx.vram_floor_bytes);
            step_in.reservoir_cached_bytes = ctx.reservoir ? ctx.reservoir->cached_bytes() : 0;
            step_in.spill_lent_bytes = ctx.spill_moe->lent_bytes();
            step_in.has_spill_moe = false;
            step = plan_elastic_grow_step(step_in, kv_specs, moe_specs);
        }
        if (ctx.moe_bank != nullptr && ctx.moe_bank->has_planes() &&
            step.next_moe_slots < ctx.moe_bank->live_slots) {
            if (ctx.moe_bank->set_slots(step.next_moe_slots, ctx.stream, ctx.reservoir,
                                        ctx.aux_sync_stream)) {
                graphs_invalidated = true;
            }
        }
    }

    try {
        for (std::size_t i = 0; i < ctx.kv_planes.size(); ++i) {
            grow_and_zero_plane(ctx.kv_planes[i], kv_plane_target_bytes(kv_specs[i], target),
                                ctx.stream, ctx.reservoir);
        }
    } catch (...) {
        (void)cudaGetLastError();
        cuda::drain_teardown(ctx.stream);
        if (ctx.aux_sync_stream != nullptr) cuda::drain_teardown(ctx.aux_sync_stream);
        for (std::size_t i = 0; i < ctx.kv_planes.size(); ++i) {
            const KvVmmPlane& p = ctx.kv_planes[i];
            if (p.heap == nullptr || p.heap->is_fallback()) continue;
            if (p.heap->mapped_bytes() > kv_specs[i].mapped_bytes) {
                (void)cuda::vmm_shrink_elastic(*p.heap, kv_specs[i].mapped_bytes, nullptr,
                                               ctx.reservoir);
            }
        }
        try {
            if (ctx.spill_moe != nullptr && ctx.spill_moe->lent_bytes() > prev_spill_lent) {
                (void)ctx.spill_moe->set_kv_lend_bytes(prev_spill_lent, ctx.stream);
            }
            if (ctx.moe_bank != nullptr && ctx.moe_bank->live_slots < prev_moe) {
                if (ctx.moe_bank->set_slots(prev_moe, ctx.stream, ctx.reservoir,
                                            ctx.aux_sync_stream)) {
                    graphs_invalidated = true;
                }
            }
        } catch (...) {
            (void)cudaGetLastError();
        }
        if (ctx.reservoir != nullptr) ctx.reservoir->clear();
        if (ctx.is_initial_map) throw;
        perf::state().note("kv_grow_oom_clamped",
                           "VMM KV grow hit VRAM ceiling; rolled back cleanly");
        return ElasticVmmResult{
            .mapped_pages = cur_pages,
            .prev_moe_slots = prev_moe,
            .next_moe_slots = ctx.moe_bank ? ctx.moe_bank->live_slots : 0,
            .graphs_invalidated = graphs_invalidated,
            .oom_clamped = true,
        };
    }

    if (ctx.reservoir != nullptr) ctx.reservoir->clear();
    const int next_moe = ctx.moe_bank ? ctx.moe_bank->live_slots : 0;
    if (!ctx.is_initial_map && ctx.moe_bank != nullptr && next_moe != prev_moe) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "%s: kv-grow %d -> %d pages, moe-cache %d -> %d/%d slots",
                      ctx.log_prefix ? ctx.log_prefix : "vmm", cur_pages, target, prev_moe,
                      next_moe, ctx.moe_bank->max_slots);
        log::info(msg);
    }
    return ElasticVmmResult{
        .mapped_pages = target,
        .prev_moe_slots = prev_moe,
        .next_moe_slots = next_moe,
        .graphs_invalidated = true,
        .oom_clamped = false,
    };
}

ElasticVmmResult ElasticVmmController::shrink(const ElasticVmmContext& ctx, int target_pages) {
    const int cur_pages = std::max(0, ctx.current_mapped_pages);
    const int prev_moe = ctx.moe_bank ? ctx.moe_bank->live_slots : 0;
    const std::vector<KvPlaneSpec> kv_specs = snapshot_kv_specs(ctx.kv_planes);
    const std::vector<MoePlaneSpec> moe_specs =
        (ctx.moe_bank != nullptr && ctx.moe_bank->has_planes()) ? snapshot_moe_specs(*ctx.moe_bank)
                                                                : std::vector<MoePlaneSpec>{};

    ElasticStepInput step_in{};
    step_in.current_mapped_pages = cur_pages;
    step_in.init_mapped_pages = ctx.init_mapped_pages;
    step_in.max_pages = ctx.max_pages;
    step_in.target_pages = target_pages;
    step_in.spill_lent_bytes = ctx.spill_moe ? ctx.spill_moe->lent_bytes() : 0;
    step_in.has_spill_moe = (ctx.spill_moe != nullptr);
    step_in.moe_live_slots = prev_moe;
    step_in.moe_floor_slots = ctx.moe_bank ? ctx.moe_bank->floor_slots : 0;
    step_in.moe_max_slots = ctx.moe_bank ? ctx.moe_bank->max_slots : 0;

    const ElasticStepPlan pre_step = plan_elastic_shrink_step(step_in, kv_specs, moe_specs);
    if (pre_step.is_noop) {
        return ElasticVmmResult{
            .mapped_pages = cur_pages,
            .prev_moe_slots = prev_moe,
            .next_moe_slots = prev_moe,
            .graphs_invalidated = false,
            .oom_clamped = false,
        };
    }
    const int target = pre_step.clamped_target_pages;

    cuda::sync_setup(ctx.stream);
    if (ctx.aux_sync_stream != nullptr) cuda::sync_setup(ctx.aux_sync_stream);

    cuda::VmmReservoir* const res = pre_step.keep_reservoir_for_moe ? ctx.reservoir : nullptr;
    for (std::size_t i = 0; i < ctx.kv_planes.size(); ++i) {
        if (kv_specs[i].is_fallback) continue;
        const std::size_t keep_bytes = kv_plane_target_bytes(kv_specs[i], target);
        (void)cuda::vmm_shrink_elastic(*ctx.kv_planes[i].heap, keep_bytes, nullptr, res);
    }

    if (ctx.spill_moe != nullptr && ctx.spill_moe->lent_bytes() > 0) {
        (void)ctx.spill_moe->set_kv_lend_bytes(pre_step.next_spill_lent_bytes, ctx.stream);
    }
    if (ctx.moe_bank != nullptr && ctx.moe_bank->is_degraded()) {
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            free_b = 0;
        }
        ElasticStepInput post_in = step_in;
        post_in.usable_vram_above_floor_bytes =
            vram::usable_bytes_above_floor(-1, ctx.vram_floor_bytes);
        post_in.reservoir_cached_bytes = ctx.reservoir ? ctx.reservoir->cached_bytes() : 0;
        post_in.raw_free_vram_bytes = free_b;
        const std::vector<KvPlaneSpec> post_kv = snapshot_kv_specs(ctx.kv_planes);
        const ElasticStepPlan post_step = plan_elastic_shrink_step(post_in, post_kv, moe_specs);
        if (post_step.next_moe_slots > ctx.moe_bank->live_slots) {
            (void)ctx.moe_bank->set_slots(post_step.next_moe_slots, ctx.stream, ctx.reservoir,
                                          ctx.aux_sync_stream);
        }
    }

    if (ctx.reservoir != nullptr) ctx.reservoir->clear();
    const int next_moe = ctx.moe_bank ? ctx.moe_bank->live_slots : 0;
    if (ctx.moe_bank != nullptr && next_moe != prev_moe) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "%s: kv-shrink %d -> %d pages, moe-cache %d -> %d/%d slots",
                      ctx.log_prefix ? ctx.log_prefix : "vmm", cur_pages, target, prev_moe,
                      next_moe, ctx.moe_bank->max_slots);
        log::info(msg);
    }
    return ElasticVmmResult{
        .mapped_pages = target,
        .prev_moe_slots = prev_moe,
        .next_moe_slots = next_moe,
        .graphs_invalidated = true,
        .oom_clamped = false,
    };
}

models::ElasticCacheState summarize_elastic_cache_state(const MoeCacheBank& bank,
                                                        const models::SpillMoe* spill) noexcept {
    models::ElasticCacheState out{};
    if (spill != nullptr) {
        out.spill_lent_bytes = spill->lent_bytes();
        const int n = spill->layer_count();
        for (int i = 0; i < n; ++i) {
            out.live_slots += spill->live_slots(i);
            out.max_slots += spill->max_slots(i);
        }
        return out;
    }
    if (bank.has_planes()) {
        out.live_slots = bank.live_slots;
        out.max_slots = bank.max_slots;
    }
    return out;
}

SpillStats summarize_spill_stats(const MoeCacheBank& bank, const models::SpillMoe* spill,
                                 const gpu::MemoryPlan& plan) noexcept {
    const MoeCacheBankSnapshot snap{
        .has_planes = bank.has_planes(),
        .is_degraded = bank.is_degraded(),
        .table_count = static_cast<int>(bank.tables.size()),
        .live_slots = bank.live_slots,
        .max_slots = bank.max_slots,
    };
    const SpillStats spill_stats = spill != nullptr ? spill->stats() : SpillStats{};
    return summarize_spill_stats_host(snap, spill != nullptr ? &spill_stats : nullptr, plan);
}

}  // namespace seppia::model
