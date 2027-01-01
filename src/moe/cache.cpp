#include "moe/cache.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "cuda/vmm.h"
#include "moe/spill.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::moe {
namespace {

struct PoolReturnScope {
    cuda::VmmReservoir* reservoir = nullptr;
    std::vector<cuda::VmmChunk>* pool = nullptr;
    bool release_all = false;

    ~PoolReturnScope() noexcept { release(); }

    void release() noexcept {
        if (pool == nullptr) return;
        if (reservoir != nullptr) {
            if (release_all) pool->clear();
            reservoir->deposit(std::move(*pool));
        } else {
            pool->clear();
        }
        pool = nullptr;
    }
};

}  // namespace

std::vector<int> restore_vmm(const CacheView& view, int device,
                                 cuda::VmmReservoir* reservoir, Stream stream) {
    if (view.layers.empty() || view.planes.empty() || view.heaps.empty()) return view.live;
    cuda::DeviceScope dev_guard(device);
    auto& ledger = cuda::memory_ledger();
    const mem::Resource dev_res{mem::ResourceKind::device, device};

    std::vector<cuda::VmmChunk> pool =
        reservoir ? reservoir->take_all() : std::vector<cuda::VmmChunk>{};
    PoolReturnScope pool_scope{reservoir, &pool, false};

    const auto refresh = [&]() {
        ledger.refresh(cuda::observe_memory, false, std::span(&dev_res, 1));
        auto snap = ledger.snapshot();
        return mem::Snapshot{std::move(snap.limits), snap.epoch};
    };
    const auto extents_of = [&]() {
        std::vector<cuda::VmmExtent> out;
        out.reserve(pool.size());
        for (const auto& chunk : pool) out.push_back({chunk.bytes, chunk.device});
        return out;
    };
    const auto snapshot_planes = [&]() {
        std::vector<PlaneSpec> out = view.planes;
        for (std::size_t i = 0; i < out.size(); ++i) {
            const cuda::Heap* h = view.heaps[i];
            if (h == nullptr) continue;
            out[i].mapped_bytes = h->mapped_bytes();
            out[i].granularity_bytes = h->granularity_bytes();
            out[i].is_fallback = h->is_fallback();
            out[i].used_bytes = h->used_bytes();
            out[i].chunks = h->chunk_sizes();
            out[i].reserved_bytes = h->reserved_bytes();
        }
        return out;
    };

    const auto try_commit_counts = [&](std::span<const int> counts) -> bool {
        const auto cur_planes = snapshot_planes();
        auto pool_extents = extents_of();
        std::vector<cuda::VmmTarget> targets;
        targets.reserve(cur_planes.size());
        for (const auto& plane : cur_planes) {
            const std::size_t target_bytes =
                plane_target_bytes(plane, counts[plane.layer_index]);
            const auto& t = targets.emplace_back(cuda::VmmTarget::for_plane(plane, target_bytes));
            for (const auto size : plane.chunks.last(t.donated)) {
                pool_extents.push_back({size, device});
            }
        }
        std::size_t cold_bytes = 0;
        for (std::size_t i = 0; i < cur_planes.size(); ++i) {
            const auto& plane = cur_planes[i];
            auto& target = targets[i];
            if (plane.is_fallback || target.bytes <= plane.mapped_bytes) continue;
            target.cold = cuda::take_compatible(
                std::span(pool_extents), device, target.bytes - plane.mapped_bytes,
                plane.granularity_bytes, [&](std::size_t idx) {
                    target.borrowed.push_back(idx);
                    pool_extents[idx].bytes = 0;
                });
            while (!pool_extents.empty() && !pool_extents.back().bytes) pool_extents.pop_back();
            cold_bytes = checked::add(cold_bytes, target.cold);
        }
        const auto snap = refresh();
        mem::PhaseCost cost{mem::Phase::fill, 1, dev_res, cold_bytes, 0};
        const auto fit = mem::simulate(snap, std::span(&cost, 1));
        if (!fit) return false;
        try {
            cuda::transfer_vmm(view.heaps, targets, pool);
            return true;
        } catch (const mem::Exhausted&) {
            if (!ledger.snapshot().healthy) throw std::logic_error("failed VMM backing cleanup");
            return false;
        }
    };

    const mem::CacheSchedule schedule(view.layers);
    std::size_t live_prefix = 0;
    for (std::size_t i = 0; i < view.layers.size(); ++i) {
        live_prefix = checked::add(live_prefix, view.live[i] - view.layers[i].floor_slots);
    }
    const std::size_t full_prefix = schedule.extra_slots();
    if (full_prefix <= live_prefix) {
        pool_scope.release_all = true;
        pool_scope.release();
        cuda::trim_device_mem_pools(stream);
        return view.live;
    }

    const auto full_counts = schedule.prefix(full_prefix);
    if (try_commit_counts(full_counts)) {
        pool_scope.release_all = true;
        pool_scope.release();
        cuda::trim_device_mem_pools(stream);
        return full_counts;
    }

    if (!pool.empty()) {
        pool.clear();
        if (try_commit_counts(full_counts)) {
            pool_scope.release_all = true;
            pool_scope.release();
            cuda::trim_device_mem_pools(stream);
            return full_counts;
        }
    }

    std::size_t lo = live_prefix;
    std::size_t hi = full_prefix - 1;
    std::vector<int> committed = view.live;
    while (hi > lo) {
        const std::size_t mid = lo + (hi - lo + 1) / 2;
        const auto cand = schedule.prefix(mid);
        if (try_commit_counts(cand)) {
            lo = mid;
            committed = cand;
        } else {
            hi = mid - 1;
        }
    }
    pool_scope.release_all = true;
    pool_scope.release();
    cuda::trim_device_mem_pools(stream);
    return committed;
}

std::size_t Cache::add_layer(int id, int experts, int slots, int fetch, int floor, bool elastic,
                                weights::Expert& ex, kernels::moe::cache::Table& table,
                                std::span<const cuda::PinnedHost> pinned, cuda::Heap& storage,
                                Stream stream) {
    namespace cache = kernels::moe::cache;
    const auto metadata = cache::bytes(experts, slots, fetch);
    const auto count = checked::add(slots, fetch);
    const bool is_exl3 = (ex.w13_format == weights::QuantFormat::exl3 ||
                          ex.w2_format == weights::QuantFormat::exl3);
    const bool exl3_shared_w13_suh =
        is_exl3 && ((ex.exl3_flags & weights::k_exl3_flag_shared_w13_suh) != 0u);
    std::array<const void*, cache::k_max_planes> pointers =
        is_exl3 ? std::array<const void*, cache::k_max_planes>{ex.w13,
                                                               exl3_shared_w13_suh ? nullptr
                                                                                   : ex.w13_scale,
                                                               ex.w13_svh, ex.w2, ex.w2_scale,
                                                               ex.w2_svh}
                : std::array<const void*, cache::k_max_planes>{ex.w13, ex.w13_scale, ex.w13_factor,
                                                               ex.w2, ex.w2_scale, ex.w2_factor};
    std::array<std::size_t, cache::k_max_planes> stride{};
    for (std::size_t i = 0; i < pointers.size(); ++i) {
        if (!pointers[i]) continue;
        if (!is_exl3 && (i == 2 || i == 5)) {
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
    bool mapped_vmm = false;
    bool storage_grew = false;
    int wddm_device = 0;
    auto alloc_storage = [&](std::size_t bytes) -> void* {
        const std::size_t before = storage.mapped_bytes();
        void* ptr = storage.alloc(bytes, 256, false);
        if (!storage.is_fallback() && storage.mapped_bytes() > before) {
            mapped_vmm = true;
            storage_grew = true;
            wddm_device = storage.device();
        }
        return ptr;
    };
    auto backed = metadata;
    std::vector<Plane> added_planes;
    added_planes.reserve(pointers.size());
    try {
        table = cache::bind(alloc_storage(metadata), experts, slots, fetch, live);
        for (std::size_t i = 0; i < pointers.size(); ++i) {
            if (!pointers[i]) continue;
            const auto total = checked::mul(count, stride[i]);
            void* dst;
            if (can_lend(stride[i])) {
                auto& plane = added_planes.emplace_back();
                plane.layer_index = layers.size();
                plane.max_slots = slots;
                plane.fetch_scratch_slots = fetch;
                plane.stride_bytes = stride[i];
                plane.chunk_bytes = granularity;
                plane.heap.reserve(total);
                const auto base = checked::mul(checked::add(fetch, live), stride[i]);
                plane.heap.grow(base, base, false, false);
                if (!plane.heap.is_fallback() && plane.heap.mapped_bytes() > 0) {
                    mapped_vmm = true;
                    wddm_device = plane.heap.device();
                }
                dst = plane.heap.base();
                backed = checked::add(backed, plane.heap.mapped_bytes());
            } else {
                dst = alloc_storage(total);
                backed = checked::add(backed, total);
            }
            table.planes[table.plane_count++] = {
                static_cast<const std::byte*>(pointers[i]), static_cast<std::byte*>(dst), stride[i]};
            pointers[i] = dst;
        }
    } catch (...) {
        if (storage_grew && cuda::detail::is_wddm_device(storage.device())) {
            try {
                cuda::detail::sync_wddm_device(storage.device());
            } catch (...) {
            }
        }
        throw;
    }
    if (mapped_vmm && cuda::detail::is_wddm_device(wddm_device)) {
        cuda::detail::sync_wddm_device(wddm_device);
    }
    planes.reserve(planes.size() + added_planes.size());
    layers.reserve(layers.size() + 1);
    tables.reserve(tables.size() + 1);
    layer_live_slots.reserve(layer_live_slots.size() + 1);
    cache::seed(table, stream);
    ex.w13 = pointers[0];
    if (!exl3_shared_w13_suh) ex.w13_scale = pointers[1];
    ex.w2 = pointers[3];
    ex.w2_scale = pointers[4];
    if (is_exl3) {
        ex.w13_svh = pointers[2];
        ex.w2_svh = pointers[5];
    } else {
        ex.w13_factor = static_cast<const float*>(pointers[2]);
        ex.w2_factor = static_cast<const float*>(pointers[5]);
    }
    for (auto& plane : added_planes) planes.push_back(std::move(plane));
    layers.push_back({id, live, slots, 1, live});
    tables.push_back(&table);
    layer_live_slots.push_back(live);
    initial_vmm_bytes_ = mapped_bytes();
    sync_slot_summary();
    return backed;
}

std::size_t Cache::mapped_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& plane : planes) total += plane.heap.mapped_bytes();
    return total;
}

std::size_t Cache::live_reclaimable_bytes() const noexcept {
    if (spill != nullptr) return spill->live_reclaimable_bytes();
    std::size_t reclaimable = 0;
    for (const auto& plane : planes) {
        if (plane.heap.is_fallback() || plane.layer_index >= layers.size()) continue;
        const std::size_t mapped = plane.heap.mapped_bytes();
        const std::size_t gran = plane.heap.granularity_bytes();
        const std::size_t plane_floor_slots =
            static_cast<std::size_t>(std::max(0, layers[plane.layer_index].floor_slots)) +
            static_cast<std::size_t>(std::max(0, plane.fetch_scratch_slots));
        const std::size_t floor_raw =
            std::max(mem::sat_mul(plane_floor_slots, plane.stride_bytes), plane.heap.used_bytes());
        const std::size_t floor_bytes = gran > 1 ? mem::align_up_sat(floor_raw, gran) : floor_raw;
        reclaimable = mem::sat_add(reclaimable, mem::sat_sub(mapped, floor_bytes));
    }
    return reclaimable;
}

void Cache::sync_slot_summary() noexcept {
    if (!layer_live_slots.empty() && layer_live_slots.size() == layers.size()) {
        live_slots = *std::ranges::min_element(layer_live_slots);
        max_slots = 0;
        floor_slots = layers.front().floor_slots;
        partial = false;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            max_slots = std::max(max_slots, layers[i].max_slots);
            floor_slots = std::min(floor_slots, layers[i].floor_slots);
            if (layer_live_slots[i] < layers[i].effective_restore_target()) {
                partial = true;
            }
        }
    }

    const int direct = direct_experts();
    const bool backed = has_planes();
    const bool degraded = is_degraded();

    CacheSummary next_summary{};
    next_summary.direct_experts = direct;
    if (backed) {
        next_summary.live_slots = live_slots;
        next_summary.max_slots = max_slots;
        next_summary.moe_vram_used_bytes = mapped_bytes();
        next_summary.partial = degraded;
        try {
            next_summary.layer_residency.reserve(layers.size());
            for (std::size_t i = 0; i < layers.size(); ++i) {
                const int live =
                    i < layer_live_slots.size() ? layer_live_slots[i] : live_slots;
                const int total =
                    (i < tables.size() && tables[i] != nullptr && tables[i]->experts > 0)
                        ? tables[i]->experts
                        : layers[i].max_slots;
                next_summary.layer_residency.push_back(LayerResidency{
                    .layer_idx = static_cast<uint16_t>(std::max(0, layers[i].layer)),
                    .gpu_slots = static_cast<uint16_t>(std::max(0, live)),
                    .total_slots = static_cast<uint16_t>(std::max(0, total)),
                });
            }
        } catch (...) {
        }
    }

    std::size_t off_gpu_bytes = 0;
    for (const Plane& plane : planes) {
        const std::size_t idx = plane.layer_index;
        const int total =
            (idx < tables.size() && tables[idx] != nullptr && tables[idx]->experts > 0)
                ? tables[idx]->experts
                : plane.max_slots;
        const int live =
            idx < layer_live_slots.size() ? layer_live_slots[idx] : live_slots;
        if (total > live) {
            off_gpu_bytes += static_cast<std::size_t>(total - live) * plane.stride_bytes;
        }
    }
    const CacheSnapshot next_snap{
        .has_planes = backed,
        .is_degraded = degraded,
        .table_count = static_cast<int>(tables.size()),
        .live_slots = live_slots,
        .max_slots = max_slots,
        .direct_experts = direct,
        .off_gpu_expert_bytes = off_gpu_bytes,
    };

    std::lock_guard lock(summary_mu_);
    published_summary_ = std::move(next_summary);
    published_snapshot_ = next_snap;
}

CacheSummary Cache::published_summary() const noexcept {
    try {
        std::lock_guard lock(summary_mu_);
        return published_summary_;
    } catch (...) {
        return {};
    }
}

CacheSnapshot Cache::published_snapshot() const noexcept {
    std::lock_guard lock(summary_mu_);
    return published_snapshot_;
}

void Cache::bind_spill(Spill& owner) {
    if (spill || !layers.empty()) throw std::logic_error("duplicate expert cache owner");
    spill = &owner;
}

bool Cache::can_become_direct() const noexcept {
    if (spill != nullptr || planes.empty() || layers.empty() || tables.size() != layers.size()) {
        return false;
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto* table = tables[i];
        if (table == nullptr || table->fetch_scratch_slots != 0 ||
            layers[i].max_slots < table->experts) {
            return false;
        }
    }
    return true;
}

std::size_t Cache::bytes_to_full_direct() const {
    if (!can_become_direct()) return std::numeric_limits<std::size_t>::max();
    return moe::bytes_to_full_direct(plane_specs());
}

int Cache::direct_experts() const noexcept {
    if (spill != nullptr) return 0;
    int total = 0;
    for (const kernels::moe::cache::Table* table : tables) {
        if (table != nullptr && table->is_backed() && !table->active()) total += table->experts;
    }
    return total;
}

void Cache::report(std::span<mem::LayerExpertPlan> placement) const {
    const auto report_layer = [&](int id, int live, int fetch) {
        auto layer = std::ranges::find(placement, id, &mem::LayerExpertPlan::layer);
        if (layer == placement.end()) throw std::logic_error("unplanned expert layer");
        layer->primary_vram_slots = live;
        layer->fetch_scratch_slots = fetch;
    };
    if (spill) {
        const auto view = spill->cache_view();
        for (std::size_t i = 0; i < view.layers.size(); ++i) {
            report_layer(view.layers[i].layer, view.live[i], 0);
        }
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        report_layer(layers[i].layer, tables.at(i)->live_slots, tables.at(i)->fetch_scratch_slots);
    }
}

bool Cache::fill_prepare(int device, Stream stream) {
    cuda::DeviceScope guard(device);
    if (spill) {
        spill->fill(stream);
        return false;
    }
    return !planes.empty() && !layers.empty();
}

void Cache::fill_verify_device(int device, Stream stream) {
    cuda::DeviceScope guard(device);
    auto& ledger = cuda::memory_ledger();
    const mem::Resource dev_res{mem::ResourceKind::device, device};
    cuda::sync_setup(stream);
    ledger.refresh(cuda::observe_memory, false, std::span(&dev_res, 1));
    ledger.verify(std::span(&dev_res, 1));
}

Cache::FillPass Cache::fill_pass(int device, Stream stream, bool remap_only) {
    cuda::DeviceScope guard(device);
    namespace cache = kernels::moe::cache;
    auto& ledger = cuda::memory_ledger();
    const auto verify = [&] { fill_verify_device(device, stream); };

    verify();
    const auto base = plane_specs();
    const auto observe = [&]() -> mem::Snapshot {
        verify();
        const auto snapshot = ledger.snapshot();
        return {snapshot.limits, snapshot.epoch};
    };
    const auto sync_tables = [&](std::span<const int> target_counts) {
        for (std::size_t i = 0; i < tables.size(); ++i) {
            auto& table = *tables[i];
            if (table.live_slots == target_counts[i]) continue;
            cache::resize(table, target_counts[i], stream);
            cache::seed(table, stream);
        }
    };
    const auto grow_to = [&](std::span<const int> target_counts) {
        bool grew_any = false;
        for (std::size_t i = 0; i < planes.size(); ++i) {
            auto& plane = planes[i];
            const auto target = plane_target_bytes(base[i], target_counts[plane.layer_index]);
            if (target > plane.heap.mapped_bytes()) {
                plane.heap.grow(target, plane.chunk_bytes, true, false);
                grew_any |= !plane.heap.is_fallback();
            }
        }
        if (grew_any && cuda::detail::is_wddm_device(device)) {
            cuda::detail::sync_wddm_device(device);
        }
        sync_tables(target_counts);
        verify();
    };
    const auto shrink_to = [&](std::span<const int> target_counts) {
        sync_tables(target_counts);
        cuda::sync_setup(stream);
        bool shrunk_any = false;
        for (std::size_t i = 0; i < planes.size(); ++i) {
            auto& heap = planes[i].heap;
            const auto target = std::max(
                base[i].mapped_bytes,
                plane_target_bytes(base[i], target_counts[planes[i].layer_index]));
            const std::size_t before = heap.mapped_bytes();
            if (before > target) {
                heap.shrink(target, false);
                shrunk_any |= (!heap.is_fallback() && heap.mapped_bytes() < before);
            }
            if (heap.mapped_bytes() != target) {
                throw std::logic_error("failed to restore the protected cache");
            }
        }
        if (shrunk_any && cuda::detail::is_wddm_device(device)) {
            cuda::detail::sync_wddm_device(device);
        }
        verify();
    };

    const CacheFill fill_res = fill_cache(device, layers, base, observe, grow_to, shrink_to);
    sync_tables(fill_res.committed_counts);
    if (remap_only) {
        for (std::size_t i = 0; i < tables.size(); ++i) {
            tables[i]->min_occupied_slots = fill_res.committed_counts[i];
            tables[i]->has_remapped = true;
        }
    }

    const bool direct = std::ranges::all_of(tables, [](const auto* table) {
        return table->live_slots == table->experts && !table->fetch_scratch_slots;
    });
    if (direct && !remap_only) {
        for (auto* table : tables) {
            table->has_remapped = false;
            table->min_occupied_slots = table->experts;
        }
    }
    return FillPass{
        .counts = fill_res.committed_counts,
        .ready_for_direct = direct,
        .partial = fill_res.partial,
        .kept_min = fill_res.committed_counts.empty()
                        ? 0
                        : *std::ranges::min_element(fill_res.committed_counts),
        .req_min = fill_res.requested_counts.empty()
                       ? 0
                       : *std::ranges::min_element(fill_res.requested_counts),
    };
}

void Cache::fill_rollback_direct(int device, Stream stream) {
    cuda::DeviceScope guard(device);
    namespace cache = kernels::moe::cache;
    cuda::sync_setup(stream);
    std::vector<int> floor_counts(layers.size());
    for (std::size_t i = 0; i < layers.size(); ++i) floor_counts[i] = layers[i].floor_slots;
    for (std::size_t i = 0; i < tables.size(); ++i) {
        auto& table = *tables[i];
        if (table.live_slots != floor_counts[i]) {
            cache::resize(table, floor_counts[i], stream);
            cache::seed(table, stream);
        }
    }
    cuda::sync_setup(stream);
    const auto base = plane_specs();
    bool shrunk_any = false;
    for (std::size_t i = 0; i < planes.size(); ++i) {
        auto& heap = planes[i].heap;
        const auto target = plane_target_bytes(base[i], floor_counts[planes[i].layer_index]);
        const std::size_t before = heap.mapped_bytes();
        if (before > target) {
            heap.shrink(target, false);
            shrunk_any |= (!heap.is_fallback() && heap.mapped_bytes() < before);
        }
        if (heap.mapped_bytes() != target) {
            throw std::logic_error("failed to restore the protected cache");
        }
    }
    if (shrunk_any && cuda::detail::is_wddm_device(device)) {
        cuda::detail::sync_wddm_device(device);
    }
    for (std::size_t i = 0; i < tables.size(); ++i) {
        tables[i]->min_occupied_slots = layers[i].floor_slots;
        tables[i]->has_remapped = true;
    }
    perf::state().note_engine("expert_dispatch_pressure",
                              "recalculated expert storage for the prepared graphs");
}

void Cache::fill_finalize_counts(std::span<const int> counts, bool partial_fill, int kept_min,
                                    int req_min) {
    if (partial_fill) {
        const std::string msg = "retained partial expert cache (" + std::to_string(kept_min) + "/" +
                                std::to_string(req_min) + " slots)";
        perf::state().note_engine("expert_fill_pressure", msg.c_str());
    }
    for (std::size_t i = 0; i < layers.size() && i < counts.size(); ++i) {
        layers[i].restore_target_slots =
            std::clamp(counts[i], layers[i].floor_slots, layers[i].max_slots);
    }
    layer_live_slots.assign(counts.begin(), counts.end());
    initial_vmm_bytes_ = std::max(initial_vmm_bytes_, mapped_bytes());
    lent_bytes_ = 0;
    sync_slot_summary();
    if (!tables.empty() && live_slots > floor_slots) {
        const int total_experts = tables.front() != nullptr ? tables.front()->experts : max_slots;
        log::info("moe-cache " + std::to_string(live_slots) + "/" + std::to_string(total_experts) +
                  " slots x " + std::to_string(layers.size()) + " layers (filled)");
    }
}

void Cache::fill(int device, Stream stream, FunctionRef<void(bool, bool)> bind_dispatch,
                    bool allow_direct) {
    if (!fill_prepare(device, stream)) return;
    std::vector<int> counts;
    bool remap_only = !allow_direct;
    direct_dispatch_ready_ = false;
    bool partial_fill = false;
    int kept_min = 0;
    int req_min = 0;
    for (;;) {
        FillPass pass = fill_pass(device, stream, remap_only);
        counts = std::move(pass.counts);
        partial_fill = pass.partial;
        kept_min = pass.kept_min;
        req_min = pass.req_min;
        if (!remap_only && !pass.ready_for_direct) {
            remap_only = true;
            if (bind_dispatch) bind_dispatch(false, false);
            continue;
        }
        if (pass.ready_for_direct && !remap_only) {
            try {
                if (bind_dispatch) bind_dispatch(true, false);
                fill_verify_device(device, stream);
                direct_dispatch_ready_ = true;
            } catch (const mem::Exhausted&) {
                remap_only = true;
                direct_dispatch_ready_ = false;
                fill_rollback_direct(device, stream);
                if (bind_dispatch) bind_dispatch(false, true);
                fill_verify_device(device, stream);
                continue;
            }
        }
        break;
    }
    fill_finalize_counts(counts, partial_fill, kept_min, req_min);
}

void Cache::finalize_floor_slots() {
    if (spill != nullptr) {
        spill->finalize_floor_slots();
        return;
    }
    if (layers.empty()) return;
    std::vector<int> committed(layers.size(), 0);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        committed[i] = (i < tables.size() && tables[i] != nullptr) ? tables[i]->live_slots
                                                                   : layers[i].floor_slots;
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        layers[i].restore_target_slots =
            std::clamp(committed[i], layers[i].floor_slots, layers[i].max_slots);
    }
    layer_live_slots = committed;
    initial_vmm_bytes_ = std::max(initial_vmm_bytes_, mapped_bytes());
    lent_bytes_ = 0;
    sync_slot_summary();
}

std::vector<PlaneSpec> Cache::plane_specs() const {
    std::vector<PlaneSpec> specs;
    specs.reserve(planes.size());
    for (const Plane& plane : planes) specs.push_back(plane.spec());
    return specs;
}

CacheView Cache::cache_view() {
    CacheView view;
    view.layers = layers;
    view.planes = plane_specs();
    for (const auto* table : tables) view.live.push_back(table->live_slots);
    for (auto& plane : planes) view.heaps.push_back(&plane.heap);
    return view;
}

void Cache::commit_slots(std::span<const int> counts, Stream stream,
                            FunctionRef<void(bool, bool)> bind_dispatch) {
    namespace cache = kernels::moe::cache;
    bool any_shrunk = false;
    bool any_grew = false;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        auto& table = *tables.at(i);
        const int old_live = table.live_slots;
        if (counts[i] != old_live) {
            cache::resize(table, counts[i], stream);
            if (counts[i] > old_live) {
                cache::seed(table, stream);
                any_grew = true;
            } else {
                any_shrunk = true;
            }
        }
        table.min_occupied_slots = counts[i];
        table.has_remapped = !allow_direct_expert_dispatch(
            direct_dispatch_ready_, counts[i] == table.experts && table.fetch_scratch_slots == 0);
    }
    layer_live_slots.assign(counts.begin(), counts.end());

    if (any_shrunk) {
        if (bind_dispatch) bind_dispatch(false, false);
    } else if (any_grew) {
        const bool all_slots_direct = std::ranges::all_of(tables, [](const auto* table) {
            return table->live_slots == table->experts && table->fetch_scratch_slots == 0;
        });
        if (allow_direct_expert_dispatch(direct_dispatch_ready_, all_slots_direct) &&
            bind_dispatch) {
            try {
                bind_dispatch(true, false);
            } catch (const mem::Exhausted&) {
                direct_dispatch_ready_ = false;
                for (auto* table : tables) table->has_remapped = true;
                bind_dispatch(false, true);
                perf::state().note("expert_dispatch_pressure",
                                   "retained remapped expert dispatch under VRAM pressure");
            }
        }
    }

    const std::size_t mapped = mapped_bytes();
    lent_bytes_ = initial_vmm_bytes_ > mapped ? (initial_vmm_bytes_ - mapped) : 0;
    sync_slot_summary();
}

std::size_t Cache::lend_vram(std::size_t target_lent_bytes, Stream stream,
                                cuda::VmmReservoir* reservoir,
                                FunctionRef<void(bool, bool)> bind_dispatch) {
    if (spill) return spill->set_kv_lend_bytes(target_lent_bytes, stream);
    if (!has_planes() || layers.empty()) return 0;
    if (stream != nullptr) cuda::sync_setup(stream);

    const std::size_t cur_lent = lent_bytes_;
    if (target_lent_bytes <= cur_lent) return cur_lent;

    const auto view = cache_view();
    for (std::size_t i = 0; i < layers.size() && i < view.live.size(); ++i) {
        if (layers[i].restore_target_slots < 0) {
            layers[i].restore_target_slots =
                std::clamp(view.live[i], layers[i].floor_slots, layers[i].max_slots);
        }
    }

    const BorrowPlan plan =
        plan_borrow_counts(view.layers, view.live, view.planes, target_lent_bytes - cur_lent);
    if (plan.freed_bytes == 0 || plan.counts == view.live) return lent_bytes_;

    std::vector<cuda::VmmTarget> targets;
    targets.reserve(view.planes.size());
    for (const auto& plane : view.planes) {
        const std::size_t bytes = plane_target_bytes(plane, plan.counts[plane.layer_index]);
        if (bytes > plane.mapped_bytes) throw std::logic_error("invalid moe cache loan");
        targets.push_back(cuda::VmmTarget::for_plane(plane, bytes));
    }
    std::vector<cuda::VmmChunk> donated;
    cuda::transfer_vmm(view.heaps, targets, donated);
    donated.clear();
    if (reservoir != nullptr) reservoir->clear();
    commit_slots(plan.counts, stream, bind_dispatch);
    cuda::memory_ledger().refresh(cuda::observe_memory);
    return lent_bytes_;
}

void Cache::restore_vram(std::size_t target_lent_bytes, Stream stream,
                            FunctionRef<void(bool, bool)> bind_dispatch) {
    if (spill) {
        if (spill->lent_bytes() > target_lent_bytes) {
            (void)spill->set_kv_lend_bytes(target_lent_bytes, stream);
        }
        return;
    }
    if (!has_planes() || layers.empty()) return;
    if (target_lent_bytes >= lent_bytes_) return;
    if (stream != nullptr) cuda::sync_setup(stream);
    auto view = cache_view();
    std::vector<int> restore_targets(layers.size(), 0);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        restore_targets[i] = layers[i].effective_restore_target();
    }
    const std::vector<int> target_counts = plan_restore_counts(
        layers, view.live, restore_targets, view.planes, initial_vmm_bytes_, target_lent_bytes);
    if (view.live == target_counts) return;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        view.layers[i].max_slots = std::min(layers[i].max_slots, target_counts[i]);
    }
    for (auto& plane : view.planes) plane.max_slots = view.layers[plane.layer_index].max_slots;
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::vector<int> committed = restore_vmm(view, device, nullptr, stream);
    if (committed != view.live) commit_slots(committed, stream, bind_dispatch);
    if (layer_live_slots != target_counts) {
        perf::state().note("expert_restore_pressure",
                           "retained partial moe cache restore under VRAM pressure");
    }
}

CacheSummary summarize_cache(const Cache& cache, const Spill* spill) noexcept {
    if (spill != nullptr) return spill->cache_summary();
    return cache.published_summary();
}

SpillStats summarize_spill_stats(const Cache& cache, const Spill* spill,
                                 const mem::MemoryPlan& plan) noexcept {
    const CacheSnapshot snap = cache.published_snapshot();
    const SpillStats spill_stats = spill != nullptr ? spill->stats() : SpillStats{};
    return summarize_spill_stats_plan(snap, spill != nullptr ? &spill_stats : nullptr, plan);
}

void report_cache_stats(std::string_view tag,
                            std::span<const kernels::moe::cache::Stats* const> stat_ptrs,
                            Stream stream) noexcept {
    if (stream == nullptr || stat_ptrs.empty()) return;
    kernels::moe::cache::Stats sum{};
    int layers = 0;
    for (const kernels::moe::cache::Stats* stats_dev : stat_ptrs) {
        if (stats_dev == nullptr) continue;
        kernels::moe::cache::Stats layer_stats{};
        if (cudaMemcpyAsync(&layer_stats, stats_dev, sizeof(layer_stats), cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        cuda::drain_teardown(stream);
        sum.hits += layer_stats.hits;
        sum.misses += layer_stats.misses;
        ++layers;
    }
    const unsigned long long loads = sum.hits + sum.misses;
    if (layers == 0 || loads == 0) return;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "%.*s: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %d layers)",
                  static_cast<int>(tag.size()), tag.data(),
                  100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                  sum.misses, layers);
    try {
        log::info(msg);
    } catch (...) {
    }
}

}  // namespace seppia::moe

namespace seppia::moe {
namespace {

constexpr std::size_t k_nvme_align_fallback_bytes = 4096;
constexpr std::size_t k_nvme_coalesce_gap_bytes = std::size_t{64} << 10;
constexpr std::size_t k_nvme_coalesce_max_bytes = std::size_t{4} << 20;

struct NvmeSeg {
    const os::MappedFile* file = nullptr;
    std::size_t file_off = 0;
    std::size_t len = 0;
    std::byte* dst_ptr = nullptr;
    std::size_t slab_off = 0;
    std::size_t dst_off = 0;
};

struct CoalescedRead {
    const os::MappedFile* file = nullptr;
    std::size_t aligned_off = 0;
    std::size_t aligned_len = 0;
    std::size_t slab_base = 0;
    std::size_t seg_begin = 0;
    std::size_t seg_end = 0;
};

template <class AllocFn, class ChunkFn>
void coalesce_and_read_segments(std::vector<NvmeSeg>& segs, std::size_t slab_cap_bytes,
                                AllocFn&& alloc_slab, ChunkFn&& on_chunk) {
    if (segs.empty()) return;
    std::sort(segs.begin(), segs.end(), [](const NvmeSeg& a, const NvmeSeg& b) noexcept {
        if (a.file != b.file) return a.file < b.file;
        return a.file_off < b.file_off;
    });

    std::size_t max_align = k_nvme_align_fallback_bytes;
    for (const NvmeSeg& s : segs) {
        max_align = std::max(max_align, s.file->direct_align_bytes());
    }

    std::vector<CoalescedRead> runs;
    runs.reserve(segs.size());

    std::size_t i = 0;
    while (i < segs.size()) {
        const os::MappedFile* f = segs[i].file;
        const std::size_t f_align = std::max(f->direct_align_bytes(), k_nvme_align_fallback_bytes);
        const std::size_t run_off = (segs[i].file_off / f_align) * f_align;
        std::size_t run_end = math::align_up(checked::add(segs[i].file_off, segs[i].len), f_align);
        const std::size_t run_cap =
            slab_cap_bytes > 0 ? std::min(k_nvme_coalesce_max_bytes, slab_cap_bytes)
                               : k_nvme_coalesce_max_bytes;
        std::size_t j = i + 1;
        while (j < segs.size() && segs[j].file == f) {
            const std::size_t next_off = (segs[j].file_off / f_align) * f_align;
            const std::size_t next_end =
                math::align_up(checked::add(segs[j].file_off, segs[j].len), f_align);
            const std::size_t merged_end = std::max(run_end, next_end);
            if (next_off <= run_end + k_nvme_coalesce_gap_bytes &&
                merged_end - run_off <= run_cap) {
                run_end = merged_end;
                ++j;
            } else {
                break;
            }
        }
        runs.push_back(CoalescedRead{f, run_off, run_end - run_off, 0, i, j});
        i = j;
    }

    std::size_t r = 0;
    while (r < runs.size()) {
        std::size_t chunk_cursor = 0;
        std::size_t r_end = r;
        while (r_end < runs.size()) {
            const std::size_t next_base = math::align_up(chunk_cursor, max_align);
            const std::size_t next_end = checked::add(next_base, runs[r_end].aligned_len);
            if (r_end > r && slab_cap_bytes > 0 && next_end > slab_cap_bytes) break;
            runs[r_end].slab_base = next_base;
            for (std::size_t k = runs[r_end].seg_begin; k < runs[r_end].seg_end; ++k) {
                segs[k].slab_off = next_base + (segs[k].file_off - runs[r_end].aligned_off);
            }
            chunk_cursor = next_end;
            ++r_end;
        }
        std::byte* slab_base = alloc_slab(chunk_cursor, max_align);
        std::size_t cur = r;
        while (cur < r_end) {
            const os::MappedFile* f = runs[cur].file;
            std::vector<os::DirectReadOp> ops;
            while (cur < r_end && runs[cur].file == f) {
                ops.push_back(os::DirectReadOp{runs[cur].aligned_off,
                                               slab_base + runs[cur].slab_base,
                                               runs[cur].aligned_len});
                ++cur;
            }
            f->read_direct_batch(ops);
        }
        const std::size_t seg_beg = runs[r].seg_begin;
        const std::size_t seg_end = runs[r_end - 1].seg_end;
        on_chunk(slab_base, std::span<const NvmeSeg>(segs.data() + seg_beg, seg_end - seg_beg));
        r = r_end;
    }
}

}  // namespace

ExpertTier::~ExpertTier() noexcept { release(); }

void ExpertTier::init(int primary_device_id, std::span<const ExpertLayerSpec> layers,
                      std::size_t ram_budget_bytes, uint64_t model_hash, Stream compute_stream) {
    release();
    primary_device_id_ = primary_device_id;
    supports_in_graph_fill_ = true;
    non_p2p_noted_ = false;
    nvme_stage_in_flight_ = false;

    cuda::DeviceScope primary_guard(primary_device_id_);
    copy_stream_ = cuda::OwnedStream::create();
    compute_done_ev_ = cuda::Event::create();
    copy_done_ev_ = cuda::Event::create();

    std::vector<int> experts_per_layer;
    experts_per_layer.reserve(layers.size());
    for (const ExpertLayerSpec& desc : layers) {
        SEPPIA_CHECK(desc.experts > 0, "ExpertTier::init: experts must be positive");
        SEPPIA_CHECK(desc.plane_count >= 0 && desc.plane_count <= kernels::moe::cache::k_max_planes,
                     "ExpertTier::init: plane_count out of range");
        experts_per_layer.push_back(desc.experts);
    }
    schedule_.reset(experts_per_layer, model_hash);

    layers_.resize(layers.size());
    std::size_t ram_used_bytes = 0;
    std::size_t swap_stage_bytes = 0;
    std::size_t max_nvme_plane_stride = 0;
    const auto host_page = os::page_size_bytes();

    for (std::size_t i = 0; i < layers.size(); ++i) {
        const ExpertLayerSpec& desc = layers[i];
        LayerRuntime& lr = layers_[i];
        lr.layer = desc.layer;
        lr.experts = desc.experts;
        lr.fetch_scratch_slots = desc.fetch_scratch_slots;
        lr.max_lru_slots = desc.lru_slots;
        lr.live_lru_slots = desc.lru_slots;
        lr.ram_slots = desc.ram_slots;
        lr.nvme_slots = desc.nvme_slots;
        lr.peer_device_id = desc.peer_device_id;
        lr.peer_vram_slots = desc.peer_vram_slots;
        lr.plane_count = desc.plane_count;

        const bool has_nvme = desc.nvme_slots > 0;
        bool sources_ready = !has_nvme;
        const bool has_non_p2p_peer = desc.peer_vram_slots > 0 && !desc.supports_p2p;
        if (has_nvme || has_non_p2p_peer) supports_in_graph_fill_ = false;
        if (has_non_p2p_peer && !non_p2p_noted_) {
            non_p2p_noted_ = true;
            perf::state().note_engine(
                "peer_non_p2p_bounce",
                "peer GPU lacks P2P to primary; expert transfers bounce through host staging");
        }

        const int total_primary_slots = lr.fetch_scratch_slots + lr.max_lru_slots;
        lr.host_expert_to_slot.assign(static_cast<std::size_t>(lr.experts), -1);
        lr.host_slot_to_expert.assign(static_cast<std::size_t>(std::max(0, total_primary_slots)), -1);
        lr.host_slot_stamp.assign(static_cast<std::size_t>(std::max(0, total_primary_slots)), 0);
        lr.host_lru_clock = 0;
        lr.ram_expert_to_slot.assign(static_cast<std::size_t>(lr.experts), -1);
        const bool has_cache_table = total_primary_slots > 0 && total_primary_slots < lr.experts;
        if (has_cache_table) {
            const std::size_t tbl_bytes =
                kernels::moe::cache::bytes(lr.experts, lr.max_lru_slots, lr.fetch_scratch_slots);
            lr.table_buf = cuda::DeviceBuffer(tbl_bytes);
            lr.table = kernels::moe::cache::bind(lr.table_buf.data(), lr.experts, lr.max_lru_slots,
                                                 lr.fetch_scratch_slots);
        }

        for (int p = 0; p < desc.plane_count; ++p) {
            const ExpertPlaneSpec& pd = desc.planes[static_cast<std::size_t>(p)];
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            pr.stride_bytes = pd.stride_bytes;
            pr.external_host_src = pd.host_src;
            pr.nvme_file = pd.nvme_file;
            pr.nvme_offset_bytes = pd.nvme_offset_bytes;
            pr.nvme_file_hi = pd.nvme_file_hi;
            pr.nvme_offset_hi_bytes = pd.nvme_offset_hi_bytes;
            pr.peer_device_id = desc.peer_device_id;
            pr.supports_p2p = desc.supports_p2p;

            if (desc.peer_vram_slots > 0 && desc.peer_device_id >= 0 && pd.stride_bytes > 0) {
                if (pr.supports_p2p) {
                    cuda::DeviceScope primary_p2p(primary_device_id_);
                    const cudaError_t p2p_err =
                        cudaDeviceEnablePeerAccess(desc.peer_device_id, 0);
                    if (p2p_err == cudaErrorPeerAccessAlreadyEnabled) {
                        (void)cudaGetLastError();
                    } else if (p2p_err != cudaSuccess) {
                        (void)cudaGetLastError();
                        pr.supports_p2p = false;
                        supports_in_graph_fill_ = false;
                    }
                }
                cuda::DeviceScope peer_guard(desc.peer_device_id);
                const std::size_t peer_bytes =
                    static_cast<std::size_t>(desc.peer_vram_slots) * pd.stride_bytes;
                pr.peer_buf = cuda::DeviceBuffer(peer_bytes);
                if (pd.host_src != nullptr) {
                    cuda::OwnedStream peer_stream = cuda::OwnedStream::create();
                    pr.peer_buf.copy_from_host_async(pd.host_src, peer_bytes, peer_stream.get());
                    cuda::sync_setup(peer_stream.get());
                }
            }

            if (desc.ram_slots > 0 && pd.stride_bytes > 0 && pd.host_src == nullptr) {
                const auto payload = checked::mul(pd.stride_bytes, desc.ram_slots);
                const auto charge = checked::align_up(payload, host_page);
                ram_used_bytes = checked::add(ram_used_bytes, charge);
                if (ram_used_bytes > ram_budget_bytes) {
                    throw mem::Exhausted({mem::ResourceKind::pin},
                                               "ExpertTier: pin budget exceeded",
                                               ram_used_bytes - ram_budget_bytes, charge);
                }
                std::string pin_err;
                auto pinned = cuda::try_pin(payload, os::host_pin_headroom_bytes(), &pin_err);
                if (!pinned) {
                    const std::string msg =
                        pin_err.empty() ? std::string("ExpertTier: pin failed")
                                        : ("ExpertTier: pin failed (" + pin_err + ")");
                    throw mem::Exhausted({mem::ResourceKind::pin}, msg.c_str(), {}, charge);
                }
                pr.ram_pinned = std::move(*pinned);
                sources_ready = false;
            }

            if (total_primary_slots > 0 && pd.stride_bytes > 0) {
                const auto pool_bytes = checked::mul(pd.stride_bytes, total_primary_slots);
                if (cuda::vmm_supported(primary_device_id_)) {
                    const int min_live = lr.fetch_scratch_slots > 0 ? 0 : 1;
                    const auto floor_bytes =
                        checked::mul(pd.stride_bytes, lr.fetch_scratch_slots + min_live);
                    pr.vmm_heap.reserve(pool_bytes);
                    const std::size_t gran = pr.vmm_heap.granularity_bytes();
                    pr.vmm_chunk_bytes = cuda::grow_vmm_plane(pr.vmm_heap, pool_bytes, floor_bytes,
                                                              true, 2u * gran);
                } else {
                    pr.fallback_buf = cuda::DeviceBuffer(pool_bytes);
                }
                swap_stage_bytes = std::max(swap_stage_bytes, pd.stride_bytes);
            }
            if (has_nvme && pd.stride_bytes > 0) {
                max_nvme_plane_stride = std::max(max_nvme_plane_stride, pd.stride_bytes);
            }

            if (has_cache_table && pd.stride_bytes > 0) {
                const std::byte* uva_src = nullptr;
                if (pr.peer_buf && pr.supports_p2p && desc.peer_vram_slots >= desc.experts) {
                    uva_src = static_cast<const std::byte*>(pr.peer_buf.data());
                } else if (pr.ram_pinned && pr.ram_pinned.device_ptr() != nullptr) {
                    uva_src = static_cast<const std::byte*>(pr.ram_pinned.device_ptr());
                } else if (pr.external_host_src != nullptr) {
                    uva_src = pr.external_host_src;
                }
                if (uva_src != nullptr) {
                    lr.table.planes[static_cast<std::size_t>(lr.table.plane_count++)] =
                        kernels::moe::cache::Plane{uva_src, pr.gpu_dst_base(), pd.stride_bytes};
                }
            }
        }

        if (has_cache_table) {
            auto initial = lr.table;
            if (!sources_ready) initial.plane_count = 0;
            kernels::moe::cache::seed(initial, compute_stream);
        }
    }

    swap_stage_dev_ = cuda::DeviceBuffer(swap_stage_bytes);
    const std::size_t nvme_stage_bytes = nvme_stage_slab_bytes(max_nvme_plane_stride, host_page);
    if (nvme_stage_bytes > 0) {
        auto pinned = cuda::try_pin(nvme_stage_bytes);
        if (!pinned) {
            throw mem::Exhausted({mem::ResourceKind::pin},
                                       "ExpertTier: NVMe stage pin failed", {}, nvme_stage_bytes);
        }
        nvme_stage_pinned_ = std::move(*pinned);
    }
    if (!supports_in_graph_fill_) {
        perf::state().note_engine(
            "decode_graph_off_offload_tier",
            "decode graph disabled: Tier-3 NVMe or non-P2P expert offload active");
    }
    cuda::sync_setup(compute_stream);
    cuda::sync_setup(copy_stream_.get());
}

int ExpertTier::live_slots(std::size_t layer_index) const noexcept {
    return layer_index < layers_.size() ? layers_[layer_index].live_lru_slots : 0;
}

int ExpertTier::max_lru_slots(std::size_t layer_index) const noexcept {
    return layer_index < layers_.size() ? layers_[layer_index].max_lru_slots : 0;
}

int ExpertTier::fetch_scratch_slots(std::size_t layer_index) const noexcept {
    return layer_index < layers_.size() ? layers_[layer_index].fetch_scratch_slots : 0;
}

const kernels::moe::cache::Table& ExpertTier::table(std::size_t layer_index) const {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::table: layer_index out of range");
    return layers_[layer_index].table;
}

kernels::moe::cache::Table& ExpertTier::table(std::size_t layer_index) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::table: layer_index out of range");
    return layers_[layer_index].table;
}

void ExpertTier::ensure_nvme_staging(std::size_t min_bytes) {
    const std::size_t align = std::max(nvme_stage_align_bytes_, k_nvme_align_fallback_bytes);
    const std::size_t need = checked::round_up(min_bytes, align);
    if (nvme_stage_pinned_ && nvme_stage_pinned_.bytes() >= need &&
        (reinterpret_cast<std::uintptr_t>(nvme_stage_pinned_.data()) % align) == 0) {
        return;
    }
    if (!nvme_stage_pinned_ && nvme_stage_fallback_ && nvme_stage_fallback_.bytes() >= need &&
        nvme_stage_fallback_align_bytes_ >= align) {
        return;
    }
    nvme_stage_pinned_.reset();
    if (auto pinned = cuda::try_pin(need);
        pinned && (reinterpret_cast<std::uintptr_t>(pinned->data()) % align) == 0) {
        nvme_stage_pinned_ = std::move(*pinned);
        nvme_stage_fallback_.reset();
        nvme_stage_fallback_align_bytes_ = 0;
    } else {
        nvme_stage_fallback_ = os::AlignedBuffer(need, align);
        nvme_stage_fallback_align_bytes_ = align;
        perf::state().note_engine("nvme_stage_pageable",
                                  "NVMe expert staging fell back to pageable buffer");
    }
}

std::byte* ExpertTier::nvme_stage_buffer(std::size_t min_bytes) {
    ensure_nvme_staging(min_bytes);
    if (nvme_stage_pinned_) {
        SEPPIA_CHECK(nvme_stage_pinned_.bytes() >= min_bytes,
                     "ExpertTier::nvme_stage_buffer: pinned staging buffer undersized");
        return nvme_stage_pinned_.data();
    }
    SEPPIA_CHECK(nvme_stage_fallback_ && nvme_stage_fallback_.bytes() >= min_bytes,
                 "ExpertTier::nvme_stage_buffer: fallback staging buffer undersized");
    return nvme_stage_fallback_.as<std::byte>();
}

const std::byte* ExpertTier::stage_nvme_expert(const PlaneRuntime& pr, int expert_id) {
    SEPPIA_CHECK(pr.nvme_file != nullptr && pr.stride_bytes > 0,
                 "ExpertTier::stage_nvme_expert: plane has no NVMe file");
    if (nvme_stage_in_flight_) {
        cuda::sync_stage(copy_done_ev_);
        nvme_stage_in_flight_ = false;
    }
    const std::size_t eid_u = checked::narrow<std::size_t>(expert_id);
    std::vector<NvmeSeg> segs;
    const bool is_split = (pr.nvme_file_hi != nullptr);
    if (is_split) {
        SEPPIA_CHECK((pr.stride_bytes % 2u) == 0u,
                     "ExpertTier::stage_nvme_expert: split NVMe stride must be even");
        const std::size_t half = pr.stride_bytes / 2u;
        segs.reserve(2);
        segs.push_back(NvmeSeg{pr.nvme_file,
                               checked::add(pr.nvme_offset_bytes, checked::mul(eid_u, half)), half,
                               nullptr, 0, 0});
        segs.push_back(NvmeSeg{pr.nvme_file_hi,
                               checked::add(pr.nvme_offset_hi_bytes, checked::mul(eid_u, half)),
                               half, nullptr, 0, half});
    } else {
        segs.push_back(
            NvmeSeg{pr.nvme_file,
                    checked::add(pr.nvme_offset_bytes, checked::mul(eid_u, pr.stride_bytes)),
                    pr.stride_bytes, nullptr, 0, 0});
    }

    std::byte* assembled_base = nullptr;
    const std::byte* result = nullptr;
    coalesce_and_read_segments(
        segs, 0,
        [&](std::size_t need, std::size_t req_align) -> std::byte* {
            nvme_stage_align_bytes_ = req_align;
            if (!is_split) {
                return nvme_stage_buffer(need);
            }
            const std::size_t aligned_stride = checked::round_up(pr.stride_bytes, req_align);
            assembled_base = nvme_stage_buffer(checked::add(aligned_stride, need));
            return assembled_base + aligned_stride;
        },
        [&](std::byte* slab_ptr, std::span<const NvmeSeg> chunk_segs) {
            if (!is_split) {
                SEPPIA_CHECK(chunk_segs.size() == 1u,
                             "ExpertTier::stage_nvme_expert: unexpected segment count");
                result = slab_ptr + chunk_segs[0].slab_off;
                return;
            }
            for (const NvmeSeg& s : chunk_segs) {
                std::memcpy(assembled_base + s.dst_off, slab_ptr + s.slab_off, s.len);
            }
            result = assembled_base;
        });
    SEPPIA_CHECK(result != nullptr, "ExpertTier::stage_nvme_expert: staging failed");
    return result;
}

ExpertTier::PlaneSourceKind ExpertTier::pick_promote_source(const LayerRuntime& lr,
                                                              const PlaneRuntime& pr,
                                                              int expert_id) const noexcept {
    if (expert_id < 0 || expert_id >= lr.experts || pr.stride_bytes == 0) {
        return PlaneSourceKind::none;
    }
    if (pr.peer_buf && pr.peer_device_id >= 0 && expert_id < lr.peer_vram_slots) {
        return PlaneSourceKind::peer_vram;
    }
    if (pr.external_host_src != nullptr) return PlaneSourceKind::external_host;
    if (static_cast<std::size_t>(expert_id) < lr.ram_expert_to_slot.size()) {
        const int ram_slot = lr.ram_expert_to_slot[static_cast<std::size_t>(expert_id)];
        if (ram_slot >= 0 && pr.ram_pinned &&
            static_cast<std::size_t>(ram_slot + 1) * pr.stride_bytes <= pr.ram_pinned.bytes()) {
            return PlaneSourceKind::ram_pinned;
        }
    }
    if (pr.nvme_file != nullptr) return PlaneSourceKind::nvme_file;
    return PlaneSourceKind::none;
}

void ExpertTier::fetch_nvme_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                           int phys_slot, Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::fetch_nvme: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    SEPPIA_CHECK(plane_index >= 0 && plane_index < lr.plane_count,
                 "ExpertTier::fetch_nvme: plane out of range");
    SEPPIA_CHECK(expert_id >= 0 && expert_id < lr.experts,
                 "ExpertTier::fetch_nvme: expert_id out of range");
    SEPPIA_CHECK(phys_slot >= 0 && phys_slot < lr.fetch_scratch_slots + lr.max_lru_slots,
                 "ExpertTier::fetch_nvme: phys_slot out of range");

    PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(plane_index)];
    const std::byte* staged = stage_nvme_expert(pr, expert_id);

    cuda::DeviceScope guard(primary_device_id_);
    compute_done_ev_.record(compute_stream);
    compute_done_ev_.wait(copy_stream_.get());
    std::byte* dst = pr.gpu_dst_base() + static_cast<std::size_t>(phys_slot) * pr.stride_bytes;
    const core::Copy copy{dst, staged, pr.stride_bytes};
    dma_batch_.copy_async(std::span<const core::Copy>(&copy, 1), copy_stream_.get());
    copy_done_ev_.record(copy_stream_.get());
    nvme_stage_in_flight_ = true;
    copy_done_ev_.wait(compute_stream);
}

void* ExpertTier::plane_gpu_base(std::size_t layer_index, int plane_index) const noexcept {
    if (layer_index >= layers_.size()) return nullptr;
    const LayerRuntime& lr = layers_[layer_index];
    if (plane_index < 0 || plane_index >= lr.plane_count) return nullptr;
    return lr.planes[static_cast<std::size_t>(plane_index)].gpu_dst_base();
}

void ExpertTier::seed_ram_from_nvme(std::size_t layer_index,
                                    std::span<const int32_t> ram_experts) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::seed_ram_from_nvme: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    if (lr.ram_slots <= 0 || ram_experts.empty()) return;
    if (nvme_stage_in_flight_) {
        cuda::sync_stage(copy_done_ev_);
        nvme_stage_in_flight_ = false;
    }

    const int take = std::min(lr.ram_slots, static_cast<int>(ram_experts.size()));
    std::vector<NvmeSeg> segs;
    segs.reserve(static_cast<std::size_t>(take) * static_cast<std::size_t>(lr.plane_count) * 2u);
    for (int slot = 0; slot < take; ++slot) {
        const int eid = ram_experts[static_cast<std::size_t>(slot)];
        SEPPIA_CHECK(eid >= 0 && eid < lr.experts,
                     "ExpertTier::seed_ram_from_nvme: expert_id out of range");
        lr.ram_expert_to_slot[static_cast<std::size_t>(eid)] = slot;
        for (int p = 0; p < lr.plane_count; ++p) {
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.stride_bytes == 0 || pr.nvme_file == nullptr) continue;
            std::byte* ram_base = pr.ram_pinned.data();
            if (ram_base == nullptr) continue;
            std::byte* dst = ram_base + static_cast<std::size_t>(slot) * pr.stride_bytes;
            if (pr.nvme_file_hi != nullptr) {
                const std::size_t half = pr.stride_bytes / 2u;
                segs.push_back(NvmeSeg{pr.nvme_file,
                                       pr.nvme_offset_bytes + static_cast<std::size_t>(eid) * half,
                                       half, dst, 0});
                segs.push_back(NvmeSeg{pr.nvme_file_hi,
                                       pr.nvme_offset_hi_bytes + static_cast<std::size_t>(eid) * half,
                                       half, dst + half, 0});
            } else {
                segs.push_back(NvmeSeg{
                    pr.nvme_file,
                    pr.nvme_offset_bytes + static_cast<std::size_t>(eid) * pr.stride_bytes,
                    pr.stride_bytes, dst, 0});
            }
        }
    }
    if (segs.empty()) return;

    const std::size_t slab_cap =
        nvme_stage_pinned_ ? nvme_stage_pinned_.bytes() : nvme_stage_fallback_.bytes();
    coalesce_and_read_segments(
        segs, slab_cap,
        [&](std::size_t need, std::size_t req_align) -> std::byte* {
            nvme_stage_align_bytes_ = req_align;
            return nvme_stage_buffer(need);
        },
        [&](std::byte* slab_ptr, std::span<const NvmeSeg> chunk_segs) {
            for (const NvmeSeg& s : chunk_segs) {
                std::memcpy(s.dst_ptr, slab_ptr + s.slab_off, s.len);
            }
        });
}

void ExpertTier::fetch_nvme_experts_batch(std::size_t layer_index,
                                          std::span<const ExpertFetchItem> items,
                                          Stream compute_stream) {
    if (items.empty()) return;
    SEPPIA_CHECK(layer_index < layers_.size(),
                 "ExpertTier::fetch_nvme_experts_batch: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    const int total_slots = lr.fetch_scratch_slots + lr.max_lru_slots;

    std::vector<core::Copy> direct_copies;
    std::vector<NvmeSeg> nvme_segs;
    direct_copies.reserve(items.size() * static_cast<std::size_t>(lr.plane_count));
    nvme_segs.reserve(items.size() * static_cast<std::size_t>(lr.plane_count) * 2u);

    for (const ExpertFetchItem& item : items) {
        SEPPIA_CHECK(item.expert_id >= 0 && item.expert_id < lr.experts,
                     "ExpertTier::fetch_nvme_experts_batch: expert_id out of range");
        SEPPIA_CHECK(item.phys_slot >= 0 && item.phys_slot < total_slots,
                     "ExpertTier::fetch_nvme_experts_batch: phys_slot out of range");
        const int ram_slot = lr.ram_expert_to_slot[static_cast<std::size_t>(item.expert_id)];
        for (int p = 0; p < lr.plane_count; ++p) {
            const PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.stride_bytes == 0) continue;
            std::byte* dst =
                pr.gpu_dst_base() + static_cast<std::size_t>(item.phys_slot) * pr.stride_bytes;
            if (ram_slot >= 0 && pr.ram_pinned &&
                static_cast<std::size_t>(ram_slot + 1) * pr.stride_bytes <= pr.ram_pinned.bytes()) {
                direct_copies.push_back(core::Copy{
                    dst, pr.ram_pinned.data() + static_cast<std::size_t>(ram_slot) * pr.stride_bytes,
                    pr.stride_bytes});
                continue;
            }
            if (pr.external_host_src != nullptr) {
                direct_copies.push_back(core::Copy{
                    dst,
                    pr.external_host_src +
                        static_cast<std::size_t>(item.expert_id) * pr.stride_bytes,
                    pr.stride_bytes});
                continue;
            }
            SEPPIA_CHECK(pr.nvme_file != nullptr,
                         "ExpertTier::fetch_nvme_experts_batch: plane has no backing source");
            if (pr.nvme_file_hi != nullptr) {
                const std::size_t half = pr.stride_bytes / 2u;
                nvme_segs.push_back(NvmeSeg{
                    pr.nvme_file,
                    pr.nvme_offset_bytes + static_cast<std::size_t>(item.expert_id) * half, half,
                    dst, 0});
                nvme_segs.push_back(NvmeSeg{
                    pr.nvme_file_hi,
                    pr.nvme_offset_hi_bytes + static_cast<std::size_t>(item.expert_id) * half, half,
                    dst + half, 0});
            } else {
                nvme_segs.push_back(NvmeSeg{
                    pr.nvme_file,
                    pr.nvme_offset_bytes +
                        static_cast<std::size_t>(item.expert_id) * pr.stride_bytes,
                    pr.stride_bytes, dst, 0});
            }
        }
    }

    if (nvme_segs.empty() && direct_copies.empty()) return;
    cuda::DeviceScope guard(primary_device_id_);
    bool compute_waited = false;
    auto wait_compute_once = [&] {
        if (compute_waited) return;
        compute_done_ev_.record(compute_stream);
        compute_done_ev_.wait(copy_stream_.get());
        compute_waited = true;
    };

    if (!nvme_segs.empty()) {
        const std::size_t slab_cap =
            nvme_stage_pinned_ ? nvme_stage_pinned_.bytes() : nvme_stage_fallback_.bytes();
        bool sent_direct = direct_copies.empty();
        std::vector<core::Copy> chunk_copies;
        coalesce_and_read_segments(
            nvme_segs, slab_cap,
            [&](std::size_t need, std::size_t req_align) -> std::byte* {
                if (nvme_stage_in_flight_) {
                    cuda::sync_stage(copy_done_ev_);
                    nvme_stage_in_flight_ = false;
                }
                nvme_stage_align_bytes_ = req_align;
                return nvme_stage_buffer(need);
            },
            [&](std::byte* slab_ptr, std::span<const NvmeSeg> chunk_segs) {
                chunk_copies.clear();
                if (!sent_direct) {
                    chunk_copies.insert(chunk_copies.end(), direct_copies.begin(),
                                        direct_copies.end());
                    sent_direct = true;
                }
                for (const NvmeSeg& s : chunk_segs) {
                    chunk_copies.push_back(core::Copy{s.dst_ptr, slab_ptr + s.slab_off, s.len});
                }
                wait_compute_once();
                dma_batch_.copy_async(chunk_copies, copy_stream_.get());
                copy_done_ev_.record(copy_stream_.get());
                nvme_stage_in_flight_ = true;
            });
    } else {
        wait_compute_once();
        dma_batch_.copy_async(direct_copies, copy_stream_.get());
        copy_done_ev_.record(copy_stream_.get());
    }
    copy_done_ev_.wait(compute_stream);
}

void ExpertTier::resolve_and_fetch_nvme(std::size_t layer_index,
                                        std::span<const int32_t> expert_ids,
                                        std::span<int32_t> out_slots, Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(),
                 "ExpertTier::resolve_and_fetch_nvme: layer out of range");
    SEPPIA_CHECK(out_slots.size() >= expert_ids.size(),
                 "ExpertTier::resolve_and_fetch_nvme: out_slots too small");
    if (expert_ids.empty()) return;

    LayerRuntime& lr = layers_[layer_index];
    const int avail_slots = lr.fetch_scratch_slots + lr.live_lru_slots;
    SEPPIA_CHECK(avail_slots > 0, "ExpertTier::resolve_and_fetch_nvme: no primary slots");

    const uint64_t step_stamp = ++lr.host_lru_clock;
    std::vector<ExpertFetchItem> misses;
    misses.reserve(expert_ids.size());

    for (std::size_t i = 0; i < expert_ids.size(); ++i) {
        const int32_t eid = expert_ids[i];
        SEPPIA_CHECK(eid >= 0 && eid < lr.experts,
                     "ExpertTier::resolve_and_fetch_nvme: expert_id out of range");
        int32_t slot = lr.host_expert_to_slot[static_cast<std::size_t>(eid)];
        if (slot >= 0 && slot < avail_slots) {
            lr.host_slot_stamp[static_cast<std::size_t>(slot)] = step_stamp;
            out_slots[i] = slot;
            continue;
        }
        int victim = -1;
        uint64_t best_stamp = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < avail_slots; ++s) {
            const uint64_t stamp = lr.host_slot_stamp[static_cast<std::size_t>(s)];
            if (stamp == step_stamp) continue;
            if (lr.host_slot_to_expert[static_cast<std::size_t>(s)] < 0) {
                victim = s;
                break;
            }
            if (stamp < best_stamp) {
                best_stamp = stamp;
                victim = s;
            }
        }
        SEPPIA_CHECK(victim >= 0,
                     "ExpertTier::resolve_and_fetch_nvme: active experts exceed primary slots");
        const int32_t old_e = lr.host_slot_to_expert[static_cast<std::size_t>(victim)];
        if (old_e >= 0 && old_e < lr.experts) {
            lr.host_expert_to_slot[static_cast<std::size_t>(old_e)] = -1;
        }
        lr.host_slot_to_expert[static_cast<std::size_t>(victim)] = eid;
        lr.host_expert_to_slot[static_cast<std::size_t>(eid)] = victim;
        lr.host_slot_stamp[static_cast<std::size_t>(victim)] = step_stamp;
        out_slots[i] = victim;
        misses.push_back(ExpertFetchItem{eid, victim});
    }

    if (!misses.empty()) {
        fetch_nvme_experts_batch(layer_index, misses, compute_stream);
    }
}

void ExpertTier::seed_lru_experts(std::size_t layer_index,
                                  std::span<const int32_t> preferred_experts,
                                  Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::seed_lru_experts: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    const int avail_slots = lr.fetch_scratch_slots + lr.live_lru_slots;
    if (avail_slots <= 0 || preferred_experts.empty()) return;

    const int take = std::min(avail_slots, static_cast<int>(preferred_experts.size()));
    std::vector<int32_t> unique_ids;
    unique_ids.reserve(static_cast<std::size_t>(take));
    for (int32_t eid : preferred_experts) {
        if (eid < 0 || eid >= lr.experts) continue;
        if (std::find(unique_ids.begin(), unique_ids.end(), eid) == unique_ids.end()) {
            unique_ids.push_back(eid);
            if (static_cast<int>(unique_ids.size()) >= take) break;
        }
    }
    if (unique_ids.empty()) return;
    std::vector<int32_t> dummy_slots(unique_ids.size(), -1);
    resolve_and_fetch_nvme(layer_index, unique_ids, dummy_slots, compute_stream);
}

void ExpertTier::fetch_peer_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                           int phys_slot, Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::fetch_peer: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    SEPPIA_CHECK(plane_index >= 0 && plane_index < lr.plane_count,
                 "ExpertTier::fetch_peer: plane out of range");
    PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(plane_index)];
    SEPPIA_CHECK(pr.peer_buf && pr.peer_device_id >= 0 && pr.stride_bytes > 0,
                 "ExpertTier::fetch_peer: plane has no peer buffer");
    SEPPIA_CHECK(expert_id >= 0 && expert_id < lr.peer_vram_slots,
                 "ExpertTier::fetch_peer: expert_id out of range");
    SEPPIA_CHECK(phys_slot >= 0 && phys_slot < lr.fetch_scratch_slots + lr.max_lru_slots,
                 "ExpertTier::fetch_peer: phys_slot out of range");

    cuda::DeviceScope guard(primary_device_id_);
    compute_done_ev_.record(compute_stream);
    compute_done_ev_.wait(copy_stream_.get());
    std::byte* dst = pr.gpu_dst_base() + static_cast<std::size_t>(phys_slot) * pr.stride_bytes;
    const std::byte* src =
        static_cast<const std::byte*>(pr.peer_buf.data()) +
        static_cast<std::size_t>(expert_id) * pr.stride_bytes;
    CUDA_CHECK(cudaMemcpyPeerAsync(dst, primary_device_id_, src, pr.peer_device_id, pr.stride_bytes,
                                   copy_stream_.get()));
    copy_done_ev_.record(copy_stream_.get());
    copy_done_ev_.wait(compute_stream);
}

// dead-wiring-ok: renamed existing public tier API exercised by tests
bool ExpertTier::start_async_swap(const ExpertSwapJob& job, Stream compute_stream) {
    if (job.layer < 0 || static_cast<std::size_t>(job.layer) >= layers_.size()) return false;
    const LayerRuntime& lr = layers_[static_cast<std::size_t>(job.layer)];
    if (job.plane < 0 || job.plane >= lr.plane_count) return false;
    if (job.promote_expert < 0 || job.promote_expert >= lr.experts) return false;
    if (job.dst_slot < 0 || job.dst_slot >= lr.fetch_scratch_slots + lr.live_lru_slots) return false;
    cuda::DeviceScope guard(primary_device_id_);
    if (!schedule_.try_start_swap()) return false;
    try {
        compute_done_ev_.record(compute_stream);
        compute_done_ev_.wait(copy_stream_.get());
        active_swap_ = job;
    } catch (...) {
        unwind_active_swap(compute_stream);
        throw;
    }
    return true;
}

SwapState ExpertTier::step_async_swap(Stream compute_stream) {
    const SwapState state = schedule_.swap_state();
    if (state == SwapState::idle || !active_swap_.has_value()) return SwapState::idle;

    const ExpertSwapJob job = *active_swap_;
    LayerRuntime& lr = layers_[static_cast<std::size_t>(job.layer)];
    PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(job.plane)];
    cuda::DeviceScope guard(primary_device_id_);

    try {
        if (state == SwapState::usage_in_flight) {
            if (!schedule_.advance_swap(SwapState::usage_in_flight, SwapState::demote_copy)) {
                return schedule_.swap_state();
            }
            return SwapState::demote_copy;
        }
        if (state == SwapState::demote_copy) {
            if (!schedule_.advance_swap(SwapState::demote_copy, SwapState::promote_copy)) {
                return schedule_.swap_state();
            }
            SEPPIA_CHECK(pr.stride_bytes > 0 && pr.stride_bytes <= swap_stage_dev_.bytes(),
                         "ExpertTier::step_async_swap: plane missing swap staging buffer");
            const std::size_t expert_off =
                static_cast<std::size_t>(job.promote_expert) * pr.stride_bytes;
            const PlaneSourceKind src_kind = pick_promote_source(lr, pr, job.promote_expert);
            SEPPIA_CHECK(src_kind != PlaneSourceKind::none,
                         "ExpertTier::step_async_swap: no backing source for promote_expert");
            switch (src_kind) {
                case PlaneSourceKind::external_host: {
                    const core::Copy copy{swap_stage_dev_.data(),
                                             pr.external_host_src + expert_off, pr.stride_bytes};
                    dma_batch_.copy_async(std::span<const core::Copy>(&copy, 1),
                                          copy_stream_.get());
                    break;
                }
                case PlaneSourceKind::nvme_file: {
                    const std::byte* staged = stage_nvme_expert(pr, job.promote_expert);
                    const core::Copy copy{swap_stage_dev_.data(), staged, pr.stride_bytes};
                    dma_batch_.copy_async(std::span<const core::Copy>(&copy, 1),
                                          copy_stream_.get());
                    nvme_stage_in_flight_ = true;
                    break;
                }
                case PlaneSourceKind::ram_pinned: {
                    const int ram_slot =
                        lr.ram_expert_to_slot[static_cast<std::size_t>(job.promote_expert)];
                    SEPPIA_CHECK(ram_slot >= 0 && pr.ram_pinned &&
                                     static_cast<std::size_t>(ram_slot + 1) * pr.stride_bytes <=
                                         pr.ram_pinned.bytes(),
                                 "ExpertTier::step_async_swap: promote_expert missing from RAM cache");
                    const std::size_t ram_off =
                        static_cast<std::size_t>(ram_slot) * pr.stride_bytes;
                    const core::Copy copy{swap_stage_dev_.data(),
                                             pr.ram_pinned.data() + ram_off, pr.stride_bytes};
                    dma_batch_.copy_async(std::span<const core::Copy>(&copy, 1),
                                          copy_stream_.get());
                    break;
                }
                case PlaneSourceKind::peer_vram: {
                    const std::byte* peer_src =
                        static_cast<const std::byte*>(pr.peer_buf.data()) + expert_off;
                    CUDA_CHECK(cudaMemcpyPeerAsync(swap_stage_dev_.data(), primary_device_id_,
                                                   peer_src, pr.peer_device_id, pr.stride_bytes,
                                                   copy_stream_.get()));
                    break;
                }
                case PlaneSourceKind::none:
                    break;
            }
            copy_done_ev_.record(copy_stream_.get());
            return SwapState::promote_copy;
        }
        if (state == SwapState::promote_copy) {
            if (!schedule_.advance_swap(SwapState::promote_copy, SwapState::finalize)) {
                return schedule_.swap_state();
            }
            return SwapState::finalize;
        }
        if (state == SwapState::finalize) {
            SEPPIA_CHECK(pr.gpu_dst_base() != nullptr && pr.stride_bytes > 0 &&
                             pr.stride_bytes <= swap_stage_dev_.bytes(),
                         "ExpertTier::step_async_swap: plane missing destination pool");
            compute_done_ev_.record(compute_stream);
            compute_done_ev_.wait(copy_stream_.get());
            std::byte* dst =
                pr.gpu_dst_base() + static_cast<std::size_t>(job.dst_slot) * pr.stride_bytes;
            const core::Copy commit_copy{dst, swap_stage_dev_.data(), pr.stride_bytes};
            dma_batch_.copy_async(std::span<const core::Copy>(&commit_copy, 1),
                                  copy_stream_.get());
            copy_done_ev_.record(copy_stream_.get());
            copy_done_ev_.wait(compute_stream);
            active_swap_.reset();
            schedule_.unwind_swap();
            return SwapState::idle;
        }
    } catch (...) {
        unwind_active_swap(compute_stream);
        throw;
    }
    return schedule_.swap_state();
}

void ExpertTier::unwind_active_swap(Stream compute_stream) noexcept {
    drain_streams_noexcept(compute_stream);
    active_swap_.reset();
    schedule_.unwind_swap();
}

void ExpertTier::sync_layer_live_slots(LayerRuntime& lr, int next_live, Stream compute_stream) {
    if (lr.live_lru_slots == next_live) return;
    if (lr.table.is_backed() && lr.table.plane_count > 0) {
        kernels::moe::cache::resize(lr.table, next_live, compute_stream);
    }
    const int new_avail = lr.fetch_scratch_slots + next_live;
    for (int s = new_avail; s < static_cast<int>(lr.host_slot_to_expert.size()); ++s) {
        const int32_t eid = lr.host_slot_to_expert[static_cast<std::size_t>(s)];
        if (eid >= 0 && eid < lr.experts) {
            lr.host_expert_to_slot[static_cast<std::size_t>(eid)] = -1;
        }
        lr.host_slot_to_expert[static_cast<std::size_t>(s)] = -1;
        lr.host_slot_stamp[static_cast<std::size_t>(s)] = 0;
    }
    lr.live_lru_slots = next_live;
}

LentVmmBatch ExpertTier::release_vmm_chunks(std::size_t max_detach_bytes, Stream compute_stream) {
    LentVmmBatch batch{};
    if (max_detach_bytes == 0 || layers_.empty()) return batch;
    if (!schedule_.start_vmm_reclaim()) return batch;

    struct ReclaimScope {
        ExpertTierSchedule* p = nullptr;
        ~ReclaimScope() noexcept {
            if (p != nullptr) p->end_vmm_reclaim();
        }
    } scope{&schedule_};

    cuda::DeviceScope guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    if (copy_stream_) cuda::sync_setup(copy_stream_.get());
    nvme_stage_in_flight_ = false;
    active_swap_.reset();

    std::size_t remaining = max_detach_bytes;
    for (std::size_t li = 0; li < layers_.size() && remaining > 0; ++li) {
        LayerRuntime& lr = layers_[li];
        if (lr.live_lru_slots <= 0) continue;

        int min_remaining_live = lr.live_lru_slots;
        std::vector<std::pair<int, std::size_t>> plane_keep_floors;
        plane_keep_floors.reserve(static_cast<std::size_t>(lr.plane_count));
        for (int p = 0; p < lr.plane_count; ++p) {
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.vmm_heap.is_fallback() || pr.vmm_heap.mapped_bytes() == 0 || pr.stride_bytes == 0) {
                continue;
            }
            const std::size_t fs_bytes =
                static_cast<std::size_t>(lr.fetch_scratch_slots) * pr.stride_bytes;
            const std::size_t gran = pr.vmm_heap.granularity_bytes();
            const std::size_t floor_bytes =
                fs_bytes > 0 ? math::align_up(fs_bytes, gran) : gran;
            const std::size_t mapped = pr.vmm_heap.mapped_bytes();
            if (mapped <= floor_bytes) continue;
            const std::size_t can_detach = std::min(remaining, mapped - floor_bytes);
            const std::size_t aligned_detach = (can_detach / gran) * gran;
            if (aligned_detach == 0) continue;
            const std::size_t after_mapped = mapped - aligned_detach;
            const std::size_t avail_for_lru =
                after_mapped > fs_bytes ? (after_mapped - fs_bytes) : std::size_t{0};
            const int plane_live = std::min(lr.live_lru_slots,
                                            static_cast<int>(avail_for_lru / pr.stride_bytes));
            min_remaining_live = std::min(min_remaining_live, plane_live);
            plane_keep_floors.emplace_back(p, floor_bytes);
        }

        if (plane_keep_floors.empty()) continue;
        const int min_allowed_live = lr.fetch_scratch_slots > 0 ? 0 : 1;
        const int target_live = std::max(min_allowed_live, min_remaining_live);
        sync_layer_live_slots(lr, target_live, compute_stream);
        if (compute_stream != nullptr) cuda::sync_setup(compute_stream);

        for (const auto& [p, floor_bytes] : plane_keep_floors) {
            if (remaining == 0) break;
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            const std::size_t live_need =
                static_cast<std::size_t>(lr.fetch_scratch_slots + lr.live_lru_slots) *
                pr.stride_bytes;
            const std::size_t keep_bytes = std::max(floor_bytes, live_need);
            std::vector<cuda::VmmChunk> chunks = pr.vmm_heap.detach_tail_chunks(keep_bytes, remaining);
            if (!chunks.empty()) {
                std::size_t got = 0;
                for (const cuda::VmmChunk& c : chunks) got += c.bytes;
                remaining = remaining > got ? remaining - got : 0;
                batch.total_bytes += got;
                batch.entries.push_back(LentVmmBatch::Entry{li, p, std::move(chunks)});
            }
        }
    }
    return batch;
}

bool ExpertTier::reclaim_vmm_chunks(LentVmmBatch&& batch, Stream compute_stream) {
    if (batch.entries.empty()) return false;
    cuda::DeviceScope guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    if (copy_stream_) cuda::sync_setup(copy_stream_.get());
    nvme_stage_in_flight_ = false;

    std::vector<bool> touched(layers_.size(), false);
    for (LentVmmBatch::Entry& entry : batch.entries) {
        if (entry.layer_index >= layers_.size()) continue;
        LayerRuntime& lr = layers_[entry.layer_index];
        if (entry.plane_index < 0 || entry.plane_index >= lr.plane_count) continue;
        PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(entry.plane_index)];
        pr.vmm_heap.attach_tail_chunks(std::move(entry.chunks));
        touched[entry.layer_index] = true;
    }

    bool any_resized = false;
    for (std::size_t li = 0; li < layers_.size(); ++li) {
        if (!touched[li]) continue;
        LayerRuntime& lr = layers_[li];
        int cap_live = lr.max_lru_slots;
        for (int p = 0; p < lr.plane_count; ++p) {
            const PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.vmm_heap.mapped_bytes() == 0 || pr.stride_bytes == 0) continue;
            const std::size_t fs_bytes =
                static_cast<std::size_t>(lr.fetch_scratch_slots) * pr.stride_bytes;
            const std::size_t mapped = pr.vmm_heap.mapped_bytes();
            const std::size_t lru_bytes = mapped > fs_bytes ? (mapped - fs_bytes) : 0;
            cap_live = std::min(cap_live, static_cast<int>(lru_bytes / pr.stride_bytes));
        }
        if (cap_live != lr.live_lru_slots) {
            sync_layer_live_slots(lr, cap_live, compute_stream);
            any_resized = true;
        }
    }
    if (any_resized) {
        if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    }
    batch.entries.clear();
    batch.total_bytes = 0;
    return any_resized;
}

bool ExpertTier::set_cache_slots(int target_live_slots, Stream compute_stream) {
    cuda::DeviceScope guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    if (copy_stream_) cuda::sync_setup(copy_stream_.get());
    nvme_stage_in_flight_ = false;
    active_swap_.reset();
    schedule_.unwind_swap();

    bool changed = false;
    for (LayerRuntime& lr : layers_) {
        if (lr.max_lru_slots <= 0) continue;
        const int min_live = lr.fetch_scratch_slots > 0 ? 0 : 1;
        const int clamped = std::clamp(target_live_slots, min_live, lr.max_lru_slots);
        if (clamped == lr.live_lru_slots) continue;

        if (clamped < lr.live_lru_slots) {
            sync_layer_live_slots(lr, clamped, compute_stream);
            if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
            for (int p = 0; p < lr.plane_count; ++p) {
                PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
                if (!pr.vmm_heap.is_fallback() && pr.stride_bytes > 0) {
                    const std::size_t keep =
                        static_cast<std::size_t>(lr.fetch_scratch_slots + clamped) * pr.stride_bytes;
                    pr.vmm_heap.shrink(keep);
                }
            }
        } else {
            for (int p = 0; p < lr.plane_count; ++p) {
                PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
                if (!pr.vmm_heap.is_fallback() && pr.stride_bytes > 0) {
                    const std::size_t need =
                        static_cast<std::size_t>(lr.fetch_scratch_slots + clamped) * pr.stride_bytes;
                    const std::size_t chunk = pr.vmm_chunk_bytes > 0
                                                  ? pr.vmm_chunk_bytes
                                                  : pr.vmm_heap.granularity_bytes();
                    pr.vmm_heap.grow(need, chunk);
                }
            }
            sync_layer_live_slots(lr, clamped, compute_stream);
            if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
        }
        changed = true;
    }
    return changed;
}

void ExpertTier::drain_streams_noexcept(Stream compute_stream) noexcept {
    cuda::NothrowDeviceScope guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::drain_teardown(compute_stream);
    if (copy_stream_) cuda::drain_teardown(copy_stream_.get());
    nvme_stage_in_flight_ = false;
}

void ExpertTier::release() noexcept {
    drain_streams_noexcept(nullptr);
    active_swap_.reset();
    schedule_.unwind_swap();
    cuda::NothrowDeviceScope primary_guard(primary_device_id_);
    for (LayerRuntime& lr : layers_) {
        for (int p = 0; p < lr.plane_count; ++p) {
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.peer_buf && pr.peer_device_id >= 0) {
                cuda::NothrowDeviceScope peer_guard(pr.peer_device_id);
                pr.peer_buf.reset();
            }
            pr.fallback_buf.reset();
            pr.vmm_heap.release();
            pr.ram_pinned.reset();
        }
        lr.table_buf.reset();
    }
    layers_.clear();
    swap_stage_dev_.reset();
    nvme_stage_pinned_.reset();
    nvme_stage_fallback_.reset();
    nvme_stage_fallback_align_bytes_ = 0;
    copy_done_ev_.reset();
    compute_done_ev_.reset();
    copy_stream_.reset();
}

}  // namespace seppia::moe
