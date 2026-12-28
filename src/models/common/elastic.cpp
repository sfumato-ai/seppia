#include "models/common/elastic.h"

#include "core/checked.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "kernels/moe/cache.h"
#include "models/common/model.h"
#include "models/common/spill_moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

namespace seppia::model {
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

std::vector<MoePlaneSpec> snapshot_moe_specs(const MoeCache& bank) {
    std::vector<MoePlaneSpec> specs;
    specs.reserve(bank.planes.size());
    for (const MoeCachePlane& mp : bank.planes) specs.push_back(mp.spec());
    return specs;
}

struct PoolReturnGuard {
    cuda::VmmReservoir* reservoir = nullptr;
    std::vector<cuda::VmmChunk>* pool = nullptr;
    std::size_t pre_pool_size = 0;
    bool release_donated = false;
    bool release_all_pool = false;
    bool active = true;

    ~PoolReturnGuard() noexcept { release(); }

    void release() noexcept {
        if (!active || pool == nullptr) return;
        active = false;
        if (reservoir != nullptr) {
            if (release_all_pool) {
                pool->clear();
            } else if (release_donated && pool->size() > pre_pool_size) {
                pool->resize(pre_pool_size);
            }
            reservoir->deposit(std::move(*pool));
        } else {
            pool->clear();
        }
    }
};

struct ElasticDriverRefs {
    std::span<const KvVmmPlane> kv_planes{};
    MoeCache* moe_bank = nullptr;
    models::SpillMoe* spill_moe = nullptr;
    models::Model* model = nullptr;
    draft::Drafter* drafter = nullptr;
    std::uint32_t* kv_generation = nullptr;
    std::unique_ptr<admission::Ledger::Budget>* budget = nullptr;
    std::size_t* floor_bytes = nullptr;
    Stream stream = nullptr;
    bool invalidate_before_remap = false;
};

ElasticApplyResult apply_elastic(ElasticStepInput input, const MoeCacheView& cache,
                                 std::span<const KvPlaneSpec> initial_kv,
                                 std::span<cuda::Heap* const> ordered,
                                 cuda::VmmReservoir* reservoir, ElasticDriverRefs& driver) {
    for (const auto* heap : ordered) {
        if (heap && !heap->is_fallback() && heap->device() != input.device) {
            throw std::invalid_argument("VMM plane device mismatch");
        }
    }
    auto& ledger = cuda::memory_ledger();
    const admission::Resource dev_res{admission::ResourceKind::device, input.device};
    input.layers = cache.layers;
    input.live = cache.live;
    input.invalidate_before_remap = driver.invalidate_before_remap;

    std::vector<cuda::VmmChunk> pool =
        reservoir ? reservoir->take_all() : std::vector<cuda::VmmChunk>{};
    PoolReturnGuard pool_guard{reservoir, &pool, pool.size(), false, false, true};

    auto extents_of = [&]() {
        std::vector<cuda::VmmExtent> out;
        out.reserve(pool.size());
        for (const auto& chunk : pool) out.push_back({chunk.bytes, chunk.device});
        return out;
    };
    auto refresh_budget = [&]() {
        ledger.refresh(cuda::observe_memory, false, std::span(&dev_res, 1));
        auto snap = ledger.snapshot();
        return gpu::Snapshot{std::move(snap.limits), snap.epoch};
    };
    auto invalidate_graphs = [&]() {
        if (driver.kv_generation != nullptr) ++(*driver.kv_generation);
        if (driver.model != nullptr) driver.model->invalidate_graphs();
    };
    auto snapshot_kv = [&]() -> std::vector<KvPlaneSpec> {
        if (!driver.kv_planes.empty()) return snapshot_kv_specs(driver.kv_planes);
        return std::vector<KvPlaneSpec>(initial_kv.begin(), initial_kv.end());
    };
    auto snapshot_moe = [&]() -> std::vector<MoePlaneSpec> {
        std::vector<MoePlaneSpec> specs;
        if (driver.spill_moe != nullptr && !driver.spill_moe->is_fallback_vmm()) {
            specs = driver.spill_moe->cache_view().planes;
        } else if (driver.moe_bank != nullptr && driver.moe_bank->has_planes()) {
            specs = snapshot_moe_specs(*driver.moe_bank);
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

    ElasticStepper stepper(input);
    std::vector<KvPlaneSpec> kv_specs(initial_kv.begin(), initial_kv.end());
    std::vector<MoePlaneSpec> moe_specs = cache.planes;
    std::vector<cuda::VmmExtent> pool_extents = extents_of();

    ElasticObservation obs{};
    obs.budget = refresh_budget();
    obs.pool = pool_extents;
    obs.kv_planes = kv_specs;
    obs.moe_planes = moe_specs;

    for (;;) {
        const ElasticCmd cmd = stepper.advance(obs);
        obs.vmm_commit_failed = false;
        obs.failed_resource = {};
        obs.failed_shortfall_bytes.reset();

        switch (cmd.kind) {
            case ElasticCmdKind::done: {
                pool_guard.release_donated = cmd.release_donated;
                pool_guard.release_all_pool = cmd.release_all_pool;
                pool_guard.release();
                if (cmd.trim_pools) cuda::trim_device_mem_pools(driver.stream);
                return stepper.take_outcome();
            }
            case ElasticCmdKind::fail_oom: {
                pool_guard.release_donated = false;
                pool_guard.release_all_pool = false;
                pool_guard.release();
                return stepper.take_outcome();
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
                    pool_guard.pre_pool_size = pool.size();
                }
                if (cmd.retry_floor_bytes && driver.budget != nullptr &&
                    driver.floor_bytes != nullptr && *cmd.retry_floor_bytes < *driver.floor_bytes) {
                    *driver.floor_bytes = *cmd.retry_floor_bytes;
                    driver.budget->reset();
                    *driver.budget = std::make_unique<admission::Ledger::Budget>(
                        ledger,
                        std::vector<admission::Ledger::Ceiling>{{dev_res, *driver.floor_bytes, {}}});
                }
                if (cmd.reclaim_caches) {
                    if (!driver.invalidate_before_remap) invalidate_graphs();
                    if (driver.drafter != nullptr) driver.drafter->clear_caches();
                    cuda::trim_device_mem_pools(driver.stream);
                }
                pool_extents = extents_of();
                obs.budget = refresh_budget();
                obs.pool = pool_extents;
                break;
            }
            case ElasticCmdKind::settle_wddm: {
                if (driver.stream != nullptr) cuda::sync_setup(driver.stream);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                obs.budget = refresh_budget();
                break;
            }
            case ElasticCmdKind::commit_vmm: {
                if (cmd.prepare_remap) invalidate_graphs();
                pool_guard.pre_pool_size = pool.size();
                try {
                    cuda::transfer_vmm(ordered, cmd.targets, pool);
                } catch (const admission::Exhausted& e) {
                    if (!ledger.snapshot().healthy) {
                        throw std::logic_error("failed VMM backing cleanup");
                    }
                    obs.vmm_commit_failed = true;
                    obs.failed_resource = e.resource;
                    obs.failed_shortfall_bytes = e.shortfall_bytes;
                }
                kv_specs = snapshot_kv();
                moe_specs = snapshot_moe();
                pool_extents = extents_of();
                obs.budget = refresh_budget();
                obs.pool = pool_extents;
                obs.kv_planes = kv_specs;
                obs.moe_planes = moe_specs;
                break;
            }
        }
    }
}

}  // namespace

std::size_t MoeCache::add_layer(int id, int experts, int slots, int fetch, int floor,
                                bool elastic, kernels::Expert& ex,
                                kernels::moe::cache::Table& table,
                                std::span<const cuda::PinnedHost> pinned,
                                cuda::Heap& storage, Stream stream) {
    namespace cache = kernels::moe::cache;
    const auto metadata = cache::bytes(experts, slots, fetch);
    const auto count = checked::add(slots, fetch);
    const bool is_exl3 = (ex.w13_format == weights::ExpertFormat::exl3 ||
                          ex.w2_format == weights::ExpertFormat::exl3);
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
    table = cache::bind(storage.alloc(metadata, 256), experts, slots, fetch, live);
    auto backed = metadata;
    std::vector<MoeCachePlane> added_planes;
    added_planes.reserve(pointers.size());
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
            plane.heap.grow(base, granularity);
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
    planes.reserve(planes.size() + added_planes.size());
    layers.reserve(layers.size() + 1);
    tables.reserve(tables.size() + 1);
    layer_live_slots.reserve(layer_live_slots.size() + 1);
    layer_max_slots.reserve(layer_max_slots.size() + 1);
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
    layers.push_back({id, live, slots, 1});
    tables.push_back(&table);
    layer_live_slots.push_back(live);
    layer_max_slots.push_back(slots);
    initial_vmm_bytes_ = mapped_bytes();
    sync_slot_summary();
    return backed;
}

std::size_t MoeCache::mapped_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& plane : planes) total += plane.heap.mapped_bytes();
    return total;
}

void MoeCache::sync_slot_summary() noexcept {
    if (layer_live_slots.empty() || layer_live_slots.size() != layer_max_slots.size()) return;
    live_slots = *std::ranges::min_element(layer_live_slots);
    max_slots = *std::ranges::max_element(layer_max_slots);
    if (!layers.empty()) {
        floor_slots = layers.front().floor_slots;
        for (const auto& layer : layers) floor_slots = std::min(floor_slots, layer.floor_slots);
    }
    partial = false;
    for (std::size_t i = 0; i < layer_live_slots.size(); ++i) {
        if (layer_live_slots[i] < layer_max_slots[i]) {
            partial = true;
            break;
        }
    }
}

void MoeCache::bind_spill(models::SpillMoe& owner) {
    if (spill || !layers.empty()) throw std::logic_error("duplicate expert cache owner");
    spill = &owner;
}

bool MoeCache::can_become_direct() const noexcept {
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

std::size_t MoeCache::bytes_to_full_direct() const {
    if (!can_become_direct()) return std::numeric_limits<std::size_t>::max();
    return moe_bytes_to_full_direct(snapshot_moe_specs(*this));
}

int MoeCache::direct_experts() const noexcept {
    if (spill != nullptr) return 0;
    int total = 0;
    for (const kernels::moe::cache::Table* table : tables) {
        if (table != nullptr && table->is_backed() && !table->active()) {
            total += table->experts;
        }
    }
    return total;
}

void MoeCache::report(std::span<gpu::LayerExpertPlan> placement) const {
    const auto report_layer = [&](int id, int live, int fetch) {
        auto layer = std::ranges::find(placement, id, &gpu::LayerExpertPlan::layer);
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

bool MoeCache::fill_prepare(int device, Stream stream) {
    cuda::DeviceGuard guard(device);
    if (spill) {
        spill->fill(stream);
        return false;
    }
    return !planes.empty() && !layers.empty();
}

void MoeCache::fill_verify_device(int device, Stream stream) {
    cuda::DeviceGuard guard(device);
    auto& ledger = cuda::memory_ledger();
    const admission::Resource dev_res{admission::ResourceKind::device, device};
    cuda::sync_setup(stream);
    ledger.refresh(cuda::observe_memory, false, std::span(&dev_res, 1));
    ledger.verify(std::span(&dev_res, 1));
}

MoeCache::FillPassResult MoeCache::fill_pass(int device, Stream stream, bool remap_only) {
    cuda::DeviceGuard guard(device);
    namespace cache = kernels::moe::cache;
    auto& ledger = cuda::memory_ledger();
    const auto verify = [&] { fill_verify_device(device, stream); };

    verify();
    const auto base = snapshot_moe_specs(*this);
    const auto observe = [&]() -> gpu::Snapshot {
        verify();
        const auto snapshot = ledger.snapshot();
        return {snapshot.limits, snapshot.epoch};
    };
    const auto grow_to = [&](std::span<const int> target_counts) {
        for (std::size_t i = 0; i < planes.size(); ++i) {
            auto& plane = planes[i];
            const auto target = moe_plane_target_bytes(base[i], target_counts[plane.layer_index]);
            if (target > plane.heap.mapped_bytes()) {
                plane.heap.grow(target, plane.chunk_bytes);
            }
        }
        verify();
    };
    const auto shrink_to = [&](std::span<const int> target_counts) {
        cuda::sync_setup(stream);
        for (std::size_t i = 0; i < planes.size(); ++i) {
            auto& heap = planes[i].heap;
            const auto target = std::max(
                base[i].mapped_bytes,
                moe_plane_target_bytes(base[i], target_counts[planes[i].layer_index]));
            if (heap.mapped_bytes() > target) heap.shrink(target);
            if (heap.mapped_bytes() != target) {
                throw std::logic_error("failed to restore the protected cache");
            }
        }
        verify();
    };
    const auto seed = [&](std::span<const int> target_counts) {
        for (std::size_t i = 0; i < tables.size(); ++i) {
            auto& table = *tables[i];
            if (table.live_slots == target_counts[i]) continue;
            cache::resize(table, target_counts[i], stream);
            cache::seed(table, stream);
        }
    };

    const CacheFillResult fill_res =
        fill_cache(device, layers, base, observe, grow_to, shrink_to);
    seed(fill_res.committed_counts);
    if (remap_only) {
        for (std::size_t i = 0; i < tables.size(); ++i) {
            auto& table = *tables[i];
            table.min_occupied_slots = fill_res.committed_counts[i];
            table.has_remapped = true;
        }
    }
    verify();

    const bool direct = std::ranges::all_of(tables, [](const auto* table) {
        return table->live_slots == table->experts && !table->fetch_scratch_slots;
    });
    if (direct && !remap_only) {
        for (auto* table : tables) {
            table->has_remapped = false;
            table->min_occupied_slots = table->experts;
        }
    }
    return FillPassResult{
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

void MoeCache::fill_rollback_direct(int device, Stream stream) {
    cuda::DeviceGuard guard(device);
    namespace cache = kernels::moe::cache;
    cuda::sync_setup(stream);
    std::vector<int> floor_counts(layers.size());
    for (std::size_t i = 0; i < layers.size(); ++i) {
        floor_counts[i] = layers[i].floor_slots;
    }
    for (std::size_t i = 0; i < tables.size(); ++i) {
        auto& table = *tables[i];
        if (table.live_slots != floor_counts[i]) {
            cache::resize(table, floor_counts[i], stream);
            cache::seed(table, stream);
        }
    }
    cuda::sync_setup(stream);
    const auto base = snapshot_moe_specs(*this);
    for (std::size_t i = 0; i < planes.size(); ++i) {
        auto& heap = planes[i].heap;
        const auto target = moe_plane_target_bytes(base[i], floor_counts[planes[i].layer_index]);
        if (heap.mapped_bytes() > target) heap.shrink(target);
        if (heap.mapped_bytes() != target) {
            throw std::logic_error("failed to restore the protected cache");
        }
    }
    for (std::size_t i = 0; i < tables.size(); ++i) {
        auto& table = *tables[i];
        table.min_occupied_slots = layers[i].floor_slots;
        table.has_remapped = true;
    }
    perf::state().note_engine("expert_dispatch_pressure",
                              "recalculated expert storage for the prepared graphs");
}

void MoeCache::fill_finalize_counts(std::span<const int> counts, bool partial_fill, int kept_min,
                                    int req_min) {
    if (partial_fill) {
        const std::string msg = "retained partial expert cache (" + std::to_string(kept_min) +
                                "/" + std::to_string(req_min) + " slots)";
        perf::state().note_engine("expert_fill_pressure", msg.c_str());
    }
    finalize_startup_fill_max_slots(layers, counts);
    for (auto& plane : planes) plane.max_slots = counts[plane.layer_index];
    layer_live_slots.assign(counts.begin(), counts.end());
    layer_max_slots.assign(counts.begin(), counts.end());
    initial_vmm_bytes_ = mapped_bytes();
    lent_bytes_ = 0;
    sync_slot_summary();
    if (!tables.empty() && live_slots > floor_slots) {
        const int total_experts = tables.front() != nullptr ? tables.front()->experts : max_slots;
        log::info("moe-cache " + std::to_string(live_slots) + "/" + std::to_string(total_experts) +
                  " slots x " + std::to_string(layers.size()) + " layers (filled)");
    }
}

void MoeCache::fill(int device, Stream stream, bool allow_direct) {
    fill(
        device, stream,
        [this](bool direct, bool trim_inactive) {
            if (dispatch_owner_ != nullptr) {
                dispatch_owner_->bind_expert_dispatch(direct, trim_inactive);
            }
        },
        allow_direct);
}

void MoeCache::finalize_floor_slots() {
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
    finalize_startup_fill_max_slots(layers, committed);
    for (auto& plane : planes) plane.max_slots = committed.at(plane.layer_index);
    layer_live_slots = committed;
    layer_max_slots = committed;
    initial_vmm_bytes_ = mapped_bytes();
    lent_bytes_ = 0;
    sync_slot_summary();
}

MoeCacheView MoeCache::cache_view() {
    MoeCacheView view;
    view.layers = layers;
    view.planes = snapshot_moe_specs(*this);
    for (const auto* table : tables) view.live.push_back(table->live_slots);
    for (auto& plane : planes) view.heaps.push_back(&plane.heap);
    return view;
}

void MoeCache::commit_slots(std::span<const int> counts, Stream stream) {
    namespace cache = kernels::moe::cache;
    if (layer_max_slots.size() != layers.size()) {
        layer_max_slots.resize(layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i) layer_max_slots[i] = layers[i].max_slots;
    }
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
        if (dispatch_owner_ != nullptr) dispatch_owner_->bind_expert_dispatch(false, false);
    } else if (any_grew) {
        const bool all_slots_direct = std::ranges::all_of(tables, [](const auto* table) {
            return table->live_slots == table->experts && table->fetch_scratch_slots == 0;
        });
        const bool all_direct =
            allow_direct_expert_dispatch(direct_dispatch_ready_, all_slots_direct);
        if (all_direct && dispatch_owner_ != nullptr) {
            try {
                dispatch_owner_->bind_expert_dispatch(true, false);
            } catch (const admission::Exhausted&) {
                direct_dispatch_ready_ = false;
                for (auto* table : tables) table->has_remapped = true;
                dispatch_owner_->bind_expert_dispatch(false, true);
                perf::state().note("expert_dispatch_pressure",
                                   "retained remapped expert dispatch under VRAM pressure");
            }
        }
    }

    const std::size_t mapped = mapped_bytes();
    lent_bytes_ = initial_vmm_bytes_ > mapped ? (initial_vmm_bytes_ - mapped) : 0;
    sync_slot_summary();
}

std::size_t MoeCache::lend_vram(std::size_t target_lent_bytes, Stream stream,
                                cuda::VmmReservoir* reservoir) {
    if (spill) return spill->set_kv_lend_bytes(target_lent_bytes, stream);
    if (!has_planes() || layers.empty()) return 0;
    if (stream != nullptr) cuda::sync_setup(stream);

    const std::size_t cur_lent = lent_bytes_;
    if (target_lent_bytes <= cur_lent) return cur_lent;

    const auto view = cache_view();
    if (desired_live_slots_.empty()) desired_live_slots_ = view.live;

    const MoeBorrowPlan plan =
        plan_moe_borrow_counts(view.layers, view.live, view.planes, target_lent_bytes - cur_lent);
    if (plan.freed_bytes == 0 || plan.counts == view.live) return lent_bytes_;

    std::vector<cuda::VmmTarget> targets;
    targets.reserve(view.planes.size());
    for (const auto& plane : view.planes) {
        const std::size_t bytes = moe_plane_target_bytes(plane, plan.counts[plane.layer_index]);
        if (bytes > plane.mapped_bytes) throw std::logic_error("invalid moe cache loan");
        targets.push_back(cuda::VmmTarget::for_plane(plane, bytes));
    }
    std::vector<cuda::VmmChunk> donated;
    cuda::transfer_vmm(view.heaps, targets, donated);
    donated.clear();
    if (reservoir != nullptr) reservoir->clear();
    commit_slots(plan.counts, stream);
    cuda::memory_ledger().refresh(cuda::observe_memory);
    return lent_bytes_;
}

void MoeCache::restore_vram(std::size_t target_lent_bytes, Stream stream) {
    if (spill) {
        if (spill->lent_bytes() > target_lent_bytes) {
            (void)spill->set_kv_lend_bytes(target_lent_bytes, stream);
        }
        return;
    }
    if (!has_planes() || desired_live_slots_.size() != layers.size()) return;
    if (target_lent_bytes >= lent_bytes_) return;
    if (stream != nullptr) cuda::sync_setup(stream);
    auto view = cache_view();
    const std::vector<int> target_counts = plan_moe_restore_counts(
        layers, view.live, desired_live_slots_, view.planes, initial_vmm_bytes_,
        target_lent_bytes);
    if (view.live == target_counts) {
        if (layer_live_slots == desired_live_slots_) desired_live_slots_.clear();
        return;
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        view.layers[i].max_slots = std::min(layers[i].max_slots, target_counts[i]);
    }
    for (auto& mp : view.planes) {
        mp.max_slots = view.layers[mp.layer_index].max_slots;
    }
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    const ElasticStepInput input{.shrink = true, .device = device};
    ElasticDriverRefs driver{};
    driver.moe_bank = this;
    driver.stream = stream;
    const auto applied = apply_elastic(input, view, {}, view.heaps, nullptr, driver);
    if (applied.applied && !applied.plan.counts.empty()) {
        commit_slots(applied.plan.counts, stream);
    }
    if (layer_live_slots == desired_live_slots_) {
        desired_live_slots_.clear();
    } else if (layer_live_slots != target_counts) {
        perf::state().note("expert_restore_pressure",
                           "retained partial moe cache restore under VRAM pressure");
    }
}

namespace {

ElasticVmmResult resize_kv(const ElasticVmmContext& ctx, int target_pages, bool shrink) {
    auto* bank = ctx.moe_bank;
    auto* spill = ctx.spill_moe ? ctx.spill_moe : (bank ? bank->spill : nullptr);
    const int cur = std::max(0, ctx.current_mapped_pages);
    const int prior = bank ? bank->live_slots : 0;
    ElasticVmmResult result{cur, prior, prior};

    MoeCacheView cache;
    if (!ctx.is_initial_map) {
        if (spill && !spill->is_fallback_vmm()) cache = spill->cache_view();
        else if (bank && bank->has_planes()) cache = bank->cache_view();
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
    cuda::DeviceGuard guard(device);
    auto& ledger = cuda::memory_ledger();
    const admission::Resource resource{gpu::ResourceKind::device, device};
    std::size_t floor_bytes = ctx.vram_floor_bytes;
    if (!ctx.is_initial_map) {
        if (const auto active = ledger.inspect(resource);
            active && active->account.floor_bytes > 0) {
            floor_bytes = std::min(floor_bytes, active->account.floor_bytes);
        }
        if (shrink && ctx.retry_vram_floor_bytes) {
            floor_bytes = std::min(floor_bytes, *ctx.retry_vram_floor_bytes);
        }
    }
    auto budget = std::make_unique<admission::Ledger::Budget>(
        ledger, std::vector<admission::Ledger::Ceiling>{{resource, floor_bytes, {}}});

    const auto kv = snapshot_kv_specs(ctx.kv_planes);
    cuda::sync_setup(ctx.stream);
    for (Stream aux : ctx.aux_sync_streams) {
        if (aux != nullptr && aux != ctx.stream) cuda::sync_setup(aux);
    }
    if (spill) spill->fence_lending(ctx.stream);
    const std::size_t elastic_headroom_bytes =
        (!ctx.is_initial_map && !cache.layers.empty())
            ? (ctx.elastic_headroom_bytes > 0
                   ? ctx.elastic_headroom_bytes
                   : (!shrink && bank != nullptr ? bank->runtime_headroom_bytes : std::size_t{0}))
            : std::size_t{0};
    const ElasticStepInput input{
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
        .moe_bank = bank,
        .spill_moe = spill,
        .model = ctx.model,
        .drafter = ctx.drafter,
        .kv_generation = ctx.kv_generation,
        .budget = &budget,
        .floor_bytes = &floor_bytes,
        .stream = ctx.stream,
        .invalidate_before_remap = ctx.invalidate_before_remap,
    };
    const ElasticApplyResult applied =
        apply_elastic(input, cache, kv, heaps, ctx.reservoir, driver);
    const bool reclaimed_graphs =
        applied.caches_reclaimed && !ctx.invalidate_before_remap &&
        (ctx.model != nullptr || ctx.kv_generation != nullptr);
    result.graphs_invalidated = applied.graphs_invalidated || reclaimed_graphs;
    result.oom_clamped = applied.oom_clamped;
    if (applied.plan.is_noop && !applied.applied) return result;

    if (!applied.applied) {
        if (ctx.is_initial_map) {
            throw admission::Exhausted(applied.plan.fit.resource, "initial VMM backing",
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
            if (spill) spill->commit_slots(counts, ctx.stream);
            else if (bank) bank->commit_slots(counts, ctx.stream);
        }
        result.next_moe_slots = bank ? bank->live_slots : 0;
        if (bank && result.next_moe_slots != prior) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "%s: kv-%s %d -> %d pages, moe-cache %d -> %d/%d slots",
                          ctx.log_prefix ? ctx.log_prefix : "vmm", shrink ? "shrink" : "grow", cur,
                          result.mapped_pages, prior, result.next_moe_slots, bank->max_slots);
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
            still_degraded |= cur_slots < cache.layers[i].max_slots;
        }
        if (still_degraded) {
            perf::state().note("expert_restore_pressure", "retained the backed cache prefix");
        }
    }
    return result;
}

}  // namespace

ElasticVmmResult elastic_vmm_grow(const ElasticVmmContext& ctx, int target_pages) {
    return resize_kv(ctx, target_pages, false);
}

ElasticVmmResult elastic_vmm_shrink(const ElasticVmmContext& ctx, int target_pages) {
    return resize_kv(ctx, target_pages, true);
}

ElasticApplyResult elastic_restore_moe_view(const MoeCacheView& view, int device,
                                            cuda::VmmReservoir* reservoir, Stream stream,
                                            models::SpillMoe* spill_moe) {
    const ElasticStepInput input{.shrink = true, .device = device};
    ElasticDriverRefs driver{};
    driver.spill_moe = spill_moe;
    driver.stream = stream;
    return apply_elastic(input, view, {}, view.heaps, reservoir, driver);
}

models::ElasticCacheState summarize_elastic_cache_state(const MoeCache& bank,
                                                        const models::SpillMoe* spill) noexcept {
    models::ElasticCacheState out{};
    if (spill != nullptr) {
        out.spill_lent_bytes = spill->lent_bytes();
        const int n = spill->layer_count();
        try {
            out.layer_residency.reserve(static_cast<std::size_t>(std::max(0, n)));
            for (int i = 0; i < n; ++i) {
                const int live = spill->live_slots(i);
                const int cap = spill->max_slots(i);
                const int total = std::max(cap, spill->num_experts(i));
                out.live_slots += live;
                out.max_slots += cap;
                out.layer_residency.push_back(LayerResidency{
                    .layer_idx = static_cast<uint16_t>(std::max(0, spill->layer_id(i))),
                    .gpu_slots = static_cast<uint16_t>(std::max(0, live)),
                    .total_slots = static_cast<uint16_t>(std::max(0, total)),
                });
            }
        } catch (...) {
        }
        return out;
    }
    out.direct_experts = bank.direct_experts();
    if (bank.has_planes()) {
        out.live_slots = bank.live_slots;
        out.max_slots = bank.max_slots;
        out.partial = bank.is_degraded();
        try {
            out.layer_residency.reserve(bank.layers.size());
            for (std::size_t i = 0; i < bank.layers.size(); ++i) {
                const int live = i < bank.layer_live_slots.size() ? bank.layer_live_slots[i]
                                                                  : bank.live_slots;
                const int total =
                    (i < bank.tables.size() && bank.tables[i] != nullptr &&
                     bank.tables[i]->experts > 0)
                        ? bank.tables[i]->experts
                        : (i < bank.layer_max_slots.size() ? bank.layer_max_slots[i]
                                                           : bank.layers[i].max_slots);
                out.layer_residency.push_back(LayerResidency{
                    .layer_idx = static_cast<uint16_t>(std::max(0, bank.layers[i].layer)),
                    .gpu_slots = static_cast<uint16_t>(std::max(0, live)),
                    .total_slots = static_cast<uint16_t>(std::max(0, total)),
                });
            }
        } catch (...) {
        }
    }
    return out;
}

SpillStats summarize_spill_stats(const MoeCache& bank, const models::SpillMoe* spill,
                                 const gpu::MemoryPlan& plan) noexcept {
    std::size_t off_gpu_bytes = 0;
    for (const MoeCachePlane& plane : bank.planes) {
        const std::size_t idx = plane.layer_index;
        const int total =
            (idx < bank.tables.size() && bank.tables[idx] != nullptr && bank.tables[idx]->experts > 0)
                ? bank.tables[idx]->experts
                : plane.max_slots;
        const int live =
            idx < bank.layer_live_slots.size() ? bank.layer_live_slots[idx] : bank.live_slots;
        if (total > live) {
            off_gpu_bytes += static_cast<std::size_t>(total - live) * plane.stride_bytes;
        }
    }
    const MoeCacheSnapshot snap{
        .has_planes = bank.has_planes(),
        .is_degraded = bank.is_degraded(),
        .table_count = static_cast<int>(bank.tables.size()),
        .live_slots = bank.live_slots,
        .max_slots = bank.max_slots,
        .direct_experts = bank.direct_experts(),
        .off_gpu_expert_bytes = off_gpu_bytes,
    };
    const SpillStats spill_stats = spill != nullptr ? spill->stats() : SpillStats{};
    return summarize_spill_stats_plan(snap, spill != nullptr ? &spill_stats : nullptr, plan);
}

void report_moe_cache_stats(std::string_view tag,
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

}  // namespace seppia::model
