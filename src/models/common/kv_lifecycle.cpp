#include "models/common/kv_lifecycle.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "seppia/draft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace seppia::model {

namespace {

void* byte_add(void* base, std::size_t idx, std::size_t stride_bytes) noexcept {
    return static_cast<std::byte*>(base) + idx * stride_bytes;
}

const void* byte_add_const(const void* base, std::size_t idx, std::size_t stride_bytes) noexcept {
    return static_cast<const std::byte*>(base) + idx * stride_bytes;
}

ElasticVmmResult run_paged_kv_elastic(PagedKv& kv, int target_pages, int min_target_pages,
                                      bool is_grow, bool release_to_driver,
                                      const ElasticKvArgs& args) {
    const bool kv_res = kv.resident.is_active();
    const bool is_initial = is_grow && kv.mapped_pages == 0;
    const int prev_pages = kv.mapped_pages;
    const auto planes = kv.collect_vmm_planes();
    const bool any_fallback = std::ranges::any_of(
        planes, [](const KvVmmPlane& p) { return p.heap != nullptr && p.heap->is_fallback(); });

    const ElasticVmmContext ctx{
        .kv_planes = planes,
        .reservoir = &kv.reservoir,
        .moe_bank = kv_res ? nullptr : args.moe_cache,
        .spill_moe = kv_res ? nullptr : args.spill_moe,
        .model = args.model,
        .drafter = args.drafter,
        .kv_generation = args.model != nullptr ? &kv.generation : nullptr,
        .stream = args.stream,
        .aux_sync_streams = args.aux_sync_streams,
        .vram_floor_bytes = args.vram_floor_bytes,
        .retry_vram_floor_bytes = args.retry_vram_floor_bytes,
        .elastic_headroom_bytes = args.elastic_headroom_bytes,
        .init_mapped_pages = std::max(1, kv.init_mapped_pages),
        .max_pages = std::max(1, kv.max_pages),
        .current_mapped_pages = prev_pages,
        .min_target_pages = min_target_pages,
        .is_initial_map = is_initial,
        .is_wddm = args.is_wddm,
        .release_to_driver = release_to_driver,
        .invalidate_before_remap = any_fallback && args.model != nullptr,
        .log_prefix = args.log_prefix,
    };

    const ElasticVmmResult res =
        is_grow ? elastic_vmm_grow(ctx, target_pages) : elastic_vmm_shrink(ctx, target_pages);
    if (kv_res && is_grow && res.mapped_pages > prev_pages) {
        try {
            kv.resident.ensure_pages(res.mapped_pages, args.stream);
        } catch (const admission::Exhausted&) {
            ElasticVmmContext rb = ctx;
            rb.current_mapped_pages = res.mapped_pages;
            rb.init_mapped_pages = std::max(1, prev_pages);
            rb.model = nullptr;
            rb.kv_generation = nullptr;
            rb.invalidate_before_remap = false;
            (void)elastic_vmm_shrink(rb, std::max(1, prev_pages));
            return ElasticVmmResult{
                .mapped_pages = prev_pages,
                .prev_moe_slots = res.prev_moe_slots,
                .next_moe_slots = res.prev_moe_slots,
                .graphs_invalidated = res.graphs_invalidated,
                .oom_clamped = true,
            };
        }
    }
    kv.mapped_pages = res.mapped_pages;
    kv.mapped_ctx = std::min(kv.max_ctx, res.mapped_pages * kv.page_tokens);
    return res;
}

}  // namespace

std::vector<KvVmmPlane> PagedKv::collect_vmm_planes() const {
    const bool kv_res = resident.is_active();
    std::vector<KvVmmPlane> planes;
    planes.reserve(static_cast<std::size_t>(std::max(0, num_layers)) * (kv_res ? 1u : 4u));
    for (int f = 0; f < num_layers; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (!kv_res) {
            if (k_page_bytes > 0 && fi < k_heaps.size() && fi < k_ptrs.size()) {
                planes.push_back({const_cast<cuda::Heap*>(&k_heaps[fi]), k_ptrs[fi], k_page_bytes});
            }
            if (v_page_bytes > 0 && fi < v_heaps.size() && fi < v_ptrs.size()) {
                planes.push_back({const_cast<cuda::Heap*>(&v_heaps[fi]), v_ptrs[fi], v_page_bytes});
            }
            if (aux_page_bytes > 0 && fi < aux_heaps.size() && fi < aux_ptrs.size()) {
                planes.push_back(
                    {const_cast<cuda::Heap*>(&aux_heaps[fi]), aux_ptrs[fi], aux_page_bytes});
            }
        }
        if (index_page_bytes > 0 && fi < index_heaps.size() && fi < index_ptrs.size()) {
            planes.push_back(
                {const_cast<cuda::Heap*>(&index_heaps[fi]), index_ptrs[fi], index_page_bytes});
        }
    }
    return planes;
}

bool PagedKv::is_moe_degraded(const ElasticKvArgs& args) const noexcept {
    if (resident.is_active()) return false;
    if (args.spill_moe != nullptr && !args.spill_moe->is_fallback_vmm()) {
        const int n = args.spill_moe->layer_count();
        for (int i = 0; i < n; ++i) {
            if (args.spill_moe->live_slots(i) < args.spill_moe->max_slots(i)) return true;
        }
        return false;
    }
    return args.moe_cache != nullptr && args.moe_cache->is_degraded();
}

ElasticVmmResult PagedKv::grow_pages(int target_pages, int min_target_pages,
                                     const ElasticKvArgs& args) {
    if (num_layers <= 0) {
        const int clamped = std::clamp(target_pages, 0, max_pages);
        mapped_pages = std::max(mapped_pages, clamped);
        mapped_ctx = std::min(max_ctx, mapped_pages * page_tokens);
        return ElasticVmmResult{.mapped_pages = mapped_pages};
    }
    const int clamped = std::clamp(target_pages, std::max(1, init_mapped_pages), max_pages);
    if (clamped <= mapped_pages && !is_moe_degraded(args)) {
        return ElasticVmmResult{.mapped_pages = mapped_pages};
    }
    return run_paged_kv_elastic(*this, clamped, min_target_pages, true, false, args);
}

ElasticVmmResult PagedKv::shrink_pages(int target_pages, bool release_to_driver,
                                       const ElasticKvArgs& args) {
    if (num_layers <= 0) {
        const int clamped = std::clamp(target_pages, init_mapped_pages, max_pages);
        mapped_pages = std::min(mapped_pages, clamped);
        mapped_ctx = std::min(max_ctx, mapped_pages * page_tokens);
        return ElasticVmmResult{.mapped_pages = mapped_pages};
    }
    const int clamped = std::clamp(target_pages, std::max(1, init_mapped_pages), max_pages);
    if (clamped >= mapped_pages && !is_moe_degraded(args)) {
        return ElasticVmmResult{.mapped_pages = mapped_pages};
    }
    return run_paged_kv_elastic(*this, clamped, 0, false, release_to_driver, args);
}

void PagedKv::clamp_max_ctx(int new_max_ctx_tokens) noexcept {
    if (new_max_ctx_tokens <= 0 || new_max_ctx_tokens >= max_ctx) return;
    max_ctx = new_max_ctx_tokens;
    max_pages = std::min(max_pages, math::ceil_div(max_ctx, page_tokens));
    mapped_pages = std::min(mapped_pages, max_pages);
    mapped_ctx = std::min(max_ctx, mapped_pages * page_tokens);
    init_mapped_pages = std::min(init_mapped_pages, max_pages);
    init_mapped_ctx = std::min(max_ctx, init_mapped_pages * page_tokens);
}

void PagedKv::copy_kv_pages(std::span<const std::int32_t> dst_pages,
                            std::span<const std::int32_t> src_pages, Stream stream) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "PagedKv::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        SEPPIA_CHECK(dst_pages[i] >= 0 && dst_pages[i] < mapped_pages && src_pages[i] >= 0 &&
                         src_pages[i] < mapped_pages,
                     "PagedKv::copy_kv_pages: page_id out of range");
    }
    const bool kv_res = resident.is_active();
    if (kv_res) resident.copy_pages(dst_pages, src_pages, stream);
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        if (dst_pages[i] == src_pages[i]) continue;
        const auto du = static_cast<std::size_t>(dst_pages[i]);
        const auto su = static_cast<std::size_t>(src_pages[i]);
        for (int f = 0; f < num_layers; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (!kv_res) {
                if (k_page_bytes > 0 && fi < k_ptrs.size() && k_ptrs[fi] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(byte_add(k_ptrs[fi], du, k_page_bytes),
                                               byte_add_const(k_ptrs[fi], su, k_page_bytes),
                                               k_page_bytes, cudaMemcpyDeviceToDevice, stream));
                }
                if (v_page_bytes > 0 && fi < v_ptrs.size() && v_ptrs[fi] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(byte_add(v_ptrs[fi], du, v_page_bytes),
                                               byte_add_const(v_ptrs[fi], su, v_page_bytes),
                                               v_page_bytes, cudaMemcpyDeviceToDevice, stream));
                }
                if (aux_page_bytes > 0 && fi < aux_ptrs.size() && aux_ptrs[fi] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(byte_add(aux_ptrs[fi], du, aux_page_bytes),
                                               byte_add_const(aux_ptrs[fi], su, aux_page_bytes),
                                               aux_page_bytes, cudaMemcpyDeviceToDevice, stream));
                }
            }
            if (index_page_bytes > 0 && fi < index_ptrs.size() && index_ptrs[fi] != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(byte_add(index_ptrs[fi], du, index_page_bytes),
                                           byte_add_const(index_ptrs[fi], su, index_page_bytes),
                                           index_page_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
}

void PagedKv::describe_kv_segments(std::span<const std::int32_t> page_ids,
                                   std::optional<int> phys_seal_slot, cuda::PackPlan& plan) const {
    const bool kv_res = resident.is_active();
    for (int f = 0; f < num_layers; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (!kv_res) {
            if (k_page_bytes > 0 && fi < k_ptrs.size() && k_ptrs[fi] != nullptr) {
                cuda::append_coalesced_plane_segments(plan, k_ptrs[fi], k_page_bytes, page_ids,
                                                      mapped_pages);
            }
            if (v_page_bytes > 0 && fi < v_ptrs.size() && v_ptrs[fi] != nullptr) {
                cuda::append_coalesced_plane_segments(plan, v_ptrs[fi], v_page_bytes, page_ids,
                                                      mapped_pages);
            }
            if (aux_page_bytes > 0 && fi < aux_ptrs.size() && aux_ptrs[fi] != nullptr) {
                cuda::append_coalesced_plane_segments(plan, aux_ptrs[fi], aux_page_bytes, page_ids,
                                                      mapped_pages);
            }
        }
        if (index_page_bytes > 0 && fi < index_ptrs.size() && index_ptrs[fi] != nullptr) {
            cuda::append_coalesced_plane_segments(plan, index_ptrs[fi], index_page_bytes, page_ids,
                                                  mapped_pages);
        }
    }
    if (kv::is_sealed(format) && phys_seal_slot.has_value() && *phys_seal_slot >= 0) {
        const auto su = static_cast<std::size_t>(*phys_seal_slot);
        for (int f = 0; f < num_layers; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (sink_slot_stride_bytes > 0 && fi < k_sink_ptrs.size() &&
                k_sink_ptrs[fi] != nullptr) {
                plan.push(byte_add(k_sink_ptrs[fi], su, sink_slot_stride_bytes),
                          sink_slot_stride_bytes);
                plan.push(byte_add(v_sink_ptrs[fi], su, sink_slot_stride_bytes),
                          sink_slot_stride_bytes);
            }
            if (win_slot_stride_bytes > 0 && fi < k_win_ptrs.size() && k_win_ptrs[fi] != nullptr) {
                plan.push(byte_add(k_win_ptrs[fi], su, win_slot_stride_bytes),
                          win_slot_stride_bytes);
                plan.push(byte_add(v_win_ptrs[fi], su, win_slot_stride_bytes),
                          win_slot_stride_bytes);
            }
        }
    }
}

void PagedKv::reset_seal_slot(int phys_slot_id, Stream stream) const {
    if (!kv::is_sealed(format) || phys_slot_id < 0) return;
    const auto su = static_cast<std::size_t>(phys_slot_id);
    for (int f = 0; f < num_layers; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (sink_slot_stride_bytes > 0 && fi < k_sink_ptrs.size() && k_sink_ptrs[fi] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(byte_add(k_sink_ptrs[fi], su, sink_slot_stride_bytes), 0,
                                       sink_slot_stride_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(byte_add(v_sink_ptrs[fi], su, sink_slot_stride_bytes), 0,
                                       sink_slot_stride_bytes, stream));
        }
        if (win_slot_stride_bytes > 0 && fi < k_win_ptrs.size() && k_win_ptrs[fi] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(byte_add(k_win_ptrs[fi], su, win_slot_stride_bytes), 0,
                                       win_slot_stride_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(byte_add(v_win_ptrs[fi], su, win_slot_stride_bytes), 0,
                                       win_slot_stride_bytes, stream));
        }
    }
}

void PagedKv::copy_seal_slot(int dst_phys_slot, int src_phys_slot, Stream stream) const {
    if (!kv::is_sealed(format) || dst_phys_slot < 0 || src_phys_slot < 0 ||
        dst_phys_slot == src_phys_slot) {
        return;
    }
    const auto du = static_cast<std::size_t>(dst_phys_slot);
    const auto su = static_cast<std::size_t>(src_phys_slot);
    for (int f = 0; f < num_layers; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (sink_slot_stride_bytes > 0 && fi < k_sink_ptrs.size() && k_sink_ptrs[fi] != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(byte_add(k_sink_ptrs[fi], du, sink_slot_stride_bytes),
                                       byte_add_const(k_sink_ptrs[fi], su, sink_slot_stride_bytes),
                                       sink_slot_stride_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(byte_add(v_sink_ptrs[fi], du, sink_slot_stride_bytes),
                                       byte_add_const(v_sink_ptrs[fi], su, sink_slot_stride_bytes),
                                       sink_slot_stride_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (win_slot_stride_bytes > 0 && fi < k_win_ptrs.size() && k_win_ptrs[fi] != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(byte_add(k_win_ptrs[fi], du, win_slot_stride_bytes),
                                       byte_add_const(k_win_ptrs[fi], su, win_slot_stride_bytes),
                                       win_slot_stride_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(byte_add(v_win_ptrs[fi], du, win_slot_stride_bytes),
                                       byte_add_const(v_win_ptrs[fi], su, win_slot_stride_bytes),
                                       win_slot_stride_bytes, cudaMemcpyDeviceToDevice, stream));
        }
    }
}

models::KvMemoryStats PagedKv::kv_memory_stats(std::size_t extra_committed_bytes,
                                               std::size_t extra_reserved_bytes) const noexcept {
    std::size_t committed = extra_committed_bytes;
    std::size_t reserved = extra_reserved_bytes;
    auto accumulate = [&](const std::vector<cuda::Heap>& heaps) {
        for (const auto& h : heaps) {
            committed += h.mapped_bytes();
            reserved += h.reserved_bytes();
        }
    };
    accumulate(k_heaps);
    accumulate(v_heaps);
    accumulate(aux_heaps);
    accumulate(index_heaps);
    return models::KvMemoryStats{committed, reserved};
}

void PagedKv::invalidate_kv_pages(std::span<const std::int32_t> page_ids, Stream stream) {
    if (resident.is_active()) resident.invalidate_pages(page_ids, stream);
}

std::size_t PagedKv::host_kv_pages_bytes(std::span<const std::int32_t> page_ids) const {
    return resident.is_active() ? resident.host_pages_bytes(page_ids) : 0;
}

void PagedKv::pack_host_kv_pages(std::span<const std::int32_t> page_ids, std::size_t offset_bytes,
                                 std::size_t len_bytes, std::byte* dst) const {
    if (resident.is_active()) resident.pack_host_pages(page_ids, offset_bytes, len_bytes, dst);
}

void PagedKv::unpack_host_kv_pages(std::span<const std::int32_t> page_ids, std::size_t offset_bytes,
                                   std::size_t len_bytes, const std::byte* src, Stream stream) {
    if (resident.is_active()) {
        resident.unpack_host_pages(page_ids, offset_bytes, len_bytes, src, stream);
    }
}

models::KvResidentRuntimeStats PagedKv::kv_resident_stats() const noexcept {
    if (!resident.is_active()) return {};
    const KvResidentStats st = resident.cached_stats();
    return models::KvResidentRuntimeStats{
        .is_active = st.is_active,
        .resident_pages = st.resident_pages,
        .hits = st.hits,
        .misses = st.misses,
        .hit_pct = st.hit_pct,
    };
}

KvSlots::~KvSlots() noexcept { drain_uploads(); }

KvSlots::KvSlots(KvSlots&& other) noexcept
    : max_slots(std::exchange(other.max_slots, 0)),
      checkpoint_slots(std::exchange(other.checkpoint_slots, 0)),
      max_pages_per_slot(std::exchange(other.max_pages_per_slot, 0)),
      dev_block_tables(std::exchange(other.dev_block_tables, nullptr)),
      host_slot_pages(std::move(other.host_slot_pages)),
      host_slot_pos(std::move(other.host_slot_pos)),
      staging_buf_(std::move(other.staging_buf_)),
      staging_ring_(std::exchange(other.staging_ring_, {nullptr, nullptr})),
      staging_cap_(std::exchange(other.staging_cap_, 0)),
      ring_slot_(std::exchange(other.ring_slot_, 0)),
      h2d_done_(std::move(other.h2d_done_)),
      h2d_in_flight_(std::exchange(other.h2d_in_flight_, {false, false})) {}

KvSlots& KvSlots::operator=(KvSlots&& other) noexcept {
    if (this == &other) return *this;
    drain_uploads();
    max_slots = std::exchange(other.max_slots, 0);
    checkpoint_slots = std::exchange(other.checkpoint_slots, 0);
    max_pages_per_slot = std::exchange(other.max_pages_per_slot, 0);
    dev_block_tables = std::exchange(other.dev_block_tables, nullptr);
    host_slot_pages = std::move(other.host_slot_pages);
    host_slot_pos = std::move(other.host_slot_pos);
    staging_buf_ = std::move(other.staging_buf_);
    staging_ring_ = std::exchange(other.staging_ring_, {nullptr, nullptr});
    staging_cap_ = std::exchange(other.staging_cap_, 0);
    ring_slot_ = std::exchange(other.ring_slot_, 0);
    h2d_done_ = std::move(other.h2d_done_);
    h2d_in_flight_ = std::exchange(other.h2d_in_flight_, {false, false});
    return *this;
}

void KvSlots::drain_uploads() noexcept {
    for (std::size_t i = 0; i < 2u; ++i) {
        if (h2d_in_flight_[i] && h2d_done_[i]) cuda::drain_teardown(h2d_done_[i]);
        h2d_in_flight_[i] = false;
    }
}

bool KvSlots::ensure_staging_capacity(int min_pages) {
    if (min_pages <= 0) return true;
    if (staging_cap_ >= min_pages && staging_ring_[0] != nullptr && staging_ring_[1] != nullptr) {
        return true;
    }
    drain_uploads();
    const std::size_t per_ring_bytes =
        math::align_up(static_cast<std::size_t>(min_pages) * sizeof(std::int32_t), 64u);
    auto pinned = cuda::try_pin(per_ring_bytes * 2u);
    if (!pinned) return false;
    staging_buf_ = std::move(*pinned);
    auto* const base = static_cast<std::byte*>(staging_buf_.data());
    staging_ring_[0] = reinterpret_cast<std::int32_t*>(base);
    staging_ring_[1] = reinterpret_cast<std::int32_t*>(base + per_ring_bytes);
    staging_cap_ = static_cast<int>(per_ring_bytes / sizeof(std::int32_t));
    for (std::size_t i = 0; i < 2u; ++i) {
        if (!h2d_done_[i]) h2d_done_[i] = cuda::Event::create();
        h2d_in_flight_[i] = false;
    }
    ring_slot_ = 0;
    return true;
}

void KvSlots::init(int max_slots_in, int checkpoint_slots_in, int max_pages_per_slot_in,
                   std::int32_t* dev_block_tables_in) {
    drain_uploads();
    max_slots = std::max(0, max_slots_in);
    checkpoint_slots = std::max(0, checkpoint_slots_in);
    max_pages_per_slot = std::max(0, max_pages_per_slot_in);
    dev_block_tables = dev_block_tables_in;
    const auto total = static_cast<std::size_t>(max_slots + checkpoint_slots);
    host_slot_pages.assign(static_cast<std::size_t>(max_slots), {});
    host_slot_pos.assign(total, 0);
    if (max_pages_per_slot > 0) (void)ensure_staging_capacity(max_pages_per_slot);
}

void KvSlots::set_slot_pages(std::int32_t slot_id, std::span<const std::int32_t> page_ids,
                             Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "KvSlots::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= max_pages_per_slot,
                 "KvSlots::set_slot_pages: page_ids exceeds max_pages_per_slot");
    host_slot_pages[static_cast<std::size_t>(slot_id)].assign(page_ids.begin(), page_ids.end());
    if (page_ids.empty() || dev_block_tables == nullptr) return;
    std::int32_t* const dst = dev_block_tables + static_cast<std::size_t>(slot_id) *
                                                     static_cast<std::size_t>(max_pages_per_slot);
    const std::size_t bytes = page_ids.size() * sizeof(std::int32_t);
    if (ensure_staging_capacity(static_cast<int>(page_ids.size()))) {
        const auto idx = static_cast<std::size_t>(ring_slot_);
        ring_slot_ ^= 1;
        if (h2d_in_flight_[idx]) {
            cuda::sync_stage(h2d_done_[idx]);
            h2d_in_flight_[idx] = false;
        }
        std::int32_t* const staged = staging_ring_[idx];
        std::memcpy(staged, page_ids.data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(dst, staged, bytes, cudaMemcpyHostToDevice, stream));
        h2d_done_[idx].record(stream);
        h2d_in_flight_[idx] = true;
        return;
    }
    perf::state().note("pageable_h2d",
                       "KvSlots::set_slot_pages: block table upload fell back to pageable H2D");
    CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), bytes, cudaMemcpyHostToDevice, stream));
}

void KvSlots::record_page(int slot_id, int logical_page, int phys_page) {
    if (slot_id < 0 || slot_id >= max_slots || logical_page < 0 ||
        logical_page >= max_pages_per_slot || phys_page < 0) {
        return;
    }
    auto& pages = host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(pages.size()) <= logical_page) {
        pages.resize(static_cast<std::size_t>(logical_page + 1), 0);
    }
    pages[static_cast<std::size_t>(logical_page)] = phys_page;
}

void KvSlots::clear_slot(std::int32_t slot_id) noexcept {
    if (slot_id < 0) return;
    const auto idx = static_cast<std::size_t>(slot_id);
    if (idx < host_slot_pages.size()) host_slot_pages[idx].clear();
    if (idx < host_slot_pos.size()) host_slot_pos[idx] = 0;
}

void KvSlots::copy_slot_meta(int dst_slot, int src_slot) noexcept {
    if (dst_slot < 0 || src_slot < 0 || dst_slot == src_slot) return;
    const auto d = static_cast<std::size_t>(dst_slot);
    const auto s = static_cast<std::size_t>(src_slot);
    if (d < host_slot_pos.size() && s < host_slot_pos.size()) {
        host_slot_pos[d] = host_slot_pos[s];
    }
    if (d < host_slot_pages.size() && s < host_slot_pages.size()) {
        host_slot_pages[d] = host_slot_pages[s];
    }
}

int KvSlots::resolve_phys_slot(models::SlotRef ref) const {
    if (ref.kind == models::SlotKind::checkpoint) {
        SEPPIA_CHECK(ref.id >= 0 && ref.id < checkpoint_slots,
                     "KvSlots::resolve_phys_slot: checkpoint slot out of range");
        return max_slots + ref.id;
    }
    SEPPIA_CHECK(ref.id >= 0 && ref.id < max_slots,
                 "KvSlots::resolve_phys_slot: active slot out of range");
    return ref.id;
}

bool wake_heap_from_ram(cuda::Heap& weight_heap, Stream stream) {
    if (!weight_heap.is_parked()) return true;
    return weight_heap.restore_from_host(stream);
}

models::SlotSampleResult sample_slot_logits(models::Sampler& sampler, std::int32_t slot_id,
                                            int max_slots, const float* batch_logits_dev,
                                            int batch_logits_rows,
                                            const float* fallback_logits_dev, int vocab_size,
                                            const models::SlotSampling& sampling,
                                            const std::uint32_t* bitmask_host,
                                            int bitmask_stride_words, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "model::sample_slot_logits: slot_id out of range");
    const float* const logits_ptr =
        (batch_logits_dev != nullptr && slot_id < batch_logits_rows)
            ? (batch_logits_dev +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(vocab_size))
            : fallback_logits_dev;
    SEPPIA_CHECK(logits_ptr != nullptr, "model::sample_slot_logits: null logits pointer");
    return sampler.sample_single_logits(slot_id, logits_ptr, vocab_size, sampling, bitmask_host,
                                        bitmask_stride_words, stream);
}

models::SlotSampleResult sample_logits_row(models::Sampler& sampler, std::int32_t slot_id,
                                           int max_slots, const float* logits_dev,
                                           const float* fallback_logits_dev,
                                           std::int64_t logits_stride_elems, int vocab_size,
                                           int row_idx, const models::SlotSampling& sampling,
                                           const std::uint32_t* bitmask_host,
                                           int bitmask_stride_words, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots,
                 "model::sample_logits_row: slot_id out of range");
    const float* const base = logits_dev != nullptr ? logits_dev : fallback_logits_dev;
    const std::int64_t stride =
        logits_stride_elems > 0 ? logits_stride_elems : static_cast<std::int64_t>(vocab_size);
    SEPPIA_CHECK(base != nullptr && row_idx >= 0 && stride > 0,
                 "model::sample_logits_row: invalid logits");
    const float* const logits_ptr =
        base + static_cast<std::size_t>(row_idx) * static_cast<std::size_t>(stride);
    return sampler.sample_single_logits(slot_id, logits_ptr, static_cast<int>(stride), sampling,
                                        bitmask_host, bitmask_stride_words, stream);
}

void set_slot_modifiers(models::Sampler& sampler, std::int32_t slot_id, const Sampling& sampling,
                        std::span<const std::int32_t> history_tokens, Stream stream) {
    if (!sampler.is_initialized()) return;
    sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream);
}

void copy_logits_to_host(const float* logits_dev, std::span<float> out_host, int min_vocab_size,
                         Stream stream) {
    if (out_host.empty()) return;
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(std::max(0, min_vocab_size)),
                 "model::copy_logits_to_host: invalid logits buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
}

}  // namespace seppia::model
