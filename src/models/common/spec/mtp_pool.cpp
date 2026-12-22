#include "models/common/spec/mtp_pool.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "models/common/hybrid.h"
#include "models/common/spec/suffix.h"
#include "models/common/weight_layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models {
namespace {

constexpr std::size_t k_align_bytes = k_mtp_pool_align_bytes;

std::size_t aligned_offset(Bump& bump, std::size_t bytes) noexcept {
    return model::bump_offset(bump, bytes, k_align_bytes);
}

bool same_plane_bytes(const MtpPlaneBytes& a, const MtpPlaneBytes& b) noexcept {
    return a.k_bytes == b.k_bytes && a.v_bytes == b.v_bytes && a.aux_bytes == b.aux_bytes &&
           a.extra_plane_bytes == b.extra_plane_bytes;
}

int32_t maybe_sanitize(int32_t tok, int32_t placeholder_id) noexcept {
    return placeholder_id >= 0 ? draft::sanitize_token_id(tok, placeholder_id) : tok;
}

int64_t slot_rope_delta(std::span<const int64_t> rope_pos_deltas, int32_t slot_id) noexcept {
    if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= rope_pos_deltas.size()) return 0;
    return rope_pos_deltas[static_cast<std::size_t>(slot_id)];
}

}  // namespace

void MtpSlotPool::init(const MtpSlotPoolSpec& spec, int requested_slots,
                       std::size_t usable_vram_bytes, Stream stream) {
    SEPPIA_CHECK(spec.slot0_ctx_tokens >= 16, "MtpSlotPool::init: slot0_ctx_tokens must be >= 16");
    SEPPIA_CHECK(spec.extra_slot_ctx_tokens >= 16,
                 "MtpSlotPool::init: extra_slot_ctx_tokens must be >= 16");
    if (spec.paged_kv) {
        SEPPIA_CHECK(spec.kv_page_tokens > 0, "MtpSlotPool::init: kv_page_tokens must be > 0");
        SEPPIA_CHECK((spec.slot0_ctx_tokens % spec.kv_page_tokens) == 0 &&
                         (spec.extra_slot_ctx_tokens % spec.kv_page_tokens) == 0,
                     "MtpSlotPool::init: paged ctx_tokens must be a multiple of kv_page_tokens");
    }

    int planned_slots = 1;
    const draft::SlotCaps next_caps =
        plan_mtp_slot_caps(spec, requested_slots, usable_vram_bytes, planned_slots);

    const bool unchanged =
        initialized_ && slot_count_ == planned_slots && spec_.paged_kv == spec.paged_kv &&
        spec_.kv_page_tokens == spec.kv_page_tokens &&
        spec_.slot0_ctx_tokens == spec.slot0_ctx_tokens &&
        spec_.extra_slot_ctx_tokens == spec.extra_slot_ctx_tokens &&
        spec_.pending_h_bytes == spec.pending_h_bytes &&
        same_plane_bytes(spec_.slot0_planes, spec.slot0_planes) &&
        same_plane_bytes(spec_.extra_planes, spec.extra_planes);
    if (unchanged) return;

    spec_ = spec;
    caps_ = next_caps;
    slot_count_ = planned_slots;
    initialized_ = true;
    kv_k_slab_ = nullptr;
    kv_v_slab_ = nullptr;
    kv_aux_slab_ = nullptr;
    extra_plane_slab_ = nullptr;
    pending_h_table_dev_ = nullptr;
    block_tables_dev_ = nullptr;
    slot0_pages_ = 0;
    extra_slot_pages_ = 0;
    max_pages_per_slot_ = 0;
    k_page_stride_bytes_ = 0;
    v_page_stride_bytes_ = 0;
    aux_page_stride_bytes_ = 0;
    extra_plane_page_stride_bytes_ = 0;
    slots_.assign(static_cast<std::size_t>(slot_count_), MtpSlotView{});

    const std::size_t pending_row_bytes = spec_.pending_h_bytes;
    const std::size_t pending_table_bytes =
        static_cast<std::size_t>(slot_count_) * pending_row_bytes;

    auto s = static_cast<cudaStream_t>(stream);
    if (spec_.paged_kv) {
        slot0_pages_ = spec_.slot0_ctx_tokens / spec_.kv_page_tokens;
        extra_slot_pages_ = spec_.extra_slot_ctx_tokens / spec_.kv_page_tokens;
        max_pages_per_slot_ = std::max(slot0_pages_, extra_slot_pages_);
        const int total_pages = slot0_pages_ + (slot_count_ - 1) * extra_slot_pages_;

        SEPPIA_CHECK(slot0_pages_ > 0 && extra_slot_pages_ > 0,
                     "MtpSlotPool::init: paged slot page count must be > 0");
        SEPPIA_CHECK((spec_.slot0_planes.k_bytes % static_cast<std::size_t>(slot0_pages_)) == 0 &&
                         (spec_.slot0_planes.v_bytes % static_cast<std::size_t>(slot0_pages_)) == 0 &&
                         (spec_.slot0_planes.aux_bytes % static_cast<std::size_t>(slot0_pages_)) == 0 &&
                         (spec_.slot0_planes.extra_plane_bytes %
                          static_cast<std::size_t>(slot0_pages_)) == 0,
                     "MtpSlotPool::init: paged plane bytes must divide evenly by slot0 pages");

        k_page_stride_bytes_ =
            static_cast<int64_t>(spec_.slot0_planes.k_bytes / static_cast<std::size_t>(slot0_pages_));
        v_page_stride_bytes_ =
            static_cast<int64_t>(spec_.slot0_planes.v_bytes / static_cast<std::size_t>(slot0_pages_));
        aux_page_stride_bytes_ = static_cast<int64_t>(
            spec_.slot0_planes.aux_bytes / static_cast<std::size_t>(slot0_pages_));
        extra_plane_page_stride_bytes_ = static_cast<int64_t>(
            spec_.slot0_planes.extra_plane_bytes / static_cast<std::size_t>(slot0_pages_));

        const auto ep = static_cast<std::size_t>(extra_slot_pages_);
        SEPPIA_CHECK(spec_.extra_planes.k_bytes == ep * static_cast<std::size_t>(k_page_stride_bytes_) &&
                         spec_.extra_planes.v_bytes ==
                             ep * static_cast<std::size_t>(v_page_stride_bytes_) &&
                         spec_.extra_planes.aux_bytes ==
                             ep * static_cast<std::size_t>(aux_page_stride_bytes_) &&
                         spec_.extra_planes.extra_plane_bytes ==
                             ep * static_cast<std::size_t>(extra_plane_page_stride_bytes_),
                     "MtpSlotPool::init: paged extra_planes must match extra_slot_pages * page_stride");

        const std::size_t total_k =
            static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(k_page_stride_bytes_);
        const std::size_t total_v =
            static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(v_page_stride_bytes_);
        const std::size_t total_aux =
            static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(aux_page_stride_bytes_);
        const std::size_t total_extra =
            static_cast<std::size_t>(total_pages) *
            static_cast<std::size_t>(extra_plane_page_stride_bytes_);
        const std::size_t bt_elems =
            static_cast<std::size_t>(slot_count_) * static_cast<std::size_t>(max_pages_per_slot_);
        const std::size_t bt_bytes = bt_elems * sizeof(int32_t);

        Bump b = Bump::measure();
        const std::size_t o_k = total_k > 0 ? aligned_offset(b, total_k) : 0;
        const std::size_t o_v = total_v > 0 ? aligned_offset(b, total_v) : 0;
        const std::size_t o_aux = total_aux > 0 ? aligned_offset(b, total_aux) : 0;
        const std::size_t o_extra = total_extra > 0 ? aligned_offset(b, total_extra) : 0;
        const std::size_t o_pending =
            pending_table_bytes > 0 ? aligned_offset(b, pending_table_bytes) : 0;
        const std::size_t o_bt = bt_bytes > 0 ? aligned_offset(b, bt_bytes) : 0;

        arena_.resize(b.used_bytes(k_align_bytes));
        if (arena_.capacity_bytes() > 0) {
            CUDA_CHECK(cudaMemsetAsync(arena_.data(), 0, arena_.capacity_bytes(), s));
        }

        kv_k_slab_ = total_k > 0 ? arena_.at(o_k) : nullptr;
        kv_v_slab_ = total_v > 0 ? arena_.at(o_v) : nullptr;
        kv_aux_slab_ = total_aux > 0 ? arena_.at(o_aux) : nullptr;
        extra_plane_slab_ = total_extra > 0 ? arena_.at(o_extra) : nullptr;
        pending_h_table_dev_ =
            pending_table_bytes > 0 ? reinterpret_cast<uint16_t*>(arena_.at(o_pending)) : nullptr;
        block_tables_dev_ = bt_bytes > 0 ? reinterpret_cast<int32_t*>(arena_.at(o_bt)) : nullptr;

        std::vector<int32_t> host_bt(bt_elems, -1);
        const std::size_t pending_elems = pending_row_bytes / sizeof(uint16_t);
        for (int sid = 0; sid < slot_count_; ++sid) {
            const int base = (sid == 0) ? 0 : (slot0_pages_ + (sid - 1) * extra_slot_pages_);
            const int pages = (sid == 0) ? slot0_pages_ : extra_slot_pages_;
            for (int p = 0; p < pages; ++p) {
                host_bt[static_cast<std::size_t>(sid) *
                            static_cast<std::size_t>(max_pages_per_slot_) +
                        static_cast<std::size_t>(p)] = base + p;
            }
            MtpSlotView& v = slots_[static_cast<std::size_t>(sid)];
            v.base_page = base;
            v.kv_k = kv_k_slab_
                         ? static_cast<std::byte*>(kv_k_slab_) +
                               static_cast<std::size_t>(base) *
                                   static_cast<std::size_t>(k_page_stride_bytes_)
                         : nullptr;
            v.kv_v = kv_v_slab_
                         ? static_cast<std::byte*>(kv_v_slab_) +
                               static_cast<std::size_t>(base) *
                                   static_cast<std::size_t>(v_page_stride_bytes_)
                         : nullptr;
            v.kv_aux = kv_aux_slab_
                           ? static_cast<std::byte*>(kv_aux_slab_) +
                                 static_cast<std::size_t>(base) *
                                     static_cast<std::size_t>(aux_page_stride_bytes_)
                           : nullptr;
            v.extra_plane = extra_plane_slab_
                                ? static_cast<std::byte*>(extra_plane_slab_) +
                                      static_cast<std::size_t>(base) *
                                          static_cast<std::size_t>(extra_plane_page_stride_bytes_)
                                : nullptr;
            v.pending_h_bf16 = pending_h_table_dev_
                                   ? (pending_h_table_dev_ +
                                      static_cast<std::size_t>(sid) * pending_elems)
                                   : nullptr;
            v.window.max_ctx = (sid == 0) ? spec_.slot0_ctx_tokens : spec_.extra_slot_ctx_tokens;
            v.window.reset();
            v.pending_h_pos = -1;
        }
        if (bt_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(block_tables_dev_, host_bt.data(), bt_bytes,
                                       cudaMemcpyHostToDevice, s));
            cuda::sync_setup(stream);
        }
        return;
    }

    Bump b = Bump::measure();
    std::vector<std::array<std::size_t, 4>> slot_offs(static_cast<std::size_t>(slot_count_));
    for (int sid = 0; sid < slot_count_; ++sid) {
        const MtpPlaneBytes& pl = (sid == 0) ? spec_.slot0_planes : spec_.extra_planes;
        slot_offs[static_cast<std::size_t>(sid)] = {
            pl.k_bytes > 0 ? aligned_offset(b, pl.k_bytes) : 0,
            pl.v_bytes > 0 ? aligned_offset(b, pl.v_bytes) : 0,
            pl.aux_bytes > 0 ? aligned_offset(b, pl.aux_bytes) : 0,
            pl.extra_plane_bytes > 0 ? aligned_offset(b, pl.extra_plane_bytes) : 0,
        };
    }
    const std::size_t o_pending =
        pending_table_bytes > 0 ? aligned_offset(b, pending_table_bytes) : 0;

    arena_.resize(b.used_bytes(k_align_bytes));
    if (arena_.capacity_bytes() > 0) {
        CUDA_CHECK(cudaMemsetAsync(arena_.data(), 0, arena_.capacity_bytes(), s));
    }
    pending_h_table_dev_ =
        pending_table_bytes > 0 ? reinterpret_cast<uint16_t*>(arena_.at(o_pending)) : nullptr;

    const std::size_t pending_elems = pending_row_bytes / sizeof(uint16_t);
    for (int sid = 0; sid < slot_count_; ++sid) {
        const MtpPlaneBytes& pl = (sid == 0) ? spec_.slot0_planes : spec_.extra_planes;
        const auto& o = slot_offs[static_cast<std::size_t>(sid)];
        MtpSlotView& v = slots_[static_cast<std::size_t>(sid)];
        v.kv_k = pl.k_bytes > 0 ? arena_.at(o[0]) : nullptr;
        v.kv_v = pl.v_bytes > 0 ? arena_.at(o[1]) : nullptr;
        v.kv_aux = pl.aux_bytes > 0 ? arena_.at(o[2]) : nullptr;
        v.extra_plane = pl.extra_plane_bytes > 0 ? arena_.at(o[3]) : nullptr;
        v.pending_h_bf16 = pending_h_table_dev_
                               ? (pending_h_table_dev_ +
                                  static_cast<std::size_t>(sid) * pending_elems)
                               : nullptr;
        v.window.max_ctx = (sid == 0) ? spec_.slot0_ctx_tokens : spec_.extra_slot_ctx_tokens;
        v.window.reset();
        v.pending_h_pos = -1;
        v.base_page = 0;
    }
    if (slot_count_ > 0) {
        kv_k_slab_ = slots_[0].kv_k;
        kv_v_slab_ = slots_[0].kv_v;
        kv_aux_slab_ = slots_[0].kv_aux;
        extra_plane_slab_ = slots_[0].extra_plane;
    }
}

void MtpSlotPool::reset_slot(int32_t slot_id, Stream) noexcept {
    if (slot_id < 0 || slot_id >= slot_count_) return;
    MtpSlotView& v = slots_[static_cast<std::size_t>(slot_id)];
    v.window.reset();
    v.pending_h_pos = -1;
}

void MtpSlotPool::zero_slot_kv(int32_t slot_id, Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_) return;
    const MtpSlotView& v = slots_[static_cast<std::size_t>(slot_id)];
    const MtpPlaneBytes& pl = (slot_id == 0) ? spec_.slot0_planes : spec_.extra_planes;
    auto s = static_cast<cudaStream_t>(stream);
    if (v.kv_k != nullptr && pl.k_bytes > 0) CUDA_CHECK(cudaMemsetAsync(v.kv_k, 0, pl.k_bytes, s));
    if (v.kv_v != nullptr && pl.v_bytes > 0) CUDA_CHECK(cudaMemsetAsync(v.kv_v, 0, pl.v_bytes, s));
    if (v.kv_aux != nullptr && pl.aux_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(v.kv_aux, 0, pl.aux_bytes, s));
    }
    if (v.extra_plane != nullptr && pl.extra_plane_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(v.extra_plane, 0, pl.extra_plane_bytes, s));
    }
}

void MtpSlotPool::retain_slot_prefix(int32_t slot_id, int prefix_tokens,
                                     const uint16_t* last_h_bf16_dev, Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (prefix_tokens <= 0) {
        reset_slot(slot_id, stream);
        return;
    }
    MtpSlotView& v = slots_[static_cast<std::size_t>(slot_id)];
    const int last_pos = prefix_tokens - 1;
    if (!v.window.contains(last_pos)) {
        if (prefix_tokens <= v.window.max_ctx) {
            v.window.reset();
        } else {
            v.window.reanchor_at(last_pos);
        }
    }
    if (last_h_bf16_dev != nullptr && v.pending_h_bf16 != nullptr && spec_.pending_h_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(v.pending_h_bf16, last_h_bf16_dev, spec_.pending_h_bytes,
                                   cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
        v.pending_h_pos = last_pos;
    } else {
        v.pending_h_pos = -1;
    }
}

void MtpSlotPool::append_slot0_checkpoint_spans(std::vector<ConstDeviceSpan>& out) const {
    if (!initialized_) return;
    const MtpSlotView& s0 = slots_[0];
    const MtpPlaneBytes& pl = spec_.slot0_planes;
    if (s0.kv_k != nullptr && pl.k_bytes > 0) out.push_back(ConstDeviceSpan{s0.kv_k, pl.k_bytes, 0, 1});
    if (s0.kv_v != nullptr && pl.v_bytes > 0) out.push_back(ConstDeviceSpan{s0.kv_v, pl.v_bytes, 0, 1});
    if (s0.kv_aux != nullptr && pl.aux_bytes > 0) {
        out.push_back(ConstDeviceSpan{s0.kv_aux, pl.aux_bytes, 0, 1});
    }
    if (s0.extra_plane != nullptr && pl.extra_plane_bytes > 0) {
        out.push_back(ConstDeviceSpan{s0.extra_plane, pl.extra_plane_bytes, 0, 1});
    }
}

std::vector<DeviceSpan> MtpSlotPool::to_write_spans(std::span<const ConstDeviceSpan> rd) {
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& sp : rd) {
        out.push_back(
            DeviceSpan{const_cast<void*>(sp.ptr), sp.row_bytes, sp.stride_bytes, sp.rows});
    }
    return out;
}

MtpBatchStaging::MtpBatchStaging(MtpBatchStaging&& other) noexcept
    : dev_arena_(std::move(other.dev_arena_)),
      dev_params_(std::exchange(other.dev_params_, nullptr)),
      dev_step_tokens_(std::exchange(other.dev_step_tokens_, nullptr)),
      params_pinned_(std::move(other.params_pinned_)),
      h2d_done_(std::move(other.h2d_done_)),
      draft_done_(std::move(other.draft_done_)),
      h2d_in_flight_(std::exchange(other.h2d_in_flight_, false)),
      draft_in_flight_(std::exchange(other.draft_in_flight_, false)),
      pending_slots_(std::exchange(other.pending_slots_, 0)),
      request_indices_(other.request_indices_),
      max_draft_tokens_(other.max_draft_tokens_) {}

MtpBatchStaging& MtpBatchStaging::operator=(MtpBatchStaging&& other) noexcept {
    if (this == &other) return *this;
    drain_teardown();
    dev_arena_ = std::move(other.dev_arena_);
    dev_params_ = std::exchange(other.dev_params_, nullptr);
    dev_step_tokens_ = std::exchange(other.dev_step_tokens_, nullptr);
    params_pinned_ = std::move(other.params_pinned_);
    h2d_done_ = std::move(other.h2d_done_);
    draft_done_ = std::move(other.draft_done_);
    h2d_in_flight_ = std::exchange(other.h2d_in_flight_, false);
    draft_in_flight_ = std::exchange(other.draft_in_flight_, false);
    pending_slots_ = std::exchange(other.pending_slots_, 0);
    request_indices_ = other.request_indices_;
    max_draft_tokens_ = other.max_draft_tokens_;
    return *this;
}

void MtpBatchStaging::init(Stream stream) {
    if (dev_params_ != nullptr) return;
    h2d_done_ = cuda::Event::create();
    draft_done_ = cuda::Event::create();

    Bump b = Bump::measure();
    const std::size_t o_params = aligned_offset(b, sizeof(MtpBatchParams));
    const std::size_t o_step_toks =
        aligned_offset(b, static_cast<std::size_t>(k_max_batch_slots) * sizeof(int32_t));
    dev_arena_.resize(b.used_bytes(k_align_bytes));
    CUDA_CHECK(
        cudaMemsetAsync(dev_arena_.data(), 0, dev_arena_.capacity_bytes(),
                        static_cast<cudaStream_t>(stream)));
    dev_params_ = reinterpret_cast<MtpBatchParams*>(dev_arena_.at(o_params));
    dev_step_tokens_ = reinterpret_cast<int32_t*>(dev_arena_.at(o_step_toks));

    auto bpinned = cuda::try_pin(sizeof(MtpBatchParams));
    if (!bpinned) {
        perf::state().note("unpinned_host", "MtpBatchStaging: params fell back to pageable");
    }
    params_pinned_ =
        bpinned ? std::move(*bpinned) : cuda::PinnedHost::unpinned(sizeof(MtpBatchParams));
    std::memset(params_pinned_.data(), 0, sizeof(MtpBatchParams));
}

void MtpBatchStaging::drain_in_flight() {
    if (h2d_in_flight_) {
        if (h2d_done_) cuda::sync_stage(h2d_done_);
        h2d_in_flight_ = false;
    }
    if (draft_in_flight_) {
        if (draft_done_) cuda::sync_download(draft_done_);
        draft_in_flight_ = false;
    }
    pending_slots_ = 0;
}

void MtpBatchStaging::drain_teardown() noexcept {
    if (h2d_in_flight_) {
        if (h2d_done_) cuda::drain_teardown(h2d_done_);
        h2d_in_flight_ = false;
    }
    if (draft_in_flight_) {
        if (draft_done_) cuda::drain_teardown(draft_done_);
        draft_in_flight_ = false;
    }
    pending_slots_ = 0;
}

MtpBatchStaging::ObservePlan MtpBatchStaging::analyze_observe_slots(
    std::span<const draft::ObserveSlot> slots, std::span<const int32_t> accepted_token_ids,
    const MtpSlotPool& pool, int tap_row_stride_elems, int row_elems,
    bool extra_can_batch) const noexcept {
    ObservePlan out{};
    if (!pool.initialized() || slots.empty()) return out;
    const int n_slots = pool.slot_count();
    bool can_batch = extra_can_batch && (tap_row_stride_elems == row_elems) &&
                     (pool.kv_k_slab() != nullptr) && (pool.block_tables_dev() != nullptr);
    for (const auto& sl : slots) {
        if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(sl.offset_rows);
        const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        ++out.valid_slots;
        const int keep_acc = sl.accepted_tokens - 1;
        out.total_rows += keep_acc;
        const MtpSlotView& st = pool.slot(sl.slot_id);
        const int cell0 = sl.start_pos - 1;
        if (cell0 < 0 || (keep_acc > 0 && st.window.remaining_from(cell0) < keep_acc)) {
            can_batch = false;
        }
    }
    out.can_batch = can_batch && (out.valid_slots >= 2) &&
                    (out.total_rows <= k_mtp_max_batch_observe_rows) &&
                    (out.valid_slots <= k_max_batch_slots);
    return out;
}

int MtpBatchStaging::collect_warm_buckets(std::span<const int> slot_counts,
                                          std::span<const int> base_buckets, int pool_slots,
                                          std::span<int> out_buckets) noexcept {
    int count = 0;
    auto push_bucket = [&](int raw_slots) {
        const int b = bucket_mtp_batch_slots(std::min(raw_slots, k_max_batch_slots));
        if (b <= 1 || b > pool_slots) return;
        for (int i = 0; i < count; ++i) {
            if (out_buckets[static_cast<std::size_t>(i)] == b) return;
        }
        if (count < static_cast<int>(out_buckets.size())) {
            out_buckets[static_cast<std::size_t>(count++)] = b;
        }
    };
    for (int base_b : base_buckets) {
        if (base_b <= pool_slots) push_bucket(base_b);
    }
    for (int s : slot_counts) {
        if (s > 1 && s <= pool_slots) push_bucket(s);
    }
    return count;
}

bool MtpBatchStaging::has_warm_vram_headroom(std::size_t vram_floor_bytes,
                                             const char* clamped_reason) noexcept {
    constexpr std::size_t k_graph_warm_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor_bytes = std::max(vram_floor_bytes, k_graph_warm_min_free_bytes);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (free_bytes < stop_floor_bytes) {
        perf::state().note("graph_warm_clamped", clamped_reason);
        return false;
    }
    return true;
}

void MtpBatchStaging::stage_warm_inputs_and_upload(int exec_slots, int steps, Stream stream) {
    drain_in_flight();
    MtpBatchDeviceInputs& hin = host_params()->in;
    hin = {};
    hin.active_slots = exec_slots;
    hin.exec_slots = exec_slots;
    hin.steps = steps;
    for (int b = 0; b < exec_slots; ++b) {
        hin.anchor_tokens[b] = 0;
        hin.pending_h_slots[b] = b;
        hin.slot_rope_pos_offset[b] = 0;
        hin.top_k[b] = 0;
        hin.temperature[b] = 0.0f;
        hin.top_p[b] = 1.0f;
        hin.seed[b] = 0;
        for (int j = 0; j < steps; ++j) {
            hin.step_slots[j][b] = kernels::SlotInput{
                .slot_id = b, .seq_tokens = j, .draft_tokens = 0, .offset_rows = b};
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(&dev_params_->in, &hin, sizeof(MtpBatchDeviceInputs),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpBatchStaging::clear_device_params(Stream stream) {
    CUDA_CHECK(cudaMemsetAsync(dev_params_, 0, sizeof(MtpBatchParams),
                               static_cast<cudaStream_t>(stream)));
    cuda::sync_setup(stream);
}

int MtpBatchStaging::stage_propose_inputs(std::span<const draft::ProposeSlot> slots,
                                          const FilteredBatch& batch, const MtpSlotPool& pool,
                                          std::span<const int64_t> rope_pos_deltas,
                                          int32_t sanitize_placeholder_id, Stream stream) {
    MtpBatchDeviceInputs& hin = host_params()->in;
    hin = {};
    hin.active_slots = batch.active_count;
    hin.exec_slots = batch.exec_slots;
    hin.steps = batch.max_effective_steps;

    int max_end_cell = 0;
    for (int bi = 0; bi < batch.active_count; ++bi) {
        const int req_idx = batch.request_indices[static_cast<std::size_t>(bi)];
        const draft::ProposeSlot& req = slots[static_cast<std::size_t>(req_idx)];
        const int abs_pos0 = req.token_pos - 1;
        const MtpSlotView& st = pool.slot(req.slot_id);
        const int steps_i = batch.effective_steps[static_cast<std::size_t>(bi)];

        hin.anchor_tokens[bi] = maybe_sanitize(req.anchor_token_id, sanitize_placeholder_id);
        hin.pending_h_slots[bi] = req.slot_id;
        hin.slot_rope_pos_offset[req.slot_id] =
            static_cast<int64_t>(st.window.pos_base) + slot_rope_delta(rope_pos_deltas, req.slot_id);
        hin.top_k[bi] = req.top_k;
        hin.temperature[bi] = req.temperature;
        hin.top_p[bi] = req.top_p;
        hin.seed[bi] = req.rng_seed + req.rng_counter;
        for (int j = 0; j < batch.max_effective_steps; ++j) {
            if (j < steps_i) {
                const int cell = st.window.cell_of(abs_pos0 + j);
                max_end_cell = std::max(max_end_cell, cell + 1);
                hin.step_slots[j][bi] = kernels::SlotInput{
                    .slot_id = req.slot_id,
                    .seq_tokens = cell,
                    .draft_tokens = 0,
                    .offset_rows = bi};
            } else {
                hin.step_slots[j][bi] = kernels::SlotInput{
                    .slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = -1};
            }
        }
    }
    for (int bi = batch.active_count; bi < batch.exec_slots; ++bi) {
        hin.anchor_tokens[bi] = 0;
        hin.pending_h_slots[bi] = -1;
        hin.top_k[bi] = 0;
        hin.temperature[bi] = 0.0f;
        hin.top_p[bi] = 1.0f;
        hin.seed[bi] = 0;
        for (int j = 0; j < batch.max_effective_steps; ++j) {
            hin.step_slots[j][bi] = kernels::SlotInput{
                .slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = -1};
        }
    }

    upload_inputs(stream);
    return max_end_cell;
}

int MtpBatchStaging::stage_observe_batch(std::span<const draft::ObserveSlot> slots,
                                         std::span<const int32_t> accepted_token_ids,
                                         const uint16_t* taps_bf16_dev, int row_elems,
                                         MtpSlotPool& pool,
                                         std::span<const int64_t> rope_pos_deltas,
                                         int32_t sanitize_placeholder_id, void* h_in_bf16_dev,
                                         int32_t* host_toks_out, Stream stream,
                                         bool* out_touched_slot0) {
    const int n_slots = pool.slot_count();
    auto s = static_cast<cudaStream_t>(stream);
    const std::size_t row_bytes = static_cast<std::size_t>(row_elems) * sizeof(uint16_t);
    auto* h_in_u16 = static_cast<uint16_t*>(h_in_bf16_dev);
    const bool has_kv_rows = (h_in_u16 != nullptr && host_toks_out != nullptr);
    if (out_touched_slot0 != nullptr) *out_touched_slot0 = false;

    MtpBatchDeviceInputs& hin = host_params()->in;
    if (has_kv_rows) {
        std::fill_n(hin.slot_rope_pos_offset, k_mtp_max_neural_slots, int64_t{0});
    }

    int row_cursor = 0;
    int bi = 0;
    for (const auto& sl : slots) {
        if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(sl.offset_rows);
        const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;

        MtpSlotView& st = pool.slot(sl.slot_id);
        const int keep_acc = sl.accepted_tokens - 1;
        const int cell0 = sl.start_pos - 1;
        if (has_kv_rows && keep_acc > 0) {
            hin.step_slots[0][bi] = kernels::SlotInput{
                .slot_id = sl.slot_id,
                .seq_tokens = st.window.cell_of(cell0),
                .draft_tokens = keep_acc - 1,
                .offset_rows = row_cursor,
            };
            hin.slot_rope_pos_offset[sl.slot_id] =
                static_cast<int64_t>(st.window.pos_base) +
                slot_rope_delta(rope_pos_deltas, sl.slot_id);
            for (int j = 0; j < keep_acc; ++j) {
                host_toks_out[row_cursor + j] = maybe_sanitize(
                    accepted_token_ids[off + static_cast<std::size_t>(j)], sanitize_placeholder_id);
            }
            CUDA_CHECK(cudaMemcpyAsync(
                h_in_u16 + static_cast<std::size_t>(row_cursor) * static_cast<std::size_t>(row_elems),
                taps_bf16_dev +
                    static_cast<std::size_t>(sl.offset_rows) * static_cast<std::size_t>(row_elems),
                static_cast<std::size_t>(keep_acc) * row_bytes, cudaMemcpyDeviceToDevice, s));
            row_cursor += keep_acc;
            ++bi;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            st.pending_h_bf16,
            taps_bf16_dev + static_cast<std::size_t>(sl.offset_rows + keep_acc) *
                                static_cast<std::size_t>(row_elems),
            row_bytes, cudaMemcpyDeviceToDevice, s));
        st.pending_h_pos = cell0 + keep_acc;
        if (sl.slot_id == 0 && out_touched_slot0 != nullptr) *out_touched_slot0 = true;
    }

    if (has_kv_rows && bi > 0) {
        upload_inputs(stream);
    }
    return bi;
}

void MtpBatchStaging::gather_slot_hidden(const MtpSlotPool& pool, int exec_slots, int row_elems,
                                         void* first_h_bf16_dev, Stream stream) const {
    hybrid_ops::mtp_gather_slot_hc(
        reinterpret_cast<const __nv_bfloat16*>(pool.pending_h_table_dev()),
        dev_params_->in.pending_h_slots, exec_slots, row_elems,
        static_cast<__nv_bfloat16*>(first_h_bf16_dev), static_cast<cudaStream_t>(stream));
}

const int32_t* MtpBatchStaging::prepare_step_tokens(int exec_slots, int step_idx,
                                                    Stream stream) const {
    if (step_idx == 0) return dev_params_->in.anchor_tokens;
    hybrid_ops::mtp_gather_step_tokens(dev_params_->out.draft_tokens, exec_slots, k_max_steps,
                                       step_idx - 1, dev_step_tokens_,
                                       static_cast<cudaStream_t>(stream));
    return dev_step_tokens_;
}

void MtpBatchStaging::download_step_tokens(int exec_slots, int step_idx, int32_t* host_stage,
                                           Stream stream) const {
    auto s = static_cast<cudaStream_t>(stream);
    hybrid_ops::mtp_gather_step_tokens(dev_params_->out.draft_tokens, exec_slots, k_max_steps,
                                       step_idx, dev_step_tokens_, s);
    CUDA_CHECK(cudaMemcpyAsync(host_stage, dev_step_tokens_,
                               static_cast<std::size_t>(exec_slots) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
}

MtpBatchStaging::FilteredBatch MtpBatchStaging::filter_slots(
    std::span<const draft::ProposeSlot> slots, const MtpSlotPool& pool,
    int max_steps) const noexcept {
    FilteredBatch out{};
    if (!pool.initialized() || slots.empty() || max_steps <= 0) return out;
    const int capped_steps = std::min(max_steps, k_max_steps);
    const std::size_t scan_n = std::min<std::size_t>(slots.size(), k_max_batch_slots);
    for (std::size_t i = 0; i < scan_n; ++i) {
        const draft::ProposeSlot& req = slots[i];
        if (req.slot_id < 0 || req.slot_id >= pool.slot_count() || req.max_draft_tokens <= 0) {
            continue;
        }
        const int abs_pos0 = req.token_pos - 1;
        const MtpSlotView& st = pool.slot(req.slot_id);
        if (abs_pos0 < 0 || st.pending_h_pos != abs_pos0) continue;
        const int rem = st.window.remaining_from(abs_pos0);
        if (rem <= 0) continue;
        const int steps_i = std::min({req.max_draft_tokens, capped_steps, rem});
        if (steps_i <= 0) continue;
        out.request_indices[static_cast<std::size_t>(out.active_count)] = static_cast<int>(i);
        out.effective_steps[static_cast<std::size_t>(out.active_count)] = steps_i;
        out.max_effective_steps = std::max(out.max_effective_steps, steps_i);
        out.has_stochastic = out.has_stochastic || (req.temperature > 0.0f);
        ++out.active_count;
    }
    if (out.active_count > 0) {
        out.exec_slots = bucket_mtp_batch_slots(out.active_count);
    }
    return out;
}

void MtpBatchStaging::upload_inputs(Stream stream) {
    auto s = static_cast<cudaStream_t>(stream);
    CUDA_CHECK(cudaMemcpyAsync(&dev_params_->in, &host_params()->in, sizeof(MtpBatchDeviceInputs),
                               cudaMemcpyHostToDevice, s));
    h2d_done_.record(s);
    h2d_in_flight_ = true;
}

draft::BatchProposeHandle MtpBatchStaging::launch_d2h_and_build_handle(const FilteredBatch& batch,
                                                                       Stream stream) {
    auto s = static_cast<cudaStream_t>(stream);
    MtpBatchParams* hp = host_params();
    for (int bi = 0; bi < batch.active_count; ++bi) {
        const int req_idx = batch.request_indices[static_cast<std::size_t>(bi)];
        const int steps_i = batch.effective_steps[static_cast<std::size_t>(bi)];
        hp->out.draft_counts[bi] = steps_i;
        request_indices_[static_cast<std::size_t>(bi)] = req_idx;
        max_draft_tokens_[static_cast<std::size_t>(bi)] = steps_i;
    }
    for (int bi = batch.active_count; bi < k_max_batch_slots; ++bi) {
        hp->out.draft_counts[bi] = 0;
    }
    CUDA_CHECK(cudaMemcpyAsync(hp->out.draft_tokens, dev_params_->out.draft_tokens,
                               sizeof(hp->out.draft_tokens), cudaMemcpyDeviceToHost, s));
    draft_done_.record(s);
    draft_in_flight_ = true;
    pending_slots_ = batch.active_count;

    draft::BatchProposeHandle handle{};
    handle.slot_count = batch.active_count;
    handle.max_draft_tokens = batch.max_effective_steps;
    handle.pending = true;
    handle.draft_tokens_dev = dev_params_->out.draft_tokens;
    handle.draft_stride_tokens = k_max_steps;
    handle.request_to_batch_idx.fill(-1);
    handle.draft_counts.fill(0);
    handle.has_slot_draft_counts = true;
    for (int bi = 0; bi < batch.active_count; ++bi) {
        const int req_idx = request_indices_[static_cast<std::size_t>(bi)];
        if (bi < draft::k_max_handle_slots) {
            handle.draft_counts[static_cast<std::size_t>(bi)] =
                static_cast<int8_t>(batch.effective_steps[static_cast<std::size_t>(bi)]);
        }
        if (req_idx >= 0 && req_idx < draft::k_max_handle_slots) {
            handle.request_to_batch_idx[static_cast<std::size_t>(req_idx)] =
                static_cast<int8_t>(bi);
        }
    }
    return handle;
}

void MtpBatchStaging::finish_outputs(const draft::BatchProposeHandle& handle,
                                     std::span<int32_t> out_tokens,
                                     std::span<float> out_confidences,
                                     std::span<int32_t> out_counts, int slot_stride_tokens,
                                     float default_confidence) {
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (!handle.pending || pending_slots_ <= 0 || slot_stride_tokens <= 0) return;

    if (draft_in_flight_) {
        cuda::sync_download(draft_done_);
        draft_in_flight_ = false;
    }
    const MtpBatchDeviceOutputs& host_out = host_params()->out;
    for (int bi = 0; bi < pending_slots_; ++bi) {
        const auto req_idx =
            static_cast<std::size_t>(request_indices_[static_cast<std::size_t>(bi)]);
        if (req_idx >= out_counts.size()) continue;
        const int take = std::clamp(host_out.draft_counts[bi], 0,
                                    std::min(max_draft_tokens_[static_cast<std::size_t>(bi)],
                                             slot_stride_tokens));
        if (take <= 0) continue;
        const std::size_t dst_off = req_idx * static_cast<std::size_t>(slot_stride_tokens);
        const int32_t* src_toks = host_out.draft_tokens + bi * k_max_steps;
        for (int j = 0; j < take; ++j) {
            const std::size_t dst_idx = dst_off + static_cast<std::size_t>(j);
            if (dst_idx < out_tokens.size()) out_tokens[dst_idx] = src_toks[j];
            if (dst_idx < out_confidences.size()) out_confidences[dst_idx] = default_confidence;
        }
        out_counts[req_idx] = take;
    }
    pending_slots_ = 0;
}

void MtpBatchStaging::consume_device_draft(const draft::BatchProposeHandle& handle) noexcept {
    if (!handle.pending) return;
    pending_slots_ = 0;
}

}  // namespace seppia::models
