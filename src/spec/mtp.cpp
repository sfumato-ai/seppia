#include "spec/mtp.h"
#include "spec/plan/verify.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "kernels/control/spec.h"
#include "kernels/dense/dense.h"
#include "kernels/head/topk_lm_head.h"
#include "nn/head.h"
#include "spec/suffix.h"
#include "weights/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace seppia::spec {
namespace {

constexpr std::size_t k_align_bytes = k_mtp_pool_align_bytes;
constexpr std::size_t k_solo_align_bytes = 256;

std::size_t aligned_offset(Bump& bump, std::size_t bytes) noexcept {
    return weights::bump_offset(bump, bytes, k_align_bytes);
}

bool same_plane_bytes(const MtpPlaneBytes& a, const MtpPlaneBytes& b) noexcept {
    return a.k_bytes == b.k_bytes && a.v_bytes == b.v_bytes && a.aux_bytes == b.aux_bytes &&
           a.extra_plane_bytes == b.extra_plane_bytes;
}

int32_t sanitize_if_needed(int32_t tok, int32_t placeholder_id) noexcept {
    return placeholder_id >= 0 ? sanitize_token_id(tok, placeholder_id) : tok;
}

int64_t slot_rope_delta(std::span<const int64_t> rope_pos_deltas, int32_t slot_id) noexcept {
    if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= rope_pos_deltas.size()) return 0;
    return rope_pos_deltas[static_cast<std::size_t>(slot_id)];
}

template <class Fn>
void run_in_spill_window(moe::Spill* spill_moe, Stream stream, Fn&& body) {
    if (spill_moe == nullptr) {
        body();
        return;
    }
    const core::ScopeExit settle([spill_moe]() noexcept {
        try {
            spill_moe->settle_accepted(0);
        } catch (...) {
        }
    });
    moe::SpillWindow win(spill_moe, stream);
    body();
    win.commit(0);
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
    const spec::SlotCaps next_caps =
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

        arena_.resize(b.used_bytes(k_align_bytes), stream);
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

    arena_.resize(b.used_bytes(k_align_bytes), stream);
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
        if (last_h_bf16_dev != v.pending_h_bf16) {
            CUDA_CHECK(cudaMemcpyAsync(v.pending_h_bf16, last_h_bf16_dev, spec_.pending_h_bytes,
                                       cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
        }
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
    dev_arena_.resize(b.used_bytes(k_align_bytes), stream);
    CUDA_CHECK(cudaMemsetAsync(dev_arena_.data(), 0, dev_arena_.capacity_bytes(),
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
    std::span<const spec::ObserveSlot> slots, std::span<const int32_t> accepted_token_ids,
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

void MtpBatchStaging::clear_warm_inputs(MtpSlotPool& pool, int touched_slots, Stream stream) {
    if (!touched_slots) return;
    for (int slot = 0; slot < touched_slots; ++slot) {
        pool.reset_slot(slot, stream);
        pool.zero_slot_kv(slot, stream);
    }
    CUDA_CHECK(cudaMemsetAsync(dev_params_, 0, sizeof(MtpBatchParams),
                               static_cast<cudaStream_t>(stream)));
    cuda::sync_setup(stream);
}

int MtpBatchStaging::stage_propose_inputs(std::span<const spec::ProposeSlot> slots,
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
        const spec::ProposeSlot& req = slots[static_cast<std::size_t>(req_idx)];
        const int abs_pos0 = req.token_pos - 1;
        const MtpSlotView& st = pool.slot(req.slot_id);
        const int steps_i = batch.effective_steps[static_cast<std::size_t>(bi)];

        hin.anchor_tokens[bi] = sanitize_if_needed(req.anchor_token_id, sanitize_placeholder_id);
        hin.pending_h_slots[bi] = req.slot_id;
        hin.slot_rope_pos_offset[req.slot_id] =
            static_cast<int64_t>(st.window.pos_base) + slot_rope_delta(rope_pos_deltas, req.slot_id);
        hin.top_k[bi] = req.top_k;
        hin.temperature[bi] = req.temperature;
        hin.top_p[bi] = req.top_p;
        hin.seed[bi] = req.rng_seed;
        hin.rng_counter[bi] = req.rng_counter;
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
        hin.rng_counter[bi] = 0;
        for (int j = 0; j < batch.max_effective_steps; ++j) {
            hin.step_slots[j][bi] = kernels::SlotInput{
                .slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = -1};
        }
    }

    upload_inputs(stream);
    return max_end_cell;
}

int MtpBatchStaging::stage_observe_batch(std::span<const spec::ObserveSlot> slots,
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
                host_toks_out[row_cursor + j] = sanitize_if_needed(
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
    kernels::control::mtp_gather_slot_hc(
        reinterpret_cast<const __nv_bfloat16*>(pool.pending_h_table_dev()),
        dev_params_->in.pending_h_slots, exec_slots, row_elems,
        static_cast<__nv_bfloat16*>(first_h_bf16_dev), static_cast<cudaStream_t>(stream));
}

const int32_t* MtpBatchStaging::prepare_step_tokens(int exec_slots, int step_idx,
                                                    Stream stream) const {
    if (step_idx == 0) return dev_params_->in.anchor_tokens;
    kernels::control::mtp_gather_step_tokens(dev_params_->out.draft_tokens, exec_slots, k_max_steps,
                                             step_idx - 1, dev_step_tokens_,
                                             static_cast<cudaStream_t>(stream));
    return dev_step_tokens_;
}

void MtpBatchStaging::download_step_tokens(int exec_slots, int step_idx, int32_t* host_stage,
                                           Stream stream) const {
    auto s = static_cast<cudaStream_t>(stream);
    kernels::control::mtp_gather_step_tokens(dev_params_->out.draft_tokens, exec_slots, k_max_steps,
                                             step_idx, dev_step_tokens_, s);
    CUDA_CHECK(cudaMemcpyAsync(host_stage, dev_step_tokens_,
                               static_cast<std::size_t>(exec_slots) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
}

MtpBatchStaging::FilteredBatch MtpBatchStaging::filter_slots(
    std::span<const spec::ProposeSlot> slots, const MtpSlotPool& pool,
    int max_steps) const noexcept {
    FilteredBatch out{};
    if (!pool.initialized() || slots.empty() || max_steps <= 0) return out;
    static_assert(k_mtp_max_neural_slots <= 64);
    const int capped_steps = std::min(max_steps, k_max_steps);
    const std::size_t scan_n = std::min<std::size_t>(slots.size(), k_max_batch_slots);
    uint64_t seen_slots = 0;
    for (std::size_t i = 0; i < scan_n; ++i) {
        const spec::ProposeSlot& req = slots[i];
        if (req.slot_id < 0 || req.slot_id >= pool.slot_count() || req.max_draft_tokens <= 0) {
            continue;
        }
        const uint64_t slot_bit = uint64_t{1} << static_cast<unsigned>(req.slot_id);
        if ((seen_slots & slot_bit) != 0) continue;
        const int abs_pos0 = req.token_pos - 1;
        const MtpSlotView& st = pool.slot(req.slot_id);
        if (abs_pos0 < 0 || st.pending_h_pos != abs_pos0) continue;
        const int rem = st.window.remaining_from(abs_pos0);
        if (rem <= 0) continue;
        const int steps_i = std::min({req.max_draft_tokens, capped_steps, rem});
        if (steps_i <= 0) continue;
        seen_slots |= slot_bit;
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

spec::BatchProposeHandle MtpBatchStaging::launch_d2h_and_build_handle(const FilteredBatch& batch,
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

    spec::BatchProposeHandle handle{};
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
        if (bi < spec::k_max_handle_slots) {
            handle.draft_counts[static_cast<std::size_t>(bi)] =
                static_cast<int8_t>(batch.effective_steps[static_cast<std::size_t>(bi)]);
        }
        if (req_idx >= 0 && req_idx < spec::k_max_handle_slots) {
            handle.request_to_batch_idx[static_cast<std::size_t>(req_idx)] =
                static_cast<int8_t>(bi);
        }
    }
    return handle;
}

void MtpBatchStaging::finish_outputs(const spec::BatchProposeHandle& handle,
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

void MtpBatchStaging::consume_device_draft(const spec::BatchProposeHandle& handle) noexcept {
    if (!handle.pending) return;
    pending_slots_ = 0;
}

MtpDrafter::MtpDrafter(std::unique_ptr<MtpBackend> backend, int max_ctx_tokens, Stream stream)
    : backend_(std::move(backend)),
      max_ctx_tokens_(std::max(16, max_ctx_tokens)),
      init_stream_(stream) {
    SEPPIA_CHECK(backend_ != nullptr, "spec::MtpDrafter: null MtpBackend");
    backend_->bind_drafter(this);
    const MtpConfig& c = cfg();
    SEPPIA_CHECK(c.hidden_row_elems > 0, "spec::MtpDrafter: hidden_row_elems must be > 0");
    ckpt_row_bytes_ = static_cast<std::size_t>(c.hidden_row_elems) * sizeof(uint16_t);

    Bump db = Bump::measure();
    const std::size_t off_stage = weights::bump_offset(db, sizeof(MtpSoloStage), k_solo_align_bytes);
    const std::size_t off_tok = weights::bump_offset(
        db, static_cast<std::size_t>(k_mtp_max_batch_observe_rows) * sizeof(int32_t),
        k_solo_align_bytes);
    const std::size_t off_step_out = weights::bump_offset(db, sizeof(MtpStepOut), k_solo_align_bytes);
    const std::size_t off_ckpt = weights::bump_offset(db, ckpt_row_bytes_, k_solo_align_bytes);
    const std::size_t dev_bytes = db.used_bytes(k_solo_align_bytes);
    solo_dev_arena_.resize(dev_bytes, stream);

    std::byte* const dbase = static_cast<std::byte*>(solo_dev_arena_.data());
    dev_solo_stage_ = reinterpret_cast<MtpSoloStage*>(dbase + off_stage);
    dev_tok_in_ = reinterpret_cast<int32_t*>(dbase + off_tok);
    dev_step_out_ = reinterpret_cast<MtpStepOut*>(dbase + off_step_out);
    dev_ckpt_h_ = reinterpret_cast<uint16_t*>(dbase + off_ckpt);
    CUDA_CHECK(cudaMemsetAsync(dev_step_out_, 0, sizeof(MtpStepOut),
                               static_cast<cudaStream_t>(stream)));

    Bump hb = Bump::measure();
    const std::size_t hoff_stage = weights::bump_offset(hb, sizeof(MtpSoloStage), k_solo_align_bytes);
    const std::size_t hoff_tok = weights::bump_offset(
        hb, static_cast<std::size_t>(k_mtp_max_batch_observe_rows) * sizeof(int32_t),
        k_solo_align_bytes);
    const std::size_t hoff_step = weights::bump_offset(hb, sizeof(int32_t), k_solo_align_bytes);
    const std::size_t hoff_step_out =
        weights::bump_offset(hb, sizeof(MtpStepOut), k_solo_align_bytes);
    const std::size_t host_bytes = hb.used_bytes(k_solo_align_bytes);

    auto pin = cuda::try_pin(host_bytes, os::host_pin_headroom_bytes(), nullptr, "unpinned_host");
    if (!pin.has_value()) {
        perf::state().note("unpinned_host",
                           "spec::MtpDrafter solo staging fell back to pageable memory");
    }
    solo_host_pinned_ =
        pin.has_value() ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
    std::memset(solo_host_pinned_.data(), 0, host_bytes);
    std::byte* const hbase = solo_host_pinned_.data();
    host_solo_stage_ = reinterpret_cast<MtpSoloStage*>(hbase + hoff_stage);
    host_tok_stage_ = reinterpret_cast<int32_t*>(hbase + hoff_tok);
    host_step_tok_ = reinterpret_cast<int32_t*>(hbase + hoff_step);
    host_step_out_ = reinterpret_cast<MtpStepOut*>(hbase + hoff_step_out);
    tok_stage_done_ = cuda::Event::create();

    batch_staging_.init(stream);
    init_pool(max_ctx_tokens_, 1, stream);
}

MtpDrafter::~MtpDrafter() noexcept {
    if (tok_stage_in_flight_ && tok_stage_done_) cuda::drain_teardown(tok_stage_done_);
    tok_stage_in_flight_ = false;
    batch_staging_.drain_teardown();
    draft_graphs_.clear(init_stream_);
}

nn::Ctx MtpDrafter::scratch_ctx(Stream s) const noexcept {
    const MtpBuffers& b = buf();
    return nn::Ctx::over(b.scratch_base, b.scratch_bytes, s, {},
                         {b.q8_workspace, b.q8_workspace_bytes});
}

int MtpDrafter::max_tokens_impl() const noexcept {
    return std::clamp(cfg().max_steps, 1, k_mtp_staging_max_steps);
}

spec::Caps MtpDrafter::caps() const noexcept {
    const MtpConfig& c = cfg();
    const int mt = max_tokens_impl();
    return spec::Caps{
        .kind = spec::Kind::mtp,
        .name = c.display_name.empty() ? std::string_view("MTP drafter") : c.display_name,
        .tap_layers = c.requested_tap_layers,
        .last_tap_layer = -1,
        .max_tokens = mt,
        .max_verify_nodes = mt + 1,
        .bg_ctx_proj_max_rows = 0,
        .placeholder_token_id = c.sanitize_placeholder_id >= 0 ? c.sanitize_placeholder_id : 0,
        .vocab_size = c.vocab_size,
        .fingerprint_hash = c.fingerprint_hash,
        .workspace_bytes = slot_pool_.pool_bytes() + batch_staging_.workspace_bytes() +
                           solo_dev_arena_.capacity_bytes() + buf().extra_workspace_bytes,
        .has_taps = c.has_taps,
        .supports_tree = false,
        .supports_cascade = false,
        .supports_device_overlap = false,
        .supports_graft_suffix = false,
        .suffix_by_default = c.suffix_by_default,
        .allow_stochastic_suffix = c.allow_stochastic_suffix,
        .supports_calibrated_chain = c.enable_calibrated_chain && !c.max_tokens_explicit,
        .min_stochastic_suffix_len = c.min_stochastic_suffix_len,
        .suffix_max_tokens = c.suffix_max_tokens,
    };
}

spec::Proposal MtpDrafter::proposal_buffers() const noexcept {
    return make_greedy_proposal(buf().dev_draft_tokens, max_tokens_impl());
}

int32_t MtpDrafter::maybe_sanitize(int32_t tok, const MtpConfig& c) const noexcept {
    return c.sanitize_placeholder_id >= 0 ? sanitize_token_id(tok, c.sanitize_placeholder_id) : tok;
}

int64_t MtpDrafter::rope_delta_for(int32_t slot_id) const noexcept {
    const auto deltas = buf().slot_rope_deltas;
    if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= deltas.size()) return 0;
    return deltas[static_cast<std::size_t>(slot_id)];
}

void MtpDrafter::wait_tok_stage() {
    if (tok_stage_in_flight_ && tok_stage_done_) {
        cuda::sync_stage(tok_stage_done_);
        tok_stage_in_flight_ = false;
    }
}

void MtpDrafter::init_pool(int ctx_tokens, int target_slots, Stream stream) {
    batch_staging_.drain_in_flight();
    draft_graphs_.clear(stream);
    const std::size_t live_usable = cuda::available_vram_above_floor(-1, buf().vram_floor_bytes);
    const std::size_t usable =
        live_usable + (slot_pool_.initialized() ? slot_pool_.pool_bytes() : std::size_t{0});
    const int eff_slots = std::clamp(target_slots, 1, k_mtp_max_neural_slots);
    const MtpSlotPoolSpec spec =
        backend_->plan_pool(std::max(16, ctx_tokens), usable, eff_slots);
    slot_pool_.init(spec, eff_slots, usable, stream);
    max_ctx_tokens_ = spec.slot0_ctx_tokens;
    backend_->bind_pool(slot_pool_);
}

spec::SlotCaps MtpDrafter::slot_caps() const noexcept {
    if (slots_initialized_ && slot_pool_.initialized()) return slot_pool_.slot_caps();
    const std::size_t usable =
        cuda::available_vram_above_floor(-1, buf().vram_floor_bytes) +
        (slot_pool_.initialized() ? slot_pool_.pool_bytes() : std::size_t{0});
    int planned = 1;
    return plan_mtp_slot_caps(
        backend_->plan_pool(std::max(16, max_ctx_tokens_), usable, k_mtp_max_neural_slots),
        k_mtp_max_neural_slots, usable, planned);
}

void MtpDrafter::init_slots(int neural_slots, Stream stream) {
    const int target = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    slots_initialized_ = true;
    init_pool(max_ctx_tokens_, target, stream);
    has_checkpoint_ = false;
}

void MtpDrafter::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                            std::size_t vram_floor_bytes) {
    (void)verify_row_cap;
    const MtpConfig& c = cfg();
    if (!c.graphs_enabled || c.embed_on_host || slot_counts.empty()) return;
    if (!slot_pool_.initialized()) {
        init_slots(std::max(1, slot_pool_.slot_count()), stream);
    }

    constexpr std::array<int, 3> k_base_buckets{2, 4, 8};
    const int steps = max_tokens_impl();
    std::array<MtpGraphPlan, k_mtp_max_warm_graph_plans> raw_plans{};
    const std::size_t raw_count =
        std::min(backend_->plan_warm_graphs(steps, false, raw_plans), raw_plans.size());
    std::array<MtpGraphPlan, k_mtp_max_warm_graph_plans> plans{};
    const std::size_t plan_count = dedup_mtp_warm_plans(
        std::span<const MtpGraphPlan>(raw_plans.data(), raw_count), steps, false, plans);
    if (plan_count == 0) return;
    const auto warm_body = [&] {
        for (std::size_t pi = 0; pi < plan_count; ++pi) {
            const MtpGraphPlan& gp = plans[pi];
            batch_staging_.warm_batch_graphs(
                draft_graphs_, slot_counts, k_base_buckets, slot_pool_, steps, vram_floor_bytes,
                stream,
                [&](int exec_slots) {
                    return make_mtp_batch_graph_key(steps, exec_slots, false, gp);
                },
                [&](int exec_slots) {
                    nn::Ctx ctx = scratch_ctx(stream);
                    emit_batch_propose(ctx, exec_slots, steps, gp.draft_vocab, false, gp.flags);
                });
        }
    };
    run_in_spill_window(buf().spill_moe, stream, warm_body);
}

void MtpDrafter::reset(Stream stream) {
    batch_staging_.drain_in_flight();
    wait_tok_stage();
    has_checkpoint_ = false;
    ckpt_h_pos_ = -1;
    ckpt_pos_base_ = 0;
    ckpt_ctx_meta_.clear();
    if (slot_pool_.initialized()) {
        slot_pool_.reset_slot(0, stream);
        if (cfg().zero_kv_on_reset) slot_pool_.zero_slot_kv(0, stream);
    }
    backend_->on_reset(stream);
}

void MtpDrafter::clear_caches() {
    batch_staging_.drain_in_flight();
    draft_graphs_.clear(init_stream_);
    backend_->on_clear_caches();
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count()) return;
    batch_staging_.drain_in_flight();
    if (slot_id == 0) {
        reset(stream);
        return;
    }
    slot_pool_.reset_slot(slot_id, stream);
    if (cfg().zero_kv_on_reset) slot_pool_.zero_slot_kv(slot_id, stream);
}

void MtpDrafter::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count()) return;
    batch_staging_.drain_in_flight();
    if (slot_id == 0 && prefix_tokens <= 0) {
        reset(stream);
        return;
    }
    const uint16_t* prev_h = nullptr;
    const MtpBuffers& b = buf();
    if (prefix_tokens > 0 && b.prev_chunk_last_h != nullptr &&
        static_cast<std::size_t>(slot_id) < b.prev_chunk_last_pos.size() &&
        b.prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] == prefix_tokens - 1) {
        prev_h = b.prev_chunk_last_h + static_cast<std::size_t>(slot_id) *
                                           static_cast<std::size_t>(b.cfg.hidden_row_elems);
    }
    if (prev_h == nullptr && prefix_tokens > 0) {
        const auto& sl = slot_pool_.slot(slot_id);
        if (sl.pending_h_pos == prefix_tokens - 1) prev_h = sl.pending_h_bf16;
    }
    slot_pool_.retain_slot_prefix(slot_id, prefix_tokens, prev_h, stream);
}

void MtpDrafter::run_kv_pairs_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                   const uint16_t* h_rows_dev, int abs_pos0, Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || h_rows_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    const MtpConfig& c = cfg();
    MtpSlotView& sv = slot_pool_.slot(slot_id);
    const int chunk_cap = std::clamp(c.kv_chunk_tokens, 1, k_mtp_max_batch_observe_rows);
    const int64_t rope_delta = rope_delta_for(slot_id);
    auto s = static_cast<cudaStream_t>(stream);

    for (int off = 0; off < n; off += chunk_cap) {
        const int cur = std::min(chunk_cap, n - off);
        const int cur_abs = abs_pos0 + off;
        const int cell0 = sv.window.cell_of(cur_abs);
        if (cell0 < 0 || cell0 + cur > sv.window.max_ctx) continue;

        wait_tok_stage();
        for (int i = 0; i < cur; ++i) {
            host_tok_stage_[i] = maybe_sanitize(tokens[static_cast<std::size_t>(off + i)], c);
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                   static_cast<std::size_t>(cur) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        tok_stage_done_.record(stream);
        tok_stage_in_flight_ = true;

        const auto* h_src = reinterpret_cast<const nn::TapScalar*>(
            h_rows_dev +
            static_cast<std::size_t>(off) * static_cast<std::size_t>(c.hidden_row_elems));
        nn::Ctx ctx = scratch_ctx(stream);
        backend_->emit_kv_only(
            ctx, MtpKvArgs{
                     .slot_id = slot_id,
                     .tokens = cur,
                     .bucket_slots = 1,
                     .tok_dev = dev_tok_in_,
                     .host_tokens = std::span<const int32_t>(host_tok_stage_,
                                                             static_cast<std::size_t>(cur)),
                     .h_in = {h_src, cur, c.hidden_row_elems},
                     .cell0 = cell0,
                     .rope_pos0 = static_cast<int>(cur_abs + rope_delta),
                     .pos_dev = nullptr,
                     .slots_dev = nullptr,
                     .rope_off_dev = nullptr,
                 });
    }
}

void MtpDrafter::note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                  const uint16_t* taps_bf16_dev, int start_token_pos,
                                  Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || taps_bf16_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    backend_->observe_tokens(tokens);

    const MtpConfig& c = cfg();
    MtpSlotView& sv = slot_pool_.slot(slot_id);
    const int skip = sv.window.reanchor_for_prompt(start_token_pos, n);
    if (skip == 0 && start_token_pos > 0 && sv.pending_h_pos == start_token_pos - 1 &&
        sv.window.contains(start_token_pos - 1)) {
        const int32_t t0 = tokens[0];
        run_kv_pairs_slot(slot_id, std::span<const int32_t>(&t0, 1), sv.pending_h_bf16,
                          start_token_pos - 1, stream);
    }

    const int pair_start = skip;
    const int pair_count = n - 1 - pair_start;
    if (pair_count > 0) {
        const int abs_pos0 = start_token_pos + pair_start;
        const int take = std::min(pair_count, sv.window.remaining_from(abs_pos0));
        if (take > 0) {
            const uint16_t* const h_src =
                taps_bf16_dev + static_cast<std::size_t>(pair_start) *
                                    static_cast<std::size_t>(c.hidden_row_elems);
            run_kv_pairs_slot(slot_id,
                              tokens.subspan(static_cast<std::size_t>(pair_start + 1),
                                             static_cast<std::size_t>(take)),
                              h_src, abs_pos0, stream);
        }
    }

    const std::size_t row_bytes = static_cast<std::size_t>(c.hidden_row_elems) * sizeof(uint16_t);
    const uint16_t* const last_h =
        taps_bf16_dev +
        static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(c.hidden_row_elems);
    CUDA_CHECK(cudaMemcpyAsync(sv.pending_h_bf16, last_h, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    sv.pending_h_pos = start_token_pos + n - 1;
}

void MtpDrafter::finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                                   const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                   Stream stream) {
    if (verified_taps_bf16_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    const MtpConfig& c = cfg();
    const int keep_acc = static_cast<int>(accepted_tokens.size());
    const int cell0 = first_accepted_pos - 1;
    MtpSlotView& sv = slot_pool_.slot(slot_id);

    if (keep_acc > 0) {
        backend_->observe_tokens(accepted_tokens);
        const int take = std::min(keep_acc, sv.window.remaining_from(cell0));
        if (take > 0) {
            run_kv_pairs_slot(slot_id, accepted_tokens.subspan(0, static_cast<std::size_t>(take)),
                              verified_taps_bf16_dev, cell0, stream);
        }
    }

    const std::size_t row_bytes = static_cast<std::size_t>(c.hidden_row_elems) * sizeof(uint16_t);
    const uint16_t* const last_h =
        verified_taps_bf16_dev +
        static_cast<std::size_t>(keep_acc) * static_cast<std::size_t>(c.hidden_row_elems);
    CUDA_CHECK(cudaMemcpyAsync(sv.pending_h_bf16, last_h, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    sv.pending_h_pos = cell0 + keep_acc;
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    note_prompt_slot(0, tokens, taps_bf16_dev, start_token_pos, stream);
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    finish_round_slot(0, accepted_tokens, verified_taps_bf16_dev, first_accepted_pos, stream);
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count() ||
        tokens.empty()) {
        return;
    }
    if (cfg().has_taps && taps_bf16_dev == nullptr) return;
    note_prompt_slot(slot_id, tokens, taps_bf16_dev, start_token_pos, stream);
}

void MtpDrafter::observe_slots(std::span<const spec::ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
    if (slots.empty() || taps_bf16_dev == nullptr || !slot_pool_.initialized()) return;
    const MtpConfig& c = cfg();
    const int n_slots = slot_pool_.slot_count();
    const auto plan = batch_staging_.analyze_observe_slots(
        slots, accepted_token_ids, slot_pool_, tap_row_stride_elems, c.hidden_row_elems,
        !c.embed_on_host && buf().can_batch_observe);
    if (plan.valid_slots == 0) return;

    if (plan.can_batch) {
        batch_staging_.drain_in_flight();
        for (const auto& sl : slots) {
            if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(sl.offset_rows);
            const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
            if (off + cnt <= accepted_token_ids.size()) {
                backend_->observe_tokens(accepted_token_ids.subspan(off, cnt));
            }
        }
        const auto deltas = buf().slot_rope_deltas;
        if (plan.total_rows == 0) {
            (void)batch_staging_.stage_observe_batch(
                slots, accepted_token_ids, taps_bf16_dev, c.hidden_row_elems, slot_pool_, deltas,
                c.sanitize_placeholder_id, nullptr, nullptr, stream);
            return;
        }
        wait_tok_stage();
        nn::Ctx ctx = scratch_ctx(stream);
        auto sc = ctx.scope();
        auto h_in = ctx.alloc<nn::TapScalar>(plan.total_rows, c.hidden_row_elems);
        const int active_kv_slots = batch_staging_.stage_observe_batch(
            slots, accepted_token_ids, taps_bf16_dev, c.hidden_row_elems, slot_pool_, deltas,
            c.sanitize_placeholder_id, h_in.data, host_tok_stage_, stream);
        CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                   static_cast<std::size_t>(plan.total_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
        tok_stage_done_.record(stream);
        tok_stage_in_flight_ = true;

        backend_->emit_kv_only(
            ctx, MtpKvArgs{
                     .slot_id = 0,
                     .tokens = plan.total_rows,
                     .bucket_slots = active_kv_slots,
                     .tok_dev = dev_tok_in_,
                     .host_tokens = {},
                     .h_in = {h_in.data, plan.total_rows, c.hidden_row_elems},
                     .cell0 = 0,
                     .rope_pos0 = 0,
                     .pos_dev = nullptr,
                     .slots_dev = batch_staging_.device_params()->in.step_slots[0],
                     .rope_off_dev = batch_staging_.device_params()->in.slot_rope_pos_offset,
                 });
        return;
    }

    if (plan.valid_slots >= 2) {
        perf::state().note("mtp_batch_observe_fallback",
                           "spec::MtpDrafter: observe_slots fell back to per-slot KV commit");
    }
    for (const auto& sl : slots) {
        if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(sl.offset_rows);
        const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        const int keep_acc = sl.accepted_tokens - 1;
        const uint16_t* const taps_ptr =
            (tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(sl.offset_rows) * tap_row_stride_elems)
                : nullptr;
        finish_round_slot(sl.slot_id,
                          accepted_token_ids.subspan(off, static_cast<std::size_t>(keep_acc)),
                          taps_ptr, sl.start_pos, stream);
    }
}

void MtpDrafter::emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, int draft_vocab,
                                    bool stochastic, uint64_t graph_flags) {
    const MtpConfig& cfg_val = cfg();
    auto sc = c.scope();
    auto first_h = c.alloc<nn::TapScalar>(exec_slots, cfg_val.hidden_row_elems);
    batch_staging_.gather_slot_hidden(slot_pool_, exec_slots, cfg_val.hidden_row_elems,
                                      first_h.data, c.stream);
    nn::TapScalar* const h_cur = buf().dev_h_cur;
    for (int j = 0; j < steps; ++j) {
        const int32_t* const tok_ptr = batch_staging_.prepare_step_tokens(exec_slots, j, c.stream);
        const nn::Tensor<const nn::TapScalar> h_in =
            (j == 0) ? nn::Tensor<const nn::TapScalar>(first_h)
                     : nn::Tensor<const nn::TapScalar>{h_cur, exec_slots, cfg_val.hidden_row_elems};
        backend_->emit_step(
            c, MtpStepArgs{
                   .exec_slots = exec_slots,
                   .step_idx = j,
                   .tok_dev = tok_ptr,
                   .host_embed_dev = nullptr,
                   .h_in = h_in,
                   .solo_pos_dev = nullptr,
                   .slots_dev = batch_staging_.device_params()->in.step_slots[j],
                   .rope_off_dev = batch_staging_.device_params()->in.slot_rope_pos_offset,
                   .draft_vocab = draft_vocab,
                   .stochastic = stochastic,
                   .graph_flags = graph_flags,
               });
    }
}

spec::BatchProposeHandle MtpDrafter::propose_slots_begin(std::span<const spec::ProposeSlot> slots,
                                                         int verify_row_cap, Stream stream) {
    (void)verify_row_cap;
    batch_staging_.drain_in_flight();
    if (slots.empty() || !slot_pool_.initialized() || slot_pool_.kv_k_slab() == nullptr) {
        return {};
    }

    const MtpConfig& c = cfg();
    if (slots.size() > static_cast<std::size_t>(k_mtp_max_batch_slots)) {
        const std::string msg =
            std::string(c.family_tag.empty() ? "mtp" : c.family_tag) +
            ": propose_slots_begin exceeded " + std::to_string(k_mtp_max_batch_slots) +
            " slots; truncating";
        perf::state().note("mtp_batch_slot_chunk_fallback", msg.c_str());
    }

    const auto batch = batch_staging_.filter_slots(slots, slot_pool_, max_tokens_impl());
    if (batch.active_count == 0 || batch.max_effective_steps <= 0) return {};

    for (int bi = 0; bi < batch.active_count; ++bi) {
        const int req_idx = batch.request_indices[static_cast<std::size_t>(bi)];
        const int32_t tok = slots[static_cast<std::size_t>(req_idx)].anchor_token_id;
        backend_->observe_tokens(std::span<const int32_t>(&tok, 1));
    }
    const int max_end_cell = batch_staging_.stage_propose_inputs(
        slots, batch, slot_pool_, buf().slot_rope_deltas, c.sanitize_placeholder_id, stream);

    const MtpGraphPlan gp =
        backend_->plan_graph(batch.max_effective_steps, batch.has_stochastic, max_end_cell);

    const auto batch_body = [&] {
        if (c.embed_on_host) {
            nn::TapScalar* const emb_stage = buf().dev_embed_stage;
            SEPPIA_CHECK(emb_stage != nullptr,
                         "spec::MtpDrafter: embed_on_host requires dev_embed_stage");
            perf::state().note("mtp_batch_embed_host",
                               "spec::MtpDrafter: embed_on_host using batched host-staged embeddings");
            const MtpBatchDeviceInputs& hin = batch_staging_.host_params()->in;
            std::array<int32_t, k_mtp_max_batch_slots> step_toks{};
            for (int bi = 0; bi < batch.exec_slots; ++bi) {
                step_toks[static_cast<std::size_t>(bi)] = hin.anchor_tokens[bi];
            }

            nn::Ctx ctx = scratch_ctx(stream);
            auto sc = ctx.scope();
            auto first_h = ctx.alloc<nn::TapScalar>(batch.exec_slots, c.hidden_row_elems);
            batch_staging_.gather_slot_hidden(slot_pool_, batch.exec_slots, c.hidden_row_elems,
                                              first_h.data, stream);
            nn::TapScalar* const h_cur = buf().dev_h_cur;
            for (int j = 0; j < batch.max_effective_steps; ++j) {
                backend_->stage_host_embed(
                    ctx,
                    std::span<const int32_t>(step_toks.data(),
                                             static_cast<std::size_t>(batch.exec_slots)),
                    emb_stage);
                const nn::Tensor<const nn::TapScalar> h_in =
                    (j == 0) ? nn::Tensor<const nn::TapScalar>(first_h)
                             : nn::Tensor<const nn::TapScalar>{h_cur, batch.exec_slots,
                                                               c.hidden_row_elems};
                backend_->emit_step(
                    ctx, MtpStepArgs{
                             .exec_slots = batch.exec_slots,
                             .step_idx = j,
                             .tok_dev = nullptr,
                             .host_embed_dev = emb_stage,
                             .h_in = h_in,
                             .solo_pos_dev = nullptr,
                             .slots_dev = batch_staging_.device_params()->in.step_slots[j],
                             .rope_off_dev = batch_staging_.device_params()->in.slot_rope_pos_offset,
                             .draft_vocab = gp.draft_vocab,
                             .stochastic = batch.has_stochastic,
                             .graph_flags = gp.flags,
                         });
                if (j + 1 < batch.max_effective_steps) {
                    wait_tok_stage();
                    batch_staging_.download_step_tokens(batch.exec_slots, j, host_tok_stage_, stream);
                    for (int bi = 0; bi < batch.exec_slots; ++bi) {
                        step_toks[static_cast<std::size_t>(bi)] =
                            maybe_sanitize(host_tok_stage_[bi], c);
                    }
                }
            }
        } else {
            auto run_pass = [&]() {
                nn::Ctx ctx = scratch_ctx(stream);
                emit_batch_propose(ctx, batch.exec_slots, batch.max_effective_steps, gp.draft_vocab,
                                   batch.has_stochastic, gp.flags);
            };
            if (c.graphs_enabled) {
                const MtpGraphKey key = make_mtp_batch_graph_key(
                    batch.max_effective_steps, batch.exec_slots, batch.has_stochastic, gp);
                cuda::replay_or_emit(draft_graphs_, key, stream, perf::state().spec_graph(),
                                     "mtp_batch_graph_fallback",
                                     "spec::MtpDrafter: batch graph capture failed", run_pass);
            } else {
                run_pass();
            }
        }
    };
    run_in_spill_window(buf().spill_moe, stream, batch_body);
    return batch_staging_.launch_d2h_and_build_handle(batch, stream);
}

void MtpDrafter::consume_pending_device_draft(const spec::BatchProposeHandle& handle, Stream) {
    batch_staging_.consume_device_draft(handle);
}

void MtpDrafter::propose_slots_end(const spec::BatchProposeHandle& handle,
                                   std::span<int32_t> out_tokens, std::span<float> out_confs,
                                   std::span<int32_t> out_counts, int slot_stride_tokens, Stream) {
    batch_staging_.finish_outputs(handle, out_tokens, out_confs, out_counts, slot_stride_tokens,
                                  cfg().default_confidence);
}

void MtpDrafter::propose_slots(std::span<const spec::ProposeSlot> slots,
                               std::span<int32_t> out_tokens, std::span<float> out_confs,
                               std::span<int32_t> out_counts, int slot_stride_tokens,
                               Stream stream) {
    const MtpConfig& c = cfg();
    const std::string chunk_msg =
        std::string(c.family_tag.empty() ? "mtp" : c.family_tag) + ": batch slots exceeded " +
        std::to_string(k_mtp_max_batch_slots) + "; chunking";
    MtpBatchStaging::dispatch_propose_slots(
        slots, out_tokens, out_confs, out_counts, slot_stride_tokens, chunk_msg.c_str(),
        [&](std::span<const spec::ProposeSlot> chunk) {
            return propose_slots_begin(chunk, 0, stream);
        },
        [&](const spec::BatchProposeHandle& h, std::span<int32_t> tok, std::span<float> conf,
            std::span<int32_t> cnt) {
            propose_slots_end(h, tok, conf, cnt, slot_stride_tokens, stream);
        });
}

void MtpDrafter::stage_solo_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                   int kv_pos0, int chain_pos0, int steps,
                                   const spec::DraftArgs& args, Stream stream) {
    wait_tok_stage();
    const MtpConfig& c = cfg();
    const MtpSlotView& sv = slot_pool_.slot(0);
    const int64_t delta = rope_delta_for(0);
    host_solo_stage_->anchor_tok = maybe_sanitize(anchor_token, c);
    const int kv_n =
        std::min<int>(static_cast<int>(kv_tokens.size()), k_mtp_max_batch_observe_rows);
    for (int i = 0; i < kv_n; ++i) {
        host_solo_stage_->kv_toks[i] = maybe_sanitize(kv_tokens[static_cast<std::size_t>(i)], c);
    }
    host_solo_stage_->kv_pos[0] = static_cast<int64_t>(sv.window.cell_of(kv_pos0));
    host_solo_stage_->kv_pos[1] = static_cast<int64_t>(kv_pos0) + delta;
    const int eff_steps = std::clamp(steps, 1, k_mtp_staging_max_steps);
    for (int j = 0; j < eff_steps; ++j) {
        host_solo_stage_->step_pos[j * 2] = static_cast<int64_t>(sv.window.cell_of(chain_pos0 + j));
        host_solo_stage_->step_pos[j * 2 + 1] = static_cast<int64_t>(chain_pos0 + j) + delta;
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_solo_stage_, host_solo_stage_, sizeof(MtpSoloStage),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    tok_stage_done_.record(stream);
    tok_stage_in_flight_ = true;
    backend_->stage_solo_sampling(args.temperature, args.seed, args.rng_counter, eff_steps,
                                  args.top_k, args.top_p, stream);
}

void MtpDrafter::emit_chain(nn::Ctx& c, int start_step, int end_step,
                            nn::Tensor<const nn::TapScalar> first_h, int draft_vocab,
                            bool stochastic, uint64_t graph_flags) {
    const MtpBuffers& b = buf();
    int32_t* const draft_toks = b.dev_draft_tokens;
    nn::TapScalar* const h_cur = b.dev_h_cur;
    for (int j = start_step; j < end_step; ++j) {
        const int32_t* const tok_ptr =
            (j == 0) ? &dev_solo_stage_->anchor_tok : (draft_toks + (j - 1));
        const int64_t* const pos_ptr = dev_solo_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const nn::TapScalar> h_in =
            (j == start_step) ? first_h
                              : nn::Tensor<const nn::TapScalar>{h_cur, 1, b.cfg.hidden_row_elems};
        backend_->emit_step(c, MtpStepArgs{
                                   .exec_slots = 1,
                                   .step_idx = j,
                                   .tok_dev = tok_ptr,
                                   .host_embed_dev = nullptr,
                                   .h_in = h_in,
                                   .solo_pos_dev = pos_ptr,
                                   .slots_dev = nullptr,
                                   .rope_off_dev = nullptr,
                                   .draft_vocab = draft_vocab,
                                   .stochastic = stochastic,
                                   .graph_flags = graph_flags,
                               });
    }
}

spec::Proposal MtpDrafter::make_proposal(int count, bool stochastic,
                                         int draft_vocab) const noexcept {
    const MtpBuffers& b = buf();
    spec::Proposal p = make_greedy_proposal(b.dev_draft_tokens, count);
    if (stochastic && count > 0) {
        if (b.dev_sparse_ids != nullptr && b.dev_sparse_probs != nullptr &&
            b.sparse_stride_elems > 0) {
            p.sparse_ids_dev = b.dev_sparse_ids;
            p.sparse_probs_dev = b.dev_sparse_probs;
            p.sparse_stride_elems = b.sparse_stride_elems;
            p.sparse_k_elems =
                std::min(b.sparse_stride_elems, draft_vocab > 0 ? draft_vocab : b.cfg.vocab_size);
        } else if (b.dev_logits != nullptr) {
            p.mode = spec::Mode::distribution;
            p.logits_dev = b.dev_logits;
            p.logits_stride_elems = draft_vocab > 0 ? draft_vocab : b.cfg.vocab_size;
        }
    }
    return p;
}

spec::Proposal MtpDrafter::run_chain(int32_t anchor_token, int abs_pos0,
                                     nn::Tensor<const nn::TapScalar> first_h,
                                     const spec::DraftArgs& args, Stream stream) {
    const MtpConfig& c = cfg();
    const MtpSlotView& sv = slot_pool_.slot(0);
    const int rem = sv.window.remaining_from(abs_pos0);
    if (rem <= 0) return make_proposal(0, false, c.vocab_size);
    const int steps = std::min(max_tokens_impl(), rem);
    if (steps <= 0) return make_proposal(0, false, c.vocab_size);

    const bool stochastic = args.temperature > 0.0f;
    const MtpGraphPlan gp =
        backend_->plan_graph(steps, stochastic, sv.window.cell_of(abs_pos0) + steps);

    stage_solo_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, args, stream);
    const MtpBuffers& b = buf();

    const auto chain_body = [&] {
        if (!c.embed_on_host) {
            nn::Ctx ctx = scratch_ctx(stream);
            emit_chain(ctx, 0, steps, first_h, gp.draft_vocab, stochastic, gp.flags);
            return;
        }

        SEPPIA_CHECK(b.dev_embed_stage != nullptr,
                     "spec::MtpDrafter::run_chain: embed_on_host requires dev_embed_stage");
        int32_t cur_tok = maybe_sanitize(anchor_token, c);
        auto s = static_cast<cudaStream_t>(stream);
        for (int j = 0; j < steps; ++j) {
            nn::Ctx ctx = scratch_ctx(stream);
            backend_->stage_host_embed(ctx, std::span<const int32_t>(&cur_tok, 1),
                                       b.dev_embed_stage);
            const int64_t* const pos_ptr =
                dev_solo_stage_->step_pos + static_cast<std::size_t>(j) * 2;
            const nn::Tensor<const nn::TapScalar> h_in =
                (j == 0) ? first_h
                         : nn::Tensor<const nn::TapScalar>{b.dev_h_cur, 1, c.hidden_row_elems};
            backend_->emit_step(ctx, MtpStepArgs{
                                         .exec_slots = 1,
                                         .step_idx = j,
                                         .tok_dev = nullptr,
                                         .host_embed_dev = b.dev_embed_stage,
                                         .h_in = h_in,
                                         .solo_pos_dev = pos_ptr,
                                         .slots_dev = nullptr,
                                         .rope_off_dev = nullptr,
                                         .draft_vocab = gp.draft_vocab,
                                         .stochastic = stochastic,
                                         .graph_flags = gp.flags,
                                     });
            if (j + 1 < steps && b.dev_draft_tokens != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, b.dev_draft_tokens + j, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(stream);
                cur_tok = maybe_sanitize(*host_step_tok_, c);
            }
        }
    };
    run_in_spill_window(buf().spill_moe, stream, chain_body);
    return make_proposal(steps, stochastic, gp.draft_vocab);
}

bool MtpDrafter::should_run_calibrated_chain(bool stochastic, int steps,
                                             const spec::DraftArgs& args) const noexcept {
    const MtpConfig& c = cfg();
    if (stochastic || c.embed_on_host || !c.enable_calibrated_chain || steps <= 1 ||
        !buf().has_pruned_head || buf().spill_moe != nullptr) {
        return false;
    }
    const bool explicit_min_conf = c.min_confidence_explicit && c.min_confidence > 0.0f;
    const bool calibrated =
        !explicit_min_conf && !c.max_tokens_explicit && static_cast<bool>(args.should_continue);
    return explicit_min_conf || calibrated;
}

spec::Proposal MtpDrafter::run_calibrated_chain(int32_t anchor_token, int abs_pos0,
                                                nn::Tensor<const nn::TapScalar> first_h, int steps,
                                                const spec::DraftArgs& args, Stream stream) {
    const MtpConfig& c = cfg();
    const MtpBuffers& b = buf();
    const MtpSlotView& sv = slot_pool_.slot(0);
    const int64_t delta = rope_delta_for(0);
    const MtpGraphPlan gp =
        backend_->plan_graph(steps, false, sv.window.cell_of(abs_pos0) + steps);
    const bool explicit_min_conf = c.min_confidence_explicit && c.min_confidence > 0.0f;

    auto s = static_cast<cudaStream_t>(stream);
    nn::TapScalar* const h_buf[2] = {
        b.dev_h_cur,
        b.dev_h_cur + static_cast<std::size_t>(c.hidden_row_elems),
    };
    CUDA_CHECK(cudaMemcpyAsync(h_buf[1], first_h.data, ckpt_row_bytes_, cudaMemcpyDeviceToDevice, s));

    int actual_steps = 0;
    int timed_steps = 0;
    double spent_draft_ms = 0.0;
    float cum_p = 1.0f;
    float exp_tokens = 1.0f;
    int32_t cur_tok = anchor_token;
    std::array<int32_t, k_mtp_staging_max_steps> chain_toks{};
    PassStats stats{};

    for (int d = 0; d < steps; ++d) {
        wait_tok_stage();
        host_solo_stage_->anchor_tok = maybe_sanitize(cur_tok, c);
        host_solo_stage_->step_pos[0] = static_cast<int64_t>(sv.window.cell_of(abs_pos0 + d));
        host_solo_stage_->step_pos[1] = static_cast<int64_t>(abs_pos0 + d) + delta;
        CUDA_CHECK(cudaMemcpyAsync(&dev_solo_stage_->anchor_tok, &host_solo_stage_->anchor_tok,
                                   sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dev_solo_stage_->step_pos, host_solo_stage_->step_pos,
                                   2u * sizeof(int64_t), cudaMemcpyHostToDevice, s));

        const int step_slot = (d == 0) ? 0 : (1 + (d & 1));
        const int step_idx = (d == 0) ? 0 : 1;
        nn::TapScalar* const h_in_ptr = h_buf[(d + 1) & 1];
        nn::TapScalar* const h_out_ptr = h_buf[d & 1];
        auto emit_one = [&] {
            nn::Ctx ctx = scratch_ctx(stream);
            backend_->emit_step(
                ctx, MtpStepArgs{
                         .exec_slots = 1,
                         .step_idx = step_idx,
                         .tok_dev = &dev_solo_stage_->anchor_tok,
                         .host_embed_dev = nullptr,
                         .h_in = {h_in_ptr, 1, c.hidden_row_elems},
                         .solo_pos_dev = dev_solo_stage_->step_pos,
                         .slots_dev = nullptr,
                         .rope_off_dev = nullptr,
                         .draft_vocab = gp.draft_vocab,
                         .stochastic = false,
                         .graph_flags = gp.flags,
                         .h_out_dev = h_out_ptr,
                         .solo_tok_out_dev = &dev_step_out_->tok,
                         .solo_prob_out_dev = &dev_step_out_->prob,
                     });
        };

        const std::size_t cache_before = draft_graphs_.entries.size();
        const auto step_t0 = std::chrono::steady_clock::now();
        auto step_body = [&] {
            if (c.graphs_enabled) {
                const MtpGraphKey key{MtpGraphMode::step_calibrated,
                                      step_slot,
                                      1,
                                      gp.draft_vocab,
                                      nullptr,
                                      1,
                                      false,
                                      static_cast<uint16_t>(gp.flags & 0xFFFFu),
                                      gp.extra_bucket};
                cuda::replay_or_emit(draft_graphs_, key, stream, perf::state().spec_graph(),
                                     "mtp_graph_fallback",
                                     "spec::MtpDrafter: calibrated step graph failed", emit_one);
            } else {
                emit_one();
            }
        };
        run_in_spill_window(buf().spill_moe, stream, step_body);
        CUDA_CHECK(cudaMemcpyAsync(host_step_out_, dev_step_out_, sizeof(MtpStepOut),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(stream);
        const auto step_t1 = std::chrono::steady_clock::now();
        const double step_ms =
            std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
        if (draft_graphs_.entries.size() == cache_before && step_ms > 0.0) {
            spent_draft_ms += step_ms;
            ++timed_steps;
        }

        cur_tok = host_step_out_->tok;
        const float p_j = host_step_out_->prob;
        chain_toks[static_cast<std::size_t>(actual_steps)] = cur_tok;
        if (actual_steps < static_cast<int>(stats.step_probs.size())) {
            stats.step_probs[static_cast<std::size_t>(actual_steps)] = p_j;
        }
        ++actual_steps;
        cum_p *= std::clamp(p_j, 0.0f, 1.0f);
        exp_tokens += cum_p;

        stats.pass_idx = actual_steps;
        stats.nodes = actual_steps + 1;
        stats.tail_prob = p_j;
        stats.exp_tokens = exp_tokens;
        stats.draft_ms = static_cast<float>(spent_draft_ms);
        stats.step_prob_count = actual_steps;

        if (explicit_min_conf) {
            if (p_j < c.min_confidence || cum_p < c.min_confidence) break;
        } else if (args.should_continue && actual_steps < steps) {
            if (!args.should_continue(stats)) break;
        }
    }

    stats.draft_ms = (timed_steps > 0) ? static_cast<float>(spent_draft_ms) : 0.0f;
    stats.draft_step_ms =
        (timed_steps > 0) ? static_cast<float>(spent_draft_ms / static_cast<double>(timed_steps))
                          : 0.0f;
    if (actual_steps > 0 && b.dev_draft_tokens != nullptr) {
        const int copy_steps = std::min(actual_steps, k_mtp_staging_max_steps);
        std::copy_n(chain_toks.data(), copy_steps, host_solo_stage_->override_toks);
        CUDA_CHECK(cudaMemcpyAsync(b.dev_draft_tokens, host_solo_stage_->override_toks,
                                   static_cast<std::size_t>(copy_steps) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        tok_stage_done_.record(stream);
        tok_stage_in_flight_ = true;
    }
    spec::Proposal out = make_proposal(actual_steps, false, gp.draft_vocab);
    out.pass_stats = stats;
    return out;
}

spec::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, const spec::DraftArgs& args,
                                   Stream stream) {
    backend_->observe_tokens(std::span<const int32_t>(&anchor_token, 1));
    const MtpConfig& c = cfg();
    const int abs_pos0 = token_pos - 1;
    MtpSlotView& sv = slot_pool_.slot(0);
    if (args.commit_only) {
        commit_pending_kv(anchor_token, abs_pos0, stream);
        return make_proposal(0, false, c.vocab_size);
    }
    if (abs_pos0 < 0 || sv.pending_h_pos != abs_pos0) {
        return make_proposal(0, false, c.vocab_size);
    }
    if (!sv.window.contains(abs_pos0)) sv.window.reanchor_at(abs_pos0);

    const nn::Tensor<const nn::TapScalar> pending_h{
        reinterpret_cast<const nn::TapScalar*>(sv.pending_h_bf16), 1, c.hidden_row_elems};
    const bool stochastic = args.temperature > 0.0f;

    const int steps = std::min(max_tokens_impl(), sv.window.remaining_from(abs_pos0));
    if (steps <= 0) return make_proposal(0, false, c.vocab_size);
    if (should_run_calibrated_chain(stochastic, steps, args)) {
        return run_calibrated_chain(anchor_token, abs_pos0, pending_h, steps, args, stream);
    }

    if (!c.embed_on_host && c.graphs_enabled) {
        const MtpGraphPlan gp =
            backend_->plan_graph(steps, stochastic, sv.window.cell_of(abs_pos0) + steps);
        stage_solo_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, args, stream);
        const MtpGraphKey key{MtpGraphMode::propose_full,
                              0,
                              steps,
                              gp.draft_vocab,
                              nullptr,
                              1,
                              stochastic,
                              static_cast<uint16_t>(gp.flags & 0xFFFFu),
                              gp.extra_bucket};
        const auto propose_body = [&] {
            cuda::replay_or_emit(draft_graphs_, key, stream, perf::state().spec_graph(),
                                 "mtp_graph_fallback",
                                 "spec::MtpDrafter: solo propose graph failed", [&] {
                                     nn::Ctx ctx = scratch_ctx(stream);
                                     emit_chain(ctx, 0, steps, pending_h, gp.draft_vocab,
                                                stochastic, gp.flags);
                                 });
        };
        run_in_spill_window(buf().spill_moe, stream, propose_body);
        return make_proposal(steps, stochastic, gp.draft_vocab);
    }

    return run_chain(anchor_token, abs_pos0, pending_h, args, stream);
}

spec::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                   const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                   const spec::DraftArgs& args, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "spec::MtpDrafter::advance: missing verified tokens or taps");
    backend_->observe_tokens(verified_tokens);
    const MtpConfig& c = cfg();
    const int abs_pos0 = first_verified_pos - 1;
    MtpSlotView& sv = slot_pool_.slot(0);

    if (args.commit_only) {
        const int commit_all = static_cast<int>(verified_tokens.size());
        if (abs_pos0 >= 0 && !sv.window.contains(abs_pos0 + commit_all - 1)) {
            sv.window.reanchor_at(abs_pos0);
        }
        commit_verified_kv(verified_tokens, verified_taps_bf16_dev, abs_pos0, stream);
        return make_proposal(0, false, c.vocab_size);
    }

    const int accepted = static_cast<int>(verified_tokens.size()) - 1;
    const int chain_pos0 = abs_pos0 + accepted;
    int commit_acc = accepted;
    if (chain_pos0 >= 0 && !sv.window.contains(chain_pos0)) {
        sv.window.reanchor_at(chain_pos0);
        commit_acc = 0;
    } else if (commit_acc > 0 && !sv.window.contains(abs_pos0)) {
        commit_acc = 0;
    }

    const auto* const h_rows = reinterpret_cast<const nn::TapScalar*>(verified_taps_bf16_dev);
    const nn::Tensor<const nn::TapScalar> anchor_h{
        h_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(c.hidden_row_elems),
        1, c.hidden_row_elems};
    const bool stochastic = args.temperature > 0.0f;
    const void* const stable_taps = buf().stable_taps_ptr;
    const bool stable_ptr = (stable_taps == nullptr || verified_taps_bf16_dev == stable_taps);

    const int steps = std::min(max_tokens_impl(), sv.window.remaining_from(chain_pos0));
    if (should_run_calibrated_chain(stochastic, steps, args)) {
        if (commit_acc > 0) {
            if (c.graphs_enabled && commit_acc <= c.max_decode_m && stable_ptr) {
                stage_solo_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                                  verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                                  abs_pos0, chain_pos0, 1, spec::DraftArgs{}, stream);
                const MtpGraphKey key{
                    .mode = MtpGraphMode::commit_kv,
                    .accepted = commit_acc,
                    .steps = 0,
                    .draft_vocab = 0,
                    .taps_ptr = h_rows,
                    .exec_slots = 1,
                    .stochastic = false,
                    .flags = 0,
                    .extra_bucket = 0,
                    .anchor_taps_ptr = nullptr,
                };
                auto commit_body = [&] {
                    cuda::replay_or_emit(
                        draft_graphs_, key, stream, perf::state().spec_graph(),
                        "mtp_graph_fallback", "spec::MtpDrafter: solo commit_kv graph failed",
                        [&] {
                            nn::Ctx ctx = scratch_ctx(stream);
                            backend_->emit_kv_only(
                                ctx, MtpKvArgs{
                                         .slot_id = 0,
                                         .tokens = commit_acc,
                                         .bucket_slots = 1,
                                         .tok_dev = dev_solo_stage_->kv_toks,
                                         .host_tokens = {},
                                         .h_in = {h_rows, commit_acc, c.hidden_row_elems},
                                         .cell0 = 0,
                                         .rope_pos0 = 0,
                                         .pos_dev = dev_solo_stage_->kv_pos,
                                         .slots_dev = nullptr,
                                         .rope_off_dev = nullptr,
                                     });
                        });
                };
                run_in_spill_window(buf().spill_moe, stream, commit_body);
            } else {
                const int take = std::min(commit_acc, sv.window.remaining_from(abs_pos0));
                if (take > 0) {
                    run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                                      verified_taps_bf16_dev, abs_pos0, stream);
                }
            }
        }
        return run_calibrated_chain(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0,
                                    anchor_h, steps, args, stream);
    }

    if (!c.embed_on_host && c.graphs_enabled && commit_acc <= c.max_decode_m && stable_ptr) {
        if (steps <= 0) {
            if (commit_acc > 0) {
                commit_verified_kv(verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                                   verified_taps_bf16_dev, abs_pos0, stream);
            }
            return make_proposal(0, false, c.vocab_size);
        }
        const MtpGraphPlan gp =
            backend_->plan_graph(steps, stochastic, sv.window.cell_of(chain_pos0) + steps);
        stage_solo_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                          verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                          commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, args, stream);
        const MtpGraphKey key{
            .mode = MtpGraphMode::advance_full,
            .accepted = commit_acc,
            .steps = steps,
            .draft_vocab = gp.draft_vocab,
            .taps_ptr = h_rows,
            .exec_slots = 1,
            .stochastic = stochastic,
            .flags = static_cast<uint16_t>(gp.flags & 0xFFFFu),
            .extra_bucket = gp.extra_bucket,
            .anchor_taps_ptr = anchor_h.data,
        };
        const auto advance_body = [&] {
            cuda::replay_or_emit(
                draft_graphs_, key, stream, perf::state().spec_graph(), "mtp_graph_fallback",
                "spec::MtpDrafter: solo advance graph failed", [&] {
                    nn::Ctx ctx = scratch_ctx(stream);
                    if (commit_acc > 0) {
                        backend_->emit_kv_only(
                            ctx, MtpKvArgs{
                                     .slot_id = 0,
                                     .tokens = commit_acc,
                                     .bucket_slots = 1,
                                     .tok_dev = dev_solo_stage_->kv_toks,
                                     .host_tokens = {},
                                     .h_in = {h_rows, commit_acc, c.hidden_row_elems},
                                     .cell0 = 0,
                                     .rope_pos0 = 0,
                                     .pos_dev = dev_solo_stage_->kv_pos,
                                     .slots_dev = nullptr,
                                     .rope_off_dev = nullptr,
                                 });
                    }
                    emit_chain(ctx, 0, steps, anchor_h, gp.draft_vocab, stochastic, gp.flags);
                });
        };
        run_in_spill_window(buf().spill_moe, stream, advance_body);
        return make_proposal(steps, stochastic, gp.draft_vocab);
    }

    if (commit_acc > 0) {
        const int take = std::min(commit_acc, sv.window.remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                              verified_taps_bf16_dev, abs_pos0, stream);
        }
    }
    return run_chain(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0, anchor_h,
                     args, stream);
}

void MtpDrafter::commit_pending_kv(int32_t anchor_token, int abs_pos0, Stream stream) {
    MtpSlotView& sv = slot_pool_.slot(0);
    if (abs_pos0 < 0 || sv.pending_h_pos != abs_pos0 || !sv.window.contains(abs_pos0)) return;
    run_in_spill_window(buf().spill_moe, stream, [&] {
        run_kv_pairs_slot(0, std::span<const int32_t>(&anchor_token, 1), sv.pending_h_bf16,
                          abs_pos0, stream);
    });
    sv.pending_h_pos = -1;
}

void MtpDrafter::commit_verified_kv(std::span<const int32_t> verified_tokens,
                                    const uint16_t* verified_taps_bf16_dev, int abs_pos0,
                                    Stream stream) {
    if (verified_tokens.empty() || verified_taps_bf16_dev == nullptr) return;
    MtpSlotView& sv = slot_pool_.slot(0);
    const int take =
        std::min(static_cast<int>(verified_tokens.size()), sv.window.remaining_from(abs_pos0));
    if (take > 0) {
        run_in_spill_window(buf().spill_moe, stream, [&] {
            run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                              verified_taps_bf16_dev, abs_pos0, stream);
        });
    }
    sv.pending_h_pos = -1;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    const MtpSlotView& sv = slot_pool_.slot(0);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_h_, sv.pending_h_bf16, ckpt_row_bytes_,
                               cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    ckpt_h_pos_ = sv.pending_h_pos;
    ckpt_pos_base_ = sv.window.pos_base;
    const auto encoded = sv.window.encode_meta(ckpt_h_pos_);
    ckpt_ctx_meta_.assign(encoded.begin(), encoded.end());
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "spec::MtpDrafter::restore_checkpoint: no saved checkpoint");
    MtpSlotView& sv = slot_pool_.slot(0);
    CUDA_CHECK(cudaMemcpyAsync(sv.pending_h_bf16, dev_ckpt_h_, ckpt_row_bytes_,
                               cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    sv.pending_h_pos = ckpt_h_pos_;
    sv.window.pos_base = ckpt_pos_base_;
}

spec::CheckpointSpans MtpDrafter::checkpoint_spans() {
    std::vector<ConstDeviceSpan> read;
    read.push_back(ConstDeviceSpan{dev_ckpt_h_, ckpt_row_bytes_, 0, 1});
    slot_pool_.append_slot0_checkpoint_spans(read);
    std::vector<DeviceSpan> write;
    write.reserve(read.size());
    for (const auto& sp : read) {
        write.push_back(
            DeviceSpan{const_cast<void*>(sp.ptr), sp.row_bytes, sp.stride_bytes, sp.rows});
    }
    return spec::CheckpointSpans{
        .read = std::move(read),
        .write = std::move(write),
        .context_tokens = ckpt_ctx_meta_,
    };
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) {
    if (!slot_pool_.initialized()) return false;
    int pos = -1;
    int base = 0;
    if (!slot_pool_.slot(0).window.decode_meta(ctx_tokens, pos, base)) return false;
    ckpt_h_pos_ = pos;
    ckpt_pos_base_ = base;
    ckpt_ctx_meta_ = {ckpt_h_pos_, ckpt_pos_base_};
    has_checkpoint_ = true;
    return true;
}

void emit_mtp_head(nn::Ctx& c, const MtpHeadArgs& args) {
    SEPPIA_CHECK(args.hidden <= 0 || args.final_h.cols == args.hidden,
                 "spec::emit_mtp_head: hidden size mismatch");
    const int rows = args.rows;
    const weights::Dense& hw = args.lm_head;
    const int valid_v =
        std::clamp(args.draft_vocab > 0 ? args.draft_vocab : hw.rows, 1, hw.rows);
    const int top_k = args.stochastic ? std::min(args.max_sparse_k, valid_v) : 1;

    auto hsc = c.scope();
    auto batch_ids = args.batched ? c.alloc<int32_t>(rows, top_k) : nn::Tensor<int32_t>{};
    auto batch_vals =
        (args.batched && args.stochastic) ? c.alloc<float>(rows, top_k) : nn::Tensor<float>{};
    auto stoch_ids =
        (!args.batched && args.stochastic) ? c.alloc<int32_t>(1, top_k) : nn::Tensor<int32_t>{};
    auto stoch_vals =
        (!args.batched && args.stochastic) ? c.alloc<float>(1, top_k) : nn::Tensor<float>{};

    int32_t* const solo_out_tok =
        args.solo_tok_out_dev != nullptr
            ? args.solo_tok_out_dev
            : (args.solo_tokens_dev != nullptr ? (args.solo_tokens_dev + args.step_idx) : nullptr);
    int32_t* const cand_ids =
        args.batched ? batch_ids.data : (args.stochastic ? stoch_ids.data : solo_out_tok);
    float* const cand_vals =
        args.batched ? batch_vals.data : (args.stochastic ? stoch_vals.data : nullptr);

    auto emit_commit = [&] {
        if (c.is_measuring()) return;
        if (args.batched) {
            SEPPIA_CHECK(args.drafter != nullptr, "spec::emit_mtp_head: unbound drafter");
            MtpBatchParams* const bp = args.drafter->batch_staging().device_params();
            if (args.stochastic) {
                kernels::control::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, rows, top_k, bp->in.temperature, bp->in.top_k,
                    bp->in.top_p, bp->in.seed, args.step_idx, MtpBatchStaging::k_max_steps,
                    bp->out.draft_tokens, c.stream, bp->in.rng_counter);
            } else {
                kernels::control::mtp_scatter_draft_step_tokens(
                    cand_ids, rows, MtpBatchStaging::k_max_steps, args.step_idx,
                    bp->out.draft_tokens, c.stream);
            }
            return;
        }
        if (args.stochastic) {
            if (args.solo_sparse_ids_dev != nullptr && args.solo_sparse_probs_dev != nullptr) {
                const std::size_t off = static_cast<std::size_t>(args.step_idx) *
                                        static_cast<std::size_t>(args.max_sparse_k);
                kernels::head::sample_sparse_topk(
                    cand_ids, cand_vals, top_k, args.solo_temp_dev, args.solo_top_k_dev,
                    args.solo_top_p_dev, args.solo_seed_dev, args.step_idx, solo_out_tok,
                    args.solo_sparse_ids_dev + off, args.solo_sparse_probs_dev + off, c.stream,
                    nullptr, args.solo_rng_counter_dev);
            } else {
                kernels::control::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, 1, top_k, args.solo_temp_dev, args.solo_top_k_dev,
                    args.solo_top_p_dev, args.solo_seed_dev, args.step_idx,
                    k_mtp_staging_max_steps, args.solo_tokens_dev, c.stream,
                    args.solo_rng_counter_dev);
            }
        }
    };

    nn::LmHead head{
        .w = hw,
        .facts = args.facts,
        .paths = args.paths,
        .softcap = args.softcap,
        .valid_vocab = valid_v,
    };

    const bool can_pruned =
        args.pruned != nullptr && args.pruned->ready && hw.row_map == nullptr &&
        rows <= kernels::head::pruned::k_max_batch_rows &&
        (!args.stochastic ? args.allow_pruned_argmax
                          : (args.allow_pruned_topk && top_k <= args.pruned_max_top_k));
    if (can_pruned) {
        const auto pruned_handle = args.pruned->handle();
        const auto tk_u = static_cast<std::size_t>(top_k);
        for (int r0 = 0; r0 < rows; r0 += kernels::head::pruned::k_max_rows) {
            const int cur = std::min(kernels::head::pruned::k_max_rows, rows - r0);
            const std::size_t off = static_cast<std::size_t>(r0) * tk_u;
            head.topk(
                c, args.final_h.slice(r0, cur),
                nn::HeadTopkArgs{
                    .mode = args.stochastic ? nn::FastHeadMode::pruned_topk
                                            : nn::FastHeadMode::pruned_argmax,
                    .top_k = top_k,
                    .ids_out = cand_ids != nullptr ? (cand_ids + off) : nullptr,
                    .vals_out = cand_vals != nullptr ? (cand_vals + off) : nullptr,
                    .pruned = &pruned_handle,
                    .round_bf16_out = false,
                    .mask_limit = args.pruned_vocab_limit,
                    .prob_out =
                        args.solo_prob_out_dev != nullptr ? (args.solo_prob_out_dev + r0) : nullptr,
                });
        }
        if (args.batched || args.stochastic) emit_commit();
        return;
    }

    if (kernels::dense::supports_gemv_topk(hw, rows, top_k)) {
        head.topk(c, args.final_h,
                  nn::HeadTopkArgs{
                      .mode = nn::FastHeadMode::gemv_topk,
                      .top_k = top_k,
                      .ids_out = cand_ids,
                      .vals_out = cand_vals,
                      .row_map = hw.row_map,
                      .mask_limit = valid_v,
                  });
        emit_commit();
        return;
    }

    if (kernels::head::supports_q6k_lm_head_topk(hw, rows, top_k)) {
        head.topk(c, args.final_h,
                  nn::HeadTopkArgs{
                      .mode = nn::FastHeadMode::q6k_topk,
                      .top_k = top_k,
                      .ids_out = cand_ids,
                      .vals_out = cand_vals,
                      .row_map = hw.row_map,
                      .mask_limit = valid_v,
                  });
        emit_commit();
        return;
    }

    weights::Dense pruned_w = hw;
    if (pruned_w.row_map == nullptr) pruned_w.rows = valid_v;
    const int stride = static_cast<int>(math::align_up(static_cast<std::size_t>(pruned_w.rows), 4u));
    auto step_logits = c.alloc<float>(rows, stride);
    head.w = pruned_w;
    head.valid_vocab = pruned_w.rows;
    head.forward(c, args.final_h, {step_logits.data, rows, pruned_w.rows});
    if (!args.stochastic && args.argmax_ws != nullptr) {
        if (!c.is_measuring()) {
            nn::Sampler sampler{};
            sampler.argmax(c, {step_logits.data, rows, pruned_w.rows}, cand_ids, stride,
                           *args.argmax_ws);
            if (args.batched) emit_commit();
        }
        return;
    }
    auto stage_vals = c.alloc<float>(rows, kernels::head::k_topk_chunks * top_k);
    auto stage_ids = c.alloc<int32_t>(rows, kernels::head::k_topk_chunks * top_k);
    auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
    if (!c.is_measuring()) {
        kernels::head::topk_candidates(step_logits.data, rows, pruned_w.rows, stride, top_k, 1.0f,
                                       0.0f, stage_vals.data, stage_ids.data, cand_ids,
                                       cand_vals ? cand_vals : out_val.data, c.stream,
                                       pruned_w.row_map);
        emit_commit();
    }
}

}  // namespace seppia::spec
