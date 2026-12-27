#include "models/common/kv_resident.h"

#include "core/admission.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/stage.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace seppia::model {

namespace {

std::size_t bump_off(Bump& b, std::size_t bytes) {
    return model::bump_offset(b, bytes, k_align_bytes);
}

void build_copy_runs(const KvResidentLayerLayout& lay, void* vram_k, void* vram_v, void* vram_aux,
                     kernels::attn::KvResidentCopy& out) noexcept {
    out.num_runs = 0;
    if (lay.k_page_stride_bytes > 0 && vram_k != nullptr) {
        out.runs[out.num_runs++] = kernels::attn::KvResidentRun{
            .vram_base = vram_k,
            .vram_page_stride_bytes = lay.k_page_stride_bytes,
            .host_slab_offset_bytes = lay.k_slab_offset_bytes,
            .host_page_stride_bytes = lay.k_page_stride_bytes,
            .copy_bytes = lay.k_page_stride_bytes,
        };
    }
    if (lay.v_page_stride_bytes > 0 && vram_v != nullptr) {
        out.runs[out.num_runs++] = kernels::attn::KvResidentRun{
            .vram_base = vram_v,
            .vram_page_stride_bytes = lay.v_page_stride_bytes,
            .host_slab_offset_bytes = lay.v_slab_offset_bytes,
            .host_page_stride_bytes = lay.v_page_stride_bytes,
            .copy_bytes = lay.v_page_stride_bytes,
        };
    }
    if (lay.aux_page_stride_bytes > 0 && vram_aux != nullptr) {
        out.runs[out.num_runs++] = kernels::attn::KvResidentRun{
            .vram_base = vram_aux,
            .vram_page_stride_bytes = lay.aux_page_stride_bytes,
            .host_slab_offset_bytes = lay.aux_slab_offset_bytes,
            .host_page_stride_bytes = lay.aux_page_stride_bytes,
            .copy_bytes = lay.aux_page_stride_bytes,
        };
    }
}

void build_stage_runs(const KvResidentLayerLayout& lay, const void* vram_k, const void* vram_v,
                      const void* vram_aux, void* stage_k, void* stage_v, void* stage_aux,
                      kernels::attn::KvResidentStagePrefill& out) noexcept {
    out.num_runs = 0;
    if (lay.k_page_stride_bytes > 0 && vram_k != nullptr && stage_k != nullptr) {
        out.runs[out.num_runs++] = kernels::attn::KvResidentStageRun{
            .vram_base = vram_k,
            .vram_page_stride_bytes = lay.k_page_stride_bytes,
            .host_slab_offset_bytes = lay.k_slab_offset_bytes,
            .host_page_stride_bytes = lay.k_page_stride_bytes,
            .stage_base = stage_k,
            .stage_page_stride_bytes = lay.k_page_stride_bytes,
            .copy_bytes = lay.k_page_stride_bytes,
        };
    }
    if (lay.v_page_stride_bytes > 0 && vram_v != nullptr && stage_v != nullptr) {
        out.runs[out.num_runs++] = kernels::attn::KvResidentStageRun{
            .vram_base = vram_v,
            .vram_page_stride_bytes = lay.v_page_stride_bytes,
            .host_slab_offset_bytes = lay.v_slab_offset_bytes,
            .host_page_stride_bytes = lay.v_page_stride_bytes,
            .stage_base = stage_v,
            .stage_page_stride_bytes = lay.v_page_stride_bytes,
            .copy_bytes = lay.v_page_stride_bytes,
        };
    }
    if (lay.aux_page_stride_bytes > 0 && vram_aux != nullptr && stage_aux != nullptr) {
        out.runs[out.num_runs++] = kernels::attn::KvResidentStageRun{
            .vram_base = vram_aux,
            .vram_page_stride_bytes = lay.aux_page_stride_bytes,
            .host_slab_offset_bytes = lay.aux_slab_offset_bytes,
            .host_page_stride_bytes = lay.aux_page_stride_bytes,
            .stage_base = stage_aux,
            .stage_page_stride_bytes = lay.aux_page_stride_bytes,
            .copy_bytes = lay.aux_page_stride_bytes,
        };
    }
}

}  // namespace

namespace {

thread_local Stream t_kv_resident_publish_stream = nullptr;

struct PublishStreamScope {
    Stream prev = nullptr;
    explicit PublishStreamScope(Stream s) noexcept : prev(t_kv_resident_publish_stream) {
        t_kv_resident_publish_stream = s;
    }
    ~PublishStreamScope() noexcept { t_kv_resident_publish_stream = prev; }
};

}  // namespace

KvResident::~KvResident() noexcept { release(); }

void KvResident::release() noexcept {
    cuda::NothrowDeviceGuard guard(device_);
    if (chunks_h2d_pending_ && chunks_h2d_ev_) {
        cuda::drain_teardown(chunks_h2d_ev_);
    }
    if (stats_copy_pending_ && stats_ev_) {
        cuda::drain_teardown(stats_ev_);
    }
    if (plan_ev_) {
        cuda::drain_teardown(plan_ev_);
    }
    for (int i = 0; i < 2; ++i) {
        if (stage_ready_ev_[i]) cuda::drain_teardown(stage_ready_ev_[i]);
        if (d2h_done_ev_[i]) cuda::drain_teardown(d2h_done_ev_[i]);
    }
    if (copy_stream_.get() != nullptr) {
        cuda::drain_teardown(copy_stream_.get());
    }
    d2h_pending_compute_[0] = false;
    d2h_pending_compute_[1] = false;
    d2h_pending_host_[0] = false;
    d2h_pending_host_[1] = false;
    chunks_h2d_pending_ = false;
    stats_copy_pending_ = false;
    device_ = -1;
    stage_buf_idx_ = 0;
    solo_slot_ring_idx_ = 0;
    cached_hits_.store(0, std::memory_order_relaxed);
    cached_misses_.store(0, std::memory_order_relaxed);
    last_overflows_ = 0;
    maps_.clear();
    stage_views_[0] = {};
    stage_views_[1] = {};
    d_chunks_dev_ = nullptr;
    inv_dev_ = nullptr;
    slot_dev_ = nullptr;
    identity_bt_dev_ = nullptr;
    plan_dev_ = nullptr;
    stage_arena_ = cuda::Arena{};
    map_arena_ = cuda::Arena{};
    mirror_.reset();
    slabs_.clear();
    d_chunks_stage_.reset();
    inv_stage_.reset();
    slot_stage_.reset();
    stats_stage_.reset();
    plan_stage_.reset();
    active_ = false;
    max_pages_ = 0;
    resident_pages_ = 0;
    prefill_stage_pages_ = 0;
}

void KvResident::init(const KvResidentConfig& cfg, Stream compute_stream) {
    release();
    struct Rollback {
        KvResident* self = nullptr;
        ~Rollback() noexcept {
            if (self) self->release();
        }
    };
    Rollback rollback{this};
    SEPPIA_CHECK(cfg.num_layers > 0, "kv_resident::init: num_layers must be positive");
    SEPPIA_CHECK(cfg.max_pages > 0, "kv_resident::init: max_pages must be positive");
    SEPPIA_CHECK(cfg.page_tokens > 0, "kv_resident::init: page_tokens must be positive");
    SEPPIA_CHECK(cfg.resident_pages >= kernels::attn::k_kv_resident_min_pages_floor,
                 "kv_resident::init: resident_pages below minimum floor");
    SEPPIA_CHECK(static_cast<int>(cfg.planes.size()) == cfg.num_layers,
                 "kv_resident::init: planes size mismatch");

    const int min_res = kernels::attn::kv_resident_min_resident_pages(
        std::max(1, cfg.max_active_slots), cfg.max_selected_blocks_per_row);
    SEPPIA_CHECK(cfg.resident_pages >= min_res,
                 "kv_resident::init: resident_pages below sparse working-set minimum");
    const int min_misses = kernels::attn::kv_resident_min_max_misses(
        std::max(1, cfg.max_step_rows), cfg.max_selected_blocks_per_row, cfg.resident_pages);
    const int max_misses = std::min(
        cfg.resident_pages,
        std::max(kernels::attn::k_kv_resident_min_pages_floor, min_misses));

    max_pages_ = cfg.max_pages;
    resident_pages_ = cfg.resident_pages;
    page_tokens_ = cfg.page_tokens;
    sparse_block_tokens_ = std::max(1, cfg.sparse_block_tokens);
    for (const KvResidentPlaneSpec& spec : cfg.planes) {
        const int sbt = spec.sparse_block_tokens > 0 ? spec.sparse_block_tokens : sparse_block_tokens_;
        SEPPIA_CHECK(sbt > 0 && (page_tokens_ % sbt) == 0,
                     "kv_resident::init: sparse_block_tokens must divide page_tokens");
    }
    prefill_stage_pages_ = std::max(1, cfg.prefill_stage_pages);
    headroom_bytes_ = std::max(cfg.headroom_bytes, vram::k_min_host_headroom_bytes);

    const KvResidentMirrorConfig mcfg{
        .slab_pages = k_kv_resident_slab_pages,
        .max_pages = cfg.max_pages,
        .plane_align_bytes = k_kv_resident_plane_align_bytes,
    };
    const KvResidentMirrorLayout layout = compute_kv_resident_layout(mcfg, cfg.planes);

    const std::size_t used_words = static_cast<std::size_t>(math::ceil_div(cfg.resident_pages, 32));
    struct LayerOffsets {
        std::size_t page_table = 0;
        std::size_t slot_to_hpid = 0;
        std::size_t used_bits = 0;
        std::size_t slot_pin_epoch = 0;
        std::size_t miss_hpids = 0;
        std::size_t miss_vslots = 0;
        std::size_t counters = 0;
    };
    std::vector<LayerOffsets> loffs(static_cast<std::size_t>(cfg.num_layers));
    Bump mb = Bump::measure();
    for (int f = 0; f < cfg.num_layers; ++f) {
        auto& lo = loffs[static_cast<std::size_t>(f)];
        lo.page_table = bump_off(mb, static_cast<std::size_t>(cfg.max_pages) * sizeof(int32_t));
        lo.slot_to_hpid =
            bump_off(mb, static_cast<std::size_t>(cfg.resident_pages) * sizeof(int32_t));
        lo.used_bits = bump_off(mb, used_words * sizeof(uint32_t));
        lo.slot_pin_epoch =
            bump_off(mb, static_cast<std::size_t>(cfg.resident_pages) * sizeof(uint32_t));
        lo.miss_hpids = bump_off(mb, static_cast<std::size_t>(max_misses) * sizeof(int32_t));
        lo.miss_vslots = bump_off(mb, static_cast<std::size_t>(max_misses) * sizeof(int32_t));
        lo.counters = bump_off(mb, k_align_bytes);
    }
    const std::size_t d_chunks_off =
        bump_off(mb, static_cast<std::size_t>(layout.max_slabs) * sizeof(uint64_t));
    const std::size_t inv_off =
        bump_off(mb, static_cast<std::size_t>(k_inv_stage_cap) * sizeof(int32_t));
    const std::size_t slot_off =
        bump_off(mb, static_cast<std::size_t>(k_solo_slot_ring) * sizeof(kernels::SlotInput));
    const std::size_t id_bt_off =
        bump_off(mb, static_cast<std::size_t>(prefill_stage_pages_) * sizeof(int32_t));
    const std::size_t plan_words =
        static_cast<std::size_t>(kernels::attn::k_kv_resident_max_plan_spans) + 1u;
    const std::size_t plan_off = bump_off(mb, plan_words * sizeof(int32_t));
    map_arena_.resize(mb.used_bytes(k_align_bytes), compute_stream);

    maps_.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int f = 0; f < cfg.num_layers; ++f) {
        const auto& lo = loffs[static_cast<std::size_t>(f)];
        auto* cbase = static_cast<std::byte*>(map_arena_.at(lo.counters));
        maps_[static_cast<std::size_t>(f)] = kernels::attn::KvResidentMap{
            .page_table = reinterpret_cast<int32_t*>(map_arena_.at(lo.page_table)),
            .slot_to_hpid = reinterpret_cast<int32_t*>(map_arena_.at(lo.slot_to_hpid)),
            .used_bits = reinterpret_cast<uint32_t*>(map_arena_.at(lo.used_bits)),
            .slot_pin_epoch = reinterpret_cast<uint32_t*>(map_arena_.at(lo.slot_pin_epoch)),
            .clock_hand = reinterpret_cast<uint32_t*>(cbase + 0),
            .step_epoch = reinterpret_cast<uint32_t*>(cbase + 4),
            .miss_hpids = reinterpret_cast<int32_t*>(map_arena_.at(lo.miss_hpids)),
            .miss_vslots = reinterpret_cast<int32_t*>(map_arena_.at(lo.miss_vslots)),
            .miss_count = reinterpret_cast<uint32_t*>(cbase + 8),
            .overflow_flag = reinterpret_cast<uint32_t*>(cbase + 12),
            .hit_count = reinterpret_cast<uint64_t*>(cbase + 16),
            .miss_total = reinterpret_cast<uint64_t*>(cbase + 24),
            .overflow_total = reinterpret_cast<uint64_t*>(cbase + 32),
            .reserved_max_pages = cfg.max_pages,
            .resident_pages = cfg.resident_pages,
            .max_misses = max_misses,
        };
    }
    d_chunks_dev_ = reinterpret_cast<uint64_t*>(map_arena_.at(d_chunks_off));
    inv_dev_ = reinterpret_cast<int32_t*>(map_arena_.at(inv_off));
    slot_dev_ = reinterpret_cast<kernels::SlotInput*>(map_arena_.at(slot_off));
    identity_bt_dev_ = reinterpret_cast<int32_t*>(map_arena_.at(id_bt_off));
    plan_dev_ = reinterpret_cast<int32_t*>(map_arena_.at(plan_off));
    CUDA_CHECK(cudaMemsetAsync(d_chunks_dev_, 0,
                               static_cast<std::size_t>(layout.max_slabs) * sizeof(uint64_t),
                               compute_stream));

    std::size_t max_k_stride = 0;
    std::size_t max_v_stride = 0;
    std::size_t max_aux_stride = 0;
    for (const auto& p : cfg.planes) {
        max_k_stride = std::max(max_k_stride, p.k_page_stride_bytes);
        max_v_stride = std::max(max_v_stride, p.v_page_stride_bytes);
        max_aux_stride = std::max(max_aux_stride, p.aux_page_stride_bytes);
    }
    Bump sb = Bump::measure();
    std::size_t sk_off[2]{};
    std::size_t sv_off[2]{};
    std::size_t sa_off[2]{};
    const std::size_t sp = static_cast<std::size_t>(prefill_stage_pages_);
    for (int b = 0; b < 2; ++b) {
        sk_off[b] = max_k_stride > 0 ? bump_off(sb, sp * max_k_stride) : 0;
        sv_off[b] = max_v_stride > 0 ? bump_off(sb, sp * max_v_stride) : 0;
        sa_off[b] = max_aux_stride > 0 ? bump_off(sb, sp * max_aux_stride) : 0;
    }
    stage_arena_.resize(sb.used_bytes(k_align_bytes), compute_stream);
    for (int b = 0; b < 2; ++b) {
        stage_views_[b] = StageView{
            .k = max_k_stride > 0 ? stage_arena_.at(sk_off[b]) : nullptr,
            .v = max_v_stride > 0 ? stage_arena_.at(sv_off[b]) : nullptr,
            .aux = max_aux_stride > 0 ? stage_arena_.at(sa_off[b]) : nullptr,
            .capacity_pages = prefill_stage_pages_,
        };
    }

    auto pin_required = [](std::size_t bytes) -> cuda::PinnedHost {
        const std::size_t actual = std::max<std::size_t>(bytes, 256);
        auto pinned = cuda::try_pin(actual);
        if (!pinned.has_value()) {
            throw admission::Exhausted(admission::Resource{admission::ResourceKind::pin},
                                       "kv_resident::init: failed to pin staging buffer", {},
                                       actual);
        }
        return std::move(*pinned);
    };
    d_chunks_stage_ =
        pin_required(static_cast<std::size_t>(layout.max_slabs) * sizeof(uint64_t));
    inv_stage_ = pin_required(static_cast<std::size_t>(k_inv_stage_cap) * sizeof(int32_t));
    slot_stage_ =
        pin_required(static_cast<std::size_t>(k_solo_slot_ring) * sizeof(kernels::SlotInput));
    stats_stage_ =
        pin_required(static_cast<std::size_t>(cfg.num_layers) * 3u * sizeof(uint64_t));
    plan_stage_ = pin_required(plan_words * sizeof(int32_t));
    copy_stream_ = cuda::OwnedStream::create();
    CUDA_CHECK(cudaGetDevice(&device_));
    stage_ready_ev_[0] = cuda::Event::create();
    stage_ready_ev_[1] = cuda::Event::create();
    d2h_done_ev_[0] = cuda::Event::create();
    d2h_done_ev_[1] = cuda::Event::create();
    chunks_h2d_ev_ = cuda::Event::create();
    stats_ev_ = cuda::Event::create();
    plan_ev_ = cuda::Event::create();

    std::vector<int32_t> id_bt(sp);
    for (std::size_t i = 0; i < sp; ++i) id_bt[i] = static_cast<int32_t>(i);
    CUDA_CHECK(cudaMemcpyAsync(identity_bt_dev_, id_bt.data(), sp * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    cuda::sync_setup(compute_stream);

    slabs_.reserve(static_cast<std::size_t>(layout.max_slabs));
    KvResidentSlabOps ops{};
    ops.alloc_slab = [this](std::size_t bytes) -> KvResidentSlab {
        const std::size_t avail_ram = cuda::available_ram_above_floor(headroom_bytes_);
        if (avail_ram < bytes) {
            throw admission::Exhausted(admission::Resource{admission::ResourceKind::ram},
                                       "kv_resident: insufficient host RAM for mapped slab",
                                       bytes - avail_ram, bytes);
        }
        if (os::is_wsl()) {
            return models::detail::alloc_wsl_kv_slab(bytes, headroom_bytes_, slabs_);
        }
        cuda::MappedHost host(bytes, headroom_bytes_);
        KvResidentSlab out{
            .host_ptr = static_cast<std::byte*>(host.data()),
            .device_addr = reinterpret_cast<std::uint64_t>(host.device_ptr()),
            .bytes = host.bytes(),
        };
        slabs_.emplace_back(std::move(host));
        return out;
    };
    ops.free_slab = [this](KvResidentSlab& slab) {
        if (slab.host_ptr == nullptr) return;
        {
            cuda::NothrowDeviceGuard guard(device_);
            if (chunks_h2d_pending_ && chunks_h2d_ev_) {
                cuda::drain_teardown(chunks_h2d_ev_);
                chunks_h2d_pending_ = false;
            }
            for (int i = 0; i < 2; ++i) {
                if (stage_ready_ev_[i]) cuda::drain_teardown(stage_ready_ev_[i]);
                if (d2h_done_ev_[i]) cuda::drain_teardown(d2h_done_ev_[i]);
            }
            if (copy_stream_.get() != nullptr) cuda::drain_teardown(copy_stream_.get());
        }
        for (std::size_t i = slabs_.size(); i > 0; --i) {
            const void* ptr = std::visit(
                [](const auto& h) noexcept -> const void* { return h.data(); }, slabs_[i - 1]);
            if (ptr == static_cast<const void*>(slab.host_ptr)) {
                slabs_.erase(slabs_.begin() + static_cast<std::ptrdiff_t>(i - 1));
                break;
            }
        }
        slab.host_ptr = nullptr;
        slab.device_addr = 0;
        slab.bytes = 0;
    };
    ops.publish_device_addrs = [this](int start_slab, std::span<const std::uint64_t> addrs) {
        if (addrs.empty()) return;
        const Stream stream = t_kv_resident_publish_stream;
        cuda::DeviceGuard guard(device_);
        if (chunks_h2d_pending_ && chunks_h2d_ev_) {
            cuda::sync_stage(chunks_h2d_ev_);
            chunks_h2d_pending_ = false;
        }
        auto* dst_host = reinterpret_cast<uint64_t*>(d_chunks_stage_.data()) + start_slab;
        std::memcpy(dst_host, addrs.data(), addrs.size() * sizeof(uint64_t));
        cuda::StreamDrain drain(stream, device_);
        CUDA_CHECK(cudaMemcpyAsync(d_chunks_dev_ + start_slab, dst_host,
                                   addrs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                   stream));
        chunks_h2d_ev_.record(stream);
        chunks_h2d_pending_ = true;
        drain.disarm();
    };

    mirror_ = KvResidentMirrorCore(mcfg, cfg.planes, std::move(ops));
    const int init_pages = std::clamp(cfg.initial_pages > 0 ? cfg.initial_pages : 1, 1, cfg.max_pages);
    {
        PublishStreamScope publish_scope(compute_stream);
        mirror_.ensure_pages(init_pages);
    }
    SEPPIA_CHECK(static_cast<int>(mirror_.device_addrs_snapshot().size()) == mirror_.slab_count(),
                 "kv_resident::init: host slab address table mismatch");
    active_ = true;
    reset_maps(compute_stream);
    rollback.self = nullptr;
}

bool KvResident::uses_pinned_slabs() const noexcept {  // dead-wiring-ok: test-hook
    return !slabs_.empty() &&
           std::all_of(slabs_.begin(), slabs_.end(), [](const auto& slab) noexcept {
               return std::holds_alternative<cuda::PinnedHost>(slab);
           });
}

const int32_t* KvResident::res_table(int layer) const {
    return map(layer).page_table;
}

const kernels::attn::KvResidentMap& KvResident::map(int layer) const {
    SEPPIA_CHECK(active_ && layer >= 0 && layer < static_cast<int>(maps_.size()),
                 "kv_resident: layer index out of bounds");
    return maps_[static_cast<std::size_t>(layer)];
}

int KvResident::ensure_pages(int target_pages, Stream compute_stream) {
    if (!active_) return 0;
    std::lock_guard<std::mutex> lk(ensure_mu_);
    PublishStreamScope publish_scope(compute_stream);
    return mirror_.ensure_pages(std::clamp(target_pages, 1, max_pages_));
}

void KvResident::reset_maps(Stream compute_stream) {
    if (!active_) return;
    wait_d2h_on_compute(compute_stream);
    last_overflows_ = 0;
    for (const auto& m : maps_) {
        kernels::attn::kv_resident_reset(m, compute_stream);
    }
}

void KvResident::invalidate_pages(std::span<const int32_t> hpids, Stream compute_stream) {
    if (!active_ || hpids.empty()) return;
    wait_d2h_on_compute(compute_stream);
    std::size_t off = 0;
    while (off < hpids.size()) {
        const std::size_t take = std::min<std::size_t>(k_inv_stage_cap, hpids.size() - off);
        std::memcpy(inv_stage_.data(), hpids.data() + off, take * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(inv_dev_, inv_stage_.data(), take * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, compute_stream));
        for (const auto& m : maps_) {
            kernels::attn::kv_resident_invalidate(m, inv_dev_, static_cast<int>(take),
                                                  compute_stream);
        }
        off += take;
        if (off < hpids.size()) cuda::sync_setup(compute_stream);
    }
}

void KvResident::wait_d2h_on_compute(Stream compute_stream) {
    for (int b = 0; b < 2; ++b) {
        if (d2h_pending_compute_[b]) {
            d2h_done_ev_[b].wait(compute_stream);
            d2h_pending_compute_[b] = false;
        }
    }
}

void KvResident::drain_d2h_host() {
    for (int b = 0; b < 2; ++b) {
        if (d2h_pending_host_[b]) {
            cuda::sync_stage(d2h_done_ev_[b]);
            d2h_pending_host_[b] = false;
            d2h_pending_compute_[b] = false;
        }
    }
}

int KvResident::layer_sparse_block_tokens(int layer) const {
    const int sbt = mirror_.layer_layout(layer).sparse_block_tokens;
    return sbt > 0 ? sbt : sparse_block_tokens_;
}

KvResidentPackView KvResident::pack_view(int layer) const {
    const KvResidentLayerLayout& lay = mirror_.layer_layout(layer);
    return KvResidentPackView{
        .res_table = map(layer).page_table,
        .res_table_pages = max_pages_,
        .host_chunks = d_chunks_dev_,
        .host_slab_pages = mirror_.slab_pages(),
        .host_k_slab_offset_bytes = lay.k_slab_offset_bytes,
        .host_v_slab_offset_bytes = lay.v_slab_offset_bytes,
        .host_aux_slab_offset_bytes = lay.aux_slab_offset_bytes,
        .host_k_page_stride_bytes = static_cast<int64_t>(lay.k_page_stride_bytes),
        .host_v_page_stride_bytes = static_cast<int64_t>(lay.v_page_stride_bytes),
        .host_aux_page_stride_bytes = static_cast<int64_t>(lay.aux_page_stride_bytes),
    };
}

template <class PackArgs>
void KvResident::fill_pack_fields_impl(int layer, PackArgs& pk) const {
    const KvResidentPackView pv = pack_view(layer);
    pk.res_table = pv.res_table;
    pk.res_table_pages = pv.res_table_pages;
    pk.host_chunks = pv.host_chunks;
    pk.host_slab_pages = pv.host_slab_pages;
    pk.host_k_slab_offset_bytes = pv.host_k_slab_offset_bytes;
    pk.host_v_slab_offset_bytes = pv.host_v_slab_offset_bytes;
    pk.host_aux_slab_offset_bytes = pv.host_aux_slab_offset_bytes;
    pk.host_k_page_stride_bytes = pv.host_k_page_stride_bytes;
    pk.host_v_page_stride_bytes = pv.host_v_page_stride_bytes;
    pk.host_aux_page_stride_bytes = pv.host_aux_page_stride_bytes;
}

void KvResident::fill_pack_fields(int layer, kernels::attn::GqaPackKvPaged& pk) const {
    fill_pack_fields_impl(layer, pk);
}

void KvResident::fill_pack_fields(int layer, kernels::attn::GqaPackKvSlots& pk) const {
    fill_pack_fields_impl(layer, pk);
}

void KvResident::resolve_and_copy(int layer, const kernels::SlotInput* slots_dev, int bucket_slots,
                                  const int32_t* block_tables, int max_pages_per_slot,
                                  const int32_t* selected_blocks, int top_blocks,
                                  bool read_only_verify, void* vram_k, void* vram_v, void* vram_aux,
                                  Stream compute_stream) {
    SEPPIA_CHECK(active_, "kv_resident::resolve_and_copy: inactive");
    wait_d2h_on_compute(compute_stream);
    const kernels::attn::KvResidentMap& m = map(layer);
    kernels::attn::kv_resident_resolve(
        {.map = m,
         .slots_dev = slots_dev,
         .bucket_slots = bucket_slots,
         .block_tables = block_tables,
         .max_pages_per_slot = max_pages_per_slot,
         .selected_blocks = selected_blocks,
         .top_blocks = top_blocks,
         .sparse_block_tokens = layer_sparse_block_tokens(layer),
         .page_tokens = page_tokens_,
         .read_only_verify = read_only_verify},
        compute_stream);

    kernels::attn::KvResidentCopy cp{
        .map = m,
        .d_chunks = d_chunks_dev_,
        .slab_pages = mirror_.slab_pages(),
    };
    build_copy_runs(mirror_.layer_layout(layer), vram_k, vram_v, vram_aux, cp);
    kernels::attn::kv_resident_copy(cp, compute_stream);
}

void KvResident::resolve_and_copy_solo(int layer, int pos0, int tokens, const int32_t* block_table,
                                       int max_pages, const int32_t* selected_blocks,
                                       int top_blocks, bool read_only_verify, void* vram_k,
                                       void* vram_v, void* vram_aux, Stream compute_stream) {
    SEPPIA_CHECK(active_ && tokens > 0, "kv_resident::resolve_and_copy_solo: invalid args");
    const int ring_idx = solo_slot_ring_idx_;
    solo_slot_ring_idx_ = (solo_slot_ring_idx_ + 1) & (k_solo_slot_ring - 1);
    auto* slot_host = reinterpret_cast<kernels::SlotInput*>(slot_stage_.data()) + ring_idx;
    auto* slot_dst = slot_dev_ + ring_idx;
    *slot_host = kernels::SlotInput{
        .slot_id = 0,
        .seq_tokens = pos0,
        .draft_tokens = tokens - 1,
        .offset_rows = 0,
    };
    CUDA_CHECK(cudaMemcpyAsync(slot_dst, slot_host, sizeof(kernels::SlotInput),
                               cudaMemcpyHostToDevice, compute_stream));
    resolve_and_copy(layer, slot_dst, 1, block_table, max_pages, selected_blocks, top_blocks,
                     read_only_verify, vram_k, vram_v, vram_aux, compute_stream);
}

void KvResident::flush_slab_slice_d2h(int layer, int buf_idx, int stage_start, int count,
                                      int first_hpid) {
    const KvResidentLayerLayout& lay = mirror_.layer_layout(layer);
    const StageView& sv = stage_views_[buf_idx];
    const std::size_t ss = static_cast<std::size_t>(stage_start);
    const std::size_t n = static_cast<std::size_t>(count);
    Stream cs = copy_stream_.get();
    if (lay.k_page_stride_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            mirror_.host_k_ptr(layer, first_hpid),
            static_cast<const std::byte*>(sv.k) + ss * lay.k_page_stride_bytes,
            n * lay.k_page_stride_bytes, cudaMemcpyDeviceToHost, cs));
    }
    if (lay.v_page_stride_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            mirror_.host_v_ptr(layer, first_hpid),
            static_cast<const std::byte*>(sv.v) + ss * lay.v_page_stride_bytes,
            n * lay.v_page_stride_bytes, cudaMemcpyDeviceToHost, cs));
    }
    if (lay.aux_page_stride_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            mirror_.host_aux_ptr(layer, first_hpid),
            static_cast<const std::byte*>(sv.aux) + ss * lay.aux_page_stride_bytes,
            n * lay.aux_page_stride_bytes, cudaMemcpyDeviceToHost, cs));
    }
}

void KvResident::prefill_stage_and_d2h(
    int layer, int first_page, int num_pages, bool preserve_first_page,
    const int32_t* block_table_dev, std::span<const int32_t> host_slot_pages, void* vram_k,
    void* vram_v, void* vram_aux, Stream compute_stream,
    const std::function<void(const KvResidentStageTarget&)>& pack_fn) {
    SEPPIA_CHECK(active_ && first_page >= 0 && num_pages > 0 && static_cast<bool>(pack_fn),
                 "kv_resident::prefill_stage_and_d2h: invalid args");
    const int last_page = first_page + num_pages - 1;
    SEPPIA_CHECK(num_pages <= prefill_stage_pages_,
                 "kv_resident::prefill_stage_and_d2h: chunk exceeds staging capacity");
    SEPPIA_CHECK(last_page < static_cast<int>(host_slot_pages.size()),
                 "kv_resident::prefill_stage_and_d2h: host_slot_pages out of bounds");

    const int b = stage_buf_idx_ & 1;
    stage_buf_idx_ ^= 1;
    if (d2h_pending_compute_[b]) {
        d2h_done_ev_[b].wait(compute_stream);
        d2h_pending_compute_[b] = false;
    }

    const KvResidentLayerLayout& lay = mirror_.layer_layout(layer);
    const StageView& sv = stage_views_[b];
    if (preserve_first_page) {
        wait_d2h_on_compute(compute_stream);
        kernels::attn::KvResidentStagePrefill stg{
            .hpids = block_table_dev + first_page,
            .num_pages = 1,
            .res_table = map(layer).page_table,
            .reserved_max_pages = max_pages_,
            .d_chunks = d_chunks_dev_,
            .slab_pages = mirror_.slab_pages(),
        };
        build_stage_runs(lay, vram_k, vram_v, vram_aux, sv.k, sv.v, sv.aux, stg);
        kernels::attn::kv_resident_stage_prefill(stg, compute_stream);
    }

    pack_fn(KvResidentStageTarget{
        .k = sv.k,
        .v = sv.v,
        .aux = sv.aux,
        .identity_block_table = identity_bt_dev_,
        .capacity_pages = num_pages,
        .page_tokens = page_tokens_,
        .sparse_block_tokens = layer_sparse_block_tokens(layer),
    });

    kernels::attn::kv_resident_invalidate(map(layer), block_table_dev + first_page, num_pages,
                                          compute_stream);

    stage_ready_ev_[b].record(compute_stream);
    stage_ready_ev_[b].wait(copy_stream_.get());

    const int sp = mirror_.slab_pages();
    bool d2h_queued = false;
    try {
        int i = 0;
        while (i < num_pages) {
            const int first_hpid = host_slot_pages[static_cast<std::size_t>(first_page + i)];
            const int slab_id = first_hpid / sp;
            int run = 1;
            while (i + run < num_pages) {
                const int next_hpid = host_slot_pages[static_cast<std::size_t>(first_page + i + run)];
                if (next_hpid != first_hpid + run || (next_hpid / sp) != slab_id) break;
                ++run;
            }
            d2h_queued = true;
            flush_slab_slice_d2h(layer, b, i, run, first_hpid);
            i += run;
        }
        d2h_done_ev_[b].record(copy_stream_.get());
        d2h_pending_compute_[b] = true;
        d2h_pending_host_[b] = true;
    } catch (...) {
        if (d2h_queued) {
            if (d2h_done_ev_[b] &&
                cudaEventRecord(d2h_done_ev_[b].get(), copy_stream_.get()) == cudaSuccess) {
                d2h_pending_compute_[b] = true;
                d2h_pending_host_[b] = true;
            } else {
                (void)cudaGetLastError();
                cuda::drain_teardown(copy_stream_.get());
            }
        }
        throw;
    }
}

void KvResident::prefill_pack_and_d2h(int layer, kv::Format fmt,
                                      const kernels::attn::GqaShape& shape, const void* k,
                                      const void* v, int tokens, int pos0,
                                      const int32_t* block_table_dev,
                                      std::span<const int32_t> host_slot_pages, void* vram_k,
                                      void* vram_v, void* vram_aux, Stream compute_stream) {
    SEPPIA_CHECK(active_ && tokens > 0, "kv_resident::prefill_pack_and_d2h: invalid args");
    const int pt = page_tokens_;
    const int p_first = pos0 / pt;
    const int p_last = (pos0 + tokens - 1) / pt;
    const int n_pages = p_last - p_first + 1;
    const KvResidentLayerLayout& lay = mirror_.layer_layout(layer);
    prefill_stage_and_d2h(
        layer, p_first, n_pages, (pos0 % pt) != 0, block_table_dev, host_slot_pages, vram_k, vram_v,
        vram_aux, compute_stream, [&](const KvResidentStageTarget& target) {
            kernels::attn::gqa_pack_kv_paged(
                {.format = fmt,
                 .k = k,
                 .v = v,
                 .tokens = tokens,
                 .pos0 = pos0 % pt,
                 .block_table = target.identity_block_table,
                 .max_pages = target.capacity_pages,
                 .k_cache = target.k,
                 .v_cache = target.v,
                 .aux_cache = target.aux,
                 .k_page_stride_bytes = static_cast<int64_t>(lay.k_page_stride_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(lay.v_page_stride_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(lay.aux_page_stride_bytes),
                 .shape = shape},
                compute_stream);
        });
}

int KvResident::transient_stage_cap_pages(int layer, std::size_t budget_bytes) const noexcept {
    if (!active_ || layer < 0 || layer >= static_cast<int>(maps_.size()) || budget_bytes == 0) {
        return 0;
    }
    const KvResidentLayerLayout& lay = mirror_.layer_layout(layer);
    const std::size_t per_page = lay.page_bytes();
    if (per_page == 0) return 0;
    const std::size_t pad_overhead = 3u * k_align_bytes;
    if (budget_bytes <= pad_overhead) return 0;
    const std::size_t cap = (budget_bytes - pad_overhead) / per_page;
    return static_cast<int>(std::min<std::size_t>(cap, static_cast<std::size_t>(max_pages_)));
}

std::size_t KvResident::transient_stage_bytes(int layer, int num_pages) const noexcept {
    if (!active_ || num_pages <= 0 || layer < 0 || layer >= static_cast<int>(maps_.size())) {
        return 0;
    }
    const KvResidentLayerLayout& lay = mirror_.layer_layout(layer);
    const std::size_t n = static_cast<std::size_t>(num_pages);
    Bump b = Bump::measure();
    if (lay.k_page_stride_bytes > 0) (void)bump_off(b, n * lay.k_page_stride_bytes);
    if (lay.v_page_stride_bytes > 0) (void)bump_off(b, n * lay.v_page_stride_bytes);
    if (lay.aux_page_stride_bytes > 0) (void)bump_off(b, n * lay.aux_page_stride_bytes);
    return b.used_bytes(k_align_bytes);
}

KvResident::StageView KvResident::stage_prefill_into_scratch(
    int layer, const int32_t* block_table_dev, int num_pages, const void* vram_k,
    const void* vram_v, const void* vram_aux, void* scratch_ptr, std::size_t scratch_bytes,
    Stream compute_stream) {
    SEPPIA_CHECK(active_ && num_pages > 0 && num_pages <= max_pages_ && scratch_ptr != nullptr,
                 "kv_resident::stage_prefill_into_scratch: invalid args");
    const KvResidentLayerLayout& lay = mirror_.layer_layout(layer);
    const std::size_t n = static_cast<std::size_t>(num_pages);
    Bump b = Bump::measure();
    const std::size_t k_off =
        lay.k_page_stride_bytes > 0 ? bump_off(b, n * lay.k_page_stride_bytes) : 0;
    const std::size_t v_off =
        lay.v_page_stride_bytes > 0 ? bump_off(b, n * lay.v_page_stride_bytes) : 0;
    const std::size_t aux_off =
        lay.aux_page_stride_bytes > 0 ? bump_off(b, n * lay.aux_page_stride_bytes) : 0;
    SEPPIA_CHECK(b.used_bytes(k_align_bytes) <= scratch_bytes,
                 "kv_resident::stage_prefill_into_scratch: scratch buffer too small");
    wait_d2h_on_compute(compute_stream);
    auto* const base = static_cast<std::byte*>(scratch_ptr);
    const StageView sv{
        .k = lay.k_page_stride_bytes > 0 ? static_cast<void*>(base + k_off) : nullptr,
        .v = lay.v_page_stride_bytes > 0 ? static_cast<void*>(base + v_off) : nullptr,
        .aux = lay.aux_page_stride_bytes > 0 ? static_cast<void*>(base + aux_off) : nullptr,
        .capacity_pages = num_pages,
    };
    kernels::attn::KvResidentStagePrefill stg{
        .hpids = block_table_dev,
        .num_pages = num_pages,
        .res_table = map(layer).page_table,
        .reserved_max_pages = max_pages_,
        .d_chunks = d_chunks_dev_,
        .slab_pages = mirror_.slab_pages(),
    };
    build_stage_runs(lay, vram_k, vram_v, vram_aux, sv.k, sv.v, sv.aux, stg);
    kernels::attn::kv_resident_stage_prefill(stg, compute_stream);
    return sv;
}

KvResident::StageView KvResident::stage_prefill_dense(int layer, const int32_t* block_table_dev,
                                                      int num_pages, const void* vram_k,
                                                      const void* vram_v, const void* vram_aux,
                                                      Stream compute_stream) {
    SEPPIA_CHECK(active_ && num_pages > 0 && num_pages <= prefill_stage_pages_,
                 "kv_resident::stage_prefill_dense: invalid page count");
    wait_d2h_on_compute(compute_stream);
    const int b = stage_buf_idx_ & 1;
    stage_buf_idx_ ^= 1;
    const StageView& sv = stage_views_[b];
    kernels::attn::KvResidentStagePrefill stg{
        .hpids = block_table_dev,
        .num_pages = num_pages,
        .res_table = map(layer).page_table,
        .reserved_max_pages = max_pages_,
        .d_chunks = d_chunks_dev_,
        .slab_pages = mirror_.slab_pages(),
    };
    build_stage_runs(mirror_.layer_layout(layer), vram_k, vram_v, vram_aux, sv.k, sv.v, sv.aux, stg);
    kernels::attn::kv_resident_stage_prefill(stg, compute_stream);
    return sv;
}

std::span<const int32_t> KvResident::plan_sparse_prefill_spans(
    int layer, int pos0, int num_rows, const int32_t* selected_blocks, int top_blocks,
    int max_pages, int row_align, Stream compute_stream) {
    SEPPIA_CHECK(active_ && num_rows > 0 && top_blocks > 0 && selected_blocks != nullptr,
                 "kv_resident::plan_sparse_prefill_spans: invalid args");
    auto* const host_buf = reinterpret_cast<int32_t*>(plan_stage_.data());
    const int max_span_pages = std::min(resident_pages_, map(layer).max_misses);
    const int page_tokens = page_tokens_;
    const int sbt = layer_sparse_block_tokens(layer);
    const int seq_pages = std::min(max_pages, math::ceil_div(pos0 + num_rows, page_tokens));
    const std::int64_t worst_pages =
        static_cast<std::int64_t>(num_rows) * (static_cast<std::int64_t>(top_blocks) + 2);
    if (seq_pages <= max_span_pages || worst_pages <= static_cast<std::int64_t>(max_span_pages)) {
        host_buf[0] = 1;
        host_buf[1] = num_rows;
        return {host_buf + 1, 1};
    }

    const int max_out = kernels::attn::k_kv_resident_max_plan_spans;
    SEPPIA_CHECK(num_rows <= max_out,
                 "kv_resident::plan_sparse_prefill_spans: num_rows exceeds max_out");
    if (seq_pages > kernels::attn::k_kv_resident_plan_max_pages) {
        const int step = std::max(1, max_span_pages / (top_blocks + 2));
        int count = 0;
        for (int off = 0; off < num_rows; off += step) {
            host_buf[1 + count++] = std::min(num_rows, off + step);
        }
        host_buf[0] = count;
        return {host_buf + 1, static_cast<std::size_t>(count)};
    }

    kernels::attn::kv_resident_plan_prefill_spans(
        {.selected_blocks = selected_blocks,
         .num_rows = num_rows,
         .top_blocks = top_blocks,
         .pos0 = pos0,
         .domain_pages = seq_pages,
         .sparse_block_tokens = sbt,
         .page_tokens = page_tokens,
         .max_span_pages = max_span_pages,
         .row_align = std::max(1, row_align),
         .out_span_ends = plan_dev_ + 1,
         .out_num_spans = plan_dev_,
         .max_out_spans = max_out},
        compute_stream);
    const int copy_ints = 1 + std::min(num_rows, max_out);
    CUDA_CHECK(cudaMemcpyAsync(host_buf, plan_dev_,
                               static_cast<std::size_t>(copy_ints) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, compute_stream));
    plan_ev_.record(compute_stream);
    cuda::sync_stage(plan_ev_);
    const int num_spans = std::clamp(static_cast<int>(host_buf[0]), 1, std::min(num_rows, max_out));
    return {host_buf + 1, static_cast<std::size_t>(num_spans)};
}

void KvResident::measure_prefill_stage(int layer, nn::Ctx& c) const {
    const int cap_pages = transient_stage_cap_pages(layer, k_transient_prefill_stage_budget_bytes);
    if (cap_pages > 0) {
        auto stg_sc = c.scope();
        (void)c.alloc_ws(transient_stage_bytes(layer, cap_pages));
    }
}

void KvResident::run_prefill_staged(
    int layer, int pos0, int num_rows, int kv_len, const int32_t* block_table_dev, int max_pages,
    const int32_t* selected_blocks, int top_blocks, int budget_tokens, void* vram_k, void* vram_v,
    void* vram_aux, nn::Ctx& c, const std::function<void(const KvResidentPrefillSlice&)>& attn_fn,
    bool allow_transient_stage) {
    SEPPIA_CHECK(active_ && block_table_dev != nullptr && num_rows > 0 &&
                     static_cast<bool>(attn_fn),
                 "kv_resident::run_prefill_staged: invalid args");
    const int pt = page_tokens_;
    const int seq_pages = math::ceil_div(kv_len, pt);
    const int stage_cap =
        allow_transient_stage
            ? transient_stage_cap_pages(layer, k_transient_prefill_stage_budget_bytes)
            : 0;
    if (seq_pages > 0 && seq_pages <= stage_cap) {
        auto stg_sc = c.scope();
        auto stg_ws = c.alloc_ws(transient_stage_bytes(layer, seq_pages));
        const StageView sv = stage_prefill_into_scratch(layer, block_table_dev, seq_pages, vram_k,
                                                        vram_v, vram_aux, stg_ws.data, stg_ws.bytes,
                                                        c.stream);
        attn_fn(KvResidentPrefillSlice{
            .row_offset = 0,
            .num_rows = num_rows,
            .k_cache = sv.k,
            .v_cache = sv.v,
            .aux_cache = sv.aux,
            .res_table = nullptr,
            .res_table_pages = 0,
            .is_linear_staged = true,
            .is_dense_prefix = false,
        });
        return;
    }

    const bool use_sparse = (selected_blocks != nullptr && top_blocks > 0);
    const int sbt = layer_sparse_block_tokens(layer);
    const int dense_limit = use_sparse ? std::max(budget_tokens, top_blocks * sbt) : 0;
    const int dense_prefix =
        use_sparse ? std::clamp(dense_limit - pos0, 0, num_rows) : num_rows;
    if (dense_prefix > 0) {
        const int dense_kv_len = pos0 + dense_prefix;
        const int dense_pages = math::ceil_div(dense_kv_len, pt);
        if (dense_pages <= prefill_stage_pages_) {
            const StageView sv = stage_prefill_dense(layer, block_table_dev, dense_pages, vram_k,
                                                     vram_v, vram_aux, c.stream);
            attn_fn(KvResidentPrefillSlice{
                .row_offset = 0,
                .num_rows = dense_prefix,
                .k_cache = sv.k,
                .v_cache = sv.v,
                .aux_cache = sv.aux,
                .res_table = nullptr,
                .res_table_pages = 0,
                .is_linear_staged = true,
                .is_dense_prefix = true,
            });
        } else {
            resolve_and_copy_solo(layer, pos0, dense_prefix, block_table_dev, max_pages, nullptr, 0,
                                  false, vram_k, vram_v, vram_aux, c.stream);
            attn_fn(KvResidentPrefillSlice{
                .row_offset = 0,
                .num_rows = dense_prefix,
                .k_cache = vram_k,
                .v_cache = vram_v,
                .aux_cache = vram_aux,
                .res_table = res_table(layer),
                .res_table_pages = max_pages_,
                .is_linear_staged = false,
                .is_dense_prefix = true,
            });
        }
    }

    if (dense_prefix < num_rows) {
        const int max_plan = kernels::attn::k_kv_resident_max_plan_spans;
        for (int base = dense_prefix; base < num_rows; base += max_plan) {
            const int slice_rows = std::min(max_plan, num_rows - base);
            const int32_t* const slice_sel =
                selected_blocks +
                static_cast<std::size_t>(base) * static_cast<std::size_t>(top_blocks);
            const std::span<const int32_t> span_ends = plan_sparse_prefill_spans(
                layer, pos0 + base, slice_rows, slice_sel, top_blocks, max_pages, 8, c.stream);
            int prev_end = 0;
            for (int32_t end_row : span_ends) {
                const int off = base + prev_end;
                const int step = end_row - prev_end;
                prev_end = end_row;
                if (step <= 0) continue;
                const int32_t* const sub_sel =
                    selected_blocks +
                    static_cast<std::size_t>(off) * static_cast<std::size_t>(top_blocks);
                resolve_and_copy_solo(layer, pos0 + off, step, block_table_dev, max_pages, sub_sel,
                                      top_blocks, false, vram_k, vram_v, vram_aux, c.stream);
                attn_fn(KvResidentPrefillSlice{
                    .row_offset = off,
                    .num_rows = step,
                    .k_cache = vram_k,
                    .v_cache = vram_v,
                    .aux_cache = vram_aux,
                    .res_table = res_table(layer),
                    .res_table_pages = max_pages_,
                    .is_linear_staged = false,
                    .is_dense_prefix = false,
                });
            }
        }
    }
}

void KvResident::run_prefill(int layer, const kernels::attn::GqaPrefill& pf, void* vram_k,
                             void* vram_v, void* vram_aux, nn::Ctx& c,
                             bool allow_transient_stage) {
    SEPPIA_CHECK(active_ && pf.block_table != nullptr && pf.pos_dev == nullptr,
                 "kv_resident::run_prefill: invalid args");
    const int q_dim = pf.shape.q_heads * pf.shape.head_dim;
    const int gate_rs = pf.gate_row_stride;
    run_prefill_staged(
        layer, pf.pos0, pf.tokens, pf.kv_len, pf.block_table, pf.max_pages, pf.selected_blocks,
        pf.top_blocks, pf.budget_tokens, vram_k, vram_v, vram_aux, c,
        [&](const KvResidentPrefillSlice& slice) {
            kernels::attn::GqaPrefill spf = pf;
            spf.q = static_cast<const uint16_t*>(pf.q) +
                    static_cast<std::size_t>(slice.row_offset) * static_cast<std::size_t>(q_dim);
            spf.gate = pf.gate != nullptr
                           ? (static_cast<const uint16_t*>(pf.gate) +
                              static_cast<std::size_t>(slice.row_offset) *
                                  static_cast<std::size_t>(gate_rs))
                           : nullptr;
            spf.out = static_cast<uint16_t*>(pf.out) +
                      static_cast<std::size_t>(slice.row_offset) * static_cast<std::size_t>(q_dim);
            spf.tokens = slice.num_rows;
            spf.pos0 = pf.pos0 + slice.row_offset;
            spf.kv_len = pf.pos0 + slice.row_offset + slice.num_rows;
            spf.k_cache = slice.k_cache;
            spf.v_cache = slice.v_cache;
            spf.aux_cache = slice.aux_cache;
            if (slice.is_linear_staged) {
                spf.block_table = nullptr;
                spf.max_pages = 0;
                spf.k_page_stride_bytes = 0;
                spf.v_page_stride_bytes = 0;
                spf.aux_page_stride_bytes = 0;
                spf.res_table = nullptr;
                spf.res_table_pages = 0;
            } else {
                spf.res_table = slice.res_table;
                spf.res_table_pages = slice.res_table_pages;
            }
            if (slice.is_dense_prefix) {
                spf.selected_blocks = nullptr;
                spf.top_blocks = 0;
            } else if (!slice.is_linear_staged && pf.selected_blocks != nullptr) {
                spf.selected_blocks = pf.selected_blocks +
                                      static_cast<std::size_t>(slice.row_offset) *
                                          static_cast<std::size_t>(pf.top_blocks);
            }
            kernels::attn::gqa_prefill(spf, c.stream);
        },
        allow_transient_stage);
}

void KvResident::copy_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages,
                            Stream compute_stream) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "kv_resident::copy_pages: size mismatch");
    if (!active_ || dst_pages.empty()) return;
    int max_pid = 0;
    for (int32_t p : dst_pages) {
        SEPPIA_CHECK(p >= 0 && p < max_pages_, "kv_resident::copy_pages: dst page out of bounds");
        max_pid = std::max(max_pid, static_cast<int>(p));
    }
    for (int32_t p : src_pages) {
        SEPPIA_CHECK(p >= 0 && p < max_pages_, "kv_resident::copy_pages: src page out of bounds");
        max_pid = std::max(max_pid, static_cast<int>(p));
    }
    drain_d2h_host();
    cuda::sync_download(compute_stream);
    ensure_pages(max_pid + 1, compute_stream);
    const int nl = num_layers();
    for (int f = 0; f < nl; ++f) {
        const KvResidentLayerLayout& lay = mirror_.layer_layout(f);
        for (std::size_t i = 0; i < dst_pages.size(); ++i) {
            const int32_t dst_pid = dst_pages[i];
            const int32_t src_pid = src_pages[i];
            if (dst_pid == src_pid) continue;
            if (lay.k_page_stride_bytes > 0) {
                std::memcpy(mirror_.host_k_ptr(f, dst_pid), mirror_.host_k_ptr(f, src_pid),
                            lay.k_page_stride_bytes);
            }
            if (lay.v_page_stride_bytes > 0) {
                std::memcpy(mirror_.host_v_ptr(f, dst_pid), mirror_.host_v_ptr(f, src_pid),
                            lay.v_page_stride_bytes);
            }
            if (lay.aux_page_stride_bytes > 0) {
                std::memcpy(mirror_.host_aux_ptr(f, dst_pid), mirror_.host_aux_ptr(f, src_pid),
                            lay.aux_page_stride_bytes);
            }
        }
    }
    invalidate_pages(dst_pages, compute_stream);
}

std::size_t KvResident::host_pages_bytes(std::span<const int32_t> page_ids) const {
    if (!active_ || page_ids.empty()) return 0;
    std::size_t total = 0;
    const int nl = num_layers();
    for (int f = 0; f < nl; ++f) {
        total += page_ids.size() * mirror_.layer_layout(f).page_bytes();
    }
    return total;
}

template <class CopyFn>
std::size_t KvResident::visit_host_page_slice(std::span<const int32_t> page_ids,
                                              std::size_t offset_bytes, std::size_t len_bytes,
                                              CopyFn&& copy_fn) const {
    std::size_t cursor = 0;
    std::size_t moved = 0;
    const std::size_t req_end = offset_bytes + len_bytes;
    auto visit_plane = [&](std::byte* ptr, std::size_t stride) {
        const std::size_t seg_end = cursor + stride;
        if (seg_end > offset_bytes && cursor < req_end) {
            const std::size_t lo = std::max(cursor, offset_bytes);
            const std::size_t hi = std::min(seg_end, req_end);
            const std::size_t n = hi - lo;
            copy_fn(ptr + (lo - cursor), moved, n);
            moved += n;
        }
        cursor = seg_end;
    };
    const int nl = num_layers();
    for (int f = 0; f < nl; ++f) {
        const KvResidentLayerLayout& lay = mirror_.layer_layout(f);
        if (lay.k_page_stride_bytes > 0) {
            for (int32_t pid : page_ids) {
                visit_plane(mirror_.host_k_ptr(f, pid), lay.k_page_stride_bytes);
            }
        }
        if (lay.v_page_stride_bytes > 0) {
            for (int32_t pid : page_ids) {
                visit_plane(mirror_.host_v_ptr(f, pid), lay.v_page_stride_bytes);
            }
        }
        if (lay.aux_page_stride_bytes > 0) {
            for (int32_t pid : page_ids) {
                visit_plane(mirror_.host_aux_ptr(f, pid), lay.aux_page_stride_bytes);
            }
        }
    }
    return moved;
}

void KvResident::pack_host_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                                 std::size_t len_bytes, std::byte* dst) const {
    if (!active_ || len_bytes == 0 || page_ids.empty()) return;
    SEPPIA_CHECK(dst != nullptr, "kv_resident::pack_host_pages: null dst");
    const std::size_t written = visit_host_page_slice(
        page_ids, offset_bytes, len_bytes,
        [dst](const std::byte* ptr, std::size_t off, std::size_t n) {
            std::memcpy(dst + off, ptr, n);
        });
    SEPPIA_CHECK(written == len_bytes, "kv_resident::pack_host_pages: truncated copy");
}

void KvResident::unpack_host_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                                   std::size_t len_bytes, const std::byte* src,
                                   Stream compute_stream) {
    if (!active_ || len_bytes == 0 || page_ids.empty()) return;
    SEPPIA_CHECK(src != nullptr, "kv_resident::unpack_host_pages: null src");
    if (offset_bytes == 0) {
        int max_pid = 0;
        for (int32_t p : page_ids) max_pid = std::max(max_pid, static_cast<int>(p));
        ensure_pages(max_pid + 1, compute_stream);
    }
    const std::size_t consumed = visit_host_page_slice(
        page_ids, offset_bytes, len_bytes,
        [src](std::byte* ptr, std::size_t off, std::size_t n) {
            std::memcpy(ptr, src + off, n);
        });
    SEPPIA_CHECK(consumed == len_bytes, "kv_resident::unpack_host_pages: truncated copy");
}

void KvResident::poll_stats(Stream compute_stream) noexcept {
    if (!active_ || maps_.empty() || !stats_stage_.data()) return;
    const int nl = num_layers();
    auto* host_buf = reinterpret_cast<uint64_t*>(stats_stage_.data());
    if (stats_copy_pending_) {
        if (cudaEventQuery(stats_ev_.get()) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t overflows = 0;
        for (int f = 0; f < nl; ++f) {
            const std::size_t base = static_cast<std::size_t>(f) * 3u;
            hits += host_buf[base];
            misses += host_buf[base + 1u];
            overflows += host_buf[base + 2u];
        }
        cached_hits_.store(hits, std::memory_order_relaxed);
        cached_misses_.store(misses, std::memory_order_relaxed);
        if (overflows > last_overflows_) {
            last_overflows_ = overflows;
            try {
                perf::state().note("kv_resident_overflow",
                                   "kv_resident: resident pool overflowed; pages dropped");
            } catch (...) {
            }
        }
        stats_copy_pending_ = false;
    }
    bool any_stats_queued = false;
    for (int f = 0; f < nl; ++f) {
        const auto& m = maps_[static_cast<std::size_t>(f)];
        if (cudaMemcpyAsync(host_buf + static_cast<std::size_t>(f) * 3u, m.hit_count,
                            3u * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                            compute_stream) != cudaSuccess) {
            (void)cudaGetLastError();
            if (any_stats_queued) {
                if (cudaEventRecord(stats_ev_.get(), compute_stream) == cudaSuccess) {
                    stats_copy_pending_ = true;
                } else {
                    (void)cudaGetLastError();
                    cuda::drain_teardown(compute_stream);
                }
            }
            return;
        }
        any_stats_queued = true;
    }
    if (cudaEventRecord(stats_ev_.get(), compute_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        if (any_stats_queued) cuda::drain_teardown(compute_stream);
        return;
    }
    stats_copy_pending_ = true;
}

KvResidentStats KvResident::cached_stats() const noexcept {
    KvResidentStats out{};
    if (!active_) return out;
    out.is_active = true;
    out.resident_pages = resident_pages_;
    out.hits = cached_hits_.load(std::memory_order_relaxed);
    out.misses = cached_misses_.load(std::memory_order_relaxed);
    const uint64_t total = out.hits + out.misses;
    out.hit_pct =
        total > 0 ? (100.0 * static_cast<double>(out.hits) / static_cast<double>(total)) : 100.0;
    return out;
}

}  // namespace seppia::model

namespace seppia::models::detail {

std::optional<cuda::PinnedHost> default_try_pin_silent(std::size_t bytes,
                                                       std::size_t headroom_bytes,
                                                       std::string* error_out) {
    return cuda::try_pin(bytes, headroom_bytes, error_out, nullptr);
}

model::KvResidentSlab alloc_wsl_kv_slab(std::size_t bytes, std::size_t headroom_bytes,
                                        std::vector<KvSlabStorage>& slabs, WslPinSlabFn pin_fn) {
    std::string pin_err;
    auto pinned = pin_fn ? pin_fn(bytes, headroom_bytes, &pin_err)
                         : default_try_pin_silent(bytes, headroom_bytes, &pin_err);
    if (pinned.has_value() && pinned->is_pinned() && pinned->device_ptr() != nullptr) {
        model::KvResidentSlab out{
            .host_ptr = pinned->data(),
            .device_addr = reinterpret_cast<std::uint64_t>(pinned->device_ptr()),
            .bytes = pinned->bytes(),
        };
        slabs.emplace_back(std::move(*pinned));
        return out;
    }
    pinned.reset();
    cuda::MappedHost host(bytes, headroom_bytes);
    model::KvResidentSlab out{
        .host_ptr = static_cast<std::byte*>(host.data()),
        .device_addr = reinterpret_cast<std::uint64_t>(host.device_ptr()),
        .bytes = host.bytes(),
    };
    slabs.emplace_back(std::move(host));
    perf::state().note("kv_resident_wsl_mapped_fallback",
                       "kv_resident: WSL2 try_pin unavailable; fell back to MappedHost");
    return out;
}

}  // namespace seppia::models::detail
