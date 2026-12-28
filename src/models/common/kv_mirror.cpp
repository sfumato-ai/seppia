#include "models/common/kv_mirror.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace seppia::model {
namespace {

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* msg) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(msg);
    }
    return a * b;
}

std::size_t checked_add_size(std::size_t a, std::size_t b, const char* msg) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(msg);
    }
    return a + b;
}

std::size_t checked_align_up(std::size_t value, std::size_t align_bytes, const char* msg) {
    if (align_bytes <= 1) return value;
    const std::size_t rem = value % align_bytes;
    if (rem == 0) return value;
    return checked_add_size(value, align_bytes - rem, msg);
}

}  // namespace

KvMirrorLayout plan_kv_mirror_layout(int max_pages, std::span<const KvResidentPlaneSpec> planes,
                                        int slab_pages, std::size_t plane_align_bytes) {
    SEPPIA_CHECK(slab_pages > 0, "kv_mirror: slab_pages must be positive");
    SEPPIA_CHECK(max_pages > 0, "kv_mirror: max_pages must be positive");
    SEPPIA_CHECK(plane_align_bytes > 0 && (plane_align_bytes & (plane_align_bytes - 1)) == 0,
                 "kv_mirror: plane_align_bytes must be a power of two");
    SEPPIA_CHECK(!planes.empty(), "kv_mirror: at least one attention layer is required");

    KvMirrorLayout out{};
    out.slab_pages = slab_pages;
    out.max_pages = max_pages;
    out.max_slabs = static_cast<int>(vram::kv_resident_slab_count(
        static_cast<std::size_t>(max_pages), static_cast<std::size_t>(slab_pages)));
    out.layers.reserve(planes.size());

    const auto pages_u = static_cast<std::size_t>(slab_pages);
    std::size_t cursor = 0;

    for (const KvResidentPlaneSpec& spec : planes) {
        SEPPIA_CHECK(spec.k_page_stride_bytes > 0, "kv_mirror: k page stride must be positive");
        SEPPIA_CHECK(spec.sparse_block_tokens >= 0,
                     "kv_mirror: sparse_block_tokens must be non-negative");

        KvResidentLayerLayout lay{};
        lay.k_page_stride_bytes = spec.k_page_stride_bytes;
        lay.v_page_stride_bytes = spec.v_page_stride_bytes;
        lay.aux_page_stride_bytes = spec.aux_page_stride_bytes;
        lay.sparse_block_tokens = spec.sparse_block_tokens;

        cursor = checked_align_up(cursor, plane_align_bytes, "kv_mirror: k plane offset overflow");
        lay.k_slab_offset_bytes = cursor;
        cursor = checked_add_size(
            cursor,
            checked_mul_size(pages_u, spec.k_page_stride_bytes, "kv_mirror: k plane size overflow"),
            "kv_mirror: slab offset overflow after k");

        if (spec.v_page_stride_bytes > 0) {
            cursor =
                checked_align_up(cursor, plane_align_bytes, "kv_mirror: v plane offset overflow");
            lay.v_slab_offset_bytes = cursor;
            cursor = checked_add_size(
                cursor,
                checked_mul_size(pages_u, spec.v_page_stride_bytes,
                                 "kv_mirror: v plane size overflow"),
                "kv_mirror: slab offset overflow after v");
        }

        if (spec.aux_page_stride_bytes > 0) {
            cursor =
                checked_align_up(cursor, plane_align_bytes, "kv_mirror: aux plane offset overflow");
            lay.aux_slab_offset_bytes = cursor;
            cursor = checked_add_size(
                cursor,
                checked_mul_size(pages_u, spec.aux_page_stride_bytes,
                                 "kv_mirror: aux plane size overflow"),
                "kv_mirror: slab offset overflow after aux");
        }

        out.layers.push_back(lay);
    }

    out.slab_bytes =
        checked_align_up(cursor, plane_align_bytes, "kv_mirror: total slab bytes overflow");
    SEPPIA_CHECK(out.slab_bytes > 0, "kv_mirror: slab_bytes must be positive");
    return out;
}

KvMirror::KvMirror(int max_pages, std::span<const KvResidentPlaneSpec> planes, int slab_pages,
                   std::size_t plane_align_bytes)
    : layout_(plan_kv_mirror_layout(max_pages, planes, slab_pages, plane_align_bytes)) {}

KvMirror::KvMirror(KvMirror&& other) noexcept
    : layout_(std::move(other.layout_)),
      sync_(std::move(other.sync_)),
      slabs_(std::move(other.slabs_)),
      device_addrs_(std::move(other.device_addrs_)) {
    other.layout_ = {};
    if (!sync_) sync_ = std::make_unique<SyncState>();
}

KvMirror& KvMirror::operator=(KvMirror&& other) noexcept {
    if (this != &other) {
        reset();
        layout_ = std::move(other.layout_);
        sync_ = std::move(other.sync_);
        slabs_ = std::move(other.slabs_);
        device_addrs_ = std::move(other.device_addrs_);
        other.layout_ = {};
        if (!sync_) sync_ = std::make_unique<SyncState>();
    }
    return *this;
}

KvSlabGrowPlan KvMirror::admit_grow(int target_pages) {
    SEPPIA_CHECK(sync_ != nullptr, "kv_mirror: moved-from instance");
    SEPPIA_CHECK(target_pages >= 0 && target_pages <= layout_.max_pages,
                 "kv_mirror: target_pages out of bounds");
    if (target_pages == 0) return {};

    std::unique_lock lock(sync_->mu);
    sync_->cv.wait(lock, [&] { return !sync_->growing; });

    const int need_slabs = math::ceil_div(target_pages, layout_.slab_pages);
    const int have_slabs = static_cast<int>(slabs_.size());
    if (need_slabs <= have_slabs) {
        return KvSlabGrowPlan{have_slabs, 0, layout_.slab_bytes};
    }

    sync_->growing = true;
    return KvSlabGrowPlan{have_slabs, need_slabs - have_slabs, layout_.slab_bytes};
}

void KvMirror::commit_grow(std::span<const KvSlab> added) {
    SEPPIA_CHECK(sync_ != nullptr, "kv_mirror: moved-from instance");
    struct GrowReleaseGuard {
        SyncState* sync = nullptr;
        bool active = true;
        ~GrowReleaseGuard() noexcept {
            if (!active || sync == nullptr) return;
            {
                std::lock_guard lock(sync->mu);
                sync->growing = false;
            }
            sync->cv.notify_all();
        }
    } release_guard{sync_.get(), true};

    for (const KvSlab& slab : added) {
        if (slab.host_ptr == nullptr || slab.device_addr == 0 || slab.bytes < layout_.slab_bytes) {
            throw std::runtime_error(
                "kv_mirror: invalid slab descriptor (null host pointer, null device address, or "
                "insufficient slab size)");
        }
    }
    {
        std::lock_guard lock(sync_->mu);
        SEPPIA_CHECK(sync_->growing, "kv_mirror: commit_grow without active admit_grow");
        const std::size_t next_count = slabs_.size() + added.size();
        SEPPIA_CHECK(next_count <= static_cast<std::size_t>(layout_.max_slabs),
                     "kv_mirror: commit_grow exceeds max_slabs");
        slabs_.reserve(next_count);
        device_addrs_.reserve(next_count);
        for (const KvSlab& slab : added) {
            slabs_.push_back(slab);
            device_addrs_.push_back(slab.device_addr);
        }
        sync_->growing = false;
        release_guard.active = false;
    }
    sync_->cv.notify_all();
}

void KvMirror::rollback_grow() noexcept {
    if (!sync_) return;
    {
        std::lock_guard lock(sync_->mu);
        sync_->growing = false;
    }
    sync_->cv.notify_all();
}

void KvMirror::reset() noexcept {
    if (!sync_) return;
    {
        std::lock_guard lock(sync_->mu);
        slabs_.clear();
        device_addrs_.clear();
        sync_->growing = false;
    }
    sync_->cv.notify_all();
}

const KvResidentLayerLayout& KvMirror::layer_layout(int layer) const {
    SEPPIA_CHECK(layer >= 0 && layer < static_cast<int>(layout_.layers.size()),
                 "kv_mirror: layer index out of bounds");
    return layout_.layers[static_cast<std::size_t>(layer)];
}

int KvMirror::slab_count() const noexcept {
    if (!sync_) return 0;
    std::lock_guard lock(sync_->mu);
    return static_cast<int>(slabs_.size());
}

int KvMirror::mapped_pages() const noexcept {
    if (!sync_) return 0;
    std::lock_guard lock(sync_->mu);
    const int raw = static_cast<int>(slabs_.size()) * layout_.slab_pages;
    return std::min(raw, layout_.max_pages);
}

std::size_t KvMirror::total_pinned_bytes() const noexcept {
    if (!sync_) return 0;
    std::lock_guard lock(sync_->mu);
    std::size_t total = 0;
    for (const KvSlab& slab : slabs_) total += slab.bytes;
    return total;
}

std::vector<std::uint64_t> KvMirror::device_addrs_snapshot() const {
    if (!sync_) return {};
    std::lock_guard lock(sync_->mu);
    return device_addrs_;
}

std::byte* KvMirror::host_plane_ptr(int layer, int hpid, PlaneKind kind) const {
    SEPPIA_CHECK(sync_ != nullptr, "kv_mirror: moved-from instance");
    const KvResidentLayerLayout& lay = layer_layout(layer);
    if (kind == PlaneKind::v && lay.v_page_stride_bytes == 0) return nullptr;
    if (kind == PlaneKind::aux && lay.aux_page_stride_bytes == 0) return nullptr;
    SEPPIA_CHECK(hpid >= 0 && hpid < layout_.max_pages, "kv_mirror: hpid out of bounds");

    const int s_idx = slab_index(hpid);
    const int p_in_slab = page_in_slab(hpid);

    std::lock_guard lock(sync_->mu);
    SEPPIA_CHECK(s_idx >= 0 && s_idx < static_cast<int>(slabs_.size()),
                 "kv_mirror: slab not yet mapped for hpid");
    std::byte* const base = slabs_[static_cast<std::size_t>(s_idx)].host_ptr;
    const std::size_t p_u = static_cast<std::size_t>(p_in_slab);

    switch (kind) {
        case PlaneKind::k: return base + lay.k_slab_offset_bytes + p_u * lay.k_page_stride_bytes;
        case PlaneKind::v: return base + lay.v_slab_offset_bytes + p_u * lay.v_page_stride_bytes;
        case PlaneKind::aux:
            return base + lay.aux_slab_offset_bytes + p_u * lay.aux_page_stride_bytes;
    }
    SEPPIA_UNREACHABLE();
}

std::byte* KvMirror::host_k_ptr(int layer, int hpid) const {
    return host_plane_ptr(layer, hpid, PlaneKind::k);
}

std::byte* KvMirror::host_v_ptr(int layer, int hpid) const {
    return host_plane_ptr(layer, hpid, PlaneKind::v);
}

std::byte* KvMirror::host_aux_ptr(int layer, int hpid) const {
    return host_plane_ptr(layer, hpid, PlaneKind::aux);
}

}  // namespace seppia::model
