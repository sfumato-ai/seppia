#include "models/common/kv_resident_host.h"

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

KvResidentMirrorLayout compute_kv_resident_layout(const KvResidentMirrorConfig& config,
                                                  std::span<const KvResidentPlaneSpec> planes) {
    SEPPIA_CHECK(config.slab_pages > 0, "kv_resident: slab_pages must be positive");
    SEPPIA_CHECK(config.max_pages > 0, "kv_resident: max_pages must be positive");
    SEPPIA_CHECK(config.plane_align_bytes > 0 &&
                     (config.plane_align_bytes & (config.plane_align_bytes - 1)) == 0,
                 "kv_resident: plane_align_bytes must be a power of two");
    SEPPIA_CHECK(!planes.empty(), "kv_resident: at least one attention layer is required");

    KvResidentMirrorLayout out{};
    out.slab_pages = config.slab_pages;
    out.max_pages = config.max_pages;
    out.max_slabs = static_cast<int>(vram::kv_resident_slab_count(
        static_cast<std::size_t>(config.max_pages), static_cast<std::size_t>(config.slab_pages)));
    out.layers.reserve(planes.size());

    const auto pages_u = static_cast<std::size_t>(config.slab_pages);
    std::size_t cursor = 0;

    for (const KvResidentPlaneSpec& spec : planes) {
        SEPPIA_CHECK(spec.k_page_stride_bytes > 0, "kv_resident: k page stride must be positive");
        SEPPIA_CHECK(spec.sparse_block_tokens >= 0,
                     "kv_resident: sparse_block_tokens must be non-negative");

        KvResidentLayerLayout lay{};
        lay.k_page_stride_bytes = spec.k_page_stride_bytes;
        lay.v_page_stride_bytes = spec.v_page_stride_bytes;
        lay.aux_page_stride_bytes = spec.aux_page_stride_bytes;
        lay.sparse_block_tokens = spec.sparse_block_tokens;

        cursor = checked_align_up(cursor, config.plane_align_bytes,
                                  "kv_resident: k plane offset overflow");
        lay.k_slab_offset_bytes = cursor;
        cursor = checked_add_size(
            cursor, checked_mul_size(pages_u, spec.k_page_stride_bytes,
                                     "kv_resident: k plane size overflow"),
            "kv_resident: slab offset overflow after k");

        if (spec.v_page_stride_bytes > 0) {
            cursor = checked_align_up(cursor, config.plane_align_bytes,
                                      "kv_resident: v plane offset overflow");
            lay.v_slab_offset_bytes = cursor;
            cursor = checked_add_size(
                cursor, checked_mul_size(pages_u, spec.v_page_stride_bytes,
                                         "kv_resident: v plane size overflow"),
                "kv_resident: slab offset overflow after v");
        }

        if (spec.aux_page_stride_bytes > 0) {
            cursor = checked_align_up(cursor, config.plane_align_bytes,
                                      "kv_resident: aux plane offset overflow");
            lay.aux_slab_offset_bytes = cursor;
            cursor = checked_add_size(
                cursor, checked_mul_size(pages_u, spec.aux_page_stride_bytes,
                                         "kv_resident: aux plane size overflow"),
                "kv_resident: slab offset overflow after aux");
        }

        out.layers.push_back(lay);
    }

    out.slab_bytes = checked_align_up(cursor, config.plane_align_bytes,
                                      "kv_resident: total slab bytes overflow");
    SEPPIA_CHECK(out.slab_bytes > 0, "kv_resident: slab_bytes must be positive");
    return out;
}

KvResidentMirrorCore::KvResidentMirrorCore(const KvResidentMirrorConfig& config,
                                           std::span<const KvResidentPlaneSpec> planes,
                                           KvResidentSlabOps ops)
    : layout_(compute_kv_resident_layout(config, planes)), ops_(std::move(ops)) {
    SEPPIA_CHECK(static_cast<bool>(ops_.alloc_slab) && static_cast<bool>(ops_.free_slab),
                 "kv_resident: alloc_slab and free_slab callbacks are required");
    if (ops_.reserve_pin) {
        SEPPIA_CHECK(static_cast<bool>(ops_.release_pin),
                     "kv_resident: release_pin callback is required when reserve_pin is set");
    }
}

KvResidentMirrorCore::~KvResidentMirrorCore() noexcept { reset(); }

KvResidentMirrorCore::KvResidentMirrorCore(KvResidentMirrorCore&& other) noexcept
    : layout_(std::move(other.layout_)),
      ops_(std::move(other.ops_)),
      mu_(std::move(other.mu_)),
      slabs_(std::move(other.slabs_)),
      device_addrs_(std::move(other.device_addrs_)) {
    if (!mu_) mu_ = std::make_unique<std::mutex>();
}

KvResidentMirrorCore& KvResidentMirrorCore::operator=(KvResidentMirrorCore&& other) noexcept {
    if (this != &other) {
        reset();
        layout_ = std::move(other.layout_);
        ops_ = std::move(other.ops_);
        mu_ = std::move(other.mu_);
        slabs_ = std::move(other.slabs_);
        device_addrs_ = std::move(other.device_addrs_);
        if (!mu_) mu_ = std::make_unique<std::mutex>();
    }
    return *this;
}

void KvResidentMirrorCore::release_slab_noexcept(KvResidentSlab& slab) noexcept {
    if (slab.host_ptr != nullptr && ops_.free_slab) {
        try {
            ops_.free_slab(slab);
        } catch (...) {
        }
    }
    slab.host_ptr = nullptr;
    slab.device_addr = 0;
    slab.bytes = 0;
    if (slab.grant.active && ops_.release_pin) {
        try {
            ops_.release_pin(slab.grant);
        } catch (...) {
        }
    }
    slab.grant = {};
}

int KvResidentMirrorCore::ensure_pages(int target_pages, Stream stream) {
    SEPPIA_CHECK(target_pages >= 0 && target_pages <= layout_.max_pages,
                 "kv_resident: target_pages out of bounds");
    if (target_pages == 0) return 0;

    std::lock_guard lock(*mu_);
    const int need_slabs = math::ceil_div(target_pages, layout_.slab_pages);
    const int have_slabs = static_cast<int>(slabs_.size());
    if (need_slabs <= have_slabs) return 0;

    const int add_slabs = need_slabs - have_slabs;
    std::vector<KvResidentSlab> staged;
    std::vector<std::uint64_t> staged_addrs;
    staged.reserve(static_cast<std::size_t>(add_slabs));
    staged_addrs.reserve(static_cast<std::size_t>(add_slabs));

    struct StageRollback {
        KvResidentMirrorCore* self = nullptr;
        std::vector<KvResidentSlab>* staged_slabs = nullptr;
        bool committed = false;

        ~StageRollback() noexcept {
            if (committed) return;
            for (std::size_t i = staged_slabs->size(); i > 0; --i) {
                self->release_slab_noexcept((*staged_slabs)[i - 1]);
            }
        }
    } rollback{this, &staged, false};

    for (int i = 0; i < add_slabs; ++i) {
        KvResidentPinGrant grant{};
        if (ops_.reserve_pin) {
            grant = ops_.reserve_pin(layout_.slab_bytes);
            grant.active = true;
            if (grant.bytes == 0) grant.bytes = layout_.slab_bytes;
        }

        struct GrantGuard {
            KvResidentSlabOps* ops = nullptr;
            KvResidentPinGrant* grant = nullptr;
            bool transferred = false;

            ~GrantGuard() noexcept {
                if (!transferred && grant->active && ops->release_pin) {
                    ops->release_pin(*grant);
                    *grant = {};
                }
            }
        } grant_guard{&ops_, &grant, false};

        KvResidentSlab slab = ops_.alloc_slab(layout_.slab_bytes);
        if (slab.host_ptr == nullptr || slab.device_addr == 0 || slab.bytes < layout_.slab_bytes) {
            if (slab.host_ptr != nullptr && ops_.free_slab) {
                ops_.free_slab(slab);
            }
            throw std::runtime_error(
                "kv_resident: slab allocation failed (null host pointer, null device pointer, or "
                "insufficient slab size)");
        }

        slab.grant = grant;
        grant_guard.transferred = true;
        staged_addrs.push_back(slab.device_addr);
        staged.push_back(slab);
    }

    slabs_.reserve(static_cast<std::size_t>(need_slabs));
    device_addrs_.reserve(static_cast<std::size_t>(need_slabs));

    if (ops_.publish_device_addrs) {
        ops_.publish_device_addrs(have_slabs, staged_addrs, stream);
    }

    for (std::size_t i = 0; i < staged.size(); ++i) {
        slabs_.push_back(staged[i]);
        device_addrs_.push_back(staged_addrs[i]);
    }
    rollback.committed = true;
    return add_slabs;
}

void KvResidentMirrorCore::reset() noexcept {
    if (!mu_) return;
    std::lock_guard lock(*mu_);
    for (std::size_t i = slabs_.size(); i > 0; --i) {
        release_slab_noexcept(slabs_[i - 1]);
    }
    slabs_.clear();
    device_addrs_.clear();
}

const KvResidentLayerLayout& KvResidentMirrorCore::layer_layout(int layer) const {
    SEPPIA_CHECK(layer >= 0 && layer < static_cast<int>(layout_.layers.size()),
                 "kv_resident: layer index out of bounds");
    return layout_.layers[static_cast<std::size_t>(layer)];
}

int KvResidentMirrorCore::slab_count() const noexcept {
    if (!mu_) return 0;
    std::lock_guard lock(*mu_);
    return static_cast<int>(slabs_.size());
}

int KvResidentMirrorCore::mapped_pages() const noexcept {
    if (!mu_) return 0;
    std::lock_guard lock(*mu_);
    const int raw = static_cast<int>(slabs_.size()) * layout_.slab_pages;
    return std::min(raw, layout_.max_pages);
}

std::size_t KvResidentMirrorCore::total_pinned_bytes() const noexcept {
    if (!mu_) return 0;
    std::lock_guard lock(*mu_);
    std::size_t total = 0;
    for (const KvResidentSlab& slab : slabs_) {
        total += slab.grant.active ? slab.grant.bytes : slab.bytes;
    }
    return total;
}

std::vector<std::uint64_t> KvResidentMirrorCore::device_addrs_snapshot() const {
    std::lock_guard lock(*mu_);
    return device_addrs_;
}

std::byte* KvResidentMirrorCore::host_plane_ptr(int layer, int hpid, PlaneKind kind) const {
    const KvResidentLayerLayout& lay = layer_layout(layer);
    if (kind == PlaneKind::v && lay.v_page_stride_bytes == 0) return nullptr;
    if (kind == PlaneKind::aux && lay.aux_page_stride_bytes == 0) return nullptr;
    SEPPIA_CHECK(hpid >= 0 && hpid < layout_.max_pages, "kv_resident: hpid out of bounds");

    const int s_idx = slab_index(hpid);
    const int p_in_slab = page_in_slab(hpid);

    std::lock_guard lock(*mu_);
    SEPPIA_CHECK(s_idx >= 0 && s_idx < static_cast<int>(slabs_.size()),
                 "kv_resident: slab not yet mapped for hpid");
    std::byte* const base = slabs_[static_cast<std::size_t>(s_idx)].host_ptr;
    const std::size_t p_u = static_cast<std::size_t>(p_in_slab);

    switch (kind) {
        case PlaneKind::k:
            return base + lay.k_slab_offset_bytes + p_u * lay.k_page_stride_bytes;
        case PlaneKind::v:
            return base + lay.v_slab_offset_bytes + p_u * lay.v_page_stride_bytes;
        case PlaneKind::aux:
            return base + lay.aux_slab_offset_bytes + p_u * lay.aux_page_stride_bytes;
    }
    SEPPIA_UNREACHABLE();
}

std::byte* KvResidentMirrorCore::host_k_ptr(int layer, int hpid) const {
    return host_plane_ptr(layer, hpid, PlaneKind::k);
}

std::byte* KvResidentMirrorCore::host_v_ptr(int layer, int hpid) const {
    return host_plane_ptr(layer, hpid, PlaneKind::v);
}

std::byte* KvResidentMirrorCore::host_aux_ptr(int layer, int hpid) const {
    return host_plane_ptr(layer, hpid, PlaneKind::aux);
}

}  // namespace seppia::model
