#include "serve/media.h"

#include "core/log.h"
#include "core/math.h"
#include "core/url.h"
#include "engine/kv_pool.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace seppia::serve {

bool fetch_remote_image_bytes(std::string_view uri, std::chrono::steady_clock::time_point deadline,
                              CancelToken cancel, std::vector<uint8_t>& out,
                              std::string& error_out) {
    if (cancel.is_requested()) return false;
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
        error_out = "image URL fetch deadline exceeded";
        return false;
    }
    const auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    url::FetchOptions fetch_options{};
    fetch_options.timeout_ms =
        static_cast<int>(std::clamp<int64_t>(remaining_ms, 1, std::numeric_limits<int>::max()));
    fetch_options.cancel = cancel;
    try {
        url::FetchResult fetched = url::fetch(uri, fetch_options);
        if (cancel.is_requested()) return false;
        out = std::move(fetched.body);
        return true;
    } catch (const std::exception& e) {
        if (cancel.is_requested()) return false;
        if (!log::is_zdr()) log::warn(std::string("serve: image URL fetch rejected: ") + e.what());
        error_out = "failed to fetch image URL";
        return false;
    }
}

namespace {

std::span<const uint8_t> as_bytes(std::string_view text) noexcept {
    return {reinterpret_cast<const uint8_t*>(text.data()), text.size()};
}

}  // namespace

ImageCache::ImageCache(ImageCacheConfig config) noexcept : config_(config) {}

std::size_t ImageCache::KeyHash::operator()(const Key& k) const noexcept {
    uint64_t h = math::splitmix64(static_cast<uint64_t>(k.kind) ^
                                  (static_cast<uint64_t>(k.payload_bytes) << 8) ^
                                  math::splitmix64(k.tenant_ns));
    for (const uint64_t word : k.payload_sha256) {
        h = math::splitmix64(h ^ word);
    }
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.max_tokens)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.max_side_px)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(k.max_pixels));
    h = math::splitmix64(h ^ static_cast<uint64_t>(k.max_decoded_bytes));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.tile_px)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.grid_tile_px)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.grid_row_extra_tokens)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.grid_image_extra_tokens)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.grid_min_pixels)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.grid_max_tokens)));
    h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.grid_max_side_px)));
    h = math::splitmix64(h ^ (static_cast<uint64_t>(k.resize_policy) |
                              (static_cast<uint64_t>(k.alpha_bg) << 8)));
    return static_cast<std::size_t>(h);
}

ImageCache::Key ImageCache::make_key(ImageSourceKind kind, std::span<const uint8_t> payload,
                                     const image::Limits& limits, uint64_t tenant_ns) noexcept {
    return Key{
        .tenant_ns = tenant_ns,
        .kind = kind,
        .payload_sha256 = sha256_bytes(payload),
        .payload_bytes = payload.size(),
        .max_tokens = limits.max_tokens,
        .max_side_px = limits.max_side_px,
        .max_pixels = limits.max_pixels,
        .max_decoded_bytes = limits.max_decoded_bytes,
        .tile_px = limits.tile_px,
        .grid_tile_px = limits.grid.tile_px,
        .grid_row_extra_tokens = limits.grid.row_extra_tokens,
        .grid_image_extra_tokens = limits.grid.image_extra_tokens,
        .grid_min_pixels = limits.grid.min_pixels,
        .grid_max_tokens = limits.grid.max_tokens,
        .grid_max_side_px = limits.grid.max_side_px,
        .resize_policy = limits.grid.resize_policy,
        .alpha_bg = limits.grid.alpha_bg,
    };
}

CachedImage ImageCache::wrap_decoded(image::Image img) {
    CachedImage out{};
    out.width_px = img.width_px;
    out.height_px = img.height_px;
    out.token_count = img.tokens();
    out.pixel_hash = img.hash;
    out.rgb = std::make_shared<const std::vector<uint8_t>>(std::move(img.rgb));
    if (img.grid.tile_px > 0 && out.width_px > 0 && out.height_px > 0) {
        out.digest = PromptImageDigest{
            .grid = img.grid,
            .sha256 = compute_image_rgb_digest(out.width_px, out.height_px, *out.rgb, img.grid),
            .valid = true,
        };
    }
    return out;
}

bool ImageCache::active_locked() const noexcept {
    return config_.enabled && !log::is_zdr() && config_.max_entries > 0 && config_.max_bytes > 0;
}

void ImageCache::clear_locked() noexcept {
    index_.clear();
    lru_.clear();
    cached_bytes_ = 0;
}

void ImageCache::evict_to_fit_locked(std::size_t incoming_bytes) noexcept {
    while (!lru_.empty() &&
           (lru_.size() >= config_.max_entries ||
            cached_bytes_ > config_.max_bytes - incoming_bytes)) {
        const Node& back = lru_.back();
        index_.erase(back.key);
        cached_bytes_ -= back.bytes;
        lru_.pop_back();
        ++evictions_;
    }
}

template <class DecodeFn>
CachedImage ImageCache::get_or_decode(ImageSourceKind kind, std::span<const uint8_t> payload,
                                      const image::Limits& limits, uint64_t tenant_ns,
                                      DecodeFn&& decode_fn) {
    bool bypass = false;
    {
        std::lock_guard lock(mu_);
        if (!active_locked()) {
            if (!lru_.empty()) clear_locked();
            ++bypasses_;
            bypass = true;
        }
    }
    if (bypass) return wrap_decoded(decode_fn());

    const Key key = make_key(kind, payload, limits, tenant_ns);
    {
        std::lock_guard lock(mu_);
        if (!active_locked()) {
            if (!lru_.empty()) clear_locked();
            ++bypasses_;
            bypass = true;
        } else {
            const auto it = index_.find(key);
            if (it != index_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                ++hits_;
                return it->second->value;
            }
            ++misses_;
        }
    }
    if (bypass) return wrap_decoded(decode_fn());

    CachedImage decoded = wrap_decoded(decode_fn());
    const std::size_t entry_bytes = decoded.rgb ? decoded.rgb->size() : 0u;

    std::lock_guard lock(mu_);
    if (!active_locked()) {
        if (!lru_.empty()) clear_locked();
        return decoded;
    }
    if (entry_bytes > config_.max_bytes) return decoded;
    if (const auto it = index_.find(key); it != index_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->value;
    }
    evict_to_fit_locked(entry_bytes);
    lru_.push_front(Node{key, decoded, entry_bytes});
    try {
        index_.emplace(lru_.front().key, lru_.begin());
    } catch (...) {
        lru_.pop_front();
        throw;
    }
    cached_bytes_ += entry_bytes;
    return decoded;
}

CachedImage ImageCache::decode_data_uri(std::string_view uri, const image::Limits& limits,
                                        uint64_t tenant_ns) {
    return get_or_decode(ImageSourceKind::data_uri, as_bytes(uri), limits, tenant_ns,
                         [&] { return image::decode_data_uri(uri, limits); });
}

CachedImage ImageCache::decode_base64(std::string_view b64, const image::Limits& limits,
                                      uint64_t tenant_ns) {
    return get_or_decode(ImageSourceKind::base64, as_bytes(b64), limits, tenant_ns, [&] {
        const std::string raw = image::decode_base64(b64);
        const std::span<const uint8_t> view(reinterpret_cast<const uint8_t*>(raw.data()),
                                            raw.size());
        return image::decode(view, limits);
    });
}

CachedImage ImageCache::decode_bytes(std::span<const uint8_t> bytes, const image::Limits& limits,
                                     uint64_t tenant_ns) {
    return get_or_decode(ImageSourceKind::raw_bytes, bytes, limits, tenant_ns,
                         [&] { return image::decode(bytes, limits); });
}

void ImageCache::set_enabled(bool enabled) noexcept {
    std::lock_guard lock(mu_);
    config_.enabled = enabled;
    if (!enabled) clear_locked();
}

bool ImageCache::is_enabled() const noexcept {
    std::lock_guard lock(mu_);
    return active_locked();
}

void ImageCache::clear() noexcept {
    std::lock_guard lock(mu_);
    clear_locked();
}

ImageCacheStats ImageCache::stats() const noexcept {
    std::lock_guard lock(mu_);
    return ImageCacheStats{
        .entries = lru_.size(),
        .bytes = cached_bytes_,
        .hits = hits_,
        .misses = misses_,
        .evictions = evictions_,
        .bypasses = bypasses_,
    };
}

}  // namespace seppia::serve
