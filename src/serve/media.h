#pragma once

#include "image/image.h"
#include "seppia/engine.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace seppia::serve {

bool fetch_remote_image_bytes(std::string_view uri, std::chrono::steady_clock::time_point deadline,
                              CancelToken cancel, std::vector<uint8_t>& out,
                              std::string& err_out);

enum class ImageSourceKind : uint8_t {
    data_uri = 0,
    base64 = 1,
    raw_bytes = 2,
};

struct ImageCacheConfig {
    bool enabled = true;
    std::size_t max_entries = 64;
    std::size_t max_bytes = std::size_t{64} << 20;
};

struct ImageCacheStats {
    std::size_t entries = 0;
    std::size_t bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t bypasses = 0;
};

struct CachedImage {
    int width_px = 0;
    int height_px = 0;
    int token_count = 0;
    uint64_t pixel_hash = 0;
    PromptImageDigest digest{};
    std::shared_ptr<const std::vector<uint8_t>> rgb;
};

class ImageCache {
  public:
    explicit ImageCache(ImageCacheConfig config = {}) noexcept;
    ImageCache(const ImageCache&) = delete;
    ImageCache& operator=(const ImageCache&) = delete;

    CachedImage decode_data_uri(std::string_view uri, const image::Limits& limits,
                                uint64_t tenant_ns = 0);
    CachedImage decode_base64(std::string_view b64, const image::Limits& limits,
                              uint64_t tenant_ns = 0);
    CachedImage decode_bytes(std::span<const uint8_t> bytes, const image::Limits& limits,
                             uint64_t tenant_ns = 0);

    void set_enabled(bool enabled) noexcept;
    bool is_enabled() const noexcept;
    void clear() noexcept;
    ImageCacheStats stats() const noexcept;

  private:
    struct Key {
        uint64_t tenant_ns = 0;
        ImageSourceKind kind = ImageSourceKind::data_uri;
        std::array<uint64_t, 4> payload_sha256{};
        std::size_t payload_bytes = 0;
        int max_tokens = 0;
        int max_side_px = 0;
        int64_t max_pixels = 0;
        std::size_t max_decoded_bytes = 0;
        int tile_px = 0;
        int grid_tile_px = 0;
        int grid_row_extra_tokens = 0;
        int grid_image_extra_tokens = 0;
        int grid_min_pixels = 0;
        int grid_max_tokens = 0;
        int grid_max_side_px = 0;
        image::ResizePolicy resize_policy = image::ResizePolicy::area_u8;
        image::AlphaBg alpha_bg = image::AlphaBg::checkerboard;

        bool operator==(const Key&) const noexcept = default;
    };

    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept;
    };

    struct Node {
        Key key;
        CachedImage value;
        std::size_t bytes = 0;
    };

    static Key make_key(ImageSourceKind kind, std::span<const uint8_t> payload,
                        const image::Limits& limits, uint64_t tenant_ns) noexcept;
    static CachedImage wrap_decoded(image::Image img, const image::Limits& limits);

    template <class DecodeFn>
    CachedImage get_or_decode(ImageSourceKind kind, std::span<const uint8_t> payload,
                              const image::Limits& limits, uint64_t tenant_ns, DecodeFn&& decode_fn);

    void clear_locked() noexcept;
    void evict_to_fit_locked(std::size_t incoming_bytes) noexcept;
    bool active_locked() const noexcept;

    mutable std::mutex mu_;
    ImageCacheConfig cfg_{};
    std::list<Node> lru_;
    std::unordered_map<Key, std::list<Node>::iterator, KeyHash> index_;
    std::size_t cached_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t bypasses_ = 0;
};

}  // namespace seppia::serve
