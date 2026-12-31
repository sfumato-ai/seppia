#include "engine/kv_pool.h"

#include "core/math.h"
#include "core/sha256.h"

#include <array>
#include <stdexcept>

namespace seppia::engine {

std::array<uint64_t, 4> sha256_bytes(std::span<const uint8_t> data) noexcept {
    math::Sha256 h;
    if (!data.empty()) h.update(data.data(), data.size());
    return h.finalize_u64x4();
}

std::array<uint64_t, 4> compute_image_rgb_digest(int width_px, int height_px,
                                                 std::span<const uint8_t> rgb,
                                                 const vision::GridSpec& grid) noexcept {
    const vision::GridDims d = grid.dims(height_px, width_px);
    math::Sha256 h;
    h.update_u32_le(static_cast<uint32_t>(width_px));
    h.update_u32_le(static_cast<uint32_t>(height_px));
    h.update_u32_le(static_cast<uint32_t>(d.rows));
    h.update_u32_le(static_cast<uint32_t>(d.cols));
    h.update_u32_le(static_cast<uint32_t>(grid.tile_px));
    h.update_u32_le(static_cast<uint32_t>(grid.row_extra_tokens));
    h.update_u32_le(static_cast<uint32_t>(grid.image_extra_tokens));
    h.update_u32_le(static_cast<uint32_t>(grid.max_side_px));
    h.update_u32_le(static_cast<uint32_t>(grid.resize_policy));
    if (!rgb.empty()) {
        h.update(rgb.data(), rgb.size());
    }
    return h.finalize_u64x4();
}

std::vector<tier::ImageDigest> compute_image_digests(std::span<const PromptImage> images,
                                                     const vision::GridSpec& grid) {
    if (grid.tile_px <= 0) {
        throw std::invalid_argument("compute_image_digests: tile_px must be > 0");
    }
    std::vector<tier::ImageDigest> out;
    out.reserve(images.size());
    for (const PromptImage& img : images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 || img.token_pos < 0) {
            throw std::invalid_argument("compute_image_digests: invalid PromptImage metadata");
        }
        const std::size_t expected_bytes = static_cast<std::size_t>(img.height_px) *
                                           static_cast<std::size_t>(img.width_px) * 3;
        if (img.rgb->size() != expected_bytes) {
            throw std::invalid_argument("compute_image_digests: RGB buffer size mismatch");
        }
        const vision::GridDims d = grid.dims(img.height_px, img.width_px);
        const std::array<uint64_t, 4> digest =
            (img.cached_digest.valid && img.cached_digest.grid == grid)
                ? img.cached_digest.sha256
                : compute_image_rgb_digest(img.width_px, img.height_px, *img.rgb, grid);
        out.push_back(tier::ImageDigest{img.token_pos, d.tokens, digest});
    }
    return out;
}

std::array<uint64_t, 4> compute_page_image_digest(int page_start_token, int page_tokens,
                                                  std::span<const tier::ImageDigest> images,
                                                  bool& has_image_out) noexcept {
    has_image_out = false;
    if (images.empty() || page_tokens <= 0) return {};

    const int64_t page_end = static_cast<int64_t>(page_start_token) + page_tokens;
    math::Sha256 h;
    bool found = false;
    for (const tier::ImageDigest& img : images) {
        if (img.token_count <= 0) continue;
        const int64_t img_end = static_cast<int64_t>(img.start_token) + img.token_count;
        if (img.start_token < page_end && img_end > page_start_token) {
            if (!found) {
                found = true;
                h.update_u32_le(static_cast<uint32_t>(page_start_token));
                h.update_u32_le(static_cast<uint32_t>(page_tokens));
            }
            h.update_u32_le(static_cast<uint32_t>(img.start_token));
            h.update_u32_le(static_cast<uint32_t>(img.token_count));
            for (uint64_t word : img.sha256) {
                h.update_u64_le(word);
            }
        }
    }
    if (!found) return {};
    has_image_out = true;
    return h.finalize_u64x4();
}

uint64_t kv_page_chain_hash(uint64_t parent_hash, uint64_t tenant_ns, bool has_image,
                            const std::array<uint64_t, 4>& image_digest,
                            std::span<const int32_t> tokens) noexcept {
    uint64_t h = math::splitmix64(parent_hash ^ tenant_ns);
    if (has_image) {
        h = math::splitmix64(h ^ 0xd1b54a32d192ed03ULL);
        for (uint64_t word : image_digest) {
            h = math::splitmix64(h ^ word);
        }
    }
    std::size_t i = 0;
    for (; i + 1 < tokens.size(); i += 2) {
        const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 1]));
        h = math::splitmix64(h ^ (lo | (hi << 32)));
    }
    if (i < tokens.size()) {
        h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
    }
    return h;
}

}  // namespace seppia::engine
