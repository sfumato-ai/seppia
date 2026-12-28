#pragma once

#include "seppia/engine.h"

#include <type_traits>

namespace seppia::vision {

struct Config {
    int num_layers = 0;
    int hidden = 0;
    int heads = 0;
    int head_dim = 0;
    int intermediate = 0;
    int patch_px = 0;
    int merge_size = 0;
    int llm_hidden = 0;
    int pos_grid = 0;
    int window_patches = 0;
    int max_tokens = 0;
    int adapter_dim = 0;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-6f;
    int image_token_id = -1;
    int image_break_id = -1;
    int image_end_id = -1;
    bool gelu_tanh = false;
    image::GridSpec grid{};

    [[nodiscard]] constexpr int tile_px() const noexcept { return patch_px * merge_size; }
    [[nodiscard]] constexpr int patch_dim() const noexcept { return patch_px * patch_px * 3; }
    [[nodiscard]] constexpr int merged_dim() const noexcept {
        return hidden * merge_size * merge_size;
    }
    [[nodiscard]] constexpr int mlp_dim_pad() const noexcept {
        return intermediate > 0 ? ((intermediate + 63) / 64) * 64 : 0;
    }
    [[nodiscard]] constexpr int rope_freqs() const noexcept { return head_dim / 4; }

    static constexpr Config standard_27l() noexcept {
        Config cfg{};
        cfg.num_layers = 27;
        cfg.hidden = 1152;
        cfg.heads = 16;
        cfg.head_dim = 72;
        cfg.intermediate = 4304;
        cfg.patch_px = 16;
        cfg.merge_size = 2;
        cfg.llm_hidden = 2048;
        cfg.pos_grid = 48;
        cfg.rope_theta = 10000.0f;
        cfg.norm_eps = 1e-6f;
        cfg.grid = image::GridSpec{.tile_px = 32};
        return cfg;
    }

    constexpr bool operator==(const Config&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<Config>);

}  // namespace seppia::vision
