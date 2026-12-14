#pragma once

#include "seppia/engine.h"

#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {

inline constexpr std::size_t k_vram_margin_bytes = std::size_t{512} << 20;
inline constexpr std::size_t k_full_residency_bytes = std::size_t{20} << 30;

struct ResolvedOptions {
    Options options{};
    gpu::Profile profile{};
    weights::Policy weight_policy{};
    std::size_t vram_budget_bytes = 0;
    std::size_t free_vram_bytes = 0;
};

gpu::CtxLimit parse_ctx_limit(std::string_view spec);
void parse_host_budget(std::string_view spec, tier::Settings& tier);
std::size_t parse_vram_budget(std::string_view key, std::string_view spec);
std::optional<std::size_t> parse_moe_host(std::string_view key, std::string_view spec);
PleIoPreference parse_ple_io(std::string_view key, std::string_view spec);
std::optional<std::size_t> parse_ple_cache(std::string_view key, std::string_view spec);
edit::ControlVector parse_control_vector_item(std::string_view key, std::string_view raw,
                                              bool require_scale = false);
void append_control_vectors(std::string_view key, std::string_view spec,
                            std::vector<edit::ControlVector>& out, bool require_scale = false);
std::pair<int, int> parse_control_layer_range(std::string_view key, std::string_view spec);
std::size_t effective_vram_budget(std::size_t requested_bytes, std::size_t free_bytes) noexcept;

Options options_from_env(Options base = {});
void validate_options(const Options& options);
ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts,
                                std::size_t free_vram_bytes = 0);

}  // namespace seppia
