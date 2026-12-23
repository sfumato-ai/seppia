#pragma once

#include "core/checkpoint.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"
#include "models/common/vision/probe.h"
#include "models/common/weight_layout.h"
#include "seppia/kv.h"
#include "seppia/memory_plan.h"
#include "seppia/model_config.h"
#include "seppia/vram.h"
#include "seppia/weights_policy.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models {

inline constexpr std::size_t k_kv_vmm_granularity_bytes = std::size_t{2} << 20;

constexpr std::size_t kv_vmm_rounding_bytes(int full_layers,
                                            std::size_t planes_per_layer) noexcept {
    if (full_layers <= 0 || planes_per_layer == 0) return 0;
    return static_cast<std::size_t>(full_layers) * planes_per_layer * k_kv_vmm_granularity_bytes;
}

struct ClampedPrefillChunk {
    int chunk_tokens = 1;
    std::size_t scratch_bytes = 0;
};

constexpr int step_down_prefill_chunk(int chunk, int min_chunk) noexcept {
    const int floor_chunk = std::max(1, min_chunk);
    if (chunk <= floor_chunk) return floor_chunk;
    if (chunk > 1024) {
        const int next = ((chunk - 1) / 1024) * 1024;
        return std::max(floor_chunk, next);
    }
    return std::max(floor_chunk, chunk / 2);
}

template <class MeasureFn>
ClampedPrefillChunk clamp_prefill_chunk_to_vram(
    int target_chunk, int min_chunk, std::size_t est_free_bytes, std::size_t plan_scratch_bytes,
    std::size_t pruned_unembed_bytes, std::size_t vram_floor_bytes,
    std::size_t non_prefill_reserve_bytes,
    MeasureFn&& measure_fn) noexcept(noexcept(measure_fn(1))) {
    int chunk = std::max(1, target_chunk);
    std::size_t scratch = measure_fn(chunk);
    const std::size_t pre_pool_raw =
        vram::sat_add(vram::sat_add(est_free_bytes, plan_scratch_bytes), pruned_unembed_bytes);
    if (pre_pool_raw == 0 || chunk <= min_chunk) {
        return {chunk, scratch};
    }
    const std::size_t pre_pool_avail = vram::sat_sub(pre_pool_raw, vram_floor_bytes);
    const std::size_t prefill_budget = vram::sat_sub(pre_pool_avail, non_prefill_reserve_bytes);
    while (chunk > min_chunk && scratch > prefill_budget) {
        chunk = step_down_prefill_chunk(chunk, min_chunk);
        scratch = measure_fn(chunk);
    }
    return {chunk, scratch};
}

inline void fill_gqa_kv_footprints(const ModelConfig& cfg, gpu::ModelFootprint& fp,
                                   kv::Format default_fmt = kv::Format::fp8,
                                   bool allow_low_bit = true,
                                   std::size_t extra_bytes_per_token = 0) noexcept {
    fp.default_kv_format = default_fmt;
    if (cfg.max_position_embeddings > 0 && fp.max_position_embeddings == 0) {
        fp.max_position_embeddings = cfg.max_position_embeddings;
    }
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_fmt;
        const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
        if (!allow_low_bit && sp.is_low_bit) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = std::max(1, sp.block_tokens);
        const std::size_t per_visit =
            static_cast<std::size_t>(cfg.kv_heads) *
            (sp.k_block_bytes + sp.v_block_bytes + sp.aux_block_bytes);
        const std::size_t page_bytes =
            static_cast<std::size_t>(cfg.effective_full_visits()) * per_visit +
            extra_bytes_per_token * static_cast<std::size_t>(page_tokens);
        const std::size_t planes_per_visit =
            2u + (sp.aux_block_bytes > 0 ? 1u : 0u) + (extra_bytes_per_token > 0 ? 1u : 0u);
        const std::size_t vmm_rounding =
            kv_vmm_rounding_bytes(cfg.effective_full_visits(), planes_per_visit);
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = kv::fixed_bytes(fmt, cfg),
            .vmm_rounding_bytes = vmm_rounding,
        };
    }
}

inline void fill_mla_kv_footprints(const ModelConfig& cfg, gpu::ModelFootprint& fp,
                                   kv::Format default_fmt = kv::Format::fp8,
                                   bool allow_low_bit = true) noexcept {
    fp.default_kv_format = default_fmt;
    if (cfg.max_position_embeddings > 0 && fp.max_position_embeddings == 0) {
        fp.max_position_embeddings = cfg.max_position_embeddings;
    }
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_fmt;
        const kv::Spec sp = kv::spec(fmt, cfg.head_dim > 0 ? cfg.head_dim : 128);
        if (!allow_low_bit && sp.is_low_bit) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const kv::MlaSpec mla = kv::mla_spec(fmt, cfg);
        const std::size_t page_bytes =
            static_cast<std::size_t>(cfg.effective_full_visits()) * mla.page_bytes();
        const std::size_t vmm_rounding = kv_vmm_rounding_bytes(cfg.effective_full_visits(), 2u);
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = mla.page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = 0,
            .vmm_rounding_bytes = vmm_rounding,
        };
    }
}

inline std::size_t sum_lora_bytes(
    std::span<const std::pair<std::filesystem::path, float>> loras) noexcept {
    std::size_t total = 0;
    for (const auto& [path, scale] : loras) {
        (void)scale;
        std::error_code ec;
        if (std::filesystem::is_regular_file(path, ec) && !ec) {
            total += static_cast<std::size_t>(std::filesystem::file_size(path, ec));
        } else if (std::filesystem::is_directory(path, ec) && !ec) {
            for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
                if (ec) break;
                if (entry.is_regular_file(ec) && !ec) {
                    const std::string ext = entry.path().extension().string();
                    if (ext == ".safetensors" || ext == ".gguf") {
                        total += static_cast<std::size_t>(entry.file_size(ec));
                    }
                }
            }
        }
    }
    return total;
}

inline std::size_t s8tc_repacked_bytes(const checkpoint::TensorInfo& ti) noexcept {
    const std::span<const int64_t> shape = model::effective_tensor_shape(ti, 2);
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) return 0;
    const auto fmt = model::storage_to_dense(ti.storage);
    if (!fmt.has_value()) return 0;
    const weights::FormatSpec sp = weights::dense_spec(*fmt);
    const std::size_t cols = static_cast<std::size_t>(shape[0]);
    const std::size_t rows = static_cast<std::size_t>(shape[1]);
    if (sp.s8tc_tile_bytes == 0 || (cols % 32u) != 0 ||
        (cols % static_cast<std::size_t>(sp.qk)) != 0) {
        return 0;
    }
    const std::size_t row_tiles = (rows + 15u) / 16u;
    const std::size_t col_tiles = cols / 32u;
    return row_tiles * col_tiles * sp.s8tc_tile_bytes;
}

struct TensorNamingSchema {
    std::span<const std::string_view> embed_stems{};
    std::span<const std::string_view> head_stems{};
    std::span<const std::string_view> vision_prefixes{};
    std::span<const std::string_view> drafter_prefixes{};
    std::span<const std::string_view> layer_prefixes{};
    std::span<const std::string_view> expert_markers{};
    std::span<const std::string_view> host_table_markers{};
    std::span<const int> safetensors_sublayer_to_layer{};
    bool auto_discover_mmproj = false;
};

static_assert(std::is_trivially_copyable_v<TensorNamingSchema>);
static_assert(!std::is_polymorphic_v<TensorNamingSchema>);

inline constexpr std::array<std::string_view, 7> k_default_embed_stems = {
    "token_embd",
    "tok_embeddings",
    "model.embed_tokens",
    "embed_tokens",
    "model.language_model.embed_tokens",
    "language_model.tok_embeddings",
    "language_model.embed_tokens",
};
inline constexpr std::array<std::string_view, 6> k_default_head_stems = {
    "output",
    "lm_head",
    "model.lm_head",
    "model.language_model.lm_head",
    "language_model.output",
    "language_model.lm_head",
};
inline constexpr std::array<std::string_view, 14> k_default_vision_prefixes = {
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "vision_tower.",
    "vision_encoder.",
    "vision_language_adapter.",
    "vision_language_projection.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "v.",
    "mm.",
    "model.vision_projection",
};
inline constexpr std::array<std::string_view, 4> k_default_drafter_prefixes = {
    "mtp.",
    "model.mtp.",
    "language_model.mtp.",
    "mtp_",
};
inline constexpr std::array<std::string_view, 4> k_default_layer_prefixes = {
    "blk.",
    "model.layers.",
    "model.language_model.layers.",
    "layers.",
};
inline constexpr std::array<std::string_view, 4> k_default_expert_markers = {
    "_exps.weight",
    "_exps.scale",
    ".mlp.experts.",
    ".experts.",
};
inline constexpr std::array<std::string_view, 2> k_default_host_table_markers = {
    "per_layer_token_embd",
    ".ple_embedding.",
};

constexpr TensorNamingSchema standard_tensor_schema(bool auto_discover_mmproj = false) noexcept {
    return TensorNamingSchema{
        .embed_stems = k_default_embed_stems,
        .head_stems = k_default_head_stems,
        .vision_prefixes = k_default_vision_prefixes,
        .drafter_prefixes = k_default_drafter_prefixes,
        .layer_prefixes = k_default_layer_prefixes,
        .expert_markers = k_default_expert_markers,
        .host_table_markers = k_default_host_table_markers,
        .auto_discover_mmproj = auto_discover_mmproj,
    };
}

inline std::size_t storage_tensor_bytes(const checkpoint::TensorInfo& ti,
                                        weights::DenseFormat dense_fmt) noexcept {
    std::size_t b = ti.bytes;
    const bool is_float =
        ti.storage == weights::Storage::bf16 || ti.storage == weights::Storage::f16 ||
        ti.storage == weights::Storage::f32;
    if (is_float && (dense_fmt == weights::DenseFormat::int8 ||
                     dense_fmt == weights::DenseFormat::fp8 ||
                     dense_fmt == weights::DenseFormat::mxfp8)) {
        b /= 2;
    } else if (is_float && (dense_fmt == weights::DenseFormat::int4 ||
                            dense_fmt == weights::DenseFormat::nvfp4)) {
        b /= 4;
    } else if (!is_float) {
        b = std::max(b, s8tc_repacked_bytes(ti));
    }
    return math::align_up(b, std::size_t{256});
}

inline std::string_view strip_tensor_weight_suffix(std::string_view name) noexcept {
    constexpr std::string_view k_sfxs[] = {
        ".weight",       ".weight_scale_2", ".weight_scale_inv", ".weight_scale",
        ".weight_packed", ".weight_global_scale", ".scales",     ".trellis",
        ".suh",          ".svh",            ".mcg",              ".mul1",
        ".scale",        ".input_scale",    ".input_global_scale",
    };
    for (const std::string_view sfx : k_sfxs) {
        if (name.ends_with(sfx)) return name.substr(0, name.size() - sfx.size());
    }
    return {};
}

inline bool is_input_scale_tensor_name(std::string_view name) noexcept {
    return name.ends_with(".input_scale") || name.ends_with(".input_global_scale");
}

inline bool is_scale_tensor_name(std::string_view name) noexcept {
    return name.ends_with(".scale") || name.ends_with(".weight_scale") ||
           name.ends_with(".weight_scale_2") || name.ends_with(".weight_global_scale") ||
           name.ends_with(".weight_scale_inv") || is_input_scale_tensor_name(name);
}

inline bool is_weight_payload_tensor_name(std::string_view name) noexcept {
    return name.ends_with(".weight") || name.ends_with(".weight_packed") ||
           name.ends_with(".trellis");
}

inline bool is_host_scalar_scale_tensor(std::string_view name,
                                        const checkpoint::TensorInfo& ti) noexcept {
    if (!name.ends_with(".scale") && !name.ends_with(".weight_scale_2") &&
        !name.ends_with(".weight_global_scale")) {
        return false;
    }
    return ti.shape.empty() || (ti.shape.size() == 1u && ti.shape[0] == 1);
}

inline bool span_contains_exact(std::span<const std::string_view> list,
                                std::string_view val) noexcept {
    for (const std::string_view s : list) {
        if (val == s) return true;
    }
    return false;
}

inline bool span_has_prefix(std::span<const std::string_view> list,
                            std::string_view val) noexcept {
    for (const std::string_view pfx : list) {
        if (!pfx.empty() && val.starts_with(pfx)) return true;
    }
    return false;
}

inline bool span_has_substr(std::span<const std::string_view> list,
                            std::string_view val) noexcept {
    for (const std::string_view needle : list) {
        if (!needle.empty() && val.find(needle) != std::string_view::npos) return true;
    }
    return false;
}

inline bool is_embed_tensor_name(std::string_view name,
                                 const TensorNamingSchema& schema = {}) noexcept {
    const std::string_view stem = strip_tensor_weight_suffix(name);
    return !stem.empty() && (span_contains_exact(schema.embed_stems, stem) ||
                             span_contains_exact(k_default_embed_stems, stem));
}

inline bool is_head_tensor_name(std::string_view name,
                                const TensorNamingSchema& schema = {}) noexcept {
    const std::string_view stem = strip_tensor_weight_suffix(name);
    return !stem.empty() && (span_contains_exact(schema.head_stems, stem) ||
                             span_contains_exact(k_default_head_stems, stem));
}

inline bool is_vision_tensor_name(std::string_view name,
                                  const TensorNamingSchema& schema = {}) noexcept {
    return span_has_prefix(schema.vision_prefixes, name) ||
           span_has_prefix(k_default_vision_prefixes, name);
}

template <typename Pred>
inline bool bundle_has_vision_tensors(const std::filesystem::path& path, Pred pred) noexcept {
    if (path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return false;
    try {
        const checkpoint::Bundle bundle(path);
        for (const std::string_view name : bundle.names()) {
            if (pred(name)) return true;
        }
    } catch (...) {
    }
    return false;
}

inline bool is_drafter_tensor_name(std::string_view name,
                                   const TensorNamingSchema& schema = {}) noexcept {
    return span_has_prefix(schema.drafter_prefixes, name) ||
           span_has_prefix(k_default_drafter_prefixes, name);
}

inline bool is_host_table_tensor_name(std::string_view name,
                                      const TensorNamingSchema& schema = {}) noexcept {
    return span_has_substr(schema.host_table_markers, name) ||
           span_has_substr(k_default_host_table_markers, name);
}

inline int parse_layer_index_with_prefix(std::string_view name, std::string_view pfx) noexcept {
    if (pfx.empty() || !name.starts_with(pfx)) return -1;
    std::size_t pos = pfx.size();
    int val = 0;
    bool any = false;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        if (val > 1000000) return -1;
        val = val * 10 + (name[pos] - '0');
        any = true;
        ++pos;
    }
    return (any && pos < name.size() && name[pos] == '.') ? val : -1;
}

inline int parse_layer_index(std::string_view name,
                             const TensorNamingSchema& schema = {}) noexcept {
    for (const std::string_view pfx : schema.layer_prefixes) {
        if (const int idx = parse_layer_index_with_prefix(name, pfx); idx >= 0) return idx;
    }
    for (const std::string_view pfx : k_default_layer_prefixes) {
        if (const int idx = parse_layer_index_with_prefix(name, pfx); idx >= 0) return idx;
    }
    return -1;
}

inline bool is_embedded_mtp_layer_tensor(std::string_view name, int num_layers) noexcept {
    if (num_layers <= 0 || !name.starts_with("blk.")) return false;
    return parse_layer_index(name) >= num_layers;
}

inline bool is_moe_expert_tensor_name(std::string_view name,
                                      const TensorNamingSchema& schema = {}) noexcept {
    return span_has_substr(schema.expert_markers, name) ||
           span_has_substr(k_default_expert_markers, name);
}

inline bool is_moe_aux_meta_tensor(std::string_view name) noexcept {
    return name.ends_with(".bias") || name.ends_with("_bias") || is_scale_tensor_name(name) ||
           name.ends_with("_scale") || name.ends_with("_scale_inv") ||
           name.ends_with("_scale_2") || name.ends_with("_amax") ||
           name.ends_with("_denominator") || name.ends_with(".scales") || name.ends_with(".suh") ||
           name.ends_with(".svh") || name.ends_with(".mcg") || name.ends_with(".mul1");
}

constexpr bool supports_cpu_miss_compute_format(weights::ExpertFormat fmt,
                                                weights::ExpertLayout layout) noexcept {
    return fmt == weights::ExpertFormat::mxfp4 &&
           (layout == weights::ExpertLayout::row_major ||
            layout == weights::ExpertLayout::mxfp4_col_g32);
}

inline bool is_lowbit_gguf_storage(weights::Storage st) noexcept {
    switch (st) {
        case weights::Storage::q2_0:
        case weights::Storage::q2_k:
        case weights::Storage::q3_k:
        case weights::Storage::q4_0:
        case weights::Storage::q4_1:
        case weights::Storage::q4_k:
        case weights::Storage::q5_0:
        case weights::Storage::q5_1:
        case weights::Storage::q5_k:
        case weights::Storage::q6_k:
        case weights::Storage::iq1_s:
        case weights::Storage::iq1_m:
        case weights::Storage::iq2_xxs:
        case weights::Storage::iq2_xs:
        case weights::Storage::iq2_s:
        case weights::Storage::iq3_xxs:
        case weights::Storage::iq3_s:
        case weights::Storage::iq4_xs:
        case weights::Storage::iq4_nl:
            return true;
        default:
            return false;
    }
}

inline bool is_excluded_fp8_repack_tensor(std::string_view name) noexcept {
    return is_embed_tensor_name(name) || is_head_tensor_name(name) ||
           name.find("ffn_gate_inp") != std::string_view::npos ||
           name.find(".mlp.gate.") != std::string_view::npos ||
           name.find("shared_expert_gate") != std::string_view::npos ||
           name.starts_with("output_hc_") ||
           name.find("hyper_connection_mixer") != std::string_view::npos;
}

struct ExternalDrafterFootprint {
    std::size_t bytes = 0;
    std::size_t headroom_bytes = 0;
};

static_assert(std::is_trivially_copyable_v<ExternalDrafterFootprint>);
static_assert(!std::is_polymorphic_v<ExternalDrafterFootprint>);

inline ExternalDrafterFootprint probe_external_drafter_footprint(
    const std::filesystem::path& drafter_path, const gpu::Profile& profile,
    bool compact_q4_supported = true) noexcept {
    if (drafter_path.empty()) return {};
    std::error_code ec;
    if (!std::filesystem::exists(drafter_path, ec) || ec) return {};
    const weights::DenseFormat draft_fmt =
        profile.precision.draft.value_or(profile.precision.dense == weights::DenseFormat::bf16
                                             ? weights::DenseFormat::bf16
                                             : weights::DenseFormat::int8);
    if (dflash2::is_dflash2_checkpoint(drafter_path)) {
        try {
            const dflash2::Config cfg = dflash2::load_config(drafter_path);
            const dflash2::RuntimeFootprint rf =
                dflash2::estimate_dflash2_runtime_footprint(cfg, draft_fmt, compact_q4_supported);
            return ExternalDrafterFootprint{rf.bytes, rf.headroom_bytes};
        } catch (...) {
        }
    }
    try {
        const checkpoint::Bundle bundle(drafter_path);
        std::size_t total = 0;
        for (const std::string_view name : bundle.names()) {
            if (is_embed_tensor_name(name) || is_head_tensor_name(name)) continue;
            if (const checkpoint::TensorInfo* ti = bundle.find(name); ti != nullptr) {
                total += storage_tensor_bytes(*ti, draft_fmt);
            }
        }
        if (!bundle.names().empty()) return ExternalDrafterFootprint{total, 0};
    } catch (...) {
    }
    if (std::filesystem::is_regular_file(drafter_path, ec) && !ec) {
        return ExternalDrafterFootprint{
            static_cast<std::size_t>(std::filesystem::file_size(drafter_path, ec)), 0};
    }
    if (std::filesystem::is_directory(drafter_path, ec) && !ec) {
        std::size_t total = 0;
        for (const auto& entry : std::filesystem::directory_iterator(drafter_path, ec)) {
            if (ec) break;
            if (entry.is_regular_file(ec) && !ec) {
                const std::string ext = entry.path().extension().string();
                if (ext == ".safetensors" || ext == ".gguf") {
                    total += static_cast<std::size_t>(entry.file_size(ec));
                }
            }
        }
        return ExternalDrafterFootprint{total, 0};
    }
    return {};
}

inline std::size_t probe_external_drafter_bytes(const std::filesystem::path& drafter_path,
                                                const gpu::Profile& profile,
                                                int max_ctx_tokens = 0,
                                                bool host_codebooks = false) noexcept {
    if (max_ctx_tokens != 0 || host_codebooks) {
        if (drafter_path.empty()) return 0;
        std::error_code ec;
        if (!std::filesystem::exists(drafter_path, ec) || ec) return 0;
        const weights::DenseFormat draft_fmt =
            profile.precision.draft.value_or(profile.precision.dense == weights::DenseFormat::bf16
                                                 ? weights::DenseFormat::bf16
                                                 : weights::DenseFormat::int8);
        if (dflash2::is_dflash2_checkpoint(drafter_path)) {
            try {
                const dflash2::Config cfg = dflash2::load_config(drafter_path);
                return dflash2::estimate_dflash2_vram_bytes(cfg, draft_fmt, max_ctx_tokens,
                                                            host_codebooks, 0);
            } catch (...) {
            }
        }
    }
    return probe_external_drafter_footprint(drafter_path, profile).bytes;
}

inline std::size_t estimate_pruned_unembed_bytes(int vocab_rows, int hidden,
                                                 weights::Storage head_storage,
                                                 weights::DenseFormat dense_fmt,
                                                 bool use_pruned_unembed) noexcept {
    if (!use_pruned_unembed || vocab_rows <= 0 ||
        !kernels::head::pruned::is_supported_cols(hidden)) {
        return 0;
    }
    if (head_storage == weights::Storage::i16) return 0;
    weights::DenseFormat eff_fmt = dense_fmt;
    if (weights::is_float_storage(head_storage)) {
        if (!kernels::head::pruned::supports_format(eff_fmt)) {
            eff_fmt = weights::DenseFormat::bf16;
        }
    } else if (head_storage == weights::Storage::nvfp4_ggml) {
        eff_fmt = weights::DenseFormat::nvfp4;
    } else {
        const auto mapped = model::storage_to_dense(head_storage);
        if (!mapped.has_value()) return 0;
        eff_fmt = *mapped;
    }
    if (!kernels::head::pruned::supports_format(eff_fmt)) return 0;
    return kernels::head::pruned::reserve_bytes(vocab_rows, hidden);
}

inline gpu::ModelFootprint probe_standard_footprint(
    const FootprintProbeInput& in, const TensorNamingSchema& schema = {},
    checkpoint::Bundle* bundle_out = nullptr) {
    const ModelConfig& cfg = in.config;
    const gpu::Profile& profile = in.profile;
    gpu::ModelFootprint fp{};
    if (cfg.is_mla()) {
        fill_mla_kv_footprints(cfg, fp, kv::Format::fp8, true);
    } else {
        fill_gqa_kv_footprints(cfg, fp, kv::Format::fp8, true);
    }
    fp.lora_bytes = sum_lora_bytes(in.loras);

    const std::size_t hidden = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t vocab = static_cast<std::size_t>(std::max(1, cfg.vocab_size));
    const std::size_t prefill_chunk =
        static_cast<std::size_t>(std::max(1, profile.prefill_chunk_tokens));
    fp.decode_scratch_bytes = std::max<std::size_t>(std::size_t{64} << 20, hidden * 16384u);
    fp.prefill_peak_bytes =
        std::max<std::size_t>(std::size_t{128} << 20, prefill_chunk * hidden * 32u);
    fp.graph_overhead_bytes = std::size_t{32} << 20;
    fp.vmm_plane_overhead_per_layer_bytes = std::size_t{4} << 20;
    fp.bytes_per_slot_state = std::size_t{16} << 20;

    std::vector<std::filesystem::path> extras;
    extras.reserve(in.extra_weights.size() + 1u);
    for (const std::filesystem::path& extra : in.extra_weights) {
        if (!extra.empty()) extras.push_back(extra);
    }
    const bool has_ple_override = in.ple_path.has_value() && !in.ple_path->empty();
    if (has_ple_override &&
        std::find(extras.begin(), extras.end(), *in.ple_path) == extras.end()) {
        extras.push_back(*in.ple_path);
    }

    if (in.model_path.empty()) {
        fp.embed_bytes = vocab * hidden * sizeof(uint16_t);
        fp.lm_head_bytes = vocab * hidden * sizeof(uint16_t);
        fp.pruned_unembed_bytes = estimate_pruned_unembed_bytes(
            cfg.vocab_size, cfg.hidden, weights::Storage::bf16, profile.precision.dense,
            in.use_pruned_unembed);
        if (in.has_drafter && in.drafter_path.has_value() && !in.drafter_path->empty()) {
            const ExternalDrafterFootprint ext =
                probe_external_drafter_footprint(*in.drafter_path, profile);
            fp.drafter_bytes = ext.bytes;
            fp.drafter_headroom_bytes = ext.headroom_bytes;
        }
        return fp;
    }

    checkpoint::Bundle bundle(in.model_path, extras,
                              checkpoint::BundleOptions{.allow_override = has_ple_override});
    bool has_separate_head = false;
    bool has_embed = false;
    std::optional<weights::Storage> head_storage;
    std::optional<weights::Storage> embed_storage;
    std::size_t embed_raw = 0;
    std::size_t embedded_drafter_bytes = 0;
    std::vector<std::size_t> layer_expert_total(
        static_cast<std::size_t>(std::max(0, cfg.num_layers)), 0);
    bool has_moe_weight_tensor = false;
    bool all_moe_mxfp4_row_major = true;

    for (const std::string_view name : bundle.names()) {
        if (is_input_scale_tensor_name(name)) continue;
        const checkpoint::TensorInfo* ti = bundle.find(name);
        if (ti == nullptr) continue;
        if (is_host_table_tensor_name(name, schema)) {
            fp.aux_mmap_bytes += ti->bytes;
            continue;
        }
        if (is_vision_tensor_name(name, schema)) {
            fp.vision_bytes += math::align_up(ti->bytes, std::size_t{256});
            continue;
        }
        if (is_drafter_tensor_name(name, schema) ||
            is_embedded_mtp_layer_tensor(name, cfg.num_layers)) {
            embedded_drafter_bytes += math::align_up(ti->bytes, std::size_t{256});
            continue;
        }
        if (is_embed_tensor_name(name, schema)) {
            has_embed = true;
            if (!embed_storage.has_value() && is_weight_payload_tensor_name(name)) {
                embed_storage = ti->storage;
            }
            if (!is_host_scalar_scale_tensor(name, *ti)) {
                embed_raw += math::align_up(ti->bytes, std::size_t{256});
            }
            continue;
        }
        if (is_head_tensor_name(name, schema)) {
            has_separate_head = true;
            if (!head_storage.has_value() && is_weight_payload_tensor_name(name)) {
                head_storage = ti->storage;
            }
            if (!is_host_scalar_scale_tensor(name, *ti)) {
                fp.lm_head_bytes +=
                    math::align_up(std::max(ti->bytes, s8tc_repacked_bytes(*ti)), std::size_t{256});
            }
            continue;
        }
        if (cfg.experts > 0 && is_moe_expert_tensor_name(name, schema)) {
            int l = parse_layer_index(name, schema);
            if (l >= 0 && !schema.safetensors_sublayer_to_layer.empty() &&
                !name.starts_with("blk.") &&
                static_cast<std::size_t>(l) < schema.safetensors_sublayer_to_layer.size()) {
                l = schema.safetensors_sublayer_to_layer[static_cast<std::size_t>(l)];
            }
            if (l >= 0 && l < 4096) {
                if (static_cast<std::size_t>(l) >= layer_expert_total.size()) {
                    layer_expert_total.resize(static_cast<std::size_t>(l) + 1u, 0u);
                }
                layer_expert_total[static_cast<std::size_t>(l)] += ti->bytes;
                if (!is_moe_aux_meta_tensor(name)) {
                    has_moe_weight_tensor = true;
                    const auto fmt = model::storage_to_expert(ti->storage);
                    if (!fmt.has_value() ||
                        !supports_cpu_miss_compute_format(*fmt, weights::ExpertLayout::row_major)) {
                        all_moe_mxfp4_row_major = false;
                    }
                }
                continue;
            }
        }
        if (is_host_scalar_scale_tensor(name, *ti)) continue;
        fp.static_dense_bytes += storage_tensor_bytes(*ti, profile.precision.dense);
        if (bundle.gguf() != nullptr &&
            model::effective_tensor_shape(*ti, 2).size() == 2 &&
            !is_excluded_fp8_repack_tensor(name)) {
            const bool is_float = ti->storage == weights::Storage::bf16 ||
                                  ti->storage == weights::Storage::f16 ||
                                  ti->storage == weights::Storage::f32;
            const std::size_t cols =
                ti->shape[0] > 0 ? static_cast<std::size_t>(ti->shape[0]) : 0u;
            const std::size_t rows =
                ti->shape[1] > 0 ? static_cast<std::size_t>(ti->shape[1]) : 0u;
            if (!is_float && weights::can_repack_dense_to_fp8(ti->storage) && rows >= 32 &&
                cols >= 16 && (cols % 16) == 0) {
                fp.has_gguf_quant_dense = true;
                if (is_lowbit_gguf_storage(ti->storage)) {
                    fp.has_lowbit_gguf_dense = true;
                    const std::size_t fp8_bytes =
                        math::align_up(rows * cols, std::size_t{256}) +
                        math::align_up(rows * sizeof(float), std::size_t{256});
                    const std::size_t orig_bytes =
                        storage_tensor_bytes(*ti, profile.precision.dense);
                    if (fp8_bytes > orig_bytes) {
                        fp.dense_fp8_repack_delta_bytes += (fp8_bytes - orig_bytes);
                    }
                }
            }
        }
    }

    if (has_separate_head) {
        fp.embed_bytes = embed_raw;
    } else if (has_embed) {
        fp.embed_bytes = 0;
        fp.lm_head_bytes = embed_raw;
    }
    const std::optional<weights::Storage> eff_head_storage =
        has_separate_head ? head_storage : embed_storage;
    if (eff_head_storage.has_value()) {
        fp.pruned_unembed_bytes = estimate_pruned_unembed_bytes(
            cfg.vocab_size, cfg.hidden, *eff_head_storage, profile.precision.dense,
            in.use_pruned_unembed);
    }

    std::optional<std::filesystem::path> eff_vision_path = in.vision_path;
    if ((!eff_vision_path.has_value() || eff_vision_path->empty()) && fp.vision_bytes == 0 &&
        schema.auto_discover_mmproj) {
        eff_vision_path = vision::find_compatible_mmproj(in.model_path, cfg);
    }
    if (eff_vision_path.has_value() && !eff_vision_path->empty() && fp.vision_bytes == 0) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(*eff_vision_path, ec) && !ec) {
            const auto sz = std::filesystem::file_size(*eff_vision_path, ec);
            if (!ec) fp.vision_bytes = static_cast<std::size_t>(sz);
        }
    }
    if (fp.vision_bytes > 0) {
        fp.vision_dynamic_peak_bytes = fp.vision_bytes + (std::size_t{128} << 20);
    }
    if (in.has_drafter) {
        const bool head_compact_q4 =
            !head_storage.has_value() || *head_storage != weights::Storage::i16;
        const ExternalDrafterFootprint ext_drafter =
            (in.drafter_path.has_value() && !in.drafter_path->empty())
                ? probe_external_drafter_footprint(*in.drafter_path, profile, head_compact_q4)
                : ExternalDrafterFootprint{};
        if (ext_drafter.bytes > 0) {
            fp.drafter_bytes = ext_drafter.bytes;
            fp.drafter_headroom_bytes = ext_drafter.headroom_bytes;
        } else if (profile.drafter != draft::Kind::none &&
                   profile.drafter != draft::Kind::suffix &&
                   profile.drafter != draft::Kind::dflash2) {
            fp.drafter_bytes = embedded_drafter_bytes;
        }
    }

    if (cfg.experts > 0) {
        for (std::size_t l = 0; l < layer_expert_total.size(); ++l) {
            const std::size_t layer_bytes =
                math::align_up(layer_expert_total[l], std::size_t{256});
            if (layer_bytes == 0) continue;
            const std::size_t slab =
                math::ceil_div(layer_bytes, static_cast<std::size_t>(cfg.experts));
            fp.moe_layers.push_back(gpu::LayerExpertFootprint{
                .layer = static_cast<int>(l),
                .experts = cfg.experts,
                .top_k = cfg.top_k,
                .expert_slab_bytes = slab,
                .size_class_id = 0,
            });
        }
        fp.supports_cpu_miss_compute =
            has_moe_weight_tensor && all_moe_mxfp4_row_major && !fp.moe_layers.empty();
    }

    if (bundle_out != nullptr) {
        *bundle_out = std::move(bundle);
    }
    return fp;
}

}  // namespace seppia::models
