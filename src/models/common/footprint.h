#pragma once

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "lora/lora.h"
#include "mem/layout.h"
#include "models/common/adapter_stage.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"
#include "models/common/spill/host.h"
#include "models/common/vision/probe.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/vram.h"
#include "seppia/weights_policy.h"
#include "weights/detect_hf_prefix.h"
#include "weights/exl3.h"
#include "weights/io/checkpoint.h"
#include "weights/weight_layout.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models {

using weights::detect_hf_prefix;

constexpr std::size_t sampler_per_slot_state_bytes(int vocab_size) noexcept {
    if (vocab_size <= 0) return 0;
    constexpr std::size_t k_align = 256;
    const std::size_t counts =
        math::align_up(static_cast<std::size_t>(vocab_size) * sizeof(uint32_t), k_align);
    const std::size_t bias = math::align_up(
        static_cast<std::size_t>(k_max_logit_bias) * (sizeof(int32_t) + sizeof(float)), k_align);
    const int bm_words = (vocab_size + 31) / 32;
    const int bm_stride = math::align_up(bm_words, 64);
    const std::size_t bm =
        math::align_up(static_cast<std::size_t>(bm_stride) * sizeof(uint32_t), k_align);
    return counts + bias + bm;
}

constexpr std::size_t sampler_per_verify_row_bytes(int vocab_size) noexcept {
    if (vocab_size <= 0) return 0;
    constexpr std::size_t k_align = 256;
    const auto wb = kernels::head::workspace_bytes(1);
    return math::align_up(wb.scratch_bytes + sizeof(int32_t) * 2, k_align);
}

constexpr int step_down_prefill_chunk(int chunk, int min_chunk) noexcept {
    const int floor_chunk = std::max(1, min_chunk);
    if (chunk <= floor_chunk) return floor_chunk;
    if (chunk > 1024) {
        const int next = ((chunk - 1) / 1024) * 1024;
        return std::max(floor_chunk, next);
    }
    return std::max(floor_chunk, chunk / 2);
}

constexpr std::uint32_t kv_format_bit(kv::Format fmt) noexcept {
    return std::uint32_t{1} << static_cast<unsigned>(fmt);
}

inline constexpr std::uint32_t k_all_kv_formats_mask =
    (std::uint32_t{1} << kv::k_format_count) - 1u;

inline constexpr std::uint32_t k_high_bit_kv_formats_mask =
    kv_format_bit(kv::Format::bf16) | kv_format_bit(kv::Format::fp8) |
    kv_format_bit(kv::Format::int8);

kv::Format resolve_default_kv_format(const gpu::Facts& facts, const gpu::Profile& profile,
                                     std::uint32_t supported_kv_mask = k_all_kv_formats_mask) noexcept;

constexpr std::size_t seal_slot_state_bytes(const ModelConfig& cfg,
                                            std::size_t full_layers) noexcept {
    return full_layers * 2u *
           (math::align_up(kv::seal_sink_visit_bytes(cfg), std::size_t{256}) +
            math::align_up(kv::seal_win_visit_bytes(cfg), std::size_t{256}));
}

inline void fill_gqa_kv_footprints(const ModelConfig& cfg, gpu::ModelFootprint& fp,
                                   kv::Format default_fmt = kv::Format::fp8,
                                   bool allow_low_bit = true,
                                   std::size_t extra_bytes_per_token = 0,
                                   std::uint32_t supported_kv_mask = k_all_kv_formats_mask,
                                   int full_layers_override = -1,
                                   int page_tokens_override = kernels::attn::k_kv_page_tokens,
                                   std::size_t extra_bytes_per_page = 0,
                                   bool use_gqa_qsa_bytes = false) noexcept {
    fp.default_kv_format = default_fmt;
    if (cfg.max_position_embeddings > 0 && fp.max_position_embeddings == 0) {
        fp.max_position_embeddings = cfg.max_position_embeddings;
    }
    const std::size_t layers = static_cast<std::size_t>(
        full_layers_override >= 0 ? full_layers_override : cfg.effective_full_visits());
    const std::size_t sampler_slot = sampler_per_slot_state_bytes(cfg.vocab_size);
    const std::size_t base_verify_row =
        sampler_per_verify_row_bytes(cfg.vocab_size) +
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_fmt;
        const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
        if ((supported_kv_mask & kv_format_bit(fmt)) == 0u || (!allow_low_bit && sp.is_low_bit)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int block_tokens = std::max(1, sp.block_tokens);
        const int page_tokens =
            std::max(block_tokens, page_tokens_override > 0 ? page_tokens_override : block_tokens);
        const std::size_t pool_bytes =
            extra_bytes_per_page > 0
                ? extra_bytes_per_page
                : extra_bytes_per_token * static_cast<std::size_t>(page_tokens);
        std::size_t k_bytes = 0;
        std::size_t v_bytes = 0;
        std::size_t aux_bytes = 0;
        if (use_gqa_qsa_bytes) {
            k_bytes = kernels::attn::gqa_k_bytes(fmt, page_tokens, cfg.kv_heads, cfg.head_dim);
            v_bytes = kernels::attn::gqa_v_bytes(fmt, page_tokens, cfg.kv_heads, cfg.head_dim);
            aux_bytes = kernels::attn::gqa_aux_bytes(fmt, page_tokens, cfg.kv_heads, cfg.head_dim);
        } else {
            const auto blocks_per_page =
                static_cast<std::size_t>(math::ceil_div(page_tokens, block_tokens));
            const auto heads = static_cast<std::size_t>(cfg.kv_heads);
            k_bytes = blocks_per_page * heads * sp.k_block_bytes;
            v_bytes = blocks_per_page * heads * sp.v_block_bytes;
            aux_bytes = blocks_per_page * heads * sp.aux_block_bytes;
        }
        auto& layout = fp.kv_by_format[i];
        layout = gpu::KvFormatFootprint::layered(page_tokens, layers, k_bytes, v_bytes, aux_bytes,
                                                 pool_bytes);
        const bool sealed = kv::is_sealed(fmt);
        const std::size_t seal_ckpt = sealed ? seal_slot_state_bytes(cfg, layers) : std::size_t{0};
        layout.has_slot_checkpoints = sealed;
        layout.bytes_per_checkpoint = seal_ckpt;
        layout.bytes_per_slot_state = sampler_slot + seal_ckpt;
        layout.bytes_per_verify_row = base_verify_row;
        layout.vmm_grow_chunk_bytes = std::size_t{2} << 20;
    }
}

inline void fill_mla_kv_footprints(const ModelConfig& cfg, gpu::ModelFootprint& fp,
                                   kv::Format default_fmt = kv::Format::fp8,
                                   bool allow_low_bit = true,
                                   std::size_t extra_bytes_per_token = 0,
                                   std::uint32_t supported_kv_mask = k_all_kv_formats_mask,
                                   int full_layers_override = -1) noexcept {
    fp.default_kv_format = default_fmt;
    if (cfg.max_position_embeddings > 0 && fp.max_position_embeddings == 0) {
        fp.max_position_embeddings = cfg.max_position_embeddings;
    }
    const std::size_t layers = static_cast<std::size_t>(
        full_layers_override >= 0 ? full_layers_override : cfg.effective_full_visits());
    const std::size_t sampler_slot = sampler_per_slot_state_bytes(cfg.vocab_size);
    const std::size_t base_verify_row =
        sampler_per_verify_row_bytes(cfg.vocab_size) +
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_fmt;
        const kv::Spec sp = kv::spec(fmt, cfg.head_dim > 0 ? cfg.head_dim : 128);
        if ((supported_kv_mask & kv_format_bit(fmt)) == 0u || (!allow_low_bit && sp.is_low_bit)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const kv::MlaSpec mla = kv::mla_spec(fmt, cfg);
        const auto page = static_cast<std::size_t>(mla.page_tokens);
        auto& layout = fp.kv_by_format[i];
        layout = gpu::KvFormatFootprint::layered(
            mla.page_tokens, layers, page * mla.latent_pos_bytes, page * mla.compressed_pos_bytes,
            page * mla.indexer_pos_bytes);
        if (extra_bytes_per_token > 0) {
            layout.index = {vram::sat_add(layout.index.stride_bytes,
                                          extra_bytes_per_token * page),
                            std::max<std::size_t>(layout.index.copies, 1u)};
        }
        layout.has_slot_checkpoints = false;
        layout.bytes_per_checkpoint = 0;
        layout.bytes_per_slot_state = sampler_slot;
        layout.bytes_per_verify_row = base_verify_row;
        layout.vmm_grow_chunk_bytes = std::size_t{2} << 20;
    }
}

enum class KvLayoutKind : std::uint8_t { gqa_qsa, gqa_spec, mla };

struct FamilyFootprintSpec {
    KvLayoutKind kv_layout = KvLayoutKind::gqa_qsa;
    std::uint32_t supported_kv_mask = k_all_kv_formats_mask;
    std::optional<kv::Format> force_default_kv = std::nullopt;
    bool prefer_default_kv = true;
    int full_layers = -1;
    int page_tokens = kernels::attn::k_kv_page_tokens;
    std::size_t extra_kv_bytes_per_token = 0;
    std::size_t extra_kv_bytes_per_page = 0;
    std::size_t base_slot_state_bytes = 0;
    std::size_t family_checkpoint_bytes = 0;
    bool family_has_checkpoints = false;
    std::size_t family_verify_row_bytes = 0;
    std::size_t seal_verify_row_extra_bytes = 0;
    std::size_t seal_fixed_extra_bytes = 0;
    std::size_t base_fixed_bytes = 0;
    std::size_t vmm_grow_chunk_bytes = std::size_t{2} << 20;
    int min_prefill_chunk_tokens = 0;
    int min_verify_rows = 0;
};
static_assert(!std::is_polymorphic_v<FamilyFootprintSpec>);

void finalize_family_footprint(gpu::ModelFootprint& fp, const FamilyFootprintSpec& spec,
                               const FootprintProbeInput& in) noexcept;

using NativeDrafter = draft::Kind (*)(const weights::checkpoint::Bundle&, const ModelConfig&);
using SidecarDrafter = draft::Kind (*)(const weights::checkpoint::Bundle&);

struct TensorNamingSchema {
    std::span<const std::string_view> embed_stems{};
    std::span<const std::string_view> head_stems{};
    std::span<const std::string_view> vision_prefixes{};
    std::span<const std::string_view> drafter_prefixes{};
    std::span<const std::string_view> layer_prefixes{};
    std::span<const std::string_view> expert_markers{};
    std::span<const std::string_view> host_table_markers{};
    std::span<const int> safetensors_sublayer_to_layer{};
    NativeDrafter native_drafter = nullptr;
    SidecarDrafter sidecar_drafter = nullptr;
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
inline constexpr std::array<std::string_view, 15> k_default_vision_prefixes = {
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
    "vision_adapter.",
    "vision_projection.",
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

constexpr TensorNamingSchema standard_tensor_schema(NativeDrafter native_drafter = nullptr) noexcept {
    return TensorNamingSchema{
        .embed_stems = k_default_embed_stems,
        .head_stems = k_default_head_stems,
        .vision_prefixes = k_default_vision_prefixes,
        .drafter_prefixes = k_default_drafter_prefixes,
        .layer_prefixes = k_default_layer_prefixes,
        .expert_markers = k_default_expert_markers,
        .host_table_markers = k_default_host_table_markers,
        .native_drafter = native_drafter,
    };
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

enum class DenseRole { dense, embed, head };

struct DenseTensor {
    const weights::checkpoint::TensorInfo& src;
    DenseRole role;
    const lora::Stack* adapters;
    weights::Dense weight{};
    bool can_repack = false;
    std::size_t fold_bytes = 0;

    DenseTensor(const weights::checkpoint::TensorInfo& ti, DenseRole role_, const lora::Stack* stack = nullptr)
        : src(ti), role(role_), adapters(stack) {
        const auto shape = weights::effective_tensor_shape(src, 2);
        if (shape.size() != 2 || (!src.name.empty() && !is_weight_payload_tensor_name(src.name))) {
            return;
        }
        for (auto dim : shape) {
            SEPPIA_CHECK(dim > 0 && dim <= std::numeric_limits<int>::max(),
                         "invalid dense matrix dimension");
        }
        const bool reversed = src.source_container == weights::Container::gguf;
        weight.rows = static_cast<int>(shape[reversed ? 1 : 0]);
        weight.cols = static_cast<int>(shape[reversed ? 0 : 1]);
        weights::check_tensor(src, {weight.rows, weight.cols});
        weight.format = weights::storage_to_dense(src.storage).value_or(weights::QuantFormat::bf16);
    }

    bool adapted(std::string_view key) const {
        return adapters && lora::has_entries(*adapters, key);
    }

    const lora::Linear* folded_linear() const {
        if (!adapters) return nullptr;
        const auto stem = strip_tensor_weight_suffix(src.name);
        if (stem.empty()) return nullptr;
        if (src.name.ends_with(".weight")) {
            return lora::active_linear(*adapters, src.name);
        }
        return lora::active_linear(*adapters, std::string(stem) + ".weight");
    }

    bool floating() const noexcept {
        return weight.rows > 0 && weights::is_float_storage(src.storage);
    }

    std::size_t tiled_bytes() const noexcept {
        return kernels::dense::s8tc_matrix_bytes(weight.format, weight.rows, weight.cols);
    }

    weights::DensePlanes encoded(bool allow_tiles = false, bool split_q8 = false) {
        if (weight.rows == 0) return {src.bytes};
        const int rows = weight.rows;
        const int cols = weight.cols;
        if (floating()) return {weights::matrix_elements(rows, cols) * sizeof(uint16_t)};
        if (src.storage == weights::Storage::nvfp4_ggml) {
            weight.format = weights::QuantFormat::nvfp4;
            return weights::nvfp4_planes(rows, cols);
        }
        if (allow_tiles) {
            const auto tiled = tiled_bytes();
            if (tiled != 0) {
                weight.layout = weights::DenseLayout::s8tc_16x32;
                return {tiled};
            }
        }
        if (split_q8 && src.storage == weights::Storage::q8_0) {
            return weights::split_q8_planes(rows, cols);
        }
        return {src.bytes};
    }

    weights::DensePlanes stacked(weights::QuantFormat fmt, bool allow_tiles) {
        if (!floating()) return encoded(allow_tiles);
        const auto planes = weights::stacked_float_planes(fmt, weight.rows, weight.cols);
        if (planes.scale_bytes != 0) weight.format = fmt;
        return planes;
    }

    weights::DensePlanes row_quant(weights::QuantFormat fmt) {
        if (fmt != weights::QuantFormat::fp8 && fmt != weights::QuantFormat::int8) {
            return encoded();
        }
        weight.format = fmt;
        return weights::row_quant_planes(weight.rows, weight.cols);
    }
};

inline weights::DensePlanes stacked_layout(DenseTensor& tensor, const FootprintProbeInput& in,
                                         bool allow_tiles = true) {
    if (tensor.role == DenseRole::embed) return tensor.encoded();
    const auto fmt = in.profile.precision.dense;
    if (tensor.role == DenseRole::head) {
        const auto head = in.weight_policy ? in.weight_policy->head : fmt;
        return tensor.stacked(weights::resolve_head_format(head, in.facts),
                              allow_tiles && tensor.src.storage == weights::Storage::q6_k);
    }
    return tensor.stacked(weights::resolve_online_format(fmt, in.facts), allow_tiles);
}

template <class Eligible>
inline bool stack_matching_rows(DenseTensor& tensor, const weights::checkpoint::Bundle& bundle,
                                std::initializer_list<std::string_view> suffixes, Eligible eligible) {
    const std::string_view name = tensor.src.name;
    for (const auto part : suffixes) {
        if (!name.ends_with(part)) continue;
        const std::string prefix(name.substr(0, name.size() - part.size()));
        int rows = 0;
        for (const auto other : suffixes) {
            const auto* ti = bundle.find(prefix + std::string(other));
            if (!ti || tensor.adapted(ti->name)) return false;
            const DenseTensor member(*ti, DenseRole::dense);
            if (member.weight.cols != tensor.weight.cols || !eligible(member)) return false;
            rows = weights::add_matrix_rows(rows, member.weight.rows);
        }
        tensor.weight.rows = part == *suffixes.begin() ? rows : 0;
        return true;
    }
    return false;
}

inline bool stack_float_rows(DenseTensor& tensor, const weights::checkpoint::Bundle& bundle,
                             std::initializer_list<std::string_view> suffixes) {
    return stack_matching_rows(tensor, bundle, suffixes,
                               [](const DenseTensor& member) { return member.floating(); });
}

inline bool f32_vector(std::string_view name) noexcept {
    return name.ends_with("norm.weight") || name.ends_with("norm.bias") ||
           name.ends_with(".ssm_conv1d.weight") || name.ends_with(".ssm_a") ||
           name.ends_with(".ssm_dt.bias") || name.ends_with(".linear_attn.conv1d.weight") ||
           name.ends_with(".linear_attn.A_log") || name.ends_with(".linear_attn.dt_bias");
}

inline bool router_matrix(std::string_view name) noexcept {
    return name.ends_with(".mlp.gate.weight") || name.ends_with(".ffn_gate_inp.weight");
}

inline bool bf16_projection(std::string_view name) noexcept {
    return name.ends_with(".linear_attn.in_proj_a.weight") ||
           name.ends_with(".linear_attn.in_proj_b.weight") || name.ends_with(".ssm_alpha.weight") ||
           name.ends_with(".ssm_beta.weight") || name.ends_with(".ssm_beta_alpha.weight") ||
           name.ends_with(".shared_expert_gate.weight") ||
           name.ends_with(".ffn_gate_inp_shexp.weight") || router_matrix(name);
}

inline bool is_excluded_fp8_repack_tensor(std::string_view name) noexcept {
    const auto stem = strip_tensor_weight_suffix(name);
    return std::ranges::find(k_default_embed_stems, stem) != k_default_embed_stems.end() ||
           std::ranges::find(k_default_head_stems, stem) != k_default_head_stems.end() ||
           bf16_projection(name);
}

struct ProjectionConfig {
    bool native_fp8 = false;
    bool retain_quantized_folds = false;
    std::size_t fold_scratch = 0;
    bool (*extra_bf16_projection)(std::string_view) noexcept = nullptr;
    bool (*extra_fp8_repack_exclude)(std::string_view) noexcept = nullptr;

    bool is_bf16_projection(std::string_view name) const noexcept {
        return bf16_projection(name) || (extra_bf16_projection && extra_bf16_projection(name));
    }

    bool is_excluded_fp8_repack(std::string_view name) const noexcept {
        return is_excluded_fp8_repack_tensor(name) || is_bf16_projection(name) ||
               (extra_fp8_repack_exclude && extra_fp8_repack_exclude(name));
    }
};

inline weights::DensePlanes folded_layout(DenseTensor& tensor, const lora::Linear& target,
                                         const FootprintProbeInput& in,
                                         const weights::checkpoint::Bundle& bundle, ProjectionConfig policy) {
    using F = weights::QuantFormat;
    if (!is_weight_payload_tensor_name(tensor.src.name)) return {};
    const int rows = target.rows, cols = target.cols;
    const auto stage = model::projection_fold_stage(bundle, *tensor.adapters, target.key, rows,
                                                     cols, policy.fold_scratch);
    tensor.fold_bytes = stage.bytes();
    const auto dense = in.profile.precision.dense;
    const bool head = tensor.role == DenseRole::head;
    const bool bf16 = tensor.role == DenseRole::embed || policy.is_bf16_projection(target.key) ||
                      target.key.ends_with(".block_inject_weight.weight");
    const auto fmt = bf16 ? F::bf16
                   : head ? weights::resolve_head_format(in.weight_policy ? in.weight_policy->head
                                                                         : dense, in.facts)
                          : weights::resolve_online_format(dense, in.facts);
    const bool quantized = policy.retain_quantized_folds && !tensor.floating() &&
                           !bf16 && !(head && fmt == F::bf16);
    const bool repack = tensor.role == DenseRole::dense && !policy.is_excluded_fp8_repack(target.key) &&
                        in.dense_repack == gpu::DenseRepackMode::fp8 && in.facts.has_fp8;
    const auto layout = weights::folded_projection(rows, cols, fmt, quantized, repack);
    if (layout.format == F::q8_0) {
        tensor.fold_bytes = checked::add(tensor.fold_bytes, weights::k_align_bytes);
    }
    tensor.weight.rows = rows;
    tensor.weight.cols = cols;
    tensor.weight.format = layout.format;
    return layout.planes;
}

inline std::optional<weights::DensePlanes> scaled_projection_layout(
    DenseTensor& tensor, const FootprintProbeInput& in, const weights::checkpoint::Bundle& bundle,
    ProjectionConfig policy) {
    using F = weights::QuantFormat;
    using S = weights::Storage;
    const auto& src = tensor.src;
    const std::string_view name = src.name;
    const bool fp8 = policy.native_fp8;
    if (name.ends_with(".weight_scale") || name.ends_with(".weight_scale_inv")) {
        const auto stem = strip_tensor_weight_suffix(name);
        if (name.ends_with(".weight_scale") && weights::detect_nvfp4_dense(bundle, stem)) {
            return weights::DensePlanes{};
        }
        const auto* payload = fp8 ? bundle.find(std::string(stem) + ".weight") : nullptr;
        if (payload && payload->storage == S::fp8_e4m3 && payload->shape.size() == 2) {
            return weights::DensePlanes{};
        }
    }
    if (!is_weight_payload_tensor_name(name)) return std::nullopt;
    auto& w = tensor.weight;
    const bool dense = tensor.role == DenseRole::dense;
    if (src.storage == S::u8) {
        const auto names = weights::detect_nvfp4_dense(bundle, strip_tensor_weight_suffix(name));
        if (!names || names->weight != name) {
            SEPPIA_CHECK(!name.ends_with(".weight_packed") && !bundle.contains(src.name + "_scale") &&
                             !bundle.contains(src.name + "_scale_2"),
                         "incomplete NVFP4 projection " + src.name);
            return std::nullopt;
        }
        w.cols = weights::add_matrix_rows(w.cols, w.cols);
        const auto source = weights::read_nvfp4_dense_source(bundle, *names, w.rows, w.cols);
        const bool shared = name.find(".mlp.shared_expert.") != std::string_view::npos;
        const bool swizzle = dense && !shared && in.facts.has_block_scaled_mma &&
                             in.supports_nvfp4_gemm;
        const bool repack = fp8 && shared && !in.facts.has_block_scaled_mma && in.facts.has_fp8;
        const auto layout = weights::nvfp4_layout(w.rows, w.cols, source.factors.act_scale, swizzle,
                                                repack);
        w.format = layout.format;
        return layout.planes;
    }
    if (src.storage != S::fp8_e4m3) return std::nullopt;
    const auto source = weights::detect_fp8_dense(bundle, src, w.rows, w.cols);
    if (!source) return std::nullopt;
    SEPPIA_CHECK(fp8, "unsupported native FP8 dense weight " + src.name);
    if (dense && source->stackable(w.rows, w.cols)) {
        auto accepts = [&](const DenseTensor& member) {
            const auto part = weights::detect_fp8_dense(bundle, member.src, member.weight.rows,
                                                      member.weight.cols);
            return part && part->format == source->format &&
                   part->stackable(member.weight.rows, member.weight.cols);
        };
        if (!stack_matching_rows(tensor, bundle, {".self_attn.q_proj.weight",
                                                  ".self_attn.k_proj.weight",
                                                  ".self_attn.v_proj.weight"}, accepts)) {
            stack_matching_rows(tensor, bundle, {".linear_attn.in_proj_qkv.weight",
                                                 ".linear_attn.in_proj_z.weight"}, accepts);
        }
        if (!w.rows) return weights::DensePlanes{};
    }
    const auto target = dense && !policy.is_bf16_projection(name)
                            ? weights::resolve_online_format(in.profile.precision.dense, in.facts)
                            : F::bf16;
    const auto layout = weights::fp8_layout(source->format, target, w.rows, w.cols);
    w.format = layout.format;
    return layout.planes;
}

inline weights::DensePlanes gguf_projection_layout(DenseTensor& tensor,
                                                const FootprintProbeInput& in,
                                                const weights::checkpoint::Bundle& bundle,
                                                bool tiles, bool allow_fp8) {
    using Projection = weights::QuantizedProjection;
    const auto& src = tensor.src;
    const std::string_view name = src.name;
    const bool repack = in.dense_repack == gpu::DenseRepackMode::fp8 && in.facts.has_fp8;
    const auto accept = [&](const Projection& layout) {
        tensor.can_repack = layout.can_repack;
        tensor.weight.rows = layout.rows;
        return layout.planes;
    };
    const auto stack = [&]<std::size_t N>(const std::string_view (&parts)[N], bool raw)
        -> std::optional<weights::DensePlanes> {
        for (const auto part : parts) {
            if (!name.ends_with(part)) continue;
            const std::string prefix(name.substr(0, name.size() - part.size()));
            Projection::Part sources[N]{};
            for (std::size_t i = 0; i < N; ++i) {
                const auto* t = bundle.find(prefix + std::string(parts[i]));
                if (!t || tensor.adapted(t->name)) return std::nullopt;
                const DenseTensor member(*t, DenseRole::dense);
                if (member.weight.cols != tensor.weight.cols ||
                    (!raw && (member.weight.rows % 16) != 0)) return std::nullopt;
                sources[i] = {t, member.weight.rows};
            }
            const auto layout = Projection::select(sources, tensor.weight.cols,
                {.allow_tiles = tiles, .repack_fp8 = repack, .allow_raw = raw});
            if (!layout) return std::nullopt;
            if (part != parts[0]) return weights::DensePlanes{};
            return accept(*layout);
        }
        return std::nullopt;
    };
    if (auto qkv = stack({".attn_q.weight", ".attn_k.weight", ".attn_v.weight"}, true)) {
        return *qkv;
    }
    if (auto gdn = stack({".attn_qkv_gate.weight", ".ssm_beta_alpha.weight"}, false)) {
        return *gdn;
    }
    const Projection::Part single[] = {{&src, tensor.weight.rows}};
    const auto layout = Projection::select(single, tensor.weight.cols,
        {.allow_tiles = tiles, .allow_fp8 = allow_fp8, .repack_fp8 = repack});
    return layout ? accept(*layout) : tensor.encoded(tiles);
}

inline bool has_merged_projection(const weights::checkpoint::Bundle& bundle, std::string_view name) {
    if (!name.ends_with(".weight")) return false;
    name.remove_suffix(7);
    const auto pos = name.rfind('.');
    if (pos == std::string_view::npos) return false;
    const auto part = name.substr(pos + 1);
    const auto has = [&](const char* suffix) {
        return bundle.contains(std::string(name.substr(0, pos + 1)) + suffix);
    };
    if (part == "attn_q" || part == "attn_k" || part == "attn_v") return has("attn_qkv.weight");
    if (part == "attn_qkv" || part == "attn_gate") return has("attn_qkv_gate.weight");
    if (part == "ssm_beta" || part == "ssm_alpha") return has("ssm_beta_alpha.weight");
    if (part == "ffn_norm") return has("post_attention_norm.weight");
    return false;
}

inline weights::DensePlanes stacked_projection_layout(DenseTensor& tensor,
                                                     const FootprintProbeInput& in,
                                                     const weights::checkpoint::Bundle& bundle,
                                                     ProjectionConfig policy,
                                                     bool allow_tiles = true) {
    if (const auto* target = tensor.folded_linear()) {
        return folded_layout(tensor, *target, in, bundle, policy);
    }
    const std::string_view name = tensor.src.name;
    if (tensor.role == DenseRole::dense) {
        if (tensor.src.source_container == weights::Container::gguf &&
            has_merged_projection(bundle, name)) return {};
        if (f32_vector(name)) return weights::vector_planes<float>(tensor.src.numel());
        if (router_matrix(name)) return weights::vector_planes<uint16_t>(tensor.src.numel());
        if (tensor.src.source_container == weights::Container::gguf && tensor.weight.rows &&
            !tensor.floating()) {
            return gguf_projection_layout(tensor, in, bundle, allow_tiles,
                                          !policy.is_excluded_fp8_repack(name));
        }
    }
    if (!tensor.floating() && tensor.src.source_container == weights::Container::safetensors) {
        if (auto scaled = scaled_projection_layout(tensor, in, bundle, policy)) return *scaled;
    }
    if (tensor.role != DenseRole::dense || !tensor.floating()) {
        return stacked_layout(tensor, in, allow_tiles);
    }
    if (tensor.src.source_container == weights::Container::safetensors) {
        const bool stacked =
            stack_float_rows(tensor, bundle, {".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
                                              ".self_attn.v_proj.weight"}) ||
            stack_float_rows(tensor, bundle, {".linear_attn.in_proj_qkv.weight",
                                              ".linear_attn.in_proj_z.weight",
                                              ".linear_attn.in_proj_b.weight",
                                              ".linear_attn.in_proj_a.weight"}) ||
            stack_float_rows(tensor, bundle, {".linear_attn.in_proj_qkv.weight",
                                              ".linear_attn.in_proj_z.weight"});
        if (stacked) return tensor.weight.rows ? stacked_layout(tensor, in) : weights::DensePlanes{};
        if (stack_float_rows(tensor, bundle, {".linear_attn.in_proj_b.weight",
                                              ".linear_attn.in_proj_a.weight"})) {
            return tensor.weight.rows ? tensor.encoded() : weights::DensePlanes{};
        }
    }
    if (policy.is_bf16_projection(name)) return tensor.encoded();
    return stacked_layout(tensor, in);
}

inline std::size_t s8tc_repacked_bytes(const weights::checkpoint::TensorInfo& ti) {
    return DenseTensor(ti, DenseRole::dense).tiled_bytes();
}

inline std::size_t storage_tensor_bytes(const weights::checkpoint::TensorInfo& ti,
                                        weights::QuantFormat dense_fmt) {
    DenseTensor tensor(ti, DenseRole::dense);
    return tensor.stacked(dense_fmt, true).reserved_bytes();
}

inline bool is_host_scalar_scale_tensor(std::string_view name,
                                        const weights::checkpoint::TensorInfo& ti) noexcept {
    if (!name.ends_with(".scale") && !name.ends_with(".weight_scale_2") &&
        !name.ends_with(".weight_global_scale") && !name.ends_with(".mcg") &&
        !name.ends_with(".mul1")) {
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
        const weights::checkpoint::Bundle bundle(path);
        for (const auto& tensor : bundle.tensors()) {
            if (pred(std::string_view{tensor.name})) return true;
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
    name.remove_prefix(pfx.size());
    const auto dot = name.find('.');
    if (dot == 0 || dot == std::string_view::npos || name.front() == '-') return -1;
    int index = 0;
    const auto* end = name.data() + dot;
    const auto [ptr, error] = std::from_chars(name.data(), end, index);
    return error == std::errc{} && ptr == end ? index : -1;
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

inline gpu::DrafterLayout probe_external_drafter_footprint(
    const std::filesystem::path& drafter_path, const gpu::Profile& profile,
    int target_vocab = 0,
    dflash2::ShortlistMode mode = dflash2::ShortlistMode::compact_q4, int vocab_override = 0,
    SidecarDrafter sidecar_drafter = nullptr) {
    SEPPIA_CHECK(!drafter_path.empty(), "missing external drafter path");
    const auto format = profile.precision.draft.value_or(
        profile.precision.dense == weights::QuantFormat::bf16 ? weights::QuantFormat::bf16
                                                              : weights::QuantFormat::int8);
    gpu::DrafterLayout layout;
    if (dflash2::is_dflash2_checkpoint(drafter_path)) {
        const auto cfg = dflash2::load_config(drafter_path);
        const auto sizes = dflash2::estimate_dflash2_runtime_footprint(
            cfg, format, mode, vocab_override, target_vocab, profile.ctx.tokens);
        layout.storage = {sizes.bytes, vram::sat_add(sizes.bytes, sizes.headroom_bytes)};
        layout.neural_slot_bytes = sizes.neural_slot_bytes;
        layout.max_neural_slots = sizes.max_neural_slots;
        layout.tap_count = cfg.num_taps();
        return layout;
    }

    const weights::checkpoint::Bundle bundle(drafter_path);
    SEPPIA_CHECK(!bundle.tensors().empty(), "external drafter has no tensors");
    if (sidecar_drafter) layout.native = sidecar_drafter(bundle);
    std::size_t total = 0;
    for (const auto& tensor : bundle.tensors()) {
        if (is_embed_tensor_name(tensor.name) || is_head_tensor_name(tensor.name)) continue;
        total = checked::add(total, storage_tensor_bytes(tensor, format));
    }
    layout.storage = gpu::WorkingSet{total};
    return layout;
}

struct StackedLayout {
    weights::DensePlanes operator()(DenseTensor& tensor, const FootprintProbeInput& in,
                                  const weights::checkpoint::Bundle&) const {
        return stacked_layout(tensor, in);
    }
};

inline std::optional<weights::QuantFormat> infer_moe_expert_format(
    const weights::checkpoint::TensorInfo& ti, const weights::checkpoint::Bundle& bundle) {
    const std::string_view name = ti.name;
    if (ti.storage == weights::Storage::nvfp4_ggml) return weights::QuantFormat::nvfp4;
    if (name.starts_with("blk.")) return weights::storage_to_expert(ti.storage);
    if (ti.storage == weights::Storage::fp8_e4m3) {
        return bundle.contains(std::string(name) + "_scale_inv")
                   ? std::optional<weights::QuantFormat>{weights::QuantFormat::fp8_block}
                   : std::nullopt;
    }
    if (ti.storage == weights::Storage::u8) {
        const auto stem = strip_tensor_weight_suffix(name);
        if (!stem.empty() && (bundle.contains(std::string(stem) + ".weight_scale_2") ||
                              bundle.contains(std::string(stem) + ".weight_global_scale"))) {
            return weights::QuantFormat::nvfp4;
        }
        return std::nullopt;
    }
    if (name.ends_with(".trellis") && ti.storage == weights::Storage::i16) {
        const auto stem = strip_tensor_weight_suffix(name);
        if (!stem.empty() && bundle.contains(std::string(stem) + ".mcg")) {
            return weights::QuantFormat::exl3;
        }
        return std::nullopt;
    }
    return weights::storage_to_expert(ti.storage);
}

struct WordTableConfig {
    bool reload_tied_head = false;
    bool native_host_only = false;
    void (*host_table)(const weights::checkpoint::Bundle&, const ModelConfig&, gpu::ModelFootprint&) = nullptr;
    ProjectionConfig fold_policy{};
};

template <class SelectLayout = StackedLayout, class OpenAdapters = std::nullptr_t>
inline gpu::ModelFootprint probe_standard_footprint(
    const FootprintProbeInput& in, const TensorNamingSchema& schema = {},
    weights::checkpoint::Bundle* bundle_out = nullptr, SelectLayout select = {},
    WordTableConfig tables = {}, OpenAdapters open_adapters = {}) {
    const ModelConfig& cfg = in.config;
    const gpu::Profile& profile = in.profile;
    gpu::ModelFootprint fp{};
    fp.num_layers = cfg.num_layers;
    if (cfg.is_mla()) {
        fill_mla_kv_footprints(cfg, fp, kv::Format::fp8, true);
    } else {
        fill_gqa_kv_footprints(cfg, fp, kv::Format::fp8, true);
    }


    const std::size_t hidden = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t vocab = static_cast<std::size_t>(std::max(1, cfg.vocab_size));
    const std::size_t prefill_chunk =
        static_cast<std::size_t>(std::max(1, profile.prefill_chunk_tokens));
    fp.decode_scratch_bytes =
        vram::sat_add(std::max<std::size_t>(std::size_t{64} << 20, hidden * 16384u),
                      kernels::dense::q8_workspace_bytes());
    fp.prefill = gpu::WorkingSet{
        std::max<std::size_t>(std::size_t{128} << 20, prefill_chunk * hidden * 32u)};
    fp.max_prefill_chunk_tokens = std::max(1, profile.prefill_chunk_tokens);
    fp.aux_pinned_ram_bytes = std::size_t{64} << 20;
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
        SEPPIA_CHECK(in.loras.empty(), "LoRA requires a target checkpoint");
        fp.embed_bytes = vocab * hidden * sizeof(uint16_t);
        fp.lm_head_bytes = vocab * hidden * sizeof(uint16_t);
        if (in.use_pruned_unembed) {
            const weights::Dense head{.rows = cfg.vocab_size, .cols = cfg.hidden};
            fp.pruned_unembed_bytes = kernels::head::pruned::reserve_bytes(head, cfg.vocab_size);
        }
        if (in.has_drafter && in.drafter_path.has_value() && !in.drafter_path->empty()) {
            fp.drafter = probe_external_drafter_footprint(
                *in.drafter_path, profile, cfg.vocab_size, dflash2::ShortlistMode::compact_q4,
                in.drafter_vocab_override, schema.sidecar_drafter);
        }
        if (in.has_drafter && fp.drafter.tap_count == 0 && in.drafter_tap_count > 0) {
            fp.drafter.tap_count = in.drafter_tap_count;
        }
        fp.drafter.unembed.rows = cfg.vocab_size;
        fp.drafter.unembed.cols = cfg.hidden;
        return fp;
    }

    weights::checkpoint::Bundle bundle(in.model_path, extras,
                              weights::checkpoint::BundleOptions{.allow_override = has_ple_override});
    std::optional<lora::Stack> adapters;
    if (!in.loras.empty()) {
        if constexpr (std::is_same_v<OpenAdapters, std::nullptr_t>) {
            throw std::invalid_argument("target has no LoRA resolver");
        } else {
            adapters.emplace(open_adapters(bundle));
        }
    }
    const auto* stack = adapters ? &*adapters : nullptr;
    const auto measure = [&](DenseTensor& tensor) {
        const auto planes = [&] {
            if (const auto* target = tensor.folded_linear()) {
                return folded_layout(tensor, *target, in, bundle, tables.fold_policy);
            }
            return select(tensor, in, bundle);
        }();
        fp.lora_stage_bytes = std::max(fp.lora_stage_bytes, tensor.fold_bytes);
        return planes;
    };
    const weights::checkpoint::TensorInfo* embed_source = nullptr;
    weights::Dense selected_head{}, selected_embed{};
    auto embed = Bump::measure();
    auto head = Bump::measure();
    auto dense = Bump::measure();
    auto drafter = Bump::measure();
    struct ExpertTensors {
        std::size_t bytes = 0;
        std::array<std::size_t, 6> planes{};
    };
    std::map<int, ExpertTensors> experts;
    bool has_moe_weight_tensor = false;
    bool all_moe_cpu_miss_supported = true;

    for (const auto& ti : bundle.tensors()) {
        const std::string_view name = ti.name;
        if (is_input_scale_tensor_name(name)) continue;
        if (is_host_table_tensor_name(name, schema)) {
            if (!tables.host_table) fp.aux_mmap_bytes = checked::add(fp.aux_mmap_bytes, ti.bytes);
            continue;
        }
        if (is_vision_tensor_name(name, schema)) continue;
        if (is_drafter_tensor_name(name, schema) ||
            is_embedded_mtp_layer_tensor(name, cfg.num_layers)) {
            drafter.alloc(ti.bytes);
            continue;
        }
        const bool is_embed = is_embed_tensor_name(name, schema);
        if (is_embed || is_head_tensor_name(name, schema)) {
            if (is_host_scalar_scale_tensor(name, ti)) continue;
            DenseTensor tensor(ti, is_embed ? DenseRole::embed : DenseRole::head, stack);
            const auto planes = measure(tensor);
            auto& selected = is_embed ? selected_embed : selected_head;
            if (selected.rows == 0 && is_weight_payload_tensor_name(name)) {
                if (is_embed) embed_source = &ti;
                selected = tensor.weight;
                const auto stem = strip_tensor_weight_suffix(name);
                if (name.ends_with(".trellis") && !tensor.folded_linear()) {
                    selected = weights::exl3_dense_layout(bundle, stem, cfg.vocab_size, cfg.hidden);
                } else if (selected.format != weights::QuantFormat::nvfp4 &&
                           ti.storage == weights::Storage::u8 && !tensor.folded_linear() &&
                           weights::detect_nvfp4_dense(bundle, stem)) {
                    selected.format = weights::QuantFormat::nvfp4;
                    selected.cols = weights::add_matrix_rows(selected.cols, selected.cols);
                }
            }
            planes.bind(is_embed ? embed : head);
            continue;
        }
        if (cfg.experts > 0 && is_moe_expert_tensor_name(name, schema)) {
            int l = parse_layer_index(name, schema);
            if (l >= 0 && !schema.safetensors_sublayer_to_layer.empty() &&
                !name.starts_with("blk.") &&
                static_cast<std::size_t>(l) < schema.safetensors_sublayer_to_layer.size()) {
                l = schema.safetensors_sublayer_to_layer[static_cast<std::size_t>(l)];
            }
            if (l >= 0) {
                auto& tensors = experts[l];
                tensors.bytes = checked::add(tensors.bytes, ti.bytes);
                if (name.starts_with("blk.") && !is_moe_aux_meta_tensor(name)) {
                    const auto first = name.ends_with("ffn_down_exps.weight") ? 3 : 0;
                    if (ti.storage == weights::Storage::nvfp4_ggml) {
                        auto& codes = tensors.planes[first];
                        auto& scales = tensors.planes[first + 1];
                        const auto units = ti.numel();
                        if (units % checked::mul(cfg.experts, 16)) {
                            throw std::invalid_argument("incomplete NVFP4 expert plane");
                        }
                        codes = checked::add(codes, units / 2);
                        scales = checked::add(scales, units / 16);
                        tensors.planes[first + 2] = checked::mul(cfg.experts, sizeof(float));
                    } else {
                        auto& plane = tensors.planes[first];
                        plane = checked::add(plane, ti.bytes);
                    }
                }
                if (!is_moe_aux_meta_tensor(name)) {
                    has_moe_weight_tensor = true;
                    const auto fmt = infer_moe_expert_format(ti, bundle);
                    if (!fmt.has_value() ||
                        !supports_cpu_miss_compute_format(*fmt, weights::ExpertLayout::row_major)) {
                        all_moe_cpu_miss_supported = false;
                    }
                }
                continue;
            }
        }
        if (is_host_scalar_scale_tensor(name, ti)) continue;
        DenseTensor tensor(ti, DenseRole::dense, stack);
        measure(tensor).bind(dense);
        fp.has_gguf_quant_dense |= tensor.can_repack;
    }

    fp.embed_bytes = embed.used_bytes();
    fp.lm_head_bytes = head.used_bytes();
    const auto factors = stack ? lora::factor_layout(*stack) : lora::FactorLayout{};
    fp.static_dense_bytes = checked::add(dense.used_bytes(), factors.resident_bytes);
    fp.lora_stage_bytes = std::max(fp.lora_stage_bytes, factors.stage_bytes);
    if (tables.host_table) tables.host_table(bundle, cfg, fp);
    if (embed_source && tables.native_host_only) {
        const auto layout = weights::host_embedding_layout(*embed_source, selected_embed.rows,
                                                           selected_embed.cols);
        fp.supports_embed_host = layout.has_value();
        if (layout) fp.embed_host_payload_bytes = layout->bytes;
    }
    if (embed_source && !selected_head.rows) {
        if (tables.reload_tied_head && selected_embed.format != weights::QuantFormat::exl3) {
            DenseTensor tied(*embed_source, DenseRole::head, stack);
            fp.lm_head_bytes = measure(tied).reserved_bytes();
            selected_head = tied.weight;
        } else {
            fp.lm_head_bytes = fp.embed_bytes;
            if (!tables.reload_tied_head) fp.embed_bytes = 0;
            selected_head = selected_embed;
        }
    }
    if (in.use_pruned_unembed) {
        fp.pruned_unembed_bytes =
            kernels::head::pruned::reserve_bytes(selected_head, cfg.vocab_size);
    }

    if (in.has_drafter) {
        const auto mode = selected_head.format == weights::QuantFormat::exl3
                              ? dflash2::ShortlistMode::strips
                              : dflash2::ShortlistMode::compact_q4;
        if (in.drafter_path && !in.drafter_path->empty()) {
            fp.drafter = probe_external_drafter_footprint(
                *in.drafter_path, profile, cfg.vocab_size, mode, in.drafter_vocab_override,
                schema.sidecar_drafter);
        } else if (profile.drafter != draft::Kind::none && profile.drafter != draft::Kind::suffix &&
                   profile.drafter != draft::Kind::dflash2) {
            fp.drafter.storage = gpu::WorkingSet{drafter.used_bytes()};
            if (schema.native_drafter) fp.drafter.native = schema.native_drafter(bundle, cfg);
        }
        if (fp.drafter.tap_count == 0 && in.drafter_tap_count > 0) {
            fp.drafter.tap_count = in.drafter_tap_count;
        }
        auto& unembed = fp.drafter.unembed;
        unembed = selected_head;
        if (unembed.rows <= 0) unembed.rows = cfg.vocab_size;
        if (unembed.cols <= 0) unembed.cols = cfg.hidden;
    }

    if (cfg.experts > 0) {
        for (const auto& [layer, tensors] : experts) {
            if (tensors.bytes == 0) continue;
            auto strides = tensors.planes;
            const auto payload = checked::align_up(tensors.bytes, weights::k_align_bytes);
            const auto slab = checked::ceil_div(payload, cfg.experts);
            for (auto& plane : strides) {
                if (plane % cfg.experts) throw std::invalid_argument("incomplete expert plane");
                plane /= cfg.experts;
            }
            fp.moe_layers.push_back(gpu::LayerExpertFootprint{
                .layer = layer,
                .experts = cfg.experts,
                .top_k = cfg.top_k,
                .expert_slab_bytes = slab,
                .size_class_id = 0,
                .plane_strides = strides,
            });
        }
        fp.supports_cpu_miss_compute =
            has_moe_weight_tensor && all_moe_cpu_miss_supported && !fp.moe_layers.empty();
        if (fp.supports_cpu_miss_compute) {
            fp.measure_hybrid_stage_bytes = measure_spill_hybrid_stage_bytes;
        }
    }

    if (bundle_out != nullptr) {
        *bundle_out = std::move(bundle);
    }
    return fp;
}

}  // namespace seppia::models
