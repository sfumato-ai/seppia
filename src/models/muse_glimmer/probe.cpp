#include "models/muse_glimmer/probe.h"
#include "models/muse_glimmer/vision_layout.h"

#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/math.h"
#include "core/json.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/weight_layout.h"
#include "models/muse_glimmer/names.h"
#include "models/muse_glimmer/prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("muse_glimmer") != std::string_view::npos ||
           lower_arch.find("muse-glimmer") != std::string_view::npos ||
           lower_arch.find("museglimmer") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return default_model_config(); }

int infer_periodic_full_interval(std::span<const uint8_t> is_sliding) noexcept {
    const int n = static_cast<int>(is_sliding.size());
    if (n <= 0) return 0;
    int first_full = -1;
    for (int i = 0; i < n; ++i) {
        if (is_sliding[static_cast<std::size_t>(i)] == 0u) {
            first_full = i;
            break;
        }
    }
    if (first_full < 0) return 0;
    const int interval = first_full + 1;
    for (int i = 0; i < n; ++i) {
        const bool expected_sliding = ((i + 1) % interval) != 0;
        if ((is_sliding[static_cast<std::size_t>(i)] != 0u) != expected_sliding) return 0;
    }
    return interval;
}

std::vector<uint8_t> parse_gguf_sliding_pattern(const gguf::File& file, std::string_view prefix,
                                                int num_layers) {
    const gguf::Array* arr =
        file.kv_array(std::string(prefix) + "attention.sliding_window_pattern");
    if (arr == nullptr) return {};
    if (arr->size() != static_cast<std::size_t>(num_layers)) {
        throw std::invalid_argument(
            "muse_glimmer: gguf attention.sliding_window_pattern length mismatch");
    }
    std::vector<uint8_t> flags(static_cast<std::size_t>(num_layers), 0u);
    if (const auto* bv = std::get_if<std::vector<bool>>(&arr->data)) {
        for (int i = 0; i < num_layers; ++i) {
            flags[static_cast<std::size_t>(i)] = (*bv)[static_cast<std::size_t>(i)] ? 1u : 0u;
        }
        return flags;
    }
    if (const auto* u8v = std::get_if<std::vector<uint8_t>>(&arr->data)) {
        for (int i = 0; i < num_layers; ++i) {
            const uint8_t v = (*u8v)[static_cast<std::size_t>(i)];
            if (v > 1u) {
                throw std::invalid_argument(
                    "muse_glimmer: gguf attention.sliding_window_pattern value out of range");
            }
            flags[static_cast<std::size_t>(i)] = v;
        }
        return flags;
    }
    if (const auto* u32v = std::get_if<std::vector<uint32_t>>(&arr->data)) {
        for (int i = 0; i < num_layers; ++i) {
            const uint32_t v = (*u32v)[static_cast<std::size_t>(i)];
            if (v > 1u) {
                throw std::invalid_argument(
                    "muse_glimmer: gguf attention.sliding_window_pattern value out of range");
            }
            flags[static_cast<std::size_t>(i)] = static_cast<uint8_t>(v);
        }
        return flags;
    }
    throw std::invalid_argument(
        "muse_glimmer: unsupported gguf attention.sliding_window_pattern element type");
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    cfg = parse_arch_json(view).to_model_config();
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    cfg = parse_arch_gguf(file, pfx).to_model_config();
}

ArchParams arch_from_model_config(const ModelConfig& cfg) {
    ArchParams arch{};
    if (cfg.hidden > 0) arch.hidden = cfg.hidden;
    if (cfg.num_layers > 0) arch.num_layers = cfg.num_layers;
    if (cfg.q_heads > 0) arch.q_heads = cfg.q_heads;
    if (cfg.kv_heads > 0) arch.kv_heads = cfg.kv_heads;
    if (cfg.head_dim > 0) arch.head_dim = cfg.head_dim;
    if (cfg.inter_size > 0) arch.inter_size = cfg.inter_size;
    if (cfg.vocab_size > 0) arch.vocab_size = cfg.vocab_size;
    if (cfg.sliding_window > 0) arch.sliding_window_tokens = cfg.sliding_window;
    if (cfg.full_attn_interval > 0) arch.full_attn_interval = cfg.full_attn_interval;
    if (cfg.orig_max_pos > 0) arch.max_pos_tokens = cfg.orig_max_pos;
    if (cfg.rope_theta > 0.0f) arch.rope_theta = cfg.rope_theta;
    if (cfg.rms_norm_eps > 0.0f) arch.rms_norm_eps = cfg.rms_norm_eps;
    if (cfg.rope_kind == RopeKind::neox || cfg.rope_kind == RopeKind::interleaved) {
        arch.rope_kind = cfg.rope_kind;
    }
    arch.has_vision = cfg.has_vision;
    arch.populate_default_schedule();
    return arch;
}

constexpr TensorNamingSchema k_muse_glimmer_schema = standard_tensor_schema();

gpu::ModelFootprint compute_footprint(const FootprintProbeInput& in) {
    ArchParams arch{};
    if (!in.model_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(in.model_path, ec) && !ec) {
            arch = load_arch_params(in.model_path);
        } else {
            arch = in.config.hidden > 0 ? arch_from_model_config(in.config) : default_arch_params();
        }
    } else {
        arch = in.config.hidden > 0 ? arch_from_model_config(in.config) : default_arch_params();
    }

    FootprintProbeInput eff = in;
    eff.config = arch.to_model_config();
    auto select = [](DenseTensor& tensor, const FootprintProbeInput& input,
                     const checkpoint::Bundle& bundle) {
        if (f32_vector(tensor.src.name)) return model::vector_planes<float>(tensor.src.numel());
        if (!tensor.floating() && tensor.src.source_container == weights::Container::safetensors) {
            FootprintProbeInput native_in = input;
            native_in.profile.precision.dense = weights::DenseFormat::bf16;
            if (const auto* target = tensor.folded_linear()) {
                return folded_layout(tensor, *target, native_in, bundle,
                                     ProjectionConfig{.native_fp8 = true});
            }
            if (auto scaled = scaled_projection_layout(
                    tensor, native_in, bundle, ProjectionConfig{.native_fp8 = true})) {
                return *scaled;
            }
        }
        if (tensor.role == DenseRole::embed) return tensor.encoded();
        if (tensor.floating() && tensor.role == DenseRole::dense) {
            return tensor.row_quant(input.profile.precision.dense);
        }
        return tensor.encoded(input.facts.cc_major >= 8, true);
    };
    const auto adapters = [&](const checkpoint::Bundle& bundle) {
        return open_adapters(arch, WeightNames(bundle, arch), eff.loras);
    };
    gpu::ModelFootprint fp =
        probe_standard_footprint(eff, k_muse_glimmer_schema, nullptr, select, {}, adapters);
    fp.supports_nvme_experts = false;

    const bool has_fp8 =
        in.facts.cc_major > 0
            ? in.facts.has_fp8
            : (in.profile.precision.kv == kv::Format::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::mxfp8);
    const kv::Format def_kv = default_kv_format(has_fp8);
    fp.default_kv_format = def_kv;
    fp.prefer_default_kv_format = true;

    const std::size_t full_layers = static_cast<std::size_t>(arch.num_full_layers());
    const int page_tokens = kernels::attn::k_kv_page_tokens;
    const std::size_t swa_bytes = swa_ring_slot_bytes(arch);
    const std::size_t sampler_slot_bytes = sampler_per_slot_state_bytes(arch.vocab_size);
    const std::size_t verify_row_bytes =
        sampler_per_verify_row_bytes(arch.vocab_size) +
        static_cast<std::size_t>(std::max(0, arch.vocab_size)) * sizeof(float);
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = def_kv;
        if (!is_supported_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        auto& kv_fp = fp.kv_by_format[i];
        kv_fp = gpu::KvFormatFootprint::layered(
            page_tokens, full_layers,
            kernels::attn::gqa_k_bytes(fmt, page_tokens, arch.kv_heads, arch.head_dim),
            kernels::attn::gqa_v_bytes(fmt, page_tokens, arch.kv_heads, arch.head_dim),
            kernels::attn::gqa_aux_bytes(fmt, page_tokens, arch.kv_heads, arch.head_dim));
        kv_fp.fixed_bytes = estimate_seal_stash_arena_bytes(arch, fmt);
        const std::size_t fmt_seal_bytes =
            kv::is_sealed(fmt)
                ? full_layers * std::size_t{2} *
                      (math::align_up(
                           kernels::attn::gqa_seal_sink_bytes(arch.kv_heads, arch.head_dim),
                           std::size_t{256}) +
                       math::align_up(
                           kernels::attn::gqa_seal_win_bytes(arch.kv_heads, arch.head_dim),
                           std::size_t{256}))
                : std::size_t{0};
        const std::size_t fmt_ckpt_bytes = swa_bytes + fmt_seal_bytes;
        kv_fp.has_slot_checkpoints = (fmt_ckpt_bytes > 0);
        kv_fp.bytes_per_checkpoint = fmt_ckpt_bytes;
        kv_fp.bytes_per_slot_state =
            std::max(fp.bytes_per_slot_state, fmt_ckpt_bytes) + sampler_slot_bytes;
        kv_fp.bytes_per_verify_row = verify_row_bytes;
        kv_fp.vmm_grow_chunk_bytes = std::size_t{2} << 20;
    }

    const kv::Format probe_kv_fmt =
        is_supported_kv_format(in.profile.precision.kv) ? in.profile.precision.kv : def_kv;
    const auto& probe_kv = fp.kv_by_format[static_cast<std::size_t>(probe_kv_fmt)];
    fp.bytes_per_slot_state = probe_kv.bytes_per_slot_state;
    fp.has_slot_checkpoints = probe_kv.has_slot_checkpoints.value_or(false);
    fp.bytes_per_checkpoint = probe_kv.bytes_per_checkpoint;
    fp.bytes_per_verify_row = verify_row_bytes;
    fp.min_verify_rows = k_max_decode_m;
    fp.aliases_prefill_decode_scratch = true;
    const int eff_chunk = std::max(1, in.profile.prefill_chunk_tokens);
    const std::size_t q8_ws_bytes = kernels::dense::q8_workspace_bytes();
    const std::size_t bound_arena_bytes =
        estimate_bound_arena_bytes(arch, eff_chunk, fp.drafter.tap_count);
    const std::size_t prefill_extra_bytes = vram::sat_add(q8_ws_bytes, bound_arena_bytes);
    fp.prefill.minimum_bytes = vram::sat_add(fp.prefill.minimum_bytes, prefill_extra_bytes);
    fp.prefill.preferred_bytes = vram::sat_add(fp.prefill.preferred_bytes, prefill_extra_bytes);
    fp.decode_scratch_bytes = vram::sat_add(fp.decode_scratch_bytes, bound_arena_bytes);

    return fp;
}

}  // namespace

ArchParams parse_arch_json(const JsonProbeView& view) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    if (!text.is_object()) {
        throw std::invalid_argument("muse_glimmer: text config JSON must be an object");
    }

    ArchParams arch{};
    arch.hidden = json_int(text, "hidden_size", arch.hidden);
    arch.num_layers = json_int(text, "num_hidden_layers", arch.num_layers);
    arch.q_heads = json_int(text, "num_attention_heads", arch.q_heads);
    arch.kv_heads = json_int(text, "num_key_value_heads", arch.kv_heads);
    const int derived_hd = (arch.q_heads > 0 && arch.hidden > 0) ? (arch.hidden / arch.q_heads) : 0;
    arch.head_dim = json_int(text, "head_dim", derived_hd > 0 ? derived_hd : arch.head_dim);
    arch.inter_size = json_int(text, "intermediate_size", arch.inter_size);
    arch.vocab_size = json_int(text, "vocab_size", arch.vocab_size);
    arch.sliding_window_tokens = json_int(text, "sliding_window", arch.sliding_window_tokens);
    arch.max_pos_tokens = json_int(text, "max_position_embeddings", arch.max_pos_tokens);
    arch.rms_norm_eps = json_float(text, "rms_norm_eps", arch.rms_norm_eps);
    arch.post_norm_eps = json_float(text, "post_norm_eps", arch.post_norm_eps);
    arch.qk_scale_factor = json_float(text, "qk_scale_factor", arch.qk_scale_factor);
    arch.output_multiplier = json_float(text, "output_multiplier", arch.output_multiplier);
    arch.final_logit_softcapping =
        json_float(text, "final_logit_softcapping", arch.final_logit_softcapping);
    arch.rope_theta = json_float(text, "rope_theta", arch.rope_theta);
    if (const auto it = text.find("rope_parameters"); it != text.end() && it->is_object()) {
        arch.rope_theta = json_float(*it, "rope_theta", arch.rope_theta);
    }
    arch.rope_kind = RopeKind::neox;
    arch.has_centered_layer_norms = true;
    arch.has_vision = root.contains("vision_config") && root["vision_config"].is_object();
    arch.image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", arch.image_token_id));

    const auto lt_it = text.find("layer_types");
    const bool has_layer_types = lt_it != text.end();
    if (has_layer_types) {
        if (!lt_it->is_array() || static_cast<int>(lt_it->size()) != arch.num_layers) {
            throw std::invalid_argument(
                "muse_glimmer: layer_types must be an array matching num_hidden_layers");
        }
        arch.is_sliding.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            const auto& elem = (*lt_it)[static_cast<std::size_t>(i)];
            if (!elem.is_string()) {
                throw std::invalid_argument("muse_glimmer: layer_types entries must be strings");
            }
            const std::string& kind = elem.get_ref<const std::string&>();
            if (kind == "sliding_attention") {
                arch.is_sliding[static_cast<std::size_t>(i)] = 1u;
            } else if (kind == "full_attention") {
                arch.is_sliding[static_cast<std::size_t>(i)] = 0u;
            } else {
                throw std::invalid_argument("muse_glimmer: unsupported layer_types entry '" +
                                            kind + "'");
            }
        }
    }

    const auto lrt_it = text.find("layer_rope_theta");
    const bool has_layer_rope_theta = lrt_it != text.end();
    if (has_layer_rope_theta) {
        if (!lrt_it->is_array() || static_cast<int>(lrt_it->size()) != arch.num_layers) {
            throw std::invalid_argument(
                "muse_glimmer: layer_rope_theta must be an array matching num_hidden_layers");
        }
        arch.layer_rope_theta.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            const auto& elem = (*lrt_it)[static_cast<std::size_t>(i)];
            if (!elem.is_number()) {
                throw std::invalid_argument(
                    "muse_glimmer: layer_rope_theta entries must be numbers");
            }
            arch.layer_rope_theta[static_cast<std::size_t>(i)] = elem.get<float>();
        }
    }

    if (!has_layer_types && !has_layer_rope_theta) {
        arch.populate_default_schedule();
    } else if (has_layer_types && !has_layer_rope_theta) {
        arch.layer_rope_theta.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            arch.layer_rope_theta[static_cast<std::size_t>(i)] =
                arch.is_sliding[static_cast<std::size_t>(i)] != 0u ? arch.rope_theta : 0.0f;
        }
    } else if (!has_layer_types && has_layer_rope_theta) {
        arch.is_sliding.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            arch.is_sliding[static_cast<std::size_t>(i)] =
                arch.layer_rope_theta[static_cast<std::size_t>(i)] > 0.0f ? 1u : 0u;
        }
    }

    arch.full_attn_interval = infer_periodic_full_interval(arch.is_sliding);
    arch.validate();
    return arch;
}

ArchParams parse_arch_gguf(const gguf::File& file, std::string_view prefix) {
    ArchParams arch{};
    arch.hidden = gguf_int(file, prefix, "embedding_length", arch.hidden);
    arch.num_layers = gguf_int(file, prefix, "block_count", arch.num_layers);
    arch.q_heads = gguf_int(file, prefix, "attention.head_count", arch.q_heads);
    arch.kv_heads = gguf_int(file, prefix, "attention.head_count_kv", arch.kv_heads);
    const int derived_hd = (arch.q_heads > 0 && arch.hidden > 0) ? (arch.hidden / arch.q_heads) : 0;
    arch.head_dim = gguf_int(file, prefix, "attention.key_length",
                             derived_hd > 0 ? derived_hd : arch.head_dim);
    arch.inter_size = gguf_int(file, prefix, "feed_forward_length", arch.inter_size);
    if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens");
        toks != nullptr && !toks->empty()) {
        arch.vocab_size = static_cast<int>(toks->size());
    }
    if (const int kv_vocab = gguf_int(file, prefix, "vocab_size", 0); kv_vocab > 0) {
        arch.vocab_size = kv_vocab;
    }
    arch.sliding_window_tokens =
        gguf_int(file, prefix, "attention.sliding_window", arch.sliding_window_tokens);
    arch.max_pos_tokens = gguf_int(file, prefix, "context_length", arch.max_pos_tokens);
    const float base_theta = gguf_float(file, prefix, "rope.freq_base", arch.rope_theta);
    arch.rope_theta = gguf_float(file, prefix, "rope.freq_base_swa", base_theta);
    arch.rms_norm_eps =
        gguf_float(file, prefix, "attention.layer_norm_rms_epsilon", arch.rms_norm_eps);
    arch.post_norm_eps =
        gguf_float(file, prefix, "attention.post_norm_rms_epsilon", arch.post_norm_eps);
    arch.qk_scale_factor = gguf_float(file, prefix, "attention.qk_scale", arch.qk_scale_factor);
    arch.output_multiplier = gguf_float(file, prefix, "logit_scale", arch.output_multiplier);
    arch.final_logit_softcapping =
        gguf_float(file, prefix, "final_logit_softcapping", arch.final_logit_softcapping);
    arch.rope_kind = RopeKind::interleaved;
    arch.has_centered_layer_norms = false;
    arch.has_vision = false;

    std::vector<uint8_t> pattern = parse_gguf_sliding_pattern(file, prefix, arch.num_layers);
    if (!pattern.empty()) {
        arch.is_sliding = std::move(pattern);
        arch.layer_rope_theta.resize(static_cast<std::size_t>(arch.num_layers));
        for (int i = 0; i < arch.num_layers; ++i) {
            arch.layer_rope_theta[static_cast<std::size_t>(i)] =
                arch.is_sliding[static_cast<std::size_t>(i)] != 0u ? arch.rope_theta : 0.0f;
        }
    } else {
        arch.populate_default_schedule();
    }

    arch.full_attn_interval = infer_periodic_full_interval(arch.is_sliding);
    arch.validate();
    return arch;
}

ArchParams load_arch_params(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    if (auto pg = checkpoint::open_primary_gguf(resolved)) {
        const std::string arch_name(pg->kv_string("general.architecture").value_or("muse-glimmer"));
        const std::string pfx = arch_name.empty() ? std::string() : arch_name + ".";
        return parse_arch_gguf(*pg, pfx);
    }
    if (const auto cfg_text = checkpoint::read_optional_meta_text(resolved, "config.json")) {
        const nlohmann::json root = parse::json_checked<nlohmann::json>(*cfg_text);
        const nlohmann::json& text =
            (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"]
                                                                              : root;
        return parse_arch_json(JsonProbeView{root, text});
    }
    return default_arch_params();
}

namespace {

void apply_vision_json(const nlohmann::json& vcfg, VisionConfig& cfg) {
    if (!vcfg.is_object()) return;
    cfg.num_layers = json_int(vcfg, "num_hidden_layers", json_int(vcfg, "depth", cfg.num_layers));
    cfg.hidden = json_int(vcfg, "hidden_size", cfg.hidden);
    cfg.heads = json_int(vcfg, "num_attention_heads", cfg.heads);
    const int derived_hd =
        (cfg.heads > 0 && cfg.hidden > 0 && (cfg.hidden % cfg.heads) == 0)
            ? (cfg.hidden / cfg.heads)
            : cfg.head_dim;
    cfg.head_dim = json_int(vcfg, "head_dim", derived_hd);
    cfg.inter_size = json_int(vcfg, "intermediate_size", cfg.inter_size);
    cfg.patch_size = json_int(vcfg, "patch_size", cfg.patch_size);
    cfg.merge_size =
        json_int(vcfg, "spatial_merge_size", json_int(vcfg, "merge_size", cfg.merge_size));
    const int prev_pos = cfg.pos_emb_size;
    cfg.pos_emb_size = json_int(vcfg, "pos_emb_size", cfg.pos_emb_size);
    if (cfg.pos_emb_size != prev_pos) cfg.window_patches = cfg.pos_emb_size;
    cfg.window_patches =
        json_int(vcfg, "window_patches", json_int(vcfg, "window_size", cfg.window_patches));
    cfg.max_tokens =
        json_int(vcfg, "max_tokens", json_int(vcfg, "max_image_tokens", cfg.max_tokens));
    cfg.adapter_dim = json_int(
        vcfg, "adapter_dim",
        json_int(vcfg, "projector_hidden_size",
                 json_int(vcfg, "vision_adapter_dim", cfg.adapter_dim)));
    cfg.rope_theta = json_float(vcfg, "rope_theta", cfg.rope_theta);
    cfg.norm_eps = json_float(vcfg, "layer_norm_eps", json_float(vcfg, "norm_eps", cfg.norm_eps));
}

void apply_vision_gguf(const gguf::File& file, VisionConfig& cfg) {
    constexpr std::string_view k_pfx = "clip.vision.";
    cfg.num_layers = gguf_int(file, k_pfx, "block_count", cfg.num_layers);
    cfg.hidden = gguf_int(file, k_pfx, "embedding_length", cfg.hidden);
    cfg.heads = gguf_int(file, k_pfx, "attention.head_count", cfg.heads);
    const int derived_hd =
        (cfg.heads > 0 && cfg.hidden > 0 && (cfg.hidden % cfg.heads) == 0)
            ? (cfg.hidden / cfg.heads)
            : cfg.head_dim;
    cfg.head_dim = gguf_int(file, k_pfx, "attention.key_length", derived_hd);
    cfg.inter_size = gguf_int(file, k_pfx, "feed_forward_length", cfg.inter_size);
    cfg.patch_size = gguf_int(file, k_pfx, "patch_size", cfg.patch_size);
    cfg.merge_size = gguf_int(file, k_pfx, "spatial_merge_size", cfg.merge_size);
    const int prev_pos = cfg.pos_emb_size;
    cfg.pos_emb_size = gguf_int(file, k_pfx, "pos_emb_size", cfg.pos_emb_size);
    if (cfg.pos_emb_size != prev_pos) cfg.window_patches = cfg.pos_emb_size;
    cfg.window_patches = gguf_int(file, k_pfx, "window_size", cfg.window_patches);
    cfg.max_tokens = gguf_int(file, k_pfx, "max_tokens", cfg.max_tokens);
    cfg.adapter_dim = gguf_int(file, k_pfx, "adapter_dim", cfg.adapter_dim);
    cfg.rope_theta = gguf_float(file, k_pfx, "rope.freq_base", cfg.rope_theta);
    cfg.norm_eps = gguf_float(file, k_pfx, "attention.layer_norm_epsilon", cfg.norm_eps);
}

bool try_apply_vision_config_json(const std::filesystem::path& path, VisionConfig& cfg) {
    if (path.empty()) return false;
    const std::filesystem::path resolved = checkpoint::try_resolve_model_path(path);
    const std::filesystem::path probe_path = resolved.empty() ? path : resolved;
    const auto cfg_text = checkpoint::read_optional_meta_text(probe_path, "config.json");
    if (!cfg_text.has_value()) return false;
    const nlohmann::json root = parse::json_checked<nlohmann::json>(*cfg_text);
    if (const auto it = root.find("vision_config"); it != root.end() && it->is_object()) {
        apply_vision_json(*it, cfg);
        return true;
    }
    return false;
}

draft::Kind drafter_for_path(const std::filesystem::path& path) {
    return dflash2::is_dflash2_checkpoint(path) ? draft::Kind::dflash2 : draft::Kind::none;
}

}  // namespace

VisionConfig parse_vision_config(const checkpoint::Bundle& bundle,
                                 const std::filesystem::path& model_path) {
    VisionConfig cfg{};
    if (!try_apply_vision_config_json(bundle.path(), cfg)) {
        (void)try_apply_vision_config_json(model_path, cfg);
    }
    if (const gguf::File* gf = bundle.gguf(); gf != nullptr) {
        apply_vision_gguf(*gf, cfg);
    }
    return cfg;
}

VisionConfig parse_vision_config(const std::filesystem::path& vision_path,
                                 const std::filesystem::path& model_path) {
    VisionConfig cfg{};
    if (!try_apply_vision_config_json(vision_path, cfg)) {
        (void)try_apply_vision_config_json(model_path, cfg);
    }
    if (!vision_path.empty()) {
        const std::filesystem::path resolved = checkpoint::try_resolve_model_path(vision_path);
        const std::filesystem::path probe_path = resolved.empty() ? vision_path : resolved;
        if (auto pg = checkpoint::open_primary_gguf(probe_path)) {
            apply_vision_gguf(*pg, cfg);
        }
    }
    return cfg;
}

static vision_host::Layout probe_vision(const checkpoint::Bundle& bundle,
                                        const FootprintProbeInput& in) {
    if (!vision_host::find_first(bundle, {"model.vision_tower.patch_embedder.position_embedding_table.weight",
                                          "vision_tower.patch_embedder.position_embedding_table.weight",
                                          "v.position_embd.weight"})) return {};
    const VisionConfig cfg = parse_vision_config(bundle, in.model_path);
    for (const char* stem : {"model.vision_projection", "vision_projection", "mm.2"}) {
        const auto packed = model::detect_nvfp4_dense(bundle, stem);
        const auto name = packed ? packed->weight : std::string(stem) + ".weight";
        const int cols = packed ? cfg.adapter_dim / 2 : cfg.adapter_dim;
        if (vision_host::has_projection(bundle, {name}, in.config.hidden, cols)) {
            return plan_vision_weights(bundle, cfg, in.config.hidden).layout.footprint();
        }
    }
    return {};
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::muse_glimmer,
        .name = "muse_glimmer",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &compute_footprint,
        .matches_json = nullptr,
        .default_sampling = &default_sampling,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .supports_lora = true,
                .supports_logprobs = true,
                .default_drafter = draft::Kind::none,
                .default_drafter_requires_mtp = false,
                .supported_kv_mask = k_gqa_kv_mask,
                .supported_drafter_mask =
                    drafter_mask(draft::Kind::none, draft::Kind::dflash2, draft::Kind::suffix,
                                 draft::Kind::hybrid),
                .supports_peer_vram_experts = false,
                .supports_ablation = true,
                .supports_vision_resident = true,
                .max_verify_nodes = 16,
                .batch = {.max_slots = 32, .recommended_max_slots = 32,
                          .checkpoint_slots = 16, .max_spec_verify_rows = 128},
            },
        .drafter_for_path = &drafter_for_path,
        .probe_vision = &probe_vision,
    };
    return k_family;
}

}  // namespace seppia::models::muse_glimmer
