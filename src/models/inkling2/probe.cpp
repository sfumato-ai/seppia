#include "models/inkling2/probe.h"
#include "models/inkling2/vision_layout.h"

#include "kernels/dense/dense.h"
#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/load_host.h"
#include "models/inkling2/names.h"
#include "models/inkling2/prompt.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("inkling") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::inkling2_mini(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    cfg.loop_start = json_int(view.text, "loop_start", cfg.loop_start);
    cfg.loop_end = json_int(view.text, "loop_end", cfg.loop_end);
    cfg.loop_passes = json_int(view.text, "loop_passes", cfg.loop_passes);
    if (cfg.vocab_size > k_vocab_unpadded) {
        cfg.vocab_padded = cfg.vocab_size;
        cfg.vocab_size = k_vocab_unpadded;
    }
    cfg.has_mtp = false;
}

void require_gguf_eq(std::string_view key, int got, int expected) {
    if (got != expected) {
        throw std::runtime_error("inkling2 gguf: unsupported " + std::string(key) + "=" +
                                 std::to_string(got) + " (expected " + std::to_string(expected) +
                                 ")");
    }
}

template <class T>
int read_uniform_vec(const std::vector<T>& vec, std::string_view key, int expected_len) {
    if (vec.empty() || (expected_len > 0 && static_cast<int>(vec.size()) != expected_len)) {
        throw std::runtime_error("inkling2 gguf: invalid " + std::string(key) + " array length " +
                                 std::to_string(vec.size()));
    }
    const T first = vec[0];
    for (std::size_t i = 1; i < vec.size(); ++i) {
        if (vec[i] != first) {
            throw std::runtime_error("inkling2 gguf: non-uniform per-layer " + std::string(key) +
                                     " is unsupported");
        }
    }
    if (!std::in_range<int>(first) || static_cast<int>(first) < 0) {
        throw std::runtime_error("inkling2 gguf: out-of-range " + std::string(key));
    }
    return static_cast<int>(first);
}

int read_uniform_layer_int(const gguf::File& file, std::string_view pfx, std::string_view suffix,
                           int expected_len, int fallback) {
    if (pfx.empty()) return fallback;
    const std::string key = std::string(pfx) + std::string(suffix);
    if (const gguf::Array* arr = file.kv_array(key)) {
        return std::visit(
            [&](const auto& vec) -> int {
                using Elem = typename std::decay_t<decltype(vec)>::value_type;
                if constexpr (std::is_integral_v<Elem> && !std::is_same_v<Elem, bool>) {
                    return read_uniform_vec(vec, key, expected_len);
                } else {
                    throw std::runtime_error("inkling2 gguf: " + key +
                                             " must be an integer or integer array");
                }
            },
            arr->data);
    }
    return gguf_int(file, pfx, suffix, fallback);
}

void validate_sliding_pattern(const gguf::File& file, std::string_view pfx) {
    if (pfx.empty()) return;
    const std::string key = std::string(pfx) + "attention.sliding_window_pattern";
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return;
    const auto* bits = std::get_if<std::vector<bool>>(&arr->data);
    if (bits == nullptr || static_cast<int>(bits->size()) != k_layers) {
        throw std::runtime_error("inkling2 gguf: invalid " + key);
    }
    for (int l = 0; l < k_layers; ++l) {
        if ((*bits)[static_cast<std::size_t>(l)] != !is_full_layer(l)) {
            throw std::runtime_error("inkling2 gguf: unsupported " + key + " at layer " +
                                     std::to_string(l));
        }
    }
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const std::string_view arch = file.kv_string("general.architecture").value_or("");
    seppia::model::validate_gguf_arch(arch);

    cfg.q_heads = read_uniform_layer_int(file, pfx, "attention.head_count", cfg.num_layers,
                                         cfg.q_heads);
    cfg.kv_heads = read_uniform_layer_int(file, pfx, "attention.head_count_kv", cfg.num_layers,
                                          cfg.kv_heads);
    cfg.d_rel = gguf_int(file, pfx, "attention.relative_length", cfg.d_rel);
    cfg.rel_extent = gguf_int(file, pfx, "attention.relative_extent", cfg.rel_extent);
    cfg.loop_start = gguf_int(file, pfx, "loop.start", cfg.loop_start);
    cfg.loop_end = gguf_int(file, pfx, "loop.end", cfg.loop_end);
    cfg.loop_passes = gguf_int(file, pfx, "loop.count", cfg.loop_passes);
    cfg.gate_rank = gguf_int(file, pfx, "loop.gate_rank", cfg.gate_rank);

    const int kv_vocab = gguf_int(file, pfx, "vocab_size", 0);
    const int kv_unpadded = gguf_int(file, pfx, "vocab_size_unpadded", 0);
    if (kv_vocab > 0) cfg.vocab_padded = kv_vocab;
    if (kv_unpadded > 0) {
        cfg.vocab_size = kv_unpadded;
    } else if (kv_vocab > 0) {
        if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens");
            toks != nullptr && !toks->empty()) {
            cfg.vocab_size = static_cast<int>(toks->size());
        } else if (kv_vocab == k_vocab_padded) {
            cfg.vocab_size = k_vocab_unpadded;
        }
    }

    if (const auto varying = file.kv_bool(std::string(pfx) + "loop.varying");
        varying.has_value() && *varying) {
        throw std::runtime_error(
            "inkling2 gguf: variable looping (loop.varying=true) is unsupported");
    }

    const int v_len = gguf_int(file, pfx, "attention.value_length", cfg.head_dim);
    const int k_len_swa = gguf_int(file, pfx, "attention.key_length_swa", cfg.head_dim);
    const int v_len_swa = gguf_int(file, pfx, "attention.value_length_swa", cfg.head_dim);
    const int conv_k = gguf_int(file, pfx, "shortconv.l_cache", k_conv_k);
    const int block_layers = gguf_int(file, pfx, "attn_res.block_size", k_block_layers);

    require_gguf_eq("block_count", cfg.num_layers, k_layers);
    require_gguf_eq("embedding_length", cfg.hidden, k_hidden);
    require_gguf_eq("attention.head_count", cfg.q_heads, k_q_heads);
    require_gguf_eq("attention.head_count_kv", cfg.kv_heads, k_kv_heads);
    require_gguf_eq("attention.key_length", cfg.head_dim, k_head_dim);
    require_gguf_eq("attention.value_length", v_len, k_head_dim);
    require_gguf_eq("attention.key_length_swa", k_len_swa, k_head_dim);
    require_gguf_eq("attention.value_length_swa", v_len_swa, k_head_dim);
    require_gguf_eq("expert_feed_forward_length", cfg.inter_size, k_inter);
    require_gguf_eq("expert_count", cfg.experts, k_experts);
    require_gguf_eq("expert_used_count", cfg.top_k, k_top_k);
    require_gguf_eq("attention.relative_length", cfg.d_rel, k_d_rel);
    require_gguf_eq("attention.relative_extent", cfg.rel_extent, k_rel_extent);
    require_gguf_eq("attention.sliding_window", cfg.sliding_window, k_window);
    require_gguf_eq("shortconv.l_cache", conv_k, k_conv_k);
    require_gguf_eq("attn_res.block_size", block_layers, k_block_layers);
    require_gguf_eq("loop.start", cfg.loop_start, k_loop_start);
    require_gguf_eq("loop.end", cfg.loop_end, k_loop_end);
    require_gguf_eq("loop.count", cfg.loop_passes, k_loop_passes);
    require_gguf_eq("loop.gate_rank", cfg.gate_rank, k_gate_rank);
    require_gguf_eq("vocab_size_unpadded", cfg.vocab_size, k_vocab_unpadded);
    if (cfg.vocab_padded < cfg.vocab_size || cfg.vocab_padded > k_vocab_padded) {
        throw std::runtime_error("inkling2 gguf: unsupported vocab_size=" +
                                 std::to_string(cfg.vocab_padded) + " (expected " +
                                 std::to_string(k_vocab_unpadded) + ".." +
                                 std::to_string(k_vocab_padded) + ")");
    }
    validate_sliding_pattern(file, pfx);

    cfg.num_visits = cfg.num_layers + (cfg.loop_passes - 1) * (cfg.loop_end - cfg.loop_start);
    cfg.full_visits = k_full_visits;
    cfg.sliding_visits = k_sliding_visits;
    cfg.rope_kind = RopeKind::alibi_rel;
    cfg.has_mtp = false;
}

constexpr std::array<std::string_view, 1> k_inkling2_embed_stems = {"model.llm.embed"};
constexpr std::array<std::string_view, 1> k_inkling2_head_stems = {"model.llm.unembed"};
constexpr std::array<std::string_view, 1> k_inkling2_drafter_prefixes = {"dspark."};
constexpr std::array<std::string_view, 1> k_inkling2_layer_prefixes = {"model.llm.layers."};

draft::Kind sidecar_drafter(const checkpoint::Bundle& bundle) {
    const auto* gate = bundle.find("layers.0.mlp.gate_proj.weight");
    if (!gate || gate->shape.size() != 2 || !bundle.contains("fuse_weight")) return draft::Kind::none;
    const auto cols = gate->shape[gate->source_container == weights::Container::gguf ? 0 : 1];
    return cols == k_hidden ? draft::Kind::dspark : draft::Kind::none;
}

constexpr TensorNamingSchema k_inkling2_schema{
    .embed_stems = k_inkling2_embed_stems,
    .head_stems = k_inkling2_head_stems,
    .drafter_prefixes = k_inkling2_drafter_prefixes,
    .layer_prefixes = k_inkling2_layer_prefixes,
    .sidecar_drafter = sidecar_drafter,
};

draft::Kind drafter_for_path(const std::filesystem::path& path) {
    if (dflash2::is_dflash2_checkpoint(path)) return draft::Kind::dflash2;
    if (path.empty()) return draft::Kind::none;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return draft::Kind::none;
    try {
        return sidecar_drafter(checkpoint::Bundle(path));
    } catch (...) {
        return draft::Kind::none;
    }
}

gpu::ModelFootprint probe_inkling2_footprint(const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    if (eff.config.hidden == 0) eff.config = default_config();
    const ModelConfig& cfg = eff.config;
    auto select = [](DenseTensor& tensor, const FootprintProbeInput& input,
                     const checkpoint::Bundle&) {
        if (tensor.role == DenseRole::head && tensor.weight.rows >= k_vocab_unpadded &&
            tensor.weight.cols == input.config.hidden) {
            tensor.weight.rows = k_logits_stride;
            if (!tensor.floating() && tensor.src.storage != weights::Storage::nvfp4_ggml) {
                const auto bytes = weights::storage_bytes(tensor.src.storage, tensor.weight.cols,
                                                          k_logits_stride);
                SEPPIA_CHECK(bytes.has_value(), "inkling2 probe: invalid unembed stride");
                return model::DensePlanes{*bytes};
            }
        }
        if (!tensor.floating() || tensor.role == DenseRole::embed) return tensor.encoded();
        auto fmt = input.profile.precision.dense;
        if (tensor.role == DenseRole::head && fmt == weights::DenseFormat::mxfp8) {
            fmt = weights::DenseFormat::fp8;
        }
        return tensor.row_quant(fmt);
    };
    const auto adapters = [&](const checkpoint::Bundle& bundle) {
        const auto& embed = require_tensor(bundle, model::TensorRole::embed);
        return open_adapters(bundle, embedding_shape(embed).rows, eff.loras);
    };
    gpu::ModelFootprint fp =
        probe_standard_footprint(eff, k_inkling2_schema, nullptr, select, {}, adapters);
    fp.supports_nvme_experts = false;
    for (auto& layer : fp.moe_layers) layer.resident_only = true;
    constexpr std::size_t k_align = 256;
    const std::size_t ring_b =
        static_cast<std::size_t>(k_sliding_visits) * k_window * k_kv_dim * sizeof(uint16_t);
    const std::size_t pos_b = static_cast<std::size_t>(k_sliding_visits) * k_window * sizeof(int64_t);
    const std::size_t conv_kv_b =
        static_cast<std::size_t>(k_visits) * (k_conv_k - 1) * k_kv_dim * sizeof(float);
    const std::size_t conv_h_b =
        static_cast<std::size_t>(k_visits) * (k_conv_k - 1) * k_hidden * sizeof(float);
    const std::size_t base_slot_bytes =
        math::align_up(ring_b, k_align) * 2u + math::align_up(pos_b, k_align) +
        math::align_up(conv_kv_b, k_align) * 2u + math::align_up(conv_h_b, k_align) * 2u;
    const std::size_t sampler_per_slot_bytes =
        math::align_up(static_cast<std::size_t>(k_vocab_unpadded) * sizeof(uint32_t), k_align);

    const int eff_chunk_tokens = resolve_prefill_chunk_tokens(in.profile.prefill_chunk_tokens);
    const std::size_t eff_chunk = static_cast<std::size_t>(eff_chunk_tokens);
    const std::size_t decode_out_bytes =
        static_cast<std::size_t>(16u) * k_logits_stride * sizeof(float) +
        static_cast<std::size_t>(16u) * k_num_taps * k_hidden * sizeof(uint16_t);
    const std::size_t prefill_bytes =
        eff_chunk * static_cast<std::size_t>(k_hidden) * 96u + decode_out_bytes;
    const std::size_t min_prefill_bytes =
        std::min<std::size_t>(eff_chunk, 256u) * static_cast<std::size_t>(k_hidden) * 96u +
        decode_out_bytes;
    const std::size_t q_dim =
        static_cast<std::size_t>(std::max(1, cfg.q_heads)) *
        static_cast<std::size_t>(std::max(1, cfg.head_dim));
    const std::size_t spec_stash_per_row =
        static_cast<std::size_t>(k_full_visits + k_sliding_visits) * 2u * k_kv_dim *
            sizeof(uint16_t) +
        static_cast<std::size_t>(k_visits) * 2u * k_kv_dim * sizeof(float) +
        static_cast<std::size_t>(k_visits) * 2u * k_hidden * sizeof(uint16_t);
    const std::size_t verify_row_bytes =
        static_cast<std::size_t>(k_logits_stride) * sizeof(float) +
        static_cast<std::size_t>(k_num_taps) * k_hidden * sizeof(uint16_t) +
        spec_stash_per_row +
        (static_cast<std::size_t>(k_hidden) * 20u + q_dim * 4u +
         static_cast<std::size_t>(k_top_k) * static_cast<std::size_t>(k_inter) * 8u) *
            sizeof(float);

    fp.default_kv_format = kv::Format::k8v4;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto format = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = fp.default_kv_format;
        const std::size_t fmt_seal_b =
            kv::is_sealed(format)
                ? (math::align_up(
                       static_cast<std::size_t>(k_full_visits) * kv::seal_sink_visit_bytes(cfg),
                       k_align) *
                       2u +
                   math::align_up(
                       static_cast<std::size_t>(k_full_visits) * kv::seal_win_visit_bytes(cfg),
                       k_align) *
                       2u)
                : std::size_t{0};
        const std::size_t fmt_slot_b = base_slot_bytes + fmt_seal_b;
        auto& kv_fp = fp.kv_by_format[i];
        kv_fp = gpu::KvFormatFootprint::layered(
            k_page_tokens, k_full_visits, kv::k_bytes(format, k_page_tokens),
            kv::v_bytes(format, k_page_tokens), kv::aux_bytes(format, k_page_tokens));
        kv_fp.has_slot_checkpoints = true;
        kv_fp.bytes_per_checkpoint = fmt_slot_b;
        kv_fp.bytes_per_slot_state = fmt_slot_b + sampler_per_slot_bytes;
        kv_fp.bytes_per_verify_row = verify_row_bytes;
        kv_fp.vmm_grow_chunk_bytes = std::size_t{2} << 20;
    }

    const auto& probe_kv = fp.kv_by_format[static_cast<std::size_t>(in.profile.precision.kv)];
    fp.prefill = gpu::WorkingSet{min_prefill_bytes, prefill_bytes};
    fp.max_prefill_chunk_tokens = eff_chunk_tokens;
    fp.decode_scratch_bytes = std::max<std::size_t>(
        fp.decode_scratch_bytes,
        vram::sat_add(static_cast<std::size_t>(k_visits) * (std::size_t{26} << 20),
                      kernels::dense::q8_workspace_bytes()));
    fp.bytes_per_verify_row = verify_row_bytes;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_slot_state = probe_kv.bytes_per_slot_state;
    fp.bytes_per_checkpoint = probe_kv.bytes_per_checkpoint;
    return fp;
}

}  // namespace

void validate_gguf_metadata(const gguf::File& file) {
    const std::string arch(file.kv_string("general.architecture").value_or(""));
    ModelConfig cfg = default_config();
    const std::string pfx = arch.empty() ? std::string() : arch + ".";
    parse_common_gguf(file, pfx, cfg);
    parse_gguf(file, pfx, cfg);
}

static vision_host::Layout probe_vision(const checkpoint::Bundle& bundle,
                                        const FootprintProbeInput& in) {
    if (in.config.hidden != k_hidden ||
        !vision_host::find_first(bundle, {"model.visual.backbone.embeddings.patch_embedding.weight",
                                          "v.patch_embd.weight"}) ||
        !vision_host::has_projection(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight",
                                              "mm.2.weight"}, k_hidden, kernels::vision::k_merged)) {
        return {};
    }
    const auto fmt = in.profile.precision.vision;
    return plan_vision_weights(fmt == gpu::VisionFormat::auto_pick ? gpu::VisionFormat::int8 : fmt)
        .footprint();
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::inkling2,
        .name = "inkling2",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_inkling2_footprint,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .default_drafter = draft::Kind::dspark,
                .default_drafter_requires_mtp = true,
                .supports_native_hybrid = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = true,
                .supports_vision_resident = true,
                .supports_per_layer_policy = true,
                .supports_embed_policy = true,
                .supports_quant_override_dir = true,
                .max_verify_nodes = 16,
                .batch = {.max_slots = 64, .recommended_max_slots = 16,
                          .checkpoint_slots = models::k_max_checkpoint_slots,
                          .max_spec_verify_rows = models::k_max_spec_verify_rows},
            },
        .drafter_for_path = &drafter_for_path,
        .probe_vision = &probe_vision,
    };
    return k_family;
}

}  // namespace seppia::models::inkling2
