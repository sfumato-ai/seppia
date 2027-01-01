#include "models/inkling2/probe.h"

#include "kernels/dense/dense.h"
#include "spec/dflash2/config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/kernels/draft/draft.h"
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
    } else if (cfg.vocab_size > 0 && cfg.vocab_size < k_vocab_unpadded) {
        cfg.vocab_padded = cfg.vocab_size;
    }
    const ArchParams arch = ArchParams::from_config(cfg);
    cfg.num_visits = arch.visits;
    cfg.full_visits = arch.full_visits;
    cfg.sliding_visits = arch.sliding_visits;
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

int read_uniform_layer_int(const weights::gguf::File& file, std::string_view pfx, std::string_view suffix,
                           int expected_len, int fallback) {
    if (pfx.empty()) return fallback;
    const std::string key = std::string(pfx) + std::string(suffix);
    if (const weights::gguf::Array* arr = file.kv_array(key)) {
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

std::vector<bool> read_sliding_pattern(const weights::gguf::File& file, std::string_view pfx, int num_layers,
                                       bool prod_strict) {
    if (pfx.empty()) return {};
    const std::string key = std::string(pfx) + "attention.sliding_window_pattern";
    const weights::gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return {};
    const auto* bits = std::get_if<std::vector<bool>>(&arr->data);
    if (bits == nullptr || static_cast<int>(bits->size()) != num_layers) {
        throw std::runtime_error("inkling2 gguf: invalid " + key);
    }
    if (prod_strict) {
        for (int l = 0; l < num_layers; ++l) {
            if ((*bits)[static_cast<std::size_t>(l)] != !is_full_layer(l)) {
                throw std::runtime_error("inkling2 gguf: unsupported " + key + " at layer " +
                                         std::to_string(l));
            }
        }
    }
    return *bits;
}

void parse_gguf(const weights::gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const std::string_view arch = file.kv_string("general.architecture").value_or("");
    validate_gguf_arch(arch);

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
        } else {
            cfg.vocab_size = kv_vocab;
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

    const bool is_prod_vocab =
        (cfg.vocab_size == k_vocab_unpadded || cfg.vocab_padded == k_vocab_padded);
    if (is_prod_vocab) {
        const std::array<std::tuple<std::string_view, int, int>, 21> checks = {{
            {"block_count", cfg.num_layers, k_layers},
            {"embedding_length", cfg.hidden, k_hidden},
            {"attention.head_count", cfg.q_heads, k_q_heads},
            {"attention.head_count_kv", cfg.kv_heads, k_kv_heads},
            {"attention.key_length", cfg.head_dim, k_head_dim},
            {"attention.value_length", v_len, k_head_dim},
            {"attention.key_length_swa", k_len_swa, k_head_dim},
            {"attention.value_length_swa", v_len_swa, k_head_dim},
            {"expert_feed_forward_length", cfg.inter_size, k_inter},
            {"expert_count", cfg.experts, k_experts},
            {"expert_used_count", cfg.top_k, k_top_k},
            {"attention.relative_length", cfg.d_rel, k_d_rel},
            {"attention.relative_extent", cfg.rel_extent, k_rel_extent},
            {"attention.sliding_window", cfg.sliding_window, k_window},
            {"shortconv.l_cache", conv_k, k_conv_k},
            {"attn_res.block_size", block_layers, k_block_layers},
            {"loop.start", cfg.loop_start, k_loop_start},
            {"loop.end", cfg.loop_end, k_loop_end},
            {"loop.count", cfg.loop_passes, k_loop_passes},
            {"loop.gate_rank", cfg.gate_rank, k_gate_rank},
            {"vocab_size_unpadded", cfg.vocab_size, k_vocab_unpadded},
        }};
        for (const auto& [k, got, want] : checks) require_gguf_eq(k, got, want);
        if (cfg.vocab_padded < cfg.vocab_size || cfg.vocab_padded > k_vocab_padded) {
            throw std::runtime_error("inkling2 gguf: unsupported vocab_size=" +
                                     std::to_string(cfg.vocab_padded) + " (expected " +
                                     std::to_string(k_vocab_unpadded) + ".." +
                                     std::to_string(k_vocab_padded) + ")");
        }
        (void)read_sliding_pattern(file, pfx, cfg.num_layers, true);
        cfg.num_visits = k_visits;
        cfg.full_visits = k_full_visits;
        cfg.sliding_visits = k_sliding_visits;
    } else {
        require_gguf_eq("attention.value_length", v_len, cfg.head_dim);
        require_gguf_eq("attention.key_length_swa", k_len_swa, cfg.head_dim);
        require_gguf_eq("attention.value_length_swa", v_len_swa, cfg.head_dim);
        require_gguf_eq("shortconv.l_cache", conv_k, k_conv_k);
        require_gguf_eq("attention.relative_length", cfg.d_rel, k_d_rel);
        require_gguf_eq("loop.gate_rank", cfg.gate_rank, k_gate_rank);
        if (block_layers <= 0 || cfg.num_layers != 4 * block_layers ||
            cfg.num_layers > k_max_layers) {
            throw std::runtime_error("inkling2 gguf: invalid block_count=" +
                                     std::to_string(cfg.num_layers) + " for attn_res.block_size=" +
                                     std::to_string(block_layers));
        }
        if (cfg.loop_start != block_layers || cfg.loop_end != 3 * block_layers ||
            cfg.loop_passes < 1 || cfg.loop_passes > k_max_loop_passes) {
            throw std::runtime_error("inkling2 gguf: invalid loop bounds");
        }
        if (cfg.hidden <= 0 || (cfg.hidden % 256) != 0 || cfg.q_heads <= 0 || cfg.kv_heads <= 0 ||
            (cfg.q_heads % cfg.kv_heads) != 0 || cfg.head_dim <= 0 || cfg.head_dim > 128 ||
            (cfg.head_dim % 32) != 0 || cfg.d_rel <= 0 || cfg.d_rel > 32 ||
            cfg.experts <= 0 || cfg.top_k <= 0 || cfg.top_k > cfg.experts || cfg.inter_size <= 0 ||
            (cfg.inter_size % 32) != 0 || cfg.vocab_size <= 0 ||
            cfg.vocab_padded < cfg.vocab_size) {
            throw std::runtime_error("inkling2 gguf: invalid dynamic model dimensions");
        }
        const std::vector<bool> swa = read_sliding_pattern(file, pfx, cfg.num_layers, false);
        const ArchParams ap = ArchParams::from_config(cfg, swa, block_layers);
        cfg.num_visits = ap.visits;
        cfg.full_visits = ap.full_visits;
        cfg.sliding_visits = ap.sliding_visits;
    }

    cfg.rope_kind = RopeKind::alibi_rel;
    cfg.has_mtp = false;
}

constexpr std::array<std::string_view, 1> k_inkling2_embed_stems = {"model.llm.embed"};
constexpr std::array<std::string_view, 1> k_inkling2_head_stems = {"model.llm.unembed"};
constexpr std::array<std::string_view, 1> k_inkling2_drafter_prefixes = {"dspark."};
constexpr std::array<std::string_view, 1> k_inkling2_layer_prefixes = {"model.llm.layers."};

spec::Kind sidecar_drafter(const weights::checkpoint::Bundle& bundle) {
    const auto* gate = bundle.find("layers.0.mlp.gate_proj.weight");
    if (!gate || gate->shape.size() != 2 || !bundle.contains("fuse_weight")) return spec::Kind::none;
    const auto cols = gate->shape[gate->source_container == weights::Container::gguf ? 0 : 1];
    return (cols > 0 && (cols % 256) == 0) ? spec::Kind::dspark : spec::Kind::none;
}

constexpr TensorNamingSchema k_inkling2_schema{
    .embed_stems = k_inkling2_embed_stems,
    .head_stems = k_inkling2_head_stems,
    .drafter_prefixes = k_inkling2_drafter_prefixes,
    .layer_prefixes = k_inkling2_layer_prefixes,
    .sidecar_drafter = sidecar_drafter,
};

mem::ModelFootprint probe_inkling2_footprint(const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    if (eff.config.hidden == 0) eff.config = default_config();
    const ModelConfig& cfg = eff.config;
    const ArchParams arch = ArchParams::from_config(cfg);
    const int unpadded_vocab = arch.vocab_unpadded;
    const int logits_stride = arch.logits_stride;
    const int hidden = arch.hidden;
    const int kv_dim = arch.kv_dim();
    const int visits = cfg.effective_visits();
    const int full_visits = cfg.effective_full_visits();
    const int sliding_visits =
        cfg.sliding_visits > 0 ? cfg.sliding_visits : std::max(0, visits - full_visits);
    const int window = arch.window;
    const int conv_k = arch.conv_k;

    auto select = [unpadded_vocab, logits_stride](DenseTensor& tensor,
                                                  const FootprintProbeInput& input,
                                                  const weights::checkpoint::Bundle&) {
        if (tensor.role == DenseRole::head && tensor.weight.rows >= unpadded_vocab &&
            tensor.weight.cols == input.config.hidden) {
            tensor.weight.rows = logits_stride;
            if (!tensor.floating() && tensor.src.storage != weights::Storage::nvfp4_ggml) {
                const auto bytes = weights::storage_bytes(tensor.src.storage, tensor.weight.cols,
                                                          logits_stride);
                SEPPIA_CHECK(bytes.has_value(), "inkling2 probe: invalid unembed stride");
                return weights::DensePlanes{*bytes};
            }
        }
        if (!tensor.floating() || tensor.role == DenseRole::embed) return tensor.encoded();
        auto fmt = input.profile.precision.dense;
        if (tensor.role == DenseRole::head && fmt == weights::QuantFormat::mxfp8) {
            fmt = weights::QuantFormat::fp8;
        }
        return tensor.row_quant(fmt);
    };
    const auto adapters = [&](const weights::checkpoint::Bundle& bundle) {
        const ArchParams resolved = resolve_arch(bundle, eff.config);
        const auto& embed = require_tensor(bundle, TensorRole::embed, -1, resolved);
        return open_adapters(bundle, embedding_shape(embed, resolved).rows, eff.loras, resolved);
    };
    mem::ModelFootprint fp = probe_standard_footprint(
        eff, k_inkling2_schema, nullptr, select,
        {.supports_lora_host_embed = true, .host_embed = HostEmbedMode::native_or_bf16},
        adapters);
    fp.supports_nvme_experts = false;
    for (auto& layer : fp.moe_layers) layer.resident_only = true;
    constexpr std::size_t k_align = 256;
    const std::size_t ring_b = static_cast<std::size_t>(sliding_visits) *
                               static_cast<std::size_t>(window) *
                               static_cast<std::size_t>(kv_dim) * sizeof(uint16_t);
    const std::size_t pos_b = static_cast<std::size_t>(sliding_visits) *
                              static_cast<std::size_t>(window) * sizeof(int64_t);
    const std::size_t conv_kv_b = static_cast<std::size_t>(visits) *
                                  static_cast<std::size_t>(conv_k - 1) *
                                  static_cast<std::size_t>(kv_dim) * sizeof(float);
    const std::size_t conv_h_b = static_cast<std::size_t>(visits) *
                                 static_cast<std::size_t>(conv_k - 1) *
                                 static_cast<std::size_t>(hidden) * sizeof(float);
    const std::size_t base_slot_bytes =
        math::align_up(ring_b, k_align) * 2u + math::align_up(pos_b, k_align) +
        math::align_up(conv_kv_b, k_align) * 2u + math::align_up(conv_h_b, k_align) * 2u;

    const int eff_chunk_tokens =
        resolve_prefill_chunk_tokens(in.profile.prefill_chunk_tokens, window);
    const std::size_t eff_chunk = static_cast<std::size_t>(eff_chunk_tokens);
    const std::size_t fixed_scratch =
        measure_scratch_fixed_bytes(arch, true, k_scratch_counters_reserve_bytes);
    const std::size_t q8_ws = seppia::kernels::dense::q8_workspace_bytes();
    const std::size_t persistent_scratch = mem::sat_add(fixed_scratch, q8_ws);
    const std::size_t prefill_core =
        eff_chunk * static_cast<std::size_t>(hidden) * 96u + blas_ws_bytes(arch);
    const std::size_t min_prefill_core =
        std::min<std::size_t>(eff_chunk, 256u) * static_cast<std::size_t>(hidden) * 96u +
        blas_ws_bytes(arch);
    const std::size_t prefill_bytes = mem::sat_add(prefill_core, persistent_scratch);
    const std::size_t min_prefill_bytes = mem::sat_add(min_prefill_core, persistent_scratch);
    const std::size_t q_dim =
        static_cast<std::size_t>(std::max(1, cfg.q_heads)) *
        static_cast<std::size_t>(std::max(1, cfg.head_dim));
    const std::size_t spec_stash_per_row =
        static_cast<std::size_t>(full_visits + sliding_visits) * 2u *
            static_cast<std::size_t>(kv_dim) * sizeof(uint16_t) +
        static_cast<std::size_t>(visits) * 2u * static_cast<std::size_t>(kv_dim) * sizeof(float) +
        static_cast<std::size_t>(visits) * 2u * static_cast<std::size_t>(hidden) * sizeof(uint16_t);
    const std::size_t verify_row_bytes =
        static_cast<std::size_t>(logits_stride) * sizeof(float) +
        static_cast<std::size_t>(k_num_taps) * static_cast<std::size_t>(hidden) * sizeof(uint16_t) +
        spec_stash_per_row +
        (static_cast<std::size_t>(hidden) * 20u + q_dim * 4u +
         static_cast<std::size_t>(arch.top_k) * static_cast<std::size_t>(arch.inter) * 8u) *
            sizeof(float);

    const FamilyFootprintSpec spec{
        .kv_layout = KvLayoutKind::gqa_spec,
        .supported_kv_mask = k_gqa_kv_mask,
        .prefer_default_kv = true,
        .full_layers = full_visits,
        .page_tokens = k_page_tokens,
        .base_slot_state_bytes = base_slot_bytes,
        .family_checkpoint_bytes = base_slot_bytes,
        .family_has_checkpoints = true,
        .family_verify_row_bytes = verify_row_bytes,
        .base_fixed_bytes = estimate_batch_scratch_base_bytes(arch, eff.facts.sms),
        .vmm_grow_chunk_bytes = std::size_t{2} << 20,
        .min_prefill_chunk_tokens = std::min(eff_chunk_tokens, 256),
    };
    finalize_family_footprint(fp, spec, eff);

    const bool uses_dspark =
        in.has_drafter && fp.drafter.native == spec::Kind::dspark &&
        (in.profile.drafter == spec::Kind::dspark || in.profile.drafter == spec::Kind::hybrid);
    if (uses_dspark) {
        const std::size_t eff_vram_bytes =
            eff.vram_budget_bytes ? std::min(eff.facts.vram_bytes, *eff.vram_budget_bytes)
                                  : eff.facts.vram_bytes;
        std::size_t moe_total_bytes = 0;
        for (const auto& layer : fp.moe_layers) {
            moe_total_bytes = mem::sat_add(
                moe_total_bytes,
                mem::sat_mul(static_cast<std::size_t>(std::max(0, layer.experts)),
                             layer.expert_slab_bytes));
        }
        const std::size_t static_vram = mem::sat_add(
            mem::sat_add(mem::sat_add(fp.embed_bytes, fp.lm_head_bytes),
                         mem::sat_add(fp.static_dense_bytes, fp.drafter.storage.minimum_bytes)),
            mem::sat_add(moe_total_bytes, mem::safety_bytes(eff_vram_bytes)));
        const std::size_t dspark_usable_vram =
            eff_vram_bytes > 0 ? std::max<std::size_t>(1u, mem::sat_sub(eff_vram_bytes, static_vram))
                               : std::size_t{0};
        const std::size_t dspark_runtime_bytes =
            estimate_dspark_runtime_bytes(arch, in.profile.ctx.tokens, dspark_usable_vram);
        fp.drafter.storage = mem::WorkingSet{
            mem::sat_add(fp.drafter.storage.minimum_bytes, dspark_runtime_bytes),
            mem::sat_add(fp.drafter.storage.preferred_bytes, dspark_runtime_bytes),
        };
    }

    fp.prefill = mem::WorkingSet{min_prefill_bytes, prefill_bytes};
    fp.max_prefill_chunk_tokens = eff_chunk_tokens;
    fp.aliases_prefill_decode_scratch = true;
    fp.decode_scratch_bytes = std::max<std::size_t>(
        fp.decode_scratch_bytes,
        mem::sat_add(estimate_decode_scratch_bytes(arch, k_decode_widths.back()),
                     persistent_scratch));
    for (auto& kv_fp : fp.kv_by_format) {
        if (kv_fp.page_tokens <= 0) continue;
        kv_fp.prefill_scratch_bytes_per_page =
            kv_fp.keys.stride_bytes + kv_fp.values.stride_bytes + kv_fp.auxiliary.stride_bytes;
    }
    fp.warm_graphs = warm_graph_profile({
        .has_drafter = in.has_drafter,
        .record_taps = in.has_drafter,
        .use_trees = in.has_drafter,
        .graph_layers = visits,
    });
    return fp;
}

}  // namespace

void validate_gguf_metadata(const weights::gguf::File& file) {
    const std::string arch(file.kv_string("general.architecture").value_or(""));
    ModelConfig cfg = default_config();
    const std::string pfx = arch.empty() ? std::string() : arch + ".";
    parse_common_gguf(file, pfx, cfg);
    parse_gguf(file, pfx, cfg);
}

static vision::Layout probe_vision(const weights::checkpoint::Bundle& bundle,
                                        const FootprintProbeInput& in) {
    const int expected_hidden = in.config.hidden > 0 ? in.config.hidden : k_hidden;
    const std::optional<VisionArch> va = detect_vision_arch(bundle, expected_hidden);
    if (!va.has_value()) return {};
    const auto fmt = in.profile.precision.vision;
    return plan_vision_weights(fmt.value_or(weights::QuantFormat::int8), *va).tower.footprint();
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
        .warm_graph_profile = &warm_graph_profile,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .supports_lora = true,
                .supports_logprobs = false,
                .default_drafter = spec::Kind::dspark,
                .default_drafter_requires_mtp = true,
                .supported_kv_mask = k_gqa_kv_mask,
                .supported_drafter_mask =
                    drafter_mask(spec::Kind::none, spec::Kind::dspark, spec::Kind::dflash2,
                                 spec::Kind::suffix, spec::Kind::hybrid),
                .supports_native_hybrid = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = true,
                .supports_vision_resident = true,
                .supports_per_layer_policy = true,
                .supports_embed_policy = true,
                .supports_quant_override_dir = true,
                .max_verify_nodes = 16,
                .batch = {.max_slots = 64, .recommended_max_slots = 16,
                          .checkpoint_slots = nn::k_max_checkpoint_slots,
                          .max_spec_verify_rows = nn::k_max_spec_verify_rows},
            },
        .drafter_for_path = &models::sidecar_drafter_for_path<&sidecar_drafter>,
        .probe_vision = &probe_vision,
    };
    return k_family;
}

}  // namespace seppia::models::inkling2
