#include "models/nemotronh/probe.h"

#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/nemotronh/arch.h"
#include "models/nemotronh/load_host.h"
#include "models/nemotronh/prompt.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::models::nemotronh {
namespace {

bool matches_arch(std::string_view arch) noexcept {
    return arch == "nemotron_h" || arch == "nemotronh" || arch == "nemotronhforcausallm";
}

constexpr std::size_t k_dflash2_ring_bytes =
    std::size_t{5} * 2048u * 2u * static_cast<std::size_t>(k_kv_heads) * k_head_dim *
    sizeof(uint16_t);
static_assert(k_dflash2_ring_bytes == (10u << 20));

void parse_gguf(const gguf::File&, std::string_view, ModelConfig&) {
    throw std::invalid_argument("nemotronh: expected an EXL3 mul1 safetensors directory");
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const auto& t = view.text;
    const auto expect = [&](const char* name, const auto& value) {
        if (!t.contains(name) || t.at(name) != value) {
            throw std::invalid_argument(std::string("nemotronh: expected Cascade 3 30B-A3B ") +
                                        name + "=" + nlohmann::json(value).dump());
        }
    };
    expect("hidden_size", k_hidden);
    expect("num_hidden_layers", k_layers);
    expect("hybrid_override_pattern", std::string(k_pattern));
    expect("num_attention_heads", k_heads);
    expect("num_key_value_heads", k_kv_heads);
    expect("head_dim", k_head_dim);
    expect("vocab_size", k_vocab);
    expect("n_routed_experts", k_experts);
    expect("num_experts_per_tok", k_top_k);
    expect("n_shared_experts", 1);
    expect("n_group", 1);
    expect("topk_group", 1);
    expect("norm_topk_prob", true);
    expect("routed_scaling_factor", 2.5);
    expect("moe_intermediate_size", k_inter);
    expect("moe_shared_expert_intermediate_size", k_shared_inter);
    expect("mlp_hidden_act", "relu2");
    expect("mamba_hidden_act", "silu");
    expect("mamba_head_dim", k_mamba_head_dim);
    expect("mamba_num_heads", k_mamba_heads);
    expect("n_groups", k_mamba_groups);
    expect("ssm_state_size", k_mamba_state_dim);
    expect("conv_kernel", 4);
    expect("use_conv_bias", true);
    expect("mamba_proj_bias", false);
    expect("attention_bias", false);
    expect("mlp_bias", false);
    expect("residual_in_fp32", false);
    expect("layer_norm_epsilon", 1.0e-5);
    expect("max_position_embeddings", k_max_ctx);
    if (!t.contains("quantization_config") ||
        t.at("quantization_config").value("quant_method", "") != "exl3" ||
        t.at("quantization_config").value("codebook", "") != "mul1") {
        throw std::invalid_argument("nemotronh: requires EXL3 mul1 weights");
    }
    cfg = default_config();
}

void configure(Options& opt) {
    auto& q = opt.overrides;
    if (opt.max_batch_slots > 1 || !opt.peer_gpu_ids.empty() ||
        opt.spill_mode == SpillMode::hybrid || q.is_embed_host.value_or(false)) {
        throw std::invalid_argument("nemotronh: requires one slot, local GPU expert compute and device embeddings");
    }
    auto& d = opt.drafter;
    const auto kind = q.drafter.value_or(d.weights_path ? draft::Kind::dflash2 : draft::Kind::none);
    if (kind == draft::Kind::none) {
        if (d.weights_path || q.draft || d.suffix_corpus_path) {
            throw std::invalid_argument("nemotronh: drafter parameters require a drafter");
        }
    } else {
        const bool neural = kind == draft::Kind::dflash2 || kind == draft::Kind::hybrid;
        const auto format = q.draft.value_or(weights::DenseFormat::bf16);
        if ((!neural && kind != draft::Kind::suffix) ||
            (neural && (!d.weights_path || d.weights_path->empty())) ||
            (!neural && (d.weights_path || q.draft || d.host_codebooks.value_or(false))) ||
            (kind == draft::Kind::dflash2 && d.suffix_corpus_path) ||
            d.shortlist_path ||
            d.tree_mode == draft::TreeMode::fixed || d.tree_nodes > 0 ||
            d.max_tokens < 1 || d.max_tokens >= k_verify_rows ||
            (format != weights::DenseFormat::bf16 && format != weights::DenseFormat::int8)) {
            throw std::invalid_argument(
                "nemotronh: expected suffix or BF16/INT8 DFlash2 path with 1-7 linear drafts");
        }
        d.tree_mode = draft::TreeMode::off;
        d.has_dflash2_suffix = kind == draft::Kind::hybrid;
        if (!d.host_codebooks.has_value()) d.host_codebooks = false;
        if (neural) q.draft = format;
    }
    opt.use_multi_slot_spec = false;
    if (q.vision_mode.value_or(gpu::VisionMode::off) != gpu::VisionMode::off || q.vision ||
        opt.vision_path || opt.ple_path || !opt.extra_weights.empty() || !opt.loras.empty() ||
        opt.edit.ablation_path || opt.edit.steer_path || !opt.edit.control_vectors.empty()) {
        throw std::invalid_argument("nemotronh: requires an unmodified text checkpoint");
    }
    const auto& wo = opt.weight_overrides;
    if (opt.lm_head_q6 || wo.head || wo.embed || !wo.dense.empty() || !wo.wproj.empty() ||
        !wo.wo.empty() || wo.quant_override_dir || q.dense_repack == gpu::DenseRepackMode::fp8 ||
        q.dense.value_or(weights::DenseFormat::exl3) != weights::DenseFormat::exl3 ||
        q.exl3_dense.value_or(weights::Exl3DenseMode::native) != weights::Exl3DenseMode::native) {
        throw std::invalid_argument("nemotronh: weight format overrides are not supported");
    }
    if (q.kv && !supports_kv(*q.kv)) {
        throw std::invalid_argument("nemotronh: KV format must be bf16, int8 or fp8");
    }
    if (opt.tier.host_mode == tier::HostMode::auto_size) opt.tier.host_mode = tier::HostMode::disabled;
    if ((opt.tier.host_mode == tier::HostMode::fixed_bytes || opt.tier.disk_dir) &&
        (opt.checkpoint_slots.value_or(0) == 0 || opt.cache_isolation == tier::CacheIsolation::off)) {
        throw std::invalid_argument("nemotronh: parking requires checkpoint slots and prefix reuse");
    }
    opt.spill_mode = SpillMode::gpu;
    opt.kv_grow = false;
    opt.use_pruned_unembed = false;
    if (opt.checkpoint_slots.value_or(0) == 0) opt.cache_isolation = tier::CacheIsolation::off;
    opt.max_batch_slots = 1;
    q.vision_mode = gpu::VisionMode::off;
    q.dense_repack = gpu::DenseRepackMode::native;
    q.kv = q.kv.value_or(kv::Format::bf16);
    q.drafter = kind;
    q.is_embed_host = false;
    q.dense = weights::DenseFormat::exl3;
    q.exl3_dense = weights::Exl3DenseMode::native;
}

gpu::ModelFootprint compute_footprint(const FootprintProbeInput& in) {
    if (in.model_path.empty()) {
        gpu::ModelFootprint fp{};
        fp.static_dense_bytes = std::size_t{1} << 30;
        fp.decode_scratch_bytes = k_verify_bytes + graph_reserve(in.has_drafter);
        fp.prefill = {std::size_t{1} << 20, std::size_t{1} << 20};
        fp.bytes_per_slot_state = k_slot_bytes;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_checkpoint = k_slot_bytes;
        fp.kv_backing = gpu::KvBacking::linear;
        fp.supports_embed_host = false;
        fp.num_layers = k_layers;
        fp.max_position_embeddings = k_max_ctx;
        fp.default_kv_format = kv::Format::bf16;
        fp.kv_fallback.fill(kv::Format::bf16);
        for (auto fmt : k_kv_formats) {
            const auto i = static_cast<std::size_t>(fmt);
            const auto page = page_layout(fmt);
            fp.kv_fallback[i] = fmt;
            fp.kv_by_format[i] = gpu::KvFormatFootprint::layered(
                k_page, k_attention_layers, page.k, page.v, page.aux);
        }
        return fp;
    }
    const checkpoint::Bundle bundle(in.model_path);
    gpu::ModelFootprint fp{};
    const auto w = plan_weights(bundle);
    fp.static_dense_bytes = w.bytes;
    std::size_t stage = 0;
    for (int i = 0; i < k_layers; ++i) {
        if (k_pattern[i] != 'E') continue;
        const auto& l = w.layers[i];
        const auto slab = l.in.bytes() + l.out.bytes();
        fp.static_dense_bytes -= k_experts * slab;
        fp.expert_window_bytes = std::max(fp.expert_window_bytes, k_window_header_bytes + k_experts * slab);
        stage = std::max(stage, k_experts * std::max(l.in.bytes(), l.out.bytes()));
        fp.moe_layers.push_back({.layer = i, .experts = k_experts, .top_k = k_top_k,
                                 .expert_slab_bytes = slab,
                                 .size_class_id = static_cast<uint16_t>(l.in.tile_words + l.out.tile_words),
                                 .slot_weight = 1.0f});
    }
    fp.kv_backing = gpu::KvBacking::linear;
    fp.supports_embed_host = false;
    fp.num_layers = k_layers;
    fp.max_position_embeddings = k_max_ctx;
    fp.bytes_per_slot_state = k_slot_bytes;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = k_slot_bytes;
    const std::size_t prefill_bytes = stage + scratch_bound(chunk_size(in.profile.prefill_chunk_tokens));
    fp.prefill = {prefill_bytes, prefill_bytes};
    if (in.has_drafter) fp.decode_scratch_bytes = k_verify_bytes;
    fp.decode_scratch_bytes += graph_reserve(in.has_drafter);
    if (in.has_drafter && in.profile.drafter != draft::Kind::suffix) {
        if (in.drafter_path) {
            const auto dc = dflash2::load_config(*in.drafter_path);
            if (dc.hidden_size != k_hidden || dc.vocab_size != k_vocab || dc.num_layers != 5 ||
                dc.num_attention_heads != k_heads || dc.num_kv_heads != k_kv_heads ||
                dc.head_dim != k_head_dim || dc.intermediate_size != 7168 ||
                dc.selector_rank != 256 || dc.selector_top_k != 16 || dc.conv_proj_out() != 672 ||
                dc.conv_kernel_size != 2 || dc.block_size != k_verify_rows ||
                dc.mask_token_id != 18 || dc.sliding_window != 2048 ||
                dc.has_full_attention_layer() || !dc.is_causal ||
                dc.tap_mode != dflash2::TapMode::hidden || dc.shift_label ||
                !std::ranges::equal(dc.target_layer_ids, k_tap_layers)) {
                throw std::invalid_argument(
                    "nemotronh: incompatible Cascade 3 DFlash2 configuration");
            }
            fp.drafter = probe_external_drafter_footprint(
                *in.drafter_path, in.profile, k_vocab, dflash2::ShortlistMode::full, 0, nullptr,
                in.host_draft_codebooks);
        }
        fp.bytes_per_checkpoint += k_dflash2_ring_bytes;
        fp.decode_scratch_bytes += tap_bytes(chunk_size(in.profile.prefill_chunk_tokens));
        fp.drafter.unembed.rows = k_vocab;
        fp.drafter.unembed.cols = k_hidden;
        fp.drafter.unembed.group_elems = 128;
        fp.drafter.unembed.format = weights::DenseFormat::exl3;
        fp.drafter.unembed.exl3_bits = 8;
        fp.drafter.unembed.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mul1);
    }
    fp.default_kv_format = kv::Format::bf16;
    fp.kv_fallback.fill(kv::Format::bf16);
    for (auto fmt : k_kv_formats) {
        const auto i = static_cast<std::size_t>(fmt);
        const auto page = page_layout(fmt);
        fp.kv_fallback[i] = fmt;
        fp.kv_by_format[i] = gpu::KvFormatFootprint::layered(
            k_page, k_attention_layers, page.k, page.v, page.aux);
    }
    return fp;
}

}  // namespace

const Family& family() noexcept {
    static const Family k_family{
        .id = ArchFamily::nemotronh,
        .name = "nemotronh",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &compute_footprint,
        .caps = {.has_runtime = true,
                 .max_verify_nodes = k_verify_rows,
                 .batch = {.branch_mode = BranchMode::checkpointed,
                           .page_tokens = k_page,
                           .min_prefix_align_tokens = k_page,
                           .max_slots = 1,
                           .recommended_max_slots = 1,
                           .checkpoint_slots = k_max_checkpoints},
                 .expert_verify_chunk = k_expert_verify_rows},
        .configure = &configure,
    };
    return k_family;
}

}  // namespace seppia::models::nemotronh
