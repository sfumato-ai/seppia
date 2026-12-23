#include "models/qwen35/probe.h"
#include "models/common/vision/probe.h"

#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/qwen35/adapters.h"
#include "models/qwen35/arch.h"
#include "models/qwen35/prompt.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace seppia::models::qwen35 {

draft::Kind native_drafter(const checkpoint::Bundle& bundle, const ModelConfig& cfg) {
    if (bundle.gguf()) {
        const auto prefix = "blk." + std::to_string(cfg.num_layers) + ".nextn.";
        return bundle.contains(prefix + "eh_proj.weight") && bundle.contains(prefix + "enorm.weight")
                   ? draft::Kind::mtp : draft::Kind::none;
    }
    return (bundle.contains("mtp.fc.weight") || model::detect_ct_nvfp4(bundle, "mtp.fc")) &&
                   bundle.contains("mtp.pre_fc_norm_embedding.weight") &&
                   bundle.contains("mtp.layers.0.input_layernorm.weight")
               ? draft::Kind::mtp : draft::Kind::none;
}

namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch == "qwen35" ||
           lower_arch.find("qwen3_5_moe") != std::string_view::npos ||
           lower_arch.find("qwen3_5moe") != std::string_view::npos ||
           lower_arch.find("qwen35moe") != std::string_view::npos ||
           lower_arch.find("qwen35_moe") != std::string_view::npos ||
           lower_arch.find("qwen3.5_moe") != std::string_view::npos ||
           lower_arch.find("qwen3_6_moe") != std::string_view::npos ||
           lower_arch.find("qwen3_6moe") != std::string_view::npos ||
           lower_arch.find("qwen36moe") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::qwen35_35b_a3b(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    cfg.shared_inter_size =
        json_int(text, "shared_expert_intermediate_size", cfg.shared_inter_size);
    cfg.full_attn_interval = json_int(text, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = json_int(text, "linear_num_key_heads", cfg.gdn_k_heads);
    cfg.gdn_v_heads = json_int(text, "linear_num_value_heads", cfg.gdn_v_heads);
    cfg.gdn_head_dim = json_int(text, "linear_key_head_dim", cfg.gdn_head_dim);
    cfg.gdn_conv_k = json_int(text, "linear_conv_kernel_dim", cfg.gdn_conv_k);
    cfg.hc_count = 1;
    cfg.hc_lowrank = 0;
    cfg.ple_layer_idx = -1;
    cfg.indexer_q_heads = 0;
    cfg.indexer_kv_heads = 0;
    cfg.indexer_head_dim = 0;
    cfg.indexer_budget = 0;
    cfg.indexer_compress_ratio = 0;

    if (auto it = text.find("eos_token_id"); it != text.end()) {
        if (it->is_number_integer()) {
            cfg.ple_eos_token_id = it->get<int>();
        } else if (it->is_array() && !it->empty() && (*it)[0].is_number_integer()) {
            cfg.ple_eos_token_id = (*it)[0].get<int>();
        }
    }
    cfg.ple_image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", cfg.ple_image_token_id));

    const int mtp_layers =
        json_int(text, "mtp_num_hidden_layers",
                 json_int(text, "num_nextn_predict_layers", cfg.num_nextn_predict_layers));
    cfg.num_nextn_predict_layers = mtp_layers;
    if (mtp_layers > 0 || (text.contains("mtp") && text["mtp"].is_object())) {
        cfg.has_mtp = true;
        cfg.max_mtp_depth = std::max(3, mtp_layers);
    } else if (text.contains("mtp_num_hidden_layers") && mtp_layers == 0) {
        cfg.has_mtp = false;
        cfg.max_mtp_depth = 0;
    }
    finalize_standard_transformer(&view, cfg);
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", 0);
    if (nextn > 0) {
        if (cfg.num_layers > nextn) cfg.num_layers -= nextn;
        cfg.num_nextn_predict_layers = nextn;
        cfg.has_mtp = true;
        cfg.max_mtp_depth = std::max(3, nextn);
    } else {
        cfg.num_nextn_predict_layers = 0;
        cfg.has_mtp = false;
        cfg.max_mtp_depth = 0;
    }
    cfg.shared_inter_size =
        gguf_int(file, pfx, "expert_shared_feed_forward_length", cfg.shared_inter_size);
    cfg.full_attn_interval = gguf_int(file, pfx, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_v_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.hc_count = 1;
    cfg.hc_lowrank = 0;
    cfg.ple_layer_idx = -1;
    cfg.indexer_q_heads = 0;
    cfg.indexer_kv_heads = 0;
    cfg.indexer_head_dim = 0;
    cfg.indexer_budget = 0;
    cfg.indexer_compress_ratio = 0;
    finalize_standard_transformer(nullptr, cfg);
}

constexpr std::size_t estimate_graph_overhead_bytes(int num_layers, bool enable_spec) noexcept {
    constexpr std::size_t k_base_graph_bytes = std::size_t{48} << 20;
    if (!enable_spec || num_layers <= 0) return k_base_graph_bytes;
    return std::max(k_base_graph_bytes,
                    static_cast<std::size_t>(num_layers) * (std::size_t{3} << 20));
}

constexpr std::size_t estimate_prefill_scratch_bytes(int chunk_tokens, int hidden_dim) noexcept {
    const std::size_t hidden = static_cast<std::size_t>(hidden_dim > 0 ? hidden_dim : 1);
    const std::size_t act_bytes =
        static_cast<std::size_t>(chunk_tokens > 0 ? chunk_tokens : 1) * hidden * 32u;
    return vram::sat_add(std::size_t{64} << 20, act_bytes);
}

std::size_t estimate_checkpoint_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt) noexcept {
    constexpr std::size_t k_align = 256;
    const std::size_t gdn_b =
        static_cast<std::size_t>(std::max(0, gdn_layer_count(cfg))) *
        (2u * math::align_up(gdn_conv_elems(cfg), std::size_t{64}) +
         math::align_up(gdn_rec_elems(cfg), std::size_t{64})) *
        sizeof(float);
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, full_layer_count(cfg)));
    const std::size_t seal_b =
        kv::is_sealed(kv_fmt)
            ? full_layers * 2u *
                  (math::align_up(kv::seal_sink_visit_bytes(cfg), k_align) +
                   math::align_up(kv::seal_win_visit_bytes(cfg), k_align))
            : std::size_t{0};
    return gdn_b + seal_b;
}

constexpr TensorNamingSchema k_qwen35_schema = standard_tensor_schema(native_drafter);

draft::Kind drafter_for_path(const std::filesystem::path& path) {
    return dflash2::is_dflash2_checkpoint(path) ? draft::Kind::dflash2 : draft::Kind::none;
}

gpu::ModelFootprint probe_footprint(const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    if (eff.config.hidden == 0) eff.config = default_config();
    eff.ple_path.reset();
    const ModelConfig& cfg = eff.config;
    auto select = [](DenseTensor& tensor, const FootprintProbeInput& input,
                     const checkpoint::Bundle& bundle) {
        return stacked_projection_layout(tensor, input, bundle,
                                          {.native_fp8 = true,
                                           .fold_scratch = k_lora_fold_scratch_bytes});
    };
    const auto adapters = [&](const checkpoint::Bundle& bundle) {
        return open_adapters(bundle, cfg, eff.loras,
                             eff.weight_policy && eff.weight_policy->is_embed_host);
    };
    gpu::ModelFootprint fp = probe_standard_footprint(
        eff, k_qwen35_schema, nullptr, select, {.reload_tied_head = true, .native_host_only = true}, adapters);
    const int eff_prefill_chunk =
        std::clamp(in.profile.prefill_chunk_tokens, 64, k_max_prefill_chunk_tokens);
    const std::size_t full_prefill_bytes =
        estimate_prefill_scratch_bytes(eff_prefill_chunk, cfg.hidden);
    const std::size_t minimum = std::max(
        fp.prefill.minimum_bytes,
        estimate_prefill_scratch_bytes(std::min(eff_prefill_chunk, 2048), cfg.hidden));
    fp.prefill = {minimum, std::max(minimum, full_prefill_bytes)};
    fp.graph_overhead_bytes = std::max(
        fp.graph_overhead_bytes, estimate_graph_overhead_bytes(cfg.num_layers, in.has_drafter));
    const bool has_fp8 =
        in.facts.cc_major > 0
            ? in.facts.has_fp8
            : (in.profile.precision.kv == kv::Format::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::mxfp8);
    const kv::Format default_kv = has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    fp.default_kv_format = default_kv;
    fp.prefer_default_kv_format = true;
    fp.kv_backing = gpu::KvBacking::vmm_when_growing;
    const std::size_t full_layers = static_cast<std::size_t>(full_layer_count(cfg));
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_kv;
        if (!supports_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = kernels::attn::k_kv_page_tokens;
        const KvPlaneBytes page_pb = layer_kv_bytes(fmt, page_tokens, cfg);
        fp.kv_by_format[i] = gpu::KvFormatFootprint::layered(
            page_tokens, full_layers, page_pb.k, page_pb.v, page_pb.aux);
    }
    const kv::Format probe_kv_fmt =
        supports_kv_format(in.profile.precision.kv) ? in.profile.precision.kv : fp.default_kv_format;
    const std::size_t ckpt_bytes = estimate_checkpoint_state_bytes(cfg, probe_kv_fmt);
    fp.has_slot_checkpoints = gdn_layer_count(cfg) > 0 || kv::is_sealed(probe_kv_fmt);
    fp.bytes_per_checkpoint = fp.has_slot_checkpoints ? ckpt_bytes : std::size_t{0};
    fp.bytes_per_slot_state = std::max(fp.bytes_per_slot_state, ckpt_bytes);
    return fp;
}

}  // namespace

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                      int max_pages_per_slot) noexcept {
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, max_pages_per_slot)) * sizeof(int32_t);
    return estimate_checkpoint_state_bytes(cfg, kv_fmt) + bt_b;
}

std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                           int num_taps) noexcept {
    const int k_heads = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const std::size_t gdn_layers = static_cast<std::size_t>(std::max(0, gdn_layer_count(cfg)));
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, full_layer_count(cfg)));

    const std::size_t gdn_row =
        2u * gdn_layers * static_cast<std::size_t>(2 * qkv_dim + 2 * v_heads) * sizeof(uint16_t);
    const std::size_t seal_row =
        kv::is_sealed(kv_fmt)
            ? full_layers * 2u * static_cast<std::size_t>(cfg.kv_heads * cfg.head_dim) *
                  sizeof(uint16_t)
            : std::size_t{0};
    const std::size_t logits_row =
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);
    const std::size_t taps_row =
        num_taps > 0
            ? static_cast<std::size_t>(num_taps) *
                  static_cast<std::size_t>(std::max(1, cfg.hidden)) * sizeof(uint16_t)
            : std::size_t{0};
    return gdn_row + seal_row + logits_row + taps_row;
}

std::size_t estimate_non_prefill_reserve_bytes(const FinalizeReserveInput& in) noexcept {
    const ModelConfig& m = in.model;
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, m.hidden));
    const int page_tokens = kernels::attn::k_kv_page_tokens;
    const int max_pages =
        in.max_ctx_tokens > 0 ? math::ceil_div(in.max_ctx_tokens, page_tokens) : 1;
    const std::size_t slot0_bytes =
        in.slot_state_bytes > 0 ? in.slot_state_bytes
                                : estimate_slot_state_bytes(m, in.kv_fmt, max_pages);
    const int base_stash_rows = in.enable_spec ? k_max_decode_m : 1;
    const std::size_t verify_row_bytes =
        in.spec_verify_row_bytes > 0 ? in.spec_verify_row_bytes
                                     : estimate_spec_verify_row_bytes(m, in.kv_fmt, 0);
    const std::size_t decode_bytes =
        in.measured_decode_scratch_bytes > 0
            ? in.measured_decode_scratch_bytes
            : std::max<std::size_t>(std::size_t{64} << 20, hidden * 16384u);

    const std::size_t graph_bytes =
        in.use_cuda_graphs ? estimate_graph_overhead_bytes(m.num_layers, in.enable_spec)
                           : std::size_t{0};

    std::size_t total = in.pruned_unembed_bytes;
    total = vram::sat_add(total, slot0_bytes);
    total = vram::sat_add(total, static_cast<std::size_t>(base_stash_rows) * verify_row_bytes);
    total = vram::sat_add(total, decode_bytes);
    total = vram::sat_add(total, graph_bytes);
    total = vram::sat_add(total, in.measured_fixed_overhead_bytes);
    return total;
}

int resolve_finalize_prefill_chunk(const FinalizeReserveInput& in) noexcept {
    int target_chunk = std::clamp(in.prefill_chunk_tokens, 64, k_max_prefill_chunk_tokens);
    if (in.max_ctx_tokens > 0) target_chunk = std::min(target_chunk, in.max_ctx_tokens);
    return clamp_prefill_chunk_to_vram(
               target_chunk, k_min_vram_clamped_chunk, in.est_free_bytes, in.plan_scratch_bytes,
               in.pruned_unembed_bytes, in.vram_floor_bytes, estimate_non_prefill_reserve_bytes(in),
               [&](int c) noexcept { return estimate_prefill_scratch_bytes(c, in.model.hidden); })
        .chunk_tokens;
}

std::size_t estimate_finalize_reserve_bytes(const FinalizeReserveInput& in) noexcept {
    if (in.batch_pool_initialized) return in.pruned_unembed_bytes;

    const int target_chunk = resolve_finalize_prefill_chunk(in);
    const std::size_t prefill_bytes =
        in.measured_prefill_scratch_bytes > 0
            ? in.measured_prefill_scratch_bytes
            : estimate_prefill_scratch_bytes(target_chunk, in.model.hidden);
    return vram::sat_add(estimate_non_prefill_reserve_bytes(in), prefill_bytes);
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen35,
        .name = "qwen35",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_footprint,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .default_drafter = draft::Kind::hybrid,
                .default_drafter_requires_mtp = true,
                .supports_native_hybrid = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .max_verify_nodes = 16,
                .batch = {.max_slots = 64, .recommended_max_slots = 32,
                          .checkpoint_slots = 32, .max_spec_verify_rows = 128},
            },
        .drafter_for_path = &drafter_for_path,
        .probe_vision = &vision::probe_merger,
    };
    return k_family;
}

}  // namespace seppia::models::qwen35
