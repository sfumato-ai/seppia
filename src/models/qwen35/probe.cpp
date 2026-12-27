#include "models/qwen35/probe.h"
#include "models/common/vision/probe.h"

#include "kernels/dense/dense.h"
#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/spec/window.h"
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
    cfg.vocab_padded = cfg.vocab_size;
    cfg.has_vision = root.contains("vision_config") && root["vision_config"].is_object();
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
    cfg.vocab_padded = cfg.vocab_size;
    cfg.has_vision = file.kv_bool("clip.has_vision_encoder").value_or(false) ||
                     file.find("v.patch_embd.weight") != nullptr;
    finalize_standard_transformer(nullptr, cfg);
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
        cfg.max_position_embeddings > 0
            ? std::clamp(in.profile.prefill_chunk_tokens, 64,
                         std::max(64, cfg.max_position_embeddings))
            : std::max(64, in.profile.prefill_chunk_tokens);
    const int min_prefill_chunk = std::min(eff_prefill_chunk, 2048);
    fp.max_prefill_chunk_tokens = eff_prefill_chunk;
    fp.min_prefill_chunk_tokens = min_prefill_chunk;
    const std::size_t full_prefill_bytes =
        estimate_prefill_scratch_bytes(eff_prefill_chunk, cfg.hidden);
    const std::size_t minimum = std::max(
        fp.prefill.minimum_bytes,
        estimate_prefill_scratch_bytes(min_prefill_chunk, cfg.hidden));
    fp.prefill = {minimum, std::max(minimum, full_prefill_bytes)};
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
    const std::size_t sampler_slot_bytes = sampler_per_slot_state_bytes(cfg.vocab_size);
    const std::size_t sampler_verify_row = sampler_per_verify_row_bytes(cfg.vocab_size);
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_kv;
        if (!supports_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = kernels::attn::k_kv_page_tokens;
        const KvPlaneBytes page_pb = layer_kv_bytes(fmt, page_tokens, cfg);
        auto& kv_fp = fp.kv_by_format[i];
        kv_fp = gpu::KvFormatFootprint::layered(
            page_tokens, full_layers, page_pb.k, page_pb.v, page_pb.aux);
        const std::size_t fmt_ckpt_bytes = estimate_checkpoint_state_bytes(cfg, fmt);
        const bool fmt_has_ckpt = gdn_layer_count(cfg) > 0 || kv::is_sealed(fmt);
        kv_fp.has_slot_checkpoints = fmt_has_ckpt;
        kv_fp.bytes_per_checkpoint = fmt_has_ckpt ? fmt_ckpt_bytes : std::size_t{0};
        kv_fp.bytes_per_slot_state =
            std::max(fp.bytes_per_slot_state, fmt_ckpt_bytes) + sampler_slot_bytes;
        kv_fp.bytes_per_verify_row =
            estimate_spec_verify_row_bytes(cfg, fmt, fp.drafter.tap_count) + sampler_verify_row;
        kv_fp.vmm_grow_chunk_bytes = std::size_t{2} << 20;
    }
    const kv::Format probe_kv_fmt =
        supports_kv_format(in.profile.precision.kv) ? in.profile.precision.kv : fp.default_kv_format;
    const auto& probe_kv = fp.kv_by_format[static_cast<std::size_t>(probe_kv_fmt)];
    fp.has_slot_checkpoints = probe_kv.has_slot_checkpoints.value_or(false);
    fp.bytes_per_checkpoint = probe_kv.bytes_per_checkpoint;
    fp.bytes_per_slot_state = probe_kv.bytes_per_slot_state;
    fp.bytes_per_verify_row = probe_kv.bytes_per_verify_row;
    if (cfg.has_mtp && in.has_drafter && fp.drafter.native == draft::Kind::mtp) {
        const int page_toks = kernels::attn::k_kv_page_tokens;
        const KvPlaneBytes mtp_pb = layer_kv_bytes(probe_kv_fmt, page_toks, cfg);
        const std::size_t mtp_page_bytes = mtp_pb.k + mtp_pb.v + mtp_pb.aux;
        const std::size_t pending_h_bytes =
            static_cast<std::size_t>(std::max(1, cfg.hidden)) * sizeof(uint16_t);
        const MtpFootprintPlan mtp_plan = plan_mtp_footprint(MtpFootprintSpec{
            .fitted_ctx_tokens = std::max(16, cfg.max_position_embeddings),
            .min_ctx_tokens = 16,
            .page_tokens = page_toks,
            .bytes_per_page = mtp_page_bytes,
            .fixed_extra_slot_bytes = pending_h_bytes,
            .page_table_entry_bytes = sizeof(int32_t),
            .requested_slots = k_mtp_max_neural_slots,
            .usable_vram_bytes = in.facts.vram_bytes / 4u,
            .total_vram_bytes = in.facts.vram_bytes,
        });
        fp.drafter.max_neural_slots = mtp_plan.max_neural_slots;
        fp.drafter.neural_slot_bytes = mtp_plan.extra_slot_bytes;
    }
    const bool embed_on_host = eff.weight_policy && eff.weight_policy->is_embed_host;
    const FixedArenaLayout fixed =
        plan_fixed_arena(cfg, in.facts, in.profile.precision.paths, embed_on_host, k_max_step_rows,
                         0, 0, false);
    const std::size_t sampler_single_logits =
        math::align_up(static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float),
                       model::k_align_bytes);
    const std::size_t hidden_bytes = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t decode_base =
        vram::sat_add(std::max<std::size_t>(std::size_t{128} << 20, hidden_bytes * 16384u),
                      kernels::dense::q8_workspace_bytes());
    fp.decode_scratch_bytes =
        std::max<std::size_t>(fp.decode_scratch_bytes,
                              vram::sat_add(decode_base,
                                            vram::sat_add(fixed.total_bytes, sampler_single_logits)));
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
                .supports_lora = true,
                .supports_logprobs = true,
                .default_drafter = draft::Kind::hybrid,
                .default_drafter_requires_mtp = true,
                .supported_kv_mask = k_gqa_kv_mask,
                .supported_drafter_mask =
                    drafter_mask(draft::Kind::none, draft::Kind::mtp, draft::Kind::dflash2,
                                 draft::Kind::suffix, draft::Kind::hybrid),
                .supports_native_hybrid = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .max_verify_nodes = 16,
                .batch = {.max_slots = 64, .recommended_max_slots = 32,
                          .checkpoint_slots = models::k_max_checkpoint_slots,
                          .max_spec_verify_rows = k_max_step_rows},
            },
        .drafter_for_path = &drafter_for_path,
        .probe_vision = &vision::probe_merger,
    };
    return k_family;
}

}  // namespace seppia::models::qwen35
