#include "models/qwen35/probe.h"
#include "vision/probe.h"

#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/qwen35/arch.h"
#include "models/qwen35/names.h"
#include "models/qwen35/prompt.h"
#include "seppia/mem.h"
#include "spec/dflash2/config.h"
#include "spec/plan/mtp.h"
#include "spec/suffix.h"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace seppia::models::qwen35 {

spec::Kind native_drafter(const weights::checkpoint::Bundle& bundle, const ModelConfig& cfg) {
    if (bundle.gguf()) {
        const auto prefix = "blk." + std::to_string(cfg.num_layers) + ".nextn.";
        return bundle.contains(prefix + "eh_proj.weight") && bundle.contains(prefix + "enorm.weight")
                   ? spec::Kind::mtp : spec::Kind::none;
    }
    return weights::has_weight_stem(bundle, "mtp.fc.weight") &&
                   bundle.contains("mtp.pre_fc_norm_embedding.weight") &&
                   bundle.contains("mtp.layers.0.input_layernorm.weight")
               ? spec::Kind::mtp : spec::Kind::none;
}

namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    constexpr std::array<std::string_view, 8> k_needles = {
        "qwen3_5_moe", "qwen3_5moe", "qwen35moe",  "qwen35_moe",
        "qwen3.5_moe", "qwen3_6_moe", "qwen3_6moe", "qwen36moe",
    };
    if (lower_arch == "qwen35") return true;
    for (const std::string_view needle : k_needles) {
        if (lower_arch.find(needle) != std::string_view::npos) return true;
    }
    return false;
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

    cfg.ple_eos_token_id = json_int_or_first(text, "eos_token_id", cfg.ple_eos_token_id);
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

void parse_gguf(const weights::gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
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
    return mem::sat_add(std::size_t{64} << 20, act_bytes);
}

std::size_t estimate_checkpoint_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt) noexcept {
    constexpr std::size_t k_align = 256;
    const std::size_t gdn_b =
        static_cast<std::size_t>(std::max(0, gdn_layer_count(cfg))) *
        (2u * math::align_up(cfg.gdn_conv_layer_elems(), std::size_t{64}) +
         math::align_up(cfg.gdn_rec_layer_elems(), std::size_t{64})) *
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

mem::ModelFootprint probe_footprint(const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    if (eff.config.hidden == 0) eff.config = default_config();
    eff.host_table_path.reset();
    const ModelConfig& cfg = eff.config;
    auto select = [](DenseTensor& tensor, const FootprintProbeInput& input,
                     const weights::checkpoint::Bundle& bundle) {
        return stacked_projection_layout(tensor, input, bundle,
                                          {.native_fp8 = true,
                                           .fold_scratch = k_lora_fold_scratch_bytes});
    };
    const auto adapters = [&](const weights::checkpoint::Bundle& bundle) {
        return open_adapters(bundle, cfg, eff.loras,
                             eff.weight_policy && eff.weight_policy->is_embed_host);
    };
    mem::ModelFootprint fp = probe_standard_footprint(
        eff, k_qwen35_schema, nullptr, select,
        {.reload_tied_head = true,
         .host_embed = HostEmbedMode::native_only,
         .fold_policy = {.native_fp8 = true, .fold_scratch = k_lora_fold_scratch_bytes}},
        adapters);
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
    fp.kv_backing = mem::KvBacking::vmm_when_growing;
    const int full_layers = full_layer_count(cfg);
    const std::size_t gdn_ckpt_bytes =
        static_cast<std::size_t>(std::max(0, gdn_layer_count(cfg))) *
        (2u * math::align_up(cfg.gdn_conv_layer_elems(), std::size_t{64}) +
         math::align_up(cfg.gdn_rec_layer_elems(), std::size_t{64})) *
        sizeof(float);
    const std::size_t seal_verify_extra =
        static_cast<std::size_t>(std::max(0, full_layers)) * 2u *
        static_cast<std::size_t>(cfg.kv_heads * cfg.head_dim) * sizeof(uint16_t);
    models::finalize_family_footprint(
        fp,
        models::FamilyFootprintSpec{
            .kv_layout = models::KvLayoutKind::gqa_qsa,
            .supported_kv_mask = k_gqa_kv_mask,
            .prefer_default_kv = true,
            .full_layers = full_layers,
            .page_tokens = kernels::attn::k_kv_page_tokens,
            .family_checkpoint_bytes = gdn_ckpt_bytes,
            .family_has_checkpoints = gdn_layer_count(cfg) > 0,
            .family_verify_row_bytes =
                estimate_spec_verify_row_bytes(cfg, kv::Format::bf16, fp.drafter.tap_count),
            .seal_verify_row_extra_bytes = seal_verify_extra,
            .vmm_grow_chunk_bytes = std::size_t{2} << 20,
            .min_prefill_chunk_tokens = min_prefill_chunk,
            .min_verify_rows = in.has_drafter ? k_max_decode_m : 0,
        },
        eff);
    if (cfg.has_mtp && in.has_drafter && fp.drafter.native == spec::Kind::mtp) {
        const int page_toks = kernels::attn::k_kv_page_tokens;
        const kv::Format mtp_kv_fmt = in.facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16;
        const KvPlaneBytes mtp_pb = layer_kv_bytes(mtp_kv_fmt, page_toks, cfg);
        const std::size_t mtp_page_bytes = mtp_pb.k + mtp_pb.v + mtp_pb.aux;
        const std::size_t hidden_u = static_cast<std::size_t>(std::max(1, cfg.hidden));
        const std::size_t pending_h_bytes = hidden_u * sizeof(uint16_t);
        const int mtp_fitted_ctx =
            (in.profile.ctx.tokens > 0) ? std::max(16, in.profile.ctx.tokens)
                                        : std::max(16, cfg.max_position_embeddings);
        const spec::MtpFootprintPlan mtp_plan = spec::plan_mtp_footprint(spec::MtpFootprintSpec{
            .fitted_ctx_tokens = mtp_fitted_ctx,
            .min_ctx_tokens = 16,
            .page_tokens = page_toks,
            .bytes_per_page = mtp_page_bytes,
            .fixed_extra_slot_bytes = pending_h_bytes,
            .page_table_entry_bytes = sizeof(int32_t),
            .requested_slots = spec::k_mtp_max_neural_slots,
            .usable_vram_bytes = in.facts.vram_bytes / 4u,
            .total_vram_bytes = in.facts.vram_bytes,
        });
        fp.drafter.max_neural_slots = mtp_plan.max_neural_slots;
        fp.drafter.neural_slot_bytes = mtp_plan.extra_slot_bytes;

        const std::size_t slot0_pages =
            static_cast<std::size_t>(std::max(1, mtp_plan.ring.slot0_ctx_tokens / page_toks));
        const std::size_t mtp_slot0_bytes =
            math::align_up(slot0_pages * mtp_pb.k, spec::k_mtp_pool_align_bytes) +
            math::align_up(slot0_pages * mtp_pb.v, spec::k_mtp_pool_align_bytes) +
            math::align_up(slot0_pages * mtp_pb.aux, spec::k_mtp_pool_align_bytes) +
            math::align_up(pending_h_bytes, spec::k_mtp_pool_align_bytes) +
            math::align_up(slot0_pages * sizeof(int32_t), spec::k_mtp_pool_align_bytes);
        const int max_mtp_steps = std::max(1, k_max_decode_m - 1);
        const std::size_t mtp_fixed_bytes =
            2u * math::align_up(static_cast<std::size_t>(spec::k_mtp_max_batch_slots) * hidden_u *
                                    sizeof(uint16_t),
                                weights::k_align_bytes) +
            math::align_up(static_cast<std::size_t>(std::max(max_mtp_steps,
                                                             spec::k_suffix_max_tokens)) *
                               sizeof(int32_t),
                           weights::k_align_bytes) +
            math::align_up(static_cast<std::size_t>(max_mtp_steps) *
                               static_cast<std::size_t>(kernels::head::k_max_sparse_topk) *
                               (sizeof(int32_t) + sizeof(float)),
                           weights::k_align_bytes) +
            weights::k_align_bytes;
        const std::size_t qg_dim =
            static_cast<std::size_t>(std::max(1, cfg.q_heads * cfg.head_dim * 2));
        const std::size_t kv_dim =
            static_cast<std::size_t>(std::max(1, cfg.kv_heads * cfg.head_dim));
        const std::size_t exec_m = static_cast<std::size_t>(spec::k_mtp_max_batch_slots);
        const std::size_t vocab_u = static_cast<std::size_t>(std::max(0, cfg.vocab_size));
        const std::size_t gqa_items =
            exec_m * static_cast<std::size_t>(std::max(1, cfg.q_heads)) * std::size_t{32};
        const std::size_t gqa_partials_bytes = math::align_up(
            gqa_items *
                (static_cast<std::size_t>(std::max(1, cfg.head_dim)) * sizeof(float) +
                 2u * sizeof(float)),
            std::size_t{256});
        const std::size_t step_peak_bytes =
            exec_m * (6u * hidden_u + qg_dim + 2u * kv_dim) * sizeof(uint16_t) +
            exec_m * vocab_u * sizeof(float) +
            exec_m * static_cast<std::size_t>(kernels::head::k_max_sparse_topk) *
                (sizeof(int32_t) + sizeof(float)) +
            gqa_partials_bytes;
        const std::size_t kv_m =
            static_cast<std::size_t>(std::max(128, spec::k_mtp_max_batch_observe_rows));
        const std::size_t kv_peak_bytes =
            kv_m * (7u * hidden_u + qg_dim + 4u * kv_dim) * sizeof(uint16_t) +
            2u * hidden_u * hidden_u * sizeof(uint16_t);
        const std::size_t mtp_scratch_bytes =
            math::align_up(std::max(step_peak_bytes, kv_peak_bytes), weights::k_align_bytes);
        const std::size_t mtp_runtime_bytes =
            mem::sat_add(mtp_slot0_bytes, mem::sat_add(mtp_fixed_bytes, mtp_scratch_bytes));
        fp.drafter.storage = mem::WorkingSet{
            mem::sat_add(fp.drafter.storage.minimum_bytes, mtp_runtime_bytes),
            mem::sat_add(fp.drafter.storage.preferred_bytes, mtp_runtime_bytes),
        };
    }
    const bool embed_on_host = eff.weight_policy && eff.weight_policy->is_embed_host;
    const FixedArenaLayout fixed =
        plan_fixed_arena(cfg, in.facts, in.profile.precision.paths, embed_on_host, k_max_step_rows,
                         0, 0, false);
    const std::size_t sampler_single_logits =
        math::align_up(static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float),
                       weights::k_align_bytes);
    const std::size_t hidden_bytes = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t decode_base =
        mem::sat_add(std::max<std::size_t>(std::size_t{128} << 20, hidden_bytes * 16384u),
                      kernels::dense::q8_workspace_bytes());
    fp.decode_scratch_bytes =
        std::max<std::size_t>(fp.decode_scratch_bytes,
                              mem::sat_add(decode_base,
                                            mem::sat_add(fixed.total_bytes, sampler_single_logits)));
    const bool has_taps =
        in.has_drafter && (fp.drafter.tap_count > 0 || fp.drafter.native != spec::Kind::mtp);
    fp.warm_graphs = warm_graph_profile({
        .has_drafter = in.has_drafter,
        .record_taps = has_taps,
        .use_trees = has_taps,
    });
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
        .warm_graph_profile = &warm_graph_profile,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .supports_lora = true,
                .supports_logprobs = true,
                .default_drafter = spec::Kind::hybrid,
                .default_drafter_requires_mtp = true,
                .supported_kv_mask = k_gqa_kv_mask,
                .supported_drafter_mask =
                    drafter_mask(spec::Kind::none, spec::Kind::mtp, spec::Kind::dflash2,
                                 spec::Kind::suffix, spec::Kind::hybrid),
                .supports_native_hybrid = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .max_verify_nodes = 16,
                .max_dflash2_cascade_passes = 2,
                .batch = {.max_slots = 64, .recommended_max_slots = 32,
                          .checkpoint_slots = nn::k_max_checkpoint_slots,
                          .max_spec_verify_rows = k_max_step_rows},
            },
        .drafter_for_path = &models::dflash2_drafter_for_path,
        .probe_vision = &probe_vision_merger,
    };
    return k_family;
}

}  // namespace seppia::models::qwen35
