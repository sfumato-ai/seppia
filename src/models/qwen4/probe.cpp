#include "models/qwen4/probe.h"
#include "models/common/vision/probe.h"

#include "kernels/dense/dense.h"
#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/spec/window.h"
#include "models/qwen4/adapters.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/prompt.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace seppia::models::qwen4 {

draft::Kind native_drafter(const checkpoint::Bundle& bundle, const ModelConfig& model) {
    if (bundle.gguf()) {
        const auto prefix = "blk." + std::to_string(model.num_layers) + ".nextn.";
        return bundle.contains(prefix + "eh_proj.weight") && bundle.contains(prefix + "enorm.weight") &&
                       bundle.contains(prefix + "hnorm.weight")
                   ? draft::Kind::mtp : draft::Kind::none;
    }
    return has_hf_linear(bundle, "mtp.fc_embedding.weight") &&
                   has_hf_linear(bundle, "mtp.fc_hidden.weight") &&
                   has_hf_linear(bundle, "mtp.layers.0.self_attn.q_proj.weight")
               ? draft::Kind::mtp : draft::Kind::none;
}

namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("qwen4") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::qwen4_35b_a3b(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    cfg.shared_inter_size = json_int(text, "shared_expert_intermediate_size", cfg.shared_inter_size);
    cfg.hc_count = json_int(text, "hc_count", cfg.hc_count);
    cfg.hc_lowrank = json_int(text, "hc_lowrank", cfg.hc_lowrank);
    cfg.full_attn_interval = json_int(text, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = json_int(text, "linear_num_key_heads", cfg.gdn_k_heads);
    cfg.gdn_v_heads = json_int(text, "linear_num_value_heads", cfg.gdn_v_heads);
    cfg.gdn_head_dim = json_int(text, "linear_key_head_dim", cfg.gdn_head_dim);
    cfg.gdn_conv_k = json_int(text, "linear_conv_kernel_dim", cfg.gdn_conv_k);
    cfg.indexer_q_heads = json_int(text, "indexer_n_heads", cfg.indexer_q_heads);
    cfg.indexer_kv_heads = json_int(text, "indexer_kv_heads", cfg.indexer_kv_heads);
    cfg.indexer_head_dim = json_int(text, "indexer_head_dim", cfg.indexer_head_dim);
    cfg.indexer_budget = json_int(text, "indexer_budget", cfg.indexer_budget);
    cfg.indexer_compress_ratio = json_int(text, "indexer_compress_ratio", cfg.indexer_compress_ratio);
    cfg.ple_embed_dim = json_int(text, "ple_embed_dim", cfg.ple_embed_dim);
    cfg.ple_ngram_size = json_int(text, "ngram_size", cfg.ple_ngram_size);
    cfg.ple_heads_per_ngram = json_int(text, "heads_per_ngram", cfg.ple_heads_per_ngram);
    cfg.ple_conv_k = json_int(text, "ple_conv_kernel_size", cfg.ple_conv_k);
    cfg.ple_vocab_base = json_int(text, "ngram_vocab_size_base", cfg.ple_vocab_base);
    cfg.ple_vocab_divisor = json_int(text, "make_ngram_vocab_size_divisible_by", cfg.ple_vocab_divisor);
    if (auto it = text.find("ple_layer_ids"); it != text.end() && it->is_array()) {
        cfg.ple_layer_idx = (!it->empty() && (*it)[0].is_number_integer()) ? ((*it)[0].get<int>() - 1) : -1;
    }
    if (auto it = text.find("eos_token_id"); it != text.end()) {
        if (it->is_number_integer()) {
            cfg.ple_eos_token_id = it->get<int>();
        } else if (it->is_array() && !it->empty() && (*it)[0].is_number_integer()) {
            cfg.ple_eos_token_id = (*it)[0].get<int>();
        }
    }
    cfg.ple_image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", cfg.ple_image_token_id));
    if (text.contains("mtp") && text["mtp"].is_object()) {
        cfg.has_mtp = true;
        cfg.max_mtp_depth = std::max(3, cfg.max_mtp_depth);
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
    }

    cfg.shared_inter_size = gguf_int(file, pfx, "expert_shared_feed_forward_length", cfg.shared_inter_size);
    cfg.hc_count = gguf_int(file, pfx, "hyper_connection.count", cfg.hc_count);
    cfg.hc_lowrank = gguf_int(file, pfx, "hyper_connection.low_rank", cfg.hc_lowrank);
    cfg.full_attn_interval = gguf_int(file, pfx, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_v_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.indexer_q_heads = gguf_int(file, pfx, "attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_head_dim = gguf_int(file, pfx, "attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = gguf_int(file, pfx, "attention.indexer.top_k", cfg.indexer_budget);
    for (uint64_t r : gguf_u64_arr(file, pfx, "attention.compress_ratios")) {
        if (r > 0) {
            cfg.indexer_compress_ratio = static_cast<int>(r);
            break;
        }
    }
    const auto ple_layers = gguf_u64_arr(file, pfx, "ple.layers");
    if (!ple_layers.empty()) {
        cfg.ple_layer_idx = static_cast<int>(ple_layers[0]);
        cfg.ple_ngram_size = gguf_int(file, pfx, "ple.ngram_size", cfg.ple_ngram_size);
        cfg.ple_heads_per_ngram = gguf_int(file, pfx, "ple.heads_per_ngram", cfg.ple_heads_per_ngram);
        cfg.ple_conv_k = gguf_int(file, pfx, "ple.conv_kernel", cfg.ple_conv_k);
        cfg.ple_eos_token_id = gguf_int(file, pfx, "ple.eos_token_id", cfg.ple_eos_token_id);
        cfg.ple_image_token_id = gguf_int(file, pfx, "ple.image_token_id", cfg.ple_image_token_id);
        const int head_dim_ple = gguf_int(file, pfx, "embedding_length_per_layer_input", 0);
        const int n_heads_ple = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        if (head_dim_ple > 0 && n_heads_ple > 0) cfg.ple_embed_dim = head_dim_ple * n_heads_ple;
    } else {
        cfg.ple_layer_idx = -1;
    }
    finalize_standard_transformer(nullptr, cfg);
}

constexpr std::size_t estimate_prefill_scratch_bytes(int chunk_tokens, int hidden_dim) noexcept {
    const std::size_t hidden = static_cast<std::size_t>(hidden_dim > 0 ? hidden_dim : 1);
    const std::size_t raw = static_cast<std::size_t>(chunk_tokens > 0 ? chunk_tokens : 1) *
                            hidden * 56u;
    return raw > (std::size_t{64} << 20) ? raw : (std::size_t{64} << 20);
}

std::size_t estimate_checkpoint_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                            bool has_ple) noexcept {
    constexpr std::size_t k_align = 256;
    const std::size_t gdn_b =
        static_cast<std::size_t>(std::max(0, num_gdn_layers(cfg))) *
        (2u * math::align_up(gdn_conv_layer_elems(cfg), std::size_t{64}) +
         math::align_up(gdn_rec_layer_elems(cfg), std::size_t{64})) *
        sizeof(float);
    const std::size_t ple_b =
        has_ple ? math::align_up(ple_conv_state_bytes(cfg) / sizeof(float), std::size_t{64}) *
                      sizeof(float)
                : std::size_t{0};
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, num_full_layers(cfg)));
    const std::size_t seal_b =
        kv::is_sealed(kv_fmt)
            ? full_layers * 2u *
                  (math::align_up(kv::seal_sink_visit_bytes(cfg), k_align) +
                   math::align_up(kv::seal_win_visit_bytes(cfg), k_align))
            : std::size_t{0};
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        full_layers *
        math::align_up(static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd),
                       std::size_t{64}) *
        sizeof(float);
    return gdn_b + ple_b + seal_b + tail_b;
}

constexpr TensorNamingSchema k_qwen4_schema = standard_tensor_schema(native_drafter);

draft::Kind drafter_for_path(const std::filesystem::path& path) {
    return dflash2::is_dflash2_checkpoint(path) ? draft::Kind::dflash2 : draft::Kind::none;
}

void measure_ple(const checkpoint::Bundle& bundle, const ModelConfig& cfg, gpu::ModelFootprint& fp) {
    if (cfg.ple_layer_idx < 0) return;
    const auto source = PleTableSource::find(bundle, cfg.ple_layer_idx);
    if (source.shards.empty()) return;
    const auto dim = PleParams::dimensions(cfg).head_dim;
    fp.aux_mmap_bytes = source.bytes;
    fp.supports_ple_ram = can_map_ple(source.shards.front()->storage, dim) && source.rows(dim);
}

bool is_qwen4_bf16_projection(std::string_view name) noexcept {
    return name.ends_with(".indexer.index_qk_proj.weight") ||
           name.ends_with(".indexer.q_proj.weight") || name.ends_with(".indexer.k_proj.weight") ||
           name.ends_with(".ple.key_proj.weight") || name.ends_with(".ple.value_proj.weight") ||
           name.ends_with(".ple_key.weight") || name.ends_with(".ple_value.weight") ||
           name.ends_with(".hc_attn_inject.weight") || name.ends_with(".hc_ffn_inject.weight");
}

bool is_qwen4_excluded_fp8_repack(std::string_view name) noexcept {
    return name.starts_with("output_hc_") ||
           name.find("hyper_connection_mixer") != std::string_view::npos;
}

gpu::ModelFootprint probe_qwen4_footprint(const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    if (eff.config.hidden == 0) eff.config = default_config();
    const ModelConfig& cfg = eff.config;
    auto select = [](DenseTensor& tensor, const FootprintProbeInput& input,
                     const checkpoint::Bundle& bundle) -> model::DensePlanes {
        const auto& src = tensor.src;
        const std::string_view name = src.name;
        const bool tiles = tensor.weight.cols % 256 == 0 && (src.mapped || src.data);
        if (name.ends_with(".ple_conv1d.weight") || name.ends_with(".ple.conv1d.weight") ||
            name.ends_with("norm_key.weight") || name.ends_with("norm_query.weight") ||
            name.ends_with("norm_conv.weight")) {
            return model::vector_planes<float>(src.numel());
        }
        if (src.source_container == weights::Container::gguf &&
            (name.find(".hc_attn_") != std::string_view::npos ||
             name.find(".hc_ffn_") != std::string_view::npos)) {
            const auto part = name.substr(name.rfind('_') + 1);
            if ((part == "down.weight" || part == "inject.weight") &&
                !name.ends_with("_down_inject.weight") &&
                bundle.contains(std::string(name.substr(0, name.rfind('_'))) + "_down_inject.weight")) {
                return {};
            }
        }
        if (tensor.floating() && tensor.role == DenseRole::dense) {
            if (name.starts_with("output_hc_") || name.find(".hc_attn_") != std::string_view::npos ||
                name.find(".hc_ffn_") != std::string_view::npos) {
                if (f32_vector(name)) return model::vector_planes<float>(src.numel());
                if (bf16_projection(name) || is_qwen4_bf16_projection(name)) return tensor.encoded();
                const auto fmt = model::resolve_head_format(input.profile.precision.dense, input.facts);
                return tensor.stacked(fmt, false);
            }
            if (name.ends_with(".input_mix_weight_down.weight") ||
                name.ends_with(".input_mix_weight_up.weight") ||
                name.ends_with(".block_inject_weight.weight")) {
                const bool combined =
                    stack_float_rows(tensor, bundle, {".input_mix_weight_down.weight",
                                                       ".block_inject_weight.weight"});
                if (combined && tensor.weight.rows == 0) return {};
                if (!combined && name.ends_with(".block_inject_weight.weight")) return tensor.encoded();
                const auto fmt = model::resolve_head_format(input.profile.precision.dense, input.facts);
                return tensor.stacked(fmt, false);
            }
        }
        return stacked_projection_layout(
            tensor, input, bundle,
            {.retain_quantized_folds = true,
             .fold_scratch = k_lora_fold_scratch_bytes,
             .extra_bf16_projection = is_qwen4_bf16_projection,
             .extra_fp8_repack_exclude = is_qwen4_excluded_fp8_repack},
            tiles);
    };
    const auto adapters = [&](const checkpoint::Bundle& bundle) {
        return open_adapters(bundle, cfg, eff.loras,
                             eff.weight_policy && eff.weight_policy->is_embed_host);
    };
    gpu::ModelFootprint fp = probe_standard_footprint(
        eff, k_qwen4_schema, nullptr, select,
        {.reload_tied_head = true, .native_host_only = true, .host_table = measure_ple}, adapters);
    const int eff_prefill_chunk =
        std::clamp(in.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    fp.max_prefill_chunk_tokens = eff_prefill_chunk;
    const std::size_t full_prefill_bytes =
        estimate_prefill_scratch_bytes(eff_prefill_chunk, cfg.hidden);
    const std::size_t minimum = estimate_prefill_scratch_bytes(
        std::min(eff_prefill_chunk, k_min_vram_clamped_chunk), cfg.hidden);
    fp.prefill = {minimum, std::max(minimum, full_prefill_bytes)};
    fp.supports_nvme_experts = false;
    const bool has_fp8 =
        in.facts.cc_major > 0
            ? in.facts.has_fp8
            : (in.profile.precision.kv == kv::Format::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::mxfp8);
    const kv::Format default_kv = has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    fp.default_kv_format = default_kv;
    fp.prefer_default_kv_format = true;
    const std::size_t full_layers = static_cast<std::size_t>(num_full_layers(cfg));
    if (full_layers > 0) {
        const int ratio =
            cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
        const int budget = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_idx_budget;
        fp.kv_resident = gpu::KvResidentCapability{
            .supported = true,
            .sparse_block_tokens = ratio,
            .max_selected_blocks_per_row = std::max(1, budget / std::max(1, ratio)),
            .min_resident_pages = 1024,
        };
    }
    const bool has_ple = cfg.ple_layer_idx >= 0;
    const std::size_t sampler_slot_bytes = sampler_per_slot_state_bytes(cfg.vocab_size);
    const std::size_t sampler_verify_row = sampler_per_verify_row_bytes(cfg.vocab_size);
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_kv;
        if (!is_supported_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = kernels::attn::k_kv_page_tokens;
        const KvLayerBytes page_lb = single_layer_kv_bytes(fmt, page_tokens, cfg);
        auto& kv_fp = fp.kv_by_format[i];
        kv_fp = gpu::KvFormatFootprint::layered(
            page_tokens, full_layers, page_lb.k, page_lb.v, page_lb.aux, page_lb.pool);
        const std::size_t fmt_ckpt_bytes = estimate_checkpoint_state_bytes(cfg, fmt, has_ple);
        const bool fmt_has_ckpt = num_gdn_layers(cfg) > 0 || has_ple || kv::is_sealed(fmt);
        kv_fp.has_slot_checkpoints = fmt_has_ckpt;
        kv_fp.bytes_per_checkpoint = fmt_has_ckpt ? fmt_ckpt_bytes : std::size_t{0};
        kv_fp.bytes_per_slot_state =
            std::max(fp.bytes_per_slot_state, fmt_ckpt_bytes) + sampler_slot_bytes;
        kv_fp.bytes_per_verify_row =
            estimate_spec_verify_row_bytes(cfg, fmt, has_ple, 0) + sampler_verify_row;
        kv_fp.vmm_grow_chunk_bytes = std::size_t{2} << 20;
    }
    const kv::Format probe_kv_fmt = is_supported_kv_format(in.profile.precision.kv)
                                        ? in.profile.precision.kv
                                        : fp.default_kv_format;
    const auto& probe_kv = fp.kv_by_format[static_cast<std::size_t>(probe_kv_fmt)];
    fp.has_slot_checkpoints = probe_kv.has_slot_checkpoints.value_or(false);
    fp.bytes_per_checkpoint = probe_kv.bytes_per_checkpoint;
    fp.bytes_per_slot_state = probe_kv.bytes_per_slot_state;
    fp.bytes_per_verify_row = probe_kv.bytes_per_verify_row;
    if (cfg.has_mtp && in.has_drafter && fp.drafter.native == draft::Kind::mtp) {
        const int page_toks = kernels::attn::k_kv_page_tokens;
        const kv::Format mtp_kv = in.facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16;
        const std::size_t mtp_page_bytes =
            kernels::attn::gqa_k_bytes(mtp_kv, page_toks, cfg.kv_heads, cfg.head_dim) +
            kernels::attn::gqa_v_bytes(mtp_kv, page_toks, cfg.kv_heads, cfg.head_dim) +
            kernels::attn::gqa_aux_bytes(mtp_kv, page_toks, cfg.kv_heads, cfg.head_dim);
        const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
        const std::size_t pending_h_bytes =
            static_cast<std::size_t>(hc_count) * static_cast<std::size_t>(std::max(1, cfg.hidden)) *
            sizeof(uint16_t);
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
    const std::size_t hidden_bytes = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t decode_bytes =
        std::max<std::size_t>(std::size_t{144} << 20, hidden_bytes * 16384u);
    std::size_t ple_dev_bytes = 0;
    std::size_t ple_host_ring_bytes = 0;
    const bool ple_uva_expected =
        has_ple && fp.supports_ple_ram && fp.aux_mmap_bytes > 0 && !in.facts.is_unified_memory;
    const std::size_t eff_vram_bytes =
        in.vram_budget_bytes ? std::min(in.facts.vram_bytes, *in.vram_budget_bytes)
                             : in.facts.vram_bytes;
    if (needs_ple_staging_ring(has_ple, ple_uva_expected, eff_prefill_chunk)) {
        const std::size_t ple_dim =
            static_cast<std::size_t>(cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim);
        const std::size_t per_tok_bytes = ple_dim * sizeof(uint16_t);
        const std::size_t ram_avail_bytes =
            in.host ? in.host->mem.effective_available_bytes() : std::size_t{0};
        const std::size_t ram_headroom_bytes =
            in.host ? in.host->pin_headroom_bytes : std::size_t{0};
        const std::size_t pin_rem_bytes =
            in.host ? vram::sat_sub(in.host->pin_limit_bytes, in.host->pinned_bytes)
                    : std::size_t{0};
        const std::size_t slot_bytes = choose_ple_ring_bytes(PleRingBudget{
            .chunk_tokens = eff_prefill_chunk,
            .min_step_rows = k_max_step_rows,
            .per_tok_bytes = per_tok_bytes,
            .vram_bytes = eff_vram_bytes,
            .ram_avail_bytes = ram_avail_bytes,
            .ram_headroom_bytes = ram_headroom_bytes,
            .host_pin_limit_bytes = pin_rem_bytes,
        });
        ple_dev_bytes = 2u * slot_bytes;
        ple_host_ring_bytes = 2u * slot_bytes;
    }
    fp.aux_pinned_ram_bytes = std::max(
        fp.aux_pinned_ram_bytes,
        vram::sat_add(k_qwen4_base_pinned_ram_bytes, ple_host_ring_bytes));
    const std::size_t mega_rollback_bytes = mega_rollback_arena_bytes(cfg, probe_kv_fmt, has_ple);
    const int gdn_kh = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int gdn_vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int gdn_qkv_dim = (2 * gdn_kh + gdn_vh) * gdn_hd;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int idx_kv_heads =
        cfg.indexer_kv_heads > 0 ? cfg.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t gdn_layers_u = static_cast<std::size_t>(std::max(0, num_gdn_layers(cfg)));
    const std::size_t gdn_row_bytes =
        2u * gdn_layers_u * static_cast<std::size_t>(2 * gdn_qkv_dim + 2 * gdn_vh) *
        sizeof(uint16_t);
    const std::size_t ple_stash_row_bytes =
        has_ple ? static_cast<std::size_t>(hc_count) * hidden_bytes * sizeof(uint16_t)
                : std::size_t{0};
    const std::size_t qsa_stash_row_bytes =
        full_layers * static_cast<std::size_t>(idx_kv_heads * idx_hd) * sizeof(uint16_t);
    const std::size_t seal_stash_row_bytes =
        kv::is_sealed(probe_kv_fmt)
            ? full_layers * 2u * static_cast<std::size_t>(cfg.kv_heads * cfg.head_dim) *
                  sizeof(uint16_t)
            : std::size_t{0};
    const std::size_t stash_row_bytes =
        gdn_row_bytes + ple_stash_row_bytes + qsa_stash_row_bytes + seal_stash_row_bytes;
    const int stash_floor_rows = default_gdn_stash_rows(eff_vram_bytes);
    const std::size_t uncharged_gdn_stash_rows =
        stash_floor_rows > k_tight_gdn_stash_rows
            ? static_cast<std::size_t>(stash_floor_rows - k_tight_gdn_stash_rows)
            : std::size_t{0};
    const std::size_t gdn_stash_floor_bytes = uncharged_gdn_stash_rows * stash_row_bytes;
    const std::size_t vocab_f32_bytes =
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);
    const std::size_t fixed_sampler_and_spec_io_bytes =
        vocab_f32_bytes +
        (in.has_drafter ? static_cast<std::size_t>(k_max_decode_m + 1) * vocab_f32_bytes
                        : std::size_t{0});
    const std::size_t non_prefill_extra = vram::sat_add(
        vram::sat_add(vram::sat_add(decode_bytes, ple_dev_bytes), mega_rollback_bytes),
        vram::sat_add(vram::sat_add(kernels::dense::q8_workspace_bytes(), gdn_stash_floor_bytes),
                      fixed_sampler_and_spec_io_bytes));
    fp.decode_scratch_bytes = std::max(fp.decode_scratch_bytes, non_prefill_extra);
    fp.expected_warm_graph_count = 114;
    return fp;
}

}

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                      int max_pages_per_slot) noexcept {
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, max_pages_per_slot)) * sizeof(int32_t);
    return estimate_checkpoint_state_bytes(cfg, kv_fmt, has_ple) + bt_b;
}

std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                           int num_taps) noexcept {
    const int k_heads = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int hidden = std::max(1, cfg.hidden);
    const int hc_dim = hc_count * hidden;
    const int idx_kv_heads =
        cfg.indexer_kv_heads > 0 ? cfg.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t gdn_layers = static_cast<std::size_t>(std::max(0, num_gdn_layers(cfg)));
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, num_full_layers(cfg)));

    const std::size_t gdn_row =
        2u * gdn_layers * static_cast<std::size_t>(2 * qkv_dim + 2 * v_heads) * sizeof(uint16_t);
    const std::size_t ple_row =
        has_ple ? static_cast<std::size_t>(hc_dim) * sizeof(uint16_t) : std::size_t{0};
    const std::size_t qsa_row =
        full_layers * static_cast<std::size_t>(idx_kv_heads * idx_hd) * sizeof(uint16_t);
    const std::size_t seal_row =
        kv::is_sealed(kv_fmt)
            ? full_layers * 2u * static_cast<std::size_t>(cfg.kv_heads * cfg.head_dim) *
                  sizeof(uint16_t)
            : std::size_t{0};
    const std::size_t logits_row =
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);
    const std::size_t taps_row =
        num_taps > 0 ? static_cast<std::size_t>(num_taps) * static_cast<std::size_t>(hidden) *
                           sizeof(uint16_t)
                     : std::size_t{0};
    return gdn_row + ple_row + qsa_row + seal_row + logits_row + taps_row;
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen4,
        .name = "qwen4",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_qwen4_footprint,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .supports_lora = true,
                .supports_logprobs = true,
                .default_drafter = draft::Kind::mtp,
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
                .max_dflash2_cascade_passes = 2,
                .batch = {.max_slots = 64, .recommended_max_slots = 32,
                          .checkpoint_slots = models::k_max_checkpoint_slots,
                          .max_spec_verify_rows = k_max_step_rows},
            },
        .drafter_for_path = &drafter_for_path,
        .probe_vision = &vision::probe_merger,
    };
    return k_family;
}

}
