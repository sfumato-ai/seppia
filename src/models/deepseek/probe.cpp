#include "models/deepseek/probe.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/json.h"
#include "core/os.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/deepseek/names.h"
#include "models/deepseek/prompt.h"
#include "moe/cache_plan.h"
#include "spec/dflash2/config.h"
#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "weights/bundle.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::models::deepseek {

LayerExpertMeta probe_layer_experts(const weights::checkpoint::Bundle& b,
                                      const LayerTensorMap& tm, const ModelConfig& cfg,
                                      int layer) {
    using S = weights::Storage;
    using F = weights::QuantFormat;
    const int experts = cfg.experts;
    const int inter = cfg.inter_size;
    const int hidden = cfg.hidden;
    SEPPIA_CHECK(experts > 0 && cfg.top_k > 0 && cfg.top_k <= experts && inter > 0 && hidden > 0,
                 "deepseek: invalid expert geometry");
    LayerExpertMeta meta{};
    auto& layout = meta.layout;
    layout.layer = layer;
    layout.experts = experts;
    layout.top_k = cfg.top_k;
    layout.supports_peer_vram = false;
    layout.measure_tier = moe::measure_expert_tier;
    auto& strides = layout.plane_strides;
    const auto projection = [&](int plane, const weights::checkpoint::TensorInfo& src, int rows,
                                int cols, const weights::checkpoint::TensorInfo* scale,
                                const weights::checkpoint::TensorInfo* factor) {
        const auto storage = src.storage;
        const auto packed = storage == S::u8;
        weights::check_tensor(src, {experts, rows, packed ? cols / 2 : cols});
        auto& payload = strides[plane];
        auto& scales = strides[plane + 1];
        auto& factors = strides[plane + 2];
        payload = checked::add(payload, src.bytes / experts);
        if (storage == S::nvfp4_ggml) {
            SEPPIA_CHECK(!scale && (!factor || (weights::is_float_storage(factor->storage) &&
                                                (factor->numel() == 1 ||
                                                 factor->numel() == static_cast<std::size_t>(experts)))),
                         "deepseek: invalid GGUF NVFP4 expert scales");
            payload -= checked::mul(rows, cols / 16);
            scales = checked::add(scales, checked::mul(rows, cols / 16));
            factors = sizeof(float);
            layout.resident_only = true;
            return F::nvfp4;
        }
        if (packed) {
            const int block = factor ? 16 : 32;
            SEPPIA_CHECK(scale && cols % block == 0 &&
                             (factor ? scale->storage == S::fp8_e4m3 || scale->storage == S::u8
                                     : weights::is_e8m0_scale_storage(scale->storage)),
                         "deepseek: invalid packed expert scales");
            weights::check_tensor(*scale, {experts, rows, cols / block});
            layout.resident_only = true;
            if (!factor) {
                payload = checked::add(payload, scale->bytes / experts);
                return F::mxfp4;
            }
            SEPPIA_CHECK(weights::is_float_storage(factor->storage) &&
                             factor->numel() == static_cast<std::size_t>(experts),
                         "deepseek: expected one NVFP4 factor per expert");
            scales = scale->bytes / experts;
            factors = sizeof(float);
            return F::nvfp4;
        }
        SEPPIA_CHECK(!factor, "deepseek: unexpected expert factor for " + src.name);
        if (storage == S::fp8_e4m3 && scale) {
            SEPPIA_CHECK(scale->storage == S::f32 &&
                             (weights::tensor_shape_matches(*scale, {experts, rows}) ||
                              weights::tensor_shape_matches(*scale, {experts, rows, 1})),
                         "deepseek: expected FP8 row scales for " + src.name);
            layout.resident_only = true;
            scales = checked::mul(rows, sizeof(float));
            return F::fp8;
        }
        if (storage == S::fp8_e8m0) {
            SEPPIA_CHECK(scale && weights::is_e8m0_scale_storage(scale->storage) &&
                             rows % 32 == 0 && cols % 32 == 0,
                         "deepseek: invalid MXFP8 expert scales");
            weights::check_tensor(*scale, {experts, rows / 32, cols / 32});
            layout.resident_only = true;
            scales = scale->bytes / experts;
            return F::mxfp8_block32;
        }
        SEPPIA_CHECK(!scale, "deepseek: unexpected expert scale for " + src.name);
        if (storage == S::fp8_e4m3) return F::fp8;
        const auto fmt = weights::storage_to_quant_format(storage);
        SEPPIA_CHECK(fmt.has_value(), "deepseek: unsupported expert storage for " + src.name);
        return *fmt;
    };
    if (!tm.experts_w13_packed.empty()) {
        meta.w13_ti = &b.require(tm.experts_w13_packed);
        meta.w13_scale_ti = b.find(tm.experts_w13_scale);
        meta.w13_factor_ti = b.find(tm.experts_w13_factor);
        meta.w13_fmt = projection(0, *meta.w13_ti, weights::add_matrix_rows(inter, inter), hidden,
                                  meta.w13_scale_ti, meta.w13_factor_ti);
    } else {
        SEPPIA_CHECK(!tm.experts_w1_packed.empty() && !tm.experts_w3_packed.empty(),
                     "deepseek: missing gate or up experts");
        meta.w1_ti = &b.require(tm.experts_w1_packed);
        meta.w3_ti = &b.require(tm.experts_w3_packed);
        SEPPIA_CHECK(meta.w1_ti->storage == meta.w3_ti->storage && tm.experts_w1_scale.empty() &&
                         tm.experts_w3_scale.empty(),
                     "deepseek: incompatible split gate/up expert planes");
        meta.w13_fmt =
            projection(0, *meta.w1_ti, inter, hidden, nullptr, b.find(tm.experts_w1_factor));
        projection(0, *meta.w3_ti, inter, hidden, nullptr, b.find(tm.experts_w3_factor));
    }
    SEPPIA_CHECK(!tm.experts_w2_packed.empty(), "deepseek: missing down experts");
    meta.w2_ti = &b.require(tm.experts_w2_packed);
    meta.w2_scale_ti = b.find(tm.experts_w2_scale);
    meta.w2_factor_ti = b.find(tm.experts_w2_factor);
    meta.w2_fmt = projection(3, *meta.w2_ti, hidden, inter, meta.w2_scale_ti, meta.w2_factor_ti);
    for (const auto stride : strides) {
        layout.expert_slab_bytes = checked::add(layout.expert_slab_bytes, stride);
    }
    const weights::Expert ex{.w13_format = meta.w13_fmt,
                             .w2_format = meta.w2_fmt,
                             .gate_up = weights::GateUpLayout::split};
    const weights::MoeShape shape{.hidden = hidden,
                                  .inter = inter,
                                  .experts = experts,
                                  .top_k = cfg.top_k,
                                  .softcap_act = false};
    const auto rows = seppia::kernels::moe::decode_chunk_limit(ex, shape);
    const auto slots = checked::narrow<int>(checked::mul(rows, cfg.top_k));
    if (slots >= experts) layout.resident_only = true;
    if (!layout.resident_only) layout.fetch_slots = slots;
    return meta;
}

mem::LayerExpertPlan expert_binding(const mem::MemoryPlan& plan,
                                    const mem::LayerExpertFootprint& layer,
                                    std::size_t layer_count) {
    if (!plan.is_feasible && plan.expert_layers.empty() && plan.cards.empty()) {
        return {.layer = layer.layer, .primary_vram_slots = layer.experts};
    }
    SEPPIA_CHECK(plan.is_feasible && plan.expert_layers.size() == layer_count,
                 "deepseek: missing expert placement");
    const auto& lp = plan.expert_layers.at(checked::narrow<std::size_t>(layer.layer));
    SEPPIA_CHECK(lp.layer == layer.layer && lp.peer_device_id == -1 && lp.peer_vram_slots == 0 &&
                     !lp.is_elastic,
                 "deepseek: incompatible expert placement");
    if (lp.primary_vram_slots == layer.experts) {
        SEPPIA_CHECK(!lp.ram_slots && !lp.nvme_slots && !lp.fetch_scratch_slots,
                     "deepseek: unexpected tier for resident experts");
    } else {
        SEPPIA_CHECK(!layer.resident_only && layer.fetch_slots > 0 &&
                         lp.fetch_scratch_slots == layer.fetch_slots &&
                         lp.primary_vram_slots >= 0 &&
                         lp.primary_vram_slots < layer.experts - layer.fetch_slots &&
                         lp.ram_slots >= 0 && lp.ram_slots <= layer.experts &&
                         lp.nvme_slots == layer.experts - lp.ram_slots,
                     "deepseek: incompatible expert tier geometry");
    }
    return lp;
}

spec::Kind sidecar_drafter(const weights::checkpoint::Bundle& bundle) {
    return bundle.contains("mtp.main_proj.weight") && bundle.contains("mtp.0.hc_attn.fn.weight")
               ? spec::Kind::dspark : spec::Kind::none;
}

spec::Kind native_drafter(const weights::checkpoint::Bundle& bundle, const ModelConfig& cfg) {
    return cfg.has_mtp ? sidecar_drafter(bundle) : spec::Kind::none;
}

namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("deepseek_v41") != std::string_view::npos ||
           lower_arch.find("deepseekv41") != std::string_view::npos ||
           lower_arch.find("deepseek41") != std::string_view::npos;
}

ModelConfig family_default_config() noexcept { return default_config(); }

std::vector<int> json_int_array(const nlohmann::json& j, const char* key) {
    std::vector<int> out;
    const auto it = j.find(key);
    if (it == j.end()) return out;
    if (!it->is_array()) {
        throw std::invalid_argument(std::string("deepseek::probe: expected array for ") + key);
    }
    out.reserve(it->size());
    for (const auto& elem : *it) {
        if (!elem.is_number_integer()) {
            throw std::invalid_argument(std::string("deepseek::probe: non-integer in ") + key);
        }
        out.push_back(elem.get<int>());
    }
    return out;
}

void validate_schedule(const Schedule& s, int num_layers) {
    SEPPIA_CHECK(num_layers > 0, "deepseek::Schedule: num_layers must be > 0");
    SEPPIA_CHECK(static_cast<int>(s.compress_ratios.size()) == num_layers,
                 "deepseek::Schedule: compress_ratios length mismatch");
    SEPPIA_CHECK(static_cast<int>(s.kv_source_layer_ids.size()) == num_layers,
                 "deepseek::Schedule: kv_source_layer_ids length mismatch");
    SEPPIA_CHECK(static_cast<int>(s.index_source_layer_ids.size()) == num_layers,
                 "deepseek::Schedule: index_source_layer_ids length mismatch");
    const int page_toks = s.page_tokens();
    SEPPIA_CHECK(page_toks > 0, "deepseek::Schedule: invalid page_tokens");
    for (int l = 0; l < num_layers; ++l) {
        const int r = s.compress_ratios[static_cast<std::size_t>(l)];
        SEPPIA_CHECK(r == 0 || r == 1 || r == 2 || r == 4,
                     "deepseek::Schedule: invalid compress_ratio");
        SEPPIA_CHECK(r == 0 || (page_toks % r) == 0,
                     "deepseek::Schedule: compress_ratio must divide page_tokens");
        const int kv_src = s.kv_source_layer_ids[static_cast<std::size_t>(l)];
        const int idx_src = s.index_source_layer_ids[static_cast<std::size_t>(l)];
        SEPPIA_CHECK(kv_src >= -1 && kv_src <= l, "deepseek::Schedule: invalid kv_source_layer_id");
        SEPPIA_CHECK(idx_src >= -1 && idx_src <= l,
                     "deepseek::Schedule: invalid index_source_layer_id");
    }
    for (int el : s.engram_layer_ids) {
        SEPPIA_CHECK(el >= 0 && el < num_layers, "deepseek::Schedule: invalid engram_layer_id");
    }
}

std::vector<int> expand_source_layer_list(std::span<const int> raw, int num_layers) {
    if (static_cast<int>(raw.size()) == num_layers) {
        return std::vector<int>(raw.begin(), raw.end());
    }
    std::vector<bool> is_src(static_cast<std::size_t>(num_layers), false);
    for (int id : raw) {
        if (id >= 0 && id < num_layers) is_src[static_cast<std::size_t>(id)] = true;
    }
    std::vector<int> out(static_cast<std::size_t>(num_layers), -1);
    int cur = -1;
    for (int l = 0; l < num_layers; ++l) {
        if (is_src[static_cast<std::size_t>(l)]) cur = l;
        out[static_cast<std::size_t>(l)] = cur;
    }
    return out;
}

std::vector<int> read_gguf_i32_arr(const weights::gguf::File& file, std::string_view pfx,
                                   std::string_view suffix) {
    std::vector<int> out;
    const auto arr = gguf_u64_arr(file, pfx, suffix);
    out.reserve(arr.size());
    for (uint64_t v : arr) out.push_back(static_cast<int>(static_cast<int64_t>(v)));
    return out;
}

void parse_schedule_json(const nlohmann::json& root, const nlohmann::json& text, int num_layers,
                         Schedule& s) {
    s = Schedule::default_schedule(num_layers);
    if (text.contains("compress_ratios")) {
        auto cr = json_int_array(text, "compress_ratios");
        if (static_cast<int>(cr.size()) > num_layers) cr.resize(static_cast<std::size_t>(num_layers));
        s.compress_ratios = std::move(cr);
    }
    if (text.contains("kv_source_layer_ids")) {
        const auto raw = json_int_array(text, "kv_source_layer_ids");
        s.kv_source_layer_ids = expand_source_layer_list(raw, num_layers);
    } else if (text.contains("compress_ratios")) {
        s.kv_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);
        int last_src = -1;
        for (int l = 0; l < num_layers; ++l) {
            if (l < static_cast<int>(s.compress_ratios.size()) &&
                s.compress_ratios[static_cast<std::size_t>(l)] > 0) {
                last_src = l;
            }
            s.kv_source_layer_ids[static_cast<std::size_t>(l)] = last_src;
        }
    }
    if (text.contains("index_source_layer_ids")) {
        const auto raw = json_int_array(text, "index_source_layer_ids");
        s.index_source_layer_ids = expand_source_layer_list(raw, num_layers);
    } else if (!text.contains("kv_source_layer_ids") && !text.contains("compress_ratios")) {
    } else {
        s.index_source_layer_ids = s.kv_source_layer_ids;
    }
    if (text.contains("engram_layer_ids")) {
        s.engram_layer_ids = json_int_array(text, "engram_layer_ids");
    }
    s.mtp_layers = json_int(text, "num_nextn_predict_layers", s.mtp_layers);
    s.mtp_experts = json_int(text, "mtp_num_routed_experts",
                             json_int(text, "mtp_experts", s.mtp_experts));
    s.mtp_top_k = json_int(text, "mtp_num_experts_per_tok",
                           json_int(text, "mtp_top_k", s.mtp_top_k));

    const nlohmann::json* vcfg = nullptr;
    if (auto it = root.find("vision_config"); it != root.end() && it->is_object()) vcfg = &(*it);
    else if (auto it2 = text.find("vision_config"); it2 != text.end() && it2->is_object()) {
        vcfg = &(*it2);
    }
    if (vcfg != nullptr) {
        s.vision.hidden_size = json_int(*vcfg, "hidden_size", s.vision.hidden_size);
        s.vision.num_layers = json_int(*vcfg, "num_hidden_layers", s.vision.num_layers);
        s.vision.num_heads = json_int(*vcfg, "num_attention_heads", s.vision.num_heads);
        s.vision.head_dim = s.vision.num_heads > 0 ? (s.vision.hidden_size / s.vision.num_heads)
                                                   : s.vision.head_dim;
        s.vision.intermediate_size =
            json_int(*vcfg, "intermediate_size", s.vision.intermediate_size);
        s.vision.patch_size = json_int(*vcfg, "patch_size", s.vision.patch_size);
        s.vision.merge_size = json_int(*vcfg, "spatial_merge_size", s.vision.merge_size);
        s.vision.rms_norm_eps = json_float(*vcfg, "rms_norm_eps", s.vision.rms_norm_eps);
        s.vision.rope_theta = json_float(*vcfg, "rope_theta", s.vision.rope_theta);
        s.vision.grid.tile_px = vision::area(s.vision.patch_size, s.vision.merge_size);
    }
    validate_schedule(s, num_layers);
}

void parse_schedule_gguf(const weights::gguf::File& file, std::string_view pfx, int num_layers,
                         Schedule& s) {
    s = Schedule::default_schedule(num_layers);
    auto cr = read_gguf_i32_arr(file, pfx, "attention.compress_ratios");
    if (cr.empty()) cr = read_gguf_i32_arr(file, pfx, "compress_ratios");
    if (!cr.empty()) {
        if (static_cast<int>(cr.size()) > num_layers) cr.resize(static_cast<std::size_t>(num_layers));
        s.compress_ratios = std::move(cr);
    }

    auto kv_raw = read_gguf_i32_arr(file, pfx, "attention.kv_source_layers");
    if (kv_raw.empty()) kv_raw = read_gguf_i32_arr(file, pfx, "kv_source_layer_ids");
    if (!kv_raw.empty()) {
        s.kv_source_layer_ids = expand_source_layer_list(kv_raw, num_layers);
    } else if (!s.compress_ratios.empty() &&
               static_cast<int>(s.compress_ratios.size()) == num_layers) {
        s.kv_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);
        int last_src = -1;
        for (int l = 0; l < num_layers; ++l) {
            if (s.compress_ratios[static_cast<std::size_t>(l)] > 0) last_src = l;
            s.kv_source_layer_ids[static_cast<std::size_t>(l)] = last_src;
        }
    }

    auto idx_raw = read_gguf_i32_arr(file, pfx, "attention.indexer.source_layers");
    if (idx_raw.empty()) idx_raw = read_gguf_i32_arr(file, pfx, "attention.index_source_layers");
    if (idx_raw.empty()) idx_raw = read_gguf_i32_arr(file, pfx, "index_source_layer_ids");
    if (!idx_raw.empty()) {
        s.index_source_layer_ids = expand_source_layer_list(idx_raw, num_layers);
    } else if (!kv_raw.empty()) {
        s.index_source_layer_ids = s.kv_source_layer_ids;
    }

    auto eng_raw = read_gguf_i32_arr(file, pfx, "ple.layers");
    if (eng_raw.empty()) eng_raw = read_gguf_i32_arr(file, pfx, "engram.layers");
    if (eng_raw.empty()) eng_raw = read_gguf_i32_arr(file, pfx, "engram.layer_ids");
    if (!eng_raw.empty()) {
        s.engram_layer_ids = std::move(eng_raw);
    }

    const auto dspark_targets = read_gguf_i32_arr(file, pfx, "dspark.target_layers");
    const int default_mtp =
        !dspark_targets.empty() ? static_cast<int>(dspark_targets.size()) : s.mtp_layers;
    s.mtp_layers = gguf_int(file, pfx, "nextn_predict_layers", default_mtp);
    s.mtp_experts = gguf_int(file, pfx, "dspark.expert_count",
                             gguf_int(file, pfx, "mtp.expert_count", s.mtp_experts));
    s.mtp_top_k = gguf_int(file, pfx, "dspark.expert_used_count",
                           gguf_int(file, pfx, "mtp.expert_used_count", s.mtp_top_k));

    s.vision.hidden_size = gguf_int(file, "clip.vision.", "embedding_length", s.vision.hidden_size);
    s.vision.num_layers = gguf_int(file, "clip.vision.", "block_count", s.vision.num_layers);
    s.vision.num_heads = gguf_int(file, "clip.vision.", "attention.head_count", s.vision.num_heads);
    s.vision.head_dim = s.vision.num_heads > 0 ? (s.vision.hidden_size / s.vision.num_heads)
                                               : s.vision.head_dim;
    s.vision.intermediate_size =
        gguf_int(file, "clip.vision.", "feed_forward_length", s.vision.intermediate_size);
    s.vision.patch_size = gguf_int(file, "clip.vision.", "patch_size", s.vision.patch_size);
    s.vision.merge_size = gguf_int(file, "clip.vision.", "spatial_merge_size", s.vision.merge_size);
    s.vision.rms_norm_eps =
        gguf_float(file, "clip.vision.", "attention.layer_norm_epsilon", s.vision.rms_norm_eps);
    s.vision.rope_theta = gguf_float(file, "clip.", "rope.freq_base", s.vision.rope_theta);
    s.vision.grid.tile_px = vision::area(s.vision.patch_size, s.vision.merge_size);
    validate_schedule(s, num_layers);
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;

    cfg.head_dim = json_int(text, "kv_lora_rank", json_int(text, "head_dim", cfg.head_dim));
    cfg.rotary_dim = json_int(text, "qk_rope_head_dim", cfg.rotary_dim);
    cfg.q_lora_rank = json_int(text, "q_lora_rank", cfg.q_lora_rank);
    cfg.o_lora_rank = json_int(text, "o_lora_rank", cfg.o_lora_rank);
    cfg.o_groups = json_int(text, "o_groups", cfg.o_groups);
    cfg.shared_inter_size =
        json_int(text, "shared_expert_intermediate_size",
                 json_int(text, "shared_intermediate_size", cfg.shared_inter_size));
    cfg.hc_count = json_int(text, "hc_count", cfg.hc_count);
    SEPPIA_CHECK(cfg.hc_count == k_hc_count,
                 "deepseek::probe: hc_count must be 4");
    cfg.hc_sinkhorn_iters = json_int(text, "hc_sinkhorn_iters", cfg.hc_sinkhorn_iters);
    cfg.hc_eps = json_float(text, "hc_eps", cfg.hc_eps);
    cfg.routed_scaling_factor =
        json_float(text, "routed_scaling_factor", cfg.routed_scaling_factor);
    cfg.swiglu_limit = json_float(text, "swiglu_limit", cfg.swiglu_limit);
    cfg.num_nextn_predict_layers =
        json_int(text, "num_nextn_predict_layers", cfg.num_nextn_predict_layers);
    cfg.has_mtp = cfg.num_nextn_predict_layers > 0;
    cfg.max_mtp_depth = cfg.has_mtp ? std::max(3, cfg.num_nextn_predict_layers) : 0;
    cfg.indexer_q_heads = json_int(text, "index_n_heads",
                                   json_int(text, "indexer_n_heads", cfg.indexer_q_heads));
    cfg.indexer_head_dim = json_int(text, "index_head_dim",
                                    json_int(text, "indexer_head_dim", cfg.indexer_head_dim));
    cfg.indexer_budget = json_int(text, "index_topk",
                                  json_int(text, "indexer_topk",
                                           json_int(text, "indexer_budget", cfg.indexer_budget)));
    cfg.candidate_block_size =
        json_int(text, "candidate_block_size", cfg.candidate_block_size);
    cfg.candidate_topk_blocks =
        json_int(text, "candidate_topk_blocks", cfg.candidate_topk_blocks);
    cfg.ple_vocab_base = json_int(text, "engram_vocab_base", cfg.ple_vocab_base);

    if (auto it = text.find("rope_scaling"); it != text.end() && it->is_object()) {
        cfg.yarn_factor = json_float(*it, "factor", cfg.yarn_factor);
        cfg.yarn_beta_fast = json_float(*it, "beta_fast", cfg.yarn_beta_fast);
        cfg.yarn_beta_slow = json_float(*it, "beta_slow", cfg.yarn_beta_slow);
        cfg.orig_max_pos =
            json_int(*it, "original_max_position_embeddings", cfg.orig_max_pos);
        auto yarn_get_mscale = [](float scale, float mscale) noexcept {
            return (scale <= 1.0f || mscale <= 0.0f)
                       ? 1.0f
                       : (0.1f * mscale * std::log(scale) + 1.0f);
        };
        if (it->contains("attn_factor")) {
            cfg.yarn_mscale = json_float(*it, "attn_factor", cfg.yarn_mscale);
        } else if (it->contains("mscale")) {
            const float raw_mscale = json_float(*it, "mscale", 0.0f);
            const float num = yarn_get_mscale(cfg.yarn_factor, raw_mscale);
            if (it->contains("mscale_all_dim")) {
                const float raw_all = json_float(*it, "mscale_all_dim", 0.0f);
                const float den = yarn_get_mscale(cfg.yarn_factor, raw_all);
                cfg.yarn_mscale = (den > 0.0f) ? (num / den) : num;
            } else {
                cfg.yarn_mscale = num;
            }
        }
    }
    cfg.yarn_rope_theta = json_float(text, "yarn_rope_theta",
                                     json_float(text, "rope_theta_long", cfg.yarn_rope_theta));
    cfg.rope_theta = json_float(text, "local_rope_theta", cfg.rope_theta);

    cfg.has_vision = (root.contains("vision_config") && root["vision_config"].is_object()) ||
                     (text.contains("vision_config") && text["vision_config"].is_object());
    cfg.kv_heads = 1;
    cfg.rope_kind = RopeKind::interleaved;
    cfg.router_score = RouterScore::softplus_sqrt;
    cfg.vocab_padded = cfg.vocab_size;
    cfg.num_visits = cfg.num_layers;
    cfg.full_visits = cfg.num_layers;
    cfg.sliding_visits = 0;

    Schedule sched{};
    parse_schedule_json(root, text, cfg.num_layers, sched);
    cfg.kv_bytes_per_token_fp8 = sched.kv_bytes_per_token(false);
    cfg.kv_bytes_per_token_fp16 = sched.kv_bytes_per_token(true);
    if (!sched.engram_layer_ids.empty()) {
        cfg.ple_layer_idx = sched.engram_layer_ids[0];
    } else {
        cfg.ple_layer_idx = -1;
    }
}

void parse_gguf(const weights::gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const auto dspark_targets = read_gguf_i32_arr(file, pfx, "dspark.target_layers");
    const int default_nextn =
        !dspark_targets.empty() ? static_cast<int>(dspark_targets.size()) : cfg.num_nextn_predict_layers;
    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", default_nextn);
    cfg.num_nextn_predict_layers = nextn;
    cfg.has_mtp = nextn > 0;
    cfg.max_mtp_depth = cfg.has_mtp ? std::max(3, nextn) : 0;
    cfg.head_dim = gguf_int(file, pfx, "attention.kv_lora_rank",
                            gguf_int(file, pfx, "attention.key_length", cfg.head_dim));
    cfg.rotary_dim = gguf_int(file, pfx, "rope.dimension_count", cfg.rotary_dim);
    cfg.q_lora_rank = gguf_int(file, pfx, "attention.q_lora_rank", cfg.q_lora_rank);
    cfg.o_lora_rank = gguf_int(file, pfx, "attention.output_lora_rank",
                               gguf_int(file, pfx, "attention.o_lora_rank", cfg.o_lora_rank));
    cfg.o_groups = gguf_int(file, pfx, "attention.output_group_count",
                            gguf_int(file, pfx, "attention.o_groups", cfg.o_groups));
    cfg.shared_inter_size =
        gguf_int(file, pfx, "expert_shared_feed_forward_length",
                 gguf_int(file, pfx, "expert_feed_forward_length", cfg.shared_inter_size));
    cfg.hc_count = gguf_int(file, pfx, "hyper_connection.count", cfg.hc_count);
    SEPPIA_CHECK(cfg.hc_count == k_hc_count, "deepseek::probe: hc_count must be 4");
    cfg.hc_sinkhorn_iters = gguf_int(
        file, pfx, "hyper_connection.sinkhorn_iterations",
        gguf_int(file, pfx, "hyper_connection.sinkhorn_iters", cfg.hc_sinkhorn_iters));
    cfg.hc_eps = gguf_float(file, pfx, "hyper_connection.epsilon", cfg.hc_eps);
    cfg.routed_scaling_factor =
        gguf_float(file, pfx, "expert_weights_scale", cfg.routed_scaling_factor);
    cfg.swiglu_limit = gguf_float(file, pfx, "feed_forward_limit", cfg.swiglu_limit);
    if (const weights::gguf::Array* cl = file.kv_array(std::string(pfx) + "swiglu_clamp_exp"); cl != nullptr) {
        if (const auto* vf = std::get_if<std::vector<float>>(&cl->data); vf != nullptr && !vf->empty()) {
            cfg.swiglu_limit = (*vf)[0];
        }
    }
    cfg.indexer_q_heads = gguf_int(file, pfx, "attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_head_dim =
        gguf_int(file, pfx, "attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = gguf_int(file, pfx, "attention.indexer.top_k", cfg.indexer_budget);
    cfg.candidate_block_size =
        gguf_int(file, pfx, "attention.indexer.candidate_block_size",
                 gguf_int(file, pfx, "candidate_block_size", cfg.candidate_block_size));
    cfg.candidate_topk_blocks =
        gguf_int(file, pfx, "attention.indexer.candidate_top_k_blocks",
                 gguf_int(file, pfx, "candidate_topk_blocks", cfg.candidate_topk_blocks));
    cfg.yarn_rope_theta =
        gguf_float(file, pfx, "attention.compress_rope_freq_base",
                   gguf_float(file, pfx, "rope.freq_base_long", cfg.yarn_rope_theta));
    cfg.yarn_factor = gguf_float(file, pfx, "rope.scaling.factor", cfg.yarn_factor);
    cfg.yarn_beta_fast = gguf_float(file, pfx, "rope.scaling.yarn_beta_fast", cfg.yarn_beta_fast);
    cfg.yarn_beta_slow = gguf_float(file, pfx, "rope.scaling.yarn_beta_slow", cfg.yarn_beta_slow);
    cfg.orig_max_pos = gguf_int(file, pfx, "rope.scaling.original_context_length", cfg.orig_max_pos);
    if (const auto af = file.kv_f64(std::string(pfx) + "rope.scaling.attn_factor");
        af.has_value() && *af > 0.0) {
        cfg.yarn_mscale = static_cast<float>(*af);
    } else if (const auto lm = file.kv_f64(std::string(pfx) + "rope.scaling.yarn_log_multiplier");
               lm.has_value() && *lm > 0.0 && cfg.yarn_factor > 1.0f) {
        cfg.yarn_mscale = static_cast<float>(1.0 + (*lm) * std::log(static_cast<double>(cfg.yarn_factor)));
    }
    cfg.ple_ngram_size = gguf_int(file, pfx, "ple.ngram_size", cfg.ple_ngram_size);
    cfg.ple_heads_per_ngram = gguf_int(file, pfx, "ple.heads_per_ngram", cfg.ple_heads_per_ngram);
    const int ple_hdim =
        gguf_int(file, pfx, "embedding_length_per_layer_input", k_engram_head_dim);
    if (cfg.ple_ngram_size >= 2 && cfg.ple_heads_per_ngram > 0 && ple_hdim > 0) {
        cfg.ple_embed_dim = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram * ple_hdim;
    }
    cfg.ple_vocab_base = gguf_int(file, pfx, "engram.vocab_size", cfg.ple_vocab_base);
    cfg.has_vision = file.kv_bool("clip.has_vision_encoder").value_or(false) ||
                     file.kv_i64("clip.vision.block_count").value_or(0) > 0 ||
                     file.find("v.patch_embd.weight") != nullptr;
    cfg.kv_heads = 1;
    cfg.rope_kind = RopeKind::interleaved;
    cfg.router_score = RouterScore::softplus_sqrt;
    cfg.vocab_padded = cfg.vocab_size;
    cfg.num_visits = cfg.num_layers;
    cfg.full_visits = cfg.num_layers;
    cfg.sliding_visits = 0;

    Schedule sched{};
    parse_schedule_gguf(file, pfx, cfg.num_layers, sched);
    cfg.kv_bytes_per_token_fp8 = sched.kv_bytes_per_token(false);
    cfg.kv_bytes_per_token_fp16 = sched.kv_bytes_per_token(true);
    if (!sched.engram_layer_ids.empty()) {
        cfg.ple_layer_idx = sched.engram_layer_ids[0];
    } else {
        cfg.ple_layer_idx = -1;
    }
}

}  // namespace

Schedule Schedule::default_schedule(int num_layers) {
    Schedule s{};
    s.compress_ratios.assign(static_cast<std::size_t>(num_layers), 0);
    s.kv_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);
    s.index_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);

    if (num_layers >= 21) {
        s.compress_ratios[2] = 2;
        s.compress_ratios[8] = 2;
        s.compress_ratios[14] = 2;
        s.compress_ratios[20] = 1;
        int cur_kv = -1;
        int cur_idx = -1;
        for (int l = 0; l < num_layers; ++l) {
            if (s.compress_ratios[static_cast<std::size_t>(l)] > 0) {
                cur_kv = l;
                cur_idx = l;
            } else if (l >= 24 && ((l - 20) % 4 == 0)) {
                cur_idx = l;
            }
            s.kv_source_layer_ids[static_cast<std::size_t>(l)] = cur_kv;
            s.index_source_layer_ids[static_cast<std::size_t>(l)] = cur_idx;
        }
        s.engram_layer_ids = {1, 14};
    } else {
        for (int l = 0; l < num_layers; ++l) {
            if (l == 0) {
                s.compress_ratios[0] = 0;
                s.kv_source_layer_ids[0] = -1;
                s.index_source_layer_ids[0] = -1;
            } else if (l == 1) {
                s.compress_ratios[1] = 2;
                s.kv_source_layer_ids[1] = 1;
                s.index_source_layer_ids[1] = 1;
            } else if (l == num_layers - 1) {
                s.compress_ratios[static_cast<std::size_t>(l)] = 1;
                s.kv_source_layer_ids[static_cast<std::size_t>(l)] = l;
                s.index_source_layer_ids[static_cast<std::size_t>(l)] = l;
            } else {
                s.kv_source_layer_ids[static_cast<std::size_t>(l)] = 1;
                s.index_source_layer_ids[static_cast<std::size_t>(l)] = 1;
            }
        }
        if (num_layers > 1) s.engram_layer_ids = {1};
    }
    return s;
}

Schedule Schedule::from_model_path(const std::filesystem::path& model_path,
                                   const ModelConfig& cfg) {
    if (model_path.empty()) return Schedule::default_schedule(cfg.num_layers);
    const std::filesystem::path resolved = weights::checkpoint::resolve_model_path(model_path);
    Schedule s{};
    if (auto pg = weights::checkpoint::open_gguf_meta(resolved)) {
        const std::string arch(pg->gguf->kv_string("general.architecture").value_or("deepseek41"));
        parse_schedule_gguf(*pg->gguf, arch + ".", cfg.num_layers, s);
        return s;
    }
    if (const auto cfg_text = weights::checkpoint::read_optional_meta_text(resolved, "config.json")) {
        const nlohmann::json root = parse::json_checked<nlohmann::json>(*cfg_text);
        const nlohmann::json& text =
            (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"]
                                                                              : root;
        parse_schedule_json(root, text, cfg.num_layers, s);
        return s;
    }
    return Schedule::default_schedule(cfg.num_layers);
}

int Schedule::kv_source_of(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(kv_source_layer_ids.size())) return -1;
    return kv_source_layer_ids[static_cast<std::size_t>(layer)];
}

int Schedule::index_source_of(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(index_source_layer_ids.size())) return -1;
    return index_source_layer_ids[static_cast<std::size_t>(layer)];
}

int Schedule::compress_ratio_of(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(compress_ratios.size())) return 0;
    return compress_ratios[static_cast<std::size_t>(layer)];
}

bool Schedule::is_kv_source(int layer) const noexcept {
    return compress_ratio_of(layer) > 0 && kv_source_of(layer) == layer;
}

bool Schedule::is_index_source(int layer) const noexcept {
    return layer >= 0 && index_source_of(layer) == layer;
}

bool Schedule::is_engram_layer(int layer) const noexcept {
    return std::find(engram_layer_ids.begin(), engram_layer_ids.end(), layer) !=
           engram_layer_ids.end();
}

int Schedule::kv_source_slot(int layer) const noexcept {
    const int src = kv_source_of(layer);
    if (src < 0) return -1;
    int slot = 0;
    for (int l = 0; l < static_cast<int>(compress_ratios.size()); ++l) {
        if (is_kv_source(l)) {
            if (l == src) return slot;
            ++slot;
        }
    }
    return -1;
}

int Schedule::num_kv_sources() const noexcept {
    int count = 0;
    for (int l = 0; l < static_cast<int>(compress_ratios.size()); ++l) {
        if (is_kv_source(l)) ++count;
    }
    return count;
}

int Schedule::page_tokens() const noexcept {
    int p = 16;
    for (int l = 0; l < static_cast<int>(compress_ratios.size()); ++l) {
        if (!is_kv_source(l)) continue;
        const int r = compress_ratios[static_cast<std::size_t>(l)];
        if (r > 1) p = std::lcm(p, r);
    }
    return p;
}

int Schedule::kv_bytes_per_token(bool fp16) const noexcept {
    const int row_total = fp16 ? (1024 + 256) : (288 + 80);
    int total = 0;
    for (int l = 0; l < static_cast<int>(compress_ratios.size()); ++l) {
        if (!is_kv_source(l)) continue;
        const int r = compress_ratios[static_cast<std::size_t>(l)];
        total += row_total / r;
    }
    return total > 0 ? total : (fp16 ? k_kv_bytes_fp16 : k_kv_bytes_fp8);
}

namespace {

constexpr std::array<std::string_view, 2> k_deepseek_embed_stems = {
    "language_model.model.embed_tokens",
    "pack.embed",
};
constexpr std::array<std::string_view, 1> k_deepseek_head_stems = {
    "pack.lm_head",
};
constexpr std::array<std::string_view, 5> k_deepseek_vision_prefixes = {
    "vision_model.",
    "aligner.",
    "image_start",
    "image_newline",
    "image_end",
};
constexpr std::array<std::string_view, 1> k_deepseek_drafter_prefixes = {
    "dspark.",
};
constexpr std::array<std::string_view, 2> k_deepseek_layer_prefixes = {
    "language_model.model.layers.",
    "pack.layers.",
};
constexpr std::array<std::string_view, 3> k_deepseek_host_table_markers = {
    "engram_embd",
    "engram_table",
    "engram.table",
};

constexpr TensorNamingSchema k_deepseek_schema{
    .embed_stems = k_deepseek_embed_stems,
    .head_stems = k_deepseek_head_stems,
    .vision_prefixes = k_deepseek_vision_prefixes,
    .drafter_prefixes = k_deepseek_drafter_prefixes,
    .layer_prefixes = k_deepseek_layer_prefixes,
    .host_table_markers = k_deepseek_host_table_markers,
    .native_drafter = native_drafter,
    .sidecar_drafter = sidecar_drafter,
};

}  // namespace

WorkingSetEstimate estimate_working_set_bytes(const ModelConfig& cfg, const Schedule& sched,
                                              int chunk_tokens, int probe_ctx_tokens,
                                              bool has_fp8, std::size_t offloaded_vmm_planes,
                                              std::size_t vmm_granularity_bytes) noexcept {
    WorkingSetEstimate out{};
    const std::size_t t = static_cast<std::size_t>(std::max(1, chunk_tokens));
    const std::size_t hc = static_cast<std::size_t>(cfg.hc_count > 0 ? cfg.hc_count : k_hc_count);
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t q_heads = static_cast<std::size_t>(std::max(1, cfg.q_heads));
    const std::size_t head_dim = static_cast<std::size_t>(std::max(1, cfg.head_dim));
    const std::size_t q_lora =
        static_cast<std::size_t>(cfg.q_lora_rank > 0 ? cfg.q_lora_rank : k_q_lora_rank);
    const std::size_t o_lora =
        static_cast<std::size_t>(cfg.o_lora_rank > 0 ? cfg.o_lora_rank : k_o_lora_rank);
    const std::size_t o_groups =
        static_cast<std::size_t>(cfg.o_groups > 0 ? cfg.o_groups : k_o_groups);
    const std::size_t idx_heads =
        static_cast<std::size_t>(cfg.indexer_q_heads > 0 ? cfg.indexer_q_heads : k_indexer_heads);
    const std::size_t idx_hd = static_cast<std::size_t>(
        cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_indexer_head_dim);
    const std::size_t idx_topk =
        static_cast<std::size_t>(cfg.indexer_budget > 0 ? cfg.indexer_budget : k_indexer_topk);
    const std::size_t inter =
        static_cast<std::size_t>(cfg.inter_size > 0 ? cfg.inter_size : k_moe_inter_dim);
    const std::size_t shared_inter = static_cast<std::size_t>(
        cfg.shared_inter_size > 0 ? cfg.shared_inter_size : k_shared_inter_dim);
    const std::size_t top_k = static_cast<std::size_t>(std::max(1, cfg.top_k));
    const std::size_t experts = static_cast<std::size_t>(std::max(1, cfg.experts));

    int min_ratio = 0;
    std::size_t num_kv_src = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (!sched.is_kv_source(l)) continue;
        const int r = std::max(1, sched.compress_ratio_of(l));
        ++num_kv_src;
        min_ratio = (min_ratio == 0) ? r : std::min(min_ratio, r);
    }
    if (min_ratio <= 0) min_ratio = 2;

    const int eff_ctx = probe_ctx_tokens > 0 ? probe_ctx_tokens : k_orig_max_pos;
    const int max_comp = std::max(1, (eff_ctx + min_ratio - 1) / min_ratio);
    const int block_sz =
        cfg.candidate_block_size > 0 ? cfg.candidate_block_size : k_candidate_block_size;

    const std::size_t frame_bytes =
        mem::sat_add(
            mem::sat_add(2u * t * hc * hidden * sizeof(uint16_t),
                          t * (3u * hc + hc * hc) * sizeof(float)),
            mem::sat_add(3u * t * hidden * sizeof(uint16_t),
                          num_kv_src * t * idx_topk * sizeof(int32_t)));

    constexpr std::size_t k_max_score_scratch_bytes = std::size_t{64} << 20;
    const std::size_t raw_score_scratch =
        t * static_cast<std::size_t>(max_comp) * sizeof(float);
    const std::size_t score_scratch = std::min(raw_score_scratch, k_max_score_scratch_bytes);
    const std::size_t w_deq_elem_bytes = has_fp8 ? std::size_t{1} : sizeof(uint16_t);
    const std::size_t attn_tensors =
        t * (q_lora + 2u * q_heads * head_dim + o_groups * o_lora + 4u * head_dim + idx_hd +
             idx_heads * idx_hd) *
            sizeof(uint16_t) +
        t * (idx_heads * sizeof(float) + sizeof(int32_t) + sizeof(int64_t));
    const std::size_t lin_qb_peak =
        q_heads * head_dim * q_lora * w_deq_elem_bytes + q_heads * head_dim * sizeof(float) +
        t * q_lora * sizeof(uint16_t) + seppia::kernels::blas::k_default_workspace_bytes;
    const std::size_t group_in = (q_heads * head_dim) / std::max<std::size_t>(1u, o_groups);
    const std::size_t wo_a_peak =
        t * (group_in + o_lora) * sizeof(uint16_t) + o_lora * group_in * w_deq_elem_bytes +
        o_lora * sizeof(float) + seppia::kernels::blas::k_default_workspace_bytes;
    const std::size_t attn_branch =
        mem::sat_add(attn_tensors, mem::sat_add(score_scratch, std::max(lin_qb_peak, wo_a_peak)));

    const std::size_t side_mlp_peak =
        t * (hidden + 2u * shared_inter) * sizeof(uint16_t) +
        shared_inter * hidden * w_deq_elem_bytes + seppia::kernels::blas::k_default_workspace_bytes;
    const std::size_t moe_peak =
        t * experts * sizeof(float) + t * top_k * (inter + hidden) * sizeof(uint16_t) +
        t * top_k * 24u + experts * 32u + seppia::kernels::blas::k_default_workspace_bytes;
    const std::size_t moe_branch = mem::sat_add(side_mlp_peak, moe_peak);

    out.scratch_bytes = mem::sat_add(frame_bytes, std::max(attn_branch, moe_branch));
    out.mask_bytes =
        t * static_cast<std::size_t>(std::max(1, (max_comp + block_sz - 1) / block_sz));
    const std::size_t engram_row_bytes =
        static_cast<std::size_t>(k_engram_head_dim) * sizeof(uint16_t);
    out.engram_stage_bytes =
        sched.engram_layer_ids.size() * t * static_cast<std::size_t>(k_engram_total_heads) *
        engram_row_bytes;
    out.prefill_io_bytes =
        t * (sizeof(int32_t) + std::size_t{1} + 4u * hidden * sizeof(uint16_t));
    out.q8_workspace_bytes = 2u * seppia::kernels::dense::q8_workspace_bytes();
    out.state_misc_bytes =
        static_cast<std::size_t>(std::max(1, cfg.num_layers)) * 8192u +
        std::size_t{8} * static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float) +
        std::size_t{8} * (hc + 3u) * hidden * sizeof(uint16_t);
    out.expert_vmm_slack_bytes = offloaded_vmm_planes * vmm_granularity_bytes;
    out.total_vram_bytes = mem::sat_add(
        mem::sat_add(out.scratch_bytes, out.mask_bytes),
        mem::sat_add(
            mem::sat_add(out.engram_stage_bytes, out.prefill_io_bytes),
            mem::sat_add(out.q8_workspace_bytes,
                          mem::sat_add(out.state_misc_bytes, out.expert_vmm_slack_bytes))));
    return out;
}

mem::ModelFootprint probe_deepseek_footprint(const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    eff.use_pruned_unembed = false;
    if (eff.config.hidden == 0) eff.config = default_config();
    const ModelConfig& cfg = eff.config;
    auto select = [](DenseTensor& tensor, const FootprintProbeInput&, const weights::checkpoint::Bundle&) {
        return tensor.encoded();
    };
    weights::checkpoint::Bundle bundle;
    const Schedule sched = Schedule::from_model_path(eff.model_path, cfg);
    const auto adapters = [&](const weights::checkpoint::Bundle& source) {
        const auto gm = resolve_global_tensors(source);
        const auto layers = resolve_layers(source, cfg, sched);
        return open_adapters(gm, layers, cfg, sched, eff.loras);
    };
    mem::ModelFootprint fp =
        probe_standard_footprint(eff, k_deepseek_schema, &bundle, select, {}, adapters);
    if (!fp.moe_layers.empty()) {
        SEPPIA_CHECK(fp.moe_layers.size() == checked::narrow<std::size_t>(cfg.num_layers),
                     "deepseek: missing expert layer");
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto& layer = fp.moe_layers[static_cast<std::size_t>(l)];
            SEPPIA_CHECK(layer.layer == l, "deepseek: unexpected expert layer");
            const auto tm = resolve_layer_tensors(bundle, l, sched.is_kv_source(l),
                                                  sched.is_index_source(l), sched.is_engram_layer(l));
            layer = probe_layer_experts(bundle, tm, cfg, l).layout;
        }
    }
    fp.supports_cpu_miss_compute = false;
    fp.supports_nvme_experts = true;
    fp.kv_backing = mem::KvBacking::vmm;
    fp.supports_tier_parking = true;
    fp.supports_embed_host = false;
    fp.aux_pinned_ram_bytes = std::max(fp.aux_pinned_ram_bytes, std::size_t{64} << 20);
    if (cfg.max_position_embeddings > 0) {
        fp.max_position_embeddings = cfg.max_position_embeddings;
    }
    const int eff_prefill_chunk = resolve_prefill_chunk_tokens(eff.profile.prefill_chunk_tokens);
    const int eff_ring_slots = resolve_window_ring_slots(eff_prefill_chunk);
    fp.max_prefill_chunk_tokens = eff_prefill_chunk;
    const int page_toks = sched.page_tokens();
    const std::size_t win_slot_fp8 = math::align_up(
        static_cast<std::size_t>(eff_ring_slots) * 528u, std::size_t{256});
    const std::size_t win_slot_fp16 = math::align_up(
        static_cast<std::size_t>(eff_ring_slots) * 1024u, std::size_t{256});
    const std::size_t ring_fp8 =
        static_cast<std::size_t>(cfg.num_layers) * win_slot_fp8;
    const std::size_t ring_fp16 =
        static_cast<std::size_t>(cfg.num_layers) * win_slot_fp16;
    const std::size_t draft_bak_fp8 =
        static_cast<std::size_t>(cfg.num_layers) * std::size_t{8} * 528u;
    const std::size_t draft_bak_fp16 =
        static_cast<std::size_t>(cfg.num_layers) * std::size_t{8} * 1024u;

    struct RatioGroup {
        int ratio = 0;
        std::size_t copies = 0;
    };
    std::array<RatioGroup, 3> ratio_groups{};
    std::size_t num_ratio_groups = 0;
    int min_ratio = 0;
    int max_ratio = 1;
    int num_kv_sources = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (!sched.is_kv_source(l)) continue;
        const int r = std::max(1, sched.compress_ratio_of(l));
        ++num_kv_sources;
        min_ratio = (min_ratio == 0) ? r : std::min(min_ratio, r);
        max_ratio = std::max(max_ratio, r);
        bool merged = false;
        for (std::size_t g = 0; g < num_ratio_groups; ++g) {
            if (ratio_groups[g].ratio == r) {
                ++ratio_groups[g].copies;
                merged = true;
                break;
            }
        }
        if (!merged) {
            SEPPIA_CHECK(num_ratio_groups < ratio_groups.size(),
                         "deepseek::probe: more than 3 distinct compress_ratios");
            ratio_groups[num_ratio_groups++] = RatioGroup{r, 1u};
        }
    }
    if (min_ratio <= 0) min_ratio = 2;

    const int idx_topk = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_indexer_topk;
    if (num_kv_sources > 0) {
        fp.kv_resident = mem::KvResidentCapability{
            .supported = true,
            .sparse_block_tokens = min_ratio,
            .max_selected_blocks_per_row = idx_topk,
            .min_resident_pages = 1024,
        };
    }

    const int probe_ctx = cfg.max_position_embeddings > 0
                              ? std::min(cfg.max_position_embeddings, k_max_context_tokens)
                              : k_orig_max_pos;

    std::size_t offloaded_vmm_planes = 0;
    for (const auto& layer : fp.moe_layers) {
        if (layer.resident_only) continue;
        for (std::size_t stride : layer.plane_strides) {
            if (stride > 0) ++offloaded_vmm_planes;
        }
    }
    const bool has_fp8 = eff.facts.cc_major > 0 ? eff.facts.has_fp8 : false;
    const bool use_fp8_deq = has_fp8 && !fp.has_gguf_quant_dense;
    const WorkingSetEstimate ws = estimate_working_set_bytes(
        cfg, sched, eff_prefill_chunk, probe_ctx, use_fp8_deq, offloaded_vmm_planes);
    fp.prefill = mem::WorkingSet{ws.total_vram_bytes};
    fp.aliases_prefill_decode_scratch = true;
    const std::size_t nvme_idx_pinned =
        2u * static_cast<std::size_t>(eff_prefill_chunk) *
        static_cast<std::size_t>(std::max(1, cfg.top_k)) * sizeof(int32_t);
    fp.aux_pinned_ram_bytes = std::max(
        fp.aux_pinned_ram_bytes,
        mem::sat_add(std::size_t{64} << 20, mem::sat_add(ws.engram_stage_bytes, nvme_idx_pinned)));
    const std::size_t ckpt_logits_bytes =
        static_cast<std::size_t>(std::max(1, cfg.vocab_size)) * sizeof(float);
    const std::size_t sampler_slot = nn::sampler_per_slot_state_bytes(cfg.vocab_size);
    const std::size_t comp_state_bytes =
        static_cast<std::size_t>(num_kv_sources) *
        (2u * static_cast<std::size_t>(std::max(1, cfg.head_dim)) * sizeof(float) +
         3u * sizeof(int32_t));
    const std::size_t active_comp_extra_bytes =
        static_cast<std::size_t>(num_kv_sources) *
        ((2u + 2u * std::size_t{8}) * static_cast<std::size_t>(std::max(1, cfg.head_dim)) *
             sizeof(float) +
         sizeof(int32_t));
    const std::size_t block_table_slot_bytes =
        static_cast<std::size_t>(math::ceil_div(std::max(1, probe_ctx), page_toks)) *
        sizeof(int32_t);
    constexpr std::size_t k_engram_recent_bytes = 8u * sizeof(int32_t);

    const FamilyFootprintSpec fspec{
        .kv_layout = KvLayoutKind::mla,
        .supported_kv_mask = kv_mask(kv::Format::bf16, kv::Format::fp8),
        .force_default_kv = kv::Format::fp8,
        .prefer_default_kv = false,
        .full_layers = num_kv_sources,
        .family_has_checkpoints = true,
        .family_verify_row_bytes = ckpt_logits_bytes,
        .vmm_grow_chunk_bytes = std::size_t{2} << 20,
    };
    finalize_family_footprint(fp, fspec, eff);

    for (const kv::Format fmt : {kv::Format::bf16, kv::Format::fp8}) {
        const std::size_t i = static_cast<std::size_t>(fmt);
        const bool is_16 = (fmt == kv::Format::bf16);
        fp.kv_fallback[i] = is_16 ? kv::Format::bf16 : kv::Format::fp8;
        const std::size_t comp_row_b = is_16 ? 1024u : 288u;
        const std::size_t idx_row_b = is_16 ? 256u : 80u;
        const std::size_t ring_b = is_16 ? ring_fp16 : ring_fp8;
        const std::size_t draft_bak_b = is_16 ? draft_bak_fp16 : draft_bak_fp8;
        const std::size_t slot_rec_b = ring_b + comp_state_bytes + k_engram_recent_bytes;
        auto& kv_fp = fp.kv_by_format[i];
        kv_fp.page_tokens = page_toks;
        kv_fp.fixed_bytes = 0;
        kv_fp.keys = {};
        kv_fp.values = {};
        kv_fp.auxiliary = {};
        kv_fp.index = {};
        if (num_ratio_groups > 0) {
            kv_fp.keys = {static_cast<std::size_t>(page_toks / ratio_groups[0].ratio) * comp_row_b,
                          ratio_groups[0].copies};
        }
        if (num_ratio_groups > 1) {
            kv_fp.values = {
                static_cast<std::size_t>(page_toks / ratio_groups[1].ratio) * comp_row_b,
                ratio_groups[1].copies};
        }
        if (num_ratio_groups > 2) {
            kv_fp.auxiliary = {
                static_cast<std::size_t>(page_toks / ratio_groups[2].ratio) * comp_row_b,
                ratio_groups[2].copies};
        }
        if (num_kv_sources > 0) {
            kv_fp.index = {static_cast<std::size_t>(page_toks / min_ratio) * idx_row_b,
                           static_cast<std::size_t>(num_kv_sources)};
        } else {
            const std::size_t bpt = static_cast<std::size_t>(sched.kv_bytes_per_token(is_16));
            kv_fp.keys = {bpt * static_cast<std::size_t>(page_toks), 1u};
        }
        kv_fp.bytes_per_checkpoint = slot_rec_b + ckpt_logits_bytes;
        kv_fp.bytes_per_slot_state = slot_rec_b + draft_bak_b + active_comp_extra_bytes +
                                     block_table_slot_bytes + ckpt_logits_bytes + sampler_slot;
    }
    const kv::Format probe_kv_fmt =
        (eff.profile.precision.kv == kv::Format::bf16) ? kv::Format::bf16 : kv::Format::fp8;
    const auto& probe_kv = fp.kv_by_format[static_cast<std::size_t>(probe_kv_fmt)];
    fp.has_slot_checkpoints = probe_kv.has_slot_checkpoints.value_or(true);
    fp.bytes_per_checkpoint = probe_kv.bytes_per_checkpoint;
    fp.bytes_per_slot_state = probe_kv.bytes_per_slot_state;
    fp.bytes_per_verify_row = probe_kv.bytes_per_verify_row;
    const int l2_thresh = l2_select_threshold(cfg);
    const bool has_l2_sparse = num_kv_sources > 0 && (probe_ctx / min_ratio) > l2_thresh;
    fp.warm_graphs = warm_graph_profile({
        .has_drafter = in.has_drafter,
        .has_sparse_attn = has_l2_sparse,
        .staged_ple = !sched.engram_layer_ids.empty(),
        .max_compress_ratio = max_ratio,
    });
    return fp;
}

kv::Format validate_runtime_contract(kv::Format kv_fmt, const weights::edit::Plan& edit_plan) {
    if (kv_fmt != kv::Format::bf16 && kv_fmt != kv::Format::fp8) {
        throw std::invalid_argument("deepseek: unsupported KV format '" +
                                    std::string(kv::name_of(kv_fmt)) +
                                    "' (supported: fp8, bf16)");
    }
    if (edit_plan.is_active()) {
        if (edit_plan.kind == weights::edit::Kind::ablation || edit_plan.kind == weights::edit::Kind::combined) {
            throw std::invalid_argument("deepseek: --ablate is not supported on DeepSeek models");
        }
        for (const weights::edit::Visit& v : edit_plan.attn) {
            if (v.has_ablation()) {
                throw std::invalid_argument(
                    "deepseek: --ablate is not supported on DeepSeek models");
            }
        }
        for (const weights::edit::Visit& v : edit_plan.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument(
                    "deepseek: --ablate is not supported on DeepSeek models");
            }
        }
    }
    return kv_fmt;
}

static vision::Layout probe_vision(const weights::checkpoint::Bundle& bundle,
                                   const FootprintProbeInput& in) {
    if (!vision::find_first(bundle, {"vision_model.patch_embed.proj.weight",
                                     "vision_tower.patch_embed.weight", "v.patch_embd.weight"})) {
        return {};
    }
    if (!vision::has_projection(bundle, {"aligner.fc2.weight", "mm.2.weight"},
                                in.config.hidden, in.config.hidden)) return {};
    const auto schedule = Schedule::from_model_path(in.model_path, in.config);
    return plan_vision_weights(schedule.vision, in.config.hidden).tower.footprint();
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::deepseek,
        .name = "deepseek",
        .matches_arch = &matches_arch,
        .default_config = &family_default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_deepseek_footprint,
        .warm_graph_profile = &warm_graph_profile,
        .caps =
            FamilyCaps{
                .has_runtime = true,
                .supports_lora = true,
                .supports_logprobs = false,
                .default_drafter = spec::Kind::dspark,
                .default_drafter_requires_mtp = true,
                .supported_kv_mask = kv_mask(kv::Format::bf16, kv::Format::fp8),
                .supported_drafter_mask =
                    drafter_mask(spec::Kind::none, spec::Kind::dspark, spec::Kind::dflash2,
                                 spec::Kind::suffix, spec::Kind::hybrid),
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .supports_tier_parking = true,
                .max_verify_nodes = 8,
                .batch = {.max_slots = nn::k_max_active_slots,
                          .recommended_max_slots = 8,
                          .checkpoint_slots = nn::k_max_checkpoint_slots,
                          .max_spec_verify_rows = 0},
            },
        .drafter_for_path = &models::sidecar_drafter_for_path<&sidecar_drafter>,
        .probe_vision = &probe_vision,
    };
    return k_family;
}

}  // namespace seppia::models::deepseek
