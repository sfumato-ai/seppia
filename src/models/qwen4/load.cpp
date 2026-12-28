#include "models/qwen4/adapters.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/probe.h"

#include "mem/admission.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/uploader.h"
#include "cuda/vmm.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "lora/lora.h"
#include "models/common/exl3_host.h"
#include "models/common/loader.h"
#include "models/common/weight_layout.h"
#include "nn/moe.h"
#include "seppia/kv.h"
#include "seppia/vram.h"
#include "weights/repack_moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr double k_mib_bytes = 1048576.0;
constexpr double k_gib_bytes = 1073741824.0;

HcWeights load_hc(models::Loader& ld, weights::DenseFormat target_dense,
                  std::string_view gguf_prefix, std::string_view hf_prefix, int hc_count,
                  int hidden, int hc_lowrank, bool with_inject,
                  std::optional<weights::DenseFormat> force_fmt = std::nullopt,
                  bool allow_fp8_repack = true) {
    const std::optional<weights::DenseFormat> eff_fmt =
        force_fmt.has_value()
            ? force_fmt
            : (target_dense == weights::DenseFormat::mxfp8
                   ? std::optional<weights::DenseFormat>(weights::DenseFormat::fp8)
                   : std::nullopt);
    const DenseLoadConfig hc_cfg{
        .force_fmt = eff_fmt,
        .allow_s8tc = true,
        .allow_fp8_repack = allow_fp8_repack,
    };
    const DenseLoadConfig inj_cfg{
        .force_fmt = weights::DenseFormat::bf16,
        .allow_s8tc = true,
        .allow_fp8_repack = false,
    };
    HcWeights hc{};
    const int hc_dim = hc_count * hidden;
    if (ld.is_gguf()) {
        const std::string p(gguf_prefix);
        hc.norm = ld.load_norm_f32(p + "_norm.weight", static_cast<std::size_t>(hc_dim), false);
        hc.up = ld.load_dense(p + "_up.weight", hc_dim, hc_lowrank, hc_cfg);
        if (with_inject && ld.bundle().contains(p + "_down_inject.weight")) {
            hc.down_inject =
                ld.load_dense(p + "_down_inject.weight", hc_lowrank + hc_count, hc_dim, hc_cfg);
        } else {
            hc.down = ld.load_dense(p + "_down.weight", hc_lowrank, hc_dim, hc_cfg);
            if (with_inject) {
                hc.inject = ld.load_dense(p + "_inject.weight", hc_count, hc_dim, inj_cfg);
            }
        }
    } else {
        const std::string p(hf_prefix);
        hc.norm = ld.load_norm_f32(p + "hc_norm.weight", static_cast<std::size_t>(hc_dim), true);
        const std::string dn_name = p + "input_mix_weight_down.weight";
        const std::string inj_name = p + "block_inject_weight.weight";
        const StackedPart di_parts[2] = {{dn_name, hc_lowrank}, {inj_name, hc_count}};
        if (with_inject && !force_fmt.has_value()) {
            hc.down_inject = ld.load_dense_stacked(di_parts, hc_dim, hc_cfg);
        }
        if (hc.down_inject.data == nullptr) {
            hc.down = ld.load_dense(dn_name, hc_lowrank, hc_dim, hc_cfg);
            if (with_inject) {
                hc.inject = ld.load_dense(inj_name, hc_count, hc_dim, inj_cfg);
            }
        }
        hc.up = ld.load_dense(p + "input_mix_weight_up.weight", hc_dim, hc_lowrank, hc_cfg);
    }
    return hc;
}

gpu::LayerExpertPlan layer_expert_plan_for(const gpu::MemoryPlan& plan, int layer,
                                           int experts) noexcept {
    for (const gpu::LayerExpertPlan& lp : plan.expert_layers) {
        if (lp.layer == layer) return lp;
    }
    return gpu::LayerExpertPlan{.layer = layer, .primary_vram_slots = experts};
}

bool is_layer_host_backed(const gpu::LayerExpertPlan& lp, int experts) noexcept {
    return lp.peer_vram_slots == 0 && (lp.primary_vram_slots < experts || lp.ram_slots > 0);
}

void repack_moe_s8tc_weights(Weights& w, int experts, int inter, int hidden, Stream stream) {
    std::vector<weights::MoeS8tcHostJob> host_jobs;
    host_jobs.reserve(w.layers.size() * 2u);
    for (LayerWeights& lw : w.layers) {
        if (lw.moe.spill_index >= 0) continue;
        models::repack_moe_s8tc_layer(lw.moe.experts, &w.moe_pinned, &host_jobs, experts, inter,
                                      hidden, stream);
    }
    weights::repack_moe_s8tc_host_batch(host_jobs);
    cuda::sync_setup(stream);
}

bool try_build_hybrid_spill(Weights& w, const RuntimeConfig& cfg, const ModelConfig& model,
                            Stream stream) {
    std::vector<PinnedSpillLayerBinding> bindings;
    bindings.reserve(w.layers.size());
    for (std::size_t il = 0; il < w.layers.size(); ++il) {
        bindings.push_back(PinnedSpillLayerBinding{
            .layer_id = static_cast<int>(il),
            .experts = &w.layers[il].moe.experts,
            .spill_index = &w.layers[il].moe.spill_index,
        });
    }
    w.spill_moe = try_create_pinned_hybrid_spill(
        cfg.memory_plan, nn::moe_shape(model, false), w.moe_pinned, bindings, cfg.kv_grow,
        cfg.facts, stream, "qwen4");
    if (!w.spill_moe) return false;
    w.moe_cache.bind_spill(*w.spill_moe);
    return true;
}

void build_caches(Weights& w, const RuntimeConfig& cfg, const ModelConfig& model, Stream stream) {
    const gpu::MemoryPlan& mem_plan = cfg.memory_plan;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const bool hybrid_active = try_build_hybrid_spill(w, cfg, model, stream);
    repack_moe_s8tc_weights(w, experts, moe_inter, model.hidden, stream);
    if (hybrid_active) return;

    std::size_t vram = 0;
    int cached = 0;
    const int decode_m = cfg.enable_spec ? k_max_decode_m : 1;
    const int min_live_floor =
        std::min(std::max(1, experts - 1), std::max(1, decode_m * std::max(1, model.top_k)));
    w.moe_cache.planes.reserve(w.layers.size() * 2);
    w.moe_cache.tables.reserve(w.layers.size());
    for (std::size_t il = 0; il < w.layers.size(); ++il) {
        const gpu::LayerExpertPlan lp =
            layer_expert_plan_for(mem_plan, static_cast<int>(il), experts);
        if (!is_layer_host_backed(lp, experts)) continue;
        if (lp.primary_vram_slots <= 0 && lp.fetch_scratch_slots <= 0) continue;
        const int layer_floor_slots =
            lp.fetch_scratch_slots > 0 ? 0 : std::min(lp.primary_vram_slots, min_live_floor);
        auto& moe = w.layers[il].moe;
        if (moe.experts.w13_format == weights::ExpertFormat::exl3 ||
            moe.experts.w2_format == weights::ExpertFormat::exl3) {
            w.exl3_lru_disabled = true;
            continue;
        }
        const int va_slots =
            (cfg.kv_grow && cuda::vmm_supported() && lp.fetch_scratch_slots == 0)
                ? experts
                : lp.primary_vram_slots;
        const auto b = w.moe_cache.add_layer(static_cast<int>(il), experts, va_slots,
                                             lp.fetch_scratch_slots, layer_floor_slots, cfg.kv_grow,
                                             moe.experts, moe.cache, w.moe_pinned, w.heap, stream);
        if (b == 0) {
            perf::state().note("moe_cache", "unsupported expert layout: layer stays zero-copy");
            continue;
        }
        vram += b;
        ++cached;
    }
    cuda::sync_setup(stream);
    if (cached == 0) return;
    char msg[224];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: moe-cache %d/%d slots x %d layers (%.2f GiB VRAM), %.2f GiB pinned host",
                  w.moe_cache.live_slots, experts, cached, static_cast<double>(vram) / k_gib_bytes,
                  static_cast<double>(cuda::PinnedHost::total_pinned_bytes()) / k_gib_bytes);
    log::info(msg);
}

std::unique_ptr<Weights> load_checkpoint_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                                 Stream stream) {
    std::vector<std::filesystem::path> extra = cfg.extra_weights;
    const bool has_ple_override = cfg.ple_path.has_value() && !cfg.ple_path->empty();
    if (has_ple_override) extra.push_back(*cfg.ple_path);
    checkpoint::Bundle bundle(cfg.model_path, extra,
                              checkpoint::BundleOptions{.allow_override = has_ple_override});
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen4 load: Pack v3 SHA-256 verification failed");
    }
    cuda::Uploader uploader;
    auto w = std::make_unique<Weights>();

    std::unique_ptr<lora::Stack> lora_stack;
    if (!cfg.loras.empty()) {
        lora_stack = std::make_unique<lora::Stack>(
            open_adapters(bundle, model, cfg.loras, cfg.policy.is_embed_host));
    }

    const auto dense_fmt = model::resolve_online_format(cfg.profile.precision.dense, cfg.facts);
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    const bool allow_nvfp4_lt =
        cfg.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm();
    models::Loader ld(bundle, uploader, w->heap, stream, dense_fmt, dense_fp8_repack,
                      allow_nvfp4_lt, lora_stack.get(), cfg.profile.precision.exl3_dense, true);

    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int gdn_k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int gdn_conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k;
    const int gdn_key_dim = gdn_k_heads * gdn_hd;
    const int gdn_val_dim = gdn_v_heads * gdn_hd;
    const int gdn_qkv_dim = 2 * gdn_key_dim + gdn_val_dim;
    const int idx_q_heads = model.indexer_q_heads > 0 ? model.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model.indexer_kv_heads > 0 ? model.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int full_iv = model.full_attn_interval > 0 ? model.full_attn_interval : k_full_interval;
    const int ple_embed_dim = model.ple_embed_dim > 0 ? model.ple_embed_dim : k_ple_embed_dim;
    const int ple_conv_k = model.ple_conv_k > 0 ? model.ple_conv_k : k_ple_conv_k;

    const std::string embed_name =
        ld.is_gguf() ? std::string("token_embd.weight") : (ld.hf_prefix() + "embed_tokens.weight");
    const auto head_name = model::output_weight_name(
        ld.is_gguf(), ld.hf_prefix(), embed_name,
        [&](std::string_view name) { return has_hf_linear(bundle, name); });

    if (cfg.policy.is_embed_host) {
        model::upload_host_embedding(*w, bundle, embed_name, vocab, hidden,
                                     [&](const checkpoint::TensorInfo& t, void* dst) {
                                         uploader.read_host(dst, t.mapped, t.file_offset, t.bytes,
                                                            t.data);
                                     });
    } else {
        w->embed = ld.load_dense(embed_name, vocab, hidden,
                                 DenseLoadConfig{
                                     .force_fmt = weights::DenseFormat::bf16,
                                     .allow_s8tc = false,
                                     .allow_fp8_repack = false,
                                     .allow_nvfp4_swizzle = false,
                                 });
        w->embed_on_host = false;
    }

    const bool is_exl3_ckpt =
        !ld.is_gguf() &&
        (model::has_exl3_module(bundle, lora::strip_weight_suffix(head_name)) ||
         model::has_exl3_module(bundle, ld.hf_prefix() + "layers.0.mlp.experts.0.gate_proj"));
    const std::optional<weights::DenseFormat> hc_head_fmt =
        is_exl3_ckpt ? std::optional<weights::DenseFormat>(weights::DenseFormat::bf16)
                     : std::nullopt;
    w->hc_head = load_hc(ld, dense_fmt, "output_hc", ld.hf_prefix() + "hyper_connection_mixer.",
                         hc_count, hidden, hc_lowrank, false, hc_head_fmt, false);

    const bool allow_head_s8tc =
        ld.is_gguf() && bundle.contains(head_name) &&
        bundle.require(head_name).storage == weights::Storage::q6_k;
    const auto head_fmt = model::resolve_head_format(cfg.policy.head, cfg.facts);
    w->lm_head = ld.load_dense(head_name, vocab, hidden,
                               DenseLoadConfig{
                                   .force_fmt = head_fmt,
                                   .allow_s8tc = allow_head_s8tc,
                                   .allow_fp8_repack = false,
                                   .allow_nvfp4_swizzle = false,
                                   .allow_exl3_transcode = false,
                               });
    if (w->lm_head.format == weights::DenseFormat::nvfp4) {
        w->lm_head.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
    }

    w->layers.resize(static_cast<std::size_t>(model.num_layers));
    w->resolved_policy.wproj.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.wo.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.w13_expert.resize(static_cast<std::size_t>(model.num_layers),
                                         weights::ExpertFormat::bf16);
    w->resolved_policy.w2_expert.resize(static_cast<std::size_t>(model.num_layers),
                                        weights::ExpertFormat::bf16);
    w->resolved_policy.head = w->lm_head.format;
    w->resolved_policy.embed = w->embed.format;
    w->resolved_policy.is_embed_host = cfg.policy.is_embed_host;
    w->resolved_policy.dense_fp8_repack = dense_fp8_repack;

    int host_backed_layers = 0;
    for (int il = 0; il < model.num_layers; ++il) {
        if (is_layer_host_backed(layer_expert_plan_for(cfg.memory_plan, il, experts), experts)) {
            ++host_backed_layers;
        }
    }
    w->moe_host_layers = host_backed_layers;
    w->moe_host_bytes = cfg.memory_plan.expert_ram_bytes;
    if (host_backed_layers > 0) {
        w->moe_pinned.reserve(static_cast<std::size_t>(host_backed_layers) * 6);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "qwen4: moe-host %d/%d layers backed in pinned host RAM",
                      host_backed_layers, model.num_layers);
        log::info(msg);
    }

    const DenseLoadConfig bf16_cfg{.force_fmt = weights::DenseFormat::bf16};
    int exl3_moe_layers = 0;
    log::progress("load", "done=0 total=" + std::to_string(model.num_layers) + " label=weights");
    for (int il = 0; il < model.num_layers; ++il) {
        LayerWeights& lw = w->layers[static_cast<std::size_t>(il)];
        lw.idx = il;
        lw.full_attn = is_full_attn(il, full_iv);
        lw.has_ple = (il == model.ple_layer_idx);

        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = ld.hf_prefix() + "layers." + std::to_string(il) + ".";

        lw.hc_attn = load_hc(ld, dense_fmt, gp + "hc_attn", hp + "attn_hyper_connection.", hc_count,
                             hidden, hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, dense_fmt, gp + "hc_ffn", hp + "mlp_hyper_connection.", hc_count,
                            hidden, hc_lowrank, true);

        if (lw.full_attn) {
            if (ld.is_gguf()) {
                if (bundle.contains(gp + "attn_qkv.weight")) {
                    const int total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
                    lw.qsa.qkv = ld.load_dense(gp + "attn_qkv.weight", total_qkv, hidden);
                } else {
                    const std::string qn = gp + "attn_q.weight";
                    const std::string kn = gp + "attn_k.weight";
                    const std::string vn = gp + "attn_v.weight";
                    lw.qsa.qkv = ld.load_dense_stacked(
                        {{qn, q_heads * head_dim * 2}, {kn, kv_heads * head_dim},
                         {vn, kv_heads * head_dim}},
                        hidden);
                    if (lw.qsa.qkv.data == nullptr) {
                        lw.qsa.q = ld.load_dense(qn, q_heads * head_dim * 2, hidden);
                        lw.qsa.k = ld.load_dense(kn, kv_heads * head_dim, hidden);
                        lw.qsa.v = ld.load_dense(vn, kv_heads * head_dim, hidden);
                    }
                }
                lw.qsa.o = ld.load_dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
                lw.qsa.q_norm = ld.load_norm_f32(gp + "attn_q_norm.weight", head_dim, false);
                lw.qsa.k_norm = ld.load_norm_f32(gp + "attn_k_norm.weight", head_dim, false);
                lw.qsa.idx_q = ld.load_dense(gp + "indexer.q_proj.weight", idx_q_heads * idx_hd,
                                             hidden, bf16_cfg);
                lw.qsa.idx_k = ld.load_dense(gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd,
                                             hidden, bf16_cfg);
                lw.qsa.idx_q_norm = ld.load_norm_f32(gp + "indexer.q_norm.weight", idx_hd, false);
                lw.qsa.idx_k_norm = ld.load_norm_f32(gp + "indexer.k_norm.weight", idx_hd, false);
            } else {
                const std::string ap = hp + "self_attn.";
                const int q_rows = q_heads * head_dim * 2;
                const int kv_rows = kv_heads * head_dim;
                const std::string qn = ap + "q_proj.weight";
                const std::string kn = ap + "k_proj.weight";
                const std::string vn = ap + "v_proj.weight";
                const StackedPart qkv_parts[3] = {{qn, q_rows}, {kn, kv_rows}, {vn, kv_rows}};
                lw.qsa.qkv = ld.load_dense_stacked(qkv_parts, hidden);
                if (lw.qsa.qkv.data == nullptr) {
                    lw.qsa.q = ld.load_dense(qn, q_rows, hidden);
                    lw.qsa.k = ld.load_dense(kn, kv_rows, hidden);
                    lw.qsa.v = ld.load_dense(vn, kv_rows, hidden);
                }
                lw.qsa.o = ld.load_dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
                lw.qsa.q_norm = ld.load_norm_f32(ap + "q_norm.weight", head_dim, true);
                lw.qsa.k_norm = ld.load_norm_f32(ap + "k_norm.weight", head_dim, true);
                lw.qsa.idx_qk = ld.load_dense(ap + "indexer.index_qk_proj.weight",
                                              (idx_q_heads + idx_kv_heads) * idx_hd, hidden,
                                              bf16_cfg);
                lw.qsa.idx_q_norm =
                    ld.load_norm_f32(ap + "indexer.q_layernorm.weight", idx_hd, true);
                lw.qsa.idx_k_norm =
                    ld.load_norm_f32(ap + "indexer.k_layernorm.weight", idx_hd, true);
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.qsa.qkv.data ? lw.qsa.qkv.format : lw.qsa.q.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.qsa.o.format;
        } else {
            if (ld.is_gguf()) {
                const bool has_qkv_gate = bundle.contains(gp + "attn_qkv_gate.weight");
                const bool has_ba = bundle.contains(gp + "ssm_beta_alpha.weight");
                const bool ba_slice_aligned =
                    ((gdn_qkv_dim + gdn_val_dim) % 16) == 0 && ((2 * gdn_v_heads) % 16) == 0;
                if (has_qkv_gate && has_ba && ba_slice_aligned) {
                    const std::string qkvg_n = gp + "attn_qkv_gate.weight";
                    const std::string ba_n = gp + "ssm_beta_alpha.weight";
                    lw.gdn.qkv_z = ld.load_dense_stacked(
                        {{qkvg_n, gdn_qkv_dim + gdn_val_dim}, {ba_n, 2 * gdn_v_heads}}, hidden,
                        DenseLoadConfig{.allow_s8tc = false});
                    if (lw.gdn.qkv_z.data != nullptr) {
                        const auto qkvz_slice =
                            weights::slice_rows(lw.gdn.qkv_z, 0, gdn_qkv_dim + gdn_val_dim);
                        const auto ba_slice = weights::slice_rows(
                            lw.gdn.qkv_z, gdn_qkv_dim + gdn_val_dim, 2 * gdn_v_heads);
                        SEPPIA_CHECK(qkvz_slice.has_value() && ba_slice.has_value(),
                                     "qwen4 load: failed to slice stacked gdn.qkv_z_ba");
                        lw.gdn.ba = *ba_slice;
                        lw.gdn.qkv_z_has_ba = true;
                    }
                }
                if (!lw.gdn.qkv_z_has_ba) {
                    if (has_qkv_gate) {
                        lw.gdn.qkv_z = ld.load_dense(gp + "attn_qkv_gate.weight",
                                                     gdn_qkv_dim + gdn_val_dim, hidden);
                    } else {
                        lw.gdn.qkv = ld.load_dense(gp + "attn_qkv.weight", gdn_qkv_dim, hidden);
                        lw.gdn.z = ld.load_dense(gp + "attn_gate.weight", gdn_val_dim, hidden);
                    }
                    if (has_ba) {
                        lw.gdn.ba = ld.load_dense(gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads,
                                                  hidden, bf16_cfg);
                    } else {
                        lw.gdn.b =
                            ld.load_dense(gp + "ssm_beta.weight", gdn_v_heads, hidden, bf16_cfg);
                        lw.gdn.a =
                            ld.load_dense(gp + "ssm_alpha.weight", gdn_v_heads, hidden, bf16_cfg);
                    }
                }
                lw.gdn.conv_w = ld.load_norm_f32(
                    gp + "ssm_conv1d.weight", static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k,
                    false);
                lw.gdn.a_log = ld.load_norm_f32(gp + "ssm_a", gdn_v_heads, false);
                lw.gdn.dt_bias = ld.load_norm_f32(gp + "ssm_dt.bias", gdn_v_heads, false);
                lw.gdn.norm_w = ld.load_norm_f32(gp + "ssm_norm.weight", gdn_hd, false);
                lw.gdn.out = ld.load_dense(gp + "ssm_out.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = true;
                lw.gdn.head_map = kernels::gdn::HeadMap::tiled;
            } else {
                const std::string lp = hp + "linear_attn.";
                const std::string qkv_n = lp + "in_proj_qkv.weight";
                const std::string z_n = lp + "in_proj_z.weight";
                const std::string b_n = lp + "in_proj_b.weight";
                const std::string a_n = lp + "in_proj_a.weight";
                const StackedPart all4[4] = {
                    {qkv_n, gdn_qkv_dim}, {z_n, gdn_val_dim}, {b_n, gdn_v_heads}, {a_n, gdn_v_heads}};
                const StackedPart qkvz2[2] = {{qkv_n, gdn_qkv_dim}, {z_n, gdn_val_dim}};
                const StackedPart ba2[2] = {{b_n, gdn_v_heads}, {a_n, gdn_v_heads}};
                if (ld.can_stack_float(all4)) {
                    lw.gdn.qkv_z = ld.load_dense_stacked(all4, hidden);
                    const auto qkvz_slice =
                        weights::slice_rows(lw.gdn.qkv_z, 0, gdn_qkv_dim + gdn_val_dim);
                    const auto ba_slice = weights::slice_rows(
                        lw.gdn.qkv_z, gdn_qkv_dim + gdn_val_dim, 2 * gdn_v_heads);
                    SEPPIA_CHECK(qkvz_slice.has_value() && ba_slice.has_value(),
                                 "qwen4 load: failed to slice stacked gdn.ba");
                    lw.gdn.ba = *ba_slice;
                    lw.gdn.qkv_z_has_ba = true;
                } else {
                    lw.gdn.qkv_z = ld.load_dense_stacked(qkvz2, hidden);
                    if (lw.gdn.qkv_z.data == nullptr) {
                        lw.gdn.qkv = ld.load_dense(qkv_n, gdn_qkv_dim, hidden);
                        lw.gdn.z = ld.load_dense(z_n, gdn_val_dim, hidden);
                    }
                }
                if (!lw.gdn.qkv_z_has_ba) {
                    if (ld.can_stack_float(ba2)) {
                        lw.gdn.ba = ld.load_dense_stacked(ba2, hidden, bf16_cfg);
                    } else {
                        lw.gdn.b = ld.load_dense(b_n, gdn_v_heads, hidden, bf16_cfg);
                        lw.gdn.a = ld.load_dense(a_n, gdn_v_heads, hidden, bf16_cfg);
                    }
                }
                lw.gdn.conv_w = ld.load_norm_f32(
                    lp + "conv1d.weight", static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k, false);
                lw.gdn.a_log = ld.load_norm_f32(lp + "A_log", gdn_v_heads, false);
                lw.gdn.dt_bias = ld.load_norm_f32(lp + "dt_bias", gdn_v_heads, false);
                lw.gdn.norm_w = ld.load_norm_f32(lp + "norm.weight", gdn_hd, false);
                lw.gdn.out = ld.load_dense(lp + "out_proj.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = false;
                lw.gdn.head_map = kernels::gdn::HeadMap::grouped;
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.gdn.qkv_z.data ? lw.gdn.qkv_z.format : lw.gdn.qkv.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.gdn.out.format;
        }

        if (lw.has_ple) {
            if (ld.is_gguf()) {
                if (bundle.contains(gp + "ple_key.weight")) {
                    lw.ple.key =
                        ld.load_dense(gp + "ple_key.weight", hc_dim, ple_embed_dim, bf16_cfg);
                    lw.ple.value =
                        ld.load_dense(gp + "ple_value.weight", hidden, ple_embed_dim, bf16_cfg);
                    lw.ple.norm_key = ld.load_norm_f32(gp + "ple_norm_key.weight", hc_dim, false);
                    lw.ple.norm_query =
                        ld.load_norm_f32(gp + "ple_norm_query.weight", hc_dim, false);
                    lw.ple.norm_conv = ld.load_norm_f32(gp + "ple_norm_conv.weight", hc_dim, false);
                    lw.ple.conv_w = ld.load_norm_f32(
                        gp + "ple_conv1d.weight", static_cast<std::size_t>(hc_dim) * ple_conv_k,
                        false);
                }
            } else {
                const std::string pp = hp + "ple.";
                if (has_hf_linear(bundle, pp + "key_proj.weight")) {
                    lw.ple.key =
                        ld.load_dense(pp + "key_proj.weight", hc_dim, ple_embed_dim, bf16_cfg);
                    lw.ple.value =
                        ld.load_dense(pp + "value_proj.weight", hidden, ple_embed_dim, bf16_cfg);
                    lw.ple.norm_key = ld.load_norm_f32(pp + "norm_key.weight", hc_dim, true);
                    lw.ple.norm_query = ld.load_norm_f32(pp + "norm_query.weight", hc_dim, true);
                    lw.ple.norm_conv = ld.load_norm_f32(pp + "norm_conv.weight", hc_dim, true);
                    lw.ple.conv_w = ld.load_norm_f32(
                        pp + "conv1d.weight", static_cast<std::size_t>(hc_dim) * ple_conv_k, false);
                }
            }
        }

        const gpu::LayerExpertPlan layer_plan =
            layer_expert_plan_for(cfg.memory_plan, il, experts);
        std::vector<cuda::PinnedHost>* host_pool =
            is_layer_host_backed(layer_plan, experts) ? &w->moe_pinned : nullptr;
        const MoeLoadSpec moe_spec{
            .layer = il,
            .num_experts = experts,
            .inter = moe_inter,
            .hidden = hidden,
            .moe_pinned = host_pool,
        };
        if (ld.is_gguf()) {
            lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
                ld.load_bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden));
            lw.moe.experts = ld.load_moe_experts(moe_spec);
            lw.moe.shared_gate = ld.load_dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
            lw.moe.shared_up = ld.load_dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
            lw.moe.shared_down = ld.load_dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp =
                ld.load_dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, bf16_cfg);
        } else {
            const std::string mp = hp + "mlp.";
            lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
                ld.load_bf16_matrix(mp + "gate.weight", experts, hidden));
            lw.moe.experts = ld.load_moe_experts(moe_spec);
            const DenseLoadConfig shared_cfg{.allow_nvfp4_swizzle = false};
            auto load_shared_proj = [&](const std::string& name, int rows, int cols) {
                weights::Dense proj = ld.load_dense(name, rows, cols, shared_cfg);
                if (proj.format == weights::DenseFormat::nvfp4) {
                    proj.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
                }
                return proj;
            };
            lw.moe.shared_gate =
                load_shared_proj(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
            lw.moe.shared_up =
                load_shared_proj(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
            lw.moe.shared_down =
                load_shared_proj(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp =
                ld.load_dense(mp + "shared_expert_gate.weight", 1, hidden, bf16_cfg);
        }
        if (lw.moe.experts.w13_format == weights::ExpertFormat::exl3 ||
            lw.moe.experts.w2_format == weights::ExpertFormat::exl3) {
            ++exl3_moe_layers;
        }
        lw.moe.expert_lora = ld.load_experts_lora(il, moe_inter, hidden);
        w->resolved_policy.w13_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w13_format;
        w->resolved_policy.w2_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w2_format;
        if (exl3_moe_layers > 0 && ((il + 1) % 8) == 0) ld.flush();
        log::progress("load", "done=" + std::to_string(il + 1) + " total=" +
                                  std::to_string(model.num_layers) + " label=weights");
    }

    ld.flush();
    uploader.drain();
    cuda::sync_setup(stream);
    SEPPIA_CHECK(ld.read_exl3_bad_count() == 0u,
                 "qwen4 load: nonfinite or FP16-overflow weight during q8_0 quantization");
    if (lora_stack) {
        lora::verify_all_applied(*lora_stack, lora::Apply::fold, ld.lora_applied_targets(),
                                 "qwen4 load");
        char msg[256];
        std::snprintf(msg, sizeof(msg), "qwen4: folded LoRA into %d dense tensor(s) (%.3f GiB)",
                      ld.lora_tensors(), static_cast<double>(ld.lora_bytes()) / k_gib_bytes);
        log::info(msg);
    }
    ld.release_scratch();
    build_caches(*w, cfg, model, stream);
    w->heap.trim();

    if (model.ple_layer_idx >= 0) {
        const PleParams ple_params = PleParams::from_bundle(model, bundle);
        w->has_ple_table = w->ple_table.load_from_bundle(ple_params, bundle, false);
    }

    w->has_mtp_tensors = native_drafter(bundle, model) == draft::Kind::mtp;
    if (!ld.is_gguf() && !w->has_mtp_tensors && exl3_moe_layers > 0) {
        for (const auto& tensor : bundle.tensors()) {
            const auto& name = tensor.name;
            if ((name.starts_with("mtp.") || name.starts_with("model.mtp.")) &&
                name.ends_with(".trellis")) {
                w->exl3_mtp_disabled = true;
                break;
            }
        }
    }

    std::uint64_t seed = math::fnv1a64(&model, sizeof(model));
    if (is_exl3_ckpt) {
        seed = math::hash_combine(seed, static_cast<std::uint64_t>(cfg.profile.precision.exl3_dense));
        seed = math::hash_combine(seed, static_cast<std::uint64_t>(w->hc_head.down.format));
        seed = math::hash_combine(seed, static_cast<std::uint64_t>(w->hc_head.up.format));
    }
    w->hash = models::compute_model_hash(bundle, w->resolved_policy, cfg.loras, extra, seed,
                                         has_ple_override);
    return w;
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream) {
    std::unique_ptr<Weights> w = load_checkpoint_weights(cfg, model, stream);

    if (model.ple_layer_idx >= 0) {
        if (!w->has_ple_table) {
            SEPPIA_CHECK(cfg.ple_io == PleIoPreference::auto_pick && !cfg.ple_path,
                         "qwen4: requested PLE table is missing");
            log::warn("qwen4: PLE n-gram table not found in checkpoint; "
                      "running with PLE disabled (pass --ple-path to load external table)");
        } else {
            os::trim_working_set();
            os::trim_heap();
            const auto& plan = cfg.memory_plan;
            const auto io = plan.resolved_ple_io == PleIoPreference::auto_pick
                                ? cfg.ple_io
                                : plan.resolved_ple_io;
            const auto ple_bytes = w->ple_table.total_bytes();
            if (io == PleIoPreference::ram) {
                SEPPIA_CHECK(can_map_ple(w->ple_table.storage(), w->ple_table.params().head_dim),
                             "qwen4: requested PLE RAM mapping is unsupported");
                std::string pin_err;
                auto uva = HostTableUvaSlices::try_create(
                    w->ple_table.host_table(), k_default_uva_slice_bytes,
                    os::host_pin_headroom_bytes(), &pin_err);
                if (!uva) {
                    const std::string msg = "qwen4: cannot pin PLE table: " + pin_err;
                    throw admission::Exhausted({admission::ResourceKind::pin}, msg.c_str(), {},
                                               ple_bytes);
                }
                w->ple_uva = std::move(*uva);

                const PleParams& pp = w->ple_table.params();
                kernels_q4::PleDeviceParams dp{};
                for (int i = 0; i < k_max_ple_ngram; ++i) {
                    dp.multipliers[i] = pp.multipliers[static_cast<std::size_t>(i)];
                }
                for (int h = 0; h < k_max_ple_heads; ++h) {
                    dp.head_vocab_sizes[h] = pp.head_vocab_sizes[static_cast<std::size_t>(h)];
                    dp.head_offsets[h] = pp.head_offsets[static_cast<std::size_t>(h)];
                }
                dp.total_rows = w->ple_table.total_rows();
                dp.ngram_size = pp.ngram_size;
                dp.heads_per_ngram = pp.heads_per_ngram;
                dp.n_heads = pp.n_heads;
                dp.head_dim = pp.head_dim;
                dp.eos_token_id = pp.eos_token_id;
                dp.fallback_token_id =
                    pp.image_token_id != 0 ? pp.image_token_id : pp.eos_token_id;
                dp.fp8_scale = w->ple_table.fp8_scale();
                w->ple_dev_params = dp;

                char msg[192];
                std::snprintf(
                    msg, sizeof(msg),
                    "qwen4: PLE io=ram (UVA pinned %.2f GiB in %zu slice(s), zero-copy GPU gather)",
                    static_cast<double>(ple_bytes) / k_gib_bytes, w->ple_uva.slice_count());
                log::info(msg);
            } else {
                const std::size_t ple_headroom_bytes = host_table_ram_headroom_bytes(
                    os::HostMemInfo{.total_bytes = os::ram_total_bytes()});
                const std::size_t avail_ram_above_headroom =
                    cuda::available_ram_above_floor(ple_headroom_bytes);
                const std::size_t avail_ram_bytes = cuda::available_ram_above_floor(0);
                const bool use_direct =
                    io == PleIoPreference::direct ||
                    (io == PleIoPreference::auto_pick &&
                     select_ple_host_io_mode(ple_bytes, avail_ram_above_headroom) ==
                         PleIoMode::direct);
                if (use_direct) {
                    const auto cache_bytes =
                        plan.resolved_ple_io == PleIoPreference::direct
                            ? plan.ple_host_ram_bytes
                            : select_ple_cache_bytes(ple_bytes, cfg.ple_cache_bytes,
                                                     avail_ram_bytes);
                    const bool unbuffered = w->ple_table.enable_direct_io(cache_bytes);
                    perf::state().note(
                        "ple_direct_io",
                        io == PleIoPreference::direct
                            ? "qwen4: streaming PLE table via direct SSD reads (--ple-io direct)"
                            : "qwen4: host RAM tight; streaming PLE table via direct SSD reads");
                    const char* io_desc = unbuffered ? "unbuffered SSD" : "O_DIRECT unavailable";
                    char msg[224];
                    if (w->ple_table.has_ram_cache()) {
                        std::snprintf(
                            msg, sizeof(msg),
                            "qwen4: PLE io=direct (%.2f GiB %s, %.0f MiB RAM cache, %zu slots)",
                            static_cast<double>(ple_bytes) / k_gib_bytes, io_desc,
                            static_cast<double>(w->ple_table.ram_cache_bytes()) / k_mib_bytes,
                            w->ple_table.ram_cache_slots());
                    } else {
                        std::snprintf(msg, sizeof(msg),
                                      "qwen4: PLE io=direct (%.2f GiB %s, 0 B host RAM)",
                                      static_cast<double>(ple_bytes) / k_gib_bytes, io_desc);
                    }
                    log::info(msg);
                } else {
                    const PleIoPreference effective_requested =
                        plan.selected.preference.downgraded_host_table_mmap
                            ? PleIoPreference::auto_pick
                            : io;
                    if (should_note_ple_mmap_fallback(effective_requested, PleIoPreference::mmap,
                                                      cfg.facts)) {
                        perf::state().note(
                            "ple_mmap_fallback",
                            "qwen4: PLE auto_pick downgraded to mmap on discrete GPU");
                    }
                    w->ple_table.start_prefault(avail_ram_above_headroom);
                    char msg[160];
                    std::snprintf(msg, sizeof(msg), "qwen4: PLE io=mmap (%.2f GiB)",
                                  static_cast<double>(ple_bytes) / k_gib_bytes);
                    log::info(msg);
                }
            }
        }
    }

    return w;
}

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream) {
    log::progress("load", "done=0 total=0 label=mtp drafter");
    std::vector<std::filesystem::path> extra = cfg.extra_weights;
    const bool has_ple_override = cfg.ple_path.has_value() && !cfg.ple_path->empty();
    if (has_ple_override) extra.push_back(*cfg.ple_path);
    checkpoint::Bundle bundle(cfg.model_path, extra,
                              checkpoint::BundleOptions{.allow_override = has_ple_override});
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen4 mtp load: Pack v3 SHA-256 verification failed");
    }
    cuda::Uploader uploader;
    auto w = std::make_unique<MtpWeights>();

    const auto dense_fmt = model::resolve_online_format(cfg.profile.precision.dense, cfg.facts);
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    const bool allow_nvfp4_lt =
        cfg.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm();
    models::Loader ld(bundle, uploader, w->heap, stream, dense_fmt, dense_fp8_repack,
                      allow_nvfp4_lt, nullptr, cfg.profile.precision.exl3_dense);

    const int hidden = model.hidden;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int mtp_idx = model.num_layers;
    const DenseLoadConfig bf16_cfg{.force_fmt = weights::DenseFormat::bf16};

    LayerWeights& lw = w->layer;
    lw.idx = mtp_idx;
    lw.full_attn = true;
    lw.has_ple = false;

    if (ld.is_gguf()) {
        const std::string gp = "blk." + std::to_string(mtp_idx) + ".";
        w->enorm =
            ld.load_norm_f32(gp + "nextn.enorm.weight", static_cast<std::size_t>(hidden), false);
        w->hnorm =
            ld.load_norm_f32(gp + "nextn.hnorm.weight", static_cast<std::size_t>(hc_dim), false);
        w->eh_proj = ld.load_dense(gp + "nextn.eh_proj.weight", hidden, 2 * hidden,
                                   DenseLoadConfig{.allow_s8tc = false});
        w->hc_head = load_hc(ld, dense_fmt, gp + "nextn.hc_head", "", hc_count, hidden, hc_lowrank,
                             false, std::nullopt, false);

        lw.hc_attn =
            load_hc(ld, dense_fmt, gp + "hc_attn", "", hc_count, hidden, hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, dense_fmt, gp + "hc_ffn", "", hc_count, hidden, hc_lowrank, true);

        if (bundle.contains(gp + "attn_qkv.weight")) {
            const int total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
            lw.qsa.qkv = ld.load_dense(gp + "attn_qkv.weight", total_qkv, hidden);
        } else {
            lw.qsa.q = ld.load_dense(gp + "attn_q.weight", q_heads * head_dim * 2, hidden);
            lw.qsa.k = ld.load_dense(gp + "attn_k.weight", kv_heads * head_dim, hidden);
            lw.qsa.v = ld.load_dense(gp + "attn_v.weight", kv_heads * head_dim, hidden);
        }
        lw.qsa.o = ld.load_dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.load_norm_f32(gp + "attn_q_norm.weight", static_cast<std::size_t>(head_dim), false);
        lw.qsa.k_norm =
            ld.load_norm_f32(gp + "attn_k_norm.weight", static_cast<std::size_t>(head_dim), false);

        lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
                ld.load_bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden));
        lw.moe.experts = ld.load_moe_experts(MoeLoadSpec{
            .layer = mtp_idx,
            .num_experts = experts,
            .inter = moe_inter,
            .hidden = hidden,
        });
        lw.moe.shared_gate = ld.load_dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.load_dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.load_dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.load_dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, bf16_cfg);
    } else {
        const std::string lp = "mtp.layers.0.";
        w->enorm = ld.load_norm_f32("mtp.pre_fc_norm_embedding.weight",
                                    static_cast<std::size_t>(hidden), true);
        w->hnorm = ld.load_norm_f32("mtp.pre_fc_norm_hidden.weight",
                                    static_cast<std::size_t>(hc_dim), true);
        w->fc_embedding = ld.load_dense("mtp.fc_embedding.weight", hidden, hidden);
        w->fc_hidden = ld.load_dense("mtp.fc_hidden.weight", hidden, hidden);
        w->hc_head = load_hc(ld, dense_fmt, "", "mtp.hyper_connection_mixer.", hc_count, hidden,
                             hc_lowrank, false);

        lw.hc_attn = load_hc(ld, dense_fmt, "", lp + "attn_hyper_connection.", hc_count, hidden,
                             hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, dense_fmt, "", lp + "mlp_hyper_connection.", hc_count, hidden,
                            hc_lowrank, true);

        const std::string ap = lp + "self_attn.";
        const int q_rows = q_heads * head_dim * 2;
        const int kv_rows = kv_heads * head_dim;
        const std::string qn = ap + "q_proj.weight";
        const std::string kn = ap + "k_proj.weight";
        const std::string vn = ap + "v_proj.weight";
        const StackedPart qkv_parts[3] = {{qn, q_rows}, {kn, kv_rows}, {vn, kv_rows}};
        lw.qsa.qkv = ld.load_dense_stacked(qkv_parts, hidden);
        if (lw.qsa.qkv.data == nullptr) {
            lw.qsa.q = ld.load_dense(qn, q_rows, hidden);
            lw.qsa.k = ld.load_dense(kn, kv_rows, hidden);
            lw.qsa.v = ld.load_dense(vn, kv_rows, hidden);
        }
        lw.qsa.o = ld.load_dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.load_norm_f32(ap + "q_norm.weight", static_cast<std::size_t>(head_dim), true);
        lw.qsa.k_norm =
            ld.load_norm_f32(ap + "k_norm.weight", static_cast<std::size_t>(head_dim), true);

        const std::string mp = lp + "mlp.";
        lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
                ld.load_bf16_matrix(mp + "gate.weight", experts, hidden));
        lw.moe.experts = ld.load_moe_experts(MoeLoadSpec{
            .layer = 0,
            .num_experts = experts,
            .inter = moe_inter,
            .hidden = hidden,
            .hf_layer_prefix = lp,
        });
        const DenseLoadConfig shared_cfg{.allow_nvfp4_swizzle = false};
        auto load_shared_proj = [&](const std::string& name, int rows, int cols) {
            weights::Dense proj = ld.load_dense(name, rows, cols, shared_cfg);
            if (proj.format == weights::DenseFormat::nvfp4) {
                proj.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
            }
            return proj;
        };
        lw.moe.shared_gate =
            load_shared_proj(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
        lw.moe.shared_up = load_shared_proj(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
        lw.moe.shared_down =
            load_shared_proj(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.load_dense(mp + "shared_expert_gate.weight", 1, hidden, bf16_cfg);
    }

    ld.flush();
    uploader.drain();
    cuda::sync_setup(stream);
    SEPPIA_CHECK(ld.read_exl3_bad_count() == 0u,
                 "qwen4 mtp load: nonfinite or FP16-overflow weight during q8_0 quantization");
    ld.release_scratch();
    models::repack_moe_s8tc_layer(w->layer.moe.experts, nullptr, nullptr, experts, moe_inter,
                                  hidden, stream);
    w->heap.trim();
    cuda::sync_setup(stream);

    const std::uint64_t seed =
        math::hash_combine(math::fnv1a64(&model, sizeof(model)), static_cast<std::uint64_t>(mtp_idx));
    w->hash =
        models::compute_model_hash(bundle, weights::Policy{}, {}, extra, seed, has_ple_override);
    return w;
}

}  // namespace seppia::models::qwen4
