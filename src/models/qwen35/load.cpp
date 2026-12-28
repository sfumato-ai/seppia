#include "models/qwen35/probe.h"
#include "models/qwen35/adapters.h"
#include "models/qwen35/internal.h"
#include "models/qwen35/mtp.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/uploader.h"
#include "cuda/vmm.h"
#include "kernels/blas/blas.h"
#include "lora/lora.h"
#include "models/common/loader.h"
#include "models/common/weight_layout.h"
#include "nn/moe.h"
#include "weights/repack_moe.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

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

weights::DenseFormat resolve_dense_format(const RuntimeConfig& cfg) {
    const weights::DenseFormat fmt = cfg.profile.precision.dense;
    if (fmt == weights::DenseFormat::mxfp8 && !cfg.facts.has_block_scaled_mma) {
        perf::state().note_engine("dense_mxfp8_fallback",
                                  "qwen35: dense=mxfp8 requires sm_120a; fell back");
    }
    return model::resolve_online_format(fmt, cfg.facts);
}

bool try_init_hybrid_spill(Weights& w, const RuntimeConfig& cfg, const ModelConfig& model,
                           Stream stream) {
    if (w.moe_host_layers <= 0) return false;
    std::vector<PinnedSpillLayerBinding> bindings;
    bindings.reserve(w.layers.size());
    for (LayerWeights& lw : w.layers) {
        bindings.push_back(PinnedSpillLayerBinding{
            .layer_id = lw.idx,
            .experts = &lw.moe.experts,
            .spill_index = &lw.moe.spill_index,
        });
    }
    w.spill_moe = try_create_pinned_hybrid_spill(
        cfg.memory_plan, nn::moe_shape(model, false), w.moe_pinned, bindings, cfg.kv_grow,
        cfg.facts, stream, "qwen35");
    if (!w.spill_moe) return false;
    w.moe_cache.bind_spill(*w.spill_moe);
    return true;
}

void init_moe_caches(Weights& w, const RuntimeConfig& cfg, const ModelConfig& model,
                     Stream stream) {
    if (w.moe_host_layers <= 0 || w.spill_moe != nullptr) return;
    const int experts = model.experts;
    const int decode_m = cfg.enable_spec ? k_max_decode_m : 1;
    const int min_live_floor =
        std::min(std::max(1, experts - 1), std::max(1, decode_m * std::max(1, k_top_k)));
    w.moe_cache.planes.reserve(w.layers.size() * 2u);
    w.moe_cache.tables.reserve(w.layers.size());
    for (LayerWeights& lw : w.layers) {
        const gpu::LayerExpertPlan lp = layer_expert_plan_for(cfg.memory_plan, lw.idx, experts);
        if (!is_layer_host_backed(lp, experts)) continue;
        if (lp.primary_vram_slots <= 0 && lp.fetch_scratch_slots <= 0) continue;
        const int layer_floor_slots =
            lp.fetch_scratch_slots > 0 ? 0 : std::min(lp.primary_vram_slots, min_live_floor);
        const int va_slots = (cfg.kv_grow && cuda::vmm_supported() && lp.fetch_scratch_slots == 0)
                                 ? experts
                                 : lp.primary_vram_slots;
        const auto b = w.moe_cache.add_layer(lw.idx, experts, va_slots, lp.fetch_scratch_slots,
                                             layer_floor_slots, cfg.kv_grow, lw.moe.experts,
                                             lw.moe.cache, w.moe_pinned, w.heap, stream);
        if (b == 0) {
            perf::state().note("moe_cache", "qwen35: unsupported expert layout stays zero-copy");
            continue;
        }
    }
    cuda::sync_setup(stream);
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream) {
    checkpoint::Bundle bundle(cfg.model_path, cfg.extra_weights);
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen35 load: Pack v3 SHA-256 verification failed");
    }
    cuda::Uploader uploader;

    auto w = std::make_unique<Weights>();
    const weights::DenseFormat dense_fmt = resolve_dense_format(cfg);
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    const bool is_gguf = bundle.container() == weights::Container::gguf;
    const std::string hf_pfx = is_gguf ? std::string{} : models::detect_hf_prefix(bundle);

    const std::string embed_name = is_gguf ? "token_embd.weight" : (hf_pfx + "embed_tokens.weight");
    const auto head_name = model::output_weight_name(
        is_gguf, hf_pfx, embed_name,
        [&](std::string_view name) { return model::has_dense_weight(bundle, name); });
    const std::string final_norm_name = is_gguf ? "output_norm.weight" : (hf_pfx + "norm.weight");

    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int full_iv = effective_full_interval(model);
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int gdn_k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int gdn_conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k;
    const int gdn_qkv_dim = (2 * gdn_k_heads + gdn_v_heads) * gdn_hd;
    const int gdn_val_dim = gdn_v_heads * gdn_hd;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;

    std::unique_ptr<lora::Stack> lora_stack;
    if (!cfg.loras.empty()) {
        lora_stack = std::make_unique<lora::Stack>(
            open_adapters(bundle, model, cfg.loras, cfg.policy.is_embed_host));
    }

    const bool allow_nvfp4_lt =
        cfg.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm();
    models::Loader ld(bundle, uploader, w->heap, stream, dense_fmt, dense_fp8_repack,
                      allow_nvfp4_lt, lora_stack.get());

    if (cfg.policy.is_embed_host) {
        model::upload_host_embedding(*w, bundle, embed_name, vocab, hidden,
                                     [&](const checkpoint::TensorInfo& t, void* dst) {
                                         ld.queue_host_slice(t, dst);
                                     });
    } else {
        w->embed = ld.load_dense(embed_name, vocab, hidden,
                                 {.force_fmt = weights::DenseFormat::bf16,
                                  .allow_s8tc = false,
                                  .allow_fp8_repack = false,
                                  .allow_nvfp4_swizzle = false});
    }

    w->final_norm = ld.load_norm_f32(final_norm_name, static_cast<std::size_t>(hidden), true);

    const bool allow_head_s8tc =
        is_gguf && bundle.contains(head_name) &&
        bundle.require(head_name).storage == weights::Storage::q6_k;
    const auto head_fmt = model::resolve_head_format(cfg.policy.head, cfg.facts);
    w->lm_head = ld.load_dense(head_name, vocab, hidden,
                               {.force_fmt = head_fmt,
                                .allow_s8tc = allow_head_s8tc,
                                .allow_fp8_repack = false,
                                .allow_nvfp4_swizzle = false});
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
    if (host_backed_layers > 0) {
        w->moe_pinned.reserve(static_cast<std::size_t>(host_backed_layers) * 6u);
    }

    struct RepackJob {
        int layer = 0;
        const void* w13_host = nullptr;
        const void* w2_host = nullptr;
        bool on_host = false;
    };
    std::vector<RepackJob> repack_jobs;

    log::progress("load", "done=0 total=" + std::to_string(model.num_layers) + " label=weights");
    for (int il = 0; il < model.num_layers; ++il) {
        LayerWeights& lw = w->layers[static_cast<std::size_t>(il)];
        lw.idx = il;
        lw.full_attn = is_full_layer(il, full_iv);

        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = hf_pfx + "layers." + std::to_string(il) + ".";

        if (is_gguf) {
            lw.input_norm =
                ld.load_norm_f32(gp + "attn_norm.weight", static_cast<std::size_t>(hidden), false);
            const std::string pnorm = bundle.contains(gp + "post_attention_norm.weight")
                                          ? (gp + "post_attention_norm.weight")
                                          : (gp + "ffn_norm.weight");
            lw.post_norm = ld.load_norm_f32(pnorm, static_cast<std::size_t>(hidden), false);
        } else {
            lw.input_norm = ld.load_norm_f32(hp + "input_layernorm.weight",
                                             static_cast<std::size_t>(hidden), true);
            lw.post_norm = ld.load_norm_f32(hp + "post_attention_layernorm.weight",
                                            static_cast<std::size_t>(hidden), true);
        }

        if (lw.full_attn) {
            const int q_rows = q_heads * head_dim * 2;
            const int kv_rows = kv_heads * head_dim;
            if (is_gguf) {
                if (bundle.contains(gp + "attn_qkv.weight")) {
                    lw.attn.qkv =
                        ld.load_dense(gp + "attn_qkv.weight", q_rows + 2 * kv_rows, hidden);
                } else {
                    lw.attn.qkv = ld.load_dense_stacked({{gp + "attn_q.weight", q_rows},
                                                         {gp + "attn_k.weight", kv_rows},
                                                         {gp + "attn_v.weight", kv_rows}},
                                                        hidden);
                    if (lw.attn.qkv.data == nullptr) {
                        lw.attn.q = ld.load_dense(gp + "attn_q.weight", q_rows, hidden);
                        lw.attn.k = ld.load_dense(gp + "attn_k.weight", kv_rows, hidden);
                        lw.attn.v = ld.load_dense(gp + "attn_v.weight", kv_rows, hidden);
                    }
                }
                lw.attn.o = ld.load_dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
                lw.attn.q_norm = ld.load_norm_f32(gp + "attn_q_norm.weight",
                                                  static_cast<std::size_t>(head_dim), false);
                lw.attn.k_norm = ld.load_norm_f32(gp + "attn_k_norm.weight",
                                                  static_cast<std::size_t>(head_dim), false);
            } else {
                const std::string ap = hp + "self_attn.";
                lw.attn.qkv = ld.load_dense_stacked({{ap + "q_proj.weight", q_rows},
                                                     {ap + "k_proj.weight", kv_rows},
                                                     {ap + "v_proj.weight", kv_rows}},
                                                    hidden);
                if (lw.attn.qkv.data == nullptr) {
                    lw.attn.q = ld.load_dense(ap + "q_proj.weight", q_rows, hidden);
                    lw.attn.k = ld.load_dense(ap + "k_proj.weight", kv_rows, hidden);
                    lw.attn.v = ld.load_dense(ap + "v_proj.weight", kv_rows, hidden);
                }
                lw.attn.o = ld.load_dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
                lw.attn.q_norm = ld.load_norm_f32(ap + "q_norm.weight",
                                                  static_cast<std::size_t>(head_dim), true);
                lw.attn.k_norm = ld.load_norm_f32(ap + "k_norm.weight",
                                                  static_cast<std::size_t>(head_dim), true);
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.attn.qkv.data ? lw.attn.qkv.format : lw.attn.q.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.attn.o.format;
        } else {
            if (is_gguf) {
                const bool has_qkv_gate = bundle.contains(gp + "attn_qkv_gate.weight");
                const bool has_ba = bundle.contains(gp + "ssm_beta_alpha.weight");
                const bool ba_aligned =
                    ((gdn_qkv_dim + gdn_val_dim) % 16) == 0 && ((2 * gdn_v_heads) % 16) == 0;
                if (has_qkv_gate && has_ba && ba_aligned) {
                    lw.gdn.qkv_z = ld.load_dense_stacked(
                        {{gp + "attn_qkv_gate.weight", gdn_qkv_dim + gdn_val_dim},
                         {gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads}},
                        hidden, {.allow_raw = false});
                    if (lw.gdn.qkv_z.data != nullptr) {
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
                                                  hidden,
                                                  {.force_fmt = weights::DenseFormat::bf16});
                    } else {
                        lw.gdn.b = ld.load_dense(gp + "ssm_beta.weight", gdn_v_heads, hidden,
                                                 {.force_fmt = weights::DenseFormat::bf16});
                        lw.gdn.a = ld.load_dense(gp + "ssm_alpha.weight", gdn_v_heads, hidden,
                                                 {.force_fmt = weights::DenseFormat::bf16});
                    }
                }
                lw.gdn.conv_w = ld.load_norm_f32(
                    gp + "ssm_conv1d.weight", static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k,
                    false);
                lw.gdn.a_log =
                    ld.load_norm_f32(gp + "ssm_a", static_cast<std::size_t>(gdn_v_heads), false);
                lw.gdn.dt_bias = ld.load_norm_f32(gp + "ssm_dt.bias",
                                                  static_cast<std::size_t>(gdn_v_heads), false);
                lw.gdn.norm_w = ld.load_norm_f32(gp + "ssm_norm.weight",
                                                 static_cast<std::size_t>(gdn_hd), false);
                lw.gdn.out = ld.load_dense(gp + "ssm_out.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = true;
                lw.gdn.head_map = kernels::gdn::HeadMap::tiled;
            } else {
                const std::string lp = hp + "linear_attn.";
                const std::string p_qkv = lp + "in_proj_qkv.weight";
                const std::string p_z = lp + "in_proj_z.weight";
                const std::string p_b = lp + "in_proj_b.weight";
                const std::string p_a = lp + "in_proj_a.weight";
                const std::array<models::StackedPart, 4> qkvzba = {{
                    {p_qkv, gdn_qkv_dim},
                    {p_z, gdn_val_dim},
                    {p_b, gdn_v_heads},
                    {p_a, gdn_v_heads},
                }};
                if (ld.can_stack_float(qkvzba)) {
                    lw.gdn.qkv_z = ld.load_dense_stacked(qkvzba, hidden);
                    lw.gdn.qkv_z_has_ba = true;
                } else {
                    lw.gdn.qkv_z =
                        ld.load_dense_stacked({{p_qkv, gdn_qkv_dim}, {p_z, gdn_val_dim}}, hidden);
                    if (lw.gdn.qkv_z.data == nullptr) {
                        lw.gdn.qkv = ld.load_dense(p_qkv, gdn_qkv_dim, hidden);
                        lw.gdn.z = ld.load_dense(p_z, gdn_val_dim, hidden);
                    }
                }
                if (!lw.gdn.qkv_z_has_ba) {
                    const std::array<models::StackedPart, 2> ba_parts = {{
                        {p_b, gdn_v_heads},
                        {p_a, gdn_v_heads},
                    }};
                    if (ld.can_stack_float(ba_parts)) {
                        lw.gdn.ba = ld.load_dense_stacked(
                            ba_parts, hidden, {.force_fmt = weights::DenseFormat::bf16});
                    } else {
                        lw.gdn.b = ld.load_dense(p_b, gdn_v_heads, hidden,
                                                 {.force_fmt = weights::DenseFormat::bf16});
                        lw.gdn.a = ld.load_dense(p_a, gdn_v_heads, hidden,
                                                 {.force_fmt = weights::DenseFormat::bf16});
                    }
                }
                lw.gdn.conv_w = ld.load_norm_f32(
                    lp + "conv1d.weight", static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k,
                    false);
                lw.gdn.a_log =
                    ld.load_norm_f32(lp + "A_log", static_cast<std::size_t>(gdn_v_heads), false);
                lw.gdn.dt_bias =
                    ld.load_norm_f32(lp + "dt_bias", static_cast<std::size_t>(gdn_v_heads), false);
                lw.gdn.norm_w = ld.load_norm_f32(lp + "norm.weight",
                                                 static_cast<std::size_t>(gdn_hd), false);
                lw.gdn.out = ld.load_dense(lp + "out_proj.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = false;
                lw.gdn.head_map = kernels::gdn::HeadMap::grouped;
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.gdn.qkv_z.data ? lw.gdn.qkv_z.format : lw.gdn.qkv.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.gdn.out.format;
        }

        const gpu::LayerExpertPlan layer_plan = layer_expert_plan_for(cfg.memory_plan, il, experts);
        const bool on_host = is_layer_host_backed(layer_plan, experts);
        std::vector<cuda::PinnedHost>* host_pool = on_host ? &w->moe_pinned : nullptr;
        const void* w13_host = nullptr;
        const void* w2_host = nullptr;
        if (is_gguf) {
            lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
                ld.load_bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden));
            lw.moe.experts = ld.load_moe_experts(models::MoeLoadSpec{
                .layer = il,
                .num_experts = experts,
                .inter = moe_inter,
                .hidden = hidden,
                .moe_pinned = host_pool,
                .out_w13_host = &w13_host,
                .out_w2_host = &w2_host,
            });
            lw.moe.shared_gate = ld.load_dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
            lw.moe.shared_up = ld.load_dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
            lw.moe.shared_down = ld.load_dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp = ld.load_dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden,
                                                   {.force_fmt = weights::DenseFormat::bf16});
        } else {
            const bool repack_shared_nvfp4 = !cfg.facts.has_block_scaled_mma && cfg.facts.has_fp8;
            const std::string mp = hp + "mlp.";
            lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
                ld.load_bf16_matrix(mp + "gate.weight", experts, hidden));
            lw.moe.experts = ld.load_moe_experts(models::MoeLoadSpec{
                .layer = il,
                .num_experts = experts,
                .inter = moe_inter,
                .hidden = hidden,
                .moe_pinned = host_pool,
                .out_w13_host = &w13_host,
                .out_w2_host = &w2_host,
            });
            auto load_shared_proj = [&](const std::string& name, int rows, int cols) {
                weights::Dense proj = ld.load_dense(
                    name, rows, cols,
                    {.repack_nvfp4_to_fp8 = repack_shared_nvfp4, .allow_nvfp4_swizzle = false});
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
            lw.moe.shared_gate_inp = ld.load_dense(mp + "shared_expert_gate.weight", 1, hidden,
                                                   {.force_fmt = weights::DenseFormat::bf16});
        }
        lw.moe.expert_lora = ld.load_experts_lora(il, moe_inter, hidden);
        w->resolved_policy.w13_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w13_format;
        w->resolved_policy.w2_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w2_format;
        repack_jobs.push_back(RepackJob{il, w13_host, w2_host, on_host});
        if (((il + 1) % 8) == 0 || il + 1 == model.num_layers) {
            log::progress("load", "done=" + std::to_string(il + 1) +
                                      " total=" + std::to_string(model.num_layers) +
                                      " label=weights");
        }
    }

    w->has_mtp_tensors = native_drafter(bundle, model) == draft::Kind::mtp;

    ld.flush();
    uploader.drain();
    cuda::sync_setup(stream);
    ld.release_scratch();
    if (lora_stack) {
        lora::verify_all_applied(*lora_stack, lora::Apply::fold, ld.lora_applied_targets(),
                                 "qwen35 load");
        char msg[256];
        std::snprintf(msg, sizeof(msg), "qwen35: folded LoRA into %d dense tensor(s) (%.3f GiB)",
                      ld.lora_tensors(),
                      static_cast<double>(ld.lora_bytes()) /
                          static_cast<double>(std::size_t{1} << 30));
        log::info(msg);
    }
    (void)try_init_hybrid_spill(*w, cfg, model, stream);
    {
        std::vector<weights::MoeS8tcHostJob> host_jobs;
        host_jobs.reserve(w->layers.size() * 2u);
        for (const RepackJob& job : repack_jobs) {
            LayerWeights& lw = w->layers[static_cast<std::size_t>(job.layer)];
            if (lw.moe.spill_index >= 0) continue;
            models::repack_moe_s8tc_layer(lw.moe.experts, job.on_host ? &w->moe_pinned : nullptr,
                                          job.on_host ? &host_jobs : nullptr, experts, moe_inter,
                                          hidden, stream);
        }
        weights::repack_moe_s8tc_host_batch(host_jobs);
        cuda::sync_setup(stream);
    }
    init_moe_caches(*w, cfg, model, stream);
    w->heap.trim();
    cuda::sync_setup(stream);

    const std::uint64_t seed = math::fnv1a64(&model, sizeof(model));
    w->hash = models::compute_model_hash(bundle, w->resolved_policy, cfg.loras, cfg.extra_weights,
                                         seed);
    return w;
}

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream) {
    log::progress("load", "done=0 total=0 label=mtp drafter");
    checkpoint::Bundle bundle(cfg.model_path, cfg.extra_weights);
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen35 mtp load: Pack v3 SHA-256 verification failed");
    }
    cuda::Uploader uploader;
    auto w = std::make_unique<MtpWeights>();

    const weights::DenseFormat dense_fmt = resolve_dense_format(cfg);
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    const bool allow_nvfp4_lt =
        cfg.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm();
    models::Loader ld(bundle, uploader, w->heap, stream, dense_fmt, dense_fp8_repack,
                      allow_nvfp4_lt);

    const int hidden = model.hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int mtp_idx = model.num_layers;

    LayerWeights& lw = w->layer;
    lw.idx = mtp_idx;
    lw.full_attn = true;

    const int q_rows = q_heads * head_dim * 2;
    const int kv_rows = kv_heads * head_dim;
    if (ld.is_gguf()) {
        const std::string gp = "blk." + std::to_string(mtp_idx) + ".";
        w->enorm = ld.load_norm_f32(gp + "nextn.enorm.weight", static_cast<std::size_t>(hidden),
                                    false);
        w->hnorm = ld.load_norm_f32(gp + "nextn.hnorm.weight", static_cast<std::size_t>(hidden),
                                    false);
        w->eh_proj = ld.load_dense(gp + "nextn.eh_proj.weight", hidden, 2 * hidden);
        const std::string hnorm_name = bundle.contains(gp + "nextn.shared_head_norm.weight")
                                           ? (gp + "nextn.shared_head_norm.weight")
                                           : "output_norm.weight";
        w->head_norm = ld.load_norm_f32(hnorm_name, static_cast<std::size_t>(hidden), false);

        lw.input_norm =
            ld.load_norm_f32(gp + "attn_norm.weight", static_cast<std::size_t>(hidden), false);
        const std::string pnorm = bundle.contains(gp + "post_attention_norm.weight")
                                      ? (gp + "post_attention_norm.weight")
                                      : (gp + "ffn_norm.weight");
        lw.post_norm = ld.load_norm_f32(pnorm, static_cast<std::size_t>(hidden), false);

        if (bundle.contains(gp + "attn_qkv.weight")) {
            lw.attn.qkv = ld.load_dense(gp + "attn_qkv.weight", q_rows + 2 * kv_rows, hidden);
        } else {
            lw.attn.q = ld.load_dense(gp + "attn_q.weight", q_rows, hidden);
            lw.attn.k = ld.load_dense(gp + "attn_k.weight", kv_rows, hidden);
            lw.attn.v = ld.load_dense(gp + "attn_v.weight", kv_rows, hidden);
        }
        lw.attn.o = ld.load_dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
        lw.attn.q_norm =
            ld.load_norm_f32(gp + "attn_q_norm.weight", static_cast<std::size_t>(head_dim), false);
        lw.attn.k_norm =
            ld.load_norm_f32(gp + "attn_k_norm.weight", static_cast<std::size_t>(head_dim), false);

        lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
            ld.load_bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden));
        lw.moe.experts = ld.load_moe_experts(models::MoeLoadSpec{
            .layer = mtp_idx,
            .num_experts = experts,
            .inter = moe_inter,
            .hidden = hidden,
        });
        lw.moe.shared_gate = ld.load_dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.load_dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.load_dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp = ld.load_dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden,
                                               {.force_fmt = weights::DenseFormat::bf16});
    } else {
        const std::string lp = "mtp.layers.0.";
        w->enorm = ld.load_norm_f32("mtp.pre_fc_norm_embedding.weight",
                                    static_cast<std::size_t>(hidden), true);
        w->hnorm = ld.load_norm_f32("mtp.pre_fc_norm_hidden.weight",
                                    static_cast<std::size_t>(hidden), true);
        w->eh_proj = ld.load_dense("mtp.fc.weight", hidden, 2 * hidden);
        const std::string hnorm_name = bundle.contains("mtp.norm.weight")
                                           ? "mtp.norm.weight"
                                           : (ld.hf_prefix() + "norm.weight");
        w->head_norm = ld.load_norm_f32(hnorm_name, static_cast<std::size_t>(hidden), true);

        lw.input_norm =
            ld.load_norm_f32(lp + "input_layernorm.weight", static_cast<std::size_t>(hidden), true);
        lw.post_norm = ld.load_norm_f32(lp + "post_attention_layernorm.weight",
                                        static_cast<std::size_t>(hidden), true);

        const std::string ap = lp + "self_attn.";
        lw.attn.qkv = ld.load_dense_stacked({{ap + "q_proj.weight", q_rows},
                                             {ap + "k_proj.weight", kv_rows},
                                             {ap + "v_proj.weight", kv_rows}},
                                            hidden);
        if (lw.attn.qkv.data == nullptr) {
            lw.attn.q = ld.load_dense(ap + "q_proj.weight", q_rows, hidden);
            lw.attn.k = ld.load_dense(ap + "k_proj.weight", kv_rows, hidden);
            lw.attn.v = ld.load_dense(ap + "v_proj.weight", kv_rows, hidden);
        }
        lw.attn.o = ld.load_dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
        lw.attn.q_norm =
            ld.load_norm_f32(ap + "q_norm.weight", static_cast<std::size_t>(head_dim), true);
        lw.attn.k_norm =
            ld.load_norm_f32(ap + "k_norm.weight", static_cast<std::size_t>(head_dim), true);

        const std::string mp = lp + "mlp.";
        lw.moe.router_w = reinterpret_cast<const __nv_bfloat16*>(
            ld.load_bf16_matrix(mp + "gate.weight", experts, hidden));
        lw.moe.experts = ld.load_moe_experts(models::MoeLoadSpec{
            .layer = 0,
            .num_experts = experts,
            .inter = moe_inter,
            .hidden = hidden,
            .hf_layer_prefix = lp,
        });
        lw.moe.shared_gate =
            ld.load_dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.load_dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.load_dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp = ld.load_dense(mp + "shared_expert_gate.weight", 1, hidden,
                                               {.force_fmt = weights::DenseFormat::bf16});
    }

    ld.flush();
    uploader.drain();
    cuda::sync_setup(stream);
    ld.release_scratch();
    models::repack_moe_s8tc_layer(w->layer.moe.experts, nullptr, nullptr, experts, moe_inter,
                                  hidden, stream);
    w->heap.trim();
    cuda::sync_setup(stream);

    weights::Policy mtp_policy{};
    mtp_policy.head = dense_fmt;
    mtp_policy.dense_fp8_repack = dense_fp8_repack;
    std::uint64_t seed = math::fnv1a64(&model, sizeof(model));
    seed = math::fnv1a64(&mtp_idx, sizeof(mtp_idx), seed);
    w->hash = models::compute_model_hash(bundle, mtp_policy, {}, cfg.extra_weights, seed);
    return w;
}

}  // namespace seppia::models::qwen35
