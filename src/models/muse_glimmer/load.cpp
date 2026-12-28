#include "models/muse_glimmer/internal.h"

#include "cuda/probe.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/uploader.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "lora/lora.h"
#include "models/common/loader.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/weight_layout.h"
#include "models/muse_glimmer/names.h"
#include "models/muse_glimmer/probe.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

std::size_t estimate_dense_vram_bytes(const checkpoint::Bundle& bundle, bool is_gguf,
                                      std::string_view name, int rows, int cols) {
    if (!is_gguf) {
        if (const auto nv = model::detect_nvfp4_dense(bundle, lora::strip_weight_suffix(name))) {
            return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2) +
                   static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
        }
    }
    const checkpoint::TensorInfo* ti = bundle.find(name);
    if (ti == nullptr) return 0;
    std::size_t total = ti->bytes;
    if (!is_gguf && ti->storage == weights::Storage::fp8_e4m3) {
        const std::string stem(lora::strip_weight_suffix(name));
        if (bundle.contains(stem + ".weight_scale_inv")) {
            total += static_cast<std::size_t>(math::ceil_div(rows, 128)) *
                     static_cast<std::size_t>(math::ceil_div(cols, 128)) * sizeof(float);
        } else if (bundle.contains(stem + ".weight_scale")) {
            total += static_cast<std::size_t>(rows) * sizeof(float);
        }
    }
    return total;
}

std::size_t estimate_non_embed_vram_bytes(const checkpoint::Bundle& bundle,
                                          const WeightNames& sources, const ArchParams& arch) {
    std::size_t total = estimate_dense_vram_bytes(
        bundle, sources.gguf, sources.resolve("lm_head.weight", "output.weight"), arch.vocab_size,
        arch.hidden);
    for (int l = 0; l < arch.num_layers; ++l) {
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "self_attn.q_proj.weight", "attn_q.weight"), arch.q_dim(),
            arch.hidden);
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "self_attn.k_proj.weight", "attn_k.weight"), arch.kv_dim(),
            arch.hidden);
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "self_attn.v_proj.weight", "attn_v.weight"), arch.kv_dim(),
            arch.hidden);
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "self_attn.gate_proj.weight", "attn_gate.weight"), arch.q_dim(),
            arch.hidden);
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "self_attn.o_proj.weight", "attn_output.weight"), arch.hidden,
            arch.q_dim());
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "mlp.gate_proj.weight", "ffn_gate.weight"), arch.inter_size,
            arch.hidden);
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "mlp.up_proj.weight", "ffn_up.weight"), arch.inter_size, arch.hidden);
        total += estimate_dense_vram_bytes(
            bundle, sources.gguf,
            sources.layer(l, "mlp.down_proj.weight", "ffn_down.weight"), arch.hidden,
            arch.inter_size);
    }
    return total;
}

void force_nvfp4_a16(weights::Dense& w) noexcept {
    if (w.format == weights::DenseFormat::nvfp4) {
        w.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
    }
}

}  // namespace

void Model::load_weights() {
    arch_ = load_arch_params(cfg_.model_path);
    arch_.validate();

    const checkpoint::Bundle bundle(cfg_.model_path, cfg_.extra_weights);
    if (bundle.container() == weights::Container::gguf) {
        arch_.has_centered_layer_norms = false;
        arch_.rope_kind = RopeKind::interleaved;
    }

    const WeightNames sources(bundle, arch_);
    (void)models::detect_hf_prefix(bundle);
    has_vision_weights_ = sources.has_vision || arch_.has_vision;

    std::optional<lora::Stack> lora_stack;
    if (!cfg_.loras.empty()) {
        lora_stack.emplace(open_adapters(arch_, sources, cfg_.loras));
    }
    active_lora_hash_ = lora::hash_files(0, cfg_.loras);

    weight_heap_ = cuda::vmm_supported() ? cuda::Heap{} : cuda::Heap::make_fallback();
    const std::size_t non_embed_est = estimate_non_embed_vram_bytes(bundle, sources, arch_);
    const std::size_t reserve_bytes =
        math::align_up(non_embed_est + (std::size_t{4} << 30), std::size_t{256} << 20);
    if (!weight_heap_.is_fallback()) {
        weight_heap_.reserve(reserve_bytes);
    }

    const weights::DenseFormat base_float_fmt =
        (!cfg_.policy.wproj.empty() &&
         (cfg_.policy.wproj[0] == weights::DenseFormat::fp8 ||
          cfg_.policy.wproj[0] == weights::DenseFormat::int8))
            ? cfg_.policy.wproj[0]
            : weights::DenseFormat::bf16;

    bool allow_nvfp4_lt = false;
    if (cfg_.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm()) {
        const std::size_t gu_swz =
            2u * kernels::dense::nvfp4_swizzled_scale_bytes(arch_.inter_size, arch_.hidden);
        const std::size_t dn_swz =
            kernels::dense::nvfp4_swizzled_scale_bytes(arch_.hidden, arch_.inter_size);
        const std::size_t total_swz_bytes =
            static_cast<std::size_t>(arch_.num_layers) * (gu_swz + dn_swz);
        constexpr std::size_t k_swz_vram_headroom_bytes = std::size_t{3} << 30;
        if (const auto avail = cuda::try_available_vram_above_floor(-1, cfg_.vram_floor_bytes);
            avail && *avail >= non_embed_est + total_swz_bytes + k_swz_vram_headroom_bytes) {
            allow_nvfp4_lt = true;
        }
    }

    cuda::Uploader uploader;
    models::Loader ld(bundle, uploader, weight_heap_, stream_.get(), base_float_fmt, false,
                      allow_nvfp4_lt, lora_stack ? &*lora_stack : nullptr);

    const bool allow_s8tc = cfg_.facts.cc_major >= 8;
    const std::string embed_name =
        sources.resolve("model.language_model.embed_tokens.weight", "token_embd.weight");
    const std::size_t embed_est = estimate_dense_vram_bytes(
        bundle, sources.gguf, embed_name, arch_.vocab_size, arch_.hidden);
    const bool has_lora_embed = ld.has_lora(embed_name);

    bool place_on_host = cfg_.policy.is_embed_host;
    if (!place_on_host && !has_lora_embed) {
        const std::size_t usable_vram =
            cuda::available_vram_above_floor(-1, cfg_.vram_floor_bytes);
        if (usable_vram > 0 && embed_est + non_embed_est > usable_vram &&
            non_embed_est <= usable_vram) {
            place_on_host = true;
            perf::state().note("embed_host_auto",
                               "muse_glimmer: auto-mapped token_embd to host UVA for tight VRAM");
        }
    }

    if (!place_on_host) {
        embed_ = ld.load_dense(embed_name, arch_.vocab_size, arch_.hidden,
                               models::DenseLoadConfig{
                                   .force_fmt = weights::DenseFormat::bf16,
                                   .allow_s8tc = false,
                                   .allow_fp8_repack = false,
                                   .allow_nvfp4_swizzle = false,
                               });
        force_nvfp4_a16(embed_);
        embed_on_host_ = false;
        embed_uva_mapped_ = false;
    } else {
        SEPPIA_CHECK(!has_lora_embed,
                     "muse_glimmer::load: LoRA folding onto host-mapped embed_tokens is unsupported");
        const int rows = arch_.vocab_size;
        const int cols = arch_.hidden;
        bool loaded_host_embed = false;
        if (!sources.gguf) {
            if (const auto nv = model::detect_nvfp4_dense(
                    bundle, lora::strip_weight_suffix(embed_name))) {
                const auto src = model::read_nvfp4_dense_source(bundle, *nv, rows, cols);
                const std::size_t s_off = math::align_up(src.packed.bytes, k_align);
                const std::size_t total_b = s_off + src.scales.bytes;
                if (auto mapped = cuda::try_map(total_b)) {
                    auto* hp = static_cast<std::byte*>(mapped->data());
                    auto* dp = static_cast<std::byte*>(mapped->device_ptr());
                    ld.queue_host_slice(src.packed, hp);
                    ld.queue_host_slice(src.scales, hp + s_off);
                    embed_mapped_ = std::move(*mapped);
                    embed_ = weights::Dense{dp,   dp + s_off, nullptr, nullptr,
                                            rows, cols,       0,       weights::DenseFormat::nvfp4};
                    embed_.global_scale = src.factors.global_scale;
                    embed_.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
                    embed_on_host_ = false;
                    embed_uva_mapped_ = true;
                    loaded_host_embed = true;
                }
            }
        }
        if (!loaded_host_embed) {
            const checkpoint::TensorInfo& ti = bundle.require(embed_name);
            if (model::host_embedding_layout(ti, rows, cols).has_value()) {
                model::upload_host_embedding(
                    embed_mapped_, embed_pinned_, embed_, embed_on_host_, bundle, embed_name, rows,
                    cols, [&](const checkpoint::TensorInfo& src, void* dst) {
                        ld.queue_host_slice(src, dst);
                    });
                embed_uva_mapped_ = !embed_on_host_;
            } else {
                const std::size_t bf16_bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) *
                    sizeof(uint16_t);
                const std::vector<float> vals = model::read_tensor_f32(bundle, ti);
                void* host_dst = nullptr;
                if (auto mapped = cuda::try_map(bf16_bytes)) {
                    embed_mapped_ = std::move(*mapped);
                    host_dst = embed_mapped_.data();
                    embed_ = weights::Dense{embed_mapped_.device_ptr(), nullptr, nullptr, nullptr,
                                            rows, cols, 0, weights::DenseFormat::bf16};
                    embed_on_host_ = false;
                    embed_uva_mapped_ = true;
                } else {
                    auto pinned = cuda::try_pin(bf16_bytes);
                    if (pinned.has_value()) {
                        perf::state().note(
                            "embed_host_unmapped",
                            "muse_glimmer: embed_tokens fell back from UVA to pinned host staging");
                        embed_pinned_ = std::move(*pinned);
                    } else {
                        perf::state().note(
                            "unpinned_host",
                            "muse_glimmer: embed_tokens fell back to pageable host RAM");
                        embed_pinned_ = cuda::PinnedHost::unpinned(bf16_bytes);
                    }
                    host_dst = embed_pinned_.data();
                    embed_ = weights::Dense{host_dst, nullptr, nullptr, nullptr, rows, cols, 0,
                                            weights::DenseFormat::bf16};
                    embed_on_host_ = true;
                    embed_uva_mapped_ = false;
                }
                auto* dst16 = static_cast<uint16_t*>(host_dst);
                for (std::size_t i = 0; i < vals.size(); ++i) dst16[i] = f32_to_bf16(vals[i]);
            }
        }
    }

    const models::DenseLoadConfig attn_cfg{
        .force_fmt = base_float_fmt,
        .allow_s8tc = allow_s8tc,
        .allow_fp8_repack = false,
        .allow_nvfp4_swizzle = false,
    };
    const models::DenseLoadConfig mlp_cfg{
        .force_fmt = base_float_fmt,
        .allow_s8tc = allow_s8tc,
        .allow_fp8_repack = false,
        .allow_nvfp4_swizzle = allow_nvfp4_lt,
    };

    blocks_.assign(static_cast<std::size_t>(arch_.num_layers), BlockWeights{});
    int swa_idx = 0;
    int full_idx = 0;
    const bool shift_layer_norms = arch_.has_centered_layer_norms;

    for (int l = 0; l < arch_.num_layers; ++l) {
        BlockWeights& blk = blocks_[static_cast<std::size_t>(l)];
        blk.is_sliding = arch_.layer_is_sliding(l);
        blk.rope_theta = arch_.rope_theta_for(l);
        if (blk.is_sliding) {
            blk.swa_idx = swa_idx++;
        } else {
            blk.full_idx = full_idx++;
        }

        blk.attn_norm = ld.load_norm_f32(
            sources.layer(l, "input_layernorm.weight", "attn_norm.weight"),
            static_cast<std::size_t>(arch_.hidden), shift_layer_norms);
        blk.post_attn_norm = ld.load_norm_f32(
            sources.layer(l, "post_attention_layernorm.weight", "post_attention_norm.weight"),
            static_cast<std::size_t>(arch_.hidden), shift_layer_norms);
        blk.ffn_norm = ld.load_norm_f32(
            sources.layer(l, "pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            static_cast<std::size_t>(arch_.hidden), shift_layer_norms);
        blk.post_ffn_norm = ld.load_norm_f32(
            sources.layer(l, "post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
            static_cast<std::size_t>(arch_.hidden), shift_layer_norms);

        const std::string q_name = sources.layer(l, "self_attn.q_proj.weight", "attn_q.weight");
        const std::string k_name = sources.layer(l, "self_attn.k_proj.weight", "attn_k.weight");
        const std::string v_name = sources.layer(l, "self_attn.v_proj.weight", "attn_v.weight");
        const std::string g_name =
            sources.layer(l, "self_attn.gate_proj.weight", "attn_gate.weight");
        const std::array<models::StackedPart, 4> qkvg_parts{{
            {q_name, arch_.q_dim()},
            {k_name, arch_.kv_dim()},
            {v_name, arch_.kv_dim()},
            {g_name, arch_.q_dim()},
        }};
        weights::Dense fused_qkvg = ld.load_dense_stacked(qkvg_parts, arch_.hidden, attn_cfg);
        if (fused_qkvg.data != nullptr) {
            force_nvfp4_a16(fused_qkvg);
            blk.qkvg = fused_qkvg;
        } else {
            blk.w_q = ld.load_dense(q_name, arch_.q_dim(), arch_.hidden, attn_cfg);
            blk.w_k = ld.load_dense(k_name, arch_.kv_dim(), arch_.hidden, attn_cfg);
            blk.w_v = ld.load_dense(v_name, arch_.kv_dim(), arch_.hidden, attn_cfg);
            blk.w_gate = ld.load_dense(g_name, arch_.q_dim(), arch_.hidden, attn_cfg);
            force_nvfp4_a16(blk.w_q);
            force_nvfp4_a16(blk.w_k);
            force_nvfp4_a16(blk.w_v);
            force_nvfp4_a16(blk.w_gate);
        }

        const std::string o_name =
            sources.layer(l, "self_attn.o_proj.weight", "attn_output.weight");
        blk.o_proj = ld.load_dense(o_name, arch_.hidden, arch_.q_dim(), attn_cfg);
        force_nvfp4_a16(blk.o_proj);

        const std::string gate_name = sources.layer(l, "mlp.gate_proj.weight", "ffn_gate.weight");
        const std::string up_name = sources.layer(l, "mlp.up_proj.weight", "ffn_up.weight");
        const std::array<models::StackedPart, 2> gu_parts{{
            {gate_name, arch_.inter_size},
            {up_name, arch_.inter_size},
        }};
        const weights::Dense w_gu = ld.load_dense_stacked(gu_parts, arch_.hidden, mlp_cfg);
        if (w_gu.data != nullptr) {
            blk.mlp.fc1 = nn::Linear{w_gu, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
        } else {
            const weights::Dense w_g =
                ld.load_dense(gate_name, arch_.inter_size, arch_.hidden, mlp_cfg);
            const weights::Dense w_u =
                ld.load_dense(up_name, arch_.inter_size, arch_.hidden, mlp_cfg);
            blk.mlp.fc1 = nn::Linear{w_g, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
            blk.mlp.up = nn::Linear{w_u, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
        }

        const std::string down_name = sources.layer(l, "mlp.down_proj.weight", "ffn_down.weight");
        const weights::Dense w_down =
            ld.load_dense(down_name, arch_.hidden, arch_.inter_size, mlp_cfg);
        blk.mlp.fc2 = nn::Linear{w_down, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
        blk.mlp.act = nn::Activation::swiglu;
        blk.mlp.chunk_rows = 4096;
    }

    output_norm_ = ld.load_norm_f32(
        sources.resolve("model.language_model.norm.weight", "output_norm.weight"),
        static_cast<std::size_t>(arch_.hidden), k_final_norm_is_centered);

    const std::string head_name = sources.resolve("lm_head.weight", "output.weight");
    lm_head_ = ld.load_dense(head_name, arch_.vocab_size, arch_.hidden,
                             models::DenseLoadConfig{
                                 .force_fmt = weights::DenseFormat::bf16,
                                 .allow_s8tc = allow_s8tc,
                                 .allow_fp8_repack = false,
                                 .allow_nvfp4_swizzle = false,
                             });
    force_nvfp4_a16(lm_head_);

    ld.flush();
    ld.release_scratch();
    uploader.drain();
    cuda::sync_setup(stream_.get());
    if (lora_stack) {
        lora::verify_all_applied(*lora_stack, lora::Apply::fold, ld.lora_applied_targets(),
                                 "muse_glimmer");
    }

    resolved_policy_ = cfg_.policy;
    const int n = arch_.num_layers;
    resolved_policy_.wproj.assign(static_cast<std::size_t>(n), weights::DenseFormat::bf16);
    resolved_policy_.wo.assign(static_cast<std::size_t>(n), weights::DenseFormat::bf16);
    for (int l = 0; l < n; ++l) {
        const BlockWeights& b = blocks_[static_cast<std::size_t>(l)];
        resolved_policy_.wproj[static_cast<std::size_t>(l)] =
            b.qkvg.data != nullptr ? b.qkvg.format : b.w_q.format;
        resolved_policy_.wo[static_cast<std::size_t>(l)] = b.o_proj.format;
    }
    resolved_policy_.head = lm_head_.format;
    resolved_policy_.embed = embed_.format;
    resolved_policy_.is_embed_host = embed_on_host_ || embed_uva_mapped_;

    model_hash_ =
        models::compute_model_hash(bundle, resolved_policy_, cfg_.loras, cfg_.extra_weights);
}

}  // namespace seppia::models::muse_glimmer
