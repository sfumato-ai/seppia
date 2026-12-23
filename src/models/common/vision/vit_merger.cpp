#include "models/common/vision/vit_merger.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "models/common/nvfp4_reorder.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::vision {
namespace {

namespace vh = vision_host;
namespace vk = vision_kernels;

constexpr const char* k_log_pfx = "vit_merger weights";

void validate_config(const VitMergerConfig& cfg) {
    SEPPIA_CHECK(cfg.layers == vk::k_layers && cfg.hidden == vk::k_hidden &&
                     cfg.heads == vk::k_heads && cfg.head_dim == vk::k_head_dim &&
                     cfg.patch_px == vk::k_patch_px &&
                     cfg.merge_size * cfg.patch_px == vk::k_tile_px &&
                     cfg.mlp_dim == vk::k_mlp_dim && cfg.llm_hidden == vk::k_llm_hidden &&
                     cfg.pos_grid == vk::k_pos_grid,
                 "vit_merger: unsupported vision geometry");
}

void pack_patch_embed(const checkpoint::Bundle& b, std::byte* dst) {
    constexpr std::size_t k_elems =
        static_cast<std::size_t>(vk::k_hidden) * static_cast<std::size_t>(vk::k_patch_dim);
    auto* out = reinterpret_cast<uint16_t*>(dst);
    if (const auto* t0 = b.find("v.patch_embd.weight")) {
        const std::vector<float> w0 = model::read_tensor_f32(b, *t0);
        SEPPIA_CHECK(w0.size() == k_elems, "vit_merger: v.patch_embd.weight numel mismatch");
        if (const auto* t1 = b.find("v.patch_embd.weight.1")) {
            const std::vector<float> w1 = model::read_tensor_f32(b, *t1);
            SEPPIA_CHECK(w1.size() == k_elems, "vit_merger: v.patch_embd.weight.1 numel mismatch");
            for (std::size_t i = 0; i < k_elems; ++i) out[i] = f32_to_bf16(w0[i] + w1[i]);
        } else {
            for (std::size_t i = 0; i < k_elems; ++i) out[i] = f32_to_bf16(w0[i]);
        }
        return;
    }
    const auto& st = vh::require_first(
        b, {"model.visual.patch_embed.proj.weight", "visual.patch_embed.proj.weight"}, k_log_pfx);
    const std::vector<float> w = model::read_tensor_f32(b, st);
    SEPPIA_CHECK(w.size() == 2 * k_elems,
                 "vit_merger: patch_embed.proj.weight temporal numel mismatch");
    constexpr std::size_t k_hw = static_cast<std::size_t>(vk::k_patch_px) * vk::k_patch_px;
    for (std::size_t o = 0; o < static_cast<std::size_t>(vk::k_hidden); ++o) {
        for (std::size_t c = 0; c < 3; ++c) {
            const std::size_t src0 = ((o * 3 + c) * 2 + 0) * k_hw;
            const std::size_t src1 = ((o * 3 + c) * 2 + 1) * k_hw;
            const std::size_t dst0 = o * vk::k_patch_dim + c * k_hw;
            for (std::size_t p = 0; p < k_hw; ++p) {
                out[dst0 + p] = f32_to_bf16(w[src0 + p] + w[src1 + p]);
            }
        }
    }
}

std::string detect_hf_visual_prefix(const checkpoint::Bundle& bundle) {
    if (bundle.contains("model.visual.merger.linear_fc2.weight") ||
        bundle.contains("model.visual.patch_embed.proj.weight")) {
        return "model.visual.";
    }
    return "visual.";
}

VitMergerWeights load_vision_weights(const std::filesystem::path& path, gpu::VisionFormat fmt,
                                     bool allow_resident, Stream stream,
                                     const VitMergerConfig& cfg,
                                     std::optional<vision_host::Layout> grant) {
    validate_config(cfg);
    SEPPIA_CHECK(fmt != gpu::VisionFormat::auto_pick,
                 "vit_merger weights: format must be resolved before loading");
    const checkpoint::Bundle bundle(path);
    const std::string vp = detect_hf_visual_prefix(bundle);

    VitMergerWeights w{};
    w.layout = plan_vision_weights(fmt);
    vision_host::verify_layout(w.layout.footprint(), grant);
    w.config = cfg;
    for (int i = 0; i < vk::k_rope_freqs; ++i) {
        w.inv_freq[static_cast<std::size_t>(i)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                           static_cast<double>(2 * i) / static_cast<double>(vk::k_head_dim / 2)));
    }

    std::byte* base = w.storage.alloc_host(
        w.layout.total_bytes, "vit_merger: host weights fell back to pageable", true);

    const bool has_scales = fmt_has_group_scales(w.layout.format);
    const bool has_row_scales = fmt_has_row_scales(w.layout.format);
    const bool has_inv_row_scales = fmt_has_inv_row_scales(w.layout.format);
    constexpr std::size_t k_h = vk::k_hidden;

    auto put_vec = [&](std::byte* dst, std::size_t off,
                       std::initializer_list<std::string_view> names, std::size_t n,
                       std::size_t padded) {
        vh::copy_f32_padded(dst, off, vh::read_f32(bundle, names, n, k_log_pfx), padded);
    };
    auto put_mat = [&](std::byte* dst, std::initializer_list<std::string_view> names,
                       std::size_t sr, std::size_t sc, std::size_t dr, std::size_t dc,
                       std::size_t ow, std::size_t os, std::size_t ors, std::size_t oirs) {
        auto fptr = [&](std::size_t off, bool en) -> float* {
            return en ? reinterpret_cast<float*>(dst + off) : nullptr;
        };
        vh::pack_matrix(bundle, names, sr, sc, dr, dc, w.layout.format, dst + ow, fptr(os, has_scales),
                        fptr(ors, has_row_scales), fptr(oirs, has_inv_row_scales), k_log_pfx);
    };

    std::byte* pb = base + w.layout.prologue_off;
    pack_patch_embed(bundle, pb + w.layout.prologue.patch_w);
    put_vec(pb, w.layout.prologue.patch_b, {vp + "patch_embed.proj.bias", "v.patch_embd.bias"}, k_h, k_h);
    const std::size_t pos_elems = static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h;
    put_vec(pb, w.layout.prologue.pos, {vp + "pos_embed.weight", "v.position_embd.weight"}, pos_elems,
            pos_elems);
    std::memcpy(pb + w.layout.prologue.inv_freq, w.inv_freq.data(), w.inv_freq.size() * sizeof(float));

    auto load_layer = [&](int i) {
        std::byte* lb = base + w.layout.layers_off + static_cast<std::size_t>(i) * w.layout.layer_stride_bytes;
        const std::string sp = vp + "blocks." + std::to_string(i) + ".";
        const std::string gp = "v.blk." + std::to_string(i) + ".";
        put_vec(lb, w.layout.layer.ln1_w, {sp + "norm1.weight", gp + "ln1.weight"}, k_h, k_h);
        put_vec(lb, w.layout.layer.ln1_b, {sp + "norm1.bias", gp + "ln1.bias"}, k_h, k_h);
        put_vec(lb, w.layout.layer.ln2_w, {sp + "norm2.weight", gp + "ln2.weight"}, k_h, k_h);
        put_vec(lb, w.layout.layer.ln2_b, {sp + "norm2.bias", gp + "ln2.bias"}, k_h, k_h);
        put_mat(lb, {sp + "attn.qkv.weight", gp + "attn_qkv.weight"}, 3 * k_h, k_h, 3 * k_h, k_h,
                w.layout.layer.wqkv, w.layout.layer.wqkv_scale, w.layout.layer.wqkv_row_scale,
                w.layout.layer.wqkv_inv_row_scale);
        put_vec(lb, w.layout.layer.bqkv, {sp + "attn.qkv.bias", gp + "attn_qkv.bias"}, 3 * k_h, 3 * k_h);
        put_mat(lb, {sp + "attn.proj.weight", gp + "attn_out.weight"}, k_h, k_h, k_h, k_h,
                w.layout.layer.wo, w.layout.layer.wo_scale, w.layout.layer.wo_row_scale, w.layout.layer.wo_inv_row_scale);
        put_vec(lb, w.layout.layer.bo, {sp + "attn.proj.bias", gp + "attn_out.bias"}, k_h, k_h);
        put_mat(lb, {sp + "mlp.linear_fc1.weight", gp + "ffn_up.weight"}, vk::k_mlp_dim, k_h,
                vk::k_mlp_dim_pad, k_h, w.layout.layer.fc, w.layout.layer.fc_scale, w.layout.layer.fc_row_scale,
                w.layout.layer.fc_inv_row_scale);
        put_vec(lb, w.layout.layer.bfc, {sp + "mlp.linear_fc1.bias", gp + "ffn_up.bias"}, vk::k_mlp_dim,
                vk::k_mlp_dim_pad);
        put_mat(lb, {sp + "mlp.linear_fc2.weight", gp + "ffn_down.weight"}, k_h, vk::k_mlp_dim, k_h,
                vk::k_mlp_dim_pad, w.layout.layer.proj, w.layout.layer.proj_scale, w.layout.layer.proj_row_scale,
                w.layout.layer.proj_inv_row_scale);
        put_vec(lb, w.layout.layer.bproj, {sp + "mlp.linear_fc2.bias", gp + "ffn_down.bias"}, k_h, k_h);
    };

    auto load_epilogue = [&]() {
        std::byte* eb = base + w.layout.epilogue_off;
        put_vec(eb, w.layout.epilogue.post_ln_w, {vp + "merger.norm.weight", "v.post_ln.weight"}, k_h,
                k_h);
        put_vec(eb, w.layout.epilogue.post_ln_b, {vp + "merger.norm.bias", "v.post_ln.bias"}, k_h, k_h);
        put_mat(eb, {vp + "merger.linear_fc1.weight", "mm.0.weight"}, vk::k_merged, vk::k_merged,
                vk::k_merged, vk::k_merged, w.layout.epilogue.proj_in, w.layout.epilogue.proj_in_scale,
                w.layout.epilogue.proj_in_row_scale, w.layout.epilogue.proj_in_inv_row_scale);
        put_vec(eb, w.layout.epilogue.proj_in_bias, {vp + "merger.linear_fc1.bias", "mm.0.bias"},
                vk::k_merged, vk::k_merged);
        put_mat(eb, {vp + "merger.linear_fc2.weight", "mm.2.weight"}, vk::k_llm_hidden,
                vk::k_merged, vk::k_llm_hidden, vk::k_merged, w.layout.epilogue.proj_out,
                w.layout.epilogue.proj_out_scale, w.layout.epilogue.proj_out_row_scale,
                w.layout.epilogue.proj_out_inv_row_scale);
        put_vec(eb, w.layout.epilogue.proj_out_bias, {vp + "merger.linear_fc2.bias", "mm.2.bias"},
                vk::k_llm_hidden, vk::k_llm_hidden);
    };

    vh::run_parallel_load(vk::k_layers, load_layer, load_epilogue);

    if (allow_resident) w.storage.promote_resident(stream);
    return w;
}

}  // namespace

VitMergerEncoder::VitMergerEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                                   const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream,
                                   bool allow_resident, VitMergerConfig cfg,
                                   std::optional<vision_host::Layout> grant)
    : stream_(stream),
      facts_(facts),
      paths_(paths),
      weights_(load_vision_weights(
          path,
          fmt == gpu::VisionFormat::auto_pick
              ? (facts.has_fp8 ? gpu::VisionFormat::fp8 : gpu::VisionFormat::int8)
              : fmt,
          allow_resident, stream, cfg, grant)) {}

void VitMergerEncoder::emit_encode_pass(nn::Ctx& c, const uint8_t* rgb_src, int height_px,
                                        int width_px, uint16_t* out_dev,
                                        vision_host::LayerStreamer* streamer) const {
    const VitMergerWeights& w = weights_;
    const int rows = math::ceil_div(height_px, vk::k_tile_px);
    const int cols = math::ceil_div(width_px, vk::k_tile_px);
    const int n_tiles = rows * cols;
    const int seq_valid = 4 * n_tiles;
    const int sp = math::align_up(seq_valid, 64);
    const int tiles_padded = padded_tokens(n_tiles);
    const int ck = std::min(sp, vk::k_token_chunk);
    const int merge_ck = std::min(tiles_padded, vk::k_token_chunk / 4);
    const bool has_scales = fmt_has_group_scales(w.layout.format);
    const bool has_row_scales = fmt_has_row_scales(w.layout.format);
    const bool has_inv_row_scales = fmt_has_inv_row_scales(w.layout.format);
    const bool use_fp8 = has_row_scales && facts_.has_fp8;
    const bool need_w_scratch =
        (w.layout.format != gpu::VisionFormat::bf16) &&
        !(w.layout.format == gpu::VisionFormat::fp8 && facts_.has_fp8);
    const bool resident = w.is_resident();
    const vh::StagePlan stage_plan = w.layout.stage();
    const std::size_t stage_bytes = resident ? 0 : stage_plan.total_bytes;
    const std::size_t rgb_bytes = static_cast<std::size_t>(height_px) * width_px * 3;

    auto inv_freq_buf = resident ? nn::Tensor<float>{} : c.alloc<float>(1, vk::k_rope_freqs);
    const float* inv_freq_ptr =
        resident
            ? reinterpret_cast<const float*>(w.storage.resident_base() + w.layout.prologue_off +
                                             w.layout.prologue.inv_freq)
            : inv_freq_buf.data;
    auto h = c.alloc<float>(sp, vk::k_hidden);
    auto stage_ws = resident ? nn::Workspace{} : c.alloc_ws(stage_bytes);
    auto blas_ws = c.alloc_ws(vh::k_blas_ws_bytes);
    const std::size_t gemm_elems = std::max({
        static_cast<std::size_t>(ck) * vk::k_mlp_dim_pad,
        static_cast<std::size_t>(sp) * vk::k_hidden,
        static_cast<std::size_t>(merge_ck) * vk::k_merged,
    });
    auto gemm_f32 = c.alloc<float>(1, static_cast<int>(gemm_elems));
    auto w_bf16 = need_w_scratch
                      ? c.alloc<uint16_t>(vk::k_merged, vk::k_merged)
                      : nn::Tensor<uint16_t>{};

    const vh::StageBuffer stage{
        resident ? nullptr : static_cast<std::byte*>(stage_ws.data),
        stage_plan.slot_stride_bytes,
        stage_ws.bytes,
    };

    vk::BlasScratch blas{};
    blas.workspace = blas_ws.data;
    blas.workspace_bytes = blas_ws.bytes;
    blas.gemm_path = paths_.prefill_gemm;
    blas.sms = facts_.sms;
    blas.has_fp8 = facts_.has_fp8;

    {
        auto pro = c.scope();
        auto pixels = c.alloc<uint8_t>(height_px, width_px * 3);
        auto patches_bf16 = c.alloc<uint16_t>(sp, vk::k_patch_dim);
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(pixels.data, rgb_src, rgb_bytes, cudaMemcpyHostToDevice,
                                       c.stream));
            const auto pro_lease = streamer->begin_prologue_and_layer0(
                w.storage, stage, w.layout.prologue_off, w.layout.prologue_bytes, w.layout.layers_off,
                w.layout.layer_stride_bytes, vk::k_layers, c.stream);

            const std::byte* pb = pro_lease.data();
            if (!resident) {
                CUDA_CHECK(cudaMemcpyAsync(inv_freq_buf.data, pb + w.layout.prologue.inv_freq,
                                           vk::k_rope_freqs * sizeof(float),
                                           cudaMemcpyDeviceToDevice, c.stream));
            }
            const auto* patch_w = reinterpret_cast<const uint16_t*>(pb + w.layout.prologue.patch_w);
            const auto* patch_b = reinterpret_cast<const float*>(pb + w.layout.prologue.patch_b);
            const auto* pos = reinterpret_cast<const float*>(pb + w.layout.prologue.pos);

            vk::patchify(pixels.data, height_px, width_px, rows, cols, patches_bf16.data, sp,
                         c.stream);
            vk::gemm_bf16(patches_bf16.data, vk::k_patch_dim, patch_w, vk::k_patch_dim,
                          gemm_f32.data, vk::k_hidden, true, sp, vk::k_hidden, vk::k_patch_dim,
                          blas, c.stream);
            vk::embed_assemble(gemm_f32.data, patch_b, pos, rows, cols, h.data, sp, c.stream);
        }
    }

    {
        auto layers_scope = c.scope();
        auto xb_bf16 = c.alloc<uint16_t>(ck, vk::k_hidden);
        auto x_fp8 = use_fp8 ? c.alloc<uint8_t>(ck, vk::k_mlp_dim_pad) : nn::Tensor<uint8_t>{};
        auto x_scale = use_fp8 ? c.alloc<float>(ck, 1) : nn::Tensor<float>{};
        auto qkv = c.alloc<uint16_t>(3 * vk::k_heads * sp, vk::k_head_dim_pad);
        auto attn_bf16 = c.alloc<uint16_t>(sp, vk::k_hidden);
        auto act_bf16 = c.alloc<uint16_t>(ck, vk::k_mlp_dim_pad);
        if (!c.is_measuring()) {
            uint16_t* q = qkv.data;
            uint16_t* k =
                q + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim_pad;
            uint16_t* v =
                k + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim_pad;

            for (int i = 0; i < vk::k_layers; ++i) {
                const auto layer_lease = streamer->acquire_layer(
                    w.storage, i, vk::k_layers, stage, w.layout.layers_off, w.layout.layer_stride_bytes,
                    c.stream);
                const std::byte* lb = layer_lease.data();
                auto fptr = [&](std::size_t off, bool enabled) -> const float* {
                    return enabled ? reinterpret_cast<const float*>(lb + off) : nullptr;
                };
                vk::AttentionWeights aw{
                    reinterpret_cast<const float*>(lb + w.layout.layer.ln1_w),
                    reinterpret_cast<const float*>(lb + w.layout.layer.ln1_b),
                    lb + w.layout.layer.wqkv,
                    fptr(w.layout.layer.wqkv_scale, has_scales),
                    fptr(w.layout.layer.wqkv_row_scale, has_row_scales),
                    fptr(w.layout.layer.wqkv_inv_row_scale, has_inv_row_scales),
                    reinterpret_cast<const float*>(lb + w.layout.layer.bqkv),
                    lb + w.layout.layer.wo,
                    fptr(w.layout.layer.wo_scale, has_scales),
                    fptr(w.layout.layer.wo_row_scale, has_row_scales),
                    fptr(w.layout.layer.wo_inv_row_scale, has_inv_row_scales),
                    reinterpret_cast<const float*>(lb + w.layout.layer.bo),
                    inv_freq_ptr,
                };
                vk::AttentionScratch as{xb_bf16.data, x_fp8.data, x_scale.data, w_bf16.data,
                                        gemm_f32.data, q, k, v};
                vk::MlpWeights mw{
                    reinterpret_cast<const float*>(lb + w.layout.layer.ln2_w),
                    reinterpret_cast<const float*>(lb + w.layout.layer.ln2_b),
                    lb + w.layout.layer.fc,
                    fptr(w.layout.layer.fc_scale, has_scales),
                    fptr(w.layout.layer.fc_row_scale, has_row_scales),
                    fptr(w.layout.layer.fc_inv_row_scale, has_inv_row_scales),
                    reinterpret_cast<const float*>(lb + w.layout.layer.bfc),
                    lb + w.layout.layer.proj,
                    fptr(w.layout.layer.proj_scale, has_scales),
                    fptr(w.layout.layer.proj_row_scale, has_row_scales),
                    fptr(w.layout.layer.proj_inv_row_scale, has_inv_row_scales),
                    reinterpret_cast<const float*>(lb + w.layout.layer.bproj),
                };
                vk::MlpScratch ms{xb_bf16.data, x_fp8.data, x_scale.data, w_bf16.data,
                                  gemm_f32.data, act_bf16.data};
                vk::layer_block(h.data, rows, cols, sp, w.layout.format, aw, mw, as, ms,
                                attn_bf16.data, blas, c.stream);
            }
        }
    }

    {
        auto ep_scope = c.scope();
        auto in_bf16 = c.alloc<uint16_t>(merge_ck, vk::k_merged);
        auto mid_bf16 = c.alloc<uint16_t>(merge_ck, vk::k_merged);
        auto x_fp8 = use_fp8 ? c.alloc<uint8_t>(merge_ck, vk::k_merged) : nn::Tensor<uint8_t>{};
        auto x_scale = use_fp8 ? c.alloc<float>(merge_ck, 1) : nn::Tensor<float>{};

        if (!c.is_measuring()) {
            const auto ep_lease = streamer->acquire_epilogue(
                w.storage, stage, w.layout.epilogue_off, w.layout.epilogue_bytes, c.stream);
            const std::byte* eb = ep_lease.data();
            auto fptr = [&](std::size_t off, bool enabled) -> const float* {
                return enabled ? reinterpret_cast<const float*>(eb + off) : nullptr;
            };
            vk::MergeWeights mgw{
                reinterpret_cast<const float*>(eb + w.layout.epilogue.post_ln_w),
                reinterpret_cast<const float*>(eb + w.layout.epilogue.post_ln_b),
                eb + w.layout.epilogue.proj_in,
                fptr(w.layout.epilogue.proj_in_scale, has_scales),
                fptr(w.layout.epilogue.proj_in_row_scale, has_row_scales),
                fptr(w.layout.epilogue.proj_in_inv_row_scale, has_inv_row_scales),
                reinterpret_cast<const float*>(eb + w.layout.epilogue.proj_in_bias),
                eb + w.layout.epilogue.proj_out,
                fptr(w.layout.epilogue.proj_out_scale, has_scales),
                fptr(w.layout.epilogue.proj_out_row_scale, has_row_scales),
                fptr(w.layout.epilogue.proj_out_inv_row_scale, has_inv_row_scales),
                reinterpret_cast<const float*>(eb + w.layout.epilogue.proj_out_bias),
            };
            vk::MergeScratch mgs{in_bf16.data, x_fp8.data, x_scale.data, w_bf16.data,
                                 gemm_f32.data, mid_bf16.data};
            vk::merge_project(h.data, n_tiles, tiles_padded, w.layout.format, mgw, mgs, out_dev, blas,
                              c.stream);
        }
    }
}

std::size_t VitMergerEncoder::measure_encode_scratch_bytes(int height_px, int width_px) const {
    if (height_px <= 0 || width_px <= 0) return 0;
    nn::Ctx m = nn::Ctx::measure();
    emit_encode_pass(m, nullptr, height_px, width_px, nullptr, nullptr);
    const std::size_t need = m.total_bytes();
    if (weights_.is_resident() && work_.bytes() >= need) return 0;
    return need;
}

cuda::DeviceBuffer VitMergerEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "vision::VitMergerEncoder::encode: invalid image");
    const auto t0 = std::chrono::steady_clock::now();
    const int rows = math::ceil_div(height_px, vk::k_tile_px);
    const int cols = math::ceil_div(width_px, vk::k_tile_px);
    const int tiles_padded = padded_tokens(rows * cols);
    const bool resident = weights_.is_resident();

    const std::size_t rgb_bytes = static_cast<std::size_t>(height_px) * width_px * 3;
    const uint8_t* rgb_src = rgb;
    if (rgb_stage_.bytes() < rgb_bytes) {
        if (auto pinned = cuda::try_pin(rgb_bytes)) rgb_stage_ = std::move(*pinned);
    }
    if (rgb_stage_.bytes() >= rgb_bytes) {
        std::memcpy(rgb_stage_.data(), rgb, rgb_bytes);
        rgb_src = reinterpret_cast<const uint8_t*>(rgb_stage_.data());
    }

    cuda::DeviceBuffer out(static_cast<std::size_t>(tiles_padded) * vk::k_llm_hidden *
                           sizeof(uint16_t));

    nn::Ctx m = nn::Ctx::measure();
    emit_encode_pass(m, nullptr, height_px, width_px, nullptr, nullptr);
    cuda::DeviceBuffer local_work;
    void* work_ptr = nullptr;
    std::size_t work_bytes = 0;
    if (resident) {
        if (work_.bytes() < m.total_bytes()) work_ = cuda::DeviceBuffer(m.total_bytes());
        work_ptr = work_.data();
        work_bytes = work_.bytes();
    } else {
        local_work = cuda::DeviceBuffer(m.total_bytes());
        work_ptr = local_work.data();
        work_bytes = local_work.bytes();
    }
    nn::Ctx c = nn::Ctx::over(work_ptr, work_bytes, stream_);
    emit_encode_pass(c, rgb_src, height_px, width_px, static_cast<uint16_t*>(out.data()),
                     &streamer_);
    cuda::sync_setup(stream_);
    last_encode_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace seppia::models::vision
