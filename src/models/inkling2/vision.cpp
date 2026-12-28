#include "core/os.h"
#include "models/inkling2/vision.h"

#include "cuda/check.h"
#include "core/bump.h"
#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "core/math.h"
#include "models/inkling2/arch.h"
#include "nn/ctx.h"
#include "nn/norm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace vk = seppia::models::inkling2::kernels;
namespace vh = vision;

constexpr const char* k_log_pfx = "vision weights";

void pack_mat(const weights::checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
              std::size_t rows, std::size_t cols, weights::QuantFormat fmt, std::byte* dst_w,
              float* dst_scale) {
    vh::pack_matrix(b, names, rows, cols, rows, cols, fmt, dst_w, dst_scale, nullptr, nullptr,
                    k_log_pfx);
}

VisionWeights load_vision_weights(const std::filesystem::path& path, weights::QuantFormat fmt,
                                  std::optional<vision::Layout> grant, int llm_hidden) {
    SEPPIA_CHECK(weights::has_cap(fmt, weights::QuantCap::vision),
                 "load_vision_weights: unsupported vision format");
    const weights::checkpoint::Bundle bundle(path);
    if (vh::find_first(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight",
                                "mm.2.weight"}) == nullptr) {
        throw std::runtime_error("vision weights: no vision tower in " + os::path_utf8(path));
    }

    const std::optional<VisionArch> va_opt = detect_vision_arch(bundle, llm_hidden);
    SEPPIA_CHECK(va_opt.has_value(),
                 "vision weights: incompatible vision tower in " + os::path_utf8(path));
    const VisionArch va = *va_opt;
    const std::size_t vh_dim = static_cast<std::size_t>(va.hidden);
    const std::size_t vm_dim = static_cast<std::size_t>(va.mlp_dim);
    const std::size_t vmg = static_cast<std::size_t>(va.merged);
    VisionWeights w{};
    w.arch = va;
    w.layout = plan_vision_weights(fmt, va);
    vision::verify_layout(w.layout.tower.footprint(), grant);
    SEPPIA_CHECK(w.layout.tower.prologue_bytes <= w.layout.tower.stage().slot_stride_bytes,
                 "vision weights: prologue exceeds staging slot");

    std::byte* base = w.storage.alloc_host(w.layout.tower.total_bytes,
                                           "inkling2 vision: host weights fell back to pageable");

    for (int i = 0; i < va.rope_freqs; ++i) {
        w.inv_freq[static_cast<std::size_t>(i)] =
            1.0f / std::pow(10000.0f, static_cast<float>(2 * i) /
                                          static_cast<float>(2 * va.rope_freqs));
    }

    auto read_vec = [&](std::initializer_list<std::string_view> names, std::size_t n) {
        return vh::read_f32(bundle, names, n, k_log_pfx);
    };
    auto put_vec = [&](std::byte* dst, std::size_t off,
                       std::initializer_list<std::string_view> names, std::size_t n) {
        vh::copy_f32_padded(dst, off, read_vec(names, n), n);
    };

    std::byte* pro_base = base + w.layout.tower.prologue_off;
    pack_mat(bundle,
             {"model.visual.backbone.embeddings.patch_embedding.weight", "v.patch_embd.weight"},
             vh_dim, static_cast<std::size_t>(va.patch_dim), weights::QuantFormat::bf16,
             pro_base + w.layout.prologue.patch_w, nullptr);
    put_vec(pro_base, w.layout.prologue.pos,
            {"model.visual.backbone.embeddings.position_embedding", "v.position_embd.weight",
             "v.position_embd"},
            static_cast<std::size_t>(va.pos_grid) * static_cast<std::size_t>(va.pos_grid) * vh_dim);
    std::vector<float> cls =
        read_vec({"model.visual.backbone.embeddings.class_embedding", "v.class_embd"}, vh_dim);
    const std::vector<float> cls_pos = read_vec(
        {"model.visual.backbone.embeddings.cls_position_embedding", "v.cls_position_embd"}, vh_dim);
    for (std::size_t c = 0; c < vh_dim; ++c) cls[c] += cls_pos[c];
    vh::copy_f32_padded(pro_base, w.layout.prologue.cls, cls, vh_dim);
    put_vec(pro_base, w.layout.prologue.ln_pre_w,
            {"model.visual.backbone.ln_pre.weight", "v.pre_ln.weight"}, vh_dim);
    put_vec(pro_base, w.layout.prologue.ln_pre_b,
            {"model.visual.backbone.ln_pre.bias", "v.pre_ln.bias"}, vh_dim);

    const bool has_scales = (w.layout.tower.format != weights::QuantFormat::bf16);
    const std::size_t eb =
        (w.layout.tower.format == weights::QuantFormat::bf16) ? sizeof(uint16_t) : 1;

    auto load_layer = [&](int i) {
        std::byte* lb = base + w.layout.tower.layers_off +
                        static_cast<std::size_t>(i) * w.layout.tower.layer_stride_bytes;
        const std::string sp = "model.visual.backbone.layers." + std::to_string(i) + ".";
        const std::string gp = "v.blk." + std::to_string(i) + ".";
        auto sc_ptr = [&](std::size_t off) -> float* {
            return has_scales ? reinterpret_cast<float*>(lb + off) : nullptr;
        };

        put_vec(lb, w.layout.layer.ln1_w, {sp + "ln_1.weight", gp + "ln1.weight"}, vh_dim);
        put_vec(lb, w.layout.layer.ln1_b, {sp + "ln_1.bias", gp + "ln1.bias"}, vh_dim);
        put_vec(lb, w.layout.layer.ln2_w, {sp + "ln_2.weight", gp + "ln2.weight"}, vh_dim);
        put_vec(lb, w.layout.layer.ln2_b, {sp + "ln_2.bias", gp + "ln2.bias"}, vh_dim);
        put_vec(lb, w.layout.layer.ls1, {sp + "ls_1.gamma", gp + "ls1.gamma", gp + "ls_1.gamma"}, vh_dim);
        put_vec(lb, w.layout.layer.ls2, {sp + "ls_2.gamma", gp + "ls2.gamma", gp + "ls_2.gamma"}, vh_dim);

        std::vector<float> bqkv;
        bqkv.reserve(3 * vh_dim);
        const std::array<std::pair<const char*, const char*>, 3> qkv_names = {
            std::pair{"q_proj", "attn_q"},
            std::pair{"k_proj", "attn_k"},
            std::pair{"v_proj", "attn_v"},
        };
        float* wqkv_s = sc_ptr(w.layout.layer.wqkv_scale);
        for (int part = 0; part < 3; ++part) {
            const auto [sn, gn] = qkv_names[static_cast<std::size_t>(part)];
            pack_mat(bundle, {sp + "self_attn." + sn + ".weight", gp + gn + ".weight"}, vh_dim,
                     vh_dim, w.layout.tower.format,
                     lb + w.layout.layer.wqkv + static_cast<std::size_t>(part) * vh_dim * vh_dim * eb,
                     wqkv_s ? wqkv_s + static_cast<std::size_t>(part) * vh_dim *
                                           (vh_dim / static_cast<std::size_t>(va.weight_group))
                            : nullptr);
            const std::vector<float> b =
                read_vec({sp + "self_attn." + sn + ".bias", gp + gn + ".bias"}, vh_dim);
            bqkv.insert(bqkv.end(), b.begin(), b.end());
        }
        vh::copy_f32_padded(lb, w.layout.layer.bqkv, bqkv, 3 * vh_dim);

        pack_mat(bundle, {sp + "self_attn.out_proj.weight", gp + "attn_out.weight"}, vh_dim, vh_dim,
                 w.layout.tower.format, lb + w.layout.layer.wo, sc_ptr(w.layout.layer.wo_scale));
        put_vec(lb, w.layout.layer.bo, {sp + "self_attn.out_proj.bias", gp + "attn_out.bias"},
                vh_dim);
        pack_mat(bundle, {sp + "mlp.c_fc.weight", gp + "ffn_up.weight"}, vm_dim, vh_dim,
                 w.layout.tower.format, lb + w.layout.layer.fc, sc_ptr(w.layout.layer.fc_scale));
        put_vec(lb, w.layout.layer.bfc, {sp + "mlp.c_fc.bias", gp + "ffn_up.bias"}, vm_dim);
        pack_mat(bundle, {sp + "mlp.c_proj.weight", gp + "ffn_down.weight"}, vh_dim, vm_dim,
                 w.layout.tower.format, lb + w.layout.layer.proj,
                 sc_ptr(w.layout.layer.proj_scale));
        put_vec(lb, w.layout.layer.bproj, {sp + "mlp.c_proj.bias", gp + "ffn_down.bias"}, vh_dim);
    };

    auto load_epilogue = [&]() {
        std::byte* eb_ptr = base + w.layout.tower.epilogue_off;
        pack_mat(bundle, {"model.visual.proj_in.weight", "mm.proj_in.weight", "mm.0.weight"}, vmg,
                 vmg, w.layout.tower.format, eb_ptr + w.layout.epilogue.proj_in,
                 has_scales ? reinterpret_cast<float*>(eb_ptr + w.layout.epilogue.proj_in_scale)
                            : nullptr);
        pack_mat(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight", "mm.2.weight"},
                 static_cast<std::size_t>(va.llm_hidden), vmg, w.layout.tower.format,
                 eb_ptr + w.layout.epilogue.proj_out,
                 has_scales ? reinterpret_cast<float*>(eb_ptr + w.layout.epilogue.proj_out_scale)
                            : nullptr);
    };

    vh::run_parallel_load(va.layers, load_layer, load_epilogue);
    return w;
}

}  // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                             const gpu::Paths& paths, std::optional<weights::QuantFormat> fmt,
                             Stream stream, bool allow_resident,
                             std::optional<vision::Layout> grant, int llm_hidden)
    : stream_(stream),
      facts_(facts),
      paths_(paths),
      weights_(load_vision_weights(path, fmt.value_or(weights::QuantFormat::int8), grant,
                                   llm_hidden)) {
    if (allow_resident) weights_.storage.promote_resident(stream_);
}

std::size_t VisionEncoder::emit_encode_pass(nn::Ctx& c, const uint8_t* rgb_src, int height_px,
                                     int width_px, uint16_t* out_dev,
                                     vision::LayerStreamer* streamer) const {
    const VisionWeights& w = weights_;
    const VisionArch& va = w.arch;
    const auto [rows, cols, n_tiles, sp, tiles_padded] =
        vh::tile_grid(height_px, width_px, va.tile_px(), true);
    (void)vh::area(sp, va.hidden);
    const int ck = std::min(std::max(sp, tiles_padded), vk::k_vis_token_chunk);
    const bool has_scales = (w.layout.tower.format != weights::QuantFormat::bf16);
    const vh::StagePlan stage_plan = w.layout.tower.stage();
    const int max_act_cols = std::max(va.mlp_dim, va.merged);
    const std::size_t w_tmp_elems = std::max({
        static_cast<std::size_t>(va.mlp_dim) * static_cast<std::size_t>(va.hidden),
        static_cast<std::size_t>(3 * va.hidden) * static_cast<std::size_t>(va.hidden),
        static_cast<std::size_t>(std::min(vk::k_vis_merge_n_chunk, va.merged)) *
            static_cast<std::size_t>(va.merged),
        static_cast<std::size_t>(std::min(vk::k_vis_merge_n_chunk, va.llm_hidden)) *
            static_cast<std::size_t>(va.merged),
    });

    auto inv_freq = c.alloc<float>(1, vk::k_vis_rope_freqs);
    auto h = c.alloc<float>(sp, va.hidden);
    auto stage_ws = w.storage.is_resident() ? nn::Workspace{} : c.alloc_ws(stage_plan.total_bytes);
    auto blas_ws = c.alloc_ws(vh::k_blas_ws_bytes);
    auto gemm_f32 = c.alloc<float>(
        1, vh::dimension(std::max({static_cast<std::size_t>(ck) * max_act_cols,
                                   static_cast<std::size_t>(ck) * 3u * va.hidden,
                                   static_cast<std::size_t>(sp) * va.hidden})));
    auto w_bf16 = has_scales ? c.alloc<uint16_t>(1, vh::dimension(w_tmp_elems))
                             : nn::Tensor<uint16_t>{};

    const vh::StageBuffer stage{
        static_cast<std::byte*>(stage_ws.data),
        stage_plan.slot_stride_bytes,
        stage_ws.bytes,
    };

    vk::BlasScratch blas{};
    blas.workspace = blas_ws.data;
    blas.workspace_bytes = blas_ws.bytes;
    blas.gemm_path = paths_.prefill_gemm;
    blas.sms = facts_.sms;

    {
        auto pro = c.scope();
        auto pixels = c.alloc<uint8_t>(height_px, width_px * 3);
        auto patch_buf = c.alloc<uint16_t>(sp, va.patch_dim);
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(inv_freq.data, w.inv_freq.data(),
                                       w.inv_freq.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(pixels.data, rgb_src,
                                       static_cast<std::size_t>(height_px) * width_px * 3,
                                       cudaMemcpyHostToDevice, c.stream));
            const auto pro_lease = streamer->start_prologue_and_layer0(
                w.storage, stage, w.layout.tower.prologue_off, w.layout.tower.prologue_bytes,
                w.layout.tower.layers_off, w.layout.tower.layer_stride_bytes, va.layers, c.stream);
            const std::byte* pb = pro_lease.data();

            const auto* patch_w = reinterpret_cast<const uint16_t*>(pb + w.layout.prologue.patch_w);
            const auto* pos = reinterpret_cast<const float*>(pb + w.layout.prologue.pos);
            const auto* cls = reinterpret_cast<const float*>(pb + w.layout.prologue.cls);
            const auto* ln_pre_w = reinterpret_cast<const float*>(pb + w.layout.prologue.ln_pre_w);
            const auto* ln_pre_b = reinterpret_cast<const float*>(pb + w.layout.prologue.ln_pre_b);

            vk::patchify(pixels.data, height_px, width_px, rows, cols, patch_buf.data, sp,
                         c.stream);
            vk::gemm_bf16(patch_buf.data, va.patch_dim, patch_w, va.patch_dim,
                          gemm_f32.data, va.hidden, true, sp, va.hidden, va.patch_dim,
                          blas, c.stream);
            vk::embed_assemble(gemm_f32.data, pos, cls, rows, cols, h.data, sp, c.stream, va);
            nn::LayerNorm<float, float> ln_pre{ln_pre_w, ln_pre_b, vk::k_vis_ln_eps};
            ln_pre.forward(c, h, h);
        }
    }

    {
        auto layers_scope = c.scope();
        auto xb_bf16 = c.alloc<uint16_t>(ck, va.hidden);
        auto qkv = c.alloc<uint16_t>(3 * va.heads * sp, va.head_dim);
        auto act_bf16 = c.alloc<uint16_t>(ck, max_act_cols);
        if (!c.is_measuring()) {
            uint16_t* q = qkv.data;
            uint16_t* k = q + static_cast<std::size_t>(va.heads) * sp * va.head_dim;
            uint16_t* v = k + static_cast<std::size_t>(va.heads) * sp * va.head_dim;

            for (int i = 0; i < va.layers; ++i) {
                const auto layer_lease = streamer->acquire_layer(
                    w.storage, i, va.layers, stage, w.layout.tower.layers_off,
                    w.layout.tower.layer_stride_bytes, c.stream);
                const std::byte* lb = layer_lease.data();
                auto sc = [&](std::size_t off) -> const float* {
                    return has_scales ? reinterpret_cast<const float*>(lb + off) : nullptr;
                };
                vk::AttentionWeights aw{
                    .ln_w = reinterpret_cast<const float*>(lb + w.layout.layer.ln1_w),
                    .ln_b = reinterpret_cast<const float*>(lb + w.layout.layer.ln1_b),
                    .wqkv = lb + w.layout.layer.wqkv,
                    .wqkv_scale = sc(w.layout.layer.wqkv_scale),
                    .bqkv = reinterpret_cast<const float*>(lb + w.layout.layer.bqkv),
                    .wo = lb + w.layout.layer.wo,
                    .wo_scale = sc(w.layout.layer.wo_scale),
                    .bo = reinterpret_cast<const float*>(lb + w.layout.layer.bo),
                    .inv_freq = inv_freq.data,
                    .ls_gamma = reinterpret_cast<const float*>(lb + w.layout.layer.ls1),
                };
                vk::AttentionScratch as{
                    .xb_bf16 = xb_bf16.data,
                    .w_bf16 = w_bf16.data,
                    .gemm_f32 = gemm_f32.data,
                    .q_bf16 = q,
                    .k_bf16 = k,
                    .v_bf16 = v,
                };
                vk::attention_block(h.data, rows, cols, sp, w.layout.tower.format, aw, as, blas,
                                    c.stream, va);

                vk::MlpWeights mw{
                    .ln_w = reinterpret_cast<const float*>(lb + w.layout.layer.ln2_w),
                    .ln_b = reinterpret_cast<const float*>(lb + w.layout.layer.ln2_b),
                    .fc = lb + w.layout.layer.fc,
                    .fc_scale = sc(w.layout.layer.fc_scale),
                    .bfc = reinterpret_cast<const float*>(lb + w.layout.layer.bfc),
                    .proj = lb + w.layout.layer.proj,
                    .proj_scale = sc(w.layout.layer.proj_scale),
                    .bproj = reinterpret_cast<const float*>(lb + w.layout.layer.bproj),
                    .ls_gamma = reinterpret_cast<const float*>(lb + w.layout.layer.ls2),
                };
                vk::MlpScratch ms{
                    .xb_bf16 = xb_bf16.data,
                    .w_bf16 = w_bf16.data,
                    .gemm_f32 = gemm_f32.data,
                    .act_bf16 = act_bf16.data,
                };
                vk::mlp_block(h.data, sp, w.layout.tower.format, mw, ms, blas, c.stream, va);
            }

            {
                const auto ep_lease = streamer->acquire_epilogue(
                    w.storage, stage, w.layout.tower.epilogue_off, w.layout.tower.epilogue_bytes,
                    c.stream);
                const std::byte* eb = ep_lease.data();
                vk::MergeWeights mgw{
                    .proj_in = eb + w.layout.epilogue.proj_in,
                    .proj_in_scale =
                        has_scales ? reinterpret_cast<const float*>(eb + w.layout.epilogue.proj_in_scale)
                                   : nullptr,
                    .proj_out = eb + w.layout.epilogue.proj_out,
                    .proj_out_scale =
                        has_scales ? reinterpret_cast<const float*>(eb + w.layout.epilogue.proj_out_scale)
                                   : nullptr,
                };
                vk::MergeScratch mgs{
                    .in_bf16 = act_bf16.data,
                    .w_bf16 = w_bf16.data,
                    .gemm_f32 = gemm_f32.data,
                    .mid_bf16 = act_bf16.data,
                };
                vk::merge_project(h.data, n_tiles, tiles_padded, w.layout.tower.format, mgw, mgs,
                                  out_dev, blas, c.stream, va);
            }
        }
    }
    return vh::embedding_bytes(tiles_padded, va.llm_hidden);
}

vh::ImageMemory VisionEncoder::measure_image(int height_px, int width_px) const {
    nn::Ctx m = nn::Ctx::measure();
    const auto output = emit_encode_pass(m, nullptr, height_px, width_px, nullptr, nullptr);
    return {output, m.total_bytes()};
}

cuda::DeviceBuffer VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px,
                                         weights::Q8WorkspaceView q8_ws) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "VisionEncoder::encode: invalid image");
    const auto memory = measure_image(height_px, width_px);
    cuda::DeviceBuffer out(memory.output_bytes);
    cuda::DeviceBuffer work(memory.temporary_bytes);
    nn::Ctx c = nn::Ctx::over(work.data(), work.bytes(), stream_, {}, q8_ws);
    emit_encode_pass(c, rgb, height_px, width_px, static_cast<uint16_t*>(out.data()), &streamer_);
    cuda::sync_setup(stream_);
    return out;
}

}
