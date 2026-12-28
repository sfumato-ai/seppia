#include "models/deepseek/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "cuda/check.h"
#include "core/os.h"
#include "vision/image.h"
#include "kernels/blas/blas.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::deepseek {
namespace {

void load_bf16_matrix(const weights::checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                      std::size_t rows, std::size_t cols, std::byte* dst) {
    const std::size_t n = rows * cols;
    const weights::checkpoint::TensorInfo* ti = vision::find_first(b, names);
    if (ti == nullptr) {
        std::memset(dst, 0, n * sizeof(uint16_t));
        return;
    }
    const auto vals = vision::read_f32(b, names, n, "deepseek::vision");
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);
    for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(vals[i]);
}

void load_f32_vec(const weights::checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                  std::size_t n, float fill_val, std::byte* dst) {
    const weights::checkpoint::TensorInfo* ti = vision::find_first(b, names);
    auto* out = reinterpret_cast<float*>(dst);
    if (ti == nullptr) {
        std::fill_n(out, n, fill_val);
        return;
    }
    const auto vals = vision::read_f32(b, names, n, "deepseek::vision");
    std::memcpy(out, vals.data(), n * sizeof(float));
}

}  // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident,
                             std::optional<vision::Layout> grant)
    : cfg_(vcfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    weights::checkpoint::Bundle bundle(path);
    SEPPIA_CHECK(vision::find_first(bundle, {"vision_model.patch_embed.proj.weight",
                                                  "vision_tower.patch_embed.weight",
                                                  "v.patch_embd.weight"}) != nullptr,
                 "deepseek::VisionEncoder: missing vision weights in " + os::path_utf8(path));
    layout_ = plan_vision_weights(cfg_, llm_hidden_);
    const auto& [d, inter, patch_in, merge_in, llm_d] = layout_.dims;
    vision::verify_layout(layout_.tower.footprint(), grant);
    std::byte* host =
        storage_.alloc_host(layout_.tower.total_bytes, "deepseek_vision_unpinned", true);
    load_bf16_matrix(bundle,
                     {"vision_model.patch_embed.proj.weight", "vision_tower.patch_embed.weight",
                      "v.patch_embd.weight"},
                     d, patch_in, host + layout_.tower.prologue_off);

    vision::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            std::byte* lb = host + layout_.tower.layers_off +
                            static_cast<std::size_t>(l) * layout_.tower.layer_stride_bytes;
            const std::string pfx = "vision_model.layers." + std::to_string(l) + ".";
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            load_f32_vec(bundle, {pfx + "norm1.weight", gp + "ln1.weight"}, d, 1.0f,
                         lb + layout_.layer_off.ln1_w);
            load_f32_vec(bundle, {pfx + "norm2.weight", gp + "ln2.weight"}, d, 1.0f,
                         lb + layout_.layer_off.ln2_w);
            load_bf16_matrix(bundle, {pfx + "attn.qkv.weight", gp + "attn_qkv.weight"}, 3u * d, d,
                             lb + layout_.layer_off.wqkv);
            load_bf16_matrix(bundle, {pfx + "attn.proj.weight", gp + "attn_out.weight"}, d, d,
                             lb + layout_.layer_off.wo);
            load_bf16_matrix(bundle, {pfx + "mlp.gate_up_proj.weight", gp + "ffn_gate_up.weight"},
                             2u * inter, d, lb + layout_.layer_off.w_gate_up);
            load_bf16_matrix(bundle, {pfx + "mlp.down_proj.weight", gp + "ffn_down.weight"}, d,
                             inter, lb + layout_.layer_off.w_down);
        },
        [&] {
            std::byte* eb = host + layout_.tower.epilogue_off;
            load_f32_vec(bundle, {"vision_model.post_norm.weight", "v.post_ln.weight"}, d, 1.0f,
                         eb + layout_.epi_off.post_ln_w);
            load_bf16_matrix(bundle, {"aligner.fc1.weight", "mm.0.weight"}, llm_d, merge_in,
                             eb + layout_.epi_off.aligner_fc1);
            load_bf16_matrix(bundle, {"aligner.fc2.weight", "mm.2.weight"}, llm_d, llm_d,
                             eb + layout_.epi_off.aligner_fc2);
            load_bf16_matrix(bundle, {"image_start", "aligner.image_start"}, 1, llm_d,
                             eb + layout_.epi_off.img_start);
            load_bf16_matrix(bundle, {"image_newline", "aligner.image_newline"}, 1, llm_d,
                             eb + layout_.epi_off.img_newline);
            load_bf16_matrix(bundle, {"image_end", "aligner.image_end"}, 1, llm_d,
                             eb + layout_.epi_off.img_end);
        });

    has_weights_ = true;
    if (allow_resident) storage_.promote_resident(stream_);
}

vision::ImageMemory VisionEncoder::measure_image(int height_px, int width_px) const {
    const auto stage = storage_.is_resident() ? 0u : layout_.tower.stage().total_bytes;
    return plan_vision_image(cfg_, llm_hidden_, stage, height_px, width_px).memory;
}

cuda::DeviceBuffer VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr, "deepseek::VisionEncoder::encode: null image");
    const auto stage_plan = layout_.tower.stage();
    const auto stage_bytes = storage_.is_resident() ? 0u : stage_plan.total_bytes;
    const auto plan = plan_vision_image(cfg_, llm_hidden_, stage_bytes, height_px, width_px);
    const int p = cfg_.patch_size;
    const int grid_h = plan.grid_h;
    const int grid_w = plan.grid_w;
    const int n_patches = plan.n_patches;
    const int d = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    const int patch_in = static_cast<int>(layout_.dims.patch_in);
    const int merge_in = static_cast<int>(layout_.dims.merge_in);
    const int merged_toks = plan.merged_tokens;

    cuda::DeviceBuffer workspace(plan.memory.temporary_bytes);
    cuda::DeviceBuffer out_dev(plan.memory.output_bytes);
    auto* base = static_cast<std::byte*>(workspace.data());
    const auto ptr = [base](std::size_t offset) -> void* { return base + offset; };
    const vision::StageBuffer stage{
        stage_bytes ? base + plan.stage : nullptr, stage_plan.slot_stride_bytes, stage_bytes,
    };
    void* blas = ptr(plan.blas);
    const auto blas_bytes = vision::k_blas_ws_bytes;
    CUDA_CHECK(cudaMemcpyAsync(ptr(plan.rgb), rgb, static_cast<std::size_t>(height_px) * width_px * 3u,
                               cudaMemcpyHostToDevice, stream_));

    kernels::patchify_rgb_gray_pad(static_cast<const uint8_t*>(ptr(plan.rgb)), height_px, width_px, p,
                              grid_h, grid_w, ptr(plan.patches),
                              static_cast<int32_t*>(ptr(plan.hpos)),
                              static_cast<int32_t*>(ptr(plan.wpos)), stream_);

    {
        const auto pro = streamer_.start_prologue_and_layer0(
            storage_, stage, layout_.tower.prologue_off, layout_.tower.prologue_bytes,
            layout_.tower.layers_off, layout_.tower.layer_stride_bytes, cfg_.num_layers, stream_);
        seppia::kernels::blas::bf16_gemm(ptr(plan.patches), patch_in, pro.data(), patch_in,
                                         ptr(plan.x), d, false, n_patches, d, patch_in, blas,
                                         blas_bytes, stream_, paths_.prefill_gemm, facts_.sms);
    }

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto layer = streamer_.acquire_layer(storage_, l, cfg_.num_layers, stage,
                                                   layout_.tower.layers_off,
                                                   layout_.tower.layer_stride_bytes, stream_);
        const std::byte* lb = layer.data();
        seppia::kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(ptr(plan.x)),
                                reinterpret_cast<const float*>(lb + layout_.layer_off.ln1_w), n_patches, d,
                                cfg_.rms_norm_eps, static_cast<__nv_bfloat16*>(ptr(plan.xn)),
                                stream_);
        seppia::kernels::blas::bf16_gemm(ptr(plan.xn), d, lb + layout_.layer_off.wqkv, d, ptr(plan.qkv), 3 * d,
                                 false, n_patches, 3 * d, d, blas, blas_bytes,
                                 stream_, paths_.prefill_gemm, facts_.sms);

        auto* q_ptr = static_cast<__nv_bfloat16*>(ptr(plan.qkv));
        auto* k_ptr = q_ptr + d;
        auto* v_ptr = q_ptr + 2 * d;
        seppia::kernels::rope::Args2d r2d{};
        r2d.q = q_ptr;
        r2d.k = k_ptr;
        r2d.hpos = static_cast<const int32_t*>(ptr(plan.hpos));
        r2d.wpos = static_cast<const int32_t*>(ptr(plan.wpos));
        r2d.tokens = n_patches;
        r2d.q_heads = cfg_.num_heads;
        r2d.kv_heads = cfg_.num_heads;
        r2d.head_dim = cfg_.head_dim;
        r2d.q_row_stride = 3 * d;
        r2d.k_row_stride = 3 * d;
        r2d.theta = cfg_.rope_theta;
        seppia::kernels::rope::apply_2d_neox(r2d, stream_);

        kernels::vit_attention_bf16(q_ptr, k_ptr, v_ptr, n_patches, cfg_.num_heads, cfg_.head_dim,
                               ptr(plan.attention), stream_);
        seppia::kernels::blas::bf16_gemm(ptr(plan.attention), d, lb + layout_.layer_off.wo, d, ptr(plan.xn), d, false,
                                 n_patches, d, d, blas, blas_bytes, stream_,
                                 paths_.prefill_gemm, facts_.sms);
        seppia::kernels::norm::add_inplace(static_cast<__nv_bfloat16*>(ptr(plan.x)),
                                   static_cast<const __nv_bfloat16*>(ptr(plan.xn)),
                                   static_cast<std::size_t>(n_patches) * d, stream_);

        seppia::kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(ptr(plan.x)),
                                reinterpret_cast<const float*>(lb + layout_.layer_off.ln2_w), n_patches, d,
                                cfg_.rms_norm_eps, static_cast<__nv_bfloat16*>(ptr(plan.xn)),
                                stream_);
        seppia::kernels::blas::bf16_gemm(ptr(plan.xn), d, lb + layout_.layer_off.w_gate_up, d, ptr(plan.gate_up),
                                 2 * inter, false, n_patches, 2 * inter, d, blas,
                                 blas_bytes, stream_, paths_.prefill_gemm, facts_.sms);
        kernels::vit_swiglu_bf16(ptr(plan.gate_up), n_patches, inter, ptr(plan.activation), stream_);
        seppia::kernels::blas::bf16_gemm(ptr(plan.activation), inter, lb + layout_.layer_off.w_down, inter, ptr(plan.xn),
                                 d, false, n_patches, d, inter, blas, blas_bytes,
                                 stream_, paths_.prefill_gemm, facts_.sms);
        seppia::kernels::norm::add_inplace(static_cast<__nv_bfloat16*>(ptr(plan.x)),
                                   static_cast<const __nv_bfloat16*>(ptr(plan.xn)),
                                   static_cast<std::size_t>(n_patches) * d, stream_);
    }

    {
        const auto ep = streamer_.acquire_epilogue(storage_, stage, layout_.tower.epilogue_off,
                                                   layout_.tower.epilogue_bytes, stream_);
        const std::byte* ep_base = ep.data();
        seppia::kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(ptr(plan.x)),
                                reinterpret_cast<const float*>(ep_base + layout_.epi_off.post_ln_w),
                                n_patches, d, cfg_.rms_norm_eps,
                                static_cast<__nv_bfloat16*>(ptr(plan.xn)), stream_);

        kernels::vit_spatial_merge_3x3(ptr(plan.xn), grid_h, grid_w, d, ptr(plan.merged), stream_);
        seppia::kernels::blas::bf16_gemm(ptr(plan.merged), merge_in, ep_base + layout_.epi_off.aligner_fc1,
                                 merge_in, ptr(plan.fc1), llm_hidden_, false, merged_toks,
                                 llm_hidden_, merge_in, blas, blas_bytes, stream_,
                                 paths_.prefill_gemm, facts_.sms);
        kernels::vit_gelu_bf16(ptr(plan.fc1), merged_toks * llm_hidden_, ptr(plan.fc1), stream_);
        seppia::kernels::blas::bf16_gemm(ptr(plan.fc1), llm_hidden_, ep_base + layout_.epi_off.aligner_fc2,
                                 llm_hidden_, ptr(plan.fc2), llm_hidden_, false, merged_toks,
                                 llm_hidden_, llm_hidden_, blas, blas_bytes, stream_,
                                 paths_.prefill_gemm, facts_.sms);
        kernels::vit_pack_image_tokens(ptr(plan.fc2), plan.llm_h, plan.llm_w, llm_hidden_,
                                  ep_base + layout_.epi_off.img_start, ep_base + layout_.epi_off.img_newline,
                                  ep_base + layout_.epi_off.img_end, out_dev.data(), stream_);
    }
    cuda::sync_setup(stream_);
    return out_dev;
}

}  // namespace seppia::models::deepseek
