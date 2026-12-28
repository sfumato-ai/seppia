#include "models/nemochonk/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "vision/image.h"
#include "kernels/blas/blas.h"
#include "kernels/norm/norm.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/probe.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

void load_bf16_matrix(const weights::checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                      std::size_t rows, std::size_t cols, std::byte* dst) {
    const std::size_t n = rows * cols;
    const weights::checkpoint::TensorInfo* ti = vision::find_first(b, names);
    if (ti == nullptr) {
        std::memset(dst, 0, n * sizeof(uint16_t));
        return;
    }
    const auto vals = vision::read_f32(b, names, n, "nemochonk::vision");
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
    const auto vals = vision::read_f32(b, names, n, "nemochonk::vision");
    std::memcpy(out, vals.data(), n * sizeof(float));
}

}  // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident,
                             std::optional<vision::Layout> grant)
    : cfg_(vcfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    weights::checkpoint::Bundle bundle(path);
    if (const weights::gguf::File* gf = bundle.gguf(); gf != nullptr) {
        parse_vision_gguf_metadata(*gf, cfg_);
    }
    layout_ = plan_vision_weights(cfg_, llm_hidden_);
    const auto& [d, inter, patch_in, merge_in, llm_d] = layout_.dims;
    vision::verify_layout(layout_.tower.footprint(), grant);
    std::byte* host =
        storage_.alloc_host(layout_.tower.total_bytes, "nemochonk_vision_unpinned", true);
    load_bf16_matrix(bundle,
                     {"vision_encoder.patch_conv.weight",
                      "mm_embeddings.vision_encoder.patch_conv.weight", "v.patch_embd.weight"},
                     d, patch_in, host + layout_.tower.prologue_off);
    load_f32_vec(bundle,
                 {"vision_encoder.ln_pre.weight", "mm_embeddings.vision_encoder.ln_pre.weight",
                  "v.pre_ln.weight"},
                 d, 1.0f, host + layout_.tower.prologue_off + layout_.ln_pre_off);

    vision::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            std::byte* lb = host + layout_.tower.layers_off +
                            static_cast<std::size_t>(l) * layout_.tower.layer_stride_bytes;
            const std::string p0 = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            const std::string p1 = "mm_embeddings." + p0;
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            load_f32_vec(bundle, {p0 + "attention_norm.weight", p1 + "attention_norm.weight",
                                  gp + "ln1.weight"},
                         d, 1.0f, lb + layout_.layer_off.ln1_w);
            load_f32_vec(bundle, {p0 + "ffn_norm.weight", p1 + "ffn_norm.weight", gp + "ln2.weight"},
                         d, 1.0f, lb + layout_.layer_off.ln2_w);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wq.weight", p1 + "attention.wq.weight",
                              gp + "attn_q.weight"},
                             d, d, lb + layout_.layer_off.wq);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wk.weight", p1 + "attention.wk.weight",
                              gp + "attn_k.weight"},
                             d, d, lb + layout_.layer_off.wk);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wv.weight", p1 + "attention.wv.weight",
                              gp + "attn_v.weight"},
                             d, d, lb + layout_.layer_off.wv);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wo.weight", p1 + "attention.wo.weight",
                              gp + "attn_out.weight"},
                             d, d, lb + layout_.layer_off.wo);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w1.weight", p1 + "feed_forward.w1.weight",
                              gp + "ffn_gate.weight"},
                             inter, d, lb + layout_.layer_off.w_gate);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w3.weight", p1 + "feed_forward.w3.weight",
                              gp + "ffn_up.weight"},
                             inter, d, lb + layout_.layer_off.w_up);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w2.weight", p1 + "feed_forward.w2.weight",
                              gp + "ffn_down.weight"},
                             d, inter, lb + layout_.layer_off.w_down);
        },
        [&] {
            std::byte* eb = host + layout_.tower.epilogue_off;
            load_f32_vec(bundle,
                         {"pre_mm_projector_norm.weight",
                          "mm_embeddings.pre_mm_projector_norm.weight", "v.post_ln.weight",
                          "mm.norm.weight", "mm.input_norm.weight"},
                         d, 1.0f, eb + layout_.epi_off.pre_mm_norm_w);
            load_bf16_matrix(bundle,
                             {"patch_merger.merging_layer.weight",
                              "mm_embeddings.patch_merger.merging_layer.weight",
                              "mm.patch_merger.weight"},
                             d, merge_in, eb + layout_.epi_off.patch_merge_w);
            load_bf16_matrix(bundle,
                             {"vision_language_adapter.w_in.weight",
                              "vision_language_projection.0.weight", "mm.0.weight", "mm.1.weight"},
                             llm_d, d, eb + layout_.epi_off.adapter_in_w);
            load_bf16_matrix(bundle,
                             {"vision_language_adapter.w_out.weight",
                              "vision_language_projection.2.weight", "mm.2.weight"},
                             llm_d, llm_d, eb + layout_.epi_off.adapter_out_w);
        });

    if (allow_resident) {
        storage_.promote_resident(stream_);
    } else {
        perf::state().note("vision_streaming",
                           "nemochonk: Pixtral ViT running in host-streaming mode");
    }
}

namespace {

constexpr int k_vision_mlp_chunk_patches = 2048;

}  // namespace

void VisionEncoder::run_encode_pass(nn::Ctx& c, const vision::EncodeGrid& p,
                                    const float* resized_rgb, std::size_t resized_elems,
                                    void* out_dev, vision::LayerStreamer* streamer) const {
    const int d = cfg_.hidden;
    const int inter = cfg_.ffn_hidden;
    const int merge_in = cfg_.spatial_merge * cfg_.spatial_merge * d;
    const vision::StagePlan stage_plan = layout_.tower.stage();

    const nn::Workspace stage_ws =
        c.alloc_ws(storage_.is_resident() ? 0u : stage_plan.total_bytes);
    const nn::Workspace blas_ws = c.alloc_ws(vision::k_blas_ws_bytes);
    auto x_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
    auto xn_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);

    const vision::StageBuffer stage{
        storage_.is_resident() ? nullptr : static_cast<std::byte*>(stage_ws.data),
        stage_plan.slot_stride_bytes,
        stage_ws.bytes,
    };

    {
        auto pro_scope = c.scope();
        auto rgb_f32_dev = c.alloc<float>(p.target_h * p.target_w, 3);
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(rgb_f32_dev.data, resized_rgb, resized_elems * sizeof(float),
                                       cudaMemcpyHostToDevice, c.stream));
            const auto pro = streamer->start_prologue_and_layer0(
                storage_, stage, layout_.tower.prologue_off, layout_.tower.prologue_bytes,
                layout_.tower.layers_off, layout_.tower.layer_stride_bytes,
                cfg_.num_layers, c.stream);
            kernels::pixtral_patch_conv(rgb_f32_dev.data, pro.data(), xn_dev.data, p.target_h,
                                           p.target_w, cfg_.patch_size, d, true, c.stream);
            seppia::kernels::norm::rms_norm(xn_dev.data,
                                    reinterpret_cast<const float*>(pro.data() + layout_.ln_pre_off),
                                    p.n_patches, d, cfg_.norm_eps, x_dev.data, c.stream);
        }
    }

    const int measure_layers = c.is_measuring() ? std::min(1, cfg_.num_layers) : cfg_.num_layers;
    for (int l = 0; l < measure_layers; ++l) {
        const auto layer =
            c.is_measuring()
                ? vision::LayerStreamer::Pin{}
                : streamer->acquire_layer(storage_, l, cfg_.num_layers, stage,
                                          layout_.tower.layers_off,
                                          layout_.tower.layer_stride_bytes, c.stream);
        const std::byte* lb = layer.data();

        {
            auto attn_scope = c.scope();
            const bool use_fa = kernels::pixtral_vit_attn_fa_supported(cfg_.heads, cfg_.head_dim);
            const int seq_padded =
                use_fa ? kernels::pixtral_vit_attn_fa_seq_padded(p.n_patches) : p.n_patches;
            auto q_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
            auto k_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
            auto v_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
            nn::Tensor<__nv_bfloat16> q_pad{};
            nn::Tensor<__nv_bfloat16> k_pad{};
            nn::Tensor<__nv_bfloat16> v_pad{};
            if (use_fa) {
                q_pad = c.alloc<__nv_bfloat16>(vision::area(cfg_.heads, seq_padded), cfg_.head_dim);
                k_pad = c.alloc<__nv_bfloat16>(vision::area(cfg_.heads, seq_padded), cfg_.head_dim);
                v_pad = c.alloc<__nv_bfloat16>(vision::area(cfg_.heads, seq_padded), cfg_.head_dim);
            }
            auto attn_out = c.alloc<__nv_bfloat16>(seq_padded, d);
            if (!c.is_measuring()) {
                seppia::kernels::norm::rms_norm(x_dev.data,
                                        reinterpret_cast<const float*>(lb + layout_.layer_off.ln1_w),
                                        p.n_patches, d, cfg_.norm_eps, xn_dev.data, c.stream);
                seppia::kernels::blas::bf16_gemm(xn_dev.data, d, lb + layout_.layer_off.wq, d, q_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                seppia::kernels::blas::bf16_gemm(xn_dev.data, d, lb + layout_.layer_off.wk, d, k_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                seppia::kernels::blas::bf16_gemm(xn_dev.data, d, lb + layout_.layer_off.wv, d, v_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                kernels::pixtral_rope_2d_interleaved(q_dev.data, k_dev.data, p.grid_h, p.grid_w,
                                                        cfg_.heads, cfg_.head_dim, cfg_.rope_theta,
                                                        c.stream);
                kernels::pixtral_vit_attn_fa_bf16(q_dev.data, k_dev.data, v_dev.data,
                                                     attn_out.data, q_pad.data, k_pad.data,
                                                     v_pad.data, p.n_patches, seq_padded,
                                                     cfg_.heads, cfg_.head_dim, c.stream);
                seppia::kernels::blas::bf16_gemm(attn_out.data, d, lb + layout_.layer_off.wo, d, xn_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                seppia::kernels::norm::add_inplace(x_dev.data, xn_dev.data,
                                           static_cast<std::size_t>(p.n_patches) * d, c.stream);
            }
        }

        {
            auto mlp_scope = c.scope();
            const int mlp_chunk = std::min(p.n_patches, k_vision_mlp_chunk_patches);
            auto gate_dev = c.alloc<__nv_bfloat16>(mlp_chunk, inter);
            auto up_dev = c.alloc<__nv_bfloat16>(mlp_chunk, inter);
            if (!c.is_measuring()) {
                seppia::kernels::norm::rms_norm(x_dev.data,
                                        reinterpret_cast<const float*>(lb + layout_.layer_off.ln2_w),
                                        p.n_patches, d, cfg_.norm_eps, xn_dev.data, c.stream);
                for (int row = 0; row < p.n_patches; row += mlp_chunk) {
                    const int cur = std::min(mlp_chunk, p.n_patches - row);
                    const std::size_t row_off = static_cast<std::size_t>(row) * d;
                    __nv_bfloat16* const xn_row = xn_dev.data + row_off;
                    seppia::kernels::blas::bf16_gemm(xn_row, d, lb + layout_.layer_off.w_gate, d, gate_dev.data,
                                             inter, false, cur, inter, d, blas_ws.data,
                                             blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                             facts_.sms);
                    seppia::kernels::blas::bf16_gemm(xn_row, d, lb + layout_.layer_off.w_up, d, up_dev.data, inter,
                                             false, cur, inter, d, blas_ws.data, blas_ws.bytes,
                                             c.stream, paths_.prefill_gemm, facts_.sms);
                    seppia::kernels::norm::swiglu_split(gate_dev.data, up_dev.data, gate_dev.data,
                                                static_cast<std::size_t>(cur) * inter, c.stream);
                    seppia::kernels::blas::bf16_gemm(gate_dev.data, inter, lb + layout_.layer_off.w_down, inter,
                                             xn_row, d, false, cur, d, inter, blas_ws.data,
                                             blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                             facts_.sms);
                }
                seppia::kernels::norm::add_inplace(x_dev.data, xn_dev.data,
                                           static_cast<std::size_t>(p.n_patches) * d, c.stream);
            }
        }
    }

    {
        auto epi_scope = c.scope();
        auto merged_dev = c.alloc<__nv_bfloat16>(p.merged_tokens, merge_in);
        auto pm_dev = c.alloc<__nv_bfloat16>(p.merged_tokens, d);
        auto ad1_dev = c.alloc<__nv_bfloat16>(p.merged_tokens, llm_hidden_);
        if (!c.is_measuring()) {
            const auto ep = streamer->acquire_epilogue(storage_, stage, layout_.tower.epilogue_off,
                                                       layout_.tower.epilogue_bytes, c.stream);
            const std::byte* ep_base = ep.data();
            seppia::kernels::norm::rms_norm(
                x_dev.data, reinterpret_cast<const float*>(ep_base + layout_.epi_off.pre_mm_norm_w),
                p.n_patches, d, cfg_.norm_eps, xn_dev.data, c.stream);
            kernels::pixtral_patch_merge_channel_major(xn_dev.data, merged_dev.data, p.grid_h,
                                                          p.grid_w, d, cfg_.spatial_merge,
                                                          c.stream);
            seppia::kernels::blas::bf16_gemm(merged_dev.data, merge_in, ep_base + layout_.epi_off.patch_merge_w,
                                     merge_in, pm_dev.data, d, false, p.merged_tokens, d, merge_in,
                                     blas_ws.data, blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                     facts_.sms);
            seppia::kernels::blas::bf16_gemm(pm_dev.data, d, ep_base + layout_.epi_off.adapter_in_w, d,
                                     ad1_dev.data, llm_hidden_, false, p.merged_tokens, llm_hidden_,
                                     d, blas_ws.data, blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                     facts_.sms);
            if (cfg_.gelu_tanh) {
                seppia::kernels::norm::gelu_tanh(ad1_dev.data,
                                         static_cast<std::size_t>(p.merged_tokens) * llm_hidden_,
                                         c.stream);
            } else {
                seppia::kernels::norm::gelu_exact(ad1_dev.data,
                                          static_cast<std::size_t>(p.merged_tokens) * llm_hidden_,
                                          c.stream);
            }
            seppia::kernels::blas::bf16_gemm(ad1_dev.data, llm_hidden_, ep_base + layout_.epi_off.adapter_out_w,
                                     llm_hidden_, out_dev, llm_hidden_, false, p.merged_tokens,
                                     llm_hidden_, llm_hidden_, blas_ws.data, blas_ws.bytes,
                                     c.stream, paths_.prefill_gemm, facts_.sms);
        }
    }
}

vision::ImageMemory VisionEncoder::measure_image(int height_px, int width_px) const {
    const auto grid = vision::encode_grid(vision_grid_spec(cfg_), height_px, width_px,
                                               cfg_.spatial_merge, cfg_.patch_size);
    return measure_grid(grid);
}

vision::ImageMemory VisionEncoder::measure_grid(const vision::EncodeGrid& grid) const {
    const auto output = vision::embedding_bytes(grid.merged_tokens, llm_hidden_);
    nn::Ctx m = nn::Ctx::measure();
    run_encode_pass(m, grid, nullptr, 0, nullptr, nullptr);
    return {output, m.total_bytes()};
}

vision::EncodedImage VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px,
                                           weights::Q8WorkspaceView q8_ws) {
    SEPPIA_CHECK(rgb != nullptr, "nemochonk::VisionEncoder::encode: null image");
    const auto grid = vision::encode_grid(vision_grid_spec(cfg_), height_px, width_px,
                                          cfg_.spatial_merge, cfg_.patch_size);
    const auto memory = measure_grid(grid);
    const std::vector<float> resized = vision::resize_bicubic_opencv(
        std::span<const uint8_t>(rgb, static_cast<std::size_t>(height_px) * width_px * 3u),
        height_px, width_px, grid.target_h, grid.target_w);
    cuda::DeviceBuffer out(memory.output_bytes);
    cuda::DeviceBuffer work(memory.temporary_bytes);
    nn::Ctx c = nn::Ctx::over(work.data(), work.bytes(), stream_, {}, q8_ws);
    run_encode_pass(c, grid, resized.data(), resized.size(), out.data(), &streamer_);
    cuda::sync_setup(stream_);
    return vision::EncodedImage{
        .embeddings = std::move(out),
        .merged_h = grid.merged_h,
        .merged_w = grid.merged_w,
        .total_tokens = grid.total_tokens,
    };
}

}  // namespace seppia::models::nemochonk
