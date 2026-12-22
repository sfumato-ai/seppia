#include "models/nemochonk/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "image/image.h"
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
#include <vector>

namespace seppia::models::nemochonk {
namespace {

void load_bf16_matrix(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                      std::size_t rows, std::size_t cols, std::byte* dst) {
    const std::size_t n = rows * cols;
    const checkpoint::TensorInfo* ti = vision_host::find_first(b, names);
    if (ti == nullptr) {
        std::memset(dst, 0, n * sizeof(uint16_t));
        return;
    }
    const auto vals = vision_host::read_f32(b, names, n, "nemochonk::vision");
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);
    for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(vals[i]);
}

void load_f32_vec(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                  std::size_t n, float fill_val, std::byte* dst) {
    const checkpoint::TensorInfo* ti = vision_host::find_first(b, names);
    auto* out = reinterpret_cast<float*>(dst);
    if (ti == nullptr) {
        std::fill_n(out, n, fill_val);
        return;
    }
    const auto vals = vision_host::read_f32(b, names, n, "nemochonk::vision");
    std::memcpy(out, vals.data(), n * sizeof(float));
}

}  // namespace

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path) {
    if (model_path.empty()) return std::nullopt;
    std::filesystem::path resolved = model_path;
    try {
        resolved = checkpoint::resolve_model_path(model_path);
    } catch (...) {
    }
    if (has_vision_weights(resolved)) return resolved;
    return find_mmproj_gguf(resolved);
}

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident)
    : cfg_(vcfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    checkpoint::Bundle bundle(path);
    if (const gguf::File* gf = bundle.gguf(); gf != nullptr) {
        parse_vision_gguf_metadata(*gf, cfg_);
    }
    validate_vision_config(cfg_);
    SEPPIA_CHECK(llm_hidden_ > 0, "nemochonk::VisionEncoder: invalid llm_hidden");
    const std::size_t d = static_cast<std::size_t>(cfg_.hidden);
    const std::size_t inter = static_cast<std::size_t>(cfg_.ffn_hidden);
    const std::size_t patch_in = static_cast<std::size_t>(3 * cfg_.patch_size * cfg_.patch_size);
    const std::size_t merge_in =
        static_cast<std::size_t>(cfg_.spatial_merge * cfg_.spatial_merge) * d;
    const std::size_t llm_d = static_cast<std::size_t>(llm_hidden_);

    Bump pro_b;
    (void)vision_host::alloc_off(pro_b, d * patch_in * sizeof(uint16_t));
    ln_pre_off_ = vision_host::alloc_off(pro_b, d * sizeof(float));
    prologue_off_ = 0;
    prologue_bytes_ = pro_b.offset;

    Bump lay_b;
    layer_off_.ln1_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    layer_off_.ln2_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    layer_off_.wq = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.wk = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.wv = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.wo = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.w_gate = vision_host::alloc_off(lay_b, inter * d * sizeof(uint16_t));
    layer_off_.w_up = vision_host::alloc_off(lay_b, inter * d * sizeof(uint16_t));
    layer_off_.w_down = vision_host::alloc_off(lay_b, d * inter * sizeof(uint16_t));
    layers_off_ = prologue_bytes_;
    layer_stride_bytes_ = lay_b.offset;

    Bump ep_b;
    epi_off_.pre_mm_norm_w = vision_host::alloc_off(ep_b, d * sizeof(float));
    epi_off_.patch_merge_w = vision_host::alloc_off(ep_b, d * merge_in * sizeof(uint16_t));
    epi_off_.adapter_in_w = vision_host::alloc_off(ep_b, llm_d * d * sizeof(uint16_t));
    epi_off_.adapter_out_w = vision_host::alloc_off(ep_b, llm_d * llm_d * sizeof(uint16_t));
    epilogue_off_ = layers_off_ + static_cast<std::size_t>(cfg_.num_layers) * layer_stride_bytes_;
    epilogue_bytes_ = ep_b.offset;
    total_bytes_ = epilogue_off_ + epilogue_bytes_;

    std::byte* host = storage_.alloc_host(total_bytes_, "nemochonk_vision_unpinned", true);
    load_bf16_matrix(bundle,
                     {"vision_encoder.patch_conv.weight",
                      "mm_embeddings.vision_encoder.patch_conv.weight", "v.patch_embd.weight"},
                     d, patch_in, host + prologue_off_);
    load_f32_vec(bundle,
                 {"vision_encoder.ln_pre.weight", "mm_embeddings.vision_encoder.ln_pre.weight",
                  "v.pre_ln.weight"},
                 d, 1.0f, host + prologue_off_ + ln_pre_off_);

    vision_host::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            std::byte* lb =
                host + layers_off_ + static_cast<std::size_t>(l) * layer_stride_bytes_;
            const std::string p0 = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            const std::string p1 = "mm_embeddings." + p0;
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            load_f32_vec(bundle, {p0 + "attention_norm.weight", p1 + "attention_norm.weight",
                                  gp + "ln1.weight"},
                         d, 1.0f, lb + layer_off_.ln1_w);
            load_f32_vec(bundle, {p0 + "ffn_norm.weight", p1 + "ffn_norm.weight", gp + "ln2.weight"},
                         d, 1.0f, lb + layer_off_.ln2_w);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wq.weight", p1 + "attention.wq.weight",
                              gp + "attn_q.weight"},
                             d, d, lb + layer_off_.wq);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wk.weight", p1 + "attention.wk.weight",
                              gp + "attn_k.weight"},
                             d, d, lb + layer_off_.wk);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wv.weight", p1 + "attention.wv.weight",
                              gp + "attn_v.weight"},
                             d, d, lb + layer_off_.wv);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wo.weight", p1 + "attention.wo.weight",
                              gp + "attn_out.weight"},
                             d, d, lb + layer_off_.wo);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w1.weight", p1 + "feed_forward.w1.weight",
                              gp + "ffn_gate.weight"},
                             inter, d, lb + layer_off_.w_gate);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w3.weight", p1 + "feed_forward.w3.weight",
                              gp + "ffn_up.weight"},
                             inter, d, lb + layer_off_.w_up);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w2.weight", p1 + "feed_forward.w2.weight",
                              gp + "ffn_down.weight"},
                             d, inter, lb + layer_off_.w_down);
        },
        [&] {
            std::byte* eb = host + epilogue_off_;
            load_f32_vec(bundle,
                         {"pre_mm_projector_norm.weight",
                          "mm_embeddings.pre_mm_projector_norm.weight", "v.post_ln.weight",
                          "mm.norm.weight", "mm.input_norm.weight"},
                         d, 1.0f, eb + epi_off_.pre_mm_norm_w);
            load_bf16_matrix(bundle,
                             {"patch_merger.merging_layer.weight",
                              "mm_embeddings.patch_merger.merging_layer.weight",
                              "mm.patch_merger.weight"},
                             d, merge_in, eb + epi_off_.patch_merge_w);
            load_bf16_matrix(bundle,
                             {"vision_language_adapter.w_in.weight",
                              "vision_language_projection.0.weight", "mm.0.weight", "mm.1.weight"},
                             llm_d, d, eb + epi_off_.adapter_in_w);
            load_bf16_matrix(bundle,
                             {"vision_language_adapter.w_out.weight",
                              "vision_language_projection.2.weight", "mm.2.weight"},
                             llm_d, llm_d, eb + epi_off_.adapter_out_w);
        });

    if (allow_resident) {
        if (!storage_.try_promote_resident(stream_)) {
            perf::state().note("vision_streaming",
                               "nemochonk: Pixtral ViT weights kept in host RAM (streaming mode)");
        }
    } else {
        perf::state().note("vision_streaming",
                           "nemochonk: Pixtral ViT running in host-streaming mode");
    }
}

namespace {

constexpr int k_vision_mlp_chunk_patches = 2048;

struct VisionEncodePlan {
    int merged_h = 0;
    int merged_w = 0;
    int grid_h = 0;
    int grid_w = 0;
    int target_h = 0;
    int target_w = 0;
    int n_patches = 0;
    int merged_tokens = 0;
    int total_tokens = 0;
};

VisionEncodePlan make_encode_plan(const VisionConfig& cfg, int height_px, int width_px) {
    const image::GridSpec gs = vision_grid_spec(cfg);
    const image::GridDims gd = gs.dims(height_px, width_px);
    VisionEncodePlan p{};
    p.merged_h = gd.rows;
    p.merged_w = gd.cols;
    p.grid_h = p.merged_h * cfg.spatial_merge;
    p.grid_w = p.merged_w * cfg.spatial_merge;
    p.target_h = p.grid_h * cfg.patch_size;
    p.target_w = p.grid_w * cfg.patch_size;
    p.n_patches = p.grid_h * p.grid_w;
    p.merged_tokens = p.merged_h * p.merged_w;
    p.total_tokens = gd.tokens;
    return p;
}

}  // namespace

void VisionEncoder::run_encode_pass(nn::Ctx& c, int height_px, int width_px,
                                    const float* resized_rgb, std::size_t resized_elems,
                                    void* out_dev, vision_host::LayerStreamer* streamer) const {
    const VisionEncodePlan p = make_encode_plan(cfg_, height_px, width_px);
    const int d = cfg_.hidden;
    const int inter = cfg_.ffn_hidden;
    const int merge_in = cfg_.spatial_merge * cfg_.spatial_merge * d;
    const vision_host::StagePlan stage_plan =
        vision_host::plan_stage(prologue_bytes_, layer_stride_bytes_, epilogue_bytes_);

    const nn::Workspace stage_ws =
        c.alloc_ws(storage_.is_resident() ? 0u : stage_plan.total_bytes);
    const nn::Workspace blas_ws = c.alloc_ws(vision_host::k_blas_ws_bytes);
    auto x_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
    auto xn_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);

    const vision_host::StageBuffer stage{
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
            const auto pro = streamer->begin_prologue_and_layer0(
                storage_, stage, prologue_off_, prologue_bytes_, layers_off_, layer_stride_bytes_,
                cfg_.num_layers, c.stream);
            kernels_nc::pixtral_patch_conv(rgb_f32_dev.data, pro.data(), xn_dev.data, p.target_h,
                                           p.target_w, cfg_.patch_size, d, true, c.stream);
            kernels::norm::rms_norm(xn_dev.data,
                                    reinterpret_cast<const float*>(pro.data() + ln_pre_off_),
                                    p.n_patches, d, cfg_.norm_eps, x_dev.data, c.stream);
        }
    }

    const int measure_layers = c.is_measuring() ? std::min(1, cfg_.num_layers) : cfg_.num_layers;
    for (int l = 0; l < measure_layers; ++l) {
        const auto layer =
            c.is_measuring()
                ? vision_host::LayerStreamer::Lease{}
                : streamer->acquire_layer(storage_, l, cfg_.num_layers, stage, layers_off_,
                                          layer_stride_bytes_, c.stream);
        const std::byte* lb = layer.data();

        {
            auto attn_scope = c.scope();
            const bool use_fa = kernels_nc::pixtral_vit_attn_fa_supported(cfg_.heads, cfg_.head_dim);
            const int seq_padded =
                use_fa ? kernels_nc::pixtral_vit_attn_fa_seq_padded(p.n_patches) : p.n_patches;
            auto q_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
            auto k_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
            auto v_dev = c.alloc<__nv_bfloat16>(p.n_patches, d);
            nn::Tensor<__nv_bfloat16> q_pad{};
            nn::Tensor<__nv_bfloat16> k_pad{};
            nn::Tensor<__nv_bfloat16> v_pad{};
            if (use_fa) {
                q_pad = c.alloc<__nv_bfloat16>(cfg_.heads * seq_padded, cfg_.head_dim);
                k_pad = c.alloc<__nv_bfloat16>(cfg_.heads * seq_padded, cfg_.head_dim);
                v_pad = c.alloc<__nv_bfloat16>(cfg_.heads * seq_padded, cfg_.head_dim);
            }
            auto attn_out = c.alloc<__nv_bfloat16>(seq_padded, d);
            if (!c.is_measuring()) {
                kernels::norm::rms_norm(x_dev.data,
                                        reinterpret_cast<const float*>(lb + layer_off_.ln1_w),
                                        p.n_patches, d, cfg_.norm_eps, xn_dev.data, c.stream);
                kernels::blas::bf16_gemm(xn_dev.data, d, lb + layer_off_.wq, d, q_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                kernels::blas::bf16_gemm(xn_dev.data, d, lb + layer_off_.wk, d, k_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                kernels::blas::bf16_gemm(xn_dev.data, d, lb + layer_off_.wv, d, v_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                kernels_nc::pixtral_rope_2d_interleaved(q_dev.data, k_dev.data, p.grid_h, p.grid_w,
                                                        cfg_.heads, cfg_.head_dim, cfg_.rope_theta,
                                                        c.stream);
                kernels_nc::pixtral_vit_attn_fa_bf16(q_dev.data, k_dev.data, v_dev.data,
                                                     attn_out.data, q_pad.data, k_pad.data,
                                                     v_pad.data, p.n_patches, seq_padded,
                                                     cfg_.heads, cfg_.head_dim, c.stream);
                kernels::blas::bf16_gemm(attn_out.data, d, lb + layer_off_.wo, d, xn_dev.data, d,
                                         false, p.n_patches, d, d, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths_.prefill_gemm, facts_.sms);
                kernels::norm::add_inplace(x_dev.data, xn_dev.data,
                                           static_cast<std::size_t>(p.n_patches) * d, c.stream);
            }
        }

        {
            auto mlp_scope = c.scope();
            const int mlp_chunk = std::min(p.n_patches, k_vision_mlp_chunk_patches);
            auto gate_dev = c.alloc<__nv_bfloat16>(mlp_chunk, inter);
            auto up_dev = c.alloc<__nv_bfloat16>(mlp_chunk, inter);
            if (!c.is_measuring()) {
                kernels::norm::rms_norm(x_dev.data,
                                        reinterpret_cast<const float*>(lb + layer_off_.ln2_w),
                                        p.n_patches, d, cfg_.norm_eps, xn_dev.data, c.stream);
                for (int row = 0; row < p.n_patches; row += mlp_chunk) {
                    const int cur = std::min(mlp_chunk, p.n_patches - row);
                    const std::size_t row_off = static_cast<std::size_t>(row) * d;
                    __nv_bfloat16* const xn_row = xn_dev.data + row_off;
                    kernels::blas::bf16_gemm(xn_row, d, lb + layer_off_.w_gate, d, gate_dev.data,
                                             inter, false, cur, inter, d, blas_ws.data,
                                             blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                             facts_.sms);
                    kernels::blas::bf16_gemm(xn_row, d, lb + layer_off_.w_up, d, up_dev.data, inter,
                                             false, cur, inter, d, blas_ws.data, blas_ws.bytes,
                                             c.stream, paths_.prefill_gemm, facts_.sms);
                    kernels::norm::swiglu_split(gate_dev.data, up_dev.data, gate_dev.data,
                                                static_cast<std::size_t>(cur) * inter, c.stream);
                    kernels::blas::bf16_gemm(gate_dev.data, inter, lb + layer_off_.w_down, inter,
                                             xn_row, d, false, cur, d, inter, blas_ws.data,
                                             blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                             facts_.sms);
                }
                kernels::norm::add_inplace(x_dev.data, xn_dev.data,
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
            const auto ep = streamer->acquire_epilogue(storage_, stage, epilogue_off_,
                                                       epilogue_bytes_, c.stream);
            const std::byte* ep_base = ep.data();
            kernels::norm::rms_norm(
                x_dev.data, reinterpret_cast<const float*>(ep_base + epi_off_.pre_mm_norm_w),
                p.n_patches, d, cfg_.norm_eps, xn_dev.data, c.stream);
            kernels_nc::pixtral_patch_merge_channel_major(xn_dev.data, merged_dev.data, p.grid_h,
                                                          p.grid_w, d, cfg_.spatial_merge,
                                                          c.stream);
            kernels::blas::bf16_gemm(merged_dev.data, merge_in, ep_base + epi_off_.patch_merge_w,
                                     merge_in, pm_dev.data, d, false, p.merged_tokens, d, merge_in,
                                     blas_ws.data, blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                     facts_.sms);
            kernels::blas::bf16_gemm(pm_dev.data, d, ep_base + epi_off_.adapter_in_w, d,
                                     ad1_dev.data, llm_hidden_, false, p.merged_tokens, llm_hidden_,
                                     d, blas_ws.data, blas_ws.bytes, c.stream, paths_.prefill_gemm,
                                     facts_.sms);
            if (cfg_.gelu_tanh) {
                kernels::norm::gelu_tanh(ad1_dev.data,
                                         static_cast<std::size_t>(p.merged_tokens) * llm_hidden_,
                                         c.stream);
            } else {
                kernels::norm::gelu_exact(ad1_dev.data,
                                          static_cast<std::size_t>(p.merged_tokens) * llm_hidden_,
                                          c.stream);
            }
            kernels::blas::bf16_gemm(ad1_dev.data, llm_hidden_, ep_base + epi_off_.adapter_out_w,
                                     llm_hidden_, out_dev, llm_hidden_, false, p.merged_tokens,
                                     llm_hidden_, llm_hidden_, blas_ws.data, blas_ws.bytes,
                                     c.stream, paths_.prefill_gemm, facts_.sms);
        }
    }
}

std::size_t VisionEncoder::measure_encode_scratch_bytes(int height_px, int width_px) const {
    SEPPIA_CHECK(height_px > 0 && width_px > 0,
                 "nemochonk::VisionEncoder::measure_encode_scratch_bytes: invalid dimensions");
    nn::Ctx m = nn::Ctx::measure();
    run_encode_pass(m, height_px, width_px, nullptr, 0, nullptr, nullptr);
    return m.total_bytes();
}

EncodedVisionImage VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "nemochonk::VisionEncoder::encode: invalid image dimensions");
    const VisionEncodePlan p = make_encode_plan(cfg_, height_px, width_px);

    const std::vector<float> resized = image::resize_bicubic_opencv(
        std::span<const uint8_t>(rgb, static_cast<std::size_t>(height_px) *
                                          static_cast<std::size_t>(width_px) * 3u),
        height_px, width_px, p.target_h, p.target_w);

    cuda::DeviceBuffer out_dev(static_cast<std::size_t>(p.merged_tokens) *
                               static_cast<std::size_t>(llm_hidden_) * sizeof(uint16_t));

    const std::size_t work_bytes = measure_encode_scratch_bytes(height_px, width_px);
    cuda::DeviceBuffer work(work_bytes);
    nn::Ctx c = nn::Ctx::over(work.data(), work.bytes(), static_cast<cudaStream_t>(stream_));
    run_encode_pass(c, height_px, width_px, resized.data(), resized.size(), out_dev.data(),
                    &streamer_);
    cuda::sync_setup(stream_);

    return EncodedVisionImage{
        .patch_embeddings = std::move(out_dev),
        .merged_h = p.merged_h,
        .merged_w = p.merged_w,
        .total_tokens = p.total_tokens,
    };
}

}  // namespace seppia::models::nemochonk
