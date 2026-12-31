#include "models/muse_glimmer/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "models/common/footprint.h"
#include "weights/bundle.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/names.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

constexpr int k_mlp_tile_rows = 2048;

double lanczos3(double x) noexcept {
    const double ax = std::abs(x);
    if (ax < 1e-12) return 1.0;
    if (ax >= 3.0) return 0.0;
    const double px = std::numbers::pi * ax;
    return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
}

struct Tap1D {
    int start = 0;
    int count = 0;
    std::size_t w_off = 0;
};

struct Filter1D {
    std::vector<Tap1D> taps;
    std::vector<float> weights;
};

Filter1D build_lanczos3_filter(int src_len, int dst_len) {
    Filter1D f;
    f.taps.resize(static_cast<std::size_t>(dst_len));
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = std::max(scale, 1.0);
    const double support = 3.0 * filter_scale;
    const double inv_fs = 1.0 / filter_scale;
    f.weights.reserve(static_cast<std::size_t>(dst_len) *
                      static_cast<std::size_t>(std::ceil(2.0 * support) + 2.0));

    std::vector<double> tmp;
    for (int o = 0; o < dst_len; ++o) {
        const double center = (static_cast<double>(o) + 0.5) * scale;
        const int x0 = std::max(0, static_cast<int>(std::floor(center - support + 0.5)));
        const int x1 = std::min(src_len, static_cast<int>(std::floor(center + support + 0.5)));
        const int cnt = std::max(1, x1 - x0);
        const int start = std::min(x0, src_len - 1);
        tmp.resize(static_cast<std::size_t>(cnt));
        double sum = 0.0;
        for (int i = 0; i < cnt; ++i) {
            const double d = ((static_cast<double>(start + i) + 0.5) - center) * inv_fs;
            const double w = lanczos3(d);
            tmp[static_cast<std::size_t>(i)] = w;
            sum += w;
        }
        const double inv_sum = (std::abs(sum) > 1e-12) ? (1.0 / sum) : 1.0;
        const std::size_t w_off = f.weights.size();
        for (int i = 0; i < cnt; ++i) {
            f.weights.push_back(static_cast<float>(tmp[static_cast<std::size_t>(i)] * inv_sum));
        }
        f.taps[static_cast<std::size_t>(o)] = Tap1D{start, cnt, w_off};
    }
    return f;
}

std::vector<float> resize_lanczos3_norm(const uint8_t* rgb, int src_h, int src_w, int dst_h,
                                        int dst_w) {
    const std::size_t out_n =
        static_cast<std::size_t>(dst_h) * static_cast<std::size_t>(dst_w) * 3u;
    std::vector<float> out(out_n);
    constexpr float k_scale = 2.0f / 255.0f;

    if (src_h == dst_h && src_w == dst_w) {
        for (std::size_t i = 0; i < out_n; ++i) {
            out[i] = static_cast<float>(rgb[i]) * k_scale - 1.0f;
        }
        return out;
    }

    const Filter1D fx = build_lanczos3_filter(src_w, dst_w);
    const Filter1D fy = build_lanczos3_filter(src_h, dst_h);

    std::vector<float> horiz(static_cast<std::size_t>(src_h) * static_cast<std::size_t>(dst_w) *
                             3u);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* src_row = rgb + static_cast<std::size_t>(y) *
                                           static_cast<std::size_t>(src_w) * 3u;
        float* dst_row = horiz.data() + static_cast<std::size_t>(y) *
                                            static_cast<std::size_t>(dst_w) * 3u;
        for (int ox = 0; ox < dst_w; ++ox) {
            const Tap1D& t = fx.taps[static_cast<std::size_t>(ox)];
            const float* w = fx.weights.data() + t.w_off;
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            for (int i = 0; i < t.count; ++i) {
                const uint8_t* p = src_row + static_cast<std::size_t>(t.start + i) * 3u;
                const float wi = w[i];
                r += wi * static_cast<float>(p[0]);
                g += wi * static_cast<float>(p[1]);
                b += wi * static_cast<float>(p[2]);
            }
            dst_row[static_cast<std::size_t>(ox) * 3u + 0u] = std::clamp(r, 0.0f, 255.0f);
            dst_row[static_cast<std::size_t>(ox) * 3u + 1u] = std::clamp(g, 0.0f, 255.0f);
            dst_row[static_cast<std::size_t>(ox) * 3u + 2u] = std::clamp(b, 0.0f, 255.0f);
        }
    }

    const std::size_t h_stride = static_cast<std::size_t>(dst_w) * 3u;
    for (int oy = 0; oy < dst_h; ++oy) {
        const Tap1D& t = fy.taps[static_cast<std::size_t>(oy)];
        const float* w = fy.weights.data() + t.w_off;
        float* dst_row = out.data() + static_cast<std::size_t>(oy) * h_stride;
        for (int ox = 0; ox < dst_w; ++ox) {
            const std::size_t col_off = static_cast<std::size_t>(ox) * 3u;
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            for (int i = 0; i < t.count; ++i) {
                const float* p = horiz.data() +
                                 static_cast<std::size_t>(t.start + i) * h_stride + col_off;
                const float wi = w[i];
                r += wi * p[0];
                g += wi * p[1];
                b += wi * p[2];
            }
            const float rq = std::round(std::clamp(r, 0.0f, 255.0f));
            const float gq = std::round(std::clamp(g, 0.0f, 255.0f));
            const float bq = std::round(std::clamp(b, 0.0f, 255.0f));
            dst_row[col_off + 0u] = rq * k_scale - 1.0f;
            dst_row[col_off + 1u] = gq * k_scale - 1.0f;
            dst_row[col_off + 2u] = bq * k_scale - 1.0f;
        }
    }
    return out;
}

void pack_bf16_from_bundle(const weights::checkpoint::Bundle& b, std::string_view name, std::size_t numel,
                           std::byte* dst) {
    const weights::checkpoint::TensorInfo& ti = b.require(name);
    if (ti.storage == weights::Storage::bf16) {
        const std::size_t need = numel * sizeof(uint16_t);
        SEPPIA_CHECK(ti.bytes == need, "muse_glimmer::vision: bf16 size mismatch for " + ti.name);
        b.read_bytes(name, dst, need);
        return;
    }
    const std::vector<float> vals = weights::read_tensor_f32(b, ti);
    SEPPIA_CHECK(vals.size() == numel, "muse_glimmer::vision: numel mismatch for " + ti.name);
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);
    for (std::size_t i = 0; i < numel; ++i) {
        out[i] = __float2bfloat16_rn(vals[i]);
    }
}

void load_linear_slot(const weights::checkpoint::Bundle& b, const ResolvedLinear& r, VisionLinearSlot& slot,
                      std::byte* base) {
    if (!r.scale2_name.empty() || r.is_mxfp8) {
        b.read_bytes(r.weight_name, base + slot.data_off, r.data_bytes);
        b.read_bytes(r.scale_name, base + slot.scales_off, r.scales_bytes);
        if (!r.scale2_name.empty()) {
            const float gs = weights::read_scalar_f32(b, r.scale2_name);
            SEPPIA_CHECK(gs > 0.0f && std::isfinite(gs),
                         "muse_glimmer::vision: invalid NVFP4 global scale");
            slot.global_scale = r.invert_global ? 1.0f / gs : gs;
        }
    } else if (r.is_q8_0_split) {
        const std::vector<std::byte> raw = b.read_bytes(r.weight_name);
        const std::size_t n_blk =
            (static_cast<std::size_t>(r.rows) * static_cast<std::size_t>(r.cols)) / 32u;
        SEPPIA_CHECK(raw.size() == n_blk * 34u,
                     "muse_glimmer::vision: q8_0 byte mismatch for " + r.weight_name);
        auto* dst_qs = reinterpret_cast<uint8_t*>(base + slot.data_off);
        auto* dst_ds = reinterpret_cast<uint16_t*>(base + slot.scales_off);
        const auto* src = reinterpret_cast<const uint8_t*>(raw.data());
        for (std::size_t blk = 0; blk < n_blk; ++blk) {
            const uint8_t* p = src + blk * 34u;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, p, sizeof(uint16_t));
            dst_ds[blk] = d_bits;
            std::memcpy(dst_qs + blk * 32u, p + 2u, 32u);
        }
    } else if (r.is_raw_quant) {
        b.read_bytes(r.weight_name, base + slot.data_off, r.data_bytes);
    } else {
        const std::size_t numel =
            static_cast<std::size_t>(r.rows) * static_cast<std::size_t>(r.cols);
        pack_bf16_from_bundle(b, r.weight_name, numel, base + slot.data_off);
    }

    if (r.has_bias) {
        pack_bf16_from_bundle(b, r.bias_name, static_cast<std::size_t>(r.rows),
                              base + slot.bias_off);
    }
}

void load_fused_qkv_slot(const weights::checkpoint::Bundle& b, const ResolvedLinear& q,
                         const ResolvedLinear& k, const ResolvedLinear& v, VisionLinearSlot& slot,
                         std::byte* base) {
    const ResolvedLinear* parts[3] = {&q, &k, &v};
    for (int i = 0; i < 3; ++i) {
        VisionLinearSlot sub{};
        sub.rows = parts[i]->rows;
        sub.cols = parts[i]->cols;
        sub.format = parts[i]->format;
        sub.data_off = slot.data_off + static_cast<std::size_t>(i) * parts[i]->data_bytes;
        sub.scales_off = slot.scales_off + static_cast<std::size_t>(i) * parts[i]->scales_bytes;
        sub.bias_off = slot.bias_off + static_cast<std::size_t>(i) * parts[i]->bias_bytes;
        sub.has_scales = slot.has_scales;
        sub.has_bias = slot.has_bias;
        load_linear_slot(b, *parts[i], sub, base);
    }
}

void load_f32_vec(const weights::checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                  std::size_t n, float fill_val, std::byte* dst) {
    const weights::checkpoint::TensorInfo* ti = vision::find_first(b, names);
    auto* out = reinterpret_cast<float*>(dst);
    if (ti == nullptr) {
        std::fill_n(out, n, fill_val);
        return;
    }
    const std::vector<float> vals = vision::read_f32(b, names, n, "muse_glimmer::vision");
    std::memcpy(out, vals.data(), n * sizeof(float));
}

void load_patch_weight_still(const weights::checkpoint::Bundle& b, int hidden, int patch_size,
                             std::byte* dst) {
    const std::size_t c_hw =
        static_cast<std::size_t>(3) * static_cast<std::size_t>(patch_size) *
        static_cast<std::size_t>(patch_size);
    const std::size_t still_numel = static_cast<std::size_t>(hidden) * c_hw;
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);

    const weights::checkpoint::TensorInfo* hf_ti = vision::find_first(
        b, {"model.vision_tower.patch_embedder.patch_embedding.weight",
            "vision_tower.patch_embedder.patch_embedding.weight"});
    if (hf_ti != nullptr) {
        const std::vector<float> vals = weights::read_tensor_f32(b, *hf_ti);
        if (vals.size() == still_numel * 2u) {
            for (int r = 0; r < hidden; ++r) {
                const float* row = vals.data() + static_cast<std::size_t>(r) * (2u * c_hw);
                __nv_bfloat16* dst_row = out + static_cast<std::size_t>(r) * c_hw;
                for (std::size_t k = 0; k < c_hw; ++k) {
                    dst_row[k] = __float2bfloat16_rn(row[k] + row[c_hw + k]);
                }
            }
            return;
        }
        SEPPIA_CHECK(vals.size() == still_numel,
                     "muse_glimmer::vision: unexpected HF patch_embedding size");
        for (std::size_t i = 0; i < still_numel; ++i) {
            out[i] = __float2bfloat16_rn(vals[i]);
        }
        return;
    }

    const std::vector<float> w0 =
        vision::read_f32(b, {"v.patch_embd.weight"}, still_numel, "muse_glimmer::vision");
    const weights::checkpoint::TensorInfo* w1_ti = b.find("v.patch_embd.weight.1");
    if (w1_ti != nullptr) {
        const std::vector<float> w1 = vision::read_f32(b, {"v.patch_embd.weight.1"},
                                                            still_numel, "muse_glimmer::vision");
        for (std::size_t i = 0; i < still_numel; ++i) {
            out[i] = __float2bfloat16_rn(w0[i] + w1[i]);
        }
    } else {
        for (std::size_t i = 0; i < still_numel; ++i) {
            out[i] = __float2bfloat16_rn(w0[i]);
        }
    }
}

}  // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& cfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident,
                             std::optional<vision::Layout> grant)
    : cfg_(cfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    weights::checkpoint::Bundle bundle(path);
    interleaved_rope_ = (bundle.container() == weights::Container::gguf);
    auto plan = plan_vision_weights(bundle, cfg_, llm_hidden_);
    layout_ = std::move(plan.layout);
    const int d = cfg_.hidden;
    const int pos_entries = vision::area(cfg_.pos_emb_size, cfg_.pos_emb_size);
    vision::verify_layout(layout_.footprint(), grant);
    std::byte* host =
        storage_.alloc_host(layout_.tower.total_bytes, "muse_glimmer_vision_unpinned", true);

    load_patch_weight_still(bundle, d, cfg_.patch_size,
                            host + layout_.tower.prologue_off + layout_.patch_w.data_off);
    {
        const weights::checkpoint::TensorInfo& pos_ti = vision::require_first(
            bundle,
            {"model.vision_tower.patch_embedder.position_embedding_table.weight",
             "vision_tower.patch_embedder.position_embedding_table.weight", "v.position_embd.weight"},
            "muse_glimmer::vision");
        pack_bf16_from_bundle(bundle, pos_ti.name,
                              static_cast<std::size_t>(pos_entries) * static_cast<std::size_t>(d),
                              host + layout_.tower.prologue_off + layout_.pos_table_off);
    }
    load_f32_vec(bundle,
                 {"model.vision_tower.ln_pre.weight", "vision_tower.ln_pre.weight",
                  "v.pre_ln.weight"},
                 static_cast<std::size_t>(d), 1.0f,
                 host + layout_.tower.prologue_off + layout_.ln_pre_w_off);
    load_f32_vec(bundle,
                 {"model.vision_tower.ln_pre.bias", "vision_tower.ln_pre.bias", "v.pre_ln.bias"},
                 static_cast<std::size_t>(d), 0.0f,
                 host + layout_.tower.prologue_off + layout_.ln_pre_b_off);

    vision::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            VisionLayerOffsets& ld = layout_.layers[static_cast<std::size_t>(l)];
            const VisionLayerPlan& lp = plan.plans[static_cast<std::size_t>(l)];
            std::byte* lb = host + ld.layer_off;
            const std::string p0 = "model.vision_tower.layers." + std::to_string(l) + ".";
            const std::string p1 = "vision_tower.layers." + std::to_string(l) + ".";
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            load_f32_vec(bundle, {p0 + "norm1.weight", p1 + "norm1.weight", gp + "ln1.weight"},
                         static_cast<std::size_t>(d), 1.0f, lb + ld.ln1_w);
            load_f32_vec(bundle, {p0 + "norm1.bias", p1 + "norm1.bias", gp + "ln1.bias"},
                         static_cast<std::size_t>(d), 0.0f, lb + ld.ln1_b);
            load_f32_vec(bundle, {p0 + "norm2.weight", p1 + "norm2.weight", gp + "ln2.weight"},
                         static_cast<std::size_t>(d), 1.0f, lb + ld.ln2_w);
            load_f32_vec(bundle, {p0 + "norm2.bias", p1 + "norm2.bias", gp + "ln2.bias"},
                         static_cast<std::size_t>(d), 0.0f, lb + ld.ln2_b);
            if (ld.has_fused_qkv) {
                load_fused_qkv_slot(bundle, lp.wq, lp.wk, lp.wv, ld.wqkv, lb);
            } else {
                load_linear_slot(bundle, lp.wq, ld.wq, lb);
                load_linear_slot(bundle, lp.wk, ld.wk, lb);
                load_linear_slot(bundle, lp.wv, ld.wv, lb);
            }
            load_linear_slot(bundle, lp.wo, ld.wo, lb);
            load_linear_slot(bundle, lp.fc1, ld.fc1, lb);
            load_linear_slot(bundle, lp.fc2, ld.fc2, lb);
        },
        [&] {
            std::byte* eb = host + layout_.tower.epilogue_off;
            load_f32_vec(bundle,
                         {"model.vision_tower.ln_post.weight", "vision_tower.ln_post.weight",
                          "v.post_ln.weight"},
                         static_cast<std::size_t>(d), 1.0f, eb + layout_.ln_post_w_off);
            load_f32_vec(bundle,
                         {"model.vision_tower.ln_post.bias", "vision_tower.ln_post.bias",
                          "v.post_ln.bias"},
                         static_cast<std::size_t>(d), 0.0f, eb + layout_.ln_post_b_off);
            load_linear_slot(bundle, plan.ep_fc1, layout_.adapter_fc1, eb);
            load_linear_slot(bundle, plan.ep_fc2, layout_.adapter_fc2, eb);
            load_linear_slot(bundle, plan.ep_proj, layout_.vision_proj, eb);
        });

    if (allow_resident) {
        storage_.promote_resident(stream_);
    } else {
        perf::state().note("vision_streaming",
                           "muse_glimmer: ViT-G/14 running in host-streaming mode");
    }
}

void VisionEncoder::run_forward(nn::Ctx& c, std::span<const float> rgb_norm_host,
                                const vision::EncodeGrid& p, Bf16* out_dev,
                                const vision::StageBuffer& stage) {
    auto outer = c.scope();
    const int n_patches = p.n_patches;
    const int grid_h = p.grid_h;
    const int grid_w = p.grid_w;
    const int d = cfg_.hidden;
    const int inter = cfg_.inter_size;
    const int patch_in = 3 * cfg_.patch_size * cfg_.patch_size;
    const int merged_tokens = p.merged_tokens;
    const int merge_in = cfg_.merge_size * cfg_.merge_size * d;
    const int adapter_d = cfg_.adapter_dim;

    auto make_lin = [&](const VisionLinearSlot& slot, const std::byte* base) -> nn::Linear {
        nn::Linear lin{};
        lin.w = slot.bind(base);
        lin.bias = slot.has_bias ? reinterpret_cast<const Bf16*>(base + slot.bias_off) : nullptr;
        lin.facts = &facts_;
        lin.paths = &paths_;
        lin.chunk_rows = k_mlp_tile_rows;
        lin.allow_native_wide = false;
        return lin;
    };

    const std::byte* const meas_base =
        storage_.is_resident() ? storage_.resident_base() : storage_.host_base();

    auto x = c.alloc<__nv_bfloat16>(n_patches, d);

    {
        auto pro_sc = c.scope();
        const int target_h = p.target_h;
        const int target_w = p.target_w;
        auto rgb_dev = c.alloc<float>(target_h * target_w, 3);
        auto patches = c.alloc<__nv_bfloat16>(n_patches, patch_in);
        auto proj_out = c.alloc<__nv_bfloat16>(n_patches, d);

        vision::LayerStreamer::Pin pro_lease;
        const std::byte* pro_base = meas_base + layout_.tower.prologue_off;
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(rgb_dev.data, rgb_norm_host.data(),
                                       rgb_norm_host.size() * sizeof(float), cudaMemcpyHostToDevice,
                                       c.stream));
            kernels::vit_patchify_bf16(rgb_dev.data, patches.data, grid_h, grid_w,
                                          cfg_.patch_size, c.stream);
            pro_lease = streamer_.start_prologue_and_layer0(
                storage_, stage, layout_.tower.prologue_off, layout_.tower.prologue_bytes,
                layout_.tower.layers_off, layout_.tower.layer_stride_bytes, cfg_.num_layers,
                c.stream);
            pro_base = pro_lease.data();
        }
        make_lin(layout_.patch_w, pro_base).forward(c, patches, proj_out);
        if (!c.is_measuring()) {
            kernels::vit_add_pos_emb_bilinear_bf16(
                proj_out.data, pro_base + layout_.pos_table_off, grid_h, grid_w, cfg_.pos_emb_size, d,
                c.stream);
        }
        nn::LayerNorm<Bf16, float>{
            reinterpret_cast<const float*>(pro_base + layout_.ln_pre_w_off),
            reinterpret_cast<const float*>(pro_base + layout_.ln_pre_b_off), cfg_.norm_eps}
            .forward(c, proj_out, x);
    }

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const VisionLayerOffsets& ld = layout_.layers[static_cast<std::size_t>(l)];
        vision::LayerStreamer::Pin layer_lease;
        const std::byte* lb = meas_base + ld.layer_off;
        if (!c.is_measuring()) {
            layer_lease = streamer_.acquire_layer(storage_, l, cfg_.num_layers, stage,
                                                  layout_.tower.layers_off,
                                                  layout_.tower.layer_stride_bytes, c.stream);
            lb = layer_lease.data();
        }

        const bool is_full = (((l + 1) % 4) == 0) || (l == cfg_.num_layers - 1);
        const int win = is_full ? 0 : cfg_.window_patches;

        {
            auto attn_sc = c.scope();
            auto xn = c.alloc<__nv_bfloat16>(n_patches, d);
            nn::LayerNorm<Bf16, float>{reinterpret_cast<const float*>(lb + ld.ln1_w),
                                                reinterpret_cast<const float*>(lb + ld.ln1_b),
                                                cfg_.norm_eps}
                .forward(c, x, xn);

            if (ld.has_fused_qkv) {
                auto qkv = c.alloc<__nv_bfloat16>(n_patches, 3 * d);
                make_lin(ld.wqkv, lb).forward(c, xn, qkv);
                if (!c.is_measuring()) {
                    __nv_bfloat16* const qp = qkv.data;
                    __nv_bfloat16* const kp = qkv.data + d;
                    __nv_bfloat16* const vp = qkv.data + 2 * d;
                    kernels::vit_rope_2d_axial_bf16(qp, kp, grid_h, grid_w, cfg_.heads,
                                                       cfg_.head_dim, cfg_.rope_theta,
                                                       interleaved_rope_, c.stream, 3 * d);
                    kernels::vit_attn_bf16_f32accum(qp, kp, vp, xn.data, grid_h, grid_w,
                                                       cfg_.heads, cfg_.head_dim, win, c.stream,
                                                       3 * d);
                }
            } else {
                auto q = c.alloc<__nv_bfloat16>(n_patches, d);
                auto k = c.alloc<__nv_bfloat16>(n_patches, d);
                auto v = c.alloc<__nv_bfloat16>(n_patches, d);
                make_lin(ld.wq, lb).forward(c, xn, q);
                make_lin(ld.wk, lb).forward(c, xn, k);
                make_lin(ld.wv, lb).forward(c, xn, v);

                if (!c.is_measuring()) {
                    kernels::vit_rope_2d_axial_bf16(q.data, k.data, grid_h, grid_w, cfg_.heads,
                                                       cfg_.head_dim, cfg_.rope_theta,
                                                       interleaved_rope_, c.stream);
                    kernels::vit_attn_bf16_f32accum(q.data, k.data, v.data, xn.data, grid_h,
                                                       grid_w, cfg_.heads, cfg_.head_dim, win,
                                                       c.stream);
                }
            }
            make_lin(ld.wo, lb).add_to(c, xn, x);
        }

        {
            auto mlp_sc = c.scope();
            const int tile = std::min(n_patches, k_mlp_tile_rows);
            auto xn_tile = c.alloc<__nv_bfloat16>(tile, d);
            auto mid = c.alloc<__nv_bfloat16>(tile, inter);
            const nn::LayerNorm<Bf16, float> ln2{
                reinterpret_cast<const float*>(lb + ld.ln2_w),
                reinterpret_cast<const float*>(lb + ld.ln2_b), cfg_.norm_eps};
            const nn::Linear lin_fc1 = make_lin(ld.fc1, lb);
            const nn::Linear lin_fc2 = make_lin(ld.fc2, lb);

            for (int row0 = 0; row0 < n_patches; row0 += tile) {
                const int cur = std::min(tile, n_patches - row0);
                nn::Tensor<__nv_bfloat16> x_sub{
                    x.data + static_cast<std::size_t>(row0) * static_cast<std::size_t>(d), cur, d};
                nn::Tensor<__nv_bfloat16> xn_sub{xn_tile.data, cur, d};
                nn::Tensor<__nv_bfloat16> mid_sub{mid.data, cur, inter};
                ln2.forward(c, x_sub, xn_sub);
                lin_fc1.forward(c, xn_sub, mid_sub);
                if (!c.is_measuring()) {
                    seppia::kernels::norm::gelu_exact(mid_sub.data, mid_sub.numel(), c.stream);
                }
                lin_fc2.add_to(c, mid_sub, x_sub);
            }
        }
    }

    {
        auto ep_sc = c.scope();
        vision::LayerStreamer::Pin ep_lease;
        const std::byte* eb = meas_base + layout_.tower.epilogue_off;
        if (!c.is_measuring()) {
            ep_lease = streamer_.acquire_epilogue(storage_, stage, layout_.tower.epilogue_off,
                                                  layout_.tower.epilogue_bytes, c.stream);
            eb = ep_lease.data();
        }

        auto xn = c.alloc<__nv_bfloat16>(n_patches, d);
        nn::LayerNorm<Bf16, float>{reinterpret_cast<const float*>(eb + layout_.ln_post_w_off),
                                            reinterpret_cast<const float*>(eb + layout_.ln_post_b_off),
                                            cfg_.norm_eps}
            .forward(c, x, xn);

        auto shuffled = c.alloc<__nv_bfloat16>(merged_tokens, merge_in);
        if (!c.is_measuring()) {
            kernels::vit_pixel_shuffle_2x2_bf16(xn.data, shuffled.data, grid_h, grid_w, d,
                                                   c.stream);
        }

        auto a1 = c.alloc<__nv_bfloat16>(merged_tokens, adapter_d);
        make_lin(layout_.adapter_fc1, eb).forward(c, shuffled, a1);
        if (!c.is_measuring()) {
            seppia::kernels::norm::gelu_exact(a1.data, a1.numel(), c.stream);
        }

        auto a2 = c.alloc<__nv_bfloat16>(merged_tokens, adapter_d);
        make_lin(layout_.adapter_fc2, eb).forward(c, a1, a2);
        if (!c.is_measuring()) {
            seppia::kernels::norm::gelu_exact(a2.data, a2.numel(), c.stream);
        }

        nn::Tensor<Bf16> out_t{out_dev, merged_tokens, llm_hidden_};
        make_lin(layout_.vision_proj, eb).forward(c, a2, out_t);
        nn::RmsNorm<Bf16, float>{nullptr, cfg_.norm_eps}.forward(c, out_t, out_t);
    }
}

vision::ImageMemory VisionEncoder::measure_image(int height_px, int width_px) {
    const auto grid = vision::encode_grid(vision_grid_spec(cfg_), height_px, width_px,
                                               cfg_.merge_size, cfg_.patch_size);
    return measure_grid(grid);
}

vision::ImageMemory VisionEncoder::measure_grid(const vision::EncodeGrid& grid) {
    const auto output = vision::embedding_bytes(grid.merged_tokens, llm_hidden_);
    nn::Ctx m = nn::Ctx::measure();
    run_forward(m, {}, grid, nullptr, {});
    const auto stage = storage_.is_resident() ? 0u : layout_.tower.stage().total_bytes;
    return {output, 0, vision::growth(m.total_bytes(), scratch_buf_.bytes()),
            vision::growth(stage, stage_buf_.bytes())};
}

vision::EncodedImage VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px,
                                           weights::Q8WorkspaceView q8_ws) {
    SEPPIA_CHECK(rgb != nullptr, "muse_glimmer::VisionEncoder::encode: null image");
    const auto grid = vision::encode_grid(vision_grid_spec(cfg_), height_px, width_px,
                                               cfg_.merge_size, cfg_.patch_size);
    const auto memory = measure_grid(grid);
    const auto rgb_norm = resize_lanczos3_norm(rgb, height_px, width_px, grid.target_h, grid.target_w);
    auto stage_buffer = vision::take_workspace(stage_buf_, memory.stage_growth_bytes);
    auto scratch = vision::take_workspace(scratch_buf_, memory.scratch_growth_bytes);
    const vision::StageBuffer stage{
        static_cast<std::byte*>(stage_buffer.data()), layout_.tower.stage().slot_stride_bytes,
        stage_buffer.bytes(),
    };
    cuda::DeviceBuffer out(memory.output_bytes);
    nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.bytes(), stream_, {}, q8_ws);
    run_forward(c, rgb_norm, grid, static_cast<Bf16*>(out.data()), stage);
    cuda::sync_setup(stream_);
    stage_buf_ = std::move(stage_buffer);
    scratch_buf_ = std::move(scratch);
    return vision::EncodedImage{
        .embeddings = std::move(out),
        .merged_h = grid.merged_h,
        .merged_w = grid.merged_w,
        .total_tokens = grid.total_tokens,
    };
}

}  // namespace seppia::models::muse_glimmer
