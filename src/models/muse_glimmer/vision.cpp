#include "models/muse_glimmer/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "models/common/weight_layout.h"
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

struct ResolvedLinear {
    std::string weight_name;
    std::string scale_name;
    std::string scale2_name;
    std::string bias_name;
    weights::DenseFormat format = weights::DenseFormat::bf16;
    bool is_ct_nvfp4 = false;
    bool is_modelopt_nvfp4 = false;
    bool is_mxfp8 = false;
    bool is_raw_quant = false;
    bool is_q8_0_split = false;
    bool has_bias = false;
    std::size_t data_bytes = 0;
    std::size_t scales_bytes = 0;
    std::size_t bias_bytes = 0;
    int rows = 0;
    int cols = 0;
};

std::string strip_weight_tail(std::string_view name) {
    if (name.ends_with(".weight")) return std::string(name.substr(0, name.size() - 7u));
    if (name.ends_with(".weight_packed")) return std::string(name.substr(0, name.size() - 14u));
    return std::string(name);
}

ResolvedLinear inspect_linear(const checkpoint::Bundle& b,
                              std::initializer_list<std::string_view> weight_candidates,
                              std::initializer_list<std::string_view> bias_candidates, int rows,
                              int cols) {
    ResolvedLinear r{};
    r.rows = rows;
    r.cols = cols;

    const checkpoint::TensorInfo* bias_ti = vision_host::find_first(b, bias_candidates);
    if (bias_ti != nullptr) {
        r.bias_name = bias_ti->name;
        r.has_bias = true;
        r.bias_bytes = static_cast<std::size_t>(rows) * sizeof(uint16_t);
    }

    const checkpoint::TensorInfo* w_ti = vision_host::find_first(b, weight_candidates);
    if (w_ti == nullptr) {
        for (std::string_view cand : weight_candidates) {
            const std::string stem = strip_weight_tail(cand);
            if (auto ct = model::detect_ct_nvfp4(b, stem); ct.has_value()) {
                r.weight_name = ct->weight_packed;
                r.scale_name = ct->weight_scale;
                r.scale2_name = ct->weight_global_scale;
                r.format = weights::DenseFormat::nvfp4;
                r.is_ct_nvfp4 = true;
                r.data_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
                r.scales_bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
                return r;
            }
        }
        SEPPIA_CHECK(false, "muse_glimmer::vision: missing required linear tensor");
    }

    r.weight_name = w_ti->name;
    const std::string stem = strip_weight_tail(w_ti->name);

    if (b.container() != weights::Container::gguf) {
        if (auto mo = model::detect_modelopt_nvfp4(b, stem); mo.has_value()) {
            r.weight_name = mo->weight;
            r.scale_name = mo->weight_scale;
            r.scale2_name = mo->weight_scale_2;
            r.format = weights::DenseFormat::nvfp4;
            r.is_modelopt_nvfp4 = true;
            r.data_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
            r.scales_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
            return r;
        }
        if (w_ti->storage == weights::Storage::fp8_e4m3) {
            const std::string s_inv = stem + ".weight_scale_inv";
            const checkpoint::TensorInfo* sc_ti = b.find(s_inv);
            if (sc_ti != nullptr && weights::is_e8m0_scale_storage(sc_ti->storage) &&
                (cols % 32) == 0 &&
                sc_ti->bytes ==
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32)) {
                r.scale_name = s_inv;
                r.format = weights::DenseFormat::mxfp8;
                r.is_mxfp8 = true;
                r.data_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
                r.scales_bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
                return r;
            }
        }
    }

    if (!weights::is_float_storage(w_ti->storage)) {
        const auto fmt_opt = model::storage_to_dense(w_ti->storage);
        SEPPIA_CHECK(fmt_opt.has_value(),
                     "muse_glimmer::vision: unsupported quantized tensor " + w_ti->name);
        r.format = *fmt_opt;
        if (r.format == weights::DenseFormat::q8_0) {
            const std::size_t elems =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
            SEPPIA_CHECK((cols % 32) == 0, "muse_glimmer::vision: q8_0 cols not multiple of 32");
            r.is_q8_0_split = true;
            r.data_bytes = elems;
            r.scales_bytes = (elems / 32u) * sizeof(uint16_t);
            return r;
        }
        r.is_raw_quant = true;
        r.data_bytes = w_ti->bytes;
        return r;
    }

    r.format = weights::DenseFormat::bf16;
    r.data_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    return r;
}

VisionLinearSlot plan_linear_slot(Bump& b, const ResolvedLinear& r) noexcept {
    VisionLinearSlot slot{};
    slot.rows = r.rows;
    slot.cols = r.cols;
    slot.format = r.format;
    slot.data_off = vision_host::alloc_off(b, r.data_bytes);
    if (r.scales_bytes > 0) {
        slot.scales_off = vision_host::alloc_off(b, r.scales_bytes);
        slot.has_scales = true;
    }
    if (r.has_bias) {
        slot.bias_off = vision_host::alloc_off(b, r.bias_bytes);
        slot.has_bias = true;
    }
    return slot;
}

void pack_bf16_from_bundle(const checkpoint::Bundle& b, std::string_view name, std::size_t numel,
                           std::byte* dst) {
    const checkpoint::TensorInfo& ti = b.require(name);
    if (ti.storage == weights::Storage::bf16) {
        const std::size_t need = numel * sizeof(uint16_t);
        SEPPIA_CHECK(ti.bytes == need, "muse_glimmer::vision: bf16 size mismatch for " + ti.name);
        b.read_bytes(name, dst, need);
        return;
    }
    const std::vector<float> vals = b.read_f32(name);
    SEPPIA_CHECK(vals.size() == numel, "muse_glimmer::vision: numel mismatch for " + ti.name);
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);
    for (std::size_t i = 0; i < numel; ++i) {
        out[i] = __float2bfloat16_rn(vals[i]);
    }
}

VisionLinearSlot plan_fused_qkv_slot(Bump& b, const ResolvedLinear& q, const ResolvedLinear& k,
                                     const ResolvedLinear& v) noexcept {
    VisionLinearSlot slot{};
    slot.rows = q.rows + k.rows + v.rows;
    slot.cols = q.cols;
    slot.format = q.format;
    slot.data_off = vision_host::alloc_off(b, q.data_bytes + k.data_bytes + v.data_bytes);
    if (q.scales_bytes > 0) {
        slot.scales_off =
            vision_host::alloc_off(b, q.scales_bytes + k.scales_bytes + v.scales_bytes);
        slot.has_scales = true;
    }
    if (q.has_bias) {
        slot.bias_off = vision_host::alloc_off(b, q.bias_bytes + k.bias_bytes + v.bias_bytes);
        slot.has_bias = true;
    }
    return slot;
}

bool can_fuse_qkv(const ResolvedLinear& q, const ResolvedLinear& k,
                  const ResolvedLinear& v) noexcept {
    return q.format == k.format && k.format == v.format &&
           q.format != weights::DenseFormat::nvfp4 && q.has_bias == k.has_bias &&
           k.has_bias == v.has_bias && q.data_bytes == k.data_bytes &&
           k.data_bytes == v.data_bytes && q.scales_bytes == k.scales_bytes &&
           k.scales_bytes == v.scales_bytes && q.bias_bytes == k.bias_bytes &&
           k.bias_bytes == v.bias_bytes;
}

void load_linear_slot(const checkpoint::Bundle& b, const ResolvedLinear& r, VisionLinearSlot& slot,
                      std::byte* base) {
    if (r.is_modelopt_nvfp4) {
        b.read_bytes(r.weight_name, base + slot.data_off, r.data_bytes);
        b.read_bytes(r.scale_name, base + slot.scales_off, r.scales_bytes);
        slot.global_scale = model::read_scalar_f32(b, r.scale2_name);
    } else if (r.is_ct_nvfp4) {
        b.read_bytes(r.weight_name, base + slot.data_off, r.data_bytes);
        b.read_bytes(r.scale_name, base + slot.scales_off, r.scales_bytes);
        const float gs = model::read_scalar_f32(b, r.scale2_name);
        SEPPIA_CHECK(gs > 0.0f && std::isfinite(gs),
                     "muse_glimmer::vision: invalid CT-NVFP4 global scale");
        slot.global_scale = 1.0f / gs;
    } else if (r.is_mxfp8) {
        b.read_bytes(r.weight_name, base + slot.data_off, r.data_bytes);
        b.read_bytes(r.scale_name, base + slot.scales_off, r.scales_bytes);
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

void load_fused_qkv_slot(const checkpoint::Bundle& b, const ResolvedLinear& q,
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

void load_f32_vec(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                  std::size_t n, float fill_val, std::byte* dst) {
    const checkpoint::TensorInfo* ti = vision_host::find_first(b, names);
    auto* out = reinterpret_cast<float*>(dst);
    if (ti == nullptr) {
        std::fill_n(out, n, fill_val);
        return;
    }
    const std::vector<float> vals = vision_host::read_f32(b, names, n, "muse_glimmer::vision");
    std::memcpy(out, vals.data(), n * sizeof(float));
}

void load_patch_weight_still(const checkpoint::Bundle& b, int hidden, int patch_size,
                             std::byte* dst) {
    const std::size_t c_hw =
        static_cast<std::size_t>(3) * static_cast<std::size_t>(patch_size) *
        static_cast<std::size_t>(patch_size);
    const std::size_t still_numel = static_cast<std::size_t>(hidden) * c_hw;
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);

    const checkpoint::TensorInfo* hf_ti = vision_host::find_first(
        b, {"model.vision_tower.patch_embedder.patch_embedding.weight",
            "vision_tower.patch_embedder.patch_embedding.weight"});
    if (hf_ti != nullptr) {
        const std::vector<float> vals = b.read_f32(hf_ti->name);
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
        vision_host::read_f32(b, {"v.patch_embd.weight"}, still_numel, "muse_glimmer::vision");
    const checkpoint::TensorInfo* w1_ti = b.find("v.patch_embd.weight.1");
    if (w1_ti != nullptr) {
        const std::vector<float> w1 = vision_host::read_f32(b, {"v.patch_embd.weight.1"},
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

bool has_vision_weights(const std::filesystem::path& path) {
    if (path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return false;
    try {
        const checkpoint::Bundle bundle(path);
        for (const std::string_view name : bundle.names()) {
            if (is_vision_key(name)) return true;
        }
    } catch (...) {
    }
    return false;
}

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path) {
    if (model_path.empty()) return std::nullopt;
    if (has_vision_weights(model_path)) return model_path;
    const std::filesystem::path dir =
        std::filesystem::is_directory(model_path) ? model_path : model_path.parent_path();
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return std::nullopt;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        const std::string fname = os::path_utf8(entry.path().filename());
        if (fname.find("mmproj") != std::string::npos && entry.path().extension() == ".gguf") {
            if (has_vision_weights(entry.path())) return entry.path();
        }
    }
    return std::nullopt;
}

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& cfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident)
    : cfg_(cfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    checkpoint::Bundle bundle(path);
    interleaved_rope_ = (bundle.container() == weights::Container::gguf);
    const int d = cfg_.hidden;
    const int inter = cfg_.inter_size;
    const int patch_in = 3 * cfg_.patch_size * cfg_.patch_size;
    const int pos_entries = cfg_.pos_emb_size * cfg_.pos_emb_size;
    const int merge_in = cfg_.merge_size * cfg_.merge_size * d;
    const int adapter_d = cfg_.adapter_dim;

    Bump pro_b;
    patch_w_.rows = d;
    patch_w_.cols = patch_in;
    patch_w_.format = weights::DenseFormat::bf16;
    patch_w_.data_off = vision_host::alloc_off(
        pro_b, static_cast<std::size_t>(d) * static_cast<std::size_t>(patch_in) * sizeof(uint16_t));
    pos_table_off_ = vision_host::alloc_off(
        pro_b,
        static_cast<std::size_t>(pos_entries) * static_cast<std::size_t>(d) * sizeof(uint16_t));
    ln_pre_w_off_ = vision_host::alloc_off(pro_b, static_cast<std::size_t>(d) * sizeof(float));
    ln_pre_b_off_ = vision_host::alloc_off(pro_b, static_cast<std::size_t>(d) * sizeof(float));
    prologue_off_ = 0;
    prologue_bytes_ = math::align_up(pro_b.offset, vision_host::k_align_bytes);

    struct LayerPlan {
        ResolvedLinear wq;
        ResolvedLinear wk;
        ResolvedLinear wv;
        ResolvedLinear wo;
        ResolvedLinear fc1;
        ResolvedLinear fc2;
    };
    std::vector<LayerPlan> plans(static_cast<std::size_t>(cfg_.num_layers));
    layers_.resize(static_cast<std::size_t>(cfg_.num_layers));
    max_layer_bytes_ = 0;

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string p0 = "model.vision_tower.layers." + std::to_string(l) + ".";
        const std::string p1 = "vision_tower.layers." + std::to_string(l) + ".";
        const std::string gp = "v.blk." + std::to_string(l) + ".";

        LayerPlan& lp = plans[static_cast<std::size_t>(l)];
        lp.wq = inspect_linear(
            bundle, {p0 + "attn.q_proj.weight", p1 + "attn.q_proj.weight", gp + "attn_q.weight"},
            {p0 + "attn.q_proj.bias", p1 + "attn.q_proj.bias", gp + "attn_q.bias"}, d, d);
        lp.wk = inspect_linear(
            bundle, {p0 + "attn.k_proj.weight", p1 + "attn.k_proj.weight", gp + "attn_k.weight"},
            {p0 + "attn.k_proj.bias", p1 + "attn.k_proj.bias", gp + "attn_k.bias"}, d, d);
        lp.wv = inspect_linear(
            bundle, {p0 + "attn.v_proj.weight", p1 + "attn.v_proj.weight", gp + "attn_v.weight"},
            {p0 + "attn.v_proj.bias", p1 + "attn.v_proj.bias", gp + "attn_v.bias"}, d, d);
        lp.wo = inspect_linear(
            bundle, {p0 + "attn.proj.weight", p1 + "attn.proj.weight", gp + "attn_out.weight"},
            {p0 + "attn.proj.bias", p1 + "attn.proj.bias", gp + "attn_out.bias"}, d, d);
        lp.fc1 = inspect_linear(
            bundle, {p0 + "mlp.fc1.weight", p1 + "mlp.fc1.weight", gp + "ffn_up.weight"},
            {p0 + "mlp.fc1.bias", p1 + "mlp.fc1.bias", gp + "ffn_up.bias"}, inter, d);
        lp.fc2 = inspect_linear(
            bundle, {p0 + "mlp.fc2.weight", p1 + "mlp.fc2.weight", gp + "ffn_down.weight"},
            {p0 + "mlp.fc2.bias", p1 + "mlp.fc2.bias", gp + "ffn_down.bias"}, d, inter);

        Bump lb;
        LayerDesc& ld = layers_[static_cast<std::size_t>(l)];
        ld.ln1_w = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln1_b = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln2_w = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.ln2_b = vision_host::alloc_off(lb, static_cast<std::size_t>(d) * sizeof(float));
        ld.has_fused_qkv = can_fuse_qkv(lp.wq, lp.wk, lp.wv);
        if (ld.has_fused_qkv) {
            ld.wqkv = plan_fused_qkv_slot(lb, lp.wq, lp.wk, lp.wv);
        } else {
            ld.wq = plan_linear_slot(lb, lp.wq);
            ld.wk = plan_linear_slot(lb, lp.wk);
            ld.wv = plan_linear_slot(lb, lp.wv);
        }
        ld.wo = plan_linear_slot(lb, lp.wo);
        ld.fc1 = plan_linear_slot(lb, lp.fc1);
        ld.fc2 = plan_linear_slot(lb, lp.fc2);
        ld.layer_bytes = math::align_up(lb.offset, vision_host::k_align_bytes);
        max_layer_bytes_ = std::max(max_layer_bytes_, ld.layer_bytes);
    }

    layers_off_ = prologue_bytes_;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        layers_[static_cast<std::size_t>(l)].layer_off =
            layers_off_ + static_cast<std::size_t>(l) * max_layer_bytes_;
    }

    const ResolvedLinear ep_fc1 = inspect_linear(
        bundle, {"model.vision_adapter.fc1.weight", "vision_adapter.fc1.weight", "mm.0.weight"},
        {"model.vision_adapter.fc1.bias", "vision_adapter.fc1.bias", "mm.0.bias"}, adapter_d,
        merge_in);
    const ResolvedLinear ep_fc2 = inspect_linear(
        bundle, {"model.vision_adapter.fc2.weight", "vision_adapter.fc2.weight", "mm.1.weight"},
        {"model.vision_adapter.fc2.bias", "vision_adapter.fc2.bias", "mm.1.bias"}, adapter_d,
        adapter_d);
    const ResolvedLinear ep_proj = inspect_linear(
        bundle, {"model.vision_projection.weight", "vision_projection.weight", "mm.2.weight"},
        {"model.vision_projection.bias", "vision_projection.bias", "mm.2.bias"}, llm_hidden_,
        adapter_d);

    Bump ep_b;
    ln_post_w_off_ = vision_host::alloc_off(ep_b, static_cast<std::size_t>(d) * sizeof(float));
    ln_post_b_off_ = vision_host::alloc_off(ep_b, static_cast<std::size_t>(d) * sizeof(float));
    adapter_fc1_ = plan_linear_slot(ep_b, ep_fc1);
    adapter_fc2_ = plan_linear_slot(ep_b, ep_fc2);
    vision_proj_ = plan_linear_slot(ep_b, ep_proj);
    epilogue_off_ = layers_off_ + static_cast<std::size_t>(cfg_.num_layers) * max_layer_bytes_;
    epilogue_bytes_ = math::align_up(ep_b.offset, vision_host::k_align_bytes);
    const std::size_t total_bytes = epilogue_off_ + epilogue_bytes_;

    std::byte* host = storage_.alloc_host(total_bytes, "muse_glimmer_vision_unpinned", true);

    load_patch_weight_still(bundle, d, cfg_.patch_size, host + prologue_off_ + patch_w_.data_off);
    {
        const checkpoint::TensorInfo& pos_ti = vision_host::require_first(
            bundle,
            {"model.vision_tower.patch_embedder.position_embedding_table.weight",
             "vision_tower.patch_embedder.position_embedding_table.weight", "v.position_embd.weight"},
            "muse_glimmer::vision");
        pack_bf16_from_bundle(bundle, pos_ti.name,
                              static_cast<std::size_t>(pos_entries) * static_cast<std::size_t>(d),
                              host + prologue_off_ + pos_table_off_);
    }
    load_f32_vec(bundle,
                 {"model.vision_tower.ln_pre.weight", "vision_tower.ln_pre.weight",
                  "v.pre_ln.weight"},
                 static_cast<std::size_t>(d), 1.0f, host + prologue_off_ + ln_pre_w_off_);
    load_f32_vec(bundle,
                 {"model.vision_tower.ln_pre.bias", "vision_tower.ln_pre.bias", "v.pre_ln.bias"},
                 static_cast<std::size_t>(d), 0.0f, host + prologue_off_ + ln_pre_b_off_);

    vision_host::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            LayerDesc& ld = layers_[static_cast<std::size_t>(l)];
            const LayerPlan& lp = plans[static_cast<std::size_t>(l)];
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
            std::byte* eb = host + epilogue_off_;
            load_f32_vec(bundle,
                         {"model.vision_tower.ln_post.weight", "vision_tower.ln_post.weight",
                          "v.post_ln.weight"},
                         static_cast<std::size_t>(d), 1.0f, eb + ln_post_w_off_);
            load_f32_vec(bundle,
                         {"model.vision_tower.ln_post.bias", "vision_tower.ln_post.bias",
                          "v.post_ln.bias"},
                         static_cast<std::size_t>(d), 0.0f, eb + ln_post_b_off_);
            load_linear_slot(bundle, ep_fc1, adapter_fc1_, eb);
            load_linear_slot(bundle, ep_fc2, adapter_fc2_, eb);
            load_linear_slot(bundle, ep_proj, vision_proj_, eb);
        });

    if (allow_resident) {
        if (!storage_.try_promote_resident(stream_)) {
            perf::state().note("vision_streaming",
                               "muse_glimmer: ViT-G/14 weights kept in host RAM (streaming mode)");
        }
    } else {
        perf::state().note("vision_streaming",
                           "muse_glimmer: ViT-G/14 running in host-streaming mode");
    }
}

void VisionEncoder::run_forward(nn::Ctx& c, std::span<const float> rgb_norm_host, int grid_h,
                                int grid_w, __nv_bfloat16* out_dev,
                                const vision_host::StageBuffer& stage) {
    auto outer = c.scope();
    const int n_patches = grid_h * grid_w;
    const int d = cfg_.hidden;
    const int inter = cfg_.inter_size;
    const int patch_in = 3 * cfg_.patch_size * cfg_.patch_size;
    const int merged_h = grid_h / cfg_.merge_size;
    const int merged_w = grid_w / cfg_.merge_size;
    const int merged_tokens = merged_h * merged_w;
    const int merge_in = cfg_.merge_size * cfg_.merge_size * d;
    const int adapter_d = cfg_.adapter_dim;

    auto make_lin = [&](const VisionLinearSlot& slot, const std::byte* base) -> nn::Linear {
        nn::Linear lin{};
        lin.w = slot.bind(base);
        lin.bias = slot.bias(base);
        lin.facts = &facts_;
        lin.paths = &paths_;
        lin.chunk_rows = k_mlp_tile_rows;
        return lin;
    };

    const std::byte* const meas_base =
        storage_.is_resident() ? storage_.resident_base() : storage_.host_base();

    auto x = c.alloc<__nv_bfloat16>(n_patches, d);

    {
        auto pro_sc = c.scope();
        const int target_h = grid_h * cfg_.patch_size;
        const int target_w = grid_w * cfg_.patch_size;
        auto rgb_dev = c.alloc<float>(target_h * target_w, 3);
        auto patches = c.alloc<__nv_bfloat16>(n_patches, patch_in);
        auto proj_out = c.alloc<__nv_bfloat16>(n_patches, d);

        vision_host::LayerStreamer::Lease pro_lease;
        const std::byte* pro_base = meas_base + prologue_off_;
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(rgb_dev.data, rgb_norm_host.data(),
                                       rgb_norm_host.size() * sizeof(float), cudaMemcpyHostToDevice,
                                       c.stream));
            kernels_mg::vit_patchify_bf16(rgb_dev.data, patches.data, grid_h, grid_w,
                                          cfg_.patch_size, c.stream);
            pro_lease = streamer_.begin_prologue_and_layer0(
                storage_, stage, prologue_off_, prologue_bytes_, layers_off_, max_layer_bytes_,
                cfg_.num_layers, c.stream);
            pro_base = pro_lease.data();
        }
        make_lin(patch_w_, pro_base).forward(c, patches, proj_out);
        if (!c.is_measuring()) {
            kernels_mg::vit_add_pos_emb_bilinear_bf16(
                proj_out.data, pro_base + pos_table_off_, grid_h, grid_w, cfg_.pos_emb_size, d,
                c.stream);
        }
        nn::LayerNorm<__nv_bfloat16, float>{
            reinterpret_cast<const float*>(pro_base + ln_pre_w_off_),
            reinterpret_cast<const float*>(pro_base + ln_pre_b_off_), cfg_.norm_eps}
            .forward(c, proj_out, x);
    }

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const LayerDesc& ld = layers_[static_cast<std::size_t>(l)];
        vision_host::LayerStreamer::Lease layer_lease;
        const std::byte* lb = meas_base + ld.layer_off;
        if (!c.is_measuring()) {
            layer_lease = streamer_.acquire_layer(storage_, l, cfg_.num_layers, stage, layers_off_,
                                                  max_layer_bytes_, c.stream);
            lb = layer_lease.data();
        }

        const bool is_full = (((l + 1) % 4) == 0) || (l == cfg_.num_layers - 1);
        const int win = is_full ? 0 : cfg_.window_patches;

        {
            auto attn_sc = c.scope();
            auto xn = c.alloc<__nv_bfloat16>(n_patches, d);
            nn::LayerNorm<__nv_bfloat16, float>{reinterpret_cast<const float*>(lb + ld.ln1_w),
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
                    kernels_mg::vit_rope_2d_axial_bf16(qp, kp, grid_h, grid_w, cfg_.heads,
                                                       cfg_.head_dim, cfg_.rope_theta,
                                                       interleaved_rope_, c.stream, 3 * d);
                    kernels_mg::vit_attn_bf16_f32accum(qp, kp, vp, xn.data, grid_h, grid_w,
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
                    kernels_mg::vit_rope_2d_axial_bf16(q.data, k.data, grid_h, grid_w, cfg_.heads,
                                                       cfg_.head_dim, cfg_.rope_theta,
                                                       interleaved_rope_, c.stream);
                    kernels_mg::vit_attn_bf16_f32accum(q.data, k.data, v.data, xn.data, grid_h,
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
            const nn::LayerNorm<__nv_bfloat16, float> ln2{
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
                    kernels::norm::gelu_exact(mid_sub.data, mid_sub.numel(), c.stream);
                }
                lin_fc2.add_to(c, mid_sub, x_sub);
            }
        }
    }

    {
        auto ep_sc = c.scope();
        vision_host::LayerStreamer::Lease ep_lease;
        const std::byte* eb = meas_base + epilogue_off_;
        if (!c.is_measuring()) {
            ep_lease = streamer_.acquire_epilogue(storage_, stage, epilogue_off_, epilogue_bytes_,
                                                  c.stream);
            eb = ep_lease.data();
        }

        auto xn = c.alloc<__nv_bfloat16>(n_patches, d);
        nn::LayerNorm<__nv_bfloat16, float>{reinterpret_cast<const float*>(eb + ln_post_w_off_),
                                            reinterpret_cast<const float*>(eb + ln_post_b_off_),
                                            cfg_.norm_eps}
            .forward(c, x, xn);

        auto shuffled = c.alloc<__nv_bfloat16>(merged_tokens, merge_in);
        if (!c.is_measuring()) {
            kernels_mg::vit_pixel_shuffle_2x2_bf16(xn.data, shuffled.data, grid_h, grid_w, d,
                                                   c.stream);
        }

        auto a1 = c.alloc<__nv_bfloat16>(merged_tokens, adapter_d);
        make_lin(adapter_fc1_, eb).forward(c, shuffled, a1);
        if (!c.is_measuring()) {
            kernels::norm::gelu_exact(a1.data, a1.numel(), c.stream);
        }

        auto a2 = c.alloc<__nv_bfloat16>(merged_tokens, adapter_d);
        make_lin(adapter_fc2_, eb).forward(c, a1, a2);
        if (!c.is_measuring()) {
            kernels::norm::gelu_exact(a2.data, a2.numel(), c.stream);
        }

        nn::Tensor<__nv_bfloat16> out_t{out_dev, merged_tokens, llm_hidden_};
        make_lin(vision_proj_, eb).forward(c, a2, out_t);
        nn::RmsNorm<__nv_bfloat16, float>{nullptr, cfg_.norm_eps}.forward(c, out_t, out_t);
    }
}

EncodedVisionImage VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "muse_glimmer::VisionEncoder::encode: invalid image dimensions");
    const image::GridSpec gs = vision_grid_spec(cfg_);
    const image::GridDims gd = gs.dims(height_px, width_px);
    const int merged_h = gd.rows;
    const int merged_w = gd.cols;
    const int grid_h = merged_h * cfg_.merge_size;
    const int grid_w = merged_w * cfg_.merge_size;
    const int target_h = grid_h * cfg_.patch_size;
    const int target_w = grid_w * cfg_.patch_size;
    const int merged_tokens = merged_h * merged_w;

    const std::vector<float> rgb_norm =
        resize_lanczos3_norm(rgb, height_px, width_px, target_h, target_w);

    const vision_host::StagePlan stage_plan =
        vision_host::plan_stage(prologue_bytes_, max_layer_bytes_, epilogue_bytes_);
    if (!storage_.is_resident() && stage_buf_.bytes() < stage_plan.total_bytes) {
        stage_buf_ = cuda::DeviceBuffer(stage_plan.total_bytes);
    }
    const vision_host::StageBuffer stage{
        storage_.is_resident() ? nullptr : static_cast<std::byte*>(stage_buf_.data()),
        stage_plan.slot_stride_bytes,
        stage_buf_.bytes(),
    };

    nn::Ctx mc = nn::Ctx::measure();
    run_forward(mc, rgb_norm, grid_h, grid_w, nullptr, stage);
    const std::size_t need_scratch = math::align_up(mc.peak_bytes, vision_host::k_align_bytes);
    if (need_scratch > scratch_buf_.bytes()) {
        scratch_buf_ = cuda::DeviceBuffer(need_scratch);
    }

    EncodedVisionImage out{};
    out.merged_h = merged_h;
    out.merged_w = merged_w;
    out.total_tokens = merged_tokens;
    out.embeddings = cuda::DeviceBuffer(static_cast<std::size_t>(merged_tokens) *
                                        static_cast<std::size_t>(llm_hidden_) * sizeof(uint16_t));

    nn::Ctx c = nn::Ctx::over(scratch_buf_.data(), scratch_buf_.bytes(), stream_);
    run_forward(c, rgb_norm, grid_h, grid_w, static_cast<__nv_bfloat16*>(out.embeddings.data()),
                stage);
    cuda::sync_setup(stream_);
    return out;
}

}  // namespace seppia::models::muse_glimmer
