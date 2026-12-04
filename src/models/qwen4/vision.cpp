#include "models/qwen4/vision.h"

#include "core/cuda/check.h"
#include "core/host/bump.h"
#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = 256;
constexpr std::size_t k_blas_ws_bytes = std::size_t{8} << 20;
constexpr std::size_t k_resident_headroom_bytes = std::size_t{1536} << 20;
constexpr float k_fp8_max = 448.0f;
constexpr float k_int8_max = 127.0f;
constexpr float k_int4_levels = 15.0f;

std::size_t matrix_bytes(std::size_t rows, std::size_t cols, gpu::VisionFormat fmt) noexcept {
    if (fmt == gpu::VisionFormat::bf16) return rows * cols * sizeof(uint16_t);
    if (fmt == gpu::VisionFormat::int4) return rows * (cols / 2);
    return rows * cols;
}

int group_size_for(gpu::VisionFormat fmt) noexcept {
    return fmt == gpu::VisionFormat::int4 ? vk::k_int4_group : vk::k_weight_group;
}

uint8_t f32_to_e4m3_host(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (abs_u < 0x3C800000u) {
        const float ax = std::bit_cast<float>(abs_u);
        const int sub = static_cast<int>(std::lrintf(ax * 512.0f));
        return static_cast<uint8_t>(sign | std::clamp(sub, 0, 8));
    }
    const uint32_t exp = abs_u >> 23;
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t rounded = mant + 0x0007FFFFu + ((mant >> 20) & 1u);
    const uint32_t e_fp8 = exp - 120u + (rounded >> 23);
    const uint32_t m_fp8 = (rounded >> 20) & 7u;
    if (e_fp8 > 15u || (e_fp8 == 15u && m_fp8 >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (e_fp8 << 3) | m_fp8);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

const checkpoint::TensorInfo* find_first(const checkpoint::Bundle& b,
                                         std::initializer_list<std::string_view> names) noexcept {
    for (std::string_view n : names) {
        if (const auto* t = b.find(n)) return t;
    }
    return nullptr;
}

const checkpoint::TensorInfo& require_first(const checkpoint::Bundle& b,
                                            std::initializer_list<std::string_view> names) {
    if (const auto* t = find_first(b, names)) return *t;
    std::string joined;
    for (std::string_view n : names) {
        if (!joined.empty()) joined += " | ";
        joined += n;
    }
    throw std::runtime_error("qwen4 vision weights: missing tensor (" + joined + ")");
}

std::vector<float> read_f32(const checkpoint::Bundle& b,
                            std::initializer_list<std::string_view> names,
                            std::size_t expected_numel) {
    const auto& t = require_first(b, names);
    std::vector<float> v = b.read_f32(t.name);
    if (v.size() != expected_numel) {
        throw std::runtime_error("qwen4 vision weights: " + t.name + " numel mismatch");
    }
    return v;
}

void copy_f32_padded(std::byte* base, std::size_t off, const std::vector<float>& vals,
                     std::size_t padded_count) noexcept {
    auto* dst = reinterpret_cast<float*>(base + off);
    std::memcpy(dst, vals.data(), vals.size() * sizeof(float));
    if (padded_count > vals.size()) {
        std::memset(dst + vals.size(), 0, (padded_count - vals.size()) * sizeof(float));
    }
}

void quantize_row_8bit(const float* src, std::size_t cols, gpu::VisionFormat fmt, uint8_t* dst,
                       float* out_scales) noexcept {
    constexpr std::size_t k_g = vk::k_weight_group;
    const std::size_t groups = cols / k_g;
    for (std::size_t g = 0; g < groups; ++g) {
        const float* x = src + g * k_g;
        float amax = 0.0f;
        for (std::size_t c = 0; c < k_g; ++c) amax = std::max(amax, std::fabs(x[c]));
        if (fmt == gpu::VisionFormat::fp8) {
            out_scales[g] = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
            const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
            uint8_t* d = dst + g * k_g;
            for (std::size_t c = 0; c < k_g; ++c) d[c] = f32_to_e4m3_host(x[c] * inv);
        } else {
            out_scales[g] = amax > 0.0f ? (amax / k_int8_max) : 1.0f;
            const float inv = amax > 0.0f ? (k_int8_max / amax) : 0.0f;
            auto* d = reinterpret_cast<int8_t*>(dst + g * k_g);
            for (std::size_t c = 0; c < k_g; ++c) {
                d[c] = static_cast<int8_t>(std::clamp(std::lrintf(x[c] * inv), -127L, 127L));
            }
        }
    }
}

void quantize_row_int4(const float* src, std::size_t cols, uint8_t* dst, float* out_group_scales,
                       float& out_row_scale, float& out_inv_row_scale) noexcept {
    constexpr std::size_t k_g = vk::k_int4_group;
    const std::size_t groups = cols / k_g;
    float row_amax = 0.0f;
    auto* sm_out = reinterpret_cast<uint32_t*>(out_group_scales);
    for (std::size_t g = 0; g < groups; ++g) {
        const float* x = src + g * k_g;
        float lo = x[0];
        float hi = x[0];
        for (std::size_t c = 1; c < k_g; ++c) {
            lo = std::min(lo, x[c]);
            hi = std::max(hi, x[c]);
        }
        const float span = hi - lo;
        const float scale = span > 0.0f ? (span / k_int4_levels) : 0.0f;
        const uint16_t s16 = f32_to_f16(scale);
        const uint16_t m16 = f32_to_f16(lo);
        sm_out[g] = static_cast<uint32_t>(s16) | (static_cast<uint32_t>(m16) << 16);
        const float sd = f16_to_f32(s16);
        const float md = f16_to_f32(m16);
        const float inv = sd > 0.0f ? (1.0f / sd) : 0.0f;
        row_amax = std::max(row_amax, std::max(std::fabs(md), std::fabs(md + k_int4_levels * sd)));
        uint8_t* d = dst + g * (k_g / 2);
        for (std::size_t c = 0; c < k_g; c += 2) {
            const int q0 = static_cast<int>(std::clamp(std::lrintf((x[c] - md) * inv), 0L, 15L));
            const int q1 =
                static_cast<int>(std::clamp(std::lrintf((x[c + 1] - md) * inv), 0L, 15L));
            d[c / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
    out_row_scale = row_amax > 0.0f ? (row_amax / k_fp8_max) : 1.0f;
    out_inv_row_scale = row_amax > 0.0f ? (k_fp8_max / row_amax) : 0.0f;
}

void pack_matrix(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                 std::size_t src_rows, std::size_t src_cols, std::size_t dst_rows,
                 std::size_t dst_cols, gpu::VisionFormat fmt, std::byte* dst_w, float* dst_scale,
                 float* dst_row_scale, float* dst_inv_row_scale) {
    SEPPIA_CHECK(dst_rows >= src_rows && dst_cols >= src_cols,
                 "qwen4 vision weights: invalid padded dimensions");
    const auto& t = require_first(b, names);
    const std::size_t src_elems = src_rows * src_cols;

    if (fmt == gpu::VisionFormat::bf16) {
        auto* out = reinterpret_cast<uint16_t*>(dst_w);
        if (src_rows == dst_rows && src_cols == dst_cols && t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == src_elems * sizeof(uint16_t),
                         "qwen4 vision weights: BF16 matrix size mismatch");
            if (t.data != nullptr) {
                std::memcpy(out, t.data, t.bytes);
            } else {
                b.read_bytes(t.name, out, t.bytes);
            }
            return;
        }
        std::memset(out, 0, dst_rows * dst_cols * sizeof(uint16_t));
        if (t.storage == weights::Storage::bf16 && t.data != nullptr) {
            SEPPIA_CHECK(t.bytes == src_elems * sizeof(uint16_t),
                         "qwen4 vision weights: BF16 matrix size mismatch");
            const auto* bf = reinterpret_cast<const uint16_t*>(t.data);
            for (std::size_t r = 0; r < src_rows; ++r) {
                std::memcpy(out + r * dst_cols, bf + r * src_cols, src_cols * sizeof(uint16_t));
            }
            return;
        }
        const std::vector<float> vals = b.read_f32(t.name);
        SEPPIA_CHECK(vals.size() == src_elems, "qwen4 vision weights: matrix numel mismatch");
        for (std::size_t r = 0; r < src_rows; ++r) {
            for (std::size_t c = 0; c < src_cols; ++c) {
                out[r * dst_cols + c] = f32_to_bf16(vals[r * src_cols + c]);
            }
        }
        return;
    }

    const std::size_t grp = static_cast<std::size_t>(group_size_for(fmt));
    SEPPIA_CHECK((dst_cols % grp) == 0, "qwen4 vision weights: cols not multiple of group");
    const std::size_t gpr = dst_cols / grp;
    auto* out = reinterpret_cast<uint8_t*>(dst_w);
    const std::size_t row_bytes = fmt == gpu::VisionFormat::int4 ? (dst_cols / 2) : dst_cols;

    std::vector<float> row_buf(dst_cols, 0.0f);
    auto emit_row = [&](std::size_t r) {
        if (fmt == gpu::VisionFormat::int4) {
            quantize_row_int4(row_buf.data(), dst_cols, out + r * row_bytes, dst_scale + r * gpr,
                              dst_row_scale[r], dst_inv_row_scale[r]);
        } else {
            quantize_row_8bit(row_buf.data(), dst_cols, fmt, out + r * row_bytes,
                              dst_scale + r * gpr);
        }
    };

    if (t.storage == weights::Storage::bf16 && t.data != nullptr) {
        SEPPIA_CHECK(t.bytes == src_elems * sizeof(uint16_t),
                     "qwen4 vision weights: BF16 matrix size mismatch");
        const auto* bf = reinterpret_cast<const uint16_t*>(t.data);
        for (std::size_t r = 0; r < src_rows; ++r) {
            const uint16_t* rptr = bf + r * src_cols;
            for (std::size_t c = 0; c < src_cols; ++c) row_buf[c] = bf16_to_f32(rptr[c]);
            for (std::size_t c = src_cols; c < dst_cols; ++c) row_buf[c] = 0.0f;
            emit_row(r);
        }
    } else {
        const std::vector<float> vals = b.read_f32(t.name);
        SEPPIA_CHECK(vals.size() == src_elems, "qwen4 vision weights: matrix numel mismatch");
        for (std::size_t r = 0; r < src_rows; ++r) {
            std::memcpy(row_buf.data(), vals.data() + r * src_cols, src_cols * sizeof(float));
            for (std::size_t c = src_cols; c < dst_cols; ++c) row_buf[c] = 0.0f;
            emit_row(r);
        }
    }
    if (dst_rows > src_rows) {
        std::fill(row_buf.begin(), row_buf.end(), 0.0f);
        for (std::size_t r = src_rows; r < dst_rows; ++r) emit_row(r);
    }
}

void pack_patch_embed(const checkpoint::Bundle& b, std::byte* dst) {
    constexpr std::size_t k_elems =
        static_cast<std::size_t>(vk::k_hidden) * static_cast<std::size_t>(vk::k_patch_dim);
    auto* out = reinterpret_cast<uint16_t*>(dst);
    if (const auto* t0 = b.find("v.patch_embd.weight")) {
        const std::vector<float> w0 = b.read_f32(t0->name);
        SEPPIA_CHECK(w0.size() == k_elems, "qwen4 vision: v.patch_embd.weight numel mismatch");
        if (const auto* t1 = b.find("v.patch_embd.weight.1")) {
            const std::vector<float> w1 = b.read_f32(t1->name);
            SEPPIA_CHECK(w1.size() == k_elems, "qwen4 vision: v.patch_embd.weight.1 numel mismatch");
            for (std::size_t i = 0; i < k_elems; ++i) out[i] = f32_to_bf16(w0[i] + w1[i]);
        } else {
            for (std::size_t i = 0; i < k_elems; ++i) out[i] = f32_to_bf16(w0[i]);
        }
        return;
    }
    const auto& st = require_first(b, {"model.visual.patch_embed.proj.weight"});
    const std::vector<float> w = b.read_f32(st.name);
    SEPPIA_CHECK(w.size() == 2 * k_elems,
                 "qwen4 vision: patch_embed.proj.weight temporal numel mismatch");
    constexpr std::size_t k_hw = static_cast<std::size_t>(vk::k_patch) * vk::k_patch;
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

std::size_t alloc_off(Bump& b, std::size_t bytes) noexcept {
    const std::size_t off = math::align_up(b.offset, k_align_bytes);
    b.offset = off;
    (void)b.alloc<std::byte>(bytes, k_align_bytes);
    return off;
}

void plan_weight_offsets(VisionWeights& w) noexcept {
    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    const bool has_row_scales = (w.format == gpu::VisionFormat::int4);
    const std::size_t grp = static_cast<std::size_t>(group_size_for(w.format));
    constexpr std::size_t k_h = vk::k_hidden;

    {
        Bump b = Bump::measure();
        w.prologue.patch_w = alloc_off(b, k_h * vk::k_patch_dim * sizeof(uint16_t));
        w.prologue.patch_b = alloc_off(b, k_h * sizeof(float));
        w.prologue.pos =
            alloc_off(b, static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h *
                             sizeof(float));
        w.prologue_bytes = b.used_bytes(k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return alloc_off(b, n * sizeof(float)); };
        auto mat = [&](std::size_t rows, std::size_t cols) {
            return alloc_off(b, matrix_bytes(rows, cols, w.format));
        };
        auto grp_sc = [&](std::size_t rows, std::size_t cols) {
            return has_scales ? f32(rows * (cols / grp)) : 0;
        };
        auto row_sc = [&](std::size_t rows) { return has_row_scales ? f32(rows) : 0; };

        w.layer.ln1_w = f32(k_h);
        w.layer.ln1_b = f32(k_h);
        w.layer.ln2_w = f32(k_h);
        w.layer.ln2_b = f32(k_h);
        w.layer.bqkv = f32(3 * k_h);
        w.layer.bo = f32(k_h);
        w.layer.bfc = f32(vk::k_mlp_dim_pad);
        w.layer.bproj = f32(k_h);

        w.layer.wqkv = mat(3 * k_h, k_h);
        w.layer.wqkv_scale = grp_sc(3 * k_h, k_h);
        w.layer.wqkv_row_scale = row_sc(3 * k_h);
        w.layer.wqkv_inv_row_scale = row_sc(3 * k_h);

        w.layer.wo = mat(k_h, k_h);
        w.layer.wo_scale = grp_sc(k_h, k_h);
        w.layer.wo_row_scale = row_sc(k_h);
        w.layer.wo_inv_row_scale = row_sc(k_h);

        w.layer.fc = mat(vk::k_mlp_dim_pad, k_h);
        w.layer.fc_scale = grp_sc(vk::k_mlp_dim_pad, k_h);
        w.layer.fc_row_scale = row_sc(vk::k_mlp_dim_pad);
        w.layer.fc_inv_row_scale = row_sc(vk::k_mlp_dim_pad);

        w.layer.proj = mat(k_h, vk::k_mlp_dim_pad);
        w.layer.proj_scale = grp_sc(k_h, vk::k_mlp_dim_pad);
        w.layer.proj_row_scale = row_sc(k_h);
        w.layer.proj_inv_row_scale = row_sc(k_h);

        w.layer_stride_bytes = b.used_bytes(k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return alloc_off(b, n * sizeof(float)); };
        auto mat = [&](std::size_t rows, std::size_t cols) {
            return alloc_off(b, matrix_bytes(rows, cols, w.format));
        };
        auto grp_sc = [&](std::size_t rows, std::size_t cols) {
            return has_scales ? f32(rows * (cols / grp)) : 0;
        };
        auto row_sc = [&](std::size_t rows) { return has_row_scales ? f32(rows) : 0; };

        w.epilogue.post_ln_w = f32(k_h);
        w.epilogue.post_ln_b = f32(k_h);
        w.epilogue.proj_in = mat(vk::k_merged, vk::k_merged);
        w.epilogue.proj_in_scale = grp_sc(vk::k_merged, vk::k_merged);
        w.epilogue.proj_in_row_scale = row_sc(vk::k_merged);
        w.epilogue.proj_in_inv_row_scale = row_sc(vk::k_merged);
        w.epilogue.proj_in_bias = f32(vk::k_merged);

        w.epilogue.proj_out = mat(vk::k_llm_hidden, vk::k_merged);
        w.epilogue.proj_out_scale = grp_sc(vk::k_llm_hidden, vk::k_merged);
        w.epilogue.proj_out_row_scale = row_sc(vk::k_llm_hidden);
        w.epilogue.proj_out_inv_row_scale = row_sc(vk::k_llm_hidden);
        w.epilogue.proj_out_bias = f32(vk::k_llm_hidden);

        w.epilogue_bytes = b.used_bytes(k_align_bytes);
    }

    Bump total = Bump::measure();
    w.prologue_off = alloc_off(total, w.prologue_bytes);
    w.layers_off = alloc_off(total, static_cast<std::size_t>(vk::k_layers) * w.layer_stride_bytes);
    w.epilogue_off = alloc_off(total, w.epilogue_bytes);
    w.total_bytes = total.used_bytes(k_align_bytes);
}

VisionWeights load_vision_weights(const std::filesystem::path& path, gpu::VisionFormat fmt,
                                  bool allow_resident, Stream stream) {
    SEPPIA_CHECK(fmt != gpu::VisionFormat::auto_pick,
                 "qwen4 vision weights: format must be resolved before loading");
    const checkpoint::Bundle bundle(path);

    VisionWeights w{};
    w.format = fmt;
    for (int i = 0; i < vk::k_rope_freqs; ++i) {
        w.inv_freq[static_cast<std::size_t>(i)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(vk::k_rope_theta),
                           static_cast<double>(2 * i) / static_cast<double>(vk::k_head_dim / 2)));
    }
    plan_weight_offsets(w);

    if (auto pinned = cuda::try_pin(w.total_bytes)) {
        w.host_pinned = std::move(*pinned);
    } else {
        w.host_fallback.resize(w.total_bytes);
    }
    auto* base =
        w.host_pinned ? static_cast<std::byte*>(w.host_pinned.data()) : w.host_fallback.data();
    std::memset(base, 0, w.total_bytes);

    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    const bool has_row_scales = (w.format == gpu::VisionFormat::int4);
    constexpr std::size_t k_h = vk::k_hidden;

    std::byte* pb = base + w.prologue_off;
    pack_patch_embed(bundle, pb + w.prologue.patch_w);
    copy_f32_padded(pb, w.prologue.patch_b,
                    read_f32(bundle, {"model.visual.patch_embed.proj.bias", "v.patch_embd.bias"},
                             k_h),
                    k_h);
    copy_f32_padded(pb, w.prologue.pos,
                    read_f32(bundle, {"model.visual.pos_embed.weight", "v.position_embd.weight"},
                             static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h),
                    static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h);

    auto load_layer = [&](int i) {
        std::byte* lb = base + w.layers_off + static_cast<std::size_t>(i) * w.layer_stride_bytes;
        const std::string sp = "model.visual.blocks." + std::to_string(i) + ".";
        const std::string gp = "v.blk." + std::to_string(i) + ".";
        auto fptr = [&](std::size_t off, bool enabled) -> float* {
            return enabled ? reinterpret_cast<float*>(lb + off) : nullptr;
        };

        copy_f32_padded(lb, w.layer.ln1_w,
                        read_f32(bundle, {sp + "norm1.weight", gp + "ln1.weight"}, k_h), k_h);
        copy_f32_padded(lb, w.layer.ln1_b,
                        read_f32(bundle, {sp + "norm1.bias", gp + "ln1.bias"}, k_h), k_h);
        copy_f32_padded(lb, w.layer.ln2_w,
                        read_f32(bundle, {sp + "norm2.weight", gp + "ln2.weight"}, k_h), k_h);
        copy_f32_padded(lb, w.layer.ln2_b,
                        read_f32(bundle, {sp + "norm2.bias", gp + "ln2.bias"}, k_h), k_h);

        pack_matrix(bundle, {sp + "attn.qkv.weight", gp + "attn_qkv.weight"}, 3 * k_h, k_h,
                    3 * k_h, k_h, w.format, lb + w.layer.wqkv,
                    fptr(w.layer.wqkv_scale, has_scales),
                    fptr(w.layer.wqkv_row_scale, has_row_scales),
                    fptr(w.layer.wqkv_inv_row_scale, has_row_scales));
        copy_f32_padded(lb, w.layer.bqkv,
                        read_f32(bundle, {sp + "attn.qkv.bias", gp + "attn_qkv.bias"}, 3 * k_h),
                        3 * k_h);

        pack_matrix(bundle, {sp + "attn.proj.weight", gp + "attn_out.weight"}, k_h, k_h, k_h, k_h,
                    w.format, lb + w.layer.wo, fptr(w.layer.wo_scale, has_scales),
                    fptr(w.layer.wo_row_scale, has_row_scales),
                    fptr(w.layer.wo_inv_row_scale, has_row_scales));
        copy_f32_padded(lb, w.layer.bo,
                        read_f32(bundle, {sp + "attn.proj.bias", gp + "attn_out.bias"}, k_h), k_h);

        pack_matrix(bundle, {sp + "mlp.linear_fc1.weight", gp + "ffn_up.weight"}, vk::k_mlp_dim,
                    k_h, vk::k_mlp_dim_pad, k_h, w.format, lb + w.layer.fc,
                    fptr(w.layer.fc_scale, has_scales), fptr(w.layer.fc_row_scale, has_row_scales),
                    fptr(w.layer.fc_inv_row_scale, has_row_scales));
        copy_f32_padded(lb, w.layer.bfc,
                        read_f32(bundle, {sp + "mlp.linear_fc1.bias", gp + "ffn_up.bias"},
                                 vk::k_mlp_dim),
                        vk::k_mlp_dim_pad);

        pack_matrix(bundle, {sp + "mlp.linear_fc2.weight", gp + "ffn_down.weight"}, k_h,
                    vk::k_mlp_dim, k_h, vk::k_mlp_dim_pad, w.format, lb + w.layer.proj,
                    fptr(w.layer.proj_scale, has_scales),
                    fptr(w.layer.proj_row_scale, has_row_scales),
                    fptr(w.layer.proj_inv_row_scale, has_row_scales));
        copy_f32_padded(lb, w.layer.bproj,
                        read_f32(bundle, {sp + "mlp.linear_fc2.bias", gp + "ffn_down.bias"}, k_h),
                        k_h);
    };

    auto load_epilogue = [&]() {
        std::byte* eb = base + w.epilogue_off;
        auto fptr = [&](std::size_t off, bool enabled) -> float* {
            return enabled ? reinterpret_cast<float*>(eb + off) : nullptr;
        };
        copy_f32_padded(eb, w.epilogue.post_ln_w,
                        read_f32(bundle, {"model.visual.merger.norm.weight", "v.post_ln.weight"},
                                 k_h),
                        k_h);
        copy_f32_padded(eb, w.epilogue.post_ln_b,
                        read_f32(bundle, {"model.visual.merger.norm.bias", "v.post_ln.bias"}, k_h),
                        k_h);
        pack_matrix(bundle, {"model.visual.merger.linear_fc1.weight", "mm.0.weight"}, vk::k_merged,
                    vk::k_merged, vk::k_merged, vk::k_merged, w.format, eb + w.epilogue.proj_in,
                    fptr(w.epilogue.proj_in_scale, has_scales),
                    fptr(w.epilogue.proj_in_row_scale, has_row_scales),
                    fptr(w.epilogue.proj_in_inv_row_scale, has_row_scales));
        copy_f32_padded(eb, w.epilogue.proj_in_bias,
                        read_f32(bundle, {"model.visual.merger.linear_fc1.bias", "mm.0.bias"},
                                 vk::k_merged),
                        vk::k_merged);
        pack_matrix(bundle, {"model.visual.merger.linear_fc2.weight", "mm.2.weight"},
                    vk::k_llm_hidden, vk::k_merged, vk::k_llm_hidden, vk::k_merged, w.format,
                    eb + w.epilogue.proj_out, fptr(w.epilogue.proj_out_scale, has_scales),
                    fptr(w.epilogue.proj_out_row_scale, has_row_scales),
                    fptr(w.epilogue.proj_out_inv_row_scale, has_row_scales));
        copy_f32_padded(eb, w.epilogue.proj_out_bias,
                        read_f32(bundle, {"model.visual.merger.linear_fc2.bias", "mm.2.bias"},
                                 vk::k_llm_hidden),
                        vk::k_llm_hidden);
    };

    const unsigned n_threads =
        std::min<unsigned>(8u, std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<int> next_job{0};
    std::mutex err_mu;
    std::exception_ptr err_ptr;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            try {
                for (;;) {
                    const int job = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (job < vk::k_layers) {
                        load_layer(job);
                    } else if (job == vk::k_layers) {
                        load_epilogue();
                    } else {
                        break;
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err_ptr) err_ptr = std::current_exception();
            }
        });
    }
    for (auto& th : workers) th.join();
    if (err_ptr) std::rethrow_exception(err_ptr);

    if (allow_resident || env::flag("SEPPIA_VISION_RESIDENT")) {
        std::size_t free_bytes = 0;
        std::size_t total_vram = 0;
        if (cudaMemGetInfo(&free_bytes, &total_vram) == cudaSuccess &&
            free_bytes > w.total_bytes + k_resident_headroom_bytes) {
            cuda::DeviceBuffer dev(w.total_bytes);
            CUDA_CHECK(cudaMemcpyAsync(dev.data(), base, w.total_bytes, cudaMemcpyHostToDevice,
                                       stream));
            cuda::sync_setup(stream);
            w.device_resident = std::move(dev);
            w.host_pinned = cuda::PinnedHost{};
            w.host_fallback.clear();
            w.host_fallback.shrink_to_fit();
        }
    }

    return w;
}

int rank_mmproj_name(const std::filesystem::path& p) {
    const std::string low = to_lower_ascii(p.filename().string());
    if (low.find("bf16") != std::string::npos) return 0;
    if (low.find("f16") != std::string::npos) return 1;
    if (low.find("f32") != std::string::npos) return 2;
    return 3;
}

std::optional<std::filesystem::path> scan_dir_for_mmproj(const std::filesystem::path& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return std::nullopt;
    std::vector<std::filesystem::path> matches;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec || !entry.is_regular_file(ec)) continue;
        const std::string name = to_lower_ascii(entry.path().filename().string());
        if (name.rfind("mmproj", 0) == 0 && name.size() > 5 &&
            name.compare(name.size() - 5, 5, ".gguf") == 0) {
            matches.push_back(entry.path());
        }
    }
    std::sort(matches.begin(), matches.end(), [](const auto& a, const auto& b) {
        const int ra = rank_mmproj_name(a);
        const int rb = rank_mmproj_name(b);
        return ra != rb ? (ra < rb) : (a.filename().string() < b.filename().string());
    });
    for (const auto& cand : matches) {
        try {
            if (has_vision_weights(cand)) return cand;
        } catch (...) {
        }
    }
    return std::nullopt;
}

}  // namespace

bool has_vision_weights(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    const checkpoint::Bundle b(path);
    return find_first(b, {"model.visual.merger.linear_fc2.weight", "mm.2.weight"}) != nullptr;
}

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path) {
    if (model_path.empty()) return std::nullopt;
    try {
        if (has_vision_weights(model_path)) return model_path;
    } catch (...) {
    }
    std::error_code ec;
    const std::filesystem::path base_dir =
        std::filesystem::is_directory(model_path, ec) ? model_path : model_path.parent_path();
    if (auto hit = scan_dir_for_mmproj(base_dir)) return hit;
    const std::filesystem::path parent = base_dir.parent_path();
    if (!parent.empty() && parent != base_dir) {
        if (auto hit = scan_dir_for_mmproj(parent)) return hit;
    }
    return std::nullopt;
}

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                             const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream,
                             bool allow_resident)
    : stream_(stream),
      facts_(facts),
      paths_(paths),
      weights_(load_vision_weights(
          path, fmt == gpu::VisionFormat::auto_pick ? gpu::VisionFormat::int8 : fmt, allow_resident,
          stream)),
      copy_stream_(cuda::OwnedStream::create()),
      h2d_done_{cuda::Event::create(), cuda::Event::create()},
      compute_done_{cuda::Event::create(), cuda::Event::create()} {}

cuda::DeviceBuffer VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "qwen4::VisionEncoder::encode: invalid image");
    const auto t0 = std::chrono::steady_clock::now();
    const VisionWeights& w = weights_;
    const int rows = math::ceil_div(height_px, vk::k_tile);
    const int cols = math::ceil_div(width_px, vk::k_tile);
    const int n_tiles = rows * cols;
    const int seq_valid = 4 * n_tiles;
    const int sp = math::align_up(seq_valid, 64);
    const int tiles_padded = padded_tokens(n_tiles);
    const int ck = std::min(sp, vk::k_token_chunk);
    const int merge_ck = std::min(tiles_padded, vk::k_token_chunk / 4);
    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    const bool has_row_scales = (w.format == gpu::VisionFormat::int4);
    const bool resident = w.is_resident();
    const bool use_fp8 = has_row_scales && facts_.has_fp8;

    cuda::DeviceBuffer out(static_cast<std::size_t>(tiles_padded) * vk::k_llm_hidden *
                           sizeof(uint16_t));

    const std::size_t stage_bytes =
        resident ? 0
                 : std::max({2 * w.layer_stride_bytes, w.prologue_bytes, w.epilogue_bytes});
    const std::size_t gemm_elems =
        std::max({static_cast<std::size_t>(ck) * vk::k_mlp_dim_pad,
                  static_cast<std::size_t>(merge_ck) * vk::k_merged,
                  static_cast<std::size_t>(sp) * vk::k_hidden / 2});
    const std::size_t w_deq_elems =
        w.format == gpu::VisionFormat::bf16
            ? 0
            : std::max(static_cast<std::size_t>(vk::k_mlp_dim_pad) * vk::k_hidden,
                       static_cast<std::size_t>(vk::k_merge_n_chunk) * vk::k_merged);

    auto run_pass = [&](nn::Ctx& c) {
        auto blas_ws = c.alloc_ws(k_blas_ws_bytes);
        auto stage = stage_bytes > 0 ? c.alloc_ws(stage_bytes) : nn::Workspace{};
        auto inv_freq = c.alloc<float>(vk::k_rope_freqs, 1);
        auto h = c.alloc<float>(sp, vk::k_hidden);
        auto w_bf16 =
            w_deq_elems > 0 ? c.alloc<uint16_t>(1, static_cast<int>(w_deq_elems))
                            : nn::Tensor<uint16_t>{};
        auto gemm_f32 = c.alloc<float>(1, static_cast<int>(gemm_elems));

        const vk::BlasScratch blas{blas_ws.data, blas_ws.bytes, paths_.prefill_gemm, facts_.sms,
                                   facts_.has_fp8};
        auto* stage_base = static_cast<std::byte*>(stage.data);
        const auto* res_base =
            resident ? static_cast<const std::byte*>(w.device_resident.data()) : nullptr;
        std::byte* slots[2] = {stage_base, stage_base + w.layer_stride_bytes};

        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(inv_freq.data, w.inv_freq.data(),
                                       vk::k_rope_freqs * sizeof(float), cudaMemcpyHostToDevice,
                                       c.stream));
            if (!resident) {
                CUDA_CHECK(cudaMemcpyAsync(stage_base, w.host_base() + w.prologue_off,
                                           w.prologue_bytes, cudaMemcpyHostToDevice,
                                           copy_stream_.get()));
                h2d_done_[0].record(copy_stream_.get());
            }
        }

        {
            auto pro_scope = c.scope();
            const std::size_t rgb_bytes =
                static_cast<std::size_t>(height_px) * static_cast<std::size_t>(width_px) * 3;
            auto rgb_dev = c.alloc_ws(rgb_bytes);
            auto patches_bf16 = c.alloc<uint16_t>(sp, vk::k_patch_dim);
            auto patches_f32 = c.alloc<float>(sp, vk::k_hidden);
            if (!c.is_measuring()) {
                CUDA_CHECK(cudaMemcpyAsync(rgb_dev.data, rgb, rgb_bytes, cudaMemcpyHostToDevice,
                                           c.stream));
                vk::patchify(static_cast<const uint8_t*>(rgb_dev.data), height_px, width_px, rows,
                             cols, patches_bf16.data, sp, c.stream);
                const std::byte* pro_ptr = resident ? (res_base + w.prologue_off) : stage_base;
                if (!resident) h2d_done_[0].wait(c.stream);
                const auto* patch_w =
                    reinterpret_cast<const uint16_t*>(pro_ptr + w.prologue.patch_w);
                vk::gemm_bf16(patches_bf16.data, vk::k_patch_dim, patch_w, vk::k_patch_dim,
                              patches_f32.data, vk::k_hidden, true, sp, vk::k_hidden,
                              vk::k_patch_dim, blas, c.stream);
                const auto* patch_b = reinterpret_cast<const float*>(pro_ptr + w.prologue.patch_b);
                const auto* pos_table = reinterpret_cast<const float*>(pro_ptr + w.prologue.pos);
                vk::embed_assemble(patches_f32.data, patch_b, pos_table, rows, cols, h.data, sp,
                                   c.stream);
                if (!resident) {
                    compute_done_[0].record(c.stream);
                    compute_done_[1].record(c.stream);
                    compute_done_[0].wait(copy_stream_.get());
                    CUDA_CHECK(cudaMemcpyAsync(slots[0], w.host_base() + w.layers_off,
                                               w.layer_stride_bytes, cudaMemcpyHostToDevice,
                                               copy_stream_.get()));
                    h2d_done_[0].record(copy_stream_.get());
                }
            }
        }

        {
            auto layers_scope = c.scope();
            auto xb_bf16 = c.alloc<uint16_t>(ck, vk::k_hidden);
            auto qkv = c.alloc<uint16_t>(3 * vk::k_heads * sp, vk::k_head_dim_pad);
            auto act_bf16 = c.alloc<uint16_t>(ck, vk::k_mlp_dim_pad);
            auto x_fp8 = use_fp8 ? c.alloc<uint8_t>(ck, vk::k_hidden) : nn::Tensor<uint8_t>{};
            auto x_scale = use_fp8 ? c.alloc<float>(ck, 1) : nn::Tensor<float>{};

            if (!c.is_measuring()) {
                uint16_t* q = qkv.data;
                uint16_t* k =
                    q + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim_pad;
                uint16_t* v =
                    k + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim_pad;

                for (int i = 0; i < vk::k_layers; ++i) {
                    const int cur = i & 1;
                    const int nxt = cur ^ 1;
                    const std::byte* lb = nullptr;
                    if (resident) {
                        lb = res_base + w.layers_off +
                             static_cast<std::size_t>(i) * w.layer_stride_bytes;
                    } else {
                        if (i + 1 < vk::k_layers) {
                            compute_done_[nxt].wait(copy_stream_.get());
                            CUDA_CHECK(cudaMemcpyAsync(
                                slots[nxt],
                                w.host_base() + w.layers_off +
                                    static_cast<std::size_t>(i + 1) * w.layer_stride_bytes,
                                w.layer_stride_bytes, cudaMemcpyHostToDevice, copy_stream_.get()));
                            h2d_done_[nxt].record(copy_stream_.get());
                        }
                        h2d_done_[cur].wait(c.stream);
                        lb = slots[cur];
                    }

                    auto fptr = [&](std::size_t off, bool enabled) -> const float* {
                        return enabled ? reinterpret_cast<const float*>(lb + off) : nullptr;
                    };
                    vk::AttentionWeights aw{
                        reinterpret_cast<const float*>(lb + w.layer.ln1_w),
                        reinterpret_cast<const float*>(lb + w.layer.ln1_b),
                        lb + w.layer.wqkv,
                        fptr(w.layer.wqkv_scale, has_scales),
                        fptr(w.layer.wqkv_row_scale, has_row_scales),
                        fptr(w.layer.wqkv_inv_row_scale, has_row_scales),
                        reinterpret_cast<const float*>(lb + w.layer.bqkv),
                        lb + w.layer.wo,
                        fptr(w.layer.wo_scale, has_scales),
                        fptr(w.layer.wo_row_scale, has_row_scales),
                        fptr(w.layer.wo_inv_row_scale, has_row_scales),
                        reinterpret_cast<const float*>(lb + w.layer.bo),
                        inv_freq.data,
                    };
                    vk::AttentionScratch as{xb_bf16.data, x_fp8.data, x_scale.data, w_bf16.data,
                                            gemm_f32.data, q, k, v};
                    vk::attention_block(h.data, rows, cols, sp, w.format, aw, as, blas, c.stream);

                    vk::MlpWeights mw{
                        reinterpret_cast<const float*>(lb + w.layer.ln2_w),
                        reinterpret_cast<const float*>(lb + w.layer.ln2_b),
                        lb + w.layer.fc,
                        fptr(w.layer.fc_scale, has_scales),
                        fptr(w.layer.fc_row_scale, has_row_scales),
                        fptr(w.layer.fc_inv_row_scale, has_row_scales),
                        reinterpret_cast<const float*>(lb + w.layer.bfc),
                        lb + w.layer.proj,
                        fptr(w.layer.proj_scale, has_scales),
                        fptr(w.layer.proj_row_scale, has_row_scales),
                        fptr(w.layer.proj_inv_row_scale, has_row_scales),
                        reinterpret_cast<const float*>(lb + w.layer.bproj),
                    };
                    vk::MlpScratch ms{xb_bf16.data, x_fp8.data, x_scale.data, w_bf16.data,
                                      gemm_f32.data, act_bf16.data};
                    vk::mlp_block(h.data, sp, w.format, mw, ms, blas, c.stream);

                    if (!resident) compute_done_[cur].record(c.stream);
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
                const std::byte* eb = nullptr;
                if (resident) {
                    eb = res_base + w.epilogue_off;
                } else {
                    compute_done_[(vk::k_layers - 1) & 1].wait(copy_stream_.get());
                    CUDA_CHECK(cudaMemcpyAsync(stage_base, w.host_base() + w.epilogue_off,
                                               w.epilogue_bytes, cudaMemcpyHostToDevice,
                                               copy_stream_.get()));
                    h2d_done_[0].record(copy_stream_.get());
                    h2d_done_[0].wait(c.stream);
                    eb = stage_base;
                }
                auto fptr = [&](std::size_t off, bool enabled) -> const float* {
                    return enabled ? reinterpret_cast<const float*>(eb + off) : nullptr;
                };
                vk::MergeWeights mgw{
                    reinterpret_cast<const float*>(eb + w.epilogue.post_ln_w),
                    reinterpret_cast<const float*>(eb + w.epilogue.post_ln_b),
                    eb + w.epilogue.proj_in,
                    fptr(w.epilogue.proj_in_scale, has_scales),
                    fptr(w.epilogue.proj_in_row_scale, has_row_scales),
                    fptr(w.epilogue.proj_in_inv_row_scale, has_row_scales),
                    reinterpret_cast<const float*>(eb + w.epilogue.proj_in_bias),
                    eb + w.epilogue.proj_out,
                    fptr(w.epilogue.proj_out_scale, has_scales),
                    fptr(w.epilogue.proj_out_row_scale, has_row_scales),
                    fptr(w.epilogue.proj_out_inv_row_scale, has_row_scales),
                    reinterpret_cast<const float*>(eb + w.epilogue.proj_out_bias),
                };
                vk::MergeScratch mgs{in_bf16.data, x_fp8.data, x_scale.data, w_bf16.data,
                                     gemm_f32.data, mid_bf16.data};
                vk::merge_project(h.data, n_tiles, tiles_padded, w.format, mgw, mgs,
                                  static_cast<uint16_t*>(out.data()), blas, c.stream);
            }
        }
    };

    nn::Ctx m = nn::Ctx::measure();
    run_pass(m);
    cuda::DeviceBuffer work(m.total_bytes());
    nn::Ctx c = nn::Ctx::over(work.data(), work.bytes(), stream_);
    run_pass(c);
    cuda::sync_setup(stream_);
    last_encode_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace seppia::models::qwen4
