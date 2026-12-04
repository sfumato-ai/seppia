#include "models/inkling2/vision.h"
#include "nn/ctx.h"
#include "nn/norm.h"

#include "core/cuda/check.h"
#include "core/host/bump.h"
#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "models/inkling2/arch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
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

namespace seppia::models::inkling2 {
namespace {

namespace vk = kernels::vision;

constexpr std::size_t k_align_bytes = 256;
constexpr std::size_t k_blas_ws_bytes = std::size_t{8} << 20;
constexpr float k_fp8_max = 448.0f;
constexpr float k_int8_max = 127.0f;

std::size_t matrix_elem_bytes(gpu::VisionFormat fmt) noexcept {
    return fmt == gpu::VisionFormat::bf16 ? sizeof(uint16_t) : sizeof(uint8_t);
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
    throw std::runtime_error("vision weights: missing tensor (" + joined + ")");
}

std::vector<float> read_f32(const checkpoint::Bundle& b,
                            std::initializer_list<std::string_view> names,
                            std::size_t expected_numel) {
    const auto& t = require_first(b, names);
    std::vector<float> v = b.read_f32(t.name);
    if (v.size() != expected_numel) {
        throw std::runtime_error("vision weights: " + t.name + " numel mismatch");
    }
    return v;
}

void copy_f32_into(std::byte* base, std::size_t off, const std::vector<float>& vals) noexcept {
    std::memcpy(base + off, vals.data(), vals.size() * sizeof(float));
}

void pack_bf16_matrix(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                      std::size_t rows, std::size_t cols, std::byte* dst) {
    const auto& t = require_first(b, names);
    const std::size_t elems = rows * cols;
    if (t.storage == weights::Storage::bf16) {
        SEPPIA_CHECK(t.bytes == elems * sizeof(uint16_t),
                     "vision weights: BF16 matrix size mismatch");
        if (t.data != nullptr) {
            std::memcpy(dst, t.data, t.bytes);
        } else {
            b.read_bytes(t.name, dst, t.bytes);
        }
        return;
    }
    const std::vector<float> vals = b.read_f32(t.name);
    SEPPIA_CHECK(vals.size() == elems, "vision weights: matrix numel mismatch");
    auto* out = reinterpret_cast<uint16_t*>(dst);
    for (std::size_t i = 0; i < elems; ++i) out[i] = f32_to_bf16(vals[i]);
}

void quantize_groups(const float* src, std::size_t cols, gpu::VisionFormat fmt, uint8_t* dst,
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

void pack_matrix(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                 std::size_t rows, std::size_t cols, gpu::VisionFormat fmt, std::byte* dst_w,
                 float* dst_scale) {
    if (fmt == gpu::VisionFormat::bf16) {
        pack_bf16_matrix(b, names, rows, cols, dst_w);
        return;
    }
    SEPPIA_CHECK((cols % vk::k_weight_group) == 0, "vision weights: cols not multiple of group");
    const std::size_t gpr = cols / vk::k_weight_group;
    const auto& t = require_first(b, names);
    const std::size_t elems = rows * cols;
    auto* out = reinterpret_cast<uint8_t*>(dst_w);
    if (t.storage == weights::Storage::bf16 && t.data != nullptr) {
        SEPPIA_CHECK(t.bytes == elems * sizeof(uint16_t),
                     "vision weights: BF16 matrix size mismatch");
        const auto* bf = reinterpret_cast<const uint16_t*>(t.data);
        std::vector<float> row_buf(cols);
        for (std::size_t r = 0; r < rows; ++r) {
            const uint16_t* rptr = bf + r * cols;
            for (std::size_t c = 0; c < cols; ++c) row_buf[c] = bf16_to_f32(rptr[c]);
            quantize_groups(row_buf.data(), cols, fmt, out + r * cols, dst_scale + r * gpr);
        }
        return;
    }
    const std::vector<float> vals = b.read_f32(t.name);
    SEPPIA_CHECK(vals.size() == elems, "vision weights: matrix numel mismatch");
    for (std::size_t r = 0; r < rows; ++r) {
        quantize_groups(vals.data() + r * cols, cols, fmt, out + r * cols, dst_scale + r * gpr);
    }
}

std::size_t alloc_off(Bump& b, std::size_t bytes) noexcept {
    const std::size_t off = math::align_up(b.offset, k_align_bytes);
    b.offset = off;
    (void)b.alloc<std::byte>(bytes, k_align_bytes);
    return off;
}

void plan_weight_offsets(VisionWeights& w) noexcept {
    const std::size_t eb = matrix_elem_bytes(w.format);
    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    constexpr std::size_t k_h = vk::k_hidden;

    {
        Bump b = Bump::measure();
        w.prologue.patch_w = alloc_off(b, k_h * vk::k_patch_dim * sizeof(uint16_t));
        w.prologue.pos =
            alloc_off(b, static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h * sizeof(float));
        w.prologue.cls = alloc_off(b, k_h * sizeof(float));
        w.prologue.ln_pre_w = alloc_off(b, k_h * sizeof(float));
        w.prologue.ln_pre_b = alloc_off(b, k_h * sizeof(float));
        w.prologue_bytes = b.used_bytes(k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return alloc_off(b, n * sizeof(float)); };
        auto mat = [&](std::size_t rows, std::size_t cols) { return alloc_off(b, rows * cols * eb); };
        w.layer.ln1_w = f32(k_h);
        w.layer.ln1_b = f32(k_h);
        w.layer.ln2_w = f32(k_h);
        w.layer.ln2_b = f32(k_h);
        w.layer.ls1 = f32(k_h);
        w.layer.ls2 = f32(k_h);
        w.layer.bqkv = f32(3 * k_h);
        w.layer.bo = f32(k_h);
        w.layer.bfc = f32(vk::k_mlp_dim);
        w.layer.bproj = f32(k_h);
        w.layer.wqkv = mat(3 * k_h, k_h);
        w.layer.wo = mat(k_h, k_h);
        w.layer.fc = mat(vk::k_mlp_dim, k_h);
        w.layer.proj = mat(k_h, vk::k_mlp_dim);
        if (has_scales) {
            constexpr std::size_t k_gh = k_h / vk::k_weight_group;
            constexpr std::size_t k_gm = vk::k_mlp_dim / vk::k_weight_group;
            w.layer.wqkv_scale = f32(3 * k_h * k_gh);
            w.layer.wo_scale = f32(k_h * k_gh);
            w.layer.fc_scale = f32(vk::k_mlp_dim * k_gh);
            w.layer.proj_scale = f32(k_h * k_gm);
        }
        w.layer_stride_bytes = b.used_bytes(k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        w.epilogue.proj_in = alloc_off(b, std::size_t(vk::k_merged) * vk::k_merged * eb);
        w.epilogue.proj_out = alloc_off(b, std::size_t(k_hidden) * vk::k_merged * eb);
        if (has_scales) {
            constexpr std::size_t k_gm = vk::k_merged / vk::k_weight_group;
            w.epilogue.proj_in_scale = alloc_off(b, std::size_t(vk::k_merged) * k_gm * sizeof(float));
            w.epilogue.proj_out_scale = alloc_off(b, std::size_t(k_hidden) * k_gm * sizeof(float));
        }
        w.epilogue_bytes = b.used_bytes(k_align_bytes);
    }

    w.prologue_off = 0;
    w.layers_off = w.prologue_bytes;
    w.epilogue_off = w.layers_off + static_cast<std::size_t>(vk::k_layers) * w.layer_stride_bytes;
    w.host_bytes = w.epilogue_off + w.epilogue_bytes;
}

VisionWeights load_vision_weights(const std::filesystem::path& path, gpu::VisionFormat fmt) {
    SEPPIA_CHECK(fmt != gpu::VisionFormat::auto_pick,
                 "load_vision_weights: format must be resolved before loading");
    const checkpoint::Bundle bundle(path);
    if (find_first(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight",
                            "mm.2.weight"}) == nullptr) {
        throw std::runtime_error("vision weights: no vision tower in " + path.string());
    }

    constexpr std::size_t k_h = vk::k_hidden;
    VisionWeights w{};
    w.format = fmt;
    plan_weight_offsets(w);
    SEPPIA_CHECK(w.prologue_bytes <= w.layer_stride_bytes,
                 "vision weights: prologue exceeds layer staging slot");

    std::byte* base = nullptr;
    if (auto pinned = cuda::try_pin(w.host_bytes)) {
        w.host_pinned = std::move(*pinned);
        base = static_cast<std::byte*>(w.host_pinned.data());
    } else {
        w.host_fallback.resize(w.host_bytes);
        base = w.host_fallback.data();
    }

    for (int i = 0; i < vk::k_rope_freqs; ++i) {
        w.inv_freq[static_cast<std::size_t>(i)] =
            1.0f / std::pow(10000.0f, static_cast<float>(2 * i) /
                                          static_cast<float>(2 * vk::k_rope_freqs));
    }

    std::byte* pro_base = base + w.prologue_off;
    pack_bf16_matrix(bundle,
                     {"model.visual.backbone.embeddings.patch_embedding.weight",
                      "v.patch_embd.weight"},
                     k_h, vk::k_patch_dim, pro_base + w.prologue.patch_w);
    copy_f32_into(pro_base, w.prologue.pos,
                  read_f32(bundle,
                           {"model.visual.backbone.embeddings.position_embedding",
                            "v.position_embd.weight", "v.position_embd"},
                           static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h));
    std::vector<float> cls = read_f32(
        bundle, {"model.visual.backbone.embeddings.class_embedding", "v.class_embd"}, k_h);
    const std::vector<float> cls_pos = read_f32(
        bundle, {"model.visual.backbone.embeddings.cls_position_embedding", "v.cls_position_embd"},
        k_h);
    for (std::size_t c = 0; c < k_h; ++c) cls[c] += cls_pos[c];
    copy_f32_into(pro_base, w.prologue.cls, cls);
    copy_f32_into(pro_base, w.prologue.ln_pre_w,
                  read_f32(bundle, {"model.visual.backbone.ln_pre.weight", "v.pre_ln.weight"}, k_h));
    copy_f32_into(pro_base, w.prologue.ln_pre_b,
                  read_f32(bundle, {"model.visual.backbone.ln_pre.bias", "v.pre_ln.bias"}, k_h));

    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    const std::size_t eb = matrix_elem_bytes(w.format);

    auto load_layer = [&](int i) {
        std::byte* lb = base + w.layers_off + static_cast<std::size_t>(i) * w.layer_stride_bytes;
        const std::string sp = "model.visual.backbone.layers." + std::to_string(i) + ".";
        const std::string gp = "v.blk." + std::to_string(i) + ".";
        copy_f32_into(lb, w.layer.ln1_w, read_f32(bundle, {sp + "ln_1.weight", gp + "ln1.weight"}, k_h));
        copy_f32_into(lb, w.layer.ln1_b, read_f32(bundle, {sp + "ln_1.bias", gp + "ln1.bias"}, k_h));
        copy_f32_into(lb, w.layer.ln2_w, read_f32(bundle, {sp + "ln_2.weight", gp + "ln2.weight"}, k_h));
        copy_f32_into(lb, w.layer.ln2_b, read_f32(bundle, {sp + "ln_2.bias", gp + "ln2.bias"}, k_h));
        copy_f32_into(lb, w.layer.ls1,
                      read_f32(bundle, {sp + "ls_1.gamma", gp + "ls1.gamma", gp + "ls_1.gamma"}, k_h));
        copy_f32_into(lb, w.layer.ls2,
                      read_f32(bundle, {sp + "ls_2.gamma", gp + "ls2.gamma", gp + "ls_2.gamma"}, k_h));

        std::vector<float> bqkv;
        bqkv.reserve(3 * k_h);
        const std::array<std::pair<const char*, const char*>, 3> qkv_names = {
            std::pair{"q_proj", "attn_q"},
            std::pair{"k_proj", "attn_k"},
            std::pair{"v_proj", "attn_v"},
        };
        auto* wqkv_s = has_scales ? reinterpret_cast<float*>(lb + w.layer.wqkv_scale) : nullptr;
        for (int part = 0; part < 3; ++part) {
            const auto [sn, gn] = qkv_names[static_cast<std::size_t>(part)];
            pack_matrix(bundle, {sp + "self_attn." + sn + ".weight", gp + gn + ".weight"}, k_h, k_h,
                        w.format, lb + w.layer.wqkv + static_cast<std::size_t>(part) * k_h * k_h * eb,
                        wqkv_s ? wqkv_s + static_cast<std::size_t>(part) * k_h *
                                              (k_h / vk::k_weight_group)
                               : nullptr);
            const std::vector<float> b =
                read_f32(bundle, {sp + "self_attn." + sn + ".bias", gp + gn + ".bias"}, k_h);
            bqkv.insert(bqkv.end(), b.begin(), b.end());
        }
        copy_f32_into(lb, w.layer.bqkv, bqkv);

        pack_matrix(bundle, {sp + "self_attn.out_proj.weight", gp + "attn_out.weight"}, k_h, k_h,
                    w.format, lb + w.layer.wo,
                    has_scales ? reinterpret_cast<float*>(lb + w.layer.wo_scale) : nullptr);
        copy_f32_into(lb, w.layer.bo,
                      read_f32(bundle, {sp + "self_attn.out_proj.bias", gp + "attn_out.bias"}, k_h));
        pack_matrix(bundle, {sp + "mlp.c_fc.weight", gp + "ffn_up.weight"}, vk::k_mlp_dim, k_h,
                    w.format, lb + w.layer.fc,
                    has_scales ? reinterpret_cast<float*>(lb + w.layer.fc_scale) : nullptr);
        copy_f32_into(lb, w.layer.bfc,
                      read_f32(bundle, {sp + "mlp.c_fc.bias", gp + "ffn_up.bias"}, vk::k_mlp_dim));
        pack_matrix(bundle, {sp + "mlp.c_proj.weight", gp + "ffn_down.weight"}, k_h, vk::k_mlp_dim,
                    w.format, lb + w.layer.proj,
                    has_scales ? reinterpret_cast<float*>(lb + w.layer.proj_scale) : nullptr);
        copy_f32_into(lb, w.layer.bproj,
                      read_f32(bundle, {sp + "mlp.c_proj.bias", gp + "ffn_down.bias"}, k_h));
    };

    auto load_epilogue = [&]() {
        std::byte* eb_ptr = base + w.epilogue_off;
        pack_matrix(bundle, {"model.visual.proj_in.weight", "mm.proj_in.weight", "mm.0.weight"},
                    vk::k_merged, vk::k_merged, w.format, eb_ptr + w.epilogue.proj_in,
                    has_scales ? reinterpret_cast<float*>(eb_ptr + w.epilogue.proj_in_scale)
                               : nullptr);
        pack_matrix(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight", "mm.2.weight"},
                    k_hidden, vk::k_merged, w.format, eb_ptr + w.epilogue.proj_out,
                    has_scales ? reinterpret_cast<float*>(eb_ptr + w.epilogue.proj_out_scale)
                               : nullptr);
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

    return w;
}

}  // namespace

bool has_vision_weights(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    const checkpoint::Bundle b(path);
    return find_first(b, {"model.visual.proj_out.weight", "mm.proj_out.weight", "mm.2.weight"}) !=
           nullptr;
}

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                             const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream)
    : stream_(stream),
      facts_(facts),
      paths_(paths),
      weights_(load_vision_weights(
          path, fmt == gpu::VisionFormat::auto_pick ? gpu::VisionFormat::int8 : fmt)),
      copy_stream_(cuda::OwnedStream::create()),
      h2d_done_{cuda::Event::create(), cuda::Event::create()},
      compute_done_{cuda::Event::create(), cuda::Event::create()} {}

cuda::DeviceBuffer VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "VisionEncoder::encode: invalid image");
    const VisionWeights& w = weights_;
    const int rows = math::ceil_div(height_px, vk::k_tile);
    const int cols = math::ceil_div(width_px, vk::k_tile);
    const int n_tiles = rows * cols;
    const int seq_valid = 4 * n_tiles + 1;
    const int sp = math::align_up(seq_valid, 64);
    const int tiles_padded = padded_tokens(n_tiles);
    const int ck = std::min(std::max(sp, tiles_padded), vk::k_token_chunk);
    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    const std::size_t stage_bytes =
        std::max(std::size_t{2} * w.layer_stride_bytes, w.epilogue_bytes);

    cuda::DeviceBuffer out(static_cast<std::size_t>(tiles_padded) * k_hidden * sizeof(uint16_t));

    auto run_pass = [&](nn::Ctx& c) {
        auto inv_freq = c.alloc<float>(1, vk::k_rope_freqs);
        auto h = c.alloc<float>(sp, vk::k_hidden);
        auto stage = c.alloc_ws(stage_bytes);
        auto blas_ws = c.alloc_ws(k_blas_ws_bytes);
        auto gemm_f32 = c.alloc<float>(
            1, static_cast<int>(std::max(static_cast<std::size_t>(ck) * vk::k_mlp_dim,
                                         static_cast<std::size_t>(sp) * vk::k_hidden)));
        auto w_bf16 = has_scales ? c.alloc<uint16_t>(vk::k_mlp_dim, vk::k_hidden)
                                 : nn::Tensor<uint16_t>{};

        auto* stage_base = static_cast<std::byte*>(stage.data);
        std::byte* slots[2] = {stage_base, stage_base + w.layer_stride_bytes};

        vk::BlasScratch blas{};
        blas.workspace = blas_ws.data;
        blas.workspace_bytes = blas_ws.bytes;
        blas.gemm_path = paths_.prefill_gemm;
        blas.sms = facts_.sms;

        {
            auto pro = c.scope();
            auto pixels = c.alloc<uint8_t>(height_px, width_px * 3);
            auto patch_buf = c.alloc<uint16_t>(sp, vk::k_patch_dim);
            if (!c.is_measuring()) {
                CUDA_CHECK(cudaMemcpyAsync(inv_freq.data, w.inv_freq.data(),
                                           w.inv_freq.size() * sizeof(float),
                                           cudaMemcpyHostToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(pixels.data, rgb,
                                           static_cast<std::size_t>(height_px) * width_px * 3,
                                           cudaMemcpyHostToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(slots[1], w.host_base() + w.prologue_off,
                                           w.prologue_bytes, cudaMemcpyHostToDevice,
                                           copy_stream_.get()));
                h2d_done_[1].record(copy_stream_.get());
                CUDA_CHECK(cudaMemcpyAsync(slots[0], w.host_base() + w.layers_off,
                                           w.layer_stride_bytes, cudaMemcpyHostToDevice,
                                           copy_stream_.get()));
                h2d_done_[0].record(copy_stream_.get());

                h2d_done_[1].wait(c.stream);
                const auto* patch_w = reinterpret_cast<const uint16_t*>(slots[1] + w.prologue.patch_w);
                const auto* pos = reinterpret_cast<const float*>(slots[1] + w.prologue.pos);
                const auto* cls = reinterpret_cast<const float*>(slots[1] + w.prologue.cls);
                const auto* ln_pre_w = reinterpret_cast<const float*>(slots[1] + w.prologue.ln_pre_w);
                const auto* ln_pre_b = reinterpret_cast<const float*>(slots[1] + w.prologue.ln_pre_b);

                vk::patchify(pixels.data, height_px, width_px, rows, cols, patch_buf.data, sp,
                             c.stream);
                vk::gemm_bf16(patch_buf.data, vk::k_patch_dim, patch_w, vk::k_patch_dim,
                              gemm_f32.data, vk::k_hidden, true, sp, vk::k_hidden, vk::k_patch_dim,
                              blas, c.stream);
                vk::embed_assemble(gemm_f32.data, pos, cls, rows, cols, h.data, sp, c.stream);
                nn::LayerNorm<float, float> ln_pre{ln_pre_w, ln_pre_b, vk::k_ln_eps};
                ln_pre.forward(c, h, h);
                compute_done_[1].record(c.stream);
            }
        }

        {
            auto layers_scope = c.scope();
            auto xb_bf16 = c.alloc<uint16_t>(ck, vk::k_hidden);
            auto qkv = c.alloc<uint16_t>(3 * vk::k_heads * sp, vk::k_head_dim);
            auto act_bf16 = c.alloc<uint16_t>(ck, vk::k_mlp_dim);
            if (!c.is_measuring()) {
                uint16_t* q = qkv.data;
                uint16_t* k = q + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim;
                uint16_t* v = k + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim;

                for (int i = 0; i < vk::k_layers; ++i) {
                    const int cur = i & 1;
                    const int nxt = cur ^ 1;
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
                    const std::byte* lb = slots[cur];
                    vk::AttentionWeights aw{
                        reinterpret_cast<const float*>(lb + w.layer.ln1_w),
                        reinterpret_cast<const float*>(lb + w.layer.ln1_b),
                        lb + w.layer.wqkv,
                        has_scales ? reinterpret_cast<const float*>(lb + w.layer.wqkv_scale) : nullptr,
                        reinterpret_cast<const float*>(lb + w.layer.bqkv),
                        lb + w.layer.wo,
                        has_scales ? reinterpret_cast<const float*>(lb + w.layer.wo_scale) : nullptr,
                        reinterpret_cast<const float*>(lb + w.layer.bo),
                        reinterpret_cast<const float*>(lb + w.layer.ls1),
                        inv_freq.data,
                    };
                    vk::AttentionScratch as{xb_bf16.data, w_bf16.data, gemm_f32.data, q, k, v};
                    vk::attention_block(h.data, rows, cols, sp, w.format, aw, as, blas, c.stream);

                    vk::MlpWeights mw{
                        reinterpret_cast<const float*>(lb + w.layer.ln2_w),
                        reinterpret_cast<const float*>(lb + w.layer.ln2_b),
                        lb + w.layer.fc,
                        has_scales ? reinterpret_cast<const float*>(lb + w.layer.fc_scale) : nullptr,
                        reinterpret_cast<const float*>(lb + w.layer.bfc),
                        lb + w.layer.proj,
                        has_scales ? reinterpret_cast<const float*>(lb + w.layer.proj_scale) : nullptr,
                        reinterpret_cast<const float*>(lb + w.layer.bproj),
                        reinterpret_cast<const float*>(lb + w.layer.ls2),
                    };
                    vk::MlpScratch ms{xb_bf16.data, w_bf16.data, gemm_f32.data, act_bf16.data};
                    vk::mlp_block(h.data, sp, w.format, mw, ms, blas, c.stream);

                    compute_done_[cur].record(c.stream);
                }

                compute_done_[(vk::k_layers - 1) & 1].wait(copy_stream_.get());
                CUDA_CHECK(cudaMemcpyAsync(stage_base, w.host_base() + w.epilogue_off,
                                           w.epilogue_bytes, cudaMemcpyHostToDevice,
                                           copy_stream_.get()));
                h2d_done_[0].record(copy_stream_.get());
                h2d_done_[0].wait(c.stream);

                vk::MergeWeights mgw{
                    stage_base + w.epilogue.proj_in,
                    has_scales ? reinterpret_cast<const float*>(stage_base + w.epilogue.proj_in_scale)
                               : nullptr,
                    stage_base + w.epilogue.proj_out,
                    has_scales ? reinterpret_cast<const float*>(stage_base + w.epilogue.proj_out_scale)
                               : nullptr,
                };
                vk::MergeScratch mgs{act_bf16.data, w_bf16.data, gemm_f32.data, act_bf16.data};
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
    return out;
}

}
