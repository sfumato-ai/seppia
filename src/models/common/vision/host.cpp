#include "models/common/vision.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/convert.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "models/common/nvfp4_reorder.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace seppia::models::vision_host {
namespace {

constexpr float k_fp8_max = 448.0f;
constexpr float k_int8_max = 127.0f;
constexpr float k_int4_levels = 15.0f;

}

std::byte* WeightStorage::alloc_host(std::size_t bytes, const char* note_reason, bool zero_init) {
    total_bytes = bytes;
    std::byte* base = nullptr;
    if (auto pinned = cuda::try_pin(bytes)) {
        host_pinned = std::move(*pinned);
        base = static_cast<std::byte*>(host_pinned.data());
    } else {
        perf::state().note("unpinned_host", note_reason);
        host_fallback.resize(bytes);
        base = host_fallback.data();
    }
    if (zero_init && bytes > 0) std::memset(base, 0, bytes);
    return base;
}

bool WeightStorage::try_promote_resident(Stream stream, std::size_t headroom_bytes) {
    std::size_t usable_vram = 0;
    try {
        usable_vram = vram::usable_bytes(-1, 0, 0);
    } catch (...) {
        return false;
    }
    if (usable_vram <= total_bytes + headroom_bytes) {
        return false;
    }
    cuda::DeviceBuffer dev(total_bytes);
    CUDA_CHECK(cudaMemcpyAsync(dev.data(), host_base(), total_bytes, cudaMemcpyHostToDevice,
                               stream));
    cuda::sync_setup(stream);
    device_resident = std::move(dev);
    host_pinned = cuda::PinnedHost{};
    host_fallback.clear();
    host_fallback.shrink_to_fit();
    return true;
}

LayerStreamer::Lease::Lease(LayerStreamer* owner, const std::byte* ptr, Kind kind,
                            Stream stream) noexcept
    : owner_(owner), ptr_(ptr), compute_stream_(stream), kind_(kind) {}

LayerStreamer::Lease::~Lease() noexcept { release(); }

LayerStreamer::Lease::Lease(Lease&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      ptr_(std::exchange(other.ptr_, nullptr)),
      compute_stream_(std::exchange(other.compute_stream_, nullptr)),
      kind_(std::exchange(other.kind_, Kind::none)) {}

LayerStreamer::Lease& LayerStreamer::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
        ptr_ = std::exchange(other.ptr_, nullptr);
        compute_stream_ = std::exchange(other.compute_stream_, nullptr);
        kind_ = std::exchange(other.kind_, Kind::none);
    }
    return *this;
}

void LayerStreamer::Lease::release() noexcept {
    if (owner_ != nullptr) {
        LayerStreamer* owner = std::exchange(owner_, nullptr);
        const Kind kind = std::exchange(kind_, Kind::none);
        Stream stream = std::exchange(compute_stream_, nullptr);
        ptr_ = nullptr;
        owner->release_lease(kind, stream);
    }
}

LayerStreamer::LayerStreamer()
    : copy_stream_(cuda::OwnedStream::create()),
      h2d_done_{cuda::Event::create(), cuda::Event::create()},
      compute_done_{cuda::Event::create(), cuda::Event::create()},
      epilogue_done_(cuda::Event::create()) {}

void LayerStreamer::release_lease(Lease::Kind kind, Stream compute_stream) noexcept {
    cudaError_t err = cudaSuccess;
    if (kind == Lease::Kind::slot0) {
        err = cudaEventRecord(compute_done_[0].get(), compute_stream);
    } else if (kind == Lease::Kind::slot1) {
        err = cudaEventRecord(compute_done_[1].get(), compute_stream);
    } else if (kind == Lease::Kind::epilogue) {
        err = cudaEventRecord(epilogue_done_.get(), compute_stream);
        if (err == cudaSuccess) epilogue_recorded_ = true;
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        if (pending_release_error_ == cudaSuccess) pending_release_error_ = err;
    }
    has_active_lease_ = false;
}

void LayerStreamer::wait_epilogue_if_recorded() {
    if (epilogue_recorded_) {
        epilogue_done_.wait(copy_stream_.get());
        epilogue_recorded_ = false;
    }
}

void LayerStreamer::check_pending_error() {
    if (pending_release_error_ != cudaSuccess) {
        CUDA_CHECK(std::exchange(pending_release_error_, cudaSuccess));
    }
}

LayerStreamer::Lease LayerStreamer::begin_prologue_and_layer0(
    const WeightStorage& st, const StageBuffer& stage, std::size_t pro_off, std::size_t pro_bytes,
    std::size_t layers_off, std::size_t layer_stride_bytes, int num_layers, Stream compute_stream) {
    check_pending_error();
    SEPPIA_CHECK(!has_active_lease_,
                 "LayerStreamer::begin_prologue_and_layer0: previous lease still active");
    SEPPIA_CHECK(num_layers >= 0, "LayerStreamer::begin_prologue_and_layer0: negative num_layers");
    SEPPIA_CHECK(pro_off <= st.total_bytes && pro_bytes <= st.total_bytes - pro_off,
                 "LayerStreamer::begin_prologue_and_layer0: prologue range out of bounds");
    if (num_layers > 0) {
        SEPPIA_CHECK(layers_off <= st.total_bytes &&
                         layer_stride_bytes <= st.total_bytes - layers_off,
                     "LayerStreamer::begin_prologue_and_layer0: layer 0 range out of bounds");
    }
    if (st.is_resident()) {
        has_active_lease_ = true;
        return Lease(this, st.resident_base() + pro_off, Lease::Kind::resident, nullptr);
    }
    SEPPIA_CHECK(stage.base != nullptr,
                 "LayerStreamer::begin_prologue_and_layer0: null staging buffer");
    SEPPIA_CHECK(pro_bytes <= stage.slot_stride_bytes &&
                     stage.slot_stride_bytes <= stage.total_bytes / 2u,
                 "LayerStreamer::begin_prologue_and_layer0: prologue exceeds staging slot");
    if (num_layers > 0) {
        SEPPIA_CHECK(layer_stride_bytes <= stage.slot_stride_bytes,
                     "LayerStreamer::begin_prologue_and_layer0: layer exceeds staging slot");
    }
    wait_epilogue_if_recorded();
    compute_done_[1].wait(copy_stream_.get());
    if (pro_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(stage.slot(1), st.host_base() + pro_off, pro_bytes,
                                   cudaMemcpyHostToDevice, copy_stream_.get()));
    }
    h2d_done_[1].record(copy_stream_.get());
    if (num_layers > 0) {
        compute_done_[0].wait(copy_stream_.get());
        if (layer_stride_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(stage.slot(0), st.host_base() + layers_off,
                                       layer_stride_bytes, cudaMemcpyHostToDevice,
                                       copy_stream_.get()));
        }
        h2d_done_[0].record(copy_stream_.get());
    }
    h2d_done_[1].wait(compute_stream);
    has_active_lease_ = true;
    return Lease(this, stage.slot(1), Lease::Kind::slot1, compute_stream);
}

LayerStreamer::Lease LayerStreamer::acquire_layer(const WeightStorage& st, int i, int num_layers,
                                                  const StageBuffer& stage, std::size_t layers_off,
                                                  std::size_t layer_stride_bytes,
                                                  Stream compute_stream) {
    check_pending_error();
    SEPPIA_CHECK(!has_active_lease_, "LayerStreamer::acquire_layer: previous lease still active");
    SEPPIA_CHECK(i >= 0 && i < num_layers, "LayerStreamer::acquire_layer: layer index out of range");
    const std::size_t cur_off = layers_off + static_cast<std::size_t>(i) * layer_stride_bytes;
    SEPPIA_CHECK(cur_off <= st.total_bytes && layer_stride_bytes <= st.total_bytes - cur_off,
                 "LayerStreamer::acquire_layer: layer range out of bounds");
    if (st.is_resident()) {
        has_active_lease_ = true;
        return Lease(this, st.resident_base() + cur_off, Lease::Kind::resident, nullptr);
    }
    SEPPIA_CHECK(stage.base != nullptr && layer_stride_bytes <= stage.slot_stride_bytes &&
                     stage.slot_stride_bytes <= stage.total_bytes / 2u,
                 "LayerStreamer::acquire_layer: layer exceeds staging slot");
    const int cur = i & 1;
    const int nxt = cur ^ 1;
    if (i + 1 < num_layers) {
        const std::size_t nxt_off =
            layers_off + static_cast<std::size_t>(i + 1) * layer_stride_bytes;
        SEPPIA_CHECK(nxt_off <= st.total_bytes && layer_stride_bytes <= st.total_bytes - nxt_off,
                     "LayerStreamer::acquire_layer: next layer range out of bounds");
        wait_epilogue_if_recorded();
        compute_done_[nxt].wait(copy_stream_.get());
        if (layer_stride_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(stage.slot(nxt), st.host_base() + nxt_off, layer_stride_bytes,
                                       cudaMemcpyHostToDevice, copy_stream_.get()));
        }
        h2d_done_[nxt].record(copy_stream_.get());
    }
    h2d_done_[cur].wait(compute_stream);
    has_active_lease_ = true;
    return Lease(this, stage.slot(cur), cur == 0 ? Lease::Kind::slot0 : Lease::Kind::slot1,
                 compute_stream);
}

LayerStreamer::Lease LayerStreamer::acquire_epilogue(const WeightStorage& st,
                                                     const StageBuffer& stage, std::size_t ep_off,
                                                     std::size_t ep_bytes, Stream compute_stream) {
    check_pending_error();
    SEPPIA_CHECK(!has_active_lease_,
                 "LayerStreamer::acquire_epilogue: previous lease still active");
    SEPPIA_CHECK(ep_off <= st.total_bytes && ep_bytes <= st.total_bytes - ep_off,
                 "LayerStreamer::acquire_epilogue: epilogue range out of bounds");
    if (st.is_resident()) {
        has_active_lease_ = true;
        return Lease(this, st.resident_base() + ep_off, Lease::Kind::resident, nullptr);
    }
    SEPPIA_CHECK(stage.base != nullptr && ep_bytes <= stage.total_bytes,
                 "LayerStreamer::acquire_epilogue: epilogue exceeds staging buffer");
    wait_epilogue_if_recorded();
    compute_done_[0].wait(copy_stream_.get());
    compute_done_[1].wait(copy_stream_.get());
    if (ep_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(stage.base, st.host_base() + ep_off, ep_bytes,
                                   cudaMemcpyHostToDevice, copy_stream_.get()));
    }
    h2d_done_[0].record(copy_stream_.get());
    h2d_done_[0].wait(compute_stream);
    has_active_lease_ = true;
    return Lease(this, stage.base, Lease::Kind::epilogue, compute_stream);
}

std::size_t matrix_bytes(std::size_t rows, std::size_t cols, gpu::VisionFormat fmt) noexcept {
    if (fmt == gpu::VisionFormat::bf16) return rows * cols * sizeof(uint16_t);
    if (fmt == gpu::VisionFormat::int4 || fmt == gpu::VisionFormat::nvfp4) return rows * (cols / 2);
    return rows * cols;
}

std::size_t alloc_off(Bump& b, std::size_t bytes) noexcept {
    const std::size_t off = math::align_up(b.offset, k_align_bytes);
    b.offset = off;
    (void)b.alloc<std::byte>(bytes, k_align_bytes);
    return off;
}

const checkpoint::TensorInfo* find_first(const checkpoint::Bundle& b,
                                         std::initializer_list<std::string_view> names) noexcept {
    for (std::string_view n : names) {
        if (const auto* t = b.find(n)) return t;
    }
    return nullptr;
}

const checkpoint::TensorInfo& require_first(const checkpoint::Bundle& b,
                                            std::initializer_list<std::string_view> names,
                                            const char* prefix) {
    if (const auto* t = find_first(b, names)) return *t;
    std::string joined;
    for (std::string_view n : names) {
        if (!joined.empty()) joined += " | ";
        joined += n;
    }
    throw std::runtime_error(std::string(prefix) + ": missing tensor (" + joined + ")");
}

std::vector<float> read_f32(const checkpoint::Bundle& b,
                            std::initializer_list<std::string_view> names,
                            std::size_t expected_numel, const char* prefix) {
    const auto& t = require_first(b, names, prefix);
    std::vector<float> v = model::read_tensor_f32(b, t);
    if (v.size() != expected_numel) {
        throw std::runtime_error(std::string(prefix) + ": " + t.name + " numel mismatch");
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
    constexpr std::size_t k_g = k_weight_group_8bit;
    const std::size_t groups = cols / k_g;
    for (std::size_t g = 0; g < groups; ++g) {
        const float* x = src + g * k_g;
        float amax = 0.0f;
        for (std::size_t c = 0; c < k_g; ++c) amax = std::max(amax, std::fabs(x[c]));
        if (fmt == gpu::VisionFormat::fp8) {
            out_scales[g] = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
            const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
            uint8_t* d = dst + g * k_g;
            for (std::size_t c = 0; c < k_g; ++c) d[c] = f32_to_fp8_e4m3(x[c] * inv);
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

void quantize_row_fp8_per_row(const float* src, std::size_t cols, uint8_t* dst,
                              float& out_row_scale) noexcept {
    float amax = 0.0f;
    for (std::size_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[c]));
    out_row_scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
    const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
    for (std::size_t c = 0; c < cols; ++c) dst[c] = f32_to_fp8_e4m3(src[c] * inv);
}

void quantize_row_mxfp8(const float* src, std::size_t cols, uint8_t* dst, uint8_t* out_ue8m0,
                        float& out_row_scale, float& out_inv_row_scale) noexcept {
    constexpr std::size_t k_g = k_weight_group_mxfp8;
    const std::size_t groups = cols / k_g;
    float row_amax = 0.0f;
    for (std::size_t g = 0; g < groups; ++g) {
        const float* x = src + g * k_g;
        float amax = 0.0f;
        for (std::size_t c = 0; c < k_g; ++c) amax = std::max(amax, std::fabs(x[c]));
        uint8_t exp_code = 127;
        float inv = 0.0f;
        if (amax > 0.0f) {
            const float needed = amax / k_fp8_max;
            int exp_i = 0;
            const float frac = std::frexp(needed, &exp_i);
            const int biased = (frac > 0.5f ? exp_i : (exp_i - 1)) + 127;
            exp_code = static_cast<uint8_t>(std::clamp(biased, 0, 254));
            const float sc = ue8m0_to_f32(exp_code);
            inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            row_amax = std::max(row_amax, amax);
        }
        out_ue8m0[g] = exp_code;
        uint8_t* d = dst + g * k_g;
        for (std::size_t c = 0; c < k_g; ++c) d[c] = f32_to_fp8_e4m3(x[c] * inv);
    }
    out_row_scale = row_amax > 0.0f ? (row_amax / k_fp8_max) : 1.0f;
    out_inv_row_scale = row_amax > 0.0f ? (k_fp8_max / row_amax) : 0.0f;
}

void quantize_row_nvfp4(const float* src, std::size_t cols, uint8_t* dst, uint8_t* out_e4m3_scales,
                        float& out_row_scale, float& out_inv_row_scale) noexcept {
    constexpr std::size_t k_g = k_weight_group_nvfp4;
    const std::size_t groups = cols / k_g;
    float row_amax = 0.0f;
    for (std::size_t c = 0; c < cols; ++c) row_amax = std::max(row_amax, std::fabs(src[c]));
    out_row_scale = row_amax > 0.0f ? (row_amax / k_fp8_max) : 1.0f;
    out_inv_row_scale = row_amax > 0.0f ? (k_fp8_max / row_amax) : 0.0f;

    auto encode_e2m1 = [](float v) noexcept -> uint8_t {
        const uint8_t sign = v < 0.0f ? 8u : 0u;
        const float a = std::fabs(v);
        uint8_t mag = 7u;
        if (a <= 0.25f) mag = 0u;
        else if (a < 0.75f) mag = 1u;
        else if (a <= 1.25f) mag = 2u;
        else if (a < 1.75f) mag = 3u;
        else if (a <= 2.5f) mag = 4u;
        else if (a < 3.5f) mag = 5u;
        else if (a <= 5.0f) mag = 6u;
        return static_cast<uint8_t>(sign | mag);
    };

    for (std::size_t g = 0; g < groups; ++g) {
        const float* x = src + g * k_g;
        float amax = 0.0f;
        for (std::size_t c = 0; c < k_g; ++c) amax = std::max(amax, std::fabs(x[c]));
        const uint8_t s8 = amax > 0.0f ? f32_to_fp8_e4m3((amax / 6.0f) * out_inv_row_scale) : 0u;
        out_e4m3_scales[g] = s8;
        const float s_eff = fp8_e4m3_to_f32(s8) * out_row_scale;
        const float inv = s_eff > 0.0f ? (1.0f / s_eff) : 0.0f;
        uint8_t* d = dst + g * (k_g / 2);
        for (std::size_t c = 0; c < k_g; c += 2) {
            const uint8_t q0 = encode_e2m1(x[c] * inv);
            const uint8_t q1 = encode_e2m1(x[c + 1] * inv);
            d[c / 2] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

void quantize_row_int4(const float* src, std::size_t cols, uint8_t* dst, float* out_group_scales,
                       float& out_row_scale, float& out_inv_row_scale) noexcept {
    constexpr std::size_t k_g = k_weight_group_int4;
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
                 float* dst_row_scale, float* dst_inv_row_scale, const char* prefix) {
    SEPPIA_CHECK(dst_rows >= src_rows && dst_cols >= src_cols,
                 std::string(prefix) + ": invalid padded dimensions");
    const auto& t = require_first(b, names, prefix);
    const std::size_t src_elems = src_rows * src_cols;

    if (fmt == gpu::VisionFormat::bf16) {
        auto* out = reinterpret_cast<uint16_t*>(dst_w);
        if (src_rows == dst_rows && src_cols == dst_cols && t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == src_elems * sizeof(uint16_t),
                         std::string(prefix) + ": BF16 matrix size mismatch");
            if (t.data != nullptr) std::memcpy(out, t.data, t.bytes);
            else b.read_bytes(t.name, out, t.bytes);
            return;
        }
        std::memset(out, 0, dst_rows * dst_cols * sizeof(uint16_t));
        if (t.storage == weights::Storage::bf16 && t.data != nullptr) {
            SEPPIA_CHECK(t.bytes == src_elems * sizeof(uint16_t),
                         std::string(prefix) + ": BF16 matrix size mismatch");
            const auto* bf = reinterpret_cast<const uint16_t*>(t.data);
            for (std::size_t r = 0; r < src_rows; ++r) {
                std::memcpy(out + r * dst_cols, bf + r * src_cols, src_cols * sizeof(uint16_t));
            }
            return;
        }
        const std::vector<float> vals = model::read_tensor_f32(b, t);
        SEPPIA_CHECK(vals.size() == src_elems, std::string(prefix) + ": matrix numel mismatch");
        for (std::size_t r = 0; r < src_rows; ++r) {
            for (std::size_t c = 0; c < src_cols; ++c) {
                out[r * dst_cols + c] = f32_to_bf16(vals[r * src_cols + c]);
            }
        }
        return;
    }

    const bool per_row_fp8 =
        (fmt == gpu::VisionFormat::fp8 && dst_scale == nullptr && dst_row_scale != nullptr);
    const std::size_t grp =
        (fmt == gpu::VisionFormat::int4)
            ? k_weight_group_int4
            : (fmt == gpu::VisionFormat::nvfp4
                   ? k_weight_group_nvfp4
                   : (fmt == gpu::VisionFormat::mxfp8 ? k_weight_group_mxfp8
                                                      : k_weight_group_8bit));
    SEPPIA_CHECK(per_row_fp8 || (dst_cols % grp) == 0,
                 std::string(prefix) + ": cols not multiple of group");
    const std::size_t gpr = per_row_fp8 ? 0 : (dst_cols / grp);
    auto* out = reinterpret_cast<uint8_t*>(dst_w);
    const std::size_t row_bytes =
        (fmt == gpu::VisionFormat::int4 || fmt == gpu::VisionFormat::nvfp4) ? (dst_cols / 2)
                                                                            : dst_cols;

    std::vector<float> row_buf(dst_cols, 0.0f);
    auto emit_row = [&](std::size_t r) {
        if (fmt == gpu::VisionFormat::int4) {
            quantize_row_int4(row_buf.data(), dst_cols, out + r * row_bytes, dst_scale + r * gpr,
                              dst_row_scale[r], dst_inv_row_scale[r]);
        } else if (fmt == gpu::VisionFormat::nvfp4) {
            auto* s_u8 = reinterpret_cast<uint8_t*>(dst_scale);
            quantize_row_nvfp4(row_buf.data(), dst_cols, out + r * row_bytes, s_u8 + r * gpr,
                               dst_row_scale[r], dst_inv_row_scale[r]);
        } else if (fmt == gpu::VisionFormat::mxfp8) {
            auto* s_u8 = reinterpret_cast<uint8_t*>(dst_scale);
            quantize_row_mxfp8(row_buf.data(), dst_cols, out + r * row_bytes, s_u8 + r * gpr,
                               dst_row_scale[r], dst_inv_row_scale[r]);
        } else if (per_row_fp8) {
            quantize_row_fp8_per_row(row_buf.data(), dst_cols, out + r * row_bytes,
                                     dst_row_scale[r]);
        } else {
            quantize_row_8bit(row_buf.data(), dst_cols, fmt, out + r * row_bytes,
                              dst_scale + r * gpr);
        }
    };

    if (t.storage == weights::Storage::bf16 && t.data != nullptr) {
        SEPPIA_CHECK(t.bytes == src_elems * sizeof(uint16_t),
                     std::string(prefix) + ": BF16 matrix size mismatch");
        const auto* bf = reinterpret_cast<const uint16_t*>(t.data);
        for (std::size_t r = 0; r < src_rows; ++r) {
            const uint16_t* rptr = bf + r * src_cols;
            for (std::size_t c = 0; c < src_cols; ++c) row_buf[c] = bf16_to_f32(rptr[c]);
            for (std::size_t c = src_cols; c < dst_cols; ++c) row_buf[c] = 0.0f;
            emit_row(r);
        }
    } else {
        const std::vector<float> vals = model::read_tensor_f32(b, t);
        SEPPIA_CHECK(vals.size() == src_elems, std::string(prefix) + ": matrix numel mismatch");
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

void run_parallel_load(int num_layers, const std::function<void(int)>& load_layer,
                       const std::function<void()>& load_epilogue) {
    const unsigned n_threads =
        std::min<unsigned>(8u, static_cast<unsigned>(std::max(1, os::effective_cpu_count())));
    std::atomic<int> next_job{0};
    std::mutex err_mu;
    std::exception_ptr err_ptr;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    try {
        for (unsigned t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                try {
                    for (;;) {
                        const int job = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (job < num_layers) {
                            load_layer(job);
                        } else if (job == num_layers) {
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
    } catch (...) {
        next_job.store(num_layers + 1, std::memory_order_relaxed);
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
        throw;
    }
    for (auto& th : workers) th.join();
    if (err_ptr) std::rethrow_exception(err_ptr);
}

std::optional<std::filesystem::path> find_mmproj_weights(
    const std::filesystem::path& model_path,
    const std::function<bool(const std::filesystem::path&)>& has_weights) {
    std::error_code ec;
    if (model_path.empty() || !std::filesystem::exists(model_path, ec)) return std::nullopt;
    try {
        if (has_weights(model_path)) return model_path;
    } catch (...) {
    }
    auto rank_mmproj = [](const std::filesystem::path& p) {
        const std::string low = parse::ascii_lower(os::path_utf8(p.filename()));
        if (low.find("bf16") != std::string::npos) return 0;
        if (low.find("f16") != std::string::npos) return 1;
        if (low.find("f32") != std::string::npos) return 2;
        return 3;
    };
    auto scan_dir = [&](const std::filesystem::path& dir) -> std::optional<std::filesystem::path> {
        std::error_code dir_ec;
        if (dir.empty() || !std::filesystem::is_directory(dir, dir_ec)) return std::nullopt;
        std::vector<std::filesystem::path> matches;
        for (const auto& entry : std::filesystem::directory_iterator(dir, dir_ec)) {
            if (dir_ec || !entry.is_regular_file(dir_ec)) continue;
            const std::string name = parse::ascii_lower(os::path_utf8(entry.path().filename()));
            if (name.rfind("mmproj", 0) == 0 && name.size() > 5 &&
                name.compare(name.size() - 5, 5, ".gguf") == 0) {
                matches.push_back(entry.path());
            }
        }
        std::sort(matches.begin(), matches.end(), [&](const auto& a, const auto& b) {
            const int ra = rank_mmproj(a);
            const int rb = rank_mmproj(b);
            return ra != rb ? (ra < rb)
                            : (os::path_utf8(a.filename()) < os::path_utf8(b.filename()));
        });
        for (const auto& cand : matches) {
            try {
                if (has_weights(cand)) return cand;
            } catch (...) {
            }
        }
        return std::nullopt;
    };
    const std::filesystem::path dir =
        std::filesystem::is_directory(model_path, ec) ? model_path : model_path.parent_path();
    if (auto found = scan_dir(dir)) return found;
    if (dir.has_parent_path()) {
        if (auto found = scan_dir(dir.parent_path())) return found;
    }
    return std::nullopt;
}

}
