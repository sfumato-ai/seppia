#include "spec/dflash2/dflash2.h"

#include "core/bump.h"
#include "cuda/probe.h"
#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/uploader.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "weights/bundle.h"
#include "seppia/mem.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::spec::dflash2 {
namespace {

constexpr int k_min_selector_top_k = 16;

std::optional<weights::Nvfp4DenseNames> detect_nvfp4_module(const weights::checkpoint::Bundle& bundle,
                                                          std::string_view weight_name) {
    if (bundle.container() == weights::Container::gguf) return std::nullopt;
    constexpr std::string_view k_sfx = ".weight";
    if (!weight_name.ends_with(k_sfx)) return std::nullopt;
    const std::string_view stem = weight_name.substr(0, weight_name.size() - k_sfx.size());
    if (auto m = weights::probe_nvfp4_dense(bundle, stem)) return m;
    const std::string prefixed = "model." + std::string(stem);
    if (auto m = weights::probe_nvfp4_dense(bundle, prefixed)) return m;
    if (weight_name == "fc.weight") {
        if (auto m = weights::probe_nvfp4_dense(bundle, "encoder.fc")) return m;
    }
    return std::nullopt;
}

void upload_raw_tensor(const weights::checkpoint::TensorInfo& t, void* dst_dev, cuda::Uploader& uploader,
                       Stream stream) {
    const cuda::UploadSlice slice{
        t.mapped,
        t.file_offset,
        t.bytes,
        dst_dev,
        t.mapped ? nullptr : t.data,
    };
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
}

void upload_tensor_as_bf16(const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& t,
                           void* dst_dev, cuda::Uploader& uploader, Stream stream) {
    if (t.storage == weights::Storage::bf16) {
        upload_raw_tensor(t, dst_dev, uploader, stream);
        return;
    }
    const std::vector<float> vals = weights::read_tensor_f32(bundle, t);
    std::vector<uint16_t> bf16(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) bf16[i] = f32_to_bf16(vals[i]);
    const cuda::UploadSlice slice{
        nullptr,
        0,
        bf16.size() * sizeof(uint16_t),
        dst_dev,
        reinterpret_cast<const std::byte*>(bf16.data()),
    };
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
}

struct Upload {
    cuda::DeviceBuffer& stage;
    cuda::Uploader& uploader;
    Stream stream;
};

struct WeightPass {
    Bump heap = Bump::measure();
    std::size_t stage_bytes = 0;
    Upload* io = nullptr;

    void* stage(std::size_t bytes) {
        stage_bytes = std::max(stage_bytes, bytes);
        if (!io) return nullptr;
        SEPPIA_CHECK(bytes <= io->stage.bytes(), "dflash2: conversion stage overflow");
        return io->stage.data();
    }

    void raw(const weights::checkpoint::TensorInfo& t, void* dst, std::size_t off = 0) const {
        if (io) upload_raw_tensor(t, static_cast<std::byte*>(dst) + off, io->uploader, io->stream);
    }

    void bf16(const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& t, void* dst,
              std::size_t off = 0) const {
        if (io) {
            upload_tensor_as_bf16(bundle, t, static_cast<std::byte*>(dst) + off, io->uploader,
                                  io->stream);
        }
    }
};

struct DenseSliceBytes {
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
};

DenseSliceBytes dense_slice_bytes(int rows, int cols, weights::QuantFormat fmt,
                                  int int4_group_elems = 128) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "dflash2: invalid dense matrix dimensions");
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t c = static_cast<std::size_t>(cols);
    if (fmt == weights::QuantFormat::bf16) {
        return {r * c * sizeof(uint16_t), 0};
    }
    if (fmt == weights::QuantFormat::int8 || fmt == weights::QuantFormat::fp8) {
        return {r * c, r * sizeof(float)};
    }
    if (fmt == weights::QuantFormat::int4) {
        SEPPIA_CHECK((cols % 128) == 0 && (int4_group_elems == 128 || int4_group_elems == 32),
                     "dflash2: int4 weights require cols % 128 == 0 and group 32 or 128");
        return {r * (c / 2u),
                r * (c / static_cast<std::size_t>(int4_group_elems)) * sizeof(uint16_t)};
    }
    if (fmt == weights::QuantFormat::nvfp4) {
        SEPPIA_CHECK((cols % 16) == 0, "dflash2: nvfp4 weights require cols % 16 == 0");
        return {r * (c / 2u), r * (c / 16u)};
    }
    const weights::FormatSpec spec = weights::format_spec(fmt);
    if (spec.block_bytes > 0 && spec.qk > 0 && !spec.needs_scales && (cols % spec.qk) == 0) {
        return {r * (c / static_cast<std::size_t>(spec.qk)) * spec.block_bytes, 0};
    }
    throw std::invalid_argument("dflash2: unsupported dense weight format");
}

void quantize_dense_bf16(const void* bf16_dev, int rows, int cols, weights::QuantFormat fmt,
                         int int4_group_elems, void* q_dst, void* s_dst, Stream stream) {
    if (fmt == weights::QuantFormat::int4) {
        const auto* src = static_cast<const __nv_bfloat16*>(bf16_dev);
        if (int4_group_elems == 32) {
            kernels::quantize_int4_g32(src, rows, cols, static_cast<uint32_t*>(q_dst),
                                       static_cast<uint16_t*>(s_dst), stream);
        } else {
            kernels::quantize_int4_g128(src, rows, cols, static_cast<uint32_t*>(q_dst),
                                        static_cast<uint16_t*>(s_dst), stream);
        }
        return;
    }
    if (fmt == weights::QuantFormat::fp8) {
        seppia::kernels::dense::quantize_fp8_rows(bf16_dev, rows, cols, q_dst,
                                                  static_cast<float*>(s_dst), stream);
        return;
    }
    SEPPIA_CHECK(fmt == weights::QuantFormat::int8,
                 "dflash2: only int8, fp8, and int4 quantization supported");
    seppia::kernels::dense::quantize_int8_rows(bf16_dev, rows, cols, static_cast<uint8_t*>(q_dst),
                                               static_cast<float*>(s_dst), stream);
}

weights::Dense load_nvfp4_matrix(const weights::checkpoint::Bundle& bundle,
                                 const weights::Nvfp4DenseNames& names, int rows, int cols,
                                 WeightPass& pass) {
    const weights::checkpoint::TensorInfo& tw = bundle.require(names.weight);
    const weights::checkpoint::TensorInfo& ts = bundle.require(names.weight_scale);
    const DenseSliceBytes slice = dense_slice_bytes(rows, cols, weights::QuantFormat::nvfp4);
    SEPPIA_CHECK(tw.storage == weights::Storage::u8 && tw.bytes == slice.data_bytes,
                 "dflash2: nvfp4 weight size mismatch for " + names.weight);
    SEPPIA_CHECK(ts.storage == weights::Storage::fp8_e4m3 && ts.bytes == slice.scale_bytes,
                 "dflash2: nvfp4 scale size mismatch for " + names.weight_scale);
    const weights::Nvfp4DenseScales scales = weights::read_nvfp4_dense_scales(bundle, names);
    void* w_dst = pass.heap.alloc(slice.data_bytes, 256);
    void* s_dst = pass.heap.alloc(slice.scale_bytes, 256);
    pass.raw(tw, w_dst);
    pass.raw(ts, s_dst);
    weights::Dense out{};
    out.data = w_dst;
    out.scales = s_dst;
    out.rows = rows;
    out.cols = cols;
    out.format = weights::QuantFormat::nvfp4;
    out.global_scale = scales.global_scale;
    out.act.scale = scales.act_scale;
    if (scales.act_scale <= 0.0f) {
        out.act.decode = weights::ActMode::a16;
        out.act.prefill = weights::ActMode::a16;
    }
    return out;
}

std::optional<weights::Dense> try_load_stacked_nvfp4(
    const weights::checkpoint::Bundle& bundle, std::span<const weights::Nvfp4DenseNames> names_list,
    std::span<const int> row_counts, int cols, WeightPass& pass) {
    int total_rows = 0;
    weights::Nvfp4DenseScales ref{};
    auto close_f32 = [](float a, float b) noexcept {
        return ((a == 0.0f) == (b == 0.0f)) &&
               std::fabs(a - b) <= 1e-7f * std::max(1.0f, std::fabs(b));
    };
    for (std::size_t i = 0; i < names_list.size(); ++i) {
        const weights::Nvfp4DenseScales s = weights::read_nvfp4_dense_scales(bundle, names_list[i]);
        if (i == 0) {
            ref = s;
        } else if (!close_f32(s.global_scale, ref.global_scale) ||
                   !close_f32(s.act_scale, ref.act_scale)) {
            return std::nullopt;
        }
        total_rows += row_counts[i];
    }
    const DenseSliceBytes total_slice =
        dense_slice_bytes(total_rows, cols, weights::QuantFormat::nvfp4);
    auto* w_dst = static_cast<std::byte*>(pass.heap.alloc(total_slice.data_bytes, 256));
    auto* s_dst = static_cast<std::byte*>(pass.heap.alloc(total_slice.scale_bytes, 256));
    std::size_t w_off = 0;
    std::size_t s_off = 0;
    for (std::size_t i = 0; i < names_list.size(); ++i) {
        const weights::checkpoint::TensorInfo& tw = bundle.require(names_list[i].weight);
        const weights::checkpoint::TensorInfo& ts = bundle.require(names_list[i].weight_scale);
        const DenseSliceBytes part =
            dense_slice_bytes(row_counts[i], cols, weights::QuantFormat::nvfp4);
        SEPPIA_CHECK(tw.storage == weights::Storage::u8 && tw.bytes == part.data_bytes,
                     "dflash2: nvfp4 stacked weight size mismatch for " + names_list[i].weight);
        SEPPIA_CHECK(ts.storage == weights::Storage::fp8_e4m3 && ts.bytes == part.scale_bytes,
                     "dflash2: nvfp4 stacked scale size mismatch for " +
                         names_list[i].weight_scale);
        pass.raw(tw, w_dst, w_off);
        pass.raw(ts, s_dst, s_off);
        w_off += part.data_bytes;
        s_off += part.scale_bytes;
    }
    weights::Dense out{};
    out.data = w_dst;
    out.scales = s_dst;
    out.rows = total_rows;
    out.cols = cols;
    out.format = weights::QuantFormat::nvfp4;
    out.global_scale = ref.global_scale;
    out.act.scale = ref.act_scale;
    if (ref.act_scale <= 0.0f) {
        out.act.decode = weights::ActMode::a16;
        out.act.prefill = weights::ActMode::a16;
    }
    return out;
}

weights::Dense load_raw_quant_stacked(std::span<const weights::checkpoint::TensorInfo* const> entries,
                                      std::span<const int> row_counts, int cols,
                                      weights::QuantFormat fmt, WeightPass& pass) {
    int total_rows = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        check_tensor_shape(*entries[i], {row_counts[i], cols});
        total_rows += row_counts[i];
    }
    const DenseSliceBytes total_slice = dense_slice_bytes(total_rows, cols, fmt);
    auto* dst = static_cast<std::byte*>(pass.heap.alloc(total_slice.data_bytes, 256));
    std::size_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const DenseSliceBytes part = dense_slice_bytes(row_counts[i], cols, fmt);
        SEPPIA_CHECK(entries[i]->bytes == part.data_bytes,
                     "dflash2: quantized tensor byte size mismatch for " + entries[i]->name);
        pass.raw(*entries[i], dst, off);
        off += part.data_bytes;
    }
    return weights::Dense{dst, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
}

weights::Dense load_stacked_dense(const weights::checkpoint::Bundle& bundle,
                                  std::span<const weights::checkpoint::TensorInfo* const> entries,
                                  std::span<const int> row_counts, int cols,
                                  weights::QuantFormat fmt, WeightPass& pass, int int4_group_elems = 128,
                                  bool allow_raw_quant = true) {
    bool all_same_quant =
        allow_raw_quant && !entries.empty() && !weights::is_float_storage(entries[0]->storage);
    for (std::size_t i = 1; i < entries.size() && all_same_quant; ++i) {
        if (entries[i]->storage != entries[0]->storage) all_same_quant = false;
    }
    if (all_same_quant) {
        if (const auto raw_fmt = weights::storage_to_quant_format(entries[0]->storage); raw_fmt.has_value()) {
            return load_raw_quant_stacked(entries, row_counts, cols, *raw_fmt, pass);
        }
    }

    int total_rows = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        check_tensor_shape(*entries[i], {row_counts[i], cols});
        total_rows += row_counts[i];
    }
    const DenseSliceBytes slice = dense_slice_bytes(total_rows, cols, fmt, int4_group_elems);
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    void* bf16_dst = fmt == weights::QuantFormat::bf16 ? pass.heap.alloc(slice.data_bytes)
                                                        : pass.stage(bf16_bytes);

    std::size_t off_bytes = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::size_t part_bytes = static_cast<std::size_t>(row_counts[i]) *
                                       static_cast<std::size_t>(cols) * sizeof(uint16_t);
        pass.bf16(bundle, *entries[i], bf16_dst, off_bytes);
        off_bytes += part_bytes;
    }

    if (fmt == weights::QuantFormat::bf16) {
        return weights::Dense{bf16_dst, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
    }
    void* q_dst = pass.heap.alloc(slice.data_bytes, 256);
    void* s_dst = pass.heap.alloc(slice.scale_bytes, 256);
    if (pass.io) {
        quantize_dense_bf16(bf16_dst, total_rows, cols, fmt, int4_group_elems, q_dst, s_dst,
                            pass.io->stream);
    }
    const int group_elems = (fmt == weights::QuantFormat::int4) ? int4_group_elems : 0;
    return weights::Dense{q_dst, s_dst, nullptr, nullptr, total_rows, cols, group_elems, fmt};
}

weights::Dense load_dense_matrix(const weights::checkpoint::Bundle& bundle, std::string_view logical_name,
                                 int rows, int cols, weights::QuantFormat fallback_fmt,
                                 WeightPass& pass,
                                 int int4_group_elems = 128) {
    if (const auto nv = detect_nvfp4_module(bundle, logical_name); nv.has_value()) {
        return load_nvfp4_matrix(bundle, *nv, rows, cols, pass);
    }
    const weights::checkpoint::TensorInfo& ti = require_tensor(bundle, logical_name);
    const weights::checkpoint::TensorInfo* entries[1] = {&ti};
    const int row_counts[1] = {rows};
    return load_stacked_dense(bundle, entries, row_counts, cols, fallback_fmt, pass, int4_group_elems);
}

constexpr int k_max_cb_chunk_rows = 16384;

std::size_t codebook_quant_stage_bytes(int rows, int cols, weights::QuantFormat fmt) {
    constexpr std::size_t k_align_bytes = 256;
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const DenseSliceBytes s = dense_slice_bytes(rows, cols, fmt);
    return math::align_up(bf16_bytes, k_align_bytes) +
           math::align_up(s.data_bytes, k_align_bytes) +
           math::align_up(s.scale_bytes, k_align_bytes);
}

weights::Dense load_codebook_to_host(const weights::checkpoint::Bundle& bundle,
                                     const weights::checkpoint::TensorInfo& t, int rows, int cols,
                                     weights::QuantFormat fmt, std::byte* host_data_dst,
                                     std::byte* host_scale_dst, void* dev_data_dst,
                                     void* dev_scale_dst, cuda::DeviceBuffer& stage,
                                     cuda::Uploader& uploader, Stream stream) {
    check_tensor_shape(t, {rows, cols});
    const bool is_bf16_storage = (t.storage == weights::Storage::bf16);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t row_bf16_bytes = static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const std::size_t total_bf16_bytes = static_cast<std::size_t>(rows) * row_bf16_bytes;
    if (is_bf16_storage) {
        SEPPIA_CHECK(t.bytes == total_bf16_bytes, "dflash2: codebook byte size mismatch");
    }

    if (fmt == weights::QuantFormat::bf16) {
        if (is_bf16_storage) {
            if (t.mapped != nullptr) {
                uploader.read_host(host_data_dst, t.mapped, t.file_offset, total_bf16_bytes);
            } else {
                SEPPIA_CHECK(t.data != nullptr, "dflash2: missing codebook source data");
                std::memcpy(host_data_dst, t.data, total_bf16_bytes);
            }
        } else {
            read_tensor_bf16_into(bundle, t, reinterpret_cast<uint16_t*>(host_data_dst), elems);
        }
        return weights::Dense{dev_data_dst, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    }

    constexpr std::size_t k_align_bytes = 256;
    const DenseSliceBytes row_slice = dense_slice_bytes(1, cols, fmt);
    const int chunk_rows = std::min(rows, k_max_cb_chunk_rows);
    SEPPIA_CHECK(chunk_rows > 0 &&
                     codebook_quant_stage_bytes(chunk_rows, cols, fmt) <= stage.bytes(),
                 "dflash2: staging buffer too small for host codebook chunk");

    std::vector<uint16_t> converted_bf16;
    if (!is_bf16_storage) {
        converted_bf16.resize(elems);
        read_tensor_bf16_into(bundle, t, converted_bf16.data(), elems);
    }

    auto* stage_base = static_cast<std::byte*>(stage.data());
    for (int row_off = 0; row_off < rows; row_off += chunk_rows) {
        const int n = std::min(chunk_rows, rows - row_off);
        const std::size_t bf16_bytes = static_cast<std::size_t>(n) * row_bf16_bytes;
        const std::size_t q_bytes = static_cast<std::size_t>(n) * row_slice.data_bytes;
        const std::size_t s_bytes = static_cast<std::size_t>(n) * row_slice.scale_bytes;

        void* chunk_bf16 = stage_base;
        void* chunk_q = stage_base + math::align_up(bf16_bytes, k_align_bytes);
        void* chunk_s = static_cast<std::byte*>(chunk_q) + math::align_up(q_bytes, k_align_bytes);

        const cuda::UploadSlice slice =
            is_bf16_storage
                ? cuda::UploadSlice{t.mapped,
                                    t.file_offset +
                                        static_cast<uint64_t>(row_off) * row_bf16_bytes,
                                    bf16_bytes, chunk_bf16,
                                    t.mapped ? nullptr
                                             : (t.data + static_cast<std::size_t>(row_off) *
                                                             row_bf16_bytes)}
                : cuda::UploadSlice{nullptr, 0, bf16_bytes, chunk_bf16,
                                    reinterpret_cast<const std::byte*>(converted_bf16.data()) +
                                        static_cast<std::size_t>(row_off) * row_bf16_bytes};
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        quantize_dense_bf16(chunk_bf16, n, cols, fmt, 128, chunk_q, chunk_s, stream);

        CUDA_CHECK(cudaMemcpyAsync(
            host_data_dst + static_cast<std::size_t>(row_off) * row_slice.data_bytes, chunk_q,
            q_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            host_scale_dst + static_cast<std::size_t>(row_off) * row_slice.scale_bytes, chunk_s,
            s_bytes, cudaMemcpyDeviceToHost, stream));
        cuda::sync_setup(stream);
    }

    const int group_elems = (fmt == weights::QuantFormat::int4) ? 128 : 0;
    return weights::Dense{dev_data_dst, dev_scale_dst, nullptr, nullptr, rows, cols, group_elems,
                          fmt};
}

struct Codebooks {
    weights::Dense pred{};
    weights::Dense succ{};
};

Codebooks load_codebooks(const Config& cfg, const weights::checkpoint::Bundle& bundle,
                         weights::QuantFormat fmt, const CodebookLayout& layout, bool host,
                         WeightPass& pass, std::byte* pinned = nullptr, std::byte* mapped = nullptr) {
    const auto load = [&](const char* key, std::size_t data_off, std::size_t scale_off) {
        const auto& t = require_tensor(bundle, key);
        const int rows = cfg.vocab_size;
        const int cols = cfg.selector_rank;
        if (!host) {
            return load_stacked_dense(bundle, std::array{&t}, std::array{rows}, cols, fmt, pass,
                                      128, false);
        }
        check_tensor_shape(t, {rows, cols});
        if (fmt != weights::QuantFormat::bf16) {
            pass.stage(codebook_quant_stage_bytes(std::min(rows, k_max_cb_chunk_rows), cols, fmt));
        }
        if (!pass.io) return weights::Dense{};
        SEPPIA_CHECK(pinned && mapped, "dflash2: missing host codebook buffers");
        return load_codebook_to_host(bundle, t, rows, cols, fmt, pinned + data_off,
                                     layout.scale_bytes ? pinned + scale_off : nullptr,
                                     mapped + data_off, layout.scale_bytes ? mapped + scale_off : nullptr,
                                     pass.io->stage, pass.io->uploader, pass.io->stream);
    };
    return {load("candidate_selector.predecessor_codebook", layout.pred_data_off_bytes,
                  layout.pred_scale_off_bytes),
            load("candidate_selector.successor_codebook", layout.succ_data_off_bytes,
                  layout.succ_scale_off_bytes)};
}

const __nv_bfloat16* load_bf16_tensor(const weights::checkpoint::Bundle& bundle,
                                      const weights::checkpoint::TensorInfo& t,
                                      std::initializer_list<int64_t> want, WeightPass& pass) {
    check_tensor_shape(t, want);
    std::size_t elems = 1;
    for (int64_t d : want) elems *= static_cast<std::size_t>(d);
    void* dst = pass.heap.alloc(elems * sizeof(uint16_t), 256);
    pass.bf16(bundle, t, dst);
    return static_cast<const __nv_bfloat16*>(dst);
}

WeightSet load_weights(const Config& cfg, const weights::checkpoint::Bundle& bundle,
                       weights::QuantFormat format, const gpu::Facts& facts,
                       const gpu::Paths& paths, WeightPass& pass) {
    WeightSet out{};
    const int hidden = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;
    const int conv_taps = cfg.conv_kernel_size;
    const int conv_proj_out = cfg.conv_proj_out();

    const weights::QuantFormat ctx_proj_fmt =
        (format == weights::QuantFormat::int8 && facts.has_fp8 && (tap_cols % 16) == 0 &&
         (hidden % 16) == 0 && (q_dim % 16) == 0 && (kv_dim % 16) == 0)
            ? weights::QuantFormat::fp8
            : format;
    const bool use_int4_g32_heavy =
        format != weights::QuantFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        (inter % 128) == 0;
    const weights::QuantFormat float_heavy_fmt =
        use_int4_g32_heavy ? weights::QuantFormat::int4 : format;
    const int heavy_grp = use_int4_g32_heavy ? 32 : 128;

    const bool native_nvfp4_heavy =
        detect_nvfp4_module(bundle, "layers.0.mlp.down_proj.weight").has_value();
    const weights::QuantFormat conv_proj_target =
        native_nvfp4_heavy
            ? ((facts.has_fp8 && format != weights::QuantFormat::bf16 &&
                (hidden % 16) == 0 && (conv_proj_out % 16) == 0)
                   ? weights::QuantFormat::fp8
                   : weights::QuantFormat::bf16)
            : format;
    const weights::QuantFormat selector_proj_target =
        native_nvfp4_heavy ? weights::QuantFormat::bf16 : format;
    const auto linear = [&](const weights::Dense& w) {
        return nn::Linear{.w = w,
                          .facts = &facts,
                          .paths = &paths,
                          .chunk_rows = k_ctx_chunk_rows,
                          .blas_workspace_bytes = k_blas_ws_bytes,
                          .prefer_a16_decode = true};
    };
    const auto matrix = [&](const std::string& name, int rows, int cols, weights::QuantFormat fmt,
                            int group = 128) {
        return linear(load_dense_matrix(bundle, name, rows, cols, fmt, pass, group));
    };
    const auto norm = [&](const std::string& name, int dim) {
        return nn::RmsNorm<Bf16>{
            reinterpret_cast<const Bf16*>(
                load_bf16_tensor(bundle, require_tensor(bundle, name), {dim}, pass)),
            cfg.rms_norm_eps};
    };
    bool logged_nvfp4_mismatch = false;
    const auto stack = [&]<std::size_t N>(const std::array<std::string, N>& names,
                                         const std::array<int, N>& rows, weights::QuantFormat fmt,
                                         int group = 128) -> std::optional<weights::Dense> {
        std::array<weights::Nvfp4DenseNames, N> parts{};
        std::size_t native = 0;
        for (std::size_t i = 0; i < N; ++i) {
            if (const auto nv = detect_nvfp4_module(bundle, names[i])) {
                parts[i] = *nv;
                ++native;
            }
        }
        if (native) {
            if (native != N) return std::nullopt;
            auto stacked = try_load_stacked_nvfp4(bundle, parts, rows, hidden, pass);
            if (!stacked && pass.io && !logged_nvfp4_mismatch) {
                perf::state().note("dflash2_nvfp4_scale2_mismatch",
                                   "nvfp4 scales differ; using split projections");
                logged_nvfp4_mismatch = true;
            }
            return stacked;
        }
        std::array<const weights::checkpoint::TensorInfo*, N> entries{};
        for (std::size_t i = 0; i < N; ++i) {
            entries[i] = &require_tensor(bundle, names[i]);
            const auto first = entries[0]->storage;
            const auto next = entries[i]->storage;
            if (next != first && (!weights::is_float_storage(first) || !weights::is_float_storage(next))) {
                return std::nullopt;
            }
        }
        return load_stacked_dense(bundle, entries, rows, hidden, fmt, pass, group);
    };
    out.fc = matrix("fc.weight", hidden, tap_cols, ctx_proj_fmt);
    out.hidden_norm = norm("hidden_norm.weight", hidden);
    out.final_norm = norm("norm.weight", hidden);
    out.selector_proj = matrix("candidate_selector.hidden_projection.weight", cfg.selector_rank,
                               hidden, selector_proj_target);
    out.layers.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = out.layers[static_cast<std::size_t>(l)];
        const std::string pfx = "layers." + std::to_string(l) + ".";

        ly.input_norm = norm(pfx + "input_layernorm.weight", hidden);
        ly.post_attn_norm = norm(pfx + "post_attention_layernorm.weight", hidden);
        ly.q_norm = norm(pfx + "self_attn.q_norm.weight", cfg.head_dim);
        ly.k_norm = norm(pfx + "self_attn.k_norm.weight", cfg.head_dim);
        const std::array qkv = {pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight",
                                pfx + "self_attn.v_proj.weight"};
        if (auto w = stack(qkv, std::array{q_dim, kv_dim, kv_dim}, ctx_proj_fmt)) {
            ly.qkv_proj = linear(*w);
            const auto kv = weights::slice_rows(*w, q_dim, 2 * kv_dim, !pass.io);
            SEPPIA_CHECK(kv.has_value(), "dflash2: failed to slice kv_proj from qkv_proj");
            ly.kv_proj = linear(*kv);
        } else {
            ly.q_proj = matrix(qkv[0], q_dim, hidden, ctx_proj_fmt);
            ly.k_proj = matrix(qkv[1], kv_dim, hidden, ctx_proj_fmt);
            ly.v_proj = matrix(qkv[2], kv_dim, hidden, ctx_proj_fmt);
        }
        ly.o_proj = matrix(pfx + "self_attn.o_proj.weight", hidden, q_dim, float_heavy_fmt, heavy_grp);
        const std::array gu = {pfx + "mlp.gate_proj.weight", pfx + "mlp.up_proj.weight"};
        if (auto w = stack(gu, std::array{inter, inter}, float_heavy_fmt, heavy_grp)) {
            ly.mlp.fc1 = linear(*w);
        } else {
            ly.mlp.fc1 = matrix(gu[0], inter, hidden, float_heavy_fmt, heavy_grp);
            ly.mlp.up = matrix(gu[1], inter, hidden, float_heavy_fmt, heavy_grp);
        }
        ly.mlp.fc2 = matrix(pfx + "mlp.down_proj.weight", hidden, inter, float_heavy_fmt, heavy_grp);
        ly.mlp.act = Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;

        if (conv_taps > 0) {
            ly.attn_conv_base = load_bf16_tensor(
                bundle, require_tensor(bundle, pfx + "attention_conv.base_kernel"),
                {2, conv_taps, hidden}, pass);
            ly.attn_conv_proj = matrix(pfx + "attention_conv.kernel_projection.weight",
                                       conv_proj_out, hidden, conv_proj_target);
            ly.mlp_conv_base = load_bf16_tensor(
                bundle, require_tensor(bundle, pfx + "mlp_conv.base_kernel"),
                {2, conv_taps, hidden}, pass);
            ly.mlp_conv_proj = matrix(pfx + "mlp_conv.kernel_projection.weight",
                                      conv_proj_out, hidden, conv_proj_target);
        }
    }
    return out;
}

struct RuntimeBuffers {
    std::byte* ring = nullptr;
    std::byte* checkpoint = nullptr;
    std::byte* scratch = nullptr;
    DeviceParams* params = nullptr;
    BatchDeviceParams* batch_params = nullptr;
    __nv_bfloat16* taps = nullptr;
    __nv_bfloat16* kv_proj = nullptr;
    __nv_bfloat16* embed = nullptr;
    int32_t* map = nullptr;
};

constexpr int k_stage_rows = k_max_batch_draft_rows;
constexpr std::size_t k_cascade_io_bytes = 256;
static_assert(k_stage_rows >= k_max_block_size);

RuntimeBuffers allocate_runtime(Bump& heap, const Config& cfg, const ShortlistTierPlan& plan,
                                std::size_t slot_bytes, Scratch scratch, bool embed_on_host,
                                bool allocate_kv_proj) {
    RuntimeBuffers out{};
    out.ring = heap.alloc(slot_bytes);
    out.checkpoint = heap.alloc(slot_bytes);
    out.scratch = heap.alloc(scratch.peak());
    out.params = heap.alloc<DeviceParams>(1);
    out.batch_params = heap.alloc<BatchDeviceParams>(1);
    const auto hidden = static_cast<std::size_t>(cfg.hidden_size);
    const auto kv_dim = static_cast<std::size_t>(cfg.kv_dim());
    out.taps = heap.alloc<__nv_bfloat16>(k_stage_rows * hidden * cfg.target_layer_ids.size());
    if (allocate_kv_proj) {
        out.kv_proj = heap.alloc<__nv_bfloat16>(
            k_stage_rows * 2u * kv_dim * static_cast<std::size_t>(cfg.num_layers));
    }
    if (embed_on_host) out.embed = heap.alloc<__nv_bfloat16>(k_stage_rows * hidden);
    if (plan.map_elems) out.map = heap.alloc<int32_t>(plan.map_elems);
    return out;
}

std::size_t pinned_bytes(const Config& cfg, const ShortlistTierPlan& plan, bool embed_on_host,
                         std::size_t host_codebook_bytes) {
    const auto pin = [](std::size_t bytes) { return math::align_up(bytes, os::page_size_bytes()); };
    const auto uploads = cuda::Uploader::k_bounce_count *
                         pin(cuda::Uploader::k_bounce_bytes + 2u * cuda::Uploader::k_direct_align_bytes);
    const auto embed = embed_on_host
                           ? pin(static_cast<std::size_t>(cfg.hidden_size) * k_stage_rows * sizeof(uint16_t))
                           : 0;
    const auto runtime = pin(k_cascade_io_bytes) + pin(sizeof(BatchDeviceParams)) +
                         pin(plan.hot_pin_bytes()) + embed;
    return pin(host_codebook_bytes) + uploads + runtime;
}

struct Candidate {
    spec::Placement choice;
    Scratch scratch;
    CompactQ4 compact;
    ShortlistTierPlan shortlist;
    std::size_t arena_bytes = 0;
    std::size_t stage_bytes = 0;
};

using Layout = std::vector<Candidate>;

gpu::Paths draft_paths(const gpu::Facts& facts) {
    gpu::Paths paths{};
    paths.l2_evict_first = facts.has_l2_evict_first;
    paths.pdl = facts.has_pdl;
    return paths;
}

bool supports_format(const Config& cfg, weights::QuantFormat format) noexcept {
    using F = weights::QuantFormat;
    return format == F::bf16 || format == F::int8 ||
           (format == F::int4 && cfg.hidden_size % 128 == 0 && cfg.q_dim() % 128 == 0 &&
            cfg.intermediate_size % 128 == 0);
}

int prepare_config(Config& cfg, const PlacementInput& in) {
    const auto& head = in.unembed;
    SEPPIA_CHECK(head.rows > 0 && head.cols == cfg.hidden_size && head.rows <= cfg.vocab_size,
                 "dflash2: target head shape mismatch");
    const int valid = std::min(head.rows, cfg.effective_vocab(in.target_vocab));
    SEPPIA_CHECK(valid >= cfg.selector_top_k, "dflash2: valid_vocab_size smaller than selector_top_k");
    cfg.selector_top_k = std::min(valid, std::clamp(cfg.selector_top_k, k_min_selector_top_k,
                                                  k_max_top_k));
    SEPPIA_CHECK(in.max_ctx_tokens > 0 && in.full_ring_cap >= 0,
                 "dflash2: invalid placement context");
    return valid;
}

ShortlistTierPlan shortlist_for(const Config& cfg, const PlacementInput& in, int valid_vocab) {
    const auto& head = in.unembed;
    const int override_rows = in.vocab_override;
    ShortlistMode mode = ShortlistMode::full;
    if (head.row_map == nullptr && override_rows <= 0) {
        if (head.format == weights::QuantFormat::exl3) {
            const int max_tokens = in.effective_max_tokens(cfg);
            if (seppia::kernels::dense::exl3_supports_gemv_topk(head, max_tokens, cfg.selector_top_k)) {
                mode = ShortlistMode::strips;
            }
        } else {
            mode = kernels::supports_compact_q4_head(head) ? ShortlistMode::compact_q4
                                                          : ShortlistMode::rows;
        }
    }
    return plan_shortlist_tiers(valid_vocab, cfg.selector_top_k, head.cols, override_rows, mode);
}

ShortlistTierPlan fit_shortlist(ShortlistTierPlan plan, weights::DenseLayout layout, int tier) {
    if (layout != weights::DenseLayout::s8tc_16x32) return plan;
    const auto full = static_cast<std::size_t>(plan.count - 1);
    const auto keep = static_cast<std::size_t>(tier + 1);
    for (auto i = keep; i < full; ++i) plan.map_elems -= static_cast<std::size_t>(plan.map_length(i));
    plan.vocabs[keep] = plan.vocabs[full];
    plan.count = tier + 2;
    for (auto i = keep; i < plan.compact.size(); ++i) plan.compact[i] = {};
    return plan;
}

uint64_t source_id(const std::filesystem::path& path, const Config& cfg, const PlacementInput& in,
                   int valid_vocab) {
    uint64_t id = math::fnv1a64(os::path_utf8(path));
    for (const int value : {cfg.hidden_size, cfg.num_layers, cfg.intermediate_size, cfg.vocab_size,
                            cfg.block_size, cfg.num_kv_heads, cfg.head_dim, cfg.selector_rank,
                            cfg.selector_top_k, in.facts.cc(), in.facts.sms, valid_vocab,
                            static_cast<int>(in.unembed.format), static_cast<int>(in.unembed.layout),
                            in.unembed.group_elems, static_cast<int>(in.unembed.exl3_bits),
                            static_cast<int>(in.unembed.exl3_codebook), in.vocab_override}) {
        id = math::hash_combine(id, static_cast<uint64_t>(value));
    }
    return id;
}

Layout measure_layout(const Config& cfg, const weights::checkpoint::Bundle& bundle,
                      const PlacementInput& in, int valid_vocab) {
    using F = weights::QuantFormat;
    Layout out{};
    const auto tiers = shortlist_for(cfg, in, valid_vocab);
    const auto paths = draft_paths(in.facts);
    WeightPass pass{};
    const auto core = load_weights(cfg, bundle, in.format, in.facts, paths, pass);
    const bool allocate_kv_proj = compute_bg_ctx_proj_max_rows(core, k_stage_rows, false) > 0;
    const bool native = core.layers.front().mlp.fc2.w.format == F::nvfp4;
    const auto slot = cfg.total_kv_ring_bytes(in.max_ctx_tokens, in.full_ring_cap);
    const auto source = source_id(in.drafter_path, cfg, in, valid_vocab);
    const F standard = in.format == F::int4 && cfg.selector_rank % 128 == 0
                           ? F::int4
                           : (in.format == F::bf16 ? F::bf16 : F::int8);
    std::array<std::optional<Scratch>, 3> peaks{};
    for (const bool host : {false, true}) {
        if (in.host_codebooks && *in.host_codebooks != host) continue;
        for (const F fmt : {F::bf16, F::int8, F::int4}) {
            if (fmt != standard && !(fmt == F::bf16 && native && in.format == F::int8)) continue;
            const auto cb = plan_codebook_layout(cfg.vocab_size, cfg.selector_rank, fmt);
            auto state = pass;
            load_codebooks(cfg, bundle, fmt, cb, host, state);
            for (int tier : {1, 0, -1}) {
                const auto compact = tier >= 0 ? tiers.compact[static_cast<std::size_t>(tier)]
                                               : CompactQ4{};
                if (tier != compact.tier) continue;
                const auto plan = fit_shortlist(tiers, in.unembed.layout, tier);
                const auto pinned = pinned_bytes(cfg, plan, in.embed_on_host, host ? cb.total_bytes : 0);
                auto& scratch = peaks[static_cast<std::size_t>(tier + 1)];
                if (!scratch) scratch = measure_scratch(cfg, core, in, plan, compact);
                auto heap = state.heap;
                allocate_runtime(heap, cfg, plan, slot, *scratch, in.embed_on_host,
                                 allocate_kv_proj);
                const auto bytes = heap.used_bytes();
                SEPPIA_CHECK(bytes >= heap.offset &&
                                 std::max(compact.bytes, state.stage_bytes) <=
                                     std::numeric_limits<std::size_t>::max() - bytes,
                             "dflash2: placement size overflow");
                const spec::Placement choice{
                    .format = in.format,
                    .codebook_format = fmt,
                    .host_codebooks = host,
                    .embed_on_host = in.embed_on_host,
                    .compact_tier = tier,
                    .full_ring_cap = in.full_ring_cap,
                    .device_bytes = bytes + compact.bytes,
                    .load_peak_bytes = bytes + std::max(compact.bytes, state.stage_bytes),
                    .pinned_host_bytes = pinned,
                    .neural_slot_bytes = slot,
                    .max_neural_slots = k_max_batch_draft_slots,
                    .source_id = source,
                };
                out.push_back({choice, *scratch, compact, plan, bytes, state.stage_bytes});
            }
        }
    }
    return out;
}

const Candidate* choose_direct(const Layout& layout, std::size_t free_bytes,
                               std::optional<bool> host) {
    const Candidate* smallest = nullptr;
    for (const auto& candidate : layout) {
        const auto& choice = candidate.choice;
        if (host && choice.host_codebooks != *host) continue;
        if (choice.load_peak_bytes <= free_bytes) return &candidate;
        if (!smallest ||
            std::tie(choice.load_peak_bytes, choice.device_bytes) <
                std::tie(smallest->choice.load_peak_bytes, smallest->choice.device_bytes)) {
            smallest = &candidate;
        }
    }
    return smallest;
}

std::vector<spec::Placement> extract_placements(const Layout& layout) {
    std::vector<spec::Placement> choices;
    choices.reserve(layout.size());
    for (const auto& candidate : layout) choices.push_back(candidate.choice);
    return choices;
}

const Candidate* re_admit(const Layout& layout, const spec::Placement& grant, bool allow_host) {
    const auto choices = extract_placements(layout);
    if (const auto idx = readmit_placement(choices, grant, allow_host)) {
        return &layout[*idx];
    }
    return nullptr;
}

const Candidate* bind_choice(const Layout& layout, const Config& cfg,
                             const weights::checkpoint::Bundle& bundle, const PlacementInput& in,
                             int valid_vocab, const spec::Placement& grant) {
    const auto choices = extract_placements(layout);
    auto match = pick_placement(choices, {}, grant, in.embed_on_host);
    if (match.kind == PlacementMatchKind::exact) return &layout[match.index];
    if (in.embed_on_host != grant.embed_on_host) {
        auto alt = in;
        alt.embed_on_host = grant.embed_on_host;
        const auto alt_choices = extract_placements(measure_layout(cfg, bundle, alt, valid_vocab));
        match = pick_placement(choices, alt_choices, grant, in.embed_on_host);
        if (match.kind == PlacementMatchKind::uva_subset) return &layout[match.index];
        if (match.kind == PlacementMatchKind::embed_stage_readmit) {
            perf::state().note("dflash2_embed_stage", "rechecked placement for staged embeddings");
            return &layout[match.index];
        }
        if (in.embed_on_host && !grant.embed_on_host &&
            std::ranges::any_of(alt_choices,
                                [&](const spec::Placement& c) noexcept { return c == grant; })) {
            perf::state().note("dflash2_embed_stage", "rechecked placement for staged embeddings");
            return nullptr;
        }
    }
    throw std::runtime_error(
        "dflash2: placement does not match checkpoint, target or requested shape");
}

std::filesystem::path meta_path(const weights::checkpoint::Meta& meta) {
    return std::visit([](const auto& m) { return m.path; }, meta);
}

std::filesystem::path resolve_dflash2_path(const spec::Settings& settings,
                                           const std::filesystem::path& model_path) {
    if (settings.weights_path.has_value()) {
        return meta_path(weights::checkpoint::read_meta(*settings.weights_path));
    }
    if (auto discovered = discover_checkpoint(model_path)) return *discovered;
    if (is_dflash2_checkpoint(model_path)) {
        return meta_path(weights::checkpoint::read_meta(model_path));
    }
    throw std::runtime_error(
        "dflash2: no DFlash2 checkpoint found; pass --drafter-path <dflash2-path>");
}

}  // namespace

std::vector<spec::Placement> measure_placements(const PlacementInput& input) {
    PlacementInput in = input;
    in.drafter_path = meta_path(weights::checkpoint::read_meta(in.drafter_path));
    Config cfg = load_config(in.drafter_path);
    const int valid = prepare_config(cfg, in);
    if (!supports_format(cfg, in.format)) return {};
    const weights::checkpoint::Bundle bundle(in.drafter_path);
    const auto layout = measure_layout(cfg, bundle, in, valid);
    std::vector<spec::Placement> choices;
    choices.reserve(layout.size());
    for (const auto& candidate : layout) choices.push_back(candidate.choice);
    return choices;
}

DFlash2::DFlash2(const spec::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                 const std::filesystem::path& model_path,
                 const spec::SharedWeights& shared_weights, int max_ctx_tokens, Stream stream)
    : facts_(facts),
      use_cuda_graphs_(use_cuda_graphs),
      weight_format_(settings.weight_format == weights::QuantFormat::int4
                         ? weights::QuantFormat::int4
                         : (settings.weight_format == weights::QuantFormat::int8
                                ? weights::QuantFormat::int8
                                : weights::QuantFormat::bf16)),
      min_confidence_((settings.min_confidence_explicit ||
                       std::fabs(settings.min_confidence - 0.8f) > 1e-6f)
                          ? settings.min_confidence
                          : 0.0f) {
    paths_ = draft_paths(facts_);
    const auto ckpt_path = resolve_dflash2_path(settings, model_path);
    cfg_ = load_config(ckpt_path);
    validate_shared_weights(cfg_, shared_weights);
    shared_ = shared_weights;
    embed_on_host_ = shared_.embed_on_host;
    const auto& grant = settings.placement;
    std::size_t free_above_floor = 0;
    if (grant) {
        full_ring_cap_ = grant->full_ring_cap;
    } else {
        free_above_floor = cuda::available_vram_above_floor(-1, settings.vram_reserve_bytes);
        if (cfg_.has_full_attention_layer()) {
            full_ring_cap_ = default_full_ring_cap(free_above_floor,
                                                   cfg_.full_attention_ring_bytes_per_token(),
                                                   max_ctx_tokens);
        }
    }
    if (full_ring_cap_ > 0 && cfg_.has_full_attention_layer() && max_ctx_tokens > full_ring_cap_) {
        perf::state().note("dflash2_full_ring_capped", "sized full-attention ring to placement");
    }
    if (!supports_format(cfg_, weight_format_)) {
        SEPPIA_CHECK(!grant, "dflash2: unsupported planned weight format");
        weight_format_ = weights::QuantFormat::int8;
        perf::state().note("dflash2_int4_align_fallback", "unaligned drafter dims; fell back to int8");
    }
    suffix_by_default_ = settings.has_dflash2_suffix;
    base_max_tokens_ = (settings.max_tokens_explicit || settings.max_tokens != spec::Settings{}.max_tokens)
                           ? std::clamp(settings.max_tokens, 1, cfg_.num_draft_tokens())
                           : cfg_.num_draft_tokens();
    max_verify_nodes_ = settings.max_verify_nodes > 0 ? settings.max_verify_nodes : 0;
    max_tokens_ = (max_verify_nodes_ > 0)
                      ? std::clamp(max_verify_nodes_ - 1, 1, base_max_tokens_)
                      : base_max_tokens_;
    const PlacementInput in{
        .drafter_path = ckpt_path,
        .facts = facts_,
        .unembed = shared_.unembed,
        .format = weight_format_,
        .target_vocab = shared_.valid_vocab_size,
        .max_ctx_tokens = max_ctx_tokens,
        .full_ring_cap = full_ring_cap_,
        .embed_on_host = embed_on_host_,
        .host_codebooks = grant ? settings.host_codebooks : std::nullopt,
        .max_tokens = base_max_tokens_,
        .vocab_override = settings.vocab_override,
    };
    valid_vocab_ = prepare_config(cfg_, in);
    const weights::checkpoint::Bundle bundle(ckpt_path);
    const auto layout = measure_layout(cfg_, bundle, in, valid_vocab_);
    const auto* selected = grant ? bind_choice(layout, cfg_, bundle, in, valid_vocab_, *grant)
                                 : choose_direct(layout, free_above_floor, settings.host_codebooks);
    SEPPIA_CHECK(selected, "dflash2: no admitted placement for target embeddings");
    void* cb_dev_base = nullptr;
    if (selected->choice.host_codebooks) {
        std::string pin_err;
        const auto bytes = plan_codebook_layout(cfg_.vocab_size, cfg_.selector_rank,
                                                selected->choice.codebook_format).total_bytes;
        auto pinned = cuda::try_pin(bytes, os::host_pin_headroom_bytes(), &pin_err, nullptr);
        if (pinned) cb_dev_base = pinned->device_ptr(&pin_err);
        if (cb_dev_base) {
            codebooks_host_ = std::move(*pinned);
            codebooks_on_host_ = true;
            if (!settings.host_codebooks) {
                perf::state().note("dflash2_host_codebooks", "using pinned host UVA codebooks");
            }
        } else {
            const std::string reason = pin_err.empty() ? "host pin unavailable" : pin_err;
            perf::state().note("dflash2_codebook_vram", reason.c_str());
            selected = grant ? re_admit(layout, *grant, false)
                             : choose_direct(layout, free_above_floor, false);
            SEPPIA_CHECK(selected, "dflash2: no admitted device codebook after pin failure: " + reason);
        }
    }
    const auto& choice = selected->choice;
    const auto& plan = selected->shortlist;
    const auto codebook_fmt = choice.codebook_format;
    const auto cb_layout = plan_codebook_layout(cfg_.vocab_size, cfg_.selector_rank, codebook_fmt);
    codebook_bytes_ = cb_layout.total_bytes;
    const auto draft_ws = selected->scratch.draft;
    const auto commit_ws = selected->scratch.commit;
    scratch_bytes_ = selected->scratch.peak();
    ring_slots_ = cfg_.effective_ring_slots(max_ctx_tokens, full_ring_cap_);
    layer_ring_slots_.resize(static_cast<std::size_t>(cfg_.num_layers));
    layer_ring_offsets_.resize(layer_ring_slots_.size());
    kv_ring_bytes_ = cfg_.total_kv_ring_bytes(max_ctx_tokens, full_ring_cap_, layer_ring_slots_,
                                              layer_ring_offsets_);
    SEPPIA_CHECK(kv_ring_bytes_ == choice.neural_slot_bytes, "dflash2: ring capacity changed");
    trim_stream_ = cuda::OwnedStream::create();
    activity_done_ = cuda::Event::create(cudaEventDisableTiming);
    draft_start_ev_ = cuda::Event::create(cudaEventDefault);
    draft_end_ev_ = cuda::Event::create(cudaEventDefault);
    arena_ = cuda::DeviceBuffer(selected->arena_bytes);
    cuda::Uploader uploader;
    cuda::DeviceBuffer stage(selected->stage_bytes);
    cuda::StreamDrain drain_guard(stream);
    Upload upload{stage, uploader, stream};
    WeightPass pass{Bump::over(arena_.data(), arena_.bytes()), 0, &upload};
    w_ = load_weights(cfg_, bundle, weight_format_, facts_, paths_, pass);
    const auto cb = load_codebooks(cfg_, bundle, codebook_fmt, cb_layout, codebooks_on_host_, pass,
                                   codebooks_host_.data(), static_cast<std::byte*>(cb_dev_base));
    pred_codebook_ = cb.pred;
    succ_codebook_ = cb.succ;
    SEPPIA_CHECK(pass.stage_bytes == selected->stage_bytes, "dflash2: conversion layout mismatch");
    bg_ctx_proj_max_rows_ = compute_bg_ctx_proj_max_rows(w_, k_stage_rows, true);
    const auto buffers = allocate_runtime(pass.heap, cfg_, plan, kv_ring_bytes_, selected->scratch,
                                          embed_on_host_, bg_ctx_proj_max_rows_ > 0);
    SEPPIA_CHECK(pass.heap.used_bytes() == arena_.bytes(), "dflash2: weight layout mismatch");
    kv_ring_base_ = buffers.ring;
    checkpoint_buf_ = buffers.checkpoint;
    scratch_base_ = buffers.scratch;
    params_dev_ = buffers.params;
    batch_params_dev_ = buffers.batch_params;
    commit_taps_stage_dev_ = buffers.taps;
    ctx_kv_proj_max_rows_ = bg_ctx_proj_max_rows_ > 0 ? k_stage_rows : 0;
    ctx_kv_proj_layer_stride_elems_ = ctx_kv_proj_max_rows_ * (2 * cfg_.kv_dim());
    ctx_kv_proj_dev_ = buffers.kv_proj;
    embed_stage_dev_ = buffers.embed;
    shortlist_map_dev_ = buffers.map;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& ly = w_.layers[static_cast<std::size_t>(l)];
        ly.k_ring = slot_layer_k_ring(0, l);
        ly.v_ring = slot_layer_v_ring(0, l);
    }
    if (embed_on_host_) {
        const auto hidden = static_cast<std::size_t>(cfg_.hidden_size);
        const auto row_bytes = hidden * sizeof(__nv_bfloat16);
        const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        for (int row = 0; row < k_stage_rows; ++row) {
            CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_ + static_cast<std::size_t>(row) * hidden,
                                        mask_row, row_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
    CUDA_CHECK(cudaMemsetAsync(params_dev_, 0, sizeof(DeviceParams), stream));
    CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(BatchDeviceParams), stream));
    if (shared_.q8_workspace_dev == nullptr ||
        shared_.q8_workspace_bytes < seppia::kernels::dense::q8_workspace_bytes()) {
        q8_workspace_owned_ = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
        seppia::kernels::dense::init_q8_workspace(q8_workspace_owned_.data(),
                                                  q8_workspace_owned_.bytes(), stream);
        shared_.q8_workspace_dev = q8_workspace_owned_.data();
        shared_.q8_workspace_bytes = q8_workspace_owned_.bytes();
    }
    cuda::sync_setup(stream);
    uploader.release_gpu();
    stage.reset();
    auto pinned = cuda::try_pin(k_cascade_io_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "dflash2: cascade IO staging fell back to pageable");
    }
    cascade_io_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_cascade_io_bytes);
    auto batch_pinned = cuda::try_pin(sizeof(BatchDeviceParams));
    if (!batch_pinned) {
        perf::state().note("unpinned_host", "dflash2: batch params buffer fell back to pageable");
    }
    batch_io_pinned_ = batch_pinned ? std::move(*batch_pinned)
                                    : cuda::PinnedHost::unpinned(sizeof(BatchDeviceParams));
    batch_draft_done_ = cuda::Event::create();
    batch_commit_h2d_done_ = cuda::Event::create();
    batch_draft_h2d_done_ = cuda::Event::create();
    init_shortlist(plan, selected->compact, stream);
    cuda::sync_setup(stream);
    SEPPIA_CHECK(caps().workspace_bytes == choice.device_bytes,
                 "dflash2: retained placement mismatch");

    uint64_t fp = math::fnv1a64("seppia.draft.dflash2.v1");
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.num_layers));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.hidden_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.block_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.selector_rank));
    fp = math::hash_combine(fp, static_cast<uint64_t>(ring_slots_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(weight_format_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(w_.layers.front().mlp.fc2.w.format));
    if (exl3_strip_mode_) {
        fp = math::hash_combine(fp, math::fnv1a64("exl3_strips.v2"));
        fp = math::hash_combine(fp, static_cast<uint64_t>(total_strips_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(pinned_tail_count_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(k_exl3_shortlist_hot_strips));
        fp = math::hash_combine(fp, static_cast<uint64_t>(num_tiers_));
    }
    fingerprint_hash_ = fp;

    drain_guard.disarm();

    std::string exl3_note;
    if (shared_.unembed.format == weights::QuantFormat::exl3) {
        if (exl3_strip_mode_) {
            exl3_note = ", exl3_strips=";
            for (int t = 0; t < num_tiers_; ++t) {
                if (t > 0) exl3_note.push_back('/');
                exl3_note += std::to_string(tiers_[static_cast<std::size_t>(t)].map_strips);
            }
            exl3_note += " (tail=" + std::to_string(pinned_tail_count_) +
                         ", hot=" + std::to_string(k_exl3_shortlist_hot_strips) + ")";
        } else {
            exl3_note = ", exl3_strips=off";
        }
    }
    char msg[512];
    const std::string_view wf_name = weights::name_of(weight_format_);
    const std::string_view hf_name = weights::name_of(w_.layers.front().mlp.fc2.w.format);
    const std::string_view cf_name = weights::name_of(w_.fc.w.format);
    std::snprintf(msg, sizeof(msg),
                  "dflash2: loaded %d layers, block=%d, ring=%d, format=%.*s "
                  "(proj=%.*s, ctx=%.*s), codebooks=%s(%.1f MiB), "
                  "draft_ws=%.2f MiB, commit_ws=%.2f MiB, scratch=%.2f MiB, heap=%.1f MiB%s",
                  cfg_.num_layers, cfg_.block_size, ring_slots_,
                  static_cast<int>(wf_name.size()), wf_name.data(),
                  static_cast<int>(hf_name.size()), hf_name.data(),
                  static_cast<int>(cf_name.size()), cf_name.data(),
                  codebooks_on_host_ ? "host" : "vram",
                  static_cast<double>(codebook_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_ws) / (1024.0 * 1024.0),
                  static_cast<double>(commit_ws) / (1024.0 * 1024.0),
                  static_cast<double>(scratch_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(arena_.bytes()) / (1024.0 * 1024.0),
                  exl3_note.c_str());
    log::info(msg);
}

DFlash2::~DFlash2() noexcept {
    for (std::size_t i = 0; i < k_shortlist_pin_events; ++i) {
        if (shortlist_h2d_inflight_[i] && shortlist_h2d_ev_[i]) {
            cuda::drain_teardown(shortlist_h2d_ev_[i]);
            shortlist_h2d_inflight_[i] = false;
        }
    }
    if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
        cuda::drain_teardown(batch_draft_h2d_done_);
        batch_draft_h2d_inflight_ = false;
    }
    if (batch_commit_h2d_inflight_ && batch_commit_h2d_done_) {
        cuda::drain_teardown(batch_commit_h2d_done_);
        batch_commit_h2d_inflight_ = false;
    }
    if (activity_armed_ && activity_done_) {
        cuda::drain_teardown(activity_done_);
        activity_armed_ = false;
    }
}

void DFlash2::init_shortlist(const ShortlistTierPlan& plan, CompactQ4 chosen, Stream stream) {
    SEPPIA_CHECK(plan.count > 0, "dflash2: empty shortlist");
    num_tiers_ = plan.count;
    const int pruned_tiers = plan.count - 1;
    const int vocab = plan.vocabs[static_cast<std::size_t>(pruned_tiers)];
    const bool is_exl3 = shared_.unembed.format == weights::QuantFormat::exl3;
    if (pruned_tiers == 0) {
        const int strips = is_exl3 ? std::min(shared_.unembed.rows / 128, (vocab - 1) / 128 + 1) : 0;
        auto* map = is_exl3 ? nullptr : const_cast<int32_t*>(shared_.unembed.row_map);
        tiers_[0] = ShortlistTier{vocab, vocab, map, 0, strips, strips, nullptr};
        return;
    }
    exl3_strip_mode_ = is_exl3;
    total_strips_ = plan.total_strips;
    pinned_tail_count_ = plan.tail_count();
    pinned_tail_begin_ = total_strips_ - pinned_tail_count_;
    const int keys = is_exl3 ? total_strips_ : vocab;
    tiers_[static_cast<std::size_t>(pruned_tiers)] =
        ShortlistTier{vocab, keys, nullptr, 0, total_strips_, total_strips_, nullptr};
    auto pinned = cuda::try_pin(plan.hot_pin_bytes());
    if (!pinned) {
        perf::state().note("unpinned_host", is_exl3
            ? "dflash2: exl3 strip hot buffer fell back to pageable"
            : "dflash2: shortlist hot buffer fell back to pageable");
    }
    shortlist_hot_pinned_ =
        pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(plan.hot_pin_bytes());
    hot_mask_.assign(static_cast<std::size_t>(keys), 0u);

    std::vector<int32_t> host_init(plan.map_elems);
    plan.fill_map(host_init);
    std::size_t off = 0;
    for (int t = 0; t < pruned_tiers; ++t) {
        const auto tier = static_cast<std::size_t>(t);
        const int rows = plan.vocabs[tier];
        const int elems = plan.map_length(tier);
        const int hot = elems - plan.hot_slots();
        const int prefix = hot - pinned_tail_count_;
        int32_t* map = shortlist_map_dev_ + off;
        tiers_[tier] = is_exl3 ? ShortlistTier{rows, hot, nullptr, 0, prefix, elems, map}
                               : ShortlistTier{rows, hot, map, 0};
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        for (int s = 0; s < plan.hot_slots(); ++s) {
            const int32_t key = host_init[off + static_cast<std::size_t>(hot + s)];
            hot_ring_[tier][static_cast<std::size_t>(s)] = key;
            hot_mask_[static_cast<std::size_t>(key)] |= bit;
        }
        off += static_cast<std::size_t>(elems);
    }
    if (plan.preferred().bytes > 0) {
        if (chosen.bytes > 0) {
            compact_q4_buf_ = cuda::DeviceBuffer(chosen.bytes);
            kernels::repack_to_q4_tiles(shared_.unembed, chosen.rows, compact_q4_buf_.data(),
                                        stream);
            compact_q4_vocab_ = chosen.rows;
        } else {
            perf::state().note("dflash2_compact_q4_skipped_vram",
                               "tight VRAM headroom; skipping compact Q4 shortlist");
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(shortlist_map_dev_, host_init.data(), plan.map_bytes(),
                               cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);
}


}  // namespace seppia::spec::dflash2
