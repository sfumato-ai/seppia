#include "models/common/loader.h"

#include "core/check.h"
#include "core/convert.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/os.h"
#include "mem/admission.h"
#include "weights/tile_layout.h"
#include "kernels/dense/dense.h"
#include "models/common/adapter_stage.h"
#include "weights/layout.h"
#include "weights/exl3.h"
#include "weights/exl3_upload.h"
#include "weights/nvfp4_reorder.h"
#include "models/common/moe_lora.h"
#include "weights/qcache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace seppia::models {
namespace {

std::size_t validate_upload_parts(std::span<const TensorUploadPart> parts, int total_rows,
                                  std::size_t row_bytes, const char* tag) {
    SEPPIA_CHECK(!parts.empty(), std::string(tag) + ": empty parts");
    SEPPIA_CHECK(total_rows > 0 && row_bytes > 0, std::string(tag) + ": invalid dimensions");
    SEPPIA_CHECK(static_cast<std::size_t>(total_rows) <=
                     std::numeric_limits<std::size_t>::max() / row_bytes,
                 std::string(tag) + ": byte size overflow");
    const std::size_t expect_bytes = static_cast<std::size_t>(total_rows) * row_bytes;
    std::size_t sum_bytes = 0;
    for (const TensorUploadPart& part : parts) {
        SEPPIA_CHECK(part.info != nullptr &&
                         (part.info->mapped != nullptr || part.info->data != nullptr),
                     std::string(tag) + ": null tensor part");
        SEPPIA_CHECK(part.rows >= 0, std::string(tag) + ": negative part rows");
        if (part.rows > 0) {
            SEPPIA_CHECK(part.info->bytes == static_cast<std::size_t>(part.rows) * row_bytes,
                         std::string(tag) + ": part byte size mismatch");
        }
        SEPPIA_CHECK(part.info->bytes <= std::numeric_limits<std::size_t>::max() - sum_bytes,
                     std::string(tag) + ": total part bytes overflow");
        sum_bytes += part.info->bytes;
    }
    SEPPIA_CHECK(sum_bytes == expect_bytes, std::string(tag) + ": total bytes mismatch");
    return expect_bytes;
}

void build_part_slices(std::span<const TensorUploadPart> parts, std::size_t stream_off,
                       std::size_t stream_len, std::byte* dst_dev,
                       std::vector<cuda::UploadSlice>& out_slices) {
    out_slices.clear();
    std::size_t cursor = 0;
    std::size_t dst_off = 0;
    const std::size_t end = stream_off + stream_len;
    for (const TensorUploadPart& part : parts) {
        const std::size_t p_bytes = part.info->bytes;
        const std::size_t p_end = cursor + p_bytes;
        if (p_end > stream_off && cursor < end) {
            const std::size_t take_begin = std::max(cursor, stream_off);
            const std::size_t take_end = std::min(p_end, end);
            const std::size_t local_off = take_begin - cursor;
            const std::size_t take_len = take_end - take_begin;
            const weights::checkpoint::TensorInfo& ti = *part.info;
            out_slices.push_back(cuda::UploadSlice{
                ti.mapped,
                ti.file_offset + local_off,
                take_len,
                dst_dev + dst_off,
                ti.mapped != nullptr ? nullptr : (ti.data + local_off),
            });
            dst_off += take_len;
        }
        cursor = p_end;
        if (cursor >= end) break;
    }
    SEPPIA_CHECK(dst_off == stream_len, "models::loader: slice cursor underflow");
}

const void* read_tensor_range(const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& ti,
                              std::size_t offset_bytes, std::size_t len_bytes,
                              std::vector<std::byte>& scratch, cuda::Uploader& uploader) {
    if (ti.mapped != nullptr) {
        if (ti.mapped->prefers_cached_read() ||
            !ti.mapped->is_cached(static_cast<std::size_t>(ti.file_offset) + offset_bytes,
                                  len_bytes)) {
            scratch.resize(len_bytes);
            uploader.read_host(scratch.data(), ti.mapped, ti.file_offset + offset_bytes, len_bytes);
            return scratch.data();
        }
        return ti.data + offset_bytes;
    }
    if (ti.data != nullptr) return ti.data + offset_bytes;
    scratch.resize(ti.bytes);
    bundle.read_bytes(ti.name, scratch.data(), scratch.size());
    return scratch.data() + offset_bytes;
}

}  // namespace

weights::Dense quantize_dense_rows(const void* bf16, weights::QuantFormat format, int rows,
                                   int cols, weights::DensePlanes::Buffers dst, Stream stream) {
    SEPPIA_CHECK(dst.scales != nullptr, "missing dense quantization scales");
    if (format == weights::QuantFormat::mxfp8) {
        kernels::dense::quantize_mxfp8_rows(bf16, rows, rows, cols, static_cast<uint8_t*>(dst.data),
                                            static_cast<uint8_t*>(dst.scales),
                                            static_cast<uint8_t*>(dst.swizzled), stream);
    } else if (format == weights::QuantFormat::int8) {
        kernels::dense::quantize_int8_rows(bf16, rows, cols, dst.data,
                                           static_cast<float*>(dst.scales), stream);
    } else {
        SEPPIA_CHECK(format == weights::QuantFormat::fp8, "unsupported dense quantization");
        kernels::dense::quantize_fp8_rows(bf16, rows, cols, dst.data,
                                          static_cast<float*>(dst.scales), stream);
    }
    weights::Dense out{dst.data, dst.scales, nullptr, nullptr, rows, cols, 0, format};
    out.swizzled_scales = dst.swizzled;
    return out;
}

void upload_repack_s8tc_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                                weights::QuantFormat fmt, void* dst_s8tc, cuda::Uploader& uploader,
                                Stream stream, std::size_t max_stage_bytes) {
    SEPPIA_CHECK(dst_s8tc != nullptr, "models::upload_repack_s8tc_chunked: null dst_s8tc");
    SEPPIA_CHECK(total_rows > 0 && cols > 0, "models::upload_repack_s8tc_chunked: invalid shape");
    SEPPIA_CHECK(kernels::dense::s8tc_matrix_bytes(fmt, total_rows, cols) > 0,
                 "models::upload_repack_s8tc_chunked: unsupported format or alignment");

    const weights::FormatSpec spec = weights::format_spec(fmt);
    SEPPIA_CHECK(spec.qk > 0 && spec.block_bytes > 0 && (cols % spec.qk) == 0,
                 "models::upload_repack_s8tc_chunked: invalid format spec");
    const std::size_t row_bytes =
        static_cast<std::size_t>(cols / spec.qk) * static_cast<std::size_t>(spec.block_bytes);
    validate_upload_parts(parts, total_rows, row_bytes, "models::upload_repack_s8tc_chunked");

    const std::size_t min_stage_bytes = row_bytes * 16u;
    SEPPIA_CHECK(max_stage_bytes >= min_stage_bytes,
                 "models::upload_repack_s8tc_chunked: max_stage_bytes smaller than 16 rows");
    const std::size_t cap_rows = (max_stage_bytes / row_bytes) & ~std::size_t{15};
    const int step_rows = static_cast<int>(std::min<std::size_t>(
        cap_rows, static_cast<std::size_t>(std::numeric_limits<int>::max() & ~15)));
    const std::size_t stage_rows =
        std::min<std::size_t>(static_cast<std::size_t>(total_rows), cap_rows);

    cuda::DeviceBuffer stage(stage_rows * row_bytes);
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(parts.size());
    auto* dst_base = static_cast<std::byte*>(dst_s8tc);

    for (int r0 = 0; r0 < total_rows; r0 += step_rows) {
        const int cur = std::min(step_rows, total_rows - r0);
        const std::size_t stream_off = static_cast<std::size_t>(r0) * row_bytes;
        const std::size_t stream_len = static_cast<std::size_t>(cur) * row_bytes;
        build_part_slices(parts, stream_off, stream_len, static_cast<std::byte*>(stage.data()),
                          slices);
        uploader.upload(slices, stream);
        const std::size_t dst_off =
            r0 > 0 ? kernels::dense::s8tc_matrix_bytes(fmt, r0, cols) : std::size_t{0};
        kernels::dense::repack_to_s8tc(stage.data(), fmt, cur, cols, dst_base + dst_off, stream);
        cuda::sync_setup(stream);
    }
}

void upload_split_q8_0_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                               void* dst_qs, void* dst_ds, cuda::Uploader& uploader, Stream stream,
                               std::size_t max_stage_bytes) {
    SEPPIA_CHECK(dst_qs != nullptr && dst_ds != nullptr,
                 "models::upload_split_q8_0_chunked: null destination pointer");
    SEPPIA_CHECK(total_rows > 0 && cols > 0 && (cols % 32) == 0,
                 "models::upload_split_q8_0_chunked: invalid dimensions");

    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / 32);
    const std::size_t row_bytes = blocks_per_row * 34u;
    validate_upload_parts(parts, total_rows, row_bytes, "models::upload_split_q8_0_chunked");

    SEPPIA_CHECK(max_stage_bytes >= row_bytes,
                 "models::upload_split_q8_0_chunked: max_stage_bytes smaller than one row");
    const std::size_t cap_rows = max_stage_bytes / row_bytes;
    const int step_rows = static_cast<int>(
        std::min<std::size_t>(cap_rows, static_cast<std::size_t>(total_rows)));

    cuda::DeviceBuffer stage(static_cast<std::size_t>(step_rows) * row_bytes);
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(parts.size());
    auto* qs_base = static_cast<std::byte*>(dst_qs);
    auto* ds_base = static_cast<std::byte*>(dst_ds);

    for (int r0 = 0; r0 < total_rows; r0 += step_rows) {
        const int cur = std::min(step_rows, total_rows - r0);
        const std::size_t stream_off = static_cast<std::size_t>(r0) * row_bytes;
        const std::size_t stream_len = static_cast<std::size_t>(cur) * row_bytes;
        build_part_slices(parts, stream_off, stream_len, static_cast<std::byte*>(stage.data()),
                          slices);
        uploader.upload(slices, stream);
        const std::size_t row_off_elems =
            static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols);
        const std::size_t row_off_blks = static_cast<std::size_t>(r0) * blocks_per_row;
        kernels::dense::split_q8_0(stage.data(), static_cast<std::size_t>(cur) * blocks_per_row,
                                   qs_base + row_off_elems,
                                   ds_base + row_off_blks * sizeof(uint16_t), stream);
        cuda::sync_setup(stream);
    }
}

weights::Dense upload_gguf_nvfp4_dense_parts(
    const weights::checkpoint::Bundle& bundle, std::span<const TensorUploadPart> parts,
    int total_rows, int cols, cuda::Heap& heap, cuda::Uploader& uploader, Stream stream,
    std::vector<std::byte>& raw_scratch) {
    SEPPIA_CHECK(!parts.empty(), "models::upload_gguf_nvfp4_dense_parts: empty parts");
    SEPPIA_CHECK(total_rows > 0 && cols > 0 && (cols % weights::k_nvfp4_ggml_block_elems) == 0,
                 "models::upload_gguf_nvfp4_dense_parts: cols must be positive multiple of 64");

    const std::size_t src_row_bytes =
        static_cast<std::size_t>(cols / weights::k_nvfp4_ggml_block_elems) *
        sizeof(weights::BlockNvfp4Ggml);
    const std::size_t code_row_bytes = static_cast<std::size_t>(cols / 2);
    const std::size_t scale_row_bytes =
        static_cast<std::size_t>(cols / weights::k_nvfp4_subblock_elems);

    SEPPIA_CHECK(parts[0].info != nullptr, "models::upload_gguf_nvfp4_dense_parts: null part");
    const float global_scale = weights::read_gguf_nvfp4_dense_scale(bundle, parts[0].info->name);

    int copy_rows_total = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const weights::checkpoint::TensorInfo* ti = parts[i].info;
        SEPPIA_CHECK(ti != nullptr && ti->storage == weights::Storage::nvfp4_ggml,
                     "models::upload_gguf_nvfp4_dense_parts: expected nvfp4_ggml storage");
        SEPPIA_CHECK(parts[i].rows > 0, "models::upload_gguf_nvfp4_dense_parts: invalid part rows");
        const std::size_t min_bytes = static_cast<std::size_t>(parts[i].rows) * src_row_bytes;
        SEPPIA_CHECK(ti->bytes >= min_bytes && (ti->bytes % src_row_bytes) == 0,
                     "models::upload_gguf_nvfp4_dense_parts: byte size mismatch for " + ti->name);
        if (parts.size() > 1u) {
            SEPPIA_CHECK(ti->bytes == min_bytes,
                         "models::upload_gguf_nvfp4_dense_parts: exact byte size required for " +
                             ti->name);
        }
        if (i > 0u) {
            const float part_scale = weights::read_gguf_nvfp4_dense_scale(bundle, ti->name);
            SEPPIA_CHECK(part_scale == global_scale,
                         "models::upload_gguf_nvfp4_dense_parts: mismatched .scale across fused "
                         "parts (" +
                             ti->name + ")");
        }
        copy_rows_total = weights::add_matrix_rows(copy_rows_total, parts[i].rows);
    }
    SEPPIA_CHECK(copy_rows_total <= total_rows,
                 "models::upload_gguf_nvfp4_dense_parts: part rows exceed total_rows");

    const weights::DensePlanes planes = weights::nvfp4_planes(total_rows, cols);
    const auto dst = planes.bind(heap);
    auto* d_codes = static_cast<std::byte*>(dst.data);
    auto* d_scales = static_cast<std::byte*>(dst.scales);
    if (copy_rows_total < total_rows) {
        const std::size_t copy_c = static_cast<std::size_t>(copy_rows_total) * code_row_bytes;
        const std::size_t copy_s = static_cast<std::size_t>(copy_rows_total) * scale_row_bytes;
        CUDA_CHECK(cudaMemsetAsync(d_codes + copy_c, 0, planes.data_bytes - copy_c,
                                   static_cast<cudaStream_t>(stream)));
        CUDA_CHECK(cudaMemsetAsync(d_scales + copy_s, 0, planes.scale_bytes - copy_s,
                                   static_cast<cudaStream_t>(stream)));
    }

    const auto [chunk_rows, chunk_codes, chunk_scales] = weights::nvfp4_chunk(copy_rows_total, cols);
    std::vector<uint8_t> codes_buf(chunk_codes);
    std::vector<uint8_t> scales_buf(chunk_scales);

    int dst_row = 0;
    for (const TensorUploadPart& part : parts) {
        const weights::checkpoint::TensorInfo& ti = *part.info;
        for (int r = 0; r < part.rows; r += chunk_rows) {
            const int cur = std::min(chunk_rows, part.rows - r);
            const std::size_t src_off = static_cast<std::size_t>(r) * src_row_bytes;
            const std::size_t src_len = static_cast<std::size_t>(cur) * src_row_bytes;
            const void* src_ptr =
                read_tensor_range(bundle, ti, src_off, src_len, raw_scratch, uploader);
            weights::reorder_nvfp4_matrix(src_ptr, cur, cols, codes_buf.data(), scales_buf.data());
            const std::size_t cur_c = static_cast<std::size_t>(cur) * code_row_bytes;
            const std::size_t cur_s = static_cast<std::size_t>(cur) * scale_row_bytes;
            const std::array<cuda::UploadSlice, 2> slices = {{
                {nullptr, 0, cur_c, d_codes + static_cast<std::size_t>(dst_row) * code_row_bytes,
                 reinterpret_cast<const std::byte*>(codes_buf.data())},
                {nullptr, 0, cur_s, d_scales + static_cast<std::size_t>(dst_row) * scale_row_bytes,
                 reinterpret_cast<const std::byte*>(scales_buf.data())},
            }};
            uploader.upload(slices, stream);
            dst_row += cur;
        }
    }

    weights::Dense out{};
    out.data = d_codes;
    out.scales = d_scales;
    out.rows = total_rows;
    out.cols = cols;
    out.format = weights::QuantFormat::nvfp4;
    out.global_scale = global_scale;
    out.act.scale = 0.0f;
    return out;
}

weights::Dense upload_gguf_nvfp4_dense(const weights::checkpoint::Bundle& bundle,
                                       const weights::checkpoint::TensorInfo& tensor, int rows,
                                       int cols, cuda::Heap& heap, cuda::Uploader& uploader,
                                       Stream stream, std::vector<std::byte>& raw_scratch,
                                       int copy_rows) {
    const int eff_copy = copy_rows > 0 ? copy_rows : rows;
    if (copy_rows <= 0) {
        SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % weights::k_nvfp4_ggml_block_elems) == 0,
                     "models::upload_gguf_nvfp4_dense: invalid shape or cols not multiple of 64");
        const std::size_t expect = static_cast<std::size_t>(rows) *
                                   static_cast<std::size_t>(cols / weights::k_nvfp4_ggml_block_elems) *
                                   sizeof(weights::BlockNvfp4Ggml);
        SEPPIA_CHECK(tensor.bytes == expect,
                     "models::upload_gguf_nvfp4_dense: byte size mismatch for " + tensor.name);
    }
    const TensorUploadPart part{&tensor, eff_copy};
    return upload_gguf_nvfp4_dense_parts(bundle, std::span<const TensorUploadPart>(&part, 1), rows,
                                         cols, heap, uploader, stream, raw_scratch);
}

void dequant_gguf_nvfp4_rows_to_bf16(const weights::checkpoint::Bundle& bundle,
                                     const weights::checkpoint::TensorInfo& tensor, int first_row,
                                     int rows, int cols, std::span<std::byte> stage_buf,
                                     void* dst_bf16, cuda::Uploader& uploader, Stream stream,
                                     std::vector<std::byte>& raw_scratch) {
    SEPPIA_CHECK(tensor.storage == weights::Storage::nvfp4_ggml,
                 "models::dequant_gguf_nvfp4_rows_to_bf16: expected nvfp4_ggml storage");
    SEPPIA_CHECK(dst_bf16 != nullptr,
                 "models::dequant_gguf_nvfp4_rows_to_bf16: null destination");
    SEPPIA_CHECK(first_row >= 0 && rows > 0 && cols > 0 &&
                     (cols % weights::k_nvfp4_ggml_block_elems) == 0,
                 "models::dequant_gguf_nvfp4_rows_to_bf16: invalid shape or cols not multiple of 64");
    const std::size_t src_row_bytes =
        static_cast<std::size_t>(cols / weights::k_nvfp4_ggml_block_elems) *
        sizeof(weights::BlockNvfp4Ggml);
    const std::size_t src_off = static_cast<std::size_t>(first_row) * src_row_bytes;
    const std::size_t src_len = static_cast<std::size_t>(rows) * src_row_bytes;
    SEPPIA_CHECK(src_off <= tensor.bytes && src_len <= tensor.bytes - src_off,
                 "models::dequant_gguf_nvfp4_rows_to_bf16: row slice exceeds tensor bounds for " +
                     tensor.name);

    const std::size_t code_row_bytes = static_cast<std::size_t>(cols / 2);
    const std::size_t scale_row_bytes =
        static_cast<std::size_t>(cols / weights::k_nvfp4_subblock_elems);
    const auto [chunk_rows, chunk_code_bytes, chunk_scale_bytes] = weights::nvfp4_chunk(rows, cols);
    const auto code_aligned = checked::align_up(chunk_code_bytes, weights::k_align_bytes);
    const weights::DensePlanes chunk{chunk_code_bytes, chunk_scale_bytes};
    SEPPIA_CHECK(stage_buf.size() >= chunk.reserved_bytes() && stage_buf.data() != nullptr,
                 "models::dequant_gguf_nvfp4_rows_to_bf16: stage buffer too small");
    std::byte* stage_base = stage_buf.data();

    const float global_scale = weights::read_gguf_nvfp4_dense_scale(bundle, tensor.name);
    std::vector<uint8_t> codes(chunk_code_bytes);
    std::vector<uint8_t> scales(chunk_scale_bytes);
    auto* dst_bytes = static_cast<std::byte*>(dst_bf16);

    for (int r = 0; r < rows; r += chunk_rows) {
        const int cur = std::min(chunk_rows, rows - r);
        const std::size_t cur_off = src_off + static_cast<std::size_t>(r) * src_row_bytes;
        const std::size_t cur_len = static_cast<std::size_t>(cur) * src_row_bytes;
        const void* src_ptr =
            read_tensor_range(bundle, tensor, cur_off, cur_len, raw_scratch, uploader);
        weights::reorder_nvfp4_matrix(src_ptr, cur, cols, codes.data(), scales.data());
        const std::size_t cur_c = static_cast<std::size_t>(cur) * code_row_bytes;
        const std::size_t cur_s = static_cast<std::size_t>(cur) * scale_row_bytes;
        const std::array<cuda::UploadSlice, 2> slices = {{
            {nullptr, 0, cur_c, stage_base, reinterpret_cast<const std::byte*>(codes.data())},
            {nullptr, 0, cur_s, stage_base + code_aligned,
             reinterpret_cast<const std::byte*>(scales.data())},
        }};
        uploader.upload(slices, stream);

        weights::Dense src{};
        src.data = stage_base;
        src.scales = stage_base + code_aligned;
        src.rows = cur;
        src.cols = cols;
        src.format = weights::QuantFormat::nvfp4;
        src.global_scale = global_scale;
        kernels::dense::dequant_rows(
            src,
            dst_bytes + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) *
                            sizeof(uint16_t),
            stream);
        cuda::sync_setup(stream);
    }
}

GgufNvfp4SeparateGateUpOut upload_gguf_nvfp4_separate_gate_up_experts(
    const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& wg,
    const weights::checkpoint::TensorInfo& wu, int num_experts, int inter, int hidden,
    cuda::Heap& heap, std::vector<cuda::PinnedHost>* moe_pinned, cuda::Uploader& uploader,
    Stream stream, const void** out_w13_host) {
    const bool on_host = (moe_pinned != nullptr);
    SEPPIA_CHECK(wg.storage == weights::Storage::nvfp4_ggml &&
                     wu.storage == weights::Storage::nvfp4_ggml,
                 "models::upload_gguf_nvfp4_separate_gate_up_experts: expected nvfp4_ggml storage");
    SEPPIA_CHECK(num_experts > 0 && inter > 0 && hidden > 0 &&
                     (hidden % weights::k_nvfp4_ggml_block_elems) == 0,
                 "models::upload_gguf_nvfp4_separate_gate_up_experts: invalid dimensions");

    const std::size_t src_exp_bytes =
        static_cast<std::size_t>(inter) *
        static_cast<std::size_t>(hidden / weights::k_nvfp4_ggml_block_elems) *
        sizeof(weights::BlockNvfp4Ggml);
    const std::size_t expected_bytes = static_cast<std::size_t>(num_experts) * src_exp_bytes;
    SEPPIA_CHECK(wg.bytes == expected_bytes && wu.bytes == expected_bytes,
                 "models::upload_gguf_nvfp4_separate_gate_up_experts: byte size mismatch for " +
                     wg.name + " / " + wu.name);

    const std::vector<float> gate_factors =
        weights::read_gguf_nvfp4_expert_scales(bundle, wg.name, num_experts);
    const std::vector<float> up_factors =
        weights::read_gguf_nvfp4_expert_scales(bundle, wu.name, num_experts);

    const std::size_t exp_code_bytes = 2u * static_cast<std::size_t>(inter) * (hidden / 2);
    const std::size_t exp_scale_bytes =
        2u * static_cast<std::size_t>(inter) * (hidden / weights::k_nvfp4_subblock_elems);
    const std::size_t total_code_bytes = static_cast<std::size_t>(num_experts) * exp_code_bytes;
    const std::size_t total_scale_bytes = static_cast<std::size_t>(num_experts) * exp_scale_bytes;

    auto alloc_plane = [&](std::size_t bytes, std::string_view tag, const void*& dev_out,
                           const void** host_out) -> std::byte* {
        if (on_host) {
            std::string err;
            auto pinned = cuda::try_pin(bytes, os::host_pin_headroom_bytes(), &err);
            void* dev = pinned ? pinned->device_ptr(&err) : nullptr;
            if (!pinned || dev == nullptr) {
                const std::string msg =
                    "models::upload_gguf_nvfp4_separate_gate_up_experts: failed to pin host RAM "
                    "for " +
                    std::string(tag) + ": " + (err.empty() ? "unknown" : err);
                throw mem::Exhausted({mem::ResourceKind::pin}, msg.c_str(), {}, bytes);
            }
            moe_pinned->push_back(std::move(*pinned));
            auto& m = moe_pinned->back();
            dev_out = m.device_ptr();
            if (host_out != nullptr) *host_out = m.data();
            return m.data();
        }
        auto* d = static_cast<std::byte*>(heap.alloc(bytes, weights::k_align_bytes));
        dev_out = d;
        if (host_out != nullptr) *host_out = nullptr;
        return d;
    };

    GgufNvfp4SeparateGateUpOut out{};
    out.factors.resize(static_cast<std::size_t>(num_experts), 0.0f);
    std::byte* dst_codes =
        alloc_plane(total_code_bytes, wg.name + "+" + wu.name + ".codes", out.w13, out_w13_host);
    std::byte* dst_scales =
        alloc_plane(total_scale_bytes, wg.name + "+" + wu.name + ".scales", out.w13_scale, nullptr);
    if (on_host) {
        SEPPIA_CHECK(dst_codes != nullptr && dst_scales != nullptr,
                     "models::upload_gguf_nvfp4_separate_gate_up_experts: null host plane");
    } else {
        SEPPIA_CHECK(out.w13 != nullptr && out.w13_scale != nullptr,
                     "models::upload_gguf_nvfp4_separate_gate_up_experts: null device plane");
    }
    auto* dev_codes = static_cast<std::byte*>(const_cast<void*>(out.w13));
    auto* dev_scales = static_cast<std::byte*>(const_cast<void*>(out.w13_scale));

    const std::size_t per_exp_working =
        2u * src_exp_bytes + (on_host ? std::size_t{0} : (exp_code_bytes + exp_scale_bytes));
    const int chunk_experts = static_cast<int>(std::clamp<std::size_t>(
        weights::k_nvfp4_chunk_bytes / std::max<std::size_t>(1u, per_exp_working), 1u,
        static_cast<std::size_t>(num_experts)));

    std::vector<std::byte> raw_gate;
    std::vector<std::byte> raw_up;
    std::vector<uint8_t> stage_codes;
    std::vector<uint8_t> stage_scales;
    if (!on_host) {
        stage_codes.resize(static_cast<std::size_t>(chunk_experts) * exp_code_bytes);
        stage_scales.resize(static_cast<std::size_t>(chunk_experts) * exp_scale_bytes);
    }

    for (int e = 0; e < num_experts; e += chunk_experts) {
        const int cur = std::min(chunk_experts, num_experts - e);
        const auto eu = static_cast<std::size_t>(e);
        const auto cur_u = static_cast<std::size_t>(cur);
        const std::size_t src_off = eu * src_exp_bytes;
        const std::size_t src_len = cur_u * src_exp_bytes;
        const void* gate_ptr = read_tensor_range(bundle, wg, src_off, src_len, raw_gate, uploader);
        const void* up_ptr = read_tensor_range(bundle, wu, src_off, src_len, raw_up, uploader);

        uint8_t* codes_dst =
            on_host ? reinterpret_cast<uint8_t*>(dst_codes + eu * exp_code_bytes)
                    : stage_codes.data();
        uint8_t* scales_dst =
            on_host ? reinterpret_cast<uint8_t*>(dst_scales + eu * exp_scale_bytes)
                    : stage_scales.data();

        weights::reorder_nvfp4_separate_gate_up_experts(
            gate_ptr, std::span<const float>(gate_factors.data() + eu, cur_u), up_ptr,
            std::span<const float>(up_factors.data() + eu, cur_u), cur, inter, hidden, codes_dst,
            scales_dst, std::span<float>(out.factors.data() + eu, cur_u));

        if (!on_host) {
            const std::size_t cur_c = cur_u * exp_code_bytes;
            const std::size_t cur_s = cur_u * exp_scale_bytes;
            const std::array<cuda::UploadSlice, 2> slices = {{
                {nullptr, 0, cur_c, dev_codes + eu * exp_code_bytes,
                 reinterpret_cast<const std::byte*>(stage_codes.data())},
                {nullptr, 0, cur_s, dev_scales + eu * exp_scale_bytes,
                 reinterpret_cast<const std::byte*>(stage_scales.data())},
            }};
            uploader.upload(slices, stream);
        }
    }
    return out;
}

}  // namespace seppia::models

namespace seppia::models {

namespace {

constexpr double k_mib_bytes = 1048576.0;

std::size_t float_storage_elem_bytes(weights::Storage st) noexcept {
    if (st == weights::Storage::f32) return sizeof(float);
    if (st == weights::Storage::bf16 || st == weights::Storage::f16) return sizeof(std::uint16_t);
    return 0;
}

struct Fp8BlockPlanes {
    std::size_t gate_w_bytes = 0;
    std::size_t gate_sc_bytes = 0;
    std::size_t down_w_bytes = 0;
    std::size_t down_sc_bytes = 0;
    std::size_t w13_total_bytes = 0;
    std::size_t w13_scale_total_bytes = 0;
    std::size_t w2_total_bytes = 0;
    std::size_t w2_scale_total_bytes = 0;
};

constexpr Fp8BlockPlanes measure_fp8_block_planes(int num_experts, int inter, int hidden) noexcept {
    Fp8BlockPlanes p{};
    if (num_experts <= 0 || inter <= 0 || hidden <= 0 || (inter % 128) != 0 ||
        (hidden % 128) != 0) {
        return p;
    }
    const auto e = static_cast<std::size_t>(num_experts);
    const auto i = static_cast<std::size_t>(inter);
    const auto h = static_cast<std::size_t>(hidden);
    p.gate_w_bytes = i * h;
    p.gate_sc_bytes = (i / 128u) * (h / 128u) * sizeof(float);
    p.down_w_bytes = h * i;
    p.down_sc_bytes = (h / 128u) * (i / 128u) * sizeof(float);
    p.w13_total_bytes = e * 2u * p.gate_w_bytes;
    p.w13_scale_total_bytes = e * 2u * p.gate_sc_bytes;
    p.w2_total_bytes = e * p.down_w_bytes;
    p.w2_scale_total_bytes = e * p.down_sc_bytes;
    return p;
}

}  // namespace

std::uint64_t compute_model_hash(const weights::checkpoint::Bundle& bundle, const weights::Policy& resolved,
                                 std::span<const lora::File> loras,
                                 std::span<const std::filesystem::path> extra_weights,
                                 std::uint64_t seed, bool allow_partial_trailing) noexcept {
    std::uint64_t h =
        seed != 0 ? seed : math::fnv1a64(os::path_utf8(bundle.path().filename()));
    h = math::hash_combine(h, static_cast<std::uint64_t>(bundle.container()));
    h = math::hash_combine(h, static_cast<std::uint64_t>(bundle.size()));
    h = math::hash_combine(h, weights::hash(resolved));
    try {
        h = math::hash_combine(
            h, weights::qcache::fingerprint(bundle.path(), extra_weights, allow_partial_trailing));
    } catch (...) {
    }
    for (const auto& pid : bundle.pack_ids()) {
        h = math::fnv1a64(pid.data(), pid.size(), h);
    }
    for (const std::filesystem::path& p : extra_weights) {
        if (p.empty()) continue;
        std::error_code ec;
        h = math::fnv1a64(os::path_utf8(p), h);
        const std::uint64_t sz = std::filesystem::file_size(p, ec);
        const auto mtime = std::filesystem::last_write_time(p, ec);
        h = math::hash_combine(h, sz);
        h = math::hash_combine(h, static_cast<std::uint64_t>(mtime.time_since_epoch().count()));
    }
    return lora::hash_files(h, loras);
}

void repack_moe_s8tc_layer(weights::Expert& ex, std::vector<cuda::PinnedHost>* moe_pinned,
                           std::vector<weights::MoeS8tcJob>* host_jobs, int experts, int inter,
                           int hidden, Stream stream) {
    auto repack_one = [&](const void* ptr, int rows, int cols, weights::QuantFormat fmt,
                          weights::ExpertLayout& layout) {
        if (moe_pinned != nullptr && host_jobs != nullptr) {
            for (cuda::PinnedHost& pin : *moe_pinned) {
                if (pin.device_ptr() == ptr) {
                    host_jobs->push_back(
                        weights::MoeS8tcJob{pin.data(), experts, rows, cols, fmt});
                    layout = weights::ExpertLayout::s8tc_16x256;
                    return;
                }
            }
        }
        kernels::moe::repack_s8tc_inplace(const_cast<void*>(ptr), experts, rows, cols, fmt, stream);
        layout = weights::ExpertLayout::s8tc_16x256;
    };
    if (ex.w13 != nullptr &&
        weights::supports_moe_s8tc_gate_up(ex.w13_format, ex.gate_up, inter, hidden)) {
        repack_one(ex.w13, weights::w13_rows(ex.gate_up, inter), hidden, ex.w13_format,
                   ex.w13_layout);
    }
    if (ex.w2 != nullptr && weights::supports_moe_s8tc(ex.w2_format, hidden, inter)) {
        repack_one(ex.w2, hidden, inter, ex.w2_format, ex.w2_layout);
    }
}

namespace {

constexpr weights::QuantFormat mixed_gate_up_format(weights::Storage sg,
                                                     weights::Storage su) noexcept {
    return (weights::is_float_storage(sg) || weights::is_float_storage(su))
               ? weights::QuantFormat::bf16
               : weights::QuantFormat::q8_0;
}

constexpr std::size_t mixed_half_bytes(weights::QuantFormat fmt, int inter, int hidden) noexcept {
    const auto st =
        fmt == weights::QuantFormat::bf16 ? weights::Storage::bf16 : weights::Storage::q8_0;
    return weights::storage_bytes(st, static_cast<std::size_t>(hidden),
                                  static_cast<std::size_t>(inter))
        .value_or(0);
}

constexpr std::size_t split_half_off(int expert, std::size_t half_idx,
                                     std::size_t half_bytes) noexcept {
    return (static_cast<std::size_t>(expert) * 2u + half_idx) * half_bytes;
}

const std::byte* host_src_at(const weights::checkpoint::TensorInfo& t, std::size_t off) noexcept {
    return t.mapped ? nullptr : (t.data ? (t.data + off) : nullptr);
}

}  // namespace

Loader::Loader(const weights::checkpoint::Bundle& bundle, cuda::Uploader& uploader, cuda::Heap& heap,
               Stream stream, weights::QuantFormat target_dense, bool dense_fp8_repack,
               bool allow_nvfp4_lt, const lora::Stack* lora_stack,
               weights::Exl3DenseMode exl3_dense_mode, bool retain_quantized_folds)
    : bundle_(bundle),
      uploader_(uploader),
      heap_(heap),
      stream_(stream),
      target_dense_(target_dense),
      exl3_dense_mode_(exl3_dense_mode),
      dense_fp8_repack_(dense_fp8_repack),
      allow_nvfp4_lt_(allow_nvfp4_lt),
      retain_quantized_folds_(retain_quantized_folds),
      is_gguf_(bundle.container() == weights::Container::gguf),
      hf_prefix_(is_gguf_ ? std::string{} : probe_hf_prefix(bundle)),
      lora_stack_(lora_stack) {}

Loader::~Loader() noexcept {
    if (any_staging_allocated() && stream_ != nullptr) {
        cuda::drain_teardown(stream_);
    }
}

bool Loader::any_staging_allocated() const noexcept {
    return staging_ever_allocated_ || static_cast<bool>(quant_stage_) ||
           static_cast<bool>(s8tc_stage_) || static_cast<bool>(exl3_stage_) ||
           static_cast<bool>(exl3_f32_stage_) || static_cast<bool>(exl3_bad_cnt_) ||
           static_cast<bool>(mixed_stage_);
}

std::uint32_t* Loader::ensure_exl3_bad_cnt() {
    staging_ever_allocated_ = true;
    if (!exl3_bad_cnt_) {
        exl3_bad_cnt_ = cuda::DeviceBuffer(weights::k_align_bytes);
        CUDA_CHECK(cudaMemsetAsync(exl3_bad_cnt_.data(), 0, sizeof(std::uint32_t), stream_));
    }
    return static_cast<std::uint32_t*>(exl3_bad_cnt_.data());
}

std::uint32_t Loader::read_exl3_bad_count() const {
    if (!exl3_bad_cnt_) return 0u;
    std::uint32_t host_cnt = 0u;
    CUDA_CHECK(cudaMemcpyAsync(&host_cnt, exl3_bad_cnt_.data(), sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream_));
    cuda::sync_download(stream_);
    return host_cnt;
}

void Loader::flush() {
    if (!pending_slices_.empty()) {
        uploader_.upload(
            std::span<const cuda::UploadSlice>(pending_slices_.data(), pending_slices_.size()),
            stream_);
        pending_slices_.clear();
    }
    if (!pending_nvfp4_swizzle_.empty()) {
        for (const weights::Nvfp4SwizzleJob& j : pending_nvfp4_swizzle_) {
            kernels::dense::swizzle_nvfp4_scales_128x4(j.src_scales, j.rows, j.cols, j.dst_swizzled,
                                                       stream_);
        }
        pending_nvfp4_swizzle_.clear();
    }
    if (!pending_host_.empty()) {
        uploader_.read_host_batch(
            std::span<const cuda::HostReadSlice>(pending_host_.data(), pending_host_.size()));
        pending_host_.clear();
    }
    host_stage_.flush(uploader_, stream_);
    if (!pending_exl3_transcode_.empty()) {
        const auto* base = static_cast<const std::byte*>(exl3_stage_.data());
        std::uint32_t* bad_ptr = ensure_exl3_bad_cnt();
        for (const Exl3TranscodeJob& j : pending_exl3_transcode_) {
            if (j.is_bf16) {
                kernels::dense::exl3_quant_bf16_to_split_q8_0(
                    base + j.tr_off, j.rows, j.cols, j.dst_data, j.dst_scales, bad_ptr, stream_);
            } else {
                const std::size_t min_f32 =
                    std::size_t{128} * static_cast<std::size_t>(j.cols) * sizeof(float);
                if (!exl3_f32_stage_ || exl3_f32_stage_.bytes() < min_f32) {
                    if (exl3_f32_stage_) cuda::sync_setup(stream_);
                    exl3_f32_stage_ =
                        cuda::DeviceBuffer(std::max(min_f32, std::size_t{4} << 20));
                }
                weights::Dense src{};
                src.data = base + j.tr_off;
                src.scales = base + j.suh_off;
                src.zeros = base + j.svh_off;
                src.rows = j.rows;
                src.cols = j.cols;
                src.group_elems = 128;
                src.format = weights::QuantFormat::exl3;
                src.exl3_bits = static_cast<std::uint8_t>(j.bits);
                src.exl3_codebook = static_cast<std::uint8_t>(weights::Exl3Codebook::mcg);
                src.exl3_flags = 0u;
                kernels::dense::exl3_transcode_dense_chunked(
                    src, j.dst_data, j.dst_scales, static_cast<float*>(exl3_f32_stage_.data()),
                    exl3_f32_stage_.bytes(), bad_ptr, stream_);
            }
        }
        pending_exl3_transcode_.clear();
        exl3_stage_used_ = 0;
    }
}

void Loader::release_scratch() {
    if ((any_staging_allocated() || uploader_.has_gpu_buffers()) && stream_ != nullptr) {
        cuda::sync_setup(stream_);
    }
    uploader_.release_gpu();
    quant_stage_.reset();
    s8tc_stage_.reset();
    exl3_stage_.reset();
    exl3_stage_used_ = 0;
    exl3_f32_stage_.reset();
    exl3_bad_cnt_.reset();
    mixed_stage_.reset();
    fold_arena_.reset();
    nvfp4_raw_.clear();
    nvfp4_raw_.shrink_to_fit();
    nvfp4_codes_.clear();
    nvfp4_codes_.shrink_to_fit();
    nvfp4_scales_.clear();
    nvfp4_scales_.shrink_to_fit();
}

void Loader::queue_slice(const weights::checkpoint::TensorInfo& t, void* dst, std::size_t off,
                         std::size_t len) {
    const std::size_t bytes = (len == 0) ? (t.bytes - off) : len;
    SEPPIA_CHECK(off <= t.bytes && bytes <= t.bytes - off, "models::Loader: slice out of bounds");
    pending_slices_.push_back(cuda::UploadSlice{
        t.mapped,
        t.file_offset + off,
        bytes,
        dst,
        t.mapped ? nullptr : (t.data ? (t.data + off) : nullptr),
    });
}

void Loader::queue_host_slice(const weights::checkpoint::TensorInfo& t, void* dst, std::size_t off,
                              std::size_t len) {
    const std::size_t bytes = (len == 0) ? (t.bytes - off) : len;
    SEPPIA_CHECK(off <= t.bytes && bytes <= t.bytes - off,
                 "models::Loader: host slice out of bounds");
    pending_host_.push_back(cuda::HostReadSlice{
        t.mapped,
        t.file_offset + off,
        bytes,
        dst,
        t.mapped ? nullptr : (t.data ? (t.data + off) : nullptr),
    });
}

void* Loader::raw_upload(const weights::checkpoint::TensorInfo& t) {
    void* d = heap_.alloc(t.bytes, weights::k_align_bytes);
    queue_slice(t, d);
    return d;
}

const float* Loader::upload_f32(std::span<const float> vals) {
    return host_stage_.upload_f32(vals, heap_, uploader_, stream_);
}

const std::uint16_t* Loader::upload_bf16_from_f32(std::span<const float> vals) {
    return host_stage_.upload_bf16_from_f32<std::uint16_t>(vals, heap_, uploader_, stream_);
}

const float* Loader::load_norm_f32(std::string_view name, std::size_t expect_numel,
                                   bool add_one_hf) {
    return upload_f32(weights::read_norm_f32(bundle_, name, expect_numel, add_one_hf && !is_gguf_));
}

const std::uint16_t* Loader::load_bf16_matrix(std::string_view name, int rows, int cols) {
    return host_stage_.load_bf16_matrix<std::uint16_t>(
        bundle_, name, rows, cols, heap_, uploader_, stream_,
        [&](const auto& ti, void* dst) { queue_slice(ti, dst); });
}

void* Loader::acquire_stage(cuda::DeviceBuffer& retained, std::size_t need_bytes,
                            std::size_t cap_bytes, cuda::DeviceBuffer& temp_out) {
    staging_ever_allocated_ = true;
    const std::size_t aligned = math::align_up(need_bytes, weights::k_align_bytes);
    if (aligned > cap_bytes) {
        temp_out = cuda::DeviceBuffer(aligned);
        return temp_out.data();
    }
    if (retained.bytes() < aligned) {
        if (retained) cuda::sync_setup(stream_);
        retained = cuda::DeviceBuffer(aligned);
    }
    return retained.data();
}

bool Loader::can_stack_float(std::span<const StackedPart> parts) const {
    if (parts.empty()) return false;
    for (const StackedPart& p : parts) {
        if (p.rows <= 0 || has_lora(p.name)) return false;
        const weights::checkpoint::TensorInfo* ti = bundle_.find(p.name);
        if (ti == nullptr || !weights::is_float_storage(ti->storage)) return false;
    }
    return true;
}

weights::Dense Loader::load_stacked_float(std::span<const StackedPart> parts, int cols,
                                          std::optional<weights::QuantFormat> force_fmt) {
    int total_rows = 0;
    for (const StackedPart& p : parts) total_rows = weights::add_matrix_rows(total_rows, p.rows);
    SEPPIA_CHECK(total_rows > 0 && cols > 0, "models::Loader: invalid stacked float dims");
    const weights::QuantFormat req = force_fmt.value_or(target_dense_);
    const auto planes = weights::stacked_float_planes(req, total_rows, cols);
    const std::size_t row_b = static_cast<std::size_t>(cols) * sizeof(std::uint16_t);
    const std::size_t elems = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);

    if (planes.scale_bytes == 0) {
        auto* d = static_cast<std::byte*>(planes.bind(heap_).data);
        int r_off = 0;
        for (const StackedPart& p : parts) {
            const weights::checkpoint::TensorInfo& ti = bundle_.require(p.name);
            std::byte* dst = d + static_cast<std::size_t>(r_off) * row_b;
            const std::size_t part_elems =
                static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
            if (ti.storage == weights::Storage::bf16) {
                SEPPIA_CHECK(ti.bytes == part_elems * sizeof(std::uint16_t),
                             "models::Loader: stacked bf16 size mismatch for " +
                                 std::string(p.name));
                queue_slice(ti, dst);
            } else {
                const std::vector<float> vals = bundle_.read_f32(p.name);
                SEPPIA_CHECK(vals.size() == part_elems,
                             "models::Loader: stacked float numel mismatch for " +
                                 std::string(p.name));
                host_stage_.upload_bf16_to(dst, vals, uploader_, stream_);
            }
            r_off += p.rows;
        }
        return weights::Dense{d, nullptr, nullptr, nullptr, total_rows, cols, 0,
                              weights::QuantFormat::bf16};
    }

    const std::size_t stage_bytes = elems * sizeof(std::uint16_t);
    cuda::DeviceBuffer temp_stage;
    void* stage_ptr = acquire_stage(quant_stage_, stage_bytes, k_quant_stage_cap_bytes, temp_stage);
    auto* base = static_cast<std::byte*>(stage_ptr);
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(parts.size());
    int r_off = 0;
    for (const StackedPart& p : parts) {
        const weights::checkpoint::TensorInfo& ti = bundle_.require(p.name);
        std::byte* dst = base + static_cast<std::size_t>(r_off) * row_b;
        const std::size_t part_elems =
            static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
        if (ti.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(ti.bytes == part_elems * sizeof(std::uint16_t),
                         "models::Loader: stacked bf16 size mismatch for " + std::string(p.name));
            slices.push_back(cuda::UploadSlice{ti.mapped, ti.file_offset, ti.bytes, dst,
                                               ti.mapped ? nullptr : ti.data});
        } else {
            const std::vector<float> vals = bundle_.read_f32(p.name);
            SEPPIA_CHECK(vals.size() == part_elems,
                         "models::Loader: stacked quant numel mismatch for " + std::string(p.name));
            host_stage_.upload_bf16_to(dst, vals, uploader_, stream_);
        }
        r_off += p.rows;
    }
    if (!slices.empty()) {
        uploader_.upload(std::span<const cuda::UploadSlice>(slices.data(), slices.size()), stream_);
    }
    host_stage_.flush(uploader_, stream_);
    const auto out =
        models::quantize_dense_rows(stage_ptr, req, total_rows, cols, planes.bind(heap_), stream_);
    if (temp_stage) cuda::sync_setup(stream_);
    return out;
}

void Loader::append_fp8_row_scales(std::string_view sc_name, int rows, std::string_view tag,
                                   std::vector<float>& out) {
    const std::vector<float> sc = bundle_.read_f32(sc_name);
    if (sc.size() == 1u) {
        SEPPIA_CHECK(std::isfinite(sc[0]) && sc[0] >= 0.0f,
                     "models::Loader: invalid fp8 scalar weight_scale for " + std::string(tag));
        out.insert(out.end(), static_cast<std::size_t>(rows), sc[0]);
        return;
    }
    SEPPIA_CHECK(sc.size() == static_cast<std::size_t>(rows),
                 "models::Loader: fp8 weight_scale size mismatch for " + std::string(tag));
    for (float v : sc) {
        SEPPIA_CHECK(std::isfinite(v) && v >= 0.0f,
                     "models::Loader: invalid fp8 row weight_scale for " + std::string(tag));
    }
    out.insert(out.end(), sc.begin(), sc.end());
}

weights::Dense Loader::upload_fp8_to_mxfp8(std::span<const StackedPart> parts, int total_rows,
                                           int cols, std::span<const float> scales,
                                           weights::QuantFormat src_fmt,
                                           weights::DensePlanes::Buffers dst) {
    const std::size_t total_elems =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
    const std::size_t w_aligned = math::align_up(total_elems, weights::k_align_bytes);
    const std::size_t sc_bytes = scales.size() * sizeof(float);
    cuda::DeviceBuffer temp_raw;
    auto* raw_base = static_cast<std::byte*>(
        acquire_stage(s8tc_stage_, w_aligned + sc_bytes, k_quant_stage_cap_bytes, temp_raw));
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(parts.size() + 1u);
    std::size_t w_off = 0;
    for (const StackedPart& p : parts) {
        const weights::checkpoint::TensorInfo& tw = bundle_.require(p.name);
        const std::size_t part_bytes =
            static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
        SEPPIA_CHECK(tw.storage == weights::Storage::fp8_e4m3 && tw.bytes == part_bytes,
                     "models::Loader: fp8 mxfp8-repack size mismatch for " + std::string(p.name));
        slices.push_back(cuda::UploadSlice{tw.mapped, tw.file_offset, tw.bytes, raw_base + w_off,
                                           tw.mapped ? nullptr : tw.data});
        w_off += part_bytes;
    }
    slices.push_back(cuda::UploadSlice{nullptr, 0, sc_bytes, raw_base + w_aligned,
                                       reinterpret_cast<const std::byte*>(scales.data())});
    uploader_.upload(slices, stream_);
    const weights::Dense staged{raw_base, raw_base + w_aligned, nullptr, nullptr, total_rows, cols,
                                0,        src_fmt};
    cuda::DeviceBuffer temp_bf16;
    void* bf16 = acquire_stage(quant_stage_, total_elems * sizeof(std::uint16_t),
                               k_quant_stage_cap_bytes, temp_bf16);
    kernels::dense::dequant_rows(staged, bf16, stream_);
    const auto out = models::quantize_dense_rows(bf16, weights::QuantFormat::mxfp8, total_rows, cols,
                                                dst, stream_);
    if (temp_bf16 || temp_raw) cuda::sync_setup(stream_);
    return out;
}

weights::Dense Loader::try_load_fp8(std::span<const StackedPart> parts, int cols,
                                    std::optional<weights::QuantFormat> force_fmt,
                                    bool block_only) {
    using F = weights::QuantFormat;
    if (is_gguf_ || parts.empty() || cols <= 0) return {};
    int rows = 0;
    F source = F::bf16;
    std::vector<const weights::checkpoint::TensorInfo*> scale_parts;
    scale_parts.reserve(parts.size());
    for (const StackedPart& p : parts) {
        if (p.rows <= 0 || has_lora(p.name)) return {};
        const auto* t = bundle_.find(p.name);
        if (!t) return {};
        const auto fp8 = weights::probe_fp8_dense(bundle_, *t, p.rows, cols);
        if (!fp8 || (block_only && fp8->format != F::fp8_block) ||
            (parts.size() > 1u && !fp8->stackable(p.rows, cols)) ||
            (rows != 0 && source != fp8->format)) {
            return {};
        }
        source = fp8->format;
        scale_parts.push_back(&fp8->scales);
        rows = weights::add_matrix_rows(rows, p.rows);
    }

    const auto layout = weights::fp8_layout(source, force_fmt.value_or(target_dense_), rows, cols);
    const auto dst = layout.planes.bind(heap_);
    const bool direct = layout.format == F::fp8_block && parts.size() == 1u &&
                        scale_parts.front()->storage == weights::Storage::f32;
    if (direct) {
        queue_slice(*scale_parts.front(), dst.scales);
    } else {
        const auto count = weights::fp8_scale_count(source, rows, cols);
        std::vector<float> scales;
        scales.reserve(count);
        std::size_t part = 0;
        for (const StackedPart& p : parts) {
            const auto& scale = *scale_parts[part++];
            if (source == F::fp8_block) {
                const auto values = bundle_.read_f32(scale.name);
                scales.insert(scales.end(), values.begin(), values.end());
            } else {
                append_fp8_row_scales(scale.name, p.rows, p.name, scales);
            }
        }
        SEPPIA_CHECK(scales.size() == count, "models::Loader: FP8 scale count mismatch");
        if (layout.format == F::mxfp8) {
            return upload_fp8_to_mxfp8(parts, rows, cols, scales, source, dst);
        }
        host_stage_.stage_bytes(dst.scales, scales.data(), layout.planes.scale_bytes, uploader_,
                                stream_);
    }
    auto* codes = static_cast<std::byte*>(dst.data);
    for (const StackedPart& p : parts) {
        const auto& t = bundle_.require(p.name);
        queue_slice(t, codes);
        codes += t.bytes;
    }
    return {dst.data, dst.scales, nullptr, nullptr, rows, cols, 0, source};
}

weights::Dense Loader::stage_nvfp4_dense(const weights::checkpoint::TensorInfo& tp,
                                         const weights::checkpoint::TensorInfo& ts, int rows,
                                         int cols, float global_scale, std::byte* raw_base) {
    const std::size_t w_aligned = math::align_up(tp.bytes, weights::k_align_bytes);
    const std::array<cuda::UploadSlice, 2> slices{{
        {tp.mapped, tp.file_offset, tp.bytes, raw_base, tp.mapped ? nullptr : tp.data},
        {ts.mapped, ts.file_offset, ts.bytes, raw_base + w_aligned, ts.mapped ? nullptr : ts.data},
    }};
    uploader_.upload(slices, stream_);
    weights::Dense src{};
    src.data = raw_base;
    src.scales = raw_base + w_aligned;
    src.rows = rows;
    src.cols = cols;
    src.format = weights::QuantFormat::nvfp4;
    src.global_scale = global_scale;
    return src;
}

weights::Dense Loader::load_nvfp4_dense(const weights::Nvfp4DenseNames& nv, int rows, int cols,
                                        bool repack_to_fp8, bool allow_swizzle) {
    const auto src = weights::read_nvfp4_dense_source(bundle_, nv, rows, cols);
    const auto layout = weights::nvfp4_layout(rows, cols, src.factors.act_scale,
                                              allow_swizzle && allow_nvfp4_lt_, repack_to_fp8);
    const auto dst = layout.planes.bind(heap_);
    if (layout.format == weights::QuantFormat::fp8) {
        cuda::DeviceBuffer temp_raw;
        const std::size_t raw_need =
            math::align_up(src.packed.bytes, weights::k_align_bytes) +
            math::align_up(src.scales.bytes, weights::k_align_bytes);
        auto* raw_base = static_cast<std::byte*>(
            acquire_stage(s8tc_stage_, raw_need, k_quant_stage_cap_bytes, temp_raw));
        const auto staged =
            stage_nvfp4_dense(src.packed, src.scales, rows, cols, src.factors.global_scale, raw_base);
        kernels::dense::dequant_fp8_rows(staged, dst.data, static_cast<float*>(dst.scales),
                                         stream_);
        if (temp_raw) cuda::sync_setup(stream_);
        return {dst.data, dst.scales, nullptr, nullptr, rows, cols, 0, layout.format};
    }
    return src.upload(rows, cols, dst, pending_nvfp4_swizzle_,
                      [&](const auto& t, void* d) { queue_slice(t, d); });
}

void Loader::dequant_nvfp4_to_bf16(const weights::Nvfp4DenseNames& nv, int rows, int cols,
                                   void* wbf_ptr, const lora::FoldLayout::Buffers& buffers) {
    const auto src = weights::read_nvfp4_dense_source(bundle_, nv, rows, cols);
    const std::size_t raw_need = math::align_up(src.packed.bytes, weights::k_align_bytes) +
                                 math::align_up(src.scales.bytes, weights::k_align_bytes);
    const auto staged = stage_nvfp4_dense(src.packed, src.scales, rows, cols,
                                          src.factors.global_scale, buffers.source(raw_need));
    kernels::dense::dequant_rows(staged, wbf_ptr, stream_);
}

void Loader::dequant_fp8_to_bf16(const weights::checkpoint::TensorInfo& tw, int rows, int cols,
                                 std::span<const float> scales, weights::QuantFormat src_fmt,
                                 std::string_view tag, void* wbf_ptr,
                                 const lora::FoldLayout::Buffers& buffers) {
    const std::size_t expect_w = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    SEPPIA_CHECK(tw.storage == weights::Storage::fp8_e4m3 && tw.bytes == expect_w,
                 "models::Loader: fp8 LoRA base size mismatch for " + std::string(tag));
    const std::size_t w_aligned = math::align_up(expect_w, weights::k_align_bytes);
    const std::size_t sc_bytes = scales.size() * sizeof(float);
    auto* raw_base = buffers.source(checked::add(w_aligned, sc_bytes));
    const std::array<cuda::UploadSlice, 2> slices{{
        {tw.mapped, tw.file_offset, tw.bytes, raw_base, tw.mapped ? nullptr : tw.data},
        {nullptr, 0, sc_bytes, raw_base + w_aligned,
         reinterpret_cast<const std::byte*>(scales.data())},
    }};
    uploader_.upload(slices, stream_);
    const weights::Dense src{raw_base, raw_base + w_aligned, nullptr, nullptr, rows, cols, 0,
                             src_fmt};
    kernels::dense::dequant_rows(src, wbf_ptr, stream_);
}

weights::Dense Loader::load_dense_lora(std::string_view name, int rows, int cols,
                                       std::optional<weights::QuantFormat> force_fmt,
                                       bool allow_fp8_repack) {
    staging_ever_allocated_ = true;
    const std::string nm(name);
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 32) == 0,
                 "models::Loader: LoRA target needs cols % 32 == 0: " + nm);
    const auto stage = models::projection_fold_stage(bundle_, *lora_stack_, name, rows, cols,
                                                    k_lora_fold_scratch_bytes);
    const auto buffers = fold_arena_.bind(stage, stream_);
    const auto elems = weights::matrix_elements(rows, cols);
    const auto wbf_bytes = stage.bf16_bytes;
    void* wbf_ptr = buffers.bf16;
    bool float_base = false;

    const std::string_view stem_sv = lora::strip_weight_suffix(name);
    if (const auto nv = !is_gguf_ ? weights::probe_nvfp4_dense(bundle_, stem_sv)
                                  : std::optional<weights::Nvfp4DenseNames>{};
        nv.has_value()) {
        dequant_nvfp4_to_bf16(*nv, rows, cols, wbf_ptr, buffers);
    } else if (!is_gguf_ && !bundle_.contains(name) && weights::has_exl3_module(bundle_, stem_sv)) {
        if (!pending_exl3_transcode_.empty()) flush();
        Bump src_bump = Bump::over(buffers.raw.data(), buffers.raw.size());
        const weights::Dense exl3_src = weights::upload_exl3_dense(
            bundle_, uploader_, src_bump, stream_, stem_sv, rows, cols, &exl3_stage_);
        kernels::dense::dequant_rows(exl3_src, wbf_ptr, stream_);
    } else {
        const weights::checkpoint::TensorInfo& t = bundle_.require(name);
        const std::string stem(stem_sv);
        if (!is_gguf_ && t.storage == weights::Storage::fp8_e4m3 &&
            bundle_.contains(stem + ".weight_scale_inv")) {
            const weights::checkpoint::TensorInfo& ts = bundle_.require(stem + ".weight_scale_inv");
            const std::size_t expect_elems = static_cast<std::size_t>(math::ceil_div(rows, 128)) *
                                             static_cast<std::size_t>(math::ceil_div(cols, 128));
            const std::size_t eb = float_storage_elem_bytes(ts.storage);
            SEPPIA_CHECK(eb > 0 && ts.bytes == expect_elems * eb,
                         "models::Loader: fp8_block LoRA scale size mismatch for " + nm);
            const std::vector<float> vals = bundle_.read_f32(ts.name);
            SEPPIA_CHECK(vals.size() == expect_elems,
                         "models::Loader: fp8_block LoRA scale numel mismatch for " + nm);
            dequant_fp8_to_bf16(t, rows, cols, vals, weights::QuantFormat::fp8_block, name, wbf_ptr,
                                buffers);
        } else if (!is_gguf_ && t.storage == weights::Storage::fp8_e4m3 &&
                   bundle_.contains(stem + ".weight_scale")) {
            std::vector<float> row_scales;
            row_scales.reserve(static_cast<std::size_t>(rows));
            append_fp8_row_scales(stem + ".weight_scale", rows, name, row_scales);
            dequant_fp8_to_bf16(t, rows, cols, row_scales, weights::QuantFormat::fp8, name, wbf_ptr,
                                buffers);
        } else if (weights::is_float_storage(t.storage)) {
            float_base = true;
            if (t.storage == weights::Storage::bf16) {
                SEPPIA_CHECK(t.bytes == wbf_bytes,
                             "models::Loader: bf16 LoRA base size mismatch for " + nm);
                const cuda::UploadSlice sl{t.mapped, t.file_offset, t.bytes, wbf_ptr,
                                           t.mapped ? nullptr : t.data};
                uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
            } else {
                const std::vector<float> vals = bundle_.read_f32(name);
                SEPPIA_CHECK(vals.size() == elems,
                             "models::Loader: float LoRA base numel mismatch for " + nm);
                host_stage_.upload_bf16_to(wbf_ptr, vals, uploader_, stream_);
                host_stage_.flush(uploader_, stream_);
            }
        } else if (t.storage == weights::Storage::nvfp4_ggml) {
            models::dequant_gguf_nvfp4_rows_to_bf16(bundle_, t, 0, rows, cols, buffers.raw, wbf_ptr,
                                                   uploader_, stream_, nvfp4_raw_);
        } else {
            const auto fmt = weights::storage_to_quant_format(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "models::Loader: unsupported LoRA base format for " + nm);
            const auto expect_b = weights::storage_bytes(t.storage, static_cast<std::size_t>(cols),
                                                         static_cast<std::size_t>(rows));
            SEPPIA_CHECK(expect_b.has_value() && t.bytes == *expect_b,
                         "models::Loader: quantized LoRA base size mismatch for " + nm);
            const std::size_t raw_a = math::align_up(t.bytes, weights::k_align_bytes);
            const std::size_t split_a =
                (*fmt == weights::QuantFormat::q8_0)
                    ? math::align_up(elems + (elems / 32u) * sizeof(std::uint16_t),
                                     weights::k_align_bytes)
                    : 0;
            auto* raw_base = buffers.source(raw_a + split_a);
            const cuda::UploadSlice sl{t.mapped, t.file_offset, t.bytes, raw_base,
                                       t.mapped ? nullptr : t.data};
            uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
            weights::Dense src{raw_base, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
            if (*fmt == weights::QuantFormat::q8_0) {
                const std::size_t n_blk = elems / 32u;
                std::byte* qs = raw_base + raw_a;
                kernels::dense::split_q8_0(raw_base, n_blk, qs, qs + elems, stream_);
                src = weights::Dense{qs, qs + elems, nullptr, nullptr, rows, cols, 0,
                                     weights::QuantFormat::q8_0};
            }
            kernels::dense::dequant_rows(src, wbf_ptr, stream_);
        }
    }

    const auto factors = lora::read_factors(*lora_stack_, name, buffers.factors,
                                            stream_, &uploader_);
    lora::fold_bf16(wbf_ptr, rows, cols, factors, stream_, buffers.scratch, stage.scratch_bytes);

    weights::Dense out{};
    const bool quantized =
        retain_quantized_folds_ && !float_base && force_fmt != weights::QuantFormat::bf16;
    const auto [fmt, planes] =
        weights::folded_projection(rows, cols, force_fmt.value_or(target_dense_), quantized,
                                 dense_fp8_repack_ && allow_fp8_repack);
    const auto dst = planes.bind(heap_);
    if (fmt == weights::QuantFormat::q8_0) {
        auto* d = static_cast<std::byte*>(dst.data);
        kernels::dense::exl3_quant_bf16_to_split_q8_0(wbf_ptr, rows, cols, d, d + elems,
                                                      ensure_exl3_bad_cnt(), stream_);
        out = weights::Dense{d, d + elems, nullptr, nullptr, rows, cols, 0, fmt};
    } else if (planes.scale_bytes > 0) {
        out = models::quantize_dense_rows(wbf_ptr, fmt, rows, cols, dst, stream_);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst.data, wbf_ptr, wbf_bytes, cudaMemcpyDeviceToDevice, stream_));
        out = weights::Dense{dst.data, nullptr, nullptr, nullptr, rows, cols, 0,
                             weights::QuantFormat::bf16};
    }
    fold_arena_.finish(stage, k_quant_stage_cap_bytes, stream_);
    lora_applied_.insert(std::string(lora::strip_prefixes(name)));
    ++lora_tensors_;
    lora_bytes_ += planes.payload_bytes();
    return out;
}

std::size_t Loader::reserve_exl3_stage(std::size_t bytes) {
    staging_ever_allocated_ = true;
    const std::size_t need = math::align_up(bytes, weights::k_align_bytes);
    SEPPIA_CHECK(need <= k_exl3_batch_bytes,
                 "models::Loader: EXL3 stage request exceeds batch limit");
    if (!exl3_stage_ || exl3_stage_.bytes() < k_exl3_batch_bytes) {
        if (exl3_stage_) {
            flush();
            cuda::sync_setup(stream_);
        }
        exl3_stage_ = cuda::DeviceBuffer(k_exl3_batch_bytes);
        exl3_stage_used_ = 0;
    } else if (exl3_stage_used_ + need > exl3_stage_.bytes()) {
        flush();
    }
    const std::size_t off = exl3_stage_used_;
    exl3_stage_used_ += need;
    return off;
}

void Loader::queue_exl3_transcode_slice(std::string_view stem, int rows, int cols,
                                        std::byte* base_data, std::byte* base_scales,
                                        int row_offset) {
    const std::string s(stem);
    const weights::checkpoint::TensorInfo& tr = bundle_.require(s + ".trellis");
    const weights::checkpoint::TensorInfo& suh = bundle_.require(s + ".suh");
    const weights::checkpoint::TensorInfo& svh = bundle_.require(s + ".svh");
    const int bits = weights::parse_exl3_trellis_bits(tr, rows, cols, stem);
    SEPPIA_CHECK(bits == 4 || bits == 8,
                 "models::Loader: EXL3 transcode requires 4-bit or 8-bit trellis for " + s);
    weights::check_exl3_vec(suh, cols, s + ".suh");
    weights::check_exl3_vec(svh, rows, s + ".svh");
    const weights::Exl3Codebook cb = weights::probe_exl3_codebook(bundle_, stem);
    SEPPIA_CHECK(cb == weights::Exl3Codebook::mcg,
                 "models::Loader: EXL3 transcode requires MCG codebook for " + s);
    if (!exl3_mcg_verified_) {
        weights::verify_exl3_mcg_scalar(bundle_.require(s + ".mcg"), uploader_, stem);
        exl3_mcg_verified_ = true;
    }
    SEPPIA_CHECK((rows % 128) == 0 && (cols % 128) == 0,
                 "models::Loader: EXL3 transcode requires 128-aligned shape for " + s);

    const std::size_t tr_a = math::align_up(tr.bytes, weights::k_align_bytes);
    const std::size_t suh_a = math::align_up(suh.bytes, weights::k_align_bytes);
    const std::size_t svh_a = math::align_up(svh.bytes, weights::k_align_bytes);
    const std::size_t base_off = reserve_exl3_stage(tr_a + suh_a + svh_a);
    auto* st_ptr = static_cast<std::byte*>(exl3_stage_.data());
    queue_slice(tr, st_ptr + base_off);
    queue_slice(suh, st_ptr + base_off + tr_a);
    queue_slice(svh, st_ptr + base_off + tr_a + suh_a);

    std::byte* dst_d = base_data + static_cast<std::size_t>(row_offset) * cols;
    std::byte* dst_s =
        base_scales + static_cast<std::size_t>(row_offset) * (cols / 32) * sizeof(std::uint16_t);
    pending_exl3_transcode_.push_back(Exl3TranscodeJob{
        base_off, base_off + tr_a, base_off + tr_a + suh_a, dst_d, dst_s, rows, cols, bits, false});
}

void Loader::queue_bf16_to_q8_slice(std::string_view name, int rows, int cols, std::byte* base_data,
                                    std::byte* base_scales, int row_offset) {
    const weights::checkpoint::TensorInfo& ti = bundle_.require(name);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t bf_bytes = elems * sizeof(std::uint16_t);
    const std::size_t off = reserve_exl3_stage(bf_bytes);
    auto* st_dst = static_cast<std::byte*>(exl3_stage_.data()) + off;
    if (ti.storage == weights::Storage::bf16) {
        SEPPIA_CHECK(ti.bytes == bf_bytes,
                     "models::Loader: bf16 slice size mismatch for " + std::string(name));
        queue_slice(ti, st_dst);
    } else {
        const std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(vals.size() == elems,
                     "models::Loader: float slice numel mismatch for " + std::string(name));
        host_stage_.upload_bf16_to(st_dst, vals, uploader_, stream_);
    }
    std::byte* dst_d = base_data + static_cast<std::size_t>(row_offset) * cols;
    std::byte* dst_s =
        base_scales + static_cast<std::size_t>(row_offset) * (cols / 32) * sizeof(std::uint16_t);
    pending_exl3_transcode_.push_back(
        Exl3TranscodeJob{off, 0, 0, dst_d, dst_s, rows, cols, 0, true});
}

weights::Dense Loader::try_load_stacked_exl3_q8(std::span<const StackedPart> parts, int cols) {
    if (is_gguf_ || exl3_dense_mode_ != weights::Exl3DenseMode::q8_0 || parts.empty() ||
        cols <= 0 || (cols % 128) != 0) {
        return {};
    }
    bool any_exl3 = false;
    int total_rows = 0;
    for (const StackedPart& p : parts) {
        if (p.rows <= 0 || has_lora(p.name)) return {};
        const std::string_view stem = lora::strip_weight_suffix(p.name);
        if (!bundle_.contains(p.name) && weights::has_exl3_module(bundle_, stem)) {
            if ((p.rows % 128) != 0) return {};
            const std::string s(stem);
            const std::size_t need =
                math::align_up(bundle_.require(s + ".trellis").bytes, weights::k_align_bytes) +
                math::align_up(bundle_.require(s + ".suh").bytes, weights::k_align_bytes) +
                math::align_up(bundle_.require(s + ".svh").bytes, weights::k_align_bytes);
            if (need > k_exl3_batch_bytes) return {};
            any_exl3 = true;
        } else if (const weights::checkpoint::TensorInfo* ti = bundle_.find(p.name);
                   ti != nullptr && weights::is_float_storage(ti->storage)) {
            const std::size_t bf_bytes =
                static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols) *
                sizeof(std::uint16_t);
            if (math::align_up(bf_bytes, weights::k_align_bytes) > k_exl3_batch_bytes) return {};
        } else {
            return {};
        }
        total_rows = weights::add_matrix_rows(total_rows, p.rows);
    }
    if (!any_exl3) return {};

    const std::size_t qs_b = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
    const std::size_t ds_b = static_cast<std::size_t>(total_rows) *
                             static_cast<std::size_t>(cols / 32) * sizeof(std::uint16_t);
    auto* d = static_cast<std::byte*>(heap_.alloc(qs_b + ds_b, weights::k_align_bytes));
    std::byte* s = d + qs_b;
    int row_off = 0;
    for (const StackedPart& p : parts) {
        const std::string_view stem = lora::strip_weight_suffix(p.name);
        if (!bundle_.contains(p.name) && weights::has_exl3_module(bundle_, stem)) {
            queue_exl3_transcode_slice(stem, p.rows, cols, d, s, row_off);
        } else {
            queue_bf16_to_q8_slice(p.name, p.rows, cols, d, s, row_off);
        }
        row_off += p.rows;
    }
    return weights::Dense{d, s, nullptr, nullptr, total_rows, cols, 0, weights::QuantFormat::q8_0};
}

void Loader::load_mixed_half_float(const weights::checkpoint::TensorInfo& t, std::size_t half_idx,
                                   int num_experts, int inter, int hidden, std::byte* dst,
                                   bool on_host) {
    const std::size_t exp_elems =
        static_cast<std::size_t>(inter) * static_cast<std::size_t>(hidden);
    const std::size_t dst_half_bytes = exp_elems * sizeof(std::uint16_t);
    const bool is_f32 = (t.storage == weights::Storage::f32);
    const std::size_t src_exp_bytes = exp_elems * (is_f32 ? sizeof(float) : sizeof(std::uint16_t));
    const int chunk = std::max(
        1, std::min(num_experts, static_cast<int>((std::size_t{16} << 20) /
                                                  std::max<std::size_t>(dst_half_bytes, 1))));
    std::vector<std::byte> raw_buf(static_cast<std::size_t>(chunk) * src_exp_bytes);
    std::vector<std::uint16_t> bf_buf(static_cast<std::size_t>(chunk) * exp_elems);
    std::vector<cuda::UploadSlice> slices;
    if (!on_host) slices.reserve(static_cast<std::size_t>(chunk));

    for (int e0 = 0; e0 < num_experts; e0 += chunk) {
        const int cnt = std::min(chunk, num_experts - e0);
        const std::size_t src_off = static_cast<std::size_t>(e0) * src_exp_bytes;
        uploader_.read_host(raw_buf.data(), t.mapped, t.file_offset + src_off,
                            static_cast<std::size_t>(cnt) * src_exp_bytes, host_src_at(t, src_off));
        const std::size_t n = static_cast<std::size_t>(cnt) * exp_elems;
        for (std::size_t i = 0; i < n; ++i) {
            if (is_f32) {
                float v = 0.0f;
                std::memcpy(&v, raw_buf.data() + i * sizeof(float), sizeof(float));
                bf_buf[i] = f32_to_bf16(v);
            } else {
                std::uint16_t h = 0;
                std::memcpy(&h, raw_buf.data() + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
                bf_buf[i] = f32_to_bf16(f16_to_f32(h));
            }
        }
        if (on_host) {
            for (int k = 0; k < cnt; ++k) {
                std::memcpy(dst + split_half_off(e0 + k, half_idx, dst_half_bytes),
                            bf_buf.data() + static_cast<std::size_t>(k) * exp_elems,
                            dst_half_bytes);
            }
        } else {
            slices.clear();
            for (int k = 0; k < cnt; ++k) {
                slices.push_back(cuda::UploadSlice{
                    nullptr,
                    0,
                    dst_half_bytes,
                    dst + split_half_off(e0 + k, half_idx, dst_half_bytes),
                    reinterpret_cast<const std::byte*>(bf_buf.data() +
                                                       static_cast<std::size_t>(k) * exp_elems),
                });
            }
            uploader_.upload(slices, stream_);
        }
    }
}

void Loader::load_mixed_half_quant(const weights::checkpoint::TensorInfo& t, std::size_t half_idx,
                                   int num_experts, int inter, int hidden, std::byte* dst,
                                   bool on_host, weights::QuantFormat target_fmt,
                                   std::size_t dst_half_bytes) {
    const auto src_fmt = weights::storage_to_quant_format(t.storage);
    SEPPIA_CHECK(src_fmt.has_value(),
                 "models::Loader: unsupported separate expert format for " + t.name);
    const bool need_pack = (target_fmt == weights::QuantFormat::q8_0);
    const std::size_t src_exp_bytes = t.bytes / static_cast<std::size_t>(num_experts);
    const std::size_t bf16_half_bytes =
        static_cast<std::size_t>(inter) * static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
    const std::size_t per_exp_stage =
        src_exp_bytes + bf16_half_bytes + (need_pack ? dst_half_bytes : 0);
    constexpr std::size_t k_mixed_chunk_budget = std::size_t{32} << 20;
    const int chunk = std::max(
        1, std::min(num_experts, static_cast<int>(k_mixed_chunk_budget /
                                                  std::max<std::size_t>(per_exp_stage, 1))));
    const std::size_t raw_a =
        math::align_up(static_cast<std::size_t>(chunk) * src_exp_bytes, weights::k_align_bytes);
    const std::size_t bf_a =
        math::align_up(static_cast<std::size_t>(chunk) * bf16_half_bytes, weights::k_align_bytes);
    const std::size_t out_a =
        need_pack
            ? math::align_up(static_cast<std::size_t>(chunk) * dst_half_bytes, weights::k_align_bytes)
            : 0;
    cuda::DeviceBuffer temp_stage;
    auto* stage = static_cast<std::byte*>(
        acquire_stage(mixed_stage_, raw_a + bf_a + out_a, k_quant_stage_cap_bytes, temp_stage));
    std::byte* raw_dev = stage;
    std::byte* bf_dev = stage + raw_a;
    std::byte* out_dev = need_pack ? (bf_dev + bf_a) : bf_dev;
    const cudaMemcpyKind copy_kind = on_host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;

    for (int e0 = 0; e0 < num_experts; e0 += chunk) {
        const int cnt = std::min(chunk, num_experts - e0);
        const std::size_t src_off = static_cast<std::size_t>(e0) * src_exp_bytes;
        const cuda::UploadSlice sl{t.mapped, t.file_offset + src_off,
                                   static_cast<std::size_t>(cnt) * src_exp_bytes, raw_dev,
                                   host_src_at(t, src_off)};
        uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
        const weights::Dense src{raw_dev, nullptr, nullptr, nullptr, cnt * inter, hidden, 0,
                                 *src_fmt};
        kernels::dense::dequant_rows(src, bf_dev, stream_);
        if (need_pack) {
            kernels::dense::pack_bf16_to_q8_0(bf_dev, cnt * inter, hidden, out_dev, stream_);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst + split_half_off(e0, half_idx, dst_half_bytes),
                                     2u * dst_half_bytes, out_dev, dst_half_bytes, dst_half_bytes,
                                     static_cast<std::size_t>(cnt), copy_kind, stream_));
    }
    if (temp_stage) cuda::sync_setup(stream_);
}

void Loader::load_mixed_separate_gate_up(const weights::checkpoint::TensorInfo& wg,
                                         const weights::checkpoint::TensorInfo& wu, int num_experts,
                                         int inter, int hidden, std::byte* dst, bool on_host,
                                         weights::QuantFormat target_fmt,
                                         std::size_t dst_half_bytes) {
    const weights::Storage target_storage =
        target_fmt == weights::QuantFormat::bf16 ? weights::Storage::bf16 : weights::Storage::q8_0;
    const std::size_t total_rows =
        static_cast<std::size_t>(inter) * static_cast<std::size_t>(num_experts);
    const std::array<const weights::checkpoint::TensorInfo*, 2> halves{&wg, &wu};
    for (const weights::checkpoint::TensorInfo* tp : halves) {
        SEPPIA_CHECK(weights::is_float_storage(tp->storage) ||
                         weights::storage_to_quant_format(tp->storage).has_value(),
                     "models::Loader: unsupported separate expert format for " + tp->name);
        const auto expect_b =
            weights::storage_bytes(tp->storage, static_cast<std::size_t>(hidden), total_rows);
        SEPPIA_CHECK(expect_b.has_value() && tp->bytes == *expect_b,
                     "models::Loader: separate expert byte size mismatch for " + tp->name);
    }

    auto load_direct = [&](const weights::checkpoint::TensorInfo& t, std::size_t half_idx) {
        std::vector<cuda::HostReadSlice> reads;
        if (on_host) reads.reserve(static_cast<std::size_t>(num_experts));
        for (int e = 0; e < num_experts; ++e) {
            const std::size_t src_off = static_cast<std::size_t>(e) * dst_half_bytes;
            std::byte* dst_ptr = dst + split_half_off(e, half_idx, dst_half_bytes);
            if (on_host) {
                reads.push_back(cuda::HostReadSlice{t.mapped, t.file_offset + src_off,
                                                    dst_half_bytes, dst_ptr,
                                                    host_src_at(t, src_off)});
            } else {
                queue_slice(t, dst_ptr, src_off, dst_half_bytes);
            }
        }
        if (on_host) uploader_.read_host_batch(reads);
    };

    for (std::size_t h = 0; h < 2; ++h) {
        const weights::checkpoint::TensorInfo& t = *halves[h];
        if (t.storage == target_storage) {
            load_direct(t, h);
        } else if (weights::is_float_storage(t.storage)) {
            load_mixed_half_float(t, h, num_experts, inter, hidden, dst, on_host);
        }
    }
    for (std::size_t h = 0; h < 2; ++h) {
        const weights::checkpoint::TensorInfo& t = *halves[h];
        if (t.storage != target_storage && !weights::is_float_storage(t.storage)) {
            load_mixed_half_quant(t, h, num_experts, inter, hidden, dst, on_host, target_fmt,
                                  dst_half_bytes);
        }
    }
}

weights::Dense Loader::upload_s8tc(std::span<const weights::QuantizedProjection::Part> parts,
                                   const weights::QuantizedProjection& layout) {
    std::vector<models::TensorUploadPart> up_parts;
    up_parts.reserve(parts.size());
    for (const auto& [tp, rp] : parts) up_parts.push_back(models::TensorUploadPart{tp, rp});
    void* dst = layout.planes.bind(heap_).data;
    models::upload_repack_s8tc_chunked(up_parts, layout.rows, layout.cols, layout.format, dst,
                                      uploader_, stream_);
    weights::Dense out{dst, nullptr, nullptr, nullptr, layout.rows, layout.cols, 0, layout.format};
    out.layout = weights::DenseLayout::s8tc_16x32;
    return out;
}

weights::Dense Loader::upload_q8_split(std::span<const weights::QuantizedProjection::Part> parts,
                                       const weights::QuantizedProjection& layout) {
    const std::size_t elems =
        static_cast<std::size_t>(layout.rows) * static_cast<std::size_t>(layout.cols);
    std::vector<models::TensorUploadPart> up_parts;
    up_parts.reserve(parts.size());
    for (const auto& [tp, rp] : parts) up_parts.push_back(models::TensorUploadPart{tp, rp});
    auto* dst = static_cast<std::byte*>(layout.planes.bind(heap_).data);
    models::upload_split_q8_0_chunked(up_parts, layout.rows, layout.cols, dst, dst + elems,
                                     uploader_, stream_);
    return weights::Dense{dst,         dst + elems, nullptr, nullptr,
                          layout.rows, layout.cols, 0,       weights::QuantFormat::q8_0};
}

weights::Dense Loader::upload_fp8_repack(std::span<const weights::QuantizedProjection::Part> parts,
                                         const weights::QuantizedProjection& layout) {
    const std::size_t elems =
        static_cast<std::size_t>(layout.rows) * static_cast<std::size_t>(layout.cols);
    const std::size_t raw_a = math::align_up(layout.raw_bytes, weights::k_align_bytes);
    const std::size_t split_a =
        (layout.format == weights::QuantFormat::q8_0)
            ? math::align_up(elems + (elems / 32u) * sizeof(std::uint16_t), weights::k_align_bytes)
            : 0;
    cuda::DeviceBuffer temp_raw;
    cuda::DeviceBuffer temp_bf16;
    auto* raw_base = static_cast<std::byte*>(
        acquire_stage(s8tc_stage_, raw_a + split_a, k_quant_stage_cap_bytes, temp_raw));
    void* bf16_ptr = acquire_stage(quant_stage_, elems * sizeof(std::uint16_t),
                                   k_quant_stage_cap_bytes, temp_bf16);
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(parts.size());
    std::size_t off = 0;
    for (const auto& [tp, rp] : parts) {
        (void)rp;
        slices.push_back(cuda::UploadSlice{tp->mapped, tp->file_offset, tp->bytes, raw_base + off,
                                           tp->mapped ? nullptr : tp->data});
        off += tp->bytes;
    }
    uploader_.upload(slices, stream_);
    weights::Dense src{raw_base,    nullptr,     nullptr, nullptr,
                       layout.rows, layout.cols, 0,       layout.format};
    if (layout.format == weights::QuantFormat::q8_0) {
        const std::size_t n_blk = elems / 32u;
        std::byte* qs = raw_base + raw_a;
        kernels::dense::split_q8_0(raw_base, n_blk, qs, qs + elems, stream_);
        src = weights::Dense{qs,          qs + elems,  nullptr, nullptr,
                             layout.rows, layout.cols, 0,       weights::QuantFormat::q8_0};
    }
    kernels::dense::dequant_rows(src, bf16_ptr, stream_);
    const auto out = models::quantize_dense_rows(bf16_ptr, weights::QuantFormat::fp8, layout.rows,
                                                layout.cols, layout.planes.bind(heap_), stream_);
    if (temp_raw || temp_bf16) cuda::sync_setup(stream_);
    return out;
}

weights::Dense Loader::load_dense(std::string_view name, int rows, int cols,
                                  const DenseLoadConfig& cfg) {
    auto stamp_act = [&](weights::Dense w) noexcept -> weights::Dense {
        if (w.format != weights::QuantFormat::nvfp4) return w;
        if (cfg.force_a16) {
            w.act.decode = weights::ActMode::a16;
            w.act.prefill = weights::ActMode::a16;
        } else if (cfg.decode_a16) {
            w.act.decode = weights::ActMode::a16;
        }
        return w;
    };
    if (has_lora(name)) {
        return stamp_act(load_dense_lora(name, rows, cols, cfg.force_fmt, cfg.allow_fp8_repack));
    }
    if (!is_gguf_) {
        const std::string_view stem = lora::strip_weight_suffix(name);
        if (const auto nv = weights::probe_nvfp4_dense(bundle_, stem); nv.has_value()) {
            return stamp_act(load_nvfp4_dense(*nv, rows, cols, cfg.repack_nvfp4_to_fp8,
                                              cfg.allow_nvfp4_swizzle));
        }
        if (cfg.allow_exl3 && !bundle_.contains(name) && weights::has_exl3_module(bundle_, stem)) {
            if (cfg.allow_exl3_transcode && exl3_dense_mode_ == weights::Exl3DenseMode::q8_0) {
                const StackedPart single_part{name, rows};
                if (auto transcoded = try_load_stacked_exl3_q8({&single_part, 1u}, cols);
                    transcoded.data != nullptr) {
                    return stamp_act(transcoded);
                }
            }
            if (!pending_exl3_transcode_.empty()) flush();
            staging_ever_allocated_ = true;
            return stamp_act(weights::upload_exl3_dense(bundle_, uploader_, heap_, stream_, stem,
                                                        rows, cols, &exl3_stage_));
        }
        if (const auto* t = bundle_.find(name); t && t->storage == weights::Storage::fp8_e4m3) {
            const StackedPart single_part{name, rows};
            auto fp8 = try_load_fp8({&single_part, 1u}, cols, cfg.force_fmt);
            if (fp8.data != nullptr) return stamp_act(fp8);
        }
    }

    const weights::checkpoint::TensorInfo& t = bundle_.require(name);
    if (t.storage == weights::Storage::nvfp4_ggml) {
        return stamp_act(models::upload_gguf_nvfp4_dense(bundle_, t, rows, cols, heap_, uploader_,
                                                        stream_, nvfp4_raw_));
    }
    if (!weights::is_float_storage(t.storage)) {
        return stamp_act(weights::QuantizedProjection::single(
            *this, t, rows, cols,
            {.allow_tiles = cfg.allow_s8tc,
             .allow_fp8 = cfg.allow_fp8_repack && cfg.force_fmt != weights::QuantFormat::bf16,
             .repack_fp8 = dense_fp8_repack_,
             .allow_raw = cfg.allow_raw}));
    }
    const StackedPart single_part{name, rows};
    return stamp_act(load_stacked_float({&single_part, 1u}, cols, cfg.force_fmt));
}

weights::Dense Loader::load_dense_stacked(std::span<const StackedPart> parts, int cols,
                                          const DenseLoadConfig& cfg) {
    if (parts.empty()) return {};
    if (parts.size() == 1u) {
        return load_dense(parts[0].name, parts[0].rows, cols, cfg);
    }
    auto stamp_act = [&](weights::Dense w) noexcept -> weights::Dense {
        if (w.format != weights::QuantFormat::nvfp4) return w;
        if (cfg.force_a16) {
            w.act.decode = weights::ActMode::a16;
            w.act.prefill = weights::ActMode::a16;
        } else if (cfg.decode_a16) {
            w.act.decode = weights::ActMode::a16;
        }
        return w;
    };
    for (const StackedPart& p : parts) {
        if (p.rows <= 0 || has_lora(p.name)) return {};
    }
    if (!is_gguf_) {
        if (auto fp8 = try_load_fp8(parts, cols, cfg.force_fmt); fp8.data != nullptr) {
            return stamp_act(fp8);
        }
        if (cfg.allow_exl3 && cfg.allow_exl3_transcode &&
            exl3_dense_mode_ == weights::Exl3DenseMode::q8_0) {
            if (auto exl3_q8 = try_load_stacked_exl3_q8(parts, cols); exl3_q8.data != nullptr) {
                return stamp_act(exl3_q8);
            }
        }
    }
    if (can_stack_float(parts)) {
        return stamp_act(load_stacked_float(parts, cols, cfg.force_fmt));
    }

    std::vector<weights::QuantizedProjection::Part> qparts;
    qparts.reserve(parts.size());
    bool all_gguf_nvfp4 = true;
    int total_rows = 0;
    for (const StackedPart& p : parts) {
        const weights::checkpoint::TensorInfo* ti = bundle_.find(p.name);
        if (ti == nullptr) return {};
        if (ti->storage != weights::Storage::nvfp4_ggml) all_gguf_nvfp4 = false;
        total_rows = weights::add_matrix_rows(total_rows, p.rows);
        qparts.emplace_back(ti, p.rows);
    }
    if (all_gguf_nvfp4) {
        std::vector<models::TensorUploadPart> up_parts;
        up_parts.reserve(parts.size());
        for (const auto& [tp, rp] : qparts) up_parts.push_back(models::TensorUploadPart{tp, rp});
        return stamp_act(models::upload_gguf_nvfp4_dense_parts(
            bundle_, up_parts, total_rows, cols, heap_, uploader_, stream_, nvfp4_raw_));
    }

    const auto layout = weights::QuantizedProjection::pick(
        qparts, cols,
        {.allow_tiles = cfg.allow_s8tc,
         .allow_fp8 = cfg.allow_fp8_repack && cfg.force_fmt != weights::QuantFormat::bf16,
         .repack_fp8 = dense_fp8_repack_,
         .allow_raw = cfg.allow_raw});
    if (!layout) return {};
    return stamp_act(layout->upload(*this, qparts));
}

weights::Expert Loader::load_moe_experts(const MoeLoadSpec& spec) {
    weights::Expert ex{};
    ex.gate_up = weights::GateUpLayout::split;
    const bool on_host = spec.moe_pinned != nullptr;

    auto alloc_host = [&](std::size_t bytes, std::string_view tag) -> cuda::PinnedHost& {
        std::string err;
        auto pinned = cuda::try_pin(bytes, os::host_pin_headroom_bytes(), &err);
        void* dev = pinned ? pinned->device_ptr(&err) : nullptr;
        if (!pinned || dev == nullptr) {
            char hdr[256];
            std::snprintf(hdr, sizeof(hdr),
                          "models::Loader: insufficient pinned host RAM for MoE offload "
                          "(layer %d, tensor '%.*s', requested %.1f MiB): ",
                          spec.layer, static_cast<int>(tag.size()), tag.data(),
                          static_cast<double>(bytes) / k_mib_bytes);
            SEPPIA_CHECK(false, std::string(hdr) + (err.empty() ? "unknown error" : err));
        }
        spec.moe_pinned->push_back(std::move(*pinned));
        return spec.moe_pinned->back();
    };

    auto alloc_plane = [&](std::size_t bytes, std::string_view tag, const void*& dev_out,
                           const void** host_out = nullptr) -> std::byte* {
        if (on_host) {
            cuda::PinnedHost& m = alloc_host(bytes, tag);
            dev_out = m.device_ptr();
            if (host_out != nullptr) *host_out = m.data();
            return m.data();
        }
        auto* d = static_cast<std::byte*>(heap_.alloc(bytes, weights::k_align_bytes));
        dev_out = d;
        if (host_out != nullptr) *host_out = nullptr;
        return d;
    };

    auto queue_dst = [&](const weights::checkpoint::TensorInfo& ti, std::byte* dst, std::size_t off = 0,
                         std::size_t len = 0) {
        if (on_host) queue_host_slice(ti, dst, off, len);
        else queue_slice(ti, dst, off, len);
    };

    auto upload_expert_factors = [&](std::span<const float> factors,
                                     std::string_view tag) -> const float* {
        if (on_host) {
            const std::size_t bytes = factors.size() * sizeof(float);
            cuda::PinnedHost& m = alloc_host(bytes, tag);
            std::memcpy(m.data(), factors.data(), bytes);
            return reinterpret_cast<const float*>(m.device_ptr());
        }
        return upload_f32(factors);
    };

    auto load_single_3d = [&](const weights::checkpoint::TensorInfo& t, int rows_per_exp, int cols,
                              bool is_gate_up, const void*& out_w, const void*& out_sc,
                              const float*& out_fac, weights::QuantFormat& out_fmt,
                              const void** host_ptr) {
        if (t.storage == weights::Storage::nvfp4_ggml) {
            const void* raw_ptr = models::read_cold_tensor(t, nvfp4_raw_, uploader_);
            std::vector<std::uint8_t> codes(static_cast<std::size_t>(spec.num_experts) *
                                            static_cast<std::size_t>(rows_per_exp) *
                                            static_cast<std::size_t>(cols / 2));
            std::vector<std::uint8_t> scales(static_cast<std::size_t>(spec.num_experts) *
                                             static_cast<std::size_t>(rows_per_exp) *
                                             static_cast<std::size_t>(cols / 16));
            if (is_gate_up) {
                weights::reorder_nvfp4_gate_up_experts(raw_ptr, spec.num_experts, rows_per_exp / 2,
                                                     cols, codes.data(), scales.data());
                ex.gate_up = weights::GateUpLayout::interleaved;
            } else {
                weights::reorder_nvfp4_down_experts(raw_ptr, spec.num_experts, rows_per_exp, cols,
                                                  codes.data(), scales.data());
            }
            if (on_host) {
                cuda::PinnedHost& mc = alloc_host(codes.size(), t.name + ".codes");
                std::memcpy(mc.data(), codes.data(), codes.size());
                cuda::PinnedHost& ms = alloc_host(scales.size(), t.name + ".scales");
                std::memcpy(ms.data(), scales.data(), scales.size());
                out_w = mc.device_ptr();
                out_sc = ms.device_ptr();
                if (host_ptr != nullptr) *host_ptr = mc.data();
            } else {
                models::upload_pair(codes.data(), codes.size(), scales.data(), scales.size(), heap_,
                                   uploader_, stream_, out_w, out_sc);
            }
            const std::vector<float> factors =
                weights::read_gguf_nvfp4_expert_scales(bundle_, t.name, spec.num_experts);
            out_fac = upload_expert_factors(factors, t.name + ".factors");
            out_fmt = weights::QuantFormat::nvfp4;
            return;
        }
        if (t.storage == weights::Storage::fp8_e4m3) {
            const weights::checkpoint::TensorInfo& sc = bundle_.require(t.name + "_scale_inv");
            std::byte* w_dst = alloc_plane(t.bytes, t.name, out_w, host_ptr);
            queue_dst(t, w_dst);
            if (sc.storage == weights::Storage::f32) {
                std::byte* s_dst = alloc_plane(sc.bytes, sc.name, out_sc);
                queue_dst(sc, s_dst);
            } else {
                const std::vector<float> vals = bundle_.read_f32(sc.name);
                const std::size_t sb = vals.size() * sizeof(float);
                std::byte* s_dst = alloc_plane(sb, sc.name, out_sc);
                if (on_host) {
                    std::memcpy(s_dst, vals.data(), sb);
                } else {
                    const cuda::UploadSlice sl{nullptr, 0, sb, s_dst,
                                               reinterpret_cast<const std::byte*>(vals.data())};
                    uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                }
            }
            out_fmt = weights::QuantFormat::fp8_block;
            return;
        }
        if (weights::is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
            const std::vector<float> vals = bundle_.read_f32(t.name);
            if (on_host) {
                cuda::PinnedHost& m = alloc_host(vals.size() * sizeof(std::uint16_t), t.name);
                auto* bf = reinterpret_cast<std::uint16_t*>(m.data());
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
                out_w = m.device_ptr();
                if (host_ptr != nullptr) *host_ptr = m.data();
            } else {
                out_w = upload_bf16_from_f32(vals);
            }
            out_fmt = weights::QuantFormat::bf16;
            return;
        }
        const auto fmt = weights::storage_to_quant_format(t.storage);
        SEPPIA_CHECK(fmt.has_value(), "models::Loader: unsupported expert format for " + t.name);
        std::byte* dst = alloc_plane(t.bytes, t.name, out_w, host_ptr);
        queue_dst(t, dst);
        out_fmt = *fmt;
    };

    if (!is_gguf_) {
        const std::string pfx =
            spec.hf_layer_prefix.empty()
                ? (hf_prefix_ + "layers." + std::to_string(spec.layer) + ".mlp.experts.")
                : (std::string(spec.hf_layer_prefix) + "mlp.experts.");
        if (spec.allow_exl3 && weights::has_exl3_module(bundle_, pfx + "0.gate_proj")) {
            if (!pending_exl3_transcode_.empty()) flush();
            staging_ever_allocated_ = true;
            weights::Exl3ExpertSlabRequest req{
                .prefix = pfx,
                .gate_name = "gate_proj",
                .up_name = "up_proj",
                .down_name = "down_proj",
                .num_experts = spec.num_experts,
                .inter = spec.inter,
                .hidden = spec.hidden,
                .host_pinned = spec.moe_pinned,
            };
            return weights::upload_exl3_expert_slab(bundle_, uploader_, heap_, stream_, req,
                                                    &exl3_stage_);
        }
        if (bundle_.contains(pfx + "0.gate_proj.weight") &&
            bundle_.contains(pfx + "0.gate_proj.weight_scale_inv")) {
            const Fp8BlockPlanes planes =
                measure_fp8_block_planes(spec.num_experts, spec.inter, spec.hidden);
            SEPPIA_CHECK(planes.w13_total_bytes > 0,
                         "models::Loader: fp8_block experts require inter and hidden % 128 == 0");
            std::byte* w13_dst =
                alloc_plane(planes.w13_total_bytes, pfx + "w13", ex.w13, spec.out_w13_host);
            std::byte* w13_sc_dst =
                alloc_plane(planes.w13_scale_total_bytes, pfx + "w13_scale", ex.w13_scale);
            std::byte* w2_dst =
                alloc_plane(planes.w2_total_bytes, pfx + "w2", ex.w2, spec.out_w2_host);
            std::byte* w2_sc_dst =
                alloc_plane(planes.w2_scale_total_bytes, pfx + "w2_scale", ex.w2_scale);
            const std::size_t gate_sc_elems = planes.gate_sc_bytes / sizeof(float);
            const std::size_t down_sc_elems = planes.down_sc_bytes / sizeof(float);
            const auto e_cnt = static_cast<std::size_t>(spec.num_experts);
            bool all_sc_f32 = true;
            std::vector<const weights::checkpoint::TensorInfo*> sg_list(e_cnt);
            std::vector<const weights::checkpoint::TensorInfo*> su_list(e_cnt);
            std::vector<const weights::checkpoint::TensorInfo*> sd_list(e_cnt);
            for (int e = 0; e < spec.num_experts; ++e) {
                const std::string ep = pfx + std::to_string(e) + ".";
                const auto& tg = bundle_.require(ep + "gate_proj.weight");
                const auto& sg = bundle_.require(ep + "gate_proj.weight_scale_inv");
                const auto& tu = bundle_.require(ep + "up_proj.weight");
                const auto& su = bundle_.require(ep + "up_proj.weight_scale_inv");
                const auto& td = bundle_.require(ep + "down_proj.weight");
                const auto& sd = bundle_.require(ep + "down_proj.weight_scale_inv");
                if (sg.storage != weights::Storage::f32 || su.storage != weights::Storage::f32 ||
                    sd.storage != weights::Storage::f32) {
                    all_sc_f32 = false;
                }
                const auto eu = static_cast<std::size_t>(e);
                sg_list[eu] = &sg;
                su_list[eu] = &su;
                sd_list[eu] = &sd;
                queue_dst(tg, w13_dst + (2u * eu) * planes.gate_w_bytes);
                queue_dst(tu, w13_dst + (2u * eu + 1u) * planes.gate_w_bytes);
                queue_dst(td, w2_dst + eu * planes.down_w_bytes);
            }
            if (all_sc_f32) {
                for (std::size_t eu = 0; eu < e_cnt; ++eu) {
                    queue_dst(*sg_list[eu], w13_sc_dst + (2u * eu) * planes.gate_sc_bytes);
                    queue_dst(*su_list[eu], w13_sc_dst + (2u * eu + 1u) * planes.gate_sc_bytes);
                    queue_dst(*sd_list[eu], w2_sc_dst + eu * planes.down_sc_bytes);
                }
            } else {
                std::vector<float> w13_f32(2u * e_cnt * gate_sc_elems);
                std::vector<float> w2_f32(e_cnt * down_sc_elems);
                float* w13_out = on_host ? reinterpret_cast<float*>(w13_sc_dst) : w13_f32.data();
                float* w2_out = on_host ? reinterpret_cast<float*>(w2_sc_dst) : w2_f32.data();
                for (std::size_t eu = 0; eu < e_cnt; ++eu) {
                    const auto vg = bundle_.read_f32(sg_list[eu]->name);
                    const auto vu = bundle_.read_f32(su_list[eu]->name);
                    const auto vd = bundle_.read_f32(sd_list[eu]->name);
                    std::memcpy(w13_out + (2u * eu) * gate_sc_elems, vg.data(),
                                planes.gate_sc_bytes);
                    std::memcpy(w13_out + (2u * eu + 1u) * gate_sc_elems, vu.data(),
                                planes.gate_sc_bytes);
                    std::memcpy(w2_out + eu * down_sc_elems, vd.data(), planes.down_sc_bytes);
                }
                if (!on_host) {
                    const std::array<cuda::UploadSlice, 2> sc_slices{{
                        {nullptr, 0, planes.w13_scale_total_bytes, w13_sc_dst,
                         reinterpret_cast<const std::byte*>(w13_f32.data())},
                        {nullptr, 0, planes.w2_scale_total_bytes, w2_sc_dst,
                         reinterpret_cast<const std::byte*>(w2_f32.data())},
                    }};
                    uploader_.upload(sc_slices, stream_);
                }
            }
            ex.w13_format = weights::QuantFormat::fp8_block;
            ex.w2_format = weights::QuantFormat::fp8_block;
            ex.gate_up = weights::GateUpLayout::split;
            return ex;
        }
        const bool is_modelopt = weights::has_modelopt_nvfp4_experts(bundle_, pfx);
        const bool is_ct = !is_modelopt &&
                           weights::probe_ct_nvfp4(bundle_, pfx + "0.gate_proj").has_value() &&
                           weights::probe_ct_nvfp4(bundle_, pfx + "0.up_proj").has_value() &&
                           weights::probe_ct_nvfp4(bundle_, pfx + "0.down_proj").has_value();
        if (is_modelopt || is_ct) {
            const weights::Nvfp4ExpertPlanes planes =
                weights::nvfp4_expert_planes(spec.num_experts, spec.inter, spec.hidden);
            SEPPIA_CHECK(planes.w13_total_bytes > 0,
                         "models::Loader: nvfp4 experts require inter and hidden % 16 == 0");
            std::byte* w13_dst =
                alloc_plane(planes.w13_total_bytes, pfx + "w13", ex.w13, spec.out_w13_host);
            std::byte* w13_sc_dst =
                alloc_plane(planes.w13_scale_total_bytes, pfx + "w13_scale", ex.w13_scale);
            std::byte* w2_dst =
                alloc_plane(planes.w2_total_bytes, pfx + "w2", ex.w2, spec.out_w2_host);
            std::byte* w2_sc_dst =
                alloc_plane(planes.w2_scale_total_bytes, pfx + "w2_scale", ex.w2_scale);
            const auto e_cnt = static_cast<std::size_t>(spec.num_experts);
            std::vector<const weights::checkpoint::TensorInfo*> tg_list(e_cnt);
            std::vector<const weights::checkpoint::TensorInfo*> sg_list(e_cnt);
            std::vector<const weights::checkpoint::TensorInfo*> tu_list(e_cnt);
            std::vector<const weights::checkpoint::TensorInfo*> su_list(e_cnt);
            std::vector<const weights::checkpoint::TensorInfo*> s2_list(e_cnt * 3u);
            const char* w_sfx = is_ct ? ".weight_packed" : ".weight";
            const char* s2_sfx = is_ct ? ".weight_global_scale" : ".weight_scale_2";
            for (int e = 0; e < spec.num_experts; ++e) {
                const std::string ep = pfx + std::to_string(e) + ".";
                const auto eu = static_cast<std::size_t>(e);
                tg_list[eu] = &bundle_.require(ep + "gate_proj" + w_sfx);
                sg_list[eu] = &bundle_.require(ep + "gate_proj.weight_scale");
                tu_list[eu] = &bundle_.require(ep + "up_proj" + w_sfx);
                su_list[eu] = &bundle_.require(ep + "up_proj.weight_scale");
                const auto& td = bundle_.require(ep + "down_proj" + w_sfx);
                const auto& sd = bundle_.require(ep + "down_proj.weight_scale");
                s2_list[eu] = &bundle_.require(ep + "gate_proj" + s2_sfx);
                s2_list[e_cnt + eu] = &bundle_.require(ep + "up_proj" + s2_sfx);
                s2_list[2u * e_cnt + eu] = &bundle_.require(ep + "down_proj" + s2_sfx);
                queue_dst(td, w2_dst + eu * planes.down_w_bytes);
                queue_dst(sd, w2_sc_dst + eu * planes.down_sc_bytes);
            }
            std::vector<float> s2_vals(e_cnt * 3u, 0.0f);
            for (std::size_t i = 0; i < s2_list.size(); ++i) {
                const auto v = bundle_.read_f32(s2_list[i]->name);
                SEPPIA_CHECK(v.size() == 1u && std::isfinite(v[0]),
                             "models::Loader: invalid nvfp4 global scale");
                s2_vals[i] = is_ct ? (1.0f / v[0]) : v[0];
            }
            const std::span<const float> gate_s2(s2_vals.data(), e_cnt);
            const std::span<const float> up_s2(s2_vals.data() + e_cnt, e_cnt);
            const std::span<const float> down_s2(s2_vals.data() + 2u * e_cnt, e_cnt);
            std::vector<float> w13_factors(e_cnt, 0.0f);
            const std::size_t per_exp_b = 2u * (planes.gate_w_bytes + planes.gate_sc_bytes);
            const int chunk_experts = std::max(
                1, std::min(spec.num_experts,
                            static_cast<int>(k_nvfp4_chunk_bytes /
                                             std::max<std::size_t>(per_exp_b, 1u))));
            std::vector<cuda::HostReadSlice> gu_reads;
            gu_reads.reserve(static_cast<std::size_t>(chunk_experts) * 4u);
            for (int e0 = 0; e0 < spec.num_experts; e0 += chunk_experts) {
                const int chunk_count = std::min(chunk_experts, spec.num_experts - e0);
                const auto cc = static_cast<std::size_t>(chunk_count);
                const std::size_t gw_chunk = cc * planes.gate_w_bytes;
                const std::size_t gs_chunk = cc * planes.gate_sc_bytes;
                nvfp4_raw_.resize(2u * (gw_chunk + gs_chunk));
                std::byte* g_raw = nvfp4_raw_.data();
                std::byte* gs_raw = g_raw + gw_chunk;
                std::byte* u_raw = gs_raw + gs_chunk;
                std::byte* us_raw = u_raw + gw_chunk;
                gu_reads.clear();
                auto push_read = [&](const weights::checkpoint::TensorInfo& ti, std::byte* dst) {
                    gu_reads.push_back(cuda::HostReadSlice{ti.mapped, ti.file_offset, ti.bytes, dst,
                                                           ti.mapped ? nullptr : ti.data});
                };
                for (int k = 0; k < chunk_count; ++k) {
                    const auto ei = static_cast<std::size_t>(e0 + k);
                    const auto ku = static_cast<std::size_t>(k);
                    push_read(*tg_list[ei], g_raw + ku * planes.gate_w_bytes);
                    push_read(*sg_list[ei], gs_raw + ku * planes.gate_sc_bytes);
                    push_read(*tu_list[ei], u_raw + ku * planes.gate_w_bytes);
                    push_read(*su_list[ei], us_raw + ku * planes.gate_sc_bytes);
                }
                uploader_.read_host_batch(gu_reads);
                const auto e0_u = static_cast<std::size_t>(e0);
                const std::size_t out_w_off = e0_u * 2u * planes.gate_w_bytes;
                const std::size_t out_s_off = e0_u * 2u * planes.gate_sc_bytes;
                std::uint8_t* pack_codes = nullptr;
                std::uint8_t* pack_scales = nullptr;
                if (on_host) {
                    pack_codes = reinterpret_cast<std::uint8_t*>(w13_dst + out_w_off);
                    pack_scales = reinterpret_cast<std::uint8_t*>(w13_sc_dst + out_s_off);
                } else {
                    nvfp4_codes_.resize(2u * gw_chunk);
                    nvfp4_scales_.resize(2u * gs_chunk);
                    pack_codes = nvfp4_codes_.data();
                    pack_scales = nvfp4_scales_.data();
                }
                weights::pack_modelopt_nvfp4_gate_up_batch(
                    reinterpret_cast<const std::uint8_t*>(g_raw),
                    reinterpret_cast<const std::uint8_t*>(gs_raw), gate_s2.subspan(e0_u, cc),
                    reinterpret_cast<const std::uint8_t*>(u_raw),
                    reinterpret_cast<const std::uint8_t*>(us_raw), up_s2.subspan(e0_u, cc),
                    chunk_count, spec.inter, spec.hidden, pack_codes, pack_scales,
                    std::span<float>(w13_factors.data() + e0_u, cc));
                if (!on_host) {
                    const std::array<cuda::UploadSlice, 2> up_slices{{
                        {nullptr, 0, 2u * gw_chunk, w13_dst + out_w_off,
                         reinterpret_cast<const std::byte*>(pack_codes)},
                        {nullptr, 0, 2u * gs_chunk, w13_sc_dst + out_s_off,
                         reinterpret_cast<const std::byte*>(pack_scales)},
                    }};
                    uploader_.upload(up_slices, stream_);
                }
            }
            ex.w13_factor = upload_expert_factors(w13_factors, pfx + "w13_factor");
            ex.w2_factor = upload_expert_factors(down_s2, pfx + "w2_factor");
            ex.w13_format = weights::QuantFormat::nvfp4;
            ex.w2_format = weights::QuantFormat::nvfp4;
            ex.gate_up = weights::GateUpLayout::interleaved;
            return ex;
        }
        if (bundle_.contains(pfx + "0.gate_proj.weight")) {
            const std::size_t gate_b = static_cast<std::size_t>(spec.inter) *
                                       static_cast<std::size_t>(spec.hidden) *
                                       sizeof(std::uint16_t);
            const auto e_cnt = static_cast<std::size_t>(spec.num_experts);
            std::byte* w13_dst =
                alloc_plane(e_cnt * 2u * gate_b, pfx + "w13", ex.w13, spec.out_w13_host);
            std::byte* w2_dst = alloc_plane(e_cnt * gate_b, pfx + "w2", ex.w2, spec.out_w2_host);
            for (int e = 0; e < spec.num_experts; ++e) {
                const std::string ep = pfx + std::to_string(e) + ".";
                const auto eu = static_cast<std::size_t>(e);
                queue_dst(bundle_.require(ep + "gate_proj.weight"), w13_dst + (2u * eu) * gate_b);
                queue_dst(bundle_.require(ep + "up_proj.weight"),
                          w13_dst + (2u * eu + 1u) * gate_b);
                queue_dst(bundle_.require(ep + "down_proj.weight"), w2_dst + eu * gate_b);
            }
            ex.w13_format = weights::QuantFormat::bf16;
            ex.w2_format = weights::QuantFormat::bf16;
            ex.gate_up = weights::GateUpLayout::split;
            return ex;
        }
        const weights::checkpoint::TensorInfo& w13 = bundle_.require(pfx + "gate_up_proj");
        const weights::checkpoint::TensorInfo& w2 = bundle_.require(pfx + "down_proj");
        load_single_3d(w13, 2 * spec.inter, spec.hidden, true, ex.w13, ex.w13_scale, ex.w13_factor,
                       ex.w13_format, spec.out_w13_host);
        load_single_3d(w2, spec.hidden, spec.inter, false, ex.w2, ex.w2_scale, ex.w2_factor,
                       ex.w2_format, spec.out_w2_host);
        return ex;
    }

    const std::string pfx = "blk." + std::to_string(spec.layer) + ".";
    if (const weights::checkpoint::TensorInfo* merged = bundle_.find(pfx + "ffn_gate_up_exps.weight");
        merged != nullptr) {
        load_single_3d(*merged, 2 * spec.inter, spec.hidden, true, ex.w13, ex.w13_scale,
                       ex.w13_factor, ex.w13_format, spec.out_w13_host);
    } else {
        const weights::checkpoint::TensorInfo& wg = bundle_.require(pfx + "ffn_gate_exps.weight");
        const weights::checkpoint::TensorInfo& wu = bundle_.require(pfx + "ffn_up_exps.weight");
        if (wg.storage == weights::Storage::nvfp4_ggml &&
            wu.storage == weights::Storage::nvfp4_ggml) {
            const models::GgufNvfp4SeparateGateUpOut res =
                models::upload_gguf_nvfp4_separate_gate_up_experts(
                    bundle_, wg, wu, spec.num_experts, spec.inter, spec.hidden, heap_,
                    spec.moe_pinned, uploader_, stream_, spec.out_w13_host);
            ex.w13 = res.w13;
            ex.w13_scale = res.w13_scale;
            ex.w13_factor =
                upload_expert_factors(res.factors, wg.name + "+" + wu.name + ".factors");
            ex.w13_format = weights::QuantFormat::nvfp4;
            ex.gate_up = weights::GateUpLayout::interleaved;
        } else {
            const auto fmt_opt = weights::storage_to_quant_format(wg.storage);
            if (wg.storage == wu.storage && wg.bytes == wu.bytes && fmt_opt.has_value() &&
                (wg.bytes % static_cast<std::size_t>(spec.num_experts)) == 0) {
                const std::size_t exp_bytes = wg.bytes / static_cast<std::size_t>(spec.num_experts);
                std::byte* dst = alloc_plane(wg.bytes + wu.bytes, wg.name + "+" + wu.name, ex.w13,
                                             spec.out_w13_host);
                for (int e = 0; e < spec.num_experts; ++e) {
                    const std::size_t src_off = static_cast<std::size_t>(e) * exp_bytes;
                    const std::size_t dst_off = static_cast<std::size_t>(e) * 2u * exp_bytes;
                    queue_dst(wg, dst + dst_off, src_off, exp_bytes);
                    queue_dst(wu, dst + dst_off + exp_bytes, src_off, exp_bytes);
                }
                ex.w13_format = *fmt_opt;
            } else {
                const auto wg_shape = weights::effective_tensor_shape(wg, 3);
                const auto wu_shape = weights::effective_tensor_shape(wu, 3);
                SEPPIA_CHECK(wg_shape.size() == 3u && wu_shape.size() == 3u &&
                                 wg_shape[0] == wu_shape[0] && wg_shape[1] == wu_shape[1] &&
                                 wg_shape[2] == wu_shape[2] && wg_shape[0] == spec.hidden &&
                                 wg_shape[1] == spec.inter && wg_shape[2] == spec.num_experts,
                             "models::Loader: mismatched separate gate/up GGUF expert shapes");
                SEPPIA_CHECK(spec.hidden > 0 && spec.inter > 0 && spec.num_experts > 0 &&
                                 (spec.hidden % 32) == 0,
                             "models::Loader: invalid separate gate/up GGUF expert dimensions");
                const weights::QuantFormat target_fmt =
                    mixed_gate_up_format(wg.storage, wu.storage);
                const std::size_t dst_half_bytes =
                    mixed_half_bytes(target_fmt, spec.inter, spec.hidden);
                const std::size_t dst_total_bytes =
                    static_cast<std::size_t>(spec.num_experts) * 2u * dst_half_bytes;
                std::byte* dst =
                    alloc_plane(dst_total_bytes, wg.name + "+" + wu.name, ex.w13, spec.out_w13_host);
                load_mixed_separate_gate_up(wg, wu, spec.num_experts, spec.inter, spec.hidden, dst,
                                            on_host, target_fmt, dst_half_bytes);
                ex.w13_format = target_fmt;
            }
        }
    }
    const weights::checkpoint::TensorInfo& w2 = bundle_.require(pfx + "ffn_down_exps.weight");
    load_single_3d(w2, spec.hidden, spec.inter, false, ex.w2, ex.w2_scale, ex.w2_factor,
                   ex.w2_format, spec.out_w2_host);
    return ex;
}

kernels::moe::ExpertLora Loader::load_experts_lora(int layer_idx, int moe_inter, int hidden) {
    kernels::moe::ExpertLora out{};
    if (lora_stack_ == nullptr) return out;
    const std::string gp = "blk." + std::to_string(layer_idx) + ".";
    auto alloc_dev = [&](std::size_t bytes) -> void* {
        return heap_.alloc(bytes, weights::k_align_bytes);
    };
    auto on_applied = [&](std::string_view key, std::size_t bytes) {
        lora_applied_.insert(std::string(lora::strip_prefixes(key)));
        ++lora_tensors_;
        lora_bytes_ += bytes;
    };
    models::load_expert_lora_proj(*lora_stack_, gp + "ffn_gate_exps.weight", moe_inter, out.w1,
                                 out.n_w1, alloc_dev, stream_, &uploader_, on_applied,
                                 "models::Loader");
    models::load_expert_lora_proj(*lora_stack_, gp + "ffn_up_exps.weight", moe_inter, out.w3,
                                 out.n_w3, alloc_dev, stream_, &uploader_, on_applied,
                                 "models::Loader");
    models::load_expert_lora_proj(*lora_stack_, gp + "ffn_down_exps.weight", hidden, out.w2,
                                 out.n_w2, alloc_dev, stream_, &uploader_, on_applied,
                                 "models::Loader");
    return out;
}

}  // namespace seppia::models
