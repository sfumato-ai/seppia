#include "models/common/stage.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "kernels/dense/dense.h"
#include "models/common/nvfp4_reorder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace seppia::model {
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
            const checkpoint::TensorInfo& ti = *part.info;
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
    SEPPIA_CHECK(dst_off == stream_len, "model::stage: slice cursor underflow");
}

const void* read_tensor_range(const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& ti,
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

weights::Dense quantize_dense_rows(const void* bf16, weights::DenseFormat format, int rows,
                                   int cols, DensePlanes::Buffers dst, Stream stream) {
    SEPPIA_CHECK(dst.scales != nullptr, "missing dense quantization scales");
    if (format == weights::DenseFormat::mxfp8) {
        kernels::dense::quantize_mxfp8_rows(bf16, rows, rows, cols, static_cast<uint8_t*>(dst.data),
                                            static_cast<uint8_t*>(dst.scales),
                                            static_cast<uint8_t*>(dst.swizzled), stream);
    } else if (format == weights::DenseFormat::int8) {
        kernels::dense::quantize_int8_rows(bf16, rows, cols, dst.data,
                                           static_cast<float*>(dst.scales), stream);
    } else {
        SEPPIA_CHECK(format == weights::DenseFormat::fp8, "unsupported dense quantization");
        kernels::dense::quantize_fp8_rows(bf16, rows, cols, dst.data,
                                          static_cast<float*>(dst.scales), stream);
    }
    weights::Dense out{dst.data, dst.scales, nullptr, nullptr, rows, cols, 0, format};
    out.swizzled_scales = dst.swizzled;
    return out;
}

void upload_repack_s8tc_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                                weights::DenseFormat fmt, void* dst_s8tc, cuda::Uploader& uploader,
                                Stream stream, std::size_t max_stage_bytes) {
    SEPPIA_CHECK(dst_s8tc != nullptr, "model::upload_repack_s8tc_chunked: null dst_s8tc");
    SEPPIA_CHECK(total_rows > 0 && cols > 0, "model::upload_repack_s8tc_chunked: invalid shape");
    SEPPIA_CHECK(kernels::dense::s8tc_matrix_bytes(fmt, total_rows, cols) > 0,
                 "model::upload_repack_s8tc_chunked: unsupported format or alignment");

    const weights::FormatSpec spec = weights::dense_spec(fmt);
    SEPPIA_CHECK(spec.qk > 0 && spec.block_bytes > 0 && (cols % spec.qk) == 0,
                 "model::upload_repack_s8tc_chunked: invalid format spec");
    const std::size_t row_bytes =
        static_cast<std::size_t>(cols / spec.qk) * static_cast<std::size_t>(spec.block_bytes);
    validate_upload_parts(parts, total_rows, row_bytes, "model::upload_repack_s8tc_chunked");

    const std::size_t min_stage_bytes = row_bytes * 16u;
    SEPPIA_CHECK(max_stage_bytes >= min_stage_bytes,
                 "model::upload_repack_s8tc_chunked: max_stage_bytes smaller than 16 rows");
    const std::size_t cap_rows = (max_stage_bytes / row_bytes) & ~std::size_t{15};
    const int step_rows = static_cast<int>(
        std::min<std::size_t>(cap_rows, static_cast<std::size_t>(std::numeric_limits<int>::max() & ~15)));
    const std::size_t stage_rows = std::min<std::size_t>(static_cast<std::size_t>(total_rows), cap_rows);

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
                 "model::upload_split_q8_0_chunked: null destination pointer");
    SEPPIA_CHECK(total_rows > 0 && cols > 0 && (cols % 32) == 0,
                 "model::upload_split_q8_0_chunked: invalid dimensions");

    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / 32);
    const std::size_t row_bytes = blocks_per_row * 34u;
    validate_upload_parts(parts, total_rows, row_bytes, "model::upload_split_q8_0_chunked");

    SEPPIA_CHECK(max_stage_bytes >= row_bytes,
                 "model::upload_split_q8_0_chunked: max_stage_bytes smaller than one row");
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
    const checkpoint::Bundle& bundle, std::span<const TensorUploadPart> parts, int total_rows,
    int cols, const std::function<void*(std::size_t)>& alloc_dev, cuda::Uploader& uploader,
    Stream stream, std::vector<std::byte>& raw_scratch) {
    SEPPIA_CHECK(!parts.empty(), "model::upload_gguf_nvfp4_dense_parts: empty parts");
    SEPPIA_CHECK(alloc_dev != nullptr, "model::upload_gguf_nvfp4_dense_parts: null allocator");
    SEPPIA_CHECK(total_rows > 0 && cols > 0 && (cols % k_nvfp4_ggml_block_elems) == 0,
                 "model::upload_gguf_nvfp4_dense_parts: cols must be positive multiple of 64");

    const std::size_t src_row_bytes =
        static_cast<std::size_t>(cols / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t code_row_bytes = static_cast<std::size_t>(cols / 2);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(cols / k_nvfp4_subblock_elems);

    SEPPIA_CHECK(parts[0].info != nullptr, "model::upload_gguf_nvfp4_dense_parts: null part");
    const float global_scale = read_gguf_nvfp4_dense_scale(bundle, parts[0].info->name);

    int copy_rows_total = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const checkpoint::TensorInfo* ti = parts[i].info;
        SEPPIA_CHECK(ti != nullptr && ti->storage == weights::Storage::nvfp4_ggml,
                     "model::upload_gguf_nvfp4_dense_parts: expected nvfp4_ggml storage");
        SEPPIA_CHECK(parts[i].rows > 0, "model::upload_gguf_nvfp4_dense_parts: invalid part rows");
        const std::size_t min_bytes = static_cast<std::size_t>(parts[i].rows) * src_row_bytes;
        SEPPIA_CHECK(ti->bytes >= min_bytes && (ti->bytes % src_row_bytes) == 0,
                     "model::upload_gguf_nvfp4_dense_parts: byte size mismatch for " + ti->name);
        if (parts.size() > 1u) {
            SEPPIA_CHECK(ti->bytes == min_bytes,
                         "model::upload_gguf_nvfp4_dense_parts: exact byte size required for " +
                             ti->name);
        }
        if (i > 0u) {
            const float part_scale = read_gguf_nvfp4_dense_scale(bundle, ti->name);
            SEPPIA_CHECK(part_scale == global_scale,
                         "model::upload_gguf_nvfp4_dense_parts: mismatched .scale across fused "
                         "parts (" +
                             ti->name + ")");
        }
        copy_rows_total = add_matrix_rows(copy_rows_total, parts[i].rows);
    }
    SEPPIA_CHECK(copy_rows_total <= total_rows,
                 "model::upload_gguf_nvfp4_dense_parts: part rows exceed total_rows");

    const DensePlanes planes = nvfp4_planes(total_rows, cols);
    const auto dst = planes.allocate(alloc_dev);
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

    const std::size_t row_working_bytes = src_row_bytes + code_row_bytes + scale_row_bytes;
    const int chunk_rows = static_cast<int>(
        std::clamp<std::size_t>(k_nvfp4_chunk_bytes / std::max<std::size_t>(1u, row_working_bytes),
                                1u, static_cast<std::size_t>(copy_rows_total)));
    std::vector<uint8_t> codes_buf(static_cast<std::size_t>(chunk_rows) * code_row_bytes);
    std::vector<uint8_t> scales_buf(static_cast<std::size_t>(chunk_rows) * scale_row_bytes);

    int dst_row = 0;
    for (const TensorUploadPart& part : parts) {
        const checkpoint::TensorInfo& ti = *part.info;
        for (int r = 0; r < part.rows; r += chunk_rows) {
            const int cur = std::min(chunk_rows, part.rows - r);
            const std::size_t src_off = static_cast<std::size_t>(r) * src_row_bytes;
            const std::size_t src_len = static_cast<std::size_t>(cur) * src_row_bytes;
            const void* src_ptr =
                read_tensor_range(bundle, ti, src_off, src_len, raw_scratch, uploader);
            reorder_nvfp4_matrix(src_ptr, cur, cols, codes_buf.data(), scales_buf.data());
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
    out.format = weights::DenseFormat::nvfp4;
    out.global_scale = global_scale;
    out.act_scale = 0.0f;
    return out;
}

weights::Dense upload_gguf_nvfp4_dense(const checkpoint::Bundle& bundle,
                                       const checkpoint::TensorInfo& tensor, int rows, int cols,
                                       cuda::Heap& heap, cuda::Uploader& uploader, Stream stream,
                                       std::vector<std::byte>& raw_scratch, int copy_rows) {
    const int eff_copy = copy_rows > 0 ? copy_rows : rows;
    if (copy_rows <= 0) {
        SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_nvfp4_ggml_block_elems) == 0,
                     "model::upload_gguf_nvfp4_dense: invalid shape or cols not multiple of 64");
        const std::size_t expect = static_cast<std::size_t>(rows) *
                                   static_cast<std::size_t>(cols / k_nvfp4_ggml_block_elems) *
                                   sizeof(BlockNvfp4Ggml);
        SEPPIA_CHECK(tensor.bytes == expect,
                     "model::upload_gguf_nvfp4_dense: byte size mismatch for " + tensor.name);
    }
    const TensorUploadPart part{&tensor, eff_copy};
    return upload_gguf_nvfp4_dense_parts(
        bundle, std::span<const TensorUploadPart>(&part, 1), rows, cols,
        [&heap](std::size_t bytes) { return heap.alloc(bytes, 256); }, uploader, stream,
        raw_scratch);
}

void dequant_gguf_nvfp4_rows_to_bf16(const checkpoint::Bundle& bundle,
                                     const checkpoint::TensorInfo& tensor, int first_row, int rows,
                                     int cols, const std::function<void*(std::size_t)>& alloc_stage,
                                     void* dst_bf16, cuda::Uploader& uploader, Stream stream,
                                     std::vector<std::byte>& raw_scratch) {
    SEPPIA_CHECK(tensor.storage == weights::Storage::nvfp4_ggml,
                 "model::dequant_gguf_nvfp4_rows_to_bf16: expected nvfp4_ggml storage");
    SEPPIA_CHECK(alloc_stage != nullptr && dst_bf16 != nullptr,
                 "model::dequant_gguf_nvfp4_rows_to_bf16: null allocator or destination");
    SEPPIA_CHECK(first_row >= 0 && rows > 0 && cols > 0 && (cols % k_nvfp4_ggml_block_elems) == 0,
                 "model::dequant_gguf_nvfp4_rows_to_bf16: invalid shape or cols not multiple of 64");
    const std::size_t src_row_bytes =
        static_cast<std::size_t>(cols / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t src_off = static_cast<std::size_t>(first_row) * src_row_bytes;
    const std::size_t src_len = static_cast<std::size_t>(rows) * src_row_bytes;
    SEPPIA_CHECK(src_off <= tensor.bytes && src_len <= tensor.bytes - src_off,
                 "model::dequant_gguf_nvfp4_rows_to_bf16: row slice exceeds tensor bounds for " +
                     tensor.name);

    const std::size_t code_row_bytes = static_cast<std::size_t>(cols / 2);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(cols / k_nvfp4_subblock_elems);
    const std::size_t row_working_bytes = src_row_bytes + code_row_bytes + scale_row_bytes;
    const int chunk_rows = static_cast<int>(std::clamp<std::size_t>(
        k_nvfp4_chunk_bytes / std::max<std::size_t>(1u, row_working_bytes), 1u,
        static_cast<std::size_t>(rows)));
    const std::size_t chunk_code_bytes = static_cast<std::size_t>(chunk_rows) * code_row_bytes;
    const std::size_t chunk_scale_bytes = static_cast<std::size_t>(chunk_rows) * scale_row_bytes;
    const std::size_t code_aligned = math::align_up(chunk_code_bytes, std::size_t{256});
    auto* stage_base = static_cast<std::byte*>(
        alloc_stage(code_aligned + math::align_up(chunk_scale_bytes, std::size_t{256})));

    const float global_scale = read_gguf_nvfp4_dense_scale(bundle, tensor.name);
    std::vector<uint8_t> codes(chunk_code_bytes);
    std::vector<uint8_t> scales(chunk_scale_bytes);
    auto* dst_bytes = static_cast<std::byte*>(dst_bf16);

    for (int r = 0; r < rows; r += chunk_rows) {
        const int cur = std::min(chunk_rows, rows - r);
        const std::size_t cur_off = src_off + static_cast<std::size_t>(r) * src_row_bytes;
        const std::size_t cur_len = static_cast<std::size_t>(cur) * src_row_bytes;
        const void* src_ptr =
            read_tensor_range(bundle, tensor, cur_off, cur_len, raw_scratch, uploader);
        reorder_nvfp4_matrix(src_ptr, cur, cols, codes.data(), scales.data());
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
        src.format = weights::DenseFormat::nvfp4;
        src.global_scale = global_scale;
        kernels::dense::dequant_rows(
            src,
            dst_bytes + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) *
                            sizeof(uint16_t),
            stream);
        if (r + cur < rows) cuda::sync_setup(stream);
    }
}

GgufNvfp4SeparateGateUpOut upload_gguf_nvfp4_separate_gate_up_experts(
    const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& wg,
    const checkpoint::TensorInfo& wu, int num_experts, int inter, int hidden, bool on_host,
    const std::function<std::byte*(std::size_t, std::string_view, const void*&, const void**)>&
        alloc_plane,
    cuda::Uploader& uploader, Stream stream, const void** out_w13_host) {
    SEPPIA_CHECK(wg.storage == weights::Storage::nvfp4_ggml &&
                     wu.storage == weights::Storage::nvfp4_ggml,
                 "model::upload_gguf_nvfp4_separate_gate_up_experts: expected nvfp4_ggml storage");
    SEPPIA_CHECK(num_experts > 0 && inter > 0 && hidden > 0 &&
                     (hidden % k_nvfp4_ggml_block_elems) == 0,
                 "model::upload_gguf_nvfp4_separate_gate_up_experts: invalid dimensions");
    SEPPIA_CHECK(alloc_plane != nullptr,
                 "model::upload_gguf_nvfp4_separate_gate_up_experts: null plane allocator");

    const std::size_t src_exp_bytes =
        static_cast<std::size_t>(inter) *
        static_cast<std::size_t>(hidden / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t expected_bytes = static_cast<std::size_t>(num_experts) * src_exp_bytes;
    SEPPIA_CHECK(wg.bytes == expected_bytes && wu.bytes == expected_bytes,
                 "model::upload_gguf_nvfp4_separate_gate_up_experts: byte size mismatch for " +
                     wg.name + " / " + wu.name);

    const std::vector<float> gate_factors =
        read_gguf_nvfp4_expert_scales(bundle, wg.name, num_experts);
    const std::vector<float> up_factors =
        read_gguf_nvfp4_expert_scales(bundle, wu.name, num_experts);

    const std::size_t exp_code_bytes = 2u * static_cast<std::size_t>(inter) * (hidden / 2);
    const std::size_t exp_scale_bytes =
        2u * static_cast<std::size_t>(inter) * (hidden / k_nvfp4_subblock_elems);
    const std::size_t total_code_bytes = static_cast<std::size_t>(num_experts) * exp_code_bytes;
    const std::size_t total_scale_bytes = static_cast<std::size_t>(num_experts) * exp_scale_bytes;

    GgufNvfp4SeparateGateUpOut out{};
    out.factors.resize(static_cast<std::size_t>(num_experts), 0.0f);
    std::byte* dst_codes =
        alloc_plane(total_code_bytes, wg.name + "+" + wu.name + ".codes", out.w13, out_w13_host);
    std::byte* dst_scales =
        alloc_plane(total_scale_bytes, wg.name + "+" + wu.name + ".scales", out.w13_scale, nullptr);
    if (on_host) {
        SEPPIA_CHECK(dst_codes != nullptr && dst_scales != nullptr,
                     "model::upload_gguf_nvfp4_separate_gate_up_experts: null host plane");
    } else {
        SEPPIA_CHECK(out.w13 != nullptr && out.w13_scale != nullptr,
                     "model::upload_gguf_nvfp4_separate_gate_up_experts: null device plane");
    }
    auto* dev_codes = static_cast<std::byte*>(const_cast<void*>(out.w13));
    auto* dev_scales = static_cast<std::byte*>(const_cast<void*>(out.w13_scale));

    const std::size_t per_exp_working =
        2u * src_exp_bytes + (on_host ? std::size_t{0} : (exp_code_bytes + exp_scale_bytes));
    const int chunk_experts = static_cast<int>(std::clamp<std::size_t>(
        k_nvfp4_chunk_bytes / std::max<std::size_t>(1u, per_exp_working), 1u,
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

        reorder_nvfp4_separate_gate_up_experts(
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

}  // namespace seppia::model
