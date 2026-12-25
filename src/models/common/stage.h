#pragma once

#include "core/heap.h"
#include "core/uploader.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/perf.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/weight_layout.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::model {

weights::Dense quantize_dense_rows(const void* bf16, weights::DenseFormat format, int rows,
                                   int cols, DensePlanes::Buffers dst, Stream stream);

template <class Owner, class Copy>
void upload_host_embedding(Owner& out, const checkpoint::Bundle& bundle, std::string_view name,
                           int rows, int cols, Copy&& copy) {
    const auto& src = bundle.require(name);
    const auto layout = host_embedding_layout(src, rows, cols);
    SEPPIA_CHECK(layout, "unsupported host embedding storage for " + src.name);
    const auto bytes = layout->bytes;
    const auto headroom = os::host_pin_headroom_bytes();
    void* host = nullptr;
    void* device = nullptr;
    if (auto mapped = cuda::try_map(bytes, headroom)) {
        out.embed_mapped = std::move(*mapped);
        host = out.embed_mapped.data();
        device = out.embed_mapped.device_ptr();
    } else {
        std::string error;
        auto pinned = cuda::try_pin(bytes, headroom, &error);
        if (pinned) {
            out.embed_pinned = std::move(*pinned);
            host = out.embed_pinned.data();
            device = out.embed_pinned.device_ptr(&error);
            if (!device && layout->format != weights::DenseFormat::bf16) {
                const std::string msg =
                    "quantized host embedding requires a device mapping: " + error;
                throw admission::Exhausted({admission::ResourceKind::pin}, msg.c_str(), {}, bytes);
            }
        } else {
            if (layout->format != weights::DenseFormat::bf16) {
                const std::string msg = "unable to pin host embedding: " + error;
                throw admission::Exhausted({admission::ResourceKind::pin}, msg.c_str(), {}, bytes);
            }
            out.embed_pinned = cuda::PinnedHost::unpinned(bytes);
            host = out.embed_pinned.data();
            device = nullptr;
            perf::state().note("unpinned_host", "host embedding fell back to pageable RAM");
        }
    }
    if (src.storage == weights::Storage::bf16 || !weights::is_float_storage(src.storage)) {
        copy(src, host);
    } else {
        const auto vals = bundle.read_f32(name);
        auto* dst = static_cast<uint16_t*>(host);
        for (std::size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16(vals[i]);
    }
    out.embed_on_host = !device;
    out.embed = {device ? device : host, nullptr, nullptr, nullptr, rows, cols, 0, layout->format};
}

class HostStage {
  public:
    static constexpr std::size_t k_flush_bytes = std::size_t{16} << 20;

    void stage_bytes(void* dst_dev, const void* src, std::size_t bytes, cuda::Uploader& uploader,
                     Stream stream) {
        if (bytes == 0) return;
        if (std::byte* dst = reserve(dst_dev, bytes, uploader, stream)) {
            std::memcpy(dst, src, bytes);
            return;
        }
        const cuda::UploadSlice s{nullptr, 0, bytes, dst_dev,
                                  static_cast<const std::byte*>(src)};
        uploader.upload(std::span<const cuda::UploadSlice>(&s, 1), stream);
    }

    const float* upload_f32(std::span<const float> vals, cuda::Heap& heap,
                            cuda::Uploader& uploader, Stream stream) {
        const auto planes = vector_planes<float>(vals.size());
        void* d = planes.bind(heap).data;
        stage_bytes(d, vals.data(), planes.data_bytes, uploader, stream);
        return static_cast<const float*>(d);
    }

    void upload_bf16_to(void* dst_dev, std::span<const float> vals, cuda::Uploader& uploader,
                        Stream stream) {
        const std::size_t bytes = vals.size() * sizeof(uint16_t);
        if (bytes == 0) return;
        if (std::byte* dst = reserve(dst_dev, bytes, uploader, stream)) {
            auto* out = reinterpret_cast<uint16_t*>(dst);
            for (std::size_t i = 0; i < vals.size(); ++i) out[i] = f32_to_bf16(vals[i]);
            return;
        }
        std::vector<uint16_t> bf(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
        const cuda::UploadSlice s{nullptr, 0, bytes, dst_dev,
                                  reinterpret_cast<const std::byte*>(bf.data())};
        uploader.upload(std::span<const cuda::UploadSlice>(&s, 1), stream);
    }

    template <class T = uint16_t>
    const T* upload_bf16_from_f32(std::span<const float> vals, cuda::Heap& heap,
                                  cuda::Uploader& uploader, Stream stream) {
        void* d = vector_planes<uint16_t>(vals.size()).bind(heap).data;
        upload_bf16_to(d, vals, uploader, stream);
        return static_cast<const T*>(d);
    }

    template <class T, class Upload>
    const T* load_bf16_matrix(const checkpoint::Bundle& bundle, std::string_view name, int rows,
                              int cols, cuda::Heap& heap, cuda::Uploader& uploader, Stream stream,
                              Upload&& upload) {
        const auto& t = bundle.require(name);
        const auto n = matrix_elements(rows, cols);
        SEPPIA_CHECK(t.numel() == n, "bf16 matrix shape mismatch for " + t.name);
        const auto planes = vector_planes<uint16_t>(n);
        auto* dst = static_cast<T*>(planes.bind(heap).data);
        if (t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == planes.data_bytes, "bf16 matrix size mismatch for " + t.name);
            upload(t, dst);
        } else {
            const auto vals = read_tensor_f32(bundle, t);
            SEPPIA_CHECK(vals.size() == n, "bf16 matrix numel mismatch for " + t.name);
            upload_bf16_to(dst, vals, uploader, stream);
        }
        return dst;
    }

    void flush_to(std::vector<cuda::UploadSlice>& pending, cuda::Uploader& uploader,
                  Stream stream) {
        for (const Copy& c : copies_) {
            pending.push_back(
                cuda::UploadSlice{nullptr, 0, c.bytes, c.dst_dev, buf_.data() + c.off});
        }
        if (!pending.empty()) {
            uploader.upload(pending, stream);
            pending.clear();
        }
        clear();
    }

    void flush(cuda::Uploader& uploader, Stream stream) {
        if (copies_.empty()) return;
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(copies_.size());
        flush_to(slices, uploader, stream);
    }

    void clear() noexcept {
        copies_.clear();
        buf_.clear();
    }

  private:
    struct Copy {
        void* dst_dev = nullptr;
        std::size_t off = 0;
        std::size_t bytes = 0;
    };

    std::byte* reserve(void* dst_dev, std::size_t bytes, cuda::Uploader& uploader, Stream stream) {
        if (bytes >= k_flush_bytes) return nullptr;
        const std::size_t off = math::align_up(buf_.size(), std::size_t{16});
        if (off + bytes > k_flush_bytes && !copies_.empty()) {
            flush(uploader, stream);
        }
        const std::size_t aligned_off = math::align_up(buf_.size(), std::size_t{16});
        buf_.resize(aligned_off + bytes);
        copies_.push_back(Copy{dst_dev, aligned_off, bytes});
        return buf_.data() + aligned_off;
    }

    std::vector<std::byte> buf_;
    std::vector<Copy> copies_;
};

inline const void* read_cold_tensor(const checkpoint::TensorInfo& t,
                                    std::vector<std::byte>& scratch,
                                    cuda::Uploader& uploader) {
    if (t.mapped != nullptr &&
        (t.mapped->prefers_cached_read() ||
         !t.mapped->is_cached(static_cast<std::size_t>(t.file_offset), t.bytes))) {
        scratch.resize(t.bytes);
        uploader.read_host(scratch.data(), t.mapped, t.file_offset, t.bytes);
        return scratch.data();
    }
    return t.data;
}

inline void upload_pair(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes,
                        cuda::Heap& heap, cuda::Uploader& uploader, Stream stream,
                        const void*& out_a, const void*& out_b) {
    void* da = heap.alloc(a_bytes, 256);
    void* db = heap.alloc(b_bytes, 256);
    const std::array<cuda::UploadSlice, 2> slices = {{
        {nullptr, 0, a_bytes, da, static_cast<const std::byte*>(a)},
        {nullptr, 0, b_bytes, db, static_cast<const std::byte*>(b)},
    }};
    uploader.upload(slices, stream);
    out_a = da;
    out_b = db;
}

struct TensorUploadPart {
    const checkpoint::TensorInfo* info = nullptr;
    int rows = 0;
};

inline constexpr std::size_t k_chunked_upload_stage_bytes = std::size_t{16} << 20;

void upload_repack_s8tc_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                                weights::DenseFormat fmt, void* dst_s8tc, cuda::Uploader& uploader,
                                Stream stream,
                                std::size_t max_stage_bytes = k_chunked_upload_stage_bytes);

void upload_split_q8_0_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                               void* dst_qs, void* dst_ds, cuda::Uploader& uploader, Stream stream,
                               std::size_t max_stage_bytes = k_chunked_upload_stage_bytes);

weights::Dense upload_gguf_nvfp4_dense_parts(
    const checkpoint::Bundle& bundle, std::span<const TensorUploadPart> parts, int total_rows,
    int cols, const std::function<void*(std::size_t)>& alloc_dev, cuda::Uploader& uploader,
    Stream stream, std::vector<std::byte>& raw_scratch);

weights::Dense upload_gguf_nvfp4_dense(const checkpoint::Bundle& bundle,
                                       const checkpoint::TensorInfo& tensor, int rows, int cols,
                                       cuda::Heap& heap, cuda::Uploader& uploader, Stream stream,
                                       std::vector<std::byte>& raw_scratch, int copy_rows = -1);

void dequant_gguf_nvfp4_rows_to_bf16(const checkpoint::Bundle& bundle,
                                     const checkpoint::TensorInfo& tensor, int first_row, int rows,
                                     int cols, const std::function<void*(std::size_t)>& alloc_stage,
                                     void* dst_bf16, cuda::Uploader& uploader, Stream stream,
                                     std::vector<std::byte>& raw_scratch);

struct GgufNvfp4SeparateGateUpOut {
    const void* w13 = nullptr;
    const void* w13_scale = nullptr;
    std::vector<float> factors;
};

GgufNvfp4SeparateGateUpOut upload_gguf_nvfp4_separate_gate_up_experts(
    const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& wg,
    const checkpoint::TensorInfo& wu, int num_experts, int inter, int hidden, bool on_host,
    const std::function<std::byte*(std::size_t, std::string_view, const void*&, const void**)>&
        alloc_plane,
    cuda::Uploader& uploader, Stream stream, const void** out_w13_host = nullptr);

}  // namespace seppia::model
