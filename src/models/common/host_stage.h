#pragma once

#include "core/cuda/heap.h"
#include "core/cuda/uploader.h"
#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/math.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::model {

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
        const std::size_t bytes = vals.size() * sizeof(float);
        void* d = heap.alloc(bytes, 256);
        stage_bytes(d, vals.data(), bytes, uploader, stream);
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
        void* d = heap.alloc(vals.size() * sizeof(uint16_t), 256);
        upload_bf16_to(d, vals, uploader, stream);
        return static_cast<const T*>(d);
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

}  // namespace seppia::model
