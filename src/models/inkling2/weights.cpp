#include "core/cuda/check.h"
#include "core/cuda/uploader.h"
#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "kernels/dense/dense.h"
#include "models/inkling2/weights.h"
#include "core/host/log.h"
#include "models/inkling2/name_map.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/qcache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::inkling2 {
inline constexpr int k_unembed_slice_rows = 16384;
using seppia::model::TensorRole;
using seppia::model::GptqNames;
using seppia::model::gptq_names;
using seppia::model::gguf_scale_name;
using seppia::model::validate_gguf_arch;
using seppia::model::k_gguf_arch;
using seppia::model::dequant_row_f32;
using seppia::model::resolve_nvfp4_factors;
using seppia::model::reorder_nvfp4_gate_up_experts;
using seppia::model::reorder_nvfp4_down_experts;
namespace {

std::optional<weights::DenseFormat> storage_to_dense_format(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::DenseFormat::bf16;
        case weights::Storage::q4_0: return weights::DenseFormat::q4_0;
        case weights::Storage::q5_0: return weights::DenseFormat::q5_0;
        case weights::Storage::q8_0: return weights::DenseFormat::q8_0;
        case weights::Storage::q4_k: return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k: return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k: return weights::DenseFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::mxfp4: return weights::DenseFormat::mxfp4;
        default: return std::nullopt;
    }
}

std::optional<weights::ExpertFormat> storage_to_expert_format(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::ExpertFormat::bf16;
        case weights::Storage::q4_0: return weights::ExpertFormat::q4_0;
        case weights::Storage::q5_0: return weights::ExpertFormat::q5_0;
        case weights::Storage::q8_0: return weights::ExpertFormat::q8_0;
        case weights::Storage::q4_k: return weights::ExpertFormat::q4_k;
        case weights::Storage::q5_k: return weights::ExpertFormat::q5_k;
        case weights::Storage::q6_k: return weights::ExpertFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::ExpertFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::ExpertFormat::iq4_xs;
        case weights::Storage::mxfp4: return weights::ExpertFormat::mxfp4;
        default: return std::nullopt;
    }
}

bool is_float_storage(weights::Storage s) noexcept {
    return s == weights::Storage::bf16 || s == weights::Storage::f16 || s == weights::Storage::f32;
}

struct QuantizedRecord {
    TensorRole role = TensorRole::attn_wproj;
    int layer = -1;
    weights::Dense dense{};
};

class Loader {
  public:
    Loader(const checkpoint::Bundle& bundle, const safetensors::Bundle* gptq_override,
           cuda::Uploader& uploader, cuda::Heap& heap, Stream stream,
           const qcache::Archive* qcache = nullptr)
        : bundle_(bundle),
          gptq_(gptq_override),
          uploader_(uploader),
          heap_(heap),
          stream_(stream),
          qcache_(qcache),
          is_gguf_(bundle.container() == weights::Container::gguf) {}

    std::span<const QuantizedRecord> quantized() const noexcept { return quantized_; }

    bool is_gguf() const noexcept { return is_gguf_; }
    const checkpoint::Bundle& bundle() const noexcept { return bundle_; }
    cuda::Heap& heap() noexcept { return heap_; }
    Stream stream() const noexcept { return stream_; }

    std::string tensor_name(TensorRole role, int layer = -1) const {
        return is_gguf_ ? gguf_name(role, layer) : safetensors_name(role, layer);
    }

    const checkpoint::TensorInfo* find_role(TensorRole role, int layer = -1) const {
        return bundle_.find(tensor_name(role, layer));
    }

    const checkpoint::TensorInfo& require_role(TensorRole role, int layer = -1) const {
        return bundle_.require(tensor_name(role, layer));
    }

    std::vector<float> host_f32(TensorRole role, int layer = -1) const {
        return bundle_.read_f32(tensor_name(role, layer));
    }

    ~Loader() noexcept {
        if (quant_stage_) cuda::drain_teardown(stream_);
    }

    void release_scratch() noexcept {
        quant_stage_.reset();
        nvfp4_raw_.clear();
        nvfp4_raw_.shrink_to_fit();
    }

    void flush_host_stage() {
        if (staged_host_.empty()) return;
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(staged_host_.size());
        for (const StagedHostCopy& c : staged_host_) {
            slices.push_back(
                cuda::UploadSlice{nullptr, 0, c.bytes, c.dst_dev, host_stage_.data() + c.off});
        }
        uploader_.upload(slices, stream_);
        staged_host_.clear();
        host_stage_.clear();
    }

    void stage_host_bytes(void* dst_dev, const void* src, std::size_t bytes) {
        if (bytes == 0) return;
        if (bytes >= k_host_stage_flush_bytes) {
            const cuda::UploadSlice s{nullptr, 0, bytes, dst_dev,
                                      static_cast<const std::byte*>(src)};
            uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
            return;
        }
        const std::size_t off = math::align_up(host_stage_.size(), std::size_t{16});
        if (off + bytes > k_host_stage_flush_bytes && !staged_host_.empty()) {
            flush_host_stage();
        }
        const std::size_t aligned_off = math::align_up(host_stage_.size(), std::size_t{16});
        host_stage_.resize(aligned_off + bytes);
        std::memcpy(host_stage_.data() + aligned_off, src, bytes);
        staged_host_.push_back(StagedHostCopy{dst_dev, aligned_off, bytes});
    }

    const float* upload_f32(std::span<const float> vals) {
        const std::size_t bytes = vals.size() * sizeof(float);
        void* d = heap_.alloc(bytes, 256);
        stage_host_bytes(d, vals.data(), bytes);
        return static_cast<const float*>(d);
    }

    const uint16_t* upload_bf16_from_f32(std::span<const float> vals) {
        const std::size_t bytes = vals.size() * sizeof(uint16_t);
        void* d = heap_.alloc(bytes, 256);
        if (bytes == 0) return static_cast<const uint16_t*>(d);
        if (bytes >= k_host_stage_flush_bytes) {
            std::vector<uint16_t> bf(vals.size());
            for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            stage_host_bytes(d, bf.data(), bytes);
            return static_cast<const uint16_t*>(d);
        }
        const std::size_t off = math::align_up(host_stage_.size(), std::size_t{16});
        if (off + bytes > k_host_stage_flush_bytes && !staged_host_.empty()) {
            flush_host_stage();
        }
        const std::size_t aligned_off = math::align_up(host_stage_.size(), std::size_t{16});
        host_stage_.resize(aligned_off + bytes);
        auto* out = reinterpret_cast<uint16_t*>(host_stage_.data() + aligned_off);
        for (std::size_t i = 0; i < vals.size(); ++i) out[i] = f32_to_bf16(vals[i]);
        staged_host_.push_back(StagedHostCopy{d, aligned_off, bytes});
        return static_cast<const uint16_t*>(d);
    }

    const float* f32(TensorRole role, int layer = -1, std::size_t expect_numel = 0) {
        const std::vector<float> vals = host_f32(role, layer);
        SEPPIA_CHECK(expect_numel == 0 || vals.size() == expect_numel,
                     "weights: f32 tensor numel mismatch");
        return upload_f32(vals);
    }

    void queue_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t byte_offset = 0,
                     std::size_t byte_len = 0) {
        const std::size_t n = byte_len == 0 ? t.bytes - byte_offset : byte_len;
        SEPPIA_CHECK(byte_offset <= t.bytes && n <= t.bytes - byte_offset,
                     "weights: upload slice out of bounds");
        pending_.push_back(cuda::UploadSlice{
            t.mapped,
            t.file_offset + byte_offset,
            n,
            dst,
            t.mapped ? nullptr : (t.data ? (t.data + byte_offset) : nullptr),
        });
    }

    void* raw_upload(const checkpoint::TensorInfo& t) {
        void* d = heap_.alloc(t.bytes, 256);
        queue_slice(t, d);
        return d;
    }

    void flush() {
        for (const StagedHostCopy& c : staged_host_) {
            pending_.push_back(
                cuda::UploadSlice{nullptr, 0, c.bytes, c.dst_dev, host_stage_.data() + c.off});
        }
        if (!pending_.empty()) {
            uploader_.upload(pending_, stream_);
            pending_.clear();
        }
        staged_host_.clear();
        host_stage_.clear();
    }

    void* ensure_quant_stage(std::size_t bytes) {
        if (quant_stage_.bytes() < bytes) {
            if (quant_stage_) cuda::sync_setup(stream_);
            quant_stage_ = cuda::DeviceBuffer(bytes);
        }
        return quant_stage_.data();
    }

    weights::Dense alloc_row_quant(weights::DenseFormat fmt, int rows, int cols) {
        SEPPIA_CHECK(fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::int8,
                     "weights: alloc_row_quant expects fp8 or int8");
        void* q = heap_.alloc(static_cast<std::size_t>(rows) * cols, 256);
        void* sc = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
        return weights::Dense{q, sc, nullptr, nullptr, rows, cols, 0, fmt};
    }

    std::optional<weights::Dense> try_load_cached(TensorRole role, int layer, int rows, int cols,
                                                  weights::DenseFormat req_fmt) {
        if (qcache_ == nullptr) return std::nullopt;
        const qcache::EntryView* entry = qcache_->find(static_cast<uint32_t>(role), layer);
        if (entry == nullptr) return std::nullopt;
        if (entry->format != req_fmt || entry->rows != rows || entry->cols != cols) {
            return std::nullopt;
        }
        weights::Dense d = alloc_row_quant(req_fmt, rows, cols);
        const os::MappedFile* qf = qcache_->mapped_file();
        pending_.push_back(cuda::UploadSlice{
            qf,
            entry->data_offset_bytes,
            entry->data_bytes,
            const_cast<void*>(d.data),
            qf ? nullptr : entry->data,
        });
        pending_.push_back(cuda::UploadSlice{
            qf,
            entry->scales_offset_bytes,
            entry->scales_bytes,
            const_cast<void*>(d.scales),
            qf ? nullptr : entry->scales,
        });
        return d;
    }

    void quantize_rows(const weights::Dense& dst, int row_begin, const void* src_bf16, int count) {
        auto* q_dst = static_cast<uint8_t*>(const_cast<void*>(dst.data)) +
                      static_cast<std::size_t>(row_begin) * dst.cols;
        auto* s_dst = static_cast<float*>(const_cast<void*>(dst.scales)) + row_begin;
        if (dst.format == weights::DenseFormat::int8) {
            kernels::dense::quantize_int8_rows(src_bf16, count, dst.cols, q_dst, s_dst, stream_);
        } else {
            kernels::dense::quantize_fp8_rows(src_bf16, count, dst.cols, q_dst, s_dst, stream_);
        }
    }

    void upload_as_bf16_rows(const checkpoint::TensorInfo& t, void* dst_dev, int rows, int cols,
                             int first_row = 0) {
        const std::size_t row_bytes_bf16 = static_cast<std::size_t>(cols) * sizeof(uint16_t);
        if (t.storage == weights::Storage::bf16) {
            queue_slice(t, dst_dev, static_cast<std::size_t>(first_row) * row_bytes_bf16,
                        static_cast<std::size_t>(rows) * row_bytes_bf16);
            return;
        }
        const std::vector<float> all = bundle_.read_f32(t.name);
        const std::size_t start = static_cast<std::size_t>(first_row) * cols;
        const std::size_t count = static_cast<std::size_t>(rows) * cols;
        SEPPIA_CHECK(start + count <= all.size(), "weights: bf16 row slice out of range");
        std::vector<uint16_t> bf(count);
        for (std::size_t i = 0; i < count; ++i) bf[i] = f32_to_bf16(all[start + i]);
        const cuda::UploadSlice s{nullptr, 0, count * sizeof(uint16_t), dst_dev,
                                  reinterpret_cast<const std::byte*>(bf.data())};
        uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
    }

    std::optional<weights::Dense> try_load_gptq(TensorRole role, int layer, int rows, int cols) {
        if (gptq_ == nullptr) return std::nullopt;
        const GptqNames names = gptq_names(role, layer);
        const safetensors::Entry qw = gptq_->find(names.qweight);
        if (!qw) return std::nullopt;
        const safetensors::Entry sc = gptq_->require(names.scales);
        const safetensors::Entry zr = gptq_->find(names.qzeros);

        SEPPIA_CHECK(cols % 128 == 0 && cols % 8 == 0, "weights gptq: cols must divide 128");
        const int packed_k = cols / 8;
        const int groups = cols / 128;

        SEPPIA_CHECK(qw->shape.size() == 2 && qw->require_storage() == weights::Storage::i32,
                     "weights gptq: qweight must be 2D I32");
        const bool qw_transposed = (qw->shape[0] == packed_k);
        const int src_rows = static_cast<int>(qw_transposed ? qw->shape[1] : qw->shape[0]);
        if (!qw_transposed) {
            SEPPIA_CHECK(qw->shape[1] == packed_k, "weights gptq: qweight shape mismatch");
        }
        const int copy_rows = std::min(rows, src_rows);
        SEPPIA_CHECK(copy_rows >= (role == TensorRole::unembed ? k_vocab_unpadded : rows),
                     "weights gptq: qweight has too few rows");

        std::vector<uint32_t> out_qw(static_cast<std::size_t>(rows) * packed_k, 0u);
        const auto* src_qw = reinterpret_cast<const uint32_t*>(qw->data);
        if (qw_transposed) {
            for (int r = 0; r < copy_rows; ++r) {
                for (int k = 0; k < packed_k; ++k) {
                    out_qw[static_cast<std::size_t>(r) * packed_k + k] =
                        src_qw[static_cast<std::size_t>(k) * src_rows + r];
                }
            }
        } else {
            std::memcpy(out_qw.data(), src_qw,
                        static_cast<std::size_t>(copy_rows) * packed_k * sizeof(uint32_t));
        }

        SEPPIA_CHECK(sc->shape.size() == 2, "weights gptq: scales must be 2D");
        const bool sc_transposed = (sc->shape[0] == groups && sc->shape[1] == src_rows);
        if (!sc_transposed) {
            SEPPIA_CHECK(sc->shape[0] == src_rows && sc->shape[1] == groups,
                         "weights gptq: scales shape mismatch");
        }
        std::vector<uint16_t> out_sc(static_cast<std::size_t>(rows) * groups, 0u);
        const weights::Storage sc_st = sc->require_storage();
        if (sc_st == weights::Storage::f16) {
            const auto* src_sc = reinterpret_cast<const uint16_t*>(sc->data);
            for (int r = 0; r < copy_rows; ++r) {
                for (int g = 0; g < groups; ++g) {
                    out_sc[static_cast<std::size_t>(r) * groups + g] =
                        sc_transposed ? src_sc[static_cast<std::size_t>(g) * src_rows + r]
                                      : src_sc[static_cast<std::size_t>(r) * groups + g];
                }
            }
        } else {
            const std::vector<float> fsc = gptq_->read_f32(names.scales);
            for (int r = 0; r < copy_rows; ++r) {
                for (int g = 0; g < groups; ++g) {
                    const float val = sc_transposed ? fsc[static_cast<std::size_t>(g) * src_rows + r]
                                                    : fsc[static_cast<std::size_t>(r) * groups + g];
                    out_sc[static_cast<std::size_t>(r) * groups + g] = f32_to_f16(val);
                }
            }
        }

        void* d_qw = heap_.alloc(out_qw.size() * sizeof(uint32_t), 256);
        void* d_sc = heap_.alloc(out_sc.size() * sizeof(uint16_t), 256);
        std::vector<cuda::UploadSlice> gptq_slices;
        gptq_slices.reserve(3);
        gptq_slices.push_back(cuda::UploadSlice{nullptr, 0, out_qw.size() * sizeof(uint32_t), d_qw,
                                                reinterpret_cast<const std::byte*>(out_qw.data())});
        gptq_slices.push_back(cuda::UploadSlice{nullptr, 0, out_sc.size() * sizeof(uint16_t), d_sc,
                                                reinterpret_cast<const std::byte*>(out_sc.data())});

        void* d_zr = nullptr;
        std::vector<uint8_t> out_zr;
        if (zr) {
            const std::size_t zstride = static_cast<std::size_t>((groups + 1) / 2);
            out_zr.assign(static_cast<std::size_t>(rows) * zstride, 0u);
            const weights::Storage zr_st = zr->require_storage();
            if (zr_st == weights::Storage::u8 && zr->shape.size() == 2 &&
                zr->shape[0] == src_rows &&
                static_cast<std::size_t>(zr->shape[1]) == zstride) {
                std::memcpy(out_zr.data(), zr->data, static_cast<std::size_t>(copy_rows) * zstride);
            } else {
                SEPPIA_CHECK(zr_st == weights::Storage::i32 && zr->shape.size() == 2 &&
                                 zr->shape[0] == groups && zr->shape[1] == src_rows / 8,
                             "weights gptq: qzeros shape/dtype mismatch");
                const auto* src_zr = reinterpret_cast<const uint32_t*>(zr->data);
                const int zr_cols = src_rows / 8;
                for (int r = 0; r < copy_rows; ++r) {
                    for (int g = 0; g < groups; ++g) {
                        const uint32_t word =
                            src_zr[static_cast<std::size_t>(g) * zr_cols + (r >> 3)];
                        const uint8_t z =
                            static_cast<uint8_t>(((word >> (4 * (r & 7))) & 0x0Fu) + 1u) & 0x0Fu;
                        uint8_t& dst_b = out_zr[static_cast<std::size_t>(r) * zstride + (g >> 1)];
                        if (g & 1) dst_b = static_cast<uint8_t>((dst_b & 0x0Fu) | (z << 4));
                        else dst_b = static_cast<uint8_t>((dst_b & 0xF0u) | z);
                    }
                }
            }
            d_zr = heap_.alloc(out_zr.size(), 256);
            gptq_slices.push_back(cuda::UploadSlice{nullptr, 0, out_zr.size(), d_zr,
                                                    reinterpret_cast<const std::byte*>(out_zr.data())});
        }
        uploader_.upload(gptq_slices, stream_);
        return weights::Dense{d_qw, d_sc, d_zr, nullptr, rows, cols, 128,
                              weights::DenseFormat::int4};
    }

    weights::Dense load_dense_single(TensorRole role, int layer, int rows, int cols,
                                     weights::DenseFormat req_fmt, bool pad_unembed = false) {
        if (auto gptq = try_load_gptq(role, layer, rows, cols)) return *gptq;
        SEPPIA_CHECK(req_fmt != weights::DenseFormat::int4,
                     "weights: DenseFormat::int4 requires quant_override_dir tensor");

        const checkpoint::TensorInfo& t = require_role(role, layer);
        if (!is_float_storage(t.storage)) {
            const auto fmt = storage_to_dense_format(t.storage);
            SEPPIA_CHECK(fmt.has_value(), "weights: unsupported dense storage format");
            const auto need_row = weights::storage_bytes(t.storage, static_cast<std::size_t>(cols), 1);
            SEPPIA_CHECK(need_row.has_value(), "weights: cols incompatible with block format");
            const std::size_t src_rows = t.bytes / *need_row;
            const std::size_t copy_rows = std::min<std::size_t>(static_cast<std::size_t>(rows), src_rows);
            SEPPIA_CHECK(copy_rows >= static_cast<std::size_t>(pad_unembed ? k_vocab_unpadded : rows),
                         "weights: quantized dense matrix has too few rows");
            const std::size_t dst_bytes = static_cast<std::size_t>(rows) * *need_row;
            void* d = heap_.alloc(dst_bytes, 256);
            if (copy_rows < static_cast<std::size_t>(rows)) {
                CUDA_CHECK(cudaMemsetAsync(d, 0, dst_bytes, stream_));
            }
            queue_slice(t, d, 0, copy_rows * *need_row);
            return weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
        }

        const bool quant =
            (req_fmt == weights::DenseFormat::fp8 || req_fmt == weights::DenseFormat::int8);
        if (quant) {
            if (auto hit = try_load_cached(role, layer, rows, cols, req_fmt)) return *hit;
        }
        const std::size_t src_row_bytes =
            static_cast<std::size_t>(cols) *
            (t.storage == weights::Storage::f32 ? 4u : 2u);
        const int src_rows = static_cast<int>(t.bytes / src_row_bytes);
        const int copy_rows = std::min(rows, src_rows);

        if (pad_unembed && quant) {
            weights::Dense d = alloc_row_quant(req_fmt, rows, cols);
            if (copy_rows < rows) {
                CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(d.data), 0,
                                           static_cast<std::size_t>(rows) * cols, stream_));
                CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(d.scales), 0,
                                           static_cast<std::size_t>(rows) * sizeof(float), stream_));
            }
            const std::size_t slice_bytes =
                static_cast<std::size_t>(k_unembed_slice_rows) * cols * sizeof(uint16_t);
            void* stage_ptr = ensure_quant_stage(slice_bytes);
            for (int r = 0; r < copy_rows; r += k_unembed_slice_rows) {
                const int n = std::min(k_unembed_slice_rows, copy_rows - r);
                upload_as_bf16_rows(t, stage_ptr, n, cols, r);
                flush();
                quantize_rows(d, r, stage_ptr, n);
            }
            quantized_.push_back(QuantizedRecord{role, layer, d});
            return d;
        }

        if (quant) {
            const std::size_t stage_bytes =
                static_cast<std::size_t>(rows) * cols * sizeof(uint16_t);
            void* stage_ptr = ensure_quant_stage(stage_bytes);
            if (copy_rows < rows) CUDA_CHECK(cudaMemsetAsync(stage_ptr, 0, stage_bytes, stream_));
            upload_as_bf16_rows(t, stage_ptr, copy_rows, cols, 0);
            flush();
            weights::Dense d = alloc_row_quant(req_fmt, rows, cols);
            quantize_rows(d, 0, stage_ptr, rows);
            quantized_.push_back(QuantizedRecord{role, layer, d});
            return d;
        }

        const std::size_t dst_bytes = static_cast<std::size_t>(rows) * cols * sizeof(uint16_t);
        void* d = heap_.alloc(dst_bytes, 256);
        if (copy_rows < rows) CUDA_CHECK(cudaMemsetAsync(d, 0, dst_bytes, stream_));
        upload_as_bf16_rows(t, d, copy_rows, cols, 0);
        return weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0,
                              weights::DenseFormat::bf16};
    }

    weights::Dense load_wproj(int layer, bool full, weights::DenseFormat req_fmt) {
        const int r_rows = proj_rows(full);
        if (auto gptq = try_load_gptq(TensorRole::attn_wproj, layer, r_rows, k_hidden)) {
            return *gptq;
        }
        if (is_gguf_ && find_role(TensorRole::attn_wproj, layer) != nullptr) {
            return load_dense_single(TensorRole::attn_wproj, layer, r_rows, k_hidden, req_fmt);
        }

        static constexpr std::array<TensorRole, k_num_segs> k_seg_roles = {
            TensorRole::attn_wq,     TensorRole::attn_wgate, TensorRole::attn_wr,
            TensorRole::attn_wsink,  TensorRole::attn_wk,    TensorRole::attn_wv,
            TensorRole::attn_wk_dyn, TensorRole::attn_wv_dyn,
        };
        const int nseg = num_segs(full);
        std::array<const checkpoint::TensorInfo*, k_num_segs> segs{};
        bool all_same_quant = true;
        weights::Storage first_st = weights::Storage::bf16;
        for (int s = 0; s < nseg; ++s) {
            segs[static_cast<std::size_t>(s)] = &require_role(k_seg_roles[static_cast<std::size_t>(s)], layer);
            if (s == 0) first_st = segs[0]->storage;
            else if (segs[static_cast<std::size_t>(s)]->storage != first_st) all_same_quant = false;
        }

        if (all_same_quant && !is_float_storage(first_st)) {
            const auto fmt = storage_to_dense_format(first_st);
            SEPPIA_CHECK(fmt.has_value(), "weights: unsupported wproj segment format");
            const auto row_b = weights::storage_bytes(first_st, k_hidden, 1);
            SEPPIA_CHECK(row_b.has_value(), "weights: invalid wproj row bytes");
            void* dst = heap_.alloc(static_cast<std::size_t>(r_rows) * *row_b, 256);
            for (int s = 0; s < nseg; ++s) {
                const auto su = static_cast<std::size_t>(s);
                const std::size_t expected = static_cast<std::size_t>(k_seg_rows[su]) * *row_b;
                SEPPIA_CHECK(segs[su]->bytes == expected, "weights: wproj segment size mismatch");
                queue_slice(*segs[su], static_cast<std::byte*>(dst) +
                                           static_cast<std::size_t>(k_seg_begin[su]) * *row_b);
            }
            return weights::Dense{dst, nullptr, nullptr, nullptr, r_rows, k_hidden, 0, *fmt};
        }

        const bool quant =
            (req_fmt == weights::DenseFormat::fp8 || req_fmt == weights::DenseFormat::int8);
        if (quant) {
            if (auto hit = try_load_cached(TensorRole::attn_wproj, layer, r_rows, k_hidden, req_fmt)) {
                return *hit;
            }
        }
        const std::size_t bf16_bytes =
            static_cast<std::size_t>(r_rows) * k_hidden * sizeof(uint16_t);
        void* bf16_dst = quant ? ensure_quant_stage(bf16_bytes) : heap_.alloc(bf16_bytes, 256);

        for (int s = 0; s < nseg; ++s) {
            const auto su = static_cast<std::size_t>(s);
            void* row_dst = static_cast<std::byte*>(bf16_dst) +
                            static_cast<std::size_t>(k_seg_begin[su]) * k_hidden * sizeof(uint16_t);
            if (is_float_storage(segs[su]->storage)) {
                upload_as_bf16_rows(*segs[su], row_dst, k_seg_rows[su], k_hidden, 0);
            } else {
                const auto row_b = weights::storage_bytes(segs[su]->storage, k_hidden, 1);
                SEPPIA_CHECK(row_b.has_value(), "weights: mixed wproj block format error");
                std::vector<float> tmp_f32(k_hidden);
                std::vector<uint16_t> tmp_bf16(static_cast<std::size_t>(k_seg_rows[su]) * k_hidden);
                for (int r = 0; r < k_seg_rows[su]; ++r) {
                    dequant_row_f32(segs[su]->storage,
                                    segs[su]->data + static_cast<std::size_t>(r) * *row_b, k_hidden,
                                    tmp_f32.data(), 1.0f);
                    for (int c = 0; c < k_hidden; ++c) {
                        tmp_bf16[static_cast<std::size_t>(r) * k_hidden + c] =
                            f32_to_bf16(tmp_f32[static_cast<std::size_t>(c)]);
                    }
                }
                const cuda::UploadSlice sl{nullptr, 0, tmp_bf16.size() * sizeof(uint16_t), row_dst,
                                           reinterpret_cast<const std::byte*>(tmp_bf16.data())};
                uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
            }
        }

        if (quant) {
            flush();
            weights::Dense d = alloc_row_quant(req_fmt, r_rows, k_hidden);
            quantize_rows(d, 0, bf16_dst, r_rows);
            quantized_.push_back(QuantizedRecord{TensorRole::attn_wproj, layer, d});
            return d;
        }
        return weights::Dense{bf16_dst, nullptr, nullptr, nullptr, r_rows, k_hidden, 0,
                              weights::DenseFormat::bf16};
    }

    weights::Expert load_experts(int layer) {
        weights::Expert ex{};
        const checkpoint::TensorInfo& w13 = require_role(TensorRole::experts_w13, layer);
        const checkpoint::TensorInfo& w2 = require_role(TensorRole::experts_w2, layer);

        if (!is_gguf_) {
            const checkpoint::TensorInfo& w13_sc =
                require_role(TensorRole::experts_w13_scale, layer);
            const checkpoint::TensorInfo& w2_sc = require_role(TensorRole::experts_w2_scale, layer);
            const bool is_nvfp4 = (w13.storage == weights::Storage::u8 &&
                                   w13_sc.storage == weights::Storage::fp8_e4m3);
            const bool is_mxfp8 = (w13.storage == weights::Storage::fp8_e4m3 &&
                                   w13_sc.storage == weights::Storage::u8);
            SEPPIA_CHECK(is_nvfp4 || is_mxfp8, "weights: unsupported safetensors expert format");
            const weights::ExpertFormat fmt =
                is_nvfp4 ? weights::ExpertFormat::nvfp4 : weights::ExpertFormat::mxfp8;
            ex.w13_format = fmt;
            ex.w2_format = fmt;
            ex.gate_up = weights::GateUpLayout::interleaved;
            ex.w13 = raw_upload(w13);
            ex.w13_scale = raw_upload(w13_sc);
            ex.w2 = raw_upload(w2);
            ex.w2_scale = raw_upload(w2_sc);

            if (is_nvfp4) {
                auto make_factor = [&](TensorRole amax_role, TensorRole denom_role) {
                    const std::vector<float> amax = host_f32(amax_role, layer);
                    const std::vector<float> den = host_f32(denom_role, layer);
                    SEPPIA_CHECK(amax.size() == k_experts &&
                                     (den.size() == 1 || den.size() == k_experts),
                                 "weights: nvfp4 factor size mismatch");
                    std::vector<float> fac(k_experts);
                    for (int i = 0; i < k_experts; ++i) {
                        fac[static_cast<std::size_t>(i)] =
                            amax[static_cast<std::size_t>(i)] /
                            den[den.size() == 1 ? 0 : static_cast<std::size_t>(i)];
                    }
                    return upload_f32(fac);
                };
                ex.w13_factor = make_factor(TensorRole::experts_w13_amax,
                                            TensorRole::experts_w13_outer_scale_denom);
                ex.w2_factor = make_factor(TensorRole::experts_w2_amax,
                                           TensorRole::experts_w2_outer_scale_denom);
            }
            return ex;
        }

        auto load_gguf_expert = [&](const checkpoint::TensorInfo& t, int rows, int cols,
                                    auto&& reorder_fn, const void*& out_w, const void*& out_sc,
                                    const float*& out_fac, weights::ExpertFormat& out_fmt) {
            if (t.storage == weights::Storage::nvfp4_ggml) {
                const void* raw_ptr = t.data;
                if (t.mapped != nullptr &&
                    (t.mapped->prefers_cached_read() ||
                     !t.mapped->is_cached(static_cast<std::size_t>(t.file_offset), t.bytes))) {
                    nvfp4_raw_.resize(t.bytes);
                    uploader_.read_host(nvfp4_raw_.data(), t.mapped, t.file_offset, t.bytes);
                    raw_ptr = nvfp4_raw_.data();
                }
                std::vector<uint8_t> codes(static_cast<std::size_t>(k_experts) * rows * (cols / 2));
                std::vector<uint8_t> scales(static_cast<std::size_t>(k_experts) * rows * (cols / 16));
                reorder_fn(raw_ptr, codes.data(), scales.data());
                void* d_codes = heap_.alloc(codes.size(), 256);
                void* d_scales = heap_.alloc(scales.size(), 256);
                const std::array<cuda::UploadSlice, 2> nv_slices = {{
                    {nullptr, 0, codes.size(), d_codes,
                     reinterpret_cast<const std::byte*>(codes.data())},
                    {nullptr, 0, scales.size(), d_scales,
                     reinterpret_cast<const std::byte*>(scales.data())},
                }};
                uploader_.upload(nv_slices, stream_);
                std::vector<float> gguf_sc;
                const std::string sc_name = gguf_scale_name(t.name);
                if (bundle_.contains(sc_name)) gguf_sc = bundle_.read_f32(sc_name);
                std::vector<float> factors(k_experts);
                resolve_nvfp4_factors(gguf_sc, k_experts, factors);
                out_w = d_codes;
                out_sc = d_scales;
                out_fac = upload_f32(factors);
                out_fmt = weights::ExpertFormat::nvfp4;
                return;
            }
            if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                out_w = upload_bf16_from_f32(bundle_.read_f32(t.name));
                out_fmt = weights::ExpertFormat::bf16;
                return;
            }
            const auto fmt = storage_to_expert_format(t.storage);
            SEPPIA_CHECK(fmt.has_value(), "weights: unsupported gguf expert format");
            out_w = raw_upload(t);
            out_fmt = *fmt;
        };

        ex.gate_up = (w13.storage == weights::Storage::nvfp4_ggml)
                         ? weights::GateUpLayout::interleaved
                         : weights::GateUpLayout::split;
        load_gguf_expert(
            w13, 2 * k_inter, k_hidden,
            [](const void* src, uint8_t* codes, uint8_t* scales) {
                reorder_nvfp4_gate_up_experts(src, k_experts, k_inter, k_hidden, codes, scales);
            },
            ex.w13, ex.w13_scale, ex.w13_factor, ex.w13_format);
        load_gguf_expert(
            w2, k_hidden, k_inter,
            [](const void* src, uint8_t* codes, uint8_t* scales) {
                reorder_nvfp4_down_experts(src, k_experts, k_hidden, k_inter, codes, scales);
            },
            ex.w2, ex.w2_scale, ex.w2_factor, ex.w2_format);
        return ex;
    }

  private:
    const checkpoint::Bundle& bundle_;
    const safetensors::Bundle* gptq_ = nullptr;
    cuda::Uploader& uploader_;
    cuda::Heap& heap_;
    Stream stream_ = nullptr;
    const qcache::Archive* qcache_ = nullptr;
    bool is_gguf_ = false;
    static constexpr std::size_t k_host_stage_flush_bytes = std::size_t{16} << 20;

    struct StagedHostCopy {
        void* dst_dev = nullptr;
        std::size_t off = 0;
        std::size_t bytes = 0;
    };

    std::vector<cuda::UploadSlice> pending_;
    std::vector<std::byte> host_stage_;
    std::vector<StagedHostCopy> staged_host_;
    cuda::DeviceBuffer quant_stage_;
    std::vector<std::byte> nvfp4_raw_;
    std::vector<QuantizedRecord> quantized_;
};

void save_qcache(const std::filesystem::path& file_path, uint64_t cache_key,
                 std::span<const QuantizedRecord> records, Stream stream) {
    std::size_t total_bytes = 0;
    for (const QuantizedRecord& rec : records) {
        total_bytes += static_cast<std::size_t>(rec.dense.rows) * static_cast<std::size_t>(rec.dense.cols);
        total_bytes += static_cast<std::size_t>(rec.dense.rows) * sizeof(float);
    }

    std::vector<std::byte> host_buf;
    try {
        host_buf.resize(total_bytes);
    } catch (const std::bad_alloc&) {
        log::warn("qcache: insufficient host RAM to save quantized weight cache");
        return;
    }

    std::vector<qcache::TensorBlob> blobs;
    blobs.reserve(records.size());
    std::size_t offset = 0;
    for (const QuantizedRecord& rec : records) {
        const std::size_t data_bytes =
            static_cast<std::size_t>(rec.dense.rows) * static_cast<std::size_t>(rec.dense.cols);
        const std::size_t scales_bytes = static_cast<std::size_t>(rec.dense.rows) * sizeof(float);
        std::byte* data_dst = host_buf.data() + offset;
        offset += data_bytes;
        std::byte* scales_dst = host_buf.data() + offset;
        offset += scales_bytes;

        CUDA_CHECK(cudaMemcpyAsync(data_dst, rec.dense.data, data_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(scales_dst, rec.dense.scales, scales_bytes, cudaMemcpyDeviceToHost, stream));

        qcache::TensorBlob blob{};
        blob.role = static_cast<uint32_t>(rec.role);
        blob.layer = rec.layer;
        blob.format = rec.dense.format;
        blob.rows = rec.dense.rows;
        blob.cols = rec.dense.cols;
        blob.data = std::span<const std::byte>(data_dst, data_bytes);
        blob.scales = std::span<const std::byte>(scales_dst, scales_bytes);
        blobs.push_back(blob);
    }
    cuda::sync_download(stream);
    (void)qcache::save(file_path, cache_key, blobs);
}

Layer load_layer_impl(Loader& ld, int l, const weights::Policy& policy) {
    const auto lu = static_cast<std::size_t>(l);
    Layer layer{};
    layer.idx = l;
    layer.full = is_full_layer(l);
    layer.loop = is_loop_layer(l);

    std::vector<float> norm3(static_cast<std::size_t>(3) * k_hidden);
    if (layer.full) {
        const std::vector<float> qn = ld.host_f32(TensorRole::q_input_norm, l);
        const std::vector<float> kn = ld.host_f32(TensorRole::k_input_norm, l);
        const std::vector<float> vn = ld.host_f32(TensorRole::v_input_norm, l);
        std::copy(qn.begin(), qn.end(), norm3.begin());
        std::copy(kn.begin(), kn.end(), norm3.begin() + k_hidden);
        std::copy(vn.begin(), vn.end(), norm3.begin() + 2 * k_hidden);
    } else {
        const std::vector<float> an = ld.host_f32(TensorRole::attn_norm, l);
        for (int g = 0; g < 3; ++g) {
            std::copy(an.begin(), an.end(), norm3.begin() + static_cast<std::ptrdiff_t>(g) * k_hidden);
        }
    }
    layer.attn_norm3 = ld.upload_f32(norm3);
    layer.mlp_norm = ld.f32(TensorRole::mlp_norm, l, k_hidden);

    layer.wproj = ld.load_wproj(l, layer.full, policy.wproj[lu]);
    layer.wo = ld.load_dense_single(TensorRole::attn_wo, l, k_hidden, k_q_heads * k_head_dim,
                                    policy.wo[lu]);

    layer.q_scale = ld.f32(TensorRole::attn_q_scale, l, k_q_heads * k_head_dim);
    layer.r_scale = ld.f32(TensorRole::attn_r_scale, l, k_q_heads * k_d_rel);
    layer.rel_proj = ld.f32(TensorRole::attn_rel_proj, l, k_d_rel * k_rel_extent);

    if (layer.full) {
        layer.k_static = ld.f32(TensorRole::attn_k_sconv_static, l, k_conv_k * k_kv_dim);
        layer.v_static = ld.f32(TensorRole::attn_v_sconv_static, l, k_conv_k * k_kv_dim);
    } else {
        layer.k_conv = ld.f32(TensorRole::attn_k_sconv_weight, l, k_kv_dim * k_conv_k);
        layer.v_conv = ld.f32(TensorRole::attn_v_sconv_weight, l, k_kv_dim * k_conv_k);
    }
    layer.attn_conv = ld.f32(TensorRole::attn_sconv_weight, l, k_hidden * k_conv_k);
    layer.mlp_conv = ld.f32(TensorRole::mlp_sconv_weight, l, k_hidden * k_conv_k);
    layer.router_bias = ld.f32(TensorRole::router_bias, l, k_experts);
    layer.router_bf16 = ld.upload_bf16_from_f32(ld.host_f32(TensorRole::router_weight, l));

    if (l > 0) {
        const std::vector<float> aq = ld.host_f32(TensorRole::attn_res_query, l);
        SEPPIA_CHECK(aq.size() % k_hidden == 0 && !aq.empty(),
                     "weights: attn_res_query size mismatch");
        layer.attn_query_count = static_cast<int>(aq.size() / k_hidden);
        layer.attn_query = ld.upload_f32(aq);
    }
    layer.mlp_query = ld.f32(TensorRole::mlp_res_query, l, k_hidden);

    if (layer.loop) {
        constexpr std::array<std::array<TensorRole, 3>, 4> k_ctrl = {{
            {TensorRole::loop_attn_down, TensorRole::loop_attn_forget, TensorRole::loop_attn_gain},
            {TensorRole::loop_k_down, TensorRole::loop_k_forget, TensorRole::loop_k_gain},
            {TensorRole::loop_v_down, TensorRole::loop_v_forget, TensorRole::loop_v_gain},
            {TensorRole::loop_mlp_down, TensorRole::loop_mlp_forget, TensorRole::loop_mlp_gain},
        }};
        std::array<std::vector<float>, 4> down{}, forget{}, gain{};
        for (int g = 0; g < 4; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            down[gu] = ld.host_f32(k_ctrl[gu][0], l);
            forget[gu] = ld.host_f32(k_ctrl[gu][1], l);
            gain[gu] = ld.host_f32(k_ctrl[gu][2], l);
        }
        auto concat3 = [](const std::array<std::vector<float>, 4>& parts) {
            std::vector<float> out;
            out.reserve(parts[0].size() + parts[1].size() + parts[2].size());
            for (std::size_t i = 0; i < 3; ++i) out.insert(out.end(), parts[i].begin(), parts[i].end());
            return out;
        };
        layer.qkv_gate_down = ld.upload_bf16_from_f32(concat3(down));
        layer.qkv_gate_forget = ld.upload_bf16_from_f32(concat3(forget));
        layer.qkv_gate_gain = ld.upload_bf16_from_f32(concat3(gain));
        layer.mlp1_gate_down = ld.upload_bf16_from_f32(down[3]);
        layer.mlp1_gate_forget = ld.upload_bf16_from_f32(forget[3]);
        layer.mlp1_gate_gain = ld.upload_bf16_from_f32(gain[3]);
    }

    layer.experts = ld.load_experts(l);
    ld.flush();
    return layer;
}

uint64_t compute_model_hash(const checkpoint::Bundle& bundle,
                            const weights::Policy& resolved) noexcept {
    uint64_t h = math::fnv1a64(bundle.path().filename().string());
    h = math::hash_combine(h, static_cast<uint64_t>(bundle.container()));
    h = math::hash_combine(h, static_cast<uint64_t>(bundle.size()));
    h = math::hash_combine(h, weights::hash(resolved));
    return h;
}

}  // namespace

std::unique_ptr<Weights> load_weights(const std::filesystem::path& model_path,
                                      const weights::Policy& policy, Stream stream) {
    const checkpoint::Bundle bundle(model_path);
    if (bundle.container() == weights::Container::gguf) {
        const auto arch_name = bundle.gguf()->kv_string("general.architecture").value_or("");
        validate_gguf_arch(arch_name);
    }

    std::unique_ptr<safetensors::Bundle> gptq_bundle;
    if (policy.quant_override_dir.has_value()) {
        gptq_bundle = std::make_unique<safetensors::Bundle>(*policy.quant_override_dir);
    }

    auto w = std::make_unique<Weights>();
    w->container = bundle.container();
    w->resolved_policy = policy;

    const qcache::Config qc = qcache::config();
    uint64_t qc_key = 0;
    std::filesystem::path qc_path;
    std::optional<qcache::Archive> cached;
    if (qc.enabled && !qc.dir.empty()) {
        qc_key = qcache::key(qcache::fingerprint(model_path), weights::hash(policy));
        qc_path = qcache::path(qc.dir, qc_key);
        cached = qcache::load(qc_path, qc_key);
    }

    cuda::Uploader uploader;
    Loader ld(bundle, gptq_bundle.get(), uploader, w->heap, stream,
              cached.has_value() ? &(*cached) : nullptr);

    for (int l = 0; l < k_layers; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        w->layers[lu] = load_layer_impl(ld, l, policy);
        w->resolved_policy.wproj[lu] = w->layers[lu].wproj.format;
        w->resolved_policy.wo[lu] = w->layers[lu].wo.format;
        w->resolved_policy.w13_expert[lu] = w->layers[lu].experts.w13_format;
        w->resolved_policy.w2_expert[lu] = w->layers[lu].experts.w2_format;
    }

    {
        const std::vector<float> q = ld.host_f32(TensorRole::loop_cross_pass_queries);
        const std::vector<float> kv = ld.host_f32(TensorRole::loop_cross_pass_kv_queries);
        const std::size_t n = q.size() / (2 * k_hidden);
        SEPPIA_CHECK(n == k_loop_end - k_loop_start && kv.size() == q.size(),
                     "weights: cross-pass message queries shape mismatch");
        std::vector<float> mq(n * 4 * k_hidden);
        for (std::size_t i = 0; i < n; ++i) {
            const float* rows[4] = {
                &q[(2 * i) * k_hidden],
                &kv[(2 * i) * k_hidden],
                &kv[(2 * i + 1) * k_hidden],
                &q[(2 * i + 1) * k_hidden],
            };
            for (std::size_t j = 0; j < 4; ++j) {
                std::copy(rows[j], rows[j] + k_hidden, mq.begin() + (i * 4 + j) * k_hidden);
            }
        }
        w->message_queries = ld.upload_f32(mq);
    }

    const checkpoint::TensorInfo& emb = ld.require_role(TensorRole::embed);
    const std::size_t emb_row_bytes =
        is_float_storage(emb.storage)
            ? static_cast<std::size_t>(k_hidden) * (emb.storage == weights::Storage::f32 ? 4u : 2u)
            : [&] {
                  const auto rb = weights::storage_bytes(emb.storage, k_hidden, 1);
                  SEPPIA_CHECK(rb.has_value(), "weights: invalid embed block size");
                  return *rb;
              }();
    const int emb_rows = static_cast<int>(emb.bytes / emb_row_bytes);

    if (policy.is_embed_host) {
        const bool direct_copy = !is_float_storage(emb.storage) || emb.storage == weights::Storage::bf16;
        const weights::DenseFormat fmt =
            is_float_storage(emb.storage) ? weights::DenseFormat::bf16 : [&] {
                const auto f = storage_to_dense_format(emb.storage);
                SEPPIA_CHECK(f.has_value(), "weights: unsupported host embed format");
                return *f;
            }();
        const std::size_t map_bytes =
            direct_copy ? emb.bytes : static_cast<std::size_t>(emb_rows) * k_hidden * sizeof(uint16_t);
        auto mapped = cuda::try_map(map_bytes);
        if (!mapped) throw std::runtime_error("weights: insufficient host RAM for --embed-host");
        w->embed_host = std::move(*mapped);
        if (direct_copy) {
            uploader.read_host(w->embed_host.data(), emb.mapped, emb.file_offset, map_bytes,
                               emb.data);
        } else {
            const std::vector<float> fvals = bundle.read_f32(emb.name);
            auto* dst = static_cast<uint16_t*>(w->embed_host.data());
            for (std::size_t i = 0; i < fvals.size(); ++i) dst[i] = f32_to_bf16(fvals[i]);
        }
        w->embed = weights::Dense{w->embed_host.device_ptr(), nullptr, nullptr, nullptr,
                                  emb_rows, k_hidden, 0, fmt};
    } else {
        w->embed = ld.load_dense_single(TensorRole::embed, -1, emb_rows, k_hidden, policy.embed);
    }
    w->resolved_policy.embed = w->embed.format;

    w->embed_norm = ld.f32(TensorRole::embed_norm, -1, k_hidden);
    w->final_query = ld.f32(TensorRole::final_query, -1, k_hidden);
    w->final_norm = ld.f32(TensorRole::final_norm, -1, k_hidden);

    w->unembed = ld.load_dense_single(TensorRole::unembed, -1, k_logits_stride, k_hidden,
                                      policy.head, true);
    w->resolved_policy.head = w->unembed.format;

    ld.flush();
    uploader.drain();
    cuda::sync_setup(stream);
    ld.release_scratch();

    if (qc.enabled && !qc.dir.empty() && !cached.has_value() && !ld.quantized().empty()) {
        save_qcache(qc_path, qc_key, ld.quantized(), stream);
    }

    w->model_hash = compute_model_hash(bundle, w->resolved_policy);
    return w;
}

}
