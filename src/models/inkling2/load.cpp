#include "core/check.h"
#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "cuda/uploader.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "lora/fold_layout.h"
#include "lora/lora.h"
#include "models/common/loader.h"
#include "models/common/moe_lora.h"
#include "weights/nvfp4_reorder.h"
#include "weights/qcache.h"
#include "weights/layout.h"
#include "models/inkling2/internal.h"
#include "models/inkling2/names.h"
#include "models/inkling2/names.h"
#include "models/inkling2/probe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

constexpr int k_unembed_slice_rows = 16384;
constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{32} << 20;
constexpr double k_gib_bytes = 1024.0 * 1024.0 * 1024.0;

using seppia::weights::dequant_row_f32;
using seppia::weights::is_float_storage;

struct QuantizedRecord {
    TensorRole role = TensorRole::attn_wproj;
    int layer = -1;
    weights::Dense dense{};
};

struct LoadContext {
    models::Loader& ld;
    const ArchParams& arch;
    const weights::safetensors::Bundle* gptq = nullptr;
    const weights::qcache::Archive* qcache = nullptr;
    const lora::Stack* lora = nullptr;
    lora::FoldArena fold_arena;
    std::vector<std::byte> cold_raw;
    std::vector<QuantizedRecord> quantized;
    std::unordered_set<std::string> lora_applied;
    int lora_tensors = 0;
    std::size_t lora_bytes = 0;

    ~LoadContext() noexcept {
        if (fold_arena) cuda::drain_teardown(ld.stream());
    }

    bool has_lora(std::string_view key) const noexcept {
        return lora != nullptr && lora::active_linear(*lora, key) != nullptr;
    }

    void record_lora(std::string_view key, std::size_t bytes) {
        lora_applied.emplace(key);
        ++lora_tensors;
        lora_bytes += bytes;
    }

    const weights::checkpoint::TensorInfo* find_role(TensorRole role, int layer = -1) const {
        return find_tensor(ld.bundle(), role, layer, arch);
    }

    const weights::checkpoint::TensorInfo& require_role(TensorRole role, int layer = -1) const {
        return require_tensor(ld.bundle(), role, layer, arch);
    }

    std::vector<float> host_f32(TensorRole role, int layer = -1) const {
        return read_role_f32(ld.bundle(), role, layer, arch);
    }

    const float* f32(TensorRole role, int layer = -1, std::size_t expect_numel = 0) {
        const std::vector<float> vals = host_f32(role, layer);
        SEPPIA_CHECK(expect_numel == 0 || vals.size() == expect_numel,
                     "weights: f32 tensor numel mismatch");
        return ld.upload_f32(vals);
    }
};

weights::Dense alloc_row_quant(models::Loader& ld, weights::QuantFormat fmt, int rows, int cols) {
    SEPPIA_CHECK(fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::int8,
                 "weights: alloc_row_quant expects fp8 or int8");
    const auto dst = weights::row_quant_planes(rows, cols).bind(ld.heap());
    return weights::Dense{dst.data, dst.scales, nullptr, nullptr, rows, cols, 0, fmt};
}

void quantize_rows(const weights::Dense& dst, int row_begin, const void* src_bf16, int count,
                   Stream stream) {
    auto* q_dst = static_cast<uint8_t*>(const_cast<void*>(dst.data)) +
                  static_cast<std::size_t>(row_begin) * static_cast<std::size_t>(dst.cols);
    auto* s_dst = static_cast<float*>(const_cast<void*>(dst.scales)) + row_begin;
    if (dst.format == weights::QuantFormat::int8) {
        seppia::kernels::dense::quantize_int8_rows(src_bf16, count, dst.cols, q_dst, s_dst, stream);
    } else {
        seppia::kernels::dense::quantize_fp8_rows(src_bf16, count, dst.cols, q_dst, s_dst, stream);
    }
}

void upload_bf16_slice(models::Loader& ld, const weights::checkpoint::TensorInfo& t, void* dst_dev,
                       int rows, int cols, int first_row = 0) {
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(uint16_t);
    if (t.storage == weights::Storage::bf16) {
        const std::size_t off = static_cast<std::size_t>(first_row) * row_bytes;
        const std::size_t len = static_cast<std::size_t>(rows) * row_bytes;
        const cuda::UploadSlice sl{t.mapped, t.file_offset + off, len, dst_dev,
                                   t.mapped ? nullptr : (t.data ? (t.data + off) : nullptr)};
        ld.uploader().upload(std::span<const cuda::UploadSlice>(&sl, 1), ld.stream());
        return;
    }
    const std::vector<float> all = weights::read_tensor_f32(ld.bundle(), t);
    const std::size_t start = static_cast<std::size_t>(first_row) * static_cast<std::size_t>(cols);
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    SEPPIA_CHECK(start + count <= all.size(), "weights: bf16 row slice out of range");
    std::vector<uint16_t> bf16(count);
    for (std::size_t i = 0; i < count; ++i) bf16[i] = f32_to_bf16(all[start + i]);
    const cuda::UploadSlice sl{nullptr, 0, count * sizeof(uint16_t), dst_dev,
                               reinterpret_cast<const std::byte*>(bf16.data())};
    ld.uploader().upload(std::span<const cuda::UploadSlice>(&sl, 1), ld.stream());
}

void upload_f32_as_bf16_to(models::Loader& ld, std::span<const float> vals, void* dst_dev) {
    std::vector<uint16_t> bf16(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) bf16[i] = f32_to_bf16(vals[i]);
    const cuda::UploadSlice sl{nullptr, 0, bf16.size() * sizeof(uint16_t), dst_dev,
                               reinterpret_cast<const std::byte*>(bf16.data())};
    ld.uploader().upload(std::span<const cuda::UploadSlice>(&sl, 1), ld.stream());
}

void fold_bf16_slice(void* dst_bf16, int slice_rows, int cols,
                     std::span<const lora::Factors> factors, int row_begin, void* scratch,
                     std::size_t scratch_bytes, Stream stream) {
    bool needs_slice = (row_begin > 0);
    if (!needs_slice) {
        for (const lora::Factors& f : factors) {
            if (f.row_offset + f.out_rows > slice_rows) {
                needs_slice = true;
                break;
            }
        }
    }
    if (needs_slice) {
        std::vector<lora::Factors> sub;
        SEPPIA_CHECK(lora::try_slice_factors(factors, row_begin, slice_rows, sub),
                     "inkling2 load: non-sliceable LoRA adapter exceeds destination rows");
        if (!sub.empty()) {
            lora::fold_bf16(dst_bf16, slice_rows, cols, sub, stream, scratch, scratch_bytes);
        }
        return;
    }
    lora::fold_bf16(dst_bf16, slice_rows, cols, factors, stream, scratch, scratch_bytes);
}

void fold_device_bf16_bound(LoadContext& ctx, std::string_view key, void* dst_bf16, int rows,
                            int cols, void* factors_buf, void* scratch_buf,
                            std::size_t scratch_bytes) {
    const std::vector<lora::Factors> factors = lora::read_factors(
        *ctx.lora, key, factors_buf, ctx.ld.stream(), &ctx.ld.uploader());
    fold_bf16_slice(dst_bf16, rows, cols, factors, 0, scratch_buf, scratch_bytes,
                    ctx.ld.stream());
    ctx.record_lora(key, static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) *
                             sizeof(uint16_t));
}

void fold_device_bf16(LoadContext& ctx, std::string_view key, void* dst_bf16, int rows, int cols) {
    const std::size_t fac_b = lora::factor_bytes(*ctx.lora, key);
    const lora::FoldLayout fl{
        .factor_bytes = std::max<std::size_t>(fac_b, 256u),
        .scratch_bytes = k_lora_fold_scratch_bytes,
    };
    const auto bufs = ctx.fold_arena.bind(fl, ctx.ld.stream());
    fold_device_bf16_bound(ctx, key, dst_bf16, rows, cols, bufs.factors, bufs.scratch,
                           fl.scratch_bytes);
    ctx.fold_arena.finish(fl, models::Loader::k_quant_stage_cap_bytes, ctx.ld.stream());
}

std::size_t quant_raw_stage_bytes(const weights::checkpoint::TensorInfo& t, weights::QuantFormat fmt,
                                  std::size_t row_bytes, int rows, int cols) {
    if (t.storage == weights::Storage::nvfp4_ggml) {
        const auto ch = weights::nvfp4_chunk(rows, cols);
        return weights::DensePlanes{ch.codes, ch.scales}.reserved_bytes();
    }
    const std::size_t q_bytes = static_cast<std::size_t>(rows) * row_bytes;
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t raw_a = math::align_up(q_bytes, std::size_t{256});
    const std::size_t split_a =
        (fmt == weights::QuantFormat::q8_0)
            ? math::align_up(elems + (elems / 32u) * sizeof(uint16_t), std::size_t{256})
            : 0u;
    return raw_a + split_a;
}

void dequant_quant_rows_to_bf16(LoadContext& ctx, const weights::checkpoint::TensorInfo& t,
                                weights::QuantFormat fmt, std::size_t row_bytes, void* dst_bf16,
                                int first_row, int rows, int cols,
                                const lora::FoldLayout::Buffers& bufs) {
    if (t.storage == weights::Storage::nvfp4_ggml) {
        models::dequant_gguf_nvfp4_rows_to_bf16(
            ctx.ld.bundle(), t, first_row, rows, cols, bufs.raw, dst_bf16, ctx.ld.uploader(),
            ctx.ld.stream(), ctx.cold_raw);
        return;
    }
    const std::size_t q_off = static_cast<std::size_t>(first_row) * row_bytes;
    const std::size_t q_bytes = static_cast<std::size_t>(rows) * row_bytes;
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t raw_a = math::align_up(q_bytes, std::size_t{256});
    const std::size_t split_a =
        (fmt == weights::QuantFormat::q8_0)
            ? math::align_up(elems + (elems / 32u) * sizeof(uint16_t), std::size_t{256})
            : 0u;
    std::byte* raw_base = bufs.source(raw_a + split_a);
    const cuda::UploadSlice sl{t.mapped, t.file_offset + q_off, q_bytes, raw_base,
                               t.mapped ? nullptr : (t.data ? (t.data + q_off) : nullptr)};
    ctx.ld.uploader().upload(std::span<const cuda::UploadSlice>(&sl, 1), ctx.ld.stream());
    weights::Dense src{raw_base, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    if (fmt == weights::QuantFormat::q8_0) {
        const std::size_t n_blk = elems / 32u;
        SEPPIA_CHECK(q_bytes == n_blk * 34u, "inkling2 load: q8_0 LoRA base size mismatch");
        std::byte* qs = raw_base + raw_a;
        seppia::kernels::dense::split_q8_0(raw_base, n_blk, qs, qs + elems, ctx.ld.stream());
        src = weights::Dense{qs, qs + elems, nullptr, nullptr, rows, cols, 0,
                             weights::QuantFormat::q8_0};
    }
    seppia::kernels::dense::dequant_rows(src, dst_bf16, ctx.ld.stream());
}

std::optional<weights::Dense> try_load_cached(LoadContext& ctx, TensorRole role, int layer,
                                              int rows, int cols, weights::QuantFormat req_fmt) {
    if (ctx.qcache == nullptr) return std::nullopt;
    const weights::qcache::EntryView* entry = ctx.qcache->find(static_cast<uint32_t>(role), layer);
    if (entry == nullptr || entry->format != req_fmt || entry->rows != rows ||
        entry->cols != cols) {
        return std::nullopt;
    }
    weights::Dense d = alloc_row_quant(ctx.ld, req_fmt, rows, cols);
    const os::MappedFile* qf = ctx.qcache->mapped_file();
    const std::array<cuda::UploadSlice, 2> slices{{
        {qf, entry->data_offset_bytes, entry->data_bytes, const_cast<void*>(d.data),
         qf ? nullptr : entry->data},
        {qf, entry->scales_offset_bytes, entry->scales_bytes, const_cast<void*>(d.scales),
         qf ? nullptr : entry->scales},
    }};
    ctx.ld.uploader().upload(slices, ctx.ld.stream());
    return d;
}

std::optional<weights::Dense> try_load_gptq(LoadContext& ctx, TensorRole role, int layer, int rows,
                                            int cols) {
    if (ctx.gptq == nullptr) return std::nullopt;
    const GptqNames names = gptq_names(role, layer, ctx.arch);
    const weights::safetensors::Entry qw = ctx.gptq->find(names.qweight);
    if (!qw) return std::nullopt;
    const weights::safetensors::Entry sc = ctx.gptq->require(names.scales);
    const weights::safetensors::Entry zr = ctx.gptq->find(names.qzeros);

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
    SEPPIA_CHECK(copy_rows >= (role == TensorRole::unembed ? ctx.arch.vocab_unpadded : rows),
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
        const std::vector<float> fsc = ctx.gptq->read_f32(names.scales);
        for (int r = 0; r < copy_rows; ++r) {
            for (int g = 0; g < groups; ++g) {
                const float val = sc_transposed ? fsc[static_cast<std::size_t>(g) * src_rows + r]
                                                : fsc[static_cast<std::size_t>(r) * groups + g];
                out_sc[static_cast<std::size_t>(r) * groups + g] = f32_to_f16(val);
            }
        }
    }

    void* d_qw = ctx.ld.heap().alloc(out_qw.size() * sizeof(uint32_t), 256);
    void* d_sc = ctx.ld.heap().alloc(out_sc.size() * sizeof(uint16_t), 256);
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
        if (zr_st == weights::Storage::u8 && zr->shape.size() == 2 && zr->shape[0] == src_rows &&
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
        d_zr = ctx.ld.heap().alloc(out_zr.size(), 256);
        gptq_slices.push_back(cuda::UploadSlice{nullptr, 0, out_zr.size(), d_zr,
                                                reinterpret_cast<const std::byte*>(out_zr.data())});
    }
    ctx.ld.uploader().upload(gptq_slices, ctx.ld.stream());
    return weights::Dense{d_qw, d_sc, d_zr, nullptr, rows, cols, 128, weights::QuantFormat::int4};
}

weights::Dense load_dense_single(LoadContext& ctx, TensorRole role, int layer, int rows, int cols,
                                 weights::QuantFormat req_fmt, bool pad_unembed = false) {
    const std::string lora_key = canonical_name(role, layer, ctx.arch);
    const bool use_lora = ctx.has_lora(lora_key);
    if (use_lora) {
        SEPPIA_CHECK(ctx.gptq == nullptr,
                     "inkling2 load: LoRA fold is unsupported with quant_override_dir");
    } else if (auto gptq = try_load_gptq(ctx, role, layer, rows, cols)) {
        return *gptq;
    }
    SEPPIA_CHECK(req_fmt != weights::QuantFormat::int4,
                 "weights: QuantFormat::int4 requires quant_override_dir tensor");

    const weights::checkpoint::TensorInfo& t = ctx.require_role(role, layer);
    const bool quant =
        (req_fmt == weights::QuantFormat::fp8 || req_fmt == weights::QuantFormat::int8);

    if (!is_float_storage(t.storage)) {
        const bool is_nvfp4_ggml = (t.storage == weights::Storage::nvfp4_ggml);
        const auto fmt =
            is_nvfp4_ggml ? std::optional<weights::QuantFormat>{weights::QuantFormat::nvfp4}
                          : weights::storage_to_quant_format(t.storage);
        SEPPIA_CHECK(fmt.has_value(), "weights: unsupported dense storage format");
        const auto need_row = weights::storage_bytes(t.storage, static_cast<std::size_t>(cols), 1);
        SEPPIA_CHECK(need_row.has_value(), "weights: cols incompatible with block format");
        const std::size_t src_rows = t.bytes / *need_row;
        const std::size_t copy_rows =
            std::min<std::size_t>(static_cast<std::size_t>(rows), src_rows);
        SEPPIA_CHECK(copy_rows >= static_cast<std::size_t>(pad_unembed ? ctx.arch.vocab_unpadded
                                                                       : rows),
                     "weights: quantized dense matrix has too few rows");
        if (!use_lora) {
            if (copy_rows == static_cast<std::size_t>(rows) &&
                src_rows == static_cast<std::size_t>(rows) && !is_nvfp4_ggml &&
                t.storage != weights::Storage::q8_0) {
                return ctx.ld.load_dense(
                    t.name, rows, cols,
                    DenseLoadConfig{.force_fmt = req_fmt,
                                    .allow_s8tc = false,
                                    .allow_fp8_repack = false,
                                    .allow_exl3 = false});
            }
            if (is_nvfp4_ggml) {
                return models::upload_gguf_nvfp4_dense(
                    ctx.ld.bundle(), t, rows, cols, ctx.ld.heap(), ctx.ld.uploader(),
                    ctx.ld.stream(), ctx.cold_raw, static_cast<int>(copy_rows));
            }
            const std::size_t dst_bytes = static_cast<std::size_t>(rows) * *need_row;
            void* d = ctx.ld.heap().alloc(dst_bytes, 256);
            if (copy_rows < static_cast<std::size_t>(rows)) {
                CUDA_CHECK(cudaMemsetAsync(d, 0, dst_bytes, ctx.ld.stream()));
            }
            ctx.ld.queue_slice(t, d, 0, copy_rows * *need_row);
            return weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
        }

        const int copy_n = static_cast<int>(copy_rows);
        const int chunk_rows = pad_unembed ? std::min(k_unembed_slice_rows, copy_n) : copy_n;
        const lora::FoldLayout fl{
            .factor_bytes =
                std::max<std::size_t>(lora::factor_bytes(*ctx.lora, lora_key),
                                      256u),
            .scratch_bytes = k_lora_fold_scratch_bytes,
            .bf16_bytes = quant ? static_cast<std::size_t>(chunk_rows) *
                                      static_cast<std::size_t>(cols) * sizeof(uint16_t)
                                : 0u,
            .raw_bytes = quant_raw_stage_bytes(t, *fmt, *need_row, chunk_rows, cols),
        };
        const auto bufs = ctx.fold_arena.bind(fl, ctx.ld.stream());
        const std::vector<lora::Factors> factors =
            lora::read_factors(*ctx.lora, lora_key, bufs.factors,
                               ctx.ld.stream(), &ctx.ld.uploader());

        weights::Dense out{};
        if (quant) {
            out = alloc_row_quant(ctx.ld, req_fmt, rows, cols);
            if (copy_n < rows) {
                CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(out.data), 0,
                                           static_cast<std::size_t>(rows) * cols, ctx.ld.stream()));
                CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(out.scales), 0,
                                           static_cast<std::size_t>(rows) * sizeof(float),
                                           ctx.ld.stream()));
            }
            for (int r = 0; r < copy_n; r += chunk_rows) {
                const int n = std::min(chunk_rows, copy_n - r);
                dequant_quant_rows_to_bf16(ctx, t, *fmt, *need_row, bufs.bf16, r, n, cols, bufs);
                fold_bf16_slice(bufs.bf16, n, cols, factors, r, bufs.scratch, fl.scratch_bytes,
                                ctx.ld.stream());
                quantize_rows(out, r, bufs.bf16, n, ctx.ld.stream());
            }
            ctx.record_lora(lora_key, static_cast<std::size_t>(rows) * cols +
                                          static_cast<std::size_t>(rows) * sizeof(float));
        } else {
            const std::size_t dst_bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
            void* d = ctx.ld.heap().alloc(dst_bytes, 256);
            if (copy_n < rows) CUDA_CHECK(cudaMemsetAsync(d, 0, dst_bytes, ctx.ld.stream()));
            for (int r = 0; r < copy_n; r += chunk_rows) {
                const int n = std::min(chunk_rows, copy_n - r);
                auto* dst_chunk = static_cast<std::byte*>(d) +
                                  static_cast<std::size_t>(r) * cols * sizeof(uint16_t);
                dequant_quant_rows_to_bf16(ctx, t, *fmt, *need_row, dst_chunk, r, n, cols, bufs);
                fold_bf16_slice(dst_chunk, n, cols, factors, r, bufs.scratch, fl.scratch_bytes,
                                ctx.ld.stream());
            }
            ctx.record_lora(lora_key, dst_bytes);
            out = weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0,
                                 weights::QuantFormat::bf16};
        }
        ctx.fold_arena.finish(fl, models::Loader::k_quant_stage_cap_bytes, ctx.ld.stream());
        return out;
    }

    if (quant && !use_lora) {
        if (auto hit = try_load_cached(ctx, role, layer, rows, cols, req_fmt)) return *hit;
    }
    const std::size_t src_row_bytes =
        static_cast<std::size_t>(cols) * (t.storage == weights::Storage::f32 ? 4u : 2u);
    const int src_rows = static_cast<int>(t.bytes / src_row_bytes);
    const int copy_rows = std::min(rows, src_rows);

    if (!use_lora && !pad_unembed && copy_rows == rows && src_rows == rows) {
        weights::Dense d = ctx.ld.load_dense(
            t.name, rows, cols,
            DenseLoadConfig{.force_fmt = req_fmt,
                            .allow_s8tc = false,
                            .allow_fp8_repack = false,
                            .allow_exl3 = false});
        if (quant) ctx.quantized.push_back(QuantizedRecord{role, layer, d});
        return d;
    }

    const int chunk_rows = (pad_unembed && quant) ? std::min(k_unembed_slice_rows, copy_rows)
                                                  : rows;
    const lora::FoldLayout fl{
        .factor_bytes =
            use_lora ? std::max<std::size_t>(
                           lora::factor_bytes(*ctx.lora, lora_key), 256u)
                     : 0u,
        .scratch_bytes = use_lora ? k_lora_fold_scratch_bytes : 0u,
        .bf16_bytes = quant ? static_cast<std::size_t>(chunk_rows) *
                                  static_cast<std::size_t>(cols) * sizeof(uint16_t)
                            : 0u,
    };
    const auto bufs =
        (fl.bytes() > 0) ? ctx.fold_arena.bind(fl, ctx.ld.stream()) : lora::FoldLayout::Buffers{};
    std::vector<lora::Factors> factors;
    if (use_lora) {
        factors = lora::read_factors(*ctx.lora, lora_key, bufs.factors,
                                     ctx.ld.stream(), &ctx.ld.uploader());
    }

    weights::Dense out{};
    if (quant) {
        out = alloc_row_quant(ctx.ld, req_fmt, rows, cols);
        if (copy_rows < rows) {
            CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(out.data), 0,
                                       static_cast<std::size_t>(rows) * cols, ctx.ld.stream()));
            CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(out.scales), 0,
                                       static_cast<std::size_t>(rows) * sizeof(float),
                                       ctx.ld.stream()));
        }
        for (int r = 0; r < copy_rows; r += chunk_rows) {
            const int n = std::min(chunk_rows, copy_rows - r);
            upload_bf16_slice(ctx.ld, t, bufs.bf16, n, cols, r);
            if (use_lora) {
                fold_bf16_slice(bufs.bf16, n, cols, factors, r, bufs.scratch, fl.scratch_bytes,
                                ctx.ld.stream());
            }
            quantize_rows(out, r, bufs.bf16, n, ctx.ld.stream());
        }
        if (use_lora) {
            ctx.record_lora(lora_key, static_cast<std::size_t>(rows) * cols +
                                          static_cast<std::size_t>(rows) * sizeof(float));
        } else {
            ctx.quantized.push_back(QuantizedRecord{role, layer, out});
        }
    } else {
        const std::size_t dst_bytes =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
        void* d = ctx.ld.heap().alloc(dst_bytes, 256);
        if (copy_rows < rows) CUDA_CHECK(cudaMemsetAsync(d, 0, dst_bytes, ctx.ld.stream()));
        upload_bf16_slice(ctx.ld, t, d, copy_rows, cols, 0);
        if (use_lora) {
            fold_bf16_slice(d, copy_rows, cols, factors, 0, bufs.scratch, fl.scratch_bytes,
                            ctx.ld.stream());
            ctx.record_lora(lora_key, dst_bytes);
        }
        out = weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0,
                             weights::QuantFormat::bf16};
    }
    if (fl.bytes() > 0) {
        ctx.fold_arena.finish(fl, models::Loader::k_quant_stage_cap_bytes, ctx.ld.stream());
    }
    return out;
}

weights::Dense load_wproj(LoadContext& ctx, int layer, bool full, weights::QuantFormat req_fmt) {
    const int r_rows = ctx.arch.proj_rows(full);
    const int h = ctx.arch.hidden;
    const std::string lora_key = canonical_name(TensorRole::attn_wproj, layer, ctx.arch);
    const bool use_lora = ctx.has_lora(lora_key);
    if (use_lora) {
        SEPPIA_CHECK(ctx.gptq == nullptr,
                     "inkling2 load: LoRA fold is unsupported with quant_override_dir");
    } else if (auto gptq = try_load_gptq(ctx, TensorRole::attn_wproj, layer, r_rows, h)) {
        return *gptq;
    }
    if (ctx.ld.is_gguf() && ctx.find_role(TensorRole::attn_wproj, layer) != nullptr) {
        return load_dense_single(ctx, TensorRole::attn_wproj, layer, r_rows, h, req_fmt);
    }

    static constexpr std::array<TensorRole, k_num_segs> k_seg_roles = {
        TensorRole::attn_wq,     TensorRole::attn_wgate, TensorRole::attn_wr,
        TensorRole::attn_wsink,  TensorRole::attn_wk,    TensorRole::attn_wv,
        TensorRole::attn_wk_dyn, TensorRole::attn_wv_dyn,
    };
    const int nseg = num_segs(full);
    std::array<const weights::checkpoint::TensorInfo*, k_num_segs> segs{};
    std::array<StackedPart, k_num_segs> stacked{};
    for (int s = 0; s < nseg; ++s) {
        const auto su = static_cast<std::size_t>(s);
        segs[su] = &ctx.require_role(k_seg_roles[su], layer);
        stacked[su] = StackedPart{segs[su]->name, ctx.arch.seg_rows[su]};
    }
    const auto seg_span =
        std::span<const weights::checkpoint::TensorInfo* const>(segs.data(), static_cast<std::size_t>(nseg));
    const auto part_span =
        std::span<const StackedPart>(stacked.data(), static_cast<std::size_t>(nseg));

    const bool quant =
        (req_fmt == weights::QuantFormat::fp8 || req_fmt == weights::QuantFormat::int8);
    if (!use_lora && can_fuse_wproj_segments(ctx.ld.bundle(), seg_span)) {
        const weights::Storage first_st = segs[0]->storage;
        if (first_st != weights::Storage::q8_0 && first_st != weights::Storage::nvfp4_ggml) {
            weights::Dense fused = ctx.ld.load_dense_stacked(
                part_span, h,
                DenseLoadConfig{.force_fmt = req_fmt,
                                .allow_s8tc = false,
                                .allow_fp8_repack = false,
                                .allow_exl3 = false});
            if (fused.data != nullptr) return fused;
        }
        if (first_st == weights::Storage::nvfp4_ggml) {
            std::array<models::TensorUploadPart, k_num_segs> parts{};
            for (int s = 0; s < nseg; ++s) {
                const auto su = static_cast<std::size_t>(s);
                parts[su] = models::TensorUploadPart{segs[su], ctx.arch.seg_rows[su]};
            }
            return models::upload_gguf_nvfp4_dense_parts(
                ctx.ld.bundle(),
                std::span<const models::TensorUploadPart>(parts.data(),
                                                         static_cast<std::size_t>(nseg)),
                r_rows, h, ctx.ld.heap(), ctx.ld.uploader(), ctx.ld.stream(), ctx.cold_raw);
        }
        const auto fmt = weights::storage_to_quant_format(first_st);
        SEPPIA_CHECK(fmt.has_value(), "weights: unsupported wproj segment format");
        const auto row_b = weights::storage_bytes(first_st, static_cast<std::size_t>(h), 1);
        SEPPIA_CHECK(row_b.has_value(), "weights: invalid wproj row bytes");
        void* dst = ctx.ld.heap().alloc(static_cast<std::size_t>(r_rows) * *row_b, 256);
        for (int s = 0; s < nseg; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const std::size_t expected = static_cast<std::size_t>(ctx.arch.seg_rows[su]) * *row_b;
            SEPPIA_CHECK(segs[su]->bytes == expected, "weights: wproj segment size mismatch");
            ctx.ld.queue_slice(*segs[su], static_cast<std::byte*>(dst) +
                                              static_cast<std::size_t>(ctx.arch.seg_begin[su]) *
                                                  *row_b);
        }
        return weights::Dense{dst, nullptr, nullptr, nullptr, r_rows, h, 0, *fmt};
    }

    if (quant && !use_lora) {
        if (auto hit = try_load_cached(ctx, TensorRole::attn_wproj, layer, r_rows, h, req_fmt)) {
            return *hit;
        }
    }
    if (!use_lora && ctx.ld.can_stack_float(part_span)) {
        weights::Dense d = ctx.ld.load_dense_stacked(
            part_span, h,
            DenseLoadConfig{.force_fmt = req_fmt,
                            .allow_s8tc = false,
                            .allow_fp8_repack = false,
                            .allow_exl3 = false});
        if (quant) ctx.quantized.push_back(QuantizedRecord{TensorRole::attn_wproj, layer, d});
        return d;
    }

    const std::size_t bf16_bytes =
        static_cast<std::size_t>(r_rows) * static_cast<std::size_t>(h) * sizeof(uint16_t);
    const lora::FoldLayout fl{
        .factor_bytes =
            use_lora ? std::max<std::size_t>(
                           lora::factor_bytes(*ctx.lora, lora_key), 256u)
                     : 0u,
        .scratch_bytes = use_lora ? k_lora_fold_scratch_bytes : 0u,
        .bf16_bytes = quant ? bf16_bytes : 0u,
    };
    const auto bufs =
        (fl.bytes() > 0) ? ctx.fold_arena.bind(fl, ctx.ld.stream()) : lora::FoldLayout::Buffers{};
    void* bf16_dst = quant ? bufs.bf16 : ctx.ld.heap().alloc(bf16_bytes, 256);

    for (int s = 0; s < nseg; ++s) {
        const auto su = static_cast<std::size_t>(s);
        void* row_dst = static_cast<std::byte*>(bf16_dst) +
                        static_cast<std::size_t>(ctx.arch.seg_begin[su]) *
                            static_cast<std::size_t>(h) * sizeof(uint16_t);
        if (is_float_storage(segs[su]->storage)) {
            upload_bf16_slice(ctx.ld, *segs[su], row_dst, ctx.arch.seg_rows[su], h, 0);
        } else {
            const auto row_b =
                weights::storage_bytes(segs[su]->storage, static_cast<std::size_t>(h), 1);
            SEPPIA_CHECK(row_b.has_value(), "weights: mixed wproj block format error");
            SEPPIA_CHECK(segs[su]->data != nullptr &&
                             segs[su]->bytes ==
                                 static_cast<std::size_t>(ctx.arch.seg_rows[su]) * *row_b,
                         "weights: mixed wproj segment size mismatch");
            const float gsc =
                segs[su]->storage == weights::Storage::nvfp4_ggml
                    ? weights::read_gguf_nvfp4_dense_scale(ctx.ld.bundle(), segs[su]->name)
                    : 1.0f;
            const void* raw_seg =
                models::read_cold_tensor(*segs[su], ctx.cold_raw, ctx.ld.uploader());
            std::vector<float> tmp_f32(static_cast<std::size_t>(h));
            std::vector<uint16_t> tmp_bf16(static_cast<std::size_t>(ctx.arch.seg_rows[su]) *
                                           static_cast<std::size_t>(h));
            for (int r = 0; r < ctx.arch.seg_rows[su]; ++r) {
                dequant_row_f32(segs[su]->storage,
                                static_cast<const uint8_t*>(raw_seg) +
                                    static_cast<std::size_t>(r) * *row_b,
                                h, tmp_f32.data(), gsc);
                for (int c = 0; c < h; ++c) {
                    tmp_bf16[static_cast<std::size_t>(r) * static_cast<std::size_t>(h) +
                             static_cast<std::size_t>(c)] =
                        f32_to_bf16(tmp_f32[static_cast<std::size_t>(c)]);
                }
            }
            const cuda::UploadSlice sl{nullptr, 0, tmp_bf16.size() * sizeof(uint16_t), row_dst,
                                       reinterpret_cast<const std::byte*>(tmp_bf16.data())};
            ctx.ld.uploader().upload(std::span<const cuda::UploadSlice>(&sl, 1), ctx.ld.stream());
        }
    }

    if (use_lora) {
        const std::vector<lora::Factors> factors =
            lora::read_factors(*ctx.lora, lora_key, bufs.factors,
                               ctx.ld.stream(), &ctx.ld.uploader());
        fold_bf16_slice(bf16_dst, r_rows, h, factors, 0, bufs.scratch, fl.scratch_bytes,
                        ctx.ld.stream());
    }

    weights::Dense out{};
    if (quant) {
        out = alloc_row_quant(ctx.ld, req_fmt, r_rows, h);
        quantize_rows(out, 0, bf16_dst, r_rows, ctx.ld.stream());
        if (use_lora) {
            ctx.record_lora(lora_key,
                            static_cast<std::size_t>(r_rows) * static_cast<std::size_t>(h) +
                                static_cast<std::size_t>(r_rows) * sizeof(float));
        } else {
            ctx.quantized.push_back(QuantizedRecord{TensorRole::attn_wproj, layer, out});
        }
    } else {
        if (use_lora) ctx.record_lora(lora_key, bf16_bytes);
        out = weights::Dense{bf16_dst, nullptr, nullptr, nullptr, r_rows, h, 0,
                             weights::QuantFormat::bf16};
    }
    if (fl.bytes() > 0) {
        ctx.fold_arena.finish(fl, models::Loader::k_quant_stage_cap_bytes, ctx.ld.stream());
    }
    return out;
}

weights::Dense load_gate_matrix(LoadContext& ctx, std::span<const float> vals, int rows, int cols,
                                weights::QuantFormat fmt, std::span<const TensorRole> lora_roles,
                                int layer) {
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    SEPPIA_CHECK(vals.size() == elems, "weights: gate matrix numel mismatch");
    SEPPIA_CHECK(!lora_roles.empty() && rows % static_cast<int>(lora_roles.size()) == 0,
                 "weights: gate matrix lora_roles mismatch");
    const bool quant = (fmt == weights::QuantFormat::int8 || fmt == weights::QuantFormat::fp8);
    const std::size_t bf16_bytes = elems * sizeof(uint16_t);
    std::size_t max_fac_bytes = 0;
    for (TensorRole role : lora_roles) {
        const std::string key = canonical_name(role, layer, ctx.arch);
        if (ctx.has_lora(key)) {
            max_fac_bytes = std::max(
                max_fac_bytes, std::max<std::size_t>(lora::factor_bytes(*ctx.lora, key), 256u));
        }
    }
    const lora::FoldLayout fl{
        .factor_bytes = max_fac_bytes,
        .scratch_bytes = max_fac_bytes > 0 ? k_lora_fold_scratch_bytes : 0u,
        .bf16_bytes = quant ? bf16_bytes : 0u,
    };
    const auto bufs =
        fl.bytes() > 0 ? ctx.fold_arena.bind(fl, ctx.ld.stream()) : lora::FoldLayout::Buffers{};
    void* bf16_ptr = quant ? bufs.bf16 : ctx.ld.heap().alloc(bf16_bytes, 256);
    upload_f32_as_bf16_to(ctx.ld, vals, bf16_ptr);

    const int part_rows = rows / static_cast<int>(lora_roles.size());
    const std::size_t part_elems =
        static_cast<std::size_t>(part_rows) * static_cast<std::size_t>(cols);
    for (std::size_t g = 0; g < lora_roles.size(); ++g) {
        const std::string key = canonical_name(lora_roles[g], layer, ctx.arch);
        if (!ctx.has_lora(key)) continue;
        fold_device_bf16_bound(ctx, key, static_cast<uint16_t*>(bf16_ptr) + g * part_elems,
                               part_rows, cols, bufs.factors, bufs.scratch, fl.scratch_bytes);
    }

    if (quant) {
        weights::Dense d = alloc_row_quant(ctx.ld, fmt, rows, cols);
        quantize_rows(d, 0, bf16_ptr, rows, ctx.ld.stream());
        ctx.fold_arena.finish(fl, models::Loader::k_quant_stage_cap_bytes, ctx.ld.stream());
        return d;
    }
    if (fl.bytes() > 0) {
        ctx.fold_arena.finish(fl, models::Loader::k_quant_stage_cap_bytes, ctx.ld.stream());
    }
    return weights::Dense{bf16_ptr, nullptr, nullptr, nullptr, rows, cols, 0,
                          weights::QuantFormat::bf16};
}

weights::Expert load_experts(LoadContext& ctx, int layer) {
    if (ctx.ld.is_gguf()) {
        weights::Expert ex = ctx.ld.load_moe_experts(MoeLoadSpec{
            .layer = layer,
            .num_experts = ctx.arch.experts,
            .inter = ctx.arch.inter,
            .hidden = ctx.arch.hidden,
            .allow_exl3 = false,
        });
        const weights::checkpoint::TensorInfo& w13 = ctx.require_role(TensorRole::experts_w13, layer);
        const weights::checkpoint::TensorInfo& w2 = ctx.require_role(TensorRole::experts_w2, layer);
        if (ex.w13_factor == nullptr &&
            ctx.ld.bundle().contains(gguf_scale_name(w13.name))) {
            ex.w13_factor = ctx.ld.upload_f32(weights::read_gguf_nvfp4_expert_scales(
                ctx.ld.bundle(), w13.name, ctx.arch.experts, false));
        }
        if (ex.w2_factor == nullptr && ctx.ld.bundle().contains(gguf_scale_name(w2.name))) {
            ex.w2_factor = ctx.ld.upload_f32(weights::read_gguf_nvfp4_expert_scales(
                ctx.ld.bundle(), w2.name, ctx.arch.experts, false));
        }
        return ex;
    }

    weights::Expert ex{};
    const weights::checkpoint::TensorInfo& w13 = ctx.require_role(TensorRole::experts_w13, layer);
    const weights::checkpoint::TensorInfo& w2 = ctx.require_role(TensorRole::experts_w2, layer);
    const weights::checkpoint::TensorInfo& w13_sc = ctx.require_role(TensorRole::experts_w13_scale, layer);
    const weights::checkpoint::TensorInfo& w2_sc = ctx.require_role(TensorRole::experts_w2_scale, layer);
    const bool is_nvfp4 =
        (w13.storage == weights::Storage::u8 && w13_sc.storage == weights::Storage::fp8_e4m3);
    const bool is_mxfp8 = (w13.storage == weights::Storage::fp8_e4m3 &&
                           weights::is_e8m0_scale_storage(w13_sc.storage));
    SEPPIA_CHECK(is_nvfp4 || is_mxfp8, "weights: unsupported safetensors expert format");
    const weights::QuantFormat fmt =
        is_nvfp4 ? weights::QuantFormat::nvfp4 : weights::QuantFormat::mxfp8;
    ex.w13_format = fmt;
    ex.w2_format = fmt;
    ex.gate_up = weights::GateUpLayout::interleaved;
    ex.w13 = ctx.ld.raw_upload(w13);
    ex.w13_scale = ctx.ld.raw_upload(w13_sc);
    ex.w2 = ctx.ld.raw_upload(w2);
    ex.w2_scale = ctx.ld.raw_upload(w2_sc);

    if (is_nvfp4) {
        const int n_exp = ctx.arch.experts;
        auto make_factor = [&](TensorRole amax_role, TensorRole denom_role) {
            const std::vector<float> amax = ctx.host_f32(amax_role, layer);
            const std::vector<float> den = ctx.host_f32(denom_role, layer);
            SEPPIA_CHECK(amax.size() == static_cast<std::size_t>(n_exp) &&
                             (den.size() == 1 || den.size() == static_cast<std::size_t>(n_exp)),
                         "weights: nvfp4 factor size mismatch");
            std::vector<float> fac(static_cast<std::size_t>(n_exp));
            for (int i = 0; i < n_exp; ++i) {
                fac[static_cast<std::size_t>(i)] =
                    amax[static_cast<std::size_t>(i)] /
                    den[den.size() == 1 ? 0 : static_cast<std::size_t>(i)];
            }
            return ctx.ld.upload_f32(fac);
        };
        ex.w13_factor = make_factor(TensorRole::experts_w13_amax,
                                    TensorRole::experts_w13_outer_scale_denom);
        ex.w2_factor =
            make_factor(TensorRole::experts_w2_amax, TensorRole::experts_w2_outer_scale_denom);
    }
    return ex;
}

seppia::kernels::moe::ExpertLora load_experts_lora(LoadContext& ctx, int layer) {
    seppia::kernels::moe::ExpertLora out{};
    if (ctx.lora == nullptr) return out;
    auto alloc_dev = [&](std::size_t bytes) -> void* { return ctx.ld.heap().alloc(bytes, 256); };
    auto on_applied = [&](std::string_view key, std::size_t bytes) { ctx.record_lora(key, bytes); };
    models::load_expert_lora_proj(*ctx.lora, lora_expert_key(layer, "w1"), ctx.arch.inter, out.w1,
                                 out.n_w1, alloc_dev, ctx.ld.stream(), &ctx.ld.uploader(),
                                 on_applied, "inkling2 load");
    models::load_expert_lora_proj(*ctx.lora, lora_expert_key(layer, "w3"), ctx.arch.inter, out.w3,
                                 out.n_w3, alloc_dev, ctx.ld.stream(), &ctx.ld.uploader(),
                                 on_applied, "inkling2 load");
    models::load_expert_lora_proj(*ctx.lora, lora_expert_key(layer, "w2"), ctx.arch.hidden, out.w2,
                                 out.n_w2, alloc_dev, ctx.ld.stream(), &ctx.ld.uploader(),
                                 on_applied, "inkling2 load");
    return out;
}

void save_qcache(const std::filesystem::path& file_path, uint64_t cache_key,
                 std::span<const QuantizedRecord> records, Stream stream) {
    std::size_t total_bytes = 0;
    for (const QuantizedRecord& rec : records) {
        total_bytes +=
            static_cast<std::size_t>(rec.dense.rows) * static_cast<std::size_t>(rec.dense.cols);
        total_bytes += static_cast<std::size_t>(rec.dense.rows) * sizeof(float);
    }

    std::vector<std::byte> host_buf;
    try {
        host_buf.resize(total_bytes);
    } catch (const std::bad_alloc&) {
        log::warn("qcache: insufficient host RAM to save quantized weight cache");
        return;
    }

    std::vector<weights::qcache::TensorBlob> blobs;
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

        CUDA_CHECK(
            cudaMemcpyAsync(data_dst, rec.dense.data, data_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(scales_dst, rec.dense.scales, scales_bytes,
                                   cudaMemcpyDeviceToHost, stream));

        weights::qcache::TensorBlob blob{};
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
    (void)weights::qcache::save(file_path, cache_key, blobs);
}

Layer load_layer_impl(LoadContext& ctx, int l, const weights::Policy& policy) {
    const ArchParams& arch = ctx.arch;
    const auto lu = static_cast<std::size_t>(l);
    const int h = arch.hidden;
    const int q_dim = arch.q_dim();
    const int kv_dim = arch.kv_dim();
    Layer layer{};
    layer.idx = l;
    layer.full = arch.is_full_layer(l);
    layer.loop = arch.is_loop_layer(l);

    std::vector<float> norm3(static_cast<std::size_t>(3) * static_cast<std::size_t>(h));
    if (layer.full) {
        const std::vector<float> qn = ctx.host_f32(TensorRole::q_input_norm, l);
        const std::vector<float> kn = ctx.host_f32(TensorRole::k_input_norm, l);
        const std::vector<float> vn = ctx.host_f32(TensorRole::v_input_norm, l);
        std::copy(qn.begin(), qn.end(), norm3.begin());
        std::copy(kn.begin(), kn.end(), norm3.begin() + h);
        std::copy(vn.begin(), vn.end(), norm3.begin() + 2 * h);
    } else {
        const std::vector<float> an = ctx.host_f32(TensorRole::attn_norm, l);
        for (int g = 0; g < 3; ++g) {
            std::copy(an.begin(), an.end(), norm3.begin() + static_cast<std::ptrdiff_t>(g) * h);
        }
    }
    layer.attn_norm3 = ctx.ld.upload_f32(norm3);
    layer.mlp_norm = ctx.f32(TensorRole::mlp_norm, l, static_cast<std::size_t>(h));

    const weights::QuantFormat wproj_req =
        lu < policy.wproj.size() ? policy.wproj[lu] : weights::QuantFormat::bf16;
    const weights::QuantFormat wo_req =
        lu < policy.wo.size() ? policy.wo[lu] : weights::QuantFormat::bf16;
    layer.wproj = load_wproj(ctx, l, layer.full, wproj_req);
    layer.wo = load_dense_single(ctx, TensorRole::attn_wo, l, h, q_dim, wo_req);

    layer.q_scale = ctx.f32(TensorRole::attn_q_scale, l, static_cast<std::size_t>(q_dim));
    layer.r_scale = ctx.f32(
        TensorRole::attn_r_scale, l,
        static_cast<std::size_t>(arch.q_heads) * static_cast<std::size_t>(arch.d_rel));
    layer.rel_proj = ctx.ld.upload_f32(read_rel_proj_f32(ctx.ld.bundle(), l, arch));

    if (layer.full) {
        layer.k_static = ctx.ld.upload_f32(
            read_sconv_static_f32(ctx.ld.bundle(), TensorRole::attn_k_sconv_static, l, arch));
        layer.v_static = ctx.ld.upload_f32(
            read_sconv_static_f32(ctx.ld.bundle(), TensorRole::attn_v_sconv_static, l, arch));
    } else {
        layer.k_conv = ctx.ld.upload_f32(read_sconv_weight_f32(
            ctx.ld.bundle(), TensorRole::attn_k_sconv_weight, l, kv_dim, arch));
        layer.v_conv = ctx.ld.upload_f32(read_sconv_weight_f32(
            ctx.ld.bundle(), TensorRole::attn_v_sconv_weight, l, kv_dim, arch));
    }
    layer.attn_conv = ctx.ld.upload_f32(
        read_sconv_weight_f32(ctx.ld.bundle(), TensorRole::attn_sconv_weight, l, h, arch));
    layer.mlp_conv = ctx.ld.upload_f32(
        read_sconv_weight_f32(ctx.ld.bundle(), TensorRole::mlp_sconv_weight, l, h, arch));
    layer.router_bias = ctx.f32(TensorRole::router_bias, l, static_cast<std::size_t>(arch.experts));
    layer.router_bf16 = ctx.ld.upload_bf16_from_f32(ctx.host_f32(TensorRole::router_weight, l));
    if (const std::string rkey = canonical_name(TensorRole::router_weight, l, arch);
        ctx.has_lora(rkey)) {
        ctx.ld.flush();
        fold_device_bf16(ctx, rkey, const_cast<uint16_t*>(layer.router_bf16), arch.experts, h);
    }

    if (l > 0) {
        const std::vector<float> aq = ctx.host_f32(TensorRole::attn_res_query, l);
        SEPPIA_CHECK(aq.size() % static_cast<std::size_t>(h) == 0 && !aq.empty(),
                     "weights: attn_res_query size mismatch");
        layer.attn_query_count = static_cast<int>(aq.size() / static_cast<std::size_t>(h));
        layer.attn_query = ctx.ld.upload_f32(aq);
    }
    layer.mlp_query = ctx.f32(TensorRole::mlp_res_query, l, static_cast<std::size_t>(h));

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
            down[gu] = ctx.host_f32(k_ctrl[gu][0], l);
            forget[gu] = ctx.host_f32(k_ctrl[gu][1], l);
            gain[gu] = ctx.host_f32(k_ctrl[gu][2], l);
        }
        auto concat3 = [](const std::array<std::vector<float>, 4>& parts) {
            std::vector<float> out;
            out.reserve(parts[0].size() + parts[1].size() + parts[2].size());
            for (std::size_t i = 0; i < 3; ++i) {
                out.insert(out.end(), parts[i].begin(), parts[i].end());
            }
            return out;
        };
        const weights::QuantFormat gate_fmt =
            (wo_req == weights::QuantFormat::int8 || wo_req == weights::QuantFormat::fp8)
                ? wo_req
                : weights::QuantFormat::bf16;
        const int gr = arch.gate_rank;
        const std::array<TensorRole, 3> qkv_down_roles = {k_ctrl[0][0], k_ctrl[1][0], k_ctrl[2][0]};
        const std::array<TensorRole, 3> qkv_forget_roles = {k_ctrl[0][1], k_ctrl[1][1],
                                                            k_ctrl[2][1]};
        const std::array<TensorRole, 3> qkv_gain_roles = {k_ctrl[0][2], k_ctrl[1][2], k_ctrl[2][2]};
        layer.qkv_gate_down = load_gate_matrix(ctx, concat3(down), 3 * gr, 2 * h, gate_fmt,
                                               qkv_down_roles, l);
        layer.qkv_gate_forget =
            load_gate_matrix(ctx, concat3(forget), 3 * h, gr, gate_fmt, qkv_forget_roles, l);
        layer.qkv_gate_gain =
            load_gate_matrix(ctx, concat3(gain), 3 * h, gr, gate_fmt, qkv_gain_roles, l);
        layer.mlp1_gate_down = load_gate_matrix(
            ctx, down[3], gr, 2 * h, gate_fmt, std::span<const TensorRole>(&k_ctrl[3][0], 1), l);
        layer.mlp1_gate_forget = load_gate_matrix(
            ctx, forget[3], h, gr, gate_fmt, std::span<const TensorRole>(&k_ctrl[3][1], 1), l);
        layer.mlp1_gate_gain = load_gate_matrix(
            ctx, gain[3], h, gr, gate_fmt, std::span<const TensorRole>(&k_ctrl[3][2], 1), l);
    }

    layer.experts = load_experts(ctx, l);
    layer.experts_lora = load_experts_lora(ctx, l);
    ctx.ld.flush();
    return layer;
}

}  // namespace

std::unique_ptr<Weights> load_weights(
    const std::filesystem::path& model_path, const weights::Policy& policy, Stream stream,
    std::span<const lora::File> loras,
    std::span<const std::filesystem::path> extra_weights, bool verify_pack,
    const ModelConfig& model_cfg) {
    const weights::checkpoint::Bundle bundle(model_path, extra_weights);
    if (verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("inkling2 load: Pack v3 SHA-256 verification failed");
    }
    if (bundle.container() == weights::Container::gguf) {
        validate_gguf_metadata(*bundle.gguf());
    }

    const ArchParams arch = resolve_arch(bundle, model_cfg);
    const int h = arch.hidden;

    std::unique_ptr<weights::safetensors::Bundle> gptq_bundle;
    if (policy.quant_override_dir.has_value()) {
        gptq_bundle = std::make_unique<weights::safetensors::Bundle>(*policy.quant_override_dir);
    }

    auto w = std::make_unique<Weights>();
    w->arch = arch;
    w->layers.resize(static_cast<std::size_t>(arch.layers));
    w->container = bundle.container();
    w->resolved_policy = policy;
    if (w->resolved_policy.wproj.size() < static_cast<std::size_t>(arch.layers)) {
        w->resolved_policy.wproj.resize(static_cast<std::size_t>(arch.layers),
                                        weights::QuantFormat::bf16);
        w->resolved_policy.wo.resize(static_cast<std::size_t>(arch.layers),
                                     weights::QuantFormat::bf16);
        w->resolved_policy.w13_expert.resize(static_cast<std::size_t>(arch.layers),
                                             weights::QuantFormat::bf16);
        w->resolved_policy.w2_expert.resize(static_cast<std::size_t>(arch.layers),
                                            weights::QuantFormat::bf16);
    }

    const weights::qcache::Config qc = weights::qcache::config();
    uint64_t qc_key = 0;
    std::filesystem::path qc_path;
    std::optional<weights::qcache::Archive> cached;
    if (loras.empty() && qc.enabled && !qc.dir.empty()) {
        qc_key = weights::qcache::key(weights::qcache::fingerprint(model_path, extra_weights), weights::hash(policy));
        qc_path = weights::qcache::path(qc.dir, qc_key);
        cached = weights::qcache::load(qc_path, qc_key);
    }

    cuda::Uploader uploader;
    const weights::QuantFormat default_dense =
        !policy.wproj.empty() ? policy.wproj[0] : weights::QuantFormat::bf16;
    models::Loader base_ld(bundle, uploader, w->heap, stream, default_dense, false, false, nullptr);
    LoadContext ctx{
        .ld = base_ld,
        .arch = arch,
        .gptq = gptq_bundle.get(),
        .qcache = cached.has_value() ? &(*cached) : nullptr,
    };

    const weights::checkpoint::TensorInfo& emb = ctx.require_role(TensorRole::embed);
    const auto [emb_row_bytes, emb_rows] = embedding_shape(emb, arch);

    std::unique_ptr<lora::Stack> lora_stack;
    if (!loras.empty()) {
        lora_stack = std::make_unique<lora::Stack>(open_adapters(bundle, emb_rows, loras, arch));
        ctx.lora = lora_stack.get();
    }

    log::progress("load", "done=0 total=" + std::to_string(arch.layers) + " label=weights");
    for (int l = 0; l < arch.layers; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        w->layers[lu] = load_layer_impl(ctx, l, policy);
        w->resolved_policy.wproj[lu] = w->layers[lu].wproj.format;
        w->resolved_policy.wo[lu] = w->layers[lu].wo.format;
        w->resolved_policy.w13_expert[lu] = w->layers[lu].experts.w13_format;
        w->resolved_policy.w2_expert[lu] = w->layers[lu].experts.w2_format;
        log::progress("load", "done=" + std::to_string(l + 1) + " total=" +
                                  std::to_string(arch.layers) + " label=weights");
    }

    w->message_queries = base_ld.upload_f32(read_message_queries_f32(bundle, arch));

    if (policy.is_embed_host) {
        const std::string emb_key = canonical_name(TensorRole::embed, -1, arch);
        const bool emb_lora = ctx.has_lora(emb_key);
        const bool direct_copy =
            !emb_lora && (!is_float_storage(emb.storage) || emb.storage == weights::Storage::bf16);
        const weights::QuantFormat fmt =
            (emb_lora || is_float_storage(emb.storage)) ? weights::QuantFormat::bf16 : [&] {
                const auto f = weights::storage_to_quant_format(emb.storage);
                SEPPIA_CHECK(f.has_value(), "weights: unsupported host embed format");
                return *f;
            }();
        const std::size_t map_bytes = direct_copy
                                          ? emb.bytes
                                          : static_cast<std::size_t>(emb_rows) *
                                                static_cast<std::size_t>(h) * sizeof(uint16_t);
        auto mapped = cuda::try_map(map_bytes);
        if (!mapped) throw std::runtime_error("weights: insufficient host RAM for --embed-host");
        w->embed_host = std::move(*mapped);
        if (emb_lora) {
            const bool is_float_emb = is_float_storage(emb.storage);
            const std::optional<weights::QuantFormat> src_qfmt_opt =
                is_float_emb ? std::nullopt : weights::storage_to_quant_format(emb.storage);
            SEPPIA_CHECK(is_float_emb || src_qfmt_opt.has_value(),
                         "weights: unsupported host embed format for LoRA");
            const weights::QuantFormat src_qfmt =
                is_float_emb ? weights::QuantFormat::bf16 : *src_qfmt_opt;
            const int chunk_rows = std::min(k_unembed_slice_rows, emb_rows);
            const lora::FoldLayout fl{
                .factor_bytes = std::max<std::size_t>(
                    lora::factor_bytes(*ctx.lora, emb_key), 256u),
                .scratch_bytes = k_lora_fold_scratch_bytes,
                .bf16_bytes = static_cast<std::size_t>(chunk_rows) * static_cast<std::size_t>(h) *
                              sizeof(uint16_t),
                .raw_bytes = is_float_emb
                                 ? 0u
                                 : quant_raw_stage_bytes(emb, src_qfmt, emb_row_bytes, chunk_rows,
                                                         h),
            };
            const auto bufs = ctx.fold_arena.bind(fl, stream);
            const std::vector<lora::Factors> factors = lora::read_factors(
                *ctx.lora, emb_key, bufs.factors, stream, &uploader);
            auto* host_dst = static_cast<std::byte*>(w->embed_host.data());
            for (int r = 0; r < emb_rows; r += chunk_rows) {
                const int n = std::min(chunk_rows, emb_rows - r);
                if (is_float_emb) {
                    upload_bf16_slice(base_ld, emb, bufs.bf16, n, h, r);
                } else {
                    dequant_quant_rows_to_bf16(ctx, emb, src_qfmt, emb_row_bytes, bufs.bf16, r, n,
                                               h, bufs);
                }
                fold_bf16_slice(bufs.bf16, n, h, factors, r, bufs.scratch, fl.scratch_bytes,
                                stream);
                const std::size_t n_bytes =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(h) * sizeof(uint16_t);
                CUDA_CHECK(cudaMemcpyAsync(
                    host_dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(h) *
                                   sizeof(uint16_t),
                    bufs.bf16, n_bytes, cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
            }
            ctx.fold_arena.finish(fl, models::Loader::k_quant_stage_cap_bytes, stream);
            ctx.record_lora(emb_key, map_bytes);
        } else if (direct_copy) {
            uploader.read_host(w->embed_host.data(), emb.mapped, emb.file_offset, map_bytes,
                               emb.data);
        } else {
            const std::vector<float> fvals = weights::read_tensor_f32(bundle, emb);
            auto* dst = static_cast<uint16_t*>(w->embed_host.data());
            for (std::size_t i = 0; i < fvals.size(); ++i) dst[i] = f32_to_bf16(fvals[i]);
        }
        w->embed = weights::Dense{w->embed_host.device_ptr(), nullptr, nullptr, nullptr, emb_rows,
                                  h, 0, fmt};
    } else {
        w->embed = load_dense_single(ctx, TensorRole::embed, -1, emb_rows, h, policy.embed);
    }
    w->resolved_policy.embed = w->embed.format;

    w->embed_norm = ctx.f32(TensorRole::embed_norm, -1, static_cast<std::size_t>(h));
    w->final_query = ctx.f32(TensorRole::final_query, -1, static_cast<std::size_t>(h));
    w->final_norm = ctx.f32(TensorRole::final_norm, -1, static_cast<std::size_t>(h));

    w->unembed =
        load_dense_single(ctx, TensorRole::unembed, -1, arch.logits_stride, h, policy.head, true);
    w->resolved_policy.head = w->unembed.format;

    base_ld.flush();
    for (Layer& lw : w->layers) {
        models::repack_moe_s8tc_layer(lw.experts, nullptr, nullptr, arch.experts, arch.inter, h,
                                      stream);
    }
    cuda::sync_setup(stream);

    if (lora_stack) {
        lora::verify_all_applied(*lora_stack, ctx.lora_applied, "inkling2 load");
        char msg[256];
        std::snprintf(msg, sizeof(msg), "inkling2: folded LoRA into %d tensor(s) (%.3f GiB)",
                      ctx.lora_tensors, static_cast<double>(ctx.lora_bytes) / k_gib_bytes);
        log::info(msg);
    }
    ctx.fold_arena.reset();
    base_ld.release_scratch();

    if (loras.empty() && qc.enabled && !qc.dir.empty() && !cached.has_value() &&
        !ctx.quantized.empty()) {
        save_qcache(qc_path, qc_key, ctx.quantized, stream);
    }

    w->model_hash = models::compute_model_hash(bundle, w->resolved_policy, loras, extra_weights);
    return w;
}

}  // namespace seppia::models::inkling2
