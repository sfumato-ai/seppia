#pragma once

#include "core/convert.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/buffer.h"
#include "cuda/heap.h"
#include "cuda/uploader.h"
#include "kernels/moe/moe.h"
#include "lora/fold_arena.h"
#include "lora/lora.h"
#include "models/common/footprint.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "weights/io/checkpoint.h"
#include "weights/nvfp4_reorder.h"
#include "weights/repack_moe.h"
#include "weights/weight_layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::model {

weights::Dense quantize_dense_rows(const void* bf16, weights::QuantFormat format, int rows,
                                   int cols, weights::DensePlanes::Buffers dst, Stream stream);

template <class Copy>
void upload_host_embedding(cuda::MappedHost& embed_mapped, cuda::PinnedHost& embed_pinned,
                           weights::Dense& embed, bool& embed_on_host,
                           const weights::checkpoint::Bundle& bundle, std::string_view name, int rows,
                           int cols, Copy&& copy) {
    const auto& src = bundle.require(name);
    const auto layout = weights::host_embedding_layout(src, rows, cols);
    SEPPIA_CHECK(layout, "unsupported host embedding storage for " + src.name);
    const auto bytes = layout->bytes;
    const auto headroom = os::host_pin_headroom_bytes();
    void* host = nullptr;
    void* device = nullptr;
    if (auto mapped = cuda::try_map(bytes, headroom)) {
        embed_mapped = std::move(*mapped);
        host = embed_mapped.data();
        device = embed_mapped.device_ptr();
    } else {
        std::string error;
        auto pinned = cuda::try_pin(bytes, headroom, &error);
        if (pinned) {
            embed_pinned = std::move(*pinned);
            host = embed_pinned.data();
            device = embed_pinned.device_ptr(&error);
            if (!device && layout->format != weights::QuantFormat::bf16) {
                const std::string msg =
                    "quantized host embedding requires a device mapping: " + error;
                throw admission::Exhausted({admission::ResourceKind::pin}, msg.c_str(), {}, bytes);
            }
        } else {
            if (layout->format != weights::QuantFormat::bf16) {
                const std::string msg = "unable to pin host embedding: " + error;
                throw admission::Exhausted({admission::ResourceKind::pin}, msg.c_str(), {}, bytes);
            }
            embed_pinned = cuda::PinnedHost::unpinned(bytes);
            host = embed_pinned.data();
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
    embed_on_host = !device;
    embed = {device ? device : host, nullptr, nullptr, nullptr, rows, cols, 0, layout->format};
}

template <class Owner, class Copy>
void upload_host_embedding(Owner& out, const weights::checkpoint::Bundle& bundle, std::string_view name,
                           int rows, int cols, Copy&& copy) {
    upload_host_embedding(out.embed_mapped, out.embed_pinned, out.embed, out.embed_on_host, bundle,
                          name, rows, cols, std::forward<Copy>(copy));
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
        const auto planes = weights::vector_planes<float>(vals.size());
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
        void* d = weights::vector_planes<uint16_t>(vals.size()).bind(heap).data;
        upload_bf16_to(d, vals, uploader, stream);
        return static_cast<const T*>(d);
    }

    template <class T, class Upload>
    const T* load_bf16_matrix(const weights::checkpoint::Bundle& bundle, std::string_view name, int rows,
                              int cols, cuda::Heap& heap, cuda::Uploader& uploader, Stream stream,
                              Upload&& upload) {
        const auto& t = bundle.require(name);
        const auto n = weights::matrix_elements(rows, cols);
        SEPPIA_CHECK(t.numel() == n, "bf16 matrix shape mismatch for " + t.name);
        const auto planes = weights::vector_planes<uint16_t>(n);
        auto* dst = static_cast<T*>(planes.bind(heap).data);
        if (t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == planes.data_bytes, "bf16 matrix size mismatch for " + t.name);
            upload(t, dst);
        } else {
            const auto vals = weights::read_tensor_f32(bundle, t);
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

inline const void* read_cold_tensor(const weights::checkpoint::TensorInfo& t,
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
    const weights::checkpoint::TensorInfo* info = nullptr;
    int rows = 0;
};

inline constexpr std::size_t k_chunked_upload_stage_bytes = std::size_t{16} << 20;

void upload_repack_s8tc_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                                weights::QuantFormat fmt, void* dst_s8tc, cuda::Uploader& uploader,
                                Stream stream,
                                std::size_t max_stage_bytes = k_chunked_upload_stage_bytes);

void upload_split_q8_0_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                               void* dst_qs, void* dst_ds, cuda::Uploader& uploader, Stream stream,
                               std::size_t max_stage_bytes = k_chunked_upload_stage_bytes);

weights::Dense upload_gguf_nvfp4_dense_parts(
    const weights::checkpoint::Bundle& bundle, std::span<const TensorUploadPart> parts,
    int total_rows, int cols, cuda::Heap& heap, cuda::Uploader& uploader, Stream stream,
    std::vector<std::byte>& raw_scratch);

weights::Dense upload_gguf_nvfp4_dense(const weights::checkpoint::Bundle& bundle,
                                       const weights::checkpoint::TensorInfo& tensor, int rows,
                                       int cols, cuda::Heap& heap, cuda::Uploader& uploader,
                                       Stream stream, std::vector<std::byte>& raw_scratch,
                                       int copy_rows = -1);

void dequant_gguf_nvfp4_rows_to_bf16(const weights::checkpoint::Bundle& bundle,
                                     const weights::checkpoint::TensorInfo& tensor, int first_row,
                                     int rows, int cols, std::span<std::byte> stage_buf,
                                     void* dst_bf16, cuda::Uploader& uploader, Stream stream,
                                     std::vector<std::byte>& raw_scratch);

struct GgufNvfp4SeparateGateUpOut {
    const void* w13 = nullptr;
    const void* w13_scale = nullptr;
    std::vector<float> factors;
};

GgufNvfp4SeparateGateUpOut upload_gguf_nvfp4_separate_gate_up_experts(
    const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& wg,
    const weights::checkpoint::TensorInfo& wu, int num_experts, int inter, int hidden,
    cuda::Heap& heap, std::vector<cuda::PinnedHost>* moe_pinned, cuda::Uploader& uploader,
    Stream stream, const void** out_w13_host = nullptr);

}  // namespace seppia::model

namespace seppia::models {

std::uint64_t compute_model_hash(
    const weights::checkpoint::Bundle& bundle, const weights::Policy& resolved,
    std::span<const std::pair<std::filesystem::path, float>> loras = {},
    std::span<const std::filesystem::path> extra_weights = {}, std::uint64_t seed = 0,
    bool allow_partial_trailing = false) noexcept;

void repack_moe_s8tc_layer(weights::Expert& ex, std::vector<cuda::PinnedHost>* moe_pinned,
                           std::vector<weights::MoeS8tcHostJob>* host_jobs, int experts, int inter,
                           int hidden, Stream stream);

struct DenseLoadConfig {
    std::optional<weights::QuantFormat> force_fmt = std::nullopt;
    bool allow_s8tc = true;
    bool allow_fp8_repack = true;
    bool repack_nvfp4_to_fp8 = false;
    bool allow_nvfp4_swizzle = true;
    bool allow_exl3 = true;
    bool allow_exl3_transcode = true;
    bool allow_raw = true;
    bool force_a16 = false;
    bool decode_a16 = false;
};
static_assert(!std::is_polymorphic_v<DenseLoadConfig>);

struct StackedPart {
    std::string_view name;
    int rows = 0;
};
static_assert(std::is_trivially_copyable_v<StackedPart>);

struct MoeLoadSpec {
    int layer = 0;
    int num_experts = 0;
    int inter = 0;
    int hidden = 0;
    std::string_view hf_layer_prefix{};
    std::vector<cuda::PinnedHost>* moe_pinned = nullptr;
    const void** out_w13_host = nullptr;
    const void** out_w2_host = nullptr;
    bool allow_exl3 = true;
};
static_assert(!std::is_polymorphic_v<MoeLoadSpec>);

class Loader {
    friend struct weights::QuantizedProjection;

  public:
    static constexpr std::size_t k_quant_stage_cap_bytes = std::size_t{96} << 20;
    static constexpr std::size_t k_nvfp4_chunk_bytes = std::size_t{32} << 20;
    static constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{32} << 20;
    static constexpr std::size_t k_exl3_batch_bytes = std::size_t{64} << 20;

    Loader(const weights::checkpoint::Bundle& bundle, cuda::Uploader& uploader, cuda::Heap& heap,
           Stream stream, weights::QuantFormat target_dense, bool dense_fp8_repack = false,
           bool allow_nvfp4_lt = false, const lora::Stack* lora_stack = nullptr,
           weights::Exl3DenseMode exl3_dense_mode = weights::Exl3DenseMode::native,
           bool retain_quantized_folds = false);
    ~Loader() noexcept;

    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;

    bool is_gguf() const noexcept { return is_gguf_; }
    const std::string& hf_prefix() const noexcept { return hf_prefix_; }
    const weights::checkpoint::Bundle& bundle() const noexcept { return bundle_; }
    cuda::Heap& heap() noexcept { return heap_; }
    cuda::Uploader& uploader() noexcept { return uploader_; }
    Stream stream() const noexcept { return stream_; }

    const std::unordered_set<std::string>& lora_applied_targets() const noexcept {
        return lora_applied_;
    }
    int lora_tensors() const noexcept { return lora_tensors_; }
    std::size_t lora_bytes() const noexcept { return lora_bytes_; }
    std::uint32_t read_exl3_bad_count() const;

    bool has_lora(std::string_view name) const noexcept {
        return lora_stack_ != nullptr && lora::has_entries(*lora_stack_, name);
    }

    void flush();
    void release_scratch();

    void queue_slice(const weights::checkpoint::TensorInfo& t, void* dst, std::size_t off = 0,
                     std::size_t len = 0);
    void queue_host_slice(const weights::checkpoint::TensorInfo& t, void* dst, std::size_t off = 0,
                          std::size_t len = 0);
    void* raw_upload(const weights::checkpoint::TensorInfo& t);

    const float* upload_f32(std::span<const float> vals);
    const std::uint16_t* upload_bf16_from_f32(std::span<const float> vals);
    const float* load_norm_f32(std::string_view name, std::size_t expect_numel, bool add_one_hf);
    const std::uint16_t* load_bf16_matrix(std::string_view name, int rows, int cols);

    bool can_stack_float(std::span<const StackedPart> parts) const;
    weights::Dense load_dense(std::string_view name, int rows, int cols,
                              const DenseLoadConfig& cfg = {});
    weights::Dense load_dense_stacked(std::span<const StackedPart> parts, int cols,
                                      const DenseLoadConfig& cfg = {});
    weights::Dense load_dense_stacked(std::initializer_list<StackedPart> parts, int cols,
                                      const DenseLoadConfig& cfg = {}) {
        return load_dense_stacked(std::span<const StackedPart>(parts.begin(), parts.size()), cols,
                                  cfg);
    }

    weights::Expert load_moe_experts(const MoeLoadSpec& spec);
    kernels::moe::ExpertLora load_experts_lora(int layer_idx, int moe_inter, int hidden);

  private:
    bool any_staging_allocated() const noexcept;
    void* acquire_stage(cuda::DeviceBuffer& retained, std::size_t need_bytes, std::size_t cap_bytes,
                        cuda::DeviceBuffer& temp_out);
    void append_fp8_row_scales(std::string_view sc_name, int rows, std::string_view tag,
                               std::vector<float>& out);
    weights::Dense load_stacked_float(std::span<const StackedPart> parts, int cols,
                                      std::optional<weights::QuantFormat> force_fmt);
    weights::Dense try_load_fp8(std::span<const StackedPart> parts, int cols,
                                std::optional<weights::QuantFormat> force_fmt,
                                bool block_only = false);
    weights::Dense upload_fp8_to_mxfp8(std::span<const StackedPart> parts, int total_rows, int cols,
                                       std::span<const float> scales, weights::QuantFormat src_fmt,
                                       weights::DensePlanes::Buffers dst);
    weights::Dense stage_nvfp4_dense(const weights::checkpoint::TensorInfo& tp,
                                     const weights::checkpoint::TensorInfo& ts, int rows, int cols,
                                     float global_scale, std::byte* raw_base);
    weights::Dense load_nvfp4_dense(const weights::Nvfp4DenseNames& nv, int rows, int cols,
                                    bool repack_to_fp8, bool allow_swizzle);
    void dequant_nvfp4_to_bf16(const weights::Nvfp4DenseNames& nv, int rows, int cols, void* wbf_ptr,
                               const lora::FoldLayout::Buffers& buffers);
    void dequant_fp8_to_bf16(const weights::checkpoint::TensorInfo& tw, int rows, int cols,
                             std::span<const float> scales, weights::QuantFormat src_fmt,
                             std::string_view tag, void* wbf_ptr,
                             const lora::FoldLayout::Buffers& buffers);
    weights::Dense load_dense_lora(std::string_view name, int rows, int cols,
                                   std::optional<weights::QuantFormat> force_fmt,
                                   bool allow_fp8_repack);

    std::uint32_t* ensure_exl3_bad_cnt();
    std::size_t reserve_exl3_stage(std::size_t bytes);
    void queue_exl3_transcode_slice(std::string_view stem, int rows, int cols,
                                    std::byte* base_data, std::byte* base_scales, int row_offset);
    void queue_bf16_to_q8_slice(std::string_view name, int rows, int cols, std::byte* base_data,
                                std::byte* base_scales, int row_offset);
    weights::Dense try_load_stacked_exl3_q8(std::span<const StackedPart> parts, int cols);

    void load_mixed_half_float(const weights::checkpoint::TensorInfo& t, std::size_t half_idx,
                               int num_experts, int inter, int hidden, std::byte* dst,
                               bool on_host);
    void load_mixed_half_quant(const weights::checkpoint::TensorInfo& t, std::size_t half_idx,
                               int num_experts, int inter, int hidden, std::byte* dst,
                               bool on_host, weights::QuantFormat target_fmt,
                               std::size_t dst_half_bytes);
    void load_mixed_separate_gate_up(const weights::checkpoint::TensorInfo& wg,
                                     const weights::checkpoint::TensorInfo& wu, int num_experts, int inter,
                                     int hidden, std::byte* dst, bool on_host,
                                     weights::QuantFormat target_fmt, std::size_t dst_half_bytes);

    weights::Dense upload_s8tc(std::span<const weights::QuantizedProjection::Part> parts,
                               const weights::QuantizedProjection& layout);
    weights::Dense upload_q8_split(std::span<const weights::QuantizedProjection::Part> parts,
                                   const weights::QuantizedProjection& layout);
    weights::Dense upload_fp8_repack(std::span<const weights::QuantizedProjection::Part> parts,
                                     const weights::QuantizedProjection& layout);

    struct Exl3TranscodeJob {
        std::size_t tr_off = 0;
        std::size_t suh_off = 0;
        std::size_t svh_off = 0;
        std::byte* dst_data = nullptr;
        std::byte* dst_scales = nullptr;
        int rows = 0;
        int cols = 0;
        int bits = 0;
        bool is_bf16 = false;
    };

    const weights::checkpoint::Bundle& bundle_;
    cuda::Uploader& uploader_;
    cuda::Heap& heap_;
    Stream stream_;
    weights::QuantFormat target_dense_;
    weights::Exl3DenseMode exl3_dense_mode_ = weights::Exl3DenseMode::native;
    bool dense_fp8_repack_ = false;
    bool allow_nvfp4_lt_ = false;
    bool retain_quantized_folds_ = false;
    bool is_gguf_ = false;
    std::string hf_prefix_;
    const lora::Stack* lora_stack_ = nullptr;

    std::vector<cuda::UploadSlice> pending_slices_;
    std::vector<cuda::HostReadSlice> pending_host_;
    std::vector<weights::Nvfp4SwizzleJob> pending_nvfp4_swizzle_;
    std::vector<Exl3TranscodeJob> pending_exl3_transcode_;
    model::HostStage host_stage_;

    cuda::DeviceBuffer quant_stage_;
    cuda::DeviceBuffer s8tc_stage_;
    cuda::DeviceBuffer exl3_stage_;
    std::size_t exl3_stage_used_ = 0;
    cuda::DeviceBuffer exl3_f32_stage_;
    cuda::DeviceBuffer exl3_bad_cnt_;
    cuda::DeviceBuffer mixed_stage_;
    lora::FoldArena fold_arena_;

    std::vector<std::byte> nvfp4_raw_;
    std::vector<std::uint8_t> nvfp4_codes_;
    std::vector<std::uint8_t> nvfp4_scales_;

    std::unordered_set<std::string> lora_applied_;
    int lora_tensors_ = 0;
    std::size_t lora_bytes_ = 0;
    bool exl3_mcg_verified_ = false;
    bool staging_ever_allocated_ = false;
};
static_assert(!std::is_polymorphic_v<Loader>);

}  // namespace seppia::models
