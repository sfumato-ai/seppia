#include "models/deepseek/engram.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <utility>
#include <vector>

namespace seppia::models::deepseek {

EngramStageBuffer::~EngramStageBuffer() noexcept {
    if (h2d_inflight_ && h2d_done_ev_) {
        cuda::drain_teardown(h2d_done_ev_);
        h2d_inflight_ = false;
    }
}

EngramStageBuffer::EngramStageBuffer(EngramStageBuffer&& other) noexcept
    : pinned_(std::move(other.pinned_)),
      pageable_(std::move(other.pageable_)),
      dev_(std::move(other.dev_)),
      h2d_done_ev_(std::move(other.h2d_done_ev_)),
      h2d_inflight_(std::exchange(other.h2d_inflight_, false)),
      cap_bytes_(std::exchange(other.cap_bytes_, 0)),
      noted_unpinned_(std::exchange(other.noted_unpinned_, false)) {}

EngramStageBuffer& EngramStageBuffer::operator=(EngramStageBuffer&& other) noexcept {
    if (this == &other) return *this;
    if (h2d_inflight_ && h2d_done_ev_) {
        cuda::drain_teardown(h2d_done_ev_);
        h2d_inflight_ = false;
    }
    pinned_ = std::move(other.pinned_);
    pageable_ = std::move(other.pageable_);
    dev_ = std::move(other.dev_);
    h2d_done_ev_ = std::move(other.h2d_done_ev_);
    h2d_inflight_ = std::exchange(other.h2d_inflight_, false);
    cap_bytes_ = std::exchange(other.cap_bytes_, 0);
    noted_unpinned_ = std::exchange(other.noted_unpinned_, false);
    return *this;
}

void EngramStageBuffer::wait_host_ready() {
    if (h2d_inflight_ && h2d_done_ev_) {
        cuda::sync_stage(h2d_done_ev_);
        h2d_inflight_ = false;
    }
}

void EngramStageBuffer::reserve(std::size_t bytes, Stream active_stream) {
    if (bytes <= cap_bytes_) return;
    wait_host_ready();
    if (active_stream != nullptr && cap_bytes_ > 0) {
        cuda::sync_setup(active_stream);
    }
    pinned_.reset();
    pageable_.clear();
    if (auto p = cuda::try_pin(bytes); p.has_value()) {
        pinned_ = std::move(*p);
    } else {
        pageable_.resize(bytes);
        if (!noted_unpinned_) {
            perf::state().note("engram_unpinned_stage", "pin budget exhausted; using pageable H2D");
            noted_unpinned_ = true;
        }
    }
    if (!h2d_done_ev_) h2d_done_ev_ = cuda::Event::create(cudaEventDisableTiming);
    dev_ = cuda::DeviceBuffer(bytes);
    cap_bytes_ = bytes;
}

std::byte* EngramStageBuffer::host_data() noexcept {
    return pinned_ ? static_cast<std::byte*>(pinned_.data()) : pageable_.data();
}

const std::byte* EngramStageBuffer::host_data() const noexcept {
    return pinned_ ? static_cast<const std::byte*>(pinned_.data()) : pageable_.data();
}

void EngramStageBuffer::upload_async(std::size_t bytes, Stream stream) {
    if (bytes == 0) return;
    SEPPIA_CHECK(bytes <= cap_bytes_, "deepseek::EngramStageBuffer: upload exceeds capacity");
    CUDA_CHECK(cudaMemcpyAsync(dev_.data(), host_data(), bytes, cudaMemcpyHostToDevice, stream));
    if (!h2d_done_ev_) h2d_done_ev_ = cuda::Event::create(cudaEventDisableTiming);
    try {
        h2d_done_ev_.record(stream);
        h2d_inflight_ = true;
    } catch (...) {
        cuda::drain_teardown(stream);
        h2d_inflight_ = false;
        throw;
    }
}

namespace {

void project_engram_wkv(const EngramGpuWeights& weights, int n_tok, const void* embed_bf16_ws,
                        void* kv_proj_bf16_ws, void* blas_ws, std::size_t blas_ws_bytes,
                        const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                        weights::Q8WorkspaceView q8_ws) {
    const int proj_rows = (weights.hc_count + 1) * weights.hidden;
    if (n_tok <= seppia::kernels::dense::k_max_decode_m &&
        seppia::kernels::dense::supports_gemv(weights.wkv, n_tok)) {
        seppia::kernels::dense::gemv_bf16(embed_bf16_ws, n_tok, weights.embed_dim, weights.wkv,
                                  kv_proj_bf16_ws, facts, paths, stream, {}, q8_ws);
    } else if (weights.wkv.format == weights::QuantFormat::bf16) {
        seppia::kernels::blas::bf16_gemm(embed_bf16_ws, weights.embed_dim, weights.wkv.data,
                                 weights.embed_dim, kv_proj_bf16_ws, proj_rows, false, n_tok,
                                 proj_rows, weights.embed_dim, blas_ws, blas_ws_bytes, stream,
                                 paths.prefill_gemm, facts.sms);
    } else {
        for (int t = 0; t < n_tok; t += seppia::kernels::dense::k_max_decode_m) {
            const int chunk = std::min(seppia::kernels::dense::k_max_decode_m, n_tok - t);
            seppia::kernels::dense::gemv_bf16(
                static_cast<const uint16_t*>(embed_bf16_ws) +
                    static_cast<std::size_t>(t) * weights.embed_dim,
                chunk, weights.embed_dim, weights.wkv,
                static_cast<uint16_t*>(kv_proj_bf16_ws) +
                    static_cast<std::size_t>(t) * proj_rows,
                facts, paths, stream, {}, q8_ws);
        }
    }
}

}  // namespace

void execute_engram_layer(const EngramTable& host_table, const EngramGpuWeights& weights,
                          EngramStageBuffer& stage, std::span<const int32_t> tokens,
                          std::span<const int32_t> prev_tokens, const uint8_t* image_mask_dev,
                          float* x_f32, void* embed_bf16_ws, void* kv_proj_bf16_ws,
                          void* blas_ws, std::size_t blas_ws_bytes, const gpu::Facts& facts,
                          const gpu::Paths& paths, Stream stream, weights::Q8WorkspaceView q8_ws) {
    const int n_tok = static_cast<int>(tokens.size());
    if (n_tok <= 0 || !host_table.table.loaded()) return;
    const EngramParams& p = host_table.params;
    const std::size_t n_rows =
        static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(p.total_heads);
    std::vector<uint64_t> row_ids(n_rows);
    hash_engram_tokens(p, tokens, prev_tokens, row_ids);

    const std::size_t raw_bytes = n_rows * host_table.table.row_bytes();
    stage.reserve(raw_bytes, stream);
    stage.wait_host_ready();
    host_table.table.gather_rows_u64(row_ids, stage.host_data());
    stage.upload_async(raw_bytes, stream);

    kernels::dequant_rows(stage.device_data(), n_tok, p.total_heads, p.cfg.head_dim,
                          host_table.storage, embed_bf16_ws, stream);
    project_engram_wkv(weights, n_tok, embed_bf16_ws, kv_proj_bf16_ws, blas_ws, blas_ws_bytes,
                       facts, paths, stream, q8_ws);
    kernels::fuse_gate(x_f32, kv_proj_bf16_ws, weights.wg_f32, image_mask_dev, n_tok,
                       weights.hc_count, weights.hidden, weights.rms_eps, stream);
}

void execute_engram_layer_preuploaded_bf16(const EngramTable& host_table,
                                           const EngramGpuWeights& weights, const void* raw_dev,
                                           int n_tok, const uint8_t* image_mask_dev, void* x_bf16,
                                           void* embed_bf16_ws, void* kv_proj_bf16_ws,
                                           void* blas_ws, std::size_t blas_ws_bytes,
                                           const gpu::Facts& facts, const gpu::Paths& paths,
                                           Stream stream, weights::Q8WorkspaceView q8_ws) {
    if (n_tok <= 0 || !host_table.table.loaded() || raw_dev == nullptr) return;
    const EngramParams& p = host_table.params;
    kernels::dequant_rows(raw_dev, n_tok, p.total_heads, p.cfg.head_dim, host_table.storage,
                          embed_bf16_ws, stream);
    project_engram_wkv(weights, n_tok, embed_bf16_ws, kv_proj_bf16_ws, blas_ws, blas_ws_bytes,
                       facts, paths, stream, q8_ws);
    kernels::fuse_gate_bf16(x_bf16, kv_proj_bf16_ws, weights.wg_f32, image_mask_dev, n_tok,
                            weights.hc_count, weights.hidden, weights.rms_eps, stream);
}

void execute_engram_layer_bf16(const EngramTable& host_table, const EngramGpuWeights& weights,
                               EngramStageBuffer& stage, std::span<const int32_t> tokens,
                               std::span<const int32_t> prev_tokens, const uint8_t* image_mask_dev,
                               void* x_bf16, void* embed_bf16_ws, void* kv_proj_bf16_ws,
                               void* blas_ws, std::size_t blas_ws_bytes, const gpu::Facts& facts,
                               const gpu::Paths& paths, Stream stream,
                               weights::Q8WorkspaceView q8_ws) {
    const int n_tok = static_cast<int>(tokens.size());
    if (n_tok <= 0 || !host_table.table.loaded()) return;
    const EngramParams& p = host_table.params;
    const std::size_t n_rows =
        static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(p.total_heads);
    std::vector<uint64_t> row_ids(n_rows);
    hash_engram_tokens(p, tokens, prev_tokens, row_ids);

    const std::size_t raw_bytes = n_rows * host_table.table.row_bytes();
    stage.reserve(raw_bytes, stream);
    stage.wait_host_ready();
    host_table.table.gather_rows_u64(row_ids, stage.host_data());
    stage.upload_async(raw_bytes, stream);

    execute_engram_layer_preuploaded_bf16(host_table, weights, stage.device_data(), n_tok,
                                          image_mask_dev, x_bf16, embed_bf16_ws, kv_proj_bf16_ws,
                                          blas_ws, blas_ws_bytes, facts, paths, stream, q8_ws);
}

}  // namespace seppia::models::deepseek
