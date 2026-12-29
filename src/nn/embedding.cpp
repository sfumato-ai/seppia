#include "nn/embedding.h"

#include "cuda/buffer.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/pinned_ring.h"
#include "cuda/stream.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/internal.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace seppia::nn {
namespace {

constexpr std::size_t k_host_embed_stage_bytes = std::size_t{2} << 20;
constexpr int k_max_stage_devices = 16;

struct HostEmbedStage {
    std::mutex mu;
    cuda::PinnedRing<std::byte> ring;
    std::size_t failed_pin_limit = 0;
    bool pin_failed = false;

    bool ensure_pinned_locked(int dev) {
        if (ring) return true;
        const std::size_t cur_limit = os::host_pin_limit_bytes();
        if (pin_failed && cur_limit <= failed_pin_limit) return false;
        pin_failed = false;
        ring = cuda::PinnedRing<std::byte>::create(2, k_host_embed_stage_bytes, dev,
                                                   cuda::PinMode::allow_empty);
        if (!ring) {
            ring = cuda::PinnedRing<std::byte>::create(1, k_host_embed_stage_bytes, dev,
                                                       cuda::PinMode::allow_empty);
        }
        if (!ring) {
            pin_failed = true;
            failed_pin_limit = cur_limit;
            return false;
        }
        return true;
    }

    void release() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        ring.reset();
        pin_failed = false;
        failed_pin_limit = 0;
    }
};

std::array<HostEmbedStage, k_max_stage_devices>& host_embed_stages() noexcept {
    static auto* stages = new std::array<HostEmbedStage, k_max_stage_devices>{};
    return *stages;
}

std::pair<int, HostEmbedStage*> host_embed_stage() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cuda::clear_nonfatal_error();
        dev = 0;
    }
    dev = std::clamp(dev, 0, k_max_stage_devices - 1);
    return {dev, &host_embed_stages()[static_cast<std::size_t>(dev)]};
}

bool is_host_ptr_pinned(const void* ptr) noexcept {
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost;
}

bool stream_is_capturing(Stream stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &status);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return status == cudaStreamCaptureStatusActive;
}

}  // namespace

void Embedding::forward(Ctx& c, const std::int32_t* token_ids, int tokens,
                        Tensor<Bf16> out) const {
    if (tokens < 0 || out.rows != tokens || out.cols != dim() || dim() <= 0) {
        throw std::invalid_argument("Embedding::forward(bf16): shape mismatch");
    }
    if (tokens == 0 || c.is_measuring()) return;
    if (token_ids == nullptr || table.data == nullptr) {
        throw std::invalid_argument("Embedding::forward(bf16): null pointer");
    }

    weights::Dense gather = table;
    gather.rows = tokens;
    gather.row_map = token_ids;
    kernels::dense::dequant_rows(gather, out.data, c.stream, table.rows);
    if (has_norm()) {
        kernels::norm::rms_norm(detail::as_bf16(out.data), norm_w, tokens, dim(), norm_eps,
                                detail::as_bf16(out.data), c.stream);
    }
}

void Embedding::forward(Ctx& c, const std::int64_t* token_ids, int tokens,
                        Tensor<float> out) const {
    if (tokens < 0 || out.rows != tokens || out.cols != dim() || dim() <= 0) {
        throw std::invalid_argument("Embedding::forward(f32): shape mismatch");
    }
    if (!has_norm()) throw std::invalid_argument("Embedding::forward(f32): requires norm_w");
    if (tokens == 0 || c.is_measuring()) return;
    if (token_ids == nullptr || table.data == nullptr) {
        throw std::invalid_argument("Embedding::forward(f32): null pointer");
    }

    kernels::dense::embed(token_ids, tokens, table, norm_w, out.data, detail::resolve_paths(paths),
                          c.stream);
}

void Embedding::forward_host(Ctx& c, std::span<const std::int32_t> host_token_ids,
                             Tensor<Bf16> out) const {
    const int tokens = static_cast<int>(host_token_ids.size());
    if (out.rows != tokens || out.cols != dim() || dim() <= 0) {
        throw std::invalid_argument("Embedding::forward_host: shape mismatch");
    }
    if (table.format != weights::QuantFormat::bf16) {
        throw std::invalid_argument("Embedding::forward_host: requires bf16 host table");
    }
    if (tokens == 0 || c.is_measuring()) return;
    if (table.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("Embedding::forward_host: null pointer");
    }

    const auto* base = static_cast<const Bf16*>(table.data);
    const std::size_t row_bytes = std::size_t(dim()) * sizeof(Bf16);
    for (int t = 0; t < tokens; ++t) {
        const std::int32_t id = host_token_ids[static_cast<std::size_t>(t)];
        if (id < 0 || id >= vocab_size()) {
            throw std::out_of_range("Embedding::forward_host: token id out of range");
        }
    }

    const bool table_pinned = is_host_ptr_pinned(table.data);
    bool copied = false;
    const char* fallback_note = nullptr;
    if (tokens == 1 && table_pinned) {
        const std::int32_t id = host_token_ids[0];
        CUDA_CHECK(cudaMemcpyAsync(out.row(0), base + std::size_t(id) * std::size_t(dim()),
                                   row_bytes, cudaMemcpyHostToDevice, c.stream));
        copied = true;
    } else if (!stream_is_capturing(c.stream)) {
        const auto [dev, stage_ptr] = host_embed_stage();
        HostEmbedStage& stage = *stage_ptr;
        std::lock_guard<std::mutex> lk(stage.mu);
        if (stage.ensure_pinned_locked(dev)) {
            const std::size_t slab_bytes = stage.ring.slot_bytes();
            if (row_bytes <= slab_bytes) {
                const int rows_per_chunk = static_cast<int>(slab_bytes / row_bytes);
                for (int t0 = 0; t0 < tokens; t0 += rows_per_chunk) {
                    const int chunk = std::min(rows_per_chunk, tokens - t0);
                    auto slot = stage.ring.acquire();
                    auto* dst = reinterpret_cast<Bf16*>(slot.data());
                    for (int i = 0; i < chunk; ++i) {
                        const std::int32_t id = host_token_ids[static_cast<std::size_t>(t0 + i)];
                        std::memcpy(dst + std::size_t(i) * std::size_t(dim()),
                                    base + std::size_t(id) * std::size_t(dim()), row_bytes);
                    }
                    slot.copy_h2d_bytes(out.row(t0), std::size_t(chunk) * row_bytes, c.stream);
                    slot.commit(c.stream);
                }
            } else {
                const auto* base_bytes = static_cast<const std::byte*>(table.data);
                for (int t = 0; t < tokens; ++t) {
                    const std::int32_t id = host_token_ids[static_cast<std::size_t>(t)];
                    const std::byte* row_src = base_bytes + std::size_t(id) * row_bytes;
                    auto* row_dst = reinterpret_cast<std::byte*>(out.row(t));
                    for (std::size_t off = 0; off < row_bytes; off += slab_bytes) {
                        const std::size_t chunk_bytes = std::min(slab_bytes, row_bytes - off);
                        auto slot = stage.ring.acquire();
                        std::memcpy(slot.data(), row_src + off, chunk_bytes);
                        slot.copy_h2d_bytes(row_dst + off, chunk_bytes, c.stream);
                        slot.commit(c.stream);
                    }
                }
            }
            copied = true;
        } else {
            fallback_note = "Embedding::forward_host: pinned staging unavailable";
        }
    } else {
        fallback_note = "Embedding::forward_host: unpinned table during stream capture";
    }
    if (!copied) {
        if (!table_pinned && fallback_note != nullptr) {
            perf::state().note("pageable_h2d", fallback_note);
        }
        for (int t = 0; t < tokens; ++t) {
            const std::int32_t id = host_token_ids[static_cast<std::size_t>(t)];
            CUDA_CHECK(cudaMemcpyAsync(out.row(t), base + std::size_t(id) * std::size_t(dim()),
                                       row_bytes, cudaMemcpyHostToDevice, c.stream));
        }
    }
    if (has_norm()) {
        kernels::norm::rms_norm(out.as<__nv_bfloat16>(), norm_w, tokens, dim(), norm_eps,
                                out.as<__nv_bfloat16>(), c.stream);
    }
}

void release_host_embed_staging() noexcept {
    auto& stages = host_embed_stages();
    for (int d = 0; d < k_max_stage_devices; ++d) {
        stages[static_cast<std::size_t>(d)].release();
    }
}

}
