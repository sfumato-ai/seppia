#include "nn/embedding.h"

#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/stream.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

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

struct HostEmbedStageSlot {
    std::mutex mu;
    cuda::PinnedHost buf;
    cuda::Event done;
    bool in_flight = false;
};

struct HostEmbedStageRing {
    std::mutex mu;
    std::array<HostEmbedStageSlot, 2> slots{};
    int active_slots = 0;
    int cursor = 0;
    std::size_t failed_pin_limit = 0;
    bool pin_failed = false;

    bool ensure_pinned_locked() {
        if (active_slots > 0) return true;
        const std::size_t cur_limit = os::host_pin_limit_bytes();
        if (pin_failed && cur_limit <= failed_pin_limit) return false;
        pin_failed = false;
        auto p0 = cuda::try_pin(k_host_embed_stage_bytes);
        if (!p0 || !p0->is_pinned()) {
            pin_failed = true;
            failed_pin_limit = cur_limit;
            return false;
        }
        cuda::Event ev0 = cuda::Event::create(cudaEventDisableTiming);
        {
            std::lock_guard<std::mutex> slk(slots[0].mu);
            slots[0].buf = std::move(*p0);
            slots[0].done = std::move(ev0);
            slots[0].in_flight = false;
        }
        active_slots = 1;
        if (auto p1 = cuda::try_pin(k_host_embed_stage_bytes);
            p1 && p1->is_pinned()) {
            cuda::Event ev1 = cuda::Event::create(cudaEventDisableTiming);
            std::lock_guard<std::mutex> slk(slots[1].mu);
            slots[1].buf = std::move(*p1);
            slots[1].done = std::move(ev1);
            slots[1].in_flight = false;
            active_slots = 2;
        }
        cursor = 0;
        return true;
    }

    int next_slot_index_locked() noexcept {
        const int idx = cursor;
        if (active_slots > 1) cursor ^= 1;
        return idx;
    }

    void release(int device_id) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (active_slots == 0) {
            pin_failed = false;
            failed_pin_limit = 0;
            return;
        }
        cuda::NothrowDeviceGuard guard(device_id);
        for (int i = 0; i < 2; ++i) {
            std::lock_guard<std::mutex> slk(slots[static_cast<std::size_t>(i)].mu);
            HostEmbedStageSlot& s = slots[static_cast<std::size_t>(i)];
            if (s.in_flight && s.done) {
                cuda::drain_teardown(s.done);
                s.in_flight = false;
            }
            s.done.reset();
            s.buf.reset();
        }
        active_slots = 0;
        cursor = 0;
        pin_failed = false;
        failed_pin_limit = 0;
    }
};

std::array<HostEmbedStageRing, k_max_stage_devices>& host_embed_stage_rings() noexcept {
    static auto* rings = new std::array<HostEmbedStageRing, k_max_stage_devices>{};
    return *rings;
}

HostEmbedStageRing& host_embed_stage_ring() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev = 0;
    }
    dev = std::clamp(dev, 0, k_max_stage_devices - 1);
    return host_embed_stage_rings()[static_cast<std::size_t>(dev)];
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
                        Tensor<__nv_bfloat16> out) const {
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
        kernels::norm::rms_norm(out.data, norm_w, tokens, dim(), norm_eps, out.data, c.stream);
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
                             Tensor<__nv_bfloat16> out) const {
    const int tokens = static_cast<int>(host_token_ids.size());
    if (out.rows != tokens || out.cols != dim() || dim() <= 0) {
        throw std::invalid_argument("Embedding::forward_host: shape mismatch");
    }
    if (table.format != weights::DenseFormat::bf16) {
        throw std::invalid_argument("Embedding::forward_host: requires bf16 host table");
    }
    if (tokens == 0 || c.is_measuring()) return;
    if (table.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("Embedding::forward_host: null pointer");
    }

    const auto* base = static_cast<const __nv_bfloat16*>(table.data);
    const std::size_t row_bytes = std::size_t(dim()) * sizeof(__nv_bfloat16);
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
        HostEmbedStageRing& ring = host_embed_stage_ring();
        std::size_t slab_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(ring.mu);
            if (ring.ensure_pinned_locked()) {
                slab_bytes = ring.slots[0].buf.bytes();
            }
        }
        if (slab_bytes > 0) {
            auto run_slot_copy = [&](auto&& fill_and_copy) {
                int idx = 0;
                {
                    std::lock_guard<std::mutex> lk(ring.mu);
                    if (!ring.ensure_pinned_locked()) return false;
                    idx = ring.next_slot_index_locked();
                }
                HostEmbedStageSlot& slot = ring.slots[static_cast<std::size_t>(idx)];
                std::lock_guard<std::mutex> slk(slot.mu);
                if (!slot.buf || !slot.buf.is_pinned()) return false;
                if (slot.in_flight && slot.done) {
                    cuda::sync_stage(slot.done);
                    slot.in_flight = false;
                }
                fill_and_copy(slot.buf.data(), slot.buf.bytes());
                try {
                    slot.done.record(c.stream);
                    slot.in_flight = true;
                } catch (...) {
                    cuda::drain_teardown(c.stream);
                    slot.in_flight = false;
                    throw;
                }
                return true;
            };
            bool all_staged = true;
            if (row_bytes <= slab_bytes) {
                const int rows_per_chunk = static_cast<int>(slab_bytes / row_bytes);
                for (int t0 = 0; t0 < tokens; t0 += rows_per_chunk) {
                    const int chunk = std::min(rows_per_chunk, tokens - t0);
                    const bool ok = run_slot_copy([&](void* buf_ptr, std::size_t) {
                        auto* dst = reinterpret_cast<__nv_bfloat16*>(buf_ptr);
                        for (int i = 0; i < chunk; ++i) {
                            const std::int32_t id =
                                host_token_ids[static_cast<std::size_t>(t0 + i)];
                            std::memcpy(dst + std::size_t(i) * std::size_t(dim()),
                                        base + std::size_t(id) * std::size_t(dim()), row_bytes);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(out.row(t0), dst,
                                                   std::size_t(chunk) * row_bytes,
                                                   cudaMemcpyHostToDevice, c.stream));
                    });
                    if (!ok) {
                        all_staged = false;
                        break;
                    }
                }
            } else {
                const auto* base_bytes = static_cast<const std::byte*>(table.data);
                for (int t = 0; t < tokens && all_staged; ++t) {
                    const std::int32_t id = host_token_ids[static_cast<std::size_t>(t)];
                    const std::byte* row_src = base_bytes + std::size_t(id) * row_bytes;
                    auto* row_dst = reinterpret_cast<std::byte*>(out.row(t));
                    for (std::size_t off = 0; off < row_bytes; off += slab_bytes) {
                        const std::size_t chunk_bytes = std::min(slab_bytes, row_bytes - off);
                        const bool ok = run_slot_copy([&](void* buf_ptr, std::size_t) {
                            std::memcpy(buf_ptr, row_src + off, chunk_bytes);
                            CUDA_CHECK(cudaMemcpyAsync(row_dst + off, buf_ptr, chunk_bytes,
                                                       cudaMemcpyHostToDevice, c.stream));
                        });
                        if (!ok) {
                            all_staged = false;
                            break;
                        }
                    }
                }
            }
            if (all_staged) {
                copied = true;
            } else {
                fallback_note = "Embedding::forward_host: pinned staging released mid-copy";
            }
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
        kernels::norm::rms_norm(out.data, norm_w, tokens, dim(), norm_eps, out.data, c.stream);
    }
}

void release_host_embed_staging() noexcept {
    auto& rings = host_embed_stage_rings();
    for (int d = 0; d < k_max_stage_devices; ++d) {
        rings[static_cast<std::size_t>(d)].release(d);
    }
}

}
