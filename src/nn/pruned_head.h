#pragma once

#include "core/log.h"
#include "core/perf.h"
#include "cuda/buffer.h"
#include "cuda/probe.h"
#include "kernels/head/pruned_unembed.h"
#include "seppia/gpu_facts.h"
#include "seppia/mem.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace seppia::nn {

struct PrunedHead {
    cuda::DeviceBuffer index_buf;
    cuda::DeviceBuffer ws_buf;
    kernels::head::pruned::Index index{};
    kernels::head::pruned::Workspace ws{};
    weights::Dense weights{};
    bool ready = false;

    PrunedHead() = default;
    PrunedHead(const PrunedHead&) = delete;
    PrunedHead& operator=(const PrunedHead&) = delete;
    PrunedHead(PrunedHead&&) = delete;
    PrunedHead& operator=(PrunedHead&&) = delete;

    void reset() noexcept {
        ready = false;
        index = {};
        ws = {};
        weights = {};
        index_buf.reset();
        ws_buf.reset();
    }

    kernels::head::pruned::Handle handle() const noexcept {
        return kernels::head::pruned::Handle{index, ws, weights, ready};
    }

    void argmax_rows(const void* x_bf16, int rows, int32_t* out_ids, Stream stream,
                     kernels::head::pruned::Stats* stats_dev = nullptr, float softcap = 0.0f,
                     float* max_prob_out = nullptr, int vocab_limit = 0) const {
        const auto* const x_u16 = static_cast<const uint16_t*>(x_bf16);
        for (int r0 = 0; r0 < rows; r0 += kernels::head::pruned::k_max_rows) {
            const int cur = std::min(kernels::head::pruned::k_max_rows, rows - r0);
            kernels::head::pruned::argmax(
                x_u16 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(weights.cols), cur,
                weights, index, out_ids + r0, ws, stream, stats_dev, softcap,
                max_prob_out != nullptr ? (max_prob_out + r0) : nullptr, vocab_limit);
        }
    }

    void topk_rows(const void* x_bf16, int rows, int top_k, int32_t* ids_out, float* vals_out,
                   Stream stream, kernels::head::pruned::Stats* stats_dev = nullptr,
                   bool round_bf16_out = true, const int32_t* active_k_dev = nullptr) const {
        const auto* const x_u16 = static_cast<const uint16_t*>(x_bf16);
        for (int r0 = 0; r0 < rows; r0 += kernels::head::pruned::k_max_rows) {
            const int cur = std::min(kernels::head::pruned::k_max_rows, rows - r0);
            const std::size_t tk_off =
                static_cast<std::size_t>(r0) * static_cast<std::size_t>(top_k);
            kernels::head::pruned::topk(
                x_u16 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(weights.cols), cur,
                top_k, weights, index, ids_out + tk_off, vals_out + tk_off, ws, stream, stats_dev,
                round_bf16_out, active_k_dev);
        }
    }

    static constexpr bool supports(const weights::Dense& w) noexcept {
        return kernels::head::pruned::supports_weights(w);
    }

    static constexpr bool can_use(bool enabled, const weights::Dense& w) noexcept {
        return enabled && supports(w);
    }

    std::size_t reserve_bytes(const weights::Dense& w, int vocab_rows) const noexcept {
        if (ready || !supports(w)) return 0;
        return kernels::head::pruned::reserve_bytes(w, vocab_rows);
    }

    bool try_init(bool enabled, const weights::Dense& w, int vocab_rows, const gpu::Facts& facts,
                  Stream stream, std::size_t vram_floor_bytes = 0,
                  const char* oom_msg = "insufficient free VRAM for pruned unembed index",
                  std::size_t headroom_bytes = 0) {
        if (!can_use(enabled, w)) return false;
        return init(w, vocab_rows, facts, stream, headroom_bytes, oom_msg, vram_floor_bytes);
    }

    static constexpr std::size_t guard_floor_bytes(std::size_t vram_floor_bytes,
                                                   std::size_t headroom_bytes) noexcept {
        return std::max(vram_floor_bytes, headroom_bytes);
    }

    static constexpr bool fits_usable_vram(std::size_t usable_vram_bytes, std::size_t idx_bytes,
                                           std::size_t ws_bytes) noexcept {
        return idx_bytes > 0 && ws_bytes > 0 &&
               usable_vram_bytes >= mem::sat_add(idx_bytes, ws_bytes);
    }

    static constexpr bool fits_vram(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes,  // dead-wiring-ok: test-hook
                                    bool has_nvml_free, std::size_t vram_floor_bytes,
                                    std::size_t headroom_bytes, std::size_t idx_bytes,
                                    std::size_t ws_bytes) noexcept {
        const std::size_t usable = mem::usable_above_floor(
            cuda_free_bytes, nvml_free_bytes, has_nvml_free,
            guard_floor_bytes(vram_floor_bytes, headroom_bytes));
        return fits_usable_vram(usable, idx_bytes, ws_bytes);
    }

    static void report_oom(const char* oom_msg) {
        if (oom_msg != nullptr && oom_msg[0] != '\0') log::warn(oom_msg);
        perf::state().note_engine("pruned_unembed_oom", oom_msg);
    }

    bool init(const weights::Dense& w, int vocab_rows, const gpu::Facts& facts, Stream stream,
              std::size_t headroom_bytes, const char* oom_msg, std::size_t vram_floor_bytes = 0) {
        if (ready || !supports(w)) return ready;
        const auto [rows, idx_bytes, ws_bytes] = kernels::head::pruned::allocation(w, vocab_rows);
        if (rows <= 0) return false;
        const std::size_t usable_vram = cuda::available_vram_above_floor(
            -1, guard_floor_bytes(vram_floor_bytes, headroom_bytes));
        if (!fits_usable_vram(usable_vram, idx_bytes, ws_bytes)) {
            report_oom(oom_msg);
            return false;
        }
        try {
            cuda::DeviceBuffer next_idx(idx_bytes);
            cuda::DeviceBuffer next_ws(ws_bytes);
            auto next_index = kernels::head::pruned::bind_index(
                next_idx.data(), idx_bytes, rows, w.cols, facts.sms,
                kernels::head::pruned::default_mma_mode(facts.cc_major));
            const kernels::head::pruned::Workspace next_workspace{next_ws.data(), ws_bytes};
            weights::Dense sliced = w;
            sliced.rows = rows;
            kernels::head::pruned::build(sliced, next_index, stream);
            index_buf = std::move(next_idx);
            ws_buf = std::move(next_ws);
            index = next_index;
            ws = next_workspace;
            weights = sliced;
            ready = true;
            return true;
        } catch (const mem::Exhausted&) {
            report_oom(oom_msg);
            return false;
        }
    }
};

}  // namespace seppia::nn
