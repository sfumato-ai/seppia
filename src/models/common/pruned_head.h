#pragma once

#include "core/log.h"
#include "core/memory.h"
#include "core/perf.h"
#include "kernels/head/pruned_unembed.h"
#include "seppia/gpu_facts.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace seppia::model {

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

    static constexpr bool supports(const weights::Dense& w) noexcept {
        return kernels::head::pruned::supports_weights(w);
    }

    std::size_t reserve_bytes(const weights::Dense& w, int vocab_rows) const noexcept {
        if (ready || !supports(w)) return 0;
        return kernels::head::pruned::reserve_bytes(std::min(w.rows, vocab_rows), w.cols);
    }

    static constexpr std::size_t guard_floor_bytes(std::size_t vram_floor_bytes,
                                                   std::size_t headroom_bytes) noexcept {
        return std::max(vram_floor_bytes, headroom_bytes);
    }

    static constexpr bool fits_usable_vram(std::size_t usable_vram_bytes, std::size_t idx_bytes,
                                           std::size_t ws_bytes) noexcept {
        return idx_bytes > 0 && ws_bytes > 0 &&
               usable_vram_bytes >= vram::sat_add(idx_bytes, ws_bytes);
    }

    static constexpr bool fits_vram(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes,
                                    bool has_nvml_free, std::size_t vram_floor_bytes,
                                    std::size_t headroom_bytes, std::size_t idx_bytes,
                                    std::size_t ws_bytes) noexcept {
        const std::size_t usable = vram::usable_above_floor(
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
        const int rows = std::min(w.rows, vocab_rows);
        if (rows <= 0) return false;
        const std::size_t idx_bytes =
            kernels::head::pruned::index_bytes(rows, w.cols).total_bytes;
        const std::size_t ws_bytes =
            kernels::head::pruned::workspace_bytes(kernels::head::pruned::k_max_rows, rows);
        const std::size_t usable_vram = vram::usable_bytes_above_floor(
            -1, guard_floor_bytes(vram_floor_bytes, headroom_bytes));
        if (!fits_usable_vram(usable_vram, idx_bytes, ws_bytes)) {
            report_oom(oom_msg);
            return false;
        }
        cuda::DeviceBuffer next_idx(idx_bytes);
        cuda::DeviceBuffer next_ws(ws_bytes);
        const kernels::head::pruned::Index next_index = kernels::head::pruned::bind_index(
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
    }
};

}  // namespace seppia::model
