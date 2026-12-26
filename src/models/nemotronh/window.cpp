#include "models/nemotronh/window.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cstdint>
#include <cstring>
#include <memory>

namespace seppia::models::nemotronh {
namespace {

struct Jobs {
    uint32_t count;
    int32_t ids[k_experts];
};

static_assert(sizeof(Jobs) <= k_window_header_bytes);

}  // namespace

void ExpertWindow::init(const kernels::moe::cache::Table& table, std::byte* pinned,
                        std::size_t bytes, std::atomic_bool& failed) {
    SEPPIA_CHECK(!table_ && pinned && reinterpret_cast<std::uintptr_t>(pinned) % 16 == 0 &&
                     bytes >= k_window_header_bytes && table.experts == k_experts &&
                     table.plane_count == kernels::moe::cache::k_max_planes &&
                     table.slots > 0 && table.slots <= k_experts && !table.fetch_scratch_slots &&
                     table.job_count() && table.job_expert,
                 "nemotronh: invalid expert window");
    void* alias = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&alias, pinned, 0));
    std::size_t offset = k_window_header_bytes;
    for (int p = 0; p < table.plane_count; ++p) {
        const auto& plane = table.planes[p];
        const auto stride = plane.stride_bytes;
        SEPPIA_CHECK(stride && stride % 16 == 0 && stride <= (bytes - offset) / k_experts &&
                         plane.src == static_cast<const std::byte*>(alias) + offset && plane.dst,
                     "nemotronh: invalid expert window layout");
        for (const auto* src : sources[p]) {
            SEPPIA_CHECK(src, "nemotronh: missing mapped expert tensor");
        }
        offset += stride * k_experts;
    }
    std::construct_at(reinterpret_cast<Jobs*>(pinned));
    table_ = &table;
    pinned_ = pinned;
    failed_ = &failed;
}

void ExpertWindow::copy_experts(const int32_t* ids, int count) const noexcept {
    auto* dst = pinned_ + k_window_header_bytes;
    for (int p = 0; p < table_->plane_count; ++p) {
        const auto stride = table_->planes[p].stride_bytes;
        for (int i = 0; i < count; ++i) {
            const int expert = ids ? ids[i] : i;
            std::memcpy(dst + stride * expert, sources[p][expert], stride);
        }
        dst += stride * k_experts;
    }
}

void CUDART_CB ExpertWindow::copy_all(void* ctx) noexcept {
    static_cast<const ExpertWindow*>(ctx)->copy_experts(nullptr, k_experts);
}

void CUDART_CB ExpertWindow::copy_misses(void* ctx) noexcept {
    const auto& self = *static_cast<const ExpertWindow*>(ctx);
    auto& jobs = *reinterpret_cast<Jobs*>(self.pinned_);
    if (!jobs.count) return;
    bool is_valid = jobs.count <= static_cast<uint32_t>(self.table_->slots);
    for (uint32_t i = 0; is_valid && i < jobs.count; ++i) {
        is_valid = jobs.ids[i] >= 0 && jobs.ids[i] < k_experts;
    }
    if (!is_valid) {
        jobs.count = 0;
        self.failed_->store(true, std::memory_order_release);
        return;
    }
    self.copy_experts(jobs.ids, static_cast<int>(jobs.count));
}

void ExpertWindow::stage_all(cudaStream_t stream) const {
    SEPPIA_CHECK(table_ && stream, "nemotronh: unbound expert window or missing stream");
    CUDA_CHECK(cudaLaunchHostFunc(stream, copy_all, const_cast<ExpertWindow*>(this)));
}

void ExpertWindow::stage_misses(cudaStream_t stream) const {
    SEPPIA_CHECK(table_ && stream, "nemotronh: unbound expert window or missing stream");
    auto* jobs = reinterpret_cast<Jobs*>(pinned_);
    CUDA_CHECK(cudaMemcpyAsync(&jobs->count, table_->job_count(), sizeof(jobs->count),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(jobs->ids, table_->job_expert, table_->slots * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaLaunchHostFunc(stream, copy_misses, const_cast<ExpertWindow*>(this)));
    CUDA_CHECK(cudaMemcpyAsync(table_->job_count(), &jobs->count, sizeof(jobs->count),
                               cudaMemcpyHostToDevice, stream));
}

}  // namespace seppia::models::nemotronh
