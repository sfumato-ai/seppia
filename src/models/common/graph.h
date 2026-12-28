#pragma once

#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "models/common/graph_host.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <exception>
#include <variant>

namespace seppia::model {

struct CudaGraphOps {
    template <class Fn>
    static void with_prepare_budget(std::size_t floor_bytes, Fn&& body) {
        int device = -1;
        CUDA_CHECK(cudaGetDevice(&device));
        auto& ledger = cuda::memory_ledger();
        const admission::Resource target{admission::ResourceKind::device, device};
        const admission::Ledger::Budget budget(ledger, {{target, floor_bytes, {}}});
        ledger.refresh(cuda::observe_memory, false, {&target, 1});
        ledger.verify({&target, 1});
        body();
    }

    template <class Fn>
    static void release_and_trim(Stream stream, Fn&& destroy_handles) noexcept {
        cuda::release_graphs_and_trim(stream, std::forward<Fn>(destroy_handles));
    }

    static const char* capture_unsupported_reason(const std::exception& error) noexcept {
        const auto* device_error = dynamic_cast<const cuda::Error*>(&error);
        if (!device_error) return nullptr;
        const int code = device_error->code();
        const bool is_capture =
            code == cudaErrorStreamCaptureUnsupported ||
            code == cudaErrorStreamCaptureInvalidated ||
            code == cudaErrorStreamCaptureMerge ||
            code == cudaErrorStreamCaptureUnmatched ||
            code == cudaErrorStreamCaptureUnjoined ||
            code == cudaErrorStreamCaptureIsolation ||
            code == cudaErrorStreamCaptureImplicit;
        if (!is_capture) return nullptr;
        (void)cudaGetLastError();
        return cudaGetErrorName(static_cast<cudaError_t>(code));
    }
};

template <class Key, class Payload = std::monostate>
using GraphCacheEntry = BasicGraphCacheEntry<Key, Payload, cuda::Graph>;

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries>
using GraphCache = BasicGraphCache<Key, Payload, MaxEntries, cuda::Graph, CudaGraphOps, false>;

template <class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries>
using StepGraphCache = BasicGraphCache<StepKey, Payload, MaxEntries, cuda::Graph, CudaGraphOps, true>;

}  // namespace seppia::model
