#include "core/graph.h"

#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/perf.h"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace seppia::cuda {
namespace {

using admission::Resource;
using admission::ResourceKind;

void require_uncaptured(Stream stream) {
    cudaStreamCaptureStatus status{};
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
        throw std::logic_error("cannot fence a stream during graph capture");
    }
}

template <class Fn>
void acquire(int device, Stream stream, const char* operation, Fn&& call) {
    const Resource target{ResourceKind::device, device};
    memory_ledger().opaque([&] { sync_setup(stream); }, observe_memory, [&] {
        const auto status = call();
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw admission::Exhausted(target, operation);
        }
        check(status, operation, __FILE__, __LINE__);
    }, target);
}

template <class Fn>
void record(Stream stream, cudaGraph_t target, Fn&& body) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, target, nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal));
    cudaGraph_t captured = nullptr;
    try {
        body();
    } catch (...) {
        const auto status = cudaStreamEndCapture(stream, &captured);
        if (status == cudaErrorStreamCaptureInvalidated) (void)cudaGetLastError();
        else CUDA_CHECK(status);
        throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    if (captured != target) throw std::logic_error("capture did not return its target graph");
}

}  // namespace

void trim_graph_mem_pool(Stream stream) noexcept {
    try {
        require_uncaptured(stream);
        int device = -1;
        CUDA_CHECK(cudaGetDevice(&device));
        const Resource target{ResourceKind::device, device};
        memory_ledger().release_opaque([&] { sync_setup(stream); }, observe_memory,
                                       [&] { CUDA_CHECK(cudaDeviceGraphMemTrim(device)); }, target);
    } catch (...) {
        memory_ledger().fail_cleanup("cudaDeviceGraphMemTrim");
    }
}

Graph::~Graph() noexcept { reset(); }

Graph::Graph(Graph&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)),
      exec_(std::exchange(other.exec_, nullptr)),
      device_(other.device_),
      last_stream_(other.last_stream_),
      has_replayed_(other.has_replayed_),
      ledger_(std::move(other.ledger_)) {}

Graph& Graph::operator=(Graph&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = std::exchange(other.graph_, nullptr);
        exec_ = std::exchange(other.exec_, nullptr);
        device_ = other.device_;
        last_stream_ = other.last_stream_;
        has_replayed_ = other.has_replayed_;
        ledger_ = std::move(other.ledger_);
    }
    return *this;
}

Graph Graph::create(Stream stream) {
    require_uncaptured(stream);
    Graph result;
    result.last_stream_ = stream;
    result.ledger_ = memory_ledger().state();
    CUDA_CHECK(cudaGetDevice(&result.device_));
    acquire(result.device_, stream, "cudaGraphCreate", [&] {
        return cudaGraphCreate(&result.graph_, 0);
    });
    return result;
}

void Graph::capture(Stream stream, const std::function<void()>& body) {
    Graph next = create(stream);
    record(stream, next.graph_, body);
    release();
    *this = std::move(next);
}

void Graph::instantiate(Stream upload_stream) {
    if (graph_ == nullptr) throw std::logic_error("cuda::Graph::instantiate: empty graph");
    DeviceGuard guard(device_);
    require_uncaptured(upload_stream);
    Graph next;
    next.device_ = device_;
    next.last_stream_ = upload_stream;
    next.ledger_ = ledger_ ? ledger_ : memory_ledger().state();
    try {
        acquire(device_, upload_stream, "cudaGraphInstantiateWithFlags", [&] {
            return cudaGraphInstantiateWithFlags(&next.exec_, graph_,
                                                  cudaGraphInstantiateFlagUseNodePriority);
        });
    } catch (const Error& error) {
        if (error.code() != cudaErrorNotSupported || next.exec_) throw;
        (void)cudaGetLastError();
        perf::state().note("graph_node_priority_unsupported",
                           "CUDA graph node priorities unavailable, using default flags");
        acquire(device_, upload_stream, "cudaGraphInstantiate", [&] {
            return cudaGraphInstantiate(&next.exec_, graph_, 0);
        });
    }
    if (!next.exec_) throw std::logic_error("CUDA returned an empty graph executable");
    acquire(device_, upload_stream, "cudaGraphUpload", [&] {
        return cudaGraphUpload(next.exec_, upload_stream);
    });
    release();
    *this = std::move(next);
}

void Graph::launch(Stream stream) const {
    if (!exec_) throw std::logic_error("cuda::Graph::launch: empty executable");
    if (has_replayed_) {
        CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    } else {
        DeviceGuard guard(device_);
        require_uncaptured(stream);
        const Resource target{ResourceKind::device, device_};
        memory_ledger().opaque([&] { sync_setup(stream); }, observe_memory,
                               [&] { CUDA_CHECK(cudaGraphLaunch(exec_, stream)); }, target);
        has_replayed_ = true;
    }
    last_stream_ = stream;
}

void Graph::release() {
    if (!exec_ && !graph_) return;
    DeviceGuard guard(device_);
    require_uncaptured(last_stream_);
    const Resource target{ResourceKind::device, device_};
    admission::Ledger::release_opaque(ledger_, [&] { sync_setup(last_stream_); }, observe_memory,
                                      [&] {
                                          if (exec_) {
                                              CUDA_CHECK(
                                                  cudaGraphExecDestroy(std::exchange(exec_, nullptr)));
                                          }
                                          if (graph_) {
                                              CUDA_CHECK(
                                                  cudaGraphDestroy(std::exchange(graph_, nullptr)));
                                          }
                                      },
                                      target);
}

void Graph::reset() noexcept {
    try {
        release();
    } catch (...) {
        admission::Ledger::fail_cleanup(ledger_, "CUDA graph release");
    }
}

#if CUDART_VERSION >= 12080
Graph Graph::capture_switch(Stream capture_stream, Stream upload_stream, int branch_count,
                            const std::function<void(Stream, ConditionalHandle)>& head,
                            const std::function<void(Stream, int)>& branch) {
    if (branch_count <= 0) {
        throw std::invalid_argument("cuda::Graph::capture_switch: branch_count must be positive");
    }
    Graph result = create(capture_stream);
    ConditionalHandle handle{};
    acquire(result.device_, capture_stream, "cudaGraphConditionalHandleCreate", [&] {
        return cudaGraphConditionalHandleCreate(&handle, result.graph_, 0, 0);
    });

    cudaGraph_t* bodies = nullptr;
    record(capture_stream, result.graph_, [&] {
        head(capture_stream, handle);
        cudaStreamCaptureStatus status{};
        cudaGraph_t g = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        std::size_t dep_count = 0;
#if CUDART_VERSION >= 13000
        const cudaGraphEdgeData* edges = nullptr;
        CUDA_CHECK(cudaStreamGetCaptureInfo(capture_stream, &status, nullptr, &g, &deps, &edges,
                                            &dep_count));
#else
        CUDA_CHECK(cudaStreamGetCaptureInfo(capture_stream, &status, nullptr, &g, &deps,
                                            &dep_count));
#endif
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = handle;
        params.conditional.type = cudaGraphCondTypeSwitch;
        params.conditional.size = static_cast<unsigned int>(branch_count);
        cudaGraphNode_t node = nullptr;
#if CUDART_VERSION >= 13000
        CUDA_CHECK(cudaGraphAddNode(&node, g, deps, edges, dep_count, &params));
        bodies = params.conditional.phGraph_out;
        CUDA_CHECK(cudaStreamUpdateCaptureDependencies(capture_stream, &node, nullptr, 1,
                                                       cudaStreamSetCaptureDependencies));
#else
        CUDA_CHECK(cudaGraphAddNode(&node, g, deps, dep_count, &params));
        bodies = params.conditional.phGraph_out;
        CUDA_CHECK(cudaStreamUpdateCaptureDependencies(capture_stream, &node, 1,
                                                       cudaStreamSetCaptureDependencies));
#endif
    });

    for (int i = 0; i < branch_count; ++i) {
        record(capture_stream, bodies[i], [&] { branch(capture_stream, i); });
    }
    result.instantiate(upload_stream);
    return result;
}
#endif

}  // namespace seppia::cuda
