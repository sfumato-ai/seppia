#include "core/graph.h"

#include "core/cuda_check.h"
#include "core/perf.h"

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace seppia::cuda {

cudaError_t instantiate_graph_with_priority(cudaGraphExec_t* out_exec, cudaGraph_t graph) noexcept {
#if CUDART_VERSION >= 12000
    static std::atomic<bool> use_priority{true};
    if (use_priority.load(std::memory_order_relaxed)) {
        const cudaError_t err =
            cudaGraphInstantiateWithFlags(out_exec, graph, cudaGraphInstantiateFlagUseNodePriority);
        if (err == cudaSuccess) return cudaSuccess;
        (void)cudaGetLastError();
        if (use_priority.exchange(false, std::memory_order_relaxed)) {
            perf::state().note("graph_node_priority_unsupported",
                               "cudaGraphInstantiateFlagUseNodePriority rejected; using default flags");
        }
    }
#endif
    return cudaGraphInstantiate(out_exec, graph, 0);
}

void trim_graph_mem_pool(int device_id) noexcept {
#if CUDART_VERSION >= 11040
    int dev = device_id;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
    }
    if (cudaDeviceGraphMemTrim(dev) != cudaSuccess) {
        (void)cudaGetLastError();
    }
#else
    (void)device_id;
#endif
}

Graph::~Graph() noexcept { reset(); }

Graph::Graph(Graph&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)),
      exec_(std::exchange(other.exec_, nullptr)) {}

Graph& Graph::operator=(Graph&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = std::exchange(other.graph_, nullptr);
        exec_ = std::exchange(other.exec_, nullptr);
    }
    return *this;
}

void Graph::capture(Stream stream, const std::function<void()>& body) {
    reset();
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        body();
    } catch (...) {
        cudaGraph_t discard = nullptr;
        (void)cudaStreamEndCapture(stream, &discard);
        if (discard != nullptr) (void)cudaGraphDestroy(discard);
        throw;
    }
    cudaGraph_t captured = nullptr;
    const cudaError_t err = cudaStreamEndCapture(stream, &captured);
    if (err != cudaSuccess) {
        if (captured != nullptr) (void)cudaGraphDestroy(captured);
        CUDA_CHECK(err);
    }
    graph_ = captured;
}

void Graph::instantiate(Stream upload_stream) {
    if (graph_ == nullptr) throw std::logic_error("cuda::Graph::instantiate: empty graph");
    if (exec_ != nullptr) {
        (void)cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    cudaGraphExec_t instantiated = nullptr;
    const cudaError_t err = instantiate_graph_with_priority(&instantiated, graph_);
    if (err != cudaSuccess) {
        if (instantiated != nullptr) (void)cudaGraphExecDestroy(instantiated);
        CUDA_CHECK(err);
    }
    exec_ = instantiated;
    if (upload_stream != nullptr) CUDA_CHECK(cudaGraphUpload(exec_, upload_stream));
}

void Graph::launch(Stream stream) const {
    if (exec_ == nullptr) throw std::logic_error("cuda::Graph::launch: empty executable");
    CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

void Graph::reset() noexcept {
    if (exec_ != nullptr) {
        (void)cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (graph_ != nullptr) {
        (void)cudaGraphDestroy(graph_);
        graph_ = nullptr;
    }
}

#if CUDART_VERSION >= 12080
Graph Graph::capture_switch(Stream capture_stream, Stream upload_stream, int branch_count,
                            const std::function<void(Stream, ConditionalHandle)>& head,
                            const std::function<void(Stream, int)>& branch) {
    if (branch_count <= 0) {
        throw std::invalid_argument("cuda::Graph::capture_switch: branch_count must be positive");
    }
    Graph result;
    CUDA_CHECK(cudaGraphCreate(&result.graph_, 0));

    auto capture_into = [&](cudaGraph_t target, const std::function<void()>& body) {
        CUDA_CHECK(cudaStreamBeginCaptureToGraph(capture_stream, target, nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal));
        try {
            body();
        } catch (...) {
            cudaGraph_t out = nullptr;
            (void)cudaStreamEndCapture(capture_stream, &out);
            throw;
        }
        cudaGraph_t out = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(capture_stream, &out));
    };

    ConditionalHandle handle{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, result.graph_, 0, 0));

    cudaGraph_t* bodies = nullptr;
    capture_into(result.graph_, [&] {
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
        capture_into(bodies[i], [&] { branch(capture_stream, i); });
    }
    result.instantiate(upload_stream);
    return result;
}
#endif

}  // namespace seppia::cuda
