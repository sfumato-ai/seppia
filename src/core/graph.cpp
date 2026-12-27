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

thread_local int t_capture_depth = 0;

struct CaptureDepthScope {
    CaptureDepthScope() noexcept { ++t_capture_depth; }
    ~CaptureDepthScope() noexcept { --t_capture_depth; }
};

unsigned long long stream_id_of(Stream stream) noexcept {
    unsigned long long id = 0;
    if (cudaStreamGetId(stream, &id) != cudaSuccess) {
        clear_nonfatal_error();
        return 0;
    }
    return id;
}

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
        const CaptureDepthScope depth;
        body();
    } catch (...) {
        const auto status = cudaStreamEndCapture(stream, &captured);
        if (status != cudaSuccess) (void)cudaGetLastError();
        if (captured != nullptr && captured != target) {
            (void)cudaGraphDestroy(captured);
        }
        throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    if (captured != target) throw std::logic_error("capture did not return its target graph");
}

void trim_pools_on_device(int device) {
    CUDA_CHECK(cudaDeviceGraphMemTrim(device));
    int pools_supported = 0;
    if (cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, device) ==
            cudaSuccess &&
        pools_supported != 0) {
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess && pool != nullptr) {
            const cudaError_t status = cudaMemPoolTrimTo(pool, 0);
            if (status == cudaErrorNotSupported) {
                (void)cudaGetLastError();
            } else {
                CUDA_CHECK(status);
            }
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
}

}  // namespace

void trim_device_mem_pools(Stream stream) noexcept {
    release_graphs_and_trim(stream, {});
}

void release_graphs_and_trim(Stream stream, const std::function<void()>& destroy_handles) noexcept {
    try {
        require_uncaptured(stream);
        int device = -1;
        CUDA_CHECK(cudaGetDevice(&device));
        const Resource target{ResourceKind::device, device};
        memory_ledger().release_opaque(
            [&] { sync_setup(stream); }, observe_memory,
            [&] {
                if (destroy_handles) destroy_handles();
                trim_pools_on_device(device);
            },
            target);
    } catch (...) {
        memory_ledger().fail_cleanup("cuda::trim_device_mem_pools");
    }
}

Graph::~Graph() noexcept { reset(); }

Graph::Graph(Graph&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)),
      exec_(std::exchange(other.exec_, nullptr)),
      device_(other.device_),
      done_event_(std::move(other.done_event_)),
      last_stream_id_(std::exchange(other.last_stream_id_, 0)),
      event_armed_(std::exchange(other.event_armed_, false)),
      has_replayed_(std::exchange(other.has_replayed_, false)),
      ledger_(std::move(other.ledger_)) {}

Graph& Graph::operator=(Graph&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = std::exchange(other.graph_, nullptr);
        exec_ = std::exchange(other.exec_, nullptr);
        device_ = other.device_;
        done_event_ = std::move(other.done_event_);
        last_stream_id_ = std::exchange(other.last_stream_id_, 0);
        event_armed_ = std::exchange(other.event_armed_, false);
        has_replayed_ = std::exchange(other.has_replayed_, false);
        ledger_ = std::move(other.ledger_);
    }
    return *this;
}

Graph Graph::create(Stream stream) {
    require_uncaptured(stream);
    Graph result;
    result.last_stream_id_ = stream_id_of(stream);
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
    next.done_event_ = Event::create(cudaEventDisableTiming);
    next.last_stream_id_ = stream_id_of(upload_stream);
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
    next.arm_done_event(upload_stream);
    release();
    *this = std::move(next);
}

void Graph::arm_done_event(Stream stream) const {
    try {
        done_event_.record(stream);
        event_armed_ = true;
    } catch (...) {
        drain_teardown(stream);
        event_armed_ = false;
        throw;
    }
}

void Graph::launch(Stream stream) const {
    if (!exec_) throw std::logic_error("cuda::Graph::launch: empty executable");
    DeviceGuard guard(device_);
    if (!done_event_) done_event_ = Event::create(cudaEventDisableTiming);
    const unsigned long long sid = stream_id_of(stream);
    if (event_armed_ && (sid == 0 || last_stream_id_ != sid)) {
        done_event_.wait(stream);
    }
    if (has_replayed_) {
        CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    } else {
        require_uncaptured(stream);
        const Resource target{ResourceKind::device, device_};
        bool launched = false;
        try {
            memory_ledger().opaque(
                [&] { sync_setup(stream); }, observe_memory,
                [&] {
                    const cudaError_t status = cudaGraphLaunch(exec_, stream);
                    if (status == cudaErrorMemoryAllocation) {
                        (void)cudaGetLastError();
                        throw admission::Exhausted(target, "cudaGraphLaunch");
                    }
                    check(status, "cudaGraphLaunch", __FILE__, __LINE__);
                    launched = true;
                },
                target);
            has_replayed_ = true;
        } catch (const admission::Exhausted&) {
            if (launched) has_replayed_ = true;
            throw;
        }
    }
    arm_done_event(stream);
    last_stream_id_ = sid;
}

void Graph::destroy_handles() {
    if (!exec_ && !graph_) return;
    DeviceGuard guard(device_);
    cudaError_t first_err = cudaSuccess;
    if (exec_) {
        const cudaError_t st = cudaGraphExecDestroy(std::exchange(exec_, nullptr));
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            first_err = st;
        }
    }
    if (graph_) {
        const cudaError_t st = cudaGraphDestroy(std::exchange(graph_, nullptr));
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            if (first_err == cudaSuccess) first_err = st;
        }
    }
    has_replayed_ = false;
    check(first_err, "cuda::Graph::destroy_handles", __FILE__, __LINE__);
}

void Graph::release() {
    if (!exec_ && !graph_) return;
    if (t_capture_depth > 0) {
        throw std::logic_error("cannot release a graph during stream capture");
    }
    DeviceGuard guard(device_);
    const Resource target{ResourceKind::device, device_};
    auto destroy_handles = [&] {
        std::exception_ptr err;
        if (exec_) {
            const cudaError_t st = cudaGraphExecDestroy(std::exchange(exec_, nullptr));
            if (st != cudaSuccess) {
                (void)cudaGetLastError();
                if (!err) err = std::make_exception_ptr(Error(st, "cudaGraphExecDestroy failed"));
            }
        }
        if (graph_) {
            const cudaError_t st = cudaGraphDestroy(std::exchange(graph_, nullptr));
            if (st != cudaSuccess) {
                (void)cudaGetLastError();
                if (!err) err = std::make_exception_ptr(Error(st, "cudaGraphDestroy failed"));
            }
        }
        if (err) std::rethrow_exception(err);
    };
    try {
        admission::Ledger::release_opaque(
            ledger_,
            [&] {
                if (event_armed_ && done_event_) {
                    sync_setup(done_event_);
                    event_armed_ = false;
                }
            },
            observe_memory, destroy_handles, target);
    } catch (...) {
        event_armed_ = false;
        if (exec_ || graph_) {
            try {
                destroy_handles();
            } catch (...) {
            }
        }
        throw;
    }
    done_event_.reset();
    last_stream_id_ = 0;
    event_armed_ = false;
    has_replayed_ = false;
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
