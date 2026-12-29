#include "cuda/graph.h"

#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/probe.h"

#include <cstddef>
#include <exception>
#include <stdexcept>
#include <utility>

namespace seppia::cuda {
namespace {

using mem::Resource;
using mem::ResourceKind;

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
void run_scoped_cuda_op(int device, Stream stream, const char* operation, Fn&& call) {
    const Resource target{ResourceKind::device, device};
    auto scope = memory_ledger().lock_scope(target);
    auto sample_fenced = [&] {
        try {
            sync_setup(stream);
            scope.sample(observe_memory);
        } catch (...) {
            scope.poison();
            throw;
        }
    };
    sample_fenced();
    scope.verify();
    std::exception_ptr error;
    try {
        const auto status = call();
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw mem::Exhausted(target, operation);
        }
        check(status, operation, __FILE__, __LINE__);
    } catch (...) {
        error = std::current_exception();
    }
    sample_fenced();
    if (error) {
        try {
            std::rethrow_exception(error);
        } catch (const mem::Exhausted&) {
            scope.verify();
            throw;
        }
    }
    scope.verify();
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
        if (status != cudaSuccess) clear_nonfatal_error();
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
                clear_nonfatal_error();
            } else {
                CUDA_CHECK(status);
            }
        } else {
            clear_nonfatal_error();
        }
    } else {
        clear_nonfatal_error();
    }
}

}  // namespace

void trim_device_mem_pools(Stream stream) noexcept { release_graphs_and_trim(stream, {}); }

void release_graphs_and_trim(Stream stream, const std::function<void()>& close_graphs) noexcept {
    try {
        require_uncaptured(stream);
        int device = -1;
        CUDA_CHECK(cudaGetDevice(&device));
        const Resource target{ResourceKind::device, device};
        auto scope = memory_ledger().lock_scope(target);
        try {
            sync_setup(stream);
            std::exception_ptr error;
            try {
                if (close_graphs) close_graphs();
                trim_pools_on_device(device);
            } catch (...) {
                error = std::current_exception();
            }
            sync_setup(stream);
            scope.sample(observe_memory);
            if (error) std::rethrow_exception(error);
        } catch (...) {
            scope.poison();
            throw;
        }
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
    run_scoped_cuda_op(result.device_, stream, "cudaGraphCreate",
                       [&] { return cudaGraphCreate(&result.graph_, 0); });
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
    DeviceScope scope(device_);
    require_uncaptured(upload_stream);
    Graph next;
    next.device_ = device_;
    next.done_event_ = Event::create(cudaEventDisableTiming);
    next.last_stream_id_ = stream_id_of(upload_stream);
    next.ledger_ = ledger_ ? ledger_ : memory_ledger().state();
    try {
        run_scoped_cuda_op(device_, upload_stream, "cudaGraphInstantiateWithFlags", [&] {
            return cudaGraphInstantiateWithFlags(&next.exec_, graph_,
                                                 cudaGraphInstantiateFlagUseNodePriority);
        });
    } catch (const Error& error) {
        if (error.code() != cudaErrorNotSupported || next.exec_) throw;
        clear_nonfatal_error();
        perf::state().note("graph_node_priority_unsupported",
                           "CUDA graph node priorities unavailable, using default flags");
        run_scoped_cuda_op(device_, upload_stream, "cudaGraphInstantiate",
                           [&] { return cudaGraphInstantiate(&next.exec_, graph_, 0); });
    }
    if (!next.exec_) throw std::logic_error("CUDA returned an empty graph executable");
    run_scoped_cuda_op(device_, upload_stream, "cudaGraphUpload",
                       [&] { return cudaGraphUpload(next.exec_, upload_stream); });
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
    DeviceScope scope(device_);
    require_uncaptured(stream);
    if (!done_event_) done_event_ = Event::create(cudaEventDisableTiming);
    const unsigned long long sid = stream_id_of(stream);
    if (event_armed_ && (sid == 0 || last_stream_id_ != sid)) {
        done_event_.wait(stream);
    }
    if (has_replayed_) {
        CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    } else {
        bool launched = false;
        try {
            run_scoped_cuda_op(device_, stream, "cudaGraphLaunch", [&] {
                const cudaError_t status = cudaGraphLaunch(exec_, stream);
                if (status == cudaSuccess) launched = true;
                return status;
            });
            has_replayed_ = true;
        } catch (const mem::Exhausted&) {
            if (launched) has_replayed_ = true;
            throw;
        }
    }
    arm_done_event(stream);
    last_stream_id_ = sid;
}

void Graph::close() {
    if (!exec_ && !graph_) return;
    DeviceScope scope(device_);
    cudaError_t first_err = cudaSuccess;
    if (exec_) {
        const cudaError_t st = cudaGraphExecDestroy(std::exchange(exec_, nullptr));
        if (st != cudaSuccess) {
            clear_nonfatal_error();
            first_err = st;
        }
    }
    if (graph_) {
        const cudaError_t st = cudaGraphDestroy(std::exchange(graph_, nullptr));
        if (st != cudaSuccess) {
            clear_nonfatal_error();
            if (first_err == cudaSuccess) first_err = st;
        }
    }
    has_replayed_ = false;
    check(first_err, "cuda::Graph::close", __FILE__, __LINE__);
}

void Graph::release() {
    if (!exec_ && !graph_) return;
    if (t_capture_depth > 0) {
        throw std::logic_error("cannot release a graph during stream capture");
    }
    DeviceScope scope(device_);
    const Resource target{ResourceKind::device, device_};
    auto destroy_raw = [&] {
        std::exception_ptr err;
        if (exec_) {
            const cudaError_t st = cudaGraphExecDestroy(std::exchange(exec_, nullptr));
            if (st != cudaSuccess) {
                clear_nonfatal_error();
                if (!err) err = std::make_exception_ptr(Error(st, "cudaGraphExecDestroy failed"));
            }
        }
        if (graph_) {
            const cudaError_t st = cudaGraphDestroy(std::exchange(graph_, nullptr));
            if (st != cudaSuccess) {
                clear_nonfatal_error();
                if (!err) err = std::make_exception_ptr(Error(st, "cudaGraphDestroy failed"));
            }
        }
        if (err) std::rethrow_exception(err);
    };
    try {
        auto lock = mem::Ledger::lock_scope(ledger_, target);
        auto fence = [&] {
            if (event_armed_ && done_event_) {
                sync_setup(done_event_);
                event_armed_ = false;
            }
        };
        try {
            fence();
            std::exception_ptr err;
            try {
                destroy_raw();
            } catch (...) {
                err = std::current_exception();
            }
            fence();
            lock.sample(observe_memory);
            if (err) std::rethrow_exception(err);
        } catch (...) {
            lock.poison();
            throw;
        }
    } catch (...) {
        event_armed_ = false;
        if (exec_ || graph_) {
            try {
                destroy_raw();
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
        mem::Ledger::fail_cleanup(ledger_, "CUDA graph release");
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
    run_scoped_cuda_op(result.device_, capture_stream, "cudaGraphConditionalHandleCreate", [&] {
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
