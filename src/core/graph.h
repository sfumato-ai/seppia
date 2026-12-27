#pragma once

#include "core/admission.h"
#include "core/stream.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <functional>
#include <memory>

namespace seppia::cuda {

class Graph {
  public:
    Graph() noexcept = default;
    ~Graph() noexcept;

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&& other) noexcept;
    Graph& operator=(Graph&& other) noexcept;

    void capture(Stream stream, const std::function<void()>& body);
    void instantiate(Stream upload_stream = nullptr);
    void launch(Stream stream) const;
    void release();
    void reset() noexcept;
    void destroy_handles();

    bool is_ready() const noexcept { return exec_ != nullptr; }
    bool has_replayed() const noexcept { return exec_ && has_replayed_; }

#if CUDART_VERSION >= 12080
    using ConditionalHandle = cudaGraphConditionalHandle;

    static Graph capture_switch(Stream capture_stream, Stream upload_stream, int branch_count,
                                const std::function<void(Stream, ConditionalHandle)>& head,
                                const std::function<void(Stream, int)>& branch);
#endif

  private:
    static Graph create(Stream stream);
    void arm_done_event(Stream stream) const;

    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    int device_ = -1;
    mutable Event done_event_;
    mutable unsigned long long last_stream_id_ = 0;
    mutable bool event_armed_ = false;
    mutable bool has_replayed_ = false;
    std::shared_ptr<admission::Ledger::State> ledger_;
};

void trim_device_mem_pools(Stream stream) noexcept;
void release_graphs_and_trim(Stream stream, const std::function<void()>& destroy_handles) noexcept;

}  // namespace seppia::cuda
