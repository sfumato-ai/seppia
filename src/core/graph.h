#pragma once

#include "seppia/types.h"

#include <cuda_runtime.h>

#include <functional>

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
    void reset() noexcept;

    bool is_ready() const noexcept { return exec_ != nullptr; }

#if CUDART_VERSION >= 12080
    using ConditionalHandle = cudaGraphConditionalHandle;

    static Graph capture_switch(Stream capture_stream, Stream upload_stream, int branch_count,
                                const std::function<void(Stream, ConditionalHandle)>& head,
                                const std::function<void(Stream, int)>& branch);
#endif

  private:
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

cudaError_t instantiate_graph_with_priority(cudaGraphExec_t* out_exec, cudaGraph_t graph) noexcept;

void trim_graph_mem_pool(int device_id = -1) noexcept;

}  // namespace seppia::cuda
