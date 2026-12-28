#include "models/common/graph.h"

#include <cuda_runtime.h>

namespace seppia::models::detail {

int current_graph_device() {
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

const char* capture_unsupported_reason(const std::exception& error) noexcept {
    const auto* device_error = dynamic_cast<const cuda::Error*>(&error);
    if (!device_error) return nullptr;
    const int code = device_error->code();
    const bool is_capture = code == cudaErrorStreamCaptureUnsupported ||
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

}  // namespace seppia::models::detail
