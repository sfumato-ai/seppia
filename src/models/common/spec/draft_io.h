#pragma once

#include "core/cuda_check.h"
#include "seppia/draft.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::models {

inline int download_draft_tokens(const draft::Proposal& prop, int max_tokens,
                                 int32_t* host_count_pinned, int32_t* host_tokens_pinned,
                                 Stream stream) {
    if (max_tokens <= 0 || prop.tokens_dev == nullptr) return 0;
    if (prop.host_count >= 0) {
        const int k = std::min(prop.host_count, max_tokens);
        if (k > 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                                       static_cast<std::size_t>(k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
        }
        return k;
    }
    if (prop.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(host_count_pinned, prop.count_dev, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                               static_cast<std::size_t>(max_tokens) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    const int dev_k = prop.count_dev != nullptr ? *host_count_pinned : max_tokens;
    return std::clamp(dev_k, 0, max_tokens);
}

}  // namespace seppia::models
