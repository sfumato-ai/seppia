#pragma once

#include "core/bump.h"
#include "cuda/buffer.h"
#include "cuda/heap.h"
#include "cuda/uploader.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "weights/exl3.h"
#include "weights/io/checkpoint.h"

#include <cstddef>
#include <string_view>
#include <vector>

namespace seppia::weights {

struct Exl3ExpertSlabRequest {
    std::string_view prefix;
    std::string_view gate_name;
    std::string_view up_name;
    std::string_view down_name;
    int num_experts = 0;
    int inter = 0;
    int hidden = 0;
    std::vector<cuda::PinnedHost>* host_pinned = nullptr;
};

void verify_exl3_mcg_scalar(const checkpoint::TensorInfo& mcg_ti, cuda::Uploader& uploader,
                            std::string_view stem);

Dense upload_exl3_dense(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                        cuda::Heap& heap, Stream stream, std::string_view stem, int rows, int cols,
                        cuda::DeviceBuffer* stage = nullptr, std::size_t* gpu_bytes_out = nullptr);

Dense upload_exl3_dense(const checkpoint::Bundle& bundle, cuda::Uploader& uploader, Bump& dst_bump,
                        Stream stream, std::string_view stem, int rows, int cols,
                        cuda::DeviceBuffer* stage = nullptr, std::size_t* gpu_bytes_out = nullptr);

Expert upload_exl3_expert_slab(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                               cuda::Heap& heap, Stream stream, const Exl3ExpertSlabRequest& req,
                               cuda::DeviceBuffer* stage = nullptr,
                               std::size_t* gpu_bytes_out = nullptr);

}  // namespace seppia::weights
