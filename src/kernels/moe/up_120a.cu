#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "up_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "kernels/moe/moe_device.cuh"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, bool split, bool evict_first,
             bool enable_pdl, const Shape& shape, cudaStream_t stream,
             const float2* delta_gu) {
    const bool is_nvfp4 = expert.w13_format == ExpertFormat::nvfp4;
    dispatch_tile_spec(shape, "moe::up_120a: unsupported MoE shape", [&](auto dims) {
        using D = decltype(dims);
        dispatch_bool(shape.softcap_act, [&](auto soft_c) {
            if (is_nvfp4) {
                launch_up_fast_impl<D::k_h, D::k_i, D::k_experts, 0,
                                    std::decay_t<decltype(soft_c)>::value>(
                    x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl,
                    stream, delta_gu);
            } else {
                launch_up_fast_impl<D::k_h, D::k_i, D::k_experts, 1,
                                    std::decay_t<decltype(soft_c)>::value>(
                    x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl,
                    stream, delta_gu);
            }
        });
    });
}

}  // namespace seppia::kernels::moe::detail
