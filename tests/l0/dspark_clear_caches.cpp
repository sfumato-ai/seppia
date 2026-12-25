#include "core/capacity.h"
#include "core/memory.h"
#include "l0_common.h"
#include "models/common/spec/suffix_hybrid.h"
#include "models/inkling2/dspark.h"
#include "test_support.h"

#include <type_traits>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

static_assert(std::is_same_v<decltype(&draft::Dspark::clear_caches), void (draft::Dspark::*)()>);

void test_dspark_clear_caches_contract_and_graph_pool_trim(const GpuContext& ctx) {
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    {
        VramScope vram_guard;
        DeviceArray<int32_t> dst(std::vector<int32_t>{11});
        DeviceArray<int32_t> src(std::vector<int32_t>{77});
        cuda::Graph commit_graph;
        commit_graph.capture(ctx.stream.get(), [&] {
            CUDA_CHECK(cudaMemcpyAsync(dst.get(), src.get(), sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, ctx.stream.get()));
        });
        commit_graph.instantiate(ctx.stream.get());
        commit_graph.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(dst.download()[0], 77);

        commit_graph.reset();
        cuda::trim_device_mem_pools(ctx.stream.get());
        SEPPIA_TEST_CHECK(!commit_graph.is_ready());

        CUDA_CHECK(cudaMemsetAsync(dst.get(), 0, sizeof(int32_t), ctx.stream.get()));
        commit_graph.capture(ctx.stream.get(), [&] {
            CUDA_CHECK(cudaMemcpyAsync(dst.get(), src.get(), sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, ctx.stream.get()));
        });
        commit_graph.instantiate(ctx.stream.get());
        commit_graph.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(dst.download()[0], 77);
        commit_graph.reset();
        cuda::trim_device_mem_pools(ctx.stream.get());
        ctx.sync();
    }
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("dspark_clear_caches", [] {
        GpuContext ctx;
        test_dspark_clear_caches_contract_and_graph_pool_trim(ctx);
    });
}
