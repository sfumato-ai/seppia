#include "core/cuda/memory.h"
#include "core/host/os.h"
#include "test_support.h"

#include <cstddef>

namespace {

using namespace seppia;

void test_try_pin_contract() {
    SEPPIA_TEST_CHECK(!cuda::try_pin(0, 0).has_value());

    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0).has_value());
        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, 0));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
    }

    {
        test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "4");
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, std::size_t{8} << 20).has_value());
        SEPPIA_TEST_CHECK(!cuda::try_pin(std::size_t{5} << 20, 0).has_value());
        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, std::size_t{8} << 20));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_cuda_memory", [] { test_try_pin_contract(); });
}
