#include "core/memory.h"
#include "core/os.h"
#include "test_support.h"

#include <cstddef>
#include <string>

namespace {

using namespace seppia;

void test_try_pin_contract() {
    std::string err;
    SEPPIA_TEST_CHECK(!cuda::try_pin(0, 0, &err).has_value());
    SEPPIA_TEST_CHECK(err.find("0 bytes") != std::string::npos);

    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("SEPPIA_HOST_PIN_LIMIT_MB") != std::string::npos);

        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        err.clear();
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, 0, "host_pin_pageable", &err));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);

        err.clear();
        SEPPIA_TEST_CHECK(buf.device_ptr(&err) == nullptr);
        SEPPIA_TEST_CHECK(err.find("cudaHostGetDevicePointer failed") != std::string::npos);
    }

    {
        test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "4");
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, std::size_t{8} << 20, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("headroom") != std::string::npos);

        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(std::size_t{5} << 20, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);

        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        err.clear();
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, std::size_t{8} << 20, "host_pin_pageable", &err));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_cuda_memory", [] { test_try_pin_contract(); });
}
