#include "l0_common.h"

#include "models/common/logprob_capture.h"

#include <cmath>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_capture_drain_k_positive(DeviceArray<float>& dev0, DeviceArray<float>& dev1,
                                   GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 2, 2, 0, nullptr));
    SEPPIA_TEST_CHECK(cap.active());

    const std::vector<float> row0 = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> row1 = {10.0f, -1.0f, 3.5f, 0.25f};
    dev0.upload(row0);
    cap.capture(dev0.get(), ctx.stream.get());
    dev1.upload(row1);
    cap.capture(dev1.get(), ctx.stream.get());

    std::vector<TokenLogprob> seen;
    const std::vector<int32_t> toks = {0, 2};
    cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
        seen.assign(rows.begin(), rows.end());
    });
    SEPPIA_TEST_EQ(seen.size(), std::size_t{2});
    SEPPIA_TEST_EQ(seen[0].token_id, 0);
    SEPPIA_TEST_EQ(seen[0].top.size(), std::size_t{2});
    SEPPIA_TEST_EQ(seen[0].top[0].token_id, 3);
    SEPPIA_TEST_CHECK(seen[0].logprob < seen[0].top[0].logprob);
    SEPPIA_TEST_EQ(seen[1].token_id, 2);
    SEPPIA_TEST_EQ(seen[1].top[0].token_id, 0);

    seen.clear();
    cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
        seen.assign(rows.begin(), rows.end());
    });
    SEPPIA_TEST_EQ(seen.size(), std::size_t{0});
}

void test_capture_drain_k_zero(DeviceArray<float>& dev, GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 0, 2, 0, nullptr));
    SEPPIA_TEST_CHECK(cap.active());
    dev.upload(std::vector<float>{0.5f, 1.5f, 2.5f, -0.5f});
    cap.capture(dev.get(), ctx.stream.get());
    std::vector<TokenLogprob> seen;
    const std::vector<int32_t> toks = {2};
    cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
        seen.assign(rows.begin(), rows.end());
    });
    SEPPIA_TEST_EQ(seen.size(), std::size_t{1});
    SEPPIA_TEST_EQ(seen[0].token_id, 2);
    SEPPIA_TEST_EQ(seen[0].top.size(), std::size_t{0});
    double m = 2.5;
    double sum = 0.0;
    for (float v : {0.5f, 1.5f, 2.5f, -0.5f}) {
        sum += std::exp(static_cast<double>(v) - m);
    }
    SEPPIA_TEST_NEAR(seen[0].logprob, 2.5 - (m + std::log(sum)), 1e-5);
}

void test_ring_wraparound(DeviceArray<float>& dev0, DeviceArray<float>& dev1, GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 1, 2, 0, nullptr));
    for (int round = 0; round < 3; ++round) {
        for (int slot = 0; slot < 2; ++slot) {
            DeviceArray<float>& dev = slot == 0 ? dev0 : dev1;
            const float base = static_cast<float>(round * 2 + slot);
            dev.upload(std::vector<float>{base, base + 1.0f, base + 2.0f, base + 3.0f});
            cap.capture(dev.get(), ctx.stream.get());
        }
        std::vector<TokenLogprob> seen;
        const std::vector<int32_t> toks = {1, 0};
        cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
            seen.assign(rows.begin(), rows.end());
        });
        SEPPIA_TEST_EQ(seen.size(), std::size_t{2});
        SEPPIA_TEST_EQ(seen[0].token_id, 1);
        SEPPIA_TEST_EQ(seen[1].token_id, 0);
    }
}

void test_overflow_guard(DeviceArray<float>& dev, GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 1, 2, 0, nullptr));
    dev.upload(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    cap.capture(dev.get(), ctx.stream.get());
    cap.capture(dev.get(), ctx.stream.get());
    bool threw = false;
    try {
        cap.capture(dev.get(), ctx.stream.get());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

void test_inactive_is_inert() {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(!cap.active());
    bool emitted = false;
    cap.drain(std::span<const int32_t>(), [&](std::span<const TokenLogprob>) {
        emitted = true;
    });
    SEPPIA_TEST_CHECK(!emitted);
    cap.capture(nullptr, nullptr);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("models_logprob_capture_gpu", [] {
        GpuContext ctx;
        DeviceArray<float> dev0(4);
        DeviceArray<float> dev1(4);
        test_inactive_is_inert();
        test_capture_drain_k_positive(dev0, dev1, ctx);
        test_capture_drain_k_zero(dev0, ctx);
        test_ring_wraparound(dev0, dev1, ctx);
        test_overflow_guard(dev0, ctx);
    });
}
