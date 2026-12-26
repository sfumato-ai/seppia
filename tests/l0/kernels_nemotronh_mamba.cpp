#include "l0_common.h"
#include "models/nemotronh/mamba.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
using namespace seppia::models::nemotronh;
using Bf16 = __nv_bfloat16;
using Values = std::vector<Bf16>;

Values samples(Rng& rng, int count, float scale, float offset = 0.0f) {
    Values out(count);
    for (auto& x : out) {
        x = __float2bfloat16_rn(offset + scale * (static_cast<int>(rng.next() % 33) - 16));
    }
    return out;
}

struct Fixture {
    Rng rng{42};
    Values conv = samples(rng, 6144 * 4, 0.03125f);
    Values bias = samples(rng, 6144, 0.015625f);
    Values a_log = samples(rng, 64, 0.125f);
    Values d = samples(rng, 64, 0.0625f);
    Values dt_bias = samples(rng, 64, 0.125f, -1.0f);
    Values norm = samples(rng, 4096, 0.03125f, 1.0f);
    Values projected;

    explicit Fixture(int rows) : projected(samples(rng, rows * 10368, 0.0625f)) {
        for (int t = 0; t < rows; ++t) {
            auto* row = projected.data() + t * 10368;
            row[10240 + t % 64] = __float2bfloat16_rn(23.0f);
            row[10240 + (t + 1) % 64] = __float2bfloat16_rn(-25.0f);
            std::fill_n(row + 10304, 64, __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN()));
        }
    }
};

struct Reference {
    std::vector<double> state = std::vector<double>(4096 * 128);
    std::vector<double> output;

    explicit Reference(const Fixture& w, int rows) : output(rows * 4096) {
        std::array<double, 6144> mixed{};
        for (int t = 0; t < rows; ++t) {
            const auto* input = w.projected.data() + t * 10368;
            auto* y = output.data() + t * 4096;
            for (int col = 0; col < 6144; ++col) {
                double sum = to_f64(w.bias[col]);
                for (int lag = 0; lag <= std::min(t, 3); ++lag) {
                    sum += to_f64(input[4096 + col - lag * 10368]) *
                           to_f64(w.conv[4 * col + 3 - lag]);
                }
                mixed[col] = to_f64(__float2bfloat16_rn(static_cast<float>(silu_f64(sum))));
            }
            for (int h = 0; h < 64; ++h) {
                const double raw = to_f64(input[10240 + h]) + to_f64(w.dt_bias[h]);
                const double dt = std::log1p(std::exp(raw));
                const double decay = std::exp(-std::exp(to_f64(w.a_log[h])) * dt);
                const auto* b = mixed.data() + 4096 + (h / 8) * 128;
                const auto* c = b + 1024;
                for (int col = h * 64; col < (h + 1) * 64; ++col) {
                    auto* s = state.data() + col * 128;
                    double value = mixed[col] * to_f64(w.d[h]);
                    for (int k = 0; k < 128; ++k) {
                        s[k] = decay * s[k] + dt * mixed[col] * b[k];
                        value += s[k] * c[k];
                    }
                    y[col] = value * silu_f64(to_f64(input[col]));
                }
            }
            for (int first = 0; first < 4096; first += 512) {
                double sum = 0.0;
                for (int i = first; i < first + 512; ++i) sum += y[i] * y[i];
                const double rms = std::sqrt(sum / 512.0 + 1e-5);
                for (int i = first; i < first + 512; ++i) y[i] *= to_f64(w.norm[i]) / rms;
            }
        }
    }
};

template <class T>
void check_exact(const std::vector<T>& actual, const std::vector<T>& expected) {
    SEPPIA_TEST_EQ(actual.size(), expected.size());
    SEPPIA_TEST_CHECK(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)) == 0);
}

void check_reference(const Reference& ref, const Values& out, const std::vector<float>& state) {
    const double output_error = rel_l2(out, ref.output);
    const double state_error = max_abs(state, ref.state);
    std::printf("mamba2 vs FP64: output relative L2 %.8g, state max abs %.8g\n",
                output_error, state_error);
    SEPPIA_TEST_CHECK(state_error < 1e-5);
    SEPPIA_TEST_CHECK(output_error < 0.002);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double expected = ref.output[i];
        SEPPIA_TEST_NEAR(to_f64(out[i]), expected, std::abs(expected) / 256 + 2e-5);
    }
}

void test_scan(Stream stream, int rows) {
    const Fixture host(rows);
    const Reference ref(host, rows);
    DeviceArray<Bf16> conv(host.conv), bias(host.bias), a_log(host.a_log);
    DeviceArray<Bf16> d(host.d), dt_bias(host.dt_bias), norm(host.norm);
    DeviceArray<Bf16> projected(host.projected), out(rows * k_mamba_output_cols);
    DeviceArray<Bf16> history(k_mamba_history_elems);
    DeviceArray<float> temporal(k_mamba_temporal_elems);
    const MambaWeights weights{conv.get(), bias.get(), a_log.get(), d.get(), dt_bias.get(), norm.get()};
    const MambaState state{history.get(), temporal.get()};
    auto measure = nn::Ctx::measure();
    mamba(measure, {}, {}, nullptr, nullptr, rows);
    DeviceArray<std::byte> scratch(measure.total_bytes());
    auto ctx = nn::Ctx::over(scratch.get(), scratch.bytes(), stream);
    const auto reset = [&] {
        temporal.zero(stream);
        history.zero(stream);
        scratch.poison_nan(stream);
    };
    const auto step = [&](int offset, int n) {
        mamba(ctx, weights, state, projected.get() + offset * k_mamba_projection_cols,
              out.get() + offset * k_mamba_output_cols, n);
        SEPPIA_TEST_EQ(ctx.scratch.offset, 0u);
    };
    SEPPIA_TEST_THROWS(step(0, 0), std::runtime_error);
    SEPPIA_TEST_THROWS(step(0, 2049), std::runtime_error);
    SEPPIA_TEST_THROWS(mamba(ctx, {}, state, projected.get(), out.get(), 1), std::runtime_error);
    SEPPIA_TEST_THROWS(mamba(ctx, weights, {}, projected.get(), out.get(), 1), std::runtime_error);
    reset();
    step(0, rows);
    cuda::sync_download(stream);
    SEPPIA_TEST_EQ(ctx.total_bytes(), measure.total_bytes());
    const auto expected = out.download();
    const auto expected_state = temporal.download();
    const auto expected_history = history.download();
    check_reference(ref, expected, expected_state);
    for (int i = 0; i < 3; ++i) {
        const auto* x = host.projected.data() + (rows - 3 + i) * 10368 + 4096;
        SEPPIA_TEST_CHECK(std::memcmp(expected_history.data() + i * 6144, x, 6144 * sizeof(Bf16)) == 0);
    }

    for (int split : {1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 127, 128}) {
        if (split >= rows) break;
        reset();
        out.poison_nan(stream);
        step(0, split);
        step(split, rows - split);
        cuda::sync_download(stream);
        check_exact(out.download(), expected);
        check_exact(temporal.download(), expected_state);
        check_exact(history.download(), expected_history);
    }
    verify_graph_capture_parity(stream, [&] {
        step(0, rows - 1);
        step(rows - 1, 1);
    }, out, reset);
    check_exact(out.download(), expected);
    check_exact(temporal.download(), expected_state);
    check_exact(history.download(), expected_history);
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const bool fast = argc > 1 && std::strcmp(argv[1], "--fast") == 0;
    const bool long_run = argc > 1 && std::strcmp(argv[1], "--long") == 0;
    return seppia::test::run("kernels_nemotronh_mamba", [&] {
        const auto stream = cuda::OwnedStream::create();
        test_scan(stream.get(), fast ? 17 : long_run ? 2048 : 129);
    });
}
