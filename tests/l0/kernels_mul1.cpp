#include "kernels/dense/mul1.h"
#include "kernels/moe/moe.h"
#include "l0_common.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace mul1 = seppia::kernels::mul1;
namespace moe = seppia::kernels::moe;
using Bf16 = __nv_bfloat16;

double decode(const uint32_t* tile, int words, int k, int n) {
    const int lane = (n % 8) * 4 + (k % 8) / 2;
    const int ordinal = lane * 8 + (k % 2) + (k / 8) * 2 + (n / 8) * 4;
    const int end = (ordinal + 1) * (words / 8) + (words == 28 ? (ordinal + 1) / 2 : 0);
    uint32_t symbol = 0;
    for (int i = end - 16; i < end; ++i) {
        const int bit = (i + words * 32) % (words * 32);
        symbol = (symbol << 1) | ((tile[bit / 32] >> (31 - bit % 32)) & 1u);
    }
    const uint32_t mix = symbol * 0x83dcd12du;
    int sum = 0;
    for (int byte = 0; byte < 4; ++byte) sum += (mix >> (8 * byte)) & 255;
    const double value = (1024.0 + sum) * f16_to_f32(0x1eee) + f16_to_f32(0xc931);
    return f16_to_f32(f32_to_f16(static_cast<float>(value)));
}

int sign(int i, int j) {
    return std::popcount(static_cast<unsigned>(i & j)) % 2 ? -1 : 1;
}

std::vector<double> rotate(const std::vector<double>& src) {
    std::vector<double> out(src.size());
    for (std::size_t first = 0; first < src.size(); first += 128) {
        for (int i = 0; i < 128; ++i) {
            double sum = 0.0;
            for (int j = 0; j < 128; ++j) sum += sign(i, j) * src[first + j];
            out[first + i] = sum / std::sqrt(128.0);
        }
    }
    return out;
}

struct Fixture {
    int inputs;
    int outputs;
    int tile_words;
    std::vector<uint32_t> trellis;
    std::vector<uint16_t> suh, svh;
    std::vector<double> dense;

    Fixture(Rng& rng, int experts, int k, int n, int words)
        : inputs(k), outputs(n), tile_words(words), trellis(experts * k / 16 * (n / 16) * words),
          suh(experts * k), svh(experts * n), dense(experts * k * n) {
        for (auto& word : trellis) word = static_cast<uint32_t>(rng.next());
        for (auto& s : suh) s = f32_to_f16(rng.next() % 2 ? -1.0f : 1.0f);
        for (auto& s : svh) s = f32_to_f16((rng.next() % 2 ? -1.0f : 1.0f) *
                                           static_cast<float>(1 + rng.next() % 8) / 64.0f);
        for (int i = 0; i < experts * k; ++i) {
            for (int j = 0; j < n; ++j) {
                const int tile = (i / 16) * (n / 16) + j / 16;
                dense[i * n + j] = decode(trellis.data() + tile * words, words, i % 16, j % 16);
            }
        }
    }
};

struct DeviceMatrix {
    DeviceArray<uint32_t> trellis;
    DeviceArray<uint16_t> suh, svh;
    mul1::Matrix matrix;

    explicit DeviceMatrix(const Fixture& f)
        : trellis(f.trellis), suh(f.suh), svh(f.svh),
          matrix{trellis.get(), suh.get(), svh.get(), f.inputs, f.outputs, f.tile_words} {}
};

void check_expand(Stream stream, Rng& rng, int inputs, int outputs, int rows) {
    Fixture f(rng, 1, inputs, outputs, 64);
    for (auto& v : f.suh) {
        v = f32_to_f16(f16_to_f32(v) * static_cast<float>(rng.next() % 17) / 16.0f);
    }
    DeviceMatrix device(f);
    DeviceArray<Bf16> out(rows * inputs);
    const auto expand = [&](const mul1::Matrix& matrix, int count) {
        mul1::expand8(matrix, count, out.get(), stream);
    };
    auto invalid = device.matrix;
    invalid.tile_words = 40;
    SEPPIA_TEST_THROWS(expand(invalid, rows), std::runtime_error);
    SEPPIA_TEST_THROWS(expand(device.matrix, outputs - 128), std::runtime_error);
    SEPPIA_TEST_THROWS(expand(device.matrix, outputs + 1), std::runtime_error);
    out.poison_nan(stream);
    expand(device.matrix, rows);
    cuda::sync_download(stream);
    const auto actual = out.download();
    std::vector<double> transposed(rows * inputs);
    for (int k = 0; k < inputs; ++k) {
        const auto base = f.dense.begin() + k * outputs;
        const auto column = rotate(std::vector<double>(base, base + outputs));
        for (int n = 0; n < rows; ++n) transposed[n * inputs + k] = column[n];
    }
    auto expected = rotate(transposed);
    for (int n = 0; n < rows; ++n) {
        for (int k = 0; k < inputs; ++k) {
            const int idx = n * inputs + k;
            expected[idx] *= f16_to_f32(f.suh[k]) * f16_to_f32(f.svh[n]);
            SEPPIA_TEST_NEAR(to_f64(actual[idx]), expected[idx],
                             std::abs(expected[idx]) * 0.004 + 1e-6);
        }
    }
    const double error = rel_l2(actual, expected);
    std::printf("mul1 expand %dx%d -> %d rows BF16 rel-L2 %.7g\n", inputs, outputs, rows, error);
    SEPPIA_TEST_CHECK(error < 0.002);
}

void check_basis(Stream stream, Rng& rng, int words) {
    constexpr int k_width = 128;
    const Fixture f(rng, 1, k_width, k_width, words);
    DeviceMatrix device(f);
    std::vector<Bf16> x(k_width * k_width);
    for (int i = 0; i < k_width; ++i) {
        for (int j = 0; j < k_width; ++j) {
            x[i * k_width + j] = __float2bfloat16_rn(sign(i, j) * f16_to_f32(f.suh[j]));
        }
    }
    DeviceArray<Bf16> input(x), out(x.size());
    DeviceArray<uint16_t> rotated(x.size());
    DeviceArray<float> sums(x.size());
    const auto project = [&](const mul1::Matrix& matrix, int rows) {
        mul1::project(matrix, input.get(), rows, {}, rotated.get(), sums.get(), out.get(), 0,
                      stream);
    };
    auto invalid = device.matrix;
    invalid.tile_words = 24;
    SEPPIA_TEST_THROWS(project(invalid, k_width), std::runtime_error);
    invalid = device.matrix;
    invalid.inputs = 127;
    SEPPIA_TEST_THROWS(project(invalid, k_width), std::runtime_error);
    SEPPIA_TEST_THROWS(project(device.matrix, std::numeric_limits<int>::max()), std::runtime_error);
    verify_graph_capture_parity(stream, [&] { project(device.matrix, k_width); }, out, [&] {
        rotated.poison_nan(stream);
        sums.poison_nan(stream);
    });
    const auto actual = sums.download();
    const auto lhs = rotated.download();
    const double scale = f16_to_f32(f32_to_f16(std::sqrt(128.0f)));
    for (int i = 0; i < k_width * k_width; ++i) {
        const bool diagonal = i / k_width == i % k_width;
        SEPPIA_TEST_EQ(f16_to_f32(lhs[i]), diagonal ? scale : 0.0);
        SEPPIA_TEST_EQ(actual[i], scale * f.dense[i]);
    }
}

void check_invalid_group(const DeviceMatrix& device, const Bf16* x, int rows,
                         const int32_t* ids, const moe::RouteWork& valid, uint16_t* rotated,
                         float* sums, Bf16* out, Stream stream) {
    auto work = valid;
    const auto project = [&](const int32_t* experts) {
        mul1::project(device.matrix, x, rows, {experts, 1, &work}, rotated, sums, out, 0, stream);
    };
    SEPPIA_TEST_THROWS(project(nullptr), std::runtime_error);
    work.tile_rows = 0;
    SEPPIA_TEST_THROWS(project(ids), std::runtime_error);
    work.tile_rows = 17;
    SEPPIA_TEST_THROWS(project(ids), std::runtime_error);
    work = valid;
    work.max_tiles = std::numeric_limits<int>::max();
    SEPPIA_TEST_THROWS(project(ids), std::runtime_error);
    work = valid;
    work.pair_dst = nullptr;
    SEPPIA_TEST_THROWS(project(ids), std::runtime_error);
}

struct Projection {
    std::vector<double> output;
    std::vector<double> rotated;

    Projection(const Fixture& f, const std::vector<Bf16>& x, const std::vector<int32_t>& ids,
               int repeat, int relu2_width)
        : output(ids.size() * f.outputs), rotated(ids.size() * f.inputs) {
        for (std::size_t row = 0; row < ids.size(); ++row) {
            const int expert = ids[row];
            std::vector<double> input(f.inputs);
            for (int k = 0; k < f.inputs; ++k) {
                input[k] = to_f64(x[(row / repeat) * f.inputs + k]) *
                           f16_to_f32(f.suh[expert * f.inputs + k]);
            }
            const auto left = rotate(input);
            std::vector<double> sums(f.outputs);
            for (int k = 0; k < f.inputs; ++k) {
                const double a = f16_to_f32(f32_to_f16(static_cast<float>(left[k])));
                rotated[row * f.inputs + k] = a;
                for (int n = 0; n < f.outputs; ++n) {
                    sums[n] += a * f.dense[(expert * f.inputs + k) * f.outputs + n];
                }
            }
            const auto right = rotate(sums);
            for (int n = 0; n < f.outputs; ++n) {
                double y = right[n] * f16_to_f32(f.svh[expert * f.outputs + n]);
                if (relu2_width > 0) {
                    y = bf16_to_f32(f32_to_bf16(static_cast<float>(y)));
                    y = n < relu2_width && y > 0 ? y * y : 0.0;
                }
                output[row * f.outputs + n] = y;
            }
        }
    }
};

void check_projection(Stream stream, Rng& rng, int words, int tokens, int inputs, int outputs,
                      int repeat, bool grouped, int relu2_width) {
    const bool routed = words != 64;
    const int experts = routed ? (grouped && repeat == 1 ? 128 : 8) : 1;
    const int top_k = routed ? 6 : 1;
    const int rows = tokens * top_k;
    Fixture f(rng, experts, inputs, outputs, words);
    for (auto& v : f.suh) {
        v = f32_to_f16(f16_to_f32(v) * static_cast<float>(rng.next() % 17) / 256.0f);
    }
    for (auto& v : f.svh) v = f32_to_f16(f16_to_f32(v) * 16.0f);
    std::vector<Bf16> x((rows / repeat) * inputs);
    for (auto& v : x) v = __float2bfloat16_rn((static_cast<int>(rng.next() % 33) - 16) / 16.0f);
    std::vector<int32_t> ids(rows);
    for (int i = 0; i < rows; ++i) ids[i] = ((i / top_k) * 3 + (i % top_k) * 5) % experts;
    const Projection ref(f, x, ids, repeat, relu2_width);

    DeviceMatrix device(f);
    DeviceArray<Bf16> input(x), out(rows * outputs);
    DeviceArray<int32_t> expert_ids(ids);
    DeviceArray<uint16_t> rotated(rows * inputs);
    DeviceArray<float> sums(rows * outputs);
    const moe::Shape shape{.hidden = inputs, .inter = outputs, .experts = experts, .top_k = top_k};
    DeviceArray<std::byte> scratch(moe::route_scratch_bytes(tokens, shape));
    const auto work = moe::bind_route_work({scratch.get(), scratch.bytes()}, tokens, shape);
    if (grouped) {
        if (repeat == 1) {
            check_invalid_group(device, input.get(), rows, expert_ids.get(), work, rotated.get(),
                                sums.get(), out.get(), stream);
        }
        moe::route(expert_ids.get(), tokens, work, stream);
    }
    const mul1::Routing route{routed ? expert_ids.get() : nullptr, repeat, grouped ? &work : nullptr};
    sums.poison_nan(stream);
    rotated.poison_nan(stream);
    out.poison_nan(stream);
    const bool logits_out = !routed && relu2_width == 0;
    mul1::project(device.matrix, input.get(), rows, route, rotated.get(), sums.get(),
                  logits_out ? nullptr : out.get(), relu2_width, stream);
    cuda::sync_download(stream);
    const auto lhs = rotated.download();
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        SEPPIA_TEST_EQ(f16_to_f32(lhs[i]), ref.rotated[i]);
    }
    if (!logits_out) {
        const auto actual = out.download();
        const double error = rel_l2(actual, ref.output);
        std::printf("mul1 words=%d rows=%d grouped=%d BF16 rel-L2 %.7g\n", words, rows,
                    static_cast<int>(grouped), error);
        SEPPIA_TEST_CHECK(error < 0.003);
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const double expected = ref.output[i];
            const bool padded = relu2_width > 0 && static_cast<int>(i % outputs) >= relu2_width;
            const double tol = relu2_width > 0 ? 0.021 : 0.004;
            SEPPIA_TEST_NEAR(to_f64(actual[i]), expected, padded ? 0.0 : std::abs(expected) * tol + 1e-5);
        }
    } else {
        const auto logits = sums.download();
        const double error = max_abs(logits, ref.output);
        std::printf("mul1 words=%d rows=%d FP32 max abs %.7g\n", words, rows, error);
        SEPPIA_TEST_CHECK(error < 1e-5 * std::sqrt(inputs / 256.0));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const bool fast = argc > 1 && std::strcmp(argv[1], "--fast") == 0;
    return seppia::test::run("kernels_mul1", [&] {
        const auto stream = cuda::OwnedStream::create();
        Rng rng(42);
        for (const int words : {28, 32, 40, 64}) check_basis(stream.get(), rng, words);
        for (const int words : {28, 32, 40}) {
            check_projection(stream.get(), rng, words, 1, 256, 256, 6, false, 192);
            check_projection(stream.get(), rng, words, 19, 256, 128, 1, false, 0);
            check_projection(stream.get(), rng, words, 33, 128, 256, 6, true, 192);
        }
        check_projection(stream.get(), rng, 32, 37, 128, 128, 1, true, 0);
        check_projection(stream.get(), rng, 64, 17, 256, 384, 1, false, 0);
        check_projection(stream.get(), rng, 64, 1, 2688, 128, 1, false, 0);
        check_projection(stream.get(), rng, 64, 17, 128, 256, 1, false, 256);
        if (!fast) {
            check_projection(stream.get(), rng, 32, 1, 128, 1920, 6, false, 1856);
            check_projection(stream.get(), rng, 28, 65, 128, 1024, 6, true, 960);
            check_projection(stream.get(), rng, 40, 513, 128, 128, 6, true, 64);
        }
        check_expand(stream.get(), rng, 256, 256, 256);
        check_expand(stream.get(), rng, 128, 768, 672);
    });
}
