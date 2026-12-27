#pragma once

#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/graph.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/stream.h"
#include "gpu_support.h"
#include "kernels/common/quant_blocks.cuh"
#include "models/common/nvfp4_reorder.h"
#include "seppia/gpu.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::test::l0 {

using seppia::test::VramScope;
using seppia::test::require_gpu;
using seppia::test::run_gpu;

inline std::size_t sz(int a) noexcept { return static_cast<std::size_t>(a); }
inline std::size_t sz(int a, int b) noexcept { return sz(a) * sz(b); }
inline std::size_t sz(int a, int b, int c) noexcept { return sz(a) * sz(b) * sz(c); }

template <class T>
class DeviceArray {
  public:
    DeviceArray() noexcept = default;

    // Uninitialized by default so compute-sanitizer initcheck catches uninitialized reads.
    explicit DeviceArray(std::size_t n) : DeviceArray(uninit(n)) {}

    explicit DeviceArray(std::span<const T> src)
        : buf_(std::max<std::size_t>(src.size() * sizeof(T), 16)), count_(src.size()) {
        if (!src.empty()) {
            CUDA_CHECK(cudaMemcpy(buf_.data(), src.data(), src.size() * sizeof(T),
                                  cudaMemcpyHostToDevice));
            cuda::sync_setup(nullptr);
        }
    }

    explicit DeviceArray(const std::vector<T>& src) : DeviceArray(std::span<const T>(src)) {}

    static DeviceArray uninit(std::size_t n) {
        DeviceArray arr;
        arr.buf_ = cuda::DeviceBuffer(std::max<std::size_t>(n * sizeof(T), 16));
        arr.count_ = n;
        return arr;
    }

    static DeviceArray zeroed(std::size_t n) {
        DeviceArray arr = uninit(n);
        if (n > 0) {
            CUDA_CHECK(cudaMemset(arr.get(), 0, n * sizeof(T)));
            cuda::sync_setup(nullptr);
        }
        return arr;
    }

    static DeviceArray guarded(std::size_t n, std::size_t guard_bytes = 4096,
                               uint8_t canary = 0xA5) {
        const std::size_t aligned_guard =
            math::align_up(std::max<std::size_t>(guard_bytes, 256), std::size_t{256});
        const std::size_t payload_bytes = std::max<std::size_t>(n * sizeof(T), 16);
        const std::size_t total_bytes = aligned_guard + payload_bytes + aligned_guard;
        DeviceArray arr;
        arr.buf_ = cuda::DeviceBuffer(total_bytes);
        arr.count_ = n;
        arr.guard_bytes_ = aligned_guard;
        arr.payload_alloc_bytes_ = payload_bytes;
        arr.guard_canary_ = canary;
        auto* base = static_cast<uint8_t*>(arr.buf_.data());
        CUDA_CHECK(cudaMemset(base, canary, aligned_guard));
        CUDA_CHECK(cudaMemset(base + aligned_guard + payload_bytes, canary, aligned_guard));
        cuda::sync_setup(nullptr);
        return arr;
    }

    T* get() noexcept {
        if (!buf_.data()) return nullptr;
        return reinterpret_cast<T*>(static_cast<uint8_t*>(buf_.data()) + guard_bytes_);
    }

    const T* get() const noexcept {
        if (!buf_.data()) return nullptr;
        return reinterpret_cast<const T*>(static_cast<const uint8_t*>(buf_.data()) + guard_bytes_);
    }

    std::size_t count() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }
    bool is_guarded() const noexcept { return guard_bytes_ > 0; }

    void check_guards(const char* label = "DeviceArray::guarded") const {
        if (guard_bytes_ == 0 || !buf_.data()) return;
        const auto* base = static_cast<const uint8_t*>(buf_.data());
        std::vector<uint8_t> front(guard_bytes_);
        std::vector<uint8_t> back(guard_bytes_);
        CUDA_CHECK(cudaMemcpy(front.data(), base, guard_bytes_, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(back.data(), base + guard_bytes_ + payload_alloc_bytes_,
                              guard_bytes_, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < guard_bytes_; ++i) {
            if (front[i] != guard_canary_) {
                seppia::test::fail_at(__FILE__, __LINE__,
                                      std::string(label) + ": underflow OOB write at front guard -" +
                                          std::to_string(guard_bytes_ - i) + "B");
            }
            if (back[i] != guard_canary_) {
                seppia::test::fail_at(__FILE__, __LINE__,
                                      std::string(label) + ": overflow OOB write at back guard +" +
                                          std::to_string(i) + "B");
            }
        }
    }

    void zero(Stream stream = nullptr) {
        if (count_ > 0 && buf_.data()) CUDA_CHECK(cudaMemsetAsync(get(), 0, count_ * sizeof(T), stream));
    }

    void poison(uint8_t byte = 0xFF, Stream stream = nullptr) {
        if (count_ > 0 && buf_.data()) CUDA_CHECK(cudaMemsetAsync(get(), byte, count_ * sizeof(T), stream));
    }

    void poison_nan(Stream stream = nullptr) { poison(0xFF, stream); }

    void upload(std::span<const T> src) {
        SEPPIA_TEST_EQ(src.size(), count_);
        if (count_ > 0) {
            CUDA_CHECK(cudaMemcpy(get(), src.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
            cuda::sync_setup(nullptr);
        }
    }

    void upload(const std::vector<T>& src) { upload(std::span<const T>(src)); }

    std::vector<T> download() const {
        std::vector<T> out(count_);
        if (count_ > 0) {
            CUDA_CHECK(cudaMemcpy(out.data(), get(), count_ * sizeof(T), cudaMemcpyDeviceToHost));
        }
        return out;
    }

  private:
    cuda::DeviceBuffer buf_;
    std::size_t count_ = 0;
    std::size_t guard_bytes_ = 0;
    std::size_t payload_alloc_bytes_ = 0;
    uint8_t guard_canary_ = 0xA5;
};

struct GpuContext {
    gpu::Facts facts{};
    gpu::Paths paths{};
    cuda::OwnedStream stream;

    GpuContext() {
        facts = gpu::read(0);
        paths = gpu::pick(facts, gpu::Preset::auto_pick).precision.paths;
        stream = cuda::OwnedStream::create();
    }

    void sync() const { cuda::sync_download(stream.get()); }
};

struct Rng {
    uint64_t state;
    bool has_spare = false;
    double spare = 0.0;

    explicit Rng(uint64_t seed = 1) noexcept : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t next() noexcept {
        state = math::splitmix64(state);
        return state;
    }

    double uniform() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    double uniform(double lo, double hi) noexcept { return lo + (hi - lo) * uniform(); }

    double normal() noexcept {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = 0.0;
        do {
            u1 = uniform();
        } while (u1 <= 1e-30);
        const double u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * 3.14159265358979323846 * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta);
    }
};

struct LockGen {
    uint64_t s;
    explicit LockGen(uint64_t seed) noexcept : s(seed) {}

    uint64_t next() noexcept {
        s = math::splitmix64(s);
        return s;
    }

    float unit() noexcept {
        return static_cast<float>(static_cast<int32_t>(next() >> 40) - (1 << 23)) *
               (1.0f / static_cast<float>(1 << 23));
    }

    std::vector<float> vec(std::size_t n, float scale, float offset = 0.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = unit() * scale + offset;
        return v;
    }

    std::vector<float> vec_bf16(std::size_t n, float scale, float offset = 0.0f) {
        std::vector<float> v = vec(n, scale, offset);
        for (float& x : v) x = bf16_to_f32(f32_to_bf16(x));
        return v;
    }

    std::vector<uint8_t> bytes(std::size_t n) {
        std::vector<uint8_t> v(n);
        for (std::size_t i = 0; i < n; i += 8) {
            const uint64_t r = next();
            std::memcpy(&v[i], &r, std::min<std::size_t>(8, n - i));
        }
        return v;
    }
};

inline double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

template <class T>
inline T softcap(T x, T c) noexcept {
    return std::tanh(x / c) * c;
}

inline double to_f64(float v) noexcept { return static_cast<double>(v); }
inline double to_f64(double v) noexcept { return v; }
inline double to_f64(__nv_bfloat16 v) noexcept { return static_cast<double>(__bfloat162float(v)); }
inline double to_f64(__half v) noexcept { return static_cast<double>(__half2float(v)); }

inline std::vector<double> to_f64(std::span<const float> v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]);
    return out;
}

inline std::vector<double> to_f64_vec(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
}

template <class T>
inline std::vector<T> download_vec(const void* dev_ptr, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0) {
        CUDA_CHECK(cudaMemcpy(out.data(), dev_ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return out;
}

inline std::vector<float> rand_uniform_vec(Rng& rng, std::size_t n, double lo, double hi) {
    std::vector<float> out(n);
    for (float& v : out) v = static_cast<float>(rng.uniform(lo, hi));
    return out;
}

inline bool env_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline float median_f32(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <class T>
inline double max_abs(const std::vector<T>& got, const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = to_f64(got[i]);
        SEPPIA_TEST_CHECK(std::isfinite(g));
        worst = std::max(worst, std::fabs(g - ref[i]));
    }
    return worst;
}

template <class T>
inline double rel_l2(const std::vector<T>& got, const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = to_f64(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

template <class T>
inline double cosine(const std::vector<T>& got, const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double dot = 0.0;
    double ng = 0.0;
    double nr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = to_f64(got[i]);
        const double r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    return dot / std::sqrt(std::max(ng * nr, 1e-30));
}

inline double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = bf16_to_f32(a[i]);
        const double vb = bf16_to_f32(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return dot / std::sqrt(std::max(na * nb, 1e-30));
}

inline double rms(const std::vector<double>& v) noexcept {
    double ss = 0.0;
    for (double x : v) ss += x * x;
    return std::sqrt(ss / static_cast<double>(std::max<std::size_t>(1, v.size())));
}

template <class T>
inline double rms_ratio(const std::vector<T>& got, const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double got2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = to_f64(got[i]);
        SEPPIA_TEST_CHECK(std::isfinite(g));
        got2 += g * g;
        ref2 += ref[i] * ref[i];
    }
    if (ref2 > 1e-24) return std::sqrt(got2 / ref2);
    return got2 <= 1e-24 ? 1.0 : std::numeric_limits<double>::infinity();
}

inline float round_bf16_f32(float x) noexcept { return bf16_to_f32(f32_to_bf16(x)); }
inline double rbf(double x) noexcept { return static_cast<double>(round_bf16_f32(static_cast<float>(x))); }

inline std::pair<double, double> bf16_tie_pair(double x) noexcept {
    const double r = rbf(x);
    const float xf = static_cast<float>(x);
    uint32_t u = 0;
    std::memcpy(&u, &xf, sizeof(u));
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return {r, r};
    if (std::abs(static_cast<int>(u & 0xFFFFu) - 0x8000) > 16) return {r, r};
    const uint32_t lo_bits = u & 0xFFFF0000u;
    const uint32_t hi_bits = lo_bits + 0x00010000u;
    float a = 0.0f;
    float b = 0.0f;
    std::memcpy(&a, &lo_bits, sizeof(a));
    std::memcpy(&b, &hi_bits, sizeof(b));
    return a <= b ? std::pair<double, double>{a, b} : std::pair<double, double>{b, a};
}

inline std::vector<uint16_t> to_bf16(std::span<const float> v) {
    std::vector<uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

inline std::vector<float> bf16_to_f32_vec(std::span<const uint16_t> v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

inline std::vector<float> bf16_download(const DeviceArray<uint16_t>& d) {
    const auto h = d.download();
    return bf16_to_f32_vec(h);
}

inline uint8_t f32_to_e4m3(float x) noexcept {
    static const std::vector<float> table = [] {
        std::vector<float> t(127);
        for (int c = 0; c < 127; ++c) t[c] = fp8_e4m3_to_f32(static_cast<uint8_t>(c));
        return t;
    }();
    const uint8_t sign = std::signbit(x) ? 0x80u : 0u;
    const float a = std::min(std::fabs(x), 448.0f);
    const int hi = static_cast<int>(std::lower_bound(table.begin(), table.end(), a) - table.begin());
    int best = std::min(hi, 126);
    if (hi > 0 && hi <= 126) {
        const float dl = a - table[hi - 1];
        const float dh = table[hi] - a;
        if (dl < dh || (dl == dh && ((hi - 1) & 1) == 0)) best = hi - 1;
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

inline std::vector<float> randn(Rng& r, std::size_t n, double scale, double offset = 0.0) {
    std::vector<float> v(n);
    for (float& x : v) x = static_cast<float>(offset + r.normal() * scale);
    return v;
}

inline std::vector<float> randn_bf16(Rng& r, std::size_t n, double scale) {
    std::vector<float> v = randn(r, n, scale);
    for (float& x : v) x = round_bf16_f32(x);
    return v;
}

struct OracleCheck {
    const char* what;
    double rel;
    double abs;
    double frac;

    bool operator()(const std::vector<float>& got, const std::vector<double>& ref,
                    const std::vector<double>* rounded = nullptr) const {
        SEPPIA_TEST_EQ(got.size(), ref.size());
        if (rounded) SEPPIA_TEST_EQ(rounded->size(), ref.size());
        double worst = 0.0;
        std::size_t bad = 0;
        std::size_t off = 0;
        std::size_t wi = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
            const double tol = rel * std::fabs(ref[i]) + abs;
            if (!(d <= tol)) ++bad;
            const double ratio = tol > 0.0 ? d / tol : (d > 0.0 ? 1e30 : 0.0);
            if (ratio > worst) {
                worst = ratio;
                wi = i;
            }
            if (rounded && static_cast<double>(got[i]) != (*rounded)[i]) ++off;
        }
        const double f = got.empty() ? 0.0 : static_cast<double>(off) / static_cast<double>(got.size());
        const bool ok = (bad == 0 && f <= frac);
        std::printf("%s %s: n=%zu worst err/tol=%.3f at %zu (got %.6g ref %.6g) out-of-tol=%zu off-rnd=%.4f\n",
                    ok ? "PASS" : "FAIL", what, got.size(), worst, wi,
                    got.empty() ? 0.0 : static_cast<double>(got[wi]),
                    got.empty() ? 0.0 : ref[wi], bad, f);
        return ok;
    }
};

struct Fnv64 {
    uint64_t h = math::k_fnv1a64_offset;

    template <class T>
    void add(const std::vector<T>& v) noexcept {
        if (!v.empty()) h = math::fnv1a64(v.data(), v.size() * sizeof(T), h);
    }

    template <class T>
    void add_val(const T& v) noexcept {
        h = math::fnv1a64(&v, sizeof(T), h);
    }
};

inline void pack_int8_sm(const int* q, uint8_t* out) noexcept {
    auto ms = [&](int m, int s) {
        return static_cast<uint8_t>(std::abs(q[m]) | (q[s] < 0 ? 0x80 : 0));
    };
    out[0] = ms(0, 2);
    out[1] = ms(3, 0);
    out[2] = ms(1, 3);
    out[3] = ms(2, 1);
}

inline std::vector<int> proj_segments(bool full, bool single_input) {
    const int begin[9] = {0, 3072, 6144, 6528, 6552, 7576, 8600, 8632, 8664};
    const int input[8] = {0, 0, 0, 0, 1, 2, 1, 2};
    std::vector<int> seg;
    for (int s = 0; s < (full ? 8 : 6); ++s) {
        seg.push_back(begin[s]);
        seg.push_back(begin[s + 1]);
        seg.push_back(single_input ? 0 : input[s]);
    }
    return seg;
}

inline void clip_rows(std::vector<double>& x, int rows, int n, double t) {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = x[static_cast<std::size_t>(r) * n + i];
            ss += v * v;
        }
        const double f = std::min(1.0, t / (std::sqrt(ss) + 1e-6));
        for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(r) * n + i] *= f;
    }
}

template <class Fn>
inline float event_elapsed_us(cuda::Event& ev0, cuda::Event& ev1, Stream stream, Fn&& fn) {
    ev0.record(stream);
    fn();
    ev1.record(stream);
    cuda::sync_download(stream);
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
    return ms * 1000.0f;
}

template <class Fn>
inline void capture_and_run_once(Stream stream, Fn&& fn) {
    cuda::Graph g;
    g.capture(stream, std::forward<Fn>(fn));
    g.instantiate(stream);
    g.launch(stream);
    cuda::sync_download(stream);
}

template <class Fn>
inline double bench_stream_avg_us(Stream stream, int warmup, int iters, Fn&& fn,
                                  bool use_graph = false) {
    cuda::Event ev0 = cuda::Event::create(0);
    cuda::Event ev1 = cuda::Event::create(0);
    for (int i = 0; i < warmup; ++i) fn(i);
    cuda::sync_download(stream);
    if (use_graph) {
        cuda::Graph g;
        g.capture(stream, [&] {
            for (int i = 0; i < iters; ++i) fn(warmup + i);
        });
        g.instantiate(stream);
        g.launch(stream);
        cuda::sync_download(stream);
        ev0.record(stream);
        g.launch(stream);
        ev1.record(stream);
        cuda::sync_diagnostic(ev1);
    } else {
        ev0.record(stream);
        for (int i = 0; i < iters; ++i) fn(warmup + i);
        ev1.record(stream);
        cuda::sync_diagnostic(ev1);
    }
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

template <class Fn>
inline double graph_avg_us(Stream stream, int iters, Fn&& fn) {
    return bench_stream_avg_us(stream, iters, iters, std::forward<Fn>(fn), true);
}

template <class T, class CaptureFn, class PoisonFn>
inline void verify_graph_capture_parity(Stream stream, CaptureFn&& fn, DeviceArray<T>& out,
                                        PoisonFn&& poison_scratch) {
    out.poison_nan(stream);
    poison_scratch();
    fn();
    cuda::sync_download(stream);
    const std::vector<T> eager_ref = out.download();
    if constexpr (std::is_floating_point_v<T>) {
        for (T v : eager_ref) SEPPIA_TEST_CHECK(std::isfinite(v));
    }
    if (!eager_ref.empty()) {
        const auto bytes = std::as_bytes(std::span<const T>(eager_ref));
        SEPPIA_TEST_CHECK(
            std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0xFF}; }));
    }

    cuda::Graph graph;
    graph.capture(stream, [&] { fn(); });
    graph.instantiate(stream);

    for (int replay = 0; replay < 2; ++replay) {
        out.poison_nan(stream);
        poison_scratch();
        graph.launch(stream);
        cuda::sync_download(stream);
        const std::vector<T> graph_out = out.download();
        SEPPIA_TEST_EQ(graph_out.size(), eager_ref.size());
        SEPPIA_TEST_CHECK(graph_out.empty() ||
                          std::memcmp(graph_out.data(), eager_ref.data(),
                                      graph_out.size() * sizeof(T)) == 0);
    }
}

inline bool check_rel_l2(const char* tag, const std::vector<float>& got,
                         const std::vector<double>& ref, double bar) {
    const double l2 = rel_l2(got, ref);
    const bool ok = std::isfinite(l2) && l2 < bar;
    std::printf("%s %s: rel_l2=%.5f (bar=%.4g)\n", ok ? "PASS" : "FAIL", tag, l2, bar);
    return ok;
}

inline bool check_dp4a_parity(const char* what, const std::vector<float>& got,
                              const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double err2 = 0.0;
    double ref2 = 0.0;
    double max_abs_err = 0.0;
    bool finite_ok = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) finite_ok = false;
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        err2 += d * d;
        ref2 += ref[i] * ref[i];
        max_abs_err = std::max(max_abs_err, d);
    }
    const double rms_ref = got.empty() ? 0.0 : std::sqrt(ref2 / static_cast<double>(got.size()));
    const double l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    const double max_tol = 0.05 * rms_ref + 1e-3;
    const double rel_bar = got.size() < 16 ? 2.5e-2 : 1.5e-2;
    const bool ok = finite_ok && (l2 < rel_bar) && (max_abs_err <= max_tol);
    std::printf("%s %s: n=%zu rel_l2=%.5f max_abs=%.5f (tol=%.5f rms=%.5f)\n",
                ok ? "PASS" : "FAIL", what, got.size(), l2, max_abs_err, max_tol, rms_ref);
    return ok;
}

inline weights::Storage gguf_storage_of(weights::DenseFormat fmt) {
    using F = weights::DenseFormat;
    using S = weights::Storage;
    switch (fmt) {
        case F::q4_0: return S::q4_0;
        case F::q5_0: return S::q5_0;
        case F::q8_0: return S::q8_0;
        case F::q2_k: return S::q2_k;
        case F::q3_k: return S::q3_k;
        case F::q4_k: return S::q4_k;
        case F::q5_k: return S::q5_k;
        case F::q6_k: return S::q6_k;
        case F::iq4_nl: return S::iq4_nl;
        case F::iq4_xs: return S::iq4_xs;
        case F::mxfp4: return S::mxfp4;
        case F::q4_1: return S::q4_1;
        case F::q5_1: return S::q5_1;
        case F::q2_0: return S::q2_0;
        case F::iq1_s: return S::iq1_s;
        case F::iq1_m: return S::iq1_m;
        case F::iq2_xxs: return S::iq2_xxs;
        case F::iq2_xs: return S::iq2_xs;
        case F::iq2_s: return S::iq2_s;
        case F::iq3_xxs: return S::iq3_xxs;
        case F::iq3_s: return S::iq3_s;
        default: throw std::invalid_argument("unexpected gguf dense format");
    }
}

inline weights::Storage gguf_storage_of(weights::ExpertFormat fmt) {
    using F = weights::ExpertFormat;
    using S = weights::Storage;
    switch (fmt) {
        case F::q4_0: return S::q4_0;
        case F::q5_0: return S::q5_0;
        case F::q2_k: return S::q2_k;
        case F::q3_k: return S::q3_k;
        case F::q4_k: return S::q4_k;
        case F::q5_k: return S::q5_k;
        case F::q6_k: return S::q6_k;
        case F::q8_0: return S::q8_0;
        case F::iq4_nl: return S::iq4_nl;
        case F::iq4_xs: return S::iq4_xs;
        case F::mxfp4: return S::mxfp4;
        case F::q4_1: return S::q4_1;
        case F::q5_1: return S::q5_1;
        case F::q2_0: return S::q2_0;
        case F::iq1_s: return S::iq1_s;
        case F::iq1_m: return S::iq1_m;
        case F::iq2_xxs: return S::iq2_xxs;
        case F::iq2_xs: return S::iq2_xs;
        case F::iq2_s: return S::iq2_s;
        case F::iq3_xxs: return S::iq3_xxs;
        case F::iq3_s: return S::iq3_s;
        default: throw std::invalid_argument("unexpected gguf expert format");
    }
}

enum class GgufProfile { dense, moe, pruned };

inline void fill_gguf_row(Rng& rng, weights::Storage st, uint8_t* rp, int cols, double sd,
                          GgufProfile prof = GgufProfile::dense) {
    namespace kq = seppia::kernels;
    using S = weights::Storage;
    const bool is_moe = (prof == GgufProfile::moe);
    const bool is_pruned = (prof == GgufProfile::pruned);
    auto rand_bytes = [&](auto& arr) {
        for (uint8_t& v : arr) v = static_cast<uint8_t>(rng.next() & 0xFFu);
    };
    auto rand_d = [&](double div, double lo = 0.5, double hi = 1.5) {
        return f32_to_f16(static_cast<float>(sd / div * rng.uniform(lo, hi)));
    };
    auto det_d = [](float base, float step, int b, int mod) {
        return f32_to_f16(base + step * static_cast<float>(b % mod));
    };
    auto put = [&](int b, const auto& blk) {
        std::memcpy(rp + sz(b) * sizeof(blk), &blk, sizeof(blk));
    };
    if (st == S::q4_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ4_0 blk{};
            blk.d = is_pruned ? det_d(0.004f, 0.001f, b, 5) : rand_d(6.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q5_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ5_0 blk{};
            blk.d = is_pruned ? det_d(0.003f, 0.001f, b, 5) : rand_d(12.0);
            rand_bytes(blk.qh);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq4_nl) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockIQ4_NL blk{};
            blk.d = is_pruned ? det_d(0.0005f, 0.0002f, b, 5) : rand_d(64.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q8_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ8_0 blk{};
            blk.d = is_pruned ? det_d(0.002f, 0.001f, b, 5) : rand_d(64.0);
            for (int8_t& q : blk.qs) {
                q = is_pruned
                        ? static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(rng.normal() * 8.0)), -127, 127))
                        : static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
            }
            put(b, blk);
        }
    } else if (st == S::mxfp4) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockMXFP4 blk{};
            blk.e = static_cast<uint8_t>(120 + (b % 5));
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q4_1) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ4_1 blk{};
            blk.d = rand_d(8.0);
            blk.m = rand_d(12.0, -0.5, 0.5);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q5_1) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ5_1 blk{};
            blk.d = rand_d(16.0);
            blk.m = rand_d(16.0, -0.5, 0.5);
            rand_bytes(blk.qh);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q2_0) {
        for (int b = 0; b < cols / 64; ++b) {
            kq::BlockQ2_0 blk{};
            blk.d = rand_d(4.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq1_s) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ1_S blk{};
            blk.d = rand_d(12.0);
            rand_bytes(blk.qs);
            for (uint16_t& h : blk.qh) h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            put(b, blk);
        }
    } else if (st == S::iq1_m) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ1_M blk{};
            rand_bytes(blk.qs);
            rand_bytes(blk.qh);
            const uint16_t d_bits = rand_d(12.0);
            for (int k = 0; k < 4; ++k) {
                const uint16_t lo12 = static_cast<uint16_t>(rng.next() & 0x0FFFu);
                const uint16_t nib = static_cast<uint16_t>((d_bits >> (4 * k)) & 0x0Fu);
                const uint16_t word = static_cast<uint16_t>(lo12 | (nib << 12));
                blk.scales[2 * k + 0] = static_cast<uint8_t>(word & 0xFFu);
                blk.scales[2 * k + 1] = static_cast<uint8_t>(word >> 8);
            }
            put(b, blk);
        }
    } else if (st == S::iq2_xxs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ2_XXS blk{};
            blk.d = rand_d(64.0);
            for (uint16_t& q : blk.qs) q = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            put(b, blk);
        }
    } else if (st == S::iq2_xs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ2_XS blk{};
            blk.d = rand_d(64.0);
            for (uint16_t& q : blk.qs) q = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::iq2_s) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ2_S blk{};
            blk.d = rand_d(64.0);
            rand_bytes(blk.qs);
            rand_bytes(blk.qh);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::iq3_xxs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ3_XXS blk{};
            blk.d = rand_d(64.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq3_s) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ3_S blk{};
            blk.d = rand_d(64.0);
            rand_bytes(blk.qs);
            rand_bytes(blk.qh);
            rand_bytes(blk.signs);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::q2_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ2_K blk{};
            blk.d = is_pruned ? det_d(0.004f, 0.001f, b, 4) : rand_d(8.0);
            blk.dmin = is_pruned ? det_d(0.002f, 0.0005f, b, 3) : rand_d(12.0, 0.2, 1.0);
            rand_bytes(blk.scales);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q3_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ3_K blk{};
            blk.d = is_pruned ? det_d(0.002f, 0.0005f, b, 4) : rand_d(is_moe ? 32.0 : 16.0);
            rand_bytes(blk.hmask);
            rand_bytes(blk.qs);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::q4_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ4_K blk{};
            blk.d = is_pruned ? det_d(0.002f, 0.0005f, b, 4) : rand_d(8.0);
            blk.dmin = is_pruned ? det_d(0.001f, 0.0004f, b, 3) : rand_d(12.0, 0.2, 1.0);
            rand_bytes(blk.scales);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q5_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ5_K blk{};
            blk.d = is_pruned ? det_d(0.0015f, 0.0004f, b, 4) : rand_d(is_moe ? 16.0 : 12.0);
            blk.dmin = is_pruned ? det_d(0.001f, 0.0003f, b, 3) : rand_d(is_moe ? 12.0 : 16.0, 0.2, 1.0);
            rand_bytes(blk.scales);
            rand_bytes(blk.qh);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq4_xs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ4_XS blk{};
            blk.d = is_pruned ? det_d(0.0004f, 0.0001f, b, 5) : rand_d(is_moe ? 128.0 : 64.0);
            blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            rand_bytes(blk.scales_l);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ6_K blk{};
            if (!is_moe) blk.d = is_pruned ? det_d(0.001f, 0.0003f, b, 5) : rand_d(16.0);
            rand_bytes(blk.ql);
            rand_bytes(blk.qh);
            for (int8_t& sc : blk.scales) {
                sc = is_moe ? static_cast<int8_t>(rng.next() & 0xFFu)
                            : (is_pruned ? static_cast<int8_t>(static_cast<int>(rng.next() % 17) - 8)
                                         : static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63));
            }
            if (is_moe) blk.d = rand_d(128.0);
            put(b, blk);
        }
    }
}

struct DenseMat {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::bf16;
    int group_elems = 0;
    bool has_zeros = false;
    float global_scale = 1.0f;
    std::vector<double> ref_vals;
    std::vector<uint8_t> raw_host;
    std::vector<float> row_scales;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;
    std::optional<DeviceArray<uint8_t>> zeros;
    const int32_t* row_map = nullptr;

    weights::Dense desc(int override_rows = -1) const {
        weights::Dense d{};
        d.data = data->get();
        d.scales = scales ? scales->get() : nullptr;
        d.zeros = zeros ? zeros->get() : nullptr;
        d.row_map = row_map;
        d.rows = override_rows > 0 ? override_rows : rows;
        d.cols = cols;
        d.group_elems = group_elems;
        d.format = fmt;
        d.global_scale = global_scale;
        return d;
    }

    double dot(int r, const float* x) const {
        double s = 0.0;
        const double* row = &ref_vals[sz(r, cols)];
        for (int k = 0; k < cols; ++k) s += row[k] * static_cast<double>(x[k]);
        return s;
    }

    std::vector<float> ref_f32() const {
        std::vector<float> out(ref_vals.size());
        for (std::size_t i = 0; i < ref_vals.size(); ++i) out[i] = static_cast<float>(ref_vals[i]);
        return out;
    }
};

template <class T>
inline std::span<const uint8_t> as_bytes_vec(const std::vector<T>& v) noexcept {
    return std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(v.data()),
                                    v.size() * sizeof(T));
}

inline DenseMat make_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt, double sd,
                           bool with_zeros = true, int dup_row_src = -1, int dup_row_dst = -1,
                           GgufProfile prof = GgufProfile::dense) {
    SEPPIA_TEST_CHECK(rows >= 0 && cols >= 0);
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    m.ref_vals.resize(sz(rows, cols));

    if (fmt == weights::DenseFormat::bf16) {
        const auto v = randn_bf16(rng, sz(rows, cols), sd);
        for (std::size_t i = 0; i < v.size(); ++i) m.ref_vals[i] = v[i];
        m.data.emplace(as_bytes_vec(to_bf16(v)));
    } else if (fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::int8) {
        const bool is_fp8 = (fmt == weights::DenseFormat::fp8);
        std::vector<uint8_t> codes(sz(rows, cols));
        m.row_scales.resize(sz(rows));
        for (int r = 0; r < rows; ++r) {
            m.row_scales[sz(r)] = static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5));
            if (is_fp8) {
                for (int k = 0; k < cols; ++k) {
                    const uint8_t c = f32_to_e4m3(static_cast<float>(rng.normal() * 64.0));
                    codes[sz(r, cols) + sz(k)] = c;
                    m.ref_vals[sz(r, cols) + sz(k)] =
                        static_cast<double>(fp8_e4m3_to_f32(c)) * static_cast<double>(m.row_scales[sz(r)]);
                }
            } else {
                for (int k = 0; k < cols; k += 4) {
                    int q[4];
                    for (int j = 0; j < 4; ++j) {
                        q[j] = static_cast<int>(rng.uniform() * 255.0) - 127;
                        m.ref_vals[sz(r, cols) + sz(k + j)] =
                            static_cast<double>(q[j]) * static_cast<double>(m.row_scales[sz(r)]);
                    }
                    pack_int8_sm(q, &codes[sz(r, cols) + sz(k)]);
                }
            }
        }
        m.data.emplace(codes);
        m.scales.emplace(as_bytes_vec(m.row_scales));
    } else if (fmt == weights::DenseFormat::int4) {
        m.group_elems = 128;
        m.has_zeros = with_zeros;
        const std::size_t ng = sz(cols) / 128u;
        const std::size_t nw = sz(cols) / 8u;
        const std::size_t zstride = (ng + 1u) / 2u;
        std::vector<uint32_t> words(sz(rows) * nw, 0u);
        std::vector<uint16_t> scales(sz(rows) * ng, 0u);
        std::vector<uint8_t> zeros(sz(rows) * zstride, 0u);
        for (int r = 0; r < rows; ++r) {
            if (r == dup_row_dst && dup_row_src >= 0 && dup_row_src < rows) {
                if (nw > 0) std::memcpy(&words[sz(r) * nw], &words[sz(dup_row_src) * nw], nw * sizeof(uint32_t));
                if (ng > 0) std::memcpy(&scales[sz(r) * ng], &scales[sz(dup_row_src) * ng], ng * sizeof(uint16_t));
                if (zstride > 0) std::memcpy(&zeros[sz(r) * zstride], &zeros[sz(dup_row_src) * zstride], zstride);
                if (cols > 0) std::memcpy(&m.ref_vals[sz(r, cols)], &m.ref_vals[sz(dup_row_src, cols)], sz(cols) * sizeof(double));
                continue;
            }
            for (std::size_t g = 0; g < ng; ++g) {
                const uint16_t sc_h =
                    (prof == GgufProfile::pruned)
                        ? f32_to_f16(0.005f + 0.002f * static_cast<float>(g % 5u))
                        : f32_to_f16(static_cast<float>(sd * rng.uniform(0.3, 1.5)));
                const float sc = f16_to_f32(sc_h);
                scales[sz(r) * ng + g] = sc_h;
                int z = 8;
                if (with_zeros) {
                    z = static_cast<int>(rng.next() % 16);
                    uint8_t& zb = zeros[sz(r) * zstride + (g >> 1)];
                    zb = (g & 1u) ? static_cast<uint8_t>((zb & 0x0Fu) | (z << 4))
                                  : static_cast<uint8_t>((zb & 0xF0u) | z);
                }
                for (std::size_t wi = 0; wi < 16u; ++wi) {
                    uint32_t w = 0u;
                    for (std::size_t ni = 0; ni < 8u; ++ni) {
                        const int q = static_cast<int>(rng.next() % 16);
                        w |= static_cast<uint32_t>(q) << (4u * ni);
                        m.ref_vals[sz(r, cols) + g * 128u + wi * 8u + ni] =
                            (static_cast<double>(q) - static_cast<double>(z)) * static_cast<double>(sc);
                    }
                    words[sz(r) * nw + g * 16u + wi] = w;
                }
            }
        }
        m.data.emplace(as_bytes_vec(words));
        m.scales.emplace(as_bytes_vec(scales));
        if (with_zeros) m.zeros.emplace(zeros);
    } else if (fmt == weights::DenseFormat::mxfp8 || fmt == weights::DenseFormat::mxfp8_block32) {
        const bool blk32 = (fmt == weights::DenseFormat::mxfp8_block32);
        const int sc_rows = blk32 ? ((rows + 31) / 32) : rows;
        const int sc_cols = (cols + 31) / 32;
        std::vector<uint8_t> codes(sz(rows, cols));
        std::vector<uint8_t> sc(sz(sc_rows, sc_cols));
        for (uint8_t& s : sc) s = static_cast<uint8_t>(124 + (rng.next() % 5));
        for (int r = 0; r < rows; ++r) {
            const int sr = blk32 ? (r >> 5) : r;
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                codes[sz(r, cols) + sz(c)] = code;
                const float s = ue8m0_to_f32(sc[sz(sr, sc_cols) + sz(c >> 5)]);
                m.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) * static_cast<double>(s);
            }
        }
        m.data.emplace(codes);
        m.scales.emplace(sc);
    } else if (fmt == weights::DenseFormat::fp8_block) {
        const int sc_rows = (rows + 127) / 128;
        const int sc_cols = (cols + 127) / 128;
        std::vector<uint8_t> codes(sz(rows, cols));
        std::vector<float> sc(sz(sc_rows, sc_cols));
        for (float& v : sc) v = static_cast<float>(rng.uniform(0.05, 0.25));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                codes[sz(r, cols) + sz(c)] = code;
                m.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) *
                    static_cast<double>(sc[sz(r >> 7, sc_cols) + sz(c >> 7)]);
            }
        }
        m.data.emplace(codes);
        m.scales.emplace(as_bytes_vec(sc));
    } else if (fmt == weights::DenseFormat::nvfp4) {
        m.global_scale = 0.25f;
        const int sc_cols = cols / 16;
        std::vector<uint8_t> codes(sz(rows, cols / 2));
        std::vector<uint8_t> sc(sz(rows, sc_cols));
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < sc_cols; ++sb) {
                const uint8_t sb_byte =
                    f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) & 0x7Fu;
                sc[sz(r, sc_cols) + sz(sb)] = sb_byte;
                const double s = static_cast<double>(fp8_e4m3_to_f32(sb_byte)) *
                                 static_cast<double>(m.global_scale) * 0.5;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(rng.next() & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>(rng.next() & 0xFu);
                    codes[sz(r, cols / 2) + sz(sb * 8 + j)] = static_cast<uint8_t>(lo | (hi << 4));
                    m.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 0)] =
                        static_cast<double>(kernels::mxfp4_value(lo)) * s;
                    m.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 1)] =
                        static_cast<double>(kernels::mxfp4_value(hi)) * s;
                }
            }
        }
        m.data.emplace(codes);
        m.scales.emplace(sc);
    } else {
        const weights::Storage st = gguf_storage_of(fmt);
        const std::size_t row_bytes = weights::storage_bytes(st, sz(cols)).value();
        std::vector<uint8_t> raw(sz(rows) * row_bytes, 0u);
        std::vector<float> tmp(sz(cols));
        for (int r = 0; r < rows; ++r) {
            uint8_t* rp = raw.data() + sz(r) * row_bytes;
            if (r == dup_row_dst && dup_row_src >= 0 && dup_row_src < rows) {
                std::memcpy(rp, raw.data() + sz(dup_row_src) * row_bytes, row_bytes);
                if (cols > 0) std::memcpy(&m.ref_vals[sz(r, cols)], &m.ref_vals[sz(dup_row_src, cols)], sz(cols) * sizeof(double));
                continue;
            }
            fill_gguf_row(rng, st, rp, cols, sd, prof);
            model::dequant_row_f32(st, rp, cols, tmp.data());
            for (int k = 0; k < cols; ++k) m.ref_vals[sz(r, cols) + sz(k)] = tmp[sz(k)];
        }
        m.raw_host = std::move(raw);
        m.data.emplace(m.raw_host);
    }
    return m;
}

inline DenseMat make_q8_split_dense(Rng& rng, int rows, int cols, double sd) {
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = weights::DenseFormat::q8_0;
    m.ref_vals.resize(sz(rows, cols));
    const std::size_t n_blk = sz(rows, cols / 32);
    std::vector<uint8_t> qs(sz(rows, cols));
    std::vector<uint8_t> ds(n_blk * 2);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            const std::size_t gb = sz(r, cols / 32) + sz(b);
            const uint16_t dh = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
            const float df = f16_to_f32(dh);
            std::memcpy(ds.data() + gb * 2, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                qs[gb * 32 + sz(j)] = static_cast<uint8_t>(q);
                m.ref_vals[sz(r, cols) + sz(b * 32 + j)] = static_cast<double>(q) * static_cast<double>(df);
            }
        }
    }
    m.data.emplace(qs);
    m.scales.emplace(ds);
    return m;
}

inline std::vector<double> matmul_ref(const std::vector<float>& x, int m, int k,
                                      const std::vector<double>& w, int n) {
    std::vector<double> out(sz(m, n), 0.0);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int c = 0; c < k; ++c) {
                s += static_cast<double>(x[sz(mi, k) + sz(c)]) * w[sz(r, k) + sz(c)];
            }
            out[sz(mi, n) + sz(r)] = s;
        }
    }
    return out;
}

}  // namespace seppia::test::l0
