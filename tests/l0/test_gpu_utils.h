#pragma once

#include "l0_common.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace seppia::test::l0 {

inline std::size_t sz(int a) noexcept { return static_cast<std::size_t>(a); }
inline std::size_t sz(int a, int b) noexcept { return sz(a) * sz(b); }
inline std::size_t sz(int a, int b, int c) noexcept { return sz(a) * sz(b) * sz(c); }

template <class T>
inline std::vector<T> download_vec(const void* dev_ptr, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0) {
        CUDA_CHECK(cudaMemcpy(out.data(), dev_ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return out;
}

inline std::vector<double> to_f64_vec(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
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

}  // namespace seppia::test::l0
