#include "core/os.h"
#include "l0_harness.h"

#include "cuda/arena.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/control/spec.h"
#include "nn/sampler.h"
#include "spec/plan/verify.h"
#include "spec/verify.h"
#include "models/inkling2/arch.h"
#include "nn/head.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace head = seppia::kernels::head;

namespace {

constexpr int k_vocab = seppia::models::inkling2::k_vocab_unpadded;
constexpr int k_vocab_stride = seppia::models::inkling2::k_vocab_padded;

struct HeadWs {
    DeviceArray<uint8_t> scratch;
    DeviceArray<uint32_t> counters;

    explicit HeadWs(int max_m) {
        const head::WorkspaceBytes wb = head::workspace_bytes(max_m);
        scratch = DeviceArray<uint8_t>(wb.scratch_bytes);
        counters = DeviceArray<uint32_t>::zeroed(wb.counter_bytes / sizeof(uint32_t));
    }

    head::Workspace view() {
        return {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    }
};

struct VerifyWs {
    DeviceArray<float> probs;
    DeviceArray<float> resid;

    VerifyWs(int max_m, int vocab)
        : probs(head::verify_probs_bytes(max_m, vocab) / sizeof(float)),
          resid(head::verify_resid_bytes(vocab) / sizeof(float)) {}

    head::VerifyScratch view() { return {probs.get(), resid.get(), nullptr, nullptr}; }
};

struct HistStats {
    double max_z = 0.0;
    int zero_leaks = 0;
};

HistStats hist_z_stats(const std::vector<long>& counts, int trials,
                       const std::vector<double>& ref_p) {
    HistStats st{};
    for (std::size_t i = 0; i < ref_p.size(); ++i) {
        if (ref_p[i] == 0.0 && counts[i] > 0) ++st.zero_leaks;
        if (ref_p[i] > 0.0 && trials > 0) {
            const double freq = static_cast<double>(counts[i]) / trials;
            const double sd = std::sqrt(ref_p[i] * (1.0 - ref_p[i]) / trials + 1e-12);
            st.max_z = std::max(st.max_z, std::fabs(freq - ref_p[i]) / sd);
        }
    }
    return st;
}

int32_t draw_categorical(Rng& rng, const std::vector<double>& probs) {
    double u = rng.uniform();
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (u < probs[i]) return static_cast<int32_t>(i);
        u -= probs[i];
    }
    return static_cast<int32_t>(probs.size() - 1);
}

int32_t draw_sparse(Rng& rng, const int32_t* ids, const float* probs, int k) {
    double u = rng.uniform();
    for (int i = 0; i < k; ++i) {
        if (u < static_cast<double>(probs[i])) return ids[i];
        u -= static_cast<double>(probs[i]);
    }
    return ids[0];
}

std::vector<double> probs_oracle(const float* logits, int n, const head::SamplingParams& p) {
    const float inv_t = 1.0f / p.temperature;
    std::vector<float> z(sz(n));
    for (int i = 0; i < n; ++i) {
        const float sc = p.softcap > 0.0f ? softcap(logits[i], p.softcap) : logits[i];
        z[sz(i)] = sc * inv_t;
    }
    float kth = -INFINITY;
    if (p.top_k > 0 && p.top_k < n) {
        std::vector<float> s(z);
        std::nth_element(s.begin(), s.begin() + (p.top_k - 1), s.end(), std::greater<float>());
        kth = s[sz(p.top_k - 1)];
    }
    double mx = -INFINITY;
    for (float v : z) mx = std::max(mx, static_cast<double>(v));
    std::vector<double> pr(sz(n), 0.0);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (z[sz(i)] >= kth) {
            pr[sz(i)] = std::exp(static_cast<double>(z[sz(i)]) - mx);
            sum += pr[sz(i)];
        }
    }
    for (double& v : pr) v /= sum;
    if (p.top_p < 1.0f) {
        std::vector<int> order(sz(n));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return z[sz(a)] > z[sz(b)]; });
        double cum = 0.0;
        float last = NAN;
        for (int i : order) {
            if (cum > p.top_p && z[sz(i)] != last) {
                pr[sz(i)] = 0.0;
                continue;
            }
            cum += pr[sz(i)];
            last = z[sz(i)];
        }
    }
    if (p.min_p > 0.0f) {
        const float min_z = p.min_p >= 1.0f
                                ? static_cast<float>(mx)
                                : std::min(static_cast<float>(mx) + std::log(p.min_p),
                                           static_cast<float>(mx));
        for (int i = 0; i < n; ++i) {
            if (z[sz(i)] < min_z) pr[sz(i)] = 0.0;
        }
    }
    double kept = 0.0;
    for (double v : pr) kept += v;
    if (kept > 0.0) {
        for (double& v : pr) v /= kept;
    }
    return pr;
}

void test_active_topk_graph(const GpuContext& ctx, bool fast) {
    using seppia::kernels::control::SoloStepArgs;
    constexpr int m = 8;
    constexpr int rows = 257;
    constexpr int cols = 512;
    constexpr int stride = head::pruned::k_max_top_k;
    std::vector<uint8_t> qs(sz(rows, cols));
    for (int r = 0; r < rows; ++r) {
        std::fill_n(qs.data() + sz(r, cols), cols, static_cast<uint8_t>((r / 2) % 113 - 56));
    }
    const DeviceArray<uint8_t> data(qs);
    const DeviceArray<uint16_t> scales(std::vector<uint16_t>(sz(rows, cols / 32), 0x3800));
    weights::Dense w{};
    w.data = data.get();
    w.scales = scales.get();
    w.rows = rows;
    w.cols = cols;
    w.format = weights::QuantFormat::q8_0;
    std::vector<float> x(sz(m, cols), 1.0f / cols);
    x[0] = 1.5f / cols;
    std::fill_n(x.data() + sz(5, cols), cols, -1.0f / cols);
    std::fill_n(x.data() + sz(6, cols), cols, -0.0f);
    x[sz(7, cols)] = std::numeric_limits<float>::quiet_NaN();
    const DeviceArray<uint16_t> input(to_bf16(x));
    DeviceArray<uint8_t> index(head::pruned::index_bytes(rows, cols).total_bytes);
    DeviceArray<uint8_t> scratch(head::pruned::workspace_bytes(m, rows));
    auto idx = head::pruned::bind_index(index.get(), index.bytes(), rows, cols, ctx.facts.sms,
                                        head::pruned::default_mma_mode(ctx.facts.cc_major));
    const head::pruned::Workspace ws{scratch.get(), scratch.bytes()};
    head::pruned::build(w, idx, ctx.stream.get());
    ctx.sync();

    auto chain = kernels::make_linear_tree_spec(m);
    for (int i = 1; i < m; ++i) chain.tokens[i] = 224;
    const DeviceArray<kernels::TreeSpec> spec(std::vector<kernels::TreeSpec>{chain});
    DeviceArray<SoloStepArgs> args(1);
    cuda::PinnedHost staged(sizeof(SoloStepArgs));
    const void* mapped = staged.device_ptr();
    cuda::Event consumed = cuda::Event::create();
    struct Output {
        DeviceArray<int32_t> ids{sz(m, stride)};
        DeviceArray<float> vals{sz(m, stride)};
        DeviceArray<head::pruned::Stats> stats{DeviceArray<head::pruned::Stats>::zeroed(1)};
        DeviceArray<head::Acceptance> accept{DeviceArray<head::Acceptance>::zeroed(1)};
        DeviceArray<kernels::TreeCommit> commit{DeviceArray<kernels::TreeCommit>::zeroed(1)};
        DeviceArray<int32_t> emitted{DeviceArray<int32_t>::zeroed(m)};
    } full, prefix;
    DeviceArray<int32_t> packed_ids(sz(m, stride));
    DeviceArray<float> packed_vals(sz(m, stride));
    bool reduced = false;
    for (const bool rounded : {false, true}) {
        const auto verify = [&](Output& out, const int32_t* limit) {
            head::pruned::topk(input.get(), m, stride, w, idx, out.ids.get(), out.vals.get(), ws,
                                ctx.stream.get(), out.stats.get(), rounded, limit);
        };
        const bool capture_input = rounded && mapped != nullptr;
        cuda::Graph graph;
        graph.capture(ctx.stream.get(), [&] {
            if (capture_input) {
                CUDA_CHECK(cudaMemcpyAsync(args.get(), mapped, sizeof(SoloStepArgs),
                                           cudaMemcpyDefault, ctx.stream.get()));
                consumed.record_external(ctx.stream.get());
            }
            verify(full, nullptr);
            verify(prefix, &args.get()->top_k);
            kernels::control::verify_accept_tree_topk_dev(
                prefix.ids.get(), prefix.vals.get(), stride, spec.get(), args.get(),
                prefix.accept.get(), prefix.commit.get(), prefix.emitted.get(), ctx.stream.get());
        });
        graph.instantiate(ctx.stream.get());
        for (int i = -2; i <= stride; ++i) {
            if (fast && i != -2 && i != 0 && i != 1 && i != 20 && i != stride) continue;
            SoloStepArgs a{};
            a.top_k = i < 1 ? (i == -2 ? stride + 1 : i)
                            : (i % 2 == 0 ? stride + 1 - i / 2 : (i + 1) / 2);
            a.rng_seed = 42u + static_cast<uint64_t>(i + 2);
            a.rng_counter = rounded ? ~uint64_t{3} : a.rng_seed * 17;
            a.temperature = 0.85f;
            a.top_p = rounded ? 0.95f : 1.0f;
            a.min_p = rounded ? 0.01f : 0.0f;
            a.softcap = rounded ? 30.0f : 0.0f;
            std::memcpy(staged.data(), &a, sizeof(a));
            if (!capture_input) {
                CUDA_CHECK(cudaMemcpyAsync(args.get(), staged.data(), sizeof(a),
                                           cudaMemcpyHostToDevice, ctx.stream.get()));
                consumed.record(ctx.stream.get());
            }
            prefix.ids.poison(rounded ? 0x00 : 0xFF, ctx.stream.get());
            prefix.vals.poison(rounded ? 0x7F : 0xFF, ctx.stream.get());
            graph.launch(ctx.stream.get());
            cuda::sync_stage(consumed);
            std::memset(staged.data(), 0xFF, sizeof(a));
            const int k = a.top_k >= 1 && a.top_k <= stride ? a.top_k : stride;
            CUDA_CHECK(cudaMemcpy2DAsync(packed_ids.get(), sz(k) * sizeof(int32_t), full.ids.get(),
                                         stride * sizeof(int32_t), sz(k) * sizeof(int32_t), m,
                                         cudaMemcpyDeviceToDevice, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpy2DAsync(packed_vals.get(), sz(k) * sizeof(float), full.vals.get(),
                                         stride * sizeof(float), sz(k) * sizeof(float), m,
                                         cudaMemcpyDeviceToDevice, ctx.stream.get()));
            head::verify_accept_tree_topk(
                packed_ids.get(), packed_vals.get(), k, spec.get(),
                {a.temperature, k, a.top_p, a.softcap, a.min_p}, a.rng_seed, a.rng_counter,
                full.accept.get(), full.commit.get(), full.emitted.get(), ctx.stream.get());
            ctx.sync();
            const auto full_ids = full.ids.download();
            const auto ids = prefix.ids.download();
            const auto full_vals = full.vals.download();
            const auto vals = prefix.vals.download();
            SEPPIA_TEST_EQ(ids[0], 224);
            SEPPIA_TEST_EQ(vals[0], rounded ? 28.0f : 28.0f * (1.0f + 0.5f / cols));
            if (k > 1) SEPPIA_TEST_EQ(ids[1], 225);
            for (int j = 0; j < k; ++j) {
                SEPPIA_TEST_EQ(ids[sz(6, stride) + sz(j)], j);
                SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(vals[sz(6, stride) + sz(j)]), 0u);
                SEPPIA_TEST_EQ(ids[sz(7, stride) + sz(j)], -1);
                SEPPIA_TEST_EQ(vals[sz(7, stride) + sz(j)], -std::numeric_limits<float>::infinity());
            }
            for (int row = 0; row < m; ++row) {
                for (int j = 0; j < stride; ++j) {
                    const auto off = sz(row, stride) + sz(j);
                    SEPPIA_TEST_EQ(ids[off], j < k ? full_ids[off] : (rounded ? 0 : -1));
                    const uint32_t bits = std::bit_cast<uint32_t>(full_vals[off]);
                    const uint32_t tail = rounded ? 0x7F7F7F7Fu : 0xFFFFFFFFu;
                    SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(vals[off]), j < k ? bits : tail);
                }
            }
            const auto ref = full.accept.download()[0];
            const auto actual = prefix.accept.download()[0];
            const auto a_path = full.commit.download()[0];
            const auto b_path = prefix.commit.download()[0];
            const auto a_tokens = full.emitted.download();
            const auto b_tokens = prefix.emitted.download();
            SEPPIA_TEST_EQ(actual.accepted, ref.accepted);
            SEPPIA_TEST_EQ(actual.next, ref.next);
            SEPPIA_TEST_EQ(b_path.count, a_path.count);
            SEPPIA_TEST_EQ(b_path.count, actual.accepted + 1);
            if (k == 1) SEPPIA_TEST_EQ(actual.accepted, 5);
            for (int j = 0; j < b_path.count; ++j) {
                SEPPIA_TEST_EQ(b_path.path[j], a_path.path[j]);
                SEPPIA_TEST_EQ(b_tokens[sz(j)], a_tokens[sz(j)]);
            }
            const auto before = full.stats.download()[0];
            const auto after = prefix.stats.download()[0];
            SEPPIA_TEST_CHECK(after.surv3_rows <= before.surv3_rows);
            SEPPIA_TEST_CHECK(after.surv4_rows <= before.surv4_rows);
            reduced |= after.surv4_rows < before.surv4_rows;
        }
    }
    SEPPIA_TEST_CHECK(reduced);
    std::printf("PASS active_topk_graph K=1..64, invalid limits, ties, NaN, RNG and commits\n");
}

bool test_argmax(const GpuContext& ctx, Rng& rng) {
    constexpr int rows = 9;
    std::vector<float> l(sz(rows, k_vocab_stride), -100.0f);
    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < k_vocab; ++v) l[sz(r, k_vocab_stride) + sz(v)] = static_cast<float>(rng.normal() * 2.0);
    }
    l[777] = 50.0f;
    l[123] = 50.0f;
    l[sz(1, k_vocab_stride) + sz(k_vocab - 1)] = 60.0f;
    l[sz(4, k_vocab_stride) + 999] = 40.0f;
    l[sz(4, k_vocab_stride) + 77] = 40.0f;

    DeviceArray<float> dl(l);
    DeviceArray<int32_t> out9(rows), out8(8);
    HeadWs hws(8);
    head::argmax(dl.get(), rows, k_vocab, k_vocab_stride, out9.get(), hws.view(), ctx.stream.get());
    head::argmax(dl.get(), 8, k_vocab, k_vocab_stride, out8.get(), hws.view(), ctx.stream.get());
    ctx.sync();

    const auto g9 = out9.download(), g8 = out8.download();
    bool ok = (g9[0] == 123 && g9[1] == k_vocab - 1 && g9[4] == 77);
    for (int r = 0; r < 8; ++r) ok &= (g8[sz(r)] == g9[sz(r)]);
    std::printf("%s argmax (float4 padded stride, fast vs single-CTA)\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_probs_and_softcap(const GpuContext& ctx, Rng& rng) {
    HeadWs hws(8);
    bool ok = true;
    const head::SamplingParams cases[] = {
        {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .softcap = 0.0f},
        {.temperature = 0.8f, .top_k = 50, .top_p = 1.0f, .softcap = 0.0f},
        {.temperature = 1.0f, .top_k = 0, .top_p = 0.9f, .softcap = 30.0f},
        {.temperature = 0.7f, .top_k = 40, .top_p = 0.85f, .softcap = 30.0f},
    };
    for (const auto& p : cases) {
        std::vector<float> l = randn(rng, k_vocab, 4.0);
        for (int i = 0; i < 40; ++i) l[rng.next() % k_vocab] = static_cast<float>(12.0 + rng.normal() * 5.0);
        DeviceArray<float> dl(l), dp(k_vocab);
        head::sampling_probs(dl.get(), 1, k_vocab, k_vocab, p, dp.get(), hws.view(), ctx.stream.get());
        ctx.sync();
        const auto got = dp.download();
        const auto ref = probs_oracle(l.data(), k_vocab, p);
        double max_err = 0.0, sum = 0.0;
        std::size_t supp = 0;
        for (int i = 0; i < k_vocab; ++i) {
            max_err = std::max(max_err, std::fabs(got[sz(i)] - ref[sz(i)]));
            sum += got[sz(i)];
            supp += ((got[sz(i)] > 0.0f) != (ref[sz(i)] > 0.0));
        }
        const bool pass = (max_err < 1e-5 && std::fabs(sum - 1.0) < 1e-4 && supp == 0);
        std::printf("%s sampling_probs T=%.2f k=%d p=%.2f cap=%.1f: max_err=%.2e sum=%.6f supp=%zu\n",
                    pass ? "PASS" : "FAIL", p.temperature, p.top_k, p.top_p, p.softcap, max_err, sum, supp);
        ok &= pass;
    }
    return ok;
}

bool test_sample_seed_and_uniform(const GpuContext& ctx, Rng& rng) {
    HeadWs hws(8);
    DeviceArray<float> dl(randn(rng, sz(2, k_vocab_stride), 2.0));
    DeviceArray<int32_t> a(2), b(2), c(2), d(2), e(2);
    head::SamplerRng r1{7, 0}, r2{7, 0}, r3{7, 0}, ru{99, 5};
    const auto ws = hws.view();
    head::argmax(dl.get(), 2, k_vocab, k_vocab_stride, a.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.0f, 0, 1.0f, 30.0f}, r1, b.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {1.0f, 1, 1.0f, 30.0f}, r1, c.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f}, r2, d.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f}, r3, e.get(), ws, ctx.stream.get());

    constexpr int n_u = 50000;
    DeviceArray<float> du(n_u);
    head::uniform(n_u, ru, du.get(), ctx.stream.get());
    ctx.sync();
    const auto u = du.download();
    double mean = 0.0;
    bool in_range = true;
    for (float v : u) {
        mean += v / n_u;
        in_range &= (v >= 0.0f && v < 1.0f);
    }
    const bool ok = (a.download() == b.download() && a.download() == c.download() &&
                     d.download() == e.download() && r1.counter == 0 && r2.counter == 1 &&
                     ru.counter == 6 && in_range && std::fabs(mean - 0.5) < 0.006);
    std::printf("%s sample greedy/top-1/seed determinism & uniform (mean=%.4f)\n", ok ? "PASS" : "FAIL", mean);
    return ok;
}

bool test_verify_accept(const GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_v = 16;
    HeadWs hws(8);
    VerifyWs vws(8, k_v);
    bool ok = true;

    auto run_1tok_trials = [&](const char* tag, int vocab, int full_trials, const DeviceArray<float>& dtgt,
                               const spec::Proposal& prop, const head::SamplingParams& sp,
                               head::SamplerRng sr, VerifyWs& vw, const std::vector<double>& p0,
                               double expect_acc, bool check_zero_leaks, auto&& draw_fn) {
        const int trials = fast ? 16 : full_trials;
        DeviceArray<int32_t> ddraft(1);
        DeviceArray<head::Acceptance> dout(1);
        spec::Proposal p = prop;
        p.tokens_dev = ddraft.get();
        std::vector<long> counts(sz(vocab), 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            const int32_t tok = draw_fn();
            ddraft.upload(std::vector<int32_t>{tok});
            head::verify_accept(dtgt.get(), 2, vocab, vocab, p, sp, sr, vw.view(), dout.get(),
                                hws.view(), ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            if (res.accepted == 1) { ++acc_cnt; ++counts[sz(tok)]; }
            else { ++counts[sz(res.next)]; }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(expect_acc * (1.0 - expect_acc) / trials + 1e-12);
        const HistStats hs = hist_z_stats(counts, trials, p0);
        const bool pass = fast ? (!check_zero_leaks || hs.zero_leaks == 0)
                               : ((!check_zero_leaks || hs.zero_leaks == 0) &&
                                  std::fabs(acc_rate - expect_acc) <= 5.0 * acc_sd + 1e-9 && hs.max_z < 5.0);
        std::printf("%s %s: acc=%.4f (want %.4f) max_z=%.2f leak=%d\n", pass ? "PASS" : "FAIL",
                    tag, acc_rate, expect_acc, hs.max_z, hs.zero_leaks);
        ok &= pass;
    };

    {
        std::vector<float> tgt(4 * k_v, -10.0f);
        tgt[0 * k_v + 3] = 5.0f; tgt[1 * k_v + 7] = 5.0f; tgt[2 * k_v + 2] = 5.0f; tgt[3 * k_v + 9] = 5.0f;
        DeviceArray<float> dtgt(tgt), dlogits(std::vector<float>(3 * k_v, -10.0f));
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{3, 7, 11}), dcnt(std::vector<int32_t>{3});
        DeviceArray<head::Acceptance> dout(1);
        head::SamplerRng sr{1, 0};
        for (spec::Mode mode : {spec::Mode::distribution, spec::Mode::greedy_only}) {
            spec::Proposal prop{};
            prop.mode = mode; prop.tokens_dev = ddrafts.get(); prop.count_dev = dcnt.get();
            prop.logits_dev = (mode == spec::Mode::distribution) ? dlogits.get() : nullptr;
            prop.logits_stride_elems = k_v; prop.max_tokens = 3;
            head::verify_accept(dtgt.get(), 4, k_v, k_v, prop, {0.0f, 0, 1.0f, 0.0f}, sr, vws.view(),
                                dout.get(), hws.view(), ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            ok &= (res.accepted == 2 && res.next == 2);
        }
    }

    {
        const int trials = fast ? 512 : 12000;
        constexpr int32_t d0 = 4;
        std::vector<double> p0(k_v), p1(k_v);
        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < k_v; ++i) {
            p0[sz(i)] = (i == 5) ? 0.05 : (0.1 + 0.05 * (i % 4));
            p1[sz(i)] = 0.1 + 0.03 * i;
            s0 += p0[sz(i)]; s1 += p1[sz(i)];
        }
        std::vector<float> tgt(2 * k_v);
        for (int i = 0; i < k_v; ++i) {
            p0[sz(i)] /= s0; p1[sz(i)] /= s1;
            tgt[sz(i)] = static_cast<float>(std::log(p0[sz(i)]));
            tgt[sz(k_v + i)] = static_cast<float>(std::log(p1[sz(i)]));
        }
        DeviceArray<float> dtgt(tgt);
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{d0});
        DeviceArray<head::Acceptance> dout(trials);
        spec::Proposal prop{};
        prop.mode = spec::Mode::greedy_only; prop.tokens_dev = ddrafts.get(); prop.max_tokens = 1;
        head::SamplerRng sr{4242, 0};
        for (int t = 0; t < trials; ++t) {
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, {1.0f, 0, 1.0f, 0.0f}, sr, vws.view(),
                                dout.get() + t, hws.view(), ctx.stream.get());
        }
        ctx.sync();
        const auto res = dout.download();
        std::vector<long> counts(k_v, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            if (res[sz(t)].accepted == 1) { ++counts[d0]; ++acc_cnt; }
            else { SEPPIA_TEST_CHECK(res[sz(t)].next != d0); ++counts[sz(res[sz(t)].next)]; }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(p0[d0] * (1.0 - p0[d0]) / trials);
        const HistStats hs = hist_z_stats(counts, trials, p0);
        const bool pass =
            (std::fabs(acc_rate - p0[d0]) <= 5.0 * acc_sd + 1e-9 && hs.max_z < 5.0);
        std::printf("%s verify_accept greedy_only point-mass T>0: acc=%.4f (want %.4f) max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", acc_rate, p0[d0], hs.max_z);
        ok &= pass;
    }

    {
        const std::vector<float> tgt = randn(rng, 2 * k_v, 1.2), dlog = randn(rng, k_v, 1.2);
        const head::SamplingParams sp{0.9f, 0, 1.0f, 0.0f};
        const auto p0 = probs_oracle(tgt.data(), k_v, sp), q0 = probs_oracle(dlog.data(), k_v, sp);
        double expect_acc = 0.0;
        for (int i = 0; i < k_v; ++i) expect_acc += std::min(p0[sz(i)], q0[sz(i)]);
        DeviceArray<float> dtgt(tgt), ddlog(dlog);
        spec::Proposal prop{};
        prop.mode = spec::Mode::distribution; prop.logits_dev = ddlog.get();
        prop.logits_stride_elems = k_v; prop.max_tokens = 1;
        run_1tok_trials("verify_accept distribution T>0", k_v, 8000, dtgt, prop, sp, {777, 0},
                        vws, p0, expect_acc, false, [&] { return draw_categorical(rng, q0); });
    }

    {
        constexpr int k_sv = 4096, k_sk = 16, k_stride = head::k_max_sparse_topk;
        const head::SamplingParams sp{1.0f, 20, 0.95f, 0.0f};
        std::vector<float> tgt(2 * k_sv, -20.0f);
        const std::vector<int32_t> hot_ids = {
            5, 19, 102, 511, 1023, 1024, 1500, 2047, 2048, 2600,
            3071, 3072, 3500, 3900, 4000, 4095, 17, 888, 2222, 3333, 77, 1777
        };
        for (std::size_t i = 0; i < hot_ids.size(); ++i) {
            tgt[sz(hot_ids[i])] = 3.5f - 0.14f * static_cast<float>(i);
            tgt[sz(k_sv + hot_ids[i])] = 2.5f - 0.10f * static_cast<float>((i + 5) % hot_ids.size());
        }
        const auto p0 = probs_oracle(tgt.data(), k_sv, sp);
        std::vector<int32_t> s_ids(k_stride, -1);
        std::vector<float> s_probs(k_stride, 0.0f);
        double q_sum = 0.0;
        for (int k = 0; k < k_sk; ++k) {
            s_ids[sz(k)] = (k < 12) ? hot_ids[sz(k)] : (100 + k * 250);
            s_probs[sz(k)] = static_cast<float>(std::exp(2.2 - 0.18 * k));
            q_sum += s_probs[sz(k)];
        }
        std::vector<double> q_full(k_sv, 0.0);
        for (int k = 0; k < k_sk; ++k) {
            s_probs[sz(k)] = static_cast<float>(s_probs[sz(k)] / q_sum);
            q_full[sz(s_ids[sz(k)])] += s_probs[sz(k)];
        }
        double expect_acc = 0.0;
        for (int i = 0; i < k_sv; ++i) expect_acc += std::min(p0[sz(i)], q_full[sz(i)]);

        VerifyWs vws_sp(8, k_sv);
        DeviceArray<float> dtgt(tgt), ds_probs(s_probs);
        DeviceArray<int32_t> ds_ids(s_ids);
        spec::Proposal prop{};
        prop.mode = spec::Mode::greedy_only; prop.max_tokens = 1;
        prop.sparse_ids_dev = ds_ids.get(); prop.sparse_probs_dev = ds_probs.get();
        prop.sparse_stride_elems = k_stride; prop.sparse_k_elems = k_sk;
        run_1tok_trials("verify_accept sparse_distribution T=1.0 top_k=20 top_p=0.95", k_sv, 16000,
                        dtgt, prop, sp, {9911, 0}, vws_sp, p0, expect_acc, true,
                        [&] { return draw_sparse(rng, s_ids.data(), s_probs.data(), k_sk); });

        std::vector<float> tgt4(4 * k_sv, -20.0f), probs4(3 * k_stride, 0.0f);
        std::vector<int32_t> ids4(3 * k_stride, -1), drafts4(3, 0);
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 8; ++k) tgt4[sz(r, k_sv) + sz((r * 1024 + k * 71) % k_sv)] = 4.0f - 0.3f * k;
        }
        for (int r = 0; r < 3; ++r) {
            const auto pr = probs_oracle(tgt4.data() + sz(r, k_sv), k_sv, sp);
            int slot = 0;
            for (int i = 0; i < k_sv && slot < k_stride; ++i) {
                if (pr[sz(i)] > 0.0) {
                    ids4[sz(r, k_stride) + sz(slot)] = i;
                    probs4[sz(r, k_stride) + sz(slot)] = static_cast<float>(pr[sz(i)]);
                    ++slot;
                }
            }
            drafts4[sz(r)] = ids4[sz(r, k_stride)];
        }
        DeviceArray<float> dtgt4(tgt4), dprobs4(probs4);
        DeviceArray<int32_t> dids4(ids4), ddrafts4(drafts4);
        DeviceArray<head::Acceptance> dout(1);
        spec::Proposal prop4{};
        prop4.mode = spec::Mode::greedy_only; prop4.tokens_dev = ddrafts4.get(); prop4.max_tokens = 3;
        prop4.sparse_ids_dev = dids4.get(); prop4.sparse_probs_dev = dprobs4.get();
        prop4.sparse_stride_elems = k_stride; prop4.sparse_k_elems = 8;
        head::SamplerRng sr4{9911, 0};
        head::verify_accept(dtgt4.get(), 4, k_sv, k_sv, prop4, sp, sr4, vws_sp.view(), dout.get(),
                            hws.view(), ctx.stream.get());
        ctx.sync();
        const auto res4 = dout.download()[0];
        const auto p3 = probs_oracle(tgt4.data() + sz(3, k_sv), k_sv, sp);
        const bool perf_ok = (res4.accepted == 3 && res4.next >= 0 && res4.next < k_sv && p3[sz(res4.next)] > 0.0);
        std::printf("%s verify_accept sparse exact-match 3/3 accept: acc=%d next=%d\n",
                    perf_ok ? "PASS" : "FAIL", res4.accepted, res4.next);
        ok &= perf_ok;
    }

    {
        constexpr int k_elems = 24, k_req = 12;
        const int trials = fast ? 16 : 8000;
        constexpr float k_top_p = 0.85f, k_temp = 0.9f;
        std::vector<int32_t> ids(k_elems);
        std::vector<float> logits(k_elems);
        for (int i = 0; i < k_elems; ++i) {
            ids[sz(i)] = 100 + ((i * 7) % k_elems) * 13;
            logits[sz(i)] = static_cast<float>(rng.normal() * 1.4);
        }
        std::vector<int> order(k_elems);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return logits[sz(a)] != logits[sz(b)] ? (logits[sz(a)] > logits[sz(b)]) : (ids[sz(a)] < ids[sz(b)]);
        });
        std::vector<double> ref_p(k_elems, 0.0);
        double z = 0.0, cdf = 0.0, z2 = 0.0;
        for (int r = 0; r < k_req; ++r) {
            ref_p[sz(r)] = std::exp((logits[sz(order[sz(r)])] - logits[sz(order[0])]) / k_temp);
            z += ref_p[sz(r)];
        }
        for (int r = 0; r < k_req; ++r) {
            ref_p[sz(r)] /= z;
            const bool keep = (r == 0) || (cdf < k_top_p);
            cdf += ref_p[sz(r)];
            if (!keep) ref_p[sz(r)] = 0.0;
            z2 += ref_p[sz(r)];
        }
        for (int r = 0; r < k_req; ++r) ref_p[sz(r)] /= z2;

        DeviceArray<int32_t> dids(ids), dout_tok(1), dsparse_ids(k_elems), dtopk(std::vector<int32_t>{k_req});
        DeviceArray<float> dlogits(logits), dsparse_probs(k_elems), dout_top_p(1),
            dtemp(std::vector<float>{k_temp}), dtopp(std::vector<float>{k_top_p});
        DeviceArray<uint64_t> dseed(1);
        std::vector<long> counts(k_elems, 0);
        bool prob_ok = true;
        for (int t = 0; t < trials; ++t) {
            dseed.upload(std::vector<uint64_t>{static_cast<uint64_t>(t + 1) * 1000003ULL});
            head::sample_sparse_topk(dids.get(), dlogits.get(), k_elems, dtemp.get(), dtopk.get(),
                                     dtopp.get(), dseed.get(), 0, dout_tok.get(), dsparse_ids.get(),
                                     dsparse_probs.get(), ctx.stream.get(), dout_top_p.get());
            ctx.sync();
            if (t == 0) {
                const auto g_ids = dsparse_ids.download();
                const auto g_p = dsparse_probs.download();
                prob_ok &= (std::fabs(dout_top_p.download()[0] - static_cast<float>(ref_p[0])) <= 1e-5f);
                for (int r = 0; r < k_elems; ++r) {
                    const int32_t want = (ref_p[sz(r)] > 0.0) ? ids[sz(order[sz(r)])] : -1;
                    prob_ok &= (g_ids[sz(r)] == want && std::fabs(g_p[sz(r)] - ref_p[sz(r)]) <= 1e-4);
                }
            }
            const int32_t tok = dout_tok.download()[0];
            int found = -1;
            for (int r = 0; r < k_elems; ++r) if (ids[sz(order[sz(r)])] == tok) { found = r; break; }
            if (found < 0 || ref_p[sz(found)] == 0.0) prob_ok = false; else ++counts[sz(found)];
        }
        const HistStats hs = hist_z_stats(counts, trials, ref_p);
        const bool pass = fast ? prob_ok : (prob_ok && hs.max_z < 5.0);
        std::printf("%s sample_sparse_topk T=0.9 top_k=12 top_p=0.85: prob_ok=%d max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", int(prob_ok), hs.max_z);
        ok &= pass;
    }

    {
        constexpr int k_sv = 4096, k_sk = 16, k_sm = 3;
        const int trials = fast ? 16 : 16000;
        std::vector<float> t_logits(sz(k_sm, k_sv), -20.0f);
        const int32_t s0_ids[6] = {12, 513, 1025, 2049, 3073, 4090}, s1_ids[4] = {77, 1111, 2222, 3333};
        const float s0_t[6] = {2.4f, 2.1f, 1.5f, 1.0f, 0.4f, -0.2f},
                    s0_q[6] = {0.42f, 0.28f, 0.14f, 0.09f, 0.05f, 0.02f},
                    s1_t[4] = {2.2f, 1.4f, 0.9f, 0.1f};
        for (int i = 0; i < 6; ++i) t_logits[sz(s0_ids[i])] = s0_t[i];
        for (int i = 0; i < 4; ++i) t_logits[sz(k_sv + s1_ids[i])] = s1_t[i];
        t_logits[sz(2, k_sv) + 888] = 5.0f;

        const head::SamplingParams sp{1.0f, 20, 0.95f, 0.0f};
        const auto p0_ref = probs_oracle(t_logits.data(), k_sv, sp),
                   p1_ref = probs_oracle(t_logits.data() + k_sv, k_sv, sp);
        std::vector<int32_t> sp_ids(2 * k_sk, -1);
        std::vector<float> sp_probs(2 * k_sk, 0.0f);
        for (int i = 0; i < 6; ++i) { sp_ids[sz(i)] = s0_ids[i]; sp_probs[sz(i)] = s0_q[i]; }
        sp_ids[k_sk] = s1_ids[0]; sp_probs[k_sk] = 1.0f;

        DeviceArray<float> d_tlog(t_logits), d_sp_probs(sp_probs);
        DeviceArray<int32_t> d_sp_ids(sp_ids), d_draft(2);
        DeviceArray<head::Acceptance> d_acc(1);
        HeadWs ws2(k_sm);
        VerifyWs vws2(k_sm, k_sv);
        spec::Proposal prop{};
        prop.mode = spec::Mode::greedy_only; prop.tokens_dev = d_draft.get();
        prop.max_tokens = 2; prop.host_count = 2;
        prop.sparse_ids_dev = d_sp_ids.get(); prop.sparse_probs_dev = d_sp_probs.get();
        prop.sparse_stride_elems = k_sk; prop.sparse_k_elems = k_sk;

        head::SamplerRng sr{77123ULL, 0ULL};
        std::vector<long> cnt0(k_sv, 0), cnt1(k_sv, 0);
        int s1_seen = 0, s1_acc = 0;
        for (int t = 0; t < trials; ++t) {
            const int32_t d0 = draw_sparse(rng, s0_ids, s0_q, 6);
            d_draft.upload(std::vector<int32_t>{d0, s1_ids[0]});
            head::verify_accept(d_tlog.get(), k_sm, k_sv, k_sv, prop, sp, sr, vws2.view(),
                                d_acc.get(), ws2.view(), ctx.stream.get());
            ctx.sync();
            const auto r = d_acc.download()[0];
            ++cnt0[sz(r.accepted >= 1 ? d0 : r.next)];
            if (r.accepted >= 1) {
                ++s1_seen; if (r.accepted >= 2) ++s1_acc;
                ++cnt1[sz(r.accepted >= 2 ? s1_ids[0] : r.next)];
            }
        }
        const HistStats hs0 = hist_z_stats(cnt0, trials, p0_ref), hs1 = hist_z_stats(cnt1, s1_seen, p1_ref);
        const double acc1 = static_cast<double>(s1_acc) / std::max(s1_seen, 1);
        const bool pass = fast ? (hs0.zero_leaks == 0 && hs1.zero_leaks == 0)
                               : (hs0.zero_leaks == 0 && hs1.zero_leaks == 0 && hs0.max_z < 4.5 &&
                                  hs1.max_z < 4.5 && std::fabs(acc1 - p1_ref[sz(s1_ids[0])]) < 0.025);
        std::printf("%s verify_accept mixed sparse+pointmass suffix T=1.0: max_z0=%.2f max_z1=%.2f s1_acc=%.4f(want %.4f) leak=%d\n",
                    pass ? "PASS" : "FAIL", hs0.max_z, hs1.max_z, acc1, p1_ref[sz(s1_ids[0])],
                    hs0.zero_leaks + hs1.zero_leaks);
        ok &= pass;
    }
    return ok;
}

bool test_bitmask_and_softcap(GpuContext& ctx, Rng& rng) {
    constexpr int k_rows = 4, k_bm_vocab = 1003, k_stride = 1024;
    const int words = head::bitmask_words(k_bm_vocab);
    const int bm_stride = head::bitmask_stride_words(k_bm_vocab);
    std::vector<float> h_logits(sz(k_rows, k_stride), 0.0f);
    std::vector<uint32_t> h_mask(sz(k_rows, bm_stride), 0u);
    auto allowed = [&](int r, int v) {
        return ((h_mask[sz(r, bm_stride) + sz(v >> 5)] >> (v & 31)) & 1u) != 0u;
    };

    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_bm_vocab; ++v) h_logits[sz(r, k_stride) + sz(v)] = 50.0f + static_cast<float>(rng.normal());
        if (r == 0) {
            std::fill_n(&h_mask[sz(r, bm_stride)], words, 0xFFFFFFFFu);
        } else {
            for (int id : {(r * 97) % k_bm_vocab, (r * 313 + 17) % k_bm_vocab, k_bm_vocab - 1}) {
                h_mask[sz(r, bm_stride) + sz(id >> 5)] |= (uint32_t{1} << (id & 31));
                h_logits[sz(r, k_stride) + sz(id)] = -5.0f;
            }
        }
    }

    DeviceArray<float> d_logits(h_logits), d_probs(sz(k_rows, k_bm_vocab));
    DeviceArray<uint32_t> d_mask(h_mask);
    head::apply_bitmask(d_logits.get(), d_mask.get(), k_rows, k_bm_vocab, k_stride, bm_stride,
                        ctx.stream.get());
    ctx.sync();

    const auto out_logits = d_logits.download();
    bool mask_exact = true;
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_bm_vocab; ++v) {
            const float got = out_logits[sz(r, k_stride) + sz(v)];
            const bool ok_v = allowed(r, v) ? (got == h_logits[sz(r, k_stride) + sz(v)])
                                            : (std::isinf(got) && got < 0.0f);
            mask_exact &= ok_v;
        }
    }
    std::printf("%s apply_bitmask exact values\n", mask_exact ? "PASS" : "FAIL");

    HeadWs hws(k_rows);
    const head::SamplingParams sp{0.8f, 32, 0.95f, 30.0f};
    head::sampling_probs(d_logits.get(), k_rows, k_bm_vocab, k_stride, sp, d_probs.get(),
                         hws.view(), ctx.stream.get());
    ctx.sync();
    const auto probs = d_probs.download();
    bool probs_ok = true;
    for (int r = 1; r < k_rows; ++r) {
        double sum_a = 0.0;
        for (int v = 0; v < k_bm_vocab; ++v) {
            const float p = probs[sz(r, k_bm_vocab) + sz(v)];
            if (!allowed(r, v) && p != 0.0f) probs_ok = false;
            if (allowed(r, v)) sum_a += p;
        }
        probs_ok &= (std::fabs(sum_a - 1.0) <= 1e-4);
    }
    std::printf("%s apply_bitmask + softcap sampling_probs\n", probs_ok ? "PASS" : "FAIL");

    DeviceArray<int32_t> d_sampled(k_rows);
    head::SamplerRng sr{4242, 0};
    bool sample_ok = true;
    for (int trial = 0; trial < 32; ++trial) {
        head::sample(d_logits.get(), k_rows, k_bm_vocab, k_stride, sp, sr, d_sampled.get(),
                     hws.view(), ctx.stream.get());
        ctx.sync();
        const auto got = d_sampled.download();
        for (int r = 1; r < k_rows; ++r) {
            const int32_t id = got[sz(r)];
            sample_ok &= (id >= 0 && id < k_bm_vocab && allowed(r, id));
        }
    }
    std::printf("%s apply_bitmask + softcap sample (32 trials)\n", sample_ok ? "PASS" : "FAIL");
    return mask_exact && probs_ok && sample_ok;
}

bool test_penalties_bias_and_counts(GpuContext& ctx, Rng& rng) {
    constexpr int k_rows = 4, k_v = 2048, k_stride = 2304;
    std::vector<float> h_orig(sz(k_rows, k_stride), 0.0f);
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_v; ++v) h_orig[sz(r, k_stride) + sz(v)] = static_cast<float>(rng.normal() * 4.0);
    }
    std::vector<uint32_t> h_counts(k_v, 0u);
    h_counts[7] = 1u;
    h_counts[42] = 3u;
    h_counts[1025] = 2u;
    const std::vector<int32_t> h_draft = {42, 99, 42};
    const std::vector<int32_t> inc_toks = {7, 42, 42, 42, 1025, 1025, 500}, dec_toks = {500, 500, 500};

    auto d_counts = DeviceArray<uint32_t>::zeroed(k_v);
    DeviceArray<int32_t> d_inc(inc_toks), d_dec(dec_toks), d_draft(h_draft);
    head::update_token_counts(d_counts.get(), d_inc.get(), static_cast<int>(inc_toks.size()), 1, k_v, ctx.stream.get());
    head::update_token_counts(d_counts.get(), d_dec.get(), static_cast<int>(dec_toks.size()), -1, k_v, ctx.stream.get());
    ctx.sync();
    const bool counts_ok = (d_counts.download() == h_counts);
    std::printf("%s update_token_counts inc/dec/clamp\n", counts_ok ? "PASS" : "FAIL");

    DeviceArray<float> d_logits(h_orig);
    const head::PenaltyParams pp{0.8f, 0.4f, 1.25f};
    const std::vector<int32_t> bias_ids = {0, 42, 777};
    const std::vector<float> bias_vals = {-100.0f, 3.5f, 100.0f};
    DeviceArray<int32_t> d_bids(bias_ids);
    DeviceArray<float> d_bvals(bias_vals);
    const std::vector<kernels::SlotInput> h_slot_spec{
        kernels::SlotInput{.slot_id = 0, .token_id = 0, .seq_tokens = 1, .draft_tokens = k_rows - 1, .offset_rows = 0},
    };
    const std::vector<head::SlotModifierArgs> h_mod_both{
        head::SlotModifierArgs{
            .counts_dev = d_counts.get(),
            .bias_ids_dev = d_bids.get(),
            .bias_vals_dev = d_bvals.get(),
            .penalties = pp,
            .num_biases = static_cast<int32_t>(bias_ids.size()),
            .has_penalties = true,
        },
    };
    DeviceArray<kernels::SlotInput> d_slot_spec(h_slot_spec);
    DeviceArray<head::SlotModifierArgs> d_mod_both(h_mod_both);
    head::apply_slot_modifiers_slots(d_logits.get(), 1, k_v, k_stride, d_slot_spec.get(),
                                     d_mod_both.get(), d_draft.get(), ctx.stream.get());
    ctx.sync();
    const auto got_logits = d_logits.download();
    bool math_ok = true;
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_v; ++v) {
            float ref = h_orig[sz(r, k_stride) + sz(v)];
            int c = static_cast<int>(h_counts[sz(v)]);
            for (int j = 0; j < r; ++j) c += (h_draft[sz(j)] == v);
            if (c > 0) {
                ref = (ref > 0.0f ? ref / pp.repeat : ref * pp.repeat) - pp.frequency * c - pp.presence;
            }
            for (std::size_t bi = 0; bi < bias_ids.size(); ++bi) if (bias_ids[bi] == v) ref += bias_vals[bi];
            math_ok &= (std::fabs(got_logits[sz(r, k_stride) + sz(v)] - ref) <= 1e-5f);
        }
    }
    std::printf("%s apply_slot_modifiers_slots penalties + bias exact oracle\n",
                math_ok ? "PASS" : "FAIL");

    HeadWs hws(k_rows);
    DeviceArray<float> d_spec_logits(h_orig), d_spec_probs(sz(k_rows, k_v));
    const head::SamplingParams sp{0.9f, 0, 1.0f, 0.0f, 0.05f};
    const std::vector<head::SlotModifierArgs> h_mod_pen{
        head::SlotModifierArgs{
            .counts_dev = d_counts.get(),
            .penalties = pp,
            .num_biases = 0,
            .has_penalties = true,
        },
    };
    DeviceArray<head::SlotModifierArgs> d_mod_pen(h_mod_pen);
    head::apply_slot_modifiers_slots(d_spec_logits.get(), 1, k_v, k_stride, d_slot_spec.get(),
                                     d_mod_pen.get(), d_draft.get(), ctx.stream.get());
    head::sampling_probs(d_spec_logits.get(), k_rows, k_v, k_stride, sp, d_spec_probs.get(), hws.view(), ctx.stream.get());
    ctx.sync();
    const auto spec_probs = d_spec_probs.download();

    DeviceArray<uint32_t> d_seq_counts(h_counts);
    DeviceArray<float> d_row(k_v), d_row_probs(k_v);
    DeviceArray<int32_t> d_one_tok(1), d_one_arg(1);
    const std::vector<kernels::SlotInput> h_slot_one{
        kernels::SlotInput{.slot_id = 0, .token_id = 0, .seq_tokens = 1, .draft_tokens = 0, .offset_rows = 0},
    };
    const std::vector<head::SlotModifierArgs> h_mod_seq{
        head::SlotModifierArgs{
            .counts_dev = d_seq_counts.get(),
            .penalties = pp,
            .num_biases = 0,
            .has_penalties = true,
        },
    };
    DeviceArray<kernels::SlotInput> d_slot_one(h_slot_one);
    DeviceArray<head::SlotModifierArgs> d_mod_seq(h_mod_seq);
    std::vector<int32_t> seq_argmax(k_rows, -1);
    bool equiv_ok = true;
    for (int r = 0; r < k_rows; ++r) {
        d_row.upload(std::span<const float>(&h_orig[sz(r, k_stride)], k_v));
        head::apply_slot_modifiers_slots(d_row.get(), 1, k_v, k_v, d_slot_one.get(),
                                         d_mod_seq.get(), nullptr, ctx.stream.get());
        head::sampling_probs(d_row.get(), 1, k_v, k_v, sp, d_row_probs.get(), hws.view(), ctx.stream.get());
        head::argmax(d_row.get(), 1, k_v, k_v, d_one_arg.get(), hws.view(), ctx.stream.get());
        ctx.sync();
        seq_argmax[sz(r)] = d_one_arg.download()[0];
        const auto seq_p = d_row_probs.download();
        for (int v = 0; v < k_v; ++v) {
            equiv_ok &= (std::fabs(spec_probs[sz(r, k_v) + sz(v)] - seq_p[sz(v)]) <= 1e-5f);
        }
        if (r < k_rows - 1) {
            d_one_tok.upload(std::vector<int32_t>{h_draft[sz(r)]});
            head::update_token_counts(d_seq_counts.get(), d_one_tok.get(), 1, 1, k_v, ctx.stream.get());
        }
    }
    spec::Proposal greedy_prop{};
    greedy_prop.mode = spec::Mode::greedy_only;
    greedy_prop.tokens_dev = d_draft.get();
    greedy_prop.max_tokens = k_rows - 1;
    greedy_prop.host_count = k_rows - 1;
    DeviceArray<head::Acceptance> d_acc(1);
    head::SamplerRng vrng{1234ULL, 0ULL};
    head::verify_accept(d_spec_logits.get(), k_rows, k_v, k_stride, greedy_prop,
                        {0.0f, 0, 1.0f, 0.0f, 0.0f}, vrng, {}, d_acc.get(), hws.view(),
                        ctx.stream.get());
    ctx.sync();
    const auto got_acc = d_acc.download()[0];
    int ref_acc = 0;
    while (ref_acc < k_rows - 1 && seq_argmax[sz(ref_acc)] == h_draft[sz(ref_acc)]) ++ref_acc;
    equiv_ok &= (got_acc.accepted == ref_acc && got_acc.next == seq_argmax[sz(ref_acc)]);
    std::printf("%s spec m=4 vs sequential m=1 penalties+min_p+verify_accept equivalence\n",
                equiv_ok ? "PASS" : "FAIL");

    constexpr int k_mod_v = 256;
    const std::vector<int32_t> prompt_ids = {10, 10, 20};
    nn::SlotSampler sampler;
    sampler.init(k_mod_v, 1, 1, ctx.stream.get());
    DeviceArray<float> d_dst(std::vector<float>(k_mod_v, 2.0f));

    struct ModCase {
        int rln;
        std::vector<int32_t> gen;
        std::array<std::pair<int, float>, 4> expect;
    };
    const ModCase mod_cases[] = {
        {0, {30, 30, 40}, {{{10, 2.0f}, {20, 2.0f}, {30, 0.0f}, {40, 0.5f}}}},
        {2, {30, 40, 50}, {{{10, 2.0f}, {30, 2.0f}, {40, 0.5f}, {50, 0.5f}}}},
        {-1, {10, 30}, {{{10, -0.5f}, {20, 0.5f}, {30, 0.5f}, {40, 2.0f}}}},
    };
    bool rln_ok = true;
    for (const auto& mc : mod_cases) {
        Sampling sp_cfg{};
        sp_cfg.presence_penalty = 1.0f;
        sp_cfg.frequency_penalty = 0.5f;
        sp_cfg.repeat_penalty = 1.0f;
        sp_cfg.repeat_last_n = mc.rln;
        const std::span<const int32_t> seed_hist =
            (sp_cfg.repeat_last_n == -1) ? std::span<const int32_t>(prompt_ids)
                                         : std::span<const int32_t>{};
        sampler.set_slot_modifiers(0, sp_cfg, seed_hist, ctx.stream.get());
        for (int32_t tok : mc.gen) {
            const int32_t one[1] = {tok};
            sampler.commit_slot_tokens(0, std::span<const int32_t>(one, 1), ctx.stream.get());
        }
        d_dst.upload(std::vector<float>(k_mod_v, 2.0f));
        const std::array<nn::SlotInput, 1> sin{
            nn::SlotInput{.slot_id = 0, .token_id = 0, .seq_tokens = 1, .draft_tokens = 0, .offset_rows = 0},
        };
        std::array<nn::SlotSampling, 1> ssamp{};
        ssamp[0].has_modifiers = true;
        nn::BatchRequest breq{};
        breq.bucket_slots = 1;
        breq.active_slots = 1;
        breq.total_rows = 1;
        breq.slots = sin;
        breq.sampling = ssamp;
        sampler.stage_request(breq, ctx.stream.get());
        sampler.emit_apply_and_sample(d_dst.get(), k_mod_v, breq, ctx.stream.get(), true);
        ctx.sync();
        const auto out = d_dst.download();
        for (const auto& [tok, want] : mc.expect) rln_ok &= (std::fabs(out[sz(tok)] - want) < 1e-5f);
    }
    std::printf("%s sampler slot0 repeat_last_n={0, 2, -1} semantics\n", rln_ok ? "PASS" : "FAIL");

    int graph_clears = 0;
    const bool grew_to_spec = sampler.ensure_spec_rows(
        k_mod_v, 1, 16, ctx.stream.get(), 0.0f, kernels::head::pruned::k_max_top_k,
        [&] { ++graph_clears; });
    const bool noop_same = sampler.ensure_spec_rows(
        k_mod_v, 1, 16, ctx.stream.get(), 0.0f, kernels::head::pruned::k_max_top_k,
        [&] { ++graph_clears; });
    const bool noop_smaller = sampler.ensure_spec_rows(
        k_mod_v, 1, 4, ctx.stream.get(), 0.0f, kernels::head::pruned::k_max_top_k,
        [&] { ++graph_clears; });
    bool resize_ok = grew_to_spec && !noop_same && !noop_smaller && graph_clears == 1 &&
                     sampler.max_rows() >= 16;

    nn::SlotSampler mod_sampler;
    mod_sampler.init(k_mod_v, 2, 2, ctx.stream.get(), 0.0f,
                     kernels::head::pruned::k_max_batch_rows,
                     kernels::head::pruned::k_max_top_k);
    Sampling s0_cfg{};
    s0_cfg.presence_penalty = 1.0f;
    s0_cfg.frequency_penalty = 0.5f;
    s0_cfg.repeat_penalty = 1.5f;
    s0_cfg.repeat_last_n = -1;
    s0_cfg.logit_bias.emplace_back(7, -1000.0f);
    const std::array<int32_t, 2> s0_hist{11, 11};
    mod_sampler.set_slot_modifiers(0, s0_cfg, s0_hist, ctx.stream.get());

    Sampling s1_cfg{};
    s1_cfg.presence_penalty = 1.0f;
    s1_cfg.repeat_last_n = -1;
    s1_cfg.logit_bias.emplace_back(9, -1000.0f);
    const std::array<int32_t, 1> s1_hist{13};
    mod_sampler.set_slot_modifiers(1, s1_cfg, s1_hist, ctx.stream.get());

    int mod_clears = 0;
    resize_ok &= mod_sampler.ensure_spec_rows(
        k_mod_v, 2, 128, ctx.stream.get(), 0.0f, kernels::head::pruned::k_max_top_k,
        [&] { ++mod_clears; });
    resize_ok &= (mod_clears == 1 && mod_sampler.max_rows() == 128 &&
                  mod_sampler.slot_has_modifiers(0) && mod_sampler.slot_has_modifiers(1));

    // Also exercise slot-count growth path while preserving active modifiers.
    resize_ok &= mod_sampler.ensure_spec_rows(
        k_mod_v, 4, 128, ctx.stream.get(), 0.0f, kernels::head::pruned::k_max_top_k,
        [&] { ++mod_clears; });
    resize_ok &= (mod_clears == 2 && mod_sampler.max_slots() == 4 &&
                  mod_sampler.slot_has_modifiers(0) && mod_sampler.slot_has_modifiers(1));

    std::vector<float> two_row_logits(sz(2, k_mod_v), 0.0f);
    two_row_logits[7] = 10.0f;
    two_row_logits[11] = 2.0f;
    two_row_logits[25] = 2.0f;
    two_row_logits[sz(1, k_mod_v) + 9] = 10.0f;
    two_row_logits[sz(1, k_mod_v) + 13] = 2.0f;
    two_row_logits[sz(1, k_mod_v) + 26] = 2.0f;
    DeviceArray<float> d_two_logits(two_row_logits);
    const std::array<nn::SlotInput, 2> sin2{
        nn::SlotInput{.slot_id = 0, .token_id = 0, .seq_tokens = 2, .draft_tokens = 0, .offset_rows = 0},
        nn::SlotInput{.slot_id = 1, .token_id = 0, .seq_tokens = 1, .draft_tokens = 0, .offset_rows = 1},
    };
    std::array<nn::SlotSampling, 2> ssamp2{};
    ssamp2[0].params.temperature = 0.0f;
    ssamp2[0].has_modifiers = true;
    ssamp2[1].params.temperature = 0.0f;
    ssamp2[1].has_modifiers = true;
    nn::BatchRequest breq2{};
    breq2.bucket_slots = 2;
    breq2.active_slots = 2;
    breq2.total_rows = 2;
    breq2.slots = sin2;
    breq2.sampling = ssamp2;
    mod_sampler.stage_request(breq2, ctx.stream.get());
    mod_sampler.emit_apply_and_sample(d_two_logits.get(), k_mod_v, breq2, ctx.stream.get(), true);
    const nn::BatchOut bres2 = mod_sampler.download_and_commit(breq2, ctx.stream.get());
    resize_ok &= (bres2.sampled_tokens.size() >= 2 && bres2.sampled_tokens[0] == 25 &&
                  bres2.sampled_tokens[1] == 26);

    const std::array<nn::SlotInput, 1> sin64{
        nn::SlotInput{.slot_id = 2, .token_id = 0, .seq_tokens = 1, .draft_tokens = 63, .offset_rows = 0},
    };
    std::array<nn::SlotSampling, 1> ssamp64{};
    ssamp64[0].params.temperature = 0.0f;
    nn::BatchRequest breq64{};
    breq64.bucket_slots = 1;
    breq64.verify_bucket_rows = 64;
    breq64.active_slots = 1;
    breq64.total_rows = 64;
    breq64.slots = sin64;
    breq64.sampling = ssamp64;
    const nn::SamplerGraphKey sk64 = mod_sampler.pick_graph_key(breq64, true, false);
    resize_ok &= (sk64.head_path == nn::HeadSamplePath::dense_logits);
    std::printf("%s sampler ensure_spec_rows (#688/#689) preserves modifiers & pruned_max_m\n",
                resize_ok ? "PASS" : "FAIL");
    return counts_ok && math_ok && equiv_ok && rln_ok && resize_ok;
}

bool test_min_p_sampling(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_v = 4096;
    const head::SamplingParams cases[] = {
        {0.8f, 0, 1.0f, 0.0f, 0.1f},
        {0.9f, 64, 0.95f, 0.0f, 0.05f},
        {1.0f, 0, 1.0f, 0.0f, 1.0f},
    };
    for (int rows : {2, 10}) {
        const std::vector<float> h_logits = randn(rng, sz(rows, k_v), 3.0);
        DeviceArray<float> d_logits(h_logits), d_probs(h_logits.size());
        DeviceArray<int32_t> d_out(rows);
        HeadWs hws(rows);
        for (const auto& sp : cases) {
            head::sampling_probs(d_logits.get(), rows, k_v, k_v, sp, d_probs.get(), hws.view(),
                                 ctx.stream.get());
            ctx.sync();
            const auto got_p = d_probs.download();
            double max_err = 0.0;
            for (int r = 0; r < rows; ++r) {
                const auto ref = probs_oracle(h_logits.data() + sz(r, k_v), k_v, sp);
                for (int v = 0; v < k_v; ++v) {
                    max_err = std::max(max_err, std::fabs(static_cast<double>(got_p[sz(r, k_v) + sz(v)]) - ref[sz(v)]));
                }
            }
            const bool p_ok = max_err < 1e-4;
            std::printf("%s min_p=%.2f top_k=%d top_p=%.2f rows=%d probs max_err=%.2e\n",
                        p_ok ? "PASS" : "FAIL", sp.min_p, sp.top_k, sp.top_p, rows, max_err);
            head::SamplerRng sr{777, 0};
            bool s_ok = true;
            for (int trial = 0; trial < 16; ++trial) {
                head::sample(d_logits.get(), rows, k_v, k_v, sp, sr, d_out.get(), hws.view(),
                             ctx.stream.get());
                ctx.sync();
                const auto toks = d_out.download();
                for (int r = 0; r < rows; ++r) {
                    const int32_t id = toks[sz(r)];
                    s_ok &= (id >= 0 && id < k_v && got_p[sz(r, k_v) + sz(id)] > 0.0f);
                }
            }
            std::printf("%s min_p=%.2f rows=%d sample support check\n", s_ok ? "PASS" : "FAIL",
                        sp.min_p, rows);
            ok &= (p_ok && s_ok);
        }
    }
    return ok;
}

bool test_topk_softcap(GpuContext& ctx) {
    constexpr int k_top_k = 4, k_batch = 256, k_rounds = 16, k_trials = k_batch * k_rounds;
    const std::vector<int32_t> base_ids = {101, 202, 303, 404};
    const std::vector<float> base_vals = {120.0f, 60.0f, 30.0f, 0.0f};
    std::vector<int32_t> h_ids(sz(k_batch, k_top_k));
    std::vector<float> h_vals(sz(k_batch, k_top_k));
    for (int r = 0; r < k_batch; ++r) {
        std::copy_n(base_ids.data(), k_top_k, &h_ids[sz(r, k_top_k)]);
        std::copy_n(base_vals.data(), k_top_k, &h_vals[sz(r, k_top_k)]);
    }
    DeviceArray<int32_t> d_ids(h_ids), d_out(k_batch);
    DeviceArray<float> d_vals(h_vals);

    const head::SamplingParams sp_cap{
        .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = 30.0f, .min_p = 0.0f};
    const auto ref_p = probs_oracle(base_vals.data(), k_top_k, sp_cap);
    SEPPIA_TEST_CHECK(ref_p[0] > 0.3 && ref_p[0] < 0.75 && ref_p[1] > 0.15 && ref_p[1] < 0.5);

    std::array<int, k_top_k> counts{};
    head::SamplerRng sr{424242, 0};
    for (int rd = 0; rd < k_rounds; ++rd) {
        head::sample_topk(d_ids.get(), d_vals.get(), k_batch, k_top_k, sp_cap, sr, d_out.get(),
                          ctx.stream.get());
        ctx.sync();
        for (int32_t tok : d_out.download()) {
            const auto it = std::find(base_ids.begin(), base_ids.end(), tok);
            if (it == base_ids.end()) return false;
            ++counts[static_cast<std::size_t>(it - base_ids.begin())];
        }
    }
    double max_err = 0.0;
    for (int k = 0; k < k_top_k; ++k) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(counts[sz(k)]) / k_trials - ref_p[sz(k)]));
    }

    const head::SamplingParams sp_nc{
        .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.0f};
    head::SamplerRng sr_nc{424242, 0};
    head::sample_topk(d_ids.get(), d_vals.get(), 64, k_top_k, sp_nc, sr_nc, d_out.get(),
                      ctx.stream.get());
    ctx.sync();
    const auto nc_toks = d_out.download();
    int nc_top0 = 0;
    for (int r = 0; r < 64; ++r) nc_top0 += (nc_toks[sz(r)] == base_ids[0]);
    const bool ok = (max_err <= 0.03 && nc_top0 == 64);
    std::printf("%s sample_topk softcap=30.0 distribution (max_err=%.4f, nocap_top0=%d/64)\n",
                ok ? "PASS" : "FAIL", max_err, nc_top0);
    return ok;
}

bool test_wide_verify_policy() {
    bool ok = true;
    for (const auto& [in, want] : std::array<std::pair<int, int>, 10>{
             {{0, 0}, {14, 0}, {15, 15}, {30, 15}, {31, 31}, {62, 31}, {63, 63}, {126, 63}, {127, 127}, {200, 127}}}) {
        ok &= (spec::bucket_wide_draft_tokens(in, 128) == want);
    }
    ok &= (spec::bucket_wide_draft_tokens(127, 64) == 63);
    ok &= (spec::bucket_wide_draft_tokens(63, 32) == 31);
    ok &= (spec::bucket_wide_draft_tokens(31, 16) == 15);
    ok &= (spec::bucket_wide_draft_tokens(15, 8) == 0);

    const std::array<int32_t, 5> batch = {99, 10, 20, 30, 40};
    const std::array<int32_t, 5> hit_mm = {10, 20, 77, 40, 50}, hit_all = {10, 20, 30, 40, 88};
    int acc = 0;
    int32_t next_tok = -1;
    ok &= (spec::match_wide_slice(hit_mm, batch, 0, acc, next_tok) && acc == 2 && next_tok == 77);
    acc = 0;
    next_tok = -1;
    ok &= (!spec::match_wide_slice(hit_all, batch, 0, acc, next_tok) && acc == 4 && next_tok == 88);
    std::printf("%s bucket_wide_draft_tokens & match_wide_slice\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_slot_sampler_verify_solo_full_matrix(const GpuContext& ctx, Rng& rng) {
    struct RowMaskConstraint final : public TokenConstraint {
        std::vector<int32_t> allowed_per_step;
        int step = 0;
        bool is_active() const noexcept override { return true; }
        bool fill_bitmask(uint32_t* dst, int words) override {
            std::fill_n(dst, words, 0u);
            const int32_t tok =
                allowed_per_step[static_cast<std::size_t>(step % static_cast<int>(allowed_per_step.size()))];
            const int w = tok / 32;
            const int b = tok % 32;
            if (w >= 0 && w < words) dst[w] = (uint32_t{1} << b);
            return true;
        }
        bool try_accept(int32_t) override {
            ++step;
            return true;
        }
        void accept(int32_t) override { ++step; }
        int checkpoint() const override { return step; }
        void rollback_to(int mark) override { step = mark; }
    };

    constexpr int k_case_vocab = 256;
    constexpr int k_max_rows = 64;
    nn::SlotSampler sampler;
    sampler.init(k_case_vocab, 1, k_max_rows, ctx.stream.get(), 0.0f, 0, 0);

    DeviceArray<float> d_logits(sz(k_max_rows, k_case_vocab));
    std::vector<float> h_logits(sz(k_max_rows, k_case_vocab), -3.0f);
    std::vector<int32_t> peaks(k_max_rows, 0);
    for (int r = 0; r < k_max_rows; ++r) {
        peaks[static_cast<std::size_t>(r)] = (r * 7 + 5) % k_case_vocab;
        float* row = h_logits.data() + sz(r, k_case_vocab);
        for (int v = 0; v < k_case_vocab; ++v) {
            row[v] = -2.0f + 0.02f * static_cast<float>((v * 11 + r * 3) % 37);
        }
        row[peaks[static_cast<std::size_t>(r)]] = 8.0f;
    }
    d_logits.upload(h_logits);

    const head::SamplingParams greedy_sp{.temperature = 0.0f};
    const head::SamplingParams stoch_sp{.temperature = 0.75f, .top_k = 16, .top_p = 0.95f};
    for (int rows : {1, 2, 8, 16, 32, 64}) {
        std::vector<int32_t> toks(static_cast<std::size_t>(rows), 1);
        for (int r = 1; r < rows; ++r) {
            toks[static_cast<std::size_t>(r)] = peaks[static_cast<std::size_t>(r - 1)];
        }
        const auto g_out = sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = d_logits.get(),
            .logits_stride_elems = k_case_vocab,
            .pos = 10,
            .rows = rows,
            .tokens = toks,
            .sampling = greedy_sp,
            .rng = head::SamplerRng{42ULL, 0ULL},
            .stream = ctx.stream.get(),
        });
        SEPPIA_TEST_EQ(g_out.accepted, rows - 1);
        SEPPIA_TEST_EQ(g_out.next_token, peaks[static_cast<std::size_t>(rows - 1)]);

        const auto s_out = sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = d_logits.get(),
            .logits_stride_elems = k_case_vocab,
            .pos = 10,
            .rows = rows,
            .tokens = toks,
            .sampling = stoch_sp,
            .rng = head::SamplerRng{99ULL + static_cast<uint64_t>(rows), 7ULL},
            .stream = ctx.stream.get(),
        });
        SEPPIA_TEST_CHECK(s_out.accepted >= 0 && s_out.accepted <= rows - 1);
        SEPPIA_TEST_EQ(s_out.rng_counter_after, 7ULL + static_cast<uint64_t>(s_out.accepted + 1));
    }

    Sampling mod_s{};
    mod_s.temperature = 0.0f;
    mod_s.logit_bias = {{peaks[0], -20.0f}};
    sampler.set_slot_modifiers(0, mod_s, {}, ctx.stream.get());
    {
        const std::array<int32_t, 4> mod_toks{1, peaks[0], peaks[1], peaks[2]};
        const auto m_out = sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = d_logits.get(),
            .logits_stride_elems = k_case_vocab,
            .pos = 10,
            .rows = 4,
            .tokens = mod_toks,
            .sampling = greedy_sp,
            .rng = head::SamplerRng{1ULL, 0ULL},
            .has_modifiers = true,
            .stream = ctx.stream.get(),
        });
        SEPPIA_TEST_EQ(m_out.accepted, 0);
        SEPPIA_TEST_CHECK(m_out.next_token != peaks[0]);
    }
    sampler.set_slot_modifiers(0, Sampling{.temperature = 0.0f}, {}, ctx.stream.get());

    {
        RowMaskConstraint c1;
        c1.allowed_per_step = {123};
        const std::array<int32_t, 1> t1{1};
        const auto r1 = sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = d_logits.get(),
            .logits_stride_elems = k_case_vocab,
            .pos = 4,
            .rows = 1,
            .tokens = t1,
            .sampling = greedy_sp,
            .rng = head::SamplerRng{1ULL, 0ULL},
            .constraint = &c1,
            .stream = ctx.stream.get(),
        });
        SEPPIA_TEST_EQ(r1.next_token, 123);
    }

    {
        RowMaskConstraint c64;
        c64.allowed_per_step.resize(k_max_rows);
        std::vector<int32_t> t64(k_max_rows, 1);
        for (int r = 0; r < k_max_rows; ++r) {
            c64.allowed_per_step[static_cast<std::size_t>(r)] = 200 + (r % 40);
            if (r > 0) t64[static_cast<std::size_t>(r)] = c64.allowed_per_step[static_cast<std::size_t>(r - 1)];
        }
        const int bm_words = sampler.bitmask_words();
        const int bm_stride = sampler.bitmask_stride_words();
        std::vector<uint32_t> h_bm(sz(k_max_rows, bm_stride), 0u);
        DeviceArray<uint32_t> d_bm(sz(k_max_rows, bm_stride));
        const auto r64 = sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = d_logits.get(),
            .logits_stride_elems = k_case_vocab,
            .pos = 4,
            .rows = k_max_rows,
            .tokens = t64,
            .sampling = greedy_sp,
            .rng = head::SamplerRng{1ULL, 0ULL},
            .constraint = &c64,
            .bitmask = nn::BitmaskBuf{h_bm.data(), d_bm.get(), bm_words, bm_stride},
            .stream = ctx.stream.get(),
        });
        SEPPIA_TEST_EQ(r64.accepted, k_max_rows - 1);
        SEPPIA_TEST_EQ(r64.next_token, c64.allowed_per_step[k_max_rows - 1]);
    }

    const std::array<int32_t, 2> short_toks{1, 2};
    SEPPIA_TEST_THROWS(
        (void)sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = d_logits.get(),
            .logits_stride_elems = k_case_vocab,
            .pos = 4,
            .rows = 8,
            .tokens = short_toks,
            .sampling = greedy_sp,
            .rng = head::SamplerRng{1ULL, 0ULL},
            .stream = ctx.stream.get(),
        }),
        std::runtime_error);

    std::vector<float> nan_logits = h_logits;
    nan_logits[sz(3, k_case_vocab) + 17] = std::numeric_limits<float>::quiet_NaN();
    d_logits.upload(nan_logits);
    const std::array<int32_t, 4> t4{1, peaks[0], peaks[1], peaks[2]};
    SEPPIA_TEST_THROWS(
        (void)sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = d_logits.get(),
            .logits_stride_elems = k_case_vocab,
            .pos = 4,
            .rows = 4,
            .tokens = t4,
            .sampling = greedy_sp,
            .rng = head::SamplerRng{1ULL, 0ULL},
            .stream = ctx.stream.get(),
        }),
        std::runtime_error);
    (void)rng;
    ctx.sync();
    std::printf("PASS slot_sampler_verify_solo_full_matrix\n");
    return true;
}

bool test_rejection_sampling_invariance(const GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_v = 64;
    const int k_trials = fast ? 1024 : 20000;
    const head::SamplingParams sp{
        .temperature = 0.85f, .top_k = 32, .top_p = 0.92f, .softcap = 0.0f, .min_p = 0.02f};
    std::vector<float> tgt_logits(2 * k_v);
    for (int i = 0; i < k_v; ++i) {
        const double base = (i < 16) ? (2.5 - 0.14 * i) : (-1.0 - 0.08 * (i - 16));
        tgt_logits[sz(i)] = static_cast<float>(base + rng.normal() * 0.25);
        tgt_logits[sz(k_v + i)] = static_cast<float>(rng.normal());
    }
    const auto target_p = probs_oracle(tgt_logits.data(), k_v, sp);

    std::vector<float> q_uniform(k_v, 0.0f), q_shifted(k_v, 0.0f), q_peaked_wrong(k_v, -4.0f);
    for (int i = 0; i < k_v; ++i) q_shifted[sz((i + 5) % k_v)] = tgt_logits[sz(i)];
    q_peaked_wrong[k_v - 1] = 4.0f;
    q_peaked_wrong[k_v - 2] = 3.0f;
    q_peaked_wrong[0] = 0.5f;

    HeadWs hws(8);
    VerifyWs vws(8, k_v);
    DeviceArray<float> dtgt(tgt_logits);
    const head::SamplingParams q_sp{
        .temperature = sp.temperature, .top_k = 0, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.0f};
    bool ok = true;
    uint64_t seed = 0x5E991A77ULL;
    for (const auto& [label, q_logits] : std::array<std::pair<const char*, std::vector<float>>, 3>{
             {{"uniform", q_uniform}, {"shifted", q_shifted}, {"peaked_wrong", q_peaked_wrong}}}) {
        const auto q_probs = probs_oracle(q_logits.data(), k_v, q_sp);
        std::vector<int32_t> draft_toks(k_trials);
        for (int t = 0; t < k_trials; ++t) draft_toks[sz(t)] = draw_categorical(rng, q_probs);

        DeviceArray<float> ddlog(q_logits);
        DeviceArray<int32_t> ddrafts(draft_toks);
        DeviceArray<head::Acceptance> dout(k_trials);
        dout.poison(0xFF, ctx.stream.get());
        head::SamplerRng sr{seed++, 0};
        for (int t = 0; t < k_trials; ++t) {
            spec::Proposal prop{};
            prop.mode = spec::Mode::distribution;
            prop.tokens_dev = ddrafts.get() + t;
            prop.logits_dev = ddlog.get();
            prop.logits_stride_elems = k_v;
            prop.max_tokens = 1;
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, sp, sr, vws.view(), dout.get() + t,
                                hws.view(), ctx.stream.get());
        }
        ctx.sync();
        const auto res = dout.download();
        std::vector<long> counts(k_v, 0);
        for (int t = 0; t < k_trials; ++t) {
            const int32_t em = (res[sz(t)].accepted == 1) ? draft_toks[sz(t)] : res[sz(t)].next;
            SEPPIA_TEST_CHECK(em >= 0 && em < k_v && target_p[sz(em)] > 0.0);
            ++counts[sz(em)];
        }
        double l1_tv = 0.0, chi2 = 0.0, tail_exp = 0.0, tail_obs = 0.0;
        int active_bins = 0, support_bins = 0;
        for (int i = 0; i < k_v; ++i) {
            const double p = target_p[sz(i)], obs = static_cast<double>(counts[sz(i)]);
            l1_tv += 0.5 * std::fabs(obs / k_trials - p);
            if (p <= 0.0) continue;
            ++support_bins;
            const double exp_c = p * k_trials;
            if (exp_c >= 5.0) { chi2 += (obs - exp_c) * (obs - exp_c) / exp_c; ++active_bins; }
            else { tail_exp += exp_c; tail_obs += obs; }
        }
        if (tail_exp >= 5.0) { chi2 += (tail_obs - tail_exp) * (tail_obs - tail_exp) / tail_exp; ++active_bins; }
        const int df = std::max(1, active_bins - 1);
        const double chi2_lim = df + 4.0 * std::sqrt(2.0 * df);
        const double tv_lim = 0.5 * std::sqrt(static_cast<double>(support_bins) / k_trials) +
                              2.0 / std::sqrt(static_cast<double>(k_trials));
        const bool pass = (chi2 <= chi2_lim && l1_tv <= tv_lim);
        std::printf("%s rejection_sampling[%s] (N=%d V=%d supp=%d): TV=%.4f<=%.4f chi2=%.1f<=%.1f (df=%d)\n",
                    pass ? "PASS" : "FAIL", label, k_trials, k_v, support_bins, l1_tv, tv_lim, chi2, chi2_lim, df);
        ok &= pass;
    }
    return ok;
}

bool test_verify_accept_oob_draft_rejected(const GpuContext& ctx) {
    constexpr int k_v = 18, k_stride = 24, k_m = 4, k_sp_stride = head::k_max_sparse_topk;
    HeadWs hws(8);
    VerifyWs vws(8, k_v);
    std::vector<float> tgt(sz(k_m, k_stride), -INFINITY);
    tgt[0 * k_stride + 10] = 20.0f;
    tgt[1 * k_stride + 0] = 20.0f;
    tgt[1 * k_stride + 1] = 20.0f;
    tgt[2 * k_stride + 5] = 20.0f;
    tgt[3 * k_stride + 7] = 20.0f;
    std::vector<float> dlog(sz(k_m - 1, k_stride), -INFINITY);
    std::vector<int32_t> s_ids(sz(k_m - 1, k_sp_stride), -1);
    std::vector<float> s_probs(sz(k_m - 1, k_sp_stride), 0.0f);
    for (int r = 0; r < k_m - 1; ++r) {
        for (int c : {2, 10, k_v, k_v + 1}) dlog[sz(r, k_stride) + sz(c)] = 0.0f;
        s_ids[sz(r, k_sp_stride) + 0] = 10;
        s_probs[sz(r, k_sp_stride) + 0] = 0.5f;
        s_ids[sz(r, k_sp_stride) + 1] = k_v + 1;
        s_probs[sz(r, k_sp_stride) + 1] = 0.5f;
    }
    DeviceArray<float> dtgt(tgt), ddlog(dlog), ds_probs(s_probs);
    DeviceArray<int32_t> ds_ids(s_ids);
    bool ok = true;
    const head::SamplingParams sp{1.0f, 0, 1.0f, 0.0f};
    for (int32_t bad : {k_v, k_v + 1, -1}) {
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{bad, 10, 5});
        DeviceArray<head::Acceptance> dout(1);
        for (int mode_idx = 0; mode_idx < 3; ++mode_idx) {
            spec::Proposal prop{};
            prop.tokens_dev = ddrafts.get();
            prop.max_tokens = k_m - 1;
            if (mode_idx == 0) {
                prop.mode = spec::Mode::distribution;
                prop.logits_dev = ddlog.get();
                prop.logits_stride_elems = k_stride;
            } else if (mode_idx == 1) {
                prop.mode = spec::Mode::greedy_only;
            } else {
                prop.mode = spec::Mode::distribution;
                prop.sparse_ids_dev = ds_ids.get();
                prop.sparse_probs_dev = ds_probs.get();
                prop.sparse_stride_elems = k_sp_stride;
                prop.sparse_k_elems = 2;
            }
            head::SamplerRng sr{1337, static_cast<uint64_t>(mode_idx * 10 + (bad + 2))};
            head::verify_accept(dtgt.get(), k_m, k_v, k_stride, prop, sp, sr, vws.view(),
                                dout.get(), hws.view(), ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            ok &= (res.accepted == 0 && res.next == 10);
        }
    }
    std::printf("%s verify_accept rejects OOB draft tokens (dist/greedy/sparse)\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_sample_slots_and_verify_coupled(GpuContext& ctx) {
    constexpr int k_v = 64;
    constexpr int k_slots = 4;
    HeadWs hws(16);

    std::vector<float> h_logits(sz(k_slots, k_v), 0.0f);
    h_logits[0 * k_v + 11] = 10.0f;
    h_logits[1 * k_v + 22] = std::numeric_limits<float>::quiet_NaN();
    h_logits[2 * k_v + 33] = 10.0f;
    h_logits[3 * k_v + 44] = 10.0f;

    std::vector<kernels::SlotInput> h_slots(k_slots);
    std::vector<head::SlotSampling> h_samp(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[sz(b)].slot_id = b;
        h_slots[sz(b)].seq_tokens = 16;
        h_slots[sz(b)].offset_rows = b;
        h_slots[sz(b)].draft_tokens = 0;
        h_samp[sz(b)].params.temperature = 0.0f;
        h_samp[sz(b)].params.top_p = 1.0f;
        h_samp[sz(b)].rng_seed = 42;
        h_samp[sz(b)].rng_counter = static_cast<uint64_t>(b);
        h_samp[sz(b)].has_bitmask = true;
    }

    const int bm_stride = head::bitmask_stride_words(k_v);
    std::vector<uint32_t> h_bm(sz(k_slots, bm_stride), 0xFFFFFFFFu);
    h_bm[2 * bm_stride + 0] = 0u;
    h_bm[2 * bm_stride + 1] = 0u;

    DeviceArray<float> d_logits(h_logits);
    DeviceArray<kernels::SlotInput> d_slots(h_slots);
    DeviceArray<head::SlotSampling> d_samp(h_samp);
    DeviceArray<uint32_t> d_bm(h_bm);
    DeviceArray<int32_t> d_tok(k_slots), d_acc(k_slots);
    DeviceArray<kernels::SlotError> d_err(k_slots);

    head::sample_slots(d_logits.get(), k_slots, k_v, k_v, d_slots.get(), d_samp.get(), d_bm.get(),
                       bm_stride, d_tok.get(), d_acc.get(), d_err.get(), hws.view(),
                       ctx.stream.get());
    ctx.sync();

    const auto got_tok = d_tok.download();
    const auto got_err = d_err.download();
    bool ok = true;
    ok &= (got_tok[0] == 11 && got_err[0] == kernels::SlotError::none);
    ok &= (got_err[1] == kernels::SlotError::invalid_logits);
    ok &= (got_err[2] == kernels::SlotError::invalid_logits);
    ok &= (got_tok[3] == 44 && got_err[3] == kernels::SlotError::none);

    constexpr int k_rows = 7;
    std::vector<float> v_logits(sz(k_rows, k_v), 0.0f);
    v_logits[0 * k_v + 5] = 12.0f;
    v_logits[1 * k_v + 6] = 12.0f;
    v_logits[2 * k_v + 7] = 12.0f;
    v_logits[3 * k_v + 8] = 12.0f;
    v_logits[4 * k_v + 9] = 12.0f;
    v_logits[5 * k_v + 10] = 12.0f;
    v_logits[6 * k_v + 12] = 12.0f;

    std::vector<kernels::SlotInput> v_slots(2);
    v_slots[0].slot_id = 0;
    v_slots[0].seq_tokens = 32;
    v_slots[0].offset_rows = 0;
    v_slots[0].draft_tokens = 2;
    v_slots[1].slot_id = 1;
    v_slots[1].seq_tokens = 40;
    v_slots[1].offset_rows = 3;
    v_slots[1].draft_tokens = 3;

    std::vector<head::SlotSampling> v_samp(2);
    v_samp[0].params.temperature = 0.0f;
    v_samp[0].params.top_p = 1.0f;
    v_samp[1].params.temperature = 0.0f;
    v_samp[1].params.top_p = 1.0f;

    const std::vector<int32_t> h_draft = {5, 6, 8, 99, 10};
    DeviceArray<float> d_vlogits(v_logits);
    DeviceArray<kernels::SlotInput> d_vslots(v_slots);
    DeviceArray<head::SlotSampling> d_vsamp(v_samp);
    DeviceArray<int32_t> d_vdraft(h_draft), d_vtok(k_rows), d_vacc(2);
    DeviceArray<kernels::SlotError> d_verr(2);

    head::verify_coupled(d_vlogits.get(), 2, k_rows, k_v, k_v, d_vslots.get(), d_vsamp.get(),
                         d_vdraft.get(), nullptr, 0, d_vtok.get(), d_vacc.get(), d_verr.get(),
                         hws.view(), ctx.stream.get());
    ctx.sync();

    const auto vtok = d_vtok.download();
    const auto vacc = d_vacc.download();
    const auto verr = d_verr.download();
    ok &= (verr[0] == kernels::SlotError::none && vacc[0] == 3 && vtok[0] == 5 && vtok[1] == 6 &&
           vtok[2] == 7);
    ok &= (verr[1] == kernels::SlotError::none && vacc[1] == 2 && vtok[3] == 8 && vtok[4] == 9);
    std::printf("%s sample_slots (NaN/bitmask isolation) + verify_coupled\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_verify_coupled_argmax_and_topk_slots(GpuContext& ctx) {
    constexpr int k_v = 64;
    constexpr int k_top_k = 4;
    constexpr float k_softcap = 30.0f;
    HeadWs hws(16);

    bool ok = true;
    {
        constexpr int k_slots = 4;
        constexpr int k_rows = 9;
        std::vector<kernels::SlotInput> h_slots(k_slots);
        h_slots[0].slot_id = 0;
        h_slots[0].offset_rows = 0;
        h_slots[0].draft_tokens = 2;
        h_slots[1].slot_id = 1;
        h_slots[1].offset_rows = 3;
        h_slots[1].draft_tokens = 2;
        h_slots[2].slot_id = -1;
        h_slots[2].offset_rows = 6;
        h_slots[2].draft_tokens = 0;
        h_slots[3].slot_id = 3;
        h_slots[3].offset_rows = 7;
        h_slots[3].draft_tokens = 1;

        std::vector<head::SlotSampling> h_samp(k_slots);
        h_samp[3].forced_token_id = 41;

        const std::vector<int32_t> h_argmax = {5, 6, 7, 8, 9, 10, 0, 12, 13};
        const std::vector<int32_t> h_draft = {5, 6, 8, 99, 41};

        DeviceArray<int32_t> d_argmax(h_argmax), d_draft(h_draft), d_tok(k_rows), d_acc(k_slots);
        DeviceArray<kernels::SlotInput> d_slots(h_slots);
        DeviceArray<head::SlotSampling> d_samp(h_samp);
        DeviceArray<kernels::SlotError> d_err(k_slots);

        head::verify_coupled_argmax_slots(d_argmax.get(), k_slots, k_v, d_slots.get(), d_samp.get(),
                                          d_draft.get(), d_tok.get(), d_acc.get(), d_err.get(),
                                          ctx.stream.get());
        ctx.sync();

        const auto tok = d_tok.download();
        const auto acc = d_acc.download();
        const auto err = d_err.download();
        ok &= (err[0] == kernels::SlotError::none && acc[0] == 3 && tok[0] == 5 && tok[1] == 6 &&
               tok[2] == 7);
        ok &= (err[1] == kernels::SlotError::none && acc[1] == 2 && tok[3] == 8 && tok[4] == 9);
        ok &= (err[2] == kernels::SlotError::none && acc[2] == 0);
        ok &= (err[3] == kernels::SlotError::none && acc[3] == 2 && tok[7] == 41 && tok[8] == 13);

        std::vector<int32_t> bad_argmax = h_argmax;
        bad_argmax[3] = k_v + 5;
        DeviceArray<int32_t> d_bad_argmax(bad_argmax);
        head::verify_coupled_argmax_slots(d_bad_argmax.get(), k_slots, k_v, d_slots.get(),
                                          d_samp.get(), d_draft.get(), d_tok.get(), d_acc.get(),
                                          d_err.get(), ctx.stream.get());
        ctx.sync();
        const auto bad_err = d_err.download();
        const auto bad_acc = d_acc.download();
        ok &= (bad_err[0] == kernels::SlotError::none && bad_acc[0] == 3);
        ok &= (bad_err[1] == kernels::SlotError::invalid_logits && bad_acc[1] == 0);
        ok &= (bad_err[3] == kernels::SlotError::none && bad_acc[3] == 2);
    }

    {
        constexpr int k_slots = 3;
        constexpr int k_rows = 5;
        const std::array<std::array<int32_t, k_top_k>, k_rows> ids_ref = {{
            {10, 20, 30, 40},
            {11, 21, 31, 41},
            {12, 22, 32, 42},
            {13, 23, 33, 43},
            {14, 24, 34, 44},
        }};
        const std::array<std::array<float, k_top_k>, k_rows> raw_vals = {{
            {120.0f, 60.0f, 30.0f, 15.0f},
            {90.0f, 45.0f, 20.0f, 10.0f},
            {48.0f, 42.0f, 36.0f, 12.0f},
            {44.0f, 40.0f, 25.0f, 5.0f},
            {60.0f, 30.0f, 10.0f, 0.0f},
        }};

        std::vector<int32_t> h_topk_ids(sz(k_rows, k_top_k));
        std::vector<float> h_topk_vals(sz(k_rows, k_top_k));
        std::vector<float> h_dense_softcapped(sz(k_rows, k_v), -1e9f);
        for (int r = 0; r < k_rows; ++r) {
            for (int k = 0; k < k_top_k; ++k) {
                const int32_t id = ids_ref[sz(r)][sz(k)];
                const float raw = raw_vals[sz(r)][sz(k)];
                h_topk_ids[sz(r, k_top_k) + sz(k)] = id;
                h_topk_vals[sz(r, k_top_k) + sz(k)] = raw;
                h_dense_softcapped[sz(r, k_v) + sz(id)] =
                    std::tanh(raw / k_softcap) * k_softcap;
            }
        }

        std::vector<kernels::SlotInput> h_slots(k_slots);
        h_slots[0].slot_id = 0;
        h_slots[0].offset_rows = 0;
        h_slots[0].draft_tokens = 1;
        h_slots[1].slot_id = 1;
        h_slots[1].offset_rows = 2;
        h_slots[1].draft_tokens = 1;
        h_slots[2].slot_id = 2;
        h_slots[2].offset_rows = 4;
        h_slots[2].draft_tokens = 0;

        std::vector<head::SlotSampling> h_samp_topk(k_slots);
        h_samp_topk[0].params = {.temperature = 0.0f, .top_k = 1, .top_p = 1.0f, .softcap = k_softcap};
        h_samp_topk[1].params = {
            .temperature = 0.85f, .top_k = k_top_k, .top_p = 0.9f, .softcap = k_softcap, .min_p = 0.02f};
        h_samp_topk[1].rng_seed = 202607;
        h_samp_topk[1].rng_counter = 11;
        h_samp_topk[2].params = {
            .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = k_softcap, .min_p = 0.0f};
        h_samp_topk[2].rng_seed = 202607;
        h_samp_topk[2].rng_counter = 29;

        std::vector<head::SlotSampling> h_samp_dense = h_samp_topk;
        for (auto& ss : h_samp_dense) ss.params.softcap = 0.0f;

        const std::vector<int32_t> h_draft = {10, 12};

        DeviceArray<int32_t> d_ids(h_topk_ids), d_draft(h_draft);
        DeviceArray<float> d_vals(h_topk_vals), d_dense(h_dense_softcapped);
        DeviceArray<kernels::SlotInput> d_slots(h_slots);
        DeviceArray<head::SlotSampling> d_samp_topk(h_samp_topk), d_samp_dense(h_samp_dense);
        DeviceArray<int32_t> d_tok_topk(k_rows), d_acc_topk(k_slots);
        DeviceArray<int32_t> d_tok_dense(k_rows), d_acc_dense(k_slots);
        DeviceArray<kernels::SlotError> d_err_topk(k_slots), d_err_dense(k_slots);

        head::verify_coupled_topk_slots(d_ids.get(), d_vals.get(), k_top_k, k_slots, k_v,
                                        d_slots.get(), d_samp_topk.get(), d_draft.get(),
                                        d_tok_topk.get(), d_acc_topk.get(), d_err_topk.get(),
                                        ctx.stream.get());
        head::verify_coupled(d_dense.get(), k_slots, k_rows, k_v, k_v, d_slots.get(),
                             d_samp_dense.get(), d_draft.get(), nullptr, 0, d_tok_dense.get(),
                             d_acc_dense.get(), d_err_dense.get(), hws.view(), ctx.stream.get());
        ctx.sync();

        const auto tok_topk = d_tok_topk.download();
        const auto acc_topk = d_acc_topk.download();
        const auto err_topk = d_err_topk.download();
        const auto tok_dense = d_tok_dense.download();
        const auto acc_dense = d_acc_dense.download();
        const auto err_dense = d_err_dense.download();
        for (int b = 0; b < k_slots; ++b) {
            ok &= (err_topk[sz(b)] == kernels::SlotError::none && err_dense[sz(b)] == kernels::SlotError::none);
            ok &= (acc_topk[sz(b)] == acc_dense[sz(b)]);
            for (int j = 0; j < acc_topk[sz(b)]; ++j) {
                const int row = h_slots[sz(b)].offset_rows + j;
                ok &= (tok_topk[sz(row)] == tok_dense[sz(row)]);
            }
        }
        ok &= (acc_topk[0] == 2 && tok_topk[0] == 10 && tok_topk[1] == 11);

        std::vector<float> nan_vals = h_topk_vals;
        nan_vals[sz(2, k_top_k)] = std::numeric_limits<float>::quiet_NaN();
        DeviceArray<float> d_nan_vals(nan_vals);
        head::verify_coupled_topk_slots(d_ids.get(), d_nan_vals.get(), k_top_k, k_slots, k_v,
                                        d_slots.get(), d_samp_topk.get(), d_draft.get(),
                                        d_tok_topk.get(), d_acc_topk.get(), d_err_topk.get(),
                                        ctx.stream.get());
        ctx.sync();
        const auto nan_err = d_err_topk.download();
        const auto nan_acc = d_acc_topk.download();
        ok &= (nan_err[0] == kernels::SlotError::none && nan_acc[0] == 2);
        ok &= (nan_err[1] == kernels::SlotError::invalid_logits && nan_acc[1] == 0);
        ok &= (nan_err[2] == kernels::SlotError::none && nan_acc[2] == 1);
    }

    std::printf("%s verify_coupled_argmax_slots + verify_coupled_topk_slots (softcap=30 parity)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_verify_coupled_slots_tree(GpuContext& ctx) {
    bool ok = true;
    constexpr int k_slots = 4;
    constexpr int k_nodes = 8;
    constexpr int k_rows = k_slots * k_nodes;
    constexpr int k_top_k = 8;
    constexpr int k_v = 128;

    std::vector<kernels::SlotInput> h_slots(k_slots);
    std::vector<kernels::TreeSpec> h_trees(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[sz(b)] = kernels::SlotInput{
            .slot_id = b, .token_id = 1, .seq_tokens = 10, .draft_tokens = k_nodes - 1,
            .offset_rows = b * k_nodes};
        kernels::TreeSpec ts{};
        ts.num_nodes = k_nodes;
        const std::array<int8_t, 8> par = {-1, 0, 1, 2, 0, 4, 5, 4};
        for (int i = 0; i < k_nodes; ++i) {
            ts.parent[i] = par[sz(i)];
            ts.depth[i] = (i == 0) ? 0 : static_cast<int8_t>(ts.depth[ts.parent[i]] + 1);
            if (i > 0) ts.child_mask[ts.parent[i]] |= (uint64_t{1} << i);
            ts.tokens[i] = 20 + b * 10 + i;
        }
        h_trees[sz(b)] = ts;
    }

    std::vector<int32_t> h_argmax(k_rows, 99);
    h_argmax[0 * k_nodes + 0] = h_trees[0].tokens[4];
    h_argmax[0 * k_nodes + 4] = h_trees[0].tokens[7];
    h_argmax[0 * k_nodes + 7] = 111;
    h_argmax[1 * k_nodes + 0] = h_trees[1].tokens[1];
    h_argmax[1 * k_nodes + 1] = h_trees[1].tokens[2];
    h_argmax[1 * k_nodes + 2] = h_trees[1].tokens[3];
    h_argmax[1 * k_nodes + 3] = 112;
    h_argmax[2 * k_nodes + 0] = 113;
    h_argmax[3 * k_nodes + 0] = h_trees[3].tokens[4];
    h_argmax[3 * k_nodes + 4] = h_trees[3].tokens[5];
    h_argmax[3 * k_nodes + 5] = h_trees[3].tokens[6];
    h_argmax[3 * k_nodes + 6] = 114;

    std::vector<head::SlotSampling> h_samp_g(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_samp_g[sz(b)].params.temperature = 0.0f;
        h_samp_g[sz(b)].params.top_k = 1;
    }

    DeviceArray<kernels::SlotInput> d_slots(h_slots);
    DeviceArray<kernels::TreeSpec> d_trees(h_trees);
    DeviceArray<head::SlotSampling> d_samp_g(h_samp_g);
    DeviceArray<int32_t> d_argmax(h_argmax), d_tok(k_rows), d_acc(k_slots);
    DeviceArray<kernels::SlotError> d_err(k_slots);
    DeviceArray<kernels::SlotTreeCommit> d_commits(k_slots);

    head::verify_coupled_argmax_slots(d_argmax.get(), k_slots, k_v, d_slots.get(), d_samp_g.get(),
                                      nullptr, d_tok.get(), d_acc.get(), d_err.get(),
                                      ctx.stream.get(), d_trees.get(), d_commits.get());
    ctx.sync();
    const auto tok_g = d_tok.download();
    const auto acc_g = d_acc.download();
    const auto com_g = d_commits.download();
    ok &= (acc_g[0] == 3 && com_g[0].count == 3 && com_g[0].path[0] == 0 && com_g[0].path[1] == 4 &&
           com_g[0].path[2] == 7 && tok_g[0] == h_trees[0].tokens[4] &&
           tok_g[1] == h_trees[0].tokens[7] && tok_g[2] == 111);
    ok &= (acc_g[1] == 4 && com_g[1].count == 4 && com_g[1].path[3] == 3 &&
           tok_g[k_nodes + 3] == 112);
    ok &= (acc_g[2] == 1 && com_g[2].count == 1 && com_g[2].path[0] == 0 &&
           tok_g[2 * k_nodes] == 113);
    ok &= (acc_g[3] == 4 && com_g[3].path[1] == 4 && com_g[3].path[2] == 5 &&
           com_g[3].path[3] == 6 && tok_g[3 * k_nodes + 3] == 114);

    HeadWs hws(k_rows);
    std::vector<int32_t> h_ids(k_rows * k_top_k, 0);
    std::vector<float> h_vals(k_rows * k_top_k, -100.0f);
    std::vector<float> h_dense(k_rows * k_v, -100.0f);
    for (int r = 0; r < k_rows; ++r) {
        const int b = r / k_nodes;
        for (int k = 0; k < k_top_k; ++k) {
            const int32_t id = (k == 0) ? h_trees[sz(b)].tokens[4]
                             : (k == 1) ? h_trees[sz(b)].tokens[1]
                             : (k == 2) ? h_trees[sz(b)].tokens[5]
                             : (k == 3) ? h_trees[sz(b)].tokens[7]
                                        : (5 + k);
            const float val = 2.0f - 0.15f * static_cast<float>(k) + 0.03f * static_cast<float>(r & 7);
            h_ids[sz(r * k_top_k + k)] = id;
            h_vals[sz(r * k_top_k + k)] = val;
            h_dense[sz(r * k_v + id)] = val;
        }
    }
    std::vector<head::SlotSampling> h_samp_s(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_samp_s[sz(b)].params.temperature = 0.85f;
        h_samp_s[sz(b)].params.top_k = k_top_k;
        h_samp_s[sz(b)].params.top_p = 0.95f;
        h_samp_s[sz(b)].rng_seed = 0x12345678ULL + static_cast<uint64_t>(b);
        h_samp_s[sz(b)].rng_counter = 77ULL;
        h_samp_s[sz(b)].has_gumbel_coupling = true;
    }
    DeviceArray<int32_t> d_ids(h_ids), d_tok_k(k_rows), d_acc_k(k_slots);
    DeviceArray<float> d_vals(h_vals), d_dense(h_dense);
    DeviceArray<head::SlotSampling> d_samp_s(h_samp_s);
    DeviceArray<kernels::SlotError> d_err_k(k_slots);
    DeviceArray<kernels::SlotTreeCommit> d_com_k(k_slots), d_com_d(k_slots);

    head::verify_coupled_topk_slots(d_ids.get(), d_vals.get(), k_top_k, k_slots, k_v, d_slots.get(),
                                    d_samp_s.get(), nullptr, d_tok_k.get(), d_acc_k.get(),
                                    d_err_k.get(), ctx.stream.get(), d_trees.get(), d_com_k.get());
    head::verify_coupled(d_dense.get(), k_slots, k_rows, k_v, k_v, d_slots.get(), d_samp_s.get(),
                         nullptr, nullptr, 0, d_tok.get(), d_acc.get(), d_err.get(), hws.view(),
                         ctx.stream.get(), d_trees.get(), d_com_d.get());
    ctx.sync();

    const auto tk = d_tok_k.download();
    const auto ak = d_acc_k.download();
    const auto ck = d_com_k.download();
    const auto td = d_tok.download();
    const auto ad = d_acc.download();
    const auto cd = d_com_d.download();
    for (int b = 0; b < k_slots; ++b) {
        ok &= (ak[sz(b)] == ad[sz(b)] && ak[sz(b)] >= 1 && ck[sz(b)].count == ak[sz(b)] &&
               cd[sz(b)].count == ad[sz(b)]);
        for (int j = 0; j < ak[sz(b)]; ++j) {
            ok &= (ck[sz(b)].path[j] == cd[sz(b)].path[j]);
            ok &= (tk[sz(b * k_nodes + j)] == td[sz(b * k_nodes + j)]);
        }
    }
    std::printf("%s verify_coupled_slots_tree (greedy + stochastic topk==dense parity)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_sample_slots_fast_65k_graph(const GpuContext& ctx, bool fast) {
    constexpr int k_slots = 4;
    constexpr int k_v = 65536;
    std::vector<float> h_logits(static_cast<std::size_t>(k_slots) * k_v, -5.0f);
    h_logits[0 * k_v + 54321] = 7.5f;
    h_logits[1 * k_v + 12345] = 4.0f;
    h_logits[1 * k_v + 12346] = 3.9f;
    h_logits[2 * k_v + 9999] = std::numeric_limits<float>::quiet_NaN();
    h_logits[3 * k_v + 60000] = 9.0f;

    std::vector<kernels::SlotInput> h_slots(k_slots);
    std::vector<head::SlotSampling> h_samp(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[sz(b)].slot_id = b;
        h_slots[sz(b)].offset_rows = b;
        h_samp[sz(b)].rng_seed = 0x1234ULL + static_cast<uint64_t>(b);
        h_samp[sz(b)].rng_counter = 17ULL;
    }
    h_samp[0].params = {0.0f, 0, 1.0f, 0.0f};
    h_samp[1].params = {0.8f, 0, 1.0f, 0.0f};
    h_samp[2].params = {0.0f, 0, 1.0f, 0.0f};
    h_samp[3].params = {0.7f, 0, 0.5f, 0.0f};

    DeviceArray<float> d_logits(h_logits);
    DeviceArray<kernels::SlotInput> d_slots(h_slots);
    DeviceArray<head::SlotSampling> d_samp(h_samp);
    DeviceArray<int32_t> d_tok(k_slots);
    DeviceArray<int32_t> d_acc(k_slots);
    DeviceArray<kernels::SlotError> d_err(k_slots);
    HeadWs hws(k_slots);
    CUDA_CHECK(cudaMemsetAsync(hws.counters.get(), 0, hws.counters.bytes(), ctx.stream.get()));

    cuda::Graph graph;
    graph.capture(ctx.stream.get(), [&] {
        head::sample_slots(d_logits.get(), k_slots, k_v, k_v, d_slots.get(), d_samp.get(), nullptr,
                           0, d_tok.get(), d_acc.get(), d_err.get(), hws.view(), ctx.stream.get());
    });
    graph.instantiate(ctx.stream.get());

    bool ok = true;
    int32_t ref_tok1 = -1;
    const int reps = fast ? 1 : 3;
    for (int r = 0; r < reps; ++r) {
        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto tok = d_tok.download();
        const auto acc = d_acc.download();
        const auto err = d_err.download();
        ok &= (tok[0] == 54321 && acc[0] == 1 && err[0] == kernels::SlotError::none);
        ok &= (acc[1] == 1 && err[1] == kernels::SlotError::none && tok[1] >= 0 && tok[1] < k_v);
        if (r == 0) ref_tok1 = tok[1];
        else ok &= (tok[1] == ref_tok1);
        ok &= (tok[2] == -1 && acc[2] == 0 && err[2] == kernels::SlotError::invalid_logits);
        ok &= (tok[3] == 60000 && acc[3] == 1 && err[3] == kernels::SlotError::none);
    }
    std::printf("%s sample_slots_fast_65k_graph\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_v26_all_zero_bitmask_and_padded_vocab_poison(const GpuContext& ctx) {
    bool ok = true;
    HeadWs hws(8);

    for (int v : {63, 4097, 151936}) {
        const int stride = ((v + 127) / 128) * 128;
        std::vector<float> h_logits(static_cast<std::size_t>(stride), -1.0f);
        h_logits[static_cast<std::size_t>(v - 1)] = 4.5f;
        for (int p = v; p < stride; ++p) h_logits[static_cast<std::size_t>(p)] = 50.0f;

        DeviceArray<float> d_logits(h_logits);
        DeviceArray<int32_t> d_out(1);
        head::argmax(d_logits.get(), 1, v, stride, d_out.get(), hws.view(), ctx.stream.get());
        ctx.sync();
        const int32_t arg = d_out.download()[0];
        ok &= (arg == v - 1);

        head::SamplerRng rng{42u, 0u};
        head::sample(d_logits.get(), 1, v, stride, {0.7f, v + 50, 1e-6f, 0.0f}, rng, d_out.get(),
                     hws.view(), ctx.stream.get());
        ctx.sync();
        const int32_t smp = d_out.download()[0];
        ok &= (smp >= 0 && smp < v);
    }

    {
        constexpr int k_v = 256;
        constexpr int k_words = (k_v + 31) / 32;
        std::vector<float> h_logits(k_v, 1.0f);
        h_logits[17] = 10.0f;
        std::vector<uint32_t> zero_mask(k_words, 0u);

        DeviceArray<float> d_logits(h_logits);
        DeviceArray<uint32_t> d_mask(zero_mask);
        DeviceArray<int32_t> d_out(1);
        head::apply_bitmask(d_logits.get(), d_mask.get(), 1, k_v, k_v, k_words, ctx.stream.get());
        head::SamplerRng rng{99u, 0u};
        head::sample(d_logits.get(), 1, k_v, k_v, {0.8f, 0, 1.0f, 0.0f}, rng, d_out.get(),
                     hws.view(), ctx.stream.get());
        ctx.sync();
        const int32_t got = d_out.download()[0];
        ok &= (got == -1);
    }
    std::printf("%s v26_all_zero_bitmask_and_padded_vocab_poison\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_verify_accept_64_rows_and_tree(GpuContext& ctx) {
    bool ok = true;
    constexpr int k_v = 256;
    constexpr int k_top_k = 8;

    {
        HeadWs hws(64);
        VerifyWs vws(64, k_v);
        for (int m : {16, 32, 64}) {
            std::vector<float> h_logits(sz(m, k_v), -10.0f);
            std::vector<int32_t> h_argmax(sz(m), 0);
            std::vector<int32_t> h_topk_ids(sz(m, k_top_k), 0);
            std::vector<float> h_topk_vals(sz(m, k_top_k), -10.0f);
            std::vector<int32_t> h_draft(sz(m - 1), 0);
            for (int r = 0; r < m; ++r) {
                const int32_t tok = 10 + (r % 200);
                h_logits[sz(r, k_v) + sz(tok)] = 8.0f;
                h_argmax[sz(r)] = tok;
                for (int k = 0; k < k_top_k; ++k) {
                    h_topk_ids[sz(r, k_top_k) + sz(k)] = (tok + k) % k_v;
                    h_topk_vals[sz(r, k_top_k) + sz(k)] = (k == 0) ? 8.0f : -10.0f;
                }
                if (r < m - 1) h_draft[sz(r)] = tok;
            }
            const int32_t mismatch_row = m - 2;
            h_draft[sz(mismatch_row)] = 250;

            DeviceArray<float> d_logits(h_logits), d_topk_vals(h_topk_vals);
            DeviceArray<int32_t> d_argmax(h_argmax), d_topk_ids(h_topk_ids), d_draft(h_draft);
            DeviceArray<int32_t> d_cnt(std::vector<int32_t>{m - 1});
            DeviceArray<head::Acceptance> d_out_g(1), d_out_s(1), d_out_ag(1), d_out_tk(1);

            spec::Proposal prop{};
            prop.mode = spec::Mode::greedy_only;
            prop.tokens_dev = d_draft.get();
            prop.count_dev = d_cnt.get();
            prop.max_tokens = m - 1;

            head::SamplerRng sr1{701, 0}, sr2{701, 0}, sr3{701, 0};
            head::verify_accept(d_logits.get(), m, k_v, k_v, prop, {0.0f, 0, 1.0f, 0.0f}, sr1,
                                vws.view(), d_out_g.get(), hws.view(), ctx.stream.get());
            head::verify_accept(d_logits.get(), m, k_v, k_v, prop, {0.85f, k_top_k, 0.95f, 0.0f},
                                sr2, vws.view(), d_out_s.get(), hws.view(), ctx.stream.get());
            head::verify_accept_greedy(d_argmax.get(), m, prop, d_out_ag.get(), ctx.stream.get());
            head::verify_accept_topk(d_topk_ids.get(), d_topk_vals.get(), m, k_top_k, prop,
                                     {0.85f, k_top_k, 0.95f, 0.0f}, sr3, d_out_tk.get(),
                                     ctx.stream.get());
            ctx.sync();

            const auto rg = d_out_g.download()[0];
            const auto rs = d_out_s.download()[0];
            const auto rag = d_out_ag.download()[0];
            const auto rtk = d_out_tk.download()[0];
            ok &= (rg.accepted == mismatch_row && rg.next == h_argmax[sz(mismatch_row)]);
            ok &= (rag.accepted == mismatch_row && rag.next == h_argmax[sz(mismatch_row)]);
            ok &= (rs.accepted >= 0 && rs.accepted <= mismatch_row && rs.next >= 0 && rs.next < k_v);
            ok &= (rtk.accepted >= 0 && rtk.accepted <= mismatch_row && rtk.next >= 0 && rtk.next < k_v);
        }
    }

    {
        constexpr int k_nodes = 64;
        kernels::TreeSpec ts{};
        ts.num_nodes = k_nodes;
        for (int i = 0; i < k_nodes; ++i) {
            ts.parent[i] = -1;
            ts.tokens[i] = 20 + i;
        }
        auto link = [&](int child, int par) {
            ts.parent[child] = static_cast<int8_t>(par);
            ts.depth[child] = static_cast<int8_t>(ts.depth[par] + 1);
            ts.attn_mask[child] = ts.attn_mask[par] | (uint64_t{1} << child);
            ts.child_mask[par] |= (uint64_t{1} << child);
            if (ts.depth[child] > ts.max_depth) ts.max_depth = ts.depth[child];
        };
        ts.depth[0] = 0;
        ts.attn_mask[0] = 1ULL;
        for (int i = 1; i <= 30; ++i) link(i, i - 1);
        link(31, 0);
        link(32, 31);
        for (int i = 33; i <= 46; ++i) link(i, i - 1);
        link(47, 32);
        for (int i = 48; i <= 62; ++i) link(i, i - 1);
        link(63, 47);

        std::vector<int32_t> h_argmax(k_nodes, 199);
        h_argmax[0] = ts.tokens[31];
        h_argmax[31] = ts.tokens[32];
        h_argmax[32] = ts.tokens[47];
        h_argmax[47] = ts.tokens[63];
        h_argmax[63] = 222;

        std::vector<int32_t> h_ids(sz(k_nodes, k_top_k), 0);
        std::vector<float> h_vals(sz(k_nodes, k_top_k), -10.0f);
        for (int r = 0; r < k_nodes; ++r) {
            for (int k = 0; k < k_top_k; ++k) {
                h_ids[sz(r, k_top_k) + sz(k)] = (k == 0) ? h_argmax[sz(r)] : ((5 + k) % k_v);
                h_vals[sz(r, k_top_k) + sz(k)] = (k == 0) ? 12.0f : -10.0f;
            }
        }

        DeviceArray<kernels::TreeSpec> d_ts(std::vector<kernels::TreeSpec>{ts});
        DeviceArray<int32_t> d_argmax(h_argmax), d_ids(h_ids);
        DeviceArray<float> d_vals(h_vals);
        DeviceArray<head::Acceptance> d_acc_g(1), d_acc_t(1);
        DeviceArray<kernels::TreeCommit> d_com_g(1), d_com_t(1);
        DeviceArray<int32_t> d_emit_g(k_nodes), d_emit_t(k_nodes);

        head::verify_accept_tree_greedy(d_argmax.get(), d_ts.get(), d_acc_g.get(), d_com_g.get(),
                                        d_emit_g.get(), ctx.stream.get());
        head::verify_accept_tree_topk(d_ids.get(), d_vals.get(), k_top_k, d_ts.get(),
                                      {0.85f, k_top_k, 0.95f, 0.0f}, 9001ULL, 1ULL, d_acc_t.get(),
                                      d_com_t.get(), d_emit_t.get(), ctx.stream.get());
        ctx.sync();

        const auto ag = d_acc_g.download()[0];
        const auto cg = d_com_g.download()[0];
        const auto eg = d_emit_g.download();
        const auto at = d_acc_t.download()[0];
        const auto ct = d_com_t.download()[0];
        const auto et = d_emit_t.download();

        ok &= (ag.accepted == 4 && ag.next == 222 && cg.count == 5);
        ok &= (cg.path[0] == 0 && cg.path[1] == 31 && cg.path[2] == 32 && cg.path[3] == 47 &&
               cg.path[4] == 63);
        ok &= (eg[0] == ts.tokens[31] && eg[1] == ts.tokens[32] && eg[2] == ts.tokens[47] &&
               eg[3] == ts.tokens[63] && eg[4] == 222);
        ok &= (at.accepted == ag.accepted && at.next == ag.next && ct.count == cg.count);
        for (int j = 0; j < 5; ++j) {
            ok &= (ct.path[j] == cg.path[j] && et[sz(j)] == eg[sz(j)]);
        }

        constexpr int k_slots = 2;
        constexpr int k_rows = k_slots * k_nodes;
        std::vector<kernels::SlotInput> h_slots(k_slots);
        std::vector<kernels::TreeSpec> h_trees(k_slots, ts);
        for (int b = 0; b < k_slots; ++b) {
            h_slots[sz(b)] = kernels::SlotInput{
                .slot_id = b, .token_id = 1, .seq_tokens = 12, .draft_tokens = k_nodes - 1,
                .offset_rows = b * k_nodes};
        }

        std::vector<int32_t> h_b_ids(sz(k_rows, k_top_k), 0);
        std::vector<float> h_b_vals(sz(k_rows, k_top_k), -100.0f);
        std::vector<float> h_b_dense(sz(k_rows, k_v), -100.0f);
        for (int r = 0; r < k_rows; ++r) {
            const int node = r % k_nodes;
            for (int k = 0; k < k_top_k; ++k) {
                const int32_t id = (k == 0) ? h_argmax[sz(node)] : ((3 + k) % k_v);
                const float val = (k == 0) ? 2.2f : (1.5f - 0.15f * static_cast<float>(k));
                h_b_ids[sz(r, k_top_k) + sz(k)] = id;
                h_b_vals[sz(r, k_top_k) + sz(k)] = val;
                h_b_dense[sz(r, k_v) + sz(id)] = val;
            }
        }
        std::vector<head::SlotSampling> h_samp(k_slots);
        for (int b = 0; b < k_slots; ++b) {
            h_samp[sz(b)].params = {0.85f, k_top_k, 0.95f, 0.0f};
            h_samp[sz(b)].rng_seed = 0x55AA00ULL + static_cast<uint64_t>(b);
            h_samp[sz(b)].rng_counter = 19ULL;
            h_samp[sz(b)].has_gumbel_coupling = true;
        }

        HeadWs hws(k_rows);
        DeviceArray<kernels::SlotInput> d_slots(h_slots);
        DeviceArray<kernels::TreeSpec> d_trees(h_trees);
        DeviceArray<head::SlotSampling> d_samp(h_samp);
        DeviceArray<int32_t> d_b_ids(h_b_ids), d_tok_k(k_rows), d_tok_d(k_rows);
        DeviceArray<int32_t> d_acc_k(k_slots), d_acc_d(k_slots);
        DeviceArray<float> d_b_vals(h_b_vals), d_b_dense(h_b_dense);
        DeviceArray<kernels::SlotError> d_err_k(k_slots), d_err_d(k_slots);
        DeviceArray<kernels::SlotTreeCommit> d_com_k(k_slots), d_com_d(k_slots);

        head::verify_coupled_topk_slots(d_b_ids.get(), d_b_vals.get(), k_top_k, k_slots, k_v,
                                        d_slots.get(), d_samp.get(), nullptr, d_tok_k.get(),
                                        d_acc_k.get(), d_err_k.get(), ctx.stream.get(),
                                        d_trees.get(), d_com_k.get());
        head::verify_coupled(d_b_dense.get(), k_slots, k_rows, k_v, k_v, d_slots.get(),
                             d_samp.get(), nullptr, nullptr, 0, d_tok_d.get(), d_acc_d.get(),
                             d_err_d.get(), hws.view(), ctx.stream.get(), d_trees.get(),
                             d_com_d.get());
        ctx.sync();

        const auto tk = d_tok_k.download();
        const auto ak = d_acc_k.download();
        const auto ck = d_com_k.download();
        const auto ek = d_err_k.download();
        const auto td = d_tok_d.download();
        const auto ad = d_acc_d.download();
        const auto cd = d_com_d.download();
        const auto ed = d_err_d.download();
        for (int b = 0; b < k_slots; ++b) {
            ok &= (ek[sz(b)] == kernels::SlotError::none && ed[sz(b)] == kernels::SlotError::none);
            ok &= (ak[sz(b)] == ad[sz(b)] && ak[sz(b)] >= 1 && ck[sz(b)].count == ak[sz(b)] &&
                   cd[sz(b)].count == ad[sz(b)]);
            for (int j = 0; j < ak[sz(b)]; ++j) {
                ok &= (ck[sz(b)].path[j] == cd[sz(b)].path[j]);
                ok &= (tk[sz(b * k_nodes + j)] == td[sz(b * k_nodes + j)]);
            }
        }

        std::vector<float> h_nan_vals = h_b_vals;
        for (int r = 0; r < k_nodes; ++r) {
            for (int k = 0; k < k_top_k; ++k) {
                h_nan_vals[sz(k_nodes + r, k_top_k) + sz(k)] = (k == 0) ? 12.0f : -100.0f;
            }
        }
        h_nan_vals[sz(k_nodes + 63, k_top_k)] = std::numeric_limits<float>::quiet_NaN();
        DeviceArray<float> d_nan_vals(h_nan_vals);
        head::verify_coupled_topk_slots(d_b_ids.get(), d_nan_vals.get(), k_top_k, k_slots, k_v,
                                        d_slots.get(), d_samp.get(), nullptr, d_tok_k.get(),
                                        d_acc_k.get(), d_err_k.get(), ctx.stream.get(),
                                        d_trees.get(), d_com_k.get());
        ctx.sync();
        const auto nan_err = d_err_k.download();
        const auto nan_acc = d_acc_k.download();
        ok &= (nan_err[0] == kernels::SlotError::none);
        ok &= (nan_err[1] == kernels::SlotError::invalid_logits && nan_acc[1] == 0);
    }

    std::printf("%s verify_accept_64_rows_and_tree (N=64 bit-31/32/47/63 + NaN@63)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_wave_r6a_extreme_temp_and_all_neg_inf(GpuContext& ctx, bool fast) {
    bool ok = true;
    const float ninf = -std::numeric_limits<float>::infinity();
    const std::vector<float> tiny_temps =
        fast ? std::vector<float>{1e-9f, std::numeric_limits<float>::denorm_min()}
             : std::vector<float>{1e-9f, 1e-38f, 1e-40f, std::numeric_limits<float>::denorm_min()};

    for (int vocab : (fast ? std::vector<int>{256} : std::vector<int>{256, 65536})) {
        HeadWs hws(2);
        std::vector<float> h_logits(static_cast<std::size_t>(vocab), -2.0f);
        h_logits[17] = 5.0f;
        h_logits[42] = 5.0f;
        h_logits[100] = 4.9999f;
        DeviceArray<float> d_logits(h_logits);
        DeviceArray<int32_t> d_out(1);
        DeviceArray<float> d_probs(static_cast<std::size_t>(vocab));

        std::vector<kernels::SlotInput> h_slot{
            {.slot_id = 0, .token_id = 1, .seq_tokens = 1, .draft_tokens = 0, .offset_rows = 0}};
        DeviceArray<kernels::SlotInput> d_slot(h_slot);
        DeviceArray<kernels::SlotError> d_err(1);

        for (float temp : tiny_temps) {
            head::SamplerRng rng{12345ULL, 7ULL};
            head::SamplingParams sp{temp, 8, 0.9f, 0.0f, 0.05f};
            head::sample(d_logits.get(), 1, vocab, vocab, sp, rng, d_out.get(), hws.view(),
                         ctx.stream.get());
            head::sampling_probs(d_logits.get(), 1, vocab, vocab, sp, d_probs.get(), hws.view(),
                                 ctx.stream.get());
            std::vector<head::SlotSampling> h_ss(1);
            h_ss[0].params = sp;
            h_ss[0].rng_seed = 777ULL;
            h_ss[0].rng_counter = 3ULL;
            DeviceArray<head::SlotSampling> d_ss(h_ss);
            DeviceArray<int32_t> d_slot_out(1), d_slot_acc(1);
            head::sample_slots(d_logits.get(), 1, vocab, vocab, d_slot.get(), d_ss.get(), nullptr,
                               0, d_slot_out.get(), d_slot_acc.get(), d_err.get(), hws.view(),
                               ctx.stream.get());
            ctx.sync();
            ok &= (d_out.download()[0] == 17);
            ok &= (d_slot_out.download()[0] == 17);
            ok &= (d_err.download()[0] == kernels::SlotError::none);
            const auto probs = d_probs.download();
            double sum = 0.0;
            for (float p : probs) {
                ok &= (std::isfinite(p) && p >= 0.0f);
                sum += p;
            }
            ok &= (std::abs(sum - 1.0) < 1e-3);
        }

        std::vector<float> h_ninf(static_cast<std::size_t>(vocab), ninf);
        DeviceArray<float> d_ninf(h_ninf);
        DeviceArray<int32_t> d_arg(1), d_smp(1), d_sl(1);
        head::SamplerRng rng{555ULL, 0ULL};
        head::argmax(d_ninf.get(), 1, vocab, vocab, d_arg.get(), hws.view(), ctx.stream.get());
        head::sample(d_ninf.get(), 1, vocab, vocab, {0.8f, 0, 1.0f, 0.0f}, rng, d_smp.get(),
                     hws.view(), ctx.stream.get());
        std::vector<head::SlotSampling> h_ss(1);
        h_ss[0].params = {0.8f, 0, 1.0f, 0.0f};
        h_ss[0].rng_seed = 999ULL;
        DeviceArray<head::SlotSampling> d_ss(h_ss);
        DeviceArray<int32_t> d_sl_acc(1);
        head::sample_slots(d_ninf.get(), 1, vocab, vocab, d_slot.get(), d_ss.get(), nullptr, 0,
                           d_sl.get(), d_sl_acc.get(), d_err.get(), hws.view(), ctx.stream.get());
        ctx.sync();
        ok &= (d_arg.download()[0] == -1);
        ok &= (d_smp.download()[0] == -1);
        ok &= (d_sl.download()[0] == -1);

        for (head::SamplingParams sp : {head::SamplingParams{0.8f, 0, 1.0f, 0.0f},
                                        head::SamplingParams{0.8f, 16, 0.9f, 0.0f, 0.05f}}) {
            d_probs.poison_nan(ctx.stream.get());
            head::sampling_probs(d_ninf.get(), 1, vocab, vocab, sp, d_probs.get(), hws.view(),
                                 ctx.stream.get());
            ctx.sync();
            for (float p : d_probs.download()) ok &= (p == 0.0f);
        }
    }

    {
        constexpr int k_top = 8;
        std::vector<int32_t> ids{17, 42, 5, 9, 11, 13, 19, 23};
        std::vector<float> vals_tie{5.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 0.0f, -1.0f};
        std::vector<float> vals_ninf(k_top, ninf);
        DeviceArray<int32_t> d_ids(ids), d_out(1);
        DeviceArray<float> d_vtie(vals_tie), d_vninf(vals_ninf);
        for (float temp : tiny_temps) {
            head::SamplerRng sr{42ULL, 1ULL};
            head::sample_topk(d_ids.get(), d_vtie.get(), 1, k_top, {temp, k_top, 0.9f, 0.0f}, sr,
                              d_out.get(), ctx.stream.get());
            ctx.sync();
            ok &= (d_out.download()[0] == 17);
        }
        head::SamplerRng sr_ninf{42ULL, 1ULL};
        head::sample_topk(d_ids.get(), d_vninf.get(), 1, k_top, {0.8f, k_top, 0.9f, 0.0f}, sr_ninf,
                          d_out.get(), ctx.stream.get());
        ctx.sync();
        ok &= (d_out.download()[0] == -1);

        constexpr int k_v = 256;
        HeadWs hws(4);
        VerifyWs vws(4, k_v);
        std::vector<float> h_vl(static_cast<std::size_t>(2 * k_v), -5.0f);
        h_vl[17] = 5.0f;
        h_vl[42] = 5.0f;
        h_vl[k_v + 17] = 5.0f;
        h_vl[k_v + 42] = 5.0f;
        DeviceArray<float> d_vl(h_vl);
        DeviceArray<int32_t> d_draft(std::vector<int32_t>{17}), d_cnt(std::vector<int32_t>{1});
        DeviceArray<head::Acceptance> d_ar(1);
        spec::Proposal prop{};
        prop.mode = spec::Mode::greedy_only;
        prop.tokens_dev = d_draft.get();
        prop.count_dev = d_cnt.get();
        prop.max_tokens = 1;
        for (float temp : tiny_temps) {
            head::SamplerRng sr{101ULL, 0ULL};
            head::verify_accept(d_vl.get(), 2, k_v, k_v, prop, {temp, 8, 0.9f, 0.0f}, sr,
                                vws.view(), d_ar.get(), hws.view(), ctx.stream.get());
            ctx.sync();
            const auto ar = d_ar.download()[0];
            ok &= (ar.accepted == 1 && ar.next == 17);
        }
    }

    std::printf("%s wave_r6a_extreme_temp_and_all_neg_inf\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_lm_head_vocab_strip_rows256(const GpuContext& ctx, Rng& rng, bool fast) {
    const int rows = fast ? 136 : 256;
    const int vocab_strip_test = fast ? (16384 + 128) : (16384 + 257);
    constexpr int k_hidden = 256;
    constexpr std::size_t k_blas_ws_bytes = std::size_t{4} << 20;

    std::vector<__nv_bfloat16> h_x(sz(rows, k_hidden));
    std::vector<__nv_bfloat16> h_w(sz(vocab_strip_test, k_hidden));
    for (auto& v : h_x) v = __float2bfloat16_rn(static_cast<float>(0.35 * rng.normal()));
    for (auto& v : h_w) v = __float2bfloat16_rn(static_cast<float>(0.25 * rng.normal()));

    DeviceArray<__nv_bfloat16> d_x(h_x), d_w_bf16(h_w);
    DeviceArray<uint8_t> d_w_fp8(sz(vocab_strip_test, k_hidden));
    DeviceArray<float> d_sc_fp8(vocab_strip_test);
    kernels::dense::quantize_fp8_rows(d_w_bf16.get(), vocab_strip_test, k_hidden, d_w_fp8.get(),
                                      d_sc_fp8.get(), ctx.stream.get());

    DeviceArray<uint8_t> d_w_q8(sz(vocab_strip_test, k_hidden / 32) * 34u);
    kernels::dense::pack_bf16_to_q8_0(d_w_bf16.get(), vocab_strip_test, k_hidden, d_w_q8.get(),
                                      ctx.stream.get());

    DeviceArray<uint8_t> d_w_i8(fast ? 0 : sz(vocab_strip_test, k_hidden));
    DeviceArray<float> d_sc_i8(fast ? 0 : sz(vocab_strip_test));
    DeviceArray<uint8_t> d_w_q4_s8tc(
        fast ? 0
             : kernels::dense::s8tc_matrix_bytes(weights::QuantFormat::q4_0, vocab_strip_test,
                                                 k_hidden));
    DeviceArray<int32_t> d_row_map(fast ? 0 : sz(vocab_strip_test));
    if (!fast) {
        kernels::dense::quantize_int8_rows(d_w_bf16.get(), vocab_strip_test, k_hidden,
                                           d_w_i8.get(), d_sc_i8.get(), ctx.stream.get());

        weights::Dense w_bf_desc{};
        w_bf_desc.data = d_w_bf16.get();
        w_bf_desc.rows = vocab_strip_test;
        w_bf_desc.cols = k_hidden;
        w_bf_desc.format = weights::QuantFormat::bf16;
        kernels::dense::pack_dense_to_q4_0_s8tc_chunked(w_bf_desc, d_w_q4_s8tc.get(),
                                                        ctx.stream.get());

        std::vector<int32_t> h_row_map(sz(vocab_strip_test));
        for (int r = 0; r < vocab_strip_test; ++r) {
            h_row_map[sz(r)] = vocab_strip_test - 1 - r;
        }
        d_row_map.upload(h_row_map);
    }
    ctx.sync();

    struct HeadStripCase {
        const char* name;
        weights::Dense w;
    };
    std::vector<HeadStripCase> cases{
        {"fp8",
         {.data = d_w_fp8.get(),
          .scales = d_sc_fp8.get(),
          .rows = vocab_strip_test,
          .cols = k_hidden,
          .format = weights::QuantFormat::fp8}},
        {"q8_0",
         {.data = d_w_q8.get(),
          .rows = vocab_strip_test,
          .cols = k_hidden,
          .format = weights::QuantFormat::q8_0}},
    };
    if (!fast) {
        cases.push_back({"int8",
                         {.data = d_w_i8.get(),
                          .scales = d_sc_i8.get(),
                          .rows = vocab_strip_test,
                          .cols = k_hidden,
                          .format = weights::QuantFormat::int8}});
        cases.push_back({"q4_0_s8tc",
                         {.data = d_w_q4_s8tc.get(),
                          .rows = vocab_strip_test,
                          .cols = k_hidden,
                          .format = weights::QuantFormat::q4_0,
                          .layout = weights::DenseLayout::s8tc_16x32}});
        cases.push_back({"int8_row_map",
                         {.data = d_w_i8.get(),
                          .scales = d_sc_i8.get(),
                          .row_map = d_row_map.get(),
                          .rows = vocab_strip_test,
                          .cols = k_hidden,
                          .format = weights::QuantFormat::int8}});
    }

    const std::size_t full_dequant_bytes =
        sz(vocab_strip_test, k_hidden) * sizeof(__nv_bfloat16);
    const std::size_t max_strip_scratch_bytes =
        sz(16384, k_hidden) * sizeof(__nv_bfloat16) + k_blas_ws_bytes + 4096u;
    DeviceArray<__nv_bfloat16> d_ref_w(sz(vocab_strip_test, k_hidden));
    DeviceArray<float> d_got(sz(rows, vocab_strip_test));
    DeviceArray<float> d_ref(sz(rows, vocab_strip_test));
    DeviceArray<uint8_t> d_blas_ws(k_blas_ws_bytes);

    bool ok = true;
    for (const HeadStripCase& tc : cases) {
        const nn::HeadPath path = nn::pick_head_path(
            {tc.w, rows, ctx.facts, ctx.paths, kernels::blas::supports_mxfp8_gemm()});
        SEPPIA_TEST_EQ(path, nn::HeadPath::bf16_dequant);

        const nn::LmHead head{tc.w, &ctx.facts, &ctx.paths, k_blas_ws_bytes};
        nn::Ctx mc = nn::Ctx::measure();
        head.forward(mc, {nullptr, rows, k_hidden}, {nullptr, rows, vocab_strip_test});
        SEPPIA_TEST_CHECK(mc.total_bytes() < full_dequant_bytes + k_blas_ws_bytes);
        SEPPIA_TEST_CHECK(mc.total_bytes() <= max_strip_scratch_bytes);

        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), ctx.stream.get());
        head.forward(c, {d_x.get(), rows, k_hidden},
                     {d_got.get(), rows, vocab_strip_test});

        kernels::dense::dequant_rows(tc.w, d_ref_w.get(), ctx.stream.get());
        kernels::blas::bf16_gemm(d_x.get(), k_hidden, d_ref_w.get(), k_hidden, d_ref.get(),
                                 vocab_strip_test, true, rows, vocab_strip_test, k_hidden,
                                 d_blas_ws.get(), d_blas_ws.bytes(), ctx.stream.get(),
                                 ctx.paths.prefill_gemm, ctx.facts.sms);
        ctx.sync();

        const auto got = d_got.download();
        const auto ref = d_ref.download();
        std::vector<double> ref_f64(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_f64[i] = static_cast<double>(ref[i]);
        const double err = rel_l2(got, ref_f64);
        const bool pass = err < 1e-4;
        std::printf("%s lm_head_vocab_strip_rows256 [%s]: scratch=%zu B rel_l2=%.2e\n",
                    pass ? "PASS" : "FAIL", tc.name, mc.total_bytes(), err);
        ok &= pass;
    }
    return ok;
}

bool test_c1_gumbel_tree_verify_invariance_and_bounds(const GpuContext& ctx, bool fast) {
    using seppia::kernels::control::SoloStepArgs;
    bool ok = true;

    auto exact_filtered_probs = [](const std::vector<int32_t>& ids, const std::vector<float>& vals,
                                   int k, float temp, float top_p, float min_p, float softcap) {
        std::vector<double> probs(sz(k), 0.0);
        const double inv_t = 1.0 / static_cast<double>(temp);
        const double inv_sc = (softcap > 0.0f) ? (1.0 / static_cast<double>(softcap)) : 0.0;
        std::vector<double> z(sz(k), -std::numeric_limits<double>::infinity());
        int best_pos = -1;
        double zmax = -std::numeric_limits<double>::infinity();
        int32_t best_id = std::numeric_limits<int32_t>::max();
        for (int i = 0; i < k; ++i) {
            const int32_t id = ids[sz(i)];
            const float raw = vals[sz(i)];
            if (id < 0 || id == 0x7FFFFFFF || !std::isfinite(raw)) continue;
            double x = static_cast<double>(raw);
            if (softcap > 0.0f) x = std::tanh(x * inv_sc) * static_cast<double>(softcap);
            const double zi = x * inv_t;
            z[sz(i)] = zi;
            if (zi > zmax || (zi == zmax && id < best_id)) {
                zmax = zi;
                best_id = id;
                best_pos = i;
            }
        }
        if (best_pos < 0) return probs;
        const double min_z = (min_p > 0.0f)
                                 ? (min_p >= 1.0f ? zmax
                                                  : std::min(zmax + std::log(static_cast<double>(min_p)),
                                                             zmax))
                                 : -std::numeric_limits<double>::infinity();
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            if (std::isfinite(z[sz(i)]) && (i == best_pos || z[sz(i)] >= min_z)) {
                probs[sz(i)] = std::exp(z[sz(i)] - zmax);
                sum += probs[sz(i)];
            }
        }
        for (int i = 0; i < k; ++i) probs[sz(i)] /= sum;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cdf = 0.0;
            double kept = 0.0;
            for (int i = 0; i < k; ++i) {
                const double p = probs[sz(i)];
                const bool keep = (i == best_pos) || (p > 0.0 && cdf < static_cast<double>(top_p));
                cdf += p;
                if (keep) kept += p;
                else probs[sz(i)] = 0.0;
            }
            for (int i = 0; i < k; ++i) probs[sz(i)] /= kept;
        }
        return probs;
    };

    auto check_chi2_ks = [](const std::vector<long>& counts, int trials,
                            const std::vector<double>& ref_p, double& chi2_out, double& ks_out,
                            int& df_out) -> bool {
        int m = 0;
        double chi2 = 0.0;
        double cdf_emp = 0.0;
        double cdf_ref = 0.0;
        double ks = 0.0;
        for (std::size_t i = 0; i < ref_p.size(); ++i) {
            if (ref_p[i] == 0.0) {
                if (counts[i] != 0) return false;
                continue;
            }
            ++m;
            const double exp_c = static_cast<double>(trials) * ref_p[i];
            const double diff = static_cast<double>(counts[i]) - exp_c;
            chi2 += (diff * diff) / exp_c;
            cdf_emp += static_cast<double>(counts[i]) / static_cast<double>(trials);
            cdf_ref += ref_p[i];
            ks = std::max(ks, std::fabs(cdf_emp - cdf_ref));
        }
        df_out = std::max(1, m - 1);
        chi2_out = chi2;
        ks_out = ks;
        static constexpr double k_chi2_crit_01[16] = {
            6.635, 9.210, 11.345, 13.277, 15.086, 16.812, 18.475, 20.090,
            21.666, 23.209, 24.725, 26.217, 27.688, 29.141, 30.578, 32.000};
        const double crit = (df_out <= 16) ? k_chi2_crit_01[df_out - 1]
                                           : (static_cast<double>(df_out) +
                                              3.5 * std::sqrt(2.0 * static_cast<double>(df_out)));
        const double ks_crit = 1.63 / std::sqrt(static_cast<double>(trials));
        return (chi2 < crit) && (ks < ks_crit);
    };

    {
        constexpr int k_stride = 16;
        constexpr int k_nodes = 4;
        kernels::TreeSpec ts = kernels::make_linear_tree_spec(k_nodes);
        ts.tokens[0] = 1;
        ts.tokens[1] = 10;
        ts.tokens[2] = 20;
        ts.tokens[3] = 30;
        DeviceArray<kernels::TreeSpec> d_ts(std::vector<kernels::TreeSpec>{ts});
        DeviceArray<int32_t> d_ids(sz(k_nodes, k_stride)),
            d_emit_a(DeviceArray<int32_t>::zeroed(k_nodes)),
            d_emit_b(DeviceArray<int32_t>::zeroed(k_nodes));
        DeviceArray<float> d_vals(sz(k_nodes, k_stride));
        DeviceArray<head::Acceptance> d_acc_a(DeviceArray<head::Acceptance>::zeroed(1)),
            d_acc_b(DeviceArray<head::Acceptance>::zeroed(1));
        DeviceArray<kernels::TreeCommit> d_com_a(DeviceArray<kernels::TreeCommit>::zeroed(1)),
            d_com_b(DeviceArray<kernels::TreeCommit>::zeroed(1));
        DeviceArray<SoloStepArgs> d_args(1);

        std::vector<int32_t> h_ids(sz(k_nodes, k_stride), -1);
        std::vector<float> h_vals(sz(k_nodes, k_stride), -std::numeric_limits<float>::infinity());
        const int32_t r0_ids[8] = {10, 11, -1, 12, 0x7FFFFFFF, 13, 14, 15};
        const float r0_vals[8] = {3.2f, 2.9f, 99.0f, 2.4f, 88.0f, 1.9f, 1.1f, 0.2f};
        for (int j = 0; j < 8; ++j) {
            h_ids[sz(j)] = r0_ids[j];
            h_vals[sz(j)] = r0_vals[j];
        }
        const int32_t r1_ids[4] = {20, 21, 22, 23};
        const float r1_vals[4] = {2.0f, 2.0f, 2.0f, 2.0f};
        for (int j = 0; j < 4; ++j) {
            h_ids[sz(1, k_stride) + sz(j)] = r1_ids[j];
            h_vals[sz(1, k_stride) + sz(j)] = r1_vals[j];
        }
        for (int r = 2; r < k_nodes; ++r) {
            for (int j = 0; j < 6; ++j) {
                h_ids[sz(r, k_stride) + sz(j)] = r * 10 + 10 + j;
                h_vals[sz(r, k_stride) + sz(j)] = 3.0f - 0.35f * static_cast<float>(j);
            }
        }
        d_ids.upload(h_ids);
        d_vals.upload(h_vals);

        struct SweepCfg {
            float temp;
            int top_k;
            float top_p;
            float min_p;
            float softcap;
            uint64_t seed;
            uint64_t counter;
        };
        const SweepCfg cfgs[] = {
            {0.0f, 16, 1.0f, 0.0f, 0.0f, 0ULL, 0ULL},
            {0.6f, 1, 1.0f, 0.0f, 0.0f, 0ULL, 0ULL},
            {0.6f, 8, 0.01f, 0.0f, 0.0f, 0ULL, 5ULL},
            {0.6f, 8, 0.90f, 0.05f, 30.0f, 0ULL, 7ULL},
            {1.0f, 8, 0.95f, 0.02f, 30.0f, 123456789ULL, 42ULL},
            {0.6f, 16, 1.0f, 0.50f, 0.0f, 999999ULL, ~uint64_t{7}},
        };
        bool parity_ok = true;
        for (const SweepCfg& sc : cfgs) {
            const head::SamplingParams sp{sc.temp, sc.top_k, sc.top_p, sc.softcap, sc.min_p};
            SoloStepArgs sa{};
            sa.rng_seed = sc.seed;
            sa.rng_counter = sc.counter;
            sa.temperature = sc.temp;
            sa.top_p = sc.top_p;
            sa.min_p = sc.min_p;
            sa.softcap = sc.softcap;
            sa.top_k = sc.top_k;
            d_args.upload(std::vector<SoloStepArgs>{sa});
            head::verify_accept_tree_topk(d_ids.get(), d_vals.get(), k_stride, d_ts.get(), sp,
                                          sc.seed, sc.counter, d_acc_a.get(), d_com_a.get(),
                                          d_emit_a.get(), ctx.stream.get());
            kernels::control::verify_accept_tree_topk_dev(
                d_ids.get(), d_vals.get(), k_stride, d_ts.get(), d_args.get(), d_acc_b.get(),
                d_com_b.get(), d_emit_b.get(), ctx.stream.get());
            ctx.sync();
            const auto aa = d_acc_a.download()[0];
            const auto ab = d_acc_b.download()[0];
            const auto ca = d_com_a.download()[0];
            const auto cb = d_com_b.download()[0];
            const auto ea = d_emit_a.download();
            const auto eb = d_emit_b.download();
            parity_ok &= (aa.accepted == ab.accepted && aa.next == ab.next && ca.count == cb.count);
            for (int j = 0; j < ca.count; ++j) {
                parity_ok &= (ca.path[j] == cb.path[j] && ea[sz(j)] == eb[sz(j)]);
                parity_ok &= (ea[sz(j)] >= 0 && ea[sz(j)] != 0x7FFFFFFF);
            }
            if (sc.temp == 0.0f || sc.top_k == 1 || sc.top_p <= 0.01f) {
                parity_ok &= (ea[0] == 10);
            }
        }

        bool fail_closed_ok = true;
        for (const float bad_v : {std::numeric_limits<float>::quiet_NaN(),
                                  -std::numeric_limits<float>::infinity()}) {
            std::vector<float> bad_vals(sz(k_nodes, k_stride), bad_v);
            d_vals.upload(bad_vals);
            const head::SamplingParams sp{0.6f, 8, 0.9f, 30.0f, 0.05f};
            SoloStepArgs sa{};
            sa.rng_seed = 0ULL;
            sa.rng_counter = 3ULL;
            sa.temperature = sp.temperature;
            sa.top_p = sp.top_p;
            sa.min_p = sp.min_p;
            sa.softcap = sp.softcap;
            sa.top_k = sp.top_k;
            d_args.upload(std::vector<SoloStepArgs>{sa});
            head::verify_accept_tree_topk(d_ids.get(), d_vals.get(), k_stride, d_ts.get(), sp, 0ULL,
                                          3ULL, d_acc_a.get(), d_com_a.get(), d_emit_a.get(),
                                          ctx.stream.get());
            kernels::control::verify_accept_tree_topk_dev(
                d_ids.get(), d_vals.get(), k_stride, d_ts.get(), d_args.get(), d_acc_b.get(),
                d_com_b.get(), d_emit_b.get(), ctx.stream.get());
            ctx.sync();
            const auto aa = d_acc_a.download()[0];
            const auto ab = d_acc_b.download()[0];
            fail_closed_ok &= (aa.accepted == 0 && aa.next == -1 && ab.accepted == 0 &&
                               ab.next == -1);
        }
        std::printf("%s c1_tree_verify_parity_and_fail_closed: parity=%d fail_closed=%d\n",
                    (parity_ok && fail_closed_ok) ? "PASS" : "FAIL", int(parity_ok),
                    int(fail_closed_ok));
        ok &= (parity_ok && fail_closed_ok);
    }

    {
        constexpr int k_top_k = 8;
        constexpr int k_max_nodes = 8;
        const int trials = fast ? 16 : 20000;
        const float temp = 0.6f;
        const float top_p = 0.90f;
        const float min_p = 0.05f;
        const float softcap = 30.0f;
        const head::SamplingParams sp{temp, k_top_k, top_p, softcap, min_p};

        const std::vector<int32_t> d0_ids = {100, 101, 102, 103, 104, 105, 106, 107};
        const std::vector<float> d0_vals = {3.00f, 2.75f, 2.45f, 2.15f, 1.80f, 1.40f, 0.30f, -2.0f};
        const std::vector<int32_t> d1_ids = {200, 201, 202, 203, 204, 205, 206, 207};
        const std::vector<float> d1_vals = {2.50f, 2.50f, 2.10f, 1.70f, 0.80f, -1.0f, -3.0f, -5.0f};
        const std::vector<double> ref_p0 =
            exact_filtered_probs(d0_ids, d0_vals, k_top_k, temp, top_p, min_p, softcap);
        const std::vector<double> ref_p1 =
            exact_filtered_probs(d1_ids, d1_vals, k_top_k, temp, top_p, min_p, softcap);

        kernels::TreeSpec t_wrong = kernels::make_linear_tree_spec(4);
        t_wrong.tokens[0] = 1;
        t_wrong.tokens[1] = 900;
        t_wrong.tokens[2] = 901;
        t_wrong.tokens[3] = 902;

        kernels::TreeSpec t_branch{};
        t_branch.num_nodes = 7;
        t_branch.max_depth = 2;
        const int8_t par[7] = {-1, 0, 0, 1, 1, 2, 2};
        const int8_t dep[7] = {0, 1, 1, 2, 2, 2, 2};
        const int32_t tok[7] = {1, 100, 101, 200, 201, 200, 201};
        for (int i = 0; i < 7; ++i) {
            t_branch.parent[i] = par[i];
            t_branch.depth[i] = dep[i];
            t_branch.tokens[i] = tok[i];
            t_branch.attn_mask[i] = (i == 0) ? 1ULL : (t_branch.attn_mask[par[i]] | (1ULL << i));
            if (i > 0) t_branch.child_mask[par[i]] |= (1ULL << i);
        }

        kernels::TreeSpec t_stub = kernels::make_linear_tree_spec(2);
        t_stub.tokens[0] = 1;
        t_stub.tokens[1] = 100;

        std::vector<int32_t> h_ids(sz(k_max_nodes, k_top_k), -1);
        std::vector<float> h_vals(sz(k_max_nodes, k_top_k), -std::numeric_limits<float>::infinity());
        for (int j = 0; j < k_top_k; ++j) {
            h_ids[sz(j)] = d0_ids[sz(j)];
            h_vals[sz(j)] = d0_vals[sz(j)];
        }
        for (int node = 1; node < k_max_nodes; ++node) {
            for (int j = 0; j < k_top_k; ++j) {
                h_ids[sz(node, k_top_k) + sz(j)] = d1_ids[sz(j)];
                h_vals[sz(node, k_top_k) + sz(j)] = d1_vals[sz(j)];
            }
        }

        DeviceArray<int32_t> d_ids(h_ids),
            d_emit_w(DeviceArray<int32_t>::zeroed(k_max_nodes)),
            d_emit_b(DeviceArray<int32_t>::zeroed(k_max_nodes)),
            d_emit_s(DeviceArray<int32_t>::zeroed(k_max_nodes));
        DeviceArray<float> d_vals(h_vals);
        DeviceArray<kernels::TreeSpec> d_tw(std::vector<kernels::TreeSpec>{t_wrong}),
            d_tb(std::vector<kernels::TreeSpec>{t_branch}),
            d_ts(std::vector<kernels::TreeSpec>{t_stub});
        DeviceArray<head::Acceptance> d_aw(DeviceArray<head::Acceptance>::zeroed(1)),
            d_ab(DeviceArray<head::Acceptance>::zeroed(1)),
            d_as(DeviceArray<head::Acceptance>::zeroed(1));
        DeviceArray<kernels::TreeCommit> d_cw(DeviceArray<kernels::TreeCommit>::zeroed(1)),
            d_cb(DeviceArray<kernels::TreeCommit>::zeroed(1)),
            d_cs(DeviceArray<kernels::TreeCommit>::zeroed(1));

        std::vector<long> counts_d0(k_top_k, 0);
        std::vector<long> counts_d1(k_top_k, 0);
        int d1_trials = 0;
        bool coupling_exact = true;
        uint64_t ctr = 0ULL;
        for (int t = 0; t < trials; ++t) {
            const uint64_t seed = (t < trials / 2) ? 0ULL : 0x5EED1234ULL;
            head::verify_accept_tree_topk(d_ids.get(), d_vals.get(), k_top_k, d_tw.get(), sp, seed,
                                          ctr, d_aw.get(), d_cw.get(), d_emit_w.get(),
                                          ctx.stream.get());
            head::verify_accept_tree_topk(d_ids.get(), d_vals.get(), k_top_k, d_tb.get(), sp, seed,
                                          ctr, d_ab.get(), d_cb.get(), d_emit_b.get(),
                                          ctx.stream.get());
            head::verify_accept_tree_topk(d_ids.get(), d_vals.get(), k_top_k, d_ts.get(), sp, seed,
                                          ctr, d_as.get(), d_cs.get(), d_emit_s.get(),
                                          ctx.stream.get());
            ctx.sync();
            const auto ew = d_emit_w.download();
            const auto eb = d_emit_b.download();
            const auto es = d_emit_s.download();
            const auto ab = d_ab.download()[0];
            if (ew[0] != eb[0] || ew[0] != es[0]) coupling_exact = false;
            int idx0 = -1;
            for (int j = 0; j < k_top_k; ++j) {
                if (d0_ids[sz(j)] == eb[0]) {
                    idx0 = j;
                    break;
                }
            }
            if (idx0 < 0 || ref_p0[sz(idx0)] == 0.0) coupling_exact = false;
            else ++counts_d0[sz(idx0)];

            if (ab.accepted >= 1) {
                ++d1_trials;
                int idx1 = -1;
                for (int j = 0; j < k_top_k; ++j) {
                    if (d1_ids[sz(j)] == eb[1]) {
                        idx1 = j;
                        break;
                    }
                }
                if (idx1 < 0 || ref_p1[sz(idx1)] == 0.0) coupling_exact = false;
                else ++counts_d1[sz(idx1)];
            }
            ctr += static_cast<uint64_t>(ab.accepted + 1);
        }

        double chi2_0 = 0.0, ks_0 = 0.0, chi2_1 = 0.0, ks_1 = 0.0;
        int df_0 = 0, df_1 = 0;
        const bool stat0 = fast || check_chi2_ks(counts_d0, trials, ref_p0, chi2_0, ks_0, df_0);
        const bool stat1 = fast || (d1_trials >= 5000 &&
                                    check_chi2_ks(counts_d1, d1_trials, ref_p1, chi2_1, ks_1, df_1));
        const bool pass = coupling_exact && stat0 && stat1;
        std::printf(
            "%s c1_gumbel_tree_invariance (N=%d d1=%d): exact=%d d0(chi2=%.2f df=%d ks=%.4f) "
            "d1(chi2=%.2f df=%d ks=%.4f)\n",
            pass ? "PASS" : "FAIL", trials, d1_trials, int(coupling_exact), chi2_0, df_0, ks_0,
            chi2_1, df_1, ks_1);
        ok &= pass;
    }

    {
        constexpr int k_elems = 8;
        const std::vector<int32_t> tie_ids = {500, 17, 42, 9, 100, 200, 300, 400};
        const std::vector<float> tie_logits = {3.5f, 3.5f, 3.5f, 3.5f, 2.0f, 1.0f, 0.0f, -1.0f};
        DeviceArray<int32_t> dids(tie_ids), dout_tok(DeviceArray<int32_t>::zeroed(1)),
            dsparse_ids(DeviceArray<int32_t>::zeroed(k_elems)),
            dtopk(std::vector<int32_t>{k_elems});
        DeviceArray<float> dlogits(tie_logits),
            dsparse_probs(DeviceArray<float>::zeroed(k_elems)),
            dout_top_p(DeviceArray<float>::zeroed(1)),
            dtemp(std::vector<float>{0.0f}),
            dtopp(std::vector<float>{1.0f});
        DeviceArray<uint64_t> dseed(1), dctr(1);
        bool tie_ok = true;
        for (int t = 0; t < 32; ++t) {
            const uint64_t seed = (t == 0) ? 0ULL : (static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL);
            const uint64_t ctr = static_cast<uint64_t>(t) * 13ULL;
            dseed.upload(std::vector<uint64_t>{seed});
            dctr.upload(std::vector<uint64_t>{ctr});
            head::sample_sparse_topk(dids.get(), dlogits.get(), k_elems, dtemp.get(), dtopk.get(),
                                     dtopp.get(), dseed.get(), 0, dout_tok.get(), dsparse_ids.get(),
                                     dsparse_probs.get(), ctx.stream.get(), dout_top_p.get(),
                                     dctr.get());
            ctx.sync();
            const int32_t got_tok = dout_tok.download()[0];
            const auto got_ids = dsparse_ids.download();
            const auto got_probs = dsparse_probs.download();
            const float got_top_p = dout_top_p.download()[0];
            tie_ok &= (got_tok == 9 && got_ids[0] == 9 && got_probs[0] == 1.0f && got_top_p == 1.0f);
            for (int r = 1; r < k_elems; ++r) {
                tie_ok &= (got_ids[sz(r)] == -1 && got_probs[sz(r)] == 0.0f);
            }
        }
        std::printf("%s sample_sparse_topk greedy temp==0 deterministic tie-break (32 seeds): ok=%d\n",
                    tie_ok ? "PASS" : "FAIL", int(tie_ok));
        ok &= tie_ok;
    }

    return ok;
}

bool test_dense_sample_row_depths_gumbel_coupling(const GpuContext& ctx) {
    constexpr int k_test_vocab = 32;
    constexpr int k_max_rows = 16;
    HeadWs ws(k_max_rows);
    const head::Workspace hws = ws.view();

    bool ok = true;
    for (const int rows : {8, 16}) {
        std::vector<int8_t> depths(sz(rows), 0);
        for (int r = 0; r < rows; ++r) {
            depths[sz(r)] = static_cast<int8_t>(r == 0 ? 0 : (r < 4 ? 1 : (r - 2)));
        }
        DeviceArray<int8_t> d_depths(depths);

        std::vector<float> h_logits(sz(rows, k_test_vocab));
        std::vector<int32_t> h_sorted_ids(sz(rows, k_test_vocab));
        std::vector<float> h_sorted_vals(sz(rows, k_test_vocab));
        for (int r = 0; r < rows; ++r) {
            std::vector<std::pair<float, int32_t>> pairs(sz(k_test_vocab));
            for (int v = 0; v < k_test_vocab; ++v) {
                const float val =
                    2.8f - 0.14f * static_cast<float>((v * 7 + r * 3) % k_test_vocab);
                h_logits[sz(r, k_test_vocab) + sz(v)] = val;
                pairs[sz(v)] = {val, v};
            }
            std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            for (int j = 0; j < k_test_vocab; ++j) {
                h_sorted_vals[sz(r, k_test_vocab) + sz(j)] = pairs[sz(j)].first;
                h_sorted_ids[sz(r, k_test_vocab) + sz(j)] = pairs[sz(j)].second;
            }
        }
        DeviceArray<float> d_logits(h_logits);
        DeviceArray<int32_t> d_out_coupled(DeviceArray<int32_t>::zeroed(rows)),
            d_out_plain(DeviceArray<int32_t>::zeroed(rows)),
            d_out_single(DeviceArray<int32_t>::zeroed(1));

        const head::SamplingParams cfgs[] = {
            {0.6f, 0, 1.0f, 0.0f, 0.0f},
            {0.8f, 0, 0.90f, 30.0f, 0.05f},
        };
        for (const head::SamplingParams& sp : cfgs) {
            const uint64_t seed = 0x51A7C1C2ULL + static_cast<uint64_t>(rows);
            const uint64_t base_ctr = 17ULL;
            head::SamplerRng rng_c{seed, base_ctr};
            head::sample(d_logits.get(), rows, k_test_vocab, k_test_vocab, sp, rng_c,
                         d_out_coupled.get(), hws, ctx.stream.get(), d_depths.get());
            ctx.sync();
            const auto got_coupled = d_out_coupled.download();

            for (int r = 0; r < rows; ++r) {
                head::SamplerRng rng_1{seed, base_ctr + static_cast<uint64_t>(depths[sz(r)])};
                head::sample(d_logits.get() + sz(r, k_test_vocab), 1, k_test_vocab, k_test_vocab,
                             sp, rng_1, d_out_single.get(), hws, ctx.stream.get(), nullptr);
                ctx.sync();
                const int32_t want = d_out_single.download()[0];
                ok &= (got_coupled[sz(r)] == want);
            }

            if (sp.top_p == 1.0f && sp.min_p == 0.0f && sp.softcap == 0.0f) {
                kernels::TreeSpec ts{};
                ts.num_nodes = rows;
                ts.max_depth = static_cast<int8_t>(depths.back());
                for (int r = 0; r < rows; ++r) {
                    const int p = (r == 0) ? -1 : ((r < 4) ? 0 : (r - 1));
                    ts.parent[r] = static_cast<int8_t>(p);
                    ts.depth[r] = depths[sz(r)];
                    ts.tokens[r] =
                        (r == 0) ? 0
                                 : ((r == 1 || r == 2) ? ((got_coupled[0] + r) % k_test_vocab)
                                                       : got_coupled[sz(p)]);
                    ts.attn_mask[r] = (r == 0) ? 1ULL : (ts.attn_mask[p] | (1ULL << r));
                    if (p >= 0) ts.child_mask[p] |= (1ULL << r);
                }
                DeviceArray<kernels::TreeSpec> d_ts(std::vector<kernels::TreeSpec>{ts});
                DeviceArray<int32_t> d_sids(h_sorted_ids),
                    d_emit_dense(DeviceArray<int32_t>::zeroed(rows)),
                    d_emit_topk(DeviceArray<int32_t>::zeroed(rows));
                DeviceArray<float> d_svals(h_sorted_vals);
                DeviceArray<head::Acceptance> d_acc_dense(DeviceArray<head::Acceptance>::zeroed(1)),
                    d_acc_topk(DeviceArray<head::Acceptance>::zeroed(1));
                DeviceArray<kernels::TreeCommit> d_com_dense(
                    DeviceArray<kernels::TreeCommit>::zeroed(1)),
                    d_com_topk(DeviceArray<kernels::TreeCommit>::zeroed(1));
                head::verify_accept_tree_greedy(d_out_coupled.get(), d_ts.get(), d_acc_dense.get(),
                                                d_com_dense.get(), d_emit_dense.get(),
                                                ctx.stream.get());
                head::SamplingParams sp_full = sp;
                sp_full.top_k = k_test_vocab;
                head::verify_accept_tree_topk(d_sids.get(), d_svals.get(), k_test_vocab, d_ts.get(),
                                              sp_full, seed, base_ctr, d_acc_topk.get(),
                                              d_com_topk.get(), d_emit_topk.get(),
                                              ctx.stream.get());
                ctx.sync();
                const auto ad = d_acc_dense.download()[0];
                const auto at = d_acc_topk.download()[0];
                const auto cd = d_com_dense.download()[0];
                const auto ct = d_com_topk.download()[0];
                const auto ed = d_emit_dense.download();
                const auto et = d_emit_topk.download();
                ok &= (ad.accepted == at.accepted && ad.next == at.next && cd.count == ct.count &&
                       ad.accepted >= 2);
                for (int j = 0; j < cd.count; ++j) {
                    ok &= (cd.path[j] == ct.path[j] && ed[sz(j)] == et[sz(j)]);
                }
            }
        }

        std::vector<float> flat_logits(sz(rows, k_test_vocab), 1.0f);
        DeviceArray<float> d_flat(flat_logits);
        const head::SamplingParams sp_plain{0.8f, 0, 1.0f, 0.0f, 0.0f};
        const std::vector<int8_t> same_depth(sz(rows), 3);
        DeviceArray<int8_t> d_same_depth(same_depth);
        head::SamplerRng rng_same{0xCAFE1234ULL, 5ULL};
        head::SamplerRng rng_null{0xCAFE1234ULL, 5ULL};
        head::sample(d_flat.get(), rows, k_test_vocab, k_test_vocab, sp_plain, rng_same,
                     d_out_coupled.get(), hws, ctx.stream.get(), d_same_depth.get());
        head::sample(d_flat.get(), rows, k_test_vocab, k_test_vocab, sp_plain, rng_null,
                     d_out_plain.get(), hws, ctx.stream.get(), nullptr);
        ctx.sync();
        const auto same_toks = d_out_coupled.download();
        const auto null_toks = d_out_plain.download();
        int distinct_null = 0;
        for (int r = 1; r < rows; ++r) {
            ok &= (same_toks[sz(r)] == same_toks[0]);
            if (null_toks[sz(r)] != null_toks[0]) ++distinct_null;
        }
        ok &= (distinct_null > 0);
    }

    std::printf("%s dense_sample_row_depths_gumbel_coupling (rows=8,16): ok=%d\n",
                ok ? "PASS" : "FAIL", int(ok));
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = seppia::env::flag("SEPPIA_UNDER_SANITIZER").value_or(false) ||
                seppia::env::flag("SEPPIA_SANITIZER_FAST").value_or(false);
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_head_sample", [fast] {
        GpuContext ctx;
        Rng rng(2026);
        bool ok = true;
        test_active_topk_graph(ctx, fast);
        ok &= test_argmax(ctx, rng);
        ok &= test_probs_and_softcap(ctx, rng);
        ok &= test_sample_seed_and_uniform(ctx, rng);
        ok &= test_verify_accept(ctx, rng, fast);
        ok &= test_bitmask_and_softcap(ctx, rng);
        ok &= test_penalties_bias_and_counts(ctx, rng);
        ok &= test_min_p_sampling(ctx, rng);
        ok &= test_topk_softcap(ctx);
        ok &= test_wide_verify_policy();
        ok &= test_slot_sampler_verify_solo_full_matrix(ctx, rng);
        ok &= test_rejection_sampling_invariance(ctx, rng, fast);
        ok &= test_verify_accept_oob_draft_rejected(ctx);
        ok &= test_sample_slots_and_verify_coupled(ctx);
        ok &= test_verify_coupled_argmax_and_topk_slots(ctx);
        ok &= test_verify_coupled_slots_tree(ctx);
        ok &= test_sample_slots_fast_65k_graph(ctx, fast);
        ok &= test_v26_all_zero_bitmask_and_padded_vocab_poison(ctx);
        ok &= test_verify_accept_64_rows_and_tree(ctx);
        ok &= test_wave_r6a_extreme_temp_and_all_neg_inf(ctx, fast);
        ok &= test_lm_head_vocab_strip_rows256(ctx, rng, fast);
        ok &= test_c1_gumbel_tree_verify_invariance_and_bounds(ctx, fast);
        ok &= test_dense_sample_row_depths_gumbel_coupling(ctx);
        SEPPIA_TEST_CHECK(ok);
    });
}
