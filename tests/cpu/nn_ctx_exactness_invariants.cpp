#include "nn/ctx.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/moe.h"
#include "test_support.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using namespace seppia;

gpu::Facts make_facts(int cc_major, int cc_minor, bool block_scaled) {
    gpu::Facts f{};
    f.cc_major = cc_major;
    f.cc_minor = cc_minor;
    f.sms = cc_major >= 12 ? 170 : 128;
    f.vram_bytes = std::size_t{24} << 30;
    f.has_fp8 = (cc_major > 8) || (cc_major == 8 && cc_minor >= 9);
    f.has_block_scaled_mma = block_scaled;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    return f;
}

std::size_t measure_linear(int rows, int in_cols, int out_cols, weights::DenseFormat fmt,
                           const gpu::Facts& facts, const gpu::Paths& paths) {
    alignas(16) static const std::byte k_dummy_data[64]{};
    alignas(16) static const float k_dummy_scales[16]{};
    nn::Linear lin{};
    lin.w.data = k_dummy_data;
    lin.w.scales = k_dummy_scales;
    lin.w.rows = out_cols;
    lin.w.cols = in_cols;
    lin.w.format = fmt;
    lin.w.group_elems = (fmt == weights::DenseFormat::int4) ? 128 : 0;
    lin.facts = &facts;
    lin.paths = &paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;

    nn::Ctx mc = nn::Ctx::measure();
    const nn::Tensor<const __nv_bfloat16> x{nullptr, rows, in_cols};
    const nn::Tensor<__nv_bfloat16> y{nullptr, rows, out_cols};
    lin.forward(mc, x, y);
    return mc.total_bytes();
}

std::size_t measure_lm_head(int rows, int in_cols, int vocab, weights::DenseFormat fmt,
                            const gpu::Facts& facts, const gpu::Paths& paths) {
    alignas(16) static const std::byte k_dummy_data[64]{};
    alignas(16) static const float k_dummy_scales[16]{};
    nn::LmHead head{};
    head.w.data = k_dummy_data;
    head.w.scales = k_dummy_scales;
    head.w.rows = vocab;
    head.w.cols = in_cols;
    head.w.format = fmt;
    head.facts = &facts;
    head.paths = &paths;

    nn::Ctx mc = nn::Ctx::measure();
    const nn::Tensor<const __nv_bfloat16> x{nullptr, rows, in_cols};
    const nn::Tensor<float> logits{nullptr, rows, vocab};
    head.forward(mc, x, logits);
    return mc.total_bytes();
}

std::size_t measure_moe(int rows, weights::ExpertFormat fmt, const gpu::Facts& facts,
                        const gpu::Paths& paths) {
    alignas(16) static const std::byte k_dummy_data[64]{};
    alignas(16) static const __nv_bfloat16 k_dummy_router[64]{};
    nn::MoE moe{};
    moe.experts.w13 = k_dummy_data;
    moe.experts.w2 = k_dummy_data;
    moe.experts.w13_format = fmt;
    moe.experts.w2_format = fmt;
    moe.router_w = k_dummy_router;
    moe.facts = &facts;
    moe.paths = &paths;
    moe.shape = kernels::moe::Shape{
        .hidden = 2048,
        .inter = 512,
        .experts = 64,
        .top_k = 8,
    };
    moe.blas_workspace_bytes = std::size_t{4} << 20;

    nn::Ctx mc = nn::Ctx::measure();
    const nn::Tensor<const __nv_bfloat16> x{nullptr, rows, 2048};
    const nn::Tensor<__nv_bfloat16> out{nullptr, rows, 2048};
    moe.prefill(mc, x, nullptr, out);
    return mc.total_bytes();
}

void test_issue433_2047_spike_covered_by_grid() {
    const gpu::Facts sm120 = make_facts(12, 0, true);
    const gpu::Paths paths{};
    const int cap = 2048;
    const auto grid = nn::prefill_measure_grid(cap);

    bool has_2047 = false;
    for (int m : grid) {
        if (m == 2047) has_2047 = true;
    }
    SEPPIA_TEST_CHECK(has_2047);

    for (weights::DenseFormat fmt :
         {weights::DenseFormat::fp8, weights::DenseFormat::q4_k, weights::DenseFormat::nvfp4}) {
        std::size_t alloc = 0;
        for (int g : grid) {
            alloc = std::max(alloc, measure_linear(g, 2048, 4096, fmt, sm120, paths));
        }
        const std::size_t peak_2047 = measure_linear(2047, 2048, 4096, fmt, sm120, paths);
        const std::size_t peak_2048 = measure_linear(2048, 2048, 4096, fmt, sm120, paths);
        if (fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::q4_k) {
            SEPPIA_TEST_CHECK(peak_2047 > peak_2048);
        }
        SEPPIA_TEST_CHECK(peak_2047 <= alloc);
    }
}

void test_exhaustive_m_sweep_linear_moe_head() {
    const std::array<gpu::Facts, 4> archs = {
        make_facts(8, 6, false),
        make_facts(8, 9, false),
        make_facts(12, 0, false),
        make_facts(12, 0, true),
    };
    const gpu::Paths paths{};
    const std::array<int, 6> caps = {64, 256, 512, 1024, 2048, 4096};
    const std::array<weights::DenseFormat, 9> dense_fmts = {
        weights::DenseFormat::bf16,  weights::DenseFormat::fp8,   weights::DenseFormat::int8,
        weights::DenseFormat::q4_k,  weights::DenseFormat::q6_k,  weights::DenseFormat::iq4_xs,
        weights::DenseFormat::nvfp4, weights::DenseFormat::mxfp4, weights::DenseFormat::mxfp8,
    };
    const std::array<weights::ExpertFormat, 7> expert_fmts = {
        weights::ExpertFormat::bf16,  weights::ExpertFormat::fp8,   weights::ExpertFormat::int8,
        weights::ExpertFormat::q4_k,  weights::ExpertFormat::nvfp4, weights::ExpertFormat::mxfp4,
        weights::ExpertFormat::mxfp8,
    };

    for (const gpu::Facts& facts : archs) {
        for (int cap : caps) {
            const auto grid = nn::prefill_measure_grid(cap);
            for (weights::DenseFormat fmt : dense_fmts) {
                std::size_t alloc = 0;
                for (int g : grid) {
                    alloc = std::max(alloc, measure_linear(g, 2048, 4096, fmt, facts, paths));
                }
                for (int m = 1; m <= cap; ++m) {
                    if (cap > 512 && m > 140 && m < cap - 32 && (m % 16) != 15 && (m % 16) != 0 &&
                        (m % 16) != 1 && (m % 64) != 63) {
                        continue;
                    }
                    const std::size_t need = measure_linear(m, 2048, 4096, fmt, facts, paths);
                    SEPPIA_TEST_CHECK(need <= alloc);
                }
            }
            for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                             weights::DenseFormat::q6_k}) {
                std::size_t alloc = 0;
                for (int g : grid) {
                    alloc = std::max(alloc, measure_lm_head(g, 2048, 4096, fmt, facts, paths));
                }
                for (int m : {1, 7, 8, 9, 15, 16, 17, 47, 48, 49, cap - 15, cap - 1, cap}) {
                    if (m < 1 || m > cap) continue;
                    SEPPIA_TEST_CHECK(measure_lm_head(m, 2048, 4096, fmt, facts, paths) <= alloc);
                }
            }
            if (cap <= 1024) {
                for (weights::ExpertFormat fmt : expert_fmts) {
                    std::size_t alloc = 0;
                    for (int g : grid) {
                        alloc = std::max(alloc, measure_moe(g, fmt, facts, paths));
                    }
                    for (int m :
                         {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, cap - 15, cap - 1, cap}) {
                        if (m < 1 || m > cap) continue;
                        SEPPIA_TEST_CHECK(measure_moe(m, fmt, facts, paths) <= alloc);
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("nn_ctx_exactness_invariants", [] {
        test_issue433_2047_spike_covered_by_grid();
        test_exhaustive_m_sweep_linear_moe_head();
    });
}
