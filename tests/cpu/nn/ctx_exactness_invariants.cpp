#include "nn/batch.h"
#include "nn/ctx.h"
#include "seppia/kv.h"
#include "test_support.h"

#ifdef SEPPIA_HAS_CUDA
#include "nn/attn.h"
#include "nn/gdn.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;

void test_prefill_measure_grid_host_invariants() {
    SEPPIA_TEST_EQ(nn::prefill_measure_grid(0).count, 0);
    SEPPIA_TEST_EQ(nn::prefill_measure_grid(-16).count, 0);

    for (int cap : {1, 8, 64, 256, 512, 1024, 2048, 4096}) {
        const auto grid = nn::prefill_measure_grid(cap);
        SEPPIA_TEST_CHECK(grid.count > 0 && grid.count <= nn::PrefillMeasureGrid::k_max_points);
        bool has_cap = false;
        bool has_cap_m1 = false;
        bool has_one = false;
        for (int i = 0; i < grid.count; ++i) {
            const int v = grid.values[static_cast<std::size_t>(i)];
            SEPPIA_TEST_CHECK(v >= 1 && v <= cap);
            if (v == cap) has_cap = true;
            if (v == cap - 1) has_cap_m1 = true;
            if (v == 1) has_one = true;
            for (int j = i + 1; j < grid.count; ++j) {
                SEPPIA_TEST_CHECK(v != grid.values[static_cast<std::size_t>(j)]);
            }
        }
        SEPPIA_TEST_CHECK(has_cap);
        SEPPIA_TEST_CHECK(has_one);
        if (cap > 1) SEPPIA_TEST_CHECK(has_cap_m1);
    }

    const auto g2048 = nn::prefill_measure_grid(2048);
    SEPPIA_TEST_CHECK(std::find(g2048.begin(), g2048.end(), 2047) != g2048.end());
    SEPPIA_TEST_CHECK(std::find(g2048.begin(), g2048.end(), 2033) != g2048.end());
}

void test_step_key_bit_flip_mutation() {
    alignas(nn::StepKey) std::byte raw_a[sizeof(nn::StepKey)];
    alignas(nn::StepKey) std::byte raw_b[sizeof(nn::StepKey)];
    std::memset(raw_a, 0x5A, sizeof(raw_a));
    std::memset(raw_b, 0xA5, sizeof(raw_b));

    auto* ka = new (raw_a) nn::StepKey{
        .bucket_rows = 8,
        .bucket_slots = 4,
        .head_kind = static_cast<uint8_t>(nn::StepHeadKind::pruned_topk),
        .step_kind = static_cast<uint8_t>(nn::StepKind::batch_verify),
        .kv_format = static_cast<uint8_t>(kv::Format::fp8),
        .flags = 0x15u,
        .kv_generation = 7u,
        .device_index = 1,
        .active_lora_hash = 0x123456789ABCDEF0ULL,
        .edit_plan_hash = 0x0FEDCBA987654321ULL,
        .family_bits = 0x3ULL,
        .direct_experts = true,
    };
    auto* kb = new (raw_b) nn::StepKey(*ka);
    SEPPIA_TEST_CHECK(*ka == *kb);

    const auto check_flip = [&](auto mutator) {
        nn::StepKey mutated = *ka;
        mutator(mutated);
        SEPPIA_TEST_CHECK(!(mutated == *ka));
        SEPPIA_TEST_CHECK(mutated != *ka);
    };

    check_flip([](nn::StepKey& k) { k.bucket_rows ^= 1u; });
    check_flip([](nn::StepKey& k) { k.bucket_slots ^= 1u; });
    check_flip([](nn::StepKey& k) { k.head_kind ^= 1u; });
    check_flip([](nn::StepKey& k) { k.step_kind ^= 1u; });
    check_flip([](nn::StepKey& k) { k.kv_format ^= 1u; });
    check_flip([](nn::StepKey& k) { k.flags ^= 1u; });
    check_flip([](nn::StepKey& k) { k.kv_generation ^= 1u; });
    check_flip([](nn::StepKey& k) { k.device_index ^= 1; });
    check_flip([](nn::StepKey& k) { k.active_lora_hash ^= 1ULL; });
    check_flip([](nn::StepKey& k) { k.edit_plan_hash ^= 1ULL; });
    check_flip([](nn::StepKey& k) { k.family_bits ^= 1ULL; });
    check_flip([](nn::StepKey& k) { k.direct_experts = !k.direct_experts; });
}

void test_ctx_measure_equals_execute_exact_scratch() {
    auto emit_nested = [](nn::Ctx& c) {
        auto outer = c.scope();
        (void)c.alloc<Bf16>(8, 256);
        {
            auto s1 = c.scope();
            (void)c.alloc<float>(8, 512);
            (void)c.alloc_ws(1536);
        }
        {
            auto s2 = c.scope();
            (void)c.alloc<int32_t>(16, 64);
        }
    };

    nn::Ctx meas = nn::Ctx::measure();
    emit_nested(meas);
    const std::size_t need = meas.total_bytes();
    SEPPIA_TEST_CHECK(need > 0);

    std::vector<std::byte> storage(need + 512);
    void* aligned_ptr = reinterpret_cast<void*>(
        math::align_up(reinterpret_cast<std::uintptr_t>(storage.data()), std::size_t{256}));
    nn::Ctx exec = nn::Ctx::over(aligned_ptr, need, nullptr);
    emit_nested(exec);
    SEPPIA_TEST_EQ(exec.peak_bytes, meas.peak_bytes);
    SEPPIA_TEST_EQ(exec.total_bytes(), meas.total_bytes());
}

#ifdef SEPPIA_HAS_CUDA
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

std::size_t measure_linear(int rows, int in_cols, int out_cols, weights::QuantFormat fmt,
                           const gpu::Facts& facts, const gpu::Paths& paths) {
    alignas(16) static const std::byte k_dummy_data[64]{};
    alignas(16) static const float k_dummy_scales[16]{};
    nn::Linear lin{};
    lin.w.data = k_dummy_data;
    lin.w.scales = k_dummy_scales;
    lin.w.rows = out_cols;
    lin.w.cols = in_cols;
    lin.w.format = fmt;
    lin.w.group_elems = (fmt == weights::QuantFormat::int4) ? 128 : 0;
    lin.facts = &facts;
    lin.paths = &paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;

    nn::Ctx mc = nn::Ctx::measure();
    const nn::Tensor<const __nv_bfloat16> x{nullptr, rows, in_cols};
    const nn::Tensor<__nv_bfloat16> y{nullptr, rows, out_cols};
    lin.forward(mc, x, y);
    return mc.total_bytes();
}

std::size_t measure_lm_head(int rows, int in_cols, int vocab, weights::QuantFormat fmt,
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

std::size_t measure_moe(int rows, weights::QuantFormat fmt, const gpu::Facts& facts,
                        const gpu::Paths& paths) {
    alignas(16) static const std::byte k_dummy_data[64]{};
    alignas(16) static const Bf16 k_dummy_router[64]{};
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
    moe.prefill(mc, nn::MoePrefillArgs{.x = x, .out = out});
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

    for (weights::QuantFormat fmt :
         {weights::QuantFormat::fp8, weights::QuantFormat::q4_k, weights::QuantFormat::nvfp4}) {
        std::size_t alloc = 0;
        for (int g : grid) {
            alloc = std::max(alloc, measure_linear(g, 2048, 4096, fmt, sm120, paths));
        }
        const std::size_t peak_2047 = measure_linear(2047, 2048, 4096, fmt, sm120, paths);
        const std::size_t peak_2048 = measure_linear(2048, 2048, 4096, fmt, sm120, paths);
        if (fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::q4_k) {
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
    const std::array<weights::QuantFormat, 9> dense_fmts = {
        weights::QuantFormat::bf16,  weights::QuantFormat::fp8,   weights::QuantFormat::int8,
        weights::QuantFormat::q4_k,  weights::QuantFormat::q6_k,  weights::QuantFormat::iq4_xs,
        weights::QuantFormat::nvfp4, weights::QuantFormat::mxfp4, weights::QuantFormat::mxfp8,
    };
    const std::array<weights::QuantFormat, 7> expert_fmts = {
        weights::QuantFormat::bf16,  weights::QuantFormat::fp8,   weights::QuantFormat::int8,
        weights::QuantFormat::q4_k,  weights::QuantFormat::nvfp4, weights::QuantFormat::mxfp4,
        weights::QuantFormat::mxfp8,
    };

    for (const gpu::Facts& facts : archs) {
        for (int cap : caps) {
            const auto grid = nn::prefill_measure_grid(cap);
            for (weights::QuantFormat fmt : dense_fmts) {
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
            for (weights::QuantFormat fmt : {weights::QuantFormat::bf16, weights::QuantFormat::fp8,
                                             weights::QuantFormat::q6_k}) {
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
                for (weights::QuantFormat fmt : expert_fmts) {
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

void test_nvfp4_measure_null_data_parity_and_modes() {
    alignas(16) static const std::byte k_dummy_data[64]{};
    alignas(16) static const std::byte k_dummy_scales[64]{};
    alignas(16) static const std::byte k_dummy_swz[512]{};

    const std::array<gpu::Facts, 4> archs = {
        make_facts(8, 6, false),
        make_facts(8, 9, false),
        make_facts(12, 0, false),
        make_facts(12, 0, true),
    };
    gpu::Paths paths{};
    paths.dense_mma = gpu::DenseMmaPath::block_scaled_120a;

    struct Nvfp4Case {
        weights::ActConfig act;
        bool has_swz;
    };
    constexpr std::array<Nvfp4Case, 4> k_cases{{
        {{weights::ActMode::auto_pick, weights::ActMode::auto_pick, 2.0f}, false},
        {{weights::ActMode::auto_pick, weights::ActMode::auto_pick, 2.0f}, true},
        {{weights::ActMode::auto_pick, weights::ActMode::auto_pick, 0.0f}, false},
        {{weights::ActMode::a16, weights::ActMode::a16, 0.0f}, false},
    }};
    constexpr std::array<int, 9> k_ms{1, 8, 15, 16, 63, 64, 65, 131, 2047};

    auto run_measure = [&](const weights::Dense& w, int m, const gpu::Facts& facts) -> std::size_t {
        nn::Linear lin{};
        lin.w = w;
        lin.facts = &facts;
        lin.paths = &paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;
        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, m, w.cols},
                    nn::Tensor<__nv_bfloat16>{nullptr, m, w.rows});
        return mc.total_bytes();
    };

    const auto grid = nn::prefill_measure_grid(2048);
    for (const gpu::Facts& facts : archs) {
        for (const Nvfp4Case& tc : k_cases) {
            weights::Dense live{};
            live.data = k_dummy_data;
            live.scales = k_dummy_scales;
            live.swizzled_scales = tc.has_swz ? k_dummy_swz : nullptr;
            live.rows = 4096;
            live.cols = 2048;
            live.format = weights::QuantFormat::nvfp4;
            live.act = tc.act;
            weights::validate_dense(live);

            weights::Dense null_both = live;
            null_both.data = nullptr;
            null_both.scales = nullptr;
            SEPPIA_TEST_THROWS(weights::validate_dense(null_both), std::runtime_error);

            weights::Dense null_data_only = live;
            null_data_only.data = nullptr;
            SEPPIA_TEST_THROWS(weights::validate_dense(null_data_only), std::runtime_error);

            std::size_t grid_alloc = 0;
            for (int g : grid) {
                grid_alloc = std::max(grid_alloc, run_measure(live, g, facts));
            }
            for (int m : k_ms) {
                const std::size_t bytes_live = run_measure(live, m, facts);
                const std::size_t bytes_null_both = run_measure(null_both, m, facts);
                const std::size_t bytes_null_data = run_measure(null_data_only, m, facts);
                SEPPIA_TEST_EQ(bytes_null_both, bytes_live);
                SEPPIA_TEST_EQ(bytes_null_data, bytes_live);
                SEPPIA_TEST_CHECK(bytes_live <= grid_alloc);
            }
        }
    }
}

void test_packed_swiglu_mlp_measure_parity() {
    alignas(16) static const std::byte k_dummy_data[64]{};
    alignas(16) static const std::byte k_dummy_scales[64]{};

    const std::array<gpu::Facts, 4> archs = {
        make_facts(8, 6, false),
        make_facts(8, 9, false),
        make_facts(12, 0, false),
        make_facts(12, 0, true),
    };
    gpu::Paths paths{};
    paths.dense_mma = gpu::DenseMmaPath::block_scaled_120a;

    constexpr std::array<weights::QuantFormat, 5> k_fmts{
        weights::QuantFormat::nvfp4,
        weights::QuantFormat::mxfp8,
        weights::QuantFormat::mxfp8_block32,
        weights::QuantFormat::fp8_block,
        weights::QuantFormat::bf16,
    };
    constexpr std::array<int, 9> k_ms{1, 8, 9, 16, 32, 63, 64, 65, 128};
    const auto grid = nn::prefill_measure_grid(256);

    auto measure_mlp = [&](const nn::Mlp& mlp, int m) -> std::size_t {
        nn::Ctx mc = nn::Ctx::measure();
        mlp.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, m, mlp.in_features()},
                    nn::Tensor<__nv_bfloat16>{nullptr, m, mlp.out_features()});
        return mc.total_bytes();
    };

    for (const gpu::Facts& facts : archs) {
        for (weights::QuantFormat fmt : k_fmts) {
            const int hidden = (fmt == weights::QuantFormat::fp8_block) ? 512 : 48;
            const int in_cols = 1024;
            for (bool packed : {false, true}) {
                auto make_w = [&](int rows, int cols, weights::QuantFormat wfmt, bool null_data) {
                    weights::Dense w{};
                    w.data = null_data ? nullptr : k_dummy_data;
                    w.scales = (null_data || wfmt == weights::QuantFormat::bf16) ? nullptr
                                                                                 : k_dummy_scales;
                    w.rows = rows;
                    w.cols = cols;
                    w.format = wfmt;
                    return w;
                };
                auto make_mlp = [&](bool null_data) {
                    nn::Mlp mlp{};
                    if (packed) {
                        mlp.fc1.w = make_w(2 * hidden, in_cols, fmt, null_data);
                    } else {
                        mlp.fc1.w = make_w(hidden, in_cols, fmt, null_data);
                        mlp.up.w = make_w(hidden, in_cols, fmt, null_data);
                    }
                    mlp.fc2.w = make_w(in_cols, hidden, weights::QuantFormat::bf16, null_data);
                    mlp.fc1.facts = &facts;
                    mlp.fc1.paths = &paths;
                    mlp.up.facts = &facts;
                    mlp.up.paths = &paths;
                    mlp.fc2.facts = &facts;
                    mlp.fc2.paths = &paths;
                    mlp.act = Activation::swiglu;
                    return mlp;
                };
                const nn::Mlp live_mlp = make_mlp(false);
                const nn::Mlp null_mlp = make_mlp(true);

                std::size_t grid_alloc = 0;
                for (int g : grid) grid_alloc = std::max(grid_alloc, measure_mlp(live_mlp, g));
                for (int m : k_ms) {
                    const std::size_t live_b = measure_mlp(live_mlp, m);
                    const std::size_t null_b = measure_mlp(null_mlp, m);
                    SEPPIA_TEST_EQ(null_b, live_b);
                    SEPPIA_TEST_CHECK(live_b <= grid_alloc);
                    if (packed && (m == 8 || m == 16) && fmt != weights::QuantFormat::bf16) {
                        const auto pick_mlp = [&](const nn::Mlp& mlp) {
                            return nn::pick_mlp_path({.fc1_w = mlp.fc1.w,
                                                      .up_w = mlp.up.w,
                                                      .act = mlp.act,
                                                      .has_bias = mlp.fc1.has_bias() || mlp.up.has_bias(),
                                                      .act_clamp = mlp.act_clamp,
                                                      .hidden = mlp.hidden_features(),
                                                      .rows = m,
                                                      .facts = facts,
                                                      .paths = paths});
                        };
                        SEPPIA_TEST_EQ(pick_mlp(live_mlp),
                                       nn::SplitMlpPath::separate_linear_swiglu);
                        SEPPIA_TEST_EQ(pick_mlp(null_mlp),
                                       nn::SplitMlpPath::separate_linear_swiglu);
                    }
                }
            }
        }
    }

    gpu::Facts sm120a_188 = make_facts(12, 0, true);
    sm120a_188.sms = 188;
    auto make_mxfp8 = [](int r, int c, bool null_data, bool swizzled) {
        weights::Dense w{};
        w.data = null_data ? nullptr : k_dummy_data;
        w.scales = null_data ? nullptr : k_dummy_scales;
        w.swizzled_scales = swizzled ? k_dummy_scales : nullptr;
        w.rows = r;
        w.cols = c;
        w.format = weights::QuantFormat::mxfp8;
        return w;
    };
    {
        nn::Mlp lt_mlp{};
        lt_mlp.fc1.w = make_mxfp8(4096, 2048, false, true);
        lt_mlp.fc2.w = make_mxfp8(2048, 2048, false, true);
        lt_mlp.fc1.facts = &sm120a_188;
        lt_mlp.fc1.paths = &paths;
        lt_mlp.fc2.facts = &sm120a_188;
        lt_mlp.fc2.paths = &paths;
        lt_mlp.act = Activation::swiglu;
        SEPPIA_TEST_EQ(nn::pick_linear_path({lt_mlp.fc1.w, 32, sm120a_188, paths}),
                       nn::LinearPath::mx_mma);
        SEPPIA_TEST_EQ(nn::pick_linear_path({lt_mlp.fc1.w, 40, sm120a_188, paths}),
                       nn::LinearPath::mxfp8_lt);
        SEPPIA_TEST_EQ(nn::pick_mlp_path({.fc1_w = lt_mlp.fc1.w,
                                          .up_w = lt_mlp.up.w,
                                          .act = lt_mlp.act,
                                          .hidden = lt_mlp.hidden_features(),
                                          .rows = 40,
                                          .facts = sm120a_188,
                                          .paths = paths}),
                       nn::SplitMlpPath::separate_linear_swiglu);
    }
    for (bool packed : {false, true}) {
        auto make_wide_mlp = [&](bool null_data) {
            nn::Mlp mlp{};
            if (packed) {
                mlp.fc1.w = make_mxfp8(19968, 6656, null_data, true);
            } else {
                mlp.fc1.w = make_mxfp8(9984, 6656, null_data, true);
                mlp.up.w = make_mxfp8(9984, 6656, null_data, true);
            }
            mlp.fc2.w = make_mxfp8(6656, 9984, null_data, true);
            mlp.fc1.facts = &sm120a_188;
            mlp.fc1.paths = &paths;
            mlp.up.facts = &sm120a_188;
            mlp.up.paths = &paths;
            mlp.fc2.facts = &sm120a_188;
            mlp.fc2.paths = &paths;
            mlp.act = Activation::swiglu;
            return mlp;
        };
        const nn::Mlp live_mlp = make_wide_mlp(false);
        const nn::Mlp null_mlp = make_wide_mlp(true);
        SEPPIA_TEST_EQ(nn::pick_linear_path({live_mlp.fc1.w, 32, sm120a_188, paths}),
                       nn::LinearPath::mx_mma);
        SEPPIA_TEST_EQ(nn::pick_linear_path({live_mlp.fc1.w, 40, sm120a_188, paths}),
                       nn::LinearPath::block_gemm_120a);
        SEPPIA_TEST_EQ(nn::pick_mlp_path({.fc1_w = live_mlp.fc1.w,
                                          .up_w = live_mlp.up.w,
                                          .act = live_mlp.act,
                                          .hidden = live_mlp.hidden_features(),
                                          .rows = 40,
                                          .facts = sm120a_188,
                                          .paths = paths}),
                       nn::SplitMlpPath::separate_linear_swiglu);
        SEPPIA_TEST_EQ(nn::pick_mlp_path({.fc1_w = null_mlp.fc1.w,
                                          .up_w = null_mlp.up.w,
                                          .act = null_mlp.act,
                                          .hidden = null_mlp.hidden_features(),
                                          .rows = 40,
                                          .facts = sm120a_188,
                                          .paths = paths}),
                       nn::SplitMlpPath::separate_linear_swiglu);
        SEPPIA_TEST_EQ(measure_mlp(null_mlp, 40), measure_mlp(live_mlp, 40));
    }
}
#endif

}  // namespace

int main() {
    return seppia::test::run("nn_ctx_exactness_invariants", [] {
        test_prefill_measure_grid_host_invariants();
        test_step_key_bit_flip_mutation();
        test_ctx_measure_equals_execute_exact_scratch();
#ifdef SEPPIA_HAS_CUDA
        test_issue433_2047_spike_covered_by_grid();
        test_exhaustive_m_sweep_linear_moe_head();
        test_nvfp4_measure_null_data_parity_and_modes();
        test_packed_swiglu_mlp_measure_parity();
#endif
    });
}
