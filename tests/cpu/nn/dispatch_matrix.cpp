#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/pruned_unembed.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/weights.h"
#include "test_support.h"

#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "nn/dispatch.h"
#include "weights/tile_layout.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

struct GpuProfile {
    const char* name = "";
    gpu::Facts facts{};
    gpu::Paths paths{};
};

std::array<GpuProfile, 7> make_all7_gpu_profiles(int smem_optin_bytes = 101376) noexcept {
    auto make_one = [smem_optin_bytes](const char* name, int maj, int min, int sms, bool fp8,
                                       bool clusters, bool pdl, bool bsmma) {
        GpuProfile p{};
        p.name = name;
        p.facts.cc_major = maj;
        p.facts.cc_minor = min;
        p.facts.sms = sms;
        p.facts.smem_block_optin_bytes = smem_optin_bytes;
        p.facts.has_fp8 = fp8;
        p.facts.has_clusters = clusters;
        p.facts.has_pdl = pdl;
        p.facts.has_block_scaled_mma = bsmma;
        p.facts.has_l2_evict_first = true;
        p.paths.l2_evict_first = true;
        p.paths.pdl = pdl;
        p.paths.dense_mma =
            bsmma ? gpu::DenseMmaPath::block_scaled_120a : gpu::DenseMmaPath::bf16_dequant;
        p.paths.moe_mma =
            bsmma ? gpu::MoeMmaPath::block_scaled_120a : gpu::MoeMmaPath::bf16_dequant;
        return p;
    };
    return {{
        make_one("sm_80", 8, 0, 108, false, false, false, false),
        make_one("sm_86", 8, 6, 82, false, false, false, false),
        make_one("sm_87", 8, 7, 16, false, false, false, false),
        make_one("sm_89", 8, 9, 128, true, false, false, false),
        make_one("sm_120", 12, 0, 170, true, true, true, false),
        make_one("sm_120a", 12, 0, 170, true, true, true, true),
        make_one("sm_121", 12, 1, 48, true, true, true, true),
    }};
}

void test_sm120a_image_guard() {
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(80));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(86));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(87));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(89));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(90));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(130));
#if defined(SEPPIA_HAS_SM120F)
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(120));
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(121));
#elif defined(SEPPIA_HAS_SM120A)
#if defined(SEPPIA_HAS_SM120A_ARCH)
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(120));
#else
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(120));
#endif
#if defined(SEPPIA_HAS_SM121A_ARCH)
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(121));
#else
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(121));
#endif
#else
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(120));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(121));
#endif
}

void test_attn_dispatch_matrix() {
    using DP = kernels::attn::DecodePath;
    using PP = kernels::attn::PrefillPath;
    using DQ = kernels::attn::DispatchQuery;

    constexpr DQ k_ct_dec{
        .facts = {.cc_major = 8, .cc_minor = 0, .sms = 108},
        .paths = {.attn = gpu::AttnPath::cluster_reduce},
        .format = kv::Format::bf16,
        .shape = {},
        .tokens = 1,
        .window = 0,
    };
    static_assert(kernels::attn::pick_decode_path(k_ct_dec) == DP::m1_atomic);
    static_assert(kernels::attn::supports_decode(k_ct_dec));

    constexpr DQ k_ct_pf{
        .facts = {.cc_major = 8, .cc_minor = 0, .sms = 108},
        .paths = {.sliding_prefill = gpu::SlidingPrefillPath::split_1024_l2},
        .format = kv::Format::bf16,
        .shape = {},
        .tokens = 2048,
        .window = kernels::attn::k_window,
    };
    static_assert(kernels::attn::pick_prefill_path(k_ct_pf) == PP::std_sliding_split_1024);
    static_assert(kernels::attn::supports_prefill(k_ct_pf));

    const auto all7 = make_all7_gpu_profiles();
    std::array<int, 7> dec_hits{};
    std::array<int, 5> pf_hits{};

    for (const GpuProfile& gp : all7) {
        for (const auto& [fmt_name, fmt] : kv::k_format_names) {
            (void)fmt_name;
            for (int head_dim : {64, 128, 256}) {
                kernels::attn::Shape shape{};
                shape.head_dim = head_dim;
                for (int window : {0, kernels::attn::k_window}) {
                    for (gpu::AttnPath ap :
                         {gpu::AttnPath::atomic_reduce, gpu::AttnPath::cluster_reduce}) {
                        gpu::Paths paths = gp.paths;
                        paths.attn = ap;
                        for (int m : {1, 4, 8, 256}) {
                            const DQ q{gp.facts, paths, fmt, shape, m, window};
                            const DP p = kernels::attn::pick_decode_path(q);
                            SEPPIA_TEST_EQ(kernels::attn::supports_decode(q), p != DP::none);
                            ++dec_hits[static_cast<std::size_t>(p)];

                            if (!gp.facts.has_clusters) {
                                SEPPIA_TEST_CHECK(p != DP::m1_cluster);
                                SEPPIA_TEST_CHECK(p != DP::tc_cluster);
                            }
                            if (head_dim != 128 || m > kernels::attn::k_max_decode_m ||
                                (window != 0 && fmt != kv::Format::bf16)) {
                                SEPPIA_TEST_EQ(p, DP::none);
                            } else if (window == 0 && kv::is_sealed(fmt)) {
                                SEPPIA_TEST_EQ(p, DP::seal);
                            } else if (window == 0 && kv::is_low_bit(fmt)) {
                                SEPPIA_TEST_EQ(p, DP::low_bit);
                            } else if (m == 1) {
                                const DP want =
                                    (ap == gpu::AttnPath::cluster_reduce && gp.facts.has_clusters)
                                        ? DP::m1_cluster
                                        : DP::m1_atomic;
                                SEPPIA_TEST_EQ(p, want);
                            } else {
                                const DP want =
                                    (ap == gpu::AttnPath::cluster_reduce && gp.facts.has_clusters)
                                        ? DP::tc_cluster
                                        : DP::tc_atomic;
                                SEPPIA_TEST_EQ(p, want);
                            }
                        }
                    }

                    for (gpu::SlidingPrefillPath sp :
                         {gpu::SlidingPrefillPath::whole_chunk,
                          gpu::SlidingPrefillPath::split_1024_l2}) {
                        gpu::Paths paths = gp.paths;
                        paths.sliding_prefill = sp;
                        for (int tokens : {1, 4, 8, 256, 2048}) {
                            const DQ q{gp.facts, paths, fmt, shape, tokens, window};
                            const PP p = kernels::attn::pick_prefill_path(q);
                            SEPPIA_TEST_EQ(kernels::attn::supports_prefill(q), p != PP::none);
                            ++pf_hits[static_cast<std::size_t>(p)];

                            if (head_dim != 128 ||
                                (window > 0 && (kv::is_sealed(fmt) || kv::is_low_bit(fmt)))) {
                                SEPPIA_TEST_EQ(p, PP::none);
                            } else if (kv::is_sealed(fmt)) {
                                SEPPIA_TEST_EQ(p, PP::seal);
                            } else if (kv::is_low_bit(fmt)) {
                                SEPPIA_TEST_EQ(p, PP::low_bit);
                            } else if (window > 0 && sp == gpu::SlidingPrefillPath::split_1024_l2 &&
                                       tokens > 1024) {
                                SEPPIA_TEST_EQ(p, PP::std_sliding_split_1024);
                            } else {
                                SEPPIA_TEST_EQ(p, PP::std_whole);
                            }
                        }
                    }
                }
            }
        }
    }

    gpu::Facts sm75{};
    sm75.cc_major = 7;
    sm75.cc_minor = 5;
    sm75.sms = 68;
    const DQ pre_ampere{sm75, gpu::Paths{}, kv::Format::bf16, kernels::attn::Shape{}, 1, 0};
    SEPPIA_TEST_EQ(kernels::attn::pick_decode_path(pre_ampere), DP::none);
    SEPPIA_TEST_EQ(kernels::attn::pick_prefill_path(pre_ampere), PP::none);

    for (std::size_t i = 0; i < dec_hits.size(); ++i) {
        SEPPIA_TEST_CHECK(dec_hits[i] > 0);
    }
    for (std::size_t i = 0; i < pf_hits.size(); ++i) {
        SEPPIA_TEST_CHECK(pf_hits[i] > 0);
    }
}

void test_decode_paged_splitk_planner_and_dispatch() {
    namespace attn = kernels::attn;
    using K = attn::DecodePagedKernel;

    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 1, 128, attn::k_window), 1);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 1, 128, -1), 1);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(0, 1, 128, 0), 1);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(-1, 1, 128, 0), 1);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 0, 128, 0), 1);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, -4, 128, 0), 1);
    {
        attn::Shape bad{};
        bad.kv_heads = 0;
        SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 1, 128, 0, bad), 1);
        SEPPIA_TEST_EQ(attn::decode_paged_scratch_bytes(1, 8, bad), std::size_t{0});
    }
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 1, 82, 0), 21);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 1, 128, 0), 32);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 1, 170, 0), 43);
    SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 1, 188, 0), 47);

    for (int sms : {82, 128, 170, 188}) {
        for (int r = 1; r <= 128; ++r) {
            SEPPIA_TEST_EQ(attn::decode_paged_scratch_bytes(r, 1), std::size_t{0});
            SEPPIA_TEST_EQ(attn::decode_paged_scratch_bytes(r, 0), std::size_t{0});
            const int b_max = std::min(r, 64);
            int prev_b = attn::k_decode_paged_max_splits + 1;
            for (int b = 1; b <= b_max; ++b) {
                const int sp = attn::plan_decode_paged_splits(b, r, sms, 0);
                SEPPIA_TEST_CHECK(sp >= 1 && sp <= attn::k_decode_paged_max_splits);
                SEPPIA_TEST_CHECK(sp <= prev_b);
                prev_b = sp;
                if (b <= r - 1) {
                    const int sp_prev_r = attn::plan_decode_paged_splits(b, r - 1, sms, 0);
                    SEPPIA_TEST_CHECK(sp <= sp_prev_r);
                }
                const auto spec = attn::decode_paged_scratch_spec(r, sp);
                SEPPIA_TEST_CHECK(spec.total_bytes <= attn::k_decode_paged_max_scratch_bytes);
                SEPPIA_TEST_EQ(spec.total_bytes, attn::decode_paged_scratch_bytes(r, sp));
                SEPPIA_TEST_EQ(spec.total_bytes, attn::decode_paged_scratch_bytes_for(b, r, sms, 0));
                if (sp > 1) {
                    SEPPIA_TEST_EQ(spec.partials_offset_bytes, std::size_t{0});
                    SEPPIA_TEST_CHECK((spec.kv_cur_offset_bytes % 256u) == 0u);
                    SEPPIA_TEST_CHECK(spec.total_bytes > spec.kv_cur_offset_bytes);
                }
            }
        }
    }

    for (int splits : {1, 2, 4, 8, 16, 32, 64}) {
        for (int pos0 : {-16, -1, 0}) {
            const auto plan = attn::plan_decode_paged_active_splits(pos0, splits);
            SEPPIA_TEST_EQ(plan.eff_splits, 1);
            SEPPIA_TEST_EQ(plan.page_chunk, 0);
        }
        for (int pos0 = 1; pos0 <= 1024; ++pos0) {
            const auto plan = attn::plan_decode_paged_active_splits(pos0, splits);
            const int n_pages = (pos0 + 15) / 16;
            SEPPIA_TEST_CHECK(plan.eff_splits >= 1 && plan.eff_splits <= splits);
            SEPPIA_TEST_CHECK(plan.page_chunk >= 1);
            SEPPIA_TEST_CHECK((plan.eff_splits - 1) * plan.page_chunk < n_pages);
            SEPPIA_TEST_CHECK(n_pages <= plan.eff_splits * plan.page_chunk);
        }
    }

    for (int sms : {82, 128, 170, 188}) {
        for (int max_slots : {1, 4, 8, 16, 64}) {
            for (int max_rows : {1, 8, 16, 32, 48, 64, 96, 128}) {
                const auto pairs =
                    attn::plan_decode_paged_measure_pairs(max_slots, max_rows, sms);
                SEPPIA_TEST_CHECK(!pairs.empty());
                for (int r = 1; r <= max_rows; ++r) {
                    const int b_lim = std::min(max_slots, r);
                    for (int b = 1; b <= b_lim; ++b) {
                        const std::size_t need =
                            attn::decode_paged_scratch_bytes_for(b, r, sms, 0);
                        bool dominated = false;
                        for (const auto& pair : pairs) {
                            if (pair.rows >= r &&
                                attn::decode_paged_scratch_bytes_for(pair.bucket_slots, pair.rows,
                                                                     sms, 0) >= need) {
                                dominated = true;
                                break;
                            }
                        }
                        SEPPIA_TEST_CHECK(dominated);
                    }
                }
            }
        }
    }

    {
        const auto pairs_48 = attn::plan_decode_paged_measure_pairs(8, 48, 128);
        SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 40, 128, 0), 32);
        SEPPIA_TEST_EQ(attn::plan_decode_paged_splits(1, 48, 128, 0), 27);
        const std::size_t ws_40 = attn::decode_paged_scratch_bytes_for(1, 40, 128, 0);
        bool has_r40 = false;
        bool dominates_r40 = false;
        for (const auto& pair : pairs_48) {
            if (pair.bucket_slots == 1 && pair.rows == 40 && pair.is_spec) has_r40 = true;
            if (pair.rows >= 40 &&
                attn::decode_paged_scratch_bytes_for(pair.bucket_slots, pair.rows, 128, 0) >=
                    ws_40) {
                dominates_r40 = true;
            }
        }
        SEPPIA_TEST_CHECK(has_r40);
        SEPPIA_TEST_CHECK(dominates_r40);
    }

    std::array<int, static_cast<std::size_t>(K::lb_int8) + 1> kernel_hits{};
    const auto all7 = make_all7_gpu_profiles();
    for (const GpuProfile& gp : all7) {
        for (const auto& [fmt_name, fmt] : kv::k_format_names) {
            (void)fmt_name;
            for (int window : {-1, 0, attn::k_window}) {
                for (bool has_scratch : {false, true}) {
                    for (bool fact_l2 : {false, true}) {
                        for (bool path_l2 : {false, true}) {
                            for (bool fact_pdl : {false, true}) {
                                for (bool path_pdl : {false, true}) {
                                    gpu::Facts facts = gp.facts;
                                    facts.has_l2_evict_first = fact_l2;
                                    facts.has_pdl = fact_pdl;
                                    gpu::Paths paths = gp.paths;
                                    paths.l2_evict_first = path_l2;
                                    paths.pdl = path_pdl;

                                    const auto p = attn::pick_decode_paged_path(
                                        fmt, 1, 1, window, has_scratch, facts, paths);
                                    SEPPIA_TEST_EQ(
                                        attn::supports_decode_paged(fmt, 1, 1, window, has_scratch,
                                                                    facts, paths),
                                        p.kernel != K::none);
                                    ++kernel_hits[static_cast<std::size_t>(p.kernel)];

                                    if (window < 0 || (window > 0 && fmt != kv::Format::bf16)) {
                                        SEPPIA_TEST_EQ(p.kernel, K::none);
                                        SEPPIA_TEST_EQ(p.splits, 1);
                                        SEPPIA_TEST_CHECK(!p.l2_evict_first);
                                        SEPPIA_TEST_CHECK(!p.use_pdl);
                                    } else if (window > 0) {
                                        SEPPIA_TEST_EQ(p.kernel, K::sliding_bf16);
                                        SEPPIA_TEST_EQ(p.splits, 1);
                                        SEPPIA_TEST_CHECK(!p.l2_evict_first);
                                        SEPPIA_TEST_EQ(p.use_pdl, fact_pdl && path_pdl);
                                    } else {
                                        SEPPIA_TEST_CHECK(p.kernel != K::none);
                                        SEPPIA_TEST_CHECK(p.kernel != K::sliding_bf16);
                                        const int want_splits =
                                            has_scratch ? attn::plan_decode_paged_splits(
                                                              1, 1, facts.sms, 0)
                                                        : 1;
                                        SEPPIA_TEST_EQ(p.splits, want_splits);
                                        SEPPIA_TEST_EQ(p.l2_evict_first, fact_l2 && path_l2);
                                        SEPPIA_TEST_EQ(p.use_pdl, fact_pdl && path_pdl);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    {
        gpu::Facts sm75{};
        sm75.cc_major = 7;
        sm75.cc_minor = 5;
        sm75.sms = 68;
        SEPPIA_TEST_EQ(
            attn::pick_decode_paged_path(kv::Format::bf16, 1, 1, 0, true, sm75, gpu::Paths{})
                .kernel,
            K::none);
        attn::Shape bad_shape{};
        bad_shape.kv_heads = 4;
        SEPPIA_TEST_EQ(attn::pick_decode_paged_path(kv::Format::bf16, 1, 1, 0, true,
                                                    all7[3].facts, all7[3].paths, bad_shape)
                           .kernel,
                       K::none);
    }

    for (std::size_t i = 0; i < kernel_hits.size(); ++i) {
        SEPPIA_TEST_CHECK(kernel_hits[i] > 0);
    }
}

constexpr std::size_t k_sm80 = 0;
constexpr std::size_t k_sm86 = 1;
constexpr std::size_t k_sm89 = 2;
constexpr std::size_t k_sm120 = 3;
constexpr std::size_t k_sm120a_5090 = 4;
constexpr std::size_t k_sm120a_pro6000 = 5;

std::array<GpuProfile, 6> make_gpu_profiles(int smem_optin_bytes = 101376) noexcept {
    GpuProfile sm80{};
    sm80.name = "sm_80";
    sm80.facts.cc_major = 8;
    sm80.facts.cc_minor = 0;
    sm80.facts.sms = 108;
    sm80.facts.smem_block_optin_bytes = smem_optin_bytes;
    sm80.facts.has_l2_evict_first = true;
    sm80.paths.l2_evict_first = true;

    GpuProfile sm86{};
    sm86.name = "sm_86";
    sm86.facts.cc_major = 8;
    sm86.facts.cc_minor = 6;
    sm86.facts.sms = 82;
    sm86.facts.smem_block_optin_bytes = smem_optin_bytes;
    sm86.facts.has_l2_evict_first = true;
    sm86.paths.l2_evict_first = true;

    GpuProfile sm89{};
    sm89.name = "sm_89";
    sm89.facts.cc_major = 8;
    sm89.facts.cc_minor = 9;
    sm89.facts.sms = 128;
    sm89.facts.smem_block_optin_bytes = smem_optin_bytes;
    sm89.facts.has_fp8 = true;
    sm89.facts.has_l2_evict_first = true;
    sm89.paths.l2_evict_first = true;

    GpuProfile sm120{};
    sm120.name = "sm_120";
    sm120.facts.cc_major = 12;
    sm120.facts.cc_minor = 0;
    sm120.facts.sms = 170;
    sm120.facts.smem_block_optin_bytes = smem_optin_bytes;
    sm120.facts.has_fp8 = true;
    sm120.facts.has_clusters = true;
    sm120.facts.has_pdl = true;
    sm120.facts.has_l2_evict_first = true;
    sm120.paths.l2_evict_first = true;
    sm120.paths.pdl = true;

    GpuProfile sm120a_5090 = sm120;
    sm120a_5090.name = "sm_120a_5090";
    sm120a_5090.facts.has_block_scaled_mma = true;
    sm120a_5090.paths.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
    sm120a_5090.paths.moe_mma = gpu::MoeMmaPath::block_scaled_120a;

    GpuProfile sm120a_pro6000 = sm120a_5090;
    sm120a_pro6000.name = "sm_120a_pro6000";
    sm120a_pro6000.facts.sms = 188;

    return {sm80, sm86, sm89, sm120, sm120a_5090, sm120a_pro6000};
}

constexpr int linear_tier_rank(nn::LinearPath p) noexcept {
    switch (p) {
        case nn::LinearPath::bf16_dequant:    return 0;
        case nn::LinearPath::w8a8:            return 1;
        case nn::LinearPath::q8_tc:           return 1;
        case nn::LinearPath::small_gemm_q8:   return 2;
        case nn::LinearPath::fp8_dequant:     return 2;
        case nn::LinearPath::native_wide:     return 2;
        case nn::LinearPath::gemv:            return 2;
        case nn::LinearPath::fp8_a16:         return 2;
        case nn::LinearPath::native_fp8:      return 2;
        case nn::LinearPath::bf16_row1:       return 2;
        case nn::LinearPath::mx_mma:          return 3;
        case nn::LinearPath::block_gemm_120a: return 3;
        case nn::LinearPath::mxfp8_lt:        return 3;
        case nn::LinearPath::nvfp4_lt:        return 3;
    }
    return -1;
}

constexpr int moe_tier_rank(nn::PrefillGemmKind k) noexcept {
    switch (k) {
        case nn::PrefillGemmKind::bf16:       return 0;
        case nn::PrefillGemmKind::int8:       return 1;
        case nn::PrefillGemmKind::q8:         return 2;
        case nn::PrefillGemmKind::fp8:        return 3;
        case nn::PrefillGemmKind::mxfp8_120a: return 4;
        case nn::PrefillGemmKind::mxfp4_120a: return 4;
        case nn::PrefillGemmKind::nvfp4:      return 4;
    }
    return -1;
}

constexpr int mlp_tier_rank(nn::SplitMlpPath p, nn::LinearPath lin_p) noexcept {
    switch (p) {
        case nn::SplitMlpPath::separate_linear_swiglu: return linear_tier_rank(lin_p);
        case nn::SplitMlpPath::fused_mx_mma_pair:      return linear_tier_rank(nn::LinearPath::mx_mma);
    }
    return -1;
}

constexpr int head_tier_rank(nn::HeadPath p) noexcept {
    switch (p) {
        case nn::HeadPath::bf16_dequant:        return 0;
        case nn::HeadPath::gemv_strip:          return 1;
        case nn::HeadPath::small_gemm_q8_strip: return 2;
        case nn::HeadPath::mx_mma_strip:        return 3;
        case nn::HeadPath::gemv:                return 3;
        case nn::HeadPath::fp8_a16:             return 3;
        case nn::HeadPath::exl3_gemv:           return 3;
        case nn::HeadPath::mx_mma:              return 4;
        case nn::HeadPath::block_gemm_120a:     return 4;
        case nn::HeadPath::mxfp8_lt:            return 4;
    }
    return -1;
}

struct DummyBuffers {
    alignas(64) std::byte data[64]{};
    alignas(64) std::byte scales[64]{};
    alignas(64) std::byte zeros[64]{};
    alignas(64) std::byte swizzled[64]{};
};

weights::Dense make_dense_weight(const DummyBuffers& buf, weights::QuantFormat fmt,
                                 weights::DenseLayout layout, int rows, int cols,
                                 bool split_q8_scales = false) noexcept {
    weights::Dense w{};
    w.data = buf.data;
    w.rows = rows;
    w.cols = cols;
    w.format = fmt;
    w.layout = layout;
    if (layout == weights::DenseLayout::s8tc_16x32) return w;
    switch (fmt) {
        case weights::QuantFormat::fp8:
        case weights::QuantFormat::int8:
        case weights::QuantFormat::fp8_block:
        case weights::QuantFormat::nvfp4:
            w.scales = buf.scales;
            break;
        case weights::QuantFormat::int4:
            w.scales = buf.scales;
            w.group_elems = 128;
            break;
        case weights::QuantFormat::mxfp8:
            w.scales = buf.scales;
            w.swizzled_scales = buf.swizzled;
            break;
        case weights::QuantFormat::mxfp8_block32:
            w.scales = buf.scales;
            break;
        case weights::QuantFormat::exl3:
            w.scales = buf.scales;
            w.zeros = buf.zeros;
            w.group_elems = 128;
            w.exl3_bits = 4;
            w.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
            break;
        case weights::QuantFormat::q8_0:
            if (split_q8_scales) w.scales = buf.scales;
            break;
        default:
            break;
    }
    return w;
}

constexpr std::array<int, 22> k_ms{
    1, 2, 4, 8, 9, 12, 15, 16, 17, 32, 48, 49, 56, 63, 64, 65, 96, 128, 255, 256, 257, 2048};

constexpr std::array<std::pair<int, int>, 4> k_dense_shapes{{
    {2048, 2048},
    {4096, 4096},
    {24576, 4096},
    {151936, 4096},
}};

constexpr bool is_row_dequant_prefill_fmt(weights::QuantFormat fmt) noexcept {
    switch (fmt) {
        case weights::QuantFormat::q4_0:
        case weights::QuantFormat::q5_0:
        case weights::QuantFormat::q8_0:
        case weights::QuantFormat::q2_k:
        case weights::QuantFormat::q3_k:
        case weights::QuantFormat::q4_k:
        case weights::QuantFormat::q5_k:
        case weights::QuantFormat::q6_k:
        case weights::QuantFormat::iq4_nl:
        case weights::QuantFormat::iq4_xs:
        case weights::QuantFormat::mxfp4:
        case weights::QuantFormat::int4:
        case weights::QuantFormat::exl3:
            return true;
        default:
            return false;
    }
}

void test_linear_dispatch_matrix() {
    const DummyBuffers buf{};

    for (int smem_optin : {101376, 49152}) {
        const auto profiles = make_gpu_profiles(smem_optin);

        auto check_weight = [&](const weights::Dense& w, const char* tag) {
            for (int m : k_ms) {
                std::array<nn::LinearPath, 6> chosen{};
                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                    chosen[gi] = nn::pick_linear_path({.w = w,
                                                       .rows = m,
                                                       .facts = profiles[gi].facts,
                                                       .paths = profiles[gi].paths,
                                                       .prefer_a16_decode = true});
                }

                for (std::size_t i = 0; i < profiles.size(); ++i) {
                    for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                        const int ri = linear_tier_rank(chosen[i]);
                        const int rj = linear_tier_rank(chosen[j]);
                        if (rj < ri) {
                            std::cerr << "LINEAR MONOTONICITY VIOLATION: " << tag
                                      << " shape=(" << w.rows << "," << w.cols
                                      << ") smem=" << smem_optin << " m=" << m
                                      << " " << profiles[i].name << " rank=" << ri << " ("
                                      << static_cast<int>(chosen[i]) << ") > " << profiles[j].name
                                      << " rank=" << rj << " (" << static_cast<int>(chosen[j])
                                      << ")\n";
                            SEPPIA_TEST_CHECK(rj >= ri);
                        }
                    }
                }

                gpu::Paths aggressive = profiles[k_sm120].paths;
                aggressive.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
                const nn::LinearPath plain120 =
                    nn::pick_linear_path({.w = w,
                                          .rows = m,
                                          .facts = profiles[k_sm120].facts,
                                          .paths = aggressive,
                                          .prefer_a16_decode = true});
                SEPPIA_TEST_CHECK(plain120 != nn::LinearPath::block_gemm_120a);
                SEPPIA_TEST_CHECK(plain120 != nn::LinearPath::mxfp8_lt);
                SEPPIA_TEST_CHECK(plain120 != nn::LinearPath::nvfp4_lt);

                if (m <= kernels::dense::k_max_decode_m) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::LinearPath::bf16_dequant);
                    }
                }

                if (w.layout == weights::DenseLayout::s8tc_16x32 &&
                    m > kernels::dense::k_max_decode_m &&
                    m <= kernels::dense::k_small_gemm_max_m) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_EQ(chosen[gi], nn::LinearPath::small_gemm_q8);
                    }
                    weights::Dense w_null = w;
                    w_null.data = nullptr;
#ifdef SEPPIA_HAS_CUDA
                    SEPPIA_TEST_CHECK(kernels::dense::supports_small_gemm_q8(w_null, m));
#endif
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w_null,
                                                             .rows = m,
                                                             .facts = profiles[gi].facts,
                                                             .paths = profiles[gi].paths}),
                                       nn::LinearPath::small_gemm_q8);
                    }
                }

                if (m >= 9 && m <= 16) {
                    if (w.format == weights::QuantFormat::bf16 ||
                        w.format == weights::QuantFormat::int8 ||
                        w.format == weights::QuantFormat::fp8 ||
                        w.layout == weights::DenseLayout::s8tc_16x32) {
                        for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                            SEPPIA_TEST_CHECK(chosen[gi] != nn::LinearPath::bf16_dequant);
                        }
                    }
                    if (smem_optin == 101376 &&
                        ((w.format == weights::QuantFormat::nvfp4 &&
                          w.act.prefill == weights::ActMode::auto_pick) ||
                         w.format == weights::QuantFormat::mxfp8 ||
                         w.format == weights::QuantFormat::mxfp8_block32 ||
                         w.format == weights::QuantFormat::fp8_block)) {
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_5090] != nn::LinearPath::bf16_dequant);
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_pro6000] != nn::LinearPath::bf16_dequant);
                    }
                    if (smem_optin < 67584) {
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_5090] != nn::LinearPath::block_gemm_120a);
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_pro6000] !=
                                          nn::LinearPath::block_gemm_120a);
                    }
                }

                if (w.format == weights::QuantFormat::q8_0 &&
                    w.layout == weights::DenseLayout::row_major && m >= 49 && m <= 63) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_EQ(chosen[gi], nn::LinearPath::q8_tc);
                    }
                }
                if (w.format == weights::QuantFormat::int8 &&
                    w.layout == weights::DenseLayout::row_major && m >= 33 && m <= 63) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_EQ(chosen[gi], nn::LinearPath::w8a8);
                    }
                }
                if (w.format == weights::QuantFormat::exl3 && m >= 16 && m <= 48) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_EQ(chosen[gi], nn::LinearPath::gemv);
                    }
                }
                if (w.format == weights::QuantFormat::q4_k &&
                    w.layout == weights::DenseLayout::row_major && m >= 16 && m <= 48) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::LinearPath::gemv);
                    }
                }

                if (m >= 64) {
                    if (w.format == weights::QuantFormat::fp8 ||
                        is_row_dequant_prefill_fmt(w.format)) {
                        for (std::size_t gi = k_sm89; gi < profiles.size(); ++gi) {
                            SEPPIA_TEST_CHECK(chosen[gi] != nn::LinearPath::bf16_dequant);
                        }
                    }
                    if (w.format == weights::QuantFormat::q8_0 &&
                        w.layout == weights::DenseLayout::row_major) {
                        SEPPIA_TEST_EQ(chosen[k_sm80], nn::LinearPath::q8_tc);
                        SEPPIA_TEST_EQ(chosen[k_sm86], nn::LinearPath::q8_tc);
                    }
                    if (m >= 128 &&
                        (w.format == weights::QuantFormat::int8 ||
                         is_row_dequant_prefill_fmt(w.format))) {
                        SEPPIA_TEST_CHECK(chosen[k_sm80] != nn::LinearPath::bf16_dequant);
                        SEPPIA_TEST_CHECK(chosen[k_sm86] != nn::LinearPath::bf16_dequant);
                    }
                    if (smem_optin == 101376 &&
                        ((w.format == weights::QuantFormat::nvfp4 &&
                          w.act.prefill == weights::ActMode::auto_pick) ||
                         w.format == weights::QuantFormat::mxfp8 ||
                         w.format == weights::QuantFormat::mxfp8_block32 ||
                         w.format == weights::QuantFormat::fp8_block)) {
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_5090] != nn::LinearPath::bf16_dequant);
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_pro6000] != nn::LinearPath::bf16_dequant);
                    }
                    if (smem_optin < 67584) {
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_5090] != nn::LinearPath::block_gemm_120a);
                        SEPPIA_TEST_CHECK(chosen[k_sm120a_pro6000] !=
                                          nn::LinearPath::block_gemm_120a);
                    }
                }
            }
        };

        for (const auto& [fmt_sv, fmt] : weights::k_quant_format_names) {
            if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
            const std::string fmt_name(fmt_sv);
            for (const auto& [rows, cols] : k_dense_shapes) {
                check_weight(
                    make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols),
                    (fmt_name + "/row_major").c_str());
                if (fmt == weights::QuantFormat::q8_0) {
                    check_weight(make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows,
                                                   cols, true),
                                 "q8_0/row_major_split");
                }
                if (fmt == weights::QuantFormat::nvfp4) {
                    weights::Dense nv_lt =
                        make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols);
                    nv_lt.act.scale = 2.0f;
                    check_weight(nv_lt, "nvfp4/act_scale");

                    weights::Dense nv_a16 =
                        make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols);
                    nv_a16.act.decode = weights::ActMode::a16;
                    nv_a16.act.prefill = weights::ActMode::a16;
                    check_weight(nv_a16, "nvfp4/a16_only");

                    for (int m : k_ms) {
                        if (m <= kernels::dense::k_max_batch_decode_m) {
                            SEPPIA_TEST_EQ(nn::pick_linear_path(
                                               {.w = nv_lt,
                                                .rows = m,
                                                .facts = profiles[k_sm120a_5090].facts,
                                                .paths = profiles[k_sm120a_5090].paths,
                                                .prefer_a16_decode = true}),
                                           nn::LinearPath::mx_mma);
                            SEPPIA_TEST_EQ(nn::pick_linear_path(
                                               {.w = nv_lt,
                                                .rows = m,
                                                .facts = profiles[k_sm120a_pro6000].facts,
                                                .paths = profiles[k_sm120a_pro6000].paths,
                                                .prefer_a16_decode = true}),
                                           nn::LinearPath::mx_mma);
                        }
                        if (m >= 64) {
                            SEPPIA_TEST_EQ(nn::pick_linear_path(
                                               {.w = nv_lt,
                                                .rows = m,
                                                .facts = profiles[k_sm120a_5090].facts,
                                                .paths = profiles[k_sm120a_5090].paths}),
                                           nn::LinearPath::nvfp4_lt);
                            if (smem_optin == 101376) {
                                SEPPIA_TEST_EQ(
                                    nn::pick_linear_path(
                                        {.w = nv_lt,
                                         .rows = m,
                                         .facts = profiles[k_sm120a_5090].facts,
                                         .paths = profiles[k_sm120a_5090].paths,
                                         .allow_block_scaled_lt = false}),
                                    nn::LinearPath::block_gemm_120a);
                            } else {
                                SEPPIA_TEST_EQ(
                                    nn::pick_linear_path(
                                        {.w = nv_lt,
                                         .rows = m,
                                         .facts = profiles[k_sm120a_5090].facts,
                                         .paths = profiles[k_sm120a_5090].paths,
                                         .allow_block_scaled_lt = false}),
                                    nn::LinearPath::fp8_dequant);
                            }
                            for (std::size_t gi = k_sm89; gi < profiles.size(); ++gi) {
                                SEPPIA_TEST_EQ(nn::pick_linear_path({.w = nv_a16,
                                                                     .rows = m,
                                                                     .facts = profiles[gi].facts,
                                                                     .paths = profiles[gi].paths}),
                                               nn::LinearPath::fp8_dequant);
                            }
                            if (m >= 128) {
                                SEPPIA_TEST_EQ(nn::pick_linear_path(
                                                   {.w = nv_a16,
                                                    .rows = m,
                                                    .facts = profiles[k_sm80].facts,
                                                    .paths = profiles[k_sm80].paths}),
                                               nn::LinearPath::w8a8);
                                SEPPIA_TEST_EQ(nn::pick_linear_path(
                                                   {.w = nv_a16,
                                                    .rows = m,
                                                    .facts = profiles[k_sm86].facts,
                                                    .paths = profiles[k_sm86].paths}),
                                               nn::LinearPath::w8a8);
                            }
                        }
                        for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                            const nn::LinearPath p =
                                nn::pick_linear_path({.w = nv_a16,
                                                      .rows = m,
                                                      .facts = profiles[gi].facts,
                                                      .paths = profiles[gi].paths});
                            SEPPIA_TEST_CHECK(p != nn::LinearPath::block_gemm_120a);
                            SEPPIA_TEST_CHECK(p != nn::LinearPath::nvfp4_lt);
                        }
                    }
                }
                if (weights::s8tc_supports_format(fmt)) {
                    check_weight(
                        make_dense_weight(buf, fmt, weights::DenseLayout::s8tc_16x32, rows, cols),
                        (fmt_name + "/s8tc_16x32").c_str());
                }
            }
        }
    }

#ifdef SEPPIA_HAS_CUDA
    for (weights::QuantFormat fmt :
         {weights::QuantFormat::bf16, weights::QuantFormat::int8, weights::QuantFormat::fp8}) {
        for (int cols : {256, 6656, 19968}) {
            const weights::Dense w =
                make_dense_weight(buf, fmt, weights::DenseLayout::row_major, 4096, cols);
            SEPPIA_TEST_CHECK(kernels::dense::supports_gemv(w, 1));
            SEPPIA_TEST_CHECK(kernels::dense::supports_gemv(w, 8));
            weights::Dense w_null = w;
            w_null.data = nullptr;
            SEPPIA_TEST_CHECK(kernels::dense::supports_gemv(w_null, 1));
            weights::Dense w_mis = w;
            w_mis.data = buf.data + 2;
            SEPPIA_TEST_CHECK(!kernels::dense::supports_gemv(w_mis, 1));
        }
        for (int bad_cols : {128, 384, 6528}) {
            const weights::Dense w =
                make_dense_weight(buf, fmt, weights::DenseLayout::row_major, 4096, bad_cols);
            SEPPIA_TEST_CHECK(!kernels::dense::supports_gemv(w, 1));
        }
    }
#endif
}

void test_moe_prefill_dispatch_matrix() {
    struct LayoutAct {
        weights::GateUpLayout layout;
        Activation act;
        const char* name;
    };
    constexpr std::array<LayoutAct, 5> k_layouts{{
        {weights::GateUpLayout::interleaved, Activation::swiglu, "interleaved"},
        {weights::GateUpLayout::split, Activation::swiglu, "split"},
        {weights::GateUpLayout::interleaved, Activation::swiglu7, "interleaved_swiglu7"},
        {weights::GateUpLayout::split, Activation::swiglu7, "split_swiglu7"},
        {weights::GateUpLayout::nongated, Activation::squared_relu_tanh, "nongated"},
    }};

    constexpr std::array<std::pair<int, int>, 3> k_moe_shapes{{
        {2048, 2048},
        {4096, 1536},
        {2304, 768},
    }};

    for (int smem_optin : {101376, 49152}) {
        const auto profiles = make_gpu_profiles(smem_optin);
        for (const auto& [fmt_sv, fmt] : weights::k_quant_format_names) {
            if (!weights::has_cap(fmt, weights::QuantCap::expert)) continue;
            const std::string fmt_name(fmt_sv);
            for (const auto& la : k_layouts) {
                for (const auto& [hidden, inter] : k_moe_shapes) {
                    kernels::moe::Shape shape{};
                    shape.hidden = hidden;
                    shape.inter = inter;
                    shape.experts = 128;
                    shape.top_k = 8;
                    shape.act = la.act;

                    for (bool is_gate_up : {true, false}) {
                        for (int tokens : k_ms) {
                            std::array<nn::PrefillGemmKind, 6> chosen{};
                            for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                                const auto pol =
                                    nn::moe_launch_config(profiles[gi].facts, profiles[gi].paths);
                                chosen[gi] = nn::pick_moe_path({.format = fmt,
                                                                .layout = la.layout,
                                                                .is_gate_up = is_gate_up,
                                                                .rows = tokens,
                                                                .launch = pol,
                                                                .shape = shape});
                            }

                            for (std::size_t i = 0; i < profiles.size(); ++i) {
                                for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                                    const int ri = moe_tier_rank(chosen[i]);
                                    const int rj = moe_tier_rank(chosen[j]);
                                    if (rj < ri) {
                                        std::cerr << "MOE MONOTONICITY VIOLATION: " << fmt_name
                                                  << "/" << la.name
                                                  << (is_gate_up ? "/up" : "/down")
                                                  << " shape=(" << hidden << "," << inter
                                                  << ") smem=" << smem_optin
                                                  << " tokens=" << tokens << " "
                                                  << profiles[i].name << " rank=" << ri << " ("
                                                  << static_cast<int>(chosen[i]) << ") > "
                                                  << profiles[j].name << " rank=" << rj << " ("
                                                  << static_cast<int>(chosen[j]) << ")\n";
                                        SEPPIA_TEST_CHECK(rj >= ri);
                                    }
                                }
                            }

                            gpu::Paths aggressive = profiles[k_sm120].paths;
                            aggressive.moe_mma = gpu::MoeMmaPath::block_scaled_120a;
                            const auto plain_pol =
                                nn::moe_launch_config(profiles[k_sm120].facts, aggressive);
                            const nn::PrefillGemmKind plain120 =
                                nn::pick_moe_path({.format = fmt,
                                                   .layout = la.layout,
                                                   .is_gate_up = is_gate_up,
                                                   .rows = tokens,
                                                   .launch = plain_pol,
                                                   .shape = shape});
                            SEPPIA_TEST_CHECK(plain120 != nn::PrefillGemmKind::nvfp4);
                            SEPPIA_TEST_CHECK(plain120 != nn::PrefillGemmKind::mxfp4_120a);
                            SEPPIA_TEST_CHECK(plain120 != nn::PrefillGemmKind::mxfp8_120a);

                            if (smem_optin == 101376 &&
                                la.layout == weights::GateUpLayout::interleaved &&
                                (fmt == weights::QuantFormat::nvfp4 ||
                                 (fmt == weights::QuantFormat::mxfp8 &&
                                  (is_gate_up ? hidden : inter) <= 2304))) {
                                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                                    SEPPIA_TEST_CHECK(chosen[gi] != nn::PrefillGemmKind::bf16);
                                }
                            }
                            if (smem_optin == 101376 && fmt == weights::QuantFormat::mxfp4 &&
                                (hidden % 128) == 0 && (inter % 128) == 0) {
                                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                                    SEPPIA_TEST_CHECK(chosen[gi] != nn::PrefillGemmKind::bf16);
                                }
                            }
                            if (smem_optin == 101376 &&
                                la.layout == weights::GateUpLayout::split &&
                                fmt == weights::QuantFormat::fp8_block) {
                                for (std::size_t gi = k_sm89; gi < profiles.size(); ++gi) {
                                    SEPPIA_TEST_CHECK(chosen[gi] != nn::PrefillGemmKind::bf16);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_split_mlp_dispatch_matrix() {
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();

    constexpr std::array<std::pair<int, int>, 4> k_mlp_shapes{{
        {2048, 2048},
        {4096, 4096},
        {9984, 6656},
        {24576, 4096},
    }};

    for (const auto& [fmt_sv, fmt] : weights::k_quant_format_names) {
            if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
        const std::string fmt_name(fmt_sv);
        for (const auto& [hidden, in_cols] : k_mlp_shapes) {
            for (bool packed : {false, true}) {
                weights::Dense fc1_w{};
                weights::Dense up_w{};
                if (packed) {
                    fc1_w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major,
                                              2 * hidden, in_cols);
                } else {
                    fc1_w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, hidden,
                                              in_cols);
                    up_w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, hidden,
                                             in_cols);
                }
                const Activation mlp_act = Activation::swiglu;

                for (int m : k_ms) {
                    std::array<nn::SplitMlpPath, 6> chosen{};
                    std::array<nn::LinearPath, 6> lin_chosen{};
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        chosen[gi] = nn::pick_mlp_path({.fc1_w = fc1_w,
                                                        .up_w = up_w,
                                                        .act = mlp_act,
                                                        .has_bias = false,
                                                        .act_clamp = 0.0f,
                                                        .hidden = hidden,
                                                        .rows = m,
                                                        .facts = profiles[gi].facts,
                                                        .paths = profiles[gi].paths,
                                                        .prefer_a16_decode = true});
                        lin_chosen[gi] = nn::pick_linear_path({.w = fc1_w,
                                                               .rows = m,
                                                               .facts = profiles[gi].facts,
                                                               .paths = profiles[gi].paths,
                                                               .prefer_a16_decode = true});
                    }

                    for (std::size_t i = 0; i < profiles.size(); ++i) {
                        for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                            const int ri = mlp_tier_rank(chosen[i], lin_chosen[i]);
                            const int rj = mlp_tier_rank(chosen[j], lin_chosen[j]);
                            if (rj < ri) {
                                std::cerr << "MLP MONOTONICITY VIOLATION: " << fmt_name
                                          << (packed ? "/packed" : "/split") << " shape=(" << hidden
                                          << "," << in_cols << ") m=" << m << " "
                                          << profiles[i].name << " rank=" << ri << " > "
                                          << profiles[j].name << " rank=" << rj << "\n";
                                SEPPIA_TEST_CHECK(rj >= ri);
                            }
                        }
                    }

                    const bool is_mx_fmt =
                        fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::mxfp8 ||
                        fmt == weights::QuantFormat::mxfp8_block32 ||
                        fmt == weights::QuantFormat::fp8_block;
                    if (is_mx_fmt) {
                        for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                            const bool want_fused =
                                m >= 1 && m <= kernels::dense::k_mx_mma_max_m &&
                                lin_chosen[gi] == nn::LinearPath::mx_mma &&
                                (!packed || m == 1 || m > 16);
                            SEPPIA_TEST_EQ(chosen[gi],
                                           want_fused ? nn::SplitMlpPath::fused_mx_mma_pair
                                                      : nn::SplitMlpPath::separate_linear_swiglu);
                        }
                        if (packed && fmt == weights::QuantFormat::mxfp8 && hidden == 2048 &&
                            m == 32) {
                            SEPPIA_TEST_EQ(lin_chosen[k_sm120a_5090], nn::LinearPath::mx_mma);
                            SEPPIA_TEST_EQ(lin_chosen[k_sm120a_pro6000], nn::LinearPath::mx_mma);
                        }
                        if (packed && fmt == weights::QuantFormat::mxfp8 && hidden == 2048 &&
                            m == 64) {
                            SEPPIA_TEST_EQ(lin_chosen[k_sm120a_5090], nn::LinearPath::mxfp8_lt);
                            SEPPIA_TEST_EQ(lin_chosen[k_sm120a_pro6000], nn::LinearPath::mxfp8_lt);
                            SEPPIA_TEST_EQ(chosen[k_sm120a_5090],
                                           nn::SplitMlpPath::separate_linear_swiglu);
                            SEPPIA_TEST_EQ(chosen[k_sm120a_pro6000],
                                           nn::SplitMlpPath::separate_linear_swiglu);
                        }
                        if (packed && fmt == weights::QuantFormat::mxfp8 && hidden == 9984 &&
                            m == 64) {
                            SEPPIA_TEST_EQ(lin_chosen[k_sm120a_5090],
                                           nn::LinearPath::block_gemm_120a);
                            SEPPIA_TEST_EQ(lin_chosen[k_sm120a_pro6000],
                                           nn::LinearPath::block_gemm_120a);
                            SEPPIA_TEST_EQ(chosen[k_sm120a_5090],
                                           nn::SplitMlpPath::separate_linear_swiglu);
                            SEPPIA_TEST_EQ(chosen[k_sm120a_pro6000],
                                           nn::SplitMlpPath::separate_linear_swiglu);
                        }
                        if (packed && (m == 2 || m == 4 || m == 8 || m == 16)) {
                            for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                                SEPPIA_TEST_EQ(chosen[gi],
                                               nn::SplitMlpPath::separate_linear_swiglu);
                            }
                        }
                    }
                }
                if (packed && fmt == weights::QuantFormat::nvfp4) {
                    SEPPIA_TEST_EQ(nn::pick_mlp_path({.fc1_w = fc1_w,
                                                      .up_w = up_w,
                                                      .act = mlp_act,
                                                      .has_bias = false,
                                                      .act_clamp = 0.0f,
                                                      .hidden = hidden,
                                                      .rows = 1,
                                                      .facts = profiles[k_sm89].facts,
                                                      .paths = profiles[k_sm89].paths}),
                                   nn::SplitMlpPath::fused_mx_mma_pair);
                    SEPPIA_TEST_EQ(nn::pick_mlp_path({.fc1_w = fc1_w,
                                                      .up_w = up_w,
                                                      .act = mlp_act,
                                                      .has_bias = false,
                                                      .act_clamp = 8.0f,
                                                      .hidden = hidden,
                                                      .rows = 1,
                                                      .facts = profiles[k_sm89].facts,
                                                      .paths = profiles[k_sm89].paths}),
                                   nn::SplitMlpPath::separate_linear_swiglu);
                }
            }
        }
    }
}

void test_head_dispatch_matrix() {
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();

    constexpr std::array<std::pair<int, int>, 2> k_head_shapes{{
        {151936, 4096},
        {151936, 2304},
    }};

    for (const auto& [fmt_sv, fmt] : weights::k_quant_format_names) {
            if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
        const std::string fmt_name(fmt_sv);
        for (const auto& [vocab, cols] : k_head_shapes) {
            if (fmt == weights::QuantFormat::exl3 && (vocab % 128 != 0 || cols % 128 != 0)) {
                continue;
            }
            const auto w =
                make_dense_weight(buf, fmt, weights::DenseLayout::row_major, vocab, cols);
            for (int m : k_ms) {
                std::array<nn::HeadPath, 6> chosen{};
                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                    chosen[gi] = nn::pick_head_path({.w = w,
                                                     .rows = m,
                                                     .facts = profiles[gi].facts,
                                                     .paths = profiles[gi].paths,
                                                     .allow_mxfp8_lt = true});
                }

                for (std::size_t i = 0; i < profiles.size(); ++i) {
                    for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                        const int ri = head_tier_rank(chosen[i]);
                        const int rj = head_tier_rank(chosen[j]);
                        if (rj < ri) {
                            std::cerr << "HEAD MONOTONICITY VIOLATION: " << fmt_name
                                      << " shape=(" << vocab << "," << cols << ") m=" << m
                                      << " " << profiles[i].name << " rank=" << ri << " > "
                                      << profiles[j].name << " rank=" << rj << "\n";
                            SEPPIA_TEST_CHECK(rj >= ri);
                        }
                    }
                }

                gpu::Paths aggressive = profiles[k_sm120].paths;
                aggressive.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
                const nn::HeadPath plain120 = nn::pick_head_path({.w = w,
                                                                  .rows = m,
                                                                  .facts = profiles[k_sm120].facts,
                                                                  .paths = aggressive,
                                                                  .allow_mxfp8_lt = true});
                SEPPIA_TEST_CHECK(plain120 != nn::HeadPath::block_gemm_120a);
                SEPPIA_TEST_CHECK(plain120 != nn::HeadPath::mxfp8_lt);

                if (m <= kernels::dense::k_max_decode_m) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::HeadPath::bf16_dequant);
                    }
                } else if (m > kernels::dense::k_mx_mma_max_m) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::HeadPath::mx_mma);
                    }
                }
#ifdef SEPPIA_HAS_CUDA
                if (fmt != weights::QuantFormat::bf16 && m <= 128 &&
                    (kernels::dense::supports_gemv(w, 1) ||
                     kernels::dense::supports_small_gemm_q8(w, 1))) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::HeadPath::bf16_dequant);
                    }
                }
#endif
            }
        }
    }
}

struct HitCell {
    int hits = 0;
    std::string example{};
};

const char* linear_path_name(nn::LinearPath p) noexcept {
    switch (p) {
        case nn::LinearPath::bf16_row1:       return "bf16_row1";
        case nn::LinearPath::mxfp8_lt:        return "mxfp8_lt";
        case nn::LinearPath::nvfp4_lt:        return "nvfp4_lt";
        case nn::LinearPath::block_gemm_120a: return "block_gemm_120a";
        case nn::LinearPath::mx_mma:          return "mx_mma";
        case nn::LinearPath::fp8_a16:         return "fp8_a16";
        case nn::LinearPath::gemv:            return "gemv";
        case nn::LinearPath::native_fp8:      return "native_fp8";
        case nn::LinearPath::native_wide:     return "native_wide";
        case nn::LinearPath::fp8_dequant:     return "fp8_dequant";
        case nn::LinearPath::q8_tc:           return "q8_tc";
        case nn::LinearPath::w8a8:            return "w8a8";
        case nn::LinearPath::small_gemm_q8:   return "small_gemm_q8";
        case nn::LinearPath::bf16_dequant:    return "bf16_dequant";
    }
    return "unknown";
}

#ifdef SEPPIA_HAS_SM120A
const char* block_gemm_120a_path_name(kernels::dense::BlockGemm120aPath p) noexcept {
    switch (p) {
        case kernels::dense::BlockGemm120aPath::none:          return "none";
        case kernels::dense::BlockGemm120aPath::nvfp4_tile32:  return "nvfp4_tile32";
        case kernels::dense::BlockGemm120aPath::nvfp4_tile128: return "nvfp4_tile128";
        case kernels::dense::BlockGemm120aPath::mxfp8_tile32:  return "mxfp8_tile32";
        case kernels::dense::BlockGemm120aPath::mxfp8_tile128: return "mxfp8_tile128";
    }
    return "unknown";
}
#endif

#ifdef SEPPIA_HAS_CUDA
const char* mx_mma_path_name(kernels::dense::MxMmaPath p) noexcept {
    switch (p) {
        case kernels::dense::MxMmaPath::none:        return "none";
        case kernels::dense::MxMmaPath::gemv_m1:     return "gemv_m1";
        case kernels::dense::MxMmaPath::narrow:      return "narrow";
        case kernels::dense::MxMmaPath::ksplit_mma:  return "ksplit_mma";
        case kernels::dense::MxMmaPath::fallback_m8: return "fallback_m8";
    }
    return "unknown";
}

const char* s8tc_path_name(kernels::dense::S8tcPath p) noexcept {
    switch (p) {
        case kernels::dense::S8tcPath::none:          return "none";
        case kernels::dense::S8tcPath::splitk_bt1_m1: return "splitk_bt1_m1";
        case kernels::dense::S8tcPath::splitk_bt1:    return "splitk_bt1";
        case kernels::dense::S8tcPath::splitk_bt2:    return "splitk_bt2";
        case kernels::dense::S8tcPath::splitk_bt3:    return "splitk_bt3";
        case kernels::dense::S8tcPath::splitk_bt4:    return "splitk_bt4";
        case kernels::dense::S8tcPath::bt1:           return "bt1";
        case kernels::dense::S8tcPath::bt2:           return "bt2";
        case kernels::dense::S8tcPath::bt3:           return "bt3";
        case kernels::dense::S8tcPath::bt4:           return "bt4";
    }
    return "unknown";
}

const char* moe_up_path_name(kernels::moe::UpPath p) noexcept {
    switch (p) {
        case kernels::moe::UpPath::s8tc:         return "s8tc";
        case kernels::moe::UpPath::nvfp4_bf16tc: return "nvfp4_bf16tc";
        case kernels::moe::UpPath::mxfp4_decode: return "mxfp4_decode";
        case kernels::moe::UpPath::iq_dp4a:      return "iq_dp4a";
        case kernels::moe::UpPath::fast_tile:    return "fast_tile";
        case kernels::moe::UpPath::runtime:      return "runtime";
    }
    return "unknown";
}

const char* moe_down_path_name(kernels::moe::DownPath p) noexcept {
    switch (p) {
        case kernels::moe::DownPath::s8tc:         return "s8tc";
        case kernels::moe::DownPath::nvfp4_bf16tc: return "nvfp4_bf16tc";
        case kernels::moe::DownPath::mxfp4_decode: return "mxfp4_decode";
        case kernels::moe::DownPath::iq_dp4a:      return "iq_dp4a";
        case kernels::moe::DownPath::fast_tile:    return "fast_tile";
        case kernels::moe::DownPath::runtime:      return "runtime";
    }
    return "unknown";
}
#endif

template <class PathEnum, class FmtEnum, class PathNameFn, class FmtNameFn>
int verify_reachability_2d(const char* router_name,
                           const std::map<std::pair<PathEnum, FmtEnum>, HitCell>& hits,
                           const std::vector<std::pair<PathEnum, FmtEnum>>& expected,
                           PathNameFn path_name, FmtNameFn fmt_name) {
    int dead = 0;
    for (const auto& cell : expected) {
        const auto it = hits.find(cell);
        const int count = (it != hits.end()) ? it->second.hits : 0;
        const char* ex = (it != hits.end() && count > 0) ? it->second.example.c_str() : "<NONE>";
        const std::string_view fname = fmt_name(cell.second);
        std::printf("[reach2d] router=%-16s path=%-17s fmt=%-*.*s hits=%-5d example=%s%s\n",
                    router_name, path_name(cell.first), 13, static_cast<int>(fname.size()),
                    fname.data(), count, ex, count == 0 ? "  <-- DEAD (0 HITS)" : "");
        if (count == 0) ++dead;
    }
    return dead;
}

int audit_linear_reachability_2d() {
    using P = nn::LinearPath;
    using F = weights::QuantFormat;
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();
    constexpr std::array<std::pair<int, int>, 5> k_shapes{{
        {1, 2048},
        {2048, 2048},
        {4096, 4096},
        {24576, 4096},
        {151936, 4096},
    }};
    std::map<std::pair<P, F>, HitCell> hits;

    auto record = [&](const weights::Dense& w, int m, const GpuProfile& gp) {
        const P p = nn::pick_linear_path({.w = w, .rows = m, .facts = gp.facts, .paths = gp.paths});
        auto& cell = hits[{p, w.format}];
        if (cell.hits == 0) {
            cell.example = std::string(gp.name) + " (" + std::to_string(w.rows) + "x" +
                           std::to_string(w.cols) + ") m=" + std::to_string(m);
        }
        ++cell.hits;
    };

    for (const auto& [fmt_sv, fmt] : weights::k_quant_format_names) {
            if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
        (void)fmt_sv;
        for (const auto& [rows, cols] : k_shapes) {
            if (rows == 1 && fmt != F::bf16) continue;
            const auto w_rm = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols);
            for (int m : k_ms) {
                for (const auto& gp : profiles) record(w_rm, m, gp);
            }
            if (rows > 1 && fmt == F::nvfp4) {
                weights::Dense w_lt = w_rm;
                w_lt.act.scale = 2.0f;
                weights::Dense w_a16 = w_rm;
                w_a16.act.decode = weights::ActMode::a16;
                w_a16.act.prefill = weights::ActMode::a16;
                for (int m : k_ms) {
                    for (const auto& gp : profiles) {
                        record(w_lt, m, gp);
                        record(w_a16, m, gp);
                    }
                }
            }
            if (rows > 1 && weights::s8tc_supports_format(fmt)) {
                const auto w_s8 =
                    make_dense_weight(buf, fmt, weights::DenseLayout::s8tc_16x32, rows, cols);
                for (int m : k_ms) {
                    for (const auto& gp : profiles) record(w_s8, m, gp);
                }
            }
        }
    }

    std::vector<std::pair<P, F>> expected{
        {P::bf16_row1, F::bf16},
        {P::mxfp8_lt, F::mxfp8},
        {P::nvfp4_lt, F::nvfp4},
        {P::mx_mma, F::nvfp4},
        {P::mx_mma, F::mxfp8},
        {P::mx_mma, F::mxfp8_block32},
        {P::mx_mma, F::fp8_block},
        {P::fp8_a16, F::fp8},
        {P::gemv, F::bf16},
        {P::gemv, F::int8},
        {P::gemv, F::q8_0},
        {P::gemv, F::q4_k},
        {P::native_fp8, F::fp8},
        {P::native_wide, F::bf16},
        {P::native_wide, F::int8},
        {P::fp8_dequant, F::q4_k},
        {P::fp8_dequant, F::nvfp4},
        {P::q8_tc, F::q8_0},
        {P::w8a8, F::int8},
        {P::w8a8, F::nvfp4},
        {P::small_gemm_q8, F::q4_k},
        {P::small_gemm_q8, F::q8_0},
        {P::bf16_dequant, F::bf16},
    };
    expected.push_back({P::block_gemm_120a, F::nvfp4});
    expected.push_back({P::block_gemm_120a, F::mxfp8});
    expected.push_back({P::block_gemm_120a, F::mxfp8_block32});
    expected.push_back({P::block_gemm_120a, F::fp8_block});
    const auto bf16_w = make_dense_weight(buf, F::bf16, weights::DenseLayout::row_major, 2048, 2048);
#ifdef SEPPIA_HAS_CUDA
    const auto fp8_w = make_dense_weight(buf, F::fp8, weights::DenseLayout::row_major, 2048, 2048);
    for (int m : {9, 16, 32}) {
        SEPPIA_TEST_CHECK(!kernels::dense::supports_native_wide_gemv(fp8_w, m));
    }
    const auto int8_w = make_dense_weight(buf, F::int8, weights::DenseLayout::row_major, 2048, 2048);
#endif
    for (int m : {33, 48, 64, 96, 128}) {
#ifdef SEPPIA_HAS_CUDA
        SEPPIA_TEST_CHECK(kernels::dense::supports_native_wide_gemv(bf16_w, m));
        SEPPIA_TEST_CHECK(!kernels::dense::supports_native_wide_gemv(int8_w, m));
#endif
        for (const auto& gp : profiles) {
            SEPPIA_TEST_EQ(
                nn::pick_linear_path({.w = bf16_w, .rows = m, .facts = gp.facts, .paths = gp.paths}),
                P::native_wide);
            SEPPIA_TEST_EQ(nn::pick_linear_path({.w = bf16_w,
                                                 .rows = m,
                                                 .facts = gp.facts,
                                                 .paths = gp.paths,
                                                 .allow_native_wide = false}),
                           P::bf16_dequant);
        }
    }
    for (int m : {9, 16, 24, 32}) {
        for (const auto& gp : profiles) {
            SEPPIA_TEST_EQ(nn::pick_linear_path({.w = bf16_w,
                                                 .rows = m,
                                                 .facts = gp.facts,
                                                 .paths = gp.paths,
                                                 .allow_native_wide = false}),
                           P::bf16_dequant);
        }
    }
#ifdef SEPPIA_HAS_CUDA
    SEPPIA_TEST_CHECK(!kernels::dense::supports_native_wide_gemv(bf16_w, 129));
#endif
    return verify_reachability_2d("nn::linear", hits, expected, linear_path_name,
                                  [](F f) { return weights::name_of(f); });
}

#ifdef SEPPIA_HAS_CUDA
int audit_block_gemm_120a_reachability_2d() {
#ifdef SEPPIA_HAS_SM120A
    using P = kernels::dense::BlockGemm120aPath;
    using F = weights::QuantFormat;
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();
    constexpr std::array<F, 4> k_fmts{
        F::nvfp4, F::mxfp8, F::mxfp8_block32, F::fp8_block};
    constexpr std::array<std::pair<int, int>, 5> k_shapes{{
        {512, 2048},
        {2048, 2048},
        {4096, 4096},
        {24576, 4096},
        {151936, 4096},
    }};
    std::map<std::pair<P, F>, HitCell> hits;

    for (F fmt : k_fmts) {
        for (const auto& [rows, cols] : k_shapes) {
            const auto w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols);
            for (int m : k_ms) {
                for (const auto& gp : profiles) {
                    const P p = kernels::dense::pick_block_gemm_120a_path(w, m, gp.facts, gp.paths);
                    if (p == P::none) continue;
                    auto& cell = hits[{p, fmt}];
                    if (cell.hits == 0) {
                        cell.example = std::string(gp.name) + " (" + std::to_string(rows) + "x" +
                                       std::to_string(cols) + ") m=" + std::to_string(m);
                    }
                    ++cell.hits;
                }
            }
        }
    }

    const std::vector<std::pair<P, F>> expected{
        {P::nvfp4_tile32, F::nvfp4},
        {P::nvfp4_tile128, F::nvfp4},
        {P::mxfp8_tile32, F::mxfp8},
        {P::mxfp8_tile32, F::mxfp8_block32},
        {P::mxfp8_tile32, F::fp8_block},
        {P::mxfp8_tile128, F::mxfp8},
        {P::mxfp8_tile128, F::mxfp8_block32},
        {P::mxfp8_tile128, F::fp8_block},
    };
    return verify_reachability_2d("block_gemm_120a", hits, expected, block_gemm_120a_path_name,
                                  [](F f) { return weights::name_of(f); });
#else
    return 0;
#endif
}

int audit_s8tc_reachability_2d() {
    using P = kernels::dense::S8tcPath;
    using F = weights::QuantFormat;
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();
    constexpr std::array<F, 2> k_fmts{F::q8_0, F::q4_k};
    constexpr std::array<std::pair<int, int>, 6> k_shapes{{
        {256, 2048},
        {1024, 2048},
        {2048, 2048},
        {4096, 4096},
        {24576, 4096},
        {151936, 4096},
    }};
    constexpr std::array<int, 11> k_bf16_ms{1, 2, 4, 8, 9, 12, 16, 20, 24, 32, 48};
    constexpr std::array<int, 12> k_f32_ms{1, 2, 4, 8, 9, 12, 16, 20, 24, 32, 48, 64};
    std::map<std::pair<P, F>, HitCell> hits;

    auto record = [&](const weights::Dense& w, int m, bool out_f32, const GpuProfile& gp,
                      bool has_split) {
        const P p = kernels::dense::pick_s8tc_path(w, m, out_f32, gp.facts.sms, has_split);
        if (p == P::none) return;
        auto& cell = hits[{p, w.format}];
        if (cell.hits == 0) {
            cell.example = std::string(gp.name) + " (" + std::to_string(w.rows) + "x" +
                           std::to_string(w.cols) + ") m=" + std::to_string(m) +
                           (out_f32 ? " f32" : " bf16") + (has_split ? " sk" : " nosk");
        }
        ++cell.hits;
    };

    for (F fmt : k_fmts) {
        for (const auto& [rows, cols] : k_shapes) {
            const auto w = make_dense_weight(buf, fmt, weights::DenseLayout::s8tc_16x32, rows, cols);
            for (const auto& gp : profiles) {
                for (bool has_split : {false, true}) {
                    for (int m : k_bf16_ms) record(w, m, false, gp, has_split);
                    for (int m : k_f32_ms) record(w, m, true, gp, has_split);
                }
            }
        }
    }

    const std::vector<std::pair<P, F>> expected{
        {P::splitk_bt1_m1, F::q8_0},
        {P::splitk_bt1_m1, F::q4_k},
        {P::splitk_bt1, F::q8_0},
        {P::splitk_bt1, F::q4_k},
        {P::splitk_bt2, F::q8_0},
        {P::splitk_bt2, F::q4_k},
        {P::splitk_bt3, F::q8_0},
        {P::splitk_bt3, F::q4_k},
        {P::splitk_bt4, F::q8_0},
        {P::splitk_bt4, F::q4_k},
        {P::bt1, F::q8_0},
        {P::bt1, F::q4_k},
        {P::bt2, F::q8_0},
        {P::bt2, F::q4_k},
        {P::bt3, F::q8_0},
        {P::bt3, F::q4_k},
        {P::bt4, F::q8_0},
        {P::bt4, F::q4_k},
    };
    return verify_reachability_2d("dense::s8tc", hits, expected, s8tc_path_name,
                                  [](F f) { return weights::name_of(f); });
}

int audit_moe_decode_reachability_2d() {
    using UP = kernels::moe::UpPath;
    using DP = kernels::moe::DownPath;
    using F = weights::QuantFormat;
    const DummyBuffers buf{};
    alignas(64) std::byte ws_buf[64]{};
    const kernels::moe::Workspace ws{ws_buf, std::size_t{64} << 20, nullptr, 0};

    constexpr std::array<kernels::moe::Shape, 3> k_shapes{{
        {2304, 1152, 128, 8, false, 0.0f, Activation::swiglu, 0.0f},
        {2048, 512, 256, 8, false, 0.0f, Activation::swiglu, 0.0f},
        {4096, 1536, 128, 8, false, 0.0f, Activation::swiglu, 0.0f},
    }};
    constexpr std::array<int, 5> k_decode_ms{1, 2, 4, 8, 16};

    std::map<std::pair<UP, F>, HitCell> up_hits;
    std::map<std::pair<DP, F>, HitCell> down_hits;

    for (const auto& [fmt_sv, fmt] : weights::k_quant_format_names) {
            if (!weights::has_cap(fmt, weights::QuantCap::expert)) continue;
        (void)fmt_sv;
        for (const auto& shape : k_shapes) {
            for (auto layout : {weights::ExpertLayout::row_major, weights::ExpertLayout::s8tc_16x256}) {
                if (layout == weights::ExpertLayout::s8tc_16x256 && fmt != F::q4_k) continue;
                weights::Expert ex{};
                ex.w13 = buf.data;
                ex.w13_scale = buf.scales;
                ex.w13_factor =
                    (fmt == F::nvfp4) ? reinterpret_cast<const float*>(buf.zeros) : nullptr;
                ex.w2 = buf.data;
                ex.w2_scale = buf.scales;
                ex.w2_factor =
                    (fmt == F::nvfp4) ? reinterpret_cast<const float*>(buf.zeros) : nullptr;
                ex.w13_format = fmt;
                ex.w2_format = fmt;
                ex.w13_layout = layout;
                ex.w2_layout = layout;
                ex.gate_up = weights::GateUpLayout::split;
                for (int m : k_decode_ms) {
                    if (m > 8 && fmt != F::nvfp4 && fmt != F::mxfp4) continue;
                    const UP up = kernels::moe::pick_up_path(ex, m, shape, nullptr, &ws);
                    auto& uc = up_hits[{up, fmt}];
                    if (uc.hits == 0) {
                        uc.example = "(" + std::to_string(shape.hidden) + "," +
                                     std::to_string(shape.inter) + ") m=" + std::to_string(m);
                    }
                    ++uc.hits;

                    const DP dp = kernels::moe::pick_down_path(ex, m, shape, nullptr, ws);
                    auto& dc = down_hits[{dp, fmt}];
                    if (dc.hits == 0) {
                        dc.example = "(" + std::to_string(shape.hidden) + "," +
                                     std::to_string(shape.inter) + ") m=" + std::to_string(m);
                    }
                    ++dc.hits;
                }
            }
        }
    }

    const std::vector<std::pair<UP, F>> up_expected{
        {UP::s8tc, F::q4_k},
        {UP::nvfp4_bf16tc, F::nvfp4},
        {UP::mxfp4_decode, F::mxfp4},
        {UP::iq_dp4a, F::iq3_s},
        {UP::fast_tile, F::mxfp8},
        {UP::fast_tile, F::fp8_block},
        {UP::fast_tile, F::q4_k},
        {UP::runtime, F::bf16},
    };
    const std::vector<std::pair<DP, F>> down_expected{
        {DP::s8tc, F::q4_k},
        {DP::nvfp4_bf16tc, F::nvfp4},
        {DP::mxfp4_decode, F::mxfp4},
        {DP::iq_dp4a, F::iq3_s},
        {DP::fast_tile, F::mxfp8},
        {DP::fast_tile, F::fp8_block},
        {DP::fast_tile, F::q4_k},
        {DP::runtime, F::bf16},
    };
    SEPPIA_TEST_EQ(up_hits.count({UP::fast_tile, F::nvfp4}), std::size_t{0});
    SEPPIA_TEST_EQ(down_hits.count({DP::fast_tile, F::nvfp4}), std::size_t{0});
    for (F scaled_fmt : {F::mxfp4, F::mxfp8, F::fp8_block}) {
        weights::Expert scaled{};
        scaled.w13 = buf.data;
        scaled.w13_scale = buf.scales;
        scaled.w13_factor = reinterpret_cast<const float*>(buf.zeros);
        scaled.w2 = buf.data;
        scaled.w2_scale = buf.scales;
        scaled.w2_factor = reinterpret_cast<const float*>(buf.zeros);
        scaled.w13_format = scaled_fmt;
        scaled.w2_format = scaled_fmt;
        scaled.w13_layout = weights::ExpertLayout::row_major;
        scaled.w2_layout = weights::ExpertLayout::row_major;
        scaled.gate_up = weights::GateUpLayout::split;
        const UP expect_up = (scaled_fmt == F::mxfp4) ? UP::fast_tile : UP::runtime;
        const DP expect_dp = (scaled_fmt == F::mxfp4) ? DP::fast_tile : DP::runtime;
        SEPPIA_TEST_EQ(kernels::moe::pick_up_path(scaled, 1, k_shapes[0], nullptr, &ws),
                       expect_up);
        SEPPIA_TEST_EQ(kernels::moe::pick_down_path(scaled, 1, k_shapes[0], nullptr, ws),
                       expect_dp);
    }
    int dead = 0;
    dead += verify_reachability_2d("moe::up", up_hits, up_expected, moe_up_path_name,
                                   [](F f) { return weights::name_of(f); });
    dead += verify_reachability_2d("moe::down", down_hits, down_expected, moe_down_path_name,
                                   [](F f) { return weights::name_of(f); });
    return dead;
}
#endif

void test_nvfp4_act_scale_routing_sm120a_vs_sm89() {
    DummyBuffers buf{};
    alignas(256) std::array<std::byte, 4096> swz_buf{};
    const auto profiles = make_gpu_profiles();
    const auto& sm80 = profiles[k_sm80];
    const auto& sm86 = profiles[k_sm86];
    const auto& sm89 = profiles[k_sm89];
    const auto& sm120a = profiles[k_sm120a_5090];

    struct Case {
        int rows;
        int cols;
        float global_scale;
        float act_scale;
    };
    constexpr std::array<Case, 2> k_cases{{
        {512, 2048, 7.59306422e-5f, 0.00767299114f},
        {2048, 512, 1.16257441e-4f, 0.0077659972f},
    }};
    for (const Case& tc : k_cases) {
        weights::Dense w =
            make_dense_weight(buf, weights::QuantFormat::nvfp4, weights::DenseLayout::row_major,
                              tc.rows, tc.cols);
        w.global_scale = tc.global_scale;
        w.act.scale = tc.act_scale;
        w.swizzled_scales = swz_buf.data();

        for (int m : {40, 45, 48, 64, 128, 512}) {
            SEPPIA_TEST_EQ(
                nn::pick_linear_path(
                    {.w = w, .rows = m, .facts = sm120a.facts, .paths = sm120a.paths}),
                nn::LinearPath::nvfp4_lt);
            if (m >= 64) {
                SEPPIA_TEST_EQ(
                    nn::pick_linear_path(
                        {.w = w, .rows = m, .facts = sm89.facts, .paths = sm89.paths}),
                    nn::LinearPath::fp8_dequant);
            }
            SEPPIA_TEST_CHECK(
                nn::pick_linear_path(
                    {.w = w, .rows = m, .facts = sm80.facts, .paths = sm80.paths}) !=
                nn::LinearPath::nvfp4_lt);
            SEPPIA_TEST_CHECK(
                nn::pick_linear_path(
                    {.w = w, .rows = m, .facts = sm80.facts, .paths = sm80.paths}) !=
                nn::LinearPath::fp8_dequant);
            SEPPIA_TEST_CHECK(
                nn::pick_linear_path(
                    {.w = w, .rows = m, .facts = sm86.facts, .paths = sm86.paths}) !=
                nn::LinearPath::nvfp4_lt);
        }
        for (int m : {1, 8, 32}) {
            SEPPIA_TEST_CHECK(
                nn::pick_linear_path({.w = w,
                                      .rows = m,
                                      .facts = sm120a.facts,
                                      .paths = sm120a.paths,
                                      .prefer_a16_decode = true}) !=
                nn::LinearPath::nvfp4_lt);
        }

        weights::Dense w_no_act = w;
        w_no_act.act.scale = 0.0f;
        w_no_act.swizzled_scales = nullptr;
        for (int m : {64, 128, 512}) {
            SEPPIA_TEST_CHECK(
                nn::pick_linear_path(
                    {.w = w_no_act, .rows = m, .facts = sm120a.facts, .paths = sm120a.paths}) !=
                nn::LinearPath::nvfp4_lt);
        }
    }
}

#ifdef SEPPIA_HAS_CUDA
int audit_mx_mma_reachability_2d() {
    using P = kernels::dense::MxMmaPath;
    using F = weights::QuantFormat;
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();
    constexpr std::array<F, 5> k_fmts{
        F::nvfp4, F::mxfp8, F::mxfp8_block32, F::fp8_block, F::bf16};
    constexpr std::array<std::pair<int, int>, 4> k_shapes{{
        {48, 256},
        {48, 288},
        {512, 2048},
        {4096, 4096},
    }};
    std::map<std::pair<P, F>, HitCell> hits;

    const auto mxfp4_w = make_dense_weight(buf, F::mxfp4, weights::DenseLayout::row_major, 512, 2048);
    for (int m : k_ms) {
        for (const auto& gp : profiles) {
            SEPPIA_TEST_EQ(kernels::dense::pick_mx_mma_path(mxfp4_w, m, gp.facts, gp.paths),
                           P::none);
        }
    }

    SEPPIA_TEST_EQ(
        kernels::dense::mx_mma_scratch_bytes(6656, 19968, 8, profiles[k_sm120a_pro6000].facts,
                                             false),
        std::size_t{638976});
    SEPPIA_TEST_EQ(
        kernels::dense::mx_mma_scratch_bytes(6656, 4096, 8, profiles[k_sm120a_pro6000].facts,
                                             false),
        std::size_t{425984});
    SEPPIA_TEST_EQ(
        kernels::dense::mx_mma_scratch_bytes(6656, 2048, 8, profiles[k_sm120a_pro6000].facts,
                                             false),
        std::size_t{0});
    SEPPIA_TEST_EQ(
        kernels::dense::mx_mma_scratch_bytes(6656, 512, 8, profiles[k_sm120a_pro6000].facts,
                                             false),
        std::size_t{0});
    SEPPIA_TEST_EQ(
        kernels::dense::mx_mma_scratch_bytes(5120, 2048, 8, profiles[k_sm120a_pro6000].facts,
                                             false),
        std::size_t{0});
    SEPPIA_TEST_EQ(
        kernels::dense::mx_mma_scratch_bytes(3072, 3072, 4, profiles[k_sm120a_pro6000].facts,
                                             false),
        std::size_t{294912});

    for (F fmt : k_fmts) {
        for (const auto& [rows, cols] : k_shapes) {
            const auto w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols);
            for (int m : k_ms) {
                for (const auto& gp : profiles) {
                    gpu::Paths paths = gp.paths;
                    if (fmt == F::bf16) paths.dense_m1 = gpu::DenseM1Path::tensor_core;
                    const P p = kernels::dense::pick_mx_mma_path(w, m, gp.facts, paths);
                    if (m > kernels::dense::k_mx_mma_max_m) {
                        SEPPIA_TEST_EQ(p, P::none);
                    }
                    if (m > kernels::dense::k_max_decode_m) {
                        SEPPIA_TEST_CHECK(p != P::fallback_m8);
                    }
                    if (p == P::none) continue;
                    auto& cell = hits[{p, fmt}];
                    if (cell.hits == 0) {
                        cell.example = std::string(gp.name) + " (" + std::to_string(rows) + "x" +
                                       std::to_string(cols) + ") m=" + std::to_string(m);
                    }
                    ++cell.hits;
                }
            }
        }
    }

    const std::vector<std::pair<P, F>> expected{
        {P::gemv_m1, F::nvfp4},
        {P::gemv_m1, F::mxfp8},
        {P::gemv_m1, F::mxfp8_block32},
        {P::gemv_m1, F::fp8_block},
        {P::narrow, F::nvfp4},
        {P::narrow, F::mxfp8},
        {P::narrow, F::mxfp8_block32},
        {P::narrow, F::fp8_block},
        {P::ksplit_mma, F::nvfp4},
        {P::ksplit_mma, F::mxfp8},
        {P::ksplit_mma, F::mxfp8_block32},
        {P::ksplit_mma, F::fp8_block},
        {P::fallback_m8, F::nvfp4},
        {P::fallback_m8, F::mxfp8},
        {P::fallback_m8, F::mxfp8_block32},
        {P::fallback_m8, F::fp8_block},
        {P::fallback_m8, F::bf16},
    };
    return verify_reachability_2d("dense::mx_mma", hits, expected, mx_mma_path_name,
                                  [](F f) { return weights::name_of(f); });
}
#endif

void test_dispatch_reachability_2d() {
    int total_dead = 0;
    total_dead += audit_linear_reachability_2d();
#ifdef SEPPIA_HAS_CUDA
    total_dead += audit_block_gemm_120a_reachability_2d();
    total_dead += audit_mx_mma_reachability_2d();
    total_dead += audit_s8tc_reachability_2d();
    total_dead += audit_moe_decode_reachability_2d();
#endif
    SEPPIA_TEST_EQ(total_dead, 0);
}

void test_v26_all7_sms_all30_dense_all29_expert() {
    const DummyBuffers buf{};
    const auto all7 = make_all7_gpu_profiles();
    for (const auto& [name, fmt] : weights::k_quant_format_names) {
        if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
        (void)name;
        const auto w =
            make_dense_weight(buf, fmt, weights::DenseLayout::row_major, 2048, 2048);
        for (int m : {1, 8, 32, 64, 128}) {
            for (const GpuProfile& gp : all7) {
                const nn::LinearPath lp =
                    nn::pick_linear_path({.w = w, .rows = m, .facts = gp.facts, .paths = gp.paths});
                if (!gp.facts.has_block_scaled_mma) {
                    SEPPIA_TEST_CHECK(lp != nn::LinearPath::block_gemm_120a);
                    SEPPIA_TEST_CHECK(lp != nn::LinearPath::mxfp8_lt);
                    SEPPIA_TEST_CHECK(lp != nn::LinearPath::nvfp4_lt);
                }
                if (!gp.facts.has_fp8) {
                    SEPPIA_TEST_CHECK(lp != nn::LinearPath::fp8_dequant);
                    SEPPIA_TEST_CHECK(lp != nn::LinearPath::native_fp8);
                }
            }
        }
    }
    kernels::moe::Shape shape{};
    shape.hidden = 2048;
    shape.inter = 1024;
    shape.experts = 128;
    shape.top_k = 8;
    shape.act = Activation::swiglu;
    for (const auto& [name, fmt] : weights::k_quant_format_names) {
        if (!weights::has_cap(fmt, weights::QuantCap::expert)) continue;
        (void)name;
        for (int m : {1, 8, 64}) {
            for (const GpuProfile& gp : all7) {
                const auto pol = nn::moe_launch_config(gp.facts, gp.paths);
                const nn::PrefillGemmKind pk = nn::pick_moe_path({.format = fmt,
                                                                  .layout = weights::GateUpLayout::split,
                                                                  .is_gate_up = true,
                                                                  .rows = m,
                                                                  .launch = pol,
                                                                  .shape = shape});
                if (!gp.facts.has_block_scaled_mma) {
                    SEPPIA_TEST_CHECK(pk != nn::PrefillGemmKind::nvfp4);
                    SEPPIA_TEST_CHECK(pk != nn::PrefillGemmKind::mxfp4_120a);
                    SEPPIA_TEST_CHECK(pk != nn::PrefillGemmKind::mxfp8_120a);
                }
                if (!gp.facts.has_fp8) {
                    SEPPIA_TEST_CHECK(pk != nn::PrefillGemmKind::fp8);
                }
            }
        }
    }
}

void test_nvfp4_prefill_vs_decode_a16_toggle() {
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();
    const GpuProfile& pro6000 = profiles[k_sm120a_pro6000];
    weights::Dense w = make_dense_weight(buf, weights::QuantFormat::nvfp4,
                                         weights::DenseLayout::row_major, 4096, 4096);
    w.act.scale = 1.0f;

    const nn::LinearPath dec_m18 = nn::pick_linear_path({.w = w,
                                                         .rows = 18,
                                                         .facts = pro6000.facts,
                                                         .paths = pro6000.paths,
                                                         .prefer_a16_decode = true});
    const nn::LinearPath pre_m18 = nn::pick_linear_path({.w = w,
                                                         .rows = 18,
                                                         .facts = pro6000.facts,
                                                         .paths = pro6000.paths,
                                                         .prefer_a16_decode = false});
    const nn::LinearPath pre_m162 = nn::pick_linear_path({.w = w,
                                                          .rows = 162,
                                                          .facts = pro6000.facts,
                                                          .paths = pro6000.paths,
                                                          .prefer_a16_decode = false});
    SEPPIA_TEST_EQ(dec_m18, nn::LinearPath::mx_mma);
    SEPPIA_TEST_EQ(pre_m18, nn::LinearPath::nvfp4_lt);
    SEPPIA_TEST_EQ(pre_m162, nn::LinearPath::nvfp4_lt);

    w.act.scale = 0.0f;
    const nn::LinearPath dec_no_as = nn::pick_linear_path({.w = w,
                                                           .rows = 18,
                                                           .facts = pro6000.facts,
                                                           .paths = pro6000.paths,
                                                           .prefer_a16_decode = true});
    const nn::LinearPath pre_no_as = nn::pick_linear_path({.w = w,
                                                           .rows = 18,
                                                           .facts = pro6000.facts,
                                                           .paths = pro6000.paths,
                                                           .prefer_a16_decode = false});
    SEPPIA_TEST_EQ(dec_no_as, nn::LinearPath::mx_mma);
    SEPPIA_TEST_EQ(pre_no_as, nn::LinearPath::block_gemm_120a);
    auto pro6000_no_img = pro6000.facts;
    pro6000_no_img.has_block_scaled_mma = false;
    SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w,
                                         .rows = 18,
                                         .facts = pro6000_no_img,
                                         .paths = pro6000.paths,
                                         .prefer_a16_decode = false}),
                   nn::LinearPath::fp8_dequant);

    w.act.decode = weights::ActMode::a16;
    w.act.prefill = weights::ActMode::a16;
    SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w,
                                         .rows = 18,
                                         .facts = pro6000.facts,
                                         .paths = pro6000.paths,
                                         .prefer_a16_decode = true}),
                   nn::LinearPath::mx_mma);
    for (int m : {18, 40, 45, 162, 197}) {
        SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w,
                                             .rows = m,
                                             .facts = pro6000.facts,
                                             .paths = pro6000.paths,
                                             .prefer_a16_decode = false}),
                       nn::LinearPath::fp8_dequant);
    }

    w.act = {weights::ActMode::a16, weights::ActMode::auto_pick, 1.0f};
    SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w,
                                         .rows = 18,
                                         .facts = pro6000.facts,
                                         .paths = pro6000.paths,
                                         .prefer_a16_decode = true}),
                   nn::LinearPath::mx_mma);
    SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w,
                                         .rows = 18,
                                         .facts = pro6000.facts,
                                         .paths = pro6000.paths,
                                         .prefer_a16_decode = false}),
                   nn::LinearPath::nvfp4_lt);
}

void test_head_measure_null_data_and_x_aligned16_parity() {
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();

    for (const GpuProfile& gp : profiles) {
        gpu::Paths tc_paths = gp.paths;
        tc_paths.dense_m1 = gpu::DenseM1Path::tensor_core;
        const weights::Dense bf_live =
            make_dense_weight(buf, weights::QuantFormat::bf16, weights::DenseLayout::row_major,
                              32000, 4096);
        weights::Dense bf_null = bf_live;
        bf_null.data = nullptr;
        for (int m : {1, 4, 8}) {
            const nn::HeadPath live =
                nn::pick_head_path({.w = bf_live, .rows = m, .facts = gp.facts, .paths = tc_paths});
            const nn::HeadPath meas =
                nn::pick_head_path({.w = bf_null, .rows = m, .facts = gp.facts, .paths = tc_paths});
            SEPPIA_TEST_EQ(meas, live);
            SEPPIA_TEST_EQ(live, nn::HeadPath::mx_mma);
        }

        const weights::Dense fp8_live =
            make_dense_weight(buf, weights::QuantFormat::fp8, weights::DenseLayout::row_major,
                              32000, 4096);
        weights::Dense fp8_null = fp8_live;
        fp8_null.data = nullptr;
        fp8_null.scales = nullptr;
        for (int m : {1, 4, 16}) {
            const nn::HeadPath live =
                nn::pick_head_path({.w = fp8_live, .rows = m, .facts = gp.facts, .paths = gp.paths});
            const nn::HeadPath meas =
                nn::pick_head_path({.w = fp8_null, .rows = m, .facts = gp.facts, .paths = gp.paths});
            SEPPIA_TEST_EQ(meas, live);
            SEPPIA_TEST_EQ(live, nn::HeadPath::fp8_a16);
        }

        for (weights::QuantFormat fmt :
             {weights::QuantFormat::nvfp4, weights::QuantFormat::mxfp8,
              weights::QuantFormat::fp8_block}) {
            const weights::Dense mx_live =
                make_dense_weight(buf, fmt, weights::DenseLayout::row_major, 32000, 4096);
            weights::Dense mx_null = mx_live;
            mx_null.data = nullptr;
            mx_null.scales = nullptr;
            for (int m : {1, 8, 12, 16, 20, 32}) {
                const nn::HeadPath live = nn::pick_head_path({.w = mx_live,
                                                              .rows = m,
                                                              .facts = gp.facts,
                                                              .paths = gp.paths,
                                                              .allow_mxfp8_lt = false});
                const nn::HeadPath meas = nn::pick_head_path({.w = mx_null,
                                                              .rows = m,
                                                              .facts = gp.facts,
                                                              .paths = gp.paths,
                                                              .allow_mxfp8_lt = false});
                SEPPIA_TEST_EQ(meas, live);
            }
            for (int m : {9, 12, 16, 20, 32}) {
                const nn::HeadPath unaligned = nn::pick_head_path({.w = mx_live,
                                                                   .rows = m,
                                                                   .facts = gp.facts,
                                                                   .paths = gp.paths,
                                                                   .allow_mxfp8_lt = false,
                                                                   .x_aligned16 = false});
                SEPPIA_TEST_CHECK(unaligned != nn::HeadPath::mx_mma);
                SEPPIA_TEST_CHECK(unaligned != nn::HeadPath::mx_mma_strip);
            }
        }
    }
}

void test_moe_has_non_nvfp4_factor_sm120a_guard() {
    const auto profiles = make_gpu_profiles(101376);
    kernels::moe::Shape shape{};
    shape.hidden = 2048;
    shape.inter = 1024;
    shape.experts = 128;
    shape.top_k = 8;
    shape.act = Activation::swiglu;

    for (std::size_t gi : {k_sm120a_5090, k_sm120a_pro6000}) {
        const auto launch = nn::moe_launch_config(profiles[gi].facts, profiles[gi].paths);
        for (bool is_gate_up : {true, false}) {
            for (int tokens : {16, 32, 64}) {
                const nn::PrefillGemmKind mxfp4_no_f = nn::pick_moe_path({
                    .format = weights::QuantFormat::mxfp4,
                    .layout = weights::GateUpLayout::split,
                    .is_gate_up = is_gate_up,
                    .rows = tokens,
                    .launch = launch,
                    .shape = shape,
                    .has_non_nvfp4_factor = false,
                });
                const nn::PrefillGemmKind mxfp4_with_f = nn::pick_moe_path({
                    .format = weights::QuantFormat::mxfp4,
                    .layout = weights::GateUpLayout::split,
                    .is_gate_up = is_gate_up,
                    .rows = tokens,
                    .launch = launch,
                    .shape = shape,
                    .has_non_nvfp4_factor = true,
                });
                SEPPIA_TEST_EQ(mxfp4_no_f, nn::PrefillGemmKind::mxfp4_120a);
                SEPPIA_TEST_CHECK(mxfp4_with_f != nn::PrefillGemmKind::mxfp4_120a);

                for (weights::QuantFormat fmt :
                     {weights::QuantFormat::mxfp8, weights::QuantFormat::mxfp8_block32,
                      weights::QuantFormat::fp8_block}) {
                    const nn::PrefillGemmKind mx8_no_f = nn::pick_moe_path({
                        .format = fmt,
                        .layout = weights::GateUpLayout::split,
                        .is_gate_up = is_gate_up,
                        .rows = tokens,
                        .launch = launch,
                        .shape = shape,
                        .has_non_nvfp4_factor = false,
                    });
                    const nn::PrefillGemmKind mx8_with_f = nn::pick_moe_path({
                        .format = fmt,
                        .layout = weights::GateUpLayout::split,
                        .is_gate_up = is_gate_up,
                        .rows = tokens,
                        .launch = launch,
                        .shape = shape,
                        .has_non_nvfp4_factor = true,
                    });
                    SEPPIA_TEST_EQ(mx8_no_f, nn::PrefillGemmKind::mxfp8_120a);
                    SEPPIA_TEST_CHECK(mx8_with_f != nn::PrefillGemmKind::mxfp8_120a);
                }
            }
        }
    }
}

void test_moe_swiglu7_dispatch_matrix() {
    using F = weights::QuantFormat;
    using G = weights::GateUpLayout;
    using K = nn::PrefillGemmKind;
    const auto profiles = make_gpu_profiles(101376);
    const auto pol_86 = nn::moe_launch_config(profiles[k_sm86].facts, profiles[k_sm86].paths);
    const auto pol_89 = nn::moe_launch_config(profiles[k_sm89].facts, profiles[k_sm89].paths);
    const auto pol_120a =
        nn::moe_launch_config(profiles[k_sm120a_5090].facts, profiles[k_sm120a_5090].paths);

    kernels::moe::Shape shape{};
    shape.hidden = 2048;
    shape.inter = 1024;
    shape.experts = 128;
    shape.top_k = 8;
    shape.act = Activation::swiglu7;

    struct Row {
        F fmt;
        G layout;
        int tokens;
        K want_86;
        K want_89;
        K want_120a;
    };
    constexpr std::array<Row, 13> k_rows{{
        {F::nvfp4, G::interleaved, 64, K::int8, K::fp8, K::nvfp4},
        {F::nvfp4, G::interleaved, 8, K::int8, K::fp8, K::fp8},
        {F::nvfp4, G::split, 64, K::int8, K::fp8, K::fp8},
        {F::mxfp4, G::interleaved, 64, K::q8, K::q8, K::mxfp4_120a},
        {F::mxfp4, G::split, 64, K::q8, K::q8, K::mxfp4_120a},
        {F::mxfp8, G::interleaved, 64, K::int8, K::fp8, K::mxfp8_120a},
        {F::mxfp8, G::split, 64, K::int8, K::fp8, K::mxfp8_120a},
        {F::mxfp8_block32, G::split, 64, K::int8, K::fp8, K::mxfp8_120a},
        {F::fp8_block, G::split, 64, K::bf16, K::fp8, K::mxfp8_120a},
        {F::q8_0, G::split, 64, K::q8, K::q8, K::q8},
        {F::q4_k, G::interleaved, 64, K::q8, K::q8, K::q8},
        {F::bf16, G::split, 64, K::bf16, K::bf16, K::bf16},
        {F::mxfp4, G::nongated, 64, K::bf16, K::bf16, K::bf16},
    }};
    for (const Row& r : k_rows) {
        SEPPIA_TEST_EQ(nn::pick_moe_path({r.fmt, r.layout, true, r.tokens, pol_86, shape}),
                       r.want_86);
        SEPPIA_TEST_EQ(nn::pick_moe_path({r.fmt, r.layout, true, r.tokens, pol_89, shape}),
                       r.want_89);
        SEPPIA_TEST_EQ(nn::pick_moe_path({r.fmt, r.layout, true, r.tokens, pol_120a, shape}),
                       r.want_120a);
    }

    const DummyBuffers buf{};
    const weights::Dense empty_up{};
    for (F fmt : {F::nvfp4, F::mxfp8}) {
        const auto fc1 =
            make_dense_weight(buf, fmt, weights::DenseLayout::row_major, 4096, 2048);
        const auto up =
            make_dense_weight(buf, fmt, weights::DenseLayout::row_major, 2048, 2048);
        for (std::size_t gi : {k_sm86, k_sm89, k_sm120a_5090}) {
            SEPPIA_TEST_EQ(nn::pick_mlp_path({.fc1_w = fc1,
                                              .up_w = empty_up,
                                              .act = Activation::swiglu7,
                                              .hidden = 2048,
                                              .rows = 1,
                                              .facts = profiles[gi].facts,
                                              .paths = profiles[gi].paths}),
                           nn::SplitMlpPath::separate_linear_swiglu);
            SEPPIA_TEST_EQ(nn::pick_mlp_path({.fc1_w = up,
                                              .up_w = up,
                                              .act = Activation::swiglu7,
                                              .hidden = 2048,
                                              .rows = 1,
                                              .facts = profiles[gi].facts,
                                              .paths = profiles[gi].paths}),
                           nn::SplitMlpPath::separate_linear_swiglu);
        }
    }
}

void test_s8tc_large_m_uses_cublaslt_not_small_gemm() {
    const auto profiles = make_gpu_profiles();
    const DummyBuffers buf{};
    using F = weights::QuantFormat;
    for (F fmt : {F::q4_k, F::iq4_xs, F::q6_k, F::q8_0}) {
        const auto w = make_dense_weight(buf, fmt, weights::DenseLayout::s8tc_16x32, 4096, 4096);
        for (int m : {16, 64, 256}) {
            for (std::size_t gi : {k_sm80, k_sm86, k_sm89, k_sm120, k_sm120a_5090, k_sm120a_pro6000}) {
                SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w,
                                                     .rows = m,
                                                     .facts = profiles[gi].facts,
                                                     .paths = profiles[gi].paths}),
                               nn::LinearPath::small_gemm_q8);
            }
        }
        for (int m : {512, 1024, 4096}) {
            for (std::size_t gi : {k_sm89, k_sm120, k_sm120a_5090, k_sm120a_pro6000}) {
                const nn::LinearPath path = nn::pick_linear_path({.w = w,
                                                                  .rows = m,
                                                                  .facts = profiles[gi].facts,
                                                                  .paths = profiles[gi].paths});
                SEPPIA_TEST_EQ(path, nn::LinearPath::fp8_dequant);
                SEPPIA_TEST_EQ(
                    nn::preferred_quant_act_kind(w, m, profiles[gi].facts, profiles[gi].paths),
                    weights::ActMode::fp8);
            }
            for (std::size_t gi : {k_sm80, k_sm86}) {
                const nn::LinearPath path = nn::pick_linear_path({.w = w,
                                                                  .rows = m,
                                                                  .facts = profiles[gi].facts,
                                                                  .paths = profiles[gi].paths});
                SEPPIA_TEST_EQ(path, nn::LinearPath::w8a8);
                SEPPIA_TEST_EQ(
                    nn::preferred_quant_act_kind(w, m, profiles[gi].facts, profiles[gi].paths),
                    weights::ActMode::int8);
            }
        }
    }
}

void test_nvfp4_decode_step_chunking() {
    const auto profiles = make_gpu_profiles();
    const DummyBuffers buf{};
    auto w_scaled =
        make_dense_weight(buf, weights::QuantFormat::nvfp4, weights::DenseLayout::row_major, 4096,
                          4096);
    w_scaled.act.scale = 1.0f;
    auto w_unscaled = w_scaled;
    w_unscaled.act.scale = 0.0f;

    for (int m : {64, 128}) {
        for (std::size_t gi : {k_sm80, k_sm86, k_sm89}) {
            const nn::LinearStepPlan p = nn::pick_linear_step(
                {.w = w_scaled,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p.path, nn::LinearPath::mx_mma);
            SEPPIA_TEST_EQ(p.step, kernels::dense::k_mx_mma_max_m);

            const nn::QuantAct fp8_with_bf16{weights::ActMode::fp8, buf.data, buf.scales, 0,
                                             m, 4096, false, true};
            const nn::LinearStepPlan p_pre = nn::pick_linear_step(
                {.w = w_scaled,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths,
                 .prefill_act = &fp8_with_bf16,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p_pre.path, nn::LinearPath::mx_mma);
            SEPPIA_TEST_EQ(p_pre.step, kernels::dense::k_mx_mma_max_m);

            const nn::QuantAct fp8_fused =
                nn::QuantAct::fused(weights::ActMode::fp8, buf.data, buf.scales, m, 4096);
            const nn::LinearStepPlan p_fused = nn::pick_linear_step(
                {.w = w_scaled,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths,
                 .prefill_act = &fp8_fused,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p_fused.step, m);
            SEPPIA_TEST_CHECK(p_fused.path != nn::LinearPath::mx_mma);
        }

        const nn::LinearStepPlan p_pf = nn::pick_linear_step(
            {.w = w_scaled,
             .rows = m,
             .facts = profiles[k_sm89].facts,
             .paths = profiles[k_sm89].paths,
             .prefer_a16_decode = false},
            0);
        SEPPIA_TEST_EQ(p_pf.path, nn::LinearPath::fp8_dequant);
        SEPPIA_TEST_EQ(p_pf.step, m);

        for (std::size_t gi : {k_sm120a_5090, k_sm120a_pro6000}) {
            const nn::LinearStepPlan p_lt = nn::pick_linear_step(
                {.w = w_scaled,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p_lt.path, nn::LinearPath::nvfp4_lt);
            SEPPIA_TEST_EQ(p_lt.step, m);

            const nn::LinearStepPlan p_bg = nn::pick_linear_step(
                {.w = w_unscaled,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p_bg.path, nn::LinearPath::block_gemm_120a);
            SEPPIA_TEST_EQ(p_bg.step, m);
        }
    }

    auto w_bf16 =
        make_dense_weight(buf, weights::QuantFormat::bf16, weights::DenseLayout::row_major, 4096,
                          4096);
    for (int m : {15, 70}) {
        for (std::size_t gi : {k_sm89, k_sm120a_5090, k_sm120a_pro6000}) {
            const nn::LinearStepPlan p_default = nn::pick_linear_step(
                {.w = w_bf16,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths},
                0);
            SEPPIA_TEST_EQ(p_default.step, m);
            SEPPIA_TEST_CHECK(p_default.path != nn::LinearPath::gemv);
            SEPPIA_TEST_CHECK(p_default.path != nn::LinearPath::mx_mma);
        }
    }
    for (int m : {12, 16, 48, 128}) {
        for (std::size_t gi : {k_sm89, k_sm120a_5090, k_sm120a_pro6000}) {
            const nn::LinearStepPlan p_bf_auto = nn::pick_linear_step(
                {.w = w_bf16,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p_bf_auto.path, nn::LinearPath::gemv);
            SEPPIA_TEST_EQ(p_bf_auto.step, kernels::dense::k_max_decode_m);

            gpu::Paths tc_paths = profiles[gi].paths;
            tc_paths.dense_m1 = gpu::DenseM1Path::tensor_core;
            const nn::LinearStepPlan p_bf_tc = nn::pick_linear_step(
                {.w = w_bf16,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = tc_paths,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p_bf_tc.path, nn::LinearPath::mx_mma);
            SEPPIA_TEST_EQ(p_bf_tc.step, kernels::dense::k_max_decode_m);
        }
    }

    for (weights::QuantFormat fmt : {weights::QuantFormat::mxfp8,
                                     weights::QuantFormat::mxfp8_block32,
                                     weights::QuantFormat::fp8_block}) {
        auto w_mx =
            make_dense_weight(buf, fmt, weights::DenseLayout::row_major, 4096, 4096);
        for (int m : {48, 64, 128}) {
            for (std::size_t gi : {k_sm89, k_sm120a_5090, k_sm120a_pro6000}) {
                const nn::LinearStepPlan p_default = nn::pick_linear_step(
                    {.w = w_mx,
                     .rows = m,
                     .facts = profiles[gi].facts,
                     .paths = profiles[gi].paths},
                    0);
                SEPPIA_TEST_EQ(p_default.step, m);
                if (m > kernels::dense::k_mx_mma_max_m ||
                    profiles[gi].facts.has_block_scaled_mma) {
                    SEPPIA_TEST_CHECK(p_default.path != nn::LinearPath::mx_mma);
                }

                const nn::LinearStepPlan p_mx = nn::pick_linear_step(
                    {.w = w_mx,
                     .rows = m,
                     .facts = profiles[gi].facts,
                     .paths = profiles[gi].paths,
                     .prefer_a16_decode = true},
                    0);
                SEPPIA_TEST_EQ(p_mx.path, nn::LinearPath::mx_mma);
                SEPPIA_TEST_EQ(p_mx.step, kernels::dense::k_max_batch_decode_m);
            }
        }
    }
    auto w_fp8 = make_dense_weight(buf, weights::QuantFormat::fp8,
                                   weights::DenseLayout::row_major, 4096, 4096);
    for (int m : {20, 24, 32, 64, 128}) {
        for (std::size_t gi : {k_sm89, k_sm120a_5090, k_sm120a_pro6000}) {
            const nn::LinearStepPlan p_default = nn::pick_linear_step(
                {.w = w_fp8,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths},
                0);
            SEPPIA_TEST_EQ(p_default.step, m);
            SEPPIA_TEST_EQ(p_default.path, m <= kernels::dense::k_fp8_a16_max_m
                                               ? nn::LinearPath::fp8_a16
                                               : nn::LinearPath::native_fp8);

            const nn::LinearStepPlan p_fp8 = nn::pick_linear_step(
                {.w = w_fp8,
                 .rows = m,
                 .facts = profiles[gi].facts,
                 .paths = profiles[gi].paths,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_EQ(p_fp8.path, nn::LinearPath::fp8_a16);
            SEPPIA_TEST_EQ(p_fp8.step, kernels::dense::k_fp8_decode_strip_m);
        }
    }
}

void test_gqa_decode_split_planner() {
    namespace attn = kernels::attn;
    namespace pruned = kernels::head::pruned;

    SEPPIA_TEST_EQ(attn::plan_gqa_decode_splits(0, 1, 128), 1);
    SEPPIA_TEST_EQ(attn::plan_gqa_decode_splits(2, 0, 128), 1);
    SEPPIA_TEST_EQ(attn::plan_gqa_decode_splits(-2, 1, 128), 1);
    SEPPIA_TEST_EQ(attn::plan_gqa_decode_splits(2, -1, 128), 1);

    struct Expect {
        int kv_heads;
        int sms;
        int want_m1;
    };
    for (const Expect& e : {Expect{2, 82, 64}, Expect{2, 128, 64}, Expect{2, 170, 64},
                            Expect{2, 188, 64}, Expect{4, 82, 41}, Expect{4, 128, 64},
                            Expect{4, 170, 64}, Expect{4, 188, 64}, Expect{8, 82, 21},
                            Expect{8, 128, 32}, Expect{8, 170, 43}, Expect{8, 188, 47}}) {
        SEPPIA_TEST_EQ(attn::plan_gqa_decode_splits(e.kv_heads, 1, e.sms), e.want_m1);
        SEPPIA_TEST_EQ(attn::plan_gqa_decode_splits(e.kv_heads, 4, e.sms), e.want_m1);
        SEPPIA_TEST_EQ(attn::plan_gqa_decode_splits(e.kv_heads, 8, e.sms), e.want_m1);
    }

    for (int sms : {82, 128, 170, 188}) {
        for (int kv_heads : {2, 4, 8}) {
            int prev_sp = attn::k_gqa_max_splits + 1;
            const attn::GqaShape shape{kv_heads * 4, kv_heads, attn::k_gqa_head_dim};
            for (int m : {1, 2, 4, 8, 16, 32, 64, 128}) {
                const int sp = attn::plan_gqa_decode_splits(kv_heads, m, sms);
                SEPPIA_TEST_CHECK(sp >= 1 && sp <= attn::k_gqa_max_splits);
                SEPPIA_TEST_CHECK(sp <= prev_sp);
                prev_sp = sp;
                const std::size_t bytes = attn::gqa_decode_partials_bytes(m, shape, sp);
                SEPPIA_TEST_CHECK(bytes > 0u && (bytes % 256u) == 0u);
                const std::size_t max_bytes =
                    attn::gqa_decode_partials_bytes(m, shape, attn::k_gqa_max_splits);
                SEPPIA_TEST_CHECK(bytes <= max_bytes);
            }
        }
    }

    SEPPIA_TEST_EQ(pruned::default_pass1_ctas(0, pruned::MmaMode::auto_select),
                   pruned::k_default_pass1_ctas);
    SEPPIA_TEST_EQ(pruned::default_pass1_ctas(82, pruned::MmaMode::b1_xor), 164);
    SEPPIA_TEST_EQ(pruned::default_pass1_ctas(128, pruned::MmaMode::b1_xor), 128);
    SEPPIA_TEST_EQ(pruned::default_pass1_ctas(128, pruned::MmaMode::s8), 256);
    SEPPIA_TEST_EQ(pruned::default_pass1_ctas(170, pruned::MmaMode::s8), 340);
    SEPPIA_TEST_EQ(pruned::default_pass1_ctas(188, pruned::MmaMode::s8), 376);
}

}  // namespace

int main() {
    return seppia::test::run("dispatch_matrix", [] {
        test_sm120a_image_guard();
        test_attn_dispatch_matrix();
        test_decode_paged_splitk_planner_and_dispatch();
        test_gqa_decode_split_planner();
        test_linear_dispatch_matrix();
        test_s8tc_large_m_uses_cublaslt_not_small_gemm();
        test_nvfp4_decode_step_chunking();
        test_moe_prefill_dispatch_matrix();
        test_moe_swiglu7_dispatch_matrix();
        test_split_mlp_dispatch_matrix();
        test_head_dispatch_matrix();
        test_nvfp4_act_scale_routing_sm120a_vs_sm89();
        test_dispatch_reachability_2d();
        test_v26_all7_sms_all30_dense_all29_expert();
        test_nvfp4_prefill_vs_decode_a16_toggle();
        test_head_measure_null_data_and_x_aligned16_parity();
        test_moe_has_non_nvfp4_factor_sm120a_guard();
    });
}
