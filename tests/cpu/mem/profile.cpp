#include "seppia/gpu.h"
#include "mem/plan.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

seppia::gpu::Facts make_3090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.l2_bytes = 6ULL << 20;
    f.persisting_l2_max_bytes = 3ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = false;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_4090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 9;
    f.sms = 128;
    f.l2_bytes = 72ULL << 20;
    f.persisting_l2_max_bytes = 48ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_5090(bool sm120a) {
    seppia::gpu::Facts f{};
    f.cc_major = 12;
    f.cc_minor = 0;
    f.sms = 170;
    f.l2_bytes = 96ULL << 20;
    f.persisting_l2_max_bytes = 60ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 32ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.max_cluster_size = 8;
    f.has_pdl = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = sm120a;
    return f;
}

}  // namespace

int main() {
    return seppia::test::run("gpu_profile", [] {
    using namespace seppia;
    using namespace seppia::gpu;
    using namespace seppia::mem;

    const Facts f3090 = make_3090();
    const Facts f4090 = make_4090();
    const Facts f5090 = make_5090(true);
    const Facts f5090_no120a = make_5090(false);
    SEPPIA_TEST_EQ(Facts{}.max_cluster_size, 1);
    SEPPIA_TEST_EQ(f3090.max_cluster_size, 1);
    SEPPIA_TEST_EQ(f4090.max_cluster_size, 1);
    SEPPIA_TEST_EQ(f5090.max_cluster_size, 8);
    SEPPIA_TEST_CHECK(!f5090.has_clusters);

    SEPPIA_TEST_CHECK(is_supported(kv::Format::fp8, f3090));
    SEPPIA_TEST_CHECK(!is_supported(weights::QuantFormat::fp8, weights::Role::dense, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::QuantFormat::fp8, weights::Role::dense, f4090));
    SEPPIA_TEST_CHECK(is_supported(weights::QuantFormat::int8, weights::Role::dense, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::QuantFormat::nvfp4, weights::Role::expert, f3090));

    {
        const Profile p = pick(f3090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::QuantFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(p.ctx == CtxLimit::auto_uncapped());
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == spec::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(p.vision_mode == VisionMode::resident);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist_state == false);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f3090));
    }

    {
        const Profile p = pick(f4090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::QuantFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.ctx == CtxLimit::auto_uncapped());
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == spec::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(p.vision_mode == VisionMode::resident);
        SEPPIA_TEST_CHECK(p.precision.paths.sliding_prefill == SlidingPrefillPath::split_1024_l2);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::pinned_algo);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f4090));
    }

    {
        const Profile p = pick(f5090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::QuantFormat::fp8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.ctx == CtxLimit::auto_uncapped());
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 8192);
        SEPPIA_TEST_CHECK(p.drafter == spec::Kind::dspark);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(p.vision_mode == VisionMode::resident);
        SEPPIA_TEST_CHECK(p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_mma == DenseMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_m1 == DenseM1Path::auto_pick);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::heuristic);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f5090));

        Overrides keep_int8{};
        keep_int8.dense = weights::QuantFormat::int8;
        const Profile p_int8 = pick(f5090, Preset::auto_pick, keep_int8);
        SEPPIA_TEST_CHECK(p_int8.precision.dense == weights::QuantFormat::int8);

        const Profile p_no120a = pick(f5090_no120a, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p_no120a.precision.paths.moe_mma == MoeMmaPath::bf16_dequant);
        SEPPIA_TEST_CHECK(p_no120a.precision.paths.dense_mma == DenseMmaPath::bf16_dequant);
    }

    {
        Facts f4090d{};
        f4090d.cc_major = 8;
        f4090d.cc_minor = 9;
        f4090d.sms = 114;
        f4090d.l2_bytes = 72ULL << 20;
        f4090d.persisting_l2_max_bytes = 48ULL << 20;
        f4090d.access_policy_max_window_bytes = 128ULL << 20;
        f4090d.vram_bytes = 49140ULL << 20;
        f4090d.cuda_runtime_version = 12080;
        f4090d.cuda_driver_version = 12080;
        f4090d.has_fp8 = true;
        f4090d.has_clusters = false;
        f4090d.has_pdl = false;
        f4090d.has_l2_evict_first = true;
        f4090d.has_coop_launch = true;
        f4090d.has_graph_conditionals = true;
        f4090d.has_block_scaled_mma = false;

        const Profile p = pick(f4090d, Preset::rtx_4090d);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::QuantFormat::fp8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.ctx == CtxLimit::auto_uncapped());
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 4096);
        SEPPIA_TEST_CHECK(p.drafter == spec::Kind::dspark);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(p.vision_mode == VisionMode::resident);
        SEPPIA_TEST_CHECK(p.precision.paths.moe_down == MoeDownPath::split_k);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::pinned_algo);
        SEPPIA_TEST_CHECK(p.precision.paths.sliding_prefill == SlidingPrefillPath::split_1024_l2);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f4090d));

        ModelConfig sparse_idx{};
        sparse_idx.hc_count = 2;
        sparse_idx.hc_lowrank = 0;
        sparse_idx.indexer_budget = 2048;
        const Profile p_sparse = pick(f4090d, Preset::rtx_4090d, {}, sparse_idx);
        SEPPIA_TEST_CHECK(p_sparse.prefill_chunk_tokens == 8192);

        SEPPIA_TEST_CHECK(mem::parse("4090d") == std::optional<Preset>(Preset::rtx_4090d));
        SEPPIA_TEST_CHECK(name_of(Preset::rtx_4090d) == "4090d");
    }

    {
        const Profile p3090_none = pick(f3090, Preset::none);
        SEPPIA_TEST_CHECK(p3090_none.precision.dense == weights::QuantFormat::bf16);
        SEPPIA_TEST_CHECK(p3090_none.precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(p3090_none.ctx == (CtxLimit{CtxMode::fixed, 65536}));
        SEPPIA_TEST_CHECK(p3090_none.vision_mode == VisionMode::resident);

        const Profile p4090_none = pick(f4090, Preset::none);
        SEPPIA_TEST_CHECK(p4090_none.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p4090_none.vision_mode == VisionMode::resident);
    }

    {
        Facts gb10{};
        gb10.cc_major = 12;
        gb10.cc_minor = 1;
        gb10.sms = 48;
        gb10.vram_bytes = 128ULL << 30;
        gb10.cuda_runtime_version = 13000;
        gb10.cuda_driver_version = 13000;
        gb10.has_fp8 = true;
        gb10.has_clusters = false;
        gb10.has_pdl = true;
        gb10.has_l2_evict_first = false;
        gb10.has_coop_launch = true;
        gb10.has_graph_conditionals = true;
        gb10.has_block_scaled_mma = true;
        const Profile p = pick(gb10, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.precision.paths.attn == AttnPath::atomic_reduce);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl);
        SEPPIA_TEST_CHECK(p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_mma == DenseMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_m1 == DenseM1Path::auto_pick);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, gb10));

        Overrides bad_cluster{};
        bad_cluster.paths.attn = AttnPath::cluster_reduce;
        SEPPIA_TEST_THROWS((void)pick(gb10, Preset::auto_pick, bad_cluster);, std::invalid_argument);
    }

    {
        Facts h100{};
        h100.cc_major = 9;
        h100.cc_minor = 0;
        h100.sms = 132;
        h100.vram_bytes = 80ULL << 30;
        h100.has_fp8 = true;
        h100.has_clusters = true;
        h100.has_pdl = true;
        h100.has_l2_evict_first = true;
        h100.has_coop_launch = true;
        const Profile p = pick(h100, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::untested);
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 4096);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, h100));
    }

    {
        Facts rtx_pro_6000{};
        rtx_pro_6000.cc_major = 12;
        rtx_pro_6000.cc_minor = 0;
        rtx_pro_6000.sms = 188;
        rtx_pro_6000.l2_bytes = 128ULL << 20;
        rtx_pro_6000.persisting_l2_max_bytes = 60ULL << 20;
        rtx_pro_6000.access_policy_max_window_bytes = 128ULL << 20;
        rtx_pro_6000.vram_bytes = 96ULL << 30;
        rtx_pro_6000.cuda_runtime_version = 13040;
        rtx_pro_6000.cuda_driver_version = 13040;
        rtx_pro_6000.has_fp8 = true;
        rtx_pro_6000.has_clusters = true;
        rtx_pro_6000.has_pdl = true;
        rtx_pro_6000.has_l2_evict_first = true;
        rtx_pro_6000.has_coop_launch = true;
        rtx_pro_6000.has_graph_conditionals = true;
        rtx_pro_6000.has_block_scaled_mma = true;
        const Profile p = pick(rtx_pro_6000, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 8192);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::QuantFormat::fp8);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(p.precision.paths.attn == AttnPath::cluster_reduce);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::heuristic);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist_state);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, rtx_pro_6000));

        Facts small_persist = rtx_pro_6000;
        small_persist.persisting_l2_max_bytes = 8ULL << 20;
        const Profile p_small = pick(small_persist, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p_small.precision.paths.l2_persist_state == false);
    }

    {
        Overrides bad_pdl{};
        bad_pdl.paths.pdl = true;
        SEPPIA_TEST_THROWS((void)pick(f3090, Preset::rtx_3090, bad_pdl);, std::invalid_argument);

        Overrides bad_dense_fp8{};
        bad_dense_fp8.dense = weights::QuantFormat::fp8;
        SEPPIA_TEST_THROWS((void)pick(f3090, Preset::rtx_3090, bad_dense_fp8);,
                           std::invalid_argument);

        Paths bad_l2_persist = pick(f3090, Preset::rtx_3090).precision.paths;
        bad_l2_persist.l2_persist_state = true;
        SEPPIA_TEST_CHECK(!is_supported(bad_l2_persist, f3090));

        Overrides bad_cluster{};
        bad_cluster.paths.attn = AttnPath::cluster_reduce;
        SEPPIA_TEST_THROWS((void)pick(f5090, Preset::rtx_5090, bad_cluster);, std::invalid_argument);

        Overrides bad_mma{};
        bad_mma.paths.moe_mma = MoeMmaPath::block_scaled_120a;
        SEPPIA_TEST_THROWS((void)pick(f4090, Preset::rtx_4090, bad_mma);, std::invalid_argument);

        Overrides bad_dense_mma{};
        bad_dense_mma.paths.dense_mma = DenseMmaPath::block_scaled_120a;
        SEPPIA_TEST_THROWS((void)pick(f4090, Preset::rtx_4090, bad_dense_mma);, std::invalid_argument);
    }

    {
        const auto max_ctx = [](std::size_t avail, const mem::KvFormatFootprint& kvf, int cap) {
            const int cap_pages = 1 + (cap - 1) / kvf.page_tokens;
            const int pages = kvf.fitting_pages(avail, cap_pages);
            return pages == cap_pages ? cap : pages * kvf.page_tokens;
        };
        const ModelConfig ink_cfg = ModelConfig::inkling2_mini();
        const std::size_t one_block = kv::total_bytes(kv::Format::int8, 16, ink_cfg);
        const mem::KvFormatFootprint ink_i8{16, one_block, kv::fixed_bytes(kv::Format::int8, ink_cfg)};
        SEPPIA_TEST_EQ(max_ctx(one_block * 10, ink_i8, 512000), 160);
        SEPPIA_TEST_EQ(max_ctx(one_block * 10, ink_i8, 159), 159);
        SEPPIA_TEST_EQ(max_ctx(one_block * 10, ink_i8, 161), 160);
        SEPPIA_TEST_EQ(max_ctx(0, ink_i8, 512000), 0);
        const int fitted = max_ctx((6ULL << 30) - (512ULL << 20), ink_i8, 512000);
        SEPPIA_TEST_CHECK(fitted > 0 && fitted <= 512000);
        SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::int8, fitted, ink_cfg) <=
                          (6ULL << 30) - (512ULL << 20));

        ModelConfig llama32{};
        llama32.num_layers = 32;
        llama32.q_heads = 32;
        llama32.kv_heads = 8;
        llama32.head_dim = 128;
        const std::size_t llama_block = kv::total_bytes(kv::Format::int8, 16, llama32);
        SEPPIA_TEST_CHECK(llama_block == one_block * 4);
        const mem::KvFormatFootprint llama_i8{16, llama_block,
                                              kv::fixed_bytes(kv::Format::int8, llama32)};
        SEPPIA_TEST_EQ(max_ctx(llama_block * 5, llama_i8, 512000), 80);
    }

    {
        Precision pr{};
        pr.is_moe = true;
        pr.dense = weights::QuantFormat::q4_k;
        pr.w13_expert = weights::QuantFormat::q4_k;
        pr.w2_expert = weights::QuantFormat::q6_k;
        pr.kv = kv::Format::seal4;
        const std::string desc = describe(pr);
        SEPPIA_TEST_CHECK(desc.find("expert=q4_k/q6_k") != std::string::npos);
        SEPPIA_TEST_CHECK(desc.find("kv=seal4") != std::string::npos);
    }

    {
        ModelConfig muse_glimmer{};
        muse_glimmer.num_layers = 52;
        muse_glimmer.experts = 0;

        ModelConfig dense_qwen35 = ModelConfig::qwen35_35b_a3b();
        dense_qwen35.experts = 0;
        dense_qwen35.top_k = 0;

        ModelConfig dense_qwen4 = ModelConfig::qwen4_35b_a3b();
        dense_qwen4.experts = 0;
        dense_qwen4.top_k = 0;

        ModelConfig dense_inkling2 = ModelConfig::inkling2_mini();
        dense_inkling2.experts = 0;
        dense_inkling2.top_k = 0;

        const std::array<Facts, 4> gpu_matrix = {f3090, f4090, f5090_no120a, f5090};
        const std::array<ModelConfig, 4> dense_models = {
            muse_glimmer, dense_qwen35, dense_qwen4, dense_inkling2};

        for (const Facts& gpu_facts : gpu_matrix) {
            for (const ModelConfig& cfg : dense_models) {
                for (const Preset preset : {Preset::auto_pick, Preset::none}) {
                    const Profile p = pick(gpu_facts, preset, {}, cfg);
                    SEPPIA_TEST_CHECK(!p.precision.is_moe);
                    const std::string desc = describe(p.precision);
                    SEPPIA_TEST_CHECK(desc.find("dense=") == 0);
                    SEPPIA_TEST_CHECK(desc.find("kv=") != std::string::npos);
                    SEPPIA_TEST_CHECK(desc.find("expert=") == std::string::npos);
                    SEPPIA_TEST_CHECK(desc.find("[sm120a]") == std::string::npos);
                }
            }
        }

        for (const weights::QuantFormat dense_fmt : {weights::QuantFormat::bf16,
                                                     weights::QuantFormat::int8,
                                                     weights::QuantFormat::q5_k,
                                                     weights::QuantFormat::exl3}) {
            Overrides ov{};
            ov.dense = dense_fmt;
            const Profile p = pick(f5090, Preset::auto_pick, ov, muse_glimmer);
            SEPPIA_TEST_CHECK(!p.precision.is_moe);
            const std::string desc = describe(p.precision);
            SEPPIA_TEST_CHECK(desc.find("expert=") == std::string::npos);
            SEPPIA_TEST_CHECK(desc.find("[sm120a]") == std::string::npos);
            const bool expect_exl3 = (dense_fmt == weights::QuantFormat::exl3);
            SEPPIA_TEST_EQ(desc.find("exl3_dense=") != std::string::npos, expect_exl3);
        }

        Precision poisoned_dense{};
        poisoned_dense.is_moe = false;
        poisoned_dense.dense = weights::QuantFormat::q5_k;
        poisoned_dense.w13_expert = weights::QuantFormat::exl3;
        poisoned_dense.w2_expert = weights::QuantFormat::nvfp4;
        poisoned_dense.kv = kv::Format::seal4;
        poisoned_dense.paths.moe_mma = MoeMmaPath::block_scaled_120a;
        const std::string poisoned_desc = describe(poisoned_dense);
        SEPPIA_TEST_EQ(poisoned_desc, std::string("dense=q5_k kv=seal4"));

        ModelConfig nemochonk{};
        nemochonk.num_layers = 40;
        nemochonk.experts = 512;
        nemochonk.top_k = 22;

        ModelConfig deepseek{};
        deepseek.num_layers = 61;
        deepseek.experts = 256;
        deepseek.top_k = 8;

        const std::array<ModelConfig, 5> moe_models = {
            ModelConfig::qwen4_35b_a3b(), ModelConfig::qwen35_35b_a3b(),
            ModelConfig::inkling2_mini(), nemochonk, deepseek};

        for (const Facts& gpu_facts : gpu_matrix) {
            for (const ModelConfig& cfg : moe_models) {
                const Profile p = pick(gpu_facts, Preset::auto_pick, {}, cfg);
                SEPPIA_TEST_CHECK(p.precision.is_moe);
                const std::string desc = describe(p.precision);
                SEPPIA_TEST_CHECK(desc.find("expert=nvfp4") != std::string::npos);
                const bool expect_120a =
                    p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a;
                SEPPIA_TEST_EQ(desc.find("[sm120a]") != std::string::npos, expect_120a);
            }
        }

        Precision moe_exl3{};
        moe_exl3.is_moe = true;
        moe_exl3.dense = weights::QuantFormat::int8;
        moe_exl3.w13_expert = weights::QuantFormat::exl3;
        moe_exl3.w2_expert = weights::QuantFormat::exl3;
        moe_exl3.kv = kv::Format::seal4;
        moe_exl3.paths.moe_mma = MoeMmaPath::bf16_dequant;
        SEPPIA_TEST_EQ(describe(moe_exl3),
                       std::string("dense=int8 expert=exl3 kv=seal4 exl3_dense=native"));

        Precision moe_asym_120a{};
        moe_asym_120a.is_moe = true;
        moe_asym_120a.dense = weights::QuantFormat::fp8;
        moe_asym_120a.w13_expert = weights::QuantFormat::iq4_xs;
        moe_asym_120a.w2_expert = weights::QuantFormat::q6_k;
        moe_asym_120a.kv = kv::Format::fp8;
        moe_asym_120a.paths.moe_mma = MoeMmaPath::block_scaled_120a;
        SEPPIA_TEST_EQ(describe(moe_asym_120a),
                       std::string("dense=fp8 expert=iq4_xs/q6_k kv=fp8 [sm120a]"));
    }

    {
        SEPPIA_TEST_CHECK(format_cuda_version(0).empty());
        SEPPIA_TEST_CHECK(format_cuda_version(12080) == "12.8");
        SEPPIA_TEST_CHECK(format_cuda_version(13040) == "13.4");

        SEPPIA_TEST_CHECK(l2_hints_build_off_reason(12080) == "built with CUDA 12.8, needs 13.4+");
        SEPPIA_TEST_CHECK(l2_hints_build_off_reason(13040) == "disabled at build time (SEPPIA_L2_HINTS=0)");
        SEPPIA_TEST_CHECK(l2_hints_build_off_reason(0) == "needs CUDA 13.4+ toolkit");

        Facts f = make_4090();
        f.cuda_toolkit_version = 13040;
        f.cuda_runtime_version = 13040;
        f.cuda_driver_version = 13050;
        f.has_l2_hints_compiled = true;
        f.has_l2_evict_first = true;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "disabled by profile");

        f.has_l2_evict_first = false;
        f.has_l2_hints_compiled = false;
        f.cuda_toolkit_version = 12080;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "built with CUDA 12.8, needs 13.4+");

        Overrides want_l2{};
        want_l2.paths.l2_evict_first = true;
        bool caught = false;
        try {
            (void)pick(f, Preset::rtx_4090, want_l2);
        } catch (const std::invalid_argument& e) {
            caught = std::string(e.what()).find("built with CUDA 12.8, needs 13.4+") != std::string::npos;
        }
        SEPPIA_TEST_CHECK(caught);

        f.cuda_toolkit_version = 13040;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "disabled at build time (SEPPIA_L2_HINTS=0)");

        f.has_l2_hints_compiled = true;
        f.cc_major = 7;
        f.cc_minor = 5;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "requires sm_80+");

        f.cc_major = 8;
        f.cc_minor = 9;
        f.cuda_runtime_version = 12020;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "runtime 12.2, needs 12.4+");

        f.cuda_runtime_version = 12080;
        f.cuda_driver_version = 12020;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "driver 12.2, needs 12.4+");

        f.cuda_driver_version = 0;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "driver < 12.4");

        constexpr std::array<std::pair<int, int>, 7> k_sms = {{
            {7, 5}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {12, 0}, {12, 1},
        }};
        constexpr std::array<int, 4> k_cudas = {12000, 12040, 12080, 13040};
        for (const auto& [maj, min] : k_sms) {
            for (int rt : k_cudas) {
                for (int drv : k_cudas) {
                    for (bool compiled : {false, true}) {
                        Facts cf{};
                        fill_facts_flags(
                            cf, FactsFlagInput{
                                    .cc_major = maj,
                                    .cc_minor = min,
                                    .cuda_toolkit_version = compiled ? 13040 : 12080,
                                    .cuda_runtime_version = rt,
                                    .cuda_driver_version = drv,
                                    .has_coop_launch = true,
                                    .has_cluster_attr = (maj >= 9),
                                    .max_potential_cluster_size = (maj >= 9 ? 16 : 0),
                                    .has_l2_hints_compiled = compiled,
                                    .has_graph_conditionals_compiled = true,
                                    .has_sm120a_image = (maj == 12),
                                });
                        const int cc = maj * 10 + min;
                        SEPPIA_TEST_EQ(cf.has_fp8, cc >= 89);
                        SEPPIA_TEST_EQ(cf.has_pdl, cc >= 90);
                        const bool expect_l2 = compiled && (cc >= 80 && rt >= 12040 && drv >= 12040);
                        SEPPIA_TEST_EQ(cf.has_l2_evict_first, expect_l2);
                        if (!expect_l2) {
                            SEPPIA_TEST_CHECK(l2_hints_off_reason(cf) != "disabled by profile");
                            SEPPIA_TEST_CHECK(l2_hints_off_reason(cf) !=
                                              "unsupported on this GPU/driver");
                        }
                        SEPPIA_TEST_EQ(cf.has_graph_conditionals, rt >= 12080 && drv >= 12080);
                        SEPPIA_TEST_EQ(cf.max_cluster_size, maj >= 9 ? 16 : 1);
                        SEPPIA_TEST_EQ(cf.has_clusters, maj >= 9);
                    }
                }
            }
        }

        {
            Facts cf{};
            fill_facts_flags(cf, FactsFlagInput{
                                        .cc_major = 12,
                                        .cc_minor = 0,
                                        .has_cluster_attr = true,
                                        .max_potential_cluster_size = 8,
                                    });
            SEPPIA_TEST_EQ(cf.max_cluster_size, 8);
            SEPPIA_TEST_CHECK(!cf.has_clusters);

            fill_facts_flags(cf, FactsFlagInput{
                                        .cc_major = 12,
                                        .cc_minor = 0,
                                        .has_cluster_attr = true,
                                        .max_potential_cluster_size = 0,
                                    });
            SEPPIA_TEST_EQ(cf.max_cluster_size, 1);
            SEPPIA_TEST_CHECK(!cf.has_clusters);

            fill_facts_flags(cf, FactsFlagInput{
                                        .cc_major = 12,
                                        .cc_minor = 0,
                                        .has_cluster_attr = false,
                                        .max_potential_cluster_size = 16,
                                    });
            SEPPIA_TEST_EQ(cf.max_cluster_size, 1);
            SEPPIA_TEST_CHECK(!cf.has_clusters);

            fill_facts_flags(cf, FactsFlagInput{
                                        .cc_major = 8,
                                        .cc_minor = 9,
                                        .has_cluster_attr = true,
                                        .max_potential_cluster_size = 16,
                                    });
            SEPPIA_TEST_EQ(cf.max_cluster_size, 1);
            SEPPIA_TEST_CHECK(!cf.has_clusters);
        }
    }

    {
        ModelConfig hc4_model{};
        hc4_model.hc_count = 4;
        hc4_model.hc_lowrank = 256;
        hc4_model.indexer_budget = 2048;
        SEPPIA_TEST_CHECK(pick(f3090, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens ==
                          4096);
        SEPPIA_TEST_CHECK(pick(f4090, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens ==
                          4096);
        SEPPIA_TEST_CHECK(pick(f5090, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens ==
                          8192);
        Facts generic_24g = f4090;
        generic_24g.sms = 96;
        SEPPIA_TEST_CHECK(
            pick(generic_24g, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens == 4096);
        ModelConfig sparse_hc_model{};
        sparse_hc_model.hc_count = 3;
        sparse_hc_model.hc_lowrank = 0;
        sparse_hc_model.indexer_budget = 2048;
        SEPPIA_TEST_CHECK(
            pick(f3090, Preset::auto_pick, {}, sparse_hc_model).prefill_chunk_tokens == 8192);
        SEPPIA_TEST_CHECK(
            pick(f4090, Preset::auto_pick, {}, sparse_hc_model).prefill_chunk_tokens == 8192);
        SEPPIA_TEST_CHECK(
            pick(f5090, Preset::auto_pick, {}, sparse_hc_model).prefill_chunk_tokens == 16384);
        Facts generic_12g = generic_24g;
        generic_12g.vram_bytes = std::size_t{12} << 30;
        SEPPIA_TEST_CHECK(
            pick(generic_12g, Preset::auto_pick, {}, sparse_hc_model).prefill_chunk_tokens == 4096);
        SEPPIA_TEST_CHECK(pick(generic_24g, Preset::auto_pick).prefill_chunk_tokens == 2048);
        Overrides ov{};
        ov.prefill_chunk_tokens = 1024;
        SEPPIA_TEST_CHECK(pick(f4090, Preset::auto_pick, ov, hc4_model).prefill_chunk_tokens ==
                          1024);
    }

    {
        SEPPIA_TEST_THROWS((void)pick(f3090, Preset::rtx_5090), std::invalid_argument);
        Overrides safe_5090_on_3090{};
        safe_5090_on_3090.dense = weights::QuantFormat::int8;
        safe_5090_on_3090.kv = kv::Format::int8;
        const Profile p = pick(f3090, Preset::rtx_5090, safe_5090_on_3090);
        SEPPIA_TEST_EQ(p.precision.dense, weights::QuantFormat::int8);
        SEPPIA_TEST_EQ(p.precision.kv, kv::Format::int8);
    }

    {
        constexpr std::size_t k_gib = std::size_t{1} << 30;
        Facts pro6000 = f5090;
        pro6000.sms = 188;
        pro6000.l2_bytes = 128ULL << 20;
        pro6000.vram_bytes = 96ULL << 30;
        pro6000.has_clusters = true;

        for (const Facts& gpu_facts : {f5090, pro6000}) {
            for (const Preset preset : {Preset::auto_pick, Preset::rtx_5090}) {
                const Profile unbudgeted = pick(gpu_facts, preset);
                SEPPIA_TEST_EQ(unbudgeted.prefill_chunk_tokens, 8192);
                SEPPIA_TEST_EQ(unbudgeted.precision.dense, weights::QuantFormat::fp8);
                SEPPIA_TEST_EQ(unbudgeted.precision.kv, kv::Format::fp8);
                SEPPIA_TEST_CHECK(!unbudgeted.is_embed_host);

                const Profile zero_budget = pick(gpu_facts, preset, {}, {}, std::size_t{0});
                SEPPIA_TEST_EQ(zero_budget.prefill_chunk_tokens, 8192);

                const Profile budget_30g = pick(gpu_facts, preset, {}, {}, 30 * k_gib);
                SEPPIA_TEST_EQ(budget_30g.prefill_chunk_tokens, 8192);

                const Profile budget_20g = pick(gpu_facts, preset, {}, {}, 20 * k_gib);
                SEPPIA_TEST_EQ(budget_20g.prefill_chunk_tokens, 2048);
                SEPPIA_TEST_EQ(budget_20g.precision.dense, unbudgeted.precision.dense);
                SEPPIA_TEST_EQ(budget_20g.precision.kv, unbudgeted.precision.kv);
                SEPPIA_TEST_EQ(budget_20g.is_embed_host, unbudgeted.is_embed_host);

                Overrides explicit_chunk{};
                explicit_chunk.prefill_chunk_tokens = 4096;
                const Profile forced = pick(gpu_facts, preset, explicit_chunk, {}, 20 * k_gib);
                SEPPIA_TEST_EQ(forced.prefill_chunk_tokens, 4096);
            }
        }
    }

    {
        constexpr std::size_t k_gib = std::size_t{1} << 30;
        ModelConfig std_model{};
        ModelConfig hc4_model{};
        hc4_model.hc_count = 4;
        hc4_model.hc_lowrank = 256;
        hc4_model.indexer_budget = 2048;
        ModelConfig sparse_hc_model{};
        sparse_hc_model.hc_count = 3;
        sparse_hc_model.hc_lowrank = 0;
        sparse_hc_model.indexer_budget = 2048;

        const std::array<std::size_t, 12> vram_tiers_gib = {
            8, 12, 16, 20, 24, 30, 32, 40, 48, 80, 96, 128};
        const std::array<std::pair<int, int>, 5> arches = {
            {{8, 0}, {8, 6}, {8, 9}, {9, 0}, {12, 0}}};
        for (const auto& [maj, min] : arches) {
            for (const ModelConfig& cfg : {std_model, hc4_model, sparse_hc_model}) {
                int prev_chunk = 0;
                for (const std::size_t gib : vram_tiers_gib) {
                    Facts f = (maj == 12) ? f5090 : (maj == 8 && min == 9 ? f4090 : f3090);
                    f.cc_major = maj;
                    f.cc_minor = min;
                    f.has_fp8 = (maj * 10 + min) >= 89;
                    f.has_pdl = (maj * 10 + min) >= 90;
                    f.has_clusters = (maj * 10 + min) >= 90;
                    f.has_block_scaled_mma = (maj == 12);
                    f.vram_bytes = gib * k_gib;
                    const Profile p = pick(f, Preset::auto_pick, {}, cfg);
                    SEPPIA_TEST_CHECK(p.prefill_chunk_tokens >= prev_chunk);
                    prev_chunk = p.prefill_chunk_tokens;
                }
            }
        }

        Facts a100_40g = f3090;
        a100_40g.cc_major = 8;
        a100_40g.cc_minor = 0;
        a100_40g.vram_bytes = 40 * k_gib;
        SEPPIA_TEST_EQ(pick(a100_40g, Preset::auto_pick, {}, sparse_hc_model).prefill_chunk_tokens,
                       8192);
        SEPPIA_TEST_EQ(pick(a100_40g, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens, 4096);
    }

    });
}
