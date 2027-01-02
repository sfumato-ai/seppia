#include "seppia/weights.h"
#include "kernels/dense/dense.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/moe.h"
#include "nn/dispatch.h"
#include "spec/plan/mtp.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

using namespace seppia;

void test_moe_decode_chunk_limit_ssot() {
    using F = weights::QuantFormat;
    using L = weights::ExpertLayout;
    using namespace kernels::moe;

    auto make_expert = [](F fmt, L lay) {
        weights::Expert e{};
        e.w13_format = fmt;
        e.w2_format = fmt;
        e.w13_layout = lay;
        e.w2_layout = lay;
        e.gate_up = weights::GateUpLayout::split;
        return e;
    };
    auto make_shape = [](int top_k) {
        weights::MoeShape s{};
        s.hidden = 2048;
        s.inter = 1024;
        s.experts = 512;
        s.top_k = top_k;
        s.act = Activation::swiglu;
        return s;
    };

    const auto mxfp4_e = make_expert(F::mxfp4, L::row_major);
    const auto nvfp4_e = make_expert(F::nvfp4, L::row_major);
    SEPPIA_TEST_EQ(decode_chunk_limit(mxfp4_e, make_shape(10)), 32);
    SEPPIA_TEST_EQ(decode_chunk_limit(mxfp4_e, make_shape(16)), 20);
    SEPPIA_TEST_EQ(decode_chunk_limit(mxfp4_e, make_shape(8)), 32);
    SEPPIA_TEST_EQ(decode_chunk_limit(nvfp4_e, make_shape(10)), 25);
    SEPPIA_TEST_EQ(decode_chunk_limit(nvfp4_e, make_shape(16)), 16);
    SEPPIA_TEST_EQ(decode_chunk_limit(nvfp4_e, make_shape(8)), 32);

    constexpr std::array<F, 11> k_formats = {
        F::q4_0,  F::q5_0,  F::q8_0,  F::q4_k,  F::q5_k, F::q6_k,
        F::iq4_xs, F::mxfp4, F::nvfp4, F::exl3, F::fp8,
    };
    constexpr std::array<L, 2> k_layouts = {L::row_major, L::s8tc_16x256};
    constexpr std::array<int, 6> k_topks = {1, 2, 4, 8, 10, 16};

    for (const F fmt : k_formats) {
        for (const L lay : k_layouts) {
            const auto e = make_expert(fmt, lay);
            for (const int k : k_topks) {
                const auto s = make_shape(k);
                for (const bool has_conv : {false, true}) {
                    for (const bool has_tree : {false, true}) {
                        for (const bool has_lora_up : {false, true}) {
                            for (const bool has_lora_down : {false, true}) {
                                const int chunk = decode_chunk_limit(
                                    e, s,
                                    {.has_conv = has_conv,
                                     .has_tree_mask = has_tree,
                                     .has_lora_up = has_lora_up,
                                     .has_lora_down = has_lora_down});
                                SEPPIA_TEST_CHECK(chunk >= 1);
                                if (has_conv) SEPPIA_TEST_CHECK(chunk <= k_max_decode_m);
                                if (has_tree) SEPPIA_TEST_CHECK(chunk <= k_max_decode_m);
                                if (has_lora_down) SEPPIA_TEST_CHECK(chunk <= k_max_decode_m);
                                if (has_lora_up && fmt == F::mxfp4 && lay == L::row_major) {
                                    SEPPIA_TEST_CHECK(chunk <= k_max_decode_m);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const auto s8tc_e = make_expert(F::iq4_xs, L::s8tc_16x256);
    SEPPIA_TEST_EQ(decode_chunk_limit(s8tc_e, make_shape(8)), 64);
    SEPPIA_TEST_EQ(decode_chunk_limit(s8tc_e, make_shape(10)), 51);
    SEPPIA_TEST_EQ(decode_chunk_limit(s8tc_e, make_shape(16)), 32);

    weights::Expert exl3_e = make_expert(F::exl3, L::row_major);
    exl3_e.exl3_w13_bits = 4;
    exl3_e.exl3_w2_bits = 4;
    exl3_e.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    exl3_e.exl3_flags = weights::k_exl3_flag_moe_strips;
    const auto exl3_s = make_shape(8);
    SEPPIA_TEST_CHECK(supports_exl3_v2_decode_shape(exl3_e, exl3_s));
    SEPPIA_TEST_CHECK(exl3_prefill_split_gu_suh(exl3_e));
    SEPPIA_TEST_EQ(decode_chunk_limit(exl3_e, exl3_s), k_exl3_moe_max_m);

    exl3_e.exl3_flags = weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_w13_suh;
    SEPPIA_TEST_CHECK(supports_exl3_v2_decode_shape(exl3_e, exl3_s));
    SEPPIA_TEST_CHECK(!exl3_prefill_split_gu_suh(exl3_e));

    exl3_e.exl3_flags = weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_gu_suh;
    SEPPIA_TEST_CHECK(!supports_exl3_v2_decode_shape(exl3_e, exl3_s));
    SEPPIA_TEST_CHECK(!exl3_prefill_split_gu_suh(exl3_e));
    SEPPIA_TEST_EQ(decode_chunk_limit(exl3_e, exl3_s), k_max_decode_m);

    exl3_e.exl3_flags = weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_w13_suh |
                        weights::k_exl3_flag_shared_gu_suh;
    SEPPIA_TEST_CHECK(!supports_exl3_v2_decode_shape(exl3_e, exl3_s));
    SEPPIA_TEST_EQ(decode_chunk_limit(exl3_e, exl3_s), k_max_decode_m);

    exl3_e.exl3_flags = weights::k_exl3_flag_moe_strips;
    exl3_e.gate_up = weights::GateUpLayout::nongated;
    SEPPIA_TEST_CHECK(!exl3_prefill_split_gu_suh(exl3_e));

    auto make_exl3_shape = [](int experts, int top_k) {
        Shape sh{};
        sh.hidden = 2048;
        sh.inter = 512;
        sh.experts = experts;
        sh.top_k = top_k;
        return sh;
    };
    SEPPIA_TEST_EQ(pick_exl3_down_tile(2048, 128, make_exl3_shape(512, 10)), Exl3DownTile::bm64);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(2048, 128, make_exl3_shape(256, 8)), Exl3DownTile::bm64);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(127, 128, make_exl3_shape(1, 1)), Exl3DownTile::bm64);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(128, 128, make_exl3_shape(1, 1)), Exl3DownTile::bm128);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(4096, 128, make_exl3_shape(256, 8)), Exl3DownTile::bm128);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(2048, 128, make_exl3_shape(128, 8)), Exl3DownTile::bm128);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(8192, 128, make_exl3_shape(512, 10)), Exl3DownTile::bm128);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(32768, 128, make_exl3_shape(256, 8)), Exl3DownTile::bm128);
    SEPPIA_TEST_EQ(pick_exl3_down_tile(32768, 64, make_exl3_shape(256, 8)), Exl3DownTile::bm64);
    SEPPIA_TEST_EQ(
        pick_exl3_down_tile(32768, 128, make_exl3_shape(256, 8), Exl3DownTile::bm64),
        Exl3DownTile::bm64);
    SEPPIA_TEST_EQ(
        pick_exl3_down_tile(2048, 64, make_exl3_shape(512, 10), Exl3DownTile::bm128),
        Exl3DownTile::bm128);

    constexpr std::array<std::pair<int, int>, 7> k_hidden_tiles = {{
        {768, 48},
        {2048, 128},
        {2304, 144},
        {3072, 192},
        {4096, 256},
        {5120, 320},
        {7168, 448},
    }};
    for (const auto& [hidden, expected_tiles] : k_hidden_tiles) {
        SEPPIA_TEST_EQ(down_tiles(hidden), expected_tiles);
    }
    SEPPIA_TEST_EQ(down_tiles(2050), 129);
    SEPPIA_TEST_EQ(down_tiles(0), 0);
}

void test_mtp_slot_pool_budget_and_window_invariants() {
    using namespace seppia::spec;

    MtpSlotPoolSpec nc_spec{};
    nc_spec.max_slots = 32;
    nc_spec.min_slots = 2;
    nc_spec.slot0_ctx_tokens = 32768;
    nc_spec.extra_slot_ctx_tokens = 4096;
    nc_spec.slot0_planes = MtpPlaneBytes{
        .k_bytes = 32768u * 1024u,
        .v_bytes = 32768u * 1024u,
        .aux_bytes = 32768u * 64u,
        .extra_plane_bytes = 32768u * 128u,
    };
    nc_spec.extra_planes = MtpPlaneBytes{
        .k_bytes = 4096u * 1024u,
        .v_bytes = 4096u * 1024u,
        .aux_bytes = 4096u * 64u,
        .extra_plane_bytes = 4096u * 128u,
    };
    nc_spec.pending_h_bytes = 5120u * sizeof(uint16_t);
    nc_spec.extra_vram_budget_bytes = std::size_t{128} << 20;
    nc_spec.paged_kv = true;
    nc_spec.kv_page_tokens = 16;

    int tight_slots = 0;
    const auto tight_caps = plan_mtp_slot_caps(nc_spec, 32, std::size_t{16} << 20, tight_slots);
    SEPPIA_TEST_CHECK(tight_slots >= 2);
    SEPPIA_TEST_EQ(tight_caps.max_neural_slots, tight_slots);
    SEPPIA_TEST_CHECK(tight_caps.neural_slot_bytes > (std::size_t{8} << 20));

    int mid_slots = 0;
    const auto mid_caps = plan_mtp_slot_caps(nc_spec, 32, std::size_t{512} << 20, mid_slots);
    SEPPIA_TEST_CHECK(mid_slots >= 2 && mid_slots <= 16);
    SEPPIA_TEST_CHECK(static_cast<std::size_t>(mid_slots - 1) * mid_caps.neural_slot_bytes <=
                      nc_spec.extra_vram_budget_bytes);

    int solo_slots = 0;
    const auto solo_caps = plan_mtp_slot_caps(nc_spec, 1, std::size_t{4} << 30, solo_slots);
    SEPPIA_TEST_EQ(solo_slots, 1);
    SEPPIA_TEST_EQ(solo_caps.max_neural_slots, 1);

    MtpSlotPoolSpec pro_spec = nc_spec;
    pro_spec.extra_vram_budget_bytes = std::size_t{512} << 20;
    int pro_slots = 0;
    const auto pro_caps = plan_mtp_slot_caps(pro_spec, 32, std::size_t{40} << 30, pro_slots);
    SEPPIA_TEST_CHECK(pro_slots >= 16 && pro_slots <= 32);
    SEPPIA_TEST_EQ(pro_caps.max_neural_slots, pro_slots);

    constexpr std::size_t k_qwen4_page_bytes = 12288;
    const MtpRingSizing ring_96g =
        plan_mtp_ring_ctx(131072, 16, 16, k_qwen4_page_bytes, std::size_t{24} << 30,
                          std::size_t{96} << 30, 15);
    SEPPIA_TEST_EQ(ring_96g.slot0_ctx_tokens, 131072);
    SEPPIA_TEST_EQ(ring_96g.extra_slot_ctx_tokens, 131072);
    SEPPIA_TEST_CHECK(ring_96g.extra_vram_budget_bytes > (std::size_t{256} << 20));

    const MtpRingSizing ring_1m =
        plan_mtp_ring_ctx(1048576, 16, 16, k_qwen4_page_bytes, std::size_t{32} << 30,
                          std::size_t{96} << 30, 1);
    SEPPIA_TEST_EQ(ring_1m.slot0_ctx_tokens, 1048576);
    SEPPIA_TEST_EQ(ring_1m.extra_slot_ctx_tokens, 1048576);

    const MtpRingSizing ring_24g =
        plan_mtp_ring_ctx(131072, 16, 16, k_qwen4_page_bytes, std::size_t{1536} << 20,
                          std::size_t{24} << 30, 15);
    SEPPIA_TEST_EQ(ring_24g.slot0_ctx_tokens, 131072);
    SEPPIA_TEST_CHECK(ring_24g.extra_slot_ctx_tokens > 4096);
    SEPPIA_TEST_CHECK((ring_24g.extra_slot_ctx_tokens % 16) == 0);

    const MtpRingSizing ring_tight =
        plan_mtp_ring_ctx(131072, 16, 16, k_qwen4_page_bytes, std::size_t{64} << 20,
                          std::size_t{16} << 30, 15);
    SEPPIA_TEST_CHECK(ring_tight.slot0_ctx_tokens >= 16 && ring_tight.slot0_ctx_tokens < 131072);
    SEPPIA_TEST_CHECK(ring_tight.extra_slot_ctx_tokens >= 16 &&
                      ring_tight.extra_slot_ctx_tokens <= ring_tight.slot0_ctx_tokens);

    const MtpRingSizing ring_zero =
        plan_mtp_ring_ctx(131072, 64, 16, k_qwen4_page_bytes, 0, std::size_t{16} << 30, 15);
    SEPPIA_TEST_EQ(ring_zero.slot0_ctx_tokens, 64);
    SEPPIA_TEST_EQ(ring_zero.extra_slot_ctx_tokens, 64);
    SEPPIA_TEST_EQ(ring_zero.extra_vram_budget_bytes, std::size_t{0});

    for (int sid = 0; sid < 8; ++sid) {
        MtpWindow w{};
        w.max_ctx = (sid == 0) ? 8192 : 4096;
        w.reset();
        SEPPIA_TEST_EQ(w.pos_base, 0);
        SEPPIA_TEST_CHECK(w.contains(0));
        SEPPIA_TEST_CHECK(w.contains(w.max_ctx - 1));
        SEPPIA_TEST_CHECK(!w.contains(w.max_ctx));

        const int skip_fit = w.reanchor_for_prompt(0, 512);
        SEPPIA_TEST_EQ(skip_fit, 0);
        SEPPIA_TEST_EQ(w.pos_base, 0);

        const int skip_over = w.reanchor_for_prompt(0, w.max_ctx + 1000);
        SEPPIA_TEST_CHECK(skip_over > 0);
        SEPPIA_TEST_CHECK(w.contains(w.max_ctx + 999));

        const int pending_pos = w.pos_base + 123;
        const auto meta = w.encode_meta(pending_pos);
        SEPPIA_TEST_CHECK(w.can_adopt_meta(meta));
        int dec_pos = -1;
        int dec_base = -1;
        SEPPIA_TEST_CHECK(w.decode_meta(meta, dec_pos, dec_base));
        SEPPIA_TEST_EQ(dec_pos, pending_pos);
        SEPPIA_TEST_EQ(dec_base, w.pos_base);

        const std::array<int32_t, 2> bad_meta{w.pos_base + w.max_ctx, w.pos_base};
        SEPPIA_TEST_CHECK(!w.can_adopt_meta(bad_meta));
        w.reset();
        SEPPIA_TEST_EQ(w.pos_base, 0);
    }
}

void test_head_query_pruned_defaults_and_chunk_scratch_bounds() {
    const nn::HeadSampleQuery q{};
    SEPPIA_TEST_EQ(q.pruned_max_m, kernels::head::pruned::k_max_rows);
    SEPPIA_TEST_EQ(q.pruned_max_k, kernels::head::pruned::k_max_top_k);

    nn::HeadSampleQuery probe{};
    probe.m = kernels::head::pruned::k_max_rows;
    probe.top_k = 1;
    probe.has_pruned = true;
    SEPPIA_TEST_CHECK(nn::pick_head_path(probe) == nn::HeadSamplePath::pruned_argmax);

    constexpr std::size_t k_16mib = std::size_t{16} << 20;
    for (int cols : {1024, 2048, 2560, 4096, 5120, 7168, 8192}) {
        const std::size_t row_bytes = static_cast<std::size_t>(cols / 32) * 18u;
        const int budget_rows = static_cast<int>((k_16mib / row_bytes) & ~std::size_t{15u});
        const int chunk_rows = budget_rows >= 16 ? budget_rows : 16;
        const std::size_t scratch =
            kernels::dense::q4_0_s8tc_chunk_scratch_bytes(131072, cols, chunk_rows);
        SEPPIA_TEST_CHECK(scratch > 0 && scratch <= k_16mib);
    }
    SEPPIA_TEST_EQ(kernels::dense::q4_0_s8tc_chunk_scratch_bytes(0, 4096), std::size_t{0});
    SEPPIA_TEST_EQ(kernels::dense::q4_0_s8tc_chunk_scratch_bytes(1024, 30), std::size_t{0});
}

}  // namespace

int main() {
    return seppia::test::run("engine_contracts", [] {
        test_moe_decode_chunk_limit_ssot();
        test_mtp_slot_pool_budget_and_window_invariants();
        test_head_query_pruned_defaults_and_chunk_scratch_bounds();
    });
}
