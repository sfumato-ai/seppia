#include "kernels/attn/gqa_qsa.h"
#include "models/common/dflash2_config.h"
#include "models/qwen4/arch.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

namespace attn = seppia::kernels::attn;
namespace df2 = seppia::dflash2;
namespace q4 = seppia::models::qwen4;
using seppia::ModelConfig;
using seppia::kv::Format;

void test_verify_stash() {
    using q4::StepKind;
    for (int rows = 1; rows <= 64; ++rows) {
        const auto bucket = q4::pick_solo_verify_rows(rows, 0);
        const int expected = rows <= 8 ? rows : rows <= 16 ? 16 : rows <= 20 ? 20
                           : rows <= 24 ? 24 : rows <= 32 ? 32 : rows <= 48 ? 48 : 64;
        SEPPIA_TEST_EQ(bucket, expected);
        for (int retained = 0; retained <= 65; ++retained) {
            SEPPIA_TEST_EQ(q4::valid_solo_commit(rows, retained), retained >= 1 && retained <= rows);
        }
        for (const auto& entry : seppia::kv::k_format_names) {
            const Format fmt = entry.second;
            const bool sealed = fmt == Format::seal4 || fmt == Format::seal42 ||
                                fmt == Format::seal3 || fmt == Format::seal2;
            for (auto mode : {StepKind::linear_decode, StepKind::solo_verify_only,
                              StepKind::solo_drafter_mega, StepKind::batch_verify}) {
                for (bool paged : {false, true}) {
                    q4::StepGraphKey key{};
                    key.mode = mode;
                    key.bucket_rows = bucket;
                    if (paged) key.flags = q4::k_step_flag_paged;
                    SEPPIA_TEST_CHECK(!key.uses_solo_stash(fmt, 0));
                    SEPPIA_TEST_EQ(key.uses_solo_stash(fmt, 2),
                                   sealed && paged && mode == StepKind::solo_verify_only && rows > 8);
                }
            }
        }
    }
}

void test_gqa_164k_kv_byte_sizing_and_formats() {
    constexpr int k_kv_heads = 2;
    constexpr int k_hd = attn::k_gqa_head_dim;
    constexpr std::array<int, 8> k_ctxs = {
        32768, 65536, 129024, 131072, 156000, 163840, 167936, 524288};

    SEPPIA_TEST_EQ(seppia::kv::parse("int8"), Format::int8);
    SEPPIA_TEST_EQ(seppia::kv::parse("q8_0"), Format::int8);
    SEPPIA_TEST_CHECK(attn::gqa_supports_kv_format(Format::int8));
    SEPPIA_TEST_CHECK(attn::gqa_supports_kv_format(Format::bf16));
    SEPPIA_TEST_CHECK(attn::gqa_supports_kv_format(Format::fp8));
    SEPPIA_TEST_CHECK(attn::gqa_supports_kv_format(Format::seal4));
    SEPPIA_TEST_CHECK(!attn::gqa_supports_kv_format(Format::k8v4));

    for (const Format fmt : {Format::int8, Format::bf16, Format::fp8, Format::seal4, Format::seal2}) {
        std::size_t prev_total = 0;
        for (const int ctx : k_ctxs) {
            const std::size_t kb = attn::gqa_k_bytes(fmt, ctx, k_kv_heads, k_hd);
            const std::size_t vb = attn::gqa_v_bytes(fmt, ctx, k_kv_heads, k_hd);
            const std::size_t ab = attn::gqa_aux_bytes(fmt, ctx, k_kv_heads, k_hd);
            const std::size_t tot = attn::gqa_visit_bytes(fmt, ctx, k_kv_heads, k_hd);
            SEPPIA_TEST_CHECK(kb > 0 && vb > 0);
            SEPPIA_TEST_EQ(tot, kb + vb + ab);
            SEPPIA_TEST_CHECK(tot > prev_total);
            prev_total = tot;

            if (fmt == Format::int8) {
                const std::size_t exp_kv =
                    static_cast<std::size_t>(ctx) * static_cast<std::size_t>(k_kv_heads) *
                    static_cast<std::size_t>(k_hd);
                const std::size_t exp_aux =
                    static_cast<std::size_t>(ctx) * static_cast<std::size_t>(k_kv_heads) *
                    attn::gqa_i8_aux_token_bytes(k_hd);
                SEPPIA_TEST_EQ(kb, exp_kv);
                SEPPIA_TEST_EQ(vb, exp_kv);
                SEPPIA_TEST_EQ(ab, exp_aux);
            } else if (fmt == Format::bf16) {
                SEPPIA_TEST_EQ(ab, std::size_t{0});
                SEPPIA_TEST_EQ(kb, static_cast<std::size_t>(ctx) * k_kv_heads * k_hd * 2u);
            }
        }
    }
}

void test_gqa_i8tc_sparse_boundary_and_u16_stride() {
    int32_t dummy_sel = 0;
    int64_t dummy_pos = 163840;

    attn::GqaPrefill args{};
    args.format = Format::int8;
    args.compress_ratio = attn::k_qsa_compress_ratio;
    args.top_blocks = 512;
    args.selected_blocks = &dummy_sel;
    args.shape = attn::GqaShape{16, 2, 256};

    constexpr int k_i8tc_max_tokens = attn::k_gqa_i8tc_max_bm_blocks * attn::k_qsa_compress_ratio;
    SEPPIA_TEST_EQ(k_i8tc_max_tokens, 129024);

    SEPPIA_TEST_CHECK(attn::can_group_sparse_u8_i8(args, 32768));
    SEPPIA_TEST_CHECK(attn::can_group_sparse_u8_i8(args, 65536));
    SEPPIA_TEST_CHECK(attn::can_group_sparse_u8_i8(args, k_i8tc_max_tokens));
    SEPPIA_TEST_CHECK(!attn::can_group_sparse_u8_i8(args, k_i8tc_max_tokens + 1));
    SEPPIA_TEST_CHECK(!attn::can_group_sparse_u8_i8(args, 131072));
    SEPPIA_TEST_CHECK(!attn::can_group_sparse_u8_i8(args, 156000));
    SEPPIA_TEST_CHECK(!attn::can_group_sparse_u8_i8(args, 163840));
    SEPPIA_TEST_CHECK(!attn::can_group_sparse_u8_i8(args, 167936));

    args.pos_dev = &dummy_pos;
    SEPPIA_TEST_CHECK(!attn::can_group_sparse_u8_i8(args, 65536));

    for (const int blocks : {8192, 16384, 32256, 32768, 39000, 40960, 41984, 41985}) {
        const std::size_t row_b = attn::qsa_prefill_u16_row_bytes(blocks);
        SEPPIA_TEST_EQ(row_b % 16u, std::size_t{0});
        SEPPIA_TEST_CHECK(row_b >= static_cast<std::size_t>(blocks) * sizeof(uint16_t));
        SEPPIA_TEST_CHECK(row_b < static_cast<std::size_t>(blocks + 8) * sizeof(uint16_t));
    }
}

void test_dflash2_164k_ring_sizing_and_wrap_caps() {
    df2::Config cfg{};
    cfg.num_layers = 5;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.block_size = 8;
    cfg.sliding_window = 2048;
    cfg.use_sliding_window = true;
    cfg.layer_is_sliding = {1, 1, 1, 1, 1};

    for (const int ctx : {32768, 65536, 131072, 156000, 163840, 167936}) {
        SEPPIA_TEST_EQ(cfg.effective_ring_slots(ctx, 0), 2048);
        for (int l = 0; l < cfg.num_layers; ++l) {
            SEPPIA_TEST_EQ(cfg.effective_ring_slots_for(l, ctx, 0), 2048);
        }
        const std::size_t expected =
            static_cast<std::size_t>(cfg.num_layers) * 2u * 2048u * 256u * sizeof(uint16_t);
        SEPPIA_TEST_EQ(cfg.total_kv_ring_bytes(ctx, 0), expected);
    }

    df2::Config mixed{};
    mixed.num_layers = 4;
    mixed.num_kv_heads = 4;
    mixed.head_dim = 128;
    mixed.block_size = 16;
    mixed.sliding_window = 2048;
    mixed.use_sliding_window = true;
    mixed.layer_is_sliding = {1, 0, 1, 0};

    SEPPIA_TEST_EQ(mixed.effective_ring_slots_for(0, 167936, 32768), 2048);
    SEPPIA_TEST_EQ(mixed.effective_ring_slots_for(1, 167936, 32768), 32768);
    SEPPIA_TEST_EQ(mixed.effective_ring_slots(167936, 32768), 32768);
    SEPPIA_TEST_EQ(mixed.effective_ring_slots(167936, 0), 167936);

    const std::size_t row_bytes = static_cast<std::size_t>(mixed.kv_dim()) * sizeof(uint16_t);
    const std::size_t capped_bytes = 2u * (2048u + 32768u) * 2u * row_bytes;
    SEPPIA_TEST_EQ(mixed.total_kv_ring_bytes(167936, 32768), capped_bytes);

    df2::Config huge{};
    huge.num_layers = 8;
    huge.num_kv_heads = 8;
    huge.head_dim = 128;
    huge.block_size = 16;
    huge.use_sliding_window = false;
    const std::size_t huge_bytes = huge.total_kv_ring_bytes(167936, 0);
    const std::size_t expected_huge =
        static_cast<std::size_t>(8) * 2u * static_cast<std::size_t>(167936) * 1024u * 2u;
    SEPPIA_TEST_EQ(huge_bytes, expected_huge);
    SEPPIA_TEST_CHECK(huge_bytes > (std::size_t{4} << 30));
}

void test_qwen4_164k_int8_qsa_plan_contracts() {
    const ModelConfig m = ModelConfig::qwen4_35b_a3b();
    const int pages_164k = 167936 / attn::k_kv_page_tokens;
    const std::size_t slot_i8 = q4::estimate_slot_state_bytes(m, Format::int8, true, pages_164k);
    const std::size_t slot_s4 = q4::estimate_slot_state_bytes(m, Format::seal4, true, pages_164k);
    const std::size_t verify_i8 = q4::estimate_spec_verify_row_bytes(m, Format::int8, true, 5);
    SEPPIA_TEST_CHECK(slot_i8 > 0 && slot_s4 > 0 && verify_i8 > 0);

    q4::FinalizeReserveInput fin{};
    fin.model = m;
    fin.kv_fmt = Format::int8;
    fin.max_ctx_tokens = 167936;
    fin.prefill_chunk_tokens = 2048;
    fin.has_ple = true;
    fin.enable_spec = true;
    fin.slot_state_bytes = slot_i8;
    fin.spec_verify_row_bytes = verify_i8;
    const std::size_t non_pf = q4::estimate_non_prefill_reserve_bytes(fin);
    const std::size_t full = q4::estimate_finalize_reserve_bytes(fin);
    SEPPIA_TEST_CHECK(non_pf > 0 && full > non_pf);

    const q4::MropePositions mrope = q4::build_mrope_positions(163832, 16, 0, {});
    SEPPIA_TEST_EQ(mrope.base_pos, 163832);
    SEPPIA_TEST_EQ(mrope.rope_pos_delta, int64_t{0});
    SEPPIA_TEST_EQ(mrope.thw.size(), std::size_t{48});
    SEPPIA_TEST_EQ(mrope.thw[0], 163832);
    SEPPIA_TEST_EQ(mrope.thw[45], 163847);
}

}  // namespace

int main() {
    test_verify_stash();
    test_gqa_164k_kv_byte_sizing_and_formats();
    test_gqa_i8tc_sparse_boundary_and_u16_stride();
    test_dflash2_164k_ring_sizing_and_wrap_caps();
    test_qwen4_164k_int8_qsa_plan_contracts();
    std::printf("models_qsa_164k_contracts: PASS\n");
    return 0;
}
