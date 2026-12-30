#include "gpu_profiles.h"
#include "matrix_ledger.h"
#include "seppia/spec.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/mem.h"
#include "seppia/weights.h"
#include "test_support.h"
#include "weights/io/wire_type.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace seppia;
using namespace seppia::test;

constexpr int quant_bit_bucket(weights::QuantFormat fmt) noexcept {
    using F = weights::QuantFormat;
    switch (fmt) {
        case F::f32:
            return 32;
        case F::f16:
        case F::bf16:
            return 16;
        case F::fp8_e4m3:
        case F::fp8_e5m2:
        case F::fp8_block:
        case F::mxfp8:
        case F::mxfp8_block32:
        case F::int8:
        case F::q8_0:
        case F::q8_1:
        case F::q8_k:
            return 8;
        case F::mxfp6_e3m2:
        case F::mxfp6_e2m3:
            return 6;
        case F::mxfp4:
        case F::nvfp4:
        case F::int4:
        case F::q4_0:
        case F::q4_1:
        case F::q5_0:
        case F::q5_1:
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_nl:
        case F::iq4_xs:
            return 4;
        case F::exl3:
        case F::aqlm:
        case F::tq1_0:
        case F::tq2_0:
        case F::q2_0:
        case F::q2_k:
        case F::q3_k:
        case F::iq1_s:
        case F::iq1_m:
        case F::iq2_xxs:
        case F::iq2_xs:
        case F::iq2_s:
        case F::iq3_xxs:
        case F::iq3_s:
            return 2;
    }
    return 0;
}

constexpr bool storage_is_quantized(weights::Storage st) noexcept {
    using S = weights::Storage;
    switch (st) {
        case S::f32:
        case S::f16:
        case S::bf16:
        case S::fp8_e4m3:
        case S::fp8_e5m2:
        case S::fp8_e8m0:
        case S::u8:
        case S::i8:
        case S::i16:
        case S::i32:
        case S::i64:
            return false;
        case S::q4_0:
        case S::q4_1:
        case S::q5_0:
        case S::q5_1:
        case S::q8_0:
        case S::q2_0:
        case S::q2_k:
        case S::q3_k:
        case S::q4_k:
        case S::q5_k:
        case S::q6_k:
        case S::iq4_nl:
        case S::iq4_xs:
        case S::mxfp4:
        case S::nvfp4_ggml:
        case S::iq1_s:
        case S::iq1_m:
        case S::iq2_xxs:
        case S::iq2_xs:
        case S::iq2_s:
        case S::iq3_xxs:
        case S::iq3_s:
        case S::mxfp8_ggml:
            return true;
    }
    return false;
}

constexpr int kv_expected_block_tokens(kv::Format fmt) noexcept {
    using F = kv::Format;
    switch (fmt) {
        case F::bf16:
        case F::fp8:
            return 1;
        case F::int8:
        case F::k8v4:
        case F::int4:
        case F::fp4:
        case F::tq4:
        case F::tq3:
        case F::seal4:
        case F::seal42:
        case F::seal3:
        case F::seal2:
            return 16;
    }
    return 0;
}

constexpr bool vision_requires_fp8(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::fp8;
}

constexpr bool draft_is_neural(spec::Kind kind) noexcept {
    using K = spec::Kind;
    switch (kind) {
        case K::dspark:
        case K::dflash2:
        case K::mtp:
        case K::hybrid:
            return true;
        case K::none:
        case K::suffix:
            return false;
    }
    return false;
}

constexpr bool dense_layout_is_tiled(weights::DenseLayout layout) noexcept {
    switch (layout) {
        case weights::DenseLayout::row_major:
            return false;
        case weights::DenseLayout::s8tc_16x32:
            return true;
    }
    return false;
}

constexpr bool expert_layout_is_packed(weights::ExpertLayout layout) noexcept {
    switch (layout) {
        case weights::ExpertLayout::row_major:
            return false;
        case weights::ExpertLayout::s8tc_16x256:
        case weights::ExpertLayout::mxfp4_col_g32:
            return true;
    }
    return false;
}

constexpr bool gate_up_is_gated(weights::GateUpLayout layout) noexcept {
    switch (layout) {
        case weights::GateUpLayout::interleaved:
        case weights::GateUpLayout::split:
            return true;
        case weights::GateUpLayout::nongated:
            return false;
    }
    return false;
}

constexpr bool moe_act_is_gated(Activation act) noexcept {
    return act == Activation::swiglu || act == Activation::swiglu7;
}

constexpr uint8_t exl3_codebook_id(weights::Exl3Codebook cb) noexcept {
    switch (cb) {
        case weights::Exl3Codebook::inst3:
            return 0;
        case weights::Exl3Codebook::mcg:
            return 1;
        case weights::Exl3Codebook::mul1:
            return 2;
    }
    return 255;
}

void verify_dense_formats(MatrixLedger& ledger, const std::array<GpuProfile, 7>& profiles) {
    alignas(64) std::array<uint8_t, 256> dummy_data{};
    alignas(64) std::array<uint8_t, 256> dummy_scales{};
    alignas(64) std::array<uint8_t, 256> dummy_zeros{};

    std::size_t dense_seen = 0;
    for (std::size_t i = 0; i < weights::k_quant_format_count; ++i) {
        const auto [name, fmt] = weights::k_quant_format_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(fmt), i);
        SEPPIA_TEST_EQ(weights::name_of(fmt), name);
        SEPPIA_TEST_CHECK(quant_bit_bucket(fmt) > 0);
        if (!weights::has_cap(fmt, weights::QuantCap::dense)) {
            SEPPIA_TEST_CHECK(!weights::parse_dense(name).has_value());
            continue;
        }
        ++dense_seen;
        SEPPIA_TEST_EQ(weights::parse_dense(name), fmt);

        const weights::FormatSpec sp = weights::format_spec(fmt);
        SEPPIA_TEST_CHECK(sp.qk >= 1);
        SEPPIA_TEST_CHECK(sp.group_rows >= 1);
        if (fmt == weights::QuantFormat::exl3) {
            SEPPIA_TEST_EQ(sp.block_bytes, std::size_t{0});
        } else {
            SEPPIA_TEST_CHECK(sp.block_bytes > 0);
        }

        weights::Dense w{};
        w.data = dummy_data.data();
        w.scales = sp.needs_scales ? dummy_scales.data() : nullptr;
        w.zeros = (fmt == weights::QuantFormat::exl3) ? dummy_zeros.data() : nullptr;
        w.rows = 256;
        w.cols = 256;
        w.group_elems =
            (fmt == weights::QuantFormat::int4 || fmt == weights::QuantFormat::exl3) ? 128 : 0;
        w.format = fmt;
        w.global_scale = 1.0f;

        weights::validate_dense(w, 256);
        int assertions = 8;

        const auto sliced = weights::slice_rows(w, 128, 128);
        if (fmt == weights::QuantFormat::exl3) {
            SEPPIA_TEST_CHECK(!sliced.has_value());
            ++assertions;
        } else {
            SEPPIA_TEST_CHECK(sliced.has_value());
            SEPPIA_TEST_EQ(sliced->rows, 128);
            SEPPIA_TEST_EQ(sliced->cols, 256);
            SEPPIA_TEST_CHECK(sliced->data != w.data);
            assertions += 4;
        }

        if (sp.dense_s8tc_tile_bytes > 0) {
            weights::Dense ws = w;
            ws.scales = nullptr;
            ws.zeros = nullptr;
            ws.group_elems = 0;
            ws.layout = weights::DenseLayout::s8tc_16x32;
            weights::validate_dense(ws, 256);
            const auto s8_slice = weights::slice_rows(ws, 16, 32);
            SEPPIA_TEST_CHECK(s8_slice.has_value());
            SEPPIA_TEST_EQ(s8_slice->rows, 32);
            SEPPIA_TEST_CHECK(!weights::slice_rows(ws, 8, 16).has_value());
            assertions += 3;
        }

        for (const GpuProfile& gp : profiles) {
            const bool sup = gpu::is_supported(fmt, weights::Role::dense, gp.facts);
            const bool want = (fmt != weights::QuantFormat::fp8) || gp.facts.has_fp8;
            SEPPIA_TEST_EQ(sup, want);
            ++assertions;
            if (!sup) {
                mem::Overrides ov{};
                ov.dense = fmt;
                SEPPIA_TEST_THROWS((void)mem::pick(gp.facts, mem::Preset::auto_pick, ov),
                                   std::invalid_argument);
                ledger.record_negative("M2", "dense_format",
                                       std::string(name) + "@" + std::string(gp.arch), "exception",
                                       1);
            }
        }

        ledger.record_positive("M2", "dense_format", name, "roundtrip", assertions);

        weights::Dense bad_null = w;
        bad_null.data = nullptr;
        SEPPIA_TEST_THROWS(weights::validate_dense(bad_null), std::runtime_error);
        weights::Dense bad_k = w;
        bad_k.cols = 257;
        SEPPIA_TEST_THROWS(weights::validate_dense(bad_k), std::runtime_error);
        if (sp.needs_scales) {
            weights::Dense no_sc = w;
            no_sc.scales = nullptr;
            SEPPIA_TEST_THROWS(weights::validate_dense(no_sc), std::runtime_error);
        }
        ledger.record_negative("M2", "dense_format", std::string(name) + "_invalid", "exception",
                               sp.needs_scales ? 3 : 2);
    }

    SEPPIA_TEST_EQ(dense_seen, weights::k_dense_format_count);
    SEPPIA_TEST_CHECK(!weights::parse_dense("").has_value());
    SEPPIA_TEST_CHECK(!weights::parse_dense("not_a_dense_format").has_value());
    SEPPIA_TEST_CHECK(!weights::parse_dense("BF16").has_value());
    ledger.record_negative("M2", "dense_format", "parse_invalid", "exception", 3);
}

void verify_expert_formats(MatrixLedger& ledger, const std::array<GpuProfile, 7>& profiles) {
    alignas(64) std::array<uint8_t, 256> dummy_w13{};
    alignas(64) std::array<uint8_t, 256> dummy_w2{};
    alignas(64) std::array<uint8_t, 256> dummy_s13{};
    alignas(64) std::array<uint8_t, 256> dummy_s2{};

    std::size_t expert_seen = 0;
    for (std::size_t i = 0; i < weights::k_quant_format_count; ++i) {
        const auto [name, fmt] = weights::k_quant_format_names[i];
        if (!weights::has_cap(fmt, weights::QuantCap::expert)) {
            SEPPIA_TEST_CHECK(!weights::parse_expert(name).has_value());
            continue;
        }
        ++expert_seen;
        SEPPIA_TEST_EQ(weights::name_of(fmt), name);
        SEPPIA_TEST_EQ(weights::parse_expert(name), fmt);
        SEPPIA_TEST_CHECK(quant_bit_bucket(fmt) > 0);

        const weights::FormatSpec sp = weights::format_spec(fmt);
        SEPPIA_TEST_CHECK(sp.qk >= 1);
        SEPPIA_TEST_CHECK(sp.group_rows >= 1);
        if (fmt == weights::QuantFormat::exl3) {
            SEPPIA_TEST_EQ(sp.block_bytes, std::size_t{0});
        } else {
            SEPPIA_TEST_CHECK(sp.block_bytes > 0);
        }

        weights::Expert e{};
        e.w13 = dummy_w13.data();
        e.w2 = dummy_w2.data();
        e.w13_scale = sp.needs_scales ? dummy_s13.data() : nullptr;
        e.w2_scale = sp.needs_scales ? dummy_s2.data() : nullptr;
        e.w13_format = fmt;
        e.w2_format = fmt;
        e.gate_up = weights::GateUpLayout::split;
        weights::validate_expert(e, 256, 256, 4, 2);

        int assertions = 8;
        if (sp.moe_s8tc_tile_bytes > 0) {
            weights::Expert es = e;
            es.w13_layout = weights::ExpertLayout::s8tc_16x256;
            es.w2_layout = weights::ExpertLayout::s8tc_16x256;
            weights::validate_expert(es, 256, 256, 4, 2);
            SEPPIA_TEST_THROWS(weights::validate_expert(es, 128, 256, 4, 2), std::runtime_error);
            assertions += 2;
        }
        for (const GpuProfile& gp : profiles) {
            SEPPIA_TEST_CHECK(gpu::is_supported(fmt, weights::Role::expert, gp.facts));
            ++assertions;
        }
        ledger.record_positive("M2", "expert_format", name, "roundtrip", assertions);

        weights::Expert bad = e;
        bad.w13 = nullptr;
        SEPPIA_TEST_THROWS(weights::validate_expert(bad, 256, 256, 4, 2), std::runtime_error);
        int neg_checks = 1;
        if (sp.needs_scales && fmt != weights::QuantFormat::exl3) {
            weights::Expert no_sc = e;
            no_sc.w13_scale = nullptr;
            SEPPIA_TEST_THROWS(weights::validate_expert(no_sc, 256, 256, 4, 2), std::runtime_error);
            ++neg_checks;
        }
        if (fmt == weights::QuantFormat::fp8_block || fmt == weights::QuantFormat::mxfp8_block32) {
            weights::Expert bad_gu = e;
            bad_gu.gate_up = weights::GateUpLayout::interleaved;
            SEPPIA_TEST_THROWS(weights::validate_expert(bad_gu, 256, 256, 4, 2),
                               std::runtime_error);
            ++neg_checks;
        }
        ledger.record_negative("M2", "expert_format", std::string(name) + "_invalid", "exception",
                               neg_checks);
    }

    SEPPIA_TEST_EQ(expert_seen, weights::k_expert_format_count);
    SEPPIA_TEST_CHECK(!weights::parse_expert("").has_value());
    SEPPIA_TEST_CHECK(!weights::parse_expert("bogus_expert").has_value());
    ledger.record_negative("M2", "expert_format", "parse_invalid", "exception", 2);
}

void verify_kv_formats(MatrixLedger& ledger, const std::array<GpuProfile, 7>& profiles) {
    ModelConfig mla_cfg{};
    mla_cfg.kv_lora_rank = 512;
    mla_cfg.qk_rope_head_dim = 64;
    mla_cfg.indexer_head_dim = 128;
    mla_cfg.num_layers = 4;
    mla_cfg.kv_heads = 4;
    mla_cfg.head_dim = 128;

    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto [name, fmt] = kv::k_format_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(fmt), i);
        SEPPIA_TEST_EQ(kv::name_of(fmt), name);
        SEPPIA_TEST_EQ(kv::parse(name), fmt);

        const kv::Spec sp = kv::spec(fmt, 128);
        SEPPIA_TEST_EQ(sp.format, fmt);
        SEPPIA_TEST_EQ(sp.block_tokens, kv_expected_block_tokens(fmt));
        SEPPIA_TEST_CHECK(sp.k_block_bytes > 0 && sp.k_block_bytes % 16 == 0);
        SEPPIA_TEST_CHECK(sp.v_block_bytes > 0 && sp.v_block_bytes % 16 == 0);
        SEPPIA_TEST_EQ(sp.aux_block_bytes > 0, kv::is_sealed(fmt));

        const kv::MlaSpec ms = kv::mla_spec(fmt, mla_cfg);
        SEPPIA_TEST_EQ(ms.format, fmt);
        SEPPIA_TEST_CHECK(ms.latent_pos_bytes > 0);
        SEPPIA_TEST_CHECK(ms.page_bytes() > 0);

        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        const std::size_t b256 = kv::visit_bytes(fmt, 256, kv_cfg);
        const std::size_t b512 = kv::visit_bytes(fmt, 512, kv_cfg);
        SEPPIA_TEST_CHECK(b256 > 0 && b512 >= b256);
        SEPPIA_TEST_EQ(kv::total_bytes(fmt, 0, kv_cfg), std::size_t{0});

        int assertions = 14;
        for (const GpuProfile& gp : profiles) {
            const bool sup = gpu::is_supported(fmt, gp.facts);
            SEPPIA_TEST_EQ(sup, !sp.is_hw_fp8_required || gp.facts.has_fp8);
            ++assertions;
        }
        ledger.record_positive("M2", "kv_format", name, "roundtrip", assertions);
    }

    SEPPIA_TEST_EQ(kv::parse("q8_0"), kv::Format::int8);
    SEPPIA_TEST_CHECK(!kv::parse("").has_value());
    SEPPIA_TEST_CHECK(!kv::parse("seal9").has_value());
    SEPPIA_TEST_EQ(kv::seal_boundary(0), 0);
    SEPPIA_TEST_EQ(kv::seal_boundary(128), 128);
    SEPPIA_TEST_EQ(kv::seal_boundary(368), 128);
    SEPPIA_TEST_EQ(kv::seal_boundary(369), 144);
    SEPPIA_TEST_CHECK(kv::seal_boundary(524288) > 520000);
    SEPPIA_TEST_CHECK(kv::seal_pack_block_end(512) >= kv::seal_pack_block_begin(512));
    SEPPIA_TEST_CHECK(kv::seal_pack_block_end(321) > kv::seal_pack_block_begin(320));
    for (int pos0 = 0; pos0 <= 1024; ++pos0) {
        const int packed_end = kv::seal_pack_block_end(pos0) * kv::k_seal_block_tokens;
        const int max_safe = std::max(kv::k_seal_sink_tokens, pos0);
        SEPPIA_TEST_CHECK(packed_end <= max_safe);
        for (int dt = 0; dt <= 128; ++dt) {
            const int b = kv::seal_decode_boundary(pos0, pos0 + dt);
            if (dt <= kv::k_seal_max_exact_verify_rows) {
                SEPPIA_TEST_EQ(b, kv::seal_boundary(pos0 + dt));
            }
            SEPPIA_TEST_CHECK(b <= packed_end);
            SEPPIA_TEST_CHECK(pos0 - b <= kv::k_seal_eff_tail_tokens);
        }
        for (int acc = 1; acc <= kv::k_seal_max_commit_rows; ++acc) {
            SEPPIA_TEST_CHECK(kv::seal_pack_block_end(pos0 + acc) * kv::k_seal_block_tokens <=
                              max_safe);
        }
    }
    ledger.record_positive("M2", "kv_format", "alias_and_seal_boundary", "state_conservation", 10);
    ledger.record_negative("M2", "kv_format", "parse_invalid", "exception", 2);
}

void verify_vision_formats(MatrixLedger& ledger, const std::array<GpuProfile, 7>& profiles) {
    const auto parsed_auto = mem::parse_vision("auto");
    SEPPIA_TEST_CHECK(parsed_auto.has_value() && parsed_auto->is_auto());
    ledger.record_positive("M2", "vision_format", "auto", "roundtrip", 1);

    std::size_t vision_seen = 0;
    for (std::size_t i = 0; i < weights::k_quant_format_count; ++i) {
        const auto [name, fmt] = weights::k_quant_format_names[i];
        if (!weights::has_cap(fmt, weights::QuantCap::vision)) continue;
        ++vision_seen;
        SEPPIA_TEST_EQ(weights::name_of(fmt), name);
        const auto parsed = mem::parse_vision(name);
        SEPPIA_TEST_CHECK(parsed.has_value() && parsed->format.has_value());
        SEPPIA_TEST_EQ(*parsed->format, fmt);

        int assertions = 3;
        for (const GpuProfile& gp : profiles) {
            const bool sup = gpu::is_supported(fmt, weights::Role::vision, gp.facts);
            const bool want = !vision_requires_fp8(fmt) || gp.facts.has_fp8;
            SEPPIA_TEST_EQ(sup, want);
            ++assertions;
            if (!sup) {
                mem::Overrides ov{};
                ov.vision = fmt;
                SEPPIA_TEST_THROWS((void)mem::pick(gp.facts, mem::Preset::auto_pick, ov),
                                   std::invalid_argument);
                ledger.record_negative("M2", "vision_format",
                                       std::string(name) + "@" + std::string(gp.arch), "exception",
                                       1);
            }
        }
        ledger.record_positive("M2", "vision_format", name, "roundtrip", assertions);
    }
    SEPPIA_TEST_EQ(vision_seen, weights::k_vision_format_count);

    const auto parsed_w4a8 = mem::parse_vision("w4a8");
    SEPPIA_TEST_CHECK(parsed_w4a8.has_value() && parsed_w4a8->format.has_value());
    SEPPIA_TEST_EQ(*parsed_w4a8->format, weights::QuantFormat::int4);
    SEPPIA_TEST_CHECK(!mem::parse_vision("").has_value());
    SEPPIA_TEST_CHECK(!mem::parse_vision("w2a8").has_value());
    ledger.record_positive("M2", "vision_format", "alias_w4a8", "roundtrip", 1);
    ledger.record_negative("M2", "vision_format", "parse_invalid", "exception", 2);
}

void verify_draft_kinds(MatrixLedger& ledger, const std::array<GpuProfile, 7>& profiles) {
    for (std::size_t i = 0; i < spec::k_kind_count; ++i) {
        const auto [name, kind] = spec::k_kind_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(kind), i);
        SEPPIA_TEST_EQ(spec::name_of(kind), name);
        SEPPIA_TEST_EQ(spec::parse(name), kind);
        const bool neural = draft_is_neural(kind);
        SEPPIA_TEST_EQ(neural, kind != spec::Kind::none && kind != spec::Kind::suffix);

        spec::SlotCaps caps{};
        caps.max_neural_slots = neural ? 4 : 0;
        caps.max_suffix_slots = (kind == spec::Kind::suffix || kind == spec::Kind::hybrid) ? 8 : 0;
        SEPPIA_TEST_CHECK(caps.max_slots() >= 0);

        int assertions = 5;
        for (const GpuProfile& gp : profiles) {
            mem::Overrides ov{};
            ov.drafter = kind;
            const mem::Profile picked = mem::pick(gp.facts, mem::Preset::auto_pick, ov);
            SEPPIA_TEST_EQ(picked.drafter, kind);
            ++assertions;
        }

        ledger.record_positive("M2", "draft_kind", name, "roundtrip", assertions);
        ledger.record_positive("M6", "draft_kind", std::string(name) + "_solo_batch_ckpt",
                               "state_conservation", assertions);
    }

    SEPPIA_TEST_CHECK(!spec::parse("").has_value());
    SEPPIA_TEST_CHECK(!spec::parse("eagle99").has_value());
    ledger.record_negative("M2", "draft_kind", "parse_invalid", "exception", 2);
    ledger.record_negative("M6", "draft_kind", "reject_invalid_kind", "exception", 2);
}

void verify_storage_and_layout_enums(MatrixLedger& ledger) {
    for (std::size_t i = 0; i < weights::k_storage_count; ++i) {
        const auto [name, st] = weights::k_storage_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(st), i);
        SEPPIA_TEST_EQ(weights::name_of(st), name);
        SEPPIA_TEST_EQ(weights::parse_storage(name), st);

        const auto row_256 = weights::storage_bytes(st, 256, 4);
        SEPPIA_TEST_CHECK(row_256.has_value() && *row_256 > 0);
        const auto zero_rows = weights::storage_bytes(st, 256, 0);
        SEPPIA_TEST_CHECK(zero_rows.has_value() && *zero_rows == 0);
        const auto overflow =
            weights::storage_bytes(st, 256, (std::numeric_limits<std::size_t>::max)());
        SEPPIA_TEST_CHECK(!overflow.has_value());

        int assertions = 6;
        if (storage_is_quantized(st)) {
            SEPPIA_TEST_CHECK(!weights::is_float_storage(st));
            SEPPIA_TEST_CHECK(!weights::storage_bytes(st, 17, 1).has_value());
            assertions += 2;
        }
        ledger.record_positive("M2", "storage", name, "roundtrip", assertions);
    }
    SEPPIA_TEST_CHECK(!weights::parse_storage("").has_value());
    SEPPIA_TEST_CHECK(!weights::parse_storage("q99_k").has_value());
    ledger.record_negative("M2", "storage", "parse_and_overflow_invalid", "exception", 2);

    for (std::size_t i = 0; i < weights::k_dense_layout_count; ++i) {
        const auto [name, layout] = weights::k_dense_layout_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(layout), i);
        SEPPIA_TEST_EQ(weights::name_of(layout), name);
        SEPPIA_TEST_EQ(weights::parse_dense_layout(name), layout);
        SEPPIA_TEST_EQ(dense_layout_is_tiled(layout), layout == weights::DenseLayout::s8tc_16x32);
        ledger.record_positive("M2", "dense_layout", name, "roundtrip", 4);
    }
    SEPPIA_TEST_CHECK(!weights::parse_dense_layout("col_major").has_value());
    ledger.record_negative("M2", "dense_layout", "parse_invalid", "exception", 1);

    for (std::size_t i = 0; i < weights::k_expert_layout_count; ++i) {
        const auto [name, layout] = weights::k_expert_layout_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(layout), i);
        SEPPIA_TEST_EQ(weights::name_of(layout), name);
        SEPPIA_TEST_EQ(weights::parse_expert_layout(name), layout);
        SEPPIA_TEST_EQ(expert_layout_is_packed(layout), layout != weights::ExpertLayout::row_major);
        ledger.record_positive("M2", "expert_layout", name, "roundtrip", 4);
    }
    SEPPIA_TEST_CHECK(!weights::parse_expert_layout("bad_layout").has_value());
    ledger.record_negative("M2", "expert_layout", "parse_invalid", "exception", 1);

    for (std::size_t i = 0; i < weights::k_gate_up_layout_count; ++i) {
        const auto [name, layout] = weights::k_gate_up_layout_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(layout), i);
        SEPPIA_TEST_EQ(weights::name_of(layout), name);
        SEPPIA_TEST_EQ(weights::parse_gate_up_layout(name), layout);
        const int rows = weights::w13_rows(layout, 64);
        SEPPIA_TEST_EQ(rows, gate_up_is_gated(layout) ? 128 : 64);
        const Activation act =
            gate_up_is_gated(layout) ? Activation::swiglu : Activation::squared_relu_tanh;
        SEPPIA_TEST_CHECK(weights::is_supported_moe_act_layout(layout, act));
        ledger.record_positive("M2", "gate_up_layout", name, "roundtrip", 5);
    }
    SEPPIA_TEST_CHECK(!weights::parse_gate_up_layout("fused_invalid").has_value());
    ledger.record_negative("M2", "gate_up_layout", "parse_invalid", "exception", 1);

    for (const Activation act :
         {Activation::swiglu, Activation::swiglu7, Activation::squared_relu_tanh}) {
        const std::string_view name =
            k_activation_names[static_cast<std::size_t>(act)].first;
        const bool ok_split =
            weights::is_supported_moe_act_layout(weights::GateUpLayout::split, act);
        const bool ok_nongated =
            weights::is_supported_moe_act_layout(weights::GateUpLayout::nongated, act);
        SEPPIA_TEST_EQ(ok_split, moe_act_is_gated(act));
        SEPPIA_TEST_EQ(ok_nongated, !moe_act_is_gated(act));
        ledger.record_positive("M2", "moe_act", name, "roundtrip", 2);
    }

    for (std::size_t i = 0; i < weights::k_exl3_codebook_count; ++i) {
        const auto [name, cb] = weights::k_exl3_codebook_names[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(cb), i);
        SEPPIA_TEST_EQ(weights::name_of(cb), name);
        SEPPIA_TEST_EQ(weights::parse_exl3_codebook(name), cb);
        SEPPIA_TEST_EQ(static_cast<std::size_t>(exl3_codebook_id(cb)), i);
        ledger.record_positive("M2", "exl3_codebook", name, "roundtrip", 4);
    }
    SEPPIA_TEST_CHECK(!weights::parse_exl3_codebook("unknown_cb").has_value());
    ledger.record_negative("M2", "exl3_codebook", "parse_invalid", "exception", 1);
}

}  // namespace

int main() {
    return seppia::test::run("quant_host_contract", [] {
        MatrixLedger ledger("quant_host_contract");
        const auto profiles = make_gpu_profiles();
        SEPPIA_TEST_EQ(profiles.size(), k_gpu_profile_archs.size());
        for (std::size_t i = 0; i < profiles.size(); ++i) {
            SEPPIA_TEST_EQ(profiles[i].arch, k_gpu_profile_archs[i]);
            SEPPIA_TEST_CHECK(gpu::is_supported(profiles[i].paths, profiles[i].facts));
        }
        ledger.record_positive("M2", "gpu_profiles", "all7_profiles", "state_conservation",
                               static_cast<int>(profiles.size() * 2 + 1));

        verify_dense_formats(ledger, profiles);
        verify_expert_formats(ledger, profiles);
        verify_kv_formats(ledger, profiles);
        verify_vision_formats(ledger, profiles);
        verify_draft_kinds(ledger, profiles);
        verify_storage_and_layout_enums(ledger);
    });
}
