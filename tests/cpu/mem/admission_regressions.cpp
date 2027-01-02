#include "cli/args.h"
#include "engine/options.h"
#include "mem/graph_cost.h"
#include "models/common/elastic_plan.h"
#include "models/common/registry.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "models/muse_glimmer/arch.h"
#include "models/nemochonk/arch.h"
#include "plan_fixtures.h"
#include "seppia/mem.h"
#include "spec/plan/mtp.h"
#include "spec/plan/timing.h"
#include "test_support.h"
#include "weights/io/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using test_fixtures::k_gib;
using test_fixtures::k_mib;
using weights::QuantFormat;

std::size_t write_checkpoints(const std::filesystem::path& target,
                              const std::filesystem::path& drafter) {
    std::filesystem::create_directories(target);
    std::filesystem::create_directories(drafter);
    test::write_text_file(target / "config.json",
        R"({"model_type":"qwen35","hidden_size":256,"intermediate_size":512,)"
        R"("num_hidden_layers":40,"num_attention_heads":2,"num_key_value_heads":1,)"
        R"("head_dim":128,"full_attention_interval":4,"vocab_size":512,"mtp_num_hidden_layers":0})");
    test::write_text_file(drafter / "config.json",
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":512,)"
        R"("num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,)"
        R"("head_dim":128,"vocab_size":512,"dflash_config":{"block_size":8,)"
        R"("target_layer_ids":[0],"mask_token_id":1,"selector_rank":128,"selector_top_k":16}})");
    std::vector<std::byte> data(512 * 256 * 2);
    std::vector<weights::safetensors::WriteTensor> tensors;
    std::size_t payload = 0;
    const auto add = [&](const char* name, std::vector<int64_t> shape) {
        std::size_t bytes = 2;
        for (auto dim : shape) bytes *= static_cast<std::size_t>(dim);
        tensors.push_back({name, weights::Storage::bf16, shape, std::span(data).first(bytes)});
        payload += bytes;
    };
    add("model.embed_tokens.weight", {512, 256});
    add("lm_head.weight", {512, 256});
    weights::safetensors::write_file(target / "model.safetensors", tensors);
    tensors.clear();
    payload = 0;
    add("fc.weight", {256, 256});
    add("hidden_norm.weight", {256});
    add("norm.weight", {256});
    add("candidate_selector.hidden_projection.weight", {128, 256});
    add("candidate_selector.predecessor_codebook", {512, 128});
    add("candidate_selector.successor_codebook", {512, 128});
    add("layers.0.input_layernorm.weight", {256});
    add("layers.0.post_attention_layernorm.weight", {256});
    add("layers.0.self_attn.q_norm.weight", {128});
    add("layers.0.self_attn.k_norm.weight", {128});
    add("layers.0.self_attn.q_proj.weight", {256, 256});
    add("layers.0.self_attn.k_proj.weight", {128, 256});
    add("layers.0.self_attn.v_proj.weight", {128, 256});
    add("layers.0.self_attn.o_proj.weight", {256, 256});
    add("layers.0.mlp.gate_proj.weight", {512, 256});
    add("layers.0.mlp.up_proj.weight", {512, 256});
    add("layers.0.mlp.down_proj.weight", {256, 512});
    weights::safetensors::write_file(drafter / "model.safetensors", tensors);
    return payload;
}

engine::PlanHardware hardware() {
    engine::PlanHardware hw;
    hw.devices.push_back(test_fixtures::make_gpu_by_vram(24));
    hw.host = test_fixtures::make_host();
    return hw;
}

nlohmann::json plan(const Options& options) {
    std::ostringstream out;
    std::ostringstream err;
    const int rc = cli::run_plan_options(options, true, hardware(), out, err);
    if (rc != 0) std::fprintf(stderr, "%s%s", err.str().c_str(), out.str().c_str());
    SEPPIA_TEST_EQ(rc, 0);
    const auto result = nlohmann::json::parse(out.str());
    SEPPIA_TEST_CHECK(result.at("is_feasible").get<bool>());
    return result;
}

std::size_t static_bytes(const Options& options) {
    return plan(options).at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
}

void check_auto_boundary(const engine::PlanHardware& hw) {
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.decode_scratch_bytes = 151;
    fp.prefill = mem::WorkingSet{73};
    mem::PlanRequest req{};
    req.ctx = {mem::CtxMode::auto_fit, 65536};
    req.kv_grow = false;
    req.kv_pool_floor_tokens = 16;
    req.vram_reserve_bytes = 0;
    req.kv_host_mode = tier::HostMode::disabled;
    for (int width : {1, 3, 7, 16, 29}) {
        for (std::size_t stride : {13u, 256u, 1023u}) {
            fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {width, stride, 137};
            for (int pages : {32, 63, 64, 65, 257}) {
                for (int edge : {-1, 0, 1}) {
                    const auto threshold = fp.static_dense_bytes +
                                           151 + 73 + 137 + pages * stride;
                    req.vram_budget_bytes = edge < 0 ? threshold - 1 : threshold + edge;
                    const auto p = mem::plan(hw.devices, hw.host, fp, req);
                    SEPPIA_TEST_CHECK(p.is_feasible);
                    const int expected = pages - (edge < 0);
                    SEPPIA_TEST_EQ(p.pool.kv.ctx_tokens, expected * width);
                    SEPPIA_TEST_EQ(p.pool.kv.reserved_pages, expected);
                }
            }
        }
    }
}

void check_suffix(const engine::PlanHardware& hw) {
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 65536, 0};
    fp.moe_layers.push_back({.layer = 0, .experts = 64, .top_k = 1,
                             .expert_slab_bytes = 128 * k_mib});
    mem::PlanRequest req{};
    req.ctx = {mem::CtxMode::auto_fit, 4096};
    req.kv_pool_floor_tokens = 16;
    req.vram_reserve_bytes = 0;
    req.vram_budget_bytes = 9 * k_gib;
    req.kv_host_mode = tier::HostMode::disabled;
    req.spill_mode = SpillMode::gpu;
    const auto plain = mem::plan(hw.devices, hw.host, fp, req);
    req.has_drafter = true;
    const auto suffix = mem::plan(hw.devices, hw.host, fp, req);
    SEPPIA_TEST_CHECK(plain.is_feasible && suffix.is_feasible);
    SEPPIA_TEST_EQ(plain.expert_layers.size(), 1u);
    SEPPIA_TEST_EQ(suffix.expert_layers.size(), 1u);
    SEPPIA_TEST_CHECK(plain.expert_layers.front().primary_vram_slots < 64);
    SEPPIA_TEST_EQ(suffix.expert_layers.front().primary_vram_slots,
                   plain.expert_layers.front().primary_vram_slots);
    SEPPIA_TEST_EQ(suffix.cards.front().expert_vram_bytes, plain.cards.front().expert_vram_bytes);
}

void check_inkling2_dspark_and_batch_scratch() {
    test::TempDir tmp("inkling2_dspark_probe");
    const auto model_dir = tmp.child("inkling2_model");
    std::filesystem::create_directories(model_dir);
    test::write_text_file(
        model_dir / "config.json",
        R"({"model_type":"inkling2","hidden_size":2304,"num_hidden_layers":24,)"
        R"("num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,)"
        R"("intermediate_size":1152,"num_experts":128,"num_experts_per_tok":8,)"
        R"("vocab_size":201024,"sliding_window":1024,"loop_start":6,"loop_end":18,)"
        R"("loop_passes":3,"max_position_embeddings":512000})");
    std::vector<std::byte> dummy(256 * 256 * 2, std::byte{0});
    const weights::safetensors::WriteTensor model_t{
        "model.llm.embed.weight", weights::Storage::bf16, {16, 256},
        std::span(dummy).first(16u * 256u * 2u)};
    weights::safetensors::write_file(model_dir / "model.safetensors", std::span(&model_t, 1));

    const auto dspark_path = model_dir / "mtp.safetensors";
    const std::array<weights::safetensors::WriteTensor, 2> dspark_ts{{
        {"fuse_weight", weights::Storage::bf16, {4, 4}, std::span(dummy).first(4u * 4u * 2u)},
        {"layers.0.mlp.gate_proj.weight", weights::Storage::bf16, {64, 256},
         std::span(dummy).first(64u * 256u * 2u)},
    }};
    weights::safetensors::write_file(dspark_path, dspark_ts);

    const auto arch = models::inkling2::ArchParams::production();
    const std::size_t rt_4k = models::inkling2::estimate_dspark_runtime_bytes(arch, 4096);
    const std::size_t rt_32k = models::inkling2::estimate_dspark_runtime_bytes(arch, 32768);
    const std::size_t rt_auto = models::inkling2::estimate_dspark_runtime_bytes(arch, 0);
    const std::size_t rt_auto_clamped =
        models::inkling2::estimate_dspark_runtime_bytes(arch, 0, 512 * k_mib);
    SEPPIA_TEST_CHECK(rt_4k > 0);
    SEPPIA_TEST_CHECK(rt_32k > rt_4k);
    SEPPIA_TEST_CHECK(rt_auto > rt_32k);
    SEPPIA_TEST_CHECK(rt_auto_clamped > 0 && rt_auto_clamped < rt_auto);

    const std::size_t batch_sm0 = models::inkling2::estimate_batch_scratch_base_bytes(arch, 0);
    const std::size_t batch_sm24 = models::inkling2::estimate_batch_scratch_base_bytes(arch, 24);
    const std::size_t batch_sm128 = models::inkling2::estimate_batch_scratch_base_bytes(arch, 128);
    const std::size_t batch_sm170 = models::inkling2::estimate_batch_scratch_base_bytes(arch, 170);
    SEPPIA_TEST_CHECK(batch_sm24 > 0);
    SEPPIA_TEST_CHECK(batch_sm128 >= batch_sm24);
    SEPPIA_TEST_CHECK(batch_sm170 >= batch_sm128);
    SEPPIA_TEST_CHECK(batch_sm0 >= batch_sm170);

    const auto detected = models::detect_model(model_dir);
    for (int sms : {0, 24, 128, 170}) {
        const std::size_t expected_base =
            models::inkling2::estimate_batch_scratch_base_bytes(arch, sms);
        for (int ctx : {0, 4096, 32768}) {
            for (kv::Format kv_fmt : {kv::Format::int8, kv::Format::seal4}) {
                models::FootprintProbeInput base_in{};
                base_in.model_path = model_dir;
                base_in.config = detected.config;
                base_in.facts = test_fixtures::make_gpu_by_vram(24).facts;
                base_in.facts.sms = sms;
                base_in.profile = mem::pick(base_in.facts, mem::Preset::auto_pick, {}, base_in.config);
                base_in.profile.precision.kv = kv_fmt;
                base_in.profile.ctx = ctx > 0 ? mem::CtxLimit{mem::CtxMode::fixed, ctx}
                                              : mem::CtxLimit{mem::CtxMode::auto_fit, 0};

                models::FootprintProbeInput no_draft = base_in;
                no_draft.has_drafter = false;
                no_draft.profile.drafter = spec::Kind::none;
                const auto fp_none = models::probe_footprint(detected, no_draft);

                models::FootprintProbeInput with_dspark = base_in;
                with_dspark.has_drafter = true;
                with_dspark.drafter_path = dspark_path;
                with_dspark.profile.drafter = spec::Kind::dspark;
                const auto fp_auto = models::probe_footprint(detected, with_dspark);

                models::FootprintProbeInput with_hybrid = with_dspark;
                with_hybrid.profile.drafter = spec::Kind::hybrid;
                const auto fp_hybrid = models::probe_footprint(detected, with_hybrid);
                SEPPIA_TEST_EQ(fp_hybrid.drafter.storage.minimum_bytes,
                               fp_auto.drafter.storage.minimum_bytes);

                models::FootprintProbeInput forced_none = with_dspark;
                forced_none.profile.drafter = spec::Kind::none;
                const auto fp_forced_none = models::probe_footprint(detected, forced_none);

                models::FootprintProbeInput forced_dflash = with_dspark;
                forced_dflash.profile.drafter = spec::Kind::dflash2;
                const auto fp_forced_dflash = models::probe_footprint(detected, forced_dflash);

                const auto& kv_fp = fp_auto.kv_by_format[static_cast<std::size_t>(kv_fmt)];
                SEPPIA_TEST_CHECK(kv_fp.fixed_bytes >= expected_base);
                SEPPIA_TEST_EQ(fp_auto.drafter.native, spec::Kind::dspark);
                SEPPIA_TEST_CHECK(fp_auto.drafter.storage.minimum_bytes >
                                  fp_forced_none.drafter.storage.minimum_bytes);
                SEPPIA_TEST_CHECK(fp_auto.drafter.storage.minimum_bytes <=
                                  fp_auto.drafter.storage.preferred_bytes);
                SEPPIA_TEST_EQ(fp_auto.decode_scratch_bytes, fp_none.decode_scratch_bytes);
                SEPPIA_TEST_EQ(fp_forced_none.drafter.storage.minimum_bytes,
                               fp_forced_dflash.drafter.storage.minimum_bytes);
            }
        }
    }
}

void check_elastic_fill_deferred_working_and_nemochonk_probe() {
    const std::size_t deferred = 160 * k_mib;
    const std::size_t kv_grow_res = 64 * k_mib;
    const std::size_t fill_reserve = mem::sat_add(kv_grow_res, deferred);
    SEPPIA_TEST_EQ(fill_reserve, 224 * k_mib);
    SEPPIA_TEST_EQ(mem::sat_add(mem::k_size_max - 16u, deferred), mem::k_size_max);

    models::StartupElasticFillInput tight{};
    tight.use_cuda_graphs = true;
    tight.can_become_direct = true;
    tight.num_layers = 40;
    tight.has_drafter = true;
    tight.pool.max_slots = 4;
    tight.pool.max_spec_verify_rows = 32;
    tight.pool.neural_slots = 4;
    tight.bytes_to_full_direct = 8 * k_gib;
    tight.steady_primary_floor_bytes = 512 * k_mib;
    tight.cur_free_bytes = 3 * k_gib;
    tight.cur_owned_bytes = 9 * k_gib;
    tight.budget_cap_bytes = 12 * k_gib;
    tight.reserved_vram_grow_bytes = fill_reserve;
    const auto tight_plan = models::plan_startup_elastic_fill(tight);
    SEPPIA_TEST_CHECK(tight_plan.should_fill);
    SEPPIA_TEST_CHECK(!tight_plan.allow_direct);
    SEPPIA_TEST_CHECK(tight_plan.fill_ceilings.floor_bytes >=
                      tight.steady_primary_floor_bytes + fill_reserve);
    SEPPIA_TEST_CHECK(tight_plan.fill_ceilings.cap_bytes.has_value());
    SEPPIA_TEST_CHECK(*tight_plan.fill_ceilings.cap_bytes <= 12 * k_gib - fill_reserve);

    const mem::ElasticFillHeadroom retry_hr = mem::plan_elastic_fill_headroom({
        .use_cuda_graphs = true,
        .graphs_captured = true,
        .reserved_vram_grow_bytes = fill_reserve,
    });
    SEPPIA_TEST_EQ(retry_hr.floor_bytes, fill_reserve);
    const auto retry_ceilings = models::compute_elastic_fill_ceilings(
        tight.steady_primary_floor_bytes, 12 * k_gib, tight.cur_free_bytes, tight.cur_owned_bytes,
        retry_hr);
    SEPPIA_TEST_EQ(retry_ceilings.floor_bytes, tight.steady_primary_floor_bytes + fill_reserve);
    SEPPIA_TEST_CHECK(retry_ceilings.cap_bytes.has_value());
    SEPPIA_TEST_CHECK(*retry_ceilings.cap_bytes <= 12 * k_gib - fill_reserve);

    models::StartupElasticFillInput high_vram = tight;
    high_vram.bytes_to_full_direct = 16 * k_gib;
    high_vram.cur_free_bytes = 36 * k_gib;
    high_vram.cur_owned_bytes = 56 * k_gib;
    high_vram.budget_cap_bytes = 92 * k_gib;
    const auto high_plan = models::plan_startup_elastic_fill(high_vram);
    SEPPIA_TEST_CHECK(high_plan.should_fill);
    SEPPIA_TEST_CHECK(high_plan.allow_direct);

    models::DetectedModel nc_det{};
    nc_det.family = models::ArchFamily::nemochonk;
    nc_det.config = models::nemochonk::default_nano_model_config();
    models::FootprintProbeInput nc_in{};
    nc_in.config = nc_det.config;
    nc_in.facts = test_fixtures::make_gpu_by_vram(24).facts;
    nc_in.facts.sms = 0;
    nc_in.profile = mem::pick(nc_in.facts, mem::Preset::auto_pick, {}, nc_in.config);
    nc_in.has_drafter = true;
    const auto fp_sm0 = models::probe_footprint(nc_det, nc_in);
    nc_in.facts.sms = 128;
    const auto fp_sm128 = models::probe_footprint(nc_det, nc_in);
    SEPPIA_TEST_CHECK(fp_sm0.decode_scratch_bytes > 0);
    SEPPIA_TEST_CHECK(fp_sm128.decode_scratch_bytes > fp_sm0.decode_scratch_bytes);
    SEPPIA_TEST_CHECK(fp_sm128.prefill.minimum_bytes <= fp_sm128.prefill.preferred_bytes);
    SEPPIA_TEST_CHECK(fp_sm128.prefill.minimum_bytes < 512 * k_mib);
    const std::size_t io_floor =
        models::nemochonk::layout_prefill_io(moe::k_spill_max_decode_rows, nc_det.config.hidden)
            .total_bytes;
    SEPPIA_TEST_CHECK(fp_sm128.prefill.minimum_bytes > io_floor);
}

void check_muse_glimmer_prefill_chunks_and_24g_batch4() {
    models::DetectedModel mg_det{};
    mg_det.family = models::ArchFamily::muse_glimmer;
    mg_det.config = models::muse_glimmer::default_model_config();

    std::size_t decode_ref = 0;
    for (int chunk : {0, 256, 512, 4096}) {
        models::FootprintProbeInput in{};
        in.config = mg_det.config;
        in.facts = test_fixtures::make_gpu_by_vram(24).facts;
        in.profile = mem::pick(in.facts, mem::Preset::auto_pick, {}, in.config);
        in.profile.prefill_chunk_tokens = chunk;
        in.has_drafter = true;
        in.drafter_tap_count = 5;
        const auto fp = models::probe_footprint(mg_det, in);
        const int want_max = chunk > 0 ? chunk : mem::Profile{}.prefill_chunk_tokens;
        const int want_min = std::min(want_max, 512);
        SEPPIA_TEST_EQ(fp.max_prefill_chunk_tokens, want_max);
        SEPPIA_TEST_EQ(fp.min_prefill_chunk_tokens, want_min);
        SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes <= fp.prefill.preferred_bytes);
        if (chunk == 4096) {
            SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes < fp.prefill.preferred_bytes);
        }
        if (decode_ref == 0) {
            decode_ref = fp.decode_scratch_bytes;
        } else {
            SEPPIA_TEST_EQ(fp.decode_scratch_bytes, decode_ref);
        }
    }

    models::FootprintProbeInput in24{};
    in24.config = mg_det.config;
    in24.facts = test_fixtures::make_gpu_by_vram(24).facts;
    in24.profile = mem::pick(in24.facts, mem::Preset::auto_pick, {}, in24.config);
    in24.profile.prefill_chunk_tokens = 4096;
    in24.has_drafter = true;
    in24.drafter_tap_count = 5;
    auto fp24 = models::probe_footprint(mg_det, in24);
    fp24.static_dense_bytes = 18 * k_gib;
    fp24.embed_bytes = 512 * k_mib;
    fp24.lm_head_bytes = 512 * k_mib;
    fp24.drafter.storage = mem::WorkingSet{384 * k_mib};

    const auto hw = hardware();
    mem::PlanRequest req{};
    req.ctx = {mem::CtxMode::fixed, 32768};
    req.kv_format = kv::Format::fp8;
    req.kv_grow = true;
    req.max_batch_slots = 4;
    req.is_max_batch_explicit = true;
    req.has_drafter = true;
    req.use_cuda_graphs = true;
    req.vram_reserve_bytes = 0;
    const auto planned = mem::plan(hw.devices, hw.host, fp24, req);
    SEPPIA_TEST_CHECK(planned.is_feasible);
    SEPPIA_TEST_CHECK(planned.pool.max_slots >= 4);
    SEPPIA_TEST_CHECK(planned.pool.kv.ctx_tokens >= 32768);

    mem::PlanRequest seal24 = req;
    seal24.ctx = {mem::CtxMode::auto_fit, 32768};
    seal24.kv_format = kv::Format::seal4;
    seal24.is_kv_format_explicit = true;
    seal24.max_decode_m = models::muse_glimmer::k_max_decode_m;
    seal24.solo_wide = mem::SoloWideMode::wide_suffix;
    seal24.pool_limits = mem::make_pool_limits({
        .max_slots = 32,
        .recommended_max_slots = 32,
        .checkpoint_slots = 16,
        .max_spec_verify_rows = nn::k_max_spec_verify_rows,
        .requested_max_batch_slots = 4,
        .use_multi_slot_spec = true,
        .max_neural_slots = 4,
        .max_suffix_slots = 32,
        .auto_expand_slots = false,
    });
    const auto planned_seal24 = mem::plan(hw.devices, hw.host, fp24, seal24);
    SEPPIA_TEST_CHECK(planned_seal24.is_feasible);
    SEPPIA_TEST_CHECK(planned_seal24.pool.max_spec_verify_rows >=
                      models::muse_glimmer::k_max_decode_m);

    const std::array<mem::DeviceSnapshot, 1> hw80{test_fixtures::make_gpu_by_vram(80)};
    mem::PlanRequest high_fp8 = seal24;
    high_fp8.kv_format = kv::Format::fp8;
    const auto planned_fp8_80 = mem::plan(hw80, hw.host, fp24, high_fp8);
    SEPPIA_TEST_CHECK(planned_fp8_80.is_feasible);
    SEPPIA_TEST_CHECK(planned_fp8_80.pool.max_spec_verify_rows >= nn::k_max_spec_verify_rows);
    const auto planned_seal_80 = mem::plan(hw80, hw.host, fp24, seal24);
    SEPPIA_TEST_CHECK(planned_seal_80.is_feasible);
    SEPPIA_TEST_CHECK(planned_seal_80.pool.max_spec_verify_rows >=
                      models::muse_glimmer::k_max_decode_m);
}

void check_mtp_warm_plan_dedup() {
    const std::array<spec::MtpGraphPlan, 7> sparse_in{{
        {.flags = 0u, .draft_vocab = 131072, .extra_bucket = 0u},
        {.flags = 1u | (0u << 8), .draft_vocab = 131072, .extra_bucket = 0u},
        {.flags = 1u | (1u << 8), .draft_vocab = 131072, .extra_bucket = 1u},
        {.flags = 1u | (1u << 8), .draft_vocab = 131072, .extra_bucket = 1u},
        {.flags = 1u | (2u << 8), .draft_vocab = 131072, .extra_bucket = 2u},
        {.flags = 0u, .draft_vocab = 131072, .extra_bucket = 0u},
        {.flags = 1u | (3u << 8), .draft_vocab = 131072, .extra_bucket = 3u},
    }};
    std::array<spec::MtpGraphPlan, spec::k_mtp_max_warm_graph_plans> sparse_out{};
    const std::size_t n_sparse = spec::dedup_mtp_warm_plans(sparse_in, 3, false, sparse_out);
    SEPPIA_TEST_EQ(n_sparse, std::size_t{5});
    SEPPIA_TEST_EQ(sparse_out[0].flags, uint64_t{0});
    SEPPIA_TEST_EQ(sparse_out[1].extra_bucket, uint8_t{0});
    SEPPIA_TEST_EQ(sparse_out[2].extra_bucket, uint8_t{1});
    SEPPIA_TEST_EQ(sparse_out[3].extra_bucket, uint8_t{2});
    SEPPIA_TEST_EQ(sparse_out[4].extra_bucket, uint8_t{3});

    const std::array<spec::MtpGraphPlan, 3> dense_in{{
        {.flags = 0u, .draft_vocab = 151936, .extra_bucket = 0u},
        {.flags = 0u, .draft_vocab = 151936, .extra_bucket = 0u},
        {.flags = uint64_t{1} << 20, .draft_vocab = 151936, .extra_bucket = 0u},
    }};
    std::array<spec::MtpGraphPlan, 2> dense_out{};
    const std::size_t n_dense = spec::dedup_mtp_warm_plans(dense_in, 3, false, dense_out);
    SEPPIA_TEST_EQ(n_dense, std::size_t{1});

    std::array<spec::MtpGraphPlan, 2> trunc_out{};
    const std::size_t n_trunc = spec::dedup_mtp_warm_plans(sparse_in, 3, false, trunc_out);
    SEPPIA_TEST_EQ(n_trunc, std::size_t{2});
}

void admission_regressions() {
    test::TempDir tmp("admission");
    const auto target = tmp.child("target");
    const auto drafter = tmp.child("neural");
    const auto payload = write_checkpoints(target, drafter);
    Options options{};
    options.model_path = target;
    options.max_batch_slots = 1;
    options.overrides.dense = QuantFormat::bf16;
    options.overrides.is_embed_host = false;
    options.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
    options.kv_grow = false;
    options.kv_pool_floor_tokens = 16;
    options.vram_reserve_bytes = 0;
    auto off = options;
    off.overrides.drafter = spec::Kind::none;
    auto df = options;
    df.overrides.drafter = spec::Kind::dflash2;
    df.overrides.draft = QuantFormat::bf16;
    df.drafter.weights_path = drafter;
    df.drafter.has_dflash2_suffix = false;
    const auto hw = hardware();
    const auto detected = models::detect_model(target);
    models::FootprintProbeInput in{};
    in.model_path = target;
    in.config = detected.config;
    in.facts = hw.devices.front().facts;
    in.profile = mem::pick(in.facts, mem::Preset::auto_pick, {}, in.config);
    in.profile.drafter = spec::Kind::dflash2;
    in.has_drafter = true;
    int failures = 0;
    const auto check = [&](const char* name, auto fn) {
        const int status = test::run(name, fn);
        std::fprintf(stderr, "ADMISSION %s %s\n", name, status == 0 ? "PASS" : "FAIL");
        failures += status != 0;
    };
    check("valid_source", [&] {
        in.drafter_path = drafter;
        (void)models::probe_footprint(detected, in);
        SEPPIA_TEST_EQ(plan(df).at("spec").at("kind"), "dflash2");
        SEPPIA_TEST_EQ(plan(off).at("spec").at("kind"), "none");
    });
    constexpr std::size_t k_ring_pair_bytes_per_token = 2 * 2 * 1 * 128 * 2;
    check("checkpoint_and_both_rings", [&] {
        const auto plain = static_bytes(off);
        const auto attached = static_bytes(df);
        SEPPIA_TEST_CHECK(attached >= plain);
        const auto charged = attached - plain;
        const auto required = payload + 4096 * k_ring_pair_bytes_per_token;
        std::fprintf(stderr, "drafter bytes charged=%zu payload=%zu required=%zu\n",
                     charged, payload, required);
        SEPPIA_TEST_CHECK(charged >= required);
    });
    check("exact_ring_slope", [&] {
        for (auto fmt : {QuantFormat::bf16, QuantFormat::int8, QuantFormat::int4}) {
            auto opt = df;
            opt.overrides.draft = fmt;
            opt.overrides.ctx->tokens = 16;
            const auto base = static_bytes(opt);
            for (int ctx : {17, 255, 1024, 4095, 4096, 4097, 8192}) {
                opt.overrides.ctx->tokens = ctx;
                SEPPIA_TEST_EQ(static_bytes(opt), base + (std::min(ctx, 4096) - 16) *
                                                         k_ring_pair_bytes_per_token);
            }
        }
    });
    check("ring_cap", [&] {
        auto opt = df;
        opt.overrides.ctx->tokens = 4097;
        SEPPIA_TEST_EQ(static_bytes(opt), static_bytes(df));
    });
    test::write_text_file(tmp.child("zero.gguf"), "");
    test::write_text_file(tmp.child("broken.gguf"), "GGUF");
    for (const char* name : {"missing", "zero.gguf", "broken.gguf"}) {
        check(name, [&] {
            in.drafter_path = tmp.child(name);
            SEPPIA_TEST_THROWS((void)models::probe_footprint(detected, in), std::exception);
        });
    }
    check("forced_without_source", [&] {
        auto forced = options;
        forced.overrides.draft = QuantFormat::int8;
        std::ostringstream out;
        std::ostringstream err;
        SEPPIA_TEST_EQ(cli::run_plan_options(forced, true, hardware(), out, err), 2);
        SEPPIA_TEST_CHECK(err.str().find("drafter") != std::string::npos);
    });
    check("resolved_graph", [&] {
        const auto automatic = plan(options);
        const auto plain = plan(off);
        SEPPIA_TEST_EQ(automatic.at("spec").at("kind"), "none");
        SEPPIA_TEST_EQ(automatic.at("cards").at(0).at("scratch_and_graph_bytes"),
                       plain.at("cards").at(0).at("scratch_and_graph_bytes"));
        SEPPIA_TEST_EQ(automatic.at("fitted_ctx_tokens"), plain.at("fitted_ctx_tokens"));
    });
    check("resolved_auto_context", [&] {
        auto bounded = options;
        bounded.overrides.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 512000};
        bounded.overrides.kv = kv::Format::fp8;
        bounded.vram_budget_bytes = k_gib;
        const auto automatic = plan(bounded);
        bounded.overrides.drafter = spec::Kind::none;
        const auto plain = plan(bounded);
        const auto expected = plain.at("fitted_ctx_tokens").get<int>();
        SEPPIA_TEST_CHECK(expected >= 16 && expected < bounded.overrides.ctx->tokens);
        SEPPIA_TEST_EQ(automatic.at("spec").at("kind"), "none");
        SEPPIA_TEST_EQ(automatic.at("fitted_ctx_tokens"), expected);
    });
    check("suffix_has_no_device_charge", [&] { check_suffix(hw); });
    check("auto_page_boundaries", [&] { check_auto_boundary(hw); });
    check("inkling2_dspark_and_batch_scratch", check_inkling2_dspark_and_batch_scratch);
    check("elastic_fill_deferred_working_and_nemochonk_probe",
          check_elastic_fill_deferred_working_and_nemochonk_probe);
    check("muse_glimmer_prefill_chunks_and_24g_batch4",
          check_muse_glimmer_prefill_chunks_and_24g_batch4);
    check("mtp_warm_plan_dedup", check_mtp_warm_plan_dedup);
    SEPPIA_TEST_EQ(failures, 0);
}

}  // namespace

int main() {
    return seppia::test::run("gpu_admission_regressions", admission_regressions);
}
