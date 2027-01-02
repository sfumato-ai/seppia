#include "cli/args.h"
#include "core/os.h"
#include "engine/options.h"
#include "mem/graph_cost.h"
#include "mem/plan.h"
#include "models/common/model.h"
#include "models/inkling2/arch.h"
#include "models/muse_glimmer/arch.h"
#include "models/nemochonk/arch.h"
#include "models/qwen4/arch.h"
#include "plan_fixtures.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using test_fixtures::k_gib;
using test_fixtures::k_mib;

struct GpuTier {
    const char* name;
    int cc_major;
    int cc_minor;
    int sms;
    std::size_t vram_gib;
    bool has_fp8;
    bool has_pdl;
    bool has_block_scaled_mma;
};

constexpr std::array<GpuTier, 4> k_gpu_tiers = {{
    {"16G_sm86", 8, 6, 82, 16, false, false, false},
    {"24G_sm89", 8, 9, 128, 24, true, false, false},
    {"32G_sm120", 12, 0, 170, 32, true, true, false},
    {"96G_sm120a", 12, 0, 188, 96, true, true, true},
}};

mem::DeviceSnapshot make_tier_dev(const GpuTier& tier, std::optional<std::size_t> free_gib = std::nullopt) {
    mem::DeviceSnapshot d =
        test_fixtures::make_dev_gib(0, tier.vram_gib, free_gib.value_or(tier.vram_gib - 1u), false, false, true);
    d.facts.cc_major = tier.cc_major;
    d.facts.cc_minor = tier.cc_minor;
    d.facts.sms = tier.sms;
    d.facts.has_fp8 = tier.has_fp8;
    d.facts.has_pdl = tier.has_pdl;
    d.facts.has_block_scaled_mma = tier.has_block_scaled_mma;
    d.facts.can_map_host_memory = true;
    d.vmm_granularity_bytes = 2 * k_mib;
    return d;
}

Options parse_args(std::initializer_list<const char*> args) {
    cli::ArgParser ap("seppia", "test");
    cli::EngineFlags flags{};
    cli::add_engine_flags(ap, flags);
    std::vector<std::string> storage;
    storage.reserve(args.size());
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (const char* s : args) {
        storage.emplace_back(s);
        argv.push_back(storage.back().data());
    }
    ap.parse(static_cast<int>(argv.size()), argv.data());
    return cli::build_engine_options(ap, flags);
}

void assert_conservation(const mem::MemoryPlan& plan, const mem::DeviceSnapshot& dev,
                         const mem::HostSnapshot& host) {
    SEPPIA_TEST_CHECK(plan.is_feasible);
    SEPPIA_TEST_EQ(plan.cards.size(), std::size_t{1});
    const auto& c = plan.cards[0];
    SEPPIA_TEST_CHECK(c.estimated_free_vram_bytes >= c.vram_floor_bytes);
    const std::size_t avail = std::min(
        mem::physical_free_vram_bytes(dev.cuda_free_bytes, dev.nvml_free_bytes, dev.has_nvml_free,
                                      dev.is_wddm, dev.is_unified_memory),
        dev.total_vram_bytes);
    const std::size_t used = c.static_weights_bytes + c.expert_vram_bytes +
                             c.kv_initial_mapped_bytes + c.scratch_and_graph_bytes;
    SEPPIA_TEST_EQ(used + c.estimated_free_vram_bytes, avail);
    (void)host;
}

mem::ModelFootprint probe_real_family(const models::Family& fam, const mem::DeviceSnapshot& dev,
                                      bool has_drafter) {
    const ModelConfig cfg = fam.default_config();
    models::FootprintProbeInput in{};
    in.config = cfg;
    in.facts = dev.facts;
    in.profile = mem::pick(dev.facts, mem::Preset::auto_pick, {}, cfg);
    in.has_drafter = has_drafter;
    in.use_pruned_unembed = true;
    mem::ModelFootprint fp = fam.probe_footprint(in);
    if (fp.num_layers <= 0) fp.num_layers = cfg.num_layers;
    return fp;
}

void scale_weights_for_tier(mem::ModelFootprint& fp, const GpuTier& tier) {
    const std::size_t budget = (tier.vram_gib * k_gib) / 3u;
    const std::size_t dense_total = fp.static_dense_bytes + fp.embed_bytes + fp.lm_head_bytes +
                                    fp.pruned_unembed_bytes;
    if (dense_total > budget && dense_total > 0) {
        const double ratio = static_cast<double>(budget) / static_cast<double>(dense_total);
        fp.static_dense_bytes = std::max<std::size_t>(
            64 * k_mib, static_cast<std::size_t>(static_cast<double>(fp.static_dense_bytes) * ratio));
        fp.embed_bytes = static_cast<std::size_t>(static_cast<double>(fp.embed_bytes) * ratio);
        fp.lm_head_bytes = static_cast<std::size_t>(static_cast<double>(fp.lm_head_bytes) * ratio);
        fp.pruned_unembed_bytes =
            static_cast<std::size_t>(static_cast<double>(fp.pruned_unembed_bytes) * ratio);
    }
    if (!fp.moe_layers.empty()) {
        std::size_t total_exp = 0;
        for (const auto& l : fp.moe_layers) {
            total_exp += static_cast<std::size_t>(l.experts) * l.expert_slab_bytes;
        }
        const std::size_t exp_budget = (tier.vram_gib * k_gib) / 4u;
        if (total_exp > exp_budget && total_exp > 0) {
            const double ratio = static_cast<double>(exp_budget) / static_cast<double>(total_exp);
            for (auto& l : fp.moe_layers) {
                l.expert_slab_bytes = std::max<std::size_t>(
                    64u * 1024u,
                    static_cast<std::size_t>(static_cast<double>(l.expert_slab_bytes) * ratio));
            }
        }
    }
}

void test_kv_seven_format_ssot_and_migration_errors() {
    static_assert(seppia::kv::k_format_count == 7);
    static_assert(seppia::kv::is_auto_eligible(kv::Format::bf16));
    static_assert(seppia::kv::is_auto_eligible(kv::Format::fp8));
    static_assert(seppia::kv::is_auto_eligible(kv::Format::int8));
    static_assert(seppia::kv::is_auto_eligible(kv::Format::seal4));
    static_assert(!seppia::kv::is_auto_eligible(kv::Format::seal42));
    static_assert(!seppia::kv::is_auto_eligible(kv::Format::seal3));
    static_assert(!seppia::kv::is_auto_eligible(kv::Format::seal2));
    static_assert(!seppia::kv::is_auto_eligible(static_cast<kv::Format>(7)));
    static_assert(!seppia::kv::is_auto_eligible(static_cast<kv::Format>(255)));

    int runtime_family_count = 0;
    for (const models::Family& fam : models::families()) {
        if (!fam.caps.has_runtime) continue;
        ++runtime_family_count;
        SEPPIA_TEST_CHECK(fam.probe_footprint != nullptr);
    }
    SEPPIA_TEST_EQ(runtime_family_count, 6);

    const std::array<mem::Preset, 5> presets = {
        mem::Preset::auto_pick, mem::Preset::none, mem::Preset::rtx_3090,
        mem::Preset::rtx_4090, mem::Preset::rtx_5090};
    for (const GpuTier& tier : k_gpu_tiers) {
        const mem::DeviceSnapshot dev = make_tier_dev(tier);
        for (const mem::Preset preset : presets) {
            if (!tier.has_fp8 && preset == mem::Preset::rtx_5090) {
                SEPPIA_TEST_THROWS(
                    (void)mem::pick(dev.facts, preset, {}, ModelConfig::inkling2_mini()),
                    std::invalid_argument);
                continue;
            }
            const mem::Profile prof = mem::pick(dev.facts, preset, {}, ModelConfig::inkling2_mini());
            SEPPIA_TEST_CHECK(kv::is_supported_format(prof.precision.kv));
            SEPPIA_TEST_CHECK(kv::is_auto_eligible(prof.precision.kv));
            SEPPIA_TEST_EQ(prof.precision.kv,
                           tier.has_fp8 ? kv::Format::fp8 : kv::Format::int8);
        }
    }

    const std::array<std::pair<const char*, const char*>, 7> removed_cases = {{
        {"k8v4", "fp8, int8, or seal4"},
        {"int4", "seal4"},
        {"fp4", "seal4"},
        {"tq4", "seal4"},
        {"tq3", "seal3"},
        {"K8V4", "fp8, int8, or seal4"},
        {" TQ4 ", "seal4"},
    }};
    for (const auto& [name, hint] : removed_cases) {
        const std::string kv_arg = std::string("kv=") + name;
        const std::string compound_arg = std::string("dense=fp8,kv=") + name;
        auto expect_removed = [&](auto&& fn) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument& ex) {
                threw = true;
                const std::string msg = ex.what();
                SEPPIA_TEST_CHECK(msg.find("was removed") != std::string::npos);
                SEPPIA_TEST_CHECK(msg.find(hint) != std::string::npos);
            }
            SEPPIA_TEST_CHECK(threw);
        };
        expect_removed([&] { (void)parse_args({"seppia", "model", "--quant", kv_arg.c_str()}); });
        expect_removed(
            [&] { (void)parse_args({"seppia", "model", "--quant", compound_arg.c_str()}); });
        {
            const test::ScopedEnv guard("SEPPIA_QUANT", kv_arg.c_str());
            expect_removed([&] { (void)engine::options_from_env(); });
        }
        {
            const test::ScopedEnv guard("SEPPIA_KV", name);
            expect_removed([&] { (void)engine::options_from_env(); });
        }
    }

    for (const char* bad : {"kv=bogus", "kv="}) {
        bool threw = false;
        try {
            (void)parse_args({"seppia", "model", "--quant", bad});
        } catch (const std::invalid_argument& ex) {
            threw = true;
            const std::string msg = ex.what();
            SEPPIA_TEST_CHECK(msg.find("was removed") == std::string::npos);
        }
        SEPPIA_TEST_CHECK(threw);
    }

    SEPPIA_TEST_EQ(parse_args({"seppia", "model", "--quant", "kv=q8_0"}).overrides.kv,
                   std::optional<kv::Format>{kv::Format::int8});
    {
        const test::ScopedEnv guard("SEPPIA_KV", "q8_0");
        SEPPIA_TEST_EQ(engine::options_from_env().overrides.kv,
                       std::optional<kv::Format>{kv::Format::int8});
    }

    const mem::HostSnapshot host = test_fixtures::make_host(64, 48);
    for (const kv::Format bad : {static_cast<kv::Format>(7), static_cast<kv::Format>(255)}) {
        SEPPIA_TEST_CHECK(!kv::is_supported_format(bad));
        SEPPIA_TEST_THROWS((void)kv::require_format(bad, "test"), std::invalid_argument);
        Options bad_opt{};
        bad_opt.overrides.kv = bad;
        SEPPIA_TEST_THROWS(engine::validate_options(bad_opt), std::invalid_argument);
        for (const GpuTier& tier : k_gpu_tiers) {
            const mem::DeviceSnapshot dev = make_tier_dev(tier);
            SEPPIA_TEST_CHECK(!gpu::is_supported(bad, dev.facts));
            mem::Overrides ov{};
            ov.kv = bad;
            SEPPIA_TEST_THROWS((void)mem::pick(dev.facts, mem::Preset::auto_pick, ov),
                               std::invalid_argument);
            mem::ModelFootprint fp{};
            fp.default_kv_format = kv::Format::int8;
            fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 1024, 0};
            mem::PlanRequest req{};
            req.ctx = {mem::CtxMode::fixed, 1024};
            req.kv_format = bad;
            req.is_kv_format_explicit = true;
            const mem::MemoryPlan p = mem::plan(std::span{&dev, 1}, host, fp, req);
            SEPPIA_TEST_CHECK(!p.is_feasible);
        }
    }

    {
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        const std::string help = ap.help(true);
        for (const auto& [name, fmt] : kv::k_format_names) {
            (void)fmt;
            SEPPIA_TEST_CHECK(help.find(name) != std::string::npos);
        }
        for (const char* removed : {"k8v4", "tq4", "tq3"}) {
            SEPPIA_TEST_CHECK(help.find(removed) == std::string::npos);
        }
        const mem::DeviceSnapshot dev = make_tier_dev(k_gpu_tiers[1]);
        const models::Family* ink = models::find_family(models::ArchFamily::inkling2);
        SEPPIA_TEST_CHECK(ink != nullptr);
        mem::ModelFootprint fp = probe_real_family(*ink, dev, false);
        scale_weights_for_tier(fp, k_gpu_tiers[1]);
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 4096};
        req.kv_format = kv::Format::fp8;
        const mem::MemoryPlan plan = mem::plan(std::span{&dev, 1}, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        const std::string json_str = mem::format_plan(plan, true);
        const auto j = nlohmann::json::parse(json_str);
        SEPPIA_TEST_CHECK(j.at("is_feasible").get<bool>());
        for (const char* removed : {"k8v4", "tq4", "tq3"}) {
            SEPPIA_TEST_CHECK(json_str.find(removed) == std::string::npos);
        }
    }
}

void test_auto_kv_quality_floor_and_mla_rejections() {
    const mem::HostSnapshot host = test_fixtures::make_host(128, 96);

    for (const models::Family& fam : models::families()) {
        if (!fam.caps.has_runtime) continue;
        for (const GpuTier& tier : k_gpu_tiers) {
            const mem::DeviceSnapshot dev = make_tier_dev(tier);
            mem::ModelFootprint fp = probe_real_family(fam, dev, false);
            scale_weights_for_tier(fp, tier);
            mem::PlanRequest req{};
            req.ctx = mem::CtxLimit::auto_uncapped();
            req.kv_format = dev.facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
            req.is_kv_format_explicit = false;
            req.kv_grow = true;
            req.kv_host_mode = tier::HostMode::disabled;
            const mem::MemoryPlan p = mem::plan(std::span{&dev, 1}, host, fp, req);
            assert_conservation(p, dev, host);
            SEPPIA_TEST_CHECK(kv::is_auto_eligible(p.resolved_kv_format));
            if (tier.vram_gib >= 32) {
                SEPPIA_TEST_EQ(p.resolved_kv_format, kv::Format::fp8);
            } else if (!tier.has_fp8) {
                if (fam.id == models::ArchFamily::deepseek) {
                    SEPPIA_TEST_CHECK(p.resolved_kv_format == kv::Format::bf16 ||
                                      p.resolved_kv_format == kv::Format::fp8);
                } else {
                    SEPPIA_TEST_CHECK(p.resolved_kv_format == kv::Format::int8 ||
                                      p.resolved_kv_format == kv::Format::seal4);
                }
            }
        }
    }

    {
        const mem::DeviceSnapshot dev = make_tier_dev(k_gpu_tiers[1]);
        const models::Family* ink = models::find_family(models::ArchFamily::inkling2);
        SEPPIA_TEST_CHECK(ink != nullptr);
        mem::ModelFootprint fp = probe_real_family(*ink, dev, false);
        fp.static_dense_bytes = 18 * k_gib;
        fp.embed_bytes = 0;
        fp.lm_head_bytes = 512 * k_mib;
        fp.pruned_unembed_bytes = 0;
        fp.moe_layers.clear();
        fp.max_position_embeddings = 524288;

        mem::PlanRequest auto_req{};
        auto_req.ctx = mem::CtxLimit::auto_uncapped();
        auto_req.kv_format = kv::Format::fp8;
        auto_req.is_kv_format_explicit = false;
        auto_req.kv_grow = true;
        auto_req.kv_host_mode = tier::HostMode::disabled;
        auto_req.vram_budget_bytes = 20 * k_gib;
        const mem::MemoryPlan p_auto = mem::plan(std::span{&dev, 1}, host, fp, auto_req);
        SEPPIA_TEST_CHECK(p_auto.is_feasible);
        SEPPIA_TEST_EQ(p_auto.resolved_kv_format, kv::Format::seal4);
        SEPPIA_TEST_CHECK(p_auto.pool.kv.ctx_tokens < 524288);
        SEPPIA_TEST_CHECK(
            p_auto.max_startable_ctx_by_fmt[static_cast<std::size_t>(kv::Format::seal3)] >
            p_auto.pool.kv.ctx_tokens);
        SEPPIA_TEST_CHECK(
            p_auto.max_startable_ctx_by_fmt[static_cast<std::size_t>(kv::Format::seal2)] >
            p_auto.max_startable_ctx_by_fmt[static_cast<std::size_t>(kv::Format::seal3)]);

        const int seal3_target =
            p_auto.max_startable_ctx_by_fmt[static_cast<std::size_t>(kv::Format::seal3)];
        mem::PlanRequest fixed_auto = auto_req;
        fixed_auto.ctx = {mem::CtxMode::fixed, seal3_target};
        const mem::MemoryPlan p_fail = mem::plan(std::span{&dev, 1}, host, fp, fixed_auto);
        SEPPIA_TEST_CHECK(!p_fail.is_feasible);
        SEPPIA_TEST_CHECK(p_fail.reject_reason.find("--quant kv=seal") != std::string::npos);

        for (const kv::Format explicit_fmt :
             {kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
            const int fmt_max =
                p_auto.max_startable_ctx_by_fmt[static_cast<std::size_t>(explicit_fmt)];
            SEPPIA_TEST_CHECK(fmt_max >= 16);
            mem::PlanRequest exp_req = auto_req;
            exp_req.ctx = {mem::CtxMode::fixed, fmt_max};
            exp_req.kv_format = explicit_fmt;
            exp_req.is_kv_format_explicit = true;
            const mem::MemoryPlan p_exp = mem::plan(std::span{&dev, 1}, host, fp, exp_req);
            SEPPIA_TEST_CHECK(p_exp.is_feasible);
            SEPPIA_TEST_EQ(p_exp.resolved_kv_format, explicit_fmt);
        }

        mem::PlanRequest prog_non_explicit = auto_req;
        prog_non_explicit.kv_format = kv::Format::seal2;
        prog_non_explicit.is_kv_format_explicit = false;
        const mem::MemoryPlan p_prog = mem::plan(std::span{&dev, 1}, host, fp, prog_non_explicit);
        SEPPIA_TEST_CHECK(p_prog.is_feasible);
        SEPPIA_TEST_CHECK(kv::is_auto_eligible(p_prog.resolved_kv_format));
        SEPPIA_TEST_CHECK(p_prog.resolved_kv_format != kv::Format::seal2);

        mem::PlanRequest ultra_tight = auto_req;
        ultra_tight.vram_budget_bytes = fp.static_dense_bytes + fp.lm_head_bytes + 64 * k_mib;
        const mem::MemoryPlan p_ultra = mem::plan(std::span{&dev, 1}, host, fp, ultra_tight);
        SEPPIA_TEST_CHECK(!p_ultra.is_feasible);
    }

    {
        const mem::DeviceSnapshot dev = make_tier_dev(k_gpu_tiers[2]);
        const models::Family* ds = models::find_family(models::ArchFamily::deepseek);
        SEPPIA_TEST_CHECK(ds != nullptr);
        mem::ModelFootprint fp = probe_real_family(*ds, dev, false);
        scale_weights_for_tier(fp, k_gpu_tiers[2]);
        for (const kv::Format ok_fmt : {kv::Format::bf16, kv::Format::fp8}) {
            mem::PlanRequest r{};
            r.ctx = {mem::CtxMode::fixed, 4096};
            r.kv_format = ok_fmt;
            r.is_kv_format_explicit = true;
            const mem::MemoryPlan p = mem::plan(std::span{&dev, 1}, host, fp, r);
            SEPPIA_TEST_CHECK(p.is_feasible);
            SEPPIA_TEST_EQ(p.resolved_kv_format, ok_fmt);
        }
        for (const kv::Format bad_fmt : {kv::Format::int8, kv::Format::seal4, kv::Format::seal42,
                                         kv::Format::seal3, kv::Format::seal2}) {
            mem::PlanRequest r{};
            r.ctx = {mem::CtxMode::fixed, 4096};
            r.kv_format = bad_fmt;
            r.is_kv_format_explicit = true;
            const mem::MemoryPlan p = mem::plan(std::span{&dev, 1}, host, fp, r);
            SEPPIA_TEST_CHECK(!p.is_feasible);
            SEPPIA_TEST_CHECK(p.reject_reason.find("unsupported by model") != std::string::npos);
        }
    }
}

void test_checkpoint_protection_and_reachable_verify_bounds() {
    const mem::HostSnapshot host = test_fixtures::make_host(128, 96);

    for (const int slots : {1, 2, 4, 8}) {
        SEPPIA_TEST_EQ(mem::cap_verify_rows(slots, 0, 64), 64);
    }

    for (const models::Family& fam : models::families()) {
        if (!fam.caps.has_runtime) continue;
        for (const GpuTier& tier : k_gpu_tiers) {
            const mem::DeviceSnapshot dev = make_tier_dev(tier);
            mem::ModelFootprint fp = probe_real_family(fam, dev, true);
            scale_weights_for_tier(fp, tier);
            const auto& b = fam.caps.batch;
            const int resolved_m =
                fp.warm_graphs.max_decode_m > 0
                    ? fp.warm_graphs.max_decode_m
                    : (fam.caps.max_verify_nodes > 0 ? fam.caps.max_verify_nodes : 8);
            mem::PlanRequest req{};
            req.ctx = {mem::CtxMode::fixed, 4096};
            req.kv_format = dev.facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
            req.is_kv_format_explicit = false;
            req.kv_grow = true;
            req.has_drafter = true;
            req.use_cuda_graphs = true;
            req.max_decode_m = resolved_m;
            req.kv_host_mode = tier::HostMode::disabled;
            req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
                .max_slots = b.max_slots,
                .recommended_max_slots = b.recommended_max_slots,
                .checkpoint_slots = b.checkpoint_slots,
                .max_spec_verify_rows =
                    std::min(b.max_spec_verify_rows, spec::k_batch_max_verify_rows),
                .requested_max_batch_slots = 0,
                .cache_isolation_enabled = true,
                .use_multi_slot_spec = true,
                .max_neural_slots = std::min(8, b.max_slots),
                .max_suffix_slots = b.max_slots,
                .auto_expand_slots = true,
                .max_decode_m = resolved_m,
                .min_verify_rows = fp.min_verify_rows,
            });
            const mem::MemoryPlan p = mem::plan(std::span{&dev, 1}, host, fp, req);
            assert_conservation(p, dev, host);
            if (fp.format_has_slot_checkpoints(p.resolved_kv_format) && b.checkpoint_slots > 0) {
                SEPPIA_TEST_CHECK(p.pool.checkpoint_slots >= 1);
            }
            const int bound = mem::cap_verify_rows(
                p.pool.max_slots, resolved_m,
                std::min(b.max_spec_verify_rows, spec::k_batch_max_verify_rows),
                fp.min_verify_rows);
            SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows <= bound);
        }
    }

    {
        mem::MemoryPlan dummy_plan{};
        dummy_plan.pool.kv.ctx_tokens = 32768;
        dummy_plan.pool.kv.reserved_pages = 2048;
        dummy_plan.pool.kv.initial_mapped_pages = 512;
        const mem::PoolLimits lim = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .checkpoint_slots = 4,
            .max_spec_verify_rows = 128,
            .requested_max_batch_slots = 0,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 4,
            .max_suffix_slots = 8,
            .auto_expand_slots = true,
            .max_decode_m = 8,
        });
        const auto cost = [](const mem::PoolConfig& c) {
            return static_cast<std::size_t>(c.checkpoint_slots) * (128 * k_mib) +
                   static_cast<std::size_t>(c.max_slots) * (64 * k_mib) +
                   static_cast<std::size_t>(c.max_spec_verify_rows) * (4 * k_mib);
        };
        const std::size_t tight_cap = 280 * k_mib;
        const auto accepts_tight = [&](const mem::PoolConfig& c) { return cost(c) <= tight_cap; };
        const mem::PoolConfig picked = mem::pick_pool(lim, dummy_plan, 2048, accepts_tight);
        SEPPIA_TEST_EQ(picked.checkpoint_slots, 1);
        SEPPIA_TEST_CHECK(picked.max_spec_verify_rows >= 2);
        SEPPIA_TEST_CHECK(picked.max_spec_verify_rows < 48);

        const auto accept_all = [](const mem::PoolConfig&) { return true; };
        const mem::PoolLimits ckpt0_lim = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .checkpoint_slots = 4,
            .requested_checkpoint_slots = 0,
            .cache_isolation_enabled = true,
            .auto_expand_slots = true,
        });
        const mem::PoolConfig p_ckpt0 = mem::pick_pool(ckpt0_lim, dummy_plan, 2048, accept_all);
        SEPPIA_TEST_EQ(p_ckpt0.checkpoint_slots, 0);

        const mem::PoolLimits iso_off_lim = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .checkpoint_slots = 4,
            .cache_isolation_enabled = false,
            .auto_expand_slots = true,
        });
        const mem::PoolConfig p_iso_off = mem::pick_pool(iso_off_lim, dummy_plan, 2048, accept_all);
        SEPPIA_TEST_EQ(p_iso_off.checkpoint_slots, 0);
    }

    {
        const mem::DeviceSnapshot dev = make_tier_dev(k_gpu_tiers[1], 24);
        mem::ModelFootprint fp{};
        fp.num_layers = 40;
        fp.static_dense_bytes = 3 * k_gib;
        fp.embed_bytes = 512 * k_mib;
        fp.lm_head_bytes = 256 * k_mib;
        fp.decode_scratch_bytes = 256 * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib, 384 * k_mib};
        fp.aliases_prefill_decode_scratch = true;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 24 * k_mib;
        fp.bytes_per_checkpoint = 24 * k_mib;
        fp.bytes_per_verify_row = 4 * k_mib;
        fp.min_verify_rows = 48;
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] =
            mem::KvFormatFootprint::layered(16, 10, 8192, 8192, 1024, 512);
        fp.warm_graphs = models::qwen4::warm_graph_profile({
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        for (int l = 0; l < 40; ++l) {
            fp.moe_layers.push_back(mem::LayerExpertFootprint{
                .layer = l, .experts = 256, .top_k = 8, .expert_slab_bytes = 1664u * 1024u});
        }
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 524288};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.use_cuda_graphs = true;
        req.max_decode_m = 8;
        req.kv_host_mode = tier::HostMode::disabled;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .target_active_slots = 2,
            .checkpoint_slots = 4,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 128,
            .max_neural_slots = 4,
            .max_suffix_slots = 8,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
            .max_decode_m = 0,
            .min_verify_rows = 0,
        };
        const mem::MemoryPlan p = mem::plan(std::span{&dev, 1}, host, fp, req);
        SEPPIA_TEST_CHECK(p.is_feasible);
        SEPPIA_TEST_CHECK(p.allow_dual_dispatch);
        SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows >= 48);
        SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows <=
                          mem::cap_verify_rows(p.pool.max_slots, 8, 128, 48));

        fp.min_verify_rows = 0;
        const mem::MemoryPlan p_dual = mem::plan(std::span{&dev, 1}, host, fp, req);
        SEPPIA_TEST_CHECK(p_dual.is_feasible);
        const std::size_t dual_g = mem::prepare_graph_bytes(
            fp.num_layers, true, true, mem::PoolConfig{.max_slots = 2, .max_spec_verify_rows = 32},
            fp.warm_graphs, {.dual_dispatch = true});
        const std::size_t single_g = mem::prepare_graph_bytes(
            fp.num_layers, true, true, mem::PoolConfig{.max_slots = 4, .max_spec_verify_rows = 48},
            fp.warm_graphs, {.dual_dispatch = false});
        if (dual_g > single_g) {
            const std::size_t base =
                p_dual.cards[0].static_weights_bytes + p_dual.cards[0].expert_vram_bytes +
                p_dual.cards[0].kv_initial_mapped_bytes +
                (p_dual.cards[0].scratch_and_graph_bytes -
                 mem::prepare_graph_bytes(fp.num_layers, true, true, p_dual.pool, fp.warm_graphs,
                                          {.dual_dispatch = p_dual.allow_dual_dispatch}));
            mem::PlanRequest tight = req;
            tight.vram_budget_bytes = base + dual_g + 64 * k_mib;
            const mem::MemoryPlan p_tight = mem::plan(std::span{&dev, 1}, host, fp, tight);
            if (p_tight.is_feasible && p_tight.pool.max_slots >= 2 &&
                p_tight.pool.max_spec_verify_rows >= 32) {
                SEPPIA_TEST_CHECK(p_tight.allow_dual_dispatch);
            }
        }
    }

    {
        const models::Family* q4 = models::find_family(models::ArchFamily::qwen4);
        SEPPIA_TEST_CHECK(q4 != nullptr);
        models::DetectedModel det{};
        det.family = models::ArchFamily::qwen4;
        det.config = q4->default_config();
        det.config.num_layers = 4;
        det.config.full_visits = 1;
        det.config.experts = 8;
        det.config.top_k = 2;
        det.config.hidden = 512;
        det.config.inter_size = 256;
        det.config.vocab_size = 4096;
        det.config.has_mtp = true;
        det.config.num_nextn_predict_layers = 1;
        const mem::DeviceSnapshot dev = make_tier_dev(k_gpu_tiers[1], 23);
        const engine::PlanHardware hw{{dev}, host, true, {}};
        Options opt{};
        opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        opt.max_batch_slots = 2;
        opt.use_cuda_graphs = true;
        const auto planned = engine::plan_model_memory(opt, det, hw);
        SEPPIA_TEST_CHECK(planned.plan.is_feasible);
        SEPPIA_TEST_CHECK(planned.has_drafter());
        SEPPIA_TEST_CHECK(planned.plan.pool.max_spec_verify_rows >= 48);

        Options tight_opt = opt;
        tight_opt.vram_budget_bytes =
            planned.footprint.static_dense_bytes + planned.footprint.embed_bytes +
            planned.footprint.lm_head_bytes + planned.footprint.prefill.minimum_bytes + 512 * k_mib;
        const auto retried = engine::plan_model_memory(tight_opt, det, hw);
        if (retried.plan.is_feasible && !retried.has_drafter()) {
            SEPPIA_TEST_EQ(retried.plan.pool.max_spec_verify_rows, 0);
        }
    }

    {
        const mem::DeviceSnapshot dev = make_tier_dev(k_gpu_tiers[1]);
        const models::Family* q4 = models::find_family(models::ArchFamily::qwen4);
        SEPPIA_TEST_CHECK(q4 != nullptr);
        mem::ModelFootprint fp = probe_real_family(*q4, dev, false);
        scale_weights_for_tier(fp, k_gpu_tiers[1]);
        fp.kv_resident.supported = true;

        mem::PlanRequest auto_kr{};
        auto_kr.ctx = {mem::CtxMode::fixed, 8192};
        auto_kr.kv_format = kv::Format::seal4;
        auto_kr.is_kv_format_explicit = true;
        auto_kr.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const mem::MemoryPlan p_auto_kr = mem::plan(std::span{&dev, 1}, host, fp, auto_kr);
        SEPPIA_TEST_CHECK(p_auto_kr.is_feasible);
        SEPPIA_TEST_CHECK(!p_auto_kr.uses_kv_resident());
        SEPPIA_TEST_EQ(p_auto_kr.kv_resident_disable_reason,
                       mem::KvDisableReason::sealed_unsupported);

        Options bad_kr{};
        bad_kr.overrides.kv = kv::Format::seal4;
        bad_kr.kv_resident_mode = gpu::KvResidentMode::fixed;
        bad_kr.kv_resident_tokens = 4096;
        SEPPIA_TEST_THROWS(engine::validate_options(bad_kr), std::invalid_argument);

        mem::PlanRequest fixed_kr = auto_kr;
        fixed_kr.kv_resident_mode = gpu::KvResidentMode::fixed;
        fixed_kr.kv_resident_tokens = 4096;
        const mem::MemoryPlan p_fixed_kr = mem::plan(std::span{&dev, 1}, host, fp, fixed_kr);
        SEPPIA_TEST_CHECK(!p_fixed_kr.is_feasible);
    }
}

void test_anti_phantom_bloat_family_ssot() {
    {
        const mem::WarmGraphPlan plan{
            .flags = mem::k_warm_graphs_enabled | mem::k_warm_pool_ready | mem::k_warm_fast_head |
                     mem::k_warm_topk_verify | mem::k_warm_suffix_burst,
            .max_slots = 8,
            .max_verify_rows = 128,
            .max_decode_m = 8,
        };
        const std::array<int, 4> slots = {1, 2, 4, 8};
        const std::array<int, 15> rows = {2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};
        const auto check_batch = [](const mem::WarmBatch& b) {
            if (b.slots == 1) SEPPIA_TEST_CHECK(b.rows <= 16);
        };
        mem::for_each_warm_graph(plan, slots, rows, check_batch);
    }

    {
        namespace ik = seppia::models::inkling2;
        const mem::DeviceSnapshot dev = make_tier_dev(k_gpu_tiers[1], 23);
        const mem::HostSnapshot host = test_fixtures::make_host(128, 96);
        const models::Family* fam = models::find_family(models::ArchFamily::inkling2);
        SEPPIA_TEST_CHECK(fam != nullptr);
        const mem::ModelFootprint fp = probe_real_family(*fam, dev, true);
        const ik::ArchParams arch = ik::ArchParams::production();
        const std::size_t fixed_scratch =
            ik::measure_scratch_fixed_bytes(arch, true, ik::k_scratch_counters_reserve_bytes);
        const std::size_t q8_ws = kernels::dense::q8_workspace_bytes();
        const std::size_t persistent = fixed_scratch + q8_ws;
        SEPPIA_TEST_CHECK(fp.aliases_prefill_decode_scratch);
        SEPPIA_TEST_CHECK(fp.decode_scratch_bytes >= persistent);
        SEPPIA_TEST_CHECK(fp.decode_scratch_bytes < 320 * k_mib);
        const std::size_t eff_chunk = static_cast<std::size_t>(fp.max_prefill_chunk_tokens);
        SEPPIA_TEST_CHECK(fp.prefill.preferred_bytes >=
                          persistent + eff_chunk * static_cast<std::size_t>(arch.hidden) * 96u +
                              ik::blas_ws_bytes(arch));

        const auto per_page = [&](kv::Format f) {
            return fp.kv_by_format[static_cast<std::size_t>(f)].prefill_scratch_bytes_per_page;
        };
        SEPPIA_TEST_CHECK(per_page(kv::Format::bf16) > per_page(kv::Format::fp8));
        SEPPIA_TEST_CHECK(per_page(kv::Format::fp8) <= per_page(kv::Format::int8));
        SEPPIA_TEST_CHECK(per_page(kv::Format::fp8) > per_page(kv::Format::seal4));
        SEPPIA_TEST_CHECK(per_page(kv::Format::seal4) > per_page(kv::Format::seal2));
        SEPPIA_TEST_CHECK(per_page(kv::Format::seal2) > 0);

        mem::ModelFootprint fp_zero_pp = fp;
        for (auto& kv_fp : fp_zero_pp.kv_by_format) kv_fp.prefill_scratch_bytes_per_page = 0;
        const auto& i8_with = fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)];
        const auto& i8_zero = fp_zero_pp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)];
        SEPPIA_TEST_EQ(i8_with.bytes_per_page(), i8_zero.bytes_per_page());
        SEPPIA_TEST_EQ(i8_with.extent(2048, 2 * k_mib), i8_zero.extent(2048, 2 * k_mib));
        for (const int ctx : {32768, 524288}) {
            mem::ModelFootprint a = fp;
            mem::ModelFootprint b = fp_zero_pp;
            a.static_dense_bytes = 2 * k_gib;
            b.static_dense_bytes = 2 * k_gib;
            a.moe_layers.clear();
            b.moe_layers.clear();
            mem::PlanRequest req{};
            req.ctx = {mem::CtxMode::fixed, ctx};
            req.kv_format = kv::Format::int8;
            req.is_kv_format_explicit = true;
            req.kv_grow = true;
            const mem::DeviceSnapshot dev96 = make_tier_dev(k_gpu_tiers[3], 90);
            const mem::MemoryPlan pa = mem::plan(std::span{&dev96, 1}, host, a, req);
            const mem::MemoryPlan pb = mem::plan(std::span{&dev96, 1}, host, b, req);
            SEPPIA_TEST_CHECK(pa.is_feasible && pb.is_feasible);
            SEPPIA_TEST_EQ(pa.cards[0].kv_reserved_bytes, pb.cards[0].kv_reserved_bytes);
            SEPPIA_TEST_EQ(pa.cards[0].kv_initial_mapped_bytes, pb.cards[0].kv_initial_mapped_bytes);
            SEPPIA_TEST_EQ(pa.host_kv_budget_bytes, pb.host_kv_budget_bytes);
            mem::ReconcileInput ri_a{};
            ri_a.planned_reserved_pages = pa.pool.kv.reserved_pages;
            ri_a.initial_mapped_pages = pa.pool.kv.initial_mapped_pages;
            ri_a.free_vram_bytes = 64 * k_gib;
            ri_a.vmm_granularity_bytes = 2 * k_mib;
            ri_a.kv_layout = i8_with;
            mem::ReconcileInput ri_b = ri_a;
            ri_b.kv_layout = i8_zero;
            SEPPIA_TEST_EQ(mem::reconcile_pages(ri_a), mem::reconcile_pages(ri_b));
            SEPPIA_TEST_EQ(pa.cards[0].scratch_and_graph_bytes - pb.cards[0].scratch_and_graph_bytes,
                           static_cast<std::size_t>(pa.pool.kv.reserved_pages) *
                               i8_with.prefill_scratch_bytes_per_page);
        }

        mem::ModelFootprint fp24 = fp;
        fp24.static_dense_bytes = 15 * k_gib;
        fp24.embed_bytes = 512 * k_mib;
        fp24.lm_head_bytes = 512 * k_mib;
        fp24.moe_layers.clear();
        fp24.max_position_embeddings = 524288;
        mem::PlanRequest req24{};
        req24.ctx = mem::CtxLimit::auto_uncapped();
        req24.kv_format = kv::Format::fp8;
        req24.is_kv_format_explicit = false;
        req24.kv_grow = true;
        req24.has_drafter = true;
        req24.use_cuda_graphs = true;
        req24.max_decode_m = ik::k_decode_widths.back();
        req24.kv_host_mode = tier::HostMode::disabled;
        req24.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 64,
            .recommended_max_slots = 16,
            .checkpoint_slots = 8,
            .max_spec_verify_rows = 128,
            .requested_max_batch_slots = 0,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 8,
            .max_suffix_slots = 16,
            .auto_expand_slots = true,
            .max_decode_m = ik::k_decode_widths.back(),
        });
        const mem::MemoryPlan p24 = mem::plan(std::span{&dev, 1}, host, fp24, req24);
        SEPPIA_TEST_CHECK(p24.is_feasible);
        SEPPIA_TEST_EQ(p24.pool.kv.ctx_tokens, 524288);
        SEPPIA_TEST_CHECK(p24.resolved_kv_format == kv::Format::seal4 ||
                          p24.resolved_kv_format == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p24.pool.checkpoint_slots >= 1);
        SEPPIA_TEST_CHECK(p24.pool.max_spec_verify_rows >= 16);
    }

    {
        namespace mg = seppia::models::muse_glimmer;
        const mem::WarmGraphProfile prof = mg::warm_graph_profile({
            .fast_head = true,
            .has_drafter = false,
            .record_taps = false,
            .use_trees = false,
        });
        SEPPIA_TEST_EQ(prof.max_decode_m, 16);
        SEPPIA_TEST_EQ(prof.step_row_bucket_count, std::uint8_t{12});
        for (int r = 0; r <= 130; ++r) {
            std::uint8_t want = mg::k_step_row_buckets.back();
            for (std::uint8_t b : mg::k_step_row_buckets) {
                if (r <= static_cast<int>(b)) {
                    want = b;
                    break;
                }
            }
            SEPPIA_TEST_EQ(mg::pick_step_row_bucket(r), want);
        }
        const std::size_t g16 = mem::count_warm_graphs(
            prof, mem::PoolConfig{.max_slots = 2, .max_spec_verify_rows = 16}, false);
        const std::size_t g128 = mem::count_warm_graphs(
            prof, mem::PoolConfig{.max_slots = 2, .max_spec_verify_rows = 128}, false);
        SEPPIA_TEST_CHECK(g16 <= std::size_t{98});
        SEPPIA_TEST_CHECK(g128 < std::size_t{154});
    }

    {
        namespace nc = seppia::models::nemochonk;
        const mem::WarmGraphProfile p_none = nc::warm_graph_profile({
            .fast_head = true,
            .has_drafter = false,
            .record_taps = false,
            .use_trees = false,
            .has_sparse_attn = true,
        });
        SEPPIA_TEST_EQ(p_none.step_row_bucket_count,
                       static_cast<std::uint8_t>(nc::k_step_row_buckets.size()));
        SEPPIA_TEST_EQ(p_none.max_decode_m, 8);
        SEPPIA_TEST_EQ(p_none.extra_verify_solo_graphs, 0);
        SEPPIA_TEST_EQ(p_none.extra_verify_solo_gpu_embed_graphs, 0);

        const mem::WarmGraphProfile p_mtp = nc::warm_graph_profile({
            .fast_head = true,
            .has_drafter = true,
            .record_taps = false,
            .use_trees = false,
            .has_sparse_attn = true,
        });
        SEPPIA_TEST_EQ(p_mtp.extra_verify_solo_graphs, 34);
        SEPPIA_TEST_EQ(p_mtp.extra_verify_solo_gpu_embed_graphs, 20);

        const mem::WarmGraphProfile p_df = nc::warm_graph_profile({
            .fast_head = true,
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        SEPPIA_TEST_EQ(p_df.extra_verify_solo_graphs, 68);
        SEPPIA_TEST_EQ(p_df.extra_verify_solo_gpu_embed_graphs, 44);

        mem::WarmGraphProfile p_unbucketed = p_df;
        p_unbucketed.step_row_bucket_count = 0;
        const mem::PoolConfig pool2_32{.max_slots = 2, .max_spec_verify_rows = 32};
        SEPPIA_TEST_CHECK(mem::count_warm_graphs(p_df, pool2_32, true) <
                          mem::count_warm_graphs(p_unbucketed, pool2_32, true));
    }
}

void test_solo_wide_verify_rows_preserved_without_bloat() {
    namespace q4 = seppia::models::qwen4;
    namespace ik = seppia::models::inkling2;
    namespace nc = seppia::models::nemochonk;
    const mem::HostSnapshot host = test_fixtures::make_host(128, 96);
    const mem::DeviceSnapshot dev24 = make_tier_dev(k_gpu_tiers[1], 23u);

    const mem::WarmGraphProfile q4_prof = q4::warm_graph_profile({
        .fast_head = true,
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = false,
    });
    const mem::WarmGraphProfile ik_prof = ik::warm_graph_profile({
        .fast_head = true,
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
    });
    const mem::WarmGraphProfile nc_prof = nc::warm_graph_profile({
        .fast_head = true,
        .has_drafter = true,
        .record_taps = false,
        .use_trees = false,
        .has_sparse_attn = true,
    });

    const mem::GraphCostFlags wide_unsealed{.kv_is_sealed = false,
                                            .solo_wide = mem::SoloWideMode::wide_suffix};
    const mem::GraphCostFlags wide_sealed{.kv_is_sealed = true,
                                          .solo_wide = mem::SoloWideMode::wide_suffix};
    const mem::GraphCostFlags cascade_flags{.kv_is_sealed = false,
                                            .solo_wide = mem::SoloWideMode::cascade_16};
    const mem::GraphCostFlags no_wide{.kv_is_sealed = false, .solo_wide = mem::SoloWideMode::none};

    SEPPIA_TEST_CHECK(mem::solo_wide_enabled(q4_prof, wide_unsealed));
    SEPPIA_TEST_CHECK(mem::solo_wide_enabled(q4_prof, wide_sealed));
    SEPPIA_TEST_EQ(mem::plan_solo_wide_mode(spec::Kind::mtp, true, 1),
                   mem::SoloWideMode::wide_suffix);
    SEPPIA_TEST_EQ(mem::plan_solo_wide_mode(spec::Kind::mtp, false, 1), mem::SoloWideMode::none);
    SEPPIA_TEST_EQ(mem::plan_solo_wide_mode(spec::Kind::dflash2, true, 2),
                   mem::SoloWideMode::wide_suffix);
    SEPPIA_TEST_EQ(mem::plan_solo_wide_mode(spec::Kind::dflash2, false, 2),
                   mem::SoloWideMode::cascade_16);
    SEPPIA_TEST_EQ(mem::max_solo_wide_verify_rows(q4_prof, wide_unsealed), 128);
    SEPPIA_TEST_EQ(mem::max_solo_wide_verify_rows(q4_prof, wide_sealed), 128);
    SEPPIA_TEST_EQ(mem::max_solo_wide_verify_rows(q4_prof, cascade_flags), 16);
    SEPPIA_TEST_EQ(mem::max_solo_wide_verify_rows(q4_prof, no_wide), 0);
    SEPPIA_TEST_CHECK(!mem::solo_wide_enabled(ik_prof, wide_unsealed));
    SEPPIA_TEST_EQ(mem::max_solo_wide_verify_rows(ik_prof, wide_unsealed), 0);
    SEPPIA_TEST_CHECK(!mem::solo_wide_enabled(nc_prof, wide_unsealed));
    SEPPIA_TEST_EQ(mem::max_solo_wide_verify_rows(nc_prof, wide_unsealed), 0);

    const models::Family* q4_fam = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(q4_fam != nullptr);
    mem::ModelFootprint q4_fp = probe_real_family(*q4_fam, dev24, true);
    q4_fp.static_dense_bytes = 6 * k_gib;
    q4_fp.embed_bytes = 512 * k_mib;
    q4_fp.lm_head_bytes = 512 * k_mib;
    q4_fp.moe_layers.clear();
    q4_fp.drafter.storage = {256 * k_mib, 256 * k_mib};
    q4_fp.warm_graphs = q4_prof;

    auto make_wide_req = [&](kv::Format fmt, int ctx_toks) {
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, ctx_toks};
        req.kv_format = fmt;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.max_decode_m = q4::k_max_decode_m;
        req.solo_wide = mem::SoloWideMode::wide_suffix;
        req.kv_host_mode = tier::HostMode::disabled;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 2,
            .recommended_max_slots = 2,
            .target_active_slots = 1,
            .checkpoint_slots = 1,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 128,
            .max_neural_slots = 2,
            .max_suffix_slots = 2,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
            .checkpoint_slots_explicit = false,
            .max_decode_m = q4::k_max_decode_m,
        };
        return req;
    };

    const mem::MemoryPlan q4_seal2 =
        mem::plan(std::span{&dev24, 1}, host, q4_fp, make_wide_req(kv::Format::seal2, 1048576));
    assert_conservation(q4_seal2, dev24, host);
    SEPPIA_TEST_EQ(q4_seal2.pool.max_spec_verify_rows, 128);

    const mem::MemoryPlan q4_int8 =
        mem::plan(std::span{&dev24, 1}, host, q4_fp, make_wide_req(kv::Format::int8, 65536));
    assert_conservation(q4_int8, dev24, host);
    SEPPIA_TEST_CHECK(q4_int8.pool.max_spec_verify_rows >= 64);

    const models::Family* ik_fam = models::find_family(models::ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(ik_fam != nullptr);
    mem::ModelFootprint ik_fp = probe_real_family(*ik_fam, dev24, true);
    ik_fp.static_dense_bytes = 12 * k_gib;
    ik_fp.embed_bytes = 512 * k_mib;
    ik_fp.lm_head_bytes = 512 * k_mib;
    ik_fp.moe_layers.clear();
    ik_fp.warm_graphs = ik_prof;
    mem::PlanRequest ik_req = make_wide_req(kv::Format::seal4, 524288);
    ik_req.max_decode_m = ik_prof.max_decode_m;
    ik_req.pool_limits->max_slots = 1;
    ik_req.pool_limits->recommended_max_slots = 1;
    ik_req.pool_limits->max_decode_m = ik_prof.max_decode_m;
    const mem::MemoryPlan ik_plan = mem::plan(std::span{&dev24, 1}, host, ik_fp, ik_req);
    assert_conservation(ik_plan, dev24, host);
    SEPPIA_TEST_CHECK(ik_plan.pool.max_spec_verify_rows <= 16);
}

}  // namespace

int main() {
    return seppia::test::run("mem_planner_policy_matrix", [] {
        test_kv_seven_format_ssot_and_migration_errors();
        test_auto_kv_quality_floor_and_mla_rejections();
        test_checkpoint_protection_and_reachable_verify_bounds();
        test_anti_phantom_bloat_family_ssot();
        test_solo_wide_verify_rows_preserved_without_bloat();
    });
}
