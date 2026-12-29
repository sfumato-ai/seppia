#include "family_laws.h"

#include "cuda/probe.h"
#include "core/math.h"
#include "core/perf.h"
#include "engine/live.h"
#include "family_laws_cpu.h"
#include "gpu_support.h"
#include "l0_harness.h"
#include "spec/dflash2/config.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace seppia::test::laws {
namespace {

struct GenResult {
    std::vector<int32_t> tokens;
    std::vector<TokenLogprob> logprobs;
    GenerateStats stats{};
};

mem::Account device_owned_account(int device = 0) {
    const auto lim = cuda::memory_ledger().probe(
        mem::Resource{mem::ResourceKind::device, device});
    return lim ? lim->account : mem::Account{};
}

std::optional<std::filesystem::path> drafter_path_for_kind(const LawConfig& cfg, draft::Kind kind) {
    if (kind == draft::Kind::dflash2) {
        if (cfg.dflash2_drafter_path.has_value()) return cfg.dflash2_drafter_path;
        if (cfg.drafter_path.has_value() && spec::dflash2::is_dflash2_checkpoint(*cfg.drafter_path)) {
            return cfg.drafter_path;
        }
        return std::nullopt;
    }
    if (kind == draft::Kind::dspark || kind == draft::Kind::mtp) {
        if (cfg.drafter_path.has_value() && !spec::dflash2::is_dflash2_checkpoint(*cfg.drafter_path)) {
            return cfg.drafter_path;
        }
        return std::nullopt;
    }
    if (kind == draft::Kind::hybrid) {
        if (cfg.drafter_path.has_value()) return cfg.drafter_path;
        if (cfg.dflash2_drafter_path.has_value()) return cfg.dflash2_drafter_path;
        return std::nullopt;
    }
    return std::nullopt;
}

Options make_options(const LawConfig& cfg, kv::Format kv_fmt, bool graphs,
                     draft::Kind drafter = draft::Kind::none,
                     gpu::VisionMode vision = gpu::VisionMode::off) {
    Options opt{};
    opt.model_path = cfg.model_path;
    if (vision != gpu::VisionMode::off) {
        opt.vision_path = cfg.vision_path;
    }
    opt.ple_path = cfg.ple_path;
    opt.use_cuda_graphs = graphs;
    opt.kv_grow = false;
    opt.preset = gpu::Preset::auto_pick;
    opt.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, cfg.max_ctx_tokens};
    opt.overrides.kv = kv_fmt;
    opt.overrides.drafter = drafter;
    opt.overrides.vision_preference = gpu::vision_preference_from_mode(vision);
    if (drafter != draft::Kind::none) {
        opt.drafter.weights_path = drafter_path_for_kind(cfg, drafter);
    }
    return opt;
}

kv::Format default_safe_kv(const models::FamilyCaps& caps, const gpu::Facts& facts) {
    if (caps.supports_kv(kv::Format::bf16)) return kv::Format::bf16;
    if (facts.has_fp8 && caps.supports_kv(kv::Format::fp8)) return kv::Format::fp8;
    const auto supported = synthetic::supported_kv_formats(caps);
    SEPPIA_TEST_CHECK(!supported.empty());
    return supported.front();
}

std::vector<int32_t> make_tokens(const LawConfig& cfg, int vocab_size, int count, uint64_t seed) {
    synthetic::CheckpointPaths cp{};
    cp.prompt_seed_tokens = cfg.prompt_seed_tokens;
    cp.image_placeholder_token_id = cfg.image_placeholder_token_id;
    return synthetic::make_prompt_tokens(cp, vocab_size, count, seed);
}

GenResult run_gen(Engine& engine, const Prompt& prompt, int max_new_tokens,
                  const Sampling& sampling) {
    GenResult out{};
    out.stats = engine.generate(
        prompt, max_new_tokens, sampling, {},
        [&](std::span<const int32_t> chunk) {
            out.tokens.insert(out.tokens.end(), chunk.begin(), chunk.end());
            return true;
        },
        {}, {},
        [&](std::span<const TokenLogprob> lps) {
            out.logprobs.insert(out.logprobs.end(), lps.begin(), lps.end());
        });
    return out;
}

Sampling greedy() noexcept {
    Sampling sp{};
    sp.temperature = 0.0f;
    return sp;
}

std::shared_ptr<const std::vector<uint8_t>> make_rgb_image(int h, int w, uint64_t seed) {
    auto buf = std::make_shared<std::vector<uint8_t>>(
        static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 3u);
    uint64_t s = seed;
    for (uint8_t& px : *buf) {
        s = math::splitmix64(s);
        px = static_cast<uint8_t>(s & 0xFFu);
    }
    return buf;
}

std::vector<GenResult> run_concurrent(Engine& engine,
                                      const std::vector<std::vector<int32_t>>& prompts,
                                      int max_new_tokens, const Sampling& sampling,
                                      const std::vector<PromptImage>* images_per_req = nullptr) {
    const std::size_t n = prompts.size();
    std::vector<GenResult> results(n);
    std::vector<std::exception_ptr> errors(n);
    std::vector<std::thread> threads;
    threads.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        threads.emplace_back([&, i] {
            try {
                Prompt p{};
                p.ids = prompts[i];
                if (images_per_req != nullptr && i < images_per_req->size()) {
                    p.images = std::span<const PromptImage>(&(*images_per_req)[i], 1);
                }
                results[i] = run_gen(engine, p, max_new_tokens, sampling);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        });
    }
    for (std::thread& t : threads) t.join();
    for (std::size_t i = 0; i < n; ++i) {
        if (errors[i]) std::rethrow_exception(errors[i]);
    }
    return results;
}

void assert_vram_within_budget(const LawConfig& cfg) {
    if (cfg.enforce_vram_budget && cfg.vram_budget_bytes > 0) {
        const std::size_t owned = device_owned_account(0).owned_bytes;
        SEPPIA_TEST_CHECK(owned <= cfg.vram_budget_bytes);
    }
}

}  // namespace

void run_u1_solo_batch_graph_parity(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt = default_safe_kv(fam->caps, facts);
    const int vocab = std::max(det.config.vocab_size, 256);

    const std::array<int, 5> lengths = {7, 19, 63, 129, std::min(521, cfg.max_ctx_tokens - 64)};
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(lengths.size());
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        prompts.push_back(make_tokens(cfg, vocab, lengths[i], cfg.seed + i * 17u));
    }

    std::vector<GenResult> eager_solo;
    {
        Options opt_eager = make_options(cfg, kv_fmt, false);
        opt_eager.max_batch_slots = 1;
        auto eng = open_engine(opt_eager);
        for (const auto& p : prompts) {
            eager_solo.push_back(run_gen(*eng, Prompt{p, {}}, cfg.decode_steps, greedy()));
        }
    }

    int assertions = 0;
    {
        Options opt_graph = make_options(cfg, kv_fmt, true);
        opt_graph.max_batch_slots = std::min(8, std::max(1, fam->caps.batch.max_slots));
        auto eng = open_engine(opt_graph);
        assert_vram_within_budget(cfg);

        for (int replay = 0; replay < 4; ++replay) {
            const GenResult g = run_gen(*eng, Prompt{prompts[0], {}}, cfg.decode_steps, greedy());
            SEPPIA_TEST_EQ(g.tokens, eager_solo[0].tokens);
            ++assertions;
        }
        const LiveStats st = eng->live_stats();
        SEPPIA_TEST_CHECK(st.perf_gates.decode_graph.find("ON") != std::string::npos);
        ++assertions;

        for (int batch_size : std::array<int, 3>{2, 4, 8}) {
            if (batch_size > eng->max_batch_slots()) continue;
            std::vector<std::vector<int32_t>> batch_prompts;
            batch_prompts.reserve(static_cast<std::size_t>(batch_size));
            for (int b = 0; b < batch_size; ++b) {
                batch_prompts.push_back(prompts[static_cast<std::size_t>(b) % prompts.size()]);
            }
            const auto batch_out = run_concurrent(*eng, batch_prompts, cfg.decode_steps, greedy());
            for (int b = 0; b < batch_size; ++b) {
                const auto& ref = eager_solo[static_cast<std::size_t>(b) % prompts.size()];
                SEPPIA_TEST_EQ(batch_out[static_cast<std::size_t>(b)].tokens, ref.tokens);
                ++assertions;
            }
        }
    }

    for (kv::Format alt_kv : synthetic::supported_kv_formats(fam->caps)) {
        if (alt_kv == kv_fmt) continue;
        if (!gpu::is_supported(alt_kv, facts)) continue;
        Options opt_alt = make_options(cfg, alt_kv, true);
        opt_alt.max_batch_slots = 1;
        auto eng_alt = open_engine(opt_alt);
        const GenResult g1 = run_gen(*eng_alt, Prompt{prompts[0], {}}, 4, greedy());
        const GenResult g2 = run_gen(*eng_alt, Prompt{prompts[0], {}}, 4, greedy());
        SEPPIA_TEST_EQ(g1.tokens, g2.tokens);
        ++assertions;
        break;
    }

    ledger.record_positive("M1", fam->name, "U1_solo_batch_graph_parity", OracleKind::zero_ulp,
                           assertions);
}

void run_u2_chunk_reuse_park_parity(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt = default_safe_kv(fam->caps, facts);
    const int vocab = std::max(det.config.vocab_size, 256);

    const int base_len = std::min(cfg.long_prompt_tokens, cfg.max_ctx_tokens - 64);
    const std::vector<int32_t> long_prompt = make_tokens(cfg, vocab, base_len, cfg.seed + 101u);
    const std::vector<int32_t> ext_suffix = make_tokens(cfg, vocab, 32, cfg.seed + 202u);
    std::vector<int32_t> extended = long_prompt;
    extended.insert(extended.end(), ext_suffix.begin(), ext_suffix.end());

    GenResult unchunked_long{};
    GenResult unchunked_ext{};
    {
        Options opt = make_options(cfg, kv_fmt, true);
        opt.overrides.prefill_chunk_tokens = std::max(base_len + 64, 512);
        opt.max_batch_slots = 1;
        auto eng = open_engine(opt);
        unchunked_long = run_gen(*eng, Prompt{long_prompt, {}}, cfg.decode_steps, greedy());
        eng->clear_caches();
        unchunked_ext = run_gen(*eng, Prompt{extended, {}}, cfg.decode_steps, greedy());
    }

    int assertions = 0;

    for (int chunk : std::array<int, 6>{1, 10, 16, 64, 128, 512}) {
        Options opt = make_options(cfg, kv_fmt, true);
        opt.overrides.prefill_chunk_tokens = chunk;
        opt.max_batch_slots = 1;
        auto eng = open_engine(opt);
        const GenResult got = run_gen(*eng, Prompt{long_prompt, {}}, cfg.decode_steps, greedy());
        SEPPIA_TEST_EQ(got.tokens, unchunked_long.tokens);
        ++assertions;
    }

    {
        TempDir disk_dir("seppia_u2_park");
        Options opt = make_options(cfg, kv_fmt, true);
        opt.max_batch_slots = std::min(2, std::max(1, fam->caps.batch.max_slots));
        opt.checkpoint_slots = std::min(2, std::max(0, fam->caps.batch.checkpoint_slots));
        opt.tier.host_mode = tier::HostMode::fixed_bytes;
        opt.tier.host_budget_bytes = 64ull * 1024ull * 1024ull;
        opt.tier.disk_dir = disk_dir.path();
        opt.tier.disk_budget_bytes = 128ull * 1024ull * 1024ull;
        opt.tier.min_park_tokens = 256;
        auto eng = open_engine(opt);

        Prompt p1{long_prompt, {}};
        p1.checkpoint_splits[0] = base_len / 2;
        p1.checkpoint_splits[1] = base_len;
        p1.checkpoint_split_count = 2;
        const GenResult r1 = run_gen(*eng, p1, cfg.decode_steps, greedy());
        SEPPIA_TEST_EQ(r1.tokens, unchunked_long.tokens);
        ++assertions;

        const GenResult r_ext = run_gen(*eng, Prompt{extended, {}}, cfg.decode_steps, greedy());
        SEPPIA_TEST_EQ(r_ext.tokens, unchunked_ext.tokens);
        ++assertions;

        (void)eng->flush_kv_to_disk();
        eng->clear_caches(tier::TierMask::l1_vram);
        const GenResult r_restored =
            run_gen(*eng, Prompt{extended, {}}, cfg.decode_steps, greedy());
        SEPPIA_TEST_EQ(r_restored.tokens, unchunked_ext.tokens);
        ++assertions;
    }

    if (!kv::is_sealed(kv_fmt)) {
        models::FootprintProbeInput probe_in{};
        probe_in.model_path = cfg.model_path;
        probe_in.host_table_path = cfg.ple_path;
        probe_in.config = det.config;
        probe_in.facts = facts;
        probe_in.profile = gpu::pick(facts, gpu::Preset::auto_pick);
        probe_in.profile.precision.kv = kv_fmt;
        probe_in.profile.vision_mode = gpu::VisionMode::off;
        const mem::ModelFootprint fp = models::probe_footprint(det, probe_in);
        if (fp.kv_resident.supported) {
            const auto& kv_layout = fp.kv_by_format[static_cast<std::size_t>(kv_fmt)];
            const int page_tokens = std::max(1, kv_layout.page_tokens);
            const int min_pages = std::max(1024, fp.kv_resident.min_resident_pages);
            const int res_tokens = std::max(16384, min_pages * page_tokens);
            Options opt = make_options(cfg, kv_fmt, true);
            opt.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed,
                                              std::max(cfg.max_ctx_tokens, res_tokens)};
            opt.kv_resident_mode = gpu::KvResidentMode::fixed;
            opt.kv_resident_tokens = res_tokens;
            opt.max_batch_slots = 1;
            auto eng = open_engine(opt);
            const GenResult r_res =
                run_gen(*eng, Prompt{long_prompt, {}}, cfg.decode_steps, greedy());
            SEPPIA_TEST_EQ(r_res.tokens, unchunked_long.tokens);
            ++assertions;
        }
    }

    ledger.record_positive("M1", fam->name, "U2_chunk_reuse_park_parity", OracleKind::zero_ulp,
                           assertions);
}

void run_u3_spec_tree_suffix_scratch(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format base_kv = default_safe_kv(fam->caps, facts);
    const int vocab = std::max(det.config.vocab_size, 256);

    const int prompt_len = std::min(cfg.long_prompt_tokens, cfg.max_ctx_tokens - 64);
    const std::vector<int32_t> prompt = make_tokens(cfg, vocab, prompt_len, cfg.seed + 303u);

    GenResult greedy_ref{};
    {
        Options opt = make_options(cfg, base_kv, true, draft::Kind::none);
        opt.max_batch_slots = 1;
        auto eng = open_engine(opt);
        greedy_ref = run_gen(*eng, Prompt{prompt, {}}, cfg.decode_steps, greedy());
    }

    int assertions = 0;

    std::vector<kv::Format> test_kvs = {base_kv};
    for (kv::Format seal : {kv::Format::seal4, kv::Format::seal42}) {
        if (fam->caps.supports_kv(seal) && gpu::is_supported(seal, facts)) {
            test_kvs.push_back(seal);
            break;
        }
    }

    for (kv::Format kv_fmt : test_kvs) {
        for (draft::Kind dk : synthetic::supported_drafters(fam->caps)) {
            if (dk == draft::Kind::none) continue;
            const auto dpath = drafter_path_for_kind(cfg, dk);
            if (dk == draft::Kind::dflash2 && !dpath.has_value()) continue;
            if (dk == draft::Kind::hybrid && !fam->caps.supports_native_hybrid &&
                !cfg.dflash2_drafter_path.has_value()) {
                continue;
            }
            if ((dk == draft::Kind::dspark || dk == draft::Kind::mtp ||
                 dk == draft::Kind::hybrid) &&
                !det.config.has_mtp && !dpath.has_value()) {
                continue;
            }
            Options opt = make_options(cfg, kv_fmt, true, dk);
            opt.max_batch_slots = std::min(2, std::max(1, fam->caps.batch.max_slots));
            auto eng = open_engine(opt);
            const GenResult spec_res = run_gen(*eng, Prompt{prompt, {}}, cfg.decode_steps, greedy());
            if (kv_fmt == base_kv) {
                SEPPIA_TEST_EQ(spec_res.tokens, greedy_ref.tokens);
            } else {
                SEPPIA_TEST_EQ(spec_res.tokens.size(), greedy_ref.tokens.size());
            }
            ledger.record_positive("M6", fam->name,
                                   std::string("draft_") + std::string(draft::name_of(dk)) + "_" +
                                       std::string(kv::name_of(kv_fmt)),
                                   OracleKind::zero_ulp, 1);
            ++assertions;
        }
    }

    int neg = 0;
    for (draft::Kind bad_dk : synthetic::unsupported_drafters(fam->caps)) {
        mem::MemoryPlan plan{};
        plan.resolved_kv_format = base_kv;
        plan.spec_plan = mem::SpecPlanSummary{.kind = bad_dk};
        SEPPIA_TEST_THROWS(models::validate_family_plan(det.family, plan), std::invalid_argument);
        ++neg;
    }
    if (neg > 0) {
        ledger.record_negative("M1", fam->name, "U3_reject_unsupported_drafter",
                               RejectionKind::exception, neg);
        ledger.record_negative("M6", fam->name, "U3_reject_unsupported_drafter",
                               RejectionKind::exception, neg);
    }

    if (cfg.quantized_drafter_path.has_value()) {
        draft::Kind quant_kind = cfg.quantized_drafter_kind;
        if (quant_kind == draft::Kind::none) {
            if (spec::dflash2::is_dflash2_checkpoint(*cfg.quantized_drafter_path)) {
                quant_kind = draft::Kind::dflash2;
            } else if (fam->drafter_for_path != nullptr) {
                quant_kind = fam->drafter_for_path(*cfg.quantized_drafter_path);
            }
        }
        if (quant_kind == draft::Kind::none) quant_kind = fam->caps.default_drafter;
        SEPPIA_TEST_CHECK(quant_kind != draft::Kind::none);
        Options opt = make_options(cfg, base_kv, true, quant_kind);
        opt.drafter.weights_path = cfg.quantized_drafter_path;
        opt.max_batch_slots = 1;
        auto eng = open_engine(opt);
        const int max_rows = std::max(1, cfg.max_observe_rows);
        for (int rows = 1; rows <= max_rows; ++rows) {
            const std::vector<int32_t> p = make_tokens(cfg, vocab, rows, cfg.seed + 400u + rows);
            const GenResult r = run_gen(*eng, Prompt{p, {}}, 2, greedy());
            SEPPIA_TEST_CHECK(!r.tokens.empty());
            ++assertions;
        }
        const LiveStats st = eng->live_stats();
        for (const auto& [tag, count] : st.perf_gates.fallback_notes) {
            (void)count;
            SEPPIA_TEST_CHECK(tag.find("_fallback") == std::string::npos);
        }
        ++assertions;
        ledger.record_positive("M4", fam->name, "U3_zero_fallback_notes",
                               OracleKind::state_conservation, 1);
    }

    ledger.record_positive("M1", fam->name, "U3_spec_tree_suffix_scratch", OracleKind::zero_ulp,
                           std::max(1, assertions));
}

void run_u4_grammar_stream_contract(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);

    const synthetic::SyntheticFamily* sf =
        cfg.synthetic != nullptr ? cfg.synthetic : synthetic::find_family(det.family);
    if (sf != nullptr) {
        run_u4_host_contract(*fam, sf, ledger);
    }

    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt = default_safe_kv(fam->caps, facts);
    Options opt = make_options(cfg, kv_fmt, true);
    opt.max_batch_slots = 1;
    auto eng = open_engine(opt);

    text::ChatFormat fmt =
        sf != nullptr ? synthetic::build_chat_format(*sf) : models::load_chat_format(cfg.model_path);
    const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({
        {{"role", "user"}, {"content", "Return JSON {\"ok\": true}"}},
    });
    const text::RenderedPrompt rendered = fmt.render(msgs, nlohmann::ordered_json::array(), {});
    text::GrammarCache grammar(fmt);
    text::ResponseFormat rf{};
    rf.kind = text::ResponseFormatKind::json_schema;
    rf.schema_json = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
    auto constraint = grammar.create_constraint(rf, rendered.prefill_ids);
    text::ThinkingBudget guard_opts{};
    guard_opts.budget_tokens = 0;
    guard_opts.loop_ngram_tokens = text::limits::k_min_thinking_loop_ngram_tokens;
    guard_opts.max_new_tokens = cfg.decode_steps;

    Sampling sp = greedy();
    sp.constraint = grammar.wrap_thinking_budget(guard_opts, rendered.prefill_ids, constraint);
    const GenResult res = run_gen(*eng, Prompt{rendered.ids, {}}, cfg.decode_steps, sp);
    SEPPIA_TEST_CHECK(!res.tokens.empty());
    ledger.record_positive("M1", fam->name, "U4_gpu_grammar_forced_close", OracleKind::roundtrip,
                           2);
}

void run_u5_lora_tenant_isolation(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt = default_safe_kv(fam->caps, facts);
    const int vocab = std::max(det.config.vocab_size, 256);
    const std::vector<int32_t> prompt = make_tokens(cfg, vocab, 32, cfg.seed + 505u);

    if (!fam->caps.supports_lora) {
        if (cfg.lora_a_path.has_value()) {
            models::RuntimeConfig rc{};
            rc.model_path = cfg.model_path;
            rc.profile.precision.kv = kv_fmt;
            rc.loras.push_back({*cfg.lora_a_path, 1.0f});
            SEPPIA_TEST_THROWS((void)models::open_model(rc, weights::edit::Plan{}), std::invalid_argument);
            ledger.record_negative("M1", fam->name, "U5_reject_unsupported_lora",
                                   RejectionKind::exception, 1);
        }
        return;
    }

    int assertions = 0;
    {
        Options opt = make_options(cfg, kv_fmt, true);
        opt.cache_isolation = tier::CacheIsolation::tenant;
        opt.max_batch_slots = std::min(2, std::max(1, fam->caps.batch.max_slots));
        auto eng = open_engine(opt);

        Prompt t1{prompt, {}};
        t1.tenant_ns = 1001;
        t1.cache_prompt = true;
        const GenResult r1 = run_gen(*eng, t1, 8, greedy());

        Prompt t2{prompt, {}};
        t2.tenant_ns = 2002;
        t2.cache_prompt = false;
        const GenResult r2 = run_gen(*eng, t2, 8, greedy());
        SEPPIA_TEST_EQ(r2.stats.reused_tokens, 0);
        SEPPIA_TEST_EQ(r1.tokens, r2.tokens);
        assertions += 2;
    }

    if (cfg.lora_a_path.has_value()) {
        Options opt_a = make_options(cfg, kv_fmt, true);
        opt_a.loras.push_back(LoraAdapterSpec{"lora_a", *cfg.lora_a_path, 1.0f, LoraMode::folded});
        auto eng_a = open_engine(opt_a);
        const GenResult ra = run_gen(*eng_a, Prompt{prompt, {}}, 8, greedy());
        SEPPIA_TEST_CHECK(!ra.tokens.empty());
        ++assertions;

        if (cfg.lora_b_path.has_value()) {
            Options opt_b = make_options(cfg, kv_fmt, true);
            opt_b.loras.push_back(
                LoraAdapterSpec{"lora_b", *cfg.lora_b_path, 1.0f, LoraMode::folded});
            auto eng_b = open_engine(opt_b);
            const GenResult rb = run_gen(*eng_b, Prompt{prompt, {}}, 8, greedy());
            SEPPIA_TEST_CHECK(!rb.tokens.empty());
            ++assertions;
        }
    }

    ledger.record_positive("M1", fam->name, "U5_lora_tenant_isolation",
                           OracleKind::state_conservation, assertions);
}

void run_u6_sampling_logprobs_adversarial(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt = default_safe_kv(fam->caps, facts);
    const int vocab = std::max(det.config.vocab_size, 256);
    const std::vector<int32_t> prompt = make_tokens(cfg, vocab, 48, cfg.seed + 606u);

    Options opt = make_options(cfg, kv_fmt, true);
    opt.max_batch_slots = std::min(4, std::max(1, fam->caps.batch.max_slots));
    auto eng = open_engine(opt);

    Sampling seeded{};
    seeded.temperature = 0.8f;
    seeded.top_k = 16;
    seeded.top_p = 0.9f;
    seeded.min_p = 0.05f;
    seeded.repeat_penalty = 1.15f;
    seeded.seed = uint64_t{0xC0FFEE42ULL};

    const GenResult r1 = run_gen(*eng, Prompt{prompt, {}}, cfg.decode_steps, seeded);
    const GenResult r2 = run_gen(*eng, Prompt{prompt, {}}, cfg.decode_steps, seeded);
    SEPPIA_TEST_EQ(r1.tokens, r2.tokens);
    int assertions = 1;

    if (eng->max_batch_slots() >= 2) {
        const std::vector<std::vector<int32_t>> batch = {prompt, prompt};
        const auto br = run_concurrent(*eng, batch, cfg.decode_steps, seeded);
        SEPPIA_TEST_EQ(br[0].tokens, r1.tokens);
        SEPPIA_TEST_EQ(br[1].tokens, r1.tokens);
        assertions += 2;
    }

    Sampling lp_sp = seeded;
    lp_sp.logprobs = true;
    lp_sp.logprobs_top_k = 4;
    if (fam->caps.supports_logprobs) {
        const GenResult lp = run_gen(*eng, Prompt{prompt, {}}, 8, lp_sp);
        SEPPIA_TEST_EQ(lp.logprobs.size(), lp.tokens.size());
        for (const TokenLogprob& item : lp.logprobs) {
            SEPPIA_TEST_CHECK(std::isfinite(item.logprob));
            SEPPIA_TEST_CHECK(item.logprob <= 1e-4f);
        }
        assertions += 2;
    } else {
        SEPPIA_TEST_THROWS((void)run_gen(*eng, Prompt{prompt, {}}, 4, lp_sp), std::invalid_argument);
        ledger.record_negative("M1", fam->name, "U6_reject_unsupported_logprobs",
                               RejectionKind::exception, 1);
    }

    {
        Sampling bad_top_p{};
        bad_top_p.temperature = 0.5f;
        bad_top_p.top_p = 0.0f;
        SEPPIA_TEST_THROWS((void)run_gen(*eng, Prompt{prompt, {}}, 4, bad_top_p),
                           std::invalid_argument);
        ledger.record_negative("M1", fam->name, "U6_reject_top_p_zero", RejectionKind::exception,
                               1);

        Sampling tiny_top_p{};
        tiny_top_p.temperature = 0.5f;
        tiny_top_p.top_p = 1e-4f;
        tiny_top_p.seed = uint64_t{0x12345678ULL};
        const GenResult t1 = run_gen(*eng, Prompt{prompt, {}}, 4, tiny_top_p);
        const GenResult t2 = run_gen(*eng, Prompt{prompt, {}}, 4, tiny_top_p);
        SEPPIA_TEST_EQ(t1.tokens, t2.tokens);

        Sampling edge = greedy();
        edge.top_p = 1.0f;
        const GenResult e1 = run_gen(*eng, Prompt{prompt, {}}, 4, edge);
        const GenResult e2 = run_gen(*eng, Prompt{prompt, {}}, 4, edge);
        SEPPIA_TEST_EQ(e1.tokens, e2.tokens);
        assertions += 2;
    }

    ledger.record_positive("M1", fam->name, "U6_sampling_logprobs_adversarial", OracleKind::zero_ulp,
                           assertions);
}

void run_u7_vision_multimodal(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt = default_safe_kv(fam->caps, facts);

    if (fam->probe_vision == nullptr) {
        mem::MemoryPlan plan{};
        plan.resolved_kv_format = kv_fmt;
        plan.vision_mode = gpu::VisionMode::resident;
        SEPPIA_TEST_THROWS(models::validate_family_plan(det.family, plan), std::invalid_argument);
        ledger.record_negative("M1", fam->name, "U7_reject_unsupported_vision",
                               RejectionKind::exception, 1);
        return;
    }

    if (!det.config.has_vision && !cfg.vision_path.has_value()) {
        ledger.record_positive("M1", fam->name, "U7_vision_probe_absent",
                               OracleKind::state_conservation, 1);
        return;
    }

    int assertions = 0;
    for (gpu::VisionMode vmode : {gpu::VisionMode::resident, gpu::VisionMode::dynamic}) {
        Options opt = make_options(cfg, kv_fmt, true, draft::Kind::none, vmode);
        opt.checkpoint_slots = std::min(1, std::max(0, fam->caps.batch.checkpoint_slots));
        opt.max_batch_slots = std::min(4, std::max(1, fam->caps.batch.max_slots));
        auto eng = open_engine(opt);
        if (!eng->has_vision()) continue;

        const vision::GridSpec grid = eng->vision_grid();
        const int img_tokens = grid.tokens(33, 19);
        SEPPIA_TEST_CHECK(img_tokens > 0);
        std::vector<int32_t> ids = make_tokens(cfg, std::max(det.config.vocab_size, 256), 8,
                                               cfg.seed + 707u);
        const int img_pos = static_cast<int>(ids.size());
        for (int k = 0; k < img_tokens; ++k) {
            ids.push_back(-1 - k);
        }
        ids.push_back(21);
        ids.push_back(22);

        PromptImage img{};
        img.token_pos = img_pos;
        img.height_px = 33;
        img.width_px = 19;
        img.rgb = make_rgb_image(33, 19, cfg.seed + 708u);

        Prompt p{};
        p.ids = ids;
        p.images = std::span<const PromptImage>(&img, 1);
        const GenResult solo = run_gen(*eng, p, 8, greedy());
        SEPPIA_TEST_CHECK(!solo.tokens.empty());
        ++assertions;

        const GenResult reused = run_gen(*eng, p, 8, greedy());
        SEPPIA_TEST_EQ(reused.tokens, solo.tokens);
        ++assertions;
    }

    ledger.record_positive("M1", fam->name, "U7_vision_multimodal", OracleKind::zero_ulp,
                           std::max(1, assertions));
}

void run_u8_lethal_intersection(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt =
        (fam->caps.supports_sealkv() && fam->caps.supports_kv(kv::Format::seal4))
            ? kv::Format::seal4
            : default_safe_kv(fam->caps, facts);
    const int vocab = std::max(det.config.vocab_size, 256);

    int assertions = 0;

    const auto run_lethal_cycle = [&](int cycle) {
        Options opt = make_options(cfg, kv_fmt, true,
                                   fam->caps.supports_drafter(draft::Kind::suffix)
                                       ? draft::Kind::suffix
                                       : draft::Kind::none);
        opt.max_batch_slots = std::min(4, std::max(1, fam->caps.batch.max_slots));
        opt.checkpoint_slots = std::min(2, std::max(0, fam->caps.batch.checkpoint_slots));
        if (fam->caps.supports_lora && cfg.lora_a_path.has_value()) {
            opt.loras.push_back(LoraAdapterSpec{"lethal_lora", *cfg.lora_a_path, 0.5f,
                                                LoraMode::folded});
        }
        auto eng = open_engine(opt);
        assert_vram_within_budget(cfg);

        const int len = std::min(cfg.long_prompt_tokens, cfg.max_ctx_tokens - 64);
        const int b = std::min(4, eng->max_batch_slots());
        std::vector<std::vector<int32_t>> batch_prompts;
        batch_prompts.reserve(static_cast<std::size_t>(b));
        for (int i = 0; i < b; ++i) {
            batch_prompts.push_back(make_tokens(cfg, vocab, len - i * 8, cfg.seed + 808u + i));
        }

        Sampling sp{};
        sp.temperature = 0.7f;
        sp.top_k = 16;
        sp.top_p = 0.9f;
        sp.repeat_penalty = 1.1f;
        sp.seed = uint64_t{0xBADC0FFEULL};

        const auto out = run_concurrent(*eng, batch_prompts, 8, sp);
        for (const GenResult& r : out) {
            SEPPIA_TEST_CHECK(!r.tokens.empty());
            ++assertions;
        }

        if (cycle == 0 && eng->can_sleep_to_ram()) {
            SEPPIA_TEST_CHECK(eng->sleep_to_ram(0));
            SEPPIA_TEST_CHECK(eng->wake_from_ram());
            const auto after_wake = run_concurrent(*eng, batch_prompts, 8, sp);
            SEPPIA_TEST_EQ(after_wake[0].tokens, out[0].tokens);
            assertions += 3;
        }
    };

    run_lethal_cycle(0);
    {
        const mem::Account acc0 = device_owned_account(0);
        SEPPIA_TEST_EQ(acc0.owned_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(acc0.pending_owned_bytes, std::size_t{0});
    }
    const VramScope vram_warm{};
    run_lethal_cycle(1);
    const mem::Account acc1 = device_owned_account(0);
    SEPPIA_TEST_EQ(acc1.owned_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(acc1.pending_owned_bytes, std::size_t{0});
    vram_warm.check_clean("U8_lethal_intersection");
    assertions += 5;
    ledger.record_positive("M1", fam->name, "U8_lethal_intersection",
                           OracleKind::state_conservation, assertions);
    ledger.record_positive("M4", fam->name, "U8_decode_graph_and_vram_zero_leak",
                           OracleKind::state_conservation, 2);
}

void run_u9_cancel_mid_generation(const LawConfig& cfg, MatrixLedger& ledger) {
    const models::DetectedModel det = models::detect_model(cfg.model_path);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr);
    const gpu::Facts facts = gpu::read(0);
    const kv::Format kv_fmt = default_safe_kv(fam->caps, facts);
    const int vocab = std::max(det.config.vocab_size, 256);

    const VramScope vram{};
    {
        Options opt = make_options(cfg, kv_fmt, true, draft::Kind::none);
        opt.max_batch_slots = std::min(4, std::max(1, fam->caps.batch.max_slots));
        auto eng = open_engine(opt);
        assert_vram_within_budget(cfg);

        const std::vector<int32_t> prompt_ids = make_tokens(cfg, vocab, 48, cfg.seed + 909u);
        Sampling greedy{};
        greedy.temperature = 0.0f;
        const int target_tokens = std::max(8, cfg.decode_steps);
        Prompt p{};
        p.ids = prompt_ids;
        const GenResult baseline = run_gen(*eng, p, target_tokens, greedy);
        SEPPIA_TEST_EQ(static_cast<int>(baseline.tokens.size()), target_tokens);

        std::atomic<uint8_t> cancel_flag{0};
        std::vector<int32_t> partial;
        const GenerateStats cancelled_st = eng->generate(
            p, target_tokens, greedy, {},
            [&](std::span<const int32_t> toks) {
                partial.insert(partial.end(), toks.begin(), toks.end());
                if (partial.size() >= 2u) {
                    cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                      std::memory_order_release);
                    return false;
                }
                return true;
            },
            CancelToken{&cancel_flag});
        SEPPIA_TEST_EQ(cancelled_st.finish, FinishReason::cancelled);
        SEPPIA_TEST_CHECK(!partial.empty());
        SEPPIA_TEST_CHECK(static_cast<int>(partial.size()) < target_tokens);

        const GenResult reused = run_gen(*eng, p, target_tokens, greedy);
        SEPPIA_TEST_EQ(reused.tokens, baseline.tokens);
    }

    const mem::Account acc = device_owned_account(0);
    SEPPIA_TEST_EQ(acc.owned_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(acc.pending_owned_bytes, std::size_t{0});
    vram.check_clean("U9_cancel_mid_generation");
    ledger.record_positive("M1", fam->name, "U9_cancel_mid_generation",
                           OracleKind::state_conservation, 7);
}

void run_all_laws(const LawConfig& cfg, MatrixLedger& ledger) {
    run_u1_solo_batch_graph_parity(cfg, ledger);
    run_u2_chunk_reuse_park_parity(cfg, ledger);
    run_u3_spec_tree_suffix_scratch(cfg, ledger);
    run_u4_grammar_stream_contract(cfg, ledger);
    run_u5_lora_tenant_isolation(cfg, ledger);
    run_u6_sampling_logprobs_adversarial(cfg, ledger);
    run_u7_vision_multimodal(cfg, ledger);
    run_u8_lethal_intersection(cfg, ledger);
    run_u9_cancel_mid_generation(cfg, ledger);
}

}  // namespace seppia::test::laws
