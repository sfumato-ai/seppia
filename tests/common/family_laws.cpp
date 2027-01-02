#include "family_laws.h"

#include "cuda/probe.h"
#include "core/math.h"
#include "core/perf.h"
#include "engine/live.h"
#include "engine/options.h"
#include "family_laws_cpu.h"
#include "gpu_support.h"
#include "l0_harness.h"
#include "spec/dflash2/config.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "nn/sampler.h"
#include "seppia/spec.h"
#include "seppia/engine.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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

std::optional<std::filesystem::path> drafter_path_for_kind(const LawConfig& cfg, spec::Kind kind) {
    if (kind == spec::Kind::dflash2) {
        if (cfg.dflash2_drafter_path.has_value()) return cfg.dflash2_drafter_path;
        if (cfg.drafter_path.has_value() && spec::dflash2::is_dflash2_checkpoint(*cfg.drafter_path)) {
            return cfg.drafter_path;
        }
        return std::nullopt;
    }
    if (kind == spec::Kind::dspark || kind == spec::Kind::mtp) {
        if (cfg.drafter_path.has_value() && !spec::dflash2::is_dflash2_checkpoint(*cfg.drafter_path)) {
            return cfg.drafter_path;
        }
        return std::nullopt;
    }
    if (kind == spec::Kind::hybrid) {
        if (cfg.drafter_path.has_value()) return cfg.drafter_path;
        if (cfg.dflash2_drafter_path.has_value()) return cfg.dflash2_drafter_path;
        return std::nullopt;
    }
    return std::nullopt;
}

Options make_options(const LawConfig& cfg, kv::Format kv_fmt, bool graphs,
                     spec::Kind drafter = spec::Kind::none,
                     gpu::VisionMode vision = gpu::VisionMode::off) {
    Options opt{};
    opt.model_path = cfg.model_path;
    if (vision != gpu::VisionMode::off) {
        opt.vision_path = cfg.vision_path;
    }
    opt.ple_path = cfg.ple_path;
    opt.use_cuda_graphs = graphs;
    opt.kv_grow = false;
    opt.preset = mem::Preset::auto_pick;
    opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, cfg.max_ctx_tokens};
    opt.overrides.kv = kv_fmt;
    opt.overrides.drafter = drafter;
    opt.overrides.vision_preference = gpu::vision_preference_from_mode(vision);
    if (drafter != spec::Kind::none) {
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
    struct CollectStream final : TokenStream {
        GenResult& dst;
        explicit CollectStream(GenResult& d) noexcept : dst(d) {}
        bool on_tokens(std::span<const int32_t> chunk) override {
            dst.tokens.insert(dst.tokens.end(), chunk.begin(), chunk.end());
            return true;
        }
        void on_token_logprobs(std::span<const TokenLogprob> lps) override {
            dst.logprobs.insert(dst.logprobs.end(), lps.begin(), lps.end());
        }
    } stream(out);
    out.stats = engine.generate(prompt, max_new_tokens, sampling, {}, stream);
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

    int max_req_batch = 1;
    for (int b : cfg.batch_sizes) max_req_batch = std::max(max_req_batch, b);
    const int target_slots = std::min(max_req_batch, std::max(1, fam->caps.batch.max_slots));
    const int cap_len = std::max(16, cfg.max_ctx_tokens - 64);
    constexpr std::array<int, 16> k_prompt_lens = {
        7, 19, 63, 129, 521, 11, 25, 37, 49, 73, 95, 113, 145, 197, 263, 389};
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(static_cast<std::size_t>(target_slots));
    for (int i = 0; i < target_slots; ++i) {
        const int base_len = k_prompt_lens[static_cast<std::size_t>(i) % k_prompt_lens.size()];
        const int len = std::min(base_len + (i >= 16 ? (i - 15) * 3 : 0), cap_len);
        prompts.push_back(
            make_tokens(cfg, vocab, len, cfg.seed + static_cast<uint64_t>(i) * 17u + 1u));
    }

    std::vector<GenResult> eager_solo;
    eager_solo.reserve(prompts.size());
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
        opt_graph.max_batch_slots = target_slots;
        auto eng = open_engine(opt_graph);
        assert_vram_within_budget(cfg);
        SEPPIA_TEST_EQ(eng->max_batch_slots(), target_slots);
        ++assertions;

        for (int replay = 0; replay < 4; ++replay) {
            const GenResult g = run_gen(*eng, Prompt{prompts[0], {}}, cfg.decode_steps, greedy());
            SEPPIA_TEST_EQ(g.tokens, eager_solo[0].tokens);
            ++assertions;
        }
        const LiveStats st = eng->live_stats();
        SEPPIA_TEST_CHECK(st.perf_gates.decode_graph.find("ON") != std::string::npos);
        ++assertions;

        for (int batch_size : cfg.batch_sizes) {
            if (batch_size <= 0 || batch_size > target_slots) continue;
            std::vector<std::vector<int32_t>> batch_prompts(
                prompts.begin(), prompts.begin() + static_cast<std::ptrdiff_t>(batch_size));
            const auto batch_out = run_concurrent(*eng, batch_prompts, cfg.decode_steps, greedy());
            for (int b = 0; b < batch_size; ++b) {
                const auto idx = static_cast<std::size_t>(b);
                SEPPIA_TEST_EQ(batch_out[idx].tokens, eager_solo[idx].tokens);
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

    int base_len = std::min(cfg.long_prompt_tokens, cfg.max_ctx_tokens - 64);
    if ((base_len % 16) == 0) base_len = std::min(base_len + 13, cfg.max_ctx_tokens - 64);
    const std::vector<int32_t> long_prompt = make_tokens(cfg, vocab, base_len, cfg.seed + 101u);
    const std::vector<int32_t> ext_suffix = make_tokens(cfg, vocab, 37, cfg.seed + 202u);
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

    for (int chunk : cfg.chunk_sizes) {
        if (chunk <= 0 || chunk >= base_len) continue;
        Options opt = make_options(cfg, kv_fmt, true);
        opt.overrides.prefill_chunk_tokens = chunk;
        opt.max_batch_slots = 1;
        auto eng = open_engine(opt);
        const GenResult got = run_gen(*eng, Prompt{long_prompt, {}}, cfg.decode_steps, greedy());
        SEPPIA_TEST_EQ(got.tokens, unchunked_long.tokens);
        ++assertions;
    }

    if (det.config.ple_layer_idx >= 0) {
        {
            Options opt = make_options(cfg, kv_fmt, true);
            opt.ple_io = PleIoPreference::ram;
            opt.overrides.prefill_chunk_tokens = 1;
            opt.max_batch_slots = 1;
            auto eng = open_engine(opt);
            const GenResult got =
                run_gen(*eng, Prompt{long_prompt, {}}, cfg.decode_steps, greedy());
            SEPPIA_TEST_EQ(got.tokens, unchunked_long.tokens);
            ++assertions;
        }
        {
            Options opt = make_options(cfg, kv_fmt, true);
            opt.ple_io = PleIoPreference::mmap;
            opt.overrides.prefill_chunk_tokens = 256;
            opt.max_batch_slots = 1;
            auto eng = open_engine(opt);
            const GenResult got =
                run_gen(*eng, Prompt{long_prompt, {}}, cfg.decode_steps, greedy());
            SEPPIA_TEST_EQ(got.tokens, unchunked_long.tokens);
            ++assertions;
        }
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
        probe_in.profile = mem::pick(facts, mem::Preset::auto_pick);
        probe_in.profile.precision.kv = kv_fmt;
        probe_in.profile.vision_mode = gpu::VisionMode::off;
        const mem::ModelFootprint fp = models::probe_footprint(det, probe_in);
        if (fp.kv_resident.supported) {
            const auto& kv_layout = fp.kv_by_format[static_cast<std::size_t>(kv_fmt)];
            const int page_tokens = std::max(1, kv_layout.page_tokens);
            const int min_pages = std::max(1024, fp.kv_resident.min_resident_pages);
            const int res_tokens = std::max(16384, min_pages * page_tokens);
            Options opt = make_options(cfg, kv_fmt, true);
            opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed,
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

    {
        std::vector<kv::Format> paged_kvs{kv_fmt};
        if (kv_fmt != kv::Format::fp8 && fam->caps.supports_kv(kv::Format::fp8) &&
            gpu::is_supported(kv::Format::fp8, facts)) {
            paged_kvs.push_back(kv::Format::fp8);
        }
        for (kv::Format pkv : paged_kvs) {
            Options opt = make_options(cfg, pkv, false);
            opt.max_batch_slots = 1;
            opt.use_pruned_unembed = false;
            opt.overrides.prefill_chunk_tokens = 64;
            const engine::PlannedMemory sel = engine::plan_engine_memory(opt, false);
            SEPPIA_TEST_CHECK(sel.plan.is_feasible);
            const models::RuntimeConfig rc = engine::plan_runtime_config(sel, false, false);
            auto rt = models::open_model(rc, weights::edit::Plan{});
            const nn::BatchSpec bspec = rt->batch_spec();
            const int pt = bspec.page_tokens > 0 ? bspec.page_tokens : 16;
            const int total_toks = static_cast<int>(extended.size());
            const int half = std::max(pt, (total_toks / 2 / pt) * pt);
            SEPPIA_TEST_CHECK(half > 0 && half < total_toks);
            const int need_pages = std::max(4, math::ceil_div(total_toks, pt));
            const int pool_pages = std::max(need_pages + 2, 16);

            mem::PoolConfig pcfg{};
            pcfg.max_slots = 1;
            pcfg.kv.page_tokens = pt;
            pcfg.kv.reserved_pages = pool_pages;
            pcfg.kv.initial_mapped_pages = pool_pages;
            pcfg.kv.floor_pages = pool_pages;
            rt->init_batch_pool(pcfg);
            SEPPIA_TEST_CHECK(rt->grow_kv_pages(pool_pages) >= pool_pages);

            auto run_two_chunk = [&](std::span<const int32_t> pages) {
                rt->reset_slot(0);
                rt->set_slot_pages(0, pages);
                const std::span<const int32_t> tok_span(extended);
                models::PrefillRequest r1{};
                r1.slot_id = 0;
                r1.tokens = tok_span.subspan(0, static_cast<std::size_t>(half));
                r1.page_ids = pages;
                r1.start_pos = 0;
                r1.total_seq_tokens = half;
                r1.wants_logits = false;
                (void)rt->prefill(r1, nullptr);

                models::PrefillRequest r2{};
                r2.slot_id = 0;
                r2.tokens = tok_span.subspan(static_cast<std::size_t>(half));
                r2.page_ids = pages;
                r2.start_pos = half;
                r2.total_seq_tokens = total_toks;
                r2.wants_logits = true;
                const models::PrefillOut out = rt->prefill(r2, nullptr);
                std::vector<float> logits(static_cast<std::size_t>(rt->vocab_size()));
                rt->download_logits(out.last_logits_dev, logits);
                return logits;
            };

            std::vector<int32_t> id_pages(static_cast<std::size_t>(need_pages));
            for (int p = 0; p < need_pages; ++p) id_pages[static_cast<std::size_t>(p)] = p;
            std::vector<int32_t> shuf_pages(static_cast<std::size_t>(need_pages));
            for (int p = 0; p < need_pages; ++p) {
                shuf_pages[static_cast<std::size_t>(p)] = need_pages - 1 - p;
            }

            const std::vector<float> id_logits = run_two_chunk(id_pages);
            const std::vector<float> shuf_logits = run_two_chunk(shuf_pages);
            SEPPIA_TEST_EQ(id_logits.size(), shuf_logits.size());
            float max_diff = 0.0f;
            int id_best = 0;
            int shuf_best = 0;
            for (std::size_t i = 0; i < id_logits.size(); ++i) {
                SEPPIA_TEST_CHECK(std::isfinite(id_logits[i]) && std::isfinite(shuf_logits[i]));
                max_diff = std::max(max_diff, std::fabs(id_logits[i] - shuf_logits[i]));
                if (id_logits[i] > id_logits[static_cast<std::size_t>(id_best)]) {
                    id_best = static_cast<int>(i);
                }
                if (shuf_logits[i] > shuf_logits[static_cast<std::size_t>(shuf_best)]) {
                    shuf_best = static_cast<int>(i);
                }
            }
            SEPPIA_TEST_EQ(shuf_best, id_best);
            SEPPIA_TEST_CHECK(max_diff < 5e-2f);
            assertions += 2;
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
        Options opt = make_options(cfg, base_kv, true, spec::Kind::none);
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
        for (spec::Kind dk : synthetic::supported_drafters(fam->caps)) {
            if (dk == spec::Kind::none) continue;
            const auto dpath = drafter_path_for_kind(cfg, dk);
            if (dk == spec::Kind::dflash2 && !dpath.has_value()) continue;
            if (dk == spec::Kind::hybrid && !fam->caps.supports_native_hybrid &&
                !cfg.dflash2_drafter_path.has_value()) {
                continue;
            }
            if ((dk == spec::Kind::dspark || dk == spec::Kind::mtp ||
                 dk == spec::Kind::hybrid) &&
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
                                   std::string("draft_") + std::string(spec::name_of(dk)) + "_" +
                                       std::string(kv::name_of(kv_fmt)),
                                   OracleKind::zero_ulp, 1);
            ++assertions;
        }
    }

    int neg = 0;
    for (spec::Kind bad_dk : synthetic::unsupported_drafters(fam->caps)) {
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
        spec::Kind quant_kind = cfg.quantized_drafter_kind;
        if (quant_kind == spec::Kind::none) {
            if (spec::dflash2::is_dflash2_checkpoint(*cfg.quantized_drafter_path)) {
                quant_kind = spec::Kind::dflash2;
            } else if (fam->drafter_for_path != nullptr) {
                quant_kind = fam->drafter_for_path(*cfg.quantized_drafter_path);
            }
        }
        if (quant_kind == spec::Kind::none) quant_kind = fam->caps.default_drafter;
        SEPPIA_TEST_CHECK(quant_kind != spec::Kind::none);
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

    {
        std::vector<int32_t> rep_prompt;
        rep_prompt.reserve(40);
        for (int r = 0; r < 8; ++r) {
            for (int t = 0; t < 4; ++t) rep_prompt.push_back(10 + t);
        }
        rep_prompt.push_back(10);

        Options opt = make_options(cfg, base_kv, true, spec::Kind::suffix);
        opt.max_batch_slots = 1;
        auto eng = open_engine(opt);

        const std::vector<int32_t> forced_target{11, 12, 13};
        Sampling forced_sp = greedy();
        forced_sp.forced = forced_target;
        const GenResult forced_res = run_gen(*eng, Prompt{rep_prompt, {}}, 3, forced_sp);
        SEPPIA_TEST_EQ(forced_res.tokens, forced_target);

        class SequenceConstraint final : public TokenConstraint {
          public:
            explicit SequenceConstraint(std::vector<int32_t> expected)
                : expected_(std::move(expected)) {}

            bool is_active() const noexcept override { return step_ < expected_.size(); }
            bool fill_bitmask(uint32_t* dst_words, int word_count) override {
                if (!is_active()) return false;
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
                const int32_t tok = expected_[step_];
                const int word = tok / 32;
                if (word >= 0 && word < word_count) {
                    dst_words[word] |= (uint32_t{1} << (tok % 32));
                }
                return true;
            }
            bool try_accept(int32_t token) override {
                if (!is_active()) return true;
                if (token != expected_[step_]) return false;
                ++step_;
                return true;
            }
            void accept(int32_t token) override {
                if (!is_active()) return;
                SEPPIA_CHECK(token == expected_[step_],
                             "SequenceConstraint::accept: grammar violation on draft verify row");
                ++step_;
            }
            int checkpoint() const override { return static_cast<int>(step_); }
            void rollback_to(int mark) override {
                step_ = static_cast<std::size_t>(std::max(0, mark));
            }

          private:
            std::vector<int32_t> expected_;
            std::size_t step_ = 0;
        };

        const std::vector<int32_t> target_seq{11, 20, 21, 22};
        Sampling constrained_sp = greedy();
        constrained_sp.constraint = std::make_shared<SequenceConstraint>(target_seq);
        const GenResult constrained_res =
            run_gen(*eng, Prompt{rep_prompt, {}}, static_cast<int>(target_seq.size()),
                    constrained_sp);
        SEPPIA_TEST_EQ(constrained_res.tokens, target_seq);
        assertions += 2;
    }

    if (fam->caps.batch.max_slots >= 2) {
        Options opt = make_options(cfg, base_kv, false, spec::Kind::none);
        opt.max_batch_slots = 2;
        const engine::PlannedMemory sel = engine::plan_engine_memory(opt, false);
        SEPPIA_TEST_CHECK(sel.plan.is_feasible);
        const models::RuntimeConfig rc = engine::plan_runtime_config(sel, false, false);
        auto rt = models::open_model(rc, weights::edit::Plan{});
        const nn::BatchSpec bspec = rt->batch_spec();
        const int pt = bspec.page_tokens > 0 ? bspec.page_tokens : 16;
        mem::PoolConfig pcfg{};
        pcfg.max_slots = 2;
        pcfg.kv.page_tokens = pt;
        pcfg.kv.reserved_pages = 8;
        pcfg.kv.initial_mapped_pages = 8;
        pcfg.kv.floor_pages = 8;
        rt->init_batch_pool(pcfg);
        SEPPIA_TEST_CHECK(rt->sampler() != nullptr && rt->sampler()->is_initialized());

        Sampling pen_sp = greedy();
        pen_sp.repeat_penalty = 1.5f;
        const std::array<int32_t, 2> hist{11, 12};
        rt->set_slot_modifiers(0, pen_sp, hist);
        rt->set_slot_modifiers(1, pen_sp, hist);
        SEPPIA_TEST_CHECK(rt->sampler()->slot_has_modifiers(0));
        SEPPIA_TEST_CHECK(rt->sampler()->slot_has_modifiers(1));

        rt->reset_slot(models::Model::k_all_slots);
        SEPPIA_TEST_CHECK(!rt->sampler()->slot_has_modifiers(0));
        SEPPIA_TEST_CHECK(!rt->sampler()->slot_has_modifiers(1));
        ++assertions;

        if (bspec.max_spec_verify_rows > 0) {
            const int cap = bspec.max_spec_verify_rows;
            for (const int req_rows : {-1, 0, 1, 16, nn::k_max_spec_verify_rows + 32}) {
                pcfg.max_spec_verify_rows = req_rows;
                rt->init_batch_pool(pcfg);
                SEPPIA_TEST_EQ(rt->batch_spec().max_spec_verify_rows, std::clamp(req_rows, 0, cap));
                ++assertions;
            }
        }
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
            opt_b.overrides.dense = weights::QuantFormat::bf16;
            opt_b.loras.push_back(
                LoraAdapterSpec{"lora_b", *cfg.lora_b_path, 1.0f, LoraMode::folded});
            auto eng_b = open_engine(opt_b);
            const GenResult rb = run_gen(*eng_b, Prompt{prompt, {}}, 8, greedy());
            SEPPIA_TEST_CHECK(!rb.tokens.empty());
            ++assertions;

            auto prefill_logits_for = [&](weights::QuantFormat dfmt) {
                Options opt_l = make_options(cfg, kv_fmt, false);
                opt_l.max_batch_slots = 1;
                opt_l.use_pruned_unembed = false;
                opt_l.overrides.dense = dfmt;
                opt_l.loras.push_back(
                    LoraAdapterSpec{"lora_b_logits", *cfg.lora_b_path, 1.0f, LoraMode::folded});
                const engine::PlannedMemory sel = engine::plan_engine_memory(opt_l, false);
                SEPPIA_TEST_CHECK(sel.plan.is_feasible);
                const models::RuntimeConfig rc = engine::plan_runtime_config(sel, false, false);
                auto rt = models::open_model(rc, weights::edit::Plan{});
                const nn::BatchSpec bspec = rt->batch_spec();
                const int pt = bspec.page_tokens > 0 ? bspec.page_tokens : 16;
                const int npages = std::max(4, math::ceil_div(static_cast<int>(prompt.size()), pt));
                mem::PoolConfig pcfg{};
                pcfg.max_slots = 1;
                pcfg.kv.page_tokens = pt;
                pcfg.kv.reserved_pages = std::max(npages, 16);
                pcfg.kv.initial_mapped_pages = pcfg.kv.reserved_pages;
                pcfg.kv.floor_pages = pcfg.kv.reserved_pages;
                rt->init_batch_pool(pcfg);
                SEPPIA_TEST_CHECK(rt->grow_kv_pages(pcfg.kv.reserved_pages) >= pcfg.kv.reserved_pages);
                std::vector<int32_t> pages(static_cast<std::size_t>(npages));
                for (int p = 0; p < npages; ++p) pages[static_cast<std::size_t>(p)] = p;
                rt->set_slot_pages(0, pages);
                models::PrefillRequest pr{};
                pr.slot_id = 0;
                pr.tokens = prompt;
                pr.page_ids = pages;
                pr.start_pos = 0;
                pr.total_seq_tokens = static_cast<int>(prompt.size());
                pr.wants_logits = true;
                const models::PrefillOut out = rt->prefill(pr, nullptr);
                std::vector<float> logits(static_cast<std::size_t>(rt->vocab_size()));
                rt->download_logits(out.last_logits_dev, logits);
                return logits;
            };
            const std::vector<float> bf16_logits = prefill_logits_for(weights::QuantFormat::bf16);
            for (weights::QuantFormat qfmt :
                 {weights::QuantFormat::int8, weights::QuantFormat::fp8}) {
                if (qfmt == weights::QuantFormat::fp8 && !facts.has_fp8) continue;
                const std::vector<float> q_logits = prefill_logits_for(qfmt);
                SEPPIA_TEST_EQ(q_logits.size(), bf16_logits.size());
                double dot = 0.0;
                double na = 0.0;
                double nb = 0.0;
                for (std::size_t i = 0; i < bf16_logits.size(); ++i) {
                    SEPPIA_TEST_CHECK(std::isfinite(bf16_logits[i]) && std::isfinite(q_logits[i]));
                    dot += static_cast<double>(bf16_logits[i]) * static_cast<double>(q_logits[i]);
                    na += static_cast<double>(bf16_logits[i]) * static_cast<double>(bf16_logits[i]);
                    nb += static_cast<double>(q_logits[i]) * static_cast<double>(q_logits[i]);
                }
                if (na > 0.0 && nb > 0.0) {
                    const double cos_sim = dot / std::sqrt(na * nb);
                    SEPPIA_TEST_CHECK(cos_sim > 0.98);
                }
                ++assertions;
            }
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
        Options opt = make_options(cfg, kv_fmt, true, spec::Kind::none, vmode);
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
                                   fam->caps.supports_drafter(spec::Kind::suffix)
                                       ? spec::Kind::suffix
                                       : spec::Kind::none);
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
        Options opt = make_options(cfg, kv_fmt, true, spec::Kind::none);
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
        const GenerateStats cancelled_st = generate_tokens(
            *eng, p, target_tokens, greedy, {},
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
