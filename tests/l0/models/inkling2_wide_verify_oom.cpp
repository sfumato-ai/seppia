#include "mem/admission.h"
#include "cuda/probe.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "l0_harness.h"
#include "models/inkling2/internal.h"
#include "spec/plan/verify.h"
#include "spec/suffix.h"
#include "synthetic/inkling2.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::inkling2;
using namespace seppia::test::l0;

std::size_t synthetic_scratch_bytes(int max_t, const WideVerifyRuntime&) {
    return static_cast<std::size_t>(max_t) * (std::size_t{2} << 20);
}

void noop_bind_tables(WideVerifyRuntime&, Stream) {}

void test_wide_verify_oom_atomic_and_unpoisoned(GpuContext& ctx) {
    VramScope vram;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    auto& ledger = cuda::memory_ledger();
    const mem::Resource k_gpu{mem::ResourceKind::device, device};
    const mem::CeilingScope base_budget(ledger, {{k_gpu, std::size_t{0}, {}}});
    ledger.refresh(cuda::observe_memory, false, {&k_gpu, 1});
    const auto snap = ledger.probe(k_gpu);
    SEPPIA_TEST_CHECK(snap.has_value());
    const std::size_t base_used =
        std::max(snap->account.owned_bytes, snap->account.observed_used_bytes);

    {
        perf::state().reset();
        const mem::CeilingScope tight(
            ledger, {{k_gpu, snap->account.free_bytes, base_used}});
        WideVerifyRuntime wide{};
        const bool ok1 = init_wide_verify_runtime(wide, 128, false, 0, ctx.stream.get(),
                                                  synthetic_scratch_bytes, noop_bind_tables);
        SEPPIA_TEST_CHECK(!ok1);
        SEPPIA_TEST_CHECK(wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 0);
        SEPPIA_TEST_CHECK(!wide.dev_buf);
        SEPPIA_TEST_CHECK(!wide.host_buf);
        SEPPIA_TEST_CHECK(wide.results_host == nullptr);
        SEPPIA_TEST_EQ(test::perf_note_count("wide_verify_oom"), std::size_t{1});

        const bool ok2 = init_wide_verify_runtime(wide, 128, false, 0, ctx.stream.get(),
                                                  synthetic_scratch_bytes, noop_bind_tables);
        SEPPIA_TEST_CHECK(!ok2);
        SEPPIA_TEST_CHECK(wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 0);
        SEPPIA_TEST_CHECK(!wide.dev_buf);
        SEPPIA_TEST_EQ(test::perf_note_count("wide_verify_oom"), std::size_t{1});
    }

    {
        perf::state().reset();
        WideVerifyRuntime wide{};
        SEPPIA_TEST_THROWS(
            (void)init_wide_verify_runtime(
                wide, 16, false, 0, ctx.stream.get(), synthetic_scratch_bytes,
                [](WideVerifyRuntime&, Stream) { throw std::runtime_error("injected upload fail"); }),
            std::runtime_error);
        SEPPIA_TEST_CHECK(!wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 0);
        SEPPIA_TEST_CHECK(!wide.dev_buf);
        SEPPIA_TEST_CHECK(!wide.host_buf);
        SEPPIA_TEST_CHECK(wide.results_host == nullptr);

        const bool recovered = init_wide_verify_runtime(
            wide, 16, false, 0, ctx.stream.get(), synthetic_scratch_bytes, noop_bind_tables);
        SEPPIA_TEST_CHECK(recovered);
        SEPPIA_TEST_CHECK(wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 16);
        SEPPIA_TEST_CHECK(static_cast<bool>(wide.dev_buf));
        SEPPIA_TEST_CHECK(wide.results_host != nullptr);
    }

    {
        perf::state().reset();
        WideVerifyRuntime wide{};
        const auto probe_need = [&](int cand) {
            WideVerifyRuntime p{};
            const std::size_t sc = synthetic_scratch_bytes(cand, p);
            return sc + static_cast<std::size_t>(cand) * (std::size_t{4} << 20);
        };
        const std::size_t cap_16 = base_used + probe_need(16) + (std::size_t{80} << 20);
        const std::size_t cap_128 = base_used + probe_need(128);
        if (cap_16 < cap_128) {
            const mem::CeilingScope step_down_budget(
                ledger, {{k_gpu, std::size_t{0}, cap_16}});
            const bool ok = init_wide_verify_runtime(
                wide, 128, false, 0, ctx.stream.get(), synthetic_scratch_bytes, noop_bind_tables);
            SEPPIA_TEST_CHECK(ok);
            SEPPIA_TEST_CHECK(wide.initialized);
            SEPPIA_TEST_CHECK(wide.max_tokens >= 16 && wide.max_tokens < 128);
            SEPPIA_TEST_CHECK(static_cast<bool>(wide.dev_buf));
            SEPPIA_TEST_EQ(test::perf_note_count("wide_verify_oom"), std::size_t{0});
        }
    }

    ctx.sync();
    vram.check_clean("inkling2_wide_verify_oom");
}

void test_measure_batch_scratch_dominates_all_buckets() {
    namespace attn = seppia::kernels::attn;
    const int max_top_k = seppia::kernels::head::pruned::k_max_top_k;
    const std::array<std::pair<nn::HeadSamplePath, int>, 3> head_paths = {{
        {nn::HeadSamplePath::dense_logits, 0},
        {nn::HeadSamplePath::pruned_argmax, 1},
        {nn::HeadSamplePath::pruned_topk, max_top_k},
    }};

    for (int sms : {82, 128, 170, 188}) {
        gpu::Facts facts{};
        facts.cc_major = (sms >= 170) ? 12 : 8;
        facts.cc_minor = (sms == 82) ? 6 : (sms == 128 ? 9 : 0);
        facts.sms = sms;
        facts.has_l2_evict_first = true;
        facts.has_pdl = (facts.cc_major >= 9);
        gpu::Paths paths{};
        paths.l2_evict_first = true;
        paths.pdl = facts.has_pdl;

        for (const auto& [max_slots, max_rows] : std::array<std::pair<int, int>, 4>{
                 {{1, 1}, {4, 16}, {8, 48}, {16, 64}}}) {
            Model model(Model::MeasureOnlyTag{}, facts, paths, max_slots, max_rows);
            const std::size_t arena_bytes = model.measure_batch_scratch_bytes(max_rows);
            SEPPIA_TEST_CHECK(arena_bytes >
                              attn::decode_paged_scratch_bytes_for(1, 1, sms, 0));

            for (const auto& [hp, tk] : head_paths) {
                const std::size_t solo_need =
                    model.measure_batch_step_bytes(k_step_batch_solo, hp, tk, false, 1, 1);
                SEPPIA_TEST_CHECK(solo_need <= arena_bytes);
            }

            const int max_nonspec = std::min(max_slots, max_rows);
            for (int b = 1; b <= max_nonspec; ++b) {
                for (const auto& [hp, tk] : head_paths) {
                    const std::size_t need =
                        model.measure_batch_step_bytes(k_step_batch_multi, hp, tk, false, b, b);
                    SEPPIA_TEST_CHECK(need <= arena_bytes);
                }
            }

            for (int r = 1; r <= max_rows; ++r) {
                const std::size_t need_b1 = model.measure_batch_step_bytes(
                    k_step_batch_multi, nn::HeadSamplePath::dense_logits, 0, true, 1, r);
                SEPPIA_TEST_CHECK(need_b1 <= arena_bytes);
                const int b_hi = std::min(max_slots, r);
                if (b_hi > 1) {
                    const std::size_t need_bhi = model.measure_batch_step_bytes(
                        k_step_batch_multi, nn::HeadSamplePath::dense_logits, 0, true, b_hi, r);
                    SEPPIA_TEST_CHECK(need_bhi <= arena_bytes);
                }
            }

            if (sms == 128 && max_slots == 8 && max_rows == 48) {
                for (const auto& [hp, tk] : head_paths) {
                    const std::size_t need_40 =
                        model.measure_batch_step_bytes(k_step_batch_multi, hp, tk, true, 1, 40);
                    SEPPIA_TEST_CHECK(need_40 <= arena_bytes);
                }
            }
        }
    }
}

void test_inkling2_scratch_arena_fixed_ssot(GpuContext& ctx) {
    VramScope vram;
    ModelConfig synth_cfg = ModelConfig::inkling2_mini();
    synth_cfg.num_layers = 8;
    synth_cfg.loop_start = 2;
    synth_cfg.loop_end = 6;
    synth_cfg.loop_passes = 2;
    synth_cfg.hidden = 512;
    synth_cfg.q_heads = 8;
    synth_cfg.kv_heads = 2;
    synth_cfg.head_dim = 64;
    synth_cfg.inter_size = 256;
    synth_cfg.experts = 8;
    synth_cfg.top_k = 2;
    synth_cfg.vocab_size = 4096;
    synth_cfg.vocab_padded = 4096;
    const ArchParams synth_arch = ArchParams::from_config(synth_cfg, {}, 2);
    SEPPIA_TEST_CHECK(!synth_arch.is_prod());

    mem::Profile profile{};
    profile.prefill_chunk_tokens = 256;
    profile.precision.kv = kv::Format::int8;
    profile.precision.paths = ctx.paths;

    for (const ArchParams& arch : {ArchParams::production(), synth_arch}) {
        for (const bool enable_spec : {false, true}) {
            State st{};
            st.arch = arch;
            st.init_layout();
            st.kv.max_ctx = 4096;
            st.kv.format = kv::Format::int8;
            const int max_m = enable_spec ? k_decode_widths.back() : 1;
            const std::size_t dec_bytes = estimate_decode_scratch_bytes(arch, max_m);
            const std::size_t pf_bytes = std::max(dec_bytes, std::size_t{4} << 20);
            auto arena = ScratchArena::create(ctx.facts, profile, st, enable_spec, pf_bytes,
                                              dec_bytes, ctx.stream.get());
            SEPPIA_TEST_CHECK(arena != nullptr);
            SEPPIA_TEST_CHECK(arena->arena.capacity_bytes() >=
                              std::max(pf_bytes, dec_bytes));
            arena.reset();
        }
    }
    ctx.sync();
    vram.check_clean("inkling2_scratch_arena_fixed_ssot");
}

class SyntheticBurstDrafter final : public spec::Drafter {
  public:
    SyntheticBurstDrafter(std::vector<int32_t> ref_tokens, int vocab_size)
        : ref_(std::move(ref_tokens)),
          vocab_(vocab_size),
          dev_tokens_(static_cast<std::size_t>(k_max_draft) * sizeof(int32_t)) {}

    spec::Caps caps() const noexcept override {
        spec::Caps c{};
        c.kind = spec::Kind::dflash2;
        c.fingerprint_hash = 0x51A1C0DEull;
        c.max_tokens = 4;
        c.has_taps = false;
        return c;
    }
    spec::Proposal proposal_buffers() const noexcept override {
        spec::Proposal p{};
        p.mode = spec::Mode::greedy_only;
        p.tokens_dev = static_cast<const int32_t*>(dev_tokens_.data());
        p.max_tokens = 4;
        return p;
    }

    void reset(Stream) override { emitted_ = 0; }

    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}

    spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream stream) override {
        return make_linear_proposal(stream);
    }

    spec::Proposal advance(std::span<const int32_t> verified_tokens, const int32_t*,
                           const uint16_t*, int, const spec::DraftArgs&, Stream stream) override {
        emitted_ += static_cast<int>(verified_tokens.size());
        return make_linear_proposal(stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t*, const uint16_t*,
                      int, Stream) override {
        emitted_ += static_cast<int>(accepted_tokens.size());
    }

    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    spec::CheckpointSpans checkpoint_spans() override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }

  private:
    static constexpr int k_max_draft = 32;

    spec::Proposal make_linear_proposal(Stream stream) {
        std::array<int32_t, 3> host{};
        const int base = emitted_ + 1;
        for (int i = 0; i < 3; ++i) {
            const int idx = base + i;
            int32_t tok = (idx < static_cast<int>(ref_.size())) ? ref_[static_cast<std::size_t>(idx)]
                                                                : 1;
            if (i == 2) tok = (tok + 1) % vocab_;
            host[static_cast<std::size_t>(i)] = tok;
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), host.data(), host.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
        spec::Proposal p = proposal_buffers();
        p.host_count = 3;
        return p;
    }

    std::vector<int32_t> ref_;
    int vocab_ = 1024;
    int emitted_ = 0;
    cuda::DeviceBuffer dev_tokens_;
};

struct WideSink final : spec::RoundSink {
    int wide_rounds = 0;
    int last_wide_proposed = 0;
    int last_wide_accepted = -1;

    bool after_round(int, std::span<const int32_t> committed_tokens,
                     int round_draft_tokens = 0) override {
        if (round_draft_tokens >= spec::k_min_wide_draft_tokens) {
            ++wide_rounds;
            last_wide_proposed = round_draft_tokens;
            last_wide_accepted = std::max(0, static_cast<int>(committed_tokens.size()) - 1);
        }
        return true;
    }
};

int32_t argmax_dev_logits(const float* logits_dev, int vocab_size, Stream stream) {
    std::vector<float> host(static_cast<std::size_t>(vocab_size));
    CUDA_CHECK(cudaMemcpyAsync(host.data(), logits_dev, host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    int32_t best_id = 0;
    float best_val = host[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (host[static_cast<std::size_t>(i)] > best_val) {
            best_val = host[static_cast<std::size_t>(i)];
            best_id = i;
        }
    }
    return best_id;
}

void test_inkling2_paged_solo_after_c4_and_wide_rollback(GpuContext& ctx) {
    {
        cuda::OwnedStream warm_stream = cuda::OwnedStream::create();
        seppia::kernels::blas::prewarm(0, warm_stream.get());
        cuda::sync_setup(warm_stream.get());
    }
    test::TempDir tmp("seppia_ik2_paged_solo_spec");
    test::synthetic::BuildOptions bopts{};
    bopts.with_native_drafter = false;
    const test::synthetic::CheckpointPaths cp =
        test::synthetic::inkling2_synthetic().write_checkpoint(tmp.path(), bopts);
    SEPPIA_TEST_CHECK(!cp.model_path.empty());
    const ModelConfig syn_model_cfg = models::detect_model(cp.model_path).config;

    const std::vector<int32_t> prompt = {
        7, 13, 29, 41, 53, 67, 79, 89, 101, 113,
        127, 139, 149, 163, 179, 191, 199, 211, 227, 239,
    };
    constexpr int k_gen_tokens = 24;
    constexpr int k_ctx_tokens = 256;
    constexpr int k_total_pages = k_ctx_tokens / k_page_tokens;

    for (const kv::Format fmt : {kv::Format::bf16, kv::Format::seal4}) {
        VramScope vram;
        {
            models::RuntimeConfig cfg{};
            cfg.model_path = cp.model_path;
            cfg.model = syn_model_cfg;
            cfg.facts = ctx.facts;
            cfg.profile.precision.dense = weights::QuantFormat::bf16;
            cfg.profile.precision.kv = fmt;
            cfg.profile.precision.paths = ctx.paths;
            cfg.profile.prefill_chunk_tokens = 64;
            cfg.max_ctx_tokens = k_ctx_tokens;
            cfg.enable_spec = true;
            cfg.use_cuda_graphs = false;

            Model model(cfg, weights::edit::Plan{});
            SEPPIA_TEST_EQ(model.supports_paged_solo_spec(), !model.kv_resident_active());
            SEPPIA_TEST_CHECK(model.supports_paged_solo_spec());

            const int vocab = model.vocab_size();
            const models::PrefillOut ref_pf =
                model.prefill_one(models::PrefillRequest{.tokens = prompt}, nullptr);
            SEPPIA_TEST_CHECK(ref_pf.last_logits_dev != nullptr);
            std::vector<int32_t> ref_tokens;
            ref_tokens.reserve(k_gen_tokens);
            int32_t cur_tok = argmax_dev_logits(ref_pf.last_logits_dev, vocab, model.stream());
            ref_tokens.push_back(cur_tok);
            int cur_pos = static_cast<int>(prompt.size());
            while (static_cast<int>(ref_tokens.size()) < k_gen_tokens) {
                const std::array<int32_t, 1> step_in{cur_tok};
                const float* logits = model.step_logits(step_in, cur_pos);
                cur_tok = argmax_dev_logits(logits, vocab, model.stream());
                ref_tokens.push_back(cur_tok);
                ++cur_pos;
            }

            const mem::PoolConfig pool_cfg{
                .max_slots = 4,
                .kv =
                    {
                        .ctx_tokens = k_ctx_tokens,
                        .page_tokens = k_page_tokens,
                        .reserved_pages = k_total_pages,
                        .initial_mapped_pages = k_total_pages,
                        .floor_pages = k_total_pages,
                    },
                .max_spec_verify_rows = 16,
                .prefill_chunk_tokens = 64,
            };
            model.init_batch_pool(pool_cfg);
            SEPPIA_TEST_EQ(model.supports_paged_solo_spec(), !model.kv_resident_active());

            const std::array<std::array<int32_t, 4>, 4> c4_pages = {{
                {{0, 4, 8, 12}},
                {{1, 5, 9, 13}},
                {{2, 6, 10, 14}},
                {{3, 7, 11, 15}},
            }};
            std::array<nn::SlotInput, 4> batch_slots{};
            std::array<nn::SlotSampling, 4> batch_sampling{};
            for (int s = 0; s < 4; ++s) {
                model.reset_slot(s);
                model.update_kv_pages(models::KvPageOp{
                    .kind = models::KvPageOpKind::set_slot,
                    .slot_id = s,
                    .pages = c4_pages[static_cast<std::size_t>(s)],
                });
                std::vector<int32_t> dirty_prompt(18);
                for (int j = 0; j < 18; ++j) dirty_prompt[static_cast<std::size_t>(j)] = 300 + s * 31 + j;
                const models::PrefillOut pf = model.prefill_one(
                    models::PrefillRequest{
                        .tokens = dirty_prompt,
                        .slot_id = s,
                        .page_ids = c4_pages[static_cast<std::size_t>(s)],
                        .total_seq_tokens = static_cast<int>(dirty_prompt.size()),
                    },
                    nullptr);
                SEPPIA_TEST_CHECK(pf.last_logits_dev != nullptr);
                batch_slots[static_cast<std::size_t>(s)] = nn::SlotInput{
                    .slot_id = s,
                    .token_id = 350 + s,
                    .seq_tokens = static_cast<int32_t>(dirty_prompt.size()),
                    .draft_tokens = 0,
                    .offset_rows = s,
                };
                batch_sampling[static_cast<std::size_t>(s)] = nn::SlotSampling{};
            }
            const nn::BatchOut c4_out = model.step_batch(nn::BatchRequest{
                .bucket_slots = 4,
                .verify_bucket_rows = 0,
                .active_slots = 4,
                .total_rows = 4,
                .slots = batch_slots,
                .sampling = batch_sampling,
                .allow_graph = false,
            });
            SEPPIA_TEST_EQ(c4_out.sampled_tokens.size(), std::size_t{4});

            const std::array<std::vector<int32_t>, 2> scrambled_sets = {{
                {11, 7, 13, 3, 9, 1, 14, 5, 10, 2, 12, 4, 8, 6, 15, 0},
                {14, 2, 10, 6, 15, 1, 12, 4, 8, 0, 13, 3, 9, 5, 11, 7},
            }};
            for (int mode = 0; mode < 2; ++mode) {
                const bool trigger_wide = (mode == 1);
                for (int s = 0; s < 4; ++s) model.reset_slot(s);
                const auto& pages = scrambled_sets[static_cast<std::size_t>(mode)];
                model.update_kv_pages(models::KvPageOp{
                    .kind = models::KvPageOpKind::set_slot,
                    .slot_id = 0,
                    .pages = pages,
                });
                const models::PrefillOut pf = model.prefill_one(
                    models::PrefillRequest{
                        .tokens = prompt,
                        .slot_id = 0,
                        .page_ids = pages,
                        .total_seq_tokens = static_cast<int>(prompt.size()),
                    },
                    nullptr);
                SEPPIA_TEST_CHECK(pf.last_logits_dev != nullptr);

                SyntheticBurstDrafter drafter(ref_tokens, vocab);
                std::optional<spec::SuffixPool> suffix;
                if (trigger_wide) {
                    suffix.emplace(spec::k_suffix_placeholder_sentinel, k_ctx_tokens, std::nullopt,
                                   spec::k_suffix_max_tokens, false, vocab);
                    std::vector<int32_t> corpus = prompt;
                    corpus.push_back(ref_tokens[0]);
                    for (int i = 0; i < 15; ++i) {
                        int32_t tok = ref_tokens[static_cast<std::size_t>(1 + i)];
                        if (i == 3) tok = (tok + 1) % vocab;
                        corpus.push_back(tok);
                    }
                    const auto corpus_path = tmp.path() / "wide_rollback.corpus";
                    spec::SuffixIndex::write_corpus_file(corpus_path, corpus);
                    suffix->load_corpus(corpus_path, vocab);
                    suffix->reset_slot(0);
                    suffix->slot(0).append(0, prompt);
                }
                WideSink wide_sink;
                std::vector<int32_t> got_tokens;
                got_tokens.reserve(k_gen_tokens);
                Sampling sp{};
                sp.temperature = 0.0f;
                const models::SpecRequest sreq{
                    .first_logits_dev = pf.last_logits_dev,
                    .start_pos = static_cast<int>(prompt.size()),
                    .max_new_tokens = k_gen_tokens,
                    .sampling = sp,
                    .drafter = &drafter,
                    .suffix = suffix ? &*suffix : nullptr,
                    .prompt_ids = prompt,
                    .sink = trigger_wide ? &wide_sink : nullptr,
                };
                const auto on_tok = [&](std::span<const int32_t> emitted) {
                    got_tokens.insert(got_tokens.end(), emitted.begin(), emitted.end());
                    return true;
                };
                (void)model.run_spec_decode(sreq, on_tok);

                SEPPIA_TEST_EQ(got_tokens.size(), ref_tokens.size());
                for (std::size_t i = 0; i < ref_tokens.size(); ++i) {
                    SEPPIA_TEST_EQ(got_tokens[i], ref_tokens[i]);
                }
                if (trigger_wide) {
                    SEPPIA_TEST_CHECK(wide_sink.wide_rounds >= 1);
                    SEPPIA_TEST_EQ(wide_sink.last_wide_proposed, 15);
                    SEPPIA_TEST_EQ(wide_sink.last_wide_accepted, 3);
                }
            }
        }
        ctx.sync();
        vram.check_clean("inkling2_paged_solo_after_c4_and_wide_rollback");
    }
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return 77;
    }
    return seppia::test::run("inkling2_wide_verify_oom", [] {
        GpuContext ctx;
        test_wide_verify_oom_atomic_and_unpoisoned(ctx);
        test_measure_batch_scratch_dominates_all_buckets();
        test_inkling2_scratch_arena_fixed_ssot(ctx);
        test_inkling2_paged_solo_after_c4_and_wide_rollback(ctx);
    });
}
