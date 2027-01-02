#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "l0_harness.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/deepseek/deepseek.h"
#include "models/inkling2/inkling2.h"
#include "models/muse_glimmer/muse_glimmer.h"
#include "models/nemochonk/nemochonk.h"
#include "models/qwen35/qwen35.h"
#include "models/qwen4/qwen4.h"
#include "nn/sampler.h"
#include "spec/verify.h"
#include "synthetic/deepseek.h"
#include "synthetic/inkling2.h"
#include "synthetic/muse_glimmer.h"
#include "synthetic/nemochonk.h"
#include "synthetic/qwen35.h"
#include "synthetic/qwen4.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

struct SimpleMaskConstraint final : public TokenConstraint {
    int32_t allowed_tok = 0;
    bool active = true;
    std::vector<int32_t> pending_forced;
    int accept_calls = 0;

    bool is_active() const noexcept override { return active; }
    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        return pending_forced;
    }
    bool fill_bitmask(uint32_t* words, int n) override {
        if (!active || n <= 0) return false;
        std::fill_n(words, n, 0u);
        const int word_idx = allowed_tok / 32;
        const int bit_idx = allowed_tok % 32;
        if (word_idx >= 0 && word_idx < n) {
            words[word_idx] = (uint32_t{1} << bit_idx);
        }
        return true;
    }
    bool try_accept(int32_t) override { return true; }
    void accept(int32_t) override {
        ++accept_calls;
        if (!pending_forced.empty()) pending_forced.erase(pending_forced.begin());
    }
    int checkpoint() const override { return static_cast<int>(pending_forced.size()); }
    void rollback_to(int mark) override {
        pending_forced.resize(static_cast<std::size_t>(std::max(0, mark)));
    }
};

struct PostTreeConstraint final : public TokenConstraint {
    int trigger_after_accepts = 0;
    bool trigger_forced = false;
    bool armed = false;
    bool active = false;
    int accept_count = 0;
    int32_t forced_only_tok = 7;
    std::vector<int32_t> pending;

    bool is_active() const noexcept override { return active; }
    std::span<const int32_t> pending_forced_tokens() const noexcept override { return pending; }
    bool fill_bitmask(uint32_t* words, int n) override {
        if (!active || n <= 0) return false;
        std::fill_n(words, n, 0u);
        const int word_idx = forced_only_tok / 32;
        const int bit_idx = forced_only_tok % 32;
        if (word_idx >= 0 && word_idx < n) words[word_idx] = (uint32_t{1} << bit_idx);
        return true;
    }
    bool try_accept(int32_t) override { return true; }
    void accept(int32_t) override {
        ++accept_count;
        if (!pending.empty()) {
            pending.erase(pending.begin());
            return;
        }
        if (!armed && accept_count >= trigger_after_accepts) {
            armed = true;
            active = true;
            if (trigger_forced) pending = {17, 18, 19};
        }
    }
    int checkpoint() const override { return static_cast<int>(pending.size()); }
    void rollback_to(int mark) override {
        pending.resize(static_cast<std::size_t>(std::max(0, mark)));
    }
};

class ForwardingDrafter final : public spec::Drafter {
  public:
    explicit ForwardingDrafter(spec::Drafter& inner) noexcept : inner_(inner) {}

    int throw_on_advance_call = -1;
    int advance_calls = 0;
    int propose_calls = 0;
    int tree_proposals_seen = 0;

    spec::Caps caps() const noexcept override { return inner_.caps(); }
    spec::Proposal proposal_buffers() const noexcept override { return inner_.proposal_buffers(); }

    void reset(Stream stream) override {
        advance_calls = 0;
        propose_calls = 0;
        tree_proposals_seen = 0;
        inner_.reset(stream);
    }
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        inner_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }
    spec::Proposal propose(int32_t anchor_token, int pos, const spec::DraftArgs& args,
                           Stream stream) override {
        ++propose_calls;
        spec::Proposal p = inner_.propose(anchor_token, pos, args, stream);
        if (p.tree_spec_dev != nullptr) ++tree_proposals_seen;
        return p;
    }
    spec::Proposal advance(std::span<const int32_t> verified_tokens,
                           const int32_t* verified_tokens_dev, const uint16_t* taps_bf16_dev,
                           int first_accepted_pos, const spec::DraftArgs& args,
                           Stream stream) override {
        ++advance_calls;
        if (throw_on_advance_call > 0 && advance_calls == throw_on_advance_call) {
            throw std::runtime_error("injected_overlap_failure");
        }
        spec::Proposal p = inner_.advance(verified_tokens, verified_tokens_dev, taps_bf16_dev,
                                          first_accepted_pos, args, stream);
        if (p.tree_spec_dev != nullptr) ++tree_proposals_seen;
        return p;
    }
    void finish_round(std::span<const int32_t> accepted_drafts,
                      const int32_t* accepted_drafts_dev, const uint16_t* taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        inner_.finish_round(accepted_drafts, accepted_drafts_dev, taps_bf16_dev,
                            first_accepted_pos, stream);
    }
    void save_checkpoint(Stream stream) override { inner_.save_checkpoint(stream); }
    void restore_checkpoint(Stream stream) override { inner_.restore_checkpoint(stream); }
    spec::CheckpointSpans checkpoint_spans() override { return inner_.checkpoint_spans(); }
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        return inner_.adopt_checkpoint(ctx_tokens, stream);
    }

  private:
    spec::Drafter& inner_;
};

void test_slot_sampler_verify_solo_errors_and_gumbel(GpuContext& ctx) {
    constexpr int k_vocab = 256;
    constexpr int k_padded_stride = 384;
    constexpr int k_rows = 4;

    nn::SlotSampler sampler;
    sampler.init(k_vocab, 1, 8, ctx.stream.get(), 0.0f, 0, 0);

    DeviceArray<float> dev_logits(static_cast<std::size_t>(k_rows) * k_padded_stride);

    auto make_base_logits = [&]() {
        std::vector<float> host(static_cast<std::size_t>(k_rows) * k_padded_stride, -4.0f);
        for (int r = 0; r < k_rows; ++r) {
            float* row = host.data() + static_cast<std::size_t>(r) * k_padded_stride;
            for (int v = 0; v < k_vocab; ++v) {
                row[v] = -2.0f + 0.015f * static_cast<float>((v * 7 + r * 13) % 41);
            }
            row[10 + r * 3] = 3.5f;
            row[11 + r * 3] = 3.2f;
            row[12 + r * 3] = 2.9f;
            for (int p = k_vocab; p < k_padded_stride; ++p) {
                row[p] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        return host;
    };

    const kernels::head::SamplingParams stochastic_sp{
        .temperature = 0.8f,
        .top_k = 0,
        .top_p = 1.0f,
        .softcap = 0.0f,
        .min_p = 0.0f,
    };

    {
        const std::vector<float> base = make_base_logits();
        dev_logits.upload(base);

        std::array<int32_t, k_rows> ref_tokens{};
        for (int r = 0; r < k_rows; ++r) {
            kernels::head::SamplerRng ref_rng{0xC0FFEE1234ULL, 100ULL + static_cast<uint64_t>(r)};
            ref_tokens[static_cast<std::size_t>(r)] = sampler.sample_solo_single(
                dev_logits.get() + static_cast<std::size_t>(r) * k_padded_stride, k_padded_stride,
                stochastic_sp, ref_rng, nullptr, false, ctx.stream.get());
            SEPPIA_TEST_EQ(ref_rng.counter, 100ULL + static_cast<uint64_t>(r + 1));
        }

        const std::array<int32_t, k_rows> verify_toks{
            5,
            ref_tokens[0],
            ref_tokens[1],
            (ref_tokens[2] + 1) % k_vocab,
        };
        const nn::SlotSampler::SoloVerifyOut res =
            sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
                .logits_dev = dev_logits.get(),
                .logits_stride_elems = k_padded_stride,
                .pos = 12,
                .rows = k_rows,
                .tokens = verify_toks,
                .sampling = stochastic_sp,
                .rng = kernels::head::SamplerRng{0xC0FFEE1234ULL, 100ULL},
                .has_modifiers = false,
                .stream = ctx.stream.get(),
            });
        SEPPIA_TEST_EQ(res.accepted, 2);
        SEPPIA_TEST_EQ(res.emitted_count, 3);
        SEPPIA_TEST_EQ(res.emitted[0], ref_tokens[0]);
        SEPPIA_TEST_EQ(res.emitted[1], ref_tokens[1]);
        SEPPIA_TEST_EQ(res.emitted[2], ref_tokens[2]);
        SEPPIA_TEST_EQ(res.next_token, ref_tokens[2]);
        SEPPIA_TEST_EQ(res.rng_counter_after, 103ULL);
    }

    for (int bad_kind = 0; bad_kind < 3; ++bad_kind) {
        for (int rows : {1, k_rows}) {
            std::vector<float> bad = make_base_logits();
            float* target_row = bad.data() + static_cast<std::size_t>(rows - 1) * k_padded_stride;
            if (bad_kind == 0) {
                target_row[7] = std::numeric_limits<float>::quiet_NaN();
            } else if (bad_kind == 1) {
                target_row[7] = std::numeric_limits<float>::infinity();
            } else {
                std::fill_n(target_row, k_vocab, -std::numeric_limits<float>::infinity());
            }
            dev_logits.upload(bad);
            const std::array<int32_t, k_rows> toks{1, 10, 13, 16};
            SEPPIA_TEST_THROWS(
                (void)sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
                    .logits_dev = dev_logits.get(),
                    .logits_stride_elems = k_padded_stride,
                    .pos = 4,
                    .rows = rows,
                    .tokens = std::span<const int32_t>(toks.data(), static_cast<std::size_t>(rows)),
                    .sampling = kernels::head::SamplingParams{.temperature = 0.0f},
                    .rng = kernels::head::SamplerRng{1ULL, 0ULL},
                    .stream = ctx.stream.get(),
                }),
                std::runtime_error);
        }
    }

    {
        std::vector<float> masked = make_base_logits();
        dev_logits.upload(masked);
        const int bm_words = sampler.bitmask_words();
        const int bm_stride = sampler.bitmask_stride_words();
        std::vector<uint32_t> host_bm(static_cast<std::size_t>(k_rows) * bm_stride, 0u);
        DeviceArray<uint32_t> dev_bm(static_cast<std::size_t>(k_rows) * bm_stride);
        SimpleMaskConstraint constraint;
        constraint.allowed_tok = 77;
        const std::array<int32_t, k_rows> toks{1, 77, 77, 77};
        const nn::SlotSampler::SoloVerifyOut res =
            sampler.verify_solo(nn::SlotSampler::SoloVerifyArgs{
                .logits_dev = dev_logits.get(),
                .logits_stride_elems = k_padded_stride,
                .pos = 4,
                .rows = k_rows,
                .tokens = toks,
                .sampling = kernels::head::SamplingParams{.temperature = 0.0f},
                .rng = kernels::head::SamplerRng{1ULL, 0ULL},
                .constraint = &constraint,
                .bitmask = nn::BitmaskBuf{host_bm.data(), dev_bm.get(), bm_words, bm_stride},
                .stream = ctx.stream.get(),
            });
        SEPPIA_TEST_EQ(res.accepted, 3);
        SEPPIA_TEST_EQ(res.next_token, 77);
    }

    ctx.sync();
}

void test_inkling2_tree_commit_5_post_paths_issue_706() {
    VramScope vram;
    models::inkling2::register_family();

    test::TempDir tmp("verify_tree_commit_706");
    test::synthetic::BuildOptions bopts{};
    bopts.with_native_drafter = true;
    bopts.with_quantized_drafter = false;
    bopts.with_lora = false;
    bopts.with_vision = false;
    const test::synthetic::CheckpointPaths cp =
        test::synthetic::inkling2_synthetic().write_checkpoint(tmp.path(), bopts);
    SEPPIA_TEST_CHECK(cp.dflash2_drafter_path.has_value());

    const models::DetectedModel detected = models::detect_model(cp.model_path);
    const gpu::Facts facts = gpu::read(0);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = cp.model_path;
    rcfg.drafter_path = cp.dflash2_drafter_path;
    rcfg.model = detected.config;
    rcfg.facts = facts;
    rcfg.profile = mem::pick(facts, mem::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::int8;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = false;
    rcfg.use_pruned_unembed = true;
    rcfg.enable_spec = true;

    std::unique_ptr<models::Model> model = models::open_model(rcfg, {});
    SEPPIA_TEST_CHECK(model != nullptr);

    mem::PoolConfig pool_cfg{};
    pool_cfg.max_slots = 2;
    pool_cfg.kv = mem::make_pool_geometry(mem::PoolGeometryInput{
        .ctx_tokens = 256,
        .page_tokens = 16,
        .floor_tokens = 128,
        .steady_tokens = 128,
        .is_growing = true,
    });
    model->init_batch_pool(pool_cfg);

    spec::Settings ds{};
    ds.weights_path = cp.dflash2_drafter_path;
    const spec::SharedWeights sw = model->shared_weights();
    std::unique_ptr<spec::Drafter> raw_drafter =
        spec::make(spec::Kind::dflash2, ds, facts, false, cp.model_path, &sw, 256, model->stream());
    SEPPIA_TEST_CHECK(raw_drafter != nullptr);
    SEPPIA_TEST_CHECK(raw_drafter->caps().supports_tree);
    model->bind_drafter(raw_drafter.get());

    ForwardingDrafter drafter(*raw_drafter);

    const std::vector<int32_t> prompt =
        test::synthetic::make_prompt_tokens(cp, detected.config.vocab_size, 16, 0x7061ULL);

    auto start_prompt = [&](std::vector<int32_t>& pages_out) {
        model->reset_slot(0);
        drafter.reset(model->stream());
        pages_out = {0, 1};
        const models::PrefillOut pr = model->prefill(
            models::PrefillRequest{
                .tokens = prompt,
                .start_pos = 0,
                .record_taps = true,
                .slot_id = 0,
                .page_ids = pages_out,
                .total_seq_tokens = static_cast<int>(prompt.size()),
                .wants_logits = true,
            },
            &drafter);
        SEPPIA_TEST_CHECK(!pr.cancelled);
        SEPPIA_TEST_CHECK(pr.last_logits_dev != nullptr);
        return pr.last_logits_dev;
    };

    {
        std::vector<int32_t> pages;
        const float* first_logits = start_prompt(pages);
        auto constraint = std::make_shared<PostTreeConstraint>();
        constraint->trigger_after_accepts = 2;
        constraint->trigger_forced = false;
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = constraint;
        const spec::Stats st = model->run_spec_decode(
            models::SpecRequest{
                .first_logits_dev = first_logits,
                .start_pos = static_cast<int>(prompt.size()),
                .max_new_tokens = 12,
                .sampling = s,
                .drafter = &drafter,
                .prompt_ids = prompt,
            },
            {});
        SEPPIA_TEST_CHECK(st.generated_tokens >= 4);
        SEPPIA_TEST_CHECK(drafter.tree_proposals_seen >= 1);
        SEPPIA_TEST_CHECK(constraint->armed);
    }

    {
        std::vector<int32_t> pages;
        const float* first_logits = start_prompt(pages);
        auto constraint = std::make_shared<PostTreeConstraint>();
        constraint->trigger_after_accepts = 2;
        constraint->trigger_forced = true;
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = constraint;
        const spec::Stats st = model->run_spec_decode(
            models::SpecRequest{
                .first_logits_dev = first_logits,
                .start_pos = static_cast<int>(prompt.size()),
                .max_new_tokens = 16,
                .sampling = s,
                .drafter = &drafter,
                .prompt_ids = prompt,
            },
            {});
        SEPPIA_TEST_CHECK(st.generated_tokens >= 6);
        SEPPIA_TEST_CHECK(drafter.tree_proposals_seen >= 1);
        SEPPIA_TEST_CHECK(constraint->armed);
    }

    {
        std::vector<int32_t> pages;
        const float* first_logits = start_prompt(pages);
        struct GrowCopySink final : public spec::RoundSink {
            models::Model& m;
            int rounds = 0;
            bool grew = false;
            explicit GrowCopySink(models::Model& mod) : m(mod) {}
            bool before_round(int pos, int max_toks) override {
                ++rounds;
                if (rounds == 2) {
                    (void)m.grow_kv_pages(math::ceil_div(pos + max_toks + 64, 16));
                    m.copy_slot(nn::SlotRef{1, nn::SlotKind::active},
                                nn::SlotRef{0, nn::SlotKind::active});
                    grew = true;
                }
                return true;
            }
        } sink(*model);
        Sampling s{};
        s.temperature = 0.0f;
        const spec::Stats st = model->run_spec_decode(
            models::SpecRequest{
                .first_logits_dev = first_logits,
                .start_pos = static_cast<int>(prompt.size()),
                .max_new_tokens = 12,
                .sampling = s,
                .drafter = &drafter,
                .prompt_ids = prompt,
                .sink = &sink,
            },
            {});
        SEPPIA_TEST_CHECK(st.generated_tokens >= 4);
        SEPPIA_TEST_CHECK(drafter.tree_proposals_seen >= 1);
        SEPPIA_TEST_CHECK(sink.grew);
    }

    {
        std::vector<int32_t> pages;
        const float* first_logits = start_prompt(pages);
        struct BundleSink final : public spec::RoundSink {
            models::Model& m;
            std::vector<int32_t>& pages;
            int after_calls = 0;
            BundleSink(models::Model& mod, std::vector<int32_t>& p) : m(mod), pages(p) {}
            bool after_round(int, std::span<const int32_t>, int) override {
                ++after_calls;
                models::StateBundle bundle{};
                (void)m.describe_state_bundle(pages, nn::SlotRef{0, nn::SlotKind::active}, bundle,
                                              m.stream());
                cuda::sync_download(m.stream());
                return true;
            }
        } sink(*model, pages);
        Sampling s{};
        s.temperature = 0.0f;
        const spec::Stats st = model->run_spec_decode(
            models::SpecRequest{
                .first_logits_dev = first_logits,
                .start_pos = static_cast<int>(prompt.size()),
                .max_new_tokens = 12,
                .sampling = s,
                .drafter = &drafter,
                .prompt_ids = prompt,
                .sink = &sink,
            },
            {});
        SEPPIA_TEST_CHECK(st.generated_tokens >= 4);
        SEPPIA_TEST_CHECK(drafter.tree_proposals_seen >= 1);
        SEPPIA_TEST_CHECK(sink.after_calls >= 1);
    }

    {
        std::vector<int32_t> pages;
        const float* first_logits = start_prompt(pages);
        std::atomic<uint8_t> cancel_state{0};
        CancelToken cancel{&cancel_state};
        int callback_calls = 0;
        Sampling s{};
        s.temperature = 0.0f;
        auto on_toks = [&](std::span<const int32_t>) {
            ++callback_calls;
            if (callback_calls == 2) {
                CancelToken::request(cancel_state, CancelReason::client_disconnect);
            }
            return true;
        };
        const spec::Stats st = model->run_spec_decode(
            models::SpecRequest{
                .first_logits_dev = first_logits,
                .start_pos = static_cast<int>(prompt.size()),
                .max_new_tokens = 16,
                .sampling = s,
                .drafter = &drafter,
                .cancel = cancel,
                .prompt_ids = prompt,
            },
            on_toks);
        SEPPIA_TEST_EQ(st.finish, FinishReason::cancelled);
        SEPPIA_TEST_CHECK(drafter.tree_proposals_seen >= 1);
        const std::array<int32_t, 1> post_tok{5};
        SEPPIA_TEST_CHECK(model->step_logits(post_tok, static_cast<int>(prompt.size()) + st.generated_tokens) !=
                          nullptr);
        cuda::sync_download(model->stream());
    }

    {
        std::vector<int32_t> pages;
        const float* first_logits = start_prompt(pages);
        drafter.throw_on_advance_call = 1;
        Sampling s{};
        s.temperature = 0.0f;
        SEPPIA_TEST_THROWS(
            (void)model->run_spec_decode(
                models::SpecRequest{
                    .first_logits_dev = first_logits,
                    .start_pos = static_cast<int>(prompt.size()),
                    .max_new_tokens = 16,
                    .sampling = s,
                    .drafter = &drafter,
                    .prompt_ids = prompt,
                },
                {}),
            std::runtime_error);
        drafter.throw_on_advance_call = -1;
        SEPPIA_TEST_CHECK(drafter.tree_proposals_seen >= 1);
        const std::array<int32_t, 1> post_tok{5};
        SEPPIA_TEST_CHECK(model->step_logits(post_tok, static_cast<int>(prompt.size()) + 1) !=
                          nullptr);
        models::StateBundle bundle{};
        (void)model->describe_state_bundle(pages, nn::SlotRef{0, nn::SlotKind::active}, bundle,
                                           model->stream());
        cuda::sync_download(model->stream());
    }

    model->bind_drafter(nullptr);
    raw_drafter.reset();
    model.reset();
    vram.check_clean("verify_tree_commit_706");
}

void test_run_verify_prefill_forced_rollback_and_cascade_commit_only(GpuContext& ctx) {
    constexpr int k_vocab = 64;
    nn::SlotSampler sampler;
    sampler.init(k_vocab, 1, 16, ctx.stream.get(), 0.0f, 0, 0);
    std::vector<float> h_logits(k_vocab, -4.0f);
    h_logits[10] = 6.0f;
    DeviceArray<float> d_logits(h_logits);

    struct ReversibleForcedConstraint final : public TokenConstraint {
        std::vector<int32_t> pending;
        std::vector<std::vector<int32_t>> history;
        bool is_active() const noexcept override { return !pending.empty(); }
        std::span<const int32_t> pending_forced_tokens() const noexcept override { return pending; }
        bool fill_bitmask(uint32_t*, int) override { return false; }
        bool try_accept(int32_t tok) override {
            history.push_back(pending);
            if (!pending.empty() && pending.front() == tok) pending.erase(pending.begin());
            return true;
        }
        void accept(int32_t tok) override { (void)try_accept(tok); }
        int checkpoint() const override { return static_cast<int>(history.size()); }
        void rollback_to(int mark) override {
            if (mark >= 0 && mark < static_cast<int>(history.size())) {
                pending = history[static_cast<std::size_t>(mark)];
                history.resize(static_cast<std::size_t>(mark));
            }
        }
    };

    struct MockDrafter final : public spec::Drafter {
        bool support_cascade = false;
        bool support_tree = false;
        int commit_only_calls = 0;
        int cascade_calls = 0;
        int dummy_tree = 1;
        int dummy_evict = 2;
        spec::TreeNodeStats stats{};
        DeviceArray<spec::TreeNodeStats> stats_dev;

        explicit MockDrafter(Stream s) : stats_dev(1) {
            stats.actual_nodes = 8;
            stats.spine_len = 7;
            for (int i = 0; i < 8; ++i) {
                stats.node_true_prob[i] = (i == 0) ? 1.0f : (0.96f - 0.03f * static_cast<float>(i));
                stats.node_depth[i] = static_cast<int8_t>(std::min(i, 6));
                stats.spine_tokens[i] = 10 + i;
            }
            stats_dev.upload(std::vector<spec::TreeNodeStats>{stats});
            (void)s;
        }

        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.name = "mock";
            c.max_tokens = 7;
            c.max_verify_nodes = 16;
            c.has_taps = false;
            c.supports_tree = support_tree;
            c.supports_cascade = support_cascade;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal make_prop(const spec::DraftArgs& args) {
            if (args.commit_only) {
                ++commit_only_calls;
                return {};
            }
            spec::Proposal p{};
            p.max_tokens = 7;
            p.host_count = 7;
            if (support_tree) {
                p.tree_spec_dev = &dummy_tree;
                p.tree_spec_evict_dev = &dummy_evict;
                p.tree_stats_dev = stats_dev.get();
            }
            return p;
        }
        spec::Proposal propose(int32_t, int, const spec::DraftArgs& args, Stream) override {
            return make_prop(args);
        }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                               const spec::DraftArgs& args, Stream) override {
            return make_prop(args);
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        int cascade_draft_tokens(int32_t, int, int, const spec::DraftArgs&,
                                 std::span<int32_t> out_toks, std::span<float> out_confs,
                                 Stream) override {
            ++cascade_calls;
            const int n = std::min(4, static_cast<int>(out_toks.size()));
            for (int i = 0; i < n; ++i) {
                out_toks[static_cast<std::size_t>(i)] = 20 + i;
                out_confs[static_cast<std::size_t>(i)] = 0.95f;
            }
            return n;
        }
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    };

    struct MockVerify final : public spec::VerifyModel {
        bool fail_prefill_cancel = false;
        bool throw_prefill = false;
        bool saw_cascade = false;
        spec::VerifyCaps vcaps = spec::VerifyCaps::none;

        spec::VerifyCaps caps(const Sampling&, bool) const noexcept override { return vcaps; }
        bool prefill_forced(std::span<const int32_t>, int, bool, CancelToken, spec::Drafter*,
                            const float**) override {
            if (throw_prefill) throw std::runtime_error("injected_prefill_forced_throw");
            return !fail_prefill_cancel;
        }
        spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                            spec::Drafter*) override {
            if (req.path == spec::VerifyPath::cascade) saw_cascade = true;
            spec::VerifyStepOutcome out{};
            out.verified_rows = req.m;
            out.accepted = std::max(0, req.m - 1);
            out.next_token = 12;
            out.emitted_filled = true;
            for (int i = 0; i <= out.accepted; ++i) {
                out.emitted[static_cast<std::size_t>(i)] = 10 + (i % 8);
            }
            return out;
        }
        void commit_and_overlap(const spec::StateCommit&, FunctionRef<void()> overlap_fn) override {
            if (overlap_fn) overlap_fn();
        }
    };

    for (bool do_throw : {false, true}) {
        MockDrafter dr(ctx.stream.get());
        MockVerify vm;
        vm.fail_prefill_cancel = !do_throw;
        vm.throw_prefill = do_throw;
        auto constraint = std::make_shared<ReversibleForcedConstraint>();
        constraint->pending = {21, 22, 23};
        Sampling sp{};
        sp.temperature = 0.0f;
        sp.constraint = constraint;
        const spec::VerifyConfig cfg{
            .sampler = &sampler,
            .stream = ctx.stream.get(),
            .vocab_size = k_vocab,
            .max_ctx_tokens = 128,
            .logits_stride_elems = k_vocab,
            .max_decode_m = 8,
            .has_taps = false,
        };
        if (do_throw) {
            SEPPIA_TEST_THROWS(
                (void)spec::run_verify(vm, cfg, d_logits.get(), 4, 8, sp, {},
                                       spec::Sources{&dr, nullptr}, {}, {}, {}),
                std::runtime_error);
        } else {
            const spec::Stats st = spec::run_verify(vm, cfg, d_logits.get(), 4, 8, sp, {},
                                                    spec::Sources{&dr, nullptr}, {}, {}, {});
            SEPPIA_TEST_EQ(st.finish, FinishReason::cancelled);
        }
        SEPPIA_TEST_EQ(constraint->pending.size(), std::size_t{3});
        SEPPIA_TEST_EQ(constraint->pending[0], 21);
    }

    {
        MockDrafter dr(ctx.stream.get());
        dr.support_tree = true;
        dr.support_cascade = true;
        MockVerify vm;
        vm.vcaps = spec::VerifyCaps::tree_greedy | spec::VerifyCaps::cascade_two_pass;
        spec::Timing timing{};
        timing.configure(false, false);
        spec::DraftBudget budget{};
        budget.timing = &timing;
        budget.stops = spec::make_stop_config(spec::SpecMode::auto_pick, 16);
        const spec::VerifyConfig cfg{
            .sampler = &sampler,
            .budget = &budget,
            .stream = ctx.stream.get(),
            .vocab_size = k_vocab,
            .max_ctx_tokens = 256,
            .logits_stride_elems = k_vocab,
            .max_decode_m = 8,
            .max_wide_rows = 16,
            .max_tree_nodes = 8,
            .evict_tree_nodes = 5,
            .has_taps = false,
            .seal_wide_ready = true,
        };
        Sampling sp{};
        sp.temperature = 0.0f;
        const spec::Stats st = spec::run_verify(vm, cfg, d_logits.get(), 4, 40, sp, {},
                                                spec::Sources{&dr, nullptr}, {}, {}, {});
        SEPPIA_TEST_EQ(st.generated_tokens, 40);
        SEPPIA_TEST_CHECK(dr.cascade_calls >= 1);
        SEPPIA_TEST_CHECK(vm.saw_cascade);
    }

    {
        MockDrafter dr(ctx.stream.get());
        MockVerify vm;
        vm.vcaps = spec::VerifyCaps::none;
        spec::SuffixPool suffix;
        suffix.init(1);
        std::vector<int32_t> rep;
        for (int i = 0; i < 8; ++i) rep.push_back(10 + i);
        for (int i = 0; i < 8; ++i) rep.push_back(10 + i);
        suffix.observe_slot(0, 0, rep);
        const spec::VerifyConfig cfg{
            .sampler = &sampler,
            .stream = ctx.stream.get(),
            .vocab_size = k_vocab,
            .max_ctx_tokens = 128,
            .logits_stride_elems = k_vocab,
            .max_decode_m = 8,
            .has_taps = false,
        };
        Sampling sp{};
        sp.temperature = 0.0f;
        const spec::Stats st = spec::run_verify(vm, cfg, d_logits.get(), 16, 12, sp, {},
                                                spec::Sources{&dr, &suffix}, {}, {}, {});
        SEPPIA_TEST_EQ(st.generated_tokens, 12);
        SEPPIA_TEST_CHECK(dr.commit_only_calls >= 1);
    }
    ctx.sync();
}

void test_all_families_verify_caps_muse_glimmer_forced_and_raii_unwind() {
    models::inkling2::register_family();
    models::qwen4::register_family();
    models::qwen35::register_family();
    models::deepseek::register_family();
    models::nemochonk::register_family();
    models::muse_glimmer::register_family();

    const std::array<std::pair<models::ArchFamily, const test::synthetic::SyntheticFamily*>, 6>
        families{{
            {models::ArchFamily::inkling2, &test::synthetic::inkling2_synthetic()},
            {models::ArchFamily::qwen4, &test::synthetic::qwen4_synthetic()},
            {models::ArchFamily::qwen35, &test::synthetic::qwen35_synthetic()},
            {models::ArchFamily::deepseek, &test::synthetic::deepseek_synthetic()},
            {models::ArchFamily::nemochonk, &test::synthetic::nemochonk_synthetic()},
            {models::ArchFamily::muse_glimmer, &test::synthetic::muse_glimmer_synthetic()},
        }};
    const gpu::Facts facts = gpu::read(0);
    for (const auto& [fam_id, sf] : families) {
        SEPPIA_TEST_CHECK(sf != nullptr && sf->ready);
        const models::Family* fam = models::find_family(fam_id);
        SEPPIA_TEST_CHECK(fam != nullptr);
        const models::FamilyCaps& fcaps = fam->caps;
        if (fam_id == models::ArchFamily::muse_glimmer) {
            SEPPIA_TEST_CHECK(fcaps.max_verify_nodes >= 16);
        } else {
            SEPPIA_TEST_CHECK(fcaps.max_verify_nodes >= 8);
        }
    }

    auto run_unwind_and_forced_check = [&](const test::synthetic::SyntheticFamily& sf,
                                           bool check_forced) {
        VramScope vram;
        test::TempDir tmp(std::string("verify_family_") + std::string(sf.name));
        test::synthetic::BuildOptions bopts{};
        bopts.with_native_drafter = false;
        bopts.with_quantized_drafter = false;
        bopts.with_lora = false;
        bopts.with_vision = false;
        const test::synthetic::CheckpointPaths cp = sf.write_checkpoint(tmp.path(), bopts);
        const models::DetectedModel detected = models::detect_model(cp.model_path);

        models::RuntimeConfig rcfg{};
        rcfg.model_path = cp.model_path;
        rcfg.model = detected.config;
        rcfg.facts = facts;
        rcfg.profile = mem::pick(facts, mem::Preset::auto_pick);
        rcfg.profile.drafter = spec::Kind::suffix;
        rcfg.profile.precision.kv = kv::Format::bf16;
        rcfg.max_ctx_tokens = 128;
        rcfg.cap_ctx_tokens = 128;
        rcfg.use_cuda_graphs = false;
        rcfg.use_pruned_unembed = true;
        rcfg.enable_spec = true;

        std::unique_ptr<models::Model> model = models::open_model(rcfg, {});
        SEPPIA_TEST_CHECK(model != nullptr);
        mem::PoolConfig pool_cfg{};
        pool_cfg.max_slots = 1;
        pool_cfg.kv = mem::make_pool_geometry(mem::PoolGeometryInput{
            .ctx_tokens = 128,
            .page_tokens = 16,
            .floor_tokens = 128,
            .steady_tokens = 128,
            .is_growing = false,
        });
        model->init_batch_pool(pool_cfg);

        const std::vector<int32_t> prompt =
            test::synthetic::make_prompt_tokens(cp, detected.config.vocab_size, 16, 0x5511ULL);
        const std::vector<int32_t> pages{0, 1};
        const auto run_prefill = [&]() {
            model->reset_slot(0);
            return model->prefill(models::PrefillRequest{
                .tokens = prompt,
                .start_pos = 0,
                .record_taps = false,
                .slot_id = 0,
                .page_ids = pages,
                .total_seq_tokens = static_cast<int>(prompt.size()),
                .wants_logits = true,
            });
        };

        if (check_forced) {
            const models::PrefillOut pr = run_prefill();
            spec::SuffixPool suffix;
            suffix.init(1);
            suffix.observe_slot(0, 0, prompt);
            std::vector<int32_t> forced(prompt.begin(), prompt.begin() + 6);
            Sampling sp{};
            sp.temperature = 0.0f;
            sp.forced = forced;
            std::vector<int32_t> emitted;
            auto collect_toks = [&](std::span<const int32_t> toks) {
                emitted.insert(emitted.end(), toks.begin(), toks.end());
                return true;
            };
            const spec::Stats st = model->run_spec_decode(
                models::SpecRequest{
                    .first_logits_dev = pr.last_logits_dev,
                    .start_pos = static_cast<int>(prompt.size()),
                    .max_new_tokens = static_cast<int>(forced.size()),
                    .sampling = sp,
                    .suffix = &suffix,
                    .prompt_ids = prompt,
                },
                collect_toks);
            SEPPIA_TEST_EQ(st.generated_tokens, static_cast<int>(forced.size()));
            SEPPIA_TEST_CHECK(emitted == forced);
        }

        struct ThrowingDrafter final : public spec::Drafter {
            spec::Caps caps() const noexcept override {
                spec::Caps c{};
                c.kind = spec::Kind::dflash2;
                c.name = "throw";
                c.max_tokens = 3;
                c.max_verify_nodes = 4;
                return c;
            }
            spec::Proposal proposal_buffers() const noexcept override { return {}; }
            void reset(Stream) override {}
            void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
            spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream) override {
                return {};
            }
            spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                                   const spec::DraftArgs&, Stream) override {
                throw std::runtime_error("injected_raii_unwind");
            }
            void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                              Stream) override {}
            void save_checkpoint(Stream) override {}
            void restore_checkpoint(Stream) override {}
            spec::CheckpointSpans checkpoint_spans() override { return {}; }
            bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
        } tdr;

        const models::PrefillOut pr2 = run_prefill();
        Sampling sp2{};
        sp2.temperature = 0.0f;
        SEPPIA_TEST_THROWS(
            (void)model->run_spec_decode(
                models::SpecRequest{
                    .first_logits_dev = pr2.last_logits_dev,
                    .start_pos = static_cast<int>(prompt.size()),
                    .max_new_tokens = 8,
                    .sampling = sp2,
                    .drafter = &tdr,
                    .prompt_ids = prompt,
                },
                {}),
            std::runtime_error);
        const std::array<int32_t, 1> after_tok{5};
        SEPPIA_TEST_CHECK(model->step_logits(after_tok, static_cast<int>(prompt.size()) + 1) !=
                          nullptr);
        cuda::sync_download(model->stream());
        model.reset();
        const std::string fam_label(sf.name);
        vram.check_clean(fam_label.c_str());
    };

    run_unwind_and_forced_check(test::synthetic::muse_glimmer_synthetic(), true);
    run_unwind_and_forced_check(test::synthetic::deepseek_synthetic(), false);
    run_unwind_and_forced_check(test::synthetic::nemochonk_synthetic(), false);
}

void test_zero_accept_streak_and_mid_tree_stop_gpu(GpuContext& ctx) {
    constexpr int k_vocab = 64;
    nn::SlotSampler sampler;
    sampler.init(k_vocab, 1, 16, ctx.stream.get(), 0.0f, 0, 0);
    std::vector<float> h_logits(k_vocab, -4.0f);
    h_logits[10] = 6.0f;
    DeviceArray<float> d_logits(h_logits);

    struct LinearMockDrafter final : public spec::Drafter {
        int32_t dummy_tree = 1;
        bool emit_tree = false;
        DeviceArray<int32_t> dev_toks{std::vector<int32_t>{11, 12, 13, 14, 15}};
        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.name = "zero-acc-mock";
            c.max_tokens = 5;
            c.max_verify_nodes = 8;
            c.supports_tree = emit_tree;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal make_prop(const spec::DraftArgs& args) {
            spec::Proposal p{};
            p.tokens_dev = dev_toks.get();
            p.max_tokens = 5;
            p.host_count = 5;
            if (emit_tree && args.tree_cut.target_nodes >= 4) p.tree_spec_dev = &dummy_tree;
            return p;
        }
        spec::Proposal propose(int32_t, int, const spec::DraftArgs& args, Stream) override {
            return make_prop(args);
        }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                               const spec::DraftArgs& args, Stream) override {
            return make_prop(args);
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    };

    for (spec::SpecMode mode : {spec::SpecMode::loopy, spec::SpecMode::auto_pick}) {
        struct ZeroAcceptVerify final : public spec::VerifyModel {
            int round_idx = 0;
            std::vector<int> step_positions;
            std::vector<int> keep_rows;
            std::vector<int> rollback_rows;

            spec::VerifyCaps caps(const Sampling&, bool) const noexcept override {
                return spec::VerifyCaps::none;
            }
            spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                                spec::Drafter*) override {
                step_positions.push_back(req.pos);
                spec::VerifyStepOutcome out{};
                out.verified_rows = req.m;
                const bool zero_round = (round_idx < 6);
                ++round_idx;
                out.accepted = zero_round ? 0 : std::min(3, std::max(0, req.m - 1));
                for (int i = 0; i <= out.accepted; ++i) {
                    out.emitted[static_cast<std::size_t>(i)] = 20 + ((round_idx * 7 + i) % 30);
                }
                out.next_token = out.emitted[static_cast<std::size_t>(out.accepted)];
                out.emitted_filled = true;
                out.rng_counter_after = req.rng.counter;
                return out;
            }
            void commit_and_overlap(const spec::StateCommit& sc,
                                    FunctionRef<void()> overlap_fn) override {
                keep_rows.push_back(sc.keep_rows);
                rollback_rows.push_back(std::max(0, sc.verified_rows - sc.keep_rows));
                if (overlap_fn) overlap_fn();
            }
        } vm;

        LinearMockDrafter dr;
        spec::Timing timing{};
        timing.configure(false, false);
        spec::DraftBudget budget{};
        budget.timing = &timing;
        budget.reset_slot(mode, 16, 0.05f);
        int cur_pos = 16;
        int slot0_pos = 16;
        const spec::VerifyConfig cfg{
            .sampler = &sampler,
            .budget = &budget,
            .slot0_pos = &slot0_pos,
            .cur_pos = &cur_pos,
            .stream = ctx.stream.get(),
            .vocab_size = k_vocab,
            .max_ctx_tokens = 256,
            .logits_stride_elems = k_vocab,
            .max_decode_m = 6,
        };
        Sampling sp{};
        sp.temperature = 0.0f;
        std::vector<int32_t> emitted;
        auto on_toks = [&](std::span<const int32_t> toks) {
            emitted.insert(emitted.end(), toks.begin(), toks.end());
            return true;
        };
        const spec::Stats st = spec::run_verify(vm, cfg, d_logits.get(), 16, 15, sp, {},
                                                spec::Sources{&dr, nullptr}, on_toks, {});
        SEPPIA_TEST_EQ(st.generated_tokens, 15);
        SEPPIA_TEST_EQ(static_cast<int>(emitted.size()), 15);
        SEPPIA_TEST_CHECK(vm.step_positions.size() >= std::size_t{8});
        for (int r = 0; r < 6; ++r) {
            SEPPIA_TEST_EQ(vm.step_positions[static_cast<std::size_t>(r)], 16 + r);
            SEPPIA_TEST_EQ(vm.keep_rows[static_cast<std::size_t>(r)], 1);
            SEPPIA_TEST_CHECK(vm.rollback_rows[static_cast<std::size_t>(r)] >= 1);
        }
        SEPPIA_TEST_EQ(vm.step_positions[6], 22);
        SEPPIA_TEST_EQ(vm.keep_rows[6], 4);
        SEPPIA_TEST_EQ(vm.step_positions[7], 26);
        SEPPIA_TEST_EQ(cur_pos, 30);
        SEPPIA_TEST_EQ(slot0_pos, 30);
        SEPPIA_TEST_CHECK(budget.cooldown_rounds >= 0);
        SEPPIA_TEST_CHECK(std::isfinite(timing.verify_ms(1, 6, false)));
    }

    {
        constexpr int32_t k_stop_tok = 42;
        struct TrackingConstraint final : public TokenConstraint {
            std::vector<int32_t> accepted_seq;
            bool is_active() const noexcept override { return false; }
            bool fill_bitmask(uint32_t*, int) override { return false; }
            bool try_accept(int32_t tok) override {
                accepted_seq.push_back(tok);
                return true;
            }
            void accept(int32_t tok) override { accepted_seq.push_back(tok); }
            int checkpoint() const override { return static_cast<int>(accepted_seq.size()); }
            void rollback_to(int mark) override {
                accepted_seq.resize(static_cast<std::size_t>(std::max(0, mark)));
            }
        };

        struct MidStopVerify final : public spec::VerifyModel {
            spec::StateCommit last_commit{};
            int commit_calls = 0;

            spec::VerifyCaps caps(const Sampling&, bool) const noexcept override {
                return spec::VerifyCaps::tree_greedy;
            }
            spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                                spec::Drafter*) override {
                spec::VerifyStepOutcome out{};
                out.verified_rows = req.m;
                out.accepted = 4;
                out.emitted[0] = 21;
                out.emitted[1] = 22;
                out.emitted[2] = k_stop_tok;
                out.emitted[3] = 24;
                out.emitted[4] = 25;
                out.next_token = 25;
                out.emitted_filled = true;
                out.is_tree_actual = true;
                out.commit.count = 5;
                for (int i = 0; i < 5; ++i) out.commit.path[i] = static_cast<int16_t>(i);
                out.rng_counter_after = req.rng.counter;
                return out;
            }
            void commit_and_overlap(const spec::StateCommit& sc,
                                    FunctionRef<void()> overlap_fn) override {
                ++commit_calls;
                last_commit = sc;
                if (overlap_fn) overlap_fn();
            }
        } vm;

        LinearMockDrafter dr;
        dr.emit_tree = true;
        auto constraint = std::make_shared<TrackingConstraint>();
        int cur_pos = 12;
        int slot0_pos = 12;
        const spec::VerifyConfig cfg{
            .sampler = &sampler,
            .slot0_pos = &slot0_pos,
            .cur_pos = &cur_pos,
            .stream = ctx.stream.get(),
            .vocab_size = k_vocab,
            .max_ctx_tokens = 256,
            .logits_stride_elems = k_vocab,
            .max_decode_m = 8,
            .max_tree_nodes = 8,
        };
        Sampling sp{};
        sp.temperature = 0.0f;
        sp.constraint = constraint;
        const std::array<int32_t, 1> stops{k_stop_tok};
        std::vector<int32_t> emitted;
        auto on_toks = [&](std::span<const int32_t> toks) {
            emitted.insert(emitted.end(), toks.begin(), toks.end());
            return true;
        };
        const spec::Stats st = spec::run_verify(vm, cfg, d_logits.get(), 12, 20, sp, stops,
                                                spec::Sources{&dr, nullptr}, on_toks, {});
        SEPPIA_TEST_EQ(st.finish, FinishReason::stop);
        SEPPIA_TEST_EQ(st.generated_tokens, 4);
        SEPPIA_TEST_EQ(emitted.size(), std::size_t{4});
        SEPPIA_TEST_EQ(emitted[0], 10);
        SEPPIA_TEST_EQ(emitted[1], 21);
        SEPPIA_TEST_EQ(emitted[2], 22);
        SEPPIA_TEST_EQ(emitted[3], k_stop_tok);
        SEPPIA_TEST_EQ(vm.commit_calls, 1);
        SEPPIA_TEST_EQ(vm.last_commit.keep_rows, 3);
        SEPPIA_TEST_CHECK(vm.last_commit.is_terminal);
        SEPPIA_TEST_EQ(cur_pos, 15);
        SEPPIA_TEST_EQ(slot0_pos, 15);
        SEPPIA_TEST_EQ(constraint->accepted_seq.size(), std::size_t{4});
        SEPPIA_TEST_EQ(constraint->accepted_seq.back(), k_stop_tok);
    }
}

void test_non_bf16_kv_rollback_parity_seal4_and_fp8() {
    models::inkling2::register_family();

    test::TempDir tmp("verify_kv_rollback_non_bf16");
    test::synthetic::BuildOptions bopts{};
    bopts.with_native_drafter = false;
    bopts.with_quantized_drafter = false;
    bopts.with_lora = false;
    bopts.with_vision = false;
    const test::synthetic::CheckpointPaths cp =
        test::synthetic::inkling2_synthetic().write_checkpoint(tmp.path(), bopts);
    const models::DetectedModel detected = models::detect_model(cp.model_path);
    const gpu::Facts facts = gpu::read(0);
    const int vocab = detected.config.vocab_size;
    const std::vector<int32_t> prompt =
        test::synthetic::make_prompt_tokens(cp, vocab, 32, 0x9104ULL);

    for (kv::Format fmt : {kv::Format::seal4, kv::Format::fp8}) {
        VramScope vram;
        models::RuntimeConfig rcfg{};
        rcfg.model_path = cp.model_path;
        rcfg.model = detected.config;
        rcfg.facts = facts;
        rcfg.profile = mem::pick(facts, mem::Preset::auto_pick);
        rcfg.profile.precision.kv = fmt;
        rcfg.max_ctx_tokens = 256;
        rcfg.cap_ctx_tokens = 256;
        rcfg.use_cuda_graphs = false;
        rcfg.use_pruned_unembed = false;
        rcfg.enable_spec = true;

        std::unique_ptr<models::Model> model = models::open_model(rcfg, {});
        SEPPIA_TEST_CHECK(model != nullptr);
        mem::PoolConfig pool_cfg{};
        pool_cfg.max_slots = 1;
        pool_cfg.kv = mem::make_pool_geometry(mem::PoolGeometryInput{
            .ctx_tokens = 256,
            .page_tokens = 16,
            .floor_tokens = 128,
            .steady_tokens = 128,
            .is_growing = true,
        });
        pool_cfg.max_spec_verify_rows = 8;
        pool_cfg.neural_slots = 0;
        pool_cfg.suffix_slots = 1;
        pool_cfg.checkpoint_slots = 0;
        model->init_batch_pool(pool_cfg);

        const std::vector<int32_t> pages{0, 1, 2, 3, 4, 5, 6, 7};
        auto greedy_argmax = [&](const float* dev_logits) {
            std::vector<float> h(static_cast<std::size_t>(vocab));
            CUDA_CHECK(cudaMemcpyAsync(h.data(), dev_logits,
                                       static_cast<std::size_t>(vocab) * sizeof(float),
                                       cudaMemcpyDeviceToHost, model->stream()));
            cuda::sync_download(model->stream());
            int32_t best = 0;
            for (int i = 1; i < vocab; ++i) {
                if (h[static_cast<std::size_t>(i)] > h[static_cast<std::size_t>(best)]) best = i;
            }
            return std::pair<int32_t, std::vector<float>>{best, std::move(h)};
        };

        model->reset_slot(0);
        const models::PrefillOut ref_pr = model->prefill({
            .tokens = prompt,
            .start_pos = 0,
            .record_taps = false,
            .slot_id = 0,
            .page_ids = pages,
            .total_seq_tokens = static_cast<int>(prompt.size()),
            .wants_logits = true,
        });
        SEPPIA_TEST_CHECK(ref_pr.last_logits_dev != nullptr);

        constexpr int k_gen = 10;
        std::vector<int32_t> ref_tokens;
        ref_tokens.reserve(k_gen);
        const float* cur_logits = ref_pr.last_logits_dev;
        int cur_pos = static_cast<int>(prompt.size());
        for (int step = 0; step < k_gen; ++step) {
            auto [tok, _] = greedy_argmax(cur_logits);
            ref_tokens.push_back(tok);
            if (step + 1 < k_gen) {
                const std::array<int32_t, 1> t{tok};
                cur_logits = model->step_logits(t, cur_pos);
                ++cur_pos;
            }
        }
        const std::array<int32_t, 1> last_ref_tok{ref_tokens.back()};
        const auto [ref_after_tok, ref_after_logits] =
            greedy_argmax(model->step_logits(last_ref_tok, cur_pos));

        struct ScriptedRollbackDrafter final : public spec::Drafter {
            const std::vector<int32_t>& ref;
            int vocab_sz = 0;
            int round = 0;
            DeviceArray<int32_t> dev_toks{4};
            int saw_zero_round = 0;
            int saw_partial_round = 0;

            ScriptedRollbackDrafter(const std::vector<int32_t>& r, int v)
                : ref(r), vocab_sz(v) {}

            spec::Caps caps() const noexcept override {
                spec::Caps c{};
                c.kind = spec::Kind::dflash2;
                c.name = "scripted-rollback";
                c.max_tokens = 4;
                c.max_verify_nodes = 5;
                return c;
            }
            spec::Proposal proposal_buffers() const noexcept override { return {}; }
            void reset(Stream) override { round = 0; }
            void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
            spec::Proposal emit_for_pos(int gen_offset, Stream s) {
                std::vector<int32_t> d(4);
                if (round == 0) {
                    ++saw_zero_round;
                    for (int i = 0; i < 4; ++i) {
                        const int32_t truth =
                            (gen_offset + i < static_cast<int>(ref.size()))
                                ? ref[static_cast<std::size_t>(gen_offset + i)]
                                : 0;
                        d[static_cast<std::size_t>(i)] = (truth + 1 + i) % vocab_sz;
                    }
                } else if (round == 1) {
                    ++saw_partial_round;
                    for (int i = 0; i < 4; ++i) {
                        const int32_t truth =
                            (gen_offset + i < static_cast<int>(ref.size()))
                                ? ref[static_cast<std::size_t>(gen_offset + i)]
                                : 0;
                        d[static_cast<std::size_t>(i)] =
                            (i < 2) ? truth : ((truth + 3 + i) % vocab_sz);
                    }
                } else {
                    for (int i = 0; i < 4; ++i) {
                        d[static_cast<std::size_t>(i)] =
                            (gen_offset + i < static_cast<int>(ref.size()))
                                ? ref[static_cast<std::size_t>(gen_offset + i)]
                                : 0;
                    }
                }
                ++round;
                CUDA_CHECK(cudaMemcpyAsync(dev_toks.get(), d.data(), 4 * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
                spec::Proposal p{};
                p.tokens_dev = dev_toks.get();
                p.max_tokens = 4;
                p.host_count = 4;
                return p;
            }
            spec::Proposal propose(int32_t, int token_pos, const spec::DraftArgs&,
                                   Stream s) override {
                return emit_for_pos(token_pos - 32 + 1, s);
            }
            spec::Proposal advance(std::span<const int32_t> verified, const int32_t*,
                                   const uint16_t*, int first_verified_pos, const spec::DraftArgs&,
                                   Stream s) override {
                return emit_for_pos(first_verified_pos + static_cast<int>(verified.size()) - 32, s);
            }
            void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                              Stream) override {}
            void save_checkpoint(Stream) override {}
            void restore_checkpoint(Stream) override {}
            spec::CheckpointSpans checkpoint_spans() override { return {}; }
            bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
        };
        {
            ScriptedRollbackDrafter dr(ref_tokens, vocab);

            model->reset_slot(0);
            const models::PrefillOut spec_pr = model->prefill({
                .tokens = prompt,
                .start_pos = 0,
                .record_taps = false,
                .slot_id = 0,
                .page_ids = pages,
                .total_seq_tokens = static_cast<int>(prompt.size()),
                .wants_logits = true,
            });
            Sampling sp{};
            sp.temperature = 0.0f;
            std::vector<int32_t> spec_tokens;
            auto collect = [&](std::span<const int32_t> toks) {
                spec_tokens.insert(spec_tokens.end(), toks.begin(), toks.end());
                return true;
            };
            const spec::Stats st = model->run_spec_decode(
                models::SpecRequest{
                    .first_logits_dev = spec_pr.last_logits_dev,
                    .start_pos = static_cast<int>(prompt.size()),
                    .max_new_tokens = k_gen,
                    .sampling = sp,
                    .drafter = &dr,
                    .prompt_ids = prompt,
                },
                collect);
            SEPPIA_TEST_EQ(st.generated_tokens, k_gen);
            SEPPIA_TEST_CHECK(dr.saw_zero_round == 1 && dr.saw_partial_round == 1);
            SEPPIA_TEST_CHECK(st.accepted_tokens >= 2);
            SEPPIA_TEST_CHECK(spec_tokens == ref_tokens);

            const std::array<int32_t, 1> last_spec_tok{spec_tokens.back()};
            const auto [spec_after_tok, spec_after_logits] =
                greedy_argmax(model->step_logits(last_spec_tok,
                                                 static_cast<int>(prompt.size()) + k_gen - 1));
            SEPPIA_TEST_EQ(spec_after_tok, ref_after_tok);
            float max_diff = 0.0f;
            for (int i = 0; i < vocab; ++i) {
                max_diff = std::max(
                    max_diff, std::fabs(spec_after_logits[static_cast<std::size_t>(i)] -
                                        ref_after_logits[static_cast<std::size_t>(i)]));
            }
            const float tol = (fmt == kv::Format::fp8) ? 0.10f : 1e-3f;
            SEPPIA_TEST_CHECK(max_diff <= tol);
            model.reset();
        }
        const std::string tag = "kv_rollback_" + std::string(kv::name_of(fmt));
        vram.check_clean(tag.c_str());
    }
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return 77;
    }
    return seppia::test::run("verify_tree_commit_order", [] {
        GpuContext ctx;
        test_slot_sampler_verify_solo_errors_and_gumbel(ctx);
        test_run_verify_prefill_forced_rollback_and_cascade_commit_only(ctx);
        test_zero_accept_streak_and_mid_tree_stop_gpu(ctx);
        test_inkling2_tree_commit_5_post_paths_issue_706();
        test_non_bf16_kv_rollback_parity_seal4_and_fp8();
        test_all_families_verify_caps_muse_glimmer_forced_and_raii_unwind();
    });
}
