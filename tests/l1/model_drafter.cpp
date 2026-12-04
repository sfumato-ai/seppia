#include "l1_common.h"

#include "engine/cuda/validate.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

constexpr double k_tie_margin_logits = 0.25;

void verify_greedy_parity(const Options& plain_opt, std::span<const int32_t> prompt,
                          const std::vector<int32_t>& spec_tokens,
                          const std::vector<int32_t>& plain_tokens,
                          std::unique_ptr<validate::LogitsSession>& session) {
    SEPPIA_TEST_EQ(spec_tokens.size(), plain_tokens.size());
    if (spec_tokens == plain_tokens) return;

    if (!session) session = std::make_unique<validate::LogitsSession>(plain_opt);
    std::vector<float> logits = session->prefill_logits(prompt);
    int non_argmax = 0;
    double max_gap = 0.0;
    for (std::size_t k = 0; k < spec_tokens.size(); ++k) {
        if (k > 0) {
            logits = session->decode_logits(spec_tokens[k - 1], static_cast<int>(prompt.size() + k - 1));
        }
        const auto best_it = std::max_element(logits.begin(), logits.end());
        const int32_t best = static_cast<int32_t>(best_it - logits.begin());
        if (best == spec_tokens[k]) continue;
        const double gap = static_cast<double>(*best_it) -
                           static_cast<double>(logits[static_cast<std::size_t>(spec_tokens[k])]);
        ++non_argmax;
        max_gap = std::max(max_gap, gap);
        SEPPIA_TEST_CHECK(gap <= k_tie_margin_logits);
    }
    SEPPIA_TEST_CHECK(non_argmax <= 1);
    std::printf("  note: %d near-tie step(s), max_gap=%.4f <= %.2f logits\n",
                non_argmax, max_gap, k_tie_margin_logits);
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    std::unique_ptr<Engine> spec_engine;
    try {
        Options opt = make_base_options(*model_path, 4096, true, false);
        opt.overrides.drafter = draft::Kind::dspark;
        spec_engine = open_engine(opt);
    } catch (const std::exception& e) {
        std::printf("SKIP: DSpark drafter unavailable (%s)\n", e.what());
        return seppia::test::k_skip_code;
    }
    if (spec_engine->live_stats().drafter != draft::Kind::dspark) {
        std::printf("SKIP: model opened without DSpark drafter\n");
        return seppia::test::k_skip_code;
    }

    return seppia::test::run("model_drafter", [&] {
        const std::vector<int32_t> prompt = make_random_ids(501, 128);
        const std::vector<int32_t> suffix = make_random_ids(502, 24);
        const Sampling greedy = greedy_sampling();

        const GenOut spec1 = run_generate(*spec_engine, prompt, 32, greedy);
        SEPPIA_TEST_EQ(spec1.tokens.size(), std::size_t{32});
        SEPPIA_TEST_EQ(spec1.stats.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(spec1.stats.spec_rounds > 0);
        SEPPIA_TEST_CHECK(spec1.stats.spec_accepted_tokens > 0);
        const double accept_rate = static_cast<double>(spec1.stats.spec_accepted_tokens) /
                                   static_cast<double>(spec1.stats.spec_rounds);
        SEPPIA_TEST_CHECK(accept_rate >= 0.3);

        std::vector<int32_t> follow = prompt;
        follow.insert(follow.end(), spec1.tokens.begin(), spec1.tokens.end());
        follow.insert(follow.end(), suffix.begin(), suffix.end());
        const GenOut spec2 = run_generate(*spec_engine, follow, 16, greedy);
        SEPPIA_TEST_EQ(spec2.tokens.size(), std::size_t{16});
        SEPPIA_TEST_EQ(spec2.stats.reuse, ReuseMode::extend);
        SEPPIA_TEST_CHECK(spec2.stats.reused_tokens >= static_cast<int>(prompt.size()));
        spec_engine.reset();

        Options plain_opt = make_base_options(*model_path, 4096, true, false);
        plain_opt.overrides.drafter = draft::Kind::none;
        GenOut plain1, plain2;
        {
            auto plain_engine = open_engine(plain_opt);
            plain1 = run_generate(*plain_engine, prompt, 32, greedy);
            plain2 = run_generate(*plain_engine, follow, 16, greedy);
        }

        std::unique_ptr<validate::LogitsSession> logits_session;
        verify_greedy_parity(plain_opt, prompt, spec1.tokens, plain1.tokens, logits_session);
        verify_greedy_parity(plain_opt, follow, spec2.tokens, plain2.tokens, logits_session);
        std::printf(
            "PASS model_drafter: DSpark == plain greedy (%d rounds, %d accepted, %.2f/rnd, next-turn reuse=%s)\n",
            spec1.stats.spec_rounds, spec1.stats.spec_accepted_tokens, accept_rate,
            std::string(name_of(spec2.stats.reuse)).c_str());
    });
}
