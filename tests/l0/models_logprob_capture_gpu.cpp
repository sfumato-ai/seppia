#include "l0_common.h"

#include "core/perf.h"
#include "models/common/logprob_capture.h"
#include "models/common/sampler.h"
#include "models/common/vision.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_capture_drain_k_positive(DeviceArray<float>& dev0, DeviceArray<float>& dev1,
                                   GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 2, 2, 0, nullptr));
    SEPPIA_TEST_CHECK(cap.active());

    const std::vector<float> row0 = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> row1 = {10.0f, -1.0f, 3.5f, 0.25f};
    dev0.upload(row0);
    cap.capture(dev0.get(), ctx.stream.get());
    dev1.upload(row1);
    cap.capture(dev1.get(), ctx.stream.get());

    std::vector<TokenLogprob> seen;
    const std::vector<int32_t> toks = {0, 2};
    cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
        seen.assign(rows.begin(), rows.end());
    });
    SEPPIA_TEST_EQ(seen.size(), std::size_t{2});
    SEPPIA_TEST_EQ(seen[0].token_id, 0);
    SEPPIA_TEST_EQ(seen[0].top.size(), std::size_t{2});
    SEPPIA_TEST_EQ(seen[0].top[0].token_id, 3);
    SEPPIA_TEST_CHECK(seen[0].logprob < seen[0].top[0].logprob);
    SEPPIA_TEST_EQ(seen[1].token_id, 2);
    SEPPIA_TEST_EQ(seen[1].top[0].token_id, 0);

    seen.clear();
    cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
        seen.assign(rows.begin(), rows.end());
    });
    SEPPIA_TEST_EQ(seen.size(), std::size_t{0});
}

void test_capture_drain_k_zero(DeviceArray<float>& dev, GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 0, 2, 0, nullptr));
    SEPPIA_TEST_CHECK(cap.active());
    dev.upload(std::vector<float>{0.5f, 1.5f, 2.5f, -0.5f});
    cap.capture(dev.get(), ctx.stream.get());
    std::vector<TokenLogprob> seen;
    const std::vector<int32_t> toks = {2};
    cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
        seen.assign(rows.begin(), rows.end());
    });
    SEPPIA_TEST_EQ(seen.size(), std::size_t{1});
    SEPPIA_TEST_EQ(seen[0].token_id, 2);
    SEPPIA_TEST_EQ(seen[0].top.size(), std::size_t{0});
    double m = 2.5;
    double sum = 0.0;
    for (float v : {0.5f, 1.5f, 2.5f, -0.5f}) {
        sum += std::exp(static_cast<double>(v) - m);
    }
    SEPPIA_TEST_NEAR(seen[0].logprob, 2.5 - (m + std::log(sum)), 1e-5);
}

void test_ring_wraparound(DeviceArray<float>& dev0, DeviceArray<float>& dev1, GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 1, 2, 0, nullptr));
    for (int round = 0; round < 3; ++round) {
        for (int slot = 0; slot < 2; ++slot) {
            DeviceArray<float>& dev = slot == 0 ? dev0 : dev1;
            const float base = static_cast<float>(round * 2 + slot);
            dev.upload(std::vector<float>{base, base + 1.0f, base + 2.0f, base + 3.0f});
            cap.capture(dev.get(), ctx.stream.get());
        }
        std::vector<TokenLogprob> seen;
        const std::vector<int32_t> toks = {1, 0};
        cap.drain(toks, [&](std::span<const TokenLogprob> rows) {
            seen.assign(rows.begin(), rows.end());
        });
        SEPPIA_TEST_EQ(seen.size(), std::size_t{2});
        SEPPIA_TEST_EQ(seen[0].token_id, 1);
        SEPPIA_TEST_EQ(seen[1].token_id, 0);
    }
}

void test_overflow_guard(DeviceArray<float>& dev, GpuContext& ctx) {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(cap.init(4, 1, 2, 0, nullptr));
    dev.upload(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    cap.capture(dev.get(), ctx.stream.get());
    cap.capture(dev.get(), ctx.stream.get());
    bool threw = false;
    try {
        cap.capture(dev.get(), ctx.stream.get());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

void test_inactive_is_inert() {
    models::LogprobCapture cap;
    SEPPIA_TEST_CHECK(!cap.active());
    bool emitted = false;
    cap.drain(std::span<const int32_t>(), [&](std::span<const TokenLogprob>) {
        emitted = true;
    });
    SEPPIA_TEST_CHECK(!emitted);
    cap.capture(nullptr, nullptr);
}

void test_r6b_sampler_zero_init_concurrent_bias_and_pinned_logprobs(GpuContext& ctx) {
    constexpr int k_vocab = 256;
    constexpr int k_slots = 4;
    constexpr int k_rows = 8;

    {
        cuda::DeviceBuffer poison(std::size_t{2} << 20);
        CUDA_CHECK(cudaMemsetAsync(poison.data(), 0xA5, poison.bytes(), ctx.stream.get()));
        ctx.sync();
    }

    models::Sampler sampler;
    sampler.init(k_vocab, k_slots, k_rows, ctx.stream.get());

    std::vector<float> logits(static_cast<std::size_t>(k_rows) * k_vocab, 0.0f);
    for (int r = 0; r < k_rows; ++r) {
        logits[static_cast<std::size_t>(r) * k_vocab + 2] = 5.0f;
    }
    DeviceArray<float> d_logits(logits);

    auto run_two_slot_step = [&](bool s0_has_mod, bool s1_has_mod) -> std::array<int32_t, 2> {
        d_logits.upload(logits);
        models::BatchRequest req{};
        req.bucket_slots = 2;
        req.active_slots = 2;
        req.total_rows = 2;
        req.verify_bucket_rows = 2;
        std::array<models::SlotInput, 2> slots{};
        slots[0].slot_id = 0;
        slots[0].offset_rows = 0;
        slots[1].slot_id = 1;
        slots[1].offset_rows = 1;
        std::array<models::SlotSampling, 2> samps{};
        samps[0].params.temperature = 0.0f;
        samps[0].has_modifiers = s0_has_mod;
        samps[1].params.temperature = 0.0f;
        samps[1].has_modifiers = s1_has_mod;
        req.slots = slots;
        req.sampling = samps;

        const models::SamplerGraphKey sk = sampler.select_graph_key(req, false, false);
        sampler.stage_request(req, ctx.stream.get());
        sampler.emit_apply_and_sample(d_logits.get(), k_vocab, req, ctx.stream.get(),
                                      sk.has_modifiers);
        const models::BatchResult res = sampler.download_and_commit(req, ctx.stream.get());
        SEPPIA_TEST_EQ(res.sampled_tokens.size(), std::size_t{2});
        return {res.sampled_tokens[0], res.sampled_tokens[1]};
    };

    {
        const auto toks = run_two_slot_step(true, true);
        SEPPIA_TEST_EQ(toks[0], 2);
        SEPPIA_TEST_EQ(toks[1], 2);
    }

    {
        Sampling s0{};
        s0.logit_bias = {{5, 20.0f}};
        Sampling s1{};
        s1.logit_bias = {{11, 20.0f}};
        sampler.set_slot_modifiers(0, s0, {}, ctx.stream.get());
        sampler.set_slot_modifiers(1, s1, {}, ctx.stream.get());
        const auto toks = run_two_slot_step(true, true);
        SEPPIA_TEST_EQ(toks[0], 5);
        SEPPIA_TEST_EQ(toks[1], 11);
    }

    {
        Sampling cleared{};
        sampler.set_slot_modifiers(1, cleared, {}, ctx.stream.get());
        const auto toks = run_two_slot_step(true, false);
        SEPPIA_TEST_EQ(toks[0], 5);
        SEPPIA_TEST_EQ(toks[1], 2);
    }

    {
        d_logits.upload(logits);
        perf::state().reset();
        models::SlotSampling ss{};
        ss.params.temperature = 0.0f;
        ss.want_logprobs = true;
        ss.logprobs_top_k = 4;
        const models::SlotSampleResult r =
            sampler.sample_single_logits(1, d_logits.get(), k_vocab, ss, nullptr, 0,
                                         ctx.stream.get());
        SEPPIA_TEST_EQ(r.token_id, 2);
        SEPPIA_TEST_CHECK(r.logprob.has_value());
        SEPPIA_TEST_EQ(r.logprob->top.size(), std::size_t{4});
        for (const auto& [tag, count] : perf::state().snapshot_notes()) {
            SEPPIA_TEST_CHECK(tag.find("pageable") == std::string::npos || count == 0);
        }
    }

    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "seppia_r6b_mmproj_l0";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
        const fs::path model_gguf = dir / "model.gguf";
        {
            std::ofstream f(model_gguf, std::ios::binary);
            f << "GGUF";
        }
        const auto is_mmproj_file = [](const fs::path& p) {
            return p.filename().string().find("mmproj") != std::string::npos;
        };
        SEPPIA_TEST_CHECK(
            !models::vision_host::find_mmproj_weights(model_gguf, is_mmproj_file).has_value());
        const fs::path mmproj_gguf = dir / "mmproj-model-f16.gguf";
        {
            std::ofstream f(mmproj_gguf, std::ios::binary);
            f << "GGUF";
        }
        const auto found = models::vision_host::find_mmproj_weights(model_gguf, is_mmproj_file);
        SEPPIA_TEST_CHECK(found.has_value());
        SEPPIA_TEST_EQ(found->filename().string(), std::string("mmproj-model-f16.gguf"));
        fs::remove_all(dir, ec);
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("models_logprob_capture_gpu", [] {
        GpuContext ctx;
        DeviceArray<float> dev0(4);
        DeviceArray<float> dev1(4);
        test_inactive_is_inert();
        test_capture_drain_k_positive(dev0, dev1, ctx);
        test_capture_drain_k_zero(dev0, ctx);
        test_ring_wraparound(dev0, dev1, ctx);
        test_overflow_guard(dev0, ctx);
        test_r6b_sampler_zero_init_concurrent_bias_and_pinned_logprobs(ctx);
    });
}
