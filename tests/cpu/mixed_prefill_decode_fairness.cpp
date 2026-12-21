#include "engine/loop.h"
#include "engine/plan.h"
#include "models/common/model.h"
#include "qwen4_chat_fixture.h"
#include "serve/http.h"
#include "serve/router.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

struct AuditReport {
    int checks = 0;
    int failures = 0;
    std::map<std::string, int> bucket_fails;
    std::vector<std::string> samples;

    void check(const char* bucket, bool cond, const std::string& detail = {}) {
        ++checks;
        if (!cond) {
            ++failures;
            ++bucket_fails[bucket];
            if (samples.size() < 24) {
                samples.push_back(std::string("[FAIRNESS RED] ") + bucket +
                                  (detail.empty() ? "" : (": " + detail)));
            }
        }
    }

    void print() const {
        for (const std::string& s : samples) std::fprintf(stderr, "%s\n", s.c_str());
        for (const auto& [k, v] : bucket_fails) {
            std::fprintf(stderr, "[FAIRNESS BUCKET RED] %s = %d\n", k.c_str(), v);
        }
        std::fprintf(stderr, "[FAIRNESS SUMMARY] checks=%d failures=%d\n", checks, failures);
    }
};

void test_plan_chunk_tokens_itl_and_decode_sweep(AuditReport& rep) {
    constexpr std::array<int, 5> k_itls = {0, 25, 50, 100, 250};
    constexpr std::array<int, 4> k_chunks = {256, 512, 2048, 4096};
    constexpr std::array<int, 4> k_decodes = {1, 2, 4, 8};
    constexpr std::array<double, 5> k_speeds = {0.0, 500.0, 2000.0, 8000.0, 32000.0};

    for (int base_chunk : k_chunks) {
        for (double tok_s : k_speeds) {
            for (int dec : k_decodes) {
                plan::ChunkInput in_default{};
                in_default.start_pos = 0;
                in_default.prompt_tokens = 262144;
                in_default.prefill_chunk_tokens = base_chunk;
                in_default.active_decode_slots = dec;
                in_default.itl_target_ms = 0;
                in_default.measured_prefill_tok_s = tok_s;
                const int c_def = plan::chunk_tokens(in_default);
                rep.check("default_itl0_positive_bounded", c_def >= 1 && c_def <= base_chunk);
                if (base_chunk >= 2048 && (tok_s == 0.0 || tok_s <= 8000.0)) {
                    rep.check("default_itl0_protects_mixed_decode", c_def < base_chunk,
                              "base=" + std::to_string(base_chunk) + " tok_s=" +
                                  std::to_string(static_cast<int>(tok_s)) + " dec=" +
                                  std::to_string(dec) + " got=" + std::to_string(c_def));
                }

                int prev_explicit = 0;
                for (int itl : k_itls) {
                    if (itl == 0) continue;
                    plan::ChunkInput in = in_default;
                    in.itl_target_ms = itl;
                    const int c = plan::chunk_tokens(in);
                    rep.check("explicit_itl_bounded", c >= 1 && c <= base_chunk);
                    if (prev_explicit > 0) {
                        rep.check("explicit_itl_monotonic", c >= prev_explicit,
                                  "itl=" + std::to_string(itl) + " cur=" + std::to_string(c) +
                                      " prev=" + std::to_string(prev_explicit));
                    }
                    prev_explicit = c;
                }
            }

            for (int itl : k_itls) {
                std::array<int, 4> by_dec{};
                for (std::size_t i = 0; i < k_decodes.size(); ++i) {
                    plan::ChunkInput in{};
                    in.start_pos = 0;
                    in.prompt_tokens = 262144;
                    in.prefill_chunk_tokens = base_chunk;
                    in.active_decode_slots = k_decodes[i];
                    in.itl_target_ms = itl;
                    in.measured_prefill_tok_s = tok_s;
                    by_dec[i] = plan::chunk_tokens(in);
                }
                rep.check("no_cliff_at_ge4_decodes", by_dec[2] <= by_dec[0] && by_dec[3] <= by_dec[2],
                          "itl=" + std::to_string(itl) + " d1=" + std::to_string(by_dec[0]) +
                              " d4=" + std::to_string(by_dec[2]) + " d8=" +
                              std::to_string(by_dec[3]));
            }
        }
    }
}

class FairnessMockRuntime final : public models::ModelRuntime {
  public:
    FairnessMockRuntime(int max_slots, int max_pages, bool spec_burst_mode,
                        std::atomic<int64_t>& clock_us, std::atomic<int>& active_decodes)
        : spec_burst_mode_(spec_burst_mode),
          clock_us_(clock_us),
          active_decodes_(active_decodes) {
        cfg_ = ModelConfig::qwen4_35b_a3b();
        cfg_.vocab_size = 2048;
        spec_.max_slots = max_slots;
        spec_.recommended_max_slots = max_slots;
        spec_.page_tokens = 16;
        spec_.kv_page_bytes = 64;
        spec_.max_kv_pages = max_pages;
        spec_.mapped_kv_pages = max_pages;
        spec_.checkpoint_slots = 0;
        spec_.branch_mode = models::BranchMode::any_page;
        spec_.max_spec_verify_rows = spec_burst_mode ? 32 : 0;
        slot_pos_.assign(static_cast<std::size_t>(max_slots), 0);
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x437FA120ULL; }
    std::string_view family_name() const noexcept override { return "fairness_mock"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return spec_.max_kv_pages * spec_.page_tokens; }
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    models::BatchSpec batch_spec() const noexcept override { return spec_; }
    void init_batch_pool(const models::PoolConfig& cfg) override {
        std::lock_guard lk(mu_);
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        slot_pos_.assign(static_cast<std::size_t>(cfg.max_slots), 0);
    }
    void set_slot_pages(int32_t, std::span<const int32_t>) override {}
    void copy_kv_pages(std::span<const int32_t>, std::span<const int32_t>) override {}
    void reset_state() override {}
    std::size_t pack_pages(std::span<const int32_t> p, std::optional<models::SlotRef>, void*,
                           std::size_t, std::size_t, Stream) override {
        return p.size() * 64;
    }
    void unpack_pages(std::span<const int32_t>, std::optional<models::SlotRef>, const void*,
                      std::size_t, std::size_t, Stream) override {}

    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        std::lock_guard lk(mu_);
        const int n = static_cast<int>(req.tokens.size());
        slot_pos_[static_cast<std::size_t>(req.slot_id)] = req.start_pos + n;
        clock_us_.fetch_add(static_cast<int64_t>(std::max(1, n)) * 250, std::memory_order_acq_rel);
        prefill_chunks_executed_ += 1;
        if (active_decodes_.load(std::memory_order_acquire) > 0) {
            prefill_tokens_since_decode_ += n;
            ++prefill_chunks_since_decode_;
            ++overlap_prefill_chunks_;
            max_prefill_tokens_between_decodes_ =
                std::max(max_prefill_tokens_between_decodes_, prefill_tokens_since_decode_);
            max_prefill_chunks_between_decodes_ =
                std::max(max_prefill_chunks_between_decodes_, prefill_chunks_since_decode_);
        }
        return models::PrefillResult{
            .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
            .processed_tokens = n,
            .cancelled = false,
        };
    }

    std::vector<models::PrefillResult> prefill_batch(std::span<const models::PrefillRequest> reqs,
                                                     draft::Drafter* d) override {
        std::vector<models::PrefillResult> out;
        out.reserve(reqs.size());
        for (const auto& r : reqs) out.push_back(prefill(r, d));
        return out;
    }

    models::SlotSampleResult sample_slot_logits(int32_t slot_id, const models::SlotSampling&,
                                                const uint32_t*, int) override {
        std::lock_guard lk(mu_);
        return models::SlotSampleResult{
            20 + (slot_pos_[static_cast<std::size_t>(slot_id)] % 500),
            models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        std::lock_guard lk(mu_);
        const int rows_per_slot = spec_burst_mode_ ? 2 : 1;
        sampled_out_.assign(static_cast<std::size_t>(std::max(req.total_rows, req.active_slots)), 1);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 1);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            const int take = std::min(rows_per_slot, 1 + si.draft_tokens);
            slot_pos_[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + take;
            accepted_out_[static_cast<std::size_t>(b)] = take;
            for (int r = 0; r < take; ++r) {
                const std::size_t idx = static_cast<std::size_t>(si.offset_rows + r);
                if (idx < sampled_out_.size()) {
                    sampled_out_[idx] = 20 + ((si.seq_tokens + r + 1) % 500);
                }
            }
        }
        clock_us_.fetch_add(15000, std::memory_order_acq_rel);
        ++decode_steps_executed_;
        prefill_tokens_since_decode_ = 0;
        prefill_chunks_since_decode_ = 0;
        return models::BatchResult{
            .sampled_tokens = sampled_out_,
            .slot_accepted_tokens = accepted_out_,
            .slot_errors = errors_out_,
        };
    }

    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logit_; }
    const float* run_step_eager(int) override { return &dummy_logit_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return &dummy_logit_; }
    models::SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                                      std::span<const int32_t>, draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>&,
                                      CancelToken, std::span<const int32_t>,
                                      const models::SpecRoundHook*) override {
        return {};
    }
    void copy_logits_to_host(const float*, std::span<float> out) const override {
        std::fill(out.begin(), out.end(), 0.0f);
    }

    int max_prefill_tokens_between_decodes() const {
        std::lock_guard lk(mu_);
        return max_prefill_tokens_between_decodes_;
    }
    int max_prefill_chunks_between_decodes() const {
        std::lock_guard lk(mu_);
        return max_prefill_chunks_between_decodes_;
    }
    int decode_steps_executed() const {
        std::lock_guard lk(mu_);
        return decode_steps_executed_;
    }
    int prefill_chunks_executed() const {
        std::lock_guard lk(mu_);
        return prefill_chunks_executed_;
    }
    int overlap_prefill_chunks() const {
        std::lock_guard lk(mu_);
        return overlap_prefill_chunks_;
    }

  private:
    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    models::BatchSpec spec_{};
    std::array<int, 1> widths_{1};
    bool spec_burst_mode_ = false;
    std::atomic<int64_t>& clock_us_;
    std::atomic<int>& active_decodes_;
    mutable std::mutex mu_;
    std::vector<int> slot_pos_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<models::SlotError> errors_out_;
    int prefill_chunks_executed_ = 0;
    int overlap_prefill_chunks_ = 0;
    int decode_steps_executed_ = 0;
    int prefill_tokens_since_decode_ = 0;
    int prefill_chunks_since_decode_ = 0;
    int max_prefill_tokens_between_decodes_ = 0;
    int max_prefill_chunks_between_decodes_ = 0;
    float dummy_logit_ = 1.0f;
};

void run_mixed_race_cell(AuditReport& rep, int itl_target_ms, int prefill_chunk_tokens,
                         int num_long_prefills, int long_prompt_tokens, int num_decodes,
                         bool spec_mode) {
    const int total_slots = num_long_prefills + num_decodes;
    const int needed_pages =
        (num_long_prefills * (long_prompt_tokens + 64) + num_decodes * 512) / 16 + 256;
    std::atomic<int64_t> clock_us{1'000'000};
    std::atomic<int> active_decodes{0};
    const engine::ClockFn fake_clock = [&clock_us] {
        return std::chrono::steady_clock::time_point(
            std::chrono::microseconds(clock_us.load(std::memory_order_acquire)));
    };
    FairnessMockRuntime rt(std::max(total_slots, 4), std::max(needed_pages, 2048), spec_mode,
                           clock_us, active_decodes);

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = prefill_chunk_tokens;
    lcfg.itl_target_ms = itl_target_ms;
    lcfg.idle_vmm_reclaim_ms = 0;
    lcfg.use_multi_slot_spec = spec_mode;
    engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, fake_clock);

    constexpr int k_decode_tokens = 128;
    std::barrier start_gate(total_slots);
    std::atomic<int> completed{0};
    std::atomic<int> errs{0};

    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(total_slots));

    for (int d = 0; d < num_decodes; ++d) {
        threads.emplace_back([&, d] {
            try {
                std::vector<int32_t> short_p(32, 100 + d);
                int seen = 0;
                bool active_marked = false;
                start_gate.arrive_and_wait();
                const GenerateStats st = loop.generate(
                    Prompt{short_p, {}}, k_decode_tokens, Sampling{}, {},
                    [&](std::span<const int32_t> toks) {
                        if (!active_marked) {
                            active_marked = true;
                            active_decodes.fetch_add(1, std::memory_order_acq_rel);
                        }
                        seen += static_cast<int>(toks.size());
                        if (seen >= k_decode_tokens && active_marked) {
                            active_marked = false;
                            active_decodes.fetch_sub(1, std::memory_order_acq_rel);
                        }
                        return true;
                    });
                if (active_marked) {
                    active_decodes.fetch_sub(1, std::memory_order_acq_rel);
                }
                if (st.generated_tokens != k_decode_tokens) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                }
                completed.fetch_add(1, std::memory_order_acq_rel);
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (int p = 0; p < num_long_prefills; ++p) {
        threads.emplace_back([&, p] {
            try {
                std::vector<int32_t> long_p(static_cast<std::size_t>(long_prompt_tokens));
                for (int i = 0; i < long_prompt_tokens; ++i) {
                    long_p[static_cast<std::size_t>(i)] = 300 + ((p * 97 + i * 13) % 1500);
                }
                start_gate.arrive_and_wait();
                const GenerateStats st = loop.generate(Prompt{long_p, {}}, 4, Sampling{}, {}, {});
                if (st.generated_tokens != 4) errs.fetch_add(1, std::memory_order_relaxed);
                completed.fetch_add(1, std::memory_order_acq_rel);
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (std::thread& th : threads) th.join();

    const std::string tag =
        "itl=" + std::to_string(itl_target_ms) + " chunk=" + std::to_string(prefill_chunk_tokens) +
        " prefills=" + std::to_string(num_long_prefills) + "x" +
        std::to_string(long_prompt_tokens) + " dec=" + std::to_string(num_decodes) +
        " spec=" + std::to_string(spec_mode);

    rep.check("mixed_all_requests_completed",
              errs.load(std::memory_order_acquire) == 0 &&
                  completed.load(std::memory_order_acquire) == total_slots,
              tag);

    const int max_tok_gap = rt.max_prefill_tokens_between_decodes();
    const int allowed_gap = std::max(prefill_chunk_tokens * 2, 1024);
    rep.check("mixed_decode_never_starved_by_long_prefill", max_tok_gap <= allowed_gap,
              tag + " max_prefill_gap=" + std::to_string(max_tok_gap) +
                  " allowed=" + std::to_string(allowed_gap));
    rep.check("mixed_prefill_forward_progress", rt.prefill_chunks_executed() > 0, tag);
    rep.check("mixed_decode_forward_progress", rt.decode_steps_executed() >= 16, tag);
}

void test_loop_mixed_starvation_matrix(AuditReport& rep) {
    struct Shape {
        int prefills;
        int prompt_tokens;
        int decodes;
        bool spec;
    };
    constexpr std::array<Shape, 8> k_shapes = {{
        {1, 16384, 1, false},
        {1, 65536, 2, false},
        {2, 65536, 4, false},
        {4, 16384, 4, false},
        {1, 262144, 4, false},
        {2, 65536, 8, false},
        {1, 65536, 4, true},
        {2, 16384, 8, true},
    }};
    constexpr std::array<int, 5> k_itls = {0, 25, 50, 100, 250};
    constexpr std::array<int, 4> k_chunks = {256, 512, 2048, 4096};

    for (std::size_t i = 0; i < k_shapes.size(); ++i) {
        const Shape& s = k_shapes[i];
        const int itl = k_itls[i % k_itls.size()];
        const int chunk = k_chunks[i % k_chunks.size()];
        run_mixed_race_cell(rep, itl, chunk, s.prefills, s.prompt_tokens, s.decodes, s.spec);
    }

    for (int itl : k_itls) {
        run_mixed_race_cell(rep, itl, 2048, 2, 16384, 4, false);
    }
    for (int chunk : k_chunks) {
        run_mixed_race_cell(rep, 0, chunk, 2, 16384, 4, false);
    }
}

class GatedLiveStatsEngine final : public Engine {
  public:
    explicit GatedLiveStatsEngine(const text::ChatFormat& fmt)
        : eos_(fmt.stop_ids().empty() ? 2 : fmt.stop_ids()[0]),
          reply_(fmt.tokenizer().encode("stream token output", false)) {
        stats_.prefill_chunk_tokens = 512;
        stats_.max_slots = 8;
        stats_.live_prefill_tok_s = 4200.0;
        stats_.live_decode_tok_s = 180.0;
    }

    int max_ctx_tokens() const noexcept override { return 32768; }
    bool has_vision() const noexcept override { return false; }
    std::string_view model_id() const noexcept override { return "mixed-live-stats"; }
    LiveStats live_stats() const noexcept override {
        LiveStats s = stats_;
        s.active_slots = in_flight_.load(std::memory_order_acquire);
        return s;
    }

    GenerateStats generate(
        const Prompt& prompt, int max_tokens, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
        const std::function<void(int, int)>&,
        const std::function<void(std::span<const TokenLogprob>)>&,
        const std::function<void(int, int)>&) override {
        in_flight_.fetch_add(1, std::memory_order_acq_rel);
        {
            std::unique_lock lk(mu_);
            cv_.notify_all();
            cv_.wait_for(lk, std::chrono::seconds(5), [&] { return release_; });
        }
        GenerateStats out{};
        out.prompt_tokens = static_cast<int>(prompt.ids.size());
        const int n = std::min(max_tokens, static_cast<int>(reply_.size()));
        for (int i = 0; i < n; ++i) {
            const int32_t tok = reply_[static_cast<std::size_t>(i)];
            ++out.generated_tokens;
            if (on_tokens && !on_tokens(std::span<const int32_t>(&tok, 1))) {
                out.finish = FinishReason::cancelled;
                in_flight_.fetch_sub(1, std::memory_order_acq_rel);
                return out;
            }
        }
        if (on_tokens) (void)on_tokens(std::span<const int32_t>(&eos_, 1));
        out.finish = FinishReason::stop;
        in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        return out;
    }

    void wait_in_flight(int n) {
        std::unique_lock lk(mu_);
        cv_.wait_for(lk, std::chrono::seconds(5),
                     [&] { return in_flight_.load(std::memory_order_acquire) >= n; });
    }

    void release() {
        std::lock_guard lk(mu_);
        release_ = true;
        cv_.notify_all();
    }

  private:
    LiveStats stats_{};
    int32_t eos_ = 2;
    std::vector<int32_t> reply_;
    std::atomic<int> in_flight_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    bool release_ = false;
};

void test_live_mid_stream_stats_and_metrics_gauges(AuditReport& rep) {
    GatedLiveStatsEngine* eng_ptr = nullptr;
    serve::ModelSpec spec{};
    spec.id = "mixed-live-stats";
    spec.max_model_len = 32768;
    serve::RouterOptions ropts{};
    ropts.max_loaded_models = 1;
    ropts.max_queue_per_model = 16;
    serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec&) -> serve::LoadedModel {
        text::ChatFormat fmt = test::make_qwen4_chat_format();
        auto eng = std::make_unique<GatedLiveStatsEngine>(fmt);
        eng_ptr = eng.get();
        return serve::LoadedModel{std::move(eng), std::move(fmt)};
    });
    SEPPIA_TEST_CHECK(router.load("mixed-live-stats").ok());

    serve::ServerOptions opts{};
    opts.model_id = "mixed-live-stats";
    opts.max_queue = 16;
    serve::Server server(router, opts);
    server.bind("127.0.0.1", 0);
    server.start();
    const int port = server.port();

    httplib::Client obs("127.0.0.1", port);
    obs.set_read_timeout(5, 0);
    (void)obs.Get("/health");

    std::atomic<int> ok_streams{0};
    std::vector<std::thread> clients;
    clients.reserve(4);
    for (int i = 0; i < 4; ++i) {
        clients.emplace_back([&, i] {
            try {
                httplib::Client cli("127.0.0.1", port);
                cli.set_read_timeout(10, 0);
                const Json req = test::chat_req("mixed-live-stats",
                                                "mixed req " + std::to_string(i),
                                                {{"stream", true}, {"max_tokens", 8}});
                const auto res = cli.Post("/v1/chat/completions", {{"Expect", ""}}, req.dump(),
                                          "application/json");
                if (res && res->status == 200 && res->body.find("[DONE]") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_acq_rel);
                }
            } catch (...) {
            }
        });
    }

    eng_ptr->wait_in_flight(1);

    const auto st_mid = obs.Get("/v1/stats");
    const auto met_mid = obs.Get("/metrics");
    rep.check("mid_stream_v1_stats_200", st_mid && st_mid->status == 200);
    rep.check("mid_stream_metrics_200", met_mid && met_mid->status == 200);
    if (st_mid && st_mid->status == 200) {
        const Json sj = Json::parse(st_mid->body, nullptr, false);
        rep.check("mid_stream_stats_valid_json", sj.is_object());
        if (sj.is_object()) {
            const int running = sj.contains("queue") && sj["queue"].is_object()
                                    ? sj["queue"].value("running", 0)
                                    : 0;
            rep.check("mid_stream_stats_running_nonzero", running >= 1,
                      "stats=" + st_mid->body.substr(0, 240));
        }
    }
    if (met_mid && met_mid->status == 200) {
        rep.check("mid_stream_metrics_contains_running_gauge",
                  met_mid->body.find("seppia_requests_running") != std::string::npos);
    }

    eng_ptr->release();
    for (std::thread& th : clients) th.join();
    rep.check("mid_stream_all_4_sse_completed", ok_streams.load(std::memory_order_acquire) == 4);

    const auto met_after = obs.Get("/metrics");
    rep.check("post_drain_metrics_running_zero",
              met_after && met_after->status == 200 &&
                  met_after->body.find("seppia_requests_running{model=\"mixed-live-stats\"} 0") !=
                      std::string::npos);
    server.stop();
}

void test_plan_chunk_tokens_high_speed_int_overflow_guard(AuditReport& rep) {
    plan::ChunkInput in{};
    in.start_pos = 0;
    in.prompt_tokens = 262144;
    in.prefill_chunk_tokens = 4096;
    in.active_decode_slots = 1;
    in.itl_target_ms = 250;
    in.measured_prefill_tok_s = 1.0e10;
    const int got = plan::chunk_tokens(in);
    rep.check("chunk_tokens_high_speed_bounded", got >= 1 && got <= 4096,
              "got=" + std::to_string(got));
}

}  // namespace

int main() {
    return seppia::test::run("mixed_prefill_decode_fairness", [] {
        AuditReport rep;
        test_plan_chunk_tokens_itl_and_decode_sweep(rep);
        test_loop_mixed_starvation_matrix(rep);
        test_live_mid_stream_stats_and_metrics_gauges(rep);
        test_plan_chunk_tokens_high_speed_int_overflow_guard(rep);
        rep.print();
        SEPPIA_TEST_EQ(rep.failures, 0);
    });
}
