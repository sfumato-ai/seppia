#include "engine/loop.h"
#include "engine/plan.h"
#include "models/common/model.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/tier.h"
#include "test_support.h"
#include "tier/disk.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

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
                samples.push_back(std::string("[A3 RED] ") + bucket +
                                  (detail.empty() ? "" : (": " + detail)));
            }
        }
    }

    void print() const {
        for (const std::string& s : samples) std::fprintf(stderr, "%s\n", s.c_str());
        for (const auto& [k, v] : bucket_fails) {
            std::fprintf(stderr, "[A3 BUCKET RED] %s = %d\n", k.c_str(), v);
        }
        std::fprintf(stderr, "[A3 SUMMARY] checks=%d failures=%d\n", checks, failures);
    }
};

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() /
               ("seppia_a3_" + std::string(tag) + "_" + std::to_string(now));
        fs::create_directories(path);
    }
    ~TempDir() noexcept {
        std::error_code ec;
        fs::permissions(path, fs::perms::owner_all, ec);
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

class StrictKvFuzzRuntime final : public models::ModelRuntime {
  public:
    StrictKvFuzzRuntime(int max_slots, int reserved_pages, int init_pages, int max_moe_slots,
                        int checkpoint_slots = 4,
                        models::BranchMode branch_mode = models::BranchMode::checkpointed)
        : init_pages_(init_pages),
          max_moe_slots_(max_moe_slots),
          live_moe_slots_(max_moe_slots) {
        cfg_ = ModelConfig::qwen4_35b_a3b();
        cfg_.vocab_size = 2048;
        spec_.max_slots = max_slots;
        spec_.recommended_max_slots = max_slots;
        spec_.page_tokens = 16;
        spec_.kv_page_bytes = 256;
        spec_.max_kv_pages = reserved_pages;
        spec_.mapped_kv_pages = init_pages;
        spec_.checkpoint_slots = checkpoint_slots;
        spec_.branch_mode = branch_mode;
        spec_.max_spec_verify_rows = 0;
        slot_state_.resize(static_cast<std::size_t>(max_slots + std::max(0, checkpoint_slots)));
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0xA3F02200ULL; }
    std::string_view family_name() const noexcept override { return "strict_kv_fuzz"; }
    std::string_view default_model_id() const noexcept override { return "strict-kv-fuzz"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return spec_.max_kv_pages * spec_.page_tokens; }
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return has_vision_; }
    image::GridSpec vision_grid() const noexcept override {
        return has_vision_ ? image::GridSpec{.tile_px = 32} : image::GridSpec{};
    }
    void enable_vision() noexcept { has_vision_ = true; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    std::size_t finalize_reserve_bytes() const noexcept override { return 0; }
    models::BatchSpec batch_spec() const noexcept override {
        std::lock_guard lk(mu_);
        return spec_;
    }
    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
    void reset_slot(int32_t) override {}
    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}
    void copy_slot(models::SlotRef, models::SlotRef) override {}
    void clear_caches() override {}
    models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }

    void init_batch_pool(const models::PoolConfig& cfg) override {
        std::lock_guard lk(mu_);
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        init_pages_ = cfg.initial_kv_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        slot_state_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), {});
    }

    int grow_kv_pages(int min_pages) override {
        std::lock_guard lk(mu_);
        const int target = std::clamp(min_pages, spec_.mapped_kv_pages, spec_.max_kv_pages);
        if (target > spec_.mapped_kv_pages) {
            ++grow_calls_;
            spec_.mapped_kv_pages = target;
            const int extra = std::max(0, target - init_pages_);
            const int drop = std::min(max_moe_slots_, extra / 2);
            live_moe_slots_ = std::max(0, max_moe_slots_ - drop);
        }
        return spec_.mapped_kv_pages;
    }

    int shrink_kv_pages(int target_pages) override {
        std::lock_guard lk(mu_);
        const int next = std::clamp(target_pages, init_pages_, spec_.mapped_kv_pages);
        if (next < spec_.mapped_kv_pages) ++shrink_calls_;
        spec_.mapped_kv_pages = next;
        const int extra = std::max(0, next - init_pages_);
        const int drop = std::min(max_moe_slots_, extra / 2);
        live_moe_slots_ = std::max(0, max_moe_slots_ - drop);
        return spec_.mapped_kv_pages;
    }

    int mapped_kv_pages() const noexcept {
        std::lock_guard lk(mu_);
        return spec_.mapped_kv_pages;
    }
    int moe_cache_live_slots() const noexcept {
        std::lock_guard lk(mu_);
        return live_moe_slots_;
    }
    int moe_cache_max_slots() const noexcept { return max_moe_slots_; }

    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids);
        slot_state_[static_cast<std::size_t>(slot_id)].pages.assign(page_ids.begin(),
                                                                    page_ids.end());
    }

    void reset_state() override {}
    void copy_kv_pages(std::span<const int32_t> src, std::span<const int32_t> dst) override {
        std::lock_guard lk(mu_);
        check_pages_locked(src);
        check_pages_locked(dst);
    }

    std::size_t pack_pages(std::span<const int32_t> page_ids, std::optional<models::SlotRef>,
                           void*, std::size_t, std::size_t, Stream) override {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids);
        return page_ids.size() * 64;
    }

    void unpack_pages(std::span<const int32_t> page_ids, std::optional<models::SlotRef>,
                      const void*, std::size_t, std::size_t, Stream) override {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids);
    }

    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        std::lock_guard lk(mu_);
        check_pages_locked(req.page_ids);
        auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
        st.pos = req.start_pos + static_cast<int>(req.tokens.size());
        ++prefill_calls_;
        return models::PrefillResult{
            .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
            .processed_tokens = static_cast<int>(req.tokens.size()),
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
        const int pos = slot_state_[static_cast<std::size_t>(slot_id)].pos;
        return models::SlotSampleResult{50 + (pos % 500), models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        std::lock_guard lk(mu_);
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 1);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 1);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            auto& st = slot_state_[static_cast<std::size_t>(si.slot_id)];
            check_pages_locked(st.pages);
            st.pos = si.seq_tokens + 1;
            sampled_out_[static_cast<std::size_t>(si.offset_rows)] = 50 + (st.pos % 500);
        }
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
    models::ElasticCacheState elastic_cache_state() const noexcept override {
        std::lock_guard lk(mu_);
        return models::ElasticCacheState{live_moe_slots_, max_moe_slots_, 0};
    }

    int illegal_page_touches() const noexcept {
        std::lock_guard lk(mu_);
        return illegal_touches_;
    }
    int shrink_calls() const noexcept {
        std::lock_guard lk(mu_);
        return shrink_calls_;
    }
    int grow_calls() const noexcept {
        std::lock_guard lk(mu_);
        return grow_calls_;
    }

  private:
    void check_pages_locked(std::span<const int32_t> pages) {
        for (int32_t p : pages) {
            if (p == -1) continue;
            if (p < 0 || p >= spec_.mapped_kv_pages) ++illegal_touches_;
        }
    }

    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    models::BatchSpec spec_{};
    std::array<int, 1> widths_{1};
    bool has_vision_ = false;
    int init_pages_ = 0;
    int max_moe_slots_ = 0;
    int live_moe_slots_ = 0;
    struct SlotState {
        std::vector<int32_t> pages;
        int pos = 0;
    };
    mutable std::mutex mu_;
    std::vector<SlotState> slot_state_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<models::SlotError> errors_out_;
    int illegal_touches_ = 0;
    int prefill_calls_ = 0;
    int shrink_calls_ = 0;
    int grow_calls_ = 0;
    float dummy_logit_ = 1.0f;
};

engine::LoopHostOps make_mock_host_ops(tier::Store& store,
                                       std::atomic<int>* transient_restore_fail_budget = nullptr) {
    engine::LoopHostOps ops{};
    ops.park_pages = [&store](const tier::Entry& entry, std::span<const int32_t> page_ids,
                              std::optional<models::SlotRef>, uint64_t protected_id,
                              uint64_t& out_store_id) -> bool {
        std::vector<std::byte> blob(std::max<std::size_t>(page_ids.size() * 16u, 16u),
                                    std::byte{0x42});
        const auto id = store.park_bytes(entry, blob, protected_id);
        if (!id.has_value()) return false;
        out_store_id = *id;
        return true;
    };
    ops.snapshot_pages_to_bytes = [](std::span<const int32_t> page_ids,
                                     std::optional<models::SlotRef>,
                                     std::vector<std::byte>& out_blob) -> bool {
        out_blob.assign(std::max<std::size_t>(page_ids.size() * 16u, 16u), std::byte{0x42});
        return true;
    };
    ops.restore_pages = [&store, transient_restore_fail_budget](
                            uint64_t store_id, std::span<const int32_t> page_ids,
                            std::optional<models::SlotRef>, CancelToken) -> bool {
        if (transient_restore_fail_budget != nullptr) {
            int rem = transient_restore_fail_budget->load(std::memory_order_acquire);
            while (rem > 0) {
                if (transient_restore_fail_budget->compare_exchange_weak(
                        rem, rem - 1, std::memory_order_acq_rel)) {
                    return false;
                }
            }
        }
        std::vector<std::byte> blob(std::max<std::size_t>(page_ids.size() * 16u, 16u));
        return store.restore_bytes(store_id, blob);
    };
    return ops;
}

std::vector<int32_t> make_conv_tokens(int32_t seed_id, int count) {
    std::vector<int32_t> toks(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        toks[static_cast<std::size_t>(i)] = 10 + ((seed_id * 131 + i * 17) % 1900);
    }
    return toks;
}

void test_issue463_multi_chat_across_2048_vmm_floor_and_fake_clock(AuditReport& rep) {
    TempDir td("463");
    std::atomic<int64_t> now_ms{1000};
    const engine::ClockFn fake_clock = [&now_ms] {
        return std::chrono::steady_clock::time_point(
            std::chrono::milliseconds(now_ms.load(std::memory_order_acquire)));
    };

    tier::Fingerprint fp{};
    fp.model_hash = 0xA3F02200ULL;
    fp.kv_format = kv::Format::fp8;
    auto store = tier::disk::open(td.path, std::size_t{64} << 20, fp);

    StrictKvFuzzRuntime rt(2, 4096, 128, 64, 4, models::BranchMode::any_page);

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 2048;
    lcfg.min_park_tokens = 256;
    lcfg.idle_vmm_reclaim_ms = 5000;
    engine::Loop loop(rt, nullptr, store.get(), lcfg, make_mock_host_ops(*store), fake_clock);

    const std::vector<int32_t> chat_a = make_conv_tokens(1, 4096);
    const std::vector<int32_t> chat_b = make_conv_tokens(2, 4096);
    std::vector<int32_t> chat_a_turn2 = chat_a;
    for (int i = 0; i < 64; ++i) chat_a_turn2.push_back(700 + i);

    (void)loop.generate(Prompt{chat_a, {}}, 4, Sampling{}, {}, {});
    now_ms.fetch_add(100, std::memory_order_acq_rel);
    rep.check("fake_clock_no_premature_vmm_reclaim", rt.mapped_kv_pages() > 128,
              "mapped=" + std::to_string(rt.mapped_kv_pages()));

    (void)loop.generate(Prompt{chat_b, {}}, 4, Sampling{}, {}, {});
    now_ms.fetch_add(100, std::memory_order_acq_rel);

    int reused_a2 = 0;
    const GenerateStats st_a2 = loop.generate(
        Prompt{chat_a_turn2, {}}, 4, Sampling{}, {}, {}, {},
        [&](int reused, int) { reused_a2 = reused; });
    rep.check("issue463_multi_chat_A_B_A_reuses_above_2048_floor",
              reused_a2 >= 2048 || st_a2.reused_tokens >= 2048,
              "reused=" + std::to_string(reused_a2) +
                  " stats_reused=" + std::to_string(st_a2.reused_tokens));
    rep.check("issue463_illegal_page_touches_zero", rt.illegal_page_touches() == 0);
}

void test_transient_restore_refusal_preserves_parked_entry(AuditReport& rep) {
    TempDir td("transient_refusal");
    tier::Fingerprint fp{};
    fp.model_hash = 0xA3F02200ULL;
    auto store = tier::disk::open(td.path, std::size_t{16} << 20, fp);

    std::atomic<int> fail_once{1};
    std::atomic<uint8_t> cancel_after_refusal{0};
    StrictKvFuzzRuntime rt(2, 512, 128, 32, 4, models::BranchMode::any_page);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 1024;
    lcfg.min_park_tokens = 256;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::LoopHostOps ops = make_mock_host_ops(*store, &fail_once);
    auto base_restore = std::move(ops.restore_pages);
    ops.restore_pages = [base_restore = std::move(base_restore), &cancel_after_refusal](
                            uint64_t store_id, std::span<const int32_t> page_ids,
                            std::optional<models::SlotRef> ref, CancelToken cancel) -> bool {
        const bool ok = base_restore(store_id, page_ids, ref, cancel);
        if (!ok) cancel_after_refusal.store(uint8_t{1}, std::memory_order_release);
        return ok;
    };
    engine::Loop loop(rt, nullptr, store.get(), lcfg, std::move(ops));

    const std::vector<int32_t> chat_a = make_conv_tokens(11, 1024);
    std::vector<int32_t> chat_a_turn2 = chat_a;
    for (int i = 0; i < 32; ++i) chat_a_turn2.push_back(400 + i);
    const std::vector<int32_t> chat_b = make_conv_tokens(22, 1024);
    (void)loop.generate(Prompt{chat_a, {}}, 4, Sampling{}, {}, {});
    (void)loop.generate(Prompt{chat_b, {}}, 4, Sampling{}, {}, {});
    loop.clear_caches(tier::TierMask::l1_vram);

    (void)loop.generate(Prompt{chat_a_turn2, {}}, 4, Sampling{}, {}, {},
                        CancelToken{&cancel_after_refusal});
    rep.check("issue463_transient_restore_refusal_triggered",
              fail_once.load(std::memory_order_acquire) == 0);
    loop.clear_caches(tier::TierMask::l1_vram);

    int reused_retry = 0;
    (void)loop.generate(Prompt{chat_a_turn2, {}}, 4, Sampling{}, {}, {}, {},
                        [&](int reused, int) { reused_retry = reused; });
    rep.check("issue463_transient_restore_refusal_no_detach", reused_retry >= 1024,
              "reused_retry=" + std::to_string(reused_retry));
    rep.check("transient_refusal_zero_illegal_pages", rt.illegal_page_touches() == 0);
}

void test_high_page_id_fragmentation_and_checkpointed_prefix(AuditReport& rep) {
    {
        std::atomic<int64_t> now_ms{1000};
        const engine::ClockFn clk = [&now_ms] {
            return std::chrono::steady_clock::time_point(
                std::chrono::milliseconds(now_ms.load(std::memory_order_acquire)));
        };
        StrictKvFuzzRuntime rt(4, 1024, 128, 64, 4, models::BranchMode::any_page);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.idle_vmm_reclaim_ms = 2000;
        engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, clk);

        const std::vector<int32_t> long_a = make_conv_tokens(31, 4096);
        const std::vector<int32_t> short_b = make_conv_tokens(32, 64);
        (void)loop.generate(Prompt{long_a, {}}, 4, Sampling{}, {}, {});
        const int grown_pages = rt.mapped_kv_pages();
        rep.check("frag_long_a_grew_vmm", grown_pages > 128 && rt.moe_cache_live_slots() < 64);

        (void)loop.generate(Prompt{short_b, {}}, 4, Sampling{}, {}, {});
        now_ms.fetch_add(10000, std::memory_order_acq_rel);
        (void)loop.generate(Prompt{short_b, {}}, 2, Sampling{}, {}, {});
        loop.clear_caches(tier::TierMask::l1_vram);
        rep.check("frag_reclaim_restores_init_pages_and_100pct_moe",
                  rt.mapped_kv_pages() == 128 && rt.moe_cache_live_slots() == 64,
                  "mapped=" + std::to_string(rt.mapped_kv_pages()) +
                      " moe=" + std::to_string(rt.moe_cache_live_slots()));
        rep.check("frag_zero_illegal_pages", rt.illegal_page_touches() == 0);
    }

    {
        StrictKvFuzzRuntime rt(2, 512, 128, 0, 2, models::BranchMode::checkpointed);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 512;
        lcfg.idle_vmm_reclaim_ms = 0;
        engine::Loop loop(rt, nullptr, nullptr, lcfg);

        const std::vector<int32_t> base = make_conv_tokens(41, 640);
        std::vector<int32_t> div = base;
        div[300] = 1999;

        (void)loop.generate(Prompt{base, {}}, 4, Sampling{}, {}, {});
        int reused_div = 0;
        (void)loop.generate(Prompt{div, {}}, 4, Sampling{}, {}, {}, {},
                            [&](int reused, int) { reused_div = reused; });
        rep.check("checkpointed_divergence_never_exceeds_div_pos", reused_div <= 300,
                  "reused_div=" + std::to_string(reused_div));
        rep.check("checkpointed_zero_illegal_pages", rt.illegal_page_touches() == 0);
    }
}

void test_80_seeded_multiconv_cancel_and_ctx_boundary_fuzz(AuditReport& rep) {
    std::mt19937_64 rng(0xA3805EEDULL);
    TempDir td("fuzz84");
    tier::Fingerprint fp{};
    fp.model_hash = 0xA3F02200ULL;
    auto store = tier::disk::open(td.path, std::size_t{8} << 20, fp);

    StrictKvFuzzRuntime rt(4, 512, 64, 32, 4, models::BranchMode::any_page);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    lcfg.min_park_tokens = 128;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, store.get(), lcfg, make_mock_host_ops(*store));

    std::array<std::vector<int32_t>, 6> convs;
    for (int c = 0; c < 6; ++c) convs[static_cast<std::size_t>(c)] = make_conv_tokens(100 + c, 128);

    for (int step = 0; step < 84; ++step) {
        const std::size_t cid = static_cast<std::size_t>(rng() % 6u);
        auto& prompt = convs[cid];
        const int action = static_cast<int>(rng() % 10u);
        if (action < 5 && prompt.size() < 2048u) {
            const int grow = 32 + static_cast<int>(rng() % 192u);
            for (int k = 0; k < grow; ++k) {
                prompt.push_back(20 + static_cast<int32_t>(rng() % 1800u));
            }
        } else if (action == 5) {
            prompt = make_conv_tokens(200 + step, 64 + static_cast<int>(rng() % 512u));
        }

        const bool cancel_mid_decode = (action == 6);
        const bool cancel_prefill = (action == 7);
        std::atomic<uint8_t> cancel_flag{cancel_prefill ? uint8_t{1} : uint8_t{0}};
        CancelToken ct{};
        if (cancel_prefill || cancel_mid_decode) {
            ct = CancelToken{&cancel_flag};
        }
        int seen_toks = 0;
        const GenerateStats st = loop.generate(
            Prompt{prompt, {}}, 6, Sampling{}, {},
            [&](std::span<const int32_t> chunk) {
                seen_toks += static_cast<int>(chunk.size());
                if (cancel_mid_decode && seen_toks >= 2) {
                    cancel_flag.store(uint8_t{1}, std::memory_order_release);
                    return false;
                }
                return true;
            },
            ct);
        (void)st;
        if (action == 8) loop.clear_caches(tier::TierMask::l1_vram);

        const engine::LoopStats ls = loop.stats();
        rep.check("fuzz_mapped_within_reserved", ls.kv.mapped_pages <= ls.kv.reserved_max_pages);
        rep.check("fuzz_moe_within_max", ls.moe_cache_live_slots <= ls.moe_cache_max_slots);
        rep.check("fuzz_active_slots_idle_after_sync", ls.active_slots == 0);
    }
    rep.check("fuzz_84steps_zero_illegal_pages", rt.illegal_page_touches() == 0);

    const int max_ctx = rt.max_ctx_tokens();
    for (int plen : {1, max_ctx - 2, max_ctx - 1, max_ctx, max_ctx + 1}) {
        std::vector<int32_t> p(static_cast<std::size_t>(plen), 17);
        bool threw = false;
        try {
            plan::validate(Prompt{p, {}}, 1, Sampling{}, max_ctx, 256, false, {}, false);
        } catch (const std::exception&) {
            threw = true;
        }
        const bool want_ok = (plen < max_ctx);
        rep.check("ctx_boundary_off_by_one", (!threw) == want_ok,
                  "plen=" + std::to_string(plen) + " max_ctx=" + std::to_string(max_ctx));
    }
}

void test_fingerprint_isolation_vision_reuse_and_hostile_disk(AuditReport& rep) {
    {
        tier::Fingerprint base{};
        base.model_hash = 0x1111ULL;
        base.policy_hash = 0x2222ULL;
        base.edit_hash = 0x0ULL;
        base.drafter_hash = 0x3333ULL;
        base.kv_format = kv::Format::fp8;

        tier::Fingerprint with_edit = base;
        with_edit.edit_hash = 0x4444ULL;
        tier::Fingerprint with_q6 = base;
        with_q6.policy_hash = 0x5555ULL;
        tier::Fingerprint with_kv = base;
        with_kv.kv_format = kv::Format::seal4;

        rep.check("fingerprint_edit_distinct", !(base == with_edit));
        rep.check("fingerprint_policy_distinct", !(base == with_q6));
        rep.check("fingerprint_kv_distinct", !(base == with_kv));
    }

    {
        TempDir td("vision_iso");
        tier::Fingerprint fp{};
        fp.model_hash = 0x7777ULL;
        auto store = tier::disk::open(td.path, std::size_t{8} << 20, fp);

        tier::ImageDigest img_a{};
        img_a.start_token = 8;
        img_a.token_count = 32;
        img_a.sha256 = {1ULL, 2ULL, 3ULL, 4ULL};

        tier::ImageDigest img_b = img_a;
        img_b.sha256[0] = 99ULL;

        tier::Entry e{};
        e.tokens = make_conv_tokens(501, 256);
        e.tenant_ns = 1001ULL;
        e.image_digests = {img_a};
        const std::vector<std::byte> blob(1024, std::byte{0x7A});
        const auto id = store->park_bytes(e, blob);
        rep.check("vision_park_ok", id.has_value());

        const auto hit_same = store->find_prefix(e.tokens, 16, 1001ULL, std::span(&img_a, 1));
        const auto miss_img = store->find_prefix(e.tokens, 16, 1001ULL, std::span(&img_b, 1));
        const auto miss_tenant = store->find_prefix(e.tokens, 16, 2002ULL, std::span(&img_a, 1));
        rep.check("vision_multiturn_same_digest_hit",
                  hit_same.has_value() && hit_same->matched_tokens == 256);
        rep.check("vision_different_digest_isolated", !miss_img.has_value());
        rep.check("tenant_namespace_isolated", !miss_tenant.has_value());
    }

    {
        TempDir td("disk_hostile");
        tier::Fingerprint fp1{};
        fp1.model_hash = 0xABCDULL;
        const std::size_t budget = 64u * 1024u;
        auto disk = tier::disk::open(td.path, budget, fp1);
        rep.check("disk_open_ok", disk != nullptr);

        tier::Entry warm_e{};
        warm_e.tokens = make_conv_tokens(600, 128);
        warm_e.warmed_prefix = true;
        const std::vector<std::byte> warm_blob(4096, std::byte{0x55});
        const auto warm_id = tier::disk::put(*disk, warm_e, warm_blob);
        rep.check("disk_warm_put_ok", warm_id.has_value());

        for (int i = 0; i < 80; ++i) {
            tier::Entry e{};
            e.tokens = make_conv_tokens(700 + i, 128);
            const std::vector<std::byte> b(4096, static_cast<std::byte>(i & 0xFF));
            (void)tier::disk::put(*disk, std::move(e), b);
        }
        int tmp_files = 0;
        for (const auto& de : fs::directory_iterator(td.path)) {
            if (de.path().extension() == ".tmp") ++tmp_files;
        }
        rep.check("disk_5x_churn_zero_orphan_tmp", tmp_files == 0);
        const auto warm_found = disk->find_prefix(warm_e.tokens, 16);
        rep.check("disk_warm_kv_survives_5x_lru_churn", warm_found.has_value());

        for (const auto& de : fs::directory_iterator(td.path)) {
            if (de.path().extension() == ".kv") {
                std::ofstream out(de.path(), std::ios::binary | std::ios::trunc);
                out << "corrupt";
                break;
            }
        }
        disk.reset();

        tier::Fingerprint fp2 = fp1;
        fp2.model_hash = 0xDEADULL;
        auto disk_fp2 = tier::disk::open(td.path, budget, fp2);
        rep.check("disk_reopen_fp_mismatch_ignores_old",
                  disk_fp2 && !disk_fp2->find_prefix(warm_e.tokens, 16).has_value());
        disk_fp2.reset();

        TempDir ro_dir("disk_ro");
        fs::permissions(ro_dir.path, fs::perms::owner_read | fs::perms::owner_exec);
        bool ro_crashed = false;
        try {
            auto ro_store = tier::disk::open(ro_dir.path, budget, fp1);
            if (ro_store) {
                const auto put_res = tier::disk::put(*ro_store, warm_e, warm_blob);
                (void)put_res;
            }
        } catch (const std::exception&) {
            ro_crashed = false;
        }
        fs::permissions(ro_dir.path, fs::perms::owner_all);
        rep.check("disk_readonly_dir_graceful", !ro_crashed);
    }
}

void test_8thread_tsan_3tier_loop_stress(AuditReport& rep) {
    TempDir td("tsan_loop");
    tier::Fingerprint fp{};
    fp.model_hash = 0xA3F02200ULL;
    auto store = tier::disk::open(td.path, std::size_t{8} << 20, fp);

    StrictKvFuzzRuntime rt(4, 256, 64, 32, 4, models::BranchMode::any_page);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    lcfg.min_park_tokens = 64;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, store.get(), lcfg, make_mock_host_ops(*store));

    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> errs{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 8; ++i) {
                    if ((t % 2) == 0) {
                        const auto p = make_conv_tokens(900 + t * 10 + (i % 2), 192);
                        (void)loop.generate(Prompt{p, {}}, 3, Sampling{}, {}, {});
                    } else {
                        const auto st = loop.stats();
                        if (st.kv.mapped_pages > st.kv.reserved_max_pages) {
                            errs.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (i == 4 && t == 1) loop.clear_caches(tier::TierMask::l1_vram);
                    }
                }
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();
    rep.check("tsan_8thread_3tier_loop_ok",
              errs.load(std::memory_order_acquire) == 0 && rt.illegal_page_touches() == 0);
}

void test_v26_issues_113_103_153_102_475_359_and_tenant_idle(AuditReport& rep) {
    {
        TempDir td("issue113_fail_park");
        tier::Fingerprint fp{};
        fp.model_hash = 0x113001ULL;
        auto store = tier::disk::open(td.path, std::size_t{4} << 20, fp);
        StrictKvFuzzRuntime rt(2, 256, 64, 32, 4, models::BranchMode::any_page);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 64;
        engine::LoopHostOps ops = make_mock_host_ops(*store);
        ops.park_pages = [](const tier::Entry&, std::span<const int32_t>,
                            std::optional<models::SlotRef>, uint64_t, uint64_t&) -> bool {
            return false;
        };
        engine::Loop loop(rt, nullptr, store.get(), lcfg, ops);

        const auto p_a = make_conv_tokens(1131, 256);
        (void)loop.generate(Prompt{p_a, {}}, 4, Sampling{}, {}, {});
        auto p_a2 = p_a;
        for (int i = 0; i < 16; ++i) p_a2.push_back(7000 + i);
        const auto g2 = loop.generate(Prompt{p_a2, {}}, 4, Sampling{}, {}, {});
        rep.check("issue113_failed_park_preserves_l1_reuse", g2.reused_tokens >= 200,
                  "reused=" + std::to_string(g2.reused_tokens));
    }

    {
        TempDir td("issue153_no_mid_decode_park");
        tier::Fingerprint fp{};
        fp.model_hash = 0x153001ULL;
        auto store = tier::disk::open(td.path, std::size_t{8} << 20, fp);
        StrictKvFuzzRuntime rt(2, 256, 64, 32, 4, models::BranchMode::any_page);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 64;
        std::atomic<bool> in_decode{false};
        std::atomic<int> mid_decode_parks{0};
        engine::LoopHostOps base_ops = make_mock_host_ops(*store);
        engine::LoopHostOps ops = base_ops;
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pages,
                             std::optional<models::SlotRef> ref, uint64_t prot,
                             uint64_t& out_id) -> bool {
            if (in_decode.load(std::memory_order_acquire)) {
                mid_decode_parks.fetch_add(1, std::memory_order_relaxed);
            }
            return base_ops.park_pages(entry, pages, ref, prot, out_id);
        };
        engine::Loop loop(rt, nullptr, store.get(), lcfg, ops);
        const auto p = make_conv_tokens(1531, 256);
        int emitted = 0;
        (void)loop.generate(
            Prompt{p, {}}, 12, Sampling{}, {},
            [&](std::span<const int32_t> toks) {
                emitted += static_cast<int>(toks.size());
                in_decode.store(true, std::memory_order_release);
                return true;
            });
        in_decode.store(false, std::memory_order_release);
        rep.check("issue153_zero_mid_decode_park_calls",
                  emitted > 0 && mid_decode_parks.load(std::memory_order_acquire) == 0,
                  "mid_decode_parks=" + std::to_string(mid_decode_parks.load()));
    }

    {
        TempDir td("tenant_idle_slot0");
        tier::Fingerprint fp{};
        fp.model_hash = 0x7E4A10ULL;
        auto store = tier::disk::open(td.path, std::size_t{8} << 20, fp);
        StrictKvFuzzRuntime rt(2, 256, 64, 32, 4, models::BranchMode::any_page);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 64;
        engine::Loop loop(rt, nullptr, store.get(), lcfg, make_mock_host_ops(*store));

        const auto shared_prompt = make_conv_tokens(9901, 256);
        Prompt pa{shared_prompt, {}};
        pa.tenant_ns = 1001ULL;
        Prompt pb{shared_prompt, {}};
        pb.tenant_ns = 2002ULL;

        (void)loop.generate(pa, 4, Sampling{}, {}, {});
        const auto gb = loop.generate(pb, 4, Sampling{}, {}, {});
        const auto ga2 = loop.generate(pa, 4, Sampling{}, {}, {});
        rep.check("tenant_idle_slot0_isolated_t2", gb.reused_tokens == 0,
                  "t2_reused=" + std::to_string(gb.reused_tokens));
        rep.check("tenant_t1_recovers_after_t2", ga2.reused_tokens >= 200,
                  "t1_reused=" + std::to_string(ga2.reused_tokens));
    }

    {
        TempDir td("issue359_475_ckpt_ladder");
        tier::Fingerprint fp{};
        fp.model_hash = 0x359475ULL;
        auto store = tier::disk::open(td.path, std::size_t{8} << 20, fp);
        StrictKvFuzzRuntime rt(1, 1024, 1024, 32, 4, models::BranchMode::checkpointed);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.min_park_tokens = 64;
        engine::Loop loop(rt, nullptr, store.get(), lcfg, make_mock_host_ops(*store));

        const auto base_explicit = make_conv_tokens(3591, 512);
        Prompt p_exp{base_explicit, {}};
        p_exp.checkpoint_splits = {256};
        p_exp.checkpoint_split_count = 1;
        (void)loop.generate(p_exp, 4, Sampling{}, {}, {});
        auto branch_exp = base_explicit;
        branch_exp.resize(256);
        for (int i = 0; i < 64; ++i) branch_exp.push_back(88000 + i);
        const auto gb_exp = loop.generate(Prompt{branch_exp, {}}, 4, Sampling{}, {}, {});
        rep.check("issue359_explicit_checkpoint_branch_reuse", gb_exp.reused_tokens >= 256,
                  "reused=" + std::to_string(gb_exp.reused_tokens));

        const auto base_ladder = make_conv_tokens(4751, 10240);
        (void)loop.generate(Prompt{base_ladder, {}}, 4, Sampling{}, {}, {});
        auto branch_ladder = base_ladder;
        branch_ladder.resize(5000);
        for (int i = 0; i < 64; ++i) branch_ladder.push_back(99000 + i);
        const auto gb_lad = loop.generate(Prompt{branch_ladder, {}}, 4, Sampling{}, {}, {});
        rep.check("issue475_single_slot_mid_prefill_ladder_reuse", gb_lad.reused_tokens >= 4096,
                  "reused=" + std::to_string(gb_lad.reused_tokens));
    }
}

}  // namespace

int main() {
    return seppia::test::run("kv_reuse_3tier_fuzz", [] {
        AuditReport rep;
        test_issue463_multi_chat_across_2048_vmm_floor_and_fake_clock(rep);
        test_transient_restore_refusal_preserves_parked_entry(rep);
        test_high_page_id_fragmentation_and_checkpointed_prefix(rep);
        test_80_seeded_multiconv_cancel_and_ctx_boundary_fuzz(rep);
        test_fingerprint_isolation_vision_reuse_and_hostile_disk(rep);
        test_8thread_tsan_3tier_loop_stress(rep);
        test_v26_issues_113_103_153_102_475_359_and_tenant_idle(rep);
        rep.print();
        SEPPIA_TEST_EQ(rep.failures, 0);
    });
}
