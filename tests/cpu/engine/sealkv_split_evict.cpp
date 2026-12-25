#include "engine/kv_pool.h"
#include "engine/loop.h"
#include "engine/plan.h"
#include "models/common/model.h"
#include "seppia/kv.h"
#include "seppia/tier.h"
#include "test_support.h"
#include "tier/disk.h"
#include "tier/slab.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

std::vector<int32_t> make_tokens(int count, int32_t seed) {
    std::vector<int32_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out[static_cast<std::size_t>(i)] = seed + i;
    }
    return out;
}

class SealFakeRuntime final : public models::ModelRuntime {
  public:
    explicit SealFakeRuntime(models::BatchSpec spec, int max_ctx = 16384,
                             kv::Format fmt = kv::Format::seal4)
        : spec_(spec), max_ctx_(max_ctx), kv_format_(fmt) {
        cfg_ = ModelConfig::inkling2_mini();
        cfg_.vocab_size = 2048;
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x5E41BEEFULL; }
    std::string_view family_name() const noexcept override { return "seal_fake"; }
    std::string_view default_model_id() const noexcept override { return "seal-fake"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens) override {
        if (new_max_ctx_tokens > 0 && new_max_ctx_tokens < max_ctx_) max_ctx_ = new_max_ctx_tokens;
    }
    kv::Format kv_format() const noexcept override { return kv_format_; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1 || m == 4; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    models::BatchSpec batch_spec() const noexcept override { return spec_; }

    void init_batch_pool(const models::PoolConfig& cfg) override {
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        spec_.max_spec_verify_rows = cfg.max_spec_verify_rows;
        slot_state_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), {});
    }

    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t) override {}

    int grow_kv_pages(int target_pages, int = 0) override {
        const int cap = grow_kv_pages_cap > 0 ? std::min(spec_.max_kv_pages, grow_kv_pages_cap)
                                              : spec_.max_kv_pages;
        spec_.mapped_kv_pages = std::min(cap, std::max(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }

    int shrink_kv_pages(int target_pages, bool = false) override {
        spec_.mapped_kv_pages = std::max(0, std::min(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }

    void reset_state() override {
        for (auto& s : slot_state_) s = {};
    }

    void reset_slot(int32_t slot_id) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)] = {};
        }
    }

    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)].pages.assign(page_ids.begin(),
                                                                        page_ids.end());
        }
    }

    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}

    void copy_slot(models::SlotRef dst, models::SlotRef src) override {
        const int di = dst.kind == models::SlotKind::active ? dst.id : spec_.max_slots + dst.id;
        const int si = src.kind == models::SlotKind::active ? src.id : spec_.max_slots + src.id;
        slot_state_[static_cast<std::size_t>(di)] = slot_state_[static_cast<std::size_t>(si)];
    }

    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override {
        SEPPIA_TEST_EQ(dst_pages.size(), src_pages.size());
        ++copy_kv_calls;
        for (std::size_t i = 0; i < src_pages.size(); ++i) {
            copied_src_pages.push_back(src_pages[i]);
            copied_dst_pages.push_back(dst_pages[i]);
        }
    }

    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        if (prefill_delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(prefill_delay_us));
        }
        if (req.slot_id >= 0 && static_cast<std::size_t>(req.slot_id) < slot_state_.size()) {
            auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
            if (!req.tokens.empty()) {
                if (req.start_pos == 0) st.tag = req.tokens[0];
                st.pos = req.start_pos + static_cast<int>(req.tokens.size());
            }
        }
        return models::PrefillResult{
            .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
            .processed_tokens = static_cast<int>(req.tokens.size()),
            .cancelled = false,
        };
    }

    models::SlotSampleResult sample_slot_logits(int32_t slot_id, const models::SlotSampling&,
                                                const uint32_t*, int) override {
        const auto& st = slot_state_[static_cast<std::size_t>(slot_id)];
        const int32_t tok = (std::abs(st.tag) * 7 + st.pos) % 900 + 1;
        return models::SlotSampleResult{tok, models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        if (on_step_batch) on_step_batch(req);
        int prev = max_observed_active_slots.load(std::memory_order_relaxed);
        while (req.active_slots > prev &&
               !max_observed_active_slots.compare_exchange_weak(prev, req.active_slots,
                                                                std::memory_order_relaxed)) {
        }
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 0);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 0);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            auto& st = slot_state_[static_cast<std::size_t>(si.slot_id)];
            const int32_t next_tok = (std::abs(st.tag) * 7 + si.seq_tokens + 1) % 900 + 1;
            sampled_out_[static_cast<std::size_t>(si.offset_rows)] = next_tok;
            accepted_out_[static_cast<std::size_t>(b)] = 1;
            st.pos = si.seq_tokens + 2;
        }
        return models::BatchResult{
            .sampled_tokens = sampled_out_,
            .slot_accepted_tokens = accepted_out_,
            .slot_errors = errors_out_,
            .logprobs = {},
            .verified_taps_bf16_dev = nullptr,
            .tap_row_stride_elems = 0,
            .was_graph_capture = false,
        };
    }

    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logit_; }
    const float* run_step_eager(int) override { return &dummy_logit_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return &dummy_logit_; }

    bool supports_paged_solo_spec() const noexcept override { return enable_solo_spec; }

    models::SpecStats run_spec_decode(
        const float*, int start_pos, int max_new_tokens, const Sampling&, std::span<const int32_t>,
        draft::Drafter&, const std::function<bool(std::span<const int32_t>)>& on_tokens,
        CancelToken, std::span<const int32_t>, const models::SpecRoundHook* hook) override {
        models::SpecStats out{};
        if (!enable_solo_spec || max_new_tokens <= 0) return out;
        int pos = start_pos;
        if (hook && hook->before_round && !hook->before_round(pos, std::min(4, max_new_tokens))) {
            out.finish = FinishReason::ctx_limit;
            return out;
        }
        const std::array<int32_t, 1> tok{42};
        if (on_tokens) (void)on_tokens(tok);
        pos += 1;
        out.generated_tokens = 1;
        out.rounds = 1;
        out.finish = (max_new_tokens <= 1) ? FinishReason::length : FinishReason::stop;
        if (hook && hook->after_round) (void)hook->after_round(pos, tok);
        return out;
    }

    void copy_logits_to_host(const float*, std::span<float> out_host) const override {
        std::fill(out_host.begin(), out_host.end(), 0.0f);
        if (out_host.size() > 1) out_host[1] = 1.0f;
    }

    void clear_caches() override {}
    models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }

    int grow_kv_pages_cap = 0;
    int prefill_delay_us = 0;
    bool enable_solo_spec = false;
    int copy_kv_calls = 0;
    std::vector<int32_t> copied_src_pages;
    std::vector<int32_t> copied_dst_pages;
    std::function<void(const models::BatchRequest&)> on_step_batch;
    std::atomic<int> max_observed_active_slots{0};

  private:
    struct SlotState {
        int32_t tag = 0;
        int pos = 0;
        std::vector<int32_t> pages;
    };

    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    models::BatchSpec spec_{};
    int max_ctx_ = 16384;
    kv::Format kv_format_ = kv::Format::seal4;
    std::vector<int> widths_{1, 4};
    float dummy_logit_ = 0.0f;
    std::vector<SlotState> slot_state_;
    std::vector<int32_t> sampled_out_;
    std::vector<int> accepted_out_;
    std::vector<models::SlotError> errors_out_;
};

class HostAndDiskTierStore final : public tier::Store {
  public:
    static constexpr uint64_t k_spill_bit = uint64_t{1} << 63;

    HostAndDiskTierStore(std::size_t host_budget_bytes, std::unique_ptr<tier::Store> disk_store)
        : buf_(host_budget_bytes), slab_(host_budget_bytes), disk_(std::move(disk_store)) {}

    tier::Kind kind() const noexcept override {
        return disk_ ? tier::Kind::host_and_disk : tier::Kind::host_ram;
    }

    std::optional<tier::PrefixMatch> find_prefix(
        std::span<const int32_t> prompt, int min_tokens, uint64_t tenant_ns = 0,
        std::span<const tier::ImageDigest> images = {}) const override {
        std::lock_guard lock(mu_);
        auto best = slab_.find_prefix(prompt, min_tokens, tenant_ns, images);
        if (disk_) {
            if (auto d = disk_->find_prefix(prompt, min_tokens, tenant_ns, images)) {
                d->id |= k_spill_bit;
                if (!best || d->matched_tokens > best->matched_tokens) best = d;
            }
        }
        return best;
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        if ((id & k_spill_bit) != 0) {
            if (!disk_) return nullptr;
            auto m = disk_->meta(id & ~k_spill_bit);
            if (!m) return nullptr;
            auto tagged = std::make_shared<tier::Meta>(*m);
            tagged->id = id;
            return tagged;
        }
        return slab_.meta(id);
    }

    std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        return std::nullopt;
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }

    std::optional<uint64_t> park_bytes(tier::Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        std::lock_guard lock(mu_);
        const uint64_t host_prot = (protected_id & k_spill_bit) != 0 ? 0 : protected_id;
        const uint64_t disk_prot =
            (protected_id & k_spill_bit) != 0 ? (protected_id & ~k_spill_bit) : 0;
        std::vector<tier::SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, blob.size(), &evicted, host_prot);
        spill_locked(evicted, disk_prot);
        if (!alloc) {
            if (disk_) {
                if (auto did = disk_->park_bytes(std::move(entry), blob, disk_prot)) {
                    return *did | k_spill_bit;
                }
            }
            return std::nullopt;
        }
        if (!blob.empty()) std::memcpy(buf_.data() + alloc->offset_bytes, blob.data(), blob.size());
        return alloc->id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        if ((id & k_spill_bit) != 0) {
            if (!disk_) return false;
            const uint64_t did = id & ~k_spill_bit;
            const auto dmeta = disk_->meta(did);
            if (!dmeta || out_blob.size() != dmeta->payload_bytes) return false;
            if (!disk_->restore_bytes(did, out_blob)) return false;
            return true;
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc || alloc->payload_bytes != out_blob.size()) return false;
        if (!out_blob.empty()) {
            std::memcpy(out_blob.data(), buf_.data() + alloc->offset_bytes, out_blob.size());
        }
        slab_.touch(id);
        return true;
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        if ((id & k_spill_bit) != 0) {
            if (disk_) disk_->remove(id & ~k_spill_bit);
            return;
        }
        (void)slab_.free(id);
    }

    void clear(tier::TierMask mask = tier::TierMask::all) override {
        std::lock_guard lock(mu_);
        if (tier::has_tier(mask, tier::TierMask::l2_ram)) (void)slab_.clear();
        if (disk_ && tier::has_tier(mask, tier::TierMask::l3_disk)) disk_->clear(mask);
    }

    tier::Stats stats() const override {
        std::lock_guard lock(mu_);
        tier::Stats s{};
        s.host = slab_.usage();
        if (disk_) s.disk = disk_->stats().disk;
        return s;
    }

    std::vector<std::shared_ptr<const tier::Meta>> list_entries() const override {
        std::lock_guard lock(mu_);
        std::vector<std::shared_ptr<const tier::Meta>> out;
        for (const tier::SlabAllocation& a : slab_.list_mru()) {
            if (a.meta) out.push_back(a.meta);
        }
        if (disk_) {
            for (const auto& m : disk_->list_entries()) {
                if (!m) continue;
                auto tagged = std::make_shared<tier::Meta>(*m);
                tagged->id |= k_spill_bit;
                out.push_back(std::move(tagged));
            }
        }
        return out;
    }

    std::size_t flush_to_disk() override {
        std::lock_guard lock(mu_);
        if (!disk_) return 0;
        std::size_t count = 0;
        for (const tier::SlabAllocation& a : slab_.list_mru()) {
            if (!a.meta) continue;
            const std::span<const std::byte> slice(buf_.data() + a.offset_bytes, a.payload_bytes);
            if (disk_->park_bytes(a.meta->entry, slice).has_value()) ++count;
        }
        return count;
    }

  private:
    void spill_locked(const std::vector<tier::SlabEvicted>& evicted, uint64_t disk_prot) {
        if (!disk_) return;
        for (const tier::SlabEvicted& ev : evicted) {
            if (ev.superseded || !ev.meta) continue;
            const std::span<const std::byte> slice(buf_.data() + ev.offset_bytes, ev.payload_bytes);
            (void)disk_->park_bytes(ev.meta->entry, slice, disk_prot);
        }
    }

    mutable std::mutex mu_;
    std::vector<std::byte> buf_;
    tier::Slab slab_;
    std::unique_ptr<tier::Store> disk_;
};

engine::LoopHostOps make_host_tier_ops(HostAndDiskTierStore& store, std::atomic<int>& park_calls,
                                       std::atomic<int>& restore_calls) {
    engine::LoopHostOps ops{};
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> page_ids,
                         std::optional<models::SlotRef>, uint64_t protected_id,
                         uint64_t& out_id) -> bool {
        park_calls.fetch_add(1, std::memory_order_relaxed);
        std::vector<std::byte> blob(page_ids.size() * std::size_t{64}, std::byte{0x5A});
        auto id = store.park_bytes(entry, blob, protected_id);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> page_ids,
                                      std::optional<models::SlotRef>,
                                      std::vector<std::byte>& out_blob) -> bool {
        park_calls.fetch_add(1, std::memory_order_relaxed);
        out_blob.assign(page_ids.size() * std::size_t{64}, std::byte{0x5A});
        return true;
    };
    ops.restore_pages = [&](uint64_t store_id, std::span<const int32_t> page_ids,
                            std::optional<models::SlotRef>, CancelToken) -> bool {
        restore_calls.fetch_add(1, std::memory_order_relaxed);
        std::vector<std::byte> blob(page_ids.size() * std::size_t{64});
        return store.restore_bytes(store_id, blob);
    };
    return ops;
}

void test_short_prompt_sealkv_preserves_pin() {
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal2}) {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 2;
        cfg.reserved_max_pages = 40;
        cfg.mapped_pages = 40;
        cfg.grow_step_pages = 16;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = fmt;
        KvPool pool(cfg);

        const auto short_a = make_tokens(160, 100);
        const auto short_b = make_tokens(160, 2000);
        SEPPIA_TEST_CHECK(static_cast<int>(short_a.size()) <= kv::k_seal_eff_tail_tokens);

        const int32_t s0 = pool.admit_slot(1, {}, 10, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, short_a);
        const auto ck_a = pool.attach_checkpoint(s0, short_a, {}, false, true);
        SEPPIA_TEST_CHECK(ck_a.checkpoint_slot >= 0);
        SEPPIA_TEST_EQ(ck_a.tail_dst_pages.size(), std::size_t{10});
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 10);
        SEPPIA_TEST_EQ(pool.stats().evictable_unpinned_pages(), 0);

        const int32_t s1 = pool.admit_slot(2, {}, 10, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, short_b);
        const auto ck_b = pool.attach_checkpoint(s1, short_b, {}, false, false);
        SEPPIA_TEST_CHECK(ck_b.checkpoint_slot >= 0);
        pool.release_slot(s1);

        SEPPIA_TEST_EQ(pool.stats().free_pages, 10);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 10);
        SEPPIA_TEST_EQ(pool.stats().evictable_unpinned_pages(), 10);

        std::vector<int32_t> extra;
        SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s0, 15, extra, KvEvictPolicy::unpinned));
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(short_b, {}, 0), -1);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(short_a, {}, 0), ck_a.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 10);
        SEPPIA_TEST_EQ(pool.stats().evictable_unpinned_pages(), 0);

        SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s0, 5, extra, KvEvictPolicy::unpinned));
        SEPPIA_TEST_EQ(pool.stats().free_pages, 0);
        SEPPIA_TEST_CHECK(!pool.reserve_slot_pages(s0, 5, extra, KvEvictPolicy::unpinned));
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(short_a, {}, 0), ck_a.checkpoint_slot);

        SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s0, 5, extra, KvEvictPolicy::all));
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(short_a, {}, 0), -1);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 0);
        pool.release_slot(s0);
        pool.verify_invariants();

        const int32_t s2 = pool.admit_slot(3, {}, 10, 0);
        SEPPIA_TEST_CHECK(s2 >= 0);
        const auto ck_a2 = pool.attach_checkpoint(s2, short_a, {}, false, true);
        SEPPIA_TEST_CHECK(ck_a2.checkpoint_slot >= 0);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 10);
        pool.release_slot(s2);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 0);
        SEPPIA_TEST_EQ(pool.stats().evictable_unpinned_pages(), 10);
        pool.verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 32,
                                     .checkpoint_slots = 2};
        SealFakeRuntime runtime(spec, 4096, kv::Format::seal4);
        runtime.init_batch_pool({2, 256, 32, 2, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        const auto short_prompt = make_tokens(161, 500);
        const GenerateStats st1 = loop.generate(Prompt{.ids = short_prompt}, 256,
                                                Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(st1.generated_tokens, 256);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().evictions, uint64_t{0});
        const std::span<const int32_t> short_prefix(short_prompt.data(), 160);
        SEPPIA_TEST_CHECK(loop.kv_pool().find_checkpoint_slot(short_prefix, {}, 0) >= 0);

        auto follow = short_prompt;
        follow.push_back(999);
        const GenerateStats st2 = loop.generate(Prompt{.ids = follow}, 8,
                                                Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st2.reused_tokens, 160);
        SEPPIA_TEST_EQ(st2.reuse, ReuseMode::checkpoint);
        loop.kv_pool().verify_invariants();
    }
}

void test_multi_split_sealkv_with_host_disk_tier() {
    auto make_fingerprint = [] {
        tier::Fingerprint fp{};
        fp.model_hash = 0x5E41BEEFULL;
        fp.kv_format = kv::Format::seal4;
        fp.kv_page_tokens = 16;
        return fp;
    };

    {
        test::TempDir tmp("sealkv_multisplit_grow");
        auto disk = tier::disk::open(tmp.path(), std::size_t{32} << 20, make_fingerprint());
        HostAndDiskTierStore store(std::size_t{4} << 20, std::move(disk));
        std::atomic<int> park_calls{0};
        std::atomic<int> restore_calls{0};

        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 1,
                                     .recommended_max_slots = 1,
                                     .max_kv_pages = 2048,
                                     .mapped_kv_pages = 64,
                                     .checkpoint_slots = 3};
        SealFakeRuntime runtime(spec, 16384, kv::Format::seal4);
        runtime.init_batch_pool({1, 2048, 64, 3, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 4096;
        cfg.min_park_tokens = 256;
        engine::Loop loop(runtime, nullptr, &store, cfg,
                          make_host_tier_ops(store, park_calls, restore_calls));

        const auto prompt = make_tokens(9225, 1000);
        Prompt p{.ids = prompt};
        p.checkpoint_splits = {9152, 9216, 0, 0};
        p.checkpoint_split_count = 2;

        const GenerateStats st1 = loop.generate(p, 320, Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(st1.generated_tokens, 320);
        const std::span<const int32_t> ids(prompt);
        SEPPIA_TEST_CHECK(loop.kv_pool().find_checkpoint_slot(ids.first(9152), {}, 0) >= 0);
        SEPPIA_TEST_CHECK(loop.kv_pool().find_checkpoint_slot(ids.first(9216), {}, 0) >= 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().evictions, uint64_t{0});
        SEPPIA_TEST_EQ(park_calls.load(std::memory_order_relaxed), 0);

        std::vector<int32_t> q2(prompt.begin(), prompt.begin() + 9152);
        for (int i = 0; i < 40; ++i) q2.push_back(90000 + i);
        const GenerateStats st2 = loop.generate(Prompt{.ids = q2}, 16,
                                                Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st2.reused_tokens, 9152);
        SEPPIA_TEST_EQ(st2.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(restore_calls.load(std::memory_order_relaxed), 0);
        loop.kv_pool().verify_invariants();
    }

    {
        test::TempDir tmp("sealkv_multisplit_vram_cap");
        auto disk = tier::disk::open(tmp.path(), std::size_t{32} << 20, make_fingerprint());
        HostAndDiskTierStore store(std::size_t{1} << 20, std::move(disk));
        std::atomic<int> park_calls{0};
        std::atomic<int> restore_calls{0};

        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 1,
                                     .recommended_max_slots = 1,
                                     .max_kv_pages = 2048,
                                     .mapped_kv_pages = 64,
                                     .checkpoint_slots = 3};
        SealFakeRuntime runtime(spec, 16384, kv::Format::seal4);
        runtime.grow_kv_pages_cap = 625;
        runtime.init_batch_pool({1, 2048, 64, 3, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 4096;
        cfg.min_park_tokens = 256;
        engine::Loop loop(runtime, nullptr, &store, cfg,
                          make_host_tier_ops(store, park_calls, restore_calls));

        const auto prompt = make_tokens(9225, 3000);
        Prompt p{.ids = prompt};
        p.checkpoint_splits = {9152, 9216, 0, 0};
        p.checkpoint_split_count = 2;

        const GenerateStats st1 = loop.generate(p, 320, Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(st1.generated_tokens, 320);
        SEPPIA_TEST_CHECK(park_calls.load(std::memory_order_relaxed) >= 1);
        const std::span<const int32_t> ids(prompt);
        SEPPIA_TEST_CHECK(loop.kv_pool().find_checkpoint_slot(ids.first(9216), {}, 0) >= 0);

        std::vector<int32_t> q2(prompt.begin(), prompt.begin() + 9152);
        for (int i = 0; i < 40; ++i) q2.push_back(91000 + i);
        const GenerateStats st2 = loop.generate(Prompt{.ids = q2}, 16,
                                                Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st2.finish, FinishReason::length);
        SEPPIA_TEST_EQ(st2.reused_tokens, 9152);
        SEPPIA_TEST_EQ(st2.reuse, ReuseMode::parked);
        SEPPIA_TEST_CHECK(restore_calls.load(std::memory_order_relaxed) >= 1);
        loop.kv_pool().verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 2;
        cfg.reserved_max_pages = 256;
        cfg.mapped_pages = 100;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::seal4;
        KvPool pool(cfg);

        const auto prompt = make_tokens(1024, 5000);
        const int32_t s0 = pool.admit_slot(1, {}, 64, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, prompt);
        const auto ck1 = pool.attach_checkpoint(s0, std::span<const int32_t>(prompt.data(), 512),
                                                {}, false, false);
        const auto ck2 = pool.attach_checkpoint(s0, prompt, {}, false, false);
        SEPPIA_TEST_CHECK(ck1.checkpoint_slot >= 0 && ck2.checkpoint_slot >= 0);

        const KvPoolStats st = pool.stats();
        SEPPIA_TEST_EQ(st.free_pages, 6);
        SEPPIA_TEST_EQ(st.active_pinned_checkpoint_pages, 30);
        SEPPIA_TEST_EQ(st.evictable_unpinned_pages(), 0);
        SEPPIA_TEST_CHECK(!plan::can_admit(st, 16, 256));

        KvPoolStats without_pin = st;
        without_pin.active_pinned_checkpoint_pages = 0;
        SEPPIA_TEST_CHECK(plan::can_admit(without_pin, 16, 256));

        pool.release_slot(s0);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 0);
        SEPPIA_TEST_EQ(pool.stats().evictable_unpinned_pages(), 79);
        pool.verify_invariants();
    }
}

void test_post_attach_radix_split_under_active_pressure() {
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal2}) {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 200;
        cfg.mapped_pages = 200;
        cfg.grow_step_pages = 32;
        cfg.checkpoint_slots = 5;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = fmt;
        KvPool pool(cfg);

        const auto p0 = make_tokens(1024, 1000);
        const int32_t s0 = pool.admit_slot(1, {}, 64, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, p0);
        const auto ck_s0_1024 = pool.attach_checkpoint(s0, p0, {}, false, false);
        SEPPIA_TEST_CHECK(ck_s0_1024.checkpoint_slot >= 0);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 15);

        std::vector<int32_t> p1(p0.begin(), p0.begin() + 512);
        for (int i = 0; i < 384; ++i) p1.push_back(50000 + i);
        const int32_t s1 = pool.admit_slot(2, {}, 56, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, p1);

        const auto ck_shared_640 = pool.attach_checkpoint(
            s1, std::span<const int32_t>(p1.data(), 640), {}, false, false);
        const auto ck_s1_800 = pool.attach_checkpoint(
            s1, std::span<const int32_t>(p1.data(), 800), {}, false, false);
        const auto ck_s0_800 = pool.attach_checkpoint(
            s0, std::span<const int32_t>(p0.data(), 800), {}, false, false);
        SEPPIA_TEST_CHECK(ck_shared_640.checkpoint_slot >= 0);
        SEPPIA_TEST_CHECK(ck_s1_800.checkpoint_slot >= 0);
        SEPPIA_TEST_CHECK(ck_s0_800.checkpoint_slot >= 0);

        const auto p_idle = make_tokens(512, 90000);
        const int32_t s_idle = pool.admit_slot(3, {}, 32, 0);
        SEPPIA_TEST_CHECK(s_idle >= 0);
        (void)pool.seal_pages(s_idle, p_idle);
        const auto ck_idle = pool.attach_checkpoint(s_idle, p_idle, {}, false, false);
        SEPPIA_TEST_CHECK(ck_idle.checkpoint_slot >= 0);
        pool.release_slot(s_idle);

        pool.verify_invariants();
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 60);

        const int drain_free = pool.stats().free_pages;
        std::vector<int32_t> extra;
        if (drain_free > 0) {
            SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s0, drain_free, extra, KvEvictPolicy::none));
        }
        SEPPIA_TEST_EQ(pool.stats().free_pages, 0);

        const int evictable = pool.stats().evictable_unpinned_pages();
        SEPPIA_TEST_CHECK(evictable >= 15);
        SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s0, evictable, extra, KvEvictPolicy::unpinned));
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(p_idle, {}, 0), -1);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(p0, {}, 0), ck_s0_1024.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(std::span<const int32_t>(p0.data(), 800), {}, 0),
                       ck_s0_800.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(std::span<const int32_t>(p1.data(), 640), {}, 0),
                       ck_shared_640.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(std::span<const int32_t>(p1.data(), 800), {}, 0),
                       ck_s1_800.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.stats().free_pages, 0);
        SEPPIA_TEST_EQ(pool.stats().evictable_unpinned_pages(), 0);
        SEPPIA_TEST_CHECK(!pool.reserve_slot_pages(s0, 1, extra, KvEvictPolicy::unpinned));

        pool.release_slot(s1);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 45);
        SEPPIA_TEST_CHECK(pool.stats().evictable_unpinned_pages() >= 15);
        const int free_after_s1 = pool.stats().free_pages;
        if (free_after_s1 > 0) {
            SEPPIA_TEST_CHECK(
                pool.reserve_slot_pages(s0, free_after_s1, extra, KvEvictPolicy::none));
        }
        SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s0, 15, extra, KvEvictPolicy::unpinned));
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(std::span<const int32_t>(p1.data(), 800), {}, 0),
                       -1);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(p0, {}, 0), ck_s0_1024.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(std::span<const int32_t>(p0.data(), 800), {}, 0),
                       ck_s0_800.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(std::span<const int32_t>(p1.data(), 640), {}, 0),
                       ck_shared_640.checkpoint_slot);

        const KvCowResult cow = pool.cow_page(s0, 34, KvEvictPolicy::all);
        SEPPIA_TEST_CHECK(cow.is_ok && cow.is_copied);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 15);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(std::span<const int32_t>(p1.data(), 640), {}, 0),
                       ck_shared_640.checkpoint_slot);

        pool.release_slot(s0);
        SEPPIA_TEST_EQ(pool.stats().active_pinned_checkpoint_pages, 0);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 256;
        cfg.mapped_pages = 256;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::seal4;
        KvPool pool(cfg);

        const auto active_split_prompt = make_tokens(512, 100);
        const auto idle_newer_prompt = make_tokens(512, 5000);
        const auto incoming_prompt = make_tokens(512, 9000);

        const int32_t s0 = pool.admit_slot(1, {}, 32, 0);
        SEPPIA_TEST_CHECK(s0 >= 0);
        (void)pool.seal_pages(s0, active_split_prompt);
        const auto ck0 = pool.attach_checkpoint(s0, active_split_prompt, {}, false, false);
        SEPPIA_TEST_CHECK(ck0.checkpoint_slot >= 0);

        const int32_t s1 = pool.admit_slot(2, {}, 32, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, idle_newer_prompt);
        const auto ck1 = pool.attach_checkpoint(s1, idle_newer_prompt, {}, false, false);
        SEPPIA_TEST_CHECK(ck1.checkpoint_slot >= 0);
        pool.release_slot(s1);

        const int32_t s2 = pool.admit_slot(3, {}, 32, 0);
        SEPPIA_TEST_CHECK(s2 >= 0);
        (void)pool.seal_pages(s2, incoming_prompt);
        const auto ck2 = pool.attach_checkpoint(s2, incoming_prompt, {}, false, false);
        SEPPIA_TEST_CHECK(ck2.checkpoint_slot >= 0);
        SEPPIA_TEST_CHECK(ck2.evicted.has_value());
        SEPPIA_TEST_EQ(ck2.evicted->checkpoint_slot, ck1.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.find_checkpoint_slot(active_split_prompt, {}, 0), ck0.checkpoint_slot);

        pool.release_slot(s2);
        pool.release_slot(s0);
        pool.verify_invariants();
    }
}

void test_concurrent_c4_8thread_hard_cap_tsan() {
    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 260;
        cfg.mapped_pages = 260;
        cfg.grow_step_pages = 32;
        cfg.checkpoint_slots = 6;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::seal4;
        KvPool pool(cfg);

        const auto shared_sys = make_tokens(512, 10000);
        constexpr int k_threads = 8;
        constexpr int k_iters = 40;
        std::barrier start_gate(k_threads);
        std::atomic<int> completed_admits{0};
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);

        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                std::mt19937 rng(static_cast<uint32_t>(0xC0FFEEu + t * 97u));
                start_gate.arrive_and_wait();
                try {
                    for (int it = 0; it < k_iters; ++it) {
                        std::vector<int32_t> prompt;
                        const bool is_short = ((t + it) % 3 == 0);
                        if (is_short) {
                            prompt = make_tokens(160, 1000 + t * 500 + (it % 4) * 32);
                        } else {
                            prompt = shared_sys;
                            const int extra_len = ((t + it) % 2 == 0) ? 256 : 512;
                            const int32_t branch_seed = 40000 + t * 1000 + (it % 3) * 100;
                            for (int i = 0; i < extra_len; ++i) prompt.push_back(branch_seed + i);
                        }

                        const KvMatchResult m = pool.match_prefix(prompt);
                        const int need_pages = static_cast<int>(prompt.size()) / 16 -
                                               static_cast<int>(m.page_ids.size()) -
                                               static_cast<int>(m.checkpoint_tail_pages.size());
                        const int extra_pages = std::max(0, need_pages);
                        const uint64_t req_id =
                            static_cast<uint64_t>(t * 10000 + it + 1);
                        int32_t sid = pool.admit_slot(req_id, m, extra_pages, 0, -1,
                                                      KvEvictPolicy::unpinned);
                        if (sid < 0) {
                            sid = pool.admit_slot(req_id, m, extra_pages, 0, -1,
                                                  KvEvictPolicy::all);
                        }
                        if (sid < 0) {
                            (void)pool.stats();
                            std::this_thread::yield();
                            continue;
                        }
                        completed_admits.fetch_add(1, std::memory_order_relaxed);
                        (void)pool.seal_pages(sid, prompt);

                        if (is_short) {
                            (void)pool.attach_checkpoint(sid, prompt, {}, false, true,
                                                         KvEvictPolicy::unpinned);
                        } else {
                            (void)pool.attach_checkpoint(
                                sid, std::span<const int32_t>(prompt.data(), 512), {}, false, false,
                                KvEvictPolicy::unpinned);
                            (void)pool.attach_checkpoint(sid, prompt, {}, false, false,
                                                         KvEvictPolicy::all);
                        }

                        const KvPoolStats ks = pool.stats();
                        if (ks.active_pinned_checkpoint_pages < 0 ||
                            ks.active_pinned_checkpoint_pages > ks.cached_unpinned_pages) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }

                        std::vector<int32_t> alloc_pages;
                        if (!pool.reserve_slot_pages(sid, 4, alloc_pages,
                                                     KvEvictPolicy::unpinned)) {
                            (void)pool.reserve_slot_pages(sid, 4, alloc_pages, KvEvictPolicy::all);
                        }
                        if ((rng() & 3u) == 0u && !is_short) {
                            (void)pool.cow_page(sid, 10, KvEvictPolicy::unpinned);
                        }
                        (void)pool.find_checkpoint_slot(prompt, {}, 0);
                        pool.release_slot(sid);
                    }
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& w : workers) w.join();

        SEPPIA_TEST_EQ(failures.load(std::memory_order_relaxed), 0);
        SEPPIA_TEST_CHECK(completed_admits.load(std::memory_order_relaxed) >= k_threads * 10);
        const KvPoolStats end_stats = pool.stats();
        SEPPIA_TEST_EQ(end_stats.active_slots, 0);
        SEPPIA_TEST_EQ(end_stats.active_pages, 0);
        SEPPIA_TEST_EQ(end_stats.active_pinned_checkpoint_pages, 0);
        pool.verify_invariants();
    }

    {
        test::TempDir tmp("sealkv_c4_8t_hard_cap");
        tier::Fingerprint fp{};
        fp.model_hash = 0x5E41BEEFULL;
        fp.kv_format = kv::Format::seal4;
        fp.kv_page_tokens = 16;
        auto disk = tier::disk::open(tmp.path(), std::size_t{32} << 20, fp);
        HostAndDiskTierStore store(std::size_t{2} << 20, std::move(disk));
        std::atomic<int> park_calls{0};
        std::atomic<int> restore_calls{0};

        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 512,
                                     .mapped_kv_pages = 128,
                                     .checkpoint_slots = 4};
        SealFakeRuntime runtime(spec, 4096, kv::Format::seal4);
        runtime.grow_kv_pages_cap = 260;
        runtime.init_batch_pool({4, 512, 128, 4, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        cfg.min_park_tokens = 128;
        engine::Loop loop(runtime, nullptr, &store, cfg,
                          make_host_tier_ops(store, park_calls, restore_calls));
        std::atomic<bool> saw_batch_ready{false};
        runtime.on_step_batch = [&](const models::BatchRequest& req) {
            if (saw_batch_ready.load(std::memory_order_acquire)) return;
            if (req.active_slots >= 2) {
                saw_batch_ready.store(true, std::memory_order_release);
                return;
            }
            while (loop.waiting_requests() < 2) std::this_thread::yield();
            saw_batch_ready.store(true, std::memory_order_release);
        };

        const auto shared_sys = make_tokens(512, 20000);
        constexpr int k_clients = 8;
        constexpr int k_reqs_per_client = 3;
        std::barrier start_gate(k_clients);
        std::atomic<int> ok_count{0};
        std::atomic<int> fail_count{0};
        std::vector<std::thread> clients;
        clients.reserve(k_clients);

        for (int c = 0; c < k_clients; ++c) {
            clients.emplace_back([&, c] {
                start_gate.arrive_and_wait();
                for (int r = 0; r < k_reqs_per_client; ++r) {
                    try {
                        std::vector<int32_t> ids;
                        Prompt p{};
                        if ((c + r) % 3 == 0) {
                            ids = make_tokens(161, 3000 + c * 200 + r * 32);
                            p.ids = ids;
                        } else {
                            ids = shared_sys;
                            for (int i = 0; i < 272; ++i) {
                                ids.push_back(70000 + c * 500 + r * 100 + i);
                            }
                            p.ids = ids;
                            p.checkpoint_splits = {512, 768, 0, 0};
                            p.checkpoint_split_count = 2;
                        }
                        const GenerateStats st = loop.generate(
                            p, 48, Sampling{.temperature = 0.0f}, {},
                            [](std::span<const int32_t>) { return true; });
                        if (st.finish == FinishReason::length && st.generated_tokens == 48) {
                            ok_count.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            fail_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    } catch (...) {
                        fail_count.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : clients) th.join();

        SEPPIA_TEST_EQ(fail_count.load(std::memory_order_relaxed), 0);
        SEPPIA_TEST_EQ(ok_count.load(std::memory_order_relaxed), k_clients * k_reqs_per_client);
        SEPPIA_TEST_CHECK(runtime.max_observed_active_slots.load(std::memory_order_relaxed) >= 2);
        loop.stop();
        const KvPoolStats end_stats = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(end_stats.active_slots, 0);
        SEPPIA_TEST_EQ(end_stats.active_pages, 0);
        SEPPIA_TEST_EQ(end_stats.active_pinned_checkpoint_pages, 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_evict_cached_above_preserves_active_pinned_seal_checkpoint() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 64;
    cfg.mapped_pages = 64;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 4;
    cfg.branch_mode = models::BranchMode::checkpointed;
    cfg.kv_format = kv::Format::seal4;
    KvPool pool(cfg);

    const int32_t dummy = pool.admit_slot(1, {}, 20, 0);
    SEPPIA_TEST_CHECK(dummy >= 0);

    const auto p288 = make_tokens(288, 1000);
    const int32_t s0 = pool.admit_slot(2, {}, 18, 0);
    SEPPIA_TEST_CHECK(s0 >= 0);
    const KvSealResult sealed = pool.seal_pages(s0, p288);
    SEPPIA_TEST_CHECK(sealed.newly_sealed_pages > 0);
    pool.release_slot(s0);

    SEPPIA_TEST_EQ(pool.page_refcount(20), 0);
    SEPPIA_TEST_EQ(pool.page_refcount(21), 0);

    const int32_t s1 = pool.admit_slot(3, {}, 18, 0);
    SEPPIA_TEST_CHECK(s1 >= 0);
    const KvCheckpointResult ckpt =
        pool.attach_checkpoint(s1, p288, {}, false, true, KvEvictPolicy::all);
    SEPPIA_TEST_CHECK(ckpt.checkpoint_slot >= 0 && ckpt.is_newly_attached);

    (void)pool.evict_cached_above(20);
    SEPPIA_TEST_EQ(pool.find_checkpoint_slot(p288, {}, 0), ckpt.checkpoint_slot);
    pool.verify_invariants();

    pool.release_slot(s1);
    (void)pool.evict_cached_above(20);
    SEPPIA_TEST_EQ(pool.find_checkpoint_slot(p288, {}, 0), -1);
    pool.release_slot(dummy);
    pool.verify_invariants();
}

void test_attach_seal_checkpoint_does_not_evict_own_sealed_node() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 36;
    cfg.mapped_pages = 36;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 4;
    cfg.branch_mode = models::BranchMode::checkpointed;
    cfg.kv_format = kv::Format::seal4;
    KvPool pool(cfg);

    const auto p288 = make_tokens(288, 5000);
    const int32_t s0 = pool.admit_slot(1, {}, 18, 0);
    SEPPIA_TEST_CHECK(s0 >= 0);
    SEPPIA_TEST_CHECK(pool.seal_pages(s0, p288).newly_sealed_pages > 0);
    pool.release_slot(s0);

    const int32_t s1 = pool.admit_slot(2, {}, 18, 0);
    const int32_t s2 = pool.admit_slot(3, {}, 14, 0);
    SEPPIA_TEST_CHECK(s1 >= 0 && s2 >= 0);

    const KvCheckpointResult tight =
        pool.attach_checkpoint(s1, p288, {}, false, true, KvEvictPolicy::all);
    SEPPIA_TEST_CHECK(tight.checkpoint_slot < 0);
    pool.verify_invariants();

    pool.release_slot(s2);
    const KvCheckpointResult ok =
        pool.attach_checkpoint(s1, p288, {}, false, true, KvEvictPolicy::all);
    SEPPIA_TEST_CHECK(ok.checkpoint_slot >= 0 && ok.is_newly_attached);
    pool.verify_invariants();

    pool.release_slot(s1);
    pool.verify_invariants();
}

void test_tier_attach_detach_ghost_and_stale_id_protection() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 32;
    cfg.mapped_pages = 32;
    cfg.grow_step_pages = 16;
    cfg.isolation = tier::CacheIsolation::tenant;
    KvPool pool(cfg);

    const auto p_a = make_tokens(32, 100);
    const auto p_b = make_tokens(32, 200);
    const auto p_c = make_tokens(32, 300);

    const int32_t s0 = pool.admit_slot(1, {}, 2, 1);
    SEPPIA_TEST_CHECK(s0 >= 0);
    (void)pool.seal_pages(s0, p_a);
    pool.release_slot(s0);

    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p_a, {}, 1, 10));
    SEPPIA_TEST_CHECK(pool.recent_unparked_branches(16).empty());
    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p_b, {}, 1, 10));
    SEPPIA_TEST_EQ(pool.find_tier_entry_id(p_a, {}, 1), uint64_t{0});
    SEPPIA_TEST_EQ(pool.find_tier_entry_id(p_b, {}, 1), uint64_t{10});
    SEPPIA_TEST_EQ(pool.recent_unparked_branches(16).size(), std::size_t{1});

    pool.detach_tier_entry(20);
    SEPPIA_TEST_CHECK(!pool.attach_tier_entry(p_c, {}, 1, 20));
    SEPPIA_TEST_EQ(pool.find_tier_entry_id(p_c, {}, 1), uint64_t{0});

    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p_c, {}, 1, 30));
    SEPPIA_TEST_CHECK(!pool.attach_tier_entry(p_c, {}, 1, 25));
    SEPPIA_TEST_EQ(pool.find_tier_entry_id(p_c, {}, 1), uint64_t{30});
    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p_c, {}, 1, 31));
    SEPPIA_TEST_EQ(pool.find_tier_entry_id(p_c, {}, 1), uint64_t{31});
    pool.verify_invariants();
}

void test_soak_evict_heap_and_freed_pages_bounded() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 32;
    cfg.mapped_pages = 32;
    cfg.grow_step_pages = 16;
    KvPool pool(cfg);

    for (int i = 0; i < 300; ++i) {
        const auto toks = make_tokens(32, 10000 + i * 64);
        const int32_t sid = pool.admit_slot(static_cast<uint64_t>(i + 1), {}, 2, 0);
        SEPPIA_TEST_CHECK(sid >= 0);
        (void)pool.seal_pages(sid, toks);
        pool.release_slot(sid);
        (void)pool.evict_cached_above(0);
        SEPPIA_TEST_EQ(pool.shrink_mapped(0), 0);
        SEPPIA_TEST_EQ(pool.grow_mapped(32), 32);
    }

    const KvPoolStats st = pool.stats();
    SEPPIA_TEST_CHECK(pool.evict_heap_size() <=
                      2 * static_cast<std::size_t>(st.radix_nodes) + std::size_t{64});
    SEPPIA_TEST_CHECK(pool.freed_pages_size() <= static_cast<std::size_t>(cfg.reserved_max_pages));
    const auto freed = pool.take_freed_pages();
    SEPPIA_TEST_CHECK(freed.size() <= static_cast<std::size_t>(cfg.reserved_max_pages));
    SEPPIA_TEST_EQ(pool.freed_pages_size(), std::size_t{0});
    pool.verify_invariants();
}

void test_issue589_sealkv_checkpoint_gates_reuse_and_disk_flush() {
    auto make_fingerprint = [] {
        tier::Fingerprint fp{};
        fp.model_hash = 0x5E41BEEFULL;
        fp.kv_format = kv::Format::seal4;
        fp.kv_page_tokens = 16;
        return fp;
    };
    const auto prompt = make_tokens(1029, 4200);
    const int aligned_prompt = (static_cast<int>(prompt.size()) / 16) * 16;

    for (const int ckpt_slots : {0, 1}) {
        test::TempDir tmp(ckpt_slots == 0 ? "sealkv_issue589_ckpt0" : "sealkv_issue589_ckpt1");
        auto disk = tier::disk::open(tmp.path(), std::size_t{32} << 20, make_fingerprint());
        HostAndDiskTierStore store(std::size_t{4} << 20, std::move(disk));
        std::atomic<int> park_calls{0};
        std::atomic<int> restore_calls{0};

        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 1,
                                     .recommended_max_slots = 1,
                                     .max_kv_pages = 512,
                                     .mapped_kv_pages = 128,
                                     .checkpoint_slots = ckpt_slots};
        SealFakeRuntime runtime(spec, 8192, kv::Format::seal4);
        runtime.init_batch_pool({1, 512, 128, ckpt_slots, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 512;
        cfg.min_park_tokens = 256;
        engine::Loop loop(runtime, nullptr, &store, cfg,
                          make_host_tier_ops(store, park_calls, restore_calls));

        const GenerateStats st1 = loop.generate(Prompt{.ids = prompt}, 16,
                                                Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(st1.reuse, ReuseMode::none);

        const GenerateStats st2 = loop.generate(Prompt{.ids = prompt}, 16,
                                                Sampling{.temperature = 0.0f}, {},
                                                [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st2.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(store.stats().disk.has_value());
        SEPPIA_TEST_EQ(store.stats().disk->slots_used, 0);
        if (ckpt_slots == 0) {
            SEPPIA_TEST_EQ(st2.reuse, ReuseMode::none);
            SEPPIA_TEST_EQ(st2.reused_tokens, 0);
            SEPPIA_TEST_EQ(loop.force_park_to_disk(), std::size_t{0});
            SEPPIA_TEST_EQ(store.stats().disk->slots_used, 0);
        } else {
            SEPPIA_TEST_EQ(st2.reuse, ReuseMode::checkpoint);
            SEPPIA_TEST_EQ(st2.reused_tokens, aligned_prompt);
            SEPPIA_TEST_CHECK(loop.force_park_to_disk() >= 1u);
            SEPPIA_TEST_CHECK(store.stats().disk->slots_used >= 1);
        }
        loop.stop();
        loop.kv_pool().verify_invariants();
    }
}

class MinimalSealDrafter final : public draft::Drafter {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::suffix; }
    std::string_view display_name() const noexcept override { return "minimal-seal-drafter"; }
    bool has_taps() const noexcept override { return false; }
    std::span<const int> requested_tap_layers() const noexcept override { return {}; }
    int max_tokens() const noexcept override { return 4; }
    uint64_t fingerprint_hash() const noexcept override { return 1; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    void clear_caches() override {}
};

void test_sealkv_cow_240_vs_208_all_four_callers() {
    auto make_rt = [](int max_slots, int reserved_pages, int mapped_pages, int ckpt_slots,
                      int packed_cap = 0) {
        models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                               .page_tokens = 16,
                               .min_prefix_align_tokens = 16,
                               .max_slots = max_slots,
                               .recommended_max_slots = max_slots,
                               .max_kv_pages = reserved_pages,
                               .mapped_kv_pages = mapped_pages,
                               .checkpoint_slots = ckpt_slots,
                               .packed_prefill_cap_tokens = packed_cap};
        return SealFakeRuntime(spec, reserved_pages * 16, kv::Format::seal4);
    };

    {
        auto rt = make_rt(2, 128, 128, 0);
        rt.init_batch_pool({2, 128, 128, 0, 0});
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 128});
        const auto base_short = make_tokens(160, 100);
        (void)loop.generate(Prompt{.ids = base_short}, 1, Sampling{}, {}, {});
        auto ext_short = base_short;
        for (int i = 0; i < 32; ++i) ext_short.push_back(900 + i);
        rt.copy_kv_calls = 0;
        const GenerateStats gs = loop.generate(Prompt{.ids = ext_short}, 1, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(gs.generated_tokens, 1);
        SEPPIA_TEST_EQ(rt.copy_kv_calls, 0);
        loop.kv_pool().verify_invariants();
    }

    {
        auto rt = make_rt(2, 256, 256, 0);
        rt.init_batch_pool({2, 256, 256, 0, 0});
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 128});
        const auto shared512 = make_tokens(528, 500);
        (void)loop.generate(Prompt{.ids = shared512}, 0, Sampling{}, {}, {});
        auto p2 = make_tokens(512, 500);
        for (int i = 0; i < 32; ++i) p2.push_back(4000 + i);
        rt.copy_kv_calls = 0;
        rt.copied_src_pages.clear();
        const GenerateStats gs = loop.generate(Prompt{.ids = p2}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(gs.generated_tokens, 2);
        SEPPIA_TEST_CHECK(rt.copy_kv_calls >= 1);
        SEPPIA_TEST_CHECK(!rt.copied_src_pages.empty());
        loop.kv_pool().verify_invariants();
    }

    {
        auto rt = make_rt(4, 256, 256, 0, 256);
        rt.init_batch_pool({4, 256, 256, 0, 0});
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 128});
        const auto shared512 = make_tokens(528, 600);
        (void)loop.generate(Prompt{.ids = shared512}, 0, Sampling{}, {}, {});
        auto pa = make_tokens(512, 600);
        auto pb = make_tokens(512, 600);
        for (int i = 0; i < 32; ++i) {
            pa.push_back(5000 + i);
            pb.push_back(6000 + i);
        }
        rt.copy_kv_calls = 0;
        rt.copied_src_pages.clear();
        auto fa = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = pa}, 2, Sampling{}, {}, {});
        });
        auto fb = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = pb}, 2, Sampling{}, {}, {});
        });
        SEPPIA_TEST_EQ(fa.get().generated_tokens, 2);
        SEPPIA_TEST_EQ(fb.get().generated_tokens, 2);
        SEPPIA_TEST_CHECK(rt.copy_kv_calls >= 2);
        SEPPIA_TEST_CHECK(rt.copied_src_pages.size() >= std::size_t{2});
        loop.kv_pool().verify_invariants();
    }

    {
        auto rt = make_rt(2, 256, 256, 0);
        rt.enable_solo_spec = true;
        rt.init_batch_pool({2, 256, 256, 0, 0});
        MinimalSealDrafter drafter;
        engine::Loop loop(rt, &drafter, nullptr, {.prefill_chunk_tokens = 256});
        const auto shared512 = make_tokens(528, 700);
        (void)loop.generate(Prompt{.ids = shared512}, 0, Sampling{}, {}, {});
        auto p2 = make_tokens(512, 700);
        p2.push_back(7777);
        rt.copy_kv_calls = 0;
        rt.copied_src_pages.clear();
        const GenerateStats gs = loop.generate(Prompt{.ids = p2}, 4, Sampling{}, {}, {});
        SEPPIA_TEST_CHECK(gs.generated_tokens >= 1);
        SEPPIA_TEST_CHECK(rt.copy_kv_calls >= 1);
        SEPPIA_TEST_CHECK(!rt.copied_src_pages.empty());
        loop.kv_pool().verify_invariants();
    }

    {
        auto rt = make_rt(2, 48, 36, 0);
        rt.grow_kv_pages_cap = 36;
        rt.init_batch_pool({2, 48, 36, 0, 0});
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 128});
        const auto shared512 = make_tokens(528, 800);
        (void)loop.generate(Prompt{.ids = shared512}, 0, Sampling{}, {}, {});
        auto p2 = make_tokens(512, 800);
        for (int i = 0; i < 16; ++i) p2.push_back(8800 + i);
        const GenerateStats gs = loop.generate(Prompt{.ids = p2}, 4, Sampling{}, {}, {});
        SEPPIA_TEST_CHECK(gs.finish == FinishReason::ctx_limit ||
                          gs.finish == FinishReason::length);
        loop.kv_pool().verify_invariants();
    }
}

}

int main() {
    return seppia::test::run("sealkv_split_evict", [] {
        test_short_prompt_sealkv_preserves_pin();
        test_multi_split_sealkv_with_host_disk_tier();
        test_post_attach_radix_split_under_active_pressure();
        test_concurrent_c4_8thread_hard_cap_tsan();
        test_evict_cached_above_preserves_active_pinned_seal_checkpoint();
        test_attach_seal_checkpoint_does_not_evict_own_sealed_node();
        test_tier_attach_detach_ghost_and_stale_id_protection();
        test_soak_evict_heap_and_freed_pages_bounded();
        test_issue589_sealkv_checkpoint_gates_reuse_and_disk_flush();
        test_sealkv_cow_240_vs_208_all_four_callers();
    });
}
