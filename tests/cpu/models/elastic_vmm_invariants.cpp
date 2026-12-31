#include "core/math.h"
#include "engine/loop.h"
#include "engine/schedule.h"
#include "pool_case.h"
#include "models/common/elastic_plan.h"
#include "models/common/footprint.h"
#include "models/common/reclaim.h"
#include "plan_fixtures.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "mem/plan.h"
#include "seppia/model_config.h"
#include "seppia/mem.h"
#include "spec/round.h"
#include "tier/disk.h"
#include "tier/slab.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

struct VecStream final : TokenStream {
    std::vector<int32_t>* out = nullptr;
    std::atomic<uint8_t>* cancel_flag = nullptr;
    bool cancel_on_first = false;
    VecStream() = default;
    explicit VecStream(std::vector<int32_t>* o, std::atomic<uint8_t>* cf = nullptr,
                       bool cof = false)
        : out(o), cancel_flag(cf), cancel_on_first(cof) {}
    bool on_tokens(std::span<const int32_t> toks) override {
        if (out) out->insert(out->end(), toks.begin(), toks.end());
        if (cancel_on_first && cancel_flag) {
            cancel_flag->store(static_cast<uint8_t>(CancelReason::client_disconnect),
                               std::memory_order_release);
            return false;
        }
        return true;
    }
};

VecStream g_null_stream{};
using test_fixtures::k_gib;
using test_fixtures::k_mib;

mem::DeviceSnapshot make_dev(std::size_t total_gib, std::size_t free_mib) {
    const int cc_major = total_gib >= 32 ? 12 : 8;
    const int cc_minor = total_gib >= 32 ? 0 : (total_gib == 24 ? 6 : 9);
    const int sms = total_gib >= 96 ? 188 : (total_gib >= 32 ? 170 : 82);
    auto card = test_fixtures::make_device(0, total_gib, free_mib, cc_major, cc_minor, sms, 1008);
    card.vmm_granularity_bytes = 2 * k_mib;
    return card;
}

mem::HostSnapshot make_host(std::size_t total_gib = 128, std::size_t avail_gib = 96) {
    return test_fixtures::make_host(total_gib, avail_gib);
}

struct FamilyFixture {
    const char* name = "";
    ModelConfig cfg{};
    mem::ModelFootprint fp{};
    std::size_t spec_verify_row_bytes = 0;
    std::size_t neural_slot_bytes = 0;
    int max_neural_spec_slots = 4;
    int max_suffix_spec_slots = 8;
    int max_spec_verify_rows = 64;
    int max_checkpoint_slots = 16;
};

FamilyFixture from_shared_fixture(test_fixtures::ModelFixture base,
                                  std::size_t spec_verify_row_mib,
                                  std::size_t neural_slot_mib) {
    FamilyFixture f{};
    f.name = base.name;
    f.cfg = base.cfg;
    f.fp = std::move(base.fp);
    f.spec_verify_row_bytes = spec_verify_row_mib * k_mib;
    f.neural_slot_bytes = neural_slot_mib * k_mib;
    return f;
}

std::vector<FamilyFixture> make_all_family_fixtures() {
    return {
        from_shared_fixture(test_fixtures::make_qwen4_iq4xs(), 2, 160),
        from_shared_fixture(test_fixtures::make_qwen36_nvfp4(), 2, 128),
        from_shared_fixture(test_fixtures::make_nemochonk_q4kxl(), 3, 128),
        from_shared_fixture(test_fixtures::make_inkling2_mini(), 2, 96),
        from_shared_fixture(test_fixtures::make_deepseek_v41_flash(), 2, 96),
        from_shared_fixture(test_fixtures::make_muse_glimmer_bf16(), 2, 128),
    };
}

void verify_plan_and_pool_conservation(const FamilyFixture& fx, std::size_t vram_gib,
                                       kv::Format fmt, bool kv_grow, int max_batch,
                                       mem::CtxLimit ctx_limit,
                                       std::optional<bool> embed_host,
                                       int& checked_count, int& failure_count) {
    const std::size_t free_mib = vram_gib * 1024 - 512;
    const mem::DeviceSnapshot dev = make_dev(vram_gib, free_mib);
    const mem::HostSnapshot host = make_host();
    mem::PlanRequest req{};
    req.ctx = ctx_limit;
    req.max_batch_slots = max_batch;
    req.kv_format = fmt;
    req.is_kv_format_explicit = true;
    req.kv_grow = kv_grow;
    req.has_drafter = true;
    req.is_embed_host = embed_host;

    const mem::MemoryPlan mp = mem::plan(std::span(&dev, 1), host, fx.fp, req);
    if (!mp.is_feasible) return;

    const mem::KvFormatFootprint& kvf = fx.fp.kv_by_format[static_cast<std::size_t>(mp.resolved_kv_format)];
    if (kvf.bytes_per_page() == 0 || kvf.page_tokens <= 0) return;

    const std::size_t vram_floor = mp.cards[0].vram_floor_bytes;
    const std::size_t free_after_weights =
        mem::sat_add(mp.cards[0].estimated_free_vram_bytes, mp.cards[0].kv_initial_mapped_bytes);
    const std::size_t avail_vram = mem::sat_sub(free_after_weights, vram_floor);

    nn::BatchSpec bspec{};
    bspec.max_slots = std::max(max_batch, 8);
    bspec.recommended_max_slots = std::min(bspec.max_slots, mp.recommended_max_slots);
    bspec.page_tokens = kvf.page_tokens;
    bspec.kv_page_bytes = kvf.bytes_per_page();
    bspec.max_kv_pages = mp.pool.kv.reserved_pages;
    bspec.slot_state_bytes = fx.fp.bytes_per_slot_state;
    bspec.checkpoint_slots = fx.fp.has_slot_checkpoints ? fx.max_checkpoint_slots : 0;
    bspec.checkpoint_bytes = fx.fp.bytes_per_checkpoint;
    bspec.max_spec_verify_rows = fx.max_spec_verify_rows;
    bspec.spec_verify_row_bytes = fx.spec_verify_row_bytes;
    bspec.max_neural_spec_slots = fx.max_neural_spec_slots;
    bspec.max_suffix_spec_slots = fx.max_suffix_spec_slots;

    testing::PoolCase pin{};
    pin.spec = bspec;
    pin.draft_caps.max_neural_slots = fx.max_neural_spec_slots;
    pin.draft_caps.max_suffix_slots = fx.max_suffix_spec_slots;
    pin.draft_caps.neural_slot_bytes = fx.neural_slot_bytes;
    pin.requested_max_batch_slots = max_batch;
    pin.target_ctx_tokens = mp.pool.kv.ctx_tokens;
    pin.free_vram_bytes = free_after_weights;
    pin.vram_reserve_bytes = vram_floor;
    pin.host_ram_available_bytes = host.mem.available_bytes;
    pin.kv_grow = kv_grow;
    pin.use_multi_slot_spec = true;
    pin.kv_initial_mapped_pages = mp.pool.kv.initial_mapped_pages;
    pin.returned_at_growth = mp.kv_elastic_reclaimable_bytes;
    pin.kv_layout = mp.kv_layout;

    const auto pres = testing::resolve(pin);
    ++checked_count;

    const std::size_t kv_initial_bytes =
        static_cast<std::size_t>(pres.kv.initial_mapped_pages) * kvf.bytes_per_page();
    const std::size_t target_kv_bytes =
        static_cast<std::size_t>(pres.kv.reserved_pages) * kvf.bytes_per_page();
    const std::size_t pool_overhead_bytes =
        mem::sat_add(
            mem::sat_add(
                pres.max_slots > 1
                    ? static_cast<std::size_t>(pres.max_slots - 1) * bspec.slot_state_bytes
                    : std::size_t{0},
                static_cast<std::size_t>(pres.checkpoint_slots) * bspec.checkpoint_bytes),
            mem::sat_add(
                static_cast<std::size_t>(pres.max_spec_verify_rows) *
                    bspec.spec_verify_row_bytes,
                pres.neural_slots > 1
                    ? static_cast<std::size_t>(pres.neural_slots - 1) *
                          pin.draft_caps.neural_slot_bytes
                    : std::size_t{0}));

    const std::size_t kv_unbacked_growth_reserve =
        (kv_grow && target_kv_bytes > kv_initial_bytes)
            ? mem::sat_sub(target_kv_bytes - kv_initial_bytes,
                            mp.kv_elastic_reclaimable_bytes)
            : 0;

    const std::size_t total_committed_plus_reserve =
        mem::sat_add(mem::sat_add(kv_initial_bytes, pool_overhead_bytes),
                      kv_unbacked_growth_reserve);
    if (total_committed_plus_reserve > avail_vram) {
        if (failure_count < 12) {
            std::cerr << "[FAIL #435-conservation] " << fx.name << " " << vram_gib << "GiB fmt="
                      << kv::name_of(mp.resolved_kv_format) << " kv_grow=" << kv_grow
                      << " batch=" << max_batch << " fitted_ctx=" << mp.pool.kv.ctx_tokens
                      << " avail=" << (avail_vram / k_mib) << "MiB"
                      << " kv_init=" << (kv_initial_bytes / k_mib) << "MiB"
                      << " target_kv=" << (target_kv_bytes / k_mib) << "MiB"
                      << " pool_oh=" << (pool_overhead_bytes / k_mib) << "MiB"
                      << " reclaim=" << (mp.kv_elastic_reclaimable_bytes / k_mib) << "MiB"
                      << " unbacked=" << (kv_unbacked_growth_reserve / k_mib) << "MiB"
                      << " deficit=" << ((total_committed_plus_reserve - avail_vram) / k_mib)
                      << "MiB\n";
        }
        ++failure_count;
    }
}

void test_composed_plan_and_pool_conservation_all_families() {
    const std::vector<FamilyFixture> families = make_all_family_fixtures();
    const std::array<std::size_t, 6> tiers_gib = {12, 16, 24, 32, 48, 96};
    const std::array<kv::Format, 4> fmts = {
        kv::Format::fp8, kv::Format::int8, kv::Format::seal4, kv::Format::seal2};
    const std::array<int, 4> batches = {1, 3, 4, 8};

    int checked = 0;
    int failures = 0;

    verify_plan_and_pool_conservation(families[0], 24, kv::Format::seal4, true, 4,
                                      mem::CtxLimit{mem::CtxMode::fixed, 327680}, true, checked,
                                      failures);

    for (const FamilyFixture& fx : families) {
        for (std::size_t vram_gib : tiers_gib) {
            for (kv::Format fmt : fmts) {
                for (bool kv_grow : {false, true}) {
                    for (int max_batch : batches) {
                        verify_plan_and_pool_conservation(
                            fx, vram_gib, fmt, kv_grow, max_batch,
                            mem::CtxLimit{mem::CtxMode::auto_fit, 512000}, std::nullopt, checked,
                            failures);
                    }
                }
            }
        }
    }
    std::cerr << "[INFO] plan+pool conservation matrix checked=" << checked
              << " failures=" << failures << "\n";
    SEPPIA_TEST_CHECK(checked > 100);
    SEPPIA_TEST_EQ(failures, 0);
}

class StrictVmmMockRuntime final : public models::Model {
  public:
    StrictVmmMockRuntime(int max_slots, int reserved_pages, int init_pages, int max_moe_slots,
                         int checkpoint_slots = 4,
                         nn::BranchMode branch_mode = nn::BranchMode::checkpointed)
        : init_pages_(init_pages),
          max_moe_slots_(max_moe_slots),
          live_moe_slots_(max_moe_slots) {
        cfg_ = ModelConfig::qwen4_35b_a3b();
        cfg_.vocab_size = 1024;
        spec_.max_slots = max_slots;
        spec_.recommended_max_slots = max_slots;
        spec_.page_tokens = 16;
        spec_.kv_page_bytes = 64 * std::size_t{1024};
        spec_.max_kv_pages = reserved_pages;
        spec_.mapped_kv_pages = init_pages;
        spec_.checkpoint_slots = checkpoint_slots;
        spec_.branch_mode = branch_mode;
        spec_.max_spec_verify_rows = 0;
        slot_state_.resize(static_cast<std::size_t>(max_slots + std::max(0, checkpoint_slots)));
        info_.config = &cfg_;
        info_.facts = facts_;
        info_.paths = paths_;
        info_.edit_plan = &edit_;
        info_.resolved_policy = &policy_;
        info_.model_hash = 0x43604350ULL;
        info_.family_name = "strict_vmm_mock";
        info_.default_model_id = "strict-vmm-mock";
        info_.vocab_size = cfg_.vocab_size;
        info_.logits_row_stride = cfg_.vocab_size;
        info_.max_ctx_tokens = spec_.max_kv_pages * spec_.page_tokens;
        info_.kv_format = kv::Format::fp8;
        info_.supports_paged_solo_spec = true;
        info_.verify_widths = widths_;
        info_.batch_spec = spec_;
        moe_tier_.set_cached_stats(
            {.live_slots = live_moe_slots_,
             .max_slots = max_moe_slots_,
             .partial = live_moe_slots_ < max_moe_slots_},
            {});
        moe_ = &moe_tier_;
        sync_kv_stats_locked();
    }

    void enable_vision() noexcept {
        has_vision_ = true;
        info_.has_vision = true;
        info_.vision_grid = vision::GridSpec{.tile_px = 32};
    }
    void bind_drafter(spec::Drafter* d) override {
        has_drafter_ = (d != nullptr);
        info_.has_drafter = has_drafter_;
    }
    void warm_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
    void clear_caches(bool = false) override {}
    nn::BatchSpec batch_spec() const noexcept {
        std::lock_guard lk(mu_);
        return spec_;
    }

    void init_batch_pool(const mem::PoolConfig& cfg) override {
        std::lock_guard lk(mu_);
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.kv.reserved_pages;
        spec_.mapped_kv_pages = cfg.kv.initial_mapped_pages;
        init_pages_ = cfg.kv.initial_mapped_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        info_.batch_spec = spec_;
        info_.max_ctx_tokens = spec_.max_kv_pages * spec_.page_tokens;
        slot_state_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), {});
        reservoir_bytes_ = 0;
        sync_kv_stats_locked();
    }

    int resize_kv(const models::KvResizeRequest& req) override {
        std::lock_guard lk(mu_);
        if (req.mode == models::KvResizeMode::grow) {
            if (oom_next_grow_above_pages_ > 0 && req.target_pages > oom_next_grow_above_pages_) {
                return spec_.mapped_kv_pages;
            }
            const int next =
                std::clamp(req.target_pages, spec_.mapped_kv_pages, spec_.max_kv_pages);
            if (next > spec_.mapped_kv_pages) {
                const std::size_t added_bytes =
                    static_cast<std::size_t>(next - spec_.mapped_kv_pages) * spec_.kv_page_bytes;
                reservoir_bytes_ =
                    reservoir_bytes_ > added_bytes ? reservoir_bytes_ - added_bytes : 0;
                const int extra = next - init_pages_;
                const int drop = std::min(max_moe_slots_, extra / 2);
                live_moe_slots_ = std::max(0, max_moe_slots_ - drop);
                spec_.mapped_kv_pages = next;
            }
        } else if (req.mode == models::KvResizeMode::shrink) {
            const int next = std::clamp(req.target_pages, init_pages_, spec_.mapped_kv_pages);
            if (incremental_restore_ && next == spec_.mapped_kv_pages) {
                ++restore_calls_;
                live_moe_slots_ = std::min(max_moe_slots_, live_moe_slots_ + 1);
                if (req.release_to_driver) reservoir_bytes_ = 0;
                moe_tier_.set_cached_stats(
                    {.live_slots = live_moe_slots_,
                     .max_slots = max_moe_slots_,
                     .partial = live_moe_slots_ < max_moe_slots_},
                    {});
                sync_kv_stats_locked();
                return next;
            }
            if (next < spec_.mapped_kv_pages) {
                ++shrink_calls_;
                const std::size_t freed_bytes =
                    static_cast<std::size_t>(spec_.mapped_kv_pages - next) * spec_.kv_page_bytes;
                reservoir_bytes_ = req.release_to_driver ? 0 : reservoir_bytes_ + freed_bytes;
            } else if (req.release_to_driver) {
                reservoir_bytes_ = 0;
            }
            spec_.mapped_kv_pages = next;
            const int extra = std::max(0, next - init_pages_);
            const int drop = std::min(max_moe_slots_, extra / 2);
            live_moe_slots_ = std::max(0, max_moe_slots_ - drop);
        }
        info_.batch_spec = spec_;
        moe_tier_.set_cached_stats(
            {.live_slots = live_moe_slots_,
             .max_slots = max_moe_slots_,
             .partial = live_moe_slots_ < max_moe_slots_},
            {});
        sync_kv_stats_locked();
        return spec_.mapped_kv_pages;
    }

    void reset_slot(int32_t slot_id) override {
        std::lock_guard lk(mu_);
        if (slot_id == models::Model::k_all_slots) {
            for (auto& s : slot_state_) s = {};
            return;
        }
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)] = {};
        }
    }

    void copy_slot(nn::SlotRef dst, nn::SlotRef src) override {
        std::lock_guard lk(mu_);
        const int di = dst.kind == nn::SlotKind::active ? dst.id : spec_.max_slots + dst.id;
        const int si = src.kind == nn::SlotKind::active ? src.id : spec_.max_slots + src.id;
        slot_state_[static_cast<std::size_t>(di)] = slot_state_[static_cast<std::size_t>(si)];
    }

    void update_kv_pages(const models::KvPageOp& op) override {
        std::lock_guard lk(mu_);
        if (op.kind == models::KvPageOpKind::set_slot) {
            check_pages_locked(op.pages, "set_slot_pages", /*allow_sentinel=*/true);
            slot_state_[static_cast<std::size_t>(op.slot_id)].pages.assign(op.pages.begin(),
                                                                           op.pages.end());
        } else if (op.kind == models::KvPageOpKind::copy) {
            check_pages_locked(op.pages, "copy_kv_pages(dst)");
            check_pages_locked(op.src_pages, "copy_kv_pages(src)");
        }
    }

    std::size_t pack_pages(std::span<const int32_t> page_ids, std::optional<nn::SlotRef>,
                           void*, std::size_t, std::size_t, Stream) {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids, "pack_pages");
        return page_ids.size() * 64;
    }

    void unpack_pages(std::span<const int32_t> page_ids, std::optional<nn::SlotRef>,
                      const void*, std::size_t, std::size_t, Stream) {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids, "unpack_pages");
    }

    void prefill(std::span<const models::PrefillRequest> reqs,
                 std::span<models::PrefillOut> out, spec::Drafter*) override {
        std::lock_guard lk(mu_);
        for (std::size_t i = 0; i < reqs.size(); ++i) {
            const auto& req = reqs[i];
            check_pages_locked(req.page_ids, "prefill");
            auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
            st.pos = req.start_pos + static_cast<int>(req.tokens.size());
            out[i] = models::PrefillOut{
                .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
                .processed_tokens = static_cast<int>(req.tokens.size()),
                .cancelled = false,
            };
        }
    }

    nn::SlotSample sample_logits(const models::SampleRequest& req) override {
        std::lock_guard lk(mu_);
        const int pos = slot_state_[static_cast<std::size_t>(req.slot_id)].pos;
        return nn::SlotSample{(pos % 500) + 1, nn::SlotError::none, std::nullopt};
    }

    nn::BatchOut step_batch(const nn::BatchRequest& req) override {
        std::lock_guard lk(mu_);
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 1);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 1);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), nn::SlotError::none);
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            auto& st = slot_state_[static_cast<std::size_t>(si.slot_id)];
            check_pages_locked(st.pages, "step_batch");
            st.pos = si.seq_tokens + 1;
            sampled_out_[static_cast<std::size_t>(si.offset_rows)] = (st.pos % 500) + 1;
        }
        return nn::BatchOut{
            .sampled_tokens = sampled_out_,
            .slot_accepted_tokens = accepted_out_,
            .slot_errors = errors_out_,
        };
    }

    const float* step_logits(std::span<const int32_t>, int) override { return &dummy_logit_; }
    spec::Stats run_spec_decode(
        const models::SpecRequest& req,
        FunctionRef<bool(std::span<const int32_t>)> on_tokens) override {
        spec::Stats st{};
        int pos = req.start_pos;
        int generated = 0;
        while (generated < req.max_new_tokens) {
            if (req.cancel.is_requested()) {
                st.finish = FinishReason::cancelled;
                break;
            }
            const int take = std::min(3, req.max_new_tokens - generated);
            if (req.sink != nullptr && !req.sink->before_round(pos, take)) {
                st.finish = FinishReason::length;
                break;
            }
            std::array<int32_t, 3> toks{};
            for (int i = 0; i < take; ++i) {
                toks[static_cast<std::size_t>(i)] = ((pos + i + 1) % 500) + 1;
            }
            const std::span<const int32_t> slice(toks.data(), static_cast<std::size_t>(take));
            if (on_tokens && !on_tokens(slice)) {
                st.finish = FinishReason::cancelled;
                generated += take;
                pos += take;
                break;
            }
            generated += take;
            pos += take;
            ++st.rounds;
            st.accepted_tokens += std::max(0, take - 1);
            if (req.sink != nullptr && !req.sink->after_round(pos, slice)) {
                st.finish = FinishReason::length;
                break;
            }
        }
        st.generated_tokens = generated;
        st.drafter_synced = true;
        return st;
    }

    int mapped_pages() const {
        std::lock_guard lk(mu_);
        return spec_.mapped_kv_pages;
    }
    int live_moe_slots() const {
        std::lock_guard lk(mu_);
        return live_moe_slots_;
    }
    int max_moe_slots() const { return max_moe_slots_; }
    int illegal_page_touches() const {
        std::lock_guard lk(mu_);
        return illegal_page_touches_;
    }
    int shrink_calls() const {
        std::lock_guard lk(mu_);
        return shrink_calls_;
    }
    void start_incremental_restore(int live) {
        std::lock_guard lk(mu_);
        live_moe_slots_ = live;
        incremental_restore_ = true;
        moe_tier_.set_cached_stats(
            {.live_slots = live_moe_slots_,
             .max_slots = max_moe_slots_,
             .partial = live_moe_slots_ < max_moe_slots_},
            {});
    }
    int restore_calls() const {
        std::lock_guard lk(mu_);
        return restore_calls_;
    }
    void set_oom_above_pages(int limit) {
        std::lock_guard lk(mu_);
        oom_next_grow_above_pages_ = limit;
    }

  private:
    struct SlotState {
        int pos = 0;
        std::vector<int32_t> pages;
    };

    void sync_kv_stats_locked() noexcept {
        set_kv_memory_stats(models::KvMemoryStats{
            .committed_bytes = static_cast<std::size_t>(spec_.mapped_kv_pages) * spec_.kv_page_bytes,
            .reserved_bytes = static_cast<std::size_t>(spec_.max_kv_pages) * spec_.kv_page_bytes,
            .reservoir_bytes = reservoir_bytes_,
        });
    }

    void check_pages_locked(std::span<const int32_t> page_ids, const char* op,
                            bool allow_sentinel = false) {
        for (int32_t pid : page_ids) {
            if (allow_sentinel && pid == -1) continue;
            if (pid < 0 || pid >= spec_.mapped_kv_pages) {
                ++illegal_page_touches_;
                throw std::runtime_error(std::string("CUDA_ERROR_ILLEGAL_ADDRESS in ") + op +
                                         ": page_id=" + std::to_string(pid) +
                                         " >= mapped_kv_pages=" +
                                         std::to_string(spec_.mapped_kv_pages));
            }
        }
    }

    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    weights::edit::Plan edit_{};
    weights::Policy policy_{};
    models::MoeTier moe_tier_{};
    std::array<int, 1> widths_{1};
    mutable std::mutex mu_;
    nn::BatchSpec spec_{};
    int init_pages_ = 16;
    int max_moe_slots_ = 256;
    int live_moe_slots_ = 256;
    int oom_next_grow_above_pages_ = 0;
    int illegal_page_touches_ = 0;
    int shrink_calls_ = 0;
    int restore_calls_ = 0;
    bool incremental_restore_ = false;
    bool has_drafter_ = false;
    bool has_vision_ = false;
    std::size_t reservoir_bytes_ = 0;
    std::vector<SlotState> slot_state_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<nn::SlotError> errors_out_;
    float dummy_logit_ = 0.0f;
};

void test_l1_flush_sync_and_moe_restore_invariants() {
    StrictVmmMockRuntime rt(/*max_slots=*/4, /*reserved_pages=*/512, /*init_pages=*/32,
                            /*max_moe_slots=*/256);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    std::vector<int32_t> big_prompt(2048);
    for (int i = 0; i < 2048; ++i) big_prompt[static_cast<std::size_t>(i)] = 10 + (i % 900);
    const GenerateStats g1 = loop.generate(Prompt{big_prompt, {}}, 4, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_EQ(g1.generated_tokens, 4);
    SEPPIA_TEST_CHECK(rt.mapped_pages() > 32);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());
    SEPPIA_TEST_CHECK(rt.live_moe_slots() < rt.max_moe_slots());

    loop.clear_caches(tier::TierMask::l1_vram);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());
    SEPPIA_TEST_EQ(rt.mapped_pages(), 32);
    SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
    loop.kv_pool().verify_invariants();

    const GenerateStats g2 = loop.generate(Prompt{big_prompt, {}}, 4, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_EQ(g2.generated_tokens, 4);
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());

    std::vector<int32_t> short_prompt(64, 777);
    const GenerateStats g3 = loop.generate(Prompt{short_prompt, {}}, 2, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_EQ(g3.generated_tokens, 2);
    SEPPIA_TEST_EQ(rt.mapped_pages(), 32);
    SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());
    loop.kv_pool().verify_invariants();
}

void test_restoration_once_per_admission() {
    StrictVmmMockRuntime rt(2, 128, 64, 4);
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 128;
    engine::Loop loop(rt, nullptr, nullptr, cfg);
    SEPPIA_TEST_EQ(rt.live_moe_slots(), 4);
    rt.start_incremental_restore(2);
    std::vector<int32_t> prompt(64, 27);
    for (int turn = 0; turn < 3; ++turn) {
        std::vector<int32_t> generated;
        VecStream stream{&generated};
        const auto stats = loop.generate(Prompt{prompt, {}}, 4, Sampling{}, {}, stream);
        SEPPIA_TEST_EQ(stats.generated_tokens, 4);
        if (turn) SEPPIA_TEST_EQ(stats.reuse, ReuseMode::extend);
        SEPPIA_TEST_EQ(rt.restore_calls(), std::min(2, turn + 1));
        SEPPIA_TEST_EQ(rt.live_moe_slots(), std::min(4, turn + 3));
        SEPPIA_TEST_EQ(rt.mapped_pages(), 64);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, 64);
        loop.kv_pool().verify_invariants();
        prompt.insert(prompt.end(), generated.begin(), generated.end());
        prompt.push_back(30 + turn);
    }
}

void test_moe_slot_conservation_policy_math() {
    constexpr std::size_t k_gran = 2 * k_mib;

    {
        std::vector<std::vector<std::size_t>> chunk_storage;
        std::vector<moe::PlaneSpec> planes;
        std::vector<mem::CacheLayer> layers;
        std::vector<int> live(40, 256);
        chunk_storage.reserve(80);
        planes.reserve(80);
        layers.reserve(40);
        for (int l = 0; l < 40; ++l) {
            layers.push_back({l, 32, 256, 1});
            for (std::size_t stride : {1200 * std::size_t{1024}, 600 * std::size_t{1024}}) {
                const std::size_t mapped =
                    math::align_up(static_cast<std::size_t>(256) * stride, k_gran);
                chunk_storage.emplace_back(mapped / k_gran, k_gran);
                planes.push_back(moe::PlaneSpec{
                    .mapped_bytes = mapped,
                    .stride_bytes = stride,
                    .granularity_bytes = k_gran,
                    .fetch_scratch_slots = 0,
                    .max_slots = 256,
                    .chunks = chunk_storage.back(),
                    .layer_index = static_cast<std::size_t>(l),
                });
            }
        }
        const std::size_t deficit = 1800 * k_mib;
        const models::KvPlaneSpec kv_spec{
            .mapped_bytes = 0,
            .page_stride_bytes = deficit,
            .granularity_bytes = k_gran,
            .reserved_bytes = std::numeric_limits<std::size_t>::max(),
        };
        models::ElasticRequest grow_in{};
        grow_in.current_mapped_pages = 0;
        grow_in.target_pages = 1;
        grow_in.init_mapped_pages = 0;
        grow_in.max_pages = 1;
        grow_in.layers = layers;
        grow_in.live = live;
        grow_in.budget = mem::Snapshot{{mem::Limit{
            .resource = {mem::ResourceKind::device, 0},
            .account = {.free_bytes = 0,
                        .floor_bytes = 0,
                        .owned_bytes = std::numeric_limits<std::size_t>::max() / 2},
        }}};
        const auto grow_step =
            models::plan_elastic_step(grow_in, std::span(&kv_spec, 1), planes);
        SEPPIA_TEST_CHECK(!grow_step.is_noop && grow_step.fit);
        const int min_shrunk =
            *std::min_element(grow_step.counts.begin(), grow_step.counts.end());
        SEPPIA_TEST_CHECK(min_shrunk >= 32 && min_shrunk < 256);
        std::size_t released = 0;
        for (auto& mp : planes) {
            const std::size_t next_b =
                moe::plane_target_bytes(mp, grow_step.counts[mp.layer_index]);
            released += mem::sat_sub(mp.mapped_bytes, next_b);
            mp.mapped_bytes = next_b;
        }
        SEPPIA_TEST_CHECK(released >= deficit);

        const auto restored = moe::fit_cache_prefix(
            mem::Snapshot{{mem::Limit{
                .resource = {mem::ResourceKind::device, 0},
                .account = {.free_bytes = released, .floor_bytes = 0},
            }}},
            0, layers, planes);
        for (int count : restored) SEPPIA_TEST_EQ(count, 256);
    }

    {
        std::vector<std::vector<std::size_t>> chunk_storage;
        std::vector<moe::PlaneSpec> planes;
        std::vector<mem::CacheLayer> layers;
        std::vector<int> live;
        chunk_storage.reserve(56);
        planes.reserve(56);
        layers.reserve(28);
        live.reserve(28);
        for (int l = 0; l < 28; ++l) {
            const int layer_cap = (l < 14) ? 128 : 96;
            layers.push_back({l, 8, layer_cap, 1});
            live.push_back(layer_cap);
            for (std::size_t stride : {4 * k_mib, 2 * k_mib}) {
                const std::size_t mapped =
                    math::align_up(static_cast<std::size_t>(8 + layer_cap) * stride, k_gran);
                chunk_storage.emplace_back(mapped / k_gran, k_gran);
                planes.push_back(moe::PlaneSpec{
                    .mapped_bytes = mapped,
                    .stride_bytes = stride,
                    .granularity_bytes = k_gran,
                    .fetch_scratch_slots = 8,
                    .max_slots = layer_cap,
                    .chunks = chunk_storage.back(),
                    .layer_index = static_cast<std::size_t>(l),
                });
            }
        }
        const models::KvPlaneSpec kv_spec{
            .mapped_bytes = 0,
            .page_stride_bytes = 2000 * k_mib,
            .granularity_bytes = k_gran,
            .reserved_bytes = std::numeric_limits<std::size_t>::max(),
        };
        models::ElasticRequest grow_in{};
        grow_in.current_mapped_pages = 0;
        grow_in.target_pages = 1;
        grow_in.init_mapped_pages = 0;
        grow_in.max_pages = 1;
        grow_in.layers = layers;
        grow_in.live = live;
        grow_in.budget = mem::Snapshot{{mem::Limit{
            .resource = {mem::ResourceKind::device, 0},
            .account = {.free_bytes = 0,
                        .floor_bytes = 0,
                        .owned_bytes = std::numeric_limits<std::size_t>::max() / 2},
        }}};
        const auto grow_step =
            models::plan_elastic_step(grow_in, std::span(&kv_spec, 1), planes);
        SEPPIA_TEST_CHECK(!grow_step.is_noop && grow_step.fit);
        std::size_t released = 0;
        for (auto& mp : planes) {
            const std::size_t next_b =
                moe::plane_target_bytes(mp, grow_step.counts[mp.layer_index]);
            released += mem::sat_sub(mp.mapped_bytes, next_b);
            mp.mapped_bytes = next_b;
        }
        SEPPIA_TEST_CHECK(released >= 2000 * k_mib);
        const auto restored = moe::fit_cache_prefix(
            mem::Snapshot{{mem::Limit{
                .resource = {mem::ResourceKind::device, 0},
                .account = {.free_bytes = released, .floor_bytes = 0},
            }}},
            0, layers, planes);
        for (std::size_t l = 0; l < 28; ++l) {
            SEPPIA_TEST_EQ(restored[l], l < 14 ? 128 : 96);
        }
    }
}

class InMemTierStore final : public tier::Store {
  public:
    explicit InMemTierStore(std::size_t budget_bytes, tier::Kind kind = tier::Kind::host_ram)
        : kind_(kind), slab_(budget_bytes), buf_(budget_bytes, std::byte{0}) {}

    tier::Kind kind() const noexcept override { return kind_; }
    std::optional<tier::PrefixMatch> find_prefix(
        std::span<const int32_t> tokens, int min_tokens, uint64_t tenant_ns = 0,
        std::span<const tier::ImageDigest> images = {}) const override {
        std::lock_guard lk(mu_);
        return slab_.find_prefix(tokens, min_tokens, tenant_ns, images);
    }
    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        std::lock_guard lk(mu_);
        return slab_.meta(id);
    }
    std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        return std::nullopt;
    }
    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }
    std::optional<uint64_t> park_bytes(tier::Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        std::lock_guard lk(mu_);
        std::vector<tier::SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, blob.size(), &evicted, protected_id);
        if (!alloc) return std::nullopt;
        if (!blob.empty()) std::memcpy(buf_.data() + alloc->offset_bytes, blob.data(), blob.size());
        return alloc->id;
    }
    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lk(mu_);
        const auto alloc = slab_.lookup(id);
        if (!alloc || alloc->payload_bytes != out_blob.size()) return false;
        if (!out_blob.empty()) {
            std::memcpy(out_blob.data(), buf_.data() + alloc->offset_bytes, out_blob.size());
        }
        slab_.touch(id);
        return true;
    }
    void remove(uint64_t id) override {
        std::lock_guard lk(mu_);
        (void)slab_.free(id);
    }
    void clear(tier::TierMask mask = tier::TierMask::all) override {
        std::lock_guard lk(mu_);
        if (tier::has_tier(mask, tier::TierMask::l2_ram)) (void)slab_.clear();
    }
    tier::Stats stats() const override {
        std::lock_guard lk(mu_);
        tier::Stats s{};
        s.host = slab_.usage();
        return s;
    }
    std::vector<std::shared_ptr<const tier::Meta>> list_entries() const override {
        std::lock_guard lk(mu_);
        std::vector<std::shared_ptr<const tier::Meta>> out;
        for (const tier::SlabAllocation& a : slab_.list_mru()) {
            if (a.meta) out.push_back(a.meta);
        }
        return out;
    }

  private:
    tier::Kind kind_ = tier::Kind::host_ram;
    mutable std::mutex mu_;
    tier::Slab slab_;
    std::vector<std::byte> buf_;
};

void test_strict_vmm_mock_500step_fuzz() {
    StrictVmmMockRuntime rt(/*max_slots=*/4, /*reserved_pages=*/512, /*init_pages=*/32,
                            /*max_moe_slots=*/256);
    InMemTierStore store(std::size_t{64} << 20);
    struct FuzzDevice final : engine::LoopDevice {
        StrictVmmMockRuntime* rt = nullptr;
        InMemTierStore* store = nullptr;
        bool transfer_pages(engine::PageTransfer& req) override {
            if (req.probe_only) {
                return req.kind == engine::PageTransfer::Kind::park ||
                       req.kind == engine::PageTransfer::Kind::restore;
            }
            if (req.kind == engine::PageTransfer::Kind::park) {
                (void)rt->pack_pages(req.page_ids, std::nullopt, nullptr, 0, 0, nullptr);
                std::vector<std::byte> blob(req.page_ids.size() * 64u, std::byte{0x5A});
                auto id = store->park_bytes(*req.entry, blob, req.id);
                if (!id.has_value()) return false;
                req.id = *id;
                return true;
            }
            if (req.kind == engine::PageTransfer::Kind::restore) {
                std::vector<std::byte> buf(req.page_ids.size() * 64u);
                if (!store->restore_bytes(req.id, buf)) return false;
                rt->unpack_pages(req.page_ids, std::nullopt, buf.data(), buf.size(), 0, nullptr);
                return true;
            }
            return false;
        }
    };
    auto dev = std::make_unique<FuzzDevice>();
    dev->rt = &rt;
    dev->store = &store;

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, &store, lcfg, std::move(dev));

    std::mt19937 rng(0x43654355u);
    for (int step = 0; step < 500; ++step) {
        const int action = static_cast<int>(rng() % 10);
        if (action == 0) {
            loop.clear_caches(tier::TierMask::l1_vram);
        } else if (action == 1) {
            rt.set_oom_above_pages(64);
            std::vector<int32_t> big(2048);
            for (int i = 0; i < 2048; ++i) big[static_cast<std::size_t>(i)] = (step * 7 + i) % 900;
            try {
                (void)loop.generate(Prompt{big, {}}, 2, Sampling{}, {}, g_null_stream);
            } catch (const std::runtime_error&) {
            }
            rt.set_oom_above_pages(0);
        } else if (action == 2) {
            std::atomic<uint8_t> cancel_flag{0};
            std::vector<int32_t> med(1024, (step % 200) + 1);
            VecStream cancel_stream{nullptr, &cancel_flag, true};
            (void)loop.generate(Prompt{med, {}}, 8, Sampling{}, {}, cancel_stream,
                                CancelToken{&cancel_flag});
        } else if (action == 3) {
            std::vector<std::thread> batch;
            for (int c = 0; c < 3; ++c) {
                batch.emplace_back([&, c, step] {
                    std::vector<int32_t> p(static_cast<std::size_t>(128 + c * 256),
                                           (step + c * 17) % 800 + 1);
                    (void)loop.generate(Prompt{p, {}}, 3, Sampling{}, {}, g_null_stream);
                });
            }
            for (auto& th : batch) th.join();
        } else if (action <= 6) {
            std::vector<int32_t> small(64 + static_cast<std::size_t>(rng() % 128),
                                       static_cast<int32_t>(rng() % 700) + 1);
            (void)loop.generate(Prompt{small, {}}, 2, Sampling{}, {}, g_null_stream);
        } else {
            std::vector<int32_t> big(1024 + static_cast<std::size_t>(rng() % 1024),
                                     static_cast<int32_t>(rng() % 700) + 1);
            (void)loop.generate(Prompt{big, {}}, 2, Sampling{}, {}, g_null_stream);
        }

        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        const int rt_before = rt.mapped_pages();
        const int pool_mapped = loop.kv_pool().stats().mapped_pages;
        const int rt_after = rt.mapped_pages();
        SEPPIA_TEST_CHECK(pool_mapped <= std::max(rt_before, rt_after));
        if (action == 0) SEPPIA_TEST_EQ(pool_mapped, rt_after);
        loop.kv_pool().verify_invariants();
    }

    std::vector<int32_t> tail(64, 999);
    (void)loop.generate(Prompt{tail, {}}, 2, Sampling{}, {}, g_null_stream);
    loop.clear_caches(tier::TierMask::l1_vram);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());
    SEPPIA_TEST_EQ(rt.mapped_pages(), 32);
    SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
    SEPPIA_TEST_EQ(loop.stats().moe_cache_live_slots, rt.max_moe_slots());
    SEPPIA_TEST_EQ(loop.stats().moe_cache_max_slots, rt.max_moe_slots());
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
}

void test_vmm_concurrent_stats_tsan() {
    StrictVmmMockRuntime rt(/*max_slots=*/4, /*reserved_pages=*/256, /*init_pages=*/32,
                            /*max_moe_slots=*/256);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    constexpr int k_readers = 6;
    constexpr int k_writers = 2;
    std::barrier start_gate(k_readers + k_writers);
    std::atomic<bool> done{false};
    std::vector<std::thread> threads;
    threads.reserve(k_readers + k_writers);

    for (int r = 0; r < k_readers; ++r) {
        threads.emplace_back([&] {
            start_gate.arrive_and_wait();
            while (!done.load(std::memory_order_acquire)) {
                const engine::LoopStats st = loop.stats();
                SEPPIA_TEST_CHECK(st.moe_cache_live_slots >= 0);
                SEPPIA_TEST_CHECK(st.moe_cache_live_slots <= st.moe_cache_max_slots);
                SEPPIA_TEST_CHECK(st.kv.mapped_pages <= st.kv.reserved_max_pages);
            }
        });
    }
    for (int w = 0; w < k_writers; ++w) {
        threads.emplace_back([&, w] {
            start_gate.arrive_and_wait();
            for (int iter = 0; iter < 15; ++iter) {
                std::vector<int32_t> p(static_cast<std::size_t>((iter % 2 == 0) ? 1024 : 64),
                                       w * 100 + iter + 1);
                (void)loop.generate(Prompt{p, {}}, 2, Sampling{}, {}, g_null_stream);
                if (w == 0 && iter % 5 == 0) loop.clear_caches(tier::TierMask::l1_vram);
            }
            if (w == 0) done.store(true, std::memory_order_release);
        });
    }
    for (int i = k_readers; i < k_readers + k_writers; ++i) threads[static_cast<std::size_t>(i)].join();
    done.store(true, std::memory_order_release);
    for (int i = 0; i < k_readers; ++i) threads[static_cast<std::size_t>(i)].join();
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
}

void test_kv_grow_admits_reserved_ctx_above_initial_floor() {
    constexpr int k_floor_pages = 128;
    constexpr int k_reserved_pages = 32000;
    constexpr int k_page_tokens = 16;

    for (int tokens = 16; tokens <= 8193; ++tokens) {
        mem::PoolConfig cfg{};
        cfg.kv.reserved_pages = (tokens + 15) / 16;
        cfg.kv.ctx_tokens = tokens;
        for (int initial : {1, cfg.kv.reserved_pages}) {
            cfg.kv.initial_mapped_pages = initial;
            const auto b = nn::resolve_elastic_ctx_bounds(cfg, 16);
            SEPPIA_TEST_EQ(b.reserved_ctx_tokens, tokens);
            SEPPIA_TEST_EQ(b.initial_mapped_ctx_tokens, std::min(tokens, initial * 16));
            SEPPIA_TEST_EQ(b.initial_kv_pages, initial);
            SEPPIA_TEST_EQ(b.reserved_kv_pages, cfg.kv.reserved_pages);
        }
        ++cfg.kv.reserved_pages;
        SEPPIA_TEST_THROWS((void)nn::resolve_elastic_ctx_bounds(cfg, 16), std::invalid_argument);
    }
    mem::PoolConfig overflow{};
    overflow.kv.reserved_pages = std::numeric_limits<int>::max();
    SEPPIA_TEST_THROWS((void)nn::resolve_elastic_ctx_bounds(overflow, 16), std::overflow_error);

    for (int cap_ctx : {0, 8193, 131072, 262144, 512000, 1048576}) {
        mem::PoolConfig pcfg{};
        pcfg.max_slots = 1;
        pcfg.kv.reserved_pages = k_reserved_pages;
        pcfg.kv.initial_mapped_pages = k_floor_pages;
        const nn::ElasticCtxBounds b =
            nn::resolve_elastic_ctx_bounds(pcfg, k_page_tokens, cap_ctx);
        const int expected_res =
            cap_ctx > 0 ? std::min(cap_ctx, k_reserved_pages * k_page_tokens)
                        : (k_reserved_pages * k_page_tokens);
        SEPPIA_TEST_EQ(b.initial_kv_pages, k_floor_pages);
        SEPPIA_TEST_EQ(b.initial_mapped_ctx_tokens, k_floor_pages * k_page_tokens);
        SEPPIA_TEST_EQ(b.reserved_ctx_tokens, expected_res);
        SEPPIA_TEST_CHECK(b.reserved_ctx_tokens > b.initial_mapped_ctx_tokens);
        SEPPIA_TEST_EQ(b.reserved_kv_pages, (expected_res + k_page_tokens - 1) / k_page_tokens);
    }

    const std::vector<FamilyFixture> families = make_all_family_fixtures();
    const mem::HostSnapshot host = make_host();
    const mem::DeviceSnapshot dev = make_dev(24, 24 * 1024 - 512);

    for (const FamilyFixture& fx : families) {
        kv::Format fmt = kv::Format::int8;
        for (std::size_t fi = 0; fi < kv::k_format_count; ++fi) {
            if (fx.fp.kv_by_format[fi].bytes_per_page() > 0) {
                fmt = static_cast<kv::Format>(fi);
                break;
            }
        }
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 131072};
        req.kv_format = fmt;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.max_decode_m = 1;
        const mem::MemoryPlan mp = mem::plan(std::span(&dev, 1), host, fx.fp, req);
        SEPPIA_TEST_CHECK(mp.is_feasible || !mp.reject_reason.empty());
        if (!mp.is_feasible) continue;

        const mem::KvFormatFootprint& kvf =
            fx.fp.kv_by_format[static_cast<std::size_t>(mp.resolved_kv_format)];
        const std::size_t free_after =
            mem::sat_add(mp.cards[0].estimated_free_vram_bytes,
                          mp.cards[0].kv_initial_mapped_bytes);
        nn::BatchSpec bspec{};
        bspec.max_slots = 4;
        bspec.recommended_max_slots = std::min(4, mp.recommended_max_slots);
        bspec.page_tokens = kvf.page_tokens;
        bspec.kv_page_bytes = kvf.bytes_per_page();
        bspec.max_kv_pages = mp.pool.kv.reserved_pages;
        bspec.slot_state_bytes = fx.fp.bytes_per_slot_state;
        bspec.checkpoint_slots = fx.fp.has_slot_checkpoints ? fx.max_checkpoint_slots : 0;
        bspec.checkpoint_bytes = fx.fp.bytes_per_checkpoint;
        bspec.max_spec_verify_rows = fx.max_spec_verify_rows;
        bspec.spec_verify_row_bytes = fx.spec_verify_row_bytes;

        testing::PoolCase pin{};
        pin.spec = bspec;
        pin.requested_max_batch_slots = 1;
        pin.target_ctx_tokens = mp.pool.kv.ctx_tokens;
        pin.free_vram_bytes = free_after;
        pin.vram_reserve_bytes = mp.cards[0].vram_floor_bytes;
        pin.host_ram_available_bytes = host.mem.available_bytes;
        pin.kv_grow = true;
        pin.kv_initial_mapped_pages = mp.pool.kv.initial_mapped_pages;
        pin.returned_at_growth = mp.kv_elastic_reclaimable_bytes;
        pin.kv_layout = mp.kv_layout;
        const auto pres = testing::resolve(pin);
        const nn::ElasticCtxBounds b = nn::resolve_elastic_ctx_bounds(
            pres, bspec.page_tokens, mp.pool.kv.ctx_tokens);
        SEPPIA_TEST_CHECK(b.initial_mapped_ctx_tokens <= mem::k_kv_grow_steady_tokens);
        SEPPIA_TEST_CHECK(b.initial_mapped_ctx_tokens < b.reserved_ctx_tokens);
        SEPPIA_TEST_CHECK(b.reserved_ctx_tokens >= 65536);

        for (int prompt_len : {4194, 16384, 65536}) {
            std::vector<int32_t> toks(static_cast<std::size_t>(prompt_len), 42);
            engine::validate_prompt(Prompt{toks, {}}, 32, Sampling{}, b.reserved_ctx_tokens, 2048, false, {},
                           false);
        }
    }

    StrictVmmMockRuntime rt(/*max_slots=*/2, /*reserved_pages=*/k_reserved_pages,
                            /*init_pages=*/k_floor_pages, /*max_moe_slots=*/0);
    SEPPIA_TEST_EQ(rt.max_ctx_tokens(), k_reserved_pages * k_page_tokens);
    SEPPIA_TEST_EQ(rt.mapped_pages(), k_floor_pages);

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 2048;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    std::vector<int32_t> p4194(4194, 7);
    const GenerateStats g1 = loop.generate(Prompt{p4194, {}}, 4, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_EQ(g1.generated_tokens, 4);
    SEPPIA_TEST_CHECK(rt.mapped_pages() >= (4194 + 4 + 15) / 16);
    SEPPIA_TEST_EQ(rt.max_ctx_tokens(), k_reserved_pages * k_page_tokens);
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);

    loop.clear_caches(tier::TierMask::l1_vram);
    SEPPIA_TEST_EQ(rt.mapped_pages(), k_floor_pages);
    SEPPIA_TEST_EQ(rt.max_ctx_tokens(), k_reserved_pages * k_page_tokens);

    std::vector<int32_t> p8192(8192, 9);
    const GenerateStats g2 = loop.generate(Prompt{p8192, {}}, 4, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_EQ(g2.generated_tokens, 4);
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
}

std::vector<int32_t> make_conv_tokens(int count, int seed_offset) {
    std::vector<int32_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out[static_cast<std::size_t>(i)] = ((seed_offset * 131 + i * 7) % 900) + 10;
    }
    return out;
}

struct InMemTierDevice final : engine::LoopDevice {
    StrictVmmMockRuntime* rt = nullptr;
    tier::Store* store = nullptr;
    std::size_t per_page_bytes = 64u;
    std::byte fill_byte = std::byte{0x5A};
    std::byte snap_byte = std::byte{0x5A};
    bool with_bg_snapshot = false;
    bool supports_restore = true;
    bool use_pack_unpack = true;
    bool tag_from_first_token = false;
    std::atomic<int>* fail_first_restore_counter = nullptr;
    std::atomic<bool>* inject_transient_refusal = nullptr;
    std::atomic<int>* transient_refusals_hit = nullptr;
    std::atomic<int>* payload_mismatches = nullptr;
    std::chrono::steady_clock::time_point fake_clock_base{};
    std::atomic<int64_t>* fake_clock_ms = nullptr;

    std::chrono::steady_clock::time_point now() const override {
        if (fake_clock_ms != nullptr) {
            return fake_clock_base +
                   std::chrono::milliseconds(fake_clock_ms->load(std::memory_order_acquire));
        }
        return std::chrono::steady_clock::now();
    }

    bool transfer_pages(engine::PageTransfer& req) override {
        if (req.probe_only) {
            if (req.kind == engine::PageTransfer::Kind::park) return store != nullptr;
            if (req.kind == engine::PageTransfer::Kind::snapshot) return with_bg_snapshot;
            if (req.kind == engine::PageTransfer::Kind::restore) return store != nullptr && supports_restore;
            return false;
        }
        if (req.kind == engine::PageTransfer::Kind::park) {
            if (use_pack_unpack && rt) {
                (void)rt->pack_pages(req.page_ids, std::nullopt, nullptr, 0, 0, nullptr);
            }
            const std::byte tag =
                tag_from_first_token
                    ? (req.entry->tokens.empty() ? std::byte{0}
                                                 : static_cast<std::byte>(req.entry->tokens[0] & 0xFF))
                    : fill_byte;
            std::vector<std::byte> blob(req.page_ids.size() * per_page_bytes, tag);
            auto id = store->park_bytes(*req.entry, blob, req.id);
            if (!id.has_value()) return false;
            req.id = *id;
            return true;
        }
        if (req.kind == engine::PageTransfer::Kind::snapshot && with_bg_snapshot) {
            if (use_pack_unpack && rt) {
                (void)rt->pack_pages(req.page_ids, std::nullopt, nullptr, 0, 0, nullptr);
            }
            req.out_blob->assign(req.page_ids.size() * per_page_bytes, snap_byte);
            return true;
        }
        if (req.kind == engine::PageTransfer::Kind::restore && supports_restore) {
            if (fail_first_restore_counter &&
                fail_first_restore_counter->fetch_add(1, std::memory_order_acq_rel) == 0) {
                return false;
            }
            if (inject_transient_refusal &&
                inject_transient_refusal->exchange(false, std::memory_order_acq_rel)) {
                if (transient_refusals_hit) {
                    transient_refusals_hit->fetch_add(1, std::memory_order_relaxed);
                }
                return false;
            }
            const auto m = store->meta(req.id);
            std::vector<std::byte> buf(req.page_ids.size() * per_page_bytes, std::byte{0});
            if (!store->restore_bytes(req.id, buf)) return false;
            if (use_pack_unpack && rt) {
                rt->unpack_pages(req.page_ids, std::nullopt, buf.data(), buf.size(), 0, nullptr);
            }
            if (payload_mismatches && m && !buf.empty()) {
                const std::byte expected =
                    (buf[0] == snap_byte)
                        ? snap_byte
                        : (m->entry.tokens.empty()
                               ? std::byte{0}
                               : static_cast<std::byte>(m->entry.tokens[0] & 0xFF));
                for (std::byte b : buf) {
                    if (b != expected) {
                        payload_mismatches->fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
            }
            return true;
        }
        return false;
    }
};

std::unique_ptr<engine::LoopDevice> make_inmem_tier_ops(StrictVmmMockRuntime& rt,
                                                        InMemTierStore& store,
                                                        bool with_bg_snapshot = false) {
    auto dev = std::make_unique<InMemTierDevice>();
    dev->rt = &rt;
    dev->store = &store;
    dev->with_bg_snapshot = with_bg_snapshot;
    return dev;
}

void test_alternating_conversations_preserve_tier_reuse() {
    constexpr int k_init_pages = 128;
    constexpr int k_reserved_pages = 2048;
    constexpr int k_base_tokens = 4096;

    for (const auto& [ckpt_slots, branch_mode, store_kind, with_bg] :
         std::array<std::tuple<int, nn::BranchMode, tier::Kind, bool>, 3>{
             std::tuple{1, nn::BranchMode::checkpointed, tier::Kind::host_ram, false},
             std::tuple{4, nn::BranchMode::checkpointed, tier::Kind::host_and_disk, true},
             std::tuple{0, nn::BranchMode::any_page, tier::Kind::host_ram, false},
         }) {
        StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                                /*max_moe_slots=*/256, ckpt_slots, branch_mode);
        InMemTierStore store(std::size_t{64} << 20, store_kind);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.idle_vmm_reclaim_ms = 5000;
        engine::Loop loop(rt, nullptr, &store, lcfg, make_inmem_tier_ops(rt, store, with_bg));

        std::vector<int32_t> conv_a = make_conv_tokens(k_base_tokens, 1);
        std::vector<int32_t> conv_b = make_conv_tokens(k_base_tokens, 2);

        const GenerateStats a1 = loop.generate(Prompt{conv_a, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(a1.generated_tokens, 5);
        SEPPIA_TEST_CHECK(rt.mapped_pages() > k_init_pages);
        SEPPIA_TEST_CHECK(rt.live_moe_slots() < rt.max_moe_slots());

        const GenerateStats b1 = loop.generate(Prompt{conv_b, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(b1.generated_tokens, 5);

        std::vector<int32_t> conv_a2 = conv_a;
        const std::vector<int32_t> delta_a2 = make_conv_tokens(128, 11);
        conv_a2.insert(conv_a2.end(), delta_a2.begin(), delta_a2.end());
        const GenerateStats a2 = loop.generate(Prompt{conv_a2, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(a2.reused_tokens >= k_base_tokens - 64);
        SEPPIA_TEST_CHECK(a2.reuse != ReuseMode::none);

        std::vector<int32_t> conv_b2 = conv_b;
        const std::vector<int32_t> delta_b2 = make_conv_tokens(128, 12);
        conv_b2.insert(conv_b2.end(), delta_b2.begin(), delta_b2.end());
        const GenerateStats b2 = loop.generate(Prompt{conv_b2, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(b2.reused_tokens >= k_base_tokens - 64);
        SEPPIA_TEST_CHECK(b2.reuse != ReuseMode::none);

        std::vector<int32_t> conv_a3 = conv_a2;
        const std::vector<int32_t> delta_a3 = make_conv_tokens(128, 21);
        conv_a3.insert(conv_a3.end(), delta_a3.begin(), delta_a3.end());
        const GenerateStats a3 = loop.generate(Prompt{conv_a3, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(a3.reused_tokens >= static_cast<int>(conv_a2.size()) - 64);
        SEPPIA_TEST_CHECK(a3.reuse != ReuseMode::none);

        std::vector<int32_t> conv_b3 = conv_b2;
        const std::vector<int32_t> delta_b3 = make_conv_tokens(128, 22);
        conv_b3.insert(conv_b3.end(), delta_b3.begin(), delta_b3.end());
        const GenerateStats b3 = loop.generate(Prompt{conv_b3, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(b3.reused_tokens >= static_cast<int>(conv_b2.size()) - 64);
        SEPPIA_TEST_CHECK(b3.reuse != ReuseMode::none);

        std::vector<int32_t> short_p(64, 777);
        const GenerateStats sh = loop.generate(Prompt{short_p, {}}, 2, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(sh.generated_tokens, 2);
        SEPPIA_TEST_EQ(rt.mapped_pages(), k_init_pages);
        SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());

        std::vector<int32_t> conv_b4 = conv_b3;
        const std::vector<int32_t> delta_b4 = make_conv_tokens(64, 32);
        conv_b4.insert(conv_b4.end(), delta_b4.begin(), delta_b4.end());
        const GenerateStats b4 = loop.generate(Prompt{conv_b4, {}}, 3, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(b4.reused_tokens >= static_cast<int>(conv_b3.size()) - 64);
        SEPPIA_TEST_EQ(b4.reuse, ReuseMode::parked);

        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_single_conversation_growth_under_elastic_vmm() {
    constexpr int k_init_pages = 128;
    constexpr int k_reserved_pages = 2048;
    constexpr int k_base_tokens = 4096;

    for (bool with_store : {false, true}) {
        StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                                /*max_moe_slots=*/256, /*checkpoint_slots=*/1,
                                nn::BranchMode::checkpointed);
        InMemTierStore store(std::size_t{64} << 20);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.idle_vmm_reclaim_ms = 5000;
        engine::Loop loop(
            rt, nullptr, with_store ? &store : nullptr, lcfg,
            with_store ? make_inmem_tier_ops(rt, store) : std::unique_ptr<engine::LoopDevice>{});

        std::vector<int32_t> turn1 = make_conv_tokens(k_base_tokens, 5);
        std::vector<int32_t> t1_gen;
        VecStream t1_stream{&t1_gen};
        const GenerateStats g1 = loop.generate(Prompt{turn1, {}}, 5, Sampling{}, {}, t1_stream);
        SEPPIA_TEST_EQ(g1.generated_tokens, 5);
        SEPPIA_TEST_CHECK(rt.live_moe_slots() < rt.max_moe_slots());

        const int moe_before = rt.live_moe_slots();
        std::vector<int32_t> turn2 = turn1;
        const std::vector<int32_t> t2_delta = make_conv_tokens(128, 55);
        turn2.insert(turn2.end(), t2_delta.begin(), t2_delta.end());
        const GenerateStats g2 = loop.generate(Prompt{turn2, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(g2.reused_tokens >= k_base_tokens - 64);
        SEPPIA_TEST_EQ(g2.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_CHECK(rt.live_moe_slots() >= moe_before);

        std::vector<int32_t> t3_gen;
        std::vector<int32_t> turn2_verbatim = turn2;
        const std::vector<int32_t> t2b_delta = make_conv_tokens(64, 56);
        turn2_verbatim.insert(turn2_verbatim.end(), t2b_delta.begin(), t2b_delta.end());
        VecStream t3_stream{&t3_gen};
        const GenerateStats g3 =
            loop.generate(Prompt{turn2_verbatim, {}}, 5, Sampling{}, {}, t3_stream);
        SEPPIA_TEST_CHECK(g3.reused_tokens >= static_cast<int>(turn2.size()) - 64);
        SEPPIA_TEST_EQ(g3.reuse, ReuseMode::checkpoint);

        std::vector<int32_t> turn4 = turn2_verbatim;
        turn4.insert(turn4.end(), t3_gen.begin(), t3_gen.end());
        const std::vector<int32_t> t4_delta = make_conv_tokens(64, 57);
        turn4.insert(turn4.end(), t4_delta.begin(), t4_delta.end());
        const GenerateStats g4 = loop.generate(Prompt{turn4, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(g4.reused_tokens >= static_cast<int>(turn2_verbatim.size()));
        SEPPIA_TEST_EQ(g4.reuse, ReuseMode::extend);
        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        loop.kv_pool().verify_invariants();
    }

    {
        StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                                /*max_moe_slots=*/256, /*checkpoint_slots=*/1,
                                nn::BranchMode::checkpointed);
        InMemTierStore store(std::size_t{64} << 20);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.idle_vmm_reclaim_ms = 1;
        engine::Loop loop(rt, nullptr, &store, lcfg, make_inmem_tier_ops(rt, store));

        std::vector<int32_t> turn1 = make_conv_tokens(k_base_tokens, 9);
        const GenerateStats g1 = loop.generate(Prompt{turn1, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(g1.generated_tokens, 5);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (rt.mapped_pages() > k_init_pages && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        SEPPIA_TEST_EQ(rt.mapped_pages(), k_init_pages);
        SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());

        std::vector<int32_t> turn2 = turn1;
        const std::vector<int32_t> delta = make_conv_tokens(96, 99);
        turn2.insert(turn2.end(), delta.begin(), delta.end());
        const GenerateStats g2 = loop.generate(Prompt{turn2, {}}, 3, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(g2.reused_tokens >= k_base_tokens - 64);
        SEPPIA_TEST_EQ(g2.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        loop.kv_pool().verify_invariants();
    }

    {
        StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                                /*max_moe_slots=*/256, /*checkpoint_slots=*/1,
                                nn::BranchMode::checkpointed);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.idle_vmm_reclaim_ms = 0;
        engine::Loop loop(rt, nullptr, nullptr, lcfg);

        std::vector<int32_t> turn1 = make_conv_tokens(k_base_tokens, 15);
        const GenerateStats g1 = loop.generate(Prompt{turn1, {}}, 5, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(g1.generated_tokens, 5);
        for (int i = 0; i < 64; ++i) std::this_thread::yield();

        std::vector<int32_t> turn2 = turn1;
        const std::vector<int32_t> delta = make_conv_tokens(96, 150);
        turn2.insert(turn2.end(), delta.begin(), delta.end());
        const GenerateStats g2 = loop.generate(Prompt{turn2, {}}, 3, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(g2.reused_tokens >= k_base_tokens - 64);
        SEPPIA_TEST_EQ(g2.reuse, ReuseMode::checkpoint);

        std::vector<int32_t> short_p(64, 888);
        const GenerateStats sh = loop.generate(Prompt{short_p, {}}, 2, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(sh.generated_tokens, 2);
        SEPPIA_TEST_EQ(rt.mapped_pages(), k_init_pages);
        SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        loop.kv_pool().verify_invariants();
    }

    {
        StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                                /*max_moe_slots=*/256, /*checkpoint_slots=*/1,
                                nn::BranchMode::checkpointed);
        InMemTierStore store(std::size_t{64} << 20);
        std::atomic<int> restore_calls{0};
        auto dev = std::make_unique<InMemTierDevice>();
        dev->rt = &rt;
        dev->store = &store;
        dev->fail_first_restore_counter = &restore_calls;
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.idle_vmm_reclaim_ms = 5000;
        engine::Loop loop(rt, nullptr, &store, lcfg, std::move(dev));

        std::vector<int32_t> conv_a = make_conv_tokens(k_base_tokens, 41);
        std::vector<int32_t> conv_b = make_conv_tokens(k_base_tokens, 42);
        (void)loop.generate(Prompt{conv_a, {}}, 5, Sampling{}, {}, g_null_stream);
        (void)loop.generate(Prompt{conv_b, {}}, 5, Sampling{}, {}, g_null_stream);

        std::vector<int32_t> a2 = conv_a;
        a2.push_back(501);
        const GenerateStats g_fail = loop.generate(Prompt{a2, {}}, 3, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(g_fail.reuse, ReuseMode::none);

        loop.clear_caches(tier::TierMask::l1_vram);
        std::vector<int32_t> a3 = conv_a;
        a3.push_back(502);
        const GenerateStats g_ok = loop.generate(Prompt{a3, {}}, 3, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(g_ok.reused_tokens >= k_base_tokens - 64);
        SEPPIA_TEST_EQ(g_ok.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        loop.kv_pool().verify_invariants();
    }
}

class HostAndDiskTierStore final : public tier::Store {
  public:
    static constexpr uint64_t k_disk_bit = uint64_t{1} << 63;

    HostAndDiskTierStore(std::size_t host_budget_bytes, std::unique_ptr<tier::Store> disk_store)
        : slab_(host_budget_bytes), buf_(host_budget_bytes, std::byte{0}), disk_(std::move(disk_store)) {}

    tier::Kind kind() const noexcept override { return tier::Kind::host_and_disk; }

    std::optional<tier::PrefixMatch> find_prefix(
        std::span<const int32_t> tokens, int min_tokens, uint64_t tenant_ns = 0,
        std::span<const tier::ImageDigest> images = {}) const override {
        std::lock_guard lk(mu_);
        auto best = slab_.find_prefix(tokens, min_tokens, tenant_ns, images);
        if (disk_) {
            if (auto d = disk_->find_prefix(tokens, min_tokens, tenant_ns, images)) {
                d->id |= k_disk_bit;
                if (!best || d->matched_tokens > best->matched_tokens) best = d;
            }
        }
        return best;
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        std::lock_guard lk(mu_);
        if ((id & k_disk_bit) != 0) {
            if (!disk_) return nullptr;
            auto m = disk_->meta(id & ~k_disk_bit);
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
        std::lock_guard lk(mu_);
        const uint64_t host_prot = (protected_id & k_disk_bit) != 0 ? 0 : protected_id;
        const uint64_t disk_prot = (protected_id & k_disk_bit) != 0 ? (protected_id & ~k_disk_bit) : 0;
        std::vector<tier::SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, blob.size(), &evicted, host_prot);
        spill_locked(evicted, disk_prot);
        if (!alloc) {
            if (disk_) {
                if (auto did = disk_->park_bytes(std::move(entry), blob, disk_prot)) {
                    return *did | k_disk_bit;
                }
            }
            return std::nullopt;
        }
        if (!blob.empty()) std::memcpy(buf_.data() + alloc->offset_bytes, blob.data(), blob.size());
        return alloc->id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lk(mu_);
        if ((id & k_disk_bit) != 0) {
            if (!disk_) return false;
            const uint64_t did = id & ~k_disk_bit;
            const auto dmeta = disk_->meta(did);
            if (!dmeta || out_blob.size() != dmeta->payload_bytes) return false;
            if (!disk_->restore_bytes(did, out_blob)) return false;
            ++disk_restores_;
            tier::Entry promoted = dmeta->entry;
            std::vector<tier::SlabEvicted> evicted;
            auto alloc = slab_.alloc(promoted, out_blob.size(), &evicted, 0);
            spill_locked(evicted, did);
            if (alloc && !out_blob.empty()) {
                std::memcpy(buf_.data() + alloc->offset_bytes, out_blob.data(), out_blob.size());
            }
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
        std::lock_guard lk(mu_);
        if ((id & k_disk_bit) != 0) {
            if (disk_) disk_->remove(id & ~k_disk_bit);
            return;
        }
        (void)slab_.free(id);
    }

    void clear(tier::TierMask mask = tier::TierMask::all) override {
        std::lock_guard lk(mu_);
        if (tier::has_tier(mask, tier::TierMask::l2_ram)) (void)slab_.clear();
        if (tier::has_tier(mask, tier::TierMask::l3_disk) && disk_) disk_->clear(mask);
    }

    tier::Stats stats() const override {
        std::lock_guard lk(mu_);
        tier::Stats s{};
        s.host = slab_.usage();
        if (disk_) s.disk = disk_->stats().disk;
        return s;
    }

    std::vector<std::shared_ptr<const tier::Meta>> list_entries() const override {
        std::lock_guard lk(mu_);
        std::vector<std::shared_ptr<const tier::Meta>> out;
        for (const tier::SlabAllocation& a : slab_.list_mru()) {
            if (a.meta) out.push_back(a.meta);
        }
        if (disk_) {
            for (const auto& dm : disk_->list_entries()) {
                auto tagged = std::make_shared<tier::Meta>(*dm);
                tagged->id |= k_disk_bit;
                out.push_back(std::move(tagged));
            }
        }
        return out;
    }

    int disk_restores() const {
        std::lock_guard lk(mu_);
        return disk_restores_;
    }

  private:
    void spill_locked(const std::vector<tier::SlabEvicted>& evicted, uint64_t disk_prot) {
        if (!disk_) return;
        for (const tier::SlabEvicted& ev : evicted) {
            if (!ev.meta) continue;
            const std::span<const std::byte> slice(buf_.data() + ev.offset_bytes, ev.payload_bytes);
            (void)disk_->park_bytes(ev.meta->entry, slice, disk_prot);
        }
    }

    mutable std::mutex mu_;
    tier::Slab slab_;
    std::vector<std::byte> buf_;
    std::unique_ptr<tier::Store> disk_;
    int disk_restores_ = 0;
};

void test_three_tier_vram_ram_disk_roundtrip() {
    constexpr int k_init_pages = 128;
    constexpr int k_reserved_pages = 2048;
    constexpr int k_base_tokens = 4096;
    constexpr std::size_t k_page_blob_bytes = 64u;
    constexpr std::size_t k_one_conv_bytes = (k_base_tokens / 16) * k_page_blob_bytes;

    test::TempDir tmp("vmm_3tier_roundtrip");
    tier::Fingerprint fp{};
    fp.model_hash = 0x46304630ULL;
    fp.kv_format = kv::Format::fp8;
    auto disk = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
    HostAndDiskTierStore store(k_one_conv_bytes + 512u, std::move(disk));

    StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                            /*max_moe_slots=*/256, /*checkpoint_slots=*/1,
                            nn::BranchMode::checkpointed);

    std::atomic<int> payload_mismatches{0};

    auto dev = std::make_unique<InMemTierDevice>();
    dev->rt = &rt;
    dev->store = &store;
    dev->per_page_bytes = k_page_blob_bytes;
    dev->snap_byte = std::byte{0xA5};
    dev->with_bg_snapshot = true;
    dev->tag_from_first_token = true;
    dev->payload_mismatches = &payload_mismatches;

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 2048;
    lcfg.idle_vmm_reclaim_ms = 5000;
    engine::Loop loop(rt, nullptr, &store, lcfg, std::move(dev));

    std::vector<int32_t> conv_a = make_conv_tokens(k_base_tokens, 101);
    std::vector<int32_t> conv_b = make_conv_tokens(k_base_tokens, 202);
    std::vector<int32_t> conv_c = make_conv_tokens(k_base_tokens, 303);

    const GenerateStats a1 = loop.generate(Prompt{conv_a, {}}, 5, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_EQ(a1.generated_tokens, 5);
    SEPPIA_TEST_CHECK(rt.mapped_pages() > k_init_pages);
    SEPPIA_TEST_CHECK(rt.live_moe_slots() < rt.max_moe_slots());

    (void)loop.generate(Prompt{conv_b, {}}, 5, Sampling{}, {}, g_null_stream);
    (void)loop.generate(Prompt{conv_c, {}}, 5, Sampling{}, {}, g_null_stream);

    const auto st_after_c1 = store.stats();
    SEPPIA_TEST_CHECK(st_after_c1.host.has_value());
    SEPPIA_TEST_CHECK(st_after_c1.disk.has_value());

    std::vector<int32_t> conv_a2 = conv_a;
    const std::vector<int32_t> delta_a2 = make_conv_tokens(96, 111);
    conv_a2.insert(conv_a2.end(), delta_a2.begin(), delta_a2.end());
    const GenerateStats a2 = loop.generate(Prompt{conv_a2, {}}, 5, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_CHECK(a2.reused_tokens >= k_base_tokens - 64);
    SEPPIA_TEST_EQ(a2.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(a2.reuse_location, tier::Location::disk);
    SEPPIA_TEST_CHECK(store.disk_restores() >= 1);

    std::vector<int32_t> conv_b2 = conv_b;
    const std::vector<int32_t> delta_b2 = make_conv_tokens(96, 222);
    conv_b2.insert(conv_b2.end(), delta_b2.begin(), delta_b2.end());
    const GenerateStats b2 = loop.generate(Prompt{conv_b2, {}}, 5, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_CHECK(b2.reused_tokens >= k_base_tokens - 64);
    SEPPIA_TEST_EQ(b2.reuse, ReuseMode::parked);

    std::vector<int32_t> short_p(64, 909);
    (void)loop.generate(Prompt{short_p, {}}, 2, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_EQ(rt.mapped_pages(), k_init_pages);
    SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());

    std::vector<int32_t> conv_c2 = conv_c;
    const std::vector<int32_t> delta_c2 = make_conv_tokens(96, 333);
    conv_c2.insert(conv_c2.end(), delta_c2.begin(), delta_c2.end());
    const GenerateStats c2 = loop.generate(Prompt{conv_c2, {}}, 3, Sampling{}, {}, g_null_stream);
    SEPPIA_TEST_CHECK(c2.reused_tokens >= k_base_tokens - 64);
    SEPPIA_TEST_EQ(c2.reuse, ReuseMode::parked);

    SEPPIA_TEST_EQ(payload_mismatches.load(std::memory_order_relaxed), 0);
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
    loop.kv_pool().verify_invariants();
}

class MockHybridDrafter final : public spec::Drafter {
  public:
    spec::Kind kind() const noexcept override { return spec::Kind::hybrid; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 4; }
    uint64_t fingerprint_hash() const noexcept override { return 0x4630D4A7ULL; }
    spec::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    spec::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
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
};

void test_randomized_vmm_tier_state_machine_property_suite() {
    constexpr int k_init_pages = 128;
    constexpr int k_reserved_pages = 4608;
    constexpr std::size_t k_page_blob_bytes = 32u;

    struct SuiteCase {
        uint32_t seed;
        int num_convs;
        int ckpt_slots;
        nn::BranchMode branch_mode;
        bool use_hybrid_drafter;
        int steps;
    };
    const std::array<SuiteCase, 4> cases{{
        {0x46300001u, 3, 1, nn::BranchMode::checkpointed, false, 70},
        {0x46300002u, 4, 4, nn::BranchMode::checkpointed, false, 70},
        {0x46300003u, 5, 2, nn::BranchMode::checkpointed, true, 70},
        {0x46300004u, 6, 0, nn::BranchMode::any_page, false, 60},
    }};

    for (const SuiteCase& sc : cases) {
        std::mt19937 rng(sc.seed);
        test::TempDir tmp("vmm_prop_" + std::to_string(sc.seed));
        tier::Fingerprint fp{};
        fp.model_hash = 0x46300000ULL ^ sc.seed;
        fp.kv_format = kv::Format::fp8;
        constexpr std::size_t k_host_budget = 192u * 1024u;
        constexpr std::size_t k_disk_budget = std::size_t{64} << 20;
        auto disk = tier::disk::open(tmp.path(), k_disk_budget, fp);
        HostAndDiskTierStore store(k_host_budget, std::move(disk));

        StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                                /*max_moe_slots=*/256, sc.ckpt_slots, sc.branch_mode);
        MockHybridDrafter drafter;
        if (sc.use_hybrid_drafter) rt.bind_drafter(&drafter);

        std::atomic<int64_t> fake_clock_ms{1000};
        const auto base_tp = std::chrono::steady_clock::now();

        std::atomic<bool> inject_transient_refusal{false};
        std::atomic<int> payload_mismatches{0};
        std::atomic<int> transient_refusals_hit{0};

        auto dev = std::make_unique<InMemTierDevice>();
        dev->rt = &rt;
        dev->store = &store;
        dev->per_page_bytes = k_page_blob_bytes;
        dev->snap_byte = std::byte{0xC3};
        dev->with_bg_snapshot = true;
        dev->tag_from_first_token = true;
        dev->inject_transient_refusal = &inject_transient_refusal;
        dev->transient_refusals_hit = &transient_refusals_hit;
        dev->payload_mismatches = &payload_mismatches;
        dev->fake_clock_base = base_tp;
        dev->fake_clock_ms = &fake_clock_ms;

        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 4096;
        lcfg.min_park_tokens = 256;
        lcfg.idle_vmm_reclaim_ms = 5000;
        engine::Loop loop(rt, sc.use_hybrid_drafter ? &drafter : nullptr, &store, lcfg,
                          std::move(dev));

        struct ConvModel {
            std::vector<int32_t> tokens;
            std::vector<int32_t> last_gen;
            int known_checkpoint_tokens = 0;
            bool initialized = false;
        };
        std::vector<ConvModel> convs(static_cast<std::size_t>(sc.num_convs));
        const std::array<int, 8> length_buckets{32, 128, 512, 2048, 3072, 6144, 16384, 65536};

        int verified_reuse_hits = 0;
        int cancelled_steps = 0;
        int idle_advances = 0;
        bool saw_65k = false;

        for (int step = 0; step < sc.steps; ++step) {
            const int cid = static_cast<int>(rng() % static_cast<uint32_t>(sc.num_convs));
            ConvModel& cm = convs[static_cast<std::size_t>(cid)];

            if (step > 0 && (rng() % 5 == 0)) {
                const int64_t wait_ms = (rng() % 2 == 0) ? 1000 : 7500;
                fake_clock_ms.fetch_add(wait_ms, std::memory_order_acq_rel);
                ++idle_advances;
            }

            if (!cm.initialized) {
                const int init_len =
                    (!saw_65k && step == 0)
                        ? 65536
                        : length_buckets[static_cast<std::size_t>(rng() % length_buckets.size())];
                if (init_len >= 65536) saw_65k = true;
                cm.tokens = make_conv_tokens(init_len, (cid + 1) * 97 + static_cast<int>(sc.seed & 31u));
                cm.tokens[0] = 10 + cid;
                cm.initialized = true;
            } else {
                if ((rng() % 2 == 0) && !cm.last_gen.empty() &&
                    static_cast<int>(cm.tokens.size() + cm.last_gen.size()) + 256 <
                        k_reserved_pages * 16) {
                    cm.tokens.insert(cm.tokens.end(), cm.last_gen.begin(), cm.last_gen.end());
                }
                const int add_len = 16 + static_cast<int>(rng() % 240);
                if (static_cast<int>(cm.tokens.size()) + add_len + 32 < k_reserved_pages * 16) {
                    const std::vector<int32_t> delta =
                        make_conv_tokens(add_len, step * 31 + cid * 13);
                    cm.tokens.insert(cm.tokens.end(), delta.begin(), delta.end());
                }
            }

            const int prev_known = cm.known_checkpoint_tokens;
            const bool do_cancel = (step > 2) && (rng() % 9 == 0);
            const bool arm_refusal = (!do_cancel) && (prev_known >= 256) && (rng() % 8 == 0);
            if (arm_refusal) {
                inject_transient_refusal.store(true, std::memory_order_release);
            }

            std::atomic<uint8_t> cancel_flag{0};
            std::vector<int32_t> gen_out;
            const int max_new = 2 + static_cast<int>(rng() % 7);
            VecStream strm{&gen_out, &cancel_flag, do_cancel};
            const GenerateStats st = loop.generate(
                Prompt{cm.tokens, {}}, max_new, Sampling{}, {}, strm, CancelToken{&cancel_flag});

            const bool refusal_fired =
                arm_refusal && !inject_transient_refusal.exchange(false, std::memory_order_acq_rel);

            if (do_cancel) {
                ++cancelled_steps;
                SEPPIA_TEST_EQ(st.finish, FinishReason::cancelled);
                cm.last_gen.clear();
            } else {
                cm.last_gen = std::move(gen_out);
                if (refusal_fired) {
                    SEPPIA_TEST_EQ(st.reuse, ReuseMode::none);
                    SEPPIA_TEST_CHECK(store.find_prefix(cm.tokens, 256).has_value());
                } else if (prev_known >= 256 &&
                           static_cast<int>(cm.tokens.size()) > prev_known) {
                    SEPPIA_TEST_CHECK(st.reuse != ReuseMode::none);
                    SEPPIA_TEST_CHECK(st.reused_tokens >= prev_known - 32);
                    ++verified_reuse_hits;
                }
                const int prompt_len = static_cast<int>(cm.tokens.size());
                if (prompt_len >= 256) {
                    const int aligned_saved = std::max(0, ((prompt_len - 1) / 16) * 16 - 16);
                    cm.known_checkpoint_tokens =
                        std::max(cm.known_checkpoint_tokens, aligned_saved);
                }
            }

            SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
            SEPPIA_TEST_EQ(payload_mismatches.load(std::memory_order_relaxed), 0);
            const engine::KvPoolStats ks = loop.kv_pool().stats();
            SEPPIA_TEST_CHECK(ks.active_slots <= 1);
            SEPPIA_TEST_EQ(ks.free_pages + ks.active_pages + ks.cached_unpinned_pages,
                           ks.mapped_pages);
            SEPPIA_TEST_CHECK(ks.mapped_pages <= rt.mapped_pages());
            const tier::Stats ts = store.stats();
            SEPPIA_TEST_CHECK(ts.host.has_value() &&
                              ts.host->used_bytes <= ts.host->budget_bytes);
            SEPPIA_TEST_CHECK(ts.disk.has_value() &&
                              ts.disk->used_bytes <= ts.disk->budget_bytes);
            loop.kv_pool().verify_invariants();
        }

        SEPPIA_TEST_CHECK(verified_reuse_hits >= 15);
        SEPPIA_TEST_CHECK(cancelled_steps >= 1);
        SEPPIA_TEST_CHECK(idle_advances >= 1);

        std::vector<int32_t> short_tail(64, 991);
        (void)loop.generate(Prompt{short_tail, {}}, 2, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(rt.mapped_pages(), k_init_pages);
        SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
        loop.clear_caches(tier::TierMask::l1_vram);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_pages, 0);
        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_vision_bg_park_and_shrink_protected_id() {
    {
        test::TempDir tmp("vmm_vision_bg");
        tier::Fingerprint fp{};
        fp.model_hash = 0x46307151ULL;
        fp.kv_format = kv::Format::fp8;
        auto disk = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        HostAndDiskTierStore store(std::size_t{1} << 20, std::move(disk));
        StrictVmmMockRuntime rt(/*max_slots=*/2, /*reserved_pages=*/512, /*init_pages=*/64,
                                /*max_moe_slots=*/256, /*checkpoint_slots=*/0,
                                nn::BranchMode::any_page);
        rt.enable_vision();

        auto dev = std::make_unique<InMemTierDevice>();
        dev->store = &store;
        dev->per_page_bytes = 32u;
        dev->fill_byte = std::byte{0x42};
        dev->snap_byte = std::byte{0x42};
        dev->with_bg_snapshot = true;
        dev->use_pack_unpack = false;

        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 256;
        engine::Loop loop(rt, nullptr, &store, lcfg, std::move(dev));

        std::vector<int32_t> shared_tokens = make_conv_tokens(512, 77);
        shared_tokens[0] = -1;
        auto rgb1 = std::make_shared<std::vector<uint8_t>>(32u * 32u * 3u, uint8_t{0x11});
        auto rgb2 = std::make_shared<std::vector<uint8_t>>(32u * 32u * 3u, uint8_t{0xAA});
        auto rgb3 = std::make_shared<std::vector<uint8_t>>(32u * 32u * 3u, uint8_t{0x55});
        const std::array<PromptImage, 1> imgs1{PromptImage{0, 32, 32, rgb1}};
        const std::array<PromptImage, 1> imgs2{PromptImage{0, 32, 32, rgb2}};
        const std::array<PromptImage, 1> imgs3{PromptImage{0, 32, 32, rgb3}};

        (void)loop.generate(Prompt{shared_tokens, imgs1}, 3, Sampling{}, {}, g_null_stream);
        (void)loop.generate(Prompt{shared_tokens, imgs2}, 3, Sampling{}, {}, g_null_stream);
        (void)loop.generate(Prompt{make_conv_tokens(64, 999), {}}, 2, Sampling{}, {}, g_null_stream);
        (void)loop.force_park_to_disk();
        loop.clear_caches(tier::TierMask::l1_vram);

        std::vector<int32_t> q = shared_tokens;
        q.push_back(999);
        const GenerateStats r1 = loop.generate(Prompt{q, imgs1}, 2, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(r1.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(r1.reused_tokens, 512);
        const GenerateStats r2 = loop.generate(Prompt{q, imgs2}, 2, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(r2.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(r2.reused_tokens, 512);
        const GenerateStats r3 = loop.generate(Prompt{q, imgs3}, 2, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(r3.reuse, ReuseMode::none);
        SEPPIA_TEST_EQ(r3.reused_tokens, 0);

        loop.clear_caches(tier::TierMask::all);
        (void)loop.generate(Prompt{shared_tokens, imgs3}, 0, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(loop.force_park_to_disk(), std::size_t{0});
        SEPPIA_TEST_CHECK(store.list_entries().empty());
    }

    {
        constexpr int k_init_pages = 128;
        constexpr int k_reserved_pages = 1024;
        constexpr std::size_t k_page_bytes = 64u;
        InMemTierStore tight_store(256u * k_page_bytes + 512u);
        StrictVmmMockRuntime rt(/*max_slots=*/2, k_reserved_pages, k_init_pages,
                                /*max_moe_slots=*/256, /*checkpoint_slots=*/2,
                                nn::BranchMode::checkpointed);

        auto dev = std::make_unique<InMemTierDevice>();
        dev->store = &tight_store;
        dev->per_page_bytes = k_page_bytes;
        dev->fill_byte = std::byte{0x55};
        dev->use_pack_unpack = false;

        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.min_park_tokens = 256;
        engine::Loop loop(rt, nullptr, &tight_store, lcfg, std::move(dev));

        const std::vector<int32_t> small_s = make_conv_tokens(512, 41);
        const std::vector<int32_t> large_l = make_conv_tokens(4096, 82);

        (void)loop.generate(Prompt{small_s, {}}, 3, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(loop.force_park_to_disk() >= 1);
        loop.clear_caches(tier::TierMask::l1_vram);

        (void)loop.generate(Prompt{large_l, {}}, 3, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_CHECK(rt.mapped_pages() > k_init_pages);
        SEPPIA_TEST_CHECK(rt.live_moe_slots() < rt.max_moe_slots());

        std::vector<int32_t> small_s2 = small_s;
        small_s2.push_back(777);
        const GenerateStats s2 = loop.generate(Prompt{small_s2, {}}, 2, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(s2.reuse, ReuseMode::parked);
        SEPPIA_TEST_CHECK(s2.reused_tokens >= 496);
        SEPPIA_TEST_EQ(rt.mapped_pages(), k_init_pages);
        SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        loop.kv_pool().verify_invariants();
    }
}

mem::Snapshot loan_budget(std::size_t spare) {
    return {{{{mem::ResourceKind::device, 0}, {.free_bytes = spare}}}};
}

void test_elastic_vmm_limits() {
    constexpr std::size_t k_max_bytes = std::numeric_limits<std::size_t>::max();
    constexpr int k_max_slots = std::numeric_limits<int>::max();
    models::ElasticRequest in{};
    in.max_pages = 3;
    in.target_pages = 2;
    in.budget = loan_budget(k_max_bytes);

    std::array<models::KvPlaneSpec, 2> kv{{
        {.page_stride_bytes = 1, .granularity_bytes = 1},
        {.page_stride_bytes = k_max_bytes / 2 + 1, .granularity_bytes = 1},
    }};
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::overflow_error);
    kv[1].page_stride_bytes = k_max_bytes / 2;
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::overflow_error);
    kv[0].is_fallback = true;
    kv[1].granularity_bytes = 4;
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::overflow_error);
    kv[1].granularity_bytes = 1;
    SEPPIA_TEST_EQ(models::plan_elastic_step(in, kv, {}).kv_delta_bytes, k_max_bytes - 1);
    in.budget.limits.front().account.owned_bytes = 2;
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::overflow_error);
    in.budget = loan_budget(k_max_bytes);
    kv[1].granularity_bytes = 0;
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::invalid_argument);
    in.shrink = true;
    const auto empty = models::plan_elastic_step(in, kv, {});
    SEPPIA_TEST_CHECK(empty.is_noop);
    SEPPIA_TEST_EQ(empty.clamped_target_pages, 0);
    in.current_mapped_pages = 3;
    kv[1].granularity_bytes = 4;
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::overflow_error);
    kv.fill({.mapped_bytes = k_max_bytes, .page_stride_bytes = 1, .granularity_bytes = 1});
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::overflow_error);

    moe::PlaneSpec mp{.stride_bytes = 1, .granularity_bytes = 1, .fetch_scratch_slots = 2};
    SEPPIA_TEST_EQ(moe::plane_target_bytes(mp, k_max_slots),
                   static_cast<std::size_t>(k_max_slots) + 2);
    mp.stride_bytes = k_max_bytes / 2;
    SEPPIA_TEST_THROWS(moe::plane_target_bytes(mp, 1), std::overflow_error);
    mp.granularity_bytes = 4;
    SEPPIA_TEST_THROWS(moe::plane_target_bytes(mp, 0), std::overflow_error);
    mp.granularity_bytes = 0;
    SEPPIA_TEST_THROWS(moe::plane_target_bytes(mp, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(moe::plane_target_bytes(mp, -1), std::invalid_argument);
    SEPPIA_TEST_THROWS(models::kv_plane_target_bytes(kv[0], -1), std::invalid_argument);
}

void test_retained_chunks() {
    constexpr std::size_t k_mapped = 32;
    constexpr int k_pages = 16;
    constexpr int k_slots = 15;
    for (unsigned cuts = 0; cuts < 128; ++cuts) {
        std::vector<std::size_t> chunks;
        std::size_t prev = 0;
        for (std::size_t end = 4; end <= k_mapped; end += 4) {
            if (end == k_mapped || (cuts & (1u << (end / 4 - 1)))) {
                chunks.push_back(end - prev);
                prev = end;
            }
        }
        for (std::size_t used = 0; used <= k_mapped; ++used) {
            const models::KvPlaneSpec kv{
                .mapped_bytes = k_mapped,
                .page_stride_bytes = 2,
                .granularity_bytes = 4,
                .used_bytes = used,
                .chunks = chunks,
                .reserved_bytes = k_mapped,
            };
            moe::PlaneSpec mp{
                .mapped_bytes = k_mapped,
                .stride_bytes = 2,
                .granularity_bytes = 4,
                .fetch_scratch_slots = 1,
                .max_slots = k_slots,
                .used_bytes = used,
                .chunks = chunks,
                .reserved_bytes = k_mapped,
            };
            const std::span<const moe::PlaneSpec> planes(&mp, 1);
            const auto retained = [&](int pages) {
                std::size_t total = 0;
                for (std::size_t bytes : chunks) {
                    if (total >= std::max(used, static_cast<std::size_t>(pages) * 2)) break;
                    total += bytes;
                }
                return total;
            };
            for (int pages = 1; pages <= k_pages; ++pages) {
                models::ElasticRequest in{};
                in.shrink = true;
                in.budget = loan_budget(0);
                in.current_mapped_pages = k_pages;
                in.target_pages = pages;
                const auto step = models::plan_elastic_step(in, std::span(&kv, 1), {});
                const std::size_t kept = retained(pages);
                SEPPIA_TEST_EQ(step.kv_delta_bytes, k_mapped - kept);
                SEPPIA_TEST_EQ(models::kv_plane_target_bytes(kv, pages), kept);
                SEPPIA_TEST_EQ(moe::plane_target_bytes(mp, pages - 1), kept);
            }
            SEPPIA_TEST_THROWS(models::kv_plane_target_bytes(kv, k_pages + 1), std::length_error);
            mp.is_fallback = true;
            SEPPIA_TEST_EQ(moe::plane_target_bytes(mp, 0), k_mapped);
        }
    }
}

void test_cache_prefix_fit() {
    constexpr std::array<mem::CacheLayer, 2> layers{{{2, 1, 4, 1}, {4, 1, 4, 1}}};
    constexpr std::array<moe::PlaneSpec, 3> planes{{
        {.mapped_bytes = 16, .stride_bytes = 9, .granularity_bytes = 16, .max_slots = 4},
        {.mapped_bytes = 8, .stride_bytes = 4, .granularity_bytes = 8, .max_slots = 4},
        {.mapped_bytes = 8, .stride_bytes = 8, .granularity_bytes = 8, .max_slots = 4,
         .layer_index = 1},
    }};
    for (std::size_t spare = 0; spare <= 80; ++spare) {
        for (bool capped : {false, true}) {
            const mem::Snapshot observed{{{{mem::ResourceKind::device, 7},
                                           {.free_bytes = (capped ? 80 : spare) + 10,
                                            .floor_bytes = 10,
                                            .owned_bytes = 32,
                                            .cap_bytes = (capped ? spare : 80) + 34,
                                            .pending_owned_bytes = 2}}}};
            std::vector<int> expected{1, 1};
            for (int n = 1; n <= 6; ++n) {
                const int a = 1 + (n + 1) / 2;
                const int b = 1 + n / 2;
                const auto bytes = static_cast<std::size_t>(
                    16 * ((a * 9 + 15) / 16) + 8 * ((a * 4 + 7) / 8) + b * 8);
                if (bytes - 32 <= spare) expected = {a, b};
            }
            const auto actual = moe::fit_cache_prefix(observed, 7, layers, planes);
            SEPPIA_TEST_CHECK(actual == expected);
        }
    }
}

void test_loan_order_and_limits() {
    constexpr std::size_t g = 4;
    std::array<models::KvPlaneSpec, 2> kv{{
        {.page_stride_bytes = 2 * g, .granularity_bytes = g},
        {.page_stride_bytes = g, .granularity_bytes = g},
    }};
    models::ElasticRequest in{.target_pages = 1};
    for (bool reverse : {false, true}) {
        for (int first_device : {0, 1}) {
            std::array<cuda::VmmExtent, 2> pool{{{2 * g, first_device}, {g, 0}}};
            if (reverse) std::ranges::reverse(pool);
            in.reservoir = pool;
            const auto need = reverse && !first_device ? 0u : 2 * g;
            for (std::size_t free = 0; free <= 3 * g; ++free) {
                for (std::size_t cap = 0; cap <= 3 * g; ++cap) {
                    for (std::size_t process = 0; process <= 3 * g; ++process) {
                        in.budget.limits = {
                            {{mem::ResourceKind::device, 0},
                             {.free_bytes = free + 5, .floor_bytes = 3, .owned_bytes = 3 * g,
                              .cap_bytes = cap + 3 * g + 2, .pending_bytes = 1,
                              .pending_owned_bytes = 2, .charged_bytes = 1}},
                            {{mem::ResourceKind::process, 0},
                             {.free_bytes = 64, .owned_bytes = 4 * g,
                              .cap_bytes = process + 4 * g + 2, .pending_bytes = 1,
                              .pending_owned_bytes = 2}},
                        };
                        const auto plan = models::plan_elastic_step(in, kv, {});
                        SEPPIA_TEST_EQ(plan.cold_bytes, need);
                        SEPPIA_TEST_EQ(static_cast<bool>(plan.fit),
                                       need <= std::min({free, cap, process}));
                        SEPPIA_TEST_EQ(plan.targets[0].borrowed.at(0),
                                       reverse && first_device ? 0u : 1u);
                        SEPPIA_TEST_EQ(plan.targets[1].borrowed.size(), need == 0 ? 1u : 0u);
                    }
                }
            }
        }
    }

    const std::array<cuda::VmmExtent, 2> warm{{{g, 0}, {2 * g, 0}}};
    in.reservoir = warm;
    in.budget = loan_budget(0);
    in.budget.limits.front().account.floor_bytes = 1;
    const auto zero_cold = models::plan_elastic_step(in, kv, {});
    SEPPIA_TEST_EQ(zero_cold.cold_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(zero_cold.fit.status, mem::FitStatus::fits);
    SEPPIA_TEST_EQ(zero_cold.fit.shortfall_bytes, std::size_t{0});
    in.reservoir = std::span(warm).first(1);
    const auto debt = models::plan_elastic_step(in, kv, {});
    SEPPIA_TEST_EQ(debt.cold_bytes, 2 * g);
    SEPPIA_TEST_EQ(debt.fit.status, mem::FitStatus::exhausted);
    SEPPIA_TEST_EQ(debt.fit.shortfall_bytes, 2 * g + 1);
    in.reservoir = warm;
    in.budget.limits.front().is_resolved = false;
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::runtime_error);
    kv[0].reserved_bytes = 2 * g - 1;
    SEPPIA_TEST_THROWS(models::plan_elastic_step(in, kv, {}), std::length_error);
}

void test_partial_cache_restoration() {
    constexpr std::size_t g = 16;
    constexpr std::array<std::size_t, 4> chunks{g, g, g, g};
    constexpr std::array<mem::CacheLayer, 1> layers{{{7, 1, 4, 1}}};
    std::array<int, 1> live{4};
    std::array<moe::PlaneSpec, 1> cache{{
        {.mapped_bytes = 4 * g, .stride_bytes = g, .granularity_bytes = g, .max_slots = 4,
         .chunks = chunks},
    }};
    const std::array<models::KvPlaneSpec, 1> kv{{
        {.mapped_bytes = g, .page_stride_bytes = g, .granularity_bytes = g},
    }};
    models::ElasticRequest in{.current_mapped_pages = 1, .max_pages = 3, .target_pages = 3,
                               .budget = loan_budget(0), .layers = layers, .live = live};
    const auto loan = models::plan_elastic_step(in, kv, cache);
    SEPPIA_TEST_CHECK(loan.fit);
    SEPPIA_TEST_EQ(loan.counts.at(0), 2);
    SEPPIA_TEST_EQ(loan.targets.at(1).donated, std::size_t{2});
    SEPPIA_TEST_EQ(loan.targets.at(0).borrowed.size(), std::size_t{2});
    in.current_mapped_pages = 3;
    in.shrink = true;
    live[0] = 2;
    for (int want : {2, 3, 4, 4}) {
        in.budget = loan_budget(want == 2 ? g - 1 : g);
        cache[0].mapped_bytes = static_cast<std::size_t>(live[0]) * g;
        cache[0].chunks = std::span(chunks).first(static_cast<std::size_t>(live[0]));
        const auto restore = models::plan_elastic_step(in, {}, cache);
        SEPPIA_TEST_EQ(restore.clamped_target_pages, 3);
        SEPPIA_TEST_EQ(restore.is_noop, want == live[0]);
        if (!restore.is_noop) {
            SEPPIA_TEST_CHECK(restore.fit);
            SEPPIA_TEST_EQ(restore.counts.at(0), want);
            live[0] = want;
        }
    }
    const std::array<mem::CacheLayer, 2> pair{{{3, 1, 2, 1}, {9, 1, 2, 1}}};
    std::array<int, 2> counts{1, 1};
    std::array<moe::PlaneSpec, 2> planes{{
        {.mapped_bytes = g, .stride_bytes = g, .granularity_bytes = g, .max_slots = 2},
        {.mapped_bytes = g, .stride_bytes = g, .granularity_bytes = g, .max_slots = 2,
         .layer_index = 1},
    }};
    in.layers = pair;
    in.live = counts;
    const auto first = models::plan_elastic_step(in, {}, planes);
    SEPPIA_TEST_CHECK((first.counts == std::vector<int>{2, 1}));
    counts[0] = 2;
    planes[0].mapped_bytes = 2 * g;
    const auto second = models::plan_elastic_step(in, {}, planes);
    SEPPIA_TEST_CHECK((second.counts == std::vector<int>{2, 2}));
}

void test_multi_plane_edges() {
    constexpr std::size_t k_pages = 16;
    constexpr std::size_t k_strides = 33;
    constexpr std::size_t k_granularities = 19;
    std::size_t checked = 0;
    for (std::size_t stride = 1; stride <= k_strides; ++stride) {
        for (std::size_t gran = 1; gran <= k_granularities; ++gran) {
            const auto mapped = [=](std::size_t pages) {
                return std::array<std::size_t, 2>{
                    (pages * stride + gran - 1) / gran * gran,
                    (pages * (k_strides + 1 - stride) + 22) / 23 * 23,
                };
            };
            for (std::size_t cur = 1; cur <= k_pages; ++cur) {
                const auto before = mapped(cur);
                const std::array<models::KvPlaneSpec, 3> kv{{
                    {before[0], stride, gran},
                    {before[1], k_strides + 1 - stride, 23},
                    {999, 312, 0, true},
                }};
                for (int target = -1; target <= static_cast<int>(k_pages) + 1; ++target) {
                    models::ElasticRequest in{};
                    in.current_mapped_pages = static_cast<int>(cur);
                    in.max_pages = static_cast<int>(k_pages);
                    in.target_pages = target;


                    const int grow_to = std::clamp(target, in.current_mapped_pages, in.max_pages);
                    const auto after = mapped(static_cast<std::size_t>(grow_to));
                    const std::size_t delta = after[0] + after[1] - before[0] - before[1];
                    const std::size_t need = delta;
                    for (std::size_t avail : {need ? need - 1 : 0, need, need + 1}) {
                        for (std::size_t cached : {std::size_t{0}, avail / 2, avail}) {
                            const std::array<cuda::VmmExtent, 1> handle{{{cached, 0}}};
                            in.reservoir = std::span(handle).first(cached ? 1 : 0);
                            in.budget = loan_budget(avail - cached);
                            const auto step = models::plan_elastic_step(in, kv, {});
                            SEPPIA_TEST_EQ(step.is_noop, grow_to == in.current_mapped_pages);
                            SEPPIA_TEST_EQ(step.clamped_target_pages, grow_to);
                            SEPPIA_TEST_EQ(step.kv_delta_bytes, delta);
                            const bool reused = (cached <= after[0] - before[0] && cached % gran == 0) ||
                                                (cached <= after[1] - before[1] && cached % 23 == 0);
                            const auto cold = reused ? delta - cached : delta;
                            SEPPIA_TEST_EQ(step.cold_bytes, cold);
                            if (!step.is_noop) {
                                SEPPIA_TEST_EQ(static_cast<bool>(step.fit), cold <= avail - cached);
                            }
                            ++checked;
                        }
                    }
                    in.shrink = true;
                    in.reservoir = {};
                    const int shrink_to = std::clamp(target, 1, in.current_mapped_pages);
                    const auto keep = mapped(static_cast<std::size_t>(shrink_to));
                    const std::size_t freed = before[0] + before[1] - keep[0] - keep[1];
                    const auto step = models::plan_elastic_step(in, kv, {});
                    SEPPIA_TEST_EQ(step.is_noop, shrink_to == in.current_mapped_pages);
                    SEPPIA_TEST_EQ(step.clamped_target_pages, shrink_to);
                    SEPPIA_TEST_EQ(step.kv_delta_bytes, freed);
                    SEPPIA_TEST_EQ(step.cold_bytes, std::size_t{0});
                }
            }
        }
    }
    SEPPIA_TEST_EQ(checked, k_strides * k_granularities * k_pages * (k_pages + 3u) * 9u);
}

void test_elastic_vmm_host_15k_fuzz() {
    std::mt19937_64 rng(0xE1A571C515000ULL);
    constexpr std::array<std::size_t, 5> k_grans = {
        std::size_t{1}, std::size_t{64} << 10, std::size_t{1} << 20, std::size_t{2} << 20,
        std::size_t{4} << 20};
    constexpr std::array<std::size_t, 6> k_strides = {
        std::size_t{128} << 10, std::size_t{512} << 10, std::size_t{1750} << 10,
        std::size_t{2} << 20,   std::size_t{3} << 20,   std::size_t{6} << 20};

    int grow_hits = 0;
    int shrink_hits = 0;
    int regrow_hits = 0;

    for (int trial = 0; trial < 15000; ++trial) {
        const int num_planes = 1 + static_cast<int>(rng() % 8u);
        const int max_slots = 8 + static_cast<int>(rng() % 249u);
        const int floor_slots = static_cast<int>(rng() % static_cast<uint64_t>(max_slots + 1));
        const int live_slots =
            floor_slots + static_cast<int>(rng() % static_cast<uint64_t>(max_slots - floor_slots + 1));

        std::vector<moe::PlaneSpec> planes(static_cast<std::size_t>(num_planes));
        std::size_t max_one_slot_gran_bound = 0;
        const std::size_t gran = k_grans[1 + (rng() % (k_grans.size() - 1))];
        for (int p = 0; p < num_planes; ++p) {
            const std::size_t stride = k_strides[rng() % k_strides.size()];
            const int scratch = static_cast<int>(rng() % 9u);
            moe::PlaneSpec mp{};
            mp.stride_bytes = stride;
            mp.granularity_bytes = gran;
            mp.fetch_scratch_slots = scratch;
            mp.max_slots = max_slots;
            const std::size_t raw_live = moe::plane_target_bytes(mp, live_slots);
            mp.mapped_bytes = gran > 0 ? math::align_up(raw_live, gran) : raw_live;
            planes[static_cast<std::size_t>(p)] = mp;
            max_one_slot_gran_bound += (gran > 0 ? math::align_up(stride, gran) : stride);
        }

        std::size_t max_release = 0;
        for (const auto& mp : planes) {
            max_release += mem::sat_sub(mp.mapped_bytes, moe::plane_target_bytes(mp, floor_slots));
        }
        std::size_t deficit = 0;
        const int mode = trial % 5;
        if (mode == 0) {
            deficit = 0;
        } else if (mode == 1 && max_release > 0) {
            deficit = 1 + static_cast<std::size_t>(rng() % max_release);
        } else if (mode == 2) {
            deficit = max_release;
        } else if (mode == 3) {
            deficit = max_release + 1 + static_cast<std::size_t>(rng() % (8 * k_mib));
        } else {
            deficit = 1 + static_cast<std::size_t>(rng() % (max_one_slot_gran_bound * 4u + 1u));
        }
        const std::array<mem::CacheLayer, 1> layer_desc{{{0, floor_slots, max_slots, 1}}};
        const std::array<int, 1> live_vec{live_slots};
        std::vector<std::vector<std::size_t>> trial_chunks;
        trial_chunks.reserve(planes.size());
        for (auto& mp : planes) {
            const std::size_t unit = mp.granularity_bytes > 0 ? mp.granularity_bytes : 1;
            if (mp.mapped_bytes > 0 && mp.mapped_bytes % unit == 0) {
                trial_chunks.emplace_back(mp.mapped_bytes / unit, unit);
                mp.chunks = trial_chunks.back();
            }
        }
        const std::size_t kv_unit =
            planes[0].granularity_bytes > 0 ? planes[0].granularity_bytes : 1;
        const models::KvPlaneSpec deficit_kv{
            .mapped_bytes = 0,
            .page_stride_bytes = deficit,
            .granularity_bytes = kv_unit,
            .reserved_bytes = std::numeric_limits<std::size_t>::max(),
        };
        models::ElasticRequest shrink_in{};
        shrink_in.current_mapped_pages = 0;
        shrink_in.target_pages = deficit > 0 ? 1 : 0;
        shrink_in.init_mapped_pages = 0;
        shrink_in.max_pages = 1;
        shrink_in.layers = layer_desc;
        shrink_in.live = live_vec;
        shrink_in.budget = loan_budget(0);
        const std::size_t kv_need =
            deficit > 0 ? models::kv_plane_target_bytes(deficit_kv, 1) : std::size_t{0};
        const auto shrink_step =
            models::plan_elastic_step(shrink_in, std::span(&deficit_kv, 1), planes);
        if (deficit == 0) {
            if (!shrink_step.is_noop) {
                SEPPIA_TEST_CHECK(shrink_step.fit && !shrink_step.counts.empty());
                SEPPIA_TEST_CHECK(shrink_step.counts[0] >= live_slots);
            }
        } else if (max_release >= kv_need) {
            SEPPIA_TEST_CHECK(shrink_step.fit && !shrink_step.counts.empty());
            const int next = shrink_step.counts[0];
            SEPPIA_TEST_CHECK(next >= floor_slots && next <= live_slots);
            std::size_t rel_next = 0;
            for (const auto& mp : planes) {
                rel_next += mem::sat_sub(mp.mapped_bytes, moe::plane_target_bytes(mp, next));
            }
            SEPPIA_TEST_CHECK(rel_next >= kv_need);
            if (next < live_slots) {
                std::size_t rel_plus1 = 0;
                for (const auto& mp : planes) {
                    rel_plus1 +=
                        mem::sat_sub(mp.mapped_bytes, moe::plane_target_bytes(mp, next + 1));
                }
                SEPPIA_TEST_CHECK(rel_plus1 < kv_need);
            }
        } else {
            SEPPIA_TEST_CHECK(!shrink_step.fit);
        }

        const std::size_t kv_gran = k_grans[1 + (rng() % (k_grans.size() - 1))];
        const std::size_t kv_stride = (std::size_t{64} << 10) * (1u + (rng() % 8u));
        const int init_pages = 8;
        const int max_pages = init_pages + 8 + static_cast<int>(rng() % 128u);
        const int cur_pages = init_pages + static_cast<int>(rng() % static_cast<uint64_t>(max_pages - init_pages));
        const int grow_target = cur_pages + 1 + static_cast<int>(rng() % static_cast<uint64_t>(max_pages - cur_pages));
        models::KvPlaneSpec kvp{};
        kvp.page_stride_bytes = kv_stride;
        kvp.granularity_bytes = kv_gran;
        kvp.mapped_bytes = math::align_up(static_cast<std::size_t>(cur_pages) * kv_stride, kv_gran);

        models::ElasticRequest gin{};
        gin.current_mapped_pages = cur_pages;
        gin.init_mapped_pages = init_pages;
        gin.max_pages = max_pages;
        gin.target_pages = grow_target;
        const std::array<mem::CacheLayer, 1> layers{{{0, floor_slots, live_slots, 1}}};
        gin.budget = loan_budget((trial % 3 == 0) ? 0 : (std::size_t{16} << 20));
        gin.layers = layers;
        gin.live = std::span(&live_slots, 1);
        std::vector<std::vector<std::size_t>> tails(planes.size());
        for (std::size_t i = 0; i < planes.size(); ++i) {
            auto& mp = planes[i];
            const auto base = moe::plane_target_bytes(mp, floor_slots);
            if (base) tails[i].push_back(base);
            const auto extra = mp.mapped_bytes - base;
            if (extra) tails[i].push_back(extra);
            mp.chunks = tails[i];
        }
        const models::ElasticStepPlan gp =
            models::plan_elastic_step(gin, std::span(&kvp, 1), planes);
        SEPPIA_TEST_CHECK(!gp.is_noop);
        SEPPIA_TEST_CHECK(gp.clamped_target_pages >= cur_pages &&
                          gp.clamped_target_pages <= max_pages);
        SEPPIA_TEST_CHECK(gp.counts.at(0) >= floor_slots && gp.counts.at(0) <= live_slots);
        ++grow_hits;

        std::vector<moe::PlaneSpec> shrunk = planes;
        for (moe::PlaneSpec& mp : shrunk) {
            const std::size_t target_b = moe::plane_target_bytes(mp, gp.counts.at(0));
            const std::size_t aligned =
                mp.granularity_bytes > 0 ? math::align_up(target_b, mp.granularity_bytes) : target_b;
            if (aligned < mp.mapped_bytes) {
                mp.mapped_bytes = aligned;
                mp.chunks = mp.chunks.first(mp.chunks.size() - 1);
            }
        }
        kvp.mapped_bytes =
            math::align_up(static_cast<std::size_t>(gp.clamped_target_pages) * kv_stride, kv_gran);

        models::ElasticRequest sin{};
        sin.current_mapped_pages = gp.clamped_target_pages;
        sin.init_mapped_pages = init_pages;
        sin.max_pages = max_pages;
        sin.target_pages = init_pages;
        const std::array<mem::CacheLayer, 1> restore{{{0, floor_slots, max_slots, 1}}};
        sin.shrink = true;
        sin.budget = loan_budget(std::size_t{512} << 20);
        sin.layers = restore;
        sin.live = gp.counts;
        const models::ElasticStepPlan sp =
            models::plan_elastic_step(sin, std::span(&kvp, 1), shrunk);
        SEPPIA_TEST_CHECK(!sp.is_noop);
        SEPPIA_TEST_EQ(sp.clamped_target_pages, init_pages);
        SEPPIA_TEST_CHECK(sp.counts.at(0) >= gp.counts.at(0) && sp.counts.at(0) <= max_slots);
        ++shrink_hits;
        if (sp.counts.at(0) > gp.counts.at(0)) ++regrow_hits;
    }

    SEPPIA_TEST_EQ(grow_hits, 15000);
    SEPPIA_TEST_EQ(shrink_hits, 15000);
    SEPPIA_TEST_CHECK(regrow_hits > 0);
}

void test_issue523_idle_vmm_reclaim_disabled() {
    SEPPIA_TEST_EQ(engine::resolve_idle_vmm_reclaim_ms(0), engine::k_idle_vmm_reclaim_disabled);
    SEPPIA_TEST_EQ(engine::resolve_idle_vmm_reclaim_ms(5000), 5000);

    auto run_idle_case = [](int option_ms) -> std::pair<int, int> {
        HostAndDiskTierStore store(std::size_t{4} << 20, nullptr);
        StrictVmmMockRuntime rt(/*max_slots=*/2, /*reserved_pages=*/256, /*init_pages=*/32,
                                /*max_moe_slots=*/64, /*checkpoint_slots=*/0,
                                nn::BranchMode::any_page);
        auto dev = std::make_unique<InMemTierDevice>();
        dev->store = &store;
        dev->per_page_bytes = 32u;
        dev->fill_byte = std::byte{0x23};
        dev->supports_restore = false;
        dev->use_pack_unpack = false;
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 64;
        lcfg.idle_vmm_reclaim_ms = engine::resolve_idle_vmm_reclaim_ms(option_ms);
        engine::Loop loop(rt, nullptr, &store, lcfg, std::move(dev));

        const std::vector<int32_t> long_prompt = make_conv_tokens(1024, 523 + option_ms);
        (void)loop.generate(Prompt{long_prompt, {}}, 2, Sampling{}, {}, g_null_stream);
        const int grown_pages = rt.mapped_pages();
        SEPPIA_TEST_CHECK(grown_pages > 32);

        const int max_iters = option_ms > 0 ? 200 : 30;
        for (int iter = 0; iter < max_iters; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (option_ms > 0 && rt.mapped_pages() == 32) break;
        }
        return {grown_pages, rt.mapped_pages()};
    };

    const auto [grown_off, after_off] = run_idle_case(0);
    SEPPIA_TEST_EQ(after_off, grown_off);

    const auto [grown_on, after_on] = run_idle_case(5);
    SEPPIA_TEST_CHECK(grown_on > 32);
    SEPPIA_TEST_EQ(after_on, 32);
}

void test_summarize_spill_stats_parity() {
    auto make_layers = [](int total, int spilled, int vram_slots, int elastic) {
        mem::MemoryPlan plan{};
        plan.has_spilled_experts = (spilled > 0);
        plan.expert_layers.reserve(static_cast<std::size_t>(total));
        for (int i = 0; i < total; ++i) {
            mem::LayerExpertPlan lp{};
            lp.layer = i;
            if (i < spilled) {
                lp.primary_vram_slots = vram_slots;
                lp.ram_slots = 256;
                lp.is_elastic = false;
            } else if (i < spilled + elastic) {
                lp.primary_vram_slots = 256;
                lp.ram_slots = 256;
                lp.is_elastic = true;
            } else {
                lp.primary_vram_slots = 256;
                lp.ram_slots = 0;
                lp.is_elastic = false;
            }
            plan.expert_layers.push_back(lp);
        }
        return plan;
    };

    {
        const mem::MemoryPlan plan = make_layers(40, 0, 256, 0);
        const moe::CacheSnapshot bank{};
        const SpillStats s = moe::summarize_spill_stats_plan(bank, nullptr, plan);
        SEPPIA_TEST_CHECK(!s.is_active);
        SEPPIA_TEST_EQ(s.mode, SpillMode::gpu);
        SEPPIA_TEST_EQ(s.elastic_layers, 0);
        SEPPIA_TEST_EQ(s.spilled_layers, 0);
        SEPPIA_TEST_EQ(s.min_layer_live_slots, 0);
        SEPPIA_TEST_EQ(s.max_layer_slots, 0);
    }

    {
        const mem::MemoryPlan plan = make_layers(40, 0, 256, 12);
        const moe::CacheSnapshot before{
            .has_planes = true,
            .is_degraded = false,
            .table_count = 12,
            .live_slots = 256,
            .max_slots = 256,
        };
        const SpillStats s_before = moe::summarize_spill_stats_plan(before, nullptr, plan);
        SEPPIA_TEST_CHECK(!s_before.is_active);
        SEPPIA_TEST_EQ(s_before.mode, SpillMode::gpu);
        SEPPIA_TEST_EQ(s_before.elastic_layers, 12);
        SEPPIA_TEST_EQ(s_before.spilled_layers, 0);
        SEPPIA_TEST_EQ(s_before.min_layer_live_slots, 256);
        SEPPIA_TEST_EQ(s_before.max_layer_slots, 256);

        const moe::CacheSnapshot shrunk{
            .has_planes = true,
            .is_degraded = true,
            .table_count = 12,
            .live_slots = 128,
            .max_slots = 256,
        };
        const SpillStats s_shrunk = moe::summarize_spill_stats_plan(shrunk, nullptr, plan);
        SEPPIA_TEST_CHECK(s_shrunk.is_active);
        SEPPIA_TEST_EQ(s_shrunk.mode, SpillMode::gpu);
        SEPPIA_TEST_EQ(s_shrunk.elastic_layers, 12);
        SEPPIA_TEST_EQ(s_shrunk.spilled_layers, 12);
        SEPPIA_TEST_EQ(s_shrunk.min_layer_live_slots, 128);
        SEPPIA_TEST_EQ(s_shrunk.max_layer_slots, 256);
    }

    for (int slots : {246, 106}) {
        const mem::MemoryPlan plan = make_layers(40, 40, slots, 0);
        const moe::CacheSnapshot bank{
            .has_planes = true,
            .is_degraded = false,
            .table_count = 40,
            .live_slots = slots,
            .max_slots = slots,
        };
        const SpillStats s = moe::summarize_spill_stats_plan(bank, nullptr, plan);
        SEPPIA_TEST_CHECK(s.is_active);
        SEPPIA_TEST_EQ(s.mode, SpillMode::gpu);
        SEPPIA_TEST_EQ(s.elastic_layers, 0);
        SEPPIA_TEST_EQ(s.spilled_layers, 40);
        SEPPIA_TEST_EQ(s.min_layer_live_slots, slots);
        SEPPIA_TEST_EQ(s.max_layer_slots, slots);

        const moe::CacheSnapshot degraded{
            .has_planes = true,
            .is_degraded = true,
            .table_count = 40,
            .live_slots = 64,
            .max_slots = slots,
        };
        const SpillStats s_deg = moe::summarize_spill_stats_plan(degraded, nullptr, plan);
        SEPPIA_TEST_CHECK(s_deg.is_active);
        SEPPIA_TEST_EQ(s_deg.mode, SpillMode::gpu);
        SEPPIA_TEST_EQ(s_deg.elastic_layers, 0);
        SEPPIA_TEST_EQ(s_deg.spilled_layers, 40);
        SEPPIA_TEST_EQ(s_deg.min_layer_live_slots, 64);
        SEPPIA_TEST_EQ(s_deg.max_layer_slots, slots);
    }

    {
        const mem::MemoryPlan plan = make_layers(40, 20, 246, 10);
        const moe::CacheSnapshot steady{
            .has_planes = true,
            .is_degraded = false,
            .table_count = 30,
            .live_slots = 246,
            .max_slots = 246,
        };
        const SpillStats s_steady = moe::summarize_spill_stats_plan(steady, nullptr, plan);
        SEPPIA_TEST_CHECK(s_steady.is_active);
        SEPPIA_TEST_EQ(s_steady.mode, SpillMode::gpu);
        SEPPIA_TEST_EQ(s_steady.elastic_layers, 10);
        SEPPIA_TEST_EQ(s_steady.spilled_layers, 20);

        const moe::CacheSnapshot shrunk{
            .has_planes = true,
            .is_degraded = true,
            .table_count = 30,
            .live_slots = 96,
            .max_slots = 246,
        };
        const SpillStats s_shrunk = moe::summarize_spill_stats_plan(shrunk, nullptr, plan);
        SEPPIA_TEST_CHECK(s_shrunk.is_active);
        SEPPIA_TEST_EQ(s_shrunk.elastic_layers, 10);
        SEPPIA_TEST_EQ(s_shrunk.spilled_layers, 30);
    }

    {
        const mem::MemoryPlan plan = make_layers(40, 40, 0, 0);
        const moe::CacheSnapshot zero_copy{};
        const SpillStats s = moe::summarize_spill_stats_plan(zero_copy, nullptr, plan);
        SEPPIA_TEST_CHECK(s.is_active);
        SEPPIA_TEST_EQ(s.mode, SpillMode::gpu);
        SEPPIA_TEST_EQ(s.elastic_layers, 0);
        SEPPIA_TEST_EQ(s.spilled_layers, 40);
        SEPPIA_TEST_EQ(s.min_layer_live_slots, 0);
        SEPPIA_TEST_EQ(s.max_layer_slots, 0);
        SEPPIA_TEST_EQ(s.direct_experts, 0);
    }

    {
        const mem::MemoryPlan plan = make_layers(40, 0, 256, 40);
        const moe::CacheSnapshot direct_snap{
            .has_planes = true,
            .is_degraded = false,
            .table_count = 40,
            .live_slots = 256,
            .max_slots = 256,
            .direct_experts = 40 * 256,
        };
        const SpillStats s_direct = moe::summarize_spill_stats_plan(direct_snap, nullptr, plan);
        SEPPIA_TEST_CHECK(!s_direct.is_active);
        SEPPIA_TEST_EQ(s_direct.direct_experts, 40 * 256);

        const moe::CacheSnapshot remapped_snap{
            .has_planes = true,
            .is_degraded = false,
            .table_count = 40,
            .live_slots = 256,
            .max_slots = 256,
            .direct_experts = 0,
        };
        const SpillStats s_remapped =
            moe::summarize_spill_stats_plan(remapped_snap, nullptr, plan);
        SEPPIA_TEST_EQ(s_remapped.min_layer_live_slots, 256);
        SEPPIA_TEST_EQ(s_remapped.direct_experts, 0);
    }

    {
        const mem::MemoryPlan plan_no_elastic = make_layers(40, 40, 106, 0);
        SpillStats spill_moe{};
        spill_moe.is_active = true;
        spill_moe.mode = SpillMode::hybrid;
        spill_moe.spilled_layers = 40;
        spill_moe.min_layer_live_slots = 106;
        spill_moe.max_layer_slots = 106;
        const SpillStats s0 =
            moe::summarize_spill_stats_plan(moe::CacheSnapshot{}, &spill_moe,
                                              plan_no_elastic);
        SEPPIA_TEST_CHECK(s0.is_active);
        SEPPIA_TEST_EQ(s0.mode, SpillMode::hybrid);
        SEPPIA_TEST_EQ(s0.spilled_layers, 40);
        SEPPIA_TEST_EQ(s0.elastic_layers, 0);
        SEPPIA_TEST_EQ(s0.min_layer_live_slots, 106);
        SEPPIA_TEST_EQ(s0.max_layer_slots, 106);

        const mem::MemoryPlan plan_with_elastic = make_layers(40, 32, 106, 8);
        spill_moe.spilled_layers = 32;
        const SpillStats s1 =
            moe::summarize_spill_stats_plan(moe::CacheSnapshot{}, &spill_moe,
                                              plan_with_elastic);
        SEPPIA_TEST_CHECK(s1.is_active);
        SEPPIA_TEST_EQ(s1.mode, SpillMode::hybrid);
        SEPPIA_TEST_EQ(s1.spilled_layers, 32);
        SEPPIA_TEST_EQ(s1.elastic_layers, 8);
    }
}

void test_before_remap_fires_strictly_before_vmm_mutation() {
    constexpr std::size_t k_gran = std::size_t{2} << 20;
    const std::array<std::size_t, 2> init_chunks{k_gran, k_gran};
    const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
        .mapped_bytes = 2 * k_gran,
        .page_stride_bytes = k_gran / 4,
        .granularity_bytes = k_gran,
        .chunks = init_chunks,
        .reserved_bytes = 8 * k_gran,
    }};
    const models::ElasticRequest grow_in{
        .current_mapped_pages = 8,
        .init_mapped_pages = 4,
        .max_pages = 32,
        .target_pages = 16,
        .shrink = false,
        .invalidate_before_remap = true,
        .device = 0,
        .budget = loan_budget(16 * k_gran),
    };
    const auto grow_plan = models::plan_elastic_step(grow_in, kv, {});
    SEPPIA_TEST_CHECK(!grow_plan.is_noop && grow_plan.fit);

    models::ElasticState grow_state{};
    grow_state.budget = grow_in.budget;
    grow_state.kv_planes = kv;
    const models::ElasticCmd grow_cmd = models::step_elastic(grow_in, grow_state);
    SEPPIA_TEST_EQ(grow_cmd.kind, models::ElasticCmdKind::commit_vmm);
    SEPPIA_TEST_CHECK(grow_cmd.prepare_remap);

    const models::ElasticRequest noop_in{
        .current_mapped_pages = 8,
        .init_mapped_pages = 4,
        .max_pages = 32,
        .target_pages = 8,
        .shrink = false,
        .invalidate_before_remap = true,
        .device = 0,
        .budget = loan_budget(16 * k_gran),
    };
    const auto noop_plan = models::plan_elastic_step(noop_in, kv, {});
    SEPPIA_TEST_CHECK(noop_plan.is_noop);

    models::ElasticState noop_state{};
    noop_state.budget = noop_in.budget;
    noop_state.kv_planes = kv;
    const models::ElasticCmd noop_cmd = models::step_elastic(noop_in, noop_state);
    SEPPIA_TEST_EQ(noop_cmd.kind, models::ElasticCmdKind::done);
    SEPPIA_TEST_CHECK(!noop_cmd.prepare_remap);
}

void test_shrink_zero_cold_converges_below_floor() {
    constexpr std::size_t k_gran = std::size_t{2} << 20;
    const std::array<std::size_t, 4> kv_chunks{k_gran, k_gran, k_gran, k_gran};
    const std::array<std::size_t, 2> moe_chunks{k_gran, k_gran};
    const std::array<models::KvPlaneSpec, 1> kv{{models::KvPlaneSpec{
        .mapped_bytes = 4 * k_gran,
        .page_stride_bytes = k_gran / 4,
        .granularity_bytes = k_gran,
        .chunks = kv_chunks,
        .reserved_bytes = 16 * k_gran,
    }}};
    const std::array<moe::PlaneSpec, 1> moe{{moe::PlaneSpec{
        .mapped_bytes = 2 * k_gran,
        .stride_bytes = k_gran,
        .granularity_bytes = k_gran,
        .max_slots = 4,
        .chunks = moe_chunks,
        .reserved_bytes = 4 * k_gran,
        .layer_index = 0,
    }}};
    const std::array<mem::CacheLayer, 1> layers{{
        {.layer = 0, .floor_slots = 1, .max_slots = 4, .weight = 1},
    }};
    const std::array<int, 1> live{2};

    mem::Snapshot tight{};
    tight.limits.push_back(mem::Limit{
        .resource = {mem::ResourceKind::device, 0},
        .account = {.free_bytes = std::size_t{64} << 20,
                    .floor_bytes = std::size_t{512} << 20,
                    .owned_bytes = 6 * k_gran},
        .is_resolved = true,
    });

    const models::ElasticRequest shrink_in{
        .current_mapped_pages = 16,
        .init_mapped_pages = 4,
        .max_pages = 64,
        .target_pages = 4,
        .shrink = true,
        .device = 0,
        .budget = tight,
        .layers = layers,
        .live = live,
    };
    const auto plan = models::plan_elastic_step(shrink_in, kv, moe);
    SEPPIA_TEST_CHECK(!plan.is_noop);
    SEPPIA_TEST_CHECK(plan.fit);
    SEPPIA_TEST_EQ(plan.cold_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(plan.clamped_target_pages, 4);
    SEPPIA_TEST_EQ(plan.counts.size(), 1u);
    SEPPIA_TEST_EQ(plan.counts[0], 4);
}

void test_grow_zero_cold_and_unborrowed_return_below_floor() {
    constexpr std::size_t k_gran = std::size_t{2} << 20;
    const std::array<std::size_t, 2> kv_chunks{k_gran, k_gran};
    const std::array<std::size_t, 6> moe_chunks{k_gran, k_gran, k_gran, k_gran, k_gran, k_gran};
    const std::array<models::KvPlaneSpec, 1> kv{{models::KvPlaneSpec{
        .mapped_bytes = 2 * k_gran,
        .page_stride_bytes = k_gran / 4,
        .granularity_bytes = k_gran,
        .chunks = kv_chunks,
        .reserved_bytes = 16 * k_gran,
    }}};
    const std::array<moe::PlaneSpec, 1> moe{{moe::PlaneSpec{
        .mapped_bytes = 6 * k_gran,
        .stride_bytes = k_gran,
        .granularity_bytes = k_gran,
        .max_slots = 6,
        .chunks = moe_chunks,
        .reserved_bytes = 6 * k_gran,
        .layer_index = 0,
    }}};
    const std::array<mem::CacheLayer, 1> layers{{
        {.layer = 0, .floor_slots = 1, .max_slots = 6, .weight = 1},
    }};
    const std::array<int, 1> live{6};

    {
        mem::Snapshot recoverable{};
        recoverable.limits.push_back(mem::Limit{
            .resource = {mem::ResourceKind::device, 0},
            .account = {.free_bytes = 60 * k_gran,
                        .floor_bytes = 62 * k_gran,
                        .owned_bytes = 8 * k_gran},
            .is_resolved = true,
        });
        const models::ElasticRequest grow_in{
            .current_mapped_pages = 8,
            .init_mapped_pages = 8,
            .max_pages = 64,
            .target_pages = 12,
            .shrink = false,
            .device = 0,
            .budget = recoverable,
            .layers = layers,
            .live = live,
        };
        const auto plan = models::plan_elastic_step(grow_in, kv, moe);
        SEPPIA_TEST_CHECK(!plan.is_noop);
        SEPPIA_TEST_CHECK(plan.fit);
        SEPPIA_TEST_EQ(plan.cold_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(plan.clamped_target_pages, 12);
        SEPPIA_TEST_EQ(plan.counts.at(0), 4);
        SEPPIA_TEST_EQ(plan.targets.at(1).donated, std::size_t{2});
        SEPPIA_TEST_EQ(plan.targets.at(0).borrowed.size(), std::size_t{1});
    }

    {
        mem::Snapshot deep_below_floor{};
        deep_below_floor.limits.push_back(mem::Limit{
            .resource = {mem::ResourceKind::device, 0},
            .account = {.free_bytes = std::size_t{32} << 20,
                        .floor_bytes = std::size_t{256} << 20,
                        .owned_bytes = 8 * k_gran},
            .is_resolved = true,
        });
        const models::ElasticRequest exact_lend{
            .current_mapped_pages = 8,
            .init_mapped_pages = 8,
            .max_pages = 64,
            .target_pages = 28,
            .shrink = false,
            .device = 0,
            .budget = deep_below_floor,
            .layers = layers,
            .live = live,
        };
        const auto plan = models::plan_elastic_step(exact_lend, kv, moe);
        SEPPIA_TEST_CHECK(!plan.is_noop);
        SEPPIA_TEST_CHECK(plan.fit);
        SEPPIA_TEST_EQ(plan.cold_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(plan.counts.at(0), 1);
        SEPPIA_TEST_EQ(plan.targets.at(1).donated, std::size_t{5});
        SEPPIA_TEST_EQ(plan.targets.at(0).borrowed.size(), std::size_t{5});

        const models::ElasticRequest too_big{
            .current_mapped_pages = 8,
            .init_mapped_pages = 8,
            .max_pages = 64,
            .target_pages = 36,
            .shrink = false,
            .device = 0,
            .budget = deep_below_floor,
            .layers = layers,
            .live = live,
        };
        const auto oom_plan = models::plan_elastic_step(too_big, kv, moe);
        SEPPIA_TEST_CHECK(!oom_plan.fit);
        SEPPIA_TEST_CHECK(oom_plan.cold_bytes > 0);
    }
}

struct TestElasticEnv {
    std::size_t free_bytes = 0;
    std::size_t floor_bytes = 0;
    std::size_t owned_bytes = 0;
    std::vector<cuda::VmmExtent> pool;
    std::size_t reclaim_gain_bytes = 0;
    std::size_t trim_gain_bytes = 0;
    std::size_t wddm_gain_bytes = 0;
    int before_remap_calls = 0;
    int reclaim_calls = 0;
    int trim_calls = 0;
    int lower_calls = 0;
    int wddm_settle_calls = 0;
    int transfer_calls = 0;
    bool returned_release_donated = false;
    bool returned_release_all_pool = false;
    std::size_t returned_pool_size = 0;

    mem::Snapshot make_snap() const {
        mem::Snapshot snap{};
        snap.limits.push_back(mem::Limit{
            .resource = {mem::ResourceKind::device, 0},
            .account = {.free_bytes = free_bytes,
                        .floor_bytes = floor_bytes,
                        .owned_bytes = owned_bytes},
            .is_resolved = true,
        });
        return snap;
    }

    models::ElasticOutcome run(models::ElasticRequest in,
                               std::span<const models::KvPlaneSpec> kv,
                               std::span<const moe::PlaneSpec> moe) {
        std::size_t pre_pool_size = pool.size();
        models::ElasticState obs{};
        obs.budget = make_snap();
        obs.pool = pool;
        obs.kv_planes = kv;
        obs.moe_planes = moe;
        for (;;) {
            const models::ElasticCmd cmd = models::step_elastic(in, obs);
            switch (cmd.kind) {
                case models::ElasticCmdKind::done: {
                    returned_release_donated = cmd.release_donated;
                    returned_release_all_pool = cmd.release_all_pool;
                    if (cmd.release_all_pool) {
                        pool.clear();
                    } else if (cmd.release_donated && pool.size() > pre_pool_size) {
                        pool.resize(pre_pool_size);
                    }
                    returned_pool_size = pool.size();
                    if (cmd.trim_pools) {
                        ++trim_calls;
                        free_bytes += trim_gain_bytes;
                    }
                    return std::move(obs.outcome);
                }
                case models::ElasticCmdKind::fail_oom: {
                    returned_release_donated = false;
                    returned_release_all_pool = false;
                    returned_pool_size = pool.size();
                    return std::move(obs.outcome);
                }
                case models::ElasticCmdKind::reclaim: {
                    if (cmd.invalidate_before_remap) ++before_remap_calls;
                    if (cmd.trim_pools) {
                        ++trim_calls;
                        free_bytes += trim_gain_bytes;
                    }
                    if (!cmd.drop_pool_indices.empty()) {
                        std::vector<uint8_t> kill(pool.size(), 0);
                        for (std::size_t idx : cmd.drop_pool_indices) {
                            if (idx < kill.size()) {
                                kill[idx] = 1;
                                free_bytes += pool[idx].bytes;
                            }
                        }
                        std::vector<cuda::VmmExtent> kept;
                        for (std::size_t i = 0; i < pool.size(); ++i) {
                            if (!kill[i]) kept.push_back(pool[i]);
                        }
                        pool = std::move(kept);
                        pre_pool_size = pool.size();
                    }
                    if (cmd.retry_floor_bytes) {
                        ++lower_calls;
                        floor_bytes = std::min(floor_bytes, *cmd.retry_floor_bytes);
                    }
                    if (cmd.reclaim_caches) {
                        ++reclaim_calls;
                        free_bytes += reclaim_gain_bytes;
                    }
                    obs.budget = make_snap();
                    obs.pool = pool;
                    break;
                }
                case models::ElasticCmdKind::settle_wddm: {
                    ++wddm_settle_calls;
                    free_bytes += wddm_gain_bytes;
                    obs.budget = make_snap();
                    break;
                }
                case models::ElasticCmdKind::commit_vmm: {
                    if (cmd.prepare_remap) ++before_remap_calls;
                    pre_pool_size = pool.size();
                    ++transfer_calls;
                    obs.budget = make_snap();
                    obs.pool = pool;
                    break;
                }
            }
        }
    }
};

void test_m2_apply_elastic_step_matrix() {
    constexpr std::size_t k_gran = std::size_t{2} << 20;
    constexpr std::size_t k_page_stride = std::size_t{512} << 10;

    const std::array<std::size_t, 4> kv_chunks{k_gran, k_gran, k_gran, k_gran};
    const std::array<models::KvPlaneSpec, 1> kv_base{{
        {.mapped_bytes = 4 * k_gran,
         .page_stride_bytes = k_page_stride,
         .granularity_bytes = k_gran,
         .used_bytes = 4 * k_gran,
         .chunks = kv_chunks,
         .reserved_bytes = 64 * k_gran},
    }};

    {
        TestElasticEnv env{};
        env.free_bytes = 6 * k_gran;
        env.floor_bytes = 4 * k_gran;
        env.owned_bytes = 4 * k_gran;
        env.pool = {{k_gran}, {k_gran}, {k_gran}, {k_gran}};
        env.reclaim_gain_bytes = 4 * k_gran;
        env.wddm_gain_bytes = 2 * k_gran;

        models::ElasticRequest in{};
        in.current_mapped_pages = 16;
        in.init_mapped_pages = 16;
        in.max_pages = 128;
        in.target_pages = 16;
        in.shrink = false;
        in.invalidate_before_remap = true;
        in.device = 0;
        const auto noop_res = env.run(in, kv_base, {});
        SEPPIA_TEST_CHECK(noop_res.plan.is_noop);
        SEPPIA_TEST_EQ(env.before_remap_calls, 0);
        SEPPIA_TEST_EQ(env.transfer_calls, 0);

        in.target_pages = 48;
        in.min_target_pages = 32;
        in.is_wddm = true;
        in.retry_vram_floor_bytes = 2 * k_gran;
        env.pool.clear();
        env.free_bytes = 2 * k_gran;
        env.floor_bytes = 4 * k_gran;
        const auto partial_res = env.run(in, kv_base, {});
        SEPPIA_TEST_CHECK(partial_res.applied);
        SEPPIA_TEST_CHECK(partial_res.graphs_invalidated);
        SEPPIA_TEST_CHECK(partial_res.caches_reclaimed);
        SEPPIA_TEST_CHECK(partial_res.wddm_settled);
        SEPPIA_TEST_EQ(env.before_remap_calls, 1);
        SEPPIA_TEST_EQ(env.reclaim_calls, 1);
        SEPPIA_TEST_EQ(env.wddm_settle_calls, 1);
        SEPPIA_TEST_CHECK(partial_res.plan.clamped_target_pages >= 32);
        SEPPIA_TEST_CHECK(partial_res.plan.clamped_target_pages < 48);
        SEPPIA_TEST_CHECK(partial_res.oom_clamped);
        SEPPIA_TEST_CHECK(env.returned_release_donated);
        SEPPIA_TEST_CHECK(!env.returned_release_all_pool);

        env.before_remap_calls = 0;
        env.reclaim_calls = 0;
        env.wddm_settle_calls = 0;
        env.transfer_calls = 0;
        env.free_bytes = 2 * k_gran;
        env.floor_bytes = 4 * k_gran;
        in.min_target_pages = 0;
        const auto atomic_fail = env.run(in, kv_base, {});
        SEPPIA_TEST_CHECK(!atomic_fail.applied);
        SEPPIA_TEST_EQ(env.transfer_calls, 0);
        SEPPIA_TEST_EQ(env.before_remap_calls, 1);
        SEPPIA_TEST_EQ(env.reclaim_calls, 1);
        SEPPIA_TEST_EQ(env.wddm_settle_calls, 1);

        env.before_remap_calls = 0;
        env.transfer_calls = 0;
        in.shrink = true;
        in.target_pages = 8;
        in.init_mapped_pages = 8;
        in.release_to_driver = true;
        const auto shrink_res = env.run(in, kv_base, {});
        SEPPIA_TEST_CHECK(shrink_res.applied);
        SEPPIA_TEST_CHECK(env.returned_release_donated);
        SEPPIA_TEST_CHECK(env.returned_release_all_pool);
        SEPPIA_TEST_EQ(env.before_remap_calls, 1);
        SEPPIA_TEST_EQ(env.transfer_calls, 1);

        env.pool.push_back({k_gran, 0});
        in.current_mapped_pages = 24;
        in.target_pages = 16;
        in.init_mapped_pages = 8;
        in.release_to_driver = true;
        std::array<models::KvPlaneSpec, 1> kv_hi = kv_base;
        const std::array<std::size_t, 3> hi_chunks{k_gran, k_gran, k_gran};
        kv_hi[0].mapped_bytes = 3u * k_gran;
        kv_hi[0].chunks = hi_chunks;
        const auto partial_shrink_res = env.run(in, kv_hi, {});
        SEPPIA_TEST_CHECK(partial_shrink_res.applied);
        SEPPIA_TEST_CHECK(env.returned_release_donated);
        SEPPIA_TEST_CHECK(env.returned_release_all_pool);
        SEPPIA_TEST_EQ(env.pool.size(), std::size_t{0});
    }
}

void test_m2_reclaim_vram_host_mt12_tsan() {
    constexpr int k_threads = 12;
    std::barrier gate(k_threads);
    std::atomic<int> failures{0};
    std::mutex shared_mu;
    std::atomic<uint64_t> total_lends{0};
    std::size_t shared_pool_free = 1024;
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int iter = 0; iter < 50; ++iter) {
                    std::size_t free_vram = 16;
                    std::size_t reservoir = 16;
                    bool scratch_released = false;
                    bool caches_cleared = false;
                    bool lent_moe = false;
                    bool did_reclaim = false;
                    std::size_t lent = 0;
                    std::vector<int> order;
                    const std::size_t need = 100 + static_cast<std::size_t>(t);
                    for (int round = 0; round < 6; ++round) {
                        std::optional<std::size_t> observed;
                        {
                            std::lock_guard<std::mutex> lk(shared_mu);
                            (void)shared_pool_free;
                            observed = free_vram;
                        }
                        const auto step = models::next_reclaim_step(models::ReclaimState{
                            .free_vram_bytes = observed,
                            .need_bytes = need,
                            .reservoir_bytes = reservoir,
                            .can_release_scratch = !scratch_released,
                            .can_clear_caches = !caches_cleared,
                            .can_lend_moe = !lent_moe,
                            .prev_lent_bytes = lent,
                        });
                        if (step.action == models::ReclaimAction::none) break;
                        switch (step.action) {
                            case models::ReclaimAction::clear_reservoir:
                                order.push_back(1);
                                free_vram += reservoir;
                                reservoir = 0;
                                did_reclaim = true;
                                break;
                            case models::ReclaimAction::release_scratch:
                                order.push_back(2);
                                scratch_released = true;
                                free_vram += 16;
                                did_reclaim = true;
                                break;
                            case models::ReclaimAction::lend_moe: {
                                order.push_back(4);
                                std::lock_guard<std::mutex> lk(shared_mu);
                                const std::size_t partial =
                                    std::min<std::size_t>(step.target_lent_bytes, 24);
                                lent += partial;
                                free_vram += partial;
                                shared_pool_free += partial;
                                total_lends.fetch_add(1, std::memory_order_relaxed);
                                lent_moe = true;
                                did_reclaim = true;
                                break;
                            }
                            case models::ReclaimAction::clear_caches:
                                order.push_back(3);
                                caches_cleared = true;
                                free_vram += 100;
                                did_reclaim = true;
                                break;
                            case models::ReclaimAction::none:
                                break;
                        }
                    }
                    if (!scratch_released || !caches_cleared || !lent_moe || !did_reclaim ||
                        order != std::vector<int>{1, 2, 4, 3}) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(total_lends.load(std::memory_order_acquire), std::uint64_t{k_threads * 50});
}

void test_issue661a_plan_startup_elastic_fill_wddm_budget_cap() {
    models::StartupElasticFillInput in{};
    in.use_cuda_graphs = true;
    in.can_become_direct = false;
    in.num_layers = 40;
    in.has_drafter = false;
    in.pool.max_slots = 2;
    in.pool.max_spec_verify_rows = 48;
    in.warm_graphs = {};
    in.graph_pool_bytes = 64 * k_mib;
    in.spent_graph_bytes = 64 * k_mib;
    in.steady_primary_floor_bytes = 1280 * k_mib;
    in.cur_free_bytes = 8 * k_gib;
    in.cur_owned_bytes = 15 * k_gib;
    in.budget_cap_bytes = 16 * k_gib;

    const models::StartupElasticFillPlan plan = models::plan_startup_elastic_fill(in);
    SEPPIA_TEST_CHECK(plan.should_fill);
    SEPPIA_TEST_CHECK(plan.fill_ceilings.cap_bytes.has_value());
    SEPPIA_TEST_CHECK(*plan.fill_ceilings.cap_bytes > in.cur_owned_bytes);
    SEPPIA_TEST_CHECK(*plan.fill_ceilings.cap_bytes <= *in.budget_cap_bytes);

    models::StartupElasticFillInput at_cap = in;
    at_cap.cur_owned_bytes = 16 * k_gib;
    const models::StartupElasticFillPlan cap_plan = models::plan_startup_elastic_fill(at_cap);
    SEPPIA_TEST_CHECK(!cap_plan.should_fill);

    models::StartupElasticFillInput zero_pool_direct{};
    zero_pool_direct.use_cuda_graphs = true;
    zero_pool_direct.can_become_direct = true;
    zero_pool_direct.num_layers = 40;
    zero_pool_direct.has_drafter = true;
    zero_pool_direct.pool.max_slots = 2;
    zero_pool_direct.pool.max_spec_verify_rows = 128;
    zero_pool_direct.warm_graphs = mem::default_warm_graph_profile(true);
    zero_pool_direct.graph_pool_bytes = 0;
    zero_pool_direct.spent_graph_bytes = 740 * k_mib;
    zero_pool_direct.extra_resident_verify_pairs = 1;
    zero_pool_direct.bytes_to_full_direct = 1000 * k_mib;
    zero_pool_direct.steady_primary_floor_bytes = 640 * k_mib;
    zero_pool_direct.cur_free_bytes = 2500 * k_mib;
    zero_pool_direct.cur_owned_bytes = 20 * k_gib;
    zero_pool_direct.trim_inactive_graphs = false;
    const models::StartupElasticFillPlan zero_pool_plan =
        models::plan_startup_elastic_fill(zero_pool_direct);
    SEPPIA_TEST_CHECK(zero_pool_plan.second_graph_est_bytes >= zero_pool_direct.spent_graph_bytes);
    SEPPIA_TEST_CHECK(!zero_pool_plan.allow_direct);
    SEPPIA_TEST_CHECK(!zero_pool_plan.expects_dual_dispatch);

    models::StartupElasticFillInput zero_pool_roomy = zero_pool_direct;
    zero_pool_roomy.cur_free_bytes = 3200 * k_mib;
    const models::StartupElasticFillPlan roomy_plan =
        models::plan_startup_elastic_fill(zero_pool_roomy);
    SEPPIA_TEST_CHECK(roomy_plan.second_graph_est_bytes >= zero_pool_direct.spent_graph_bytes);
    SEPPIA_TEST_CHECK(roomy_plan.allow_direct);
    SEPPIA_TEST_CHECK(roomy_plan.expects_dual_dispatch);

    models::StartupElasticFillInput zero_pool_trim = zero_pool_direct;
    zero_pool_trim.trim_inactive_graphs = true;
    const models::StartupElasticFillPlan zero_pool_trim_plan =
        models::plan_startup_elastic_fill(zero_pool_trim);
    SEPPIA_TEST_CHECK(zero_pool_trim_plan.second_graph_est_bytes < zero_pool_direct.spent_graph_bytes);
    SEPPIA_TEST_CHECK(zero_pool_trim_plan.allow_direct);
    SEPPIA_TEST_CHECK(zero_pool_trim_plan.expects_dual_dispatch);

    models::StartupElasticFillInput large_pool_direct = zero_pool_direct;
    large_pool_direct.graph_pool_bytes = 900 * k_mib;
    large_pool_direct.spent_graph_bytes = 900 * k_mib;
    const models::StartupElasticFillPlan large_pool_plan =
        models::plan_startup_elastic_fill(large_pool_direct);
    SEPPIA_TEST_CHECK(large_pool_plan.second_graph_est_bytes >= large_pool_direct.graph_pool_bytes);
    SEPPIA_TEST_CHECK(!large_pool_plan.allow_direct);
    SEPPIA_TEST_CHECK(!large_pool_plan.expects_dual_dispatch);

    models::StartupElasticFillInput trim_first_direct = large_pool_direct;
    trim_first_direct.trim_inactive_graphs = true;
    const models::StartupElasticFillPlan trim_first_plan =
        models::plan_startup_elastic_fill(trim_first_direct);
    SEPPIA_TEST_CHECK(trim_first_plan.second_graph_est_bytes < large_pool_direct.graph_pool_bytes);
    SEPPIA_TEST_CHECK(trim_first_plan.allow_direct);
    SEPPIA_TEST_CHECK(trim_first_plan.expects_dual_dispatch);

    std::vector<mem::CacheLayer> layers{
        mem::CacheLayer{.layer = 0, .floor_slots = 8, .max_slots = 256, .weight = 1, .restore_target_slots = 8},
        mem::CacheLayer{.layer = 1, .floor_slots = 8, .max_slots = 256, .weight = 1, .restore_target_slots = 8},
    };
    SEPPIA_TEST_EQ(layers[0].max_slots, 256);
    SEPPIA_TEST_EQ(layers[0].effective_restore_target(), 8);
    SEPPIA_TEST_EQ(layers[1].effective_restore_target(), 8);

    std::vector<mem::CacheLayer> partial_layers{
        mem::CacheLayer{.layer = 0, .floor_slots = 8, .max_slots = 256, .weight = 1, .restore_target_slots = 64},
        mem::CacheLayer{.layer = 1, .floor_slots = 8, .max_slots = 256, .weight = 1, .restore_target_slots = 8},
    };
    SEPPIA_TEST_EQ(partial_layers[0].max_slots, 256);
    SEPPIA_TEST_EQ(partial_layers[0].effective_restore_target(), 64);
    SEPPIA_TEST_EQ(partial_layers[1].effective_restore_target(), 8);
}

void test_issue661c_reclaim_lend_moe_first_nested_restore_and_vision_guard() {
    {
        std::size_t free_vram = 100 * k_mib;
        std::size_t lent = 0;
        bool lent_moe = false;
        bool caches_cleared = false;
        std::vector<int> order;
        for (int round = 0; round < 4; ++round) {
            const auto step = models::next_reclaim_step(models::ReclaimState{
                .free_vram_bytes = free_vram,
                .need_bytes = 300 * k_mib,
                .can_clear_caches = !caches_cleared,
                .can_lend_moe = !lent_moe,
                .prev_lent_bytes = lent,
            });
            if (step.action == models::ReclaimAction::none) break;
            if (step.action == models::ReclaimAction::lend_moe) {
                order.push_back(4);
                lent = step.target_lent_bytes;
                free_vram += step.target_lent_bytes;
                lent_moe = true;
            } else if (step.action == models::ReclaimAction::clear_caches) {
                order.push_back(3);
                caches_cleared = true;
                free_vram += 512 * k_mib;
            }
        }
        SEPPIA_TEST_CHECK(lent_moe);
        SEPPIA_TEST_CHECK(!caches_cleared);
        SEPPIA_TEST_EQ(order.size(), std::size_t{1});
        SEPPIA_TEST_EQ(order[0], 4);
    }

    {
        std::size_t free_vram = 100 * k_mib;
        std::size_t lent = 0;
        bool lent_moe = false;
        bool caches_cleared = false;
        std::vector<int> order;
        for (int round = 0; round < 4; ++round) {
            const auto step = models::next_reclaim_step(models::ReclaimState{
                .free_vram_bytes = free_vram,
                .need_bytes = 300 * k_mib,
                .can_clear_caches = !caches_cleared,
                .can_lend_moe = !lent_moe,
                .prev_lent_bytes = lent,
            });
            if (step.action == models::ReclaimAction::none) break;
            if (step.action == models::ReclaimAction::lend_moe) {
                order.push_back(4);
                lent += 50 * k_mib;
                free_vram += 50 * k_mib;
                lent_moe = true;
            } else if (step.action == models::ReclaimAction::clear_caches) {
                order.push_back(3);
                caches_cleared = true;
                free_vram += 500 * k_mib;
            }
        }
        SEPPIA_TEST_CHECK(lent_moe);
        SEPPIA_TEST_CHECK(caches_cleared);
        SEPPIA_TEST_EQ(order.size(), std::size_t{2});
        SEPPIA_TEST_EQ(order[0], 4);
        SEPPIA_TEST_EQ(order[1], 3);
    }

    {
        SEPPIA_TEST_THROWS(
            (void)models::next_reclaim_step(models::ReclaimState{
                .free_vram_bytes = 64 * k_mib,
                .need_bytes = 128 * k_mib,
                .mode = models::ReclaimMode::strict_floor,
                .floor_bytes = 128 * k_mib,
            }),
            std::runtime_error);
    }

    {
        models::RuntimeConfig cfg{};
        cfg.vram_floor_bytes = 1024 * k_mib;
        cfg.steady_vram_floor_bytes = 128 * k_mib;
        cfg.has_user_vram_limit = true;
        cfg.has_explicit_vram_reserve = false;
        SEPPIA_TEST_EQ(cfg.inference_vram_floor_bytes(), 128 * k_mib);
        SEPPIA_TEST_CHECK(cfg.inference_required_floor().has_value());
        SEPPIA_TEST_EQ(*cfg.inference_required_floor(), 128 * k_mib);

        cfg.has_explicit_vram_reserve = true;
        SEPPIA_TEST_EQ(cfg.inference_vram_floor_bytes(), 1024 * k_mib);
        SEPPIA_TEST_EQ(*cfg.inference_required_floor(), 1024 * k_mib);

        cfg.has_user_vram_limit = false;
        SEPPIA_TEST_CHECK(!cfg.inference_required_floor().has_value());
    }

    {
        SEPPIA_TEST_CHECK(!models::should_release_vision_scratch(gpu::VisionMode::resident, false,
                                                                 false));
        SEPPIA_TEST_CHECK(
            models::should_release_vision_scratch(gpu::VisionMode::resident, true, false));
        SEPPIA_TEST_CHECK(
            models::should_release_vision_scratch(gpu::VisionMode::resident, false, true));
        SEPPIA_TEST_CHECK(
            models::should_release_vision_scratch(gpu::VisionMode::dynamic, false, false));
    }

    {
        constexpr std::size_t k_gran = 2 * k_mib;
        constexpr std::size_t k_stride = 2 * k_mib;
        const std::array<mem::CacheLayer, 2> layers{
            mem::CacheLayer{0, 4, 20, 1},
            mem::CacheLayer{1, 4, 20, 1},
        };
        const std::array<int, 2> desired{20, 20};
        const std::array<int, 2> live_after_inner{8, 8};
        const std::array<moe::PlaneSpec, 2> planes{
            moe::PlaneSpec{.mapped_bytes = 16 * k_mib,
                                .stride_bytes = k_stride,
                                .granularity_bytes = k_gran,
                                .max_slots = 20,
                                .layer_index = 0},
            moe::PlaneSpec{.mapped_bytes = 16 * k_mib,
                                .stride_bytes = k_stride,
                                .granularity_bytes = k_gran,
                                .max_slots = 20,
                                .layer_index = 1},
        };
        const std::size_t initial_vmm_bytes = 80 * k_mib;
        const std::vector<int> nested = moe::plan_restore_counts(
            layers, live_after_inner, desired, planes, initial_vmm_bytes, 24 * k_mib);
        SEPPIA_TEST_EQ(nested.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(nested[0] >= live_after_inner[0] && nested[0] < desired[0]);
        SEPPIA_TEST_CHECK(nested[1] >= live_after_inner[1] && nested[1] < desired[1]);
        const std::size_t restored_mapped =
            static_cast<std::size_t>(nested[0] + nested[1]) * k_stride;
        SEPPIA_TEST_CHECK(initial_vmm_bytes - restored_mapped >= 24 * k_mib);

        const std::vector<int> full = moe::plan_restore_counts(
            layers, nested, desired, planes, initial_vmm_bytes, 0);
        SEPPIA_TEST_EQ(full[0], 20);
        SEPPIA_TEST_EQ(full[1], 20);

        const std::vector<int> downward_only_noop = moe::plan_restore_counts(
            layers, desired, desired, planes, initial_vmm_bytes, 24 * k_mib);
        SEPPIA_TEST_EQ(downward_only_noop[0], 20);
        SEPPIA_TEST_EQ(downward_only_noop[1], 20);
    }
}

void test_issue590_progressive_fill_backoff() {
    constexpr std::size_t k_gran = 2 * k_mib;
    constexpr std::size_t k_stride = 1 * k_mib;
    constexpr int k_layers = 40;
    constexpr int k_floor = 64;
    constexpr int k_max = 256;

    std::vector<mem::CacheLayer> layers;
    std::vector<moe::PlaneSpec> base_planes;
    layers.reserve(k_layers);
    base_planes.reserve(k_layers);
    for (int i = 0; i < k_layers; ++i) {
        layers.push_back({i, k_floor, k_max, 1});
        base_planes.push_back(moe::PlaneSpec{
            .mapped_bytes = static_cast<std::size_t>(k_floor) * k_stride,
            .stride_bytes = k_stride,
            .granularity_bytes = k_gran,
            .fetch_scratch_slots = 0,
            .max_slots = k_max,
            .is_fallback = false,
            .layer_index = static_cast<std::size_t>(i),
        });
    }

    const auto total_extra_bytes = [&](std::span<const int> counts) {
        std::size_t bytes = 0;
        for (const auto& p : base_planes) {
            const std::size_t target = moe::plane_target_bytes(p, counts[p.layer_index]);
            if (target > p.mapped_bytes) bytes += target - p.mapped_bytes;
        }
        return bytes;
    };
    const std::size_t full_extra_bytes = static_cast<std::size_t>(k_layers) *
                                         static_cast<std::size_t>(k_max - k_floor) * k_stride;

    {
        std::size_t live_free = full_extra_bytes + 128 * k_mib;
        std::size_t mapped_extra = 0;
        bool drifted = false;
        const auto observe = [&]() -> mem::Snapshot {
            mem::Snapshot snap{};
            snap.limits.push_back({
                {mem::ResourceKind::device, 0},
                mem::Account{.free_bytes = live_free, .floor_bytes = 128 * k_mib},
                true,
            });
            return snap;
        };
        const auto apply = [&](std::span<const int> counts) {
            const std::size_t need = total_extra_bytes(counts);
            if (!drifted) {
                drifted = true;
                live_free -= 10 * k_mib;
            }
            if (need + 128 * k_mib > live_free) {
                throw mem::Exhausted({mem::ResourceKind::device, 0}, "desktop drift");
            }
            mapped_extra = need;
        };
        const auto rollback = [&](std::span<const int> counts) {
            mapped_extra = total_extra_bytes(counts);
        };
        const auto res = moe::fill_cache(0, layers, base_planes, observe, apply, rollback);
        SEPPIA_TEST_CHECK(res.partial);
        SEPPIA_TEST_CHECK(res.attempts <= 2);
        const int min_kept = *std::ranges::min_element(res.committed_counts);
        SEPPIA_TEST_CHECK(min_kept >= 252);
        SEPPIA_TEST_CHECK(min_kept < k_max);
        SEPPIA_TEST_EQ(mapped_extra, total_extra_bytes(res.committed_counts));
    }

    {
        const std::size_t opaque_cap = static_cast<std::size_t>(k_layers) *
                                       static_cast<std::size_t>(220 - k_floor) * k_stride;
        std::size_t mapped_extra = 0;
        const auto observe = [&]() -> mem::Snapshot {
            mem::Snapshot snap{};
            snap.limits.push_back({
                {mem::ResourceKind::device, 0},
                mem::Account{.free_bytes = full_extra_bytes + 512 * k_mib,
                                   .floor_bytes = 128 * k_mib},
                true,
            });
            return snap;
        };
        const auto apply = [&](std::span<const int> counts) {
            const std::size_t need = total_extra_bytes(counts);
            if (need > opaque_cap) {
                throw mem::Exhausted({mem::ResourceKind::device, 0}, "cuMemCreate");
            }
            mapped_extra = need;
        };
        const auto rollback = [&](std::span<const int> counts) {
            mapped_extra = total_extra_bytes(counts);
        };
        const auto res = moe::fill_cache(0, layers, base_planes, observe, apply, rollback);
        SEPPIA_TEST_CHECK(res.partial);
        SEPPIA_TEST_CHECK(res.attempts <= 10);
        const int min_kept = *std::ranges::min_element(res.committed_counts);
        SEPPIA_TEST_CHECK(min_kept >= 218 && min_kept <= 220);
        SEPPIA_TEST_EQ(mapped_extra, total_extra_bytes(res.committed_counts));
    }

    {
        std::size_t mapped_extra = 0;
        const auto observe = [&]() -> mem::Snapshot {
            mem::Snapshot snap{};
            snap.limits.push_back({
                {mem::ResourceKind::device, 0},
                mem::Account{.free_bytes = full_extra_bytes + 256 * k_mib,
                                   .floor_bytes = 128 * k_mib},
                true,
            });
            return snap;
        };
        const auto res = moe::fill_cache(
            0, layers, base_planes, observe,
            [&](std::span<const int> counts) { mapped_extra = total_extra_bytes(counts); },
            [&](std::span<const int> counts) { mapped_extra = total_extra_bytes(counts); });
        SEPPIA_TEST_CHECK(!res.partial);
        SEPPIA_TEST_EQ(res.attempts, 1);
        SEPPIA_TEST_EQ(*std::ranges::min_element(res.committed_counts), k_max);
        SEPPIA_TEST_EQ(mapped_extra, full_extra_bytes);
    }

    {
        std::size_t mapped_extra = 0;
        const auto observe = [&]() -> mem::Snapshot {
            mem::Snapshot snap{};
            snap.limits.push_back({
                {mem::ResourceKind::device, 0},
                mem::Account{.free_bytes = full_extra_bytes + 256 * k_mib,
                                   .floor_bytes = 128 * k_mib},
                true,
            });
            return snap;
        };
        const auto res = moe::fill_cache(
            0, layers, base_planes, observe,
            [&](std::span<const int>) {
                throw mem::Exhausted({mem::ResourceKind::device, 0}, "zero headroom");
            },
            [&](std::span<const int> counts) { mapped_extra = total_extra_bytes(counts); });
        SEPPIA_TEST_CHECK(res.partial);
        SEPPIA_TEST_EQ(*std::ranges::min_element(res.committed_counts), k_floor);
        SEPPIA_TEST_EQ(mapped_extra, std::size_t{0});
    }
}

void test_issue597_and_592_elastic_headroom_and_ownership_shrink() {
    constexpr std::size_t k_gran = 2 * k_mib;

    {
        mem::PoolConfig pool{};
        pool.max_slots = 2;
        pool.max_spec_verify_rows = 48;
        pool.neural_slots = 2;
        const std::size_t planned_graph = mem::prepare_graph_bytes(40, true, true, pool);
        const std::size_t expected_planned =
            mem::k_prepare_graph_context_baseline_bytes + mem::k_prepare_drafter_graph_bytes +
            mem::k_prepare_drafter_slot_graph_bytes +
            std::size_t{40} * mem::count_warm_graphs({}, pool, true) *
                mem::k_prepare_graph_per_layer_per_graph_bytes;
        SEPPIA_TEST_EQ(planned_graph, expected_planned);
        const mem::ElasticFillHeadroom fill_headroom_floor = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = planned_graph,
            .graph_pool_reserved_bytes = planned_graph,
            .use_cuda_graphs = true,
        });
        SEPPIA_TEST_EQ(fill_headroom_floor.floor_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(fill_headroom_floor.cap_bytes, mem::k_min_safety_bytes);
        mem::WarmGraphProfile extra_prof = mem::default_warm_graph_profile(true);
        extra_prof.extra_solo_graphs = 24;
        const std::size_t warm_planned =
            mem::prepare_graph_bytes(40, true, true, pool, extra_prof);
        const mem::ElasticFillHeadroom fill_headroom = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = warm_planned,
            .graph_pool_reserved_bytes = 10 * k_mib,
            .use_cuda_graphs = true,
        });
        SEPPIA_TEST_EQ(fill_headroom.floor_bytes, warm_planned - 10 * k_mib);
        SEPPIA_TEST_EQ(fill_headroom.cap_bytes, warm_planned - 10 * k_mib);

        const auto ceilings = models::compute_elastic_fill_ceilings(
            600 * k_mib, 0, 12 * k_gib, 8 * k_gib, fill_headroom);
        SEPPIA_TEST_EQ(ceilings.floor_bytes, 600 * k_mib + fill_headroom.floor_bytes);
        SEPPIA_TEST_CHECK(!ceilings.cap_bytes.has_value());

        const auto tight_ceilings = models::compute_elastic_fill_ceilings(
            600 * k_mib, 0, 640 * k_mib, 19 * k_gib, fill_headroom);
        SEPPIA_TEST_EQ(tight_ceilings.floor_bytes, 640 * k_mib);

        const auto cap_ceilings = models::compute_elastic_fill_ceilings(
            128 * k_mib, 22 * k_gib, 4 * k_gib, 20 * k_gib,
            mem::ElasticFillHeadroom{.floor_bytes = 148 * k_mib, .cap_bytes = 148 * k_mib});
        SEPPIA_TEST_EQ(cap_ceilings.floor_bytes, 276 * k_mib);
        SEPPIA_TEST_CHECK(cap_ceilings.cap_bytes.has_value());
        SEPPIA_TEST_EQ(*cap_ceilings.cap_bytes, 22 * k_gib - 148 * k_mib);
    }

    {
        constexpr std::size_t k_kv_stride = 512 * std::size_t{1024};
        constexpr std::size_t k_moe_stride = 2 * k_mib;
        constexpr int k_moe_max = 256;
        constexpr int k_moe_floor = 64;
        std::vector<std::size_t> kv_chunks(8, k_gran);
        std::vector<std::size_t> moe_chunks(k_moe_max, k_gran);
        const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
            .mapped_bytes = 16 * k_mib,
            .page_stride_bytes = k_kv_stride,
            .granularity_bytes = k_gran,
            .is_fallback = false,
            .chunks = kv_chunks,
        }};
        const std::array<mem::CacheLayer, 1> layers{mem::CacheLayer{0, k_moe_floor, k_moe_max, 1}};
        const std::array<int, 1> live{k_moe_max};
        const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
            .mapped_bytes = static_cast<std::size_t>(k_moe_max) * k_moe_stride,
            .stride_bytes = k_moe_stride,
            .granularity_bytes = k_gran,
            .max_slots = k_moe_max,
            .is_fallback = false,
            .chunks = moe_chunks,
            .layer_index = 0,
        }};

        mem::Snapshot budget_22g{};
        budget_22g.limits.push_back({
            {mem::ResourceKind::device, 0},
            mem::Account{
                .free_bytes = 1280 * k_mib,
                .floor_bytes = 128 * k_mib,
                .owned_bytes = 22 * k_gib - 64 * k_mib,
                .cap_bytes = 22 * k_gib,
            },
            true,
        });

        const models::ElasticRequest grow_with_headroom{
            .current_mapped_pages = 32,
            .init_mapped_pages = 32,
            .max_pages = 2048,
            .target_pages = 256,
            .shrink = false,
            .device = 0,
            .elastic_headroom_bytes = 228 * k_mib,
            .budget = budget_22g,
            .layers = layers,
            .live = live,
        };
        const auto plan = models::plan_elastic_step(grow_with_headroom, kv, moe);
        SEPPIA_TEST_CHECK(!plan.is_noop);
        SEPPIA_TEST_CHECK(plan.fit);
        SEPPIA_TEST_EQ(plan.cold_bytes, std::size_t{0});
        const std::size_t donated_bytes = plan.targets.at(1).donated * k_gran;
        const std::size_t borrowed_bytes = plan.targets.at(0).borrowed.size() * k_gran;
        SEPPIA_TEST_CHECK(donated_bytes > borrowed_bytes);
        const std::size_t unborrowed_returned = donated_bytes - borrowed_bytes;
        const std::size_t post_owned = (22 * k_gib - 64 * k_mib) - unborrowed_returned;
        SEPPIA_TEST_CHECK(post_owned + 228 * k_mib <= 22 * k_gib);
        SEPPIA_TEST_CHECK(post_owned + 96 * k_mib <= 22 * k_gib);
    }

    {
        const std::size_t eff_free = std::min(1260 * k_mib - 128 * k_mib, 32 * k_mib);
        const models::ReclaimStep step_res = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = eff_free,
            .need_bytes = 300 * k_mib,
            .reservoir_bytes = 64 * k_mib,
            .can_release_scratch = true,
            .can_clear_caches = true,
            .can_lend_moe = true,
            .prev_lent_bytes = 0,
            .mode = models::ReclaimMode::strict_floor,
            .floor_bytes = std::size_t{0},
        });
        SEPPIA_TEST_EQ(step_res.action, models::ReclaimAction::clear_reservoir);
        SEPPIA_TEST_EQ(step_res.deficit_bytes, 268 * k_mib);

        const models::ReclaimStep step_scratch = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = eff_free,
            .need_bytes = 300 * k_mib,
            .reservoir_bytes = 0,
            .can_release_scratch = true,
            .can_clear_caches = true,
            .can_lend_moe = true,
            .prev_lent_bytes = 0,
            .mode = models::ReclaimMode::strict_floor,
            .floor_bytes = std::size_t{0},
        });
        SEPPIA_TEST_EQ(step_scratch.action, models::ReclaimAction::release_scratch);
        SEPPIA_TEST_EQ(step_scratch.deficit_bytes, 268 * k_mib);

        const models::ReclaimStep step_borrow = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = eff_free,
            .need_bytes = 300 * k_mib,
            .reservoir_bytes = 0,
            .can_release_scratch = false,
            .can_clear_caches = false,
            .can_lend_moe = true,
            .prev_lent_bytes = 0,
            .mode = models::ReclaimMode::strict_floor,
            .floor_bytes = std::size_t{0},
        });
        SEPPIA_TEST_EQ(step_borrow.action, models::ReclaimAction::lend_moe);
        SEPPIA_TEST_EQ(step_borrow.deficit_bytes, 268 * k_mib);

        std::vector<mem::CacheLayer> layers;
        std::vector<int> live;
        std::vector<moe::PlaneSpec> planes;
        for (int i = 0; i < 40; ++i) {
            layers.push_back({i, 64, 256, 1});
            live.push_back(229);
            planes.push_back(moe::PlaneSpec{
                .mapped_bytes = 230 * k_mib,
                .stride_bytes = 1 * k_mib,
                .granularity_bytes = k_gran,
                .max_slots = 256,
                .is_fallback = false,
                .layer_index = static_cast<std::size_t>(i),
            });
        }
        const auto borrow_plan = moe::plan_borrow_counts(layers, live, planes, 300 * k_mib);
        SEPPIA_TEST_CHECK(borrow_plan.freed_bytes >= 300 * k_mib);
        const int min_after = *std::ranges::min_element(borrow_plan.counts);
        SEPPIA_TEST_CHECK(min_after >= 218 && min_after < 229);
    }

    {
        constexpr std::size_t k_kv_stride = std::size_t{512} << 10;
        constexpr std::size_t k_moe_stride = 2 * k_mib;
        constexpr int k_moe_floor = 64;
        constexpr int k_moe_max = 106;
        constexpr int k_moe_degraded = 74;
        const std::vector<std::size_t> kv_chunks(64, k_gran);
        const std::vector<std::size_t> moe_chunks(static_cast<std::size_t>(k_moe_degraded), k_gran);
        const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
            .mapped_bytes = 128 * k_mib,
            .page_stride_bytes = k_kv_stride,
            .granularity_bytes = k_gran,
            .is_fallback = false,
            .chunks = kv_chunks,
            .reserved_bytes = 256 * k_mib,
        }};
        const std::array<mem::CacheLayer, 1> layers{mem::CacheLayer{0, k_moe_floor, k_moe_max, 1}};
        const std::array<int, 1> live{k_moe_degraded};
        const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
            .mapped_bytes = static_cast<std::size_t>(k_moe_degraded) * k_moe_stride,
            .stride_bytes = k_moe_stride,
            .granularity_bytes = k_gran,
            .max_slots = k_moe_max,
            .is_fallback = false,
            .chunks = moe_chunks,
            .layer_index = 0,
        }};

        mem::Snapshot tight_12g{};
        tight_12g.limits.push_back({
            {mem::ResourceKind::device, 0},
            mem::Account{
                .free_bytes = 1280 * k_mib,
                .floor_bytes = 128 * k_mib,
                .owned_bytes = 12 * k_gib - 160 * k_mib,
                .cap_bytes = 12 * k_gib,
            },
            true,
        });

        const models::ElasticRequest shrink_no_double_headroom{
            .current_mapped_pages = 256,
            .init_mapped_pages = 64,
            .max_pages = 512,
            .target_pages = 64,
            .shrink = true,
            .device = 0,
            .elastic_headroom_bytes = 0,
            .budget = tight_12g,
            .layers = layers,
            .live = live,
        };
        const auto full_restore = models::plan_elastic_step(shrink_no_double_headroom, kv, moe);
        SEPPIA_TEST_CHECK(!full_restore.is_noop);
        SEPPIA_TEST_CHECK(full_restore.fit);
        SEPPIA_TEST_EQ(full_restore.cold_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(full_restore.clamped_target_pages, 64);
        SEPPIA_TEST_EQ(full_restore.counts.at(0), k_moe_max);

        models::ElasticRequest shrink_with_stale_headroom = shrink_no_double_headroom;
        shrink_with_stale_headroom.elastic_headroom_bytes = 228 * k_mib;
        const auto degraded = models::plan_elastic_step(shrink_with_stale_headroom, kv, moe);
        SEPPIA_TEST_CHECK(degraded.fit);
        SEPPIA_TEST_CHECK(degraded.counts.at(0) < k_moe_max);
    }

    {
        mem::PoolConfig pool{};
        pool.max_slots = 4;
        pool.max_spec_verify_rows = 48;
        pool.neural_slots = 4;
        const std::size_t planned_graph =
            mem::prepare_graph_bytes(40, true, true, pool, mem::default_warm_graph_profile(true));
        SEPPIA_TEST_CHECK(planned_graph > mem::k_min_safety_bytes + 64 * k_mib);
        const mem::ElasticFillHeadroom uncaptured = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = planned_graph,
            .graph_pool_reserved_bytes = 16 * k_mib,
            .use_cuda_graphs = true,
            .graphs_captured = false,
        });
        SEPPIA_TEST_CHECK(uncaptured.floor_bytes > mem::k_min_safety_bytes);
        const mem::ElasticFillHeadroom captured = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = planned_graph,
            .graph_pool_reserved_bytes = 16 * k_mib,
            .use_cuda_graphs = true,
            .graphs_captured = true,
        });
        SEPPIA_TEST_EQ(captured.floor_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(captured.cap_bytes, mem::k_min_safety_bytes);
        const mem::ElasticFillHeadroom no_graphs = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = planned_graph,
            .graph_pool_reserved_bytes = 16 * k_mib,
            .use_cuda_graphs = false,
            .graphs_captured = false,
        });
        SEPPIA_TEST_EQ(no_graphs.floor_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(no_graphs.cap_bytes, mem::k_min_safety_bytes);

        constexpr int k_init_pages = 512;
        constexpr int k_peak_pages = 1024;
        constexpr int k_max_slots = 251;
        constexpr int k_peak_slots = 230;
        constexpr std::size_t k_kv_stride = 64 * std::size_t{1024};
        std::vector<std::size_t> kv_chunks(32, k_gran);
        std::vector<std::size_t> moe_chunks(k_peak_slots, k_gran);
        const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
            .mapped_bytes = 64 * k_mib,
            .page_stride_bytes = k_kv_stride,
            .granularity_bytes = k_gran,
            .is_fallback = false,
            .chunks = kv_chunks,
            .reserved_bytes = 256 * k_mib,
        }};
        const std::array<mem::CacheLayer, 1> layers{mem::CacheLayer{0, 64, k_max_slots, 1}};
        const std::array<int, 1> live{k_peak_slots};
        const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
            .mapped_bytes = static_cast<std::size_t>(k_peak_slots) * k_gran,
            .stride_bytes = k_gran,
            .granularity_bytes = k_gran,
            .max_slots = k_max_slots,
            .is_fallback = false,
            .chunks = moe_chunks,
            .reserved_bytes = static_cast<std::size_t>(k_max_slots) * k_gran,
            .layer_index = 0,
        }};

        TestElasticEnv env{};
        env.free_bytes = 512 * k_mib;
        env.floor_bytes = 512 * k_mib;
        env.owned_bytes = 20 * k_gib;
        env.trim_gain_bytes = 64 * k_mib;

        const models::ElasticRequest shrink_in{
            .current_mapped_pages = k_peak_pages,
            .init_mapped_pages = k_init_pages,
            .max_pages = 2048,
            .target_pages = k_init_pages,
            .shrink = true,
            .device = 0,
            .layers = layers,
            .live = live,
        };
        const models::ElasticOutcome res = env.run(shrink_in, kv, moe);
        SEPPIA_TEST_CHECK(res.applied);
        SEPPIA_TEST_EQ(env.trim_calls, 1);
        SEPPIA_TEST_EQ(env.reclaim_calls, 0);
        SEPPIA_TEST_EQ(res.plan.clamped_target_pages, k_init_pages);
        SEPPIA_TEST_EQ(res.plan.counts.at(0), k_max_slots);
    }

    {
        constexpr int k_init_pages = 16;
        constexpr int k_peak_pages = 128;
        const std::vector<std::size_t> kv_chunks(8, k_gran);
        const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
            .mapped_bytes = 8 * k_gran,
            .page_stride_bytes = k_gran / 16,
            .granularity_bytes = k_gran,
            .is_fallback = false,
            .chunks = kv_chunks,
            .reserved_bytes = 256 * k_mib,
        }};

        auto run_shrink = [&](int target_pages, bool release_to_driver,
                              std::size_t& out_pool_size, bool& out_release_donated) {
            TestElasticEnv env{};
            env.free_bytes = 4 * k_gib;
            env.floor_bytes = 512 * k_mib;
            env.owned_bytes = 16 * k_gib;
            env.pool.assign(11, cuda::VmmExtent{k_gran, 0});

            const models::ElasticRequest shrink_in{
                .current_mapped_pages = k_peak_pages,
                .init_mapped_pages = k_init_pages,
                .max_pages = 2048,
                .target_pages = target_pages,
                .shrink = true,
                .release_to_driver = release_to_driver,
                .device = 0,
            };
            const auto res = env.run(shrink_in, kv, {});
            out_pool_size = env.returned_pool_size;
            out_release_donated = env.returned_release_donated;
            return res;
        };

        std::size_t full_pre = 999;
        bool full_rel = false;
        const auto full_res = run_shrink(k_init_pages, false, full_pre, full_rel);
        SEPPIA_TEST_CHECK(full_res.applied);
        SEPPIA_TEST_EQ(full_pre, std::size_t{0});
        SEPPIA_TEST_CHECK(full_rel);

        std::size_t partial_pre = 999;
        bool partial_rel = false;
        const auto partial_res = run_shrink(64, false, partial_pre, partial_rel);
        SEPPIA_TEST_CHECK(partial_res.applied);
        SEPPIA_TEST_EQ(partial_pre, std::size_t{11});
        SEPPIA_TEST_CHECK(partial_rel);

        std::size_t drv_pre = 999;
        bool drv_rel = false;
        const auto drv_res = run_shrink(64, true, drv_pre, drv_rel);
        SEPPIA_TEST_CHECK(drv_res.applied);
        SEPPIA_TEST_EQ(drv_pre, std::size_t{0});
        SEPPIA_TEST_CHECK(drv_rel);
    }

    {
        const std::array<moe::PlaneSpec, 2> planes{
            moe::PlaneSpec{
                .mapped_bytes = 128 * k_mib,
                .stride_bytes = 2 * k_mib,
                .granularity_bytes = 2 * k_mib,
                .fetch_scratch_slots = 0,
                .max_slots = 256,
                .is_fallback = false,
                .used_bytes = 0,
                .layer_index = 0,
            },
            moe::PlaneSpec{
                .mapped_bytes = 512 * k_mib,
                .stride_bytes = 2 * k_mib,
                .granularity_bytes = 2 * k_mib,
                .fetch_scratch_slots = 0,
                .max_slots = 256,
                .is_fallback = false,
                .used_bytes = 0,
                .layer_index = 1,
            },
        };
        SEPPIA_TEST_EQ(moe::bytes_to_full_direct(planes), std::size_t{384} * k_mib);
    }

    {
        const std::vector<std::size_t> kv_chunks(4, 2 * k_mib);
        const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
            .mapped_bytes = 8 * k_mib,
            .page_stride_bytes = 2 * k_mib,
            .granularity_bytes = 2 * k_mib,
            .is_fallback = false,
            .chunks = kv_chunks,
            .reserved_bytes = 32 * k_mib,
        }};
        TestElasticEnv env{};
        env.free_bytes = 600 * k_mib;
        env.floor_bytes = 1024 * k_mib;
        env.owned_bytes = 16 * k_gib;

        const models::ElasticRequest grow_in{
            .current_mapped_pages = 4,
            .init_mapped_pages = 4,
            .max_pages = 16,
            .target_pages = 8,
            .shrink = false,
            .device = 0,
            .retry_vram_floor_bytes = 512 * k_mib,
        };
        const auto res = env.run(grow_in, kv, {});
        SEPPIA_TEST_CHECK(res.applied);
        SEPPIA_TEST_CHECK(!res.caches_reclaimed);
        SEPPIA_TEST_EQ(env.reclaim_calls, 0);
        SEPPIA_TEST_EQ(env.trim_calls, 1);
        SEPPIA_TEST_EQ(env.lower_calls, 1);
        SEPPIA_TEST_CHECK(!moe::allow_direct_expert_dispatch(false, true));
        SEPPIA_TEST_CHECK(!moe::allow_direct_expert_dispatch(true, false));
        SEPPIA_TEST_CHECK(moe::allow_direct_expert_dispatch(true, true));
    }
}

void test_startup_elastic_fill_budget_monotonicity_and_release_to_driver() {
    mem::PoolConfig pool{};
    pool.max_slots = 4;
    pool.max_spec_verify_rows = 32;

    models::StartupElasticFillInput base{};
    base.use_cuda_graphs = true;
    base.can_become_direct = true;
    base.num_layers = 48;
    base.has_drafter = true;
    base.pool = pool;
    base.warm_graphs = mem::default_warm_graph_profile(true);
    base.graph_pool_bytes = 256 * k_mib;
    base.spent_graph_bytes = 64 * k_mib;
    base.extra_resident_verify_pairs = 4;
    base.bytes_to_full_direct = 1024 * k_mib;
    base.steady_primary_floor_bytes = 512 * k_mib;
    base.cur_owned_bytes = 19 * k_gib;

    std::size_t prev_achievable = 0;
    bool saw_false = false;
    bool saw_true = false;
    for (std::size_t budget = 20 * k_gib; budget <= 24 * k_gib; budget += 128 * k_mib) {
        models::StartupElasticFillInput in = base;
        in.budget_cap_bytes = budget;
        in.cur_free_bytes = (24 * k_gib) - in.cur_owned_bytes;
        const auto plan = models::plan_startup_elastic_fill(in);
        saw_false |= !plan.allow_direct;
        saw_true |= plan.allow_direct;
        std::size_t avail = mem::sat_sub(in.cur_free_bytes, plan.fill_ceilings.floor_bytes);
        if (plan.fill_ceilings.cap_bytes.has_value()) {
            avail = std::min(avail, mem::sat_sub(*plan.fill_ceilings.cap_bytes,
                                                  in.cur_owned_bytes));
        }
        const std::size_t achievable = std::min(avail, in.bytes_to_full_direct);
        if (plan.allow_direct) {
            SEPPIA_TEST_EQ(achievable, in.bytes_to_full_direct);
        }
        SEPPIA_TEST_CHECK(achievable >= prev_achievable);
        prev_achievable = achievable;
    }
    SEPPIA_TEST_CHECK(saw_false);
    SEPPIA_TEST_CHECK(saw_true);

    const std::vector<std::size_t> kv_chunks(4, 2 * k_mib);
    const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
        .mapped_bytes = 8 * k_mib,
        .page_stride_bytes = 2 * k_mib,
        .granularity_bytes = 2 * k_mib,
        .is_fallback = false,
        .chunks = kv_chunks,
        .reserved_bytes = 32 * k_mib,
    }};
    TestElasticEnv env{};
    env.free_bytes = 4 * k_gib;
    env.floor_bytes = 512 * k_mib;
    env.pool.assign(6, cuda::VmmExtent{2 * k_mib, 0});

    const models::ElasticRequest idle_release{
        .current_mapped_pages = 4,
        .init_mapped_pages = 4,
        .max_pages = 16,
        .target_pages = 4,
        .shrink = true,
        .release_to_driver = true,
        .device = 0,
    };
    const auto noop_rel = env.run(idle_release, kv, {});
    SEPPIA_TEST_CHECK(noop_rel.plan.is_noop);
    SEPPIA_TEST_EQ(env.returned_pool_size, std::size_t{0});
}

void test_kv_only_shrink_commit_failure_returns_fail_oom_unapplied() {
    constexpr std::size_t k_gran = 2 * k_mib;
    constexpr std::size_t k_kv_stride = 512 * std::size_t{1024};
    constexpr std::size_t k_moe_stride = 2 * k_mib;

    const std::array<mem::CacheLayer, 1> layers{mem::CacheLayer{0, 2, 8, 1}};
    const std::array<int, 1> live{2};
    const std::vector<std::size_t> kv_chunks(4, k_gran);
    const std::vector<std::size_t> moe_chunks(2, k_gran);
    const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
        .mapped_bytes = 8 * k_mib,
        .page_stride_bytes = k_kv_stride,
        .granularity_bytes = k_gran,
        .is_fallback = false,
        .chunks = kv_chunks,
    }};
    const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
        .mapped_bytes = 4 * k_mib,
        .stride_bytes = k_moe_stride,
        .granularity_bytes = k_gran,
        .max_slots = 8,
        .is_fallback = false,
        .chunks = moe_chunks,
        .layer_index = 0,
    }};

    mem::Snapshot budget{};
    budget.limits.push_back({
        {mem::ResourceKind::device, 0},
        mem::Account{
            .free_bytes = 128 * k_mib,
            .floor_bytes = 16 * k_mib,
            .owned_bytes = 12 * k_mib,
            .cap_bytes = 0,
        },
        true,
    });

    const models::ElasticRequest input{
        .current_mapped_pages = 16,
        .init_mapped_pages = 4,
        .max_pages = 16,
        .target_pages = 4,
        .shrink = true,
        .release_to_driver = false,
        .device = 0,
        .layers = layers,
        .live = live,
    };

    models::ElasticState obs{};
    obs.budget = budget;
    obs.kv_planes = kv;
    obs.moe_planes = moe;

    models::ElasticCmd first{};
    for (int step = 0; step < 8; ++step) {
        first = models::step_elastic(input, obs);
        if (first.kind == models::ElasticCmdKind::commit_vmm) break;
    }
    SEPPIA_TEST_EQ(first.kind, models::ElasticCmdKind::commit_vmm);

    obs.vmm_commit_failed = true;
    obs.failed_resource = {mem::ResourceKind::device, 0};
    obs.failed_shortfall_bytes = k_gran;
    const models::ElasticCmd second = models::step_elastic(input, obs);
    SEPPIA_TEST_EQ(second.kind, models::ElasticCmdKind::commit_vmm);

    obs.vmm_commit_failed = true;
    obs.failed_resource = {mem::ResourceKind::device, 0};
    obs.failed_shortfall_bytes = 2 * k_gran;
    const models::ElasticCmd third = models::step_elastic(input, obs);
    SEPPIA_TEST_EQ(third.kind, models::ElasticCmdKind::fail_oom);
    const auto outcome = std::move(obs.outcome);
    SEPPIA_TEST_CHECK(!outcome.applied);
    SEPPIA_TEST_CHECK(!outcome.graphs_invalidated);
    SEPPIA_TEST_EQ(outcome.shortfall_bytes.value_or(0), 2 * k_gran);
}

void test_systemic_class_law3_startup_fill_and_direct_dispatch_floors() {
    constexpr std::size_t k_gran = 2 * k_mib;
    auto build_cache_planes = [&](std::size_t expert_stride, int floor_slots,
                                  std::vector<mem::CacheLayer>& layers_out,
                                  std::vector<moe::PlaneSpec>& planes_out) {
        layers_out.clear();
        planes_out.clear();
        for (int l = 0; l < 40; ++l) {
            layers_out.push_back(mem::CacheLayer{
                .layer = l, .floor_slots = floor_slots, .max_slots = 256, .weight = 1});
            const std::size_t mapped =
                math::align_up(static_cast<std::size_t>(floor_slots) * expert_stride, k_gran);
            planes_out.push_back(moe::PlaneSpec{
                .mapped_bytes = mapped,
                .stride_bytes = expert_stride,
                .granularity_bytes = k_gran,
                .fetch_scratch_slots = 0,
                .max_slots = 256,
                .is_fallback = false,
                .used_bytes = 0,
                .chunks = {},
                .reserved_bytes = math::align_up(std::size_t{256} * expert_stride, k_gran),
                .layer_index = static_cast<std::size_t>(l),
            });
        }
    };

    auto run_fill_scenario = [&](std::size_t total_vram, std::size_t nvml_free,
                                 std::size_t cuda_free, std::size_t owned_before_fill,
                                 bool is_wddm, std::optional<std::size_t> reserve,
                                 std::optional<std::size_t> budget_cap,
                                 std::size_t expert_stride, int floor_slots,
                                 bool& allow_direct_out, std::size_t& used_after_out) {
        std::vector<mem::CacheLayer> layers;
        std::vector<moe::PlaneSpec> planes;
        build_cache_planes(expert_stride, floor_slots, layers, planes);

        const mem::Reading reading = mem::observe_device_reading(mem::DeviceObservationInput{
            .cuda_free_bytes = cuda_free,
            .nvml_free_bytes = nvml_free,
            .total_bytes = total_vram,
            .owned_bytes = owned_before_fill,
            .nvml_process_usage_bytes = owned_before_fill,
            .is_wddm = is_wddm,
            .is_unified_memory = false,
        });
        const std::size_t steady_floor =
            mem::steady_floor_bytes(is_wddm, total_vram, reserve);
        models::StartupElasticFillInput fill_in{};
        fill_in.use_cuda_graphs = true;
        fill_in.can_become_direct = true;
        fill_in.num_layers = 40;
        fill_in.has_drafter = true;
        fill_in.pool.max_slots = 8;
        fill_in.pool.max_spec_verify_rows = 128;
        fill_in.warm_graphs = mem::default_warm_graph_profile(true);
        fill_in.graph_pool_bytes = 640 * k_mib;
        fill_in.spent_graph_bytes = 640 * k_mib;
        fill_in.extra_resident_verify_pairs = 2;
        fill_in.bytes_to_full_direct = moe::bytes_to_full_direct(planes);
        fill_in.steady_primary_floor_bytes = steady_floor;
        fill_in.cur_free_bytes = reading.free_bytes;
        fill_in.cur_owned_bytes = owned_before_fill;
        fill_in.budget_cap_bytes = budget_cap;
        fill_in.trim_inactive_graphs = true;

        const models::StartupElasticFillPlan fill_plan =
            models::plan_startup_elastic_fill(fill_in);
        allow_direct_out = fill_plan.allow_direct;

        mem::Snapshot snap{};
        snap.limits.push_back(mem::Limit{
            .resource = {mem::ResourceKind::device, 0},
            .account = mem::Account{
                .free_bytes = reading.free_bytes,
                .floor_bytes = fill_plan.fill_ceilings.floor_bytes,
                .owned_bytes = owned_before_fill,
                .cap_bytes = fill_plan.fill_ceilings.cap_bytes,
            },
            .is_resolved = true,
            .is_unified_memory = false,
        });
        const std::vector<int> counts = moe::fit_cache_prefix(snap, 0, layers, planes);
        std::size_t added_bytes = 0;
        for (std::size_t i = 0; i < planes.size(); ++i) {
            const std::size_t target = moe::plane_target_bytes(planes[i], counts[i]);
            added_bytes += mem::sat_sub(target, planes[i].mapped_bytes);
        }
        used_after_out = owned_before_fill + added_bytes;
        return *std::ranges::min_element(counts);
    };

    constexpr std::size_t k_iq4_stride = 1664 * std::size_t{1024};
    constexpr std::size_t k_q4xl_stride = 2098 * std::size_t{1024};
    constexpr std::size_t k_base_owned = 5200 * k_mib;

    {
        bool allow_direct = false;
        std::size_t used_after = 0;
        const int min_slots = run_fill_scenario(
            24 * k_gib, 23 * k_gib - k_base_owned, 23 * k_gib - k_base_owned, k_base_owned, false,
            std::nullopt, std::nullopt, k_iq4_stride, 8, allow_direct, used_after);
        SEPPIA_TEST_CHECK(min_slots >= 252);
        SEPPIA_TEST_CHECK(allow_direct);
        SEPPIA_TEST_CHECK(used_after <= 23 * k_gib);
    }

    {
        const std::size_t nvml_free = 23 * k_gib - k_base_owned;
        const std::size_t cuda_free_lagged = mem::sat_sub(nvml_free, 7 * k_gib);
        struct WddmFlagCase {
            std::optional<std::size_t> reserve;
            std::optional<std::size_t> budget;
        };
        for (const WddmFlagCase& c : std::array<WddmFlagCase, 3>{{
                 {std::nullopt, std::nullopt},
                 {1280 * k_mib, std::nullopt},
                 {768 * k_mib, 23 * k_gib},
             }}) {
            bool allow_direct = false;
            std::size_t used_after = 0;
            const int min_slots = run_fill_scenario(
                24 * k_gib, nvml_free, cuda_free_lagged, k_base_owned, true, c.reserve, c.budget,
                k_iq4_stride, 8, allow_direct, used_after);
            SEPPIA_TEST_CHECK(min_slots >= 230);
            SEPPIA_TEST_CHECK(used_after * 100u >= (24 * k_gib) * 85u);
            SEPPIA_TEST_CHECK(used_after <= c.budget.value_or(23 * k_gib));
        }

        bool q4xl_direct = false;
        std::size_t q4xl_used = 0;
        const int q4xl_slots = run_fill_scenario(
            24 * k_gib, nvml_free, cuda_free_lagged, k_base_owned, true, std::nullopt,
            std::nullopt, k_q4xl_stride, 8, q4xl_direct, q4xl_used);
        SEPPIA_TEST_CHECK(q4xl_slots >= 200);
        SEPPIA_TEST_CHECK(q4xl_used <= 23 * k_gib);
    }

    for (const bool is_wddm : {false, true}) {
        const std::size_t nvml_free = 31 * k_gib - k_base_owned;
        const std::size_t cuda_free = is_wddm ? mem::sat_sub(nvml_free, 7 * k_gib) : nvml_free;
        bool allow_direct = false;
        std::size_t used_after = 0;
        const int min_slots = run_fill_scenario(
            32 * k_gib, nvml_free, cuda_free, k_base_owned, is_wddm, std::nullopt, std::nullopt,
            k_iq4_stride, 8, allow_direct, used_after);
        SEPPIA_TEST_EQ(min_slots, 256);
        SEPPIA_TEST_CHECK(allow_direct);
        SEPPIA_TEST_CHECK(used_after <= 31 * k_gib);
    }
}

void test_spill_vmm_startup_cap_grows_above_planner_vram_slots() {
    SEPPIA_TEST_EQ(moe::spill_vmm_cap_slots(6, 128, true), 127);
    SEPPIA_TEST_EQ(moe::spill_vmm_cap_slots(6, 128, false), 6);
    SEPPIA_TEST_EQ(moe::spill_vmm_cap_slots(127, 128, true), 127);

    constexpr int k_layers = 4;
    constexpr int k_experts = 128;
    constexpr int k_init_slots = 6;
    constexpr std::size_t k_stride = 2 * k_mib;
    constexpr std::size_t k_gran = 2 * k_mib;
    const int cap_slots = moe::spill_vmm_cap_slots(k_init_slots, k_experts, true);
    SEPPIA_TEST_EQ(cap_slots, 127);

    std::vector<mem::CacheLayer> layers;
    std::vector<moe::PlaneSpec> planes;
    std::vector<std::size_t> mapped(k_layers, static_cast<std::size_t>(k_init_slots) * k_stride);
    for (int i = 0; i < k_layers; ++i) {
        layers.push_back(mem::CacheLayer{
            .layer = i, .floor_slots = k_init_slots, .max_slots = cap_slots, .weight = 1u});
        planes.push_back(moe::PlaneSpec{
            .mapped_bytes = mapped[static_cast<std::size_t>(i)],
            .stride_bytes = k_stride,
            .granularity_bytes = k_gran,
            .max_slots = cap_slots,
            .is_fallback = false,
            .reserved_bytes = static_cast<std::size_t>(cap_slots) * k_stride,
            .layer_index = static_cast<std::size_t>(i),
        });
    }

    const std::size_t free_vram = 418 * k_mib;
    const std::size_t floor_vram = 128 * k_mib;
    auto observe = [&]() -> mem::Snapshot {
        mem::Account acc{};
        acc.free_bytes = free_vram;
        acc.floor_bytes = floor_vram;
        return mem::Snapshot{{{mem::Limit{{mem::ResourceKind::device, 0}, acc}}}, 1u};
    };
    auto grow_to = [&](std::span<const int> counts) {
        for (int i = 0; i < k_layers; ++i) {
            mapped[static_cast<std::size_t>(i)] =
                static_cast<std::size_t>(counts[static_cast<std::size_t>(i)]) * k_stride;
        }
    };
    auto shrink_to = [&](std::span<const int> counts) { grow_to(counts); };

    const moe::CacheFill res = moe::fill_cache(0, layers, planes, observe, grow_to, shrink_to);
    SEPPIA_TEST_CHECK(!res.partial);
    SEPPIA_TEST_EQ(res.committed_counts.size(), static_cast<std::size_t>(k_layers));
    for (int c : res.committed_counts) {
        SEPPIA_TEST_CHECK(c > k_init_slots);
        SEPPIA_TEST_CHECK(c <= cap_slots);
    }
    const int min_after = *std::ranges::min_element(res.committed_counts);
    SEPPIA_TEST_CHECK(min_after >= 40);

    for (int i = 0; i < k_layers; ++i) {
        layers[static_cast<std::size_t>(i)].restore_target_slots =
            res.committed_counts[static_cast<std::size_t>(i)];
        SEPPIA_TEST_EQ(layers[static_cast<std::size_t>(i)].max_slots, cap_slots);
        SEPPIA_TEST_EQ(layers[static_cast<std::size_t>(i)].effective_restore_target(),
                       res.committed_counts[static_cast<std::size_t>(i)]);
    }
}

void test_dual_graph_retention_blocks_direct_when_second_set_exceeds_headroom() {
    mem::PoolConfig pool{};
    pool.max_slots = 2;
    pool.max_spec_verify_rows = 48;
    pool.neural_slots = 2;
    pool.kv.initial_mapped_pages = 512;
    pool.kv.reserved_pages = 65536;

    models::StartupElasticFillInput in{};
    in.use_cuda_graphs = true;
    in.can_become_direct = true;
    in.num_layers = 40;
    in.has_drafter = true;
    in.pool = pool;
    in.warm_graphs = mem::default_warm_graph_profile(true);
    in.graph_pool_bytes = 600 * k_mib;
    in.spent_graph_bytes = 600 * k_mib;
    in.bytes_to_full_direct = 900 * k_mib;
    in.steady_primary_floor_bytes = 512 * k_mib;
    in.cur_free_bytes = 1700 * k_mib;
    in.cur_owned_bytes = 22 * k_gib;
    in.trim_inactive_graphs = false;

    const models::StartupElasticFillPlan dual_plan = models::plan_startup_elastic_fill(in);
    SEPPIA_TEST_CHECK(!dual_plan.allow_direct);
    SEPPIA_TEST_CHECK(!dual_plan.expects_dual_dispatch);
    SEPPIA_TEST_CHECK(dual_plan.should_fill);

    in.cur_free_bytes = 2500 * k_mib;
    const models::StartupElasticFillPlan roomy_plan = models::plan_startup_elastic_fill(in);
    SEPPIA_TEST_CHECK(roomy_plan.allow_direct);
    SEPPIA_TEST_CHECK(roomy_plan.expects_dual_dispatch);
    SEPPIA_TEST_CHECK(roomy_plan.second_graph_est_bytes >= 600 * k_mib);
}

void test_elastic_grow_releases_unborrowed_donated_chunks_and_rollback() {
    constexpr std::size_t k_gran = 2 * k_mib;
    constexpr std::size_t k_kv_stride = 512 * std::size_t{1024};
    constexpr std::size_t k_moe_stride = 4 * k_mib;

    const std::array<mem::CacheLayer, 1> layers{mem::CacheLayer{0, 1, 4, 1}};
    const std::array<int, 1> live{2};
    const std::vector<std::size_t> kv_chunks(2, k_gran);
    const std::vector<std::size_t> moe_chunks(4, k_gran);
    const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
        .mapped_bytes = 4 * k_mib,
        .page_stride_bytes = k_kv_stride,
        .granularity_bytes = k_gran,
        .is_fallback = false,
        .chunks = kv_chunks,
    }};
    const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
        .mapped_bytes = 8 * k_mib,
        .stride_bytes = k_moe_stride,
        .granularity_bytes = k_gran,
        .max_slots = 4,
        .is_fallback = false,
        .chunks = moe_chunks,
        .layer_index = 0,
    }};

    auto make_tight_budget = [&] {
        mem::Snapshot budget{};
        budget.limits.push_back({
            {mem::ResourceKind::device, 0},
            mem::Account{
                .free_bytes = 16 * k_mib,
                .floor_bytes = 16 * k_mib,
                .owned_bytes = 12 * k_mib,
                .cap_bytes = 12 * k_mib,
            },
            true,
        });
        return budget;
    };

    for (std::size_t pre_pool_chunks : {std::size_t{0}, std::size_t{1}}) {
        const std::vector<cuda::VmmExtent> pool(pre_pool_chunks, {k_gran, 0});
        const models::ElasticRequest grow_req{
            .current_mapped_pages = 8,
            .init_mapped_pages = 8,
            .max_pages = 32,
            .target_pages = 12,
            .shrink = false,
            .release_to_driver = false,
            .device = 0,
            .layers = layers,
            .live = live,
        };
        models::ElasticState state{};
        state.budget = make_tight_budget();
        state.pool = pool;
        state.kv_planes = kv;
        state.moe_planes = moe;

        const models::ElasticCmd commit_cmd = models::step_elastic(grow_req, state);
        SEPPIA_TEST_EQ(commit_cmd.kind, models::ElasticCmdKind::commit_vmm);
        SEPPIA_TEST_EQ(commit_cmd.targets.size(), std::size_t{2});
        SEPPIA_TEST_EQ(commit_cmd.targets[0].bytes, 6 * k_mib);
        if (pre_pool_chunks == 0) {
            SEPPIA_TEST_EQ(commit_cmd.targets[1].donated, std::size_t{2});
            SEPPIA_TEST_EQ(commit_cmd.targets[0].borrowed.size(), std::size_t{1});
        }

        const models::ElasticCmd done_cmd = models::step_elastic(grow_req, state);
        SEPPIA_TEST_EQ(done_cmd.kind, models::ElasticCmdKind::done);
        SEPPIA_TEST_CHECK(done_cmd.release_donated);
        SEPPIA_TEST_CHECK(!done_cmd.release_all_pool);
        SEPPIA_TEST_CHECK(!done_cmd.trim_pools);
        SEPPIA_TEST_CHECK(state.outcome.applied);

        models::ElasticState fail_state{};
        fail_state.budget = make_tight_budget();
        fail_state.pool = pool;
        fail_state.kv_planes = kv;
        fail_state.moe_planes = moe;
        const models::ElasticCmd fail_commit = models::step_elastic(grow_req, fail_state);
        SEPPIA_TEST_EQ(fail_commit.kind, models::ElasticCmdKind::commit_vmm);
        fail_state.vmm_commit_failed = true;
        fail_state.failed_resource = {mem::ResourceKind::device, 0};
        fail_state.failed_shortfall_bytes = k_gran;
        const models::ElasticCmd fail_cmd = models::step_elastic(grow_req, fail_state);
        SEPPIA_TEST_EQ(fail_cmd.kind, models::ElasticCmdKind::fail_oom);
        SEPPIA_TEST_CHECK(!fail_cmd.release_donated);
        SEPPIA_TEST_CHECK(!fail_cmd.release_all_pool);
        SEPPIA_TEST_CHECK(!fail_state.outcome.applied);
    }

    {
        const std::vector<std::size_t> grown_kv_chunks(4, k_gran);
        const std::array<models::KvPlaneSpec, 1> grown_kv{models::KvPlaneSpec{
            .mapped_bytes = 8 * k_mib,
            .page_stride_bytes = k_kv_stride,
            .granularity_bytes = k_gran,
            .is_fallback = false,
            .chunks = grown_kv_chunks,
        }};
        const models::ElasticRequest shrink_full{
            .current_mapped_pages = 16,
            .init_mapped_pages = 8,
            .max_pages = 32,
            .target_pages = 8,
            .shrink = true,
            .release_to_driver = false,
            .device = 0,
            .layers = layers,
            .live = live,
        };
        models::ElasticState full_state{};
        full_state.budget = make_tight_budget();
        full_state.kv_planes = grown_kv;
        full_state.moe_planes = moe;
        models::ElasticCmd c1{};
        for (int s = 0; s < 4; ++s) {
            c1 = models::step_elastic(shrink_full, full_state);
            if (c1.kind != models::ElasticCmdKind::reclaim) break;
        }
        SEPPIA_TEST_EQ(c1.kind, models::ElasticCmdKind::commit_vmm);
        const models::ElasticCmd d1 = models::step_elastic(shrink_full, full_state);
        SEPPIA_TEST_EQ(d1.kind, models::ElasticCmdKind::done);
        SEPPIA_TEST_CHECK(d1.release_donated);
        SEPPIA_TEST_CHECK(d1.release_all_pool);

        models::ElasticRequest shrink_partial = shrink_full;
        shrink_partial.target_pages = 12;
        models::ElasticState partial_state{};
        partial_state.budget = make_tight_budget();
        partial_state.kv_planes = grown_kv;
        partial_state.moe_planes = moe;
        models::ElasticCmd c2{};
        for (int s = 0; s < 4; ++s) {
            c2 = models::step_elastic(shrink_partial, partial_state);
            if (c2.kind != models::ElasticCmdKind::reclaim) break;
        }
        SEPPIA_TEST_EQ(c2.kind, models::ElasticCmdKind::commit_vmm);
        const models::ElasticCmd d2 = models::step_elastic(shrink_partial, partial_state);
        SEPPIA_TEST_EQ(d2.kind, models::ElasticCmdKind::done);
        SEPPIA_TEST_CHECK(d2.release_donated);
        SEPPIA_TEST_CHECK(!d2.release_all_pool);
    }
}

void test_kv_memory_stats_reservoir_observability() {
    constexpr int k_init_pages = 32;
    constexpr int k_reserved_pages = 512;
    StrictVmmMockRuntime runtime(/*max_slots=*/4, /*reserved_pages=*/k_reserved_pages,
                                 /*init_pages=*/k_init_pages, /*max_moe_slots=*/256);
    const std::size_t page_bytes = runtime.batch_spec().kv_page_bytes;
    const std::size_t init_committed = static_cast<std::size_t>(k_init_pages) * page_bytes;
    const std::size_t reserved_total = static_cast<std::size_t>(k_reserved_pages) * page_bytes;

    engine::LoopConfig loop_config{};
    loop_config.prefill_chunk_tokens = 256;
    {
        engine::Loop loop(runtime, nullptr, nullptr, loop_config);

        const models::KvMemoryStats initial_mem = runtime.kv_memory_stats();
        SEPPIA_TEST_EQ(initial_mem.committed_bytes, init_committed);
        SEPPIA_TEST_EQ(initial_mem.reserved_bytes, reserved_total);
        SEPPIA_TEST_EQ(initial_mem.reservoir_bytes, std::size_t{0});

        const engine::LoopStats initial_loop = loop.stats();
        SEPPIA_TEST_EQ(initial_loop.kv_vmm_committed_bytes, init_committed);
        SEPPIA_TEST_EQ(initial_loop.kv_vmm_reserved_bytes, reserved_total);
        SEPPIA_TEST_EQ(initial_loop.kv_vmm_reservoir_bytes, std::size_t{0});

        std::vector<int32_t> prompt_tokens(2048);
        for (int i = 0; i < 2048; ++i) {
            prompt_tokens[static_cast<std::size_t>(i)] = 10 + (i % 900);
        }
        const GenerateStats gen =
            loop.generate(Prompt{prompt_tokens, {}}, 4, Sampling{}, {}, g_null_stream);
        SEPPIA_TEST_EQ(gen.generated_tokens, 4);
    }

    const int grown_pages = runtime.mapped_pages();
    SEPPIA_TEST_CHECK(grown_pages > k_init_pages);
    const std::size_t grown_committed = static_cast<std::size_t>(grown_pages) * page_bytes;
    const models::KvMemoryStats grown_mem = runtime.kv_memory_stats();
    SEPPIA_TEST_EQ(grown_mem.committed_bytes, grown_committed);
    SEPPIA_TEST_EQ(grown_mem.reservoir_bytes, std::size_t{0});

    const int shrunk_pages = runtime.resize_kv(models::KvResizeRequest{
        .mode = models::KvResizeMode::shrink,
        .target_pages = k_init_pages,
        .release_to_driver = false,
    });
    SEPPIA_TEST_EQ(shrunk_pages, k_init_pages);

    const std::size_t expected_reservoir =
        static_cast<std::size_t>(grown_pages - k_init_pages) * page_bytes;
    SEPPIA_TEST_CHECK(expected_reservoir > 0);
    const models::KvMemoryStats retained_mem = runtime.kv_memory_stats();
    SEPPIA_TEST_EQ(retained_mem.committed_bytes, init_committed);
    SEPPIA_TEST_EQ(retained_mem.reserved_bytes, reserved_total);
    SEPPIA_TEST_EQ(retained_mem.reservoir_bytes, expected_reservoir);
    SEPPIA_TEST_CHECK(retained_mem.committed_bytes <
                      retained_mem.committed_bytes + retained_mem.reservoir_bytes);

    engine::Loop observer_loop(runtime, nullptr, nullptr, loop_config);
    const engine::LoopStats retained_loop = observer_loop.stats();
    SEPPIA_TEST_EQ(retained_loop.kv_vmm_committed_bytes, init_committed);
    SEPPIA_TEST_EQ(retained_loop.kv_vmm_reserved_bytes, reserved_total);
    SEPPIA_TEST_EQ(retained_loop.kv_vmm_reservoir_bytes, expected_reservoir);

    const models::ReclaimStep step_with_reservoir = models::next_reclaim_step(models::ReclaimState{
        .free_vram_bytes = std::size_t{0},
        .need_bytes = expected_reservoir,
        .reservoir_bytes = retained_mem.reservoir_bytes,
        .can_release_scratch = true,
        .can_clear_caches = true,
        .can_lend_moe = true,
    });
    SEPPIA_TEST_EQ(step_with_reservoir.action, models::ReclaimAction::clear_reservoir);

    observer_loop.clear_caches();
    const models::KvMemoryStats cleared_mem = runtime.kv_memory_stats();
    SEPPIA_TEST_EQ(cleared_mem.committed_bytes, init_committed);
    SEPPIA_TEST_EQ(cleared_mem.reserved_bytes, reserved_total);
    SEPPIA_TEST_EQ(cleared_mem.reservoir_bytes, std::size_t{0});

    const engine::LoopStats cleared_loop = observer_loop.stats();
    SEPPIA_TEST_EQ(cleared_loop.kv_vmm_committed_bytes, init_committed);
    SEPPIA_TEST_EQ(cleared_loop.kv_vmm_reserved_bytes, reserved_total);
    SEPPIA_TEST_EQ(cleared_loop.kv_vmm_reservoir_bytes, std::size_t{0});

    runtime.set_kv_reservoir_bytes(8 * k_mib);
    SEPPIA_TEST_EQ(runtime.kv_memory_stats().committed_bytes, init_committed);
    SEPPIA_TEST_EQ(runtime.kv_memory_stats().reservoir_bytes, 8 * k_mib);
    runtime.set_kv_reservoir_bytes(0);
    SEPPIA_TEST_EQ(runtime.kv_memory_stats().reservoir_bytes, std::size_t{0});

    const models::ReclaimStep step_without_reservoir =
        models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = std::size_t{0},
            .need_bytes = expected_reservoir,
            .reservoir_bytes = runtime.kv_memory_stats().reservoir_bytes,
            .can_release_scratch = true,
            .can_clear_caches = true,
            .can_lend_moe = true,
        });
    SEPPIA_TEST_CHECK(step_without_reservoir.action != models::ReclaimAction::clear_reservoir);
}

void test_fill_cache_backs_off_on_driver_overhead_bump() {
    constexpr std::size_t k_gran = std::size_t{2} << 20;
    constexpr std::size_t k_stride = k_gran;
    const std::vector<mem::CacheLayer> layers{
        mem::CacheLayer{0, 2, 8, 1},
    };
    const std::vector<moe::PlaneSpec> base_planes{
        moe::PlaneSpec{
            .mapped_bytes = 2 * k_gran,
            .stride_bytes = k_stride,
            .granularity_bytes = k_gran,
            .fetch_scratch_slots = 0,
            .max_slots = 8,
            .is_fallback = false,
            .reserved_bytes = 8 * k_gran,
            .layer_index = 0,
        },
    };
    constexpr std::size_t k_cap_bytes = 6 * k_gran;
    std::size_t mapped_bytes = 2 * k_gran;
    std::size_t driver_bump_bytes = 0;
    int table_live_slots = 2;

    const auto observe = [&]() -> mem::Snapshot {
        mem::Snapshot snap{};
        mem::Account acc{};
        acc.free_bytes = 16 * k_gran;
        acc.floor_bytes = k_gran;
        acc.owned_bytes = mapped_bytes + driver_bump_bytes;
        acc.observed_used_bytes = mapped_bytes + driver_bump_bytes;
        acc.cap_bytes = k_cap_bytes;
        snap.limits.push_back(mem::Limit{
            .resource = mem::Resource{mem::ResourceKind::device, 0},
            .account = acc,
            .is_resolved = true,
        });
        return snap;
    };
    const auto grow_to = [&](std::span<const int> counts) {
        mapped_bytes = static_cast<std::size_t>(counts[0]) * k_gran;
        table_live_slots = counts[0];
        if (driver_bump_bytes == 0) driver_bump_bytes = k_gran;
        if (mapped_bytes + driver_bump_bytes > k_cap_bytes) {
            throw mem::Exhausted(mem::Resource{mem::ResourceKind::device, 0}, "driver_bump",
                                 (mapped_bytes + driver_bump_bytes) - k_cap_bytes);
        }
    };
    const auto shrink_to = [&](std::span<const int> counts) {
        table_live_slots = counts[0];
        mapped_bytes = static_cast<std::size_t>(counts[0]) * k_gran;
    };

    const moe::CacheFill res = moe::fill_cache(0, layers, base_planes, observe, grow_to, shrink_to);
    SEPPIA_TEST_CHECK(res.partial);
    SEPPIA_TEST_EQ(res.requested_counts.at(0), 6);
    SEPPIA_TEST_EQ(res.committed_counts.at(0), 5);
    SEPPIA_TEST_EQ(table_live_slots, 5);
    SEPPIA_TEST_EQ(mapped_bytes + driver_bump_bytes, k_cap_bytes);
}

void test_s3_elastic_headroom_unfrozen_convergence_and_mt12_tsan() {
    {
        const mem::ElasticFillHeadroom no_graphs = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = 400 * k_mib,
            .graph_pool_reserved_bytes = 0,
            .use_cuda_graphs = false,
            .graphs_captured = false,
            .pending_second_graph_set_bytes = 0,
            .reserved_vram_grow_bytes = 0,
            .add_dual_cap_safety = false,
        });
        SEPPIA_TEST_EQ(no_graphs.floor_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(no_graphs.cap_bytes, mem::k_min_safety_bytes);

        const mem::ElasticFillHeadroom captured_zero = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = 400 * k_mib,
            .graph_pool_reserved_bytes = 250 * k_mib,
            .use_cuda_graphs = true,
            .graphs_captured = true,
            .pending_second_graph_set_bytes = 0,
            .reserved_vram_grow_bytes = 32 * k_mib,
            .add_dual_cap_safety = false,
        });
        SEPPIA_TEST_EQ(captured_zero.floor_bytes, 32 * k_mib);
        SEPPIA_TEST_EQ(captured_zero.cap_bytes, mem::k_min_safety_bytes + 32 * k_mib);

        const models::ElasticFillCeilings retry_ceilings = models::compute_elastic_fill_ceilings(
            mem::k_min_safety_bytes, 20 * k_gib, 4 * k_gib, 16 * k_gib, captured_zero);
        SEPPIA_TEST_EQ(retry_ceilings.floor_bytes, mem::k_min_safety_bytes + 32 * k_mib);
        SEPPIA_TEST_CHECK(retry_ceilings.cap_bytes.has_value());
        SEPPIA_TEST_EQ(*retry_ceilings.cap_bytes,
                       20 * k_gib - (mem::k_min_safety_bytes + 32 * k_mib));

        const mem::ElasticFillHeadroom dual_pending = mem::plan_elastic_fill_headroom({
            .planned_graph_bytes = 600 * k_mib,
            .graph_pool_reserved_bytes = 300 * k_mib,
            .use_cuda_graphs = true,
            .graphs_captured = true,
            .pending_second_graph_set_bytes = 200 * k_mib,
            .reserved_vram_grow_bytes = 16 * k_mib,
            .add_dual_cap_safety = true,
        });
        SEPPIA_TEST_EQ(dual_pending.floor_bytes, 216 * k_mib);
        SEPPIA_TEST_EQ(dual_pending.cap_bytes, 216 * k_mib + mem::k_dual_cap_safety_bytes);
    }

    {
        moe::CacheSummary non_degraded{};
        non_degraded.live_slots = 192;
        non_degraded.max_slots = 256;
        non_degraded.partial = false;
        non_degraded.spill_lent_bytes = 0;
        SEPPIA_TEST_CHECK(!non_degraded.is_degraded());

        moe::CacheSummary partial_summary = non_degraded;
        partial_summary.partial = true;
        SEPPIA_TEST_CHECK(partial_summary.is_degraded());

        moe::CacheSummary lent_summary = non_degraded;
        lent_summary.spill_lent_bytes = 2 * k_mib;
        SEPPIA_TEST_CHECK(lent_summary.is_degraded());
    }

    {
        constexpr std::size_t k_gran = 2 * k_mib;
        constexpr std::size_t k_kv_stride = 256 * std::size_t{1024};
        constexpr int k_init_pages = 16;
        constexpr int k_peak_pages = 144;
        constexpr int k_floor_slots = 64;
        constexpr int k_startup_slots = 192;
        constexpr int k_max_slots = 256;

        std::array<mem::CacheLayer, 1> layers{
            mem::CacheLayer{.layer = 0,
                            .floor_slots = k_floor_slots,
                            .max_slots = k_max_slots,
                            .weight = 1,
                            .restore_target_slots = k_startup_slots}};
        std::array<int, 1> live{k_startup_slots};
        int mapped_pages = k_init_pages;
        std::size_t initial_vmm_bytes = static_cast<std::size_t>(k_startup_slots) * k_gran;

        auto make_planes = [&]() {
            const std::size_t kv_bytes = static_cast<std::size_t>(mapped_pages) * k_kv_stride;
            const std::size_t moe_bytes = static_cast<std::size_t>(live[0]) * k_gran;
            return std::pair{
                std::vector<std::size_t>(kv_bytes / k_gran, k_gran),
                std::vector<std::size_t>(moe_bytes / k_gran, k_gran),
            };
        };

        auto run_step = [&](int target_pages, bool shrink, std::size_t free_bytes,
                            std::size_t floor_bytes) {
            auto [kv_chunks, moe_chunks] = make_planes();
            const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
                .mapped_bytes = kv_chunks.size() * k_gran,
                .page_stride_bytes = k_kv_stride,
                .granularity_bytes = k_gran,
                .is_fallback = false,
                .chunks = kv_chunks,
                .reserved_bytes = 512 * k_mib,
            }};
            const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
                .mapped_bytes = moe_chunks.size() * k_gran,
                .stride_bytes = k_gran,
                .granularity_bytes = k_gran,
                .max_slots = k_max_slots,
                .is_fallback = false,
                .chunks = moe_chunks,
                .reserved_bytes = static_cast<std::size_t>(k_max_slots) * k_gran,
                .layer_index = 0,
            }};
            mem::Snapshot snap{};
            snap.limits.push_back({{mem::ResourceKind::device, 0},
                                   {.free_bytes = free_bytes, .floor_bytes = floor_bytes},
                                   true,
                                   false});
            const models::ElasticRequest req{
                .current_mapped_pages = mapped_pages,
                .init_mapped_pages = k_init_pages,
                .max_pages = 512,
                .target_pages = target_pages,
                .shrink = shrink,
                .device = 0,
                .budget = snap,
                .layers = layers,
                .live = live,
            };
            return models::plan_elastic_step(req, kv, moe);
        };

        const models::ElasticStepPlan idle_plan = run_step(k_init_pages, false, 64 * k_mib, 64 * k_mib);
        SEPPIA_TEST_CHECK(idle_plan.is_noop);

        for (int turn = 0; turn < 20; ++turn) {
            const models::ElasticStepPlan grow_plan =
                run_step(k_peak_pages, false, 64 * k_mib, 64 * k_mib);
            SEPPIA_TEST_CHECK(grow_plan.fit);
            SEPPIA_TEST_CHECK(!grow_plan.is_noop);
            SEPPIA_TEST_EQ(grow_plan.clamped_target_pages, k_peak_pages);
            SEPPIA_TEST_CHECK(grow_plan.counts[0] < k_startup_slots);
            mapped_pages = grow_plan.clamped_target_pages;
            live[0] = grow_plan.counts[0];
            SEPPIA_TEST_CHECK(live[0] < layers[0].effective_restore_target());

            const models::ElasticStepPlan shrink_plan =
                run_step(k_init_pages, true, 64 * k_mib, 64 * k_mib);
            SEPPIA_TEST_CHECK(shrink_plan.fit);
            SEPPIA_TEST_CHECK(!shrink_plan.is_noop);
            SEPPIA_TEST_EQ(shrink_plan.clamped_target_pages, k_init_pages);
            SEPPIA_TEST_EQ(shrink_plan.counts[0], k_startup_slots);
            mapped_pages = shrink_plan.clamped_target_pages;
            live[0] = shrink_plan.counts[0];
            SEPPIA_TEST_EQ(live[0], layers[0].effective_restore_target());
            SEPPIA_TEST_CHECK(run_step(k_init_pages, true, 64 * k_mib, 64 * k_mib).is_noop);
        }

        const models::ElasticStepPlan borrow_before_promo =
            run_step(k_peak_pages, false, 64 * k_mib, 64 * k_mib);
        SEPPIA_TEST_CHECK(borrow_before_promo.fit);
        mapped_pages = borrow_before_promo.clamped_target_pages;
        live[0] = borrow_before_promo.counts[0];

        const models::ElasticStepPlan promote_plan =
            run_step(k_init_pages, true, 128 * k_mib, 64 * k_mib);
        SEPPIA_TEST_CHECK(promote_plan.fit);
        SEPPIA_TEST_CHECK(promote_plan.counts[0] > k_startup_slots);
        SEPPIA_TEST_CHECK(promote_plan.counts[0] <= k_max_slots);
        mapped_pages = promote_plan.clamped_target_pages;
        live[0] = promote_plan.counts[0];
        layers[0].restore_target_slots =
            std::max(layers[0].restore_target_slots, live[0]);
        const std::size_t mapped_after_promo = static_cast<std::size_t>(live[0]) * k_gran;
        initial_vmm_bytes = std::max(initial_vmm_bytes, mapped_after_promo);
        const std::size_t lent_after_promo =
            initial_vmm_bytes > mapped_after_promo ? (initial_vmm_bytes - mapped_after_promo) : 0;
        SEPPIA_TEST_EQ(lent_after_promo, std::size_t{0});
        SEPPIA_TEST_EQ(live[0], layers[0].effective_restore_target());
        SEPPIA_TEST_CHECK(run_step(k_init_pages, true, 64 * k_mib, 64 * k_mib).is_noop);

        const int promoted_slots = live[0];
        const models::ElasticStepPlan borrow_after_promo =
            run_step(k_peak_pages, false, 64 * k_mib, 64 * k_mib);
        SEPPIA_TEST_CHECK(borrow_after_promo.fit);
        mapped_pages = borrow_after_promo.clamped_target_pages;
        live[0] = borrow_after_promo.counts[0];
        SEPPIA_TEST_CHECK(live[0] < promoted_slots);

        const models::ElasticStepPlan restore_after_promo =
            run_step(k_init_pages, true, 64 * k_mib, 64 * k_mib);
        SEPPIA_TEST_CHECK(restore_after_promo.fit);
        SEPPIA_TEST_EQ(restore_after_promo.counts[0], promoted_slots);
        mapped_pages = restore_after_promo.clamped_target_pages;
        live[0] = restore_after_promo.counts[0];
        SEPPIA_TEST_CHECK(run_step(k_init_pages, true, 64 * k_mib, 64 * k_mib).is_noop);

        {
            auto [kv_chunks, moe_chunks] = make_planes();
            const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
                .mapped_bytes = kv_chunks.size() * k_gran,
                .page_stride_bytes = k_kv_stride,
                .granularity_bytes = k_gran,
                .is_fallback = false,
                .chunks = kv_chunks,
                .reserved_bytes = 512 * k_mib,
            }};
            std::array<int, 1> degraded_live{k_floor_slots};
            std::vector<std::size_t> degraded_chunks(static_cast<std::size_t>(k_floor_slots),
                                                     k_gran);
            const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
                .mapped_bytes = degraded_chunks.size() * k_gran,
                .stride_bytes = k_gran,
                .granularity_bytes = k_gran,
                .max_slots = k_max_slots,
                .is_fallback = false,
                .chunks = degraded_chunks,
                .reserved_bytes = static_cast<std::size_t>(k_max_slots) * k_gran,
                .layer_index = 0,
            }};
            mem::Snapshot snap{};
            snap.limits.push_back({{mem::ResourceKind::device, 0},
                                   {.free_bytes = 512 * k_mib, .floor_bytes = 64 * k_mib},
                                   true,
                                   false});
            const models::ElasticRequest req{
                .current_mapped_pages = k_init_pages,
                .init_mapped_pages = k_init_pages,
                .max_pages = 512,
                .target_pages = k_init_pages,
                .shrink = true,
                .device = 0,
                .budget = snap,
                .layers = layers,
                .live = degraded_live,
            };
            models::ElasticState st{};
            st.budget = snap;
            st.kv_planes = kv;
            st.moe_planes = moe;
            const models::ElasticCmd cmd1 = models::step_elastic(req, st);
            SEPPIA_TEST_EQ(cmd1.kind, models::ElasticCmdKind::commit_vmm);
            st.vmm_commit_failed = true;
            st.failed_resource = {mem::ResourceKind::device, 0};
            st.failed_shortfall_bytes = 64 * k_mib;
            const models::ElasticCmd cmd2 = models::step_elastic(req, st);
            SEPPIA_TEST_EQ(cmd2.kind, models::ElasticCmdKind::commit_vmm);
            st.vmm_commit_failed = false;
            const models::ElasticCmd cmd3 = models::step_elastic(req, st);
            SEPPIA_TEST_CHECK(cmd3.kind == models::ElasticCmdKind::commit_vmm ||
                              cmd3.kind == models::ElasticCmdKind::done);
            SEPPIA_TEST_EQ(layers[0].max_slots, k_max_slots);
        }
    }

    {
        constexpr int k_threads = 12;
        std::barrier sync_start(k_threads);
        std::atomic<int> passed{0};
        std::mutex err_mu;
        std::exception_ptr first_err;
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t]() {
                try {
                    sync_start.arrive_and_wait();
                    for (int iter = 0; iter < 64; ++iter) {
                        const mem::ElasticFillHeadroom hr = mem::plan_elastic_fill_headroom({
                            .planned_graph_bytes = static_cast<std::size_t>(256 + (t * 16)) * k_mib,
                            .graph_pool_reserved_bytes = 128 * k_mib,
                            .use_cuda_graphs = (iter & 1) != 0,
                            .graphs_captured = (iter & 2) != 0,
                            .pending_second_graph_set_bytes = (iter & 4) ? 160 * k_mib : 0,
                            .reserved_vram_grow_bytes = (iter & 8) ? 32 * k_mib : 0,
                            .add_dual_cap_safety = (iter & 4) != 0,
                        });
                        SEPPIA_TEST_CHECK(hr.cap_bytes >= mem::k_min_safety_bytes);
                        const models::ElasticFillCeilings c = models::compute_elastic_fill_ceilings(
                            mem::k_min_safety_bytes, 24 * k_gib, 4 * k_gib, 20 * k_gib, hr);
                        SEPPIA_TEST_CHECK(c.floor_bytes >= mem::k_min_safety_bytes);
                        SEPPIA_TEST_CHECK(c.cap_bytes.has_value());

                        mem::PoolConfig pool{};
                        pool.max_slots = 4;
                        pool.max_spec_verify_rows = (iter & 1) ? 48 : 128;
                        pool.neural_slots = 4;
                        pool.suffix_slots = (iter & 2) ? 4 : 0;
                        const mem::SoloWideMode sw =
                            (iter & 2) ? mem::SoloWideMode::wide_suffix
                                       : ((iter & 1) ? mem::SoloWideMode::cascade_16
                                                     : mem::SoloWideMode::none);
                        const std::size_t gcount = mem::count_warm_graphs(
                            mem::default_warm_graph_profile(true), pool, true, {.solo_wide = sw});
                        SEPPIA_TEST_CHECK(gcount > 0);
                    }
                    passed.fetch_add(1, std::memory_order_relaxed);
                } catch (...) {
                    std::lock_guard lock(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (std::thread& w : workers) w.join();
        if (first_err) std::rethrow_exception(first_err);
        SEPPIA_TEST_EQ(passed.load(std::memory_order_relaxed), k_threads);
    }
}

void test_restore_target_zero_vs_unset_sentinel() {
    constexpr std::size_t k_gran = 2 * k_mib;
    constexpr std::size_t k_kv_stride = 256 * std::size_t{1024};
    constexpr int k_init_pages = 16;
    constexpr int k_max_slots = 64;

    const mem::CacheLayer zero_target{
        .layer = 0,
        .floor_slots = 0,
        .max_slots = k_max_slots,
        .weight = 1,
        .restore_target_slots = 0,
    };
    SEPPIA_TEST_EQ(zero_target.effective_restore_target(), 0);

    const mem::CacheLayer unset_target{
        .layer = 0,
        .floor_slots = 0,
        .max_slots = k_max_slots,
        .weight = 1,
    };
    SEPPIA_TEST_EQ(unset_target.restore_target_slots, -1);
    SEPPIA_TEST_EQ(unset_target.effective_restore_target(), k_max_slots);

    const mem::CacheLayer clamped_low{
        .layer = 0,
        .floor_slots = 4,
        .max_slots = k_max_slots,
        .weight = 1,
        .restore_target_slots = 0,
    };
    SEPPIA_TEST_EQ(clamped_low.effective_restore_target(), 4);

    const mem::CacheLayer clamped_high{
        .layer = 0,
        .floor_slots = 0,
        .max_slots = k_max_slots,
        .weight = 1,
        .restore_target_slots = k_max_slots * 2,
    };
    SEPPIA_TEST_EQ(clamped_high.effective_restore_target(), k_max_slots);

    moe::CacheSummary zero_summary{};
    zero_summary.live_slots = 0;
    zero_summary.max_slots = k_max_slots;
    zero_summary.partial = 0 < zero_target.effective_restore_target();
    zero_summary.spill_lent_bytes = 0;
    SEPPIA_TEST_CHECK(!zero_summary.is_degraded());

    const std::vector<std::size_t> kv_chunks(
        static_cast<std::size_t>(k_init_pages) * k_kv_stride / k_gran, k_gran);
    const std::array<models::KvPlaneSpec, 1> kv{models::KvPlaneSpec{
        .mapped_bytes = kv_chunks.size() * k_gran,
        .page_stride_bytes = k_kv_stride,
        .granularity_bytes = k_gran,
        .is_fallback = false,
        .chunks = kv_chunks,
        .reserved_bytes = 256 * k_mib,
    }};
    const std::array<moe::PlaneSpec, 1> moe{moe::PlaneSpec{
        .mapped_bytes = 0,
        .stride_bytes = k_gran,
        .granularity_bytes = k_gran,
        .max_slots = k_max_slots,
        .is_fallback = false,
        .chunks = {},
        .reserved_bytes = static_cast<std::size_t>(k_max_slots) * k_gran,
        .layer_index = 0,
    }};
    mem::Snapshot snap{};
    snap.limits.push_back({{mem::ResourceKind::device, 0},
                           {.free_bytes = 256 * k_mib, .floor_bytes = 64 * k_mib},
                           true,
                           false});
    const std::array<int, 1> live{0};

    {
        const std::array<mem::CacheLayer, 1> layers{zero_target};
        for (bool shrink : {true, false}) {
            const models::ElasticRequest req{
                .current_mapped_pages = k_init_pages,
                .init_mapped_pages = k_init_pages,
                .max_pages = 256,
                .target_pages = k_init_pages,
                .shrink = shrink,
                .device = 0,
                .budget = snap,
                .layers = layers,
                .live = live,
            };
            const models::ElasticStepPlan plan = models::plan_elastic_step(req, kv, moe);
            SEPPIA_TEST_CHECK(plan.is_noop);

            models::ElasticState st{};
            st.budget = snap;
            st.kv_planes = kv;
            st.moe_planes = moe;
            const models::ElasticCmd cmd = models::step_elastic(req, st);
            SEPPIA_TEST_EQ(cmd.kind, models::ElasticCmdKind::done);
            SEPPIA_TEST_CHECK(st.outcome.plan.is_noop);
        }
    }

    {
        const std::array<mem::CacheLayer, 1> layers{unset_target};
        const models::ElasticRequest req{
            .current_mapped_pages = k_init_pages,
            .init_mapped_pages = k_init_pages,
            .max_pages = 256,
            .target_pages = k_init_pages,
            .shrink = true,
            .device = 0,
            .budget = snap,
            .layers = layers,
            .live = live,
        };
        const models::ElasticStepPlan plan = models::plan_elastic_step(req, kv, moe);
        SEPPIA_TEST_CHECK(!plan.is_noop);
        SEPPIA_TEST_CHECK(plan.fit);
        SEPPIA_TEST_EQ(plan.counts[0], k_max_slots);
    }
}

}  // namespace

int main(int argc, char** argv) {
    return seppia::test::run("elastic_vmm_invariants", [&] {
        if (argc <= 1 || std::string_view(argv[1]) == "plan") {
            test_composed_plan_and_pool_conservation_all_families();
            test_moe_slot_conservation_policy_math();
            test_elastic_vmm_limits();
            test_retained_chunks();
            test_cache_prefix_fit();
            test_loan_order_and_limits();
            test_partial_cache_restoration();
            test_multi_plane_edges();
            test_elastic_vmm_host_15k_fuzz();
            test_kv_grow_admits_reserved_ctx_above_initial_floor();
            test_summarize_spill_stats_parity();
            test_before_remap_fires_strictly_before_vmm_mutation();
            test_shrink_zero_cold_converges_below_floor();
            test_grow_zero_cold_and_unborrowed_return_below_floor();
            test_m2_apply_elastic_step_matrix();
            test_m2_reclaim_vram_host_mt12_tsan();
            test_issue661a_plan_startup_elastic_fill_wddm_budget_cap();
            test_issue661c_reclaim_lend_moe_first_nested_restore_and_vision_guard();
            test_issue590_progressive_fill_backoff();
            test_issue597_and_592_elastic_headroom_and_ownership_shrink();
            test_startup_elastic_fill_budget_monotonicity_and_release_to_driver();
            test_kv_only_shrink_commit_failure_returns_fail_oom_unapplied();
            test_systemic_class_law3_startup_fill_and_direct_dispatch_floors();
            test_spill_vmm_startup_cap_grows_above_planner_vram_slots();
            test_dual_graph_retention_blocks_direct_when_second_set_exceeds_headroom();
            test_elastic_grow_releases_unborrowed_donated_chunks_and_rollback();
            test_fill_cache_backs_off_on_driver_overhead_bump();
            test_s3_elastic_headroom_unfrozen_convergence_and_mt12_tsan();
            test_restore_target_zero_vs_unset_sentinel();
        }
        if (argc <= 1 || std::string_view(argv[1]) == "vmm") {
            test_l1_flush_sync_and_moe_restore_invariants();
            test_restoration_once_per_admission();
            test_alternating_conversations_preserve_tier_reuse();
            test_single_conversation_growth_under_elastic_vmm();
            test_three_tier_vram_ram_disk_roundtrip();
            test_randomized_vmm_tier_state_machine_property_suite();
            test_vision_bg_park_and_shrink_protected_id();
            test_issue523_idle_vmm_reclaim_disabled();
            test_strict_vmm_mock_500step_fuzz();
            test_vmm_concurrent_stats_tsan();
            test_kv_memory_stats_reservoir_observability();
        }
    });
}
