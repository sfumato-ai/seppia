#include "core/math.h"
#include "engine/loop.h"
#include "engine/plan.h"
#include "models/common/elastic_vmm.h"
#include "models/common/footprint.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/memory_plan.h"
#include "seppia/model_config.h"
#include "seppia/vram.h"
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

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;
constexpr std::size_t k_kv_grow_headroom_bytes = std::size_t{256} << 20;

gpu::DeviceSnapshot make_dev(std::size_t total_gib, std::size_t free_mib) {
    gpu::DeviceSnapshot d{};
    d.device_id = 0;
    d.total_vram_bytes = total_gib * k_gib;
    d.cuda_free_bytes = free_mib * k_mib;
    d.is_blas_prewarmed = true;
    d.facts.cc_major = total_gib >= 32 ? 12 : 8;
    d.facts.cc_minor = total_gib >= 32 ? 0 : (total_gib == 24 ? 6 : 9);
    d.facts.sms = total_gib >= 96 ? 188 : (total_gib >= 32 ? 170 : 82);
    d.facts.vram_bytes = total_gib * k_gib;
    d.facts.has_fp8 = d.facts.cc_major > 8 || (d.facts.cc_major == 8 && d.facts.cc_minor >= 9);
    d.facts.has_l2_evict_first = true;
    d.facts.has_coop_launch = true;
    return d;
}

gpu::HostSnapshot make_host(std::size_t total_gib = 128, std::size_t avail_gib = 96) {
    gpu::HostSnapshot h{};
    h.mem.total_bytes = total_gib * k_gib;
    h.mem.available_bytes = avail_gib * k_gib;
    h.mem.commit_available_bytes = avail_gib * k_gib;
    h.pin_limit_bytes = default_host_pin_limit_bytes(h.mem.total_bytes, false);
    h.pin_headroom_bytes = k_gib;
    h.page_bytes = 4096;
    h.supports_avx2 = true;
    h.usable_physical_cores = 16;
    return h;
}

ModelConfig make_nemochonk_cfg() {
    ModelConfig c{};
    c.hidden = 4096;
    c.num_layers = 56;
    c.num_visits = 56;
    c.full_visits = 8;
    c.q_heads = 32;
    c.kv_heads = 4;
    c.head_dim = 128;
    c.inter_size = 1536;
    c.experts = 128;
    c.top_k = 6;
    c.vocab_size = 131072;
    return c;
}

ModelConfig make_deepseek_moe_cfg() {
    ModelConfig c{};
    c.hidden = 4096;
    c.num_layers = 32;
    c.num_visits = 32;
    c.full_visits = 32;
    c.q_heads = 32;
    c.kv_heads = 32;
    c.head_dim = 128;
    c.kv_lora_rank = 512;
    c.qk_rope_head_dim = 64;
    c.mla_page_tokens = 64;
    c.inter_size = 1536;
    c.experts = 64;
    c.top_k = 6;
    c.vocab_size = 129280;
    return c;
}

struct FamilyFixture {
    const char* name = "";
    ModelConfig cfg{};
    gpu::ModelFootprint fp{};
    std::size_t spec_verify_row_bytes = 0;
    std::size_t neural_slot_bytes = 0;
    int max_neural_spec_slots = 4;
    int max_suffix_spec_slots = 8;
    int max_spec_verify_rows = 64;
    int max_checkpoint_slots = 16;
};

FamilyFixture make_qwen4_fixture() {
    FamilyFixture f{};
    f.name = "Qwen4-35B-A3B";
    f.cfg = ModelConfig::qwen4_35b_a3b();
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true, 16);
    f.fp.static_dense_bytes = 2200 * k_mib;
    f.fp.embed_bytes = 560 * k_mib;
    f.fp.lm_head_bytes = 420 * k_mib;
    f.fp.drafter_bytes = 640 * k_mib;
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill_peak_bytes = 320 * k_mib;
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 224 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 224 * k_mib;
    for (int l = 0; l < 40; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 256,
            .top_k = 8,
            .expert_slab_bytes = 1750 * std::size_t{1024},
            .size_class_id = 0,
        });
    }
    f.spec_verify_row_bytes = 2 * k_mib;
    f.neural_slot_bytes = 160 * k_mib;
    return f;
}

FamilyFixture make_qwen35_fixture() {
    FamilyFixture f{};
    f.name = "Qwen3.5-35B-A3B";
    f.cfg = ModelConfig::qwen35_35b_a3b();
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 2100 * k_mib;
    f.fp.embed_bytes = 540 * k_mib;
    f.fp.lm_head_bytes = 420 * k_mib;
    f.fp.drafter_bytes = 480 * k_mib;
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill_peak_bytes = 288 * k_mib;
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 192 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 192 * k_mib;
    for (int l = 0; l < 40; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 256,
            .top_k = 8,
            .expert_slab_bytes = 1700 * std::size_t{1024},
            .size_class_id = 0,
        });
    }
    f.spec_verify_row_bytes = 2 * k_mib;
    f.neural_slot_bytes = 128 * k_mib;
    return f;
}

FamilyFixture make_nemochonk_fixture() {
    FamilyFixture f{};
    f.name = "NemoChonk-Nano-95B";
    f.cfg = make_nemochonk_cfg();
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 3600 * k_mib;
    f.fp.embed_bytes = 700 * k_mib;
    f.fp.lm_head_bytes = 600 * k_mib;
    f.fp.drafter_bytes = 512 * k_mib;
    f.fp.decode_scratch_bytes = 160 * k_mib;
    f.fp.prefill_peak_bytes = 384 * k_mib;
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 256 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 256 * k_mib;
    for (int l = 0; l < 28; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l * 2,
            .experts = 128,
            .top_k = 6,
            .expert_slab_bytes = 6 * k_mib,
            .size_class_id = 0,
        });
    }
    f.spec_verify_row_bytes = 3 * k_mib;
    f.neural_slot_bytes = 128 * k_mib;
    return f;
}

FamilyFixture make_inkling2_fixture() {
    FamilyFixture f{};
    f.name = "Inkling2-Mini";
    f.cfg = ModelConfig::inkling2_mini();
    models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::k8v4, true);
    f.fp.static_dense_bytes = 3200 * k_mib;
    f.fp.embed_bytes = 480 * k_mib;
    f.fp.lm_head_bytes = 480 * k_mib;
    f.fp.drafter_bytes = 320 * k_mib;
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill_peak_bytes = 256 * k_mib;
    f.fp.graph_overhead_bytes = 64 * k_mib;
    f.fp.bytes_per_slot_state = 128 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 64 * k_mib;
    f.spec_verify_row_bytes = 2 * k_mib;
    f.neural_slot_bytes = 96 * k_mib;
    return f;
}

FamilyFixture make_deepseek_fixture() {
    FamilyFixture f{};
    f.name = "DeepSeek-MoE";
    f.cfg = make_deepseek_moe_cfg();
    models::fill_mla_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
    f.fp.static_dense_bytes = 2600 * k_mib;
    f.fp.embed_bytes = 512 * k_mib;
    f.fp.lm_head_bytes = 512 * k_mib;
    f.fp.drafter_bytes = 384 * k_mib;
    f.fp.decode_scratch_bytes = 128 * k_mib;
    f.fp.prefill_peak_bytes = 320 * k_mib;
    f.fp.graph_overhead_bytes = 96 * k_mib;
    f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
    f.fp.bytes_per_slot_state = 96 * k_mib;
    f.fp.has_slot_checkpoints = true;
    f.fp.bytes_per_checkpoint = 96 * k_mib;
    for (int l = 0; l < 32; ++l) {
        f.fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = 64,
            .top_k = 6,
            .expert_slab_bytes = 6 * k_mib,
            .size_class_id = 0,
        });
    }
    f.spec_verify_row_bytes = 2 * k_mib;
    f.neural_slot_bytes = 96 * k_mib;
    return f;
}

std::size_t expected_vmm_rounding_bytes(const ModelConfig& cfg, kv::Format fmt,
                                        bool is_qwen4_extra) {
    if (cfg.is_mla()) {
        return static_cast<std::size_t>(cfg.effective_full_visits()) * 2u * (std::size_t{2} << 20);
    }
    const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
    const std::size_t planes_per_visit =
        2u + (sp.aux_block_bytes > 0 ? 1u : 0u) + (is_qwen4_extra ? 1u : 0u);
    return static_cast<std::size_t>(cfg.effective_full_visits()) * planes_per_visit *
           (std::size_t{2} << 20);
}

void verify_plan_and_pool_conservation(const FamilyFixture& fx, std::size_t vram_gib,
                                       kv::Format fmt, bool kv_grow, int max_batch,
                                       gpu::CtxLimit ctx_limit,
                                       std::optional<bool> embed_host,
                                       int& checked_count, int& failure_count) {
    const std::size_t free_mib = vram_gib * 1024 - 512;
    const gpu::DeviceSnapshot dev = make_dev(vram_gib, free_mib);
    const gpu::HostSnapshot host = make_host();
    gpu::PlanRequest req{};
    req.ctx = ctx_limit;
    req.max_batch_slots = max_batch;
    req.kv_format = fmt;
    req.is_kv_format_explicit = true;
    req.kv_grow = kv_grow;
    req.has_drafter = true;
    req.is_embed_host = embed_host;

    const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), host, fx.fp, req);
    if (!mp.is_feasible) return;

    const gpu::KvFormatFootprint& kvf = fx.fp.kv_by_format[static_cast<std::size_t>(mp.resolved_kv_format)];
    if (kvf.bytes_per_page == 0 || kvf.page_tokens <= 0) return;

    const std::size_t vram_floor = mp.cards[0].vram_floor_bytes;
    const std::size_t free_after_weights =
        vram::sat_add(mp.cards[0].estimated_free_vram_bytes, mp.cards[0].kv_initial_mapped_bytes);
    const std::size_t avail_vram = vram::sat_sub(free_after_weights, vram_floor);

    models::BatchSpec bspec{};
    bspec.max_slots = std::max(max_batch, 8);
    bspec.recommended_max_slots = std::min(bspec.max_slots, mp.recommended_max_slots);
    bspec.page_tokens = kvf.page_tokens;
    bspec.kv_page_bytes = kvf.bytes_per_page;
    bspec.max_kv_pages = mp.kv_reserved_pages;
    bspec.slot_state_bytes = fx.fp.bytes_per_slot_state;
    bspec.checkpoint_slots = fx.fp.has_slot_checkpoints ? fx.max_checkpoint_slots : 0;
    bspec.checkpoint_bytes = fx.fp.bytes_per_checkpoint;
    bspec.max_spec_verify_rows = fx.max_spec_verify_rows;
    bspec.spec_verify_row_bytes = fx.spec_verify_row_bytes;
    bspec.max_neural_spec_slots = fx.max_neural_spec_slots;
    bspec.max_suffix_spec_slots = fx.max_suffix_spec_slots;

    plan::PoolPlanInput pin{};
    pin.spec = bspec;
    pin.draft_caps.max_neural_slots = fx.max_neural_spec_slots;
    pin.draft_caps.max_suffix_slots = fx.max_suffix_spec_slots;
    pin.draft_caps.neural_slot_bytes = fx.neural_slot_bytes;
    pin.requested_max_batch_slots = max_batch;
    pin.target_ctx_tokens = mp.fitted_ctx_tokens;
    pin.free_vram_bytes = free_after_weights;
    pin.vram_reserve_bytes = vram_floor;
    pin.host_ram_available_bytes = host.mem.available_bytes;
    pin.kv_grow = kv_grow;
    pin.use_multi_slot_spec = true;
    pin.kv_initial_mapped_pages = mp.kv_initial_mapped_pages;
    pin.kv_elastic_reclaimable_bytes = mp.kv_elastic_reclaimable_bytes;
    pin.kv_grow_overhead_bytes =
        kv_grow ? gpu::kv_grow_overhead_bytes(mp.cards[0].kv_reserved_bytes,
                                              mp.cards[0].kv_initial_mapped_bytes,
                                              mp.kv_vmm_rounding_bytes)
                : std::size_t{0};

    const plan::PoolPlanResult pres = plan::pool(pin);
    ++checked_count;

    const std::size_t kv_initial_bytes =
        static_cast<std::size_t>(pres.pool.initial_kv_pages) * kvf.bytes_per_page;
    const std::size_t target_kv_bytes =
        static_cast<std::size_t>(pres.pool.reserved_kv_pages) * kvf.bytes_per_page;
    const std::size_t pool_overhead_bytes =
        vram::sat_add(
            vram::sat_add(
                pres.pool.max_slots > 1
                    ? static_cast<std::size_t>(pres.pool.max_slots - 1) * bspec.slot_state_bytes
                    : std::size_t{0},
                static_cast<std::size_t>(pres.pool.checkpoint_slots) * bspec.checkpoint_bytes),
            vram::sat_add(
                static_cast<std::size_t>(pres.pool.max_spec_verify_rows) *
                    bspec.spec_verify_row_bytes,
                pres.fitted_neural_slots > 1
                    ? static_cast<std::size_t>(pres.fitted_neural_slots - 1) *
                          pin.draft_caps.neural_slot_bytes
                    : std::size_t{0}));

    const bool is_qwen4 = std::string_view(fx.name) == "Qwen4-35B-A3B";
    const std::size_t vmm_round =
        kv_grow ? expected_vmm_rounding_bytes(fx.cfg, mp.resolved_kv_format, is_qwen4) : 0;
    const std::size_t kv_grow_oh =
        kv_grow ? gpu::kv_grow_overhead_bytes(target_kv_bytes, kv_initial_bytes, vmm_round) : 0;
    const std::size_t kv_unbacked_growth_reserve =
        (kv_grow && target_kv_bytes > kv_initial_bytes)
            ? vram::sat_sub(vram::sat_add(target_kv_bytes - kv_initial_bytes, kv_grow_oh),
                            mp.kv_elastic_reclaimable_bytes)
            : 0;

    const std::size_t total_committed_plus_reserve =
        vram::sat_add(vram::sat_add(kv_initial_bytes, pool_overhead_bytes),
                      kv_unbacked_growth_reserve);
    if (total_committed_plus_reserve > avail_vram) {
        if (failure_count < 12) {
            std::cerr << "[FAIL #435-conservation] " << fx.name << " " << vram_gib << "GiB fmt="
                      << kv::name_of(mp.resolved_kv_format) << " kv_grow=" << kv_grow
                      << " batch=" << max_batch << " fitted_ctx=" << mp.fitted_ctx_tokens
                      << " avail=" << (avail_vram / k_mib) << "MiB"
                      << " kv_init=" << (kv_initial_bytes / k_mib) << "MiB"
                      << " target_kv=" << (target_kv_bytes / k_mib) << "MiB"
                      << " pool_oh=" << (pool_overhead_bytes / k_mib) << "MiB"
                      << " reclaim=" << (mp.kv_elastic_reclaimable_bytes / k_mib) << "MiB"
                      << " grow_oh=" << (kv_grow_oh / k_mib) << "MiB"
                      << " unbacked=" << (kv_unbacked_growth_reserve / k_mib) << "MiB"
                      << " deficit=" << ((total_committed_plus_reserve - avail_vram) / k_mib)
                      << "MiB\n";
        }
        ++failure_count;
    }
}

void test_composed_plan_and_pool_conservation_5families_6tiers() {
    const std::array<FamilyFixture, 5> families = {
        make_qwen4_fixture(),   make_qwen35_fixture(), make_nemochonk_fixture(),
        make_inkling2_fixture(), make_deepseek_fixture(),
    };
    const std::array<std::size_t, 6> tiers_gib = {12, 16, 24, 32, 48, 96};
    const std::array<kv::Format, 4> fmts = {
        kv::Format::fp8, kv::Format::int8, kv::Format::seal4, kv::Format::seal2};
    const std::array<int, 4> batches = {1, 3, 4, 8};

    int checked = 0;
    int failures = 0;

    verify_plan_and_pool_conservation(families[0], 24, kv::Format::seal4, true, 4,
                                      gpu::CtxLimit{gpu::CtxMode::fixed, 327680}, true, checked,
                                      failures);

    for (const FamilyFixture& fx : families) {
        for (std::size_t vram_gib : tiers_gib) {
            for (kv::Format fmt : fmts) {
                for (bool kv_grow : {false, true}) {
                    for (int max_batch : batches) {
                        verify_plan_and_pool_conservation(
                            fx, vram_gib, fmt, kv_grow, max_batch,
                            gpu::CtxLimit{gpu::CtxMode::auto_fit, 512000}, std::nullopt, checked,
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

class StrictVmmMockRuntime final : public models::ModelRuntime {
  public:
    StrictVmmMockRuntime(int max_slots, int reserved_pages, int init_pages, int max_moe_slots,
                         bool simulate_legacy_reset_unmap)
        : init_pages_(init_pages),
          max_moe_slots_(max_moe_slots),
          live_moe_slots_(max_moe_slots),
          simulate_legacy_reset_unmap_(simulate_legacy_reset_unmap) {
        cfg_ = ModelConfig::qwen4_35b_a3b();
        cfg_.vocab_size = 1024;
        spec_.max_slots = max_slots;
        spec_.recommended_max_slots = max_slots;
        spec_.page_tokens = 16;
        spec_.kv_page_bytes = 64 * std::size_t{1024};
        spec_.max_kv_pages = reserved_pages;
        spec_.mapped_kv_pages = init_pages;
        spec_.checkpoint_slots = 4;
        spec_.branch_mode = models::BranchMode::checkpointed;
        spec_.max_spec_verify_rows = 0;
        slot_state_.resize(static_cast<std::size_t>(max_slots + 4));
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x43604350ULL; }
    std::string_view family_name() const noexcept override { return "strict_vmm_mock"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return spec_.max_kv_pages * spec_.page_tokens; }
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    models::BatchSpec batch_spec() const noexcept override {
        std::lock_guard lk(mu_);
        return spec_;
    }

    void init_batch_pool(const models::PoolConfig& cfg) override {
        std::lock_guard lk(mu_);
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        init_pages_ = cfg.initial_kv_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        slot_state_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), {});
    }

    int grow_kv_pages(int target_pages) override {
        std::lock_guard lk(mu_);
        if (oom_next_grow_above_pages_ > 0 && target_pages > oom_next_grow_above_pages_) {
            ++oom_rejections_;
            return spec_.mapped_kv_pages;
        }
        const int next = std::clamp(target_pages, spec_.mapped_kv_pages, spec_.max_kv_pages);
        if (next > spec_.mapped_kv_pages) {
            const int extra = next - init_pages_;
            const int drop = std::min(max_moe_slots_, extra / 2);
            live_moe_slots_ = std::max(0, max_moe_slots_ - drop);
            spec_.mapped_kv_pages = next;
        }
        return spec_.mapped_kv_pages;
    }

    int shrink_kv_pages(int target_pages) override {
        std::lock_guard lk(mu_);
        const int next = std::clamp(target_pages, init_pages_, spec_.mapped_kv_pages);
        spec_.mapped_kv_pages = next;
        const int extra = std::max(0, next - init_pages_);
        const int drop = std::min(max_moe_slots_, extra / 2);
        live_moe_slots_ = std::max(0, max_moe_slots_ - drop);
        return spec_.mapped_kv_pages;
    }

    void reset_state() override {
        std::lock_guard lk(mu_);
        for (auto& s : slot_state_) s = {};
        if (simulate_legacy_reset_unmap_) {
            spec_.mapped_kv_pages = init_pages_;
        }
    }

    void reset_slot(int32_t slot_id) override {
        std::lock_guard lk(mu_);
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)] = {};
        }
    }

    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids, "set_slot_pages");
        slot_state_[static_cast<std::size_t>(slot_id)].pages.assign(page_ids.begin(),
                                                                    page_ids.end());
    }

    void copy_slot(models::SlotRef dst, models::SlotRef src) override {
        std::lock_guard lk(mu_);
        const int di = dst.kind == models::SlotKind::active ? dst.id : spec_.max_slots + dst.id;
        const int si = src.kind == models::SlotKind::active ? src.id : spec_.max_slots + src.id;
        slot_state_[static_cast<std::size_t>(di)] = slot_state_[static_cast<std::size_t>(si)];
    }

    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override {
        std::lock_guard lk(mu_);
        check_pages_locked(dst_pages, "copy_kv_pages(dst)");
        check_pages_locked(src_pages, "copy_kv_pages(src)");
    }

    std::size_t pack_pages(std::span<const int32_t> page_ids, std::optional<models::SlotRef>,
                           void*, std::size_t, std::size_t, Stream) override {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids, "pack_pages");
        return page_ids.size() * 64;
    }

    void unpack_pages(std::span<const int32_t> page_ids, std::optional<models::SlotRef>,
                      const void*, std::size_t, std::size_t, Stream) override {
        std::lock_guard lk(mu_);
        check_pages_locked(page_ids, "unpack_pages");
    }

    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        std::lock_guard lk(mu_);
        check_pages_locked(req.page_ids, "prefill");
        auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
        st.pos = req.start_pos + static_cast<int>(req.tokens.size());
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
        return models::SlotSampleResult{(pos % 500) + 1, models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        std::lock_guard lk(mu_);
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 1);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 1);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            auto& st = slot_state_[static_cast<std::size_t>(si.slot_id)];
            check_pages_locked(st.pages, "step_batch");
            st.pos = si.seq_tokens + 1;
            sampled_out_[static_cast<std::size_t>(si.offset_rows)] = (st.pos % 500) + 1;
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
    void set_oom_above_pages(int limit) {
        std::lock_guard lk(mu_);
        oom_next_grow_above_pages_ = limit;
    }

  private:
    struct SlotState {
        int pos = 0;
        std::vector<int32_t> pages;
    };

    void check_pages_locked(std::span<const int32_t> page_ids, const char* op) {
        for (int32_t pid : page_ids) {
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
    edit::Plan edit_{};
    weights::Policy policy_{};
    std::array<int, 1> widths_{1};
    mutable std::mutex mu_;
    models::BatchSpec spec_{};
    int init_pages_ = 16;
    int max_moe_slots_ = 256;
    int live_moe_slots_ = 256;
    bool simulate_legacy_reset_unmap_ = false;
    int oom_next_grow_above_pages_ = 0;
    int oom_rejections_ = 0;
    int illegal_page_touches_ = 0;
    std::vector<SlotState> slot_state_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<models::SlotError> errors_out_;
    float dummy_logit_ = 0.0f;
};

void test_l1_flush_sync_and_moe_restore_invariants() {
    StrictVmmMockRuntime rt(/*max_slots=*/4, /*reserved_pages=*/512, /*init_pages=*/32,
                            /*max_moe_slots=*/256, /*simulate_legacy_reset_unmap=*/false);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    // 1. Large prompt forces VMM grow well beyond init_pages (32 -> ~128+ pages), degrading moe_cache
    std::vector<int32_t> big_prompt(2048);
    for (int i = 0; i < 2048; ++i) big_prompt[static_cast<std::size_t>(i)] = 10 + (i % 900);
    const GenerateStats g1 = loop.generate(Prompt{big_prompt, {}}, 4, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(g1.generated_tokens, 4);
    SEPPIA_TEST_CHECK(rt.mapped_pages() > 32);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());
    SEPPIA_TEST_CHECK(rt.live_moe_slots() < rt.max_moe_slots());

    // 2. /admin/cache/flush {"tier":"l1"} must shrink BOTH KvPool and runtime in lockstep & restore 100% moe_cache
    loop.clear_caches(tier::TierMask::l1_vram);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());
    SEPPIA_TEST_EQ(rt.mapped_pages(), 32);
    SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
    loop.kv_pool().verify_invariants();

    // 3. Follow-up large prompt after L1 flush must cleanly re-grow with ZERO illegal page touches
    const GenerateStats g2 = loop.generate(Prompt{big_prompt, {}}, 4, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(g2.generated_tokens, 4);
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());

    // 4. Short unrelated prompt (prefix miss) after huge prompt must shrink & restore 100% moe_cache
    std::vector<int32_t> short_prompt(64, 777);
    const GenerateStats g3 = loop.generate(Prompt{short_prompt, {}}, 2, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(g3.generated_tokens, 2);
    SEPPIA_TEST_EQ(rt.mapped_pages(), 32);
    SEPPIA_TEST_EQ(rt.live_moe_slots(), rt.max_moe_slots());
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, rt.mapped_pages());
    loop.kv_pool().verify_invariants();
}

void test_moe_slot_conservation_policy_math() {
    constexpr std::size_t k_gran = 2 * k_mib;

    // Uniform 40-layer x 2 planes (Qwen4 / Qwen3.5): 256 max slots, 0 fetch scratch
    {
        std::vector<model::MoePlaneSpec> planes;
        planes.reserve(80);
        for (int l = 0; l < 40; ++l) {
            for (std::size_t stride : {1200 * std::size_t{1024}, 600 * std::size_t{1024}}) {
                const std::size_t mapped =
                    math::align_up(static_cast<std::size_t>(256) * stride, k_gran);
                planes.push_back(model::MoePlaneSpec{
                    .mapped_bytes = mapped,
                    .stride_bytes = stride,
                    .granularity_bytes = k_gran,
                    .fetch_scratch_slots = 0,
                    .max_slots = 0,
                });
            }
        }
        const std::size_t deficit = 1800 * k_mib;
        const int shrunk_slots = model::plan_moe_shrink_slots(planes, 256, 32, deficit);
        SEPPIA_TEST_CHECK(shrunk_slots >= 32 && shrunk_slots < 256);
        const std::size_t released =
            model::moe_planes_shrink_release_bytes(planes, shrunk_slots);
        SEPPIA_TEST_CHECK(released >= deficit);

        for (auto& mp : planes) {
            mp.mapped_bytes =
                math::align_up(model::moe_plane_target_bytes(mp, shrunk_slots), mp.granularity_bytes);
        }
        const int restored = model::plan_moe_regrow_slots(planes, shrunk_slots, 256, released);
        SEPPIA_TEST_EQ(restored, 256);
    }

    // Heterogeneous 28-layer x 2 planes (NemoChonk): per-plane max_slots + fetch_scratch_slots
    {
        std::vector<model::MoePlaneSpec> planes;
        planes.reserve(56);
        for (int l = 0; l < 28; ++l) {
            const int layer_cap = (l < 14) ? 128 : 96;
            for (std::size_t stride : {4 * k_mib, 2 * k_mib}) {
                const std::size_t mapped =
                    math::align_up(static_cast<std::size_t>(8 + layer_cap) * stride, k_gran);
                planes.push_back(model::MoePlaneSpec{
                    .mapped_bytes = mapped,
                    .stride_bytes = stride,
                    .granularity_bytes = k_gran,
                    .fetch_scratch_slots = 8,
                    .max_slots = layer_cap,
                });
            }
        }
        const int shrunk_slots = model::plan_moe_shrink_slots(planes, 96, 8, 2000 * k_mib);
        SEPPIA_TEST_CHECK(shrunk_slots >= 8 && shrunk_slots < 96);
        const std::size_t released =
            model::moe_planes_shrink_release_bytes(planes, shrunk_slots);
        for (auto& mp : planes) {
            mp.mapped_bytes =
                math::align_up(model::moe_plane_target_bytes(mp, shrunk_slots), mp.granularity_bytes);
        }
        const int restored = model::plan_moe_regrow_slots(planes, shrunk_slots, 96, released);
        SEPPIA_TEST_EQ(restored, 96);
    }
}

class InMemTierStore final : public tier::Store {
  public:
    explicit InMemTierStore(std::size_t budget_bytes)
        : slab_(budget_bytes), buf_(budget_bytes, std::byte{0}) {}

    tier::Kind kind() const noexcept override { return tier::Kind::host_ram; }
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
    mutable std::mutex mu_;
    tier::Slab slab_;
    std::vector<std::byte> buf_;
};

void test_strict_vmm_mock_500step_fuzz() {
    StrictVmmMockRuntime rt(/*max_slots=*/4, /*reserved_pages=*/512, /*init_pages=*/32,
                            /*max_moe_slots=*/256, /*simulate_legacy_reset_unmap=*/false);
    InMemTierStore store(std::size_t{64} << 20);
    engine::LoopHostOps ops{};
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                         std::optional<models::SlotRef>, uint64_t protected_id,
                         uint64_t& out_id) -> bool {
        (void)rt.pack_pages(pids, std::nullopt, nullptr, 0, 0, nullptr);
        std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x5A});
        auto id = store.park_bytes(entry, blob, protected_id);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t store_id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>) -> bool {
        std::vector<std::byte> buf(pids.size() * 64u);
        if (!store.restore_bytes(store_id, buf)) return false;
        rt.unpack_pages(pids, std::nullopt, buf.data(), buf.size(), 0, nullptr);
        return true;
    };

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, &store, lcfg, std::move(ops));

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
                (void)loop.generate(Prompt{big, {}}, 2, Sampling{}, {}, {});
            } catch (const std::runtime_error&) {
            }
            rt.set_oom_above_pages(0);
        } else if (action == 2) {
            std::atomic<uint8_t> cancel_flag{0};
            std::vector<int32_t> med(1024, (step % 200) + 1);
            (void)loop.generate(
                Prompt{med, {}}, 8, Sampling{}, {},
                [&](std::span<const int32_t>) {
                    cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                      std::memory_order_release);
                    return false;
                },
                CancelToken{&cancel_flag});
        } else if (action == 3) {
            std::vector<std::thread> batch;
            for (int c = 0; c < 3; ++c) {
                batch.emplace_back([&, c, step] {
                    std::vector<int32_t> p(static_cast<std::size_t>(128 + c * 256),
                                           (step + c * 17) % 800 + 1);
                    (void)loop.generate(Prompt{p, {}}, 3, Sampling{}, {}, {});
                });
            }
            for (auto& th : batch) th.join();
        } else if (action <= 6) {
            std::vector<int32_t> small(64 + static_cast<std::size_t>(rng() % 128),
                                       static_cast<int32_t>(rng() % 700) + 1);
            (void)loop.generate(Prompt{small, {}}, 2, Sampling{}, {}, {});
        } else {
            std::vector<int32_t> big(1024 + static_cast<std::size_t>(rng() % 1024),
                                     static_cast<int32_t>(rng() % 700) + 1);
            (void)loop.generate(Prompt{big, {}}, 2, Sampling{}, {}, {});
        }

        SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
        const int pool_mapped = loop.kv_pool().stats().mapped_pages;
        const int rt_mapped = rt.mapped_pages();
        SEPPIA_TEST_CHECK(pool_mapped <= rt_mapped);
        if (action == 0) SEPPIA_TEST_EQ(pool_mapped, rt_mapped);
        loop.kv_pool().verify_invariants();
    }

    // Drain idle reclaim: send one short unrelated prompt to prove 100% moe_cache restoration
    std::vector<int32_t> tail(64, 999);
    (void)loop.generate(Prompt{tail, {}}, 2, Sampling{}, {}, {});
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
                            /*max_moe_slots=*/256, /*simulate_legacy_reset_unmap=*/false);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    constexpr int k_readers = 8;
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
                (void)loop.generate(Prompt{p, {}}, 2, Sampling{}, {}, {});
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

void test_issue445_kv_grow_admits_reserved_ctx_above_initial_floor() {
    constexpr int k_floor_pages = 128;
    constexpr int k_reserved_pages = 32000;
    constexpr int k_page_tokens = 16;

    for (int cap_ctx : {0, 131072, 262144, 512000, 1048576}) {
        models::PoolConfig pcfg{};
        pcfg.max_slots = 1;
        pcfg.reserved_kv_pages = k_reserved_pages;
        pcfg.initial_kv_pages = k_floor_pages;
        const models::ElasticCtxBounds b =
            models::resolve_elastic_ctx_bounds(pcfg, k_page_tokens, cap_ctx);
        const int expected_res =
            cap_ctx > 0 ? std::min(cap_ctx, k_reserved_pages * k_page_tokens)
                        : (k_reserved_pages * k_page_tokens);
        SEPPIA_TEST_EQ(b.initial_kv_pages, k_floor_pages);
        SEPPIA_TEST_EQ(b.initial_mapped_ctx_tokens, k_floor_pages * k_page_tokens);
        SEPPIA_TEST_EQ(b.reserved_ctx_tokens, expected_res);
        SEPPIA_TEST_CHECK(b.reserved_ctx_tokens > b.initial_mapped_ctx_tokens);
        SEPPIA_TEST_EQ(b.reserved_kv_pages, expected_res / k_page_tokens);
    }

    const std::array<FamilyFixture, 5> families = {
        make_qwen4_fixture(),   make_qwen35_fixture(),    make_nemochonk_fixture(),
        make_inkling2_fixture(), make_deepseek_fixture(),
    };
    const gpu::HostSnapshot host = make_host();
    const gpu::DeviceSnapshot dev = make_dev(24, 24 * 1024 - 512);

    for (const FamilyFixture& fx : families) {
        kv::Format fmt = kv::Format::int8;
        for (std::size_t fi = 0; fi < kv::k_format_count; ++fi) {
            if (fx.fp.kv_by_format[fi].bytes_per_page > 0) {
                fmt = static_cast<kv::Format>(fi);
                break;
            }
        }
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 131072};
        req.kv_format = fmt;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.max_decode_m = 1;
        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), host, fx.fp, req);
        if (!mp.is_feasible) continue;

        const gpu::KvFormatFootprint& kvf =
            fx.fp.kv_by_format[static_cast<std::size_t>(mp.resolved_kv_format)];
        const std::size_t free_after =
            vram::sat_add(mp.cards[0].estimated_free_vram_bytes,
                          mp.cards[0].kv_initial_mapped_bytes);
        models::BatchSpec bspec{};
        bspec.max_slots = 4;
        bspec.recommended_max_slots = std::min(4, mp.recommended_max_slots);
        bspec.page_tokens = kvf.page_tokens;
        bspec.kv_page_bytes = kvf.bytes_per_page;
        bspec.max_kv_pages = mp.kv_reserved_pages;
        bspec.slot_state_bytes = fx.fp.bytes_per_slot_state;
        bspec.checkpoint_slots = fx.fp.has_slot_checkpoints ? fx.max_checkpoint_slots : 0;
        bspec.checkpoint_bytes = fx.fp.bytes_per_checkpoint;
        bspec.max_spec_verify_rows = fx.max_spec_verify_rows;
        bspec.spec_verify_row_bytes = fx.spec_verify_row_bytes;

        plan::PoolPlanInput pin{};
        pin.spec = bspec;
        pin.requested_max_batch_slots = 1;
        pin.target_ctx_tokens = mp.fitted_ctx_tokens;
        pin.free_vram_bytes = free_after;
        pin.vram_reserve_bytes = mp.cards[0].vram_floor_bytes;
        pin.host_ram_available_bytes = host.mem.available_bytes;
        pin.kv_grow = true;
        pin.kv_initial_mapped_pages = mp.kv_initial_mapped_pages;
        pin.kv_elastic_reclaimable_bytes = mp.kv_elastic_reclaimable_bytes;
        pin.kv_grow_overhead_bytes = gpu::kv_grow_overhead_bytes(
            mp.cards[0].kv_reserved_bytes, mp.cards[0].kv_initial_mapped_bytes,
            mp.kv_vmm_rounding_bytes);
        const plan::PoolPlanResult pres = plan::pool(pin);
        const models::ElasticCtxBounds b = models::resolve_elastic_ctx_bounds(
            pres.pool, bspec.page_tokens, mp.fitted_ctx_tokens);
        SEPPIA_TEST_CHECK(b.initial_mapped_ctx_tokens <= 2048);
        SEPPIA_TEST_CHECK(b.reserved_ctx_tokens >= 65536);

        for (int prompt_len : {4194, 65536}) {
            std::vector<int32_t> toks(static_cast<std::size_t>(prompt_len), 42);
            plan::validate(Prompt{toks, {}}, 32, Sampling{}, b.reserved_ctx_tokens, 2048, false, {},
                           false);
        }
    }

    StrictVmmMockRuntime rt(/*max_slots=*/2, /*reserved_pages=*/k_reserved_pages,
                            /*init_pages=*/k_floor_pages, /*max_moe_slots=*/0,
                            /*simulate_legacy_reset_unmap=*/false);
    SEPPIA_TEST_EQ(rt.max_ctx_tokens(), k_reserved_pages * k_page_tokens);
    SEPPIA_TEST_EQ(rt.mapped_pages(), k_floor_pages);

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 2048;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    std::vector<int32_t> p4194(4194, 7);
    const GenerateStats g1 = loop.generate(Prompt{p4194, {}}, 4, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(g1.generated_tokens, 4);
    SEPPIA_TEST_CHECK(rt.mapped_pages() >= (4194 + 4 + 15) / 16);
    SEPPIA_TEST_EQ(rt.max_ctx_tokens(), k_reserved_pages * k_page_tokens);
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);

    loop.clear_caches(tier::TierMask::l1_vram);
    SEPPIA_TEST_EQ(rt.mapped_pages(), k_floor_pages);
    SEPPIA_TEST_EQ(rt.max_ctx_tokens(), k_reserved_pages * k_page_tokens);

    std::vector<int32_t> p8192(8192, 9);
    const GenerateStats g2 = loop.generate(Prompt{p8192, {}}, 4, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(g2.generated_tokens, 4);
    SEPPIA_TEST_EQ(rt.illegal_page_touches(), 0);
}

}  // namespace

int main(int argc, char** argv) {
    return seppia::test::run("elastic_vmm_invariants", [&] {
        if (argc <= 1 || std::string_view(argv[1]) == "plan") {
            test_composed_plan_and_pool_conservation_5families_6tiers();
            test_moe_slot_conservation_policy_math();
            test_issue445_kv_grow_admits_reserved_ctx_above_initial_floor();
        }
        if (argc <= 1 || std::string_view(argv[1]) == "vmm") {
            test_l1_flush_sync_and_moe_restore_invariants();
            test_strict_vmm_mock_500step_fuzz();
            test_vmm_concurrent_stats_tsan();
        }
    });
}
