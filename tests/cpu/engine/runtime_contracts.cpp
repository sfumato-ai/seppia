#include "cli/banner.h"
#include "cli/plan_core.h"
#include "engine/fake.h"
#include "engine/loop.h"
#include "engine/options.h"
#include "engine/plan.h"
#include "models/common/batch.h"
#include "models/common/elastic_vmm.h"
#include "models/common/footprint.h"
#include "models/common/model.h"
#include "qwen4_chat_fixture.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/memory_plan.h"
#include "seppia/model_config.h"
#include "seppia/vram.h"
#include "serve/chat.h"
#include "serve/history.h"
#include "serve/metrics.h"
#include "serve/openai.h"
#include "serve/router.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;

struct PresetEnv {
    const char* name;
    gpu::Preset preset;
    gpu::Facts facts;
    std::size_t free_mib;
    bool vmm_supported;
};

gpu::Facts make_facts(const char* name, int maj, int min, std::size_t vram_gib, bool fp8) {
    gpu::Facts f{};
    std::size_t n = 0;
    while (name[n] != '\0' && n + 1 < f.name.size()) {
        f.name[n] = name[n];
        ++n;
    }
    f.cc_major = maj;
    f.cc_minor = min;
    f.sms = vram_gib >= 96 ? 188 : (vram_gib >= 32 ? 170 : 82);
    f.vram_bytes = vram_gib * k_gib;
    f.mem_bw_gbps = vram_gib >= 96 ? 1792 : (vram_gib >= 32 ? 1792 : 1008);
    f.has_fp8 = fp8;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_clusters = maj >= 9;
    f.has_pdl = maj >= 9;
    f.has_block_scaled_mma = maj >= 12;
    return f;
}

gpu::HostSnapshot make_host() {
    gpu::HostSnapshot h{};
    h.mem.total_bytes = 128 * k_gib;
    h.mem.available_bytes = 96 * k_gib;
    h.mem.commit_available_bytes = 96 * k_gib;
    h.pin_limit_bytes = default_host_pin_limit_bytes(h.mem.total_bytes, false);
    h.pin_headroom_bytes = k_gib;
    h.page_bytes = 4096;
    h.supports_avx2 = true;
    h.usable_physical_cores = 16;
    return h;
}

struct FamilyCase {
    const char* name;
    models::ArchFamily family;
    ModelConfig cfg;
    gpu::ModelFootprint fp;
};

std::vector<FamilyCase> make_six_families() {
    std::vector<FamilyCase> out;

    {
        FamilyCase f{};
        f.name = "Qwen4-35B-A3B";
        f.family = models::ArchFamily::qwen4;
        f.cfg.hidden = 2048;
        f.cfg.num_layers = 40;
        f.cfg.num_visits = 40;
        f.cfg.full_visits = 10;
        f.cfg.q_heads = 16;
        f.cfg.kv_heads = 2;
        f.cfg.head_dim = 256;
        f.cfg.inter_size = 512;
        f.cfg.experts = 256;
        f.cfg.top_k = 8;
        f.cfg.vocab_size = 248320;
        f.cfg.max_position_embeddings = 262144;
        f.cfg.has_mtp = true;
        models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
        f.fp.static_dense_bytes = 2400 * k_mib;
        f.fp.embed_bytes = 960 * k_mib;
        f.fp.lm_head_bytes = 960 * k_mib;
        f.fp.drafter.storage = gpu::WorkingSet{320 * k_mib};
        f.fp.decode_scratch_bytes = 128 * k_mib;
        f.fp.prefill = gpu::WorkingSet{256 * k_mib};
        f.fp.graph_overhead_bytes = 96 * k_mib;
        f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
        f.fp.bytes_per_slot_state = 64 * k_mib;
        f.fp.has_slot_checkpoints = true;
        f.fp.bytes_per_checkpoint = 64 * k_mib;
        for (int l = 0; l < 40; ++l) {
            f.fp.moe_layers.push_back(
                {.layer = l, .experts = 256, .top_k = 8, .expert_slab_bytes = 1650 * std::size_t{1024}});
        }
        out.push_back(std::move(f));
    }

    {
        FamilyCase f{};
        f.name = "Qwen35-35B-A3B";
        f.family = models::ArchFamily::qwen35;
        f.cfg.hidden = 2048;
        f.cfg.num_layers = 40;
        f.cfg.num_visits = 40;
        f.cfg.full_visits = 10;
        f.cfg.q_heads = 16;
        f.cfg.kv_heads = 2;
        f.cfg.head_dim = 256;
        f.cfg.inter_size = 512;
        f.cfg.experts = 256;
        f.cfg.top_k = 8;
        f.cfg.vocab_size = 248320;
        f.cfg.max_position_embeddings = 262144;
        models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::int8, true);
        f.fp.static_dense_bytes = 2400 * k_mib;
        f.fp.embed_bytes = 960 * k_mib;
        f.fp.lm_head_bytes = 960 * k_mib;
        f.fp.decode_scratch_bytes = 128 * k_mib;
        f.fp.prefill = gpu::WorkingSet{256 * k_mib};
        f.fp.graph_overhead_bytes = 96 * k_mib;
        f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
        f.fp.bytes_per_slot_state = 64 * k_mib;
        f.fp.has_slot_checkpoints = true;
        f.fp.bytes_per_checkpoint = 64 * k_mib;
        for (int l = 0; l < 40; ++l) {
            f.fp.moe_layers.push_back(
                {.layer = l, .experts = 256, .top_k = 8, .expert_slab_bytes = 1650 * std::size_t{1024}});
        }
        out.push_back(std::move(f));
    }

    {
        FamilyCase f{};
        f.name = "NemoChonk-95B";
        f.family = models::ArchFamily::nemochonk;
        f.cfg.hidden = 4096;
        f.cfg.num_layers = 56;
        f.cfg.num_visits = 56;
        f.cfg.full_visits = 8;
        f.cfg.q_heads = 32;
        f.cfg.kv_heads = 4;
        f.cfg.head_dim = 128;
        f.cfg.inter_size = 1536;
        f.cfg.experts = 128;
        f.cfg.top_k = 6;
        f.cfg.vocab_size = 131072;
        f.cfg.max_position_embeddings = 262144;
        models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
        f.fp.static_dense_bytes = 3200 * k_mib;
        f.fp.embed_bytes = 1024 * k_mib;
        f.fp.lm_head_bytes = 1024 * k_mib;
        f.fp.decode_scratch_bytes = 160 * k_mib;
        f.fp.prefill = gpu::WorkingSet{320 * k_mib};
        f.fp.graph_overhead_bytes = 96 * k_mib;
        f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
        f.fp.bytes_per_slot_state = 96 * k_mib;
        f.fp.has_slot_checkpoints = true;
        f.fp.bytes_per_checkpoint = 96 * k_mib;
        for (int l = 0; l < 56; ++l) {
            f.fp.moe_layers.push_back(
                {.layer = l, .experts = 128, .top_k = 6, .expert_slab_bytes = 6 * k_mib});
        }
        out.push_back(std::move(f));
    }

    {
        FamilyCase f{};
        f.name = "Inkling2-Mini";
        f.family = models::ArchFamily::inkling2;
        f.cfg = ModelConfig::inkling2_mini();
        f.cfg.max_position_embeddings = 512000;
        models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::k8v4, true);
        f.fp.static_dense_bytes = 15000 * k_mib;
        f.fp.embed_bytes = 880 * k_mib;
        f.fp.lm_head_bytes = 880 * k_mib;
        f.fp.drafter.storage = gpu::WorkingSet{320 * k_mib};
        f.fp.decode_scratch_bytes = 128 * k_mib;
        f.fp.prefill = gpu::WorkingSet{256 * k_mib};
        f.fp.graph_overhead_bytes = 64 * k_mib;
        f.fp.bytes_per_slot_state = 128 * k_mib;
        f.fp.has_slot_checkpoints = true;
        f.fp.bytes_per_checkpoint = 64 * k_mib;
        out.push_back(std::move(f));
    }

    {
        FamilyCase f{};
        f.name = "DeepSeek-V4";
        f.family = models::ArchFamily::deepseek;
        f.cfg.hidden = 4096;
        f.cfg.num_layers = 32;
        f.cfg.num_visits = 32;
        f.cfg.full_visits = 32;
        f.cfg.q_heads = 32;
        f.cfg.kv_heads = 32;
        f.cfg.head_dim = 128;
        f.cfg.kv_lora_rank = 512;
        f.cfg.qk_rope_head_dim = 64;
        f.cfg.mla_page_tokens = 16;
        f.cfg.experts = 64;
        f.cfg.top_k = 6;
        f.cfg.vocab_size = 129280;
        f.cfg.max_position_embeddings = 131072;
        models::fill_mla_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
        f.fp.supports_kv_grow = false;
        f.fp.static_dense_bytes = 2600 * k_mib;
        f.fp.embed_bytes = 512 * k_mib;
        f.fp.lm_head_bytes = 512 * k_mib;
        f.fp.decode_scratch_bytes = 128 * k_mib;
        f.fp.prefill = gpu::WorkingSet{320 * k_mib};
        f.fp.graph_overhead_bytes = 96 * k_mib;
        f.fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
        f.fp.bytes_per_slot_state = 96 * k_mib;
        f.fp.has_slot_checkpoints = true;
        f.fp.bytes_per_checkpoint = 96 * k_mib;
        for (int l = 0; l < 32; ++l) {
            f.fp.moe_layers.push_back(
                {.layer = l, .experts = 64, .top_k = 6, .expert_slab_bytes = 5 * k_mib});
        }
        out.push_back(std::move(f));
    }

    {
        FamilyCase f{};
        f.name = "Qwen4-Dense-27B";
        f.family = models::ArchFamily::qwen4;
        f.cfg.hidden = 5120;
        f.cfg.num_layers = 64;
        f.cfg.num_visits = 64;
        f.cfg.full_visits = 16;
        f.cfg.q_heads = 32;
        f.cfg.kv_heads = 4;
        f.cfg.head_dim = 128;
        f.cfg.inter_size = 17408;
        f.cfg.vocab_size = 152064;
        f.cfg.max_position_embeddings = 131072;
        models::fill_gqa_kv_footprints(f.cfg, f.fp, kv::Format::fp8, true);
        f.fp.static_dense_bytes = 25000 * k_mib;
        f.fp.embed_bytes = 1500 * k_mib;
        f.fp.lm_head_bytes = 1500 * k_mib;
        f.fp.decode_scratch_bytes = 160 * k_mib;
        f.fp.prefill = gpu::WorkingSet{320 * k_mib};
        f.fp.graph_overhead_bytes = 96 * k_mib;
        f.fp.bytes_per_slot_state = 64 * k_mib;
        f.fp.has_slot_checkpoints = true;
        f.fp.bytes_per_checkpoint = 64 * k_mib;
        out.push_back(std::move(f));
    }

    return out;
}

class ContractMockRuntime final : public models::ModelRuntime {
  public:
    ContractMockRuntime(int max_slots, int reserved_pages, int init_pages, int chunk_ceiling)
        : chunk_ceiling_(chunk_ceiling) {
        spec_.branch_mode = models::BranchMode::checkpointed;
        spec_.page_tokens = 16;
        spec_.min_prefix_align_tokens = 16;
        spec_.max_slots = max_slots;
        spec_.recommended_max_slots = max_slots;
        spec_.max_kv_pages = reserved_pages;
        spec_.mapped_kv_pages = init_pages;
        spec_.checkpoint_slots = 2;
        spec_.kv_page_bytes = 160 * std::size_t{1024};
        spec_.slot_state_bytes = 64 * k_mib;
        spec_.checkpoint_bytes = 64 * k_mib;
        init_pages_ = init_pages;
        max_ctx_ = reserved_pages * 16;
        cfg_.vocab_size = 1024;
        cfg_.hidden = 256;
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x445ULL; }
    std::string_view family_name() const noexcept override { return "contract_mock"; }
    std::string_view default_model_id() const noexcept override { return "contract-mock"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return true; }
    image::GridSpec vision_grid() const noexcept override { return vision_grid_; }
    bool supports_sliced_vision() const noexcept override { return supports_sliced_vision_; }
    void set_vision_config(image::GridSpec grid, bool sliced) noexcept {
        vision_grid_ = grid;
        supports_sliced_vision_ = sliced;
    }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return {}; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    std::size_t finalize_reserve_bytes() const noexcept override { return 0; }
    models::BatchSpec batch_spec() const noexcept override {
        std::lock_guard lk(mu_);
        return spec_;
    }
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override {
        std::lock_guard lk(mu_);
        ++warm_calls_;
        last_warm_slots_.assign(slot_buckets.begin(), slot_buckets.end());
        last_warm_verify_.assign(verify_row_buckets.begin(), verify_row_buckets.end());
        last_warm_floor_ = vram_floor_bytes;
    }
    void clear_caches() override {
        std::lock_guard lk(mu_);
        ++clear_cache_calls_;
    }
    models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }
    int warm_calls() const {
        std::lock_guard lk(mu_);
        return warm_calls_;
    }
    int clear_cache_calls() const {
        std::lock_guard lk(mu_);
        return clear_cache_calls_;
    }
    std::vector<int> last_warm_slots() const {
        std::lock_guard lk(mu_);
        return last_warm_slots_;
    }
    std::vector<int> last_warm_verify() const {
        std::lock_guard lk(mu_);
        return last_warm_verify_;
    }
    std::size_t last_warm_floor() const {
        std::lock_guard lk(mu_);
        return last_warm_floor_;
    }

    void init_batch_pool(const models::PoolConfig& cfg) override {
        std::lock_guard lk(mu_);
        last_pool_cfg_ = cfg;
        const models::ElasticCtxBounds b = models::resolve_elastic_ctx_bounds(cfg, 16);
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = b.reserved_kv_pages;
        spec_.mapped_kv_pages = b.initial_kv_pages;
        init_pages_ = b.initial_kv_pages;
        max_ctx_ = b.reserved_ctx_tokens;
    }

    int grow_kv_pages(int target_pages) override {
        std::lock_guard lk(mu_);
        const int clamped = std::clamp(target_pages, spec_.mapped_kv_pages, spec_.max_kv_pages);
        if (clamped > spec_.mapped_kv_pages) ++grow_calls_;
        spec_.mapped_kv_pages = clamped;
        return spec_.mapped_kv_pages;
    }

    int shrink_kv_pages(int target_pages) override {
        std::lock_guard lk(mu_);
        const int clamped = std::clamp(target_pages, init_pages_, spec_.mapped_kv_pages);
        spec_.mapped_kv_pages = clamped;
        return spec_.mapped_kv_pages;
    }

    int effective_prefill_chunk_tokens() const noexcept override {
        return chunk_ceiling_.load(std::memory_order_acquire);
    }

    void set_chunk_ceiling(int cap) noexcept {
        chunk_ceiling_.store(cap, std::memory_order_release);
    }

    models::PoolConfig last_pool_cfg() const {
        std::lock_guard lk(mu_);
        return last_pool_cfg_;
    }

    int max_seen_chunk() const noexcept { return max_seen_chunk_.load(std::memory_order_acquire); }
    int grow_calls() const {
        std::lock_guard lk(mu_);
        return grow_calls_;
    }
    int max_concurrent_slots() const noexcept {
        return max_concurrent_slots_.load(std::memory_order_acquire);
    }

    void reset_state() override {}
    void reset_slot(int32_t) override {}
    void set_slot_pages(int32_t, std::span<const int32_t>) override {}
    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}
    void copy_slot(models::SlotRef, models::SlotRef) override {}
    void copy_kv_pages(std::span<const int32_t>, std::span<const int32_t>) override {}
    models::SlotSampleResult sample_slot_logits(int32_t, const models::SlotSampling&,
                                                const uint32_t*, int) override {
        return models::SlotSampleResult{7, models::SlotError::none, std::nullopt};
    }

    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        const int n = static_cast<int>(req.tokens.size());
        int prev = max_seen_chunk_.load(std::memory_order_acquire);
        while (n > prev && !max_seen_chunk_.compare_exchange_weak(prev, n)) {
        }
        if (!req.images.empty()) {
            image_prefill_chunks_.fetch_add(1, std::memory_order_relaxed);
        }
        return models::PrefillResult{req.wants_logits ? &dummy_logit_ : nullptr, n, false};
    }

    int image_prefill_chunks() const noexcept {
        return image_prefill_chunks_.load(std::memory_order_acquire);
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        int prev = max_concurrent_slots_.load(std::memory_order_acquire);
        while (req.active_slots > prev &&
               !max_concurrent_slots_.compare_exchange_weak(prev, req.active_slots)) {
        }
        sampled_.assign(static_cast<std::size_t>(req.total_rows), 7);
        accepted_.assign(static_cast<std::size_t>(req.active_slots), 1);
        errors_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        return models::BatchResult{sampled_, accepted_, errors_};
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

  private:
    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    mutable std::mutex mu_;
    models::BatchSpec spec_{};
    models::PoolConfig last_pool_cfg_{};
    int init_pages_ = 128;
    int max_ctx_ = 0;
    int grow_calls_ = 0;
    int warm_calls_ = 0;
    int clear_cache_calls_ = 0;
    std::vector<int> last_warm_slots_;
    std::vector<int> last_warm_verify_;
    std::size_t last_warm_floor_ = 0;
    std::atomic<int> chunk_ceiling_{2048};
    std::atomic<int> max_seen_chunk_{0};
    std::atomic<int> image_prefill_chunks_{0};
    std::atomic<int> max_concurrent_slots_{0};
    image::GridSpec vision_grid_{.tile_px = 32};
    bool supports_sliced_vision_ = false;
    float dummy_logit_ = 0.0f;
    std::vector<int32_t> sampled_;
    std::vector<int> accepted_;
    std::vector<models::SlotError> errors_;
};

void test_six_families_five_presets_zero_flag_chain() {
    const std::array<PresetEnv, 5> envs = {{
        {"RTX3090_24G", gpu::Preset::rtx_3090, make_facts("RTX 3090", 8, 6, 24, false), 23500, true},
        {"RTX4090_24G", gpu::Preset::rtx_4090, make_facts("RTX 4090", 8, 9, 24, true), 23500, true},
        {"RTX5090_32G", gpu::Preset::rtx_5090, make_facts("RTX 5090", 12, 0, 32, true), 31200, true},
        {"PRO6000_96G", gpu::Preset::auto_pick, make_facts("RTX PRO 6000", 12, 0, 96, true), 94000, true},
        {"NonVMM_24G", gpu::Preset::rtx_4090, make_facts("RTX 4090 NonVMM", 8, 9, 24, true), 23500, false},
    }};
    const std::vector<FamilyCase> families = make_six_families();
    const gpu::HostSnapshot host = make_host();

    for (const PresetEnv& env : envs) {
        for (const FamilyCase& fx : families) {
            Options opt{};
            opt.preset = env.preset;
            opt.kv_grow = true;
            const ResolvedOptions resolved = resolve_options(opt, env.facts, fx.cfg);
            SEPPIA_TEST_CHECK(resolved.profile.ctx.mode == gpu::CtxMode::auto_fit);

            models::DetectedModel det{};
            det.family = fx.family;
            det.config = fx.cfg;
            const models::FootprintProbeInput pin_probe =
                build_footprint_probe_input(resolved, det, true);
            const bool eff_drafter = has_attachable_drafter(resolved, det, pin_probe, fx.fp);
            const bool expect_drafter = fx.cfg.has_mtp || fx.fp.drafter.storage.minimum_bytes > 0;
            SEPPIA_TEST_EQ(eff_drafter, expect_drafter);

            gpu::PlanRequest req = build_plan_request(resolved, eff_drafter);
            SEPPIA_TEST_EQ(req.max_decode_m, eff_drafter ? 8 : 1);
            if (req.kv_grow && !env.vmm_supported) req.kv_grow = false;

            gpu::DeviceSnapshot dev{};
            dev.device_id = 0;
            dev.facts = env.facts;
            dev.total_vram_bytes = env.facts.vram_bytes;
            dev.cuda_free_bytes = env.free_mib * k_mib;
            dev.is_blas_prewarmed = true;

            const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), host, fx.fp, req);
            if (!mp.is_feasible) {
                if (std::string_view(fx.name) == "Qwen4-Dense-27B" &&
                    env.facts.vram_bytes < 30 * k_gib) {
                    continue;
                }
                SEPPIA_TEST_CHECK(mp.is_feasible);
            }

            if (fx.cfg.max_position_embeddings > 0) {
                SEPPIA_TEST_CHECK(mp.fitted_ctx_tokens <= fx.cfg.max_position_embeddings);
            }

            const bool expect_grow = req.kv_grow && fx.fp.supports_kv_grow;
            if (!expect_grow) {
                SEPPIA_TEST_EQ(mp.kv_initial_mapped_pages, mp.kv_reserved_pages);
                SEPPIA_TEST_EQ(mp.kv_elastic_reclaimable_bytes, std::size_t{0});
            }

            const gpu::KvFormatFootprint& kvf =
                fx.fp.kv_by_format[static_cast<std::size_t>(mp.resolved_kv_format)];
            models::BatchSpec bspec{};
            bspec.max_slots = 8;
            bspec.recommended_max_slots = std::min(8, mp.recommended_max_slots);
            bspec.page_tokens = kvf.page_tokens;
            bspec.kv_page_bytes = kvf.bytes_per_page;
            bspec.max_kv_pages = mp.kv_reserved_pages;
            bspec.slot_state_bytes = fx.fp.bytes_per_slot_state;
            bspec.checkpoint_slots = fx.fp.has_slot_checkpoints ? 2 : 0;
            bspec.checkpoint_bytes = fx.fp.bytes_per_checkpoint;

            plan::PoolPlanInput ppin{};
            ppin.spec = bspec;
            ppin.requested_max_batch_slots = 4;
            ppin.target_ctx_tokens = mp.fitted_ctx_tokens;
            ppin.free_vram_bytes = vram::sat_add(mp.cards[0].estimated_free_vram_bytes,
                                                 mp.cards[0].kv_initial_mapped_bytes);
            ppin.vram_reserve_bytes = mp.cards[0].vram_floor_bytes;
            ppin.host_ram_available_bytes = host.mem.available_bytes;
            ppin.kv_grow = expect_grow;
            ppin.kv_initial_mapped_pages = mp.kv_initial_mapped_pages;
            ppin.kv_elastic_reclaimable_bytes = mp.kv_elastic_reclaimable_bytes;
            ppin.kv_grow_overhead_bytes =
                expect_grow ? gpu::kv_grow_overhead_bytes(mp.cards[0].kv_reserved_bytes,
                                                          mp.cards[0].kv_initial_mapped_bytes,
                                                          mp.kv_vmm_rounding_bytes)
                            : std::size_t{0};
            const plan::PoolPlanResult pres = plan::pool(ppin);
            const models::ElasticCtxBounds bounds = models::resolve_elastic_ctx_bounds(
                pres.pool, bspec.page_tokens, mp.fitted_ctx_tokens);
            SEPPIA_TEST_EQ(bounds.reserved_ctx_tokens, mp.fitted_ctx_tokens);
            if (expect_grow && mp.fitted_ctx_tokens >= gpu::k_kv_grow_steady_tokens) {
                SEPPIA_TEST_CHECK(bounds.initial_mapped_ctx_tokens <=
                                  gpu::k_kv_grow_steady_tokens);
                if (mp.fitted_ctx_tokens > gpu::k_kv_grow_steady_tokens) {
                    SEPPIA_TEST_CHECK(bounds.initial_mapped_ctx_tokens <
                                      bounds.reserved_ctx_tokens);
                }
                std::vector<int32_t> p4194(4194, 11);
                plan::validate(Prompt{p4194, {}}, 16, Sampling{}, bounds.reserved_ctx_tokens,
                               resolved.profile.prefill_chunk_tokens, false, {}, false);
            }
        }
    }
}

void test_bug1_chunk_ceiling_not_poisoned_by_short_turn_and_dynamic_clamp() {
    ContractMockRuntime rt(/*max_slots=*/2, /*reserved_pages=*/1024, /*init_pages=*/128,
                           /*chunk_ceiling=*/2048);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 2048;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    std::vector<int32_t> short_p(10, 5);
    (void)loop.generate(Prompt{short_p, {}}, 2, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(rt.effective_prefill_chunk_tokens(), 2048);

    std::vector<int32_t> img_p(600, 9);
    PromptImage img{};
    img.token_pos = 16;
    img.width_px = 512;
    img.height_px = 512;
    img.rgb = std::make_shared<std::vector<uint8_t>>(std::size_t{512} * 512 * 3, 128);
    const int img_toks = rt.vision_grid().tokens(img.height_px, img.width_px);
    for (int k = 0; k < img_toks; ++k) {
        img_p[static_cast<std::size_t>(img.token_pos + k)] = -1;
    }
    std::array<PromptImage, 1> imgs{img};
    (void)loop.generate(Prompt{img_p, imgs}, 2, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(rt.effective_prefill_chunk_tokens(), 2048);

    rt.set_chunk_ceiling(512);
    std::vector<int32_t> long_p(1500, 3);
    (void)loop.generate(Prompt{long_p, {}}, 2, Sampling{}, {}, {});
    SEPPIA_TEST_CHECK(rt.max_seen_chunk() <= 600);
    SEPPIA_TEST_EQ(rt.effective_prefill_chunk_tokens(), 512);
}

void test_bug4_finalize_ctx_preserves_initial_mapped_floor() {
    ContractMockRuntime rt(1, 512, 128, 2048);
    rt.finalize_ctx_and_graphs(131072, 2048);
    const models::PoolConfig cfg = rt.last_pool_cfg();
    SEPPIA_TEST_EQ(cfg.reserved_kv_pages, 8192);
    SEPPIA_TEST_EQ(cfg.initial_kv_pages, 128);
    SEPPIA_TEST_EQ(rt.max_ctx_tokens(), 131072);
    SEPPIA_TEST_EQ(rt.batch_spec().mapped_kv_pages, 128);
}

void test_bug8_admit_one_grows_for_concurrent_active_kv_ratio() {
    ContractMockRuntime rt(/*max_slots=*/2, /*reserved_pages=*/1024, /*init_pages=*/128,
                           /*chunk_ceiling=*/2048);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 2048;
    engine::Loop loop(rt, nullptr, nullptr, lcfg);

    std::vector<int32_t> p1(1600, 1);
    std::vector<int32_t> p2(480, 2);

    std::mutex mu;
    std::condition_variable cv;
    bool t1_active = false;
    std::atomic<bool> t2_admitted{false};

    std::thread t1([&] {
        (void)loop.generate(
            Prompt{p1, {}}, 1000, Sampling{}, {},
            [&](std::span<const int32_t>) {
                {
                    std::lock_guard lk(mu);
                    if (!t1_active) {
                        t1_active = true;
                        cv.notify_all();
                    }
                }
                if (t2_admitted.load(std::memory_order_acquire)) return false;
                std::this_thread::yield();
                return true;
            });
    });

    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return t1_active; });
    }

    std::thread t2([&] {
        (void)loop.generate(
            Prompt{p2, {}}, 4, Sampling{}, {},
            [&](std::span<const int32_t>) {
                t2_admitted.store(true, std::memory_order_release);
                return true;
            },
            {}, [&](int, int) { t2_admitted.store(true, std::memory_order_release); });
    });

    t2.join();
    t2_admitted.store(true, std::memory_order_release);
    t1.join();

    SEPPIA_TEST_CHECK(rt.grow_calls() >= 1);
    SEPPIA_TEST_CHECK(rt.batch_spec().mapped_kv_pages > 128);
    SEPPIA_TEST_CHECK(rt.max_concurrent_slots() >= 2);
}

void test_banner_metrics_stats_truthfulness_under_kv_grow() {
    LiveStats st{};
    st.model_id = "inkling-2-mini";
    st.max_ctx_tokens = 512000;
    st.kv_mapped_pages = 128;
    st.kv_reserved_pages = 32000;
    st.prefill_chunk_tokens = 2048;
    st.moe_cache_live_slots = 227;
    st.moe_cache_max_slots = 227;
    st.live_prefill_tok_s = 12345.0;
    st.live_decode_tok_s = 188.5;
    st.kv_format = kv::Format::k8v4;
    st.gpu_name = "RTX 3090";
    st.vram_total_bytes = 24 * k_gib;

    const std::string banner = cli::format_banner(st, "http://127.0.0.1:8080", false);
    SEPPIA_TEST_CHECK(banner.find("512,000") != std::string::npos);

    const serve::Json sj = serve::stats_json(st, SchedulerStats{});
    SEPPIA_TEST_EQ(sj["kv"]["max_tokens"].get<int>(), 512000);
    SEPPIA_TEST_EQ(sj["kv"]["mapped_pages"].get<int>(), 128);
    SEPPIA_TEST_EQ(sj["kv"]["reserved_pages"].get<int>(), 32000);
    SEPPIA_TEST_EQ(sj["prefill_chunk_tokens"].get<int>(), 2048);

    struct StaticStatsEngine final : Engine {
        LiveStats fixed;
        explicit StaticStatsEngine(LiveStats ls) : fixed(std::move(ls)) {}
        std::string_view model_id() const noexcept override { return fixed.model_id; }
        int max_ctx_tokens() const noexcept override { return fixed.max_ctx_tokens; }
        bool has_vision() const noexcept override { return fixed.has_vision; }
        LiveStats live_stats() const override { return fixed; }
        GenerateStats generate(const Prompt&, int, const Sampling&, std::span<const int32_t>,
                               const std::function<bool(std::span<const int32_t>)>&, CancelToken,
                               const std::function<void(int, int)>&,
                               const std::function<void(std::span<const TokenLogprob>)>&,
                               const std::function<void(int, int)>&) override {
            return {};
        }
    };

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ModelSpec mspec{};
    mspec.id = st.model_id;
    serve::RouterOptions ropts{};
    ropts.max_loaded_models = 1;
    serve::ModelRouter router({mspec}, ropts, [&](const serve::ModelSpec&) -> serve::LoadedModel {
        auto eng = std::make_unique<StaticStatsEngine>(st);
        return serve::LoadedModel{std::move(eng), fmt};
    });
    SEPPIA_TEST_CHECK(router.load(st.model_id).ok());

    serve::Metrics metrics;
    const std::string prom = metrics.render_prometheus(&router);
    SEPPIA_TEST_CHECK(prom.find("seppia_kv_mapped_pages{model=\"inkling-2-mini\"} 128") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom.find("seppia_kv_reserved_pages{model=\"inkling-2-mini\"} 32000") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom.find("seppia_live_prefill_tok_s{model=\"inkling-2-mini\"}") !=
                      std::string::npos);
}

void test_sliced_vision_small_prefill_chunk_bounds() {
    constexpr image::GridSpec k_deferred_grid{
        .tile_px = 28,
        .row_extra_tokens = 1,
        .image_extra_tokens = 0,
        .min_pixels = 0,
        .max_tokens = 3080,
        .max_side_px = 1540,
        .resize_policy = image::ResizePolicy::max_side_deferred_f32,
        .alpha_bg = image::AlphaBg::white,
    };
    const struct {
        int w;
        int h;
    } cases[] = {
        {29, 29},
        {256, 192},
        {256, 256},
        {1540, 1540},
        {2048, 1536},
        {3840, 2160},
    };
    auto make_img_prompt = [&](int w, int h, std::vector<int32_t>& ids, PromptImage& img) {
        const int img_toks = k_deferred_grid.tokens(h, w);
        SEPPIA_TEST_CHECK(img_toks > 0 && img_toks <= 3080);
        ids.assign(static_cast<std::size_t>(img_toks + 32), 7);
        img.token_pos = 12;
        img.width_px = w;
        img.height_px = h;
        img.rgb = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(w) * h * 3u, 64u);
        for (int k = 0; k < img_toks; ++k) {
            ids[static_cast<std::size_t>(img.token_pos + k)] = -1 - k;
        }
        return img_toks;
    };

    for (const int chunk_cap : {32, 64, 128, 256, 512, 2048, 4096}) {
        ContractMockRuntime rt(/*max_slots=*/2, /*reserved_pages=*/1024, /*init_pages=*/512,
                               /*chunk_ceiling=*/chunk_cap);
        rt.set_vision_config(k_deferred_grid, true);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = chunk_cap;
        engine::Loop loop(rt, nullptr, nullptr, lcfg);

        std::vector<int32_t> short_text(12, 5);
        (void)loop.generate(Prompt{short_text, {}}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(rt.effective_prefill_chunk_tokens(), chunk_cap);

        for (const auto& sz : cases) {
            std::vector<int32_t> prompt_ids;
            PromptImage img{};
            const int img_toks = make_img_prompt(sz.w, sz.h, prompt_ids, img);
            const int chunks_before = rt.image_prefill_chunks();
            std::array<PromptImage, 1> imgs{img};
            const GenerateStats gs = loop.generate(Prompt{prompt_ids, imgs}, 2, Sampling{}, {}, {});
            SEPPIA_TEST_EQ(gs.prompt_tokens, static_cast<int>(prompt_ids.size()));
            SEPPIA_TEST_CHECK(rt.max_seen_chunk() <= chunk_cap);
            if (img_toks > chunk_cap) {
                SEPPIA_TEST_CHECK(rt.image_prefill_chunks() - chunks_before >= 2);
            }
            SEPPIA_TEST_EQ(rt.effective_prefill_chunk_tokens(), chunk_cap);
        }

        std::vector<int32_t> long_text(600, 9);
        (void)loop.generate(Prompt{long_text, {}}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_CHECK(rt.max_seen_chunk() <= chunk_cap);
        SEPPIA_TEST_EQ(rt.effective_prefill_chunk_tokens(), chunk_cap);

        const int t1 = k_deferred_grid.tokens(192, 256);
        const int t2 = k_deferred_grid.tokens(256, 256);
        std::vector<int32_t> multi_ids(static_cast<std::size_t>(t1 + t2 + 40), 11);
        PromptImage im1{};
        im1.token_pos = 8;
        im1.width_px = 256;
        im1.height_px = 192;
        im1.rgb = std::make_shared<std::vector<uint8_t>>(std::size_t{256} * 192 * 3u, 32u);
        for (int k = 0; k < t1; ++k) multi_ids[static_cast<std::size_t>(im1.token_pos + k)] = -1 - k;
        PromptImage im2{};
        im2.token_pos = 16 + t1;
        im2.width_px = 256;
        im2.height_px = 256;
        im2.rgb = std::make_shared<std::vector<uint8_t>>(std::size_t{256} * 256 * 3u, 96u);
        for (int k = 0; k < t2; ++k) {
            multi_ids[static_cast<std::size_t>(im2.token_pos + k)] = -1000 - k;
        }
        std::array<PromptImage, 2> multi_imgs{im1, im2};
        const GenerateStats mgs = loop.generate(Prompt{multi_ids, multi_imgs}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(mgs.prompt_tokens, static_cast<int>(multi_ids.size()));
        SEPPIA_TEST_CHECK(rt.max_seen_chunk() <= chunk_cap);
    }
}

void test_seam3_effective_image_options_and_multi_model_vision() {
    {
        std::vector<serve::ModelSpec> single_text(1);
        single_text[0].id = "text-only";
        SEPPIA_TEST_CHECK(!serve::resolve_multi_model_images_enabled(single_text, false, false, false));
        SEPPIA_TEST_CHECK(serve::resolve_multi_model_images_enabled(single_text, true, false, false));
        SEPPIA_TEST_CHECK(!serve::resolve_multi_model_images_enabled(single_text, true, true, false));
        SEPPIA_TEST_CHECK(serve::resolve_multi_model_images_enabled(single_text, false, false, true));
        SEPPIA_TEST_CHECK(!serve::resolve_multi_model_images_enabled(single_text, false, true, true));

        std::vector<serve::ModelSpec> multi(2);
        multi[0].id = "text-only-0";
        multi[1].id = "vision-1";
        SEPPIA_TEST_CHECK(serve::resolve_multi_model_images_enabled(multi, false, false, false));
        SEPPIA_TEST_CHECK(!serve::resolve_multi_model_images_enabled(multi, false, true, false));
        multi[0].engine_options.overrides.vision_mode = gpu::VisionMode::off;
        multi[1].engine_options.overrides.vision_mode = gpu::VisionMode::off;
        SEPPIA_TEST_CHECK(!serve::resolve_multi_model_images_enabled(multi, false, false, false));
    }

    {
        struct VisionProbeEngine final : public Engine {
            bool vision = false;
            bool sliced = false;
            int chunk_cap = 256;
            image::GridSpec grid{.tile_px = 28, .max_tokens = 1024};

            std::string_view model_id() const noexcept override { return "probe"; }
            int max_ctx_tokens() const noexcept override { return 4096; }
            bool has_vision() const noexcept override { return vision; }
            bool supports_sliced_vision() const noexcept override { return sliced; }
            image::GridSpec vision_grid() const noexcept override { return grid; }
            LiveStats live_stats() const override {
                LiveStats s{};
                s.prefill_chunk_tokens = chunk_cap;
                return s;
            }
            GenerateStats generate(const Prompt&, int, const Sampling&, std::span<const int32_t>,
                                   const std::function<bool(std::span<const int32_t>)>&, CancelToken,
                                   const std::function<void(int, int)>&,
                                   const std::function<void(std::span<const TokenLogprob>)>&,
                                   const std::function<void(int, int)>&) override {
                return {};
            }
        };

        serve::ImageOptions base{};
        base.enabled = true;
        base.limits.max_tokens = 4096;

        VisionProbeEngine text_eng;
        text_eng.vision = false;
        const auto off = serve::effective_image_options(base, text_eng);
        SEPPIA_TEST_CHECK(!off.enabled);

        VisionProbeEngine unsliced_eng;
        unsliced_eng.vision = true;
        unsliced_eng.sliced = false;
        unsliced_eng.chunk_cap = 128;
        const auto clamped = serve::effective_image_options(base, unsliced_eng);
        SEPPIA_TEST_CHECK(clamped.enabled);
        SEPPIA_TEST_EQ(clamped.limits.tile_px, 28);
        SEPPIA_TEST_EQ(clamped.limits.max_tokens, 128);

        VisionProbeEngine sliced_eng = unsliced_eng;
        sliced_eng.sliced = true;
        const auto unclamped = serve::effective_image_options(base, sliced_eng);
        SEPPIA_TEST_CHECK(unclamped.enabled);
        SEPPIA_TEST_EQ(unclamped.limits.tile_px, 28);
        SEPPIA_TEST_EQ(unclamped.limits.max_tokens, 4096);

        serve::ImageOptions disabled = base;
        disabled.enabled = false;
        SEPPIA_TEST_CHECK(!serve::effective_image_options(disabled, sliced_eng).enabled);
    }

    {
        LiveStats st{};
        st.model_id = "dev-test";
        const serve::Json j = serve::stats_json(st, SchedulerStats{}, nullptr, 0);
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), std::string("dev-test"));
    }
}

void test_model_runtime_pure_virtual_contract() {
    static_assert(std::is_abstract_v<models::ModelRuntime>);
    static_assert(!std::is_abstract_v<ContractMockRuntime>);

    ContractMockRuntime rt(4, 256, 64, 512);
    models::ModelRuntime& iface = rt;
    const std::array<int, 3> slot_buckets{4, 2, 1};
    const std::array<int, 3> verify_buckets{16, 8, 4};
    constexpr std::size_t k_floor = std::size_t{256} << 20;
    iface.warm_batch_graphs(slot_buckets, verify_buckets, k_floor);
    SEPPIA_TEST_EQ(rt.warm_calls(), 1);
    SEPPIA_TEST_EQ(rt.last_warm_slots().size(), slot_buckets.size());
    SEPPIA_TEST_EQ(rt.last_warm_verify().size(), verify_buckets.size());
    SEPPIA_TEST_EQ(rt.last_warm_floor(), k_floor);

    iface.clear_caches();
    SEPPIA_TEST_EQ(rt.clear_cache_calls(), 1);

    const std::array<models::ArchFamily, 6> shipped = {
        models::ArchFamily::inkling2,     models::ArchFamily::qwen4,
        models::ArchFamily::qwen35,       models::ArchFamily::deepseek,
        models::ArchFamily::nemochonk,    models::ArchFamily::muse_glimmer,
    };
    for (models::ArchFamily id : shipped) {
        const models::Family* fam = models::find_family(id);
        SEPPIA_TEST_CHECK(fam != nullptr);
        SEPPIA_TEST_CHECK(!fam->name.empty());
    }
}

}  // namespace

int main() {
    return seppia::test::run("runtime_contracts", [] {
        test_six_families_five_presets_zero_flag_chain();
        test_bug1_chunk_ceiling_not_poisoned_by_short_turn_and_dynamic_clamp();
        test_bug4_finalize_ctx_preserves_initial_mapped_floor();
        test_bug8_admit_one_grows_for_concurrent_active_kv_ratio();
        test_banner_metrics_stats_truthfulness_under_kv_grow();
        test_sliced_vision_small_prefill_chunk_bounds();
        test_seam3_effective_image_options_and_multi_model_vision();
        test_model_runtime_pure_virtual_contract();
    });
}
