#include "engine/live.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/dma.h"
#include "cuda/graph.h"
#include "cuda/heap.h"
#include "cuda/probe.h"
#include "cuda/stream.h"
#include "engine/kv_state.h"
#include "engine/loop.h"
#include "engine/memory_map.h"
#include "engine/options.h"
#include "engine/schedule.h"
#include "kernels/blas/blas.h"
#include "kernels/control/spec.h"
#include "mem/plan.h"
#include "models/common/elastic.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/common/warm.h"
#include "nn/sampler.h"
#include "nn/embedding.h"
#include "seppia/engine.h"
#include "seppia/mem.h"
#include "spec/dflash2/config.h"
#include "spec/plan.h"
#include "spec/suffix.h"
#include "spec/verify.h"
#include "vision/image.h"
#include "weights/edit.h"

#include "runtime_headers.inc"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::engine {

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, [] {
#include "runtime_entries.inc"
    });
}

PlanHardware probe_live_hardware(const Options& opt) {
    PlanHardware hw{};
    hw.devices.reserve(1 + opt.peer_gpu_ids.size());
    kernels::blas::prewarm(opt.device_index, nullptr);
    hw.devices.push_back(mem::snapshot_device(opt.device_index, opt.device_index, true));
    auto& primary = hw.devices.front();
    hw.vmm_supported = primary.vmm_granularity_bytes != 0;
    primary.supports_nvfp4_gemm =
        primary.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm(opt.device_index);
    for (int pid : opt.peer_gpu_ids) {
        hw.devices.push_back(mem::snapshot_device(pid, opt.device_index, false));
    }
    const os::CpuFeatures cpu_feat = os::probe_cpu_features();
    const os::CpuTopology cpu_topo = os::probe_cpu_topology();
    hw.host = mem::HostSnapshot{
        .mem = os::host_mem_info(),
        .pinned_bytes = cuda::PinnedHost::total_pinned_bytes(),
        .pin_limit_bytes = os::host_pin_limit_bytes(),
        .pin_headroom_bytes = os::host_pin_headroom_bytes(),
        .page_bytes = os::page_size_bytes(),
        .has_pin_limit_override = os::has_host_pin_limit_override(),
        .is_windows = os::k_is_windows,
        .is_wddm_host = os::is_wddm_host(),
        .supports_avx2 = cpu_feat.has_avx2 && cpu_feat.has_fma && cpu_feat.has_f16c,
        .usable_physical_cores = cpu_topo.usable_physical_cores,
        .platform_pin_budget_bytes =
            primary.has_luid
                ? os::windows_dxgi_non_local_budget_bytes(primary.luid, primary.luid_node_mask)
                : std::nullopt,
    };
    hw.measure_drafter = &spec::dflash2::measure_placements;
    return hw;
}

PlannedMemory plan_engine_memory(const Options& options, bool enable_spec,
                                    std::span<const mem::Pressure> pressures) {
    validate_options(options);
    register_builtin_models();
    auto hardware = probe_live_hardware(options);
    hardware.pressures = pressures;
    return plan_model_memory(options, models::detect_model(options.model_path), hardware,
                             enable_spec);
}

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string derive_model_id(std::string_view base_id, weights::edit::Kind edit_kind) {
    std::string base(base_id);
    if (edit_kind == weights::edit::Kind::ablation || edit_kind == weights::edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

class LiveEngine final : public Engine {
  public:
    LiveEngine(const Options& options, const PlannedMemory& selection, mem::Phase& phase) {
        engine_perf_.strict_fastpath.store(options.strict_fastpath, std::memory_order_release);
        perf::RequestScope init_scope(&engine_perf_);
        Engine::device_index_ = options.device_index;
        live_engine_count().fetch_add(1, std::memory_order_acq_rel);
        const auto t_start = std::chrono::steady_clock::now();

        try {
            const models::RuntimeConfig cfg = admit_base(options, selection);
            LoopConfig loop_cfg{};
            auto loop_device = bind_pool_and_tiers(selection, cfg, phase, loop_cfg);
            prepare_and_publish(selection, loop_cfg, std::move(loop_device), t_start);
        } catch (...) {
            cleanup();
            throw;
        }
    }

  private:
    class CudaLoopDevice final : public LoopDevice {
      public:
        struct StartupParams {
            std::size_t vram_floor = 0;
            std::size_t steady_vram_floor = 0;
            bool use_graphs = true;
            std::size_t budget_cap = 0;
            std::optional<std::size_t> explicit_reserve_bytes{};
            bool is_wddm = false;
            bool is_unified_memory = false;
            std::size_t primary_vram_bytes = 0;
            mem::WarmGraphProfile warm_graphs{};
            mem::SoloWideMode solo_wide = mem::SoloWideMode::none;
            bool is_auto_ctx = false;
            std::size_t vmm_granularity_bytes = 0;
            std::size_t park_chunk_bytes = 0;
            mem::KvResidentCapability kv_resident{};
            std::optional<std::size_t> platform_pin_budget_bytes{};
            int max_decode_m = 1;
        };

        CudaLoopDevice(LiveEngine& owner, StartupParams params) noexcept
            : owner_(owner), params_(params) {}

        void on_worker(WorkerRole role, WorkerEvent event, uint64_t /*tick_id*/) override {
            if (event == WorkerEvent::stop) {
                owner_.worker_perf_scope_.reset();
                return;
            }
            if (event != WorkerEvent::start) return;
            owner_.handle_worker_start(role, params_);
        }

        void sync(bool park_reads_only) override {
            if (park_reads_only) {
                if (!owner_.park_read_pending_ || !owner_.runtime_) return;
                owner_.park_read_done_ev_.wait(owner_.runtime_->stream());
                owner_.park_read_pending_ = false;
                return;
            }
            if (owner_.aux_park_stream_.get() != nullptr) {
                cuda::drain_teardown(owner_.aux_park_stream_.get());
            }
            owner_.park_read_pending_ = false;
            if (owner_.runtime_) cuda::drain_teardown(owner_.runtime_->stream());
        }

        bool is_device_fatal() const noexcept override {
            cuda::NothrowDeviceScope dev_guard(owner_.device_index_);
            return cuda::is_fatal_error(cudaPeekAtLastError());
        }

        std::optional<std::size_t> vram_headroom_bytes() const override {
            try {
                return cuda::available_vram_above_floor(owner_.device_index_,
                                                        params_.steady_vram_floor);
            } catch (...) {
                return std::nullopt;
            }
        }

        bool transfer_pages(PageTransfer& req) override {
            if (req.probe_only) {
                return req.kind == PageTransfer::Kind::snapshot
                           ? owner_.runtime_ != nullptr
                           : (owner_.store_ != nullptr && owner_.runtime_ != nullptr);
            }
            switch (req.kind) {
                case PageTransfer::Kind::snapshot:
                    return req.out_blob != nullptr &&
                           owner_.snapshot_pages_to_bytes(req.page_ids, req.state_slot,
                                                          *req.out_blob, params_.park_chunk_bytes);
                case PageTransfer::Kind::park:
                    return req.entry != nullptr &&
                           owner_.park_pages(*req.entry, req.page_ids, req.state_slot, req.id,
                                             req.id, params_.park_chunk_bytes);
                case PageTransfer::Kind::restore:
                    return owner_.restore_pages(req.id, req.page_ids, req.state_slot, req.cancel,
                                                params_.park_chunk_bytes);
            }
            return false;
        }

      private:
        LiveEngine& owner_;
        StartupParams params_{};
    };

    static std::atomic<int>& live_engine_count() noexcept {
        static std::atomic<int> count{0};
        return count;
    }

    void cleanup() noexcept {
        if (loop_) {
            loop_->stop();
            loop_.reset();
        }
        {
            cuda::NothrowDeviceScope dev_guard(device_index_);
            if (aux_park_stream_.get() != nullptr) cuda::drain_teardown(aux_park_stream_.get());
            park_read_pending_ = false;
            if (runtime_) {
                cuda::drain_teardown(runtime_->stream());
                try {
                    runtime_->bind_drafter(nullptr);
                } catch (...) {
                }
            }
            try {
                drafter_.reset();
                suffix_pool_.reset();
            } catch (...) {
            }
            try {
                store_.reset();
            } catch (...) {
            }
            park_bounce_.reset();
            park_pinned_stage_.reset();
            park_src_ready_ev_.reset();
            park_read_done_ev_.reset();
            aux_park_stream_.reset();
            try {
                runtime_.reset();
            } catch (...) {
            }
            budget_.reset();
        }
        if (live_engine_count().fetch_sub(1, std::memory_order_acq_rel) == 1) {
            try {
                nn::release_host_embed_staging();
            } catch (...) {
            }
        }
    }
    models::RuntimeConfig admit_base(const Options& options, const PlannedMemory& selection) {
        const auto& resolved = selection.resolved;
        if (selection.plan.kv_resident_disable_reason == mem::KvDisableReason::sealed_unsupported) {
            engine_perf_.note_engine("kv_resident_sealed_unsupported",
                                     "sealed KV format is incompatible with --kv-resident auto",
                                     perf::NoteSeverity::info);
        }
        const auto& facts = selection.facts;
        const auto& plan = selection.plan;
        if (!plan.adjustment.empty()) {
            perf::state().note_engine("startup_pressure", plan.adjustment.c_str());
        }
        auto& ledger = cuda::memory_ledger();
        std::vector<mem::Ceiling> ceilings;
        std::optional<std::size_t> cap;
        if (resolved.options.vram_budget_bytes) cap = resolved.options.vram_budget_bytes;
        for (const auto& card : plan.cards) {
            ceilings.push_back({{mem::ResourceKind::device, card.device_id},
                                card.vram_floor_bytes, cap});
        }
        budget_ = std::make_unique<mem::CeilingScope>(ledger, std::move(ceilings));
        ledger.refresh(cuda::observe_memory);
        ledger.verify();
        if (selection.drafter_dropped_for_vram) {
            perf::state().note_engine("auto_drafter_vram_off",
                                      "auto drafter disabled due to insufficient VRAM");
        }
        if (plan.is_embed_host && !options.overrides.is_embed_host.has_value()) {
            perf::state().note_engine("auto_embed_host",
                                      "embeddings placed on pinned host RAM by memory planner",
                                      perf::NoteSeverity::info);
        }
        if (!plan.spill_mode_fallback_reason.empty()) {
            log::info("spill: " + plan.spill_mode_fallback_reason);
            perf::state().note_engine("spill_mode_gpu_fallback",
                                      plan.spill_mode_fallback_reason.c_str(),
                                      perf::NoteSeverity::info);
        }

#ifdef NDEBUG
        (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

        models::RuntimeConfig cfg =
            plan_runtime_config(selection, resolved.options.use_pruned_unembed);
        weights::edit::Plan edit_plan = weights::edit::upload(selection.edit, nullptr, cfg.model);
        runtime_ = models::open_model(cfg, std::move(edit_plan));

        const spec::SharedWeights shared_weights = runtime_->shared_weights();
        const DrafterResolution drafter_res = validate_runtime_drafter(
            selection, runtime_->has_native_mtp(), shared_weights.embed.data != nullptr);
        const spec::Kind drafter_kind = drafter_res.kind;
        planned_drafter_kind_ = drafter_kind;
        spec::Settings draft_settings = resolved.options.drafter;
        const int draft_ctx = plan.pool.kv.ctx_tokens;
        if (drafter_kind != spec::Kind::none && !draft_settings.placement) {
            auto& reserve = draft_settings.vram_reserve_bytes;
            reserve = cfg.vram_floor_bytes;
            if (!cfg.kv_grow) reserve = mem::sat_add(reserve, runtime_->kv_bytes_for(draft_ctx));
        }

        if (selection.reduced_draft_format && drafter_kind != spec::Kind::none) {
            const std::string note_msg =
                "auto-selected " + std::string(weights::name_of(draft_settings.weight_format)) +
                " drafter weights for VRAM budget";
            perf::state().note("dflash2_auto_quant", note_msg.c_str());
            log::info("dflash2: " + note_msg);
        }
        if (drafter_kind != spec::Kind::none) {
            log::progress("load", "done=0 total=0 label=" +
                                      std::string(spec::name_of(drafter_kind)) + " drafter");
        }
        if (drafter_res.uses_native_loader(selection.has_dflash2_path)) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings, draft_ctx);
        } else if (drafter_kind != spec::Kind::none && drafter_kind != spec::Kind::suffix) {
            drafter_ = spec::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, draft_ctx, runtime_->stream());
        }
        drafter_off_reason_ = drafter_res.off_reason;
        if (drafter_) {
            const spec::Kind loaded_kind = drafter_->caps().kind;
            const bool kind_ok =
                (drafter_kind == spec::Kind::hybrid)
                    ? (loaded_kind != spec::Kind::none && loaded_kind != spec::Kind::suffix &&
                       loaded_kind != spec::Kind::hybrid)
                    : (loaded_kind == drafter_kind);
            if (!kind_ok) {
                throw std::runtime_error("loaded drafter differs from the planned kind");
            }
        }
        if (drafter_kind == spec::Kind::suffix) {
            suffix_pool_ = spec::make_suffix_pool(draft_settings, draft_ctx,
                                                  shared_weights.image_placeholder_token_id,
                                                  runtime_->vocab_size());
        } else if (drafter_ != nullptr &&
                   (drafter_kind == spec::Kind::hybrid || drafter_->caps().suffix_by_default)) {
            suffix_pool_ = spec::make_suffix_pool(draft_settings, draft_ctx,
                                                  shared_weights.image_placeholder_token_id,
                                                  runtime_->vocab_size());
        }
        if (drafter_kind != spec::Kind::none && !drafter_ && !suffix_pool_) {
            if (selection.drafter_required) {
                throw std::runtime_error("requested drafter unavailable");
            }
            drafter_off_reason_ = "runtime does not support planned drafter";
        }
        if (!drafter_off_reason_.empty()) {
            perf::state().note_engine("auto_drafter_unavailable", drafter_off_reason_.c_str());
        }
        runtime_->bind_drafter(drafter_.get());
        return cfg;
    }

    std::unique_ptr<LoopDevice> bind_pool_and_tiers(const PlannedMemory& selection,
                                                    const models::RuntimeConfig& cfg,
                                                    mem::Phase& phase, LoopConfig& loop_cfg) {
        const auto& resolved = selection.resolved;
        const auto& detected = selection.detected;
        const auto& plan = selection.plan;
        const std::size_t vram_floor = cfg.vram_floor_bytes;
        const std::size_t steady_vram_floor = cfg.inference_vram_floor_bytes();

        log::progress("load", "done=0 total=0 label=warmup");

        auto& ledger = cuda::memory_ledger();
        ledger.refresh(cuda::observe_memory);
        ledger.verify();
        phase = mem::Phase::prepare;
        const auto& pool = plan.pool;
        bind_pool(*runtime_, drafter_.get(), pool, suffix_pool_.get());
        log::info("engine: batch pool slots=" + std::to_string(pool.max_slots) +
                  " ckpt=" + std::to_string(pool.checkpoint_slots) +
                  " verify_rows=" + std::to_string(pool.max_spec_verify_rows) +
                  " neural=" + std::to_string(pool.neural_slots) +
                  " suffix=" + std::to_string(pool.suffix_slots) +
                  " kv_pages=" + std::to_string(pool.kv.initial_mapped_pages) + "/" +
                  std::to_string(pool.kv.reserved_pages) +
                  " prefill_chunk_tokens=" + std::to_string(pool.prefill_chunk_tokens));
        if (resolved.options.checkpoint_slots.value_or(0) > pool.checkpoint_slots) {
            perf::state().note_engine("checkpoint_slots_clamped",
                resolved.options.cache_isolation == tier::CacheIsolation::off
                    ? "checkpoint slots disabled by cache isolation"
                    : "checkpoint slots limited by runtime capacity or available VRAM");
        }
        const nn::BatchSpec bspec = runtime_->batch_spec();
        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        kv_format_ = runtime_->kv_format();

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->caps().fingerprint_hash : 0;
        if (suffix_pool_ != nullptr) {
            fp.drafter_hash = fp.drafter_hash != 0
                                  ? math::hash_combine(fp.drafter_hash,
                                                       suffix_pool_->corpus_fingerprint())
                                  : suffix_pool_->corpus_fingerprint();
        }
        fp.kv_format = kv_format_;
        fp.kv_page_tokens = static_cast<uint32_t>(bspec.page_tokens > 0 ? bspec.page_tokens : 16);
        fp.recurrent_state_dtype = runtime_->recurrent_state_dtype();
        fingerprint_ = fp;

        const models::Family* fam = models::find_family(detected.family);
        const bool supports_tier_parking = (fam == nullptr || fam->caps.supports_tier_parking);
        const std::size_t full_snapshot_bytes = checked::add(
            checked::mul(checked::narrow<std::size_t>(bspec.max_kv_pages), bspec.kv_page_bytes),
            bspec.checkpoint_bytes);
        tier::Settings tier_settings = resolved.options.tier;
        if (os::k_is_windows && !tier_settings.platform_pin_budget_bytes.has_value()) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, device_index_) != cudaSuccess) {
                (void)cudaGetLastError();
            } else if (prop.luidDeviceNodeMask != 0) {
                std::array<char, 8> luid{};
                static_assert(sizeof(prop.luid) == sizeof(luid));
                std::memcpy(luid.data(), prop.luid, sizeof(luid));
                tier_settings.platform_pin_budget_bytes = os::windows_dxgi_non_local_budget_bytes(
                    luid, static_cast<uint32_t>(prop.luidDeviceNodeMask));
            }
        }
        if (tier_settings.host_mode == tier::HostMode::auto_size) {
            if (plan.uses_kv_resident()) {
                tier_settings.host_mode = tier::HostMode::disabled;
            } else {
                tier_settings.planned_host_budget_bytes = plan.host_kv_budget_bytes;
            }
        }
        if (supports_tier_parking &&
            resolved.options.cache_isolation != tier::CacheIsolation::off) {
            os::trim_heap();
            store_ = tier::make(tier_settings, fp, full_snapshot_bytes);
        }

        loop_cfg.prefill_chunk_tokens = pool.prefill_chunk_tokens;
        loop_cfg.min_park_tokens = resolved.options.tier.min_park_tokens;
        loop_cfg.itl_target_ms = resolved.options.itl_target_ms;
        loop_cfg.idle_vmm_reclaim_ms =
            resolve_idle_vmm_reclaim_ms(resolved.options.kv_idle_reclaim_ms);
        loop_cfg.vram_floor_bytes = steady_vram_floor;
        loop_cfg.use_multi_slot_spec = resolved.options.use_multi_slot_spec;
        const bool pooled_verify = fam != nullptr && fam->caps.batch.max_spec_verify_rows > 0;
        loop_cfg.allow_solo_spec =
            !pooled_verify || mem::floor_verify_bucket_rows(pool.max_spec_verify_rows) > 1;
        loop_cfg.is_wddm = selection.facts.is_wddm;
        loop_cfg.cache_isolation = resolved.options.cache_isolation;
        loop_cfg.spec_mode = resolved.spec_mode;
        float offloaded_frac = 0.0f;
        if (plan.total_layers > 0 && plan.resident_layers < plan.total_layers) {
            offloaded_frac = static_cast<float>(plan.total_layers - plan.resident_layers) /
                             static_cast<float>(plan.total_layers);
        } else if (bspec.has_offloaded_experts) {
            offloaded_frac = 1.0f;
        }
        loop_cfg.arch_prior = spec::make_arch_prior(cfg.model, selection.facts, offloaded_frac);
        loop_cfg.spec_min_confidence = resolved.options.drafter.min_confidence_explicit
                                           ? resolved.options.drafter.min_confidence
                                           : 0.0f;
        loop_cfg.kv_layout = plan.kv_layout;
        loop_cfg.uses_kv_resident = plan.uses_kv_resident();

        committed_plan_ = plan;
        const bool is_auto_ctx =
            (!resolved.options.overrides.ctx.has_value() ||
             resolved.options.overrides.ctx->is_auto()) &&
            !resolved.options.kv_pool_tokens.has_value();
        const std::size_t vmm_granularity_bytes = cuda::vmm_granularity_bytes();

        aux_park_stream_ = cuda::OwnedStream::create(true);
        park_src_ready_ev_ = cuda::Event::create(cudaEventDisableTiming);
        park_read_done_ev_ = cuda::Event::create(cudaEventDisableTiming);

        const std::size_t vram_headroom_bytes =
            !plan.observed.limits.empty()
                ? mem::sat_sub(plan.observed.limits.front().account.free_bytes,
                               plan.observed.limits.front().account.floor_bytes)
                : std::size_t{0};
        const std::size_t park_chunk_bytes =
            (store_ && full_snapshot_bytes)
                ? mem::pick_vram_park_bounce_bytes(full_snapshot_bytes, vram_headroom_bytes)
                : std::size_t{0};
        if (park_chunk_bytes > 0 && tier_settings.host_mode != tier::HostMode::disabled) {
            init_park_stage(park_chunk_bytes);
        }

        const spec::Kind active_kind =
            drafter_ != nullptr ? drafter_->caps().kind
                                : (suffix_pool_ != nullptr ? spec::Kind::suffix : spec::Kind::none);
        const mem::SoloWideMode solo_wide =
            active_kind != spec::Kind::none
                ? mem::plan_solo_wide_mode(
                      active_kind, suffix_pool_ != nullptr,
                      fam != nullptr ? fam->caps.max_dflash2_cascade_passes : 1)
                : mem::SoloWideMode::none;
        return std::make_unique<CudaLoopDevice>(
            *this, CudaLoopDevice::StartupParams{
                       .vram_floor = vram_floor,
                       .steady_vram_floor = steady_vram_floor,
                       .use_graphs = cfg.use_cuda_graphs,
                       .budget_cap = resolved.options.vram_budget_bytes,
                       .explicit_reserve_bytes = resolved.options.vram_reserve_bytes,
                       .is_wddm = selection.facts.is_wddm,
                       .is_unified_memory = selection.facts.is_unified_memory,
                       .primary_vram_bytes = selection.facts.vram_bytes,
                       .warm_graphs = selection.footprint.warm_graphs,
                       .solo_wide = solo_wide,
                       .is_auto_ctx = is_auto_ctx,
                       .vmm_granularity_bytes = vmm_granularity_bytes,
                       .park_chunk_bytes = park_chunk_bytes,
                       .kv_resident = selection.footprint.kv_resident,
                       .platform_pin_budget_bytes = tier_settings.platform_pin_budget_bytes,
                       .max_decode_m = std::max(1, resolved.options.drafter.max_tokens),
                   });
    }

    void handle_worker_start(WorkerRole role, const CudaLoopDevice::StartupParams& params) {
        cuda::bind_thread_device(device_index_);
        if (role == WorkerRole::parking) return;
        perf::Range prepare_range("engine_prepare");
        auto scope = std::make_unique<perf::RequestScope>(&engine_perf_, true);
        static std::atomic<uint64_t> next_generation{1};
        const auto generation = next_generation.fetch_add(1, std::memory_order_relaxed);
        auto* cache = runtime_->expert_cache();
        const auto observe = [&](std::string_view stage) {
            cuda::sync_setup(runtime_->stream());
            validate_bound_pool(*runtime_, drafter_.get(), committed_plan_.pool,
                                suffix_pool_.get());
            auto& charges = cuda::memory_ledger();
            charges.refresh(cuda::observe_memory);
            charges.verify();
            const auto device = charges.probe({mem::ResourceKind::device, device_index_});
            if (!device || !device->is_resolved) {
                throw std::runtime_error("missing device budget");
            }
            if (cache) cache->report(committed_plan_.expert_layers);
            const auto rt_arenas = runtime_->working_arenas();
            std::vector<mem::Backing> arenas(rt_arenas.begin(), rt_arenas.end());
            if (park_bounce_) arenas.push_back({park_bounce_.data(), park_bounce_.bytes()});
            log::info("engine: layout_v1 " +
                      mem::format_layout(committed_plan_, stage, generation, arenas,
                                         device->account));
            return arenas;
        };
        observe("bound");
        std::size_t runtime_graphs_spent_bytes = 0;
        prepare_worker(committed_plan_.pool, params.vram_floor, params.use_graphs,
                       &runtime_graphs_spent_bytes);
        cuda::trim_device_mem_pools(runtime_->stream());
        const auto base = observe("protected");
        const std::optional<std::size_t> cap =
            params.budget_cap > 0 ? std::optional<std::size_t>{params.budget_cap} : std::nullopt;
        std::size_t steady_primary_floor = params.vram_floor;
        if (!params.explicit_reserve_bytes.has_value()) {
            auto& charges = cuda::memory_ledger();
            std::vector<mem::Ceiling> steady_ceilings;
            steady_ceilings.reserve(committed_plan_.cards.size());
            for (const auto& card : committed_plan_.cards) {
                const bool card_is_wddm = (card.device_id == device_index_)
                                              ? params.is_wddm
                                              : gpu::read(card.device_id).is_wddm;
                const std::size_t card_vram_bytes =
                    (card.device_id == device_index_)
                        ? params.primary_vram_bytes
                        : gpu::read(card.device_id).vram_bytes;
                const std::size_t steady_floor = mem::steady_floor_bytes(
                    card_is_wddm, card_vram_bytes, params.explicit_reserve_bytes);
                const std::size_t eff_floor = std::min(card.vram_floor_bytes, steady_floor);
                if (card.device_id == device_index_) steady_primary_floor = eff_floor;
                steady_ceilings.push_back(
                    {{mem::ResourceKind::device, card.device_id}, eff_floor, cap});
            }
            if (!steady_ceilings.empty()) {
                budget_ = std::make_unique<mem::CeilingScope>(charges, std::move(steady_ceilings));
            }
        }
        if (cache) {
            auto& charges = cuda::memory_ledger();
            charges.refresh(cuda::observe_memory);
            const auto dev_now = charges.probe({mem::ResourceKind::device, device_index_});
            const std::size_t cur_free = dev_now ? dev_now->account.free_bytes : 0;
            const std::size_t cur_owned =
                dev_now ? std::max(dev_now->account.owned_bytes,
                                   dev_now->account.observed_used_bytes)
                        : 0;
            const std::size_t graph_pool_bytes = cuda::graph_pool_reserved_bytes(device_index_);
            const std::size_t spent_graph_bytes = std::max(
                graph_pool_bytes,
                runtime_graphs_spent_bytes);
            int extra_resident_verify_pairs = 0;
            if (params.use_graphs && drafter_ != nullptr && committed_plan_.pool.max_slots > 1) {
                const int max_verify_rows =
                    mem::floor_verify_bucket_rows(committed_plan_.pool.max_spec_verify_rows);
                const spec::WarmVerifyCaps off_caps = spec::plan_warm_verify_caps(
                    committed_plan_.pool.max_slots, max_verify_rows, true);
                const spec::WarmVerifyCaps res_caps = spec::plan_warm_verify_caps(
                    committed_plan_.pool.max_slots, max_verify_rows, false);
                for (int bucket : mem::k_slot_buckets) {
                    const int slots = std::min(bucket, committed_plan_.pool.max_slots);
                    if (slots > 1) {
                        for (int rows : mem::k_verify_bucket_rows) {
                            if (rows > off_caps.batch_rows && rows <= res_caps.batch_rows &&
                                rows <= slots * kernels::control::k_max_decode_m) {
                                ++extra_resident_verify_pairs;
                            }
                        }
                    }
                    if (slots == committed_plan_.pool.max_slots) break;
                }
            }
            const bool has_elastic_kv =
                committed_plan_.pool.kv.reserved_pages >
                committed_plan_.pool.kv.initial_mapped_pages;
            const bool has_reclaimable_moe =
                cache->has_reclaimable_elastic_planes() ||
                (cache->can_become_direct() && cache->bytes_to_full_direct() > 0);
            bool keep_dual_graphs =
                models::should_retain_dual_dispatch_graphs(has_elastic_kv, has_reclaimable_moe);
            const std::size_t kv_grow_reserve_bytes = mem::kv_resident_grow_vram_bytes(
                committed_plan_, params.vmm_granularity_bytes, params.kv_resident,
                params.max_decode_m, os::page_size_bytes());
            const std::size_t fill_reserve_bytes =
                mem::sat_add(kv_grow_reserve_bytes, runtime_->deferred_working_bytes());
            models::StartupElasticFillInput fill_input{
                .use_cuda_graphs = params.use_graphs,
                .can_become_direct = cache->can_become_direct(),
                .num_layers = runtime_->config().num_layers,
                .has_drafter = drafter_ != nullptr,
                .pool = committed_plan_.pool,
                .warm_graphs = params.warm_graphs,
                .graph_pool_bytes = graph_pool_bytes,
                .spent_graph_bytes = spent_graph_bytes,
                .extra_resident_verify_pairs = extra_resident_verify_pairs,
                .bytes_to_full_direct =
                    cache->can_become_direct() ? cache->bytes_to_full_direct() : std::size_t{0},
                .steady_primary_floor_bytes = steady_primary_floor,
                .cur_free_bytes = cur_free,
                .cur_owned_bytes = cur_owned,
                .budget_cap_bytes = cap,
                .trim_inactive_graphs = !keep_dual_graphs,
                .embed_on_host = runtime_->resolved_policy().is_embed_host,
                .kv_is_sealed = kv::is_sealed(kv_format_),
                .solo_wide = params.solo_wide,
                .reserved_vram_grow_bytes = fill_reserve_bytes,
            };
            models::StartupElasticFillPlan fill_plan =
                models::plan_startup_elastic_fill(fill_input);
            if (fill_plan.should_fill) {
                const bool was_offloaded_before_fill =
                    runtime_->batch_spec().has_offloaded_experts;
                bool prepared_after_fill = false;
                auto fill_budget = std::make_unique<mem::CeilingScope>(
                    charges,
                    std::vector<mem::Ceiling>{
                        {{mem::ResourceKind::device, device_index_},
                         fill_plan.fill_ceilings.floor_bytes,
                         fill_plan.fill_ceilings.cap_bytes}});
                const auto bind_after_fill = [&](bool direct, bool trim_inactive) {
                    if (direct) fill_budget.reset();
                    if (trim_inactive) keep_dual_graphs = false;
                    if (auto* moe = runtime_->moe()) {
                        moe->bind_expert_dispatch(direct,
                                                  trim_inactive || (direct && !keep_dual_graphs),
                                                  direct || trim_inactive);
                    }
                    if (direct || trim_inactive) {
                        prepare_worker(committed_plan_.pool, steady_primary_floor, params.use_graphs);
                    }
                    if (direct) prepared_after_fill = true;
                    if (!direct) {
                        fill_budget.reset();
                        charges.refresh(cuda::observe_memory);
                        const auto dev_retry =
                            charges.probe({mem::ResourceKind::device, device_index_});
                        const std::size_t retry_free =
                            dev_retry ? dev_retry->account.free_bytes : 0;
                        const std::size_t retry_owned =
                            dev_retry
                                ? std::max(dev_retry->account.owned_bytes,
                                           dev_retry->account.observed_used_bytes)
                                : 0;
                        const mem::ElasticFillHeadroom retry_headroom =
                            mem::plan_elastic_fill_headroom({
                                .use_cuda_graphs = params.use_graphs,
                                .graphs_captured = true,
                                .reserved_vram_grow_bytes = fill_reserve_bytes,
                            });
                        const models::ElasticFillCeilings retry_ceilings =
                            models::compute_elastic_fill_ceilings(
                                steady_primary_floor, params.budget_cap, retry_free, retry_owned,
                                retry_headroom);
                        fill_budget = std::make_unique<mem::CeilingScope>(
                            charges,
                            std::vector<mem::Ceiling>{
                                {{mem::ResourceKind::device, device_index_},
                                 retry_ceilings.floor_bytes, retry_ceilings.cap_bytes}});
                    }
                };
                cache->fill(device_index_, runtime_->stream(), bind_after_fill,
                            fill_plan.allow_direct);
                if (params.use_graphs && !prepared_after_fill && was_offloaded_before_fill &&
                    !runtime_->batch_spec().has_offloaded_experts) {
                    fill_budget.reset();
                    prepare_worker(committed_plan_.pool, steady_primary_floor, params.use_graphs);
                }
            } else {
                cache->finalize_floor_slots();
            }
        }
        cuda::trim_device_mem_pools(runtime_->stream());
        {
            auto& charges = cuda::memory_ledger();
            charges.refresh(cuda::observe_memory);
            if (params.is_auto_ctx) {
                const auto dev_after = charges.probe({mem::ResourceKind::device, device_index_});
                const auto ram_after = charges.probe({mem::ResourceKind::ram, 0});
                const auto commit_after = charges.probe({mem::ResourceKind::commit, 0});
                const auto pin_after = charges.probe({mem::ResourceKind::pin, 0});
                const std::size_t deferred_bytes = runtime_->deferred_working_bytes();
                const std::size_t free_vram = mem::sat_sub(
                    dev_after ? dev_after->account.free_bytes : std::size_t{0}, deferred_bytes);
                const std::size_t obs_used =
                    dev_after ? std::max(dev_after->account.owned_bytes,
                                         dev_after->account.observed_used_bytes)
                              : std::size_t{0};
                const std::size_t total_ram =
                    (ram_after && ram_after->account.cap_bytes) ? *ram_after->account.cap_bytes
                                                                : os::ram_total_bytes();
                const std::size_t avail_ram =
                    ram_after ? ram_after->account.free_bytes : std::size_t{0};
                const std::size_t avail_commit =
                    commit_after ? commit_after->account.free_bytes : avail_ram;
                const std::size_t pinned_now =
                    pin_after ? pin_after->account.owned_bytes : std::size_t{0};
                const std::size_t pin_limit_now =
                    committed_plan_.host_pin_limit_bytes > 0
                        ? committed_plan_.host_pin_limit_bytes
                        : default_host_pin_limit_bytes(total_ram, os::k_is_windows);
                mem::PinBudgetInput pin_in{};
                pin_in.total_ram_bytes = total_ram;
                pin_in.available_ram_bytes = avail_ram;
                pin_in.effective_available_ram_bytes = std::min(avail_ram, avail_commit);
                pin_in.commit_available_bytes = avail_commit;
                pin_in.pinned_bytes = pinned_now;
                pin_in.pin_limit_bytes = pin_limit_now;
                pin_in.pin_headroom_bytes = os::host_pin_headroom_bytes();
                pin_in.has_pin_limit_override = os::has_host_pin_limit_override();
                pin_in.is_windows = os::k_is_windows;
                pin_in.is_wddm_host = params.is_wddm || os::k_is_windows || os::is_wddm_host();
                pin_in.is_unified_memory = params.is_unified_memory;
                pin_in.has_platform_pin_budget = params.platform_pin_budget_bytes.has_value();
                pin_in.platform_pin_budget_bytes = params.platform_pin_budget_bytes.value_or(0);
                const mem::HostPinBudget pin_budget = mem::compute_pin_budget(pin_in);
                const std::size_t ram_headroom =
                    cuda::available_ram_above_floor(pin_budget.avail_headroom_bytes);
                const std::size_t ledger_pin_headroom =
                    (pin_after && pin_after->account.cap_bytes)
                        ? mem::sat_sub(*pin_after->account.cap_bytes,
                                       pin_after->account.owned_bytes)
                        : pin_budget.usable_bytes;
                const std::size_t pin_headroom =
                    std::min(pin_budget.usable_bytes, ledger_pin_headroom);
                const std::size_t live_reclaimable =
                    committed_plan_.uses_kv_resident()
                        ? std::size_t{0}
                        : (cache ? cache->live_reclaimable_bytes() : std::size_t{0});
                const int step_rows = mem::kv_resident_max_step_rows(
                    committed_plan_.pool.max_spec_verify_rows, params.max_decode_m,
                    committed_plan_.pool.max_slots);
                const int provable_max_pages = mem::reconcile_pages(mem::ReconcileInput{
                    .planned_reserved_pages = committed_plan_.pool.kv.reserved_pages,
                    .initial_mapped_pages = committed_plan_.pool.kv.initial_mapped_pages,
                    .free_vram_bytes = free_vram,
                    .steady_floor_bytes = steady_primary_floor,
                    .cap_bytes = cap,
                    .observed_used_bytes = obs_used,
                    .vmm_granularity_bytes = params.vmm_granularity_bytes,
                    .elastic_reclaimable_bytes = live_reclaimable,
                    .kv_layout = committed_plan_.kv_layout,
                    .uses_kv_resident = committed_plan_.uses_kv_resident(),
                    .resident_pages = committed_plan_.resident_pages,
                    .kv_resident = params.kv_resident,
                    .max_step_rows = step_rows,
                    .prefill_chunk_tokens = std::max(1, committed_plan_.pool.prefill_chunk_tokens),
                    .host_pin_headroom_bytes = pin_headroom,
                    .host_ram_headroom_bytes = ram_headroom,
                    .host_page_bytes = os::page_size_bytes(),
                    .is_auto_ctx = true,
                });
                const int pt = std::max(1, runtime_->batch_spec().page_tokens);
                if (clamp_pool_to_pages(committed_plan_.pool, runtime_->kv_format(), pt,
                                        provable_max_pages)) {
                    runtime_->clamp_max_ctx_tokens(committed_plan_.pool.kv.ctx_tokens,
                                                   committed_plan_.pool.kv.tail_pages);
                    perf::state().note_engine(
                        "ctx_reconciled_post_capture",
                        "clamped auto max_ctx to post-capture provable VRAM headroom",
                        perf::NoteSeverity::info);
                }
            }
        }
        if (observe("committed") != base) {
            throw std::logic_error("expert fill displaced a protected arena");
        }
        if (auto* moe = runtime_->moe()) moe->refresh_stats();
        refresh_vram_cache();
        worker_perf_scope_ = std::move(scope);
    }

    void init_park_stage(std::size_t chunk_bytes) {
        park_bounce_ = cuda::DeviceBuffer(chunk_bytes);
        if (!park_pinned_stage_) {
            if (auto stage = cuda::try_pin(chunk_bytes)) {
                park_pinned_stage_ = std::move(*stage);
            } else {
                perf::state().note("kv_park_pageable_stage",
                                   "KV park chunk staging fell back to pageable host RAM");
            }
        }
    }

    std::size_t park_capacity(std::size_t need, std::size_t park_chunk_bytes) {
        if (!park_bounce_ && store_ && park_chunk_bytes > 0) {
            try {
                init_park_stage(std::min(park_chunk_bytes, std::size_t{16} << 20));
            } catch (const mem::Exhausted&) {
                return std::size_t{0};
            }
        }
        return std::min(park_bounce_.bytes(), need);
    }

    bool prepare_bundle(std::span<const int32_t> page_ids, std::optional<nn::SlotRef> state_slot,
                        models::StateBundle& bundle, const char* context) {
        if (!runtime_->describe_state_bundle(page_ids, state_slot, bundle, runtime_->stream())) {
            return false;
        }
        SEPPIA_CHECK(bundle.family_magic != 0u && bundle.schema_version >= 1u, context);
        return bundle.total_bytes() > 0;
    }

    std::byte* pinned_stage(std::size_t need) noexcept {
        return park_pinned_stage_.bytes() >= need ? park_pinned_stage_.data() : nullptr;
    }

    template <class SubmitFn>
    bool submit_park(const core::PackPlan& pack_plan, std::size_t park_chunk_bytes,
                     SubmitFn&& submit) {
        if (park_capacity(pack_plan.total_bytes, park_chunk_bytes) == 0) return false;
        const Stream aux = aux_park_stream_.get();
        park_src_ready_ev_.record(runtime_->stream());
        try {
            if (submit(aux)) {
                park_read_done_ev_.record(aux);
                park_read_pending_ = true;
                return true;
            }
        } catch (...) {
            cuda::drain_teardown(aux);
            throw;
        }
        cuda::sync_setup(aux);
        return false;
    }

    bool transfer_pages_d2h(const core::PackPlan& pack_plan, std::size_t offset_bytes,
                            std::size_t total_bytes, std::byte* host_dst, bool host_is_pinned,
                            Stream stream) {
        SEPPIA_CHECK(stream == aux_park_stream_.get() && host_dst &&
                         offset_bytes <= pack_plan.total_bytes &&
                         total_bytes <= pack_plan.total_bytes - offset_bytes,
                     "invalid KV park chunk");
        const std::size_t chunk_cap_bytes = std::min(total_bytes, park_bounce_.bytes());
        std::byte* const stage_ptr = host_is_pinned ? nullptr : pinned_stage(chunk_cap_bytes);
        park_src_ready_ev_.wait(stream);
        cuda::SegmentCursor cursor(pack_plan.segments);
        cursor.seek(offset_bytes);
        std::vector<core::Copy> dma_ops;
        dma_ops.reserve(std::min<std::size_t>(pack_plan.segments.size(), 256u));
        for (std::size_t copied = 0; copied < total_bytes;) {
            const std::size_t take_bytes = std::min(chunk_cap_bytes, total_bytes - copied);
            const std::size_t wrote_bytes =
                cursor.next_pack_ops(park_bounce_.data(), take_bytes, dma_ops);
            SEPPIA_CHECK(wrote_bytes == take_bytes, "invalid KV park segments");
            park_dma_.copy_async(dma_ops, stream);
            if (host_is_pinned) {
                CUDA_CHECK(cudaMemcpyAsync(host_dst + copied, park_bounce_.data(), wrote_bytes,
                                           cudaMemcpyDeviceToHost, stream));
            } else if (stage_ptr != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(stage_ptr, park_bounce_.data(), wrote_bytes,
                                           cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
                std::memcpy(host_dst + copied, stage_ptr, wrote_bytes);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(host_dst + copied, park_bounce_.data(), wrote_bytes,
                                           cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
            }
            copied += wrote_bytes;
        }
        return true;
    }

    bool snapshot_pages_to_bytes(std::span<const int32_t> page_ids,
                                 std::optional<nn::SlotRef> state_slot,
                                 std::vector<std::byte>& out_blob,
                                 std::size_t park_chunk_bytes) {
        models::StateBundle bundle{};
        if (!runtime_ ||
            !prepare_bundle(page_ids, state_slot, bundle,
                            "invalid StateBundle header in snapshot_pages_to_bytes")) {
            return false;
        }
        const std::size_t vram_bytes = bundle.vram_segments.total_bytes;
        const std::size_t host_bytes = bundle.host_mirror_bytes;
        const std::size_t total_bytes = bundle.total_bytes();
        if (vram_bytes == 0) {
            out_blob.resize(host_bytes);
            runtime_->pack_host_kv_pages(page_ids, 0, host_bytes, out_blob.data());
            return true;
        }
        return submit_park(bundle.vram_segments, park_chunk_bytes, [&](Stream aux) {
            out_blob.resize(total_bytes);
            if (!transfer_pages_d2h(bundle.vram_segments, 0, vram_bytes, out_blob.data(), false,
                                    aux)) {
                return false;
            }
            if (host_bytes > 0) {
                runtime_->pack_host_kv_pages(page_ids, 0, host_bytes,
                                             out_blob.data() + vram_bytes);
            }
            return true;
        });
    }

    bool park_pages(const tier::Entry& entry, std::span<const int32_t> page_ids,
                    std::optional<nn::SlotRef> state_slot, uint64_t protected_id,
                    uint64_t& out_store_id, std::size_t park_chunk_bytes) {
        models::StateBundle bundle{};
        if (!store_ || !runtime_ ||
            !prepare_bundle(page_ids, state_slot, bundle,
                            "invalid StateBundle header in park_pages")) {
            return false;
        }
        const std::size_t vram_bytes = bundle.vram_segments.total_bytes;
        const std::size_t total_bytes = bundle.total_bytes();
        auto write_combined = [&](std::size_t offset_bytes, std::size_t chunk_bytes,
                                  std::byte* host_dst, bool host_is_pinned, Stream stream) {
            std::size_t done = 0;
            if (offset_bytes < vram_bytes) {
                const std::size_t take_vram = std::min(chunk_bytes, vram_bytes - offset_bytes);
                if (!transfer_pages_d2h(bundle.vram_segments, offset_bytes, take_vram, host_dst,
                                        host_is_pinned, stream)) {
                    return false;
                }
                done += take_vram;
            }
            if (done < chunk_bytes) {
                const std::size_t host_off = (offset_bytes + done) - vram_bytes;
                runtime_->pack_host_kv_pages(page_ids, host_off, chunk_bytes - done,
                                             host_dst + done);
            }
            return true;
        };
        auto commit_park = [&](Stream aux) {
            const auto id =
                store_->park_chunked(entry, total_bytes, write_combined, aux, protected_id);
            if (!id) return false;
            out_store_id = *id;
            return true;
        };
        if (vram_bytes == 0) return commit_park(aux_park_stream_.get());
        return submit_park(bundle.vram_segments, park_chunk_bytes, commit_park);
    }

    bool restore_pages(uint64_t store_id, std::span<const int32_t> page_ids,
                       std::optional<nn::SlotRef> state_slot, CancelToken cancel,
                       std::size_t park_chunk_bytes) {
        models::StateBundle bundle{};
        if (!store_ || !runtime_ || cancel.is_requested() ||
            !prepare_bundle(page_ids, state_slot, bundle,
                            "invalid StateBundle header in restore_pages")) {
            return false;
        }
        const std::size_t vram_bytes = bundle.vram_segments.total_bytes;
        const std::size_t host_bytes = bundle.host_mirror_bytes;
        const std::size_t total_bytes = bundle.total_bytes();
        const std::size_t chunk_cap_bytes =
            vram_bytes > 0 ? park_capacity(vram_bytes, park_chunk_bytes) : 1;
        if (chunk_cap_bytes == 0) return false;
        const Stream aux = aux_park_stream_.get();
        cuda::SegmentCursor cursor(bundle.vram_segments.segments);
        std::vector<core::Copy> dma_ops;
        dma_ops.reserve(std::min<std::size_t>(bundle.vram_segments.segments.size(), 256u));
        std::size_t restored_pos = 0;
        bool host_pages_unpacked = false;
        auto read_chunk = [&](std::size_t offset_bytes, std::size_t chunk_bytes,
                              const std::byte* host_src, bool host_is_pinned, Stream stream) {
            if (cancel.is_requested()) return false;
            SEPPIA_CHECK(stream == aux && host_src && offset_bytes == restored_pos &&
                             chunk_bytes > 0 && chunk_bytes <= total_bytes - restored_pos,
                         "invalid KV restore chunk");
            std::size_t consumed = 0;
            if (offset_bytes < vram_bytes) {
                const std::size_t vram_chunk = std::min(chunk_bytes, vram_bytes - offset_bytes);
                auto* stage = host_is_pinned ? nullptr : pinned_stage(chunk_cap_bytes);
                for (std::size_t copied = 0; copied < vram_chunk;) {
                    if (cancel.is_requested()) return false;
                    const std::size_t take_bytes = std::min(chunk_cap_bytes, vram_chunk - copied);
                    const std::size_t unpacked =
                        cursor.next_unpack_ops(park_bounce_.data(), take_bytes, dma_ops);
                    SEPPIA_CHECK(unpacked == take_bytes, "invalid KV restore segments");
                    const std::byte* src = host_src + copied;
                    if (stage) {
                        std::memcpy(stage, src, take_bytes);
                        src = stage;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(park_bounce_.data(), src, take_bytes,
                                               cudaMemcpyHostToDevice, stream));
                    if (!host_is_pinned) cuda::sync_setup(stream);
                    park_dma_.copy_async(dma_ops, stream);
                    copied += take_bytes;
                }
                consumed += vram_chunk;
            }
            if (consumed < chunk_bytes) {
                const std::size_t host_off = (offset_bytes + consumed) - vram_bytes;
                host_pages_unpacked = true;
                runtime_->unpack_host_kv_pages(page_ids, host_off, chunk_bytes - consumed,
                                               host_src + consumed);
            }
            restored_pos += chunk_bytes;
            return !cancel.is_requested();
        };
        park_src_ready_ev_.record(runtime_->stream());
        park_src_ready_ev_.wait(aux);
        auto invalidate_scope = core::ScopeExit([&]() noexcept {
            if (!host_pages_unpacked || !runtime_) return;
            cuda::drain_teardown(aux);
            try {
                invalidate_restored_host_pages(*runtime_, page_ids);
            } catch (...) {
            }
        });
        bool restored = false;
        try {
            restored = store_->restore_chunked(store_id, total_bytes, read_chunk, aux, cancel,
                                               bundle.requires_host_visible_sync);
            if (restored && !cancel.is_requested()) {
                SEPPIA_CHECK(restored_pos == total_bytes &&
                                 (vram_bytes == 0 ||
                                  (cursor.done() && cursor.position() == vram_bytes)),
                             "incomplete KV restore");
                if (host_bytes > 0) {
                    invalidate_restored_host_pages(*runtime_, page_ids);
                    host_pages_unpacked = false;
                }
                if (state_slot.has_value()) {
                    (void)runtime_->restore_slot_state(*state_slot, {}, aux);
                }
            }
        } catch (...) {
            cuda::drain_teardown(aux);
            throw;
        }
        cuda::sync_setup(aux);
        park_read_pending_ = false;
        return restored && !cancel.is_requested();
    }

    void prepare_and_publish(const PlannedMemory& selection, const LoopConfig& loop_cfg,
                             std::unique_ptr<LoopDevice> loop_device,
                             std::chrono::steady_clock::time_point t_start) {
        const auto& resolved = selection.resolved;
        const auto& facts = selection.facts;
        const auto& plan = selection.plan;
        const auto& spec = plan.spec_plan.value();

        loop_ = std::make_unique<Loop>(*runtime_, drafter_.get(), store_.get(), loop_cfg,
                                       std::move(loop_device), suffix_pool_.get());

        auto& ledger = cuda::memory_ledger();
        ledger.refresh(cuda::observe_memory);
        ledger.verify();
        const auto observed = ledger.probe({mem::ResourceKind::device, device_index_});
        if (!observed || !observed->is_resolved) throw std::runtime_error("missing device budget");
        const std::size_t vram_total_bytes = observed->account.cap_bytes.value_or(facts.vram_bytes);
        const std::size_t vram_used_bytes = vram_total_bytes > observed->account.free_bytes
                                                ? vram_total_bytes - observed->account.free_bytes
                                                : 0;
        const auto process = cuda::process_usage_bytes(device_index_);
        selection.sources.revalidate();
        std::optional<std::size_t> cap;
        if (resolved.options.vram_budget_bytes) cap = resolved.options.vram_budget_bytes;
        log::info("engine: device=" + std::to_string(device_index_) + " vram_budget_bytes=" +
                  (cap ? std::to_string(*cap) : "unset") + " process_vram_bytes=" +
                  (process ? std::to_string(*process) : "unavailable") +
                  " observed_owned_bytes=" + std::to_string(observed->account.owned_bytes) +
                  " observed_pending_bytes=" + std::to_string(observed->account.pending_bytes));

        model_id_ = derive_model_id(runtime_->default_model_id(), runtime_->edit_plan().kind);
        const nn::BatchSpec bspec = runtime_->batch_spec();
        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        mem::Precision precision = resolved.profile.precision;
        precision.is_moe =
            runtime_->config().experts > 0 || !selection.footprint.moe_layers.empty();
        if (precision.is_moe) {
            if (!resolved_policy.w13_expert.empty()) {
                precision.w13_expert = resolved_policy.w13_expert[0];
            }
            if (!resolved_policy.w2_expert.empty()) {
                precision.w2_expert = resolved_policy.w2_expert[0];
            }
        }
        if (!resolved_policy.wproj.empty()) precision.dense = resolved_policy.wproj[0];
        precision.kv = kv_format_;

        LiveStats st{};
        st.model_id = model_id_;
        st.gpu_name = std::string(facts.name.data());
        st.gpu_pci_bus_id = std::string(facts.pci_bus_id.data());
        st.gpu_cc = facts.cc();
        st.gpu_has_sm120a = facts.has_block_scaled_mma;
        st.gpu_sms = facts.sms;
        st.mem_bw_gbps = facts.mem_bw_gbps;
        st.vram_used_bytes = vram_used_bytes;
        st.vram_total_bytes = vram_total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = mem::describe(precision);
        if (resolved_policy.head == weights::QuantFormat::exl3) {
            st.precision_name.append(" head=exl3");
        }
        st.dense_summary = weights::summarize(resolved_policy);
        mem::apply_residency(committed_plan_, selection.footprint);
        st.resident_layers = committed_plan_.resident_layers;
        st.total_layers = committed_plan_.total_layers;
        kv_page_bytes_ = bspec.kv_page_bytes;
        const int rt_chunk = runtime_->effective_prefill_chunk_tokens();
        effective_prefill_chunk_tokens_ =
            rt_chunk > 0 ? std::min(loop_cfg.prefill_chunk_tokens, rt_chunk)
                         : loop_cfg.prefill_chunk_tokens;
        st.embed_on_host = plan.is_embed_host;
        st.kv_format = kv_format_;
        st.kv_bytes = bspec.kv_page_bytes > 0
                          ? static_cast<std::size_t>(std::max(0, bspec.mapped_kv_pages)) *
                                bspec.kv_page_bytes
                          : runtime_->kv_bytes_for(runtime_->max_ctx_tokens());
        st.max_ctx_tokens = usable_max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = effective_prefill_chunk_tokens_;
        st.active_slots = 0;
        st.max_slots = bspec.max_slots;
        st.preemptions = 0;
        st.drafter = (drafter_ || suffix_pool_) ? planned_drafter_kind_ : spec::Kind::none;
        st.drafter_is_auto = spec.is_auto;
        st.drafter_label = spec.label;
        if (drafter_) {
            const spec::Caps dc = drafter_->caps();
            if (st.drafter_label.empty()) st.drafter_label = std::string(dc.name);
            st.drafter_workspace_bytes = dc.workspace_bytes;
        } else if (suffix_pool_) {
            if (st.drafter_label.empty()) st.drafter_label = "suffix";
        } else if (!drafter_off_reason_.empty()) {
            st.drafter_label = "off (" + drafter_off_reason_ + ")";
        }
        st.drafter_min_confidence = resolved.options.drafter.min_confidence;
        const models::KvMemoryStats kv_mem = runtime_->kv_memory_stats();
        st.kv_vmm_committed_bytes = kv_mem.committed_bytes;
        st.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
        st.kv_vmm_reservoir_bytes = kv_mem.reservoir_bytes;
        st.edit_kind = runtime_->edit_plan().kind;
        st.has_vision = runtime_->has_vision();
        st.pruned_unembed_active = runtime_->pruned_unembed_active();
        st.batch_size_max = std::max(1, bspec.max_slots);
        st.active_loras.reserve(resolved.options.loras.size());
        for (const LoraAdapterSpec& lora : resolved.options.loras) {
            st.active_loras.push_back(LoraAdapterInfo{
                .id = lora.id.empty() ? os::path_utf8(lora.path.stem()) : lora.id,
                .path_utf8 = os::path_utf8(lora.path),
                .strength = lora.strength,
                .mode = lora.mode,
            });
        }
        st.parking = store_ ? store_->stats() : tier::Stats{};
        if (auto* moe = runtime_->moe()) moe->refresh_stats();
        st.spill = runtime_->spill_stats();

        {
            std::lock_guard lock(stats_mu_);
            cached_stats_ = std::move(st);
        }
        refresh_vram_cache();
    }

  public:

    ~LiveEngine() noexcept override { cleanup(); }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return usable_max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    bool supports_logprobs() const noexcept override { return runtime_->supports_logprobs(); }
    int max_batch_slots() const noexcept override {
        return runtime_ ? runtime_->batch_spec().max_slots : 1;
    }
    int max_batch() const noexcept override { return max_batch_slots(); }
    bool set_max_batch_limit(int max_batch) noexcept override {
        return loop_ ? loop_->set_max_active_slots(max_batch) : (max_batch == 1);
    }
    bool is_healthy() const noexcept override {
        return !fatal_device_error_.load(std::memory_order_acquire) &&
               (!loop_ || loop_->is_healthy());
    }
    vision::GridSpec vision_grid() const noexcept override { return runtime_->vision_grid(); }
    bool supports_sliced_vision() const noexcept override {
        return runtime_ && runtime_->supports_sliced_vision();
    }
    int vision_tile_px() const noexcept override { return runtime_->vision_grid().tile_px; }

    std::size_t resident_vram_bytes() const noexcept override {
        std::lock_guard lock(stats_mu_);
        return parked_ ? 0 : cached_stats_.vram_used_bytes;
    }

    bool is_parked() const noexcept override {
        std::lock_guard lock(stats_mu_);
        return parked_;
    }

    bool can_sleep_to_ram() const noexcept override {
        return runtime_ != nullptr && runtime_->can_sleep_to_ram() && drafter_ == nullptr;
    }

    bool sleep_to_ram(std::size_t ram_floor_bytes) override {
        {
            std::lock_guard lock(stats_mu_);
            if (parked_) return true;
        }
        if (!runtime_ || !runtime_->can_sleep_to_ram()) {
            perf::state().note("ram_park_unsupported",
                               "model runtime does not support VMM RAM parking");
            return false;
        }
        if (drafter_ != nullptr) {
            perf::state().note("ram_park_unsupported",
                               "drafter does not support VMM RAM parking");
            return false;
        }
        cuda::DeviceScope guard(device_index_);
        if (loop_ && store_) (void)loop_->force_park_to_disk();
        if (loop_) loop_->clear_caches(tier::TierMask::l1_vram);
        if (aux_park_stream_.get() != nullptr) cuda::drain_teardown(aux_park_stream_.get());
        park_read_pending_ = false;
        cuda::drain_teardown(runtime_->stream());
        if (!runtime_->sleep_to_ram(ram_floor_bytes)) {
            perf::state().note("ram_park_unsupported",
                               "model runtime failed VMM RAM parking");
            return false;
        }
        {
            std::lock_guard lock(stats_mu_);
            parked_ = true;
        }
        refresh_vram_cache();
        return true;
    }

    bool wake_from_ram() override {
        {
            std::lock_guard lock(stats_mu_);
            if (!parked_) return true;
        }
        cuda::DeviceScope guard(device_index_);
        if (!runtime_ || !runtime_->wake_from_ram()) return false;
        {
            std::lock_guard lock(stats_mu_);
            parked_ = false;
        }
        refresh_vram_cache();
        return true;
    }

    void clear_caches(tier::TierMask mask = tier::TierMask::all) override {
        cuda::DeviceScope guard(device_index_);
        if (loop_) {
            loop_->clear_caches(mask);
        } else {
            if (aux_park_stream_.get() != nullptr) cuda::drain_teardown(aux_park_stream_.get());
            park_read_pending_ = false;
            if (runtime_) cuda::drain_teardown(runtime_->stream());
            if (tier::has_tier(mask, tier::TierMask::l1_vram)) {
                if (runtime_) runtime_->clear_caches();
                if (drafter_) drafter_->clear_caches();
            }
            if (store_ && (tier::has_tier(mask, tier::TierMask::l2_ram) ||
                           tier::has_tier(mask, tier::TierMask::l3_disk))) {
                store_->clear(mask);
            }
        }
        refresh_vram_cache();
    }

    std::size_t flush_kv_to_disk() override {
        cuda::DeviceScope guard(device_index_);
        const std::size_t parked = loop_ ? loop_->force_park_to_disk()
                                         : (store_ ? store_->flush_to_disk() : std::size_t{0});
        refresh_vram_cache();
        return parked;
    }

    static void apply_loop_stats(LiveStats& dst, const LoopStats& ls,
                                 std::size_t kv_page_bytes) noexcept {
        dst.active_slots = ls.active_slots;
        dst.max_slots = ls.max_slots;
        dst.batch_size_current = ls.active_slots;
        dst.batch_size_max = std::max(1, ls.max_slots);
        dst.used_ctx_tokens = ls.used_ctx_tokens;
        dst.preemptions = ls.preemptions;
        dst.parked_requests = ls.parked_requests;
        dst.live_prefill_tok_s = ls.live_prefill_tok_s;
        dst.live_decode_tok_s = ls.live_decode_tok_s;
        dst.live_spec_draft_k = ls.live_spec_draft_k;
        dst.live_spec_tokens_per_round = ls.live_spec_tokens_per_round;
        dst.moe_cache_live_slots = ls.moe_cache_live_slots;
        dst.moe_cache_max_slots = ls.moe_cache_max_slots;
        dst.moe_cache_direct_experts = ls.moe_cache_direct_experts;
        dst.moe_vram_used_bytes = ls.moe_vram_used_bytes;
        dst.spill.direct_experts = ls.moe_cache_direct_experts;
        dst.kv_mapped_pages = ls.kv.mapped_pages;
        dst.kv_reserved_pages = ls.kv.reserved_max_pages;
        if (kv_page_bytes > 0) {
            dst.kv_bytes = static_cast<std::size_t>(std::max(0, ls.kv.mapped_pages)) * kv_page_bytes;
        }
        if (ls.kv_vmm_reserved_bytes > 0) {
            dst.kv_vmm_committed_bytes = ls.kv_vmm_committed_bytes;
            dst.kv_vmm_reserved_bytes = ls.kv_vmm_reserved_bytes;
        }
        if (ls.kv_vmm_reserved_bytes > 0 || ls.kv_vmm_reservoir_bytes > 0) {
            dst.kv_vmm_reservoir_bytes = ls.kv_vmm_reservoir_bytes;
        }
    }

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (loop_) apply_loop_stats(out, loop_->stats(), kv_page_bytes_);
        if (runtime_) {
            const models::KvMemoryStats kv_mem = runtime_->kv_memory_stats();
            if (kv_mem.reserved_bytes > 0) {
                out.kv_vmm_committed_bytes = kv_mem.committed_bytes;
                out.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
            }
            out.kv_vmm_reservoir_bytes = kv_mem.reservoir_bytes;
        }
        const int live_chunk = runtime_ ? runtime_->effective_prefill_chunk_tokens() : 0;
        if (live_chunk > 0) {
            out.prefill_chunk_tokens = live_chunk;
        } else if (effective_prefill_chunk_tokens_ > 0) {
            out.prefill_chunk_tokens = effective_prefill_chunk_tokens_;
        }
        if (store_) out.parking = store_->stats();
        out.perf_gates = snapshot_perf_gates();
        return out;
    }

    MemoryMap memory_map() const override {
        const LiveStats stats = live_stats();
        const std::vector<LayerResidency> layers =
            loop_ ? loop_->layer_residency() : std::vector<LayerResidency>{};
        const HostMemInfo hmem = os::host_mem_info();
        const auto pin_lim = cuda::memory_ledger().probe({mem::ResourceKind::pin, 0});
        const uint64_t host_used =
            hmem.total_bytes > hmem.available_bytes ? (hmem.total_bytes - hmem.available_bytes) : 0;
        return make_memory_map(MemoryMapInput{
            .stats = &stats,
            .plan = &committed_plan_,
            .device_index = device_index_,
            .host_total_bytes = hmem.total_bytes,
            .host_used_bytes = host_used,
            .host_pin_cap_bytes =
                pin_lim && pin_lim->account.cap_bytes ? *pin_lim->account.cap_bytes : 0,
            .host_pinned_bytes = pin_lim ? pin_lim->account.owned_bytes : 0,
            .layer_residency = layers,
        });
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids, TokenStream& stream,
                           CancelToken cancel) override {
        perf::RequestScope perf_scope(&engine_perf_);
        const auto replays_before = engine_perf_.snapshot_replays();
        GenerateStats stats{};
        try {
            stats = loop_->generate(prompt, max_new_tokens, sampling, stop_ids, stream, cancel);
        } catch (const DeviceError& e) {
            if (e.is_fatal()) fatal_device_error_.store(true, std::memory_order_release);
            throw;
        }
        engine_perf_.sync_request_scope(perf_scope, replays_before);
        engine_perf_.drain_worker_notes(perf_scope);
        finalize_request_metrics(perf_scope, stats);
        return stats;
    }

    WarmStats warm_prefix(std::span<const int32_t> prefix) override {
        WarmStats out = loop_->warm_prefix(prefix, 0);
        out.fingerprint = fingerprint_;
        if (store_) out.parking = store_->stats();
        refresh_vram_cache();
        return out;
    }

  private:
    int usable_max_ctx_tokens() const noexcept {
        if (!runtime_) return 0;
        try {
            const nn::BatchSpec bspec = runtime_->batch_spec();
            const int reserved_pages = loop_ ? loop_->kv_pool().config().reserved_max_pages
                                             : std::max(1, bspec.max_kv_pages);
            const int page_tokens = loop_ ? loop_->kv_pool().config().page_tokens
                                          : (bspec.page_tokens > 0 ? bspec.page_tokens : 16);
            const int max_prompt =
                max_prompt_tokens(runtime_->max_ctx_tokens(), reserved_pages, page_tokens,
                                  runtime_->kv_format(), bspec.checkpoint_slots > 0);
            return max_prompt > 0 ? (max_prompt + 1) : runtime_->max_ctx_tokens();
        } catch (...) {
            return 0;
        }
    }

    void prepare_worker(const mem::PoolConfig& pool, std::size_t vram_floor,
                        bool use_graphs, std::size_t* runtime_graphs_bytes_out = nullptr) {
        kernels::blas::prewarm(device_index_, runtime_->stream());
        const nn::BatchSpec bspec = runtime_->batch_spec();
        {
            const int page_tokens = bspec.page_tokens;
            const int pages = math::ceil_div(pool.prefill_chunk_tokens, page_tokens);
            if (pages > bspec.mapped_kv_pages) {
                throw std::logic_error("selected prefill chunk exceeds initial mapping");
            }
            std::vector<int32_t> warm_pages(static_cast<std::size_t>(pages));
            std::iota(warm_pages.begin(), warm_pages.end(), 0);
            std::vector<int32_t> warm_tokens(static_cast<std::size_t>(pool.prefill_chunk_tokens));
            perf::RequestScope warm_scope(nullptr, false);
            auto prepare = [&](int count) {
                const auto ids = std::span(warm_pages).first(
                    static_cast<std::size_t>(math::ceil_div(count, page_tokens)));
                runtime_->set_slot_pages(0, ids);
                (void)runtime_->prefill(
                    models::PrefillRequest{
                        .tokens = std::span(warm_tokens).first(static_cast<std::size_t>(count)),
                        .start_pos = 0,
                        .record_taps = drafter_ != nullptr,
                        .slot_id = 0,
                        .page_ids = ids,
                        .total_seq_tokens = count,
                        .wants_logits = true,
                    },
                    drafter_.get());
                runtime_->reset_slot(0);
                if (drafter_) {
                    drafter_->reset(runtime_->stream());
                    if (spec::BatchDrafter* bd = drafter_->batch(); bd != nullptr) {
                        bd->reset_slot(0, runtime_->stream());
                    }
                }
                if (suffix_pool_) suffix_pool_->reset_slot(0);
                runtime_->set_slot_pages(0, {});
                cuda::sync_setup(runtime_->stream());
            };
            prepare(pool.prefill_chunk_tokens);
            if (pool.prefill_chunk_tokens > 1) prepare(1);
        }
        std::vector<int> warm_slot_buckets;
        for (int bucket : mem::k_slot_buckets) {
            const int slots = std::min(bucket, pool.max_slots);
            warm_slot_buckets.push_back(slots);
            if (!use_graphs) {
                models::prepare_batch(*runtime_, {.slots = slots, .rows = slots, .allow_graph = false});
            }
            if (slots == pool.max_slots) break;
        }
        if (use_graphs) {
            const int max_verify_rows =
                mem::floor_verify_bucket_rows(pool.max_spec_verify_rows);
            if (drafter_ != nullptr && drafter_->batch() != nullptr && pool.neural_slots > 0 &&
                max_verify_rows > 1) {
                for (int count : {4, 3, 2, 1, 8}) {
                    if (count > pool.neural_slots) continue;
                    const int eff_cap = spec::effective_verify_row_cap(
                        count, max_verify_rows, bspec.has_offloaded_experts);
                    const int neural_cap = (count >= 5) ? std::min(eff_cap, 32) : eff_cap;
                    if (neural_cap <= count) continue;
                    const std::array<int, 1> one_slot{count};
                    drafter_->batch()->warm_slots(one_slot, neural_cap, runtime_->stream(),
                                                  vram_floor);
                }
            }
            std::size_t pre_runtime_graphs_used = 0;
            const auto sample_used = [&]() -> std::size_t {
                cuda::sync_setup(runtime_->stream());
                cuda::trim_device_mem_pools(runtime_->stream());
                auto& charges = cuda::memory_ledger();
                charges.refresh(cuda::observe_memory);
                const auto dev = charges.probe({mem::ResourceKind::device, device_index_});
                return dev ? std::max(dev->account.owned_bytes,
                                      dev->account.observed_used_bytes)
                           : std::size_t{0};
            };
            if (runtime_graphs_bytes_out != nullptr) pre_runtime_graphs_used = sample_used();
            const spec::WarmVerifyCaps verify_caps = spec::plan_warm_verify_caps(
                pool.max_slots, max_verify_rows, bspec.has_offloaded_experts);
            auto build_verify_buckets = [](int cap) {
                std::vector<int> out;
                for (int rows : mem::k_verify_bucket_rows) {
                    if (rows > 1 && rows <= cap) out.push_back(rows);
                }
                return out;
            };
            const std::vector<int> solo_verify_buckets =
                build_verify_buckets(verify_caps.solo_rows);
            if (verify_caps.solo_rows != verify_caps.batch_rows &&
                warm_slot_buckets.size() > 1) {
                const std::array<int, 1> solo_slot{1};
                runtime_->warm_graphs(solo_slot, solo_verify_buckets, vram_floor);
                std::vector<int> batch_slot_buckets;
                batch_slot_buckets.reserve(warm_slot_buckets.size());
                for (int slots : warm_slot_buckets) {
                    if (slots > 1) batch_slot_buckets.push_back(slots);
                }
                const std::vector<int> batch_verify_buckets =
                    build_verify_buckets(verify_caps.batch_rows);
                runtime_->warm_graphs(batch_slot_buckets, batch_verify_buckets, vram_floor);
            } else {
                runtime_->warm_graphs(warm_slot_buckets, solo_verify_buckets, vram_floor);
            }
            if (runtime_graphs_bytes_out != nullptr) {
                *runtime_graphs_bytes_out = mem::sat_sub(sample_used(), pre_runtime_graphs_used);
            }
        }
    }

    PerfGates snapshot_perf_gates() const {
        PerfGates g{};
        g.decode_graph = engine_perf_.decode_graph().format();
        g.spec_graph = engine_perf_.spec_graph().format();
        g.mega_graph = engine_perf_.mega_graph().format();
        g.wide_suffix = engine_perf_.wide_suffix().format();
        g.batch_tree = engine_perf_.batch_tree().format();
        g.l2_hints = engine_perf_.l2_hints().format();
        g.l2_persist = engine_perf_.l2_persist().format();
        g.prefill_gemm_pin = engine_perf_.prefill_gemm_pin().format();
        g.sliding_l2_split = engine_perf_.sliding_l2_split().format();
        g.moe_mma = engine_perf_.moe_mma().format();
        g.live_graph_inst_count =
            engine_perf_.live_graph_instantiations.load(std::memory_order_relaxed);
        g.fallback_notes = engine_perf_.snapshot_fallbacks();
        return g;
    }

    void refresh_vram_cache() noexcept {
        try {
            const mem::Resource target{mem::ResourceKind::device, device_index_};
            const mem::Limit limit =
                cuda::memory_ledger().probe(target).value_or(mem::Limit{target, {}});
            const auto reading = cuda::observe_memory(limit);
            if (!reading || !reading->cap_bytes || *reading->cap_bytes == 0) return;
            const std::size_t total_bytes = *reading->cap_bytes;
            const models::KvMemoryStats kv_mem =
                runtime_ ? runtime_->kv_memory_stats() : models::KvMemoryStats{};
            const std::size_t draft_ws = drafter_ ? drafter_->caps().workspace_bytes : 0;
            std::lock_guard lock(stats_mu_);
            cached_stats_.vram_used_bytes =
                total_bytes > reading->free_bytes ? total_bytes - reading->free_bytes : 0;
            cached_stats_.vram_total_bytes = total_bytes;
            cached_stats_.drafter_workspace_bytes = draft_ws;
            if (loop_) apply_loop_stats(cached_stats_, loop_->stats(), kv_page_bytes_);
            if (runtime_) {
                cached_stats_.kv_vmm_committed_bytes = kv_mem.committed_bytes;
                cached_stats_.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
                cached_stats_.kv_vmm_reservoir_bytes = kv_mem.reservoir_bytes;
            }
            if (store_) cached_stats_.parking = store_->stats();
            if (runtime_) {
                cached_stats_.spill = runtime_->spill_stats();
                cached_stats_.pruned_unembed_active = runtime_->pruned_unembed_active();
                const auto kv_res = runtime_->kv_resident_stats();
                cached_stats_.kv_resident_active = kv_res.is_active;
                cached_stats_.kv_resident_pages = kv_res.resident_pages;
                cached_stats_.kv_resident_hit_pct = kv_res.hit_pct;
            }
        } catch (...) {
        }
    }

    void finalize_request_metrics(const perf::RequestScope& perf_scope, const GenerateStats& stats) {
        refresh_vram_cache();
        std::size_t vram_used_bytes = 0;
        std::size_t vram_total_bytes = 0;
        SpillStats spill{};
        bool kv_res_active = false;
        int kv_res_pages = 0;
        double kv_res_hit_pct = 0.0;
        {
            std::lock_guard lock(stats_mu_);
            cached_stats_.last_request = stats;
            vram_used_bytes = cached_stats_.vram_used_bytes;
            vram_total_bytes = cached_stats_.vram_total_bytes;
            spill = cached_stats_.spill;
            kv_res_active = cached_stats_.kv_resident_active;
            kv_res_pages = cached_stats_.kv_resident_pages;
            kv_res_hit_pct = cached_stats_.kv_resident_hit_pct;
        }
        perf::emit(perf_scope, perf::Summary{
            .kv_format = kv::name_of(kv_format_),
            .reuse_mode = name_of(stats.reuse),
            .prompt_tokens = stats.prompt_tokens,
            .reused_tokens = stats.reused_tokens,
            .generated_tokens = stats.generated_tokens,
            .spec_rounds = stats.spec_rounds,
            .spec_accepted_tokens = stats.spec_accepted_tokens,
            .spec_cal = stats.spec_cal,
            .prefill_s = stats.prefill_s,
            .decode_s = stats.decode_s,
            .ttft_s = stats.ttft_s,
            .vram_used_bytes = vram_used_bytes,
            .vram_total_bytes = vram_total_bytes,
            .has_spill = spill.is_active,
            .spill_mode = name_of(spill.mode),
            .spill_hit_pct = spill.hit_pct,
            .spill_cpu_misses = spill.cpu_misses,
            .spill_promotions = spill.promotions,
            .spill_crossover_tokens = spill.crossover_tokens,
            .has_kv_resident = kv_res_active,
            .kv_resident_pages = kv_res_pages,
            .kv_resident_hit_pct = kv_res_hit_pct,
        });
    }

    std::string model_id_;
    std::string drafter_off_reason_;
    std::size_t kv_page_bytes_ = 0;
    int effective_prefill_chunk_tokens_ = 0;
    mem::MemoryPlan committed_plan_{};
    kv::Format kv_format_ = kv::Format::int8;
    tier::Fingerprint fingerprint_{};
    perf::Metrics engine_perf_{};
    std::unique_ptr<perf::RequestScope> worker_perf_scope_;
    std::unique_ptr<mem::CeilingScope> budget_;
    std::unique_ptr<models::Model> runtime_;
    std::unique_ptr<spec::Drafter> drafter_;
    std::unique_ptr<spec::SuffixPool> suffix_pool_;
    spec::Kind planned_drafter_kind_ = spec::Kind::none;
    std::unique_ptr<tier::Store> store_;
    cuda::OwnedStream aux_park_stream_;
    cuda::Event park_src_ready_ev_;
    cuda::Event park_read_done_ev_;
    bool park_read_pending_ = false;
    cuda::DmaBatch park_dma_;
    cuda::DeviceBuffer park_bounce_;
    cuda::PinnedHost park_pinned_stage_;

    mutable std::mutex stats_mu_;
    LiveStats cached_stats_{};
    bool parked_ = false;
    std::atomic<bool> fatal_device_error_{false};

    std::unique_ptr<Loop> loop_;
};

template <typename PlanFn, typename OpenFn, typename OnExhaustedFn>
auto retry_on_pressure(PlanFn&& plan_fn, OpenFn&& open_fn, OnExhaustedFn&& on_exhausted) {
    std::vector<mem::Pressure> history;
    std::exception_ptr failure;
    std::string adjustment;
    for (;;) {
        auto candidate = plan_fn(std::span<const mem::Pressure>(history));
        if (!candidate.is_feasible) {
            if (failure) std::rethrow_exception(failure);
            throw std::runtime_error("open_engine: " + candidate.reject_reason);
        }
        auto phase = mem::Phase::load;
        try {
            return open_fn(candidate, adjustment, phase);
        } catch (const mem::Exhausted& e) {
            failure = std::current_exception();
            on_exhausted();
            const auto constraint = mem::record_pressure(
                candidate.observed, candidate.selected, phase, 0, e.resource, e.shortfall_bytes,
                e.is_ownership, e.demand_bytes);
            if (!constraint) throw;
            const auto& id = constraint->attempted;
            if (std::ranges::any_of(history, [&](const auto& previous) {
                    return previous.attempted.path == id.path &&
                           previous.attempted.preparation == id.preparation;
                })) {
                throw;
            }
            history.push_back(*constraint);
            adjustment = std::string(phase == mem::Phase::load ? "load" : "prepare") +
                         " pressure resource=" + std::to_string(static_cast<int>(e.resource.kind)) +
                         " id=" + std::to_string(e.resource.id) +
                         " path=" + std::to_string(id.path.policy_index) + ":" +
                         std::to_string(id.path.format_rank) + " shape=" +
                         std::to_string(id.preparation.ctx_tokens) + "/" +
                         std::to_string(id.preparation.max_slots) + "/" +
                         std::to_string(id.preparation.checkpoint_slots) +
                         " demand_bytes=" + std::to_string(e.demand_bytes) +
                         " projected_bytes=" + std::to_string(constraint->demand_bytes) +
                         " shortfall_bytes=" +
                         (e.shortfall_bytes ? std::to_string(*e.shortfall_bytes) : "unknown");
        }
    }
}

}  // namespace

}  // namespace seppia::engine

namespace seppia {

std::unique_ptr<Engine> open_engine(const Options& options) {
    engine::validate_options(options);
    cuda::DeviceScope guard(options.device_index);
    std::optional<engine::Sources> sources;
    struct Candidate {
        engine::PlannedMemory result;
        bool is_feasible = false;
        std::string reject_reason;
        mem::Snapshot observed{};
        mem::Choice selected{};
    };
    return engine::retry_on_pressure(
        [&](std::span<const mem::Pressure> history) {
            auto selected = engine::plan_engine_memory(options, true, history);
            Candidate candidate{
                .result = std::move(selected),
            };
            candidate.is_feasible = candidate.result.plan.is_feasible;
            candidate.reject_reason = candidate.result.plan.reject_reason;
            candidate.observed = candidate.result.plan.observed;
            candidate.selected = candidate.result.plan.selected;
            return candidate;
        },
        [&](Candidate& candidate, const std::string& adjustment, mem::Phase& phase) {
            if (!sources) sources = candidate.result.sources;
            sources->revalidate();
            if (sources->id() != candidate.result.sources.id()) {
                throw std::runtime_error("engine sources changed during preparation");
            }
            if (!adjustment.empty()) log::info("engine: " + adjustment);
            candidate.result.plan.adjustment = adjustment;
            return std::make_unique<engine::LiveEngine>(options, candidate.result, phase);
        },
        [&] {
            auto& ledger = cuda::memory_ledger();
            ledger.refresh(cuda::observe_memory);
            if (!ledger.snapshot().healthy) {
                throw std::runtime_error("memory backing lost during cleanup");
            }
            if (sources) sources->revalidate();
        });
}

}  // namespace seppia
