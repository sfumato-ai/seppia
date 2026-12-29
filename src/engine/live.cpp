#include "engine/live.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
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
#include "models/common/sampler.h"
#include "nn/embedding.h"
#include "seppia/engine.h"
#include "seppia/mem.h"
#include "spec/dflash2/config.h"
#include "spec/gate.h"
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

class CallbackTokenStream final : public TokenStream {
  public:
    CallbackTokenStream(
        const std::function<bool(std::span<const int32_t>)>& on_tokens_fn,
        const std::function<void(int, int)>& on_prefill_fn,
        const std::function<void(std::span<const TokenLogprob>)>& on_logprobs_fn,
        const std::function<void(int, int)>& on_progress_fn) noexcept
        : on_tokens_(on_tokens_fn),
          on_prefill_(on_prefill_fn),
          on_logprobs_(on_logprobs_fn),
          on_progress_(on_progress_fn) {}

    bool on_tokens(std::span<const int32_t> tokens) override {
        return !on_tokens_ || on_tokens_(tokens);
    }
    void on_prefill(int reused, int created) override {
        if (on_prefill_) on_prefill_(reused, created);
    }
    void on_token_logprobs(std::span<const TokenLogprob> logprobs) override {
        if (on_logprobs_) on_logprobs_(logprobs);
    }
    void on_prefill_progress(int done, int total) override {
        if (on_progress_) on_progress_(done, total);
    }

  private:
    const std::function<bool(std::span<const int32_t>)>& on_tokens_;
    const std::function<void(int, int)>& on_prefill_;
    const std::function<void(std::span<const TokenLogprob>)>& on_logprobs_;
    const std::function<void(int, int)>& on_progress_;
};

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
            std::size_t primary_vram_bytes = 0;
            int expected_warm_graph_count = 0;
            bool is_auto_ctx = false;
            std::size_t vmm_granularity_bytes = 0;
            std::size_t park_chunk_bytes = 0;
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
        budget_ = std::make_unique<mem::Budget>(ledger, std::move(ceilings));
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

        const draft::SharedWeights shared_weights = runtime_->shared_drafter_weights();
        const DrafterResolution drafter_res = validate_runtime_drafter(
            selection, runtime_->has_native_mtp(), shared_weights.embed.data != nullptr);
        const draft::Kind drafter_kind = drafter_res.kind;
        draft::Settings draft_settings = resolved.options.drafter;
        const int draft_ctx = plan.fitted_ctx_tokens;
        if (drafter_kind != draft::Kind::none && !draft_settings.placement) {
            auto& reserve = draft_settings.vram_reserve_bytes;
            reserve = cfg.vram_floor_bytes;
            if (!cfg.kv_grow) reserve = mem::sat_add(reserve, runtime_->kv_bytes_for(draft_ctx));
        }

        if (selection.reduced_draft_format && drafter_kind != draft::Kind::none) {
            const std::string note_msg =
                "auto-selected " + std::string(weights::name_of(draft_settings.weight_format)) +
                " drafter weights for VRAM budget";
            perf::state().note("dflash2_auto_quant", note_msg.c_str());
            log::info("dflash2: " + note_msg);
        }
        if (drafter_kind != draft::Kind::none) {
            log::progress("load", "done=0 total=0 label=" +
                                      std::string(draft::name_of(drafter_kind)) + " drafter");
        }
        if (drafter_res.uses_native_loader(selection.has_dflash2_path)) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings, draft_ctx);
        } else if (drafter_kind != draft::Kind::none) {
            drafter_ = draft::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, draft_ctx, runtime_->stream());
        }
        drafter_off_reason_ = drafter_res.off_reason;
        if (drafter_ && drafter_->kind() != drafter_kind) {
            throw std::runtime_error("loaded drafter differs from the planned kind");
        }
        if (drafter_kind != draft::Kind::none && !drafter_) {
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
        bind_pool(*runtime_, drafter_.get(), pool);
        log::info("engine: batch pool slots=" + std::to_string(pool.max_slots) +
                  " ckpt=" + std::to_string(pool.checkpoint_slots) +
                  " verify_rows=" + std::to_string(pool.max_spec_verify_rows) +
                  " neural=" + std::to_string(pool.neural_slots) +
                  " suffix=" + std::to_string(pool.suffix_slots) +
                  " kv_pages=" + std::to_string(pool.initial_kv_pages) + "/" +
                  std::to_string(pool.reserved_kv_pages) +
                  " prefill_chunk_tokens=" + std::to_string(pool.prefill_chunk_tokens));
        if (resolved.options.checkpoint_slots.value_or(0) > pool.checkpoint_slots) {
            perf::state().note_engine("checkpoint_slots_clamped",
                resolved.options.cache_isolation == tier::CacheIsolation::off
                    ? "checkpoint slots disabled by cache isolation"
                    : "checkpoint slots limited by runtime capacity or available VRAM");
        }
        const models::BatchSpec bspec = runtime_->batch_spec();
        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        kv_format_ = runtime_->kv_format();

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->fingerprint_hash() : 0;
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
        loop_cfg.is_wddm = selection.facts.is_wddm;
        loop_cfg.cache_isolation = resolved.options.cache_isolation;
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
            park_bounce_ = cuda::DeviceBuffer(park_chunk_bytes);
            if (auto stage = cuda::try_pin(park_chunk_bytes)) {
                park_pinned_stage_ = std::move(*stage);
            } else {
                perf::state().note("kv_park_pageable_stage",
                                   "KV park chunk staging fell back to pageable host RAM");
            }
        }

        return std::make_unique<CudaLoopDevice>(
            *this, CudaLoopDevice::StartupParams{
                       .vram_floor = vram_floor,
                       .steady_vram_floor = steady_vram_floor,
                       .use_graphs = cfg.use_cuda_graphs,
                       .budget_cap = resolved.options.vram_budget_bytes,
                       .explicit_reserve_bytes = resolved.options.vram_reserve_bytes,
                       .is_wddm = selection.facts.is_wddm,
                       .primary_vram_bytes = selection.facts.vram_bytes,
                       .expected_warm_graph_count = selection.footprint.expected_warm_graph_count,
                       .is_auto_ctx = is_auto_ctx,
                       .vmm_granularity_bytes = vmm_granularity_bytes,
                       .park_chunk_bytes = park_chunk_bytes,
                   });
    }

    void handle_worker_start(WorkerRole role, const CudaLoopDevice::StartupParams& params) {
        cuda::bind_thread_device(device_index_);
        if (role == WorkerRole::parking) return;
        auto scope = std::make_unique<perf::RequestScope>(&engine_perf_, true);
        static std::atomic<uint64_t> next_generation{1};
        const auto generation = next_generation.fetch_add(1, std::memory_order_relaxed);
        auto* cache = runtime_->expert_cache();
        std::size_t bound_used_bytes = 0;
        std::size_t protected_used_bytes = 0;
        const auto observe = [&](std::string_view stage, std::size_t* used_out = nullptr) {
            cuda::sync_setup(runtime_->stream());
            validate_bound_pool(*runtime_, drafter_.get(), committed_plan_.pool);
            auto& charges = cuda::memory_ledger();
            charges.refresh(cuda::observe_memory);
            charges.verify();
            const auto device = charges.probe({mem::ResourceKind::device, device_index_});
            if (!device || !device->is_resolved) {
                throw std::runtime_error("missing device budget");
            }
            if (used_out != nullptr) {
                *used_out = std::max(device->account.owned_bytes,
                                     device->account.observed_used_bytes);
            }
            if (cache) cache->report(committed_plan_.expert_layers);
            auto arenas = runtime_->working_arenas();
            if (park_bounce_) arenas.push_back({park_bounce_.data(), park_bounce_.bytes()});
            log::info("engine: layout_v1 " +
                      mem::format_layout(committed_plan_, stage, generation, arenas,
                                         device->account));
            return arenas;
        };
        observe("bound", &bound_used_bytes);
        prepare_worker(committed_plan_.pool, params.vram_floor, params.use_graphs);
        cuda::trim_device_mem_pools(runtime_->stream());
        const auto base = observe("protected", &protected_used_bytes);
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
                budget_ = std::make_unique<mem::Budget>(charges, std::move(steady_ceilings));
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
                mem::sat_sub(protected_used_bytes, bound_used_bytes));
            int extra_resident_verify_pairs = 0;
            if (params.use_graphs && drafter_ != nullptr && committed_plan_.pool.max_slots > 1) {
                const int max_verify_rows =
                    models::floor_verify_bucket_rows(committed_plan_.pool.max_spec_verify_rows);
                const spec::WarmVerifyCaps off_caps = spec::plan_warm_verify_caps(
                    committed_plan_.pool.max_slots, max_verify_rows, true);
                const spec::WarmVerifyCaps res_caps = spec::plan_warm_verify_caps(
                    committed_plan_.pool.max_slots, max_verify_rows, false);
                for (int bucket : models::k_slot_buckets) {
                    const int slots = std::min(bucket, committed_plan_.pool.max_slots);
                    if (slots > 1) {
                        for (int rows : models::k_verify_bucket_rows) {
                            if (rows > off_caps.batch_rows && rows <= res_caps.batch_rows &&
                                rows <= slots * kernels::control::k_max_decode_m) {
                                ++extra_resident_verify_pairs;
                            }
                        }
                    }
                    if (slots == committed_plan_.pool.max_slots) break;
                }
            }
            const models::StartupElasticFillPlan fill_plan = models::plan_startup_elastic_fill(
                models::StartupElasticFillInput{
                    .use_cuda_graphs = params.use_graphs,
                    .can_become_direct = cache->can_become_direct(),
                    .num_layers = runtime_->config().num_layers,
                    .has_drafter = drafter_ != nullptr,
                    .pool = committed_plan_.pool,
                    .expected_warm_graph_count = params.expected_warm_graph_count,
                    .graph_pool_bytes = graph_pool_bytes,
                    .spent_graph_bytes = spent_graph_bytes,
                    .extra_resident_verify_pairs = extra_resident_verify_pairs,
                    .bytes_to_full_direct =
                        cache->can_become_direct() ? cache->bytes_to_full_direct()
                                                   : std::size_t{0},
                    .steady_primary_floor_bytes = steady_primary_floor,
                    .cur_free_bytes = cur_free,
                    .cur_owned_bytes = cur_owned,
                    .budget_cap_bytes = cap,
                });
            cache->runtime_headroom_bytes = mem::k_min_safety_bytes;
            if (fill_plan.should_fill) {
                const bool was_offloaded_before_fill =
                    runtime_->batch_spec().has_offloaded_experts;
                bool prepared_after_fill = false;
                auto fill_budget = std::make_unique<mem::Budget>(
                    charges,
                    std::vector<mem::Ceiling>{
                        {{mem::ResourceKind::device, device_index_},
                         fill_plan.fill_ceilings.floor_bytes,
                         fill_plan.fill_ceilings.cap_bytes}});
                cache->fill(
                    device_index_, runtime_->stream(),
                    [&](bool direct, bool trim_inactive) {
                        if (direct) fill_budget.reset();
                        runtime_->bind_expert_dispatch(direct, trim_inactive);
                        prepare_worker(committed_plan_.pool, steady_primary_floor,
                                       params.use_graphs);
                        if (direct) prepared_after_fill = true;
                        if (!direct && !fill_budget) {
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
                            const models::ElasticFillCeilings retry_ceilings =
                                models::compute_elastic_fill_ceilings(
                                    steady_primary_floor, params.budget_cap, retry_free,
                                    retry_owned, mem::k_min_safety_bytes);
                            fill_budget = std::make_unique<mem::Budget>(
                                charges,
                                std::vector<mem::Ceiling>{
                                    {{mem::ResourceKind::device, device_index_},
                                     retry_ceilings.floor_bytes, retry_ceilings.cap_bytes}});
                        }
                    },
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
                const auto pin_after = charges.probe({mem::ResourceKind::pin, 0});
                const std::size_t free_vram =
                    dev_after ? dev_after->account.free_bytes : std::size_t{0};
                const std::size_t obs_used =
                    dev_after ? std::max(dev_after->account.owned_bytes,
                                         dev_after->account.observed_used_bytes)
                              : std::size_t{0};
                const std::size_t ram_headroom =
                    cuda::available_ram_above_floor(mem::k_min_host_headroom_bytes);
                const std::size_t pin_headroom =
                    (pin_after && pin_after->account.cap_bytes)
                        ? mem::sat_sub(*pin_after->account.cap_bytes,
                                       pin_after->account.owned_bytes)
                        : ram_headroom;
                const int provable_max_pages = mem::reconcile_pages(mem::ReconcileInput{
                    .planned_reserved_pages = committed_plan_.pool.reserved_kv_pages,
                    .initial_mapped_pages = committed_plan_.pool.initial_kv_pages,
                    .free_vram_bytes = free_vram,
                    .steady_floor_bytes = steady_primary_floor,
                    .cap_bytes = cap,
                    .observed_used_bytes = obs_used,
                    .vmm_granularity_bytes = params.vmm_granularity_bytes,
                    .elastic_reclaimable_bytes = committed_plan_.kv_elastic_reclaimable_bytes,
                    .kv_layout = committed_plan_.kv_layout,
                    .uses_kv_resident = committed_plan_.uses_kv_resident(),
                    .host_pin_headroom_bytes = pin_headroom,
                    .host_ram_headroom_bytes = ram_headroom,
                    .host_page_bytes = os::page_size_bytes(),
                    .is_auto_ctx = true,
                });
                if (provable_max_pages < committed_plan_.pool.reserved_kv_pages) {
                    const int pt = std::max(1, runtime_->batch_spec().page_tokens);
                    const int tail_pages = kv::checkpoint_tail_pages(
                        runtime_->kv_format(), committed_plan_.pool.checkpoint_slots > 0, pt);
                    const int usable_pages = std::max(1, provable_max_pages - tail_pages);
                    const int new_ctx = usable_pages * pt;
                    runtime_->clamp_max_ctx_tokens(new_ctx);
                    committed_plan_.pool.reserved_kv_pages = provable_max_pages;
                    committed_plan_.pool.checkpoint_tail_pages =
                        std::min(tail_pages, provable_max_pages - usable_pages);
                    committed_plan_.pool.ctx_tokens = new_ctx;
                    committed_plan_.kv_reserved_pages = provable_max_pages;
                    committed_plan_.fitted_ctx_tokens = new_ctx;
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
        refresh_vram_cache();
        worker_perf_scope_ = std::move(scope);
    }

    std::size_t park_capacity(std::size_t need, std::size_t park_chunk_bytes) {
        if (!park_bounce_ && store_ && park_chunk_bytes > 0) {
            try {
                const std::size_t lazy_chunk = std::min(park_chunk_bytes, std::size_t{16} << 20);
                park_bounce_ = cuda::DeviceBuffer(lazy_chunk);
                if (!park_pinned_stage_) {
                    if (auto stage = cuda::try_pin(lazy_chunk)) {
                        park_pinned_stage_ = std::move(*stage);
                    } else {
                        perf::state().note(
                            "kv_park_pageable_stage",
                            "KV park chunk staging fell back to pageable host RAM");
                    }
                }
            } catch (const mem::Exhausted&) {
                return std::size_t{0};
            }
        }
        return std::min(park_bounce_.bytes(), need);
    }

    std::byte* pinned_stage(std::size_t need) noexcept {
        return park_pinned_stage_.bytes() >= need ? park_pinned_stage_.data() : nullptr;
    }

    template <class SubmitFn>
    bool submit_park(const cuda::PackPlan& pack_plan, std::size_t park_chunk_bytes,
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

    bool transfer_pages_d2h(const cuda::PackPlan& pack_plan, std::size_t offset_bytes,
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
        std::vector<dma::Copy> dma_ops;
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
                                 std::optional<models::SlotRef> state_slot,
                                 std::vector<std::byte>& out_blob,
                                 std::size_t park_chunk_bytes) {
        if (!runtime_) return false;
        runtime_->prepare_transfer(runtime_->stream(), state_slot);
        models::StateBundle bundle{};
        if (!runtime_->describe_state_bundle(page_ids, state_slot, bundle)) return false;
        SEPPIA_CHECK(bundle.family_magic != 0u && bundle.schema_version >= 1u,
                     "invalid StateBundle header in snapshot_pages_to_bytes");
        const std::size_t vram_bytes = bundle.vram_segments.total_bytes;
        const std::size_t host_bytes = bundle.host_mirror_bytes;
        const std::size_t total_bytes = bundle.total_bytes();
        if (total_bytes == 0) return false;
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
                    std::optional<models::SlotRef> state_slot, uint64_t protected_id,
                    uint64_t& out_store_id, std::size_t park_chunk_bytes) {
        if (!store_ || !runtime_) return false;
        runtime_->prepare_transfer(runtime_->stream(), state_slot);
        models::StateBundle bundle{};
        if (!runtime_->describe_state_bundle(page_ids, state_slot, bundle)) return false;
        SEPPIA_CHECK(bundle.family_magic != 0u && bundle.schema_version >= 1u,
                     "invalid StateBundle header in park_pages");
        const std::size_t vram_bytes = bundle.vram_segments.total_bytes;
        const std::size_t total_bytes = bundle.total_bytes();
        if (total_bytes == 0) return false;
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
                const std::size_t take_host = chunk_bytes - done;
                runtime_->pack_host_kv_pages(page_ids, host_off, take_host, host_dst + done);
            }
            return true;
        };
        if (vram_bytes == 0) {
            const auto id = store_->park_chunked(entry, total_bytes, write_combined,
                                                 aux_park_stream_.get(), protected_id);
            if (!id) return false;
            out_store_id = *id;
            return true;
        }
        return submit_park(bundle.vram_segments, park_chunk_bytes, [&](Stream aux) {
            const auto id =
                store_->park_chunked(entry, total_bytes, write_combined, aux, protected_id);
            if (!id) return false;
            out_store_id = *id;
            return true;
        });
    }

    bool restore_pages(uint64_t store_id, std::span<const int32_t> page_ids,
                       std::optional<models::SlotRef> state_slot, CancelToken cancel,
                       std::size_t park_chunk_bytes) {
        if (!store_ || !runtime_ || cancel.is_requested()) return false;
        runtime_->prepare_transfer(runtime_->stream(), state_slot);
        models::StateBundle bundle{};
        if (!runtime_->describe_state_bundle(page_ids, state_slot, bundle)) return false;
        SEPPIA_CHECK(bundle.family_magic != 0u && bundle.schema_version >= 1u,
                     "invalid StateBundle header in restore_pages");
        const std::size_t vram_bytes = bundle.vram_segments.total_bytes;
        const std::size_t host_bytes = bundle.host_mirror_bytes;
        const std::size_t total_bytes = bundle.total_bytes();
        if (total_bytes == 0) return false;
        const std::size_t chunk_cap_bytes =
            vram_bytes > 0 ? park_capacity(vram_bytes, park_chunk_bytes) : 1;
        if (chunk_cap_bytes == 0) return false;
        const Stream aux = aux_park_stream_.get();
        cuda::SegmentCursor cursor(bundle.vram_segments.segments);
        std::vector<dma::Copy> dma_ops;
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
                const std::size_t take_host = chunk_bytes - consumed;
                host_pages_unpacked = true;
                runtime_->unpack_host_kv_pages(page_ids, host_off, take_host, host_src + consumed);
            }
            restored_pos += chunk_bytes;
            return !cancel.is_requested();
        };
        park_src_ready_ev_.record(runtime_->stream());
        park_src_ready_ev_.wait(aux);
        struct RestoreInvalidateScope {
            models::Model* rt = nullptr;
            std::span<const int32_t> pages{};
            Stream sync_stream = nullptr;
            bool* dirty = nullptr;
            ~RestoreInvalidateScope() noexcept {
                if (dirty != nullptr && *dirty && rt != nullptr) {
                    if (sync_stream != nullptr) cuda::drain_teardown(sync_stream);
                    try {
                        invalidate_restored_host_pages(*rt, pages);
                    } catch (...) {
                    }
                }
            }
        } invalidate_scope{runtime_.get(), page_ids, aux, &host_pages_unpacked};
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
                runtime_->finalize_unpack(aux, state_slot);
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
                                       std::move(loop_device));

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
        const models::BatchSpec bspec = runtime_->batch_spec();
        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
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
        st.precision_name = gpu::describe(precision);
        if (resolved_policy.head == weights::QuantFormat::exl3) {
            st.precision_name.append(" head=exl3");
        }
        st.dense_summary = weights::summarize(resolved_policy);
        if (!committed_plan_.expert_layers.empty()) {
            const auto residency = mem::summarize_residency(
                committed_plan_, checked::narrow<int>(selection.footprint.moe_layers.size()),
                selection.footprint.moe_layers.empty() ? 0
                                                       : selection.footprint.moe_layers.front().experts);
            st.resident_layers = residency.resident_layers;
            st.total_layers = residency.total_layers;
        } else {
            st.resident_layers = plan.resident_layers;
            st.total_layers = plan.total_layers;
        }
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
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        st.drafter_is_auto = spec.is_auto;
        st.drafter_label = spec.label;
        if (drafter_) {
            if (st.drafter_label.empty()) st.drafter_label = drafter_->display_name();
            st.drafter_workspace_bytes = drafter_->workspace_bytes();
        } else if (!drafter_off_reason_.empty()) {
            st.drafter_label = "off (" + drafter_off_reason_ + ")";
        }
        st.drafter_min_confidence = resolved.options.drafter.min_confidence;
        const models::KvMemoryStats kv_mem = runtime_->kv_memory_stats();
        st.kv_vmm_committed_bytes = kv_mem.committed_bytes;
        st.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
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
    int vision_tile_px() const noexcept override { return runtime_->vision_tile_px(); }

    std::size_t resident_vram_bytes() const noexcept override {
        std::lock_guard lock(stats_mu_);
        return parked_ ? 0 : cached_stats_.vram_used_bytes;
    }

    bool is_parked() const noexcept override {
        std::lock_guard lock(stats_mu_);
        return parked_;
    }

    bool can_sleep_to_ram() const noexcept override {
        return runtime_ != nullptr && runtime_->can_sleep_to_ram() &&
               (!drafter_ || drafter_->can_sleep_to_ram());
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
        if (drafter_ && !drafter_->can_sleep_to_ram()) {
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
        if (drafter_ && !drafter_->sleep_to_ram(ram_floor_bytes)) {
            (void)runtime_->wake_from_ram();
            perf::state().note("ram_park_unsupported",
                               "drafter failed VMM RAM parking");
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
        if (drafter_ && !drafter_->wake_from_ram()) {
            (void)runtime_->sleep_to_ram(0);
            return false;
        }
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

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (loop_) {
            const engine::LoopStats ls = loop_->stats();
            out.active_slots = ls.active_slots;
            out.max_slots = ls.max_slots;
            out.batch_size_current = ls.active_slots;
            out.batch_size_max = std::max(1, ls.max_slots);
            out.used_ctx_tokens = ls.used_ctx_tokens;
            out.preemptions = ls.preemptions;
            out.parked_requests = ls.parked_requests;
            out.live_prefill_tok_s = ls.live_prefill_tok_s;
            out.live_decode_tok_s = ls.live_decode_tok_s;
            out.moe_cache_live_slots = ls.moe_cache_live_slots;
            out.moe_cache_max_slots = ls.moe_cache_max_slots;
            out.moe_cache_direct_experts = ls.moe_cache_direct_experts;
            out.moe_vram_used_bytes = ls.moe_vram_used_bytes;
            out.spill.direct_experts = ls.moe_cache_direct_experts;
            out.kv_mapped_pages = ls.kv.mapped_pages;
            out.kv_reserved_pages = ls.kv.reserved_max_pages;
            if (kv_page_bytes_ > 0) {
                out.kv_bytes = static_cast<std::size_t>(std::max(0, ls.kv.mapped_pages)) *
                               kv_page_bytes_;
            }
            if (ls.kv_vmm_reserved_bytes > 0) {
                out.kv_vmm_committed_bytes = ls.kv_vmm_committed_bytes;
                out.kv_vmm_reserved_bytes = ls.kv_vmm_reserved_bytes;
            }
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
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel,
                           const std::function<void(int reused_tokens, int cache_created_tokens)>&
                               on_prefill,
                           const std::function<void(std::span<const TokenLogprob>)>&
                               on_token_logprobs,
                           const std::function<void(int done, int total)>&
                               on_prefill_progress) override {
        perf::RequestScope perf_scope(&engine_perf_);
        const auto replays_before = engine_perf_.snapshot_replays();
        CallbackTokenStream stream(on_tokens, on_prefill, on_token_logprobs, on_prefill_progress);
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
            const models::BatchSpec bspec = runtime_->batch_spec();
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

    void prepare_worker(const models::PoolConfig& pool, std::size_t vram_floor,
                        bool use_graphs) {
        kernels::blas::prewarm(device_index_, runtime_->stream());
        const models::BatchSpec bspec = runtime_->batch_spec();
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
                runtime_->sync_pending_draft_prompt();
                runtime_->reset_slot(0);
                if (drafter_) {
                    drafter_->reset(runtime_->stream());
                    drafter_->reset_slot(0, runtime_->stream());
                }
                runtime_->set_slot_pages(0, {});
                cuda::sync_setup(runtime_->stream());
            };
            prepare(pool.prefill_chunk_tokens);
            if (pool.prefill_chunk_tokens > 1) prepare(1);
        }
        std::vector<int> warm_slot_buckets;
        for (int bucket : models::k_slot_buckets) {
            const int slots = std::min(bucket, pool.max_slots);
            warm_slot_buckets.push_back(slots);
            if (!use_graphs) {
                models::prepare_batch(*runtime_, {.slots = slots, .rows = slots, .allow_graph = false});
            }
            if (slots == pool.max_slots) break;
        }
        if (use_graphs) {
            const int max_verify_rows =
                models::floor_verify_bucket_rows(pool.max_spec_verify_rows);
            if (drafter_ != nullptr && pool.neural_slots > 0 && max_verify_rows > 1) {
                for (int count : {4, 3, 2, 1, 8}) {
                    if (count > pool.neural_slots) continue;
                    const int eff_cap = spec::effective_verify_row_cap(
                        count, max_verify_rows, bspec.has_offloaded_experts);
                    const int neural_cap = (count >= 5) ? std::min(eff_cap, 32) : eff_cap;
                    if (neural_cap <= count) continue;
                    const std::array<int, 1> one_slot{count};
                    drafter_->warm_slots(one_slot, neural_cap, runtime_->stream(), vram_floor);
                }
            }
            const spec::WarmVerifyCaps verify_caps = spec::plan_warm_verify_caps(
                pool.max_slots, max_verify_rows, bspec.has_offloaded_experts);
            auto build_verify_buckets = [](int cap) {
                std::vector<int> out;
                for (int rows : models::k_verify_bucket_rows) {
                    if (rows > 1 && rows <= cap) out.push_back(rows);
                }
                return out;
            };
            const std::vector<int> solo_verify_buckets =
                build_verify_buckets(verify_caps.solo_rows);
            if (verify_caps.solo_rows != verify_caps.batch_rows &&
                warm_slot_buckets.size() > 1) {
                const std::array<int, 1> solo_slot{1};
                runtime_->warm_batch_graphs(solo_slot, solo_verify_buckets, vram_floor);
                std::vector<int> batch_slot_buckets;
                batch_slot_buckets.reserve(warm_slot_buckets.size());
                for (int slots : warm_slot_buckets) {
                    if (slots > 1) batch_slot_buckets.push_back(slots);
                }
                const std::vector<int> batch_verify_buckets =
                    build_verify_buckets(verify_caps.batch_rows);
                runtime_->warm_batch_graphs(batch_slot_buckets, batch_verify_buckets, vram_floor);
            } else {
                runtime_->warm_batch_graphs(warm_slot_buckets, solo_verify_buckets, vram_floor);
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
            const auto reading =
                cuda::observe_memory(mem::Limit{{mem::ResourceKind::device, device_index_}, {}});
            if (!reading || !reading->cap_bytes || *reading->cap_bytes == 0) return;
            const std::size_t total_bytes = *reading->cap_bytes;
            const models::KvMemoryStats kv_mem =
                runtime_ ? runtime_->kv_memory_stats() : models::KvMemoryStats{};
            const std::size_t draft_ws = drafter_ ? drafter_->workspace_bytes() : 0;
            std::lock_guard lock(stats_mu_);
            cached_stats_.vram_used_bytes =
                total_bytes > reading->free_bytes ? total_bytes - reading->free_bytes : 0;
            cached_stats_.vram_total_bytes = total_bytes;
            cached_stats_.kv_vmm_committed_bytes = kv_mem.committed_bytes;
            cached_stats_.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
            cached_stats_.drafter_workspace_bytes = draft_ws;
            if (loop_) {
                const LoopStats ls = loop_->stats();
                cached_stats_.used_ctx_tokens = ls.used_ctx_tokens;
                cached_stats_.active_slots = ls.active_slots;
                cached_stats_.max_slots = ls.max_slots;
                cached_stats_.batch_size_current = ls.active_slots;
                cached_stats_.batch_size_max = std::max(1, ls.max_slots);
                cached_stats_.preemptions = ls.preemptions;
                cached_stats_.parked_requests = ls.parked_requests;
                cached_stats_.moe_cache_live_slots = ls.moe_cache_live_slots;
                cached_stats_.moe_cache_max_slots = ls.moe_cache_max_slots;
                cached_stats_.moe_cache_direct_experts = ls.moe_cache_direct_experts;
                cached_stats_.moe_vram_used_bytes = ls.moe_vram_used_bytes;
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
    std::unique_ptr<mem::Budget> budget_;
    std::unique_ptr<models::Model> runtime_;
    std::unique_ptr<draft::Drafter> drafter_;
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

std::optional<std::filesystem::path> find_dflash2(const std::filesystem::path& model_path) {
    return spec::dflash2::discover_checkpoint(model_path);
}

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
