#include "engine/live.h"

#include "core/capacity.h"
#include "core/checked.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/dma_batch.h"
#include "core/graph.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/stream.h"
#include "edit/edit.h"
#include "engine/loop.h"
#include "engine/memory_map.h"
#include "engine/options.h"
#include "engine/plan.h"
#include "image/image.h"
#include "kernels/blas/blas.h"
#include "lora/lora.h"
#include "models/common/dflash2_config.h"
#include "models/common/elastic_vmm.h"
#include "models/common/hybrid.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/common/sampler.h"
#include "models/common/spec/policy.h"
#include "nn/embedding.h"
#include "seppia/engine.h"
#include "gpu/layout.h"
#include "seppia/vram.h"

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

namespace seppia {

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, [] {
#include "runtime_entries.inc"
    });
}

models::RuntimeConfig make_runtime_config(const MemoryPlanResult& selection,
                                          bool allow_pruned_unembed, bool enable_multi_shape) {
    if (selection.resolved.options.kv_grow && !selection.vmm_supported) {
        static std::once_flag vmm_warn_once;
        std::call_once(vmm_warn_once, [] {
            log::info("cuda: VMM unavailable on device (e.g. Windows TCC); disabling --kv-grow "
                      "and using contiguous cudaMalloc fallback");
        });
        perf::state().note("vmm_fallback",
                           "cuda: VMM unavailable on device; disabled --kv-grow");
    }
    return build_runtime_config(selection, allow_pruned_unembed, enable_multi_shape);
}

PlanHardware probe_live_hardware(const Options& opt) {
    PlanHardware hw{};
    hw.devices.reserve(1 + opt.peer_gpu_ids.size());
    kernels::blas::prewarm(opt.device_index, nullptr);
    hw.devices.push_back(gpu::snapshot_device(opt.device_index, opt.device_index, true));
    auto& primary = hw.devices.front();
    hw.vmm_supported = primary.vmm_granularity_bytes != 0;
    primary.supports_nvfp4_gemm =
        primary.facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm(opt.device_index);
    for (int pid : opt.peer_gpu_ids) {
        hw.devices.push_back(gpu::snapshot_device(pid, opt.device_index, false));
    }
    const os::CpuFeatures cpu_feat = os::probe_cpu_features();
    const os::CpuTopology cpu_topo = os::probe_cpu_topology();
    hw.host = gpu::HostSnapshot{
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
    hw.measure_drafter = &dflash2::measure_placements;
    return hw;
}

MemoryPlanResult plan_engine_memory(const Options& options, bool enable_spec,
                                    std::span<const gpu::Pressure> pressures) {
    validate_options(options);
    register_builtin_models();
    auto hardware = probe_live_hardware(options);
    hardware.pressures = pressures;
    Options plan_options = options;
    if (plan_options.vram_budget_bytes > 0) {
        const std::size_t proc_used =
            cuda::process_usage_bytes(options.device_index).value_or(0);
        const std::size_t reserved_cap_overhead =
            vram::sat_add(proc_used, vram::k_min_safety_bytes);
        if (reserved_cap_overhead < plan_options.vram_budget_bytes) {
            plan_options.vram_budget_bytes -= reserved_cap_overhead;
        }
    }
    auto result = plan_model_memory(plan_options, models::detect_model(options.model_path),
                                    hardware, enable_spec);
    if (options.vram_budget_bytes > 0) {
        result.resolved.options.vram_budget_bytes = options.vram_budget_bytes;
        result.plan.vram_budget_bytes = options.vram_budget_bytes;
    }
    return result;
}

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string derive_model_id(std::string_view base_id, edit::Kind edit_kind) {
    std::string base(base_id);
    if (edit_kind == edit::Kind::ablation || edit_kind == edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

std::vector<uint64_t> lora_keys(std::span<const std::pair<std::filesystem::path, float>> loras) {
    std::vector<uint64_t> keys;
    for (const auto& lora : loras) keys.push_back(lora::hash_files(0, std::span(&lora, 1)));
    return keys;
}

std::vector<LoraAdapterInfo> describe_loras(std::span<const LoraAdapterSpec> loras, LoraMode mode) {
    std::vector<LoraAdapterInfo> out;
    for (const LoraAdapterSpec& lora : loras) {
        out.push_back(LoraAdapterInfo{
            .id = lora.id.empty() ? os::path_utf8(lora.path.stem()) : lora.id,
            .path_utf8 = os::path_utf8(lora.path),
            .strength = lora.strength,
            .mode = mode,
        });
    }
    return out;
}

class LiveEngine final : public Engine {
  public:
    LiveEngine(const Options& options, const MemoryPlanResult& selection, gpu::Phase& phase) {
        engine_perf_.strict_fastpath.store(options.strict_fastpath, std::memory_order_release);
        perf::RequestScope init_scope(&engine_perf_);
        Engine::device_index_ = options.device_index;
        live_engine_count().fetch_add(1, std::memory_order_acq_rel);
        const auto t_start = std::chrono::steady_clock::now();

        try {
            const models::RuntimeConfig cfg = admit_base(options, selection);
            engine::LoopConfig loop_cfg{};
            engine::LoopHostOps host_ops{};
            bind_pool_and_tiers(selection, cfg, phase, loop_cfg, host_ops);
            prepare_and_publish(selection, loop_cfg, std::move(host_ops), t_start);
        } catch (...) {
            cleanup();
            throw;
        }
    }

  private:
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
            cuda::NothrowDeviceGuard dev_guard(device_index_);
            if (aux_park_stream_.get() != nullptr) cuda::drain_teardown(aux_park_stream_.get());
            if (runtime_) {
                cuda::drain_teardown(runtime_->stream());
                try {
                    runtime_->bind_drafter(nullptr);
                } catch (...) {
                }
            }
            drafter_.reset();
        }
        if (live_engine_count().fetch_sub(1, std::memory_order_acq_rel) == 1) {
            nn::release_host_embed_staging();
        }
    }
    models::RuntimeConfig admit_base(const Options& options, const MemoryPlanResult& selection) {
        const auto& resolved = selection.resolved;
        if (selection.plan.kv_resident_disable_reason == "kv_resident_sealed_unsupported") {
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
        std::vector<admission::Ledger::Ceiling> ceilings;
        std::optional<std::size_t> cap;
        if (resolved.options.vram_budget_bytes) cap = resolved.options.vram_budget_bytes;
        for (const auto& card : plan.cards) {
            ceilings.push_back({{admission::ResourceKind::device, card.device_id},
                                card.vram_floor_bytes, cap});
        }
        budget_ = std::make_unique<admission::Ledger::Budget>(ledger, std::move(ceilings));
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
            make_runtime_config(selection, resolved.options.use_pruned_unembed);
        edit::Plan edit_plan = edit::upload(selection.edit, nullptr, cfg.model);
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
            if (!cfg.kv_grow) reserve = vram::sat_add(reserve, runtime_->kv_bytes_for(draft_ctx));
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

    void bind_pool_and_tiers(const MemoryPlanResult& selection, const models::RuntimeConfig& cfg,
                             gpu::Phase& phase, engine::LoopConfig& loop_cfg,
                             engine::LoopHostOps& host_ops) {
        const auto& resolved = selection.resolved;
        const auto& detected = selection.detected;
        const auto& plan = selection.plan;
        const std::size_t vram_floor = cfg.vram_floor_bytes;

        log::progress("load", "done=0 total=0 label=warmup");

        auto& ledger = cuda::memory_ledger();
        ledger.refresh(cuda::observe_memory);
        ledger.verify();
        phase = gpu::Phase::prepare;
        const auto& pool = plan.pool;
        plan::bind_pool(*runtime_, drafter_.get(), pool);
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
            engine::resolve_idle_vmm_reclaim_ms(resolved.options.kv_idle_reclaim_ms);
        loop_cfg.vram_floor_bytes = vram_floor;
        loop_cfg.use_multi_slot_spec = resolved.options.use_multi_slot_spec;
        loop_cfg.cache_isolation = resolved.options.cache_isolation;
        loop_cfg.default_lora = resolved.options.default_lora;
        if (cfg.use_dynamic_lora) loop_cfg.lora_keys = lora_keys(cfg.loras);
        loop_cfg.kv_layout = plan.kv_layout;
        loop_cfg.uses_kv_resident = plan.uses_kv_resident();

        committed_plan_ = plan;
        const bool is_auto_ctx =
            (!resolved.options.overrides.ctx.has_value() ||
             resolved.options.overrides.ctx->mode == gpu::CtxMode::auto_fit) &&
            !resolved.options.kv_pool_tokens.has_value();
        const std::size_t vmm_granularity_bytes = cuda::vmm_granularity_bytes();
        host_ops.on_worker_start = [this, vram_floor, use_graphs = cfg.use_cuda_graphs,
                                    budget_cap = resolved.options.vram_budget_bytes,
                                    explicit_reserve_bytes = resolved.options.vram_reserve_bytes,
                                    is_wddm = selection.facts.is_wddm,
                                    primary_vram_bytes = selection.facts.vram_bytes,
                                    expected_warm_graph_count =
                                        selection.footprint.expected_warm_graph_count,
                                    is_auto_ctx,
                                    vmm_granularity_bytes](engine::WorkerRole role) mutable {
            CUDA_CHECK(cudaSetDevice(device_index_));
            if (role == engine::WorkerRole::parking) return;
            auto scope = std::make_unique<perf::RequestScope>(&engine_perf_, true);
            static std::atomic<uint64_t> next_generation{1};
            const auto generation = next_generation.fetch_add(1, std::memory_order_relaxed);
            auto* cache = runtime_->expert_cache();
            std::size_t bound_used_bytes = 0;
            std::size_t protected_used_bytes = 0;
            const auto observe = [&](std::string_view stage, std::size_t* used_out = nullptr) {
                cuda::sync_setup(runtime_->stream());
                plan::validate_bound_pool(*runtime_, drafter_.get(), committed_plan_.pool);
                auto& charges = cuda::memory_ledger();
                charges.refresh(cuda::observe_memory);
                charges.verify();
                const auto device =
                    charges.inspect({admission::ResourceKind::device, device_index_});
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
                          gpu::format_layout(committed_plan_, stage, generation, arenas,
                                             device->account));
                return arenas;
            };
            observe("bound", &bound_used_bytes);
            prepare_worker(committed_plan_.pool, vram_floor, use_graphs);
            const auto base = observe("protected", &protected_used_bytes);
            const std::optional<std::size_t> cap =
                budget_cap > 0 ? std::optional<std::size_t>{budget_cap} : std::nullopt;
            std::size_t steady_primary_floor = vram_floor;
            if (!explicit_reserve_bytes.has_value()) {
                auto& charges = cuda::memory_ledger();
                std::vector<admission::Ledger::Ceiling> steady_ceilings;
                steady_ceilings.reserve(committed_plan_.cards.size());
                for (const auto& card : committed_plan_.cards) {
                    const bool card_is_wddm = (card.device_id == device_index_)
                                                  ? is_wddm
                                                  : gpu::read(card.device_id).is_wddm;
                    const auto card_info = cuda::telemetry_vram_info(card.device_id);
                    const std::size_t card_vram_bytes =
                        card_info ? card_info->total_bytes : primary_vram_bytes;
                    const std::size_t steady_floor = engine::compute_steady_vram_floor(
                        card_is_wddm, card_vram_bytes, explicit_reserve_bytes);
                    const std::size_t eff_floor = std::min(card.vram_floor_bytes, steady_floor);
                    if (card.device_id == device_index_) steady_primary_floor = eff_floor;
                    steady_ceilings.push_back(
                        {{admission::ResourceKind::device, card.device_id}, eff_floor, cap});
                }
                if (!steady_ceilings.empty()) {
                    budget_ = std::make_unique<admission::Ledger::Budget>(
                        charges, std::move(steady_ceilings));
                }
            }
            if (cache) {
                auto& charges = cuda::memory_ledger();
                charges.refresh(cuda::observe_memory);
                const auto dev_now =
                    charges.inspect({admission::ResourceKind::device, device_index_});
                const std::size_t cur_free = dev_now ? dev_now->account.free_bytes : 0;
                const std::size_t cur_owned =
                    dev_now ? std::max(dev_now->account.owned_bytes,
                                       dev_now->account.observed_used_bytes)
                            : 0;
                const std::size_t graph_pool_bytes = cuda::graph_pool_reserved_bytes(device_index_);
                const std::size_t spent_graph_bytes = std::max(
                    graph_pool_bytes,
                    vram::sat_sub(protected_used_bytes, bound_used_bytes));
                int extra_resident_verify_pairs = 0;
                if (use_graphs && drafter_ != nullptr && committed_plan_.pool.max_slots > 1) {
                    const int max_verify_rows =
                        models::floor_verify_bucket_rows(committed_plan_.pool.max_spec_verify_rows);
                    const draft::WarmVerifyCaps off_caps = draft::compute_warm_verify_caps(
                        committed_plan_.pool.max_slots, max_verify_rows, true);
                    const draft::WarmVerifyCaps res_caps = draft::compute_warm_verify_caps(
                        committed_plan_.pool.max_slots, max_verify_rows, false);
                    for (int bucket : models::k_slot_buckets) {
                        const int slots = std::min(bucket, committed_plan_.pool.max_slots);
                        if (slots > 1) {
                            for (int rows : models::k_verify_bucket_rows) {
                                if (rows > off_caps.batch_rows && rows <= res_caps.batch_rows &&
                                    rows <= slots * models::hybrid_ops::k_max_decode_m) {
                                    ++extra_resident_verify_pairs;
                                }
                            }
                        }
                        if (slots == committed_plan_.pool.max_slots) break;
                    }
                }
                const std::size_t second_graph_est =
                    (use_graphs && cache->can_become_direct())
                        ? gpu::estimate_second_graph_set_bytes(
                              runtime_->config().num_layers, true, drafter_ != nullptr,
                              committed_plan_.pool, expected_warm_graph_count, graph_pool_bytes,
                              extra_resident_verify_pairs)
                        : std::size_t{0};
                const std::size_t second_fill_headroom =
                    std::max(vram::k_min_safety_bytes, second_graph_est);
                const std::size_t second_cap_headroom =
                    cap.has_value()
                        ? vram::sat_add(second_fill_headroom, vram::k_min_safety_bytes / 2u)
                        : second_fill_headroom;
                std::size_t direct_fill_avail = vram::sat_sub(
                    cur_free, vram::sat_add(steady_primary_floor, second_fill_headroom));
                if (cap.has_value()) {
                    direct_fill_avail = std::min(
                        direct_fill_avail,
                        vram::sat_sub(*cap, vram::sat_add(cur_owned, second_cap_headroom)));
                }
                const bool allow_direct =
                    !use_graphs || !cache->can_become_direct() ||
                    cache->bytes_to_full_direct() <= direct_fill_avail;
                const bool expects_dual_dispatch =
                    use_graphs && cache->can_become_direct() && allow_direct;
                const std::size_t planned_graph_bytes = gpu::prepare_graph_bytes(
                    runtime_->config().num_layers, use_graphs, drafter_ != nullptr,
                    committed_plan_.pool, expected_warm_graph_count, expects_dual_dispatch);
                const std::size_t second_graph_reserve =
                    expects_dual_dispatch ? second_graph_est : std::size_t{0};
                const std::size_t fill_headroom_bytes = gpu::compute_elastic_fill_headroom_bytes(
                    planned_graph_bytes, spent_graph_bytes, use_graphs, true,
                    second_graph_reserve);
                const std::size_t cap_headroom_bytes =
                    expects_dual_dispatch
                        ? vram::sat_add(fill_headroom_bytes, vram::k_min_safety_bytes / 2u)
                        : fill_headroom_bytes;
                cache->runtime_headroom_bytes = vram::k_min_safety_bytes;
                const bool skip_fill =
                    cap.has_value() && cur_owned >= vram::sat_sub(*cap, steady_primary_floor);
                if (!skip_fill) {
                    model::ElasticFillCeilings fill_ceilings =
                        model::compute_elastic_fill_ceilings(steady_primary_floor, budget_cap,
                                                             cur_free, cur_owned,
                                                             fill_headroom_bytes);
                    if (cap.has_value() && cap_headroom_bytes > fill_headroom_bytes) {
                        fill_ceilings.cap_bytes =
                            model::compute_elastic_fill_ceilings(steady_primary_floor, budget_cap,
                                                                 cur_free, cur_owned,
                                                                 cap_headroom_bytes)
                                .cap_bytes;
                    }
                    auto fill_budget = std::make_unique<admission::Ledger::Budget>(
                        charges, std::vector<admission::Ledger::Ceiling>{
                                     {{admission::ResourceKind::device, device_index_},
                                      fill_ceilings.floor_bytes, fill_ceilings.cap_bytes}});
                    cache->fill(
                        device_index_, runtime_->stream(),
                        [&](bool direct, bool trim_inactive) {
                            if (direct) fill_budget.reset();
                            runtime_->bind_expert_dispatch(direct, trim_inactive);
                            prepare_worker(committed_plan_.pool, steady_primary_floor, use_graphs);
                            if (!direct && !fill_budget) {
                                charges.refresh(cuda::observe_memory);
                                const auto dev_retry = charges.inspect(
                                    {admission::ResourceKind::device, device_index_});
                                const std::size_t retry_free =
                                    dev_retry ? dev_retry->account.free_bytes : 0;
                                const std::size_t retry_owned =
                                    dev_retry
                                        ? std::max(dev_retry->account.owned_bytes,
                                                   dev_retry->account.observed_used_bytes)
                                        : 0;
                                const model::ElasticFillCeilings retry_ceilings =
                                    model::compute_elastic_fill_ceilings(
                                        steady_primary_floor, budget_cap, retry_free, retry_owned,
                                        vram::k_min_safety_bytes);
                                fill_budget = std::make_unique<admission::Ledger::Budget>(
                                    charges,
                                    std::vector<admission::Ledger::Ceiling>{
                                        {{admission::ResourceKind::device, device_index_},
                                         retry_ceilings.floor_bytes, retry_ceilings.cap_bytes}});
                            }
                        },
                        allow_direct);
                }
            }
            cuda::trim_device_mem_pools(runtime_->stream());
            {
                auto& charges = cuda::memory_ledger();
                charges.refresh(cuda::observe_memory);
                if (is_auto_ctx) {
                    const auto dev_after =
                        charges.inspect({admission::ResourceKind::device, device_index_});
                    const auto pin_after = charges.inspect({admission::ResourceKind::pin, 0});
                    const std::size_t free_vram =
                        dev_after ? dev_after->account.free_bytes : std::size_t{0};
                    const std::size_t obs_used =
                        dev_after ? std::max(dev_after->account.owned_bytes,
                                             dev_after->account.observed_used_bytes)
                                  : std::size_t{0};
                    const std::size_t pin_headroom =
                        (pin_after && pin_after->account.cap_bytes)
                            ? vram::sat_sub(*pin_after->account.cap_bytes,
                                            pin_after->account.owned_bytes)
                            : cuda::available_ram_above_floor(vram::k_min_host_headroom_bytes);
                    const int provable_max_pages = plan::reconcile_post_capture_pages(
                        plan::PostCaptureReconcileInput{
                            .planned_reserved_pages = committed_plan_.pool.reserved_kv_pages,
                            .initial_mapped_pages = committed_plan_.pool.initial_kv_pages,
                            .free_vram_bytes = free_vram,
                            .steady_floor_bytes = steady_primary_floor,
                            .cap_bytes = cap,
                            .observed_used_bytes = obs_used,
                            .vmm_granularity_bytes = vmm_granularity_bytes,
                            .elastic_reclaimable_bytes =
                                committed_plan_.kv_elastic_reclaimable_bytes,
                            .kv_layout = committed_plan_.kv_layout,
                            .uses_kv_resident = committed_plan_.uses_kv_resident(),
                            .host_pin_headroom_bytes = pin_headroom,
                            .is_wddm = is_wddm,
                            .is_auto_ctx = true,
                        });
                    if (provable_max_pages < committed_plan_.pool.reserved_kv_pages) {
                        const int pt = std::max(1, runtime_->batch_spec().page_tokens);
                        const int new_ctx = provable_max_pages * pt;
                        runtime_->clamp_max_ctx_tokens(new_ctx);
                        committed_plan_.pool.reserved_kv_pages = provable_max_pages;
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
            worker_perf_scope_ = std::move(scope);
        };
        host_ops.on_worker_stop = [this] { worker_perf_scope_.reset(); };
        host_ops.drain_stream = [this] {
            if (aux_park_stream_.get() != nullptr) cuda::drain_teardown(aux_park_stream_.get());
            park_read_pending_ = false;
            if (runtime_) cuda::drain_teardown(runtime_->stream());
        };
        host_ops.fence_park_reads = [this] {
            if (!park_read_pending_ || !runtime_) return;
            park_read_done_ev_.wait(runtime_->stream());
            park_read_pending_ = false;
        };
        host_ops.is_device_fatal = [dev = device_index_]() -> bool {
            cuda::NothrowDeviceGuard dev_guard(dev);
            return cuda::is_fatal_error(cudaPeekAtLastError());
        };
        host_ops.query_vram_bytes = [dev = device_index_]() -> std::pair<std::size_t, std::size_t> {
            const auto free_avail = cuda::try_available_vram_above_floor(dev, 0);
            const auto info = cuda::telemetry_vram_info(dev);
            return (free_avail && info) ? std::pair{*free_avail, info->total_bytes}
                                        : std::pair<std::size_t, std::size_t>{0, 0};
        };
        host_ops.query_vram_headroom_bytes = [dev = device_index_,
                                              vram_floor]() -> std::optional<std::size_t> {
            try {
                return cuda::available_vram_above_floor(dev, vram_floor);
            } catch (...) {
                return std::nullopt;
            }
        };
        aux_park_stream_ = cuda::OwnedStream::create(true);
        park_src_ready_ev_ = cuda::Event::create(cudaEventDisableTiming);
        park_read_done_ev_ = cuda::Event::create(cudaEventDisableTiming);

        const std::size_t vram_headroom_bytes =
            !plan.observed.limits.empty()
                ? vram::sat_sub(plan.observed.limits.front().account.free_bytes,
                                plan.observed.limits.front().account.floor_bytes)
                : std::size_t{0};
        const std::size_t park_chunk_bytes =
            (store_ && full_snapshot_bytes)
                ? vram::choose_vram_park_bounce_bytes(full_snapshot_bytes, vram_headroom_bytes)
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
        auto park_capacity = [this, park_chunk_bytes](std::size_t need) {
            if (!park_bounce_ && store_ && park_chunk_bytes > 0) {
                try {
                    const std::size_t lazy_chunk =
                        std::min(park_chunk_bytes, std::size_t{16} << 20);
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
                } catch (const admission::Exhausted&) {
                    return std::size_t{0};
                }
            }
            return std::min(park_bounce_.bytes(), need);
        };
        auto pinned_stage = [this](std::size_t need) {
            return park_pinned_stage_.bytes() >= need ? park_pinned_stage_.data() : nullptr;
        };
        auto submit_park = [this, park_capacity](const cuda::PackPlan& pack_plan,
                                                     auto&& submit) -> bool {
            if (park_capacity(pack_plan.total_bytes) == 0) return false;
            const Stream aux = aux_park_stream_.get();
            park_src_ready_ev_.record(runtime_->stream());
            try {
                if (submit(aux)) {
                    park_read_done_ev_.record(aux);
                    park_read_pending_ = true;
                    return true;
                }
            } catch (...) {
                cuda::sync_setup(aux);
                throw;
            }
            cuda::sync_setup(aux);
            return false;
        };

        auto transfer_pages_d2h = [this, pinned_stage](
                                      const cuda::PackPlan& pack_plan, std::size_t offset_bytes,
                                      std::size_t total_bytes, std::byte* host_dst,
                                      bool host_is_pinned, Stream stream) -> bool {
            SEPPIA_CHECK(stream == aux_park_stream_.get() && host_dst &&
                             offset_bytes <= pack_plan.total_bytes &&
                             total_bytes <= pack_plan.total_bytes - offset_bytes,
                         "invalid KV park chunk");
            const std::size_t chunk_cap_bytes = std::min(total_bytes, park_bounce_.bytes());
            std::byte* const stage_ptr =
                host_is_pinned ? nullptr : pinned_stage(chunk_cap_bytes);
            park_src_ready_ev_.wait(stream);
            cuda::SegmentCursor cursor(pack_plan.segments);
            cursor.seek(offset_bytes);
            std::vector<cuda::DmaCopy> dma_ops;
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
        };

        host_ops.snapshot_pages_to_bytes =
            [this, transfer_pages_d2h, submit_park](std::span<const int32_t> page_ids,
                                       std::optional<models::SlotRef> state_slot,
                                       std::vector<std::byte>& out_blob) -> bool {
            if (!runtime_) return false;
            runtime_->prepare_page_transfer(runtime_->stream(), state_slot);
            cuda::PackPlan pack_plan;
            const bool has_vram = runtime_->describe_page_segments(page_ids, state_slot, pack_plan);
            const std::size_t host_bytes = runtime_->host_kv_pages_bytes(page_ids);
            const std::size_t total_bytes = (has_vram ? pack_plan.total_bytes : 0) + host_bytes;
            if (total_bytes == 0) return false;
            if (pack_plan.total_bytes == 0) {
                out_blob.resize(host_bytes);
                runtime_->pack_host_kv_pages(page_ids, 0, host_bytes, out_blob.data());
                return true;
            }
            return submit_park(pack_plan, [&](Stream aux) {
                out_blob.resize(total_bytes);
                if (!transfer_pages_d2h(pack_plan, 0, pack_plan.total_bytes, out_blob.data(), false,
                                        aux)) {
                    return false;
                }
                if (host_bytes > 0) {
                    runtime_->pack_host_kv_pages(page_ids, 0, host_bytes,
                                                 out_blob.data() + pack_plan.total_bytes);
                }
                return true;
            });
        };
        host_ops.park_pages = [this, transfer_pages_d2h, submit_park](
                                  const tier::Entry& entry, std::span<const int32_t> page_ids,
                                  std::optional<models::SlotRef> state_slot, uint64_t protected_id,
                                  uint64_t& out_store_id) -> bool {
            if (!store_ || !runtime_) return false;
            runtime_->prepare_page_transfer(runtime_->stream(), state_slot);
            cuda::PackPlan pack_plan;
            const bool has_vram = runtime_->describe_page_segments(page_ids, state_slot, pack_plan);
            const std::size_t host_bytes = runtime_->host_kv_pages_bytes(page_ids);
            const std::size_t vram_bytes = has_vram ? pack_plan.total_bytes : 0;
            const std::size_t total_bytes = vram_bytes + host_bytes;
            if (total_bytes == 0) return false;
            auto write_combined = [&](std::size_t offset_bytes, std::size_t chunk_bytes,
                                      std::byte* host_dst, bool host_is_pinned, Stream stream) {
                std::size_t done = 0;
                if (offset_bytes < vram_bytes) {
                    const std::size_t take_vram = std::min(chunk_bytes, vram_bytes - offset_bytes);
                    if (!transfer_pages_d2h(pack_plan, offset_bytes, take_vram, host_dst,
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
            return submit_park(pack_plan, [&](Stream aux) {
                const auto id =
                    store_->park_chunked(entry, total_bytes, write_combined, aux, protected_id);
                if (!id) return false;
                out_store_id = *id;
                return true;
            });
        };
        host_ops.restore_pages = [this, park_capacity, pinned_stage](
                                     uint64_t store_id, std::span<const int32_t> page_ids,
                                     std::optional<models::SlotRef> state_slot,
                                     CancelToken cancel) -> bool {
            if (!store_ || !runtime_ || cancel.is_requested()) return false;
            runtime_->prepare_page_transfer(runtime_->stream(), state_slot);
            cuda::PackPlan pack_plan;
            const bool has_vram = runtime_->describe_page_segments(page_ids, state_slot, pack_plan);
            const std::size_t host_bytes = runtime_->host_kv_pages_bytes(page_ids);
            const std::size_t vram_bytes = has_vram ? pack_plan.total_bytes : 0;
            const std::size_t total_bytes = vram_bytes + host_bytes;
            if (total_bytes == 0) return false;
            const std::size_t chunk_cap_bytes = vram_bytes > 0 ? park_capacity(vram_bytes) : 1;
            if (chunk_cap_bytes == 0) return false;
            const Stream aux = aux_park_stream_.get();
            cuda::SegmentCursor cursor(pack_plan.segments);
            std::vector<cuda::DmaCopy> dma_ops;
            dma_ops.reserve(std::min<std::size_t>(pack_plan.segments.size(), 256u));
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
                        const std::size_t take_bytes =
                            std::min(chunk_cap_bytes, vram_chunk - copied);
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
                    runtime_->unpack_host_kv_pages(page_ids, host_off, take_host,
                                                   host_src + consumed);
                }
                restored_pos += chunk_bytes;
                return !cancel.is_requested();
            };
            park_src_ready_ev_.record(runtime_->stream());
            park_src_ready_ev_.wait(aux);
            struct RestoreInvalidateGuard {
                models::ModelRuntime* rt = nullptr;
                std::span<const int32_t> pages{};
                Stream sync_stream = nullptr;
                bool* dirty = nullptr;
                ~RestoreInvalidateGuard() noexcept {
                    if (dirty != nullptr && *dirty && rt != nullptr) {
                        if (sync_stream != nullptr) cuda::drain_teardown(sync_stream);
                        try {
                            rt->invalidate_kv_pages(pages);
                        } catch (...) {
                        }
                    }
                }
            } invalidate_guard{runtime_.get(), page_ids, aux, &host_pages_unpacked};
            bool restored = false;
            try {
                restored = store_->restore_chunked(store_id, total_bytes, read_chunk, aux, cancel);
                if (restored && !cancel.is_requested()) {
                    SEPPIA_CHECK(restored_pos == total_bytes &&
                                     (vram_bytes == 0 ||
                                      (cursor.done() && cursor.position() == vram_bytes)),
                                 "incomplete KV restore");
                    if (host_bytes > 0) {
                        runtime_->invalidate_kv_pages(page_ids);
                        host_pages_unpacked = false;
                    }
                    runtime_->finalize_page_unpack(aux, state_slot);
                }
            } catch (...) {
                cuda::sync_setup(aux);
                throw;
            }
            cuda::sync_setup(aux);
            park_read_pending_ = false;
            return restored && !cancel.is_requested();
        };
    }

    void prepare_and_publish(const MemoryPlanResult& selection, const engine::LoopConfig& loop_cfg,
                             engine::LoopHostOps&& host_ops,
                             std::chrono::steady_clock::time_point t_start) {
        const auto& resolved = selection.resolved;
        const auto& facts = selection.facts;
        const auto& plan = selection.plan;
        const auto& spec = plan.spec_plan.value();

        loop_ = std::make_unique<engine::Loop>(*runtime_, drafter_.get(), store_.get(), loop_cfg,
                                               std::move(host_ops));

        const auto vram_info = cuda::telemetry_vram_info(device_index_)
                                   .value_or(cuda::DeviceVramInfo{0, facts.vram_bytes});
        auto& ledger = cuda::memory_ledger();
        ledger.refresh(cuda::observe_memory);
        ledger.verify();
        const auto observed = ledger.inspect({admission::ResourceKind::device, device_index_});
        if (!observed || !observed->is_resolved) throw std::runtime_error("missing device budget");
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
        st.vram_used_bytes = vram_info.total_bytes - vram_info.free_bytes;
        st.vram_total_bytes = vram_info.total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = gpu::describe(precision);
        if (resolved_policy.head == weights::DenseFormat::exl3) {
            st.precision_name.append(" head=exl3");
        }
        st.dense_summary = weights::summarize(resolved_policy);
        if (!committed_plan_.expert_layers.empty()) {
            const auto residency = gpu::summarize_residency(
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
        st.active_loras = describe_loras(resolved.options.loras, resolved.options.lora_mode);
        st.parking = store_ ? store_->stats() : tier::Stats{};
        st.spill = runtime_->spill_stats();

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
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
    image::GridSpec vision_grid() const noexcept override { return runtime_->vision_grid(); }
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
        CUDA_CHECK(cudaSetDevice(device_index_));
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
        CUDA_CHECK(cudaSetDevice(device_index_));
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
        CUDA_CHECK(cudaSetDevice(device_index_));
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

    bool try_swap_loras(std::span<const LoraAdapterSpec> loras) override {
        std::vector<std::pair<std::filesystem::path, float>> files;
        for (const LoraAdapterSpec& lora : loras) files.emplace_back(lora.path, lora.strength);
        std::vector<uint64_t> keys = lora_keys(files);
        std::vector<LoraAdapterInfo> infos = describe_loras(loras, LoraMode::dynamic);
        std::string reason = "engine is busy";
        try {
            if (loop_->set_loras(std::move(files), std::move(keys))) reason.clear();
        } catch (const admission::Exhausted& e) {
            reason = e.what();
        }
        if (!reason.empty()) {
            perf::state().note_engine("lora_swap_reload", reason.c_str(), perf::NoteSeverity::info);
            log::warn("engine: adapter swap needs a model reload: " + reason);
            return false;
        }
        refresh_vram_cache();
        std::lock_guard lock(stats_mu_);
        cached_stats_.active_loras.swap(infos);
        return true;
    }

    std::size_t flush_kv_to_disk() override {
        CUDA_CHECK(cudaSetDevice(device_index_));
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
        const auto pin_lim = cuda::memory_ledger().inspect({admission::ResourceKind::pin, 0});
        const uint64_t host_used =
            hmem.total_bytes > hmem.available_bytes ? (hmem.total_bytes - hmem.available_bytes) : 0;
        return engine::build_memory_map(engine::MemoryMapInput{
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
        const int dec_replays_before =
            engine_perf_.decode_graph.replays.load(std::memory_order_relaxed);
        const int spec_replays_before =
            engine_perf_.spec_graph.replays.load(std::memory_order_relaxed);
        const int mega_replays_before =
            engine_perf_.mega_graph.replays.load(std::memory_order_relaxed);
        const int wide_replays_before =
            engine_perf_.wide_suffix.replays.load(std::memory_order_relaxed);
        const int batch_tree_replays_before =
            engine_perf_.batch_tree.replays.load(std::memory_order_relaxed);
        GenerateStats stats{};
        try {
            stats = loop_->generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel,
                                    on_prefill, on_token_logprobs, on_prefill_progress);
        } catch (const DeviceError& e) {
            if (e.is_fatal()) fatal_device_error_.store(true, std::memory_order_release);
            throw;
        }
        if (!perf_scope.decode_seen &&
            engine_perf_.decode_graph.seen.load(std::memory_order_acquire)) {
            const int dec_replays_after =
                engine_perf_.decode_graph.replays.load(std::memory_order_relaxed);
            perf_scope.decode_seen = true;
            perf_scope.decode_replays = std::max(0, dec_replays_after - dec_replays_before);
            perf_scope.decode_off = engine_perf_.decode_graph.off.load(std::memory_order_acquire);
            perf_scope.decode_warn_off =
                engine_perf_.decode_graph.warn_off.load(std::memory_order_acquire);
            if (perf_scope.decode_off) {
                perf_scope.decode_off_reason = engine_perf_.decode_graph.reason_str();
            }
        }
        if (!perf_scope.spec_seen &&
            engine_perf_.spec_graph.seen.load(std::memory_order_acquire)) {
            const int spec_replays_after =
                engine_perf_.spec_graph.replays.load(std::memory_order_relaxed);
            perf_scope.spec_seen = true;
            perf_scope.spec_replays = std::max(0, spec_replays_after - spec_replays_before);
            perf_scope.spec_off = engine_perf_.spec_graph.off.load(std::memory_order_acquire);
            perf_scope.spec_warn_off =
                engine_perf_.spec_graph.warn_off.load(std::memory_order_acquire);
            if (perf_scope.spec_off) {
                perf_scope.spec_off_reason = engine_perf_.spec_graph.reason_str();
            }
        }
        auto sync_scoped = [](perf::ScopedGraph& dst, const perf::GraphStats& src,
                              int replays_before) {
            if (dst.seen || !src.seen.load(std::memory_order_acquire)) return;
            const int replays_after = src.replays.load(std::memory_order_relaxed);
            const int delta = std::max(0, replays_after - replays_before);
            const bool is_off = src.off.load(std::memory_order_acquire);
            if (delta == 0 && !is_off) return;
            dst.seen = true;
            dst.replays = delta;
            dst.off = is_off;
            dst.warn_off = src.warn_off.load(std::memory_order_acquire);
            if (dst.off) dst.off_reason = src.reason_str();
        };
        sync_scoped(perf_scope.mega_graph, engine_perf_.mega_graph, mega_replays_before);
        sync_scoped(perf_scope.wide_suffix, engine_perf_.wide_suffix, wide_replays_before);
        sync_scoped(perf_scope.batch_tree, engine_perf_.batch_tree, batch_tree_replays_before);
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
        const models::BatchSpec bspec = runtime_->batch_spec();
        const int reserved_pages =
            loop_ ? loop_->kv_pool().config().reserved_max_pages : std::max(1, bspec.max_kv_pages);
        const int page_tokens = loop_ ? loop_->kv_pool().config().page_tokens
                                      : (bspec.page_tokens > 0 ? bspec.page_tokens : 16);
        const int max_prompt = plan::max_prompt_tokens(
            runtime_->max_ctx_tokens(), reserved_pages, page_tokens, runtime_->kv_format(),
            bspec.checkpoint_slots > 0);
        return max_prompt > 0 ? (max_prompt + 1) : runtime_->max_ctx_tokens();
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
                    const int eff_cap = draft::effective_verify_row_cap(
                        count, max_verify_rows, bspec.has_offloaded_experts);
                    const int neural_cap = (count >= 5) ? std::min(eff_cap, 32) : eff_cap;
                    if (neural_cap <= count) continue;
                    const std::array<int, 1> one_slot{count};
                    drafter_->warm_slots(one_slot, neural_cap, runtime_->stream(), vram_floor);
                }
            }
            const draft::WarmVerifyCaps verify_caps = draft::compute_warm_verify_caps(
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
        g.decode_graph = engine_perf_.decode_graph.format();
        g.spec_graph = engine_perf_.spec_graph.format();
        g.mega_graph = engine_perf_.mega_graph.format();
        g.wide_suffix = engine_perf_.wide_suffix.format();
        g.batch_tree = engine_perf_.batch_tree.format();
        g.l2_hints = engine_perf_.l2_hints.format();
        g.l2_persist = engine_perf_.l2_persist.format();
        g.prefill_gemm_pin = engine_perf_.prefill_gemm_pin.format();
        g.sliding_l2_split = engine_perf_.sliding_l2_split.format();
        g.moe_mma = engine_perf_.moe_mma.format();
        g.live_graph_inst_count =
            engine_perf_.live_graph_instantiations.load(std::memory_order_relaxed);
        g.fallback_notes = engine_perf_.snapshot_fallbacks();
        return g;
    }

    void refresh_vram_cache() noexcept {
        const auto vram_info = cuda::telemetry_vram_info(device_index_);
        if (!vram_info) return;
        const models::KvMemoryStats kv_mem =
            runtime_ ? runtime_->kv_memory_stats() : models::KvMemoryStats{};
        const std::size_t draft_ws = drafter_ ? drafter_->workspace_bytes() : 0;
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = vram_info->total_bytes - vram_info->free_bytes;
        cached_stats_.vram_total_bytes = vram_info->total_bytes;
        cached_stats_.kv_vmm_committed_bytes = kv_mem.committed_bytes;
        cached_stats_.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
        cached_stats_.drafter_workspace_bytes = draft_ws;
        if (loop_) {
            const engine::LoopStats ls = loop_->stats();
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
    gpu::MemoryPlan committed_plan_{};
    kv::Format kv_format_ = kv::Format::int8;
    tier::Fingerprint fingerprint_{};
    perf::EnginePerf engine_perf_{};
    std::unique_ptr<perf::RequestScope> worker_perf_scope_;
    std::unique_ptr<admission::Ledger::Budget> budget_;
    std::unique_ptr<models::ModelRuntime> runtime_;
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

    std::unique_ptr<engine::Loop> loop_;
};

}  // namespace

std::optional<std::filesystem::path> find_dflash2(const std::filesystem::path& model_path) {
    return dflash2::discover_checkpoint(model_path);
}

std::unique_ptr<Engine> open_engine(const Options& options) {
    validate_options(options);
    CUDA_CHECK(cudaSetDevice(options.device_index));
    std::optional<Sources> sources;
    struct Candidate {
        MemoryPlanResult result;
        bool is_feasible = false;
        std::string reject_reason;
        gpu::Snapshot observed{};
        gpu::Choice selected{};
    };
    return gpu::retry_on_pressure(
        [&](std::span<const gpu::Pressure> history) {
            auto selected = plan_engine_memory(options, true, history);
            Candidate candidate{
                .result = std::move(selected),
            };
            candidate.is_feasible = candidate.result.plan.is_feasible;
            candidate.reject_reason = candidate.result.plan.reject_reason;
            candidate.observed = candidate.result.plan.observed;
            candidate.selected = candidate.result.plan.selected;
            return candidate;
        },
        [&](Candidate& candidate, const std::string& adjustment, gpu::Phase& phase) {
            if (!sources) sources = candidate.result.sources;
            sources->revalidate();
            if (sources->id() != candidate.result.sources.id()) {
                throw std::runtime_error("engine sources changed during preparation");
            }
            if (!adjustment.empty()) log::info("engine: " + adjustment);
            candidate.result.plan.adjustment = adjustment;
            return std::make_unique<LiveEngine>(options, candidate.result, phase);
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
