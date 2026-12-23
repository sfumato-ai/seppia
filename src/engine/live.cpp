#include "engine/live.h"

#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/dma_batch.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/stream.h"
#include "engine/loop.h"
#include "engine/options.h"
#include "engine/plan.h"
#include "image/image.h"
#include "kernels/blas/blas.h"
#include "models/common/dflash2_config.h"
#include "models/common/elastic_vmm.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/common/spec/policy.h"
#include "seppia/engine.h"
#include "gpu/layout.h"
#include "seppia/vram.h"

#include "runtime_headers.inc"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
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

inline namespace v084 {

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
        .supports_avx2 = cpu_feat.has_avx2 && cpu_feat.has_fma && cpu_feat.has_f16c,
        .usable_physical_cores = cpu_topo.usable_physical_cores,
    };
    hw.measure_drafter = &dflash2::measure_placements;
    return hw;
}

MemoryPlanResult plan_engine_memory(const Options& options, bool enable_spec) {
    validate_options(options);
    register_builtin_models();
    return plan_model_memory(options, models::detect_model(options.model_path),
                             probe_live_hardware(options), enable_spec);
}

}  // namespace v084

namespace {

constexpr std::size_t k_max_park_bounce_bytes = std::size_t{16} << 20;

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

class LiveEngine final : public Engine {
  public:
    explicit LiveEngine(const Options& options) {
        engine_perf_.strict_fastpath.store(options.strict_fastpath, std::memory_order_release);
        perf::RequestScope init_scope(&engine_perf_);
        Engine::device_index_ = options.device_index;
        const auto t_start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaSetDevice(device_index_));

        const MemoryPlanResult selection = plan_engine_memory(options, true);
        const auto& resolved = selection.resolved;
        const auto& facts = selection.facts;
        const auto& detected = selection.detected;
        const auto& plan = selection.plan;
        if (!plan.is_feasible) {
            throw std::runtime_error("open_engine: " + plan.reject_reason);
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
        edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr, cfg.model);
        runtime_ = models::open_model(cfg, std::move(edit_plan));

        const draft::SharedWeights shared_weights = runtime_->shared_drafter_weights();
        const auto& spec = plan.spec_plan.value();
        const DrafterResolution drafter_res = validate_runtime_drafter(
            selection, runtime_->has_native_mtp(), shared_weights.embed.data != nullptr);
        const draft::Kind drafter_kind = drafter_res.kind;
        draft::Settings draft_settings = resolved.options.drafter;
        const std::size_t vram_floor = cfg.vram_floor_bytes;
        const int draft_ctx = plan.fitted_ctx_tokens;
        if (drafter_kind != draft::Kind::none && !draft_settings.placement) {
            auto& reserve = draft_settings.vram_reserve_bytes;
            reserve = vram::sat_add(runtime_->finalize_reserve_bytes(), vram_floor);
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
        std::string drafter_off_reason = drafter_res.off_reason;
        if (drafter_ && drafter_->kind() != drafter_kind) {
            throw std::runtime_error("loaded drafter differs from the planned kind");
        }
        if (drafter_kind != draft::Kind::none && !drafter_) {
            if (selection.drafter_required) {
                throw std::runtime_error("requested drafter unavailable");
            }
            drafter_off_reason = "runtime does not support planned drafter";
        }
        if (!drafter_off_reason.empty()) {
            perf::state().note_engine("auto_drafter_unavailable", drafter_off_reason.c_str());
        }
        runtime_->bind_drafter(drafter_.get());

        log::progress("load", "done=0 total=0 label=warmup");

        ledger.refresh(cuda::observe_memory);
        ledger.verify();
        const auto limit = ledger.inspect({admission::ResourceKind::device, device_index_});
        if (!limit || !limit->is_resolved) throw std::runtime_error("missing device budget");
        const auto& account = limit->account;
        const std::size_t free_before_pool = account.free_bytes;
        const std::size_t headroom = vram::usable_with_floor(
            vram::sat_sub(free_before_pool, account.pending_bytes), account.floor_bytes,
            account.cap_bytes.value_or(0), 0,
            vram::sat_add(account.owned_bytes, account.pending_owned_bytes));

        const plan::RuntimePoolOptions pool_opts{
            .requested_max_batch_slots = resolved.options.max_batch_slots,
            .plan_recommended_max_slots = plan.recommended_max_slots,
            .target_ctx_tokens = plan.fitted_ctx_tokens,
            .free_vram_bytes = headroom,
            .host_ram_available_bytes = os::ram_available_bytes(),
            .kv_grow = cfg.kv_grow,
            .use_multi_slot_spec = resolved.options.use_multi_slot_spec,
            .kv_initial_mapped_pages = plan.kv_initial_mapped_pages,
            .kv_elastic_reclaimable_bytes = plan.kv_elastic_reclaimable_bytes,
            .kv_layout = plan.kv_layout,
            .requested_checkpoint_slots = resolved.options.cache_isolation == tier::CacheIsolation::off
                                              ? 0
                                              : resolved.options.checkpoint_slots,
        };
        const std::size_t finalize_reserve = runtime_->finalize_reserve_bytes();
        const plan::PoolPlanResult plan_res =
            plan::init_runtime_pool(*runtime_, drafter_.get(), pool_opts);
        {
            char msg[224];
            constexpr double k_mib = 1048576.0;
            std::snprintf(
                msg, sizeof(msg),
                "engine: batch pool slots=%d ckpt=%d verify_rows=%d neural=%d suffix=%d "
                "kv_pages=%d/%d (free=%.0f MiB floor=%.0f MiB reserve=%.0f MiB)",
                plan_res.pool.max_slots, plan_res.pool.checkpoint_slots,
                plan_res.pool.max_spec_verify_rows, plan_res.fitted_neural_slots,
                plan_res.fitted_suffix_slots, plan_res.pool.initial_kv_pages,
                plan_res.pool.reserved_kv_pages, static_cast<double>(free_before_pool) / k_mib,
                static_cast<double>(vram_floor) / k_mib,
                static_cast<double>(finalize_reserve) / k_mib);
            log::info(msg);
        }
        if (resolved.options.checkpoint_slots.value_or(0) > plan_res.pool.checkpoint_slots) {
            perf::state().note_engine("checkpoint_slots_clamped",
                resolved.options.cache_isolation == tier::CacheIsolation::off
                    ? "checkpoint slots disabled by cache isolation"
                    : "checkpoint slots limited by runtime capacity or available VRAM");
        }
        if (plan_res.spec_verify_vram_clamped) {
            perf::state().note_engine("spec_verify_clamped",
                                      "spec verify rows clamped to fit VRAM budget");
        }
        if (plan_res.suffix_slots_ram_clamped) {
            perf::state().note_engine("suffix_slots_clamped",
                                      "suffix slots clamped to fit host RAM budget");
        }

        const models::BatchSpec bspec = runtime_->batch_spec();
        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
        if (!resolved_policy.wproj.empty()) precision.dense = resolved_policy.wproj[0];
        precision.kv = runtime_->kv_format();
        kv_format_ = precision.kv;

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
        const std::size_t full_snapshot_bytes =
            static_cast<std::size_t>(std::max(1, bspec.max_kv_pages)) * bspec.kv_page_bytes +
            bspec.checkpoint_bytes;
        tier::Settings tier_settings = resolved.options.tier;
        if (tier_settings.host_mode == tier::HostMode::auto_size) {
            tier_settings.planned_host_budget_bytes = plan.host_kv_budget_bytes;
        }
        if (supports_tier_parking &&
            resolved.options.cache_isolation != tier::CacheIsolation::off) {
            os::trim_heap();
            store_ = tier::make(tier_settings, fp, full_snapshot_bytes);
        }

        const int rt_chunk = runtime_->effective_prefill_chunk_tokens();
        const int eff_prefill_chunk =
            rt_chunk > 0 ? std::min(resolved.profile.prefill_chunk_tokens, rt_chunk)
                         : resolved.profile.prefill_chunk_tokens;
        engine::LoopConfig loop_cfg{};
        loop_cfg.prefill_chunk_tokens = eff_prefill_chunk;
        loop_cfg.min_park_tokens = resolved.options.tier.min_park_tokens;
        loop_cfg.itl_target_ms = resolved.options.itl_target_ms;
        loop_cfg.idle_vmm_reclaim_ms =
            engine::resolve_idle_vmm_reclaim_ms(resolved.options.kv_idle_reclaim_ms);
        loop_cfg.vram_floor_bytes = vram_floor;
        loop_cfg.use_multi_slot_spec = resolved.options.use_multi_slot_spec;
        loop_cfg.cache_isolation = resolved.options.cache_isolation;

        engine::LoopHostOps host_ops{};
        host_ops.on_worker_start = [this, plan_res, vram_floor, use_graphs = cfg.use_cuda_graphs](
                                       engine::WorkerRole role) {
            CUDA_CHECK(cudaSetDevice(device_index_));
            if (role == engine::WorkerRole::parking) return;
            auto scope = std::make_unique<perf::RequestScope>(&engine_perf_, true);
            prepare_worker(plan_res, vram_floor, use_graphs);
            if (auto* cache = runtime_->expert_cache()) cache->fill(device_index_, runtime_->stream());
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
            cuda::NothrowDeviceGuard dev_guard(dev);
            std::size_t f = 0;
            std::size_t t = 0;
            if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
                (void)cudaGetLastError();
                return {0, 0};
            }
            return {f, t};
        };
        aux_park_stream_ = cuda::OwnedStream::create(true);
        park_src_ready_ev_ = cuda::Event::create(cudaEventDisableTiming);
        park_read_done_ev_ = cuda::Event::create(cudaEventDisableTiming);

        auto ensure_park_bounce = [this](std::size_t need_bytes) -> std::size_t {
            const std::size_t cap_bytes = std::min(need_bytes, k_max_park_bounce_bytes);
            if (cap_bytes > 0 && park_bounce_.bytes() < cap_bytes) {
                park_bounce_ = cuda::DeviceBuffer(cap_bytes);
            }
            return std::min(park_bounce_.bytes(), need_bytes);
        };

        auto ensure_park_pinned_stage = [this](std::size_t need_bytes) -> std::byte* {
            const std::size_t want_bytes = std::min(need_bytes, k_max_park_bounce_bytes);
            if (want_bytes == 0) return nullptr;
            if (park_pinned_stage_.bytes() < want_bytes && !park_pinned_stage_failed_) {
                if (auto pinned = cuda::try_pin(want_bytes)) {
                    park_pinned_stage_ = std::move(*pinned);
                } else {
                    park_pinned_stage_failed_ = true;
                    perf::state().note("kv_park_pageable_stage",
                                       "KV park chunk staging fell back to pageable host RAM");
                }
            }
            return park_pinned_stage_.bytes() >= want_bytes ? park_pinned_stage_.data() : nullptr;
        };

        auto transfer_pages_d2h = [this, ensure_park_bounce, ensure_park_pinned_stage](
                                      const cuda::PackPlan& plan, std::size_t offset_bytes,
                                      std::size_t total_bytes, std::byte* host_dst,
                                      bool host_is_pinned, Stream stream) -> bool {
            const std::size_t chunk_cap_bytes = ensure_park_bounce(total_bytes);
            if (chunk_cap_bytes == 0) return false;
            std::byte* const stage_ptr =
                host_is_pinned ? nullptr : ensure_park_pinned_stage(chunk_cap_bytes);
            park_src_ready_ev_.wait(stream);
            cuda::SegmentCursor cursor(plan.segments);
            cursor.seek(offset_bytes);
            std::vector<cuda::DmaCopy> dma_ops;
            dma_ops.reserve(std::min<std::size_t>(plan.segments.size(), 256u));
            for (std::size_t copied = 0; copied < total_bytes;) {
                const std::size_t take_bytes = std::min(chunk_cap_bytes, total_bytes - copied);
                const std::size_t wrote_bytes =
                    cursor.next_pack_ops(park_bounce_.data(), take_bytes, dma_ops);
                if (wrote_bytes == 0) return false;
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
            [this, transfer_pages_d2h](std::span<const int32_t> page_ids,
                                       std::optional<models::SlotRef> state_slot,
                                       std::vector<std::byte>& out_blob) -> bool {
            if (!runtime_) return false;
            runtime_->prepare_page_transfer(runtime_->stream(), state_slot);
            cuda::PackPlan plan;
            if (!runtime_->describe_page_segments(page_ids, state_slot, plan) ||
                plan.total_bytes == 0) {
                return false;
            }
            out_blob.resize(plan.total_bytes);
            park_src_ready_ev_.record(runtime_->stream());
            const bool ok = transfer_pages_d2h(plan, 0, plan.total_bytes, out_blob.data(), false,
                                               aux_park_stream_.get());
            park_read_done_ev_.record(aux_park_stream_.get());
            park_read_pending_ = true;
            return ok;
        };
        host_ops.park_pages = [this, transfer_pages_d2h](
                                  const tier::Entry& entry, std::span<const int32_t> page_ids,
                                  std::optional<models::SlotRef> state_slot, uint64_t protected_id,
                                  uint64_t& out_store_id) -> bool {
            if (!store_ || !runtime_) return false;
            runtime_->prepare_page_transfer(runtime_->stream(), state_slot);
            cuda::PackPlan plan;
            if (!runtime_->describe_page_segments(page_ids, state_slot, plan) ||
                plan.total_bytes == 0) {
                return false;
            }
            park_src_ready_ev_.record(runtime_->stream());
            bool aux_submitted = false;
            const auto id = store_->park_chunked(
                entry, plan.total_bytes,
                [&](std::size_t offset_bytes, std::size_t chunk_bytes, std::byte* host_dst,
                    bool host_is_pinned, Stream stream) {
                    aux_submitted = true;
                    return transfer_pages_d2h(plan, offset_bytes, chunk_bytes, host_dst,
                                              host_is_pinned, stream);
                },
                aux_park_stream_.get(), protected_id);
            if (aux_submitted) {
                park_read_done_ev_.record(aux_park_stream_.get());
                park_read_pending_ = true;
            }
            if (!id.has_value()) return false;
            out_store_id = *id;
            return true;
        };
        host_ops.restore_pages = [this, ensure_park_bounce, ensure_park_pinned_stage](
                                     uint64_t store_id, std::span<const int32_t> page_ids,
                                     std::optional<models::SlotRef> state_slot,
                                     CancelToken cancel) -> bool {
            if (!store_ || !runtime_ || cancel.is_requested()) return false;
            runtime_->prepare_page_transfer(runtime_->stream(), state_slot);
            cuda::PackPlan plan;
            if (!runtime_->describe_page_segments(page_ids, state_slot, plan) ||
                plan.total_bytes == 0) {
                return false;
            }
            park_src_ready_ev_.record(runtime_->stream());
            bool aux_submitted = false;
            const bool restored = store_->restore_chunked(
                store_id, plan.total_bytes,
                [&](std::size_t offset_bytes, std::size_t chunk_bytes, const std::byte* host_src,
                    bool host_is_pinned, Stream stream) {
                    if (cancel.is_requested()) return false;
                    const std::size_t chunk_cap_bytes = ensure_park_bounce(chunk_bytes);
                    if (chunk_cap_bytes == 0) return false;
                    std::byte* const stage_ptr =
                        host_is_pinned ? nullptr : ensure_park_pinned_stage(chunk_cap_bytes);
                    aux_submitted = true;
                    park_src_ready_ev_.wait(stream);
                    cuda::SegmentCursor cursor(plan.segments);
                    cursor.seek(offset_bytes);
                    std::vector<cuda::DmaCopy> dma_ops;
                    dma_ops.reserve(std::min<std::size_t>(plan.segments.size(), 256u));
                    for (std::size_t copied = 0; copied < chunk_bytes;) {
                        if (cancel.is_requested()) return false;
                        const std::size_t take_bytes =
                            std::min(chunk_cap_bytes, chunk_bytes - copied);
                        if (host_is_pinned) {
                            CUDA_CHECK(cudaMemcpyAsync(park_bounce_.data(), host_src + copied,
                                                       take_bytes, cudaMemcpyHostToDevice, stream));
                        } else if (stage_ptr != nullptr) {
                            std::memcpy(stage_ptr, host_src + copied, take_bytes);
                            CUDA_CHECK(cudaMemcpyAsync(park_bounce_.data(), stage_ptr, take_bytes,
                                                       cudaMemcpyHostToDevice, stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(park_bounce_.data(), host_src + copied,
                                                       take_bytes, cudaMemcpyHostToDevice, stream));
                        }
                        const std::size_t unpacked =
                            cursor.next_unpack_ops(park_bounce_.data(), take_bytes, dma_ops);
                        if (unpacked != take_bytes) return false;
                        park_dma_.copy_async(dma_ops, stream);
                        if (!host_is_pinned) cuda::sync_setup(stream);
                        copied += take_bytes;
                    }
                    return !cancel.is_requested();
                },
                aux_park_stream_.get(), cancel);
            if (!restored) {
                if (aux_submitted) {
                    cuda::drain_teardown(aux_park_stream_.get());
                    park_read_pending_ = false;
                }
                return false;
            }
            runtime_->finalize_page_unpack(aux_park_stream_.get(), state_slot);
            park_read_done_ev_.record(aux_park_stream_.get());
            park_read_done_ev_.wait(runtime_->stream());
            park_read_pending_ = false;
            return true;
        };

        loop_ = std::make_unique<engine::Loop>(*runtime_, drafter_.get(), store_.get(), loop_cfg,
                                               std::move(host_ops));

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        ledger.refresh(cuda::observe_memory);
        ledger.verify();
        const auto observed = ledger.inspect({admission::ResourceKind::device, device_index_});
        if (!observed || !observed->is_resolved) throw std::runtime_error("missing device budget");
        const auto process = cuda::process_usage_bytes(device_index_);
        log::info("engine: device=" + std::to_string(device_index_) + " vram_budget_bytes=" +
                  (cap ? std::to_string(*cap) : "unset") + " process_vram_bytes=" +
                  (process ? std::to_string(*process) : "unavailable") +
                  " observed_owned_bytes=" + std::to_string(observed->account.owned_bytes) +
                  " observed_pending_bytes=" + std::to_string(observed->account.pending_bytes));

        model_id_ = derive_model_id(runtime_->default_model_id(), runtime_->edit_plan().kind);

        LiveStats st{};
        st.model_id = model_id_;
        st.gpu_name = std::string(facts.name.data());
        st.gpu_pci_bus_id = std::string(facts.pci_bus_id.data());
        st.gpu_cc = facts.cc();
        st.gpu_has_sm120a = facts.has_block_scaled_mma;
        st.gpu_sms = facts.sms;
        st.mem_bw_gbps = facts.mem_bw_gbps;
        st.vram_used_bytes = total_bytes - free_bytes;
        st.vram_total_bytes = total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = gpu::describe(precision);
        if (resolved_policy.head == weights::DenseFormat::exl3) {
            st.precision_name.append(" head=exl3");
        }
        st.dense_summary = weights::summarize(resolved_policy);
        st.resident_layers = plan.resident_layers;
        st.total_layers = plan.total_layers;
        st.embed_on_host = plan.is_embed_host;
        st.kv_format = kv_format_;
        st.kv_bytes = bspec.kv_page_bytes > 0
                          ? static_cast<std::size_t>(std::max(0, bspec.mapped_kv_pages)) *
                                bspec.kv_page_bytes
                          : runtime_->kv_bytes_for(runtime_->max_ctx_tokens());
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = eff_prefill_chunk;
        st.active_slots = 0;
        st.max_slots = bspec.max_slots;
        st.preemptions = 0;
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        st.drafter_is_auto = spec.is_auto;
        st.drafter_label = spec.label;
        if (drafter_) {
            if (st.drafter_label.empty()) st.drafter_label = drafter_->display_name();
            st.drafter_workspace_bytes = drafter_->workspace_bytes();
        } else if (!drafter_off_reason.empty()) {
            st.drafter_label = "off (" + drafter_off_reason + ")";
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

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        if (loop_) {
            loop_->stop();
            loop_.reset();
        }
        (void)cudaSetDevice(device_index_);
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

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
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
            out.live_prefill_tok_s = ls.live_prefill_tok_s;
            out.live_decode_tok_s = ls.live_decode_tok_s;
            out.moe_cache_live_slots = ls.moe_cache_live_slots;
            out.moe_cache_max_slots = ls.moe_cache_max_slots;
            out.kv_mapped_pages = ls.kv.mapped_pages;
            out.kv_reserved_pages = ls.kv.reserved_max_pages;
            if (ls.kv_vmm_reserved_bytes > 0) {
                out.kv_vmm_committed_bytes = ls.kv_vmm_committed_bytes;
                out.kv_vmm_reserved_bytes = ls.kv_vmm_reserved_bytes;
            }
        }
        if (runtime_) {
            const models::BatchSpec bs = runtime_->batch_spec();
            out.kv_bytes = static_cast<std::size_t>(std::max(0, bs.mapped_kv_pages)) *
                           bs.kv_page_bytes;
            const int rt_chunk = runtime_->effective_prefill_chunk_tokens();
            if (rt_chunk > 0) {
                out.prefill_chunk_tokens =
                    out.prefill_chunk_tokens > 0 ? std::min(out.prefill_chunk_tokens, rt_chunk)
                                                 : rt_chunk;
            }
        }
        if (store_) out.parking = store_->stats();
        out.perf_gates = snapshot_perf_gates();
        return out;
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
    void prepare_worker(const plan::PoolPlanResult& plan_res, std::size_t vram_floor,
                        bool use_graphs) {
        kernels::blas::prewarm(device_index_, runtime_->stream());
        const models::BatchSpec bspec = runtime_->batch_spec();
        if (use_graphs) {
            const int max_verify_rows =
                models::floor_verify_bucket_rows(plan_res.pool.max_spec_verify_rows);
            if (drafter_ != nullptr && plan_res.fitted_neural_slots > 0 && max_verify_rows > 1) {
                for (int count : {4, 3, 2, 1, 8}) {
                    if (count > plan_res.fitted_neural_slots) continue;
                    const int eff_cap = draft::effective_verify_row_cap(
                        count, max_verify_rows, bspec.has_offloaded_experts);
                    const int neural_cap = (count >= 5) ? std::min(eff_cap, 32) : eff_cap;
                    if (neural_cap <= count) continue;
                    const std::array<int, 1> one_slot{count};
                    drafter_->warm_slots(one_slot, neural_cap, runtime_->stream(), vram_floor);
                }
            }
            std::vector<int> warm_slot_buckets;
            for (int bucket : {4, 2, 1, 8}) {
                if (bucket <= plan_res.pool.max_slots) warm_slot_buckets.push_back(bucket);
            }
            const int warm_verify_cap = draft::effective_verify_row_cap(
                std::min(4, std::max(1, plan_res.pool.max_slots)), max_verify_rows,
                bspec.has_offloaded_experts);
            std::vector<int> warm_verify_buckets;
            for (int rows : {20, 32, 24, 16, 12, 8, 6, 4, 2, 48, 64}) {
                if (rows <= warm_verify_cap) warm_verify_buckets.push_back(rows);
            }
            if (!warm_slot_buckets.empty()) {
                runtime_->warm_batch_graphs(warm_slot_buckets, warm_verify_buckets, vram_floor);
            }
        }
        {
            const int page_tokens = std::max(1, bspec.page_tokens);
            const int max_warm_tokens =
                bspec.mapped_kv_pages > 0
                    ? std::min(runtime_->max_ctx_tokens(), bspec.mapped_kv_pages * page_tokens)
                    : runtime_->max_ctx_tokens();
            const int warm_tokens = std::min(32, max_warm_tokens);
            if (warm_tokens > 0) {
                std::vector<int32_t> warm_pages;
                if (bspec.mapped_kv_pages > 0) {
                    const int warm_page_count = math::ceil_div(warm_tokens, page_tokens);
                    warm_pages.resize(static_cast<std::size_t>(warm_page_count));
                    for (int p = 0; p < warm_page_count; ++p) {
                        warm_pages[static_cast<std::size_t>(p)] = p;
                    }
                    runtime_->set_slot_pages(0, warm_pages);
                }
                const std::vector<int32_t> warm_toks(static_cast<std::size_t>(warm_tokens), 0);
                {
                    perf::RequestScope warm_scope(nullptr, false);
                    (void)runtime_->prefill(
                        models::PrefillRequest{
                            .tokens = warm_toks,
                            .start_pos = 0,
                            .record_taps = false,
                            .slot_id = 0,
                            .page_ids = warm_pages,
                            .total_seq_tokens = warm_tokens,
                            .wants_logits = true,
                        },
                        nullptr);
                }
                runtime_->reset_slot(0);
                if (bspec.mapped_kv_pages > 0) runtime_->set_slot_pages(0, {});
                cuda::sync_setup(runtime_->stream());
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
        g.fallback_notes = engine_perf_.snapshot_fallbacks();
        return g;
    }

    void refresh_vram_cache() noexcept {
        cuda::NothrowDeviceGuard dev_guard(device_index_);
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        const models::KvMemoryStats kv_mem =
            runtime_ ? runtime_->kv_memory_stats() : models::KvMemoryStats{};
        const std::size_t draft_ws = drafter_ ? drafter_->workspace_bytes() : 0;
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = total_bytes - free_bytes;
        cached_stats_.vram_total_bytes = total_bytes;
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
        }
        if (store_) cached_stats_.parking = store_->stats();
        if (runtime_) {
            cached_stats_.spill = runtime_->spill_stats();
            cached_stats_.pruned_unembed_active = runtime_->pruned_unembed_active();
        }
    }

    void finalize_request_metrics(const perf::RequestScope& perf_scope, const GenerateStats& stats) {
        refresh_vram_cache();
        std::size_t vram_used_bytes = 0;
        std::size_t vram_total_bytes = 0;
        SpillStats spill{};
        {
            std::lock_guard lock(stats_mu_);
            cached_stats_.last_request = stats;
            vram_used_bytes = cached_stats_.vram_used_bytes;
            vram_total_bytes = cached_stats_.vram_total_bytes;
            spill = cached_stats_.spill;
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
        });
    }

    std::string model_id_;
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
    bool park_pinned_stage_failed_ = false;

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
    return std::make_unique<LiveEngine>(options);
}

}  // namespace seppia
