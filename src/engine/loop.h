#pragma once

#include "engine/kv_pool.h"
#include "models/common/model.h"
#include "seppia/engine.h"
#include "seppia/spec.h"
#include "seppia/tier.h"
#include "spec/plan/timing.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::spec {
class SuffixPool;
}

namespace seppia::engine {

enum class WorkerRole : uint8_t { parking, serving };
enum class WorkerEvent : uint8_t { start, stop, tick_end };

struct PageTransfer {
    enum class Kind : uint8_t { park, snapshot, restore };

    Kind kind = Kind::park;
    bool probe_only = false;
    const tier::Entry* entry = nullptr;
    std::span<const int32_t> page_ids{};
    std::optional<nn::SlotRef> state_slot{};
    uint64_t id = 0;
    std::vector<std::byte>* out_blob = nullptr;
    CancelToken cancel{};
};

class LoopDevice {
  public:
    virtual ~LoopDevice() = default;
    virtual void on_worker(WorkerRole /*role*/, WorkerEvent /*event*/, uint64_t /*tick_id*/ = 0) {}
    virtual void sync(bool /*park_reads_only*/) {}
    virtual bool is_device_fatal() const noexcept { return false; }
    virtual std::optional<std::size_t> vram_headroom_bytes() const { return std::nullopt; }
    virtual bool transfer_pages(PageTransfer& /*req*/) { return false; }
    virtual std::chrono::steady_clock::time_point now() const {
        return std::chrono::steady_clock::now();
    }

    bool supports_transfer(PageTransfer::Kind kind) {
        PageTransfer req{.kind = kind, .probe_only = true};
        return transfer_pages(req);
    }
};

inline constexpr int k_idle_vmm_reclaim_disabled = -1;

constexpr int resolve_idle_vmm_reclaim_ms(int option_ms) noexcept {
    return option_ms <= 0 ? k_idle_vmm_reclaim_disabled : option_ms;
}

struct LoopConfig {
    int prefill_chunk_tokens = 2048;
    int min_park_tokens = 256;
    int itl_target_ms = 0;
    int idle_vmm_reclaim_ms = 60000;
    std::size_t vram_floor_bytes = 0;
    bool use_multi_slot_spec = true;
    bool allow_solo_spec = true;
    bool sync_bg_park = false;
    bool is_wddm = false;
    tier::CacheIsolation cache_isolation = tier::CacheIsolation::global;
    spec::SpecMode spec_mode = spec::SpecMode::auto_pick;
    bool is_moe_model = false;
    bool has_offloaded_experts = false;
    float spec_min_confidence = 0.0f;
    mem::KvFormatFootprint kv_layout{};
    bool uses_kv_resident = false;
};

struct LoopStats {
    int active_slots = 0;
    int max_slots = 1;
    int used_ctx_tokens = 0;
    uint64_t preemptions = 0;
    int parked_requests = 0;
    KvPoolStats kv{};
    int moe_cache_live_slots = 0;
    int moe_cache_max_slots = 0;
    int moe_cache_direct_experts = 0;
    std::size_t moe_vram_used_bytes = 0;
    double live_prefill_tok_s = 0.0;
    double live_decode_tok_s = 0.0;
    int live_spec_draft_k = 0;
    double live_spec_tokens_per_round = 0.0;
    std::size_t kv_vmm_committed_bytes = 0;
    std::size_t kv_vmm_reserved_bytes = 0;
    std::size_t kv_vmm_reservoir_bytes = 0;
};

class Loop {
  public:
    Loop(models::Model& runtime, spec::Drafter* drafter, tier::Store* store,
         const LoopConfig& config, std::unique_ptr<LoopDevice> device = {},
         spec::SuffixPool* suffix = nullptr);
    ~Loop() noexcept;

    Loop(const Loop&) = delete;
    Loop& operator=(const Loop&) = delete;

    void stop() noexcept;

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids, TokenStream& stream,
                           CancelToken cancel = {});

    WarmStats warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns = 0,
                          CancelToken cancel = {});

    void clear_caches(tier::TierMask mask = tier::TierMask::all);
    std::size_t force_park_to_disk();
    bool set_max_active_slots(int max_slots) noexcept;
    int max_active_slots() const noexcept;  // dead-wiring-ok: test-hook
    uint64_t max_zero_progress_streak() const noexcept;  // dead-wiring-ok: test-hook
    bool is_healthy() const noexcept;
    LoopStats stats() const;
    std::vector<LayerResidency> layer_residency() const;
    const KvPool& kv_pool() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::engine
