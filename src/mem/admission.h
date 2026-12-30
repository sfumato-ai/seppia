#pragma once

#include "core/os.h"
#include "seppia/mem.h"

#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::mem {

struct Exhausted : std::runtime_error {
    Resource resource;
    std::optional<std::size_t> shortfall_bytes;
    std::size_t demand_bytes;
    bool is_ownership = false;

    Exhausted(Resource target, const char* operation, std::optional<std::size_t> shortfall = {},
              std::size_t demand = 0, bool ownership = false)
        : std::runtime_error(operation),
          resource(target),
          shortfall_bytes(shortfall && *shortfall > 0 ? shortfall : std::nullopt),
          demand_bytes(demand),
          is_ownership(ownership) {}
};

bool valid(Resource resource) noexcept;
bool covers_sources(std::span<const Limit> limits, const Limit& scope,
                    std::size_t direct_return) noexcept;
std::optional<Resource> invalid_limit(std::span<const Limit> limits) noexcept;

struct Amount {
    Resource resource;
    std::size_t bytes;
    std::size_t floor_bytes = 0;
};

struct Reading {
    std::size_t free_bytes = 0;
    std::optional<std::size_t> cap_bytes{};
    std::size_t used_bytes = 0;
    std::optional<std::size_t> accounted_used_bytes{};
};

struct Balance {
    std::vector<Limit> limits;
    uint64_t epoch = 1;
    bool healthy = true;
};

struct Ceiling {
    Resource resource;
    std::size_t floor_bytes;
    std::optional<std::size_t> cap_bytes;
};

struct LedgerState;
class Ledger;

class ScopeLock {
  public:
    ScopeLock() noexcept = default;
    ~ScopeLock() noexcept;
    ScopeLock(ScopeLock&& other) noexcept;
    ScopeLock& operator=(ScopeLock&& other) noexcept;
    ScopeLock(const ScopeLock&) = delete;
    ScopeLock& operator=(const ScopeLock&) = delete;

    template <class ProbeFn>
    void sample(ProbeFn&& observe, bool invalidate_pending = false) {
        if (!owner_) return;
        sample_locked(owner_, std::forward<ProbeFn>(observe), invalidate_pending, indices_,
                      all_scopes_);
    }

    void verify() const;
    void poison() noexcept;
    void unlock() noexcept;

    explicit operator bool() const noexcept { return owner_ != nullptr; }

  private:
    friend class Ledger;
    friend class Reservation;

    struct SampleTarget {
        std::size_t index = 0;
        Limit copy{};
    };
    struct SampleValue {
        std::size_t index = 0;
        std::optional<Reading> reading{};
    };

    ScopeLock(std::shared_ptr<LedgerState> owner, std::vector<std::size_t> indices, bool exclusive,
              bool all_scopes);
    static std::vector<SampleTarget> collect_targets(const std::shared_ptr<LedgerState>& state,
                                                     std::span<const std::size_t> indices,
                                                     bool all_scopes);
    static void commit_samples(const std::shared_ptr<LedgerState>& state,
                               std::span<const SampleValue> samples, bool invalidate_pending);

    template <class ProbeFn>
    static void sample_locked(const std::shared_ptr<LedgerState>& state, ProbeFn&& observe,
                              bool invalidate_pending, std::span<const std::size_t> indices,
                              bool all_scopes) {
        const auto targets = collect_targets(state, indices, all_scopes);
        std::vector<SampleValue> samples;
        samples.reserve(targets.size());
        for (const auto& t : targets) {
            samples.push_back(SampleValue{t.index, observe(t.copy)});
        }
        commit_samples(state, samples, invalidate_pending);
    }

    std::shared_ptr<LedgerState> owner_;
    std::vector<std::size_t> indices_;
    bool exclusive_ = false;
    bool all_scopes_ = false;
};

class Reservation {
  public:
    Reservation() = default;
    ~Reservation() noexcept;
    Reservation(Reservation&& other) noexcept;
    Reservation& operator=(Reservation&& other) noexcept;
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;

    template <class AcquireFn>
    void commit(AcquireFn&& acquire) {
        commit(std::forward<AcquireFn>(acquire), [] {});
    }

    template <class AcquireFn, class UndoFn>
    void commit(AcquireFn&& acquire, UndoFn&& undo) {
        [[maybe_unused]] auto lock = lock_for_commit();
        try {
            validate_commit();
        } catch (...) {
            cancel_and_detach();
            throw;
        }
        try {
            acquire();
        } catch (...) {
            try {
                undo();
            } catch (...) {
                poison_and_detach();
                throw;
            }
            cancel_and_detach();
            throw;
        }
        finish_commit();
    }

    template <class ReleaseFn>
    void release(ReleaseFn&& release_fn) {
        [[maybe_unused]] auto lock = lock_for_release();
        try {
            validate_release();
            release_fn();
        } catch (...) {
            poison_and_detach();
            throw;
        }
        finish_release();
    }

    template <class ReleaseFn>
    void close(ReleaseFn&& release_fn) noexcept {
        try {
            release(std::forward<ReleaseFn>(release_fn));
        } catch (const std::exception& error) {
            std::fprintf(stderr, "memory teardown failed: %s\n", error.what());
        } catch (...) {
            std::fputs("memory teardown failed\n", stderr);
        }
    }

  private:
    friend class Ledger;

    struct Debit {
        std::size_t index = 0;
        std::size_t bytes = 0;
        std::size_t floor_bytes = 0;
    };

    void withdraw() noexcept;
    ScopeLock lock_for_commit();
    void validate_commit();
    void cancel_and_detach() noexcept;
    void poison_and_detach() noexcept;
    void finish_commit() noexcept;
    ScopeLock lock_for_release();
    void validate_release();
    void finish_release() noexcept;

    std::shared_ptr<LedgerState> owner_;
    std::vector<Debit> debits_;
    uint64_t epoch_ = 0;
    bool committed_ = false;
};

class CeilingScope {
  public:
    CeilingScope(Ledger& ledger, std::vector<Ceiling> ceilings);
    ~CeilingScope() noexcept;
    CeilingScope(const CeilingScope&) = delete;
    CeilingScope& operator=(const CeilingScope&) = delete;

  private:
    friend class Ledger;
    friend struct LedgerState;
    std::shared_ptr<LedgerState> ledger_;
    std::vector<Ceiling> ceilings_;
};

class Ledger {
  public:
    using State = LedgerState;
    using ProbeDeviceFn = Limit (*)(Resource);

    explicit Ledger(std::vector<Limit> limits, ProbeDeviceFn probe_device = nullptr);
    ~Ledger() noexcept;
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    [[nodiscard]] Reservation reserve(std::span<const Amount> requests);
    std::optional<Limit> probe(Resource resource) const noexcept;
    Balance snapshot() const;

    template <class ProbeFn>
    void refresh(ProbeFn&& observe, bool invalidate_pending = false,
                 std::span<const Resource> resources = {}) {
        auto lock = lock_resources(resources);
        lock.sample(std::forward<ProbeFn>(observe), invalidate_pending);
    }

    [[nodiscard]] ScopeLock lock_scope(std::optional<Resource> target = {});
    [[nodiscard]] static ScopeLock lock_scope(const std::shared_ptr<State>& state,
                                              std::optional<Resource> target = {});

    void verify(std::span<const Resource> resources = {}) const;
    void fail_cleanup(const char* operation) noexcept;

    std::shared_ptr<State> state() const noexcept { return shared_; }
    static void fail_cleanup(const std::shared_ptr<State>& state, const char* operation) noexcept;

  private:
    friend class CeilingScope;

    void include(Resource resource);
    ScopeLock lock_resources(std::span<const Resource> resources);
    static std::vector<std::size_t> resolve_indices(const std::shared_ptr<State>& state,
                                                    std::span<const Resource> resources);
    static std::vector<std::size_t> resolve_affected_indices(const std::shared_ptr<State>& state,
                                                             Resource target, bool allow_missing);

    std::shared_ptr<State> shared_;
};

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes = 0) noexcept;

struct DeviceObservationInput {
    std::size_t cuda_free_bytes = 0;
    std::optional<std::size_t> nvml_free_bytes{};
    std::size_t total_bytes = 0;
    std::size_t owned_bytes = 0;
    std::optional<std::size_t> nvml_process_usage_bytes{};
    std::optional<std::size_t> external_baseline_used_bytes{};
    std::size_t graph_pool_reserved_bytes = 0;
    std::size_t default_mempool_reserved_bytes = 0;
    bool is_wddm = false;
    bool is_unified_memory = false;
    std::size_t host_total_ram_bytes = 0;
};

Reading observe_device_reading(const DeviceObservationInput& in) noexcept;

}  // namespace seppia::mem
