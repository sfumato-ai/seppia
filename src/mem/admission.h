#pragma once

#include "core/os.h"
#include "seppia/admission.h"

#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::admission {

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
};

struct Balance {
    std::vector<Limit> limits;
    uint64_t epoch = 1;
    bool healthy = true;
};

class Ledger {
  public:
    struct State;
    using DiscoverFn = Limit (*)(Resource);

    class GateToken {
      public:
        GateToken() noexcept = default;
        ~GateToken() noexcept;
        GateToken(GateToken&& other) noexcept;
        GateToken& operator=(GateToken&& other) noexcept;
        GateToken(const GateToken&) = delete;
        GateToken& operator=(const GateToken&) = delete;

      private:
        friend class Ledger;
        GateToken(std::shared_ptr<State> owner, std::vector<std::size_t> indices, bool exclusive,
                  bool all_scopes);
        void release() noexcept;

        std::shared_ptr<State> owner_;
        std::vector<std::size_t> indices_;
        bool exclusive_ = false;
        bool all_scopes_ = false;
    };

    class Grant {
      public:
        Grant() = default;
        ~Grant() noexcept;
        Grant(Grant&& other) noexcept;
        Grant& operator=(Grant&& other) noexcept;
        Grant(const Grant&) = delete;
        Grant& operator=(const Grant&) = delete;

        template <class AcquireFn>
        void back(AcquireFn&& acquire) {
            back(std::forward<AcquireFn>(acquire), [] {});
        }

        template <class AcquireFn, class UndoFn>
        void back(AcquireFn&& acquire, UndoFn&& undo) {
            auto guard = start_back();
            bool started = false;
            try {
                validate_back_locked();
                started = true;
                acquire();
            } catch (...) {
                if (started) {
                    try {
                        undo();
                    } catch (...) {
                        poison_and_detach();
                        throw;
                    }
                }
                cancel_and_detach();
                throw;
            }
            commit_back_locked();
            (void)guard;
        }

        template <class FenceAndReturnFn>
        void release(FenceAndReturnFn&& fence_and_return) {
            auto guard = start_release();
            try {
                validate_release_locked();
                fence_and_return();
            } catch (...) {
                poison_and_detach();
                throw;
            }
            commit_release_locked();
            (void)guard;
        }

        template <class FenceAndReturnFn>
        void teardown(FenceAndReturnFn&& fence_and_return) noexcept {
            try {
                release(std::forward<FenceAndReturnFn>(fence_and_return));
            } catch (const std::exception& error) {
                std::fprintf(stderr, "memory teardown failed: %s\n", error.what());
            } catch (...) {
                std::fputs("memory teardown failed\n", stderr);
            }
        }

      private:
        friend class Ledger;
        void withdraw() noexcept;
        GateToken start_back();
        void validate_back_locked();
        void cancel_and_detach() noexcept;
        void poison_and_detach() noexcept;
        void commit_back_locked() noexcept;
        GateToken start_release();
        void validate_release_locked();
        void commit_release_locked() noexcept;

        struct Debit {
            std::size_t index = 0;
            std::size_t bytes = 0;
            std::size_t floor_bytes = 0;
        };

        std::shared_ptr<State> owner_;
        std::vector<Debit> debits_;
        uint64_t epoch_ = 0;
        bool backed_ = false;
    };

    struct Ceiling {
        Resource resource;
        std::size_t floor_bytes;
        std::optional<std::size_t> cap_bytes;
    };

    class Budget {
      public:
        Budget(Ledger& ledger, std::vector<Ceiling> ceilings);
        ~Budget() noexcept;
        Budget(const Budget&) = delete;
        Budget& operator=(const Budget&) = delete;

      private:
        friend class Ledger;
        std::shared_ptr<State> ledger_;
        std::vector<Ceiling> ceilings_;
    };

    explicit Ledger(std::vector<Limit> limits, DiscoverFn discover = nullptr);
    ~Ledger() noexcept;
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    [[nodiscard]] Grant reserve(std::span<const Amount> requests);
    std::optional<Limit> inspect(Resource resource) const noexcept;
    Balance snapshot() const;

    template <class ProbeFn>
    void refresh(ProbeFn&& observe, bool invalidate_pending = false,
                 std::span<const Resource> resources = {}) {
        const bool all_scopes = resources.empty();
        std::vector<std::size_t> indices = resolve_indices(shared_, resources);
        const auto guard = acquire_exclusive(shared_, indices, all_scopes);
        sample_scope(shared_, std::forward<ProbeFn>(observe), invalidate_pending, indices,
                     all_scopes);
        (void)guard;
    }

    template <class FenceFn, class ProbeFn, class OpFn>
    void opaque(FenceFn&& fence, ProbeFn&& observe, OpFn&& operation,
                std::optional<Resource> target = {}) {
        if (target) include(*target);
        const bool all_scopes = !target.has_value();
        std::vector<std::size_t> indices =
            target ? resolve_affected_indices(shared_, *target, false) : std::vector<std::size_t>{};
        const auto guard = acquire_exclusive(shared_, indices, all_scopes);
        const auto boundary = [&] {
            try {
                fence();
                sample_scope(shared_, observe, false, indices, all_scopes);
            } catch (...) {
                poison_state(shared_);
                throw;
            }
        };
        boundary();
        verify_scope(shared_, indices, all_scopes);
        std::exception_ptr error;
        try {
            operation();
        } catch (...) {
            error = std::current_exception();
        }
        boundary();
        if (error) {
            try {
                std::rethrow_exception(error);
            } catch (const Exhausted&) {
                verify_scope(shared_, indices, all_scopes);
                throw;
            }
        }
        verify_scope(shared_, indices, all_scopes);
        (void)guard;
    }

    template <class FenceFn, class ProbeFn, class ReleaseFn>
    static void release_opaque(const std::shared_ptr<State>& state, FenceFn&& fence,
                               ProbeFn&& observe, ReleaseFn&& release_fn,
                               std::optional<Resource> target = {}) {
        if (!state) return;
        bool all_scopes = !target.has_value();
        std::vector<std::size_t> indices;
        if (target) {
            indices = resolve_affected_indices(state, *target, true);
            if (indices.empty()) all_scopes = true;
        }
        const auto guard = acquire_exclusive(state, indices, all_scopes);
        try {
            fence();
            std::exception_ptr error;
            try {
                release_fn();
            } catch (...) {
                error = std::current_exception();
            }
            fence();
            sample_scope(state, observe, false, indices, all_scopes);
            if (error) std::rethrow_exception(error);
        } catch (...) {
            poison_state(state);
            throw;
        }
        (void)guard;
    }

    template <class FenceFn, class ProbeFn, class ReleaseFn>
    void release_opaque(FenceFn&& fence, ProbeFn&& observe, ReleaseFn&& release_fn,
                        std::optional<Resource> target = {}) {
        release_opaque(shared_, std::forward<FenceFn>(fence), std::forward<ProbeFn>(observe),
                       std::forward<ReleaseFn>(release_fn), target);
    }

    void verify(std::span<const Resource> resources = {}) const;
    void fail_cleanup(const char* operation) noexcept;

    std::shared_ptr<State> state() const noexcept { return shared_; }
    static void fail_cleanup(const std::shared_ptr<State>& state, const char* operation) noexcept;

  private:
    struct SampleTarget {
        std::size_t index = 0;
        Limit copy{};
    };
    struct SampleResult {
        std::size_t index = 0;
        std::optional<Reading> reading{};
    };

    void include(Resource resource);
    static std::vector<std::size_t> resolve_indices(const std::shared_ptr<State>& state,
                                                    std::span<const Resource> resources);
    static std::vector<std::size_t> resolve_affected_indices(const std::shared_ptr<State>& state,
                                                             Resource target, bool allow_missing);
    static GateToken acquire_exclusive(const std::shared_ptr<State>& state,
                                       std::vector<std::size_t> indices, bool all_scopes);
    static std::vector<SampleTarget> collect_sample_targets(const std::shared_ptr<State>& state,
                                                            std::span<const std::size_t> indices,
                                                            bool all_scopes);
    static void commit_sample_results(const std::shared_ptr<State>& state,
                                      std::span<const SampleResult> results,
                                      bool invalidate_pending);
    static void verify_scope(const std::shared_ptr<State>& state,
                             std::span<const std::size_t> indices, bool all_scopes);
    static void poison_state(const std::shared_ptr<State>& state) noexcept;

    template <class ProbeFn>
    static void sample_scope(const std::shared_ptr<State>& state, ProbeFn&& observe,
                             bool invalidate_pending, std::span<const std::size_t> indices,
                             bool all_scopes) {
        const auto targets = collect_sample_targets(state, indices, all_scopes);
        std::vector<SampleResult> results;
        results.reserve(targets.size());
        for (const auto& t : targets) {
            results.push_back(SampleResult{t.index, observe(t.copy)});
        }
        commit_sample_results(state, results, invalidate_pending);
    }

    std::shared_ptr<State> shared_;
};

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes = 0) noexcept;

}  // namespace seppia::admission

namespace seppia::cuda {

struct DeviceObservationInput {
    std::size_t reported_free_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t owned_bytes = 0;
    std::optional<std::size_t> nvml_process_usage_bytes{};
    std::optional<std::size_t> external_baseline_used_bytes{};
    std::size_t graph_pool_reserved_bytes = 0;
    std::size_t default_mempool_reserved_bytes = 0;
    bool is_unified_memory = false;
    std::size_t host_total_ram_bytes = 0;
};

admission::Reading observe_device_reading(const DeviceObservationInput& in) noexcept;

}  // namespace seppia::cuda
