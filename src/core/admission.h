#pragma once

#include "seppia/admission.h"

#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::admission {

struct Exhausted : std::runtime_error {
    Resource resource;
    std::optional<std::size_t> shortfall_bytes;
    std::size_t demand_bytes;

    Exhausted(Resource target, const char* operation, std::optional<std::size_t> shortfall = {},
              std::size_t demand = 0)
        : std::runtime_error(operation), resource(target), shortfall_bytes(shortfall),
          demand_bytes(demand) {}
};

bool valid(Resource resource) noexcept;
bool covers_sources(std::span<const Limit> limits, const Limit& scope, std::size_t direct_return) noexcept;
std::optional<Resource> invalid_limit(std::span<const Limit> limits) noexcept;

struct Amount {
    Resource resource;
    std::size_t bytes;
};

struct Reading {
    std::size_t free_bytes;
    std::size_t floor_bytes;
};

struct Balance {
    std::vector<Limit> limits;
    uint64_t epoch = 1;
    bool healthy = true;
};

class Ledger {
  public:
    using Action = std::function<void()>;
    using Discover = std::function<Limit(Resource)>;
    using Probe = std::function<std::optional<Reading>(const Limit&)>;

    class Grant {
      public:
        Grant() = default;
        ~Grant() noexcept;
        Grant(Grant&& other) noexcept;
        Grant& operator=(Grant&& other) noexcept;
        Grant(const Grant&) = delete;
        Grant& operator=(const Grant&) = delete;

        void back(const Action& acquire, const Action& undo = {});
        void release(const Action& fence_and_return);
        void teardown(const Action& fence_and_return) noexcept;

      private:
        friend class Ledger;
        void withdraw() noexcept;

        Ledger* owner_ = nullptr;
        std::vector<std::pair<std::size_t, std::size_t>> debits_;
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
        Ledger& ledger_;
        std::vector<Ceiling> ceilings_;
    };

    explicit Ledger(std::vector<Limit> limits, Discover discover = {});
    [[nodiscard]] Grant reserve(std::span<const Amount> requests);
    Balance snapshot() const;
    void refresh(const Probe& observe, bool invalidate_pending = false);
    void opaque(const Action& fence, const Probe& observe, const Action& operation);
    void verify() const;

  private:
    void include(Resource resource);
    void update_ceilings() noexcept;
    void sample(const Probe& observe, bool invalidate_pending = false);
    void check_healthy() const;
    void poison() noexcept;

    std::mutex transitions_;
    mutable std::mutex stats_;
    Balance state_;
    Discover discover_;
    std::vector<Ceiling> defaults_;
    std::vector<Budget*> budgets_;
};

}  // namespace seppia::admission
