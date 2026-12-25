#pragma once

#include "seppia/admission.h"

#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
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
bool covers_sources(std::span<const Limit> limits, const Limit& scope, std::size_t direct_return) noexcept;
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

    explicit Ledger(std::vector<Limit> limits, Discover discover = {});
    ~Ledger() noexcept;
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    [[nodiscard]] Grant reserve(std::span<const Amount> requests);
    std::optional<Limit> inspect(Resource resource) const noexcept;
    Balance snapshot() const;
    void refresh(const Probe& observe, bool invalidate_pending = false,
                 std::span<const Resource> resources = {});
    void opaque(const Action& fence, const Probe& observe, const Action& operation,
                std::optional<Resource> target = {});
    void release_opaque(const Action& fence, const Probe& observe, const Action& release,
                        std::optional<Resource> target = {});
    void verify(std::span<const Resource> resources = {}) const;
    void fail_cleanup(const char* operation) noexcept;

    std::shared_ptr<State> state() const noexcept { return shared_; }
    static void release_opaque(const std::shared_ptr<State>& state, const Action& fence,
                               const Probe& observe, const Action& release,
                               std::optional<Resource> target = {});
    static void fail_cleanup(const std::shared_ptr<State>& state, const char* operation) noexcept;

  private:
    void include(Resource resource);
    std::shared_ptr<State> shared_;
};

}  // namespace seppia::admission
