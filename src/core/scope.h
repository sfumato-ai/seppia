#pragma once

#include <type_traits>
#include <utility>

namespace seppia::core {

template <class T>
class ScopedRestore {
  public:
    ScopedRestore(T& target, T next)
        : target_(target), saved_(std::exchange(target, std::move(next))) {}
    explicit ScopedRestore(T& target) : target_(target), saved_(target) {}

    ScopedRestore(const ScopedRestore&) = delete;
    ScopedRestore& operator=(const ScopedRestore&) = delete;
    ScopedRestore(ScopedRestore&&) = delete;
    ScopedRestore& operator=(ScopedRestore&&) = delete;

    ~ScopedRestore() noexcept { target_ = std::move(saved_); }

  private:
    T& target_;
    T saved_;
};

template <class T>
ScopedRestore(T&, T) -> ScopedRestore<T>;
template <class T>
ScopedRestore(T&) -> ScopedRestore<T>;

template <class Fn>
class ScopeRollback {
  public:
    explicit ScopeRollback(Fn&& fn) noexcept : fn_(std::move(fn)) {}

    ScopeRollback(const ScopeRollback&) = delete;
    ScopeRollback& operator=(const ScopeRollback&) = delete;
    ScopeRollback(ScopeRollback&&) = delete;
    ScopeRollback& operator=(ScopeRollback&&) = delete;

    ~ScopeRollback() noexcept {
        try {
            fn_();
        } catch (...) {
        }
    }

  private:
    Fn fn_;
};

template <class Fn>
ScopeRollback(Fn&&) -> ScopeRollback<std::decay_t<Fn>>;

}  // namespace seppia::core
