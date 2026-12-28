#pragma once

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

}  // namespace seppia::core
