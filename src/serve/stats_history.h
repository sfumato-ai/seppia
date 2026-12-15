#pragma once

#include "serve/openai.h"

#include <cstddef>
#include <functional>
#include <memory>

namespace seppia::serve {

class StatsHistory {
  public:
    using SampleFn = std::function<Json()>;

    StatsHistory(SampleFn sample, std::size_t capacity, double interval_s);
    ~StatsHistory();

    StatsHistory(const StatsHistory&) = delete;
    StatsHistory& operator=(const StatsHistory&) = delete;

    void start();
    void stop();
    Json snapshot_json() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::serve
