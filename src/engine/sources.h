#pragma once

#include <cstdint>
#include <memory>

namespace seppia {

namespace models {
inline namespace v084 {
struct FootprintProbeInput;
}
struct VisionSource;
}

struct ResolvedOptions;

inline namespace v084 {

class Sources {
  public:
    static Sources capture(const ResolvedOptions& resolved,
                           const models::FootprintProbeInput& probe,
                           const models::VisionSource& vision);

    uint64_t id() const noexcept;
    void revalidate() const;

  private:
    struct Inventory;
    std::shared_ptr<const Inventory> files_;
};

}  // namespace v084
}  // namespace seppia
