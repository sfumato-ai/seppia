#pragma once

#include <cstdint>
#include <memory>

namespace seppia {

namespace models {
struct FootprintProbeInput;
struct VisionSource;
}

struct ResolvedOptions;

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

}  // namespace seppia
