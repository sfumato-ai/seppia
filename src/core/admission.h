#pragma once

#include "seppia/admission.h"

#include <stdexcept>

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

}  // namespace seppia::admission
