#pragma once

#include "seppia/tier.h"

#include <cstddef>
#include <filesystem>
#include <memory>

namespace seppia::tier::disk {

std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes,
                            const Fingerprint& fingerprint);

}  // namespace seppia::tier::disk
