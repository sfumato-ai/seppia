#pragma once

#include "seppia/tier.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>

namespace seppia::tier::disk {

struct OpenOptions {
    std::size_t fail_write_after_bytes = 0;
    bool fail_open_temp = false;
    bool fail_no_space = false;
};

std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes,
                            const Fingerprint& fingerprint, OpenOptions options = {});

std::optional<uint64_t> put(Store& store, Entry entry, std::span<const std::byte> blob);
bool get(Store& store, uint64_t id, std::span<std::byte> out_blob);
void evict(Store& store, uint64_t id);

}
