#pragma once

#include "seppia/engine.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace seppia::cli::sampling {

enum class Origin : uint8_t { builtin, generation_config, gguf };

struct Defaults {
    Sampling values;
    Origin origin = Origin::builtin;
};

Defaults load(const std::filesystem::path& model_path);
std::string_view label(Origin origin) noexcept;
std::string describe(const Sampling& s);

}
