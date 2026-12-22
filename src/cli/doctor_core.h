#pragma once

#include "cli/doctor.h"

#include <filesystem>

namespace seppia::cli {

DoctorModelReport probe_doctor_model(const std::filesystem::path& path);

}  // namespace seppia::cli
