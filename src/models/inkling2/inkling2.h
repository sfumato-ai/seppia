#pragma once

#include "models/common/model.h"

#include <memory>

namespace seppia::models::inkling2 {

void register_family();
std::unique_ptr<models::Model> open(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);

}
