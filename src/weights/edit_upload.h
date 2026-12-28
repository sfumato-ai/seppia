#pragma once

#include "weights/edit.h"

namespace seppia::weights {

edit::Plan upload_edit(const ParsedEditPlan& parsed, Stream stream, const ModelConfig& config);

}  // namespace seppia::weights
