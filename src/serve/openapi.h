#pragma once

#include "serve/openai.h"

#include <string>

namespace seppia::serve {

Json build_openapi_spec();
const std::string& openapi_spec_json();

}  // namespace seppia::serve
