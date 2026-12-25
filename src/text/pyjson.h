#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::text::py {

using Json = nlohmann::ordered_json;

struct JsonDecodeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

Json json_loads(std::string_view text, bool strict_json = false);
std::string json_dumps(const Json& value, bool strict_json = false);
void append_json_escaped(std::string& out, std::string_view text);
std::string float_repr(double value);
std::string str_repr(std::string_view text);
std::string repr(const Json& value);
std::optional<double> parse_float(std::string_view text);
bool truthy(const Json& value);

}  // namespace seppia::text::py
