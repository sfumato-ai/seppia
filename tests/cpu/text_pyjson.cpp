#include "text/pyjson.h"
#include "test_support.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace seppia::text;
using Json = nlohmann::ordered_json;

fs::path find_golden(const char* name) {
  const fs::path from_file = fs::path(__FILE__).parent_path().parent_path() / "golden" / "text" / name;
  if (fs::exists(from_file)) return from_file;
  const fs::path from_cwd = fs::current_path() / "tests" / "golden" / "text" / name;
  if (fs::exists(from_cwd)) return from_cwd;
  return fs::current_path().parent_path() / "tests" / "golden" / "text" / name;
}

Json load_golden(const char* name) {
  const fs::path path = find_golden(name);
  std::ifstream in(path, std::ios::binary);
  SEPPIA_TEST_CHECK(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  return Json::parse(ss.str());
}

}  // namespace

int main() {
  return seppia::test::run("text_pyjson", [] {
    const Json golden = load_golden("pyjson.json");
    for (const Json& e : golden["loads"]) {
      const std::string doc = e["doc"].get<std::string>();
      try {
        const Json v = py::json_loads(doc);
        SEPPIA_TEST_CHECK(e.contains("dumps"));
        SEPPIA_TEST_EQ(py::json_dumps(v), e["dumps"].get<std::string>());
        SEPPIA_TEST_EQ(py::repr(v), e["repr"].get<std::string>());
      } catch (const py::JsonDecodeError& err) {
        SEPPIA_TEST_CHECK(e.contains("error"));
        SEPPIA_TEST_EQ(std::string(err.what()), e["error"].get<std::string>());
      }
    }
    for (const Json& e : golden["float_repr"]) {
      const double v = e["value"].get<double>();
      SEPPIA_TEST_EQ(py::float_repr(v), e["repr"].get<std::string>());
    }
    for (const Json& e : golden["str_repr"]) {
      const std::string s = e["value"].get<std::string>();
      SEPPIA_TEST_EQ(py::str_repr(s), e["repr"].get<std::string>());
    }
    for (const Json& e : golden["parse_float"]) {
      const std::string s = e["text"].get<std::string>();
      const auto v = py::parse_float(s);
      const std::string got = v ? py::float_repr(*v) : "None";
      const std::string want = e["value"].is_null() ? "None" : e["value"].get<std::string>();
      SEPPIA_TEST_EQ(got, want);
    }
    const std::string deep = std::string(905, '[') + std::string(905, ']');
    SEPPIA_TEST_THROWS(py::json_loads(deep), py::JsonDecodeError);
  });
}
