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

Json load_golden(const char* name) {
    const fs::path path = seppia::test::golden_path(std::string("text/") + name);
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

        const std::string deep_arr = std::string(1000, '[') + "1" + std::string(1000, ']');
        SEPPIA_TEST_THROWS(py::json_loads(deep_arr), py::JsonDecodeError);

        std::string deep_obj;
        deep_obj.reserve(6005);
        for (int i = 0; i < 1000; ++i) deep_obj += "{\"a\":";
        deep_obj += "1";
        deep_obj.append(1000, '}');
        SEPPIA_TEST_THROWS(py::json_loads(deep_obj), py::JsonDecodeError);
    });
}
