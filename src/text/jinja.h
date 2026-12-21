#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::text {

struct TemplateError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RenderedPart {
    std::string text;
    bool is_literal = false;
};

struct RenderedParts {
    std::string text;
    std::vector<RenderedPart> parts;
};

class JinjaTemplate {
  public:
    explicit JinjaTemplate(const std::string& source);
    RenderedParts render_parts(const nlohmann::ordered_json& context) const;
    std::string render(const nlohmann::ordered_json& context) const;

  private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace seppia::text
