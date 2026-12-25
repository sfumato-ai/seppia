#include "text/jinja.h"

#include <jinja/lexer.h>
#include <jinja/parser.h>
#include <jinja/runtime.h>

#include <cstdint>
#include <limits>

namespace seppia::text {
namespace {

constexpr std::size_t k_max_template_steps = 1000000;
constexpr int k_max_convert_json_depth = 64;

struct Raised {
    std::string message;
};

jinja::value convert_json(const nlohmann::ordered_json& input, bool is_literal, int depth = 0) {
    using namespace jinja;
    if (depth > k_max_convert_json_depth) {
        throw std::invalid_argument("template context JSON nesting depth limit exceeded");
    }
    if (input.is_null()) return mk_val<value_none>();
    if (input.is_boolean()) return mk_val<value_bool>(input.get<bool>());
    if (input.is_number_float()) return mk_val<value_float>(input.get<double>());
    if (input.is_number_unsigned()) {
        const auto number = input.get<std::uint64_t>();
        if (number > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            return mk_val<value_float>(static_cast<double>(number));
        }
        return mk_val<value_int>(static_cast<std::int64_t>(number));
    }
    if (input.is_number_integer()) return mk_val<value_int>(input.get<std::int64_t>());
    if (input.is_string()) {
        return mk_val<value_string>(
            jinja::string(input.get_ref<const std::string&>(), 0, is_literal));
    }
    if (input.is_array()) {
        auto array = mk_val<value_array>();
        for (const auto& item : input) array->push_back(convert_json(item, is_literal, depth + 1));
        return array;
    }
    if (input.is_object()) {
        auto object = mk_val<value_object>();
        for (const auto& item : input.items()) {
            object->insert(mk_val<value_string>(jinja::string(item.key(), 0, is_literal)),
                           convert_json(item.value(), is_literal, depth + 1));
        }
        return object;
    }
    throw std::invalid_argument("unsupported template JSON value");
}

}  // namespace

struct JinjaTemplate::Impl {
    std::string source;
    jinja::program program;
};

JinjaTemplate::JinjaTemplate(const std::string& source) {
    try {
        auto impl = std::make_shared<Impl>();
        auto tokens = jinja::lexer().tokenize(source);
        impl->source = std::move(tokens.source);
        tokens.source = impl->source;
        impl->program = jinja::parse_from_tokens(tokens);
        impl_ = std::move(impl);
    } catch (const TemplateError&) {
        throw;
    } catch (const std::exception& error) {
        throw TemplateError(error.what());
    }
}

RenderedParts JinjaTemplate::render_parts(const nlohmann::ordered_json& input) const {
    if (!input.is_object()) throw std::invalid_argument("template context must be an object");
    try {
        jinja::context context(impl_->source);
        std::size_t step_count = 0;
        context.checkpoint = [&step_count] {
            if (++step_count > k_max_template_steps) {
                throw Raised{"template execution step limit exceeded"};
            }
        };
        for (const auto& item : input.items()) {
            const bool is_literal = item.key() != "bos_token" && item.key() != "eos_token";
            context.set_val(item.key(), convert_json(item.value(), is_literal));
        }
        context.set_val("raise_exception",
                        jinja::mk_val<jinja::value_func>("raise_exception", [](const jinja::func_args& args) -> jinja::value {
                                            args.ensure_count(1, 1);
                                            throw Raised{args.get_pos(0)->as_string().str()};
                                        }));
        jinja::runtime runtime(context);
        const auto rendered = jinja::runtime::gather_string_parts(runtime.execute(impl_->program));
        RenderedParts out;
        out.text.reserve(rendered->val_str.byte_size());
        for (const auto& part : rendered->val_str.parts) {
            if (part.val.empty()) continue;
            out.text.append(part.val);
            if (!out.parts.empty() && out.parts.back().is_literal == part.literal) {
                out.parts.back().text.append(part.val);
            } else {
                out.parts.push_back(RenderedPart{part.val, part.literal});
            }
        }
        return out;
    } catch (const Raised& raised) {
        throw TemplateError(raised.message);
    } catch (const std::exception& error) {
        throw TemplateError(error.what());
    }
}

std::string JinjaTemplate::render(const nlohmann::ordered_json& input) const {
    return render_parts(input).text;
}

}  // namespace seppia::text
