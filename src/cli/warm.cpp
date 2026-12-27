#include "cli/warm.h"

#include "cli/opencode.h"
#include "core/json.h"
#include "core/math.h"
#include "core/os.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace seppia::cli::warm {
namespace {

constexpr std::array<std::string_view, 4> k_tail_probes = {
    "\nHere is some useful information about the environment you are running in:\n<env>\n  Working directory: /",
    "\n\nZ9",
    " q",
    "",
};

constexpr std::array<std::string_view, 4> k_user_probes = {"a", "Z", "1", " ?"};

Json probe_messages(const Plan& plan, std::size_t k) {
    Json msgs = plan.messages;
    if (plan.vary_tail) {
        Json* last_system = nullptr;
        for (Json& m : msgs) {
            if (m.value("role", "") == "system" && m["content"].is_string()) last_system = &m;
        }
        if (last_system == nullptr) throw std::invalid_argument("warmup: preset has no system message");
        if (k_tail_probes[k].empty()) {
            msgs.push_back(Json{{"role", "system"}, {"content", "<env>"}});
        } else {
            (*last_system)["content"] = (*last_system)["content"].get<std::string>() + std::string(k_tail_probes[k]);
        }
    }
    msgs.push_back(Json{{"role", "user"}, {"content", std::string(k_user_probes[k])}});
    return msgs;
}

}

Plan preset(std::string_view name) {
    if (name == "none") return Plan{};
    if (name != "opencode" && name != "opencode-build" && name != "opencode-plan") {
        throw std::invalid_argument("warmup: unknown preset '" + std::string(name) +
                                    "' (expected opencode, opencode-build, opencode-plan, none)");
    }
    Plan plan;
    plan.tools = opencode::tools(name == "opencode-plan" ? opencode::Agent::plan : opencode::Agent::build);
    plan.messages = Json::array({Json{{"role", "system"}, {"content", std::string(opencode::system_prompt())}}});
    plan.vary_tail = true;
    return plan;
}

Plan load(const std::filesystem::path& file) {
    const Json body = parse::json_checked<Json>(os::read_text(file));
    if (!body.is_object()) throw std::invalid_argument("warmup: " + file.string() + " must hold a JSON object");
    Plan plan;
    if (const auto it = body.find("tools"); it != body.end() && !it->is_null()) {
        if (!it->is_array()) throw std::invalid_argument("warmup: 'tools' must be an array");
        plan.tools = *it;
    }
    if (const auto it = body.find("messages"); it != body.end() && !it->is_null()) {
        if (!it->is_array()) throw std::invalid_argument("warmup: 'messages' must be an array");
        plan.messages = *it;
    } else if (const auto sys = body.find("system"); sys != body.end() && sys->is_string()) {
        plan.messages = Json::array({Json{{"role", "system"}, {"content", *sys}}});
    }
    if (const auto it = body.find("reasoning_effort"); it != body.end()) plan.effort = *it;
    if (plan.messages.empty() && plan.tools.empty()) {
        throw std::invalid_argument("warmup: " + file.string() + " has no 'messages', 'system', or 'tools'");
    }
    return plan;
}

std::vector<int32_t> prefix(const text::ChatFormat& fmt, const Plan& plan) {
    if (plan.messages.empty() && plan.tools.empty()) {
        throw std::invalid_argument("warmup: nothing to warm (preset none needs --messages FILE)");
    }
    text::ChatOptions opts;
    opts.reasoning_effort = plan.effort;
    opts.enable_thinking = true;
    std::vector<int32_t> common;
    std::size_t shortest = 0;
    for (std::size_t k = 0; k < k_user_probes.size(); ++k) {
        const std::vector<int32_t> ids = fmt.render(probe_messages(plan, k), plan.tools, opts).ids;
        if (k == 0) {
            common = ids;
            shortest = ids.size();
            continue;
        }
        const auto diverge = std::mismatch(common.begin(), common.end(), ids.begin(), ids.end()).first;
        common.erase(diverge, common.end());
        shortest = std::min(shortest, ids.size());
    }
    if (common.empty()) throw std::runtime_error("warmup: rendered probes share no common token prefix");
    if (common.size() >= shortest) throw std::runtime_error("warmup: warmed prefix is not a strict prefix");
    return common;
}

uint64_t digest(std::span<const int32_t> ids) noexcept { return math::fnv1a64(ids.data(), ids.size_bytes()); }

}
