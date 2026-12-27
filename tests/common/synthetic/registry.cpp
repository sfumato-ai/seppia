#include "synthetic/synthetic_api.h"

#include "core/math.h"
#include "test_chat_format.h"

#include "synthetic_headers.inc"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace seppia::test::synthetic {

std::span<const SyntheticFamily> registered_families() noexcept {
    static const SyntheticFamily k_families[] = {
#include "synthetic_entries.inc"
    };
    return k_families;
}

const SyntheticFamily* find_family(models::ArchFamily id) noexcept {
    for (const SyntheticFamily& sf : registered_families()) {
        if (sf.id == id) return &sf;
    }
    return nullptr;
}

std::vector<kv::Format> supported_kv_formats(const models::FamilyCaps& caps) {
    std::vector<kv::Format> out;
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        if (caps.supports_kv(fmt)) out.push_back(fmt);
    }
    return out;
}

std::vector<kv::Format> unsupported_kv_formats(const models::FamilyCaps& caps) {
    std::vector<kv::Format> out;
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        if (!caps.supports_kv(fmt)) out.push_back(fmt);
    }
    return out;
}

std::vector<draft::Kind> supported_drafters(const models::FamilyCaps& caps) {
    std::vector<draft::Kind> out;
    for (const auto& [name, kind] : draft::k_kind_names) {
        (void)name;
        if (caps.supports_drafter(kind)) out.push_back(kind);
    }
    return out;
}

std::vector<draft::Kind> unsupported_drafters(const models::FamilyCaps& caps) {
    std::vector<draft::Kind> out;
    for (const auto& [name, kind] : draft::k_kind_names) {
        (void)name;
        if (!caps.supports_drafter(kind)) out.push_back(kind);
    }
    return out;
}

text::ChatFormat build_chat_format(const SyntheticFamily& sf) {
    const models::Family* fam = models::find_family(sf.id);
    if (fam == nullptr || fam->chat_dialect == nullptr) {
        throw std::runtime_error("synthetic::build_chat_format: missing family dialect for " +
                                 std::string(sf.name));
    }
    const text::ChatDialect& dialect = fam->chat_dialect();
    if (sf.chat_samples != nullptr) {
        const ChatSamples samples = sf.chat_samples();
        if (!samples.chat_template.empty() && !samples.special_tokens.empty()) {
            std::vector<std::string_view> views;
            views.reserve(samples.special_tokens.size());
            for (const std::string& tok : samples.special_tokens) views.push_back(tok);
            return make_chat_format(views, samples.chat_template, dialect);
        }
    }

    std::vector<std::string_view> specials;
    const auto push_unique = [&](std::string_view tok) {
        if (tok.empty()) return;
        if (std::find(specials.begin(), specials.end(), tok) == specials.end()) {
            specials.push_back(tok);
        }
    };
    push_unique(dialect.probe_token);
    push_unique(dialect.probe_token_alt);
    push_unique(dialect.turn_open);
    push_unique(dialect.turn_close);
    push_unique(dialect.text_channel);
    push_unique(dialect.thinking_channel);
    push_unique(dialect.tool_json_channel);
    push_unique(dialect.tool_text_channel);
    push_unique(dialect.tool_error_channel);
    push_unique(dialect.think_open);
    push_unique(dialect.think_close);
    push_unique(dialect.tool_open);
    push_unique(dialect.tool_close);
    push_unique(dialect.image_placeholder);
    push_unique(dialect.image_start);
    push_unique(dialect.image_end);
    push_unique(dialect.tool_args_sep);
    push_unique(dialect.tool_call_id_sep);
    push_unique(dialect.message_sep);
    for (std::string_view s : dialect.required_stops) push_unique(s);
    for (std::string_view s : dialect.optional_stops) push_unique(s);
    for (std::string_view s : dialect.grammar_hard_stops) push_unique(s);
    for (std::string_view s : dialect.required_template_tokens) push_unique(s);

    std::string gen_tmpl;
    if (!dialect.fallback_template.empty()) {
        gen_tmpl = std::string(dialect.fallback_template);
    } else if (dialect.framing == text::ChatFraming::structured_header) {
        gen_tmpl =
            "{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}" +
            std::string(dialect.turn_open) +
            "{%- if not enable_thinking -%}" + std::string(dialect.text_channel) +
            "{%- else -%}" + std::string(dialect.thinking_channel) +
            "{%- endif -%}{%- endif -%}";
    } else if (dialect.framing == text::ChatFraming::recipient_header) {
        gen_tmpl =
            "{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}" +
            std::string(dialect.turn_open) + std::string(dialect.recipient_prefix) +
            "{%- if not enable_thinking -%}" + std::string(dialect.text_channel) +
            "{%- else -%}" + std::string(dialect.thinking_channel) +
            "{%- endif -%}" + std::string(dialect.message_sep) + "{%- endif -%}";
    } else {
        gen_tmpl =
            "{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}assistant: {%- endif -%}";
    }
    return make_chat_format(specials, gen_tmpl, dialect);
}

std::vector<int32_t> make_prompt_tokens(const CheckpointPaths& cp, int vocab_size, int count,
                                        uint64_t seed) {
    std::vector<int32_t> out;
    out.reserve(static_cast<std::size_t>(std::max(count, 0)));
    uint64_t s = seed ? seed : 0x5E991A001ULL;
    const int safe_vocab = std::max(vocab_size, 64);
    for (int i = 0; i < count; ++i) {
        s = math::splitmix64(s);
        if (!cp.prompt_seed_tokens.empty()) {
            out.push_back(cp.prompt_seed_tokens[s % cp.prompt_seed_tokens.size()]);
        } else {
            int32_t id = static_cast<int32_t>(16 + (s % static_cast<uint64_t>(safe_vocab - 32)));
            if (id == cp.eos_token_id || id == cp.image_placeholder_token_id) id = 17;
            out.push_back(id);
        }
    }
    return out;
}

}  // namespace seppia::test::synthetic
