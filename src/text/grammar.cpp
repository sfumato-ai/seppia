#include "text/grammar.h"

#include "core/check.h"
#include "text/unicode.h"

#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::text {
namespace {

constexpr int64_t k_grammar_cache_max_bytes = int64_t{256} << 20;
constexpr int k_grammar_compiler_threads = 4;
constexpr const char* k_json_object_schema = R"({"type":"object"})";
constexpr const char* k_leading_ws_regex = R"([ \n\r\t]{0,4})";

bool contains_token(std::span<const int32_t> ids, int32_t target) noexcept {
    return std::find(ids.begin(), ids.end(), target) != ids.end();
}

void set_allowed_tokens(uint32_t* dst_words, int word_count, std::span<const int32_t> allowed) {
    std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
    for (const int32_t id : allowed) {
        if (id >= 0 && (id >> 5) < word_count) {
            dst_words[id >> 5] |= (uint32_t{1} << (id & 31));
        }
    }
}

std::string escape_ebnf_literal(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (const char ch : s) {
        if (ch == '\\' || ch == '"') out.push_back('\\');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

struct ToolEntry {
    std::string name;
    nlohmann::ordered_json parameters;
};

std::vector<ToolEntry> select_allowed_tools(const ToolChoice& choice,
                                            const nlohmann::ordered_json& tools) {
    std::vector<ToolEntry> out;
    if (!tools.is_array()) return out;
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        const auto fn = t.find("function");
        const nlohmann::ordered_json* obj =
            (fn != t.end() && fn->is_object()) ? &*fn : &t;
        const auto name_it = obj->find("name");
        if (name_it == obj->end() || !name_it->is_string()) continue;
        const std::string& name = name_it->get_ref<const std::string&>();
        if (name.empty()) continue;
        if (choice.kind == ToolChoiceKind::named && name != choice.function_name) continue;
        nlohmann::ordered_json params = nlohmann::ordered_json::object();
        if (const auto pit = obj->find("parameters"); pit != obj->end() && pit->is_object()) {
            params = *pit;
        }
        out.push_back(ToolEntry{name, std::move(params)});
    }
    return out;
}

std::string build_xml_tool_ebnf(const std::vector<ToolEntry>& tools, bool wrap_tags) {
    std::string ebnf;
    if (wrap_tags) {
        ebnf += "root ::= ws \"<tool_call>\" ws \"<function=\" fn_name \">\\n\" param* \"</function>\" ws \"</tool_call>\"\n";
    } else {
        ebnf += "root ::= ws \"<function=\" fn_name \">\\n\" param* \"</function>\" ws\n";
    }
    ebnf += "fn_name ::= ";
    for (std::size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) ebnf += " | ";
        ebnf += escape_ebnf_literal(tools[i].name);
    }
    ebnf += "\n";
    ebnf += "param ::= \"<parameter=\" param_name \">\\n\" param_val \"\\n</parameter>\\n\"\n";
    ebnf += "param_name ::= [A-Za-z0-9_.-]+\n";
    ebnf += "param_val ::= ([^<] | \"<\" [^/] | \"</\" [^p] | \"</p\" [^a])*\n";
    ebnf += "ws ::= [ \\n\\r\\t]{0,4}\n";
    return ebnf;
}

std::string build_json_tool_schema(const ToolEntry& tool) {
    nlohmann::ordered_json args_schema = tool.parameters;
    if (!args_schema.is_object() || args_schema.empty()) {
        args_schema = nlohmann::ordered_json{{"type", "object"}};
    } else if (!args_schema.contains("type")) {
        args_schema["type"] = "object";
    }
    nlohmann::ordered_json schema{
        {"type", "object"},
        {"properties",
         {{"name", {{"const", tool.name}}},
          {"args", std::move(args_schema)}}},
        {"required", nlohmann::ordered_json::array({"name", "args"})},
        {"additionalProperties", false},
    };
    return schema.dump();
}

struct ConstraintConfig {
    int vocab_size = 0;
    std::optional<int32_t> trigger_token;
    bool start_active = true;
    std::vector<int32_t> prefix_tokens;
    std::optional<int32_t> soft_stop_token;
    std::vector<int32_t> hard_stop_ids;
    std::optional<std::vector<int>> override_stop_tokens;
    bool force_hard_stop_after_soft = true;
    bool allow_trailing_after_done = false;
    bool allow_think_turn = false;
    int32_t turn_open_token = -1;
    int32_t think_open_token = -1;
    int32_t tool_channel_token = -1;
};

class GrammarConstraint final : public TokenConstraint {
  public:
    GrammarConstraint(const xgrammar::CompiledGrammar& compiled, ConstraintConfig cfg)
        : matcher_(compiled, cfg.override_stop_tokens),
          vocab_size_(cfg.vocab_size),
          bitmask_words_(xgrammar::GetBitmaskSize(cfg.vocab_size)),
          trigger_token_(cfg.trigger_token),
          prefix_tokens_(std::move(cfg.prefix_tokens)),
          soft_stop_token_(cfg.soft_stop_token),
          hard_stop_ids_(std::move(cfg.hard_stop_ids)),
          force_hard_stop_after_soft_(cfg.force_hard_stop_after_soft),
          allow_trailing_after_done_(cfg.allow_trailing_after_done),
          turn_open_token_(cfg.turn_open_token),
          think_open_token_(cfg.think_open_token),
          tool_channel_token_(cfg.tool_channel_token) {
        if (cfg.allow_think_turn) {
            phase_ = Phase::choose_turn_open;
        } else if (!cfg.start_active) {
            phase_ = Phase::dormant;
        } else if (!prefix_tokens_.empty()) {
            phase_ = Phase::forcing_prefix;
        } else {
            phase_ = Phase::active;
        }
    }

    bool is_active() const noexcept override {
        return phase_ == Phase::choose_turn_open || phase_ == Phase::choose_turn_channel ||
               phase_ == Phase::forcing_prefix || phase_ == Phase::active ||
               phase_ == Phase::forcing_stop;
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count >= bitmask_words_,
                     "grammar: bitmask buffer too small");
        if (phase_ == Phase::dormant || phase_ == Phase::done) return false;
        if (phase_ == Phase::choose_turn_open) {
            const int32_t allowed[1] = {turn_open_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::choose_turn_channel) {
            const int32_t allowed[2] = {think_open_token_, tool_channel_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::forcing_prefix) {
            const int32_t allowed[1] = {prefix_tokens_[prefix_pos_]};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::forcing_stop) {
            set_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            return true;
        }
        if (matcher_.IsTerminated()) return false;

        int64_t shape[1] = {static_cast<int64_t>(bitmask_words_)};
        DLTensor tensor{};
        tensor.data = dst_words;
        tensor.device = DLDevice{kDLCPU, 0};
        tensor.ndim = 1;
        tensor.dtype = xgrammar::GetBitmaskDLType();
        tensor.shape = shape;

        const bool has_mask = matcher_.FillNextTokenBitmask(&tensor);
        if (word_count > bitmask_words_) {
            if (!has_mask) {
                std::memset(dst_words, 0xFF,
                            static_cast<std::size_t>(bitmask_words_) * sizeof(uint32_t));
                const int rem = vocab_size_ & 31;
                if (rem != 0) dst_words[bitmask_words_ - 1] = (uint32_t{1} << rem) - 1u;
            }
            std::memset(dst_words + bitmask_words_, 0,
                        static_cast<std::size_t>(word_count - bitmask_words_) * sizeof(uint32_t));
            return true;
        }
        return has_mask;
    }

    bool try_accept(int32_t token) override {
        if (phase_ == Phase::choose_turn_open) {
            if (token != turn_open_token_) return false;
            history_.push_back(Step{phase_, prefix_pos_, false});
            phase_ = Phase::choose_turn_channel;
            return true;
        }
        if (phase_ == Phase::choose_turn_channel) {
            if (token == tool_channel_token_) {
                history_.push_back(Step{phase_, prefix_pos_, false});
                phase_ = Phase::active;
                return true;
            }
            if (token == think_open_token_) {
                history_.push_back(Step{phase_, prefix_pos_, false});
                phase_ = Phase::dormant;
                return true;
            }
            return false;
        }
        if (phase_ == Phase::dormant) {
            history_.push_back(Step{phase_, prefix_pos_, false});
            if (trigger_token_.has_value() && token == *trigger_token_) {
                prefix_pos_ = 0;
                phase_ = prefix_tokens_.empty() ? Phase::active : Phase::forcing_prefix;
            }
            return true;
        }
        if (phase_ == Phase::forcing_prefix) {
            if (token != prefix_tokens_[prefix_pos_]) return false;
            history_.push_back(Step{phase_, prefix_pos_, false});
            ++prefix_pos_;
            if (prefix_pos_ >= prefix_tokens_.size()) phase_ = Phase::active;
            return true;
        }
        if (phase_ == Phase::active) {
            if (matcher_.IsTerminated() || !matcher_.AcceptToken(token)) return false;
            history_.push_back(Step{phase_, prefix_pos_, true});
            if (matcher_.IsTerminated()) {
                if (force_hard_stop_after_soft_ && soft_stop_token_.has_value() &&
                    token == *soft_stop_token_ && !hard_stop_ids_.empty()) {
                    phase_ = Phase::forcing_stop;
                } else {
                    phase_ = Phase::done;
                }
            }
            return true;
        }
        if (phase_ == Phase::forcing_stop) {
            if (!contains_token(hard_stop_ids_, token)) return false;
            history_.push_back(Step{phase_, prefix_pos_, false});
            phase_ = Phase::done;
            return true;
        }
        if (!allow_trailing_after_done_) return false;
        history_.push_back(Step{Phase::done, prefix_pos_, false});
        return true;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "grammar: accepted token violates active constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "grammar: rollback mark out of range");
        if (mark == cur) return;
        int matcher_steps = 0;
        for (int i = mark; i < cur; ++i) {
            if (history_[static_cast<std::size_t>(i)].matcher_advanced) ++matcher_steps;
        }
        phase_ = history_[static_cast<std::size_t>(mark)].prev_phase;
        prefix_pos_ = history_[static_cast<std::size_t>(mark)].prev_prefix_pos;
        history_.resize(static_cast<std::size_t>(mark));
        if (matcher_steps > 0) matcher_.Rollback(matcher_steps);
    }

  private:
    enum class Phase : uint8_t {
        choose_turn_open,
        choose_turn_channel,
        dormant,
        forcing_prefix,
        active,
        forcing_stop,
        done,
    };

    struct Step {
        Phase prev_phase = Phase::dormant;
        std::size_t prev_prefix_pos = 0;
        bool matcher_advanced = false;
    };

    xgrammar::GrammarMatcher matcher_;
    int vocab_size_ = 0;
    int bitmask_words_ = 0;
    std::optional<int32_t> trigger_token_;
    std::vector<int32_t> prefix_tokens_;
    std::size_t prefix_pos_ = 0;
    std::optional<int32_t> soft_stop_token_;
    std::vector<int32_t> hard_stop_ids_;
    bool force_hard_stop_after_soft_ = true;
    bool allow_trailing_after_done_ = false;
    int32_t turn_open_token_ = -1;
    int32_t think_open_token_ = -1;
    int32_t tool_channel_token_ = -1;
    Phase phase_ = Phase::dormant;
    std::vector<Step> history_;
};

class ThinkingBudgetConstraint final : public TokenConstraint {
  public:
    ThinkingBudgetConstraint(int budget_tokens, std::optional<int32_t> think_open_token,
                             int32_t think_close_token, bool start_in_thinking,
                             std::vector<int32_t> banned_in_thinking, int32_t tool_open_token,
                             int32_t tool_close_token, const Tokenizer* tokenizer,
                             std::shared_ptr<TokenConstraint> inner)
        : budget_tokens_(budget_tokens),
          think_open_token_(think_open_token),
          think_close_token_(think_close_token),
          banned_in_thinking_(std::move(banned_in_thinking)),
          tool_open_token_(tool_open_token),
          tool_close_token_(tool_close_token),
          tokenizer_(tokenizer),
          inner_(std::move(inner)),
          phase_(start_in_thinking ? Phase::thinking : Phase::waiting_open) {}

    bool is_active() const noexcept override {
        if (phase_ == Phase::forcing_close || masks_stops()) return true;
        return inner_ != nullptr && inner_->is_active();
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count > 0,
                     "thinking_budget: invalid bitmask buffer");
        if (phase_ == Phase::forcing_close) {
            const int32_t allowed[1] = {think_close_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (masks_stops()) {
            const bool inner_set =
                inner_ != nullptr && inner_->is_active() && inner_->fill_bitmask(dst_words, word_count);
            if (!inner_set) {
                std::memset(dst_words, 0xFF, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            }
            for (const int32_t id : banned_in_thinking_) {
                if (id >= 0 && (id >> 5) < word_count) dst_words[id >> 5] &= ~(uint32_t{1} << (id & 31));
            }
            return true;
        }
        if (inner_ != nullptr && inner_->is_active()) {
            return inner_->fill_bitmask(dst_words, word_count);
        }
        return false;
    }

    bool try_accept(int32_t token) override {
        const int inner_mark = inner_ != nullptr ? inner_->checkpoint() : 0;
        if (phase_ == Phase::forcing_close) {
            if (token != think_close_token_) return false;
            if (inner_ != nullptr && !inner_->try_accept(token)) return false;
            push_step(inner_mark);
            phase_ = Phase::done;
            return true;
        }
        if (masks_stops() && std::ranges::find(banned_in_thinking_, token) != banned_in_thinking_.end()) {
            return false;
        }
        if (inner_ != nullptr && !inner_->try_accept(token)) return false;
        push_step(inner_mark);
        if (phase_ == Phase::waiting_open) {
            if (think_open_token_.has_value() && token == *think_open_token_) {
                phase_ = Phase::thinking;
                think_tokens_ = 0;
            }
            return true;
        }
        if (phase_ == Phase::tool_probe) {
            if (probe(token)) return true;
            end_probe();
        }
        if (phase_ == Phase::tool_in_thinking) {
            if (token == think_close_token_ || token == tool_close_token_) phase_ = Phase::done;
        } else if (phase_ == Phase::thinking) {
            think_step(token);
        }
        return true;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "thinking_budget: accepted token violates active constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "thinking_budget: rollback mark out of range");
        if (mark == cur) return;
        Step& s = history_[static_cast<std::size_t>(mark)];
        phase_ = s.prev_phase;
        think_tokens_ = s.prev_think_tokens;
        probe_tokens_ = s.prev_probe_tokens;
        probe_ = std::move(s.prev_probe);
        if (inner_ != nullptr) inner_->rollback_to(s.inner_mark);
        history_.resize(static_cast<std::size_t>(mark));
    }

  private:
    enum class Phase : uint8_t {
        waiting_open,
        thinking,
        tool_probe,
        tool_in_thinking,
        forcing_close,
        done,
    };

    struct Step {
        Phase prev_phase = Phase::waiting_open;
        int prev_think_tokens = 0;
        int inner_mark = 0;
        int prev_probe_tokens = 0;
        std::string prev_probe;
    };

    static constexpr std::string_view k_function_open = "<function=";

    bool masks_stops() const noexcept {
        const bool in_reasoning =
            phase_ == Phase::thinking || phase_ == Phase::tool_probe || phase_ == Phase::tool_in_thinking;
        return in_reasoning && !banned_in_thinking_.empty();
    }

    void push_step(int inner_mark) {
        history_.push_back(Step{phase_, think_tokens_, inner_mark, probe_tokens_,
                                phase_ == Phase::tool_probe ? probe_ : std::string()});
    }

    void think_step(int32_t token) {
        if (token == think_close_token_) {
            phase_ = Phase::done;
        } else if (token == tool_open_token_) {
            phase_ = Phase::tool_probe;
            probe_.clear();
            probe_tokens_ = 0;
        } else if (!banned_in_thinking_.empty() && token == tool_close_token_) {
            phase_ = Phase::forcing_close;
        } else {
            count_thinking(1);
        }
    }

    void count_thinking(int n) {
        think_tokens_ += n;
        if (think_tokens_ >= budget_tokens_) phase_ = Phase::forcing_close;
    }

    bool probe(int32_t token) {
        if (tokenizer_ == nullptr || tokenizer_->is_special(token)) return false;
        probe_ += tokenizer_->token_bytes_view(token);
        ++probe_tokens_;
        const std::string_view core = unicode::py_strip(probe_);
        const std::string_view after =
            core.empty() ? core : std::string_view(probe_).substr(static_cast<std::size_t>(core.data() - probe_.data()));
        if (after.size() < k_function_open.size()) {
            if (!k_function_open.starts_with(after) || probe_tokens_ >= k_think_tool_probe_tokens) {
                phase_ = Phase::thinking;
                count_thinking(1 + probe_tokens_);
            }
            return true;
        }
        if (after.starts_with(k_function_open)) {
            phase_ = Phase::tool_in_thinking;
        } else {
            phase_ = Phase::thinking;
            count_thinking(1 + probe_tokens_);
        }
        return true;
    }

    void end_probe() {
        phase_ = Phase::thinking;
        count_thinking(1 + probe_tokens_);
        if (phase_ == Phase::forcing_close) phase_ = Phase::thinking;
    }

    int budget_tokens_ = 0;
    std::optional<int32_t> think_open_token_;
    int32_t think_close_token_ = -1;
    std::vector<int32_t> banned_in_thinking_;
    int32_t tool_open_token_ = -1;
    int32_t tool_close_token_ = -1;
    const Tokenizer* tokenizer_ = nullptr;
    std::shared_ptr<TokenConstraint> inner_;
    Phase phase_ = Phase::waiting_open;
    int think_tokens_ = 0;
    int probe_tokens_ = 0;
    std::string probe_;
    std::vector<Step> history_;
};

}  // namespace

struct GrammarEngine::Impl {
    std::mutex mu;
    bool is_initialized = false;
    int vocab_size = 0;
    ChatFormat::GrammarSpec spec{};
    std::optional<xgrammar::TokenizerInfo> tokenizer_info;
    std::optional<xgrammar::GrammarCompiler> compiler;
    std::optional<xgrammar::Grammar> leading_ws;
};

GrammarEngine::GrammarEngine(const ChatFormat& fmt)
    : fmt_(fmt), impl_(std::make_unique<Impl>()) {}

GrammarEngine::~GrammarEngine() = default;

void GrammarEngine::ensure_initialized() {
    if (impl_->is_initialized) return;

    const Tokenizer& tok = fmt_.tokenizer();
    const int vocab_size = static_cast<int>(tok.vocab_size());
    SEPPIA_CHECK(vocab_size > 0, "grammar: empty tokenizer vocabulary");

    impl_->spec = fmt_.grammar_spec();
    std::vector<int32_t> xgrammar_stops = impl_->spec.hard_stop_ids;
    if (impl_->spec.soft_stop_token.has_value() &&
        !contains_token(xgrammar_stops, *impl_->spec.soft_stop_token)) {
        xgrammar_stops.push_back(*impl_->spec.soft_stop_token);
    }
    if (impl_->spec.tool_close_token.has_value() &&
        !contains_token(xgrammar_stops, *impl_->spec.tool_close_token)) {
        xgrammar_stops.push_back(*impl_->spec.tool_close_token);
    }
    std::sort(xgrammar_stops.begin(), xgrammar_stops.end());

    std::vector<std::string> encoded_vocab;
    encoded_vocab.reserve(static_cast<std::size_t>(vocab_size));
    for (int32_t id = 0; id < vocab_size; ++id) {
        if ((tok.is_special(id) || tok.is_added(id)) && !contains_token(xgrammar_stops, id)) {
            encoded_vocab.emplace_back();
        } else {
            const std::string_view bytes = tok.token_bytes_view(id);
            encoded_vocab.emplace_back(bytes.data(), bytes.size());
        }
    }

    impl_->vocab_size = vocab_size;
    impl_->tokenizer_info.emplace(encoded_vocab, xgrammar::VocabType::RAW, vocab_size,
                                  xgrammar_stops, false);
    impl_->compiler.emplace(*impl_->tokenizer_info, k_grammar_compiler_threads, true,
                            k_grammar_cache_max_bytes, true);
    impl_->leading_ws.emplace(xgrammar::Grammar::FromRegex(k_leading_ws_regex));
    impl_->is_initialized = true;
}

std::shared_ptr<TokenConstraint> GrammarEngine::create_constraint(
    const ResponseFormat& format, std::span<const int32_t> prefill_ids) {
    if (!format.is_constrained()) return nullptr;

    xgrammar::CompiledGrammar compiled{xgrammar::NullObj{}};
    int vocab_size = 0;
    ChatFormat::GrammarSpec spec{};
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        ensure_initialized();
        vocab_size = impl_->vocab_size;
        spec = impl_->spec;

        try {
            const std::string schema_str =
                format.kind == ResponseFormatKind::json_object ? std::string(k_json_object_schema)
                                                               : format.schema_json;
            const bool strict =
                format.kind == ResponseFormatKind::json_object ? false : format.is_strict;
            xgrammar::Grammar schema_grammar = xgrammar::Grammar::FromJSONSchema(
                schema_str, true, std::nullopt, std::nullopt, strict);
            xgrammar::Grammar full = xgrammar::Grammar::Concat({*impl_->leading_ws, schema_grammar});
            compiled = impl_->compiler->CompileGrammar(full);
        } catch (const std::exception& e) {
            throw GrammarError(std::string("invalid response_format json_schema: ") + e.what());
        }
    }

    std::vector<int> stops;
    for (const int32_t id : spec.hard_stop_ids) stops.push_back(id);
    if (spec.soft_stop_token.has_value() && !contains_token(spec.hard_stop_ids, *spec.soft_stop_token)) {
        stops.push_back(*spec.soft_stop_token);
    }

    ConstraintConfig cfg{};
    cfg.vocab_size = vocab_size;
    cfg.trigger_token = spec.trigger_token;
    cfg.start_active =
        !spec.trigger_token.has_value() || contains_token(prefill_ids, *spec.trigger_token);
    cfg.soft_stop_token = spec.soft_stop_token;
    cfg.hard_stop_ids = spec.hard_stop_ids;
    cfg.override_stop_tokens = std::move(stops);
    cfg.force_hard_stop_after_soft = true;
    return std::make_shared<GrammarConstraint>(compiled, std::move(cfg));
}

std::shared_ptr<TokenConstraint> GrammarEngine::create_tool_constraint(
    const ToolChoice& choice, const nlohmann::ordered_json& tools, bool parallel_tool_calls,
    bool enable_thinking, std::span<const int32_t> prefill_ids) {
    if (!choice.is_constrained()) return nullptr;

    const std::vector<ToolEntry> allowed = select_allowed_tools(choice, tools);
    if (allowed.empty()) {
        throw GrammarError("tool_choice requires at least one matching function in tools");
    }

    xgrammar::CompiledGrammar compiled{xgrammar::NullObj{}};
    int vocab_size = 0;
    ChatFormat::GrammarSpec spec{};
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        ensure_initialized();
        vocab_size = impl_->vocab_size;
        spec = impl_->spec;

        try {
            if (spec.is_inline_tags) {
                const bool has_special_tags =
                    spec.tool_open_token.has_value() && spec.tool_close_token.has_value();
                const std::string ebnf = build_xml_tool_ebnf(allowed, !has_special_tags);
                compiled = impl_->compiler->CompileGrammar(xgrammar::Grammar::FromEBNF(ebnf));
            } else {
                if (!spec.turn_open_token.has_value() || !spec.tool_json_channel_token.has_value() ||
                    !spec.soft_stop_token.has_value()) {
                    throw GrammarError("tool_choice enforcement is not supported by this chat dialect");
                }
                std::vector<xgrammar::Grammar> branches;
                branches.reserve(allowed.size());
                for (const ToolEntry& entry : allowed) {
                    const std::string schema = build_json_tool_schema(entry);
                    branches.push_back(xgrammar::Grammar::FromJSONSchema(
                        schema, true, std::nullopt, std::nullopt, false));
                }
                xgrammar::Grammar combined =
                    branches.size() == 1 ? std::move(branches[0])
                                         : xgrammar::Grammar::Union(branches);
                compiled = impl_->compiler->CompileGrammar(combined);
            }
        } catch (const GrammarError&) {
            throw;
        } catch (const std::exception& e) {
            throw GrammarError(std::string("failed to compile tool_choice grammar: ") + e.what());
        }
    }

    ConstraintConfig cfg{};
    cfg.vocab_size = vocab_size;
    cfg.hard_stop_ids = spec.hard_stop_ids;
    cfg.force_hard_stop_after_soft = !parallel_tool_calls;
    cfg.allow_trailing_after_done = parallel_tool_calls;

    if (spec.is_inline_tags) {
        cfg.trigger_token = spec.think_close_token;
        cfg.start_active = !spec.think_close_token.has_value() ||
                           contains_token(prefill_ids, *spec.think_close_token);
        if (spec.tool_open_token.has_value() && spec.tool_close_token.has_value()) {
            cfg.prefix_tokens = {*spec.tool_open_token};
            cfg.soft_stop_token = spec.tool_close_token;
            cfg.override_stop_tokens = std::vector<int>{*spec.tool_close_token};
        } else {
            cfg.override_stop_tokens =
                std::vector<int>(spec.hard_stop_ids.begin(), spec.hard_stop_ids.end());
        }
    } else {
        cfg.prefix_tokens = {*spec.turn_open_token, *spec.tool_json_channel_token};
        cfg.soft_stop_token = spec.soft_stop_token;
        cfg.override_stop_tokens = std::vector<int>{*spec.soft_stop_token};
        if (enable_thinking && spec.think_open_token.has_value() &&
            spec.think_close_token.has_value()) {
            cfg.allow_think_turn = true;
            cfg.turn_open_token = *spec.turn_open_token;
            cfg.think_open_token = *spec.think_open_token;
            cfg.tool_channel_token = *spec.tool_json_channel_token;
            cfg.trigger_token = spec.think_close_token;
        } else {
            cfg.start_active = true;
        }
    }

    return std::make_shared<GrammarConstraint>(compiled, std::move(cfg));
}

std::shared_ptr<TokenConstraint> GrammarEngine::wrap_thinking_budget(
    int budget_tokens, bool ban_stop_in_thinking, bool tool_call_ends_thinking,
    std::span<const int32_t> prefill_ids, std::shared_ptr<TokenConstraint> inner) {
    if (budget_tokens <= 0 && !ban_stop_in_thinking) return inner;

    ChatFormat::GrammarSpec spec = fmt_.grammar_spec();
    if (!spec.think_close_token.has_value()) return inner;

    if (budget_tokens <= 0) budget_tokens = std::numeric_limits<int>::max();
    std::vector<int32_t> banned;
    if (ban_stop_in_thinking) {
        banned = fmt_.stop_ids();
        std::erase(banned, *spec.think_close_token);
    }
    const int32_t tool_open = tool_call_ends_thinking ? spec.tool_open_token.value_or(-1) : -1;

    if (spec.is_inline_tags) {
        if (contains_token(prefill_ids, *spec.think_close_token)) return inner;
        const bool start_in_thinking = spec.think_open_token.has_value() &&
                                       contains_token(prefill_ids, *spec.think_open_token);
        return std::make_shared<ThinkingBudgetConstraint>(
            budget_tokens, spec.think_open_token, *spec.think_close_token, start_in_thinking,
            std::move(banned), tool_open, spec.tool_close_token.value_or(-1), &fmt_.tokenizer(),
            std::move(inner));
    }

    if (!spec.think_open_token.has_value() ||
        (spec.trigger_token.has_value() && contains_token(prefill_ids, *spec.trigger_token))) {
        return inner;
    }
    return std::make_shared<ThinkingBudgetConstraint>(
        budget_tokens, spec.think_open_token, *spec.think_close_token, false, std::move(banned),
        tool_open, spec.tool_close_token.value_or(-1), &fmt_.tokenizer(), std::move(inner));
}

}  // namespace seppia::text
