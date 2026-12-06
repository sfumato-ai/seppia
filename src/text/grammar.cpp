#include "text/grammar.h"

#include "core/host/check.h"

#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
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

class GrammarConstraint final : public TokenConstraint {
  public:
    GrammarConstraint(const xgrammar::CompiledGrammar& compiled, int vocab_size,
                      std::optional<int32_t> trigger_token, bool start_active,
                      std::optional<int32_t> soft_stop_token,
                      std::vector<int32_t> hard_stop_ids)
        : matcher_(compiled),
          vocab_size_(vocab_size),
          bitmask_words_(xgrammar::GetBitmaskSize(vocab_size)),
          trigger_token_(trigger_token),
          soft_stop_token_(soft_stop_token),
          hard_stop_ids_(std::move(hard_stop_ids)),
          phase_(start_active ? Phase::active : Phase::dormant) {}

    bool is_active() const noexcept override {
        return phase_ == Phase::active || phase_ == Phase::forcing_stop;
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count >= bitmask_words_,
                     "grammar: bitmask buffer too small");
        if (phase_ == Phase::dormant || phase_ == Phase::done) return false;
        if (phase_ == Phase::forcing_stop) {
            std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            for (const int32_t id : hard_stop_ids_) {
                if (id >= 0 && (id >> 5) < word_count) {
                    dst_words[id >> 5] |= (uint32_t{1} << (id & 31));
                }
            }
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
        if (phase_ == Phase::dormant) {
            history_.push_back(Step{Phase::dormant, false});
            if (trigger_token_.has_value() && token == *trigger_token_) phase_ = Phase::active;
            return true;
        }
        if (phase_ == Phase::active) {
            if (matcher_.IsTerminated() || !matcher_.AcceptToken(token)) return false;
            history_.push_back(Step{Phase::active, true});
            if (matcher_.IsTerminated()) {
                if (soft_stop_token_.has_value() && token == *soft_stop_token_ &&
                    !hard_stop_ids_.empty()) {
                    phase_ = Phase::forcing_stop;
                } else {
                    phase_ = Phase::done;
                }
            }
            return true;
        }
        if (phase_ == Phase::forcing_stop) {
            if (!contains_token(hard_stop_ids_, token)) return false;
            history_.push_back(Step{Phase::forcing_stop, false});
            phase_ = Phase::done;
            return true;
        }
        return false;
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
        history_.resize(static_cast<std::size_t>(mark));
        if (matcher_steps > 0) matcher_.Rollback(matcher_steps);
    }

  private:
    enum class Phase : uint8_t {
        dormant,
        active,
        forcing_stop,
        done,
    };

    struct Step {
        Phase prev_phase = Phase::dormant;
        bool matcher_advanced = false;
    };

    xgrammar::GrammarMatcher matcher_;
    int vocab_size_ = 0;
    int bitmask_words_ = 0;
    std::optional<int32_t> trigger_token_;
    std::optional<int32_t> soft_stop_token_;
    std::vector<int32_t> hard_stop_ids_;
    Phase phase_ = Phase::dormant;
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
    impl_->compiler.emplace(*impl_->tokenizer_info, k_grammar_compiler_threads,
                            true, k_grammar_cache_max_bytes,
                            true);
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
                schema_str, true, std::nullopt,
                std::nullopt, strict);
            xgrammar::Grammar full = xgrammar::Grammar::Concat({*impl_->leading_ws, schema_grammar});
            compiled = impl_->compiler->CompileGrammar(full);
        } catch (const std::exception& e) {
            throw GrammarError(std::string("invalid response_format json_schema: ") + e.what());
        }
    }

    const bool start_active = !spec.trigger_token.has_value() ||
                              contains_token(prefill_ids, *spec.trigger_token);
    return std::make_shared<GrammarConstraint>(compiled, vocab_size, spec.trigger_token,
                                               start_active, spec.soft_stop_token,
                                               spec.hard_stop_ids);
}

}  // namespace seppia::text
