#include "engine/grammar_async.h"
#include "models/common/spec/round.h"
#include "qwen4_chat_fixture.h"
#include "test_support.h"
#include "text/grammar.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

bool is_bit_allowed(const uint32_t* words, int word_count, int32_t token_id) noexcept {
    if (words == nullptr || token_id < 0) return false;
    const int word_index = token_id >> 5;
    if (word_index >= word_count) return false;
    return (words[word_index] & (uint32_t{1} << (token_id & 31))) != 0u;
}

struct SequenceConstraint final : TokenConstraint {
    std::vector<int32_t> expected_tokens;
    int position = 0;
    int throw_on_fill_call = -1;
    int throw_on_try_accept_pos = -1;
    std::atomic<int> fill_calls{0};

    bool is_active() const noexcept override {
        return position < static_cast<int>(expected_tokens.size());
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        const int call_index = fill_calls.fetch_add(1, std::memory_order_relaxed);
        if (throw_on_fill_call >= 0 && call_index == throw_on_fill_call) {
            throw std::runtime_error("injected grammar bitmask failure");
        }
        if (!is_active()) return false;
        std::fill_n(dst_words, word_count, 0u);
        const int32_t allowed = expected_tokens[static_cast<std::size_t>(position)];
        if (allowed >= 0 && (allowed >> 5) < word_count) {
            dst_words[allowed >> 5] |= (uint32_t{1} << (allowed & 31));
        }
        return true;
    }

    bool try_accept(int32_t token_id) override {
        if (throw_on_try_accept_pos >= 0 && position == throw_on_try_accept_pos) {
            throw std::runtime_error("injected try_accept failure");
        }
        if (!is_active()) return false;
        if (token_id != expected_tokens[static_cast<std::size_t>(position)]) return false;
        ++position;
        return true;
    }

    void accept(int32_t token_id) override {
        if (!try_accept(token_id)) throw std::runtime_error("unexpected token");
    }

    int checkpoint() const override { return position; }

    void rollback_to(int mark) override { position = mark; }
};

void test_grammar_async_worker_double_buffer_and_exception_tsan() {
    constexpr int k_slots = 8;
    constexpr int k_words = 64;
    constexpr int k_stride = 64;
    engine::GrammarAsyncWorker worker(k_slots, 4);
    SEPPIA_TEST_CHECK(worker.worker_count() >= 1 &&
                      worker.worker_count() <= engine::k_grammar_async_max_workers);

    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> thread_errors(k_slots);
    threads.reserve(k_slots);
    for (int slot_id = 0; slot_id < k_slots; ++slot_id) {
        threads.emplace_back([&, slot_id] {
            try {
                auto constraint = std::make_shared<SequenceConstraint>();
                constraint->expected_tokens.resize(24);
                for (int step = 0; step < 24; ++step) {
                    constraint->expected_tokens[static_cast<std::size_t>(step)] =
                        (slot_id * 31 + step * 7 + 3) % (k_words * 32);
                }
                const uint64_t request_id = static_cast<uint64_t>(1000 + slot_id);
                const uint32_t* prev_words_ptr = nullptr;

                for (int step = 0; step < 24; ++step) {
                    worker.prefetch(slot_id, request_id, 10 + step, constraint, k_words, k_stride);
                    if (step == 11) {
                        worker.cancel_slot(slot_id);
                    }
                    const engine::GrammarBitmaskView view = worker.acquire(
                        slot_id, request_id, 10 + step, constraint.get(), k_words, k_stride);
                    SEPPIA_TEST_CHECK(view.has_mask && view.words != nullptr);
                    if (prev_words_ptr != nullptr) {
                        SEPPIA_TEST_CHECK(view.words != prev_words_ptr);
                    }
                    prev_words_ptr = view.words;
                    const int32_t expected_tok =
                        constraint->expected_tokens[static_cast<std::size_t>(step)];
                    SEPPIA_TEST_CHECK(is_bit_allowed(view.words, k_words, expected_tok));
                    SEPPIA_TEST_CHECK(
                        !is_bit_allowed(view.words, k_words, (expected_tok + 1) % (k_words * 32)));
                    SEPPIA_TEST_CHECK(constraint->try_accept(expected_tok));
                }
                worker.cancel_slot(slot_id);
            } catch (...) {
                thread_errors[static_cast<std::size_t>(slot_id)] = std::current_exception();
            }
        });
    }
    for (std::thread& th : threads) th.join();
    for (const std::exception_ptr& ep : thread_errors) {
        if (ep) std::rethrow_exception(ep);
    }

    auto throwing_constraint = std::make_shared<SequenceConstraint>();
    throwing_constraint->expected_tokens = {5, 6, 7};
    throwing_constraint->throw_on_fill_call = 0;
    worker.prefetch(0, 9999ULL, 1, throwing_constraint, k_words, k_stride);
    bool caught = false;
    try {
        (void)worker.acquire(0, 9999ULL, 1, throwing_constraint.get(), k_words, k_stride);
    } catch (const std::runtime_error& err) {
        caught = (std::string_view(err.what()).find("injected grammar bitmask failure") !=
                  std::string_view::npos);
    }
    SEPPIA_TEST_CHECK(caught);

    auto healthy = std::make_shared<SequenceConstraint>();
    healthy->expected_tokens = {42};
    worker.prefetch(0, 10000ULL, 1, healthy, k_words, k_stride);
    const engine::GrammarBitmaskView ok_view =
        worker.acquire(0, 10000ULL, 1, healthy.get(), k_words, k_stride);
    SEPPIA_TEST_CHECK(ok_view.has_mask && is_bit_allowed(ok_view.words, k_words, 42));
    worker.cancel_all();
    worker.shutdown();
}

void test_clip_constrained_draft_exact_rollback() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    text::GrammarCache grammar_engine(fmt);
    const auto prefill = fmt.no_thinking_prefill();

    text::ResponseFormat rf{};
    rf.kind = text::ResponseFormatKind::json_schema;
    rf.is_strict = true;
    rf.schema_json = R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"}
        },
        "required": ["name", "count"],
        "additionalProperties": false
    })";
    auto constraint = grammar_engine.create_constraint(rf, prefill);
    SEPPIA_TEST_CHECK(constraint != nullptr && constraint->is_active());

    const std::vector<int32_t> valid_json =
        fmt.tokenizer().encode(R"({"name":"alpha","count":7})", false);
    const int32_t bad_token = fmt.tokenizer().encode("INVALID", false)[0];
    SEPPIA_TEST_CHECK(valid_json.size() >= 4);

    std::vector<int32_t> mixed_draft(valid_json.begin(), valid_json.begin() + 3);
    mixed_draft.push_back(bad_token);
    mixed_draft.push_back(valid_json[3]);

    const int mark_before = constraint->checkpoint();
    const int clipped = models::clip_constrained_draft(constraint.get(), mixed_draft);
    SEPPIA_TEST_EQ(clipped, 3);
    SEPPIA_TEST_EQ(constraint->checkpoint(), mark_before);
    for (int32_t tok : valid_json) {
        SEPPIA_TEST_CHECK(constraint->try_accept(tok));
    }

    SequenceConstraint throwing{};
    throwing.expected_tokens = {10, 20, 30};
    throwing.throw_on_try_accept_pos = 1;
    const std::array<int32_t, 3> draft_ids{10, 20, 30};
    bool threw = false;
    try {
        (void)models::clip_constrained_draft(&throwing, draft_ids);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
    SEPPIA_TEST_EQ(throwing.checkpoint(), 0);
}

}  // namespace

int main() {
    return seppia::test::run("engine_grammar_async", [] {
        test_grammar_async_worker_double_buffer_and_exception_tsan();
        test_clip_constrained_draft_exact_rollback();
    });
}
