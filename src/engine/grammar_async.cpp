#include "engine/grammar_async.h"

#include "core/check.h"
#include "core/os.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace seppia::engine {
namespace {

int resolve_worker_threads(int requested_threads) noexcept {
    if (requested_threads > 0) {
        return std::min(requested_threads, k_grammar_async_max_workers);
    }
    const int hw_threads = os::effective_cpu_count();
    return std::clamp(hw_threads / 4, 1, k_grammar_async_max_workers);
}

void ensure_buffer_capacity(std::vector<uint32_t>& words, int stride_words) {
    const auto required = static_cast<std::size_t>(stride_words);
    if (words.size() < required) words.resize(required, 0xFFFFFFFFu);
}

bool fill_buffer_bitmask(TokenConstraint* constraint, uint32_t* dst_words, int word_count,
                         int stride_words) {
    if (constraint == nullptr || dst_words == nullptr || word_count <= 0 ||
        !constraint->is_active()) {
        return false;
    }
    std::fill_n(dst_words, stride_words, 0xFFFFFFFFu);
    return constraint->fill_bitmask(dst_words, word_count);
}

}  // namespace

AsyncGrammar::AsyncGrammar(int max_slots, int worker_threads)
    : max_slots_(std::clamp(max_slots, 1, k_grammar_async_max_slots)),
      slots_(static_cast<std::size_t>(max_slots_)) {
    const int thread_count = resolve_worker_threads(worker_threads);
    workers_.reserve(static_cast<std::size_t>(thread_count));
    for (int i = 0; i < thread_count; ++i) {
        workers_.emplace_back([this] { worker_main(); });
    }
}

AsyncGrammar::~AsyncGrammar() noexcept { shutdown(); }

void AsyncGrammar::prefetch(int32_t slot_id, uint64_t request_id, int seq_tokens,
                            std::shared_ptr<TokenConstraint> constraint, int word_count,
                            int stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_,
                 "AsyncGrammar::prefetch: slot_id out of range");
    SEPPIA_CHECK(word_count >= 0 && word_count <= k_grammar_async_max_bitmask_words &&
                     stride_words >= word_count &&
                     stride_words <= k_grammar_async_max_bitmask_words,
                 "AsyncGrammar::prefetch: invalid bitmask dimensions");
    if (constraint == nullptr || word_count <= 0 || !constraint->is_active()) {
        cancel_slot(slot_id);
        return;
    }

    std::shared_ptr<TokenConstraint> dropped_constraint;
    {
        std::unique_lock lock(mu_);
        if (is_stopping_) return;
        SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
        done_cv_.wait(lock, [&] { return slot.state != SlotJobState::running; });
        if (is_stopping_) return;

        dropped_constraint = std::move(slot.job_constraint);
        ++slot.generation;
        const uint8_t back_buffer = static_cast<uint8_t>(slot.front_buffer ^ 1u);
        SlotBuf& buf = slot.buffers[back_buffer];
        ensure_buffer_capacity(buf.words, stride_words);
        buf.is_valid = false;
        buf.error = nullptr;

        slot.job_request_id = request_id;
        slot.job_seq_tokens = seq_tokens;
        slot.job_constraint = std::move(constraint);
        slot.job_word_count = word_count;
        slot.job_stride_words = stride_words;
        slot.job_buffer = back_buffer;
        slot.state = SlotJobState::queued;
        queue_.push_back(QueueItem{slot_id, slot.generation});
    }
    work_cv_.notify_one();
}

GrammarBitmaskView AsyncGrammar::acquire(int32_t slot_id, uint64_t request_id,
                                         int seq_tokens, TokenConstraint* constraint,
                                         int word_count, int stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_,
                 "AsyncGrammar::acquire: slot_id out of range");
    SEPPIA_CHECK(word_count >= 0 && word_count <= k_grammar_async_max_bitmask_words &&
                     stride_words >= word_count &&
                     stride_words <= k_grammar_async_max_bitmask_words,
                 "AsyncGrammar::acquire: invalid bitmask dimensions");

    std::shared_ptr<TokenConstraint> dropped_constraint;
    uint32_t* fallback_dst = nullptr;
    {
        std::unique_lock lock(mu_);
        SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
        if (slot.state == SlotJobState::queued) {
            ++slot.generation;
            dropped_constraint = std::move(slot.job_constraint);
            slot.state = SlotJobState::idle;
        } else if (slot.state == SlotJobState::running) {
            done_cv_.wait(lock, [&] { return slot.state != SlotJobState::running; });
        }

        if (slot.state == SlotJobState::ready) {
            const uint8_t ready_buffer = slot.job_buffer;
            SlotBuf& buf = slot.buffers[ready_buffer];
            slot.state = SlotJobState::idle;
            const bool is_match =
                buf.is_valid && buf.request_id == request_id &&
                buf.seq_tokens == seq_tokens && buf.constraint_ptr == constraint &&
                buf.word_count == word_count && buf.stride_words == stride_words;
            if (is_match) {
                slot.front_buffer = ready_buffer;
                std::exception_ptr job_error = std::move(buf.error);
                buf.error = nullptr;
                const bool has_mask = buf.has_mask;
                const uint32_t* words_ptr = buf.words.data();
                lock.unlock();
                if (job_error) std::rethrow_exception(job_error);
                return GrammarBitmaskView{
                    .words = has_mask ? words_ptr : nullptr,
                    .word_count = word_count,
                    .stride_words = stride_words,
                    .has_mask = has_mask,
                    .is_async_hit = true,
                };
            }
            buf.is_valid = false;
            buf.error = nullptr;
        }

        if (constraint == nullptr || word_count <= 0) {
            return GrammarBitmaskView{};
        }
        const uint8_t next_front = static_cast<uint8_t>(slot.front_buffer ^ 1u);
        slot.front_buffer = next_front;
        SlotBuf& buf = slot.buffers[next_front];
        ensure_buffer_capacity(buf.words, stride_words);
        buf.is_valid = false;
        buf.error = nullptr;
        fallback_dst = buf.words.data();
    }

    const bool has_mask = fill_buffer_bitmask(constraint, fallback_dst, word_count, stride_words);
    return GrammarBitmaskView{
        .words = has_mask ? fallback_dst : nullptr,
        .word_count = word_count,
        .stride_words = stride_words,
        .has_mask = has_mask,
        .is_async_hit = false,
    };
}

void AsyncGrammar::cancel_slot(int32_t slot_id) noexcept {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    std::shared_ptr<TokenConstraint> dropped_constraint;
    {
        std::unique_lock lock(mu_);
        SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
        ++slot.generation;
        if (slot.state == SlotJobState::queued) {
            dropped_constraint = std::move(slot.job_constraint);
            slot.state = SlotJobState::idle;
        } else if (slot.state == SlotJobState::running) {
            done_cv_.wait(lock, [&] { return slot.state != SlotJobState::running; });
        } else {
            slot.state = SlotJobState::idle;
        }
        for (SlotBuf& buf : slot.buffers) {
            buf.is_valid = false;
            buf.error = nullptr;
        }
    }
}

void AsyncGrammar::cancel_all() noexcept {
    std::vector<std::shared_ptr<TokenConstraint>> dropped_constraints;
    {
        std::unique_lock lock(mu_);
        queue_.clear();
        for (SlotEntry& slot : slots_) {
            ++slot.generation;
            if (slot.state == SlotJobState::queued) {
                if (slot.job_constraint != nullptr) {
                    dropped_constraints.push_back(std::move(slot.job_constraint));
                }
                slot.state = SlotJobState::idle;
            } else if (slot.state == SlotJobState::ready) {
                slot.state = SlotJobState::idle;
            }
            for (SlotBuf& buf : slot.buffers) {
                buf.is_valid = false;
                buf.error = nullptr;
            }
        }
        done_cv_.wait(lock, [&] {
            for (const SlotEntry& slot : slots_) {
                if (slot.state == SlotJobState::running) return false;
            }
            return true;
        });
    }
}

void AsyncGrammar::shutdown() noexcept {
    std::vector<std::shared_ptr<TokenConstraint>> dropped_constraints;
    {
        std::unique_lock lock(mu_);
        if (is_stopping_) return;
        is_stopping_ = true;
        queue_.clear();
        for (SlotEntry& slot : slots_) {
            ++slot.generation;
            if (slot.state == SlotJobState::queued) {
                if (slot.job_constraint != nullptr) {
                    dropped_constraints.push_back(std::move(slot.job_constraint));
                }
                slot.state = SlotJobState::idle;
            } else if (slot.state == SlotJobState::ready) {
                slot.state = SlotJobState::idle;
            }
            for (SlotBuf& buf : slot.buffers) {
                buf.is_valid = false;
                buf.error = nullptr;
            }
        }
    }
    work_cv_.notify_all();
    for (std::thread& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    workers_.clear();
}

void AsyncGrammar::worker_main() noexcept {
    for (;;) {
        int32_t slot_id = -1;
        uint64_t generation = 0;
        uint64_t request_id = 0;
        int seq_tokens = -1;
        std::shared_ptr<TokenConstraint> constraint;
        uint32_t* dst_words = nullptr;
        int word_count = 0;
        int stride_words = 0;
        uint8_t buffer_index = 0;

        {
            std::unique_lock lock(mu_);
            work_cv_.wait(lock, [&] { return is_stopping_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (is_stopping_) return;
                continue;
            }
            const QueueItem item = queue_.front();
            queue_.pop_front();
            if (item.slot_id < 0 || item.slot_id >= max_slots_) continue;
            SlotEntry& slot = slots_[static_cast<std::size_t>(item.slot_id)];
            if (slot.state != SlotJobState::queued || slot.generation != item.generation) continue;

            slot.state = SlotJobState::running;
            slot_id = item.slot_id;
            generation = item.generation;
            request_id = slot.job_request_id;
            seq_tokens = slot.job_seq_tokens;
            constraint = std::move(slot.job_constraint);
            word_count = slot.job_word_count;
            stride_words = slot.job_stride_words;
            buffer_index = slot.job_buffer;
            dst_words = slot.buffers[buffer_index].words.data();
        }

        bool has_mask = false;
        std::exception_ptr error;
        try {
            has_mask = fill_buffer_bitmask(constraint.get(), dst_words, word_count, stride_words);
        } catch (...) {
            error = std::current_exception();
        }

        const TokenConstraint* const constraint_ptr = constraint.get();
        {
            std::lock_guard lock(mu_);
            SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
            SlotBuf& buf = slot.buffers[buffer_index];
            if (slot.generation == generation && !is_stopping_) {
                buf.request_id = request_id;
                buf.seq_tokens = seq_tokens;
                buf.constraint_ptr = constraint_ptr;
                buf.word_count = word_count;
                buf.stride_words = stride_words;
                buf.has_mask = has_mask;
                buf.error = std::move(error);
                buf.is_valid = true;
                slot.state = SlotJobState::ready;
            } else {
                buf.is_valid = false;
                buf.error = nullptr;
                slot.state = SlotJobState::idle;
            }
        }
        done_cv_.notify_all();
    }
}

}  // namespace seppia::engine
