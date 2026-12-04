#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    return p;
}

}  // namespace

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    for (int i = 0; i < m; ++i) {
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        state_->host_tokens_pinned[i] = tokens[static_cast<std::size_t>(i)];
    }
    *state_->host_pos_pinned = static_cast<int64_t>(position);
    state_->last_set_m = m;
    state_->cur_pos = position;

    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_.get()));
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    const float* logits = run_decode_impl(1, true, false);
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                              state_->decode_scratch.capacity_bytes(), stream_.get());
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
    return logits;
}

void Qwen4Runtime::rollback_recurrent_to(int accepted_idx) {
    SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m,
                 "qwen4: invalid rollback snapshot index");
    const std::size_t conv_elems = gdn_conv_layer_elems(model_);
    const std::size_t rec_elems = gdn_rec_layer_elems(model_);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const float* conv_src =
            state_->gdn_conv_snap[gi] + static_cast<std::size_t>(accepted_idx) * conv_elems;
        const float* rec_src =
            state_->gdn_rec_snap[gi] + static_cast<std::size_t>(accepted_idx) * rec_elems;
        kernels_q4::copy_f32_device(conv_src, state_->gdn_conv[gi], conv_elems, stream_.get());
        kernels_q4::copy_f32_device(rec_src, state_->gdn_rec[gi], rec_elems, stream_.get());
    }
    if (state_->has_ple && state_->ple_conv_snap != nullptr) {
        const std::size_t ple_elems = ple_conv_state_elems(model_);
        const float* ple_src =
            state_->ple_conv_snap + static_cast<std::size_t>(accepted_idx) * ple_elems;
        kernels_q4::copy_f32_device(ple_src, state_->ple_conv, ple_elems, stream_.get());
    }
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};

    auto select_token = [&](const float* logits_dev, int gen_idx) -> int32_t {
        if (static_cast<std::size_t>(gen_idx) < sampling.forced.size()) {
            return sampling.forced[static_cast<std::size_t>(gen_idx)];
        }
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {logits_dev, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {logits_dev, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());
        return *state_->host_out_token_pinned;
    };

    const float* logits = first_logits_dev;
    int pos = start_pos;
    stats.finish = FinishReason::length;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int32_t tok = select_token(logits, step);
        ++stats.generated_tokens;
        ++stats.rounds;

        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            if (!on_tokens(emitted)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
        }
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        logits = decode_logits(tok, pos);
        ++pos;
    }

    return stats;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    if (!sampling.forced.empty() || state_->gdn_conv_snap.empty()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel);
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};

    auto sample_first = [&](const float* logits_dev) -> int32_t {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {logits_dev, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {logits_dev, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());
        return *state_->host_out_token_pinned;
    };

    int32_t anchor = sample_first(first_logits_dev);
    ++stats.generated_tokens;
    if (on_tokens) {
        const std::array<int32_t, 1> emitted{anchor};
        if (!on_tokens(emitted)) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }

    int pos = start_pos;
    if (pos >= state_->max_ctx) {
        stats.finish = FinishReason::ctx_limit;
        return stats;
    }

    draft::Proposal prop =
        drafter.propose(anchor, pos, sampler.params.temperature, rng.seed, stream_.get());
    std::vector<int32_t> batch_tokens;
    std::vector<int32_t> draft_host;
    std::vector<int32_t> committed;

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        int k_draft = prop.host_count >= 0 ? prop.host_count : prop.max_tokens;
        k_draft = std::min({k_draft, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
        if (k_draft < 0) k_draft = 0;

        if (k_draft == 0) {
            const float* logits = decode_logits(anchor, pos);
            ++pos;
            anchor = sample_first(logits);
            ++stats.generated_tokens;
            ++stats.rounds;
            if (on_tokens) {
                const std::array<int32_t, 1> emitted{anchor};
                if (!on_tokens(emitted)) {
                    stats.finish = FinishReason::cancelled;
                    break;
                }
            }
            if (is_stop_token(anchor, stop_ids)) {
                stats.finish = FinishReason::stop;
                break;
            }
            if (stats.generated_tokens >= max_new_tokens) {
                stats.finish = FinishReason::length;
                break;
            }
            prop =
                drafter.propose(anchor, pos, sampler.params.temperature, rng.seed, stream_.get());
            continue;
        }

        draft_host.resize(static_cast<std::size_t>(k_draft));
        CUDA_CHECK(cudaMemcpyAsync(draft_host.data(), prop.tokens_dev,
                                   static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());

        const int m = k_draft + 1;
        batch_tokens.resize(static_cast<std::size_t>(m));
        batch_tokens[0] = anchor;
        for (int i = 0; i < k_draft; ++i) {
            batch_tokens[static_cast<std::size_t>(i + 1)] =
                draft_host[static_cast<std::size_t>(i)];
        }

        set_inputs(batch_tokens, pos);
        const float* logits = run_decode_impl(m, false, true);

        draft::Proposal clipped = prop;
        clipped.max_tokens = k_draft;
        clipped.host_count = k_draft;
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng, state_->dev_accept,
                       model_.vocab_size, vsc, hws);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                   sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                   stream_.get()));
        cuda::sync_download(stream_.get());

        const int accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
        const int32_t next_tok = state_->host_accept_pinned->next;

        if (accepted < k_draft) {
            rollback_recurrent_to(accepted);
        }

        committed.clear();
        for (int i = 0; i <= accepted; ++i) {
            state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        for (int i = 0; i < accepted; ++i) {
            committed.push_back(draft_host[static_cast<std::size_t>(i)]);
        }
        committed.push_back(next_tok);

        stats.rounds += 1;
        stats.accepted_tokens += accepted;
        pos += accepted + 1;
        state_->cur_pos = pos;

        bool hit_stop = false;
        int emit_n = 0;
        for (int32_t t : committed) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(t, stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.generated_tokens += emit_n;
        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        if (on_tokens && !emit_span.empty()) {
            if (!on_tokens(emit_span)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
        }
        if (hit_stop) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (stats.generated_tokens >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }

        anchor = next_tok;
        prop = drafter.advance(emit_span, nullptr, nullptr, pos - emit_n,
                               sampler.params.temperature, rng.seed, stream_.get());
    }

    return stats;
}

}  // namespace seppia::models::qwen4
