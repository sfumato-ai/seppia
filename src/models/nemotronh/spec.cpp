#include "models/nemotronh/internal.h"

#include "core/cuda_check.h"
#include "core/perf.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/round.h"
#include "nn/head.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace seppia::models::nemotronh {

void Runtime::verify(int rows) {
    const auto body = [&] {
        CUDA_CHECK(cudaMemcpyAsync(pre_round_.data(), active_.data(), k_recurrent_bytes,
                                   cudaMemcpyDeviceToDevice, stream()));
        auto ctx = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream());
        forward(ctx, rows, true, true);
    };
    if (cfg_.use_cuda_graphs) {
        // The verifier has a different output layout from one-token decode.
        const auto status = model::capture_or_replay(graphs_, -rows, stream(), body);
        if (status.status == model::GraphReplay::fallback) {
            const char* const reason =
                status.error ? status.error : "nemotronh: verify graph capture failed";
            perf::state().note("spec_graph_fallback", reason);
            model::record_graph_result(perf::state().spec_graph, status, reason);
            body();
        } else {
            model::record_graph_result(perf::state().spec_graph, status);
        }
    } else {
        body();
        perf::state().spec_graph.record_off("disabled by config");
    }
}

void Runtime::commit_verified(int start, int rows, int kept) {
    if (kept < rows) {
        const auto replay = [&] {
            CUDA_CHECK(cudaMemcpyAsync(active_.data(), pre_round_.data(), k_recurrent_bytes,
                                       cudaMemcpyDeviceToDevice, stream()));
            auto ctx = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream());
            auto out = ctx.alloc<Bf>(kept, k_mamba_output_cols);
            int index = 0;
            for (int i = 0; i < k_layers; ++i) {
                if (k_pattern[i] != 'M') continue;
                mamba(ctx, layers_[i].ssm, states_[index], projection(index), out.data, kept);
                ++index;
            }
        };
        if (!cfg_.use_cuda_graphs) {
            replay();
        } else {
            const auto status =
                model::capture_or_replay(graphs_, k_verify_rows + kept, stream(), replay);
            if (status.status == model::GraphReplay::fallback) {
                const char* const reason =
                    status.error ? status.error : "nemotronh: rollback graph capture failed";
                perf::state().note("spec_graph_fallback", reason);
                model::record_graph_result(perf::state().spec_graph, status, reason);
                replay();
            } else {
                model::record_graph_result(perf::state().spec_graph, status);
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(logits(), verified() + (kept - 1) * k_vocab, k_logits_bytes,
                               cudaMemcpyDeviceToDevice, stream()));
    position_ = start + kept;
    pending_rows_ = 0;
}

SpecStats Runtime::run_spec_decode(
    const float* first, int start, int max_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens,
    CancelToken cancel, std::span<const int32_t>, const SpecRoundHook* hook) {
    if (&drafter != drafter_ || !first || start < 0 || start != position_ || pending_rows_ ||
        !supports_solo_sampling(sampling)) {
        throw std::invalid_argument("nemotronh: invalid DFlash2 request");
    }
    restore_draft();
    SpecStats stats{};
    stats.finish = FinishReason::length;
    if (max_tokens < 1) return stats;
    if (cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    const auto s = stream();
    const nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    auto ctx = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), s);
    auto* device = static_cast<kernels::head::AcceptResult*>(accept_.data());
    auto* result = reinterpret_cast<kernels::head::AcceptResult*>(result_.data());
    if (sampling.temperature <= 0) {
        sampler.argmax(ctx, {first, 1, k_vocab}, &device->next, k_vocab);
    } else {
        sampler.sample(ctx, {first, 1, k_vocab}, rng, &device->next, k_vocab);
    }
    CUDA_CHECK(cudaMemcpyAsync(&result->next, &device->next, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
    check_staging();
    int32_t anchor = result->next;
    validate_sampled_token(anchor, k_vocab);
    stats.generated_tokens = 1;
    if (!on_tokens({&anchor, 1})) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (max_tokens == 1) return stats;
    drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    auto proposal = drafter.propose(anchor, position_, sampling.temperature, rng.seed + rng.counter, s);
    auto* count = reinterpret_cast<int32_t*>(result + 1);
    auto* tokens = count + 1;
    while (stats.generated_tokens < max_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int pos = position_;
        const int remaining = std::min(max_tokens - stats.generated_tokens, ctx_tokens_ - pos);
        if (remaining <= 0) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        const int limit = std::min({remaining - 1, k_verify_rows - 1, proposal.max_tokens});
        const int n = download_draft_tokens(proposal, limit, count, tokens + 1, s);
        const int rows = n + 1;
        if (hook && hook->before_round && !hook->before_round(pos, rows)) break;
        tokens[0] = anchor;
        stage_inputs({tokens, static_cast<std::size_t>(rows)}, pos, k_verify_rows);
        verify(rows);
        sampler.verify(ctx, {verified(), rows, k_vocab}, proposal, rng, device, k_vocab);
        CUDA_CHECK(cudaMemcpyAsync(result, device, sizeof(*result), cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        check_staging();
        if (result->accepted < 0 || result->accepted > n) {
            throw std::runtime_error("nemotronh: invalid DFlash2 acceptance");
        }
        validate_sampled_token(result->next, k_vocab);
        tokens[1 + result->accepted] = result->next;
        const std::span<const int32_t> emitted(tokens + 1, static_cast<std::size_t>(result->accepted + 1));
        const auto commit = commit_spec_round_tokens(emitted, remaining, stop_ids, nullptr, false);
        const int keep = commit.emit_tokens;
        commit_verified(pos, rows, keep);
        const auto kept = emitted.first(keep);
        anchor = kept.back();
        stats.generated_tokens += keep;
        if (n > 0) {
            ++stats.rounds;
            stats.accepted_tokens += std::min(keep, result->accepted);
        }
        const bool cancelled = !on_tokens(kept) || cancel.is_requested();
        const bool more = !hook || !hook->after_round || hook->after_round(position_, kept);
        const bool done = commit.hit_stop || cancelled || stats.generated_tokens == max_tokens ||
                          position_ == ctx_tokens_ || !more;
        if (done) {
            drafter.finish_round(kept.first(keep - 1), nullptr, taps(), pos + 1, s);
        } else {
            proposal = drafter.advance(kept, nullptr, taps(), pos + 1, sampling.temperature,
                                        rng.seed + rng.counter, s);
        }
        if (done) {
            stats.finish = finish_reason_of(cancelled, commit.hit_stop,
                                            stats.generated_tokens >= max_tokens || !more);
            break;
        }
    }
    return stats;
}

}  // namespace seppia::models::nemotronh
