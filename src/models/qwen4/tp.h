#pragma once

#include "kernels/comm/all_reduce.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/tp_agree.h"
#include "models/qwen4/tp_shard.h"

#include <cstdint>

namespace seppia::models::qwen4 {

struct TpSplit {
    TpGeometry geometry{};
    TpShard shard{};
};

TpSplit make_tp_split(const ModelConfig& global, int ranks, int rank);

kernels_q4::TpColSpans tp_col_spans(const Spans& cols);

static_assert(k_tp_max_ranks == kernels::comm::k_max_ranks);

struct TpBinding {
    const kernels::comm::RankView* view = nullptr;
    TpAgree* agree = nullptr;
    int rank = 0;
    int ranks = 1;
    Span experts{};
    Span vocab{};
    kernels_q4::TpColSpans attn_cols{};
    kernels_q4::TpColSpans gdn_cols{};

    bool active() const noexcept { return ranks > 1 && view != nullptr; }
    bool leader() const noexcept { return rank == 0; }
};

}  // namespace seppia::models::qwen4
