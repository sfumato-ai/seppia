#include "models/qwen4/tp.h"

#include "core/check.h"
#include "models/qwen4/internal.h"

#include <bit>
#include <cstdint>

namespace seppia::models::qwen4 {

TpSplit make_tp_split(const ModelConfig& global, int ranks, int rank) {
    TpSplit split{};
    split.geometry = tp_geometry(global, TpHeadMap::tiled);
    split.shard = plan_tp_shard(split.geometry, ranks, rank);
    return split;
}

kernels_q4::TpColSpans tp_col_spans(const Spans& cols) {
    SEPPIA_CHECK(!cols.empty() && cols.size() <= kernels_q4::k_tp_max_col_spans,
                 "qwen4 tp: output projection needs 1..8 column spans per rank");
    kernels_q4::TpColSpans out{};
    for (const Span& s : cols) {
        out.begin[out.count] = static_cast<int>(s.begin);
        out.width[out.count] = static_cast<int>(s.count);
        ++out.count;
    }
    return out;
}

void Qwen4Runtime::grant_kv_peer_access(int device) {
    if (!state_) return;
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].add_peer_access(device);
        state_->kv_v_heaps[fi].add_peer_access(device);
        state_->kv_aux_heaps[fi].add_peer_access(device);
        state_->qsa_pool_heaps[fi].add_peer_access(device);
    }
}

std::uint64_t Qwen4Runtime::tp_agree_u64(std::uint64_t value) const {
    if (!tp_.active() || tp_.agree == nullptr) return value;
    if (tp_.leader()) {
        tp_.agree->publish(value);
        return value;
    }
    return tp_.agree->follow(tp_.rank);
}

double Qwen4Runtime::tp_agree_f64(double value) const {
    return std::bit_cast<double>(tp_agree_u64(std::bit_cast<std::uint64_t>(value)));
}

void Qwen4Runtime::tp_all_reduce(nn::Ctx& c, const kernels::comm::AllReduceArgs& args) const {
    if (!tp_.active() || c.is_measuring()) return;
    kernels::comm::all_reduce(*tp_.view, args, c.stream);
}

}  // namespace seppia::models::qwen4
