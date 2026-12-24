#pragma once

#include "seppia/model_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace seppia::models::qwen4 {

enum class TpHeadMap : std::uint8_t {
    grouped = 0,
    tiled = 1,
};

struct Span {
    std::int64_t begin = 0;
    std::int64_t count = 0;

    bool operator==(const Span&) const = default;
};

using Spans = std::vector<Span>;

struct TpGeometry {
    int hidden = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int gdn_k_heads = 0;
    int gdn_v_heads = 0;
    int gdn_head_dim = 0;
    int experts = 0;
    int vocab = 0;
    TpHeadMap gdn_head_map = TpHeadMap::tiled;
};

TpGeometry tp_geometry(const ModelConfig& model, TpHeadMap gdn_head_map) noexcept;

// Global rows one rank keeps, in local order. The local head layout keeps the global head map
// (grouped or tiled), so kernels run unchanged on local dims. gdn_out_cols / attn_o_cols are the
// columns of the replicated output projection that this rank's heads produce.
struct TpShard {
    int rank = 0;
    int ranks = 1;
    int q_heads = 0;
    int kv_heads = 0;
    int gdn_k_heads = 0;
    int gdn_v_heads = 0;
    Span experts{};
    Span vocab{};
    Spans gdn_v_heads_pick;
    Spans gdn_qkv_rows;
    Spans gdn_z_rows;
    Spans gdn_qkvz_rows;
    Spans gdn_ba_rows;
    Spans gdn_out_cols;
    Spans attn_qkv_rows;
    Spans attn_qg_rows;
    Spans attn_k_rows;
    Spans attn_v_rows;
    Spans attn_o_cols;
};

std::string tp_unsupported_reason(const TpGeometry& g, int ranks);
TpShard plan_tp_shard(const TpGeometry& g, int ranks, int rank);
std::int64_t span_total(const Spans& spans) noexcept;

}  // namespace seppia::models::qwen4
