#include "models/qwen4/tp_plan.h"

#include "core/check.h"

#include <cstdint>
#include <string>

namespace seppia::models::qwen4 {
namespace {

constexpr int k_max_ranks = 4;

void append(Spans& out, std::int64_t begin, std::int64_t count) {
    if (count <= 0) return;
    if (!out.empty() && out.back().begin + out.back().count == begin) {
        out.back().count += count;
        return;
    }
    out.push_back({begin, count});
}

void append_scaled(Spans& out, const Spans& heads, std::int64_t width, std::int64_t offset) {
    for (const Span& h : heads) append(out, offset + h.begin * width, h.count * width);
}

Spans one(std::int64_t begin, std::int64_t count) {
    Spans out;
    append(out, begin, count);
    return out;
}

Span even_part(std::int64_t total, int ranks, int rank) {
    const std::int64_t per = total / ranks;
    return {per * rank, per};
}

Spans pick_gdn_v_heads(const TpGeometry& g, int ranks, int rank) {
    if (g.gdn_head_map == TpHeadMap::grouped) {
        const Span v = even_part(g.gdn_v_heads, ranks, rank);
        return one(v.begin, v.count);
    }
    const int k_local = g.gdn_k_heads / ranks;
    Spans out;
    for (int t = 0; t < g.gdn_v_heads / g.gdn_k_heads; ++t) {
        append(out, static_cast<std::int64_t>(t) * g.gdn_k_heads + k_local * rank, k_local);
    }
    return out;
}

std::string divisibility_reason(const TpGeometry& g, int ranks) {
    const auto bad = [ranks](int v) { return v <= 0 || v % ranks != 0; };
    if (bad(g.q_heads)) return "q_heads not divisible by ranks";
    if (bad(g.kv_heads)) return "kv_heads not divisible by ranks";
    if (bad(g.gdn_k_heads)) return "gdn_k_heads not divisible by ranks";
    if (g.gdn_v_heads <= 0 || g.gdn_v_heads % g.gdn_k_heads != 0) {
        return "gdn_v_heads not a multiple of gdn_k_heads";
    }
    if (bad(g.experts)) return "experts not divisible by ranks";
    if (bad(g.vocab)) return "vocab not divisible by ranks";
    return {};
}

void plan_gdn(const TpGeometry& g, TpShard& s) {
    const std::int64_t hd = g.gdn_head_dim;
    const std::int64_t key_dim = static_cast<std::int64_t>(g.gdn_k_heads) * hd;
    const std::int64_t val_dim = static_cast<std::int64_t>(g.gdn_v_heads) * hd;
    const Spans k_heads = one(static_cast<std::int64_t>(s.gdn_k_heads) * s.rank, s.gdn_k_heads);
    s.gdn_v_heads_pick = pick_gdn_v_heads(g, s.ranks, s.rank);

    append_scaled(s.gdn_qkv_rows, k_heads, hd, 0);
    append_scaled(s.gdn_qkv_rows, k_heads, hd, key_dim);
    append_scaled(s.gdn_qkv_rows, s.gdn_v_heads_pick, hd, 2 * key_dim);
    append_scaled(s.gdn_z_rows, s.gdn_v_heads_pick, hd, 0);
    s.gdn_qkvz_rows = s.gdn_qkv_rows;
    append_scaled(s.gdn_qkvz_rows, s.gdn_v_heads_pick, hd, 2 * key_dim + val_dim);
    append_scaled(s.gdn_ba_rows, s.gdn_v_heads_pick, 1, 0);
    append_scaled(s.gdn_ba_rows, s.gdn_v_heads_pick, 1, g.gdn_v_heads);
    append_scaled(s.gdn_out_cols, s.gdn_v_heads_pick, hd, 0);
}

void plan_attn(const TpGeometry& g, TpShard& s) {
    const std::int64_t hd = g.head_dim;
    const Spans q_heads = one(static_cast<std::int64_t>(s.q_heads) * s.rank, s.q_heads);
    const Spans kv_heads = one(static_cast<std::int64_t>(s.kv_heads) * s.rank, s.kv_heads);
    const std::int64_t qg_dim = static_cast<std::int64_t>(g.q_heads) * hd * 2;
    const std::int64_t kv_dim = static_cast<std::int64_t>(g.kv_heads) * hd;

    append_scaled(s.attn_qg_rows, q_heads, hd * 2, 0);
    append_scaled(s.attn_k_rows, kv_heads, hd, 0);
    append_scaled(s.attn_v_rows, kv_heads, hd, 0);
    append_scaled(s.attn_qkv_rows, q_heads, hd * 2, 0);
    append_scaled(s.attn_qkv_rows, kv_heads, hd, qg_dim);
    append_scaled(s.attn_qkv_rows, kv_heads, hd, qg_dim + kv_dim);
    append_scaled(s.attn_o_cols, q_heads, hd, 0);
}

}  // namespace

TpGeometry tp_geometry(const ModelConfig& model, TpHeadMap gdn_head_map) noexcept {
    TpGeometry g{};
    g.hidden = model.hidden;
    g.q_heads = model.q_heads;
    g.kv_heads = model.kv_heads;
    g.head_dim = model.head_dim;
    g.gdn_k_heads = model.gdn_k_heads;
    g.gdn_v_heads = model.gdn_v_heads;
    g.gdn_head_dim = model.gdn_head_dim;
    g.experts = model.experts;
    g.vocab = model.vocab_size;
    g.gdn_head_map = gdn_head_map;
    return g;
}

std::string tp_unsupported_reason(const TpGeometry& g, int ranks) {
    if (ranks < 1 || ranks > k_max_ranks) return "ranks must be in [1, 4]";
    if (g.hidden <= 0 || g.head_dim <= 0 || g.gdn_head_dim <= 0) return "missing model dims";
    return divisibility_reason(g, ranks);
}

TpShard plan_tp_shard(const TpGeometry& g, int ranks, int rank) {
    const std::string why = tp_unsupported_reason(g, ranks);
    SEPPIA_CHECK(why.empty(), "qwen4 tp: " + why);
    SEPPIA_CHECK(rank >= 0 && rank < ranks, "qwen4 tp: rank out of range");
    TpShard s{};
    s.rank = rank;
    s.ranks = ranks;
    s.q_heads = g.q_heads / ranks;
    s.kv_heads = g.kv_heads / ranks;
    s.gdn_k_heads = g.gdn_k_heads / ranks;
    s.gdn_v_heads = g.gdn_v_heads / ranks;
    s.experts = even_part(g.experts, ranks, rank);
    s.vocab = even_part(g.vocab, ranks, rank);
    plan_gdn(g, s);
    plan_attn(g, s);
    return s;
}

std::int64_t span_total(const Spans& spans) noexcept {
    std::int64_t total = 0;
    for (const Span& s : spans) total += s.count;
    return total;
}

}  // namespace seppia::models::qwen4
