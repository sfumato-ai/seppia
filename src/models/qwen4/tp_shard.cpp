#include "models/qwen4/tp_shard.h"

#include "core/check.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

struct ByteCut {
    std::size_t off = 0;
    std::size_t len = 0;
};

std::vector<ByteCut> column_cuts(const checkpoint::TensorInfo& t, const Spans& col_spans,
                                 std::size_t row_bytes, std::int64_t cols) {
    if (col_spans.empty()) return {ByteCut{0, row_bytes}};
    SEPPIA_CHECK(t.shape.size() == 2, "qwen4 tp: column cut needs a 2D tensor: " + t.name);
    std::vector<ByteCut> cuts;
    const auto rb = static_cast<std::int64_t>(row_bytes);
    for (const Span& c : col_spans) {
        SEPPIA_CHECK(c.begin >= 0 && c.count > 0 && c.begin + c.count <= cols &&
                         (c.begin * rb) % cols == 0 && (c.count * rb) % cols == 0,
                     "qwen4 tp: column cut off a quant block boundary: " + t.name);
        cuts.push_back({static_cast<std::size_t>(c.begin * rb / cols),
                        static_cast<std::size_t>(c.count * rb / cols)});
    }
    return cuts;
}

void gather_gdn(checkpoint::Bundle& b, const std::string& gp, const TpGeometry& g,
                const TpShard& s) {
    const std::int64_t key_dim = std::int64_t{g.gdn_k_heads} * g.gdn_head_dim;
    const std::int64_t val_dim = std::int64_t{g.gdn_v_heads} * g.gdn_head_dim;
    const std::int64_t qkv_dim = 2 * key_dim + val_dim;
    gather_tensor(b, gp + "attn_qkv_gate.weight", qkv_dim + val_dim, s.gdn_qkvz_rows);
    gather_tensor(b, gp + "attn_qkv.weight", qkv_dim, s.gdn_qkv_rows);
    gather_tensor(b, gp + "attn_gate.weight", val_dim, s.gdn_z_rows);
    gather_tensor(b, gp + "ssm_beta_alpha.weight", 2 * std::int64_t{g.gdn_v_heads}, s.gdn_ba_rows);
    gather_tensor(b, gp + "ssm_beta.weight", g.gdn_v_heads, s.gdn_v_heads_pick);
    gather_tensor(b, gp + "ssm_alpha.weight", g.gdn_v_heads, s.gdn_v_heads_pick);
    gather_tensor(b, gp + "ssm_conv1d.weight", qkv_dim, s.gdn_qkv_rows);
    gather_tensor(b, gp + "ssm_a", g.gdn_v_heads, s.gdn_v_heads_pick);
    gather_tensor(b, gp + "ssm_dt.bias", g.gdn_v_heads, s.gdn_v_heads_pick);
}

void gather_attn(checkpoint::Bundle& b, const std::string& gp, const TpGeometry& g,
                 const TpShard& s) {
    const std::int64_t qg_rows = std::int64_t{g.q_heads} * g.head_dim * 2;
    const std::int64_t kv_rows = std::int64_t{g.kv_heads} * g.head_dim;
    gather_tensor(b, gp + "attn_qkv.weight", qg_rows + 2 * kv_rows, s.attn_qkv_rows);
    gather_tensor(b, gp + "attn_q.weight", qg_rows, s.attn_qg_rows);
    gather_tensor(b, gp + "attn_k.weight", kv_rows, s.attn_k_rows);
    gather_tensor(b, gp + "attn_v.weight", kv_rows, s.attn_v_rows);
}

}  // namespace

void gather_tensor(checkpoint::Bundle& bundle, const std::string& name, std::int64_t rows,
                   const Spans& row_spans, const Spans& col_spans) {
    const checkpoint::TensorInfo* t = bundle.find(name);
    if (t == nullptr) return;
    SEPPIA_CHECK(t->source_container == weights::Container::gguf,
                 "qwen4 tp: only GGUF tensors can be sharded: " + name);
    SEPPIA_CHECK(rows > 0 && !t->shape.empty() && t->shape.back() == rows &&
                     t->bytes % static_cast<std::size_t>(rows) == 0 && t->data != nullptr,
                 "qwen4 tp: unexpected shape for " + name);
    std::int64_t numel = 1;
    for (const std::int64_t d : t->shape) numel *= d;
    const std::size_t row_bytes = t->bytes / static_cast<std::size_t>(rows);
    const std::vector<ByteCut> cuts = column_cuts(*t, col_spans, row_bytes, numel / rows);
    std::size_t out_row_bytes = 0;
    for (const ByteCut& c : cuts) out_row_bytes += c.len;

    std::vector<std::byte> out(static_cast<std::size_t>(span_total(row_spans)) * out_row_bytes);
    std::byte* dst = out.data();
    for (const Span& rs : row_spans) {
        SEPPIA_CHECK(rs.begin >= 0 && rs.count > 0 && rs.begin + rs.count <= rows,
                     "qwen4 tp: row span out of range for " + name);
        for (std::int64_t r = rs.begin; r < rs.begin + rs.count; ++r) {
            const std::byte* src = t->data + static_cast<std::size_t>(r) * row_bytes;
            for (const ByteCut& c : cuts) {
                std::memcpy(dst, src + c.off, c.len);
                dst += c.len;
            }
        }
    }
    std::vector<int64_t> shape = t->shape;
    shape.back() = span_total(row_spans);
    if (!col_spans.empty()) shape.front() = span_total(col_spans);
    bundle.replace_tensor(name, std::move(shape), std::move(out));
}

void apply_tp_shard(checkpoint::Bundle& bundle, const TpGeometry& g, const TpShard& shard,
                    int num_layers) {
    if (shard.ranks == 1) return;
    for (int il = 0; il < num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        if (bundle.contains(gp + "ssm_out.weight")) {
            gather_gdn(bundle, gp, g, shard);
        } else if (bundle.contains(gp + "attn_output.weight")) {
            gather_attn(bundle, gp, g, shard);
        }
    }
}

ModelConfig tp_local_config(const ModelConfig& global, const TpShard& shard) noexcept {
    ModelConfig m = global;
    if (shard.ranks <= 1) return m;
    m.q_heads = shard.q_heads;
    m.kv_heads = shard.kv_heads;
    m.gdn_k_heads = shard.gdn_k_heads;
    m.gdn_v_heads = shard.gdn_v_heads;
    m.kv_bytes_per_token_fp8 = global.kv_bytes_per_token_fp8 / shard.ranks;
    m.kv_bytes_per_token_fp16 = global.kv_bytes_per_token_fp16 / shard.ranks;
    return m;
}

}  // namespace seppia::models::qwen4
