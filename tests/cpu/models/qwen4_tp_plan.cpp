#include "core/checkpoint.h"
#include "gguf_writer.h"
#include "models/qwen4/tp_plan.h"
#include "models/qwen4/tp_shard.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
namespace q4 = seppia::models::qwen4;

q4::TpGeometry qwen4_geometry(q4::TpHeadMap map) {
    q4::TpGeometry g{};
    g.hidden = 2048;
    g.q_heads = 16;
    g.kv_heads = 2;
    g.head_dim = 256;
    g.gdn_k_heads = 16;
    g.gdn_v_heads = 32;
    g.gdn_head_dim = 128;
    g.experts = 256;
    g.vocab = 248320;
    g.gdn_head_map = map;
    return g;
}

using Field = std::function<const q4::Spans&(const q4::TpShard&)>;

// Every global index in [0, total) is kept by exactly one rank.
void check_partition(const std::vector<q4::TpShard>& shards, std::int64_t total, const Field& f,
                     const char* what) {
    std::vector<int> hits(static_cast<std::size_t>(total), 0);
    for (const q4::TpShard& s : shards) {
        for (const q4::Span& sp : f(s)) {
            SEPPIA_TEST_CHECK(sp.begin >= 0 && sp.count > 0 && sp.begin + sp.count <= total);
            for (std::int64_t i = sp.begin; i < sp.begin + sp.count; ++i) {
                ++hits[static_cast<std::size_t>(i)];
            }
        }
    }
    for (std::size_t i = 0; i < hits.size(); ++i) {
        if (hits[i] != 1) std::printf("FAIL partition %s at %zu hits=%d\n", what, i, hits[i]);
        SEPPIA_TEST_EQ(hits[i], 1);
    }
}

std::vector<std::int64_t> expand(const q4::Spans& spans) {
    std::vector<std::int64_t> out;
    for (const q4::Span& sp : spans) {
        for (std::int64_t i = 0; i < sp.count; ++i) out.push_back(sp.begin + i);
    }
    return out;
}

int k_head_of(const q4::TpGeometry& g, int v_head, int k_heads, int v_heads) {
    return g.gdn_head_map == q4::TpHeadMap::tiled ? v_head % k_heads
                                                  : v_head / (v_heads / k_heads);
}

// Local v head j maps (under the same head map on local dims) to the local k head whose global
// k head is the one global v head pick[j] maps to.
void check_head_map_kept(const q4::TpGeometry& g, const q4::TpShard& s) {
    const std::vector<std::int64_t> picks = expand(s.gdn_v_heads_pick);
    SEPPIA_TEST_EQ(static_cast<int>(picks.size()), s.gdn_v_heads);
    for (int j = 0; j < s.gdn_v_heads; ++j) {
        const int global_k = k_head_of(g, static_cast<int>(picks[static_cast<std::size_t>(j)]),
                                       g.gdn_k_heads, g.gdn_v_heads);
        const int local_k = k_head_of(g, j, s.gdn_k_heads, s.gdn_v_heads);
        SEPPIA_TEST_EQ(global_k, s.gdn_k_heads * s.rank + local_k);
    }
}

void check_local_dims(const q4::TpGeometry& g, const q4::TpShard& s) {
    const std::int64_t hd = g.gdn_head_dim;
    const std::int64_t gdn_qkv = (2 * s.gdn_k_heads + s.gdn_v_heads) * hd;
    SEPPIA_TEST_EQ(q4::span_total(s.gdn_qkv_rows), gdn_qkv);
    SEPPIA_TEST_EQ(q4::span_total(s.gdn_qkvz_rows), gdn_qkv + s.gdn_v_heads * hd);
    SEPPIA_TEST_EQ(q4::span_total(s.gdn_ba_rows), 2 * s.gdn_v_heads);
    SEPPIA_TEST_EQ(q4::span_total(s.gdn_out_cols), s.gdn_v_heads * hd);
    SEPPIA_TEST_EQ(q4::span_total(s.attn_qkv_rows),
                   (std::int64_t{2} * s.q_heads + 2 * s.kv_heads) * g.head_dim);
    SEPPIA_TEST_EQ(q4::span_total(s.attn_o_cols), std::int64_t{s.q_heads} * g.head_dim);
}

void check_ranks(const q4::TpGeometry& g, int ranks) {
    std::vector<q4::TpShard> shards;
    for (int r = 0; r < ranks; ++r) shards.push_back(q4::plan_tp_shard(g, ranks, r));
    const std::int64_t hd = g.gdn_head_dim;
    const std::int64_t key_dim = std::int64_t{g.gdn_k_heads} * hd;
    const std::int64_t val_dim = std::int64_t{g.gdn_v_heads} * hd;
    const std::int64_t qkv_attn = (std::int64_t{2} * g.q_heads + 2 * g.kv_heads) * g.head_dim;
    check_partition(shards, g.gdn_v_heads, [](const q4::TpShard& s) -> const q4::Spans& {
        return s.gdn_v_heads_pick;
    }, "gdn_v_heads");
    check_partition(shards, 2 * key_dim + val_dim, [](const q4::TpShard& s) -> const q4::Spans& {
        return s.gdn_qkv_rows;
    }, "gdn_qkv_rows");
    check_partition(shards, 2 * key_dim + 2 * val_dim,
                    [](const q4::TpShard& s) -> const q4::Spans& { return s.gdn_qkvz_rows; },
                    "gdn_qkvz_rows");
    check_partition(shards, 2 * g.gdn_v_heads, [](const q4::TpShard& s) -> const q4::Spans& {
        return s.gdn_ba_rows;
    }, "gdn_ba_rows");
    check_partition(shards, val_dim, [](const q4::TpShard& s) -> const q4::Spans& {
        return s.gdn_out_cols;
    }, "gdn_out_cols");
    check_partition(shards, qkv_attn, [](const q4::TpShard& s) -> const q4::Spans& {
        return s.attn_qkv_rows;
    }, "attn_qkv_rows");
    check_partition(shards, std::int64_t{g.q_heads} * g.head_dim,
                    [](const q4::TpShard& s) -> const q4::Spans& { return s.attn_o_cols; },
                    "attn_o_cols");
    std::int64_t experts = 0;
    std::int64_t vocab = 0;
    for (const q4::TpShard& s : shards) {
        SEPPIA_TEST_EQ(s.experts.begin, experts);
        SEPPIA_TEST_EQ(s.vocab.begin, vocab);
        experts += s.experts.count;
        vocab += s.vocab.count;
        check_head_map_kept(g, s);
        check_local_dims(g, s);
    }
    SEPPIA_TEST_EQ(experts, std::int64_t{g.experts});
    SEPPIA_TEST_EQ(vocab, std::int64_t{g.vocab});
}

void test_partitions_and_head_maps() {
    for (const q4::TpHeadMap map : {q4::TpHeadMap::tiled, q4::TpHeadMap::grouped}) {
        for (const int ranks : {1, 2}) check_ranks(qwen4_geometry(map), ranks);
    }
}

void test_tp2_tiled_spans() {
    const q4::TpGeometry g = qwen4_geometry(q4::TpHeadMap::tiled);
    const q4::TpShard s = q4::plan_tp_shard(g, 2, 1);
    SEPPIA_TEST_CHECK((s.gdn_v_heads_pick == q4::Spans{{8, 8}, {24, 8}}));
    SEPPIA_TEST_CHECK((s.gdn_out_cols == q4::Spans{{1024, 1024}, {3072, 1024}}));
    SEPPIA_TEST_CHECK((s.attn_qkv_rows == q4::Spans{{4096, 4096}, {8448, 256}, {8960, 256}}));
    SEPPIA_TEST_CHECK((s.experts == q4::Span{128, 128}));
    SEPPIA_TEST_CHECK((s.vocab == q4::Span{124160, 124160}));
}

void test_unsupported() {
    const q4::TpGeometry g = qwen4_geometry(q4::TpHeadMap::tiled);
    SEPPIA_TEST_CHECK(q4::tp_unsupported_reason(g, 2).empty());
    SEPPIA_TEST_CHECK(!q4::tp_unsupported_reason(g, 3).empty());
    SEPPIA_TEST_CHECK(!q4::tp_unsupported_reason(g, 4).empty());
    SEPPIA_TEST_CHECK(!q4::tp_unsupported_reason(g, 0).empty());
    q4::TpGeometry odd_kv = g;
    odd_kv.kv_heads = 3;
    SEPPIA_TEST_CHECK(!q4::tp_unsupported_reason(odd_kv, 2).empty());
    SEPPIA_TEST_THROWS((void)q4::plan_tp_shard(g, 3, 0), std::runtime_error);
}

q4::TpGeometry tiny_geometry() {
    q4::TpGeometry g{};
    g.hidden = 64;
    g.q_heads = 4;
    g.kv_heads = 2;
    g.head_dim = 32;
    g.gdn_k_heads = 4;
    g.gdn_v_heads = 8;
    g.gdn_head_dim = 16;
    g.experts = 4;
    g.vocab = 8;
    g.gdn_head_map = q4::TpHeadMap::tiled;
    return g;
}

std::vector<float> coded_matrix(std::int64_t rows, std::int64_t cols) {
    std::vector<float> v(static_cast<std::size_t>(rows * cols));
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t c = 0; c < cols; ++c) {
            v[static_cast<std::size_t>(r * cols + c)] = static_cast<float>(r * 1000 + c);
        }
    }
    return v;
}

void check_coded(const checkpoint::Bundle& b, const std::string& name, const q4::Spans& rows,
                 std::int64_t cols, const q4::Spans& col_spans) {
    const std::vector<float> got = b.read_f32(name);
    const std::vector<std::int64_t> rs = expand(rows);
    const std::vector<std::int64_t> cs =
        col_spans.empty() ? expand(q4::Spans{{0, cols}}) : expand(col_spans);
    SEPPIA_TEST_EQ(got.size(), rs.size() * cs.size());
    for (std::size_t i = 0; i < rs.size(); ++i) {
        for (std::size_t j = 0; j < cs.size(); ++j) {
            SEPPIA_TEST_EQ(got[i * cs.size() + j], static_cast<float>(rs[i] * 1000 + cs[j]));
        }
    }
}

void test_apply_shard_gathers_gguf_bytes() {
    constexpr std::int64_t k_shared_inter = 64;
    const q4::TpGeometry g = tiny_geometry();
    const std::int64_t key_dim = std::int64_t{g.gdn_k_heads} * g.gdn_head_dim;
    const std::int64_t val_dim = std::int64_t{g.gdn_v_heads} * g.gdn_head_dim;
    const std::int64_t qkv = 2 * key_dim + val_dim;
    const std::int64_t attn_rows = (std::int64_t{2} * g.q_heads + 2 * g.kv_heads) * g.head_dim;
    const auto u = [](std::int64_t v) { return static_cast<uint64_t>(v); };

    test::TempDir tmp("seppia_qwen4_tp_shard");
    const std::filesystem::path path = tmp.child("tiny.gguf");
    uint64_t seed = 7;
    test::GgufWriter w;
    w.header(7, 0);
    w.add_f32_tensor("blk.0.attn_qkv_gate.weight", {u(g.hidden), u(qkv + val_dim)},
                     coded_matrix(qkv + val_dim, g.hidden));
    w.add_f32_tensor("blk.0.ssm_conv1d.weight", {4, u(qkv)}, coded_matrix(qkv, 4));
    w.add_f32_tensor("blk.0.ssm_a", {u(g.gdn_v_heads)}, coded_matrix(g.gdn_v_heads, 1));
    w.add_det_q8_0_tensor("blk.0.ssm_out.weight", {u(val_dim), u(g.hidden)}, seed, 1.0f);
    w.add_f32_tensor("blk.1.attn_qkv.weight", {u(g.hidden), u(attn_rows)},
                     coded_matrix(attn_rows, g.hidden));
    w.add_f32_tensor("blk.1.attn_output.weight", {u(g.q_heads * g.head_dim), u(g.hidden)},
                     coded_matrix(g.hidden, std::int64_t{g.q_heads} * g.head_dim));
    w.add_det_q8_0_tensor("blk.1.ffn_down_shexp.weight", {u(k_shared_inter), u(g.hidden)}, seed,
                          1.0f);
    w.emit_tensors(32);
    w.write_to(path);

    checkpoint::Bundle b(path);
    const std::vector<std::byte> out_full = b.read_bytes("blk.0.ssm_out.weight");
    const std::vector<std::byte> down_full = b.read_bytes("blk.1.ffn_down_shexp.weight");
    const q4::TpShard s = q4::plan_tp_shard(g, 2, 1);
    q4::apply_tp_shard(b, g, s, 2);

    check_coded(b, "blk.0.attn_qkv_gate.weight", s.gdn_qkvz_rows, g.hidden, {});
    check_coded(b, "blk.0.ssm_conv1d.weight", s.gdn_qkv_rows, 4, {});
    check_coded(b, "blk.0.ssm_a", s.gdn_v_heads_pick, 1, {});
    check_coded(b, "blk.1.attn_qkv.weight", s.attn_qkv_rows, g.hidden, {});
    check_coded(b, "blk.1.attn_output.weight", q4::Spans{{0, g.hidden}},
                std::int64_t{g.q_heads} * g.head_dim, {});
    SEPPIA_TEST_CHECK(b.read_bytes("blk.0.ssm_out.weight") == out_full);
    SEPPIA_TEST_CHECK(b.read_bytes("blk.1.ffn_down_shexp.weight") == down_full);
    const auto& out_ti = b.require("blk.0.ssm_out.weight");
    SEPPIA_TEST_EQ(out_ti.shape.front(), val_dim);
    SEPPIA_TEST_EQ(out_ti.shape.back(), std::int64_t{g.hidden});
}

void test_local_config() {
    ModelConfig m{};
    m.q_heads = 16;
    m.kv_heads = 2;
    m.gdn_k_heads = 16;
    m.gdn_v_heads = 32;
    m.shared_inter_size = 512;
    m.experts = 256;
    const q4::TpShard s = q4::plan_tp_shard(qwen4_geometry(q4::TpHeadMap::tiled), 2, 0);
    const ModelConfig local = q4::tp_local_config(m, s);
    SEPPIA_TEST_EQ(local.q_heads, 8);
    SEPPIA_TEST_EQ(local.kv_heads, 1);
    SEPPIA_TEST_EQ(local.gdn_k_heads, 8);
    SEPPIA_TEST_EQ(local.gdn_v_heads, 16);
    SEPPIA_TEST_EQ(local.shared_inter_size, 512);
    SEPPIA_TEST_EQ(local.experts, 256);
}

}  // namespace

int main() {
    return seppia::test::run("models_qwen4_tp_plan", [] {
        test_partitions_and_head_maps();
        test_tp2_tiled_spans();
        test_unsupported();
        test_apply_shard_gathers_gguf_bytes();
        test_local_config();
    });
}
