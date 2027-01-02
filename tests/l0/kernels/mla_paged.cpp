#include "cuda/arena.h"
#include "cuda/probe.h"
#include "core/convert.h"
#include "cuda/dma.h"
#include "cuda/buffer.h"
#include "kernels/attn/mla.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/rope/rope.h"
#include "l0_harness.h"
#include "models/common/kv_resident.h"
#include "models/common/registry.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/internal.h"
#include "nn/ctx.h"
#include "seppia/spec.h"
#include "seppia/gpu.h"
#include "test_support.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::test::l0;

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<StEntry>& entries) {
    nlohmann::json header = nlohmann::json::object();
    std::size_t off = 0;
    for (const auto& e : entries) {
        header[e.name] = {
            {"dtype", e.dtype},
            {"shape", e.shape},
            {"data_offsets", {off, off + e.bytes.size()}},
        };
        off += e.bytes.size();
    }
    std::string hdr = header.dump();
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const uint64_t hdr_len = hdr.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            out.write(reinterpret_cast<const char*>(e.bytes.data()),
                      static_cast<std::streamsize>(e.bytes.size()));
        }
    }
}

StEntry make_f32(std::string name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> bytes(n * sizeof(float));
    std::vector<float> vals(n, val);
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    return {std::move(name), "F32", std::move(shape), std::move(bytes)};
}

StEntry make_bf16(std::string name, std::vector<int64_t> shape, float scale) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> bytes(n * sizeof(uint16_t));
    auto* p = reinterpret_cast<uint16_t*>(bytes.data());
    for (std::size_t i = 0; i < n; ++i) {
        const float v = scale * std::sin(static_cast<float>(i + 1) * 0.137f);
        p[i] = f32_to_bf16(v);
    }
    return {std::move(name), "BF16", std::move(shape), std::move(bytes)};
}

void build_synthetic_deepseek_dir(const std::filesystem::path& dir) {
    constexpr int k_layers = 4;
    constexpr int k_h = 256;
    constexpr int k_vocab = 512;
    constexpr int k_q_heads = 16;
    constexpr int k_hd = 512;
    constexpr int k_q_lora = 128;
    constexpr int k_o_lora = 64;
    constexpr int k_o_groups = 4;
    constexpr int k_experts = 8;
    constexpr int k_topk = 2;
    constexpr int k_inter = 128;

    nlohmann::json cfg = {
        {"architectures", {"DeepseekV41ForCausalLM"}},
        {"model_type", "deepseek_v41"},
        {"vocab_size", k_vocab},
        {"hidden_size", k_h},
        {"num_hidden_layers", k_layers},
        {"num_attention_heads", k_q_heads},
        {"head_dim", k_hd},
        {"qk_rope_head_dim", 64},
        {"q_lora_rank", k_q_lora},
        {"o_lora_rank", k_o_lora},
        {"o_groups", k_o_groups},
        {"sliding_window", 128},
        {"n_routed_experts", k_experts},
        {"num_experts_per_tok", k_topk},
        {"moe_intermediate_size", k_inter},
        {"shared_intermediate_size", k_inter},
        {"hc_count", 4},
        {"hc_sinkhorn_iters", 20},
        {"hc_eps", 1e-6},
        {"routed_scaling_factor", 1.5},
        {"swiglu_limit", 10.0},
        {"rms_norm_eps", 1e-6},
        {"rope_theta", 10000.0},
        {"yarn_rope_theta", 160000.0},
        {"orig_max_position_embeddings", 65536},
        {"indexer_n_heads", 32},
        {"indexer_head_dim", 128},
        {"indexer_topk", 64},
        {"candidate_block_size", 8},
        {"candidate_topk_blocks", 8},
        {"compress_ratios", {0, 2, 0, 1}},
        {"kv_source_layer_ids", {-1, 1, 1, 3}},
        {"index_source_layer_ids", {-1, 1, 1, 3}},
        {"engram_layer_ids", nlohmann::json::array()},
        {"engram_vocab_base", 64},
        {"has_vision", false},
        {"num_nextn_predict_layers", 0},
    };
    std::ofstream(dir / "config.json") << cfg.dump(2);

    std::vector<StEntry> ts;
    ts.push_back(make_bf16("model.embed_tokens.weight", {k_vocab, k_h}, 0.05f));
    ts.push_back(make_f32("model.norm.weight", {k_h}, 1.0f));
    ts.push_back(make_bf16("lm_head.weight", {k_vocab, k_h}, 0.02f));

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        ts.push_back(make_bf16(p + "hc_attn.fn.weight", {24, 4 * k_h}, 0.005f));
        ts.push_back(make_f32(p + "hc_attn.bias", {24}, 0.0f));
        ts.push_back(make_f32(p + "hc_attn.scale", {24}, 1.0f));
        ts.push_back(make_bf16(p + "hc_ffn.fn.weight", {24, 4 * k_h}, 0.005f));
        ts.push_back(make_f32(p + "hc_ffn.bias", {24}, 0.0f));
        ts.push_back(make_f32(p + "hc_ffn.scale", {24}, 1.0f));
        ts.push_back(make_f32(p + "input_layernorm.weight", {k_h}, 1.0f));
        ts.push_back(make_f32(p + "post_attention_layernorm.weight", {k_h}, 1.0f));
        ts.push_back(make_bf16(p + "self_attn.wq_a.weight", {k_q_lora, k_h}, 0.01f));
        ts.push_back(make_f32(p + "self_attn.q_norm.weight", {k_q_lora}, 1.0f));
        ts.push_back(make_bf16(p + "self_attn.wq_b.weight", {k_q_heads * k_hd, k_q_lora}, 0.01f));
        ts.push_back(make_bf16(p + "self_attn.wkv_a.weight", {k_hd, k_h}, 0.01f));
        ts.push_back(make_f32(p + "self_attn.kv_norm.weight", {k_hd}, 1.0f));
        ts.push_back(make_bf16(p + "self_attn.wo_a.weight",
                               {k_o_groups * k_o_lora, (k_q_heads * k_hd) / k_o_groups}, 0.01f));
        ts.push_back(make_bf16(p + "self_attn.wo_b.weight", {k_h, k_o_groups * k_o_lora}, 0.01f));
        ts.push_back(make_f32(p + "self_attn.attn_sink", {k_q_heads}, 0.1f));
        if (l == 1 || l == 3) {
            ts.push_back(make_f32(p + "self_attn.compress_gate.weight", {k_hd}, 0.05f));
            ts.push_back(make_f32(p + "self_attn.compress_norm.weight", {k_hd}, 1.0f));
            ts.push_back(make_bf16(p + "self_attn.indexer.wq.weight", {32 * 128, k_q_lora}, 0.01f));
            ts.push_back(make_bf16(p + "self_attn.indexer.wk.weight", {128, k_hd}, 0.01f));
            ts.push_back(make_bf16(p + "self_attn.indexer.weights_proj.weight", {32, k_h}, 0.01f));
            ts.push_back(make_f32(p + "self_attn.indexer.k_norm.weight", {128}, 1.0f));
            ts.push_back(make_f32(p + "self_attn.indexer.k_norm.bias", {128}, 0.0f));
        }
        ts.push_back(make_bf16(p + "mlp.gate.weight", {k_experts, k_h}, 0.01f));
        ts.push_back(make_f32(p + "mlp.gate.e_score_correction_bias", {k_experts}, 0.0f));
        ts.push_back(make_bf16(p + "mlp.shared_experts.gate_proj.weight", {k_inter, k_h}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.shared_experts.up_proj.weight", {k_inter, k_h}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.shared_experts.down_proj.weight", {k_h, k_inter}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.experts.w13.weight", {k_experts, 2 * k_inter, k_h}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.experts.w2.weight", {k_experts, k_h, k_inter}, 0.01f));
    }

    write_safetensors(dir / "model.safetensors", ts);
}

class FixedStubDrafter final : public spec::Drafter {
  public:
    explicit FixedStubDrafter(std::array<int32_t, 2> toks, Stream stream) : toks_(toks) {
        toks_dev_ = cuda::DeviceBuffer(sizeof(int32_t) * toks_.size());
        CUDA_CHECK(cudaMemcpyAsync(toks_dev_.data(), toks_.data(), toks_dev_.bytes(),
                                   cudaMemcpyHostToDevice, stream));
    }

    spec::Kind kind() const noexcept override { return spec::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return static_cast<int>(toks_.size()); }
    uint64_t fingerprint_hash() const noexcept override { return 0xDEADBEEF1234ULL; }
    spec::Proposal proposal_buffers() const noexcept override {
        return spec::Proposal{
            .mode = spec::Mode::greedy_only,
            .tokens_dev = static_cast<const int32_t*>(toks_dev_.data()),
            .max_tokens = static_cast<int>(toks_.size()),
            .host_count = static_cast<int>(toks_.size()),
        };
    }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    spec::Proposal propose(int32_t, int, float, uint64_t, Stream) override {
        return proposal_buffers();
    }
    spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return proposal_buffers();
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    void clear_caches() override {}

  private:
    std::array<int32_t, 2> toks_{};
    cuda::DeviceBuffer toks_dev_;
};

std::vector<uint16_t> make_bf16_vec(Rng& rng, std::size_t n, float scale = 0.5f) {
    std::vector<uint16_t> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = f32_to_bf16(static_cast<float>(rng.normal() * scale));
    }
    return v;
}

void test_paged_vs_linear_bit_identity(GpuContext& ctx) {
    Rng rng(4041ULL);
    constexpr int k_page_tokens = 16;
    constexpr int k_pages = 8;
    constexpr int k_q_heads = 16;
    constexpr int k_hd = 512;
    constexpr int k_ring = 160;
    constexpr int k_idx_heads = 32;
    constexpr int k_idx_hd = 128;
    constexpr int k_topk = 32;

    const std::vector<int32_t> shuffled_bt = {7, 2, 5, 0, 6, 1, 4, 3};
    DeviceArray<int32_t> bt_dev(shuffled_bt);

    const std::vector<float> sink_h(k_q_heads, 0.25f);
    DeviceArray<float> sink_dev(sink_h);
    const std::vector<uint16_t> win_lat_h = make_bf16_vec(rng, 128u * k_hd, 0.3f);
    DeviceArray<uint16_t> win_lat_dev(win_lat_h);

    for (attn::mla::LatentKvFormat fmt :
         {attn::mla::LatentKvFormat::fp8_fp4, attn::mla::LatentKvFormat::fp16}) {
        const std::size_t win_row_b = attn::mla::window_row_bytes(fmt);
        const std::size_t comp_row_b = attn::mla::compressed_row_bytes(fmt);
        const std::size_t idx_row_b = attn::sparse_indexer::row_bytes(fmt);

        DeviceArray<uint8_t> win_cache(static_cast<std::size_t>(k_ring) * win_row_b);
        if (fmt == attn::mla::LatentKvFormat::fp16) {
            attn::mla::pack_window_fp16(win_lat_dev.get(), 128, 0, k_ring, win_cache.get(),
                                        ctx.stream.get());
        } else {
            attn::mla::pack_window_fp8(win_lat_dev.get(), 128, 0, k_ring, win_cache.get(),
                                       ctx.stream.get());
        }

        for (int ratio : {1, 2, 4}) {
            const int rows_per_page = k_page_tokens / ratio;
            const int total_comp_rows = k_pages * rows_per_page;

            const std::vector<uint16_t> comp_lat_h =
                make_bf16_vec(rng, static_cast<std::size_t>(total_comp_rows) * k_hd, 0.4f);
            const std::vector<uint16_t> ik_h =
                make_bf16_vec(rng, static_cast<std::size_t>(total_comp_rows) * k_idx_hd, 0.4f);
            DeviceArray<uint16_t> comp_lat_dev(comp_lat_h);
            DeviceArray<uint16_t> ik_dev(ik_h);

            DeviceArray<uint8_t> comp_lin(static_cast<std::size_t>(total_comp_rows) * comp_row_b);
            DeviceArray<uint8_t> comp_pg(static_cast<std::size_t>(total_comp_rows) * comp_row_b);
            DeviceArray<uint8_t> ik_lin(static_cast<std::size_t>(total_comp_rows) * idx_row_b);
            DeviceArray<uint8_t> ik_pg(static_cast<std::size_t>(total_comp_rows) * idx_row_b);

            if (fmt == attn::mla::LatentKvFormat::fp16) {
                attn::mla::pack_compressed_fp16(comp_lat_dev.get(), total_comp_rows, 0,
                                                comp_lin.get(), nullptr, rows_per_page,
                                                ctx.stream.get());
                attn::mla::pack_compressed_fp16(comp_lat_dev.get(), total_comp_rows, 0,
                                                comp_pg.get(), bt_dev.get(), rows_per_page,
                                                ctx.stream.get());
            } else {
                attn::mla::pack_compressed_fp4(comp_lat_dev.get(), total_comp_rows, 0,
                                               comp_lin.get(), nullptr, rows_per_page,
                                               ctx.stream.get());
                attn::mla::pack_compressed_fp4(comp_lat_dev.get(), total_comp_rows, 0,
                                               comp_pg.get(), bt_dev.get(), rows_per_page,
                                               ctx.stream.get());
            }

            attn::sparse_indexer::PackKArgs pk_lin{};
            pk_lin.k_unrot_bf16 = ik_dev.get();
            pk_lin.count = total_comp_rows;
            pk_lin.dst_offset = 0;
            pk_lin.compress_ratio = ratio;
            pk_lin.cache_out = ik_lin.get();
            pk_lin.page_tokens = rows_per_page;
            pk_lin.kv_format = fmt;
            attn::sparse_indexer::pack_k_mxfp4(pk_lin, ctx.stream.get());

            attn::sparse_indexer::PackKArgs pk_pg = pk_lin;
            pk_pg.cache_out = ik_pg.get();
            pk_pg.block_table = bt_dev.get();
            attn::sparse_indexer::pack_k_mxfp4(pk_pg, ctx.stream.get());

            const std::vector<uint16_t> iq_h =
                make_bf16_vec(rng, 4u * k_idx_heads * k_idx_hd, 0.35f);
            std::vector<float> iw_h(4u * k_idx_heads, 0.25f);
            DeviceArray<uint16_t> iq_dev(iq_h);
            DeviceArray<float> iw_dev(iw_h);
            DeviceArray<float> scores_lin(static_cast<std::size_t>(4 * total_comp_rows));
            DeviceArray<float> scores_pg(static_cast<std::size_t>(4 * total_comp_rows));
            DeviceArray<int32_t> sel_lin(4u * k_topk);
            DeviceArray<int32_t> sel_pg(4u * k_topk);

            const int pos_base = k_pages * k_page_tokens - 4;
            attn::sparse_indexer::SelectArgs sa_lin{};
            sa_lin.iq_bf16 = iq_dev.get();
            sa_lin.iw_f32 = iw_dev.get();
            sa_lin.ik_cache = ik_lin.get();
            sa_lin.scratch_scores = scores_lin.get();
            sa_lin.out_indices = sel_lin.get();
            sa_lin.tokens = 4;
            sa_lin.heads = k_idx_heads;
            sa_lin.head_dim = k_idx_hd;
            sa_lin.compress_len = total_comp_rows;
            sa_lin.pos_base = pos_base;
            sa_lin.compress_ratio = ratio;
            sa_lin.top_k = k_topk;
            sa_lin.page_tokens = rows_per_page;
            sa_lin.scratch_stride = total_comp_rows;
            sa_lin.kv_format = fmt;
            sa_lin.mode = (total_comp_rows > k_topk) ? attn::sparse_indexer::IndexMode::level1
                                                     : attn::sparse_indexer::IndexMode::full;
            attn::sparse_indexer::score_and_select(sa_lin, ctx.stream.get());

            attn::sparse_indexer::SelectArgs sa_pg = sa_lin;
            sa_pg.ik_cache = ik_pg.get();
            sa_pg.block_table = bt_dev.get();
            sa_pg.scratch_scores = scores_pg.get();
            sa_pg.out_indices = sel_pg.get();
            attn::sparse_indexer::score_and_select(sa_pg, ctx.stream.get());

            const std::vector<uint16_t> q_h = make_bf16_vec(rng, 4u * k_q_heads * k_hd, 0.3f);
            DeviceArray<uint16_t> q_dev(q_h);
            DeviceArray<uint16_t> dec_lin(k_q_heads * k_hd);
            DeviceArray<uint16_t> dec_pg(k_q_heads * k_hd);
            DeviceArray<uint16_t> pre_lin(4u * k_q_heads * k_hd);
            DeviceArray<uint16_t> pre_pg(4u * k_q_heads * k_hd);

            attn::mla::DualBranchArgs da_lin{};
            da_lin.q_bf16 = q_dev.get();
            da_lin.window_cache = win_cache.get();
            da_lin.compressed_cache = comp_lin.get();
            da_lin.selected_indices = sel_lin.get();
            da_lin.attn_sink = sink_dev.get();
            da_lin.out_bf16 = dec_lin.get();
            da_lin.batch = 1;
            da_lin.q_heads = k_q_heads;
            da_lin.head_dim = k_hd;
            da_lin.rope_dim = 64;
            da_lin.window_size = 128;
            da_lin.ring_slots = k_ring;
            da_lin.max_selected = k_topk;
            da_lin.page_tokens = rows_per_page;
            da_lin.compress_ratio = ratio;
            da_lin.pos_base = pos_base;
            da_lin.compress_len = total_comp_rows;
            da_lin.kv_format = fmt;
            attn::mla::dual_branch_decode(da_lin, ctx.stream.get());

            attn::mla::DualBranchArgs da_pg = da_lin;
            da_pg.compressed_cache = comp_pg.get();
            da_pg.selected_indices = sel_pg.get();
            da_pg.block_table = bt_dev.get();
            da_pg.out_bf16 = dec_pg.get();
            attn::mla::dual_branch_decode(da_pg, ctx.stream.get());

            attn::mla::DualBranchArgs pa_lin = da_lin;
            pa_lin.batch = 4;
            pa_lin.out_bf16 = pre_lin.get();
            attn::mla::dual_branch_prefill(pa_lin, ctx.stream.get());

            attn::mla::DualBranchArgs pa_pg = da_pg;
            pa_pg.batch = 4;
            pa_pg.out_bf16 = pre_pg.get();
            attn::mla::dual_branch_prefill(pa_pg, ctx.stream.get());

            ctx.sync();

            const auto sel_lin_h = sel_lin.download();
            const auto sel_pg_h = sel_pg.download();
            SEPPIA_TEST_EQ(
                std::memcmp(sel_lin_h.data(), sel_pg_h.data(), sel_lin_h.size() * sizeof(int32_t)),
                0);
            const auto dec_lin_h = dec_lin.download();
            const auto dec_pg_h = dec_pg.download();
            SEPPIA_TEST_EQ(
                std::memcmp(dec_lin_h.data(), dec_pg_h.data(), dec_lin_h.size() * sizeof(uint16_t)),
                0);
            const auto pre_lin_h = pre_lin.download();
            const auto pre_pg_h = pre_pg.download();
            SEPPIA_TEST_EQ(
                std::memcmp(pre_lin_h.data(), pre_pg_h.data(), pre_lin_h.size() * sizeof(uint16_t)),
                0);
        }
    }
}

void test_coherent_res_table_mutation(GpuContext& ctx) {
    Rng rng(5051ULL);
    constexpr int k_rows_per_page = 8;
    constexpr int k_q_heads = 16;
    constexpr int k_hd = 512;
    constexpr int k_ring = 32;
    constexpr int k_topk = 8;
    const std::size_t comp_row_b = attn::mla::compressed_row_bytes(attn::mla::LatentKvFormat::fp8_fp4);
    const std::size_t win_row_b = attn::mla::window_row_bytes(attn::mla::LatentKvFormat::fp8_fp4);

    DeviceArray<uint8_t> win_cache(k_ring * win_row_b);
    CUDA_CHECK(cudaMemsetAsync(win_cache.get(), 0, win_cache.bytes(), ctx.stream.get()));

    const std::vector<uint16_t> lat0 = make_bf16_vec(rng, k_rows_per_page * k_hd, 0.8f);
    std::vector<uint16_t> lat1(k_rows_per_page * k_hd);
    for (std::size_t i = 0; i < lat1.size(); ++i) {
        lat1[i] = f32_to_bf16(-bf16_to_f32(lat0[i]) - 0.5f);
    }
    DeviceArray<uint16_t> lat0_dev(lat0);
    DeviceArray<uint16_t> lat1_dev(lat1);

    DeviceArray<uint8_t> comp_vram(2u * k_rows_per_page * comp_row_b);
    attn::mla::pack_compressed_fp4(lat0_dev.get(), k_rows_per_page, 0, comp_vram.get(), nullptr,
                                   k_rows_per_page, ctx.stream.get());
    attn::mla::pack_compressed_fp4(lat1_dev.get(), k_rows_per_page, k_rows_per_page,
                                   comp_vram.get(), nullptr, k_rows_per_page, ctx.stream.get());

    const std::vector<int32_t> bt_h = {0};
    const std::vector<int32_t> sel_h = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<float> sink_h(k_q_heads, 0.1f);
    const std::vector<uint16_t> q_h = make_bf16_vec(rng, k_q_heads * k_hd, 0.4f);

    DeviceArray<int32_t> bt_dev(bt_h);
    DeviceArray<int32_t> sel_dev(sel_h);
    DeviceArray<float> sink_dev(sink_h);
    DeviceArray<uint16_t> q_dev(q_h);
    DeviceArray<int32_t> res_table_dev(std::vector<int32_t>{0});
    DeviceArray<int32_t> res_table_vslot1(std::vector<int32_t>{1});
    DeviceArray<uint16_t> out0_dev(k_q_heads * k_hd);
    DeviceArray<uint16_t> out1_dev(k_q_heads * k_hd);
    DeviceArray<uint16_t> out1_ref_dev(k_q_heads * k_hd);

    attn::mla::DualBranchArgs da{};
    da.q_bf16 = q_dev.get();
    da.window_cache = win_cache.get();
    da.compressed_cache = comp_vram.get();
    da.selected_indices = sel_dev.get();
    da.block_table = bt_dev.get();
    da.res_table = res_table_dev.get();
    da.res_table_pages = 1;
    da.attn_sink = sink_dev.get();
    da.out_bf16 = out0_dev.get();
    da.batch = 1;
    da.q_heads = k_q_heads;
    da.head_dim = k_hd;
    da.rope_dim = 64;
    da.window_size = 16;
    da.ring_slots = k_ring;
    da.max_selected = k_topk;
    da.page_tokens = k_rows_per_page;
    da.compress_ratio = 2;
    da.pos_base = 16;
    da.compress_len = k_rows_per_page;
    da.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    CUDA_CHECK(cudaMemcpyAsync(res_table_dev.get(), res_table_vslot1.get(), sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, ctx.stream.get()));

    da.out_bf16 = out1_dev.get();
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.res_table = res_table_vslot1.get();
    da.out_bf16 = out1_ref_dev.get();
    attn::mla::dual_branch_decode(da, ctx.stream.get());
    ctx.sync();

    const auto o0 = out0_dev.download();
    const auto o1 = out1_dev.download();
    const auto o1_ref = out1_ref_dev.download();
    SEPPIA_TEST_CHECK(std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(uint16_t)) != 0);
    SEPPIA_TEST_EQ(std::memcmp(o1.data(), o1_ref.data(), o1.size() * sizeof(uint16_t)), 0);
}

void test_kv_resident_heterogeneous_decode_and_prefill_parity(GpuContext& ctx) {
    Rng rng(6061ULL);
    constexpr int k_page_tokens = 16;
    constexpr int k_res_pages = 1024;
    constexpr int k_max_pages = 1040;
    constexpr int k_used_pages = 6;
    constexpr int k_q_heads = 16;
    constexpr int k_hd = 512;
    constexpr int k_ring = 160;
    constexpr int k_topk = 32;
    constexpr std::array<int, 2> k_ratios = {2, 1};

    const std::size_t comp_row_b = attn::mla::compressed_row_bytes(attn::mla::LatentKvFormat::fp8_fp4);
    const std::size_t win_row_b = attn::mla::window_row_bytes(attn::mla::LatentKvFormat::fp8_fp4);

    std::vector<models::KvResidentPlaneSpec> planes;
    for (int r : k_ratios) {
        planes.push_back(models::KvResidentPlaneSpec{
            .k_page_stride_bytes = static_cast<std::size_t>(k_page_tokens / r) * comp_row_b,
            .v_page_stride_bytes = 0,
            .aux_page_stride_bytes = 0,
            .sparse_block_tokens = r,
        });
    }

    models::KvResident kv_res;
    kv_res.init(
        models::KvResidentConfig{
            .num_layers = 2,
            .max_pages = k_max_pages,
            .resident_pages = k_res_pages,
            .initial_pages = 16,
            .max_active_slots = 1,
            .page_tokens = k_page_tokens,
            .sparse_block_tokens = 1,
            .max_selected_blocks_per_row = k_topk,
            .max_step_rows = 4,
            .prefill_stage_pages = 16,
            .planes = planes,
            .headroom_bytes = mem::k_min_host_headroom_bytes,
        },
        ctx.stream.get());

    const std::vector<int32_t> bt_h = {5, 1, 4, 0, 3, 2};
    DeviceArray<int32_t> bt_dev(bt_h);
    DeviceArray<uint8_t> win_cache(k_ring * win_row_b);
    CUDA_CHECK(cudaMemsetAsync(win_cache.get(), 0, win_cache.bytes(), ctx.stream.get()));
    const std::vector<float> sink_h(k_q_heads, 0.2f);
    DeviceArray<float> sink_dev(sink_h);
    const std::vector<uint16_t> q_h = make_bf16_vec(rng, 4u * k_q_heads * k_hd, 0.35f);
    DeviceArray<uint16_t> q_dev(q_h);

    for (int l = 0; l < 2; ++l) {
        const int ratio = k_ratios[static_cast<std::size_t>(l)];
        const int rpp = k_page_tokens / ratio;
        const int pre_rows = (k_used_pages - 1) * rpp;
        const int dec_rows = 2;
        const int tot_rows = pre_rows + dec_rows;
        const std::size_t page_b = planes[static_cast<std::size_t>(l)].k_page_stride_bytes;

        const std::vector<uint16_t> lat_h =
            make_bf16_vec(rng, static_cast<std::size_t>(tot_rows) * k_hd, 0.4f);
        DeviceArray<uint16_t> lat_dev(lat_h);

        DeviceArray<uint8_t> vram_ref(static_cast<std::size_t>(k_used_pages) * page_b);
        DeviceArray<uint8_t> vram_res(static_cast<std::size_t>(k_res_pages) * page_b);
        CUDA_CHECK(cudaMemsetAsync(vram_ref.get(), 0, vram_ref.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(vram_res.get(), 0, vram_res.bytes(), ctx.stream.get()));

        attn::mla::pack_compressed_fp4(lat_dev.get(), pre_rows, 0, vram_ref.get(), bt_dev.get(),
                                       rpp, ctx.stream.get());

        kv_res.prefill_stage_and_d2h(
            l, 0, k_used_pages - 1, false, bt_dev.get(), bt_h, vram_res.get(), nullptr, nullptr,
            ctx.stream.get(), [&](const models::KvResidentStageTarget& stg) {
                attn::mla::pack_compressed_fp4(lat_dev.get(), pre_rows, 0, stg.k, nullptr,
                                               rpp, ctx.stream.get());
            });

        std::vector<int32_t> sel_pre_h(4u * k_topk, -1);
        for (int t = 0; t < 4; ++t) {
            for (int k = 0; k < std::min(k_topk, pre_rows); ++k) {
                sel_pre_h[static_cast<std::size_t>(t * k_topk + k)] = k;
            }
        }
        DeviceArray<int32_t> sel_pre_dev(sel_pre_h);
        DeviceArray<uint16_t> pre_ref_out(4u * k_q_heads * k_hd);
        DeviceArray<uint16_t> pre_res_out(4u * k_q_heads * k_hd);

        attn::mla::DualBranchArgs pa{};
        pa.q_bf16 = q_dev.get();
        pa.window_cache = win_cache.get();
        pa.compressed_cache = vram_ref.get();
        pa.selected_indices = sel_pre_dev.get();
        pa.block_table = bt_dev.get();
        pa.attn_sink = sink_dev.get();
        pa.out_bf16 = pre_ref_out.get();
        pa.batch = 4;
        pa.q_heads = k_q_heads;
        pa.head_dim = k_hd;
        pa.rope_dim = 64;
        pa.window_size = 128;
        pa.ring_slots = k_ring;
        pa.max_selected = k_topk;
        pa.page_tokens = rpp;
        pa.compress_ratio = ratio;
        pa.pos_base = (k_used_pages - 1) * k_page_tokens - 4;
        pa.compress_len = pre_rows;
        pa.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
        attn::mla::dual_branch_prefill(pa, ctx.stream.get());

        cuda::Arena scratch_arena(std::size_t{4} << 20);
        nn::Ctx nc = nn::Ctx::over(scratch_arena.data(), scratch_arena.capacity_bytes(),
                                   ctx.stream.get());
        kv_res.run_prefill_staged(
            l, pa.pos_base, 4, (k_used_pages - 1) * k_page_tokens, bt_dev.get(), k_used_pages,
            sel_pre_dev.get(), k_topk, 0, vram_res.get(), nullptr, nullptr, nc,
            [&](const models::KvResidentPrefillSlice& sl) {
                attn::mla::DualBranchArgs sub = pa;
                sub.q_bf16 =
                    q_dev.get() + static_cast<std::size_t>(sl.row_offset) * k_q_heads * k_hd;
                sub.out_bf16 =
                    pre_res_out.get() + static_cast<std::size_t>(sl.row_offset) * k_q_heads * k_hd;
                sub.selected_indices =
                    sel_pre_dev.get() + static_cast<std::size_t>(sl.row_offset) * k_topk;
                sub.batch = sl.num_rows;
                sub.pos_base = pa.pos_base + sl.row_offset;
                sub.compressed_cache = sl.k_cache;
                sub.block_table = sl.is_linear_staged ? nullptr : bt_dev.get();
                sub.res_table = sl.res_table;
                sub.res_table_pages = sl.res_table_pages;
                attn::mla::dual_branch_prefill(sub, nc.stream);
            });

        attn::mla::pack_compressed_fp4(
            lat_dev.get() + static_cast<std::size_t>(pre_rows) * k_hd, dec_rows, pre_rows,
            vram_ref.get(), bt_dev.get(), rpp, ctx.stream.get());

        const models::KvResidentPackView pv = kv_res.pack_view(l);
        const attn::mla::KvResidentWrite rw{
            .res_table = pv.res_table,
            .res_table_pages = pv.res_table_pages,
            .host_chunks = pv.host_chunks,
            .host_slab_pages = pv.host_slab_pages,
            .host_slab_offset_bytes = pv.host_k_slab_offset_bytes,
            .host_page_stride_bytes = pv.host_k_page_stride_bytes,
        };
        attn::mla::pack_compressed_fp4(
            lat_dev.get() + static_cast<std::size_t>(pre_rows) * k_hd, dec_rows, pre_rows,
            vram_res.get(), bt_dev.get(), rpp, ctx.stream.get(), nullptr, &rw);

        std::vector<int32_t> sel_dec_h(k_topk, -1);
        for (int k = 0; k < std::min(k_topk, tot_rows); ++k) {
            sel_dec_h[static_cast<std::size_t>(k)] = tot_rows - 1 - k;
        }
        DeviceArray<int32_t> sel_dec_dev(sel_dec_h);

        kv_res.resolve_and_copy_solo(l, tot_rows * ratio - 1, 1, bt_dev.get(), k_used_pages,
                                     sel_dec_dev.get(), k_topk, false, vram_res.get(), nullptr,
                                     nullptr, ctx.stream.get());

        DeviceArray<uint16_t> dec_ref_out(k_q_heads * k_hd);
        DeviceArray<uint16_t> dec_res_out(k_q_heads * k_hd);

        attn::mla::DualBranchArgs da = pa;
        da.batch = 1;
        da.pos_base = tot_rows * ratio - 1;
        da.compress_len = tot_rows;
        da.selected_indices = sel_dec_dev.get();
        da.out_bf16 = dec_ref_out.get();
        attn::mla::dual_branch_decode(da, ctx.stream.get());

        attn::mla::DualBranchArgs da_res = da;
        da_res.compressed_cache = vram_res.get();
        da_res.res_table = pv.res_table;
        da_res.res_table_pages = pv.res_table_pages;
        da_res.out_bf16 = dec_res_out.get();
        attn::mla::dual_branch_decode(da_res, ctx.stream.get());

        ctx.sync();

        const auto pre_ref_h = pre_ref_out.download();
        const auto pre_res_h = pre_res_out.download();
        SEPPIA_TEST_EQ(
            std::memcmp(pre_ref_h.data(), pre_res_h.data(), pre_ref_h.size() * sizeof(uint16_t)),
            0);
        const auto dec_ref_h = dec_ref_out.download();
        const auto dec_res_h = dec_res_out.download();
        SEPPIA_TEST_EQ(
            std::memcmp(dec_ref_h.data(), dec_res_h.data(), dec_ref_h.size() * sizeof(uint16_t)),
            0);
    }

    kv_res.release();
}

void test_padded_c8_bucket_and_l20_mask_isolation(GpuContext& ctx) {
    Rng rng(7071ULL);
    constexpr int k_bucket = 8;
    constexpr int k_max_slots = 8;
    constexpr int k_pages_per_slot = 4;
    constexpr int k_rpp = 8;
    constexpr int k_hd = 512;
    constexpr int k_q_heads = 16;
    constexpr int k_ring = 32;
    constexpr int k_idx_heads = 32;
    constexpr int k_idx_hd = 128;
    constexpr int k_topk = 32;
    constexpr int k_mask_stride = 8;

    const std::size_t win_row_b = attn::mla::window_row_bytes(attn::mla::LatentKvFormat::fp8_fp4);
    const std::size_t win_slot_b = static_cast<std::size_t>(k_ring) * win_row_b;
    const std::size_t comp_row_b =
        attn::mla::compressed_row_bytes(attn::mla::LatentKvFormat::fp8_fp4);
    const std::size_t idx_row_b = attn::sparse_indexer::row_bytes(attn::mla::LatentKvFormat::fp8_fp4);

    const std::vector<int32_t> slot_ids_h = {0, 2, 5, 7, -1, -1, -1, -1};
    const std::vector<int32_t> pos_h = {0, 3, 17, 25, 0, 0, 0, 0};
    const std::vector<int32_t> clen_h = {0, 0, 1, 0, 0, 8, 0, 12};

    std::vector<int32_t> bt_h(k_max_slots * k_pages_per_slot, 0);
    for (int s = 0; s < k_max_slots; ++s) {
        for (int p = 0; p < k_pages_per_slot; ++p) {
            bt_h[static_cast<std::size_t>(s * k_pages_per_slot + p)] = s * k_pages_per_slot + p;
        }
    }

    DeviceArray<int32_t> slot_ids_dev(slot_ids_h);
    DeviceArray<int32_t> pos_dev(pos_h);
    DeviceArray<int32_t> clen_dev(clen_h);
    DeviceArray<int32_t> post_clen_dev(k_max_slots);
    DeviceArray<int32_t> bt_dev(bt_h);

    DeviceArray<uint8_t> win_cache(static_cast<std::size_t>(k_max_slots) * win_slot_b);
    DeviceArray<uint8_t> comp_cache(static_cast<std::size_t>(k_max_slots * k_pages_per_slot * k_rpp) *
                                    comp_row_b);
    DeviceArray<uint8_t> ik_cache(static_cast<std::size_t>(k_max_slots * k_pages_per_slot * k_rpp) *
                                  idx_row_b);
    CUDA_CHECK(cudaMemsetAsync(win_cache.get(), 0, win_cache.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(comp_cache.get(), 0, comp_cache.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(ik_cache.get(), 0, ik_cache.bytes(), ctx.stream.get()));

    DeviceArray<float> st_kv(static_cast<std::size_t>(k_max_slots) * k_hd);
    DeviceArray<float> st_sc(static_cast<std::size_t>(k_max_slots) * k_hd);
    DeviceArray<int32_t> st_val(std::vector<int32_t>{0, 0, 1, 0, 0, 1, 0, 1});
    CUDA_CHECK(cudaMemsetAsync(st_kv.get(), 0, st_kv.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(st_sc.get(), 0, st_sc.bytes(), ctx.stream.get()));

    DeviceArray<float> gate_w(std::vector<float>(k_hd, 0.1f));
    DeviceArray<float> norm_w(std::vector<float>(k_hd, 1.0f));
    DeviceArray<uint16_t> kv_in(make_bf16_vec(rng, k_bucket * k_hd, 0.3f));
    DeviceArray<uint16_t> comp_out(k_bucket * k_hd);
    DeviceArray<int32_t> dst_rows(k_bucket);
    DeviceArray<int64_t> comp_pos(k_bucket);

    attn::mla::pack_window_fp8(kv_in.get(), k_bucket, 0, k_ring, win_cache.get(), ctx.stream.get(),
                               pos_dev.get(), slot_ids_dev.get(), win_slot_b);

    attn::mla::CompressSlotsArgs csa{};
    csa.kv_bf16 = kv_in.get();
    csa.gate_w_f32 = gate_w.get();
    csa.norm_w_f32 = norm_w.get();
    csa.rms_eps = 1e-6f;
    csa.count = k_bucket;
    csa.ratio = 2;
    csa.batch_slot_ids = slot_ids_dev.get();
    csa.compress_len_dev = clen_dev.get();
    csa.post_compress_len_dev = post_clen_dev.get();
    csa.state_kv_base = st_kv.get();
    csa.state_score_base = st_sc.get();
    csa.state_valid_base = st_val.get();
    csa.state_kv_slot_stride_elems = k_hd;
    csa.state_score_slot_stride_elems = k_hd;
    csa.out_bf16 = comp_out.get();
    csa.out_dst_row_ids = dst_rows.get();
    csa.out_comp_pos_i64 = comp_pos.get();
    attn::mla::compress_pool_slots(csa, ctx.stream.get());

    attn::mla::pack_compressed_fp4(comp_out.get(), k_bucket, 0, comp_cache.get(), bt_dev.get(),
                                   k_rpp, ctx.stream.get(), nullptr, nullptr, slot_ids_dev.get(),
                                   k_pages_per_slot, dst_rows.get());

    DeviceArray<uint16_t> ik_in(make_bf16_vec(rng, k_bucket * k_idx_hd, 0.3f));
    attn::sparse_indexer::PackKArgs pk{};
    pk.k_unrot_bf16 = ik_in.get();
    pk.count = k_bucket;
    pk.dst_row_ids = dst_rows.get();
    pk.compress_ratio = 2;
    pk.cache_out = ik_cache.get();
    pk.block_table = bt_dev.get();
    pk.page_tokens = k_rpp;
    pk.batch_slot_ids = slot_ids_dev.get();
    pk.block_table_stride = k_pages_per_slot;
    pk.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
    attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());

    DeviceArray<uint16_t> iq_dev(make_bf16_vec(rng, k_bucket * k_idx_heads * k_idx_hd, 0.25f));
    DeviceArray<float> iw_dev(std::vector<float>(k_bucket * k_idx_heads, 0.2f));
    DeviceArray<float> sc_dev(static_cast<std::size_t>(k_bucket * k_pages_per_slot * k_rpp));
    DeviceArray<int32_t> sel_dev(k_bucket * k_topk);
    DeviceArray<uint8_t> mask_dev(k_max_slots * k_mask_stride);
    CUDA_CHECK(cudaMemsetAsync(mask_dev.get(), 0xAA, mask_dev.bytes(), ctx.stream.get()));

    attn::sparse_indexer::SelectArgs sa{};
    sa.iq_bf16 = iq_dev.get();
    sa.iw_f32 = iw_dev.get();
    sa.ik_cache = ik_cache.get();
    sa.block_table = bt_dev.get();
    sa.batch_slot_ids = slot_ids_dev.get();
    sa.block_table_stride = k_pages_per_slot;
    sa.scratch_scores = sc_dev.get();
    sa.out_indices = sel_dev.get();
    sa.out_candidate_block_mask = mask_dev.get();
    sa.candidate_mask_stride = k_mask_stride;
    sa.tokens = k_bucket;
    sa.heads = k_idx_heads;
    sa.head_dim = k_idx_hd;
    sa.compress_len = k_pages_per_slot * k_rpp;
    sa.compress_len_dev = post_clen_dev.get();
    sa.max_compress_len = k_pages_per_slot * k_rpp;
    sa.pos_dev = pos_dev.get();
    sa.compress_ratio = 2;
    sa.top_k = k_topk;
    sa.page_tokens = k_rpp;
    sa.candidate_block_size = 4;
    sa.candidate_topk_blocks = 2;
    sa.scratch_stride = k_pages_per_slot * k_rpp;
    sa.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
    sa.mode = attn::sparse_indexer::IndexMode::level1;
    attn::sparse_indexer::score_and_select(sa, ctx.stream.get());

    DeviceArray<uint16_t> q_dev(make_bf16_vec(rng, k_bucket * k_q_heads * k_hd, 0.3f));
    DeviceArray<float> sink_dev(std::vector<float>(k_q_heads, 0.1f));
    DeviceArray<uint16_t> out_dev(k_bucket * k_q_heads * k_hd);
    CUDA_CHECK(cudaMemsetAsync(out_dev.get(), 0x55, out_dev.bytes(), ctx.stream.get()));

    attn::mla::DualBranchArgs da{};
    da.q_bf16 = q_dev.get();
    da.window_cache = win_cache.get();
    da.compressed_cache = comp_cache.get();
    da.selected_indices = sel_dev.get();
    da.block_table = bt_dev.get();
    da.attn_sink = sink_dev.get();
    da.out_bf16 = out_dev.get();
    da.batch = k_bucket;
    da.q_heads = k_q_heads;
    da.head_dim = k_hd;
    da.rope_dim = 64;
    da.window_size = 16;
    da.ring_slots = k_ring;
    da.max_selected = k_topk;
    da.page_tokens = k_rpp;
    da.compress_ratio = 2;
    da.pos_dev = pos_dev.get();
    da.compress_len = k_pages_per_slot * k_rpp;
    da.compress_len_dev = post_clen_dev.get();
    da.batch_slot_ids = slot_ids_dev.get();
    da.window_slot_stride_bytes = win_slot_b;
    da.block_table_stride = k_pages_per_slot;
    da.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
    attn::mla::dual_branch_decode(da, ctx.stream.get());
    ctx.sync();

    const auto sel_h = sel_dev.download();
    for (int i = 4; i < k_bucket; ++i) {
        for (int k = 0; k < k_topk; ++k) {
            SEPPIA_TEST_EQ(sel_h[static_cast<std::size_t>(i * k_topk + k)], -1);
        }
    }
    const auto out_h = out_dev.download();
    for (int i = 4; i < k_bucket; ++i) {
        const std::size_t off = static_cast<std::size_t>(i * k_q_heads * k_hd);
        for (int j = 0; j < k_q_heads * k_hd; ++j) {
            SEPPIA_TEST_EQ(out_h[off + static_cast<std::size_t>(j)], uint16_t{0});
        }
    }

    const auto mask_h = mask_dev.download();
    for (int unused_slot : {1, 3, 4, 6}) {
        const std::size_t off = static_cast<std::size_t>(unused_slot * k_mask_stride);
        for (int b = 0; b < k_mask_stride; ++b) {
            SEPPIA_TEST_EQ(mask_h[off + static_cast<std::size_t>(b)], uint8_t{0xAA});
        }
    }
    SEPPIA_TEST_EQ(mask_h[0], uint8_t{0});
    SEPPIA_TEST_EQ(mask_h[static_cast<std::size_t>(7 * k_mask_stride)], uint8_t{1});
}

void test_deepseek_runtime_paged_batch_park_rollback_and_i9_r02(GpuContext& ctx) {
    nn::StepKey k0{};
    nn::StepKey k1 = k0;
    k1.flags |= 4u;
    nn::StepKey k2 = k1;
    k2.flags |= 8u;
    nn::StepKey k3 = k1;
    k3.bucket_slots = 4;
    SEPPIA_TEST_CHECK(!(k0 == k1));
    SEPPIA_TEST_CHECK(!(k1 == k2));
    SEPPIA_TEST_CHECK(!(k1 == k3));
    SEPPIA_TEST_CHECK(!(k2 == k3));

    seppia::test::TempDir tmp("seppia_l0_deepseek_paged_mla");
    build_synthetic_deepseek_dir(tmp.path());
    const auto detected = models::detect_model(tmp.path());
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::deepseek);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = tmp.path();
    rcfg.model = detected.config;
    rcfg.facts = ctx.facts;
    rcfg.profile = mem::pick(ctx.facts, mem::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::fp8;
    rcfg.max_ctx_tokens = 512;
    rcfg.cap_ctx_tokens = 512;
    rcfg.use_cuda_graphs = true;

    models::deepseek::Model rt(rcfg, weights::edit::Plan{});
    const nn::BatchSpec bs0 = rt.batch_spec();
    SEPPIA_TEST_EQ(bs0.branch_mode, nn::BranchMode::checkpointed);
    SEPPIA_TEST_EQ(bs0.page_tokens, 16);
    SEPPIA_TEST_CHECK(bs0.max_slots >= 4);

    mem::PoolConfig pool{};
    pool.max_slots = 4;
    pool.checkpoint_slots = 2;
    pool.kv.reserved_pages = 32;
    pool.kv.initial_mapped_pages = 8;
    rt.init_batch_pool(pool);

    const models::KvMemoryStats kv_init = rt.kv_memory_stats();
    if (cuda::vmm_supported()) {
        const std::array<int, 1> warm_slots = {4};
        rt.warm_graphs(warm_slots, {});
        const std::array<int32_t, 2> warm_pages_s0 = {6, 2};
        const std::array<int32_t, 2> warm_pages_s1 = {7, 3};
        std::vector<int32_t> wp0(20, 11);
        std::vector<int32_t> wp1(20, 17);
        (void)rt.prefill(models::PrefillRequest{
            .tokens = wp0, .start_pos = 0, .slot_id = 0, .page_ids = warm_pages_s0,
            .total_seq_tokens = static_cast<int>(wp0.size()), .wants_logits = true});
        (void)rt.prefill(models::PrefillRequest{
            .tokens = wp1, .start_pos = 0, .slot_id = 1, .page_ids = warm_pages_s1,
            .total_seq_tokens = static_cast<int>(wp1.size()), .wants_logits = true});
        const std::array<nn::SlotInput, 2> w_in{{
            {.slot_id = 0, .token_id = 42, .seq_tokens = 20, .draft_tokens = 0, .offset_rows = 0},
            {.slot_id = 1, .token_id = 99, .seq_tokens = 20, .draft_tokens = 0, .offset_rows = 1},
        }};
        std::array<nn::SlotSampling, 2> w_samp{};
        w_samp[0].params.temperature = 0.0f;
        w_samp[1].params.temperature = 0.0f;
        auto run_and_check_replay = [&](int seq_pos) {
            std::array<nn::SlotInput, 2> cur_in = w_in;
            cur_in[0].seq_tokens = seq_pos;
            cur_in[1].seq_tokens = seq_pos;
            perf::state().decode_graph().reset();
            const nn::BatchOut br = rt.step_batch(nn::BatchRequest{
                .bucket_slots = 4, .verify_bucket_rows = 0, .active_slots = 2, .total_rows = 2,
                .slots = cur_in, .sampling = w_samp, .allow_graph = true});
            SEPPIA_TEST_EQ(br.sampled_tokens.size(), std::size_t{2});
            SEPPIA_TEST_EQ(perf::state().decode_graph().captures.load(), 0);
            SEPPIA_TEST_CHECK(perf::state().decode_graph().replays.load() > 0);
            SEPPIA_TEST_CHECK(!perf::state().decode_graph().off.load());
        };
        run_and_check_replay(20);
        SEPPIA_TEST_EQ(rt.grow_kv_pages(24), 24);
        const models::KvMemoryStats kv_grown = rt.kv_memory_stats();
        SEPPIA_TEST_CHECK(kv_grown.committed_bytes >= kv_init.committed_bytes);
        run_and_check_replay(21);
        SEPPIA_TEST_EQ(rt.shrink_kv_pages(16, true), 16);
        const models::KvMemoryStats kv_shrunk = rt.kv_memory_stats();
        SEPPIA_TEST_CHECK(kv_shrunk.committed_bytes <= kv_grown.committed_bytes);
        run_and_check_replay(22);
        rt.reset_slot(0);
        rt.reset_slot(1);
    } else {
        SEPPIA_TEST_EQ(rt.grow_kv_pages(24), 24);
        const models::KvMemoryStats kv_grown = rt.kv_memory_stats();
        SEPPIA_TEST_CHECK(kv_grown.committed_bytes >= kv_init.committed_bytes);
        SEPPIA_TEST_EQ(rt.shrink_kv_pages(16, true), 16);
        const models::KvMemoryStats kv_shrunk = rt.kv_memory_stats();
        SEPPIA_TEST_CHECK(kv_shrunk.committed_bytes <= kv_grown.committed_bytes);
    }

    std::vector<int32_t> p0(20);
    std::vector<int32_t> p1(25);
    for (std::size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<int32_t>((i * 7 + 5) % 512);
    for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<int32_t>((i * 13 + 11) % 512);

    const std::array<int32_t, 2> pages_s0 = {6, 2};
    const std::array<int32_t, 2> pages_s1 = {9, 4};

    (void)rt.prefill(models::PrefillRequest{
        .tokens = p0,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = pages_s0,
        .total_seq_tokens = static_cast<int>(p0.size()),
        .wants_logits = true,
    });
    const std::array<int32_t, 1> tok42{42};
    const float* solo_logits_dev = rt.step_logits(tok42, static_cast<int>(p0.size()));
    std::vector<float> solo_logits(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
    rt.download_logits(solo_logits_dev, solo_logits);

    rt.reset_slot(0);
    rt.reset_slot(1);
    (void)rt.prefill(models::PrefillRequest{
        .tokens = p0,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = pages_s0,
        .total_seq_tokens = static_cast<int>(p0.size()),
        .wants_logits = true,
    });
    (void)rt.prefill(models::PrefillRequest{
        .tokens = p1,
        .start_pos = 0,
        .slot_id = 1,
        .page_ids = pages_s1,
        .total_seq_tokens = static_cast<int>(p1.size()),
        .wants_logits = true,
    });

    const std::array<nn::SlotInput, 2> b_in{{
        {.slot_id = 0, .token_id = 42, .seq_tokens = static_cast<int>(p0.size()), .draft_tokens = 0, .offset_rows = 0},
        {.slot_id = 1, .token_id = 99, .seq_tokens = static_cast<int>(p1.size()), .draft_tokens = 0, .offset_rows = 1},
    }};
    std::array<nn::SlotSampling, 2> b_samp{};
    b_samp[0].params.temperature = 0.0f;
    b_samp[1].params.temperature = 0.0f;
    const nn::BatchOut bres = rt.step_batch(nn::BatchRequest{
        .bucket_slots = 4,
        .verify_bucket_rows = 0,
        .active_slots = 2,
        .total_rows = 2,
        .slots = b_in,
        .sampling = b_samp,
        .allow_graph = true,
    });
    SEPPIA_TEST_EQ(bres.sampled_tokens.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(bres.logits_dev != nullptr);

    std::vector<float> batch_s0_logits(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
    rt.download_logits(bres.logits_dev, batch_s0_logits);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < solo_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(solo_logits[i] - batch_s0_logits[i]));
    }
    SEPPIA_TEST_CHECK(max_diff <= 2e-2f);

    models::StateBundle bundle{};
    const nn::SlotRef s0_ref{.id = 0, .kind = nn::SlotKind::active};
    SEPPIA_TEST_CHECK(rt.describe_state_bundle(pages_s0, s0_ref, bundle));
    SEPPIA_TEST_CHECK(bundle.vram_segments.total_bytes > 0u);
    const std::vector<int32_t>& meta = bundle.slot_metadata;
    SEPPIA_TEST_CHECK(!meta.empty());

    std::vector<std::byte> parked(bundle.vram_segments.total_bytes);
    std::size_t cursor = 0;
    for (const auto& seg : bundle.vram_segments.segments) {
        CUDA_CHECK(cudaMemcpyAsync(parked.data() + cursor, seg.ptr, seg.bytes,
                                   cudaMemcpyDeviceToHost, rt.stream()));
        cursor += seg.bytes;
    }
    cuda::sync_download(rt.stream());

    const std::array<int32_t, 1> tok13{13};
    const float* next_ref_dev = rt.step_logits(tok13, static_cast<int>(p0.size()) + 1);
    std::vector<float> next_ref(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
    rt.download_logits(next_ref_dev, next_ref);

    rt.reset_slot(0);
    rt.set_slot_pages(0, pages_s0);
    cursor = 0;
    for (const auto& seg : bundle.vram_segments.segments) {
        CUDA_CHECK(cudaMemcpyAsync(seg.ptr, parked.data() + cursor, seg.bytes,
                                   cudaMemcpyHostToDevice, rt.stream()));
        cursor += seg.bytes;
    }
    SEPPIA_TEST_CHECK(rt.restore_slot_state(s0_ref, meta));
    const float* next_restored_dev = rt.step_logits(tok13, static_cast<int>(p0.size()) + 1);
    std::vector<float> next_restored(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
    rt.download_logits(next_restored_dev, next_restored);
    for (std::size_t i = 0; i < next_ref.size(); ++i) {
        SEPPIA_TEST_CHECK(std::fabs(next_ref[i] - next_restored[i]) <= 1e-4f);
    }

    rt.reset_slot(0);
    const models::PrefillOut pre_spec = rt.prefill(models::PrefillRequest{
        .tokens = p0,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = pages_s0,
        .total_seq_tokens = static_cast<int>(p0.size()),
        .wants_logits = true,
    });
    FixedStubDrafter drafter({7, 11}, rt.stream());
    struct TestSink final : spec::RoundSink {
        int before_calls = 0;
        int calls = 0;
        bool keep_going = true;
        bool before_round(int, int) override {
            ++before_calls;
            return true;
        }
        bool after_round(int, std::span<const int32_t>, int) override {
            ++calls;
            return keep_going;
        }
    };
    TestSink hook{};
    Sampling greedy{};
    greedy.temperature = 0.0f;
    const spec::Stats st = rt.run_spec_decode(
        models::SpecRequest{
            .first_logits_dev = pre_spec.last_logits_dev,
            .start_pos = static_cast<int>(p0.size()),
            .max_new_tokens = 6,
            .sampling = greedy,
            .drafter = &drafter,
            .prompt_ids = p0,
            .sink = &hook,
        },
        {});
    SEPPIA_TEST_CHECK(st.rounds >= 2);
    SEPPIA_TEST_EQ(hook.calls, hook.before_calls - 1);
    SEPPIA_TEST_CHECK(hook.calls >= st.rounds - 1);
    SEPPIA_TEST_CHECK(hook.calls < st.generated_tokens);

    rt.reset_slot(0);
    const models::PrefillOut pre_cancel = rt.prefill(models::PrefillRequest{
        .tokens = p0,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = pages_s0,
        .total_seq_tokens = static_cast<int>(p0.size()),
        .wants_logits = true,
    });
    TestSink cancel_hook{};
    cancel_hook.keep_going = false;
    const spec::Stats st_cancel = rt.run_spec_decode(
        models::SpecRequest{
            .first_logits_dev = pre_cancel.last_logits_dev,
            .start_pos = static_cast<int>(p0.size()),
            .max_new_tokens = 8,
            .sampling = greedy,
            .drafter = &drafter,
            .prompt_ids = p0,
            .sink = &cancel_hook,
        },
        {});
    SEPPIA_TEST_EQ(cancel_hook.calls, 1);
    SEPPIA_TEST_EQ(st_cancel.finish, FinishReason::cancelled);
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_mla_paged", [] {
        GpuContext ctx;
        const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
        {
            VramScope vram_guard;
            test_paged_vs_linear_bit_identity(ctx);
            test_coherent_res_table_mutation(ctx);
            test_kv_resident_heterogeneous_decode_and_prefill_parity(ctx);
            test_padded_c8_bucket_and_l20_mask_isolation(ctx);
            test_deepseek_runtime_paged_batch_park_rollback_and_i9_r02(ctx);
            ctx.sync();
        }
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
        cuda::memory_ledger().verify();
    });
}
