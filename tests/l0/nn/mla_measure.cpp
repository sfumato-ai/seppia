#include "core/math.h"
#include "kernels/attn/mla.h"
#include "models/common/kv_resident.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/internal.h"
#include "nn/ctx.h"
#include "nn/mla.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace {

using namespace seppia;

weights::Dense make_bf16_dense(const void* data, int rows, int cols) noexcept {
    weights::Dense w{};
    w.data = data;
    w.rows = rows;
    w.cols = cols;
    w.format = weights::QuantFormat::bf16;
    w.layout = weights::DenseLayout::row_major;
    return w;
}

nn::DualLatentAttention make_test_mla(const void* dummy_ptr, const gpu::Facts& facts,
                                      const gpu::Paths& paths,
                                      std::size_t blas_workspace_bytes) noexcept {
    nn::DualLatentAttention attn{};
    attn.hidden = 256;
    attn.q_heads = 8;
    attn.head_dim = 128;
    attn.rope_dim = 64;
    attn.q_lora_rank = 64;
    attn.o_lora_rank = 64;
    attn.o_groups = 4;
    attn.window_size = 128;
    attn.indexer_heads = 4;
    attn.indexer_head_dim = 64;
    attn.indexer_topk = 32;
    attn.candidate_block_size = 16;
    attn.candidate_topk_blocks = 4;
    attn.rms_eps = 1e-6f;
    attn.is_kv_source = true;
    attn.is_index_source = true;
    attn.facts = &facts;
    attn.paths = &paths;
    attn.blas_workspace_bytes = blas_workspace_bytes;

    attn.wq_a = make_bf16_dense(dummy_ptr, attn.q_lora_rank, attn.hidden);
    attn.wq_b = make_bf16_dense(dummy_ptr, attn.q_heads * attn.head_dim, attn.q_lora_rank);
    attn.wkv_a = make_bf16_dense(dummy_ptr, attn.head_dim, attn.hidden);
    attn.wo_a = make_bf16_dense(dummy_ptr, attn.o_groups * attn.o_lora_rank,
                                (attn.q_heads * attn.head_dim) / attn.o_groups);
    attn.wo_b = make_bf16_dense(dummy_ptr, attn.hidden, attn.o_groups * attn.o_lora_rank);
    attn.indexer_wq =
        make_bf16_dense(dummy_ptr, attn.indexer_heads * attn.indexer_head_dim, attn.q_lora_rank);
    attn.indexer_wk = make_bf16_dense(dummy_ptr, attn.indexer_head_dim, attn.head_dim);
    attn.indexer_w_proj = make_bf16_dense(dummy_ptr, attn.indexer_heads, attn.hidden);
    return attn;
}

std::size_t measure_mla(const nn::DualLatentAttention& attn, int tokens,
                        std::size_t stage_bytes, const std::int32_t* batch_slot_ids = nullptr) {
    nn::Ctx mc = nn::Ctx::measure();
    nn::DualLatentCacheView cache{};
    cache.compress_ratio = 2;
    cache.compress_len = 256;
    cache.max_compress_len = 256;
    cache.ring_slots = 136;
    cache.batch_slot_ids = batch_slot_ids;
    cache.kv_resident_prefill_stage_bytes = stage_bytes;
    const nn::Tensor<const Bf16> x{nullptr, tokens, attn.hidden};
    const nn::Tensor<Bf16> out{nullptr, tokens, attn.hidden};
    attn.forward(mc, x, cache, out);
    return mc.total_bytes();
}

void test_mla_resident_prefill_measure_cases() {
    alignas(16) const std::byte dummy[64]{};
    const std::int32_t slot_ids[4]{0, 1, 2, 3};
    gpu::Facts facts{};
    facts.cc_major = 8;
    facts.cc_minor = 6;
    facts.sms = 82;
    const gpu::Paths paths{};

    constexpr std::size_t k_stage_bytes = std::size_t{64} << 20;
    const std::size_t stage_aligned = math::align_up(k_stage_bytes, std::size_t{256});

    const nn::DualLatentAttention attn_zero_ws = make_test_mla(dummy, facts, paths, 0);
    const std::size_t split3_aligned = math::align_up(
        kernels::attn::mla::dual_branch_decode_scratch_bytes(3, attn_zero_ws.q_heads),
        std::size_t{256});

    {
        const std::size_t base_16 = measure_mla(attn_zero_ws, 16, 0);
        const std::size_t res_16 = measure_mla(attn_zero_ws, 16, k_stage_bytes);
        SEPPIA_TEST_CHECK(res_16 > k_stage_bytes);
        SEPPIA_TEST_CHECK(res_16 >= base_16 + split3_aligned + stage_aligned -
                                        math::align_up(std::size_t{16} * 512 * 2, std::size_t{256}));
        const std::size_t res_16_small = measure_mla(attn_zero_ws, 16, std::size_t{1} << 20);
        SEPPIA_TEST_EQ(res_16 - res_16_small,
                       stage_aligned - math::align_up(std::size_t{1} << 20, std::size_t{256}));
    }

    {
        constexpr std::size_t k_big_blas_ws = std::size_t{32} << 20;
        const nn::DualLatentAttention attn_big_ws =
            make_test_mla(dummy, facts, paths, k_big_blas_ws);
        for (int m : {32, 128}) {
            const std::size_t base_m = measure_mla(attn_big_ws, m, 0);
            const std::size_t tiny_res_m = measure_mla(attn_big_ws, m, 4096);
            SEPPIA_TEST_EQ(tiny_res_m, base_m);
        }
    }

    {
        const std::size_t base_2 = measure_mla(attn_zero_ws, 2, 0);
        const std::size_t res_2 = measure_mla(attn_zero_ws, 2, k_stage_bytes);
        const std::size_t split2_aligned = math::align_up(
            kernels::attn::mla::dual_branch_decode_scratch_bytes(2, attn_zero_ws.q_heads),
            std::size_t{256});
        SEPPIA_TEST_CHECK(res_2 > base_2);
        SEPPIA_TEST_CHECK(res_2 > split2_aligned + stage_aligned);
        const std::size_t res_2_half = measure_mla(attn_zero_ws, 2, k_stage_bytes / 2);
        SEPPIA_TEST_EQ(res_2 - res_2_half, stage_aligned / 2);
    }

    {
        const std::size_t base_1 = measure_mla(attn_zero_ws, 1, 0);
        const std::size_t res_1 = measure_mla(attn_zero_ws, 1, k_stage_bytes);
        SEPPIA_TEST_EQ(res_1, base_1);
    }

    {
        const std::size_t base_ms = measure_mla(attn_zero_ws, 4, 0, slot_ids);
        const std::size_t res_ms = measure_mla(attn_zero_ws, 4, k_stage_bytes, slot_ids);
        SEPPIA_TEST_EQ(res_ms, base_ms);
    }
}

void test_deepseek_measure_scratch_bytes_kv_resident() {
    alignas(16) const std::byte dummy[64]{};
    gpu::Facts facts{};
    facts.cc_major = 8;
    facts.cc_minor = 6;
    facts.sms = 82;
    const gpu::Paths paths{};

    models::deepseek::LoadedWeights weights{};
    ModelConfig& cfg = weights.cfg;
    cfg = models::deepseek::default_config();
    cfg.hidden = 256;
    cfg.num_layers = 2;
    cfg.num_visits = 2;
    cfg.full_visits = 2;
    cfg.q_heads = 8;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.q_lora_rank = 64;
    cfg.o_lora_rank = 64;
    cfg.o_groups = 4;
    cfg.sliding_window = 128;
    cfg.inter_size = 128;
    cfg.shared_inter_size = 128;
    cfg.experts = 4;
    cfg.top_k = 2;
    cfg.vocab_size = 512;
    cfg.vocab_padded = 512;
    cfg.indexer_q_heads = 4;
    cfg.indexer_head_dim = 64;
    cfg.indexer_budget = 32;
    cfg.candidate_block_size = 16;
    cfg.candidate_topk_blocks = 4;

    weights.schedule.compress_ratios = {2, 2};
    weights.schedule.kv_source_layer_ids = {0};
    weights.schedule.index_source_layer_ids = {0};
    weights.embed = make_bf16_dense(dummy, cfg.vocab_size, cfg.hidden);
    weights.lm_head = make_bf16_dense(dummy, cfg.vocab_size, cfg.hidden);
    weights.layers.resize(2);
    for (int l = 0; l < 2; ++l) {
        auto& lw = weights.layers[static_cast<std::size_t>(l)];
        lw.wq_a = make_bf16_dense(dummy, cfg.q_lora_rank, cfg.hidden);
        lw.wq_b = make_bf16_dense(dummy, cfg.q_heads * cfg.head_dim, cfg.q_lora_rank);
        lw.wkv_a = make_bf16_dense(dummy, cfg.head_dim, cfg.hidden);
        lw.wo_a = make_bf16_dense(dummy, cfg.o_groups * cfg.o_lora_rank,
                                  (cfg.q_heads * cfg.head_dim) / cfg.o_groups);
        lw.wo_b = make_bf16_dense(dummy, cfg.hidden, cfg.o_groups * cfg.o_lora_rank);
        lw.indexer_wq =
            make_bf16_dense(dummy, cfg.indexer_q_heads * cfg.indexer_head_dim, cfg.q_lora_rank);
        lw.indexer_wk = make_bf16_dense(dummy, cfg.indexer_head_dim, cfg.head_dim);
        lw.indexer_w_proj = make_bf16_dense(dummy, cfg.indexer_q_heads, cfg.hidden);
    }

    const int step_rows = 8;
    const int max_ctx = 1024;
    const std::size_t stage_budget = models::KvResident::k_transient_prefill_stage_budget_bytes;

    {
        const std::size_t no_res = models::deepseek::measure_scratch_bytes(
            weights, facts, paths, 4, max_ctx, step_rows, false);
        const std::size_t with_res = models::deepseek::measure_scratch_bytes(
            weights, facts, paths, 4, max_ctx, step_rows, true);
        SEPPIA_TEST_CHECK(with_res > no_res);
        SEPPIA_TEST_CHECK(with_res > stage_budget);
    }

    {
        const std::size_t no_res = models::deepseek::measure_scratch_bytes(
            weights, facts, paths, 32, max_ctx, step_rows, false);
        const std::size_t with_res = models::deepseek::measure_scratch_bytes(
            weights, facts, paths, 32, max_ctx, step_rows, true);
        SEPPIA_TEST_CHECK(with_res > no_res);
        SEPPIA_TEST_CHECK(with_res > stage_budget);
    }
}

}  // namespace

int main() {
    return seppia::test::run("nn_mla_measure", [] {
        test_mla_resident_prefill_measure_cases();
        test_deepseek_measure_scratch_bytes_kv_resident();
    });
}
