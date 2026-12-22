#include "gguf_writer.h"
#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/os.h"
#include "models/qwen4/internal.h"
#include "seppia/gpu.h"
#include "seppia/weights.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;

namespace {

ModelConfig make_qwen4_q8_config() {
    ModelConfig m = ModelConfig::qwen4_35b_a3b();
    m.num_layers = 2;
    m.full_attn_interval = 2;
    m.vocab_size = 2048;
    m.ple_layer_idx = 0;
    m.ple_vocab_base = 512;
    m.ple_eos_token_id = 2047;
    m.ple_image_token_id = 2046;
    m.num_nextn_predict_layers = 0;
    m.has_mtp = false;
    return m;
}

void write_qwen4_q8_metadata(test::GgufWriter& w, const ModelConfig& m, int& ple_head_dim_out,
                             uint64_t& ple_total_rows_out) {
    const std::array<uint64_t, 1> ple_layers = {static_cast<uint64_t>(m.ple_layer_idx)};
    const int ple_heads = (m.ple_ngram_size - 1) * m.ple_heads_per_ngram;
    ple_head_dim_out = m.ple_embed_dim / ple_heads;
    std::vector<uint64_t> ple_offsets(static_cast<std::size_t>(ple_heads));
    const std::vector<uint64_t> ple_vocab_sizes(static_cast<std::size_t>(ple_heads), 521u);
    uint64_t total_rows = 0;
    for (int h = 0; h < ple_heads; ++h) {
        ple_offsets[static_cast<std::size_t>(h)] = total_rows;
        total_rows += ple_vocab_sizes[static_cast<std::size_t>(h)];
    }
    ple_total_rows_out = ((total_rows + 511u) / 512u) * 512u;
    const std::array<uint64_t, 3> ple_multipliers = {1315423911ULL, 2654435761ULL, 97531ULL};

    w.header(0, 36);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", static_cast<uint32_t>(m.hidden));
    w.kv_u32("qwen4exp.block_count", static_cast<uint32_t>(m.num_layers));
    w.kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(m.q_heads));
    w.kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(m.kv_heads));
    w.kv_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(m.head_dim));
    w.kv_u32("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(m.inter_size));
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length",
             static_cast<uint32_t>(m.shared_inter_size));
    w.kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(m.experts));
    w.kv_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(m.top_k));
    w.kv_u32("qwen4exp.vocab_size", static_cast<uint32_t>(m.vocab_size));
    w.kv_u32("qwen4exp.rope.dimension_count", static_cast<uint32_t>(m.rotary_dim));
    w.kv_f32("qwen4exp.rope.freq_base", m.rope_theta);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", m.rms_norm_eps);
    w.kv_u32("qwen4exp.full_attention_interval", static_cast<uint32_t>(m.full_attn_interval));
    w.kv_u32("qwen4exp.hyper_connection.count", static_cast<uint32_t>(m.hc_count));
    w.kv_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(m.hc_lowrank));
    w.kv_u32("qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(m.gdn_conv_k));
    w.kv_u32("qwen4exp.ssm.state_size", static_cast<uint32_t>(m.gdn_head_dim));
    w.kv_u32("qwen4exp.ssm.group_count", static_cast<uint32_t>(m.gdn_k_heads));
    w.kv_u32("qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(m.gdn_v_heads));
    w.kv_u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(m.gdn_v_heads * m.gdn_head_dim));
    w.kv_u32("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(m.indexer_q_heads));
    w.kv_u32("qwen4exp.attention.indexer.head_count_kv",
             static_cast<uint32_t>(m.indexer_kv_heads));
    w.kv_u32("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(m.indexer_head_dim));
    w.kv_u32("qwen4exp.context_length", 1048576u);
    w.kv_u64_array("qwen4exp.ple.layers", ple_layers);
    w.kv_u32("qwen4exp.ple.ngram_size", static_cast<uint32_t>(m.ple_ngram_size));
    w.kv_u32("qwen4exp.ple.heads_per_ngram", static_cast<uint32_t>(m.ple_heads_per_ngram));
    w.kv_u32("qwen4exp.ple.conv_kernel", static_cast<uint32_t>(m.ple_conv_k));
    w.kv_u32("qwen4exp.ple.eos_token_id", static_cast<uint32_t>(m.ple_eos_token_id));
    w.kv_u32("qwen4exp.ple.image_token_id", static_cast<uint32_t>(m.ple_image_token_id));
    w.kv_u32("qwen4exp.embedding_length_per_layer_input", static_cast<uint32_t>(ple_head_dim_out));
    w.kv_u64_array("qwen4exp.ple.layer_multipliers", ple_multipliers);
    w.kv_u64_array("qwen4exp.ple.head_offsets", ple_offsets);
    w.kv_u64_array("qwen4exp.ple.head_vocab_sizes", ple_vocab_sizes);
}

void write_qwen4_q8_gguf(const std::filesystem::path& path, const ModelConfig& m) {
    test::GgufWriter w;
    int ple_head_dim = 0;
    uint64_t ple_total_rows = 0;
    write_qwen4_q8_metadata(w, m, ple_head_dim, ple_total_rows);

    uint64_t seed = 0x5150000123456789ULL;
    const uint64_t h = static_cast<uint64_t>(m.hidden);
    const uint64_t hc = static_cast<uint64_t>(m.hc_count);
    const uint64_t hd = hc * h;
    const uint64_t lr = static_cast<uint64_t>(m.hc_lowrank);
    const uint64_t vocab = static_cast<uint64_t>(m.vocab_size);
    const uint64_t q_heads = static_cast<uint64_t>(m.q_heads);
    const uint64_t kv_heads = static_cast<uint64_t>(m.kv_heads);
    const uint64_t head_dim = static_cast<uint64_t>(m.head_dim);
    const uint64_t experts = static_cast<uint64_t>(m.experts);
    const uint64_t inter = static_cast<uint64_t>(m.inter_size);
    const uint64_t shared_inter = static_cast<uint64_t>(m.shared_inter_size);
    const uint64_t gdn_k_dim = static_cast<uint64_t>(m.gdn_k_heads * m.gdn_head_dim);
    const uint64_t gdn_v_dim = static_cast<uint64_t>(m.gdn_v_heads * m.gdn_head_dim);
    const uint64_t gdn_qkv_dim = 2 * gdn_k_dim + gdn_v_dim;

    auto add_hc = [&](const std::string& prefix, bool with_inject) {
        w.add_det_f32_tensor(prefix + "_norm.weight", {hd}, seed, 0.1f, 1.0f);
        w.add_det_q8_0_tensor(prefix + "_up.weight", {lr, hd}, seed, 0.04f);
        w.add_det_q8_0_tensor(prefix + "_down.weight", {hd, lr}, seed, 0.04f);
        if (with_inject) {
            w.add_det_bf16_tensor(prefix + "_inject.weight", {hd, hc}, seed, 0.04f);
        }
    };

    w.add_det_bf16_tensor("token_embd.weight", {h, vocab}, seed, 0.15f);
    w.add_det_q8_0_tensor("output.weight", {h, vocab}, seed, 0.15f);
    add_hc("output_hc", false);
    w.add_det_q8_0_tensor("per_layer_token_embd.weight",
                          {static_cast<uint64_t>(ple_head_dim), ple_total_rows}, seed, 0.05f);

    for (int layer = 0; layer < m.num_layers; ++layer) {
        const std::string layer_prefix = "blk." + std::to_string(layer) + ".";
        add_hc(layer_prefix + "hc_attn", true);
        add_hc(layer_prefix + "hc_ffn", true);
        if (q4::is_full_attn(layer, m.full_attn_interval)) {
            const uint64_t total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
            w.add_det_q8_0_tensor(layer_prefix + "attn_qkv.weight", {h, total_qkv}, seed, 0.04f);
            w.add_det_q8_0_tensor(layer_prefix + "attn_output.weight", {q_heads * head_dim, h},
                                  seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "attn_q_norm.weight", {head_dim}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "attn_k_norm.weight", {head_dim}, seed, 0.1f, 1.0f);
            w.add_det_bf16_tensor(
                layer_prefix + "indexer.q_proj.weight",
                {h, static_cast<uint64_t>(m.indexer_q_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_bf16_tensor(
                layer_prefix + "indexer.k_proj.weight",
                {h, static_cast<uint64_t>(m.indexer_kv_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "indexer.q_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "indexer.k_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
        } else {
            w.add_det_q8_0_tensor(layer_prefix + "attn_qkv_gate.weight",
                                  {h, gdn_qkv_dim + gdn_v_dim}, seed, 0.04f);
            w.add_det_bf16_tensor(layer_prefix + "ssm_beta_alpha.weight",
                                  {h, static_cast<uint64_t>(2 * m.gdn_v_heads)}, seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "ssm_conv1d.weight",
                                 {static_cast<uint64_t>(m.gdn_conv_k), gdn_qkv_dim}, seed, 0.1f);
            w.add_det_f32_tensor(layer_prefix + "ssm_a", {static_cast<uint64_t>(m.gdn_v_heads)},
                                 seed, 0.1f, -0.5f);
            w.add_det_f32_tensor(layer_prefix + "ssm_dt.bias",
                                 {static_cast<uint64_t>(m.gdn_v_heads)}, seed, 0.1f);
            w.add_det_f32_tensor(layer_prefix + "ssm_norm.weight",
                                 {static_cast<uint64_t>(m.gdn_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_q8_0_tensor(layer_prefix + "ssm_out.weight", {gdn_v_dim, h}, seed, 0.04f);
        }
        if (layer == m.ple_layer_idx) {
            w.add_det_bf16_tensor(layer_prefix + "ple_key.weight",
                                  {static_cast<uint64_t>(m.ple_embed_dim), hd}, seed, 0.04f);
            w.add_det_bf16_tensor(layer_prefix + "ple_value.weight",
                                  {static_cast<uint64_t>(m.ple_embed_dim), h}, seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "ple_norm_key.weight", {hd}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "ple_norm_query.weight", {hd}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "ple_norm_conv.weight", {hd}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "ple_conv1d.weight",
                                 {static_cast<uint64_t>(m.ple_conv_k), hd}, seed, 0.1f);
        }
        w.add_det_bf16_tensor(layer_prefix + "ffn_gate_inp.weight", {h, experts}, seed, 0.08f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_gate_exps.weight", {h, inter, experts}, seed,
                              0.03f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_up_exps.weight", {h, inter, experts}, seed,
                              0.03f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_down_exps.weight", {inter, h, experts}, seed,
                              0.03f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_gate_shexp.weight", {h, shared_inter}, seed,
                              0.04f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_up_shexp.weight", {h, shared_inter}, seed, 0.04f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_down_shexp.weight", {shared_inter, h}, seed,
                              0.04f);
        w.add_det_bf16_tensor(layer_prefix + "ffn_gate_inp_shexp.weight", {h, 1}, seed, 0.04f);
    }

    w.emit_tensors();
    w.write_to(path);
}

models::RuntimeConfig make_runtime_config(const std::filesystem::path& gguf_path,
                                          const GpuContext& ctx, const ModelConfig& m,
                                          bool simulate_a40_l2) {
    models::RuntimeConfig cfg{};
    cfg.model_path = gguf_path;
    cfg.model = m;
    cfg.facts = ctx.facts;
    if (simulate_a40_l2) {
        cfg.facts.cc_major = 8;
        cfg.facts.cc_minor = 6;
        cfg.facts.has_fp8 = false;
        cfg.facts.l2_bytes = std::size_t{6} << 20;
        cfg.facts.sms = 84;
    }
    gpu::Overrides overrides{};
    overrides.dense = weights::DenseFormat::q8_0;
    overrides.kv = kv::Format::seal2;
    overrides.is_embed_host = true;
    cfg.profile = gpu::pick(cfg.facts, gpu::Preset::auto_pick, overrides, m);
    const auto layer_count = static_cast<std::size_t>(m.num_layers);
    cfg.policy.wproj.assign(layer_count, weights::DenseFormat::q8_0);
    cfg.policy.wo.assign(layer_count, weights::DenseFormat::q8_0);
    cfg.policy.w13_expert.assign(layer_count, weights::ExpertFormat::q8_0);
    cfg.policy.w2_expert.assign(layer_count, weights::ExpertFormat::q8_0);
    cfg.policy.head = weights::DenseFormat::q8_0;
    cfg.policy.embed = weights::DenseFormat::bf16;
    cfg.policy.is_embed_host = true;
    cfg.max_ctx_tokens = 1048576;
    cfg.cap_ctx_tokens = 1048576;
    cfg.use_cuda_graphs = true;
    cfg.use_pruned_unembed = true;
    cfg.enable_spec = true;
    return cfg;
}

void run_q8_batch_test(const GpuContext& ctx, const std::filesystem::path& gguf_path,
                       const ModelConfig& m, bool simulate_a40_l2) {
    q4::Qwen4Runtime rt(make_runtime_config(gguf_path, ctx, m, simulate_a40_l2), edit::Plan{});
    rt.init_batch_pool(models::PoolConfig{
        .max_slots = 2,
        .reserved_kv_pages = 65536,
        .initial_kv_pages = 128,
        .checkpoint_slots = 2,
        .max_spec_verify_rows = 48,
    });
    const std::array<int, 2> slot_buckets = {1, 2};
    const std::array<int, 7> verify_buckets = {4, 8, 16, 20, 24, 32, 48};
    rt.warm_batch_graphs(slot_buckets, verify_buckets, std::size_t{256} << 20);
    cuda::sync_setup(rt.stream());

    const std::array<std::array<int32_t, 8>, 2> slot_pages{{
        {0, 1, 2, 3, 4, 5, 6, 7},
        {8, 9, 10, 11, 12, 13, 14, 15},
    }};
    std::array<int, 2> seq_tokens{0, 0};

    auto prefill_slot = [&](int slot_id, std::span<const int32_t> tokens) {
        models::PrefillRequest req{};
        req.tokens = tokens;
        req.start_pos = seq_tokens[static_cast<std::size_t>(slot_id)];
        req.slot_id = slot_id;
        req.page_ids = slot_pages[static_cast<std::size_t>(slot_id)];
        req.total_seq_tokens = req.start_pos + static_cast<int>(tokens.size());
        req.wants_logits = true;
        const auto res = rt.prefill(req, nullptr);
        SEPPIA_TEST_EQ(res.processed_tokens, static_cast<int>(tokens.size()));
        seq_tokens[static_cast<std::size_t>(slot_id)] = req.total_seq_tokens;
    };

    const std::array<int32_t, 12> prompt0 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    const std::array<int32_t, 8> prompt1 = {11, 21, 31, 41, 51, 61, 71, 81};
    prefill_slot(0, prompt0);
    prefill_slot(1, prompt1);
    cuda::sync_setup(rt.stream());

    for (int short_tokens : {5, 11}) {
        std::vector<int32_t> ext(static_cast<std::size_t>(short_tokens));
        for (int i = 0; i < short_tokens; ++i) ext[static_cast<std::size_t>(i)] = 200 + i;
        prefill_slot(0, ext);
        cuda::sync_setup(rt.stream());
    }

    struct BatchCase {
        int active_slots;
        std::array<int, 2> draft_counts;
        int verify_bucket_rows;
        bool is_stochastic;
        bool want_logprobs;
    };
    const std::array<BatchCase, 12> cases = {{
        {1, {0, 0}, 0, false, false},
        {1, {2, 0}, 4, false, false},
        {1, {5, 0}, 8, false, false},
        {1, {7, 0}, 8, true, false},
        {1, {11, 0}, 16, false, false},
        {1, {15, 0}, 16, true, false},
        {1, {19, 0}, 20, false, false},
        {1, {23, 0}, 24, false, false},
        {1, {31, 0}, 32, false, false},
        {1, {47, 0}, 48, false, false},
        {2, {2, 1}, 8, false, false},
        {2, {7, 7}, 16, false, true},
    }};

    for (std::size_t case_idx = 0; case_idx < cases.size(); ++case_idx) {
        const BatchCase& tc = cases[case_idx];
        std::vector<kernels::SlotInput> slots;
        std::vector<models::SlotSampling> sampling;
        std::vector<int32_t> draft_tokens;
        int row_offset = 0;

        for (int s = 0; s < tc.active_slots; ++s) {
            const int draft_count = tc.draft_counts[static_cast<std::size_t>(s)];
            slots.push_back(kernels::SlotInput{
                .slot_id = s,
                .token_id = (s == 0 ? 300 : 500) + static_cast<int>(case_idx),
                .seq_tokens = seq_tokens[static_cast<std::size_t>(s)],
                .draft_tokens = draft_count,
                .offset_rows = row_offset,
            });
            row_offset += 1 + draft_count;
            for (int d = 0; d < draft_count; ++d) {
                draft_tokens.push_back((s == 0 ? 400 : 600) + d);
            }
            models::SlotSampling slot_sampling{};
            slot_sampling.params.temperature = tc.is_stochastic ? 0.8f : 0.0f;
            slot_sampling.params.top_k = tc.is_stochastic ? 16 : 0;
            slot_sampling.params.top_p = tc.is_stochastic ? 0.9f : 1.0f;
            slot_sampling.logprobs_top_k = tc.want_logprobs ? 1 : -1;
            slot_sampling.want_logprobs = tc.want_logprobs;
            slot_sampling.rng_seed =
                (s == 0 ? 0x1234ULL : 0x5678ULL) + static_cast<uint64_t>(case_idx);
            slot_sampling.rng_counter = 1;
            sampling.push_back(slot_sampling);
        }

        models::BatchRequest req{};
        req.bucket_slots = tc.active_slots;
        req.verify_bucket_rows = tc.verify_bucket_rows;
        req.active_slots = tc.active_slots;
        req.total_rows = row_offset;
        req.slots = slots;
        req.sampling = sampling;
        req.draft_token_ids = draft_tokens;
        req.allow_graph = true;

        const models::BatchResult res = rt.step_batch(req);
        SEPPIA_TEST_EQ(static_cast<int>(res.slot_accepted_tokens.size()), tc.active_slots);
        if (tc.want_logprobs) {
            SEPPIA_TEST_CHECK(!res.logprobs.empty());
        }
        for (int s = 0; s < tc.active_slots; ++s) {
            const auto slot_idx = static_cast<std::size_t>(s);
            const int accepted = res.slot_accepted_tokens[slot_idx];
            SEPPIA_TEST_CHECK(accepted >= 1 && accepted <= 1 + tc.draft_counts[slot_idx]);
            if (!res.slot_errors.empty()) {
                SEPPIA_TEST_CHECK(res.slot_errors[slot_idx] == models::SlotError::none);
            }
            for (int a = 0; a < accepted; ++a) {
                const int32_t tok =
                    res.sampled_tokens[static_cast<std::size_t>(slots[slot_idx].offset_rows + a)];
                SEPPIA_TEST_CHECK(tok >= 0 && tok < m.vocab_size);
            }
            seq_tokens[slot_idx] += accepted;
        }
    }

    rt.reset_slot(1);
    rt.reset_slot(0);
    cuda::sync_download(rt.stream());
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const bool fast = (argc > 1 && std::strcmp(argv[1], "--fast") == 0);
    return seppia::test::run("qwen4_q8_batch", [&] {
        GpuContext ctx;
        const ModelConfig m = make_qwen4_q8_config();
        const test::TempDir tmp("seppia_qwen4_q8_batch",
                                std::filesystem::path(os::env_var("NVME_TMP")));
        const std::filesystem::path gguf_path = tmp.child("model.gguf");
        write_qwen4_q8_gguf(gguf_path, m);
        run_q8_batch_test(ctx, gguf_path, m, false);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!fast) {
            VramScope vram;
            run_q8_batch_test(ctx, gguf_path, m, true);
            vram.check_clean("qwen4_q8_batch");
        }
        std::printf("PASS qwen4_q8_batch (fast=%d%s)\n", int(fast),
                    fast ? "" : ", VramScope clean");
    });
}
