#include "gguf_writer.h"
#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/perf.h"
#include "models/qwen4/internal.h"
#include "seppia/gpu.h"
#include "seppia/memory_plan.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;

namespace {

constexpr uint32_t k_ggml_q8_0 = 8u;

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove(path, ec);
    }
};

std::vector<std::byte> make_det_q8_0_bytes(std::size_t elems, uint64_t& seed, float scale) {
    SEPPIA_TEST_CHECK((elems % 32u) == 0u);
    const std::size_t n_blocks = elems / 32u;
    std::vector<std::byte> out(n_blocks * 34u);
    const uint16_t d_f16 = f32_to_f16(scale / 127.0f);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::byte* bp = out.data() + b * 34u;
        std::memcpy(bp, &d_f16, sizeof(d_f16));
        auto* qs = reinterpret_cast<int8_t*>(bp + 2u);
        for (int i = 0; i < 32; ++i) {
            seed = math::splitmix64(seed);
            const int v = static_cast<int>((seed >> 56) & 0x3Fu) - 32;
            qs[i] = static_cast<int8_t>(v);
        }
    }
    return out;
}

void add_det_q8_0_tensor(test::GgufWriter& w, std::string_view name,
                         std::initializer_list<uint64_t> ne, uint64_t& seed, float scale) {
    const std::size_t elems = test::GgufWriter::ne_elems(ne);
    const std::vector<std::byte> bytes = make_det_q8_0_bytes(elems, seed, scale);
    w.add_tensor(name, std::span<const uint64_t>(ne.begin(), ne.size()), k_ggml_q8_0, bytes);
}

ModelConfig make_qwen4_q8_config() {
    ModelConfig m = ModelConfig::qwen4_35b_a3b();
    m.num_layers = 2;
    m.full_attn_interval = 2;
    m.hidden = 2048;
    m.q_heads = 16;
    m.kv_heads = 2;
    m.head_dim = 256;
    m.rotary_dim = 64;
    m.gdn_k_heads = 16;
    m.gdn_v_heads = 32;
    m.gdn_head_dim = 128;
    m.gdn_conv_k = 4;
    m.indexer_q_heads = 4;
    m.indexer_kv_heads = 1;
    m.indexer_head_dim = 128;
    m.experts = 256;
    m.top_k = 8;
    m.inter_size = 512;
    m.shared_inter_size = 512;
    m.vocab_size = 2048;
    m.hc_count = 4;
    m.hc_lowrank = 256;
    m.ple_layer_idx = 0;
    m.ple_embed_dim = 2048;
    m.ple_ngram_size = 3;
    m.ple_heads_per_ngram = 8;
    m.ple_conv_k = 4;
    m.ple_vocab_base = 512;
    m.ple_vocab_divisor = 512;
    m.ple_eos_token_id = 2047;
    m.ple_image_token_id = 2046;
    m.num_nextn_predict_layers = 0;
    m.has_mtp = false;
    return m;
}

void write_qwen4_q8_gguf(const std::filesystem::path& path, const ModelConfig& m) {
    test::GgufWriter w;
    const std::array<uint64_t, 1> ple_layers = {static_cast<uint64_t>(m.ple_layer_idx)};
    const int ple_n_heads = (m.ple_ngram_size - 1) * m.ple_heads_per_ngram;
    const int ple_head_dim = m.ple_embed_dim / ple_n_heads;
    std::vector<uint64_t> ple_offs(static_cast<std::size_t>(ple_n_heads));
    std::vector<uint64_t> ple_vocs(static_cast<std::size_t>(ple_n_heads), 521u);
    uint64_t ple_total_rows = 0;
    for (int h = 0; h < ple_n_heads; ++h) {
        ple_offs[static_cast<std::size_t>(h)] = ple_total_rows;
        ple_total_rows += ple_vocs[static_cast<std::size_t>(h)];
    }
    ple_total_rows = ((ple_total_rows + 511u) / 512u) * 512u;
    const std::array<uint64_t, 3> ple_mults = {1315423911ULL, 2654435761ULL, 97531ULL};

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
    w.kv_u32("qwen4exp.embedding_length_per_layer_input", static_cast<uint32_t>(ple_head_dim));
    w.kv_u64_array("qwen4exp.ple.layer_multipliers", ple_mults);
    w.kv_u64_array("qwen4exp.ple.head_offsets", ple_offs);
    w.kv_u64_array("qwen4exp.ple.head_vocab_sizes", ple_vocs);

    uint64_t seed = 0x5150000123456789ULL;
    const uint64_t H = static_cast<uint64_t>(m.hidden);
    const uint64_t HC = static_cast<uint64_t>(m.hc_count);
    const uint64_t HD = HC * H;
    const uint64_t LR = static_cast<uint64_t>(m.hc_lowrank);
    const uint64_t V = static_cast<uint64_t>(m.vocab_size);
    const uint64_t QH = static_cast<uint64_t>(m.q_heads);
    const uint64_t KVH = static_cast<uint64_t>(m.kv_heads);
    const uint64_t D = static_cast<uint64_t>(m.head_dim);
    const uint64_t E = static_cast<uint64_t>(m.experts);
    const uint64_t MI = static_cast<uint64_t>(m.inter_size);
    const uint64_t SI = static_cast<uint64_t>(m.shared_inter_size);
    const uint64_t GDN_KD = static_cast<uint64_t>(m.gdn_k_heads * m.gdn_head_dim);
    const uint64_t GDN_VD = static_cast<uint64_t>(m.gdn_v_heads * m.gdn_head_dim);
    const uint64_t GDN_QKV = 2 * GDN_KD + GDN_VD;

    auto add_hc = [&](const std::string& pfx, bool with_inject) {
        w.add_det_f32_tensor(pfx + "_norm.weight", {HD}, seed, 0.1f, 1.0f);
        add_det_q8_0_tensor(w, pfx + "_up.weight", {LR, HD}, seed, 0.04f);
        add_det_q8_0_tensor(w, pfx + "_down.weight", {HD, LR}, seed, 0.04f);
        if (with_inject) {
            w.add_det_bf16_tensor(pfx + "_inject.weight", {HD, HC}, seed, 0.04f);
        }
    };

    w.add_det_bf16_tensor("token_embd.weight", {H, V}, seed, 0.15f);
    add_det_q8_0_tensor(w, "output.weight", {H, V}, seed, 0.15f);
    add_hc("output_hc", false);
    add_det_q8_0_tensor(w, "per_layer_token_embd.weight",
                        {static_cast<uint64_t>(ple_head_dim), ple_total_rows}, seed, 0.05f);

    for (int il = 0; il < m.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        add_hc(gp + "hc_attn", true);
        add_hc(gp + "hc_ffn", true);
        if (q4::is_full_attn(il, m.full_attn_interval)) {
            const uint64_t total_qkv = QH * D * 2 + 2 * KVH * D;
            add_det_q8_0_tensor(w, gp + "attn_qkv.weight", {H, total_qkv}, seed, 0.04f);
            add_det_q8_0_tensor(w, gp + "attn_output.weight", {QH * D, H}, seed, 0.04f);
            w.add_det_f32_tensor(gp + "attn_q_norm.weight", {D}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(gp + "attn_k_norm.weight", {D}, seed, 0.1f, 1.0f);
            w.add_det_bf16_tensor(
                gp + "indexer.q_proj.weight",
                {H, static_cast<uint64_t>(m.indexer_q_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_bf16_tensor(
                gp + "indexer.k_proj.weight",
                {H, static_cast<uint64_t>(m.indexer_kv_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_f32_tensor(gp + "indexer.q_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(gp + "indexer.k_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
        } else {
            add_det_q8_0_tensor(w, gp + "attn_qkv_gate.weight", {H, GDN_QKV + GDN_VD}, seed, 0.04f);
            w.add_det_bf16_tensor(gp + "ssm_beta_alpha.weight",
                                  {H, static_cast<uint64_t>(2 * m.gdn_v_heads)}, seed, 0.04f);
            w.add_det_f32_tensor(gp + "ssm_conv1d.weight",
                                 {static_cast<uint64_t>(m.gdn_conv_k), GDN_QKV}, seed, 0.1f);
            w.add_det_f32_tensor(gp + "ssm_a", {static_cast<uint64_t>(m.gdn_v_heads)}, seed, 0.1f,
                                 -0.5f);
            w.add_det_f32_tensor(gp + "ssm_dt.bias", {static_cast<uint64_t>(m.gdn_v_heads)}, seed,
                                 0.1f);
            w.add_det_f32_tensor(gp + "ssm_norm.weight", {static_cast<uint64_t>(m.gdn_head_dim)},
                                 seed, 0.1f, 1.0f);
            add_det_q8_0_tensor(w, gp + "ssm_out.weight", {GDN_VD, H}, seed, 0.04f);
        }
        if (il == m.ple_layer_idx) {
            w.add_det_bf16_tensor(gp + "ple_key.weight",
                                  {static_cast<uint64_t>(m.ple_embed_dim), HD}, seed, 0.04f);
            w.add_det_bf16_tensor(gp + "ple_value.weight",
                                  {static_cast<uint64_t>(m.ple_embed_dim), H}, seed, 0.04f);
            w.add_det_f32_tensor(gp + "ple_norm_key.weight", {HD}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(gp + "ple_norm_query.weight", {HD}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(gp + "ple_norm_conv.weight", {HD}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(gp + "ple_conv1d.weight",
                                 {static_cast<uint64_t>(m.ple_conv_k), HD}, seed, 0.1f);
        }
        w.add_det_bf16_tensor(gp + "ffn_gate_inp.weight", {H, E}, seed, 0.08f);
        add_det_q8_0_tensor(w, gp + "ffn_gate_exps.weight", {H, MI, E}, seed, 0.03f);
        add_det_q8_0_tensor(w, gp + "ffn_up_exps.weight", {H, MI, E}, seed, 0.03f);
        add_det_q8_0_tensor(w, gp + "ffn_down_exps.weight", {MI, H, E}, seed, 0.03f);
        add_det_q8_0_tensor(w, gp + "ffn_gate_shexp.weight", {H, SI}, seed, 0.04f);
        add_det_q8_0_tensor(w, gp + "ffn_up_shexp.weight", {H, SI}, seed, 0.04f);
        add_det_q8_0_tensor(w, gp + "ffn_down_shexp.weight", {SI, H}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_inp_shexp.weight", {H, 1}, seed, 0.04f);
    }

    w.emit_tensors();
    w.write_to(path);
}

models::RuntimeConfig make_cfg(const std::filesystem::path& gguf_path, const GpuContext& ctx,
                               const ModelConfig& m, bool embed_host, bool simulate_a40_l2) {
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
    gpu::Overrides ov{};
    ov.dense = weights::DenseFormat::q8_0;
    ov.kv = kv::Format::seal2;
    ov.is_embed_host = embed_host;
    cfg.profile = gpu::pick(cfg.facts, gpu::Preset::auto_pick, ov, m);
    cfg.policy.wproj.assign(static_cast<std::size_t>(m.num_layers), weights::DenseFormat::q8_0);
    cfg.policy.wo.assign(static_cast<std::size_t>(m.num_layers), weights::DenseFormat::q8_0);
    cfg.policy.w13_expert.assign(static_cast<std::size_t>(m.num_layers),
                                 weights::ExpertFormat::q8_0);
    cfg.policy.w2_expert.assign(static_cast<std::size_t>(m.num_layers),
                                weights::ExpertFormat::q8_0);
    cfg.policy.head = weights::DenseFormat::q8_0;
    cfg.policy.embed = weights::DenseFormat::bf16;
    cfg.policy.is_embed_host = embed_host;
    cfg.max_ctx_tokens = 1048576;
    cfg.cap_ctx_tokens = 1048576;
    cfg.use_cuda_graphs = true;
    cfg.use_pruned_unembed = true;
    cfg.enable_spec = true;
    return cfg;
}

void run_q8_batch_test(const GpuContext& ctx, const std::filesystem::path& gguf_path,
                       const ModelConfig& m, bool simulate_a40_l2) {
    models::RuntimeConfig cfg = make_cfg(gguf_path, ctx, m, true, simulate_a40_l2);
    q4::Qwen4Runtime rt(cfg, edit::Plan{});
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
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));

    const std::array<int32_t, 8> pages0 = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<int32_t, 8> pages1 = {8, 9, 10, 11, 12, 13, 14, 15};

    const std::vector<int32_t> p0 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    const std::vector<int32_t> p1 = {11, 21, 31, 41, 51, 61, 71, 81};
    {
        models::PrefillRequest pr0{};
        pr0.tokens = p0;
        pr0.start_pos = 0;
        pr0.slot_id = 0;
        pr0.page_ids = pages0;
        pr0.total_seq_tokens = static_cast<int>(p0.size());
        pr0.wants_logits = true;
        auto res0 = rt.prefill(pr0, nullptr);
        SEPPIA_TEST_EQ(res0.processed_tokens, static_cast<int>(p0.size()));

        models::PrefillRequest pr1{};
        pr1.tokens = p1;
        pr1.start_pos = 0;
        pr1.slot_id = 1;
        pr1.page_ids = pages1;
        pr1.total_seq_tokens = static_cast<int>(p1.size());
        pr1.wants_logits = true;
        auto res1 = rt.prefill(pr1, nullptr);
        SEPPIA_TEST_EQ(res1.processed_tokens, static_cast<int>(p1.size()));
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    }

    int seq0 = static_cast<int>(p0.size());
    int seq1 = static_cast<int>(p1.size());

    for (int short_len : {5, 11}) {
        std::vector<int32_t> ext(static_cast<std::size_t>(short_len));
        for (int i = 0; i < short_len; ++i) ext[static_cast<std::size_t>(i)] = 200 + i;
        models::PrefillRequest pr{};
        pr.tokens = ext;
        pr.start_pos = seq0;
        pr.slot_id = 0;
        pr.page_ids = pages0;
        pr.total_seq_tokens = seq0 + short_len;
        pr.wants_logits = true;
        auto res = rt.prefill(pr, nullptr);
        SEPPIA_TEST_EQ(res.processed_tokens, short_len);
        seq0 += short_len;
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    }

    struct Case {
        int active_slots;
        int drafts0;
        int drafts1;
        int verify_bucket;
        bool stochastic;
        bool logprobs;
    };
    const std::array<Case, 12> cases = {{
        {1, 0, 0, 0, false, false},
        {1, 2, 0, 4, false, false},
        {1, 5, 0, 8, false, false},
        {1, 7, 0, 8, true, false},
        {1, 11, 0, 16, false, false},
        {1, 15, 0, 16, true, false},
        {1, 19, 0, 20, false, false},
        {1, 23, 0, 24, false, false},
        {1, 31, 0, 32, false, false},
        {1, 47, 0, 48, false, false},
        {2, 2, 1, 8, false, false},
        {2, 7, 7, 16, false, true},
    }};

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& tc = cases[ci];
        std::vector<kernels::SlotInput> slots;
        std::vector<models::SlotSampling> samp;
        std::vector<int32_t> drafts;

        int row_off = 0;
        {
            kernels::SlotInput s0{};
            s0.slot_id = 0;
            s0.token_id = 300 + static_cast<int>(ci);
            s0.seq_tokens = seq0;
            s0.draft_tokens = tc.drafts0;
            s0.offset_rows = row_off;
            slots.push_back(s0);
            row_off += 1 + tc.drafts0;
            for (int d = 0; d < tc.drafts0; ++d) drafts.push_back(400 + d);

            models::SlotSampling ss{};
            ss.params.temperature = tc.stochastic ? 0.8f : 0.0f;
            ss.params.top_k = tc.stochastic ? 16 : 0;
            ss.params.top_p = tc.stochastic ? 0.9f : 1.0f;
            ss.logprobs_top_k = tc.logprobs ? 1 : -1;
            ss.rng_seed = 0x1234ULL + ci;
            ss.rng_counter = 1;
            samp.push_back(ss);
        }
        if (tc.active_slots == 2) {
            kernels::SlotInput s1{};
            s1.slot_id = 1;
            s1.token_id = 500 + static_cast<int>(ci);
            s1.seq_tokens = seq1;
            s1.draft_tokens = tc.drafts1;
            s1.offset_rows = row_off;
            slots.push_back(s1);
            row_off += 1 + tc.drafts1;
            for (int d = 0; d < tc.drafts1; ++d) drafts.push_back(600 + d);

            models::SlotSampling ss{};
            ss.params.temperature = tc.stochastic ? 0.8f : 0.0f;
            ss.params.top_k = tc.stochastic ? 16 : 0;
            ss.params.top_p = tc.stochastic ? 0.9f : 1.0f;
            ss.logprobs_top_k = tc.logprobs ? 1 : -1;
            ss.rng_seed = 0x5678ULL + ci;
            ss.rng_counter = 1;
            samp.push_back(ss);
        }

        models::BatchRequest req{};
        req.bucket_slots = tc.active_slots;
        req.verify_bucket_rows = tc.verify_bucket;
        req.active_slots = tc.active_slots;
        req.total_rows = row_off;
        req.slots = slots;
        req.sampling = samp;
        req.draft_token_ids = drafts;
        req.allow_graph = true;

        const models::BatchResult res = rt.step_batch(req);
        SEPPIA_TEST_EQ(static_cast<int>(res.slot_accepted_tokens.size()), tc.active_slots);
        SEPPIA_TEST_CHECK(res.slot_accepted_tokens[0] >= 1);
        SEPPIA_TEST_CHECK(res.sampled_tokens[0] >= 0 && res.sampled_tokens[0] < m.vocab_size);
        seq0 += res.slot_accepted_tokens[0];
        if (tc.active_slots == 2) {
            SEPPIA_TEST_CHECK(res.slot_accepted_tokens[1] >= 1);
            seq1 += res.slot_accepted_tokens[1];
        }
    }

    rt.reset_slot(1);
    rt.reset_slot(0);
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const bool fast = (argc > 1 && std::strcmp(argv[1], "--fast") == 0);
    return seppia::test::run("qwen4_q8_batch", [&] {
        GpuContext ctx;
        const ModelConfig m = make_qwen4_q8_config();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::filesystem::path dir =
            std::getenv("NVME_TMP") ? std::filesystem::path(std::getenv("NVME_TMP"))
                                    : std::filesystem::temp_directory_path();
        TempFileGuard tmp{dir / ("seppia_qwen4_q8_batch_" + std::to_string(stamp) + ".gguf")};
        write_qwen4_q8_gguf(tmp.path, m);
        run_q8_batch_test(ctx, tmp.path, m, false);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!fast) {
            VramScope vram;
            run_q8_batch_test(ctx, tmp.path, m, true);
            vram.check_clean("qwen4_q8_batch");
        }
        std::printf("PASS qwen4_q8_batch (fast=%d, VramScope clean)\n", int(fast));
    });
}
