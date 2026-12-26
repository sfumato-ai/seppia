#include "core/capacity.h"
#include "core/convert.h"
#include "core/memory.h"
#include "l0_common.h"
#include "models/common/registry.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/deepseek.h"
#include "models/deepseek/dspark.h"
#include "seppia/gpu.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

static_assert(std::is_same_v<decltype(&models::deepseek::DeepSeekDSpark::clear_caches),
                             void (models::deepseek::DeepSeekDSpark::*)()>);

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
        {"indexer_topk", 512},
        {"candidate_block_size", 8},
        {"candidate_topk_blocks", 64},
        {"compress_ratios", {0, 0, 2, 0}},
        {"kv_source_layer_ids", {-1, -1, 2, 2}},
        {"index_source_layer_ids", {-1, -1, 2, 2}},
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
        if (l == 2) {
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

void test_deepseek_clear_caches_preserves_state_and_prefill_n32_no_uaf(const GpuContext& gpu) {
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    {
        VramScope vram_guard;
        seppia::test::TempDir tmp("seppia_l0_deepseek_clear_caches");
        build_synthetic_deepseek_dir(tmp.path());
        const auto detected = models::detect_model(tmp.path());
        SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::deepseek);

        models::RuntimeConfig rcfg{};
        rcfg.model_path = tmp.path();
        rcfg.model = detected.config;
        rcfg.facts = gpu.facts;
        rcfg.profile = gpu::pick(gpu.facts, gpu::Preset::auto_pick);
        rcfg.profile.precision.kv = kv::Format::fp8;
        rcfg.max_ctx_tokens = 256;
        rcfg.cap_ctx_tokens = 256;
        rcfg.use_cuda_graphs = true;

        models::deepseek::DeepSeekRuntime rt(rcfg, edit::Plan{});
        models::PoolConfig pool{};
        pool.max_slots = 1;
        pool.reserved_kv_pages = 16;
        pool.initial_kv_pages = 16;
        rt.init_batch_pool(pool);

        std::vector<int32_t> prompt_n32(32);
        for (int i = 0; i < 32; ++i) prompt_n32[static_cast<std::size_t>(i)] = (i * 11 + 3) % 512;

        const models::PrefillResult pre = rt.prefill(models::PrefillRequest{
            .tokens = prompt_n32,
            .start_pos = 0,
            .slot_id = 0,
            .total_seq_tokens = 32,
            .wants_logits = true,
        });
        SEPPIA_TEST_EQ(pre.processed_tokens, 32);
        SEPPIA_TEST_CHECK(pre.last_logits_dev != nullptr);

        std::vector<float> pre_logits(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
        rt.copy_logits_to_host(pre.last_logits_dev, pre_logits);
        for (float v : pre_logits) SEPPIA_TEST_CHECK(std::isfinite(v));

        const float* dec0_ref = rt.decode_logits(17, 32);
        std::vector<float> logits_ref(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
        rt.copy_logits_to_host(dec0_ref, logits_ref);

        rt.reset_state();
        (void)rt.prefill(models::PrefillRequest{
            .tokens = prompt_n32,
            .start_pos = 0,
            .slot_id = 0,
            .total_seq_tokens = 32,
            .wants_logits = true,
        });
        rt.clear_caches();
        SEPPIA_TEST_EQ(rt.graph_cache_size(), std::size_t{0});

        const float* dec0_after = rt.decode_logits(17, 32);
        std::vector<float> logits_after(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
        rt.copy_logits_to_host(dec0_after, logits_after);
        for (std::size_t i = 0; i < logits_ref.size(); ++i) {
            SEPPIA_TEST_CHECK(std::fabs(logits_ref[i] - logits_after[i]) <= 1e-4f);
        }
        gpu.sync();
    }
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
}

void test_deepseek_paged_decode_across_page_boundaries_and_batch_identity(const GpuContext& gpu) {
    VramScope vram_guard;
    seppia::test::TempDir tmp("seppia_l0_deepseek_paged_growth");
    build_synthetic_deepseek_dir(tmp.path());
    const auto detected = models::detect_model(tmp.path());
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::deepseek);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = tmp.path();
    rcfg.model = detected.config;
    rcfg.facts = gpu.facts;
    rcfg.profile = gpu::pick(gpu.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::fp8;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;

    models::deepseek::DeepSeekRuntime rt(rcfg, edit::Plan{});
    models::PoolConfig pool{};
    pool.max_slots = 4;
    pool.checkpoint_slots = 1;
    pool.reserved_kv_pages = 16;
    pool.initial_kv_pages = 16;
    rt.init_batch_pool(pool);

    std::vector<int32_t> prompt_a(14);
    std::vector<int32_t> prompt_b(14);
    for (int i = 0; i < 14; ++i) {
        prompt_a[static_cast<std::size_t>(i)] = (i * 13 + 7) % 512;
        prompt_b[static_cast<std::size_t>(i)] = (i * 19 + 23) % 512;
    }

    auto run_standalone = [&](std::span<const int32_t> prompt) {
        rt.reset_state();
        const models::PrefillResult pre = rt.prefill(models::PrefillRequest{
            .tokens = prompt,
            .start_pos = 0,
            .slot_id = 0,
            .total_seq_tokens = static_cast<int>(prompt.size()),
            .wants_logits = true,
        });
        std::vector<float> logits(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
        rt.copy_logits_to_host(pre.last_logits_dev, logits);
        std::vector<int32_t> toks;
        for (int step = 0; step < 24; ++step) {
            const int32_t next_tok = static_cast<int32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
            toks.push_back(next_tok);
            const float* d = rt.decode_logits(next_tok, static_cast<int>(prompt.size()) + step);
            rt.copy_logits_to_host(d, logits);
        }
        return std::pair{toks, logits};
    };

    const auto [ref_toks_a, ref_logits_a] = run_standalone(prompt_a);
    const auto [ref_toks_b, ref_logits_b] = run_standalone(prompt_b);

    rt.reset_state();
    const std::array<int32_t, 1> init_pages_a{5};
    const std::array<int32_t, 1> init_pages_b{9};
    const std::array<int32_t, 3> phys_pages_a{5, 11, 2};
    const std::array<int32_t, 3> phys_pages_b{9, 14, 4};

    const models::PrefillResult pre_a = rt.prefill(models::PrefillRequest{
        .tokens = prompt_a,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = init_pages_a,
        .total_seq_tokens = static_cast<int>(prompt_a.size()),
        .wants_logits = true,
    });
    const models::PrefillResult pre_b = rt.prefill(models::PrefillRequest{
        .tokens = prompt_b,
        .start_pos = 0,
        .slot_id = 1,
        .page_ids = init_pages_b,
        .total_seq_tokens = static_cast<int>(prompt_b.size()),
        .wants_logits = true,
    });
    std::vector<float> la(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
    std::vector<float> lb(static_cast<std::size_t>(rt.vocab_size()), 0.0f);
    rt.copy_logits_to_host(pre_a.last_logits_dev, la);
    rt.copy_logits_to_host(pre_b.last_logits_dev, lb);

    int32_t tok_a =
        static_cast<int32_t>(std::max_element(la.begin(), la.end()) - la.begin());
    int32_t tok_b =
        static_cast<int32_t>(std::max_element(lb.begin(), lb.end()) - lb.begin());
    SEPPIA_TEST_EQ(tok_a, ref_toks_a[0]);
    SEPPIA_TEST_EQ(tok_b, ref_toks_b[0]);

    models::SlotSampling greedy{};
    greedy.params.temperature = 0.0f;
    std::array<models::SlotSampling, 4> samplings{greedy, greedy, greedy, greedy};
    for (int step = 0; step < 24; ++step) {
        const int pos = static_cast<int>(prompt_a.size()) + step;
        const bool crosses = (pos > 0) && ((pos % 16) == 0);
        const int lp = pos / 16;
        const bool padded_bucket = (step >= 12);
        const std::array<models::SlotInput, 4> slots{
            models::SlotInput{
                .slot_id = 0,
                .token_id = tok_a,
                .seq_tokens = pos,
                .new_page_id = crosses ? phys_pages_a[static_cast<std::size_t>(lp)] : -1,
                .new_logical_page = crosses ? lp : -1,
                .draft_tokens = 0,
                .offset_rows = 0,
            },
            models::SlotInput{
                .slot_id = 1,
                .token_id = tok_b,
                .seq_tokens = pos,
                .new_page_id = crosses ? phys_pages_b[static_cast<std::size_t>(lp)] : -1,
                .new_logical_page = crosses ? lp : -1,
                .draft_tokens = 0,
                .offset_rows = 1,
            },
            models::SlotInput{.slot_id = -1, .token_id = 0, .seq_tokens = 0, .offset_rows = 2},
            models::SlotInput{.slot_id = -1, .token_id = 0, .seq_tokens = 0, .offset_rows = 3},
        };
        const int bslots = padded_bucket ? 4 : 2;
        const models::BatchResult br = rt.step_batch(models::BatchRequest{
            .bucket_slots = bslots,
            .active_slots = 2,
            .total_rows = 2,
            .slots = std::span<const models::SlotInput>(slots.data(),
                                                        static_cast<std::size_t>(bslots)),
            .sampling = std::span<const models::SlotSampling>(samplings.data(),
                                                              static_cast<std::size_t>(bslots)),
            .allow_graph = true,
        });
        SEPPIA_TEST_EQ(br.sampled_tokens.size(), std::size_t{2});
        tok_a = br.sampled_tokens[0];
        tok_b = br.sampled_tokens[1];
        if (step + 1 < 24) {
            SEPPIA_TEST_EQ(tok_a, ref_toks_a[static_cast<std::size_t>(step + 1)]);
            SEPPIA_TEST_EQ(tok_b, ref_toks_b[static_cast<std::size_t>(step + 1)]);
        } else {
            rt.copy_logits_to_host(br.logits_dev, la);
            rt.copy_logits_to_host(br.logits_dev + rt.vocab_size(), lb);
            for (std::size_t i = 0; i < la.size(); ++i) {
                SEPPIA_TEST_CHECK(std::fabs(la[i] - ref_logits_a[i]) <= 1e-2f);
                SEPPIA_TEST_CHECK(std::fabs(lb[i] - ref_logits_b[i]) <= 1e-2f);
            }
        }
    }
    gpu.sync();
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("deepseek_clear_caches", [] {
        GpuContext gpu;
        test_deepseek_clear_caches_preserves_state_and_prefill_n32_no_uaf(gpu);
        test_deepseek_paged_decode_across_page_boundaries_and_batch_identity(gpu);
    });
}
