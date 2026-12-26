#include "l0_common.h"

#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/deepseek.h"
#include "models/deepseek/engram_host.h"
#include "models/inkling2/internal.h"
#include "models/muse_glimmer/internal.h"
#include "models/nemochonk/internal.h"
#include "models/qwen35/internal.h"
#include "models/qwen4/internal.h"
#include "seppia/edit.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

template <class RuntimeT>
consteval bool verify_runtime_contract() {
    static_assert(std::is_abstract_v<models::ModelRuntime>);
    static_assert(!std::is_abstract_v<RuntimeT>);
    static_assert(std::is_base_of_v<models::ModelRuntime, RuntimeT>);
    static_assert(std::is_same_v<decltype(&RuntimeT::warm_batch_graphs),
                                 void (RuntimeT::*)(std::span<const int>, std::span<const int>,
                                                    std::size_t)>);
    static_assert(std::is_same_v<decltype(&RuntimeT::clear_caches), void (RuntimeT::*)()>);
    static_assert(std::is_same_v<decltype(&RuntimeT::default_model_id),
                                 std::string_view (RuntimeT::*)() const noexcept>);
    static_assert(std::is_same_v<decltype(&RuntimeT::batch_spec),
                                 models::BatchSpec (RuntimeT::*)() const noexcept>);
    static_assert(std::is_same_v<decltype(&RuntimeT::reset_slot), void (RuntimeT::*)(int32_t)>);
    static_assert(std::is_same_v<decltype(&RuntimeT::set_slot_modifiers),
                                 void (RuntimeT::*)(int32_t, const Sampling&,
                                                    std::span<const int32_t>)>);
    static_assert(std::is_same_v<decltype(&RuntimeT::copy_slot),
                                 void (RuntimeT::*)(models::SlotRef, models::SlotRef)>);
    static_assert(std::is_same_v<decltype(&RuntimeT::sample_slot_logits),
                                 models::SlotSampleResult (RuntimeT::*)(
                                     int32_t, const models::SlotSampling&, const uint32_t*, int)>);
    static_assert(std::is_same_v<decltype(&RuntimeT::step_batch),
                                 models::BatchResult (RuntimeT::*)(const models::BatchRequest&)>);
    static_assert(std::is_same_v<decltype(&RuntimeT::kv_memory_stats),
                                 models::KvMemoryStats (RuntimeT::*)() const noexcept>);
    return true;
}

static_assert(verify_runtime_contract<models::deepseek::DeepSeekRuntime>());
static_assert(verify_runtime_contract<models::inkling2::Inkling2Runtime>());
static_assert(verify_runtime_contract<models::muse_glimmer::Runtime>());
static_assert(verify_runtime_contract<models::nemochonk::NemochonkRuntime>());
static_assert(verify_runtime_contract<models::qwen35::Qwen35Runtime>());
static_assert(verify_runtime_contract<models::qwen4::Qwen4Runtime>());

uint16_t encode_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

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
    const std::string hdr_str = header.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
        out.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

StEntry make_bf16(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const float jitter = 1.0f + 0.35f * std::sin(static_cast<float>(i % 97) * 0.37f);
        const uint16_t v = encode_bf16(val * jitter);
        std::memcpy(b.data() + i * 2, &v, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

StEntry make_f32(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 4, &val, 4);
    return {name, "F32", std::move(shape), std::move(b)};
}

void build_synthetic_deepseek_dir(const std::filesystem::path& dir, bool with_engram) {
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
        {"engram_layer_ids", with_engram ? nlohmann::json::array({1}) : nlohmann::json::array()},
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
        if (with_engram && l == 1) {
            ts.push_back(make_bf16(p + "engram.wkv.weight", {5 * k_h, 6144}, 0.005f));
            ts.push_back(make_f32(p + "engram.gate.weight", {4, k_h}, 0.25f));
            models::deepseek::EngramHashConfig ehc{};
            ehc.layer_id = 1;
            ehc.vocab_size = k_vocab;
            ehc.vocab_base = 64;
            const auto ep = models::deepseek::EngramParams::build(ehc);
            std::vector<std::byte> tbl_bytes(static_cast<std::size_t>(ep.total_rows) * 264u);
            for (std::size_t i = 0; i < tbl_bytes.size(); ++i) {
                tbl_bytes[i] = static_cast<std::byte>((i * 29u + 7u) & 0x3Fu);
            }
            ts.push_back({p + "engram.table.weight",
                          "I8",
                          {static_cast<int64_t>(ep.total_rows), 264},
                          std::move(tbl_bytes)});
        }
    }

    write_safetensors(dir / "model.safetensors", ts);
}

void test_deepseek_warm_batch_graphs(const GpuContext& gpu, bool with_engram) {
    seppia::test::TempDir tmp(with_engram ? "seppia_l0_ds_warm_engram" : "seppia_l0_ds_warm");
    build_synthetic_deepseek_dir(tmp.path(), with_engram);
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
    models::PoolConfig single_pool{};
    single_pool.max_slots = 1;
    single_pool.checkpoint_slots = 1;
    single_pool.reserved_kv_pages = 16;
    single_pool.initial_kv_pages = 16;
    rt.init_batch_pool(single_pool);
    SEPPIA_TEST_EQ(rt.batch_spec().checkpoint_slots, 1);
    SEPPIA_TEST_EQ(rt.graph_cache_size(), std::size_t{0});

    const std::array<int, 2> slot_buckets{1, 2};
    const std::array<int, 2> verify_buckets{2, 4};
    rt.warm_batch_graphs(slot_buckets, verify_buckets);
    const std::size_t expected_min = with_engram ? std::size_t{12} : std::size_t{6};
    const std::size_t warmed = rt.graph_cache_size();
    SEPPIA_TEST_CHECK(warmed >= expected_min);

    const std::vector<int32_t> prompt = {1, 10, 20, 30, 40, 50};
    models::PrefillRequest preq{};
    preq.tokens = prompt;
    const auto pr = rt.prefill(preq);
    SEPPIA_TEST_EQ(pr.processed_tokens, 6);
    SEPPIA_TEST_CHECK(pr.last_logits_dev != nullptr);

    const models::SlotRef active_slot{0, models::SlotKind::active};
    const models::SlotRef ckpt_slot{0, models::SlotKind::checkpoint};
    rt.copy_slot(ckpt_slot, active_slot);

    const int32_t tok_even = 7;
    rt.set_inputs(std::span<const int32_t>(&tok_even, 1), 6);
    const float* le = rt.run_step_eager(1);
    std::vector<float> logits_eager(static_cast<std::size_t>(rt.vocab_size()));
    rt.copy_logits_to_host(le, logits_eager);

    rt.copy_slot(active_slot, ckpt_slot);
    rt.set_inputs(std::span<const int32_t>(&tok_even, 1), 6);
    const float* lg = rt.run_step(1);
    std::vector<float> logits_graph(static_cast<std::size_t>(rt.vocab_size()));
    rt.copy_logits_to_host(lg, logits_graph);
    SEPPIA_TEST_EQ(rt.graph_cache_size(), warmed);
    for (std::size_t i = 0; i < logits_eager.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(logits_graph[i]));
        SEPPIA_TEST_CHECK(std::abs(logits_eager[i] - logits_graph[i]) < 1e-4f);
    }

    models::SlotSampling greedy{};
    greedy.params.temperature = 0.0f;
    models::SlotInput si{};
    si.slot_id = 0;
    si.token_id = 9;
    si.seq_tokens = 7;
    models::BatchRequest breq{};
    breq.bucket_slots = 1;
    breq.active_slots = 1;
    breq.total_rows = 1;
    breq.slots = std::span<const models::SlotInput>(&si, 1);
    breq.sampling = std::span<const models::SlotSampling>(&greedy, 1);
    breq.allow_graph = true;
    const models::BatchResult bres = rt.step_batch(breq);
    SEPPIA_TEST_EQ(bres.sampled_tokens.size(), std::size_t{1});
    SEPPIA_TEST_EQ(rt.graph_cache_size(), warmed);

    rt.clear_caches();
    SEPPIA_TEST_EQ(rt.graph_cache_size(), std::size_t{0});
    SEPPIA_TEST_THROWS(
        rt.warm_batch_graphs(slot_buckets, verify_buckets, std::size_t{1} << 60),
        admission::Exhausted);
    SEPPIA_TEST_EQ(rt.graph_cache_size(), std::size_t{0});
    rt.warm_batch_graphs(slot_buckets, verify_buckets);
    SEPPIA_TEST_EQ(rt.graph_cache_size(), warmed);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("model_runtime_warm_batch_contract", [] {
        GpuContext gpu;
        test_deepseek_warm_batch_graphs(gpu, false);
        test_deepseek_warm_batch_graphs(gpu, true);
    });
}
