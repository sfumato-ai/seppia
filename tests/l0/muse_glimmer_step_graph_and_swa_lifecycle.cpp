#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/muse_glimmer.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
namespace mg = seppia::models::muse_glimmer;

uint16_t f32_to_bf16(float f) {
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

StEntry make_bf16(const std::string& name, std::vector<int64_t> shape, float val,
                  uint32_t salt = 0, bool aperiodic = false) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        float w = 0.0f;
        if (aperiodic) {
            uint64_t z = (static_cast<uint64_t>(i) + 1ULL) * 0x9E3779B97F4A7C15ULL +
                         static_cast<uint64_t>(salt) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            const float u = static_cast<float>(z & 0xFFFFu) / 32768.0f - 1.0f;
            w = val * u;
        } else {
            const float jitter =
                0.7f + 0.5f * std::sin(static_cast<float>((i * 5 + salt) % 127) * 0.37f);
            w = val * jitter;
        }
        const uint16_t v = f32_to_bf16(w);
        std::memcpy(b.data() + i * 2, &v, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

StEntry make_f32(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4);
    for (std::size_t i = 0; i < n; ++i) {
        std::memcpy(b.data() + i * 4, &val, 4);
    }
    return {name, "F32", std::move(shape), std::move(b)};
}

void build_tiny_muse_glimmer_dir(const std::filesystem::path& dir, bool all_full = false,
                                 bool aperiodic = false) {
    constexpr int k_h = 256;
    constexpr int k_layers = 4;
    constexpr int k_qh = 16;
    constexpr int k_kvh = 1;
    constexpr int k_hd = 128;
    constexpr int k_inter = 512;
    constexpr int k_vocab = 256;
    constexpr int k_win = 16;

    nlohmann::json layer_types = nlohmann::json::array();
    nlohmann::json layer_rope_theta = nlohmann::json::array();
    for (int l = 0; l < k_layers; ++l) {
        const bool is_sliding = !all_full && (l < k_layers - 1);
        layer_types.push_back(is_sliding ? "sliding_attention" : "full_attention");
        layer_rope_theta.push_back(is_sliding ? 500000.0 : 0.0);
    }

    nlohmann::json cfg = {
        {"architectures", {"MuseGlimmerForConditionalGeneration"}},
        {"model_type", "muse_glimmer"},
        {"text_config",
         {
             {"model_type", "muse_glimmer_text"},
             {"hidden_size", k_h},
             {"num_hidden_layers", k_layers},
             {"num_attention_heads", k_qh},
             {"num_key_value_heads", k_kvh},
             {"head_dim", k_hd},
             {"intermediate_size", k_inter},
             {"vocab_size", k_vocab},
             {"sliding_window", k_win},
             {"max_position_embeddings", 2048},
             {"rms_norm_eps", 1e-5},
             {"post_norm_eps", 1e-8},
             {"qk_scale_factor", 3.87},
             {"output_multiplier", 0.19611613513818404},
             {"final_logit_softcapping", 20.0},
             {"layer_types", std::move(layer_types)},
             {"layer_rope_theta", std::move(layer_rope_theta)},
         }},
    };
    std::ofstream(dir / "config.json") << cfg.dump(2);

    std::vector<StEntry> ts;
    ts.push_back(make_bf16("model.language_model.embed_tokens.weight", {k_vocab, k_h},
                           aperiodic ? 0.20f : 0.08f, 1, aperiodic));
    ts.push_back(make_f32("model.language_model.norm.weight", {k_h}, 1.0f));
    ts.push_back(
        make_bf16("lm_head.weight", {k_vocab, k_h}, aperiodic ? 0.50f : 0.06f, 2, aperiodic));

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        const uint32_t s = static_cast<uint32_t>(100 * (l + 1));
        ts.push_back(make_f32(p + "input_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "post_attention_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "pre_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "post_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(
            make_bf16(p + "self_attn.q_proj.weight", {k_qh * k_hd, k_h}, 0.03f, s + 1, aperiodic));
        ts.push_back(
            make_bf16(p + "self_attn.k_proj.weight", {k_kvh * k_hd, k_h}, 0.03f, s + 2, aperiodic));
        ts.push_back(
            make_bf16(p + "self_attn.v_proj.weight", {k_kvh * k_hd, k_h}, 0.03f, s + 3, aperiodic));
        ts.push_back(make_bf16(p + "self_attn.gate_proj.weight", {k_qh * k_hd, k_h}, 0.03f, s + 4,
                               aperiodic));
        ts.push_back(
            make_bf16(p + "self_attn.o_proj.weight", {k_h, k_qh * k_hd}, 0.03f, s + 5, aperiodic));
        ts.push_back(
            make_bf16(p + "mlp.gate_proj.weight", {k_inter, k_h}, 0.03f, s + 6, aperiodic));
        ts.push_back(make_bf16(p + "mlp.up_proj.weight", {k_inter, k_h}, 0.03f, s + 7, aperiodic));
        ts.push_back(
            make_bf16(p + "mlp.down_proj.weight", {k_h, k_inter}, 0.03f, s + 8, aperiodic));
    }
    write_safetensors(dir / "model.safetensors", ts);
}

void test_step_graph_key_and_io() {
    mg::StepGraphKey k1{};
    k1.bucket_rows = 1;
    k1.bucket_slots = 1;
    k1.head_kind = mg::StepHeadKind::dense_logits;
    k1.step_kind = mg::StepKind::linear_decode;
    k1.flags = static_cast<uint16_t>(mg::k_step_paged_kv);
    k1.kv_generation = 1;
    k1.edit_plan_hash = 0;

    mg::StepGraphKey k2 = k1;
    SEPPIA_TEST_CHECK(k1 == k2);
    k2.kv_generation = 2;
    SEPPIA_TEST_CHECK(!(k1 == k2));
    k2 = k1;
    k2.edit_plan_hash = 0x1234ULL;
    SEPPIA_TEST_CHECK(!(k1 == k2));
    k2 = k1;
    k2.flags |= static_cast<uint16_t>(mg::k_step_defer_swa);
    SEPPIA_TEST_CHECK(!(k1 == k2));

    mg::StepIoBuffer io;
    io.allocate(false);
    SEPPIA_TEST_CHECK(io.in_host() != nullptr && io.out_host() != nullptr);
    io.in_host()->tokens[0] = 17;
    SEPPIA_TEST_EQ(io.in_host()->tokens[0], 17);

    mg::StepIoBuffer fb;
    fb.allocate(true);
    SEPPIA_TEST_CHECK(!fb.is_mapped);
    SEPPIA_TEST_CHECK(fb.in_mapped_dev() == nullptr);
    SEPPIA_TEST_CHECK(fb.in_host() != nullptr);
}

void test_swa_lifecycle_and_graph_replay() {
    mg::register_family();
    TempDir tmp("seppia_mg_swa_lifecycle");
    build_tiny_muse_glimmer_dir(tmp.path());

    const auto detected = models::detect_model(tmp.path());
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::muse_glimmer);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = tmp.path();
    rcfg.model = detected.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::bf16;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = false;

    mg::Runtime rt(rcfg, edit::Plan{});
    models::PoolConfig pcfg{};
    pcfg.max_slots = 4;
    pcfg.reserved_kv_pages = 32;
    pcfg.initial_kv_pages = 16;
    pcfg.checkpoint_slots = 2;
    pcfg.max_spec_verify_rows = 16;
    rt.init_batch_pool(pcfg);

    const std::vector<int32_t> pages0 = {0, 1, 2, 3};
    const std::vector<int32_t> pages1 = {4, 5, 6, 7};
    rt.set_slot_pages(0, pages0);
    rt.set_slot_pages(1, pages1);

    std::vector<int32_t> prompt(24);
    for (int i = 0; i < 24; ++i) prompt[static_cast<std::size_t>(i)] = (i * 7 + 3) % 256;
    models::PrefillRequest preq{};
    preq.tokens = prompt;
    preq.slot_id = 0;
    preq.page_ids = pages0;
    const auto pres = rt.prefill(preq);
    SEPPIA_TEST_EQ(pres.processed_tokens, 24);
    SEPPIA_TEST_CHECK(pres.last_logits_dev != nullptr);

    const models::SlotRef slot0{0, models::SlotKind::active};
    const models::SlotRef slot1{1, models::SlotKind::active};
    const models::SlotRef ckpt0{0, models::SlotKind::checkpoint};
    rt.copy_slot(ckpt0, slot0);

    std::vector<float> l_eager(static_cast<std::size_t>(rt.vocab_size()));
    std::vector<float> l_graph(static_cast<std::size_t>(rt.vocab_size()));
    const int32_t next_tok = 42;
    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    rt.copy_logits_to_host(rt.run_step_eager(1), l_eager);

    rt.copy_slot(slot0, ckpt0);
    perf::state().decode_graph.reset();
    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    rt.copy_logits_to_host(rt.run_step(1), l_graph);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen.load());
    SEPPIA_TEST_CHECK(!perf::state().decode_graph.off.load());
    SEPPIA_TEST_EQ(rt.step_graph_captures(), uint64_t{1});

    for (std::size_t i = 0; i < l_eager.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(l_eager[i]));
        SEPPIA_TEST_CHECK(std::abs(l_eager[i] - l_graph[i]) < 1e-4f);
    }

    const int32_t tok2 = 99;
    rt.set_inputs(std::span<const int32_t>(&tok2, 1), 25);
    (void)rt.run_step(1);
    SEPPIA_TEST_EQ(rt.step_graph_captures(), uint64_t{1});

    rt.prepare_page_transfer(rt.stream(), ckpt0);
    cuda::PackPlan pack_plan;
    SEPPIA_TEST_CHECK(rt.describe_page_segments(pages0, ckpt0, pack_plan));
    const std::size_t pack_bytes = pack_plan.total_bytes;
    SEPPIA_TEST_CHECK(pack_bytes > 0);
    cuda::DeviceBuffer pack_buf(pack_bytes);
    cuda::DmaBatch dma;
    const std::size_t written = cuda::pack_segments_window(
        dma, pack_plan.segments, pack_buf.data(), pack_bytes, 0, rt.stream());
    SEPPIA_TEST_EQ(written, pack_bytes);

    rt.reset_slot(0);
    rt.prepare_page_transfer(rt.stream(), slot0);
    cuda::PackPlan unpack_plan;
    SEPPIA_TEST_CHECK(rt.describe_page_segments(pages0, slot0, unpack_plan));
    cuda::unpack_segments_window(dma, unpack_plan.segments, pack_buf.data(), pack_bytes, 0,
                                 rt.stream());
    rt.finalize_page_unpack(rt.stream(), slot0);
    std::vector<float> l_unpacked(static_cast<std::size_t>(rt.vocab_size()));
    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    rt.copy_logits_to_host(rt.run_step(1), l_unpacked);
    for (std::size_t i = 0; i < l_graph.size(); ++i) {
        SEPPIA_TEST_CHECK(std::abs(l_unpacked[i] - l_graph[i]) < 1e-4f);
    }

    rt.copy_kv_pages(pages1, pages0);
    rt.copy_slot(slot1, ckpt0);
    rt.copy_slot(slot0, ckpt0);

    const int grown = rt.grow_kv_pages(24);
    SEPPIA_TEST_EQ(grown, 24);
    SEPPIA_TEST_EQ(rt.step_graph_cache_size(), std::size_t{0});
    const int shrunk = rt.shrink_kv_pages(16);
    SEPPIA_TEST_EQ(shrunk, 16);
    SEPPIA_TEST_EQ(rt.step_graph_cache_size(), std::size_t{0});

    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    std::vector<float> l_post_vmm(static_cast<std::size_t>(rt.vocab_size()));
    rt.copy_logits_to_host(rt.run_step(1), l_post_vmm);
    for (std::size_t i = 0; i < l_graph.size(); ++i) {
        SEPPIA_TEST_CHECK(std::abs(l_post_vmm[i] - l_graph[i]) < 1e-4f);
    }

    std::size_t free0 = 0;
    std::size_t total0 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
    for (int iter = 0; iter < 4; ++iter) {
        rt.copy_slot(slot0, ckpt0);
        rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
        (void)rt.run_step(1);
    }
    cuda::sync_setup(rt.stream());
    std::size_t free1 = 0;
    std::size_t total1 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
    SEPPIA_TEST_EQ(free0, free1);
}

void test_checkpoint_reuse_prefill_parity_and_warm_graphs() {
    mg::register_family();
    TempDir tmp("seppia_mg_ckpt_parity");
    build_tiny_muse_glimmer_dir(tmp.path());

    const auto detected = models::detect_model(tmp.path());
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::muse_glimmer);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = tmp.path();
    rcfg.model = detected.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = rcfg.facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = false;

    mg::Runtime rt(rcfg, edit::Plan{});
    models::PoolConfig pcfg{};
    pcfg.max_slots = 4;
    pcfg.reserved_kv_pages = 32;
    pcfg.initial_kv_pages = 16;
    pcfg.checkpoint_slots = 2;
    pcfg.max_spec_verify_rows = 16;
    rt.init_batch_pool(pcfg);

    const std::vector<int32_t> pages0 = {0, 1, 2, 3};
    const std::vector<int32_t> pages1 = {4, 5, 6, 7};
    const std::vector<int32_t> pages2 = {8, 9, 10, 11};
    const models::SlotRef slot0{0, models::SlotKind::active};
    const models::SlotRef slot1{1, models::SlotKind::active};
    const models::SlotRef ckpt0{0, models::SlotKind::checkpoint};

    constexpr int k_total = 41;
    constexpr int k_split = 32;
    std::vector<int32_t> prompt(k_total);
    for (int i = 0; i < k_total; ++i) prompt[static_cast<std::size_t>(i)] = (i * 11 + 5) % 256;
    const std::span<const int32_t> p_full(prompt);
    const std::span<const int32_t> p_head(prompt.data(), k_split);
    const std::span<const int32_t> p_tail(prompt.data() + k_split, k_total - k_split);
    const int vocab = rt.vocab_size();

    rt.reset_slot(0);
    rt.set_slot_pages(0, pages2);
    models::PrefillRequest req_full{};
    req_full.tokens = p_full;
    req_full.slot_id = 0;
    req_full.page_ids = pages2;
    const auto res_full = rt.prefill(req_full);
    std::vector<float> l_unbroken(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_full.last_logits_dev, l_unbroken);

    rt.reset_slot(0);
    rt.set_slot_pages(0, pages0);
    models::PrefillRequest req_head{};
    req_head.tokens = p_head;
    req_head.slot_id = 0;
    req_head.page_ids = pages0;
    req_head.wants_logits = false;
    (void)rt.prefill(req_head);
    rt.copy_slot(ckpt0, slot0);

    models::PrefillRequest req_tail{};
    req_tail.tokens = p_tail;
    req_tail.start_pos = k_split;
    req_tail.slot_id = 0;
    req_tail.page_ids = pages0;
    const auto res_direct_tail = rt.prefill(req_tail);
    std::vector<float> l_direct_split(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_direct_tail.last_logits_dev, l_direct_split);

    rt.reset_slot(0);
    rt.copy_slot(slot0, ckpt0);
    rt.set_slot_pages(0, pages0);
    const auto res_restore_s0 = rt.prefill(req_tail);
    std::vector<float> l_restore_s0(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_restore_s0.last_logits_dev, l_restore_s0);

    rt.reset_slot(1);
    rt.copy_kv_pages(std::span<const int32_t>(pages1.data(), 2),
                     std::span<const int32_t>(pages0.data(), 2));
    rt.copy_slot(slot1, ckpt0);
    models::PrefillRequest req_tail_s1{};
    req_tail_s1.tokens = p_tail;
    req_tail_s1.start_pos = k_split;
    req_tail_s1.slot_id = 1;
    req_tail_s1.page_ids = pages1;
    const auto res_restore_s1 = rt.prefill(req_tail_s1);
    std::vector<float> l_restore_s1(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_restore_s1.last_logits_dev, l_restore_s1);

    float max_restore_s0 = 0.0f;
    float max_restore_s1 = 0.0f;
    float max_unbroken_vs_split = 0.0f;
    int arg_unbroken = 0;
    int arg_split = 0;
    for (int i = 0; i < vocab; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        SEPPIA_TEST_CHECK(std::isfinite(l_unbroken[ui]) && std::isfinite(l_direct_split[ui]) &&
                          std::isfinite(l_restore_s0[ui]) && std::isfinite(l_restore_s1[ui]));
        max_restore_s0 = std::max(max_restore_s0, std::abs(l_direct_split[ui] - l_restore_s0[ui]));
        max_restore_s1 = std::max(max_restore_s1, std::abs(l_direct_split[ui] - l_restore_s1[ui]));
        max_unbroken_vs_split =
            std::max(max_unbroken_vs_split, std::abs(l_unbroken[ui] - l_direct_split[ui]));
        if (l_unbroken[ui] > l_unbroken[static_cast<std::size_t>(arg_unbroken)]) arg_unbroken = i;
        if (l_direct_split[ui] > l_direct_split[static_cast<std::size_t>(arg_split)]) arg_split = i;
    }
    SEPPIA_TEST_CHECK(max_restore_s0 == 0.0f);
    SEPPIA_TEST_CHECK(max_restore_s1 == 0.0f);
    SEPPIA_TEST_CHECK(max_unbroken_vs_split < 1e-2f);
    SEPPIA_TEST_EQ(arg_unbroken, arg_split);

    const std::array<int, 2> slot_buckets{1, 2};
    const std::array<int, 2> verify_buckets{8, 16};
    rt.warm_batch_graphs(slot_buckets, verify_buckets);
    SEPPIA_TEST_CHECK(rt.step_graph_cache_size() > 0);
}

class WideProbeDrafter final : public draft::Drafter {
  public:
    explicit WideProbeDrafter(int vocab_size) : vocab_(vocab_size) {
        std::vector<int32_t> draft_vals(8);
        for (int i = 0; i < 8; ++i) draft_vals[static_cast<std::size_t>(i)] = (i * 13 + 7) % vocab_;
        draft_dev_ = cuda::DeviceBuffer(draft_vals.size() * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpy(draft_dev_.data(), draft_vals.data(),
                              draft_vals.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    draft::Kind kind() const noexcept override { return draft::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 8; }
    uint64_t fingerprint_hash() const noexcept override { return 0x51A7ULL; }
    draft::Proposal proposal_buffers() const noexcept override { return make_prop(); }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return make_prop(); }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return make_prop();
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}

    int wide_draft_tokens(std::span<int32_t> out, float) const noexcept override {
        ++wide_probe_calls_;
        const int take = std::min<int>(static_cast<int>(out.size()), 64);
        for (int i = 0; i < take; ++i) out[static_cast<std::size_t>(i)] = (i * 5 + 1) % vocab_;
        return take;
    }
    void on_wide_round(int, int) noexcept override { ++wide_rounds_; }

    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }

    int wide_probe_calls() const noexcept { return wide_probe_calls_; }
    int wide_rounds() const noexcept { return wide_rounds_; }

  private:
    draft::Proposal make_prop() const noexcept {
        draft::Proposal p{};
        p.tokens_dev = static_cast<const int32_t*>(draft_dev_.data());
        p.max_tokens = 8;
        p.host_count = 8;
        return p;
    }

    int vocab_ = 256;
    cuda::DeviceBuffer draft_dev_;
    mutable int wide_probe_calls_ = 0;
    int wide_rounds_ = 0;
};

int32_t argmax_host(const std::vector<float>& logits) {
    int32_t best = 0;
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[static_cast<std::size_t>(best)]) best = static_cast<int32_t>(i);
    }
    return best;
}

void test_sealed_kv_batch_tree_and_solo_wide_safety() {
    mg::register_family();
    TempDir tmp("seppia_mg_sealed_contracts");
    const auto full_dir = tmp.child("full_only");
    const auto hybrid_dir = tmp.child("hybrid");
    std::filesystem::create_directories(full_dir);
    std::filesystem::create_directories(hybrid_dir);
    build_tiny_muse_glimmer_dir(full_dir, true, true);
    build_tiny_muse_glimmer_dir(hybrid_dir, false, true);

    {
        const auto det_full = models::detect_model(full_dir);
        models::RuntimeConfig rcfg{};
        rcfg.model_path = full_dir;
        rcfg.model = det_full.config;
        rcfg.facts = gpu::read(0);
        rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
        rcfg.profile.precision.kv = kv::Format::seal4;
        rcfg.max_ctx_tokens = 512;
        rcfg.cap_ctx_tokens = 512;
        rcfg.use_cuda_graphs = true;
        rcfg.use_pruned_unembed = false;
        mg::Runtime rt_full_seal(rcfg, edit::Plan{});
        const models::BatchSpec bs = rt_full_seal.batch_spec();
        SEPPIA_TEST_EQ(bs.branch_mode, models::BranchMode::checkpointed);
        SEPPIA_TEST_CHECK(bs.checkpoint_slots > 0);
        SEPPIA_TEST_CHECK(bs.supports_batch_trees);
    }

    const auto det = models::detect_model(hybrid_dir);
    models::RuntimeConfig rcfg{};
    rcfg.model_path = hybrid_dir;
    rcfg.model = det.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::seal4;
    rcfg.max_ctx_tokens = 640;
    rcfg.cap_ctx_tokens = 640;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = true;

    mg::Runtime rt(rcfg, edit::Plan{});
    models::PoolConfig pcfg{};
    pcfg.max_slots = 4;
    pcfg.reserved_kv_pages = 80;
    pcfg.initial_kv_pages = 80;
    pcfg.checkpoint_slots = 2;
    pcfg.max_spec_verify_rows = 32;
    rt.init_batch_pool(pcfg);
    SEPPIA_TEST_CHECK(rt.batch_spec().supports_batch_trees);
    SEPPIA_TEST_EQ(rt.batch_spec().branch_mode, models::BranchMode::checkpointed);
    SEPPIA_TEST_CHECK(rt.batch_spec().checkpoint_slots > 0);

    std::vector<int32_t> pages0(36);
    std::vector<int32_t> pages1(36);
    for (int i = 0; i < 36; ++i) {
        pages0[static_cast<std::size_t>(i)] = i;
        pages1[static_cast<std::size_t>(i)] = 36 + i;
    }
    rt.set_slot_pages(0, pages0);
    rt.set_slot_pages(1, pages1);

    constexpr int k_prompt_len = 384;
    std::vector<int32_t> prompt(k_prompt_len);
    for (int i = 0; i < k_prompt_len; ++i) {
        prompt[static_cast<std::size_t>(i)] = (i * 17 + 9) % rt.vocab_size();
    }
    models::PrefillRequest preq{};
    preq.tokens = prompt;
    preq.slot_id = 0;
    preq.page_ids = pages0;
    const auto pres = rt.prefill(preq);
    SEPPIA_TEST_EQ(pres.processed_tokens, k_prompt_len);

    std::vector<float> first_logits(static_cast<std::size_t>(rt.vocab_size()));
    rt.copy_logits_to_host(pres.last_logits_dev, first_logits);
    const int32_t anchor = argmax_host(first_logits);

    const models::SlotRef slot0{0, models::SlotKind::active};
    const models::SlotRef slot1{1, models::SlotKind::active};
    const models::SlotRef ckpt0{0, models::SlotKind::checkpoint};
    rt.copy_slot(ckpt0, slot0);
    rt.copy_kv_pages(pages1, pages0);
    rt.copy_slot(slot1, ckpt0);

    models::SlotSampling greedy{};
    greedy.params.temperature = 0.0f;
    auto step_plain = [&](int slot_id, int32_t tok, int seq_pos) -> int32_t {
        models::SlotInput si{};
        si.slot_id = slot_id;
        si.token_id = tok;
        si.seq_tokens = seq_pos;
        si.offset_rows = 0;
        si.draft_tokens = 0;
        models::BatchRequest breq{};
        breq.bucket_slots = 1;
        breq.active_slots = 1;
        breq.total_rows = 1;
        breq.slots = std::span<const models::SlotInput>(&si, 1);
        breq.sampling = std::span<const models::SlotSampling>(&greedy, 1);
        const auto res = rt.step_batch(breq);
        SEPPIA_TEST_EQ(res.slot_accepted_tokens[0], 1);
        return res.sampled_tokens[0];
    };

    constexpr int k_tail_steps = 20;
    std::vector<int32_t> ref_tokens;
    ref_tokens.reserve(3 + k_tail_steps);
    int32_t cur_tok = anchor;
    int cur_pos = k_prompt_len;
    for (int step = 0; step < 3 + k_tail_steps; ++step) {
        const int32_t nxt = step_plain(0, cur_tok, cur_pos);
        ref_tokens.push_back(nxt);
        cur_tok = nxt;
        ++cur_pos;
    }

    kernels::TreeSpec ts{};
    ts.num_nodes = 4;
    ts.max_depth = 2;
    ts.parent[0] = -1;
    ts.parent[1] = 0;
    ts.parent[2] = 0;
    ts.parent[3] = 2;
    ts.depth[0] = 0;
    ts.depth[1] = 1;
    ts.depth[2] = 1;
    ts.depth[3] = 2;
    ts.attn_mask[0] = 0b0001ULL;
    ts.attn_mask[1] = 0b0011ULL;
    ts.attn_mask[2] = 0b0101ULL;
    ts.attn_mask[3] = 0b1101ULL;
    ts.child_mask[0] = 0b0110ULL;
    ts.child_mask[1] = 0ULL;
    ts.child_mask[2] = 0b1000ULL;
    ts.child_mask[3] = 0ULL;
    ts.tokens[0] = anchor;
    ts.tokens[1] = (ref_tokens[0] + 1) % rt.vocab_size();
    ts.tokens[2] = ref_tokens[0];
    ts.tokens[3] = ref_tokens[1];

    models::SlotInput tree_si{};
    tree_si.slot_id = 1;
    tree_si.token_id = anchor;
    tree_si.seq_tokens = k_prompt_len;
    tree_si.offset_rows = 0;
    tree_si.draft_tokens = 3;
    models::BatchRequest tree_req{};
    tree_req.bucket_slots = 1;
    tree_req.verify_bucket_rows = 4;
    tree_req.active_slots = 1;
    tree_req.total_rows = 4;
    tree_req.slots = std::span<const models::SlotInput>(&tree_si, 1);
    tree_req.sampling = std::span<const models::SlotSampling>(&greedy, 1);
    tree_req.slot_trees = std::span<const kernels::TreeSpec>(&ts, 1);
    const auto tree_res = rt.step_batch(tree_req);
    SEPPIA_TEST_EQ(tree_res.slot_accepted_tokens[0], 3);
    SEPPIA_TEST_EQ(tree_res.slot_tree_commits[0].count, 3);
    SEPPIA_TEST_EQ(tree_res.slot_tree_commits[0].path[0], 0);
    SEPPIA_TEST_EQ(tree_res.slot_tree_commits[0].path[1], 2);
    SEPPIA_TEST_EQ(tree_res.slot_tree_commits[0].path[2], 3);
    SEPPIA_TEST_EQ(tree_res.sampled_tokens[0], ref_tokens[0]);
    SEPPIA_TEST_EQ(tree_res.sampled_tokens[1], ref_tokens[1]);
    SEPPIA_TEST_EQ(tree_res.sampled_tokens[2], ref_tokens[2]);

    int32_t tree_cur = ref_tokens[2];
    int tree_pos = k_prompt_len + 3;
    for (int step = 0; step < k_tail_steps; ++step) {
        const int32_t got = step_plain(1, tree_cur, tree_pos);
        SEPPIA_TEST_EQ(got, ref_tokens[static_cast<std::size_t>(3 + step)]);
        tree_cur = got;
        ++tree_pos;
    }

    constexpr int k_solo_gen = 40;
    rt.reset_slot(0);
    rt.set_slot_pages(0, pages0);
    const auto pres_solo_spec = rt.prefill(preq);
    WideProbeDrafter drafter(rt.vocab_size());
    Sampling spec_sampling{};
    spec_sampling.temperature = 0.0f;
    std::vector<int32_t> solo_spec;
    solo_spec.reserve(k_solo_gen);
    (void)rt.run_spec_decode(
        pres_solo_spec.last_logits_dev, k_prompt_len, k_solo_gen, spec_sampling, {}, drafter,
        [&](std::span<const int32_t> emitted) {
            solo_spec.insert(solo_spec.end(), emitted.begin(), emitted.end());
            return true;
        },
        {}, prompt);
    SEPPIA_TEST_EQ(drafter.wide_probe_calls(), 0);
    SEPPIA_TEST_EQ(drafter.wide_rounds(), 0);
    SEPPIA_TEST_EQ(solo_spec.size(), static_cast<std::size_t>(k_solo_gen));

    std::vector<float> spec_tail_logits(static_cast<std::size_t>(rt.vocab_size()));
    const float* spec_tail_dev =
        rt.decode_logits(solo_spec.back(), k_prompt_len + k_solo_gen - 1);
    rt.copy_logits_to_host(spec_tail_dev, spec_tail_logits);

    rt.reset_slot(0);
    rt.set_slot_pages(0, pages0);
    const auto pres_solo_ref = rt.prefill(preq);
    std::vector<float> solo_logits(static_cast<std::size_t>(rt.vocab_size()));
    rt.copy_logits_to_host(pres_solo_ref.last_logits_dev, solo_logits);
    SEPPIA_TEST_EQ(solo_spec[0], argmax_host(solo_logits));

    constexpr float k_clear_margin = 0.15f;
    int clear_margin_steps = 0;
    for (int i = 1; i < k_solo_gen; ++i) {
        const float* ldev = rt.decode_logits(solo_spec[static_cast<std::size_t>(i - 1)],
                                             k_prompt_len + i - 1);
        rt.copy_logits_to_host(ldev, solo_logits);
        int top0 = 0;
        int top1 = 1;
        if (solo_logits[1] > solo_logits[0]) std::swap(top0, top1);
        for (int k = 2; k < rt.vocab_size(); ++k) {
            if (solo_logits[static_cast<std::size_t>(k)] >
                solo_logits[static_cast<std::size_t>(top0)]) {
                top1 = top0;
                top0 = k;
            } else if (solo_logits[static_cast<std::size_t>(k)] >
                       solo_logits[static_cast<std::size_t>(top1)]) {
                top1 = k;
            }
        }
        const int32_t got = solo_spec[static_cast<std::size_t>(i)];
        const float top0_val = solo_logits[static_cast<std::size_t>(top0)];
        const float margin = top0_val - solo_logits[static_cast<std::size_t>(top1)];
        const float gap = top0_val - solo_logits[static_cast<std::size_t>(got)];
        SEPPIA_TEST_CHECK(std::isfinite(gap) && gap <= k_clear_margin);
        if (margin > k_clear_margin) {
            ++clear_margin_steps;
            SEPPIA_TEST_EQ(got, top0);
        }
    }
    SEPPIA_TEST_CHECK(clear_margin_steps >= 15);

    std::vector<float> ref_tail_logits(static_cast<std::size_t>(rt.vocab_size()));
    const float* ref_tail_dev =
        rt.decode_logits(solo_spec.back(), k_prompt_len + k_solo_gen - 1);
    rt.copy_logits_to_host(ref_tail_dev, ref_tail_logits);
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double spec_sq = 0.0;
    double dot = 0.0;
    double max_abs = 0.0;
    for (int k = 0; k < rt.vocab_size(); ++k) {
        const double a = static_cast<double>(ref_tail_logits[static_cast<std::size_t>(k)]);
        const double b = static_cast<double>(spec_tail_logits[static_cast<std::size_t>(k)]);
        const double d = a - b;
        diff_sq += d * d;
        ref_sq += a * a;
        spec_sq += b * b;
        dot += a * b;
        max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
    const double cos = dot / std::sqrt(std::max(ref_sq * spec_sq, 1e-24));
    SEPPIA_TEST_CHECK(std::isfinite(rel_l2) && rel_l2 < 0.03);
    SEPPIA_TEST_CHECK(std::isfinite(cos) && cos >= 0.9995);
    SEPPIA_TEST_CHECK(std::isfinite(max_abs) && max_abs < 0.10);
}

}  // namespace

int main() {
    if (seppia::test::skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("muse_glimmer_step_graph_and_swa_lifecycle", [] {
        test_step_graph_key_and_io();
        test_swa_lifecycle_and_graph_replay();
        test_checkpoint_reuse_prefill_parity_and_warm_graphs();
        test_sealed_kv_batch_tree_and_solo_wide_safety();
    });
}
