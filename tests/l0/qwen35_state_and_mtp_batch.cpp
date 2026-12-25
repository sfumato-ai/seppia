#include "gguf_writer.h"
#include "l0_common.h"

#include "core/cuda_check.h"
#include "models/qwen35/internal.h"
#include "models/qwen35/mtp.h"
#include "seppia/gpu.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q35 = seppia::models::qwen35;

namespace {

ModelConfig make_tiny_qwen35_config() {
    ModelConfig m = ModelConfig::qwen35_35b_a3b();
    m.num_layers = 2;
    m.full_attn_interval = 2;
    m.hidden = 256;
    m.q_heads = 8;
    m.kv_heads = 2;
    m.head_dim = 256;
    m.gdn_k_heads = 2;
    m.gdn_v_heads = 4;
    m.gdn_head_dim = 128;
    m.gdn_conv_k = 4;
    m.experts = 8;
    m.top_k = 2;
    m.inter_size = 128;
    m.shared_inter_size = 128;
    m.vocab_size = 1024;
    m.rotary_dim = 64;
    m.num_nextn_predict_layers = 1;
    m.has_mtp = true;
    return m;
}

void write_tiny_qwen35_mtp_gguf(const std::filesystem::path& path, const ModelConfig& m) {
    test::GgufWriter w;
    w.header(0, 22);
    w.kv_str("general.architecture", "qwen35moe");
    w.kv_u32("qwen35moe.embedding_length", static_cast<uint32_t>(m.hidden));
    w.kv_u32("qwen35moe.block_count", static_cast<uint32_t>(m.num_layers + 1));
    w.kv_u32("qwen35moe.attention.head_count", static_cast<uint32_t>(m.q_heads));
    w.kv_u32("qwen35moe.attention.head_count_kv", static_cast<uint32_t>(m.kv_heads));
    w.kv_u32("qwen35moe.attention.key_length", static_cast<uint32_t>(m.head_dim));
    w.kv_u32("qwen35moe.expert_feed_forward_length", static_cast<uint32_t>(m.inter_size));
    w.kv_u32("qwen35moe.expert_shared_feed_forward_length",
             static_cast<uint32_t>(m.shared_inter_size));
    w.kv_u32("qwen35moe.expert_count", static_cast<uint32_t>(m.experts));
    w.kv_u32("qwen35moe.expert_used_count", static_cast<uint32_t>(m.top_k));
    w.kv_u32("qwen35moe.vocab_size", static_cast<uint32_t>(m.vocab_size));
    w.kv_u32("qwen35moe.rope.dimension_count", static_cast<uint32_t>(m.rotary_dim));
    w.kv_f32("qwen35moe.rope.freq_base", m.rope_theta);
    w.kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", m.rms_norm_eps);
    w.kv_u32("qwen35moe.full_attention_interval", static_cast<uint32_t>(m.full_attn_interval));
    w.kv_u32("qwen35moe.ssm.group_count", static_cast<uint32_t>(m.gdn_k_heads));
    w.kv_u32("qwen35moe.ssm.time_step_rank", static_cast<uint32_t>(m.gdn_v_heads));
    w.kv_u32("qwen35moe.ssm.state_size", static_cast<uint32_t>(m.gdn_head_dim));
    w.kv_u32("qwen35moe.ssm.conv_kernel", static_cast<uint32_t>(m.gdn_conv_k));
    w.kv_u32("qwen35moe.nextn_predict_layers", 1u);
    w.kv_u32("qwen35moe.context_length", 4096u);
    w.kv_u32("tokenizer.ggml.eos_token_id", 2u);

    uint64_t seed = 0x3517CC1B727220A9ULL;
    const uint64_t H = static_cast<uint64_t>(m.hidden);
    const uint64_t V = static_cast<uint64_t>(m.vocab_size);
    const uint64_t QH = static_cast<uint64_t>(m.q_heads);
    const uint64_t KVH = static_cast<uint64_t>(m.kv_heads);
    const uint64_t D = static_cast<uint64_t>(m.head_dim);
    const uint64_t E = static_cast<uint64_t>(m.experts);
    const uint64_t MI = static_cast<uint64_t>(m.inter_size);
    const uint64_t SI = static_cast<uint64_t>(m.shared_inter_size);
    const uint64_t GDN_QKV =
        static_cast<uint64_t>(2 * m.gdn_k_heads + m.gdn_v_heads) * static_cast<uint64_t>(m.gdn_head_dim);
    const uint64_t GDN_VAL = static_cast<uint64_t>(m.gdn_v_heads * m.gdn_head_dim);
    const uint64_t GDN_VH = static_cast<uint64_t>(m.gdn_v_heads);
    const uint64_t GDN_HD = static_cast<uint64_t>(m.gdn_head_dim);
    const uint64_t GDN_CK = static_cast<uint64_t>(m.gdn_conv_k);

    w.add_det_bf16_tensor("token_embd.weight", {H, V}, seed, 0.15f);
    w.add_det_f32_tensor("output_norm.weight", {H}, seed, 0.1f, 1.0f);
    w.add_det_bf16_tensor("output.weight", {H, V}, seed, 0.15f);

    auto add_moe = [&](const std::string& gp) {
        w.add_det_bf16_tensor(gp + "ffn_gate_inp.weight", {H, E}, seed, 0.08f);
        w.add_det_bf16_tensor(gp + "ffn_gate_exps.weight", {H, MI, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_exps.weight", {H, MI, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_exps.weight", {MI, H, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_shexp.weight", {H, SI}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_shexp.weight", {H, SI}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_shexp.weight", {SI, H}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_inp_shexp.weight", {H, 1}, seed, 0.04f);
    };

    {
        const std::string gp = "blk.0.";
        w.add_det_f32_tensor(gp + "attn_norm.weight", {H}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "post_attention_norm.weight", {H}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "attn_qkv.weight", {H, GDN_QKV}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "attn_gate.weight", {H, GDN_VAL}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ssm_beta.weight", {H, GDN_VH}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ssm_alpha.weight", {H, GDN_VH}, seed, 0.04f);
        w.add_det_f32_tensor(gp + "ssm_conv1d.weight", {GDN_CK, GDN_QKV}, seed, 0.05f);
        w.add_det_f32_tensor(gp + "ssm_a", {GDN_VH}, seed, 0.1f, -0.5f);
        w.add_det_f32_tensor(gp + "ssm_dt.bias", {GDN_VH}, seed, 0.05f);
        w.add_det_f32_tensor(gp + "ssm_norm.weight", {GDN_HD}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "ssm_out.weight", {GDN_VAL, H}, seed, 0.04f);
        add_moe(gp);
    }

    auto add_full = [&](int il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        w.add_det_f32_tensor(gp + "attn_norm.weight", {H}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "post_attention_norm.weight", {H}, seed, 0.1f, 1.0f);
        const uint64_t total_qkv = QH * D * 2 + 2 * KVH * D;
        w.add_det_bf16_tensor(gp + "attn_qkv.weight", {H, total_qkv}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "attn_output.weight", {QH * D, H}, seed, 0.04f);
        w.add_det_f32_tensor(gp + "attn_q_norm.weight", {D}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "attn_k_norm.weight", {D}, seed, 0.1f, 1.0f);
        add_moe(gp);
    };

    add_full(1);

    {
        const std::string gp = "blk.2.";
        w.add_det_f32_tensor(gp + "nextn.enorm.weight", {H}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "nextn.hnorm.weight", {H}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "nextn.eh_proj.weight", {2 * H, H}, seed, 0.04f);
        w.add_det_f32_tensor(gp + "nextn.shared_head_norm.weight", {H}, seed, 0.1f, 1.0f);
        add_full(2);
    }

    w.emit_tensors(32);
    w.write_to(path);
}

void test_step_graph_key_distinctness() {
    q35::StepGraphKey base{};
    base.bucket_rows = 4;
    base.head_kind = q35::StepHeadKind::dense_logits;
    base.mode = q35::StepKind::linear_decode;
    base.bucket_slots = 2;

    const std::array<uint8_t, 7> flags = {
        q35::k_step_flag_paged,
        q35::k_step_flag_cvec_steer,
        q35::k_step_flag_has_modifiers,
        q35::k_step_flag_has_bitmask,
        q35::k_step_flag_batch_tree,
        q35::k_step_flag_draft_ctx_proj,
        q35::k_step_flag_solo_tree,
    };
    for (std::size_t i = 0; i < flags.size(); ++i) {
        q35::StepGraphKey ki = base;
        ki.flags = flags[i];
        SEPPIA_TEST_CHECK(!(ki == base));
        for (std::size_t j = i + 1; j < flags.size(); ++j) {
            q35::StepGraphKey kj = base;
            kj.flags = flags[j];
            SEPPIA_TEST_CHECK(!(ki == kj));
        }
    }
    std::printf("PASS qwen35 StepGraphKey flag distinctness\n");
}

void run_qwen35_runtime_pack_pages_and_mtp_batch(const GpuContext& ctx,
                                                  const std::filesystem::path& gguf_path,
                                                  const ModelConfig& m) {
    models::RuntimeConfig rcfg{};
    rcfg.model_path = gguf_path;
    rcfg.model = m;
    rcfg.facts = ctx.facts;
    rcfg.profile.precision.dense = weights::DenseFormat::bf16;
    rcfg.profile.precision.kv = kv::Format::bf16;
    rcfg.profile.precision.paths = ctx.paths;
    rcfg.profile.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 256};
    rcfg.profile.prefill_chunk_tokens = 64;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = false;

    q35::Qwen35Runtime rt(rcfg, edit::Plan{});
    models::PoolConfig pool{};
    pool.max_slots = 4;
    pool.reserved_kv_pages = 32;
    pool.initial_kv_pages = 32;
    pool.checkpoint_slots = 4;
    pool.max_spec_verify_rows = 16;
    rt.init_batch_pool(pool);

    const std::vector<int32_t> prompt0 = {5, 17, 42, 99, 13, 27, 88, 101, 12, 34, 56, 78,
                                          9, 18, 29, 31};
    const std::array<int32_t, 2> bt0 = {0, 1};
    const std::array<int32_t, 2> bt1 = {2, 3};

    rt.reset_slot(0);
    rt.set_slot_pages(0, bt0);
    const models::PrefillResult p0 = rt.prefill(models::PrefillRequest{
        .tokens = prompt0,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = bt0,
        .wants_logits = true,
    });
    std::vector<float> logits_orig(static_cast<std::size_t>(m.vocab_size), 0.0f);
    rt.copy_logits_to_host(p0.last_logits_dev, logits_orig);
    for (float v : logits_orig) SEPPIA_TEST_CHECK(std::isfinite(v));

    constexpr std::size_t k_pack_cap = std::size_t{4} << 20;
    DeviceArray<uint8_t> d_packed(k_pack_cap);
    const models::SlotRef slot0{0, models::SlotKind::active};
    const models::SlotRef slot1{1, models::SlotKind::active};
    rt.prepare_page_transfer(rt.stream(), slot0);
    cuda::PackPlan pack_plan;
    SEPPIA_TEST_CHECK(rt.describe_page_segments(bt0, slot0, pack_plan));
    cuda::DmaBatch dma;
    const std::size_t packed_bytes =
        cuda::pack_segments_window(dma, pack_plan.segments, d_packed.get(), k_pack_cap, 0,
                                   rt.stream());
    SEPPIA_TEST_CHECK(packed_bytes > 0 && packed_bytes <= k_pack_cap);

    rt.reset_slot(1);
    rt.set_slot_pages(1, bt1);
    rt.prepare_page_transfer(rt.stream(), slot1);
    cuda::PackPlan unpack_plan;
    SEPPIA_TEST_CHECK(rt.describe_page_segments(bt1, slot1, unpack_plan));
    cuda::unpack_segments_window(dma, unpack_plan.segments, d_packed.get(), packed_bytes, 0,
                                 rt.stream());
    rt.finalize_page_unpack(rt.stream(), slot1);

    const std::vector<int32_t> next_tok = {77};
    const models::PrefillResult r0 = rt.prefill(models::PrefillRequest{
        .tokens = next_tok,
        .start_pos = static_cast<int>(prompt0.size()),
        .slot_id = 0,
        .page_ids = bt0,
        .wants_logits = true,
    });
    std::vector<float> logits_s0(static_cast<std::size_t>(m.vocab_size), 0.0f);
    rt.copy_logits_to_host(r0.last_logits_dev, logits_s0);

    const models::PrefillResult r1 = rt.prefill(models::PrefillRequest{
        .tokens = next_tok,
        .start_pos = static_cast<int>(prompt0.size()),
        .slot_id = 1,
        .page_ids = bt1,
        .wants_logits = true,
    });
    std::vector<float> logits_s1(static_cast<std::size_t>(m.vocab_size), 0.0f);
    rt.copy_logits_to_host(r1.last_logits_dev, logits_s1);

    double max_diff = 0.0;
    for (int v = 0; v < m.vocab_size; ++v) {
        max_diff = std::max(
            max_diff, std::fabs(static_cast<double>(logits_s0[static_cast<std::size_t>(v)]) -
                                static_cast<double>(logits_s1[static_cast<std::size_t>(v)])));
    }
    SEPPIA_TEST_CHECK(max_diff < 1e-4);
    std::printf("PASS qwen35 pack_pages/unpack_pages GDN+KV roundtrip (max_diff=%.2e)\n", max_diff);

    draft::Settings dset{};
    dset.max_tokens = 2;
    q35::MtpDrafter mtp(rt, dset, 64);

    const int hidden = m.hidden;
    std::vector<uint16_t> h_taps(prompt0.size() * static_cast<std::size_t>(hidden));
    for (std::size_t i = 0; i < h_taps.size(); ++i) {
        h_taps[i] = f32_to_bf16(0.05f * static_cast<float>((i % 19) - 9));
    }
    DeviceArray<uint16_t> d_taps(h_taps);

    mtp.note_prompt(prompt0, d_taps.get(), 0, rt.stream());
    const draft::Proposal pre_init = mtp.propose(77, 16, 0.0f, 0ULL, rt.stream());
    SEPPIA_TEST_CHECK(pre_init.tokens_dev != nullptr);
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));

    const draft::SlotCaps caps = mtp.slot_caps();
    SEPPIA_TEST_CHECK(caps.max_neural_slots >= 4);
    mtp.init_slots(4, 0, rt.stream());

    for (int s = 0; s < 4; ++s) mtp.reset_slot(s, rt.stream());
    mtp.observe_slot(1, 0, prompt0, d_taps.get(), rt.stream());
    mtp.observe_slot(0, 0, prompt0, d_taps.get(), rt.stream());
    mtp.observe_slot(2, 0, prompt0, d_taps.get(), rt.stream());
    mtp.observe_slot(3, 0, prompt0, d_taps.get(), rt.stream());

    const std::array<draft::ProposeSlot, 4> preqs = {{
        {.slot_id = 0, .anchor_token_id = 77, .token_pos = 16, .max_draft_tokens = 2},
        {.slot_id = 1, .anchor_token_id = 77, .token_pos = 16, .max_draft_tokens = 2},
        {.slot_id = 2, .anchor_token_id = 77, .token_pos = 16, .max_draft_tokens = 2},
        {.slot_id = 3, .anchor_token_id = 77, .token_pos = 16, .max_draft_tokens = 2},
    }};
    std::array<int32_t, 8> d_toks{};
    std::array<float, 8> d_confs{};
    std::array<int32_t, 4> d_cnts{};
    mtp.propose_slots(draft::Source::neural, preqs, d_toks, d_confs, d_cnts, 2, rt.stream());
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    for (int s = 0; s < 4; ++s) {
        SEPPIA_TEST_EQ(d_cnts[static_cast<std::size_t>(s)], 2);
        SEPPIA_TEST_EQ(d_toks[static_cast<std::size_t>(s) * 2], d_toks[0]);
        SEPPIA_TEST_EQ(d_toks[static_cast<std::size_t>(s) * 2 + 1], d_toks[1]);
    }

    mtp.reset(rt.stream());
    mtp.note_prompt(prompt0, d_taps.get(), 0, rt.stream());
    mtp.save_checkpoint(rt.stream());
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    const std::vector<int32_t> saved_ctx(mtp.context_tokens().begin(), mtp.context_tokens().end());
    SEPPIA_TEST_EQ(saved_ctx.size(), std::size_t{2});
    const auto r_spans = mtp.checkpoint_read_spans();
    SEPPIA_TEST_CHECK(r_spans.size() >= 3u);
    std::vector<std::vector<std::byte>> host_ckpt;
    for (const ConstDeviceSpan& sp : r_spans) {
        const std::size_t n_bytes = sp.packed_bytes();
        std::vector<std::byte> buf(n_bytes);
        if (n_bytes > 0) {
            CUDA_CHECK(cudaMemcpy2DAsync(buf.data(), sp.row_bytes, sp.ptr,
                                         sp.effective_stride_bytes(), sp.row_bytes, sp.rows,
                                         cudaMemcpyDeviceToHost, rt.stream()));
        }
        host_ckpt.push_back(std::move(buf));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));

    mtp.reset(rt.stream());
    const auto w_spans = mtp.checkpoint_write_spans();
    SEPPIA_TEST_EQ(w_spans.size(), host_ckpt.size());
    for (std::size_t i = 0; i < w_spans.size(); ++i) {
        const std::size_t n_bytes = w_spans[i].packed_bytes();
        if (n_bytes > 0) {
            CUDA_CHECK(cudaMemcpy2DAsync(w_spans[i].ptr, w_spans[i].effective_stride_bytes(),
                                         host_ckpt[i].data(), w_spans[i].row_bytes,
                                         w_spans[i].row_bytes, w_spans[i].rows,
                                         cudaMemcpyHostToDevice, rt.stream()));
        }
    }
    SEPPIA_TEST_CHECK(mtp.adopt_checkpoint(saved_ctx, rt.stream()));
    mtp.restore_checkpoint(rt.stream());
    const draft::Proposal p_graph = mtp.propose(77, 16, 0.0f, 0ULL, rt.stream());
    SEPPIA_TEST_CHECK(p_graph.tokens_dev != nullptr);
    std::array<int32_t, 2> after_ckpt_toks{};
    CUDA_CHECK(cudaMemcpyAsync(after_ckpt_toks.data(), p_graph.tokens_dev,
                               after_ckpt_toks.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, rt.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    SEPPIA_TEST_EQ(after_ckpt_toks[0], d_toks[0]);
    SEPPIA_TEST_EQ(after_ckpt_toks[1], d_toks[1]);

    rt.clear_caches();
    mtp.clear_caches();
    const draft::Proposal p_after_clear = mtp.propose(77, 16, 0.0f, 0ULL, rt.stream());
    SEPPIA_TEST_CHECK(p_after_clear.tokens_dev != nullptr);
    std::array<int32_t, 2> after_clear_toks{};
    CUDA_CHECK(cudaMemcpyAsync(after_clear_toks.data(), p_after_clear.tokens_dev,
                               after_clear_toks.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, rt.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    SEPPIA_TEST_EQ(after_clear_toks[0], d_toks[0]);
    SEPPIA_TEST_EQ(after_clear_toks[1], d_toks[1]);
    std::printf("PASS qwen35 MtpDrafter C=4 realloc, checkpoint & graph replay roundtrip\n");
}

class MockDenseTreeDrafter final : public draft::Drafter {
  public:
    MockDenseTreeDrafter(std::vector<int32_t> target_seq, int vocab_size, bool branching = false)
        : target_seq_(std::move(target_seq)),
          vocab_size_(vocab_size),
          branching_(branching),
          dev_tree_(sizeof(kernels::TreeSpec)) {}

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 7; }
    int max_verify_nodes() const noexcept override { return 8; }
    uint64_t fingerprint_hash() const noexcept override { return 0xD35E70EE1234ULL; }
    bool supports_tree_mode() const noexcept override { return true; }

    draft::Proposal proposal_buffers() const noexcept override {
        draft::Proposal p{};
        p.max_tokens = 7;
        p.tree_spec_dev = dev_tree_.data();
        return p;
    }

    void reset(Stream) override { emitted_so_far_ = 0; }
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {
        emitted_so_far_ = 0;
    }

    draft::Proposal propose(int32_t anchor_token, int, float, uint64_t, Stream stream) override {
        emitted_so_far_ = 1;
        stage_tree(anchor_token, 1, stream);
        return proposal_buffers();
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens, const int32_t*,
                            const uint16_t*, int, float, uint64_t, Stream stream) override {
        emitted_so_far_ += static_cast<int>(verified_tokens.size());
        const int32_t anchor = verified_tokens.empty() ? 0 : verified_tokens.back();
        stage_tree(anchor, emitted_so_far_, stream);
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

  private:
    void stage_tree(int32_t anchor, int next_idx, Stream stream) {
        kernels::TreeSpec& ts = host_tree_;
        ts = {};
        ts.num_nodes = 8;
        ts.max_depth = 3;
        auto tok_at = [&](int offset) -> int32_t {
            const int idx = next_idx + offset;
            if (idx >= 0 && static_cast<std::size_t>(idx) < target_seq_.size()) {
                return target_seq_[static_cast<std::size_t>(idx)];
            }
            return (anchor + 17 + offset * 31) % vocab_size_;
        };
        auto decoy = [&](int seed) -> int32_t {
            int32_t v = (anchor + 97 + seed * 53) % vocab_size_;
            if (v == tok_at(0)) v = (v + 1) % vocab_size_;
            return v;
        };
        const std::array<int8_t, 8> parents =
            branching_ ? std::array<int8_t, 8>{-1, 0, 0, 1, 1, 2, 3, 4}
                       : std::array<int8_t, 8>{-1, 0, 1, 2, 3, 4, 5, 6};
        const std::array<int8_t, 8> depths =
            branching_ ? std::array<int8_t, 8>{0, 1, 1, 2, 2, 2, 3, 3}
                       : std::array<int8_t, 8>{0, 1, 2, 3, 4, 5, 6, 7};
        const std::array<int32_t, 8> toks =
            branching_ ? std::array<int32_t, 8>{anchor, tok_at(0), decoy(1), tok_at(1),
                                                decoy(2), decoy(3), tok_at(2), decoy(4)}
                       : std::array<int32_t, 8>{anchor, tok_at(0), tok_at(1), tok_at(2),
                                                decoy(1), decoy(2), decoy(3), decoy(4)};
        for (int i = 0; i < 8; ++i) {
            ts.parent[i] = parents[static_cast<std::size_t>(i)];
            ts.depth[i] = depths[static_cast<std::size_t>(i)];
            ts.tokens[i] = toks[static_cast<std::size_t>(i)];
            uint64_t mask = uint64_t{1} << i;
            int8_t p = ts.parent[i];
            while (p >= 0) {
                mask |= uint64_t{1} << p;
                p = ts.parent[p];
            }
            ts.attn_mask[i] = mask;
        }
        for (int i = 1; i < 8; ++i) {
            ts.child_mask[ts.parent[i]] |= uint64_t{1} << i;
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_tree_.data(), &ts, sizeof(ts), cudaMemcpyHostToDevice,
                                   static_cast<cudaStream_t>(stream)));
    }

    std::vector<int32_t> target_seq_;
    int vocab_size_ = 0;
    bool branching_ = false;
    int emitted_so_far_ = 0;
    kernels::TreeSpec host_tree_{};
    cuda::DeviceBuffer dev_tree_;
};

void test_qwen35_dense_head_tree_verify(const GpuContext& ctx) {
    test::TempDir tmp("seppia_l0_qwen35_dense_tree");
    const std::filesystem::path gguf_path = tmp.child("tiny_qwen35_dense_tree.gguf");
    const ModelConfig m = make_tiny_qwen35_config();
    write_tiny_qwen35_mtp_gguf(gguf_path, m);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = gguf_path;
    rcfg.model = m;
    rcfg.facts = ctx.facts;
    rcfg.profile.precision.dense = weights::DenseFormat::bf16;
    rcfg.profile.precision.kv = kv::Format::bf16;
    rcfg.profile.precision.paths = ctx.paths;
    rcfg.profile.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 256};
    rcfg.profile.prefill_chunk_tokens = 64;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = false;

    q35::Qwen35Runtime rt(rcfg, edit::Plan{});
    models::PoolConfig pool{};
    pool.max_slots = 2;
    pool.reserved_kv_pages = 16;
    pool.initial_kv_pages = 16;
    pool.checkpoint_slots = 1;
    pool.max_spec_verify_rows = 16;
    rt.init_batch_pool(pool);

    const std::vector<int32_t> prompt = {5, 17, 42, 99, 13, 27, 88, 101};
    const std::array<int32_t, 4> pages = {0, 1, 2, 3};
    constexpr int k_gen_tokens = 10;

    std::vector<int32_t> ref_tokens;
    ref_tokens.reserve(k_gen_tokens);
    rt.reset_slot(0);
    rt.set_slot_pages(0, pages);
    models::PrefillResult pr = rt.prefill(models::PrefillRequest{
        .tokens = prompt,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = pages,
        .wants_logits = true,
    });
    std::vector<float> logits(static_cast<std::size_t>(m.vocab_size), 0.0f);
    const float* cur_logits = pr.last_logits_dev;
    for (int step = 0; step < k_gen_tokens; ++step) {
        rt.copy_logits_to_host(cur_logits, logits);
        const int32_t best = static_cast<int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        ref_tokens.push_back(best);
        if (step + 1 < k_gen_tokens) {
            cur_logits = rt.decode_logits(best, static_cast<int>(prompt.size()) + step);
        }
    }

    rt.reset_slot(0);
    rt.set_slot_pages(0, pages);
    const models::PrefillResult pr_spec = rt.prefill(models::PrefillRequest{
        .tokens = prompt,
        .start_pos = 0,
        .slot_id = 0,
        .page_ids = pages,
        .wants_logits = true,
    });
    MockDenseTreeDrafter drafter(ref_tokens, m.vocab_size);
    Sampling greedy{};
    greedy.temperature = 0.0f;
    std::vector<int32_t> spec_tokens;
    const models::SpecStats stats = rt.run_spec_decode(
        pr_spec.last_logits_dev, static_cast<int>(prompt.size()), k_gen_tokens, greedy, {}, drafter,
        [&](std::span<const int32_t> toks) {
            spec_tokens.insert(spec_tokens.end(), toks.begin(), toks.end());
            return true;
        },
        CancelToken{}, prompt);
    SEPPIA_TEST_EQ(spec_tokens.size(), ref_tokens.size());
    for (std::size_t i = 0; i < ref_tokens.size(); ++i) {
        SEPPIA_TEST_EQ(spec_tokens[i], ref_tokens[i]);
    }
    SEPPIA_TEST_CHECK(stats.accepted_tokens > 0);

    {
        auto run_branching = [&](bool use_pruned) {
            models::RuntimeConfig cfg_b = rcfg;
            cfg_b.use_pruned_unembed = use_pruned;
            q35::Qwen35Runtime rt_b(cfg_b, edit::Plan{});
            rt_b.init_batch_pool(pool);
            rt_b.reset_slot(0);
            rt_b.set_slot_pages(0, pages);
            const models::PrefillResult pr_b = rt_b.prefill(models::PrefillRequest{
                .tokens = prompt,
                .start_pos = 0,
                .slot_id = 0,
                .page_ids = pages,
                .wants_logits = true,
            });
            MockDenseTreeDrafter drafter_b(ref_tokens, m.vocab_size, true);
            std::vector<int32_t> out;
            const models::SpecStats st_b = rt_b.run_spec_decode(
                pr_b.last_logits_dev, static_cast<int>(prompt.size()), k_gen_tokens, greedy, {},
                drafter_b,
                [&](std::span<const int32_t> toks) {
                    out.insert(out.end(), toks.begin(), toks.end());
                    return true;
                },
                CancelToken{}, prompt);
            SEPPIA_TEST_CHECK(st_b.accepted_tokens > 0);
            return out;
        };
        const std::vector<int32_t> branch_dense = run_branching(false);
        const std::vector<int32_t> branch_mega = run_branching(true);
        SEPPIA_TEST_EQ(branch_dense.size(), static_cast<std::size_t>(k_gen_tokens));
        SEPPIA_TEST_CHECK(branch_dense == branch_mega);
    }

    auto run_wide_topk = [&]() {
        rt.reset_slot(0);
        rt.set_slot_pages(0, pages);
        const models::PrefillResult pr_w = rt.prefill(models::PrefillRequest{
            .tokens = prompt,
            .start_pos = 0,
            .slot_id = 0,
            .page_ids = pages,
            .wants_logits = true,
        });
        MockDenseTreeDrafter drafter_w(ref_tokens, m.vocab_size);
        Sampling wide_sp{};
        wide_sp.temperature = 0.7f;
        wide_sp.top_k = 128;
        wide_sp.seed = 424242ULL;
        std::vector<int32_t> out;
        (void)rt.run_spec_decode(
            pr_w.last_logits_dev, static_cast<int>(prompt.size()), k_gen_tokens, wide_sp, {},
            drafter_w,
            [&](std::span<const int32_t> toks) {
                out.insert(out.end(), toks.begin(), toks.end());
                return true;
            },
            CancelToken{}, prompt);
        return out;
    };
    const std::vector<int32_t> wide_a = run_wide_topk();
    const std::vector<int32_t> wide_b = run_wide_topk();
    SEPPIA_TEST_EQ(wide_a.size(), static_cast<std::size_t>(k_gen_tokens));
    SEPPIA_TEST_CHECK(wide_a == wide_b);

    std::printf("PASS qwen35 dense-head tree verify (accepted=%d, bit-identical greedy & top_k=128)\n",
                stats.accepted_tokens);
}

void test_qwen35_runtime_pack_pages_and_mtp_batch(const GpuContext& ctx) {
    const ModelConfig m = make_tiny_qwen35_config();
    test::TempDir tmp("seppia_l0_qwen35_state_mtp");
    const std::filesystem::path gguf_path = tmp.child("tiny_qwen35_mtp.gguf");
    write_tiny_qwen35_mtp_gguf(gguf_path, m);

    run_qwen35_runtime_pack_pages_and_mtp_batch(ctx, gguf_path, m);
    CUDA_CHECK(cudaDeviceSynchronize());

    VramScope vram_scope;
    run_qwen35_runtime_pack_pages_and_mtp_batch(ctx, gguf_path, m);
    CUDA_CHECK(cudaDeviceSynchronize());
    vram_scope.check_clean("qwen35_state_and_mtp_batch");
    std::printf("PASS qwen35_state_and_mtp_batch (VramScope clean)\n");
}

void test_r6b_qwen35_unpaged_vmm_sealed_and_vision_failfast(const GpuContext& ctx) {
    const ModelConfig m = make_tiny_qwen35_config();
    test::TempDir tmp("seppia_l0_qwen35_r6b");
    const std::filesystem::path gguf_path = tmp.child("tiny_qwen35_r6b.gguf");
    write_tiny_qwen35_mtp_gguf(gguf_path, m);

    {
        models::RuntimeConfig cfg{};
        cfg.model_path = gguf_path;
        cfg.model = m;
        cfg.facts = ctx.facts;
        cfg.profile = gpu::pick(ctx.facts, gpu::Preset::auto_pick, {});
        cfg.profile.precision.kv = kv::Format::bf16;
        cfg.max_ctx_tokens = 256;
        cfg.vision_mode = gpu::VisionMode::resident;
        cfg.is_vision_explicit = true;
        bool threw = false;
        try {
            q35::Qwen35Runtime rt_vis(cfg, {});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }

    {
        models::RuntimeConfig cfg{};
        cfg.model_path = gguf_path;
        cfg.model = m;
        cfg.facts = ctx.facts;
        cfg.profile = gpu::pick(ctx.facts, gpu::Preset::auto_pick, {});
        cfg.profile.precision.kv = kv::Format::bf16;
        cfg.max_ctx_tokens = 256;
        cfg.kv_grow = true;
        cfg.vision_mode = gpu::VisionMode::off;
        cfg.use_cuda_graphs = true;
        q35::Qwen35Runtime rt(cfg, {});

        models::PoolConfig pcfg{};
        pcfg.max_slots = 1;
        pcfg.reserved_kv_pages = 16;
        pcfg.initial_kv_pages = 2;
        pcfg.checkpoint_slots = 1;
        pcfg.max_spec_verify_rows = 8;
        rt.init_batch_pool(pcfg);
        SEPPIA_TEST_EQ(rt.batch_spec().mapped_kv_pages, 2);

        std::vector<int32_t> prompt(64, 13);
        models::PrefillRequest pr{};
        pr.slot_id = 0;
        pr.tokens = prompt;
        pr.wants_logits = true;
        const models::PrefillResult res = rt.prefill(pr, nullptr);
        SEPPIA_TEST_CHECK(res.last_logits_dev != nullptr);
        SEPPIA_TEST_CHECK(rt.batch_spec().mapped_kv_pages >= 4);

        const std::array<int32_t, 1> tok{19};
        rt.set_inputs(tok, 64);
        const float* logits_dev = rt.run_step(1);
        SEPPIA_TEST_CHECK(logits_dev != nullptr);
        std::vector<float> logits(static_cast<std::size_t>(m.vocab_size));
        rt.copy_logits_to_host(logits_dev, logits);
        for (float v : logits) SEPPIA_TEST_CHECK(std::isfinite(v));

        rt.set_inputs(tok, 65);
        rt.run_greedy_step1();
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    }

    {
        ModelConfig m_full = m;
        m_full.num_layers = 1;
        m_full.full_attn_interval = 1;
        const std::filesystem::path seal_gguf = tmp.child("tiny_qwen35_full_only.gguf");
        {
            test::GgufWriter w;
            w.header(19, 18);
            w.kv_str("general.architecture", "qwen35moe");
            w.kv_u32("qwen35moe.embedding_length", static_cast<uint32_t>(m_full.hidden));
            w.kv_u32("qwen35moe.block_count", 1u);
            w.kv_u32("qwen35moe.attention.head_count", static_cast<uint32_t>(m_full.q_heads));
            w.kv_u32("qwen35moe.attention.head_count_kv", static_cast<uint32_t>(m_full.kv_heads));
            w.kv_u32("qwen35moe.attention.key_length", static_cast<uint32_t>(m_full.head_dim));
            w.kv_u32("qwen35moe.expert_feed_forward_length", static_cast<uint32_t>(m_full.inter_size));
            w.kv_u32("qwen35moe.expert_shared_feed_forward_length",
                     static_cast<uint32_t>(m_full.shared_inter_size));
            w.kv_u32("qwen35moe.expert_count", static_cast<uint32_t>(m_full.experts));
            w.kv_u32("qwen35moe.expert_used_count", static_cast<uint32_t>(m_full.top_k));
            w.kv_u32("qwen35moe.vocab_size", static_cast<uint32_t>(m_full.vocab_size));
            w.kv_u32("qwen35moe.rope.dimension_count", static_cast<uint32_t>(m_full.rotary_dim));
            w.kv_f32("qwen35moe.rope.freq_base", m_full.rope_theta);
            w.kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", m_full.rms_norm_eps);
            w.kv_u32("qwen35moe.full_attention_interval", 1u);
            w.kv_u32("qwen35moe.nextn_predict_layers", 0u);
            w.kv_u32("qwen35moe.context_length", 4096u);
            w.kv_u32("tokenizer.ggml.eos_token_id", 2u);
            uint64_t seed = 0x55AA11223344ULL;
            const uint64_t H = static_cast<uint64_t>(m_full.hidden);
            const uint64_t V = static_cast<uint64_t>(m_full.vocab_size);
            const uint64_t QH = static_cast<uint64_t>(m_full.q_heads);
            const uint64_t KVH = static_cast<uint64_t>(m_full.kv_heads);
            const uint64_t D = static_cast<uint64_t>(m_full.head_dim);
            const uint64_t E = static_cast<uint64_t>(m_full.experts);
            const uint64_t MI = static_cast<uint64_t>(m_full.inter_size);
            const uint64_t SI = static_cast<uint64_t>(m_full.shared_inter_size);
            w.add_det_bf16_tensor("token_embd.weight", {H, V}, seed, 0.1f);
            w.add_det_f32_tensor("output_norm.weight", {H}, seed, 0.1f, 1.0f);
            w.add_det_bf16_tensor("output.weight", {H, V}, seed, 0.1f);
            w.add_det_f32_tensor("blk.0.attn_norm.weight", {H}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor("blk.0.post_attention_norm.weight", {H}, seed, 0.1f, 1.0f);
            w.add_det_bf16_tensor("blk.0.attn_q.weight", {H, 2 * QH * D}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.attn_k.weight", {H, KVH * D}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.attn_v.weight", {H, KVH * D}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.attn_output.weight", {QH * D, H}, seed, 0.04f);
            w.add_det_f32_tensor("blk.0.attn_q_norm.weight", {D}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor("blk.0.attn_k_norm.weight", {D}, seed, 0.05f, 1.0f);
            w.add_det_bf16_tensor("blk.0.ffn_gate_inp.weight", {H, E}, seed, 0.05f);
            w.add_det_bf16_tensor("blk.0.ffn_gate_exps.weight", {H, MI, E}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.ffn_up_exps.weight", {H, MI, E}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.ffn_down_exps.weight", {MI, H, E}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.ffn_gate_shexp.weight", {H, SI}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.ffn_up_shexp.weight", {H, SI}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.ffn_down_shexp.weight", {SI, H}, seed, 0.04f);
            w.add_det_bf16_tensor("blk.0.ffn_gate_inp_shexp.weight", {H, 1}, seed, 0.04f);
            w.emit_tensors(32);
            w.write_to(seal_gguf);
        }
        models::RuntimeConfig cfg{};
        cfg.model_path = seal_gguf;
        cfg.model = m_full;
        cfg.facts = ctx.facts;
        cfg.profile = gpu::pick(ctx.facts, gpu::Preset::auto_pick, {});
        cfg.profile.precision.kv = kv::Format::seal4;
        cfg.max_ctx_tokens = 256;
        cfg.vision_mode = gpu::VisionMode::off;
        q35::Qwen35Runtime rt_seal(cfg, {});
        const models::BatchSpec bs = rt_seal.batch_spec();
        SEPPIA_TEST_EQ(bs.branch_mode, models::BranchMode::checkpointed);
        SEPPIA_TEST_CHECK(bs.checkpoint_slots > 0);
    }
    std::printf("PASS qwen35 R6b unpaged VMM grow, sealed checkpoint (num_gdn=0), vision fail-fast\n");
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("qwen35_state_and_mtp_batch", [] {
        GpuContext ctx;
        test_step_graph_key_distinctness();
        test_qwen35_dense_head_tree_verify(ctx);
        test_qwen35_runtime_pack_pages_and_mtp_batch(ctx);
        test_r6b_qwen35_unpaged_vmm_sealed_and_vision_failfast(ctx);
        ctx.sync();
    });
}
