#include "gguf_writer.h"
#include "l0_harness.h"

#include "cuda/check.h"
#include "core/perf.h"
#include "spec/window.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"
#include "seppia/gpu.h"
#include "mem/layout.h"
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
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;

namespace {

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove(path, ec);
    }
};

ModelConfig make_tiny_qwen4_config() {
    ModelConfig m = ModelConfig::qwen4_35b_a3b();
    m.num_layers = 1;
    m.full_attn_interval = 1;
    m.hidden = 256;
    m.q_heads = 16;
    m.kv_heads = 2;
    m.head_dim = 256;
    m.indexer_q_heads = 4;
    m.indexer_kv_heads = 1;
    m.indexer_head_dim = 64;
    m.experts = 8;
    m.top_k = 2;
    m.inter_size = 128;
    m.shared_inter_size = 128;
    m.vocab_size = 1024;
    m.hc_count = 4;
    m.hc_lowrank = 64;
    m.rotary_dim = 64;
    m.ple_layer_idx = -1;
    m.ple_embed_dim = 0;
    m.ple_vocab_base = 0;
    m.num_nextn_predict_layers = 1;
    m.has_mtp = true;
    return m;
}

void write_tiny_qwen4_mtp_gguf(const std::filesystem::path& path, const ModelConfig& m,
                               bool q8_eh_proj = false) {
    test::GgufWriter w;
    w.header(0, 22);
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
    w.kv_u32("qwen4exp.indexer.head_count", static_cast<uint32_t>(m.indexer_q_heads));
    w.kv_u32("qwen4exp.indexer.head_count_kv", static_cast<uint32_t>(m.indexer_kv_heads));
    w.kv_u32("qwen4exp.indexer.key_length", static_cast<uint32_t>(m.indexer_head_dim));
    w.kv_u32("qwen4exp.nextn_predict_layers", 1u);
    w.kv_u32("qwen4exp.context_length", 4096u);

    uint64_t seed = 0x517CC1B727220A95ULL;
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

    auto add_hc = [&](const std::string& pfx, bool with_inject) {
        w.add_det_f32_tensor(pfx + "_norm.weight", {HD}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(pfx + "_up.weight", {LR, HD}, seed, 0.04f);
        w.add_det_bf16_tensor(pfx + "_down.weight", {HD, LR}, seed, 0.04f);
        if (with_inject) {
            w.add_det_bf16_tensor(pfx + "_inject.weight", {HD, HC}, seed, 0.04f);
        }
    };

    w.add_det_bf16_tensor("token_embd.weight", {H, V}, seed, 0.15f);
    w.add_det_bf16_tensor("output.weight", {H, V}, seed, 0.15f);
    add_hc("output_hc", false);

    auto add_full_layer = [&](int il, bool with_indexer) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        add_hc(gp + "hc_attn", true);
        add_hc(gp + "hc_ffn", true);
        const uint64_t total_qkv = QH * D * 2 + 2 * KVH * D;
        w.add_det_bf16_tensor(gp + "attn_qkv.weight", {H, total_qkv}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "attn_output.weight", {QH * D, H}, seed, 0.04f);
        w.add_det_f32_tensor(gp + "attn_q_norm.weight", {D}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "attn_k_norm.weight", {D}, seed, 0.1f, 1.0f);
        if (with_indexer) {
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
        }
        w.add_det_bf16_tensor(gp + "ffn_gate_inp.weight", {H, E}, seed, 0.08f);
        w.add_det_bf16_tensor(gp + "ffn_gate_exps.weight", {H, MI, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_exps.weight", {H, MI, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_exps.weight", {MI, H, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_shexp.weight", {H, SI}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_shexp.weight", {H, SI}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_shexp.weight", {SI, H}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_inp_shexp.weight", {H, 1}, seed, 0.04f);
    };

    add_full_layer(0, true);
    const std::string mp = "blk.1.";
    w.add_det_f32_tensor(mp + "nextn.enorm.weight", {H}, seed, 0.1f, 1.0f);
    w.add_det_f32_tensor(mp + "nextn.hnorm.weight", {HD}, seed, 0.1f, 1.0f);
    if (q8_eh_proj) {
        w.add_det_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * H, H}, seed, 0.04f);
    } else {
        w.add_det_bf16_tensor(mp + "nextn.eh_proj.weight", {2 * H, H}, seed, 0.04f);
    }
    add_hc(mp + "nextn.hc_head", false);
    add_full_layer(1, false);

    w.emit_tensors();
    w.write_to(path);
}

models::RuntimeConfig make_runtime_cfg(const std::filesystem::path& gguf_path,
                                       const GpuContext& ctx, const ModelConfig& m,
                                       bool embed_host) {
    models::RuntimeConfig cfg{};
    cfg.model_path = gguf_path;
    cfg.model = m;
    cfg.facts = ctx.facts;
    gpu::Overrides ov{};
    ov.dense = weights::QuantFormat::bf16;
    ov.kv = kv::Format::bf16;
    ov.is_embed_host = embed_host;
    cfg.profile = gpu::pick(ctx.facts, gpu::Preset::auto_pick, ov, m);
    cfg.policy.wproj.assign(static_cast<std::size_t>(m.num_layers), weights::QuantFormat::bf16);
    cfg.policy.wo.assign(static_cast<std::size_t>(m.num_layers), weights::QuantFormat::bf16);
    cfg.policy.w13_expert.assign(static_cast<std::size_t>(m.num_layers),
                                 weights::QuantFormat::bf16);
    cfg.policy.w2_expert.assign(static_cast<std::size_t>(m.num_layers),
                                weights::QuantFormat::bf16);
    cfg.policy.head = weights::QuantFormat::bf16;
    cfg.policy.embed = weights::QuantFormat::bf16;
    cfg.policy.is_embed_host = embed_host;
    cfg.max_ctx_tokens = 128;
    cfg.cap_ctx_tokens = 128;
    cfg.use_cuda_graphs = true;
    cfg.use_pruned_unembed = false;
    cfg.enable_spec = true;
    return cfg;
}

bool has_note(std::string_view tag) {
    for (const auto& [k, cnt] : perf::state().snapshot_notes()) {
        if (k == tag && cnt > 0) return true;
    }
    return false;
}

void run_mtp_batch_tests(const GpuContext& ctx, const std::filesystem::path& gguf_path,
                         const ModelConfig& m, bool fast) {
    const int hd = m.hc_count * m.hidden;
    Rng rng(202612184ULL);

    models::RuntimeConfig cfg = make_runtime_cfg(gguf_path, ctx, m, false);
    q4::Model rt(cfg, weights::edit::Plan{});
    rt.init_batch_pool(models::PoolConfig{.max_slots = 8, .reserved_kv_pages = 8, .initial_kv_pages = 8});
    const Stream stream = rt.stream();
    SEPPIA_TEST_CHECK(rt.has_native_mtp());

    draft::Settings st{};
    st.max_tokens = 4;
    st.max_tokens_explicit = true;
    st.min_confidence = 0.0f;
    st.min_confidence_explicit = true;

    auto mtp = q4::make_mtp_drafter(rt, draft::Kind::mtp, st, 64);
    SEPPIA_TEST_CHECK(mtp != nullptr);

    mtp->init_slots(8, 0, stream);
    const std::array<int, 3> warm_buckets = {1, 4, 8};
    mtp->warm_slots(warm_buckets, 4, stream);

    std::vector<std::vector<int32_t>> prompts(8);
    std::vector<DeviceArray<uint16_t>> taps;
    taps.reserve(8);
    for (int s = 0; s < 8; ++s) {
        const int len = 4 + (s % 4) * 2;
        prompts[static_cast<std::size_t>(s)].resize(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) {
            prompts[static_cast<std::size_t>(s)][static_cast<std::size_t>(i)] =
                1 + ((s * 31 + i * 17) % (m.vocab_size - 1));
        }
        taps.emplace_back(to_bf16(randn_bf16(rng, static_cast<std::size_t>(len) * hd, 0.4)));
    }

    auto compute_solo_ref = [&](int slot_idx, int32_t anchor, int pos, float temp, uint64_t seed,
                                int top_k, float top_p, int start_pos, int64_t rope_delta) {
        auto solo_u = q4::make_mtp_drafter(rt, draft::Kind::mtp, st, 64);
        solo_u->set_sampling(top_k, top_p);
        solo_u->reset(stream);
        solo_u->note_prompt(prompts[static_cast<std::size_t>(slot_idx)],
                            taps[static_cast<std::size_t>(slot_idx)].get(), start_pos, stream);
        (void)rope_delta;
        const draft::Proposal p = solo_u->propose(anchor, pos, temp, seed, stream);
        int32_t cnt = p.host_count >= 0 ? p.host_count : p.max_tokens;
        if (p.host_count < 0 && p.count_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(&cnt, p.count_dev, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        std::vector<int32_t> out(static_cast<std::size_t>(cnt));
        if (cnt > 0) {
            CUDA_CHECK(cudaMemcpyAsync(out.data(), p.tokens_dev,
                                       static_cast<std::size_t>(cnt) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return out;
    };

    auto compute_paged_solo_ref = [&](int slot_idx, int32_t anchor, int pos) {
        auto solo_p = q4::make_mtp_drafter(rt, draft::Kind::mtp, st, 64);
        solo_p->init_slots(8, 0, stream);
        solo_p->reset_slot(slot_idx, stream);
        solo_p->observe_slot(slot_idx, 0, prompts[static_cast<std::size_t>(slot_idx)],
                             taps[static_cast<std::size_t>(slot_idx)].get(), stream);
        draft::ProposeSlot ps{};
        ps.slot_id = slot_idx;
        ps.anchor_token_id = anchor;
        ps.token_pos = pos;
        ps.max_draft_tokens = 4;
        std::vector<int32_t> ot(4, -1), oc(1, 0);
        std::vector<float> ocf(4, 0.0f);
        solo_p->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&ps, 1),
                              ot, ocf, oc, 4, stream);
        ot.resize(static_cast<std::size_t>(std::max(0, oc[0])));
        return ot;
    };

    for (const auto& active_ids : std::vector<std::vector<int>>{
             {0}, {2}, {1, 3}, {0, 1, 2, 3}, {1, 3, 7}, {0, 1, 2, 3, 4, 5, 6, 7}}) {
        if (fast && active_ids.size() == 8) continue;
        for (bool stochastic : {false, true}) {
            for (int id : active_ids) {
                mtp->reset_slot(id, stream);
                mtp->observe_slot(id, 0, prompts[static_cast<std::size_t>(id)],
                                  taps[static_cast<std::size_t>(id)].get(), stream);
            }
            std::vector<draft::ProposeSlot> reqs;
            reqs.reserve(active_ids.size());
            for (int id : active_ids) {
                const auto& pr = prompts[static_cast<std::size_t>(id)];
                draft::ProposeSlot ps{};
                ps.slot_id = id;
                ps.anchor_token_id = 1 + ((id * 53 + 7) % (m.vocab_size - 1));
                ps.token_pos = static_cast<int>(pr.size());
                ps.max_draft_tokens = 4;
                ps.temperature = stochastic ? 0.7f : 0.0f;
                ps.top_k = stochastic ? 16 : 0;
                ps.top_p = stochastic ? 0.9f : 1.0f;
                ps.rng_seed = 0xABCDEF00ULL + static_cast<uint64_t>(id) * 97ULL;
                ps.rng_counter = 5;
                reqs.push_back(ps);
            }

            const draft::BatchProposeHandle h =
                mtp->propose_slots_begin(draft::Source::neural, reqs, 4, stream);
            SEPPIA_TEST_CHECK(h.draft_tokens_dev != nullptr);
            std::vector<int32_t> dev_toks(
                static_cast<std::size_t>(reqs.size()) *
                    static_cast<std::size_t>(h.draft_stride_tokens),
                -1);
            CUDA_CHECK(cudaMemcpyAsync(dev_toks.data(), h.draft_tokens_dev,
                                       dev_toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                       stream));
            std::vector<int32_t> out_toks(reqs.size() * 4u, -1);
            std::vector<float> out_confs(reqs.size() * 4u, 0.0f);
            std::vector<int32_t> out_cnts(reqs.size(), 0);
            mtp->propose_slots_end(h, out_toks, out_confs, out_cnts, 4, stream);

            for (std::size_t bi = 0; bi < reqs.size(); ++bi) {
                const auto& r = reqs[bi];
                const int bidx = h.request_to_batch_idx[bi];
                SEPPIA_TEST_CHECK(bidx >= 0);
                if (!stochastic) {
                    const auto ref = compute_paged_solo_ref(r.slot_id, r.anchor_token_id, r.token_pos);
                    SEPPIA_TEST_EQ(out_cnts[bi], static_cast<int32_t>(ref.size()));
                    for (int j = 0; j < out_cnts[bi]; ++j) {
                        const int32_t got_tok = out_toks[bi * 4u + static_cast<std::size_t>(j)];
                        const int32_t ref_tok = ref[static_cast<std::size_t>(j)];
                        SEPPIA_TEST_EQ(got_tok, ref_tok);
                        SEPPIA_TEST_EQ(
                            dev_toks[static_cast<std::size_t>(bidx) *
                                         static_cast<std::size_t>(h.draft_stride_tokens) +
                                     static_cast<std::size_t>(j)],
                            ref_tok);
                    }
                    if (active_ids.size() <= 4 && r.slot_id <= 3) {
                        const auto solo_ref = compute_solo_ref(
                            r.slot_id, r.anchor_token_id, r.token_pos, 0.0f, 0, 0, 1.0f, 0, 0);
                        SEPPIA_TEST_EQ(out_cnts[bi], static_cast<int32_t>(solo_ref.size()));
                        for (int j = 0; j < out_cnts[bi]; ++j) {
                            SEPPIA_TEST_EQ(out_toks[bi * 4u + static_cast<std::size_t>(j)],
                                           solo_ref[static_cast<std::size_t>(j)]);
                        }
                    }
                } else {
                    SEPPIA_TEST_EQ(out_cnts[bi], 4);
                    for (int j = 0; j < out_cnts[bi]; ++j) {
                        const int32_t got_tok = out_toks[bi * 4u + static_cast<std::size_t>(j)];
                        SEPPIA_TEST_CHECK(got_tok >= 0 && got_tok < m.vocab_size);
                        SEPPIA_TEST_EQ(
                            dev_toks[static_cast<std::size_t>(bidx) *
                                         static_cast<std::size_t>(h.draft_stride_tokens) +
                                     static_cast<std::size_t>(j)],
                            got_tok);
                    }
                }
            }
        }
    }

    {
        mtp->reset_slot(1, stream);
        mtp->observe_slot(1, 4096, prompts[1], taps[1].get(), stream);
        draft::ProposeSlot ps{};
        ps.slot_id = 1;
        ps.anchor_token_id = 77;
        ps.token_pos = 4096 + static_cast<int>(prompts[1].size());
        ps.max_draft_tokens = 4;
        std::vector<int32_t> out_toks(4, -1), out_cnts(1, 0);
        std::vector<float> out_confs(4, 0.0f);
        mtp->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&ps, 1),
                           out_toks, out_confs, out_cnts, 4, stream);
        const auto ref =
            compute_solo_ref(1, 77, ps.token_pos, 0.0f, 0, 0, 1.0f, 4096, 0);
        SEPPIA_TEST_EQ(out_cnts[0], static_cast<int32_t>(ref.size()));
        for (int j = 0; j < out_cnts[0]; ++j) {
            SEPPIA_TEST_EQ(out_toks[static_cast<std::size_t>(j)],
                           ref[static_cast<std::size_t>(j)]);
        }
    }

    {
        perf::state().reset_request();
        const std::array<int, 4> ids = {0, 1, 2, 3};
        std::array<int, 4> pos{};
        for (int i = 0; i < 4; ++i) {
            mtp->reset_slot(ids[static_cast<std::size_t>(i)], stream);
            mtp->observe_slot(ids[static_cast<std::size_t>(i)], 0,
                              prompts[static_cast<std::size_t>(i)],
                              taps[static_cast<std::size_t>(i)].get(), stream);
            pos[static_cast<std::size_t>(i)] =
                static_cast<int>(prompts[static_cast<std::size_t>(i)].size());
        }
        DeviceArray<uint16_t> round_taps(to_bf16(randn_bf16(rng, static_cast<std::size_t>(8) * hd, 0.4)));
        for (int round = 0; round < 6; ++round) {
            std::vector<draft::ProposeSlot> reqs(4);
            for (int i = 0; i < 4; ++i) {
                reqs[static_cast<std::size_t>(i)] = draft::ProposeSlot{
                    .slot_id = ids[static_cast<std::size_t>(i)],
                    .anchor_token_id = 10 + round * 7 + i,
                    .token_pos = pos[static_cast<std::size_t>(i)],
                    .max_draft_tokens = 3,
                };
            }
            const auto h = mtp->propose_slots_begin(draft::Source::neural, reqs, 3, stream);
            mtp->consume_pending_device_draft(h, stream);

            std::vector<draft::ObserveSlot> obs(4);
            std::vector<int32_t> acc_toks;
            int row_off = 0;
            for (int i = 0; i < 4; ++i) {
                const int committed = (i & 1) ? 2 : 1;
                obs[static_cast<std::size_t>(i)] = draft::ObserveSlot{
                    .slot_id = ids[static_cast<std::size_t>(i)],
                    .start_pos = pos[static_cast<std::size_t>(i)] + 1,
                    .offset_rows = row_off,
                    .accepted_tokens = committed,
                };
                for (int j = 0; j < committed; ++j) {
                    acc_toks.push_back(20 + round * 11 + i * 3 + j);
                }
                row_off += committed;
                pos[static_cast<std::size_t>(i)] += committed;
            }
            mtp->observe_slots(obs, acc_toks, round_taps.get(), hd, stream);
        }
        SEPPIA_TEST_CHECK(!has_note("mtp_batch_graph_fallback"));
    }

    {
        draft::ProposeSlot ps{.slot_id = 0, .anchor_token_id = 5, .token_pos = 12, .max_draft_tokens = 2};
        (void)mtp->propose_slots_begin(draft::Source::neural,
                                       std::span<const draft::ProposeSlot>(&ps, 1), 2, stream);
        const auto h2 = mtp->propose_slots_begin(draft::Source::neural,
                                                 std::span<const draft::ProposeSlot>(&ps, 1), 2,
                                                 stream);
        mtp->reset_slot(0, stream);
        (void)h2;
    }

    {
        auto mtp_96 = q4::make_mtp_drafter(rt, draft::Kind::mtp, st, 96);
        mtp_96->reset(stream);
        mtp_96->note_prompt(prompts[0], taps[0].get(), 0, stream);
        mtp_96->save_checkpoint(stream);
        const auto spans = mtp_96->checkpoint_read_spans();
        SEPPIA_TEST_CHECK(!spans.empty());
        mtp_96->restore_checkpoint(stream);
    }

    {
        perf::state().reset_request();
        mtp->init_slots(spec::k_mtp_max_batch_slots, 0, stream);
        for (int s = 0; s < spec::k_mtp_max_batch_slots; ++s) {
            mtp->observe_slot(s, 0, prompts[static_cast<std::size_t>(s % 8)],
                              taps[static_cast<std::size_t>(s % 8)].get(), stream);
        }
        auto make_propose_reqs = [&](int count) {
            std::vector<draft::ProposeSlot> reqs(static_cast<std::size_t>(count));
            for (int i = 0; i < count; ++i) {
                const int slot_id =
                    (i == 0) ? -1
                             : ((i == 1) ? 99 : ((i - 2) % spec::k_mtp_max_batch_slots));
                const std::size_t prompt_idx =
                    static_cast<std::size_t>((slot_id >= 0 ? slot_id : 0) % 8);
                reqs[static_cast<std::size_t>(i)] = draft::ProposeSlot{
                    .slot_id = slot_id,
                    .anchor_token_id = 15 + i,
                    .token_pos = static_cast<int>(prompts[prompt_idx].size()),
                    .max_draft_tokens = 2,
                };
            }
            return reqs;
        };

        {
            const auto within_reqs = make_propose_reqs(20);
            std::vector<int32_t> ot(20u * 2u, -1), oc(20u, -1);
            std::vector<float> ocf(20u * 2u, 0.0f);
            mtp->propose_slots(draft::Source::neural, within_reqs, ot, ocf, oc, 2, stream);
            SEPPIA_TEST_CHECK(!has_note("mtp_batch_slot_chunk_fallback"));
            SEPPIA_TEST_EQ(oc[0], 0);
            SEPPIA_TEST_EQ(oc[1], 0);
            SEPPIA_TEST_EQ(oc[2], 2);
        }

        {
            perf::state().reset_request();
            constexpr int k_over_count = spec::k_mtp_max_batch_slots + 4;
            const auto over_reqs = make_propose_reqs(k_over_count);
            std::vector<int32_t> ot(static_cast<std::size_t>(k_over_count) * 2u, -1);
            std::vector<int32_t> oc(static_cast<std::size_t>(k_over_count), -1);
            std::vector<float> ocf(static_cast<std::size_t>(k_over_count) * 2u, 0.0f);
            mtp->propose_slots(draft::Source::neural, over_reqs, ot, ocf, oc, 2, stream);
            SEPPIA_TEST_CHECK(has_note("mtp_batch_slot_chunk_fallback"));
            SEPPIA_TEST_EQ(oc[0], 0);
            SEPPIA_TEST_EQ(oc[1], 0);
            SEPPIA_TEST_EQ(oc[2], 2);
            SEPPIA_TEST_EQ(oc[static_cast<std::size_t>(k_over_count - 1)], 2);
        }
    }

    {
        mtp->reset_slot(2, stream);
        mtp->observe_slot(2, 0, prompts[2], taps[2].get(), stream);
        draft::ProposeSlot near_end{
            .slot_id = 2,
            .anchor_token_id = 33,
            .token_pos = 64 - 1,
            .max_draft_tokens = 4,
        };
        std::vector<int32_t> ot(4, -1), oc(1, -1);
        std::vector<float> ocf(4, 0.0f);
        mtp->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&near_end, 1),
                           ot, ocf, oc, 4, stream);
        SEPPIA_TEST_CHECK(oc[0] <= 2);
    }

    {
        perf::state().reset_request();
        SEPPIA_TEST_THROWS(mtp->warm_slots(warm_buckets, 4, stream, std::size_t{1} << 40),
                           admission::Exhausted);
        mtp->warm_slots(warm_buckets, 4, stream);
    }

    {
        draft::Settings hyb_st = st;
        auto hyb = rt.make_native_drafter(draft::Kind::hybrid, hyb_st, 64);
        hyb->init_slots(4, 4, stream);
        hyb->observe_slot(0, 0, prompts[0], taps[0].get(), stream);
        draft::ProposeSlot ps{
            .slot_id = 0,
            .anchor_token_id = 42,
            .token_pos = static_cast<int>(prompts[0].size()),
            .max_draft_tokens = 3,
        };
        const auto h =
            hyb->propose_slots_begin(draft::Source::neural,
                                     std::span<const draft::ProposeSlot>(&ps, 1), 3, stream);
        SEPPIA_TEST_CHECK(h.draft_tokens_dev != nullptr);
        std::vector<int32_t> ot(3, -1), oc(1, 0);
        std::vector<float> ocf(3, 0.0f);
        hyb->propose_slots_end(h, ot, ocf, oc, 3, stream);
        SEPPIA_TEST_EQ(oc[0], 3);
    }

    {
        perf::state().reset_request();
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "0");
#else
        setenv("SEPPIA_HOST_PIN_LIMIT_MB", "0", 1);
#endif
        models::RuntimeConfig host_cfg = make_runtime_cfg(gguf_path, ctx, m, true);
        q4::Model rt_host(host_cfg, weights::edit::Plan{});
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "");
#else
        unsetenv("SEPPIA_HOST_PIN_LIMIT_MB");
#endif
        rt_host.init_batch_pool(models::PoolConfig{.max_slots = 2, .reserved_kv_pages = 4, .initial_kv_pages = 4});
        auto d_host = rt_host.make_native_drafter(draft::Kind::mtp, st, 64);
        d_host->init_slots(2, 0, rt_host.stream());
        d_host->observe_slot(0, 0, prompts[0], taps[0].get(), rt_host.stream());
        draft::ProposeSlot ps{
            .slot_id = 0,
            .anchor_token_id = 12,
            .token_pos = static_cast<int>(prompts[0].size()),
            .max_draft_tokens = 2,
        };
        std::vector<int32_t> ot(2, -1), oc(1, 0);
        std::vector<float> ocf(2, 0.0f);
        d_host->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&ps, 1),
                              ot, ocf, oc, 2, rt_host.stream());
        SEPPIA_TEST_CHECK(has_note("mtp_batch_embed_host"));
        SEPPIA_TEST_EQ(oc[0], 2);
    }

    {
        perf::state().reset_request();
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "0");
#else
        setenv("SEPPIA_HOST_PIN_LIMIT_MB", "0", 1);
#endif
        auto d_unpin = rt.make_native_drafter(draft::Kind::mtp, st, 64);
        d_unpin->init_slots(2, 0, stream);
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "");
#else
        unsetenv("SEPPIA_HOST_PIN_LIMIT_MB");
#endif
        SEPPIA_TEST_CHECK(has_note("unpinned_host"));
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

float max_abs_diff_f32(std::span<const float> a, std::span<const float> b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    float best = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        best = std::max(best, std::fabs(a[i] - b[i]));
    }
    return best;
}

void run_observe_width_sweep(const GpuContext& ctx, const std::filesystem::path& gguf_path,
                             const ModelConfig& m) {
    constexpr int k_slots = 8;
    constexpr int k_max_rows = spec::k_mtp_max_batch_observe_rows;
    q4::Model rt(make_runtime_cfg(gguf_path, ctx, m, false), weights::edit::Plan{});
    rt.init_batch_pool(
        models::PoolConfig{.max_slots = k_slots, .reserved_kv_pages = 8, .initial_kv_pages = 8});
    const Stream stream = rt.stream();
    draft::Settings settings{};
    settings.max_tokens = 4;
    auto mtp = q4::make_mtp_drafter(rt, draft::Kind::mtp, settings, 64);
    mtp->init_slots(k_slots, 0, stream);

    constexpr std::size_t k_max_tokens = static_cast<std::size_t>(k_max_rows + k_slots);
    const int hc_dim = m.hc_count * m.hidden;
    const DeviceArray<uint16_t> taps(std::vector<uint16_t>(
        k_max_tokens * static_cast<std::size_t>(hc_dim), f32_to_bf16(0.05f)));
    const std::vector<int32_t> tokens(k_max_tokens, 7);
    for (int rows = 1; rows <= k_max_rows; ++rows) {
        std::vector<draft::ObserveSlot> slots;
        int offset_rows = 0;
        for (int slot_id = 0; slot_id < k_slots; ++slot_id) {
            mtp->reset_slot(slot_id, stream);
            const int accepted = 1 + rows / k_slots + (slot_id < rows % k_slots ? 1 : 0);
            slots.push_back({.slot_id = slot_id,
                             .start_pos = 1,
                             .offset_rows = offset_rows,
                             .accepted_tokens = accepted});
            offset_rows += accepted;
        }
        mtp->observe_slots(slots, tokens, taps.get(), hc_dim, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    SEPPIA_TEST_CHECK(!has_note("mtp_batch_observe_fallback"));
}

void run_vision_rope_delta_tests(const GpuContext& ctx, const std::filesystem::path& gguf_path,
                                 const ModelConfig& m) {
    models::RuntimeConfig cfg = make_runtime_cfg(gguf_path, ctx, m, false);
    cfg.max_ctx_tokens = 1024;
    cfg.cap_ctx_tokens = 1024;
    q4::Model rt(cfg, weights::edit::Plan{});
    rt.init_batch_pool(models::PoolConfig{
        .max_slots = 4,
        .reserved_kv_pages = 64,
        .initial_kv_pages = 64,
        .checkpoint_slots = 4,
    });

    auto make_tokens = [&](int count, int seed_offset) {
        std::vector<int32_t> tokens(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            tokens[static_cast<std::size_t>(i)] =
                1 + ((seed_offset * 41 + i * 29) % (m.vocab_size - 1));
        }
        return tokens;
    };
    auto make_page_range = [](int first_page, int count) {
        std::vector<int32_t> pages(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) pages[static_cast<std::size_t>(i)] = first_page + i;
        return pages;
    };

    const std::vector<int32_t> pages_s0 = make_page_range(0, 16);
    const std::vector<int32_t> pages_s1 = make_page_range(16, 16);
    const std::vector<int32_t> pages_cp = make_page_range(32, 16);

    const std::vector<int32_t> prompt_256 = make_tokens(120, 1);
    const std::vector<int32_t> prompt_wide = make_tokens(240, 7);
    const PromptImage img_256{.token_pos = 10, .height_px = 256, .width_px = 256, .rgb = {}};
    const PromptImage img_wide{.token_pos = 10, .height_px = 40, .width_px = 3000, .rgb = {}};

    auto make_prefill_req = [](int slot_id, std::span<const int32_t> pages,
                               std::span<const int32_t> all_tokens, int start_pos, int count,
                               const PromptImage* image, bool wants_logits) {
        return models::PrefillRequest{
            .tokens = all_tokens.subspan(static_cast<std::size_t>(start_pos),
                                         static_cast<std::size_t>(count)),
            .images = image != nullptr ? std::span<const PromptImage>(image, 1)
                                       : std::span<const PromptImage>{},
            .start_pos = start_pos,
            .slot_id = slot_id,
            .page_ids = pages,
            .total_seq_tokens = start_pos + count,
            .wants_logits = wants_logits,
        };
    };

    auto prefill_with_delta = [&](int slot_id, std::span<const int32_t> pages,
                                  std::span<const int32_t> all_tokens, int split_pos,
                                  int prefix_len, const PromptImage* image) {
        rt.reset_slot(slot_id);
        const auto p0 = rt.prefill(
            make_prefill_req(slot_id, pages, all_tokens, 0, split_pos, nullptr, false));
        SEPPIA_TEST_EQ(p0.processed_tokens, split_pos);
        const auto p1 = rt.prefill(make_prefill_req(
            slot_id, pages, all_tokens, split_pos, prefix_len - split_pos, image, false));
        SEPPIA_TEST_EQ(p1.processed_tokens, prefix_len - split_pos);
    };

    auto prefill_tail_logits = [&](int slot_id, std::span<const int32_t> pages,
                                   std::span<const int32_t> all_tokens, int start_pos, int count) {
        const auto res =
            rt.prefill(make_prefill_req(slot_id, pages, all_tokens, start_pos, count, nullptr, true));
        SEPPIA_TEST_CHECK(res.last_logits_dev != nullptr);
        std::vector<float> logits(static_cast<std::size_t>(m.vocab_size));
        rt.copy_logits_to_host(res.last_logits_dev, logits);
        return logits;
    };

    auto greedy_sampling = []() {
        models::SlotSampling sampling{};
        sampling.params.temperature = 0.0f;
        sampling.logprobs_top_k = 4;
        sampling.want_logprobs = true;
        return sampling;
    };

    struct SoloDecodeTrace {
        std::array<int32_t, 2> tokens{};
        std::array<float, 2> logprobs{};
    };
    auto decode_solo_steps = [&](int start_pos, int32_t first_token) {
        SoloDecodeTrace trace{};
        int32_t cur_token = first_token;
        for (int step = 0; step < 2; ++step) {
            const kernels::SlotInput slot_input{
                .slot_id = 0, .token_id = cur_token, .seq_tokens = start_pos + step};
            const models::SlotSampling sampling = greedy_sampling();
            const models::BatchResult result = rt.step_batch(models::BatchRequest{
                .bucket_slots = 1,
                .active_slots = 1,
                .total_rows = 1,
                .slots = std::span<const kernels::SlotInput>(&slot_input, 1),
                .sampling = std::span<const models::SlotSampling>(&sampling, 1),
            });
            SEPPIA_TEST_EQ(result.sampled_tokens.size(), std::size_t{1});
            SEPPIA_TEST_EQ(result.logprobs.size(), std::size_t{1});
            trace.tokens[static_cast<std::size_t>(step)] = result.sampled_tokens[0];
            trace.logprobs[static_cast<std::size_t>(step)] = result.logprobs[0].logprob;
            cur_token = result.sampled_tokens[0];
        }
        return trace;
    };

    prefill_with_delta(0, pages_s0, prompt_256, 74, 96, &img_256);
    rt.copy_slot(models::SlotRef{0, models::SlotKind::checkpoint},
                 models::SlotRef{0, models::SlotKind::active});
    rt.copy_kv_pages(std::span<const int32_t>(pages_cp).subspan(0, 6),
                     std::span<const int32_t>(pages_s0).subspan(0, 6));

    const std::vector<float> logits_256_ref = prefill_tail_logits(0, pages_s0, prompt_256, 96, 6);
    const SoloDecodeTrace ref_256 = decode_solo_steps(102, prompt_256[102]);

    prefill_with_delta(0, pages_s0, prompt_256, 74, 96, nullptr);
    const std::vector<float> logits_256_zero = prefill_tail_logits(0, pages_s0, prompt_256, 96, 6);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(logits_256_ref, logits_256_zero) > 1e-2f);

    prefill_with_delta(0, pages_s0, prompt_wide, 198, 208, &img_wide);
    (void)prefill_tail_logits(0, pages_s0, prompt_wide, 208, 6);
    const SoloDecodeTrace ref_wide = decode_solo_steps(214, prompt_wide[214]);

    rt.copy_slot(models::SlotRef{0, models::SlotKind::active},
                 models::SlotRef{0, models::SlotKind::checkpoint});
    rt.copy_kv_pages(std::span<const int32_t>(pages_s0).subspan(0, 6),
                     std::span<const int32_t>(pages_cp).subspan(0, 6));
    const std::vector<float> logits_256_restored =
        prefill_tail_logits(0, pages_s0, prompt_256, 96, 6);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(logits_256_ref, logits_256_restored) == 0.0f);

    const SoloDecodeTrace restored_256 = decode_solo_steps(102, prompt_256[102]);
    for (std::size_t step = 0; step < 2u; ++step) {
        SEPPIA_TEST_EQ(restored_256.tokens[step], ref_256.tokens[step]);
        SEPPIA_TEST_CHECK(std::fabs(restored_256.logprobs[step] - ref_256.logprobs[step]) == 0.0f);
    }

    rt.copy_slot(models::SlotRef{0, models::SlotKind::active},
                 models::SlotRef{0, models::SlotKind::checkpoint});
    rt.copy_kv_pages(std::span<const int32_t>(pages_s0).subspan(0, 6),
                     std::span<const int32_t>(pages_cp).subspan(0, 6));
    (void)rt.prefill(make_prefill_req(0, pages_s0, prompt_256, 96, 6, nullptr, false));
    prefill_with_delta(1, pages_s1, prompt_wide, 198, 208, &img_wide);
    (void)rt.prefill(make_prefill_req(1, pages_s1, prompt_wide, 208, 6, nullptr, false));

    int32_t tok0 = prompt_256[102];
    int32_t tok1 = prompt_wide[214];
    for (int step = 0; step < 2; ++step) {
        const std::array<kernels::SlotInput, 2> slots{{
            {.slot_id = 0, .token_id = tok0, .seq_tokens = 102 + step, .offset_rows = 0},
            {.slot_id = 1, .token_id = tok1, .seq_tokens = 214 + step, .offset_rows = 1},
        }};
        const std::array<models::SlotSampling, 2> slot_sampling{
            {greedy_sampling(), greedy_sampling()}};
        const models::BatchResult result = rt.step_batch(models::BatchRequest{
            .bucket_slots = 2,
            .active_slots = 2,
            .total_rows = 2,
            .slots = slots,
            .sampling = slot_sampling,
        });
        SEPPIA_TEST_EQ(result.sampled_tokens.size(), std::size_t{2});
        SEPPIA_TEST_EQ(result.sampled_tokens[0], ref_256.tokens[static_cast<std::size_t>(step)]);
        SEPPIA_TEST_EQ(result.sampled_tokens[1], ref_wide.tokens[static_cast<std::size_t>(step)]);
        SEPPIA_TEST_CHECK(std::fabs(result.logprobs[0].logprob -
                                    ref_256.logprobs[static_cast<std::size_t>(step)]) < 0.05f);
        SEPPIA_TEST_CHECK(std::fabs(result.logprobs[1].logprob -
                                    ref_wide.logprobs[static_cast<std::size_t>(step)]) < 0.05f);
        tok0 = result.sampled_tokens[0];
        tok1 = result.sampled_tokens[1];
    }

    prefill_with_delta(0, pages_s0, prompt_256, 74, 96, &img_256);
    const std::vector<float> logits_pack0_ref = prefill_tail_logits(0, pages_s0, prompt_256, 96, 20);
    prefill_with_delta(1, pages_s1, prompt_wide, 198, 208, &img_wide);
    const std::vector<float> logits_pack1_ref =
        prefill_tail_logits(1, pages_s1, prompt_wide, 208, 20);

    prefill_with_delta(0, pages_s0, prompt_256, 74, 96, &img_256);
    prefill_with_delta(1, pages_s1, prompt_wide, 198, 208, &img_wide);
    const std::array<models::PrefillRequest, 2> packed_reqs{{
        make_prefill_req(0, pages_s0, prompt_256, 96, 20, nullptr, true),
        make_prefill_req(1, pages_s1, prompt_wide, 208, 20, nullptr, true),
    }};
    const std::vector<models::PrefillResult> packed_res = rt.prefill_batch(packed_reqs);
    SEPPIA_TEST_EQ(packed_res.size(), std::size_t{2});
    std::vector<float> logits_pack0_got(static_cast<std::size_t>(m.vocab_size));
    std::vector<float> logits_pack1_got(static_cast<std::size_t>(m.vocab_size));
    rt.copy_logits_to_host(packed_res[0].last_logits_dev, logits_pack0_got);
    rt.copy_logits_to_host(packed_res[1].last_logits_dev, logits_pack1_got);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(logits_pack0_ref, logits_pack0_got) < 5e-2f);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(logits_pack1_ref, logits_pack1_got) < 5e-2f);

    {
        draft::Settings ds{};
        ds.max_tokens = 2;
        auto mtp_short = q4::make_mtp_drafter(rt, draft::Kind::mtp, ds, 256);
        const int h_dim = m.hc_count * m.hidden;
        DeviceArray<uint16_t> d_taps(std::vector<uint16_t>(128u * static_cast<std::size_t>(h_dim),
                                                           f32_to_bf16(0.05f)));
        for (int plen : {1, 2, 7, 16, 30, 48, 60, 64, 128}) {
            std::vector<int32_t> p(static_cast<std::size_t>(plen));
            for (int i = 0; i < plen; ++i) p[static_cast<std::size_t>(i)] = 10 + (i % 50);
            mtp_short->reset(rt.stream());
            mtp_short->note_prompt(p, d_taps.get(), 0, rt.stream());
            const auto prop =
                mtp_short->propose(p.back(), plen, 0.0f, 42u, rt.stream());
            CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
            SEPPIA_TEST_CHECK(prop.tokens_dev != nullptr);
        }
        std::printf("PASS qwen4_mtp #270 short-prompt scratch sweep (1..128)\n");
    }
}

void run_r6b_qwen4_parity_contracts(const GpuContext& ctx, const std::filesystem::path& gguf_path,
                                    const ModelConfig& m) {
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
            q4::Model rt_vis(cfg, {});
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
        cfg.profile.precision.kv = kv::Format::seal4;
        cfg.max_ctx_tokens = 256;
        cfg.vision_mode = gpu::VisionMode::off;
        cfg.use_cuda_graphs = true;
        cfg.enable_spec = true;
        q4::Model rt(cfg, {});
        const models::BatchSpec bs = rt.batch_spec();
        SEPPIA_TEST_EQ(bs.branch_mode, models::BranchMode::checkpointed);
        SEPPIA_TEST_CHECK(bs.checkpoint_slots > 0);

        models::PoolConfig pcfg{};
        pcfg.max_slots = 2;
        pcfg.reserved_kv_pages = 16;
        pcfg.initial_kv_pages = 16;
        pcfg.checkpoint_slots = 2;
        pcfg.max_spec_verify_rows = 16;
        rt.init_batch_pool(pcfg);
        draft::Settings ds{};
        ds.max_tokens = 2;
        auto mtp = rt.make_native_drafter(draft::Kind::mtp, ds, 256);
        SEPPIA_TEST_CHECK(mtp != nullptr);
        rt.bind_drafter(mtp.get());

        std::vector<int32_t> prompt(32, 17);
        const std::array<int32_t, 2> pages{0, 1};
        models::PrefillRequest pr{};
        pr.slot_id = 0;
        pr.tokens = prompt;
        pr.page_ids = pages;
        pr.wants_logits = true;
        pr.record_taps = true;
        (void)rt.prefill(pr, mtp.get());
        rt.reset_slot(0);
        mtp->reset_slot(0, rt.stream());
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    }
    {
        models::RuntimeConfig cfg{};
        cfg.model_path = gguf_path;
        cfg.model = m;
        cfg.facts = ctx.facts;
        cfg.profile = gpu::pick(ctx.facts, gpu::Preset::auto_pick, {});
        cfg.profile.precision.kv = kv::Format::fp8;
        cfg.max_ctx_tokens = 256;
        cfg.vision_mode = gpu::VisionMode::off;
        cfg.use_cuda_graphs = true;
        cfg.enable_spec = true;
        q4::Model rt(cfg, {});

        models::PoolConfig pcfg{};
        pcfg.max_slots = 4;
        pcfg.reserved_kv_pages = 32;
        pcfg.initial_kv_pages = 32;
        pcfg.checkpoint_slots = 4;
        pcfg.max_spec_verify_rows = 32;
        rt.init_batch_pool(pcfg);
        draft::Settings ds{};
        ds.max_tokens = 2;
        auto mtp = rt.make_native_drafter(draft::Kind::mtp, ds, 256);
        rt.bind_drafter(mtp.get());

        constexpr std::array<int, 4> lens{48, 64, 40, 45};
        std::array<std::vector<int32_t>, 4> prompts;
        std::array<std::array<int32_t, 4>, 4> pages;
        for (int s = 0; s < 4; ++s) {
            prompts[static_cast<std::size_t>(s)].resize(static_cast<std::size_t>(lens[s]));
            for (int i = 0; i < lens[s]; ++i) {
                prompts[static_cast<std::size_t>(s)][static_cast<std::size_t>(i)] =
                    10 + ((s * 37 + i * 13) % (m.vocab_size - 20));
            }
            pages[static_cast<std::size_t>(s)] = {s * 4, s * 4 + 1, s * 4 + 2, s * 4 + 3};
        }

        std::array<std::vector<float>, 4> solo_logits;
        for (int s = 0; s < 4; ++s) {
            rt.reset_slot(0);
            mtp->reset_slot(0, rt.stream());
            models::PrefillRequest pr{};
            pr.slot_id = 0;
            pr.tokens = prompts[static_cast<std::size_t>(s)];
            pr.page_ids = pages[0];
            pr.wants_logits = true;
            pr.record_taps = true;
            const auto res = rt.prefill(pr, mtp.get());
            solo_logits[static_cast<std::size_t>(s)].resize(static_cast<std::size_t>(m.vocab_size));
            rt.copy_logits_to_host(res.last_logits_dev, solo_logits[static_cast<std::size_t>(s)]);
        }

        for (int s = 0; s < 4; ++s) {
            rt.reset_slot(s);
            mtp->reset_slot(s, rt.stream());
        }
        std::array<models::PrefillRequest, 4> breqs{};
        for (int s = 0; s < 4; ++s) {
            breqs[static_cast<std::size_t>(s)].slot_id = s;
            breqs[static_cast<std::size_t>(s)].tokens = prompts[static_cast<std::size_t>(s)];
            breqs[static_cast<std::size_t>(s)].page_ids = pages[static_cast<std::size_t>(s)];
            breqs[static_cast<std::size_t>(s)].wants_logits = true;
            breqs[static_cast<std::size_t>(s)].record_taps = true;
        }
        const auto bres = rt.prefill_batch(breqs, mtp.get());
        SEPPIA_TEST_EQ(bres.size(), std::size_t{4});
        for (int s = 0; s < 4; ++s) {
            std::vector<float> got(static_cast<std::size_t>(m.vocab_size));
            rt.copy_logits_to_host(bres[static_cast<std::size_t>(s)].last_logits_dev, got);
            const float diff = max_abs_diff_f32(solo_logits[static_cast<std::size_t>(s)], got);
            if (diff >= 5e-2f) {
                std::fprintf(stderr, "FAIL qwen4 4-slot packed prefill slot=%d len=%d diff=%.6f\n",
                             s, lens[static_cast<std::size_t>(s)], diff);
            }
            SEPPIA_TEST_CHECK(diff < 5e-2f);
        }
        std::printf("PASS qwen4 4-slot (48,64,40,45) packed prefill_batch parity\n");
    }
    std::printf("PASS qwen4 R6b vision fail-fast, sealed checkpoint & aux_stream reset_slot\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    const bool fast = (argc > 1 && std::strcmp(argv[1], "--fast") == 0);
    return seppia::test::run("qwen4_mtp_batch", [&] {
        GpuContext ctx;
        const ModelConfig m = make_tiny_qwen4_config();
        ModelConfig m_vis = m;
        m_vis.indexer_head_dim = 128;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        TempFileGuard tmp{std::filesystem::temp_directory_path() /
                          ("seppia_tiny_qwen4_mtp_" + std::to_string(stamp) + ".gguf")};
        TempFileGuard tmp_vis{std::filesystem::temp_directory_path() /
                              ("seppia_tiny_qwen4_vis_" + std::to_string(stamp) + ".gguf")};
        ModelConfig m_wide = m;
        m_wide.hidden = 2048;
        TempFileGuard tmp_wide{std::filesystem::temp_directory_path() /
                               ("seppia_tiny_qwen4_wide_" + std::to_string(stamp) + ".gguf")};
        write_tiny_qwen4_mtp_gguf(tmp_wide.path, m_wide, true);
        write_tiny_qwen4_mtp_gguf(tmp.path, m);
        write_tiny_qwen4_mtp_gguf(tmp_vis.path, m_vis);

        run_mtp_batch_tests(ctx, tmp.path, m, true);
        run_observe_width_sweep(ctx, tmp_wide.path, m_wide);
        run_vision_rope_delta_tests(ctx, tmp_vis.path, m_vis);
        run_r6b_qwen4_parity_contracts(ctx, tmp_vis.path, m_vis);
        CUDA_CHECK(cudaDeviceSynchronize());

        VramScope vram;
        run_mtp_batch_tests(ctx, tmp.path, m, fast);
        run_observe_width_sweep(ctx, tmp_wide.path, m_wide);
        run_vision_rope_delta_tests(ctx, tmp_vis.path, m_vis);
        run_r6b_qwen4_parity_contracts(ctx, tmp_vis.path, m_vis);
        vram.check_clean("qwen4_mtp_batch");
        std::printf("PASS qwen4_mtp_batch (fast=%d, VramScope clean)\n", int(fast));
    });
}
