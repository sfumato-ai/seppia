#include "l1_common.h"

#include "core/cuda_check.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/muse_glimmer.h"
#include "core/memory.h"
#include "seppia/draft.h"
#include "seppia/edit.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test;

namespace {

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
                  uint32_t salt = 0) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const float jitter =
            0.65f + 0.55f * std::sin(static_cast<float>((i * 3 + salt) % 131) * 0.41f);
        const uint16_t v = f32_to_bf16(val * jitter);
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

void build_synthetic_muse_glimmer_dir(const std::filesystem::path& dir) {
    constexpr int k_h = 256;
    constexpr int k_layers = 4;
    constexpr int k_qh = 16;
    constexpr int k_kvh = 1;
    constexpr int k_hd = 128;
    constexpr int k_inter = 512;
    constexpr int k_vocab = 256;
    constexpr int k_win = 16;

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
             {"layer_types",
              {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
             {"layer_rope_theta", {500000.0, 500000.0, 500000.0, 0.0}},
         }},
    };
    std::ofstream(dir / "config.json") << cfg.dump(2);

    std::vector<StEntry> ts;
    ts.push_back(make_bf16("model.language_model.embed_tokens.weight", {k_vocab, k_h}, 0.09f, 1));
    ts.push_back(make_f32("model.language_model.norm.weight", {k_h}, 1.0f));
    ts.push_back(make_bf16("lm_head.weight", {k_vocab, k_h}, 0.07f, 2));

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        const uint32_t s = static_cast<uint32_t>(100 * (l + 1));
        ts.push_back(make_f32(p + "input_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "post_attention_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "pre_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "post_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_bf16(p + "self_attn.q_proj.weight", {k_qh * k_hd, k_h}, 0.03f, s + 1));
        ts.push_back(make_bf16(p + "self_attn.k_proj.weight", {k_kvh * k_hd, k_h}, 0.03f, s + 2));
        ts.push_back(make_bf16(p + "self_attn.v_proj.weight", {k_kvh * k_hd, k_h}, 0.03f, s + 3));
        ts.push_back(
            make_bf16(p + "self_attn.gate_proj.weight", {k_qh * k_hd, k_h}, 0.03f, s + 4));
        ts.push_back(make_bf16(p + "self_attn.o_proj.weight", {k_h, k_qh * k_hd}, 0.03f, s + 5));
        ts.push_back(make_bf16(p + "mlp.gate_proj.weight", {k_inter, k_h}, 0.03f, s + 6));
        ts.push_back(make_bf16(p + "mlp.up_proj.weight", {k_inter, k_h}, 0.03f, s + 7));
        ts.push_back(make_bf16(p + "mlp.down_proj.weight", {k_h, k_inter}, 0.03f, s + 8));
    }
    write_safetensors(dir / "model.safetensors", ts);
}

int32_t argmax_of(const std::vector<float>& v) {
    int32_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[static_cast<std::size_t>(best)]) best = static_cast<int32_t>(i);
    }
    return best;
}

class MockRejectDrafter final : public draft::Drafter {
  public:
    MockRejectDrafter() : draft_dev_(3u * sizeof(int32_t)) {}

    draft::Kind kind() const noexcept override { return draft::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 3; }
    uint64_t fingerprint_hash() const noexcept override { return 0xCAFEu; }
    draft::Proposal proposal_buffers() const noexcept override {
        return draft::Proposal{.mode = draft::Mode::greedy_only,
                               .tokens_dev = static_cast<const int32_t*>(draft_dev_.data()),
                               .max_tokens = 3,
                               .host_count = 3};
    }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t anchor, int, float, uint64_t, Stream stream) override {
        const std::array<int32_t, 3> bogus = {
            (anchor + 53) % 256,
            (anchor + 107) % 256,
            (anchor + 179) % 256,
        };
        CUDA_CHECK(cudaMemcpyAsync(draft_dev_.data(), bogus.data(), bogus.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        return proposal_buffers();
    }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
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

  private:
    cuda::DeviceBuffer draft_dev_;
};

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    models::muse_glimmer::register_family();

    TempDir tmp("seppia_test_muse_glimmer_contract");
    const auto& dir = tmp.path();
    build_synthetic_muse_glimmer_dir(dir);

    const auto detected = models::detect_model(dir);
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(detected.config.num_layers, 4);
    SEPPIA_TEST_EQ(detected.config.sliding_visits, 3);
    SEPPIA_TEST_EQ(detected.config.full_visits, 1);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = dir;
    rcfg.model = detected.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::bf16;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = false;

    {
        models::RuntimeConfig bad_cfg = rcfg;
        bad_cfg.profile.precision.kv = kv::Format::k8v4;
        bool threw = false;
        try {
            (void)models::open_model(bad_cfg, edit::Plan{});
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }

    auto rt = models::open_model(rcfg, edit::Plan{});
    SEPPIA_TEST_EQ(rt->family_name(), "muse_glimmer");
    const draft::SharedWeights sw = rt->shared_drafter_weights();
    SEPPIA_TEST_CHECK(sw.embed.data != nullptr);
    SEPPIA_TEST_CHECK(sw.unembed.data != nullptr);
    SEPPIA_TEST_CHECK(sw.embed_norm_dev == nullptr);
    SEPPIA_TEST_EQ(sw.valid_vocab_size, 256);

    models::PoolConfig pcfg{};
    pcfg.max_slots = 4;
    pcfg.reserved_kv_pages = 32;
    pcfg.initial_kv_pages = 32;
    pcfg.checkpoint_slots = 2;
    pcfg.max_spec_verify_rows = 16;
    rt->init_batch_pool(pcfg);

    const std::vector<int32_t> pages0 = {0, 1, 2, 3};
    const std::vector<int32_t> pages1 = {4, 5, 6, 7};
    const std::vector<int32_t> pages2 = {8, 9, 10, 11};
    const std::vector<int32_t> pages3 = {12, 13, 14, 15};
    rt->set_slot_pages(0, pages0);
    rt->set_slot_pages(1, pages1);
    rt->set_slot_pages(2, pages2);
    rt->set_slot_pages(3, pages3);

    std::vector<int32_t> prompt(20);
    for (int i = 0; i < 20; ++i) prompt[static_cast<std::size_t>(i)] = (i * 11 + 5) % 256;

    models::PrefillRequest req_full{};
    req_full.tokens = prompt;
    req_full.slot_id = 0;
    req_full.page_ids = pages0;
    const auto pr_full = rt->prefill(req_full);
    SEPPIA_TEST_EQ(pr_full.processed_tokens, 20);
    std::vector<float> logits_full(static_cast<std::size_t>(rt->vocab_size()));
    rt->copy_logits_to_host(pr_full.last_logits_dev, logits_full);

    rt->reset_slot(1);
    models::PrefillRequest req_p1{};
    req_p1.tokens = std::span<const int32_t>(prompt.data(), 19);
    req_p1.slot_id = 1;
    req_p1.page_ids = pages1;
    req_p1.wants_logits = false;
    (void)rt->prefill(req_p1);
    models::PrefillRequest req_p2{};
    req_p2.tokens = std::span<const int32_t>(prompt.data() + 19, 1);
    req_p2.start_pos = 19;
    req_p2.slot_id = 1;
    req_p2.page_ids = pages1;
    const auto pr_p2 = rt->prefill(req_p2);
    std::vector<float> logits_split(static_cast<std::size_t>(rt->vocab_size()));
    rt->copy_logits_to_host(pr_p2.last_logits_dev, logits_split);

    for (std::size_t i = 0; i < logits_full.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(logits_full[i]));
        SEPPIA_TEST_CHECK(std::abs(logits_full[i]) <= 20.001f);
        SEPPIA_TEST_CHECK(std::abs(logits_full[i] - logits_split[i]) < 2e-2f);
    }
    SEPPIA_TEST_EQ(argmax_of(logits_full), argmax_of(logits_split));

    const models::SlotRef slot0{0, models::SlotKind::active};
    const models::SlotRef slot1{1, models::SlotKind::active};
    const models::SlotRef slot2{2, models::SlotKind::active};
    const models::SlotRef slot3{3, models::SlotKind::active};
    const models::SlotRef ckpt0{0, models::SlotKind::checkpoint};
    rt->copy_slot(ckpt0, slot0);

    const int32_t next_tok = argmax_of(logits_full);
    std::vector<float> solo_logits(static_cast<std::size_t>(rt->vocab_size()));
    rt->set_inputs(std::span<const int32_t>(&next_tok, 1), 20);
    rt->copy_logits_to_host(rt->run_step(1), solo_logits);
    const int32_t solo_tok = argmax_of(solo_logits);

    rt->copy_kv_pages(pages1, pages0);
    rt->copy_kv_pages(pages2, pages0);
    rt->copy_kv_pages(pages3, pages0);
    rt->copy_slot(slot0, ckpt0);
    rt->copy_slot(slot1, ckpt0);
    rt->copy_slot(slot2, ckpt0);
    rt->copy_slot(slot3, ckpt0);

    std::array<models::SlotInput, 4> si{};
    std::array<models::SlotSampling, 4> greedy{};
    for (int i = 0; i < 4; ++i) {
        si[static_cast<std::size_t>(i)] = {.slot_id = i,
                                           .token_id = next_tok,
                                           .seq_tokens = 20,
                                           .offset_rows = i};
        greedy[static_cast<std::size_t>(i)].params.temperature = 0.0f;
    }
    models::BatchRequest breq{};
    breq.bucket_slots = 4;
    breq.active_slots = 4;
    breq.total_rows = 4;
    breq.slots = si;
    breq.sampling = greedy;
    breq.allow_graph = true;
    const models::BatchResult bres = rt->step_batch(breq);
    SEPPIA_TEST_CHECK(bres.sampled_tokens.size() >= std::size_t{4});
    for (int i = 0; i < 4; ++i) {
        SEPPIA_TEST_EQ(bres.sampled_tokens[static_cast<std::size_t>(i)], solo_tok);
    }

    rt->copy_slot(slot0, ckpt0);
    models::SlotInput si_draft{};
    si_draft.slot_id = 0;
    si_draft.token_id = next_tok;
    si_draft.seq_tokens = 20;
    si_draft.draft_tokens = 2;
    si_draft.offset_rows = 0;
    const std::array<int32_t, 2> bogus_draft{(solo_tok + 13) % 256, (solo_tok + 29) % 256};
    models::SlotSampling s_greedy{};
    s_greedy.params.temperature = 0.0f;
    models::BatchRequest vreq{};
    vreq.bucket_slots = 1;
    vreq.active_slots = 1;
    vreq.total_rows = 3;
    vreq.verify_bucket_rows = 4;
    vreq.slots = std::span<const models::SlotInput>(&si_draft, 1);
    vreq.sampling = std::span<const models::SlotSampling>(&s_greedy, 1);
    vreq.draft_token_ids = bogus_draft;
    vreq.allow_graph = true;
    const models::BatchResult vres = rt->step_batch(vreq);
    SEPPIA_TEST_CHECK(vres.slot_accepted_tokens.size() >= std::size_t{1});
    SEPPIA_TEST_EQ(vres.slot_accepted_tokens[0], 1);
    SEPPIA_TEST_EQ(vres.sampled_tokens[0], solo_tok);

    std::vector<float> post_reject_logits(static_cast<std::size_t>(rt->vocab_size()));
    rt->set_inputs(std::span<const int32_t>(&solo_tok, 1), 21);
    rt->copy_logits_to_host(rt->run_step(1), post_reject_logits);

    rt->copy_slot(slot1, ckpt0);
    rt->copy_kv_pages(pages1, pages0);
    models::SlotInput si_clean{.slot_id = 1, .token_id = next_tok, .seq_tokens = 20, .offset_rows = 0};
    models::BatchRequest creq{};
    creq.bucket_slots = 1;
    creq.active_slots = 1;
    creq.total_rows = 1;
    creq.slots = std::span<const models::SlotInput>(&si_clean, 1);
    creq.sampling = std::span<const models::SlotSampling>(&s_greedy, 1);
    creq.allow_graph = true;
    (void)rt->step_batch(creq);
    models::SlotInput si_clean2{
        .slot_id = 1, .token_id = solo_tok, .seq_tokens = 21, .offset_rows = 0};
    creq.slots = std::span<const models::SlotInput>(&si_clean2, 1);
    const models::BatchResult cres2 = rt->step_batch(creq);
    SEPPIA_TEST_EQ(cres2.sampled_tokens[0], argmax_of(post_reject_logits));

    rt->copy_slot(slot0, ckpt0);
    std::vector<int32_t> ref_seq;
    ref_seq.push_back(next_tok);
    int32_t cur = next_tok;
    for (int step = 0; step < 5; ++step) {
        std::vector<float> lv(static_cast<std::size_t>(rt->vocab_size()));
        rt->set_inputs(std::span<const int32_t>(&cur, 1), 20 + step);
        rt->copy_logits_to_host(rt->run_step(1), lv);
        cur = argmax_of(lv);
        ref_seq.push_back(cur);
    }

    rt->reset_slot(0);
    rt->set_slot_pages(0, pages0);
    const auto pr_fresh = rt->prefill(req_full);
    MockRejectDrafter reject_drafter;
    Sampling spec_greedy{};
    spec_greedy.temperature = 0.0f;
    std::vector<int32_t> spec_seq;
    const auto st = rt->run_spec_decode(
        pr_fresh.last_logits_dev, 20, 6, spec_greedy, {}, reject_drafter,
        [&](std::span<const int32_t> toks) {
            spec_seq.insert(spec_seq.end(), toks.begin(), toks.end());
            return true;
        },
        CancelToken{}, prompt, nullptr);
    SEPPIA_TEST_EQ(st.generated_tokens, 6);
    SEPPIA_TEST_EQ(spec_seq.size(), ref_seq.size());
    for (std::size_t i = 0; i < ref_seq.size(); ++i) {
        SEPPIA_TEST_EQ(spec_seq[i], ref_seq[i]);
    }

    return 0;
}
