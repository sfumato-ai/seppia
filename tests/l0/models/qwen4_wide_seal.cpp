#include "gguf_writer.h"
#include "l0_harness.h"

#include "cuda/dma.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "spec/suffix.h"
#include "models/qwen4/internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <span>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;
namespace attn = seppia::kernels::attn;

namespace {

using Words = std::vector<uint16_t>;
constexpr int k_anchor = 112;
constexpr int k_vocab = 512;
constexpr int k_hidden = 1024;
constexpr int k_indexer_budget = 144;

int axis(int token, int head, int half, bool value) {
    return 64 + (token + head * 13 + half * 17 + value * 23) % 64;
}

float impulse(bool value) {
    const float magnitude = std::sqrt(value ? static_cast<float>(k_hidden) : 256.0f / 2);
    return bf16_to_f32(f32_to_bf16(magnitude));
}

uint16_t rotated(int token, int head, int dim, bool value) {
    const unsigned i = axis(token, head, dim / 128, value);
    const bool positive = (0x1D8EB24658C92DBFULL >> (i - 64)) & 1;
    const bool odd = std::popcount(i & dim) & 1;
    const float x = impulse(value) / std::sqrt(128.0f);
    return f32_to_bf16(positive == odd ? -x : x);
}

void write_transition_model(const std::filesystem::path& path) {
    test::GgufWriter w;
    w.header(0, 1);
    w.kv_str("general.architecture", "qwen4exp");
    constexpr uint64_t h = k_hidden;
    auto zero = [&](const std::string& name, uint64_t cols, uint64_t rows) {
        w.add_bf16_tensor(name, {cols, rows}, Words(cols * rows));
    };
    auto norm = [&](const std::string& name, uint64_t cols) {
        w.add_f32_tensor(name, {cols}, std::vector<float>(cols, 1.0f));
    };
    Words emb(k_vocab * h), head(k_vocab * h), qkv(9216 * h);
    for (int id = 0; id < k_vocab; ++id) {
        emb[id * h + id] = f32_to_bf16(1.0f);
        head[(id + 1) % k_vocab * h + id] = f32_to_bf16(1.0f);
        for (int g = 0; g < 2; ++g) {
            for (int half = 0; half < 2; ++half) {
                for (bool v : {false, true}) {
                    const int row = 8192 + v * 512 + g * 256 + half * 128 + axis(id, g, half, v);
                    qkv[row * h + id] = f32_to_bf16(v ? 2.0f : 1.0f);
                }
            }
        }
    }
    w.add_bf16_tensor("token_embd.weight", {h, k_vocab}, emb);
    w.add_bf16_tensor("output.weight", {h, k_vocab}, head);
    w.add_bf16_tensor("blk.0.attn_qkv.weight", {h, 9216}, qkv);
    for (const std::string p : {"output_hc", "blk.0.hc_attn", "blk.0.hc_ffn"}) {
        norm(p + "_norm.weight", 4 * h);
        zero(p + "_up.weight", 256, 4 * h);
        zero(p + "_down.weight", 4 * h, 256);
        if (p != "output_hc") zero(p + "_inject.weight", 4 * h, 4);
    }
    zero("blk.0.attn_output.weight", 4096, h);
    norm("blk.0.attn_q_norm.weight", 256);
    norm("blk.0.attn_k_norm.weight", 256);
    zero("blk.0.indexer.q_proj.weight", h, 512);
    zero("blk.0.indexer.k_proj.weight", h, 128);
    norm("blk.0.indexer.q_norm.weight", 128);
    norm("blk.0.indexer.k_norm.weight", 128);
    zero("blk.0.ffn_gate_inp.weight", h, 16);
    zero("blk.0.ffn_gate_inp_shexp.weight", h, 1);
    for (const std::string p : {"gate", "up", "down"}) {
        const uint64_t cols = p == "down" ? 512 : h;
        const uint64_t rows = p == "down" ? h : 512;
        w.add_tensor("blk.0.ffn_" + p + "_exps.weight", std::array<uint64_t, 3>{cols, rows, 16},
                     test::GgufWriter::k_ggml_q8_0, std::vector<std::byte>(cols * rows * 16 / 32 * 34));
        zero("blk.0.ffn_" + p + "_shexp.weight", cols, rows);
    }
    w.emit_tensors();
    w.write_to(path);
}

struct Trial {
    int pos;
    int live;
    int bucket;
    int keep;
    int anchor;
    uint8_t poison;

    void print(kv::Format fmt, bool graph) const {
        std::fprintf(stderr, "fmt=%s graph=%d pos=%d live=%d bucket=%d keep=%d anchor=%d\n",
                     kv::name_of(fmt).data(), graph, pos, live, bucket, keep, anchor);
    }
};

void check_cache(const Trial& t, int index, std::span<const uint16_t> actual) {
    const int cap = index < 2 ? 128 : 256;
    const int start = index < 2 ? 0 : 128;
    SEPPIA_TEST_EQ(actual.size(), static_cast<std::size_t>(2 * cap * 256));
    Words expected(actual.size(), t.poison * 0x101);
    for (int r = 0; r < t.keep; ++r) {
        const int offset = t.pos + r - start;
        if (offset < 0 || offset >= cap) continue;
        for (int head = 0; head < 2; ++head) {
            for (int d = 0; d < 256; ++d) {
                expected[(head * cap + offset) * 256 + d] = rotated(t.anchor + r, head, d, index % 2);
            }
        }
    }
    const auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin());
    if (mismatch.first != expected.end()) {
        const auto i = mismatch.first - expected.begin();
        std::fprintf(stderr, "seg=%d row=%td word=%td got=%04x want=%04x\n", index,
                     start + i / 256 % cap - t.pos, i, *mismatch.second, *mismatch.first);
        throw test::Failure("sealed cache mismatch");
    }
}

struct Buffers {
    static constexpr int stride = 512;
    static constexpr int sink = 128 * stride;
    static constexpr int ring = 256 * stride;
    static constexpr int rows = 66;
    static constexpr int slot_words = 2 * (sink + ring);
    static constexpr int slot_bytes = slot_words * sizeof(uint16_t);
    DeviceArray<uint16_t> k{rows * stride}, v{rows * stride}, stash{2 * rows * stride};
    DeviceArray<uint16_t> cache{2 * slot_words}, snapshot{2 * slot_words};
    DeviceArray<kernels::SlotInput> slots{1};
    DeviceArray<int32_t> accepted{1};

    Words stage(const Trial& t, Stream stream) {
        const uint8_t guard = t.poison + 64;
        Words keys(k.count()), values(v.count()), expected(stash.count(), guard * 0x101);
        for (int r = 0; r < t.bucket; ++r) {
            const int id = r < t.live ? t.anchor + r : 0;
            for (int i = 0; i < stride; ++i) {
                const int head = i / 256, d = i % 256;
                for (bool val : {false, true}) {
                    if (d % 128 == axis(id, head, d / 128, val)) {
                        (val ? values : keys)[(r + 1) * stride + i] = f32_to_bf16(impulse(val));
                    }
                    expected[((r + 1) * 2 + val) * stride + i] = rotated(id, head, d, val);
                }
            }
        }
        k.upload(keys);
        v.upload(values);
        slots.upload(std::array{kernels::SlotInput{
            .slot_id = 1, .seq_tokens = t.pos, .draft_tokens = t.bucket - 1, .offset_rows = 1}});
        accepted.upload(std::array{t.keep});
        stash.poison(guard, stream);
        cache.poison(t.poison, stream);
        CUDA_CHECK(cudaMemsetAsync(cache.get(), 0x55, slot_bytes, stream));
        return expected;
    }

    void launch(kv::Format fmt, Stream stream) {
        auto* const base = cache.get();
        attn::GqaPackKvSlots pack{
            .format = fmt, .k = k.get(), .v = v.get(), .slots_dev = slots.get(),
            .bucket_slots = 1, .max_rows = rows,
            .k_sink_base = base, .v_sink_base = base + sink,
            .sink_slot_stride_bytes = slot_bytes,
            .k_win_base = base + 2 * sink, .v_win_base = base + 2 * sink + ring,
            .win_slot_stride_bytes = slot_bytes, .seal_kv_stash = stash.get()};
        attn::gqa_pack_kv_slots(pack, stream);
        CUDA_CHECK(cudaMemcpyAsync(snapshot.get(), cache.get(), cache.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        attn::GqaSealCommitSlots commit{
            .layers = 1, .slots_dev = slots.get(), .slot_accepted_dev = accepted.get(),
            .bucket_slots = 1, .sink_slot_stride_bytes = slot_bytes,
            .win_slot_stride_bytes = slot_bytes};
        commit.seal_kv_stash[0] = stash.get();
        commit.k_sink_base[0] = pack.k_sink_base;
        commit.v_sink_base[0] = pack.v_sink_base;
        commit.k_win_base[0] = pack.k_win_base;
        commit.v_win_base[0] = pack.v_win_base;
        attn::gqa_seal_commit_slots(commit, stream);
    }

    void check(const Trial& t, const Words& expected) const {
        SEPPIA_TEST_CHECK(stash.download() == expected);
        const auto before = snapshot.download();
        const auto after = cache.download();
        SEPPIA_TEST_CHECK(std::all_of(before.begin(), before.begin() + slot_words,
                                      [](uint16_t w) { return w == 0x5555; }));
        SEPPIA_TEST_CHECK(std::all_of(before.begin() + slot_words, before.end(),
                                      [&](uint16_t w) { return w == t.poison * 0x101; }));
        SEPPIA_TEST_CHECK(std::equal(before.begin(), before.begin() + slot_words, after.begin()));
        const auto active = std::span(after).subspan(slot_words);
        check_cache(t, 0, active.first(sink));
        check_cache(t, 1, active.subspan(sink, sink));
        check_cache(t, 2, active.subspan(2 * sink, ring));
        check_cache(t, 3, active.last(ring));
    }
};

void kernels_by_width(const GpuContext& gpu, kv::Format fmt, bool graph) {
    Buffers buffers;
    const auto stream = gpu.stream.get();
    auto run = [&] { buffers.launch(fmt, stream); };
    cuda::Graph captured;
    if (graph) {
        captured.capture(stream, run);
        captured.instantiate(stream);
    }
    constexpr std::array<int, 8> buckets{7, 8, 16, 20, 24, 32, 48, 64};
    for (int live = 7; live <= 64; ++live) {
        const int bucket = *std::lower_bound(buckets.begin(), buckets.end(), live);
        const nn::StepKey key{
            .bucket_rows = static_cast<uint16_t>(q4::pick_solo_verify_rows(live)),
            .bucket_slots = 1,
            .head_kind = static_cast<uint8_t>(nn::StepHeadKind::pruned_argmax),
            .step_kind = static_cast<uint8_t>(nn::StepKind::solo_verify_only),
            .flags = q4::k_step_flag_paged,
        };
        SEPPIA_TEST_EQ(key.bucket_rows, bucket);
        SEPPIA_TEST_EQ(q4::step_key_uses_solo_stash(key, fmt, 1), live > 8);
        if (live <= 8) continue;
        const int partial = live == 12 ? 8 : live == 64 ? 14 : live / 2;
        const int pos = live == 64 ? 62 : live == 12 ? 117 : 126 + live % 5;
        for (int keep : {1, partial, live}) {
            const Trial t{pos, live, bucket, keep, k_anchor + keep + live,
                          static_cast<uint8_t>(0x20 + (live + keep) % 12)};
            const Words expected = buffers.stage(t, stream);
            if (graph) captured.launch(stream);
            else run();
            gpu.sync();
            try {
                buffers.check(t, expected);
            } catch (const test::Failure&) {
                t.print(fmt, graph);
                throw;
            }
        }
    }
    std::printf("slots fmt=%s graph=%d live=9..64 cases=168\n", kv::name_of(fmt).data(), graph);
}

void write_corpus(const std::filesystem::path& path) {
    std::vector<int32_t> corpus;
    for (int keep = 1; keep <= 64; ++keep) {
        std::array<int32_t, 76> tokens{};
        std::iota(tokens.begin(), tokens.begin() + 12, 300 + keep);
        std::iota(tokens.begin() + 12, tokens.end(), k_anchor + keep);
        if (keep < 64) tokens[12 + keep] = 499;
        corpus.insert(corpus.end(), tokens.begin(), tokens.end());
        corpus.push_back(-1);
    }
    spec::SuffixIndex::write_corpus_file(path, corpus);
}

models::RuntimeConfig config(const GpuContext& gpu, const std::filesystem::path& path,
                             kv::Format fmt, bool graph) {
    models::RuntimeConfig cfg{};
    auto& m = cfg.model;
    m = ModelConfig::qwen4_35b_a3b();
    m.num_layers = m.num_visits = m.full_visits = m.full_attn_interval = 1;
    m.ple_layer_idx = -1;
    m.hidden = k_hidden;
    m.vocab_size = m.vocab_padded = k_vocab;
    m.experts = 16;
    m.has_vision = m.has_mtp = false;
    m.indexer_budget = k_indexer_budget;
    cfg.model_path = path;
    cfg.facts = gpu.facts;
    mem::Overrides o{};
    o.dense = weights::QuantFormat::bf16;
    o.kv = fmt;
    cfg.profile = mem::pick(cfg.facts, mem::Preset::auto_pick, o, m);
    cfg.profile.prefill_chunk_tokens = 128;
    cfg.policy.wproj.assign(1, weights::QuantFormat::bf16);
    cfg.policy.wo = cfg.policy.wproj;
    cfg.policy.w13_expert.assign(1, weights::QuantFormat::q8_0);
    cfg.policy.w2_expert = cfg.policy.w13_expert;
    cfg.policy.head = cfg.policy.embed = weights::QuantFormat::bf16;
    cfg.max_ctx_tokens = cfg.cap_ctx_tokens = 1024;
    cfg.use_cuda_graphs = graph;
    cfg.use_pruned_unembed = true;
    cfg.enable_spec = true;
    return cfg;
}

void run_round(q4::Model& rt, spec::Drafter& drafter, DeviceArray<float>& first,
               const Trial& t, bool graph, bool repeat, bool stop) {
    const auto stream = rt.stream();
    std::vector<int32_t> pages(32);
    std::iota(pages.rbegin(), pages.rend(), 0);
    rt.reset_slot(0);
    rt.set_slot_pages(0, pages);
    models::StateBundle bundle{};
    SEPPIA_TEST_CHECK(rt.describe_state_bundle({}, nn::SlotRef{0}, bundle));
    SEPPIA_TEST_EQ(bundle.vram_segments.segments.size(), 5u);
    for (int i = 0; i < 4; ++i) {
        const auto seg = bundle.vram_segments.segments[i];
        CUDA_CHECK(cudaMemsetAsync(seg.ptr, t.poison, seg.bytes, stream));
    }
    std::vector<float> logits(k_vocab);
    logits[t.anchor] = 1.0f;
    first.upload(logits);
    std::vector<int32_t> prompt(t.pos);
    std::iota(prompt.end() - 12, prompt.end(), 300 + t.anchor - k_anchor);
    drafter.reset(stream);
    drafter.note_prompt(prompt, nullptr, 0, stream);
    drafter.on_wide_round(15, 15);
    drafter.on_wide_round(31, 31);
    perf::state().reset();
    Sampling sample{};
    sample.temperature = 0;
    sample.seed = 1;
    std::vector<int32_t> ids;
    const std::array<int32_t, 1> stops{t.anchor + t.keep};
    const auto collect_ids = [&](std::span<const int32_t> out) {
        ids.insert(ids.end(), out.begin(), out.end());
        return ids.size() == 1;
    };
    const auto stats = rt.run_spec_decode(
        models::SpecRequest{
            .first_logits_dev = first.get(),
            .start_pos = t.pos,
            .max_new_tokens = t.live + 1,
            .sampling = sample,
            .stop_ids = std::span(stops).first(stop ? 1 : 0),
            .drafter = &drafter,
        },
        collect_ids);
    cuda::sync_download(stream);
    SEPPIA_TEST_EQ(stats.rounds, 1);
    SEPPIA_TEST_EQ(stats.draft_tokens, t.live - 1);
    SEPPIA_TEST_EQ(stats.accepted_tokens, (stop ? t.live : t.keep) - 1);
    SEPPIA_TEST_EQ(stats.generated_tokens, t.keep + 1);
    SEPPIA_TEST_EQ(ids.size(), static_cast<std::size_t>(t.keep + 1));
    for (int i = 0; i <= t.keep; ++i) SEPPIA_TEST_EQ(ids[i], t.anchor + i);
    const auto finish = stop               ? FinishReason::stop
                        : t.keep == t.live ? FinishReason::length
                                           : FinishReason::cancelled;
    SEPPIA_TEST_CHECK(stats.finish == finish);
    SEPPIA_TEST_EQ(perf::state().spec_graph().replays.load(), static_cast<int>(graph));
    if (repeat) SEPPIA_TEST_EQ(perf::state().spec_graph().captures.load(), 0);
    for (int i = 0; i < 4; ++i) {
        const auto seg = bundle.vram_segments.segments[i];
        Words words(seg.bytes / sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpy(words.data(), seg.ptr, seg.bytes, cudaMemcpyDeviceToHost));
        check_cache(t, i, words);
    }
}

void runtime(const GpuContext& gpu, const std::filesystem::path& path,
             const std::filesystem::path& corpus, kv::Format fmt, bool graph) {
    q4::Model rt(config(gpu, path, fmt, graph), weights::edit::Plan{});
    rt.init_batch_pool(mem::PoolConfig{
        .max_slots = 2, .kv = {.reserved_pages = 64, .initial_mapped_pages = 64},
        .checkpoint_slots = 1, .max_spec_verify_rows = 64});
    SEPPIA_TEST_CHECK(rt.pruned_unembed_active());
    spec::Settings settings{};
    settings.suffix_corpus_path = corpus;
    auto drafter = spec::make_suffix_drafter(settings, 1024, rt.stream(), k_vocab);
    DeviceArray<float> first(k_vocab);
    for (int width : {16, 32, 7, 8}) {
        int count = 0;
        std::array<bool, 2> seen{};
        auto check = [&](int keep, bool stop = false) {
            const int pos = keep == 14 ? 62 : keep == 8 ? 117 : 127 + keep % 3;
            const Trial t{pos, width, width, keep, k_anchor + (stop ? width : keep),
                          static_cast<uint8_t>(0x30 + count % 12)};
            const bool sparse = pos + width > k_indexer_budget;
            try {
                run_round(rt, *drafter, first, t, graph, seen[sparse], stop);
                seen[sparse] = true;
            } catch (const std::exception&) {
                t.print(fmt, graph);
                throw;
            }
            ++count;
        };
        if (width <= 8) {
            check(width);
        } else {
            check(8);
            for (int keep = 1; keep <= width; ++keep) check(keep);
            check(8, true);
            check(14);
        }
        std::printf("runtime fmt=%s graph=%d width=%d rounds=%d\n",
                    kv::name_of(fmt).data(), graph, width, count);
    }
    {
        const Trial t{117, 32, 32, 8, k_anchor + 64, 0x3A};
        const auto stream = rt.stream();
        std::vector<int32_t> pages(32);
        std::iota(pages.rbegin(), pages.rend(), 0);
        rt.reset_slot(0);
        rt.set_slot_pages(0, pages);
        std::vector<float> logits(k_vocab);
        logits[t.anchor] = 1.0f;
        first.upload(logits);
        std::vector<int32_t> prompt(t.pos);
        std::iota(prompt.end() - 12, prompt.end(), 300 + t.anchor - k_anchor);
        drafter->reset(stream);
        drafter->note_prompt(prompt, nullptr, 0, stream);
        drafter->on_wide_round(15, 15);
        drafter->on_wide_round(31, 31);
        Sampling sample{};
        sample.temperature = 0;
        sample.seed = 1;
        int seen_ids = 0;
        const auto on_tok = [&](std::span<const int32_t> out) {
            seen_ids += static_cast<int>(out.size());
            return seen_ids == 1;
        };
        const auto stats = rt.run_spec_decode(
            models::SpecRequest{
                .first_logits_dev = first.get(),
                .start_pos = t.pos,
                .max_new_tokens = 65,
                .sampling = sample,
                .drafter = drafter.get(),
            },
            on_tok);
        cuda::sync_download(stream);
        SEPPIA_TEST_EQ(stats.rounds, 1);
        SEPPIA_TEST_EQ(stats.draft_tokens, 31);
    }
}

}  // namespace

int main() {
    if (!require_gpu()) return test::k_skip_code;
    return test::run("qwen4_wide_seal", [] {
        GpuContext gpu;
        test::TempDir tmp("seppia_wide_seal");
        const auto path = tmp.child("transition.gguf");
        const auto corpus = tmp.child("draft.bin");
        write_transition_model(path);
        write_corpus(corpus);
        for (auto fmt : {kv::Format::seal3, kv::Format::seal2,
                         kv::Format::seal4, kv::Format::seal42}) {
            for (bool graph : {false, true}) {
                runtime(gpu, path, corpus, fmt, graph);
                kernels_by_width(gpu, fmt, graph);
            }
        }
    });
}
