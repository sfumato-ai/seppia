#include "l0_harness.h"

#include "cuda/arena.h"
#include "cuda/check.h"
#include "cuda/stream.h"
#include "nn/sampler.h"
#include "seppia/spec.h"
#include "spec/mtp.h"
#include "spec/suffix.h"
#include "spec/verify.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;

namespace {

constexpr int k_hidden = 4;
constexpr int k_ctx = 64;
constexpr int k_vocab = 256;
constexpr int k_max_steps = 3;

std::array<uint16_t, k_hidden> tap_row_for_pos(int pos) noexcept {
    return {
        static_cast<uint16_t>(pos + 1),
        static_cast<uint16_t>(pos + 101),
        static_cast<uint16_t>(pos + 201),
        static_cast<uint16_t>(pos + 301),
    };
}

class ParityMtpBackend final : public spec::MtpBackend {
  public:
    ParityMtpBackend(const uint16_t* stable_taps, Stream stream)
        : stable_taps_(stable_taps),
          fixed_arena_(4096),
          scratch_arena_(4096) {
        dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(0));
        dev_h_cur_ = reinterpret_cast<nn::TapScalar*>(fixed_arena_.at(256));
        const std::array<int32_t, k_max_steps> fixed_drafts{200, 201, 202};
        CUDA_CHECK(cudaMemcpyAsync(dev_draft_tokens_, fixed_drafts.data(),
                                   fixed_drafts.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream));
        refresh_buffers();
    }

    int kv_only_calls = 0;
    int kv_only_tokens = 0;
    int step_calls = 0;

    void reset_counters() noexcept {
        kv_only_calls = 0;
        kv_only_tokens = 0;
        step_calls = 0;
    }

    const spec::MtpSlotPool* pool() const noexcept { return pool_; }

    spec::MtpSlotPoolSpec plan_pool(int slot0_ctx, std::size_t, int) const noexcept override {
        const int eff_ctx = std::max(slot0_ctx, k_ctx);
        spec::MtpSlotPoolSpec sp{};
        sp.max_slots = 2;
        sp.min_slots = 1;
        sp.slot0_ctx_tokens = eff_ctx;
        sp.extra_slot_ctx_tokens = eff_ctx;
        sp.slot0_planes = spec::MtpPlaneBytes{
            .k_bytes = static_cast<std::size_t>(eff_ctx) * k_hidden * sizeof(uint16_t),
            .v_bytes = static_cast<std::size_t>(eff_ctx) * sizeof(int32_t),
        };
        sp.extra_planes = sp.slot0_planes;
        sp.pending_h_bytes = static_cast<std::size_t>(k_hidden) * sizeof(uint16_t);
        sp.extra_vram_budget_bytes = std::size_t{1} << 20;
        sp.paged_kv = false;
        return sp;
    }

    void bind_pool(const spec::MtpSlotPool& rebuilt) override {
        pool_ = &rebuilt;
        refresh_buffers();
    }

    void emit_kv_only(nn::Ctx& c, const spec::MtpKvArgs& args) override {
        if (c.is_measuring() || args.slots_dev != nullptr || pool_ == nullptr || args.tokens <= 0) {
            return;
        }
        ++kv_only_calls;
        kv_only_tokens += args.tokens;
        const spec::MtpSlotView sv = pool_->slot(args.slot_id);
        const int ring_len = sv.window.max_ctx;
        for (int i = 0; i < args.tokens; ++i) {
            const int cell = (args.cell0 + i) % ring_len;
            auto* dst_k = static_cast<uint16_t*>(sv.kv_k) + static_cast<std::size_t>(cell) * k_hidden;
            auto* dst_v = static_cast<int32_t*>(sv.kv_v) + static_cast<std::size_t>(cell);
            const auto* src_h =
                reinterpret_cast<const uint16_t*>(args.h_in.data) +
                static_cast<std::size_t>(i) * k_hidden;
            CUDA_CHECK(cudaMemcpyAsync(dst_k, src_h, k_hidden * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
            if (args.tok_dev != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(dst_v, args.tok_dev + i, sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, c.stream));
            } else if (i < static_cast<int>(args.host_tokens.size())) {
                const int32_t tok = args.host_tokens[static_cast<std::size_t>(i)];
                CUDA_CHECK(cudaMemcpyAsync(dst_v, &tok, sizeof(int32_t), cudaMemcpyHostToDevice,
                                           c.stream));
            }
        }
    }

    void emit_step(nn::Ctx& c, const spec::MtpStepArgs& args) override {
        if (c.is_measuring() || args.slots_dev != nullptr || pool_ == nullptr) return;
        ++step_calls;
        const spec::MtpSlotView sv = pool_->slot(0);
        int64_t pos = 0;
        if (args.solo_pos_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(&pos, args.solo_pos_dev, sizeof(int64_t),
                                       cudaMemcpyDeviceToHost, c.stream));
            cuda::sync_download(c.stream);
        }
        const int cell = static_cast<int>(pos % sv.window.max_ctx);
        auto* dst_k = static_cast<uint16_t*>(sv.kv_k) + static_cast<std::size_t>(cell) * k_hidden;
        auto* dst_v = static_cast<int32_t*>(sv.kv_v) + static_cast<std::size_t>(cell);
        CUDA_CHECK(cudaMemcpyAsync(dst_k, args.h_in.data, k_hidden * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, c.stream));
        if (args.tok_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(dst_v, args.tok_dev, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
        if (args.h_out_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(args.h_out_dev, args.h_in.data,
                                       k_hidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                       c.stream));
        }
    }

  private:
    void refresh_buffers() noexcept {
        buffers_.cfg = spec::MtpConfig{
            .hidden_row_elems = k_hidden,
            .max_steps = k_max_steps,
            .kv_chunk_tokens = 16,
            .max_decode_m = 8,
            .sanitize_placeholder_id = -1,
            .vocab_size = k_vocab,
            .zero_kv_on_reset = true,
            .embed_on_host = false,
            .graphs_enabled = false,
            .has_taps = true,
            .display_name = "parity-mtp",
            .family_tag = "parity::mtp",
            .fingerprint_hash = 0x5151ULL,
        };
        buffers_.dev_draft_tokens = dev_draft_tokens_;
        buffers_.dev_h_cur = dev_h_cur_;
        buffers_.stable_taps_ptr = stable_taps_;
        buffers_.scratch_base = scratch_arena_.data();
        buffers_.scratch_bytes = scratch_arena_.capacity_bytes();
    }

    const uint16_t* stable_taps_ = nullptr;
    const spec::MtpSlotPool* pool_ = nullptr;
    cuda::Arena fixed_arena_;
    cuda::Arena scratch_arena_;
    int32_t* dev_draft_tokens_ = nullptr;
    nn::TapScalar* dev_h_cur_ = nullptr;
};

struct KvSnapshot {
    std::vector<uint16_t> k;
    std::vector<int32_t> v;
};

KvSnapshot download_kv(const spec::MtpSlotPool& pool, int cells, Stream stream) {
    const spec::MtpSlotView sv = pool.slot(0);
    KvSnapshot snap{};
    snap.k.resize(static_cast<std::size_t>(cells) * k_hidden, 0);
    snap.v.resize(static_cast<std::size_t>(cells), 0);
    CUDA_CHECK(cudaMemcpyAsync(snap.k.data(), sv.kv_k, snap.k.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(snap.v.data(), sv.kv_v, snap.v.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return snap;
}

void verify_kv_cells(const KvSnapshot& snap, int cells, std::span<const int32_t> full_stream) {
    for (int p = 0; p < cells; ++p) {
        const auto want_h = tap_row_for_pos(p);
        for (int d = 0; d < k_hidden; ++d) {
            SEPPIA_TEST_EQ(snap.k[static_cast<std::size_t>(p * k_hidden + d)],
                           want_h[static_cast<std::size_t>(d)]);
        }
        SEPPIA_TEST_EQ(snap.v[static_cast<std::size_t>(p)],
                       full_stream[static_cast<std::size_t>(p + 1)]);
    }
}

void test_direct_commit_only_kv_parity(const GpuContext& ctx) {
    const Stream stream = ctx.stream.get();
    constexpr int k_total = 14;
    std::vector<int32_t> full_stream(k_total);
    std::vector<uint16_t> all_taps(static_cast<std::size_t>(k_total) * k_hidden);
    for (int i = 0; i < k_total; ++i) {
        full_stream[static_cast<std::size_t>(i)] = 10 + i;
        const auto row = tap_row_for_pos(i);
        std::copy(row.begin(), row.end(),
                  all_taps.begin() + static_cast<std::size_t>(i) * k_hidden);
    }
    DeviceArray<uint16_t> dev_taps(all_taps);

    auto make_drafter = [&](ParityMtpBackend*& out_backend) {
        auto b = std::make_unique<ParityMtpBackend>(dev_taps.get(), stream);
        out_backend = b.get();
        return std::make_unique<spec::MtpDrafter>(std::move(b), k_ctx, stream);
    };

    ParityMtpBackend* ref_b = nullptr;
    auto ref_d = make_drafter(ref_b);
    ref_d->reset(stream);
    ref_d->note_prompt(std::span<const int32_t>(full_stream).subspan(0, 8), dev_taps.get(), 0,
                       stream);
    (void)ref_d->propose(full_stream[8], 8, spec::DraftArgs{}, stream);
    (void)ref_d->advance(std::span<const int32_t>(full_stream).subspan(9, 2), nullptr,
                         dev_taps.get() + 8 * k_hidden, 9, spec::DraftArgs{}, stream);
    (void)ref_d->advance(std::span<const int32_t>(full_stream).subspan(11, 2), nullptr,
                         dev_taps.get() + 10 * k_hidden, 11, spec::DraftArgs{}, stream);
    const KvSnapshot ref_kv = download_kv(*ref_b->pool(), 12, stream);
    verify_kv_cells(ref_kv, 12, full_stream);

    ParityMtpBackend* suf_b = nullptr;
    auto suf_d = make_drafter(suf_b);
    suf_d->reset(stream);
    suf_d->note_prompt(std::span<const int32_t>(full_stream).subspan(0, 8), dev_taps.get(), 0,
                       stream);
    suf_b->reset_counters();
    (void)suf_d->propose(full_stream[8], 8, spec::DraftArgs{.commit_only = true}, stream);
    SEPPIA_TEST_EQ(suf_b->step_calls, 0);
    SEPPIA_TEST_EQ(suf_b->kv_only_tokens, 1);

    (void)suf_d->advance(std::span<const int32_t>(full_stream).subspan(9, 2), nullptr,
                         dev_taps.get() + 8 * k_hidden, 9, spec::DraftArgs{.commit_only = true},
                         stream);
    SEPPIA_TEST_EQ(suf_b->step_calls, 0);
    SEPPIA_TEST_EQ(suf_b->kv_only_tokens, 3);

    (void)suf_d->advance(std::span<const int32_t>(full_stream).subspan(11, 2), nullptr,
                         dev_taps.get() + 10 * k_hidden, 11, spec::DraftArgs{}, stream);
    SEPPIA_TEST_CHECK(suf_b->step_calls > 0);
    const KvSnapshot suf_kv = download_kv(*suf_b->pool(), 12, stream);
    verify_kv_cells(suf_kv, 12, full_stream);
    SEPPIA_TEST_CHECK(suf_kv.k == ref_kv.k);
    SEPPIA_TEST_CHECK(suf_kv.v == ref_kv.v);

    ParityMtpBackend* hole_b = nullptr;
    auto hole_d = make_drafter(hole_b);
    hole_d->reset(stream);
    hole_d->note_prompt(std::span<const int32_t>(full_stream).subspan(0, 8), dev_taps.get(), 0,
                        stream);
    (void)hole_d->advance(std::span<const int32_t>(full_stream).subspan(9, 2), nullptr,
                          dev_taps.get() + 8 * k_hidden, 9, spec::DraftArgs{.commit_only = true},
                          stream);
    const KvSnapshot hole_kv = download_kv(*hole_b->pool(), 10, stream);
    SEPPIA_TEST_EQ(hole_kv.k[7 * k_hidden], uint16_t{0});
    SEPPIA_TEST_EQ(hole_kv.v[7], int32_t{0});
    std::printf("PASS suffix_mtp_kv_parity direct commit_only round-0 & round-N + hole proof\n");
}

void test_run_verify_hybrid_kv_parity(const GpuContext& ctx) {
    const Stream stream = ctx.stream.get();
    const std::vector<int32_t> prompt = {
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
        11, 12, 13, 14, 15, 16, 17,
    };
    const std::vector<int32_t> target_gen = {
        18, 19, 20, 21, 22, 23, 24, 25, 26, 91, 92, 93, 94, 95,
    };
    std::vector<int32_t> full_stream = prompt;
    full_stream.insert(full_stream.end(), target_gen.begin(), target_gen.end());

    std::vector<uint16_t> all_taps(full_stream.size() * k_hidden);
    for (std::size_t i = 0; i < full_stream.size(); ++i) {
        const auto row = tap_row_for_pos(static_cast<int>(i));
        std::copy(row.begin(), row.end(), all_taps.begin() + i * k_hidden);
    }
    DeviceArray<uint16_t> dev_taps(all_taps);

    struct DeterministicVerifyModel final : public spec::VerifyModel {
        std::span<const int32_t> expected_stream;
        const uint16_t* all_taps_dev = nullptr;
        int rounds = 0;

        spec::VerifyCaps caps(const Sampling&, bool) const noexcept override {
            return spec::VerifyCaps::none;
        }

        spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                            spec::Drafter*) override {
            ++rounds;
            spec::VerifyStepOutcome out{};
            out.verified_rows = req.m;
            out.taps_dev = all_taps_dev + static_cast<std::size_t>(req.pos) * k_hidden;
            out.rng_counter_after = req.rng.counter;
            int acc = 0;
            const int k_draft = std::max(0, req.m - 1);
            while (acc < k_draft) {
                const int target_idx = req.pos + 1 + acc;
                if (target_idx >= static_cast<int>(expected_stream.size())) break;
                if (req.tokens[static_cast<std::size_t>(1 + acc)] !=
                    expected_stream[static_cast<std::size_t>(target_idx)]) {
                    break;
                }
                ++acc;
            }
            out.accepted = acc;
            const int bonus_idx = req.pos + 1 + acc;
            out.next_token = bonus_idx < static_cast<int>(expected_stream.size())
                                 ? expected_stream[static_cast<std::size_t>(bonus_idx)]
                                 : 99;
            return out;
        }

        void commit_and_overlap(const spec::StateCommit&,
                                FunctionRef<void()> overlap_fn) override {
            if (overlap_fn) overlap_fn();
        }
    };

    nn::SlotSampler sampler;
    sampler.init(k_vocab, 1, 8, stream, 0.0f, 0, 0);
    std::vector<float> first_logits(k_vocab, -10.0f);
    first_logits[static_cast<std::size_t>(target_gen[0])] = 10.0f;
    DeviceArray<float> dev_first_logits(first_logits);

    auto run_case = [&](bool with_suffix, KvSnapshot& out_kv, int& out_step_calls,
                        int& out_kv_only_tokens) {
        auto backend = std::make_unique<ParityMtpBackend>(dev_taps.get(), stream);
        ParityMtpBackend* raw_b = backend.get();
        spec::MtpDrafter mtp(std::move(backend), k_ctx, stream);
        mtp.reset(stream);
        mtp.note_prompt(prompt, dev_taps.get(), 0, stream);
        raw_b->reset_counters();

        spec::Settings ss{};
        ss.max_tokens = 3;
        auto suffix_pool = spec::make_suffix_pool(ss, k_ctx, -1, k_vocab);
        if (with_suffix) suffix_pool->slot(0).append(0, prompt);

        DeterministicVerifyModel vm{};
        vm.expected_stream = full_stream;
        vm.all_taps_dev = dev_taps.get();

        int cur_pos = static_cast<int>(prompt.size());
        const spec::VerifyConfig vcfg{
            .sampler = &sampler,
            .cur_pos = &cur_pos,
            .taps_dev = dev_taps.get(),
            .stream = stream,
            .vocab_size = k_vocab,
            .max_ctx_tokens = k_ctx,
            .max_decode_m = 8,
            .max_wide_rows = 8,
            .has_taps = true,
        };
        Sampling sampling{};
        sampling.temperature = 0.0f;
        std::vector<int32_t> emitted;
        const auto on_toks = [&](std::span<const int32_t> toks) {
            emitted.insert(emitted.end(), toks.begin(), toks.end());
            return true;
        };
        const spec::Stats stats = spec::run_verify(
            vm, vcfg, dev_first_logits.get(), static_cast<int>(prompt.size()),
            static_cast<int>(target_gen.size()), sampling, {},
            spec::Sources{&mtp, with_suffix ? suffix_pool.get() : nullptr}, on_toks, CancelToken{},
            prompt);
        SEPPIA_TEST_EQ(stats.generated_tokens, static_cast<int>(target_gen.size()));
        SEPPIA_TEST_CHECK(emitted == target_gen);
        out_step_calls = raw_b->step_calls;
        out_kv_only_tokens = raw_b->kv_only_tokens;
        const int committed_cells = static_cast<int>(full_stream.size()) - 2;
        out_kv = download_kv(*raw_b->pool(), committed_cells, stream);
        verify_kv_cells(out_kv, committed_cells, full_stream);
    };

    KvSnapshot ref_kv{};
    int ref_steps = 0;
    int ref_kv_only = 0;
    run_case(false, ref_kv, ref_steps, ref_kv_only);

    KvSnapshot hyb_kv{};
    int hyb_steps = 0;
    int hyb_kv_only = 0;
    run_case(true, hyb_kv, hyb_steps, hyb_kv_only);

    SEPPIA_TEST_CHECK(hyb_steps < ref_steps);
    SEPPIA_TEST_CHECK(hyb_kv_only > ref_kv_only);
    SEPPIA_TEST_CHECK(hyb_kv.k == ref_kv.k);
    SEPPIA_TEST_CHECK(hyb_kv.v == ref_kv.v);
    std::printf(
        "PASS suffix_mtp_kv_parity run_verify hybrid (steps=%d<%d kv_only=%d>%d bit-exact KV)\n",
        hyb_steps, ref_steps, hyb_kv_only, ref_kv_only);
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("suffix_mtp_kv_parity", [] {
        GpuContext ctx;
        VramScope vram;
        test_direct_commit_only_kv_parity(ctx);
        test_run_verify_hybrid_kv_parity(ctx);
        ctx.sync();
        vram.check_clean("suffix_mtp_kv_parity");
    });
}
