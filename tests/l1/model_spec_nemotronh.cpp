#include "l1_common.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "engine/live.h"
#include "engine/options.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"
#include "models/common/spec/draft_io.h"
#include "models/nemotronh/arch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

using Ids = std::vector<int32_t>;
using Slot = models::SlotRef;
constexpr Slot k_active{0};
constexpr Slot k_parent{0, models::SlotKind::checkpoint};
constexpr Slot k_copy{1, models::SlotKind::checkpoint};
constexpr std::array<int32_t, 24> k_question{
    10, 25708, 1010, 11, 1010, 10, 3263, 1010, 7493, 1395, 1032, 1050,
    1867, 1032, 1050, 1063, 11, 1010, 10, 1503, 19464, 1010, 12, 13};
constexpr std::array<int32_t, 8> k_expected{1050, 1867, 1032, 1050, 1376, 1032, 1052, 11};

struct Session {
    models::ModelRuntime& rt;
    draft::Drafter& df;

    void clear() {
        rt.reset_slot(0);
        df.reset_slot(0, rt.stream());
    }
    const float* prefill(std::span<const int32_t> ids, int start = 0) {
        const auto r = rt.prefill({.tokens = ids, .images = {}, .start_pos = start,
                                  .record_taps = true}, &df);
        SEPPIA_TEST_EQ(r.processed_tokens, static_cast<int>(ids.size()));
        SEPPIA_TEST_CHECK(r.last_logits_dev);
        return r.last_logits_dev;
    }
    std::vector<float> logits(const float* p) {
        std::vector<float> x(rt.vocab_size());
        rt.copy_logits_to_host(p, x);
        SEPPIA_TEST_CHECK(std::ranges::all_of(x, [](float v) { return std::isfinite(v); }));
        return x;
    }
    std::vector<std::byte> ring() {
        df.save_checkpoint(rt.stream());
        const auto views = df.checkpoint_read_spans();
        SEPPIA_TEST_EQ(views.size(), 1u);
        SEPPIA_TEST_EQ(views[0].packed_bytes(), 10u << 20);
        std::vector<std::byte> data(views[0].packed_bytes());
        CUDA_CHECK(cudaMemcpyAsync(data.data(), views[0].ptr, data.size(), cudaMemcpyDeviceToHost,
                                   rt.stream()));
        cuda::sync_download(rt.stream());
        return data;
    }
    Ids proposals(int pos) {
        const auto p = df.propose(1050, pos, 0, 23, rt.stream());
        Ids ids(p.max_tokens);
        int32_t count = 0;
        const int n = models::download_draft_tokens(p, p.max_tokens, &count, ids.data(), rt.stream());
        SEPPIA_TEST_EQ(n, 7);
        return ids;
    }
};

cuda::PackPlan describe_pages(Session& s, std::span<const int32_t> pages,
                              std::optional<Slot> state) {
    s.rt.prepare_page_transfer(s.rt.stream(), state);
    cuda::PackPlan plan;
    SEPPIA_TEST_CHECK(s.rt.describe_page_segments(pages, state, plan));
    return plan;
}

void unpack_page_window(Session& s, cuda::DmaBatch& dma, const cuda::PackPlan& plan,
                        std::optional<Slot> state, const std::byte* data, std::size_t bytes,
                        std::size_t offset) {
    cuda::unpack_segments_window(dma, plan.segments, data, bytes, offset, s.rt.stream());
    if (offset + bytes == plan.total_bytes) {
        s.rt.finalize_page_unpack(s.rt.stream(), state);
    }
}

void replay_verifier(Session& s, const Ids& reference, int rounds, int accepted) {
    s.clear();
    const auto* first = s.prefill(k_question);
    perf::RequestScope scope;
    Ids tokens;
    const auto warm = s.rt.run_spec_decode(
        first, static_cast<int>(k_question.size()), static_cast<int>(reference.size()),
        greedy_sampling(), {}, s.df, [&](std::span<const int32_t> ids) {
            tokens.insert(tokens.end(), ids.begin(), ids.end());
            return true;
        }, {}, k_question);
    SEPPIA_TEST_CHECK(tokens == reference);
    SEPPIA_TEST_EQ(warm.rounds, rounds);
    SEPPIA_TEST_EQ(warm.accepted_tokens, accepted);
    SEPPIA_TEST_CHECK(scope.spec_seen && !scope.spec_off && !scope.spec_warn_off);
    SEPPIA_TEST_EQ(scope.spec_captures, 0);
    SEPPIA_TEST_CHECK(scope.spec_replays >= rounds && scope.spec_replays > 0);
    std::printf("warm verifier captures=%d replays=%d\n", scope.spec_captures, scope.spec_replays);
}

void graph_shapes(Session& s) {
    const VramScope before;
    s.clear();
    s.prefill(k_question);
    for (int i = 0; i < 4; ++i) {
        s.rt.decode_logits(k_expected[i], static_cast<int>(k_question.size()) + i);
    }
    unsigned widths = 0, rollbacks = 0;
    const auto run = [&](std::span<const int32_t> prompt, int limit) {
        s.clear();
        const auto* first = s.prefill(prompt);
        int rows = 0;
        models::SpecRoundHook hook{};
        hook.before_round = [&](int, int n) {
            SEPPIA_TEST_CHECK(n >= 1 && n <= 8);
            rows = n;
            widths |= 1u << (n - 1);
            return true;
        };
        hook.after_round = [&](int, std::span<const int32_t> kept) {
            SEPPIA_TEST_CHECK(!kept.empty() && static_cast<int>(kept.size()) <= rows);
            if (static_cast<int>(kept.size()) < rows) rollbacks |= 1u << (kept.size() - 1);
            return true;
        };
        Ids tokens;
        s.rt.run_spec_decode(first, static_cast<int>(prompt.size()), limit, greedy_sampling(), {}, s.df,
                             [&](std::span<const int32_t> piece) {
                                 tokens.insert(tokens.end(), piece.begin(), piece.end());
                                 return true;
                             }, {}, prompt, &hook);
        SEPPIA_TEST_EQ(static_cast<int>(tokens.size()), limit);
        return tokens;
    };
    perf::RequestScope capture;
    const auto reference = run(k_question, 192);
    for (int limit = 2; limit <= 9; ++limit) {
        const auto tail = run(k_question, limit);
        SEPPIA_TEST_CHECK(std::equal(tail.begin(), tail.end(), reference.begin()));
    }
    for (int i = 0; i < 24 && rollbacks != 127; ++i) {
        Ids prefix(k_question.begin(), k_question.end());
        prefix.insert(prefix.end(), reference.begin(), reference.begin() + 1 + 3 * i);
        run(prefix, 16);
    }
    cuda::sync_download(s.rt.stream());
    SEPPIA_TEST_CHECK(capture.spec_seen && !capture.spec_off && !capture.spec_warn_off);
    const VramScope warm;
    perf::RequestScope scope;
    SEPPIA_TEST_CHECK(run(k_question, 192) == reference);
    cuda::sync_download(s.rt.stream());
    const double delta = (static_cast<double>(before.free0_bytes) - static_cast<double>(warm.free0_bytes)) / (1u << 20);
    std::printf("verify_mask=%u rollback_mask=%u warmup_delta_mib=%.1f replays=%d\n",
                widths, rollbacks, delta, scope.spec_replays);
    SEPPIA_TEST_EQ(widths, 255u);
    SEPPIA_TEST_EQ(rollbacks, 127u);
    SEPPIA_TEST_EQ(scope.spec_captures, 0);
    SEPPIA_TEST_CHECK(scope.spec_replays > 0 && !scope.spec_off && !scope.spec_warn_off);
    warm.check_clean("nemotronh repeated graph shapes");
}

void branch(Session& s) {
    constexpr int common = 2080;
    const auto prefix = make_random_ids(35, common);
    const auto edit = make_random_ids(37, 9);
    s.clear();
    s.prefill(prefix);
    s.rt.copy_slot(k_parent, k_active);
    s.rt.copy_slot(k_copy, k_parent);
    const auto parent_ring = s.ring();
    const auto reference = s.logits(s.prefill(edit, common));
    const auto full_ring = s.ring();
    const auto expected = s.proposals(common + 9);
    s.clear();
    std::array<int32_t, 32> other{};
    std::iota(other.begin(), other.end(), 180);
    s.rt.set_slot_pages(0, other);
    s.prefill(make_random_ids(3, 384));
    s.rt.copy_slot(k_parent, k_active);
    SEPPIA_TEST_CHECK(s.ring() != parent_ring);
    const auto previous = s.df.context_tokens();
    const Ids before(previous.begin(), previous.end());
    SEPPIA_TEST_CHECK(dflash2::can_adopt_at(s.df, before, 384));
    s.rt.reset_slot(0);
    s.rt.copy_slot(k_active, k_copy);
    s.rt.copy_slot(k_parent, k_active);
    SEPPIA_TEST_CHECK(std::ranges::equal(s.df.context_tokens(), before));
    s.clear();
    s.rt.copy_slot(k_active, k_parent);
    s.df.reset_slot(0, s.rt.stream());
    SEPPIA_TEST_CHECK(s.logits(s.prefill(edit, common)) == reference);
    SEPPIA_TEST_CHECK(s.ring() == full_ring);
    SEPPIA_TEST_CHECK(s.proposals(common + 9) == expected);
}

void reject_bad_metadata(Session& s, std::span<const int32_t> pages,
                         std::span<const int32_t> metadata) {
    const int position = static_cast<int>(pages.size()) * models::nemotronh::k_page;
    SEPPIA_TEST_CHECK(metadata.size() > 3u + dflash2::k_checkpoint_position);
    SEPPIA_TEST_EQ(metadata[1], position);
    SEPPIA_TEST_EQ(metadata[2], static_cast<int32_t>(metadata.size() - 3u));
    const auto meta = metadata.subspan(3);
    SEPPIA_TEST_CHECK(dflash2::can_adopt_at(s.df, meta, position));

    auto bad_position = Ids(metadata.begin(), metadata.end());
    bad_position[1] += 1;
    SEPPIA_TEST_CHECK(!dflash2::can_adopt_at(s.df, meta, position + 1));

    s.clear();
    s.rt.prepare_page_transfer(s.rt.stream(), k_active);
    const auto active_before = s.rt.pack_slot_metadata(k_active);
    SEPPIA_TEST_THROWS(s.rt.unpack_slot_metadata(k_active, bad_position),
                       std::invalid_argument);
    SEPPIA_TEST_CHECK(s.rt.pack_slot_metadata(k_active) == active_before);
    SEPPIA_TEST_THROWS(s.rt.copy_slot(k_copy, k_active), std::invalid_argument);
    const auto parent_before = s.rt.pack_slot_metadata(k_parent);
    SEPPIA_TEST_THROWS(s.rt.unpack_slot_metadata(k_parent, bad_position),
                       std::invalid_argument);
    SEPPIA_TEST_CHECK(s.rt.pack_slot_metadata(k_parent) == parent_before);

    auto bad_meta = Ids(metadata.begin(), metadata.end());
    bad_meta[3u + dflash2::k_checkpoint_position] += models::nemotronh::k_page;
    SEPPIA_TEST_CHECK(!dflash2::can_adopt_at(s.df, std::span(bad_meta).subspan(3), position));
    s.clear();
    s.rt.prepare_page_transfer(s.rt.stream(), k_active);
    const auto active_before_meta = s.rt.pack_slot_metadata(k_active);
    SEPPIA_TEST_THROWS(s.rt.unpack_slot_metadata(k_active, bad_meta), std::invalid_argument);
    SEPPIA_TEST_CHECK(s.rt.pack_slot_metadata(k_active) == active_before_meta);
    SEPPIA_TEST_THROWS(s.rt.unpack_slot_metadata(k_parent, bad_meta), std::invalid_argument);
    SEPPIA_TEST_CHECK(s.rt.pack_slot_metadata(k_parent) == parent_before);

    auto truncated = Ids(metadata.begin(), metadata.end() - 1);
    SEPPIA_TEST_THROWS(s.rt.unpack_slot_metadata(k_active, truncated), std::invalid_argument);
    auto bad_magic = Ids(metadata.begin(), metadata.end());
    bad_magic[0] ^= 1;
    SEPPIA_TEST_THROWS(s.rt.unpack_slot_metadata(k_active, bad_magic), std::invalid_argument);
    SEPPIA_TEST_CHECK(s.rt.pack_slot_metadata(k_active) == active_before_meta);
    SEPPIA_TEST_THROWS(s.rt.set_inputs(std::span(k_question).first(1), -1),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(s.rt.prefill({.tokens = {}, .images = {}, .start_pos = -1}, &s.df),
                       std::invalid_argument);

    s.rt.copy_slot(k_active, k_parent);
    const auto* first = s.rt.decode_logits(0, position);
    SEPPIA_TEST_CHECK(first != nullptr);
    Ids emitted;
    const auto spec = s.rt.run_spec_decode(
        first, position + 1, 2, greedy_sampling(), {}, s.df,
        [&](std::span<const int32_t> ids) {
            emitted.insert(emitted.end(), ids.begin(), ids.end());
            return true;
        },
        {});
    SEPPIA_TEST_EQ(static_cast<int>(emitted.size()), 2);
    SEPPIA_TEST_EQ(spec.generated_tokens, 2);
}

void park(Session& s) {
    const auto prefix = make_random_ids(127, 256);
    const auto tail = make_random_ids(128, 13);
    std::array<int32_t, 16> pages{};
    std::iota(pages.begin(), pages.end(), 0);
    s.clear();
    s.prefill(prefix);
    s.rt.copy_slot(k_parent, k_active);
    const auto metadata = s.rt.pack_slot_metadata(k_parent);
    SEPPIA_TEST_EQ(metadata[1], static_cast<int32_t>(pages.size() * models::nemotronh::k_page));
    auto plan = describe_pages(s, pages, k_parent);
    const auto total = plan.total_bytes;
    const auto b = s.rt.batch_spec();
    SEPPIA_TEST_EQ(total, pages.size() * b.kv_page_bytes + b.checkpoint_bytes);
    cuda::DeviceBuffer buffer(total);
    auto* data = static_cast<std::byte*>(buffer.data());
    cuda::DmaBatch dma;
    std::size_t start = 0;
    for (auto end : {total / 3, total - (3u << 20), total - 2, total}) {
        SEPPIA_TEST_EQ(cuda::pack_segments_window(dma, plan.segments, data + start,
                                                  end - start, start, s.rt.stream()),
                       end - start);
        start = end;
    }
    const auto read = [&] {
        std::vector<std::byte> bytes(total);
        CUDA_CHECK(cudaMemcpyAsync(bytes.data(), data, total, cudaMemcpyDeviceToHost, s.rt.stream()));
        cuda::sync_download(s.rt.stream());
        return bytes;
    };
    const auto original = read();
    const auto cold = s.logits(s.prefill(tail, 256));
    const auto reference = s.ring();
    SEPPIA_TEST_EQ(b.checkpoint_bytes, b.slot_state_bytes + reference.size());
    const auto proposed = s.proposals(269);
    s.clear();
    s.prefill(make_random_ids(33, 320));
    const auto live_meta = s.rt.pack_slot_metadata(k_active);
    SEPPIA_TEST_EQ(live_meta[1], 320);
    SEPPIA_TEST_CHECK(dflash2::can_adopt_at(s.df, std::span(live_meta).subspan(3), 320));
    s.clear();
    s.prefill(make_random_ids(34, 320));
    // Interleave another slot's descriptors and host metadata; the parent's remain isolated.
    const auto active_plan = describe_pages(s, pages, k_active);
    SEPPIA_TEST_EQ(active_plan.total_bytes, total);
    cuda::DeviceBuffer active_buffer(total);
    SEPPIA_TEST_EQ(cuda::pack_segments_window(dma, active_plan.segments, active_buffer.data(),
                                              total, 0, s.rt.stream()),
                   total);
    std::vector<std::byte> active_bytes(total);
    CUDA_CHECK(cudaMemcpyAsync(active_bytes.data(), active_buffer.data(), total,
                               cudaMemcpyDeviceToHost, s.rt.stream()));
    cuda::sync_download(s.rt.stream());
    const auto active_ring = s.ring();
    SEPPIA_TEST_CHECK(std::equal(active_ring.begin(), active_ring.end(),
                                 active_bytes.end() - static_cast<std::ptrdiff_t>(active_ring.size())));
    const auto active_meta = s.rt.pack_slot_metadata(k_active);
    SEPPIA_TEST_EQ(active_meta[1], 320);
    SEPPIA_TEST_CHECK(dflash2::can_adopt_at(s.df, std::span(active_meta).subspan(3), 320));
    SEPPIA_TEST_EQ(plan.segments.back().bytes, reference.size());
    SEPPIA_TEST_EQ(s.rt.pack_slot_metadata(k_parent), metadata);
    std::reverse(pages.begin(), pages.end());
    s.rt.set_slot_pages(0, pages);
    auto restore_plan = describe_pages(s, pages, k_active);
    SEPPIA_TEST_EQ(restore_plan.total_bytes, total);
    start = 0;
    for (auto end : {total / 2, total - (2u << 20), total - 1, total}) {
        unpack_page_window(s, dma, restore_plan, k_active, data + start, end - start, start);
        start = end;
    }
    s.rt.unpack_slot_metadata(k_active, metadata);
    SEPPIA_TEST_EQ(s.rt.pack_slot_metadata(k_active), metadata);
    auto repack_plan = describe_pages(s, pages, k_active);
    SEPPIA_TEST_EQ(cuda::pack_segments_window(dma, repack_plan.segments, data, total, 0,
                                              s.rt.stream()),
                   total);
    SEPPIA_TEST_CHECK(read() == original);
    SEPPIA_TEST_CHECK(dflash2::can_adopt_at(s.df, s.df.context_tokens(), 320));
    s.clear();
    s.rt.set_slot_pages(0, pages);
    auto replay_plan = describe_pages(s, pages, k_active);
    start = 0;
    for (auto end : {total / 4, total - 1, total}) {
        unpack_page_window(s, dma, replay_plan, k_active, data + start, end - start, start);
        start = end;
    }
    s.rt.unpack_slot_metadata(k_active, metadata);
    s.df.reset_slot(0, s.rt.stream());
    SEPPIA_TEST_CHECK(s.logits(s.prefill(tail, 256)) == cold);
    SEPPIA_TEST_CHECK(s.ring() == reference);
    SEPPIA_TEST_CHECK(s.proposals(269) == proposed);
    SEPPIA_TEST_THROWS(cuda::unpack_segments_window(dma, replay_plan.segments, data, 3,
                                                    total - 2, s.rt.stream()),
                       std::invalid_argument);
    reject_bad_metadata(s, pages, metadata);
    const std::array<int32_t, 2> bad_pages{-1, 0};
    cuda::PackPlan bad_plan;
    SEPPIA_TEST_THROWS(s.rt.describe_page_segments(bad_pages, k_active, bad_plan),
                       std::out_of_range);
}

void verify(Session& s) {
    s.clear();
    const auto* start = s.prefill(k_question);
    std::vector<int32_t> tokens;
    int proposed = 0, zero = 0, partial = 0, full = 0, width = 0;
    models::SpecRoundHook hook{};
    hook.before_round = [&](int pos, int rows) {
        SEPPIA_TEST_EQ(pos + 1, static_cast<int>(k_question.size() + tokens.size()));
        SEPPIA_TEST_CHECK(rows >= 1 && rows <= 8);
        proposed += rows - 1;
        width = rows;
        return true;
    };
    hook.after_round = [&](int pos, std::span<const int32_t> t) {
        SEPPIA_TEST_EQ(pos + 1, static_cast<int>(k_question.size() + tokens.size()));
        if (width > 1) {
            if (t.size() == 1) ++zero;
            else if (static_cast<int>(t.size()) == width) ++full;
            else ++partial;
        }
        return true;
    };
    const auto spec = s.rt.run_spec_decode(
        start, static_cast<int>(k_question.size()), 96, greedy_sampling(), {}, s.df,
        [&](std::span<const int32_t> t) {
            tokens.insert(tokens.end(), t.begin(), t.end());
            return true;
        }, {}, k_question, &hook);
    SEPPIA_TEST_EQ(spec.generated_tokens, 96);
    SEPPIA_TEST_EQ(tokens.size(), 96u);
    SEPPIA_TEST_CHECK(std::ranges::equal(k_expected, std::span(tokens).first(8)));
    SEPPIA_TEST_CHECK(proposed > 0 && spec.accepted_tokens > 0 && partial > 0);
    SEPPIA_TEST_EQ(spec.rounds, zero + partial + full);
    std::printf("rounds=%d proposed=%d accepted=%d zero=%d partial=%d full=%d\n",
                spec.rounds, proposed, spec.accepted_tokens, zero, partial, full);
    const auto tail = s.logits(s.rt.decode_logits(tokens.back(), 24 + 95));
    s.clear();
    auto next = s.logits(s.prefill(k_question));
    for (int i = 0; i < 96; ++i) {
        const int expected = static_cast<int>(std::max_element(next.begin(), next.end()) - next.begin());
        SEPPIA_TEST_EQ(tokens[i], expected);
        next = s.logits(s.rt.decode_logits(tokens[i], 24 + i));
    }
    SEPPIA_TEST_CHECK(tail == next);
    replay_verifier(s, tokens, spec.rounds, spec.accepted_tokens);
    s.clear();
    int delivered = 0;
    const auto cancelled = s.rt.run_spec_decode(
        s.prefill(k_question), 24, 32, greedy_sampling(), {}, s.df,
        [&](std::span<const int32_t> t) {
            delivered += static_cast<int>(t.size());
            return delivered < 2;
        }, {});
    SEPPIA_TEST_EQ(cancelled.finish, FinishReason::cancelled);
    SEPPIA_TEST_CHECK(delivered > 1 && delivered < 10);
    const auto check = s.logits(s.rt.decode_logits(tokens[delivered - 1], 23 + delivered));
    SEPPIA_TEST_EQ(static_cast<int>(std::max_element(check.begin(), check.end()) - check.begin()),
                   tokens[delivered]);
    s.clear();
    const std::array<int32_t, 1> stop{1376};
    const auto stopped = s.rt.run_spec_decode(
        s.prefill(k_question), 24, 32, greedy_sampling(), stop, s.df,
        [](std::span<const int32_t>) { return true; }, {});
    SEPPIA_TEST_EQ(stopped.finish, FinishReason::stop);
    SEPPIA_TEST_EQ(stopped.generated_tokens, 5);
    s.clear();
    const auto aligned = s.rt.run_spec_decode(
        s.prefill(k_question), 24, 9, greedy_sampling(), {}, s.df,
        [](std::span<const int32_t>) { return true; }, {});
    SEPPIA_TEST_EQ(aligned.generated_tokens, 9);
    s.rt.copy_slot(k_parent, k_active);
    SEPPIA_TEST_CHECK(dflash2::can_adopt_at(s.df, s.df.context_tokens(), 32));
    s.df.retain_slot_prefix(0, 48, s.rt.stream());
    SEPPIA_TEST_THROWS(s.rt.copy_slot(k_copy, k_active), std::invalid_argument);
    std::array<int32_t, 2> pages{0, 1};
    cuda::PackPlan plan;
    SEPPIA_TEST_CHECK(s.rt.describe_page_segments(pages, k_active, plan));
    cuda::DeviceBuffer data(plan.total_bytes);
    cuda::DmaBatch dma;
    SEPPIA_TEST_EQ(cuda::pack_segments_window(dma, plan.segments, data.data(),
                                              plan.total_bytes, 0, s.rt.stream()),
                   plan.total_bytes);
    SEPPIA_TEST_THROWS(s.rt.pack_slot_metadata(k_active), std::invalid_argument);
}

void oracle(Session& s, const std::filesystem::path& file) {
    constexpr auto elems = k_question.size() * models::nemotronh::k_tap_cols;
    std::vector<uint16_t> taps(elems);
    constexpr auto bytes = elems * sizeof(uint16_t);
    std::ifstream in(file, std::ios::binary);
    SEPPIA_TEST_CHECK(in.read(reinterpret_cast<char*>(taps.data()), bytes));
    SEPPIA_TEST_EQ(in.peek(), std::ifstream::traits_type::eof());
    cuda::DeviceBuffer device(bytes);
    const auto stream = s.rt.stream();
    device.copy_from_host_async(taps.data(), bytes, stream);
    const auto context = [&] {
        s.clear();
        s.df.note_prompt(k_question, static_cast<const uint16_t*>(device.data()), 0, stream);
    };
    context();
    const auto greedy = s.proposals(24);
    std::printf("nc3_greedy");
    for (int token : greedy) std::printf(" %d", token);
    std::printf("\n");
    context();
    s.df.set_sampling(16, 1.0f);
    const auto proposal = s.df.propose(k_expected[0], 24, 1.0f, 97, stream);
    SEPPIA_TEST_CHECK(proposal.sparse_ids_dev && proposal.sparse_probs_dev);
    constexpr int width = 16;
    SEPPIA_TEST_EQ(proposal.sparse_k_elems, width);
    SEPPIA_TEST_CHECK(proposal.sparse_stride_elems >= width);
    std::array<int32_t, 7> tokens{};
    int32_t count = 0;
    SEPPIA_TEST_EQ(models::download_draft_tokens(proposal, 7, &count, tokens.data(), stream), 7);
    std::array<int32_t, 7 * width> ids{};
    std::array<float, 7 * width> probs{};
    const auto read = [&](auto& out, const auto* data) {
        const auto pitch = width * sizeof(*data);
        CUDA_CHECK(cudaMemcpy2DAsync(out.data(), pitch, data, proposal.sparse_stride_elems * sizeof(*data),
                                     pitch, tokens.size(), cudaMemcpyDeviceToHost, stream));
    };
    read(ids, proposal.sparse_ids_dev);
    read(probs, proposal.sparse_probs_dev);
    cuda::sync_download(stream);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        float mass = 0;
        bool sampled = false;
        std::printf("nc3_sparse %d", tokens[i]);
        for (int j = 0; j < width; ++j) {
            const auto k = i * width + j;
            SEPPIA_TEST_CHECK(ids[k] >= 0 && ids[k] < s.rt.vocab_size());
            SEPPIA_TEST_CHECK(std::isfinite(probs[k]) && probs[k] >= 0.0f);
            sampled |= ids[k] == tokens[i] && probs[k] > 0.0f;
            mass += probs[k];
            std::printf(" %d=%.9g", ids[k], static_cast<double>(probs[k]));
        }
        std::printf("\n");
        SEPPIA_TEST_CHECK(sampled && std::abs(mass - 1.0f) < 1e-4f);
    }
}

struct Mask final : TokenConstraint {
    int pos = 0;
    bool is_active() const noexcept override { return true; }
    bool fill_bitmask(uint32_t* words, int n) override {
        const int token = 2000 + pos;
        SEPPIA_TEST_CHECK(token / 32 < n);
        std::fill_n(words, n, 0u);
        words[token / 32] = 1u << (token % 32);
        return true;
    }
    bool try_accept(int32_t token) override {
        if (token != 2000 + pos) return false;
        ++pos;
        return true;
    }
    void accept(int32_t token) override { SEPPIA_TEST_CHECK(try_accept(token)); }
    int checkpoint() const override { return pos; }
    void rollback_to(int mark) override { pos = mark; }
};

void engine_paths(Options opt) {
    opt.cache_isolation = tier::CacheIsolation::global;
    opt.tier.host_mode = tier::HostMode::fixed_bytes;
    opt.tier.host_budget_bytes = 512ull << 20;
    opt.tier.min_park_tokens = 256;
    auto engine = open_engine(opt);
    const auto greedy = greedy_sampling();
    const bool test_disk = os::env_var("SEPPIA_NC3_TEST_DISK") == "1";
    const int common = test_disk ? 2080 : 512;
    auto prefix = make_random_ids(407, common);
    auto child = prefix;
    child.insert(child.end(), k_question.begin(), k_question.end());
    const auto warm = engine->warm_prefix(prefix);
    SEPPIA_TEST_CHECK(warm.parked);
    engine->clear_caches(tier::TierMask::l1_vram);
    const auto branch_run = [&](bool cold) {
        Prompt p{child, {}};
        p.checkpoint_splits[0] = common;
        p.checkpoint_splits[1] = common + 16;
        p.checkpoint_split_count = 2;
        GenOut out;
        std::vector<int> splits;
        out.stats = engine->generate(p, 32, greedy, {}, [&](std::span<const int32_t> ids) {
            out.tokens.insert(out.tokens.end(), ids.begin(), ids.end());
            return true;
        }, {}, {}, {}, [&](int done, int) { splits.push_back(done); });
        std::vector<int> expected;
        if (cold && test_disk && !engine->live_stats().spill.is_active) expected = {1024, 2048};
        if (cold) expected.push_back(common);
        expected.push_back((cold ? common : 0) + 16);
        expected.push_back((cold ? common : 0) + 24);
        SEPPIA_TEST_CHECK(splits == expected);
        return out;
    };
    const auto restored = branch_run(false);
    SEPPIA_TEST_EQ(restored.stats.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(restored.stats.reuse_location, tier::Location::host_ram);
    SEPPIA_TEST_EQ(restored.stats.reused_tokens, common);
    SEPPIA_TEST_CHECK(restored.stats.spec_rounds > 0);
    engine->clear_caches();
    const auto cold = branch_run(true);
    SEPPIA_TEST_EQ(cold.stats.reuse, ReuseMode::none);
    SEPPIA_TEST_CHECK(restored.tokens == cold.tokens);
    SEPPIA_TEST_EQ(restored.stats.spec_rounds, cold.stats.spec_rounds);
    SEPPIA_TEST_EQ(restored.stats.spec_accepted_tokens, cold.stats.spec_accepted_tokens);
    std::printf("parked prefix=%d branch=%d matched=%zu\n", restored.stats.reused_tokens,
                restored.stats.prompt_tokens, cold.tokens.size());

    Sampling forced = greedy;
    const std::array<int32_t, 4> force_ids{1444, 1817, 1256, 2661};
    forced.forced = force_ids;
    const auto fixed = run_generate(*engine, k_question, 4, forced);
    SEPPIA_TEST_CHECK(std::ranges::equal(fixed.tokens, force_ids));
    SEPPIA_TEST_EQ(fixed.stats.spec_rounds, 0);
    auto grammar = greedy;
    grammar.constraint = std::make_shared<Mask>();
    const auto constrained = run_generate(*engine, k_question, 5, grammar);
    SEPPIA_TEST_EQ(constrained.stats.spec_rounds, 0);
    SEPPIA_TEST_CHECK(constrained.tokens == Ids({2000, 2001, 2002, 2003, 2004}));
    Sampling biased = greedy;
    biased.repeat_penalty = 1.05f;
    biased.logit_bias = {{1846, 100.0f}};
    const auto bias = run_generate(*engine, k_question, 4, biased);
    SEPPIA_TEST_EQ(bias.stats.spec_rounds, 0);
    SEPPIA_TEST_EQ(bias.tokens.at(0), 1846);
    auto lp = greedy;
    lp.logprobs = true;
    lp.logprobs_top_k = 3;
    Ids emitted, reported;
    const auto stats = engine->generate(Prompt{k_question, {}}, 8, lp, {},
        [&](std::span<const int32_t> ids) {
            emitted.insert(emitted.end(), ids.begin(), ids.end());
            return true;
        }, {}, {},
        [&](std::span<const TokenLogprob> rows) {
            for (const auto& row : rows) {
                SEPPIA_TEST_CHECK(std::isfinite(row.logprob));
                SEPPIA_TEST_EQ(row.top.size(), 3u);
                reported.push_back(row.token_id);
            }
        });
    SEPPIA_TEST_EQ(stats.spec_rounds, 0);
    SEPPIA_TEST_CHECK(reported == emitted);
    SEPPIA_TEST_CHECK(std::ranges::equal(emitted, k_expected));
    Sampling sample{};
    sample.temperature = 0.65f;
    sample.top_k = 20;
    sample.top_p = 0.9f;
    sample.seed = 73;
    const auto live = run_generate(*engine, k_question, 40, sample);
    SEPPIA_TEST_CHECK(live.stats.spec_rounds > 0 && live.stats.spec_accepted_tokens > 0);
    SEPPIA_TEST_EQ(live.tokens.size(), 40u);
    SEPPIA_TEST_CHECK(std::ranges::all_of(live.tokens, [](int id) { return id >= 0 && id < 131072; }));
    sample.top_k = 1;
    const auto peaked = run_generate(*engine, k_question, 8, sample);
    SEPPIA_TEST_CHECK(peaked.stats.spec_rounds > 0);
    SEPPIA_TEST_CHECK(std::ranges::equal(peaked.tokens, k_expected));
    const auto resumed = run_generate(*engine, k_question, 8, greedy);
    SEPPIA_TEST_CHECK(resumed.stats.spec_rounds > 0);
    SEPPIA_TEST_CHECK(std::ranges::equal(resumed.tokens, k_expected));
    if (!test_disk) return;
    engine.reset();
    seppia::test::TempDir dir("seppia_nc3_prefix");
    opt.tier.host_mode = tier::HostMode::disabled;
    opt.tier.host_budget_bytes = 0;
    opt.tier.disk_dir = dir.path();
    opt.tier.disk_budget_bytes = 512ull << 20;
    engine = open_engine(opt);
    const auto saved = engine->warm_prefix(prefix);
    SEPPIA_TEST_CHECK(saved.parked && saved.parking.disk.has_value());
    engine.reset();
    engine = open_engine(opt);
    const auto disk = branch_run(false);
    SEPPIA_TEST_EQ(disk.stats.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(disk.stats.reuse_location, tier::Location::disk);
    SEPPIA_TEST_EQ(disk.stats.reused_tokens, common);
    SEPPIA_TEST_CHECK(disk.tokens == cold.tokens);
    SEPPIA_TEST_EQ(disk.stats.spec_accepted_tokens, cold.stats.spec_accepted_tokens);
    SEPPIA_TEST_EQ(disk.stats.spec_rounds, cold.stats.spec_rounds);
    engine.reset();
    opt.overrides.draft = opt.overrides.draft == weights::DenseFormat::int8
                              ? weights::DenseFormat::bf16
                              : weights::DenseFormat::int8;
    engine = open_engine(opt);
    const auto changed = branch_run(true);
    SEPPIA_TEST_EQ(changed.stats.reuse, ReuseMode::none);
    SEPPIA_TEST_CHECK(changed.tokens == cold.tokens);
    std::printf("disk reopen prefix=%d matched=%zu, changing draft precision caused a cache miss\n",
                disk.stats.reused_tokens, disk.tokens.size());
}

void run_spec(const Options& opt, const models::DetectedModel& detected) {
    const MemoryPlanResult selection = plan_engine_memory(opt, true);
    const auto& plan = selection.plan;
    const auto& resolved = selection.resolved;
    const auto& facts = selection.facts;
    SEPPIA_TEST_CHECK(plan.is_feasible);
    if (opt.vram_budget_bytes && opt.vram_budget_bytes <= (16ull << 30)) {
        SEPPIA_TEST_CHECK(plan.has_spilled_experts);
        if (opt.moe_host_bytes && *opt.moe_host_bytes <= (1ull << 30)) {
            SEPPIA_TEST_CHECK(plan.expert_window_bytes > 0);
            SEPPIA_TEST_CHECK(plan.expert_window_bytes <= *opt.moe_host_bytes);
        }
    }
    auto cfg = make_runtime_config(selection, false, true);
    cfg.model = detected.config;
    auto rt = models::open_model(cfg, edit::Plan{});
    const auto sw = rt->shared_drafter_weights();
    auto settings = resolved.options.drafter;
    settings.weight_format = resolved.options.overrides.draft.value();
    settings.weight_format_explicit = true;
    SEPPIA_TEST_EQ(settings.weight_format, opt.overrides.draft.value_or(weights::DenseFormat::bf16));
    SEPPIA_TEST_EQ(settings.host_codebooks.value_or(false), opt.drafter.host_codebooks.value_or(false));
    auto df = draft::make(draft::Kind::dflash2, settings, facts, true,
                          opt.model_path, &sw, 4096, rt->stream());
    SEPPIA_TEST_CHECK(df && df->has_taps());
    rt->bind_drafter(df.get());
    SEPPIA_TEST_CHECK(rt->has_drafter() && rt->has_width(1) && !rt->has_width(2) && !rt->has_width(8));
    SEPPIA_TEST_CHECK(std::ranges::equal(rt->verify_widths(), std::array{1}));
    SEPPIA_TEST_EQ(rt->batch_spec().has_offloaded_experts, plan.has_spilled_experts);
    rt->init_batch_pool({.reserved_kv_pages = 256, .initial_kv_pages = 256, .checkpoint_slots = 2});
    df->init_slots(1, 0, rt->stream());
    Session s{*rt, *df};
    s.clear();
    const std::array<int32_t, 32> warm_tokens{};
    SEPPIA_TEST_THROWS(rt->prefill({.tokens = warm_tokens, .images = {}, .record_taps = true}),
                       std::invalid_argument);
    const auto warm = rt->prefill({.tokens = warm_tokens, .images = {}});
    SEPPIA_TEST_EQ(warm.processed_tokens, 32);
    SEPPIA_TEST_CHECK(warm.last_logits_dev);
    df->save_checkpoint(rt->stream());
    SEPPIA_TEST_CHECK(dflash2::can_adopt_at(*df, df->context_tokens(), 0));
    rt->reset_slot(0);
    SEPPIA_TEST_THROWS(rt->set_inputs(std::span(k_question).first(2), 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(rt->run_step(2), std::invalid_argument);
    SEPPIA_TEST_THROWS(rt->run_step_eager(2), std::invalid_argument);
    if (os::env_var("SEPPIA_NC3_TEST_GRAPHS") == "1") graph_shapes(s);
    if (const auto file = os::env_var("SEPPIA_NC3_ORACLE_TAPS"); !file.empty()) oracle(s, file);
    verify(s);
    branch(s);
    park(s);
    rt->bind_drafter(nullptr);
}

}  // namespace

int main() {
    const auto path = skip_unless_gpu_and_model();
    const auto draft_path = os::env_var("SEPPIA_DRAFTER_PATH");
    if (!path) return seppia::test::k_skip_code;
    const auto detected = models::detect_model(*path);
    if (detected.family != models::ArchFamily::nemotronh || draft_path.empty()) {
        std::printf("SKIP: requires Cascade 3 target and SEPPIA_DRAFTER_PATH\n");
        return seppia::test::k_skip_code;
    }
    return seppia::test::run("model_spec_nemotronh", [&] {
        Options opt = make_base_options(*path);
        if (const auto v = os::env_var("SEPPIA_VRAM_BUDGET"); !v.empty()) {
            opt.vram_budget_bytes = parse_vram_budget("SEPPIA_VRAM_BUDGET", v);
        }
        if (const auto v = os::env_var("SEPPIA_MOE_HOST_BUDGET"); !v.empty()) {
            opt.moe_host_bytes = parse_moe_host("SEPPIA_MOE_HOST_BUDGET", v);
        }
        opt.overrides.kv = kv::Format::int8;
        opt.overrides.prefill_chunk_tokens = 1024;
        opt.overrides.drafter = draft::Kind::dflash2;
        if (const auto v = os::env_var("SEPPIA_DRAFT_QUANT"); !v.empty()) {
            SEPPIA_TEST_CHECK(v == "int8" || v == "bf16");
            opt.overrides.draft = v == "int8" ? weights::DenseFormat::int8 : weights::DenseFormat::bf16;
        }
        if (const auto v = os::env_var("SEPPIA_DFLASH2_HOST_CODEBOOKS"); !v.empty()) {
            SEPPIA_TEST_CHECK(v == "1" || v == "0");
            opt.drafter.host_codebooks = v == "1";
        }
        opt.drafter.weights_path = draft_path;
        opt.drafter.min_confidence = 0;
        opt.drafter.min_confidence_explicit = true;
        opt.checkpoint_slots = 2;
        run_spec(opt, detected);
        engine_paths(opt);
    });
}
