#include "core/os.h"
#include "core/perf.h"
#include "cuda/graph.h"
#include "l0_harness.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/gdn/gdn.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
using namespace seppia::test::l0;
using seppia::kernels::SlotInput;
namespace attn = seppia::kernels::attn;
namespace gdn = seppia::kernels::gdn;

bool test_patch_block_tables(GpuContext& ctx) {
    constexpr int k_slots = 4;
    constexpr int k_max_pages = 16;
    std::vector<int32_t> bt(static_cast<std::size_t>(k_slots * k_max_pages), -1);
    bt[0 * k_max_pages + 0] = 7;
    bt[2 * k_max_pages + 0] = 3;
    DeviceArray<int32_t> d_bt(bt);

    std::vector<SlotInput> slots(k_slots);
    slots[0].slot_id = 0;
    slots[0].new_logical_page = 1;
    slots[0].new_page_id = 42;
    slots[1].slot_id = -1;
    slots[1].new_logical_page = 0;
    slots[1].new_page_id = 99;
    slots[2].slot_id = 2;
    slots[2].new_logical_page = 1;
    slots[2].new_page_id = 13;
    slots[3].slot_id = 3;
    slots[3].new_logical_page = -1;
    slots[3].new_page_id = 55;
    DeviceArray<SlotInput> d_slots(slots);

    attn::patch_block_tables(d_bt.get(), k_max_pages, d_slots.get(), k_slots, ctx.stream.get());
    ctx.sync();

    const auto got = d_bt.download();
    bool ok = true;
    ok &= (got[0 * k_max_pages + 0] == 7 && got[0 * k_max_pages + 1] == 42);
    ok &= (got[1 * k_max_pages + 0] == -1);
    ok &= (got[2 * k_max_pages + 0] == 3 && got[2 * k_max_pages + 1] == 13);
    ok &= (got[3 * k_max_pages + 0] == -1);
    std::printf("%s patch_block_tables\n", ok ? "PASS" : "FAIL");
    return ok;
}

std::vector<double> gqa_attention_oracle(const std::vector<float>& q_row,
                                         const std::vector<float>& k_seq,
                                         const std::vector<float>& v_seq,
                                         const std::vector<float>& gate_row, int q_heads,
                                         int kv_heads, int head_dim, int kv_len, float scale) {
    const int group = q_heads / kv_heads;
    std::vector<double> out(static_cast<std::size_t>(q_heads * head_dim), 0.0);
    for (int qh = 0; qh < q_heads; ++qh) {
        const int g = qh / group;
        std::vector<double> scores(static_cast<std::size_t>(kv_len), 0.0);
        double max_s = -1e30;
        for (int t = 0; t < kv_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(q_row[static_cast<std::size_t>(qh * head_dim + d)]) *
                       static_cast<double>(
                           k_seq[static_cast<std::size_t>((t * kv_heads + g) * head_dim + d)]);
            }
            scores[static_cast<std::size_t>(t)] = dot * static_cast<double>(scale);
            max_s = std::max(max_s, scores[static_cast<std::size_t>(t)]);
        }
        double sum = 0.0;
        for (int t = 0; t < kv_len; ++t) {
            scores[static_cast<std::size_t>(t)] =
                std::exp(scores[static_cast<std::size_t>(t)] - max_s);
            sum += scores[static_cast<std::size_t>(t)];
        }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < kv_len; ++t) {
                acc += (scores[static_cast<std::size_t>(t)] / sum) *
                       static_cast<double>(
                           v_seq[static_cast<std::size_t>((t * kv_heads + g) * head_dim + d)]);
            }
            if (!gate_row.empty()) {
                const double gv =
                    static_cast<double>(gate_row[static_cast<std::size_t>(qh * head_dim + d)]);
                acc *= 1.0 / (1.0 + std::exp(-gv));
            }
            out[static_cast<std::size_t>(qh * head_dim + d)] = acc;
        }
    }
    return out;
}

struct GqaPageStrides {
    std::size_t k_bytes = 0;
    std::size_t v_bytes = 0;
    std::size_t aux_bytes = 16;
};

GqaPageStrides gqa_page_strides(kv::Format fmt, int kv_heads, int head_dim) {
    const std::size_t k_b = attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, kv_heads, head_dim);
    const std::size_t v_b = attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, kv_heads, head_dim);
    const std::size_t aux_b = attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, kv_heads, head_dim);
    return {k_b, v_b, std::max<std::size_t>(aux_b, 16u)};
}

bool test_gqa_paged_decode_and_prefill(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_slots = 4;
    constexpr int k_max_pages_per_slot = 8;
    constexpr int k_total_pages = 32;
    const std::array<int, k_slots> k_lens = {19, 37, 16, 48};
    const std::array<int, k_slots> k_drafts = {0, 2, 1, 0};

    attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));

    const bool is_seal = kv::is_sealed(fmt);
    const auto [k_page_bytes, v_page_bytes, aux_page_bytes] =
        gqa_page_strides(fmt, k_kv_heads, k_d);

    DeviceArray<uint8_t> d_k_cache(k_total_pages * k_page_bytes);
    DeviceArray<uint8_t> d_v_cache(k_total_pages * v_page_bytes);
    DeviceArray<uint8_t> d_aux_cache(k_total_pages * aux_page_bytes);

    const std::size_t sink_slot_bytes =
        static_cast<std::size_t>(k_kv_heads) * kv::k_seal_sink_tokens * k_d * sizeof(uint16_t);
    const std::size_t win_slot_bytes =
        static_cast<std::size_t>(k_kv_heads) * kv::k_seal_ring_tokens * k_d * sizeof(uint16_t);
    DeviceArray<uint8_t> d_k_sink(k_slots * sink_slot_bytes);
    DeviceArray<uint8_t> d_v_sink(k_slots * sink_slot_bytes);
    DeviceArray<uint8_t> d_k_win(k_slots * win_slot_bytes);
    DeviceArray<uint8_t> d_v_win(k_slots * win_slot_bytes);

    std::vector<int32_t> h_bt(k_slots * k_max_pages_per_slot, -1);
    int next_phys = k_total_pages - 1;
    std::vector<std::vector<float>> slot_k_all(k_slots);
    std::vector<std::vector<float>> slot_v_all(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        const int total_toks = k_lens[static_cast<std::size_t>(s)] + 1 +
                               k_drafts[static_cast<std::size_t>(s)];
        const int need_pages = math::ceil_div(total_toks, attn::k_kv_page_tokens);
        for (int p = 0; p < need_pages; ++p) {
            h_bt[static_cast<std::size_t>(s * k_max_pages_per_slot + p)] = next_phys--;
        }
        slot_k_all[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
        slot_v_all[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
    }
    DeviceArray<int32_t> d_bt(h_bt);

    for (int s = 0; s < k_slots; ++s) {
        const int pre_len = k_lens[static_cast<std::size_t>(s)];
        std::vector<float> k_pre(slot_k_all[static_cast<std::size_t>(s)].begin(),
                                 slot_k_all[static_cast<std::size_t>(s)].begin() +
                                     static_cast<std::ptrdiff_t>(pre_len * k_kv_heads * k_d));
        std::vector<float> v_pre(slot_v_all[static_cast<std::size_t>(s)].begin(),
                                 slot_v_all[static_cast<std::size_t>(s)].begin() +
                                     static_cast<std::ptrdiff_t>(pre_len * k_kv_heads * k_d));
        DeviceArray<uint16_t> d_kp(to_bf16(k_pre)), d_vp(to_bf16(v_pre));
        attn::GqaPackKvPaged pk{};
        pk.format = fmt;
        pk.k = d_kp.get();
        pk.v = d_vp.get();
        pk.tokens = pre_len;
        pk.pos0 = 0;
        pk.block_table = d_bt.get() + s * k_max_pages_per_slot;
        pk.max_pages = k_max_pages_per_slot;
        pk.k_cache = d_k_cache.get();
        pk.v_cache = d_v_cache.get();
        pk.aux_cache = d_aux_cache.get();
        pk.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        pk.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        pk.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        pk.k_sink = d_k_sink.get() + static_cast<std::size_t>(s) * sink_slot_bytes;
        pk.v_sink = d_v_sink.get() + static_cast<std::size_t>(s) * sink_slot_bytes;
        pk.k_win = d_k_win.get() + static_cast<std::size_t>(s) * win_slot_bytes;
        pk.v_win = d_v_win.get() + static_cast<std::size_t>(s) * win_slot_bytes;
        pk.shape = shape;
        attn::gqa_pack_kv_paged(pk, ctx.stream.get());
    }

    int total_rows = 0;
    std::vector<SlotInput> h_slots(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        h_slots[static_cast<std::size_t>(s)].slot_id = s;
        h_slots[static_cast<std::size_t>(s)].seq_tokens = k_lens[static_cast<std::size_t>(s)];
        h_slots[static_cast<std::size_t>(s)].offset_rows = total_rows;
        h_slots[static_cast<std::size_t>(s)].draft_tokens = k_drafts[static_cast<std::size_t>(s)];
        total_rows += 1 + k_drafts[static_cast<std::size_t>(s)];
    }
    DeviceArray<SlotInput> d_slots(h_slots);

    std::vector<float> h_q = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_q_heads * k_d), 0.35);
    std::vector<float> h_gate = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_q_heads * k_d), 0.5);
    std::vector<float> h_k_new(static_cast<std::size_t>(total_rows * k_kv_heads * k_d));
    std::vector<float> h_v_new(static_cast<std::size_t>(total_rows * k_kv_heads * k_d));
    for (int s = 0; s < k_slots; ++s) {
        const int n = 1 + k_drafts[static_cast<std::size_t>(s)];
        const int off = h_slots[static_cast<std::size_t>(s)].offset_rows;
        const int pos0 = k_lens[static_cast<std::size_t>(s)];
        std::copy_n(slot_k_all[static_cast<std::size_t>(s)].data() + pos0 * k_kv_heads * k_d,
                    n * k_kv_heads * k_d, h_k_new.data() + off * k_kv_heads * k_d);
        std::copy_n(slot_v_all[static_cast<std::size_t>(s)].data() + pos0 * k_kv_heads * k_d,
                    n * k_kv_heads * k_d, h_v_new.data() + off * k_kv_heads * k_d);
    }

    DeviceArray<uint16_t> d_q(to_bf16(h_q)), d_gate(to_bf16(h_gate));
    DeviceArray<uint16_t> d_kn(to_bf16(h_k_new)), d_vn(to_bf16(h_v_new));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(total_rows * 2 * k_kv_heads * k_d));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(total_rows * k_q_heads * k_d));

    attn::GqaPackKvSlots pks{};
    pks.format = fmt;
    pks.k = d_kn.get();
    pks.v = d_vn.get();
    pks.slots_dev = d_slots.get();
    pks.bucket_slots = k_slots;
    pks.max_rows = total_rows;
    pks.block_tables = d_bt.get();
    pks.max_pages_per_slot = k_max_pages_per_slot;
    pks.k_cache = d_k_cache.get();
    pks.v_cache = d_v_cache.get();
    pks.aux_cache = d_aux_cache.get();
    pks.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    pks.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    pks.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    pks.k_sink_base = d_k_sink.get();
    pks.v_sink_base = d_v_sink.get();
    pks.sink_slot_stride_bytes = static_cast<int64_t>(sink_slot_bytes);
    pks.k_win_base = d_k_win.get();
    pks.v_win_base = d_v_win.get();
    pks.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
    pks.seal_kv_stash = is_seal ? d_stash.get() : nullptr;
    pks.shape = shape;
    attn::gqa_pack_kv_slots(pks, ctx.stream.get());

    const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(total_rows, shape);
    DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(sc_bytes, 256u));

    attn::GqaDecodePaged dec{};
    dec.q = d_q.get();
    dec.gate = d_gate.get();
    dec.gate_head_stride = k_d;
    dec.gate_row_stride = k_q_heads * k_d;
    dec.format = fmt;
    dec.k_cache = d_k_cache.get();
    dec.v_cache = d_v_cache.get();
    dec.aux_cache = d_aux_cache.get();
    dec.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    dec.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    dec.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    dec.k_sink_base = d_k_sink.get();
    dec.v_sink_base = d_v_sink.get();
    dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_slot_bytes);
    dec.k_win_base = d_k_win.get();
    dec.v_win_base = d_v_win.get();
    dec.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
    dec.seal_kv_stash = is_seal ? d_stash.get() : nullptr;
    dec.block_tables = d_bt.get();
    dec.max_pages_per_slot = k_max_pages_per_slot;
    dec.slots_dev = d_slots.get();
    dec.bucket_slots = k_slots;
    dec.max_rows = total_rows;
    dec.read_only_verify = is_seal;
    dec.scale = scale;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = sc_bytes;
    dec.out = d_out.get();
    dec.shape = shape;
    dec.sms = ctx.facts.sms;
    attn::gqa_decode_paged(dec, ctx.stream.get());
    ctx.sync();

    const auto got = bf16_download(d_out);
    std::vector<double> ref(static_cast<std::size_t>(total_rows * k_q_heads * k_d), 0.0);
    for (int s = 0; s < k_slots; ++s) {
        const int off = h_slots[static_cast<std::size_t>(s)].offset_rows;
        const int n = 1 + k_drafts[static_cast<std::size_t>(s)];
        for (int r = 0; r < n; ++r) {
            const int row = off + r;
            const int kv_len = k_lens[static_cast<std::size_t>(s)] + 1 + r;
            std::vector<float> qr(h_q.begin() + static_cast<std::ptrdiff_t>(row * k_q_heads * k_d),
                                  h_q.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_q_heads * k_d));
            std::vector<float> gr(
                h_gate.begin() + static_cast<std::ptrdiff_t>(row * k_q_heads * k_d),
                h_gate.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_q_heads * k_d));
            const auto row_ref = gqa_attention_oracle(
                qr, slot_k_all[static_cast<std::size_t>(s)], slot_v_all[static_cast<std::size_t>(s)],
                gr, k_q_heads, k_kv_heads, k_d, kv_len, scale);
            std::copy(row_ref.begin(), row_ref.end(),
                      ref.begin() + static_cast<std::ptrdiff_t>(row * k_q_heads * k_d));
        }
    }

    const double rel_tol =
        (fmt == kv::Format::bf16 || fmt == kv::Format::int8) ? 0.02 : (fmt == kv::Format::fp8 ? 0.05 : 0.15);
    const double abs_tol =
        (fmt == kv::Format::bf16 || fmt == kv::Format::int8) ? 0.01 : (fmt == kv::Format::fp8 ? 0.03 : 0.08);
    char label[64];
    std::snprintf(label, sizeof(label), "gqa_decode_paged[%s]", kv::name_of(fmt).data());
    bool ok = OracleCheck{label, rel_tol, abs_tol, 0.0}(got, ref);

    if (fmt == kv::Format::bf16 || fmt == kv::Format::int8 || fmt == kv::Format::fp8) {
        const int pre_toks = k_lens[0];
        std::vector<float> pq =
            randn_bf16(rng, static_cast<std::size_t>(pre_toks * k_q_heads * k_d), 0.35);
        DeviceArray<uint16_t> d_pq(to_bf16(pq));
        DeviceArray<uint16_t> d_pout(static_cast<std::size_t>(pre_toks * k_q_heads * k_d));
        const std::size_t psc = attn::gqa_prefill_scratch_bytes(fmt, pre_toks, shape);
        DeviceArray<uint8_t> d_psc(std::max<std::size_t>(psc, 256u));

        attn::GqaPrefill gp{};
        gp.q = d_pq.get();
        gp.format = fmt;
        gp.k_cache = d_k_cache.get();
        gp.v_cache = d_v_cache.get();
        gp.aux_cache = d_aux_cache.get();
        gp.tokens = pre_toks;
        gp.pos0 = 0;
        gp.kv_len = pre_toks;
        gp.scale = scale;
        gp.out = d_pout.get();
        gp.shape = shape;
        gp.scratch = d_psc.get();
        gp.scratch_bytes = psc;
        gp.block_table = d_bt.get();
        gp.max_pages = k_max_pages_per_slot;
        gp.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        gp.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        gp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        attn::gqa_prefill(gp, ctx.stream.get());
        ctx.sync();
        const auto got_pre = bf16_download(d_pout);
        std::vector<double> ref_pre(static_cast<std::size_t>(pre_toks * k_q_heads * k_d), 0.0);
        for (int t = 0; t < pre_toks; ++t) {
            std::vector<float> qr(pq.begin() + static_cast<std::ptrdiff_t>(t * k_q_heads * k_d),
                                  pq.begin() + static_cast<std::ptrdiff_t>((t + 1) * k_q_heads * k_d));
            const auto r = gqa_attention_oracle(qr, slot_k_all[0], slot_v_all[0], {}, k_q_heads,
                                                k_kv_heads, k_d, t + 1, scale);
            std::copy(r.begin(), r.end(), ref_pre.begin() + static_cast<std::ptrdiff_t>(t * k_q_heads * k_d));
        }
        char plabel[64];
        std::snprintf(plabel, sizeof(plabel), "gqa_prefill_paged[%s]", kv::name_of(fmt).data());
        ok &= OracleCheck{plabel, fmt == kv::Format::fp8 ? 0.05 : 0.02,
                          fmt == kv::Format::fp8 ? 0.03 : 0.01, 0.0}(got_pre, ref_pre);
    }

    if (is_seal) {
        DeviceArray<int32_t> d_acc(std::vector<int32_t>{1, 2, 2, 1});
        attn::GqaSealCommitSlots sc{};
        sc.layers = 1;
        sc.slots_dev = d_slots.get();
        sc.slot_accepted_dev = d_acc.get();
        sc.bucket_slots = k_slots;
        sc.seal_kv_stash[0] = d_stash.get();
        sc.k_sink_base[0] = d_k_sink.get();
        sc.v_sink_base[0] = d_v_sink.get();
        sc.sink_slot_stride_bytes = static_cast<int64_t>(sink_slot_bytes);
        sc.k_win_base[0] = d_k_win.get();
        sc.v_win_base[0] = d_v_win.get();
        sc.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
        sc.shape = shape;
        attn::gqa_seal_commit_slots(sc, ctx.stream.get());

        attn::GqaSealStepSlots ss{};
        ss.format = fmt;
        ss.layers = 1;
        ss.slots_dev = d_slots.get();
        ss.slot_accepted_dev = d_acc.get();
        ss.bucket_slots = k_slots;
        ss.block_tables = d_bt.get();
        ss.max_pages_per_slot = k_max_pages_per_slot;
        ss.k_cache[0] = d_k_cache.get();
        ss.v_cache[0] = d_v_cache.get();
        ss.aux_cache[0] = d_aux_cache.get();
        ss.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        ss.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        ss.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        ss.k_win_base[0] = d_k_win.get();
        ss.v_win_base[0] = d_v_win.get();
        ss.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
        ss.shape = shape;
        attn::gqa_seal_step_slots(ss, ctx.stream.get());
        ctx.sync();
    }
    return ok;
}

bool test_gdn_slots_parity_and_deferred_commit(GpuContext& ctx, Rng& rng) {
    constexpr int k_slots = 4;
    constexpr int k_kh = 4;
    constexpr int k_vh = 8;
    constexpr int k_d = 128;
    constexpr int k_conv = 4;
    const gdn::Shape shape{k_kh, k_vh, k_d, k_conv, 1e-6f};
    const int k_ch = shape.qkv_dim();
    const std::array<int, k_slots> k_drafts = {0, 2, 1, 3};
    const std::array<int32_t, k_slots> k_acc = {1, 2, 2, 3};
    int total_rows = 0;
    std::vector<SlotInput> h_slots(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[static_cast<std::size_t>(b)].slot_id = b;
        h_slots[static_cast<std::size_t>(b)].seq_tokens = 10 + b;
        h_slots[static_cast<std::size_t>(b)].offset_rows = total_rows;
        h_slots[static_cast<std::size_t>(b)].draft_tokens = k_drafts[static_cast<std::size_t>(b)];
        total_rows += 1 + k_drafts[static_cast<std::size_t>(b)];
    }

    const int64_t conv_stride = static_cast<int64_t>(shape.conv_state_elems());
    const int64_t rec_stride = static_cast<int64_t>(shape.recurrent_state_elems());

    const auto x_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_ch), 0.3);
    const auto cw_h = randn(rng, static_cast<std::size_t>(k_ch * k_conv), 0.25);
    const auto cstate0 = randn(rng, static_cast<std::size_t>(k_slots * conv_stride), 0.2);
    const auto rstate0 = randn(rng, static_cast<std::size_t>(k_slots * rec_stride), 0.15);
    const auto a_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_vh), 0.2);
    const auto b_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_vh), 0.2);
    const auto alog_h = randn(rng, static_cast<std::size_t>(k_vh), 0.1);
    const auto dt_h = randn(rng, static_cast<std::size_t>(k_vh), 0.1);
    const auto z_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_vh * k_d), 0.3);
    const auto nw_h = randn(rng, static_cast<std::size_t>(k_d), 0.5);

    DeviceArray<uint16_t> d_x(to_bf16(x_h));
    DeviceArray<float> d_cw(cw_h), d_alog(alog_h), d_dt(dt_h), d_nw(nw_h);
    DeviceArray<uint16_t> d_a(to_bf16(a_h)), d_b(to_bf16(b_h)), d_z(to_bf16(z_h));
    DeviceArray<SlotInput> d_slots(h_slots);
    DeviceArray<int32_t> d_acc(std::vector<int32_t>(k_acc.begin(), k_acc.end()));

    DeviceArray<float> d_cstate_def(cstate0), d_rstate_def(rstate0);
    DeviceArray<uint16_t> d_qkv_def(static_cast<std::size_t>(total_rows * k_ch));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(total_rows * k_ch));
    DeviceArray<uint16_t> d_out_def(static_cast<std::size_t>(total_rows * k_vh * k_d));
    auto d_cnt = DeviceArray<int32_t>::zeroed(static_cast<std::size_t>(k_slots * k_vh));

    gdn::conv1d_silu_deferred_slots(
        reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_ch, d_cw.get(), d_cstate_def.get(),
        conv_stride, reinterpret_cast<__nv_bfloat16*>(d_qkv_def.get()),
        reinterpret_cast<__nv_bfloat16*>(d_stash.get()), d_slots.get(), k_slots, k_ch, k_conv,
        ctx.stream.get());

    const int q_off = 0;
    const int k_off = k_kh * k_d;
    const int v_off = 2 * k_kh * k_d;
    const bool ran_def = gdn::recurrent_step_deferred_norm_gated_slots(
        shape, reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get()) + q_off,
        reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get()) + k_off,
        reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get()) + v_off, k_ch, k_ch, k_ch,
        reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_alog.get(), d_dt.get(), false,
        d_rstate_def.get(), rec_stride, reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
        k_vh * k_d, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_def.get()), nullptr, nullptr,
        d_cnt.get(), d_slots.get(), k_slots, total_rows, ctx.stream.get(), k_vh);
    ctx.sync();
    SEPPIA_TEST_CHECK(!ran_def);

    const bool ro_ok = (d_cstate_def.download() == cstate0 && d_rstate_def.download() == rstate0);
    std::printf("%s gdn deferred_slots read-only state invariance\n", ro_ok ? "PASS" : "FAIL");

    gdn::CommitLayerArgs desc{};
    desc.qkv_conv = reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get());
    desc.conv_in = reinterpret_cast<const __nv_bfloat16*>(d_stash.get());
    desc.a = reinterpret_cast<const __nv_bfloat16*>(d_a.get());
    desc.b = reinterpret_cast<const __nv_bfloat16*>(d_b.get());
    desc.a_log = d_alog.get();
    desc.dt_bias = d_dt.get();
    desc.conv_state = d_cstate_def.get();
    desc.rec_state = d_rstate_def.get();
    desc.qkv_stride = k_ch;
    desc.ba_stride = k_vh;
    desc.a_is_neg_exp = false;
    desc.conv_slot_stride_elems = conv_stride;
    desc.rec_slot_stride_elems = rec_stride;
    DeviceArray<gdn::CommitLayerArgs> d_desc(std::vector<gdn::CommitLayerArgs>{desc});
    gdn::commit_all_layers_slots(shape, d_desc.get(), 1, d_slots.get(), d_acc.get(), k_slots,
                                 ctx.stream.get());

    DeviceArray<float> d_cstate_ref(cstate0), d_rstate_ref(rstate0);
    DeviceArray<uint16_t> d_qkv_ref(static_cast<std::size_t>(total_rows * k_ch));
    DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(total_rows * k_vh * k_d));
    for (int s = 0; s < k_slots; ++s) {
        const int row0 = h_slots[static_cast<std::size_t>(s)].offset_rows;
        const int keep = k_acc[static_cast<std::size_t>(s)];
        const int n_all = 1 + k_drafts[static_cast<std::size_t>(s)];
        DeviceArray<float> d_cs_tmp(std::vector<float>(
            cstate0.begin() + static_cast<std::ptrdiff_t>(s * conv_stride),
            cstate0.begin() + static_cast<std::ptrdiff_t>((s + 1) * conv_stride)));
        DeviceArray<float> d_rs_tmp(std::vector<float>(
            rstate0.begin() + static_cast<std::ptrdiff_t>(s * rec_stride),
            rstate0.begin() + static_cast<std::ptrdiff_t>((s + 1) * rec_stride)));
        gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         d_cw.get(), d_cs_tmp.get(), d_cs_tmp.get(),
                         reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         n_all, k_ch, k_conv, ctx.stream.get());
        gdn::recurrent_step_fused_norm_gated_q8(
            shape,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + q_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + k_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + v_off,
            k_ch, k_ch, k_ch,
            reinterpret_cast<const __nv_bfloat16*>(d_a.get()) + static_cast<std::size_t>(row0 * k_vh),
            reinterpret_cast<const __nv_bfloat16*>(d_b.get()) + static_cast<std::size_t>(row0 * k_vh),
            d_alog.get(), d_dt.get(), false, d_rs_tmp.get(), d_rs_tmp.get(),
            reinterpret_cast<const __nv_bfloat16*>(d_z.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            k_vh * k_d, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            nullptr, nullptr, d_cnt.get(), n_all, ctx.stream.get(), nullptr, -1, -1, k_vh);

        gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         d_cw.get(), d_cstate_ref.get() + s * conv_stride,
                         d_cstate_ref.get() + s * conv_stride,
                         reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         keep, k_ch, k_conv, ctx.stream.get());
        gdn::recurrent_step_fused_norm_gated_q8(
            shape,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + q_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + k_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + v_off,
            k_ch, k_ch, k_ch,
            reinterpret_cast<const __nv_bfloat16*>(d_a.get()) + static_cast<std::size_t>(row0 * k_vh),
            reinterpret_cast<const __nv_bfloat16*>(d_b.get()) + static_cast<std::size_t>(row0 * k_vh),
            d_alog.get(), d_dt.get(), false, d_rstate_ref.get() + s * rec_stride,
            d_rstate_ref.get() + s * rec_stride,
            reinterpret_cast<const __nv_bfloat16*>(d_z.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            k_vh * k_d, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            nullptr, nullptr, d_cnt.get(), keep, ctx.stream.get(), nullptr, -1, -1, k_vh);
    }
    ctx.sync();

    const bool c_match = (d_cstate_def.download() == d_cstate_ref.download());
    const auto r_def = d_rstate_def.download();
    const auto r_ref = d_rstate_ref.download();
    std::vector<double> r_ref_d(r_ref.begin(), r_ref.end());
    const bool r_match = OracleCheck{"gdn commit_all_layers_slots rec_state", 1e-4, 1e-4, 0.0}(
        r_def, r_ref_d);
    const auto out_def_f = bf16_download(d_out_def);
    const auto out_ref_f = bf16_download(d_out_ref);
    std::vector<double> out_ref_d(out_ref_f.begin(), out_ref_f.end());
    const bool out_match =
        OracleCheck{"gdn deferred_norm_gated_slots output", 2e-2, 2e-2, 0.0}(out_def_f, out_ref_d);
    std::printf("%s gdn commit_all_layers_slots conv_state bit-identity\n",
                c_match ? "PASS" : "FAIL");
    return ro_ok && c_match && r_match && out_match;
}

bool test_gqa_solo_paged_parity(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_pre_len = 397;
    constexpr int k_dec_m = 4;
    static_assert(kv::seal_boundary(k_pre_len + k_dec_m) > kv::seal_boundary(k_pre_len));
    constexpr int k_total = k_pre_len + k_dec_m;
    constexpr int k_max_pages = 32;
    constexpr int k_need_pages = (k_total + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const bool is_seal = kv::is_sealed(fmt);

    const auto [k_page_bytes, v_page_bytes, aux_page_bytes] =
        gqa_page_strides(fmt, k_kv_heads, k_d);
    const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(k_kv_heads, k_d);
    const std::size_t win_bytes = attn::gqa_seal_win_bytes(k_kv_heads, k_d);

    std::vector<int32_t> h_bt(k_max_pages, -1);
    for (int p = 0; p < k_need_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;
    DeviceArray<int32_t> d_bt(h_bt);

    auto h_q_pre = randn_bf16(rng, static_cast<std::size_t>(k_pre_len * k_q_heads * k_d), 0.35);
    auto h_q_dec = randn_bf16(rng, static_cast<std::size_t>(k_dec_m * k_q_heads * k_d), 0.35);
    auto h_k_all = randn_bf16(rng, static_cast<std::size_t>(k_total * k_kv_heads * k_d), 0.35);
    auto h_v_all = randn_bf16(rng, static_cast<std::size_t>(k_total * k_kv_heads * k_d), 0.35);

    DeviceArray<uint16_t> d_q_pre(to_bf16(h_q_pre)), d_q_dec(to_bf16(h_q_dec));
    DeviceArray<uint16_t> d_k_all(to_bf16(h_k_all)), d_v_all(to_bf16(h_v_all));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_pre_len});

    auto run_one = [&](const int32_t* bt, int max_p, bool paged_pack, std::vector<float>& out_pre,
                       std::vector<float>& out_dec) {
        DeviceArray<uint8_t> d_k(k_max_pages * k_page_bytes);
        DeviceArray<uint8_t> d_v(k_max_pages * v_page_bytes);
        DeviceArray<uint8_t> d_aux(k_max_pages * aux_page_bytes);
        DeviceArray<uint8_t> d_ks(sink_bytes), d_vs(sink_bytes), d_kw(win_bytes), d_vw(win_bytes);
        DeviceArray<uint16_t> d_pre_out(static_cast<std::size_t>(k_pre_len * k_q_heads * k_d));
        DeviceArray<uint16_t> d_dec_out(static_cast<std::size_t>(k_dec_m * k_q_heads * k_d));
        DeviceArray<uint8_t> d_dec_ws(std::max<std::size_t>(
            attn::gqa_decode_scratch_bytes(k_dec_m, shape), 256u));

        attn::GqaPackKv pk{};
        pk.format = fmt;
        pk.k = d_k_all.get();
        pk.v = d_v_all.get();
        pk.tokens = k_pre_len;
        pk.pos0 = 0;
        pk.k_cache = d_k.get();
        pk.v_cache = d_v.get();
        pk.aux_cache = d_aux.get();
        pk.k_sink = d_ks.get();
        pk.v_sink = d_vs.get();
        pk.k_win = d_kw.get();
        pk.v_win = d_vw.get();
        pk.block_table = bt;
        pk.max_pages = max_p;
        pk.shape = shape;
        if (paged_pack) {
            attn::gqa_pack_kv_paged(
                {.format = fmt, .k = pk.k, .v = pk.v, .tokens = k_pre_len, .pos0 = 0,
                 .block_table = bt, .max_pages = max_p, .k_cache = pk.k_cache,
                 .v_cache = pk.v_cache, .aux_cache = pk.aux_cache,
                 .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                 .k_sink = pk.k_sink, .v_sink = pk.v_sink, .k_win = pk.k_win, .v_win = pk.v_win,
                 .shape = shape},
                ctx.stream.get());
        } else {
            attn::gqa_pack_kv(pk, ctx.stream.get());
        }

        attn::GqaPrefill pre{};
        pre.q = d_q_pre.get();
        pre.format = fmt;
        pre.k_cache = d_k.get();
        pre.v_cache = d_v.get();
        pre.aux_cache = d_aux.get();
        pre.k_sink = d_ks.get();
        pre.v_sink = d_vs.get();
        pre.k_win = d_kw.get();
        pre.v_win = d_vw.get();
        pre.tokens = k_pre_len;
        pre.pos0 = 0;
        pre.kv_len = k_pre_len;
        pre.scale = scale;
        pre.out = d_pre_out.get();
        pre.shape = shape;
        pre.block_table = bt;
        pre.max_pages = max_p;
        attn::gqa_prefill(pre, ctx.stream.get());

        attn::GqaPackKv pk_dec = pk;
        pk_dec.k = d_k_all.get() + static_cast<std::size_t>(k_pre_len * k_kv_heads * k_d);
        pk_dec.v = d_v_all.get() + static_cast<std::size_t>(k_pre_len * k_kv_heads * k_d);
        pk_dec.tokens = k_dec_m;
        pk_dec.pos0 = 0;
        pk_dec.pos_dev = d_pos.get();
        attn::gqa_pack_kv(pk_dec, ctx.stream.get());

        if (is_seal) {
            attn::GqaSealStep st{};
            st.format = fmt;
            st.pos = d_pos.get();
            st.m = k_dec_m;
            st.layers = 1;
            st.k_cache[0] = d_k.get();
            st.v_cache[0] = d_v.get();
            st.aux_cache[0] = d_aux.get();
            st.k_win[0] = d_kw.get();
            st.v_win[0] = d_vw.get();
            st.block_table = bt;
            st.max_pages = max_p;
            st.shape = shape;
            attn::gqa_seal_step(st, ctx.stream.get());
        }

        attn::GqaDecode dec{};
        dec.q = d_q_dec.get();
        dec.m = k_dec_m;
        dec.format = fmt;
        dec.k_cache = d_k.get();
        dec.v_cache = d_v.get();
        dec.aux_cache = d_aux.get();
        dec.k_sink = d_ks.get();
        dec.v_sink = d_vs.get();
        dec.k_win = d_kw.get();
        dec.v_win = d_vw.get();
        dec.pos_dev = d_pos.get();
        dec.max_ctx_tokens = k_max_pages * attn::k_kv_page_tokens;
        dec.scale = scale;
        dec.scratch = d_dec_ws.get();
        dec.scratch_bytes = d_dec_ws.bytes();
        dec.out = d_dec_out.get();
        dec.block_table = bt;
        dec.max_pages = max_p;
        dec.shape = shape;
        attn::gqa_decode(dec, ctx.stream.get());
        ctx.sync();

        out_pre = bf16_download(d_pre_out);
        out_dec = bf16_download(d_dec_out);
    };

    std::vector<float> ref_pre, ref_dec, paged_pre, paged_dec, api_pre, api_dec;
    run_one(nullptr, 0, false, ref_pre, ref_dec);
    run_one(d_bt.get(), k_max_pages, false, paged_pre, paged_dec);
    run_one(d_bt.get(), k_max_pages, true, api_pre, api_dec);

    const std::vector<double> ref_pre_d(ref_pre.begin(), ref_pre.end());
    const std::vector<double> ref_dec_d(ref_dec.begin(), ref_dec.end());
    bool ok = true;
    ok &= OracleCheck{"gqa_solo_paged_prefill", 0.0, 0.0, 0.0}(paged_pre, ref_pre_d);
    ok &= OracleCheck{"gqa_solo_paged_decode", 0.0, 0.0, 0.0}(paged_dec, ref_dec_d);
    ok &= OracleCheck{"gqa_solo_paged_pack_prefill", 0.0, 0.0, 0.0}(api_pre, ref_pre_d);
    ok &= OracleCheck{"gqa_solo_paged_pack_decode", 0.0, 0.0, 0.0}(api_dec, ref_dec_d);
    return ok;
}

bool test_qsa_index_select_paged_tc_parity(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 4;
    constexpr int k_hd = 128;
    constexpr int k_ratio = 4;
    constexpr int k_pages = 32;
    constexpr int k_seq = k_pages * attn::k_kv_page_tokens;
    constexpr int k_blocks = k_seq / k_ratio;
    constexpr int k_budget = 64;
    constexpr int k_top = k_budget / k_ratio;

    std::vector<int32_t> bt(k_pages);
    for (int p = 0; p < k_pages; ++p) bt[static_cast<std::size_t>(p)] = k_pages - 1 - p;
    DeviceArray<int32_t> d_bt(bt);

    const auto k_raw_h = randn_bf16(rng, static_cast<std::size_t>(k_seq * k_hd), 0.35);
    const auto k_nw_h = randn(rng, k_hd, 0.5);
    DeviceArray<uint16_t> d_kraw(to_bf16(k_raw_h));
    DeviceArray<float> d_knw(k_nw_h);
    DeviceArray<float> d_tail_ref(static_cast<std::size_t>(k_ratio * k_hd));
    DeviceArray<float> d_tail_pg(static_cast<std::size_t>(k_ratio * k_hd));
    DeviceArray<uint8_t> d_pool_ref(static_cast<std::size_t>(k_blocks * k_hd));
    DeviceArray<uint8_t> d_pool_pg(static_cast<std::size_t>(k_blocks * k_hd));
    d_tail_ref.zero();
    d_tail_pg.zero();
    d_pool_ref.zero();
    d_pool_pg.zero();

    attn::QsaIndexAppend app_ref{};
    app_ref.k_raw = d_kraw.get();
    app_ref.k_norm_weight = d_knw.get();
    app_ref.norm_eps = 1e-6f;
    app_ref.rotary_dim = 64;
    app_ref.rope_theta = 10000000.0f;
    app_ref.head_dim = k_hd;
    app_ref.compress_ratio = k_ratio;
    app_ref.tokens = k_seq;
    app_ref.pos0 = 0;
    app_ref.k_raw_tail = d_tail_ref.get();
    app_ref.k_pool_fp8 = d_pool_ref.get();
    attn::qsa_index_append(app_ref, ctx.stream.get());

    attn::QsaIndexAppendPaged app_pg{};
    app_pg.k_raw = d_kraw.get();
    app_pg.k_norm_weight = d_knw.get();
    app_pg.norm_eps = 1e-6f;
    app_pg.rotary_dim = 64;
    app_pg.rope_theta = 10000000.0f;
    app_pg.head_dim = k_hd;
    app_pg.compress_ratio = k_ratio;
    app_pg.tokens = k_seq;
    app_pg.pos0 = 0;
    app_pg.block_table = d_bt.get();
    app_pg.max_pages = k_pages;
    app_pg.k_raw_tail = d_tail_pg.get();
    app_pg.k_pool_fp8 = d_pool_pg.get();
    attn::qsa_index_append_paged(app_pg, ctx.stream.get());

    bool ok = true;
    for (int m : {1, 8, 64}) {
        const auto q_h = randn_bf16(rng, static_cast<std::size_t>(m * k_q_heads * k_hd), 0.35);
        DeviceArray<uint16_t> d_q(to_bf16(q_h));
        const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, k_blocks);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(ws_b, 256));
        DeviceArray<int32_t> d_sel_ref(static_cast<std::size_t>(m * k_top));
        DeviceArray<int32_t> d_sel_pg(static_cast<std::size_t>(m * k_top));

        auto run_sel = [&](const uint8_t* pool, const int32_t* bt_ptr, int max_p, int32_t* out) {
            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q.get();
            sel.k_pool_fp8 = pool;
            sel.m = m;
            sel.q_heads = k_q_heads;
            sel.head_dim = k_hd;
            sel.compress_ratio = k_ratio;
            sel.budget_tokens = k_budget;
            sel.pos0 = k_seq - m;
            sel.max_blocks = k_blocks;
            sel.scratch = d_ws.get();
            sel.scratch_bytes = d_ws.bytes();
            sel.selected_blocks = out;
            sel.sort_output = true;
            sel.block_table = bt_ptr;
            sel.max_pages = max_p;
            attn::qsa_index_select(sel, ctx.stream.get());
        };
        run_sel(d_pool_ref.get(), nullptr, 0, d_sel_ref.get());
        run_sel(d_pool_pg.get(), d_bt.get(), k_pages, d_sel_pg.get());
        ctx.sync();
        const bool match = (d_sel_ref.download() == d_sel_pg.download());
        std::printf("%s qsa_index_select paged TC parity (m=%d)\n", match ? "PASS" : "FAIL", m);
        ok &= match;
    }
    return ok;
}

bool test_inkling2_decode_paged_smem_alignment(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 24;
    constexpr int k_kv_heads = 8;
    constexpr int k_head_dim = 128;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_rel_dim = 16;
    constexpr int k_rel_extent = 1024;
    constexpr int k_window = 1024;
    constexpr int k_proj_sliding = 8600;
    constexpr int k_proj_full = 8664;
    constexpr int k_page_tokens = 16;
    constexpr int k_pages_per_slot = 4;
    constexpr int k_slots = 2;
    constexpr int k_seq_len = 24;

    const auto rand_f32 = [&](std::size_t n, float scale) {
        std::vector<float> out(n);
        for (float& v : out) v = rng.uniform(-scale, scale);
        return out;
    };

    const DeviceArray<float> d_q_scale(rand_f32(static_cast<std::size_t>(k_q_heads) * k_head_dim, 0.5f));
    const DeviceArray<float> d_r_scale(rand_f32(static_cast<std::size_t>(k_q_heads) * k_rel_dim, 0.5f));
    const DeviceArray<float> d_rel_proj(rand_f32(static_cast<std::size_t>(k_rel_extent) * k_rel_dim, 0.1f));
    const DeviceArray<float> d_k_conv(rand_f32(static_cast<std::size_t>(4) * k_kv_dim, 0.25f));
    const DeviceArray<float> d_v_conv(rand_f32(static_cast<std::size_t>(4) * k_kv_dim, 0.25f));

    std::vector<SlotInput> h_slots(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[static_cast<std::size_t>(b)].slot_id = b;
        h_slots[static_cast<std::size_t>(b)].seq_tokens = k_seq_len;
        h_slots[static_cast<std::size_t>(b)].offset_rows = b;
        h_slots[static_cast<std::size_t>(b)].draft_tokens = 0;
    }
    const DeviceArray<SlotInput> d_slots(h_slots);

    std::vector<int32_t> h_bt(static_cast<std::size_t>(k_slots) * k_pages_per_slot, 0);
    for (int b = 0; b < k_slots; ++b) {
        for (int p = 0; p < k_pages_per_slot; ++p) {
            h_bt[static_cast<std::size_t>(b) * k_pages_per_slot + static_cast<std::size_t>(p)] =
                b * k_pages_per_slot + p;
        }
    }
    const DeviceArray<int32_t> d_bt(h_bt);

    const auto check_finite = [](const std::vector<uint16_t>& out_bf16) {
        for (uint16_t bits : out_bf16) {
            if (!std::isfinite(bf16_to_f32(bits))) return false;
        }
        return true;
    };

    bool ok = true;
    gpu::Paths paths{};
    paths.pdl = false;

    {
        constexpr int k_rings = 2;
        const std::vector<float> h_proj =
            rand_f32(static_cast<std::size_t>(k_slots) * k_proj_sliding, 0.5f);
        const std::vector<float> h_ck =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const std::vector<float> h_cv =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const std::size_t ring_elems = static_cast<std::size_t>(k_window) * k_kv_dim;
        const std::size_t ring_slot_elems = static_cast<std::size_t>(k_rings) * ring_elems;
        const std::size_t kpos_slot_elems = static_cast<std::size_t>(k_rings) * k_window;
        std::vector<uint16_t> h_k_ring(static_cast<std::size_t>(k_slots) * ring_slot_elems, 0);
        std::vector<uint16_t> h_v_ring(static_cast<std::size_t>(k_slots) * ring_slot_elems, 0);
        std::vector<int64_t> h_kpos(static_cast<std::size_t>(k_slots) * kpos_slot_elems, -1);
        for (int b = 0; b < k_slots; ++b) {
            for (int t = 0; t < k_seq_len; ++t) {
                h_kpos[static_cast<std::size_t>(b) * kpos_slot_elems + static_cast<std::size_t>(t)] =
                    t;
                for (int d = 0; d < k_kv_dim; ++d) {
                    const std::size_t off = static_cast<std::size_t>(b) * ring_slot_elems +
                                            static_cast<std::size_t>(t) * k_kv_dim +
                                            static_cast<std::size_t>(d);
                    h_k_ring[off] = f32_to_bf16(rng.uniform(-0.3f, 0.3f));
                    h_v_ring[off] = f32_to_bf16(rng.uniform(-0.3f, 0.3f));
                }
            }
        }
        h_kpos[static_cast<std::size_t>(k_window) + static_cast<std::size_t>(k_seq_len)] = 77777;
        const DeviceArray<float> d_proj(h_proj);
        DeviceArray<float> d_ck(h_ck), d_cv(h_cv);
        DeviceArray<uint16_t> d_kr(h_k_ring), d_vr(h_v_ring);
        DeviceArray<int64_t> d_kpos(h_kpos);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_slots) * k_q_heads * k_head_dim);

        attn::DecodePaged dp{};
        dp.proj = d_proj.get();
        dp.slots_dev = d_slots.get();
        dp.bucket_slots = k_slots;
        dp.max_rows = k_slots;
        dp.q_scale = d_q_scale.get();
        dp.r_scale = d_r_scale.get();
        dp.rel_proj = d_rel_proj.get();
        dp.k_conv = d_k_conv.get();
        dp.v_conv = d_v_conv.get();
        dp.conv_k_state_base = d_ck.get();
        dp.conv_v_state_base = d_cv.get();
        dp.conv_slot_stride_elems = 3 * k_kv_dim;
        dp.k_cache = d_kr.get();
        dp.v_cache = d_vr.get();
        dp.ring_slot_stride_bytes = static_cast<int64_t>(ring_slot_elems * sizeof(uint16_t));
        dp.kpos_base = d_kpos.get();
        dp.format = kv::Format::bf16;
        dp.window = k_window;
        dp.log_scaling = false;
        dp.out = d_out.get();
        attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
        ctx.sync();
        const auto got_kpos = d_kpos.download();
        const bool kpos_ok =
            got_kpos[static_cast<std::size_t>(k_seq_len)] == k_seq_len &&
            got_kpos[kpos_slot_elems + static_cast<std::size_t>(k_seq_len)] == k_seq_len &&
            got_kpos[static_cast<std::size_t>(k_window) + static_cast<std::size_t>(k_seq_len)] ==
                77777;
        const bool pass = check_finite(d_out.download()) && kpos_ok;
        std::printf("%s inkling2 decode_paged sliding bf16 (k_gqa=3 smem + multi-ring kpos)\n",
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    for (kv::Format fmt :
         {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4}) {
        const std::vector<float> h_proj =
            rand_f32(static_cast<std::size_t>(k_slots) * k_proj_full, 0.5f);
        const std::vector<float> h_ck =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const std::vector<float> h_cv =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const int total_pages = k_slots * k_pages_per_slot;
        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        const std::size_t k_page_b = kv::k_bytes(fmt, k_page_tokens, kv_cfg);
        const std::size_t v_page_b = kv::v_bytes(fmt, k_page_tokens, kv_cfg);
        const std::size_t aux_page_b = kv::aux_bytes(fmt, k_page_tokens, kv_cfg);
        DeviceArray<uint8_t> d_k(static_cast<std::size_t>(total_pages) * k_page_b);
        DeviceArray<uint8_t> d_v(static_cast<std::size_t>(total_pages) * v_page_b);
        DeviceArray<uint8_t> d_aux(std::max<std::size_t>(
            static_cast<std::size_t>(total_pages) * aux_page_b, 256));
        d_k.zero();
        d_v.zero();
        d_aux.zero();

        const bool is_sealed = kv::is_sealed(fmt);
        const std::size_t sink_slot_elems =
            static_cast<std::size_t>(k_kv_heads) * kv::k_seal_sink_tokens * k_head_dim;
        const std::size_t win_slot_elems =
            static_cast<std::size_t>(k_kv_heads) * kv::k_seal_ring_tokens * k_head_dim;
        DeviceArray<uint16_t> d_ksink(
            is_sealed ? static_cast<std::size_t>(k_slots) * sink_slot_elems : 1);
        DeviceArray<uint16_t> d_vsink(
            is_sealed ? static_cast<std::size_t>(k_slots) * sink_slot_elems : 1);
        DeviceArray<uint16_t> d_kwin(
            is_sealed ? static_cast<std::size_t>(k_slots) * win_slot_elems : 1);
        DeviceArray<uint16_t> d_vwin(
            is_sealed ? static_cast<std::size_t>(k_slots) * win_slot_elems : 1);
        d_ksink.zero();
        d_vsink.zero();
        d_kwin.zero();
        d_vwin.zero();

        const DeviceArray<float> d_proj(h_proj);
        DeviceArray<float> d_ck(h_ck), d_cv(h_cv);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_slots) * k_q_heads * k_head_dim);

        attn::DecodePaged dp{};
        dp.proj = d_proj.get();
        dp.slots_dev = d_slots.get();
        dp.bucket_slots = k_slots;
        dp.max_rows = k_slots;
        dp.q_scale = d_q_scale.get();
        dp.r_scale = d_r_scale.get();
        dp.rel_proj = d_rel_proj.get();
        dp.k_conv = d_k_conv.get();
        dp.v_conv = d_v_conv.get();
        dp.conv_k_state_base = d_ck.get();
        dp.conv_v_state_base = d_cv.get();
        dp.conv_slot_stride_elems = 3 * k_kv_dim;
        dp.k_cache = d_k.get();
        dp.v_cache = d_v.get();
        dp.aux_cache = aux_page_b > 0 ? d_aux.get() : nullptr;
        dp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
        dp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
        dp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_b);
        dp.k_sink_base = is_sealed ? d_ksink.get() : nullptr;
        dp.v_sink_base = is_sealed ? d_vsink.get() : nullptr;
        dp.sink_slot_stride_bytes =
            is_sealed ? static_cast<int64_t>(sink_slot_elems * sizeof(uint16_t)) : 0;
        dp.k_win_base = is_sealed ? d_kwin.get() : nullptr;
        dp.v_win_base = is_sealed ? d_vwin.get() : nullptr;
        dp.win_slot_stride_bytes =
            is_sealed ? static_cast<int64_t>(win_slot_elems * sizeof(uint16_t)) : 0;
        dp.block_tables = d_bt.get();
        dp.max_pages_per_slot = k_pages_per_slot;
        dp.format = fmt;
        dp.window = 0;
        dp.log_scaling = true;
        dp.out = d_out.get();
        attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
        ctx.sync();
        const bool pass = check_finite(d_out.download());
        std::printf("%s inkling2 decode_paged full %s (k_gqa=3 smem alignment)\n",
                    pass ? "PASS" : "FAIL", kv::name_of(fmt).data());
        ok &= pass;
    }

    return ok;
}

bool test_inkling2_decode_paged_multirow_and_lb_parity(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 24;
    constexpr int k_kv_heads = 8;
    constexpr int k_head_dim = 128;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_rel_dim = attn::k_rel_dim;
    constexpr int k_rel_extent = attn::k_rel_extent;
    constexpr int k_page_tokens = 16;
    constexpr int k_pre_len = 40;
    constexpr int k_rows_per_slot = 5;
    constexpr int k_slots = 2;
    constexpr int k_max_rows = k_slots * k_rows_per_slot;
    constexpr int k_pages_per_slot = 6;
    constexpr int k_total_pages = k_slots * k_pages_per_slot;

    const gpu::Paths paths = ctx.paths;
    const auto h_q_scale = randn(rng, static_cast<std::size_t>(k_q_heads * k_head_dim), 0.25);
    const auto h_r_scale = randn(rng, static_cast<std::size_t>(k_q_heads * k_rel_dim), 0.25);
    const auto h_rel_proj = randn(rng, static_cast<std::size_t>(k_rel_dim * k_rel_extent), 0.15);
    const auto h_k_conv_full = randn(rng, static_cast<std::size_t>(4 * k_kv_dim), 0.2);
    const auto h_v_conv_full = randn(rng, static_cast<std::size_t>(4 * k_kv_dim), 0.2);
    const auto h_ck_init = randn(rng, static_cast<std::size_t>(3 * k_kv_dim), 0.25);
    const auto h_cv_init = randn(rng, static_cast<std::size_t>(3 * k_kv_dim), 0.25);
    const auto h_k_pre = randn_bf16(rng, static_cast<std::size_t>(k_pre_len * k_kv_dim), 0.35);
    const auto h_v_pre = randn_bf16(rng, static_cast<std::size_t>(k_pre_len * k_kv_dim), 0.35);
    const auto h_proj_r1 = randn(
        rng, static_cast<std::size_t>(k_rows_per_slot * attn::k_proj_cols_full), 0.25);
    const auto h_proj_r2 = randn(
        rng, static_cast<std::size_t>(k_rows_per_slot * attn::k_proj_cols_full), 0.25);

    const DeviceArray<float> d_q_scale(h_q_scale), d_r_scale(h_r_scale), d_rel_proj(h_rel_proj);
    const DeviceArray<float> d_kc_full(h_k_conv_full), d_vc_full(h_v_conv_full);
    const DeviceArray<uint16_t> d_k_pre(to_bf16(h_k_pre)), d_v_pre(to_bf16(h_v_pre));

    std::vector<int32_t> h_bt(static_cast<std::size_t>(k_total_pages));
    for (int s = 0; s < k_slots; ++s) {
        for (int p = 0; p < k_pages_per_slot; ++p) {
            h_bt[static_cast<std::size_t>(s * k_pages_per_slot + p)] =
                k_total_pages - 1 - (s * k_pages_per_slot + p);
        }
    }
    const DeviceArray<int32_t> d_bt(h_bt);

    std::vector<float> h_proj_b_r1(
        static_cast<std::size_t>(k_max_rows * attn::k_proj_cols_full), 0.0f);
    std::vector<float> h_proj_b_r2(
        static_cast<std::size_t>(k_max_rows * attn::k_proj_cols_full), 0.0f);
    for (int s = 0; s < k_slots; ++s) {
        std::copy(h_proj_r1.begin(), h_proj_r1.end(),
                  h_proj_b_r1.begin() +
                      static_cast<std::ptrdiff_t>(s * k_rows_per_slot * attn::k_proj_cols_full));
        std::copy(h_proj_r2.begin(), h_proj_r2.end(),
                  h_proj_b_r2.begin() +
                      static_cast<std::ptrdiff_t>(s * k_rows_per_slot * attn::k_proj_cols_full));
    }
    const DeviceArray<float> d_proj_r1_solo(h_proj_r1), d_proj_r2_solo(h_proj_r2);
    const DeviceArray<float> d_proj_r1_batch(h_proj_b_r1), d_proj_r2_batch(h_proj_b_r2);

    const std::array<int32_t, k_slots> h_acc = {5, 5};
    const DeviceArray<int32_t> d_acc(std::vector<int32_t>(h_acc.begin(), h_acc.end()));

    std::vector<kernels::SlotInput> h_slots_r1(k_slots), h_slots_r2(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        h_slots_r1[static_cast<std::size_t>(s)] = kernels::SlotInput{
            .slot_id = s, .token_id = 1, .seq_tokens = k_pre_len,
            .new_page_id = -1, .new_logical_page = -1,
            .draft_tokens = k_rows_per_slot - 1, .offset_rows = s * k_rows_per_slot};
        h_slots_r2[static_cast<std::size_t>(s)] = kernels::SlotInput{
            .slot_id = s, .token_id = 1, .seq_tokens = k_pre_len + k_rows_per_slot,
            .new_page_id = -1, .new_logical_page = -1,
            .draft_tokens = k_rows_per_slot - 1, .offset_rows = s * k_rows_per_slot};
    }
    const DeviceArray<kernels::SlotInput> d_slots_r1(h_slots_r1), d_slots_r2(h_slots_r2);

    bool ok = true;
    const std::array<kv::Format, 3> fmts = {
        kv::Format::bf16, kv::Format::fp8, kv::Format::int8};
    for (kv::Format fmt : fmts) {
        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        const std::size_t k_page_b = kv::k_bytes(fmt, k_page_tokens, kv_cfg);
        const std::size_t v_page_b = kv::v_bytes(fmt, k_page_tokens, kv_cfg);
        const int cap_toks = k_pages_per_slot * k_page_tokens;

        DeviceArray<uint8_t> d_k_solo(kv::k_bytes(fmt, cap_toks, kv_cfg));
        DeviceArray<uint8_t> d_v_solo(kv::v_bytes(fmt, cap_toks, kv_cfg));
        d_k_solo.zero();
        d_v_solo.zero();
        attn::PackKv pk{};
        pk.format = fmt;
        pk.k = d_k_pre.get();
        pk.v = d_v_pre.get();
        pk.tokens = k_pre_len;
        pk.pos0 = 0;
        pk.k_cache = d_k_solo.get();
        pk.v_cache = d_v_solo.get();
        attn::pack_kv(pk, ctx.stream.get());

        DeviceArray<float> d_ck_solo(h_ck_init), d_cv_solo(h_cv_init);
        const auto wb = attn::workspace_bytes(ctx.facts, paths, k_rows_per_slot, cap_toks, fmt);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> d_ctrs(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        d_ctrs.zero();
        DeviceArray<uint16_t> d_out_solo_r1(k_rows_per_slot * k_q_heads * k_head_dim);
        DeviceArray<uint16_t> d_out_solo_r2(k_rows_per_slot * k_q_heads * k_head_dim);

        auto run_solo_ref = [&](const float* proj_dev, int pos, uint16_t* out_dev) {
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos});
            attn::Decode dec{};
            dec.proj = proj_dev;
            dec.m = k_rows_per_slot;
            dec.q_scale = d_q_scale.get();
            dec.r_scale = d_r_scale.get();
            dec.rel_proj = d_rel_proj.get();
            dec.k_conv = d_kc_full.get();
            dec.v_conv = d_vc_full.get();
            dec.conv_k_state = d_ck_solo.get();
            dec.conv_v_state = d_cv_solo.get();
            dec.k_cache = d_k_solo.get();
            dec.v_cache = d_v_solo.get();
            dec.format = fmt;
            dec.cache_rows = cap_toks;
            dec.pos = d_pos.get();
            dec.window = 0;
            dec.log_scaling = true;
            dec.workspace = attn::Workspace{d_ws.get(), d_ws.bytes(), d_ctrs.get(), d_ctrs.bytes()};
            dec.out = out_dev;
            attn::decode(dec, ctx.facts, paths, ctx.stream.get());
            ctx.sync();
        };
        run_solo_ref(d_proj_r1_solo.get(), k_pre_len, d_out_solo_r1.get());
        run_solo_ref(d_proj_r2_solo.get(), k_pre_len + k_rows_per_slot, d_out_solo_r2.get());

        DeviceArray<uint8_t> d_k_pg(static_cast<std::size_t>(k_total_pages) * k_page_b);
        DeviceArray<uint8_t> d_v_pg(static_cast<std::size_t>(k_total_pages) * v_page_b);
        d_k_pg.zero();
        d_v_pg.zero();
        for (int s = 0; s < k_slots; ++s) {
            attn::PackKvPaged pkp{};
            pkp.format = fmt;
            pkp.k = d_k_pre.get();
            pkp.v = d_v_pre.get();
            pkp.tokens = k_pre_len;
            pkp.pos0 = 0;
            pkp.block_table = d_bt.get() + s * k_pages_per_slot;
            pkp.max_pages = k_pages_per_slot;
            pkp.k_cache = d_k_pg.get();
            pkp.v_cache = d_v_pg.get();
            pkp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            pkp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            attn::pack_kv_paged(pkp, ctx.stream.get());
        }

        std::vector<float> h_ck_slots(static_cast<std::size_t>(k_slots * 3 * k_kv_dim));
        std::vector<float> h_cv_slots(static_cast<std::size_t>(k_slots * 3 * k_kv_dim));
        for (int s = 0; s < k_slots; ++s) {
            std::copy(h_ck_init.begin(), h_ck_init.end(),
                      h_ck_slots.begin() + static_cast<std::ptrdiff_t>(s * 3 * k_kv_dim));
            std::copy(h_cv_init.begin(), h_cv_init.end(),
                      h_cv_slots.begin() + static_cast<std::ptrdiff_t>(s * 3 * k_kv_dim));
        }
        DeviceArray<float> d_ck_pg(h_ck_slots), d_cv_pg(h_cv_slots);
        DeviceArray<uint16_t> d_kv_stash(static_cast<std::size_t>(k_max_rows) * 2 * k_kv_dim);
        DeviceArray<float> d_ck_stash(static_cast<std::size_t>(k_max_rows) * k_kv_dim);
        DeviceArray<float> d_cv_stash(static_cast<std::size_t>(k_max_rows) * k_kv_dim);
        DeviceArray<uint16_t> d_out_pg_r1(static_cast<std::size_t>(k_max_rows) * k_q_heads * k_head_dim);
        DeviceArray<uint16_t> d_out_pg_r2(static_cast<std::size_t>(k_max_rows) * k_q_heads * k_head_dim);

        auto run_paged_round = [&](const float* proj_dev, const kernels::SlotInput* slots_dev,
                                   uint16_t* out_dev) {
            attn::DecodePaged dp{};
            dp.proj = proj_dev;
            dp.slots_dev = slots_dev;
            dp.bucket_slots = k_slots;
            dp.max_rows = k_max_rows;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_kc_full.get();
            dp.v_conv = d_vc_full.get();
            dp.conv_k_state_base = d_ck_pg.get();
            dp.conv_v_state_base = d_cv_pg.get();
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.k_cache = d_k_pg.get();
            dp.v_cache = d_v_pg.get();
            dp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            dp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            dp.kv_stash = d_kv_stash.get();
            dp.conv_k_stash = d_ck_stash.get();
            dp.conv_v_stash = d_cv_stash.get();
            dp.block_tables = d_bt.get();
            dp.max_pages_per_slot = k_pages_per_slot;
            dp.format = fmt;
            dp.window = 0;
            dp.log_scaling = true;
            dp.read_only_verify = true;
            dp.out = out_dev;
            attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());

            attn::CommitConvKvSlots ck{};
            ck.num_visits = 1;
            ck.max_rows = k_max_rows;
            ck.slots_dev = slots_dev;
            ck.slot_accepted_dev = d_acc.get();
            ck.bucket_slots = k_slots;
            ck.conv_k_stash_base = d_ck_stash.get();
            ck.conv_v_stash_base = d_cv_stash.get();
            ck.conv_k_state_base = d_ck_pg.get();
            ck.conv_v_state_base = d_cv_pg.get();
            ck.conv_slot_stride_elems = 3 * k_kv_dim;
            attn::commit_conv_kv_slots(ck, ctx.stream.get());

            attn::CommitFullKvSlots cf{};
            cf.format = fmt;
            cf.full_visits = 1;
            cf.max_rows = k_max_rows;
            cf.slots_dev = slots_dev;
            cf.slot_accepted_dev = d_acc.get();
            cf.bucket_slots = k_slots;
            cf.block_tables = d_bt.get();
            cf.max_pages_per_slot = k_pages_per_slot;
            cf.kv_stash_base = d_kv_stash.get();
            cf.k_cache[0] = d_k_pg.get();
            cf.v_cache[0] = d_v_pg.get();
            cf.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            cf.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            attn::commit_full_kv_slots(cf, ctx.stream.get());
            ctx.sync();
        };
        run_paged_round(d_proj_r1_batch.get(), d_slots_r1.get(), d_out_pg_r1.get());
        run_paged_round(d_proj_r2_batch.get(), d_slots_r2.get(), d_out_pg_r2.get());

        const auto ref1 = to_f64_vec(bf16_download(d_out_solo_r1));
        const auto ref2 = to_f64_vec(bf16_download(d_out_solo_r2));
        const auto got1 = bf16_download(d_out_pg_r1);
        const auto got2 = bf16_download(d_out_pg_r2);
        const std::size_t slot_elems = static_cast<std::size_t>(k_rows_per_slot) * k_q_heads * k_head_dim;
        double max_rel = 0.0;
        for (int s = 0; s < k_slots; ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * slot_elems;
            const std::vector<float> s1(got1.begin() + static_cast<std::ptrdiff_t>(off),
                                        got1.begin() + static_cast<std::ptrdiff_t>(off + slot_elems));
            const std::vector<float> s2(got2.begin() + static_cast<std::ptrdiff_t>(off),
                                        got2.begin() + static_cast<std::ptrdiff_t>(off + slot_elems));
            max_rel = std::max(max_rel, rel_l2(s1, ref1));
            max_rel = std::max(max_rel, rel_l2(s2, ref2));
        }
        const bool pass = max_rel <= 2e-2;
        std::printf("%s inkling2 decode_paged 2-round multirow+commit %s rel_l2=%.5f\n",
                    pass ? "PASS" : "FAIL", kv::name_of(fmt).data(), max_rel);
        ok &= pass;
    }

    return ok;
}

bool test_gqa_solo_vs_batch_paged_parity(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_pre_len = 280;
    constexpr int k_slot_rows = 5;
    constexpr int k_slots = 4;
    constexpr int k_max_rows = k_slots * k_slot_rows;
    constexpr int k_max_pages = 32;
    const int total_toks = k_pre_len + k_slot_rows;
    const int need_pages = math::ceil_div(total_toks, attn::k_kv_page_tokens);
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const auto [k_page_bytes, v_page_bytes, aux_page_bytes] =
        gqa_page_strides(fmt, k_kv_heads, k_d);
    const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(k_kv_heads, k_d);
    const std::size_t win_bytes = attn::gqa_seal_win_bytes(k_kv_heads, k_d);

    auto h_k = randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
    auto h_v = randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
    auto h_q = randn_bf16(rng, static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d), 0.35);
    auto h_g = randn_bf16(rng, static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d), 0.5);

    DeviceArray<uint16_t> d_k_all(to_bf16(h_k)), d_v_all(to_bf16(h_v));
    DeviceArray<uint16_t> d_q_solo(to_bf16(h_q)), d_g_solo(to_bf16(h_g));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_pre_len});

    DeviceArray<uint8_t> d_kc_solo(k_max_pages * k_page_bytes);
    DeviceArray<uint8_t> d_vc_solo(k_max_pages * v_page_bytes);
    DeviceArray<uint8_t> d_ac_solo(k_max_pages * aux_page_bytes);
    DeviceArray<uint8_t> d_ks_solo(sink_bytes), d_vs_solo(sink_bytes);
    DeviceArray<uint8_t> d_kw_solo(win_bytes), d_vw_solo(win_bytes);
    DeviceArray<uint16_t> d_out_solo(static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d));
    DeviceArray<uint8_t> d_ws_solo(
        std::max<std::size_t>(attn::gqa_decode_scratch_bytes(k_slot_rows, shape), 256u));

    attn::GqaPackKv pk{};
    pk.format = fmt;
    pk.k = d_k_all.get();
    pk.v = d_v_all.get();
    pk.tokens = total_toks;
    pk.pos0 = 0;
    pk.k_cache = d_kc_solo.get();
    pk.v_cache = d_vc_solo.get();
    pk.aux_cache = d_ac_solo.get();
    pk.k_sink = d_ks_solo.get();
    pk.v_sink = d_vs_solo.get();
    pk.k_win = d_kw_solo.get();
    pk.v_win = d_vw_solo.get();
    pk.shape = shape;
    attn::gqa_pack_kv(pk, ctx.stream.get());

    attn::GqaDecode solo{};
    solo.q = d_q_solo.get();
    solo.gate = d_g_solo.get();
    solo.m = k_slot_rows;
    solo.format = fmt;
    solo.k_cache = d_kc_solo.get();
    solo.v_cache = d_vc_solo.get();
    solo.aux_cache = d_ac_solo.get();
    solo.k_sink = d_ks_solo.get();
    solo.v_sink = d_vs_solo.get();
    solo.k_win = d_kw_solo.get();
    solo.v_win = d_vw_solo.get();
    solo.pos_dev = d_pos.get();
    solo.max_ctx_tokens = k_max_pages * attn::k_kv_page_tokens;
    solo.scale = scale;
    solo.scratch = d_ws_solo.get();
    solo.scratch_bytes = d_ws_solo.bytes();
    solo.out = d_out_solo.get();
    solo.shape = shape;
    solo.sms = ctx.facts.sms;
    attn::gqa_decode(solo, ctx.stream.get());

    DeviceArray<uint8_t> d_kc_pg(k_slots * k_max_pages * k_page_bytes);
    DeviceArray<uint8_t> d_vc_pg(k_slots * k_max_pages * v_page_bytes);
    DeviceArray<uint8_t> d_ac_pg(k_slots * k_max_pages * aux_page_bytes);
    DeviceArray<uint8_t> d_ks_pg(k_slots * sink_bytes), d_vs_pg(k_slots * sink_bytes);
    DeviceArray<uint8_t> d_kw_pg(k_slots * win_bytes), d_vw_pg(k_slots * win_bytes);
    std::vector<int32_t> h_bt(k_slots * k_max_pages, -1);
    for (int s = 0; s < k_slots; ++s) {
        for (int p = 0; p < need_pages; ++p) {
            h_bt[static_cast<std::size_t>(s * k_max_pages + p)] = s * k_max_pages + (need_pages - 1 - p);
        }
    }
    DeviceArray<int32_t> d_bt(h_bt);
    for (int s = 0; s < k_slots; ++s) {
        attn::GqaPackKvPaged pkp{};
        pkp.format = fmt;
        pkp.k = d_k_all.get();
        pkp.v = d_v_all.get();
        pkp.tokens = k_pre_len;
        pkp.pos0 = 0;
        pkp.block_table = d_bt.get() + s * k_max_pages;
        pkp.max_pages = k_max_pages;
        pkp.k_cache = d_kc_pg.get();
        pkp.v_cache = d_vc_pg.get();
        pkp.aux_cache = d_ac_pg.get();
        pkp.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        pkp.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        pkp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        pkp.k_sink = d_ks_pg.get() + static_cast<std::size_t>(s) * sink_bytes;
        pkp.v_sink = d_vs_pg.get() + static_cast<std::size_t>(s) * sink_bytes;
        pkp.k_win = d_kw_pg.get() + static_cast<std::size_t>(s) * win_bytes;
        pkp.v_win = d_vw_pg.get() + static_cast<std::size_t>(s) * win_bytes;
        pkp.shape = shape;
        attn::gqa_pack_kv_paged(pkp, ctx.stream.get());
    }

    std::vector<SlotInput> h_slots(k_slots);
    std::vector<float> h_q_pg(static_cast<std::size_t>(k_max_rows * k_q_heads * k_d));
    std::vector<float> h_g_pg(static_cast<std::size_t>(k_max_rows * k_q_heads * k_d));
    std::vector<float> h_kn_pg(static_cast<std::size_t>(k_max_rows * k_kv_heads * k_d));
    std::vector<float> h_vn_pg(static_cast<std::size_t>(k_max_rows * k_kv_heads * k_d));
    for (int s = 0; s < k_slots; ++s) {
        h_slots[static_cast<std::size_t>(s)].slot_id = s;
        h_slots[static_cast<std::size_t>(s)].seq_tokens = k_pre_len;
        h_slots[static_cast<std::size_t>(s)].offset_rows = s * k_slot_rows;
        h_slots[static_cast<std::size_t>(s)].draft_tokens = k_slot_rows - 1;
        std::copy(h_q.begin(), h_q.end(),
                  h_q_pg.begin() + static_cast<std::ptrdiff_t>(s * k_slot_rows * k_q_heads * k_d));
        std::copy(h_g.begin(), h_g.end(),
                  h_g_pg.begin() + static_cast<std::ptrdiff_t>(s * k_slot_rows * k_q_heads * k_d));
        std::copy_n(h_k.data() + k_pre_len * k_kv_heads * k_d, k_slot_rows * k_kv_heads * k_d,
                    h_kn_pg.data() + s * k_slot_rows * k_kv_heads * k_d);
        std::copy_n(h_v.data() + k_pre_len * k_kv_heads * k_d, k_slot_rows * k_kv_heads * k_d,
                    h_vn_pg.data() + s * k_slot_rows * k_kv_heads * k_d);
    }
    DeviceArray<SlotInput> d_slots(h_slots);
    DeviceArray<uint16_t> d_q_pg(to_bf16(h_q_pg)), d_g_pg(to_bf16(h_g_pg));
    DeviceArray<uint16_t> d_kn_pg(to_bf16(h_kn_pg)), d_vn_pg(to_bf16(h_vn_pg));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_max_rows * 2 * k_kv_heads * k_d));
    DeviceArray<uint16_t> d_out_pg(static_cast<std::size_t>(k_max_rows * k_q_heads * k_d));
    DeviceArray<uint8_t> d_ws_pg(
        std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(k_max_rows, shape), 256u));

    attn::GqaPackKvSlots pks{};
    pks.format = fmt;
    pks.k = d_kn_pg.get();
    pks.v = d_vn_pg.get();
    pks.slots_dev = d_slots.get();
    pks.bucket_slots = k_slots;
    pks.max_rows = k_max_rows;
    pks.block_tables = d_bt.get();
    pks.max_pages_per_slot = k_max_pages;
    pks.k_cache = d_kc_pg.get();
    pks.v_cache = d_vc_pg.get();
    pks.aux_cache = d_ac_pg.get();
    pks.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    pks.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    pks.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    pks.k_sink_base = d_ks_pg.get();
    pks.v_sink_base = d_vs_pg.get();
    pks.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
    pks.k_win_base = d_kw_pg.get();
    pks.v_win_base = d_vw_pg.get();
    pks.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
    pks.seal_kv_stash = d_stash.get();
    pks.shape = shape;
    attn::gqa_pack_kv_slots(pks, ctx.stream.get());

    attn::GqaDecodePaged dec{};
    dec.q = d_q_pg.get();
    dec.gate = d_g_pg.get();
    dec.gate_head_stride = k_d;
    dec.gate_row_stride = k_q_heads * k_d;
    dec.format = fmt;
    dec.slots_dev = d_slots.get();
    dec.bucket_slots = k_slots;
    dec.max_rows = k_max_rows;
    dec.block_tables = d_bt.get();
    dec.max_pages_per_slot = k_max_pages;
    dec.k_cache = d_kc_pg.get();
    dec.v_cache = d_vc_pg.get();
    dec.aux_cache = d_ac_pg.get();
    dec.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    dec.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    dec.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    dec.k_sink_base = d_ks_pg.get();
    dec.v_sink_base = d_vs_pg.get();
    dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
    dec.k_win_base = d_kw_pg.get();
    dec.v_win_base = d_vw_pg.get();
    dec.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
    dec.seal_kv_stash = d_stash.get();
    dec.read_only_verify = true;
    dec.scale = scale;
    dec.scratch = d_ws_pg.get();
    dec.scratch_bytes = d_ws_pg.bytes();
    dec.out = d_out_pg.get();
    dec.shape = shape;
    dec.sms = ctx.facts.sms;
    attn::gqa_decode_paged(dec, ctx.stream.get());
    ctx.sync();

    const auto solo_out = bf16_download(d_out_solo);
    const auto pg_out = bf16_download(d_out_pg);
    const std::size_t slot_elems = static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d);
    const std::vector<double> ref_d(solo_out.begin(), solo_out.end());
    std::vector<float> got0(pg_out.begin(), pg_out.begin() + static_cast<std::ptrdiff_t>(slot_elems));
    char label[96];
    std::snprintf(label, sizeof(label), "gqa_solo_vs_batch_paged[%s]", kv::name_of(fmt).data());
    return OracleCheck{label, 0.005, 0.004, 0.0}(got0, ref_d);
}

bool test_gqa_paged_tree_mask_and_compact(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_slots = 4;
    constexpr int k_nodes = 6;
    constexpr int k_total_rows = k_slots * k_nodes;
    constexpr int k_max_pages_per_slot = 8;
    constexpr int k_total_pages = 32;
    const std::array<int, k_slots> k_lens = {18, 33, 15, 42};

    attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const bool sealed = kv::is_sealed(fmt);
    const auto strides = gqa_page_strides(fmt, k_kv_heads, k_d);
    const int64_t ks = static_cast<int64_t>(strides.k_bytes);
    const int64_t vs = static_cast<int64_t>(strides.v_bytes);
    const int64_t as = static_cast<int64_t>(strides.aux_bytes);
    const int64_t sink_stride = static_cast<int64_t>(attn::gqa_seal_sink_bytes(k_kv_heads, k_d));
    const int64_t win_stride = static_cast<int64_t>(attn::gqa_seal_win_bytes(k_kv_heads, k_d));

    DeviceArray<uint8_t> d_k(static_cast<std::size_t>(k_total_pages) * static_cast<std::size_t>(ks));
    DeviceArray<uint8_t> d_v(static_cast<std::size_t>(k_total_pages) * static_cast<std::size_t>(vs));
    DeviceArray<uint8_t> d_aux(static_cast<std::size_t>(k_total_pages) * static_cast<std::size_t>(as));
    DeviceArray<uint8_t> d_ksink(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(sink_stride));
    DeviceArray<uint8_t> d_vsink(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(sink_stride));
    DeviceArray<uint8_t> d_kwin(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(win_stride));
    DeviceArray<uint8_t> d_vwin(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(win_stride));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_total_rows) * 2u * k_kv_heads * k_d);

    std::vector<int32_t> bt(static_cast<std::size_t>(k_slots * k_max_pages_per_slot), -1);
    int next_page = 0;
    std::vector<std::vector<float>> hist_k(k_slots), hist_v(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        const int need_p = (k_lens[static_cast<std::size_t>(s)] + k_nodes + 1 + 15) / 16;
        for (int p = 0; p < need_p; ++p) {
            bt[static_cast<std::size_t>(s * k_max_pages_per_slot + p)] = next_page++;
        }
        hist_k[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(k_lens[static_cast<std::size_t>(s)]) * k_kv_heads * k_d, 0.35);
        hist_v[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(k_lens[static_cast<std::size_t>(s)]) * k_kv_heads * k_d, 0.35);
    }
    DeviceArray<int32_t> d_bt(bt);
    for (int s = 0; s < k_slots; ++s) {
        DeviceArray<uint16_t> dk_s(to_bf16(hist_k[static_cast<std::size_t>(s)]));
        DeviceArray<uint16_t> dv_s(to_bf16(hist_v[static_cast<std::size_t>(s)]));
        attn::gqa_pack_kv_paged(
            {.format = fmt, .k = dk_s.get(), .v = dv_s.get(), .tokens = k_lens[static_cast<std::size_t>(s)],
             .pos0 = 0, .block_table = d_bt.get() + s * k_max_pages_per_slot,
             .max_pages = k_max_pages_per_slot, .k_cache = d_k.get(), .v_cache = d_v.get(),
             .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
             .aux_page_stride_bytes = as,
             .k_sink = d_ksink.get() + s * sink_stride, .v_sink = d_vsink.get() + s * sink_stride,
             .k_win = d_kwin.get() + s * win_stride, .v_win = d_vwin.get() + s * win_stride,
             .shape = shape},
            ctx.stream.get());
    }

    std::vector<kernels::TreeSpec> h_trees(k_slots);
    std::vector<SlotInput> h_slots(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        kernels::TreeSpec ts{};
        ts.num_nodes = k_nodes;
        const std::array<int8_t, 6> par =
            (s % 2 == 0) ? std::array<int8_t, 6>{-1, 0, 1, 2, 1, 0}
                         : std::array<int8_t, 6>{-1, 0, 1, 0, 3, 3};
        for (int i = 0; i < k_nodes; ++i) {
            ts.parent[i] = par[static_cast<std::size_t>(i)];
            ts.depth[i] = (i == 0) ? 0 : static_cast<int8_t>(ts.depth[ts.parent[i]] + 1);
            ts.attn_mask[i] =
                (i == 0) ? uint64_t{1} : (ts.attn_mask[ts.parent[i]] | (uint64_t{1} << i));
        }
        h_trees[static_cast<std::size_t>(s)] = ts;
        h_slots[static_cast<std::size_t>(s)] = SlotInput{
            .slot_id = s, .seq_tokens = k_lens[static_cast<std::size_t>(s)],
            .draft_tokens = k_nodes - 1, .offset_rows = s * k_nodes};
    }
    DeviceArray<kernels::TreeSpec> d_trees(h_trees);
    DeviceArray<SlotInput> d_slots(h_slots);

    const std::vector<float> q_f = randn_bf16(rng, static_cast<std::size_t>(k_total_rows) * k_q_heads * k_d, 0.4);
    const std::vector<float> k_f = randn_bf16(rng, static_cast<std::size_t>(k_total_rows) * k_kv_heads * k_d, 0.4);
    const std::vector<float> v_f = randn_bf16(rng, static_cast<std::size_t>(k_total_rows) * k_kv_heads * k_d, 0.4);
    DeviceArray<uint16_t> d_q(to_bf16(q_f)), d_k_in(to_bf16(k_f)), d_v_in(to_bf16(v_f));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_total_rows) * k_q_heads * k_d);
    DeviceArray<uint8_t> d_ws(attn::gqa_decode_paged_scratch_bytes(k_total_rows, shape));

    attn::gqa_pack_kv_slots(
        {.format = fmt, .k = d_k_in.get(), .v = d_v_in.get(), .slots_dev = d_slots.get(),
         .bucket_slots = k_slots, .max_rows = k_total_rows, .block_tables = d_bt.get(),
         .max_pages_per_slot = k_max_pages_per_slot, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(),
         .v_sink_base = d_vsink.get(), .sink_slot_stride_bytes = sink_stride,
         .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(), .win_slot_stride_bytes = win_stride,
         .seal_kv_stash = sealed ? d_stash.get() : nullptr, .shape = shape},
        ctx.stream.get());
    attn::gqa_decode_paged(
        {.q = d_q.get(), .format = fmt, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(), .v_sink_base = d_vsink.get(),
         .sink_slot_stride_bytes = sink_stride, .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(),
         .win_slot_stride_bytes = win_stride, .seal_kv_stash = sealed ? d_stash.get() : nullptr,
         .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages_per_slot,
         .slots_dev = d_slots.get(), .slot_trees = d_trees.get(), .bucket_slots = k_slots,
         .max_rows = k_total_rows, .read_only_verify = true, .scale = scale, .scratch = d_ws.get(),
         .scratch_bytes = d_ws.bytes(), .out = d_out.get(), .shape = shape, .sms = ctx.facts.sms},
        ctx.stream.get());
    ctx.sync();

    const auto got = bf16_download(d_out);
    double max_err = 0.0;
    for (int s = 0; s < k_slots; ++s) {
        const auto& ts = h_trees[static_cast<std::size_t>(s)];
        for (int dt = 0; dt < k_nodes; ++dt) {
            std::vector<float> kv_k = hist_k[static_cast<std::size_t>(s)];
            std::vector<float> kv_v = hist_v[static_cast<std::size_t>(s)];
            int kv_len = k_lens[static_cast<std::size_t>(s)];
            for (int j = 0; j < k_nodes; ++j) {
                if (((ts.attn_mask[dt] >> j) & 1ULL) == 0ULL) continue;
                const std::size_t row = static_cast<std::size_t>(s * k_nodes + j);
                kv_k.insert(kv_k.end(), k_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                            k_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
                kv_v.insert(kv_v.end(), v_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                            v_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
                ++kv_len;
            }
            const std::size_t qrow = static_cast<std::size_t>(s * k_nodes + dt);
            const std::vector<float> q_row(
                q_f.begin() + static_cast<std::ptrdiff_t>(qrow * k_q_heads * k_d),
                q_f.begin() + static_cast<std::ptrdiff_t>((qrow + 1) * k_q_heads * k_d));
            const auto ref = gqa_attention_oracle(q_row, kv_k, kv_v, {}, k_q_heads, k_kv_heads, k_d,
                                                  kv_len, scale);
            for (int i = 0; i < k_q_heads * k_d; ++i) {
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[qrow * k_q_heads * k_d + i]) -
                                                      ref[static_cast<std::size_t>(i)]));
            }
        }
    }

    std::vector<kernels::SlotTreeCommit> h_commits(k_slots);
    std::vector<int32_t> h_acc(k_slots, 3);
    for (int s = 0; s < k_slots; ++s) {
        h_commits[static_cast<std::size_t>(s)].count = 3;
        h_commits[static_cast<std::size_t>(s)].path[0] = 0;
        h_commits[static_cast<std::size_t>(s)].path[1] = (s % 2 == 0) ? 1 : 3;
        h_commits[static_cast<std::size_t>(s)].path[2] = (s % 2 == 0) ? 4 : 5;
    }
    DeviceArray<kernels::SlotTreeCommit> d_commits(h_commits);
    DeviceArray<int32_t> d_acc(h_acc);
    std::vector<uint8_t> pre_aux;
    if (fmt == kv::Format::int8 || fmt == kv::Format::fp8) pre_aux = d_aux.download();

    if (sealed) {
        attn::GqaSealCommitSlots sc{
            .layers = 1, .slots_dev = d_slots.get(), .slot_accepted_dev = d_acc.get(),
            .slot_commits_dev = d_commits.get(), .bucket_slots = k_slots,
            .sink_slot_stride_bytes = sink_stride, .win_slot_stride_bytes = win_stride,
            .shape = shape};
        sc.seal_kv_stash[0] = d_stash.get();
        sc.k_sink_base[0] = d_ksink.get();
        sc.v_sink_base[0] = d_vsink.get();
        sc.k_win_base[0] = d_kwin.get();
        sc.v_win_base[0] = d_vwin.get();
        attn::gqa_seal_commit_slots(sc, ctx.stream.get());
    } else {
        attn::GqaCompactKvSlots cmp{
            .format = fmt, .layers = 1, .slots_dev = d_slots.get(),
            .slot_commits_dev = d_commits.get(), .bucket_slots = k_slots,
            .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages_per_slot,
            .k_page_stride_bytes = ks, .v_page_stride_bytes = vs, .aux_page_stride_bytes = as,
            .shape = shape};
        cmp.k_cache[0] = d_k.get();
        cmp.v_cache[0] = d_v.get();
        cmp.aux_cache[0] = d_aux.get();
        attn::gqa_compact_kv_slots(cmp, ctx.stream.get());
    }
    bool aux_compact_ok = true;
    if (fmt == kv::Format::int8 || fmt == kv::Format::fp8) {
        ctx.sync();
        const auto post_aux = d_aux.download();
        const std::size_t aux_tok_b =
            static_cast<std::size_t>(k_kv_heads) *
            (fmt == kv::Format::fp8 ? attn::gqa_fp8_aux_token_bytes()
                                    : static_cast<std::size_t>(attn::gqa_i8_aux_token_bytes(k_d)));
        for (int s = 0; s < k_slots; ++s) {
            const int base_pos = k_lens[static_cast<std::size_t>(s)];
            for (int j = 0; j < 3; ++j) {
                const int dst_pos = base_pos + j;
                const int src_pos = base_pos + h_commits[static_cast<std::size_t>(s)].path[j];
                const int dst_pg = bt[static_cast<std::size_t>(s * k_max_pages_per_slot + (dst_pos / 16))];
                const int src_pg = bt[static_cast<std::size_t>(s * k_max_pages_per_slot + (src_pos / 16))];
                const std::size_t dst_off =
                    static_cast<std::size_t>(dst_pg) * static_cast<std::size_t>(as) +
                    static_cast<std::size_t>(dst_pos & 15) * aux_tok_b;
                const std::size_t src_off =
                    static_cast<std::size_t>(src_pg) * static_cast<std::size_t>(as) +
                    static_cast<std::size_t>(src_pos & 15) * aux_tok_b;
                if (!std::equal(post_aux.begin() + static_cast<std::ptrdiff_t>(dst_off),
                                post_aux.begin() + static_cast<std::ptrdiff_t>(dst_off + aux_tok_b),
                                pre_aux.begin() + static_cast<std::ptrdiff_t>(src_off))) {
                    aux_compact_ok = false;
                }
            }
        }
    }

    std::vector<SlotInput> h_next_slots(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        h_next_slots[static_cast<std::size_t>(s)] = SlotInput{
            .slot_id = s, .seq_tokens = k_lens[static_cast<std::size_t>(s)] + 3,
            .draft_tokens = 0, .offset_rows = s};
    }
    DeviceArray<SlotInput> d_next_slots(h_next_slots);
    const std::vector<float> qn = randn_bf16(rng, static_cast<std::size_t>(k_slots) * k_q_heads * k_d, 0.4);
    const std::vector<float> kn = randn_bf16(rng, static_cast<std::size_t>(k_slots) * k_kv_heads * k_d, 0.4);
    const std::vector<float> vn = randn_bf16(rng, static_cast<std::size_t>(k_slots) * k_kv_heads * k_d, 0.4);
    DeviceArray<uint16_t> d_qn(to_bf16(qn)), d_kn(to_bf16(kn)), d_vn(to_bf16(vn));
    DeviceArray<uint16_t> d_outn(static_cast<std::size_t>(k_slots) * k_q_heads * k_d);
    attn::gqa_pack_kv_slots(
        {.format = fmt, .k = d_kn.get(), .v = d_vn.get(), .slots_dev = d_next_slots.get(),
         .bucket_slots = k_slots, .max_rows = k_slots, .block_tables = d_bt.get(),
         .max_pages_per_slot = k_max_pages_per_slot, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(),
         .v_sink_base = d_vsink.get(), .sink_slot_stride_bytes = sink_stride,
         .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(), .win_slot_stride_bytes = win_stride,
         .seal_kv_stash = nullptr, .shape = shape},
        ctx.stream.get());
    attn::gqa_decode_paged(
        {.q = d_qn.get(), .format = fmt, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(), .v_sink_base = d_vsink.get(),
         .sink_slot_stride_bytes = sink_stride, .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(),
         .win_slot_stride_bytes = win_stride, .seal_kv_stash = nullptr,
         .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages_per_slot,
         .slots_dev = d_next_slots.get(), .bucket_slots = k_slots, .max_rows = k_slots,
         .read_only_verify = false, .scale = scale, .scratch = d_ws.get(),
         .scratch_bytes = d_ws.bytes(), .out = d_outn.get(), .shape = shape, .sms = ctx.facts.sms},
        ctx.stream.get());
    ctx.sync();

    const auto gotn = bf16_download(d_outn);
    double compact_err = 0.0;
    for (int s = 0; s < k_slots; ++s) {
        std::vector<float> kv_k = hist_k[static_cast<std::size_t>(s)];
        std::vector<float> kv_v = hist_v[static_cast<std::size_t>(s)];
        for (int j = 0; j < 3; ++j) {
            const std::size_t row =
                static_cast<std::size_t>(s * k_nodes + h_commits[static_cast<std::size_t>(s)].path[j]);
            kv_k.insert(kv_k.end(), k_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                        k_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
            kv_v.insert(kv_v.end(), v_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                        v_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
        }
        const std::size_t s_sz = static_cast<std::size_t>(s);
        kv_k.insert(kv_k.end(), kn.begin() + static_cast<std::ptrdiff_t>(s_sz * k_kv_heads * k_d),
                    kn.begin() + static_cast<std::ptrdiff_t>((s_sz + 1) * k_kv_heads * k_d));
        kv_v.insert(kv_v.end(), vn.begin() + static_cast<std::ptrdiff_t>(s_sz * k_kv_heads * k_d),
                    vn.begin() + static_cast<std::ptrdiff_t>((s_sz + 1) * k_kv_heads * k_d));
        const std::vector<float> q_row(qn.begin() + static_cast<std::ptrdiff_t>(s_sz * k_q_heads * k_d),
                                       qn.begin() + static_cast<std::ptrdiff_t>((s_sz + 1) * k_q_heads * k_d));
        const auto ref = gqa_attention_oracle(q_row, kv_k, kv_v, {}, k_q_heads, k_kv_heads, k_d,
                                              k_lens[s_sz] + 4, scale);
        for (int i = 0; i < k_q_heads * k_d; ++i) {
            compact_err = std::max(compact_err,
                                   std::fabs(static_cast<double>(gotn[s_sz * k_q_heads * k_d + i]) -
                                             ref[static_cast<std::size_t>(i)]));
        }
    }

    const double tol = (fmt == kv::Format::bf16 || fmt == kv::Format::int8)
                           ? 1.5e-2
                           : (fmt == kv::Format::fp8 ? 3.5e-2 : 6.0e-2);
    const bool ok = (max_err < tol && compact_err < tol && aux_compact_ok);
    std::printf("%s gqa_paged_tree_mask_and_compact[%s] (tree_err=%.2e compact_err=%.2e aux_ok=%d)\n",
                ok ? "PASS" : "FAIL", kv::name_of(fmt).data(), max_err, compact_err,
                aux_compact_ok ? 1 : 0);
    return ok;
}

bool test_gqa_paged_fail_closed_unsupported(GpuContext& ctx) {
    constexpr attn::GqaShape shape{16, 2, 256};
    DeviceArray<uint16_t> d_buf(256 * 16);
    DeviceArray<uint8_t> d_cache(4096);
    DeviceArray<int32_t> d_bt(std::vector<int32_t>{0});
    DeviceArray<SlotInput> d_slot(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = 1}});
    DeviceArray<kernels::SlotTreeCommit> d_c(std::vector<kernels::SlotTreeCommit>{{.count = 1}});
    DeviceArray<uint8_t> d_ws(attn::gqa_decode_paged_scratch_bytes(1, shape));

    bool ok = true;
    const std::array<kv::Format, 2> unsupported = {
        static_cast<kv::Format>(kv::k_format_count), static_cast<kv::Format>(255)};
    for (kv::Format bad : unsupported) {
        auto expect_throw = [&](auto&& fn) {
            bool threw = false;
            try {
                fn();
            } catch (const std::exception&) {
                threw = true;
            }
            ok &= threw;
        };
        expect_throw([&] {
            attn::gqa_pack_kv_paged({.format = bad, .k = d_buf.get(), .v = d_buf.get(),
                                     .tokens = 1, .block_table = d_bt.get(), .max_pages = 1,
                                     .k_cache = d_cache.get(), .v_cache = d_cache.get(),
                                     .aux_cache = d_cache.get(), .shape = shape},
                                    ctx.stream.get());
        });
        expect_throw([&] {
            attn::gqa_pack_kv_slots({.format = bad, .k = d_buf.get(), .v = d_buf.get(),
                                     .slots_dev = d_slot.get(), .bucket_slots = 1, .max_rows = 1,
                                     .block_tables = d_bt.get(), .max_pages_per_slot = 1,
                                     .k_cache = d_cache.get(), .v_cache = d_cache.get(),
                                     .aux_cache = d_cache.get(), .shape = shape},
                                    ctx.stream.get());
        });
        expect_throw([&] {
            attn::gqa_decode_paged({.q = d_buf.get(), .format = bad, .k_cache = d_cache.get(),
                                    .v_cache = d_cache.get(), .aux_cache = d_cache.get(),
                                    .block_tables = d_bt.get(), .max_pages_per_slot = 1,
                                    .slots_dev = d_slot.get(), .bucket_slots = 1, .max_rows = 1,
                                    .scratch = d_ws.get(), .scratch_bytes = d_ws.bytes(),
                                    .out = d_buf.get(), .shape = shape},
                                   ctx.stream.get());
        });
        expect_throw([&] {
            attn::GqaCompactKvSlots cmp{.format = bad, .layers = 1, .slots_dev = d_slot.get(),
                                        .slot_commits_dev = d_c.get(), .bucket_slots = 1,
                                        .block_tables = d_bt.get(), .max_pages_per_slot = 1,
                                        .shape = shape};
            cmp.k_cache[0] = d_cache.get();
            cmp.v_cache[0] = d_cache.get();
            cmp.aux_cache[0] = d_cache.get();
            attn::gqa_compact_kv_slots(cmp, ctx.stream.get());
        });
    }
    std::printf("%s gqa_paged_fail_closed_unsupported (5 formats x 4 APIs)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_gqa_paged_seal_regime_sweep(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_max_tokens = 1005;
    constexpr int k_pages = 64;
    constexpr int k_sink_pages = kv::k_seal_sink_tokens / attn::k_kv_page_tokens;
    constexpr attn::GqaShape k_shape{16, 2, 256};
    const std::size_t k_bytes =
        static_cast<std::size_t>(k_shape.kv_heads) *
        static_cast<std::size_t>(attn::gqa_seal_k_block_bytes(fmt, k_shape.head_dim));
    const std::size_t v_bytes =
        static_cast<std::size_t>(k_shape.kv_heads) *
        static_cast<std::size_t>(attn::gqa_seal_v_block_bytes(fmt, k_shape.head_dim));
    const std::size_t aux_bytes =
        static_cast<std::size_t>(k_shape.kv_heads) *
        static_cast<std::size_t>(attn::gqa_seal_aux_block_bytes(k_shape.head_dim));
    const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(k_shape.kv_heads, k_shape.head_dim);
    const std::size_t win_bytes = attn::gqa_seal_win_bytes(k_shape.kv_heads, k_shape.head_dim);
    const std::size_t tok_elems = static_cast<std::size_t>(k_shape.kv_heads) * k_shape.head_dim;

    std::vector<int32_t> pages(k_pages);
    for (int p = 0; p < k_pages; ++p) pages[static_cast<std::size_t>(p)] = k_pages - 1 - p;
    DeviceArray<int32_t> block_table(pages);
    const std::vector<uint16_t> h_k = to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35));
    const std::vector<uint16_t> h_v = to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35));
    DeviceArray<uint16_t> d_k(h_k), d_v(h_v);
    DeviceArray<uint8_t> cache_k(k_pages * k_bytes), cache_v(k_pages * v_bytes);
    DeviceArray<uint8_t> cache_aux(k_pages * aux_bytes);
    DeviceArray<uint8_t> sink_k(sink_bytes), sink_v(sink_bytes), win_k(win_bytes), win_v(win_bytes);

    const auto poison_cache = [&] {
        cache_k.poison(0xff, ctx.stream.get());
        cache_v.poison(0xff, ctx.stream.get());
        cache_aux.poison(0xff, ctx.stream.get());
    };
    const auto pack_ref = [&](int tokens) {
        poison_cache();
        attn::gqa_pack_kv({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = tokens,
                           .k_cache = cache_k.get(), .v_cache = cache_v.get(),
                           .aux_cache = cache_aux.get(), .k_sink = sink_k.get(),
                           .v_sink = sink_v.get(), .k_win = win_k.get(), .v_win = win_v.get(),
                           .block_table = block_table.get(), .max_pages = k_pages,
                           .shape = k_shape},
                          ctx.stream.get());
        ctx.sync();
    };
    const auto sink_pages_untouched = [&]() -> bool {
        ctx.sync();
        const auto gk = cache_k.download();
        const auto gv = cache_v.download();
        const auto ga = cache_aux.download();
        auto all_ff = [](const std::vector<uint8_t>& buf, int phys, std::size_t bytes) {
            const auto off = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(phys) * bytes);
            return std::all_of(buf.begin() + off, buf.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                               [](uint8_t b) { return b == 0xffu; });
        };
        for (int p = 0; p < k_sink_pages; ++p) {
            const int phys = pages[static_cast<std::size_t>(p)];
            if (!all_ff(gk, phys, k_bytes) || !all_ff(gv, phys, v_bytes) ||
                !all_ff(ga, phys, aux_bytes)) {
                return false;
            }
        }
        return true;
    };
    const auto compare_pages = [&](const std::vector<uint8_t>& ref_k,
                                   const std::vector<uint8_t>& ref_v,
                                   const std::vector<uint8_t>& ref_aux, int first, int last) -> bool {
        ctx.sync();
        const auto got_k = cache_k.download();
        const auto got_v = cache_v.download();
        const auto got_aux = cache_aux.download();
        for (int p = first; p < last; ++p) {
            const auto phys = static_cast<std::size_t>(pages[static_cast<std::size_t>(p)]);
            auto eq = [phys](const auto& a, const auto& b, std::size_t bytes) {
                const auto off = static_cast<std::ptrdiff_t>(phys * bytes);
                return std::equal(a.begin() + off,
                                  a.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                                  b.begin() + off);
            };
            if (!eq(ref_k, got_k, k_bytes) || !eq(ref_v, got_v, v_bytes) ||
                !eq(ref_aux, got_aux, aux_bytes)) {
                return false;
            }
        }
        return true;
    };

    bool ok = true;
    const std::array<std::vector<int>, 4> regimes{{
        {77},
        {293},
        {100, 213, 196},
        {93, 250, 300, 362},
    }};
    for (const auto& chunks : regimes) {
        int total = 0;
        for (int c : chunks) total += c;
        pack_ref(total);
        const auto ref_k = cache_k.download();
        const auto ref_v = cache_v.download();
        const auto ref_aux = cache_aux.download();

        poison_cache();
        int pos = 0;
        for (int c : chunks) {
            attn::gqa_pack_kv_paged({.format = fmt, .k = d_k.get() + pos * tok_elems,
                                     .v = d_v.get() + pos * tok_elems, .tokens = c, .pos0 = pos,
                                     .block_table = block_table.get(), .max_pages = k_pages,
                                     .k_cache = cache_k.get(), .v_cache = cache_v.get(),
                                     .aux_cache = cache_aux.get(), .k_sink = sink_k.get(),
                                     .v_sink = sink_v.get(), .k_win = win_k.get(),
                                     .v_win = win_v.get(), .shape = k_shape},
                                    ctx.stream.get());
            pos += c;
        }
        const int last = std::max(k_sink_pages, kv::seal_boundary(total) / attn::k_kv_page_tokens);
        ok &= sink_pages_untouched();
        ok &= compare_pages(ref_k, ref_v, ref_aux, k_sink_pages, last);
    }

    pack_ref(k_max_tokens);
    const auto full_ref_k = cache_k.download();
    const auto full_ref_v = cache_v.download();
    const auto full_ref_aux = cache_aux.download();

    auto run_step = [&](int seq_pos, int acc) {
        DeviceArray<SlotInput> slots(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = seq_pos}});
        DeviceArray<int32_t> accepted(std::vector<int32_t>{acc});
        attn::GqaSealStepSlots step{};
        step.format = fmt;
        step.layers = 1;
        step.slots_dev = slots.get();
        step.slot_accepted_dev = accepted.get();
        step.bucket_slots = 1;
        step.block_tables = block_table.get();
        step.max_pages_per_slot = k_pages;
        step.k_cache[0] = cache_k.get();
        step.v_cache[0] = cache_v.get();
        step.aux_cache[0] = cache_aux.get();
        step.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
        step.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
        step.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
        step.k_win_base[0] = win_k.get();
        step.v_win_base[0] = win_v.get();
        step.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
        step.shape = k_shape;
        attn::gqa_seal_step_slots(step, ctx.stream.get());
    };

    poison_cache();
    run_step(15, 16);
    ok &= sink_pages_untouched();

    constexpr int k_step_tokens = 32;
    constexpr int k_step_pos = k_max_tokens - k_step_tokens;
    pack_ref(k_step_pos);
    poison_cache();
    run_step(k_step_pos, k_step_tokens);
    const int step_first = kv::seal_boundary(k_step_pos) / attn::k_kv_page_tokens;
    const int step_last = kv::seal_boundary(k_max_tokens) / attn::k_kv_page_tokens;
    ok &= sink_pages_untouched();
    ok &= (step_last - step_first == 2) &&
          compare_pages(full_ref_k, full_ref_v, full_ref_aux, step_first, step_last);

    constexpr int k_chunk1 = 512;
    constexpr int k_chunk2 = k_max_tokens - k_chunk1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_shape.head_dim));
    const std::size_t q_elems =
        static_cast<std::size_t>(k_chunk2) * k_shape.q_heads * k_shape.head_dim;
    DeviceArray<uint16_t> d_q(to_bf16(randn_bf16(rng, q_elems, 0.35)));
    DeviceArray<uint16_t> d_out_ref(q_elems), d_out_pg(q_elems);
    const std::size_t psc = attn::gqa_prefill_scratch_bytes(fmt, k_max_tokens, k_shape);
    DeviceArray<uint8_t> d_psc(std::max<std::size_t>(psc, 256u));

    pack_ref(k_max_tokens);
    attn::GqaPrefill gp{};
    gp.q = d_q.get();
    gp.format = fmt;
    gp.k_cache = cache_k.get();
    gp.v_cache = cache_v.get();
    gp.aux_cache = cache_aux.get();
    gp.k_sink = sink_k.get();
    gp.v_sink = sink_v.get();
    gp.k_win = win_k.get();
    gp.v_win = win_v.get();
    gp.tokens = k_chunk2;
    gp.pos0 = k_chunk1;
    gp.kv_len = k_max_tokens;
    gp.scale = scale;
    gp.out = d_out_ref.get();
    gp.shape = k_shape;
    gp.scratch = d_psc.get();
    gp.scratch_bytes = psc;
    gp.block_table = block_table.get();
    gp.max_pages = k_pages;
    gp.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
    gp.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
    gp.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
    attn::gqa_prefill(gp, ctx.stream.get());
    ctx.sync();
    const auto ref_pre = bf16_download(d_out_ref);

    poison_cache();
    for (const auto [p0, len] :
         std::array<std::pair<int, int>, 2>{{{0, k_chunk1}, {k_chunk1, k_chunk2}}}) {
        attn::gqa_pack_kv_paged({.format = fmt, .k = d_k.get() + p0 * tok_elems,
                                 .v = d_v.get() + p0 * tok_elems, .tokens = len, .pos0 = p0,
                                 .block_table = block_table.get(), .max_pages = k_pages,
                                 .k_cache = cache_k.get(), .v_cache = cache_v.get(),
                                 .aux_cache = cache_aux.get(), .k_sink = sink_k.get(),
                                 .v_sink = sink_v.get(), .k_win = win_k.get(),
                                 .v_win = win_v.get(), .shape = k_shape},
                                ctx.stream.get());
    }
    gp.out = d_out_pg.get();
    attn::gqa_prefill(gp, ctx.stream.get());
    ctx.sync();
    const auto pg_pre = bf16_download(d_out_pg);
    bool pre_ok = (ref_pre.size() == pg_pre.size());
    for (std::size_t i = 0; pre_ok && i < pg_pre.size(); ++i) {
        if (!std::isfinite(pg_pre[i]) || pg_pre[i] != ref_pre[i]) pre_ok = false;
    }
    ok &= pre_ok;
    std::printf("%s gqa_paged_seal_regime_sweep[%s]\n", ok ? "PASS" : "FAIL",
                kv::name_of(fmt).data());
    return ok;
}

bool test_inkling2_paged_seal_regime_sweep(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_max_tokens = 1005;
    constexpr int k_pages = 64;
    constexpr int k_sink_pages = kv::k_seal_sink_tokens / attn::k_kv_page_tokens;
    const ModelConfig cfg = ModelConfig::inkling2_mini();
    const attn::Shape shape{cfg.q_heads, cfg.kv_heads, cfg.head_dim};
    const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
    const std::size_t k_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.k_block_bytes;
    const std::size_t v_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.v_block_bytes;
    const std::size_t aux_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.aux_block_bytes;
    const std::size_t sink_bytes = kv::seal_sink_visit_bytes(cfg);
    const std::size_t win_bytes = kv::seal_win_visit_bytes(cfg);
    const std::size_t tok_elems = static_cast<std::size_t>(cfg.kv_heads) * cfg.head_dim;

    std::vector<int32_t> pages(k_pages);
    for (int p = 0; p < k_pages; ++p) pages[static_cast<std::size_t>(p)] = k_pages - 1 - p;
    DeviceArray<int32_t> block_table(pages);
    DeviceArray<uint16_t> d_k(to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35)));
    DeviceArray<uint16_t> d_v(to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35)));
    DeviceArray<uint8_t> ref_ck(k_pages * k_bytes), ref_cv(k_pages * v_bytes),
        ref_ca(k_pages * aux_bytes);
    DeviceArray<uint8_t> pg_ck(k_pages * k_bytes), pg_cv(k_pages * v_bytes),
        pg_ca(k_pages * aux_bytes);
    DeviceArray<uint8_t> sink_k(sink_bytes), sink_v(sink_bytes), win_k(win_bytes), win_v(win_bytes);

    const auto poison_pg = [&] {
        pg_ck.poison(0xff, ctx.stream.get());
        pg_cv.poison(0xff, ctx.stream.get());
        pg_ca.poison(0xff, ctx.stream.get());
    };
    const auto pack_ref = [&](int tokens) {
        ref_ck.poison(0xff, ctx.stream.get());
        ref_cv.poison(0xff, ctx.stream.get());
        ref_ca.poison(0xff, ctx.stream.get());
        attn::pack_kv({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = tokens, .pos0 = 0,
                       .k_cache = ref_ck.get(), .v_cache = ref_cv.get(), .aux_cache = ref_ca.get(),
                       .k_sink = sink_k.get(), .v_sink = sink_v.get(), .k_win = win_k.get(),
                       .v_win = win_v.get(), .shape = shape},
                      ctx.stream.get());
        ctx.sync();
    };
    const auto sink_pages_untouched = [&]() -> bool {
        ctx.sync();
        const auto gk = pg_ck.download();
        const auto gv = pg_cv.download();
        const auto ga = pg_ca.download();
        auto all_ff = [](const std::vector<uint8_t>& buf, int phys, std::size_t bytes) {
            const auto off = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(phys) * bytes);
            return std::all_of(buf.begin() + off, buf.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                               [](uint8_t b) { return b == 0xffu; });
        };
        for (int p = 0; p < k_sink_pages; ++p) {
            const int phys = pages[static_cast<std::size_t>(p)];
            if (!all_ff(gk, phys, k_bytes) || !all_ff(gv, phys, v_bytes) ||
                !all_ff(ga, phys, aux_bytes)) {
                return false;
            }
        }
        return true;
    };
    const auto compare_pages = [&](const std::vector<uint8_t>& rk, const std::vector<uint8_t>& rv,
                                   const std::vector<uint8_t>& ra, int first, int last) -> bool {
        ctx.sync();
        const auto gk = pg_ck.download();
        const auto gv = pg_cv.download();
        const auto ga = pg_ca.download();
        for (int p = first; p < last; ++p) {
            const auto phys = static_cast<std::size_t>(pages[static_cast<std::size_t>(p)]);
            auto eq = [p, phys](const auto& ref, const auto& got, std::size_t bytes) {
                const auto roff = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p) * bytes);
                const auto goff = static_cast<std::ptrdiff_t>(phys * bytes);
                return std::equal(ref.begin() + roff,
                                  ref.begin() + roff + static_cast<std::ptrdiff_t>(bytes),
                                  got.begin() + goff);
            };
            if (!eq(rk, gk, k_bytes) || !eq(rv, gv, v_bytes) || !eq(ra, ga, aux_bytes)) {
                return false;
            }
        }
        return true;
    };

    bool ok = true;
    const std::array<std::vector<int>, 4> regimes{{
        {77},
        {293},
        {100, 213, 196},
        {93, 250, 300, 362},
    }};
    for (const auto& chunks : regimes) {
        int total = 0;
        for (int c : chunks) total += c;
        pack_ref(total);
        const auto rk = ref_ck.download();
        const auto rv = ref_cv.download();
        const auto ra = ref_ca.download();

        poison_pg();
        int pos = 0;
        for (int c : chunks) {
            attn::pack_kv_paged({.format = fmt, .k = d_k.get() + pos * tok_elems,
                                 .v = d_v.get() + pos * tok_elems, .tokens = c, .pos0 = pos,
                                 .block_table = block_table.get(), .max_pages = k_pages,
                                 .k_cache = pg_ck.get(), .v_cache = pg_cv.get(),
                                 .aux_cache = pg_ca.get(), .k_page_stride_bytes = static_cast<int64_t>(k_bytes),
                                 .v_page_stride_bytes = static_cast<int64_t>(v_bytes),
                                 .aux_page_stride_bytes = static_cast<int64_t>(aux_bytes),
                                 .k_sink = sink_k.get(), .v_sink = sink_v.get(),
                                 .k_win = win_k.get(), .v_win = win_v.get(), .shape = shape},
                                ctx.stream.get());
            pos += c;
        }
        const int last = std::max(k_sink_pages, kv::seal_boundary(total) / attn::k_kv_page_tokens);
        ok &= sink_pages_untouched();
        ok &= compare_pages(rk, rv, ra, k_sink_pages, last);
    }

    pack_ref(k_max_tokens);
    const auto full_rk = ref_ck.download();
    const auto full_rv = ref_cv.download();
    const auto full_ra = ref_ca.download();

    auto run_step = [&](int seq_pos, int acc) {
        DeviceArray<SlotInput> slots(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = seq_pos}});
        DeviceArray<int32_t> accepted(std::vector<int32_t>{acc});
        attn::SealStepSlots step{};
        step.format = fmt;
        step.full_visits = 1;
        step.slots_dev = slots.get();
        step.slot_accepted_dev = accepted.get();
        step.bucket_slots = 1;
        step.block_tables = block_table.get();
        step.max_pages_per_slot = k_pages;
        step.k_cache[0] = pg_ck.get();
        step.v_cache[0] = pg_cv.get();
        step.aux_cache[0] = pg_ca.get();
        step.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
        step.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
        step.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
        step.k_win_base[0] = win_k.get();
        step.v_win_base[0] = win_v.get();
        step.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
        step.shape = shape;
        attn::seal_step_slots(step, ctx.stream.get());
    };

    poison_pg();
    run_step(15, 16);
    ok &= sink_pages_untouched();

    constexpr int k_step_tokens = 32;
    constexpr int k_step_pos = k_max_tokens - k_step_tokens;
    pack_ref(k_step_pos);
    poison_pg();
    run_step(k_step_pos, k_step_tokens);
    const int step_first = kv::seal_boundary(k_step_pos) / attn::k_kv_page_tokens;
    const int step_last = kv::seal_boundary(k_max_tokens) / attn::k_kv_page_tokens;
    ok &= sink_pages_untouched();
    ok &= (step_last - step_first == 2) &&
          compare_pages(full_rk, full_rv, full_ra, step_first, step_last);
    std::printf("%s inkling2_paged_seal_regime_sweep[%s]\n", ok ? "PASS" : "FAIL",
                kv::name_of(fmt).data());
    return ok;
}

bool test_gqa_paged_fp8_outliers(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_ctx = 128;
    constexpr int k_max_pages = 10;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const std::size_t k_pb = attn::gqa_k_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_d);
    const std::size_t v_pb = attn::gqa_v_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_d);
    const std::size_t a_pb = attn::gqa_aux_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_d);

    auto h_k = randn_bf16(rng, static_cast<std::size_t>(k_ctx * k_kv_heads * k_d), 0.35);
    auto h_v = randn_bf16(rng, static_cast<std::size_t>(k_ctx * k_kv_heads * k_d), 0.35);
    for (int t = 0; t < k_ctx; ++t) {
        for (int h = 0; h < k_kv_heads; ++h) {
            const std::size_t base = static_cast<std::size_t>(t * k_kv_heads + h) * k_d;
            if ((t & 3) == 0) h_k[base + ((t * 11 + h * 17) % k_d)] = (t & 4) ? -1100.0f : 1100.0f;
            if ((t & 3) == 1) h_v[base + ((t * 13 + h * 19) % k_d)] = (t & 4) ? 1100.0f : -1100.0f;
        }
    }
    const auto h_q = randn_bf16(rng, static_cast<std::size_t>(k_q_heads * k_d), 0.25);
    std::vector<int32_t> h_bt(k_max_pages, -1);
    for (int p = 0; p < k_max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;

    DeviceArray<int32_t> d_bt(h_bt);
    DeviceArray<uint16_t> d_k(to_bf16(h_k)), d_v(to_bf16(h_v)), d_q(to_bf16(h_q));
    DeviceArray<uint8_t> d_kc(k_max_pages * k_pb), d_vc(k_max_pages * v_pb), d_ac(k_max_pages * a_pb);
    d_kc.zero(ctx.stream.get()); d_vc.zero(ctx.stream.get()); d_ac.zero(ctx.stream.get());

    attn::GqaPackKvPaged pk{};
    pk.format = kv::Format::fp8;
    pk.k = d_k.get();
    pk.v = d_v.get();
    pk.tokens = k_ctx;
    pk.pos0 = 0;
    pk.block_table = d_bt.get();
    pk.max_pages = k_max_pages;
    pk.k_cache = d_kc.get();
    pk.v_cache = d_vc.get();
    pk.aux_cache = d_ac.get();
    pk.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    pk.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    pk.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    pk.shape = shape;
    attn::gqa_pack_kv_paged(pk, ctx.stream.get());

    DeviceArray<SlotInput> d_slots(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = k_ctx - 1, .draft_tokens = 0, .offset_rows = 0}});
    const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(1, shape);
    DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_bytes, 256u));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_q_heads * k_d));
    attn::GqaDecodePaged dec{};
    dec.q = d_q.get();
    dec.format = kv::Format::fp8;
    dec.k_cache = d_kc.get();
    dec.v_cache = d_vc.get();
    dec.aux_cache = d_ac.get();
    dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    dec.block_tables = d_bt.get();
    dec.max_pages_per_slot = k_max_pages;
    dec.slots_dev = d_slots.get();
    dec.bucket_slots = 1;
    dec.max_rows = 1;
    dec.scale = scale;
    dec.scratch = d_sc.get();
    dec.scratch_bytes = sc_bytes;
    dec.out = d_out.get();
    dec.shape = shape;
    dec.sms = ctx.facts.sms;
    attn::gqa_decode_paged(dec, ctx.stream.get());
    ctx.sync();

    const auto got = bf16_download(d_out);
    const auto ref = gqa_attention_oracle(h_q, h_k, h_v, {}, k_q_heads, k_kv_heads, k_d, k_ctx, scale);
    double num = 0.0, den = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], r = ref[i], d = g - r;
        num += d * d; den += r * r; dot += g * r; ng += g * g; nr += r * r;
    }
    const double rel = std::sqrt(num / std::max(den, 1e-18));
    const double cos = dot / std::max(std::sqrt(ng * nr), 1e-18);
    const bool ok = (cos > 0.999) && (rel < 0.03);
    std::printf("%s gqa_paged_fp8_outliers(+-1100): rel=%.5f cos=%.6f\n", ok ? "PASS" : "FAIL", rel, cos);
    return ok;
}

bool test_gqa_paged_tree_64_and_compact(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    auto make_tree = [](int n) {
        kernels::TreeSpec ts{};
        ts.num_nodes = n;
        for (int i = 0; i < kernels::k_max_tree_nodes; ++i) ts.parent[i] = -1;
        ts.depth[0] = 0;
        ts.attn_mask[0] = 1ULL;
        auto link = [&](int c, int p) {
            ts.parent[c] = static_cast<int8_t>(p);
            ts.depth[c] = static_cast<int8_t>(ts.depth[p] + 1);
            ts.attn_mask[c] = ts.attn_mask[p] | (uint64_t{1} << c);
            ts.child_mask[p] |= (uint64_t{1} << c);
            if (ts.depth[c] > ts.max_depth) ts.max_depth = ts.depth[c];
        };
        if (n == 64) {
            for (int i = 1; i <= 30; ++i) link(i, (i % 6 == 1) ? 0 : (i - 1));
            link(31, 0);
            link(32, 31);
            for (int i = 33; i <= 46; ++i) link(i, (i % 5 == 0) ? 31 : (i - 1));
            link(47, 32);
            for (int i = 48; i <= 62; ++i) link(i, (i % 4 == 0) ? 32 : (i - 1));
            link(63, 47);
        } else {
            for (int i = 1; i < n; ++i) link(i, (i % 4 == 1) ? 0 : (i - 1));
        }
        return ts;
    };

    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const std::size_t kv_tok = static_cast<std::size_t>(k_kv_heads) * k_d;
    const std::size_t q_tok = static_cast<std::size_t>(k_q_heads) * k_d;

    for (kv::Format fmt :
         {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4}) {
        const std::vector<std::pair<int, int>> cfgs =
            (fmt == kv::Format::bf16)
                ? std::vector<std::pair<int, int>>{{1, 64}, {2, 64}, {4, 32}, {8, 16}, {16, 8}}
                : std::vector<std::pair<int, int>>{{2, 64}};
        const std::size_t k_pb = attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_d);
        const std::size_t v_pb = attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_d);
        const std::size_t a_pb = attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_d);
        const std::size_t sink_b = attn::gqa_seal_sink_bytes(k_kv_heads, k_d);
        const std::size_t win_b = attn::gqa_seal_win_bytes(k_kv_heads, k_d);

        for (const auto [C, N] : cfgs) {
            const int max_rows = C * N;
            const int pos0 = kv::is_sealed(fmt) ? 280 : 37;
            const int max_pages = (pos0 + N + 15) / 16 + 2;
            const int total_pages = C * max_pages;
            std::vector<int32_t> h_bt(static_cast<std::size_t>(total_pages));
            for (int p = 0; p < total_pages; ++p) h_bt[static_cast<std::size_t>(p)] = total_pages - 1 - p;

            DeviceArray<uint8_t> d_kc(std::max<std::size_t>(16u, total_pages * k_pb));
            DeviceArray<uint8_t> d_vc(std::max<std::size_t>(16u, total_pages * v_pb));
            DeviceArray<uint8_t> d_ac(std::max<std::size_t>(16u, total_pages * a_pb));
            DeviceArray<uint8_t> d_ks(std::max<std::size_t>(16u, C * sink_b));
            DeviceArray<uint8_t> d_vs(std::max<std::size_t>(16u, C * sink_b));
            DeviceArray<uint8_t> d_kw(std::max<std::size_t>(16u, C * win_b));
            DeviceArray<uint8_t> d_vw(std::max<std::size_t>(16u, C * win_b));
            d_kc.zero(ctx.stream.get()); d_vc.zero(ctx.stream.get()); d_ac.zero(ctx.stream.get());
            d_ks.zero(ctx.stream.get()); d_vs.zero(ctx.stream.get());
            d_kw.zero(ctx.stream.get()); d_vw.zero(ctx.stream.get());

            const auto ts = make_tree(N);
            std::vector<SlotInput> h_slots(static_cast<std::size_t>(C));
            std::vector<kernels::TreeSpec> h_trees(static_cast<std::size_t>(C), ts);
            std::vector<uint16_t> h_q(static_cast<std::size_t>(max_rows) * q_tok);
            std::vector<uint16_t> h_stash(static_cast<std::size_t>(max_rows) * 2 * kv_tok);
            std::vector<std::vector<uint16_t>> slot_k(static_cast<std::size_t>(C));
            std::vector<std::vector<uint16_t>> slot_v(static_cast<std::size_t>(C));

            DeviceArray<int32_t> d_bt(h_bt);
            for (int b = 0; b < C; ++b) {
                const auto kf = randn_bf16(rng, static_cast<std::size_t>(pos0 + N) * kv_tok, 0.35);
                const auto vf = randn_bf16(rng, static_cast<std::size_t>(pos0 + N) * kv_tok, 0.35);
                const auto qf = randn_bf16(rng, static_cast<std::size_t>(N) * q_tok, 0.35);
                slot_k[static_cast<std::size_t>(b)] = to_bf16(kf);
                slot_v[static_cast<std::size_t>(b)] = to_bf16(vf);
                const auto qb = to_bf16(qf);
                std::copy(qb.begin(), qb.end(), h_q.begin() + static_cast<std::ptrdiff_t>(b * N * q_tok));
                for (int r = 0; r < N; ++r) {
                    const std::size_t sr = static_cast<std::size_t>(b * N + r);
                    std::copy_n(slot_k[static_cast<std::size_t>(b)].data() + static_cast<std::size_t>(pos0 + r) * kv_tok,
                                kv_tok, h_stash.data() + (sr * 2 + 0) * kv_tok);
                    std::copy_n(slot_v[static_cast<std::size_t>(b)].data() + static_cast<std::size_t>(pos0 + r) * kv_tok,
                                kv_tok, h_stash.data() + (sr * 2 + 1) * kv_tok);
                }
                DeviceArray<uint16_t> dks(slot_k[static_cast<std::size_t>(b)]);
                DeviceArray<uint16_t> dvs(slot_v[static_cast<std::size_t>(b)]);
                const int pack_toks = kv::is_sealed(fmt) ? pos0 : (pos0 + N);
                attn::gqa_pack_kv_paged(
                    {.format = fmt,
                     .k = dks.get(),
                     .v = dvs.get(),
                     .tokens = pack_toks,
                     .pos0 = 0,
                     .block_table = d_bt.get() + b * max_pages,
                     .max_pages = max_pages,
                     .k_cache = d_kc.get(),
                     .v_cache = d_vc.get(),
                     .aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                     .v_page_stride_bytes = static_cast<int64_t>(v_pb),
                     .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
                     .k_sink = kv::is_sealed(fmt) ? (d_ks.get() + b * sink_b) : nullptr,
                     .v_sink = kv::is_sealed(fmt) ? (d_vs.get() + b * sink_b) : nullptr,
                     .k_win = kv::is_sealed(fmt) ? (d_kw.get() + b * win_b) : nullptr,
                     .v_win = kv::is_sealed(fmt) ? (d_vw.get() + b * win_b) : nullptr,
                     .shape = shape},
                    ctx.stream.get());
                h_slots[static_cast<std::size_t>(b)] = SlotInput{
                    .slot_id = b, .token_id = 1, .seq_tokens = pos0, .draft_tokens = N - 1,
                    .offset_rows = b * N};
            }

            DeviceArray<SlotInput> d_slots(h_slots);
            DeviceArray<kernels::TreeSpec> d_trees(h_trees);
            DeviceArray<uint16_t> d_q(h_q), d_stash(h_stash);
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(max_rows) * q_tok);
            const std::size_t sc_b = attn::gqa_decode_paged_scratch_bytes(max_rows, shape);
            DeviceArray<uint8_t> d_sc(sc_b);
            d_sc.poison(0xFF, ctx.stream.get());

            attn::GqaDecodePaged dec{};
            dec.q = d_q.get();
            dec.format = fmt;
            dec.k_cache = d_kc.get();
            dec.v_cache = d_vc.get();
            dec.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get();
            dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            dec.k_sink_base = kv::is_sealed(fmt) ? d_ks.get() : nullptr;
            dec.v_sink_base = kv::is_sealed(fmt) ? d_vs.get() : nullptr;
            dec.k_win_base = kv::is_sealed(fmt) ? d_kw.get() : nullptr;
            dec.v_win_base = kv::is_sealed(fmt) ? d_vw.get() : nullptr;
            dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
            dec.win_slot_stride_bytes = static_cast<int64_t>(win_b);
            dec.seal_kv_stash = kv::is_sealed(fmt) ? d_stash.get() : nullptr;
            dec.block_tables = d_bt.get();
            dec.max_pages_per_slot = max_pages;
            dec.slots_dev = d_slots.get();
            dec.bucket_slots = C;
            dec.max_rows = max_rows;
            dec.scale = scale;
            dec.slot_trees = d_trees.get();
            dec.read_only_verify = true;
            dec.scratch = d_sc.get();
            dec.scratch_bytes = sc_b;
            dec.out = d_out.get();
            dec.shape = shape;
            dec.sms = ctx.facts.sms;
            attn::gqa_decode_paged(dec, ctx.stream.get());

            DeviceArray<uint16_t> d_out_s1(static_cast<std::size_t>(max_rows) * q_tok);
            attn::GqaDecodePaged dec_s1 = dec;
            dec_s1.scratch = nullptr;
            dec_s1.scratch_bytes = 0;
            dec_s1.out = d_out_s1.get();
            attn::gqa_decode_paged(dec_s1, ctx.stream.get());
            ctx.sync();

            const auto got_sp = bf16_download(d_out);
            const auto got_s1 = d_out_s1.download();
            for (float v : got_sp) ok &= std::isfinite(v);

            const int b = C - 1;
            const int mi = N - 1;
            std::vector<int> anc;
            for (int j = 0; j < N; ++j) {
                if (((ts.attn_mask[mi] >> j) & 1ULL) != 0ULL) anc.push_back(j);
            }
            const int m1_ctx = pos0 + static_cast<int>(anc.size());
            std::vector<uint16_t> k1(static_cast<std::size_t>(m1_ctx) * kv_tok);
            std::vector<uint16_t> v1(static_cast<std::size_t>(m1_ctx) * kv_tok);
            std::copy_n(slot_k[static_cast<std::size_t>(b)].data(), static_cast<std::size_t>(pos0) * kv_tok, k1.data());
            std::copy_n(slot_v[static_cast<std::size_t>(b)].data(), static_cast<std::size_t>(pos0) * kv_tok, v1.data());
            std::vector<uint16_t> st1(anc.size() * 2 * kv_tok);
            for (std::size_t d = 0; d < anc.size(); ++d) {
                std::copy_n(slot_k[static_cast<std::size_t>(b)].data() + static_cast<std::size_t>(pos0 + anc[d]) * kv_tok,
                            kv_tok, k1.data() + static_cast<std::size_t>(pos0 + d) * kv_tok);
                std::copy_n(slot_v[static_cast<std::size_t>(b)].data() + static_cast<std::size_t>(pos0 + anc[d]) * kv_tok,
                            kv_tok, v1.data() + static_cast<std::size_t>(pos0 + d) * kv_tok);
                std::copy_n(k1.data() + static_cast<std::size_t>(pos0 + d) * kv_tok, kv_tok,
                            st1.data() + (d * 2 + 0) * kv_tok);
                std::copy_n(v1.data() + static_cast<std::size_t>(pos0 + d) * kv_tok, kv_tok,
                            st1.data() + (d * 2 + 1) * kv_tok);
            }
            DeviceArray<uint8_t> ck1(std::max<std::size_t>(16u, max_pages * k_pb));
            DeviceArray<uint8_t> cv1(std::max<std::size_t>(16u, max_pages * v_pb));
            DeviceArray<uint8_t> ca1(std::max<std::size_t>(16u, max_pages * a_pb));
            DeviceArray<uint8_t> sk1(std::max<std::size_t>(16u, sink_b));
            DeviceArray<uint8_t> sv1(std::max<std::size_t>(16u, sink_b));
            DeviceArray<uint8_t> wk1(std::max<std::size_t>(16u, win_b));
            DeviceArray<uint8_t> wv1(std::max<std::size_t>(16u, win_b));
            std::vector<int32_t> bt1(static_cast<std::size_t>(max_pages));
            for (int p = 0; p < max_pages; ++p) bt1[static_cast<std::size_t>(p)] = p;
            DeviceArray<int32_t> dbt1(bt1);
            DeviceArray<uint16_t> dk1(k1), dv1(v1), dst1(st1);
            attn::gqa_pack_kv_paged(
                {.format = fmt,
                 .k = dk1.get(),
                 .v = dv1.get(),
                 .tokens = kv::is_sealed(fmt) ? pos0 : m1_ctx,
                 .pos0 = 0,
                 .block_table = dbt1.get(),
                 .max_pages = max_pages,
                 .k_cache = ck1.get(),
                 .v_cache = cv1.get(),
                 .aux_cache = (fmt == kv::Format::bf16) ? nullptr : ca1.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                 .v_page_stride_bytes = static_cast<int64_t>(v_pb),
                 .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
                 .k_sink = kv::is_sealed(fmt) ? sk1.get() : nullptr,
                 .v_sink = kv::is_sealed(fmt) ? sv1.get() : nullptr,
                 .k_win = kv::is_sealed(fmt) ? wk1.get() : nullptr,
                 .v_win = kv::is_sealed(fmt) ? wv1.get() : nullptr,
                 .shape = shape},
                ctx.stream.get());
            const int row_idx = b * N + mi;
            std::vector<uint16_t> q1_all(anc.size() * q_tok, 0u);
            std::copy_n(h_q.data() + static_cast<std::size_t>(row_idx) * q_tok, q_tok,
                        q1_all.data() + (anc.size() - 1) * q_tok);
            const std::size_t do1_rows = kv::is_sealed(fmt) ? anc.size() : std::size_t{1};
            DeviceArray<uint16_t> dq1(q1_all), do1(do1_rows * q_tok);
            DeviceArray<SlotInput> ds1(std::vector<SlotInput>{
                {.slot_id = 0,
                 .token_id = 1,
                 .seq_tokens = kv::is_sealed(fmt) ? pos0 : (m1_ctx - 1),
                 .draft_tokens = kv::is_sealed(fmt) ? static_cast<int32_t>(anc.size() - 1) : 0,
                 .offset_rows = 0}});
            DeviceArray<kernels::TreeSpec> d_lin_ts(
                std::vector<kernels::TreeSpec>{kernels::make_linear_tree_spec(static_cast<int>(anc.size()))});
            attn::GqaDecodePaged d1{};
            d1.q = kv::is_sealed(fmt) ? dq1.get() : (dq1.get() + (anc.size() - 1) * q_tok);
            d1.format = fmt;
            d1.k_cache = ck1.get();
            d1.v_cache = cv1.get();
            d1.aux_cache = (fmt == kv::Format::bf16) ? nullptr : ca1.get();
            d1.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            d1.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            d1.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            d1.k_sink_base = kv::is_sealed(fmt) ? sk1.get() : nullptr;
            d1.v_sink_base = kv::is_sealed(fmt) ? sv1.get() : nullptr;
            d1.k_win_base = kv::is_sealed(fmt) ? wk1.get() : nullptr;
            d1.v_win_base = kv::is_sealed(fmt) ? wv1.get() : nullptr;
            d1.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
            d1.win_slot_stride_bytes = static_cast<int64_t>(win_b);
            d1.seal_kv_stash = kv::is_sealed(fmt) ? dst1.get() : nullptr;
            d1.block_tables = dbt1.get();
            d1.max_pages_per_slot = max_pages;
            d1.slots_dev = ds1.get();
            d1.bucket_slots = 1;
            d1.max_rows = kv::is_sealed(fmt) ? static_cast<int>(anc.size()) : 1;
            d1.scale = scale;
            d1.slot_trees = kv::is_sealed(fmt) ? d_lin_ts.get() : nullptr;
            d1.read_only_verify = kv::is_sealed(fmt);
            d1.out = do1.get();
            d1.shape = shape;
            d1.sms = ctx.facts.sms;
            attn::gqa_decode_paged(d1, ctx.stream.get());
            ctx.sync();
            const auto r1 = do1.download();
            const std::size_t r1_off = kv::is_sealed(fmt) ? ((anc.size() - 1) * q_tok) : 0u;
            const bool m1_eq =
                (std::memcmp(got_s1.data() + static_cast<std::size_t>(row_idx) * q_tok,
                             r1.data() + r1_off, q_tok * sizeof(uint16_t)) == 0);
            if (!m1_eq) {
                std::printf("  FAIL paged tree memcmp fmt=%s C=%d N=%d\n", kv::name_of(fmt).data(), C, N);
            }
            ok &= m1_eq;

            if (C == 2 && N == 64 && !kv::is_sealed(fmt)) {
                std::vector<kernels::SlotTreeCommit> h_com(2);
                h_com[0].count = 33;
                h_com[0].path[0] = 0;
                for (int i = 1; i < 33; ++i) h_com[0].path[i] = static_cast<int8_t>(31 + i);
                h_com[1].count = 64;
                for (int i = 0; i < 64; ++i) h_com[1].path[i] = static_cast<int8_t>(i);
                DeviceArray<kernels::SlotTreeCommit> d_com(h_com);
                attn::GqaCompactKvSlots cmp_args{};
                cmp_args.format = fmt;
                cmp_args.layers = 1;
                cmp_args.k_cache[0] = d_kc.get();
                cmp_args.v_cache[0] = d_vc.get();
                cmp_args.aux_cache[0] = (fmt == kv::Format::bf16) ? nullptr : d_ac.get();
                cmp_args.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                cmp_args.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                cmp_args.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                cmp_args.block_tables = d_bt.get();
                cmp_args.max_pages_per_slot = max_pages;
                cmp_args.slots_dev = d_slots.get();
                cmp_args.slot_commits_dev = d_com.get();
                cmp_args.bucket_slots = 2;
                cmp_args.shape = shape;
                attn::gqa_compact_kv_slots(cmp_args, ctx.stream.get());
                ctx.sync();
                const int c0_cnt = h_com[0].count;
                std::vector<uint16_t> rk0(static_cast<std::size_t>(pos0 + c0_cnt) * kv_tok);
                std::vector<uint16_t> rv0(static_cast<std::size_t>(pos0 + c0_cnt) * kv_tok);
                std::copy_n(slot_k[0].data(), static_cast<std::size_t>(pos0) * kv_tok, rk0.data());
                std::copy_n(slot_v[0].data(), static_cast<std::size_t>(pos0) * kv_tok, rv0.data());
                for (int i = 0; i < c0_cnt; ++i) {
                    const int src_n = static_cast<int>(h_com[0].path[i]);
                    std::copy_n(slot_k[0].data() + static_cast<std::size_t>(pos0 + src_n) * kv_tok,
                                kv_tok, rk0.data() + static_cast<std::size_t>(pos0 + i) * kv_tok);
                    std::copy_n(slot_v[0].data() + static_cast<std::size_t>(pos0 + src_n) * kv_tok,
                                kv_tok, rv0.data() + static_cast<std::size_t>(pos0 + i) * kv_tok);
                }
                DeviceArray<uint16_t> drk0(rk0), drv0(rv0), dq_c(q_tok), do_c1(q_tok), do_c2(q_tok);
                CUDA_CHECK(cudaMemcpyAsync(dq_c.get(), h_q.data(), q_tok * 2, cudaMemcpyHostToDevice,
                                           ctx.stream.get()));
                DeviceArray<uint8_t> rck(max_pages * k_pb), rcv(max_pages * v_pb),
                    rca(std::max<std::size_t>(16u, max_pages * a_pb));
                attn::gqa_pack_kv_paged(
                    {.format = fmt, .k = drk0.get(), .v = drv0.get(), .tokens = pos0 + c0_cnt, .pos0 = 0,
                     .block_table = dbt1.get(), .max_pages = max_pages, .k_cache = rck.get(),
                     .v_cache = rcv.get(), .aux_cache = (fmt == kv::Format::bf16) ? nullptr : rca.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                     .v_page_stride_bytes = static_cast<int64_t>(v_pb),
                     .aux_page_stride_bytes = static_cast<int64_t>(a_pb), .shape = shape},
                    ctx.stream.get());
                DeviceArray<SlotInput> dsc(std::vector<SlotInput>{
                    {.slot_id = 0, .token_id = 1, .seq_tokens = pos0 + c0_cnt - 1, .draft_tokens = 0, .offset_rows = 0}});
                attn::GqaDecodePaged dc{};
                dc.q = dq_c.get(); dc.format = fmt; dc.k_cache = d_kc.get(); dc.v_cache = d_vc.get();
                dc.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get();
                dc.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                dc.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                dc.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                dc.block_tables = d_bt.get(); dc.max_pages_per_slot = max_pages;
                dc.slots_dev = dsc.get(); dc.bucket_slots = 1; dc.max_rows = 1;
                dc.scale = scale; dc.out = do_c1.get(); dc.shape = shape; dc.sms = ctx.facts.sms;
                attn::gqa_decode_paged(dc, ctx.stream.get());
                dc.k_cache = rck.get(); dc.v_cache = rcv.get();
                dc.aux_cache = (fmt == kv::Format::bf16) ? nullptr : rca.get();
                dc.block_tables = dbt1.get(); dc.out = do_c2.get();
                attn::gqa_decode_paged(dc, ctx.stream.get());
                ctx.sync();
                const bool cmp_eq = (do_c1.download() == do_c2.download());
                if (!cmp_eq) {
                    std::printf("  FAIL paged compact fmt=%s\n", kv::name_of(fmt).data());
                }
                ok &= cmp_eq;
            }
        }
    }

    {
        constexpr int C = 2;
        constexpr int N = 32;
        constexpr int pos0 = 80;
        constexpr int max_pages = 8;
        const std::size_t k_pb = attn::gqa_k_bytes(kv::Format::bf16, attn::k_kv_page_tokens, k_kv_heads, k_d);
        const std::size_t v_pb = attn::gqa_v_bytes(kv::Format::bf16, attn::k_kv_page_tokens, k_kv_heads, k_d);
        std::vector<int32_t> h_bt(C * max_pages);
        for (int p = 0; p < C * max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = p;
        DeviceArray<int32_t> d_bt(h_bt);
        DeviceArray<uint8_t> d_kc(C * max_pages * k_pb), d_vc(C * max_pages * v_pb);
        std::vector<SlotInput> h_slots(C);
        std::vector<uint16_t> h_q(C * N * q_tok);
        std::vector<std::vector<float>> sk_f(C), sv_f(C), sq_f(C);
        for (int b = 0; b < C; ++b) {
            sk_f[static_cast<std::size_t>(b)] = randn_bf16(rng, (pos0 + N) * kv_tok, 0.35);
            sv_f[static_cast<std::size_t>(b)] = randn_bf16(rng, (pos0 + N) * kv_tok, 0.35);
            sq_f[static_cast<std::size_t>(b)] = randn_bf16(rng, N * q_tok, 0.35);
            DeviceArray<uint16_t> dk(to_bf16(sk_f[static_cast<std::size_t>(b)])),
                dv(to_bf16(sv_f[static_cast<std::size_t>(b)]));
            const auto qb = to_bf16(sq_f[static_cast<std::size_t>(b)]);
            std::copy(qb.begin(), qb.end(), h_q.begin() + b * N * q_tok);
            attn::gqa_pack_kv_paged(
                {.format = kv::Format::bf16, .k = dk.get(), .v = dv.get(), .tokens = pos0 + N, .pos0 = 0,
                 .block_table = d_bt.get() + b * max_pages, .max_pages = max_pages,
                 .k_cache = d_kc.get(), .v_cache = d_vc.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                 .v_page_stride_bytes = static_cast<int64_t>(v_pb), .shape = shape},
                ctx.stream.get());
            h_slots[static_cast<std::size_t>(b)] = SlotInput{
                .slot_id = b, .token_id = 1, .seq_tokens = pos0, .draft_tokens = N - 1,
                .offset_rows = b * N};
        }
        DeviceArray<SlotInput> d_slots(h_slots);
        DeviceArray<uint16_t> d_q(h_q), d_out(C * N * q_tok);
        const std::size_t sc_b = attn::gqa_decode_paged_scratch_bytes(C * N, shape);
        DeviceArray<uint8_t> d_sc(sc_b);
        d_sc.poison(0xFF, ctx.stream.get());
        attn::GqaDecodePaged dec{};
        dec.q = d_q.get(); dec.format = kv::Format::bf16; dec.k_cache = d_kc.get(); dec.v_cache = d_vc.get();
        dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        dec.block_tables = d_bt.get(); dec.max_pages_per_slot = max_pages;
        dec.slots_dev = d_slots.get(); dec.bucket_slots = C; dec.max_rows = C * N;
        dec.scale = scale; dec.scratch = d_sc.get(); dec.scratch_bytes = sc_b;
        dec.out = d_out.get(); dec.shape = shape; dec.sms = ctx.facts.sms;
        attn::gqa_decode_paged(dec, ctx.stream.get());
        ctx.sync();
        const auto got = bf16_download(d_out);
        for (int b = 0; b < C; ++b) {
            for (int mi : {0, 7, 8, 15, 16, 31}) {
                const auto ref = gqa_attention_oracle(
                    std::vector<float>(sq_f[static_cast<std::size_t>(b)].begin() + mi * q_tok,
                                       sq_f[static_cast<std::size_t>(b)].begin() + (mi + 1) * q_tok),
                    sk_f[static_cast<std::size_t>(b)], sv_f[static_cast<std::size_t>(b)], {},
                    k_q_heads, k_kv_heads, k_d, pos0 + mi + 1, scale);
                double num = 0.0, den = 0.0;
                for (std::size_t j = 0; j < q_tok; ++j) {
                    const double d = got[static_cast<std::size_t>((b * N + mi) * q_tok + j)] - ref[j];
                    num += d * d;
                    den += ref[j] * ref[j];
                }
                ok &= (std::sqrt(num / std::max(den, 1e-18)) < 1e-2);
            }
        }
    }

    std::printf("%s gqa_paged_tree_64_and_compact (C=1..16, N=8..64, 4 fmts, dense_m m_group)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_gqa_paged_wave_r6a_dense_m_and_hetero(GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_q_tok = k_q_heads * k_d;
    constexpr int k_kv_tok = k_kv_heads * k_d;
    constexpr int k_c = 8;
    constexpr int k_pos0 = 128;
    constexpr int k_max_pages = 16;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    bool ok = true;

    auto run_case = [&](kv::Format fmt, const std::array<int, k_c>& slot_ms, int explicit_max_m,
                        const char* tag) {
        int total_rows = 0;
        for (int m : slot_ms) total_rows += m;
        const auto [k_pb, v_pb, a_pb] = gqa_page_strides(fmt, k_kv_heads, k_d);
        std::vector<int32_t> h_bt(k_c * k_max_pages);
        for (int p = 0; p < k_c * k_max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = p;
        DeviceArray<int32_t> d_bt(h_bt);
        DeviceArray<uint8_t> d_kc(k_c * k_max_pages * k_pb), d_vc(k_c * k_max_pages * v_pb),
            d_ac(std::max<std::size_t>(16u, k_c * k_max_pages * a_pb));

        std::vector<SlotInput> h_slots(k_c);
        std::vector<uint16_t> h_q(static_cast<std::size_t>(total_rows) * k_q_tok);
        std::vector<std::vector<uint16_t>> slot_q(k_c);
        int row_off = 0;
        for (int b = 0; b < k_c; ++b) {
            const int sm = slot_ms[static_cast<std::size_t>(b)];
            const auto kf = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + sm) * k_kv_tok, 0.35);
            const auto vf = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + sm) * k_kv_tok, 0.35);
            const auto qf = randn_bf16(rng, static_cast<std::size_t>(sm) * k_q_tok, 0.35);
            slot_q[static_cast<std::size_t>(b)] = to_bf16(qf);
            std::copy(slot_q[static_cast<std::size_t>(b)].begin(),
                      slot_q[static_cast<std::size_t>(b)].end(),
                      h_q.begin() + static_cast<std::ptrdiff_t>(row_off) * k_q_tok);
            DeviceArray<uint16_t> dk(to_bf16(kf)), dv(to_bf16(vf));
            attn::gqa_pack_kv_paged(
                {.format = fmt,
                 .k = dk.get(),
                 .v = dv.get(),
                 .tokens = k_pos0 + sm,
                 .pos0 = 0,
                 .block_table = d_bt.get() + b * k_max_pages,
                 .max_pages = k_max_pages,
                 .k_cache = d_kc.get(),
                 .v_cache = d_vc.get(),
                 .aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                 .v_page_stride_bytes = static_cast<int64_t>(v_pb),
                 .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
                 .shape = shape},
                ctx.stream.get());
            h_slots[static_cast<std::size_t>(b)] = SlotInput{
                .slot_id = b,
                .token_id = 1,
                .seq_tokens = k_pos0,
                .draft_tokens = sm - 1,
                .offset_rows = row_off};
            row_off += sm;
        }

        DeviceArray<SlotInput> d_slots(h_slots);
        DeviceArray<uint16_t> d_q(h_q), d_out(static_cast<std::size_t>(total_rows) * k_q_tok);
        const std::size_t sc_b = attn::gqa_decode_paged_scratch_bytes(total_rows, shape);
        DeviceArray<uint8_t> d_sc(sc_b);
        d_sc.poison(0xFF, ctx.stream.get());
        d_out.poison(0xFF, ctx.stream.get());

        attn::GqaDecodePaged dec{};
        dec.q = d_q.get();
        dec.format = fmt;
        dec.k_cache = d_kc.get();
        dec.v_cache = d_vc.get();
        dec.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get();
        dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        dec.block_tables = d_bt.get();
        dec.max_pages_per_slot = k_max_pages;
        dec.slots_dev = d_slots.get();
        dec.bucket_slots = k_c;
        dec.max_rows = total_rows;
        dec.max_slot_m = explicit_max_m;
        dec.scale = scale;
        dec.scratch = d_sc.get();
        dec.scratch_bytes = sc_b;
        dec.out = d_out.get();
        dec.shape = shape;
        dec.sms = ctx.facts.sms;
        attn::gqa_decode_paged(dec, ctx.stream.get());
        ctx.sync();
        const auto got_batch = bf16_download(d_out);

        for (int b = 0; b < k_c; ++b) {
            const int sm = slot_ms[static_cast<std::size_t>(b)];
            const int r0 = h_slots[static_cast<std::size_t>(b)].offset_rows;
            DeviceArray<uint16_t> dq1(slot_q[static_cast<std::size_t>(b)]);
            DeviceArray<uint16_t> do1(static_cast<std::size_t>(sm) * k_q_tok);
            DeviceArray<SlotInput> ds1(std::vector<SlotInput>{
                {.slot_id = 0, .token_id = 1, .seq_tokens = k_pos0, .draft_tokens = sm - 1, .offset_rows = 0}});
            attn::GqaDecodePaged d1 = dec;
            d1.q = dq1.get();
            d1.block_tables = d_bt.get() + b * k_max_pages;
            d1.slots_dev = ds1.get();
            d1.bucket_slots = 1;
            d1.max_rows = sm;
            d1.max_slot_m = sm;
            d1.scratch = nullptr;
            d1.scratch_bytes = 0;
            d1.out = do1.get();
            attn::gqa_decode_paged(d1, ctx.stream.get());
            ctx.sync();
            const auto ref1 = bf16_download(do1);
            std::vector<float> got_slice(
                got_batch.begin() + static_cast<std::ptrdiff_t>(r0) * k_q_tok,
                got_batch.begin() + static_cast<std::ptrdiff_t>(r0 + sm) * k_q_tok);
            std::vector<double> ref_d(ref1.begin(), ref1.end());
            const double err = rel_l2(got_slice, ref_d);
            ok &= (std::isfinite(err) && err < 2e-3);
        }
        std::printf("%s gqa_paged_wave_r6a_%s (%s)\n", ok ? "PASS" : "FAIL", tag,
                    kv::name_of(fmt).data());
    };

    if (!fast) run_case(kv::Format::bf16, {8, 8, 8, 8, 8, 8, 8, 8}, 0, "c8_draft7");
    run_case(kv::Format::fp8, {8, 8, 8, 8, 8, 8, 8, 8}, 8, "c8_draft7_explicit");
    run_case(kv::Format::bf16, {20, 6, 6, 6, 6, 6, 6, 8}, 0, "c8_hetero_implicit");
    if (!fast) run_case(kv::Format::bf16, {20, 6, 6, 6, 6, 6, 6, 8}, 20, "c8_hetero_explicit");
    return ok;
}

bool test_inkling2_decode_paged_wide_rows(GpuContext& ctx, Rng& rng, bool fast) {
    VramScope vram_guard;
    bool ok = true;
    {
    constexpr int k_q_heads = 24;
    constexpr int k_kv_heads = 8;
    constexpr int k_head_dim = 128;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_rel_dim = attn::k_rel_dim;
    constexpr int k_rel_extent = attn::k_rel_extent;
    constexpr int k_window = 1024;
    constexpr int k_page_tokens = 16;
    constexpr int k_pre_len = 80;
    const int k_max_test_rows = fast ? 17 : 64;
    constexpr int k_pages_per_slot = 12;
    const std::size_t q_row_elems = static_cast<std::size_t>(k_q_heads) * k_head_dim;

    const auto rand_f32 = [&](std::size_t n, float scale) {
        std::vector<float> out(n);
        for (float& v : out) v = rng.uniform(-scale, scale);
        return out;
    };

    const DeviceArray<float> d_q_scale(rand_f32(q_row_elems, 0.35f));
    const DeviceArray<float> d_r_scale(
        rand_f32(static_cast<std::size_t>(k_q_heads) * k_rel_dim, 0.35f));
    const DeviceArray<float> d_rel_proj(
        rand_f32(static_cast<std::size_t>(k_rel_dim) * k_rel_extent, 0.15f));
    const DeviceArray<float> d_k_conv(rand_f32(static_cast<std::size_t>(4) * k_kv_dim, 0.2f));
    const DeviceArray<float> d_v_conv(rand_f32(static_cast<std::size_t>(4) * k_kv_dim, 0.2f));
    const std::vector<float> h_ck0 = rand_f32(static_cast<std::size_t>(3) * k_kv_dim, 0.25f);
    const std::vector<float> h_cv0 = rand_f32(static_cast<std::size_t>(3) * k_kv_dim, 0.25f);
    const std::vector<uint16_t> h_k_pre =
        to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_pre_len) * k_kv_dim, 0.35));
    const std::vector<uint16_t> h_v_pre =
        to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_pre_len) * k_kv_dim, 0.35));
    const DeviceArray<uint16_t> d_k_pre(h_k_pre), d_v_pre(h_v_pre);
    const std::vector<float> h_proj_full =
        rand_f32(static_cast<std::size_t>(k_max_test_rows) * attn::k_proj_cols_full, 0.25f);
    const std::vector<float> h_proj_slide =
        rand_f32(static_cast<std::size_t>(k_max_test_rows) * attn::k_proj_cols_sliding, 0.25f);
    const DeviceArray<float> d_proj_full(h_proj_full), d_proj_slide(h_proj_slide);

    std::vector<int32_t> h_bt(k_pages_per_slot);
    for (int p = 0; p < k_pages_per_slot; ++p) h_bt[static_cast<std::size_t>(p)] = k_pages_per_slot - 1 - p;
    const DeviceArray<int32_t> d_bt(h_bt);

    gpu::Paths paths = ctx.paths;
    paths.pdl = false;

    const std::vector<int> row_counts =
        fast ? std::vector<int>{1, 16, 17} : std::vector<int>{1, 16, 17, 32, 64};

    {
        const std::size_t ring_elems = static_cast<std::size_t>(k_window) * k_kv_dim;
        std::vector<uint16_t> h_kr0(ring_elems, 0u), h_vr0(ring_elems, 0u);
        std::vector<int64_t> h_kpos0(k_window, -1);
        for (int t = 0; t < k_pre_len; ++t) {
            h_kpos0[static_cast<std::size_t>(t)] = t;
            std::copy_n(h_k_pre.data() + static_cast<std::size_t>(t) * k_kv_dim, k_kv_dim,
                        h_kr0.data() + static_cast<std::size_t>(t) * k_kv_dim);
            std::copy_n(h_v_pre.data() + static_cast<std::size_t>(t) * k_kv_dim, k_kv_dim,
                        h_vr0.data() + static_cast<std::size_t>(t) * k_kv_dim);
        }

        DeviceArray<float> d_ck_ref(h_ck0), d_cv_ref(h_cv0);
        DeviceArray<uint16_t> d_kr_ref(h_kr0), d_vr_ref(h_vr0);
        DeviceArray<int64_t> d_kp_ref(h_kpos0);
        DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(k_max_test_rows) * q_row_elems);
        for (int r = 0; r < k_max_test_rows; ++r) {
            DeviceArray<SlotInput> d_s1(std::vector<SlotInput>{
                {.slot_id = 0, .seq_tokens = k_pre_len + r, .draft_tokens = 0, .offset_rows = r}});
            attn::DecodePaged dp{};
            dp.proj = d_proj_slide.get();
            dp.slots_dev = d_s1.get();
            dp.bucket_slots = 1;
            dp.max_rows = r + 1;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_k_conv.get();
            dp.v_conv = d_v_conv.get();
            dp.conv_k_state_base = d_ck_ref.get();
            dp.conv_v_state_base = d_cv_ref.get();
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.k_cache = d_kr_ref.get();
            dp.v_cache = d_vr_ref.get();
            dp.ring_slot_stride_bytes = static_cast<int64_t>(ring_elems * sizeof(uint16_t));
            dp.kpos_base = d_kp_ref.get();
            dp.format = kv::Format::bf16;
            dp.window = k_window;
            dp.log_scaling = false;
            dp.out = d_out_ref.get();
            attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
        }
        ctx.sync();
        const auto ref_f = bf16_download(d_out_ref);
        const auto ref_ck = d_ck_ref.download();
        const auto ref_cv = d_cv_ref.download();

        std::vector<uint16_t> prev16_bits;
        std::vector<uint16_t> prev32_bits;
        for (int n_rows : row_counts) {
            DeviceArray<float> d_ck(h_ck0), d_cv(h_cv0);
            DeviceArray<uint16_t> d_kr(h_kr0), d_vr(h_vr0);
            DeviceArray<int64_t> d_kp(h_kpos0);
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(n_rows) * q_row_elems);
            d_out.poison(0xFF, ctx.stream.get());
            DeviceArray<SlotInput> d_sl(std::vector<SlotInput>{
                {.slot_id = 0, .seq_tokens = k_pre_len, .draft_tokens = n_rows - 1, .offset_rows = 0}});
            attn::DecodePaged dp{};
            dp.proj = d_proj_slide.get();
            dp.slots_dev = d_sl.get();
            dp.bucket_slots = 1;
            dp.max_rows = n_rows;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_k_conv.get();
            dp.v_conv = d_v_conv.get();
            dp.conv_k_state_base = d_ck.get();
            dp.conv_v_state_base = d_cv.get();
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.k_cache = d_kr.get();
            dp.v_cache = d_vr.get();
            dp.ring_slot_stride_bytes = static_cast<int64_t>(ring_elems * sizeof(uint16_t));
            dp.kpos_base = d_kp.get();
            dp.format = kv::Format::bf16;
            dp.window = k_window;
            dp.log_scaling = false;
            dp.out = d_out.get();
            attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
            ctx.sync();
            const auto got_bits = d_out.download();
            bool finite = true;
            for (uint16_t b : got_bits) finite &= std::isfinite(bf16_to_f32(b));
            const auto got_f = bf16_download(d_out);
            const std::vector<double> ref_slice(
                ref_f.begin(), ref_f.begin() + static_cast<std::ptrdiff_t>(got_f.size()));
            const bool match = OracleCheck{"inkling2_decode_paged_wide_slide", 1e-3, 5e-3, 0.0}(
                got_f, ref_slice);
            bool prefix_exact = true;
            if (n_rows == 16) prev16_bits = got_bits;
            if (n_rows == 32) prev32_bits = got_bits;
            if (n_rows > 16 && !prev16_bits.empty()) {
                prefix_exact &=
                    (std::memcmp(got_bits.data(), prev16_bits.data(),
                                 prev16_bits.size() * sizeof(uint16_t)) == 0);
            }
            if (n_rows == 64 && !prev32_bits.empty()) {
                prefix_exact &=
                    (std::memcmp(got_bits.data(), prev32_bits.data(),
                                 prev32_bits.size() * sizeof(uint16_t)) == 0);
            }
            bool conv_exact = true;
            if (n_rows == k_max_test_rows) {
                conv_exact = (d_ck.download() == ref_ck && d_cv.download() == ref_cv);
            }
            const bool pass = finite && match && prefix_exact && conv_exact;
            std::printf("%s inkling2_decode_paged_wide[sliding_bf16] n_rows=%d (prefix=%d conv=%d)\n",
                        pass ? "PASS" : "FAIL", n_rows, prefix_exact ? 1 : 0, conv_exact ? 1 : 0);
            ok &= pass;
        }
    }

    const std::vector<kv::Format> full_fmts =
        fast ? std::vector<kv::Format>{kv::Format::bf16, kv::Format::int8, kv::Format::seal4}
             : std::vector<kv::Format>{kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                                       kv::Format::seal4};
    for (kv::Format fmt : full_fmts) {
        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        const std::size_t k_page_b = kv::k_bytes(fmt, k_page_tokens, kv_cfg);
        const std::size_t v_page_b = kv::v_bytes(fmt, k_page_tokens, kv_cfg);
        const std::size_t aux_page_b = kv::aux_bytes(fmt, k_page_tokens, kv_cfg);
        const bool is_sealed = kv::is_sealed(fmt);
        const std::size_t sink_elems =
            static_cast<std::size_t>(k_kv_heads) * kv::k_seal_sink_tokens * k_head_dim;
        const std::size_t win_elems =
            static_cast<std::size_t>(k_kv_heads) * kv::k_seal_ring_tokens * k_head_dim;

        auto make_packed_kv = [&](DeviceArray<uint8_t>& d_kc, DeviceArray<uint8_t>& d_vc,
                                  DeviceArray<uint8_t>& d_ac, DeviceArray<uint16_t>& d_ks,
                                  DeviceArray<uint16_t>& d_vs, DeviceArray<uint16_t>& d_kw,
                                  DeviceArray<uint16_t>& d_vw) {
            d_kc.zero(ctx.stream.get());
            d_vc.zero(ctx.stream.get());
            d_ac.zero(ctx.stream.get());
            d_ks.zero(ctx.stream.get());
            d_vs.zero(ctx.stream.get());
            d_kw.zero(ctx.stream.get());
            d_vw.zero(ctx.stream.get());
            attn::PackKvPaged pkp{};
            pkp.format = fmt;
            pkp.k = d_k_pre.get();
            pkp.v = d_v_pre.get();
            pkp.tokens = k_pre_len;
            pkp.pos0 = 0;
            pkp.block_table = d_bt.get();
            pkp.max_pages = k_pages_per_slot;
            pkp.k_cache = d_kc.get();
            pkp.v_cache = d_vc.get();
            pkp.aux_cache = aux_page_b > 0 ? d_ac.get() : nullptr;
            pkp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            pkp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            pkp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_b);
            pkp.k_sink = is_sealed ? d_ks.get() : nullptr;
            pkp.v_sink = is_sealed ? d_vs.get() : nullptr;
            pkp.k_win = is_sealed ? d_kw.get() : nullptr;
            pkp.v_win = is_sealed ? d_vw.get() : nullptr;
            attn::pack_kv_paged(pkp, ctx.stream.get());
        };

        DeviceArray<uint8_t> d_kc_ref(static_cast<std::size_t>(k_pages_per_slot) * k_page_b);
        DeviceArray<uint8_t> d_vc_ref(static_cast<std::size_t>(k_pages_per_slot) * v_page_b);
        DeviceArray<uint8_t> d_ac_ref(
            std::max<std::size_t>(static_cast<std::size_t>(k_pages_per_slot) * aux_page_b, 256u));
        DeviceArray<uint16_t> d_ks_ref(is_sealed ? sink_elems : 1u);
        DeviceArray<uint16_t> d_vs_ref(is_sealed ? sink_elems : 1u);
        DeviceArray<uint16_t> d_kw_ref(is_sealed ? win_elems : 1u);
        DeviceArray<uint16_t> d_vw_ref(is_sealed ? win_elems : 1u);
        make_packed_kv(d_kc_ref, d_vc_ref, d_ac_ref, d_ks_ref, d_vs_ref, d_kw_ref, d_vw_ref);

        DeviceArray<float> d_ck_ref(h_ck0), d_cv_ref(h_cv0);
        DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(k_max_test_rows) * q_row_elems);
        for (int r = 0; r < k_max_test_rows; ++r) {
            DeviceArray<SlotInput> d_s1(std::vector<SlotInput>{
                {.slot_id = 0, .seq_tokens = k_pre_len + r, .draft_tokens = 0, .offset_rows = r}});
            attn::DecodePaged dp{};
            dp.proj = d_proj_full.get();
            dp.slots_dev = d_s1.get();
            dp.bucket_slots = 1;
            dp.max_rows = r + 1;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_k_conv.get();
            dp.v_conv = d_v_conv.get();
            dp.conv_k_state_base = d_ck_ref.get();
            dp.conv_v_state_base = d_cv_ref.get();
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.k_cache = d_kc_ref.get();
            dp.v_cache = d_vc_ref.get();
            dp.aux_cache = aux_page_b > 0 ? d_ac_ref.get() : nullptr;
            dp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            dp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            dp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_b);
            dp.k_sink_base = is_sealed ? d_ks_ref.get() : nullptr;
            dp.v_sink_base = is_sealed ? d_vs_ref.get() : nullptr;
            dp.sink_slot_stride_bytes =
                is_sealed ? static_cast<int64_t>(sink_elems * sizeof(uint16_t)) : 0;
            dp.k_win_base = is_sealed ? d_kw_ref.get() : nullptr;
            dp.v_win_base = is_sealed ? d_vw_ref.get() : nullptr;
            dp.win_slot_stride_bytes =
                is_sealed ? static_cast<int64_t>(win_elems * sizeof(uint16_t)) : 0;
            dp.block_tables = d_bt.get();
            dp.max_pages_per_slot = k_pages_per_slot;
            dp.format = fmt;
            dp.window = 0;
            dp.log_scaling = true;
            dp.out = d_out_ref.get();
            attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
        }
        ctx.sync();
        const auto ref_f = bf16_download(d_out_ref);
        const auto ref_ck = d_ck_ref.download();
        const auto ref_cv = d_cv_ref.download();

        std::vector<uint16_t> prev16_bits;
        std::vector<uint16_t> prev32_bits;
        for (int n_rows : row_counts) {
            DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(k_pages_per_slot) * k_page_b);
            DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(k_pages_per_slot) * v_page_b);
            DeviceArray<uint8_t> d_ac(std::max<std::size_t>(
                static_cast<std::size_t>(k_pages_per_slot) * aux_page_b, 256u));
            DeviceArray<uint16_t> d_ks(is_sealed ? sink_elems : 1u);
            DeviceArray<uint16_t> d_vs(is_sealed ? sink_elems : 1u);
            DeviceArray<uint16_t> d_kw(is_sealed ? win_elems : 1u);
            DeviceArray<uint16_t> d_vw(is_sealed ? win_elems : 1u);
            make_packed_kv(d_kc, d_vc, d_ac, d_ks, d_vs, d_kw, d_vw);

            DeviceArray<float> d_ck(h_ck0), d_cv(h_cv0);
            DeviceArray<uint16_t> d_out_ro(static_cast<std::size_t>(n_rows) * q_row_elems);
            DeviceArray<uint16_t> d_out_rw(static_cast<std::size_t>(n_rows) * q_row_elems);
            d_out_ro.poison(0xFF, ctx.stream.get());
            d_out_rw.poison(0xFF, ctx.stream.get());
            DeviceArray<SlotInput> d_sl(std::vector<SlotInput>{
                {.slot_id = 0, .seq_tokens = k_pre_len, .draft_tokens = n_rows - 1, .offset_rows = 0}});

            attn::DecodePaged dp{};
            dp.proj = d_proj_full.get();
            dp.slots_dev = d_sl.get();
            dp.bucket_slots = 1;
            dp.max_rows = n_rows;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_k_conv.get();
            dp.v_conv = d_v_conv.get();
            dp.conv_k_state_base = d_ck.get();
            dp.conv_v_state_base = d_cv.get();
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.k_cache = d_kc.get();
            dp.v_cache = d_vc.get();
            dp.aux_cache = aux_page_b > 0 ? d_ac.get() : nullptr;
            dp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            dp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            dp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_b);
            dp.k_sink_base = is_sealed ? d_ks.get() : nullptr;
            dp.v_sink_base = is_sealed ? d_vs.get() : nullptr;
            dp.sink_slot_stride_bytes =
                is_sealed ? static_cast<int64_t>(sink_elems * sizeof(uint16_t)) : 0;
            dp.k_win_base = is_sealed ? d_kw.get() : nullptr;
            dp.v_win_base = is_sealed ? d_vw.get() : nullptr;
            dp.win_slot_stride_bytes =
                is_sealed ? static_cast<int64_t>(win_elems * sizeof(uint16_t)) : 0;
            dp.block_tables = d_bt.get();
            dp.max_pages_per_slot = k_pages_per_slot;
            dp.format = fmt;
            dp.window = 0;
            dp.log_scaling = true;
            dp.read_only_verify = true;
            dp.out = d_out_ro.get();
            attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());

            dp.read_only_verify = false;
            dp.out = d_out_rw.get();
            attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
            ctx.sync();

            const auto got_ro = d_out_ro.download();
            const auto got_rw = d_out_rw.download();
            bool finite = true;
            for (uint16_t b : got_rw) finite &= std::isfinite(bf16_to_f32(b));
            const bool ro_eq_rw =
                (std::memcmp(got_ro.data(), got_rw.data(), got_rw.size() * sizeof(uint16_t)) == 0);
            const auto got_f = bf16_download(d_out_rw);
            const std::vector<double> ref_slice(
                ref_f.begin(), ref_f.begin() + static_cast<std::ptrdiff_t>(got_f.size()));
            const bool match = OracleCheck{"inkling2_decode_paged_wide", 2e-3, 1e-2, 0.0}(
                got_f, ref_slice);
            bool prefix_exact = true;
            if (n_rows == 16) prev16_bits = got_rw;
            if (n_rows == 32) prev32_bits = got_rw;
            if (n_rows > 16 && !prev16_bits.empty()) {
                prefix_exact &=
                    (std::memcmp(got_rw.data(), prev16_bits.data(),
                                 prev16_bits.size() * sizeof(uint16_t)) == 0);
            }
            if (n_rows == 64 && !prev32_bits.empty()) {
                prefix_exact &=
                    (std::memcmp(got_rw.data(), prev32_bits.data(),
                                 prev32_bits.size() * sizeof(uint16_t)) == 0);
            }
            bool conv_exact = true;
            if (n_rows == k_max_test_rows) {
                conv_exact = (d_ck.download() == ref_ck && d_cv.download() == ref_cv);
            }
            const bool pass = finite && ro_eq_rw && match && prefix_exact && conv_exact;
            std::printf(
                "%s inkling2_decode_paged_wide[%s] n_rows=%d (finite=%d ro_eq=%d prefix=%d conv=%d)\n",
                pass ? "PASS" : "FAIL", kv::name_of(fmt).data(), n_rows, finite ? 1 : 0,
                ro_eq_rw ? 1 : 0, prefix_exact ? 1 : 0, conv_exact ? 1 : 0);
            ok &= pass;
        }
    }
    }
    vram_guard.check_clean("inkling2_decode_paged_wide_rows");
    return ok;
}

bool test_gqa_row_shared_q8_split_kv_parity(GpuContext& ctx, Rng& rng, bool fast) {
    VramScope vram;
    bool ok = true;
    const std::vector<int> hds = fast ? std::vector<int>{256} : std::vector<int>{128, 256};
    for (const int hd : hds) {
        const int q_heads = 16;
        const int kv_heads = 2;
        const attn::GqaShape shape{q_heads, kv_heads, hd};
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        constexpr int k_pos0 = 512;
        constexpr int k_m = 12;
        constexpr int k_total = k_pos0 + k_m;
        constexpr int k_pages = (k_total + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens;

        const auto h_q = randn_bf16(rng, static_cast<std::size_t>(k_m * q_heads * hd), 0.35);
        const auto h_k = randn_bf16(rng, static_cast<std::size_t>(k_total * kv_heads * hd), 0.35);
        const auto h_v = randn_bf16(rng, static_cast<std::size_t>(k_total * kv_heads * hd), 0.35);
        const auto h_gate = randn_bf16(rng, static_cast<std::size_t>(k_m * q_heads * hd), 0.4);

        DeviceArray<uint16_t> d_q(to_bf16(h_q));
        DeviceArray<uint16_t> d_k_raw(to_bf16(h_k));
        DeviceArray<uint16_t> d_v_raw(to_bf16(h_v));
        DeviceArray<uint16_t> d_gate(to_bf16(h_gate));

        std::vector<int32_t> h_bt(static_cast<std::size_t>(k_pages));
        for (int p = 0; p < k_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_pages - 1 - p;
        DeviceArray<int32_t> d_bt(h_bt);

        std::vector<double> ref_full(static_cast<std::size_t>(k_m * q_heads * hd), 0.0);
        for (int mi = 0; mi < k_m; ++mi) {
            const std::size_t q_off = static_cast<std::size_t>(mi * q_heads * hd);
            const std::vector<float> q_row(h_q.begin() + static_cast<std::ptrdiff_t>(q_off),
                                           h_q.begin() + static_cast<std::ptrdiff_t>(q_off + q_heads * hd));
            const std::vector<float> g_row(
                h_gate.begin() + static_cast<std::ptrdiff_t>(q_off),
                h_gate.begin() + static_cast<std::ptrdiff_t>(q_off + q_heads * hd));
            const auto row_ref =
                gqa_attention_oracle(q_row, h_k, h_v, g_row, q_heads, kv_heads, hd,
                                     k_pos0 + mi + 1, scale);
            std::copy(row_ref.begin(), row_ref.end(),
                      ref_full.begin() + static_cast<std::ptrdiff_t>(q_off));
        }

        for (const kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8}) {
            const auto [k_pb, v_pb, aux_pb] = gqa_page_strides(fmt, kv_heads, hd);
            DeviceArray<uint8_t> d_k(static_cast<std::size_t>(k_pages) * k_pb);
            DeviceArray<uint8_t> d_v(static_cast<std::size_t>(k_pages) * v_pb);
            DeviceArray<uint8_t> d_aux(static_cast<std::size_t>(k_pages) * aux_pb);
            attn::gqa_pack_kv_paged(
                {.format = fmt,
                 .k = d_k_raw.get(),
                 .v = d_v_raw.get(),
                 .tokens = k_total,
                 .pos0 = 0,
                 .block_table = d_bt.get(),
                 .max_pages = k_pages,
                 .k_cache = d_k.get(),
                 .v_cache = d_v.get(),
                 .aux_cache = d_aux.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_pb),
                 .v_page_stride_bytes = static_cast<int64_t>(v_pb),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_pb),
                 .shape = shape},
                ctx.stream.get());

            DeviceArray<uint8_t> d_ws(
                std::max(attn::gqa_decode_scratch_bytes(k_m, shape),
                         attn::gqa_decode_paged_scratch_bytes(k_m, shape)));
            DeviceArray<uint16_t> d_out_solo(static_cast<std::size_t>(k_m * q_heads * hd));
            DeviceArray<uint16_t> d_out_paged(static_cast<std::size_t>(k_m * q_heads * hd));

            attn::GqaDecode solo{};
            solo.q = d_q.get();
            solo.gate = d_gate.get();
            solo.m = k_m;
            solo.format = fmt;
            solo.k_cache = d_k.get();
            solo.v_cache = d_v.get();
            solo.aux_cache = d_aux.get();
            solo.pos0 = k_pos0;
            solo.max_ctx_tokens = k_total;
            solo.scale = scale;
            solo.scratch = d_ws.get();
            solo.scratch_bytes = d_ws.bytes();
            solo.out = d_out_solo.get();
            solo.block_table = d_bt.get();
            solo.max_pages = k_pages;
            solo.shape = shape;
            solo.sms = 128;
            attn::gqa_decode(solo, ctx.stream.get());

            SlotInput slot{};
            slot.slot_id = 0;
            slot.seq_tokens = k_pos0;
            slot.offset_rows = 0;
            slot.draft_tokens = k_m - 1;
            DeviceArray<SlotInput> d_slots(std::vector<SlotInput>{slot});
            attn::GqaDecodePaged paged{};
            paged.q = d_q.get();
            paged.gate = d_gate.get();
            paged.format = fmt;
            paged.k_cache = d_k.get();
            paged.v_cache = d_v.get();
            paged.aux_cache = d_aux.get();
            paged.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            paged.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            paged.aux_page_stride_bytes = static_cast<int64_t>(aux_pb);
            paged.block_tables = d_bt.get();
            paged.max_pages_per_slot = k_pages;
            paged.slots_dev = d_slots.get();
            paged.bucket_slots = 1;
            paged.max_rows = k_m;
            paged.max_slot_m = k_m;
            paged.scale = scale;
            paged.scratch = d_ws.get();
            paged.scratch_bytes = d_ws.bytes();
            paged.out = d_out_paged.get();
            paged.shape = shape;
            paged.sms = 128;
            attn::gqa_decode_paged(paged, ctx.stream.get());
            ctx.sync();

            const auto bits_solo = d_out_solo.download();
            const auto bits_paged = d_out_paged.download();
            const auto got_solo = bf16_download(d_out_solo);
            const auto got_paged = bf16_download(d_out_paged);
            const double err_solo = rel_l2(got_solo, ref_full);
            const double err_paged = rel_l2(got_paged, ref_full);
            const std::vector<double> solo_d(got_solo.begin(), got_solo.end());
            const double err_diff = rel_l2(got_paged, solo_d);
            const bool bit_exact = (bits_solo == bits_paged);
            const double max_err =
                (fmt == kv::Format::fp8) ? 0.035 : ((fmt == kv::Format::int8) ? 0.015 : 0.005);
            const bool pass = std::isfinite(err_solo) && std::isfinite(err_paged) &&
                              err_solo < max_err && err_paged < max_err && bit_exact;
            ok &= pass;
            std::printf("%s gqa_row_shared_q8_split_kv[hd=%d %s] solo=%.5f paged=%.5f diff=%.5f exact=%d\n",
                        pass ? "PASS" : "FAIL", hd, kv::name_of(fmt).data(), err_solo, err_paged,
                        err_diff, bit_exact ? 1 : 0);
        }
    }
    vram.check_clean("gqa_row_shared_q8_split_kv_parity");
    return ok;
}

bool test_gqa_seal_wide_to_solo_handoff(GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_prefill = 500;
    constexpr int k_wide_acc = 32;
    constexpr int k_solo_m = 8;
    constexpr int k_solo_steps = 8;
    constexpr int k_total = k_prefill + k_wide_acc + k_solo_m * k_solo_steps;
    constexpr int k_pages = (k_total + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens + 4;
    constexpr int k_sink_pages = kv::k_seal_sink_tokens / attn::k_kv_page_tokens;

    bool ok = true;
    {
        std::vector<int64_t> h_solo_pos(k_solo_steps);
        for (int step = 0; step < k_solo_steps; ++step) {
            h_solo_pos[static_cast<std::size_t>(step)] = k_prefill + k_wide_acc + step * k_solo_m;
        }
        DeviceArray<int64_t> d_solo_pos(h_solo_pos);
        const std::vector<int> hds = fast ? std::vector<int>{128} : std::vector<int>{128, 256};
        const std::vector<kv::Format> seal_fmts =
            fast ? std::vector<kv::Format>{kv::Format::seal4}
                 : std::vector<kv::Format>{kv::Format::seal4, kv::Format::seal42,
                                           kv::Format::seal3, kv::Format::seal2};
        for (int hd : hds) {
            const attn::GqaShape shape{16, 2, hd};
            const std::size_t tok_elems = static_cast<std::size_t>(shape.kv_heads) * hd;
            const std::vector<uint16_t> h_k = to_bf16(randn_bf16(rng, k_total * tok_elems, 0.35));
            const std::vector<uint16_t> h_v = to_bf16(randn_bf16(rng, k_total * tok_elems, 0.35));
            DeviceArray<uint16_t> d_k(h_k), d_v(h_v);
            std::vector<int32_t> pages(k_pages);
            for (int p = 0; p < k_pages; ++p) pages[static_cast<std::size_t>(p)] = k_pages - 1 - p;
            DeviceArray<int32_t> d_bt(pages);

        for (kv::Format fmt : seal_fmts) {
            const std::size_t k_bytes =
                static_cast<std::size_t>(shape.kv_heads) *
                static_cast<std::size_t>(attn::gqa_seal_k_block_bytes(fmt, hd));
            const std::size_t v_bytes =
                static_cast<std::size_t>(shape.kv_heads) *
                static_cast<std::size_t>(attn::gqa_seal_v_block_bytes(fmt, hd));
            const std::size_t aux_bytes =
                static_cast<std::size_t>(shape.kv_heads) *
                static_cast<std::size_t>(attn::gqa_seal_aux_block_bytes(hd));
            const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(shape.kv_heads, hd);
            const std::size_t win_bytes = attn::gqa_seal_win_bytes(shape.kv_heads, hd);

            DeviceArray<uint8_t> ck(k_pages * k_bytes), cv(k_pages * v_bytes),
                ca(k_pages * aux_bytes);
            DeviceArray<uint8_t> sk(sink_bytes), sv(sink_bytes), wk(win_bytes), wv(win_bytes);
            DeviceArray<uint16_t> stash(static_cast<std::size_t>(k_wide_acc) * 2u * tok_elems);

            ck.poison(0xa5, ctx.stream.get());
            cv.poison(0xa5, ctx.stream.get());
            ca.poison(0xa5, ctx.stream.get());
            attn::gqa_pack_kv({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = k_total,
                               .k_cache = ck.get(), .v_cache = cv.get(), .aux_cache = ca.get(),
                               .k_sink = sk.get(), .v_sink = sv.get(), .k_win = wk.get(),
                               .v_win = wv.get(), .block_table = d_bt.get(), .max_pages = k_pages,
                               .shape = shape},
                              ctx.stream.get());
            ctx.sync();
            const auto ref_k = ck.download();
            const auto ref_v = cv.download();
            const auto ref_a = ca.download();

            ck.poison(0xff, ctx.stream.get());
            cv.poison(0xff, ctx.stream.get());
            ca.poison(0xff, ctx.stream.get());
            sk.poison(0xee, ctx.stream.get());
            sv.poison(0xee, ctx.stream.get());
            wk.poison(0xee, ctx.stream.get());
            wv.poison(0xee, ctx.stream.get());

            attn::gqa_pack_kv_paged({.format = fmt, .k = d_k.get(), .v = d_v.get(),
                                     .tokens = k_prefill, .pos0 = 0, .block_table = d_bt.get(),
                                     .max_pages = k_pages, .k_cache = ck.get(), .v_cache = cv.get(),
                                     .aux_cache = ca.get(), .k_sink = sk.get(), .v_sink = sv.get(),
                                     .k_win = wk.get(), .v_win = wv.get(), .shape = shape},
                                    ctx.stream.get());

            DeviceArray<SlotInput> d_slot(std::vector<SlotInput>{
                {.slot_id = 0, .seq_tokens = k_prefill, .draft_tokens = k_wide_acc - 1}});
            DeviceArray<int32_t> d_acc(std::vector<int32_t>{k_wide_acc});
            attn::gqa_pack_kv_slots(
                {.format = fmt, .k = d_k.get() + static_cast<std::size_t>(k_prefill) * tok_elems,
                 .v = d_v.get() + static_cast<std::size_t>(k_prefill) * tok_elems,
                 .slots_dev = d_slot.get(), .bucket_slots = 1, .max_rows = k_wide_acc,
                 .block_tables = d_bt.get(), .max_pages_per_slot = k_pages, .k_cache = ck.get(),
                 .v_cache = cv.get(), .aux_cache = ca.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_bytes), .k_sink_base = sk.get(),
                 .v_sink_base = sv.get(), .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                 .k_win_base = wk.get(), .v_win_base = wv.get(),
                 .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                 .seal_kv_stash = stash.get(), .shape = shape},
                ctx.stream.get());

            attn::GqaSealStepSlots ss{};
            ss.format = fmt;
            ss.layers = 1;
            ss.slots_dev = d_slot.get();
            ss.slot_accepted_dev = d_acc.get();
            ss.bucket_slots = 1;
            ss.block_tables = d_bt.get();
            ss.max_pages_per_slot = k_pages;
            ss.k_cache[0] = ck.get();
            ss.v_cache[0] = cv.get();
            ss.aux_cache[0] = ca.get();
            ss.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
            ss.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
            ss.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
            ss.k_win_base[0] = wk.get();
            ss.v_win_base[0] = wv.get();
            ss.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
            ss.shape = shape;
            attn::gqa_seal_step_slots(ss, ctx.stream.get());

            attn::GqaSealCommitSlots sc{};
            sc.layers = 1;
            sc.slots_dev = d_slot.get();
            sc.slot_accepted_dev = d_acc.get();
            sc.bucket_slots = 1;
            sc.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
            sc.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
            sc.seal_kv_stash[0] = stash.get();
            sc.k_sink_base[0] = sk.get();
            sc.v_sink_base[0] = sv.get();
            sc.k_win_base[0] = wk.get();
            sc.v_win_base[0] = wv.get();
            sc.shape = shape;
            attn::gqa_seal_commit_slots(sc, ctx.stream.get());

            int pos = k_prefill + k_wide_acc;
            for (int step = 0; step < k_solo_steps; ++step) {
                const int64_t* pos_ptr = d_solo_pos.get() + step;
                attn::gqa_pack_kv(
                    {.format = fmt, .k = d_k.get() + static_cast<std::size_t>(pos) * tok_elems,
                     .v = d_v.get() + static_cast<std::size_t>(pos) * tok_elems,
                     .tokens = k_solo_m, .pos_dev = pos_ptr, .k_cache = ck.get(),
                     .v_cache = cv.get(), .aux_cache = ca.get(), .k_sink = sk.get(),
                     .v_sink = sv.get(), .k_win = wk.get(), .v_win = wv.get(),
                     .block_table = d_bt.get(), .max_pages = k_pages, .shape = shape},
                    ctx.stream.get());
                attn::GqaSealStep solo_step{};
                solo_step.format = fmt;
                solo_step.pos = pos_ptr;
                solo_step.m = k_solo_m;
                solo_step.layers = 1;
                solo_step.block_table = d_bt.get();
                solo_step.max_pages = k_pages;
                solo_step.k_cache[0] = ck.get();
                solo_step.v_cache[0] = cv.get();
                solo_step.aux_cache[0] = ca.get();
                solo_step.k_win[0] = wk.get();
                solo_step.v_win[0] = wv.get();
                solo_step.shape = shape;
                attn::gqa_seal_step(solo_step, ctx.stream.get());
                pos += k_solo_m;
            }
            ctx.sync();

            const auto got_k = ck.download();
            const auto got_v = cv.download();
            const auto got_a = ca.download();
            const int check_end = kv::seal_boundary(k_total) / attn::k_kv_page_tokens;
            int bad_pages = 0;
            for (int p = k_sink_pages; p < check_end; ++p) {
                const auto phys = static_cast<std::size_t>(pages[static_cast<std::size_t>(p)]);
                auto eq = [phys](const auto& a, const auto& b, std::size_t bytes) {
                    const auto off = static_cast<std::ptrdiff_t>(phys * bytes);
                    return std::equal(a.begin() + off,
                                      a.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                                      b.begin() + off);
                };
                if (!eq(ref_k, got_k, k_bytes) || !eq(ref_v, got_v, v_bytes) ||
                    !eq(ref_a, got_a, aux_bytes)) {
                    ++bad_pages;
                }
            }
            const bool pass = (bad_pages == 0);
            ok &= pass;
            std::printf("%s gqa_seal_wide_to_solo_handoff[hd=%d %s] pages=%d..%d bad=%d\n",
                        pass ? "PASS" : "FAIL", hd, kv::name_of(fmt).data(), k_sink_pages,
                        check_end, bad_pages);
        }
    }
    }
    return ok;
}

bool test_inkling2_seal_paged_to_solo_handoff(GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_prefill = 500;
    constexpr int k_batch_acc = 16;
    constexpr int k_solo_m = 4;
    constexpr int k_solo_steps = 12;
    constexpr int k_total = k_prefill + k_batch_acc + k_solo_m * k_solo_steps;
    constexpr int k_pages = (k_total + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens + 4;
    constexpr int k_sink_pages = kv::k_seal_sink_tokens / attn::k_kv_page_tokens;
    const ModelConfig cfg = ModelConfig::inkling2_mini();
    const attn::Shape shape{cfg.q_heads, cfg.kv_heads, cfg.head_dim};
    const std::size_t tok_elems = static_cast<std::size_t>(cfg.kv_heads) * cfg.head_dim;

    std::vector<int32_t> pages(k_pages);
    for (int p = 0; p < k_pages; ++p) pages[static_cast<std::size_t>(p)] = p;
    DeviceArray<int32_t> d_bt(pages);
    DeviceArray<uint16_t> d_k(to_bf16(randn_bf16(rng, k_total * tok_elems, 0.35)));
    DeviceArray<uint16_t> d_v(to_bf16(randn_bf16(rng, k_total * tok_elems, 0.35)));
    std::vector<int64_t> h_pos1(k_solo_steps), h_pos2(k_solo_steps);
    for (int step = 0; step < k_solo_steps; ++step) {
        h_pos1[static_cast<std::size_t>(step)] = k_prefill + k_batch_acc + step * k_solo_m;
        h_pos2[static_cast<std::size_t>(step)] = k_prefill + step * k_solo_m;
    }
    DeviceArray<int64_t> d_pos1(h_pos1), d_pos2(h_pos2);

    bool ok = true;
    const std::vector<kv::Format> seal_fmts =
        fast ? std::vector<kv::Format>{kv::Format::seal4}
             : std::vector<kv::Format>{kv::Format::seal4, kv::Format::seal42, kv::Format::seal3,
                                       kv::Format::seal2};
    for (kv::Format fmt : seal_fmts) {
        const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
        const std::size_t k_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.k_block_bytes;
        const std::size_t v_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.v_block_bytes;
        const std::size_t aux_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.aux_block_bytes;
        const std::size_t sink_bytes = kv::seal_sink_visit_bytes(cfg);
        const std::size_t win_bytes = kv::seal_win_visit_bytes(cfg);

        DeviceArray<uint8_t> ck(k_pages * k_bytes), cv(k_pages * v_bytes), ca(k_pages * aux_bytes);
        DeviceArray<uint8_t> sk(sink_bytes), sv(sink_bytes), wk(win_bytes), wv(win_bytes);

        ck.poison(0xa5, ctx.stream.get());
        cv.poison(0xa5, ctx.stream.get());
        ca.poison(0xa5, ctx.stream.get());
        attn::pack_kv({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = k_total, .pos0 = 0,
                       .k_cache = ck.get(), .v_cache = cv.get(), .aux_cache = ca.get(),
                       .k_sink = sk.get(), .v_sink = sv.get(), .k_win = wk.get(), .v_win = wv.get(),
                       .shape = shape},
                      ctx.stream.get());
        ctx.sync();
        const auto ref_k = ck.download();
        const auto ref_v = cv.download();
        const auto ref_a = ca.download();

        ck.poison(0xff, ctx.stream.get());
        cv.poison(0xff, ctx.stream.get());
        ca.poison(0xff, ctx.stream.get());
        attn::pack_kv_paged({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = k_prefill,
                             .pos0 = 0, .block_table = d_bt.get(), .max_pages = k_pages,
                             .k_cache = ck.get(), .v_cache = cv.get(), .aux_cache = ca.get(),
                             .k_sink = sk.get(), .v_sink = sv.get(), .k_win = wk.get(),
                             .v_win = wv.get()},
                            ctx.stream.get());

        DeviceArray<SlotInput> d_slot(std::vector<SlotInput>{
            {.slot_id = 0, .seq_tokens = k_prefill, .draft_tokens = k_batch_acc - 1}});
        DeviceArray<int32_t> d_acc(std::vector<int32_t>{k_batch_acc});
        attn::SealStepSlots ss{};
        ss.format = fmt;
        ss.full_visits = 1;
        ss.slots_dev = d_slot.get();
        ss.slot_accepted_dev = d_acc.get();
        ss.bucket_slots = 1;
        ss.block_tables = d_bt.get();
        ss.max_pages_per_slot = k_pages;
        ss.k_cache[0] = ck.get();
        ss.v_cache[0] = cv.get();
        ss.aux_cache[0] = ca.get();
        ss.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
        ss.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
        ss.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
        ss.k_win_base[0] = wk.get();
        ss.v_win_base[0] = wv.get();
        ss.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
        attn::seal_step_slots(ss, ctx.stream.get());

        for (int step = 0; step < k_solo_steps; ++step) {
            attn::SealStep solo_step{};
            solo_step.format = fmt;
            solo_step.pos = d_pos1.get() + step;
            solo_step.m = k_solo_m;
            solo_step.full_visits = 1;
            solo_step.k_cache[0] = ck.get();
            solo_step.v_cache[0] = cv.get();
            solo_step.aux_cache[0] = ca.get();
            solo_step.k_win[0] = wk.get();
            solo_step.v_win[0] = wv.get();
            solo_step.shape = shape;
            attn::seal_step(solo_step, ctx.stream.get());
        }
        ctx.sync();

        const auto got_k = ck.download();
        const auto got_v = cv.download();
        const auto got_a = ca.download();
        const int check_end = kv::seal_boundary(k_total) / attn::k_kv_page_tokens;
        int bad_pages = 0;
        for (int p = k_sink_pages; p < check_end; ++p) {
            auto eq = [p](const auto& a, const auto& b, std::size_t bytes) {
                const auto off = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p) * bytes);
                return std::equal(a.begin() + off,
                                  a.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                                  b.begin() + off);
            };
            if (!eq(ref_k, got_k, k_bytes) || !eq(ref_v, got_v, v_bytes) ||
                !eq(ref_a, got_a, aux_bytes)) {
                ++bad_pages;
            }
        }
        ck.poison(0xff, ctx.stream.get());
        cv.poison(0xff, ctx.stream.get());
        ca.poison(0xff, ctx.stream.get());
        attn::pack_kv_paged({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = k_prefill,
                             .pos0 = 0, .block_table = d_bt.get(), .max_pages = k_pages,
                             .k_cache = ck.get(), .v_cache = cv.get(), .aux_cache = ca.get(),
                             .k_sink = sk.get(), .v_sink = sv.get(), .k_win = wk.get(),
                             .v_win = wv.get()},
                            ctx.stream.get());
        for (int step = 0; step < k_solo_steps; ++step) {
            attn::SealStep solo_step{};
            solo_step.format = fmt;
            solo_step.pos = d_pos2.get() + step;
            solo_step.m = k_solo_m;
            solo_step.full_visits = 1;
            solo_step.k_cache[0] = ck.get();
            solo_step.v_cache[0] = cv.get();
            solo_step.aux_cache[0] = ca.get();
            solo_step.k_win[0] = wk.get();
            solo_step.v_win[0] = wv.get();
            solo_step.shape = shape;
            attn::seal_step(solo_step, ctx.stream.get());
        }
        ctx.sync();
        const auto got2_k = ck.download();
        const auto got2_v = cv.download();
        const auto got2_a = ca.download();
        const int check2_end =
            kv::seal_boundary(k_prefill + k_solo_m * k_solo_steps) / attn::k_kv_page_tokens;
        int bad_pages2 = 0;
        for (int p = k_sink_pages; p < check2_end; ++p) {
            auto eq = [p](const auto& a, const auto& b, std::size_t bytes) {
                const auto off = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p) * bytes);
                return std::equal(a.begin() + off,
                                  a.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                                  b.begin() + off);
            };
            if (!eq(ref_k, got2_k, k_bytes) || !eq(ref_v, got2_v, v_bytes) ||
                !eq(ref_a, got2_a, aux_bytes)) {
                ++bad_pages2;
            }
        }
        const bool pass = (bad_pages == 0 && bad_pages2 == 0);
        ok &= pass;
        std::printf("%s inkling2_seal_paged_to_solo_handoff[%s] bad_batch=%d bad_prefill=%d\n",
                    pass ? "PASS" : "FAIL", kv::name_of(fmt).data(), bad_pages, bad_pages2);
    }
    return ok;
}

bool test_gqa_paged_seal_spec_boundary_invariance(GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_max_pages = 32;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const std::size_t kv_tok_elems = static_cast<std::size_t>(k_kv_heads * k_d);
    const std::size_t q_tok_elems = static_cast<std::size_t>(k_q_heads * k_d);

    struct Span {
        int pos0;
        int m;
    };
    constexpr std::array<Span, 2> k_spans = {{{366, 5}, {336, 48}}};
    static_assert(kv::seal_boundary(366 + 4) > kv::seal_boundary(366));
    static_assert(kv::seal_boundary(336 + 47) > kv::seal_boundary(336));

    bool ok = true;
    const std::vector<kv::Format> seal_fmts =
        fast ? std::vector<kv::Format>{kv::Format::seal4}
             : std::vector<kv::Format>{kv::Format::seal42, kv::Format::seal4, kv::Format::seal2};
    for (kv::Format fmt : seal_fmts) {
        const auto [k_page_bytes, v_page_bytes, aux_page_bytes] =
            gqa_page_strides(fmt, k_kv_heads, k_d);
        const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(k_kv_heads, k_d);
        const std::size_t win_bytes = attn::gqa_seal_win_bytes(k_kv_heads, k_d);

        for (const Span sp : k_spans) {
            if (fast && sp.m > 8) continue;
            const int total = sp.pos0 + sp.m;
            std::vector<int32_t> h_bt(k_max_pages, -1);
            for (int p = 0; p < k_max_pages; ++p) {
                h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;
            }
            DeviceArray<int32_t> d_bt(h_bt);

            const auto h_k_all = randn_bf16(rng, static_cast<std::size_t>(total) * kv_tok_elems, 0.35);
            const auto h_v_all = randn_bf16(rng, static_cast<std::size_t>(total) * kv_tok_elems, 0.35);
            const auto h_q = randn_bf16(rng, static_cast<std::size_t>(sp.m) * q_tok_elems, 0.35);
            const auto h_gate = randn_bf16(rng, static_cast<std::size_t>(sp.m) * q_tok_elems, 0.35);
            DeviceArray<uint16_t> d_k_all(to_bf16(h_k_all));
            DeviceArray<uint16_t> d_v_all(to_bf16(h_v_all));
            DeviceArray<uint16_t> d_q(to_bf16(h_q));
            DeviceArray<uint16_t> d_gate(to_bf16(h_gate));

            auto run_verify = [&](bool step_by_step) -> std::vector<float> {
                DeviceArray<uint8_t> d_kc(k_max_pages * k_page_bytes);
                DeviceArray<uint8_t> d_vc(k_max_pages * v_page_bytes);
                DeviceArray<uint8_t> d_ac(k_max_pages * aux_page_bytes);
                DeviceArray<uint8_t> d_ks(sink_bytes), d_vs(sink_bytes);
                DeviceArray<uint8_t> d_kw(win_bytes), d_vw(win_bytes);
                d_kc.zero();
                d_vc.zero();
                d_ac.zero();
                d_ks.zero();
                d_vs.zero();
                d_kw.zero();
                d_vw.zero();

                attn::gqa_pack_kv_paged(
                    {.format = fmt, .k = d_k_all.get(), .v = d_v_all.get(), .tokens = sp.pos0,
                     .pos0 = 0, .block_table = d_bt.get(), .max_pages = k_max_pages,
                     .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink = d_ks.get(), .v_sink = d_vs.get(), .k_win = d_kw.get(),
                     .v_win = d_vw.get(), .shape = shape},
                    ctx.stream.get());

                const std::size_t stash_elems = static_cast<std::size_t>(sp.m) * 2 * kv_tok_elems;
                DeviceArray<uint16_t> d_stash(stash_elems);
                const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(sp.m, shape);
                DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(sc_bytes, 256u));
                DeviceArray<uint16_t> d_out(static_cast<std::size_t>(sp.m) * q_tok_elems);

                auto launch_step = [&](int seq_pos, int rows, int row_off) {
                    DeviceArray<SlotInput> d_slots(std::vector<SlotInput>{
                        {.slot_id = 0, .token_id = 1, .seq_tokens = seq_pos, .new_page_id = -1,
                         .new_logical_page = -1, .draft_tokens = rows - 1, .offset_rows = 0}});
                    attn::GqaPackKvSlots pks{};
                    pks.format = fmt;
                    pks.k = d_k_all.get() + static_cast<std::size_t>(seq_pos) * kv_tok_elems;
                    pks.v = d_v_all.get() + static_cast<std::size_t>(seq_pos) * kv_tok_elems;
                    pks.slots_dev = d_slots.get();
                    pks.bucket_slots = 1;
                    pks.max_rows = rows;
                    pks.block_tables = d_bt.get();
                    pks.max_pages_per_slot = k_max_pages;
                    pks.k_cache = d_kc.get();
                    pks.v_cache = d_vc.get();
                    pks.aux_cache = d_ac.get();
                    pks.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
                    pks.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
                    pks.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
                    pks.k_sink_base = d_ks.get();
                    pks.v_sink_base = d_vs.get();
                    pks.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
                    pks.k_win_base = d_kw.get();
                    pks.v_win_base = d_vw.get();
                    pks.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                    pks.seal_kv_stash = d_stash.get();
                    pks.shape = shape;
                    attn::gqa_pack_kv_slots(pks, ctx.stream.get());

                    attn::GqaDecodePaged dec{};
                    dec.q = d_q.get() + static_cast<std::size_t>(row_off) * q_tok_elems;
                    dec.gate = d_gate.get() + static_cast<std::size_t>(row_off) * q_tok_elems;
                    dec.gate_head_stride = k_d;
                    dec.gate_row_stride = k_q_heads * k_d;
                    dec.format = fmt;
                    dec.k_cache = d_kc.get();
                    dec.v_cache = d_vc.get();
                    dec.aux_cache = d_ac.get();
                    dec.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
                    dec.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
                    dec.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
                    dec.k_sink_base = d_ks.get();
                    dec.v_sink_base = d_vs.get();
                    dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
                    dec.k_win_base = d_kw.get();
                    dec.v_win_base = d_vw.get();
                    dec.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                    dec.seal_kv_stash = d_stash.get();
                    dec.block_tables = d_bt.get();
                    dec.max_pages_per_slot = k_max_pages;
                    dec.slots_dev = d_slots.get();
                    dec.bucket_slots = 1;
                    dec.max_rows = rows;
                    dec.read_only_verify = true;
                    dec.scale = scale;
                    dec.scratch = d_scratch.get();
                    dec.scratch_bytes = sc_bytes;
                    dec.out = d_out.get() + static_cast<std::size_t>(row_off) * q_tok_elems;
                    dec.shape = shape;
                    dec.sms = ctx.facts.sms;
                    attn::gqa_decode_paged(dec, ctx.stream.get());

                    if (step_by_step) {
                        DeviceArray<int32_t> d_acc(std::vector<int32_t>{rows});
                        attn::GqaSealStepSlots ss{};
                        ss.format = fmt;
                        ss.layers = 1;
                        ss.slots_dev = d_slots.get();
                        ss.slot_accepted_dev = d_acc.get();
                        ss.bucket_slots = 1;
                        ss.block_tables = d_bt.get();
                        ss.max_pages_per_slot = k_max_pages;
                        ss.k_cache[0] = d_kc.get();
                        ss.v_cache[0] = d_vc.get();
                        ss.aux_cache[0] = d_ac.get();
                        ss.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
                        ss.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
                        ss.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
                        ss.k_win_base[0] = d_kw.get();
                        ss.v_win_base[0] = d_vw.get();
                        ss.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                        ss.shape = shape;
                        attn::gqa_seal_step_slots(ss, ctx.stream.get());

                        attn::GqaSealCommitSlots sc{};
                        sc.layers = 1;
                        sc.slots_dev = d_slots.get();
                        sc.slot_accepted_dev = d_acc.get();
                        sc.bucket_slots = 1;
                        sc.seal_kv_stash[0] = d_stash.get();
                        sc.k_sink_base[0] = d_ks.get();
                        sc.v_sink_base[0] = d_vs.get();
                        sc.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
                        sc.k_win_base[0] = d_kw.get();
                        sc.v_win_base[0] = d_vw.get();
                        sc.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                        sc.shape = shape;
                        attn::gqa_seal_commit_slots(sc, ctx.stream.get());
                    }
                    ctx.sync();
                };

                if (step_by_step) {
                    for (int dt = 0; dt < sp.m; ++dt) launch_step(sp.pos0 + dt, 1, dt);
                } else {
                    launch_step(sp.pos0, sp.m, 0);
                }
                return bf16_download(d_out);
            };

            const auto ref_m1 = run_verify(true);
            const auto got_multi = run_verify(false);
            const std::vector<double> ref_d(ref_m1.begin(), ref_m1.end());
            char label[96];
            std::snprintf(label, sizeof(label),
                          "gqa_paged_seal_spec_boundary_invariance[%s,pos0=%d,m=%d]",
                          kv::name_of(fmt).data(), sp.pos0, sp.m);
            ok &= OracleCheck{label, 0.0, 0.0, 0.0}(got_multi, ref_d);
        }

        // Adversarial 1: branching tree verify straddling pos = 368 -> 369 across two branches.
        {
            constexpr int k_tree_pos0 = 366;
            constexpr int k_nodes = 8;
            // Tree: 0 -> 1 -> 3 -> 4 -> 5 (branch A, depths 1..5: pos 366..370)
            //       0 -> 2 -> 6 -> 7      (branch B, depths 1..4: pos 366..369)
            constexpr std::array<uint64_t, k_nodes> k_masks = {
                (1ULL << 0),
                (1ULL << 0) | (1ULL << 1),
                (1ULL << 0) | (1ULL << 2),
                (1ULL << 0) | (1ULL << 1) | (1ULL << 3),
                (1ULL << 0) | (1ULL << 1) | (1ULL << 3) | (1ULL << 4),
                (1ULL << 0) | (1ULL << 1) | (1ULL << 3) | (1ULL << 4) | (1ULL << 5),
                (1ULL << 0) | (1ULL << 2) | (1ULL << 6),
                (1ULL << 0) | (1ULL << 2) | (1ULL << 6) | (1ULL << 7),
            };
            std::vector<int32_t> h_bt(k_max_pages, -1);
            for (int p = 0; p < k_max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;
            DeviceArray<int32_t> d_bt(h_bt);

            const auto h_k_pre = randn_bf16(rng, static_cast<std::size_t>(k_tree_pos0) * kv_tok_elems, 0.35);
            const auto h_v_pre = randn_bf16(rng, static_cast<std::size_t>(k_tree_pos0) * kv_tok_elems, 0.35);
            const auto h_k_nodes = randn_bf16(rng, static_cast<std::size_t>(k_nodes) * kv_tok_elems, 0.35);
            const auto h_v_nodes = randn_bf16(rng, static_cast<std::size_t>(k_nodes) * kv_tok_elems, 0.35);
            const auto h_q_nodes = randn_bf16(rng, static_cast<std::size_t>(k_nodes) * q_tok_elems, 0.35);
            const auto h_g_nodes = randn_bf16(rng, static_cast<std::size_t>(k_nodes) * q_tok_elems, 0.35);
            DeviceArray<uint16_t> d_k_pre(to_bf16(h_k_pre)), d_v_pre(to_bf16(h_v_pre));
            DeviceArray<uint16_t> d_k_nodes(to_bf16(h_k_nodes)), d_v_nodes(to_bf16(h_v_nodes));
            DeviceArray<uint16_t> d_q_nodes(to_bf16(h_q_nodes)), d_g_nodes(to_bf16(h_g_nodes));

            DeviceArray<uint8_t> d_kc(k_max_pages * k_page_bytes);
            DeviceArray<uint8_t> d_vc(k_max_pages * v_page_bytes);
            DeviceArray<uint8_t> d_ac(k_max_pages * aux_page_bytes);
            DeviceArray<uint8_t> d_ks(sink_bytes), d_vs(sink_bytes), d_kw(win_bytes), d_vw(win_bytes);
            d_kc.zero(); d_vc.zero(); d_ac.zero(); d_ks.zero(); d_vs.zero(); d_kw.zero(); d_vw.zero();
            attn::gqa_pack_kv_paged(
                {.format = fmt, .k = d_k_pre.get(), .v = d_v_pre.get(), .tokens = k_tree_pos0,
                 .pos0 = 0, .block_table = d_bt.get(), .max_pages = k_max_pages,
                 .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                 .k_sink = d_ks.get(), .v_sink = d_vs.get(), .k_win = d_kw.get(),
                 .v_win = d_vw.get(), .shape = shape},
                ctx.stream.get());

            DeviceArray<SlotInput> d_slot_tree(std::vector<SlotInput>{
                {.slot_id = 0, .token_id = 1, .seq_tokens = k_tree_pos0, .new_page_id = -1,
                 .new_logical_page = -1, .draft_tokens = k_nodes - 1, .offset_rows = 0}});
            kernels::TreeSpec h_tree{};
            for (int n = 0; n < k_nodes; ++n) h_tree.attn_mask[n] = k_masks[static_cast<std::size_t>(n)];
            DeviceArray<kernels::TreeSpec> d_tree(std::vector<kernels::TreeSpec>{h_tree});
            DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_nodes) * 2 * kv_tok_elems);
            const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(k_nodes, shape);
            DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(sc_bytes, 256u));
            DeviceArray<uint16_t> d_out_tree(static_cast<std::size_t>(k_nodes) * q_tok_elems);

            attn::gqa_pack_kv_slots(
                {.format = fmt, .k = d_k_nodes.get(), .v = d_v_nodes.get(),
                 .slots_dev = d_slot_tree.get(), .bucket_slots = 1, .max_rows = k_nodes,
                 .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages,
                 .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                 .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                 .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                 .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                 .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                 .seal_kv_stash = d_stash.get(), .shape = shape},
                ctx.stream.get());
            attn::gqa_decode_paged(
                {.q = d_q_nodes.get(), .gate = d_g_nodes.get(), .gate_head_stride = k_d,
                 .gate_row_stride = k_q_heads * k_d, .format = fmt, .k_cache = d_kc.get(),
                 .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                 .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                 .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                 .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                 .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                 .seal_kv_stash = d_stash.get(), .block_tables = d_bt.get(),
                 .max_pages_per_slot = k_max_pages, .slots_dev = d_slot_tree.get(),
                 .slot_trees = d_tree.get(), .bucket_slots = 1, .max_rows = k_nodes,
                 .read_only_verify = true, .scale = scale, .scratch = d_scratch.get(),
                 .scratch_bytes = sc_bytes, .out = d_out_tree.get(), .shape = shape,
                 .sms = ctx.facts.sms},
                ctx.stream.get());
            ctx.sync();
            const auto got_tree = bf16_download(d_out_tree);

            std::vector<double> ref_tree(got_tree.size(), 0.0);
            const std::array<std::vector<int>, 2> branches = {{{0, 1, 3, 4, 5}, {0, 2, 6, 7}}};
            for (const auto& br : branches) {
                DeviceArray<uint8_t> r_kc(k_max_pages * k_page_bytes);
                DeviceArray<uint8_t> r_vc(k_max_pages * v_page_bytes);
                DeviceArray<uint8_t> r_ac(k_max_pages * aux_page_bytes);
                DeviceArray<uint8_t> r_ks(sink_bytes), r_vs(sink_bytes), r_kw(win_bytes), r_vw(win_bytes);
                r_kc.zero(); r_vc.zero(); r_ac.zero(); r_ks.zero(); r_vs.zero(); r_kw.zero(); r_vw.zero();
                attn::gqa_pack_kv_paged(
                    {.format = fmt, .k = d_k_pre.get(), .v = d_v_pre.get(), .tokens = k_tree_pos0,
                     .pos0 = 0, .block_table = d_bt.get(), .max_pages = k_max_pages,
                     .k_cache = r_kc.get(), .v_cache = r_vc.get(), .aux_cache = r_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink = r_ks.get(), .v_sink = r_vs.get(), .k_win = r_kw.get(),
                     .v_win = r_vw.get(), .shape = shape},
                    ctx.stream.get());
                DeviceArray<uint16_t> r_stash(2 * kv_tok_elems);
                DeviceArray<uint16_t> r_out(q_tok_elems);
                DeviceArray<int32_t> r_acc(std::vector<int32_t>{1});
                for (std::size_t step = 0; step < br.size(); ++step) {
                    const int nid = br[step];
                    const int pos = k_tree_pos0 + static_cast<int>(step);
                    DeviceArray<SlotInput> r_slot(std::vector<SlotInput>{
                        {.slot_id = 0, .token_id = 1, .seq_tokens = pos, .new_page_id = -1,
                         .new_logical_page = -1, .draft_tokens = 0, .offset_rows = 0}});
                    attn::gqa_pack_kv_slots(
                        {.format = fmt, .k = d_k_nodes.get() + static_cast<std::size_t>(nid) * kv_tok_elems,
                         .v = d_v_nodes.get() + static_cast<std::size_t>(nid) * kv_tok_elems,
                         .slots_dev = r_slot.get(), .bucket_slots = 1, .max_rows = 1,
                         .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages,
                         .k_cache = r_kc.get(), .v_cache = r_vc.get(), .aux_cache = r_ac.get(),
                         .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                         .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                         .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                         .k_sink_base = r_ks.get(), .v_sink_base = r_vs.get(),
                         .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                         .k_win_base = r_kw.get(), .v_win_base = r_vw.get(),
                         .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                         .seal_kv_stash = r_stash.get(), .shape = shape},
                        ctx.stream.get());
                    attn::gqa_decode_paged(
                        {.q = d_q_nodes.get() + static_cast<std::size_t>(nid) * q_tok_elems,
                         .gate = d_g_nodes.get() + static_cast<std::size_t>(nid) * q_tok_elems,
                         .gate_head_stride = k_d, .gate_row_stride = k_q_heads * k_d, .format = fmt,
                         .k_cache = r_kc.get(), .v_cache = r_vc.get(), .aux_cache = r_ac.get(),
                         .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                         .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                         .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                         .k_sink_base = r_ks.get(), .v_sink_base = r_vs.get(),
                         .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                         .k_win_base = r_kw.get(), .v_win_base = r_vw.get(),
                         .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                         .seal_kv_stash = r_stash.get(), .block_tables = d_bt.get(),
                         .max_pages_per_slot = k_max_pages, .slots_dev = r_slot.get(),
                         .bucket_slots = 1, .max_rows = 1, .read_only_verify = true, .scale = scale,
                         .scratch = d_scratch.get(), .scratch_bytes = sc_bytes, .out = r_out.get(),
                         .shape = shape, .sms = ctx.facts.sms},
                        ctx.stream.get());
                    attn::GqaSealStepSlots ss{};
                    ss.format = fmt; ss.layers = 1; ss.slots_dev = r_slot.get();
                    ss.slot_accepted_dev = r_acc.get(); ss.bucket_slots = 1;
                    ss.block_tables = d_bt.get(); ss.max_pages_per_slot = k_max_pages;
                    ss.k_cache[0] = r_kc.get(); ss.v_cache[0] = r_vc.get(); ss.aux_cache[0] = r_ac.get();
                    ss.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
                    ss.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
                    ss.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
                    ss.k_win_base[0] = r_kw.get(); ss.v_win_base[0] = r_vw.get();
                    ss.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                    ss.shape = shape;
                    attn::gqa_seal_step_slots(ss, ctx.stream.get());
                    attn::GqaSealCommitSlots sc{};
                    sc.layers = 1; sc.slots_dev = r_slot.get(); sc.slot_accepted_dev = r_acc.get();
                    sc.bucket_slots = 1; sc.seal_kv_stash[0] = r_stash.get();
                    sc.k_sink_base[0] = r_ks.get(); sc.v_sink_base[0] = r_vs.get();
                    sc.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
                    sc.k_win_base[0] = r_kw.get(); sc.v_win_base[0] = r_vw.get();
                    sc.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                    sc.shape = shape;
                    attn::gqa_seal_commit_slots(sc, ctx.stream.get());
                    ctx.sync();
                    const auto row_f = bf16_download(r_out);
                    std::copy(row_f.begin(), row_f.end(),
                              ref_tree.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(nid) * q_tok_elems));
                }
            }
            char label[96];
            std::snprintf(label, sizeof(label),
                          "gqa_paged_seal_tree_boundary_invariance[%s,pos0=%d,nodes=%d]",
                          kv::name_of(fmt).data(), k_tree_pos0, k_nodes);
            ok &= OracleCheck{label, 0.0, 0.0, 0.0}(got_tree, ref_tree);
        }

        // Adversarial 2: heterogeneous C=4 batch simultaneously straddling sink(128), 368->369,
        // wide M=48 (336..383), and 512.
        if (!fast) {
            constexpr int k_c = 4;
            constexpr std::array<int, k_c> k_pos0 = {125, 366, 336, 510};
            constexpr std::array<int, k_c> k_rows = {5, 5, 48, 4};
            constexpr int k_slot_pages = 36;
            constexpr int k_total_pages = k_c * k_slot_pages;
            int total_rows = 0;
            std::array<int, k_c> row_offs{};
            for (int s = 0; s < k_c; ++s) {
                row_offs[static_cast<std::size_t>(s)] = total_rows;
                total_rows += k_rows[static_cast<std::size_t>(s)];
            }
            std::vector<int32_t> h_bt(static_cast<std::size_t>(k_total_pages), -1);
            for (int s = 0; s < k_c; ++s) {
                for (int p = 0; p < k_slot_pages; ++p) {
                    h_bt[static_cast<std::size_t>(s * k_slot_pages + p)] =
                        k_total_pages - 1 - (s * k_slot_pages + p);
                }
            }
            DeviceArray<int32_t> d_bt(h_bt);
            DeviceArray<uint8_t> d_kc(k_total_pages * k_page_bytes);
            DeviceArray<uint8_t> d_vc(k_total_pages * v_page_bytes);
            DeviceArray<uint8_t> d_ac(k_total_pages * aux_page_bytes);
            DeviceArray<uint8_t> d_ks(k_c * sink_bytes), d_vs(k_c * sink_bytes);
            DeviceArray<uint8_t> d_kw(k_c * win_bytes), d_vw(k_c * win_bytes);
            d_kc.zero(); d_vc.zero(); d_ac.zero(); d_ks.zero(); d_vs.zero(); d_kw.zero(); d_vw.zero();

            std::vector<float> h_q_all(static_cast<std::size_t>(total_rows) * q_tok_elems);
            std::vector<float> h_g_all(static_cast<std::size_t>(total_rows) * q_tok_elems);
            std::vector<float> h_k_step(static_cast<std::size_t>(total_rows) * kv_tok_elems);
            std::vector<float> h_v_step(static_cast<std::size_t>(total_rows) * kv_tok_elems);
            std::vector<double> ref_all(static_cast<std::size_t>(total_rows) * q_tok_elems, 0.0);
            std::vector<SlotInput> h_slots(k_c);

            const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(total_rows, shape);
            DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(sc_bytes, 256u));

            for (int s = 0; s < k_c; ++s) {
                const int p0 = k_pos0[static_cast<std::size_t>(s)];
                const int m = k_rows[static_cast<std::size_t>(s)];
                const int ro = row_offs[static_cast<std::size_t>(s)];
                const auto hk = randn_bf16(rng, static_cast<std::size_t>(p0 + m) * kv_tok_elems, 0.35);
                const auto hv = randn_bf16(rng, static_cast<std::size_t>(p0 + m) * kv_tok_elems, 0.35);
                const auto hq = randn_bf16(rng, static_cast<std::size_t>(m) * q_tok_elems, 0.35);
                const auto hg = randn_bf16(rng, static_cast<std::size_t>(m) * q_tok_elems, 0.35);
                std::copy(hq.begin(), hq.end(), h_q_all.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(ro) * q_tok_elems));
                std::copy(hg.begin(), hg.end(), h_g_all.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(ro) * q_tok_elems));
                std::copy(hk.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p0) * kv_tok_elems), hk.end(),
                          h_k_step.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(ro) * kv_tok_elems));
                std::copy(hv.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p0) * kv_tok_elems), hv.end(),
                          h_v_step.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(ro) * kv_tok_elems));

                DeviceArray<uint16_t> dk_s(to_bf16(hk)), dv_s(to_bf16(hv));
                DeviceArray<uint16_t> dq_s(to_bf16(hq)), dg_s(to_bf16(hg));
                attn::gqa_pack_kv_paged(
                    {.format = fmt, .k = dk_s.get(), .v = dv_s.get(), .tokens = p0, .pos0 = 0,
                     .block_table = d_bt.get() + static_cast<std::size_t>(s * k_slot_pages),
                     .max_pages = k_slot_pages, .k_cache = d_kc.get(), .v_cache = d_vc.get(),
                     .aux_cache = d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink = d_ks.get() + static_cast<std::size_t>(s) * sink_bytes,
                     .v_sink = d_vs.get() + static_cast<std::size_t>(s) * sink_bytes,
                     .k_win = d_kw.get() + static_cast<std::size_t>(s) * win_bytes,
                     .v_win = d_vw.get() + static_cast<std::size_t>(s) * win_bytes, .shape = shape},
                    ctx.stream.get());
                h_slots[static_cast<std::size_t>(s)] = SlotInput{
                    .slot_id = s, .token_id = 1, .seq_tokens = p0, .new_page_id = -1,
                    .new_logical_page = -1, .draft_tokens = m - 1, .offset_rows = ro};

                // Solo M=1 sequential oracle for slot s.
                std::vector<int32_t> sbt(k_slot_pages);
                for (int p = 0; p < k_slot_pages; ++p) sbt[static_cast<std::size_t>(p)] = k_slot_pages - 1 - p;
                DeviceArray<int32_t> d_sbt(sbt);
                DeviceArray<uint8_t> r_kc(k_slot_pages * k_page_bytes), r_vc(k_slot_pages * v_page_bytes),
                    r_ac(k_slot_pages * aux_page_bytes);
                DeviceArray<uint8_t> r_ks(sink_bytes), r_vs(sink_bytes), r_kw(win_bytes), r_vw(win_bytes);
                r_kc.zero(); r_vc.zero(); r_ac.zero(); r_ks.zero(); r_vs.zero(); r_kw.zero(); r_vw.zero();
                attn::gqa_pack_kv_paged(
                    {.format = fmt, .k = dk_s.get(), .v = dv_s.get(), .tokens = p0, .pos0 = 0,
                     .block_table = d_sbt.get(), .max_pages = k_slot_pages, .k_cache = r_kc.get(),
                     .v_cache = r_vc.get(), .aux_cache = r_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink = r_ks.get(), .v_sink = r_vs.get(), .k_win = r_kw.get(),
                     .v_win = r_vw.get(), .shape = shape},
                    ctx.stream.get());
                DeviceArray<uint16_t> r_stash(2 * kv_tok_elems), r_out(q_tok_elems);
                DeviceArray<int32_t> r_acc(std::vector<int32_t>{1});
                for (int dt = 0; dt < m; ++dt) {
                    DeviceArray<SlotInput> r_slot(std::vector<SlotInput>{
                        {.slot_id = 0, .token_id = 1, .seq_tokens = p0 + dt, .new_page_id = -1,
                         .new_logical_page = -1, .draft_tokens = 0, .offset_rows = 0}});
                    attn::gqa_pack_kv_slots(
                        {.format = fmt, .k = dk_s.get() + static_cast<std::size_t>(p0 + dt) * kv_tok_elems,
                         .v = dv_s.get() + static_cast<std::size_t>(p0 + dt) * kv_tok_elems,
                         .slots_dev = r_slot.get(), .bucket_slots = 1, .max_rows = 1,
                         .block_tables = d_sbt.get(), .max_pages_per_slot = k_slot_pages,
                         .k_cache = r_kc.get(), .v_cache = r_vc.get(), .aux_cache = r_ac.get(),
                         .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                         .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                         .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                         .k_sink_base = r_ks.get(), .v_sink_base = r_vs.get(),
                         .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                         .k_win_base = r_kw.get(), .v_win_base = r_vw.get(),
                         .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                         .seal_kv_stash = r_stash.get(), .shape = shape},
                        ctx.stream.get());
                    attn::gqa_decode_paged(
                        {.q = dq_s.get() + static_cast<std::size_t>(dt) * q_tok_elems,
                         .gate = dg_s.get() + static_cast<std::size_t>(dt) * q_tok_elems,
                         .gate_head_stride = k_d, .gate_row_stride = k_q_heads * k_d, .format = fmt,
                         .k_cache = r_kc.get(), .v_cache = r_vc.get(), .aux_cache = r_ac.get(),
                         .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                         .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                         .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                         .k_sink_base = r_ks.get(), .v_sink_base = r_vs.get(),
                         .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                         .k_win_base = r_kw.get(), .v_win_base = r_vw.get(),
                         .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                         .seal_kv_stash = r_stash.get(), .block_tables = d_sbt.get(),
                         .max_pages_per_slot = k_slot_pages, .slots_dev = r_slot.get(),
                         .bucket_slots = 1, .max_rows = 1, .read_only_verify = true, .scale = scale,
                         .scratch = d_scratch.get(), .scratch_bytes = sc_bytes, .out = r_out.get(),
                         .shape = shape, .sms = ctx.facts.sms},
                        ctx.stream.get());
                    attn::GqaSealStepSlots ss{};
                    ss.format = fmt; ss.layers = 1; ss.slots_dev = r_slot.get();
                    ss.slot_accepted_dev = r_acc.get(); ss.bucket_slots = 1;
                    ss.block_tables = d_sbt.get(); ss.max_pages_per_slot = k_slot_pages;
                    ss.k_cache[0] = r_kc.get(); ss.v_cache[0] = r_vc.get(); ss.aux_cache[0] = r_ac.get();
                    ss.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
                    ss.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
                    ss.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
                    ss.k_win_base[0] = r_kw.get(); ss.v_win_base[0] = r_vw.get();
                    ss.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                    ss.shape = shape;
                    attn::gqa_seal_step_slots(ss, ctx.stream.get());
                    attn::GqaSealCommitSlots sc{};
                    sc.layers = 1; sc.slots_dev = r_slot.get(); sc.slot_accepted_dev = r_acc.get();
                    sc.bucket_slots = 1; sc.seal_kv_stash[0] = r_stash.get();
                    sc.k_sink_base[0] = r_ks.get(); sc.v_sink_base[0] = r_vs.get();
                    sc.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
                    sc.k_win_base[0] = r_kw.get(); sc.v_win_base[0] = r_vw.get();
                    sc.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
                    sc.shape = shape;
                    attn::gqa_seal_commit_slots(sc, ctx.stream.get());
                    ctx.sync();
                    const auto row_f = bf16_download(r_out);
                    std::copy(row_f.begin(), row_f.end(),
                              ref_all.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(ro + dt) * q_tok_elems));
                }
            }

            DeviceArray<SlotInput> d_slots(h_slots);
            DeviceArray<uint16_t> d_q_all(to_bf16(h_q_all)), d_g_all(to_bf16(h_g_all));
            DeviceArray<uint16_t> d_k_step(to_bf16(h_k_step)), d_v_step(to_bf16(h_v_step));
            DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(total_rows) * 2 * kv_tok_elems);
            DeviceArray<uint16_t> d_out_all(static_cast<std::size_t>(total_rows) * q_tok_elems);

            attn::gqa_pack_kv_slots(
                {.format = fmt, .k = d_k_step.get(), .v = d_v_step.get(),
                 .slots_dev = d_slots.get(), .bucket_slots = k_c, .max_rows = total_rows,
                 .block_tables = d_bt.get(), .max_pages_per_slot = k_slot_pages,
                 .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                 .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                 .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                 .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                 .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                 .seal_kv_stash = d_stash.get(), .shape = shape},
                ctx.stream.get());
            attn::gqa_decode_paged(
                {.q = d_q_all.get(), .gate = d_g_all.get(), .gate_head_stride = k_d,
                 .gate_row_stride = k_q_heads * k_d, .format = fmt, .k_cache = d_kc.get(),
                 .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                 .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                 .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                 .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                 .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                 .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                 .seal_kv_stash = d_stash.get(), .block_tables = d_bt.get(),
                 .max_pages_per_slot = k_slot_pages, .slots_dev = d_slots.get(),
                 .bucket_slots = k_c, .max_rows = total_rows, .read_only_verify = true,
                 .scale = scale, .scratch = d_scratch.get(), .scratch_bytes = sc_bytes,
                 .out = d_out_all.get(), .shape = shape, .sms = ctx.facts.sms},
                ctx.stream.get());
            ctx.sync();
            const auto got_all = bf16_download(d_out_all);
            char label[96];
            std::snprintf(label, sizeof(label),
                          "gqa_paged_seal_hetero_c4_boundary_invariance[%s,rows=%d]",
                          kv::name_of(fmt).data(), total_rows);
            ok &= OracleCheck{label, 0.0, 0.0, 0.0}(got_all, ref_all);
        }

        // Adversarial 3: wide M=128 at pos0=368 with poisoned unsealed cache blocks bi>=11.
        {
            constexpr int k_pos0 = 368;
            constexpr int k_wide = 128;
            constexpr int k_pages = 36;
            std::vector<int32_t> h_bt(k_pages);
            for (int p = 0; p < k_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_pages - 1 - p;
            DeviceArray<int32_t> d_bt(h_bt);
            const auto hk = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + k_wide) * kv_tok_elems, 0.35);
            const auto hv = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + k_wide) * kv_tok_elems, 0.35);
            const auto hq = randn_bf16(rng, static_cast<std::size_t>(k_wide) * q_tok_elems, 0.35);
            const auto hg = randn_bf16(rng, static_cast<std::size_t>(k_wide) * q_tok_elems, 0.35);
            DeviceArray<uint16_t> d_k(to_bf16(hk)), d_v(to_bf16(hv)), d_q(to_bf16(hq)), d_g(to_bf16(hg));

            auto run_wide = [&](uint8_t poison_byte) {
                DeviceArray<uint8_t> d_kc(k_pages * k_page_bytes), d_vc(k_pages * v_page_bytes),
                    d_ac(k_pages * aux_page_bytes);
                d_kc.poison(poison_byte, ctx.stream.get());
                d_vc.poison(poison_byte, ctx.stream.get());
                d_ac.poison(poison_byte, ctx.stream.get());
                DeviceArray<uint8_t> d_ks(sink_bytes), d_vs(sink_bytes), d_kw(win_bytes), d_vw(win_bytes);
                d_ks.zero(); d_vs.zero(); d_kw.zero(); d_vw.zero();
                attn::gqa_pack_kv_paged(
                    {.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = k_pos0, .pos0 = 0,
                     .block_table = d_bt.get(), .max_pages = k_pages, .k_cache = d_kc.get(),
                     .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink = d_ks.get(), .v_sink = d_vs.get(), .k_win = d_kw.get(),
                     .v_win = d_vw.get(), .shape = shape},
                    ctx.stream.get());
                DeviceArray<SlotInput> d_sl(std::vector<SlotInput>{
                    {.slot_id = 0, .token_id = 1, .seq_tokens = k_pos0, .new_page_id = -1,
                     .new_logical_page = -1, .draft_tokens = k_wide - 1, .offset_rows = 0}});
                DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_wide) * 2 * kv_tok_elems);
                DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_wide) * q_tok_elems);
                const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(k_wide, shape);
                DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_bytes, 256u));
                attn::gqa_pack_kv_slots(
                    {.format = fmt, .k = d_k.get() + static_cast<std::size_t>(k_pos0) * kv_tok_elems,
                     .v = d_v.get() + static_cast<std::size_t>(k_pos0) * kv_tok_elems,
                     .slots_dev = d_sl.get(), .bucket_slots = 1, .max_rows = k_wide,
                     .block_tables = d_bt.get(), .max_pages_per_slot = k_pages,
                     .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                     .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                     .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                     .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                     .seal_kv_stash = d_stash.get(), .shape = shape},
                    ctx.stream.get());
                attn::gqa_decode_paged(
                    {.q = d_q.get(), .gate = d_g.get(), .gate_head_stride = k_d,
                     .gate_row_stride = k_q_heads * k_d, .format = fmt, .k_cache = d_kc.get(),
                     .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                     .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                     .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                     .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                     .seal_kv_stash = d_stash.get(), .block_tables = d_bt.get(),
                     .max_pages_per_slot = k_pages, .slots_dev = d_sl.get(), .bucket_slots = 1,
                     .max_rows = k_wide, .read_only_verify = true, .scale = scale,
                     .scratch = d_sc.get(), .scratch_bytes = sc_bytes, .out = d_out.get(),
                     .shape = shape, .sms = ctx.facts.sms},
                    ctx.stream.get());
                ctx.sync();
                return bf16_download(d_out);
            };
            const auto out_zero = run_wide(0x00);
            const auto out_poison = run_wide(0x7F);
            bool all_finite = true;
            for (float v : out_poison) all_finite &= std::isfinite(v);
            SEPPIA_TEST_CHECK(all_finite);
            const std::vector<double> ref_zero(out_zero.begin(), out_zero.end());
            char label[96];
            std::snprintf(label, sizeof(label),
                          "gqa_paged_seal_wide128_poison_invariance[%s,pos0=%d,M=%d]",
                          kv::name_of(fmt).data(), k_pos0, k_wide);
            ok &= OracleCheck{label, 0.0, 0.0, 0.0}(out_poison, ref_zero);
        }

        // Adversarial 4: prefill(384) -> poison bi>=12 -> 2x solo gqa_seal_step (pos0=386) -> wide M=48.
        if (!fast) {
            constexpr int k_pre = 384;
            constexpr int k_solo = 2;
            constexpr int k_pos0 = k_pre + k_solo;
            constexpr int k_wide = 48;
            constexpr int k_pages = 32;
            std::vector<int32_t> h_bt(k_pages);
            for (int p = 0; p < k_pages; ++p) h_bt[static_cast<std::size_t>(p)] = p;
            DeviceArray<int32_t> d_bt(h_bt);
            const auto hk = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + k_wide) * kv_tok_elems, 0.35);
            const auto hv = randn_bf16(rng, static_cast<std::size_t>(k_pos0 + k_wide) * kv_tok_elems, 0.35);
            const auto hq = randn_bf16(rng, static_cast<std::size_t>(k_wide) * q_tok_elems, 0.35);
            const auto hg = randn_bf16(rng, static_cast<std::size_t>(k_wide) * q_tok_elems, 0.35);
            DeviceArray<uint16_t> d_k(to_bf16(hk)), d_v(to_bf16(hv)), d_q(to_bf16(hq)), d_g(to_bf16(hg));

            auto run_handoff = [&](uint8_t poison_byte) {
                DeviceArray<uint8_t> d_kc(k_pages * k_page_bytes), d_vc(k_pages * v_page_bytes),
                    d_ac(k_pages * aux_page_bytes);
                d_kc.poison(poison_byte, ctx.stream.get());
                d_vc.poison(poison_byte, ctx.stream.get());
                d_ac.poison(poison_byte, ctx.stream.get());
                DeviceArray<uint8_t> d_ks(sink_bytes), d_vs(sink_bytes), d_kw(win_bytes), d_vw(win_bytes);
                d_ks.zero(); d_vs.zero(); d_kw.zero(); d_vw.zero();
                attn::gqa_pack_kv(
                    {.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = k_pre, .pos0 = 0,
                     .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                     .k_sink = d_ks.get(), .v_sink = d_vs.get(), .k_win = d_kw.get(),
                     .v_win = d_vw.get(), .block_table = d_bt.get(), .max_pages = k_pages,
                     .shape = shape},
                    ctx.stream.get());
                DeviceArray<int64_t> d_pos(1);
                for (int s = 0; s < k_solo; ++s) {
                    const int64_t p = k_pre + s;
                    d_pos.upload(std::vector<int64_t>{p});
                    attn::gqa_pack_kv(
                        {.format = fmt,
                         .k = d_k.get() + static_cast<std::size_t>(p) * kv_tok_elems,
                         .v = d_v.get() + static_cast<std::size_t>(p) * kv_tok_elems,
                         .tokens = 1, .pos0 = p, .pos_dev = d_pos.get(),
                         .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                         .k_sink = d_ks.get(), .v_sink = d_vs.get(), .k_win = d_kw.get(),
                         .v_win = d_vw.get(), .block_table = d_bt.get(), .max_pages = k_pages,
                         .shape = shape},
                        ctx.stream.get());
                    attn::GqaSealStep ss{};
                    ss.format = fmt; ss.pos = d_pos.get(); ss.m = 1; ss.layers = 1;
                    ss.block_table = d_bt.get(); ss.max_pages = k_pages; ss.shape = shape;
                    ss.k_cache[0] = d_kc.get(); ss.v_cache[0] = d_vc.get(); ss.aux_cache[0] = d_ac.get();
                    ss.k_win[0] = d_kw.get(); ss.v_win[0] = d_vw.get();
                    attn::gqa_seal_step(ss, ctx.stream.get());
                    ctx.sync();
                }
                DeviceArray<SlotInput> d_sl(std::vector<SlotInput>{
                    {.slot_id = 0, .token_id = 1, .seq_tokens = k_pos0, .new_page_id = -1,
                     .new_logical_page = -1, .draft_tokens = k_wide - 1, .offset_rows = 0}});
                DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_wide) * 2 * kv_tok_elems);
                DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_wide) * q_tok_elems);
                const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(k_wide, shape);
                DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_bytes, 256u));
                attn::gqa_pack_kv_slots(
                    {.format = fmt, .k = d_k.get() + static_cast<std::size_t>(k_pos0) * kv_tok_elems,
                     .v = d_v.get() + static_cast<std::size_t>(k_pos0) * kv_tok_elems,
                     .slots_dev = d_sl.get(), .bucket_slots = 1, .max_rows = k_wide,
                     .block_tables = d_bt.get(), .max_pages_per_slot = k_pages,
                     .k_cache = d_kc.get(), .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                     .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                     .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                     .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                     .seal_kv_stash = d_stash.get(), .shape = shape},
                    ctx.stream.get());
                attn::gqa_decode_paged(
                    {.q = d_q.get(), .gate = d_g.get(), .gate_head_stride = k_d,
                     .gate_row_stride = k_q_heads * k_d, .format = fmt, .k_cache = d_kc.get(),
                     .v_cache = d_vc.get(), .aux_cache = d_ac.get(),
                     .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                     .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                     .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                     .k_sink_base = d_ks.get(), .v_sink_base = d_vs.get(),
                     .sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes),
                     .k_win_base = d_kw.get(), .v_win_base = d_vw.get(),
                     .win_slot_stride_bytes = static_cast<int64_t>(win_bytes),
                     .seal_kv_stash = d_stash.get(), .block_tables = d_bt.get(),
                     .max_pages_per_slot = k_pages, .slots_dev = d_sl.get(), .bucket_slots = 1,
                     .max_rows = k_wide, .read_only_verify = true, .scale = scale,
                     .scratch = d_sc.get(), .scratch_bytes = sc_bytes, .out = d_out.get(),
                     .shape = shape, .sms = ctx.facts.sms},
                    ctx.stream.get());
                ctx.sync();
                return bf16_download(d_out);
            };
            const auto out_zero = run_handoff(0x00);
            const auto out_poison = run_handoff(0x7F);
            bool all_finite = true;
            for (float v : out_poison) all_finite &= std::isfinite(v);
            SEPPIA_TEST_CHECK(all_finite);
            const std::vector<double> ref_zero(out_zero.begin(), out_zero.end());
            char label[96];
            std::snprintf(label, sizeof(label),
                          "gqa_paged_seal_solo_to_wide_poison_invariance[%s,pos0=%d,M=%d]",
                          kv::name_of(fmt).data(), k_pos0, k_wide);
            ok &= OracleCheck{label, 0.0, 0.0, 0.0}(out_poison, ref_zero);
        }
    }
    return ok;
}

bool test_inkling2_decode_paged_splitk_parity_and_safety(GpuContext& ctx, Rng& rng, bool fast) {
    const bool under_san =
        seppia::env::flag("SEPPIA_UNDER_SANITIZER").value_or(false) || fast;
    bool ok = true;

    {
        constexpr int k_hq = attn::k_hq;
        constexpr int k_hkv = attn::k_hkv;
        constexpr int k_d = attn::k_d;
        constexpr int k_kv_dim = k_hkv * k_d;
        constexpr int k_q_dim = k_hq * k_d;
        constexpr int k_page_tokens = 16;

        const auto h_q_scale = randn(rng, static_cast<std::size_t>(k_q_dim), 0.25);
        const auto h_r_scale = randn(rng, static_cast<std::size_t>(k_hq * attn::k_rel_dim), 0.25);
        const auto h_rel_proj =
            randn(rng, static_cast<std::size_t>(attn::k_rel_dim * attn::k_rel_extent), 0.15);
        const auto h_kc_w = randn(rng, static_cast<std::size_t>(4 * k_kv_dim), 0.2);
        const auto h_vc_w = randn(rng, static_cast<std::size_t>(4 * k_kv_dim), 0.2);
        const DeviceArray<float> d_q_scale(h_q_scale), d_r_scale(h_r_scale),
            d_rel_proj(h_rel_proj), d_kc_w(h_kc_w), d_vc_w(h_vc_w);

        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        const std::size_t sink_slot_elems =
            static_cast<std::size_t>(k_hkv) * kv::k_seal_sink_tokens * k_d;
        const std::size_t win_slot_elems =
            static_cast<std::size_t>(k_hkv) * kv::k_seal_ring_tokens * k_d;

        auto make_base_dp = [&](kv::Format fmt, int bucket_slots, int max_rows,
                                const float* proj_dev, const SlotInput* slots_dev, float* ck_dev,
                                float* cv_dev, void* kc_dev, void* vc_dev, void* ac_dev,
                                void* ks_dev, void* vs_dev, void* kw_dev, void* vw_dev,
                                const int32_t* bt_dev, int max_pages_per_slot, void* out_dev) {
            const std::size_t k_pb = kv::k_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t v_pb = kv::v_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t a_pb = kv::aux_bytes(fmt, k_page_tokens, kv_cfg);
            const bool is_sealed = kv::is_sealed(fmt);
            attn::DecodePaged dp{};
            dp.proj = proj_dev;
            dp.slots_dev = slots_dev;
            dp.bucket_slots = bucket_slots;
            dp.max_rows = max_rows;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_kc_w.get();
            dp.v_conv = d_vc_w.get();
            dp.conv_k_state_base = ck_dev;
            dp.conv_v_state_base = cv_dev;
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.k_cache = kc_dev;
            dp.v_cache = vc_dev;
            dp.aux_cache = a_pb > 0 ? ac_dev : nullptr;
            dp.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            dp.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            dp.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            dp.k_sink_base = is_sealed ? ks_dev : nullptr;
            dp.v_sink_base = is_sealed ? vs_dev : nullptr;
            dp.sink_slot_stride_bytes =
                is_sealed ? static_cast<int64_t>(sink_slot_elems * sizeof(uint16_t)) : 0;
            dp.k_win_base = is_sealed ? kw_dev : nullptr;
            dp.v_win_base = is_sealed ? vw_dev : nullptr;
            dp.win_slot_stride_bytes =
                is_sealed ? static_cast<int64_t>(win_slot_elems * sizeof(uint16_t)) : 0;
            dp.block_tables = bt_dev;
            dp.max_pages_per_slot = max_pages_per_slot;
            dp.format = fmt;
            dp.window = 0;
            dp.log_scaling = true;
            dp.out = out_dev;
            return dp;
        };

        auto run_case = [&](kv::Format fmt, int bucket_slots, int max_rows,
                            const std::vector<SlotInput>& h_slots, bool read_only_verify,
                            const gpu::Paths& paths_in, const char* tag) -> bool {
            int max_slot_id = 0;
            int max_tok_needed = 1;
            int max_pos0 = 0;
            for (const SlotInput& s : h_slots) {
                if (s.slot_id < 0) continue;
                max_slot_id = std::max(max_slot_id, s.slot_id);
                const int n_r = std::min(1 + std::max(0, s.draft_tokens), max_rows - s.offset_rows);
                max_tok_needed = std::max(max_tok_needed, s.seq_tokens + std::max(n_r, 1));
                max_pos0 = std::max(max_pos0, s.seq_tokens);
            }
            const int n_slots = max_slot_id + 1;
            const int pages_per_slot = math::ceil_div(max_tok_needed + k_page_tokens, k_page_tokens);
            const int total_pages = n_slots * pages_per_slot;
            const std::size_t k_pb = kv::k_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t v_pb = kv::v_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t a_pb = kv::aux_bytes(fmt, k_page_tokens, kv_cfg);
            const bool is_sealed = kv::is_sealed(fmt);

            std::vector<int32_t> h_bt(static_cast<std::size_t>(total_pages), -1);
            for (int s = 0; s < n_slots; ++s) {
                for (int p = 0; p < pages_per_slot; ++p) {
                    h_bt[static_cast<std::size_t>(s * pages_per_slot + p)] =
                        total_pages - 1 - (s * pages_per_slot + p);
                }
            }
            const DeviceArray<int32_t> d_bt(h_bt);
            const DeviceArray<SlotInput> d_slots(h_slots);

            const auto h_proj =
                randn(rng, static_cast<std::size_t>(max_rows) * attn::k_proj_cols_full, 0.25);
            const auto h_ck0 = randn(rng, static_cast<std::size_t>(n_slots * 3 * k_kv_dim), 0.25);
            const auto h_cv0 = randn(rng, static_cast<std::size_t>(n_slots * 3 * k_kv_dim), 0.25);
            const DeviceArray<float> d_proj(h_proj);

            DeviceArray<uint8_t> d_kc_ref(static_cast<std::size_t>(total_pages) * k_pb);
            DeviceArray<uint8_t> d_vc_ref(static_cast<std::size_t>(total_pages) * v_pb);
            DeviceArray<uint8_t> d_ac_ref(
                std::max<std::size_t>(static_cast<std::size_t>(total_pages) * a_pb, 256u));
            DeviceArray<uint16_t> d_ks_ref(
                is_sealed ? static_cast<std::size_t>(n_slots) * sink_slot_elems : 1u);
            DeviceArray<uint16_t> d_vs_ref(
                is_sealed ? static_cast<std::size_t>(n_slots) * sink_slot_elems : 1u);
            DeviceArray<uint16_t> d_kw_ref(
                is_sealed ? static_cast<std::size_t>(n_slots) * win_slot_elems : 1u);
            DeviceArray<uint16_t> d_vw_ref(
                is_sealed ? static_cast<std::size_t>(n_slots) * win_slot_elems : 1u);
            d_kc_ref.zero(ctx.stream.get());
            d_vc_ref.zero(ctx.stream.get());
            d_ac_ref.zero(ctx.stream.get());
            d_ks_ref.zero(ctx.stream.get());
            d_vs_ref.zero(ctx.stream.get());
            d_kw_ref.zero(ctx.stream.get());
            d_vw_ref.zero(ctx.stream.get());

            const auto h_k_pre =
                randn_bf16(rng, static_cast<std::size_t>(std::max(1, max_pos0)) * k_kv_dim, 0.35);
            const auto h_v_pre =
                randn_bf16(rng, static_cast<std::size_t>(std::max(1, max_pos0)) * k_kv_dim, 0.35);
            const DeviceArray<uint16_t> d_k_pre(to_bf16(h_k_pre));
            const DeviceArray<uint16_t> d_v_pre(to_bf16(h_v_pre));
            for (const SlotInput& s : h_slots) {
                if (s.slot_id < 0 || s.seq_tokens <= 0) continue;
                attn::PackKvPaged pkp{};
                pkp.format = fmt;
                pkp.k = d_k_pre.get();
                pkp.v = d_v_pre.get();
                pkp.tokens = s.seq_tokens;
                pkp.pos0 = 0;
                pkp.block_table = d_bt.get() + s.slot_id * pages_per_slot;
                pkp.max_pages = pages_per_slot;
                pkp.k_cache = d_kc_ref.get();
                pkp.v_cache = d_vc_ref.get();
                pkp.aux_cache = a_pb > 0 ? d_ac_ref.get() : nullptr;
                pkp.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                pkp.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                pkp.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                pkp.k_sink = is_sealed ? (d_ks_ref.get() +
                                          static_cast<std::size_t>(s.slot_id) * sink_slot_elems)
                                       : nullptr;
                pkp.v_sink = is_sealed ? (d_vs_ref.get() +
                                          static_cast<std::size_t>(s.slot_id) * sink_slot_elems)
                                       : nullptr;
                pkp.k_win = is_sealed ? (d_kw_ref.get() +
                                         static_cast<std::size_t>(s.slot_id) * win_slot_elems)
                                      : nullptr;
                pkp.v_win = is_sealed ? (d_vw_ref.get() +
                                         static_cast<std::size_t>(s.slot_id) * win_slot_elems)
                                      : nullptr;
                attn::pack_kv_paged(pkp, ctx.stream.get());
            }
            ctx.sync();

            const auto kc_snap = d_kc_ref.download();
            const auto vc_snap = d_vc_ref.download();
            const auto ks_snap = d_ks_ref.download();
            const auto vs_snap = d_vs_ref.download();
            const auto kw_snap = d_kw_ref.download();
            const auto vw_snap = d_vw_ref.download();

            DeviceArray<uint8_t> d_kc_sk(kc_snap), d_vc_sk(vc_snap), d_ac_sk(d_ac_ref.download());
            DeviceArray<uint16_t> d_ks_sk(ks_snap), d_vs_sk(vs_snap);
            DeviceArray<uint16_t> d_kw_sk(kw_snap), d_vw_sk(vw_snap);
            DeviceArray<float> d_ck_ref(h_ck0), d_cv_ref(h_cv0), d_ck_sk(h_ck0), d_cv_sk(h_cv0);

            DeviceArray<uint16_t> d_kv_st_ref(static_cast<std::size_t>(max_rows) * 2 * k_kv_dim);
            DeviceArray<uint16_t> d_kv_st_sk(static_cast<std::size_t>(max_rows) * 2 * k_kv_dim);
            DeviceArray<float> d_ck_st_ref(static_cast<std::size_t>(max_rows) * k_kv_dim);
            DeviceArray<float> d_ck_st_sk(static_cast<std::size_t>(max_rows) * k_kv_dim);
            DeviceArray<float> d_cv_st_ref(static_cast<std::size_t>(max_rows) * k_kv_dim);
            DeviceArray<float> d_cv_st_sk(static_cast<std::size_t>(max_rows) * k_kv_dim);
            DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(max_rows) * k_q_dim);
            DeviceArray<uint16_t> d_out_sk(static_cast<std::size_t>(max_rows) * k_q_dim);

            d_kv_st_ref.poison(0xFF, ctx.stream.get());
            d_kv_st_sk.poison(0xFF, ctx.stream.get());
            d_ck_st_ref.poison(0xFF, ctx.stream.get());
            d_ck_st_sk.poison(0xFF, ctx.stream.get());
            d_cv_st_ref.poison(0xFF, ctx.stream.get());
            d_cv_st_sk.poison(0xFF, ctx.stream.get());
            d_out_ref.poison(0xFF, ctx.stream.get());
            d_out_sk.poison(0xFF, ctx.stream.get());

            const std::size_t sc_bytes =
                attn::decode_paged_scratch_bytes_for(bucket_slots, max_rows, ctx.facts.sms, 0);
            DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(sc_bytes, 256u));
            d_scratch.poison(0xFF, ctx.stream.get());

            attn::DecodePaged dp_ref = make_base_dp(
                fmt, bucket_slots, max_rows, d_proj.get(), d_slots.get(), d_ck_ref.get(),
                d_cv_ref.get(), d_kc_ref.get(), d_vc_ref.get(), d_ac_ref.get(), d_ks_ref.get(),
                d_vs_ref.get(), d_kw_ref.get(), d_vw_ref.get(), d_bt.get(), pages_per_slot,
                d_out_ref.get());
            dp_ref.kv_stash = d_kv_st_ref.get();
            dp_ref.conv_k_stash = d_ck_st_ref.get();
            dp_ref.conv_v_stash = d_cv_st_ref.get();
            dp_ref.read_only_verify = read_only_verify;
            attn::decode_paged(dp_ref, ctx.facts, paths_in, ctx.stream.get());

            attn::DecodePaged dp_sk = make_base_dp(
                fmt, bucket_slots, max_rows, d_proj.get(), d_slots.get(), d_ck_sk.get(),
                d_cv_sk.get(), d_kc_sk.get(), d_vc_sk.get(), d_ac_sk.get(), d_ks_sk.get(),
                d_vs_sk.get(), d_kw_sk.get(), d_vw_sk.get(), d_bt.get(), pages_per_slot,
                d_out_sk.get());
            dp_sk.kv_stash = d_kv_st_sk.get();
            dp_sk.conv_k_stash = d_ck_st_sk.get();
            dp_sk.conv_v_stash = d_cv_st_sk.get();
            dp_sk.read_only_verify = read_only_verify;
            dp_sk.scratch = d_scratch.get();
            dp_sk.scratch_bytes = sc_bytes;
            attn::decode_paged(dp_sk, ctx.facts, paths_in, ctx.stream.get());
            ctx.sync();

            const int planned =
                attn::plan_decode_paged_splits(bucket_slots, max_rows, ctx.facts.sms, 0);
            int max_eff = 1;
            for (const SlotInput& s : h_slots) {
                if (s.slot_id < 0) continue;
                max_eff = std::max(
                    max_eff, attn::plan_decode_paged_active_splits(s.seq_tokens, planned).eff_splits);
            }

            const auto out_ref = bf16_download(d_out_ref);
            const auto out_sk = bf16_download(d_out_sk);
            bool pass = true;
            for (const SlotInput& s : h_slots) {
                if (s.slot_id < 0) continue;
                const int n_r =
                    std::min(1 + std::max(0, s.draft_tokens), max_rows - s.offset_rows);
                const std::size_t off = static_cast<std::size_t>(s.offset_rows) * k_q_dim;
                const std::size_t cnt = static_cast<std::size_t>(n_r) * k_q_dim;
                std::vector<float> got_s(out_sk.begin() + static_cast<std::ptrdiff_t>(off),
                                         out_sk.begin() + static_cast<std::ptrdiff_t>(off + cnt));
                std::vector<double> ref_s(cnt);
                for (std::size_t i = 0; i < cnt; ++i) {
                    pass &= std::isfinite(got_s[i]);
                    ref_s[i] = static_cast<double>(out_ref[off + i]);
                }
                const double rel_tol = (max_eff <= 1) ? 1e-3 : 2e-3;
                const double abs_tol = (max_eff <= 1) ? 5e-3 : 1e-2;
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "decode_paged_splitk[%s,%s,slot=%d,pos0=%d]",
                              kv::name_of(fmt).data(), tag, s.slot_id, s.seq_tokens);
                pass &= OracleCheck{lbl, rel_tol, abs_tol, 0.0}(got_s, ref_s);
            }

            auto eq_vec = [](const auto& a, const auto& b) {
                return a.size() == b.size() &&
                       std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
            };
            const auto kc_sk_h = d_kc_sk.download();
            const auto vc_sk_h = d_vc_sk.download();
            const auto ks_sk_h = d_ks_sk.download();
            const auto vs_sk_h = d_vs_sk.download();
            const auto kw_sk_h = d_kw_sk.download();
            const auto vw_sk_h = d_vw_sk.download();
            const auto ck_sk_h = d_ck_sk.download();
            const auto cv_sk_h = d_cv_sk.download();

            pass &= eq_vec(kc_sk_h, d_kc_ref.download());
            pass &= eq_vec(vc_sk_h, d_vc_ref.download());
            if (is_sealed) {
                pass &= eq_vec(ks_sk_h, d_ks_ref.download());
                pass &= eq_vec(vs_sk_h, d_vs_ref.download());
                pass &= eq_vec(kw_sk_h, d_kw_ref.download());
                pass &= eq_vec(vw_sk_h, d_vw_ref.download());
            }
            pass &= eq_vec(ck_sk_h, d_ck_ref.download());
            pass &= eq_vec(cv_sk_h, d_cv_ref.download());
            pass &= eq_vec(d_kv_st_sk.download(), d_kv_st_ref.download());
            pass &= eq_vec(d_ck_st_sk.download(), d_ck_st_ref.download());
            pass &= eq_vec(d_cv_st_sk.download(), d_cv_st_ref.download());
            if (read_only_verify) {
                pass &= eq_vec(kc_sk_h, kc_snap);
                pass &= eq_vec(vc_sk_h, vc_snap);
                if (is_sealed) {
                    pass &= eq_vec(ks_sk_h, ks_snap);
                    pass &= eq_vec(vs_sk_h, vs_snap);
                    pass &= eq_vec(kw_sk_h, kw_snap);
                    pass &= eq_vec(vw_sk_h, vw_snap);
                }
                pass &= eq_vec(ck_sk_h, h_ck0);
                pass &= eq_vec(cv_sk_h, h_cv0);
            }
            if (!pass) {
                std::printf("FAIL decode_paged_splitk[%s,%s,ro=%d]\n", kv::name_of(fmt).data(),
                            tag, read_only_verify ? 1 : 0);
            }
            return pass;
        };

        {
            perf::state().reset();
            const std::vector<SlotInput> s1 = {
                {.slot_id = 0, .seq_tokens = 32, .draft_tokens = 0, .offset_rows = 0}};
            const std::size_t k_pb = kv::k_bytes(kv::Format::bf16, k_page_tokens, kv_cfg);
            const std::size_t v_pb = kv::v_bytes(kv::Format::bf16, k_page_tokens, kv_cfg);
            const DeviceArray<float> d_proj(randn(rng, attn::k_proj_cols_full, 0.25));
            const DeviceArray<SlotInput> d_sl(s1);
            const DeviceArray<int32_t> d_bt(std::vector<int32_t>{0, 1, 2, 3});
            DeviceArray<float> d_ck(randn(rng, 3 * k_kv_dim, 0.2)),
                d_cv(randn(rng, 3 * k_kv_dim, 0.2));
            DeviceArray<uint8_t> d_kc(4 * k_pb), d_vc(4 * v_pb);
            d_kc.zero(ctx.stream.get());
            d_vc.zero(ctx.stream.get());
            DeviceArray<uint16_t> d_out(k_q_dim);
            attn::DecodePaged dp =
                make_base_dp(kv::Format::bf16, 1, 1, d_proj.get(), d_sl.get(), d_ck.get(),
                             d_cv.get(), d_kc.get(), d_vc.get(), nullptr, nullptr, nullptr, nullptr,
                             nullptr, d_bt.get(), 4, d_out.get());
            const int planned1 = attn::plan_decode_paged_splits(1, 1, ctx.facts.sms, 0);
            attn::decode_paged(dp, ctx.facts, ctx.paths, ctx.stream.get());
            attn::decode_paged(dp, ctx.facts, ctx.paths, ctx.stream.get());
            const std::size_t sc_b = attn::decode_paged_scratch_bytes_for(1, 1, ctx.facts.sms, 0);
            DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_b, 256u));
            dp.scratch = d_sc.get();
            dp.scratch_bytes = sc_b;
            attn::decode_paged(dp, ctx.facts, ctx.paths, ctx.stream.get());
            {
                DeviceArray<uint16_t> d_k1(k_kv_dim), d_v1(k_kv_dim);
                d_k1.zero(ctx.stream.get());
                d_v1.zero(ctx.stream.get());
                attn::PackKvPaged pkp{};
                pkp.k = d_k1.get();
                pkp.v = d_v1.get();
                pkp.k_cache = d_kc.get();
                pkp.v_cache = d_vc.get();
                pkp.block_table = d_bt.get();
                pkp.max_pages = 4;
                pkp.tokens = 1;
                pkp.pos0 = 0;
                pkp.format = kv::Format::bf16;
                pkp.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                pkp.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                attn::pack_kv_paged(pkp, ctx.stream.get());
            }
            ctx.sync();
            const std::size_t want_notes = (planned1 > 1) ? 1u : 0u;
            const std::size_t got_notes = perf_note_count("decode_paged_no_scratch");
            const bool latch_ok = (got_notes == want_notes);
            std::printf("%s decode_paged_no_scratch atomic latch (notes=%zu want=%zu)\n",
                        latch_ok ? "PASS" : "FAIL", got_notes, want_notes);
            ok &= latch_ok;
        }

        VramScope vram;
        {
        const std::vector<kv::Format> test_fmts =
            under_san
                ? std::vector<kv::Format>{kv::Format::fp8, kv::Format::int8, kv::Format::seal4}
                : std::vector<kv::Format>{kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                                          kv::Format::seal4, kv::Format::seal42, kv::Format::seal3,
                                          kv::Format::seal2};

        const std::vector<int> b1_full = {0,   1,   15,  16,  17,  37,  63,  64,  127,
                                          128, 129, 366, 367, 368, 512, 517, 4096};

        for (kv::Format fmt : test_fmts) {
            const std::vector<int> fmt_b1_pos =
                under_san ? (kv::is_sealed(fmt) ? std::vector<int>{37} : std::vector<int>{37, 144})
                          : b1_full;
            for (int pos0 : fmt_b1_pos) {
                const std::vector<SlotInput> s1 = {
                    {.slot_id = 0, .seq_tokens = pos0, .draft_tokens = 0, .offset_rows = 0}};
                ok &= run_case(fmt, 1, 1, s1, false, ctx.paths, "b1");
            }
            if (!under_san &&
                (fmt == kv::Format::bf16 || fmt == kv::Format::fp8 || fmt == kv::Format::int8 ||
                 fmt == kv::Format::seal4)) {
                const std::vector<SlotInput> s_long = {
                    {.slot_id = 0, .seq_tokens = 25800, .draft_tokens = 0, .offset_rows = 0}};
                ok &= run_case(fmt, 1, 1, s_long, false, ctx.paths, "b1_25800");
            }
            const int mix_pos = under_san ? (kv::is_sealed(fmt) ? 400 : 144) : 517;
            const std::vector<SlotInput> s_mix3 = {
                {.slot_id = 0, .seq_tokens = 15, .draft_tokens = 3, .offset_rows = 0},
                {.slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = 0},
                {.slot_id = 2, .seq_tokens = mix_pos, .draft_tokens = 3, .offset_rows = 4},
            };
            ok &= run_case(fmt, 3, 8, s_mix3, false, ctx.paths, "b3_mix");
            if (fmt == kv::Format::seal4) {
                const std::vector<SlotInput> s_sink = {
                    {.slot_id = 0, .seq_tokens = 127, .draft_tokens = 3, .offset_rows = 0}};
                ok &= run_case(fmt, 1, 4, s_sink, false, ctx.paths, "seal_sink_win");
            }
            if (!under_san &&
                (fmt == kv::Format::bf16 || fmt == kv::Format::fp8 || kv::is_low_bit(fmt) ||
                 fmt == kv::Format::seal4)) {
                const std::vector<SlotInput> s20 = {
                    {.slot_id = 0, .seq_tokens = 15, .draft_tokens = 19, .offset_rows = 0}};
                ok &= run_case(fmt, 1, 20, s20, false, ctx.paths, "r20_cross");
            }
        }

        {
            constexpr int k_win = attn::k_window;
            const std::size_t ring_elems = static_cast<std::size_t>(k_win) * k_kv_dim;
            const auto h_proj_s = randn(rng, attn::k_proj_cols_sliding, 0.25);
            const auto h_ck0 = randn(rng, 3 * k_kv_dim, 0.2);
            const auto h_cv0 = randn(rng, 3 * k_kv_dim, 0.2);
            std::vector<uint16_t> h_kr(ring_elems, 0), h_vr(ring_elems, 0);
            std::vector<int64_t> h_kpos(k_win, -1);
            for (int t = 0; t < 64; ++t) {
                h_kpos[static_cast<std::size_t>(t)] = t;
                for (int d = 0; d < k_kv_dim; ++d) {
                    h_kr[static_cast<std::size_t>(t) * k_kv_dim + static_cast<std::size_t>(d)] =
                        f32_to_bf16(rng.uniform(-0.3f, 0.3f));
                    h_vr[static_cast<std::size_t>(t) * k_kv_dim + static_cast<std::size_t>(d)] =
                        f32_to_bf16(rng.uniform(-0.3f, 0.3f));
                }
            }
            const DeviceArray<float> d_proj_s(h_proj_s);
            const DeviceArray<SlotInput> d_sl(std::vector<SlotInput>{
                {.slot_id = 0, .seq_tokens = 64, .draft_tokens = 0, .offset_rows = 0}});
            DeviceArray<float> d_ck1(h_ck0), d_cv1(h_cv0), d_ck2(h_ck0), d_cv2(h_cv0);
            DeviceArray<uint16_t> d_kr1(h_kr), d_vr1(h_vr), d_kr2(h_kr), d_vr2(h_vr);
            DeviceArray<int64_t> d_kp1(h_kpos), d_kp2(h_kpos);
            DeviceArray<uint16_t> d_o1(k_q_dim), d_o2(k_q_dim);
            DeviceArray<uint8_t> d_sc(256u);
            d_o1.poison(0xFF, ctx.stream.get());
            d_o2.poison(0xFF, ctx.stream.get());
            d_sc.poison(0xFF, ctx.stream.get());

            attn::DecodePaged dp{};
            dp.proj = d_proj_s.get();
            dp.slots_dev = d_sl.get();
            dp.bucket_slots = 1;
            dp.max_rows = 1;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_kc_w.get();
            dp.v_conv = d_vc_w.get();
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.ring_slot_stride_bytes = static_cast<int64_t>(ring_elems * sizeof(uint16_t));
            dp.format = kv::Format::bf16;
            dp.window = k_win;
            dp.log_scaling = false;

            dp.conv_k_state_base = d_ck1.get();
            dp.conv_v_state_base = d_cv1.get();
            dp.k_cache = d_kr1.get();
            dp.v_cache = d_vr1.get();
            dp.kpos_base = d_kp1.get();
            dp.out = d_o1.get();
            attn::decode_paged(dp, ctx.facts, ctx.paths, ctx.stream.get());

            dp.conv_k_state_base = d_ck2.get();
            dp.conv_v_state_base = d_cv2.get();
            dp.k_cache = d_kr2.get();
            dp.v_cache = d_vr2.get();
            dp.kpos_base = d_kp2.get();
            dp.out = d_o2.get();
            dp.scratch = d_sc.get();
            dp.scratch_bytes = d_sc.bytes();
            attn::decode_paged(dp, ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            const auto o1 = d_o1.download();
            const auto o2 = d_o2.download();
            const bool slide_eq =
                (std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(uint16_t)) == 0);
            std::printf("%s decode_paged_splitk[sliding_bf16] memcmp==0\n",
                        slide_eq ? "PASS" : "FAIL");
            ok &= slide_eq;
        }

        const std::vector<kv::Format> ro_fmts =
            under_san ? std::vector<kv::Format>{kv::Format::fp8, kv::Format::seal4}
                      : std::vector<kv::Format>{kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                                                kv::Format::seal4};
        for (kv::Format fmt : ro_fmts) {
            const int ro_hi = under_san ? 144 : 517;
            const std::vector<SlotInput> ro1 = {
                {.slot_id = 0, .seq_tokens = 127, .draft_tokens = 3, .offset_rows = 0}};
            ok &= run_case(fmt, 1, 4, ro1, true, ctx.paths, "ro_b1");
            const std::vector<SlotInput> ro4 = {
                {.slot_id = 0, .seq_tokens = 0, .draft_tokens = 1, .offset_rows = 0},
                {.slot_id = 1, .seq_tokens = 15, .draft_tokens = 1, .offset_rows = 2},
                {.slot_id = 2, .seq_tokens = 127, .draft_tokens = 1, .offset_rows = 4},
                {.slot_id = 3, .seq_tokens = ro_hi, .draft_tokens = 1, .offset_rows = 6},
            };
            ok &= run_case(fmt, 4, 8, ro4, true, ctx.paths, "ro_b4");
        }

        for (kv::Format fmt : ro_fmts) {
            const int t_pos = under_san ? 144 : 517;
            const std::vector<SlotInput> s1 = {
                {.slot_id = 0, .seq_tokens = t_pos, .draft_tokens = 0, .offset_rows = 0}};
            const int pages_per_slot = math::ceil_div(t_pos + k_page_tokens, k_page_tokens);
            const std::size_t k_pb = kv::k_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t v_pb = kv::v_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t a_pb = kv::aux_bytes(fmt, k_page_tokens, kv_cfg);
            const bool is_sealed = kv::is_sealed(fmt);
            std::vector<int32_t> h_bt(static_cast<std::size_t>(pages_per_slot));
            for (int p = 0; p < pages_per_slot; ++p) h_bt[static_cast<std::size_t>(p)] = p;
            const DeviceArray<int32_t> d_bt(h_bt);
            const DeviceArray<SlotInput> d_sl(s1);
            const DeviceArray<float> d_proj(randn(rng, attn::k_proj_cols_full, 0.25));
            const DeviceArray<float> d_ck0(randn(rng, 3 * k_kv_dim, 0.2));
            const DeviceArray<float> d_cv0(randn(rng, 3 * k_kv_dim, 0.2));
            DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(pages_per_slot) * k_pb);
            DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(pages_per_slot) * v_pb);
            DeviceArray<uint8_t> d_ac(
                std::max<std::size_t>(static_cast<std::size_t>(pages_per_slot) * a_pb, 256u));
            DeviceArray<uint16_t> d_ks(is_sealed ? sink_slot_elems : 1u);
            DeviceArray<uint16_t> d_vs(is_sealed ? sink_slot_elems : 1u);
            DeviceArray<uint16_t> d_kw(is_sealed ? win_slot_elems : 1u);
            DeviceArray<uint16_t> d_vw(is_sealed ? win_slot_elems : 1u);
            d_kc.zero(ctx.stream.get());
            d_vc.zero(ctx.stream.get());
            d_ac.zero(ctx.stream.get());
            d_ks.zero(ctx.stream.get());
            d_vs.zero(ctx.stream.get());
            d_kw.zero(ctx.stream.get());
            d_vw.zero(ctx.stream.get());
            const DeviceArray<uint16_t> d_k_pre(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(t_pos) * k_kv_dim, 0.35)));
            const DeviceArray<uint16_t> d_v_pre(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(t_pos) * k_kv_dim, 0.35)));
            attn::PackKvPaged pkp{};
            pkp.format = fmt;
            pkp.k = d_k_pre.get();
            pkp.v = d_v_pre.get();
            pkp.tokens = t_pos;
            pkp.pos0 = 0;
            pkp.block_table = d_bt.get();
            pkp.max_pages = pages_per_slot;
            pkp.k_cache = d_kc.get();
            pkp.v_cache = d_vc.get();
            pkp.aux_cache = a_pb > 0 ? d_ac.get() : nullptr;
            pkp.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            pkp.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            pkp.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            pkp.k_sink = is_sealed ? d_ks.get() : nullptr;
            pkp.v_sink = is_sealed ? d_vs.get() : nullptr;
            pkp.k_win = is_sealed ? d_kw.get() : nullptr;
            pkp.v_win = is_sealed ? d_vw.get() : nullptr;
            attn::pack_kv_paged(pkp, ctx.stream.get());

            const std::size_t sc_b = attn::decode_paged_scratch_bytes_for(1, 1, ctx.facts.sms, 0);
            DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_b, 256u));
            DeviceArray<uint16_t> d_out(k_q_dim);
            std::vector<uint16_t> baseline;
            const std::vector<std::pair<bool, bool>> toggle_pairs =
                under_san ? std::vector<std::pair<bool, bool>>{{false, false}, {true, true}}
                          : std::vector<std::pair<bool, bool>>{
                                {false, false}, {false, true}, {true, false}, {true, true}};
            for (const auto& [l2_on, pdl_on] : toggle_pairs) {
                gpu::Paths tp = ctx.paths;
                tp.l2_evict_first = l2_on;
                tp.pdl = pdl_on;
                d_sc.poison(0xFF, ctx.stream.get());
                d_out.poison(0xFF, ctx.stream.get());
                attn::DecodePaged dp = make_base_dp(
                    fmt, 1, 1, d_proj.get(), d_sl.get(),
                    const_cast<float*>(d_ck0.get()), const_cast<float*>(d_cv0.get()),
                    d_kc.get(), d_vc.get(), d_ac.get(), d_ks.get(), d_vs.get(), d_kw.get(),
                    d_vw.get(), d_bt.get(), pages_per_slot, d_out.get());
                dp.read_only_verify = true;
                dp.scratch = d_sc.get();
                dp.scratch_bytes = sc_b;
                attn::decode_paged(dp, ctx.facts, tp, ctx.stream.get());
                ctx.sync();
                const auto cur = d_out.download();
                if (baseline.empty()) {
                    baseline = cur;
                } else {
                    const bool eq = (std::memcmp(cur.data(), baseline.data(),
                                                 cur.size() * sizeof(uint16_t)) == 0);
                    ok &= eq;
                }
            }
        }

        const std::vector<kv::Format> graph_fmts =
            under_san ? std::vector<kv::Format>{kv::Format::bf16}
                      : std::vector<kv::Format>{kv::Format::bf16, kv::Format::int8,
                                                kv::Format::seal4};
        for (kv::Format fmt : graph_fmts) {
            constexpr int k_gb = 2;
            constexpr int k_gr = 4;
            const int k_pre = under_san ? 160 : 1040;
            const int pages_per_slot = math::ceil_div(k_pre + k_gr, k_page_tokens);
            const int total_pages = k_gb * pages_per_slot;
            const std::size_t k_pb = kv::k_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t v_pb = kv::v_bytes(fmt, k_page_tokens, kv_cfg);
            const std::size_t a_pb = kv::aux_bytes(fmt, k_page_tokens, kv_cfg);
            const bool is_sealed = kv::is_sealed(fmt);
            std::vector<int32_t> h_bt(static_cast<std::size_t>(total_pages));
            for (int i = 0; i < total_pages; ++i) h_bt[static_cast<std::size_t>(i)] = total_pages - 1 - i;
            const DeviceArray<int32_t> d_bt(h_bt);
            const DeviceArray<float> d_proj(
                randn(rng, static_cast<std::size_t>(k_gr) * attn::k_proj_cols_full, 0.25));
            const DeviceArray<float> d_ck(randn(rng, static_cast<std::size_t>(k_gb * 3 * k_kv_dim), 0.2));
            const DeviceArray<float> d_cv(randn(rng, static_cast<std::size_t>(k_gb * 3 * k_kv_dim), 0.2));
            DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(total_pages) * k_pb);
            DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(total_pages) * v_pb);
            DeviceArray<uint8_t> d_ac(
                std::max<std::size_t>(static_cast<std::size_t>(total_pages) * a_pb, 256u));
            DeviceArray<uint16_t> d_ks(
                is_sealed ? static_cast<std::size_t>(k_gb) * sink_slot_elems : 1u);
            DeviceArray<uint16_t> d_vs(
                is_sealed ? static_cast<std::size_t>(k_gb) * sink_slot_elems : 1u);
            DeviceArray<uint16_t> d_kw(
                is_sealed ? static_cast<std::size_t>(k_gb) * win_slot_elems : 1u);
            DeviceArray<uint16_t> d_vw(
                is_sealed ? static_cast<std::size_t>(k_gb) * win_slot_elems : 1u);
            d_kc.zero(ctx.stream.get());
            d_vc.zero(ctx.stream.get());
            d_ac.zero(ctx.stream.get());
            d_ks.zero(ctx.stream.get());
            d_vs.zero(ctx.stream.get());
            d_kw.zero(ctx.stream.get());
            d_vw.zero(ctx.stream.get());

            const DeviceArray<uint16_t> d_k_pre(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_pre) * k_kv_dim, 0.35)));
            const DeviceArray<uint16_t> d_v_pre(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_pre) * k_kv_dim, 0.35)));
            for (int s = 0; s < k_gb; ++s) {
                attn::PackKvPaged pkp{};
                pkp.format = fmt;
                pkp.k = d_k_pre.get();
                pkp.v = d_v_pre.get();
                pkp.tokens = k_pre;
                pkp.pos0 = 0;
                pkp.block_table = d_bt.get() + s * pages_per_slot;
                pkp.max_pages = pages_per_slot;
                pkp.k_cache = d_kc.get();
                pkp.v_cache = d_vc.get();
                pkp.aux_cache = a_pb > 0 ? d_ac.get() : nullptr;
                pkp.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                pkp.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                pkp.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
                pkp.k_sink = is_sealed ? (d_ks.get() + static_cast<std::size_t>(s) * sink_slot_elems)
                                       : nullptr;
                pkp.v_sink = is_sealed ? (d_vs.get() + static_cast<std::size_t>(s) * sink_slot_elems)
                                       : nullptr;
                pkp.k_win = is_sealed ? (d_kw.get() + static_cast<std::size_t>(s) * win_slot_elems)
                                      : nullptr;
                pkp.v_win = is_sealed ? (d_vw.get() + static_cast<std::size_t>(s) * win_slot_elems)
                                      : nullptr;
                attn::pack_kv_paged(pkp, ctx.stream.get());
            }

            const std::size_t sc_b =
                attn::decode_paged_scratch_bytes_for(k_gb, k_gr, ctx.facts.sms, 0);
            DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_b, 256u));
            DeviceArray<uint16_t> d_out_g(static_cast<std::size_t>(k_gr) * k_q_dim);
            DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(k_gr) * k_q_dim);
            DeviceArray<SlotInput> d_sl(k_gb);
            ctx.sync();

            attn::DecodePaged dp = make_base_dp(
                fmt, k_gb, k_gr, d_proj.get(), d_sl.get(), const_cast<float*>(d_ck.get()),
                const_cast<float*>(d_cv.get()), d_kc.get(), d_vc.get(), d_ac.get(), d_ks.get(),
                d_vs.get(), d_kw.get(), d_vw.get(), d_bt.get(), pages_per_slot, d_out_g.get());
            dp.read_only_verify = true;
            dp.scratch = d_sc.get();
            dp.scratch_bytes = sc_b;

            {
                cuda::Graph graph;
                graph.capture(ctx.stream.get(), [&] {
                    attn::decode_paged(dp, ctx.facts, ctx.paths, ctx.stream.get());
                });
                graph.instantiate(ctx.stream.get());

                const std::vector<std::pair<int, int>> seq_pairs =
                    under_san ? std::vector<std::pair<int, int>>{{0, -1}, {144, 152}}
                              : std::vector<std::pair<int, int>>{
                                    {0, -1}, {15, 64}, {517, 1033}, {15, -1}, {0, 366}};
                for (const auto& [p0, p1] : seq_pairs) {
                    std::vector<SlotInput> hs(k_gb);
                    hs[0] = {.slot_id = 0, .seq_tokens = p0, .draft_tokens = 1, .offset_rows = 0};
                    hs[1] = {.slot_id = (p1 >= 0) ? 1 : -1,
                             .seq_tokens = (p1 >= 0) ? p1 : 0,
                             .draft_tokens = 1,
                             .offset_rows = 2};
                    d_sl.upload(hs);
                    d_sc.poison(0xFF, ctx.stream.get());
                    d_out_g.poison(0xFF, ctx.stream.get());
                    graph.launch(ctx.stream.get());

                    attn::DecodePaged dp_ref = dp;
                    dp_ref.scratch = nullptr;
                    dp_ref.scratch_bytes = 0;
                    dp_ref.out = d_out_ref.get();
                    d_out_ref.poison(0xFF, ctx.stream.get());
                    attn::decode_paged(dp_ref, ctx.facts, ctx.paths, ctx.stream.get());
                    ctx.sync();

                    const auto got = bf16_download(d_out_g);
                    const auto ref = bf16_download(d_out_ref);
                    for (int s = 0; s < k_gb; ++s) {
                        if (hs[static_cast<std::size_t>(s)].slot_id < 0) continue;
                        const std::size_t off =
                            static_cast<std::size_t>(hs[static_cast<std::size_t>(s)].offset_rows) *
                            k_q_dim;
                        const std::size_t cnt = 2u * k_q_dim;
                        std::vector<float> gs(got.begin() + static_cast<std::ptrdiff_t>(off),
                                              got.begin() + static_cast<std::ptrdiff_t>(off + cnt));
                        std::vector<double> rs(cnt);
                        for (std::size_t i = 0; i < cnt; ++i) rs[i] = static_cast<double>(ref[off + i]);
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "decode_paged_graph[%s,(%d,%d),s=%d]",
                                      kv::name_of(fmt).data(), p0, p1, s);
                        ok &= OracleCheck{lbl, 2e-3, 1e-2, 0.0}(gs, rs);
                    }
                }
                graph.reset();
            }
        }

        {
            constexpr int k_max_r = 2;
            constexpr int k_guard_r = 4;
            const std::size_t k_pb = kv::k_bytes(kv::Format::bf16, k_page_tokens, kv_cfg);
            const std::size_t v_pb = kv::v_bytes(kv::Format::bf16, k_page_tokens, kv_cfg);
            const DeviceArray<float> d_proj(
                randn(rng, static_cast<std::size_t>(k_max_r) * attn::k_proj_cols_full, 0.25));
            const DeviceArray<int32_t> d_bt(std::vector<int32_t>{0, 1, 2, 3, 4, 5});
            DeviceArray<float> d_ck(randn(rng, 3 * k_kv_dim, 0.2)),
                d_cv(randn(rng, 3 * k_kv_dim, 0.2));
            DeviceArray<uint8_t> d_kc(6 * k_pb), d_vc(6 * v_pb);
            d_kc.zero(ctx.stream.get());
            d_vc.zero(ctx.stream.get());
            const DeviceArray<SlotInput> d_sl(std::vector<SlotInput>{
                {.slot_id = 0, .seq_tokens = 64, .draft_tokens = 10, .offset_rows = 1}});
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_guard_r) * k_q_dim);
            d_out.poison(0xA5, ctx.stream.get());
            const std::size_t sc_b =
                attn::decode_paged_scratch_bytes_for(1, k_max_r, ctx.facts.sms, 0);
            DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_b, 256u));
            d_sc.poison(0xFF, ctx.stream.get());

            attn::DecodePaged dp =
                make_base_dp(kv::Format::bf16, 1, k_max_r, d_proj.get(), d_sl.get(), d_ck.get(),
                             d_cv.get(), d_kc.get(), d_vc.get(), nullptr, nullptr, nullptr, nullptr,
                             nullptr, d_bt.get(), 6, d_out.get());
            dp.scratch = d_sc.get();
            dp.scratch_bytes = sc_b;
            attn::decode_paged(dp, ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();

            const auto bits = d_out.download();
            bool guard_ok = true;
            for (std::size_t i = 0; i < k_q_dim; ++i) guard_ok &= (bits[i] == 0xA5A5u);
            for (std::size_t i = k_q_dim; i < 2u * k_q_dim; ++i) {
                guard_ok &= std::isfinite(bf16_to_f32(bits[i]));
            }
            for (std::size_t i = 2u * k_q_dim; i < bits.size(); ++i) {
                guard_ok &= (bits[i] == 0xA5A5u);
            }
            std::printf("%s decode_paged OOB draft_tokens clamp + guard bytes\n",
                        guard_ok ? "PASS" : "FAIL");
            ok &= guard_ok;

            const auto base_valid = dp;
            {
                auto bad = base_valid;
                bad.bucket_slots = -1;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            {
                auto bad = base_valid;
                bad.max_rows = -1;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            {
                auto bad = base_valid;
                bad.bucket_slots = kernels::k_max_active_slots + 1;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            {
                auto bad = base_valid;
                bad.max_rows = kernels::k_max_spec_verify_rows + 1;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            {
                auto bad = base_valid;
                bad.shape.kv_heads = 4;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            {
                auto bad = base_valid;
                bad.window = attn::k_window;
                bad.format = kv::Format::fp8;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            if (sc_b > 0) {
                auto bad = base_valid;
                bad.scratch_bytes = sc_b - 1;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            {
                auto bad = base_valid;
                bad.scratch = d_sc.get() + 4;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }
            {
                auto bad = base_valid;
                bad.scratch = nullptr;
                bad.scratch_bytes = 256;
                SEPPIA_TEST_THROWS(attn::decode_paged(bad, ctx.facts, ctx.paths, ctx.stream.get()),
                                   std::exception);
            }

            d_out.poison(0x5Au, ctx.stream.get());
            {
                auto noop = base_valid;
                noop.bucket_slots = 0;
                attn::decode_paged(noop, ctx.facts, ctx.paths, ctx.stream.get());
            }
            {
                auto noop = base_valid;
                noop.max_rows = 0;
                attn::decode_paged(noop, ctx.facts, ctx.paths, ctx.stream.get());
            }
            {
                const DeviceArray<SlotInput> d_inactive(std::vector<SlotInput>{
                    {.slot_id = -1, .seq_tokens = 64, .draft_tokens = 0, .offset_rows = 0}});
                auto noop = base_valid;
                noop.slots_dev = d_inactive.get();
                attn::decode_paged(noop, ctx.facts, ctx.paths, ctx.stream.get());
            }
            ctx.sync();
            bool noop_ok = true;
            for (uint16_t b : d_out.download()) noop_ok &= (b == 0x5A5Au);
            std::printf("%s decode_paged fail-closed throws + safe no-ops\n",
                        noop_ok ? "PASS" : "FAIL");
            ok &= noop_ok;
        }
        }
        ctx.sync();
        vram.check_clean("inkling2_decode_paged_splitk_parity_and_safety");
    }

    return ok;
}

bool test_gqa_decode_split_ssot_bytes() {
    for (int sms : {82, 128, 170, 188}) {
        for (int kv_heads : {2, 4, 8}) {
            const attn::GqaShape shape{kv_heads * 4, kv_heads, attn::k_gqa_head_dim};
            for (int m : {1, 4, 8, 16, 32}) {
                const int sp = attn::plan_gqa_decode_splits(kv_heads, m, sms);
                const std::size_t expect = attn::gqa_decode_partials_bytes(m, shape, sp);
                SEPPIA_TEST_EQ(attn::gqa_decode_scratch_bytes(m, shape, sms), expect);
                SEPPIA_TEST_EQ(attn::gqa_decode_paged_scratch_bytes(m, shape, sms), expect);
                SEPPIA_TEST_CHECK(attn::gqa_decode_scratch_bytes(m, shape, 0) >= expect);
                SEPPIA_TEST_CHECK(attn::gqa_decode_paged_scratch_bytes(m, shape, 0) >= expect);
            }
        }
    }
    std::printf("PASS gqa_decode_split_ssot_bytes (sms=82,128,170,188 kv_heads=2,4,8)\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = seppia::env::flag("SEPPIA_SANITIZER_FAST").value_or(false);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    }
    return seppia::test::run("kernels_paged_attn", [fast] {
        GpuContext ctx;
        Rng rng(20261216ULL);
        bool ok = true;
        ok &= test_inkling2_decode_paged_splitk_parity_and_safety(ctx, rng, fast);
        ok &= test_patch_block_tables(ctx);
        const std::vector<kv::Format> qwen4_formats =
            fast ? std::vector<kv::Format>{kv::Format::bf16}
                 : std::vector<kv::Format>{kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                                           kv::Format::seal4, kv::Format::seal42,
                                           kv::Format::seal3, kv::Format::seal2};
        for (kv::Format fmt : qwen4_formats) {
            ok &= test_gqa_paged_decode_and_prefill(ctx, rng, fmt);
        }
        if (!fast) {
            for (kv::Format fmt :
                 {kv::Format::seal2, kv::Format::seal42, kv::Format::seal3, kv::Format::seal4}) {
                ok &= test_gqa_paged_seal_regime_sweep(ctx, rng, fmt);
                ok &= test_inkling2_paged_seal_regime_sweep(ctx, rng, fmt);
            }
            for (kv::Format fmt : qwen4_formats) {
                ok &= test_gqa_solo_paged_parity(ctx, rng, fmt);
            }
        }
        for (kv::Format fmt : qwen4_formats) {
            ok &= test_gqa_solo_vs_batch_paged_parity(ctx, rng, fmt);
        }
        ok &= test_qsa_index_select_paged_tc_parity(ctx, rng);
        ok &= test_gdn_slots_parity_and_deferred_commit(ctx, rng);
        ok &= test_inkling2_decode_paged_smem_alignment(ctx, rng);
        ok &= test_inkling2_decode_paged_multirow_and_lb_parity(ctx, rng);
        ok &= test_inkling2_decode_paged_wide_rows(ctx, rng, fast);
        for (kv::Format fmt : qwen4_formats) {
            ok &= test_gqa_paged_tree_mask_and_compact(ctx, rng, fmt);
        }
        ok &= test_gqa_paged_fp8_outliers(ctx, rng);
        ok &= test_gqa_paged_tree_64_and_compact(ctx, rng);
        ok &= test_gqa_paged_wave_r6a_dense_m_and_hetero(ctx, rng, fast);
        ok &= test_gqa_row_shared_q8_split_kv_parity(ctx, rng, fast);
        ok &= test_gqa_seal_wide_to_solo_handoff(ctx, rng, fast);
        ok &= test_inkling2_seal_paged_to_solo_handoff(ctx, rng, fast);
        ok &= test_gqa_paged_seal_spec_boundary_invariance(ctx, rng, fast);
        ok &= test_gqa_paged_fail_closed_unsupported(ctx);
        ok &= test_gqa_decode_split_ssot_bytes();
        SEPPIA_TEST_CHECK(ok);
    });
}
