#include "gguf_writer.h"
#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/l2_window.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "models/common/graph.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/kernels.h"
#include "seppia/gpu.h"
#include "seppia/weights.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <variant>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels_q4;

namespace {

bool test_step_graph_key_and_buckets(const GpuContext& ctx) {
    bool ok = true;
    constexpr std::size_t k_24g = std::size_t{24} << 30;
    constexpr std::size_t k_48g = std::size_t{48} << 30;
    ok &= (q4::pick_step_row_bucket(1, k_24g) == 1);
    ok &= (q4::pick_step_row_bucket(3, k_24g) == 4);
    ok &= (q4::pick_step_row_bucket(7, k_24g) == 8);
    ok &= (q4::pick_step_row_bucket(12, k_24g) == 16);
    ok &= (q4::pick_step_row_bucket(20, k_24g) == 20);
    ok &= (q4::pick_step_row_bucket(22, k_24g) == 24);
    ok &= (q4::pick_step_row_bucket(32, k_24g) == 32);
    ok &= (q4::pick_step_row_bucket(48, k_24g) == 48);
    ok &= (q4::pick_step_row_bucket(60, k_24g) == 64);
    ok &= (q4::pick_step_row_bucket(40, k_48g) == 48);
    ok &= (q4::pick_step_row_bucket(60, k_48g) == 64);

    ok &= (q4::pick_solo_verify_rows(0, k_24g) == 1);
    for (int m = 1; m <= q4::k_max_decode_m; ++m) {
        ok &= (q4::pick_solo_verify_rows(m, k_24g) == static_cast<uint8_t>(m));
    }
    ok &= (q4::pick_solo_verify_rows(9, k_24g) == 16);
    ok &= (q4::pick_solo_verify_rows(16, k_24g) == 16);
    ok &= (q4::pick_solo_verify_rows(20, k_24g) == 20);
    ok &= (q4::pick_solo_verify_rows(22, k_24g) == 24);
    ok &= (q4::pick_solo_verify_rows(32, k_24g) == 32);
    ok &= (q4::pick_solo_verify_rows(60, k_24g) == 64);

    model::GraphCache<q4::StepGraphKey, std::monostate, q4::k_step_graph_cache_cap> cache;
    DeviceArray<int64_t> d_pos(std::vector<int64_t>(2, 0));
    DeviceArray<q4k::SoloStepArgs> d_args(std::vector<q4k::SoloStepArgs>(1));

    const std::vector<q4::StepGraphKey> keys = {
        {1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, 0, 1},
        {1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, q4::k_step_flag_paged, 1},
        {2, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_verify_only, 0, 1},
        {3, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_verify_only, 0, 1},
        {5, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_verify_only, 0, 1},
        {6, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_verify_only, 0, 1},
        {7, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_verify_only, 0, 1},
        {8, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_drafter_mega, 0, 1},
        {8, q4::StepHeadKind::pruned_topk, q4::StepKind::solo_verify_only,
         static_cast<uint8_t>(q4::k_step_flag_cvec_steer | q4::k_step_flag_sparse_qsa), 1},
        {16, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify, q4::k_step_flag_paged, 4},
        {16, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify, q4::k_step_flag_paged, 8},
        {16, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_sparse_qsa), 4},
        {20, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_has_modifiers), 4},
        {20, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_has_modifiers |
                              q4::k_step_flag_has_bitmask),
         4},
        {48, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_draft_ctx_proj), 8},
    };
    for (const q4::StepGraphKey& k : keys) {
        const auto r0 = model::capture_or_replay(cache, k, ctx.stream.get(), [&] {
            q4k::apply_solo_step_args(d_args.get(), d_pos.get(), nullptr, 0, ctx.stream.get());
        });
        const auto r1 = model::capture_or_replay(cache, k, ctx.stream.get(), [&] {
            q4k::apply_solo_step_args(d_args.get(), d_pos.get(), nullptr, 0, ctx.stream.get());
        });
        ok &= (r0.status == model::GraphReplay::captured);
        ok &= (r1.status == model::GraphReplay::hit);
    }
    ok &= (cache.entries.size() == keys.size());
    cache.clear(ctx.stream.get());
    ok &= cache.entries.empty();
    ctx.sync();
    std::printf("%s step_graph_key_and_buckets\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_io_graph_loop(const GpuContext& ctx, bool force_fallback, bool& saw_fallback_note) {
    perf::state().reset();
    q4::StepIoBuffer io;
    io.allocate(force_fallback);
    if (force_fallback) {
        if (io.is_mapped) return false;
        const auto notes = perf::state().snapshot_notes();
        saw_fallback_note = false;
        for (const auto& [tag, cnt] : notes) {
            if (tag == "mapped_io_fallback" && cnt > 0) saw_fallback_note = true;
        }
        if (!saw_fallback_note) return false;
    }

    DeviceArray<q4::StepInDev> d_in(std::vector<q4::StepInDev>(1));
    DeviceArray<q4::StepOutDev> d_out(std::vector<q4::StepOutDev>(1));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>(2, 0));
    cuda::Event ev_in_consumed = cuda::Event::create();
    cuda::OwnedStream bg_stream = cuda::OwnedStream::create();
    cuda::Event bg_fork = cuda::Event::create();
    cuda::Event bg_join = cuda::Event::create();
    model::GraphCache<q4::StepGraphKey, std::monostate, 4> cache;
    const q4::StepGraphKey key{1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, 0};

    bool ok = true;
    bool in_flight = false;
    for (int round = 0; round < 12; ++round) {
        if (in_flight) {
            cuda::sync_stage(ev_in_consumed);
            in_flight = false;
        }
        q4::StepInDev& in = *io.in_host();
        in = {};
        in.solo_args.verify_pos[0] = 1000 + round * 7;
        in.solo_args.verify_pos[1] = 2000 + round * 11;
        in.tokens[0] = 42 + round;

        if (!io.is_mapped) {
            CUDA_CHECK(cudaMemcpyAsync(d_in.get(), io.in_host(), sizeof(q4::StepInDev),
                                       cudaMemcpyHostToDevice, ctx.stream.get()));
            ev_in_consumed.record(ctx.stream.get());
        }

        const auto replay = model::capture_or_replay(cache, key, ctx.stream.get(), [&] {
            if (io.is_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(d_in.get(), io.in_mapped_dev(), sizeof(q4::StepInDev),
                                           cudaMemcpyDefault, ctx.stream.get()));
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(ctx.stream.get(), &cap));
                if (cap == cudaStreamCaptureStatusActive) {
                    CUDA_CHECK(cudaEventRecordWithFlags(ev_in_consumed.get(), ctx.stream.get(),
                                                        cudaEventRecordExternal));
                } else {
                    ev_in_consumed.record(ctx.stream.get());
                }
            }
            bg_fork.record(ctx.stream.get());
            bg_fork.wait(bg_stream.get());
            q4k::apply_solo_step_args(&d_in.get()->solo_args, d_pos.get(), nullptr, 0,
                                      bg_stream.get());
            bg_join.record(bg_stream.get());
            bg_join.wait(ctx.stream.get());
            CUDA_CHECK(cudaMemcpyAsync(d_out.get()->argmax_tokens, d_in.get()->tokens,
                                       sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                       ctx.stream.get()));
            if (io.is_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(io.out_mapped_dev(), d_out.get(),
                                           sizeof(q4::StepOutDev), cudaMemcpyDefault,
                                           ctx.stream.get()));
            }
        });
        ok &= (replay.status != model::GraphReplay::fallback);
        if (!io.is_mapped) {
            CUDA_CHECK(cudaMemcpyAsync(io.out_host(), d_out.get(), sizeof(q4::StepOutDev),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
        }
        in_flight = true;

        cuda::sync_download(ctx.stream.get());
        const auto pos_got = d_pos.download();
        ok &= (pos_got[0] == 1000 + round * 7);
        ok &= (pos_got[1] == 2000 + round * 11);
        ok &= (io.out_host()->argmax_tokens[0] == 42 + round);
    }

    if (in_flight) cuda::sync_stage(ev_in_consumed);
    {
        q4::Qwen4L2SuspendGuard suspend(ctx.stream.get(), nullptr, bg_stream.get());
        (void)suspend;
    }
    cache.clear(ctx.stream.get());
    cuda::clear_l2_access_window(bg_stream.get());
    cuda::drain_teardown(bg_stream.get());
    cuda::drain_teardown(ev_in_consumed);
    return ok;
}

bool test_mapped_and_fallback_io(const GpuContext& ctx) {
    bool dummy = false;
    bool ok_mapped = run_io_graph_loop(ctx, false, dummy);
    bool saw_note = false;
    bool ok_fallback = run_io_graph_loop(ctx, true, saw_note);
    const bool ok = ok_mapped && ok_fallback && saw_note;
    std::printf("%s mapped_and_fallback_io (mapped=%d fallback=%d note=%d)\n",
                ok ? "PASS" : "FAIL", ok_mapped ? 1 : 0, ok_fallback ? 1 : 0, saw_note ? 1 : 0);
    return ok;
}

bool test_mask_inactive_router_rows(const GpuContext& ctx) {
    constexpr int k_tokens = 20;
    constexpr int k_top_k = 8;
    constexpr int k_active = 13;
    std::vector<int32_t> h_idx(k_tokens * k_top_k);
    std::vector<float> h_wts(k_tokens * k_top_k);
    for (int i = 0; i < k_tokens * k_top_k; ++i) {
        h_idx[static_cast<std::size_t>(i)] = i % 256;
        h_wts[static_cast<std::size_t>(i)] = 0.125f;
    }
    DeviceArray<int32_t> d_idx(h_idx);
    DeviceArray<float> d_wts(h_wts);
    DeviceArray<int32_t> d_active(std::vector<int32_t>{k_active});

    q4k::mask_inactive_router_rows(d_idx.get(), d_wts.get(), k_tokens, k_top_k, d_active.get(),
                                   ctx.stream.get());
    ctx.sync();

    const auto got_idx = d_idx.download();
    const auto got_wts = d_wts.download();
    bool ok = true;
    for (int r = 0; r < k_tokens; ++r) {
        for (int k = 0; k < k_top_k; ++k) {
            const std::size_t off = static_cast<std::size_t>(r * k_top_k + k);
            if (r < k_active) {
                ok &= (got_idx[off] == h_idx[off]);
                ok &= (got_wts[off] == h_wts[off]);
            } else {
                ok &= (got_idx[off] == -1);
                ok &= (got_wts[off] == 0.0f);
            }
        }
    }
    std::printf("%s mask_inactive_router_rows\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_qsa_direct_kv_int8_parity(const GpuContext& ctx) {
    namespace attn = seppia::kernels::attn;
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_rot = 64;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 10000000.0f;
    constexpr int k_tokens = 8;
    constexpr int k_max_pages = 8;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};

    Rng rng(20261217ULL);
    auto h_qg = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_q_heads * 2 * k_d, 0.5);
    auto h_k = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d, 0.5);
    auto h_v = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d, 0.5);
    for (int t = 0; t < k_tokens; ++t) {
        for (int h = 0; h < k_kv_heads; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * k_kv_heads + h) * k_d;
            h_k[off + ((t * 17 + h * 31) % k_d)] = (t & 1) ? -1000.0f : 1000.0f;
            h_v[off + ((t * 23 + h * 19) % k_d)] = (t & 1) ? 1000.0f : -1000.0f;
        }
    }
    const auto h_qw = randn(rng, k_d, 0.25, 1.0);
    const auto h_kw = randn(rng, k_d, 0.25, 1.0);
    DeviceArray<uint16_t> d_qg(to_bf16(h_qg)), d_k(to_bf16(h_k)), d_v(to_bf16(h_v));
    DeviceArray<float> d_qw(h_qw), d_kw(h_kw);
    DeviceArray<uint16_t> d_q_ref(static_cast<std::size_t>(k_tokens) * k_q_heads * k_d);
    DeviceArray<uint16_t> d_k_ref(static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d);
    DeviceArray<uint16_t> d_v_ref(static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d);
    DeviceArray<uint16_t> d_q_dir(static_cast<std::size_t>(k_tokens) * k_q_heads * k_d);

    const int64_t pos0 = 13;
    std::vector<int32_t> h_bt(k_max_pages, -1);
    for (int p = 0; p < k_max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;
    DeviceArray<int32_t> d_bt(h_bt);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

    bool ok = true;
    for (kv::Format fmt : {kv::Format::int8, kv::Format::fp8}) {
        const std::size_t k_pb = attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_d);
        const std::size_t v_pb = attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_d);
        const std::size_t a_pb = attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_d);
        for (bool paged : {false, true}) {
            DeviceArray<uint8_t> kc_ref(k_max_pages * k_pb), vc_ref(k_max_pages * v_pb),
                ac_ref(k_max_pages * a_pb);
            DeviceArray<uint8_t> kc_dir(k_max_pages * k_pb), vc_dir(k_max_pages * v_pb),
                ac_dir(k_max_pages * a_pb);
            kc_ref.zero(ctx.stream.get()); vc_ref.zero(ctx.stream.get()); ac_ref.zero(ctx.stream.get());
            kc_dir.zero(ctx.stream.get()); vc_dir.zero(ctx.stream.get()); ac_dir.zero(ctx.stream.get());

            q4k::qsa_qkv_prep_bf16(
                reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
                reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
                reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(),
                d_kw.get(), reinterpret_cast<__nv_bfloat16*>(d_q_ref.get()),
                reinterpret_cast<__nv_bfloat16*>(d_k_ref.get()),
                reinterpret_cast<__nv_bfloat16*>(d_v_ref.get()), k_tokens, k_q_heads, k_kv_heads,
                k_d, k_rot, k_eps, k_theta, 0, d_pos.get(), true, ctx.stream.get());
            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = d_k_ref.get();
            pk.v = d_v_ref.get();
            pk.tokens = k_tokens;
            pk.pos_dev = d_pos.get();
            pk.k_cache = kc_ref.get();
            pk.v_cache = vc_ref.get();
            pk.aux_cache = ac_ref.get();
            pk.block_table = paged ? d_bt.get() : nullptr;
            pk.max_pages = paged ? k_max_pages : 0;
            pk.shape = shape;
            attn::gqa_pack_kv(pk, ctx.stream.get());

            q4k::QsaDirectKvStore store{};
            store.k_cache = kc_dir.get();
            store.v_cache = vc_dir.get();
            store.aux_cache = ac_dir.get();
            store.kv_fmt = fmt;
            store.kv_pos_dev = d_pos.get();
            store.block_tables = paged ? d_bt.get() : nullptr;
            store.max_pages_per_slot = paged ? k_max_pages : 0;
            store.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            store.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            store.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            q4k::qsa_qkv_prep_bf16(
                reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
                reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
                reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(),
                d_kw.get(), reinterpret_cast<__nv_bfloat16*>(d_q_dir.get()), nullptr, nullptr,
                k_tokens, k_q_heads, k_kv_heads, k_d, k_rot, k_eps, k_theta, 0, d_pos.get(), true,
                ctx.stream.get(), nullptr, &store);
            ctx.sync();

            ok &= (d_q_dir.download() == d_q_ref.download());
            ok &= (kc_dir.download() == kc_ref.download());
            ok &= (vc_dir.download() == vc_ref.download());
            ok &= (ac_dir.download() == ac_ref.download());
        }

        constexpr int k_slots = 4;
        constexpr int k_pages_per_slot = 4;
        constexpr int k_total_pages = k_slots * k_pages_per_slot;
        std::vector<kernels::SlotInput> h_slots(k_slots);
        h_slots[0] = {.slot_id = 0, .seq_tokens = 14, .draft_tokens = 2, .offset_rows = 0};
        h_slots[1] = {.slot_id = 1, .seq_tokens = 30, .draft_tokens = 1, .offset_rows = 3};
        h_slots[2] = {.slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = 5};
        h_slots[3] = {.slot_id = 3, .seq_tokens = 15, .draft_tokens = 2, .offset_rows = 5};
        DeviceArray<kernels::SlotInput> d_slots(h_slots);
        std::vector<int32_t> h_sbt(k_slots * k_pages_per_slot, -1);
        for (int s = 0; s < k_slots; ++s) {
            for (int p = 0; p < k_pages_per_slot; ++p) {
                h_sbt[static_cast<std::size_t>(s * k_pages_per_slot + p)] =
                    k_total_pages - 1 - (s * k_pages_per_slot + p);
            }
        }
        DeviceArray<int32_t> d_sbt(h_sbt);
        DeviceArray<uint8_t> skc_ref(k_total_pages * k_pb), svc_ref(k_total_pages * v_pb),
            sac_ref(k_total_pages * a_pb);
        DeviceArray<uint8_t> skc_dir(k_total_pages * k_pb), svc_dir(k_total_pages * v_pb),
            sac_dir(k_total_pages * a_pb);
        skc_ref.zero(ctx.stream.get()); svc_ref.zero(ctx.stream.get()); sac_ref.zero(ctx.stream.get());
        skc_dir.zero(ctx.stream.get()); svc_dir.zero(ctx.stream.get()); sac_dir.zero(ctx.stream.get());
        d_q_ref.zero(ctx.stream.get()); d_q_dir.zero(ctx.stream.get());
        d_k_ref.zero(ctx.stream.get()); d_v_ref.zero(ctx.stream.get());

        q4k::qsa_qkv_prep_slots_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(),
            d_kw.get(), reinterpret_cast<__nv_bfloat16*>(d_q_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(d_k_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(d_v_ref.get()), d_slots.get(), k_slots, k_tokens,
            k_q_heads, k_kv_heads, k_d, k_rot, k_eps, k_theta, true, ctx.stream.get());
        attn::GqaPackKvSlots pks{};
        pks.format = fmt;
        pks.k = d_k_ref.get();
        pks.v = d_v_ref.get();
        pks.slots_dev = d_slots.get();
        pks.bucket_slots = k_slots;
        pks.max_rows = k_tokens;
        pks.block_tables = d_sbt.get();
        pks.max_pages_per_slot = k_pages_per_slot;
        pks.k_cache = skc_ref.get();
        pks.v_cache = svc_ref.get();
        pks.aux_cache = sac_ref.get();
        pks.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        pks.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        pks.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        pks.shape = shape;
        attn::gqa_pack_kv_slots(pks, ctx.stream.get());

        q4k::QsaDirectKvStore sstore{};
        sstore.k_cache = skc_dir.get();
        sstore.v_cache = svc_dir.get();
        sstore.aux_cache = sac_dir.get();
        sstore.kv_fmt = fmt;
        sstore.block_tables = d_sbt.get();
        sstore.max_pages_per_slot = k_pages_per_slot;
        sstore.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        sstore.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        sstore.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        q4k::qsa_qkv_prep_slots_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(),
            d_kw.get(), reinterpret_cast<__nv_bfloat16*>(d_q_dir.get()), nullptr, nullptr,
            d_slots.get(), k_slots, k_tokens, k_q_heads, k_kv_heads, k_d, k_rot, k_eps, k_theta,
            true, ctx.stream.get(), &sstore);
        ctx.sync();

        ok &= (d_q_dir.download() == d_q_ref.download());
        ok &= (skc_dir.download() == skc_ref.download());
        ok &= (svc_dir.download() == svc_ref.download());
        ok &= (sac_dir.download() == sac_ref.download());
    }
    std::printf("%s qsa_direct_kv_int8_fp8_parity (solo contig+paged + batch slots bit-exact)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

ModelConfig make_synth_qwen4_config() {
    ModelConfig m = ModelConfig::qwen4_35b_a3b();
    m.num_layers = 2;
    m.full_attn_interval = 2;
    m.vocab_size = 2048;
    m.experts = 16;
    m.top_k = 8;
    m.ple_layer_idx = 0;
    m.ple_vocab_base = 512;
    m.ple_eos_token_id = 2047;
    m.ple_image_token_id = 2046;
    m.num_nextn_predict_layers = 0;
    m.has_mtp = false;
    return m;
}

void write_synth_qwen4_gguf(const std::filesystem::path& path, const ModelConfig& m) {
    test::GgufWriter w;
    const std::array<uint64_t, 1> ple_layers = {static_cast<uint64_t>(m.ple_layer_idx)};
    const int ple_heads = (m.ple_ngram_size - 1) * m.ple_heads_per_ngram;
    const int ple_head_dim = m.ple_embed_dim / ple_heads;
    std::vector<uint64_t> ple_offsets(static_cast<std::size_t>(ple_heads));
    const std::vector<uint64_t> ple_vocab_sizes(static_cast<std::size_t>(ple_heads), 521u);
    uint64_t total_rows = 0;
    for (int h = 0; h < ple_heads; ++h) {
        ple_offsets[static_cast<std::size_t>(h)] = total_rows;
        total_rows += ple_vocab_sizes[static_cast<std::size_t>(h)];
    }
    const uint64_t ple_total_rows = ((total_rows + 511u) / 512u) * 512u;
    const std::array<uint64_t, 3> ple_multipliers = {1315423911ULL, 2654435761ULL, 97531ULL};

    w.header(0, 36);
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
    w.kv_u32("qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(m.gdn_conv_k));
    w.kv_u32("qwen4exp.ssm.state_size", static_cast<uint32_t>(m.gdn_head_dim));
    w.kv_u32("qwen4exp.ssm.group_count", static_cast<uint32_t>(m.gdn_k_heads));
    w.kv_u32("qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(m.gdn_v_heads));
    w.kv_u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(m.gdn_v_heads * m.gdn_head_dim));
    w.kv_u32("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(m.indexer_q_heads));
    w.kv_u32("qwen4exp.attention.indexer.head_count_kv",
             static_cast<uint32_t>(m.indexer_kv_heads));
    w.kv_u32("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(m.indexer_head_dim));
    w.kv_u32("qwen4exp.context_length", 65536u);
    w.kv_u64_array("qwen4exp.ple.layers", ple_layers);
    w.kv_u32("qwen4exp.ple.ngram_size", static_cast<uint32_t>(m.ple_ngram_size));
    w.kv_u32("qwen4exp.ple.heads_per_ngram", static_cast<uint32_t>(m.ple_heads_per_ngram));
    w.kv_u32("qwen4exp.ple.conv_kernel", static_cast<uint32_t>(m.ple_conv_k));
    w.kv_u32("qwen4exp.ple.eos_token_id", static_cast<uint32_t>(m.ple_eos_token_id));
    w.kv_u32("qwen4exp.ple.image_token_id", static_cast<uint32_t>(m.ple_image_token_id));
    w.kv_u32("qwen4exp.embedding_length_per_layer_input", static_cast<uint32_t>(ple_head_dim));
    w.kv_u64_array("qwen4exp.ple.layer_multipliers", ple_multipliers);
    w.kv_u64_array("qwen4exp.ple.head_offsets", ple_offsets);
    w.kv_u64_array("qwen4exp.ple.head_vocab_sizes", ple_vocab_sizes);

    uint64_t seed = 0x5150000987654321ULL;
    const uint64_t h = static_cast<uint64_t>(m.hidden);
    const uint64_t hc = static_cast<uint64_t>(m.hc_count);
    const uint64_t hd = hc * h;
    const uint64_t lr = static_cast<uint64_t>(m.hc_lowrank);
    const uint64_t vocab = static_cast<uint64_t>(m.vocab_size);
    const uint64_t q_heads = static_cast<uint64_t>(m.q_heads);
    const uint64_t kv_heads = static_cast<uint64_t>(m.kv_heads);
    const uint64_t head_dim = static_cast<uint64_t>(m.head_dim);
    const uint64_t experts = static_cast<uint64_t>(m.experts);
    const uint64_t inter = static_cast<uint64_t>(m.inter_size);
    const uint64_t shared_inter = static_cast<uint64_t>(m.shared_inter_size);
    const uint64_t gdn_k_dim = static_cast<uint64_t>(m.gdn_k_heads * m.gdn_head_dim);
    const uint64_t gdn_v_dim = static_cast<uint64_t>(m.gdn_v_heads * m.gdn_head_dim);
    const uint64_t gdn_qkv_dim = 2 * gdn_k_dim + gdn_v_dim;

    auto add_hc = [&](const std::string& prefix, bool with_inject) {
        w.add_det_f32_tensor(prefix + "_norm.weight", {hd}, seed, 0.1f, 1.0f);
        w.add_det_q8_0_tensor(prefix + "_up.weight", {lr, hd}, seed, 0.04f);
        w.add_det_q8_0_tensor(prefix + "_down.weight", {hd, lr}, seed, 0.04f);
        if (with_inject) {
            w.add_det_bf16_tensor(prefix + "_inject.weight", {hd, hc}, seed, 0.04f);
        }
    };

    w.add_det_bf16_tensor("token_embd.weight", {h, vocab}, seed, 0.15f);
    w.add_det_q8_0_tensor("output.weight", {h, vocab}, seed, 0.15f);
    add_hc("output_hc", false);
    w.add_det_q8_0_tensor("per_layer_token_embd.weight",
                          {static_cast<uint64_t>(ple_head_dim), ple_total_rows}, seed, 0.05f);

    for (int layer = 0; layer < m.num_layers; ++layer) {
        const std::string layer_prefix = "blk." + std::to_string(layer) + ".";
        add_hc(layer_prefix + "hc_attn", true);
        add_hc(layer_prefix + "hc_ffn", true);
        if (q4::is_full_attn(layer, m.full_attn_interval)) {
            const uint64_t total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
            w.add_det_q8_0_tensor(layer_prefix + "attn_qkv.weight", {h, total_qkv}, seed, 0.04f);
            w.add_det_q8_0_tensor(layer_prefix + "attn_output.weight", {q_heads * head_dim, h},
                                  seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "attn_q_norm.weight", {head_dim}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "attn_k_norm.weight", {head_dim}, seed, 0.1f, 1.0f);
            w.add_det_bf16_tensor(
                layer_prefix + "indexer.q_proj.weight",
                {h, static_cast<uint64_t>(m.indexer_q_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_bf16_tensor(
                layer_prefix + "indexer.k_proj.weight",
                {h, static_cast<uint64_t>(m.indexer_kv_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "indexer.q_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "indexer.k_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
        } else {
            w.add_det_q8_0_tensor(layer_prefix + "attn_qkv_gate.weight",
                                  {h, gdn_qkv_dim + gdn_v_dim}, seed, 0.04f);
            w.add_det_bf16_tensor(layer_prefix + "ssm_beta_alpha.weight",
                                  {h, static_cast<uint64_t>(2 * m.gdn_v_heads)}, seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "ssm_conv1d.weight",
                                 {static_cast<uint64_t>(m.gdn_conv_k), gdn_qkv_dim}, seed, 0.1f);
            w.add_det_f32_tensor(layer_prefix + "ssm_a", {static_cast<uint64_t>(m.gdn_v_heads)},
                                 seed, 0.1f, -0.5f);
            w.add_det_f32_tensor(layer_prefix + "ssm_dt.bias",
                                 {static_cast<uint64_t>(m.gdn_v_heads)}, seed, 0.1f);
            w.add_det_f32_tensor(layer_prefix + "ssm_norm.weight",
                                 {static_cast<uint64_t>(m.gdn_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_q8_0_tensor(layer_prefix + "ssm_out.weight", {gdn_v_dim, h}, seed, 0.04f);
        }
        if (layer == m.ple_layer_idx) {
            w.add_det_bf16_tensor(layer_prefix + "ple_key.weight",
                                  {static_cast<uint64_t>(m.ple_embed_dim), hd}, seed, 0.04f);
            w.add_det_bf16_tensor(layer_prefix + "ple_value.weight",
                                  {static_cast<uint64_t>(m.ple_embed_dim), h}, seed, 0.04f);
            w.add_det_f32_tensor(layer_prefix + "ple_norm_key.weight", {hd}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "ple_norm_query.weight", {hd}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "ple_norm_conv.weight", {hd}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(layer_prefix + "ple_conv1d.weight",
                                 {static_cast<uint64_t>(m.ple_conv_k), hd}, seed, 0.1f);
        }
        w.add_det_bf16_tensor(layer_prefix + "ffn_gate_inp.weight", {h, experts}, seed, 0.08f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_gate_exps.weight", {h, inter, experts}, seed,
                              0.03f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_up_exps.weight", {h, inter, experts}, seed,
                              0.03f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_down_exps.weight", {inter, h, experts}, seed,
                              0.03f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_gate_shexp.weight", {h, shared_inter}, seed,
                              0.04f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_up_shexp.weight", {h, shared_inter}, seed,
                              0.04f);
        w.add_det_q8_0_tensor(layer_prefix + "ffn_down_shexp.weight", {shared_inter, h}, seed,
                              0.04f);
        w.add_det_bf16_tensor(layer_prefix + "ffn_gate_inp_shexp.weight", {h, 1}, seed, 0.04f);
    }

    w.emit_tensors();
    w.write_to(path);
}

models::RuntimeConfig make_synth_qwen4_rt_cfg(const std::filesystem::path& gguf_path,
                                              const GpuContext& ctx, const ModelConfig& m,
                                              kv::Format kv_fmt, bool use_graphs,
                                              int prefill_chunk, int max_ctx,
                                              PleIoPreference ple_io) {
    models::RuntimeConfig cfg{};
    cfg.model_path = gguf_path;
    cfg.model = m;
    cfg.facts = ctx.facts;
    gpu::Overrides overrides{};
    overrides.dense = weights::DenseFormat::q8_0;
    overrides.kv = kv_fmt;
    cfg.profile = gpu::pick(cfg.facts, gpu::Preset::auto_pick, overrides, m);
    cfg.profile.prefill_chunk_tokens = prefill_chunk;
    const auto layer_count = static_cast<std::size_t>(m.num_layers);
    cfg.policy.wproj.assign(layer_count, weights::DenseFormat::q8_0);
    cfg.policy.wo.assign(layer_count, weights::DenseFormat::q8_0);
    cfg.policy.w13_expert.assign(layer_count, weights::ExpertFormat::q8_0);
    cfg.policy.w2_expert.assign(layer_count, weights::ExpertFormat::q8_0);
    cfg.policy.head = weights::DenseFormat::q8_0;
    cfg.policy.embed = weights::DenseFormat::bf16;
    cfg.max_ctx_tokens = max_ctx;
    cfg.cap_ctx_tokens = max_ctx;
    cfg.use_cuda_graphs = use_graphs;
    cfg.use_pruned_unembed = false;
    cfg.enable_spec = true;
    cfg.ple_io = ple_io;
    return cfg;
}

bool test_qwen4_prefill_scratch_estimate_vs_measure_parity(const GpuContext& ctx,
                                                           const std::filesystem::path& gguf_path,
                                                           const ModelConfig& m) {
    q4::Qwen4Runtime rt(
        make_synth_qwen4_rt_cfg(gguf_path, ctx, m, kv::Format::int8, false, 4096, 8192,
                                PleIoPreference::auto_pick),
        edit::Plan{});
    bool ok = true;
    for (int chunk : {2048, 3072, 4096}) {
        q4::FinalizeReserveInput fin{};
        fin.model = m;
        fin.kv_fmt = kv::Format::int8;
        fin.max_ctx_tokens = 8192;
        fin.prefill_chunk_tokens = chunk;
        fin.has_ple = true;
        fin.enable_spec = true;
        fin.kv_grow = true;
        const std::size_t est = q4::estimate_finalize_reserve_bytes(fin) -
                                q4::estimate_non_prefill_reserve_bytes(fin);
        const std::size_t actual = rt.measure_prefill_scratch_bytes(chunk);
        const double ratio = static_cast<double>(est) / static_cast<double>(actual);
        const bool in_band = (ratio >= 0.95 && ratio <= 1.20);
        std::printf("  prefill_scratch_parity chunk=%d est=%.1fMiB actual=%.1fMiB ratio=%.3f %s\n",
                    chunk, static_cast<double>(est) / 1048576.0,
                    static_cast<double>(actual) / 1048576.0, ratio, in_band ? "PASS" : "FAIL");
        ok &= in_band;
    }
    std::printf("%s qwen4_prefill_scratch_estimate_vs_measure_parity\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_qwen4_qsa_measure_twin_parity(const GpuContext& ctx,
                                        const std::filesystem::path& gguf_path,
                                        const ModelConfig& m) {
    q4::Qwen4Runtime rt(
        make_synth_qwen4_rt_cfg(gguf_path, ctx, m, kv::Format::seal2, false, 2048, 8192,
                                PleIoPreference::auto_pick),
        edit::Plan{});
    rt.init_batch_pool(models::PoolConfig{
        .max_slots = 2,
        .reserved_kv_pages = 512,
        .initial_kv_pages = 32,
        .checkpoint_slots = 1,
        .max_spec_verify_rows = 32,
    });

    const q4::StepGraphKey batch_dense{16, q4::StepHeadKind::dense_logits,
                                       q4::StepKind::batch_verify, q4::k_step_flag_paged, 2};
    const q4::StepGraphKey batch_sparse{
        16, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
        static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_sparse_qsa), 2};
    const std::size_t b_dense = rt.measure_step_scratch_bytes(batch_dense);
    const std::size_t b_sparse = rt.measure_step_scratch_bytes(batch_sparse);

    const q4::StepGraphKey wide_dense{16, q4::StepHeadKind::pruned_argmax,
                                      q4::StepKind::solo_verify_only, q4::k_step_flag_paged, 1};
    const q4::StepGraphKey wide_sparse{
        16, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_verify_only,
        static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_sparse_qsa), 1};
    const std::size_t w_dense = rt.measure_step_scratch_bytes(wide_dense);
    const std::size_t w_sparse = rt.measure_step_scratch_bytes(wide_sparse);

    const bool ok = (b_dense == b_sparse) && (w_dense == w_sparse);
    std::printf("%s qwen4_qsa_measure_twin_parity (batch=%zu/%zu solo_seal_wide=%zu/%zu)\n",
                ok ? "PASS" : "FAIL", b_dense, b_sparse, w_dense, w_sparse);
    return ok;
}

bool test_qwen4_staged_ple_prefill_then_batch_graph_sync(const GpuContext& ctx,
                                                         const std::filesystem::path& gguf_path,
                                                         const ModelConfig& m) {
    auto run_sequence = [&](bool use_graphs, std::vector<int32_t>& batch_toks,
                            std::vector<float>& batch_lps, std::vector<float>& solo_logits,
                            bool& saw_capture, bool& saw_replay, bool& saw_bypass) {
        perf::state().reset();
        q4::Qwen4Runtime rt(
            make_synth_qwen4_rt_cfg(gguf_path, ctx, m, kv::Format::int8, use_graphs, 32, 4096,
                                    PleIoPreference::mmap),
            edit::Plan{});
        rt.init_batch_pool(models::PoolConfig{
            .max_slots = 2,
            .reserved_kv_pages = 64,
            .initial_kv_pages = 32,
            .checkpoint_slots = 1,
            .max_spec_verify_rows = 16,
        });

        const std::array<std::array<int32_t, 8>, 2> slot_pages{{
            {0, 1, 2, 3, 4, 5, 6, 7},
            {8, 9, 10, 11, 12, 13, 14, 15},
        }};
        std::vector<int32_t> p0(48);
        std::vector<int32_t> p1(48);
        for (int i = 0; i < 48; ++i) {
            p0[static_cast<std::size_t>(i)] = 10 + i * 3;
            p1[static_cast<std::size_t>(i)] = 200 + i * 5;
        }
        auto do_prefill = [&](int slot_id, std::span<const int32_t> toks) {
            models::PrefillRequest req{};
            req.tokens = toks;
            req.start_pos = 0;
            req.slot_id = slot_id;
            req.page_ids = slot_pages[static_cast<std::size_t>(slot_id)];
            req.total_seq_tokens = static_cast<int>(toks.size());
            req.wants_logits = true;
            const auto res = rt.prefill(req, nullptr);
            SEPPIA_TEST_EQ(res.processed_tokens, static_cast<int>(toks.size()));
        };
        do_prefill(0, p0);
        do_prefill(1, p1);
        cuda::sync_setup(rt.stream());

        perf::state().reset();
        std::array<int, 2> seq_pos = {48, 48};
        std::array<int32_t, 2> next_tok = {77, 133};
        for (int step = 0; step < 3; ++step) {
            std::array<kernels::SlotInput, 2> slots{{
                {.slot_id = 0, .token_id = next_tok[0], .seq_tokens = seq_pos[0], .draft_tokens = 0,
                 .offset_rows = 0},
                {.slot_id = 1, .token_id = next_tok[1], .seq_tokens = seq_pos[1], .draft_tokens = 0,
                 .offset_rows = 1},
            }};
            std::array<models::SlotSampling, 2> samp{};
            for (int s = 0; s < 2; ++s) {
                samp[static_cast<std::size_t>(s)].params.temperature = 0.0f;
                samp[static_cast<std::size_t>(s)].want_logprobs = true;
                samp[static_cast<std::size_t>(s)].logprobs_top_k = 1;
            }
            models::BatchRequest breq{};
            breq.bucket_slots = 2;
            breq.active_slots = 2;
            breq.total_rows = 2;
            breq.slots = slots;
            breq.sampling = samp;
            breq.allow_graph = use_graphs;
            const models::BatchResult bres = rt.step_batch(breq);
            if (step == 0) saw_capture = bres.was_graph_capture;
            if (step == 1) saw_replay = !bres.was_graph_capture;
            for (int s = 0; s < 2; ++s) {
                const int32_t tok = bres.sampled_tokens[static_cast<std::size_t>(s)];
                batch_toks.push_back(tok);
                next_tok[static_cast<std::size_t>(s)] = tok;
                seq_pos[static_cast<std::size_t>(s)] += 1;
                if (static_cast<std::size_t>(s) < bres.logprobs.size()) {
                    batch_lps.push_back(bres.logprobs[static_cast<std::size_t>(s)].logprob);
                }
            }
        }

        std::array<kernels::SlotInput, 1> solo_slot{{
            {.slot_id = 0, .token_id = next_tok[0], .seq_tokens = seq_pos[0], .draft_tokens = 0,
             .offset_rows = 0},
        }};
        std::array<models::SlotSampling, 1> solo_samp{};
        solo_samp[0].params.temperature = 0.0f;
        solo_samp[0].want_logprobs = true;
        solo_samp[0].logprobs_top_k = 1;
        models::BatchRequest sreq{};
        sreq.bucket_slots = 1;
        sreq.active_slots = 1;
        sreq.total_rows = 1;
        sreq.slots = solo_slot;
        sreq.sampling = solo_samp;
        sreq.allow_graph = use_graphs;
        const models::BatchResult sres = rt.step_batch(sreq);
        batch_toks.push_back(sres.sampled_tokens[0]);
        seq_pos[0] += 1;

        const float* d_logits = rt.decode_logits(sres.sampled_tokens[0], seq_pos[0]);
        solo_logits.resize(static_cast<std::size_t>(m.vocab_size));
        rt.copy_logits_to_host(d_logits, solo_logits);

        saw_bypass = false;
        for (const auto& [tag, cnt] : perf::state().snapshot_notes()) {
            if (tag == "batch_graph_bypass" && cnt > 0) saw_bypass = true;
        }
        cuda::sync_download(rt.stream());
    };

    std::vector<int32_t> g_toks, e_toks;
    std::vector<float> g_lps, e_lps;
    std::vector<float> g_logits, e_logits;
    bool g_cap = false, g_rep = false, g_bypass = false;
    bool e_cap = false, e_rep = false, e_bypass = false;
    run_sequence(true, g_toks, g_lps, g_logits, g_cap, g_rep, g_bypass);
    run_sequence(false, e_toks, e_lps, e_logits, e_cap, e_rep, e_bypass);

    float max_diff = 0.0f;
    for (std::size_t i = 0; i < g_logits.size() && i < e_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(g_logits[i] - e_logits[i]));
    }
    for (std::size_t i = 0; i < g_lps.size() && i < e_lps.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(g_lps[i] - e_lps[i]));
    }
    const bool ok = g_cap && g_rep && !g_bypass && (g_toks == e_toks) && (max_diff == 0.0f);
    std::printf(
        "%s qwen4_staged_ple_prefill_then_batch_graph_sync (cap=%d rep=%d bypass=%d max_diff=%.6g)\n",
        ok ? "PASS" : "FAIL", int(g_cap), int(g_rep), int(g_bypass), max_diff);
    return ok;
}

bool test_qwen4_pack_unpack_slot_metadata_ple_prev(const GpuContext& ctx,
                                                   const std::filesystem::path& gguf_path,
                                                   const ModelConfig& m) {
    q4::Qwen4Runtime rt(
        make_synth_qwen4_rt_cfg(gguf_path, ctx, m, kv::Format::int8, false, 32, 4096,
                                PleIoPreference::mmap),
        edit::Plan{});
    rt.init_batch_pool(models::PoolConfig{
        .max_slots = 2,
        .reserved_kv_pages = 32,
        .initial_kv_pages = 16,
        .checkpoint_slots = 1,
        .max_spec_verify_rows = 8,
    });
    const std::array<int32_t, 4> pages0 = {0, 1, 2, 3};
    const std::array<int32_t, 4> pages1 = {4, 5, 6, 7};
    const std::array<int32_t, 6> p0 = {11, 22, 33, 44, 55, 66};
    const std::array<int32_t, 6> p1 = {101, 102, 103, 104, 105, 106};
    auto prefill_slot = [&](int sid, std::span<const int32_t> pages, std::span<const int32_t> toks) {
        models::PrefillRequest req{};
        req.tokens = toks;
        req.start_pos = 0;
        req.slot_id = sid;
        req.page_ids = pages;
        req.total_seq_tokens = static_cast<int>(toks.size());
        req.wants_logits = false;
        const auto res = rt.prefill(req, nullptr);
        SEPPIA_TEST_EQ(res.processed_tokens, static_cast<int>(toks.size()));
    };
    prefill_slot(0, pages0, p0);
    prefill_slot(1, pages1, p1);
    cuda::sync_setup(rt.stream());

    const models::SlotRef s0{0, models::SlotKind::active};
    const models::SlotRef s1{1, models::SlotKind::active};
    const std::vector<int32_t> meta0 = rt.pack_slot_metadata(s0);
    const std::vector<int32_t> meta1_before = rt.pack_slot_metadata(s1);
    constexpr std::size_t k_prev_len = static_cast<std::size_t>(q4::k_max_ple_ngram - 1);
    bool ok = (meta0.size() == 4u + k_prev_len) &&
              (meta0[3] == static_cast<int32_t>(k_prev_len)) && (meta0 != meta1_before);

    rt.unpack_slot_metadata(s1, meta0);
    const std::vector<int32_t> meta1_after = rt.pack_slot_metadata(s1);
    ok &= (meta1_after == meta0);

    std::vector<int32_t> bad_meta = meta0;
    bad_meta[3] = q4::k_max_ple_ngram;
    bad_meta.push_back(999);
    rt.unpack_slot_metadata(s1, bad_meta);
    ok &= (rt.pack_slot_metadata(s1) == meta0);

    std::printf("%s qwen4_pack_unpack_slot_metadata_ple_prev (size=%zu count=%d)\n",
                ok ? "PASS" : "FAIL", meta0.size(), meta0.size() > 3 ? meta0[3] : -1);
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    GpuContext ctx;
    const ModelConfig m = make_synth_qwen4_config();
    const test::TempDir tmp("seppia_qwen4_step_graph_b",
                            std::filesystem::path(os::env_var("NVME_TMP")));
    const std::filesystem::path gguf_path = tmp.child("model.gguf");
    write_synth_qwen4_gguf(gguf_path, m);

    bool ok = true;
    ok &= test_step_graph_key_and_buckets(ctx);
    ok &= test_mapped_and_fallback_io(ctx);
    ok &= test_mask_inactive_router_rows(ctx);
    ok &= test_qsa_direct_kv_int8_parity(ctx);
    ok &= test_qwen4_prefill_scratch_estimate_vs_measure_parity(ctx, gguf_path, m);
    ok &= test_qwen4_qsa_measure_twin_parity(ctx, gguf_path, m);
    ok &= test_qwen4_staged_ple_prefill_then_batch_graph_sync(ctx, gguf_path, m);
    ok &= test_qwen4_pack_unpack_slot_metadata_ple_prev(ctx, gguf_path, m);
    return ok ? 0 : 1;
}
