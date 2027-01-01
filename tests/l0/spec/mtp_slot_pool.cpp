#include "cuda/arena.h"
#include "core/check.h"
#include "cuda/check.h"
#include "cuda/stream.h"
#include "kernels/control/spec.h"
#include "spec/mtp.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::spec;

void test_paged_pool_and_gather(cudaStream_t s) {
    MtpSlotPoolSpec spec{};
    spec.max_slots = 32;
    spec.min_slots = 2;
    spec.slot0_ctx_tokens = 256;
    spec.extra_slot_ctx_tokens = 128;
    spec.slot0_planes = MtpPlaneBytes{
        .k_bytes = 256u * 512u,
        .v_bytes = 256u * 512u,
        .aux_bytes = 256u * 32u,
        .extra_plane_bytes = 256u * 128u,
    };
    spec.extra_planes = MtpPlaneBytes{
        .k_bytes = 128u * 512u,
        .v_bytes = 128u * 512u,
        .aux_bytes = 128u * 32u,
        .extra_plane_bytes = 128u * 128u,
    };
    spec.pending_h_bytes = 64u * sizeof(uint16_t);
    spec.extra_vram_budget_bytes = std::size_t{64} << 20;
    spec.paged_kv = true;
    spec.kv_page_tokens = 16;

    MtpSlotPool pool;
    pool.init(spec, 6, std::numeric_limits<std::size_t>::max(), s);
    SEPPIA_CHECK(pool.initialized() && pool.slot_count() == 6, "paged pool count");
    SEPPIA_CHECK(pool.slot_caps().max_neural_slots == 6, "paged pool caps");
    SEPPIA_CHECK(pool.block_tables_dev() != nullptr, "paged pool block tables");
    SEPPIA_CHECK(pool.slot0_pages() == 16 && pool.slot(1).base_page == 16 &&
                     pool.slot(2).base_page == 24,
                 "paged pool pages");
    SEPPIA_CHECK(pool.max_pages_per_slot() == 16, "paged pool max pages");
    SEPPIA_CHECK(pool.k_page_stride_bytes() == 16 * 512, "k page stride");
    SEPPIA_CHECK(static_cast<const std::byte*>(pool.slot(1).extra_plane) -
                         static_cast<const std::byte*>(pool.slot(0).extra_plane) ==
                     static_cast<std::ptrdiff_t>(16 * 16 * 128),
                 "extra plane page stride");
    SEPPIA_CHECK(pool.slot(0).kv_k == pool.kv_k_slab(), "slot0 k base");
    SEPPIA_CHECK(pool.slot(0).extra_plane == pool.extra_plane_slab(), "slot0 extra base");

    std::vector<int32_t> bt(static_cast<std::size_t>(6 * 16), 0);
    CUDA_CHECK(cudaMemcpyAsync(bt.data(), pool.block_tables_dev(), bt.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
    for (int p = 0; p < 16; ++p) SEPPIA_CHECK(bt[static_cast<std::size_t>(p)] == p, "slot0 bt");
    for (int sid = 1; sid < 6; ++sid) {
        const int base = 16 + (sid - 1) * 8;
        for (int p = 0; p < 8; ++p) {
            SEPPIA_CHECK(bt[static_cast<std::size_t>(sid * 16 + p)] == base + p, "extra bt valid");
        }
        for (int p = 8; p < 16; ++p) {
            SEPPIA_CHECK(bt[static_cast<std::size_t>(sid * 16 + p)] == -1, "extra bt pad");
        }
    }

    const int dim = 64;
    std::vector<uint16_t> h_row(static_cast<std::size_t>(dim), 0);
    cuda::Arena src_arena(static_cast<std::size_t>(dim) * sizeof(uint16_t));
    for (int sid = 0; sid < 6; ++sid) {
        for (int d = 0; d < dim; ++d) {
            h_row[static_cast<std::size_t>(d)] =
                static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16_rn(
                    static_cast<float>(sid * 100 + d))));
        }
        CUDA_CHECK(cudaMemcpyAsync(src_arena.data(), h_row.data(),
                                   static_cast<std::size_t>(dim) * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, s));
        pool.retain_slot_prefix(sid, 10 + sid, static_cast<const uint16_t*>(src_arena.data()), s);
        SEPPIA_CHECK(pool.slot(sid).pending_h_pos == 9 + sid, "retain_slot_prefix pos");
    }

    cuda::Arena gathered_arena(static_cast<std::size_t>(4 * dim) * sizeof(uint16_t));
    cuda::Arena sid_arena(4u * sizeof(int32_t));
    const std::array<int32_t, 4> gather_ids{5, 2, -1, 0};
    CUDA_CHECK(cudaMemcpyAsync(sid_arena.data(), gather_ids.data(), 4u * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    kernels::control::mtp_gather_slot_hc(
        reinterpret_cast<const __nv_bfloat16*>(pool.pending_h_table_dev()),
        static_cast<const int32_t*>(sid_arena.data()), 4, dim,
        static_cast<__nv_bfloat16*>(gathered_arena.data()), s);

    std::vector<uint16_t> got(static_cast<std::size_t>(4 * dim), 0);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), gathered_arena.data(), got.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
    for (int b = 0; b < 4; ++b) {
        const int sid = gather_ids[static_cast<std::size_t>(b)];
        for (int d = 0; d < dim; ++d) {
            const float expected =
                (sid < 0) ? 0.0f
                          : __bfloat162float(__float2bfloat16_rn(
                                static_cast<float>(sid * 100 + d)));
            const float actual = __bfloat162float(
                __ushort_as_bfloat16(got[static_cast<std::size_t>(b * dim + d)]));
            SEPPIA_CHECK(actual == expected, "mtp_gather_slot_hc mismatch");
        }
    }

    pool.zero_slot_kv(3, s);
    pool.reset_slot(3, s);
    SEPPIA_CHECK(pool.slot(3).pending_h_pos == -1, "reset_slot pos");
    pool.retain_slot_prefix(2, 0, nullptr, s);
    SEPPIA_CHECK(pool.slot(2).pending_h_pos == -1, "retain 0 resets");

    std::vector<ConstDeviceSpan> ckpt_rd;
    pool.append_slot0_checkpoint_spans(ckpt_rd);
    SEPPIA_CHECK(ckpt_rd.size() == 4 && ckpt_rd[0].ptr == pool.slot(0).kv_k,
                 "paged pool slot0 spans parity");
    cuda::sync_download(s);
}

void test_nonpaged_pool_and_budget(cudaStream_t s) {
    MtpSlotPoolSpec spec{};
    spec.max_slots = 16;
    spec.min_slots = 2;
    spec.slot0_ctx_tokens = 256;
    spec.extra_slot_ctx_tokens = 128;
    spec.slot0_planes = MtpPlaneBytes{
        .k_bytes = 64u * 1024u,
        .v_bytes = 64u * 1024u,
        .aux_bytes = 0,
        .extra_plane_bytes = 16u * 1024u,
    };
    spec.extra_planes = MtpPlaneBytes{
        .k_bytes = 32u * 1024u,
        .v_bytes = 32u * 1024u,
        .aux_bytes = 0,
        .extra_plane_bytes = 8u * 1024u,
    };
    spec.pending_h_bytes = 128u * sizeof(uint16_t);
    spec.extra_vram_budget_bytes = 256u * 1024u;
    spec.paged_kv = false;

    MtpSlotPool pool;
    pool.init(spec, 16, std::size_t{1} << 30, s);
    SEPPIA_CHECK(pool.slot_count() == 4, "nonpaged budget-capped slots");
    SEPPIA_CHECK(pool.block_tables_dev() == nullptr, "nonpaged has no block tables");
    for (int sid = 0; sid < pool.slot_count(); ++sid) {
        SEPPIA_CHECK(pool.slot(sid).kv_k != nullptr && pool.slot(sid).kv_v != nullptr &&
                         pool.slot(sid).extra_plane != nullptr &&
                         pool.slot(sid).pending_h_bf16 != nullptr,
                     "nonpaged pointers");
    }
    pool.zero_slot_kv(1, s);
    cuda::sync_download(s);

    MtpBatchStaging staging;
    staging.init(s);
    cuda::GraphCache<int> cache;
    const std::array<int, 2> buckets{2, 4};
    cuda::DeviceBuffer marker(sizeof(int32_t));
    auto prepare = [&](std::size_t floor) {
        staging.warm_batch_graphs(
            cache, buckets, {}, pool, 1, floor, s, [](int slots) { return slots; },
            [&](int slots) {
                CUDA_CHECK(cudaMemcpyAsync(marker.data(), &staging.device_params()->in.active_slots,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemsetAsync(pool.slot(slots - 1).kv_k, 7, sizeof(int32_t), s));
            });
    };
    bool refused = false;
    try {
        prepare(std::size_t{1} << 60);
    } catch (const mem::Exhausted&) {
        refused = true;
    }
    SEPPIA_CHECK(refused && cache.entries.empty(), "MTP graph pressure must reject before capture");
    prepare(0);
    for (int slots : buckets) {
        const auto* entry = cache.find(slots);
        SEPPIA_CHECK(entry && entry->is_required && entry->graph.has_replayed(),
                     "MTP graph must be protected and replayed");
        int32_t cleared = -1;
        CUDA_CHECK(cudaMemcpyAsync(&cleared, pool.slot(slots - 1).kv_k, sizeof(cleared),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        SEPPIA_CHECK(cleared == 0, "MTP temporary KV must be cleared");
    }
    int32_t staged = 0;
    CUDA_CHECK(cudaMemcpyAsync(&staged, marker.data(), sizeof(staged), cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
    SEPPIA_CHECK(staged == buckets.back(), "MTP graph must see the selected active slot count");
}

void test_batch_staging_ragged_and_chunked(cudaStream_t s) {
    MtpSlotPoolSpec spec{};
    spec.max_slots = 24;
    spec.min_slots = 2;
    spec.slot0_ctx_tokens = 256;
    spec.extra_slot_ctx_tokens = 256;
    spec.slot0_planes = MtpPlaneBytes{16u * 1024u, 16u * 1024u, 0, 0};
    spec.extra_planes = MtpPlaneBytes{16u * 1024u, 16u * 1024u, 0, 0};
    spec.pending_h_bytes = 32u * sizeof(uint16_t);
    spec.extra_vram_budget_bytes = std::size_t{64} << 20;
    spec.paged_kv = true;
    spec.kv_page_tokens = 16;

    MtpSlotPool pool;
    pool.init(spec, 24, std::numeric_limits<std::size_t>::max(), s);
    for (int sid = 0; sid < 24; ++sid) {
        pool.slot(sid).pending_h_pos = 10 + sid;
    }

    MtpBatchStaging staging;
    staging.init(s);
    MtpBatchStaging moved = std::move(staging);

    cuda::Arena step_tok_src(static_cast<std::size_t>(MtpBatchStaging::k_max_batch_slots) *
                             sizeof(int32_t));
    for (int b_req : {1, 2, 4, 8, 16, 20}) {
        std::vector<spec::ProposeSlot> reqs(static_cast<std::size_t>(b_req));
        for (int i = 0; i < b_req; ++i) {
            reqs[static_cast<std::size_t>(i)] = spec::ProposeSlot{
                .slot_id = i,
                .anchor_token_id = 1000 + i,
                .token_pos = 11 + i,
                .max_draft_tokens = 1 + (i % 3),
            };
        }
        const int stride = 4;
        std::vector<int32_t> out_toks(static_cast<std::size_t>(b_req * stride), -1);
        std::vector<float> out_confs(static_cast<std::size_t>(b_req * stride), 0.0f);
        std::vector<int32_t> out_counts(static_cast<std::size_t>(b_req), -1);

        MtpBatchStaging::dispatch_propose_slots(
            reqs, out_toks, out_confs, out_counts, stride,
            "test: chunking",
            [&](std::span<const spec::ProposeSlot> chunk) -> spec::BatchProposeHandle {
                moved.drain_in_flight();
                const auto fb = moved.filter_slots(chunk, pool, 3);
                if (fb.active_count == 0) return {};
                const int max_end_cell = moved.stage_propose_inputs(chunk, fb, pool, {}, -1, s);
                SEPPIA_CHECK(max_end_cell > 0, "stage_propose_inputs max_end_cell");
                for (int step = 0; step < fb.max_effective_steps; ++step) {
                    std::array<int32_t, MtpBatchStaging::k_max_batch_slots> vals{};
                    for (int bi = 0; bi < fb.active_count; ++bi) {
                        const int ri = fb.request_indices[static_cast<std::size_t>(bi)];
                        vals[static_cast<std::size_t>(bi)] =
                            chunk[static_cast<std::size_t>(ri)].slot_id * 10 + step + 1;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(step_tok_src.data(), vals.data(),
                                               static_cast<std::size_t>(fb.exec_slots) *
                                                   sizeof(int32_t),
                                               cudaMemcpyHostToDevice, s));
                    kernels::control::mtp_scatter_draft_step_tokens(
                        static_cast<const int32_t*>(step_tok_src.data()), fb.exec_slots,
                        MtpBatchStaging::k_max_steps, step,
                        moved.device_params()->out.draft_tokens, s);
                }
                return moved.launch_d2h_and_build_handle(fb, s);
            },
            [&](const spec::BatchProposeHandle& h, std::span<int32_t> tok, std::span<float> conf,
                std::span<int32_t> cnt) {
                moved.finish_outputs(h, tok, conf, cnt, stride, 0.8f);
            });

        for (int i = 0; i < b_req; ++i) {
            const int expect_cnt = 1 + (i % 3);
            SEPPIA_CHECK(out_counts[static_cast<std::size_t>(i)] == expect_cnt,
                         "staged count mismatch");
            for (int j = 0; j < expect_cnt; ++j) {
                SEPPIA_CHECK(out_toks[static_cast<std::size_t>(i * stride + j)] == i * 10 + j + 1,
                             "staged token mismatch");
                SEPPIA_CHECK(out_confs[static_cast<std::size_t>(i * stride + j)] == 0.8f,
                             "staged conf mismatch");
            }
        }
    }

    std::array<int, 8> warm_buckets{};
    constexpr std::array<int, 3> k_base{2, 4, 8};
    constexpr std::array<int, 3> k_req{3, 4, 10};
    const int n_warm = MtpBatchStaging::collect_warm_buckets(k_req, k_base, 12, warm_buckets);
    SEPPIA_CHECK(n_warm == 4 && warm_buckets[0] == 2 && warm_buckets[1] == 4 &&
                     warm_buckets[2] == 8 && warm_buckets[3] == 12,
                 "collect_warm_buckets deduplication");

    const std::array<spec::ObserveSlot, 2> obs_slots{
        spec::ObserveSlot{.slot_id = 0, .start_pos = 5, .offset_rows = 0, .accepted_tokens = 2},
        spec::ObserveSlot{.slot_id = 1, .start_pos = 7, .offset_rows = 2, .accepted_tokens = 1},
    };
    const std::array<int32_t, 3> obs_toks{11, 12, 13};
    const auto obs_plan = moved.analyze_observe_slots(obs_slots, obs_toks, pool, 32, 32, true);
    SEPPIA_CHECK(obs_plan.valid_slots == 2 && obs_plan.total_rows == 1 && obs_plan.can_batch,
                 "analyze_observe_slots");
    constexpr std::size_t k_fake_taps_bytes = 3u * 32u * sizeof(uint16_t);
    constexpr std::size_t k_fake_h_in_bytes = 1u * 32u * sizeof(uint16_t);
    cuda::Arena fake_taps(k_fake_taps_bytes);
    cuda::Arena fake_h_in(k_fake_h_in_bytes);
    CUDA_CHECK(cudaMemsetAsync(fake_taps.data(), 0, k_fake_taps_bytes, s));
    CUDA_CHECK(cudaMemsetAsync(fake_h_in.data(), 0, k_fake_h_in_bytes, s));
    std::array<int32_t, 4> obs_host_toks{};
    bool touched0 = false;
    const int kv_slots = moved.stage_observe_batch(
        obs_slots, obs_toks, static_cast<const uint16_t*>(fake_taps.data()), 32, pool, {}, -1,
        fake_h_in.data(), obs_host_toks.data(), s, &touched0);
    SEPPIA_CHECK(kv_slots == 1 && touched0 && obs_host_toks[0] == 11 &&
                     pool.slot(0).pending_h_pos == 5 && pool.slot(1).pending_h_pos == 6,
                 "stage_observe_batch");

    const std::array<spec::ProposeSlot, 1> one{spec::ProposeSlot{
        .slot_id = 0, .anchor_token_id = 42, .token_pos = 6, .max_draft_tokens = 2}};
    const auto fb = moved.filter_slots(one, pool, 2);
    const auto handle = moved.launch_d2h_and_build_handle(fb, s);
    moved.consume_device_draft(handle);
    moved.drain_in_flight();
}

void test_zero_vram_leak(cudaStream_t s) {
    auto run_cycle = [&] {
        MtpSlotPoolSpec spec{};
        spec.max_slots = 8;
        spec.min_slots = 2;
        spec.slot0_ctx_tokens = 512;
        spec.extra_slot_ctx_tokens = 256;
        spec.slot0_planes = MtpPlaneBytes{512u * 512u, 512u * 512u, 512u * 32u, 512u * 128u};
        spec.extra_planes = MtpPlaneBytes{256u * 512u, 256u * 512u, 256u * 32u, 256u * 128u};
        spec.pending_h_bytes = 256u * sizeof(uint16_t);
        spec.paged_kv = true;
        spec.kv_page_tokens = 16;

        MtpSlotPool pool;
        pool.init(spec, 8, std::numeric_limits<std::size_t>::max(), s);
        MtpBatchStaging staging;
        staging.init(s);
        staging.upload_inputs(s);
        staging.drain_in_flight();
    };

    run_cycle();
    cuda::sync_download(s);
    std::size_t free_before = 0;
    std::size_t total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    for (int iter = 0; iter < 4; ++iter) {
        run_cycle();
    }
    cuda::sync_download(s);
    std::size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    SEPPIA_CHECK(free_after == free_before, "MtpSlotPool + MtpBatchStaging VRAM leak detected");
    std::printf("[mtp_slot_pool] 0-leak verified: delta_free=%lld bytes\n",
                static_cast<long long>(free_after) - static_cast<long long>(free_before));
}

}  // namespace

int main() {
    auto stream = cuda::OwnedStream::create();
    test_paged_pool_and_gather(stream.get());
    test_nonpaged_pool_and_budget(stream.get());
    test_batch_staging_ragged_and_chunked(stream.get());
    test_zero_vram_leak(stream.get());
    std::printf("PASS test_mtp_slot_pool\n");
    return 0;
}
