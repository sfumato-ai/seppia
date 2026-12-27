#include "core/cuda_check.h"
#include "core/doorbell.h"
#include "core/pinned_ring.h"
#include "core/stream.h"
#include "core/uploader.h"
#include "dma_stream_hazard_kernels.h"
#include "l0_harness.h"
#include "models/common/kv_resident.h"
#include "models/common/logprob_capture.h"
#include "models/common/sampler.h"
#include "models/common/spec/suffix_drafter.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test;
using namespace seppia::test::l0;
using namespace seppia::test::dma_hazard;

namespace {

constexpr uint64_t k_delay_cycles = 6'000'000ULL;
constexpr std::size_t k_elems = 4096;

uint32_t expected_word(std::size_t i, uint32_t seed) noexcept {
    return seed ^ static_cast<uint32_t>(i * 2654435761u);
}

void test_pinned_ring_h2d_poison_under_delay() {
    auto copy_stream = cuda::OwnedStream::create();
    DeviceArray<uint64_t> sink = DeviceArray<uint64_t>::uninit(1);
    DeviceArray<uint32_t> dev0 = DeviceArray<uint32_t>::uninit(k_elems);
    DeviceArray<uint32_t> dev1 = DeviceArray<uint32_t>::uninit(k_elems);
    DeviceArray<uint32_t> dev2 = DeviceArray<uint32_t>::uninit(k_elems);

    auto ring = cuda::PinnedRing<uint32_t>::create(2, k_elems, 0, cuda::PinMode::allow_unpinned);
    SEPPIA_TEST_EQ(ring.slot_count(), std::size_t{2});

    constexpr uint32_t k_seed0 = 0x13579BDFu;
    constexpr uint32_t k_seed1 = 0x2468ACE0u;
    constexpr uint32_t k_seed2 = 0xA5A55A5Au;

    launch_clock_delay(k_delay_cycles, sink.get(), copy_stream.get());
    {
        auto s0 = ring.acquire();
        for (std::size_t i = 0; i < k_elems; ++i) s0.span()[i] = expected_word(i, k_seed0);
        s0.copy_h2d_and_commit(dev0.get(), k_elems, copy_stream.get());
    }
    {
        auto s1 = ring.acquire();
        for (std::size_t i = 0; i < k_elems; ++i) s1.span()[i] = expected_word(i, k_seed1);
        s1.copy_h2d_and_commit(dev1.get(), k_elems, copy_stream.get());
    }
    // Re-acquiring slot 0 while copy_stream is delayed MUST await slot 0's event before poison.
    {
        auto s0_reuse = ring.acquire();
        for (std::size_t i = 0; i < k_elems; ++i) s0_reuse.span()[i] = expected_word(i, k_seed2);
        s0_reuse.copy_h2d_and_commit(dev2.get(), k_elems, copy_stream.get());
    }
    cuda::sync_download(copy_stream.get());

    const auto out0 = dev0.download();
    const auto out1 = dev1.download();
    const auto out2 = dev2.download();
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(out0[i], expected_word(i, k_seed0));
        SEPPIA_TEST_EQ(out1[i], expected_word(i, k_seed1));
        SEPPIA_TEST_EQ(out2[i], expected_word(i, k_seed2));
    }
    emit_matrix_ledger("dma_stream_hazard_contract", "M5", "pinned_ring",
                       "h2d_immediate_poison_delayed", true, "zero_ulp", 3);
}

void test_pinned_ring_d2h_and_unwind() {
    auto copy_stream = cuda::OwnedStream::create();
    DeviceArray<uint64_t> sink = DeviceArray<uint64_t>::uninit(1);
    DeviceArray<uint32_t> src_dev = DeviceArray<uint32_t>::uninit(k_elems);
    DeviceArray<uint32_t> dst_dev = DeviceArray<uint32_t>::uninit(k_elems);

    constexpr uint32_t k_seed = 0x55AA33CCu;
    launch_clock_delay(k_delay_cycles, sink.get(), copy_stream.get());
    launch_fill_pattern(src_dev.get(), k_elems, k_seed, copy_stream.get());

    auto ring = cuda::PinnedRing<uint32_t>::create(2, k_elems, 0, cuda::PinMode::allow_unpinned);
    std::size_t d2h_idx = 0;
    {
        auto slot = ring.acquire();
        std::memset(slot.data(), 0xCC, slot.size_bytes());
        d2h_idx = slot.slot_index();
        slot.copy_d2h_and_commit(src_dev.get(), k_elems, copy_stream.get());
    }
    const auto host_view = ring.wait_slot_read(d2h_idx);
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(host_view[i], expected_word(i, k_seed));
    }

    // Exception unwind mid-DMA must drain copy_stream before ring/host buffer destruction.
    bool caught = false;
    try {
        auto ephemeral_ring =
            cuda::PinnedRing<uint32_t>::create(2, k_elems, 0, cuda::PinMode::allow_unpinned);
        launch_clock_delay(k_delay_cycles, sink.get(), copy_stream.get());
        auto slot = ephemeral_ring.acquire();
        for (std::size_t i = 0; i < k_elems; ++i) slot.span()[i] = expected_word(i, k_seed ^ 7u);
        slot.enqueue_h2d(dst_dev.get(), k_elems, copy_stream.get());
        throw std::runtime_error("simulated mid-dma cancel");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    SEPPIA_TEST_CHECK(caught);
    const auto out = dst_dev.download();
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(out[i], expected_word(i, k_seed ^ 7u));
    }

    // Disjoint slot exclusivity: double-leasing an active slot must fail closed.
    bool double_lease_rejected = false;
    {
        auto s0 = ring.acquire();
        auto s1 = ring.acquire();
        SEPPIA_TEST_CHECK(s0.slot_index() != s1.slot_index());
        try {
            auto bad = ring.acquire();
            (void)bad;
        } catch (const std::runtime_error&) {
            double_lease_rejected = true;
        }
    }
    SEPPIA_TEST_CHECK(double_lease_rejected);

    emit_matrix_ledger("dma_stream_hazard_contract", "M10", "dma_slot_unwind",
                       "d2h_and_exception_unwind_drain", true, "state_conservation", 3);
    emit_matrix_ledger("dma_stream_hazard_contract", "M10", "pinned_ring_exclusivity",
                       "double_lease_reject", false, "exception", 1);
}

void test_stream_drain_unwind() {
    auto stream = cuda::OwnedStream::create();
    DeviceArray<uint64_t> sink = DeviceArray<uint64_t>::uninit(1);
    DeviceArray<uint32_t> dev = DeviceArray<uint32_t>::uninit(k_elems);
    DeviceArray<uint32_t> dev_s0 = DeviceArray<uint32_t>::uninit(k_elems);
    constexpr uint32_t k_seed = 0xCAFEBABEu;
    constexpr uint32_t k_seed_s0 = 0x0DEF5000u;

    cuda::PinnedHost host_stage(k_elems * sizeof(uint32_t));
    auto* words = reinterpret_cast<uint32_t*>(host_stage.data());

    bool caught = false;
    try {
        for (std::size_t i = 0; i < k_elems; ++i) words[i] = expected_word(i, k_seed);
        cuda::StreamDrain drain(stream.get(), 0);
        launch_clock_delay(k_delay_cycles, sink.get(), stream.get());
        CUDA_CHECK(cudaMemcpyAsync(dev.get(), words, k_elems * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream.get()));
        throw std::runtime_error("simulated stream unwind");
    } catch (const std::runtime_error&) {
        caught = true;
        std::memset(words, 0xEF, k_elems * sizeof(uint32_t));
    }
    SEPPIA_TEST_CHECK(caught);
    const auto out = dev.download();
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(out[i], expected_word(i, k_seed));
    }

    // Default stream (nullptr == CUDA stream 0) MUST arm and drain on unwind.
    bool caught_s0 = false;
    try {
        for (std::size_t i = 0; i < k_elems; ++i) words[i] = expected_word(i, k_seed_s0);
        cuda::StreamDrain drain(nullptr, 0);
        launch_clock_delay(k_delay_cycles, sink.get(), nullptr);
        CUDA_CHECK(cudaMemcpyAsync(dev_s0.get(), words, k_elems * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, nullptr));
        throw std::runtime_error("simulated default-stream unwind");
    } catch (const std::runtime_error&) {
        caught_s0 = true;
        std::memset(words, 0xAB, k_elems * sizeof(uint32_t));
    }
    SEPPIA_TEST_CHECK(caught_s0);
    const auto out_s0 = dev_s0.download();
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(out_s0[i], expected_word(i, k_seed_s0));
    }

    emit_matrix_ledger("dma_stream_hazard_contract", "M10", "stream_drain",
                       "armed_unwind_before_host_free_and_stream0", true, "zero_ulp", 4);
}

void test_dma_slot_default_stream_and_cross_stream_affinity() {
    auto s1 = cuda::OwnedStream::create();
    auto s2 = cuda::OwnedStream::create();
    DeviceArray<uint64_t> sink = DeviceArray<uint64_t>::uninit(1);
    DeviceArray<uint32_t> dev_s0 = DeviceArray<uint32_t>::uninit(k_elems);
    DeviceArray<uint32_t> dev1 = DeviceArray<uint32_t>::uninit(k_elems);
    DeviceArray<uint32_t> dev2 = DeviceArray<uint32_t>::uninit(k_elems);

    auto ring = cuda::PinnedRing<uint32_t>::create(1, k_elems, 0, cuda::PinMode::allow_unpinned);
    SEPPIA_TEST_EQ(ring.ready_count(), std::size_t{1});

    // 1. DmaSlot unwind on default stream (nullptr == stream 0) MUST drain before slot reuse.
    constexpr uint32_t k_seed_s0 = 0x11223344u;
    bool caught_s0 = false;
    try {
        launch_clock_delay(k_delay_cycles, sink.get(), nullptr);
        auto slot = ring.acquire();
        for (std::size_t i = 0; i < k_elems; ++i) slot.span()[i] = expected_word(i, k_seed_s0);
        slot.enqueue_h2d(dev_s0.get(), k_elems, nullptr);
        throw std::runtime_error("simulated default-stream dma unwind");
    } catch (const std::runtime_error&) {
        caught_s0 = true;
        auto poison = ring.acquire();
        std::fill(poison.span().begin(), poison.span().end(), 0xBAD0F00Du);
    }
    SEPPIA_TEST_CHECK(caught_s0);
    SEPPIA_TEST_EQ(ring.ready_count(), std::size_t{1});
    const auto out_s0 = dev_s0.download();
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(out_s0[i], expected_word(i, k_seed_s0));
    }

    // 2. Cross-stream enqueue (s1 -> s2) MUST fail closed and unwind-drain s1.
    constexpr uint32_t k_seed_enq = 0x55667788u;
    bool caught_cross_enq = false;
    try {
        launch_clock_delay(k_delay_cycles, sink.get(), s1.get());
        auto slot = ring.acquire();
        for (std::size_t i = 0; i < k_elems; ++i) slot.span()[i] = expected_word(i, k_seed_enq);
        slot.enqueue_h2d(dev1.get(), k_elems, s1.get());
        slot.enqueue_h2d(dev2.get(), k_elems, s2.get());
    } catch (const std::runtime_error&) {
        caught_cross_enq = true;
        auto poison = ring.acquire();
        std::fill(poison.span().begin(), poison.span().end(), 0xFEEDFACEu);
    }
    SEPPIA_TEST_CHECK(caught_cross_enq);
    SEPPIA_TEST_EQ(ring.ready_count(), std::size_t{1});
    const auto out_enq = dev1.download();
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(out_enq[i], expected_word(i, k_seed_enq));
    }

    // 3. Cross-stream commit (s1 -> s2) MUST fail closed and unwind-drain s1.
    constexpr uint32_t k_seed_com = 0x99AABBCCu;
    bool caught_cross_com = false;
    try {
        launch_clock_delay(k_delay_cycles, sink.get(), s1.get());
        auto slot = ring.acquire();
        for (std::size_t i = 0; i < k_elems; ++i) slot.span()[i] = expected_word(i, k_seed_com);
        slot.enqueue_h2d(dev1.get(), k_elems, s1.get());
        slot.commit(s2.get());
    } catch (const std::runtime_error&) {
        caught_cross_com = true;
        auto poison = ring.acquire();
        std::fill(poison.span().begin(), poison.span().end(), 0xCAFE0000u);
    }
    SEPPIA_TEST_CHECK(caught_cross_com);
    SEPPIA_TEST_EQ(ring.ready_count(), std::size_t{1});
    const auto out_com = dev1.download();
    for (std::size_t i = 0; i < k_elems; ++i) {
        SEPPIA_TEST_EQ(out_com[i], expected_word(i, k_seed_com));
    }

    emit_matrix_ledger("dma_stream_hazard_contract", "M10", "dma_slot_stream_affinity",
                       "stream0_unwind_and_cross_stream_fail_closed", true, "zero_ulp", 6);
}

void test_doorbell_gpu_roundtrip_and_abort_recover() {
    auto stream = cuda::OwnedStream::create();
    DeviceArray<uint64_t> sink = DeviceArray<uint64_t>::uninit(1);
    DeviceArray<uint32_t> obs_done = DeviceArray<uint32_t>::zeroed(1);
    std::atomic<uint32_t> observed_meta{0};
    std::atomic<int> rings_served{0};

    cuda::Doorbell<kernels::moe::MoeBell> bell(0, [&](const kernels::moe::MoeBell& b) {
        observed_meta.store(b.meta, std::memory_order_release);
        rings_served.fetch_add(1, std::memory_order_relaxed);
    });

    constexpr uint32_t k_ticket = 1u;
    constexpr uint32_t k_meta = (4u << 16) | (2u << 8) | 1u;
    {
        auto scope = bell.open_window();
        launch_clock_delay(k_delay_cycles / 2, sink.get(), stream.get());
        launch_ring_doorbell(bell.device_ptr(), k_ticket, k_meta, 200'000'000ULL, obs_done.get(),
                             stream.get());
        auto ev = cuda::Event::create(cudaEventDisableTiming);
        ev.record(stream.get());
        scope.commit(ev);
    }
    SEPPIA_TEST_EQ(rings_served.load(), 1);
    SEPPIA_TEST_EQ(observed_meta.load(), k_meta);
    SEPPIA_TEST_EQ(obs_done.download()[0], k_ticket);

    // Uncommitted scope unwind MUST set bell->abort=1 and fail closed until recover().
    {
        auto scope = bell.open_window();
        SEPPIA_TEST_CHECK(bell.is_window_active());
    }
    SEPPIA_TEST_CHECK(!bell.is_window_active());
    SEPPIA_TEST_EQ(bell.host_ptr()->abort, uint32_t{1});

    bool rejected_after_abort = false;
    try {
        auto bad = bell.open_window();
        (void)bad;
    } catch (const std::runtime_error&) {
        rejected_after_abort = true;
    }
    SEPPIA_TEST_CHECK(rejected_after_abort);

    bell.recover(nullptr);
    SEPPIA_TEST_EQ(bell.host_ptr()->abort, uint32_t{0});

    // commit_stream(nullptr) MUST synchronize default stream 0 so the delayed ring is served 1/1.
    observed_meta.store(0u, std::memory_order_release);
    rings_served.store(0, std::memory_order_release);
    DeviceArray<uint32_t> obs_done_s0 = DeviceArray<uint32_t>::zeroed(1);
    constexpr uint32_t k_meta_s0 = (7u << 16) | (3u << 8) | 2u;
    {
        auto scope = bell.open_window();
        launch_clock_delay(k_delay_cycles / 2, sink.get(), nullptr);
        launch_ring_doorbell(bell.device_ptr(), k_ticket, k_meta_s0, 200'000'000ULL,
                             obs_done_s0.get(), nullptr);
        scope.commit_stream(nullptr);
    }
    SEPPIA_TEST_EQ(rings_served.load(), 1);
    SEPPIA_TEST_EQ(observed_meta.load(), k_meta_s0);
    SEPPIA_TEST_EQ(obs_done_s0.download()[0], k_ticket);

    emit_matrix_ledger("dma_stream_hazard_contract", "M10", "doorbell",
                       "gpu_sys_fence_and_abort_recover_and_stream0", true, "state_conservation",
                       6);
    emit_matrix_ledger("dma_stream_hazard_contract", "M10", "doorbell",
                       "fail_closed_post_abort", false, "exception", 1);
}

void test_skewed_multistream_live_owners() {
    auto compute_stream = cuda::OwnedStream::create();
    auto copy_stream = cuda::OwnedStream::create();
    DeviceArray<uint64_t> sink = DeviceArray<uint64_t>::uninit(1);

    // 1. Live KvResident with skewed delayed compute_stream.
    {
        const std::array<model::KvResidentPlaneSpec, 2> planes{{
            {.k_page_stride_bytes = 2048, .v_page_stride_bytes = 2048, .aux_page_stride_bytes = 0,
             .sparse_block_tokens = 4},
            {.k_page_stride_bytes = 2048, .v_page_stride_bytes = 2048, .aux_page_stride_bytes = 0,
             .sparse_block_tokens = 4},
        }};
        model::KvResidentConfig cfg{};
        cfg.num_layers = 2;
        cfg.max_pages = 128;
        cfg.resident_pages = 1024;
        cfg.initial_pages = 16;
        cfg.max_active_slots = 1;
        cfg.max_selected_blocks_per_row = 32;
        cfg.max_step_rows = 4;
        cfg.prefill_stage_pages = 8;
        cfg.planes = planes;

        launch_clock_delay(k_delay_cycles / 2, sink.get(), compute_stream.get());
        model::KvResident kv;
        kv.init(cfg, compute_stream.get());
        SEPPIA_TEST_CHECK(kv.is_active());
        (void)kv.ensure_pages(64, compute_stream.get());
        const std::array<int32_t, 4> inv_ids{0, 1, 2, 3};
        kv.invalidate_pages(inv_ids, compute_stream.get());
        kv.reset_maps(compute_stream.get());
        kv.release();
    }

    // 2. Live Sampler on delayed compute_stream.
    {
        constexpr int k_vocab = 256;
        models::Sampler sampler;
        sampler.init(k_vocab, 2, 2, compute_stream.get());
        std::vector<float> logits_host(static_cast<std::size_t>(k_vocab), -10.0f);
        logits_host[42] = 10.0f;
        DeviceArray<float> logits_dev(logits_host);
        launch_clock_delay(k_delay_cycles / 2, sink.get(), compute_stream.get());
        models::SlotSampling sc{};
        const auto res = sampler.sample_single_logits(0, logits_dev.get(), k_vocab, sc, nullptr, 0,
                                                      compute_stream.get());
        SEPPIA_TEST_EQ(res.token_id, 42);
    }

    // 3. Live LogprobCapture (PinnedRing<float>) on delayed compute_stream.
    {
        constexpr int k_vocab = 64;
        models::LogprobCapture cap;
        std::string err;
        SEPPIA_TEST_CHECK(cap.init(k_vocab, 3, 2, k_vocab, &err));
        std::vector<float> logits_host(static_cast<std::size_t>(k_vocab), 0.0f);
        logits_host[7] = 5.0f;
        DeviceArray<float> logits_dev(logits_host);
        launch_clock_delay(k_delay_cycles / 2, sink.get(), compute_stream.get());
        cap.capture(logits_dev.get(), compute_stream.get());
        const std::array<int32_t, 1> toks{7};
        int emitted = 0;
        cap.drain(toks, [&](std::span<const TokenLogprob> stats) {
            emitted = static_cast<int>(stats.size());
            SEPPIA_TEST_EQ(stats[0].token_id, 7);
            SEPPIA_TEST_CHECK(stats[0].logprob < 0.0f && stats[0].logprob > -1.0f);
        });
        SEPPIA_TEST_EQ(emitted, 1);
    }

    // 4. Live Uploader staging upload onto delayed copy_stream.
    {
        constexpr std::size_t k_bytes = std::size_t{512} << 10;
        std::vector<uint32_t> host_src(k_bytes / sizeof(uint32_t));
        for (std::size_t i = 0; i < host_src.size(); ++i) {
            host_src[i] = expected_word(i, 0x9E3779B9u);
        }
        DeviceArray<uint32_t> dst = DeviceArray<uint32_t>::uninit(host_src.size());
        cuda::Uploader uploader(std::size_t{256} << 10, 2);
        launch_clock_delay(k_delay_cycles / 2, sink.get(), copy_stream.get());
        const std::array<cuda::UploadSlice, 1> slices{{
            cuda::UploadSlice{
                .file = nullptr,
                .file_offset_bytes = 0,
                .size_bytes = k_bytes,
                .dst_dev = dst.get(),
                .host_src = reinterpret_cast<const std::byte*>(host_src.data()),
            },
        }};
        const auto stats = uploader.upload(slices, copy_stream.get());
        SEPPIA_TEST_EQ(stats.bytes, k_bytes);
        // Immediate poison of host_src after upload() returns to verify Uploader synced/staged safely.
        std::fill(host_src.begin(), host_src.end(), 0xDEADDEADu);
        cuda::sync_download(copy_stream.get());
        const auto out = dst.download();
        for (std::size_t i = 0; i < out.size(); ++i) {
            SEPPIA_TEST_EQ(out[i], expected_word(i, 0x9E3779B9u));
        }
    }

    // 5. Live SuffixDrafter (PinnedRing<int32_t> + ActivityFence) on delayed compute_stream.
    {
        draft::Settings ds{};
        ds.max_tokens = 8;
        auto drafter = draft::make_suffix_drafter(ds, 1024, compute_stream.get(), 1024);
        const std::vector<int32_t> prompt{10, 20, 30, 40, 50, 60, 70, 10, 20, 30};
        launch_clock_delay(k_delay_cycles / 2, sink.get(), compute_stream.get());
        drafter->note_prompt(prompt, nullptr, 0, compute_stream.get());
        const auto prop = drafter->propose(40, static_cast<int>(prompt.size()), 0.0f, 0,
                                           compute_stream.get());
        SEPPIA_TEST_CHECK(prop.tokens_dev != nullptr);
        // Destroy drafter immediately while delayed stream runs to verify PinnedRing/Event drain.
        drafter.reset();
    }

    emit_matrix_ledger("dma_stream_hazard_contract", "M5", "skewed_multistream",
                       "kv_resident_sampler_logprob_uploader_drafter", true, "zero_ulp", 5);
}

}  // namespace

int main() {
    return run_gpu("dma_stream_hazard_contract", [] {
        test_pinned_ring_h2d_poison_under_delay();
        test_pinned_ring_d2h_and_unwind();
        test_stream_drain_unwind();
        test_dma_slot_default_stream_and_cross_stream_affinity();
        test_doorbell_gpu_roundtrip_and_abort_recover();
        test_skewed_multistream_live_owners();
    });
}
