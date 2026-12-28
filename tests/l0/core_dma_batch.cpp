#include "l0_harness.h"

#include "cuda/arena.h"
#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/dma.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "kernels/blas/blas.h"
#include "mem/layout.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

class StartGate {
  public:
    explicit StartGate(int target) : target_(target) {}

    void arrive_and_wait() {
        std::unique_lock lk(mu_);
        if (++arrived_ >= target_) {
            cv_.notify_all();
            return;
        }
        cv_.wait(lk, [&] { return arrived_ >= target_; });
    }

  private:
    const int target_;
    int arrived_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
};

void test_device_budget() {
    using namespace admission;
    int id = -1;
    CUDA_CHECK(cudaGetDevice(&id));
    const Resource device{ResourceKind::device, id};
    auto& ledger = cuda::memory_ledger();
    const auto owned = [&] {
        for (const auto& limit : ledger.snapshot().limits) {
            if (limit.resource == device) return limit.account.owned_bytes;
        }
        return std::size_t{0};
    };
    const auto effective_used = [&] {
        for (const auto& limit : ledger.snapshot().limits) {
            if (limit.resource == device) {
                return std::max(limit.account.owned_bytes, limit.account.observed_used_bytes);
            }
        }
        return std::size_t{0};
    };
    const Ledger::Budget base_budget(ledger, {{device, 0, {}}});
    ledger.refresh(cuda::observe_memory);
    const auto before = owned();
    {
        const auto base_used = effective_used();
        const Ledger::Budget budget(ledger, {{device, 0, base_used + 4096}});
        ledger.refresh(cuda::observe_memory);
        cuda::Arena arena(4096);
        void* const pointer = arena.data();
        CUDA_CHECK(cudaMemset(pointer, 0x5a, arena.capacity_bytes()));
        SEPPIA_TEST_EQ(owned(), before + 4096);
        SEPPIA_TEST_THROWS((void)cuda::DeviceBuffer(1), Exhausted);
        SEPPIA_TEST_THROWS(arena.resize(1), std::runtime_error);
        SEPPIA_TEST_EQ(arena.data(), pointer);
        unsigned char sentinel = 0;
        CUDA_CHECK(cudaMemcpy(&sentinel, arena.at(4095), 1, cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(sentinel, 0x5a);
        std::atomic<int> refused{0};
        std::thread worker([&] {
            CUDA_CHECK(cudaSetDevice(id));
            try {
                (void)cuda::DeviceBuffer(1);
            } catch (const Exhausted&) {
                ++refused;
            }
        });
        worker.join();
        SEPPIA_TEST_EQ(refused.load(), 1);
        SEPPIA_TEST_THROWS(arena.resize(4097, nullptr), Exhausted);
        SEPPIA_TEST_EQ(arena.capacity_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(owned(), before);
        cuda::DeviceBuffer reuse(4096);
        SEPPIA_TEST_EQ(owned(), before + 4096);
    }
    SEPPIA_TEST_EQ(owned(), before);
    {
        const auto base_used = effective_used();
        const Ledger::Budget budget(ledger, {{device, 0, base_used + 4096}});
        auto contiguous = cuda::Heap::make_fallback();
        contiguous.reserve(4096);
        SEPPIA_TEST_EQ(owned(), before + 4096);
        SEPPIA_TEST_THROWS((void)cuda::DeviceBuffer(1), Exhausted);
        contiguous.grow(4096);
        SEPPIA_TEST_EQ(owned(), before + 4096);
    }
    SEPPIA_TEST_EQ(owned(), before);
    if (const auto granule = cuda::vmm_granularity_bytes(id)) {
        const auto base_used = effective_used();
        const Ledger::Budget budget(ledger, {{device, 0, base_used + 2 * granule}});
        cuda::Heap source, target;
        source.reserve(3 * granule);
        target.reserve(2 * granule);
        SEPPIA_TEST_EQ(owned(), before);
        source.grow(granule);
        CUDA_CHECK(cudaMemset(source.base(), 0x42, granule));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        SEPPIA_TEST_THROWS(source.grow(3 * granule), Exhausted);
        SEPPIA_TEST_EQ(owned(), before + granule);
        SEPPIA_TEST_EQ(source.mapped_bytes(), granule);
        auto detached = source.detach_tail_chunks(0, granule);
        SEPPIA_TEST_EQ(owned(), before + granule);
        SEPPIA_TEST_THROWS((void)cuda::DeviceBuffer(granule + 1), Exhausted);
        target.attach_tail_chunks(std::move(detached));
        unsigned char sentinel = 0;
        CUDA_CHECK(cudaMemcpy(&sentinel, target.base(), 1, cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(sentinel, 0x42);
        SEPPIA_TEST_EQ(owned(), before + granule);
        target.grow(2 * granule);
        SEPPIA_TEST_EQ(owned(), before + 2 * granule);
        target.shrink(0);
        SEPPIA_TEST_EQ(owned(), before);
    }
    ledger.verify();
}

void test_prewarm_and_snapshot_concurrent(bool fast) {
    cuda::OwnedStream warm_stream = cuda::OwnedStream::create();
    kernels::blas::prewarm(0, warm_stream.get());
    cuda::sync_setup(warm_stream.get());

    VramScope vram;
    {
        constexpr int k_threads = 8;
        const int iters = fast ? 2 : 6;
        StartGate gate(k_threads);
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);

        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                cuda::OwnedStream st = cuda::OwnedStream::create();
                cuda::DeviceBuffer dx(std::size_t{16} * 16 * 2);
                cuda::DeviceBuffer dw(std::size_t{16} * 16 * 2);
                cuda::DeviceBuffer dy(std::size_t{16} * 16 * 4);
                cuda::DeviceBuffer ws(std::size_t{4} << 20);
                dx.zero_async(st.get());
                dw.zero_async(st.get());
                dy.zero_async(st.get());
                gate.arrive_and_wait();
                try {
                    for (int i = 0; i < iters; ++i) {
                        int before_dev = -1;
                        CUDA_CHECK(cudaGetDevice(&before_dev));
                        kernels::blas::prewarm(0, st.get());
                        kernels::blas::bf16_gemm(dx.data(), 16, dw.data(), 16, dy.data(), 16, true,
                                                 16, 16, 16, ws.data(), ws.bytes(), st.get());
                        const gpu::DeviceSnapshot snap = gpu::snapshot_device(0, 0, true);
                        if (snap.total_vram_bytes == 0 ||
                            snap.cuda_free_bytes > snap.total_vram_bytes ||
                            (snap.has_nvml_free && snap.nvml_free_bytes > snap.total_vram_bytes)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        const std::size_t usable = cuda::available_vram_above_floor(0, 0);
                        if (usable > snap.total_vram_bytes) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        int after_dev = -1;
                        CUDA_CHECK(cudaGetDevice(&after_dev));
                        if (after_dev != before_dev) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    cuda::sync_setup(st.get());
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& w : workers) w.join();
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);

        SEPPIA_TEST_THROWS((void)gpu::snapshot_device(-1, 0, true), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)gpu::snapshot_device(999, 0, true), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)cuda::available_vram_above_floor(999, 0), std::invalid_argument);
    }
    vram.check_clean("core_dma_batch_prewarm_snapshot");
}

void test_dma_batch_and_pinned_freshness() {
    GpuContext ctx;
    VramScope vram;
    {
        constexpr std::size_t k_ops_max = 129;
        constexpr std::size_t k_slot_bytes = 517;
        constexpr std::size_t k_stride = 528;
        const std::size_t total_bytes = k_ops_max * k_stride;

        auto pinned = cuda::try_pin(total_bytes);
        SEPPIA_TEST_CHECK(pinned.has_value());
        auto* h_ptr = reinterpret_cast<uint8_t*>(pinned->data());
        for (std::size_t i = 0; i < total_bytes; ++i) {
            h_ptr[i] = static_cast<uint8_t>((i * 41u + 13u) & 0xFFu);
        }

        void* d_host_ptr = pinned->device_ptr();
        pinned->unpin();
        SEPPIA_TEST_CHECK(pinned->device_ptr() == nullptr);
        SEPPIA_TEST_CHECK(pinned->pin(0, total_bytes));
        cuda::PinnedHost moved_ctor(std::move(*pinned));
        SEPPIA_TEST_CHECK(pinned->device_ptr() == nullptr);
        cuda::PinnedHost moved_assign;
        moved_assign = std::move(moved_ctor);
        SEPPIA_TEST_CHECK(moved_ctor.device_ptr() == nullptr);
        SEPPIA_TEST_CHECK(moved_assign.is_pinned());
        (void)d_host_ptr;

        cuda::DeviceBuffer d_dst(total_bytes);
        cuda::DmaBatch batch;

        for (std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{16},
                                  std::size_t{128}, std::size_t{129}}) {
            d_dst.zero_async(ctx.stream.get());
            std::vector<cuda::DmaCopy> ops(count);
            for (std::size_t i = 0; i < count; ++i) {
                ops[i] = cuda::DmaCopy{
                    static_cast<std::byte*>(d_dst.data()) + i * k_stride,
                    moved_assign.data() + i * k_stride,
                    k_slot_bytes,
                };
            }
            batch.copy_async(ops, ctx.stream.get());
            ctx.sync();
            if (count > 0) {
                std::vector<uint8_t> got(total_bytes, 0);
                CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), total_bytes, cudaMemcpyDeviceToHost));
                const auto* src_bytes = reinterpret_cast<const uint8_t*>(moved_assign.data());
                for (std::size_t i = 0; i < count; ++i) {
                    SEPPIA_TEST_CHECK(std::memcmp(got.data() + i * k_stride,
                                                  src_bytes + i * k_stride, k_slot_bytes) == 0);
                }
            }
        }

        {
            std::vector<uint8_t> pageable(k_slot_bytes, 0x7A);
            const std::array<cuda::DmaCopy, 3> edge_ops{
                cuda::DmaCopy{nullptr, nullptr, 0},
                cuda::DmaCopy{d_dst.data(), nullptr, 0},
                cuda::DmaCopy{d_dst.data(), pageable.data(), k_slot_bytes},
            };
            d_dst.zero_async(ctx.stream.get());
            batch.copy_async(edge_ops, ctx.stream.get());
            ctx.sync();
            std::vector<uint8_t> got(k_slot_bytes, 0);
            CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), k_slot_bytes, cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(got == pageable);

            const std::array<cuda::DmaCopy, 2> zero_only{
                cuda::DmaCopy{nullptr, nullptr, 0},
                cuda::DmaCopy{d_dst.data(), nullptr, 0},
            };
            batch.copy_async(zero_only, ctx.stream.get());
            ctx.sync();

            const cuda::DmaCopy bad_dst{nullptr, pageable.data(), 16};
            const cuda::DmaCopy bad_src{d_dst.data(), nullptr, 16};
            SEPPIA_TEST_THROWS(batch.copy_async(std::span(&bad_dst, 1), ctx.stream.get()),
                               std::invalid_argument);
            SEPPIA_TEST_THROWS(batch.copy_async(std::span(&bad_src, 1), ctx.stream.get()),
                               std::invalid_argument);
        }

        {
            cuda::PinnedHost h_in(k_slot_bytes);
            cuda::PinnedHost h_out(k_slot_bytes);
            cuda::DeviceBuffer d_mid(k_slot_bytes);
            auto* in_bytes = reinterpret_cast<uint8_t*>(h_in.data());
            auto* out_bytes = reinterpret_cast<uint8_t*>(h_out.data());
            for (std::size_t i = 0; i < k_slot_bytes; ++i) {
                in_bytes[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
                out_bytes[i] = 0;
            }
            d_mid.zero_async(ctx.stream.get());
            ctx.sync();

            const std::array<cuda::DmaCopy, 2> raw_chain{
                cuda::DmaCopy{d_mid.data(), h_in.data(), k_slot_bytes},
                cuda::DmaCopy{h_out.data(), d_mid.data(), k_slot_bytes},
            };
            batch.copy_async(raw_chain, ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(std::memcmp(out_bytes, in_bytes, k_slot_bytes) == 0);

            cuda::PinnedHost h_overwrite(k_slot_bytes);
            auto* overwrite_bytes = reinterpret_cast<uint8_t*>(h_overwrite.data());
            for (std::size_t i = 0; i < k_slot_bytes; ++i) {
                overwrite_bytes[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
                out_bytes[i] = 0;
            }
            const std::array<cuda::DmaCopy, 2> war_chain{
                cuda::DmaCopy{h_out.data(), d_mid.data(), k_slot_bytes},
                cuda::DmaCopy{d_mid.data(), h_overwrite.data(), k_slot_bytes},
            };
            batch.copy_async(war_chain, ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(std::memcmp(out_bytes, in_bytes, k_slot_bytes) == 0);
            std::vector<uint8_t> d_after(k_slot_bytes, 0);
            CUDA_CHECK(cudaMemcpy(d_after.data(), d_mid.data(), k_slot_bytes,
                                  cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(std::memcmp(d_after.data(), overwrite_bytes, k_slot_bytes) == 0);

            cuda::DmaBatch null_stream_batch;
            const cuda::DmaCopy null_op{d_mid.data(), h_in.data(), k_slot_bytes};
            null_stream_batch.copy_async(std::span(&null_op, 1), nullptr);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            SEPPIA_TEST_CHECK(!null_stream_batch.is_batch_disabled());
        }

        {
            perf::state().reset();
            cuda::DmaBatch fail_batch;
            fail_batch.force_batch_failure_for_test(true);
            const cuda::DmaCopy op{d_dst.data(), moved_assign.data(), k_slot_bytes};
            for (int r = 0; r < 10; ++r) {
                fail_batch.copy_async(std::span(&op, 1), ctx.stream.get());
            }
            ctx.sync();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
            SEPPIA_TEST_CHECK(fail_batch.is_batch_disabled());
            SEPPIA_TEST_EQ(test::perf_engine_note_count("dma_batch_fallback"), std::size_t{1});
            perf::state().reset_request();
            SEPPIA_TEST_EQ(test::perf_engine_note_count("dma_batch_fallback"), std::size_t{1});
#else
            SEPPIA_TEST_EQ(test::perf_engine_note_count("dma_batch_fallback"), std::size_t{0});
#endif
        }

        {
            cuda::DmaBatch alias_batch;
            alias_batch.force_device_alias_for_test(true);
            constexpr std::size_t k_interior_off = 4096;
            constexpr std::size_t k_chunk = 1537;
            SEPPIA_TEST_CHECK(k_interior_off + 2 * k_chunk <= total_bytes);
            d_dst.zero_async(ctx.stream.get());
            const std::array<cuda::DmaCopy, 2> h2d_ops{
                cuda::DmaCopy{
                    static_cast<std::byte*>(d_dst.data()) + k_interior_off,
                    moved_assign.data() + k_interior_off,
                    k_chunk,
                },
                cuda::DmaCopy{
                    static_cast<std::byte*>(d_dst.data()) + k_interior_off + k_chunk,
                    moved_assign.data() + k_interior_off + k_chunk,
                    k_chunk,
                },
            };
            alias_batch.copy_async(h2d_ops, ctx.stream.get());

            auto d2h_pinned = cuda::try_pin(total_bytes);
            SEPPIA_TEST_CHECK(d2h_pinned.has_value());
            std::memset(d2h_pinned->data(), 0, total_bytes);
            const std::array<cuda::DmaCopy, 2> d2h_ops{
                cuda::DmaCopy{
                    d2h_pinned->data() + k_interior_off,
                    static_cast<const std::byte*>(d_dst.data()) + k_interior_off,
                    k_chunk,
                },
                cuda::DmaCopy{
                    d2h_pinned->data() + k_interior_off + k_chunk,
                    static_cast<const std::byte*>(d_dst.data()) + k_interior_off + k_chunk,
                    k_chunk,
                },
            };
            alias_batch.copy_async(d2h_ops, ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(std::memcmp(d2h_pinned->data() + k_interior_off,
                                          moved_assign.data() + k_interior_off,
                                          2 * k_chunk) == 0);

            std::vector<uint8_t> pageable_src(k_chunk, 0x5Cu);
            std::vector<uint8_t> pageable_dst(k_chunk, 0x00u);
            d_dst.zero_async(ctx.stream.get());
            const cuda::DmaCopy pageable_h2d{d_dst.data(), pageable_src.data(), k_chunk};
            const cuda::DmaCopy pageable_d2h{pageable_dst.data(), d_dst.data(), k_chunk};
            alias_batch.copy_async(std::span(&pageable_h2d, 1), ctx.stream.get());
            alias_batch.copy_async(std::span(&pageable_d2h, 1), ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(pageable_dst == pageable_src);
            SEPPIA_TEST_CHECK(!alias_batch.is_batch_disabled());
        }

        {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            d_dst.zero_async(ctx.stream.get());
            ctx.sync();
            CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal));
            const cuda::DmaCopy op{d_dst.data(), moved_assign.data(), k_slot_bytes};
            batch.copy_async(std::span(&op, 1), ctx.stream.get());
            CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
            ctx.sync();
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));

            std::vector<uint8_t> got(k_slot_bytes, 0);
            CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), k_slot_bytes, cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(std::memcmp(got.data(), moved_assign.data(), k_slot_bytes) == 0);
        }
    }
    vram.check_clean("core_dma_batch_ops");
}

void test_pack_plan_coalesced_and_segment_cursor() {
    GpuContext ctx;
    VramScope vram;
    {
        constexpr int k_planes = 4;
        constexpr int k_mapped_pages = 4096;
        constexpr std::size_t k_page_bytes = 256;
        constexpr std::size_t k_plane_bytes = static_cast<std::size_t>(k_mapped_pages) * k_page_bytes;

        std::vector<cuda::DeviceBuffer> src_planes;
        std::vector<cuda::DeviceBuffer> dst_planes;
        src_planes.reserve(k_planes);
        dst_planes.reserve(k_planes);
        std::vector<std::vector<uint8_t>> host_src(k_planes);
        for (int p = 0; p < k_planes; ++p) {
            src_planes.emplace_back(k_plane_bytes);
            dst_planes.emplace_back(k_plane_bytes);
            host_src[static_cast<std::size_t>(p)].resize(k_plane_bytes);
            auto& hs = host_src[static_cast<std::size_t>(p)];
            for (std::size_t i = 0; i < k_plane_bytes; ++i) {
                hs[i] = static_cast<uint8_t>(((i * 31u) + static_cast<std::size_t>(p) * 97u + 7u) &
                                             0xFFu);
            }
            CUDA_CHECK(cudaMemcpyAsync(src_planes[static_cast<std::size_t>(p)].data(), hs.data(),
                                       k_plane_bytes, cudaMemcpyHostToDevice, ctx.stream.get()));
        }
        ctx.sync();

        {
            cuda::PackPlan oob_plan;
            const std::array<int32_t, 2> neg_pid{0, -1};
            const std::array<int32_t, 2> hi_pid{0, k_mapped_pages};
            const std::array<int32_t, 2> way_hi{1, k_mapped_pages + 50};
            SEPPIA_TEST_THROWS(
                cuda::append_coalesced_plane_segments(oob_plan, src_planes[0].data(), k_page_bytes,
                                                      neg_pid, k_mapped_pages),
                std::out_of_range);
            SEPPIA_TEST_THROWS(
                cuda::append_coalesced_plane_segments(oob_plan, src_planes[0].data(), k_page_bytes,
                                                      hi_pid, k_mapped_pages),
                std::out_of_range);
            SEPPIA_TEST_THROWS(
                cuda::append_coalesced_plane_segments(oob_plan, src_planes[0].data(), k_page_bytes,
                                                      way_hi, k_mapped_pages),
                std::out_of_range);
        }

        {
            std::vector<int32_t> contig(k_mapped_pages);
            for (int i = 0; i < k_mapped_pages; ++i) contig[static_cast<std::size_t>(i)] = i;
            cuda::PackPlan plan;
            for (int p = 0; p < k_planes; ++p) {
                cuda::append_coalesced_plane_segments(plan, src_planes[static_cast<std::size_t>(p)].data(),
                                                      k_page_bytes, contig, k_mapped_pages);
            }
            SEPPIA_TEST_EQ(plan.segments.size(), static_cast<std::size_t>(k_planes));
            SEPPIA_TEST_EQ(plan.total_bytes, static_cast<std::size_t>(k_planes) * k_plane_bytes);

            cuda::DeviceBuffer full_stage(plan.total_bytes);
            cuda::SegmentCursor cur(plan.segments);
            std::vector<cuda::DmaCopy> ops;
            const std::size_t n = cur.next_pack_ops(full_stage.data(), plan.total_bytes, ops);
            SEPPIA_TEST_EQ(n, plan.total_bytes);
            SEPPIA_TEST_CHECK(ops.size() <= static_cast<std::size_t>(k_planes));
            SEPPIA_TEST_CHECK(cur.done());
        }

        std::vector<std::vector<int32_t>> cases;
        cases.push_back({});
        cases.push_back({17});
        cases.push_back({3, 4, 5, 6, 7});
        cases.push_back({0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 20, 21, 22});
        cases.push_back({0, 2, 4, 6, 8, 1, 3, 5, 7, 9, 11});
        {
            std::vector<int32_t> big_contig(513);
            for (int i = 0; i < 513; ++i) big_contig[static_cast<std::size_t>(i)] = i + 100;
            cases.push_back(std::move(big_contig));
        }

        cuda::DmaBatch batch;
        for (const std::vector<int32_t>& pids : cases) {
            cuda::PackPlan src_plan;
            cuda::PackPlan dst_plan;
            for (int p = 0; p < k_planes; ++p) {
                const auto pi = static_cast<std::size_t>(p);
                dst_planes[pi].zero_async(ctx.stream.get());
                cuda::append_coalesced_plane_segments(src_plan, src_planes[pi].data(), k_page_bytes,
                                                      pids, k_mapped_pages);
                cuda::append_coalesced_plane_segments(dst_plan, dst_planes[pi].data(), k_page_bytes,
                                                      pids, k_mapped_pages);
            }
            SEPPIA_TEST_EQ(src_plan.total_bytes, dst_plan.total_bytes);
            if (src_plan.total_bytes == 0) {
                cuda::SegmentCursor cur(src_plan.segments);
                SEPPIA_TEST_CHECK(cur.done());
                continue;
            }

            constexpr std::size_t k_odd_chunk = 1021;
            cuda::DeviceBuffer stage(k_odd_chunk);
            cuda::SegmentCursor pack_cur(src_plan.segments);
            cuda::SegmentCursor unpack_cur(dst_plan.segments);
            std::vector<cuda::DmaCopy> ops;
            std::size_t moved = 0;
            while (moved < src_plan.total_bytes) {
                const std::size_t take = std::min(k_odd_chunk, src_plan.total_bytes - moved);
                const std::size_t p_n = pack_cur.next_pack_ops(stage.data(), take, ops);
                SEPPIA_TEST_EQ(p_n, take);
                batch.copy_async(ops, ctx.stream.get());
                const std::size_t u_n = unpack_cur.next_unpack_ops(stage.data(), take, ops);
                SEPPIA_TEST_EQ(u_n, take);
                batch.copy_async(ops, ctx.stream.get());
                moved += take;
            }
            SEPPIA_TEST_CHECK(pack_cur.done() && unpack_cur.done());
            ctx.sync();

            for (int p = 0; p < k_planes; ++p) {
                const auto pi = static_cast<std::size_t>(p);
                std::vector<uint8_t> got(k_plane_bytes, 0);
                CUDA_CHECK(cudaMemcpy(got.data(), dst_planes[pi].data(), k_plane_bytes,
                                      cudaMemcpyDeviceToHost));
                for (int32_t pid : pids) {
                    const std::size_t off = static_cast<std::size_t>(pid) * k_page_bytes;
                    SEPPIA_TEST_CHECK(
                        std::memcmp(got.data() + off, host_src[pi].data() + off, k_page_bytes) == 0);
                }
            }
        }
    }
    vram.check_clean("core_dma_batch_pack_plan");
}

void test_dma_batch_shared_src_broadcast() {
    GpuContext ctx;
    VramScope vram;
    {
        constexpr std::size_t k_bytes = 4096;
        std::vector<uint8_t> h_src0(k_bytes);
        std::vector<uint8_t> h_src1(k_bytes);
        for (std::size_t i = 0; i < k_bytes; ++i) {
            h_src0[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
            h_src1[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);
        }
        cuda::DeviceBuffer d_src0(k_bytes);
        cuda::DeviceBuffer d_src1(k_bytes);
        cuda::DeviceBuffer d_dst_a(k_bytes);
        cuda::DeviceBuffer d_dst_b(k_bytes);
        cuda::DeviceBuffer d_dst_c(k_bytes);
        d_src0.copy_from_host_async(h_src0.data(), k_bytes, ctx.stream.get());
        d_src1.copy_from_host_async(h_src1.data(), k_bytes, ctx.stream.get());
        d_dst_a.zero_async(ctx.stream.get());
        d_dst_b.zero_async(ctx.stream.get());
        d_dst_c.zero_async(ctx.stream.get());

        cuda::DmaBatch batch;
        const std::array<cuda::DmaCopy, 3> ops{{
            {d_dst_a.data(), d_src0.data(), k_bytes},
            {d_dst_b.data(), d_src0.data(), k_bytes},
            {d_dst_c.data(), d_src1.data(), k_bytes},
        }};
        batch.copy_async(ops, ctx.stream.get());
        ctx.sync();

        std::vector<uint8_t> got_a(k_bytes, 0);
        std::vector<uint8_t> got_b(k_bytes, 0);
        std::vector<uint8_t> got_c(k_bytes, 0);
        CUDA_CHECK(cudaMemcpy(got_a.data(), d_dst_a.data(), k_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_b.data(), d_dst_b.data(), k_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_c.data(), d_dst_c.data(), k_bytes, cudaMemcpyDeviceToHost));
        SEPPIA_TEST_CHECK(std::memcmp(got_a.data(), h_src0.data(), k_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(got_b.data(), h_src0.data(), k_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(got_c.data(), h_src1.data(), k_bytes) == 0);
    }
    vram.check_clean("core_dma_batch_shared_src_broadcast");
}

void test_blas_gemm_m_invariance() {
    GpuContext ctx;
    VramScope vram;
    {
        int major = 0;
        int minor = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
        const int cc = major * 10 + minor;

        struct Shape {
            int n;
            int k;
        };
        const std::array<Shape, 4> shapes{{
            {1536, 256},
            {1024, 256},
            {256, 512},
            {256, 256},
        }};
        const std::array<int, 8> ms{{16, 48, 64, 128, 240, 256, 512, 544}};
        constexpr int k_max_m = 544;
        cuda::DeviceBuffer ws(kernels::blas::k_default_workspace_bytes);

        for (const Shape& s : shapes) {
            std::vector<uint16_t> h_x_bf16(static_cast<std::size_t>(k_max_m) * s.k);
            std::vector<uint16_t> h_w_bf16(static_cast<std::size_t>(s.n) * s.k);
            for (std::size_t i = 0; i < h_x_bf16.size(); ++i) {
                const uint16_t sign = static_cast<uint16_t>(((i * 13u) & 1u) << 15u);
                const uint16_t exp = static_cast<uint16_t>((124u + (i % 4u)) << 7u);
                const uint16_t mant = static_cast<uint16_t>((i * 29u) & 0x7Fu);
                h_x_bf16[i] = static_cast<uint16_t>(sign | exp | mant);
            }
            for (std::size_t i = 0; i < h_w_bf16.size(); ++i) {
                const uint16_t sign = static_cast<uint16_t>(((i * 17u) & 1u) << 15u);
                const uint16_t exp = static_cast<uint16_t>((124u + (i % 4u)) << 7u);
                const uint16_t mant = static_cast<uint16_t>((i * 43u) & 0x7Fu);
                h_w_bf16[i] = static_cast<uint16_t>(sign | exp | mant);
            }

            cuda::DeviceBuffer d_x(h_x_bf16.size() * sizeof(uint16_t));
            cuda::DeviceBuffer d_w(h_w_bf16.size() * sizeof(uint16_t));
            cuda::DeviceBuffer d_y_ref(static_cast<std::size_t>(k_max_m) * s.n * sizeof(uint16_t));
            cuda::DeviceBuffer d_y_cur(static_cast<std::size_t>(k_max_m) * s.n * sizeof(uint16_t));
            d_x.copy_from_host_async(h_x_bf16.data(), d_x.bytes(), ctx.stream.get());
            d_w.copy_from_host_async(h_w_bf16.data(), d_w.bytes(), ctx.stream.get());

            kernels::blas::bf16_gemm(d_x.data(), s.k, d_w.data(), s.k, d_y_ref.data(), s.n, false,
                                     k_max_m, s.n, s.k, ws.data(), ws.bytes(), ctx.stream.get());
            ctx.sync();
            std::vector<uint16_t> h_ref(static_cast<std::size_t>(k_max_m) * s.n);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref.data(), d_y_ref.bytes(),
                                  cudaMemcpyDeviceToHost));

            for (int m : ms) {
                d_y_cur.zero_async(ctx.stream.get());
                kernels::blas::bf16_gemm(d_x.data(), s.k, d_w.data(), s.k, d_y_cur.data(), s.n,
                                         false, m, s.n, s.k, ws.data(), ws.bytes(),
                                         ctx.stream.get());
                ctx.sync();
                const std::size_t cmp_bytes =
                    static_cast<std::size_t>(m) * static_cast<std::size_t>(s.n) * sizeof(uint16_t);
                std::vector<uint16_t> h_cur(static_cast<std::size_t>(m) * s.n);
                CUDA_CHECK(cudaMemcpy(h_cur.data(), d_y_cur.data(), cmp_bytes,
                                      cudaMemcpyDeviceToHost));
                SEPPIA_TEST_CHECK(std::memcmp(h_cur.data(), h_ref.data(), cmp_bytes) == 0);
            }

            if (cc >= 89) {
                std::vector<uint8_t> h_x_fp8(static_cast<std::size_t>(k_max_m) * s.k);
                std::vector<uint8_t> h_w_fp8(static_cast<std::size_t>(s.n) * s.k);
                for (std::size_t i = 0; i < h_x_fp8.size(); ++i) {
                    const uint8_t sign = static_cast<uint8_t>(((i * 19u) & 1u) << 7u);
                    const uint8_t mag = static_cast<uint8_t>(0x28u + (i % 24u));
                    h_x_fp8[i] = static_cast<uint8_t>(sign | mag);
                }
                for (std::size_t i = 0; i < h_w_fp8.size(); ++i) {
                    const uint8_t sign = static_cast<uint8_t>(((i * 23u) & 1u) << 7u);
                    const uint8_t mag = static_cast<uint8_t>(0x28u + (i % 24u));
                    h_w_fp8[i] = static_cast<uint8_t>(sign | mag);
                }
                cuda::DeviceBuffer d_xf(h_x_fp8.size());
                cuda::DeviceBuffer d_wf(h_w_fp8.size());
                d_xf.copy_from_host_async(h_x_fp8.data(), d_xf.bytes(), ctx.stream.get());
                d_wf.copy_from_host_async(h_w_fp8.data(), d_wf.bytes(), ctx.stream.get());

                SEPPIA_TEST_CHECK(kernels::blas::fp8_gemm(
                    d_xf.data(), s.k, d_wf.data(), s.k, d_y_ref.data(), s.n, false, k_max_m, s.n,
                    s.k, true, ws.data(), ws.bytes(), ctx.stream.get()));
                ctx.sync();
                CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref.data(), d_y_ref.bytes(),
                                      cudaMemcpyDeviceToHost));

                for (int m : ms) {
                    d_y_cur.zero_async(ctx.stream.get());
                    SEPPIA_TEST_CHECK(kernels::blas::fp8_gemm(
                        d_xf.data(), s.k, d_wf.data(), s.k, d_y_cur.data(), s.n, false, m, s.n,
                        s.k, true, ws.data(), ws.bytes(), ctx.stream.get()));
                    ctx.sync();
                    const std::size_t cmp_bytes = static_cast<std::size_t>(m) *
                                                  static_cast<std::size_t>(s.n) * sizeof(uint16_t);
                    std::vector<uint16_t> h_cur(static_cast<std::size_t>(m) * s.n);
                    CUDA_CHECK(cudaMemcpy(h_cur.data(), d_y_cur.data(), cmp_bytes,
                                          cudaMemcpyDeviceToHost));
                    SEPPIA_TEST_CHECK(std::memcmp(h_cur.data(), h_ref.data(), cmp_bytes) == 0);
                }
            }
        }
    }
    vram.check_clean("core_dma_batch_blas_m_invariance");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("core_dma_batch", [fast] {
        test_device_budget();
        test_prewarm_and_snapshot_concurrent(fast);
        test_dma_batch_and_pinned_freshness();
        test_pack_plan_coalesced_and_segment_cursor();
        test_dma_batch_shared_src_broadcast();
        test_blas_gemm_m_invariance();
    });
}
