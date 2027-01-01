#include "cuda/check.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "l0_harness.h"
#include "seppia/tier.h"
#include "tier/disk.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::byte> make_pattern(std::size_t bytes, uint8_t seed) {
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        out[i] = static_cast<std::byte>((i * 31u + seed) & 0xFFu);
    }
    return out;
}

void test_cross_stream_handoff_and_chunked_rollback() {
    using namespace seppia;
    test::l0::VramScope vram_guard;
    constexpr std::size_t k_blob_bytes = 256u << 10;
    constexpr std::size_t k_budget_bytes = std::size_t{4} << 20;

    tier::Settings settings{};
    settings.host_mode = tier::HostMode::fixed_bytes;
    settings.host_budget_bytes = k_budget_bytes;
    tier::Fingerprint fp{};
    fp.model_hash = 0x517A0001ULL;
    auto store = tier::make(settings, fp, k_blob_bytes);
    SEPPIA_TEST_CHECK(store != nullptr);

    cuda::OwnedStream compute_stream = cuda::OwnedStream::create();
    cuda::OwnedStream aux_stream = cuda::OwnedStream::create();
    cuda::Event handoff_ev = cuda::Event::create(cudaEventDisableTiming);
    cuda::Event restore_ev = cuda::Event::create(cudaEventDisableTiming);

    const auto pat_a = make_pattern(k_blob_bytes, 0x11);
    const auto pat_b = make_pattern(k_blob_bytes, 0x77);
    cuda::DeviceBuffer dev_src(k_blob_bytes);
    cuda::DeviceBuffer dev_dst(k_blob_bytes);
    CUDA_CHECK(cudaMemcpyAsync(dev_src.data(), pat_b.data(), k_blob_bytes, cudaMemcpyHostToDevice,
                               compute_stream.get()));
    cuda::sync_setup(compute_stream.get());

    auto make_entry = [](int32_t seed) {
        tier::Entry e{};
        e.tokens = {seed, seed + 1, seed + 2, seed + 3};
        return e;
    };

    const std::array<ConstDeviceSpan, 1> src_spans{
        ConstDeviceSpan{dev_src.data(), k_blob_bytes, k_blob_bytes, 1}};
    const auto id_b = store->park(make_entry(10), src_spans, compute_stream.get());
    SEPPIA_TEST_CHECK(id_b.has_value());
    cuda::sync_setup(compute_stream.get());

    std::vector<std::byte> verify_buf(k_blob_bytes);
    for (int iter = 0; iter < 8; ++iter) {
        CUDA_CHECK(cudaMemcpyAsync(dev_dst.data(), pat_a.data(), k_blob_bytes,
                                   cudaMemcpyHostToDevice, compute_stream.get()));
        handoff_ev.record(compute_stream.get());
        handoff_ev.wait(aux_stream.get());

        const bool ok = store->restore_chunked(
            *id_b, k_blob_bytes,
            [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream s) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev_dst.data()) + off, src, len,
                                           cudaMemcpyHostToDevice, s));
                return true;
            },
            aux_stream.get());
        SEPPIA_TEST_CHECK(ok);
        restore_ev.record(aux_stream.get());
        restore_ev.wait(compute_stream.get());

        CUDA_CHECK(cudaMemcpyAsync(verify_buf.data(), dev_dst.data(), k_blob_bytes,
                                   cudaMemcpyDeviceToHost, compute_stream.get()));
        cuda::sync_download(compute_stream.get());
        SEPPIA_TEST_CHECK(verify_buf == pat_b);
    }

    int park_chunks_seen = 0;
    const auto failed_id = store->park_chunked(
        make_entry(99), k_blob_bytes,
        [&](std::size_t off, std::size_t len, std::byte* dst, bool, Stream s) {
            ++park_chunks_seen;
            CUDA_CHECK(cudaMemcpyAsync(dst, static_cast<const std::byte*>(dev_src.data()) + off,
                                       len, cudaMemcpyDeviceToHost, s));
            return false;
        },
        aux_stream.get());
    SEPPIA_TEST_CHECK(!failed_id.has_value());
    SEPPIA_TEST_EQ(park_chunks_seen, 1);
    SEPPIA_TEST_EQ(store->stats().host->slots_used, 1);

    std::atomic<uint8_t> cancel_flag{static_cast<uint8_t>(CancelReason::client_disconnect)};
    SEPPIA_TEST_CHECK(!store->restore_chunked(
        *id_b, k_blob_bytes,
        [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream s) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev_dst.data()) + off, src, len,
                                       cudaMemcpyHostToDevice, s));
            return true;
        },
        aux_stream.get(), CancelToken{&cancel_flag}));

    SEPPIA_TEST_CHECK(!store->restore_chunked(
        *id_b, k_blob_bytes,
        [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream s) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev_dst.data()) + off, src, len,
                                       cudaMemcpyHostToDevice, s));
            return false;
        },
        aux_stream.get()));

    store->remove(*id_b);
    SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);

    dev_src.reset();
    dev_dst.reset();
    store.reset();
    cuda::sync_setup(compute_stream.get());
    cuda::sync_setup(aux_stream.get());
    vram_guard.check_clean("cross_stream_handoff");
}

}  // namespace

int main() {
    if (!seppia::test::l0::require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("tier_disk_pinned", [] {
        namespace fs = std::filesystem;
        using namespace seppia;

        test::TempDir tmp("seppia_test_tier_disk_pinned");
        const fs::path& dir = tmp.path();

        tier::Fingerprint fp{};
        fp.model_hash = 0xCAFEBABE12345678ULL;
        fp.policy_hash = 0x11223344ULL;

        cuda::OwnedStream stream = cuda::OwnedStream::create();

        constexpr std::size_t k_contig_bytes = 65536;
        constexpr std::size_t k_rows = 32;
        constexpr std::size_t k_row_bytes = 512;
        constexpr std::size_t k_stride_bytes = 768;
        constexpr std::size_t k_strided_alloc_bytes = k_rows * k_stride_bytes;
        constexpr std::size_t k_total_bytes = k_contig_bytes + k_rows * k_row_bytes;

        const auto src_contig = make_pattern(k_contig_bytes, 7);
        const auto src_strided = make_pattern(k_strided_alloc_bytes, 19);

        cuda::DeviceBuffer dev_src_c(k_contig_bytes);
        cuda::DeviceBuffer dev_src_s(k_strided_alloc_bytes);
        cuda::DeviceBuffer dev_dst_c(k_contig_bytes);
        cuda::DeviceBuffer dev_dst_s(k_strided_alloc_bytes);

        CUDA_CHECK(cudaMemcpyAsync(dev_src_c.data(), src_contig.data(), k_contig_bytes,
                                   cudaMemcpyHostToDevice, stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dev_src_s.data(), src_strided.data(), k_strided_alloc_bytes,
                                   cudaMemcpyHostToDevice, stream.get()));
        cuda::sync_setup(stream.get());

        const std::vector<ConstDeviceSpan> src_spans = {
            ConstDeviceSpan{dev_src_c.data(), k_contig_bytes, k_contig_bytes, 1},
            ConstDeviceSpan{dev_src_s.data(), k_row_bytes, k_stride_bytes, k_rows},
        };
        const std::vector<DeviceSpan> dst_spans = {
            DeviceSpan{dev_dst_c.data(), k_contig_bytes, k_contig_bytes, 1},
            DeviceSpan{dev_dst_s.data(), k_row_bytes, k_stride_bytes, k_rows},
        };

        auto verify_dst = [&]() {
            cuda::sync_download(stream.get());
            std::vector<std::byte> got_c(k_contig_bytes);
            std::vector<std::byte> got_s(k_strided_alloc_bytes);
            CUDA_CHECK(cudaMemcpy(got_c.data(), dev_dst_c.data(), k_contig_bytes,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_s.data(), dev_dst_s.data(), k_strided_alloc_bytes,
                                  cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(got_c == src_contig);
            for (std::size_t r = 0; r < k_rows; ++r) {
                for (std::size_t c = 0; c < k_row_bytes; ++c) {
                    const std::size_t idx = r * k_stride_bytes + c;
                    SEPPIA_TEST_CHECK(got_s[idx] == src_strided[idx]);
                }
            }
        };

        {
            tier::Settings disk_only{};
            disk_only.host_mode = tier::HostMode::disabled;
            disk_only.disk_dir = dir;
            disk_only.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(disk_only, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            perf::state().reset();
            tier::Entry warmed{{10, 20, 30, 40, 50}, {1, 2}, {3, 4}, true};
            const auto id = store->park(std::move(warmed), src_spans, stream.get());
            SEPPIA_TEST_CHECK(id.has_value());
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_d2h"), std::size_t{0});

            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(*id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            verify_dst();
        }

        {
            tier::Settings host_and_disk{};
            host_and_disk.host_mode = tier::HostMode::fixed_bytes;
            host_and_disk.host_budget_bytes = std::size_t{4} << 20;
            host_and_disk.disk_dir = dir;
            host_and_disk.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(host_and_disk, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60};
            const auto first = store->find_prefix(prompt, 4);
            SEPPIA_TEST_CHECK(first.has_value());
            SEPPIA_TEST_CHECK(first->resident == tier::Location::disk);
            SEPPIA_TEST_CHECK(store->stats().host.has_value());
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);

            perf::state().reset();
            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(first->id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 1);
            verify_dst();

            const auto second = store->find_prefix(prompt, 4);
            SEPPIA_TEST_CHECK(second.has_value());
            SEPPIA_TEST_CHECK(second->resident == tier::Location::host_ram);

            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(second->id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            verify_dst();
        }

        {
            tier::Settings tiny_host{};
            tiny_host.host_mode = tier::HostMode::fixed_bytes;
            tiny_host.host_budget_bytes = 4096;
            tiny_host.disk_dir = dir;
            tiny_host.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(tiny_host, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60};
            const auto match = store->find_prefix(prompt, 4);
            SEPPIA_TEST_CHECK(match.has_value());
            SEPPIA_TEST_CHECK(match->resident == tier::Location::disk);

            perf::state().reset();
            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(match->id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);
            verify_dst();
        }

        {
            constexpr std::size_t k_big_contig_bytes = std::size_t{8} << 20;
            constexpr std::size_t k_big_rows = 256;
            constexpr std::size_t k_big_row_bytes = 8192;
            constexpr std::size_t k_big_stride_bytes = 12288;
            constexpr std::size_t k_big_strided_alloc_bytes = k_big_rows * k_big_stride_bytes;
            constexpr std::size_t k_big_total_bytes =
                k_big_contig_bytes + k_big_rows * k_big_row_bytes;

            const auto big_c = make_pattern(k_big_contig_bytes, 41);
            const auto big_s = make_pattern(k_big_strided_alloc_bytes, 73);
            cuda::DeviceBuffer d_src_c(k_big_contig_bytes);
            cuda::DeviceBuffer d_src_s(k_big_strided_alloc_bytes);
            cuda::DeviceBuffer d_dst_c(k_big_contig_bytes);
            cuda::DeviceBuffer d_dst_s(k_big_strided_alloc_bytes);
            CUDA_CHECK(cudaMemcpyAsync(d_src_c.data(), big_c.data(), k_big_contig_bytes,
                                       cudaMemcpyHostToDevice, stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_src_s.data(), big_s.data(), k_big_strided_alloc_bytes,
                                       cudaMemcpyHostToDevice, stream.get()));
            cuda::sync_setup(stream.get());

            const std::vector<ConstDeviceSpan> big_src = {
                ConstDeviceSpan{d_src_c.data(), k_big_contig_bytes, k_big_contig_bytes, 1},
                ConstDeviceSpan{d_src_s.data(), k_big_row_bytes, k_big_stride_bytes, k_big_rows},
            };
            const std::vector<DeviceSpan> big_dst = {
                DeviceSpan{d_dst_c.data(), k_big_contig_bytes, k_big_contig_bytes, 1},
                DeviceSpan{d_dst_s.data(), k_big_row_bytes, k_big_stride_bytes, k_big_rows},
            };

            const fs::path staged_dir = dir / "staged";
            tier::Settings staged_cfg{};
            staged_cfg.host_mode = tier::HostMode::disabled;
            staged_cfg.disk_dir = staged_dir;
            staged_cfg.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(staged_cfg, fp, k_big_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            std::optional<uint64_t> id;
            {
                test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "6");
                perf::state().reset();
                id = store->park(tier::Entry{{99, 100, 101, 102}, {}, {}, false}, big_src,
                                 stream.get());
                SEPPIA_TEST_CHECK(id.has_value());
                SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_d2h"), std::size_t{0});

                d_dst_c.zero_async(stream.get());
                d_dst_s.zero_async(stream.get());
                SEPPIA_TEST_CHECK(store->restore(*id, big_dst, stream.get()));
                SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
                cuda::sync_download(stream.get());
            }

            std::vector<std::byte> got_c(k_big_contig_bytes);
            std::vector<std::byte> got_s(k_big_strided_alloc_bytes);
            CUDA_CHECK(
                cudaMemcpy(got_c.data(), d_dst_c.data(), k_big_contig_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_s.data(), d_dst_s.data(), k_big_strided_alloc_bytes,
                                  cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(got_c == big_c);
            for (std::size_t r = 0; r < k_big_rows; ++r) {
                for (std::size_t c = 0; c < k_big_row_bytes; ++c) {
                    const std::size_t idx = r * k_big_stride_bytes + c;
                    SEPPIA_TEST_CHECK(got_s[idx] == big_s[idx]);
                }
            }

            {
                test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
                perf::state().reset();
                d_dst_c.zero_async(stream.get());
                d_dst_s.zero_async(stream.get());
                SEPPIA_TEST_CHECK(store->restore(*id, big_dst, stream.get()));
                SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{1});
            }
        }

        {
            test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
            tier::Settings fixed_cfg{};
            fixed_cfg.host_mode = tier::HostMode::fixed_bytes;
            fixed_cfg.host_budget_bytes = std::size_t{4} << 20;
            bool threw_with_reason = false;
            try {
                (void)tier::make(fixed_cfg, fp, std::size_t{1} << 20);
            } catch (const std::runtime_error& e) {
                const std::string msg = e.what();
                threw_with_reason = msg.find("exceeds host pin limit") != std::string::npos;
            }
            SEPPIA_TEST_CHECK(threw_with_reason);
        }

        {
            test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "8");
            test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "4");
            test::ScopedEnv headroom_env("SEPPIA_HOST_PIN_HEADROOM_MB", "8");
            perf::state().reset();
            tier::Settings auto_cfg{};
            auto_cfg.host_mode = tier::HostMode::auto_size;
            auto_cfg.planned_host_budget_bytes = std::size_t{4} << 20;
            auto store = tier::make(auto_cfg, fp, std::size_t{1} << 20);
            SEPPIA_TEST_CHECK(store == nullptr);
            SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_disabled"), std::size_t{1});
            SEPPIA_TEST_CHECK(
                test::perf_engine_note_reason("tier_host_disabled").find("safe host pin budget is 0") !=
                std::string::npos);
        }

        {
            perf::state().reset();
            tier::Settings zero_cfg{};
            zero_cfg.host_mode = tier::HostMode::auto_size;
            zero_cfg.planned_host_budget_bytes = 0;
            zero_cfg.disk_dir = dir;
            zero_cfg.disk_budget_bytes = std::size_t{64} << 20;
            auto store = tier::make(zero_cfg, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);
            SEPPIA_TEST_CHECK(!store->stats().host.has_value());
            SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_disabled"), std::size_t{1});
        }

        {
            const fs::path spill_dir = dir / "host_spill_exception";
            tier::Settings spill_cfg{};
            spill_cfg.host_mode = tier::HostMode::fixed_bytes;
            spill_cfg.host_budget_bytes = k_total_bytes + 4096;
            spill_cfg.disk_dir = spill_dir;
            spill_cfg.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(spill_cfg, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            bool threw = false;
            try {
                (void)store->park_chunked(
                    tier::Entry{{1, 2, 3}, {}, {}, false}, k_total_bytes,
                    [](std::size_t, std::size_t, std::byte*, bool, Stream) -> bool {
                        throw std::runtime_error("injected write_chunk failure");
                    },
                    stream.get());
            } catch (const std::runtime_error&) {
                threw = true;
            }
            SEPPIA_TEST_CHECK(threw);
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);
            SEPPIA_TEST_EQ(store->stats().host->used_bytes, std::size_t{0});

            const auto id1 =
                store->park(tier::Entry{{10, 11, 12, 13}, {}, {}, false}, src_spans, stream.get());
            SEPPIA_TEST_CHECK(id1.has_value());
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 1);
            SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);

            const auto id2 =
                store->park(tier::Entry{{20, 21, 22, 23}, {}, {}, false}, src_spans, stream.get());
            SEPPIA_TEST_CHECK(id2.has_value());
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 1);
            SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);

            const auto spilled =
                store->find_prefix(std::vector<int32_t>{10, 11, 12, 13, 14}, 3);
            SEPPIA_TEST_CHECK(spilled.has_value());
            SEPPIA_TEST_CHECK(spilled->resident == tier::Location::disk);
            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(spilled->id, dst_spans, stream.get()));
            verify_dst();

            SEPPIA_TEST_CHECK(store->flush_to_disk() >= std::size_t{1});
            store->clear(tier::TierMask::l2_ram);
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);
            SEPPIA_TEST_CHECK(store->stats().disk->slots_used >= 1);
            store->clear(tier::TierMask::l3_disk);
            SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);
        }

        {
            const fs::path stream_dir = dir / "chunked_stream";
            constexpr std::size_t k_stream_bytes = (std::size_t{9} << 20) + 512u;
            const auto pat = make_pattern(k_stream_bytes, 0x63);
            cuda::DeviceBuffer d_src(k_stream_bytes);
            cuda::DeviceBuffer d_dst(k_stream_bytes);
            CUDA_CHECK(cudaMemcpyAsync(d_src.data(), pat.data(), k_stream_bytes,
                                       cudaMemcpyHostToDevice, stream.get()));
            cuda::sync_setup(stream.get());

            tier::Settings cfg{};
            cfg.host_mode = tier::HostMode::disabled;
            cfg.disk_dir = stream_dir;
            cfg.disk_budget_bytes = std::size_t{32} << 20;
            auto store = tier::make(cfg, fp, k_stream_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            std::size_t chunks = 0;
            std::size_t max_chunk = 0;
            const auto id = store->park_chunked(
                tier::Entry{{70, 71, 72, 73}, {}, {}, false}, k_stream_bytes,
                [&](std::size_t off, std::size_t len, std::byte* dst, bool, Stream s) {
                    ++chunks;
                    max_chunk = std::max(max_chunk, len);
                    CUDA_CHECK(cudaMemcpyAsync(dst, static_cast<const std::byte*>(d_src.data()) + off,
                                               len, cudaMemcpyDeviceToHost, s));
                    return true;
                },
                stream.get());
            SEPPIA_TEST_CHECK(id.has_value());
            SEPPIA_TEST_CHECK(chunks >= 3u);
            SEPPIA_TEST_CHECK(max_chunk <= (std::size_t{4} << 20));

            d_dst.zero_async(stream.get());
            const std::array<DeviceSpan, 1> dst_span{
                DeviceSpan{d_dst.data(), k_stream_bytes, k_stream_bytes, 1}};
            SEPPIA_TEST_CHECK(store->restore(*id, dst_span, stream.get()));
            cuda::sync_download(stream.get());
            std::vector<std::byte> got(k_stream_bytes);
            CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), k_stream_bytes, cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(got == pat);

            {
                test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "1");
                test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
                perf::state().reset();
                const std::array<ConstDeviceSpan, 1> src_span{
                    ConstDeviceSpan{d_src.data(), k_stream_bytes, k_stream_bytes, 1}};
                SEPPIA_TEST_CHECK(
                    !store->park(tier::Entry{{80, 81, 82}, {}, {}, false}, src_span, stream.get())
                         .has_value());
                SEPPIA_TEST_CHECK(!store->restore(*id, dst_span, stream.get()));
                SEPPIA_TEST_CHECK(
                    !store->park_chunked(
                             tier::Entry{{83, 84, 85}, {}, {}, false}, k_stream_bytes,
                             [](std::size_t, std::size_t, std::byte*, bool, Stream) { return true; },
                             stream.get())
                         .has_value());
                SEPPIA_TEST_CHECK(test::perf_note_count("tier_disk_host_ram_low") >= 1u);
            }
        }

        test_cross_stream_handoff_and_chunked_rollback();
    });
}
