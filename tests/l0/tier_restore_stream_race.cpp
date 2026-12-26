#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/stream.h"
#include "l0_common.h"
#include "seppia/tier.h"
#include "tier/internal.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

std::vector<std::byte> make_bytes(std::size_t n, uint8_t seed) {
    std::vector<std::byte> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::byte>((i * 29u + seed) & 0xFFu);
    }
    return out;
}

tier::Entry make_entry(int32_t tag) {
    tier::Entry e{};
    e.tokens = {tag, tag + 1, tag + 2, tag + 3};
    return e;
}

class RotatingSpill final : public tier::Store {
  public:
    enum class Mode { replace, incomplete, duplicate, complete };
    static constexpr std::size_t k_bytes = std::size_t{64} << 10;
    Mode mode = Mode::replace;
    std::shared_ptr<const tier::Meta> source = std::make_shared<const tier::Meta>(
        tier::Meta{7, make_entry(41), k_bytes, tier::Location::disk});
    std::vector<std::byte> original = make_bytes(k_bytes, 1);
    std::vector<std::byte> replacement = make_bytes(k_bytes, 2);

    tier::Kind kind() const noexcept override { return tier::Kind::disk; }
    std::optional<tier::PrefixMatch> find_prefix(std::span<const int32_t>, int, uint64_t,
                                                 std::span<const tier::ImageDigest>) const override {
        return tier::PrefixMatch{source->id, 4, tier::Location::disk};
    }
    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        return id == source->id ? source : nullptr;
    }
    std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t) override { return {}; }
    std::optional<uint64_t> park_bytes(tier::Entry, std::span<const std::byte>, uint64_t) override {
        return {};
    }
    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }
    bool restore_bytes(uint64_t, std::span<std::byte>) override { return false; }
    void remove(uint64_t) override {}
    void clear(tier::TierMask) override {}
    tier::Stats stats() const override { return {}; }

    bool restore_chunked(uint64_t id, std::size_t bytes, const ChunkReader& read, Stream stream,
                         CancelToken) override {
        if (id != source->id || bytes != k_bytes) return false;
        const auto& data = mode == Mode::replace ? original : replacement;
        const auto half = k_bytes / 2;
        if (!read(0, half, data.data(), false, stream)) return false;
        if (mode == Mode::incomplete) return true;
        const auto offset = mode == Mode::duplicate ? 0u : half;
        if (!read(offset, half, data.data() + half, false, stream)) return false;
        if (mode == Mode::replace) source = std::make_shared<const tier::Meta>(*source);
        return true;
    }
};

void test_promotion_requires_same_generation_and_all_bytes() {
    test::l0::VramScope vram_guard;
    constexpr auto bytes = RotatingSpill::k_bytes;
    for (const bool promote : {true, false}) {
        auto disk = std::make_unique<RotatingSpill>();
        auto& spill = *disk;
        auto host = tier::open_host(promote ? 2 * bytes : bytes / 2, std::move(disk));
        const auto prior = spill.source;
        const auto hit = host->find_prefix(prior->entry.tokens, 1).value();
        auto stream = cuda::OwnedStream::create();
        cuda::DeviceBuffer dev(bytes);
        const auto restore = [&] {
            return host->restore_chunked(
                hit.id, bytes,
                [&](std::size_t off, std::size_t len, const std::byte* ptr, bool pinned, Stream s) {
                    SEPPIA_TEST_EQ(pinned, false);
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev.data()) + off, ptr, len,
                                               cudaMemcpyHostToDevice, s));
                    cuda::sync_setup(s);
                    return true;
                },
                stream.get());
        };
        SEPPIA_TEST_CHECK(!restore());
        SEPPIA_TEST_CHECK(spill.source != prior);
        SEPPIA_TEST_EQ(spill.source->id, prior->id);
        SEPPIA_TEST_EQ(host->stats().host->slots_used, 0);
        SEPPIA_TEST_EQ(host->find_prefix(prior->entry.tokens, 1)->id, hit.id);
        if (promote) {
            for (const auto mode : {RotatingSpill::Mode::incomplete, RotatingSpill::Mode::duplicate}) {
                spill.mode = mode;
                SEPPIA_TEST_THROWS(restore(), std::invalid_argument);
                SEPPIA_TEST_EQ(host->stats().host->slots_used, 0);
            }
        }
        spill.mode = RotatingSpill::Mode::complete;
        SEPPIA_TEST_CHECK(restore());
        SEPPIA_TEST_EQ(host->stats().host->slots_used, promote ? 1 : 0);
        std::vector<std::byte> got(bytes);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), dev.data(), bytes, cudaMemcpyDeviceToHost, stream.get()));
        cuda::sync_download(stream.get());
        SEPPIA_TEST_CHECK(got == spill.replacement);
    }
    vram_guard.check_clean("promotion_generation");
}

void test_cross_stream_handoff_and_chunked_rollback() {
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

    const auto pat_a = make_bytes(k_blob_bytes, 0x11);
    const auto pat_b = make_bytes(k_blob_bytes, 0x77);
    cuda::DeviceBuffer dev_src(k_blob_bytes);
    cuda::DeviceBuffer dev_dst(k_blob_bytes);
    CUDA_CHECK(cudaMemcpyAsync(dev_src.data(), pat_b.data(), k_blob_bytes, cudaMemcpyHostToDevice,
                               compute_stream.get()));
    cuda::sync_setup(compute_stream.get());

    const std::array<ConstDeviceSpan, 1> src_spans{
        ConstDeviceSpan{dev_src.data(), k_blob_bytes, k_blob_bytes, 1}};
    const auto id_b = store->park(make_entry(10), src_spans, compute_stream.get());
    SEPPIA_TEST_CHECK(id_b.has_value());
    cuda::sync_setup(compute_stream.get());

    std::vector<std::byte> verify_buf(k_blob_bytes);
    for (int iter = 0; iter < 16; ++iter) {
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
    const bool cancelled_ok = store->restore_chunked(
        *id_b, k_blob_bytes,
        [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream s) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev_dst.data()) + off, src, len,
                                       cudaMemcpyHostToDevice, s));
            return true;
        },
        aux_stream.get(), CancelToken{&cancel_flag});
    SEPPIA_TEST_CHECK(!cancelled_ok);

    const bool failed_restore = store->restore_chunked(
        *id_b, k_blob_bytes,
        [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream s) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev_dst.data()) + off, src, len,
                                       cudaMemcpyHostToDevice, s));
            return false;
        },
        aux_stream.get());
    SEPPIA_TEST_CHECK(!failed_restore);

    store->remove(*id_b);
    SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);

    dev_src.reset();
    dev_dst.reset();
    store.reset();
    cuda::sync_setup(compute_stream.get());
    cuda::sync_setup(aux_stream.get());
    vram_guard.check_clean("cross_stream_handoff");
}

void test_concurrent_host_ram_restore_vs_park_remove_clear() {
    test::l0::VramScope vram_guard;
    constexpr std::size_t k_blob_bytes = 64u << 10;
    constexpr std::size_t k_budget_bytes = std::size_t{2} << 20;

    tier::Settings settings{};
    settings.host_mode = tier::HostMode::fixed_bytes;
    settings.host_budget_bytes = k_budget_bytes;
    tier::Fingerprint fp{};
    fp.model_hash = 0x517A0002ULL;
    auto store = tier::make(settings, fp, k_blob_bytes);
    SEPPIA_TEST_CHECK(store != nullptr);

    std::atomic<int> errors{0};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> workers;
    workers.reserve(4);
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t] {
            try {
                CUDA_CHECK(cudaSetDevice(0));
                cuda::OwnedStream stream = cuda::OwnedStream::create();
                cuda::DeviceBuffer dev_buf(k_blob_bytes);
                const auto pat = make_bytes(k_blob_bytes, static_cast<uint8_t>(20 + t));
                CUDA_CHECK(cudaMemcpyAsync(dev_buf.data(), pat.data(), k_blob_bytes,
                                           cudaMemcpyHostToDevice, stream.get()));
                cuda::sync_setup(stream.get());

                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();

                for (int i = 0; i < 40; ++i) {
                    const int32_t tag = 100 + (i % 4) * 10;
                    if ((t & 1) == 0) {
                        const std::vector<int32_t> q{tag, tag + 1, tag + 2, tag + 3, 999};
                        if (const auto m = store->find_prefix(q, 2)) {
                            (void)store->restore_chunked(
                                m->id, k_blob_bytes,
                                [&](std::size_t off, std::size_t len, const std::byte* src, bool,
                                    Stream s) {
                                    CUDA_CHECK(cudaMemcpyAsync(
                                        static_cast<std::byte*>(dev_buf.data()) + off, src, len,
                                        cudaMemcpyHostToDevice, s));
                                    return true;
                                },
                                stream.get());
                            cuda::sync_setup(stream.get());
                        }
                    } else {
                        (void)store->park_chunked(
                            make_entry(tag), k_blob_bytes,
                            [&](std::size_t off, std::size_t len, std::byte* dst, bool, Stream s) {
                                CUDA_CHECK(cudaMemcpyAsync(
                                    dst, static_cast<const std::byte*>(dev_buf.data()) + off, len,
                                    cudaMemcpyDeviceToHost, s));
                                return true;
                            },
                            stream.get());
                        if ((i % 13) == 0) store->clear(tier::TierMask::l2_ram);
                    }
                }
                cuda::sync_setup(stream.get());
            } catch (...) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < 4) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (std::thread& w : workers) w.join();

    SEPPIA_TEST_EQ(errors.load(std::memory_order_acquire), 0);
    store.reset();
    vram_guard.check_clean("concurrent_host_ram");
}

void test_try_pin_and_try_map_headroom_ssot() {
    std::string err;
    const auto pin = cuda::try_pin(4096, os::host_pin_headroom_bytes(), &err);
    SEPPIA_TEST_CHECK(pin.has_value());
    const auto mapped = cuda::try_map(4096, os::host_pin_headroom_bytes());
    SEPPIA_TEST_CHECK(mapped.has_value() && mapped->device_ptr() != nullptr);

    const std::size_t huge = os::ram_total_bytes() > 0 ? os::ram_total_bytes() : (std::size_t{1} << 40);
    SEPPIA_TEST_CHECK(!cuda::try_pin(huge).has_value());
    SEPPIA_TEST_CHECK(!cuda::try_map(huge).has_value());
}

void test_l3_to_l2_chunked_promote_cancel_and_eof_checksum_rollback() {
    test::l0::VramScope vram_guard;
    test::TempDir tmp("tier_l3_promote_rollback");
    constexpr std::size_t k_blob_bytes = (std::size_t{18} << 20) + 4096u;

    tier::Settings settings{};
    settings.host_mode = tier::HostMode::fixed_bytes;
    settings.host_budget_bytes = std::size_t{40} << 20;
    settings.disk_dir = tmp.path();
    settings.disk_budget_bytes = std::size_t{64} << 20;
    tier::Fingerprint fp{};
    fp.model_hash = 0x517A0009ULL;

    auto store = tier::make(settings, fp, k_blob_bytes);
    SEPPIA_TEST_CHECK(store != nullptr);

    cuda::OwnedStream stream = cuda::OwnedStream::create();
    cuda::DeviceBuffer dev_buf(k_blob_bytes);
    const auto pat = make_bytes(k_blob_bytes, 0x3C);
    CUDA_CHECK(cudaMemcpyAsync(dev_buf.data(), pat.data(), k_blob_bytes, cudaMemcpyHostToDevice,
                               stream.get()));
    cuda::sync_setup(stream.get());

    const std::array<ConstDeviceSpan, 1> src_spans{
        ConstDeviceSpan{dev_buf.data(), k_blob_bytes, k_blob_bytes, 1}};
    const auto id = store->park(make_entry(700), src_spans, stream.get());
    SEPPIA_TEST_CHECK(id.has_value());
    cuda::sync_setup(stream.get());
    SEPPIA_TEST_CHECK(store->flush_to_disk() >= 1);
    store->clear(tier::TierMask::l2_ram);
    SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);

    const auto disk_hit = store->find_prefix(std::array<int32_t, 4>{700, 701, 702, 703}, 2);
    SEPPIA_TEST_CHECK(disk_hit.has_value());

    std::atomic<uint8_t> cancel_flag{0};
    int chunks_seen = 0;
    bool mid_promote_saw_l2 = false;
    const bool cancelled = store->restore_chunked(
        disk_hit->id, k_blob_bytes,
        [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream s) {
            ++chunks_seen;
            const auto mid = store->find_prefix(std::array<int32_t, 4>{700, 701, 702, 703}, 2);
            if (mid.has_value() && mid->resident == tier::Location::host_ram) {
                mid_promote_saw_l2 = true;
            }
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev_buf.data()) + off, src, len,
                                       cudaMemcpyHostToDevice, s));
            cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                              std::memory_order_release);
            return true;
        },
        stream.get(), CancelToken{&cancel_flag});
    SEPPIA_TEST_CHECK(!cancelled);
    SEPPIA_TEST_CHECK(!mid_promote_saw_l2);
    SEPPIA_TEST_EQ(chunks_seen, 1);
    SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);

    cuda::DeviceBuffer dst_buf(k_blob_bytes);
    CUDA_CHECK(cudaMemsetAsync(dst_buf.data(), 0, k_blob_bytes, stream.get()));
    const std::array<DeviceSpan, 2> dst_spans{
        DeviceSpan{dst_buf.data(), std::size_t{10} << 20, std::size_t{10} << 20, 1},
        DeviceSpan{static_cast<std::byte*>(dst_buf.data()) + (std::size_t{10} << 20),
                   k_blob_bytes - (std::size_t{10} << 20),
                   k_blob_bytes - (std::size_t{10} << 20), 1},
    };
    SEPPIA_TEST_CHECK(store->restore(disk_hit->id, dst_spans, stream.get()));
    std::vector<std::byte> got(k_blob_bytes);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dst_buf.data(), k_blob_bytes, cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());
    SEPPIA_TEST_CHECK(got == pat);

    const auto promoted_hit = store->find_prefix(std::array<int32_t, 4>{700, 701, 702, 703}, 2);
    SEPPIA_TEST_CHECK(promoted_hit.has_value());
    SEPPIA_TEST_CHECK(promoted_hit->resident == tier::Location::host_ram);
    CUDA_CHECK(cudaMemsetAsync(dst_buf.data(), 0, k_blob_bytes, stream.get()));
    SEPPIA_TEST_CHECK(store->restore(promoted_hit->id, dst_spans, stream.get()));
    std::fill(got.begin(), got.end(), std::byte{0});
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dst_buf.data(), k_blob_bytes, cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());
    SEPPIA_TEST_CHECK(got == pat);
    store->clear(tier::TierMask::l2_ram);
    SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);
    dst_buf.reset();

    std::filesystem::path kv_file;
    for (const auto& de : std::filesystem::directory_iterator(tmp.path())) {
        if (de.path().extension() == ".kv") {
            kv_file = de.path();
            break;
        }
    }
    SEPPIA_TEST_CHECK(!kv_file.empty());
    {
        std::fstream f(kv_file, std::ios::in | std::ios::out | std::ios::binary);
        SEPPIA_TEST_CHECK(f.good());
        f.seekg(-256, std::ios::end);
        char b = 0;
        f.read(&b, 1);
        b = static_cast<char>(b ^ 0xA5);
        f.seekp(-256, std::ios::end);
        f.write(&b, 1);
        f.flush();
    }

    const bool corrupt_ok = store->restore_chunked(
        disk_hit->id, k_blob_bytes,
        [&](std::size_t off, std::size_t len, const std::byte* src, bool, Stream s) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(dev_buf.data()) + off, src, len,
                                       cudaMemcpyHostToDevice, s));
            return true;
        },
        stream.get(), CancelToken{});
    SEPPIA_TEST_CHECK(!corrupt_ok);
    SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);

    dev_buf.reset();
    store.reset();
    cuda::sync_setup(stream.get());
    vram_guard.check_clean("l3_to_l2_chunked_promote_rollback");
}

}  // namespace

int main() {
    if (seppia::test::l0::skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("tier_restore_stream_race", [] {
        test_promotion_requires_same_generation_and_all_bytes();
        test_cross_stream_handoff_and_chunked_rollback();
        test_concurrent_host_ram_restore_vs_park_remove_clear();
        test_try_pin_and_try_map_headroom_ssot();
        test_l3_to_l2_chunked_promote_cancel_and_eof_checksum_rollback();
    });
}
