#include "cuda/probe.h"
#include "cuda/check.h"
#include "weights/io/gguf.h"
#include "core/load_plan.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "weights/io/pack_v3.h"
#include "core/perf.h"
#include "weights/io/safetensors.h"
#include "cuda/stream.h"
#include "cuda/uploader.h"
#include "gguf_writer.h"
#include "gpu_support.h"
#include "pack_v3_writer.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

std::vector<std::byte> make_pattern_bytes(std::size_t bytes, uint8_t seed) {
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        out[i] = static_cast<std::byte>((i * 131u + seed) & 0xFFu);
    }
    return out;
}

std::vector<std::byte> download_dev(const void* d_ptr, std::size_t bytes, Stream stream) {
    std::vector<std::byte> out(bytes);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_ptr, bytes, cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return out;
}

void check_last_pin_page(std::size_t page) {
    using namespace admission;
    constexpr int k_workers = 8;
    constexpr Resource k_pin{ResourceKind::pin};
    auto& ledger = cuda::memory_ledger();
    const Ledger::Budget budget(ledger, {{k_pin, 0, page}});
    std::barrier start(k_workers);
    std::array<std::optional<cuda::MappedHost>, k_workers> mapped;
    std::array<std::optional<cuda::PinnedHost>, k_workers> pinned;
    std::array<std::exception_ptr, k_workers> errors{};
    std::vector<std::jthread> workers;
    try {
        for (int i = 0; i < k_workers; ++i) {
            workers.emplace_back([&, i] {
                start.arrive_and_wait();
                try {
                    if (i % 2) mapped[i] = cuda::try_map(1);
                    else pinned[i] = cuda::try_pin(1);
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            });
        }
    } catch (...) {
        for (auto i = workers.size(); i < k_workers; ++i) start.arrive_and_drop();
        throw;
    }
    workers.clear();
    int granted = 0;
    for (int i = 0; i < k_workers; ++i) {
        if (errors[i]) std::rethrow_exception(errors[i]);
        if (pinned[i] || mapped[i]) ++granted;
    }
    SEPPIA_TEST_EQ(granted, 1);
    SEPPIA_TEST_EQ(ledger.inspect(k_pin)->account.owned_bytes, page);
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), page);
}

void check_pin_lifetime() {
    using namespace admission;
    constexpr Resource k_ram{ResourceKind::ram};
    constexpr Resource k_commit{ResourceKind::commit};
    constexpr Resource k_pin{ResourceKind::pin};
    constexpr Resource k_cgroup{ResourceKind::cgroup};
    auto& ledger = cuda::memory_ledger();
    const auto page = os::page_size_bytes();
    const auto check = [&](std::size_t pages, std::size_t pinned_pages) {
        for (const auto resource : {k_ram, k_commit, k_pin}) {
            const auto account = ledger.inspect(resource).value().account;
            SEPPIA_TEST_EQ(account.pending_bytes, 0u);
            SEPPIA_TEST_EQ(account.pending_owned_bytes, 0u);
            SEPPIA_TEST_EQ(account.owned_bytes, page * (resource == k_pin ? pinned_pages : pages));
        }
        if (const auto group = ledger.inspect(k_cgroup)) {
            SEPPIA_TEST_EQ(group->account.owned_bytes, page * pages);
        }
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), page * pinned_pages);
        ledger.verify();
    };
    check(0, 0);
    check_last_pin_page(page);
    check(0, 0);
    {
        const Ledger::Budget budget(ledger, {{k_ram, 0, 3 * page}, {k_commit, 0, 3 * page},
                                             {k_pin, 0, 2 * page}});
        auto source = cuda::PinnedHost::unpinned(2 * page + 1);
        check(3, 0);
        SEPPIA_TEST_CHECK(source.pin(page - 1, 2));
        SEPPIA_TEST_CHECK(source.device_ptr() != nullptr);
        check(3, 2);
        ledger.refresh(cuda::observe_memory);
        SEPPIA_TEST_CHECK(source.pin(0, 2 * page));
        SEPPIA_TEST_CHECK(!source.pin(0, 2 * page + 1, 0, nullptr));
        SEPPIA_TEST_CHECK(source.is_pinned());
        check(3, 2);
        cuda::PinnedHost moved(std::move(source));
        SEPPIA_TEST_CHECK(!source && !source.is_pinned() && moved.is_pinned());
        moved.unpin();
        moved.unpin();
        check(3, 0);
        SEPPIA_TEST_CHECK(moved.pin(page + 1, page));
        SEPPIA_TEST_CHECK(!moved.device_ptr());
        check(3, 2);
        source = std::move(moved);
        source.reset();
        check(0, 0);
        auto pinned = cuda::try_pin(page + 1);
        SEPPIA_TEST_CHECK(pinned && pinned->is_pinned());
        SEPPIA_TEST_CHECK(!cuda::try_map(1));
        check(2, 2);
    }
    check(0, 0);
    {
        cuda::MappedHost first(page + 1);
        auto* device = first.device_ptr();
        SEPPIA_TEST_CHECK(device);
        check(2, 2);
        cuda::MappedHost moved(std::move(first));
        SEPPIA_TEST_CHECK(!first && moved.device_ptr() == device);
        auto second = cuda::try_map(1);
        SEPPIA_TEST_CHECK(second);
        check(3, 3);
        *second = std::move(moved);
        SEPPIA_TEST_CHECK(!moved && second->device_ptr() == device);
        ledger.refresh(cuda::observe_memory);
        check(2, 2);
    }
    check(0, 0);
}

void run_gpu_suite(bool fast_mode) {
    int dev0 = 0;
    CUDA_CHECK(cudaGetDevice(&dev0));
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));

    cuda::OwnedStream warm_s = cuda::OwnedStream::create();
    {
        cuda::DeviceBuffer warm(4096);
        cuda::sync_setup(warm_s.get());
    }

    test::VramScope vram;
    const std::size_t pins0 = cuda::PinnedHost::total_pinned_bytes();
    check_pin_lifetime();

    test::TempDir tmp("seppia_l0_load_plan", fs::current_path());

    const std::size_t big_bytes = fast_mode ? ((std::size_t{4} << 20) + 4096) : (std::size_t{12} << 20);
    const std::vector<std::byte> big_raw = make_pattern_bytes(big_bytes, 7);
    const std::vector<float> gguf_vals(1024, 3.25f);
    test::GgufWriter gw;
    gw.header(1, 1);
    gw.kv_str("general.architecture", "qwen3");
    gw.add_f32_tensor("t.gg", {static_cast<uint64_t>(gguf_vals.size())}, gguf_vals);
    gw.emit_tensors(32);

    const fs::path gguf_path = tmp.child("a.gguf");
    gw.write_to(gguf_path);
    const weights::gguf::File gf(gguf_path);

    const fs::path st_path = tmp.child("b.safetensors");
    const std::vector<float> st_vals(2048, -1.5f);
    const weights::safetensors::WriteTensor wt{
        "t.st", weights::Storage::f32, {static_cast<int64_t>(st_vals.size())},
        std::as_bytes(std::span<const float>(st_vals))};
    weights::safetensors::write_file(st_path, std::span<const weights::safetensors::WriteTensor>(&wt, 1));
    const weights::safetensors::File sf(st_path);

    const fs::path pack_p1 = tmp.child("c-01.seppia");
    test::write_pack_v3_fixture(pack_p1, {{"sec0", big_raw, 0}, {"sec1", make_pattern_bytes(65536, 99), 1}});
    const weights::pack::PackFile pf(pack_p1);

    {
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        cuda::Uploader uploader(std::size_t{2} << 20, 8);

        const weights::gguf::TensorInfo& gti = gf.require("t.gg");
        const weights::safetensors::TensorInfo& sti = sf.require("t.st");
        const weights::pack::Section& psec0 = pf.require_section("sec0");
        const weights::pack::Section& psec1 = pf.require_section("sec1");

        cuda::DeviceBuffer d_gg(gti.bytes);
        cuda::DeviceBuffer d_gg_reuse(gti.bytes);
        cuda::DeviceBuffer d_st_conv(sti.bytes);
        cuda::DeviceBuffer d_big(psec0.bytes);
        cuda::DeviceBuffer d_p1_conv(psec1.bytes);
        std::vector<std::byte> h_p1(psec1.bytes);
        std::vector<std::byte> h_p1_copy(psec1.bytes);
        int hook_ran = 0;

        auto xor_conv = [](void* dst, const void* src, std::size_t n) {
            const auto* s = static_cast<const uint8_t*>(src);
            auto* d = static_cast<uint8_t*>(dst);
            for (std::size_t i = 0; i < n; ++i) d[i] = static_cast<uint8_t>(s[i] ^ 0x3Cu);
        };

        load::LoadPlan plan;
        plan.append_reusing(
            load::LoadItem{gf.mapped_file(), gti.file_offset, gti.bytes, load::DstKind::device, d_gg.data(), dev0});
        plan.append_reusing(
            load::LoadItem{gf.mapped_file(), gti.file_offset, gti.bytes, load::DstKind::device, d_gg_reuse.data(), dev0});
        plan.add_device(sf.mapped_file(), sti.file_offset, sti.bytes, d_st_conv.data(), dev0, xor_conv);
        plan.add_device(psec0.mapped, psec0.offset, psec0.bytes, d_big.data(), dev0);
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::host, h_p1.data(), 0});
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::host, h_p1_copy.data(), 0});
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::device, d_p1_conv.data(), dev0, nullptr, xor_conv});
        plan.after_reads([&] {
            SEPPIA_TEST_EQ(std::memcmp(h_p1.data(), psec1.data, psec1.bytes), 0);
            ++hook_ran;
        });

        const auto res = uploader.execute(plan, stream.get(), dev0, true, false);
        SEPPIA_TEST_EQ(hook_ran, 1);
        SEPPIA_TEST_CHECK(res.upload.bytes > 0);
        SEPPIA_TEST_CHECK(cuda::PinnedHost::total_pinned_bytes() > pins0);

        const auto got_gg = download_dev(d_gg.data(), gti.bytes, stream.get());
        const auto got_gg_r = download_dev(d_gg_reuse.data(), gti.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got_gg.data(), gti.data, gti.bytes), 0);
        SEPPIA_TEST_EQ(std::memcmp(got_gg_r.data(), gti.data, gti.bytes), 0);

        const auto got_big = download_dev(d_big.data(), psec0.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got_big.data(), big_raw.data(), big_raw.size()), 0);

        const auto got_st_conv = download_dev(d_st_conv.data(), sti.bytes, stream.get());
        for (std::size_t i = 0; i < sti.bytes; i += 31) {
            const uint8_t exp = static_cast<uint8_t>(static_cast<uint8_t>(sti.data[i]) ^ 0x3Cu);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(got_st_conv[i]), exp);
        }
        const auto got_p1_conv = download_dev(d_p1_conv.data(), psec1.bytes, stream.get());
        for (std::size_t i = 0; i < psec1.bytes; i += 31) {
            const uint8_t exp = static_cast<uint8_t>(static_cast<uint8_t>(psec1.data[i]) ^ 0x3Cu);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(got_p1_conv[i]), exp);
        }
        SEPPIA_TEST_EQ(std::memcmp(h_p1_copy.data(), psec1.data, psec1.bytes), 0);

        uploader.release_gpu();
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pins0);

        load::LoadPlan p_rel;
        p_rel.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        (void)uploader.execute(p_rel, stream.get(), dev0, false, true);
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pins0);
    }

    {
        perf::state().reset();
        const fs::path direct_path = tmp.child("direct_probe.bin");
        const std::vector<std::byte> direct_data =
            make_pattern_bytes((std::size_t{4} << 20) + 4096, 42);
        std::FILE* direct_file = os::open_file_write(direct_path);
        SEPPIA_TEST_CHECK(direct_file != nullptr);
        SEPPIA_TEST_EQ(std::fwrite(direct_data.data(), 1, direct_data.size(), direct_file),
                       direct_data.size());
        SEPPIA_TEST_EQ(std::fflush(direct_file), 0);
        os::sync_file(direct_file, direct_path);
        std::fclose(direct_file);
        const os::MappedFile direct_mf(direct_path);
        direct_mf.advise_dontneed();
        const bool is_cold = !direct_mf.is_cached(0, direct_data.size());

        test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "10");
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        cuda::DeviceBuffer d_buf(direct_data.size());
        cuda::Uploader uploader(std::size_t{4} << 20, 4);
        load::LoadPlan plan;
        plan.add_device(&direct_mf, 0, direct_data.size(), d_buf.data(), dev0);
        const auto res = uploader.execute(plan, stream.get(), dev0, true, true);
        if (is_cold && direct_mf.direct_align_bytes() > 0) {
            SEPPIA_TEST_CHECK(res.used_direct_io && !res.fell_back_to_buffered);
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("loader_buffered_io") ==
                              std::string::npos);
        }
        const auto got = download_dev(d_buf.data(), direct_data.size(), stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got.data(), direct_data.data(), direct_data.size()), 0);
    }

    {
        perf::state().reset();
        test::TempDir tmp_buf("seppia_l0_buffered");
        const fs::path buf_path = tmp_buf.child("buf_probe.bin");
        const std::vector<std::byte> buf_data = make_pattern_bytes(std::size_t{1} << 20, 55);
        test::detail::write_bytes_file(buf_path, buf_data);
        const os::MappedFile buf_mf(buf_path);
        buf_mf.advise_dontneed();
        if (buf_mf.direct_align_bytes() == 0) {
            test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "10");
            cuda::OwnedStream stream = cuda::OwnedStream::create();
            cuda::DeviceBuffer d_buf(buf_data.size());
            cuda::Uploader uploader(std::size_t{2} << 20, 2);
            load::LoadPlan plan;
            plan.add_device(&buf_mf, 0, buf_data.size(), d_buf.data(), dev0);
            const auto res = uploader.execute(plan, stream.get(), dev0, true, true);
            SEPPIA_TEST_CHECK(res.fell_back_to_buffered);
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("loader_buffered_io") !=
                              std::string::npos);
            perf::state().reset_request();
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("loader_buffered_io") !=
                              std::string::npos);
            perf::state().reset();
            SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
        }
    }

    {
        perf::state().reset();
        test::ScopedEnv pin0("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        test::ScopedEnv ram4("SEPPIA_HOST_RAM_MB", "4");
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        const weights::gguf::TensorInfo& gti = gf.require("t.gg");
        cuda::DeviceBuffer d_gg(gti.bytes);
        cuda::Uploader uploader(std::size_t{2} << 20, 2);
        load::LoadPlan plan;
        plan.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        (void)uploader.execute(plan, stream.get(), dev0, false, true);
        const auto got = download_dev(d_gg.data(), gti.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got.data(), gti.data, gti.bytes), 0);
        SEPPIA_TEST_CHECK(perf::state().format_warnings().find("uploader_unpinned") !=
                          std::string::npos);
        perf::state().reset_request();
        SEPPIA_TEST_CHECK(perf::state().format_warnings().find("uploader_unpinned") !=
                          std::string::npos);
        perf::state().reset();
    }

    if (dev_count >= 2) {
        cuda::OwnedStream s0 = cuda::OwnedStream::create();
        cuda::DeviceBuffer d0(65536);
        cuda::OwnedStream s1;
        cuda::DeviceBuffer d1;
        {
            cuda::DeviceGuard g1(1);
            s1 = cuda::OwnedStream::create();
            d1 = cuda::DeviceBuffer(65536);
        }
        const weights::pack::Section& psec1 = pf.require_section("sec1");
        load::LoadPlan plan;
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::device, d0.data(), 0});
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::device, d1.data(), 1});
        const std::array<cuda::DeviceStream, 2> streams = {
            cuda::DeviceStream{0, s0.get()},
            cuda::DeviceStream{1, s1.get()},
        };
        cuda::Uploader uploader(std::size_t{2} << 20, 2);
        (void)uploader.execute(plan.compile(), streams, false, true);
        {
            cuda::DeviceGuard g1(1);
            const auto got1 = download_dev(d1.data(), psec1.bytes, s1.get());
            SEPPIA_TEST_EQ(std::memcmp(got1.data(), psec1.data, psec1.bytes), 0);
        }
    }

    {
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        const weights::gguf::TensorInfo& gti = gf.require("t.gg");
        cuda::DeviceBuffer d_gg(gti.bytes);
        cuda::Uploader uploader(std::size_t{2} << 20, 2);

        load::LoadPlan p_bad_conv;
        p_bad_conv.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0,
                              [](void*, const void*, std::size_t) {
                                  throw std::runtime_error("conv fail");
                              });
        SEPPIA_TEST_THROWS((void)uploader.execute(p_bad_conv, stream.get(), dev0, false, true),
                           std::runtime_error);

        load::LoadPlan p_bad_hook;
        p_bad_hook.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        p_bad_hook.after_reads([] { throw std::runtime_error("hook fail"); });
        SEPPIA_TEST_THROWS((void)uploader.execute(p_bad_hook, stream.get(), dev0, false, true),
                           std::runtime_error);

        load::LoadPlan p_bad_dev;
        p_bad_dev.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), 99);
        const cuda::DeviceStream ds0{dev0, stream.get()};
        SEPPIA_TEST_THROWS(
            (void)uploader.execute(p_bad_dev.compile(), std::span<const cuda::DeviceStream>(&ds0, 1)),
            std::invalid_argument);

        int dev_after = -1;
        CUDA_CHECK(cudaGetDevice(&dev_after));
        SEPPIA_TEST_EQ(dev_after, dev0);

        load::LoadPlan p_ok;
        p_ok.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        (void)uploader.execute(p_ok, stream.get(), dev0, false, true);
        const auto got = download_dev(d_gg.data(), gti.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got.data(), gti.data, gti.bytes), 0);
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pins0);
    }

    vram.check_clean("core_load_plan_gpu");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") {
            fast_mode = true;
        } else {
            std::fprintf(stderr, "core_load_plan_gpu: unknown flag '%s'\n", argv[i]);
            return EXIT_FAILURE;
        }
    }
    if (!seppia::test::require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("core_load_plan_gpu", [&] { run_gpu_suite(fast_mode); });
}
