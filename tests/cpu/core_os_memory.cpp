#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <thread>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

class PageableFallbackGuard {
  public:
    PageableFallbackGuard() noexcept = default;

    PageableFallbackGuard(std::size_t bytes, bool simulate_pin_oom) {
        if (bytes == 0) throw std::invalid_argument("bytes must be nonzero");
        const std::size_t pg = os::page_size_bytes();
        const std::size_t aligned = ((bytes + pg - 1) / pg) * pg;
        data_ = static_cast<std::byte*>(os::alloc_host(aligned));
        bytes_ = bytes;
        mapped_bytes_ = aligned;
        if (simulate_pin_oom || !os::within_pin_limit(bytes)) {
            perf::state().note("pinned_host_pageable", "simulated pin quota fallback");
        }
    }

    ~PageableFallbackGuard() noexcept { reset(); }

    PageableFallbackGuard(const PageableFallbackGuard&) = delete;
    PageableFallbackGuard& operator=(const PageableFallbackGuard&) = delete;

    PageableFallbackGuard(PageableFallbackGuard&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0)),
          mapped_bytes_(std::exchange(other.mapped_bytes_, 0)) {}

    PageableFallbackGuard& operator=(PageableFallbackGuard&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0);
            mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        }
        return *this;
    }

    std::byte* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }

    void reset() noexcept {
        if (data_ != nullptr) {
            os::free_host(data_, mapped_bytes_);
            data_ = nullptr;
        }
        bytes_ = 0;
        mapped_bytes_ = 0;
    }

  private:
    std::byte* data_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
};

void test_aligned_alloc() {
    void* p64 = os::alloc_aligned(1024, 64);
    SEPPIA_TEST_CHECK(p64 != nullptr);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(p64) % 64, std::uintptr_t{0});
    std::memset(p64, 0x5A, 1024);
    SEPPIA_TEST_EQ(static_cast<unsigned char*>(p64)[1023], static_cast<unsigned char>(0x5A));
    os::free_aligned(p64);

    void* p4096 = os::alloc_aligned(137, 4096);
    SEPPIA_TEST_CHECK(p4096 != nullptr);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(p4096) % 4096, std::uintptr_t{0});
    os::free_aligned(p4096);
    os::free_aligned(nullptr);

    SEPPIA_TEST_THROWS(os::alloc_aligned(0, 64), std::invalid_argument);
    SEPPIA_TEST_THROWS(os::alloc_aligned(64, 48), std::invalid_argument);
}

void test_host_alloc_and_reserve() {
    const std::size_t pg = os::page_size_bytes();
    constexpr std::size_t k_2m = std::size_t{2} << 20;
    void* p = os::alloc_host(k_2m);
    SEPPIA_TEST_CHECK(p != nullptr);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(p) % pg, std::uintptr_t{0});
    auto* bytes = static_cast<unsigned char*>(p);
    bytes[0] = 0xAB;
    bytes[k_2m - 1] = 0xCD;
    SEPPIA_TEST_EQ(bytes[0], static_cast<unsigned char>(0xAB));
    SEPPIA_TEST_EQ(bytes[k_2m - 1], static_cast<unsigned char>(0xCD));
    os::free_host(p, k_2m);
    os::free_host(nullptr, k_2m);
    SEPPIA_TEST_THROWS(os::alloc_host(0), std::invalid_argument);

    void* hp = os::alloc_host_huge(k_2m + pg);
    SEPPIA_TEST_CHECK(hp != nullptr);
#if defined(__linux__)
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(hp) % k_2m, std::uintptr_t{0});
#else
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(hp) % pg, std::uintptr_t{0});
#endif
    auto* hbytes = static_cast<unsigned char*>(hp);
    hbytes[0] = 0x55;
    hbytes[k_2m + pg - 1] = 0xAA;
    SEPPIA_TEST_EQ(hbytes[0], static_cast<unsigned char>(0x55));
    SEPPIA_TEST_EQ(hbytes[k_2m + pg - 1], static_cast<unsigned char>(0xAA));
    os::free_host(hp, k_2m + pg);
    SEPPIA_TEST_THROWS(os::alloc_host_huge(0), std::invalid_argument);

    void* r = os::reserve_host(4 * pg);
    SEPPIA_TEST_CHECK(r != nullptr);
    os::commit_host(r, pg, 2 * pg);
    auto* rb = static_cast<unsigned char*>(r);
    rb[pg] = 0x42;
    rb[3 * pg - 1] = 0x99;
    SEPPIA_TEST_EQ(rb[pg], static_cast<unsigned char>(0x42));
    SEPPIA_TEST_EQ(rb[3 * pg - 1], static_cast<unsigned char>(0x99));
    os::decommit_host(r, pg, 2 * pg);
    os::release_host(r, 4 * pg);
    os::release_host(nullptr, 4 * pg);
    SEPPIA_TEST_THROWS(os::reserve_host(0), std::invalid_argument);
}

void test_copy_stream() {
    auto run_case = [](std::size_t n, std::size_t dst_misalign, std::size_t src_misalign) {
        std::vector<uint8_t> src(n + src_misalign + 64, 0xCC);
        std::vector<uint8_t> dst(n + dst_misalign + 64, 0xEE);
        for (std::size_t i = 0; i < n; ++i) {
            src[src_misalign + i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        os::copy_stream(dst.data() + dst_misalign, src.data() + src_misalign, n);
        for (std::size_t i = 0; i < dst_misalign; ++i) {
            SEPPIA_TEST_EQ(dst[i], uint8_t{0xEE});
        }
        SEPPIA_TEST_CHECK(std::memcmp(dst.data() + dst_misalign, src.data() + src_misalign, n) == 0);
        for (std::size_t i = dst_misalign + n; i < dst.size(); ++i) {
            SEPPIA_TEST_EQ(dst[i], uint8_t{0xEE});
        }
    };
    run_case(0, 0, 0);
    run_case(17, 3, 5);
    run_case(4096, 0, 0);
    run_case((std::size_t{256} << 10) + 193, 0, 0);
    run_case((std::size_t{512} << 10) + 77, 7, 13);
    run_case((std::size_t{512} << 10) + 1, 31, 1);
}

void test_pin_limit_policy() {
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        const std::size_t lim = os::host_pin_limit_bytes();
        SEPPIA_TEST_CHECK(lim > 0);
        SEPPIA_TEST_CHECK(os::within_pin_limit(lim));
        if (lim < std::numeric_limits<std::size_t>::max()) {
            SEPPIA_TEST_CHECK(!os::within_pin_limit(lim + 1));
        }
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        SEPPIA_TEST_EQ(os::host_pin_limit_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(!os::within_pin_limit(1));
        SEPPIA_TEST_CHECK(!os::within_pin_limit(std::size_t{4} << 20));
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "16");
        SEPPIA_TEST_EQ(os::host_pin_limit_bytes(), std::size_t{16} << 20);
        SEPPIA_TEST_CHECK(os::within_pin_limit(std::size_t{16} << 20));
        SEPPIA_TEST_CHECK(!os::within_pin_limit((std::size_t{16} << 20) + 1));
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "not-a-number");
        SEPPIA_TEST_CHECK(os::host_pin_limit_bytes() > 0);
    }
}

void test_pageable_fallback_lifecycle() {
    perf::state().reset();
    test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "0");

    PageableFallbackGuard small(8192, true);
    SEPPIA_TEST_CHECK(small.data() != nullptr);
    std::memset(small.data(), 0x3C, small.bytes());

    PageableFallbackGuard moved_small(std::move(small));
    SEPPIA_TEST_CHECK(small.data() == nullptr);
    SEPPIA_TEST_EQ(static_cast<unsigned char>(moved_small.data()[8191]),
                   static_cast<unsigned char>(0x3C));

    PageableFallbackGuard large(std::size_t{3} << 20, true);
    SEPPIA_TEST_CHECK(large.data() != nullptr);
    large.data()[0] = std::byte{0x11};
    large.data()[large.bytes() - 1] = std::byte{0x22};

    moved_small = std::move(large);
    SEPPIA_TEST_CHECK(large.data() == nullptr);
    SEPPIA_TEST_EQ(static_cast<unsigned char>(moved_small.data()[0]),
                   static_cast<unsigned char>(0x11));
    moved_small.reset();
    moved_small.reset();
    SEPPIA_TEST_CHECK(moved_small.data() == nullptr);

    std::lock_guard lock(perf::state().notes_mu);
    const auto it = perf::state().notes.find("pinned_host_pageable");
    SEPPIA_TEST_CHECK(it != perf::state().notes.end());
    SEPPIA_TEST_CHECK(it->second.first >= 2);
}

void test_mapped_file_direct_and_cached() {
    test::TempDir tmp("os_mmap");
    const auto p = tmp.child("sample.bin");
    constexpr std::size_t k_size = 64 * 1024 + 317;
    std::vector<uint8_t> payload(k_size);
    for (std::size_t i = 0; i < k_size; ++i) {
        payload[i] = static_cast<uint8_t>((i * 251u + 3u) & 0xFFu);
    }
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    os::MappedFile mf(p);
    SEPPIA_TEST_EQ(mf.size(), k_size);
    SEPPIA_TEST_CHECK(std::memcmp(mf.data(), payload.data(), k_size) == 0);
    mf.advise_sequential();
    mf.advise_dontneed();

    const auto off_ok = mf.offset_of(mf.data() + 100, 200);
    SEPPIA_TEST_CHECK(off_ok.has_value());
    SEPPIA_TEST_EQ(*off_ok, std::size_t{100});
    SEPPIA_TEST_CHECK(!mf.offset_of(mf.data() + k_size, 1).has_value());
    SEPPIA_TEST_CHECK(!mf.offset_of(nullptr, 1).has_value());

    (void)mf.is_cached(0, k_size);
    const std::size_t align = mf.direct_align_bytes();
    SEPPIA_TEST_CHECK(align == 0 || (align >= 4096 && (align & (align - 1)) == 0));

    constexpr std::size_t k_aligned_buf = 68 * 1024;
    void* direct_buf = os::alloc_host(k_aligned_buf);
    std::memset(direct_buf, 0, k_aligned_buf);
    mf.read_direct(0, direct_buf, k_aligned_buf);
    SEPPIA_TEST_CHECK(std::memcmp(direct_buf, payload.data(), k_size) == 0);
    std::memset(direct_buf, 0, k_aligned_buf);
    mf.read_direct(4096, direct_buf, 16384);
    SEPPIA_TEST_CHECK(std::memcmp(direct_buf, payload.data() + 4096, 16384) == 0);
    os::free_host(direct_buf, k_aligned_buf);

    std::vector<uint8_t> cached_buf(12345, 0);
    mf.read_cached(1024, cached_buf.data(), cached_buf.size());
    SEPPIA_TEST_CHECK(std::memcmp(cached_buf.data(), payload.data() + 1024, cached_buf.size()) ==
                      0);
#ifdef __linux__
    if (os::host_mem_info().effective_available_bytes() > (std::size_t{8} << 30) + k_size) {
        SEPPIA_TEST_CHECK(mf.prefers_cached_read_cold());
    }
    {
        test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "10");
        os::MappedFile mf_low(p);
        SEPPIA_TEST_CHECK(!mf_low.prefers_cached_read_cold());
    }
#endif
    SEPPIA_TEST_THROWS(mf.read_direct(k_size, cached_buf.data(), 4096), std::out_of_range);
    SEPPIA_TEST_THROWS(mf.read_cached(k_size - 10, cached_buf.data(), 20), std::out_of_range);

    os::MappedFile moved(std::move(mf));
    SEPPIA_TEST_CHECK(mf.data() == nullptr);
    SEPPIA_TEST_EQ(moved.size(), k_size);

    const auto empty_p = tmp.child("empty.bin");
    {
        std::ofstream out(empty_p, std::ios::binary | std::ios::trunc);
    }
    os::MappedFile empty_mf(empty_p);
    SEPPIA_TEST_CHECK(empty_mf.empty());
    SEPPIA_TEST_THROWS(os::MappedFile(tmp.path()), std::runtime_error);

    test::ScopedEnv e_home("HOME", "/tmp/seppia-os-home");
    SEPPIA_TEST_EQ(os::home_dir(), std::filesystem::path("/tmp/seppia-os-home"));
}

void test_atomic_replace() {
    test::TempDir tmp("os_replace");
    const auto dst = tmp.child("target.bin");
    const auto t1 = tmp.child("stage1.tmp");
    const auto t2 = tmp.child("stage2.tmp");
    {
        std::ofstream out(t1, std::ios::binary | std::ios::trunc);
        out << "first-payload";
    }
    os::atomic_replace(t1, dst);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(t1));
    SEPPIA_TEST_EQ(os::read_text(dst), std::string("first-payload"));

    {
        std::ofstream out(t2, std::ios::binary | std::ios::trunc);
        out << "second-payload-replaced";
    }
    os::atomic_replace(t2, dst, true);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(t2));
    SEPPIA_TEST_EQ(os::read_text(dst), std::string("second-payload-replaced"));
}

void test_pagefile_drive() {
    using os::detail::pagefile_drive;
    SEPPIA_TEST_CHECK(pagefile_drive(L"\\??\\C:\\pagefile.sys") == L'C');
    SEPPIA_TEST_CHECK(pagefile_drive(L"\\??\\d:\\pagefile.sys") == L'D');
    SEPPIA_TEST_CHECK(pagefile_drive(L"C:\\pagefile.sys") == L'C');
    SEPPIA_TEST_CHECK(!pagefile_drive(L"\\Device\\HarddiskVolume3\\pagefile.sys").has_value());
    SEPPIA_TEST_CHECK(!pagefile_drive(L"\\??\\Volume{1234}\\pagefile.sys").has_value());
    SEPPIA_TEST_CHECK(!pagefile_drive(std::wstring_view(L"C:\\pagefile.sys").substr(1)).has_value());
    SEPPIA_TEST_CHECK(!pagefile_drive(L"\\??\\AB:\\pagefile.sys").has_value());
    SEPPIA_TEST_CHECK(!pagefile_drive(L"\\??\\1:\\pagefile.sys").has_value());
    SEPPIA_TEST_CHECK(!pagefile_drive(L"").has_value());
}

void test_pagefile_growth() {
    using os::detail::Pagefile;
    using os::detail::pagefile_growth_bytes;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_reserve = os::detail::k_pagefile_reserve_bytes;

    SEPPIA_TEST_EQ(pagefile_growth_bytes({}), std::size_t{0});

    const Pagefile fixed[] = {{4 * k_gib, 4 * k_gib, 500 * k_gib, L'C'}};
    SEPPIA_TEST_EQ(pagefile_growth_bytes(fixed), std::size_t{0});

    const Pagefile max_lowered[] = {{8 * k_gib, 4 * k_gib, 500 * k_gib, L'C'}};
    SEPPIA_TEST_EQ(pagefile_growth_bytes(max_lowered), std::size_t{0});

    const Pagefile managed[] = {{5 * k_gib, 96 * k_gib, 500 * k_gib, L'C'}};
    SEPPIA_TEST_EQ(pagefile_growth_bytes(managed), 91 * k_gib);

    const Pagefile disk_low[] = {{5 * k_gib, 96 * k_gib, 10 * k_gib + k_reserve, L'C'}};
    SEPPIA_TEST_EQ(pagefile_growth_bytes(disk_low), 10 * k_gib);

    const Pagefile disk_at_reserve[] = {{5 * k_gib, 96 * k_gib, k_reserve, L'C'}};
    SEPPIA_TEST_EQ(pagefile_growth_bytes(disk_at_reserve), std::size_t{0});

    const Pagefile same_drive[] = {{4 * k_gib, 32 * k_gib, 40 * k_gib + k_reserve, L'C'},
                                   {4 * k_gib, 32 * k_gib, 40 * k_gib + k_reserve, L'C'}};
    SEPPIA_TEST_EQ(pagefile_growth_bytes(same_drive), 40 * k_gib);

    const Pagefile two_drives[] = {{4 * k_gib, 32 * k_gib, 100 * k_gib, L'C'},
                                   {2 * k_gib, 8 * k_gib, 3 * k_gib + k_reserve, L'D'},
                                   {1 * k_gib, 2 * k_gib, 100 * k_gib, L'C'}};
    SEPPIA_TEST_EQ(pagefile_growth_bytes(two_drives), 32 * k_gib);
}

void test_page_size_and_ram_budget() {
    const std::size_t pg = os::page_size_bytes();
    SEPPIA_TEST_CHECK(pg >= 4096 && (pg & (pg - 1)) == 0);

    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", nullptr);
    const os::HostMemInfo info = os::host_mem_info();
    SEPPIA_TEST_CHECK(info.total_bytes > 0 && info.available_bytes > 0 &&
                      info.available_bytes <= info.total_bytes);
    SEPPIA_TEST_CHECK(info.effective_available_bytes() > 0);
    SEPPIA_TEST_CHECK(os::host_pin_headroom_bytes() > 0);

    os::set_env("SEPPIA_HOST_RAM_MB", "10");
    SEPPIA_TEST_EQ(os::ram_total_bytes(), std::size_t{10} << 20);
    const os::HostMemInfo capped = os::host_mem_info();
    const std::size_t capped_avail = capped.effective_available_bytes();
    SEPPIA_TEST_CHECK(capped_avail <= (std::size_t{10} << 20));
    SEPPIA_TEST_CHECK(capped_avail > 0);
    SEPPIA_TEST_CHECK(!os::has_ram_headroom(0, 0));
    SEPPIA_TEST_CHECK(os::has_ram_headroom(4096, 0));
    SEPPIA_TEST_CHECK(!os::has_ram_headroom(capped_avail + 1, 0));
    SEPPIA_TEST_CHECK(!os::has_ram_headroom(4096, capped_avail));
    if (capped_avail > 4096) {
        SEPPIA_TEST_CHECK(os::has_ram_headroom(4096, capped_avail - 4096));
        SEPPIA_TEST_CHECK(!os::has_ram_headroom(4096, capped_avail - 4095));
    }
    test::ScopedEnv pin_zero("SEPPIA_HOST_PIN_LIMIT_MB", "0");
    SEPPIA_TEST_CHECK(!os::within_pin_limit(4096));
}

void test_readonly_file_and_library() {
    test::TempDir tmp("os_pread");
    const auto p = tmp.child("data.bin");
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out << "0123456789abcdef";
    }
    const os::FileHandle fh = os::open_readonly(p);
    SEPPIA_TEST_CHECK(fh != os::k_invalid_file);
    std::byte buf[6]{};
    os::pread_all(fh, 4, sizeof(buf), buf);
    SEPPIA_TEST_CHECK(std::memcmp(buf, "456789", 6) == 0);
    SEPPIA_TEST_THROWS(os::pread_all(fh, 14, 4, buf), std::runtime_error);
    os::close_file(fh);
    os::close_file(os::k_invalid_file);

    SEPPIA_TEST_THROWS((void)os::open_readonly(tmp.child("missing.bin")), std::runtime_error);
    SEPPIA_TEST_CHECK(os::open_library({"nonexistent_seppia_lib_xyz.so"}) == nullptr);
    SEPPIA_TEST_CHECK(os::library_symbol(nullptr, "sym") == nullptr);
}

void test_direct_writer_and_file_io() {
    test::TempDir tmp("os_direct_writer");
    const auto p = tmp.child("direct.bin");
    constexpr std::size_t k_align = os::DirectWriter::k_align_bytes;
    constexpr std::size_t k_total = 32 * 1024;

    SEPPIA_TEST_THROWS(os::DirectWriter(p, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(os::DirectWriter(p, 1234), std::invalid_argument);

    std::vector<uint8_t> expected(k_total, 0);
    for (std::size_t i = 0; i < 16384; ++i) {
        expected[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    constexpr std::size_t k_unaligned_len = 5003;
    std::vector<uint8_t> unaligned_src(k_unaligned_len + 13, 0);
    for (std::size_t i = 0; i < k_unaligned_len; ++i) {
        unaligned_src[7 + i] = static_cast<uint8_t>((i * 197u + 11u) & 0xFFu);
        expected[16384 + i] = unaligned_src[7 + i];
    }

    {
        void* aligned_src = os::alloc_host(16384);
        std::memcpy(aligned_src, expected.data(), 16384);
        os::DirectWriter w(p, k_total);
        SEPPIA_TEST_THROWS(w.write_at(128, aligned_src, k_align), std::invalid_argument);
        SEPPIA_TEST_THROWS(w.write_at(0, nullptr, k_align), std::invalid_argument);
        w.write_at(0, aligned_src, 16384);
        w.flush_range(0, 16384);
        os::free_host(aligned_src, 16384);

        os::DirectWriter moved(std::move(w));
        moved.write_at(16384, unaligned_src.data() + 7, k_unaligned_len);
        moved.flush_range(16384, 8192);
        moved.close();
        moved.close();
    }

    os::MappedFile mf(p);
    SEPPIA_TEST_EQ(mf.size(), k_total);
    SEPPIA_TEST_CHECK(std::memcmp(mf.data(), expected.data(), k_total) == 0);

    void* direct_buf = os::alloc_host(k_total);
    std::memset(direct_buf, 0xFF, k_total);
    mf.read_direct(0, direct_buf, k_total);
    SEPPIA_TEST_CHECK(std::memcmp(direct_buf, expected.data(), k_total) == 0);
    os::free_host(direct_buf, k_total);

    std::vector<uint8_t> cached_buf(k_unaligned_len, 0);
    mf.read_cached(16384, cached_buf.data(), cached_buf.size());
    SEPPIA_TEST_CHECK(std::memcmp(cached_buf.data(), expected.data() + 16384, cached_buf.size()) ==
                      0);
    mf.advise_dontneed(0, k_total);
    (void)os::MappedFile::prefers_file_backed_tail(k_total);

    const auto sp = tmp.child("sync.bin");
    std::FILE* fp = os::open_file_write(sp);
    SEPPIA_TEST_CHECK(fp != nullptr);
    const char msg[] = "seppia-sync-test";
    SEPPIA_TEST_EQ(std::fwrite(msg, 1, sizeof(msg) - 1, fp), sizeof(msg) - 1);
    SEPPIA_TEST_EQ(std::fflush(fp), 0);
    os::sync_file(fp, sp);
    std::fclose(fp);
    SEPPIA_TEST_EQ(os::read_text(sp), std::string("seppia-sync-test"));
    SEPPIA_TEST_THROWS(os::sync_file(nullptr, sp), std::runtime_error);
}

void test_async_prefaulter_lifecycle() {
    test::TempDir tmp("os_prefault");
    const auto p = tmp.child("blob.bin");
    constexpr std::size_t k_bytes = std::size_t{4} << 20;
    {
        std::vector<std::byte> buf(k_bytes, std::byte{0x5A});
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(k_bytes));
    }

    os::MappedFile mf(p);
    mf.advise_dontneed();
    mf.advise_random();
    mf.advise_willneed(0, 65536);

    os::AsyncPrefaulter pf;
    SEPPIA_TEST_CHECK(!pf.active());
    SEPPIA_TEST_CHECK(!pf.finished());
    pf.start({os::PrefaultRange{mf.data(), mf.size()}});

    os::AsyncPrefaulter moved(std::move(pf));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!moved.finished() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    SEPPIA_TEST_CHECK(moved.finished());
    SEPPIA_TEST_EQ(moved.prefaulted_bytes(), k_bytes);
#if defined(__linux__) || defined(__APPLE__)
    SEPPIA_TEST_EQ(mf.resident_bytes(), k_bytes);
#endif

    os::AsyncPrefaulter target;
    target.start({os::PrefaultRange{mf.data(), mf.size()}});
    target = std::move(moved);
    SEPPIA_TEST_CHECK(target.finished());
    target.stop();
    SEPPIA_TEST_CHECK(!target.active());
    SEPPIA_TEST_CHECK(!target.finished());
    SEPPIA_TEST_EQ(target.prefaulted_bytes(), std::size_t{0});
}

void test_pin_quota_page_alignment() {
    constexpr std::size_t k_page_bytes = 4096;
    SEPPIA_TEST_CHECK(!cuda::detail::align_pin_bytes(0, k_page_bytes).has_value());
    SEPPIA_TEST_CHECK(!cuda::detail::align_pin_bytes(4096, 0).has_value());
    SEPPIA_TEST_CHECK(
        !cuda::detail::align_pin_bytes(std::numeric_limits<std::size_t>::max(), k_page_bytes)
             .has_value());
    SEPPIA_TEST_EQ(cuda::detail::align_pin_bytes(1, k_page_bytes).value_or(0), k_page_bytes);
    SEPPIA_TEST_EQ(cuda::detail::align_pin_bytes(k_page_bytes, k_page_bytes).value_or(0),
                   k_page_bytes);
    SEPPIA_TEST_EQ(cuda::detail::align_pin_bytes(k_page_bytes + 2048, k_page_bytes).value_or(0),
                   2 * k_page_bytes);

    constexpr std::size_t k_win_total_bytes = std::size_t{8340749} * k_page_bytes;
    constexpr std::size_t k_win_half_bytes = k_win_total_bytes / 2;
    constexpr std::size_t k_pinned_bytes = std::size_t{2898176} * k_page_bytes;
    const std::size_t rem_unaligned_bytes = k_win_half_bytes - k_pinned_bytes;
    SEPPIA_TEST_EQ(rem_unaligned_bytes % k_page_bytes, std::size_t{2048});
    SEPPIA_TEST_CHECK(!cuda::detail::fits_pin_quota(rem_unaligned_bytes, k_pinned_bytes,
                                                    k_win_half_bytes, k_page_bytes));
    const std::size_t rem_aligned_bytes = (rem_unaligned_bytes / k_page_bytes) * k_page_bytes;
    SEPPIA_TEST_CHECK(cuda::detail::fits_pin_quota(rem_aligned_bytes, k_pinned_bytes,
                                                   k_win_half_bytes, k_page_bytes));
    SEPPIA_TEST_CHECK(!cuda::detail::fits_pin_quota(rem_aligned_bytes + 1, k_pinned_bytes,
                                                    k_win_half_bytes, k_page_bytes));
}

}  // namespace

int main() {
    return seppia::test::run("core_os_memory", [] {
        test_aligned_alloc();
        test_host_alloc_and_reserve();
        test_copy_stream();
        test_page_size_and_ram_budget();
        test_pagefile_drive();
        test_pagefile_growth();
        test_pin_limit_policy();
        test_pin_quota_page_alignment();
        test_pageable_fallback_lifecycle();
        test_mapped_file_direct_and_cached();
        test_direct_writer_and_file_io();
        test_atomic_replace();
        test_readonly_file_and_library();
        test_async_prefaulter_lifecycle();
    });
}
