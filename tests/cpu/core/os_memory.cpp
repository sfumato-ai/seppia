#include "cuda/buffer.h"
#include "core/os.h"
#include "test_support.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __linux__
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

namespace {

using namespace seppia;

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
    const bool pin_win_or_wsl = os::is_wddm_host();
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        test::ScopedEnv ram("SEPPIA_HOST_RAM_MB", nullptr);
        const std::size_t lim = os::host_pin_limit_bytes();
        SEPPIA_TEST_CHECK(lim > 0);
        SEPPIA_TEST_EQ(lim, default_host_pin_limit_bytes(os::ram_total_bytes(), pin_win_or_wsl));
        SEPPIA_TEST_CHECK(!os::has_host_pin_limit_override());
        SEPPIA_TEST_CHECK(os::within_pin_limit(lim));
        if (lim < std::numeric_limits<std::size_t>::max()) {
            SEPPIA_TEST_CHECK(!os::within_pin_limit(lim + 1));
        }
    }
    for (const char* ram_mb : {"2048", "16384"}) {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        test::ScopedEnv ram("SEPPIA_HOST_RAM_MB", ram_mb);
        SEPPIA_TEST_EQ(os::host_pin_limit_bytes(),
                       default_host_pin_limit_bytes(os::ram_total_bytes(), pin_win_or_wsl));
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

void test_pin_headroom_policy() {
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_HEADROOM_MB", nullptr);
        SEPPIA_TEST_CHECK(os::host_pin_headroom_bytes() > 0);
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_HEADROOM_MB", "0");
        SEPPIA_TEST_EQ(os::host_pin_headroom_bytes(), std::size_t{0});
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_HEADROOM_MB", "-5");
        SEPPIA_TEST_EQ(os::host_pin_headroom_bytes(), std::size_t{0});
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_HEADROOM_MB", "777");
        SEPPIA_TEST_EQ(os::host_pin_headroom_bytes(), std::size_t{777} << 20);
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_HEADROOM_MB", "not-a-number");
        SEPPIA_TEST_CHECK(os::host_pin_headroom_bytes() > 0);
    }
    os::trim_working_set(0);
    const std::size_t total = os::ram_total_bytes();
    SEPPIA_TEST_CHECK(total > 0);
    SEPPIA_TEST_EQ(os::host_mem_info().total_bytes, total);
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
    SEPPIA_TEST_CHECK(moved.version() == os::file_version(p));
    SEPPIA_TEST_CHECK(mf.version() == os::FileVersion{});
    SEPPIA_TEST_EQ(moved.size(), k_size);

    const auto empty_p = tmp.child("empty.bin");
    {
        std::ofstream out(empty_p, std::ios::binary | std::ios::trunc);
    }
    os::MappedFile empty_mf(empty_p);
    SEPPIA_TEST_CHECK(empty_mf.empty());
    SEPPIA_TEST_CHECK(empty_mf.version() == os::file_version(empty_p));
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
    SEPPIA_TEST_CHECK(info.commit_available_bytes > 0);
    SEPPIA_TEST_CHECK(info.effective_available_bytes() > 0 &&
                      info.effective_available_bytes() <= info.total_bytes);
#ifdef __linux__
    SEPPIA_TEST_CHECK(info.commit_available_bytes <= info.total_bytes);
#endif
    SEPPIA_TEST_CHECK(os::host_pin_headroom_bytes() > 0);
    if (const std::string expect_str = os::env_var("SEPPIA_EXPECT_MAX_RAM_BYTES");
        !expect_str.empty()) {
        const std::size_t expect_max =
            static_cast<std::size_t>(std::strtoull(expect_str.c_str(), nullptr, 10));
        SEPPIA_TEST_CHECK(expect_max > 0);
        SEPPIA_TEST_CHECK(info.total_bytes <= expect_max);
        SEPPIA_TEST_CHECK(info.available_bytes <= expect_max);
        SEPPIA_TEST_CHECK(info.commit_available_bytes <= expect_max);
        SEPPIA_TEST_CHECK(os::host_pin_limit_bytes() <= expect_max);
    }

    os::set_env("SEPPIA_HOST_RAM_MB", "10");
    SEPPIA_TEST_EQ(os::ram_total_bytes(), std::size_t{10} << 20);
    const os::HostMemInfo capped = os::host_mem_info();
    const std::size_t capped_avail = capped.effective_available_bytes();
    SEPPIA_TEST_CHECK(capped_avail <= (std::size_t{10} << 20));
    SEPPIA_TEST_CHECK(capped_avail > 0);
    SEPPIA_TEST_CHECK(!os::has_ram_headroom(0, 0));
    SEPPIA_TEST_CHECK(!mem::has_ram_headroom_bytes(0, capped_avail, 4096, 0));
    SEPPIA_TEST_CHECK(os::has_ram_headroom(4096, 0));
    {
        const auto parsed = os::detail::parse_proc_meminfo(
            "MemTotal:       65536 kB\n"
            "MemFree:        16384 kB\n"
            "MemAvailable:   32768 kB\n"
            "CmaTotal:        4096 kB\n"
            "CmaFree:         2048 kB\n"
            "CommitLimit:    81920 kB\n"
            "Committed_AS:   12288 kB\n"
            "SwapTotal:       8192 kB\n"
            "SwapFree:        4096 kB\n");
        SEPPIA_TEST_EQ(parsed.total_bytes, std::size_t{65536} * 1024);
        SEPPIA_TEST_EQ(parsed.available_bytes, std::size_t{32768} * 1024);
        SEPPIA_TEST_EQ(parsed.cma_total_bytes, std::size_t{4096} * 1024);
        SEPPIA_TEST_EQ(parsed.cma_free_bytes, std::size_t{2048} * 1024);
        SEPPIA_TEST_CHECK(parsed.has_cma_total);
        SEPPIA_TEST_EQ(parsed.commit_limit_bytes.value_or(0), std::size_t{81920} * 1024);
        SEPPIA_TEST_EQ(parsed.committed_bytes.value_or(0), std::size_t{12288} * 1024);
        SEPPIA_TEST_EQ(parsed.swap_total_bytes, uint64_t{8192} * 1024);
        SEPPIA_TEST_EQ(parsed.swap_free_bytes, uint64_t{4096} * 1024);
    }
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
    const auto version = os::file_version(fh);
    SEPPIA_TEST_CHECK(version && version == os::file_version(p));
    SEPPIA_TEST_EQ(version->size_bytes, 16u);
    SEPPIA_TEST_CHECK(!os::file_version(os::k_invalid_file));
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

#if defined(__linux__) && defined(__NR_io_uring_setup)
void test_direct_batch_without_io_uring() {
    constexpr std::size_t k_page = 4096;
    constexpr std::size_t k_pages = 96;
    const test::TempDir tmp("os_direct_batch", "/var/tmp");
    const auto p = tmp.child("pages.bin");
    std::vector<uint8_t> payload(k_pages * k_page - 317);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 251u + i / k_page) & 0xFFu);
    }
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    const os::MappedFile mf(p);
    SEPPIA_TEST_CHECK(mf.direct_align_bytes() != 0);
    auto* dst = static_cast<std::byte*>(os::alloc_host(k_pages * k_page));
    std::vector<os::DirectReadOp> ops(k_pages);
    for (std::size_t i = 0; i < k_pages; ++i) {
        ops[i] = os::DirectReadOp{(k_pages - 1 - i) * k_page, dst + i * k_page, k_page};
    }

    std::exception_ptr reader_err;
    std::thread([&] {
        struct sock_filter fail_io_uring_and_pread[] = {
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 2, 0),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_pread64, 1, 0),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOMEM),
        };
        const struct sock_fprog prog{std::size(fail_io_uring_and_pread), fail_io_uring_and_pread};
        try {
            SEPPIA_TEST_EQ(::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
            SEPPIA_TEST_EQ(::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog), 0);
            mf.read_direct_batch(ops);
        } catch (...) {
            reader_err = std::current_exception();
        }
    }).join();
    if (reader_err) std::rethrow_exception(reader_err);
    for (std::size_t i = 0; i < k_pages; ++i) {
        const std::size_t offset = ops[i].aligned_offset_bytes;
        SEPPIA_TEST_CHECK(std::memcmp(dst + i * k_page, payload.data() + offset,
                                      std::min(k_page, payload.size() - offset)) == 0);
    }
    os::free_host(dst, k_pages * k_page);
}
#endif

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
#ifdef __linux__
    const std::size_t pg = os::page_size_bytes();
    const std::size_t half_plus_partial = (k_bytes / 2) + 128;
    mf.advise_dontneed_range(mf.data(), half_plus_partial);
    const std::size_t boundary_pg_off = (half_plus_partial / pg) * pg;
    SEPPIA_TEST_EQ(mf.resident_bytes(boundary_pg_off, k_bytes - boundary_pg_off),
                   k_bytes - boundary_pg_off);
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
    SEPPIA_TEST_CHECK(!mem::align_pin_bytes(0, k_page_bytes).has_value());
    SEPPIA_TEST_CHECK(!mem::align_pin_bytes(4096, 0).has_value());
    SEPPIA_TEST_CHECK(
        !mem::align_pin_bytes(std::numeric_limits<std::size_t>::max(), k_page_bytes)
             .has_value());
    SEPPIA_TEST_EQ(mem::align_pin_bytes(1, k_page_bytes).value_or(0), k_page_bytes);
    SEPPIA_TEST_EQ(mem::align_pin_bytes(k_page_bytes, k_page_bytes).value_or(0),
                   k_page_bytes);
    SEPPIA_TEST_EQ(mem::align_pin_bytes(k_page_bytes + 2048, k_page_bytes).value_or(0),
                   2 * k_page_bytes);

    constexpr auto max = std::numeric_limits<std::size_t>::max();
    for (std::size_t page = 1; page <= 4096; ++page) {
        const auto last_page = (max / page) * page;
        for (auto bytes : {std::size_t{1}, page, page + 1, last_page - 1, last_page, max}) {
            const auto quota = mem::align_pin_bytes(bytes, page);
            const auto pages = (bytes - 1) / page + 1;
            const bool valid = pages <= max / page;
            SEPPIA_TEST_EQ(quota.has_value(), valid);
            if (!valid) continue;
            const auto expected = pages * page;
            SEPPIA_TEST_EQ(*quota, expected);
            SEPPIA_TEST_EQ(mem::pin_charge(bytes, page), expected);
            SEPPIA_TEST_CHECK(!cuda::detail::fits_pin_quota(bytes, 0, expected - 1, page));
            SEPPIA_TEST_CHECK(cuda::detail::fits_pin_quota(bytes, 0, expected, page));
            SEPPIA_TEST_CHECK(!cuda::detail::fits_pin_quota(bytes, 1, expected, page));
            if (expected < max) {
                SEPPIA_TEST_CHECK(cuda::detail::fits_pin_quota(bytes, 1, expected + 1, page));
            }
        }
    }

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

void test_cgroup_mem_parsers_and_clamp() {
    namespace fs = std::filesystem;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    test::TempDir tmp("os_cgroup");
    const fs::path& root = tmp.path();

    auto run_v2 = [&](const char* name, const std::string& proc_text, auto&& setup) {
        const fs::path cg_root = root / name;
        const fs::path proc_cg = root / (std::string("proc_") + name);
        test::write_text_file(proc_cg, proc_text);
        setup(cg_root);
        return os::detail::read_cgroup_mem(proc_cg, cg_root);
    };

    {
        const auto cap = run_v2("ancestor", "0::/parent/leaf\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "memory.max", std::to_string(16 * k_gib) + "\n");
            test::write_text_file(cg / "memory.current", std::to_string(1 * k_gib) + "\n");
            test::write_text_file(cg / "parent" / "memory.max", std::to_string(8 * k_gib) + "\n");
            test::write_text_file(cg / "parent" / "memory.current",
                                  std::to_string(2 * k_gib) + "\n");
            test::write_text_file(cg / "parent" / "memory.stat",
                                  "anon 1073741824\ninactive_file " + std::to_string(k_gib) + "\n");
            test::write_text_file(cg / "parent" / "leaf" / "memory.max",
                                  std::to_string(12 * k_gib) + "\n");
            test::write_text_file(cg / "parent" / "leaf" / "memory.current",
                                  std::to_string(2 * k_gib) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 7 * k_gib);
    }
    {
        const auto cap = run_v2("inactive_clamp", "0::/slice\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "slice" / "memory.max", std::to_string(4 * k_gib) + "\n");
            test::write_text_file(cg / "slice" / "memory.current",
                                  std::to_string(1 * k_gib) + "\n");
            test::write_text_file(cg / "slice" / "memory.stat",
                                  "inactive_file " + std::to_string(5 * k_gib) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 4 * k_gib);
    }
    {
        const auto cap = run_v2("over_no_reclaim", "0::/over\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "over" / "memory.max", std::to_string(4 * k_gib) + "\n");
            test::write_text_file(cg / "over" / "memory.current", std::to_string(5 * k_gib) + "\n");
            test::write_text_file(cg / "over" / "memory.stat",
                                  "inactive_file " + std::to_string(k_gib / 2) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, std::size_t{0});
    }
    {
        const auto cap = run_v2("over_reclaim", "0::/over2\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "over2" / "memory.max", std::to_string(4 * k_gib) + "\n");
            test::write_text_file(cg / "over2" / "memory.current",
                                  std::to_string(5 * k_gib) + "\n");
            test::write_text_file(cg / "over2" / "memory.stat",
                                  "inactive_file " + std::to_string(2 * k_gib) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 1 * k_gib);
    }
    {
        const auto cap = run_v2("stat_exact_key", "0::/exact\r\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "exact" / "memory.max", std::to_string(8 * k_gib) + "\r\n");
            test::write_text_file(cg / "exact" / "memory.current",
                                  std::to_string(3 * k_gib) + "\r\n");
            test::write_text_file(cg / "exact" / "memory.stat",
                                  "malformed_no_val\nbad_field not_a_number\ntotal_inactive_file " +
                                      std::to_string(4 * k_gib) + "\ninactive_file_extra " +
                                      std::to_string(4 * k_gib) + "\ninactive_file " +
                                      std::to_string(1 * k_gib) + "\r\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }
    {
        const auto cap = run_v2("stat_bad_val", "0::/badstat\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "badstat" / "memory.max", std::to_string(8 * k_gib) + "\n");
            test::write_text_file(cg / "badstat" / "memory.current",
                                  std::to_string(3 * k_gib) + "\n");
            test::write_text_file(cg / "badstat" / "memory.stat", "inactive_file -1024\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 5 * k_gib);
    }
    {
        const auto cap = run_v2("root_crlf", "0::/\r\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "memory.max", std::to_string(6 * k_gib) + "\r\n");
            test::write_text_file(cg / "memory.current", "0\r\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 6 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }
    {
        const auto cap = run_v2("missing_current_fail_closed", "0::/nocurrent\n",
                                [&](const fs::path& cg) {
                                    test::write_text_file(cg / "nocurrent" / "memory.max",
                                                          std::to_string(6 * k_gib) + "\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, 6 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, std::size_t{0});
    }
    {
        const auto cap = run_v2("v2_active_file_reclaimable_no_file_total", "0::/mmap_weights\n",
                                [&](const fs::path& cg) {
                                    test::write_text_file(cg / "mmap_weights" / "memory.max",
                                                          std::to_string(8 * k_gib) + "\n");
                                    test::write_text_file(cg / "mmap_weights" / "memory.current",
                                                          std::to_string(6 * k_gib) + "\n");
                                    test::write_text_file(
                                        cg / "mmap_weights" / "memory.stat",
                                        "anon " + std::to_string(1 * k_gib) + "\nactive_file " +
                                            std::to_string(4 * k_gib) + "\ninactive_file " +
                                            std::to_string(1 * k_gib) +
                                            "\nfile_dirty 0\nfile_writeback 0\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 7 * k_gib);
    }
    {
        const auto cap_cold = run_v2("v2_mmap_lru_cold", "0::/gguf_ple\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "gguf_ple" / "memory.max", std::to_string(40 * k_gib) + "\n");
            test::write_text_file(cg / "gguf_ple" / "memory.current",
                                  std::to_string(31 * k_gib) + "\n");
            test::write_text_file(
                cg / "gguf_ple" / "memory.stat",
                "anon " + std::to_string(8 * k_gib) + "\nfile " + std::to_string(23 * k_gib) +
                    "\nfile_mapped " + std::to_string(11 * k_gib) + "\ninactive_file " +
                    std::to_string(12 * k_gib) + "\nactive_file " + std::to_string(11 * k_gib) +
                    "\nshmem 0\nunevictable 0\nfile_dirty 0\nfile_writeback 0\n");
        });
        const auto cap_promoted =
            run_v2("v2_mmap_lru_promoted", "0::/gguf_ple\n", [&](const fs::path& cg) {
                test::write_text_file(cg / "gguf_ple" / "memory.max",
                                      std::to_string(40 * k_gib) + "\n");
                test::write_text_file(cg / "gguf_ple" / "memory.current",
                                      std::to_string(31 * k_gib) + "\n");
                test::write_text_file(
                    cg / "gguf_ple" / "memory.stat",
                    "anon " + std::to_string(8 * k_gib) + "\nfile " + std::to_string(23 * k_gib) +
                        "\nfile_mapped " + std::to_string(11 * k_gib) + "\ninactive_file " +
                        std::to_string(9 * k_gib) + "\nactive_file " +
                        std::to_string(14 * k_gib) +
                        "\nshmem 0\nunevictable 0\nfile_dirty 0\nfile_writeback 0\n");
            });
        const auto cap_all_active =
            run_v2("v2_mmap_lru_all_active", "0::/gguf_ple\n", [&](const fs::path& cg) {
                test::write_text_file(cg / "gguf_ple" / "memory.max",
                                      std::to_string(40 * k_gib) + "\n");
                test::write_text_file(cg / "gguf_ple" / "memory.current",
                                      std::to_string(31 * k_gib) + "\n");
                test::write_text_file(
                    cg / "gguf_ple" / "memory.stat",
                    "anon " + std::to_string(8 * k_gib) + "\nfile " + std::to_string(23 * k_gib) +
                        "\nfile_mapped " + std::to_string(11 * k_gib) + "\ninactive_file 0" +
                        "\nactive_file " + std::to_string(23 * k_gib) +
                        "\nshmem 0\nunevictable 0\nfile_dirty 0\nfile_writeback 0\n");
            });
        SEPPIA_TEST_EQ(cap_cold.limit_bytes, 40 * k_gib);
        SEPPIA_TEST_EQ(cap_cold.available_bytes, 32 * k_gib);
        SEPPIA_TEST_EQ(cap_promoted.available_bytes, cap_cold.available_bytes);
        SEPPIA_TEST_EQ(cap_all_active.available_bytes, cap_cold.available_bytes);
    }
    {
        const auto cap = run_v2("v2_excludes_non_reclaimable", "0::/clean_pagecache\n",
                                [&](const fs::path& cg) {
                                    test::write_text_file(cg / "clean_pagecache" / "memory.max",
                                                          std::to_string(38 * k_gib) + "\n");
                                    test::write_text_file(cg / "clean_pagecache" / "memory.current",
                                                          std::to_string(30 * k_gib) + "\n");
                                    test::write_text_file(
                                        cg / "clean_pagecache" / "memory.stat",
                                        "file " + std::to_string(22 * k_gib) + "\nactive_file " +
                                            std::to_string(18 * k_gib) + "\ninactive_file " +
                                            std::to_string(2 * k_gib) + "\nfile_mapped " +
                                            std::to_string(4 * k_gib) + "\nshmem " +
                                            std::to_string(1 * k_gib) + "\nunevictable " +
                                            std::to_string(1 * k_gib) + "\nfile_dirty " +
                                            std::to_string(1 * k_gib) + "\nfile_writeback " +
                                            std::to_string(1 * k_gib) + "\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, 38 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 26 * k_gib);
    }
    {
        const auto cap = run_v2("v2_file_only_clean_cap", "0::/file_only\n",
                                [&](const fs::path& cg) {
                                    test::write_text_file(cg / "file_only" / "memory.max",
                                                          std::to_string(38 * k_gib) + "\n");
                                    test::write_text_file(cg / "file_only" / "memory.current",
                                                          std::to_string(30 * k_gib) + "\n");
                                    test::write_text_file(
                                        cg / "file_only" / "memory.stat",
                                        "file " + std::to_string(22 * k_gib) + "\nfile_mapped " +
                                            std::to_string(11 * k_gib) + "\nshmem " +
                                            std::to_string(1 * k_gib) + "\nunevictable " +
                                            std::to_string(1 * k_gib) + "\nfile_dirty " +
                                            std::to_string(1 * k_gib) + "\nfile_writeback " +
                                            std::to_string(1 * k_gib) + "\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, 38 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 26 * k_gib);
    }
    {
        const auto cap = run_v2("v2_listed_clamped_by_clean_cap", "0::/clamped\n",
                                [&](const fs::path& cg) {
                                    test::write_text_file(cg / "clamped" / "memory.max",
                                                          std::to_string(20 * k_gib) + "\n");
                                    test::write_text_file(cg / "clamped" / "memory.current",
                                                          std::to_string(15 * k_gib) + "\n");
                                    test::write_text_file(
                                        cg / "clamped" / "memory.stat",
                                        "file " + std::to_string(10 * k_gib) + "\nactive_file " +
                                            std::to_string(8 * k_gib) + "\ninactive_file " +
                                            std::to_string(6 * k_gib) + "\nshmem " +
                                            std::to_string(2 * k_gib) + "\nunevictable " +
                                            std::to_string(1 * k_gib) + "\nfile_dirty " +
                                            std::to_string(1 * k_gib) + "\nfile_writeback 0\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, 20 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 11 * k_gib);
    }
    {
        const auto cap = run_v2("v2_dirty_writeback_saturate_zero", "0::/dirty_sat\n",
                                [&](const fs::path& cg) {
                                    test::write_text_file(cg / "dirty_sat" / "memory.max",
                                                          std::to_string(16 * k_gib) + "\n");
                                    test::write_text_file(cg / "dirty_sat" / "memory.current",
                                                          std::to_string(10 * k_gib) + "\n");
                                    test::write_text_file(
                                        cg / "dirty_sat" / "memory.stat",
                                        "file " + std::to_string(5 * k_gib) + "\nactive_file " +
                                            std::to_string(3 * k_gib) + "\ninactive_file " +
                                            std::to_string(2 * k_gib) + "\nfile_dirty " +
                                            std::to_string(4 * k_gib) + "\nfile_writeback " +
                                            std::to_string(2 * k_gib) + "\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, 16 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }
    {
        const auto cap = run_v2("v2_shmem_unevictable_exceed_file", "0::/nonreclaim_sat\n",
                                [&](const fs::path& cg) {
                                    test::write_text_file(cg / "nonreclaim_sat" / "memory.max",
                                                          std::to_string(16 * k_gib) + "\n");
                                    test::write_text_file(cg / "nonreclaim_sat" / "memory.current",
                                                          std::to_string(10 * k_gib) + "\n");
                                    test::write_text_file(
                                        cg / "nonreclaim_sat" / "memory.stat",
                                        "file " + std::to_string(3 * k_gib) + "\nactive_file " +
                                            std::to_string(1 * k_gib) + "\ninactive_file " +
                                            std::to_string(1 * k_gib) + "\nshmem " +
                                            std::to_string(2 * k_gib) + "\nunevictable " +
                                            std::to_string(2 * k_gib) + "\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, 16 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }
#ifndef _WIN32
    {
        const auto cap =
            run_v2("colons", "0::/user.slice/session:1\r\n", [&](const fs::path& cg) {
                test::write_text_file(cg / "user.slice" / "session:1" / "memory.max",
                                      std::to_string(5 * k_gib) + "\n");
                test::write_text_file(cg / "user.slice" / "session:1" / "memory.current", "0\n");
            });
        SEPPIA_TEST_EQ(cap.limit_bytes, 5 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 5 * k_gib);
    }
#endif
    {
        const auto cap = run_v2("unlimited", "0::/free\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "memory.max", "max\n");
            test::write_text_file(cg / "free" / "memory.max", "max\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }
    {
        const auto cap = run_v2("corrupt", "1:name=systemd:/foo\n", [&](const fs::path&) {});
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }
    for (const char* bad_val :
         {"", "-123\n", "4096 junk\n", "4096\njunk\n", "99999999999999999999999999999\n"}) {
        const auto cap = run_v2("malformed", "0::/bad\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "bad" / "memory.max", bad_val);
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }
    {
        const auto cap = run_v2("traversal", "0::/parent/../escape\n", [&](const fs::path& cg) {
            test::write_text_file(cg / "memory.max", std::to_string(4 * k_gib) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }
    {
        const auto cap =
            os::detail::read_cgroup_mem(root / "nonexistent_proc", root / "nonexistent_cg");
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }

    auto run_v1 = [&](const char* name, const std::string& proc_text, std::size_t host_total,
                      auto&& setup) {
        const fs::path cg_root = root / name;
        const fs::path proc_cg = root / (std::string("proc_") + name);
        test::write_text_file(proc_cg, proc_text);
        setup(cg_root);
        return os::detail::read_cgroup_v1_mem(proc_cg, cg_root, host_total);
    };
    {
        const auto cap =
            run_v1("v1_limit", "4:cpu,memory:/kubepods/pod1\n", 64 * k_gib, [&](const fs::path& cg) {
                test::write_text_file(cg / "memory" / "kubepods" / "memory.limit_in_bytes",
                                      std::to_string(16 * k_gib) + "\n");
                test::write_text_file(cg / "memory" / "kubepods" / "pod1" / "memory.limit_in_bytes",
                                      std::to_string(8 * k_gib) + "\n");
                test::write_text_file(cg / "memory" / "kubepods" / "pod1" / "memory.usage_in_bytes",
                                      std::to_string(3 * k_gib) + "\n");
                test::write_text_file(cg / "memory" / "kubepods" / "pod1" / "memory.stat",
                                      "inactive_file " + std::to_string(k_gib / 2) +
                                          "\ntotal_inactive_file " + std::to_string(1 * k_gib) +
                                          "\n");
            });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }
    {
        const auto cap =
            run_v1("v1_active_file", "4:cpu,memory:/kubepods/pod_act\n", 64 * k_gib,
                   [&](const fs::path& cg) {
                       const fs::path pod = cg / "memory" / "kubepods" / "pod_act";
                       test::write_text_file(pod / "memory.limit_in_bytes",
                                             std::to_string(16 * k_gib) + "\n");
                       test::write_text_file(pod / "memory.usage_in_bytes",
                                             std::to_string(12 * k_gib) + "\n");
                       test::write_text_file(
                           pod / "memory.stat",
                           "inactive_file " + std::to_string(512ULL << 20) + "\nactive_file " +
                               std::to_string(1 * k_gib) + "\ndirty " + std::to_string(k_gib / 4) +
                               "\nwriteback " + std::to_string(k_gib / 4) +
                               "\ntotal_inactive_file " + std::to_string(2 * k_gib) +
                               "\ntotal_active_file " + std::to_string(8 * k_gib) +
                               "\ntotal_dirty " + std::to_string(1 * k_gib) +
                               "\ntotal_writeback " + std::to_string(512ULL << 20) + "\n");
                   });
        SEPPIA_TEST_EQ(cap.limit_bytes, 16 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 12 * k_gib + (512ULL << 20));
    }
    {
        const auto cap =
            run_v1("v1_local_fallback", "4:memory:/pod_loc\n", 64 * k_gib,
                   [&](const fs::path& cg) {
                       const fs::path pod = cg / "memory" / "pod_loc";
                       test::write_text_file(pod / "memory.limit_in_bytes",
                                             std::to_string(16 * k_gib) + "\n");
                       test::write_text_file(pod / "memory.usage_in_bytes",
                                             std::to_string(10 * k_gib) + "\n");
                       test::write_text_file(
                           pod / "memory.stat",
                           "rss " + std::to_string(2 * k_gib) + "\nshmem " +
                               std::to_string(1 * k_gib) + "\nunevictable " +
                               std::to_string(1 * k_gib) + "\ninactive_file " +
                               std::to_string(1 * k_gib) + "\nactive_file " +
                               std::to_string(6 * k_gib) + "\ndirty " + std::to_string(1 * k_gib) +
                               "\nwriteback " + std::to_string(1 * k_gib) + "\n");
                   });
        SEPPIA_TEST_EQ(cap.limit_bytes, 16 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 11 * k_gib);
    }
    {
        const auto cap =
            run_v1("v1_dirty_saturate", "4:memory:/pod_dirty\n", 64 * k_gib,
                   [&](const fs::path& cg) {
                       const fs::path pod = cg / "memory" / "pod_dirty";
                       test::write_text_file(pod / "memory.limit_in_bytes",
                                             std::to_string(8 * k_gib) + "\n");
                       test::write_text_file(pod / "memory.usage_in_bytes",
                                             std::to_string(5 * k_gib) + "\n");
                       test::write_text_file(
                           pod / "memory.stat",
                           "total_inactive_file " + std::to_string(1 * k_gib) +
                               "\ntotal_active_file " + std::to_string(1 * k_gib) +
                               "\ntotal_dirty " + std::to_string(2 * k_gib) +
                               "\ntotal_writeback " + std::to_string(1 * k_gib) + "\n");
                   });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 3 * k_gib);
    }
    {
        const auto cap =
            run_v1("v1_total_zero_override", "4:memory:/pod_zero\n", 64 * k_gib,
                   [&](const fs::path& cg) {
                       const fs::path pod = cg / "memory" / "pod_zero";
                       test::write_text_file(pod / "memory.limit_in_bytes",
                                             std::to_string(8 * k_gib) + "\n");
                       test::write_text_file(pod / "memory.usage_in_bytes",
                                             std::to_string(4 * k_gib) + "\n");
                       test::write_text_file(
                           pod / "memory.stat",
                           "active_file " + std::to_string(3 * k_gib) +
                               "\ntotal_active_file 0\ntotal_inactive_file " +
                               std::to_string(1 * k_gib) + "\n");
                   });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 5 * k_gib);
    }
    {
        const auto cap = run_v1("v1_unlimited", "4:memory:/free\n", 64 * k_gib,
                                [&](const fs::path& cg) {
                                    test::write_text_file(
                                        cg / "memory" / "free" / "memory.limit_in_bytes",
                                        std::to_string(std::size_t{9223372036854771712ULL}) + "\n");
                                });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }
    {
        const auto cap =
            run_v1("v1_traversal", "4:memory:/a/../escape\n", 64 * k_gib, [&](const fs::path& cg) {
                test::write_text_file(cg / "memory" / "memory.limit_in_bytes",
                                      std::to_string(4 * k_gib) + "\n");
            });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }

    const os::HostMemInfo host{64 * k_gib, 48 * k_gib, 48 * k_gib, 2 * k_gib};
    const os::HostMemInfo clamped =
        os::detail::clamp_cgroup_mem(host, os::detail::CgroupMemCap{8 * k_gib, 5 * k_gib});
    SEPPIA_TEST_EQ(clamped.total_bytes, 8 * k_gib);
    SEPPIA_TEST_EQ(clamped.available_bytes, 5 * k_gib);
    SEPPIA_TEST_EQ(clamped.commit_available_bytes, 5 * k_gib);
    SEPPIA_TEST_EQ(clamped.reclaimable_ws_bytes, 2 * k_gib);

    const os::HostMemInfo tight_ws =
        os::detail::clamp_cgroup_mem(host, os::detail::CgroupMemCap{8 * k_gib, 1 * k_gib});
    SEPPIA_TEST_EQ(tight_ws.available_bytes, 1 * k_gib);
    SEPPIA_TEST_EQ(tight_ws.reclaimable_ws_bytes, 1 * k_gib);

    const os::HostMemInfo looser =
        os::detail::clamp_cgroup_mem(host, os::detail::CgroupMemCap{128 * k_gib, 100 * k_gib});
    SEPPIA_TEST_EQ(looser.total_bytes, 64 * k_gib);
    SEPPIA_TEST_EQ(looser.available_bytes, 48 * k_gib);
    SEPPIA_TEST_EQ(looser.commit_available_bytes, 48 * k_gib);

    const os::HostMemInfo unlimited = os::detail::clamp_cgroup_mem(host, os::detail::CgroupMemCap{});
    SEPPIA_TEST_EQ(unlimited.total_bytes, host.total_bytes);
    SEPPIA_TEST_EQ(unlimited.available_bytes, host.available_bytes);
    SEPPIA_TEST_EQ(unlimited.commit_available_bytes, host.commit_available_bytes);

    const os::HostMemInfo zero_host = os::detail::clamp_cgroup_mem(
        os::HostMemInfo{}, os::detail::CgroupMemCap{8 * k_gib, 6 * k_gib});
    SEPPIA_TEST_EQ(zero_host.total_bytes, 8 * k_gib);
    SEPPIA_TEST_EQ(zero_host.available_bytes, std::size_t{0});
}

void test_iommu_gpu_detection() {
    namespace fs = std::filesystem;
    using os::detail::is_translating_iommu_type;
    using os::detail::sysfs_gpu_has_translating_iommu;

    SEPPIA_TEST_CHECK(is_translating_iommu_type("DMA"));
    SEPPIA_TEST_CHECK(is_translating_iommu_type("DMA-FQ\n"));
    SEPPIA_TEST_CHECK(is_translating_iommu_type("  DMA-FQ \r\n"));
    SEPPIA_TEST_CHECK(!is_translating_iommu_type("identity\n"));
    SEPPIA_TEST_CHECK(!is_translating_iommu_type("blocked"));
    SEPPIA_TEST_CHECK(!is_translating_iommu_type("unmanaged"));
    SEPPIA_TEST_CHECK(!is_translating_iommu_type("DMA-FQ-extra"));
    SEPPIA_TEST_CHECK(!is_translating_iommu_type(""));

    test::TempDir tmp("os_iommu");
    const fs::path& root = tmp.path();

    auto write_pci_dev = [](const fs::path& pci_root, const char* bdf, const char* vendor,
                            const char* pci_class, const char* iommu_type) {
        const fs::path dev = pci_root / bdf;
        if (vendor != nullptr) test::write_text_file(dev / "vendor", vendor);
        if (pci_class != nullptr) test::write_text_file(dev / "class", pci_class);
        if (iommu_type != nullptr) test::write_text_file(dev / "iommu_group" / "type", iommu_type);
    };

    SEPPIA_TEST_CHECK(!sysfs_gpu_has_translating_iommu(root / "nonexistent_sysfs"));
    {
        const fs::path not_a_dir = root / "not_a_dir";
        test::write_text_file(not_a_dir, "file\n");
        SEPPIA_TEST_CHECK(!sysfs_gpu_has_translating_iommu(not_a_dir));
    }

    {
        const fs::path pci = root / "dma_vga";
        write_pci_dev(pci, "pci_01_00_0", "0x10de\n", "0x030000\n", "DMA\n");
        SEPPIA_TEST_CHECK(sysfs_gpu_has_translating_iommu(pci));
    }
    {
        const fs::path pci = root / "dma_fq_3d";
        write_pci_dev(pci, "pci_02_00_0", "0X10DE\r\n", "0x030200\n", "DMA-FQ\n");
        SEPPIA_TEST_CHECK(sysfs_gpu_has_translating_iommu(pci));
    }
    {
        const fs::path pci = root / "identity_only";
        write_pci_dev(pci, "pci_01_00_0", "0x10de\n", "0x030000\n", "identity\n");
        SEPPIA_TEST_CHECK(!sysfs_gpu_has_translating_iommu(pci));
    }
    {
        const fs::path pci = root / "missing_iommu_group";
        write_pci_dev(pci, "pci_01_00_0", "0x10de\n", "0x030000\n", nullptr);
        SEPPIA_TEST_CHECK(!sysfs_gpu_has_translating_iommu(pci));
    }
    {
        const fs::path pci = root / "ignored_devices";
        write_pci_dev(pci, "pci_01_00_1", "0x10de\n", "0x040300\n", "DMA-FQ\n");
        write_pci_dev(pci, "pci_03_00_0", "0x1002\n", "0x030000\n", "DMA\n");
        write_pci_dev(pci, "pci_04_00_0", "0x8086\n", "0x030000\n", "DMA-FQ\n");
        write_pci_dev(pci, "pci_05_00_0", "0x10de\n", "0x03\n", "DMA\n");
        write_pci_dev(pci, "pci_06_00_0", "0x10de\n", "0x0300\n", "DMA\n");
        write_pci_dev(pci, "pci_07_00_0", "0x10de\n", "0x03000000\n", "DMA\n");
        write_pci_dev(pci, "pci_08_00_0", "10de\n", "0x030000\n", "DMA\n");
        write_pci_dev(pci, "pci_09_00_0", "0x10dg\n", "0x030000\n", "DMA\n");
        write_pci_dev(pci, "pci_0a_00_0", "0x\n", "0x030000\n", "DMA\n");
        write_pci_dev(pci, "pci_0b_00_0", "0x100000000\n", "0x030000\n", "DMA\n");
        SEPPIA_TEST_CHECK(!sysfs_gpu_has_translating_iommu(pci));
    }
    {
        const fs::path pci = root / "multi_gpu_mixed";
        write_pci_dev(pci, "pci_01_00_0", "0x10de\n", "0x030000\n", "identity\n");
        write_pci_dev(pci, "pci_02_00_0", "0x10de\n", "0x030200\n", "DMA-FQ\n");
        SEPPIA_TEST_CHECK(sysfs_gpu_has_translating_iommu(pci));
    }
#if !defined(_WIN32)
    {
        const fs::path pci = root / "symlinks_and_broken";
        const fs::path backing = root / "symlink_backing";
        const fs::path group_dir = backing / "iommu_group_7";
        const fs::path real_dev = backing / "real_gpu";
        test::write_text_file(group_dir / "type", "DMA-FQ\n");
        test::write_text_file(real_dev / "vendor", "0x10de\n");
        test::write_text_file(real_dev / "class", "0x030000\n");
        fs::create_directory_symlink(group_dir, real_dev / "iommu_group");

        write_pci_dev(pci, "pci_00_00_0", "0x10de\n", "0x030000\n", nullptr);
        fs::create_directory_symlink(backing / "dangling_group",
                                     pci / "pci_00_00_0" / "iommu_group");
        fs::create_directory_symlink(backing / "dangling_dev", pci / "pci_00_00_1");
        SEPPIA_TEST_CHECK(!sysfs_gpu_has_translating_iommu(pci));

        fs::create_directory_symlink(real_dev, pci / "pci_01_00_0");
        SEPPIA_TEST_CHECK(sysfs_gpu_has_translating_iommu(pci));
    }
#endif

#if !defined(__linux__)
    SEPPIA_TEST_CHECK(!os::has_translating_gpu_iommu());
#else
    (void)os::has_translating_gpu_iommu();
#endif
}

void test_wave_r2_durability_inode_cgroups_win_numa_env_and_signals() {
    namespace fs = std::filesystem;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    test::TempDir tmp("os_wave_r2");

    {
        const fs::path p = tmp.child("durable.bin");
        const uint64_t before = os::detail::direct_writer_sync_count();
        os::DirectWriter w(p, os::DirectWriter::k_align_bytes);
        alignas(4096) std::array<std::byte, 4096> buf{};
        buf.fill(std::byte{0x5A});
        w.write_at(0, buf.data(), buf.size());
        w.truncate_and_close(1234);
        SEPPIA_TEST_CHECK(os::detail::direct_writer_sync_count() >= before + 1);
        SEPPIA_TEST_EQ(fs::file_size(p), std::size_t{1234});
        SEPPIA_TEST_THROWS(os::DirectWriter(p, os::DirectWriter::k_align_bytes), std::runtime_error);
#ifndef _WIN32
        struct stat st {};
        SEPPIA_TEST_EQ(::stat(p.c_str(), &st), 0);
        SEPPIA_TEST_EQ(static_cast<unsigned>(st.st_mode & 0777u), 0600u);

        const fs::path target = tmp.child("symlink_target.bin");
        test::write_text_file(target, "original");
        const fs::path link = tmp.child("symlink_link.bin");
        fs::create_symlink(target, link);
        SEPPIA_TEST_CHECK(os::open_temp_file_exclusive(link) == nullptr);
        SEPPIA_TEST_CHECK(os::open_file_write(link) == nullptr);
        SEPPIA_TEST_THROWS(os::DirectWriter(link, os::DirectWriter::k_align_bytes),
                           std::runtime_error);
        SEPPIA_TEST_EQ(os::read_text(target), std::string("original"));

        const fs::path priv_dir = tmp.child("priv_sub");
        os::create_dir_private(priv_dir);
        struct stat dst {};
        SEPPIA_TEST_EQ(::stat(priv_dir.c_str(), &dst), 0);
        SEPPIA_TEST_EQ(static_cast<unsigned>(dst.st_mode & 0777u), 0700u);
#endif
    }

    {
        const fs::path file_p = tmp.child("inode_replace.bin");
        const fs::path repl_p = tmp.child("inode_replace_new.bin");
        constexpr std::size_t k_sz = 16384;
        std::vector<std::byte> bytes_a(k_sz, std::byte{0x11});
        std::vector<std::byte> bytes_b(k_sz, std::byte{0x22});
        {
            std::ofstream f(file_p, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes_a.data()),
                    static_cast<std::streamsize>(bytes_a.size()));
        }
        {
            std::ofstream f(repl_p, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes_b.data()),
                    static_cast<std::streamsize>(bytes_b.size()));
        }
        fs::last_write_time(repl_p, fs::last_write_time(file_p));
#ifndef _WIN32
        os::MappedFile mf(file_p);
        const auto initial = mf.version();
        SEPPIA_TEST_CHECK(initial == os::file_version(file_p));
        os::atomic_replace(repl_p, file_p, false);
        const auto replacement = os::file_version(file_p);
        SEPPIA_TEST_CHECK(replacement && *replacement != initial);
        SEPPIA_TEST_EQ(replacement->size_bytes, initial.size_bytes);
        SEPPIA_TEST_EQ(replacement->write_s, initial.write_s);
        SEPPIA_TEST_EQ(replacement->write_ns, initial.write_ns);
        SEPPIA_TEST_CHECK(replacement->fingerprint() != initial.fingerprint());
        SEPPIA_TEST_CHECK(mf.version() == initial);

        alignas(4096) std::array<std::byte, k_sz> direct_out{};
        std::vector<std::byte> cached_out(k_sz, std::byte{0});
        mf.read_direct(0, direct_out.data(), direct_out.size());
        mf.read_cached(0, cached_out.data(), cached_out.size());
        SEPPIA_TEST_CHECK(std::equal(direct_out.begin(), direct_out.end(), bytes_a.begin()));
        SEPPIA_TEST_CHECK(std::equal(cached_out.begin(), cached_out.end(), bytes_a.begin()));
#else
        const auto initial = os::file_version(file_p);
        SEPPIA_TEST_CHECK(initial.has_value());
        os::atomic_replace(repl_p, file_p, false);
        const auto replacement = os::file_version(file_p);
        SEPPIA_TEST_CHECK(replacement && *replacement != *initial);
        SEPPIA_TEST_EQ(replacement->size_bytes, initial->size_bytes);
        SEPPIA_TEST_CHECK(replacement->fingerprint() != initial->fingerprint());
#endif
    }

    {
        const fs::path cg = tmp.child("cg_v2_high");
        const fs::path proc_cg = tmp.child("proc_v2_high");
        test::write_text_file(proc_cg, "0::/job\n");
        test::write_text_file(cg / "job" / "memory.max", std::to_string(16 * k_gib) + "\n");
        test::write_text_file(cg / "job" / "memory.high", std::to_string(6 * k_gib) + "\n");
        test::write_text_file(cg / "job" / "memory.current", std::to_string(2 * k_gib) + "\n");
        const auto cap = os::detail::read_cgroup_mem(proc_cg, cg);
        SEPPIA_TEST_EQ(cap.limit_bytes, 6 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 4 * k_gib);
    }

    {
        const fs::path cg = tmp.child("cg_v1_cpuacct");
        const fs::path proc_cg = tmp.child("proc_v1_cpuacct");
        test::write_text_file(proc_cg, "3:cpu,cpuacct:/docker/abc\n");
        test::write_text_file(cg / "cpu,cpuacct" / "docker" / "abc" / "cpu.cfs_quota_us",
                              "400000\n");
        test::write_text_file(cg / "cpu,cpuacct" / "docker" / "abc" / "cpu.cfs_period_us",
                              "100000\n");
        SEPPIA_TEST_EQ(os::detail::read_cgroup_cpu_quota(proc_cg, cg), 4);
        SEPPIA_TEST_CHECK(os::effective_cpu_count() >= 1);
    }

    {
        std::vector<os::detail::WinNumaNodeRecord> numa_nodes{
            os::detail::WinNumaNodeRecord{0, {{0, ~uint64_t{0}}}},
            os::detail::WinNumaNodeRecord{1, {{1, ~uint64_t{0}}}},
        };
        std::vector<os::detail::WinCacheRecord> l3_caches{
            os::detail::WinCacheRecord{std::size_t{32} << 20, {{0, ~uint64_t{0}}}},
            os::detail::WinCacheRecord{std::size_t{32} << 20, {{1, ~uint64_t{0}}}},
        };
        std::vector<os::detail::WinCoreRecord> cores;
        for (uint16_t grp = 0; grp < 2; ++grp) {
            for (int c = 0; c < 32; ++c) {
                const uint64_t mask = uint64_t{3} << (c * 2);
                cores.push_back(os::detail::WinCoreRecord{0, {{grp, mask}}});
            }
        }
        const os::CpuTopology full =
            os::detail::build_win_cpu_topology(numa_nodes, l3_caches, cores);
        SEPPIA_TEST_EQ(full.logical_cpus, 128);
        SEPPIA_TEST_EQ(full.physical_cores, 64);
        SEPPIA_TEST_EQ(full.usable_physical_cores, 64);
        SEPPIA_TEST_EQ(full.numa_node_count, 2);
        SEPPIA_TEST_EQ(full.l3_groups.size(), std::size_t{2});
        SEPPIA_TEST_EQ(full.l3_groups[0].numa_node, 0);
        SEPPIA_TEST_EQ(full.l3_groups[1].numa_node, 1);
        SEPPIA_TEST_CHECK(full.l3_groups[1].physical_cpu_ids.front() >= 64);

        const std::array<os::detail::WinGroupMask, 1> only_g1{{{1, ~uint64_t{0}}}};
        SEPPIA_TEST_CHECK(!os::detail::is_win_numa_node_allowed(0, numa_nodes, only_g1));
        SEPPIA_TEST_CHECK(os::detail::is_win_numa_node_allowed(1, numa_nodes, only_g1));
        const os::CpuTopology restricted =
            os::detail::build_win_cpu_topology(numa_nodes, l3_caches, cores, only_g1);
        SEPPIA_TEST_EQ(restricted.usable_physical_cores, 32);
    }

    {
        const char* key = "SEPPIA_WAVE_R2_EMPTY_ENV_TEST";
        os::unset_env(key);
        SEPPIA_TEST_CHECK(!os::has_env(key));
        os::set_env(key, "");
        SEPPIA_TEST_CHECK(os::has_env(key));
        SEPPIA_TEST_EQ(os::env_var(key), std::string{});
        os::unset_env(key);
        SEPPIA_TEST_CHECK(!os::has_env(key));
    }

    {
        for (int iter = 0; iter < 8; ++iter) {
            auto waiter = std::make_unique<os::SignalWaiter>();
            std::atomic<bool> stop_poke{false};
            std::thread poker([&] {
                while (!stop_poke.load(std::memory_order_acquire)) {
                    waiter->trigger();
                    std::this_thread::yield();
                }
            });
            SEPPIA_TEST_CHECK(waiter->wait(50));
            stop_poke.store(true, std::memory_order_release);
            poker.join();
            waiter.reset();
        }
#ifndef _WIN32
        struct sigaction sa{};
        struct sigaction prev_usr1{};
        sa.sa_handler = [](int) noexcept {};
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        SEPPIA_TEST_EQ(::sigaction(SIGUSR1, &sa, &prev_usr1), 0);
        {
            os::SignalWaiter sw;
            std::atomic<bool> done{false};
            const pthread_t main_tid = ::pthread_self();
            std::thread kicker([&] {
                for (int i = 0; i < 6 && !done.load(std::memory_order_acquire); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    (void)::pthread_kill(main_tid, SIGUSR1);
                }
            });
            const auto t0 = std::chrono::steady_clock::now();
            const bool signaled = sw.wait(60);
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
            done.store(true, std::memory_order_release);
            kicker.join();
            SEPPIA_TEST_CHECK(!signaled);
            SEPPIA_TEST_CHECK(elapsed_ms >= 40 && elapsed_ms < 500);
        }
        (void)::sigaction(SIGUSR1, &prev_usr1, nullptr);
#endif
    }
}

void test_wsl_and_cma_free_policy() {
    using os::detail::apply_linux_cma_free_adjustment;
    using os::detail::is_wsl_osrelease;
    using os::detail::parse_proc_meminfo_cma_bytes;
    using os::detail::supports_vmm_ram_parking;

    SEPPIA_TEST_CHECK(is_wsl_osrelease("5.15.153.1-microsoft-standard-WSL2\n"));
    SEPPIA_TEST_CHECK(is_wsl_osrelease("6.6.36.3-MICROSOFT-standard-WSL2\r\n"));
    SEPPIA_TEST_CHECK(is_wsl_osrelease("6.6.0-custom-wsl\n"));
    SEPPIA_TEST_CHECK(is_wsl_osrelease("6.6.0-custom-WSL\n"));
    {
        const char with_nul_ms[] = "6.6.0\0microsoft-standard";
        SEPPIA_TEST_CHECK(is_wsl_osrelease(std::string_view(with_nul_ms, sizeof(with_nul_ms) - 1)));
        const char with_nul_wsl[] = "6.6.0\0WSL2";
        SEPPIA_TEST_CHECK(
            is_wsl_osrelease(std::string_view(with_nul_wsl, sizeof(with_nul_wsl) - 1)));
    }
    SEPPIA_TEST_CHECK(!is_wsl_osrelease("6.8.0-45-generic\n"));
    SEPPIA_TEST_CHECK(!is_wsl_osrelease(""));
    SEPPIA_TEST_CHECK(!is_wsl_osrelease("micro"));

    SEPPIA_TEST_CHECK(supports_vmm_ram_parking(true, false));
    SEPPIA_TEST_CHECK(!supports_vmm_ram_parking(true, true));
    SEPPIA_TEST_CHECK(!supports_vmm_ram_parking(false, false));
    SEPPIA_TEST_CHECK(!supports_vmm_ram_parking(false, true));
    SEPPIA_TEST_EQ(os::supports_vmm_ram_parking(),
                   supports_vmm_ram_parking(os::k_is_linux, os::is_wsl()));

    constexpr int k_threads = 16;
    const bool expected_wsl = os::is_wsl();
    std::barrier gate(k_threads);
    std::atomic<int> mismatch{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 256; ++i) {
                    if (os::is_wsl() != expected_wsl) {
                        mismatch.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                mismatch.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();
    SEPPIA_TEST_EQ(mismatch.load(std::memory_order_acquire), 0);

    constexpr std::size_t k_kib = std::size_t{1} << 10;
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;

    SEPPIA_TEST_EQ(parse_proc_meminfo_cma_bytes(
                       "MemTotal: 67108864 kB\nCmaTotal: 8388608 kB\nCmaFree: 0 kB\n")
                       .free_bytes,
                   std::size_t{0});
    SEPPIA_TEST_EQ(apply_linux_cma_free_adjustment(16 * k_gib, 0), 16 * k_gib);

    const std::size_t below_thresh =
        parse_proc_meminfo_cma_bytes("CmaFree: 262143 kB\n").free_bytes;
    SEPPIA_TEST_EQ(below_thresh, 256 * k_mib - k_kib);
    SEPPIA_TEST_EQ(apply_linux_cma_free_adjustment(16 * k_gib, below_thresh), 16 * k_gib);

    const std::size_t at_thresh = parse_proc_meminfo_cma_bytes("CmaFree: 262144 kB\r\n").free_bytes;
    SEPPIA_TEST_EQ(at_thresh, 256 * k_mib);
    SEPPIA_TEST_EQ(apply_linux_cma_free_adjustment(16 * k_gib, at_thresh),
                   16 * k_gib - 256 * k_mib);

    const std::size_t large_cma = parse_proc_meminfo_cma_bytes("CmaFree: 2097152 kB\n").free_bytes;
    SEPPIA_TEST_EQ(large_cma, 2 * k_gib);
    SEPPIA_TEST_EQ(apply_linux_cma_free_adjustment(1 * k_gib, large_cma), std::size_t{0});

    SEPPIA_TEST_EQ(parse_proc_meminfo_cma_bytes("MemTotal: 67108864 kB\n").free_bytes,
                   std::size_t{0});
    SEPPIA_TEST_EQ(parse_proc_meminfo_cma_bytes("CmaFree: -10 kB\n").free_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(parse_proc_meminfo_cma_bytes("CmaFreeExtra: 524288 kB\n").free_bytes,
                   std::size_t{0});

    SEPPIA_TEST_EQ(os::is_wddm_host(), os::k_is_windows || os::is_wsl());
}

void test_cma_total_clamps_bogus_cma_free() {
    using os::detail::apply_linux_cma_free_adjustment;
    using os::detail::effective_linux_cma_free_bytes;
    using os::detail::parse_proc_meminfo_cma_bytes;
    using os::detail::pin_limit_base_bytes;

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const auto bogus = parse_proc_meminfo_cma_bytes(
        "MemTotal: 67108864 kB\nCmaTotal: 0 kB\nCmaFree: 943572 kB\n");
    SEPPIA_TEST_CHECK(bogus.has_total);
    SEPPIA_TEST_EQ(bogus.total_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(effective_linux_cma_free_bytes(bogus), std::size_t{0});
    SEPPIA_TEST_EQ(apply_linux_cma_free_adjustment(32 * k_gib, bogus), 32 * k_gib);

    const auto real_cma = parse_proc_meminfo_cma_bytes(
        "MemTotal: 67108864 kB\nCmaTotal: 8388608 kB\nCmaFree: 2097152 kB\n");
    SEPPIA_TEST_CHECK(real_cma.has_total);
    SEPPIA_TEST_EQ(real_cma.total_bytes, 8 * k_gib);
    SEPPIA_TEST_EQ(effective_linux_cma_free_bytes(real_cma), 2 * k_gib);
    SEPPIA_TEST_EQ(apply_linux_cma_free_adjustment(32 * k_gib, real_cma), 30 * k_gib);
    SEPPIA_TEST_EQ(pin_limit_base_bytes(64 * k_gib, real_cma.total_bytes), 56 * k_gib);
    SEPPIA_TEST_EQ(pin_limit_base_bytes(4 * k_gib, real_cma.total_bytes), std::size_t{0});
}

void test_cgroup_cma_pin_limit_scenarios() {
    using os::detail::CgroupMemCap;
    using os::detail::finalize_host_capacity;

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    const HostMemInfo host64{64 * k_gib, 48 * k_gib, 48 * k_gib, 0};
    constexpr std::size_t k_cma16 = 16 * k_gib;

    for (bool wddm : {false, true}) {
        for (bool live : {false, true}) {
            const auto scen_a = finalize_host_capacity(host64, CgroupMemCap{}, k_cma16, 0,
                                                       std::nullopt, std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(scen_a.pin_limit_bytes,
                           default_host_pin_limit_bytes(48 * k_gib, wddm));

            const CgroupMemCap cg16{16 * k_gib, 12 * k_gib};
            const auto scen_b = finalize_host_capacity(host64, cg16, k_cma16, 0, std::nullopt,
                                                       std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(scen_b.pin_limit_bytes,
                           default_host_pin_limit_bytes(16 * k_gib, wddm));
            SEPPIA_TEST_CHECK(scen_b.pin_limit_bytes != k_max);
            SEPPIA_TEST_CHECK(scen_b.pin_limit_bytes > 0);

            const CgroupMemCap cg8{8 * k_gib, 6 * k_gib};
            const auto scen_c = finalize_host_capacity(host64, cg8, k_cma16, 0, std::nullopt,
                                                       std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(scen_c.pin_limit_bytes,
                           default_host_pin_limit_bytes(8 * k_gib, wddm));
            SEPPIA_TEST_CHECK(scen_c.pin_limit_bytes != k_max);
            SEPPIA_TEST_CHECK(scen_c.pin_limit_bytes > 0);

            const CgroupMemCap cg20{20 * k_gib, 16 * k_gib};
            const auto scen_d = finalize_host_capacity(host64, cg20, k_cma16, 0, std::nullopt,
                                                       std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(scen_d.pin_limit_bytes,
                           default_host_pin_limit_bytes(20 * k_gib, wddm));

            const CgroupMemCap cg56{56 * k_gib, 40 * k_gib};
            const auto scen_e = finalize_host_capacity(host64, cg56, k_cma16, 0, std::nullopt,
                                                       std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(scen_e.pin_limit_bytes,
                           default_host_pin_limit_bytes(48 * k_gib, wddm));

            const HostMemInfo host16{16 * k_gib, 12 * k_gib, 12 * k_gib, 0};
            const auto cma_eq = finalize_host_capacity(host16, CgroupMemCap{}, 16 * k_gib, 0,
                                                       std::nullopt, std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(cma_eq.pin_limit_bytes, std::size_t{0});

            const auto cma_gt = finalize_host_capacity(host16, cg8, 20 * k_gib, 0, std::nullopt,
                                                       std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(cma_gt.pin_limit_bytes, std::size_t{0});

            const auto unknown = finalize_host_capacity(HostMemInfo{}, CgroupMemCap{}, 0, 0,
                                                        std::nullopt, std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(unknown.pin_limit_bytes, k_max);

            const auto unknown_with_cg = finalize_host_capacity(
                HostMemInfo{}, cg16, 0, 0, std::nullopt, std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(unknown_with_cg.pin_limit_bytes, k_max);

            const auto overridden = finalize_host_capacity(
                host16, cg8, 20 * k_gib, 0, std::size_t{32} << 20, std::nullopt, live, wddm);
            SEPPIA_TEST_EQ(overridden.pin_limit_bytes, std::size_t{32} << 20);
        }

        const auto ram_cap_plan = finalize_host_capacity(
            host64, CgroupMemCap{}, k_cma16, 16 * k_gib, std::nullopt, std::nullopt, false, wddm);
        SEPPIA_TEST_EQ(ram_cap_plan.pin_limit_bytes,
                       default_host_pin_limit_bytes(16 * k_gib, wddm));

        const auto ram_cap_over_plan = finalize_host_capacity(
            host64, CgroupMemCap{}, k_cma16, 128 * k_gib, std::nullopt, std::nullopt, false, wddm);
        SEPPIA_TEST_EQ(ram_cap_over_plan.memory.total_bytes, 64 * k_gib);

        const auto ram_cap_live = finalize_host_capacity(
            host64, CgroupMemCap{}, k_cma16, 60 * k_gib, std::nullopt, std::nullopt, true, wddm);
        SEPPIA_TEST_EQ(ram_cap_live.pin_limit_bytes,
                       default_host_pin_limit_bytes(48 * k_gib, wddm));
    }
}

void test_windows_live_and_plan_commit_parity() {
    using os::detail::windows_commit_available_bytes;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const std::size_t plan_commit = windows_commit_available_bytes(12 * k_gib, 8 * k_gib, false);
    const std::size_t live_commit = windows_commit_available_bytes(12 * k_gib, 8 * k_gib, true);
    SEPPIA_TEST_EQ(plan_commit, 20 * k_gib);
    SEPPIA_TEST_EQ(live_commit, plan_commit);
    SEPPIA_TEST_EQ(windows_commit_available_bytes(std::numeric_limits<std::size_t>::max() - 10, 100,
                                                  true),
                   std::numeric_limits<std::size_t>::max());
}

void test_issue_684_buddyinfo_skips_dma_and_dma32() {
    constexpr std::size_t k_page = 4096;
    constexpr std::size_t k_huge = std::size_t{2} << 20;
    const std::string_view buddy =
        "Node 0, zone      DMA      0      0      0      0      0      0      0      0      0      4      2\n"
        "Node 0, zone    DMA32      0      0      0      0      0      0      0      0      0     10      5\n"
        "Node 0, zone   Normal      1      2      3      4      5      6      7      8      9      3      1\n";
    const std::size_t got = os::detail::parse_proc_buddyinfo_huge_bytes(buddy, k_page, k_huge);
    SEPPIA_TEST_EQ(got, std::size_t{10} << 20);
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
        test_pin_headroom_policy();
        test_pin_quota_page_alignment();
        test_cgroup_mem_parsers_and_clamp();
        test_iommu_gpu_detection();
        test_mapped_file_direct_and_cached();
#if defined(__linux__) && defined(__NR_io_uring_setup)
        test_direct_batch_without_io_uring();
#endif
        test_direct_writer_and_file_io();
        test_atomic_replace();
        test_readonly_file_and_library();
        test_async_prefaulter_lifecycle();
        test_wave_r2_durability_inode_cgroups_win_numa_env_and_signals();
        test_wsl_and_cma_free_policy();
        test_cma_total_clamps_bogus_cma_free();
        test_cgroup_cma_pin_limit_scenarios();
        test_windows_live_and_plan_commit_parity();
        test_issue_684_buddyinfo_skips_dma_and_dma32();
    });
}
