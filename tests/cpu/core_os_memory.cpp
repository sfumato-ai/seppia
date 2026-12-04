#include "core/host/os.h"
#include "core/host/perf.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace seppia;

class PageableFallbackGuard {
  public:
    enum class Backing : uint8_t { none = 0, hugepage_pageable, aligned_pageable };

    PageableFallbackGuard() noexcept = default;

    PageableFallbackGuard(std::size_t bytes, bool simulate_pin_oom) {
        if (bytes == 0) throw std::invalid_argument("bytes must be nonzero");
        constexpr std::size_t k_hugepage = std::size_t{2} << 20;
        const bool try_lock = !simulate_pin_oom && os::within_pin_limit(bytes);
        if (!try_lock && bytes >= k_hugepage) {
            const std::size_t aligned = ((bytes + k_hugepage - 1) / k_hugepage) * k_hugepage;
            data_ = static_cast<std::byte*>(os::alloc_hugepage(aligned));
            bytes_ = bytes;
            mapped_bytes_ = aligned;
            backing_ = Backing::hugepage_pageable;
            perf::state().note("pinned_host_pageable", "simulated pin quota fallback (hugepage)");
            return;
        }
        data_ = static_cast<std::byte*>(os::alloc_aligned(bytes, 64));
        bytes_ = bytes;
        mapped_bytes_ = bytes;
        backing_ = Backing::aligned_pageable;
        perf::state().note("pinned_host_pageable", "simulated pin quota fallback (aligned)");
    }

    ~PageableFallbackGuard() noexcept { reset(); }

    PageableFallbackGuard(const PageableFallbackGuard&) = delete;
    PageableFallbackGuard& operator=(const PageableFallbackGuard&) = delete;

    PageableFallbackGuard(PageableFallbackGuard&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0)),
          mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
          backing_(std::exchange(other.backing_, Backing::none)) {}

    PageableFallbackGuard& operator=(PageableFallbackGuard&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0);
            mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
            backing_ = std::exchange(other.backing_, Backing::none);
        }
        return *this;
    }

    std::byte* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }
    Backing backing() const noexcept { return backing_; }

    void reset() noexcept {
        if (data_ != nullptr) {
            if (backing_ == Backing::hugepage_pageable) {
                os::free_hugepage(data_, mapped_bytes_);
            } else if (backing_ == Backing::aligned_pageable) {
                os::free_aligned(data_);
            }
            data_ = nullptr;
        }
        bytes_ = 0;
        mapped_bytes_ = 0;
        backing_ = Backing::none;
    }

  private:
    std::byte* data_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    Backing backing_ = Backing::none;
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

void test_hugepage_alloc() {
    constexpr std::size_t k_2m = std::size_t{2} << 20;
    void* p = os::alloc_hugepage(k_2m);
    SEPPIA_TEST_CHECK(p != nullptr);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(p) % k_2m, std::uintptr_t{0});
    auto* bytes = static_cast<unsigned char*>(p);
    bytes[0] = 0xAB;
    bytes[k_2m - 1] = 0xCD;
    SEPPIA_TEST_EQ(bytes[0], static_cast<unsigned char>(0xAB));
    SEPPIA_TEST_EQ(bytes[k_2m - 1], static_cast<unsigned char>(0xCD));
    os::free_hugepage(p, k_2m);
    os::free_hugepage(nullptr, k_2m);
    SEPPIA_TEST_THROWS(os::alloc_hugepage(0), std::invalid_argument);
}

void test_pin_limit_policy() {
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        SEPPIA_TEST_CHECK(os::within_pin_limit(std::size_t{32} << 30));
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        SEPPIA_TEST_CHECK(!os::within_pin_limit(1));
        SEPPIA_TEST_CHECK(!os::within_pin_limit(std::size_t{4} << 20));
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "16");
        SEPPIA_TEST_CHECK(os::within_pin_limit(std::size_t{16} << 20));
        SEPPIA_TEST_CHECK(!os::within_pin_limit((std::size_t{16} << 20) + 1));
    }
    {
        test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "not-a-number");
        SEPPIA_TEST_CHECK(os::within_pin_limit(std::size_t{64} << 20));
    }
}

void test_pageable_fallback_lifecycle() {
    perf::state().reset();
    test::ScopedEnv env("SEPPIA_HOST_PIN_LIMIT_MB", "0");

    PageableFallbackGuard small(8192, true);
    SEPPIA_TEST_CHECK(small.data() != nullptr);
    SEPPIA_TEST_CHECK(small.backing() == PageableFallbackGuard::Backing::aligned_pageable);
    std::memset(small.data(), 0x3C, small.bytes());

    PageableFallbackGuard moved_small(std::move(small));
    SEPPIA_TEST_CHECK(small.data() == nullptr);
    SEPPIA_TEST_EQ(static_cast<unsigned char>(moved_small.data()[8191]), static_cast<unsigned char>(0x3C));

    PageableFallbackGuard large(std::size_t{3} << 20, true);
    SEPPIA_TEST_CHECK(large.data() != nullptr);
    SEPPIA_TEST_CHECK(large.backing() == PageableFallbackGuard::Backing::hugepage_pageable);
    large.data()[0] = std::byte{0x11};
    large.data()[large.bytes() - 1] = std::byte{0x22};

    moved_small = std::move(large);
    SEPPIA_TEST_CHECK(large.data() == nullptr);
    SEPPIA_TEST_EQ(static_cast<unsigned char>(moved_small.data()[0]), static_cast<unsigned char>(0x11));
    moved_small.reset();
    moved_small.reset();
    SEPPIA_TEST_CHECK(moved_small.data() == nullptr);

    std::lock_guard lock(perf::state().notes_mu);
    const auto it = perf::state().notes.find("pinned_host_pageable");
    SEPPIA_TEST_CHECK(it != perf::state().notes.end());
    SEPPIA_TEST_CHECK(it->second.first >= 2);
}

void test_mapped_file_and_home() {
    test::TempDir tmp("os_mmap");
    const auto p = tmp.child("sample.bin");
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out << "seppia-windows-port";
    }
    os::MappedFile mf(p);
    SEPPIA_TEST_EQ(mf.size(), std::size_t{19});
    SEPPIA_TEST_CHECK(std::memcmp(mf.data(), "seppia-windows-port", 19) == 0);
    mf.advise_sequential();
    mf.advise_dontneed();

    os::MappedFile moved(std::move(mf));
    SEPPIA_TEST_CHECK(mf.data() == nullptr);
    SEPPIA_TEST_EQ(moved.size(), std::size_t{19});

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

void test_page_size_and_ram_budget() {
    const std::size_t pg = os::page_size_bytes();
    SEPPIA_TEST_CHECK(pg >= 4096 && (pg & (pg - 1)) == 0);

    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", nullptr);
    const std::size_t real_total = os::ram_total_bytes();
    const std::size_t real_avail = os::ram_available_bytes();
    SEPPIA_TEST_CHECK(real_total > 0 && real_avail > 0 && real_avail <= real_total);

    os::set_env("SEPPIA_HOST_RAM_MB", "10");
    SEPPIA_TEST_EQ(os::ram_total_bytes(), std::size_t{10} << 20);
    const std::size_t capped_avail = os::ram_available_bytes();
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

}  // namespace

int main() {
    return seppia::test::run("core_os_memory", [] {
        test_aligned_alloc();
        test_hugepage_alloc();
        test_page_size_and_ram_budget();
        test_pin_limit_policy();
        test_pageable_fallback_lifecycle();
        test_mapped_file_and_home();
        test_readonly_file_and_library();
    });
}
