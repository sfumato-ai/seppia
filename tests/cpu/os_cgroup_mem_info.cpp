#include "core/os.h"
#include "test_support.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

void write_text(const fs::path& p, const std::string& content) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    SEPPIA_TEST_CHECK(out.good());
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    SEPPIA_TEST_CHECK(out.good());
}

void test_synthetic_cgroup_v2_parser() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    test::TempDir tmp("os_cgroup_v2");
    const fs::path& root = tmp.path();

    auto run_case = [&](const char* name, const std::string& proc_text, auto&& setup) {
        const fs::path cg_root = root / name;
        const fs::path proc_cg = root / (std::string("proc_") + name);
        write_text(proc_cg, proc_text);
        setup(cg_root);
        return os::detail::read_cgroup_mem(proc_cg, cg_root);
    };

    {
        const auto cap = run_case("ancestor", "0::/parent/leaf\n", [&](const fs::path& cg) {
            write_text(cg / "memory.max", std::to_string(16 * k_gib) + "\n");
            write_text(cg / "memory.current", std::to_string(1 * k_gib) + "\n");
            write_text(cg / "parent" / "memory.max", std::to_string(8 * k_gib) + "\n");
            write_text(cg / "parent" / "memory.current", std::to_string(2 * k_gib) + "\n");
            write_text(cg / "parent" / "memory.stat",
                       "anon 1073741824\ninactive_file " + std::to_string(k_gib) + "\n");
            write_text(cg / "parent" / "leaf" / "memory.max", std::to_string(12 * k_gib) + "\n");
            write_text(cg / "parent" / "leaf" / "memory.current", std::to_string(2 * k_gib) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 7 * k_gib);
    }

    {
        const auto cap = run_case("inactive_clamp", "0::/slice\n", [&](const fs::path& cg) {
            write_text(cg / "slice" / "memory.max", std::to_string(4 * k_gib) + "\n");
            write_text(cg / "slice" / "memory.current", std::to_string(1 * k_gib) + "\n");
            write_text(cg / "slice" / "memory.stat",
                       "inactive_file " + std::to_string(5 * k_gib) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 4 * k_gib);
    }

    {
        const auto cap = run_case("over_max_no_reclaim", "0::/over\n", [&](const fs::path& cg) {
            write_text(cg / "over" / "memory.max", std::to_string(4 * k_gib) + "\n");
            write_text(cg / "over" / "memory.current", std::to_string(5 * k_gib) + "\n");
            write_text(cg / "over" / "memory.stat",
                       "inactive_file " + std::to_string(k_gib / 2) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, std::size_t{0});
    }

    {
        const auto cap = run_case("over_max_with_reclaim", "0::/over2\n", [&](const fs::path& cg) {
            write_text(cg / "over2" / "memory.max", std::to_string(4 * k_gib) + "\n");
            write_text(cg / "over2" / "memory.current", std::to_string(5 * k_gib) + "\n");
            write_text(cg / "over2" / "memory.stat",
                       "inactive_file " + std::to_string(2 * k_gib) + "\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 1 * k_gib);
    }

    {
        const auto cap = run_case("stat_exact_key", "0::/exact\r\n", [&](const fs::path& cg) {
            write_text(cg / "exact" / "memory.max", std::to_string(8 * k_gib) + "\r\n");
            write_text(cg / "exact" / "memory.current", std::to_string(3 * k_gib) + "\r\n");
            write_text(cg / "exact" / "memory.stat",
                       "malformed_no_val\n"
                       "bad_field not_a_number\n"
                       "total_inactive_file " + std::to_string(4 * k_gib) + "\n"
                       "inactive_file_extra " + std::to_string(4 * k_gib) + "\n"
                       "inactive_file " + std::to_string(1 * k_gib) + "\r\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }

    {
        const auto cap = run_case("stat_bad_values", "0::/badstat\n", [&](const fs::path& cg) {
            write_text(cg / "badstat" / "memory.max", std::to_string(8 * k_gib) + "\n");
            write_text(cg / "badstat" / "memory.current", std::to_string(3 * k_gib) + "\n");
            write_text(cg / "badstat" / "memory.stat", "inactive_file -1024\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 5 * k_gib);
    }

    {
        const auto cap = run_case("root_crlf", "0::/\r\n", [&](const fs::path& cg) {
            write_text(cg / "memory.max", std::to_string(6 * k_gib) + "\r\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, 6 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }

#ifndef _WIN32
    {
        const auto cap = run_case("colons_in_path", "0::/user.slice/session:1\r\n",
                                  [&](const fs::path& cg) {
                                      write_text(cg / "user.slice" / "session:1" / "memory.max",
                                                 std::to_string(5 * k_gib) + "\n");
                                  });
        SEPPIA_TEST_EQ(cap.limit_bytes, 5 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 5 * k_gib);
    }
#endif

    {
        const auto cap = run_case("unlimited", "0::/free\n", [&](const fs::path& cg) {
            write_text(cg / "memory.max", "max\n");
            write_text(cg / "free" / "memory.max", "max\n");
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }

    {
        const auto cap = run_case("corrupt", "1:name=systemd:/foo\n", [&](const fs::path&) {});
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }

    for (const char* bad_val : {"", "-123\n", "4096 junk\n", "4096\njunk\n",
                                "99999999999999999999999999999\n"}) {
        const auto cap = run_case("malformed_values", "0::/bad\n", [&](const fs::path& cg) {
            write_text(cg / "bad" / "memory.max", bad_val);
        });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }

    {
        const auto cap = run_case("traversal", "0::/parent/../escape\n", [&](const fs::path& cg) {
            write_text(cg / "memory.max", std::to_string(4 * k_gib) + "\n");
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
}

void test_synthetic_cgroup_v1_parser() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    test::TempDir tmp("os_cgroup_v1");
    const fs::path& root = tmp.path();

    auto run_case = [&](const char* name, const std::string& proc_text, std::size_t host_total,
                        auto&& setup) {
        const fs::path cg_root = root / name;
        const fs::path proc_cg = root / (std::string("proc_") + name);
        write_text(proc_cg, proc_text);
        setup(cg_root);
        return os::detail::read_cgroup_v1_mem(proc_cg, cg_root, host_total);
    };

    {
        const auto cap = run_case("v1_limit", "4:cpu,memory:/kubepods/pod1\n", 64 * k_gib,
                                  [&](const fs::path& cg) {
                                      write_text(cg / "memory" / "kubepods" / "memory.limit_in_bytes",
                                                 std::to_string(16 * k_gib) + "\n");
                                      write_text(cg / "memory" / "kubepods" / "pod1" /
                                                     "memory.limit_in_bytes",
                                                 std::to_string(8 * k_gib) + "\n");
                                      write_text(cg / "memory" / "kubepods" / "pod1" /
                                                     "memory.usage_in_bytes",
                                                 std::to_string(3 * k_gib) + "\n");
                                      write_text(cg / "memory" / "kubepods" / "pod1" / "memory.stat",
                                                 "inactive_file " + std::to_string(k_gib / 2) +
                                                     "\ntotal_inactive_file " +
                                                     std::to_string(1 * k_gib) + "\n");
                                  });
        SEPPIA_TEST_EQ(cap.limit_bytes, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available_bytes, 6 * k_gib);
    }

    {
        const auto cap = run_case("v1_unlimited", "4:memory:/free\n", 64 * k_gib,
                                  [&](const fs::path& cg) {
                                      write_text(cg / "memory" / "free" / "memory.limit_in_bytes",
                                                 std::to_string(std::size_t{9223372036854771712ULL}) +
                                                     "\n");
                                  });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }

    {
        const auto cap = run_case("v1_traversal", "4:memory:/a/../escape\n", 64 * k_gib,
                                  [&](const fs::path& cg) {
                                      write_text(cg / "memory" / "memory.limit_in_bytes",
                                                 std::to_string(4 * k_gib) + "\n");
                                  });
        SEPPIA_TEST_EQ(cap.limit_bytes, k_max);
        SEPPIA_TEST_EQ(cap.available_bytes, k_max);
    }
}

void test_clamp_cgroup_mem() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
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

    const os::HostMemInfo zero_host =
        os::detail::clamp_cgroup_mem(os::HostMemInfo{}, os::detail::CgroupMemCap{8 * k_gib, 6 * k_gib});
    SEPPIA_TEST_EQ(zero_host.total_bytes, 8 * k_gib);
    SEPPIA_TEST_EQ(zero_host.available_bytes, std::size_t{0});
}

void test_live_cgroup_mem_info() {
    test::ScopedEnv clear_override("SEPPIA_HOST_RAM_MB", nullptr);
    const os::HostMemInfo info = os::host_mem_info();
    SEPPIA_TEST_CHECK(info.total_bytes > 0);
    SEPPIA_TEST_CHECK(info.available_bytes > 0 && info.available_bytes <= info.total_bytes);
    SEPPIA_TEST_CHECK(info.commit_available_bytes > 0);
    SEPPIA_TEST_CHECK(info.effective_available_bytes() > 0 &&
                      info.effective_available_bytes() <= info.total_bytes);
#ifdef __linux__
    SEPPIA_TEST_CHECK(info.commit_available_bytes <= info.total_bytes);
#endif

    const std::string expect_str = os::env_var("SEPPIA_EXPECT_MAX_RAM_BYTES");
    if (!expect_str.empty()) {
        const std::size_t expect_max =
            static_cast<std::size_t>(std::strtoull(expect_str.c_str(), nullptr, 10));
        SEPPIA_TEST_CHECK(expect_max > 0);
        SEPPIA_TEST_CHECK(info.total_bytes <= expect_max);
        SEPPIA_TEST_CHECK(info.available_bytes <= expect_max);
        SEPPIA_TEST_CHECK(info.commit_available_bytes <= expect_max);
        SEPPIA_TEST_CHECK(os::host_pin_limit_bytes() <= expect_max);
    }
}

}  // namespace

int main() {
    return seppia::test::run("os_cgroup_mem_info", [] {
        test_synthetic_cgroup_v2_parser();
        test_synthetic_cgroup_v1_parser();
        test_clamp_cgroup_mem();
        test_live_cgroup_mem_info();
    });
}
