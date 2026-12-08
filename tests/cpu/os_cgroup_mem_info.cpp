#include "core/host/os.h"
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

    {
        const fs::path cg_root = root / "case_ancestor";
        const fs::path proc_cg = root / "proc_ancestor";
        write_text(proc_cg, "0::/parent/leaf\n");
        write_text(cg_root / "memory.max", std::to_string(16 * k_gib) + "\n");
        write_text(cg_root / "memory.current", std::to_string(1 * k_gib) + "\n");
        write_text(cg_root / "parent" / "memory.max", std::to_string(8 * k_gib) + "\n");
        write_text(cg_root / "parent" / "memory.current", std::to_string(2 * k_gib) + "\n");
        write_text(cg_root / "parent" / "memory.stat",
                   "anon 1073741824\ninactive_file " + std::to_string(k_gib) + "\n");
        write_text(cg_root / "parent" / "leaf" / "memory.max", std::to_string(12 * k_gib) + "\n");
        write_text(cg_root / "parent" / "leaf" / "memory.current",
                   std::to_string(2 * k_gib) + "\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, 8 * k_gib);
        SEPPIA_TEST_EQ(cap.available, 7 * k_gib);
    }

    {
        const fs::path cg_root = root / "case_inactive_clamp";
        const fs::path proc_cg = root / "proc_inactive_clamp";
        write_text(proc_cg, "0::/slice\n");
        write_text(cg_root / "slice" / "memory.max", std::to_string(4 * k_gib) + "\n");
        write_text(cg_root / "slice" / "memory.current", std::to_string(1 * k_gib) + "\n");
        write_text(cg_root / "slice" / "memory.stat",
                   "inactive_file " + std::to_string(5 * k_gib) + "\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available, 4 * k_gib);
    }

    {
        const fs::path cg_root = root / "case_over_max";
        const fs::path proc_cg = root / "proc_over_max";
        write_text(proc_cg, "0::/over\n");
        write_text(cg_root / "over" / "memory.max", std::to_string(4 * k_gib) + "\n");
        write_text(cg_root / "over" / "memory.current", std::to_string(5 * k_gib) + "\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, 4 * k_gib);
        SEPPIA_TEST_EQ(cap.available, std::size_t{0});
    }

    {
        const fs::path cg_root = root / "case_unlimited";
        const fs::path proc_cg = root / "proc_unlimited";
        write_text(proc_cg, "0::/free\n");
        write_text(cg_root / "memory.max", "max\n");
        write_text(cg_root / "free" / "memory.max", "max\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, k_max);
        SEPPIA_TEST_EQ(cap.available, k_max);
    }

    {
        const fs::path cg_root = root / "case_missing_current";
        const fs::path proc_cg = root / "proc_missing_current";
        write_text(proc_cg, "0::/onlymax\n");
        write_text(cg_root / "onlymax" / "memory.max", std::to_string(6 * k_gib) + "\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, 6 * k_gib);
        SEPPIA_TEST_EQ(cap.available, 6 * k_gib);
    }

    {
        const fs::path cg_root = root / "case_corrupt";
        const fs::path proc_cg = root / "proc_corrupt";
        write_text(proc_cg, "1:name=systemd:/foo\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, k_max);
        SEPPIA_TEST_EQ(cap.available, k_max);
    }

    {
        const fs::path cg_root = root / "case_malformed_values";
        const fs::path proc_cg = root / "proc_malformed_values";
        write_text(proc_cg, "0::/bad\n");
        write_text(cg_root / "bad" / "memory.max", "-123\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, k_max);
        SEPPIA_TEST_EQ(cap.available, k_max);
    }

    {
        const fs::path cg_root = root / "case_traversal";
        const fs::path proc_cg = root / "proc_traversal";
        write_text(proc_cg, "0::/parent/../escape\n");
        write_text(cg_root / "memory.max", std::to_string(4 * k_gib) + "\n");
        const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
        SEPPIA_TEST_EQ(cap.limit, k_max);
        SEPPIA_TEST_EQ(cap.available, k_max);
    }

    {
        const os::detail::CgroupMemCap cap =
            os::detail::read_cgroup_v2_mem_at(root / "nonexistent_proc", root / "nonexistent_cg");
        SEPPIA_TEST_EQ(cap.limit, k_max);
        SEPPIA_TEST_EQ(cap.available, k_max);
    }
}

void test_clamp_host_mem_with_cgroup() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const os::HostMemInfo host{64 * k_gib, 48 * k_gib, 48 * k_gib, 2 * k_gib};

    const os::HostMemInfo clamped =
        os::detail::clamp_host_mem_with_cgroup(host, os::detail::CgroupMemCap{8 * k_gib, 5 * k_gib});
    SEPPIA_TEST_EQ(clamped.total_bytes, 8 * k_gib);
    SEPPIA_TEST_EQ(clamped.available_bytes, 5 * k_gib);
    SEPPIA_TEST_EQ(clamped.commit_available_bytes, 5 * k_gib);
    SEPPIA_TEST_EQ(clamped.reclaimable_ws_bytes, 2 * k_gib);

    const os::HostMemInfo tight_ws =
        os::detail::clamp_host_mem_with_cgroup(host, os::detail::CgroupMemCap{8 * k_gib, 1 * k_gib});
    SEPPIA_TEST_EQ(tight_ws.available_bytes, 1 * k_gib);
    SEPPIA_TEST_EQ(tight_ws.reclaimable_ws_bytes, 1 * k_gib);

    const os::HostMemInfo looser = os::detail::clamp_host_mem_with_cgroup(
        host, os::detail::CgroupMemCap{128 * k_gib, 100 * k_gib});
    SEPPIA_TEST_EQ(looser.total_bytes, 64 * k_gib);
    SEPPIA_TEST_EQ(looser.available_bytes, 48 * k_gib);
    SEPPIA_TEST_EQ(looser.commit_available_bytes, 48 * k_gib);

    const os::HostMemInfo unlimited =
        os::detail::clamp_host_mem_with_cgroup(host, os::detail::CgroupMemCap{});
    SEPPIA_TEST_EQ(unlimited.total_bytes, host.total_bytes);
    SEPPIA_TEST_EQ(unlimited.available_bytes, host.available_bytes);
    SEPPIA_TEST_EQ(unlimited.commit_available_bytes, host.commit_available_bytes);

    const os::HostMemInfo zero_host = os::detail::clamp_host_mem_with_cgroup(
        os::HostMemInfo{}, os::detail::CgroupMemCap{8 * k_gib, 6 * k_gib});
    SEPPIA_TEST_EQ(zero_host.total_bytes, 8 * k_gib);
    SEPPIA_TEST_EQ(zero_host.available_bytes, std::size_t{0});
}

void test_live_cgroup_mem_info() {
    test::ScopedEnv clear_override("SEPPIA_HOST_RAM_MB", nullptr);
    const os::HostMemInfo info = os::host_mem_info();
    SEPPIA_TEST_CHECK(info.total_bytes > 0);
    SEPPIA_TEST_CHECK(info.available_bytes > 0 && info.available_bytes <= info.total_bytes);
    SEPPIA_TEST_CHECK(info.commit_available_bytes > 0 &&
                      info.commit_available_bytes <= info.total_bytes);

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
        test_clamp_host_mem_with_cgroup();
        test_live_cgroup_mem_info();
    });
}
