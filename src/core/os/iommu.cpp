#include "core/os.h"

#include "core/parse.h"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace seppia::os {

namespace {

namespace fs = std::filesystem;

std::optional<uint32_t> read_sysfs_hex_u32(const fs::path& path) noexcept {
    try {
        std::ifstream in(path);
        std::string line;
        if (!std::getline(in, line)) return std::nullopt;
        std::string_view sv = parse::trim_ascii(line);
        if (sv.size() < 3 || sv[0] != '0' || (sv[1] != 'x' && sv[1] != 'X')) return std::nullopt;
        sv.remove_prefix(2);
        uint32_t val = 0;
        const char* end = sv.data() + sv.size();
        const auto [ptr, ec] = std::from_chars(sv.data(), end, val, 16);
        if (ec != std::errc{} || ptr != end) return std::nullopt;
        return val;
    } catch (...) {
        return std::nullopt;
    }
}

}  // namespace

namespace detail {

bool is_translating_iommu_type(std::string_view type) noexcept {
    const std::string_view trimmed = parse::trim_ascii(type);
    return trimmed == "DMA" || trimmed == "DMA-FQ";
}

bool sysfs_gpu_has_translating_iommu(const fs::path& sysfs_pci_root) noexcept {
    constexpr uint32_t k_nvidia_vendor_id = 0x10deu;
    constexpr uint32_t k_pci_display_base_class = 0x03u;
    try {
        std::error_code ec;
        if (!fs::is_directory(sysfs_pci_root, ec) || ec) return false;
        for (fs::directory_iterator it(sysfs_pci_root,
                                       fs::directory_options::skip_permission_denied, ec),
             end;
             !ec && it != end; it.increment(ec)) {
            const fs::path& dev_dir = it->path();
            const auto vendor = read_sysfs_hex_u32(dev_dir / "vendor");
            if (!vendor.has_value() || *vendor != k_nvidia_vendor_id) continue;
            const auto pci_class = read_sysfs_hex_u32(dev_dir / "class");
            if (!pci_class.has_value() || ((*pci_class >> 16) != k_pci_display_base_class)) {
                continue;
            }
            std::ifstream type_in(dev_dir / "iommu_group" / "type");
            std::string iommu_type;
            if (std::getline(type_in, iommu_type) && is_translating_iommu_type(iommu_type)) {
                return true;
            }
        }
    } catch (...) {
    }
    return false;
}

}  // namespace detail

bool has_translating_gpu_iommu() noexcept {
#if defined(__linux__)
    static const bool has_translating =
        detail::sysfs_gpu_has_translating_iommu("/sys/bus/pci/devices");
    return has_translating;
#else
    return false;
#endif
}

}  // namespace seppia::os
