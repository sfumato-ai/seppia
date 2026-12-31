#include "weights/io/pack_v3.h"

#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::weights::pack {
namespace {

constexpr std::size_t k_file_header_bytes = 64;
constexpr std::size_t k_section_entry_bytes = 128;
constexpr std::size_t k_part_entry_bytes = 40;
constexpr std::size_t k_section_name_bytes = 64;
constexpr std::size_t k_verify_chunk_bytes = std::size_t{4} << 20;

struct ParsedHeader {
    Magic magic = Magic::seppia_mf;
    uint32_t version = 0;
    uint32_t n_sections = 0;
    uint64_t file_bytes = 0;
    uint8_t part = 0;
    uint8_t extra_parts = 0;
    Sha256Digest pack_id{};
};

struct ParsedPartEntry {
    uint64_t bytes = 0;
    Sha256Digest pack_id{};
};

[[noreturn]] void fail_pack(const std::filesystem::path& p, const std::string& msg) {
    throw std::runtime_error(os::path_utf8(p.filename()) + ": " + msg);
}

ParsedHeader parse_header(const std::byte* base, const std::filesystem::path& path) {
    ParsedHeader h{};
    if (std::memcmp(base, "SEPPIAMF", 8) == 0) {
        h.magic = Magic::seppia_mf;
    } else if (std::memcmp(base, "BASALTMF", 8) == 0) {
        h.magic = Magic::basalt_mf;
    } else {
        fail_pack(path, "invalid pack magic");
    }

    h.version = math::load_le<uint32_t>(base + 8);
    h.n_sections = math::load_le<uint32_t>(base + 12);
    h.file_bytes = math::load_le<uint64_t>(base + 16);
    h.part = static_cast<uint8_t>(base[24]);
    h.extra_parts = static_cast<uint8_t>(base[25]);
    if (!math::is_all_zero({base + 26, 6})) {
        fail_pack(path, "non-zero reserved bytes in file header");
    }
    std::memcpy(h.pack_id.data(), base + 32, 32);

    const bool version_ok =
        (h.version == k_version_v3) || (h.version == k_version_v2 && h.extra_parts == 0);
    if (!version_ok) {
        fail_pack(path, "unsupported pack version " + std::to_string(h.version) +
                            " with extra_parts=" + std::to_string(h.extra_parts));
    }
    if (static_cast<uint32_t>(h.extra_parts) + 1u > k_max_parts) {
        fail_pack(path, "part count exceeds maximum (" + std::to_string(k_max_parts) + ")");
    }
    return h;
}

Section parse_section_entry(const std::byte* raw, const std::filesystem::path& path,
                            uint32_t total_parts) {
    const auto* name_bytes = reinterpret_cast<const uint8_t*>(raw);
    std::size_t name_len = 0;
    while (name_len < k_section_name_bytes && name_bytes[name_len] != 0) ++name_len;
    for (std::size_t i = name_len; i < k_section_name_bytes; ++i) {
        if (name_bytes[i] != 0) {
            fail_pack(path, "non-NUL trailing padding in section name");
        }
    }
    if (name_len == 0) fail_pack(path, "empty section name");

    std::string name(reinterpret_cast<const char*>(raw), name_len);
    if (name.front() == '/' || name.back() == '/' || name.find("..") != std::string::npos ||
        name.find('\\') != std::string::npos) {
        fail_pack(path, "invalid section name '" + name + "'");
    }
    for (const char ch : name) {
        const auto uch = static_cast<unsigned char>(ch);
        if (uch < 0x20u || uch == 0x7Fu) {
            fail_pack(path, "non-printable character in section name");
        }
    }

    if (!math::is_all_zero({raw + 113, 15})) {
        fail_pack(path, "non-zero reserved bytes in section entry '" + name + "'");
    }

    Section sec{};
    sec.name = std::move(name);
    sec.offset = math::load_le<uint64_t>(raw + 64);
    sec.bytes = math::load_le<uint64_t>(raw + 72);
    std::memcpy(sec.sha256.data(), raw + 80, 32);
    sec.part = static_cast<uint8_t>(raw[112]);

    if (sec.part >= total_parts) {
        fail_pack(path, "section '" + sec.name + "' references out-of-range part " +
                            std::to_string(sec.part));
    }
    if (sec.offset < k_header_bytes || (sec.offset % k_section_align_bytes) != 0) {
        fail_pack(path, "section '" + sec.name + "' has unaligned or invalid offset " +
                            std::to_string(sec.offset));
    }
    return sec;
}

ParsedPartEntry parse_part_entry(const std::byte* raw) noexcept {
    ParsedPartEntry pe{};
    pe.bytes = math::load_le<uint64_t>(raw);
    std::memcpy(pe.pack_id.data(), raw + 8, 32);
    return pe;
}

Sha256Digest compute_canonical_pack_id(const std::vector<Section>& sections) noexcept {
    Sha256 h;
    for (const Section& sec : sections) {
        h.update(sec.name.data(), sec.name.size());
        const uint8_t nul = 0;
        h.update(&nul, 1);
        h.update(&sec.part, 1);
        std::byte le[16];
        math::store_le<uint64_t>(le, sec.offset);
        math::store_le<uint64_t>(le + 8, sec.bytes);
        h.update(le, sizeof(le));
        h.update(sec.sha256.data(), sec.sha256.size());
    }
    return h.finalize();
}

std::filesystem::path sibling_part_path(const std::filesystem::path& part1_path,
                                        uint32_t part_1based) {
    const std::string stem = os::path_utf8(part1_path.stem());
    if (stem.size() < 4 || stem.compare(stem.size() - 3, 3, "-01") != 0) {
        fail_pack(part1_path, "multi-part pack part 1 stem must end with '-01'");
    }
    char suffix[8]{};
    std::snprintf(suffix, sizeof(suffix), "-%02u", part_1based);
    const std::string ext = os::path_utf8(part1_path.extension());
    return part1_path.parent_path() /
           os::path_from_utf8(stem.substr(0, stem.size() - 3) + suffix + ext);
}

}  // namespace

bool is_pack_file(const std::filesystem::path& path) noexcept {
    try {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || sz < 8) return false;
        os::UniqueFd fh(os::open_readonly(path));
        std::array<std::byte, 8> magic{};
        os::pread_all(fh.get(), 0, magic.size(), magic.data());
        return std::memcmp(magic.data(), "SEPPIAMF", 8) == 0 ||
               std::memcmp(magic.data(), "BASALTMF", 8) == 0;
    } catch (...) {
        return false;
    }
}

File::File(const std::filesystem::path& part1_path) {
    auto p1 = std::make_unique<os::MappedFile>(part1_path);
    if (p1->size() < k_header_bytes) {
        fail_pack(part1_path, "truncated (shorter than 64 KiB header)");
    }

    const ParsedHeader h = parse_header(p1->data(), part1_path);
    if (h.part != 0) {
        fail_pack(part1_path, "not part 1 (got part " +
                                  std::to_string(static_cast<unsigned>(h.part) + 1u) +
                                  "); pass part 1 instead");
    }
    if (p1->size() < h.file_bytes) {
        fail_pack(part1_path, "truncated (expected " + std::to_string(h.file_bytes) +
                                  " bytes, got " + std::to_string(p1->size()) + ")");
    }
    if (p1->size() > h.file_bytes) {
        fail_pack(part1_path, "trailing bytes / size mismatch (expected " +
                                  std::to_string(h.file_bytes) + " bytes, got " +
                                  std::to_string(p1->size()) + ")");
    }
    if (h.n_sections == 0 || h.n_sections > k_max_sections) {
        fail_pack(part1_path, "invalid section count " + std::to_string(h.n_sections));
    }

    const uint64_t sections_bytes = static_cast<uint64_t>(h.n_sections) * k_section_entry_bytes;
    const uint64_t parts_table_bytes = static_cast<uint64_t>(h.extra_parts) * k_part_entry_bytes;
    if (k_file_header_bytes + sections_bytes + parts_table_bytes > k_header_bytes) {
        fail_pack(part1_path, "section and part tables exceed 64 KiB header");
    }

    const uint32_t total_parts = static_cast<uint32_t>(h.extra_parts) + 1u;
    if (total_parts > 32u) {
        const os::HeadroomCheck chk = os::check_fd_vma_headroom(total_parts, os::fd_limit_info());
        if (chk.status == os::HeadroomStatus::insufficient) {
            throw std::runtime_error(chk.message);
        }
        if (chk.status == os::HeadroomStatus::low_warning) {
            log::warn(chk.message);
            perf::state().note_engine("loader_fd_headroom_low", chk.message.c_str());
        }
    }

    sections_.reserve(h.n_sections);
    section_index_.reserve(h.n_sections);
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        const std::byte* raw = p1->data() + k_file_header_bytes +
                               static_cast<std::size_t>(i) * k_section_entry_bytes;
        Section sec = parse_section_entry(raw, part1_path, total_parts);
        if (!section_index_.emplace(sec.name, sections_.size()).second) {
            fail_pack(part1_path, "duplicate section name '" + sec.name + "'");
        }
        sections_.push_back(std::move(sec));
    }

    const Sha256Digest canonical_id = compute_canonical_pack_id(sections_);
    const bool zero_pack_id = math::is_all_zero(std::as_bytes(std::span(h.pack_id)));
    if (h.extra_parts == 0) {
        if (!zero_pack_id && h.pack_id != canonical_id) {
            fail_pack(part1_path, "invalid single-file pack_id");
        }
    } else {
        if (zero_pack_id || h.pack_id != canonical_id) {
            fail_pack(part1_path, "multi-part pack_id mismatch");
        }
    }

    std::vector<uint64_t> part_bytes(total_parts, 0);
    part_bytes[0] = h.file_bytes;

    std::vector<ParsedPartEntry> part_entries;
    part_entries.reserve(h.extra_parts);
    const std::size_t part_table_off =
        k_file_header_bytes + static_cast<std::size_t>(h.n_sections) * k_section_entry_bytes;
    for (uint32_t j = 0; j < h.extra_parts; ++j) {
        const ParsedPartEntry pe = parse_part_entry(p1->data() + part_table_off + j * k_part_entry_bytes);
        if (pe.pack_id != h.pack_id) {
            fail_pack(part1_path, "part entry " + std::to_string(j + 2u) + " pack_id mismatch");
        }
        part_bytes[j + 1u] = pe.bytes;
        part_entries.push_back(pe);
    }

    parts_.reserve(total_parts);
    parts_.push_back(std::move(p1));

    for (uint32_t i = 1; i < total_parts; ++i) {
        const std::filesystem::path part_path = sibling_part_path(part1_path, i + 1u);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(part_path, ec)) {
            fail_pack(part_path, "missing part " + std::to_string(i + 1u) + " of " +
                                     std::to_string(total_parts));
        }

        auto pi = std::make_unique<os::MappedFile>(part_path);
        if (pi->size() < k_header_bytes) {
            fail_pack(part_path, "truncated (shorter than 64 KiB header)");
        }

        const ParsedHeader x = parse_header(pi->data(), part_path);
        const ParsedPartEntry& pe = part_entries[i - 1u];
        if (x.magic != h.magic || x.version != k_version_v3 || x.part != i ||
            x.extra_parts != h.extra_parts || x.pack_id != h.pack_id) {
            fail_pack(part_path, "not this pack");
        }
        if (x.file_bytes != pe.bytes) {
            fail_pack(part_path, "not this pack (part byte size mismatch)");
        }
        if (pi->size() < pe.bytes) {
            fail_pack(part_path, "truncated (expected " + std::to_string(pe.bytes) +
                                     " bytes, got " + std::to_string(pi->size()) + ")");
        }
        if (pi->size() > pe.bytes) {
            fail_pack(part_path, "trailing bytes / size mismatch (expected " +
                                     std::to_string(pe.bytes) + " bytes, got " +
                                     std::to_string(pi->size()) + ")");
        }
        if (x.n_sections > 0) {
            if (x.n_sections > k_max_sections ||
                k_file_header_bytes + static_cast<uint64_t>(x.n_sections) * k_section_entry_bytes >
                    k_header_bytes) {
                fail_pack(part_path, "invalid subset section count " + std::to_string(x.n_sections));
            }
            std::unordered_set<std::string> seen;
            seen.reserve(x.n_sections);
            for (uint32_t s = 0; s < x.n_sections; ++s) {
                const std::byte* raw = pi->data() + k_file_header_bytes +
                                       static_cast<std::size_t>(s) * k_section_entry_bytes;
                const Section sub = parse_section_entry(raw, part_path, total_parts);
                if (!seen.insert(sub.name).second) {
                    fail_pack(part_path, "duplicate subset section '" + sub.name + "'");
                }
                if (sub.part != i) {
                    fail_pack(part_path, "subset section '" + sub.name + "' belongs to part " +
                                             std::to_string(sub.part));
                }
                const auto it = section_index_.find(sub.name);
                if (it == section_index_.end()) {
                    fail_pack(part_path, "subset section '" + sub.name + "' missing from part 1");
                }
                const Section& ref = sections_[it->second];
                if (ref.part != sub.part || ref.offset != sub.offset || ref.bytes != sub.bytes ||
                    ref.sha256 != sub.sha256) {
                    fail_pack(part_path, "subset section '" + sub.name + "' disagrees with part 1");
                }
            }
        }
        parts_.push_back(std::move(pi));
    }

    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> ranges_by_part(total_parts);
    for (Section& sec : sections_) {
        const uint64_t limit = part_bytes[sec.part];
        if (sec.offset > limit || sec.bytes > limit - sec.offset) {
            fail_pack(part1_path, "section '" + sec.name + "' exceeds part " +
                                      std::to_string(static_cast<unsigned>(sec.part) + 1u) +
                                      " size");
        }
        if (sec.bytes > 0) {
            ranges_by_part[sec.part].emplace_back(sec.offset, sec.offset + sec.bytes);
        }
        sec.mapped = parts_[sec.part].get();
        sec.data = sec.mapped->data() + sec.offset;
    }

    for (uint32_t p = 0; p < total_parts; ++p) {
        auto& ranges = ranges_by_part[p];
        std::sort(ranges.begin(), ranges.end());
        for (std::size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second) {
                fail_pack(part1_path, "overlapping sections in part " + std::to_string(p + 1u));
            }
        }
    }

    magic_ = h.magic;
    version_ = h.version;
    pack_id_ = h.pack_id;
}

const os::MappedFile& File::part_file(uint8_t part_0based) const {
    if (part_0based >= parts_.size()) {
        throw std::out_of_range("File::part_file: part index out of range");
    }
    return *parts_[part_0based];
}

const Section* File::find_section(std::string_view name) const noexcept {
    const auto it = section_index_.find(name);
    return it == section_index_.end() ? nullptr : &sections_[it->second];
}

const Section& File::require_section(std::string_view name) const {
    const Section* sec = find_section(name);
    if (!sec) {
        throw std::runtime_error("pack: missing section '" + std::string(name) + "'");
    }
    return *sec;
}

bool File::verify_section(std::string_view name) const {
    const Section& sec = require_section(name);
    if (sec.bytes == 0) {
        return Sha256::hash(nullptr, 0) == sec.sha256;
    }

    const std::size_t direct_align = sec.mapped->direct_align_bytes();
    const bool use_direct = direct_align > 0 && direct_align <= k_verify_chunk_bytes &&
                            (k_verify_chunk_bytes % direct_align) == 0 &&
                            (sec.offset % direct_align) == 0;

    os::AlignedBuffer buf(k_verify_chunk_bytes, std::max<std::size_t>(4096, direct_align));
    Sha256 hasher;

    if (use_direct) {
        uint64_t done = 0;
        while (done < sec.bytes) {
            const std::size_t chunk =
                static_cast<std::size_t>(std::min<uint64_t>(k_verify_chunk_bytes, sec.bytes - done));
            const std::size_t aligned_req = math::align_up(chunk, direct_align);
            sec.mapped->read_direct(static_cast<std::size_t>(sec.offset + done), buf.data(), aligned_req);
            hasher.update(buf.data(), chunk);
            done += chunk;
        }
    } else {
        os::UniqueFd fh(os::open_readonly(sec.mapped->path()));
        uint64_t done = 0;
        while (done < sec.bytes) {
            const std::size_t chunk =
                static_cast<std::size_t>(std::min<uint64_t>(k_verify_chunk_bytes, sec.bytes - done));
            os::pread_all(fh.get(), sec.offset + done, chunk, static_cast<std::byte*>(buf.data()));
            hasher.update(buf.data(), chunk);
            done += chunk;
        }
    }

    return hasher.finalize() == sec.sha256;
}

bool File::verify_all() const {
    for (const Section& sec : sections_) {
        if (!verify_section(sec.name)) return false;
    }
    return true;
}

}  // namespace seppia::weights::pack
