#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::os {

using FileHandle = std::intptr_t;
inline constexpr FileHandle k_invalid_file = -1;

struct HostMemInfo {
    std::size_t total_bytes = 0;
    std::size_t available_bytes = 0;
    std::size_t commit_available_bytes = 0;
    std::size_t reclaimable_ws_bytes = 0;

    std::size_t effective_available_bytes() const noexcept {
        return total_bytes > 0 ? std::min(available_bytes, commit_available_bytes) : 0;
    }
};

class MappedFile {
  public:
    MappedFile() noexcept;
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile() noexcept;

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    const std::byte* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    const std::filesystem::path& path() const noexcept { return path_; }

    void advise_sequential() const noexcept;
    void advise_random(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_willneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed_range(const std::byte* ptr, std::size_t bytes = 0) const noexcept;
    std::size_t resident_bytes(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;

    std::optional<std::size_t> offset_of(const void* ptr, std::size_t bytes) const noexcept;
    bool is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept;
    bool prefers_cached_read() const noexcept;
    bool prefers_cached_read_cold() const noexcept;
    std::size_t direct_align_bytes() const noexcept;
    void read_direct(std::size_t aligned_offset_bytes, void* aligned_dst,
                     std::size_t aligned_bytes) const;
    void read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const;

  private:
    struct DirectState;
    void close() noexcept;

    std::filesystem::path path_;
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
    std::unique_ptr<DirectState> direct_;
};

struct PrefaultRange {
    const std::byte* data = nullptr;
    std::size_t bytes = 0;
};

class AsyncPrefaulter {
  public:
    AsyncPrefaulter() noexcept;
    ~AsyncPrefaulter() noexcept;

    AsyncPrefaulter(const AsyncPrefaulter&) = delete;
    AsyncPrefaulter& operator=(const AsyncPrefaulter&) = delete;
    AsyncPrefaulter(AsyncPrefaulter&& other) noexcept;
    AsyncPrefaulter& operator=(AsyncPrefaulter&& other) noexcept;

    void start(std::vector<PrefaultRange> ranges);
    void stop() noexcept;
    bool active() const noexcept;
    bool finished() const noexcept;
    std::size_t prefaulted_bytes() const noexcept;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

std::vector<std::byte> read_file(const std::filesystem::path& path);
std::string read_text(const std::filesystem::path& path);

FileHandle open_readonly(const std::filesystem::path& path);
void close_file(FileHandle handle) noexcept;
void pread_all(FileHandle handle, uint64_t offset_bytes, std::size_t size_bytes, std::byte* dst);

void atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& final_path,
                    bool accept_existing_on_race = false);

void* open_library(std::initializer_list<const char*> names) noexcept;
void* library_symbol(void* lib, const char* symbol) noexcept;

void* alloc_aligned(std::size_t bytes, std::size_t align_bytes = 64);
void free_aligned(void* ptr) noexcept;

void* alloc_host(std::size_t bytes);
void* alloc_host_huge(std::size_t bytes);
void free_host(void* ptr, std::size_t bytes) noexcept;
void* reserve_host(std::size_t bytes);
void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes);
void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept;
void release_host(void* ptr, std::size_t bytes) noexcept;
void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept;

void prefetch_read(const void* ptr) noexcept;
std::size_t page_size_bytes() noexcept;

HostMemInfo host_mem_info() noexcept;
std::size_t host_pin_limit_bytes() noexcept;
std::size_t host_pin_headroom_bytes() noexcept;
void trim_working_set(std::size_t min_reclaimable_bytes = 0) noexcept;

namespace detail {

struct CgroupMemCap {
    std::size_t limit_bytes = std::numeric_limits<std::size_t>::max();
    std::size_t available_bytes = std::numeric_limits<std::size_t>::max();
};

CgroupMemCap read_cgroup_mem(const std::filesystem::path& proc_cgroup_path,
                             const std::filesystem::path& cgroup_root) noexcept;
HostMemInfo clamp_cgroup_mem(HostMemInfo info, const CgroupMemCap& cg) noexcept;

}  // namespace detail

bool within_pin_limit(std::size_t bytes) noexcept;
bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept;

struct CpuTicks {
    uint64_t total = 0;
    uint64_t idle = 0;
    bool valid = false;
};

struct SwapInfo {
    uint64_t total_bytes = 0;
    uint64_t used_bytes = 0;
};

std::size_t ram_total_bytes() noexcept;
std::size_t ram_available_bytes() noexcept;
SwapInfo swap_info() noexcept;
std::string cpu_name();
CpuTicks cpu_ticks() noexcept;

bool is_tty(int fd) noexcept;
bool is_tty_stdout() noexcept;
int terminal_cols() noexcept;
bool enable_vt_output() noexcept;
bool enable_utf8_output() noexcept;

std::filesystem::path home_dir();

std::string env_var(const char* name);
void set_env(const char* name, const char* value);
void unset_env(const char* name);

uint64_t process_id() noexcept;
std::string hex_u64(uint64_t value);
std::string local_time_hms_ms();
std::filesystem::path unique_temp_path(const std::filesystem::path& target);

inline std::string path_utf8(const std::filesystem::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

inline std::filesystem::path path_from_utf8(std::string_view s) {
    return std::filesystem::path(
        std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

}  // namespace seppia::os

namespace seppia::env {

inline std::string str(const char* name) { return os::env_var(name); }

inline std::optional<int> integer(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end == v.c_str() || *end != 0) return std::nullopt;
    return static_cast<int>(parsed);
}

inline int integer_or(const char* name, int fallback) {
    return integer(name).value_or(fallback);
}

inline std::optional<float> floating(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    char* end = nullptr;
    const float parsed = std::strtof(v.c_str(), &end);
    if (end == v.c_str() || *end != 0) return std::nullopt;
    return parsed;
}

inline float floating_or(const char* name, float fallback) {
    return floating(name).value_or(fallback);
}

inline std::optional<bool> flag(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON" || v == "yes" ||
        v == "YES") {
        return true;
    }
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" || v == "no" ||
        v == "NO") {
        return false;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end != v.c_str() && *end == 0) return parsed != 0;
    return std::nullopt;
}

}  // namespace seppia::env
