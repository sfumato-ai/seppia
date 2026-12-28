#include "core/os.h"

#include "core/parse.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_AMD64))
#include <intrin.h>
#endif
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/resource.h>
#include <unistd.h>
#if defined(__linux__)
#include <dirent.h>
#include <sys/random.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

#ifdef _WIN32
std::wstring win_utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n =
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<std::size_t>(n), L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n) <= 0) {
        return {};
    }
    return out;
}

std::string win_wide_to_utf8(std::wstring_view s) {
    if (s.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0,
                                      nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<std::size_t>(n), '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n,
                            nullptr, nullptr) <= 0) {
        return {};
    }
    return out;
}

std::wstring win_env_wide(const wchar_t* name) {
    DWORD cap = GetEnvironmentVariableW(name, nullptr, 0);
    while (cap > 0) {
        std::wstring out(static_cast<std::size_t>(cap), L'\0');
        const DWORD got = GetEnvironmentVariableW(name, out.data(), cap);
        if (got == 0) return {};
        if (got < cap) {
            out.resize(got);
            return out;
        }
        cap = got;
    }
    return {};
}
#endif

}  // namespace

namespace detail {

bool is_wsl_osrelease(std::string_view osrelease) noexcept {
    auto ascii_lower = [](char ch) noexcept -> char {
        return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
    };
    auto contains_icase = [&](std::string_view needle) noexcept -> bool {
        if (needle.empty() || osrelease.size() < needle.size()) return false;
        const std::size_t last = osrelease.size() - needle.size();
        for (std::size_t i = 0; i <= last; ++i) {
            bool match = true;
            for (std::size_t j = 0; j < needle.size(); ++j) {
                if (ascii_lower(osrelease[i + j]) != needle[j]) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    };
    return contains_icase("microsoft") || contains_icase("wsl");
}

}  // namespace detail

bool is_wsl() noexcept {
    static const bool cached = []() noexcept -> bool {
#ifdef _WIN32
        char sim_buf[8]{};
        const DWORD sim_len =
            GetEnvironmentVariableA("SEPPIA_SIMULATE_WSL2", sim_buf, sizeof(sim_buf));
        return sim_len == 1 && sim_buf[0] == '1';
#else
        if (const char* sim = std::getenv("SEPPIA_SIMULATE_WSL2");
            sim != nullptr && sim[0] == '1' && sim[1] == '\0') {
            return true;
        }
#if defined(__linux__)
        if (::access("/dev/dxg", F_OK) == 0) return true;
        const int fd = ::open("/proc/sys/kernel/osrelease", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[256]{};
            ssize_t n = 0;
            do {
                n = ::read(fd, buf, sizeof(buf));
            } while (n < 0 && errno == EINTR);
            ::close(fd);
            if (n > 0) {
                return detail::is_wsl_osrelease(
                    std::string_view(buf, static_cast<std::size_t>(n)));
            }
        }
#endif
        return false;
#endif
    }();
    return cached;
}

void* open_library(std::initializer_list<const char*> names, bool system_only) noexcept {
    for (const char* name : names) {
        if (!name || !*name) continue;
#ifdef _WIN32
        try {
            const std::wstring w = win_utf8_to_wide(name);
            if (!w.empty()) {
                const bool has_sep = w.find(L'\\') != std::wstring::npos ||
                                     w.find(L'/') != std::wstring::npos;
                DWORD flags = 0;
                if (system_only) {
                    flags = has_sep
                                ? (LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
                                : LOAD_LIBRARY_SEARCH_SYSTEM32;
                }
                if (HMODULE lib = LoadLibraryExW(w.c_str(), nullptr, flags)) {
                    return reinterpret_cast<void*>(lib);
                }
            }
        } catch (...) {
        }
#else
        (void)system_only;
        if (void* lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL)) return lib;
#endif
    }
    return nullptr;
}

void* library_symbol(void* lib, const char* symbol) noexcept {
    if (!lib || !symbol || !*symbol) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), symbol));
#else
    return ::dlsym(lib, symbol);
#endif
}

void* open_cuda_driver_library() noexcept {
    return open_library({"nvcuda.dll", "libcuda.so.1", "libcuda.so"}, true);
}

void* load_nvml_library() noexcept {
#ifdef _WIN32
    if (void* lib = open_library({"nvml.dll"}, true)) return lib;
    try {
        const std::string pf = env_var("ProgramFiles");
        if (!pf.empty()) {
            const std::string path = pf + "\\NVIDIA Corporation\\NVSMI\\nvml.dll";
            return open_library({path.c_str()}, true);
        }
    } catch (...) {
    }
    return nullptr;
#else
    return open_library({"libnvidia-ml.so.1"}, true);
#endif
}

#if defined(_MSC_VER)
namespace {
int seh_access_violation_filter(unsigned long code) noexcept {
    return (code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR)
               ? EXCEPTION_EXECUTE_HANDLER
               : EXCEPTION_CONTINUE_SEARCH;
}
}  // namespace

__declspec(noinline) int invoke_seh_guarded(int (*fn)(void*) noexcept, void* arg,
                                            bool* faulted_out, int fault_return) noexcept {
    __try {
        return fn(arg);
    } __except (seh_access_violation_filter(GetExceptionCode())) {
        if (faulted_out != nullptr) *faulted_out = true;
        return fault_return;
    }
}
#else
int invoke_seh_guarded(int (*fn)(void*) noexcept, void* arg, bool* faulted_out,
                       int fault_return) noexcept {
    (void)faulted_out;
    (void)fault_return;
    return fn(arg);
}
#endif

FdLimitInfo fd_limit_info() noexcept {
    FdLimitInfo info;
#if defined(_WIN32)
    DWORD count = 0;
    if (GetProcessHandleCount(GetCurrentProcess(), &count)) {
        info.open_fds = static_cast<uint64_t>(count);
    }
    info.soft_limit = 16711680ULL;
    info.max_map_count = 0;
#else
    rlimit rl{};
    if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        info.soft_limit = (rl.rlim_cur == RLIM_INFINITY) ? 0ULL : static_cast<uint64_t>(rl.rlim_cur);
    }
#if defined(__linux__)
    if (DIR* dir = ::opendir("/proc/self/fd")) {
        uint64_t count = 0;
        while (const dirent* ent = ::readdir(dir)) {
            if (ent->d_name[0] == '.' &&
                (ent->d_name[1] == '\0' || (ent->d_name[1] == '.' && ent->d_name[2] == '\0'))) {
                continue;
            }
            ++count;
        }
        ::closedir(dir);
        info.open_fds = count > 0 ? (count - 1) : 0;
    }
    {
        const int fd = ::open("/proc/sys/vm/max_map_count", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[64]{};
            ssize_t n = 0;
            do {
                n = ::read(fd, buf, sizeof(buf) - 1);
            } while (n < 0 && errno == EINTR);
            ::close(fd);
            if (n > 0) {
                uint64_t val = 0;
                bool any = false;
                for (ssize_t i = 0; i < n; ++i) {
                    if (buf[i] >= '0' && buf[i] <= '9') {
                        val = val * 10ULL + static_cast<uint64_t>(buf[i] - '0');
                        any = true;
                    } else if (any) {
                        break;
                    }
                }
                if (any) info.max_map_count = val;
            }
        }
    }
    {
        const int fd = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[16384];
            uint64_t lines = 0;
            for (;;) {
                ssize_t n = 0;
                do {
                    n = ::read(fd, buf, sizeof(buf));
                } while (n < 0 && errno == EINTR);
                if (n <= 0) break;
                for (ssize_t i = 0; i < n; ++i) {
                    if (buf[i] == '\n') ++lines;
                }
            }
            ::close(fd);
            info.current_map_count = lines;
        }
    }
#endif
#endif
    return info;
}

HeadroomCheck check_fd_vma_headroom(std::size_t shard_count, const FdLimitInfo& info) noexcept {
    constexpr std::size_t k_bypass_shards = 32;
    if (shard_count > k_max_checkpoint_shards) {
        try {
            return HeadroomCheck{
                HeadroomStatus::insufficient,
                "checkpoint shard count " + std::to_string(shard_count) +
                    " exceeds maximum supported limit (" + std::to_string(k_max_checkpoint_shards) +
                    ")",
            };
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::insufficient, {}};
        }
    }
    if (shard_count <= k_bypass_shards) {
        return HeadroomCheck{HeadroomStatus::ok, {}};
    }

    const uint64_t need_fds = static_cast<uint64_t>(shard_count) * 2ULL + 64ULL;
    const uint64_t need_maps = static_cast<uint64_t>(shard_count) * 2ULL + 256ULL;
    const uint64_t fd_avail = info.fd_headroom();
    const uint64_t map_avail = info.map_headroom();

    if (info.soft_limit > 0 && fd_avail < need_fds) {
        try {
            return HeadroomCheck{
                HeadroomStatus::insufficient,
                "insufficient file descriptor headroom for " + std::to_string(shard_count) +
                    " shards (open=" + std::to_string(info.open_fds) +
                    ", soft_limit=" + std::to_string(info.soft_limit) +
                    ", headroom=" + std::to_string(fd_avail) +
                    ", need=" + std::to_string(need_fds) +
                    "); raise the limit with 'ulimit -n " +
                    std::to_string(info.open_fds + need_fds * 2ULL) + "'",
            };
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::insufficient, {}};
        }
    }

    if (info.max_map_count > 0 && map_avail < need_maps) {
        try {
            return HeadroomCheck{
                HeadroomStatus::insufficient,
                "insufficient VMA map headroom for " + std::to_string(shard_count) +
                    " shards (maps=" + std::to_string(info.current_map_count) +
                    ", max_map_count=" + std::to_string(info.max_map_count) +
                    ", headroom=" + std::to_string(map_avail) +
                    ", need=" + std::to_string(need_maps) +
                    "); raise with 'sysctl -w vm.max_map_count=" +
                    std::to_string(info.current_map_count + need_maps * 2ULL) + "'",
            };
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::insufficient, {}};
        }
    }

    const bool fd_low = (info.soft_limit > 0 && fd_avail < need_fds * 2ULL);
    const bool map_low = (info.max_map_count > 0 && map_avail < need_maps * 2ULL);
    if (fd_low || map_low) {
        try {
            std::string msg = "low OS resource headroom for " + std::to_string(shard_count) + " shards";
            if (fd_low) {
                msg += " (fd headroom=" + std::to_string(fd_avail) +
                       ", open=" + std::to_string(info.open_fds) +
                       ", soft_limit=" + std::to_string(info.soft_limit) +
                       "; consider 'ulimit -n')";
            }
            if (map_low) {
                msg += " (map headroom=" + std::to_string(map_avail) +
                       ", maps=" + std::to_string(info.current_map_count) +
                       ", max_map_count=" + std::to_string(info.max_map_count) +
                       "; consider 'sysctl -w vm.max_map_count')";
            }
            return HeadroomCheck{HeadroomStatus::low_warning, std::move(msg)};
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::low_warning, {}};
        }
    }

    return HeadroomCheck{HeadroomStatus::ok, {}};
}

std::string cpu_name() {
#if defined(__linux__)
    std::ifstream in("/proc/cpuinfo");
    if (!in) return {};
    std::string line;
    std::string fallback;
    while (std::getline(in, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string_view key = parse::trim_ascii(std::string_view(line).substr(0, colon));
        if (key == "model name") {
            return std::string(parse::trim_ascii(std::string_view(line).substr(colon + 1)));
        }
        if (fallback.empty() && (key == "Hardware" || key == "cpu model" || key == "Model Name")) {
            fallback = std::string(parse::trim_ascii(std::string_view(line).substr(colon + 1)));
        }
    }
    return fallback;
#elif defined(_WIN32)
#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
    int info[4]{};
    __cpuid(info, static_cast<int>(0x80000000U));
    if (static_cast<unsigned int>(info[0]) >= 0x80000004U) {
        std::array<char, 49> brand{};
        for (int i = 0; i < 3; ++i) {
            int regs[4]{};
            __cpuid(regs, static_cast<int>(0x80000002U + static_cast<unsigned int>(i)));
            std::memcpy(brand.data() + static_cast<std::size_t>(i) * 16, regs, 16);
        }
        return std::string(parse::trim_ascii(brand.data()));
    }
#endif
    return std::string(parse::trim_ascii(env_var("PROCESSOR_IDENTIFIER")));
#elif defined(__APPLE__)
    char buf[256]{};
    std::size_t len = sizeof(buf);
    if (::sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && len > 0) {
        return std::string(parse::trim_ascii(std::string_view(buf, strnlen(buf, sizeof(buf)))));
    }
    return {};
#else
    return {};
#endif
}

CpuTicks cpu_ticks() noexcept {
#if defined(__linux__)
    try {
        std::ifstream in("/proc/stat");
        if (!in) return {};
        std::string line;
        if (!std::getline(in, line)) return {};
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag != "cpu") return {};
        uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        if (!(iss >> user >> nice >> sys >> idle)) return {};
        iss >> iowait >> irq >> softirq >> steal;
        const uint64_t idle_all = idle + iowait;
        const uint64_t total = user + nice + sys + idle_all + irq + softirq + steal;
        return CpuTicks{total, idle_all, total > 0};
    } catch (...) {
        return {};
    }
#elif defined(_WIN32)
    auto to_u64 = [](const FILETIME& ft) noexcept {
        return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) |
               static_cast<uint64_t>(ft.dwLowDateTime);
    };
    FILETIME ft_idle{}, ft_kernel{}, ft_user{};
    if (!GetSystemTimes(&ft_idle, &ft_kernel, &ft_user)) return {};
    const uint64_t idle = to_u64(ft_idle);
    const uint64_t total = to_u64(ft_kernel) + to_u64(ft_user);
    return CpuTicks{total, idle, total > 0};
#else
    return {};
#endif
}

fs::path home_dir() {
#ifdef _WIN32
    if (const std::wstring home = win_env_wide(L"HOME"); !home.empty()) return fs::path(home);
    if (const std::wstring prof = win_env_wide(L"USERPROFILE"); !prof.empty()) {
        return fs::path(prof);
    }
    const std::wstring drive = win_env_wide(L"HOMEDRIVE");
    const std::wstring path = win_env_wide(L"HOMEPATH");
    if (!drive.empty() && !path.empty()) return fs::path(drive + path);
    return {};
#else
    if (const std::string home = env_var("HOME"); !home.empty()) return path_from_utf8(home);
    return {};
#endif
}

#ifndef _WIN32
namespace {
std::mutex& posix_env_mutex() noexcept {
    static std::mutex mu;
    return mu;
}
}  // namespace
#endif

std::string env_var(const char* name) {
    if (!name || !*name) return {};
#ifdef _WIN32
    const std::wstring wname = win_utf8_to_wide(name);
    if (wname.empty()) return {};
    return win_wide_to_utf8(win_env_wide(wname.c_str()));
#else
    std::lock_guard lk(posix_env_mutex());
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string{};
#endif
}

bool has_env(const char* name) noexcept {  // dead-wiring-ok: test-hook
    if (!name || !*name) return false;
#ifdef _WIN32
    try {
        const std::wstring wname = win_utf8_to_wide(name);
        if (wname.empty()) return false;
        SetLastError(ERROR_SUCCESS);
        const DWORD cap = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
        return cap > 0 || GetLastError() != ERROR_ENVVAR_NOT_FOUND;
    } catch (...) {
        return false;
    }
#else
    std::lock_guard lk(posix_env_mutex());
    return std::getenv(name) != nullptr;
#endif
}

void set_env(const char* name, const char* value) {
    if (!name || !*name) return;
#ifdef _WIN32
    const std::wstring wname = win_utf8_to_wide(name);
    if (wname.empty()) return;
    if (value != nullptr) {
        const std::wstring wval = win_utf8_to_wide(value);
        (void)SetEnvironmentVariableW(wname.c_str(), wval.c_str());
    } else {
        (void)SetEnvironmentVariableW(wname.c_str(), nullptr);
    }
#else
    std::lock_guard lk(posix_env_mutex());
    if (value != nullptr) {
        ::setenv(name, value, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

void unset_env(const char* name) {
    if (!name || !*name) return;
#ifdef _WIN32
    const std::wstring wname = win_utf8_to_wide(name);
    if (wname.empty()) return;
    (void)SetEnvironmentVariableW(wname.c_str(), nullptr);
#else
    std::lock_guard lk(posix_env_mutex());
    ::unsetenv(name);
#endif
}

std::string cuda_visible_devices() { return env_var("CUDA_VISIBLE_DEVICES"); }

bool try_random_bytes(std::span<std::byte> dst) noexcept {
    if (dst.empty()) return true;
#if defined(_WIN32)
    std::size_t off = 0;
    while (off < dst.size()) {
        const ULONG chunk =
            static_cast<ULONG>(std::min<std::size_t>(dst.size() - off, std::size_t{1} << 24));
        if (BCryptGenRandom(nullptr, reinterpret_cast<PUCHAR>(dst.data() + off), chunk,
                            BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
            return false;
        }
        off += static_cast<std::size_t>(chunk);
    }
    return true;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    ::arc4random_buf(dst.data(), dst.size());
    return true;
#else
    std::size_t off = 0;
#if defined(__linux__)
    while (off < dst.size()) {
        const ssize_t n = ::getrandom(dst.data() + off, dst.size() - off, 0);
        if (n > 0) {
            off += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && errno == ENOSYS) break;
        return false;
    }
    if (off == dst.size()) return true;
#endif
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    while (off < dst.size()) {
        const ssize_t n = ::read(fd, dst.data() + off, dst.size() - off);
        if (n > 0) {
            off += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        ::close(fd);
        return false;
    }
    ::close(fd);
    return true;
#endif
}

void random_bytes(std::span<std::byte> dst) {
    if (!try_random_bytes(dst)) {
        throw std::runtime_error("os::random_bytes: OS CSPRNG failed");
    }
}

uint64_t process_id() noexcept {
#ifdef _WIN32
    return static_cast<uint64_t>(GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

std::string hex_u64(uint64_t value) {
    char buf[17]{};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return std::string(buf, 16);
}

std::string local_time_hms_ms() {
    const auto now = std::chrono::system_clock::now();
    const auto secs = std::chrono::floor<std::chrono::seconds>(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - secs);
    const std::time_t tt = std::chrono::system_clock::to_time_t(secs);
    std::tm tm_buf{};
#ifdef _WIN32
    if (localtime_s(&tm_buf, &tt) != 0) return {};
#else
    if (localtime_r(&tt, &tm_buf) == nullptr) return {};
#endif
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", tm_buf.tm_hour,
                                tm_buf.tm_min, tm_buf.tm_sec, static_cast<int>(ms.count()));
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string();
}

std::string utc_time_iso8601_ms() {
    const auto now = std::chrono::system_clock::now();
    const auto secs = std::chrono::floor<std::chrono::seconds>(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - secs);
    const std::time_t tt = std::chrono::system_clock::to_time_t(secs);
    std::tm tm_buf{};
#ifdef _WIN32
    if (gmtime_s(&tm_buf, &tt) != 0) return {};
#else
    if (gmtime_r(&tt, &tm_buf) == nullptr) return {};
#endif
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                                tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                                tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec,
                                static_cast<int>(ms.count()));
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string();
}

namespace {

constexpr std::size_t k_max_signal_waiters = 16;

std::mutex g_sig_mu;
int g_sig_refcount = 0;
std::atomic<bool> g_sig_flag{false};
std::atomic<int> g_sig_count{0};
static_assert(std::atomic<bool>::is_always_lock_free);
static_assert(std::atomic<int>::is_always_lock_free);

#ifdef _WIN32
std::array<std::atomic<void*>, k_max_signal_waiters> g_sig_events{};
std::atomic<int> g_sig_in_flight{0};
void (*g_prev_sigint)(int) = SIG_DFL;
void (*g_prev_sigterm)(int) = SIG_DFL;
bool g_ctrl_installed = false;

void win_wake_all_events() noexcept {
    g_sig_in_flight.fetch_add(1, std::memory_order_seq_cst);
    for (auto& slot : g_sig_events) {
        if (void* ev = slot.load(std::memory_order_seq_cst)) {
            (void)SetEvent(static_cast<HANDLE>(ev));
        }
    }
    g_sig_in_flight.fetch_sub(1, std::memory_order_release);
}

void win_crt_signal_handler(int signo) noexcept {
    const int prev = g_sig_count.fetch_add(1, std::memory_order_acq_rel);
    g_sig_flag.store(true, std::memory_order_release);
    if (prev >= 1) {
        (void)std::signal(signo, SIG_DFL);
        (void)std::raise(signo);
    }
}

BOOL WINAPI win_console_ctrl_handler(DWORD) noexcept {
    const int prev = g_sig_count.fetch_add(1, std::memory_order_acq_rel);
    g_sig_flag.store(true, std::memory_order_release);
    if (prev >= 1) return FALSE;
    win_wake_all_events();
    return TRUE;
}
#else
struct AtomicFd {
    std::atomic<int> fd{-1};
};
std::array<AtomicFd, k_max_signal_waiters> g_sig_write_fds{};
std::atomic<int> g_sig_in_flight{0};
struct sigaction g_prev_sigint{};
struct sigaction g_prev_sigterm{};
struct sigaction g_prev_sighup{};
bool g_installed_sighup = false;

void posix_wake_all_pipes() noexcept {
    g_sig_in_flight.fetch_add(1, std::memory_order_seq_cst);
    for (auto& slot : g_sig_write_fds) {
        const int fd = slot.fd.load(std::memory_order_seq_cst);
        if (fd >= 0) {
            const char ch = 's';
            const ssize_t r = ::write(fd, &ch, 1);
            (void)r;
        }
    }
    g_sig_in_flight.fetch_sub(1, std::memory_order_release);
}

void posix_signal_handler(int signo) noexcept {
    const int saved_errno = errno;
    const int prev = g_sig_count.fetch_add(1, std::memory_order_acq_rel);
    g_sig_flag.store(true, std::memory_order_release);
    if (prev >= 1) {
        struct sigaction dfl{};
        dfl.sa_handler = SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        (void)::sigaction(signo, &dfl, nullptr);
        sigset_t unblock{};
        sigemptyset(&unblock);
        sigaddset(&unblock, signo);
        (void)::sigprocmask(SIG_UNBLOCK, &unblock, nullptr);
        (void)::raise(signo);
        errno = saved_errno;
        return;
    }
    posix_wake_all_pipes();
    errno = saved_errno;
}
#endif

}  // namespace

struct SignalWaiter::Impl {
#ifdef _WIN32
    HANDLE event = nullptr;
    std::size_t slot_idx = k_max_signal_waiters;

    Impl() {
        std::lock_guard lk(g_sig_mu);
        event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (event == nullptr) throw std::runtime_error("os::SignalWaiter: CreateEventW failed");
        for (std::size_t i = 0; i < k_max_signal_waiters; ++i) {
            if (g_sig_events[i].load(std::memory_order_relaxed) == nullptr) {
                slot_idx = i;
                g_sig_events[i].store(event, std::memory_order_release);
                break;
            }
        }
        if (g_sig_refcount == 0) {
            g_sig_flag.store(false, std::memory_order_release);
            g_sig_count.store(0, std::memory_order_release);
            g_ctrl_installed = SetConsoleCtrlHandler(win_console_ctrl_handler, TRUE) != 0;
            g_prev_sigint = std::signal(SIGINT, win_crt_signal_handler);
            g_prev_sigterm = std::signal(SIGTERM, win_crt_signal_handler);
        } else if (g_sig_flag.load(std::memory_order_acquire)) {
            (void)SetEvent(event);
        }
        ++g_sig_refcount;
    }

    ~Impl() noexcept {
        std::lock_guard lk(g_sig_mu);
        if (slot_idx < k_max_signal_waiters) {
            g_sig_events[slot_idx].store(nullptr, std::memory_order_seq_cst);
        }
        if (g_sig_refcount > 0 && --g_sig_refcount == 0) {
            (void)std::signal(SIGINT, g_prev_sigint);
            (void)std::signal(SIGTERM, g_prev_sigterm);
            if (g_ctrl_installed) {
                (void)SetConsoleCtrlHandler(win_console_ctrl_handler, FALSE);
                g_ctrl_installed = false;
            }
            g_sig_flag.store(false, std::memory_order_release);
            g_sig_count.store(0, std::memory_order_release);
        }
        while (g_sig_in_flight.load(std::memory_order_seq_cst) > 0) cpu_relax();
        if (event != nullptr) CloseHandle(event);
    }

    bool wait(int timeout_ms) noexcept {
        if (g_sig_flag.load(std::memory_order_acquire)) return true;
        if (timeout_ms == 0) {
            return WaitForSingleObject(event, 0) == WAIT_OBJECT_0 ||
                   g_sig_flag.load(std::memory_order_acquire);
        }
        constexpr DWORD k_poll_slice_ms = 25;
        const bool has_deadline = timeout_ms > 0;
        const auto deadline = has_deadline
                                  ? (std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(timeout_ms))
                                  : std::chrono::steady_clock::time_point{};
        for (;;) {
            DWORD step_ms = k_poll_slice_ms;
            if (has_deadline) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) return g_sig_flag.load(std::memory_order_acquire);
                const auto rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                step_ms = static_cast<DWORD>(std::clamp<int64_t>(rem, 1, k_poll_slice_ms));
            }
            const DWORD r = WaitForSingleObject(event, step_ms);
            if (r == WAIT_OBJECT_0 || g_sig_flag.load(std::memory_order_acquire)) return true;
        }
    }

    bool is_signaled() const noexcept { return g_sig_flag.load(std::memory_order_acquire); }

    void trigger() noexcept {
        g_sig_flag.store(true, std::memory_order_release);
        win_wake_all_events();
        if (event != nullptr) (void)SetEvent(event);
    }
#else
    int pipe_fd[2] = {-1, -1};
    std::atomic<int> local_write_fd{-1};
    std::size_t slot_idx = k_max_signal_waiters;

    Impl() {
        std::lock_guard lk(g_sig_mu);
#if defined(__linux__)
        if (::pipe2(pipe_fd, O_NONBLOCK | O_CLOEXEC) != 0) {
            throw std::runtime_error("os::SignalWaiter: pipe2 failed");
        }
#else
        if (::pipe(pipe_fd) != 0) {
            throw std::runtime_error("os::SignalWaiter: pipe failed");
        }
        for (int fd : pipe_fd) {
            const int fl = ::fcntl(fd, F_GETFL, 0);
            if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
            const int dfl = ::fcntl(fd, F_GETFD, 0);
            if (dfl >= 0) (void)::fcntl(fd, F_SETFD, dfl | FD_CLOEXEC);
        }
#endif
        local_write_fd.store(pipe_fd[1], std::memory_order_release);
        for (std::size_t i = 0; i < k_max_signal_waiters; ++i) {
            if (g_sig_write_fds[i].fd.load(std::memory_order_relaxed) < 0) {
                slot_idx = i;
                g_sig_write_fds[i].fd.store(pipe_fd[1], std::memory_order_release);
                break;
            }
        }
        if (g_sig_refcount == 0) {
            g_sig_flag.store(false, std::memory_order_release);
            g_sig_count.store(0, std::memory_order_release);
            (void)std::signal(SIGPIPE, SIG_IGN);
            struct sigaction sa{};
            sa.sa_handler = posix_signal_handler;
            sigemptyset(&sa.sa_mask);
            sa.sa_flags = SA_RESTART;
            (void)::sigaction(SIGINT, &sa, &g_prev_sigint);
            (void)::sigaction(SIGTERM, &sa, &g_prev_sigterm);
            g_installed_sighup = false;
            struct sigaction cur_hup{};
            if (::sigaction(SIGHUP, nullptr, &cur_hup) == 0 && cur_hup.sa_handler != SIG_IGN) {
                if (::sigaction(SIGHUP, &sa, &g_prev_sighup) == 0) g_installed_sighup = true;
            }
        } else if (g_sig_flag.load(std::memory_order_acquire)) {
            const char ch = 's';
            const ssize_t r = ::write(pipe_fd[1], &ch, 1);
            (void)r;
        }
        ++g_sig_refcount;
    }

    ~Impl() noexcept {
        std::lock_guard lk(g_sig_mu);
        if (slot_idx < k_max_signal_waiters) {
            g_sig_write_fds[slot_idx].fd.store(-1, std::memory_order_seq_cst);
        }
        local_write_fd.store(-1, std::memory_order_seq_cst);
        if (g_sig_refcount > 0 && --g_sig_refcount == 0) {
            (void)::sigaction(SIGINT, &g_prev_sigint, nullptr);
            (void)::sigaction(SIGTERM, &g_prev_sigterm, nullptr);
            if (g_installed_sighup) {
                (void)::sigaction(SIGHUP, &g_prev_sighup, nullptr);
                g_installed_sighup = false;
            }
            g_sig_flag.store(false, std::memory_order_release);
            g_sig_count.store(0, std::memory_order_release);
        }
        while (g_sig_in_flight.load(std::memory_order_seq_cst) > 0) cpu_relax();
        if (pipe_fd[0] >= 0) ::close(pipe_fd[0]);
        if (pipe_fd[1] >= 0) ::close(pipe_fd[1]);
    }

    bool wait(int timeout_ms) noexcept {
        if (g_sig_flag.load(std::memory_order_acquire)) return true;
        const bool has_deadline = timeout_ms > 0;
        const auto deadline = has_deadline
                                  ? (std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(timeout_ms))
                                  : std::chrono::steady_clock::time_point{};
        pollfd pfd{pipe_fd[0], POLLIN, 0};
        for (;;) {
            int remaining_ms = timeout_ms;
            if (has_deadline) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) return g_sig_flag.load(std::memory_order_acquire);
                const auto remaining =
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                remaining_ms = static_cast<int>(std::max<int64_t>(1, remaining));
            }
            const int n = ::poll(&pfd, 1, remaining_ms);
            if (n < 0 && errno == EINTR) {
                if (g_sig_flag.load(std::memory_order_acquire)) return true;
                if (timeout_ms == 0) return false;
                continue;
            }
            if (n > 0) {
                char buf[32];
                for (;;) {
                    const ssize_t r = ::read(pipe_fd[0], buf, sizeof(buf));
                    if (r > 0) continue;
                    if (r < 0 && errno == EINTR) continue;
                    break;
                }
                return true;
            }
            return g_sig_flag.load(std::memory_order_acquire);
        }
    }

    bool is_signaled() const noexcept { return g_sig_flag.load(std::memory_order_acquire); }

    void trigger() noexcept {
        g_sig_flag.store(true, std::memory_order_release);
        posix_wake_all_pipes();
        g_sig_in_flight.fetch_add(1, std::memory_order_seq_cst);
        const int fd = local_write_fd.load(std::memory_order_seq_cst);
        if (fd >= 0) {
            const char ch = 's';
            const ssize_t r = ::write(fd, &ch, 1);
            (void)r;
        }
        g_sig_in_flight.fetch_sub(1, std::memory_order_release);
    }
#endif
};

SignalWaiter::SignalWaiter() : impl_(std::make_unique<Impl>()) {}
SignalWaiter::~SignalWaiter() noexcept = default;
SignalWaiter::SignalWaiter(SignalWaiter&& other) noexcept = default;
SignalWaiter& SignalWaiter::operator=(SignalWaiter&& other) noexcept = default;

bool SignalWaiter::wait(int timeout_ms) noexcept { return impl_ && impl_->wait(timeout_ms); }

bool SignalWaiter::is_signaled() const noexcept { return impl_ && impl_->is_signaled(); }

void SignalWaiter::trigger() noexcept {
    if (impl_) impl_->trigger();
}

}  // namespace seppia::os
