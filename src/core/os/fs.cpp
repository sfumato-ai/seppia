#include "core/os/direct_io_internal.h"

#include "core/math.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

template <class Out>
Out read_stream(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(path_utf8(path) + ": cannot open");
    const std::streamoff sz = in.tellg();
    if (sz < 0) throw std::runtime_error(path_utf8(path) + ": cannot determine size");
    Out out(static_cast<std::size_t>(sz), typename Out::value_type{});
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error(path_utf8(path) + ": read failed");
    }
    return out;
}

#ifdef _WIN32
bool is_transient_win32_fs_error(DWORD err) noexcept {
    return err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION ||
           err == ERROR_LOCK_VIOLATION || err == ERROR_DELETE_PENDING;
}
#endif

}  // namespace

#ifdef _WIN32
namespace {

struct WinMemRange {
    PVOID virtual_address;
    SIZE_T number_of_bytes;
};

void prefetch_ranges(WinMemRange* ranges, std::size_t count) noexcept {
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, WinMemRange*, ULONG);
    static const PrefetchFn prefetch_vm = []() noexcept -> PrefetchFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory"))
                   : nullptr;
    }();
    if (prefetch_vm) (void)prefetch_vm(GetCurrentProcess(), count, ranges, 0);
}

}  // namespace
#endif

namespace detail {

void advise_willneed_ptr(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
    WinMemRange entry{const_cast<std::byte*>(ptr), bytes};
    prefetch_ranges(&entry, 1);
#else
    const std::size_t pg = page_size_bytes();
    const auto raw = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t aligned = raw & ~(static_cast<std::uintptr_t>(pg) - 1u);
    const std::size_t len = bytes + static_cast<std::size_t>(raw - aligned);
#ifdef MADV_POPULATE_READ
    if (::madvise(reinterpret_cast<void*>(aligned), len, MADV_POPULATE_READ) == 0) return;
#endif
    (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
#endif
}

}  // namespace detail

void read_ahead(std::span<const PrefaultRange> ranges) noexcept {
#ifdef _WIN32
    constexpr std::size_t k_batch = 512;
    std::array<WinMemRange, k_batch> batch;
    std::size_t used = 0;
    for (const PrefaultRange& r : ranges) {
        if (r.data == nullptr || r.bytes == 0) continue;
        batch[used++] = WinMemRange{const_cast<std::byte*>(r.data), r.bytes};
        if (used == k_batch) {
            prefetch_ranges(batch.data(), used);
            used = 0;
        }
    }
    if (used > 0) prefetch_ranges(batch.data(), used);
#else
    (void)ranges;
#endif
}

struct AsyncPrefaulter::State {
    std::atomic<bool> stop{false};
    std::atomic<bool> finished{false};
    std::atomic<std::size_t> active_workers{0};
    std::atomic<std::size_t> prefaulted_bytes{0};
    std::vector<std::thread> workers;

    ~State() noexcept {
        stop.store(true, std::memory_order_release);
        for (std::thread& t : workers) {
            if (t.joinable()) t.join();
        }
    }
};

AsyncPrefaulter::AsyncPrefaulter() noexcept = default;
AsyncPrefaulter::~AsyncPrefaulter() noexcept { stop(); }
AsyncPrefaulter::AsyncPrefaulter(AsyncPrefaulter&& other) noexcept = default;

AsyncPrefaulter& AsyncPrefaulter::operator=(AsyncPrefaulter&& other) noexcept {
    if (this != &other) {
        stop();
        state_ = std::move(other.state_);
    }
    return *this;
}

void AsyncPrefaulter::stop() noexcept { state_.reset(); }

bool AsyncPrefaulter::active() const noexcept {
    return state_ != nullptr && !state_->finished.load(std::memory_order_acquire) &&
           !state_->stop.load(std::memory_order_acquire);
}

bool AsyncPrefaulter::finished() const noexcept {
    return state_ != nullptr && state_->finished.load(std::memory_order_acquire);
}

std::size_t AsyncPrefaulter::prefaulted_bytes() const noexcept {
    return state_ != nullptr ? state_->prefaulted_bytes.load(std::memory_order_relaxed) : 0;
}

void AsyncPrefaulter::start(std::vector<PrefaultRange> ranges) {
    stop();
    std::vector<PrefaultRange> valid;
    valid.reserve(ranges.size());
    std::size_t total_bytes = 0;
    for (const PrefaultRange& r : ranges) {
        if (r.data != nullptr && r.bytes > 0) {
            valid.push_back(r);
            total_bytes += r.bytes;
        }
    }
    if (valid.empty()) return;

    auto st = std::make_unique<State>();
    constexpr std::size_t k_parallel_min_bytes = std::size_t{256} << 20;
    const std::size_t hw = static_cast<std::size_t>(std::max(1, effective_cpu_count()));
    const std::size_t n_workers =
        total_bytes >= k_parallel_min_bytes ? std::clamp<std::size_t>(hw / 4, 1, 4) : 1;
    const std::size_t pg = page_size_bytes();

    std::vector<std::vector<PrefaultRange>> shards(n_workers);
    const std::size_t stripe_bytes = math::align_up(math::ceil_div(total_bytes, n_workers), pg);
    std::size_t worker_idx = 0;
    std::size_t worker_rem = stripe_bytes;
    for (const PrefaultRange& r : valid) {
        std::size_t off = 0;
        while (off < r.bytes) {
            if (worker_rem == 0 && worker_idx + 1 < n_workers) {
                ++worker_idx;
                worker_rem = stripe_bytes;
            }
            const std::size_t take = (worker_idx + 1 < n_workers)
                                         ? std::min(r.bytes - off, worker_rem)
                                         : (r.bytes - off);
            shards[worker_idx].push_back(PrefaultRange{r.data + off, take});
            off += take;
            worker_rem = take <= worker_rem ? (worker_rem - take) : 0;
        }
    }

    std::size_t launched = 0;
    for (const auto& s : shards) {
        if (!s.empty()) ++launched;
    }
    st->active_workers.store(launched, std::memory_order_release);
    st->workers.reserve(launched);

    State* const raw_st = st.get();
    for (std::size_t w = 0; w < n_workers; ++w) {
        if (shards[w].empty()) continue;
        st->workers.emplace_back([raw_st, pg, work = std::move(shards[w])]() noexcept {
            constexpr std::size_t k_chunk = std::size_t{16} << 20;
            volatile std::uint8_t sink = 0;
            std::uint8_t acc = 0;
            for (const PrefaultRange& r : work) {
                if (raw_st->stop.load(std::memory_order_acquire)) break;
                for (std::size_t off = 0; off < r.bytes; off += k_chunk) {
                    if (raw_st->stop.load(std::memory_order_acquire)) break;
                    const std::size_t len = std::min(k_chunk, r.bytes - off);
                    if (off == 0) detail::advise_willneed_ptr(r.data, len);
                    if (off + len < r.bytes) {
                        const std::size_t next_len = std::min(k_chunk, r.bytes - (off + len));
                        detail::advise_willneed_ptr(r.data + off + len, next_len);
                    }
                    const auto* base = reinterpret_cast<const volatile std::uint8_t*>(r.data + off);
                    std::size_t touched = 0;
                    std::size_t pages_since_check = 0;
                    for (std::size_t p = 0; p < len; p += pg) {
                        acc ^= base[p];
                        touched += std::min(pg, len - p);
                        if (++pages_since_check >= 256) {
                            pages_since_check = 0;
                            raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
                            touched = 0;
                            if (raw_st->stop.load(std::memory_order_relaxed)) break;
                        }
                    }
                    if (touched > 0) {
                        raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
                    }
                }
            }
            sink = acc;
            (void)sink;
            if (raw_st->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
                !raw_st->stop.load(std::memory_order_acquire)) {
                raw_st->finished.store(true, std::memory_order_release);
            }
        });
    }
    state_ = std::move(st);
}

std::vector<std::byte> read_file(const fs::path& path) {
    return read_stream<std::vector<std::byte>>(path);
}

std::string read_text(const fs::path& path) { return read_stream<std::string>(path); }

std::FILE* open_file_write(const fs::path& path, bool exclusive) noexcept {
#ifdef _WIN32
    if (!exclusive) {
        const DWORD attrs = GetFileAttributesW(path.c_str());
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            return nullptr;
        }
    }
    const DWORD disp = exclusive ? CREATE_NEW : CREATE_ALWAYS;
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE | FILE_READ_ATTRIBUTES, FILE_SHARE_READ,
                           nullptr, disp, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) return nullptr;
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(h, &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        (void)CloseHandle(h);
        return nullptr;
    }
    const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), 0);
    if (fd < 0) {
        (void)CloseHandle(h);
        return nullptr;
    }
    std::FILE* fp = ::_fdopen(fd, "wb");
    if (!fp) {
        (void)::_close(fd);
        return nullptr;
    }
    return fp;
#else
    const int flags =
        O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC | (exclusive ? O_EXCL : O_TRUNC);
    int fd = -1;
    do {
        fd = ::open(path.c_str(), flags, 0600);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return nullptr;
    std::FILE* fp = ::fdopen(fd, "wb");
    if (!fp) {
        (void)::close(fd);
        return nullptr;
    }
    return fp;
#endif
}

std::FILE* open_temp_file_exclusive(const fs::path& path) noexcept {
    return open_file_write(path, true);
}

void create_dir_private(const fs::path& dir) {
    if (dir.empty()) throw std::invalid_argument("os::create_dir_private: directory path is empty");
    std::error_code ec;
    const bool existed = fs::exists(dir, ec) && !ec;
    ec.clear();
    fs::create_directories(dir, ec);
    if (ec) {
        throw std::runtime_error("os::create_dir_private: cannot create " + path_utf8(dir) +
                                 ": " + ec.message());
    }
#ifndef _WIN32
    if (!existed) {
        struct stat st {};
        if (::lstat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            (void)::chmod(dir.c_str(), 0700);
        }
    }
#else
    (void)existed;
#endif
}

void sync_file(std::FILE* fp, const fs::path& path) {
    if (!fp) throw std::runtime_error(path_utf8(path) + ": null file handle");
#ifdef _WIN32
    const int fd = ::_fileno(fp);
    if (fd < 0 || ::_commit(fd) != 0) throw std::runtime_error(path_utf8(path) + ": _commit failed");
#else
    const int fd = ::fileno(fp);
    if (fd < 0) throw std::runtime_error(path_utf8(path) + ": fsync failed");
    for (;;) {
        if (::fsync(fd) == 0) break;
        if (errno == EINTR) continue;
        throw std::runtime_error(path_utf8(path) + ": fsync failed");
    }
#endif
}

FileHandle open_readonly(const fs::path& path) {
#ifdef _WIN32
    constexpr int k_max_attempts = 16;
    DWORD err = ERROR_SUCCESS;
    for (int attempt = 0; attempt < k_max_attempts; ++attempt) {
        HANDLE h = CreateFileW(path.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
                               nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            return reinterpret_cast<FileHandle>(h);
        }
        err = GetLastError();
        if (!is_transient_win32_fs_error(err)) break;
        if (err == ERROR_ACCESS_DENIED) {
            const DWORD attrs = GetFileAttributesW(path.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
                break;
            }
        }
        if (attempt + 1 < k_max_attempts) {
            const DWORD base_ms = std::min<DWORD>(DWORD{25}, DWORD{1} << std::min(attempt, 5));
            const DWORD jitter_ms = GetCurrentThreadId() & 3u;
            Sleep(base_ms + jitter_ms);
        }
    }
    throw std::runtime_error("os::open_readonly: cannot open " + path_utf8(path) +
                             " (win32 error " + std::to_string(err) + ")");
#else
    int fd = -1;
    do {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        throw std::runtime_error("os::open_readonly: cannot open " + path_utf8(path) + ": " +
                                 std::generic_category().message(errno));
    }
    return static_cast<FileHandle>(fd);
#endif
}

FileHandle open_direct_readonly(const fs::path& path, bool& is_direct_out) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        is_direct_out = true;
        return reinterpret_cast<FileHandle>(h);
    }
    const DWORD err = GetLastError();
    if (err == ERROR_INVALID_PARAMETER) {
        is_direct_out = false;
        return open_readonly(path);
    }
    throw IoError(IoErrorClass::io_error,
                  "os::open_direct_readonly: cannot open " + path_utf8(path) + " (win32 error " +
                      std::to_string(err) + ")");
#else
    int fd = -1;
#ifdef __linux__
    do {
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd >= 0) {
        is_direct_out = true;
        return static_cast<FileHandle>(fd);
    }
    if (errno == EINVAL || errno == EOPNOTSUPP
#ifdef ENOTSUP
        || errno == ENOTSUP
#endif
    ) {
        is_direct_out = false;
        return open_readonly(path);
    }
    throw IoError(IoErrorClass::io_error, "os::open_direct_readonly: cannot open " +
                                              path_utf8(path) + ": " +
                                              std::generic_category().message(errno));
#else
    is_direct_out = false;
    return open_readonly(path);
#endif
#endif
}

std::optional<uint64_t> file_size_bytes(FileHandle handle) noexcept {
    if (handle == k_invalid_file) return std::nullopt;
#ifdef _WIN32
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(reinterpret_cast<HANDLE>(handle), &sz) || sz.QuadPart < 0) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(sz.QuadPart);
#else
    struct stat st {};
    if (::fstat(static_cast<int>(handle), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(st.st_size);
#endif
}

uint64_t FileVersion::fingerprint() const noexcept {
    const uint64_t values[]{volume, file, size_bytes, static_cast<uint64_t>(change_s),
                            static_cast<uint64_t>(change_ns), static_cast<uint64_t>(write_s),
                            static_cast<uint64_t>(write_ns)};
    return math::fnv1a64(values, sizeof(values));
}

std::optional<FileVersion> file_version(const fs::path& path) {
    const auto handle = open_readonly(path);
    const auto version = file_version(handle);
    close_file(handle);
    return version;
}

std::optional<FileVersion> file_version(FileHandle handle) noexcept {
#ifdef _WIN32
    HANDLE file = reinterpret_cast<HANDLE>(handle);
    BY_HANDLE_FILE_INFORMATION info{};
    FILE_BASIC_INFO basic{};
    if (!GetFileInformationByHandle(file, &info) || GetFileType(file) != FILE_TYPE_DISK ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        !GetFileInformationByHandleEx(file, FileBasicInfo, &basic, sizeof(basic))) {
        return std::nullopt;
    }
    constexpr int64_t k_ticks_per_s = 10000000;
    return FileVersion{info.dwVolumeSerialNumber,
                       (uint64_t{info.nFileIndexHigh} << 32) | info.nFileIndexLow,
                       (uint64_t{info.nFileSizeHigh} << 32) | info.nFileSizeLow,
                       basic.ChangeTime.QuadPart / k_ticks_per_s,
                       basic.ChangeTime.QuadPart % k_ticks_per_s * 100,
                       basic.LastWriteTime.QuadPart / k_ticks_per_s,
                       basic.LastWriteTime.QuadPart % k_ticks_per_s * 100};
#else
    struct stat st {};
    if (::fstat(static_cast<int>(handle), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return std::nullopt;
    }
#ifdef __APPLE__
    const auto changed = st.st_ctimespec;
    const auto written = st.st_mtimespec;
#else
    const auto changed = st.st_ctim;
    const auto written = st.st_mtim;
#endif
    return FileVersion{static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino),
                       static_cast<uint64_t>(st.st_size), changed.tv_sec, changed.tv_nsec,
                       written.tv_sec, written.tv_nsec};
#endif
}

void close_file(FileHandle handle) noexcept {
    if (handle == k_invalid_file) return;
#ifdef _WIN32
    (void)CloseHandle(reinterpret_cast<HANDLE>(handle));
#else
    (void)::close(static_cast<int>(handle));
#endif
}

void pread_all(FileHandle handle, uint64_t offset_bytes, std::size_t size_bytes, std::byte* dst) {
    if (size_bytes == 0) return;
    if (handle == k_invalid_file || dst == nullptr) {
        throw std::invalid_argument("os::pread_all: invalid handle or destination");
    }
#ifdef _WIN32
    void* file = reinterpret_cast<void*>(handle);
    const std::size_t done =
        detail::read_overlapped(file, "os::pread_all", "OVERLAPPED",
                                static_cast<std::size_t>(offset_bytes), dst, size_bytes,
                                size_bytes, 0, nullptr);
    if (done < size_bytes) throw std::runtime_error("os::pread_all: unexpected EOF");
#else
    const int fd = static_cast<int>(handle);
    while (size_bytes > 0) {
        const std::size_t want = std::min<std::size_t>(size_bytes, std::size_t{1} << 30);
        const ssize_t got = ::pread(fd, dst, want, static_cast<off_t>(offset_bytes));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("os::pread_all: pread failed: ") +
                                     std::generic_category().message(errno));
        }
        if (got == 0) throw std::runtime_error("os::pread_all: unexpected EOF");
        dst += got;
        offset_bytes += static_cast<uint64_t>(got);
        size_bytes -= static_cast<std::size_t>(got);
    }
#endif
}

std::size_t pread_direct(FileHandle handle, uint64_t aligned_offset_bytes,
                         std::size_t aligned_bytes, std::byte* aligned_dst) {
    if (aligned_bytes == 0) return 0;
    if (handle == k_invalid_file || aligned_dst == nullptr) {
        throw std::invalid_argument("os::pread_direct: invalid handle or destination");
    }
#ifdef _WIN32
    const auto sz = file_size_bytes(handle);
    if (!sz.has_value() || aligned_offset_bytes >= *sz) return 0;
    const std::size_t expected =
        std::min<std::size_t>(aligned_bytes, static_cast<std::size_t>(*sz - aligned_offset_bytes));
    void* file = reinterpret_cast<void*>(handle);
    bool invalid_param = false;
    const std::size_t done = detail::read_overlapped(
        file, "os::pread_direct", "NO_BUFFERING", static_cast<std::size_t>(aligned_offset_bytes),
        aligned_dst, aligned_bytes, expected, detail::k_direct_align_min_bytes, &invalid_param);
    if (invalid_param) {
        throw IoError(IoErrorClass::unsupported_direct,
                      "os::pread_direct: ReadFile NO_BUFFERING invalid parameter");
    }
    return done;
#else
    const int fd = static_cast<int>(handle);
    std::size_t total = 0;
    while (total < aligned_bytes) {
        const std::size_t want = std::min<std::size_t>(aligned_bytes - total, std::size_t{1} << 30);
        const ssize_t got =
            ::pread(fd, aligned_dst + total, want, static_cast<off_t>(aligned_offset_bytes + total));
        if (got < 0) {
            if (errno == EINTR) continue;
            const IoErrorClass cls = (errno == EINVAL || errno == EOPNOTSUPP)
                                         ? IoErrorClass::unsupported_direct
                                         : IoErrorClass::io_error;
            throw IoError(cls, std::string("os::pread_direct: pread failed: ") +
                                   std::generic_category().message(errno));
        }
        if (got == 0) break;
        total += static_cast<std::size_t>(got);
    }
    return total;
#endif
}

void sync_parent_dir(const fs::path& path) noexcept {
#ifdef _WIN32
    (void)path;
#else
    const fs::path parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
    int dir_fd = -1;
    do {
        dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    } while (dir_fd < 0 && errno == EINTR);
    if (dir_fd >= 0) {
        while (::fsync(dir_fd) != 0 && errno == EINTR) {
        }
        (void)::close(dir_fd);
    }
#endif
}

void atomic_replace(const fs::path& tmp, const fs::path& final_path,
                    bool accept_existing_on_race) {
#ifdef _WIN32
    DWORD err = ERROR_SUCCESS;
#if defined(FILE_RENAME_FLAG_POSIX_SEMANTICS) && defined(FILE_RENAME_FLAG_REPLACE_IF_EXISTS)
    auto try_posix_rename = [&]() -> bool {
        std::error_code abs_ec;
        const fs::path abs_dst = fs::absolute(final_path, abs_ec);
        const std::wstring dst = (abs_ec ? final_path : abs_dst).wstring();
        if (dst.empty()) return false;
        const std::size_t name_bytes = dst.size() * sizeof(wchar_t);
        const std::size_t buf_bytes =
            offsetof(FILE_RENAME_INFO, FileName) + name_bytes + sizeof(wchar_t);
        const std::size_t words =
            (buf_bytes + sizeof(std::uintptr_t) - 1) / sizeof(std::uintptr_t);
        std::vector<std::uintptr_t> buf(words, 0);
        HANDLE h = ::CreateFileW(tmp.c_str(), DELETE | GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            h = ::CreateFileW(tmp.c_str(), DELETE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
            if (h == INVALID_HANDLE_VALUE) return false;
        }
        auto* info = reinterpret_cast<FILE_RENAME_INFO*>(buf.data());
        info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
        info->RootDirectory = nullptr;
        info->FileNameLength = static_cast<DWORD>(name_bytes);
        std::memcpy(info->FileName, dst.data(), name_bytes);
        const BOOL ok = ::SetFileInformationByHandle(h, FileRenameInfoEx, info,
                                                     static_cast<DWORD>(buf_bytes));
        if (ok) (void)::FlushFileBuffers(h);
        (void)::CloseHandle(h);
        return ok != 0;
    };
#endif
    constexpr int k_max_attempts = 16;
    for (int attempt = 0; attempt < k_max_attempts; ++attempt) {
#if defined(FILE_RENAME_FLAG_POSIX_SEMANTICS) && defined(FILE_RENAME_FLAG_REPLACE_IF_EXISTS)
        if (try_posix_rename()) {
            sync_parent_dir(final_path);
            return;
        }
#endif
        if (::MoveFileExW(tmp.c_str(), final_path.c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            sync_parent_dir(final_path);
            return;
        }
        err = ::GetLastError();
        if (!is_transient_win32_fs_error(err) && err != ERROR_ALREADY_EXISTS) break;
        if (attempt + 1 < k_max_attempts) {
            const DWORD base_ms = std::min<DWORD>(DWORD{30}, DWORD{2} << std::min(attempt, 4));
            const DWORD jitter_ms = ::GetCurrentThreadId() & 3u;
            ::Sleep(base_ms + jitter_ms);
        }
    }
    std::error_code ec;
    const bool race_err = is_transient_win32_fs_error(err) || err == ERROR_ALREADY_EXISTS;
    if (accept_existing_on_race && race_err && fs::is_regular_file(final_path, ec) &&
        fs::file_size(final_path, ec) >= 8 && !ec) {
        fs::remove(tmp, ec);
        return;
    }
    throw std::runtime_error(path_utf8(tmp) + ": MoveFileExW failed (win32 error " +
                             std::to_string(err) + ")");
#else
    (void)accept_existing_on_race;
    std::error_code ec;
    fs::rename(tmp, final_path, ec);
    if (ec) throw std::runtime_error(path_utf8(tmp) + ": rename failed: " + ec.message());
    sync_parent_dir(final_path);
#endif
}

fs::path unique_temp_path(const fs::path& target) {
    static std::atomic<uint64_t> seq{0};
    thread_local std::mt19937_64 rng{[] {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    }()};
    const uint64_t tag = seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t nonce = rng();
    fs::path out = target;
    out += ".tmp." + std::to_string(process_id()) + "." + std::to_string(tag) + "." +
           hex_u64(nonce);
    return out;
}

DirLock::~DirLock() noexcept { unlock(); }

DirLock::DirLock(DirLock&& other) noexcept
#ifdef _WIN32
    : handle_(std::exchange(other.handle_, nullptr)) {}
#else
    : fd_(std::exchange(other.fd_, -1)) {}
#endif

DirLock& DirLock::operator=(DirLock&& other) noexcept {
    if (this != &other) {
        unlock();
#ifdef _WIN32
        handle_ = std::exchange(other.handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
    }
    return *this;
}

bool DirLock::is_locked() const noexcept {
#ifdef _WIN32
    return handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
}

void DirLock::unlock() noexcept {
#ifdef _WIN32
    if (handle_ != nullptr) {
        OVERLAPPED ov{};
        (void)UnlockFileEx(static_cast<HANDLE>(handle_), 0, 1, 0, &ov);
        (void)CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        (void)::flock(fd_, LOCK_UN);
        (void)::close(fd_);
        fd_ = -1;
    }
#endif
}

std::optional<DirLock> DirLock::acquire(const fs::path& dir, bool blocking) {
    if (dir.empty()) throw std::invalid_argument("os::DirLock: directory path is empty");
#ifdef _WIN32
    const fs::path lock_path = dir / ".seppia.lock";
    HANDLE h = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("os::DirLock: CreateFileW failed for " + path_utf8(lock_path) +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    OVERLAPPED ov{};
    const DWORD flags =
        LOCKFILE_EXCLUSIVE_LOCK | (blocking ? DWORD{0} : LOCKFILE_FAIL_IMMEDIATELY);
    if (LockFileEx(h, flags, 0, 1, 0, &ov)) {
        return DirLock(static_cast<void*>(h));
    }
    const DWORD err = GetLastError();
    (void)CloseHandle(h);
    if (!blocking && (err == ERROR_LOCK_VIOLATION || err == ERROR_IO_PENDING)) return std::nullopt;
    throw std::runtime_error("os::DirLock: LockFileEx failed for " + path_utf8(lock_path) +
                             " (win32 error " + std::to_string(err) + ")");
#else
    int fd = -1;
    do {
        fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        throw std::runtime_error("os::DirLock: cannot open directory " + path_utf8(dir) + ": " +
                                 std::generic_category().message(errno));
    }
    const int op = blocking ? LOCK_EX : (LOCK_EX | LOCK_NB);
    for (;;) {
        if (::flock(fd, op) == 0) return DirLock(fd);
        if (errno == EINTR) continue;
        const int err = errno;
        (void)::close(fd);
        if (!blocking && (err == EWOULDBLOCK || err == EAGAIN)) return std::nullopt;
        throw std::runtime_error("os::DirLock: flock failed on " + path_utf8(dir) + ": " +
                                 std::generic_category().message(err));
    }
#endif
}

DirLock DirLock::lock_exclusive(const fs::path& dir) {
    auto lk = acquire(dir, true);
    if (!lk.has_value()) throw std::runtime_error("os::DirLock: failed to acquire lock");
    return std::move(*lk);
}

std::optional<DirLock> DirLock::try_lock_exclusive(const fs::path& dir) {
    return acquire(dir, false);
}

}  // namespace seppia::os
