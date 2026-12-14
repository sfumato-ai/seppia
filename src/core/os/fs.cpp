#include "core/os.h"

#include "core/math.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) && defined(O_DIRECT)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_direct_align_min_bytes = 4096;
constexpr std::size_t k_direct_batch_max_ops = 64;

#ifdef _WIN32
constexpr std::size_t k_cached_probe_min_bytes = std::size_t{256} << 10;
constexpr std::size_t k_max_win_read_bytes = std::size_t{64} << 20;

struct WinBatchEvents {
    std::array<HANDLE, k_direct_batch_max_ops> handles{};

    ~WinBatchEvents() noexcept {
        for (HANDLE ev : handles) {
            if (ev) CloseHandle(ev);
        }
    }

    bool ensure(std::size_t count) noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            if (!handles[i]) {
                handles[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!handles[i]) return false;
            }
        }
        return true;
    }
};

HANDLE thread_overlapped_event() {
    struct ThreadEvent {
        HANDLE handle = nullptr;
        ~ThreadEvent() noexcept {
            if (handle) CloseHandle(handle);
        }
    };
    thread_local ThreadEvent ev{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    if (!ev.handle) ev.handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    return ev.handle;
}

std::size_t read_overlapped(HANDLE h, const std::string& label, const char* tag,
                            std::size_t offset_bytes, void* dst, std::size_t req_bytes,
                            std::size_t expected_bytes, std::size_t align,
                            bool* invalid_param_out) {
    HANDLE ev = thread_overlapped_event();
    if (!ev) throw std::runtime_error(label + ": CreateEventW failed");
    std::size_t done = 0;
    while (done < expected_bytes) {
        const std::size_t req = std::min(req_bytes - done, k_max_win_read_bytes);
        ResetEvent(ev);
        OVERLAPPED ov{};
        const std::uint64_t pos = static_cast<std::uint64_t>(offset_bytes + done);
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ov.hEvent = ev;
        DWORD got = 0;
        // Win32 async OVERLAPPED: lpNumberOfBytesRead must be nullptr (UB on pending I/O).
        const BOOL ok = ReadFile(h, static_cast<std::byte*>(dst) + done, static_cast<DWORD>(req),
                                 nullptr, &ov);
        DWORD err = ok ? ERROR_SUCCESS : GetLastError();
        if (ok || err == ERROR_IO_PENDING) {
            err = GetOverlappedResult(h, &ov, &got, TRUE) ? ERROR_SUCCESS : GetLastError();
        }
        if (err != ERROR_SUCCESS) {
            if (err == ERROR_HANDLE_EOF && done + got >= expected_bytes) {
                done += got;
                break;
            }
            if (err == ERROR_INVALID_PARAMETER && invalid_param_out) {
                *invalid_param_out = true;
                return done;
            }
            throw std::runtime_error(label + ": ReadFile " + tag + " failed (win32 error " +
                                     std::to_string(err) + ")");
        }
        if (got == 0) throw std::runtime_error(label + ": unexpected short read in " + tag);
        done += got;
        if (align > 0 && done < expected_bytes && (done & (align - 1)) != 0) return done;
    }
    return done;
}
#elif defined(__linux__) && defined(O_DIRECT) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
std::atomic<bool> g_uring_disabled{false};

template <class T>
T* ring_ptr(void* base, uint32_t off_bytes) noexcept {
    return reinterpret_cast<T*>(static_cast<std::byte*>(base) + off_bytes);
}

struct DirectUring {
    int ring_fd = -1;
    void* sq_ring = nullptr;
    std::size_t sq_ring_bytes = 0;
    void* cq_ring = nullptr;
    std::size_t cq_ring_bytes = 0;
    struct io_uring_sqe* sqes = nullptr;
    std::size_t sqes_bytes = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_ring_mask = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_ring_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    uint32_t max_batch = 0;
    bool attempted = false;

    DirectUring() noexcept = default;
    ~DirectUring() noexcept { close(); }
    DirectUring(const DirectUring&) = delete;
    DirectUring& operator=(const DirectUring&) = delete;

    void close() noexcept {
        if (sqes != nullptr) {
            ::munmap(sqes, sqes_bytes);
            sqes = nullptr;
        }
        if (cq_ring != nullptr && cq_ring != sq_ring) {
            ::munmap(cq_ring, cq_ring_bytes);
        }
        cq_ring = nullptr;
        if (sq_ring != nullptr) {
            ::munmap(sq_ring, sq_ring_bytes);
            sq_ring = nullptr;
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
            ring_fd = -1;
        }
        sq_head = nullptr;
        sq_tail = nullptr;
        sq_ring_mask = nullptr;
        sq_array = nullptr;
        cq_head = nullptr;
        cq_tail = nullptr;
        cq_ring_mask = nullptr;
        cqes = nullptr;
        sq_ring_bytes = 0;
        cq_ring_bytes = 0;
        sqes_bytes = 0;
        max_batch = 0;
    }

    bool ensure_open() noexcept {
        if (ring_fd >= 0) return true;
        if (attempted || g_uring_disabled.load(std::memory_order_acquire)) return false;
        attempted = true;

        struct io_uring_params params{};
        const long fd = ::syscall(__NR_io_uring_setup,
                                  static_cast<unsigned int>(k_direct_batch_max_ops), &params);
        if (fd < 0) {
            if (errno == ENOSYS || errno == EPERM || errno == EACCES) {
                g_uring_disabled.store(true, std::memory_order_release);
            }
            return false;
        }
        if (params.sq_entries == 0 || params.cq_entries == 0) {
            ::close(static_cast<int>(fd));
            return false;
        }
        ring_fd = static_cast<int>(fd);

        sq_ring_bytes = static_cast<std::size_t>(params.sq_off.array) +
                        static_cast<std::size_t>(params.sq_entries) * sizeof(uint32_t);
        cq_ring_bytes = static_cast<std::size_t>(params.cq_off.cqes) +
                        static_cast<std::size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);
        const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap) {
            sq_ring_bytes = std::max(sq_ring_bytes, cq_ring_bytes);
            cq_ring_bytes = sq_ring_bytes;
        }
        sq_ring = ::mmap(nullptr, sq_ring_bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) {
            sq_ring = nullptr;
            close();
            return false;
        }
        if (single_mmap) {
            cq_ring = sq_ring;
        } else {
            cq_ring = ::mmap(nullptr, cq_ring_bytes, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                cq_ring = nullptr;
                close();
                return false;
            }
        }
        sqes_bytes = static_cast<std::size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
        void* sqe_map = ::mmap(nullptr, sqes_bytes, PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            close();
            return false;
        }
        sqes = static_cast<struct io_uring_sqe*>(sqe_map);
        sq_head = ring_ptr<uint32_t>(sq_ring, params.sq_off.head);
        sq_tail = ring_ptr<uint32_t>(sq_ring, params.sq_off.tail);
        sq_ring_mask = ring_ptr<uint32_t>(sq_ring, params.sq_off.ring_mask);
        sq_array = ring_ptr<uint32_t>(sq_ring, params.sq_off.array);
        cq_head = ring_ptr<uint32_t>(cq_ring, params.cq_off.head);
        cq_tail = ring_ptr<uint32_t>(cq_ring, params.cq_off.tail);
        cq_ring_mask = ring_ptr<uint32_t>(cq_ring, params.cq_off.ring_mask);
        cqes = ring_ptr<struct io_uring_cqe>(cq_ring, params.cq_off.cqes);
        max_batch = std::min(params.sq_entries, params.cq_entries);
        return true;
    }

    bool submit_chunk(int fd, std::size_t file_size, std::span<const DirectReadOp> batch,
                      std::span<bool> ok_out) noexcept {
        const uint32_t count = static_cast<uint32_t>(batch.size());
        const uint32_t sq_mask = *sq_ring_mask;
        const uint32_t cq_mask = *cq_ring_mask;
        uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t idx = tail & sq_mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_READ;
            sqe.fd = fd;
            sqe.off = static_cast<uint64_t>(batch[i].aligned_offset_bytes);
            sqe.addr = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(batch[i].aligned_dst));
            sqe.len = static_cast<uint32_t>(batch[i].aligned_bytes);
            sqe.user_data = static_cast<uint64_t>(i);
            sq_array[idx] = idx;
            ok_out[i] = false;
            ++tail;
        }
        // Release barrier publishes SQEs and sq_array before kernel reads sq_tail.
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

        uint32_t to_submit = count;
        uint32_t completed = 0;
        int transient_retries = 0;
        while (completed < count) {
            const uint32_t min_complete = count - completed;
            const long ret = ::syscall(__NR_io_uring_enter, static_cast<unsigned int>(ring_fd),
                                       to_submit, min_complete,
                                       static_cast<unsigned int>(IORING_ENTER_GETEVENTS), nullptr,
                                       std::size_t{0});
            const int err = ret < 0 ? errno : 0;
            if (ret < 0 && err != EINTR && err != EAGAIN && err != EBUSY) {
                close();
                return false;
            }
            const uint32_t sq_h = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            to_submit = tail - sq_h;

            uint32_t c_head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            // Acquire barrier pairs with kernel CQE writes before reading cqes.
            const uint32_t c_tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            const uint32_t prev_completed = completed;
            while (c_head != c_tail) {
                const struct io_uring_cqe& cqe = cqes[c_head & cq_mask];
                const uint64_t ud = cqe.user_data;
                if (ud < count) {
                    const std::size_t expected = std::min(
                        batch[ud].aligned_bytes, file_size - batch[ud].aligned_offset_bytes);
                    if (cqe.res >= 0 && static_cast<std::size_t>(cqe.res) >= expected) {
                        ok_out[ud] = true;
                    }
                }
                ++c_head;
                ++completed;
            }
            __atomic_store_n(cq_head, c_head, __ATOMIC_RELEASE);

            if (ret >= 0 || completed > prev_completed) {
                transient_retries = 0;
            } else if (err != EINTR && ++transient_retries > 64) {
                close();
                return false;
            }
        }
        return true;
    }
};
#endif

void advise_willneed_ptr(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
    struct WinMemRange {
        PVOID virtual_address;
        SIZE_T number_of_bytes;
    };
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, WinMemRange*, ULONG);
    static const PrefetchFn prefetch_vm = []() noexcept -> PrefetchFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory"))
                   : nullptr;
    }();
    if (prefetch_vm) {
        WinMemRange entry{const_cast<std::byte*>(ptr), bytes};
        (void)prefetch_vm(GetCurrentProcess(), 1, &entry, 0);
    }
#else
    const std::size_t pg = page_size_bytes();
    const auto raw = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t aligned = raw & ~(static_cast<std::uintptr_t>(pg) - 1u);
    const std::size_t len = bytes + static_cast<std::size_t>(raw - aligned);
    (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
#endif
}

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

}  // namespace

struct MappedFile::DirectState {
    std::once_flag open_once;
    std::atomic<std::size_t> align_bytes{0};
#ifdef _WIN32
    std::once_flag cached_open_once;
    void* direct_handle = nullptr;
    void* cached_handle = nullptr;
    std::once_flag cache_once;
    bool warm_cached = false;
#else
    int direct_fd = -1;
#ifdef __linux__
    std::once_flag cached_open_once;
    std::atomic<int> cached_fd{-1};
    std::once_flag cache_fit_once;
    bool cold_use_cached = false;
#endif
#endif
    ~DirectState() noexcept {
#ifdef _WIN32
        if (direct_handle && direct_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(direct_handle));
        }
        if (cached_handle && cached_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(cached_handle));
        }
#else
        if (direct_fd >= 0) ::close(direct_fd);
#ifdef __linux__
        const int cfd = cached_fd.load(std::memory_order_acquire);
        if (cfd >= 0) ::close(cfd);
#endif
#endif
    }
};

MappedFile::MappedFile() noexcept = default;

MappedFile::MappedFile(const fs::path& path) : path_(path) {
    auto direct = std::make_unique<DirectState>();
#ifdef _WIN32
    HANDLE file =
        CreateFileW(path.c_str(), GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(path_utf8(path) + ": cannot open (win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(file, &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        GetFileType(file) != FILE_TYPE_DISK) {
        CloseHandle(file);
        throw std::runtime_error(path_utf8(path) + ": not a regular file");
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        throw std::runtime_error(path_utf8(path) + ": cannot stat (win32 error " +
                                 std::to_string(err) + ")");
    }
    size_ = static_cast<std::size_t>(li.QuadPart);
    if (size_ == 0) {
        CloseHandle(file);
        return;
    }
    HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        size_ = 0;
        throw std::runtime_error(path_utf8(path) + ": CreateFileMappingW failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        const DWORD err = GetLastError();
        CloseHandle(map);
        CloseHandle(file);
        size_ = 0;
        throw std::runtime_error(path_utf8(path) + ": MapViewOfFile failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    data_ = static_cast<const std::byte*>(view);
    file_handle_ = file;
    map_handle_ = map;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(path_utf8(path) + ": cannot open: " +
                                 std::generic_category().message(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(path_utf8(path) + ": cannot stat: " +
                                 std::generic_category().message(err));
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error(path_utf8(path) + ": not a regular file");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ == 0) {
        ::close(fd);
        return;
    }
    void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);
    if (view == MAP_FAILED) {
        size_ = 0;
        throw std::runtime_error(path_utf8(path) + ": mmap failed: " +
                                 std::generic_category().message(err));
    }
    data_ = static_cast<const std::byte*>(view);
#endif
    direct_ = std::move(direct);
}

MappedFile::~MappedFile() noexcept { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr)),
#endif
      direct_(std::move(other.direct_)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        map_handle_ = std::exchange(other.map_handle_, nullptr);
#endif
        direct_ = std::move(other.direct_);
    }
    return *this;
}

void MappedFile::close() noexcept {
    direct_.reset();
#ifdef _WIN32
    if (data_ != nullptr) {
        (void)UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (map_handle_ != nullptr) {
        (void)CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        (void)CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr) {
        ::munmap(const_cast<std::byte*>(data_), size_);
        data_ = nullptr;
    }
#endif
    size_ = 0;
    path_.clear();
}

void MappedFile::advise_sequential() const noexcept {
#ifndef _WIN32
    if (data_ != nullptr && size_ > 0) {
        ::madvise(const_cast<std::byte*>(data_), size_, MADV_SEQUENTIAL);
    }
#endif
}

void MappedFile::advise_random(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
    (void)offset;
    (void)bytes;
#else
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t pg = page_size_bytes();
    const std::size_t begin = offset & ~(pg - 1u);
    const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
    if (begin < end) {
        (void)::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_RANDOM);
    }
#endif
}

void MappedFile::advise_willneed(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t len = (bytes == 0 || bytes > size_ - offset) ? (size_ - offset) : bytes;
    advise_willneed_ptr(data_ + offset, len);
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
    if (offset == 0 && bytes == 0) trim_working_set(std::size_t{256} << 20);
#else
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t pg = page_size_bytes();
    const std::size_t begin = math::align_up(offset, pg);
    const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
    if (begin < end) {
        ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
#ifdef __linux__
        if (direct_ && !path_.empty()) {
            const int existing = direct_->cached_fd.load(std::memory_order_acquire);
            if (existing >= 0) {
                (void)::posix_fadvise(existing, static_cast<off_t>(begin),
                                      static_cast<off_t>(end - begin), POSIX_FADV_DONTNEED);
            } else {
                const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd >= 0) {
                    (void)::posix_fadvise(fd, static_cast<off_t>(begin),
                                          static_cast<off_t>(end - begin), POSIX_FADV_DONTNEED);
                    ::close(fd);
                }
            }
        }
#endif
    }
#endif
}

void MappedFile::advise_dontneed_range(const std::byte* ptr, std::size_t bytes) const noexcept {
    if (size_ == 0) return;
    if (ptr == nullptr) {
        advise_dontneed();
        return;
    }
    if (ptr < data_ || ptr >= data_ + size_) return;
    advise_dontneed(static_cast<std::size_t>(ptr - data_), bytes);
}

std::size_t MappedFile::resident_bytes(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return 0;
    const std::size_t len = (bytes == 0 || bytes > size_ - offset) ? (size_ - offset) : bytes;
#if defined(__linux__) || defined(__APPLE__)
    const std::size_t pg = page_size_bytes();
    const std::size_t first_pg = offset / pg;
    const std::size_t last_pg = (offset + len - 1) / pg;
    const std::size_t total_pgs = last_pg - first_pg + 1;
    constexpr std::size_t k_batch = 1024;
#ifdef __linux__
    unsigned char vec[k_batch];
#else
    char vec[k_batch];
#endif
    std::size_t resident_pgs = 0;
    for (std::size_t p = 0; p < total_pgs; p += k_batch) {
        const std::size_t n = std::min(k_batch, total_pgs - p);
        if (::mincore(const_cast<std::byte*>(data_) + (first_pg + p) * pg, n * pg, vec) != 0) {
            break;
        }
        for (std::size_t i = 0; i < n; ++i) {
            resident_pgs += static_cast<std::size_t>(vec[i] & 1u);
        }
    }
    return std::min(resident_pgs * pg, len);
#else
    (void)len;
    return 0;
#endif
}

std::optional<std::size_t> MappedFile::offset_of(const void* ptr,
                                                 std::size_t bytes) const noexcept {
    if (!data_ || size_ == 0 || !ptr) return std::nullopt;
    const auto base = reinterpret_cast<std::uintptr_t>(data_);
    const auto p = reinterpret_cast<std::uintptr_t>(ptr);
    if (p < base) return std::nullopt;
    const std::size_t off = static_cast<std::size_t>(p - base);
    if (off > size_ || bytes > size_ - off) return std::nullopt;
    return off;
}

bool MappedFile::is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept {
    if (!data_ || size_ == 0 || offset_bytes >= size_) return false;
#ifdef _WIN32
    (void)offset_bytes;
    (void)bytes;
    if (!direct_) return false;
    if (size_ < k_cached_probe_min_bytes) return true;
    std::call_once(direct_->cache_once, [&] {
        try {
            const std::size_t probe_off = size_ / 2;
            const std::size_t probe_bytes =
                std::min<std::size_t>(std::size_t{1} << 20, size_ - probe_off);
            std::vector<std::byte> scratch(probe_bytes);
            const auto t0 = std::chrono::steady_clock::now();
            std::memcpy(scratch.data(), data_ + probe_off, probe_bytes);
            volatile std::uint64_t sink = 0;
            std::uint64_t acc = 0;
            for (std::size_t i = 0; i < probe_bytes; i += 4096) {
                acc ^= static_cast<std::uint64_t>(scratch[i]);
            }
            sink = acc;
            (void)sink;
            const auto elapsed_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
            direct_->warm_cached = elapsed_ns * (std::size_t{1} << 20) < 250000ULL * probe_bytes;
        } catch (...) {
            direct_->warm_cached = false;
        }
    });
    return direct_->warm_cached;
#elif defined(__linux__)
    const std::size_t len =
        (bytes == 0 || bytes > size_ - offset_bytes) ? (size_ - offset_bytes) : bytes;
    const std::size_t pg = page_size_bytes();
    const std::size_t first_pg = offset_bytes / pg;
    const std::size_t last_pg = (offset_bytes + len - 1) / pg;
    const std::size_t total_pgs = last_pg - first_pg + 1;
    constexpr std::size_t k_samples = 16;
    if (total_pgs <= k_samples) {
        unsigned char vec[k_samples] = {};
        if (::mincore(const_cast<std::byte*>(data_) + first_pg * pg, total_pgs * pg, vec) != 0) {
            return true;
        }
        std::size_t resident = 0;
        for (std::size_t i = 0; i < total_pgs; ++i) resident += (vec[i] & 1u);
        return resident * 2 >= total_pgs;
    }
    std::size_t resident = 0;
    for (std::size_t i = 0; i < k_samples; ++i) {
        const std::size_t p = first_pg + (i * (total_pgs - 1)) / (k_samples - 1);
        unsigned char v = 0;
        if (::mincore(const_cast<std::byte*>(data_) + p * pg, pg, &v) != 0) return true;
        resident += (v & 1u);
    }
    return resident * 2 >= k_samples;
#else
    (void)offset_bytes;
    (void)bytes;
    return true;
#endif
}

std::size_t MappedFile::direct_align_bytes() const noexcept {
    if (!direct_ || size_ == 0 || path_.empty()) return 0;
    std::call_once(direct_->open_once, [&] {
#ifdef _WIN32
        HANDLE h = CreateFileW(path_.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                               nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            std::size_t align = k_direct_align_min_bytes;
            FILE_STORAGE_INFO storage{};
            if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)) &&
                storage.LogicalBytesPerSector > align) {
                const std::size_t sector = static_cast<std::size_t>(storage.LogicalBytesPerSector);
                if (math::is_pow2(sector)) align = sector;
            }
            direct_->direct_handle = h;
            direct_->align_bytes.store(align, std::memory_order_release);
        }
#elif defined(O_DIRECT)
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd >= 0) {
            direct_->direct_fd = fd;
            direct_->align_bytes.store(k_direct_align_min_bytes, std::memory_order_release);
        }
#endif
    });
    return direct_->align_bytes.load(std::memory_order_acquire);
}

void MappedFile::read_direct(std::size_t aligned_offset_bytes, void* aligned_dst,
                             std::size_t aligned_bytes) const {
    if (aligned_bytes == 0) return;
    if (!aligned_dst) throw std::invalid_argument("MappedFile::read_direct: null dst");
    if (!data_ || size_ == 0 || aligned_offset_bytes >= size_) {
        throw std::out_of_range("MappedFile::read_direct: offset past end");
    }

    const std::size_t expected = std::min(aligned_bytes, size_ - aligned_offset_bytes);
    auto fallback_copy = [&](std::size_t done) {
        if (done < expected) {
            copy_stream(static_cast<std::byte*>(aligned_dst) + done,
                        data_ + aligned_offset_bytes + done, expected - done);
        }
    };

    const std::size_t align = direct_align_bytes();
    if (align == 0 || (aligned_offset_bytes & (align - 1)) != 0 ||
        (aligned_bytes & (align - 1)) != 0 ||
        (reinterpret_cast<std::uintptr_t>(aligned_dst) & (align - 1)) != 0) {
        fallback_copy(0);
        return;
    }

#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(direct_->direct_handle);
    if (!h || h == INVALID_HANDLE_VALUE) {
        fallback_copy(0);
        return;
    }
    bool invalid_param = false;
    const std::size_t done =
        read_overlapped(h, path_utf8(path_), "NO_BUFFERING", aligned_offset_bytes, aligned_dst,
                        aligned_bytes, expected, align, &invalid_param);
    if (invalid_param) direct_->align_bytes.store(0, std::memory_order_release);
    if (invalid_param || done < expected) fallback_copy(done);
#else
    const int fd = direct_->direct_fd;
    if (fd < 0) {
        fallback_copy(0);
        return;
    }
    const std::size_t max_req = std::size_t{0x7ffff000ULL} & ~(align - 1);
    std::size_t done = 0;
    while (done < expected) {
        const std::size_t req = std::min(aligned_bytes - done, max_req);
        const ssize_t n = ::pread(fd, static_cast<std::byte*>(aligned_dst) + done, req,
                                  static_cast<off_t>(aligned_offset_bytes + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            if (done < expected && (done & (align - 1)) != 0) {
                fallback_copy(done);
                return;
            }
            continue;
        }
        if (n == 0) throw std::runtime_error(path_utf8(path_) + ": unexpected EOF in read_direct");
        if (errno == EINTR) continue;
        if (errno == EINVAL) {
            direct_->align_bytes.store(0, std::memory_order_release);
            fallback_copy(done);
            return;
        }
        throw std::runtime_error(path_utf8(path_) + ": pread O_DIRECT failed: " +
                                 std::generic_category().message(errno));
    }
#endif
}

void MappedFile::read_direct_batch(std::span<const DirectReadOp> ops) const {
    if (ops.empty()) return;
    if (ops.size() == 1) {
        read_direct(ops[0].aligned_offset_bytes, ops[0].aligned_dst, ops[0].aligned_bytes);
        return;
    }
    for (const DirectReadOp& op : ops) {
        if (op.aligned_bytes == 0) continue;
        if (!op.aligned_dst) throw std::invalid_argument("MappedFile::read_direct_batch: null dst");
        if (!data_ || size_ == 0 || op.aligned_offset_bytes >= size_) {
            throw std::out_of_range("MappedFile::read_direct_batch: offset past end");
        }
    }

    auto fallback_range = [&](std::size_t begin_idx) {
        for (std::size_t i = begin_idx; i < ops.size(); ++i) {
            read_direct(ops[i].aligned_offset_bytes, ops[i].aligned_dst, ops[i].aligned_bytes);
        }
    };

    const std::size_t align = direct_align_bytes();
    if (align == 0) {
        fallback_range(0);
        return;
    }

    auto is_aligned_op = [align](const DirectReadOp& op, std::size_t max_bytes) noexcept {
        return op.aligned_bytes > 0 && op.aligned_bytes <= max_bytes &&
               (op.aligned_offset_bytes & (align - 1)) == 0 &&
               (op.aligned_bytes & (align - 1)) == 0 &&
               (reinterpret_cast<std::uintptr_t>(op.aligned_dst) & (align - 1)) == 0;
    };

#ifdef _WIN32
    static_assert(k_direct_batch_max_ops <= MAXIMUM_WAIT_OBJECTS);
    HANDLE h = static_cast<HANDLE>(direct_->direct_handle);
    if (!h || h == INVALID_HANDLE_VALUE) {
        fallback_range(0);
        return;
    }
    thread_local WinBatchEvents events;
    const std::size_t chunk_cap = std::min<std::size_t>(k_direct_batch_max_ops, ops.size());
    if (!events.ensure(chunk_cap)) {
        fallback_range(0);
        return;
    }
    for (std::size_t base = 0; base < ops.size(); base += k_direct_batch_max_ops) {
        const std::size_t n = std::min<std::size_t>(k_direct_batch_max_ops, ops.size() - base);
        std::array<OVERLAPPED, k_direct_batch_max_ops> ovs{};
        std::array<HANDLE, k_direct_batch_max_ops> wait_handles{};
        std::array<std::size_t, k_direct_batch_max_ops> pending_slot{};
        std::array<bool, k_direct_batch_max_ops> ok_mask{};
        std::size_t pending = 0;

        for (std::size_t i = 0; i < n; ++i) {
            const DirectReadOp& op = ops[base + i];
            if (op.aligned_bytes == 0) {
                ok_mask[i] = true;
                continue;
            }
            if (!is_aligned_op(op, k_max_win_read_bytes)) continue;
            HANDLE ev = events.handles[i];
            if (!ResetEvent(ev)) continue;
            const std::uint64_t pos = static_cast<std::uint64_t>(op.aligned_offset_bytes);
            ovs[i].Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
            ovs[i].OffsetHigh = static_cast<DWORD>(pos >> 32);
            ovs[i].hEvent = ev;
            // Win32 async OVERLAPPED: lpNumberOfBytesRead must be nullptr (UB on pending I/O).
            const BOOL ok = ReadFile(h, op.aligned_dst, static_cast<DWORD>(op.aligned_bytes),
                                     nullptr, &ovs[i]);
            const DWORD err = ok ? ERROR_SUCCESS : GetLastError();
            if (ok || err == ERROR_IO_PENDING) {
                wait_handles[pending] = ev;
                pending_slot[pending] = i;
                ++pending;
            }
        }
        if (pending > 0) {
            const DWORD wait_rc = WaitForMultipleObjects(static_cast<DWORD>(pending),
                                                         wait_handles.data(), TRUE, INFINITE);
            if (wait_rc == WAIT_FAILED) {
                for (std::size_t p = 0; p < pending; ++p) {
                    (void)CancelIoEx(h, &ovs[pending_slot[p]]);
                }
            }
            for (std::size_t p = 0; p < pending; ++p) {
                const std::size_t slot = pending_slot[p];
                const DirectReadOp& op = ops[base + slot];
                const std::size_t expected =
                    std::min(op.aligned_bytes, size_ - op.aligned_offset_bytes);
                DWORD got = 0;
                const BOOL res = GetOverlappedResult(h, &ovs[slot], &got, TRUE);
                const DWORD err = res ? ERROR_SUCCESS : GetLastError();
                if ((err == ERROR_SUCCESS || err == ERROR_HANDLE_EOF) &&
                    static_cast<std::size_t>(got) >= expected) {
                    ok_mask[slot] = true;
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (!ok_mask[i]) {
                read_direct(ops[base + i].aligned_offset_bytes, ops[base + i].aligned_dst,
                            ops[base + i].aligned_bytes);
            }
        }
    }
#elif defined(__linux__) && defined(O_DIRECT) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
    const int fd = direct_->direct_fd;
    if (fd < 0) {
        fallback_range(0);
        return;
    }
    thread_local DirectUring uring;
    if (!uring.ensure_open()) {
        fallback_range(0);
        return;
    }
    const std::size_t max_req = std::size_t{0x7ffff000ULL} & ~(align - 1);
    const std::size_t max_chunk = std::min<std::size_t>(k_direct_batch_max_ops, uring.max_batch);
    std::array<DirectReadOp, k_direct_batch_max_ops> chunk{};
    std::array<bool, k_direct_batch_max_ops> ok_mask{};

    std::size_t idx = 0;
    while (idx < ops.size()) {
        std::size_t n_chunk = 0;
        while (idx < ops.size() && n_chunk < max_chunk) {
            const DirectReadOp& op = ops[idx++];
            if (op.aligned_bytes == 0) continue;
            if (!is_aligned_op(op, max_req)) {
                read_direct(op.aligned_offset_bytes, op.aligned_dst, op.aligned_bytes);
                continue;
            }
            chunk[n_chunk++] = op;
        }
        if (n_chunk == 0) continue;
        if (!uring.submit_chunk(fd, size_, std::span<const DirectReadOp>(chunk.data(), n_chunk),
                                std::span<bool>(ok_mask.data(), n_chunk))) {
            for (std::size_t k = 0; k < n_chunk; ++k) {
                read_direct(chunk[k].aligned_offset_bytes, chunk[k].aligned_dst,
                            chunk[k].aligned_bytes);
            }
            fallback_range(idx);
            return;
        }
        for (std::size_t k = 0; k < n_chunk; ++k) {
            if (!ok_mask[k]) {
                read_direct(chunk[k].aligned_offset_bytes, chunk[k].aligned_dst,
                            chunk[k].aligned_bytes);
            }
        }
    }
#else
    (void)is_aligned_op;
    fallback_range(0);
#endif
}

bool MappedFile::prefers_file_backed_tail(std::size_t need_bytes) noexcept {
#ifdef _WIN32
    (void)need_bytes;
    return true;
#else
    const HostMemInfo mem = host_mem_info();
    if (mem.total_bytes == 0) return false;
    const std::size_t reserve = std::min(
        mem.total_bytes / 4,
        std::clamp(mem.total_bytes / 8, std::size_t{512} << 20, std::size_t{4} << 30));
    const std::size_t avail = mem.effective_available_bytes();
    return avail <= reserve || need_bytes > avail - reserve;
#endif
}

bool MappedFile::prefers_cached_read() const noexcept {
#if defined(_WIN32) || defined(__linux__)
    return direct_ && size_ > 0 && !path_.empty();
#else
    return false;
#endif
}

bool MappedFile::prefers_cached_read_cold() const noexcept {
#ifdef __linux__
    if (!direct_ || size_ == 0 || path_.empty()) return false;
    std::call_once(direct_->cache_fit_once, [&] {
        const HostMemInfo mem = host_mem_info();
        if (mem.total_bytes == 0) {
            direct_->cold_use_cached = false;
            return;
        }
        const std::size_t headroom =
            std::clamp(mem.total_bytes / 8, std::size_t{2} << 30, std::size_t{8} << 30);
        const std::size_t avail = mem.effective_available_bytes();
        direct_->cold_use_cached = avail > headroom && size_ <= (avail - headroom);
    });
    return direct_->cold_use_cached;
#else
    return false;
#endif
}

void MappedFile::read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const {
    if (bytes == 0) return;
    if (!dst) throw std::invalid_argument("MappedFile::read_cached: null dst");
    if (!data_ || size_ == 0 || offset_bytes > size_ || bytes > size_ - offset_bytes) {
        throw std::out_of_range("MappedFile::read_cached: range past end");
    }
#ifdef _WIN32
    if (direct_ && file_handle_ != nullptr) {
        std::call_once(direct_->cached_open_once, [&] {
            HANDLE h = ReOpenFile(static_cast<HANDLE>(file_handle_), GENERIC_READ,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN);
            if (h != INVALID_HANDLE_VALUE) direct_->cached_handle = h;
        });
        HANDLE h = static_cast<HANDLE>(direct_->cached_handle ? direct_->cached_handle
                                                              : file_handle_);
        if (h && h != INVALID_HANDLE_VALUE) {
            (void)read_overlapped(h, path_utf8(path_), "SEQUENTIAL_SCAN", offset_bytes, dst, bytes,
                                  bytes, 0, nullptr);
            return;
        }
    }
#elif defined(__linux__)
    if (direct_ && !path_.empty()) {
        std::call_once(direct_->cached_open_once, [&] {
            const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                direct_->cached_fd.store(fd, std::memory_order_release);
            }
        });
        const int fd = direct_->cached_fd.load(std::memory_order_acquire);
        if (fd >= 0) {
            auto* out = static_cast<std::byte*>(dst);
            std::size_t rem = bytes;
            std::size_t off = offset_bytes;
            while (rem > 0) {
                const std::size_t want = std::min<std::size_t>(rem, std::size_t{1} << 30);
                const ssize_t got = ::pread(fd, out, want, static_cast<off_t>(off));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error(path_utf8(path_) + ": pread cached failed: " +
                                             std::generic_category().message(errno));
                }
                if (got == 0) {
                    throw std::runtime_error(path_utf8(path_) + ": unexpected EOF in read_cached");
                }
                out += got;
                off += static_cast<std::size_t>(got);
                rem -= static_cast<std::size_t>(got);
            }
            return;
        }
    }
#endif
    copy_stream(dst, data_ + offset_bytes, bytes);
}

DirectWriter::DirectWriter(const fs::path& path, std::size_t preallocate_bytes) : path_(path) {
    if (preallocate_bytes == 0 || (preallocate_bytes & (k_align_bytes - 1)) != 0) {
        throw std::invalid_argument(
            "DirectWriter: preallocate_bytes must be a positive 4096B multiple");
    }
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING, nullptr);
    const bool direct = (h != INVALID_HANDLE_VALUE);
    if (!direct && GetLastError() == ERROR_INVALID_PARAMETER) {
        h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("DirectWriter: cannot create " + path_utf8(path) +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(preallocate_bytes);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
        const DWORD err = GetLastError();
        CloseHandle(h);
        throw std::runtime_error("DirectWriter: resize failed for " + path_utf8(path) +
                                 " (win32 error " + std::to_string(err) + ")");
    }
    handle_ = h;
    is_direct_.store(direct, std::memory_order_release);
#else
    int fd = -1;
#ifdef __linux__
    fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
    if (fd >= 0) {
        is_direct_.store(true, std::memory_order_release);
    } else if (errno == EINVAL || errno == EOPNOTSUPP) {
        fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0600);
        is_direct_.store(false, std::memory_order_release);
    }
#else
    fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0600);
    is_direct_.store(false, std::memory_order_release);
#endif
    if (fd < 0) {
        throw std::runtime_error("DirectWriter: cannot create " + path_utf8(path) + ": " +
                                 std::generic_category().message(errno));
    }
    if (::ftruncate(fd, static_cast<off_t>(preallocate_bytes)) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("DirectWriter: ftruncate failed for " + path_utf8(path) + ": " +
                                 std::generic_category().message(err));
    }
    fd_ = fd;
#endif
}

DirectWriter::~DirectWriter() noexcept { close(); }

DirectWriter::DirectWriter(DirectWriter&& other) noexcept
    : path_(std::move(other.path_)),
#ifdef _WIN32
      handle_(std::exchange(other.handle_, nullptr)),
#else
      fd_(std::exchange(other.fd_, -1)),
#endif
      is_direct_(other.is_direct_.exchange(false, std::memory_order_acq_rel)) {}

DirectWriter& DirectWriter::operator=(DirectWriter&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
#ifdef _WIN32
        handle_ = std::exchange(other.handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
        is_direct_.store(other.is_direct_.exchange(false, std::memory_order_acq_rel),
                         std::memory_order_release);
    }
    return *this;
}

void DirectWriter::close() noexcept {
#ifdef _WIN32
    if (handle_ != nullptr) {
        (void)CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    is_direct_.store(false, std::memory_order_release);
}

void DirectWriter::pwrite_aligned(std::size_t aligned_offset, const void* aligned_buf,
                                  std::size_t aligned_bytes) {
    if (aligned_bytes == 0) return;
    const auto* p = static_cast<const std::byte*>(aligned_buf);
#ifdef _WIN32
    std::size_t done = 0;
    while (done < aligned_bytes) {
        const DWORD req = static_cast<DWORD>(
            std::min<std::size_t>(aligned_bytes - done, std::size_t{64} << 20));
        OVERLAPPED ov{};
        const std::uint64_t pos = static_cast<std::uint64_t>(aligned_offset + done);
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD wrote = 0;
        if (!WriteFile(static_cast<HANDLE>(handle_), p + done, req, &wrote, &ov) || wrote == 0) {
            throw std::runtime_error("DirectWriter: write failed for " + path_utf8(path_) +
                                     " (win32 error " + std::to_string(GetLastError()) + ")");
        }
        done += wrote;
    }
#else
    constexpr std::size_t k_max_req = std::size_t{64} << 20;
    std::size_t done = 0;
    while (done < aligned_bytes) {
        const std::size_t req = std::min(aligned_bytes - done, k_max_req);
        const ssize_t n = ::pwrite(fd_, p + done, req, static_cast<off_t>(aligned_offset + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
#ifdef __linux__
        if (n < 0 && errno == EINVAL && is_direct_.exchange(false, std::memory_order_acq_rel)) {
            const int flags = ::fcntl(fd_, F_GETFL);
            if (flags >= 0) (void)::fcntl(fd_, F_SETFL, flags & ~O_DIRECT);
            continue;
        }
#endif
        const int err = n < 0 ? errno : EIO;
        throw std::runtime_error("DirectWriter: pwrite failed for " + path_utf8(path_) + ": " +
                                 std::generic_category().message(err));
    }
#endif
}

void DirectWriter::write_at(std::size_t aligned_offset, const void* src, std::size_t bytes) {
    if (bytes == 0) return;
    if (!src) throw std::invalid_argument("DirectWriter::write_at: null src");
    if ((aligned_offset & (k_align_bytes - 1)) != 0) {
        throw std::invalid_argument("DirectWriter::write_at: offset must be 4096B aligned");
    }
    const auto* p = static_cast<const std::byte*>(src);
    const bool src_aligned = (reinterpret_cast<std::uintptr_t>(p) & (k_align_bytes - 1)) == 0;
    if (src_aligned || !is_direct_.load(std::memory_order_acquire)) {
        const std::size_t full = bytes & ~(k_align_bytes - 1);
        if (full > 0) pwrite_aligned(aligned_offset, p, full);
        const std::size_t rem = bytes - full;
        if (rem > 0) {
            alignas(k_align_bytes) std::byte tail[k_align_bytes]{};
            std::memcpy(tail, p + full, rem);
            pwrite_aligned(aligned_offset + full, tail, k_align_bytes);
        }
        return;
    }
    constexpr std::size_t k_bounce = std::size_t{4} << 20;
    const std::size_t buf_bytes = std::min(math::align_up(bytes, k_align_bytes), k_bounce);
    auto* bounce = static_cast<std::byte*>(alloc_host(buf_bytes));
    struct FreeGuard {
        std::byte* ptr;
        std::size_t n;
        ~FreeGuard() noexcept { free_host(ptr, n); }
    } guard{bounce, buf_bytes};
    for (std::size_t off = 0; off < bytes; off += buf_bytes) {
        const std::size_t chunk = std::min(buf_bytes, bytes - off);
        const std::size_t aligned_chunk = math::align_up(chunk, k_align_bytes);
        std::memcpy(bounce, p + off, chunk);
        if (aligned_chunk > chunk) std::memset(bounce + chunk, 0, aligned_chunk - chunk);
        pwrite_aligned(aligned_offset + off, bounce, aligned_chunk);
    }
}

void DirectWriter::flush_range(std::size_t aligned_offset, std::size_t aligned_bytes) noexcept {
    if (is_direct_.load(std::memory_order_acquire) || aligned_bytes == 0) return;
#ifdef _WIN32
    (void)aligned_offset;
    trim_working_set(std::size_t{256} << 20);
#elif defined(__linux__)
    if (fd_ >= 0) {
        (void)::sync_file_range(fd_, static_cast<off64_t>(aligned_offset),
                                static_cast<off64_t>(aligned_bytes),
                                SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
        (void)::posix_fadvise(fd_, static_cast<off_t>(aligned_offset),
                              static_cast<off_t>(aligned_bytes), POSIX_FADV_DONTNEED);
    }
#else
    (void)aligned_offset;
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
    const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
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
                    if (off == 0) advise_willneed_ptr(r.data, len);
                    if (off + len < r.bytes) {
                        const std::size_t next_len = std::min(k_chunk, r.bytes - (off + len));
                        advise_willneed_ptr(r.data + off + len, next_len);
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

std::FILE* open_file_write(const fs::path& path) noexcept {
#ifdef _WIN32
    return ::_wfopen(path.c_str(), L"wb");
#else
    return std::fopen(path.c_str(), "wb");
#endif
}

void sync_file(std::FILE* fp, const fs::path& path) {
    if (!fp) throw std::runtime_error(path_utf8(path) + ": null file handle");
#ifdef _WIN32
    const int fd = ::_fileno(fp);
    if (fd < 0 || ::_commit(fd) != 0) throw std::runtime_error(path_utf8(path) + ": _commit failed");
#else
    const int fd = ::fileno(fp);
    if (fd < 0 || ::fsync(fd) != 0) throw std::runtime_error(path_utf8(path) + ": fsync failed");
#endif
}

FileHandle open_readonly(const fs::path& path) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("os::open_readonly: cannot open " + path_utf8(path) +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    return reinterpret_cast<FileHandle>(h);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("os::open_readonly: cannot open " + path_utf8(path) + ": " +
                                 std::generic_category().message(errno));
    }
    return static_cast<FileHandle>(fd);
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
    HANDLE file = reinterpret_cast<HANDLE>(handle);
    const std::size_t done =
        read_overlapped(file, "os::pread_all", "OVERLAPPED", static_cast<std::size_t>(offset_bytes),
                        dst, size_bytes, size_bytes, 0, nullptr);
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

void atomic_replace(const fs::path& tmp, const fs::path& final_path,
                    bool accept_existing_on_race) {
#ifdef _WIN32
    DWORD err = ERROR_SUCCESS;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (::MoveFileExW(tmp.c_str(), final_path.c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return;
        }
        err = ::GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
        if (attempt + 1 < 4) ::Sleep(static_cast<DWORD>(25 * (attempt + 1)));
    }
    std::error_code ec;
    const bool race_err = err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION ||
                          err == ERROR_ALREADY_EXISTS;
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
#endif
}

fs::path unique_temp_path(const fs::path& target) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tag = seq.fetch_add(1, std::memory_order_relaxed);
    fs::path out = target;
    out += ".tmp." + std::to_string(process_id()) + "." + std::to_string(tag);
    return out;
}

}  // namespace seppia::os
