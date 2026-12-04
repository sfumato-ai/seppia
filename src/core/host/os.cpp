#include "core/host/os.h"

#include "core/host/math.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <intrin.h>
#include <io.h>
#include <malloc.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#endif

namespace seppia::os {
namespace {

constexpr std::size_t k_hugepage_bytes = std::size_t{2} << 20;

#ifndef _WIN32
std::size_t round_up_page(std::size_t bytes) noexcept {
    return math::align_up(bytes, page_size_bytes());
}
#endif

std::size_t ram_override_bytes() noexcept {
    const std::string raw = env_var("SEPPIA_HOST_RAM_MB");
    if (raw.empty()) return 0;
    char* end = nullptr;
    const long long mb = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != 0 || mb <= 0) return 0;
    return static_cast<std::size_t>(mb) << 20;
}

#if !defined(_WIN32) && !defined(__APPLE__)
struct ProcMemInfo {
    std::size_t total = 0;
    std::size_t available = 0;
};

ProcMemInfo read_proc_meminfo() noexcept {
    ProcMemInfo info;
    try {
        std::ifstream in("/proc/meminfo");
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("MemTotal:", 0) == 0) {
                info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
            }
            if (info.total > 0 && info.available > 0) break;
        }
    } catch (...) {
    }
    return info;
}
#endif

}  // namespace

MappedFile::MappedFile(const std::filesystem::path& path, bool populate) : path_(path) {
#ifdef _WIN32
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(path.string() + ": cannot open (win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(file, &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        GetFileType(file) != FILE_TYPE_DISK) {
        CloseHandle(file);
        throw std::runtime_error(path.string() + ": not a regular file");
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        throw std::runtime_error(path.string() + ": cannot stat (win32 error " +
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
        throw std::runtime_error(path.string() + ": CreateFileMappingW failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    const DWORD err = GetLastError();
    CloseHandle(map);
    CloseHandle(file);
    if (!view) {
        size_ = 0;
        throw std::runtime_error(path.string() + ": MapViewOfFile failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    data_ = static_cast<const std::byte*>(view);
    if (populate) advise_willneed();
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(path.string() + ": cannot open: " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(path.string() + ": cannot stat: " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error(path.string() + ": not a regular file");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ == 0) {
        ::close(fd);
        return;
    }
    int flags = MAP_PRIVATE;
#if defined(MAP_POPULATE)
    if (populate) flags |= MAP_POPULATE;
#else
    (void)populate;
#endif
    void* view = ::mmap(nullptr, size_, PROT_READ, flags, fd, 0);
#if defined(MAP_POPULATE)
    if (view == MAP_FAILED && (flags & MAP_POPULATE) != 0) {
        view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    }
#endif
    const int err = errno;
    ::close(fd);
    if (view == MAP_FAILED) {
        size_ = 0;
        throw std::runtime_error(path.string() + ": mmap failed: " + std::strerror(err));
    }
    data_ = static_cast<const std::byte*>(view);
#endif
}

MappedFile::~MappedFile() noexcept { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void MappedFile::close() noexcept {
    if (data_ != nullptr) {
#ifdef _WIN32
        (void)UnmapViewOfFile(data_);
#else
        ::munmap(const_cast<std::byte*>(data_), size_);
#endif
        data_ = nullptr;
    }
    size_ = 0;
}

void advise_hugepage_range(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#if !defined(_WIN32) && !defined(__APPLE__) && defined(MADV_HUGEPAGE)
    const std::size_t page = page_size_bytes();
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t begin = addr & ~(static_cast<std::uintptr_t>(page) - 1);
    const std::size_t len = math::align_up(static_cast<std::size_t>(addr - begin) + bytes, page);
    ::madvise(reinterpret_cast<void*>(begin), len, MADV_HUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
#endif
}

void prefetch_read(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER)
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T1);
#else
    (void)ptr;
#endif
}

void advise_willneed_range(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY entry{};
    entry.VirtualAddress = const_cast<std::byte*>(ptr);
    entry.NumberOfBytes = bytes;
    (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#else
    const std::size_t page = page_size_bytes();
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t begin = addr & ~(static_cast<std::uintptr_t>(page) - 1);
    const std::size_t len = math::align_up(static_cast<std::size_t>(addr - begin) + bytes, page);
    ::madvise(reinterpret_cast<void*>(begin), len, MADV_WILLNEED);
#endif
}

void MappedFile::advise_sequential() const noexcept {
#ifndef _WIN32
    if (data_ != nullptr && size_ > 0) {
        ::madvise(const_cast<std::byte*>(data_), size_, MADV_SEQUENTIAL);
    }
#endif
}

void MappedFile::advise_hugepage(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t len = (bytes == 0 || bytes > size_ - offset) ? (size_ - offset) : bytes;
    advise_hugepage_range(data_ + offset, len);
}

void MappedFile::advise_willneed(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t len = (bytes == 0 || bytes > size_ - offset) ? (size_ - offset) : bytes;
    advise_willneed_range(data_ + offset, len);
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
    (void)offset;
    (void)bytes;
#else
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t begin = round_up_page(offset);
    const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
    if (begin < end) {
        ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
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

template <class Out>
Out read_stream(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(path.string() + ": cannot open");
    const std::streamoff sz = in.tellg();
    if (sz < 0) throw std::runtime_error(path.string() + ": cannot determine size");
    Out out(static_cast<std::size_t>(sz), typename Out::value_type{});
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error(path.string() + ": read failed");
    }
    return out;
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    return read_stream<std::vector<std::byte>>(path);
}

std::string read_text(const std::filesystem::path& path) { return read_stream<std::string>(path); }

FileHandle open_readonly(const std::filesystem::path& path) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("os::open_readonly: cannot open " + path.string() +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    return reinterpret_cast<FileHandle>(h);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("os::open_readonly: cannot open " + path.string() + ": " +
                                 std::strerror(errno));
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
    struct EventGuard {
        HANDLE h = nullptr;
        ~EventGuard() noexcept {
            if (h) CloseHandle(h);
        }
    } ev{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    if (!ev.h) {
        throw std::runtime_error("os::pread_all: CreateEventW failed (win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    while (size_bytes > 0) {
        const DWORD want =
            static_cast<DWORD>(std::min<std::size_t>(size_bytes, std::size_t{1} << 30));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(offset_bytes & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(offset_bytes >> 32);
        ov.hEvent = ev.h;
        ResetEvent(ev.h);
        DWORD got = 0;
        if (!ReadFile(file, dst, want, &got, &ov)) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                throw std::runtime_error("os::pread_all: ReadFile failed (win32 error " +
                                         std::to_string(err) + ")");
            }
            if (!GetOverlappedResult(file, &ov, &got, TRUE)) {
                throw std::runtime_error("os::pread_all: GetOverlappedResult failed (win32 error " +
                                         std::to_string(GetLastError()) + ")");
            }
        }
        if (got == 0) throw std::runtime_error("os::pread_all: unexpected EOF");
        dst += got;
        offset_bytes += static_cast<uint64_t>(got);
        size_bytes -= static_cast<std::size_t>(got);
    }
#else
    const int fd = static_cast<int>(handle);
    while (size_bytes > 0) {
        const std::size_t want = std::min<std::size_t>(size_bytes, std::size_t{1} << 30);
        const ssize_t got = ::pread(fd, dst, want, static_cast<off_t>(offset_bytes));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("os::pread_all: pread failed: ") +
                                     std::strerror(errno));
        }
        if (got == 0) throw std::runtime_error("os::pread_all: unexpected EOF");
        dst += got;
        offset_bytes += static_cast<uint64_t>(got);
        size_bytes -= static_cast<std::size_t>(got);
    }
#endif
}

void* open_library(std::initializer_list<const char*> names) noexcept {
    for (const char* name : names) {
        if (!name || !*name) continue;
#ifdef _WIN32
        if (HMODULE lib = LoadLibraryA(name)) return reinterpret_cast<void*>(lib);
#else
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

void* alloc_aligned(std::size_t bytes, std::size_t align_bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_aligned: size must be nonzero");
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("os::alloc_aligned: align_bytes must be a power of two");
    }
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, align_bytes);
    if (!ptr) throw std::bad_alloc();
    return ptr;
#else
    const std::size_t align = std::max(align_bytes, sizeof(void*));
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, align, bytes) != 0 || ptr == nullptr) throw std::bad_alloc();
    return ptr;
#endif
}

void free_aligned(void* ptr) noexcept {
    if (ptr == nullptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void* alloc_hugepage(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_hugepage: size must be nonzero");
#ifdef _WIN32
    const std::size_t span = bytes + k_hugepage_bytes;
    void* raw = VirtualAlloc(nullptr, span, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!raw) {
        throw std::runtime_error("os::alloc_hugepage: VirtualAlloc failed for " +
                                 std::to_string(span) + " bytes");
    }
    const auto base = reinterpret_cast<std::uintptr_t>(raw);
    const auto start = (base + k_hugepage_bytes) & ~(std::uintptr_t{k_hugepage_bytes} - 1);
    reinterpret_cast<void**>(start)[-1] = raw;
    return reinterpret_cast<void*>(start);
#else
    const std::size_t mapped = round_up_page(bytes);
    const std::size_t span = mapped + k_hugepage_bytes;
    void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error("os::alloc_hugepage: mmap failed for " + std::to_string(span) + " bytes");
    }
    const auto base = reinterpret_cast<std::uintptr_t>(raw);
    const auto start = (base + k_hugepage_bytes - 1) & ~(std::uintptr_t{k_hugepage_bytes} - 1);
    if (start > base) ::munmap(raw, start - base);
    if (base + span > start + mapped) {
        ::munmap(reinterpret_cast<void*>(start + mapped), (base + span) - (start + mapped));
    }
    void* ptr = reinterpret_cast<void*>(start);
#ifdef MADV_HUGEPAGE
    ::madvise(ptr, mapped, MADV_HUGEPAGE);
#endif
    return ptr;
#endif
}

void free_hugepage(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr) return;
#ifdef _WIN32
    (void)bytes;
    void* raw = reinterpret_cast<void**>(ptr)[-1];
    (void)VirtualFree(raw, 0, MEM_RELEASE);
#else
    if (bytes == 0) return;
    ::munmap(ptr, round_up_page(bytes));
#endif
}

std::size_t page_size_bytes() noexcept {
    static const std::size_t pg = [] {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwPageSize > 0 ? static_cast<std::size_t>(info.dwPageSize) : std::size_t{4096};
#else
        const long sz = ::sysconf(_SC_PAGESIZE);
        return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t{4096};
#endif
    }();
    return pg;
}

bool within_pin_limit(std::size_t bytes) noexcept {
    const std::string raw = env_var("SEPPIA_HOST_PIN_LIMIT_MB");
    if (raw.empty()) return true;
    char* end = nullptr;
    const long long mb = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != 0) return true;
    if (mb <= 0) return false;
    constexpr std::size_t k_max_mb = std::numeric_limits<std::size_t>::max() >> 20;
    if (static_cast<std::size_t>(mb) >= k_max_mb) return true;
    return bytes <= (static_cast<std::size_t>(mb) << 20);
}

std::size_t ram_total_bytes() noexcept {
    if (const std::size_t over = ram_override_bytes(); over > 0) return over;
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? static_cast<std::size_t>(st.ullTotalPhys) : 0;
#elif defined(__APPLE__)
    uint64_t mem = 0;
    std::size_t len = sizeof(mem);
    if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        return static_cast<std::size_t>(mem);
    }
    return 0;
#else
    return read_proc_meminfo().total;
#endif
}

std::size_t ram_available_bytes() noexcept {
    const std::size_t over = ram_override_bytes();
    std::size_t avail = 0;
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) avail = static_cast<std::size_t>(st.ullAvailPhys);
#elif defined(__APPLE__)
    vm_size_t pg = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    if (host_page_size(host, &pg) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        const uint64_t pages = static_cast<uint64_t>(vm.free_count) +
                               static_cast<uint64_t>(vm.inactive_count) +
                               static_cast<uint64_t>(vm.speculative_count);
        avail = static_cast<std::size_t>(pages * static_cast<uint64_t>(pg));
    }
#else
    avail = read_proc_meminfo().available;
#endif
    if (over > 0) return avail > 0 ? std::min(avail, over) : over;
    return avail;
}

bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept {
    if (bytes == 0) return false;
    const std::size_t avail = ram_available_bytes();
    if (avail == 0) return true;
    return bytes <= avail && (avail - bytes) >= headroom_bytes;
}

bool is_tty(int fd) noexcept {
    if (fd < 0) return false;
#ifdef _WIN32
    return ::_isatty(fd) != 0;
#else
    return ::isatty(fd) != 0;
#endif
}

bool is_tty_stdout() noexcept {
#ifdef _WIN32
    return is_tty(::_fileno(stdout));
#else
    return is_tty(STDOUT_FILENO);
#endif
}

std::filesystem::path home_dir() {
    if (const std::string home = env_var("HOME"); !home.empty()) return std::filesystem::path(home);
#ifdef _WIN32
    if (const std::string prof = env_var("USERPROFILE"); !prof.empty()) {
        return std::filesystem::path(prof);
    }
    const std::string drive = env_var("HOMEDRIVE");
    const std::string path = env_var("HOMEPATH");
    if (!drive.empty() && !path.empty()) return std::filesystem::path(drive + path);
#endif
    return {};
}

std::string env_var(const char* name) {
    if (!name || !*name) return {};
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string{};
#endif
}

void set_env(const char* name, const char* value) {
    if (!name || !*name) return;
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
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
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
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
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", tm_buf.tm_hour,
                                tm_buf.tm_min, tm_buf.tm_sec, static_cast<int>(ms.count()));
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string();
}

std::filesystem::path unique_temp_path(const std::filesystem::path& target) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tag = seq.fetch_add(1, std::memory_order_relaxed);
    return target.string() + ".tmp." + std::to_string(process_id()) + "." + std::to_string(tag);
}

}  // namespace seppia::os
