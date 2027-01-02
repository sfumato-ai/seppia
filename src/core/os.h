#pragma once

#include "seppia/types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

namespace seppia::os {

#ifdef _WIN32
inline constexpr bool k_is_windows = true;
#else
inline constexpr bool k_is_windows = false;
#endif

#if defined(__linux__)
inline constexpr bool k_is_linux = true;
#else
inline constexpr bool k_is_linux = false;
#endif

bool is_wsl() noexcept;

inline bool is_wddm_host() noexcept { return k_is_windows || is_wsl(); }

using FileHandle = std::intptr_t;
inline constexpr FileHandle k_invalid_file = -1;

using seppia::HostMemInfo;

using SocketHandle = std::intptr_t;
inline constexpr SocketHandle k_invalid_socket = -1;

enum class NetEventMask : uint8_t {
    none = 0,
    readable = 1,
    writable = 2,
    hangup = 4,
    error = 8,
};

constexpr NetEventMask operator|(NetEventMask a, NetEventMask b) noexcept {
    return static_cast<NetEventMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

constexpr NetEventMask operator&(NetEventMask a, NetEventMask b) noexcept {
    return static_cast<NetEventMask>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

constexpr bool has_mask(NetEventMask value, NetEventMask bit) noexcept {
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(bit)) != 0;
}

struct NetEvent {
    SocketHandle fd = k_invalid_socket;
    uint64_t tag = 0;
    NetEventMask mask = NetEventMask::none;
};

struct ResolvedAddr {
    bool is_ipv6 = false;
    std::array<uint8_t, 16> bytes{};
    std::string literal;
};

SocketHandle listen_tcp(std::string_view host, int port, int backlog, int& bound_port_out);
SocketHandle accept_nonblock(SocketHandle listen_fd);
int64_t recv_nonblock(SocketHandle fd, std::span<std::byte> dst, bool& would_block);
int64_t send_nonblock(SocketHandle fd, std::span<const std::byte> src, bool& would_block);
void shutdown_socket_write(SocketHandle fd) noexcept;
void close_socket(SocketHandle fd) noexcept;
void set_tcp_options(SocketHandle fd, int keepalive_idle_s = 10, int keepalive_interval_s = 3,
                     int keepalive_probes = 3, int user_timeout_ms = 15000) noexcept;
std::optional<ResolvedAddr> parse_ip_literal(std::string_view text) noexcept;
std::vector<ResolvedAddr> resolve_host(std::string_view host, uint16_t port);
bool wait_socket(SocketHandle fd, bool want_read, bool want_write, int timeout_ms) noexcept;
bool socket_peer_reset(SocketHandle fd) noexcept;
SocketHandle connect_tcp_ip(std::string_view ip_literal, uint16_t port, int timeout_ms);
int recommended_reactor_shards() noexcept;
std::string format_http_host_port(std::string_view host, int port);

namespace detail {

inline constexpr int k_max_tls_renegotiations_per_read = 8;

struct TlsRenegotiateBudget {
    int count = 0;

    bool try_consume() noexcept { return ++count <= k_max_tls_renegotiations_per_read; }
};

bool verify_loopback_peer_match(SocketHandle reader, SocketHandle writer) noexcept;

}  // namespace detail

class TlsStream {
  public:
    TlsStream() noexcept;
    ~TlsStream() noexcept;

    TlsStream(const TlsStream&) = delete;
    TlsStream& operator=(const TlsStream&) = delete;
    TlsStream(TlsStream&& other) noexcept;
    TlsStream& operator=(TlsStream&& other) noexcept;

    static TlsStream connect(SocketHandle fd, std::string_view server_name, bool is_ip_host,
                             int timeout_ms);

    void write_all(std::span<const std::byte> data, int timeout_ms);
    int64_t read_some(std::span<std::byte> dst, int timeout_ms);
    void close() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NetReactor {
  public:
    NetReactor();
    ~NetReactor() noexcept;

    NetReactor(const NetReactor&) = delete;
    NetReactor& operator=(const NetReactor&) = delete;
    NetReactor(NetReactor&& other) noexcept;
    NetReactor& operator=(NetReactor&& other) noexcept;

    bool add(SocketHandle fd, uint64_t tag, NetEventMask mask);
    bool modify(SocketHandle fd, uint64_t tag, NetEventMask mask);
    void remove(SocketHandle fd) noexcept;
    int wait(std::span<NetEvent> out, int timeout_ms);
    void wake() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class SignalWaiter {
  public:
    SignalWaiter();
    ~SignalWaiter() noexcept;

    SignalWaiter(const SignalWaiter&) = delete;
    SignalWaiter& operator=(const SignalWaiter&) = delete;
    SignalWaiter(SignalWaiter&& other) noexcept;
    SignalWaiter& operator=(SignalWaiter&& other) noexcept;

    bool wait(int timeout_ms) noexcept;
    bool is_signaled() const noexcept;
    void trigger() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool supports_vmm_ram_parking() noexcept;

struct FileVersion {
    uint64_t volume;
    uint64_t file;
    uint64_t size_bytes;
    int64_t change_s;
    int64_t change_ns;
    int64_t write_s;
    int64_t write_ns;

    uint64_t fingerprint() const noexcept;
    bool operator==(const FileVersion&) const noexcept = default;
};

std::optional<FileVersion> file_version(FileHandle handle) noexcept;
std::optional<FileVersion> file_version(const std::filesystem::path& path);

struct DirectReadOp {
    std::size_t aligned_offset_bytes = 0;
    void* aligned_dst = nullptr;
    std::size_t aligned_bytes = 0;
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
    FileVersion version() const noexcept;
    const std::filesystem::path& path() const noexcept { return path_; }

    void advise_sequential() const noexcept;
    void advise_random(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_willneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed_range(const std::byte* ptr, std::size_t bytes = 0) const noexcept;
    std::size_t resident_bytes(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;

    std::optional<std::size_t> offset_of(const void* ptr, std::size_t bytes) const noexcept;
    bool is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept;
    static bool prefers_file_backed_tail(std::size_t need_bytes) noexcept;
    bool prefers_cached_read() const noexcept;
    bool prefers_cached_read_cold() const noexcept;
    std::size_t direct_align_bytes() const noexcept;
    bool release_buffered_mapping() noexcept;
    void read_direct(std::size_t aligned_offset_bytes, void* aligned_dst,
                     std::size_t aligned_bytes) const;
    void read_direct_batch(std::span<const DirectReadOp> ops) const;
    void read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const;

  private:
    struct DirectState;
    void close() noexcept;

    std::filesystem::path path_;
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#endif
    std::unique_ptr<DirectState> direct_;
};

class DirectWriter {
  public:
    static constexpr std::size_t k_align_bytes = 4096;

    DirectWriter() noexcept = default;
    DirectWriter(const std::filesystem::path& path, std::size_t preallocate_bytes);
    ~DirectWriter() noexcept;

    DirectWriter(const DirectWriter&) = delete;
    DirectWriter& operator=(const DirectWriter&) = delete;
    DirectWriter(DirectWriter&& other) noexcept;
    DirectWriter& operator=(DirectWriter&& other) noexcept;

    void write_at(std::size_t aligned_offset, const void* src, std::size_t bytes);
    void flush_range(std::size_t aligned_offset, std::size_t aligned_bytes) noexcept;
    void truncate_and_close(std::size_t exact_bytes);
    void close() noexcept;
    bool is_direct() const noexcept { return is_direct_.load(std::memory_order_acquire); }

  private:
    void pwrite_aligned(std::size_t aligned_offset, const void* aligned_buf,
                        std::size_t aligned_bytes);

    std::filesystem::path path_;
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::atomic<bool> is_direct_{false};
};

struct PrefaultRange {
    const std::byte* data = nullptr;
    std::size_t bytes = 0;
};

void read_ahead(std::span<const PrefaultRange> ranges) noexcept;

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

std::FILE* open_file_write(const std::filesystem::path& path, bool exclusive = false) noexcept;
std::FILE* open_temp_file_exclusive(const std::filesystem::path& path) noexcept;
void create_dir_private(const std::filesystem::path& dir);
void sync_file(std::FILE* fp, const std::filesystem::path& path);

enum class IoErrorClass : uint8_t {
    io_error = 0,
    enospc = 1,
    unsupported_direct = 2,
};

class IoError : public std::runtime_error {
  public:
    IoError(IoErrorClass kind, const std::string& message)
        : std::runtime_error(message), kind_(kind) {}

    IoErrorClass kind() const noexcept { return kind_; }

  private:
    IoErrorClass kind_ = IoErrorClass::io_error;
};

FileHandle open_readonly(const std::filesystem::path& path);
FileHandle open_direct_readonly(const std::filesystem::path& path, bool& is_direct_out);
std::optional<uint64_t> file_size_bytes(FileHandle handle) noexcept;
void close_file(FileHandle handle) noexcept;
void pread_all(FileHandle handle, uint64_t offset_bytes, std::size_t size_bytes, std::byte* dst);
std::size_t pread_direct(FileHandle handle, uint64_t aligned_offset_bytes,
                         std::size_t aligned_bytes, std::byte* aligned_dst);

void sync_parent_dir(const std::filesystem::path& path) noexcept;
void atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& final_path,
                    bool accept_existing_on_race = false);

class UniqueFile {
  public:
    UniqueFile() noexcept = default;
    explicit UniqueFile(std::FILE* fp) noexcept : fp_(fp) {}
    ~UniqueFile() noexcept { (void)close(); }

    UniqueFile(const UniqueFile&) = delete;
    UniqueFile& operator=(const UniqueFile&) = delete;
    UniqueFile(UniqueFile&& other) noexcept : fp_(std::exchange(other.fp_, nullptr)) {}
    UniqueFile& operator=(UniqueFile&& other) noexcept {
        if (this != &other) {
            (void)close();
            fp_ = std::exchange(other.fp_, nullptr);
        }
        return *this;
    }

    std::FILE* get() const noexcept { return fp_; }
    explicit operator bool() const noexcept { return fp_ != nullptr; }
    std::FILE* release() noexcept { return std::exchange(fp_, nullptr); }

    bool close() noexcept {
        if (fp_ == nullptr) return true;
        return std::fclose(std::exchange(fp_, nullptr)) == 0;
    }

  private:
    std::FILE* fp_ = nullptr;
};

class UniqueFd {
  public:
    UniqueFd() noexcept = default;
    explicit UniqueFd(FileHandle handle) noexcept : handle_(handle) {}
    ~UniqueFd() noexcept { close(); }

    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&& other) noexcept
        : handle_(std::exchange(other.handle_, k_invalid_file)) {}
    UniqueFd& operator=(UniqueFd&& other) noexcept {
        if (this != &other) {
            close();
            handle_ = std::exchange(other.handle_, k_invalid_file);
        }
        return *this;
    }

    FileHandle get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return handle_ != k_invalid_file; }
    FileHandle release() noexcept { return std::exchange(handle_, k_invalid_file); }

    void close() noexcept {
        if (handle_ != k_invalid_file) {
            close_file(std::exchange(handle_, k_invalid_file));
        }
    }

  private:
    FileHandle handle_ = k_invalid_file;
};

class TempFile {
  public:
    TempFile() noexcept = default;
    explicit TempFile(std::filesystem::path path) noexcept : path_(std::move(path)) {}
    ~TempFile() noexcept { reset(); }

    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    TempFile(TempFile&& other) noexcept : path_(std::move(other.path_)) { other.path_.clear(); }
    TempFile& operator=(TempFile&& other) noexcept {
        if (this != &other) {
            reset();
            path_ = std::move(other.path_);
            other.path_.clear();
        }
        return *this;
    }

    const std::filesystem::path& path() const noexcept { return path_; }
    void dismiss() noexcept { path_.clear(); }
    void reset() noexcept {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
            path_.clear();
        }
    }

  private:
    std::filesystem::path path_;
};

class AtomicFile {
  public:
    AtomicFile() noexcept = default;
    AtomicFile(std::filesystem::path tmp_path, std::FILE* fp) noexcept
        : tmp_(fp != nullptr ? std::move(tmp_path) : std::filesystem::path{}), file_(fp) {}
    ~AtomicFile() noexcept = default;

    AtomicFile(const AtomicFile&) = delete;
    AtomicFile& operator=(const AtomicFile&) = delete;
    AtomicFile(AtomicFile&&) noexcept = default;
    AtomicFile& operator=(AtomicFile&& other) noexcept {
        if (this != &other) {
            file_.close();
            tmp_ = std::move(other.tmp_);
            file_ = std::move(other.file_);
        }
        return *this;
    }

    std::FILE* file() const noexcept { return file_.get(); }
    explicit operator bool() const noexcept { return bool(file_); }

    void commit(const std::filesystem::path& final_path, bool accept_existing_on_race = false) {
        if (!file_) throw std::runtime_error("os::AtomicFile: commit on empty file");
        sync_file(file_.get(), tmp_.path());
        if (!file_.close()) throw std::runtime_error("os::AtomicFile: fclose failed");
        atomic_replace(tmp_.path(), final_path, accept_existing_on_race);
        tmp_.dismiss();
    }

  private:
    TempFile tmp_;
    UniqueFile file_;
};

class DirLock {
  public:
    DirLock() noexcept = default;
    ~DirLock() noexcept;

    DirLock(const DirLock&) = delete;
    DirLock& operator=(const DirLock&) = delete;
    DirLock(DirLock&& other) noexcept;
    DirLock& operator=(DirLock&& other) noexcept;

    static DirLock lock_exclusive(const std::filesystem::path& dir);
    static std::optional<DirLock> try_lock_exclusive(const std::filesystem::path& dir);

    void unlock() noexcept;
    bool is_locked() const noexcept;

  private:
#ifdef _WIN32
    explicit DirLock(void* handle) noexcept : handle_(handle) {}
    void* handle_ = nullptr;
#else
    explicit DirLock(int fd) noexcept : fd_(fd) {}
    int fd_ = -1;
#endif
    static std::optional<DirLock> acquire(const std::filesystem::path& dir, bool blocking);
};

void* open_library(std::initializer_list<const char*> names, bool system_only = false) noexcept;
void* library_symbol(void* lib, const char* symbol) noexcept;
void* open_cuda_driver_library() noexcept;
void* load_nvml_library() noexcept;
int invoke_seh_guarded(int (*fn)(void*) noexcept, void* arg, bool* faulted_out,
                       int fault_return) noexcept;

void* alloc_aligned(std::size_t bytes, std::size_t align_bytes = 64);
void free_aligned(void* ptr) noexcept;

class AlignedBuffer {
  public:
    AlignedBuffer() noexcept = default;
    AlignedBuffer(std::size_t bytes, std::size_t align_bytes = 64)
        : ptr_(alloc_aligned(bytes, align_bytes)), bytes_(bytes) {}
    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0);
        }
        return *this;
    }

    void* data() noexcept { return ptr_; }
    const void* data() const noexcept { return ptr_; }
    template <class T>
    T* as() noexcept {
        return static_cast<T*>(ptr_);
    }
    template <class T>
    const T* as() const noexcept {
        return static_cast<const T*>(ptr_);
    }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            free_aligned(std::exchange(ptr_, nullptr));
            bytes_ = 0;
        }
    }

  private:
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

void* alloc_host(std::size_t bytes);
void* alloc_host_huge(std::size_t bytes);
bool has_translating_gpu_iommu() noexcept;
bool free_host(void* ptr, std::size_t bytes) noexcept;
void* reserve_host(std::size_t bytes);
void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes);
void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept;
void release_host(void* ptr, std::size_t bytes) noexcept;
void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept;

void prefetch_read(const void* ptr) noexcept;
std::size_t page_size_bytes() noexcept;

struct HostCapacity {
    HostMemInfo memory;
    std::optional<std::size_t> cgroup_available_bytes;
    std::size_t pin_limit_bytes = 0;
    std::size_t pin_headroom_bytes = 0;
};

HostCapacity host_capacity() noexcept;
HostMemInfo host_mem_info() noexcept;
std::size_t host_pin_limit_bytes() noexcept;
bool has_host_pin_limit_override() noexcept;
std::size_t host_pin_headroom_bytes() noexcept;
std::optional<std::size_t> windows_dxgi_non_local_budget_bytes(
    const std::array<char, 8>& luid, uint32_t node_mask) noexcept;
void trim_working_set(std::size_t min_reclaimable_bytes = 0) noexcept;
void trim_heap() noexcept;
void configure_allocator() noexcept;

namespace detail {

bool is_wsl_osrelease(std::string_view osrelease) noexcept;

constexpr bool supports_vmm_ram_parking(bool is_linux, bool is_wsl) noexcept {
    return is_linux && !is_wsl;
}

inline constexpr std::size_t k_cma_free_adjust_threshold_bytes = std::size_t{256} << 20;

struct CmaMemInfo {
    std::size_t total_bytes = 0;
    std::size_t free_bytes = 0;
    bool has_total = false;
};

struct ProcMemInfo {
    std::size_t total_bytes = 0;
    std::size_t available_bytes = 0;
    std::size_t cma_total_bytes = 0;
    std::size_t cma_free_bytes = 0;
    bool has_cma_total = false;
    std::optional<std::size_t> commit_limit_bytes;
    std::optional<std::size_t> committed_bytes;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;
};

ProcMemInfo parse_proc_meminfo(std::string_view text) noexcept;
CmaMemInfo parse_proc_meminfo_cma_bytes(std::string_view meminfo) noexcept;
std::size_t parse_proc_buddyinfo_huge_bytes(std::string_view text, std::size_t page_bytes,
                                            std::size_t huge_page_bytes = std::size_t{2} << 20) noexcept;

constexpr std::size_t effective_linux_cma_free_bytes(const CmaMemInfo& cma) noexcept {
    return cma.has_total ? std::min(cma.free_bytes, cma.total_bytes) : cma.free_bytes;
}

constexpr std::size_t apply_linux_cma_free_adjustment(std::size_t avail_bytes,
                                                      std::size_t cma_free_bytes) noexcept {
    if (cma_free_bytes < k_cma_free_adjust_threshold_bytes) return avail_bytes;
    return avail_bytes > cma_free_bytes ? avail_bytes - cma_free_bytes : std::size_t{0};
}

constexpr std::size_t apply_linux_cma_free_adjustment(std::size_t avail_bytes,
                                                      const CmaMemInfo& cma) noexcept {
    return apply_linux_cma_free_adjustment(avail_bytes, effective_linux_cma_free_bytes(cma));
}

constexpr std::size_t pin_limit_base_bytes(std::size_t total_bytes,
                                           std::size_t cma_total_bytes) noexcept {
    return total_bytes > cma_total_bytes ? total_bytes - cma_total_bytes : std::size_t{0};
}

constexpr std::size_t windows_commit_available_bytes(std::size_t avail_pagefile_bytes,
                                                     std::size_t growth_bytes,
                                                     bool /*live*/) noexcept {
    return growth_bytes > std::numeric_limits<std::size_t>::max() - avail_pagefile_bytes
               ? std::numeric_limits<std::size_t>::max()
               : avail_pagefile_bytes + growth_bytes;
}

struct CgroupMemCap {
    std::size_t limit_bytes = std::numeric_limits<std::size_t>::max();
    std::size_t available_bytes = std::numeric_limits<std::size_t>::max();
};

CgroupMemCap read_cgroup_mem(const std::filesystem::path& proc_cgroup_path,
                             const std::filesystem::path& cgroup_root) noexcept;
CgroupMemCap read_cgroup_v1_mem(
    const std::filesystem::path& proc_cgroup_path, const std::filesystem::path& cgroup_root,
    std::size_t host_total_bytes = std::numeric_limits<std::size_t>::max()) noexcept;
HostMemInfo clamp_cgroup_mem(HostMemInfo info, const CgroupMemCap& cg) noexcept;
HostCapacity finalize_host_capacity(HostMemInfo info, const CgroupMemCap& cg,
                                    std::size_t cma_total_bytes, std::size_t ram_cap_bytes,
                                    std::optional<std::size_t> pin_limit_override_bytes,
                                    std::optional<std::size_t> pin_headroom_override_bytes,
                                    bool live, bool wddm_host) noexcept;

inline constexpr std::size_t k_pagefile_reserve_bytes = std::size_t{4} << 30;

struct Pagefile {
    std::size_t size_bytes = 0;
    std::size_t max_bytes = 0;
    std::size_t drive_free_bytes = 0;
    wchar_t drive = 0;
};

std::optional<wchar_t> pagefile_drive(std::wstring_view nt_path) noexcept;
std::size_t pagefile_growth_bytes(std::span<const Pagefile> files) noexcept;

bool is_translating_iommu_type(std::string_view type) noexcept;
bool sysfs_gpu_has_translating_iommu(const std::filesystem::path& sysfs_pci_root) noexcept;

uint64_t direct_writer_sync_count() noexcept;

int read_cgroup_cpu_quota(const std::filesystem::path& proc_cgroup_path,
                          const std::filesystem::path& cgroup_root) noexcept;

struct WinGroupMask {
    uint16_t group = 0;
    uint64_t mask = 0;
};

struct WinNumaNodeRecord {
    int node_number = 0;
    std::vector<WinGroupMask> group_masks;
};

struct WinCacheRecord {
    std::size_t size_bytes = 0;
    std::vector<WinGroupMask> group_masks;
};

struct WinCoreRecord {
    uint8_t efficiency_class = 0;
    std::vector<WinGroupMask> group_masks;
};

}  // namespace detail

bool within_pin_limit(std::size_t bytes) noexcept;
bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept;

inline constexpr std::size_t k_max_checkpoint_shards = 4096;

struct FdLimitInfo {
    uint64_t soft_limit = 0;
    uint64_t open_fds = 0;
    uint64_t max_map_count = 0;
    uint64_t current_map_count = 0;

    uint64_t fd_headroom() const noexcept {
        return (soft_limit > open_fds) ? (soft_limit - open_fds) : 0;
    }
    uint64_t map_headroom() const noexcept {
        return (max_map_count > current_map_count) ? (max_map_count - current_map_count) : 0;
    }
};

enum class HeadroomStatus : uint8_t { ok = 0, low_warning = 1, insufficient = 2 };

struct HeadroomCheck {
    HeadroomStatus status = HeadroomStatus::ok;
    std::string message;
};

FdLimitInfo fd_limit_info() noexcept;
HeadroomCheck check_fd_vma_headroom(std::size_t shard_count, const FdLimitInfo& info) noexcept;

struct CpuFeatures {
    bool has_avx2 = false;
    bool has_f16c = false;
    bool has_fma = false;
    bool has_avx_vnni = false;
    bool has_avx512f = false;
    bool has_avx512bw = false;
    bool has_avx512vl = false;
    bool has_avx512dq = false;
    bool has_avx512_vnni = false;
    bool has_avx512_vbmi = false;
    bool has_avx512_bf16 = false;
};

struct CpuL3Group {
    int numa_node = 0;
    std::vector<int> physical_cpu_ids;
    std::size_t l3_size_bytes = 0;
};

struct CpuTopology {
    int logical_cpus = 1;
    int physical_cores = 1;
    int perf_cores = 0;
    int eff_cores = 0;
    int usable_physical_cores = 1;
    int cgroup_cpu_quota = 0;
    int numa_node_count = 1;
    std::vector<CpuL3Group> l3_groups;
};

CpuFeatures probe_cpu_features() noexcept;
CpuTopology probe_cpu_topology() noexcept;
int effective_cpu_count() noexcept;
int pci_device_numa_node(std::string_view pci_bus_id) noexcept;
std::size_t numa_node_free_bytes(int numa_node) noexcept;
bool is_numa_node_allowed(int numa_node) noexcept;
bool pin_current_thread(std::span<const int> cpu_ids) noexcept;

namespace detail {

CpuFeatures decode_cpu_features(uint32_t max_leaf, const std::array<uint32_t, 4>& r1,
                                uint64_t xcr0, const std::array<uint32_t, 4>& r7_0,
                                const std::array<uint32_t, 4>& r7_1) noexcept;

CpuTopology build_win_cpu_topology(std::span<const WinNumaNodeRecord> numa_nodes,
                                   std::span<const WinCacheRecord> l3_caches,
                                   std::span<const WinCoreRecord> cores,
                                   std::span<const WinGroupMask> allowed_groups = {}) noexcept;
bool is_win_numa_node_allowed(int numa_node, std::span<const WinNumaNodeRecord> numa_nodes,
                              std::span<const WinGroupMask> process_groups) noexcept;

}  // namespace detail

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
    _mm_pause();
#else
    __builtin_ia32_pause();
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
    __yield();
#else
    asm volatile("yield" ::: "memory");
#endif
#endif
}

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
bool has_env(const char* name) noexcept;
void set_env(const char* name, const char* value);
void unset_env(const char* name);
std::string cuda_visible_devices();

bool try_random_bytes(std::span<std::byte> dst) noexcept;
void random_bytes(std::span<std::byte> dst);

uint64_t process_id() noexcept;
std::string hex_u64(uint64_t value);
std::string local_time_hms_ms();
std::string utc_time_iso8601_ms();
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
