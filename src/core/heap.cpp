#include "core/heap.h"

#include "core/capacity.h"
#include "core/capacity_host.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace seppia::cuda {

static_assert(static_cast<int>(CUDA_SUCCESS) == 0);
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == 2);
static_assert(static_cast<int>(CUDA_ERROR_OPERATING_SYSTEM) == 304);
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == 801);

namespace {

std::atomic<uint64_t> g_wddm_sync_count{0};

bool probe_wddm_device(int device) noexcept {
    if (device < 0) return os::is_wddm_host();
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return os::is_wddm_host();
    }
    if (integrated != 0) return false;
    if (os::is_wsl()) return true;
    if (!os::k_is_windows) return false;
    int tcc = 0;
    if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return tcc == 0;
}

constexpr std::size_t k_fallback_granularity_bytes = 256;
constexpr std::size_t k_fallback_slab_bytes = std::size_t{16} << 20;
constexpr int k_max_cached_devices = 64;

struct DriverApi {
    CUresult(CUDAAPI* init)(unsigned int) = nullptr;
    CUresult(CUDAAPI* get_error_name)(CUresult, const char**) = nullptr;
    CUresult(CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult(CUDAAPI* device_get_attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult(CUDAAPI* mem_create)(CUmemGenericAllocationHandle*, std::size_t,
                                  const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult(CUDAAPI* mem_map)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle,
                               unsigned long long) = nullptr;
    CUresult(CUDAAPI* mem_release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult(CUDAAPI* mem_set_access)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                                      std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_unmap)(CUdeviceptr, std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_address_free)(CUdeviceptr, std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_get_granularity)(std::size_t*, const CUmemAllocationProp*,
                                           CUmemAllocationGranularity_flags) = nullptr;
    CUresult(CUDAAPI* mem_address_reserve)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr,
                                           unsigned long long) = nullptr;
};

struct DriverLoad {
    DriverApi api{};
    const char* missing_sym = nullptr;
    bool lib_missing = false;
    bool loaded = false;
};

const DriverLoad& load_driver() noexcept {
    static const DriverLoad state = []() noexcept {
        DriverLoad out{};
        void* lib = os::open_cuda_driver_library();
        if (!lib) {
            out.lib_missing = true;
            return out;
        }
        auto load = [&](auto& fn, const char* sym) noexcept -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
                os::library_symbol(lib, sym));
            if (!fn) {
                out.missing_sym = sym;
                return false;
            }
            return true;
        };
        DriverApi& d = out.api;
        if (!load(d.init, "cuInit") ||
            !load(d.get_error_name, "cuGetErrorName") ||
            !load(d.device_get, "cuDeviceGet") ||
            !load(d.device_get_attribute, "cuDeviceGetAttribute") ||
            !load(d.mem_create, "cuMemCreate") ||
            !load(d.mem_map, "cuMemMap") ||
            !load(d.mem_release, "cuMemRelease") ||
            !load(d.mem_set_access, "cuMemSetAccess") ||
            !load(d.mem_unmap, "cuMemUnmap") ||
            !load(d.mem_address_free, "cuMemAddressFree") ||
            !load(d.mem_get_granularity, "cuMemGetAllocationGranularity") ||
            !load(d.mem_address_reserve, "cuMemAddressReserve")) {
            return out;
        }
        out.loaded = true;
        return out;
    }();
    return state;
}

const DriverApi& driver() {
    const DriverLoad& dl = load_driver();
    if (dl.loaded) return dl.api;
    if (dl.lib_missing) throw std::runtime_error("cuda::Heap: cannot load CUDA driver library");
    throw std::runtime_error(std::string("cuda::Heap: missing driver symbol ") +
                             (dl.missing_sym ? dl.missing_sym : "unknown"));
}

void check_driver(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) return;
    const char* name = "unknown";
    driver().get_error_name(result, &name);
    const int code = static_cast<int>(result);
    throw seppia::DeviceError(code, is_fatal_cuda_error_code(code),
                              std::string("cuda::Heap: ") + what + " failed: " +
                                  (name ? name : "unknown"));
}

CUmemAllocationProp make_prop(int device) noexcept {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    return prop;
}

void set_access_range(int device, std::uintptr_t address, std::size_t bytes) {
    if (bytes == 0) return;
    CUmemAccessDesc access{};
    access.location = make_prop(device).location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check_driver(driver().mem_set_access(CUdeviceptr(address), bytes, &access, 1),
                 "cuMemSetAccess");
}

std::size_t fallback_padded_bytes(std::size_t bytes, std::size_t align_bytes) {
    const std::size_t pad = align_bytes > k_fallback_granularity_bytes ? align_bytes : 0;
    if (bytes > std::numeric_limits<std::size_t>::max() - pad) throw std::bad_alloc();
    return bytes + pad;
}

std::size_t probe_vmm(int device) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device >= count) throw std::invalid_argument("invalid CUDA device");
    const auto& cu = driver();
    check_driver(cu.init(0), "cuInit");
    CUdevice dev = 0;
    check_driver(cu.device_get(&dev, device), "cuDeviceGet");
    int supported = 0;
    check_driver(cu.device_get_attribute(&supported,
                 CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev),
                 "cuDeviceGetAttribute");
    if (!supported) return 0;
    const CUmemAllocationProp prop = make_prop(dev);
    std::size_t gran = 0;
    check_driver(cu.mem_get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity");
    if (gran == 0) throw std::runtime_error("cuda::Heap: zero VMM allocation granularity");
    return gran;
}

}  // namespace

namespace detail {

bool is_wddm_device(int device) noexcept {
    if (device < 0 || device >= k_max_cached_devices) return probe_wddm_device(device);
    static std::array<std::atomic<int8_t>, k_max_cached_devices> cache{};
    auto& slot = cache[static_cast<std::size_t>(device)];
    const int8_t cached = slot.load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    const bool wddm = probe_wddm_device(device);
    slot.store(wddm ? int8_t{1} : int8_t{-1}, std::memory_order_release);
    return wddm;
}

void sync_wddm_device(int device) {
    DeviceGuard guard(device);
    cuda::sync_setup(nullptr);
    g_wddm_sync_count.fetch_add(1, std::memory_order_relaxed);
}

uint64_t wddm_sync_count() noexcept {  // dead-wiring-ok: test-hook
    return g_wddm_sync_count.load(std::memory_order_acquire);
}

}  // namespace detail

std::size_t choose_default_reserve_bytes(std::size_t total_vram_bytes,
                                         std::size_t min_bytes) noexcept {
    return std::max(total_vram_bytes, min_bytes);
}

std::size_t next_reserve_retry_bytes(std::size_t current_bytes, std::size_t floor_bytes,
                                     std::size_t granularity_bytes) noexcept {
    if (granularity_bytes == 0 || current_bytes <= floor_bytes) return 0;
    const std::size_t halved = math::align_up(current_bytes / 2, granularity_bytes);
    const std::size_t next = (halved < current_bytes) ? std::max(floor_bytes, halved) : floor_bytes;
    return next < current_bytes ? next : 0;
}

std::size_t vmm_granularity_bytes(int device) {
    if (device == -1) CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0) throw std::invalid_argument("invalid CUDA device");
    if (device >= k_max_cached_devices) return probe_vmm(device);
    static std::array<std::atomic<std::size_t>, k_max_cached_devices> cache{};
    auto& entry = cache[static_cast<std::size_t>(device)];
    const auto cached = entry.load(std::memory_order_relaxed);
    if (cached != 0) return cached;
    const auto granularity = probe_vmm(device);
    if (granularity != 0) entry.store(granularity, std::memory_order_relaxed);
    return granularity;
}

VmmChunk::VmmChunk(std::size_t size, int id) : bytes(size), device(id) {
    DeviceGuard guard(id);
    const auto& cu = driver();
    const auto prop = make_prop(id);
    const admission::Resource resource{admission::ResourceKind::device, id};
    grant_ = memory_ledger().reserve(std::array{admission::Amount{resource, size}});
    CUmemGenericAllocationHandle allocation = 0;
    grant_.back([&] {
        const auto result = cu.mem_create(&allocation, bytes, &prop, 0);
        if (classify_vmm_error(static_cast<int>(result)) == VmmErrorKind::exhausted) {
            if (static_cast<int>(result) == static_cast<int>(cudaErrorOperatingSystem)) {
                const cudaError_t probe = cudaStreamQuery(nullptr);
                if (probe != cudaSuccess && probe != cudaErrorNotReady) {
                    (void)cudaGetLastError();
                    if (is_fatal_error(probe)) {
                        check(probe, "cuMemCreate", __FILE__, __LINE__);
                    }
                }
            }
            throw admission::Exhausted(resource, "cuMemCreate");
        }
        check_driver(result, "cuMemCreate");
    }, [&] {
        if (allocation) check_driver(cu.mem_release(allocation), "cuMemRelease");
    });
    handle = allocation;
}

void VmmChunk::map_only(std::uintptr_t address) {
    if (address_ || !address || !handle) throw std::logic_error("invalid VMM binding");
    check_driver(driver().mem_map(CUdeviceptr(address), bytes, 0, handle, 0), "cuMemMap");
    address_ = address;
}

void VmmChunk::unmap() {
    if (!address_) throw std::logic_error("VMM handle is detached");
    check_driver(driver().mem_unmap(CUdeviceptr(address_), bytes), "cuMemUnmap");
    address_ = 0;
}

void VmmChunk::drop() {
    DeviceGuard guard(device);
    std::exception_ptr unmap_error;
    if (address_) {
        try {
            unmap();
        } catch (...) {
            unmap_error = std::current_exception();
            address_ = 0;
        }
    }
    const auto released = std::exchange(handle, 0);
    if (released) check_driver(driver().mem_release(released), "cuMemRelease");
    if (unmap_error) std::rethrow_exception(unmap_error);
}

void VmmChunk::release() {
    grant_.release([this] { drop(); });
}

VmmChunk::~VmmChunk() noexcept { reset(); }

VmmChunk& VmmChunk::operator=(VmmChunk&& other) noexcept {
    if (this != &other) {
        reset();
        handle = std::exchange(other.handle, 0);
        bytes = std::exchange(other.bytes, 0);
        device = std::exchange(other.device, 0);
        address_ = std::exchange(other.address_, 0);
        grant_ = std::move(other.grant_);
    }
    return *this;
}

void VmmChunk::reset() noexcept {
    if (handle) grant_.teardown([this] { drop(); });
    handle = 0;
    address_ = 0;
    bytes = 0;
    device = 0;
}

Heap Heap::make_fallback() noexcept { return Heap(true); }

Heap::~Heap() noexcept { release(); }

Heap::Heap(Heap&& other) noexcept
    : base_(std::exchange(other.base_, 0)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      used_bytes_(std::exchange(other.used_bytes_, 0)),
      granularity_bytes_(std::exchange(other.granularity_bytes_, 0)),
      device_(std::exchange(other.device_, 0)),
      is_fallback_(std::exchange(other.is_fallback_, false)),
      force_fallback_(std::exchange(other.force_fallback_, false)),
      fallback_noted_(std::exchange(other.fallback_noted_, false)),
      ledger_(std::move(other.ledger_)),
      handles_(std::move(other.handles_)),
      chunk_bytes_(std::move(other.chunk_bytes_)),
      slabs_(std::move(other.slabs_)),
      contiguous_(std::move(other.contiguous_)),
      parked_host_(std::move(other.parked_host_)),
      parked_bytes_(std::exchange(other.parked_bytes_, 0)),
      parked_chunk_bytes_(std::move(other.parked_chunk_bytes_)),
      is_parked_(std::exchange(other.is_parked_, false)) {}

Heap& Heap::operator=(Heap&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, 0);
        reserved_bytes_ = std::exchange(other.reserved_bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        used_bytes_ = std::exchange(other.used_bytes_, 0);
        granularity_bytes_ = std::exchange(other.granularity_bytes_, 0);
        device_ = std::exchange(other.device_, 0);
        is_fallback_ = std::exchange(other.is_fallback_, false);
        force_fallback_ = std::exchange(other.force_fallback_, false);
        fallback_noted_ = std::exchange(other.fallback_noted_, false);
        ledger_ = std::move(other.ledger_);
        handles_ = std::move(other.handles_);
        chunk_bytes_ = std::move(other.chunk_bytes_);
        slabs_ = std::move(other.slabs_);
        contiguous_ = std::move(other.contiguous_);
        parked_host_ = std::move(other.parked_host_);
        parked_bytes_ = std::exchange(other.parked_bytes_, 0);
        parked_chunk_bytes_ = std::move(other.parked_chunk_bytes_);
        is_parked_ = std::exchange(other.is_parked_, false);
    }
    return *this;
}

void Heap::enter_fallback() {
    is_fallback_ = true;
    granularity_bytes_ = k_fallback_granularity_bytes;
    if (!fallback_noted_) {
        fallback_noted_ = true;
        perf::state().note("vmm_fallback", "cuda: VMM unavailable; using cudaMalloc fallback");
    }
}

void Heap::reserve(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("cuda::Heap::reserve: bytes must be nonzero");
    if (base_ != 0) {
        if (bytes <= reserved_bytes_) return;
        throw std::logic_error("cuda::Heap::reserve: already reserved with smaller VA range");
    }
    if (!slabs_.empty()) {
        throw std::logic_error("cuda::Heap::reserve: already allocated in fallback slab mode");
    }
    CUDA_CHECK(cudaGetDevice(&device_));
    const std::size_t gran = force_fallback_ ? 0 : vmm_granularity_bytes(device_);
    if (gran == 0) {
        contiguous_ = DeviceBuffer(bytes);
        base_ = reinterpret_cast<std::uintptr_t>(contiguous_.data());
        reserved_bytes_ = bytes;
        mapped_bytes_ = 0;
        enter_fallback();
        return;
    }
    const DriverApi& cu = driver();
    const std::size_t max_alignable = std::numeric_limits<std::size_t>::max() - (gran - 1);
    if (bytes > max_alignable) throw std::bad_alloc();
    const std::size_t aligned = math::align_up(bytes, gran);
    CUdeviceptr ptr = 0;
    check_driver(cu.mem_address_reserve(&ptr, aligned, 0, 0, 0), "cuMemAddressReserve");
    ledger_ = memory_ledger().state();
    granularity_bytes_ = gran;
    reserved_bytes_ = aligned;
    base_ = static_cast<std::uintptr_t>(ptr);
}

void Heap::ensure_reserved(std::size_t min_bytes) {
    if (base_ != 0 || (is_fallback_ && fallback_noted_)) return;
    CUDA_CHECK(cudaGetDevice(&device_));
    const std::size_t gran = (force_fallback_ || is_fallback_) ? 0 : vmm_granularity_bytes(device_);
    if (gran == 0) {
        enter_fallback();
        return;
    }
    const DriverApi& cu = driver();
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t max_alignable = std::numeric_limits<std::size_t>::max() - (gran - 1);
    if (min_bytes > max_alignable) throw std::bad_alloc();
    const std::size_t floor_bytes = math::align_up(std::max(min_bytes, gran), gran);
    const std::size_t desired =
        std::min(choose_default_reserve_bytes(total_bytes, min_bytes), max_alignable);
    std::size_t target = math::align_up(std::max(desired, floor_bytes), gran);
    CUdeviceptr ptr = 0;
    for (;;) {
        const CUresult r = cu.mem_address_reserve(&ptr, target, 0, 0, 0);
        if (r == CUDA_SUCCESS) {
            ledger_ = memory_ledger().state();
            granularity_bytes_ = gran;
            reserved_bytes_ = target;
            base_ = static_cast<std::uintptr_t>(ptr);
            return;
        }
        const std::size_t next = (r == CUDA_ERROR_OUT_OF_MEMORY)
                                     ? next_reserve_retry_bytes(target, floor_bytes, gran)
                                     : 0;
        if (next == 0) check_driver(r, "cuMemAddressReserve");
        target = next;
    }
}

void Heap::grow(std::size_t target_bytes, std::size_t chunk_bytes, bool is_elastic) {
    if (target_bytes == 0) return;
    ensure_reserved(target_bytes);
    if (is_fallback_) {
        if (!slabs_.empty()) {
            throw std::logic_error("cuda::Heap::grow: unsupported after fallback slab alloc");
        }
        if (base_ == 0) reserve(target_bytes);
        if (target_bytes > reserved_bytes_) throw std::bad_alloc();
        if (target_bytes > mapped_bytes_) mapped_bytes_ = target_bytes;
        return;
    }
    if (target_bytes > reserved_bytes_) throw std::bad_alloc();
    const std::size_t aligned_target = math::align_up(target_bytes, granularity_bytes_);
    if (aligned_target <= mapped_bytes_) return;
    const std::size_t remain = aligned_target - mapped_bytes_;
    const bool wddm = detail::is_wddm_device(device_);
    const std::size_t step =
        choose_vmm_grow_step_bytes(remain, chunk_bytes, granularity_bytes_, wddm, is_elastic);
    const std::size_t prev_chunks = handles_.size();
    const std::size_t start_offset = mapped_bytes_;
    const std::size_t extra_chunks = math::ceil_div(remain, step);
    const auto target_chunks = checked::add(prev_chunks, extra_chunks);
    handles_.reserve(target_chunks);
    chunk_bytes_.reserve(target_chunks);
    DeviceGuard guard(device_);
    bool access_granted = false;
    try {
        while (mapped_bytes_ < aligned_target) {
            const std::size_t delta = std::min(step, aligned_target - mapped_bytes_);
            VmmChunk chunk(delta, device_);
            chunk.map_only(checked::add(base_, mapped_bytes_));
            handles_.push_back(std::move(chunk));
            chunk_bytes_.push_back(delta);
            mapped_bytes_ += delta;
        }
        set_access_range(device_, checked::add(base_, start_offset), mapped_bytes_ - start_offset);
        access_granted = true;
        if (wddm) detail::sync_wddm_device(device_);
    } catch (...) {
        unmap_from(prev_chunks, access_granted);
        throw;
    }
}

void Heap::shrink(std::size_t target_bytes) {
    if (is_fallback_ || handles_.empty()) return;
    const std::size_t keep_bytes = std::max(target_bytes, used_bytes_);
    std::size_t keep_chunks = 0;
    std::size_t covered = 0;
    while (keep_chunks < chunk_bytes_.size() && covered < keep_bytes) {
        covered += chunk_bytes_[keep_chunks++];
    }
    unmap_from(keep_chunks);
}

void Heap::unmap_from(std::size_t keep_chunks, bool sync_device) {
    if (keep_chunks >= handles_.size()) return;
    DeviceGuard guard(device_);
    if (sync_device) {
        const cudaError_t sync_err = cudaDeviceSynchronize();  // perf-lint-ok: cold VMM teardown before cuMemUnmap
        CUDA_CHECK(sync_err);
    }
    while (handles_.size() > keep_chunks) {
        handles_.back().release();
        mapped_bytes_ -= chunk_bytes_.back();
        handles_.pop_back();
        chunk_bytes_.pop_back();
    }
}

std::vector<VmmChunk> Heap::detach_tail_chunks(std::size_t min_keep_bytes,
                                               std::size_t max_detach_bytes) {
    if (is_fallback_ || base_ == 0 || handles_.empty() || max_detach_bytes == 0) return {};
    const std::size_t keep_floor = std::max(used_bytes_, min_keep_bytes);
    std::size_t keep_chunks = handles_.size();
    std::size_t detach_bytes = 0;
    std::size_t rem_mapped = mapped_bytes_;
    while (keep_chunks > 0) {
        const std::size_t cb = chunk_bytes_[keep_chunks - 1];
        if (rem_mapped < cb || rem_mapped - cb < keep_floor) break;
        if (cb > max_detach_bytes - detach_bytes) break;
        rem_mapped -= cb;
        detach_bytes += cb;
        --keep_chunks;
    }
    if (keep_chunks >= handles_.size()) return {};

    DeviceGuard guard(device_);
    std::vector<VmmChunk> detached;
    detached.reserve(handles_.size() - keep_chunks);
    try {
        while (handles_.size() > keep_chunks) {
            handles_.back().unmap();
            detached.push_back(std::move(handles_.back()));
            mapped_bytes_ -= chunk_bytes_.back();
            handles_.pop_back();
            chunk_bytes_.pop_back();
        }
    } catch (...) {
        std::reverse(detached.begin(), detached.end());
        attach_tail_chunks(detached);
        throw;
    }
    std::reverse(detached.begin(), detached.end());
    return detached;
}

void Heap::attach_tail_chunks(std::vector<VmmChunk>&& chunks, bool sync_wddm) {
    attach_tail_chunks(chunks, sync_wddm);
}

void Heap::attach_tail_chunks(std::vector<VmmChunk>& chunks, bool sync_wddm) {
    if (chunks.empty()) return;
    if (is_fallback_) {
        throw std::logic_error("cuda::Heap::attach_tail_chunks: unsupported on fallback heap");
    }
    if (base_ == 0 || granularity_bytes_ == 0) {
        throw std::logic_error("cuda::Heap::attach_tail_chunks: heap VA is not reserved");
    }
    std::size_t total_add = 0;
    for (const VmmChunk& c : chunks) {
        if (c.handle == 0) {
            throw std::invalid_argument("cuda::Heap::attach_tail_chunks: empty VmmChunk handle");
        }
        if (c.device != device_) {
            throw std::invalid_argument("cuda::Heap::attach_tail_chunks: chunk device mismatch");
        }
        if (c.bytes == 0 || (c.bytes % granularity_bytes_) != 0) {
            throw std::invalid_argument(
                "cuda::Heap::attach_tail_chunks: chunk bytes not aligned to granularity");
        }
        if (c.bytes > std::numeric_limits<std::size_t>::max() - total_add) {
            throw std::bad_alloc();
        }
        total_add += c.bytes;
    }
    if (total_add > reserved_bytes_ - mapped_bytes_) {
        throw std::bad_alloc();
    }

    const auto total_chunks = checked::add(handles_.size(), chunks.size());
    handles_.reserve(total_chunks);
    chunk_bytes_.reserve(total_chunks);
    DeviceGuard guard(device_);
    std::size_t mapped_count = 0;
    const std::size_t start_offset = mapped_bytes_;
    std::size_t cursor = mapped_bytes_;
    try {
        for (auto& chunk : chunks) {
            chunk.map_only(checked::add(base_, cursor));
            ++mapped_count;
            cursor = checked::add(cursor, chunk.bytes);
        }
        set_access_range(device_, checked::add(base_, start_offset), cursor - start_offset);
        if (sync_wddm && detail::is_wddm_device(device_)) detail::sync_wddm_device(device_);
    } catch (...) {
        while (mapped_count) {
            try {
                chunks[--mapped_count].unmap();
            } catch (...) {
            }
        }
        throw;
    }
    for (auto& chunk : chunks) {
        chunk_bytes_.push_back(chunk.bytes);
        handles_.push_back(std::move(chunk));
    }
    chunks.clear();
    mapped_bytes_ = cursor;
}

void Heap::trim() { shrink(used_bytes_); }

void Heap::release() noexcept {
    NothrowDeviceGuard guard(device_);
    parked_host_.reset();
    parked_bytes_ = 0;
    parked_chunk_bytes_.clear();
    is_parked_ = false;
    if (is_fallback_) {
        contiguous_.reset();
        slabs_.clear();
        is_fallback_ = force_fallback_;
        fallback_noted_ = false;
    } else if (base_ != 0) {
        std::exception_ptr first_error;
        const bool skip_sync = is_fatal_error(cudaPeekAtLastError());
        try {
            unmap_from(0, !skip_sync);
        } catch (...) {
            first_error = std::current_exception();
            if (!handles_.empty()) {
                try {
                    unmap_from(0, false);
                } catch (...) {
                    handles_.clear();
                    chunk_bytes_.clear();
                }
            }
        }
        try {
            check_driver(driver().mem_address_free(CUdeviceptr(base_), reserved_bytes_),
                         "cuMemAddressFree");
        } catch (...) {
            if (!first_error) first_error = std::current_exception();
        }
        if (first_error) {
            try {
                std::rethrow_exception(first_error);
            } catch (const std::exception& error) {
                admission::Ledger::fail_cleanup(ledger_, error.what());
            } catch (...) {
                admission::Ledger::fail_cleanup(ledger_, "cuda::Heap::release failed");
            }
            handles_.clear();
            chunk_bytes_.clear();
        }
    } else {
        return;
    }
    base_ = 0;
    reserved_bytes_ = 0;
    mapped_bytes_ = 0;
    used_bytes_ = 0;
    granularity_bytes_ = 0;
}

void* Heap::fallback_slab_alloc(std::size_t bytes, std::size_t align_bytes) {
    for (auto it = slabs_.rbegin(); it != slabs_.rend(); ++it) {
        Slab& cur = *it;
        const auto base = reinterpret_cast<std::uintptr_t>(cur.storage.data());
        const auto aligned = checked::align_up(checked::add(base, cur.used_bytes), align_bytes);
        const auto end = checked::add(aligned - base, bytes);
        if (end <= cur.storage.bytes()) {
            used_bytes_ = checked::add(used_bytes_, end - cur.used_bytes);
            cur.used_bytes = end;
            return reinterpret_cast<void*>(aligned);
        }
    }
    const auto slab_bytes = std::max(fallback_padded_bytes(bytes, align_bytes), k_fallback_slab_bytes);
    DeviceGuard guard(device_);
    DeviceBuffer storage(slab_bytes);
    const auto base_addr = reinterpret_cast<std::uintptr_t>(storage.data());
    const auto aligned_addr = checked::align_up(base_addr, align_bytes);
    const auto slab_used = checked::add(aligned_addr - base_addr, bytes);
    const auto mapped = checked::add(mapped_bytes_, slab_bytes);
    const auto used = checked::add(used_bytes_, slab_used);
    slabs_.push_back({std::move(storage), slab_used});
    mapped_bytes_ = mapped;
    used_bytes_ = used;
    return reinterpret_cast<void*>(aligned_addr);
}

void* Heap::bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op) {
    if (bytes == 0) {
        throw std::invalid_argument(std::string("cuda::Heap::") + op + ": bytes must be nonzero");
    }
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument(std::string("cuda::Heap::") + op +
                                    ": align_bytes must be a power of two");
    }
    const std::size_t aligned_used =
        used_bytes_ == 0 ? 0 : math::align_up(used_bytes_, align_bytes);
    if (aligned_used < used_bytes_ ||
        bytes > std::numeric_limits<std::size_t>::max() - aligned_used) {
        throw std::bad_alloc();
    }
    ensure_reserved(aligned_used + bytes);
    if (is_fallback_) {
        if (base_ == 0 && commit) return fallback_slab_alloc(bytes, align_bytes);
        if (base_ == 0) reserve(fallback_padded_bytes(bytes, align_bytes));
    }
    const std::uintptr_t cur = base_ + used_bytes_;
    const std::uintptr_t aligned = math::align_up(cur, align_bytes);
    if (aligned < cur) throw std::bad_alloc();
    const std::size_t offset = aligned - base_;
    if (bytes > reserved_bytes_ || offset > reserved_bytes_ - bytes) throw std::bad_alloc();
    const std::size_t end = offset + bytes;
    if (commit && end > mapped_bytes_) grow(end, end - mapped_bytes_, false);
    used_bytes_ = end;
    return reinterpret_cast<void*>(base_ + offset);
}

void* Heap::alloc(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, true, "alloc");
}

void* Heap::reserve_slice(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, false, "reserve_slice");
}

bool Heap::can_park_to_host() const noexcept {
    return os::supports_vmm_ram_parking() && !is_fallback_ && base_ != 0;
}

bool Heap::park_to_host(Stream stream, std::size_t ram_floor_bytes) {
    if (is_parked_) return true;
    if (!can_park_to_host()) return false;
    if (mapped_bytes_ == 0) {
        parked_chunk_bytes_.clear();
        parked_bytes_ = 0;
        is_parked_ = true;
        return true;
    }
    refresh_host_memory();
    if (admission::available_ram_above_floor(&memory_ledger(), os::host_mem_info(),
                                             ram_floor_bytes) < mapped_bytes_) {
        return false;
    }

    PinnedHost host;
    try {
        host = PinnedHost::unpinned(mapped_bytes_);
    } catch (const admission::Exhausted&) {
        return false;
    }
    DeviceGuard guard(device_);
    auto sizes = chunk_bytes_;
    const std::size_t saved_bytes = mapped_bytes_;
    bool dma_started = false;
    try {
        dma_started = true;
        CUDA_CHECK(cudaMemcpyAsync(host.data(), base(), saved_bytes, cudaMemcpyDeviceToHost, stream));
        cuda::sync_setup(stream);
        dma_started = false;
        unmap_from(0);
    } catch (...) {
        if (dma_started) cuda::drain_teardown(stream);
        throw;
    }
    parked_host_ = std::move(host);
    parked_bytes_ = saved_bytes;
    parked_chunk_bytes_ = std::move(sizes);
    is_parked_ = true;
    return true;
}

bool Heap::restore_from_host(Stream stream) {
    if (!is_parked_) return true;
    if (parked_bytes_ == 0) {
        is_parked_ = false;
        return true;
    }
    if (!parked_host_ || !base_ || is_fallback_ || mapped_bytes_) {
        throw std::logic_error("invalid parked VMM heap");
    }
    DeviceGuard guard(device_);
    bool dma_started = false;
    auto rollback_mapped = [&]() noexcept {
        if (dma_started) cuda::drain_teardown(stream);
        try {
            unmap_from(0, !is_fatal_error(cudaPeekAtLastError()));
        } catch (...) {
        }
    };
    try {
        for (const auto delta : parked_chunk_bytes_) grow(checked::add(mapped_bytes_, delta), delta);
        dma_started = true;
        CUDA_CHECK(cudaMemcpyAsync(base(), parked_host_.data(), parked_bytes_, cudaMemcpyHostToDevice,
                                   stream));
        cuda::sync_setup(stream);
        dma_started = false;
    } catch (const admission::Exhausted&) {
        rollback_mapped();
        return false;
    } catch (...) {
        rollback_mapped();
        throw;
    }
    parked_host_.reset();
    parked_bytes_ = 0;
    parked_chunk_bytes_.clear();
    is_parked_ = false;
    return true;
}

}  // namespace seppia::cuda
