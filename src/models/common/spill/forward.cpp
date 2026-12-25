#include "models/common/spill_moe.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/stream.h"
#include "core/vmm.h"
#include "kernels/moe/spill_ring.h"
#include "models/common/elastic_vmm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::models {
namespace {

constexpr int k_pinned_ring_slots = 4;
constexpr int k_promo_stage_slots = 16;
static_assert((k_promo_stage_slots & (k_promo_stage_slots - 1)) == 0);
constexpr int k_pe128_tail_tokens = 256;
constexpr std::size_t k_prefill_io_stage_bytes = std::size_t{8} << 20;
constexpr int k_prefill_io_threads = 4;
constexpr std::size_t k_probe_h2d_bytes = std::size_t{16} << 20;
constexpr double k_default_pcie_gbps = 12.0;
constexpr float k_miss_ema_alpha = 0.2f;

std::size_t cache_bytes(const model::MoeCacheView& view, std::span<const int> counts) {
    std::size_t bytes = 0;
    for (const auto& plane : view.planes) {
        bytes = checked::add(bytes, model::moe_plane_target_bytes(plane, counts[plane.layer_index]));
    }
    return bytes;
}

double probe_pcie_h2d_gbps(int device_id, Stream stream) noexcept {
    constexpr int k_probe_shots = 4;
    try {
        cuda::DeviceGuard guard(device_id);
        auto pinned = cuda::try_pin(k_probe_h2d_bytes);
        if (!pinned.has_value()) {
            static std::once_flag note_once;
            std::call_once(note_once, [] {
                perf::state().note(
                    "spill_pcie_probe_default",
                    "spill_moe: PCIe H2D probe pin failed, falling back to default 12 GB/s");
            });
            return k_default_pcie_gbps;
        }
        void* const host_buf = pinned->data();
        cuda::DeviceBuffer dst(k_probe_h2d_bytes);
        std::memset(host_buf, 0x5A, k_probe_h2d_bytes);
        cuda::Event ev0 = cuda::Event::create(false);
        cuda::Event ev1 = cuda::Event::create(false);
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), host_buf, k_probe_h2d_bytes, cudaMemcpyHostToDevice,
                                   stream));
        double best_gbps = 0.0;
        for (int shot = 0; shot < k_probe_shots; ++shot) {
            ev0.record(stream);
            CUDA_CHECK(cudaMemcpyAsync(dst.data(), host_buf, k_probe_h2d_bytes,
                                       cudaMemcpyHostToDevice, stream));
            ev1.record(stream);
            cuda::sync_setup(stream);
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
            if (std::isfinite(ms) && ms > 1e-4f) {
                const double gbps = (static_cast<double>(k_probe_h2d_bytes) / 1e9) /
                                    (static_cast<double>(ms) * 1e-3);
                if (std::isfinite(gbps) && gbps > best_gbps) best_gbps = gbps;
            }
        }
        return best_gbps > 0.0 ? best_gbps : k_default_pcie_gbps;
    } catch (const std::exception&) {
        perf::state().note("spill_pcie_probe_fallback",
                           "PCIe bandwidth probe failed; using default throughput estimate");
        return k_default_pcie_gbps;
    }
}

void normalize_layer_desc(SpillMoeLayerDesc& d) noexcept {
    if (d.plane_strides[0u] == 0u && d.w13_stride_bytes > 0u) {
        d.plane_strides[0u] = d.w13_stride_bytes;
    }
    if (d.plane_strides[3u] == 0u && d.w2_stride_bytes > 0u) {
        d.plane_strides[3u] = d.w2_stride_bytes;
    }
    if (d.plane_files[0u] == nullptr && d.w13_file != nullptr) {
        d.plane_files[0u] = d.w13_file;
    }
    if (d.plane_files[3u] == nullptr && d.w2_file != nullptr) {
        d.plane_files[3u] = d.w2_file;
    }
    d.w13_stride_bytes = d.plane_strides[0u];
    d.w2_stride_bytes = d.plane_strides[3u];
    d.w13_file = d.plane_files[0u];
    d.w2_file = d.plane_files[3u];
}

std::size_t sum_plane_strides(const std::array<std::size_t, k_spill_planes>& strides) {
    std::size_t total = 0;
    for (const std::size_t s : strides) total = checked::add(total, s);
    return total;
}

std::size_t aligned_plane_slab_bytes(const std::array<std::size_t, k_spill_planes>& strides) {
    std::size_t total = 0;
    for (const std::size_t s : strides) {
        if (s > 0u) total = checked::add(total, checked::align_up(s, std::size_t{16}));
    }
    return total;
}

double probe_host_buffer_dram_gbps(const void* ptr, std::size_t bytes, int worker_count) noexcept {
    constexpr std::size_t k_min_probe_bytes = std::size_t{32} << 20;
    constexpr std::size_t k_max_probe_bytes = std::size_t{128} << 20;
    if (ptr == nullptr || bytes < k_min_probe_bytes ||
        (reinterpret_cast<std::uintptr_t>(ptr) % alignof(uint64_t)) != 0u) {
        return 0.0;
    }
    const std::size_t scan_bytes = std::min(bytes, k_max_probe_bytes) & ~std::size_t{63};
    const int n_workers = std::clamp(worker_count, 1, k_max_pool_workers);
    try {
        const auto* u64 = static_cast<const uint64_t*>(ptr);
        const std::size_t n_u64 = scan_bytes / sizeof(uint64_t);
        std::atomic<int> ready{0};
        std::atomic<int> done{0};
        std::atomic<bool> go{false};
        std::atomic<bool> abort_probe{false};
        std::atomic<uint64_t> sink{0};
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        struct JoinGuard {
            std::atomic<bool>& abort;
            std::vector<std::thread>& ts;
            ~JoinGuard() noexcept {
                abort.store(true, std::memory_order_release);
                for (std::thread& th : ts) {
                    if (th.joinable()) th.join();
                }
            }
        } join_guard{abort_probe, threads};
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() noexcept {
                const std::size_t beg =
                    (n_u64 * static_cast<std::size_t>(w)) / static_cast<std::size_t>(n_workers);
                const std::size_t end =
                    (n_u64 * static_cast<std::size_t>(w + 1)) / static_cast<std::size_t>(n_workers);
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire) &&
                       !abort_probe.load(std::memory_order_acquire)) {
                    os::cpu_relax();
                }
                if (abort_probe.load(std::memory_order_acquire)) return;
                uint64_t acc = 0;
                for (std::size_t i = beg; i < end; i += 8) acc += u64[i];
                sink.fetch_add(acc, std::memory_order_relaxed);
                done.fetch_add(1, std::memory_order_release);
            });
        }
        while (ready.load(std::memory_order_acquire) < n_workers) os::cpu_relax();
        const auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < n_workers) os::cpu_relax();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
        return (static_cast<double>(scan_bytes) / 1e9) / sec;
    } catch (const std::exception&) {
        perf::state().note("spill_dram_probe_fallback",
                           "host DRAM bandwidth probe failed; skipping DRAM probe");
        return 0.0;
    }
}

double probe_pool_cpu_gflops(ExpertPool& pool, const SpillMoeLayerDesc& desc,
                             int max_decode_rows) noexcept {
    try {
        const int rows = std::clamp(std::min(k_spill_tile_nt, max_decode_rows), 1,
                                    k_spill_max_decode_rows);
        const int active_experts = std::min({4, desc.shape.top_k, desc.shape.experts});
        if (active_experts <= 0 || desc.shape.hidden <= 0 || desc.shape.inter <= 0) return 0.0;
        const std::size_t pairs =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(desc.shape.top_k);
        std::vector<int32_t> ids(pairs, -1);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < active_experts; ++k) {
                ids[static_cast<std::size_t>(r) * static_cast<std::size_t>(desc.shape.top_k) +
                    static_cast<std::size_t>(k)] = k;
            }
        }
        std::vector<float> x(
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(desc.shape.hidden), 0.125f);
        std::vector<float> out(pairs * static_cast<std::size_t>(desc.shape.hidden), 0.0f);

        for (int w = 0; w < 2; ++w) {
            pool.run_layer(desc.host_experts, desc.shape, desc.plane_strides, rows, ids, x, out);
        }
        constexpr int k_iters = 5;
        double best_sec = std::numeric_limits<double>::infinity();
        for (int it = 0; it < k_iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            pool.run_layer(desc.host_experts, desc.shape, desc.plane_strides, rows, ids, x, out);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
            best_sec = std::min(best_sec, sec);
        }
        const double w13_r = static_cast<double>(
            kernels::w13_rows(desc.host_experts.gate_up, desc.shape.inter));
        const double flops_per_expert =
            2.0 * static_cast<double>(rows) * (w13_r + static_cast<double>(desc.shape.inter)) *
            static_cast<double>(desc.shape.hidden);
        const double total_flops = static_cast<double>(active_experts) * flops_per_expert;
        return (total_flops / 1e9) / best_sec;
    } catch (const std::exception&) {
        perf::state().note("spill_cpu_probe_fallback",
                           "CPU expert throughput probe failed; using default crossover");
        return 0.0;
    }
}

}  // namespace

struct SpillMoe::Impl {
    struct LayerRuntime {
        SpillMoeLayerDesc desc{};
        int max_slots = 0;
        int floor_slots = 0;
        int live_slots = 0;
        std::size_t tab_offset = 0;
        std::size_t log_offset = 0;
        std::array<cuda::Heap, k_spill_planes> plane_heaps;
        std::array<cuda::DeviceBuffer, k_spill_planes> plane_static_bufs;
        std::array<bool, k_spill_planes> plane_is_vmm{};
        cuda::DeviceBuffer shared_w13_suh_dev;
        LayerLruState lru;
        cuda::Event done_ev;
        cuda::Event promo_ev;
        bool has_done_ev = false;
        bool promo_in_flight = false;
        std::vector<PromoClaim> queued_claims;
        std::vector<PromoClaim> active_claims;

        void* plane_dev_base(std::size_t p) const noexcept {
            if (p == 1u && shared_w13_suh_dev.data() != nullptr) return shared_w13_suh_dev.data();
            if (plane_is_vmm[p]) return plane_heaps[p].base();
            return plane_static_bufs[p].data();
        }

        std::size_t mapped_vmm_bytes() const noexcept {
            std::size_t total = 0;
            for (std::size_t p = 0; p < k_spill_planes; ++p) {
                if (plane_is_vmm[p]) total += plane_heaps[p].mapped_bytes();
            }
            return total;
        }
    };

    struct PrefillState {
        bool active = false;
        Stream stream = nullptr;
        std::array<std::array<cuda::DeviceBuffer, k_spill_planes>, 2> plane_bufs;
        std::vector<int32_t> miss_map;
        cuda::DeviceBuffer miss_map_all_dev;
        cuda::DeviceBuffer pe128_dev;
        std::array<cuda::Event, 2> ready_ev;
        std::array<cuda::Event, 2> done_ev;
        std::array<cuda::PinnedHost, 2> io_stage_pin;
        std::array<cuda::Event, 2> io_stage_ev;
        std::array<bool, 2> io_stage_in_flight{false, false};
        int io_stage_cursor = 0;
        std::array<int, 2> bank_layer{-1, -1};
        std::array<int, 2> bank_wave{-1, -1};
        std::array<bool, 2> bank_used{false, false};
        std::array<bool, 2> bank_done_recorded{false, false};
        int active_layer = -1;
        std::vector<std::vector<int32_t>> off_experts;
        std::vector<std::size_t> pe128_offsets;
        std::size_t pe128_total_elems = 0;
        std::vector<int> pe128_tokens;
        std::vector<int> pe128_cursor;
        std::vector<int> restore_slots;
        std::vector<void*> batch_dst;
        std::vector<const void*> batch_src;
        std::vector<std::size_t> batch_len;
        bool batch_copy_ok = true;

    };

    SpillMoeConfig cfg{};
    gpu::Facts facts{};
    cuda::VmmReservoir* reservoir = nullptr;
    std::vector<LayerRuntime> layers;

    int max_hidden = 0;
    int max_inter = 0;
    int max_top_k = 0;
    int max_experts = 0;
    int crossover_tokens = 256;
    CrossoverInput crossover_input{};
    double measured_pcie_gbps = k_default_pcie_gbps;
    std::size_t total_tab_elems = 0;
    std::size_t total_log_elems = 0;
    std::size_t initial_vmm_bytes = 0;
    std::size_t lent_bytes = 0;
    bool is_fallback_vmm = false;

    cuda::OwnedStream copy_stream;
    cuda::Event log_done_ev;
    Stream bound_compute_stream = nullptr;

    cuda::DeviceBuffer d_tab_all;
    cuda::DeviceBuffer d_log_all;
    cuda::DeviceBuffer d_seq;
    cuda::DeviceBuffer d_merge_state;
    std::array<cuda::PinnedHost, k_pinned_ring_slots> ring_tab_host;
    std::array<cuda::Event, k_pinned_ring_slots> ring_ev;
    std::array<bool, k_pinned_ring_slots> ring_used{};
    uint64_t ring_cursor = 0;

    std::array<cuda::PinnedHost, k_promo_stage_slots> promo_stage_host;
    std::array<cuda::Event, k_promo_stage_slots> promo_stage_ev;
    std::array<bool, k_promo_stage_slots> promo_stage_used{};
    int promo_stage_count = 0;
    uint64_t promo_stage_cursor = 0;
    std::size_t promo_layer_cursor = 0;

    cuda::PinnedHost h_log_all;
    bool log_in_flight = false;

    cuda::MappedHost bell_mapped;
    cuda::MappedHost ids_mapped;
    cuda::MappedHost x_mapped;
    cuda::MappedHost out_mapped;

    std::unique_ptr<ExpertPool> pool;

    std::mutex server_mu;
    std::condition_variable server_cv;
    std::condition_variable server_idle_cv;
    bool server_in_window = false;
    std::atomic<bool> window_active{false};
    std::atomic<bool> stop_server{false};
    std::atomic<uint32_t> last_served_ticket{0};
    std::mutex err_mu;
    std::exception_ptr server_err;
    std::thread server_thread;

    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_cpu_misses{0};
    std::atomic<uint64_t> stat_promotions{0};
    std::atomic<float> miss_frac_ema{0.0f};

    PrefillState prefill;

    struct WindowCloseGuard {
        Impl& impl;
        bool committed = false;
        void commit() noexcept {
            committed = true;
            impl.window_active.store(false, std::memory_order_release);
        }
        ~WindowCloseGuard() noexcept {
            if (!committed) {
                if (impl.bell_mapped) {
                    std::atomic_ref<uint32_t>(impl.bell_host()->abort)
                        .store(1u, std::memory_order_release);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                }
                impl.window_active.store(false, std::memory_order_release);
            }
        }
    };

    kernels::moe::MoeBell* bell_host() noexcept {
        return reinterpret_cast<kernels::moe::MoeBell*>(bell_mapped.data());
    }
    kernels::moe::MoeBell* bell_dev() noexcept {
        return reinterpret_cast<kernels::moe::MoeBell*>(bell_mapped.device_ptr());
    }
    int32_t* ids_host_ptr() noexcept { return reinterpret_cast<int32_t*>(ids_mapped.data()); }
    int32_t* ids_dev_ptr() noexcept { return reinterpret_cast<int32_t*>(ids_mapped.device_ptr()); }
    float* x_host_ptr() noexcept { return reinterpret_cast<float*>(x_mapped.data()); }
    float* x_dev_ptr() noexcept { return reinterpret_cast<float*>(x_mapped.device_ptr()); }
    float* out_host_ptr() noexcept { return reinterpret_cast<float*>(out_mapped.data()); }
    float* out_dev_ptr() noexcept { return reinterpret_cast<float*>(out_mapped.device_ptr()); }

    void check_server_error() {
        std::lock_guard lk(err_mu);
        if (server_err) {
            std::rethrow_exception(server_err);
        }
    }

    void start_server_thread() {
        server_thread = std::thread([this]() noexcept { server_loop(); });
    }

    void server_loop() noexcept {
        auto* bell = bell_host();
        std::atomic_ref<uint32_t> ring_ticket(bell->ring_ticket);
        std::atomic_ref<uint32_t> done_ticket(bell->done_ticket);
        std::atomic_ref<uint32_t> abort_flag(bell->abort);

        while (true) {
            {
                std::unique_lock lk(server_mu);
                server_in_window = false;
                server_idle_cv.notify_all();
                server_cv.wait(lk, [&]() noexcept {
                    return stop_server.load(std::memory_order_acquire) ||
                           window_active.load(std::memory_order_acquire);
                });
                if (stop_server.load(std::memory_order_acquire)) break;
                server_in_window = true;
            }

            while (window_active.load(std::memory_order_acquire) &&
                   !stop_server.load(std::memory_order_acquire)) {
                if (abort_flag.load(std::memory_order_acquire) != 0u) {
                    os::cpu_relax();
                    continue;
                }
                const uint32_t ticket = ring_ticket.load(std::memory_order_acquire);
                const uint32_t prev = last_served_ticket.load(std::memory_order_relaxed);
                if (ticket == 0u || ticket == prev) {
                    os::cpu_relax();
                    continue;
                }
                try {
                    const uint32_t meta = bell->meta;
                    const int layer = static_cast<int>((meta >> 8) & 0xFFu);
                    const int rows = static_cast<int>(meta >> 16);
                    SEPPIA_CHECK(layer >= 0 && static_cast<std::size_t>(layer) < layers.size(),
                                 "SpillMoe::server_loop: layer index out of range");
                    SEPPIA_CHECK(rows > 0 && rows <= cfg.max_decode_rows,
                                 "SpillMoe::server_loop: row count out of range");
                    const LayerRuntime& lr = layers[static_cast<std::size_t>(layer)];
                    const std::size_t pairs =
                        static_cast<std::size_t>(rows) * static_cast<std::size_t>(lr.desc.shape.top_k);
                    const int32_t* ids_h = ids_host_ptr();
                    uint64_t missed_pairs = 0;
                    for (std::size_t i = 0; i < pairs; ++i) {
                        if (ids_h[i] >= 0) ++missed_pairs;
                    }
                    pool->run_layer(
                        lr.desc.host_experts, lr.desc.shape, lr.desc.plane_strides, rows,
                        std::span<const int32_t>(ids_h, pairs),
                        std::span<const float>(x_host_ptr(), static_cast<std::size_t>(rows) *
                                                                 static_cast<std::size_t>(lr.desc.shape.hidden)),
                        std::span<float>(out_host_ptr(),
                                         pairs * static_cast<std::size_t>(lr.desc.shape.hidden)));
                    stat_cpu_misses.fetch_add(missed_pairs, std::memory_order_relaxed);
                    last_served_ticket.store(ticket, std::memory_order_relaxed);
                    done_ticket.store(ticket, std::memory_order_release);
                } catch (...) {
                    {
                        std::lock_guard lk(err_mu);
                        if (!server_err) server_err = std::current_exception();
                    }
                    abort_flag.store(1u, std::memory_order_release);
                    window_active.store(false, std::memory_order_release);
                    break;
                }
            }
        }
    }

    void upload_slot_tables_async(Stream stream) {
        const std::size_t slot = static_cast<std::size_t>(ring_cursor & (k_pinned_ring_slots - 1));
        if (ring_used[slot]) {
            cuda::sync_stage(ring_ev[slot]);
        }
        auto* dst = reinterpret_cast<int32_t*>(ring_tab_host[slot].data());
        for (LayerRuntime& lr : layers) {
            const std::span<const int32_t> tab = lr.lru.expert_to_slot();
            std::memcpy(dst + lr.tab_offset, tab.data(), tab.size() * sizeof(int32_t));
            lr.lru.clear_dirty();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tab_all.data(), dst, total_tab_elems * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        ring_ev[slot].record(stream);
        ring_used[slot] = true;
        ++ring_cursor;
    }

    std::size_t ready_promo_stage_slots() const noexcept {
        if (promo_stage_count <= 0) return 0u;
        const auto n = static_cast<uint64_t>(promo_stage_count);
        std::size_t ready = 0;
        for (int k = 0; k < promo_stage_count; ++k) {
            const std::size_t slot =
                static_cast<std::size_t>((promo_stage_cursor + static_cast<uint64_t>(k)) % n);
            if (promo_stage_used[slot] && !promo_stage_ev[slot].is_ready()) break;
            ++ready;
        }
        return ready;
    }

    void copy_expert_to_vram_async(const LayerRuntime& lr, int expert_id, int dst_slot,
                                   Stream stream) {
        if (lr.desc.is_host_unpinned && promo_stage_count > 0) {
            const std::size_t slot = static_cast<std::size_t>(
                promo_stage_cursor % static_cast<uint64_t>(promo_stage_count));
            if (promo_stage_used[slot]) {
                cuda::sync_stage(promo_stage_ev[slot]);
            }
            std::byte* stage_base = promo_stage_host[slot].data();
            std::size_t stage_off = 0;
            for (std::size_t p = 0; p < k_spill_planes; ++p) {
                const std::size_t stride = lr.desc.plane_strides[p];
                if (stride == 0u) continue;
                const auto* src_p =
                    static_cast<const std::byte*>(expert_plane_ptr(lr.desc.host_experts, p)) +
                    static_cast<std::size_t>(expert_id) * stride;
                auto* dst_p = static_cast<std::byte*>(lr.plane_dev_base(p)) +
                              static_cast<std::size_t>(dst_slot) * stride;
                std::byte* stage_p = stage_base + stage_off;
                std::memcpy(stage_p, src_p, stride);
                CUDA_CHECK(
                    cudaMemcpyAsync(dst_p, stage_p, stride, cudaMemcpyHostToDevice, stream));
                stage_off += math::align_up(stride, std::size_t{16});
            }
            promo_stage_ev[slot].record(stream);
            promo_stage_used[slot] = true;
            ++promo_stage_cursor;
            return;
        }
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            const std::size_t stride = lr.desc.plane_strides[p];
            if (stride == 0u) continue;
            const auto* src_p =
                static_cast<const std::byte*>(expert_plane_ptr(lr.desc.host_experts, p)) +
                static_cast<std::size_t>(expert_id) * stride;
            auto* dst_p = static_cast<std::byte*>(lr.plane_dev_base(p)) +
                          static_cast<std::size_t>(dst_slot) * stride;
            CUDA_CHECK(cudaMemcpyAsync(dst_p, src_p, stride, cudaMemcpyHostToDevice, stream));
        }
    }

    void warm_experts_batch_async(const LayerRuntime& lr,
                                  std::span<const std::pair<int32_t, int>> list, Stream stream) {
        if (list.empty()) return;
        bool has_any_file = false;
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            if (lr.desc.plane_strides[p] > 0u && lr.desc.plane_files[p] != nullptr) {
                has_any_file = true;
                break;
            }
        }
        if (!lr.desc.is_host_unpinned || !has_any_file || promo_stage_count <= 0) {
            for (const auto& [eid, dst_slot] : list) {
                copy_expert_to_vram_async(lr, eid, dst_slot, stream);
            }
            return;
        }
        const std::size_t batch_cap =
            std::min(static_cast<std::size_t>(std::max(1, promo_stage_count / 2)),
                     static_cast<std::size_t>(promo_stage_count));
        const auto stage_n = static_cast<uint64_t>(promo_stage_count);

        struct Item {
            std::array<std::optional<std::size_t>, k_spill_planes> file_offs{};
            std::size_t slot = 0;
            int32_t expert_id = 0;
            int dst_slot = 0;
        };
        std::vector<Item> batch;
        batch.reserve(batch_cap);
        std::vector<std::pair<int32_t, int>> unmapped_deferred;

        const auto stage_item = [&](const Item& it) {
            std::byte* stage_base = promo_stage_host[it.slot].data();
            std::size_t stage_off = 0;
            for (std::size_t p = 0; p < k_spill_planes; ++p) {
                const std::size_t stride = lr.desc.plane_strides[p];
                if (stride == 0u) continue;
                std::byte* stage_p = stage_base + stage_off;
                if (it.file_offs[p].has_value() && lr.desc.plane_files[p] != nullptr) {
                    lr.desc.plane_files[p]->read_cached(*it.file_offs[p], stage_p, stride);
                } else {
                    const auto* src_p =
                        static_cast<const std::byte*>(expert_plane_ptr(lr.desc.host_experts, p)) +
                        static_cast<std::size_t>(it.expert_id) * stride;
                    std::memcpy(stage_p, src_p, stride);
                }
                stage_off += math::align_up(stride, std::size_t{16});
            }
        };

        for (std::size_t base = 0; base < list.size();) {
            batch.clear();
            while (base < list.size() && batch.size() < batch_cap) {
                const auto [eid, dst_slot] = list[base++];
                Item it{};
                it.expert_id = eid;
                it.dst_slot = dst_slot;
                bool any_mapped = false;
                for (std::size_t p = 0; p < k_spill_planes; ++p) {
                    const std::size_t stride = lr.desc.plane_strides[p];
                    if (stride == 0u || lr.desc.plane_files[p] == nullptr) continue;
                    const auto* src_p =
                        static_cast<const std::byte*>(expert_plane_ptr(lr.desc.host_experts, p)) +
                        static_cast<std::size_t>(eid) * stride;
                    it.file_offs[p] = lr.desc.plane_files[p]->offset_of(src_p, stride);
                    if (it.file_offs[p].has_value()) any_mapped = true;
                }
                if (!any_mapped) {
                    unmapped_deferred.emplace_back(eid, dst_slot);
                    continue;
                }
                const std::size_t slot = static_cast<std::size_t>(promo_stage_cursor % stage_n);
                ++promo_stage_cursor;
                if (promo_stage_used[slot]) {
                    cuda::sync_stage(promo_stage_ev[slot]);
                    promo_stage_used[slot] = false;
                }
                it.slot = slot;
                batch.push_back(it);
            }
            if (batch.empty()) continue;

            const int n_threads = std::min(k_prefill_io_threads, static_cast<int>(batch.size()));
            if (n_threads <= 1) {
                stage_item(batch[0]);
            } else {
                std::mutex err_m;
                std::exception_ptr read_err = nullptr;
                std::vector<std::thread> workers;
                workers.reserve(static_cast<std::size_t>(n_threads));
                struct JoinGuard {
                    std::vector<std::thread>& threads;
                    ~JoinGuard() noexcept {
                        for (std::thread& th : threads) {
                            if (th.joinable()) th.join();
                        }
                    }
                } join_guard{workers};
                for (int t = 0; t < n_threads; ++t) {
                    workers.emplace_back([&, t]() {
                        try {
                            for (std::size_t i = static_cast<std::size_t>(t); i < batch.size();
                                 i += static_cast<std::size_t>(n_threads)) {
                                stage_item(batch[i]);
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_m);
                            if (!read_err) read_err = std::current_exception();
                        }
                    });
                }
                for (auto& w : workers) w.join();
                if (read_err) std::rethrow_exception(read_err);
            }

            for (const Item& it : batch) {
                std::byte* stage_base = promo_stage_host[it.slot].data();
                std::size_t stage_off = 0;
                bool queued = false;
                try {
                    for (std::size_t p = 0; p < k_spill_planes; ++p) {
                        const std::size_t stride = lr.desc.plane_strides[p];
                        if (stride == 0u) continue;
                        auto* dst_p = static_cast<std::byte*>(lr.plane_dev_base(p)) +
                                      static_cast<std::size_t>(it.dst_slot) * stride;
                        queued = true;
                        CUDA_CHECK(cudaMemcpyAsync(dst_p, stage_base + stage_off, stride,
                                                   cudaMemcpyHostToDevice, stream));
                        stage_off += math::align_up(stride, std::size_t{16});
                    }
                    promo_stage_ev[it.slot].record(stream);
                    promo_stage_used[it.slot] = true;
                } catch (...) {
                    if (queued) cuda::drain_teardown(stream);
                    throw;
                }
            }
        }

        for (const auto& [eid, dst_slot] : unmapped_deferred) {
            copy_expert_to_vram_async(lr, eid, dst_slot, stream);
        }
    }

    void wait_server_idle() noexcept {
        std::unique_lock lk(server_mu);
        server_idle_cv.wait(lk, [&]() noexcept { return !server_in_window; });
    }

    static void clear_layer_claims(LayerRuntime& lr) noexcept {
        lr.lru.cancel_in_flight();
        lr.promo_in_flight = false;
        lr.queued_claims.clear();
        lr.active_claims.clear();
    }

    std::size_t current_off_gpu_bytes() const noexcept {
        std::size_t total = 0;
        for (const LayerRuntime& lr : layers) {
            if (lr.desc.is_drafter_layer) continue;
            const std::span<const int32_t> tab = lr.lru.expert_to_slot();
            std::size_t off_n = 0;
            for (int32_t s : tab) {
                if (s < 0) ++off_n;
            }
            std::size_t slab = 0;
            for (const std::size_t stride : lr.desc.plane_strides) slab += stride;
            total += off_n * slab;
        }
        return total;
    }

    int layer_wave_count(int layer_idx) const noexcept {
        if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= prefill.off_experts.size()) {
            return 1;
        }
        const auto off_n = prefill.off_experts[static_cast<std::size_t>(layer_idx)].size();
        if (off_n == 0u) return 1;
        return checked::narrow<int>(
            math::ceil_div(off_n, static_cast<std::size_t>(k_spill_prefill_stage_wave_slots)));
    }

    int find_first_non_drafter_layer(int start_layer) const noexcept {
        for (int l = std::max(0, start_layer); l < static_cast<int>(layers.size()); ++l) {
            if (!layers[static_cast<std::size_t>(l)].desc.is_drafter_layer) return l;
        }
        return -1;
    }

    std::pair<int, int> find_next_wave(int layer_idx, int wave_idx) const noexcept {
        if (wave_idx + 1 < layer_wave_count(layer_idx)) return {layer_idx, wave_idx + 1};
        const int next_layer = find_first_non_drafter_layer(layer_idx + 1);
        return next_layer >= 0 ? std::pair{next_layer, 0} : std::pair{-1, -1};
    }

    bool copy_file_run_pinned(const os::MappedFile& file, const std::byte* src_ptr,
                              std::byte* dst_dev, std::size_t total_bytes) {
        if (total_bytes == 0) return true;
        const auto base_off = file.offset_of(src_ptr, total_bytes);
        if (!base_off.has_value()) return false;
        const std::size_t stage_cap =
            std::min(prefill.io_stage_pin[0].bytes(), prefill.io_stage_pin[1].bytes());
        if (stage_cap == 0) return false;
        for (std::size_t off = 0; off < total_bytes;) {
            const std::size_t chunk = std::min(stage_cap, total_bytes - off);
            const int slot = prefill.io_stage_cursor;
            prefill.io_stage_cursor ^= 1;
            if (prefill.io_stage_in_flight[slot]) {
                cuda::sync_stage(prefill.io_stage_ev[slot]);
                prefill.io_stage_in_flight[slot] = false;
            }
            auto* const host_dst = static_cast<std::byte*>(prefill.io_stage_pin[slot].data());
            const std::size_t file_off = *base_off + off;
            const int n_threads = (chunk >= (std::size_t{4} << 20)) ? k_prefill_io_threads : 1;
            if (n_threads <= 1) {
                file.read_cached(file_off, host_dst, chunk);
            } else {
                std::mutex err_m;
                std::exception_ptr read_err = nullptr;
                std::vector<std::thread> workers;
                workers.reserve(static_cast<std::size_t>(n_threads));
                struct JoinGuard {
                    std::vector<std::thread>& ts;
                    ~JoinGuard() noexcept {
                        for (std::thread& th : ts) {
                            if (th.joinable()) th.join();
                        }
                    }
                } join_guard{workers};
                for (int t = 0; t < n_threads; ++t) {
                    const std::size_t beg =
                        (chunk * static_cast<std::size_t>(t)) / static_cast<std::size_t>(n_threads);
                    const std::size_t end = (chunk * static_cast<std::size_t>(t + 1)) /
                                            static_cast<std::size_t>(n_threads);
                    workers.emplace_back([&, beg, end]() noexcept {
                        try {
                            file.read_cached(file_off + beg, host_dst + beg, end - beg);
                        } catch (...) {
                            std::lock_guard lk(err_m);
                            if (!read_err) read_err = std::current_exception();
                        }
                    });
                }
                for (std::thread& th : workers) {
                    if (th.joinable()) th.join();
                }
                if (read_err) std::rethrow_exception(read_err);
            }
            CUDA_CHECK(cudaMemcpyAsync(dst_dev + off, host_dst, chunk, cudaMemcpyHostToDevice,
                                       copy_stream.get()));
            prefill.io_stage_ev[slot].record(copy_stream.get());
            prefill.io_stage_in_flight[slot] = true;
            off += chunk;
        }
        return true;
    }

    void prefetch_prefill_bank(int bank, int layer_idx, int wave_idx) {
        const LayerRuntime& lr = layers[static_cast<std::size_t>(layer_idx)];
        const auto& off = prefill.off_experts[static_cast<std::size_t>(layer_idx)];
        const std::size_t start =
            static_cast<std::size_t>(wave_idx) * k_spill_prefill_stage_wave_slots;
        const std::size_t count =
            start < off.size()
                ? std::min<std::size_t>(k_spill_prefill_stage_wave_slots, off.size() - start)
                : std::size_t{0};
        const std::span<const int32_t> slice(off.data() + start, count);

        std::array<bool, k_spill_planes> plane_copied{};
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            const std::size_t stride = lr.desc.plane_strides[p];
            if (stride == 0u) {
                plane_copied[p] = true;
                continue;
            }
            SEPPIA_CHECK(slice.size() * stride <= prefill.plane_bufs[bank][p].bytes(),
                         "SpillMoe::prefetch_prefill_bank: stage bank overflow");
            if (lr.desc.is_host_unpinned && lr.desc.plane_files[p] != nullptr &&
                prefill.io_stage_pin[0] && prefill.io_stage_pin[1]) {
                auto* dst_p = static_cast<std::byte*>(prefill.plane_bufs[bank][p].data());
                const auto* src_p =
                    static_cast<const std::byte*>(expert_plane_ptr(lr.desc.host_experts, p));
                bool ok = true;
                for_each_contiguous_run(slice, [&](const ContiguousRun& run) {
                    if (!ok) return;
                    if (!copy_file_run_pinned(*lr.desc.plane_files[p],
                                              src_p + run.src_offset * stride,
                                              dst_p + run.dst_offset * stride,
                                              run.count * stride)) {
                        ok = false;
                    }
                });
                plane_copied[p] = ok;
            }
        }

        bool has_remaining = false;
        for (bool done : plane_copied) {
            if (!done) {
                has_remaining = true;
                break;
            }
        }
        if (has_remaining) {
#if CUDART_VERSION >= 12080
            bool used_batch = false;
            if (prefill.batch_copy_ok) {
                prefill.batch_dst.clear();
                prefill.batch_src.clear();
                prefill.batch_len.clear();
                for (std::size_t p = 0; p < k_spill_planes; ++p) {
                    if (plane_copied[p]) continue;
                    const std::size_t stride = lr.desc.plane_strides[p];
                    auto* dst_p = static_cast<std::byte*>(prefill.plane_bufs[bank][p].data());
                    const auto* src_p =
                        static_cast<const std::byte*>(expert_plane_ptr(lr.desc.host_experts, p));
                    for_each_contiguous_run(slice, [&](const ContiguousRun& run) {
                        prefill.batch_dst.push_back(dst_p + run.dst_offset * stride);
                        prefill.batch_src.push_back(src_p + run.src_offset * stride);
                        prefill.batch_len.push_back(run.count * stride);
                    });
                }
                if (!prefill.batch_dst.empty()) {
                    cudaMemcpyAttributes attr{};
                    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                    attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
                    std::size_t attr_idx = 0;
#if CUDART_VERSION >= 13000
                    const cudaError_t berr = cudaMemcpyBatchAsync(
                        prefill.batch_dst.data(), prefill.batch_src.data(),
                        prefill.batch_len.data(), prefill.batch_dst.size(), &attr, &attr_idx, 1u,
                        copy_stream.get());
#else
                    std::size_t fail_idx = 0;
                    const cudaError_t berr = cudaMemcpyBatchAsync(
                        prefill.batch_dst.data(), prefill.batch_src.data(),
                        prefill.batch_len.data(), prefill.batch_dst.size(), &attr, &attr_idx, 1u,
                        &fail_idx, copy_stream.get());
#endif
                    if (berr == cudaSuccess) {
                        used_batch = true;
                    } else {
                        (void)cudaGetLastError();
                        prefill.batch_copy_ok = false;
                        perf::state().note(
                            "spill_batch_copy_fallback",
                            "cudaMemcpyBatchAsync rejected; falling back to per-run H2D");
                    }
                } else {
                    used_batch = true;
                }
            }
            if (!used_batch)
#endif
            {
                for (std::size_t p = 0; p < k_spill_planes; ++p) {
                    if (plane_copied[p]) continue;
                    const std::size_t stride = lr.desc.plane_strides[p];
                    auto* dst_p = static_cast<std::byte*>(prefill.plane_bufs[bank][p].data());
                    const auto* src_p =
                        static_cast<const std::byte*>(expert_plane_ptr(lr.desc.host_experts, p));
                    for_each_contiguous_run(slice, [&](const ContiguousRun& run) {
                        CUDA_CHECK(cudaMemcpyAsync(dst_p + run.dst_offset * stride,
                                                   src_p + run.src_offset * stride,
                                                   run.count * stride, cudaMemcpyHostToDevice,
                                                   copy_stream.get()));
                    });
                }
            }
        }
        prefill.ready_ev[bank].record(copy_stream.get());
        prefill.bank_layer[bank] = layer_idx;
        prefill.bank_wave[bank] = wave_idx;
        prefill.bank_used[bank] = true;
        prefill.bank_done_recorded[bank] = false;
    }

    void schedule_prefetch_into(int bank, int target_layer, int target_wave,
                                Stream compute_stream) {
        if (prefill.bank_layer[bank] == target_layer && prefill.bank_wave[bank] == target_wave) {
            return;
        }
        if (prefill.bank_used[bank]) {
            if (!prefill.bank_done_recorded[bank] && compute_stream != nullptr) {
                prefill.done_ev[bank].record(compute_stream);
            }
            if (prefill.bank_done_recorded[bank] || compute_stream != nullptr) {
                prefill.done_ev[bank].wait(copy_stream.get());
            }
            prefill.bank_done_recorded[bank] = false;
        }
        prefetch_prefill_bank(bank, target_layer, target_wave);
    }

    kernels::Expert prepare_prefill_wave(int layer_idx, int wave_idx, Stream compute_stream) {
        cuda::DeviceGuard dev_guard(cfg.device_id);
        prefill.stream = compute_stream;

        int bank = -1;
        for (int b = 0; b < 2; ++b) {
            if (prefill.bank_layer[b] == layer_idx && prefill.bank_wave[b] == wave_idx) {
                bank = b;
                break;
            }
        }
        if (bank < 0) {
            const auto [next_layer, next_wave] = find_next_wave(layer_idx, wave_idx);
            bank = (next_layer >= 0 && prefill.bank_layer[0] == next_layer &&
                    prefill.bank_wave[0] == next_wave)
                       ? 1
                       : 0;
            schedule_prefetch_into(bank, layer_idx, wave_idx, compute_stream);
        }

        prefill.ready_ev[bank].wait(compute_stream);
        const auto& lr = layers[static_cast<std::size_t>(layer_idx)];
        return build_staged_expert_view(lr, bank);
    }

    kernels::Expert build_staged_expert_view(const LayerRuntime& lr, int bank) const noexcept {
        kernels::Expert staged = lr.desc.host_experts;
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            if (p == 1u && lr.shared_w13_suh_dev.data() != nullptr) {
                staged.w13_scale = lr.shared_w13_suh_dev.data();
            } else if (lr.desc.plane_strides[p] > 0u) {
                set_expert_plane_ptr(staged, p, prefill.plane_bufs[bank][p].data());
            }
        }
        return staged;
    }

    void finish_prefill_wave(int layer_idx, int wave_idx, Stream compute_stream) {
        cuda::DeviceGuard dev_guard(cfg.device_id);
        prefill.stream = compute_stream;
        int bank = -1;
        for (int b = 0; b < 2; ++b) {
            if (prefill.bank_layer[b] == layer_idx && prefill.bank_wave[b] == wave_idx) {
                bank = b;
                break;
            }
        }
        if (bank < 0) return;
        if (compute_stream != nullptr) {
            prefill.done_ev[bank].record(compute_stream);
            prefill.bank_done_recorded[bank] = true;
        }
        const auto [next_layer, next_wave] = find_next_wave(layer_idx, wave_idx);
        if (next_layer >= 0) {
            schedule_prefetch_into(bank ^ 1, next_layer, next_wave, compute_stream);
        }
    }

    std::size_t current_mapped_bytes() const noexcept {
        std::size_t total = 0;
        for (const LayerRuntime& lr : layers) {
            total += lr.mapped_vmm_bytes();
        }
        return total;
    }

    void end_prefill(SpillMoe* owner = nullptr) noexcept {
        if (!prefill.active) return;
        if (!owner) {
            cuda::NothrowDeviceGuard dev_guard(cfg.device_id);
            if (prefill.stream != nullptr) cuda::drain_teardown(prefill.stream);
            cuda::drain_teardown(copy_stream.get());
            prefill.pe128_tokens.assign(layers.size(), 0);
            prefill.pe128_cursor.assign(layers.size(), 0);
            prefill.off_experts.clear();
            prefill.bank_layer.fill(-1);
            prefill.bank_wave.fill(-1);
            prefill.bank_done_recorded.fill(false);
            prefill.io_stage_in_flight.fill(false);
            prefill.io_stage_pin = {};
            prefill.active_layer = -1;
            prefill.active = false;
            prefill.stream = nullptr;
            return;
        }
        try {
            cuda::DeviceGuard dev_guard(cfg.device_id);
            cuda::sync_setup(prefill.stream);
            cuda::sync_setup(copy_stream.get());

            bool has_pe128 = false;
            for (int tok : prefill.pe128_tokens) {
                if (tok > 0) {
                    has_pe128 = true;
                    break;
                }
            }
            std::vector<int32_t> pe128_all;
            if (has_pe128 && prefill.pe128_dev.data() != nullptr && prefill.pe128_total_elems > 0) {
                pe128_all.resize(prefill.pe128_total_elems);
                CUDA_CHECK(cudaMemcpyAsync(pe128_all.data(), prefill.pe128_dev.data(),
                                           prefill.pe128_total_elems * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, copy_stream.get()));
                cuda::sync_download(copy_stream.get());
            }
            if (!prefill.restore_slots.empty()) {
                owner->restore_slots(prefill.restore_slots, prefill.stream, nullptr);
            }

            bool any_sync_warm = false;
            bool any_tab_dirty = false;

            std::vector<float> scores;
            std::vector<int32_t> linear_ids;
            std::vector<int> expert_rank;

            for (std::size_t i = 0; i < layers.size(); ++i) {
                const int tok = prefill.pe128_tokens[i];
                if (tok <= 0 || pe128_all.empty()) continue;
                LayerRuntime& lr = layers[i];
                if (lr.live_slots <= 0) continue;
                const int32_t* ids_ptr = pe128_all.data() + prefill.pe128_offsets[i];
                const std::size_t top_k = static_cast<std::size_t>(lr.desc.shape.top_k);
                const std::size_t cnt = static_cast<std::size_t>(tok) * top_k;
                std::span<const int32_t> ids_span(ids_ptr, cnt);
                const int cursor =
                    i < prefill.pe128_cursor.size() ? prefill.pe128_cursor[i] : 0;
                if (tok == k_pe128_tail_tokens && cursor > 0 && cursor < k_pe128_tail_tokens) {
                    linear_ids.resize(cnt);
                    const std::size_t first_toks =
                        static_cast<std::size_t>(k_pe128_tail_tokens - cursor);
                    const std::size_t second_toks = static_cast<std::size_t>(cursor);
                    std::memcpy(linear_ids.data(),
                                ids_ptr + static_cast<std::size_t>(cursor) * top_k,
                                first_toks * top_k * sizeof(int32_t));
                    std::memcpy(linear_ids.data() + first_toks * top_k, ids_ptr,
                                second_toks * top_k * sizeof(int32_t));
                    ids_span = linear_ids;
                }
                compute_pe128_scores(lr.desc.shape.experts, tok, lr.desc.shape.top_k, ids_span,
                                     scores);
                const std::vector<int32_t> ranked = rank_experts_pe128(scores, lr.live_slots);
                if (ranked.empty()) continue;

                const int live = lr.live_slots;
                const int experts = lr.desc.shape.experts;
                expert_rank.assign(static_cast<std::size_t>(experts), experts);
                for (std::size_t r = 0; r < ranked.size(); ++r) {
                    const int32_t eid = ranked[r];
                    if (eid >= 0 && eid < experts) {
                        expert_rank[static_cast<std::size_t>(eid)] = static_cast<int>(r);
                    }
                }

                const int warm_budget = std::max(std::min(live, lr.desc.shape.top_k),
                                                 live - live / 6);
                const int sync_limit = std::min(warm_budget, static_cast<int>(ranked.size()));
                std::vector<int32_t> sim_slot_to_exp(static_cast<std::size_t>(live), -1);
                std::vector<int32_t> sim_exp_to_slot(lr.lru.expert_to_slot().begin(),
                                                     lr.lru.expert_to_slot().end());
                for (int slot = 0; slot < live; ++slot) {
                    sim_slot_to_exp[static_cast<std::size_t>(slot)] = lr.lru.slot_to_expert(slot);
                }
                std::vector<std::pair<int32_t, int>> warm_list;
                warm_list.reserve(static_cast<std::size_t>(live));
                for (int r = 0; r < sync_limit; ++r) {
                    const int32_t eid = ranked[static_cast<std::size_t>(r)];
                    if (eid < 0 || eid >= experts) continue;
                    if (sim_exp_to_slot[static_cast<std::size_t>(eid)] >= 0) continue;
                    int target_slot = -1;
                    int worst_rank = -1;
                    for (int slot = 0; slot < live; ++slot) {
                        const int32_t cur_e = sim_slot_to_exp[static_cast<std::size_t>(slot)];
                        if (cur_e < 0) {
                            target_slot = slot;
                            break;
                        }
                        const int cur_rank = expert_rank[static_cast<std::size_t>(cur_e)];
                        if (cur_rank >= sync_limit && cur_rank > worst_rank) {
                            worst_rank = cur_rank;
                            target_slot = slot;
                        }
                    }
                    if (target_slot < 0) break;
                    const int32_t evicted = sim_slot_to_exp[static_cast<std::size_t>(target_slot)];
                    if (evicted >= 0 && evicted < experts) {
                        sim_exp_to_slot[static_cast<std::size_t>(evicted)] = -1;
                    }
                    sim_slot_to_exp[static_cast<std::size_t>(target_slot)] = eid;
                    sim_exp_to_slot[static_cast<std::size_t>(eid)] = target_slot;
                    warm_list.emplace_back(eid, target_slot);
                }
                std::sort(warm_list.begin(), warm_list.end(),
                          [](const auto& a, const auto& b) noexcept { return a.first < b.first; });
                warm_experts_batch_async(lr, warm_list, copy_stream.get());
                for (const auto& [eid, slot] : warm_list) {
                    lr.lru.warm_slot(slot, eid);
                    any_sync_warm = true;
                    any_tab_dirty = true;
                }
            }

            for (LayerRuntime& lr : layers) {
                const int live = lr.live_slots;
                const int experts = lr.desc.shape.experts;
                std::vector<std::pair<int32_t, int>> fill_list;
                int fallback_eid = 0;
                for (int slot = 0; slot < live; ++slot) {
                    if (lr.lru.slot_to_expert(slot) >= 0) continue;
                    while (fallback_eid < experts &&
                           lr.lru.expert_to_slot()[static_cast<std::size_t>(fallback_eid)] >= 0) {
                        ++fallback_eid;
                    }
                    if (fallback_eid >= experts) break;
                    fill_list.emplace_back(fallback_eid, slot);
                    ++fallback_eid;
                }
                warm_experts_batch_async(lr, fill_list, copy_stream.get());
                for (const auto& [eid, slot] : fill_list) {
                    lr.lru.warm_slot(slot, eid);
                    any_sync_warm = true;
                    any_tab_dirty = true;
                }
            }

            if (any_sync_warm) {
                cuda::sync_setup(copy_stream.get());
            }
            if ((any_sync_warm || any_tab_dirty) && prefill.stream != nullptr) {
                upload_slot_tables_async(prefill.stream);
            }
            for (const LayerRuntime& lr : layers) {
                if (!lr.desc.is_host_unpinned) continue;
                const auto drop_expert = [&](const os::MappedFile* file, const void* base_ptr,
                                             std::size_t stride, int32_t eid) {
                    if (file == nullptr || base_ptr == nullptr || eid < 0) return;
                    file->advise_dontneed_range(
                        static_cast<const std::byte*>(base_ptr) +
                            static_cast<std::size_t>(eid) * stride,
                        stride);
                };
                for (int slot = 0; slot < lr.live_slots; ++slot) {
                    const int32_t eid = lr.lru.slot_to_expert(slot);
                    if (eid < 0) continue;
                    for (std::size_t p = 0; p < k_spill_planes; ++p) {
                        if (lr.desc.plane_strides[p] > 0u) {
                            drop_expert(lr.desc.plane_files[p],
                                        expert_plane_ptr(lr.desc.host_experts, p),
                                        lr.desc.plane_strides[p], eid);
                        }
                    }
                }
                if (!lr.desc.is_drafter_layer || lr.live_slots >= lr.desc.shape.experts) {
                    continue;
                }
                const auto advise_tail = [&](const os::MappedFile* file, const void* base_ptr,
                                             std::size_t stride) {
                    if (file == nullptr || base_ptr == nullptr) return;
                    const auto* tail_ptr = static_cast<const std::byte*>(base_ptr) +
                                           static_cast<std::size_t>(lr.live_slots) * stride;
                    const std::size_t tail_bytes =
                        static_cast<std::size_t>(lr.desc.shape.experts - lr.live_slots) * stride;
                    const auto off = file->offset_of(tail_ptr, tail_bytes);
                    if (off.has_value()) file->advise_willneed(*off, tail_bytes);
                };
                for (std::size_t p = 0; p < k_spill_planes; ++p) {
                    if (lr.desc.plane_strides[p] > 0u) {
                        advise_tail(lr.desc.plane_files[p],
                                    expert_plane_ptr(lr.desc.host_experts, p),
                                    lr.desc.plane_strides[p]);
                    }
                }
            }
        } catch (...) {
            {
                std::lock_guard lock(err_mu);
                if (!server_err) server_err = std::current_exception();
            }
            cuda::NothrowDeviceGuard dg(cfg.device_id);
            if (copy_stream) cuda::drain_teardown(copy_stream.get());
            if (prefill.stream != nullptr) cuda::drain_teardown(prefill.stream);
        }
        prefill.restore_slots.clear();
        prefill.pe128_tokens.assign(layers.size(), 0);
        prefill.pe128_cursor.assign(layers.size(), 0);
        prefill.off_experts.clear();
        prefill.bank_layer.fill(-1);
        prefill.bank_wave.fill(-1);
        prefill.bank_done_recorded.fill(false);
        prefill.io_stage_in_flight.fill(false);
        prefill.io_stage_pin = {};
        prefill.active_layer = -1;
        prefill.active = false;
        prefill.stream = nullptr;
    }

    void teardown() noexcept {
        cuda::NothrowDeviceGuard dev_guard(cfg.device_id);
        end_prefill();
        if (bell_mapped) {
            std::atomic_ref<uint32_t> abort_flag(bell_host()->abort);
            abort_flag.store(1u, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        window_active.store(false, std::memory_order_release);
        stop_server.store(true, std::memory_order_release);
        {
            std::lock_guard lk(server_mu);
        }
        server_cv.notify_all();
        if (server_thread.joinable()) server_thread.join();

        if (log_in_flight && log_done_ev) {
            cuda::drain_teardown(log_done_ev);
            log_in_flight = false;
        }
        for (LayerRuntime& lr : layers) {
            if (lr.has_done_ev && lr.done_ev) cuda::drain_teardown(lr.done_ev);
            if (lr.promo_in_flight && lr.promo_ev) cuda::drain_teardown(lr.promo_ev);
        }
        for (int s = 0; s < k_pinned_ring_slots; ++s) {
            if (ring_used[static_cast<std::size_t>(s)] && ring_ev[static_cast<std::size_t>(s)]) {
                cuda::drain_teardown(ring_ev[static_cast<std::size_t>(s)]);
            }
        }
        if (copy_stream) cuda::drain_teardown(copy_stream.get());
        bound_compute_stream = nullptr;
        cfg.host_owners.clear();
    }
};

SpillMoe::PrefillGuard::~PrefillGuard() noexcept {
    if (owner_ != nullptr && owner_->impl_ != nullptr && is_staged_) {
        owner_->impl_->end_prefill(owner_);
    }
}

SpillMoe::PrefillGuard::PrefillGuard(PrefillGuard&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      is_staged_(std::exchange(other.is_staged_, false)),
      span_plan_(std::exchange(other.span_plan_, PrefillSpanPlan{})) {}

SpillMoe::PrefillGuard& SpillMoe::PrefillGuard::operator=(PrefillGuard&& other) noexcept {
    if (this != &other) {
        if (owner_ != nullptr && owner_->impl_ != nullptr && is_staged_) {
            owner_->impl_->end_prefill(owner_);
        }
        owner_ = std::exchange(other.owner_, nullptr);
        stream_ = std::exchange(other.stream_, nullptr);
        is_staged_ = std::exchange(other.is_staged_, false);
        span_plan_ = std::exchange(other.span_plan_, PrefillSpanPlan{});
    }
    return *this;
}

kernels::Expert SpillMoe::prepare_prefill_wave_cb(void* ctx, int wave_idx, Stream stream) {
    SEPPIA_CHECK(ctx != nullptr, "SpillMoe::prepare_prefill_wave_cb: null context");
    auto* self = static_cast<SpillMoe*>(ctx);
    SEPPIA_CHECK(self->impl_ != nullptr && self->impl_->prefill.active &&
                     self->impl_->prefill.active_layer >= 0,
                 "SpillMoe::prepare_prefill_wave_cb: prefill not active");
    return self->impl_->prepare_prefill_wave(self->impl_->prefill.active_layer, wave_idx, stream);
}

void SpillMoe::finish_prefill_wave_cb(void* ctx, int wave_idx, Stream stream) {
    SEPPIA_CHECK(ctx != nullptr, "SpillMoe::finish_prefill_wave_cb: null context");
    auto* self = static_cast<SpillMoe*>(ctx);
    SEPPIA_CHECK(self->impl_ != nullptr && self->impl_->prefill.active &&
                     self->impl_->prefill.active_layer >= 0,
                 "SpillMoe::finish_prefill_wave_cb: prefill not active");
    self->impl_->finish_prefill_wave(self->impl_->prefill.active_layer, wave_idx, stream);
}

kernels::PrefillMissStage SpillMoe::PrefillGuard::stage_layer(int layer_index,
                                                              Stream compute_stream) {
    SEPPIA_CHECK(is_staged_ && owner_ != nullptr && owner_->impl_ != nullptr,
                 "SpillMoe::PrefillGuard::stage_layer: guard is not staged");
    auto& impl = *owner_->impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::PrefillGuard::stage_layer: layer_index out of range");
    impl.prefill.active_layer = layer_index;

    const auto& lr = impl.layers[static_cast<std::size_t>(layer_index)];
    const int waves = impl.layer_wave_count(layer_index);
    kernels::PrefillMissStage st{};
    if (waves == 1) {
        st.staged_experts = impl.prepare_prefill_wave(layer_index, 0, compute_stream);
    } else {
        const int bank =
            (impl.prefill.bank_layer[1] == layer_index && impl.prefill.bank_wave[1] == 0) ? 1 : 0;
        st.staged_experts = impl.build_staged_expert_view(lr, bank);
    }
    st.slot_table_dev =
        static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    st.miss_slot_map_dev =
        static_cast<const int32_t*>(impl.prefill.miss_map_all_dev.data()) + lr.tab_offset;
    st.wave_slots = k_spill_prefill_stage_wave_slots;
    st.wave_count = waves;
    st.wave_ctx = owner_;
    st.prepare_wave = &SpillMoe::prepare_prefill_wave_cb;
    st.finish_wave = &SpillMoe::finish_prefill_wave_cb;
    return st;
}

void SpillMoe::PrefillGuard::prefetch_pass_start(Stream compute_stream) {
    if (!is_staged_ || owner_ == nullptr || owner_->impl_ == nullptr) return;
    auto& impl = *owner_->impl_;
    if (impl.layers.empty()) return;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    impl.prefill.stream = compute_stream;

    const int first_layer = impl.find_first_non_drafter_layer(0);
    if (first_layer < 0) return;
    impl.schedule_prefetch_into(0, first_layer, 0, compute_stream);
    const auto [second_layer, second_wave] = impl.find_next_wave(first_layer, 0);
    if (second_layer >= 0) {
        impl.schedule_prefetch_into(1, second_layer, second_wave, compute_stream);
    }
}

void SpillMoe::PrefillGuard::record_pe128(int layer_index, int tokens, const int32_t* ids_dev,
                                          Stream compute_stream) {
    if (!is_staged_ || owner_ == nullptr || owner_->impl_ == nullptr || ids_dev == nullptr ||
        tokens <= 0) {
        return;
    }
    auto& impl = *owner_->impl_;
    if (layer_index < 0 || static_cast<std::size_t>(layer_index) >= impl.layers.size()) return;
    const auto li = static_cast<std::size_t>(layer_index);
    if (impl.prefill.pe128_dev.data() == nullptr) return;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    impl.prefill.stream = compute_stream;

    const auto& lr = impl.layers[li];
    const int take = std::min(tokens, k_pe128_tail_tokens);
    const std::size_t top_k = static_cast<std::size_t>(lr.desc.shape.top_k);
    const int32_t* src = ids_dev + static_cast<std::size_t>(tokens - take) * top_k;
    auto* dst = static_cast<int32_t*>(impl.prefill.pe128_dev.data()) + impl.prefill.pe128_offsets[li];
    if (take >= k_pe128_tail_tokens) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                   static_cast<std::size_t>(k_pe128_tail_tokens) * top_k *
                                       sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, compute_stream));
        impl.prefill.pe128_cursor[li] = 0;
        impl.prefill.pe128_tokens[li] = k_pe128_tail_tokens;
        return;
    }
    const int cur = impl.prefill.pe128_cursor[li];
    const int first = std::min(take, k_pe128_tail_tokens - cur);
    CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<std::size_t>(cur) * top_k, src,
                               static_cast<std::size_t>(first) * top_k * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, compute_stream));
    const int second = take - first;
    if (second > 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src + static_cast<std::size_t>(first) * top_k,
                                   static_cast<std::size_t>(second) * top_k * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, compute_stream));
    }
    impl.prefill.pe128_cursor[li] = (cur + take) % k_pe128_tail_tokens;
    impl.prefill.pe128_tokens[li] =
        std::min(k_pe128_tail_tokens, impl.prefill.pe128_tokens[li] + take);
}

SpillMoe::SpillMoe() noexcept = default;

SpillMoe::~SpillMoe() noexcept {
    if (impl_ != nullptr) impl_->teardown();
}

std::unique_ptr<SpillMoe> SpillMoe::create(const SpillMoeConfig& cfg, const gpu::Facts& facts,
                                           Stream setup_stream, cuda::VmmReservoir* reservoir) {
    SEPPIA_CHECK(!cfg.layers.empty() && cfg.layers.size() <= 255u,
                 "SpillMoe::create: layer count must be in [1, 255]");
    SEPPIA_CHECK(cfg.max_decode_rows > 0 && cfg.max_decode_rows <= k_spill_max_decode_rows,
                 "SpillMoe::create: max_decode_rows must be in [1, 32]");

    auto out = std::unique_ptr<SpillMoe>(new SpillMoe());
    out->impl_ = std::make_unique<Impl>();
    Impl& impl = *out->impl_;
    impl.cfg = cfg;
    impl.facts = facts;
    impl.reservoir = reservoir;
    impl.bound_compute_stream = setup_stream;

    cuda::DeviceGuard dev_guard(cfg.device_id);
    const std::size_t vmm_gran = cfg.use_vmm ? cuda::vmm_granularity_bytes(cfg.device_id) : 0u;
    const bool use_vmm = (vmm_gran > 0u);
    impl.is_fallback_vmm = !use_vmm;
    impl.copy_stream = cuda::OwnedStream::create(false);
    impl.log_done_ev = cuda::Event::create();
    for (int i = 0; i < k_pinned_ring_slots; ++i) impl.ring_ev[i] = cuda::Event::create();
    for (int i = 0; i < k_promo_stage_slots; ++i) impl.promo_stage_ev[i] = cuda::Event::create();
    for (int b = 0; b < 2; ++b) {
        impl.prefill.ready_ev[b] = cuda::Event::create();
        impl.prefill.done_ev[b] = cuda::Event::create();
        impl.prefill.io_stage_ev[b] = cuda::Event::create();
    }

    for (SpillMoeLayerDesc& d : impl.cfg.layers) normalize_layer_desc(d);

    std::size_t total_host_expert_bytes = 0;
    for (const SpillMoeLayerDesc& d : impl.cfg.layers) {
        SEPPIA_CHECK(d.shape.experts > 0 && d.shape.top_k > 0 && d.shape.hidden > 0 &&
                         d.shape.inter > 0,
                     "SpillMoe::create: invalid MoE shape");
        SEPPIA_CHECK(d.vram_slots > 0 && d.vram_slots < d.shape.experts,
                     "SpillMoe::create: vram_slots must be in (0, experts)");
        const int minimum = std::min(d.vram_slots, d.shape.top_k);
        SEPPIA_CHECK(!d.initial_slots ||
                         (d.initial_slots >= minimum && d.initial_slots <= d.vram_slots),
                     "SpillMoe::create: invalid protected slot count");
        SEPPIA_CHECK(std::isfinite(d.slot_weight) && d.slot_weight > 0.0f,
                     "SpillMoe::create: slot_weight must be positive finite");
        validate_expert_planes(d.host_experts, d.shape, d.plane_strides, true);
        impl.max_hidden = std::max(impl.max_hidden, d.shape.hidden);
        impl.max_inter = std::max(impl.max_inter, d.shape.inter);
        impl.max_top_k = std::max(impl.max_top_k, d.shape.top_k);
        impl.max_experts = std::max(impl.max_experts, d.shape.experts);
        const std::size_t layer_slab = sum_plane_strides(d.plane_strides);
        total_host_expert_bytes =
            checked::add(total_host_expert_bytes, checked::mul(d.shape.experts, layer_slab));
    }

    const os::CpuTopology topo = os::probe_cpu_topology();
    char pci_buf[32]{};
    const bool has_pci =
        (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), cfg.device_id) ==
         cudaSuccess);
    if (!has_pci) (void)cudaGetLastError();
    const int gpu_numa = has_pci ? os::pci_device_numa_node(pci_buf) : -1;
    const std::size_t gpu_numa_free =
        gpu_numa >= 0 ? os::numa_node_free_bytes(gpu_numa) : std::size_t{0};
    const bool gpu_numa_ok = gpu_numa >= 0 ? os::is_numa_node_allowed(gpu_numa) : false;
    const ExpertPoolPlan plan =
        plan_expert_pool(topo, gpu_numa, total_host_expert_bytes, gpu_numa_free, gpu_numa_ok);
    impl.pool = std::make_unique<ExpertPool>(plan, impl.max_hidden, impl.max_inter,
                                             cfg.max_decode_rows, impl.max_top_k);

    const HostComputeProbe host_probe = probe_host_compute(impl.pool->worker_count());
    const double pcie_gbps = probe_pcie_h2d_gbps(cfg.device_id, setup_stream);
    impl.measured_pcie_gbps = pcie_gbps;
    const SpillMoeLayerDesc& l0_desc = impl.cfg.layers[0];
    const std::size_t l0_w13_bytes =
        static_cast<std::size_t>(l0_desc.shape.experts) * l0_desc.plane_strides[0u];
    const double buf_dram_gbps = probe_host_buffer_dram_gbps(
        l0_desc.host_experts.w13, l0_w13_bytes, impl.pool->worker_count());
    const double pool_gflops =
        probe_pool_cpu_gflops(*impl.pool, l0_desc, cfg.max_decode_rows);
    const std::size_t l0_slab = sum_plane_strides(l0_desc.plane_strides);
    const std::size_t l0_weights =
        static_cast<std::size_t>(
            kernels::w13_rows(l0_desc.host_experts.gate_up, l0_desc.shape.inter) +
            l0_desc.shape.inter) *
        static_cast<std::size_t>(l0_desc.shape.hidden);
    CrossoverInput cin{};
    cin.dram_gbps = std::max(host_probe.dram_gbps, buf_dram_gbps);
    cin.pcie_h2d_gbps = pcie_gbps;
    cin.hbm_gbps = facts.mem_bw_gbps > 0 ? static_cast<double>(facts.mem_bw_gbps) : 900.0;
    cin.cpu_gflops = pool_gflops > 0.0 ? pool_gflops : host_probe.cpu_gflops;
    cin.hit_rate =
        static_cast<double>(l0_desc.vram_slots) / static_cast<double>(l0_desc.shape.experts);
    cin.experts = l0_desc.shape.experts;
    cin.top_k = l0_desc.shape.top_k;
    cin.hidden = l0_desc.shape.hidden;
    cin.expert_slab_bytes = l0_slab;
    cin.eff_bytes_per_weight =
        l0_weights > 0u ? (static_cast<double>(l0_slab) / static_cast<double>(l0_weights))
                        : (17.0 / 32.0);
    if (cfg.require_profitable && !l0_desc.is_host_unpinned &&
        !is_pinned_hybrid_spill_profitable(cin)) {
        return nullptr;
    }

    std::size_t max_unpinned_slab = 0;
    for (const SpillMoeLayerDesc& d : impl.cfg.layers) {
        if (d.is_host_unpinned) {
            max_unpinned_slab = std::max(max_unpinned_slab, aligned_plane_slab_bytes(d.plane_strides));
        }
    }
    if (max_unpinned_slab > 0) {
        for (int i = 0; i < k_promo_stage_slots; ++i) {
            auto pin = cuda::try_pin(max_unpinned_slab);
            if (!pin.has_value()) break;
            impl.promo_stage_host[i] = std::move(*pin);
            ++impl.promo_stage_count;
        }
        if (impl.promo_stage_count == 0) {
            perf::state().note("spill_promo_stage_unpinned",
                               "SpillMoe: pinned DMA staging ring unavailable; using pageable copy");
        }
    }

    impl.layers.resize(impl.cfg.layers.size());
    for (std::size_t i = 0; i < impl.cfg.layers.size(); ++i) {
        const SpillMoeLayerDesc& d = impl.cfg.layers[i];
        const int minimum = std::min(d.vram_slots, d.shape.top_k);

        bool any_vmm_plane = false;
        if (use_vmm) {
            for (std::size_t p = 0; p < k_spill_planes; ++p) {
                if (d.plane_strides[p] > 0u &&
                    checked::mul(d.vram_slots, d.plane_strides[p]) >= vmm_gran) {
                    any_vmm_plane = true;
                    break;
                }
            }
        }

        Impl::LayerRuntime& lr = impl.layers[i];
        lr.desc = d;
        const bool elastic_layer = use_vmm && any_vmm_plane;
        lr.floor_slots = elastic_layer ? (d.initial_slots ? d.initial_slots : minimum) : d.vram_slots;
        lr.max_slots = lr.live_slots =
            (elastic_layer && d.initial_slots) ? d.initial_slots : d.vram_slots;
        lr.tab_offset = impl.total_tab_elems;
        lr.log_offset = impl.total_log_elems;
        lr.done_ev = cuda::Event::create();
        lr.promo_ev = cuda::Event::create();
        lr.lru.reset(d.shape.experts, d.vram_slots, cfg.policy);
        lr.lru.seed_initial(lr.live_slots);

        impl.total_tab_elems += static_cast<std::size_t>(d.shape.experts);
        impl.total_log_elems +=
            static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(d.shape.top_k);

        if (is_shared_exl3_w13_suh(d.host_experts)) {
            const std::size_t suh_bytes =
                static_cast<std::size_t>(d.shape.hidden) * sizeof(uint16_t);
            lr.shared_w13_suh_dev =
                cuda::DeviceBuffer(checked::align_up(suh_bytes, std::size_t{256}));
            CUDA_CHECK(cudaMemcpyAsync(lr.shared_w13_suh_dev.data(), d.host_experts.w13_scale,
                                       suh_bytes, cudaMemcpyHostToDevice, setup_stream));
        }

        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            const std::size_t stride = d.plane_strides[p];
            if (stride == 0u) continue;
            const std::size_t cap_bytes = checked::mul(d.vram_slots, stride);
            const std::size_t live_bytes = checked::mul(lr.live_slots, stride);
            if (use_vmm && cap_bytes >= vmm_gran) {
                lr.plane_is_vmm[p] = true;
                lr.plane_heaps[p].reserve(cap_bytes);
                lr.plane_heaps[p].grow(live_bytes, d.initial_slots ? live_bytes : 0u);
                impl.initial_vmm_bytes =
                    checked::add(impl.initial_vmm_bytes, lr.plane_heaps[p].mapped_bytes());
            } else {
                lr.plane_is_vmm[p] = false;
                lr.plane_static_bufs[p] =
                    cuda::DeviceBuffer(checked::align_up(cap_bytes, std::size_t{256}));
            }
        }

        if (d.is_host_unpinned && impl.promo_stage_count > 0) {
            for (int s = 0; s < lr.live_slots; ++s) {
                impl.copy_expert_to_vram_async(lr, s, s, setup_stream);
            }
        } else {
            for (std::size_t p = 0; p < k_spill_planes; ++p) {
                const std::size_t stride = d.plane_strides[p];
                if (stride == 0u) continue;
                const std::size_t live_bytes = checked::mul(lr.live_slots, stride);
                CUDA_CHECK(cudaMemcpyAsync(lr.plane_dev_base(p),
                                           expert_plane_ptr(d.host_experts, p), live_bytes,
                                           cudaMemcpyHostToDevice, setup_stream));
            }
        }
    }

    const std::size_t tab_bytes = impl.total_tab_elems * sizeof(int32_t);
    const std::size_t log_bytes = impl.total_log_elems * sizeof(int32_t);
    impl.d_tab_all = cuda::DeviceBuffer(tab_bytes);
    impl.d_log_all = cuda::DeviceBuffer(log_bytes);
    impl.d_seq = cuda::DeviceBuffer(sizeof(uint32_t));
    impl.d_merge_state = cuda::DeviceBuffer(sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF, log_bytes, setup_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_seq.data(), 0, sizeof(uint32_t), setup_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_merge_state.data(), 0, sizeof(uint32_t), setup_stream));

    for (int i = 0; i < k_pinned_ring_slots; ++i) {
        auto pin = cuda::try_pin(tab_bytes);
        if (!pin.has_value()) {
            throw admission::Exhausted({admission::ResourceKind::pin},
                                       "SpillMoe::create: host pin budget exhausted for d_tab ring");
        }
        impl.ring_tab_host[i] = std::move(*pin);
    }
    {
        auto pin = cuda::try_pin(log_bytes);
        if (!pin.has_value()) {
            throw admission::Exhausted({admission::ResourceKind::pin},
                                       "SpillMoe::create: host pin budget exhausted for d_log");
        }
        impl.h_log_all = std::move(*pin);
    }

    auto bell_opt = cuda::try_map(sizeof(kernels::moe::MoeBell));
    if (!bell_opt.has_value()) {
        throw admission::Exhausted({admission::ResourceKind::pin},
                                   "SpillMoe::create: host map budget exhausted for MoeBell");
    }
    impl.bell_mapped = std::move(*bell_opt);
    std::memset(impl.bell_mapped.data(), 0, sizeof(kernels::moe::MoeBell));

    const std::size_t ids_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_top_k) *
        sizeof(int32_t);
    const std::size_t x_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_hidden) *
        sizeof(float);
    const std::size_t out_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_top_k) *
        static_cast<std::size_t>(impl.max_hidden) * sizeof(float);

    auto ids_opt = cuda::try_map(ids_bytes);
    auto x_opt = cuda::try_map(x_bytes);
    auto out_opt = cuda::try_map(out_bytes);
    if (!ids_opt.has_value() || !x_opt.has_value() || !out_opt.has_value()) {
        throw admission::Exhausted(
            {admission::ResourceKind::pin},
            "SpillMoe::create: host map budget exhausted for mapped activation/output buffers");
    }
    impl.ids_mapped = std::move(*ids_opt);
    impl.x_mapped = std::move(*x_opt);
    impl.out_mapped = std::move(*out_opt);

    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF,
                               impl.total_log_elems * sizeof(int32_t), setup_stream));
    impl.upload_slot_tables_async(setup_stream);

    cin.hit_rate = static_cast<double>(impl.layers[0].live_slots) /
                   static_cast<double>(impl.layers[0].desc.shape.experts);
    impl.crossover_input = cin;
    impl.crossover_tokens = compute_crossover_tokens(cin);

    impl.prefill.pe128_offsets.resize(impl.layers.size());
    impl.prefill.pe128_total_elems = 0;
    std::array<std::size_t, k_spill_planes> stage_plane_bytes{};
    for (std::size_t i = 0; i < impl.layers.size(); ++i) {
        const auto& lr = impl.layers[i];
        impl.prefill.pe128_offsets[i] = impl.prefill.pe128_total_elems;
        impl.prefill.pe128_total_elems = checked::add(
            impl.prefill.pe128_total_elems, checked::mul(k_pe128_tail_tokens, lr.desc.shape.top_k));
        if (lr.desc.is_drafter_layer) continue;
        const int off = std::min(lr.desc.shape.experts - lr.floor_slots,
                                 k_spill_prefill_stage_wave_slots);
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            if (lr.desc.plane_strides[p] > 0u) {
                stage_plane_bytes[p] = std::max(stage_plane_bytes[p],
                                                checked::mul(off, lr.desc.plane_strides[p]));
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            if (stage_plane_bytes[p] > 0u) {
                impl.prefill.plane_bufs[b][p] = cuda::DeviceBuffer(stage_plane_bytes[p]);
            }
        }
    }
    impl.prefill.miss_map.resize(impl.total_tab_elems);
    impl.prefill.miss_map_all_dev = cuda::DeviceBuffer(tab_bytes);
    impl.prefill.pe128_dev =
        cuda::DeviceBuffer(checked::mul(impl.prefill.pe128_total_elems, sizeof(int32_t)));
    impl.prefill.pe128_tokens.assign(impl.layers.size(), 0);
    impl.prefill.pe128_cursor.assign(impl.layers.size(), 0);

    cuda::sync_setup(setup_stream);
    impl.start_server_thread();
    return out;
}

kernels::Expert SpillMoe::layer_gpu_view(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return {};
    }
    const Impl::LayerRuntime& lr = impl_->layers[static_cast<std::size_t>(layer_index)];
    kernels::Expert view = lr.desc.host_experts;
    for (std::size_t p = 0; p < k_spill_planes; ++p) {
        if (void* dev_p = lr.plane_dev_base(p); dev_p != nullptr) {
            set_expert_plane_ptr(view, p, dev_p);
        }
    }
    return view;
}

void SpillMoe::begin_window(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::begin_window: null instance");
    Impl& impl = *impl_;
    impl.check_server_error();
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);

    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }

    bool any_dirty = false;
    for (Impl::LayerRuntime& lr : impl.layers) {
        if (lr.promo_in_flight && lr.promo_ev.is_ready()) {
            for (const PromoClaim& c : lr.active_claims) {
                lr.lru.land_claim(c);
                impl.stat_promotions.fetch_add(1, std::memory_order_relaxed);
            }
            lr.active_claims.clear();
            lr.promo_in_flight = false;
        }
        if (lr.lru.is_dirty()) any_dirty = true;
    }

    if (any_dirty) {
        impl.upload_slot_tables_async(compute_stream);
    }

    for (Impl::LayerRuntime& lr : impl.layers) {
        lr.lru.begin_spec_window();
    }

    impl.bound_compute_stream = compute_stream;
    impl.window_active.store(true, std::memory_order_release);
    {
        std::lock_guard lk(impl.server_mu);
    }
    impl.server_cv.notify_one();
}

void SpillMoe::record_layer_ring(int layer_index, int rows, const int32_t* ids_dev,
                                 int32_t* remapped_ids_dev, const uint16_t* x_bf16_dev,
                                 Stream moe_stream, bool enable_pdl, bool record_log) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::record_layer_ring: null instance");
    Impl& impl = *impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::record_layer_ring: layer_index out of range");
    const Impl::LayerRuntime& lr = impl.layers[static_cast<std::size_t>(layer_index)];

    kernels::moe::SpillRingArgs args{};
    args.layer = layer_index;
    args.rows = rows;
    args.top_k = lr.desc.shape.top_k;
    args.hidden = lr.desc.shape.hidden;
    args.experts = lr.desc.shape.experts;
    args.slot_table_dev = static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    args.ids_dev = ids_dev;
    args.remapped_ids_dev = remapped_ids_dev;
    args.log_dst_dev =
        record_log ? (static_cast<int32_t*>(impl.d_log_all.data()) + lr.log_offset) : nullptr;
    args.x_bf16_dev = x_bf16_dev;
    args.seq_dev = static_cast<uint32_t*>(impl.d_seq.data());
    args.bell_dev = impl.bell_dev();
    args.ids_host_dev = impl.ids_dev_ptr();
    args.x_host_dev = impl.x_dev_ptr();
    kernels::moe::launch_spill_ring(args, moe_stream, enable_pdl);
}

void SpillMoe::record_layer_merge(int layer_index, int rows, const int32_t* ids_dev,
                                  const float* wts_dev, float* out_f32_dev, bool is_per_slot_output,
                                  const void* next_dense_weight, std::size_t next_dense_bytes,
                                  Stream moe_stream, bool enable_pdl, bool record_done_event) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::record_layer_merge: null instance");
    Impl& impl = *impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::record_layer_merge: layer_index out of range");
    Impl::LayerRuntime& lr = impl.layers[static_cast<std::size_t>(layer_index)];

    const std::size_t l2_cap = impl.facts.l2_bytes / 2u;
    const std::size_t prefetch_bytes =
        (impl.cfg.use_l2_prefetch && next_dense_weight != nullptr && l2_cap >= 128u)
            ? std::min(next_dense_bytes, l2_cap)
            : 0u;

    kernels::moe::SpillMergeArgs args{};
    args.rows = rows;
    args.top_k = lr.desc.shape.top_k;
    args.hidden = lr.desc.shape.hidden;
    args.experts = lr.desc.shape.experts;
    args.is_per_slot_output = is_per_slot_output;
    args.slot_table_dev = static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    args.ids_dev = ids_dev;
    args.wts_dev = wts_dev;
    args.seq_dev = static_cast<const uint32_t*>(impl.d_seq.data());
    args.merge_state_dev = static_cast<uint32_t*>(impl.d_merge_state.data());
    args.bell_dev = impl.bell_dev();
    args.out_host_dev = impl.out_dev_ptr();
    args.out_f32_dev = out_f32_dev;
    args.prefetch_ptr = prefetch_bytes >= 128u ? next_dense_weight : nullptr;
    args.prefetch_bytes = prefetch_bytes;
    kernels::moe::launch_spill_merge(args, moe_stream, enable_pdl);

    if (record_done_event) {
        lr.done_ev.record_external(moe_stream);
        lr.has_done_ev = true;
    }
}

void SpillMoe::after_graph_launch(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::after_graph_launch: null instance");
    Impl& impl = *impl_;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);

    // Flush WDDM command batching immediately so GPU doorbell rings without TDR stall.
    if (impl.facts.is_wddm) {
        const cudaError_t q = cudaStreamQuery(compute_stream);
        if (q != cudaSuccess && q != cudaErrorNotReady) CUDA_CHECK(q);
    }

    CUDA_CHECK(cudaMemcpyAsync(impl.h_log_all.data(), impl.d_log_all.data(),
                               impl.total_log_elems * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               compute_stream));
    impl.log_done_ev.record(compute_stream);
    impl.log_in_flight = true;

    const std::size_t layer_count = impl.layers.size();
    for (std::size_t step = 0; step < layer_count; ++step) {
        const std::size_t idx = (impl.promo_layer_cursor + step) % layer_count;
        Impl::LayerRuntime& lr = impl.layers[idx];
        if (lr.promo_in_flight || lr.queued_claims.empty()) continue;
        std::size_t take = lr.queued_claims.size();
        if (lr.desc.is_host_unpinned && impl.promo_stage_count > 0) {
            const std::size_t ready = impl.ready_promo_stage_slots();
            if (ready == 0u) break;
            take = std::min(take, ready);
        }
        if (lr.has_done_ev) {
            lr.done_ev.wait(impl.copy_stream.get());
        }
        for (std::size_t k = 0; k < take; ++k) {
            const PromoClaim& c = lr.queued_claims[k];
            impl.copy_expert_to_vram_async(lr, c.new_expert, c.dst_slot, impl.copy_stream.get());
        }
        lr.promo_ev.record(impl.copy_stream.get());
        if (take == lr.queued_claims.size()) {
            lr.active_claims = std::move(lr.queued_claims);
            lr.queued_claims.clear();
        } else {
            lr.active_claims.assign(lr.queued_claims.begin(),
                                    lr.queued_claims.begin() + static_cast<std::ptrdiff_t>(take));
            lr.queued_claims.erase(lr.queued_claims.begin(),
                                   lr.queued_claims.begin() + static_cast<std::ptrdiff_t>(take));
        }
        lr.promo_in_flight = true;
        impl.promo_layer_cursor = (idx + 1u) % layer_count;
    }
}

void SpillMoe::settle_accepted(int accepted_rows) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::settle_accepted: null instance");
    Impl& impl = *impl_;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    Impl::WindowCloseGuard close_guard{impl};

    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }
    close_guard.commit();
    impl.check_server_error();

    const int rows = std::clamp(accepted_rows, 0, impl.cfg.max_decode_rows);
    const auto* h_log = reinterpret_cast<const int32_t*>(impl.h_log_all.data());
    uint64_t win_hits = 0;
    uint64_t win_misses = 0;

    for (std::size_t i = 0; i < impl.layers.size(); ++i) {
        Impl::LayerRuntime& lr = impl.layers[i];
        const int eff_rows = lr.desc.is_drafter_layer ? std::min(rows, 1) : rows;
        const std::size_t pairs =
            static_cast<std::size_t>(eff_rows) * static_cast<std::size_t>(lr.desc.shape.top_k);
        const std::span<const int32_t> ids(h_log + lr.log_offset, pairs);
        if (!lr.desc.is_drafter_layer) {
            const std::span<const int32_t> tab = lr.lru.expert_to_slot();
            for (int32_t e : ids) {
                if (e < 0 || e >= lr.desc.shape.experts) continue;
                if (tab[static_cast<std::size_t>(e)] >= 0) {
                    ++win_hits;
                } else {
                    ++win_misses;
                }
            }
        }
        std::vector<PromoClaim>* const claims_dst =
            (eff_rows > 0 && !lr.promo_in_flight && lr.queued_claims.empty()) ? &lr.queued_claims
                                                                              : nullptr;
        lr.lru.settle_accepted(eff_rows, lr.desc.shape.top_k, ids, static_cast<int>(i), claims_dst);
    }

    if (win_hits + win_misses > 0) {
        impl.stat_hits.fetch_add(win_hits, std::memory_order_relaxed);
        impl.stat_misses.fetch_add(win_misses, std::memory_order_relaxed);
        const float cur_miss =
            static_cast<float>(win_misses) / static_cast<float>(win_hits + win_misses);
        const float prev_ema = impl.miss_frac_ema.load(std::memory_order_relaxed);
        const float next_ema =
            prev_ema == 0.0f ? cur_miss
                             : (1.0f - k_miss_ema_alpha) * prev_ema + k_miss_ema_alpha * cur_miss;
        impl.miss_frac_ema.store(next_ema, std::memory_order_relaxed);
    }
}

SpillMoe::PrefillGuard SpillMoe::begin_prefill(int prompt_tokens, std::size_t need_scratch_bytes,
                                               Stream compute_stream, int chunk_tokens,
                                               std::size_t per_token_state_bytes) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::begin_prefill: null instance");
    Impl& impl = *impl_;
    impl.check_server_error();
    if (prompt_tokens <= impl.crossover_tokens || impl.prefill.active) {
        return PrefillGuard(this, compute_stream, false);
    }

    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    {
        Impl::WindowCloseGuard drain_guard{impl};
        if (impl.log_in_flight) {
            cuda::sync_download(impl.log_done_ev);
            impl.log_in_flight = false;
        }
        cuda::sync_setup(impl.copy_stream.get());
        if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
        drain_guard.commit();
    }
    impl.wait_server_idle();

    for (Impl::LayerRuntime& lr : impl.layers) {
        if (lr.promo_in_flight) {
            for (const PromoClaim& c : lr.active_claims) {
                lr.lru.land_claim(c);
                impl.stat_promotions.fetch_add(1, std::memory_order_relaxed);
            }
            lr.active_claims.clear();
            lr.promo_in_flight = false;
        }
        Impl::clear_layer_claims(lr);
    }

    const auto view = cache_view();
    auto limits = view.layers;
    for (std::size_t i = 0; i < limits.size(); ++i) limits[i].max_slots = view.live[i];
    const gpu::CacheSchedule schedule(limits);
    const auto current = impl.current_mapped_bytes();
    const auto lendable = current - cache_bytes(view, schedule.prefix(0));
    const auto off_gpu = impl.current_off_gpu_bytes();
    auto& ledger = cuda::memory_ledger();
    const auto observe = [&] {
        ledger.refresh(cuda::observe_memory);
        auto s = ledger.snapshot();
        if (!s.healthy) throw std::logic_error("failed spill memory cleanup");
        return gpu::Snapshot{std::move(s.limits), s.epoch};
    };
    auto budget = observe();
    const auto fits = [&](std::size_t returned, std::size_t state) {
        const gpu::Resource device{gpu::ResourceKind::device, impl.cfg.device_id};
        const std::array<gpu::PhaseCost, 2> costs{{
            {gpu::Phase::release, 1, device, 0, returned},
            {gpu::Phase::prefill, 2, device, checked::add(need_scratch_bytes, state)},
        }};
        const auto fit = gpu::plan_memory(budget, std::span(costs).last(returned ? 2 : 1));
        if (fit.status == gpu::FitStatus::exhausted) return false;
        if (!fit) throw std::runtime_error("invalid hybrid prefill budget");
        return true;
    };
    const int tokens = chunk_tokens > 0 && per_token_state_bytes && prompt_tokens > chunk_tokens
                           ? prompt_tokens : 0;
    const auto span_budget = [&](std::size_t returned) {
        const gpu::Interval range{0, tokens, true};
        return gpu::largest_fitting(std::span(&range, 1), [&](int n) {
            return fits(returned, checked::mul(n, per_token_state_bytes));
        });
    };
    const auto available = span_budget(0);
    const auto maximum = lendable ? span_budget(lendable) : available;
    if (!maximum) {
        perf::state().note("spill_prefill_decode_fallback", "prefill scratch exceeds the budget");
        return PrefillGuard(this, compute_stream, false);
    }
    const auto extra = checked::mul(*maximum - available.value_or(0), per_token_state_bytes);
    const auto final_span = plan_prefill_span_with_vmm_borrow({
        .prompt_tokens = prompt_tokens,
        .chunk_tokens = chunk_tokens,
        .per_token_state_bytes = per_token_state_bytes,
        .free_span_bytes = checked::mul(available.value_or(0), per_token_state_bytes),
        .net_borrowable_vmm_bytes =
            std::min(extra, prefill_span_borrow_cap_bytes(lendable, current, off_gpu)),
        .off_gpu_pass_bytes = off_gpu,
        .layer_count = impl.layers.size(),
    });
    struct LoanRollback {
        SpillMoe* self = nullptr;
        Stream stream = nullptr;
        ~LoanRollback() noexcept {
            if (self == nullptr || self->impl_ == nullptr ||
                self->impl_->prefill.restore_slots.empty()) {
                return;
            }
            try {
                self->restore_slots(self->impl_->prefill.restore_slots, stream, nullptr);
            } catch (...) {
            }
            self->impl_->prefill.restore_slots.clear();
        }
    } loan_rollback{this, compute_stream};
    if (!fits(0, final_span.state_bytes)) {
        const gpu::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
        const auto best = gpu::largest_fitting(std::span(&range, 1), [&](int n) {
            const auto counts = schedule.prefix(static_cast<std::size_t>(n));
            return fits(current - cache_bytes(view, counts), final_span.state_bytes);
        });
        if (!best) throw std::logic_error("unbacked hybrid prefill span");
        const auto counts = schedule.prefix(static_cast<std::size_t>(*best));
        impl.prefill.restore_slots = view.live;
        lend_slots(view, counts, compute_stream, nullptr);
        budget = observe();
        if (!fits(0, final_span.state_bytes)) {
            restore_slots(impl.prefill.restore_slots, compute_stream, nullptr);
            impl.prefill.restore_slots.clear();
            perf::state().note("spill_prefill_decode_fallback", "prefill budget changed");
            return PrefillGuard(this, compute_stream, false);
        }
    }

    impl.prefill.bank_layer.fill(-1);
    impl.prefill.bank_wave.fill(-1);
    impl.prefill.bank_used.fill(false);
    impl.prefill.bank_done_recorded.fill(false);
    impl.prefill.io_stage_in_flight.fill(false);
    impl.prefill.io_stage_cursor = 0;
    impl.prefill.io_stage_pin = {};
    const bool has_file_backed = std::ranges::any_of(impl.layers, [](const Impl::LayerRuntime& lr) {
        if (lr.desc.is_drafter_layer || !lr.desc.is_host_unpinned) return false;
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            if (lr.desc.plane_strides[p] > 0u && lr.desc.plane_files[p] != nullptr) return true;
        }
        return false;
    });
    if (has_file_backed) {
        auto p0 = cuda::try_pin(k_prefill_io_stage_bytes);
        auto p1 = p0 ? cuda::try_pin(k_prefill_io_stage_bytes) : std::nullopt;
        if (p0 && p1) {
            impl.prefill.io_stage_pin[0] = std::move(*p0);
            impl.prefill.io_stage_pin[1] = std::move(*p1);
        } else {
            perf::state().note("spill_prefill_io_stage_unpinned",
                               "host pin budget insufficient for prefill file staging; using mmap");
        }
    }
    impl.prefill.active_layer = -1;
    impl.prefill.pe128_tokens.assign(impl.layers.size(), 0);
    impl.prefill.pe128_cursor.assign(impl.layers.size(), 0);
    impl.prefill.active = true;
    impl.prefill.stream = compute_stream;
    PrefillGuard guard(this, compute_stream, true, final_span);
    loan_rollback.self = nullptr;

    for (auto& lr : impl.layers) {
        if (lr.desc.is_drafter_layer) continue;
        const auto tab = lr.lru.expert_to_slot();
        int expert = 0;
        for (int slot = 0; slot < lr.floor_slots; ++slot) {
            if (lr.lru.slot_to_expert(slot) >= 0) continue;
            while (expert < lr.desc.shape.experts && tab[static_cast<std::size_t>(expert)] >= 0) {
                ++expert;
            }
            if (expert == lr.desc.shape.experts) throw std::logic_error("missing spill floor row");
            impl.copy_expert_to_vram_async(lr, expert, slot, compute_stream);
            lr.lru.warm_slot(slot, expert);
        }
    }
    impl.upload_slot_tables_async(compute_stream);
    impl.prefill.off_experts.assign(impl.layers.size(), {});
    auto* map_all_ptr = impl.prefill.miss_map.data();
    const auto map_all_bytes = impl.prefill.miss_map_all_dev.bytes();
    for (std::size_t i = 0; i < impl.layers.size(); ++i) {
        const Impl::LayerRuntime& lr = impl.layers[i];
        const std::span<const int32_t> tab = lr.lru.expert_to_slot();
        auto& off = impl.prefill.off_experts[i];
        int32_t* layer_map = map_all_ptr + lr.tab_offset;
        if (lr.desc.is_drafter_layer) {
            std::fill_n(layer_map, lr.desc.shape.experts, -1);
            continue;
        }
        for (int e = 0; e < lr.desc.shape.experts; ++e) {
            if (tab[static_cast<std::size_t>(e)] < 0) {
                layer_map[e] = static_cast<int32_t>(off.size());
                off.push_back(e);
            } else {
                layer_map[e] = -1;
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(impl.prefill.miss_map_all_dev.data(), map_all_ptr, map_all_bytes,
                               cudaMemcpyHostToDevice, impl.copy_stream.get()));
    cuda::sync_setup(impl.copy_stream.get());

    const int first_layer = impl.find_first_non_drafter_layer(0);
    if (first_layer >= 0) {
        impl.prefetch_prefill_bank(0, first_layer, 0);
        const auto [second_layer, second_wave] = impl.find_next_wave(first_layer, 0);
        if (second_layer >= 0) {
            impl.prefetch_prefill_bank(1, second_layer, second_wave);
        }
    }
    return guard;
}

void SpillMoe::abort() noexcept {
    if (impl_ == nullptr) return;
    if (impl_->bell_mapped) {
        std::atomic_ref<uint32_t> abort_flag(impl_->bell_host()->abort);
        abort_flag.store(1u, std::memory_order_release);
    }
    impl_->window_active.store(false, std::memory_order_release);
}

void SpillMoe::recover(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::recover: null instance");
    Impl& impl = *impl_;
    abort();
    cuda::NothrowDeviceGuard dev_guard(impl.cfg.device_id);
    if (compute_stream != nullptr) cuda::drain_teardown(compute_stream);
    cuda::drain_teardown(impl.copy_stream.get());
    impl.wait_server_idle();

    impl.log_in_flight = false;
    {
        std::lock_guard lk(impl.err_mu);
        impl.server_err = nullptr;
    }

    auto* bell = impl.bell_host();
    std::atomic_ref<uint32_t>(bell->ring_ticket).store(0u, std::memory_order_relaxed);
    bell->meta = 0u;
    std::atomic_ref<uint32_t>(bell->done_ticket).store(0u, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(bell->abort).store(0u, std::memory_order_release);
    impl.last_served_ticket.store(0u, std::memory_order_release);

    for (Impl::LayerRuntime& lr : impl.layers) {
        Impl::clear_layer_claims(lr);
    }

    const cudaError_t sticky = cudaPeekAtLastError();
    if (cuda::is_fatal_error(sticky)) {
        CUDA_CHECK(sticky);
    }
    (void)cudaGetLastError();
    const cudaError_t probe = cudaStreamQuery(compute_stream);
    if (probe != cudaSuccess && probe != cudaErrorNotReady) {
        if (cuda::is_fatal_error(probe)) {
            CUDA_CHECK(probe);
        }
        (void)cudaGetLastError();
        return;
    }

    if (impl.prefill.active) {
        impl.prefill.restore_slots.clear();
        impl.prefill.pe128_tokens.assign(impl.layers.size(), 0);
        impl.prefill.pe128_cursor.assign(impl.layers.size(), 0);
        impl.prefill.off_experts.clear();
        impl.prefill.bank_layer.fill(-1);
        impl.prefill.bank_wave.fill(-1);
        impl.prefill.bank_done_recorded.fill(false);
        impl.prefill.io_stage_in_flight.fill(false);
        impl.prefill.io_stage_pin = {};
        impl.prefill.active_layer = -1;
        impl.prefill.active = false;
        impl.prefill.stream = nullptr;
    }

    CUDA_CHECK(cudaMemsetAsync(impl.d_seq.data(), 0, sizeof(uint32_t), compute_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_merge_state.data(), 0, sizeof(uint32_t), compute_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF,
                               impl.total_log_elems * sizeof(int32_t), compute_stream));

    impl.upload_slot_tables_async(compute_stream);
    cuda::sync_setup(compute_stream);

    if (lent_bytes() > 0 && !is_fallback_vmm()) {
        std::vector<int> max_counts;
        max_counts.reserve(impl.layers.size());
        for (const Impl::LayerRuntime& lr : impl.layers) max_counts.push_back(lr.max_slots);
        restore_slots(max_counts, compute_stream, impl.reservoir);
        cuda::sync_setup(compute_stream);
    }
}

model::MoeCacheView SpillMoe::cache_view(bool startup) {
    model::MoeCacheView view;
    const auto& layers = impl_->layers;
    float largest = 0;
    for (const auto& lr : layers) largest = std::max(largest, lr.desc.slot_weight);
    const int shift = 30 - std::ilogb(largest);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& lr = impl_->layers[i];
        const auto& d = lr.desc;
        const int slots = startup ? d.vram_slots : lr.max_slots;
        const auto weight = static_cast<uint32_t>(std::ldexp(d.slot_weight, shift));
        view.layers.push_back({d.layer, lr.floor_slots, slots, weight});
        view.live.push_back(lr.live_slots);
        const auto append = [&](cuda::Heap& heap, std::size_t stride) {
            view.planes.push_back({.mapped_bytes = heap.mapped_bytes(),
                                   .stride_bytes = stride,
                                   .granularity_bytes = heap.granularity_bytes(),
                                   .max_slots = slots,
                                   .is_fallback = heap.is_fallback(),
                                   .used_bytes = heap.used_bytes(),
                                   .chunks = heap.chunk_sizes(),
                                   .reserved_bytes = heap.reserved_bytes(),
                                   .layer_index = i});
            view.heaps.push_back(&heap);
        };
        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            if (lr.plane_is_vmm[p] && d.plane_strides[p] > 0u) {
                append(lr.plane_heaps[p], d.plane_strides[p]);
            }
        }
    }
    return view;
}

void SpillMoe::fence_lending() {
    impl_->check_server_error();
    if (impl_->window_active.load(std::memory_order_acquire)) {
        cuda::DeviceGuard dev_guard(impl_->cfg.device_id);
        Impl::WindowCloseGuard guard{*impl_};
        if (impl_->log_in_flight) {
            cuda::sync_download(impl_->log_done_ev);
            impl_->log_in_flight = false;
        } else if (impl_->bound_compute_stream != nullptr) {
            cuda::sync_setup(impl_->bound_compute_stream);
        }
        guard.commit();
    }
    impl_->wait_server_idle();
    cuda::DeviceGuard dev_guard(impl_->cfg.device_id);
    cuda::sync_setup(impl_->copy_stream.get());
}

void SpillMoe::commit_slots(std::span<const int> counts, Stream stream) {
    auto& impl = *impl_;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        auto& lr = impl.layers.at(i);
        const int old_live = lr.live_slots;
        if (counts[i] == old_live) continue;
        Impl::clear_layer_claims(lr);
        lr.lru.resize_live_slots(counts[i]);
        lr.live_slots = counts[i];
        if (counts[i] > old_live) {
            const auto table = lr.lru.expert_to_slot();
            std::vector<std::pair<int32_t, int>> seed_list;
            seed_list.reserve(static_cast<std::size_t>(counts[i] - old_live));
            int next_expert = 0;
            for (int s = old_live; s < counts[i]; ++s) {
                if (lr.lru.slot_state(s) != SlotState::empty) continue;
                while (next_expert < lr.desc.shape.experts &&
                       table[static_cast<std::size_t>(next_expert)] >= 0) {
                    ++next_expert;
                }
                if (next_expert >= lr.desc.shape.experts) break;
                seed_list.emplace_back(next_expert, s);
                ++next_expert;
            }
            if (!seed_list.empty()) {
                impl.warm_experts_batch_async(lr, seed_list, stream);
                for (const auto& [eid, slot] : seed_list) {
                    lr.lru.warm_slot(slot, eid);
                }
            }
        }
    }
    impl.upload_slot_tables_async(stream);
    const auto mapped = impl.current_mapped_bytes();
    impl.lent_bytes = impl.initial_vmm_bytes > mapped ? (impl.initial_vmm_bytes - mapped) : 0;
}

void SpillMoe::fill(Stream stream) {
    if (is_fallback_vmm()) return;
    auto& impl = *impl_;
    cuda::DeviceGuard guard(impl.cfg.device_id);
    cuda::sync_setup(impl.copy_stream.get());
    cuda::sync_setup(stream);
    const auto view = cache_view(true);
    const admission::Resource dev_res{admission::ResourceKind::device, impl.cfg.device_id};
    auto& ledger = cuda::memory_ledger();
    const auto verify = [&] {
        ledger.refresh(cuda::observe_memory, false, {&dev_res, 1});
        ledger.verify({&dev_res, 1});
    };
    const auto observe = [&]() -> gpu::Snapshot {
        verify();
        const auto snapshot = ledger.snapshot();
        return {snapshot.limits, snapshot.epoch};
    };
    const auto grow_to = [&](std::span<const int> target_counts) {
        for (std::size_t i = 0; i < view.planes.size(); ++i) {
            const auto& plane = view.planes[i];
            const auto target =
                model::moe_plane_target_bytes(plane, target_counts[plane.layer_index]);
            if (target > view.heaps[i]->mapped_bytes()) {
                view.heaps[i]->grow(target, plane.granularity_bytes);
            }
        }
        verify();
    };
    const auto shrink_to = [&](std::span<const int> target_counts) {
        for (std::size_t i = 0; i < view.planes.size(); ++i) {
            auto& heap = *view.heaps[i];
            const auto target = std::max(
                view.planes[i].mapped_bytes,
                model::moe_plane_target_bytes(view.planes[i],
                                              target_counts[view.planes[i].layer_index]));
            if (heap.mapped_bytes() > target) heap.shrink(target);
            if (heap.mapped_bytes() != target) {
                throw std::logic_error("failed to restore the protected spill cache");
            }
        }
        verify();
    };
    const model::CacheFillResult fill_res = model::execute_cache_fill(
        impl.cfg.device_id, view.layers, view.planes, observe, grow_to, shrink_to);
    const auto& counts = fill_res.committed_counts;
    if (fill_res.partial) {
        const int kept_min = counts.empty() ? 0 : *std::ranges::min_element(counts);
        const int req_min = fill_res.requested_counts.empty()
                                ? 0
                                : *std::ranges::min_element(fill_res.requested_counts);
        const std::string msg = "retained partial spill cache (" + std::to_string(kept_min) + "/" +
                                std::to_string(req_min) + " slots)";
        perf::state().note_engine("expert_fill_pressure", msg.c_str());
    }
    if (counts.size() == impl.layers.size() && counts != view.live) {
        try {
            for (std::size_t i = 0; i < counts.size(); ++i) {
                auto& lr = impl.layers[i];
                if (counts[i] == lr.live_slots) continue;
                const auto table = lr.lru.expert_to_slot();
                std::vector<std::pair<int32_t, int>> seed_list;
                seed_list.reserve(static_cast<std::size_t>(counts[i]));
                for (int s = 0; s < counts[i]; ++s) {
                    if (table[static_cast<std::size_t>(s)] != s) {
                        seed_list.emplace_back(s, s);
                    }
                }
                impl.warm_experts_batch_async(lr, seed_list, stream);
            }
            cuda::sync_setup(stream);
        } catch (...) {
            cuda::drain_teardown(stream);
            try {
                shrink_to(view.live);
            } catch (...) {
            }
            throw;
        }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            auto& lr = impl.layers[i];
            if (counts[i] == lr.live_slots) continue;
            Impl::clear_layer_claims(lr);
            lr.lru.seed_initial(counts[i]);
            lr.max_slots = lr.live_slots = counts[i];
        }
        impl.upload_slot_tables_async(stream);
        cuda::sync_setup(stream);
        for (const Impl::LayerRuntime& lr : impl.layers) {
            if (!lr.desc.is_host_unpinned) continue;
            const auto drop_resident = [&](const os::MappedFile* file, const void* base_ptr,
                                           std::size_t stride) {
                if (file == nullptr || base_ptr == nullptr || lr.live_slots <= 0) return;
                file->advise_dontneed_range(
                    static_cast<const std::byte*>(base_ptr),
                    static_cast<std::size_t>(lr.live_slots) * stride);
            };
            for (std::size_t p = 0; p < k_spill_planes; ++p) {
                if (lr.desc.plane_strides[p] > 0u) {
                    drop_resident(lr.desc.plane_files[p],
                                  expert_plane_ptr(lr.desc.host_experts, p),
                                  lr.desc.plane_strides[p]);
                }
            }
        }
    } else if (counts.size() == impl.layers.size()) {
        for (std::size_t i = 0; i < counts.size(); ++i) {
            impl.layers[i].max_slots = counts[i];
        }
    }
    if (!impl.layers.empty() && impl.layers[0].desc.shape.experts > 0) {
        impl.crossover_input.hit_rate =
            static_cast<double>(impl.layers[0].live_slots) /
            static_cast<double>(impl.layers[0].desc.shape.experts);
        impl.crossover_tokens = compute_crossover_tokens(impl.crossover_input);
    }
    impl.initial_vmm_bytes = impl.current_mapped_bytes();
    impl.lent_bytes = 0;
}

void SpillMoe::lend_slots(const model::MoeCacheView& view, std::span<const int> counts,
                          Stream stream, cuda::VmmReservoir* reservoir) {
    std::vector<cuda::VmmTarget> targets;
    for (const auto& plane : view.planes) {
        const auto bytes = model::moe_plane_target_bytes(plane, counts[plane.layer_index]);
        if (bytes > plane.mapped_bytes) throw std::logic_error("invalid spill loan");
        targets.push_back(cuda::VmmTarget::for_plane(plane, bytes));
    }
    std::vector<cuda::VmmChunk> pool;
    cuda::transfer_vmm(view.heaps, targets, pool);
    if (reservoir) reservoir->deposit(std::move(pool));
    commit_slots(counts, stream);
}

void SpillMoe::restore_slots(std::span<const int> counts, Stream stream,
                             cuda::VmmReservoir* reservoir) {
    auto view = cache_view();
    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] > view.layers.at(i).max_slots) {
            throw std::logic_error("spill restore target exceeds the prepared prefix");
        }
        view.layers[i].max_slots = counts[i];
    }
    for (auto& mp : view.planes) {
        mp.max_slots = view.layers[mp.layer_index].max_slots;
    }
    const model::ElasticStepInput input{.shrink = true, .device = impl_->cfg.device_id};
    const auto applied = view.apply(
        input, {}, view.heaps, reservoir, stream, {}, {}, {}, {},
        [&]() {
            auto cur = cache_view();
            for (auto& mp : cur.planes) mp.max_slots = view.layers[mp.layer_index].max_slots;
            return cur.planes;
        });
    if (applied.applied && !applied.plan.counts.empty()) commit_slots(applied.plan.counts, stream);
    if (!std::ranges::equal(applied.applied ? applied.plan.counts : view.live, counts)) {
        perf::state().note("expert_restore_pressure", "retained a partial spill cache");
    }
}

std::size_t SpillMoe::set_kv_lend_bytes(std::size_t target_lent_bytes, Stream stream) {
    if (is_fallback_vmm() || target_lent_bytes == lent_bytes()) return lent_bytes();
    cuda::DeviceGuard guard(impl_->cfg.device_id);
    cuda::sync_setup(stream);
    fence_lending();
    const auto view = cache_view();
    const gpu::CacheSchedule schedule(view.layers);
    const gpu::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
    const auto max_bytes = impl_->initial_vmm_bytes - std::min(target_lent_bytes, impl_->initial_vmm_bytes);
    const auto best = gpu::largest_fitting(std::span(&range, 1), [&](int n) {
        return cache_bytes(view, schedule.prefix(static_cast<std::size_t>(n))) <= max_bytes;
    });
    const auto counts = schedule.prefix(static_cast<std::size_t>(best.value_or(0)));
    if (counts == view.live) return lent_bytes();
    if (target_lent_bytes > lent_bytes()) lend_slots(view, counts, stream, impl_->reservoir);
    else restore_slots(counts, stream, impl_->reservoir);
    return lent_bytes();
}

void SpillMoe::set_reservoir(cuda::VmmReservoir* reservoir) noexcept {
    if (impl_ != nullptr) impl_->reservoir = reservoir;
}

SpillStats SpillMoe::stats() const noexcept {
    SpillStats s{};
    if (impl_ == nullptr) return s;
    const uint64_t hits = impl_->stat_hits.load(std::memory_order_relaxed);
    const uint64_t misses = impl_->stat_misses.load(std::memory_order_relaxed);
    const uint64_t cpu_m = impl_->stat_cpu_misses.load(std::memory_order_relaxed);
    const uint64_t promos = impl_->stat_promotions.load(std::memory_order_relaxed);
    s.is_active = true;
    s.mode = SpillMode::hybrid;
    s.hit_pct = (hits + misses > 0) ? (100.0 * static_cast<double>(hits) /
                                       static_cast<double>(hits + misses))
                                    : 100.0;
    s.cpu_misses = cpu_m;
    s.promotions = promos;
    s.crossover_tokens = impl_->crossover_tokens;
    s.miss_frac_ema = impl_->miss_frac_ema.load(std::memory_order_relaxed);
    s.measured_pcie_gbps = impl_->measured_pcie_gbps;
    s.off_gpu_expert_bytes = impl_->current_off_gpu_bytes();
    const int n_layers = static_cast<int>(impl_->layers.size());
    s.spilled_layers = n_layers;
    if (n_layers > 0) {
        int min_live = impl_->layers[0].live_slots;
        int max_cap = impl_->layers[0].max_slots;
        for (int i = 1; i < n_layers; ++i) {
            min_live = std::min(min_live, impl_->layers[static_cast<std::size_t>(i)].live_slots);
            max_cap = std::max(max_cap, impl_->layers[static_cast<std::size_t>(i)].max_slots);
        }
        s.min_layer_live_slots = min_live;
        s.max_layer_slots = max_cap;
    }
    return s;
}

int SpillMoe::layer_count() const noexcept {
    return impl_ != nullptr ? static_cast<int>(impl_->layers.size()) : 0;
}

int SpillMoe::layer_id(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].desc.layer;
}

int SpillMoe::num_experts(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].desc.shape.experts;
}

int SpillMoe::live_slots(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].live_slots;
}

int SpillMoe::max_slots(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].max_slots;
}

int SpillMoe::crossover_tokens() const noexcept {
    return impl_ != nullptr ? impl_->crossover_tokens : 0;
}

double SpillMoe::measured_pcie_gbps() const noexcept {
    return impl_ != nullptr ? impl_->measured_pcie_gbps : 0.0;
}

std::size_t SpillMoe::lent_bytes() const noexcept {
    return impl_ != nullptr ? impl_->lent_bytes : 0;
}

bool SpillMoe::is_fallback_vmm() const noexcept {
    return impl_ != nullptr ? impl_->is_fallback_vmm : true;
}

bool resolve_pinned_host_experts(std::span<const cuda::PinnedHost> pinned,
                                 const kernels::Expert& dev_expert, const kernels::MoeShape& shape,
                                 kernels::Expert& host_expert_out,
                                 std::array<std::size_t, k_spill_planes>& plane_strides_out) {
    std::vector<HostSpanMapping> mappings;
    mappings.reserve(pinned.size() * 2u);
    for (const cuda::PinnedHost& buf : pinned) {
        if (!buf) continue;
        const void* dev_p = buf.device_ptr();
        const void* host_p = buf.data();
        if (dev_p != nullptr) {
            mappings.push_back(HostSpanMapping{
                .device_ptr = dev_p,
                .host_ptr = host_p,
                .bytes = buf.bytes(),
            });
        }
        if (dev_p != host_p) {
            mappings.push_back(HostSpanMapping{
                .device_ptr = host_p,
                .host_ptr = host_p,
                .bytes = buf.bytes(),
            });
        }
    }
    return resolve_host_expert_planes(mappings, dev_expert, shape, host_expert_out,
                                      plane_strides_out);
}

std::unique_ptr<SpillMoe> try_create_pinned_hybrid_spill(
    const gpu::MemoryPlan& plan, const kernels::MoeShape& shape,
    std::span<const cuda::PinnedHost> moe_pinned, std::span<const PinnedSpillLayerBinding> layers,
    bool use_vmm, const gpu::Facts& facts, Stream stream, std::string_view log_prefix) {
    if (plan.resolved_spill_mode != SpillMode::hybrid || !plan.has_spilled_experts ||
        layers.empty()) {
        return nullptr;
    }
    const auto plan_for_layer = [&](int layer_id) noexcept {
        for (const gpu::LayerExpertPlan& lp : plan.expert_layers) {
            if (lp.layer == layer_id) return lp;
        }
        return gpu::LayerExpertPlan{.layer = layer_id, .primary_vram_slots = shape.experts};
    };

    SpillMoeConfig scfg{};
    scfg.device_id = plan.cards.empty() ? 0 : plan.cards[0].device_id;
    scfg.max_decode_rows = k_spill_max_decode_rows;
    scfg.use_l2_prefetch = true;
    scfg.use_vmm = use_vmm;
    scfg.require_profitable = !plan.spill_mode_explicit && plan.gpu_floor_fits_reserved_kv;
    const bool use_initial_vmm_slots = scfg.use_vmm && cuda::vmm_supported(scfg.device_id);

    std::vector<PinnedSpillLayerBinding> bound_layers;
    int total_spilled_layers = 0;
    for (const PinnedSpillLayerBinding& binding : layers) {
        const gpu::LayerExpertPlan lp = plan_for_layer(binding.layer_id);
        if (lp.peer_vram_slots != 0 || lp.primary_vram_slots >= shape.experts) continue;
        ++total_spilled_layers;
        if (lp.primary_vram_slots <= 0 || binding.experts == nullptr) continue;
        const weights::Expert& ex = *binding.experts;
        if (!supports_cpu_miss_compute_layer(
                ex.w13_format, ex.w13_layout, ex.w2_format, ex.w2_layout, ex.gate_up, shape.hidden,
                shape.inter, ex.exl3_w13_bits, ex.exl3_w2_bits, ex.exl3_codebook, ex.exl3_flags,
                true)) {
            continue;
        }
        SpillMoeLayerDesc desc{};
        desc.layer = binding.layer_id;
        desc.vram_slots = lp.primary_vram_slots;
        desc.slot_weight = 1.0f;
        desc.shape = shape;
        if (!resolve_pinned_host_experts(moe_pinned, ex, desc.shape, desc.host_experts,
                                         desc.plane_strides)) {
            continue;
        }
        desc.w13_stride_bytes = desc.plane_strides[0];
        desc.w2_stride_bytes = desc.plane_strides[3];
        if (use_initial_vmm_slots) {
            desc.initial_slots = std::min(desc.vram_slots, desc.shape.top_k);
        }
        scfg.layers.push_back(desc);
        bound_layers.push_back(binding);
    }
    if (scfg.layers.empty() || static_cast<int>(scfg.layers.size()) != total_spilled_layers) {
        return nullptr;
    }

    auto spill = SpillMoe::create(scfg, facts, stream);
    if (!spill) {
        char msg[192];
        std::snprintf(
            msg, sizeof(msg),
            "%.*s: spill-moe hybrid skipped (GPU moe_cache faster for pinned host)",
            static_cast<int>(log_prefix.size()), log_prefix.data());
        log::info(msg);
        return nullptr;
    }
    for (std::size_t si = 0; si < bound_layers.size(); ++si) {
        *bound_layers[si].experts = spill->layer_gpu_view(static_cast<int>(si));
        if (bound_layers[si].spill_index != nullptr) {
            *bound_layers[si].spill_index = static_cast<int>(si);
        }
    }
    char msg[224];
    std::snprintf(
        msg, sizeof(msg),
        "%.*s: spill-moe hybrid active (%zu layers, m_cross=%d, %.2f GiB pinned host)",
        static_cast<int>(log_prefix.size()), log_prefix.data(), bound_layers.size(),
        spill->crossover_tokens(),
        static_cast<double>(cuda::PinnedHost::total_pinned_bytes()) /
            static_cast<double>(std::size_t{1} << 30));
    log::info(msg);
    return spill;
}

}  // namespace seppia::models
