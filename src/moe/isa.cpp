#include "moe/isa.h"

#include "core/check.h"
#include "core/convert.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace seppia::moe {
namespace {

namespace kcpu = kernels::cpu::moe;

void dispatch_probe_matvec(CpuMoeIsa isa, const uint8_t* w_base, int row_begin, int row_end,
                           int cols, const uint16_t* x_bf16, const float* x_f32, int nt,
                           float* y_out, int y_stride) noexcept {
    if (isa == CpuMoeIsa::avx512_bf16) {
        kcpu::mxfp4_matvec_avx512_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                       y_stride);
    } else if (isa == CpuMoeIsa::scalar) {
        kcpu::mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                       y_stride);
    } else if (isa == CpuMoeIsa::avx512_vnni) {
        kcpu::mxfp4_matvec_avx512_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out,
                                      y_stride);
    } else {
        kcpu::mxfp4_matvec_avx2(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
    }
}

}  // namespace

ExpertPoolPlan plan_expert_pool(const os::CpuTopology& topo, int gpu_numa_node,
                                std::size_t host_expert_bytes, std::size_t gpu_numa_free_bytes,
                                bool is_gpu_numa_allowed) noexcept {
    ExpertPoolPlan plan{};
    const int usable = std::max(1, topo.usable_physical_cores);
    int n = std::max(1, usable - 1);
    if (n >= 16) --n;
    const bool is_hybrid = topo.perf_cores > 0 && topo.eff_cores > 0;
    if (is_hybrid) {
        const int hybrid_cap = std::max(1, topo.perf_cores - 1 + topo.eff_cores / 2);
        n = std::min(n, hybrid_cap);
    }
    if (topo.cgroup_cpu_quota > 0) {
        n = std::min(n, std::max(1, topo.cgroup_cpu_quota - 1));
    }
    n = std::clamp(n, 1, k_max_pool_workers);
    plan.worker_count = n;

    std::vector<const os::CpuL3Group*> selected_groups;
    const bool can_pin_numa = topo.numa_node_count > 1 && gpu_numa_node >= 0 &&
                              is_gpu_numa_allowed && gpu_numa_free_bytes >= host_expert_bytes;
    if (can_pin_numa) {
        int local_cores = 0;
        std::vector<const os::CpuL3Group*> local_groups;
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (g.numa_node == gpu_numa_node && !g.physical_cpu_ids.empty()) {
                local_groups.push_back(&g);
                local_cores += static_cast<int>(g.physical_cpu_ids.size());
            }
        }
        if (local_cores >= n) {
            plan.is_numa_pinned = true;
            plan.pinned_numa_node = gpu_numa_node;
            selected_groups = std::move(local_groups);
        }
    }

    if (selected_groups.empty() && !is_hybrid) {
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (!g.physical_cpu_ids.empty()) selected_groups.push_back(&g);
        }
    }

    if (selected_groups.size() >= 2u && !is_hybrid) {
        std::size_t min_l3 = std::numeric_limits<std::size_t>::max();
        std::size_t max_l3 = 0;
        int total_group_cores = 0;
        for (const os::CpuL3Group* g : selected_groups) {
            min_l3 = std::min(min_l3, g->l3_size_bytes);
            max_l3 = std::max(max_l3, g->l3_size_bytes);
            total_group_cores += static_cast<int>(g->physical_cpu_ids.size());
        }
        if (min_l3 > 0 && max_l3 > min_l3) {
            std::vector<const os::CpuL3Group*> large_groups;
            int large_cores = 0;
            for (const os::CpuL3Group* g : selected_groups) {
                if (g->l3_size_bytes == max_l3) {
                    large_groups.push_back(g);
                    large_cores += static_cast<int>(g->physical_cpu_ids.size());
                }
            }
            if (large_cores >= 4 && large_cores * 2 >= total_group_cores) {
                selected_groups = std::move(large_groups);
                n = std::clamp(std::min(n, large_cores), 1, k_max_pool_workers);
                plan.worker_count = n;
            }
        }
    }

    plan.worker_cpu_sets.resize(static_cast<std::size_t>(n));
    if (!selected_groups.empty()) {
        std::vector<std::size_t> cursor(selected_groups.size(), 0);
        for (int w = 0; w < n; ++w) {
            const std::size_t start_g = static_cast<std::size_t>(w) % selected_groups.size();
            for (std::size_t off = 0; off < selected_groups.size(); ++off) {
                const std::size_t gi = (start_g + off) % selected_groups.size();
                const auto& ids = selected_groups[gi]->physical_cpu_ids;
                if (cursor[gi] < ids.size()) {
                    plan.worker_cpu_sets[static_cast<std::size_t>(w)] = {ids[cursor[gi]++]};
                    break;
                }
            }
            if (plan.worker_cpu_sets[static_cast<std::size_t>(w)].empty()) {
                plan.worker_cpu_sets[static_cast<std::size_t>(w)] =
                    selected_groups[start_g]->physical_cpu_ids;
            }
        }
    }
    return plan;
}

int compute_crossover_tokens(const CrossoverInput& in) noexcept {
    constexpr int k_min_cross = 32;
    constexpr int k_max_cross = 2048;
    if (in.pcie_h2d_gbps <= 0.0 || in.cpu_gflops <= 0.0 || in.experts <= 0 || in.top_k <= 0 ||
        in.hidden <= 0 || in.expert_slab_bytes == 0 || in.eff_bytes_per_weight <= 0.0) {
        return 64;
    }
    if (in.dram_gbps < 0.85 * in.pcie_h2d_gbps) return 64;
    const double alpha = std::clamp(in.hit_rate, 0.0, 1.0);
    const double hbm_term = (in.hbm_gbps > 0.0) ? ((1.0 - alpha) / in.hbm_gbps) : 0.0;
    const double num = (1.0 / in.pcie_h2d_gbps) + hbm_term;
    const double den = (2.0 / (in.eff_bytes_per_weight * in.cpu_gflops)) +
                       (6.0 * static_cast<double>(in.hidden)) /
                           (static_cast<double>(in.expert_slab_bytes) * in.pcie_h2d_gbps);
    if (den <= 0.0 || !std::isfinite(num / den)) return 64;
    const double m_cross = num / den;
    const double raw = (static_cast<double>(in.experts) / static_cast<double>(in.top_k)) * m_cross;
    if (!std::isfinite(raw)) return k_max_cross;
    return std::clamp(static_cast<int>(std::floor(raw)), k_min_cross, k_max_cross);
}

bool should_stage_spill_prefill(int prompt_tokens, int crossover_tokens) noexcept {
    return prompt_tokens > 0 && prompt_tokens >= std::max(1, crossover_tokens);
}

bool is_pinned_hybrid_spill_profitable(const CrossoverInput& in) noexcept {
    constexpr double k_hybrid_fixed_us = 60.0;
    constexpr double k_min_hybrid_speedup = 1.35;
    if (in.dram_gbps <= 0.0 || in.pcie_h2d_gbps <= 0.0 || in.cpu_gflops <= 0.0 || in.top_k <= 0 ||
        in.expert_slab_bytes == 0 || in.eff_bytes_per_weight <= 0.0) {
        return false;
    }
    const double alpha = std::clamp(in.hit_rate, 0.0, 1.0);
    const double miss_frac = 1.0 - alpha;
    const double eff_misses =
        std::max(1.0, static_cast<double>(in.top_k) * std::pow(miss_frac, 2.5));
    const double slab_kb = static_cast<double>(in.expert_slab_bytes) * 1e-3;
    const double weights_k = slab_kb / in.eff_bytes_per_weight;
    const double t_cpu_expert_us =
        std::max(slab_kb / in.dram_gbps, (2.0 * weights_k) / in.cpu_gflops);
    const double t_gpu_expert_us =
        slab_kb * ((1.0 / in.pcie_h2d_gbps) + (in.hbm_gbps > 0.0 ? (1.0 / in.hbm_gbps) : 0.0));
    const double t_cpu_layer_us = k_hybrid_fixed_us + eff_misses * t_cpu_expert_us;
    const double t_gpu_layer_us = eff_misses * t_gpu_expert_us;
    return std::isfinite(t_cpu_layer_us) && std::isfinite(t_gpu_layer_us) &&
           t_gpu_layer_us >= k_min_hybrid_speedup * t_cpu_layer_us;
}

bool is_cpu_moe_isa_supported(const os::CpuFeatures& features, CpuMoeIsa isa) noexcept {
    if (isa == CpuMoeIsa::scalar) return true;
#if defined(__x86_64__) || defined(_M_X64)
    if (!features.has_fma || !features.has_f16c) return false;
    switch (isa) {
        case CpuMoeIsa::scalar: return true;
        case CpuMoeIsa::avx2: return features.has_avx2;
        case CpuMoeIsa::avx2_vnni: return features.has_avx2 && features.has_avx_vnni;
        case CpuMoeIsa::avx512_vnni:
            return features.has_avx512f && features.has_avx512bw && features.has_avx512vl &&
                   features.has_avx512dq && features.has_avx512_vnni;
        case CpuMoeIsa::avx512_bf16:
            return features.has_avx512f && features.has_avx512bw && features.has_avx512vl &&
                   features.has_avx512dq && features.has_avx512_vnni &&
                   features.has_avx512_bf16 && features.has_avx512_vbmi;
    }
#else
    (void)features;
#endif
    return false;
}

CpuMoeIsa pick_cpu_moe_isa(const os::CpuFeatures& features) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    for (const CpuMoeIsa cand : {CpuMoeIsa::avx512_bf16, CpuMoeIsa::avx512_vnni,
                                 CpuMoeIsa::avx2_vnni, CpuMoeIsa::avx2}) {
        if (is_cpu_moe_isa_supported(features, cand)) return cand;
    }
#else
    (void)features;
#endif
    return CpuMoeIsa::scalar;
}

std::pair<int, int> partition_rows_quarter_tail(int total_rows, int parts, int part_idx,
                                                int row_align) noexcept {
    if (total_rows <= 0) return {0, 0};
    if (parts <= 1) return {0, total_rows};
    if (row_align > 1) {
        const int blocks = total_rows / row_align;
        const auto [b0, b1] = partition_rows_quarter_tail(blocks, parts, part_idx, 1);
        const int r0 = b0 * row_align;
        const int r1 = (part_idx + 1 >= parts) ? total_rows : (b1 * row_align);
        return {r0, r1};
    }
    const int clamped_idx = std::clamp(part_idx, 0, parts - 1);
    const int tail_parts = std::max(1, parts / 4);
    const int head_parts = parts - tail_parts;
    const int64_t total_w = static_cast<int64_t>(2) * head_parts + tail_parts;
    const int64_t w0 = (clamped_idx <= head_parts)
                           ? (static_cast<int64_t>(2) * clamped_idx)
                           : (static_cast<int64_t>(2) * head_parts + (clamped_idx - head_parts));
    const int64_t w1 = w0 + ((clamped_idx < head_parts) ? 2 : 1);
    const int r0 = static_cast<int>((static_cast<int64_t>(total_rows) * w0) / total_w);
    const int r1 = (clamped_idx + 1 == parts)
                       ? total_rows
                       : static_cast<int>((static_cast<int64_t>(total_rows) * w1) / total_w);
    return {r0, r1};
}

void convert_row_bf16(const float* src, int cols, uint16_t* dst) noexcept {
    for (int i = 0; i < cols; ++i) dst[i] = f32_to_bf16(src[i]);
}

std::size_t required_expert_plane_bytes(const weights::Expert& ex, const weights::MoeShape& shape,
                                        std::size_t plane) noexcept {
    if (shape.hidden <= 0 || shape.inter <= 0 || plane >= k_spill_planes) return 0;
    const bool is_w13 = (plane == 0u || plane == 1u || plane == 2u || plane == 6u);
    const weights::QuantFormat fmt = is_w13 ? ex.w13_format : ex.w2_format;
    const int rows = is_w13 ? weights::w13_rows(ex.gate_up, shape.inter) : shape.hidden;
    const int cols = is_w13 ? shape.hidden : shape.inter;
    const uint8_t bits = is_w13 ? ex.exl3_w13_bits : ex.exl3_w2_bits;
    const weights::FormatSpec spec = weights::format_spec(fmt);
    if (rows <= 0 || cols <= 0 || spec.qk <= 0 || spec.group_rows <= 0) return 0;
    if ((cols % spec.qk) != 0 || (rows % spec.group_rows) != 0) return 0;
    if (plane == 0u || plane == 3u) {
        if (fmt == weights::QuantFormat::exl3) {
            if (bits != 2u && bits != 3u && bits != 4u) return 0;
            return (static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) *
                    static_cast<std::size_t>(bits)) /
                   8u;
        }
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / spec.qk) *
               spec.block_bytes;
    }
    if (plane == 1u || plane == 4u) return weights::expert_scale_plane_bytes(fmt, rows, cols);
    if (plane == 2u || plane == 5u) return sizeof(float);
    if (plane == 6u || plane == 7u) {
        return fmt == weights::QuantFormat::exl3
                   ? static_cast<std::size_t>(rows) * sizeof(uint16_t)
                   : 0u;
    }
    return 0;
}

void validate_expert_planes(const weights::Expert& ex, const weights::MoeShape& shape,
                            const std::array<std::size_t, k_spill_planes>& plane_strides,
                            bool require_shared_w13_suh) {
    SEPPIA_CHECK(shape.experts > 0 && shape.top_k > 0 && shape.hidden > 0 && shape.inter > 0,
                 "spill: invalid MoE shape");
    SEPPIA_CHECK(supports_cpu_miss_compute_layer(
                     ex.w13_format, ex.w13_layout, ex.w2_format, ex.w2_layout, ex.gate_up,
                     shape.hidden, shape.inter, ex.exl3_w13_bits, ex.exl3_w2_bits,
                     ex.exl3_codebook, ex.exl3_flags, require_shared_w13_suh),
                 "spill: unsupported MoE format, layout, or dimensions for CPU miss compute");
    SEPPIA_CHECK(weights::is_supported_moe_act_layout(ex.gate_up, shape.act) &&
                     shape.act != Activation::swiglu7,
                 "spill: unsupported gate_up / MoeAct combination");
    if (ex.w2_layout == weights::ExpertLayout::mxfp4_col_g32) {
        SEPPIA_CHECK(ex.w13_format == weights::QuantFormat::mxfp4 &&
                         ex.w2_format == weights::QuantFormat::mxfp4 &&
                         ex.gate_up == weights::GateUpLayout::nongated &&
                         shape.act == Activation::squared_relu_tanh &&
                         (shape.hidden % 128) == 0,
                     "spill: mxfp4_col_g32 requires nongated squared_relu_tanh MXFP4 and "
                     "hidden % 128 == 0");
    }

    const auto check_matrix = [&](bool is_w13) {
        const std::size_t p_w = is_w13 ? 0u : 3u;
        const std::size_t p_s = is_w13 ? 1u : 4u;
        const std::size_t p_f = is_w13 ? 2u : 5u;
        const std::size_t p_v = is_w13 ? 6u : 7u;
        const weights::QuantFormat fmt = is_w13 ? ex.w13_format : ex.w2_format;

        const std::size_t req_w = required_expert_plane_bytes(ex, shape, p_w);
        SEPPIA_CHECK(expert_plane_ptr(ex, p_w) != nullptr && req_w > 0 &&
                         plane_strides[p_w] >= req_w,
                     "spill: missing or truncated expert weight plane");

        const void* s_ptr = expert_plane_ptr(ex, p_s);
        const std::size_t req_s = required_expert_plane_bytes(ex, shape, p_s);
        const bool needs_scale = fmt == weights::QuantFormat::int8 ||
                                 fmt == weights::QuantFormat::fp8_block ||
                                 fmt == weights::QuantFormat::mxfp8 ||
                                 fmt == weights::QuantFormat::mxfp8_block32 ||
                                 fmt == weights::QuantFormat::nvfp4 ||
                                 fmt == weights::QuantFormat::exl3;
        if (needs_scale) {
            SEPPIA_CHECK(s_ptr != nullptr && req_s > 0, "spill: missing required scale/suh plane");
            if (is_w13 && is_shared_exl3_w13_suh(ex)) {
                SEPPIA_CHECK(plane_strides[p_s] == 0u,
                             "spill: shared EXL3 w13_suh must have plane_strides[1] == 0");
            } else {
                SEPPIA_CHECK(plane_strides[p_s] >= req_s,
                             "spill: truncated expert scale/suh plane stride");
            }
        } else if (fmt == weights::QuantFormat::fp8 && s_ptr != nullptr) {
            SEPPIA_CHECK(plane_strides[p_s] >= req_s, "spill: truncated FP8 scale plane stride");
        }

        const void* f_ptr = expert_plane_ptr(ex, p_f);
        if (fmt == weights::QuantFormat::nvfp4) {
            SEPPIA_CHECK(f_ptr != nullptr && plane_strides[p_f] >= sizeof(float),
                         "spill: NVFP4 requires per-expert factor plane");
        } else if (f_ptr != nullptr) {
            SEPPIA_CHECK(plane_strides[p_f] >= sizeof(float),
                         "spill: truncated per-expert factor plane stride");
        }

        if (fmt == weights::QuantFormat::exl3) {
            const std::size_t req_v = required_expert_plane_bytes(ex, shape, p_v);
            SEPPIA_CHECK(expert_plane_ptr(ex, p_v) != nullptr && req_v > 0 &&
                             plane_strides[p_v] >= req_v,
                         "spill: missing or truncated EXL3 svh plane");
        }
    };
    check_matrix(true);
    check_matrix(false);
}

bool resolve_host_expert_planes(std::span<const HostSpanMapping> mappings,
                                const weights::Expert& dev_expert, const weights::MoeShape& shape,
                                weights::Expert& host_expert_out,
                                std::array<std::size_t, k_spill_planes>& plane_strides_out) {
    host_expert_out = dev_expert;
    plane_strides_out = {};
    if (shape.experts <= 0 || shape.top_k <= 0 || shape.hidden <= 0 || shape.inter <= 0) {
        return false;
    }
    if (!supports_cpu_miss_compute_layer(
            dev_expert.w13_format, dev_expert.w13_layout, dev_expert.w2_format,
            dev_expert.w2_layout, dev_expert.gate_up, shape.hidden, shape.inter,
            dev_expert.exl3_w13_bits, dev_expert.exl3_w2_bits, dev_expert.exl3_codebook,
            dev_expert.exl3_flags, true)) {
        return false;
    }

    const auto experts_u = static_cast<std::size_t>(shape.experts);
    for (std::size_t p = 0; p < k_spill_planes; ++p) {
        const void* ptr = expert_plane_ptr(dev_expert, p);
        if (ptr == nullptr) continue;
        const auto ptr_u = reinterpret_cast<std::uintptr_t>(ptr);
        const HostSpanMapping* found = nullptr;
        std::size_t off = 0;
        for (const HostSpanMapping& m : mappings) {
            if (m.device_ptr == nullptr || m.host_ptr == nullptr || m.bytes == 0) continue;
            const auto dev_u = reinterpret_cast<std::uintptr_t>(m.device_ptr);
            if (ptr_u >= dev_u && (ptr_u - dev_u) < m.bytes) {
                found = &m;
                off = static_cast<std::size_t>(ptr_u - dev_u);
                break;
            }
        }
        if (found == nullptr) return false;
        const std::size_t avail = found->bytes - off;
        set_expert_plane_ptr(host_expert_out, p, static_cast<const std::byte*>(found->host_ptr) + off);
        const std::size_t req = required_expert_plane_bytes(dev_expert, shape, p);
        if (req == 0) return false;
        if (p == 1u && is_shared_exl3_w13_suh(dev_expert)) {
            if (avail < req) return false;
            plane_strides_out[1u] = 0;
        } else {
            if (avail / experts_u < req) return false;
            plane_strides_out[p] = req;
        }
    }

    try {
        validate_expert_planes(host_expert_out, shape, plane_strides_out, true);
    } catch (...) {
        return false;
    }
    return true;
}

bool warm_down_until_ready(const uint8_t* ptr, std::size_t bytes,
                           const std::atomic<uint8_t>& ready,
                           const std::atomic<uint8_t>& epoch_abort) noexcept {
    std::size_t off = 0;
    uint8_t sink = 0;
    while (ready.load(std::memory_order_acquire) == 0) {
        if (epoch_abort.load(std::memory_order_acquire) != 0) return false;
        if (ptr != nullptr && off < bytes) {
            const std::size_t end = std::min(bytes, off + std::size_t{4096});
            for (; off < end; off += 64) {
                sink ^= *static_cast<const volatile uint8_t*>(ptr + off);
            }
        } else {
            os::cpu_relax();
        }
    }
    (void)sink;
    return epoch_abort.load(std::memory_order_acquire) == 0;
}

HostComputeProbe probe_host_compute(int worker_count) {
    const int n_workers = std::clamp(worker_count, 1, k_max_pool_workers);
    constexpr std::size_t k_dram_bytes = std::size_t{16} << 20;
    os::AlignedBuffer dram_buf(k_dram_bytes, 64);
    auto* dram_u64 = dram_buf.as<uint64_t>();
    const std::size_t n_u64 = k_dram_bytes / sizeof(uint64_t);
    for (std::size_t i = 0; i < n_u64; ++i) dram_u64[i] = i * 0x9E3779B97F4A7C15ULL;

    std::atomic<uint64_t> sink{0};
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const std::size_t beg = (n_u64 * static_cast<std::size_t>(w)) / n_workers;
                const std::size_t end = (n_u64 * static_cast<std::size_t>(w + 1)) / n_workers;
                uint64_t acc = 0;
                for (std::size_t i = beg; i < end; i += 8) acc += dram_u64[i];
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double dram_s = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());

    constexpr int k_probe_rows = 512;
    constexpr int k_probe_cols = 512;
    constexpr int k_probe_nt = 8;
    const std::size_t w_bytes = static_cast<std::size_t>(k_probe_rows) *
                                (k_probe_cols / kcpu::k_mxfp4_qk) * kcpu::k_mxfp4_block_bytes;
    os::AlignedBuffer w_buf(w_bytes, 64);
    auto* w_ptr = w_buf.as<uint8_t>();
    for (std::size_t i = 0; i < w_bytes; ++i) {
        w_ptr[i] = ((i % kcpu::k_mxfp4_block_bytes) == 0) ? uint8_t{127} : uint8_t{0x35};
    }

    os::AlignedBuffer x_f32_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(float),
                                64);
    os::AlignedBuffer x_bf16_buf(
        static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(uint16_t), 64);
    os::AlignedBuffer y_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_rows * sizeof(float), 64);
    for (int i = 0; i < k_probe_nt * k_probe_cols; ++i) {
        x_f32_buf.as<float>()[i] = 0.05f * static_cast<float>((i & 15) - 7);
    }
    for (int t = 0; t < k_probe_nt; ++t) {
        convert_row_bf16(x_f32_buf.as<float>() + static_cast<std::size_t>(t) * k_probe_cols,
                         k_probe_cols,
                         x_bf16_buf.as<uint16_t>() + static_cast<std::size_t>(t) * k_probe_cols);
    }

    const CpuMoeIsa isa = pick_cpu_moe_isa(os::probe_cpu_features());
    constexpr int k_iters = 4;
    const auto c0 = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const int r0 = (k_probe_rows * w) / n_workers;
                const int r1 = (k_probe_rows * (w + 1)) / n_workers;
                if (r0 >= r1) return;
                for (int it = 0; it < k_iters; ++it) {
                    dispatch_probe_matvec(isa, w_ptr, r0, r1, k_probe_cols,
                                          x_bf16_buf.as<uint16_t>(), x_f32_buf.as<float>(),
                                          k_probe_nt, y_buf.as<float>() + r0, k_probe_rows);
                }
            });
        }
    }
    const auto c1 = std::chrono::steady_clock::now();
    const double compute_s = std::max(1e-6, std::chrono::duration<double>(c1 - c0).count());
    const double flops = 2.0 * static_cast<double>(k_probe_rows) *
                         static_cast<double>(k_probe_cols) * static_cast<double>(k_probe_nt) *
                         static_cast<double>(k_iters);
    dram_buf = os::AlignedBuffer{};
    os::trim_heap();
    return HostComputeProbe{
        .dram_gbps = (static_cast<double>(k_dram_bytes) / 1e9) / dram_s,
        .cpu_gflops = (flops / 1e9) / compute_s,
    };
}

}  // namespace seppia::moe
