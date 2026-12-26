#include "core/dma_batch_host.h"

#include "core/perf.h"

namespace seppia::cuda {

void DmaDeviceAliasCache::reset() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& slot : state_) {
        slot.store(-1, std::memory_order_release);
    }
}

bool DmaDeviceAliasCache::needs_device_alias(const DmaAliasOps& ops) noexcept {
    if (ops.get_device == nullptr || ops.can_use_host_ptr == nullptr) return true;
    const int device = ops.get_device(ops.user);
    if (device < 0) return true;
    if (device >= k_max_devices) {
        return ops.can_use_host_ptr(device, ops.user) <= 0;
    }
    const auto idx = static_cast<std::size_t>(device);
    int8_t cached = state_[idx].load(std::memory_order_acquire);
    if (cached >= 0) return cached == 0;

    std::lock_guard<std::mutex> lock(mu_);
    cached = state_[idx].load(std::memory_order_relaxed);
    if (cached >= 0) return cached == 0;

    const int can_use = ops.can_use_host_ptr(device, ops.user);
    if (can_use < 0) return true;
    const int8_t stored = (can_use == 0) ? int8_t{0} : int8_t{1};
    state_[idx].store(stored, std::memory_order_release);
    return stored == 0;
}

namespace {

template <class Ptr>
Ptr resolve_dma_operand_impl(Ptr ptr, bool needs_alias, const DmaAliasOps& ops,
                             bool* is_pageable_out) noexcept {
    if (is_pageable_out != nullptr) *is_pageable_out = false;
    if (!needs_alias || ptr == nullptr || ops.query_ptr == nullptr) return ptr;

    const DmaPtrAttrs attrs = ops.query_ptr(ptr, ops.user);
    if (attrs.kind == DmaPtrKind::host_registered && attrs.device_ptr != nullptr) {
        return attrs.device_ptr;
    }
    if (attrs.kind == DmaPtrKind::unregistered && is_pageable_out != nullptr) {
        *is_pageable_out = true;
    }
    return ptr;
}

}  // namespace

const void* resolve_dma_operand(const void* ptr, bool needs_alias, const DmaAliasOps& ops,
                                bool* is_pageable_out) noexcept {
    return resolve_dma_operand_impl(ptr, needs_alias, ops, is_pageable_out);
}

void* resolve_dma_operand(void* ptr, bool needs_alias, const DmaAliasOps& ops,
                          bool* is_pageable_out) noexcept {
    return resolve_dma_operand_impl(ptr, needs_alias, ops, is_pageable_out);
}

DmaResolvedWave build_dma_wave(std::span<const DmaCopy> ops, std::size_t start_offset,
                               bool needs_alias, const DmaAliasOps& alias_ops) noexcept {
    DmaResolvedWave wave{};
    std::size_t offset = start_offset;
    while (offset < ops.size() && wave.count < DmaBatch::k_max_wave_ops) {
        const DmaCopy& op = ops[offset++];
        if (op.bytes == 0) continue;
        bool dst_pageable = false;
        bool src_pageable = false;
        wave.dsts[wave.count] = resolve_dma_operand(op.dst, needs_alias, alias_ops, &dst_pageable);
        wave.srcs[wave.count] = resolve_dma_operand(op.src, needs_alias, alias_ops, &src_pageable);
        wave.sizes[wave.count] = op.bytes;
        wave.saw_pageable_dst = wave.saw_pageable_dst || dst_pageable;
        wave.saw_pageable_src = wave.saw_pageable_src || src_pageable;
        ++wave.count;
    }
    wave.next_offset = offset;
    if (wave.saw_pageable_src) {
        perf::state().note("pageable_h2d",
                           "cuda::DmaBatch copied from unregistered pageable host memory");
    }
    return wave;
}

}  // namespace seppia::cuda
