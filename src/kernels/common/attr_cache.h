#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace seppia::kernels {

inline constexpr int k_max_cuda_devices = 64;

enum class KernelAttrKind : uint8_t {
    max_dynamic_smem,
    preferred_carveout,
    non_portable_cluster,
};

namespace detail {

inline constexpr std::size_t k_attr_cache_slots = 1024;
inline constexpr int k_carveout_default = -1;
inline constexpr int k_carveout_unset = k_carveout_default - 1;
inline constexpr uint32_t k_cluster_bit = uint32_t{1} << 31;
inline constexpr uint32_t k_carveout_mask = k_cluster_bit - 1u;

static_assert(std::atomic<const void*>::is_always_lock_free);
static_assert(std::atomic<uint32_t>::is_always_lock_free);

struct KernelAttrSlot {
    std::atomic<const void*> fn{nullptr};
    std::atomic<uint32_t> smem{0};
    std::atomic<uint32_t> state{0};
};

static_assert(sizeof(KernelAttrSlot) == 16);

template <std::size_t k_slots = k_attr_cache_slots, int k_max_devices = k_max_cuda_devices>
class KernelAttrCache {
  public:
    static constexpr std::size_t k_slot_count = k_slots;
    static constexpr std::size_t k_slot_mask = k_slots - 1;
    static constexpr int k_device_limit = k_max_devices;

    static_assert(k_slots > 0 && (k_slots & k_slot_mask) == 0);
    static_assert(k_max_devices > 0);

    template <class SetAttrFn>
    void configure(int dev, const void* kernel, int smem_bytes, int carveout,
                   bool non_portable_cluster, SetAttrFn&& set_attr) {
        if (kernel == nullptr) return;
        const uint32_t want_smem =
            smem_bytes >= 0 ? static_cast<uint32_t>(smem_bytes) + 1u : 0u;
        const bool set_carveout = (carveout != k_carveout_unset);
        const uint32_t want_carveout =
            (set_carveout && carveout >= k_carveout_default &&
             static_cast<uint64_t>(static_cast<int64_t>(carveout) + 2) <= k_carveout_mask)
                ? static_cast<uint32_t>(carveout + 2)
                : 0u;
        if (want_smem == 0u && !set_carveout && !non_portable_cluster) return;

        if (KernelAttrSlot* slot = find_slot(dev, kernel, false); slot != nullptr) {
            const bool smem_ok =
                want_smem == 0u || slot->smem.load(std::memory_order_acquire) >= want_smem;
            const uint32_t cur_state = slot->state.load(std::memory_order_acquire);
            const bool carveout_ok =
                !set_carveout ||
                (want_carveout != 0u && (cur_state & k_carveout_mask) == want_carveout);
            const bool cluster_ok = !non_portable_cluster || (cur_state & k_cluster_bit) != 0u;
            if (smem_ok && carveout_ok && cluster_ok) return;
        }

        std::lock_guard<std::mutex> lock(mu_);
        KernelAttrSlot* slot = find_slot(dev, kernel, true);
        const bool need_smem =
            want_smem != 0u &&
            (slot == nullptr || slot->smem.load(std::memory_order_relaxed) < want_smem);
        uint32_t cur_state = slot != nullptr ? slot->state.load(std::memory_order_relaxed) : 0u;
        const bool need_carveout =
            set_carveout &&
            (want_carveout == 0u || slot == nullptr ||
             (cur_state & k_carveout_mask) != want_carveout);
        const bool need_cluster =
            non_portable_cluster && (slot == nullptr || (cur_state & k_cluster_bit) == 0u);

        if (need_smem) {
            set_attr(dev, kernel, KernelAttrKind::max_dynamic_smem, smem_bytes);
            if (slot != nullptr) slot->smem.store(want_smem, std::memory_order_release);
        }
        if (need_carveout) {
            set_attr(dev, kernel, KernelAttrKind::preferred_carveout, carveout);
            if (slot != nullptr && want_carveout != 0u) {
                cur_state = (cur_state & ~k_carveout_mask) | want_carveout;
                slot->state.store(cur_state, std::memory_order_release);
            }
        }
        if (need_cluster) {
            set_attr(dev, kernel, KernelAttrKind::non_portable_cluster, 1);
            if (slot != nullptr) {
                cur_state |= k_cluster_bit;
                slot->state.store(cur_state, std::memory_order_release);
            }
        }
    }

  private:
    KernelAttrSlot* find_slot(int dev, const void* kernel, bool insert) noexcept {
        if (dev < 0 || dev >= k_max_devices || kernel == nullptr) return nullptr;
        const auto addr = reinterpret_cast<std::uintptr_t>(kernel);
        const std::size_t base =
            static_cast<std::size_t>((addr >> 4) ^ (addr >> 13) ^ (addr >> 22)) & k_slot_mask;
        KernelAttrSlot* row = table_[dev];
        for (std::size_t i = 0; i < k_slots; ++i) {
            KernelAttrSlot& slot = row[(base + i) & k_slot_mask];
            const void* cur = slot.fn.load(std::memory_order_acquire);
            if (cur == kernel) return &slot;
            if (cur == nullptr) {
                if (!insert) return nullptr;
                slot.fn.store(kernel, std::memory_order_release);
                return &slot;
            }
        }
        return nullptr;
    }

    std::mutex mu_;
    KernelAttrSlot table_[k_max_devices][k_slots];
};

}  // namespace detail
}  // namespace seppia::kernels
