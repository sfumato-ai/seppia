#pragma once

#include "core/bump.h"
#include "core/checked.h"
#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace seppia::lora {

// Sequential factors share the largest required workspace.
struct FoldWorkspace {
    std::size_t minimum = 0;
    std::size_t full = 0;

    static std::size_t column_sums(int cols) {
        return checked::align_up(checked::mul(cols, sizeof(float)), detail::k_align_bytes);
    }

    void include(AdapterKind kind, int rows, int cols, bool input_dora) {
        const int strips = kind == AdapterKind::loha ? 2 : kind == AdapterKind::diff ? 0 : 1;
        const bool blas = kind == AdapterKind::lora || kind == AdapterKind::loha;
        const auto fixed = checked::add(blas ? detail::k_blas_ws_bytes : 0,
                                         input_dora ? column_sums(cols) : 0);
        const auto bytes = [&](int count) {
            if (strips == 0) return fixed;
            const auto payload = checked::mul(checked::mul(count, cols), sizeof(uint16_t));
            const auto strip = checked::align_up(payload, detail::k_align_bytes);
            return checked::add(fixed, checked::mul(strips, strip));
        };
        minimum = std::max(minimum, bytes(1));
        full = std::max(full, bytes(rows));
    }

    std::size_t bytes(std::size_t supplied = 0) const {
        constexpr std::size_t default_scratch = std::size_t{64} << 20;
        if (minimum == 0) return 0;
        if (supplied >= minimum) return supplied;
        return std::max(minimum, std::min(default_scratch, full));
    }
};

struct FoldLayout {
    std::size_t factor_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::size_t bf16_bytes = 0;
    std::size_t raw_bytes = 0;

    struct Buffers {
        void* factors;
        void* scratch;
        void* bf16;
        std::span<std::byte> raw;

        std::byte* source(std::size_t bytes) const {
            if (bytes > raw.size()) throw std::overflow_error("LoRA source exceeds stage");
            return raw.data();
        }
    };

    Buffers bind(Bump& bump) const {
        auto slot = [&](std::size_t bytes) {
            return bytes ? bump.alloc(bytes, detail::k_align_bytes) : nullptr;
        };
        auto* factors = slot(factor_bytes);
        auto* scratch = slot(scratch_bytes);
        auto* bf16 = slot(bf16_bytes);
        auto* raw = slot(raw_bytes);
        return {factors, scratch, bf16, {raw, raw ? raw_bytes : 0}};
    }

    std::size_t bytes() const {
        auto bump = Bump::measure();
        bind(bump);
        return bump.used_bytes(detail::k_align_bytes);
    }
};

FoldLayout fold_layout(const Stack& stack, Apply apply, std::string_view key,
                        std::size_t supplied_scratch = 0);

}  // namespace seppia::lora
