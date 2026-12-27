#pragma once

#include "core/check.h"
#include "models/common/batch.h"
#include "models/common/model.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::qwen4 {

inline constexpr int32_t k_mixed_loras = k_max_dynamic_loras;

template <std::size_t MaxRows>
int32_t bind_step_loras(std::span<const int32_t> slot_loras, const BatchRequest* batch,
                        int solo_slot, float (&row_scales)[k_max_dynamic_loras][MaxRows]) {
    constexpr int k_rows = static_cast<int>(MaxRows);
    int32_t step_lora = k_no_lora;
    const auto bind = [&](int slot_id, int row_begin, int rows) {
        SEPPIA_CHECK(slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_loras.size() &&
                         row_begin >= 0 && rows <= k_rows - row_begin,
                     "step rows exceed the LoRA table");
        const int32_t lora = slot_loras[static_cast<std::size_t>(slot_id)];
        if (lora == k_no_lora) return;
        std::fill_n(row_scales[lora] + row_begin, rows, 1.0f);
        step_lora = step_lora == k_no_lora || step_lora == lora ? lora : k_mixed_loras;
    };
    if (batch == nullptr) {
        bind(solo_slot, 0, k_rows);
        return step_lora;
    }
    for (const SlotInput& slot : batch->slots.first(static_cast<std::size_t>(batch->active_slots))) {
        if (slot.slot_id >= 0) {
            bind(slot.slot_id, slot.offset_rows, 1 + std::max(0, slot.draft_tokens));
        }
    }
    return step_lora;
}

}  // namespace seppia::models::qwen4
