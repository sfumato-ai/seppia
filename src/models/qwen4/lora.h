#pragma once

#include "core/check.h"
#include "models/common/model.h"
#include "nn/batch.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::qwen4 {

template <std::size_t MaxRows>
bool bind_step_loras(std::span<const int32_t> slot_loras, const nn::BatchRequest* batch,
                     int solo_slot, float (&row_scales)[k_max_dynamic_loras][MaxRows]) {
    constexpr int k_rows = static_cast<int>(MaxRows);
    for (auto& scales : row_scales) std::ranges::fill(scales, 0.0f);
    bool has_loras = false;
    const auto bind = [&](int slot_id, int row_begin, int rows) {
        SEPPIA_CHECK(slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_loras.size() &&
                         row_begin >= 0 && rows <= k_rows - row_begin,
                     "step rows exceed the LoRA table");
        const int32_t lora = slot_loras[static_cast<std::size_t>(slot_id)];
        if (lora == k_no_lora) return;
        std::fill_n(row_scales[lora] + row_begin, rows, 1.0f);
        has_loras = true;
    };
    if (batch == nullptr) {
        bind(solo_slot, 0, k_rows);
        return has_loras;
    }
    for (const nn::SlotInput& slot :
         batch->slots.first(static_cast<std::size_t>(batch->active_slots))) {
        if (slot.slot_id >= 0) {
            bind(slot.slot_id, slot.offset_rows, 1 + std::max(0, slot.draft_tokens));
        }
    }
    return has_loras;
}

}  // namespace seppia::models::qwen4
