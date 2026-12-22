#pragma once

#include "core/check.h"
#include "kernels/moe/moe.h"
#include "lora/lora.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::model {

template <class AllocFn, class RecordFn>
void load_expert_lora_proj(const lora::Stack& stack, std::string_view key, int expected_rows,
                           kernels::moe::LoraProj* dst, int& dst_n, AllocFn&& alloc_dev,
                           Stream stream, cuda::Uploader* uploader, RecordFn&& on_applied,
                           std::string_view tag) {
    if (key.empty() || !lora::has_entries(stack, lora::Apply::fold, key)) return;
    const std::size_t bytes = lora::moe_factor_bytes(stack, lora::Apply::fold, key);
    if (bytes == 0) return;
    void* mem = alloc_dev(bytes);
    const std::vector<lora::MoeFactors> items =
        lora::read_moe_factors(stack, lora::Apply::fold, key, mem, stream, uploader);
    SEPPIA_CHECK(dst != nullptr && dst_n >= 0 &&
                     static_cast<std::size_t>(dst_n) + items.size() <=
                         static_cast<std::size_t>(kernels::moe::ExpertLora::k_max_adapters),
                 std::string(tag) + ": too many stacked MoE LoRA adapters on " + std::string(key));
    for (const lora::MoeFactors& mf : items) {
        SEPPIA_CHECK(mf.row_offset == 0 && mf.out_rows == expected_rows,
                     std::string(tag) + ": sliced MoE LoRA rows unsupported on " +
                         std::string(key));
        dst[dst_n++] = kernels::moe::LoraProj{mf.a, mf.b, mf.a_experts, mf.b_experts,
                                              mf.rank, mf.scale};
    }
    on_applied(key, bytes);
}

}  // namespace seppia::model
