#pragma once

#include "kernels/attn/gqa_qsa.h"

namespace seppia::models::qwen4 {

constexpr bool should_stage_qsa_blocks(const kernels::attn::QsaIndexSelect& select,
                                       const kernels::attn::QsaIndexAppend* pending) noexcept {
    return pending != nullptr && !select.tree_mode;
}

inline void select_qsa_for_verify(const kernels::attn::QsaIndexSelect& select,
                                  const kernels::attn::QsaIndexAppend* pending, Stream stream) {
    // No race with acceptance: the same stream orders selection before committing the tail
    // Invariant: append rewrites rejected blocks before committed visibility
    if (should_stage_qsa_blocks(select, pending)) {
        kernels::attn::qsa_stage_index_blocks(*pending, stream);
    }
    kernels::attn::qsa_index_select(select, stream);
}

}  // namespace seppia::models::qwen4
