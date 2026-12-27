#include "nn/low_rank.h"

#include "kernels/dense/dense.h"
#include "nn/linear.h"

namespace seppia::nn {

void add_low_rank(Ctx& c, std::span<const LowRank> adapters, std::span<const LowRankRows> parts,
                  Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y, const float* unit_scales,
                  const gpu::Facts& facts, const gpu::Paths& paths) {
    for (const LowRankRows& part : parts) {
        const LowRank& w = adapters[part.index];
        if (w.down.data == nullptr) continue;
        auto scope = c.scope();
        const Linear down{.w = w.down, .facts = &facts, .paths = &paths, .blas_workspace_bytes = 0};
        auto z = down(c, x.slice(part.row_begin, part.rows));
        if (part.row_scales != nullptr && !c.is_measuring()) {
            kernels::dense::scale_bf16_rows_cols(z.data, z.cols, part.row_scales, unit_scales, z.rows,
                                                 z.cols, c.stream);
        }
        const Linear up{.w = w.up, .facts = &facts, .paths = &paths, .chunk_rows = 0,
                        .blas_workspace_bytes = 0};
        up.add_to(c, z, y.slice(part.row_begin, part.rows));
    }
}

}  // namespace seppia::nn
