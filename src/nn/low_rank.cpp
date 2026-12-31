#include "nn/low_rank.h"

#include "core/check.h"
#include "kernels/dense/dense.h"
#include "nn/linear.h"

namespace seppia::nn {

void add_low_rank(Ctx& c, std::span<const LowRank> adapters, std::span<const LowRankRows> parts,
                  Tensor<const Bf16> x, Tensor<Bf16> y, const gpu::Facts& facts,
                  const gpu::Paths& paths) {
    for (const LowRankRows& part : parts) {
        const LowRank& w = adapters[part.index];
        if (w.down.data == nullptr) continue;
        SEPPIA_CHECK(x.cols == w.down.cols && y.cols == w.up.rows, "nn::add_low_rank: shape mismatch");
        auto scope = c.scope();
        const bool is_step = kernels::dense::supports_low_rank_up(w.up, part.rows);
        const Linear down{.w = w.down, .facts = &facts, .paths = &paths,
                          .chunk_rows = is_step ? kernels::dense::k_max_decode_m : 0,
                          .blas_workspace_bytes = 0};
        const auto z = down(c, x.slice(part.row_begin, part.rows));
        const auto out = y.slice(part.row_begin, part.rows);
        if (is_step) {
            if (!c.is_measuring()) {
                kernels::dense::add_low_rank_up(z.data, part.rows, w.up, part.row_scales, out.data,
                                                c.stream);
            }
            continue;
        }
        SEPPIA_CHECK(part.row_scales == nullptr, "nn::add_low_rank: too many rows for per-row scales");
        const Linear up{.w = w.up, .facts = &facts, .paths = &paths, .chunk_rows = 0,
                        .blas_workspace_bytes = 0};
        up.add_to(c, z, out);
    }
}

}  // namespace seppia::nn
