#include "kernels/attn/decode_seal.cuh"

namespace seppia::kernels::attn::detail {

void decode_seal_23(const SealDecodeParams& p, kv::Format fmt, int m, bool use_tree, bool use_l2,
                    const gpu::Facts& facts, bool use_pdl, Stream stream) {
    if (fmt == kv::Format::seal3) {
        dispatch_seal_decode_m<3, 3>(p, m, use_tree, use_l2, facts, use_pdl, stream);
    } else {
        dispatch_seal_decode_m<2, 2>(p, m, use_tree, use_l2, facts, use_pdl, stream);
    }
}

}  // namespace seppia::kernels::attn::detail
