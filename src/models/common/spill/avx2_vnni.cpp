#include "models/common/spill/quant_avx2_int.h"

#if defined(__x86_64__) || defined(_M_X64)

namespace seppia::models::detail::quant {

void matvec_vnni(const QuantMatvecArgs& args) noexcept {
    (void)avx2_int::dispatch_int_matvec<avx2_int::IntDotIsa::avx_vnni>(args);
}

}  // namespace seppia::models::detail::quant

#endif
