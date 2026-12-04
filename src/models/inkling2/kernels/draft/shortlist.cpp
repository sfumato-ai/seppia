#include "models/inkling2/kernels/draft/shortlist.h"

namespace seppia::kernels::draft {
namespace {

constexpr uint32_t k_shortlist_ranks[] = {
#include "models/inkling2/kernels/draft/draft_shortlist.inc"
};

static_assert(sizeof(k_shortlist_ranks) / sizeof(k_shortlist_ranks[0]) == k_shortlist_capacity);

}  // namespace

std::span<const uint32_t> shortlist_ranks() noexcept {
    return k_shortlist_ranks;
}

}  // namespace seppia::kernels::draft
