#include "seppia/admission.h"

#include "core/checked.h"

namespace seppia::admission {
inline namespace v084 {

Shortfall Account::check(std::size_t physical_bytes, std::size_t ownership_bytes) const {
    const auto available = checked::add(free_bytes, returned_bytes);
    const auto required = checked::add(checked::add(floor_bytes, charged_bytes),
                                       checked::add(pending_bytes, physical_bytes));
    const auto owned = checked::add(checked::add(owned_bytes, pending_owned_bytes), ownership_bytes);
    return {
        required > available ? required - available : 0,
        cap_bytes && owned > *cap_bytes ? owned - *cap_bytes : 0,
    };
}

}  // namespace v084
}  // namespace seppia::admission
