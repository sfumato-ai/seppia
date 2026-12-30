#pragma once

namespace seppia::cuda {

// Opening a context makes the WDDM driver raise an idle core clock at once and keep it for several
// seconds. The call stalls this process's GPU work, so callers must have none in flight.
bool pulse_clock(int device) noexcept;

}  // namespace seppia::cuda
