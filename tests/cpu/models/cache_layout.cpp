#include "kernels/moe/cache_host.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace seppia;
namespace cache = seppia::kernels::moe::cache;

int main() {
    return test::run("cache_layout", [] {
        for (int experts : {2, 8, 63, 64, 65, 256, 511, 1024}) {
            for (int fetch : {0, 1, experts / 2}) {
                const int floor = fetch ? 0 : 1;
                const int max = experts - fetch - (fetch ? 1 : 0);
                for (int slots = floor; slots <= max; ++slots) {
                    const auto rounded = [](int n) {
                        return static_cast<std::size_t>((n + 63) / 64) * 256;
                    };
                    const std::size_t expected = rounded(experts) + 2 * rounded(std::max(1, slots)) +
                                                 2 * rounded(slots + fetch) + 512;
                    SEPPIA_TEST_EQ(cache::bytes(experts, slots, fetch), expected);
                    std::vector<std::byte> backing(expected);
                    for (int live : {floor, slots}) {
                        auto t = cache::bind(backing.data(), experts, slots, fetch, live);
                        const auto offset = [&](const void* addr) {
                            return static_cast<std::size_t>(static_cast<const std::byte*>(addr) -
                                                            backing.data());
                        };
                        SEPPIA_TEST_EQ(t.live_slots, live);
                        SEPPIA_TEST_EQ(t.min_occupied_slots, live);
                        SEPPIA_TEST_EQ(t.slots, slots);
                        SEPPIA_TEST_EQ(offset(t.expert_slot), 0u);
                        SEPPIA_TEST_EQ(offset(t.slot_expert), rounded(experts));
                        SEPPIA_TEST_EQ(offset(t.slot_stamp),
                                       rounded(experts) + rounded(std::max(1, slots)));
                        SEPPIA_TEST_EQ(offset(t.job_slot), expected - 512 - 2 * rounded(slots + fetch));
                        SEPPIA_TEST_EQ(offset(t.job_expert), expected - 512 - rounded(slots + fetch));
                        SEPPIA_TEST_EQ(offset(t.ctl), expected - 512);
                        SEPPIA_TEST_EQ(offset(t.stats), expected - 256);
                    }
                    auto b = Bump::over(backing.data(), expected - 256);
                    SEPPIA_TEST_THROWS(cache::pack(b, experts, slots, fetch), std::runtime_error);
                    SEPPIA_TEST_THROWS(cache::bind(backing.data(), experts, slots, fetch, slots + 1),
                                       std::invalid_argument);
                }
            }
        }
        SEPPIA_TEST_THROWS(cache::bytes(64, 0), std::invalid_argument);
        SEPPIA_TEST_THROWS(cache::bytes(64, 32, 32), std::invalid_argument);
        SEPPIA_TEST_THROWS(cache::bytes(64, 1, std::numeric_limits<int>::max()), std::invalid_argument);
        SEPPIA_TEST_THROWS(cache::bytes(1025, 1), std::invalid_argument);
    });
}
