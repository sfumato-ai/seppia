#pragma once

#include "core/memory.h"
#include "kernels/comm/all_reduce.h"

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace seppia::gpu {

struct PeerLink {
    int from = 0;
    int to = 0;
    bool access = false;
    bool native_atomics = false;
    int perf_rank = 0;
};

std::vector<PeerLink> probe_peer_links(std::span<const int> devices);
std::string describe_peer_links(std::span<const int> devices);

class PeerGroup {
  public:
    PeerGroup() noexcept = default;
    static PeerGroup create(std::span<const int> devices, std::int64_t max_elems);
    ~PeerGroup() noexcept;

    PeerGroup(const PeerGroup&) = delete;
    PeerGroup& operator=(const PeerGroup&) = delete;
    PeerGroup(PeerGroup&& other) noexcept;
    PeerGroup& operator=(PeerGroup&& other) noexcept;

    int ranks() const noexcept { return static_cast<int>(devices_.size()); }
    int device(int rank) const { return devices_.at(static_cast<std::size_t>(rank)); }
    const kernels::comm::RankView& view(int rank) const {
        return views_.at(static_cast<std::size_t>(rank));
    }
    // race: only while no collective is in flight on any rank; zeroes slots and seq counters so
    // ranks restart in agreement after an aborted call.
    void clear_state();

  private:
    void reset() noexcept;

    std::vector<int> devices_;
    std::vector<cuda::DeviceBuffer> recv_;
    std::vector<cuda::DeviceBuffer> counters_;
    std::vector<kernels::comm::RankView> views_;
    std::vector<std::pair<int, int>> enabled_;
};

}  // namespace seppia::gpu
