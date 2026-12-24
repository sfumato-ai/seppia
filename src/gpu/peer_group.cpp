#include "gpu/peer_group.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace seppia::gpu {
namespace {

namespace comm = kernels::comm;

constexpr std::size_t k_counter_words = 2;

void require_valid(std::span<const int> devices) {
    SEPPIA_CHECK(!devices.empty() && devices.size() <= static_cast<std::size_t>(comm::k_max_ranks),
                 "PeerGroup: need 1.." + std::to_string(comm::k_max_ranks) + " devices");
    SEPPIA_CHECK(*std::min_element(devices.begin(), devices.end()) >= 0,
                 "PeerGroup: devices must be non-negative");
}

bool enable_peer(int from, int to) {
    int ok = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, from, to));
    if (ok == 0) {
        throw std::runtime_error("PeerGroup: device " + std::to_string(from) +
                                 " cannot access device " + std::to_string(to) + " (no P2P)");
    }
    cuda::DeviceGuard guard(from);
    const cudaError_t err = cudaDeviceEnablePeerAccess(to, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return false;
    }
    CUDA_CHECK(err);
    return true;
}

}  // namespace

std::vector<PeerLink> probe_peer_links(std::span<const int> devices) {
    std::vector<PeerLink> links;
    for (int from : devices) {
        for (int to : devices) {
            if (from == to) continue;
            PeerLink l{.from = from, .to = to};
            int v = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&v, from, to));
            l.access = v != 0;
            if (l.access) {
                CUDA_CHECK(cudaDeviceGetP2PAttribute(&v, cudaDevP2PAttrNativeAtomicSupported,
                                                     from, to));
                l.native_atomics = v != 0;
                CUDA_CHECK(cudaDeviceGetP2PAttribute(&l.perf_rank, cudaDevP2PAttrPerformanceRank,
                                                     from, to));
            }
            links.push_back(l);
        }
    }
    return links;
}

std::string describe_peer_links(std::span<const int> devices) {
    std::string out;
    for (const PeerLink& l : probe_peer_links(devices)) {
        if (!out.empty()) out += ", ";
        out += std::to_string(l.from) + "->" + std::to_string(l.to) + ":";
        out += l.access ? "p2p" : "none";
        if (l.access) {
            out += " rank=" + std::to_string(l.perf_rank);
            out += l.native_atomics ? " atomics" : "";
        }
    }
    return out;
}

PeerGroup PeerGroup::create(std::span<const int> devices, std::int64_t max_elems) {
    require_valid(devices);
    SEPPIA_CHECK(max_elems > 0, "PeerGroup: max_elems must be positive");
    PeerGroup g;
    g.devices_.assign(devices.begin(), devices.end());
    for (int from : devices) {
        for (int to : devices) {
            if (from != to && enable_peer(from, to)) g.enabled_.emplace_back(from, to);
        }
    }
    const int ranks = g.ranks();
    const std::int64_t slot_words = comm::words_for(max_elems);
    const std::size_t recv_bytes = static_cast<std::size_t>(slot_words) * comm::k_slots *
                                   static_cast<std::size_t>(ranks) * sizeof(uint2);
    for (int dev : devices) {
        cuda::DeviceGuard guard(dev);
        g.recv_.emplace_back(recv_bytes);
        g.counters_.emplace_back(k_counter_words * sizeof(unsigned));
        CUDA_CHECK(cudaMemset(g.recv_.back().data(), 0, recv_bytes));
        CUDA_CHECK(cudaMemset(g.counters_.back().data(), 0, k_counter_words * sizeof(unsigned)));
        cuda::sync_setup(nullptr);
    }
    for (int r = 0; r < ranks; ++r) {
        comm::RankView v{};
        const auto ri = static_cast<std::size_t>(r);
        v.recv = static_cast<uint2*>(g.recv_[ri].data());
        for (int p = 0; p < ranks; ++p) {
            v.peer_recv[p] = static_cast<uint2*>(g.recv_[static_cast<std::size_t>(p)].data());
        }
        auto* counters = static_cast<unsigned*>(g.counters_[ri].data());
        v.seq = counters;
        v.arrive = counters + 1;
        v.slot_words = slot_words;
        v.rank = r;
        v.ranks = ranks;
        g.views_.push_back(v);
    }
    return g;
}

void PeerGroup::clear_state() {
    for (std::size_t r = 0; r < devices_.size(); ++r) {
        cuda::DeviceGuard guard(devices_[r]);
        CUDA_CHECK(cudaMemset(recv_[r].data(), 0, recv_[r].bytes()));
        CUDA_CHECK(cudaMemset(counters_[r].data(), 0, counters_[r].bytes()));
        cuda::sync_setup(nullptr);
    }
}

PeerGroup::~PeerGroup() noexcept { reset(); }

PeerGroup::PeerGroup(PeerGroup&& other) noexcept
    : devices_(std::move(other.devices_)),
      recv_(std::move(other.recv_)),
      counters_(std::move(other.counters_)),
      views_(std::move(other.views_)),
      enabled_(std::move(other.enabled_)) {
    other.devices_.clear();
    other.views_.clear();
    other.enabled_.clear();
}

PeerGroup& PeerGroup::operator=(PeerGroup&& other) noexcept {
    if (this != &other) {
        reset();
        devices_ = std::move(other.devices_);
        recv_ = std::move(other.recv_);
        counters_ = std::move(other.counters_);
        views_ = std::move(other.views_);
        enabled_ = std::move(other.enabled_);
        other.devices_.clear();
        other.views_.clear();
        other.enabled_.clear();
    }
    return *this;
}

void PeerGroup::reset() noexcept {
    for (std::size_t r = 0; r < recv_.size() && r < devices_.size(); ++r) {
        cuda::NothrowDeviceGuard guard(devices_[r]);
        recv_[r].reset();
        if (r < counters_.size()) counters_[r].reset();
    }
    recv_.clear();
    counters_.clear();
    views_.clear();
    for (const auto& [from, to] : enabled_) {
        cuda::NothrowDeviceGuard guard(from);
        if (cudaDeviceDisablePeerAccess(to) != cudaSuccess) (void)cudaGetLastError();
    }
    enabled_.clear();
    devices_.clear();
}

}  // namespace seppia::gpu
