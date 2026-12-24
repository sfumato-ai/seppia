#include "l0_common.h"

#include "gpu/peer_group.h"
#include "kernels/comm/all_reduce.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace comm = seppia::kernels::comm;

constexpr std::int64_t k_hidden = 2048;
constexpr std::int64_t k_max_elems = k_hidden * 16;

std::vector<int> pick_peer_pair() {
    if (const char* env = std::getenv("SEPPIA_TEST_PEER_DEVICES")) {
        int a = -1;
        int b = -1;
        if (std::sscanf(env, "%d,%d", &a, &b) == 2) return {a, b};
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return {};
    for (int a = 0; a < count; ++a) {
        for (int b = a + 1; b < count; ++b) {
            int ab = 0;
            int ba = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&ab, a, b));
            CUDA_CHECK(cudaDeviceCanAccessPeer(&ba, b, a));
            if (ab != 0 && ba != 0) return {a, b};
        }
    }
    return {};
}

struct Rank {
    int dev = 0;
    cuda::OwnedStream stream;
};

std::vector<Rank> make_ranks(const gpu::PeerGroup& g) {
    std::vector<Rank> ranks(static_cast<std::size_t>(g.ranks()));
    for (int r = 0; r < g.ranks(); ++r) {
        auto& rk = ranks[static_cast<std::size_t>(r)];
        rk.dev = g.device(r);
        cuda::DeviceGuard guard(rk.dev);
        rk.stream = cuda::OwnedStream::create();
    }
    return ranks;
}

void sync_all(const std::vector<Rank>& ranks) {
    for (const Rank& rk : ranks) {
        cuda::DeviceGuard guard(rk.dev);
        cuda::sync_download(rk.stream.get());
    }
}

// Per-rank inputs and outputs of one all-reduce region, plus the exact fixed-order reference.
struct Case {
    std::int64_t elems = 0;
    bool f32_in = false;
    std::vector<float> ref;
    std::vector<DeviceArray<float>> in_f32;
    std::vector<DeviceArray<uint16_t>> in_bf16;
    std::vector<DeviceArray<float>> out_f32;
    std::vector<DeviceArray<uint16_t>> out_bf16;

    comm::AllReduceArgs args(int r) {
        const auto ri = static_cast<std::size_t>(r);
        comm::AllReduceArgs a{};
        if (f32_in) {
            a.in_f32 = in_f32[ri].get();
        } else {
            a.in_bf16 = reinterpret_cast<const __nv_bfloat16*>(in_bf16[ri].get());
        }
        a.out_f32 = out_f32[ri].get();
        a.out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_bf16[ri].get());
        a.elems = elems;
        return a;
    }
};

Case make_case(const std::vector<Rank>& ranks, std::int64_t elems, bool f32_in,
               std::uint64_t seed) {
    Case c;
    c.elems = elems;
    c.f32_in = f32_in;
    c.ref.assign(static_cast<std::size_t>(elems), 0.0f);
    LockGen gen(seed);
    for (const Rank& rk : ranks) {
        const std::vector<float> x = gen.vec(static_cast<std::size_t>(elems), 8.0f);
        for (std::size_t i = 0; i < x.size(); ++i) {
            c.ref[i] += f32_in ? x[i] : round_bf16_f32(x[i]);
        }
        cuda::DeviceGuard guard(rk.dev);
        if (f32_in) {
            c.in_f32.emplace_back(x);
        } else {
            c.in_bf16.emplace_back(to_bf16(x));
        }
        c.out_f32.emplace_back(static_cast<std::size_t>(elems));
        c.out_bf16.emplace_back(static_cast<std::size_t>(elems));
        c.out_f32.back().poison_nan(rk.stream.get());
        c.out_bf16.back().poison_nan(rk.stream.get());
    }
    sync_all(ranks);
    return c;
}

void check_case(const std::vector<Rank>& ranks, Case& c, const char* what) {
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        cuda::DeviceGuard guard(ranks[r].dev);
        const std::vector<float> got_f = c.out_f32[r].download();
        const std::vector<uint16_t> got_b = c.out_bf16[r].download();
        std::size_t bad = 0;
        for (std::size_t i = 0; i < c.ref.size(); ++i) {
            if (std::memcmp(&got_f[i], &c.ref[i], sizeof(float)) != 0) ++bad;
            if (got_b[i] != f32_to_bf16(c.ref[i])) ++bad;
        }
        if (bad != 0) {
            std::printf("FAIL %s rank=%zu elems=%lld f32_in=%d mismatches=%zu\n", what, r,
                        static_cast<long long>(c.elems), c.f32_in ? 1 : 0, bad);
        }
        SEPPIA_TEST_EQ(bad, std::size_t{0});
    }
}

void run_on_all(const gpu::PeerGroup& g, const std::vector<Rank>& ranks, Case& c) {
    for (int r = 0; r < g.ranks(); ++r) {
        cuda::DeviceGuard guard(ranks[static_cast<std::size_t>(r)].dev);
        comm::all_reduce(g.view(r), c.args(r), ranks[static_cast<std::size_t>(r)].stream.get());
    }
}

void test_exact_sizes(const gpu::PeerGroup& g, const std::vector<Rank>& ranks) {
    const std::int64_t cap = comm::max_elems_per_collective(g.view(0));
    const std::int64_t cap_f32 = comm::max_elems_per_collective(g.view(0), true);
    std::uint64_t seed = 11;
    for (const bool f32_in : {false, true}) {
        const std::int64_t big = f32_in ? cap_f32 : cap;
        const std::int64_t sizes[] = {1, 2, 3, 4, 7, k_hidden, k_hidden * 4, k_max_elems,
                                      big, big + 1, 2 * big + 5};
        for (const std::int64_t n : sizes) {
            Case c = make_case(ranks, n, f32_in, ++seed);
            run_on_all(g, ranks, c);
            sync_all(ranks);
            check_case(ranks, c, "exact_sizes");
        }
    }
    std::printf("PASS exact_sizes ranks=%d cap=%lld\n", g.ranks(), static_cast<long long>(cap));
}

void test_back_to_back_mixed(const gpu::PeerGroup& g, const std::vector<Rank>& ranks) {
    const std::int64_t sizes[] = {1, k_hidden, 3 * k_hidden, 7, k_max_elems, 5};
    std::vector<Case> cases;
    for (int i = 0; i < 48; ++i) {
        const auto seed = 1000 + static_cast<std::uint64_t>(i);
        cases.push_back(make_case(ranks, sizes[i % 6], (i % 3) == 0, seed));
    }
    for (Case& c : cases) run_on_all(g, ranks, c);
    sync_all(ranks);
    for (Case& c : cases) check_case(ranks, c, "back_to_back_mixed");
    std::printf("PASS back_to_back_mixed collectives=%zu\n", cases.size());
}

void test_graph_replay(const gpu::PeerGroup& g, const std::vector<Rank>& ranks) {
    std::vector<Case> cases;
    cases.push_back(make_case(ranks, k_hidden, false, 7001));
    cases.push_back(make_case(ranks, k_hidden * 4, true, 7002));
    cases.push_back(make_case(ranks, 1, false, 7003));
    std::vector<cuda::Graph> graphs(ranks.size());
    for (int r = 0; r < g.ranks(); ++r) {
        const auto ri = static_cast<std::size_t>(r);
        cuda::DeviceGuard guard(ranks[ri].dev);
        graphs[ri].capture(ranks[ri].stream.get(), [&] {
            for (Case& c : cases) comm::all_reduce(g.view(r), c.args(r), ranks[ri].stream.get());
        });
        graphs[ri].instantiate(ranks[ri].stream.get());
    }
    for (int rep = 0; rep < 64; ++rep) {
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            cuda::DeviceGuard guard(ranks[r].dev);
            graphs[r].launch(ranks[r].stream.get());
        }
    }
    sync_all(ranks);
    for (Case& c : cases) check_case(ranks, c, "graph_replay");
    std::printf("PASS graph_replay replays=64 collectives_per_replay=%zu\n", cases.size());
}

void bench_rows(const gpu::PeerGroup& g, const std::vector<Rank>& ranks, int rows) {
    constexpr int k_iters = 200;
    Case c = make_case(ranks, rows * k_hidden, false, 9000 + static_cast<std::uint64_t>(rows));
    std::vector<cuda::Graph> graphs(ranks.size());
    std::vector<cuda::Event> ev0;
    std::vector<cuda::Event> ev1;
    for (int r = 0; r < g.ranks(); ++r) {
        const auto ri = static_cast<std::size_t>(r);
        cuda::DeviceGuard guard(ranks[ri].dev);
        graphs[ri].capture(ranks[ri].stream.get(), [&] {
            for (int i = 0; i < k_iters; ++i) {
                comm::all_reduce(g.view(r), c.args(r), ranks[ri].stream.get());
            }
        });
        graphs[ri].instantiate(ranks[ri].stream.get());
        ev0.push_back(cuda::Event::create(cudaEventDefault));
        ev1.push_back(cuda::Event::create(cudaEventDefault));
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            cuda::DeviceGuard guard(ranks[r].dev);
            if (pass == 1) ev0[r].record(ranks[r].stream.get());
            graphs[r].launch(ranks[r].stream.get());
            if (pass == 1) ev1[r].record(ranks[r].stream.get());
        }
        sync_all(ranks);
    }
    float worst_ms = 0.0f;
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0[r].get(), ev1[r].get()));
        worst_ms = std::max(worst_ms, ms);
    }
    check_case(ranks, c, "bench");
    std::printf("BENCH comm_all_reduce ranks=%d rows=%d elems=%lld us_per_collective=%.2f\n",
                g.ranks(), rows, static_cast<long long>(c.elems),
                static_cast<double>(worst_ms) * 1000.0 / k_iters);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const std::vector<int> devices = pick_peer_pair();
    if (devices.size() < 2) {
        std::printf("SKIP: need two GPUs with mutual peer access\n");
        return seppia::test::k_skip_code;
    }
    return seppia::test::run("kernels_comm_all_reduce", [&] {
        std::printf("devices %d,%d links: %s\n", devices[0], devices[1],
                    gpu::describe_peer_links(devices).c_str());
        {
            const std::span<const int> first(devices.data(), 1);
            gpu::PeerGroup solo = gpu::PeerGroup::create(first, k_max_elems);
            const std::vector<Rank> ranks = make_ranks(solo);
            test_exact_sizes(solo, ranks);
            bench_rows(solo, ranks, 1);
        }
        gpu::PeerGroup g = gpu::PeerGroup::create(devices, k_max_elems);
        const std::vector<Rank> ranks = make_ranks(g);
        test_exact_sizes(g, ranks);
        test_back_to_back_mixed(g, ranks);
        test_graph_replay(g, ranks);
        for (const int rows : {1, 4, 16}) bench_rows(g, ranks, rows);
    });
}
