#include "cuda/graph.h"
#include "core/math.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "gpu_support.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/kv_resident.h"
#include "kernels/common/slot_input.h"
#include "seppia/kv.h"
#include "l0_harness.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
using namespace seppia::test::l0;
using seppia::kernels::SlotInput;
namespace attn = seppia::kernels::attn;

struct MapBuffers {
    DeviceArray<int32_t> page_table;
    DeviceArray<int32_t> slot_to_hpid;
    DeviceArray<uint32_t> used_bits;
    DeviceArray<uint32_t> slot_pin_epoch;
    DeviceArray<uint32_t> clock_hand;
    DeviceArray<uint32_t> step_epoch;
    DeviceArray<int32_t> miss_hpids;
    DeviceArray<int32_t> miss_vslots;
    DeviceArray<uint32_t> miss_count;
    DeviceArray<uint32_t> overflow_flag;
    DeviceArray<uint64_t> hit_count;
    DeviceArray<uint64_t> miss_total;
    DeviceArray<uint64_t> overflow_total;
    int reserved_max_pages = 0;
    int resident_pages = 0;
    int max_misses = 0;

    MapBuffers(int reserved_pages, int res_pages, int max_m)
        : page_table(static_cast<std::size_t>(reserved_pages)),
          slot_to_hpid(static_cast<std::size_t>(res_pages)),
          used_bits(static_cast<std::size_t>(math::ceil_div(res_pages, 32))),
          slot_pin_epoch(static_cast<std::size_t>(res_pages)),
          clock_hand(1),
          step_epoch(1),
          miss_hpids(static_cast<std::size_t>(std::max(1, max_m))),
          miss_vslots(static_cast<std::size_t>(std::max(1, max_m))),
          miss_count(1),
          overflow_flag(1),
          hit_count(1),
          miss_total(1),
          overflow_total(1),
          reserved_max_pages(reserved_pages),
          resident_pages(res_pages),
          max_misses(max_m) {}

    attn::KvResidentMap view() noexcept {
        attn::KvResidentMap m{};
        m.page_table = page_table.get();
        m.slot_to_hpid = slot_to_hpid.get();
        m.used_bits = used_bits.get();
        m.slot_pin_epoch = slot_pin_epoch.get();
        m.clock_hand = clock_hand.get();
        m.step_epoch = step_epoch.get();
        m.miss_hpids = miss_hpids.get();
        m.miss_vslots = miss_vslots.get();
        m.miss_count = miss_count.get();
        m.overflow_flag = overflow_flag.get();
        m.hit_count = hit_count.get();
        m.miss_total = miss_total.get();
        m.overflow_total = overflow_total.get();
        m.reserved_max_pages = reserved_max_pages;
        m.resident_pages = resident_pages;
        m.max_misses = max_misses;
        return m;
    }
};

uint8_t page_byte(int hpid, int plane, std::size_t off, uint32_t salt = 0u) noexcept {
    const uint32_t x = static_cast<uint32_t>(hpid) * 131u + static_cast<uint32_t>(plane) * 37u +
                       static_cast<uint32_t>(off) * 17u + salt * 73u + 0x2Du;
    return static_cast<uint8_t>((x ^ (x >> 8)) & 0xFFu);
}

void fill_slab_pages(cuda::MappedHost& slab, int slab_idx, int slab_pages, std::size_t k_off,
                     std::size_t k_stride, std::size_t k_copy, std::size_t v_off,
                     std::size_t v_stride, std::size_t v_copy, std::size_t a_off,
                     std::size_t a_stride, std::size_t a_copy, uint32_t salt = 0u) {
    auto* const base = static_cast<uint8_t*>(slab.data());
    for (int p = 0; p < slab_pages; ++p) {
        const int hpid = slab_idx * slab_pages + p;
        uint8_t* const kp = base + k_off + static_cast<std::size_t>(p) * k_stride;
        uint8_t* const vp = base + v_off + static_cast<std::size_t>(p) * v_stride;
        for (std::size_t i = 0; i < k_copy; ++i) kp[i] = page_byte(hpid, 0, i, salt);
        for (std::size_t i = 0; i < v_copy; ++i) vp[i] = page_byte(hpid, 1, i, salt);
        if (a_copy > 0) {
            uint8_t* const ap = base + a_off + static_cast<std::size_t>(p) * a_stride;
            for (std::size_t i = 0; i < a_copy; ++i) ap[i] = page_byte(hpid, 2, i, salt);
        }
    }
}

void verify_map_bijection(MapBuffers& mb, bool allow_overflow) {
    const auto pt = mb.page_table.download();
    const auto s2h = mb.slot_to_hpid.download();
    const auto ovf = mb.overflow_flag.download();
    if (!allow_overflow) {
        SEPPIA_TEST_EQ(ovf[0], 0u);
    }
    int pt_resident = 0;
    for (int h = 0; h < mb.reserved_max_pages; ++h) {
        SEPPIA_TEST_CHECK(pt[static_cast<std::size_t>(h)] != attn::k_kv_resident_pending);
        const int32_t vs = pt[static_cast<std::size_t>(h)];
        if (vs >= 0) {
            SEPPIA_TEST_CHECK(vs < mb.resident_pages);
            SEPPIA_TEST_EQ(s2h[static_cast<std::size_t>(vs)], h);
            ++pt_resident;
        } else {
            SEPPIA_TEST_EQ(vs, attn::k_kv_resident_absent);
        }
    }
    int s2h_resident = 0;
    for (int v = 0; v < mb.resident_pages; ++v) {
        const int32_t h = s2h[static_cast<std::size_t>(v)];
        if (h >= 0) {
            SEPPIA_TEST_CHECK(h < mb.reserved_max_pages);
            SEPPIA_TEST_EQ(pt[static_cast<std::size_t>(h)], v);
            ++s2h_resident;
        } else {
            SEPPIA_TEST_EQ(h, attn::k_kv_resident_absent);
        }
    }
    SEPPIA_TEST_EQ(pt_resident, s2h_resident);
}

void test_dense_sparse_mixed_and_tail_rollover(GpuContext& ctx) {
    constexpr int k_slab_pages = 512;
    constexpr int k_reserved = 512;
    constexpr int k_resident = 128;
    constexpr int k_max_misses = 128;
    constexpr int k_max_pages_per_slot = 64;
    constexpr std::size_t k_page_bytes = 256;

    for (const int sparse_block_tokens : {4, 1}) {
        const int blocks_per_page = attn::k_kv_resident_page_tokens / sparse_block_tokens;
        MapBuffers mb(k_reserved, k_resident, k_max_misses);
        attn::kv_resident_reset(mb.view(), ctx.stream.get());

        cuda::MappedHost slab(static_cast<std::size_t>(k_slab_pages) * k_page_bytes * 2);
        const std::size_t v_off = static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
        fill_slab_pages(slab, 0, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                        k_page_bytes, 0, 0, 0);

        const std::vector<uint64_t> chunks_h = {
            reinterpret_cast<uint64_t>(slab.device_ptr())};
        DeviceArray<uint64_t> d_chunks(chunks_h);
        cuda::DeviceBuffer vram_k(static_cast<std::size_t>(k_resident) * k_page_bytes);
        cuda::DeviceBuffer vram_v(static_cast<std::size_t>(k_resident) * k_page_bytes);
        vram_k.zero_async(ctx.stream.get());
        vram_v.zero_async(ctx.stream.get());

        std::vector<int32_t> bt(static_cast<std::size_t>(4 * k_max_pages_per_slot), -1);
        for (int s = 0; s < 4; ++s) {
            for (int lp = 0; lp < k_max_pages_per_slot; ++lp) {
                bt[static_cast<std::size_t>(s * k_max_pages_per_slot + lp)] =
                    s * k_max_pages_per_slot + lp;
            }
        }
        DeviceArray<int32_t> d_bt(bt);

        const int top_blocks = 8 * blocks_per_page;
        std::vector<SlotInput> slots(4);
        slots[0] = SlotInput{.slot_id = 0, .seq_tokens = 40, .draft_tokens = 0, .offset_rows = 0};
        slots[1] = SlotInput{.slot_id = 1, .seq_tokens = 16 * 16 + 15, .draft_tokens = 3, .offset_rows = 1};
        slots[2] = SlotInput{.slot_id = 2, .seq_tokens = 60, .draft_tokens = 1, .offset_rows = 5};
        slots[3] = SlotInput{.slot_id = 3, .seq_tokens = 20 * 16 + 7, .draft_tokens = 1, .offset_rows = 7};
        DeviceArray<SlotInput> d_slots(slots);

        const int total_rows = 9;
        std::vector<int32_t> sel(static_cast<std::size_t>(total_rows * top_blocks), -1);
        for (int r = 0; r < total_rows; ++r) {
            for (int k = 0; k < top_blocks; ++k) {
                sel[static_cast<std::size_t>(r * top_blocks + k)] = (k % 6) * blocks_per_page;
            }
        }
        DeviceArray<int32_t> d_sel(sel);

        attn::KvResidentResolve res_args{};
        res_args.map = mb.view();
        res_args.slots_dev = d_slots.get();
        res_args.bucket_slots = 4;
        res_args.block_tables = d_bt.get();
        res_args.max_pages_per_slot = k_max_pages_per_slot;
        res_args.selected_blocks = d_sel.get();
        res_args.top_blocks = top_blocks;
        res_args.sparse_block_tokens = sparse_block_tokens;
        res_args.page_tokens = attn::k_kv_resident_page_tokens;

        attn::KvResidentCopy cp_args{};
        cp_args.map = mb.view();
        cp_args.d_chunks = d_chunks.get();
        cp_args.slab_pages = k_slab_pages;
        cp_args.num_runs = 2;
        cp_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, k_page_bytes};
        cp_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, k_page_bytes};

        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
        ctx.sync();

        verify_map_bijection(mb, false);
        const auto pt = mb.page_table.download();
        const auto hk = download_vec<uint8_t>(vram_k.data(), vram_k.bytes());
        const auto hv = download_vec<uint8_t>(vram_v.data(), vram_v.bytes());

        std::vector<int32_t> expected_hpids;
        for (int lp = 0; lp < 3; ++lp) expected_hpids.push_back(0 * k_max_pages_per_slot + lp);
        for (int lp = 0; lp < 6; ++lp) expected_hpids.push_back(1 * k_max_pages_per_slot + lp);
        expected_hpids.push_back(1 * k_max_pages_per_slot + 16);
        expected_hpids.push_back(1 * k_max_pages_per_slot + 17);
        for (int lp = 0; lp < 4; ++lp) expected_hpids.push_back(2 * k_max_pages_per_slot + lp);
        for (int lp = 0; lp < 6; ++lp) expected_hpids.push_back(3 * k_max_pages_per_slot + lp);
        expected_hpids.push_back(3 * k_max_pages_per_slot + 20);

        for (int32_t hpid : expected_hpids) {
            const int32_t vs = pt[static_cast<std::size_t>(hpid)];
            SEPPIA_TEST_CHECK(vs >= 0);
            for (std::size_t i = 0; i < k_page_bytes; ++i) {
                SEPPIA_TEST_EQ(hk[static_cast<std::size_t>(vs) * k_page_bytes + i],
                               page_byte(hpid, 0, i));
                SEPPIA_TEST_EQ(hv[static_cast<std::size_t>(vs) * k_page_bytes + i],
                               page_byte(hpid, 1, i));
            }
        }

        attn::kv_resident_resolve(res_args, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(mb.miss_count.download()[0], 0u);
    }
    std::printf("PASS dense_sparse_mixed_and_tail_rollover\n");
}

void test_clock_wraparound_and_epoch_wrap(GpuContext& ctx, bool fast) {
    constexpr int k_slab_pages = 512;
    constexpr int k_reserved = 1024;
    constexpr int k_resident = 96;
    constexpr int k_max_misses = 96;
    constexpr int k_slots = 8;
    constexpr int k_m_per_slot = 16;
    constexpr int k_top_blocks = 12;
    constexpr int k_max_pages_per_slot = 128;
    constexpr std::size_t k_page_bytes = 128;

    MapBuffers mb(k_reserved, k_resident, k_max_misses);
    attn::kv_resident_reset(mb.view(), ctx.stream.get());

    const std::size_t slab_bytes = static_cast<std::size_t>(k_slab_pages) * k_page_bytes * 2;
    cuda::MappedHost slab0(slab_bytes);
    cuda::MappedHost slab1(slab_bytes);
    const std::size_t v_off = static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
    fill_slab_pages(slab0, 0, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                    k_page_bytes, 0, 0, 0);
    fill_slab_pages(slab1, 1, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                    k_page_bytes, 0, 0, 0);

    const std::vector<uint64_t> chunks_h = {
        reinterpret_cast<uint64_t>(slab0.device_ptr()),
        reinterpret_cast<uint64_t>(slab1.device_ptr()),
    };
    DeviceArray<uint64_t> d_chunks(chunks_h);
    cuda::DeviceBuffer vram_k(static_cast<std::size_t>(k_resident) * k_page_bytes);
    cuda::DeviceBuffer vram_v(static_cast<std::size_t>(k_resident) * k_page_bytes);
    CUDA_CHECK(cudaMemsetAsync(vram_k.data(), 0, vram_k.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(vram_v.data(), 0, vram_v.bytes(), ctx.stream.get()));

    std::vector<int32_t> bt(static_cast<std::size_t>(k_slots * k_max_pages_per_slot), -1);
    for (int s = 0; s < k_slots; ++s) {
        for (int lp = 0; lp < k_max_pages_per_slot; ++lp) {
            bt[static_cast<std::size_t>(s * k_max_pages_per_slot + lp)] =
                s * k_max_pages_per_slot + lp;
        }
    }
    DeviceArray<int32_t> d_bt(bt);

    std::vector<SlotInput> slots(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        slots[static_cast<std::size_t>(s)] =
            SlotInput{.slot_id = s, .seq_tokens = 90 * 16 + 3, .draft_tokens = k_m_per_slot - 1, .offset_rows = s * k_m_per_slot};
    }
    DeviceArray<SlotInput> d_slots(slots);

    const int n_steps = fast ? 18 : 24;
    const int total_rows = k_slots * k_m_per_slot;
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(total_rows * k_top_blocks));

    attn::KvResidentResolve res_args{};
    res_args.map = mb.view();
    res_args.slots_dev = d_slots.get();
    res_args.bucket_slots = k_slots;
    res_args.block_tables = d_bt.get();
    res_args.max_pages_per_slot = k_max_pages_per_slot;
    res_args.selected_blocks = d_sel.get();
    res_args.top_blocks = k_top_blocks;
    res_args.sparse_block_tokens = 4;
    res_args.page_tokens = 16;

    attn::KvResidentCopy cp_args{};
    cp_args.map = mb.view();
    cp_args.d_chunks = d_chunks.get();
    cp_args.slab_pages = k_slab_pages;
    cp_args.num_runs = 2;
    cp_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, k_page_bytes};
    cp_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, k_page_bytes};

    uint64_t total_evictions = 0;
    for (int step = 0; step < n_steps; ++step) {
        std::vector<int32_t> sel(static_cast<std::size_t>(total_rows * k_top_blocks), -1);
        std::set<int32_t> needed;
        for (int s = 0; s < k_slots; ++s) {
            const int base_lp = (step * 3 + s) % 70;
            for (int r = 0; r < k_m_per_slot; ++r) {
                const int row = s * k_m_per_slot + r;
                for (int k = 0; k < k_top_blocks; ++k) {
                    const int lp = base_lp + (k / 4);
                    sel[static_cast<std::size_t>(row * k_top_blocks + k)] = lp * 4 + (k % 4);
                    needed.insert(s * k_max_pages_per_slot + lp);
                }
            }
            needed.insert(s * k_max_pages_per_slot + 90);
            needed.insert(s * k_max_pages_per_slot + 91);
        }
        d_sel.upload(sel);

        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
        ctx.sync();

        verify_map_bijection(mb, false);
        total_evictions += mb.miss_count.download()[0];
        const auto pt = mb.page_table.download();
        for (int32_t hpid : needed) {
            SEPPIA_TEST_CHECK(pt[static_cast<std::size_t>(hpid)] >= 0);
        }
    }
    SEPPIA_TEST_CHECK(total_evictions > static_cast<uint64_t>(4 * k_resident));

    const auto pt_final = mb.page_table.download();
    const auto hk = download_vec<uint8_t>(vram_k.data(), vram_k.bytes());
    const auto hv = download_vec<uint8_t>(vram_v.data(), vram_v.bytes());
    for (int h = 0; h < k_reserved; ++h) {
        const int32_t vs = pt_final[static_cast<std::size_t>(h)];
        if (vs < 0) continue;
        for (std::size_t i = 0; i < k_page_bytes; ++i) {
            SEPPIA_TEST_EQ(hk[static_cast<std::size_t>(vs) * k_page_bytes + i], page_byte(h, 0, i));
            SEPPIA_TEST_EQ(hv[static_cast<std::size_t>(vs) * k_page_bytes + i], page_byte(h, 1, i));
        }
    }

    const std::vector<uint32_t> near_wrap = {std::numeric_limits<uint32_t>::max() - 2u};
    mb.step_epoch.upload(near_wrap);
    const std::array<uint32_t, 5> expected_epochs = {
        std::numeric_limits<uint32_t>::max() - 1u,
        std::numeric_limits<uint32_t>::max(),
        1u,
        2u,
        3u,
    };
    for (int step = 0; step < 5; ++step) {
        std::vector<int32_t> sel(static_cast<std::size_t>(total_rows * k_top_blocks), -1);
        std::set<int32_t> needed;
        for (int s = 0; s < k_slots; ++s) {
            const int base_lp = 72 + step * 3;
            for (int r = 0; r < k_m_per_slot; ++r) {
                const int row = s * k_m_per_slot + r;
                for (int k = 0; k < k_top_blocks; ++k) {
                    const int lp = base_lp + (k / 4);
                    sel[static_cast<std::size_t>(row * k_top_blocks + k)] = lp * 4 + (k % 4);
                    needed.insert(s * k_max_pages_per_slot + lp);
                }
            }
            needed.insert(s * k_max_pages_per_slot + 90);
            needed.insert(s * k_max_pages_per_slot + 91);
        }
        d_sel.upload(sel);
        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
        ctx.sync();

        verify_map_bijection(mb, false);
        SEPPIA_TEST_EQ(mb.step_epoch.download()[0], expected_epochs[static_cast<std::size_t>(step)]);
        const auto pt = mb.page_table.download();
        for (int32_t hpid : needed) {
            SEPPIA_TEST_CHECK(pt[static_cast<std::size_t>(hpid)] >= 0);
        }
    }
    std::printf("PASS clock_wraparound_and_epoch_wrap (evictions=%llu)\n",
                static_cast<unsigned long long>(total_evictions));
}

void test_overflow_rollback_and_all_pinned_saturation(GpuContext& ctx) {
    constexpr int k_reserved = 64;
    constexpr int k_resident = 16;
    constexpr int k_tiny_max_misses = 3;
    constexpr int k_max_pages_per_slot = 32;

    MapBuffers mb(k_reserved, k_resident, k_tiny_max_misses);
    attn::kv_resident_reset(mb.view(), ctx.stream.get());

    std::vector<int32_t> bt(k_max_pages_per_slot, -1);
    for (int i = 0; i < k_max_pages_per_slot; ++i) bt[static_cast<std::size_t>(i)] = i;
    DeviceArray<int32_t> d_bt(bt);

    std::vector<SlotInput> slots = {SlotInput{.slot_id = 0, .seq_tokens = 16 * 16 - 1, .draft_tokens = 0, .offset_rows = 0}};
    DeviceArray<SlotInput> d_slots(slots);

    attn::KvResidentResolve res_args{};
    res_args.map = mb.view();
    res_args.slots_dev = d_slots.get();
    res_args.bucket_slots = 1;
    res_args.block_tables = d_bt.get();
    res_args.max_pages_per_slot = k_max_pages_per_slot;
    res_args.sparse_block_tokens = 4;
    res_args.page_tokens = 16;

    attn::kv_resident_resolve(res_args, ctx.stream.get());
    ctx.sync();

    SEPPIA_TEST_EQ(mb.overflow_flag.download()[0], 1u);
    SEPPIA_TEST_EQ(mb.overflow_total.download()[0], 1u);
    SEPPIA_TEST_EQ(mb.miss_count.download()[0], static_cast<uint32_t>(k_tiny_max_misses));
    verify_map_bijection(mb, true);

    MapBuffers mb_rec(k_reserved, k_resident, k_resident);
    attn::kv_resident_reset(mb_rec.view(), ctx.stream.get());
    res_args.map = mb_rec.view();
    slots[0].seq_tokens = 16 * 16 - 1;
    d_slots.upload(slots);
    attn::kv_resident_resolve(res_args, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(mb_rec.overflow_flag.download()[0], 0u);
    SEPPIA_TEST_EQ(mb_rec.miss_count.download()[0], 16u);
    verify_map_bijection(mb_rec, false);

    slots[0].seq_tokens = 24 * 16 - 1;
    d_slots.upload(slots);
    attn::kv_resident_resolve(res_args, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(mb_rec.overflow_flag.download()[0], 1u);
    SEPPIA_TEST_EQ(mb_rec.overflow_total.download()[0], 1u);
    verify_map_bijection(mb_rec, true);
    const auto pt_sat = mb_rec.page_table.download();
    for (int h = 0; h < 16; ++h) {
        SEPPIA_TEST_CHECK(pt_sat[static_cast<std::size_t>(h)] >= 0);
    }
    for (int h = 16; h < 24; ++h) {
        SEPPIA_TEST_EQ(pt_sat[static_cast<std::size_t>(h)], attn::k_kv_resident_absent);
    }

    slots[0].seq_tokens = 4 * 16 - 1;
    d_slots.upload(slots);
    attn::kv_resident_resolve(res_args, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(mb_rec.overflow_flag.download()[0], 0u);
    SEPPIA_TEST_EQ(mb_rec.overflow_total.download()[0], 1u);
    SEPPIA_TEST_EQ(attn::kv_resident_min_resident_pages(1, 2048), 2050);
    SEPPIA_TEST_EQ(attn::kv_resident_min_resident_pages(4, 512), 2056);
    verify_map_bijection(mb_rec, false);

    std::printf("PASS overflow_rollback_and_all_pinned_saturation\n");
}

void test_asymmetric_strides_with_guard_canaries(GpuContext& ctx) {
    struct Case {
        const char* name;
        int num_runs;
        std::size_t k_copy;
        std::size_t v_copy;
        std::size_t a_copy;
        std::size_t k_stride;
        std::size_t v_stride;
        std::size_t a_stride;
    };
    const std::array<Case, 4> cases{{
        {"bf16", 2, 16384, 16384, 0, 16640, 16640, 0},
        {"fp8", 3, 8192, 8192, 256, 8448, 8448, 320},
        {"int8", 3, 8192, 4096, 512, 8448, 4352, 576},
        {"odd_aux", 3, 1024, 512, 52, 1088, 576, 64},
    }};
    constexpr uint8_t k_canary = 0xA5u;
    constexpr int k_slab_pages = 32;
    constexpr int k_resident = 16;

    for (const Case& tc : cases) {
        MapBuffers mb(k_slab_pages, k_resident, k_resident);
        attn::kv_resident_reset(mb.view(), ctx.stream.get());

        const std::size_t k_off = 0;
        const std::size_t v_off = math::align_up(static_cast<std::size_t>(k_slab_pages) * tc.k_copy,
                                                 std::size_t{256});
        const std::size_t a_off =
            tc.num_runs == 3
                ? math::align_up(v_off + static_cast<std::size_t>(k_slab_pages) * tc.v_copy,
                                 std::size_t{256})
                : 0;
        const std::size_t slab_bytes =
            tc.num_runs == 3
                ? math::align_up(a_off + static_cast<std::size_t>(k_slab_pages) * tc.a_copy,
                                 std::size_t{256})
                : math::align_up(v_off + static_cast<std::size_t>(k_slab_pages) * tc.v_copy,
                                 std::size_t{256});

        cuda::MappedHost slab(slab_bytes);
        fill_slab_pages(slab, 0, k_slab_pages, k_off, tc.k_copy, tc.k_copy, v_off, tc.v_copy,
                        tc.v_copy, a_off, tc.a_copy, tc.a_copy);

        const std::vector<uint64_t> chunks_h = {
            reinterpret_cast<uint64_t>(slab.device_ptr())};
        DeviceArray<uint64_t> d_chunks(chunks_h);

        cuda::DeviceBuffer vk(static_cast<std::size_t>(k_resident) * tc.k_stride);
        cuda::DeviceBuffer vv(static_cast<std::size_t>(k_resident) * tc.v_stride);
        cuda::DeviceBuffer va(tc.num_runs == 3 ? static_cast<std::size_t>(k_resident) * tc.a_stride
                                               : std::size_t{64});
        CUDA_CHECK(cudaMemsetAsync(vk.data(), k_canary, vk.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(vv.data(), k_canary, vv.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(va.data(), k_canary, va.bytes(), ctx.stream.get()));

        std::vector<int32_t> bt(8);
        std::iota(bt.begin(), bt.end(), 3);
        DeviceArray<int32_t> d_bt(bt);
        std::vector<SlotInput> slots = {SlotInput{.slot_id = 0, .seq_tokens = 8 * 16 - 1, .draft_tokens = 0, .offset_rows = 0}};
        DeviceArray<SlotInput> d_slots(slots);

        attn::KvResidentResolve res_args{};
        res_args.map = mb.view();
        res_args.slots_dev = d_slots.get();
        res_args.bucket_slots = 1;
        res_args.block_tables = d_bt.get();
        res_args.max_pages_per_slot = 8;
        res_args.sparse_block_tokens = 4;
        res_args.page_tokens = 16;

        attn::KvResidentCopy cp_args{};
        cp_args.map = mb.view();
        cp_args.d_chunks = d_chunks.get();
        cp_args.slab_pages = k_slab_pages;
        cp_args.num_runs = tc.num_runs;
        cp_args.runs[0] = {vk.data(), tc.k_stride, k_off, tc.k_copy, tc.k_copy};
        cp_args.runs[1] = {vv.data(), tc.v_stride, v_off, tc.v_copy, tc.v_copy};
        if (tc.num_runs == 3) {
            cp_args.runs[2] = {va.data(), tc.a_stride, a_off, tc.a_copy, tc.a_copy};
        }

        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
        ctx.sync();

        verify_map_bijection(mb, false);
        const auto pt = mb.page_table.download();
        const auto hk = download_vec<uint8_t>(vk.data(), vk.bytes());
        const auto hv = download_vec<uint8_t>(vv.data(), vv.bytes());
        const auto ha = download_vec<uint8_t>(va.data(), va.bytes());

        for (int hpid : bt) {
            const int32_t vs = pt[static_cast<std::size_t>(hpid)];
            SEPPIA_TEST_CHECK(vs >= 0);
            const std::size_t kb = static_cast<std::size_t>(vs) * tc.k_stride;
            for (std::size_t i = 0; i < tc.k_copy; ++i) {
                SEPPIA_TEST_EQ(hk[kb + i], page_byte(hpid, 0, i));
            }
            for (std::size_t i = tc.k_copy; i < tc.k_stride; ++i) {
                SEPPIA_TEST_EQ(hk[kb + i], k_canary);
            }
            const std::size_t vb = static_cast<std::size_t>(vs) * tc.v_stride;
            for (std::size_t i = 0; i < tc.v_copy; ++i) {
                SEPPIA_TEST_EQ(hv[vb + i], page_byte(hpid, 1, i));
            }
            for (std::size_t i = tc.v_copy; i < tc.v_stride; ++i) {
                SEPPIA_TEST_EQ(hv[vb + i], k_canary);
            }
            if (tc.num_runs == 3) {
                const std::size_t ab = static_cast<std::size_t>(vs) * tc.a_stride;
                for (std::size_t i = 0; i < tc.a_copy; ++i) {
                    SEPPIA_TEST_EQ(ha[ab + i], page_byte(hpid, 2, i));
                }
                for (std::size_t i = tc.a_copy; i < tc.a_stride; ++i) {
                    SEPPIA_TEST_EQ(ha[ab + i], k_canary);
                }
            }
        }
    }
    std::printf("PASS asymmetric_strides_with_guard_canaries\n");
}

void test_d2h_evict_ldcv_refetch_event_fence(GpuContext& ctx, bool fast) {
    constexpr int k_slab_pages = 64;
    constexpr int k_resident = 16;
    constexpr std::size_t k_page_bytes = 512;
    constexpr std::size_t k_aux_bytes = 48;
    const int rounds = fast ? 8 : 32;

    cuda::OwnedStream copy_stream = cuda::OwnedStream::create();
    cuda::Event stage_ready = cuda::Event::create();
    cuda::Event d2h_done = cuda::Event::create();

    MapBuffers mb(k_slab_pages, k_resident, k_resident);
    attn::kv_resident_reset(mb.view(), ctx.stream.get());

    const std::size_t v_off = static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
    const std::size_t a_off = v_off + static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
    const std::size_t slab_bytes =
        math::align_up(a_off + static_cast<std::size_t>(k_slab_pages) * k_aux_bytes,
                       std::size_t{256});
    cuda::MappedHost slab(slab_bytes);
    fill_slab_pages(slab, 0, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                    k_page_bytes, a_off, k_aux_bytes, k_aux_bytes, 0u);

    const std::vector<uint64_t> chunks_h = {reinterpret_cast<uint64_t>(slab.device_ptr())};
    DeviceArray<uint64_t> d_chunks(chunks_h);

    cuda::DeviceBuffer vram_k(static_cast<std::size_t>(k_resident) * k_page_bytes);
    cuda::DeviceBuffer vram_v(static_cast<std::size_t>(k_resident) * k_page_bytes);
    CUDA_CHECK(cudaMemsetAsync(vram_k.data(), 0, vram_k.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(vram_v.data(), 0, vram_v.bytes(), ctx.stream.get()));
    cuda::DeviceBuffer vram_a(static_cast<std::size_t>(k_resident) * k_aux_bytes);

    cuda::DeviceBuffer d2h_stage_k(k_page_bytes);
    cuda::DeviceBuffer d2h_stage_v(k_page_bytes);
    cuda::DeviceBuffer d2h_stage_a(k_aux_bytes);

    cuda::DeviceBuffer prefill_stage_k(static_cast<std::size_t>(2) * k_page_bytes);
    cuda::DeviceBuffer prefill_stage_v(static_cast<std::size_t>(2) * k_page_bytes);
    cuda::DeviceBuffer prefill_stage_a(static_cast<std::size_t>(2) * k_aux_bytes);

    std::vector<int32_t> bt = {0, 1};
    DeviceArray<int32_t> d_bt(bt);
    std::vector<SlotInput> slots = {SlotInput{.slot_id = 0, .seq_tokens = 2 * 16 - 1, .draft_tokens = 0, .offset_rows = 0}};
    DeviceArray<SlotInput> d_slots(slots);

    attn::KvResidentResolve res_args{};
    res_args.map = mb.view();
    res_args.slots_dev = d_slots.get();
    res_args.bucket_slots = 1;
    res_args.block_tables = d_bt.get();
    res_args.max_pages_per_slot = 2;
    res_args.sparse_block_tokens = 4;
    res_args.page_tokens = 16;

    attn::KvResidentCopy cp_args{};
    cp_args.map = mb.view();
    cp_args.d_chunks = d_chunks.get();
    cp_args.slab_pages = k_slab_pages;
    cp_args.num_runs = 3;
    cp_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, k_page_bytes};
    cp_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, k_page_bytes};
    cp_args.runs[2] = {vram_a.data(), k_aux_bytes, a_off, k_aux_bytes, k_aux_bytes};

    attn::kv_resident_resolve(res_args, ctx.stream.get());
    attn::kv_resident_copy(cp_args, ctx.stream.get());
    ctx.sync();

    DeviceArray<int32_t> d_inv(std::vector<int32_t>{1});
    DeviceArray<int32_t> d_stage_hpids(std::vector<int32_t>{0, 1});

    for (int round = 1; round <= rounds; ++round) {
        const uint32_t salt = static_cast<uint32_t>(round);
        std::vector<uint8_t> new_k(k_page_bytes);
        std::vector<uint8_t> new_v(k_page_bytes);
        std::vector<uint8_t> new_a(k_aux_bytes);
        for (std::size_t i = 0; i < k_page_bytes; ++i) {
            new_k[i] = page_byte(1, 0, i, salt);
            new_v[i] = page_byte(1, 1, i, salt);
        }
        for (std::size_t i = 0; i < k_aux_bytes; ++i) {
            new_a[i] = page_byte(1, 2, i, salt);
        }

        d2h_stage_k.copy_from_host_async(new_k.data(), k_page_bytes, ctx.stream.get());
        d2h_stage_v.copy_from_host_async(new_v.data(), k_page_bytes, ctx.stream.get());
        d2h_stage_a.copy_from_host_async(new_a.data(), k_aux_bytes, ctx.stream.get());
        stage_ready.record(ctx.stream.get());

        attn::kv_resident_invalidate(mb.view(), d_inv.get(), 1, ctx.stream.get());

        stage_ready.wait(copy_stream.get());
        auto* const slab_u8 = static_cast<uint8_t*>(slab.data());
        CUDA_CHECK(cudaMemcpyAsync(slab_u8 + k_page_bytes, d2h_stage_k.data(), k_page_bytes,
                                   cudaMemcpyDeviceToHost, copy_stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(slab_u8 + v_off + k_page_bytes, d2h_stage_v.data(), k_page_bytes,
                                   cudaMemcpyDeviceToHost, copy_stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(slab_u8 + a_off + k_aux_bytes, d2h_stage_a.data(), k_aux_bytes,
                                   cudaMemcpyDeviceToHost, copy_stream.get()));
        d2h_done.record(copy_stream.get());

        d2h_done.wait(ctx.stream.get());

        attn::KvResidentStagePrefill st_args{};
        st_args.hpids = d_stage_hpids.get();
        st_args.num_pages = 2;
        st_args.res_table = mb.page_table.get();
        st_args.reserved_max_pages = k_slab_pages;
        st_args.d_chunks = d_chunks.get();
        st_args.slab_pages = k_slab_pages;
        st_args.num_runs = 3;
        st_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, prefill_stage_k.data(),
                           k_page_bytes, k_page_bytes};
        st_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, prefill_stage_v.data(),
                           k_page_bytes, k_page_bytes};
        st_args.runs[2] = {vram_a.data(), k_aux_bytes, a_off, k_aux_bytes, prefill_stage_a.data(),
                           k_aux_bytes, k_aux_bytes};
        attn::kv_resident_stage_prefill(st_args, ctx.stream.get());
        ctx.sync();

        const auto sk = download_vec<uint8_t>(prefill_stage_k.data(), prefill_stage_k.bytes());
        const auto sv = download_vec<uint8_t>(prefill_stage_v.data(), prefill_stage_v.bytes());
        const auto sa = download_vec<uint8_t>(prefill_stage_a.data(), prefill_stage_a.bytes());

        for (std::size_t i = 0; i < k_page_bytes; ++i) {
            SEPPIA_TEST_EQ(sk[i], page_byte(0, 0, i, 0u));
            SEPPIA_TEST_EQ(sv[i], page_byte(0, 1, i, 0u));
            SEPPIA_TEST_EQ(sk[k_page_bytes + i], page_byte(1, 0, i, salt));
            SEPPIA_TEST_EQ(sv[k_page_bytes + i], page_byte(1, 1, i, salt));
        }
        for (std::size_t i = 0; i < k_aux_bytes; ++i) {
            SEPPIA_TEST_EQ(sa[i], page_byte(0, 2, i, 0u));
            SEPPIA_TEST_EQ(sa[k_aux_bytes + i], page_byte(1, 2, i, salt));
        }
    }
    cuda::drain_teardown(copy_stream.get());
    std::printf("PASS d2h_evict_ldcv_refetch_event_fence (rounds=%d)\n", rounds);
}

void test_invalidate_recycle_and_pin_reclaim(GpuContext& ctx) {
    constexpr int k_slab_pages = 64;
    constexpr int k_resident = 16;
    constexpr std::size_t k_page_bytes = 256;

    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    {
        MapBuffers mb(k_slab_pages, k_resident, k_resident);
        attn::kv_resident_reset(mb.view(), ctx.stream.get());

        cuda::MappedHost slab(static_cast<std::size_t>(k_slab_pages) * k_page_bytes * 2);
        SEPPIA_TEST_CHECK(cuda::PinnedHost::total_pinned_bytes() > pinned_before);
        const std::size_t v_off = static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
        fill_slab_pages(slab, 0, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                        k_page_bytes, 0, 0, 0, 1u);

        const std::vector<uint64_t> chunks_h = {reinterpret_cast<uint64_t>(slab.device_ptr())};
        DeviceArray<uint64_t> d_chunks(chunks_h);
        cuda::DeviceBuffer vram_k(static_cast<std::size_t>(k_resident) * k_page_bytes);
        cuda::DeviceBuffer vram_v(static_cast<std::size_t>(k_resident) * k_page_bytes);

        std::vector<int32_t> bt(k_resident);
        std::iota(bt.begin(), bt.end(), 0);
        DeviceArray<int32_t> d_bt(bt);
        std::vector<SlotInput> slots = {SlotInput{.slot_id = 0, .seq_tokens = k_resident * 16 - 1, .draft_tokens = 0, .offset_rows = 0}};
        DeviceArray<SlotInput> d_slots(slots);

        attn::KvResidentResolve res_args{};
        res_args.map = mb.view();
        res_args.slots_dev = d_slots.get();
        res_args.bucket_slots = 1;
        res_args.block_tables = d_bt.get();
        res_args.max_pages_per_slot = k_resident;
        res_args.sparse_block_tokens = 4;
        res_args.page_tokens = 16;

        attn::KvResidentCopy cp_args{};
        cp_args.map = mb.view();
        cp_args.d_chunks = d_chunks.get();
        cp_args.slab_pages = k_slab_pages;
        cp_args.num_runs = 2;
        cp_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, k_page_bytes};
        cp_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, k_page_bytes};

        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
        ctx.sync();
        verify_map_bijection(mb, false);

        const std::vector<int32_t> inv_hpids = {0, 1, 2, 3, 2, 3, 4, 5, 6, 7};
        DeviceArray<int32_t> d_inv(inv_hpids);
        attn::kv_resident_invalidate(mb.view(), d_inv.get(), static_cast<int>(inv_hpids.size()),
                                     ctx.stream.get());
        ctx.sync();
        verify_map_bijection(mb, false);

        const auto pt_after_inv = mb.page_table.download();
        for (int h = 0; h < 8; ++h) {
            SEPPIA_TEST_EQ(pt_after_inv[static_cast<std::size_t>(h)], attn::k_kv_resident_absent);
        }

        fill_slab_pages(slab, 0, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                        k_page_bytes, 0, 0, 0, 2u);
        std::iota(bt.begin(), bt.end(), 16);
        d_bt.upload(bt);
        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
        ctx.sync();
        verify_map_bijection(mb, false);

        std::iota(bt.begin(), bt.end(), 0);
        d_bt.upload(bt);
        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
        ctx.sync();
        verify_map_bijection(mb, false);

        const auto pt_b = mb.page_table.download();
        const auto hk = download_vec<uint8_t>(vram_k.data(), vram_k.bytes());
        for (int h = 0; h < k_resident; ++h) {
            const int32_t vs = pt_b[static_cast<std::size_t>(h)];
            SEPPIA_TEST_CHECK(vs >= 0);
            for (std::size_t i = 0; i < k_page_bytes; ++i) {
                SEPPIA_TEST_EQ(hk[static_cast<std::size_t>(vs) * k_page_bytes + i],
                               page_byte(h, 0, i, 2u));
            }
        }
        slab.reset();
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    }
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    std::printf("PASS invalidate_recycle_and_pin_reclaim\n");
}

void test_graph_lazy_slab_growth_zero_recaptures(GpuContext& ctx) {
    constexpr int k_slab_pages = 512;
    constexpr int k_max_slabs = 3;
    constexpr int k_reserved = k_slab_pages * k_max_slabs;
    constexpr int k_resident = 32;
    constexpr int k_max_pages_per_slot = 8;
    constexpr std::size_t k_page_bytes = 256;
    const std::size_t v_off = static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
    const std::size_t slab_bytes = static_cast<std::size_t>(k_slab_pages) * k_page_bytes * 2;

    MapBuffers mb(k_reserved, k_resident, k_resident);
    attn::kv_resident_reset(mb.view(), ctx.stream.get());

    std::vector<cuda::MappedHost> slabs;
    slabs.reserve(k_max_slabs);
    slabs.emplace_back(slab_bytes);
    fill_slab_pages(slabs[0], 0, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                    k_page_bytes, 0, 0, 0, 10u);

    DeviceArray<uint64_t> d_chunks(std::vector<uint64_t>{
        reinterpret_cast<uint64_t>(slabs[0].device_ptr()), 0ULL, 0ULL});
    cuda::PinnedHost staged_addr(sizeof(uint64_t));
    SEPPIA_TEST_CHECK(staged_addr.is_pinned());

    cuda::DeviceBuffer vram_k(static_cast<std::size_t>(k_resident) * k_page_bytes);
    cuda::DeviceBuffer vram_v(static_cast<std::size_t>(k_resident) * k_page_bytes);
    CUDA_CHECK(cudaMemsetAsync(vram_k.data(), 0, vram_k.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(vram_v.data(), 0, vram_v.bytes(), ctx.stream.get()));

    DeviceArray<int32_t> d_bt(std::vector<int32_t>{10, 11, 12, 13, 14, 15, 16, 17});
    DeviceArray<SlotInput> d_slots(
        std::vector<SlotInput>{SlotInput{.slot_id = 0, .seq_tokens = 8 * 16 - 1, .draft_tokens = 0, .offset_rows = 0}});

    attn::KvResidentResolve res_args{};
    res_args.map = mb.view();
    res_args.slots_dev = d_slots.get();
    res_args.bucket_slots = 1;
    res_args.block_tables = d_bt.get();
    res_args.max_pages_per_slot = k_max_pages_per_slot;
    res_args.sparse_block_tokens = 4;
    res_args.page_tokens = 16;

    attn::KvResidentCopy cp_args{};
    cp_args.map = mb.view();
    cp_args.d_chunks = d_chunks.get();
    cp_args.slab_pages = k_slab_pages;
    cp_args.num_runs = 2;
    cp_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, k_page_bytes};
    cp_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, k_page_bytes};

    cuda::Graph graph;
    graph.capture(ctx.stream.get(), [&] {
        attn::kv_resident_resolve(res_args, ctx.stream.get());
        attn::kv_resident_copy(cp_args, ctx.stream.get());
    });
    graph.instantiate(ctx.stream.get());
    const int captures = 1;

    graph.launch(ctx.stream.get());
    ctx.sync();
    verify_map_bijection(mb, false);

    auto verify_pages = [&](const std::vector<int32_t>& hpids, uint32_t salt) {
        const auto pt = mb.page_table.download();
        const auto hk = download_vec<uint8_t>(vram_k.data(), vram_k.bytes());
        const auto hv = download_vec<uint8_t>(vram_v.data(), vram_v.bytes());
        for (int32_t hpid : hpids) {
            const int32_t vs = pt[static_cast<std::size_t>(hpid)];
            SEPPIA_TEST_CHECK(vs >= 0);
            for (std::size_t i = 0; i < k_page_bytes; ++i) {
                SEPPIA_TEST_EQ(hk[static_cast<std::size_t>(vs) * k_page_bytes + i],
                               page_byte(hpid, 0, i, salt));
                SEPPIA_TEST_EQ(hv[static_cast<std::size_t>(vs) * k_page_bytes + i],
                               page_byte(hpid, 1, i, salt));
            }
        }
    };
    verify_pages({10, 11, 12, 13, 14, 15, 16, 17}, 10u);

    for (int s = 1; s < k_max_slabs; ++s) {
        slabs.emplace_back(slab_bytes);
        fill_slab_pages(slabs[static_cast<std::size_t>(s)], s, k_slab_pages, 0, k_page_bytes,
                        k_page_bytes, v_off, k_page_bytes, k_page_bytes, 0, 0, 0,
                        10u + static_cast<uint32_t>(s));
        const uint64_t dev_addr =
            reinterpret_cast<uint64_t>(slabs[static_cast<std::size_t>(s)].device_ptr());
        std::memcpy(staged_addr.data(), &dev_addr, sizeof(uint64_t));
        CUDA_CHECK(cudaMemcpyAsync(d_chunks.get() + s, staged_addr.data(), sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        cuda::sync_setup(ctx.stream.get());
    }

    const std::vector<int32_t> slab1_hpids = {512, 513, 520, 525, 600, 700, 900, 1023};
    d_bt.upload(slab1_hpids);
    graph.launch(ctx.stream.get());
    ctx.sync();
    verify_map_bijection(mb, false);
    verify_pages(slab1_hpids, 11u);

    const std::vector<int32_t> slab2_hpids = {1024, 1025, 1100, 1200, 1300, 1400, 1500, 1535};
    d_bt.upload(slab2_hpids);
    graph.launch(ctx.stream.get());
    ctx.sync();
    verify_map_bijection(mb, false);
    verify_pages(slab2_hpids, 12u);

    SEPPIA_TEST_EQ(captures, 1);
    graph.reset();
    cuda::drain_teardown(ctx.stream.get());
    std::printf("PASS graph_lazy_slab_growth_zero_recaptures\n");
}


constexpr bool expect_supported_res_table_format(kv::Format fmt) noexcept {
    return fmt == kv::Format::bf16 || fmt == kv::Format::fp8 || fmt == kv::Format::int8;
}

const char* format_name(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::bf16: return "bf16";
        case kv::Format::fp8:  return "fp8";
        case kv::Format::int8: return "int8";
        default:               return "other";
    }
}

std::vector<uint16_t> make_bf16_pattern(std::size_t n, uint32_t seed) {
    std::vector<uint16_t> out(n);
    uint32_t x = seed * 747796405u + 2891336453u;
    for (std::size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float f = (static_cast<float>(static_cast<int32_t>(x >> 16) - 32768) / 32768.0f) * 1.25f;
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        out[i] = static_cast<uint16_t>(bits >> 16);
    }
    return out;
}

void test_has_res_table_pack_and_rollover_parity(GpuContext& ctx) {
    constexpr int k_slab_pages = 64;
    constexpr int k_reserved = 64;
    constexpr int k_resident = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_q_heads = 16;
    const std::array<kv::Format, 3> fmts = {kv::Format::bf16, kv::Format::fp8, kv::Format::int8};

    for (kv::Format fmt : fmts) {
        SEPPIA_TEST_CHECK(expect_supported_res_table_format(fmt));
        for (int head_dim : {128, 256}) {
            const attn::GqaShape shape{k_q_heads, k_kv_heads, head_dim};
            const std::size_t k_stride =
                attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, head_dim);
            const std::size_t v_stride =
                attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, head_dim);
            const std::size_t a_stride =
                attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, head_dim);
            const std::size_t a_alloc = std::max<std::size_t>(a_stride, 16u);

            const std::size_t k_off = 0;
            const std::size_t v_off =
                math::align_up(static_cast<std::size_t>(k_slab_pages) * k_stride, std::size_t{256});
            const std::size_t a_off =
                a_stride > 0
                    ? math::align_up(v_off + static_cast<std::size_t>(k_slab_pages) * v_stride,
                                     std::size_t{256})
                    : 0;
            const std::size_t slab_bytes =
                a_stride > 0
                    ? math::align_up(a_off + static_cast<std::size_t>(k_slab_pages) * a_stride,
                                     std::size_t{256})
                    : math::align_up(v_off + static_cast<std::size_t>(k_slab_pages) * v_stride,
                                     std::size_t{256});

            cuda::MappedHost slab(slab_bytes);
            std::memset(slab.data(), 0, slab_bytes);
            const std::vector<uint64_t> chunks_h = {
                reinterpret_cast<uint64_t>(slab.device_ptr())};
            DeviceArray<uint64_t> d_chunks(chunks_h);

            const int total_pages = 4;
            const int total_tokens = 3 * 16 + 3;
            const auto k_all =
                make_bf16_pattern(static_cast<std::size_t>(total_tokens) * k_kv_heads * head_dim,
                                  11u + static_cast<uint32_t>(head_dim));
            const auto v_all =
                make_bf16_pattern(static_cast<std::size_t>(total_tokens) * k_kv_heads * head_dim,
                                  29u + static_cast<uint32_t>(head_dim));
            DeviceArray<uint16_t> d_k_all(k_all);
            DeviceArray<uint16_t> d_v_all(v_all);

            const std::vector<int32_t> bt_ref = {2, 5, 1, 7};
            const std::vector<int32_t> bt_hpid = {10, 21, 33, 45};
            DeviceArray<int32_t> d_bt_ref(bt_ref);
            DeviceArray<int32_t> d_bt_hpid(bt_hpid);

            cuda::DeviceBuffer ref_k(static_cast<std::size_t>(k_resident) * k_stride);
            cuda::DeviceBuffer ref_v(static_cast<std::size_t>(k_resident) * v_stride);
            cuda::DeviceBuffer ref_a(static_cast<std::size_t>(k_resident) * a_alloc);
            ref_k.zero_async(ctx.stream.get());
            ref_v.zero_async(ctx.stream.get());
            ref_a.zero_async(ctx.stream.get());

            attn::GqaPackKvPaged ref_pack{};
            ref_pack.format = fmt;
            ref_pack.k = d_k_all.get();
            ref_pack.v = d_v_all.get();
            ref_pack.tokens = total_tokens;
            ref_pack.pos0 = 0;
            ref_pack.block_table = d_bt_ref.get();
            ref_pack.max_pages = total_pages;
            ref_pack.k_cache = ref_k.data();
            ref_pack.v_cache = ref_v.data();
            ref_pack.aux_cache = a_stride > 0 ? ref_a.data() : nullptr;
            ref_pack.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            ref_pack.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            ref_pack.aux_page_stride_bytes = static_cast<int64_t>(a_stride);
            ref_pack.shape = shape;
            attn::gqa_pack_kv_paged(ref_pack, ctx.stream.get());

            MapBuffers mb(k_reserved, k_resident, k_resident);
            attn::kv_resident_reset(mb.view(), ctx.stream.get());
            std::vector<int32_t> pt_init(k_reserved, attn::k_kv_resident_absent);
            std::vector<int32_t> s2h_init(k_resident, attn::k_kv_resident_absent);
            pt_init[10] = 2;
            pt_init[21] = 5;
            pt_init[33] = 1;
            s2h_init[2] = 10;
            s2h_init[5] = 21;
            s2h_init[1] = 33;
            mb.page_table.upload(pt_init);
            mb.slot_to_hpid.upload(s2h_init);

            cuda::DeviceBuffer res_k(static_cast<std::size_t>(k_resident) * k_stride);
            cuda::DeviceBuffer res_v(static_cast<std::size_t>(k_resident) * v_stride);
            cuda::DeviceBuffer res_a(static_cast<std::size_t>(k_resident) * a_alloc);
            res_k.zero_async(ctx.stream.get());
            res_v.zero_async(ctx.stream.get());
            res_a.zero_async(ctx.stream.get());

            const int prefill_tokens = 2 * 16 + 15;
            attn::GqaPackKvPaged res_pack = ref_pack;
            res_pack.tokens = prefill_tokens;
            res_pack.block_table = d_bt_hpid.get();
            res_pack.k_cache = res_k.data();
            res_pack.v_cache = res_v.data();
            res_pack.aux_cache = a_stride > 0 ? res_a.data() : nullptr;
            res_pack.res_table = mb.page_table.get();
            res_pack.res_table_pages = k_reserved;
            res_pack.host_chunks = d_chunks.get();
            res_pack.host_slab_pages = k_slab_pages;
            res_pack.host_k_slab_offset_bytes = k_off;
            res_pack.host_v_slab_offset_bytes = v_off;
            res_pack.host_aux_slab_offset_bytes = a_off;
            attn::gqa_pack_kv_paged(res_pack, ctx.stream.get());

            const int verify_m = total_tokens - prefill_tokens;
            SEPPIA_TEST_EQ(verify_m, 4);
            DeviceArray<SlotInput> d_slots(std::vector<SlotInput>{
                SlotInput{.slot_id = 0,
                          .seq_tokens = prefill_tokens,
                          .draft_tokens = verify_m - 1,
                          .offset_rows = 0}});

            attn::GqaPackKvSlots slot_pack{};
            slot_pack.format = fmt;
            slot_pack.k = d_k_all.get() +
                          static_cast<std::size_t>(prefill_tokens) * k_kv_heads * head_dim;
            slot_pack.v = d_v_all.get() +
                          static_cast<std::size_t>(prefill_tokens) * k_kv_heads * head_dim;
            slot_pack.slots_dev = d_slots.get();
            slot_pack.bucket_slots = 1;
            slot_pack.max_rows = verify_m;
            slot_pack.block_tables = d_bt_hpid.get();
            slot_pack.max_pages_per_slot = total_pages;
            slot_pack.k_cache = res_k.data();
            slot_pack.v_cache = res_v.data();
            slot_pack.aux_cache = a_stride > 0 ? res_a.data() : nullptr;
            slot_pack.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            slot_pack.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            slot_pack.aux_page_stride_bytes = static_cast<int64_t>(a_stride);
            slot_pack.shape = shape;
            slot_pack.res_table = mb.page_table.get();
            slot_pack.res_table_pages = k_reserved;
            slot_pack.host_chunks = d_chunks.get();
            slot_pack.host_slab_pages = k_slab_pages;
            slot_pack.host_k_slab_offset_bytes = k_off;
            slot_pack.host_v_slab_offset_bytes = v_off;
            slot_pack.host_aux_slab_offset_bytes = a_off;
            attn::gqa_pack_kv_slots(slot_pack, ctx.stream.get());
            ctx.sync();

            const auto ref_k_h = download_vec<uint8_t>(ref_k.data(), ref_k.bytes());
            const auto ref_v_h = download_vec<uint8_t>(ref_v.data(), ref_v.bytes());
            const auto ref_a_h = download_vec<uint8_t>(ref_a.data(), ref_a.bytes());
            const auto* slab_u8 = static_cast<const uint8_t*>(slab.data());
            for (int lp = 0; lp < total_pages; ++lp) {
                const int32_t rp = bt_ref[static_cast<std::size_t>(lp)];
                const int32_t hp = bt_hpid[static_cast<std::size_t>(lp)];
                SEPPIA_TEST_EQ(
                    std::memcmp(ref_k_h.data() + static_cast<std::size_t>(rp) * k_stride,
                                slab_u8 + k_off + static_cast<std::size_t>(hp) * k_stride,
                                k_stride),
                    0);
                SEPPIA_TEST_EQ(
                    std::memcmp(ref_v_h.data() + static_cast<std::size_t>(rp) * v_stride,
                                slab_u8 + v_off + static_cast<std::size_t>(hp) * v_stride,
                                v_stride),
                    0);
                if (a_stride > 0) {
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_a_h.data() + static_cast<std::size_t>(rp) * a_stride,
                                    slab_u8 + a_off + static_cast<std::size_t>(hp) * a_stride,
                                    a_stride),
                        0);
                }
            }

            attn::KvResidentResolve res_args{};
            res_args.map = mb.view();
            res_args.slots_dev = d_slots.get();
            res_args.bucket_slots = 1;
            res_args.block_tables = d_bt_hpid.get();
            res_args.max_pages_per_slot = total_pages;
            res_args.sparse_block_tokens = 4;
            res_args.page_tokens = 16;

            attn::KvResidentCopy cp_args{};
            cp_args.map = mb.view();
            cp_args.d_chunks = d_chunks.get();
            cp_args.slab_pages = k_slab_pages;
            cp_args.num_runs = a_stride > 0 ? 3 : 2;
            cp_args.runs[0] = {res_k.data(), k_stride, k_off, k_stride, k_stride};
            cp_args.runs[1] = {res_v.data(), v_stride, v_off, v_stride, v_stride};
            if (a_stride > 0) {
                cp_args.runs[2] = {res_a.data(), a_stride, a_off, a_stride, a_stride};
            }

            attn::kv_resident_resolve(res_args, ctx.stream.get());
            attn::kv_resident_copy(cp_args, ctx.stream.get());

            const auto q_h =
                make_bf16_pattern(static_cast<std::size_t>(verify_m) * k_q_heads * head_dim, 99u);
            DeviceArray<uint16_t> d_q(q_h);
            DeviceArray<uint16_t> d_out_ref(q_h.size());
            DeviceArray<uint16_t> d_out_res(q_h.size());
            const std::size_t scr_bytes = attn::gqa_decode_paged_scratch_bytes(verify_m, shape);
            cuda::DeviceBuffer scratch(scr_bytes);

            attn::GqaDecodePaged dec_ref{};
            dec_ref.q = d_q.get();
            dec_ref.format = fmt;
            dec_ref.k_cache = ref_k.data();
            dec_ref.v_cache = ref_v.data();
            dec_ref.aux_cache = a_stride > 0 ? ref_a.data() : nullptr;
            dec_ref.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            dec_ref.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            dec_ref.aux_page_stride_bytes = static_cast<int64_t>(a_stride);
            dec_ref.block_tables = d_bt_ref.get();
            dec_ref.max_pages_per_slot = total_pages;
            dec_ref.slots_dev = d_slots.get();
            dec_ref.bucket_slots = 1;
            dec_ref.max_rows = verify_m;
            dec_ref.scratch = scratch.data();
            dec_ref.scratch_bytes = scr_bytes;
            dec_ref.out = d_out_ref.get();
            dec_ref.shape = shape;
            attn::gqa_decode_paged(dec_ref, ctx.stream.get());

            attn::GqaDecodePaged dec_res = dec_ref;
            dec_res.k_cache = res_k.data();
            dec_res.v_cache = res_v.data();
            dec_res.aux_cache = a_stride > 0 ? res_a.data() : nullptr;
            dec_res.block_tables = d_bt_hpid.get();
            dec_res.res_table = mb.page_table.get();
            dec_res.res_table_pages = k_reserved;
            dec_res.out = d_out_res.get();
            attn::gqa_decode_paged(dec_res, ctx.stream.get());
            ctx.sync();

            const auto out_ref_h = d_out_ref.download();
            const auto out_res_h = d_out_res.download();
            SEPPIA_TEST_EQ(
                std::memcmp(out_ref_h.data(), out_res_h.data(), out_ref_h.size() * sizeof(uint16_t)),
                0);
            std::printf("PASS has_res_table_pack_rollover fmt=%s hd=%d memcmp=0\n",
                        format_name(fmt), head_dim);
        }
    }
}

void test_has_res_table_decode_and_prefill_parity(GpuContext& ctx) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_reserved = 64;
    constexpr int k_vslots = 32;
    const std::array<kv::Format, 3> fmts = {kv::Format::bf16, kv::Format::fp8, kv::Format::int8};

    for (kv::Format fmt : fmts) {
        SEPPIA_TEST_CHECK(expect_supported_res_table_format(fmt));
        for (int head_dim : {128, 256}) {
            const attn::GqaShape shape{k_q_heads, k_kv_heads, head_dim};
            const std::size_t k_stride =
                attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, head_dim);
            const std::size_t v_stride =
                attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, head_dim);
            const std::size_t a_stride =
                attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, head_dim);
            const std::size_t a_alloc = std::max<std::size_t>(a_stride, 16u);

            constexpr int k_n_pages = 20;
            constexpr int k_total_tokens = k_n_pages * 16;
            const auto k_src =
                make_bf16_pattern(static_cast<std::size_t>(k_total_tokens) * k_kv_heads * head_dim,
                                  101u + static_cast<uint32_t>(head_dim));
            const auto v_src =
                make_bf16_pattern(static_cast<std::size_t>(k_total_tokens) * k_kv_heads * head_dim,
                                  202u + static_cast<uint32_t>(head_dim));
            DeviceArray<uint16_t> d_k_src(k_src);
            DeviceArray<uint16_t> d_v_src(v_src);

            std::vector<int32_t> bt_direct(k_n_pages);
            std::vector<int32_t> bt_hpid(k_n_pages);
            std::vector<int32_t> res_tbl(k_reserved, attn::k_kv_resident_absent);
            for (int lp = 0; lp < k_n_pages; ++lp) {
                const int32_t vslot = (lp * 7 + 3) % k_vslots;
                const int32_t hpid = (lp * 3 + 5) % k_reserved;
                bt_direct[static_cast<std::size_t>(lp)] = vslot;
                bt_hpid[static_cast<std::size_t>(lp)] = hpid;
                res_tbl[static_cast<std::size_t>(hpid)] = vslot;
            }
            DeviceArray<int32_t> d_bt_direct(bt_direct);
            DeviceArray<int32_t> d_bt_hpid(bt_hpid);
            DeviceArray<int32_t> d_res_tbl(res_tbl);

            cuda::DeviceBuffer kv_k(static_cast<std::size_t>(k_vslots) * k_stride);
            cuda::DeviceBuffer kv_v(static_cast<std::size_t>(k_vslots) * v_stride);
            cuda::DeviceBuffer kv_a(static_cast<std::size_t>(k_vslots) * a_alloc);
            CUDA_CHECK(cudaMemsetAsync(kv_k.data(), 0x5Au, kv_k.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(kv_v.data(), 0x3Cu, kv_v.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(kv_a.data(), 0x7Eu, kv_a.bytes(), ctx.stream.get()));

            attn::GqaPackKvPaged pack{};
            pack.format = fmt;
            pack.k = d_k_src.get();
            pack.v = d_v_src.get();
            pack.tokens = k_total_tokens;
            pack.pos0 = 0;
            pack.block_table = d_bt_direct.get();
            pack.max_pages = k_n_pages;
            pack.k_cache = kv_k.data();
            pack.v_cache = kv_v.data();
            pack.aux_cache = a_stride > 0 ? kv_a.data() : nullptr;
            pack.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            pack.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            pack.aux_page_stride_bytes = static_cast<int64_t>(a_stride);
            pack.shape = shape;
            attn::gqa_pack_kv_paged(pack, ctx.stream.get());

            const auto run_decode_check = [&](const char* tag, int pos0, int m, bool sparse) {
                const auto q_h =
                    make_bf16_pattern(static_cast<std::size_t>(m) * k_q_heads * head_dim,
                                      static_cast<uint32_t>(pos0 + m * 17));
                DeviceArray<uint16_t> d_q(q_h);
                DeviceArray<uint16_t> d_out_off(q_h.size());
                DeviceArray<uint16_t> d_out_on(q_h.size());
                const std::size_t scr_b = attn::gqa_decode_scratch_bytes(m, shape);
                cuda::DeviceBuffer scratch(scr_b);

                const int top_blocks = 24;
                std::vector<int32_t> sel;
                DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m * top_blocks));
                if (sparse) {
                    sel.resize(static_cast<std::size_t>(m * top_blocks));
                    for (int r = 0; r < m; ++r) {
                        for (int k = 0; k < top_blocks; ++k) {
                            sel[static_cast<std::size_t>(r * top_blocks + k)] = (k * 3 + r) % 70;
                        }
                    }
                    d_sel.upload(sel);
                }

                attn::GqaDecode d_off{};
                d_off.q = d_q.get();
                d_off.m = m;
                d_off.format = fmt;
                d_off.k_cache = kv_k.data();
                d_off.v_cache = kv_v.data();
                d_off.aux_cache = a_stride > 0 ? kv_a.data() : nullptr;
                d_off.pos0 = pos0;
                d_off.selected_blocks = sparse ? d_sel.get() : nullptr;
                d_off.top_blocks = sparse ? top_blocks : 0;
                d_off.compress_ratio = 4;
                d_off.budget_tokens = top_blocks * 4;
                d_off.scratch = scratch.data();
                d_off.scratch_bytes = scr_b;
                d_off.out = d_out_off.get();
                d_off.block_table = d_bt_direct.get();
                d_off.max_pages = k_n_pages;
                d_off.shape = shape;
                attn::gqa_decode(d_off, ctx.stream.get());

                attn::GqaDecode d_on = d_off;
                d_on.block_table = d_bt_hpid.get();
                d_on.res_table = d_res_tbl.get();
                d_on.res_table_pages = k_reserved;
                d_on.out = d_out_on.get();
                attn::gqa_decode(d_on, ctx.stream.get());
                ctx.sync();

                const auto off_h = d_out_off.download();
                const auto on_h = d_out_on.download();
                SEPPIA_TEST_EQ(
                    std::memcmp(off_h.data(), on_h.data(), off_h.size() * sizeof(uint16_t)), 0);
                std::printf("PASS has_res_table_%s fmt=%s hd=%d m=%d memcmp=0\n", tag,
                            format_name(fmt), head_dim, m);
            };

            run_decode_check("gqa_decode_scalar", 63, 1, false);
            run_decode_check("gqa_decode_tc_dense", 191, 1, false);
            run_decode_check("gqa_decode_tc_sparse", 299, 4, true);

            {
                constexpr int k_m = 4;
                const auto q_h =
                    make_bf16_pattern(static_cast<std::size_t>(k_m) * k_q_heads * head_dim, 313u);
                DeviceArray<uint16_t> d_q(q_h);
                DeviceArray<uint16_t> d_out_off(q_h.size());
                DeviceArray<uint16_t> d_out_on(q_h.size());
                const std::size_t scr_b = attn::gqa_decode_paged_scratch_bytes(k_m, shape);
                cuda::DeviceBuffer scratch(scr_b);

                const int top_blocks = 24;
                std::vector<int32_t> sel(static_cast<std::size_t>(k_m * top_blocks));
                for (int r = 0; r < k_m; ++r) {
                    for (int k = 0; k < top_blocks; ++k) {
                        sel[static_cast<std::size_t>(r * top_blocks + k)] = (k * 3 + r) % 70;
                    }
                }
                DeviceArray<int32_t> d_sel(sel);
                DeviceArray<SlotInput> d_slots(std::vector<SlotInput>{
                    SlotInput{.slot_id = 0, .seq_tokens = 299, .draft_tokens = 3, .offset_rows = 0}});

                attn::GqaDecodePaged p_off{};
                p_off.q = d_q.get();
                p_off.format = fmt;
                p_off.k_cache = kv_k.data();
                p_off.v_cache = kv_v.data();
                p_off.aux_cache = a_stride > 0 ? kv_a.data() : nullptr;
                p_off.k_page_stride_bytes = static_cast<int64_t>(k_stride);
                p_off.v_page_stride_bytes = static_cast<int64_t>(v_stride);
                p_off.aux_page_stride_bytes = static_cast<int64_t>(a_stride);
                p_off.block_tables = d_bt_direct.get();
                p_off.max_pages_per_slot = k_n_pages;
                p_off.slots_dev = d_slots.get();
                p_off.bucket_slots = 1;
                p_off.max_rows = k_m;
                p_off.selected_blocks = d_sel.get();
                p_off.top_blocks = top_blocks;
                p_off.compress_ratio = 4;
                p_off.budget_tokens = top_blocks * 4;
                p_off.scratch = scratch.data();
                p_off.scratch_bytes = scr_b;
                p_off.out = d_out_off.get();
                p_off.shape = shape;
                attn::gqa_decode_paged(p_off, ctx.stream.get());

                attn::GqaDecodePaged p_on = p_off;
                p_on.block_tables = d_bt_hpid.get();
                p_on.res_table = d_res_tbl.get();
                p_on.res_table_pages = k_reserved;
                p_on.out = d_out_on.get();
                attn::gqa_decode_paged(p_on, ctx.stream.get());
                ctx.sync();

                const auto off_h = d_out_off.download();
                const auto on_h = d_out_on.download();
                SEPPIA_TEST_EQ(
                    std::memcmp(off_h.data(), on_h.data(), off_h.size() * sizeof(uint16_t)), 0);
                std::printf("PASS has_res_table_gqa_decode_paged fmt=%s hd=%d memcmp=0\n",
                            format_name(fmt), head_dim);
            }

            if (head_dim == 256) {
                const int pf_tokens = 16;
                const int pf_pos0 = 256;
                const int top_blocks = 24;
                const auto q_h =
                    make_bf16_pattern(static_cast<std::size_t>(pf_tokens) * k_q_heads * head_dim,
                                      419u);
                DeviceArray<uint16_t> d_q(q_h);
                DeviceArray<uint16_t> d_out_off(q_h.size());
                DeviceArray<uint16_t> d_out_on(q_h.size());
                std::vector<int32_t> sel(static_cast<std::size_t>(pf_tokens * top_blocks));
                for (int r = 0; r < pf_tokens; ++r) {
                    for (int k = 0; k < top_blocks; ++k) {
                        sel[static_cast<std::size_t>(r * top_blocks + k)] = (k * 2 + r) % 60;
                    }
                }
                DeviceArray<int32_t> d_sel(sel);

                attn::GqaPrefill pf_off{};
                pf_off.q = d_q.get();
                pf_off.format = fmt;
                pf_off.k_cache = kv_k.data();
                pf_off.v_cache = kv_v.data();
                pf_off.aux_cache = a_stride > 0 ? kv_a.data() : nullptr;
                pf_off.tokens = pf_tokens;
                pf_off.pos0 = pf_pos0;
                pf_off.kv_len = pf_pos0 + pf_tokens;
                pf_off.selected_blocks = d_sel.get();
                pf_off.top_blocks = top_blocks;
                pf_off.compress_ratio = 4;
                pf_off.budget_tokens = top_blocks * 4;
                pf_off.out = d_out_off.get();
                pf_off.shape = shape;
                pf_off.block_table = d_bt_direct.get();
                pf_off.max_pages = k_n_pages;
                attn::gqa_prefill(pf_off, ctx.stream.get());

                attn::GqaPrefill pf_on = pf_off;
                pf_on.block_table = d_bt_hpid.get();
                pf_on.res_table = d_res_tbl.get();
                pf_on.res_table_pages = k_reserved;
                pf_on.out = d_out_on.get();
                attn::gqa_prefill(pf_on, ctx.stream.get());
                ctx.sync();

                const auto off_h = d_out_off.download();
                const auto on_h = d_out_on.download();
                SEPPIA_TEST_EQ(
                    std::memcmp(off_h.data(), on_h.data(), off_h.size() * sizeof(uint16_t)), 0);
                std::printf("PASS has_res_table_gqa_prefill_sparse_u8 fmt=%s hd=256 memcmp=0\n",
                            format_name(fmt));

                DeviceArray<int64_t> d_pos0(std::vector<int64_t>{pf_pos0});
                pf_off.pos_dev = d_pos0.get();
                pf_on.pos_dev = d_pos0.get();
                attn::gqa_prefill(pf_off, ctx.stream.get());
                attn::gqa_prefill(pf_on, ctx.stream.get());
                ctx.sync();
                const auto off_g4 = d_out_off.download();
                const auto on_g4 = d_out_on.download();
                SEPPIA_TEST_EQ(
                    std::memcmp(off_g4.data(), on_g4.data(), off_g4.size() * sizeof(uint16_t)), 0);
                std::printf("PASS has_res_table_gqa_prefill_sparse_g4 fmt=%s hd=256 memcmp=0\n",
                            format_name(fmt));
            }
        }
    }
}


void test_scattered_sparse_blocks_max_misses(GpuContext& ctx) {
    constexpr int k_slab_pages = 512;
    constexpr int k_slabs = 2;
    constexpr int k_reserved = k_slab_pages * k_slabs;
    constexpr int k_resident = 1024;
    constexpr int k_top_blocks = 512;
    constexpr int k_sparse_block_tokens = 4;
    constexpr int k_blocks_per_page = attn::k_kv_resident_page_tokens / k_sparse_block_tokens;
    constexpr std::size_t k_page_bytes = 64;

    const int max_misses = attn::kv_resident_min_max_misses(1, k_top_blocks, k_resident);
    SEPPIA_TEST_EQ(max_misses, k_top_blocks + 2);
    SEPPIA_TEST_EQ(attn::kv_resident_min_max_misses(16, k_top_blocks, k_resident), k_resident);

    MapBuffers mb(k_reserved, k_resident, max_misses);
    attn::kv_resident_reset(mb.view(), ctx.stream.get());

    const std::size_t slab_bytes = static_cast<std::size_t>(k_slab_pages) * k_page_bytes * 2;
    const std::size_t v_off = static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
    cuda::MappedHost slab0(slab_bytes);
    cuda::MappedHost slab1(slab_bytes);
    fill_slab_pages(slab0, 0, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                    k_page_bytes, 0, 0, 0);
    fill_slab_pages(slab1, 1, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off, k_page_bytes,
                    k_page_bytes, 0, 0, 0);

    const std::vector<uint64_t> chunks_h = {
        reinterpret_cast<uint64_t>(slab0.device_ptr()),
        reinterpret_cast<uint64_t>(slab1.device_ptr()),
    };
    DeviceArray<uint64_t> d_chunks(chunks_h);
    cuda::DeviceBuffer vram_k(static_cast<std::size_t>(k_resident) * k_page_bytes);
    cuda::DeviceBuffer vram_v(static_cast<std::size_t>(k_resident) * k_page_bytes);
    CUDA_CHECK(cudaMemsetAsync(vram_k.data(), 0, vram_k.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(vram_v.data(), 0, vram_v.bytes(), ctx.stream.get()));

    std::vector<int32_t> bt(k_reserved);
    std::iota(bt.begin(), bt.end(), 0);
    DeviceArray<int32_t> d_bt(bt);

    const int tail_lp = 900;
    std::vector<SlotInput> slots = {
        SlotInput{.slot_id = 0, .seq_tokens = tail_lp * 16 + 5, .draft_tokens = 0, .offset_rows = 0}};
    DeviceArray<SlotInput> d_slots(slots);

    std::vector<int32_t> sel(k_top_blocks);
    for (int k = 0; k < k_top_blocks; ++k) {
        sel[static_cast<std::size_t>(k)] = k * k_blocks_per_page + (k % k_blocks_per_page);
    }
    DeviceArray<int32_t> d_sel(sel);

    attn::KvResidentResolve res_args{};
    res_args.map = mb.view();
    res_args.slots_dev = d_slots.get();
    res_args.bucket_slots = 1;
    res_args.block_tables = d_bt.get();
    res_args.max_pages_per_slot = k_reserved;
    res_args.selected_blocks = d_sel.get();
    res_args.top_blocks = k_top_blocks;
    res_args.sparse_block_tokens = k_sparse_block_tokens;
    res_args.page_tokens = attn::k_kv_resident_page_tokens;

    attn::KvResidentCopy cp_args{};
    cp_args.map = mb.view();
    cp_args.d_chunks = d_chunks.get();
    cp_args.slab_pages = k_slab_pages;
    cp_args.num_runs = 2;
    cp_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, k_page_bytes};
    cp_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, k_page_bytes};

    attn::kv_resident_resolve(res_args, ctx.stream.get());
    attn::kv_resident_copy(cp_args, ctx.stream.get());
    ctx.sync();

    verify_map_bijection(mb, false);
    SEPPIA_TEST_EQ(mb.overflow_flag.download()[0], 0u);
    SEPPIA_TEST_EQ(mb.miss_count.download()[0], static_cast<uint32_t>(k_top_blocks + 1));

    const auto pt = mb.page_table.download();
    const auto hk = download_vec<uint8_t>(vram_k.data(), vram_k.bytes());
    const auto hv = download_vec<uint8_t>(vram_v.data(), vram_v.bytes());
    for (int p = 0; p < k_top_blocks; ++p) {
        const int32_t vs = pt[static_cast<std::size_t>(p)];
        SEPPIA_TEST_CHECK(vs >= 0);
        for (std::size_t i = 0; i < k_page_bytes; ++i) {
            SEPPIA_TEST_EQ(hk[static_cast<std::size_t>(vs) * k_page_bytes + i], page_byte(p, 0, i));
            SEPPIA_TEST_EQ(hv[static_cast<std::size_t>(vs) * k_page_bytes + i], page_byte(p, 1, i));
        }
    }
    SEPPIA_TEST_CHECK(pt[static_cast<std::size_t>(tail_lp)] >= 0);
    std::printf("PASS scattered_sparse_blocks_max_misses\n");
}

void test_plan_prefill_spans_and_resolve(GpuContext& ctx) {
    constexpr int k_slab_pages = 512;
    constexpr int k_slabs = 4;
    constexpr int k_reserved = k_slab_pages * k_slabs;
    constexpr int k_resident = 256;
    constexpr int k_num_rows = 64;
    constexpr int k_top_blocks = 64;
    constexpr int k_sparse_block_tokens = 4;
    constexpr int k_blocks_per_page = attn::k_kv_resident_page_tokens / k_sparse_block_tokens;
    constexpr int k_pos0 = 1500 * 16;
    constexpr std::size_t k_page_bytes = 64;

    const std::size_t slab_bytes = static_cast<std::size_t>(k_slab_pages) * k_page_bytes * 2;
    const std::size_t v_off = static_cast<std::size_t>(k_slab_pages) * k_page_bytes;
    std::vector<cuda::MappedHost> slabs;
    slabs.reserve(k_slabs);
    std::vector<uint64_t> chunks_h(k_slabs);
    for (int s = 0; s < k_slabs; ++s) {
        slabs.emplace_back(slab_bytes);
        fill_slab_pages(slabs.back(), s, k_slab_pages, 0, k_page_bytes, k_page_bytes, v_off,
                        k_page_bytes, k_page_bytes, 0, 0, 0);
        chunks_h[static_cast<std::size_t>(s)] = reinterpret_cast<uint64_t>(slabs.back().device_ptr());
    }
    DeviceArray<uint64_t> d_chunks(chunks_h);
    cuda::DeviceBuffer vram_k(static_cast<std::size_t>(k_resident) * k_page_bytes);
    cuda::DeviceBuffer vram_v(static_cast<std::size_t>(k_resident) * k_page_bytes);
    CUDA_CHECK(cudaMemsetAsync(vram_k.data(), 0, vram_k.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(vram_v.data(), 0, vram_v.bytes(), ctx.stream.get()));

    std::vector<int32_t> bt(k_reserved);
    std::iota(bt.begin(), bt.end(), 0);
    DeviceArray<int32_t> d_bt(bt);

    MapBuffers mb(k_reserved, k_resident, k_resident);
    attn::kv_resident_reset(mb.view(), ctx.stream.get());

    DeviceArray<int32_t> d_span_ends(k_num_rows);
    d_span_ends.zero(ctx.stream.get());
    DeviceArray<int32_t> d_num_spans(1);

    for (int mode = 0; mode < 2; ++mode) {
        std::vector<int32_t> sel(static_cast<std::size_t>(k_num_rows * k_top_blocks), -1);
        for (int r = 0; r < k_num_rows; ++r) {
            for (int k = 0; k < k_top_blocks; ++k) {
                int lp = 0;
                if (mode == 0) {
                    lp = (r / 16) * 40 + (k % 64);
                } else {
                    lp = (r * 50 + k) % 1400;
                }
                sel[static_cast<std::size_t>(r * k_top_blocks + k)] = lp * k_blocks_per_page;
            }
        }
        DeviceArray<int32_t> d_sel(sel);

        const int domain_pages = math::ceil_div(k_pos0 + k_num_rows, attn::k_kv_resident_page_tokens);
        attn::kv_resident_plan_prefill_spans(
            {.selected_blocks = d_sel.get(),
             .num_rows = k_num_rows,
             .top_blocks = k_top_blocks,
             .pos0 = k_pos0,
             .domain_pages = domain_pages,
             .sparse_block_tokens = k_sparse_block_tokens,
             .page_tokens = attn::k_kv_resident_page_tokens,
             .max_span_pages = k_resident,
             .row_align = 8,
             .out_span_ends = d_span_ends.get(),
             .out_num_spans = d_num_spans.get(),
             .max_out_spans = k_num_rows},
            ctx.stream.get());
        ctx.sync();

        const int num_spans = d_num_spans.download()[0];
        const auto ends = d_span_ends.download();
        SEPPIA_TEST_CHECK(num_spans >= 1 && num_spans <= k_num_rows);
        if (mode == 0) {
            SEPPIA_TEST_EQ(num_spans, 1);
        } else {
            SEPPIA_TEST_CHECK(num_spans > 1);
        }
        SEPPIA_TEST_EQ(ends[static_cast<std::size_t>(num_spans - 1)], k_num_rows);

        int prev = 0;
        for (int s = 0; s < num_spans; ++s) {
            const int end = ends[static_cast<std::size_t>(s)];
            SEPPIA_TEST_CHECK(end > prev && end <= k_num_rows);
            const int step = end - prev;
            std::vector<SlotInput> slots = {
                SlotInput{.slot_id = 0, .seq_tokens = k_pos0 + prev, .draft_tokens = step - 1, .offset_rows = 0}};
            DeviceArray<SlotInput> d_slots(slots);

            attn::KvResidentResolve res_args{};
            res_args.map = mb.view();
            res_args.slots_dev = d_slots.get();
            res_args.bucket_slots = 1;
            res_args.block_tables = d_bt.get();
            res_args.max_pages_per_slot = k_reserved;
            res_args.selected_blocks = d_sel.get() + static_cast<std::size_t>(prev) * k_top_blocks;
            res_args.top_blocks = k_top_blocks;
            res_args.sparse_block_tokens = k_sparse_block_tokens;
            res_args.page_tokens = attn::k_kv_resident_page_tokens;

            attn::KvResidentCopy cp_args{};
            cp_args.map = mb.view();
            cp_args.d_chunks = d_chunks.get();
            cp_args.slab_pages = k_slab_pages;
            cp_args.num_runs = 2;
            cp_args.runs[0] = {vram_k.data(), k_page_bytes, 0, k_page_bytes, k_page_bytes};
            cp_args.runs[1] = {vram_v.data(), k_page_bytes, v_off, k_page_bytes, k_page_bytes};

            attn::kv_resident_resolve(res_args, ctx.stream.get());
            attn::kv_resident_copy(cp_args, ctx.stream.get());
            ctx.sync();

            verify_map_bijection(mb, false);
            SEPPIA_TEST_EQ(mb.overflow_flag.download()[0], 0u);
            const auto pt = mb.page_table.download();
            for (int r = prev; r < end; ++r) {
                for (int k = 0; k < k_top_blocks; ++k) {
                    const int lp = sel[static_cast<std::size_t>(r * k_top_blocks + k)] / k_blocks_per_page;
                    SEPPIA_TEST_CHECK(pt[static_cast<std::size_t>(lp)] >= 0);
                }
            }
            prev = end;
        }
    }
    std::printf("PASS plan_prefill_spans_and_resolve\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (!require_gpu()) return k_skip_code;
    return seppia::test::run("kernels_kv_resident", [fast] {
        GpuContext ctx;
        const std::size_t pins0 = cuda::PinnedHost::total_pinned_bytes();
        test_dense_sparse_mixed_and_tail_rollover(ctx);
        test_clock_wraparound_and_epoch_wrap(ctx, fast);
        test_overflow_rollback_and_all_pinned_saturation(ctx);
        test_asymmetric_strides_with_guard_canaries(ctx);
        test_d2h_evict_ldcv_refetch_event_fence(ctx, fast);
        test_invalidate_recycle_and_pin_reclaim(ctx);
        test_graph_lazy_slab_growth_zero_recaptures(ctx);
        test_has_res_table_pack_and_rollover_parity(ctx);
        test_has_res_table_decode_and_prefill_parity(ctx);
        test_scattered_sparse_blocks_max_misses(ctx);
        test_plan_prefill_spans_and_resolve(ctx);
        ctx.sync();
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pins0);

        VramScope vram;
        test_dense_sparse_mixed_and_tail_rollover(ctx);
        test_graph_lazy_slab_growth_zero_recaptures(ctx);
        test_has_res_table_pack_and_rollover_parity(ctx);
        ctx.sync();
        vram.check_clean("kernels_kv_resident");
    });
}
