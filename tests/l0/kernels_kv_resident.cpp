#include "core/graph.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/stream.h"
#include "gpu_support.h"
#include "kernels/attn/kv_resident.h"
#include "kernels/common/slot_input.h"
#include "test_gpu_utils.h"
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

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return k_skip_code;
    return seppia::test::run("kernels_kv_resident", [fast] {
        GpuContext ctx;
        VramScope vram;
        test_dense_sparse_mixed_and_tail_rollover(ctx);
        test_clock_wraparound_and_epoch_wrap(ctx, fast);
        test_overflow_rollback_and_all_pinned_saturation(ctx);
        test_asymmetric_strides_with_guard_canaries(ctx);
        test_d2h_evict_ldcv_refetch_event_fence(ctx, fast);
        test_invalidate_recycle_and_pin_reclaim(ctx);
        test_graph_lazy_slab_growth_zero_recaptures(ctx);
        ctx.sync();
        vram.check_clean("kernels_kv_resident");
    });
}
