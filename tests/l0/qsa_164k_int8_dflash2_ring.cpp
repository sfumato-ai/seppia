#include "dflash2_oracle.h"
#include "gguf_writer.h"
#include "l0_harness.h"

#include "core/cuda_check.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "models/common/dflash2.h"
#include "models/common/dflash2/kernels.h"
#include "models/common/hybrid.h"
#include "models/qwen4/internal.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;
namespace df2 = seppia::dflash2;
namespace hybrid = seppia::models::hybrid_ops;
namespace q4 = seppia::models::qwen4;

constexpr int k_qsa_r = attn::k_qsa_compress_ratio;
constexpr int k_qsa_d = attn::k_qsa_head_dim;
constexpr int k_qsa_hq = 4;
constexpr int k_page_toks = attn::k_kv_page_tokens;
constexpr int k_blocks_per_page = k_page_toks / k_qsa_r;
constexpr int k_ctx_164k = 167936;
constexpr int k_pages_164k = k_ctx_164k / k_page_toks;
constexpr int k_blocks_164k = k_ctx_164k / k_qsa_r;

const __nv_bfloat16* bf16_c(const DeviceArray<uint16_t>& a) noexcept {
    return reinterpret_cast<const __nv_bfloat16*>(a.get());
}

__nv_bfloat16* bf16_m(DeviceArray<uint16_t>& a) noexcept {
    return reinterpret_cast<__nv_bfloat16*>(a.get());
}

struct RemappedPageTable {
    std::vector<int32_t> logical_to_phys;
    int next_phys = 1;
    int phys_cap = 0;

    RemappedPageTable(int max_logical_pages, int phys_capacity)
        : logical_to_phys(static_cast<std::size_t>(max_logical_pages), 0),
          phys_cap(phys_capacity) {}

    int32_t map_logical_page(int lp) {
        SEPPIA_TEST_CHECK(lp >= 0 && lp < static_cast<int>(logical_to_phys.size()));
        int32_t& slot = logical_to_phys[static_cast<std::size_t>(lp)];
        if (slot == 0) {
            SEPPIA_TEST_CHECK(next_phys < phys_cap);
            slot = next_phys++;
        }
        return slot;
    }

    void map_token_range(int pos0, int tokens) {
        const int lp0 = pos0 / k_page_toks;
        const int lp1 = (pos0 + tokens - 1) / k_page_toks;
        for (int lp = lp0; lp <= lp1; ++lp) (void)map_logical_page(lp);
    }

    void map_block(int block_idx) { (void)map_logical_page(block_idx / k_blocks_per_page); }

    int64_t phys_block(int block_idx) const {
        const int lp = block_idx / k_blocks_per_page;
        const int pp = logical_to_phys[static_cast<std::size_t>(lp)];
        return static_cast<int64_t>(pp) * k_blocks_per_page + (block_idx % k_blocks_per_page);
    }
};

std::vector<double> sparse_gqa_oracle_row(
    const float* q_row, const std::unordered_map<int, std::vector<float>>& k_toks,
    const std::unordered_map<int, std::vector<float>>& v_toks, const attn::GqaShape& shape,
    std::span<const int> visible_positions) {
    const int q_heads = shape.q_heads;
    const int kv_heads = shape.kv_heads;
    const int hd = shape.head_dim;
    const int gqa = shape.gqa();
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    const std::vector<float> zero_kv(static_cast<std::size_t>(kv_heads) * hd, 0.0f);

    std::vector<double> out(static_cast<std::size_t>(q_heads) * hd, 0.0);
    std::vector<double> scores(visible_positions.size(), 0.0);

    for (int hq = 0; hq < q_heads; ++hq) {
        const int hk = hq / gqa;
        const float* qp = q_row + static_cast<std::size_t>(hq) * hd;
        double max_s = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < visible_positions.size(); ++i) {
            const auto it = k_toks.find(visible_positions[i]);
            const float* kp = (it != k_toks.end() ? it->second.data() : zero_kv.data()) +
                              static_cast<std::size_t>(hk) * hd;
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
            const double sc = dot * scale;
            scores[i] = sc;
            max_s = std::max(max_s, sc);
        }
        double sum_e = 0.0;
        for (double& s : scores) {
            s = std::exp(s - max_s);
            sum_e += s;
        }
        const double inv_l = sum_e > 0.0 ? (1.0 / sum_e) : 0.0;
        double* op = out.data() + static_cast<std::size_t>(hq) * hd;
        for (std::size_t i = 0; i < visible_positions.size(); ++i) {
            const auto it = v_toks.find(visible_positions[i]);
            const float* vp = (it != v_toks.end() ? it->second.data() : zero_kv.data()) +
                              static_cast<std::size_t>(hk) * hd;
            const double w = scores[i] * inv_l;
            for (int d = 0; d < hd; ++d) op[d] += w * static_cast<double>(vp[d]);
        }
    }
    return out;
}

void assert_finite_bf16(std::span<const float> vals) {
    for (float v : vals) SEPPIA_TEST_CHECK(std::isfinite(v));
}

void test_qsa_164k_wide_and_tree_select_fused_aux_poisoned(const GpuContext& gpu) {
    constexpr int k_top_blocks = 512;
    constexpr int k_budget = k_top_blocks * k_qsa_r;
    constexpr int k_phys_pages = 768;
    constexpr uint8_t k_fp8_one = 0x38u;
    constexpr uint8_t k_fp8_big = 0x7Eu;

    RemappedPageTable pt(k_pages_164k, k_phys_pages);

    const std::array<int, 3> test_positions = {156000, 163840, 167872};
    const std::array<int, 7> landmark_blocks = {16, 8191, 8192, 16384, 32256, 32768, 38990};

    std::vector<int> planted;
    planted.reserve(k_top_blocks);
    for (int b : landmark_blocks) planted.push_back(b);
    for (int b = 40; static_cast<int>(planted.size()) < k_top_blocks; b += 76) {
        if (b >= 38990) break;
        if (std::find(planted.begin(), planted.end(), b) == planted.end()) planted.push_back(b);
    }
    for (int b = 200; static_cast<int>(planted.size()) < k_top_blocks; ++b) {
        if (std::find(planted.begin(), planted.end(), b) == planted.end()) planted.push_back(b);
    }
    std::sort(planted.begin(), planted.end());
    SEPPIA_TEST_EQ(static_cast<int>(planted.size()), k_top_blocks);

    for (int b : planted) pt.map_block(b);
    const std::array<int, 3> future_trap_blocks = {156000 / k_qsa_r, 163840 / k_qsa_r,
                                                   167872 / k_qsa_r};
    for (int fb : future_trap_blocks) pt.map_block(fb);

    std::vector<uint8_t> pool_h(
        static_cast<std::size_t>(k_phys_pages) * k_blocks_per_page * k_qsa_d, 0u);
    for (int b : planted) {
        pool_h[static_cast<std::size_t>(pt.phys_block(b)) * k_qsa_d + 0] = k_fp8_one;
    }

    DeviceArray<uint8_t> d_pool(pool_h);
    DeviceArray<int32_t> d_bt(pt.logical_to_phys);

    constexpr int k_max_m = 64;
    std::vector<float> q_h(static_cast<std::size_t>(k_max_m) * k_qsa_hq * k_qsa_d, 0.0f);
    for (int r = 0; r < k_max_m; ++r) {
        for (int h = 0; h < k_qsa_hq; ++h) {
            q_h[(static_cast<std::size_t>(r) * k_qsa_hq + h) * k_qsa_d + 0] = 1.0f;
        }
    }
    DeviceArray<uint16_t> d_q(to_bf16(q_h));
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_max_m) * k_top_blocks);
    DeviceArray<int32_t> d_cnt(k_max_m);
    const std::size_t ws_bytes = attn::qsa_index_select_scratch_bytes(k_max_m, k_blocks_164k);
    DeviceArray<uint8_t> d_ws(ws_bytes);

    for (const int pos0 : test_positions) {
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(pos0)});
        const int trap_block = pos0 / k_qsa_r;
        const std::size_t trap_off = static_cast<std::size_t>(pt.phys_block(trap_block)) * k_qsa_d;
        const uint8_t trap_on = k_fp8_big;
        const uint8_t trap_off_byte = 0u;
        CUDA_CHECK(cudaMemcpy(d_pool.get() + trap_off, &trap_on, 1, cudaMemcpyHostToDevice));

        for (const int m : {1, 16, 32, 48, 64}) {
            for (const bool tree_mode : {false, true}) {
                d_ws.poison(0xFFu, gpu.stream.get());
                d_sel.poison(0xFFu, gpu.stream.get());
                d_cnt.poison(0xFFu, gpu.stream.get());

                attn::QsaIndexSelect args{};
                args.q_idx = d_q.get();
                args.k_pool_fp8 = d_pool.get();
                args.m = m;
                args.q_heads = k_qsa_hq;
                args.head_dim = k_qsa_d;
                args.compress_ratio = k_qsa_r;
                args.budget_tokens = k_budget;
                args.pos0 = 0;
                args.pos_dev = d_pos.get();
                args.max_blocks = k_blocks_164k;
                args.scratch = d_ws.get();
                args.scratch_bytes = ws_bytes;
                args.selected_blocks = d_sel.get();
                args.selected_counts = d_cnt.get();
                args.tree_mode = tree_mode;
                args.sort_output = false;
                args.block_table = d_bt.get();
                args.max_pages = k_pages_164k;

                attn::qsa_index_select(args, gpu.stream.get());
                gpu.sync();

                const auto sel_h = d_sel.download();
                const auto cnt_h = d_cnt.download();
                for (int r = 0; r < m; ++r) {
                    SEPPIA_TEST_EQ(cnt_h[static_cast<std::size_t>(r)], k_top_blocks);
                    const int n_vis = (tree_mode ? pos0 : (pos0 + r + 1)) / k_qsa_r;
                    std::vector<int32_t> row(
                        sel_h.begin() + static_cast<std::ptrdiff_t>(r) * k_top_blocks,
                        sel_h.begin() + static_cast<std::ptrdiff_t>(r + 1) * k_top_blocks);
                    for (int32_t blk : row) {
                        SEPPIA_TEST_CHECK(blk >= 0 && blk < n_vis);
                        if (tree_mode) SEPPIA_TEST_CHECK(blk != trap_block);
                    }
                    std::sort(row.begin(), row.end());
                    const bool sees_trap = !tree_mode && (r + 1 >= k_qsa_r);
                    if (!sees_trap) {
                        for (int i = 0; i < k_top_blocks; ++i) {
                            SEPPIA_TEST_EQ(row[static_cast<std::size_t>(i)],
                                           planted[static_cast<std::size_t>(i)]);
                        }
                    } else {
                        SEPPIA_TEST_CHECK(std::binary_search(row.begin(), row.end(), trap_block));
                    }
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_pool.get() + trap_off, &trap_off_byte, 1, cudaMemcpyHostToDevice));
    }
    std::printf("  qsa_164k_wide_and_tree_select_fused_aux_poisoned: PASS\n");
}

void test_qsa_164k_paged_kv_formats_direct_store_and_decode(const GpuContext& gpu) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_hd = 256;
    constexpr int k_rot = 64;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 10000000.0f;
    constexpr int k_top_blocks = 32;
    constexpr int k_budget = k_top_blocks * k_qsa_r;
    constexpr int k_phys_pages = 256;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_hd};

    Rng rng(0x53400001ULL);
    RemappedPageTable pt(k_pages_164k, k_phys_pages);

    const std::array<int, 6> anchor_windows = {0, 32760, 65528, 131064, 155992, 163832};
    constexpr int k_win_toks = 16;
    for (int base : anchor_windows) pt.map_token_range(base, k_win_toks);

    constexpr int k_decode_pos = 167872;
    constexpr int k_tree_m = 32;
    pt.map_token_range(k_decode_pos - 4, k_tree_m + 8);

    std::vector<int32_t> sel_blocks_vec;
    sel_blocks_vec.reserve(k_top_blocks);
    for (int base : anchor_windows) {
        const int b0 = base / k_qsa_r;
        for (int j = 0; j < 4 && static_cast<int>(sel_blocks_vec.size()) < k_top_blocks; ++j) {
            sel_blocks_vec.push_back(b0 + j);
        }
    }
    for (int b = 4; static_cast<int>(sel_blocks_vec.size()) < k_top_blocks; ++b) {
        if (std::find(sel_blocks_vec.begin(), sel_blocks_vec.end(), b) == sel_blocks_vec.end()) {
            pt.map_block(b);
            sel_blocks_vec.push_back(b);
        }
    }
    std::sort(sel_blocks_vec.begin(), sel_blocks_vec.end());
    SEPPIA_TEST_EQ(static_cast<int>(sel_blocks_vec.size()), k_top_blocks);

    DeviceArray<int32_t> d_bt(pt.logical_to_phys);

    const auto h_qw = randn(rng, k_hd, 0.2, 1.0);
    const auto h_kw = randn(rng, k_hd, 0.2, 1.0);
    DeviceArray<float> d_qw(h_qw), d_kw(h_kw);

    for (const kv::Format fmt :
         {kv::Format::int8, kv::Format::bf16, kv::Format::fp8, kv::Format::seal4}) {
        const bool is_seal = kv::is_sealed(fmt);
        const std::size_t k_pb = attn::gqa_k_bytes(fmt, k_page_toks, k_kv_heads, k_hd);
        const std::size_t v_pb = attn::gqa_v_bytes(fmt, k_page_toks, k_kv_heads, k_hd);
        const std::size_t a_pb = attn::gqa_aux_bytes(fmt, k_page_toks, k_kv_heads, k_hd);

        DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(k_phys_pages) * k_pb);
        DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(k_phys_pages) * v_pb);
        DeviceArray<uint8_t> d_ac(std::max<std::size_t>(16, static_cast<std::size_t>(k_phys_pages) * a_pb));
        DeviceArray<uint8_t> d_ksink(is_seal ? attn::gqa_seal_sink_bytes(k_kv_heads, k_hd) : 16);
        DeviceArray<uint8_t> d_vsink(is_seal ? attn::gqa_seal_sink_bytes(k_kv_heads, k_hd) : 16);
        DeviceArray<uint8_t> d_kwin(is_seal ? attn::gqa_seal_win_bytes(k_kv_heads, k_hd) : 16);
        DeviceArray<uint8_t> d_vwin(is_seal ? attn::gqa_seal_win_bytes(k_kv_heads, k_hd) : 16);

        if (is_seal) {
            constexpr int k_seal_toks = 512;
            constexpr int k_seal_pos0 = 163840 - 384;
            RemappedPageTable seal_pt(k_pages_164k, 128);
            seal_pt.map_token_range(0, k_page_toks);
            seal_pt.map_token_range(k_seal_pos0, k_seal_toks);
            DeviceArray<int32_t> d_seal_bt(seal_pt.logical_to_phys);

            const auto k_f = randn_bf16(rng, static_cast<std::size_t>(k_seal_toks) * k_kv_heads * k_hd, 0.35);
            const auto v_f = randn_bf16(rng, static_cast<std::size_t>(k_seal_toks) * k_kv_heads * k_hd, 0.35);
            DeviceArray<uint16_t> d_k(to_bf16(k_f)), d_v(to_bf16(v_f));

            attn::GqaPackKvPaged pk{};
            pk.format = fmt;
            pk.k = d_k.get();
            pk.v = d_v.get();
            pk.tokens = k_seal_toks;
            pk.pos0 = k_seal_pos0;
            pk.block_table = d_seal_bt.get();
            pk.max_pages = k_pages_164k;
            pk.k_cache = d_kc.get();
            pk.v_cache = d_vc.get();
            pk.aux_cache = d_ac.get();
            pk.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            pk.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            pk.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            pk.k_sink = d_ksink.get();
            pk.v_sink = d_vsink.get();
            pk.k_win = d_kwin.get();
            pk.v_win = d_vwin.get();
            pk.shape = shape;
            attn::gqa_pack_kv_paged(pk, gpu.stream.get());

            const auto q_f = randn_bf16(rng, static_cast<std::size_t>(k_q_heads) * k_hd, 0.35);
            DeviceArray<uint16_t> d_q(to_bf16(q_f)), d_out(static_cast<std::size_t>(k_q_heads) * k_hd);
            std::vector<int32_t> seal_sel;
            for (int b = k_seal_pos0 / k_qsa_r; b < (k_seal_pos0 + 128) / k_qsa_r; ++b) {
                seal_sel.push_back(b);
            }
            DeviceArray<int32_t> d_seal_sel(seal_sel);
            const std::size_t dec_ws_b = attn::gqa_decode_paged_scratch_bytes(1, shape);
            DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
            const std::vector<kernels::SlotInput> h_slots = {{
                .slot_id = 0,
                .token_id = 0,
                .seq_tokens = k_seal_pos0 + k_seal_toks - 1,
                .draft_tokens = 0,
                .offset_rows = 0,
            }};
            DeviceArray<kernels::SlotInput> d_slots(h_slots);
            attn::GqaDecodePaged dec{};
            dec.q = d_q.get();
            dec.format = fmt;
            dec.k_cache = d_kc.get();
            dec.v_cache = d_vc.get();
            dec.aux_cache = d_ac.get();
            dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            dec.k_sink_base = d_ksink.get();
            dec.v_sink_base = d_vsink.get();
            dec.sink_slot_stride_bytes = static_cast<int64_t>(d_ksink.bytes());
            dec.k_win_base = d_kwin.get();
            dec.v_win_base = d_vwin.get();
            dec.win_slot_stride_bytes = static_cast<int64_t>(d_kwin.bytes());
            dec.block_tables = d_seal_bt.get();
            dec.max_pages_per_slot = k_pages_164k;
            dec.slots_dev = d_slots.get();
            dec.bucket_slots = 1;
            dec.max_rows = 1;
            dec.selected_blocks = d_seal_sel.get();
            dec.top_blocks = static_cast<int>(seal_sel.size());
            dec.compress_ratio = k_qsa_r;
            dec.budget_tokens = static_cast<int>(seal_sel.size()) * k_qsa_r;
            dec.scratch = d_dec_ws.get();
            dec.scratch_bytes = dec_ws_b;
            dec.out = d_out.get();
            dec.shape = shape;
            dec.sms = gpu.facts.sms;
            SEPPIA_TEST_CHECK(!attn::gqa_decode_paged(dec, gpu.stream.get()));
            gpu.sync();
            assert_finite_bf16(bf16_download(d_out));
            continue;
        }

        std::unordered_map<int, std::vector<float>> k_oracle;
        std::unordered_map<int, std::vector<float>> v_oracle;

        for (int base : anchor_windows) {
            auto k_f = randn_bf16(rng, static_cast<std::size_t>(k_win_toks) * k_kv_heads * k_hd, 0.35);
            auto v_f = randn_bf16(rng, static_cast<std::size_t>(k_win_toks) * k_kv_heads * k_hd, 0.35);
            if (fmt == kv::Format::int8) {
                for (int t = 0; t < k_win_toks; ++t) {
                    const std::size_t off = static_cast<std::size_t>(t) * k_kv_heads * k_hd;
                    k_f[off + static_cast<std::size_t>((base + t * 13) % k_hd)] =
                        (t & 1) ? -400.0f : 400.0f;
                    v_f[off + static_cast<std::size_t>((base + t * 17) % k_hd)] =
                        (t & 1) ? 400.0f : -400.0f;
                }
            }
            for (int t = 0; t < k_win_toks; ++t) {
                const std::size_t off = static_cast<std::size_t>(t) * k_kv_heads * k_hd;
                k_oracle[base + t] = std::vector<float>(k_f.begin() + static_cast<std::ptrdiff_t>(off),
                                                        k_f.begin() + static_cast<std::ptrdiff_t>(off + k_kv_heads * k_hd));
                v_oracle[base + t] = std::vector<float>(v_f.begin() + static_cast<std::ptrdiff_t>(off),
                                                        v_f.begin() + static_cast<std::ptrdiff_t>(off + k_kv_heads * k_hd));
            }
            DeviceArray<uint16_t> d_k(to_bf16(k_f)), d_v(to_bf16(v_f));
            attn::GqaPackKvPaged pk{};
            pk.format = fmt;
            pk.k = d_k.get();
            pk.v = d_v.get();
            pk.tokens = k_win_toks;
            pk.pos0 = base;
            pk.block_table = d_bt.get();
            pk.max_pages = k_pages_164k;
            pk.k_cache = d_kc.get();
            pk.v_cache = d_vc.get();
            pk.aux_cache = a_pb > 0 ? d_ac.get() : nullptr;
            pk.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            pk.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            pk.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            pk.shape = shape;
            attn::gqa_pack_kv_paged(pk, gpu.stream.get());
        }

        const auto qg_dir = randn_bf16(rng, static_cast<std::size_t>(k_tree_m) * k_q_heads * 2 * k_hd, 0.35);
        auto k_dir = randn_bf16(rng, static_cast<std::size_t>(k_tree_m) * k_kv_heads * k_hd, 0.35);
        auto v_dir = randn_bf16(rng, static_cast<std::size_t>(k_tree_m) * k_kv_heads * k_hd, 0.35);
        if (fmt == kv::Format::int8) {
            for (int t = 0; t < k_tree_m; ++t) {
                const std::size_t off = static_cast<std::size_t>(t) * k_kv_heads * k_hd;
                k_dir[off + static_cast<std::size_t>((t * 19) % k_hd)] = (t & 1) ? -500.0f : 500.0f;
                v_dir[off + static_cast<std::size_t>((t * 23) % k_hd)] = (t & 1) ? 500.0f : -500.0f;
            }
        }
        DeviceArray<uint16_t> d_qg(to_bf16(qg_dir)), d_k_in(to_bf16(k_dir)), d_v_in(to_bf16(v_dir));
        DeviceArray<uint16_t> d_q_ref(static_cast<std::size_t>(k_tree_m) * k_q_heads * k_hd);
        DeviceArray<uint16_t> d_k_ref(static_cast<std::size_t>(k_tree_m) * k_kv_heads * k_hd);
        DeviceArray<uint16_t> d_v_ref(static_cast<std::size_t>(k_tree_m) * k_kv_heads * k_hd);
        DeviceArray<uint16_t> d_q_dir(static_cast<std::size_t>(k_tree_m) * k_q_heads * k_hd);
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(k_decode_pos)});

        DeviceArray<uint8_t> d_kc_dir(d_kc.download());
        DeviceArray<uint8_t> d_vc_dir(d_vc.download());
        DeviceArray<uint8_t> d_ac_dir(d_ac.download());

        hybrid::qsa_qkv_prep_bf16(bf16_c(d_qg), k_q_heads * 2 * k_hd, bf16_c(d_k_in),
                                  k_kv_heads * k_hd, bf16_c(d_v_in), k_kv_heads * k_hd, d_qw.get(),
                                  d_kw.get(), bf16_m(d_q_ref), bf16_m(d_k_ref), bf16_m(d_v_ref),
                                  k_tree_m, k_q_heads, k_kv_heads, k_hd, k_rot, k_eps, k_theta, 0,
                                  d_pos.get(), true, gpu.stream.get());
        attn::GqaPackKvPaged pk_tail{};
        pk_tail.format = fmt;
        pk_tail.k = d_k_ref.get();
        pk_tail.v = d_v_ref.get();
        pk_tail.tokens = k_tree_m;
        pk_tail.pos0 = k_decode_pos;
        pk_tail.block_table = d_bt.get();
        pk_tail.max_pages = k_pages_164k;
        pk_tail.k_cache = d_kc.get();
        pk_tail.v_cache = d_vc.get();
        pk_tail.aux_cache = a_pb > 0 ? d_ac.get() : nullptr;
        pk_tail.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        pk_tail.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        pk_tail.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        pk_tail.shape = shape;
        attn::gqa_pack_kv_paged(pk_tail, gpu.stream.get());

        hybrid::QsaDirectKvStore dir_store{};
        dir_store.k_cache = d_kc_dir.get();
        dir_store.v_cache = d_vc_dir.get();
        dir_store.aux_cache = a_pb > 0 ? d_ac_dir.get() : nullptr;
        dir_store.kv_fmt = fmt;
        dir_store.kv_pos_dev = d_pos.get();
        dir_store.block_tables = d_bt.get();
        dir_store.max_pages_per_slot = k_pages_164k;
        dir_store.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        dir_store.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        dir_store.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        hybrid::qsa_qkv_prep_bf16(bf16_c(d_qg), k_q_heads * 2 * k_hd, bf16_c(d_k_in),
                                  k_kv_heads * k_hd, bf16_c(d_v_in), k_kv_heads * k_hd, d_qw.get(),
                                  d_kw.get(), bf16_m(d_q_dir), nullptr, nullptr, k_tree_m,
                                  k_q_heads, k_kv_heads, k_hd, k_rot, k_eps, k_theta, 0,
                                  d_pos.get(), true, gpu.stream.get(), nullptr, &dir_store);
        gpu.sync();

        SEPPIA_TEST_CHECK(d_q_dir.download() == d_q_ref.download());
        SEPPIA_TEST_CHECK(d_kc_dir.download() == d_kc.download());
        SEPPIA_TEST_CHECK(d_vc_dir.download() == d_vc.download());
        if (a_pb > 0) SEPPIA_TEST_CHECK(d_ac_dir.download() == d_ac.download());

        const auto q_ref_f = bf16_download(d_q_ref);
        const auto k_ref_f = bf16_download(d_k_ref);
        const auto v_ref_f = bf16_download(d_v_ref);
        for (int t = 0; t < k_tree_m; ++t) {
            const std::size_t off = static_cast<std::size_t>(t) * k_kv_heads * k_hd;
            k_oracle[k_decode_pos + t] = std::vector<float>(
                k_ref_f.begin() + static_cast<std::ptrdiff_t>(off),
                k_ref_f.begin() + static_cast<std::ptrdiff_t>(off + k_kv_heads * k_hd));
            v_oracle[k_decode_pos + t] = std::vector<float>(
                v_ref_f.begin() + static_cast<std::ptrdiff_t>(off),
                v_ref_f.begin() + static_cast<std::ptrdiff_t>(off + k_kv_heads * k_hd));
        }

        std::vector<int32_t> sel_mat(static_cast<std::size_t>(k_tree_m) * k_top_blocks);
        for (int r = 0; r < k_tree_m; ++r) {
            std::copy(sel_blocks_vec.begin(), sel_blocks_vec.end(),
                      sel_mat.begin() + static_cast<std::ptrdiff_t>(r) * k_top_blocks);
        }
        DeviceArray<int32_t> d_sel_mat(sel_mat);

        std::vector<uint64_t> tree_mask(k_tree_m, 0ULL);
        for (int r = 0; r < k_tree_m; ++r) {
            if (r == 0) {
                tree_mask[0] = 1ULL;
            } else {
                const int parent = (r - 1) / 2;
                tree_mask[static_cast<std::size_t>(r)] =
                    tree_mask[static_cast<std::size_t>(parent)] | (1ULL << r);
            }
        }
        DeviceArray<uint64_t> d_tree_mask(tree_mask);

        const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_tree_m, shape);
        DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_tree_m) * k_q_heads * k_hd);

        attn::GqaDecode dec{};
        dec.q = d_q_ref.get();
        dec.m = k_tree_m;
        dec.format = fmt;
        dec.k_cache = d_kc.get();
        dec.v_cache = d_vc.get();
        dec.aux_cache = a_pb > 0 ? d_ac.get() : nullptr;
        dec.pos0 = 0;
        dec.pos_dev = d_pos.get();
        dec.max_ctx_tokens = k_ctx_164k;
        dec.selected_blocks = d_sel_mat.get();
        dec.top_blocks = k_top_blocks;
        dec.compress_ratio = k_qsa_r;
        dec.budget_tokens = k_budget;
        dec.scratch = d_dec_ws.get();
        dec.scratch_bytes = dec_ws_b;
        dec.out = d_out.get();
        dec.tree_attn_mask = d_tree_mask.get();
        dec.block_table = d_bt.get();
        dec.max_pages = k_pages_164k;
        dec.shape = shape;
        dec.sms = gpu.facts.sms;
        SEPPIA_TEST_CHECK(!attn::gqa_decode(dec, gpu.stream.get()));
        gpu.sync();

        const auto got_all = bf16_download(d_out);
        assert_finite_bf16(got_all);

        for (const int r : {0, 1, 15, 31}) {
            std::vector<int> vis;
            vis.reserve(static_cast<std::size_t>(k_top_blocks) * k_qsa_r + k_tree_m);
            for (int b : sel_blocks_vec) {
                for (int rem = 0; rem < k_qsa_r; ++rem) vis.push_back(b * k_qsa_r + rem);
            }
            for (int anc = 0; anc < k_tree_m; ++anc) {
                if ((tree_mask[static_cast<std::size_t>(r)] >> anc) & 1ULL) {
                    vis.push_back(k_decode_pos + anc);
                }
            }
            const auto ref_row = sparse_gqa_oracle_row(
                q_ref_f.data() + static_cast<std::size_t>(r) * k_q_heads * k_hd, k_oracle,
                v_oracle, shape, vis);
            const std::vector<float> got_row(
                got_all.begin() + static_cast<std::ptrdiff_t>(r) * k_q_heads * k_hd,
                got_all.begin() + static_cast<std::ptrdiff_t>(r + 1) * k_q_heads * k_hd);
            const double rl2 = rel_l2(got_row, ref_row);
            const double cos = cosine(got_row, ref_row);
            const double max_rl2 = (fmt == kv::Format::fp8) ? 0.14 : 0.035;
            const double min_cos = (fmt == kv::Format::fp8) ? 0.990 : 0.999;
            SEPPIA_TEST_CHECK(rl2 < max_rl2 && cos > min_cos);
        }
    }

    DeviceArray<uint8_t> d_kpool(
        static_cast<std::size_t>(k_phys_pages) * k_blocks_per_page * k_qsa_d);
    DeviceArray<float> d_ktail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    const auto h_idx_nw = randn(rng, k_qsa_d, 0.1, 1.0);
    DeviceArray<float> d_idx_nw(h_idx_nw);
    const auto h_idx_raw = randn_bf16(rng, static_cast<std::size_t>(24) * k_qsa_d, 0.5);
    DeviceArray<uint16_t> d_idx_raw(to_bf16(h_idx_raw));

    attn::QsaIndexAppendPaged ap{};
    ap.k_raw = d_idx_raw.get();
    ap.k_norm_weight = d_idx_nw.get();
    ap.norm_eps = k_eps;
    ap.rotary_dim = k_rot;
    ap.rope_theta = k_theta;
    ap.head_dim = k_qsa_d;
    ap.compress_ratio = k_qsa_r;
    ap.tokens = 24;
    ap.pos0 = 163832;
    ap.block_table = d_bt.get();
    ap.max_pages = k_pages_164k;
    ap.k_raw_tail = d_ktail.get();
    ap.k_pool_fp8 = d_kpool.get();
    ap.save_tail = true;
    pt.map_token_range(163832, 24);
    d_bt.upload(pt.logical_to_phys);
    attn::qsa_index_append_paged(ap, gpu.stream.get());
    gpu.sync();

    const auto kpool_h = d_kpool.download();
    for (int b = 163832 / k_qsa_r; b < (163832 + 24) / k_qsa_r; ++b) {
        const std::size_t off = static_cast<std::size_t>(pt.phys_block(b)) * k_qsa_d;
        bool any_nz = false;
        for (int i = 0; i < k_qsa_d; ++i) any_nz |= (kpool_h[off + static_cast<std::size_t>(i)] != 0u);
        SEPPIA_TEST_CHECK(any_nz);
    }

    std::printf("  qsa_164k_paged_kv_formats_direct_store_and_decode: PASS\n");
}

void test_qsa_164k_ragged_batch_slots_and_tree_compact(const GpuContext& gpu) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_hd = 256;
    constexpr int k_rot = 64;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 10000000.0f;
    constexpr int k_slots = 4;
    constexpr int k_top_blocks = 16;
    constexpr int k_budget = k_top_blocks * k_qsa_r;
    constexpr int k_phys_pages = 384;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_hd};

    Rng rng(0x53400002ULL);
    const std::array<int, k_slots> slot_pos = {32768, 0, 156000, 163840};
    std::vector<int32_t> h_bt(static_cast<std::size_t>(k_slots) * k_pages_164k, 0);
    int next_phys = 1;
    auto map_slot_page = [&](int slot, int lp) -> int32_t {
        int32_t& cell = h_bt[static_cast<std::size_t>(slot) * k_pages_164k + static_cast<std::size_t>(lp)];
        if (cell == 0) {
            SEPPIA_TEST_CHECK(next_phys < k_phys_pages);
            cell = next_phys++;
        }
        return cell;
    };

    const std::array<int, 3> active_slots = {0, 2, 3};
    std::vector<uint8_t> h_kpool(
        static_cast<std::size_t>(k_phys_pages) * k_blocks_per_page * k_qsa_d, 0u);
    constexpr uint8_t k_fp8_one = 0x38u;

    for (int s : active_slots) {
        const int pos = slot_pos[static_cast<std::size_t>(s)];
        for (int b = 0; b < k_top_blocks; ++b) {
            const int blk = (pos / k_qsa_r) - 64 + b * 2;
            const int32_t pp = map_slot_page(s, blk / k_blocks_per_page);
            const int64_t pb = static_cast<int64_t>(pp) * k_blocks_per_page + (blk % k_blocks_per_page);
            h_kpool[static_cast<std::size_t>(pb) * k_qsa_d + 0] = k_fp8_one;
        }
        for (int tok = pos - 16; tok < pos + 32; tok += k_page_toks) {
            (void)map_slot_page(s, tok / k_page_toks);
        }
    }

    DeviceArray<int32_t> d_bt(h_bt);
    DeviceArray<uint8_t> d_kpool(h_kpool);

    const std::size_t k_pb = attn::gqa_k_bytes(kv::Format::int8, k_page_toks, k_kv_heads, k_hd);
    const std::size_t v_pb = attn::gqa_v_bytes(kv::Format::int8, k_page_toks, k_kv_heads, k_hd);
    const std::size_t a_pb = attn::gqa_aux_bytes(kv::Format::int8, k_page_toks, k_kv_heads, k_hd);
    DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(k_phys_pages) * k_pb);
    DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(k_phys_pages) * v_pb);
    DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(k_phys_pages) * a_pb);

    constexpr int k_ragged_rows = 4;
    const std::vector<kernels::SlotInput> h_ragged_slots = {
        {.slot_id = 0, .token_id = 11, .seq_tokens = slot_pos[0], .draft_tokens = 1, .offset_rows = 0},
        {.slot_id = -1, .token_id = 0, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = 0},
        {.slot_id = 2, .token_id = 22, .seq_tokens = slot_pos[2], .draft_tokens = 0, .offset_rows = 2},
        {.slot_id = 3, .token_id = 33, .seq_tokens = slot_pos[3], .draft_tokens = 0, .offset_rows = 3},
    };
    DeviceArray<kernels::SlotInput> d_ragged_slots(h_ragged_slots);

    const auto h_qg = randn_bf16(rng, static_cast<std::size_t>(k_ragged_rows) * k_q_heads * 2 * k_hd, 0.4);
    const auto h_k = randn_bf16(rng, static_cast<std::size_t>(k_ragged_rows) * k_kv_heads * k_hd, 0.4);
    const auto h_v = randn_bf16(rng, static_cast<std::size_t>(k_ragged_rows) * k_kv_heads * k_hd, 0.4);
    const auto h_qw = randn(rng, k_hd, 0.15, 1.0);
    const auto h_kw = randn(rng, k_hd, 0.15, 1.0);
    DeviceArray<uint16_t> d_qg(to_bf16(h_qg)), d_k(to_bf16(h_k)), d_v(to_bf16(h_v));
    DeviceArray<float> d_qw(h_qw), d_kw(h_kw);
    DeviceArray<uint16_t> d_q(static_cast<std::size_t>(k_ragged_rows) * k_q_heads * k_hd);

    hybrid::QsaDirectKvStore dir{};
    dir.k_cache = d_kc.get();
    dir.v_cache = d_vc.get();
    dir.aux_cache = d_ac.get();
    dir.kv_fmt = kv::Format::int8;
    dir.block_tables = d_bt.get();
    dir.max_pages_per_slot = k_pages_164k;
    dir.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    dir.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    dir.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    hybrid::qsa_qkv_prep_slots_bf16(bf16_c(d_qg), k_q_heads * 2 * k_hd, bf16_c(d_k),
                                    k_kv_heads * k_hd, bf16_c(d_v), k_kv_heads * k_hd, d_qw.get(),
                                    d_kw.get(), bf16_m(d_q), nullptr, nullptr, d_ragged_slots.get(),
                                    k_slots, k_ragged_rows, k_q_heads, k_kv_heads, k_hd, k_rot,
                                    k_eps, k_theta, true, gpu.stream.get(), &dir);

    std::vector<float> q_idx_h(static_cast<std::size_t>(k_ragged_rows) * k_qsa_hq * k_qsa_d, 0.0f);
    for (int r = 0; r < k_ragged_rows; ++r) {
        for (int h = 0; h < k_qsa_hq; ++h) {
            q_idx_h[(static_cast<std::size_t>(r) * k_qsa_hq + h) * k_qsa_d + 0] = 1.0f;
        }
    }
    DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx_h));
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_ragged_rows) * k_top_blocks);
    DeviceArray<int32_t> d_cnt(k_ragged_rows);
    const std::size_t sel_ws_b = attn::qsa_index_select_slots_scratch_bytes(k_ragged_rows, k_blocks_164k);
    DeviceArray<uint8_t> d_sel_ws(sel_ws_b);

    attn::QsaIndexSelectSlots sel_args{};
    sel_args.q_idx = d_q_idx.get();
    sel_args.k_pool_fp8 = d_kpool.get();
    sel_args.block_tables = d_bt.get();
    sel_args.max_pages_per_slot = k_pages_164k;
    sel_args.slots_dev = d_ragged_slots.get();
    sel_args.bucket_slots = k_slots;
    sel_args.max_rows = k_ragged_rows;
    sel_args.q_heads = k_qsa_hq;
    sel_args.head_dim = k_qsa_d;
    sel_args.compress_ratio = k_qsa_r;
    sel_args.budget_tokens = k_budget;
    sel_args.max_blocks = k_blocks_164k;
    sel_args.read_only_verify = false;
    sel_args.scratch = d_sel_ws.get();
    sel_args.scratch_bytes = sel_ws_b;
    sel_args.selected_blocks = d_sel.get();
    sel_args.selected_counts = d_cnt.get();
    sel_args.sort_output = true;
    attn::qsa_index_select_slots(sel_args, gpu.stream.get());

    const std::size_t dec_ws_b = attn::gqa_decode_paged_scratch_bytes(k_ragged_rows, shape);
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint16_t> d_out_ragged(static_cast<std::size_t>(k_ragged_rows) * k_q_heads * k_hd);
    d_out_ragged.poison(0xAAu, gpu.stream.get());

    attn::GqaDecodePaged dec{};
    dec.q = d_q.get();
    dec.format = kv::Format::int8;
    dec.k_cache = d_kc.get();
    dec.v_cache = d_vc.get();
    dec.aux_cache = d_ac.get();
    dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    dec.block_tables = d_bt.get();
    dec.max_pages_per_slot = k_pages_164k;
    dec.slots_dev = d_ragged_slots.get();
    dec.bucket_slots = k_slots;
    dec.max_rows = k_ragged_rows;
    dec.selected_blocks = d_sel.get();
    dec.top_blocks = k_top_blocks;
    dec.compress_ratio = k_qsa_r;
    dec.budget_tokens = k_budget;
    dec.read_only_verify = false;
    dec.scratch = d_dec_ws.get();
    dec.scratch_bytes = dec_ws_b;
    dec.out = d_out_ragged.get();
    dec.shape = shape;
    dec.sms = gpu.facts.sms;
    SEPPIA_TEST_CHECK(!attn::gqa_decode_paged(dec, gpu.stream.get()));
    gpu.sync();

    const auto cnt_h = d_cnt.download();
    for (int r = 0; r < k_ragged_rows; ++r) SEPPIA_TEST_EQ(cnt_h[static_cast<std::size_t>(r)], k_top_blocks);
    const auto out_ragged_f = bf16_download(d_out_ragged);
    assert_finite_bf16(out_ragged_f);

    double row1_norm = 0.0;
    for (int i = 0; i < k_q_heads * k_hd; ++i) {
        const double v = out_ragged_f[static_cast<std::size_t>(k_q_heads * k_hd + i)];
        row1_norm += v * v;
    }
    SEPPIA_TEST_CHECK(row1_norm > 1e-6);

    const std::vector<kernels::SlotInput> h_solo0_slots = {
        {.slot_id = 0, .token_id = 11, .seq_tokens = slot_pos[0], .draft_tokens = 1, .offset_rows = 0},
    };
    DeviceArray<kernels::SlotInput> d_solo0_slots(h_solo0_slots);
    DeviceArray<uint16_t> d_out_solo0(static_cast<std::size_t>(2) * k_q_heads * k_hd);
    dec.slots_dev = d_solo0_slots.get();
    dec.bucket_slots = 1;
    dec.max_rows = 2;
    dec.out = d_out_solo0.get();
    SEPPIA_TEST_CHECK(!attn::gqa_decode_paged(dec, gpu.stream.get()));
    gpu.sync();

    const auto out_solo0_raw = d_out_solo0.download();
    const auto out_ragged_raw = d_out_ragged.download();
    for (std::size_t i = 0; i < out_solo0_raw.size(); ++i) {
        SEPPIA_TEST_EQ(out_ragged_raw[i], out_solo0_raw[i]);
    }

    std::vector<kernels::SlotTreeCommit> h_commits(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        h_commits[static_cast<std::size_t>(s)] = {};
        if (s == 0) {
            h_commits[0].count = 2;
            h_commits[0].path[0] = 0;
            h_commits[0].path[1] = 1;
        } else if (s == 2 || s == 3) {
            h_commits[static_cast<std::size_t>(s)].count = 1;
            h_commits[static_cast<std::size_t>(s)].path[0] = 0;
        }
    }
    DeviceArray<kernels::SlotTreeCommit> d_commits(h_commits);

    attn::GqaCompactKvSlots cmp{};
    cmp.format = kv::Format::int8;
    cmp.layers = 1;
    cmp.slots_dev = d_ragged_slots.get();
    cmp.slot_commits_dev = d_commits.get();
    cmp.bucket_slots = k_slots;
    cmp.block_tables = d_bt.get();
    cmp.max_pages_per_slot = k_pages_164k;
    cmp.k_cache[0] = d_kc.get();
    cmp.v_cache[0] = d_vc.get();
    cmp.aux_cache[0] = d_ac.get();
    cmp.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    cmp.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    cmp.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    cmp.shape = shape;
    attn::gqa_compact_kv_slots(cmp, gpu.stream.get());

    const auto h_idx_nw = randn(rng, k_qsa_d, 0.1, 1.0);
    DeviceArray<float> d_idx_nw(h_idx_nw);
    DeviceArray<float> d_tails(static_cast<std::size_t>(k_slots) * k_qsa_r * k_qsa_d);
    const auto h_kraw = randn_bf16(rng, static_cast<std::size_t>(k_ragged_rows) * k_qsa_d, 0.5);
    DeviceArray<uint16_t> d_kraw(to_bf16(h_kraw));
    attn::QsaIndexAppendSlots ap_slots{};
    ap_slots.layers = 1;
    ap_slots.k_raw[0] = d_kraw.get();
    ap_slots.k_norm_weight[0] = d_idx_nw.get();
    ap_slots.k_raw_tail_base[0] = d_tails.get();
    ap_slots.tail_slot_stride_elems = k_qsa_r * k_qsa_d;
    ap_slots.k_pool_fp8[0] = d_kpool.get();
    ap_slots.block_tables = d_bt.get();
    ap_slots.max_pages_per_slot = k_pages_164k;
    ap_slots.slots_dev = d_ragged_slots.get();
    ap_slots.slot_commits_dev = d_commits.get();
    ap_slots.bucket_slots = k_slots;
    ap_slots.norm_eps = k_eps;
    ap_slots.rotary_dim = k_rot;
    ap_slots.rope_theta = k_theta;
    ap_slots.head_dim = k_qsa_d;
    ap_slots.compress_ratio = k_qsa_r;
    attn::qsa_index_append_slots(ap_slots, gpu.stream.get());

    constexpr int k_cmp_rows = 8;
    constexpr int k_cmp_cols = 256;
    std::vector<uint16_t> buf_init(static_cast<std::size_t>(k_cmp_rows) * k_cmp_cols);
    for (int r = 0; r < k_cmp_rows; ++r) {
        for (int c = 0; c < k_cmp_cols; ++c) {
            buf_init[static_cast<std::size_t>(r) * k_cmp_cols + static_cast<std::size_t>(c)] =
                static_cast<uint16_t>(r * 512 + c);
        }
    }
    DeviceArray<uint16_t> d_c0(buf_init), d_c1(buf_init);
    kernels::TreeCommit tc{};
    tc.count = 5;
    tc.path[0] = 0;
    tc.path[1] = 2;
    tc.path[2] = 4;
    tc.path[3] = 6;
    tc.path[4] = 7;
    DeviceArray<kernels::TreeCommit> d_tc(std::vector<kernels::TreeCommit>{tc});
    DeviceArray<uint16_t*> d_ptrs(std::vector<uint16_t*>{d_c0.get(), d_c1.get()});
    hybrid::compact_rows_u16(d_c0.get(), k_cmp_cols, d_tc.get(), gpu.stream.get());
    hybrid::compact_batch_rows_u16(d_ptrs.get(), 2, k_cmp_cols, d_tc.get(), gpu.stream.get());
    gpu.sync();

    const auto c1_h = d_c1.download();
    for (int i = 0; i < tc.count; ++i) {
        const int src = tc.path[i];
        for (int c = 0; c < k_cmp_cols; ++c) {
            SEPPIA_TEST_EQ(
                c1_h[static_cast<std::size_t>(i) * k_cmp_cols + static_cast<std::size_t>(c)],
                static_cast<uint16_t>(src * 512 + c));
        }
    }

    std::printf("  qsa_164k_ragged_batch_slots_and_tree_compact: PASS\n");
}

void test_gqa_prefill_sparse_int8_129k_to_164k_fallback(const GpuContext& gpu) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_hd = 256;
    constexpr int k_tokens = 64;
    constexpr int k_top_blocks = 32;
    constexpr int k_budget = k_top_blocks * k_qsa_r;
    constexpr int k_phys_pages = 256;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_hd};

    Rng rng(0x53400003ULL);
    const std::size_t k_pb = attn::gqa_k_bytes(kv::Format::int8, k_page_toks, k_kv_heads, k_hd);
    const std::size_t v_pb = attn::gqa_v_bytes(kv::Format::int8, k_page_toks, k_kv_heads, k_hd);
    const std::size_t a_pb = attn::gqa_aux_bytes(kv::Format::int8, k_page_toks, k_kv_heads, k_hd);

    struct Case {
        int kv_len;
        bool expect_i8tc_fallback;
        bool test_pos_dev;
    };
    const std::array<Case, 3> cases = {{
        {129024, false, false},
        {156032, false, false},
        {167936, false, true},
    }};

    for (const Case& cs : cases) {
        const int pos0 = cs.kv_len - k_tokens;
        RemappedPageTable pt(k_pages_164k, k_phys_pages);
        const std::array<int, 5> sample_bases = {0, 32768, 65536, 98304, pos0 - 64};
        for (int b : sample_bases) pt.map_token_range(b, 32);
        pt.map_token_range(pos0, k_tokens);
        DeviceArray<int32_t> d_bt(pt.logical_to_phys);

        DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(k_phys_pages) * k_pb);
        DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(k_phys_pages) * v_pb);
        DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(k_phys_pages) * a_pb);

        std::unordered_map<int, std::vector<float>> k_oracle;
        std::unordered_map<int, std::vector<float>> v_oracle;
        auto pack_span = [&](int span_pos0, int span_toks) {
            auto kf = randn_bf16(rng, static_cast<std::size_t>(span_toks) * k_kv_heads * k_hd, 0.35);
            auto vf = randn_bf16(rng, static_cast<std::size_t>(span_toks) * k_kv_heads * k_hd, 0.35);
            for (int t = 0; t < span_toks; ++t) {
                const std::size_t off = static_cast<std::size_t>(t) * k_kv_heads * k_hd;
                kf[off + static_cast<std::size_t>((t * 11) % k_hd)] = (t & 1) ? -300.0f : 300.0f;
                vf[off + static_cast<std::size_t>((t * 13) % k_hd)] = (t & 1) ? 300.0f : -300.0f;
                k_oracle[span_pos0 + t] = std::vector<float>(
                    kf.begin() + static_cast<std::ptrdiff_t>(off),
                    kf.begin() + static_cast<std::ptrdiff_t>(off + k_kv_heads * k_hd));
                v_oracle[span_pos0 + t] = std::vector<float>(
                    vf.begin() + static_cast<std::ptrdiff_t>(off),
                    vf.begin() + static_cast<std::ptrdiff_t>(off + k_kv_heads * k_hd));
            }
            DeviceArray<uint16_t> dk(to_bf16(kf)), dv(to_bf16(vf));
            attn::GqaPackKvPaged pk{};
            pk.format = kv::Format::int8;
            pk.k = dk.get();
            pk.v = dv.get();
            pk.tokens = span_toks;
            pk.pos0 = span_pos0;
            pk.block_table = d_bt.get();
            pk.max_pages = k_pages_164k;
            pk.k_cache = d_kc.get();
            pk.v_cache = d_vc.get();
            pk.aux_cache = d_ac.get();
            pk.k_page_stride_bytes = static_cast<int64_t>(k_pb);
            pk.v_page_stride_bytes = static_cast<int64_t>(v_pb);
            pk.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
            pk.shape = shape;
            attn::gqa_pack_kv_paged(pk, gpu.stream.get());
        };
        for (int b : sample_bases) pack_span(b, 32);
        pack_span(pos0, k_tokens);

        std::vector<int32_t> base_blocks;
        base_blocks.reserve(k_top_blocks);
        for (int b : sample_bases) {
            const int blk0 = b / k_qsa_r;
            for (int j = 0; j < 6 && static_cast<int>(base_blocks.size()) < k_top_blocks; ++j) {
                base_blocks.push_back(blk0 + j);
            }
        }
        while (static_cast<int>(base_blocks.size()) < k_top_blocks) {
            base_blocks.push_back(base_blocks.back() + 1);
        }
        std::sort(base_blocks.begin(), base_blocks.end());

        std::vector<int32_t> sel_mat(static_cast<std::size_t>(k_tokens) * k_top_blocks);
        for (int r = 0; r < k_tokens; ++r) {
            std::copy(base_blocks.begin(), base_blocks.end(),
                      sel_mat.begin() + static_cast<std::ptrdiff_t>(r) * k_top_blocks);
        }
        DeviceArray<int32_t> d_sel(sel_mat);

        const auto q_f = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_q_heads * k_hd, 0.35);
        DeviceArray<uint16_t> d_q(to_bf16(q_f));
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_tokens) * k_q_heads * k_hd);

        perf::state().reset();
        attn::GqaPrefill pf{};
        pf.q = d_q.get();
        pf.format = kv::Format::int8;
        pf.k_cache = d_kc.get();
        pf.v_cache = d_vc.get();
        pf.aux_cache = d_ac.get();
        pf.tokens = k_tokens;
        pf.pos0 = pos0;
        pf.kv_len = cs.kv_len;
        pf.selected_blocks = d_sel.get();
        pf.top_blocks = k_top_blocks;
        pf.compress_ratio = k_qsa_r;
        pf.budget_tokens = k_budget;
        pf.out = d_out.get();
        pf.shape = shape;
        pf.block_table = d_bt.get();
        pf.max_pages = k_pages_164k;
        pf.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        pf.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        pf.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        attn::gqa_prefill(pf, gpu.stream.get());
        gpu.sync();

        bool saw_fb = false;
        for (const auto& [tag, cnt] : perf::state().snapshot_notes()) {
            if (tag == "gqa_i8tc_fallback" && cnt > 0) saw_fb = true;
        }
        SEPPIA_TEST_EQ(saw_fb, cs.expect_i8tc_fallback);

        const auto got_all = bf16_download(d_out);
        assert_finite_bf16(got_all);
        for (const int qi : {0, 17, 63}) {
            const int q_pos = pos0 + qi;
            const int n_vis = (q_pos + 1) / k_qsa_r;
            std::vector<int> vis;
            for (int blk : base_blocks) {
                for (int rem = 0; rem < k_qsa_r; ++rem) vis.push_back(blk * k_qsa_r + rem);
            }
            for (int t = n_vis * k_qsa_r; t <= q_pos; ++t) vis.push_back(t);
            const auto ref_row = sparse_gqa_oracle_row(
                q_f.data() + static_cast<std::size_t>(qi) * k_q_heads * k_hd, k_oracle, v_oracle,
                shape, vis);
            const std::vector<float> got_row(
                got_all.begin() + static_cast<std::ptrdiff_t>(qi) * k_q_heads * k_hd,
                got_all.begin() + static_cast<std::ptrdiff_t>(qi + 1) * k_q_heads * k_hd);
            SEPPIA_TEST_CHECK(rel_l2(got_row, ref_row) < 0.035 && cosine(got_row, ref_row) > 0.999);
        }

        if (cs.test_pos_dev) {
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(pos0)});
            DeviceArray<uint16_t> d_out_dev(static_cast<std::size_t>(k_tokens) * k_q_heads * k_hd);
            pf.pos0 = 0;
            pf.pos_dev = d_pos.get();
            pf.out = d_out_dev.get();
            attn::gqa_prefill(pf, gpu.stream.get());
            gpu.sync();
            const auto got_dev = bf16_download(d_out_dev);
            assert_finite_bf16(got_dev);
            SEPPIA_TEST_CHECK(rel_l2(got_dev, to_f64(got_all)) < 0.02);
        }
    }

    std::printf("  gqa_prefill_sparse_int8_129k_to_164k_fallback: PASS\n");
}

void test_dflash2_164k_ring_wrap_and_segmented_tree_commit(const GpuContext& gpu) {
    Rng rng(0x53400004ULL);
    constexpr int k_bs = 8;
    constexpr int k_qh = 8;
    constexpr int k_kvh = 2;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 10000000.0f;
    const std::array<int64_t, 6> wrap_starts = {32760, 65528, 131064, 155992, 163832, 167928};

    for (const int head_dim : {64, 128}) {
        const int q_dim = k_qh * head_dim;
        const int kv_dim = k_kvh * head_dim;
        for (const int ring_slots : {2048, 32768}) {
            const int sliding_win = (ring_slots == 2048) ? 2048 : 32;
            DeviceArray<uint16_t> kr_d(static_cast<std::size_t>(ring_slots) * kv_dim);
            DeviceArray<uint16_t> vr_d(static_cast<std::size_t>(ring_slots) * kv_dim);
            const std::vector<float> knorm_f(static_cast<std::size_t>(head_dim), 1.0f);
            const std::vector<float> qnorm_f(static_cast<std::size_t>(head_dim), 1.0f);
            DeviceArray<uint16_t> knorm_d(to_bf16(knorm_f)), qnorm_d(to_bf16(qnorm_f));

            const std::size_t ws_b =
                df2::kernels::block_attention_scratch_bytes(k_bs, k_qh, k_kvh, head_dim);
            DeviceArray<float> ws_d(ws_b / sizeof(float));

            for (const int64_t start_pos : wrap_starts) {
                constexpr int k_store = 24;
                kr_d.zero(gpu.stream.get());
                vr_d.zero(gpu.stream.get());

                const auto kv_f = randn_bf16(rng, static_cast<std::size_t>(k_store) * 2 * kv_dim, 0.35);
                DeviceArray<uint16_t> kv_d(to_bf16(kv_f));
                DeviceArray<int64_t> start_d(std::vector<int64_t>{start_pos});

                df2::kernels::fused_kv_norm_rope_store(
                    bf16_c(kv_d), bf16_c(knorm_d), bf16_m(kr_d), bf16_m(vr_d), k_store, k_kvh,
                    head_dim, k_eps, k_theta, start_d.get(), 0, ring_slots, gpu.stream.get(), true);

                const int64_t prefix_len = start_pos + k_store;
                DeviceArray<int64_t> pref_d(std::vector<int64_t>{prefix_len});

                const auto qkv_f = randn_bf16(
                    rng, static_cast<std::size_t>(k_bs) * (q_dim + 2 * kv_dim), 0.35);
                DeviceArray<uint16_t> qkv_d(to_bf16(qkv_f));
                DeviceArray<uint16_t> q_d(static_cast<std::size_t>(k_bs) * q_dim);
                DeviceArray<uint16_t> kb_d(static_cast<std::size_t>(k_bs) * kv_dim);
                DeviceArray<uint16_t> vb_d(static_cast<std::size_t>(k_bs) * kv_dim);
                df2::kernels::fused_qkv_norm_rope(
                    bf16_c(qkv_d), bf16_c(qnorm_d), bf16_c(knorm_d), bf16_m(q_d), bf16_m(kb_d),
                    bf16_m(vb_d), k_bs, k_qh, k_kvh, head_dim, k_eps, k_theta, pref_d.get(), 0,
                    gpu.stream.get(), 1, nullptr, true);

                DeviceArray<uint16_t> out_d(static_cast<std::size_t>(k_bs) * q_dim);
                DeviceArray<uint16_t> out_sp_d(static_cast<std::size_t>(k_bs) * q_dim);
                const int eff_win = std::min(sliding_win, k_store);
                df2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d),
                                              bf16_c(vr_d), bf16_m(out_d), k_bs, k_qh, k_kvh,
                                              head_dim, pref_d.get(), 0, ring_slots, eff_win, true,
                                              gpu.stream.get());
                df2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d),
                                              bf16_c(vr_d), bf16_m(out_sp_d), k_bs, k_qh, k_kvh,
                                              head_dim, pref_d.get(), 0, ring_slots, eff_win, true,
                                              gpu.stream.get(), ws_d.get(), ws_b);
                gpu.sync();

                const auto q_h = bf16_download(q_d);
                const auto kb_h = bf16_download(kb_d);
                const auto vb_h = bf16_download(vb_d);
                const auto out_h = bf16_download(out_d);
                const auto out_sp_h = bf16_download(out_sp_d);
                assert_finite_bf16(out_h);
                assert_finite_bf16(out_sp_h);

                std::vector<double> kr_ref(static_cast<std::size_t>(k_store) * kv_dim, 0.0);
                std::vector<double> vr_ref(static_cast<std::size_t>(k_store) * kv_dim, 0.0);
                std::vector<uint16_t> row_k(static_cast<std::size_t>(kv_dim));
                std::vector<uint16_t> row_v(static_cast<std::size_t>(kv_dim));
                for (int t = 0; t < k_store; ++t) {
                    const int64_t slot = (start_pos + t) % ring_slots;
                    const std::size_t off = static_cast<std::size_t>(slot) * kv_dim;
                    CUDA_CHECK(cudaMemcpy(row_k.data(), kr_d.get() + off,
                                          row_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(row_v.data(), vr_d.get() + off,
                                          row_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    for (int d = 0; d < kv_dim; ++d) {
                        const double v_exp = static_cast<double>(
                            kv_f[static_cast<std::size_t>(t) * 2 * kv_dim + kv_dim + d]);
                        const double v_got = static_cast<double>(bf16_to_f32(row_v[static_cast<std::size_t>(d)]));
                        SEPPIA_TEST_NEAR(v_got, v_exp, 1e-3);
                        kr_ref[static_cast<std::size_t>(t) * kv_dim + static_cast<std::size_t>(d)] =
                            static_cast<double>(bf16_to_f32(row_k[static_cast<std::size_t>(d)]));
                        vr_ref[static_cast<std::size_t>(t) * kv_dim + static_cast<std::size_t>(d)] = v_got;
                    }
                }
                const auto attn_ref = df2::block_attention_ref(
                    to_f64(q_h), to_f64(kb_h), to_f64(vb_h), kr_ref, vr_ref, k_bs, k_qh, k_kvh,
                    head_dim, k_store, k_store, eff_win, true);
                OracleCheck chk{"dflash2_164k_ring_wrap", 1.5e-2, 1e-2, 1.0};
                SEPPIA_TEST_CHECK(chk(out_h, attn_ref) && chk(out_sp_h, attn_ref));
            }
        }
    }

    constexpr int k_batched_slots = 4;
    constexpr int k_hd = 128;
    constexpr int k_ring = 2048;
    constexpr int k_kv_dim = k_kvh * k_hd;
    constexpr int k_q_dim = k_qh * k_hd;
    const std::array<int64_t, k_batched_slots> seg_starts = {32764, 65532, 155996, 163836};

    std::vector<DeviceArray<uint16_t>> kr_slots, vr_slots;
    kr_slots.reserve(k_batched_slots);
    vr_slots.reserve(k_batched_slots);
    for (int s = 0; s < k_batched_slots; ++s) {
        kr_slots.emplace_back(static_cast<std::size_t>(k_ring) * k_kv_dim);
        vr_slots.emplace_back(static_cast<std::size_t>(k_ring) * k_kv_dim);
    }

    constexpr int k_rows_per_slot = 10;
    const auto kv_bat =
        randn_bf16(rng, static_cast<std::size_t>(k_batched_slots) * k_rows_per_slot * 2 * k_kv_dim,
                   0.35);
    DeviceArray<uint16_t> kv_bat_d(to_bf16(kv_bat));
    const std::vector<float> knorm_128(k_hd, 1.0f);
    DeviceArray<uint16_t> knorm_128_d(to_bf16(knorm_128));

    df2::BatchCommitRings rings{};
    rings.segment_count = k_batched_slots;
    for (int s = 0; s < k_batched_slots; ++s) {
        rings.k_rings[s] = bf16_m(kr_slots[static_cast<std::size_t>(s)]);
        rings.v_rings[s] = bf16_m(vr_slots[static_cast<std::size_t>(s)]);
        df2::BatchCommitSegment seg{};
        seg.slot_id = s;
        seg.row_offset = s * k_rows_per_slot;
        seg.row_count = 8;
        seg.start_pos = seg_starts[static_cast<std::size_t>(s)];
        seg.has_tree_path = (s & 1) ? 1u : 0u;
        if (seg.has_tree_path != 0u) {
            const std::array<int8_t, 8> path = {0, 1, 3, 4, 5, 7, 8, 9};
            for (int j = 0; j < 8; ++j) seg.tree_path[j] = path[static_cast<std::size_t>(j)];
        }
        rings.segments[s] = seg;
    }
    DeviceArray<df2::BatchCommitRings> rings_d(std::vector<df2::BatchCommitRings>{rings});
    df2::kernels::fused_kv_norm_rope_store_dev(
        bf16_c(kv_bat_d), bf16_c(knorm_128_d), rings_d.get(), k_batched_slots * k_rows_per_slot,
        k_kvh, k_hd, k_eps, k_theta, k_ring, gpu.stream.get(), true);

    std::vector<const __nv_bfloat16*> kr_ptrs(k_batched_slots), vr_ptrs(k_batched_slots);
    std::vector<int64_t> pref_lens(k_batched_slots);
    for (int s = 0; s < k_batched_slots; ++s) {
        kr_ptrs[static_cast<std::size_t>(s)] = bf16_c(kr_slots[static_cast<std::size_t>(s)]);
        vr_ptrs[static_cast<std::size_t>(s)] = bf16_c(vr_slots[static_cast<std::size_t>(s)]);
        pref_lens[static_cast<std::size_t>(s)] = seg_starts[static_cast<std::size_t>(s)] + 8;
    }
    DeviceArray<const __nv_bfloat16*> kr_ptrs_d(kr_ptrs), vr_ptrs_d(vr_ptrs);
    DeviceArray<int64_t> pref_lens_d(pref_lens);

    const auto q_bat = randn_bf16(rng, static_cast<std::size_t>(k_batched_slots) * k_bs * k_q_dim, 0.35);
    const auto kb_bat = randn_bf16(rng, static_cast<std::size_t>(k_batched_slots) * k_bs * k_kv_dim, 0.35);
    const auto vb_bat = randn_bf16(rng, static_cast<std::size_t>(k_batched_slots) * k_bs * k_kv_dim, 0.35);
    DeviceArray<uint16_t> q_bat_d(to_bf16(q_bat)), kb_bat_d(to_bf16(kb_bat)),
        vb_bat_d(to_bf16(vb_bat));
    DeviceArray<uint16_t> out_bat_d(static_cast<std::size_t>(k_batched_slots) * k_bs * k_q_dim);
    DeviceArray<uint16_t> out_bat_sp_d(static_cast<std::size_t>(k_batched_slots) * k_bs * k_q_dim);
    const std::size_t bat_ws_b =
        df2::kernels::block_attention_scratch_bytes(k_bs, k_qh, k_kvh, k_hd, k_batched_slots);
    DeviceArray<float> bat_ws_d(bat_ws_b / sizeof(float));

    df2::kernels::block_attention(bf16_c(q_bat_d), bf16_c(kb_bat_d), bf16_c(vb_bat_d),
                                  kr_ptrs_d.get(), vr_ptrs_d.get(), bf16_m(out_bat_d),
                                  k_batched_slots, k_bs, k_qh, k_kvh, k_hd, pref_lens_d.get(),
                                  k_ring, 8, false, gpu.stream.get());
    df2::kernels::block_attention(bf16_c(q_bat_d), bf16_c(kb_bat_d), bf16_c(vb_bat_d),
                                  kr_ptrs_d.get(), vr_ptrs_d.get(), bf16_m(out_bat_sp_d),
                                  k_batched_slots, k_bs, k_qh, k_kvh, k_hd, pref_lens_d.get(),
                                  k_ring, 8, false, gpu.stream.get(), bat_ws_d.get(), bat_ws_b);
    gpu.sync();

    const auto ob_h = bf16_download(out_bat_d);
    const auto ob_sp_h = bf16_download(out_bat_sp_d);
    assert_finite_bf16(ob_h);
    assert_finite_bf16(ob_sp_h);
    for (int s = 0; s < k_batched_slots; ++s) {
        const auto kr_h = kr_slots[static_cast<std::size_t>(s)].download();
        const auto vr_h = vr_slots[static_cast<std::size_t>(s)].download();
        std::vector<double> kr_ref(static_cast<std::size_t>(8) * k_kv_dim);
        std::vector<double> vr_ref(static_cast<std::size_t>(8) * k_kv_dim);
        for (int j = 0; j < 8; ++j) {
            const int64_t slot = (seg_starts[static_cast<std::size_t>(s)] + j) % k_ring;
            const int src_row = rings.segments[s].row_offset +
                                (rings.segments[s].has_tree_path ? rings.segments[s].tree_path[j] : j);
            for (int d = 0; d < k_kv_dim; ++d) {
                const double v_exp = static_cast<double>(
                    kv_bat[static_cast<std::size_t>(src_row) * 2 * k_kv_dim + k_kv_dim + d]);
                const double v_got = static_cast<double>(
                    bf16_to_f32(vr_h[static_cast<std::size_t>(slot) * k_kv_dim + d]));
                SEPPIA_TEST_NEAR(v_got, v_exp, 1e-3);
                kr_ref[static_cast<std::size_t>(j) * k_kv_dim + d] = static_cast<double>(
                    bf16_to_f32(kr_h[static_cast<std::size_t>(slot) * k_kv_dim + d]));
                vr_ref[static_cast<std::size_t>(j) * k_kv_dim + d] = v_got;
            }
        }
        const std::size_t q_off = static_cast<std::size_t>(s) * k_bs * k_q_dim;
        const std::size_t kv_off = static_cast<std::size_t>(s) * k_bs * k_kv_dim;
        const auto ref = df2::block_attention_ref(
            to_f64(std::span<const float>(q_bat).subspan(q_off, k_bs * k_q_dim)),
            to_f64(std::span<const float>(kb_bat).subspan(kv_off, k_bs * k_kv_dim)),
            to_f64(std::span<const float>(vb_bat).subspan(kv_off, k_bs * k_kv_dim)),
            kr_ref, vr_ref, k_bs, k_qh, k_kvh, k_hd, 8, 8, 8, false);
        const std::vector<float> got_s(ob_h.begin() + static_cast<std::ptrdiff_t>(q_off),
                                       ob_h.begin() + static_cast<std::ptrdiff_t>(q_off + k_bs * k_q_dim));
        const std::vector<float> got_sp_s(ob_sp_h.begin() + static_cast<std::ptrdiff_t>(q_off),
                                          ob_sp_h.begin() + static_cast<std::ptrdiff_t>(q_off + k_bs * k_q_dim));
        OracleCheck chk{"dflash2_164k_batched_tree_ring_wrap", 1.5e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(got_s, ref) && chk(got_sp_s, ref));
    }

    std::printf("  dflash2_164k_ring_wrap_and_segmented_tree_commit: PASS\n");
}

ModelConfig make_tiny_164k_qwen4_cfg() {
    ModelConfig m = ModelConfig::qwen4_35b_a3b();
    m.num_layers = 2;
    m.full_attn_interval = 2;
    m.vocab_size = 512;
    m.experts = 16;
    m.top_k = 8;
    m.ple_layer_idx = -1;
    m.num_nextn_predict_layers = 0;
    m.has_mtp = false;
    return m;
}

void write_tiny_164k_qwen4_gguf(const std::filesystem::path& path, const ModelConfig& m) {
    test::GgufWriter w;
    w.header(0, 26);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", static_cast<uint32_t>(m.hidden));
    w.kv_u32("qwen4exp.block_count", static_cast<uint32_t>(m.num_layers));
    w.kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(m.q_heads));
    w.kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(m.kv_heads));
    w.kv_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(m.head_dim));
    w.kv_u32("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(m.inter_size));
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length",
             static_cast<uint32_t>(m.shared_inter_size));
    w.kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(m.experts));
    w.kv_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(m.top_k));
    w.kv_u32("qwen4exp.vocab_size", static_cast<uint32_t>(m.vocab_size));
    w.kv_u32("qwen4exp.rope.dimension_count", static_cast<uint32_t>(m.rotary_dim));
    w.kv_f32("qwen4exp.rope.freq_base", m.rope_theta);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", m.rms_norm_eps);
    w.kv_u32("qwen4exp.full_attention_interval", static_cast<uint32_t>(m.full_attn_interval));
    w.kv_u32("qwen4exp.hyper_connection.count", static_cast<uint32_t>(m.hc_count));
    w.kv_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(m.hc_lowrank));
    w.kv_u32("qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(m.gdn_conv_k));
    w.kv_u32("qwen4exp.ssm.state_size", static_cast<uint32_t>(m.gdn_head_dim));
    w.kv_u32("qwen4exp.ssm.group_count", static_cast<uint32_t>(m.gdn_k_heads));
    w.kv_u32("qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(m.gdn_v_heads));
    w.kv_u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(m.gdn_v_heads * m.gdn_head_dim));
    w.kv_u32("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(m.indexer_q_heads));
    w.kv_u32("qwen4exp.attention.indexer.head_count_kv",
             static_cast<uint32_t>(m.indexer_kv_heads));
    w.kv_u32("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(m.indexer_head_dim));
    w.kv_u32("qwen4exp.context_length", static_cast<uint32_t>(k_ctx_164k));

    uint64_t seed = 0x53400005CAFEBABEULL;
    const uint64_t h = static_cast<uint64_t>(m.hidden);
    const uint64_t hc = static_cast<uint64_t>(m.hc_count);
    const uint64_t hd = hc * h;
    const uint64_t lr = static_cast<uint64_t>(m.hc_lowrank);
    const uint64_t vocab = static_cast<uint64_t>(m.vocab_size);
    const uint64_t qh = static_cast<uint64_t>(m.q_heads);
    const uint64_t kvh = static_cast<uint64_t>(m.kv_heads);
    const uint64_t d_head = static_cast<uint64_t>(m.head_dim);
    const uint64_t gdn_k = static_cast<uint64_t>(m.gdn_k_heads * m.gdn_head_dim);
    const uint64_t gdn_v = static_cast<uint64_t>(m.gdn_v_heads * m.gdn_head_dim);
    const uint64_t gdn_qkv = 2 * gdn_k + gdn_v;

    auto emit_hc = [&](const std::string& pfx, bool inject) {
        w.add_det_f32_tensor(pfx + "_norm.weight", {hd}, seed, 0.1f, 1.0f);
        w.add_det_q8_0_tensor(pfx + "_up.weight", {lr, hd}, seed, 0.04f);
        w.add_det_q8_0_tensor(pfx + "_down.weight", {hd, lr}, seed, 0.04f);
        if (inject) w.add_det_bf16_tensor(pfx + "_inject.weight", {hd, hc}, seed, 0.04f);
    };

    w.add_det_bf16_tensor("token_embd.weight", {h, vocab}, seed, 0.12f);
    w.add_det_q8_0_tensor("output.weight", {h, vocab}, seed, 0.12f);
    emit_hc("output_hc", false);

    for (int l = 0; l < m.num_layers; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        emit_hc(bp + "hc_attn", true);
        emit_hc(bp + "hc_ffn", true);
        if (q4::is_full_attn(l, m.full_attn_interval)) {
            w.add_det_q8_0_tensor(bp + "attn_qkv.weight", {h, qh * d_head * 2 + 2 * kvh * d_head},
                                  seed, 0.04f);
            w.add_det_q8_0_tensor(bp + "attn_output.weight", {qh * d_head, h}, seed, 0.04f);
            w.add_det_f32_tensor(bp + "attn_q_norm.weight", {d_head}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(bp + "attn_k_norm.weight", {d_head}, seed, 0.1f, 1.0f);
            w.add_det_bf16_tensor(bp + "indexer.q_proj.weight",
                                  {h, static_cast<uint64_t>(m.indexer_q_heads * m.indexer_head_dim)},
                                  seed, 0.04f);
            w.add_det_bf16_tensor(bp + "indexer.k_proj.weight",
                                  {h, static_cast<uint64_t>(m.indexer_kv_heads * m.indexer_head_dim)},
                                  seed, 0.04f);
            w.add_det_f32_tensor(bp + "indexer.q_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(bp + "indexer.k_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
        } else {
            w.add_det_q8_0_tensor(bp + "attn_qkv_gate.weight", {h, gdn_qkv + gdn_v}, seed, 0.04f);
            w.add_det_bf16_tensor(bp + "ssm_beta_alpha.weight",
                                  {h, static_cast<uint64_t>(2 * m.gdn_v_heads)}, seed, 0.04f);
            w.add_det_f32_tensor(bp + "ssm_conv1d.weight",
                                 {static_cast<uint64_t>(m.gdn_conv_k), gdn_qkv}, seed, 0.1f);
            w.add_det_f32_tensor(bp + "ssm_a", {static_cast<uint64_t>(m.gdn_v_heads)}, seed, 0.1f,
                                 -0.5f);
            w.add_det_f32_tensor(bp + "ssm_dt.bias", {static_cast<uint64_t>(m.gdn_v_heads)}, seed,
                                 0.1f);
            w.add_det_f32_tensor(bp + "ssm_norm.weight",
                                 {static_cast<uint64_t>(m.gdn_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_q8_0_tensor(bp + "ssm_out.weight", {gdn_v, h}, seed, 0.04f);
        }
        w.add_det_bf16_tensor(bp + "ffn_gate_inp.weight", {h, static_cast<uint64_t>(m.experts)},
                              seed, 0.08f);
        w.add_det_q8_0_tensor(bp + "ffn_gate_exps.weight",
                              {h, static_cast<uint64_t>(m.inter_size),
                               static_cast<uint64_t>(m.experts)},
                              seed, 0.03f);
        w.add_det_q8_0_tensor(bp + "ffn_up_exps.weight",
                              {h, static_cast<uint64_t>(m.inter_size),
                               static_cast<uint64_t>(m.experts)},
                              seed, 0.03f);
        w.add_det_q8_0_tensor(bp + "ffn_down_exps.weight",
                              {static_cast<uint64_t>(m.inter_size), h,
                               static_cast<uint64_t>(m.experts)},
                              seed, 0.03f);
        w.add_det_q8_0_tensor(bp + "ffn_gate_shexp.weight",
                              {h, static_cast<uint64_t>(m.shared_inter_size)}, seed, 0.04f);
        w.add_det_q8_0_tensor(bp + "ffn_up_shexp.weight",
                              {h, static_cast<uint64_t>(m.shared_inter_size)}, seed, 0.04f);
        w.add_det_q8_0_tensor(bp + "ffn_down_shexp.weight",
                              {static_cast<uint64_t>(m.shared_inter_size), h}, seed, 0.04f);
        w.add_det_bf16_tensor(bp + "ffn_gate_inp_shexp.weight", {h, 1}, seed, 0.04f);
    }

    w.emit_tensors();
    w.write_to(path);
}

void write_attention_lora(const std::filesystem::path& path, const ModelConfig& m, uint64_t seed) {
    test::GgufWriter w;
    w.header(0, 4);
    w.kv_str("general.type", "adapter");
    w.kv_str("adapter.type", "lora");
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_f32("adapter.lora.alpha", 4.0f);
    const auto add = [&](const std::string& key, int rows, int cols) {
        constexpr uint64_t k_rank = 4;
        w.add_det_f32_tensor(key + ".weight.lora_a", {static_cast<uint64_t>(cols), k_rank}, seed, 0.1f);
        w.add_det_f32_tensor(key + ".weight.lora_b", {k_rank, static_cast<uint64_t>(rows)}, seed, 0.1f);
    };
    const int gdn_val = m.gdn_v_heads * m.gdn_head_dim;
    const int q = m.q_heads * m.head_dim;
    const int kv = m.kv_heads * m.head_dim;
    add("blk.0.attn_qkv", 2 * m.gdn_k_heads * m.gdn_head_dim + gdn_val, m.hidden);
    add("blk.0.attn_gate", gdn_val, m.hidden);
    add("blk.0.ssm_out", m.hidden, gdn_val);
    add("blk.1.attn_q", 2 * q, m.hidden);
    add("blk.1.attn_k", kv, m.hidden);
    add("blk.1.attn_v", kv, m.hidden);
    add("blk.1.attn_output", m.hidden, q);
    w.emit_tensors();
    w.write_to(path);
}

struct SlotLogits {
    int slot = 0;
    std::vector<float> values;
};

constexpr int k_lora_slots = 4;
using SlotLoras = std::array<int32_t, k_lora_slots>;

std::vector<SlotLogits> logits_with_loras(const models::RuntimeConfig& cfg,
                                          std::span<const SlotLoras> rounds,
                                          bool swap_loras = false) {
    constexpr int k_slot_pages = 16;
    constexpr int slot_count = k_lora_slots;
    models::RuntimeConfig start = cfg;
    if (swap_loras) start.loras.clear();
    q4::Qwen4Runtime rt(start, edit::Plan{});
    rt.init_batch_pool({.max_slots = slot_count,
                        .reserved_kv_pages = k_pages_164k,
                        .initial_kv_pages = slot_count * k_slot_pages,
                        .checkpoint_slots = 1,
                        .max_spec_verify_rows = 48});
    std::vector<SlotLogits> out;
    const auto record = [&](int slot, const float* logits_dev) {
        out.push_back({slot, std::vector<float>(static_cast<std::size_t>(rt.vocab_size()))});
        rt.copy_logits_to_host(logits_dev, out.back().values);
    };
    std::vector<int32_t> tokens(256);
    for (int i = 0; i < 256; ++i) tokens[static_cast<std::size_t>(i)] = 1 + i * 29 % 511;
    for (const SlotLoras& loras : rounds) {
        const int swap = swap_loras ? static_cast<int>(&loras - rounds.data()) : -1;
        if (swap == 0) {
            SEPPIA_TEST_THROWS((void)rt.set_loras(cfg.loras, std::size_t{1} << 50), admission::Exhausted);
        }
        if (swap == 1) {
            const std::size_t scratch_bytes = rt.working_arenas().front().bytes;
            SEPPIA_TEST_CHECK(rt.set_loras(cfg.loras, 0));
            SEPPIA_TEST_EQ(rt.working_arenas().front().bytes, scratch_bytes);
        }
        if (swap == 2) {
            const std::pair<std::filesystem::path, float> missing{"/missing.gguf", 1.0f};
            SEPPIA_TEST_THROWS((void)rt.set_loras({&missing, 1}, 0), std::exception);
            const std::vector too_many(models::k_max_dynamic_loras + 1, cfg.loras[0]);
            SEPPIA_TEST_THROWS((void)rt.set_loras(too_many, 0), std::exception);
            const std::array reversed = {cfg.loras[1], cfg.loras[0]};
            SEPPIA_TEST_CHECK(rt.set_loras(cfg.loras, std::size_t{1} << 50));
            SEPPIA_TEST_CHECK(rt.set_loras(reversed, 0));
        }
        std::vector<std::vector<int32_t>> pages(k_lora_slots);
        std::vector<int> length(k_lora_slots, 0);
        const auto request = [&](int slot, int count) {
            const auto i = static_cast<std::size_t>(slot);
            length[i] += count;
            return models::PrefillRequest{
                .tokens = std::span(tokens).subspan(i, static_cast<std::size_t>(count)),
                .start_pos = length[i] - count,
                .slot_id = slot,
                .page_ids = pages[i],
                .total_seq_tokens = length[i]};
        };
        for (int slot = 0; slot < slot_count; ++slot) {
            const auto i = static_cast<std::size_t>(slot);
            for (int p = 0; p < k_slot_pages; ++p) pages[i].push_back(slot * k_slot_pages + p);
            rt.reset_slot(slot);
            const bool is_base = !cfg.use_dynamic_lora || swap == 0 || loras[i] == k_no_lora;
            rt.set_slot_lora(slot, is_base ? k_no_lora : swap == 2 ? 1 - loras[i] : loras[i]);
            record(slot, rt.prefill(request(slot, 5 + 60 * slot)).last_logits_dev);
        }
        std::vector<models::PrefillRequest> packed;
        for (int slot = 0; slot < slot_count; ++slot) packed.push_back(request(slot, 9 + slot));
        const uint64_t live_graphs = perf::state().live_graph_instantiations.load();
        const auto packed_results = rt.prefill_batch(packed);
        SEPPIA_TEST_CHECK(!cfg.use_cuda_graphs || !cfg.use_dynamic_lora || &loras != rounds.data() ||
                          swap == 0 ||
                          perf::state().live_graph_instantiations.load() > live_graphs);
        for (int slot = 0; slot < slot_count; ++slot) {
            record(slot, packed_results[static_cast<std::size_t>(slot)].last_logits_dev);
        }
        const auto step = [&](int slots_in_step, int rows_per_slot) {
            std::vector<models::SlotInput> slots;
            for (int slot = 0; slot < slots_in_step; ++slot) {
                slots.push_back({.slot_id = slot,
                                 .token_id = 17 + slot,
                                 .seq_tokens = length[static_cast<std::size_t>(slot)]++,
                                 .draft_tokens = rows_per_slot - 1,
                                 .offset_rows = slot * rows_per_slot});
            }
            const int rows = slots_in_step * rows_per_slot;
            models::SlotSampling greedy{};
            greedy.params.temperature = 0.0f;
            greedy.logprobs_top_k = 1;
            const std::vector<models::SlotSampling> sampling(slots.size(), greedy);
            const auto result = rt.step_batch(
                {.bucket_slots = slots_in_step,
                 .verify_bucket_rows = rows_per_slot > 1 ? rows : 0,
                 .active_slots = slots_in_step,
                 .total_rows = rows,
                 .slots = slots,
                 .sampling = sampling,
                 .draft_token_ids = std::span(tokens).first(static_cast<std::size_t>(rows) - slots.size())});
            for (int row = 0; row < rows; ++row) {
                record(row / rows_per_slot,
                       result.logits_dev + static_cast<int64_t>(row) * result.logits_row_stride_elems);
            }
        };
        for (const auto& [slots, rows] :
             {std::pair{1, 1}, {1, 1}, {slot_count, 1}, {slot_count, 4}, {slot_count, 12}, {slot_count, 12}}) {
            step(slots, rows);
        }
        rt.set_inputs(std::span(tokens).first(4), length[0]);
        const float* const solo = rt.run_step(4);
        for (int row = 0; row < 4; ++row) record(0, solo + row * rt.vocab_size());
    }
    return out;
}

void test_qwen4_dynamic_lora_matches_folded(models::RuntimeConfig cfg, const test::TempDir& tmp) {
    constexpr std::array<SlotLoras, 2> k_mixed = {{{0, k_no_lora, 1, 0}, {1, 0, k_no_lora, 1}}};
    cfg.max_ctx_tokens = cfg.cap_ctx_tokens = 4096;
    std::vector<std::pair<std::filesystem::path, float>> adapters;
    for (const float scale : {1.0f, 0.5f}) {
        adapters.emplace_back(tmp.child(std::to_string(adapters.size()) + ".gguf"), scale);
        write_attention_lora(adapters.back().first, cfg.model, 0x4C4F5241ULL + adapters.size());
    }
    const auto distance = [](const SlotLogits& a, const SlotLogits& b) {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.values.size(); ++i) {
            sum += (a.values[i] - b.values[i]) * (a.values[i] - b.values[i]);
        }
        return std::sqrt(sum);
    };
    const auto run = [&](std::vector<std::pair<std::filesystem::path, float>> loras, bool is_dynamic) {
        cfg.loras = std::move(loras);
        cfg.use_dynamic_lora = is_dynamic;
        return logits_with_loras(cfg, k_mixed);
    };
    std::vector<SlotLogits> graph_mixed;
    for (const bool use_graphs : {true, false}) {
        cfg.use_cuda_graphs = use_graphs;
        const auto base = run({}, false);
        const std::array folded = {run({adapters[0]}, false), run({adapters[1]}, false)};
        const auto requantized = run({{adapters[0].first, 1e-6f}}, false);
        const auto mixed = run(adapters, true);
        cfg.loras = adapters;
        const std::array<SlotLoras, 3> before_and_mixed = {k_mixed[0], k_mixed[0], k_mixed[1]};
        const auto swapped = logits_with_loras(cfg, before_and_mixed, true);
        const std::size_t before = swapped.size() - mixed.size();
        const auto zero = run({{adapters[0].first, 0.0f}, {adapters[1].first, 0.0f}}, true);
        for (std::size_t i = 0; i < base.size(); ++i) {
            const auto& loras = k_mixed[i / (base.size() / k_mixed.size())];
            const int32_t lora = loras[static_cast<std::size_t>(mixed[i].slot)];
            SEPPIA_TEST_CHECK(zero[i].values == base[i].values);
            SEPPIA_TEST_CHECK(swapped[before + i].values == mixed[i].values);
            SEPPIA_TEST_CHECK(i >= before || swapped[i].values == base[i].values);
            if (lora == k_no_lora) {
                SEPPIA_TEST_CHECK(mixed[i].values == base[i].values);
            } else {
                const double requantization_error = distance(requantized[i], base[i]);
                const auto& own = folded[static_cast<std::size_t>(lora)][i];
                const auto& other = folded[static_cast<std::size_t>(1 - lora)][i];
                SEPPIA_TEST_CHECK(distance(mixed[i], own) < 4.0 * requantization_error);
                SEPPIA_TEST_CHECK(distance(mixed[i], base[i]) > 4.0 * requantization_error);
                SEPPIA_TEST_CHECK(distance(mixed[i], own) < distance(mixed[i], other));
            }
            SEPPIA_TEST_CHECK(use_graphs || distance(mixed[i], graph_mixed[i]) <
                                                4.0 * distance(requantized[i], base[i]));
        }
        graph_mixed = mixed;
    }
}

void test_qwen4_164k_int8_runtime_scratch_and_step(const GpuContext& gpu) {
    const ModelConfig m = make_tiny_164k_qwen4_cfg();
    const test::TempDir tmp("seppia_qsa_164k_issue534",
                            std::filesystem::path(os::env_var("NVME_TMP")));
    const std::filesystem::path gguf_path = tmp.child("tiny_qwen4_164k.gguf");
    write_tiny_164k_qwen4_gguf(gguf_path, m);

    models::RuntimeConfig cfg{};
    cfg.model_path = gguf_path;
    cfg.model = m;
    cfg.facts = gpu.facts;
    gpu::Overrides overrides{};
    overrides.dense = weights::DenseFormat::q8_0;
    overrides.kv = kv::Format::int8;
    cfg.profile = gpu::pick(cfg.facts, gpu::Preset::auto_pick, overrides, m);
    cfg.profile.prefill_chunk_tokens = 256;
    const auto n_layers = static_cast<std::size_t>(m.num_layers);
    cfg.policy.wproj.assign(n_layers, weights::DenseFormat::q8_0);
    cfg.policy.wo.assign(n_layers, weights::DenseFormat::q8_0);
    cfg.policy.w13_expert.assign(n_layers, weights::ExpertFormat::q8_0);
    cfg.policy.w2_expert.assign(n_layers, weights::ExpertFormat::q8_0);
    cfg.policy.head = weights::DenseFormat::q8_0;
    cfg.policy.embed = weights::DenseFormat::bf16;
    cfg.max_ctx_tokens = k_ctx_164k;
    cfg.cap_ctx_tokens = k_ctx_164k;
    cfg.use_cuda_graphs = true;
    cfg.use_pruned_unembed = false;
    cfg.enable_spec = true;

    q4::Qwen4Runtime rt(cfg, edit::Plan{});
    rt.init_batch_pool(models::PoolConfig{
        .max_slots = 2,
        .reserved_kv_pages = k_pages_164k,
        .initial_kv_pages = 32,
        .checkpoint_slots = 1,
        .max_spec_verify_rows = 48,
    });

    for (const uint8_t rows : {uint8_t{16}, uint8_t{32}, uint8_t{48}}) {
        const q4::StepGraphKey b_dense{rows, q4::StepHeadKind::dense_logits,
                                       q4::StepKind::batch_verify, q4::k_step_flag_paged, 2};
        const q4::StepGraphKey b_sparse{
            rows, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
            static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_sparse_qsa), 2};
        const std::size_t sz_bd = rt.measure_step_scratch_bytes(b_dense);
        const std::size_t sz_bs = rt.measure_step_scratch_bytes(b_sparse);
        SEPPIA_TEST_CHECK(sz_bd > 0);
        SEPPIA_TEST_EQ(sz_bd, sz_bs);

        const q4::StepGraphKey w_dense{rows, q4::StepHeadKind::dense_logits,
                                       q4::StepKind::solo_verify_only, q4::k_step_flag_paged, 1};
        const q4::StepGraphKey w_sparse{
            rows, q4::StepHeadKind::dense_logits, q4::StepKind::solo_verify_only,
            static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_sparse_qsa), 1};
        const std::size_t sz_wd = rt.measure_step_scratch_bytes(w_dense);
        const std::size_t sz_ws = rt.measure_step_scratch_bytes(w_sparse);
        SEPPIA_TEST_CHECK(sz_wd > 0);
        SEPPIA_TEST_EQ(sz_wd, sz_ws);
    }

    std::vector<int32_t> prompt(32);
    for (int i = 0; i < 32; ++i) prompt[static_cast<std::size_t>(i)] = 10 + i * 7;
    const std::array<int32_t, 4> slot0_pages = {0, 1, 2, 3};
    models::PrefillRequest req{};
    req.tokens = prompt;
    req.start_pos = 0;
    req.slot_id = 0;
    req.page_ids = slot0_pages;
    req.total_seq_tokens = static_cast<int>(prompt.size());
    req.wants_logits = true;
    const auto pres = rt.prefill(req, nullptr);
    SEPPIA_TEST_EQ(pres.processed_tokens, 32);

    std::array<kernels::SlotInput, 1> slot_in{{
        {.slot_id = 0, .token_id = 17, .seq_tokens = 32, .draft_tokens = 0, .offset_rows = 0},
    }};
    std::array<models::SlotSampling, 1> samp{};
    samp[0].params.temperature = 0.0f;
    models::BatchRequest breq{};
    breq.bucket_slots = 1;
    breq.active_slots = 1;
    breq.total_rows = 1;
    breq.slots = slot_in;
    breq.sampling = samp;
    breq.allow_graph = true;
    const auto b0 = rt.step_batch(breq);
    SEPPIA_TEST_EQ(static_cast<int>(b0.sampled_tokens.size()), 1);
    SEPPIA_TEST_CHECK(b0.sampled_tokens[0] >= 0 && b0.sampled_tokens[0] < m.vocab_size);
    slot_in[0].token_id = b0.sampled_tokens[0];
    slot_in[0].seq_tokens = 33;
    const auto b1 = rt.step_batch(breq);
    SEPPIA_TEST_EQ(static_cast<int>(b1.sampled_tokens.size()), 1);
    SEPPIA_TEST_CHECK(b1.sampled_tokens[0] >= 0 && b1.sampled_tokens[0] < m.vocab_size);
    cuda::sync_download(rt.stream());

    test_qwen4_dynamic_lora_matches_folded(cfg, tmp);
    std::printf("  qwen4_164k_int8_runtime_scratch_and_step: PASS\n");
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    GpuContext gpu;
    test_qsa_164k_wide_and_tree_select_fused_aux_poisoned(gpu);
    test_qsa_164k_paged_kv_formats_direct_store_and_decode(gpu);
    test_qsa_164k_ragged_batch_slots_and_tree_compact(gpu);
    test_gqa_prefill_sparse_int8_129k_to_164k_fallback(gpu);
    test_dflash2_164k_ring_wrap_and_segmented_tree_commit(gpu);
    test_qwen4_164k_int8_runtime_scratch_and_step(gpu);
    std::printf("qsa_164k_int8_dflash2_ring: PASS\n");
    return 0;
}
