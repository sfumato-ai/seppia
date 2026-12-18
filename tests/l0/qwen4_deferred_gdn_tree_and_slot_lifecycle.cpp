#include "l0_common.h"

#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;

namespace {

kernels::TreeSpec make_branching_tree(const std::array<int8_t, 8>& parent) {
    kernels::TreeSpec ts{};
    ts.num_nodes = 8;
    for (int i = 0; i < 8; ++i) {
        ts.parent[i] = parent[static_cast<std::size_t>(i)];
        ts.tokens[i] = 10 + i;
        int d = 0;
        int cur = i;
        while (cur > 0 && ts.parent[cur] >= 0) {
            cur = ts.parent[cur];
            ++d;
        }
        ts.depth[i] = static_cast<int8_t>(d);
        int a2 = ts.parent[i];
        int a1 = (a2 >= 0) ? ts.parent[a2] : -2;
        int a0 = (a1 >= 0) ? ts.parent[a1] : ((a2 >= 0) ? -2 : -3);
        if (a2 < 0) {
            a2 = -1;
            a1 = -2;
            a0 = -3;
        } else if (a1 < 0) {
            a1 = -1;
            a0 = -2;
        } else if (a0 < 0) {
            a0 = -1;
        }
        ts.gdn_anc[i][0] = static_cast<int8_t>(a0);
        ts.gdn_anc[i][1] = static_cast<int8_t>(a1);
        ts.gdn_anc[i][2] = static_cast<int8_t>(a2);
        ts.load_slot[i] = -1;
        ts.save_slot[i] = -1;
        ts.attn_mask[i] = 0;
    }
    int next_slot = 0;
    std::array<int8_t, 8> node_slot{};
    node_slot.fill(-1);
    for (int i = 0; i < 8; ++i) {
        bool needs_save = false;
        for (int j = i + 1; j < 8; ++j) {
            if (ts.parent[j] == i && j != i + 1) {
                needs_save = true;
                break;
            }
        }
        if (needs_save && next_slot < kernels::k_max_tree_stack) {
            ts.save_slot[i] = static_cast<int8_t>(next_slot);
            node_slot[static_cast<std::size_t>(i)] = static_cast<int8_t>(next_slot);
            ++next_slot;
        }
        if (i > 0 && ts.parent[i] != i - 1) {
            ts.load_slot[i] = node_slot[static_cast<std::size_t>(ts.parent[i])];
        }
    }
    return ts;
}

float max_abs_diff_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    float m = 0.0f;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
    }
    return m;
}

float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool test_solo_tree_two_bank_deferred(const GpuContext& ctx, Rng& rng) {
    kernels::gdn::Shape shape{};
    shape.k_heads = 4;
    shape.v_heads = 8;
    shape.head_dim = 128;
    shape.conv_k = 4;
    shape.rms_eps = 1e-6f;
    shape.head_map = kernels::gdn::HeadMap::grouped;

    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int v_heads = shape.v_heads;
    const int max_m = 8;

    auto rand_bf16 = [&](std::size_t n, float scale) {
        std::vector<__nv_bfloat16> out(n);
        for (auto& v : out) v = __float2bfloat16_rn(rng.uniform(-scale, scale));
        return out;
    };
    auto rand_f32 = [&](std::size_t n, float lo, float hi) {
        std::vector<float> out(n);
        for (float& v : out) v = rng.uniform(lo, hi);
        return out;
    };

    DeviceArray<float> d_conv_w(rand_f32(static_cast<std::size_t>(qkv_dim) * 4u, -0.3f, 0.3f));
    DeviceArray<float> d_a_log(rand_f32(static_cast<std::size_t>(v_heads), -2.0f, -0.5f));
    DeviceArray<float> d_dt_bias(rand_f32(static_cast<std::size_t>(v_heads), -0.5f, 0.5f));
    DeviceArray<float> d_norm_w(rand_f32(128u, 0.5f, 1.5f));

    std::vector<float> init_conv = rand_f32(shape.conv_state_elems(), -0.25f, 0.25f);
    std::vector<float> init_rec = rand_f32(shape.recurrent_state_elems(), -0.1f, 0.1f);

    DeviceArray<float> d_conv_bank0(init_conv);
    DeviceArray<float> d_conv_bank1(std::vector<float>(shape.conv_state_elems(), 0.0f));
    DeviceArray<float> d_rec_def(init_rec);

    DeviceArray<float> d_conv_ref(init_conv);
    DeviceArray<float> d_rec_ref(init_rec);

    DeviceArray<__nv_bfloat16> d_qkv_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_qkv_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_cin_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_cin_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_a_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * v_heads));
    DeviceArray<__nv_bfloat16> d_a_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * v_heads));
    DeviceArray<__nv_bfloat16> d_b_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * v_heads));
    DeviceArray<__nv_bfloat16> d_b_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * v_heads));

    DeviceArray<int32_t> d_counters(std::vector<int32_t>(static_cast<std::size_t>(v_heads), 0));
    DeviceArray<int32_t> d_cur_bank(std::vector<int32_t>{0});
    DeviceArray<kernels::TreeSpec> d_ts(std::vector<kernels::TreeSpec>(1));
    DeviceArray<kernels::TreeCommit> d_prev_tc(std::vector<kernels::TreeCommit>(1));
    DeviceArray<__nv_bfloat16> d_out_def(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * val_dim));
    DeviceArray<__nv_bfloat16> d_qkv_ref_tmp(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_out_ref(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_m) * val_dim));

    kernels::gdn::DeferredBanks banks{};
    banks.conv_state[0] = d_conv_bank0.get();
    banks.conv_state[1] = d_conv_bank1.get();
    banks.qkv_conv[0] = d_qkv_stash0.get();
    banks.qkv_conv[1] = d_qkv_stash1.get();
    banks.conv_in[0] = d_cin_stash0.get();
    banks.conv_in[1] = d_cin_stash1.get();
    banks.a[0] = d_a_stash0.get();
    banks.a[1] = d_a_stash1.get();
    banks.b[0] = d_b_stash0.get();
    banks.b[1] = d_b_stash1.get();
    banks.qkv_stride = qkv_dim;
    banks.ba_stride = v_heads;
    banks.cur_bank_dev = d_cur_bank.get();
    banks.prev_tree_commit = d_prev_tc.get();

    const std::array<std::array<int8_t, 8>, 4> parents = {{
        {-1, 0, 1, 2, 0, 4, 5, 4},
        {-1, 0, 1, 1, 0, 4, 5, 6},
        {-1, 0, 1, 2, 3, 4, 5, 6},
        {-1, 0, 1, 0, 3, 4, 0, 6},
    }};
    const std::array<std::vector<int>, 4> accepted_paths = {{
        {0, 4, 5, 6},
        {0, 4, 5},
        {0},
        {0, 3, 4, 5},
    }};

    bool ok = true;
    int cur_bank = 0;
    kernels::TreeCommit prev_tc{};
    for (int round = 0; round < 4; ++round) {
        const auto h_qkv = rand_bf16(static_cast<std::size_t>(max_m) * qkv_dim, 0.4f);
        const auto h_z = rand_bf16(static_cast<std::size_t>(max_m) * val_dim, 0.4f);
        const auto h_a = rand_bf16(static_cast<std::size_t>(max_m) * v_heads, 0.4f);
        const auto h_b = rand_bf16(static_cast<std::size_t>(max_m) * v_heads, 0.4f);
        DeviceArray<__nv_bfloat16> d_qkv(h_qkv);
        DeviceArray<__nv_bfloat16> d_z(h_z);
        DeviceArray<__nv_bfloat16> d_a(h_a);
        DeviceArray<__nv_bfloat16> d_b(h_b);

        const kernels::TreeSpec h_ts = make_branching_tree(parents[static_cast<std::size_t>(round)]);
        cur_bank ^= 1;
        CUDA_CHECK(cudaMemcpyAsync(d_ts.get(), &h_ts, sizeof(h_ts), cudaMemcpyHostToDevice,
                                   ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_cur_bank.get(), &cur_bank, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_prev_tc.get(), &prev_tc, sizeof(prev_tc),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        (void)kernels::gdn::conv1d_recurrent_deferred_norm_gated_q8(
            shape, d_qkv.get(), qkv_dim, d_conv_w.get(), d_a.get(), d_b.get(), d_a_log.get(),
            d_dt_bias.get(), false, d_rec_def.get(), d_z.get(), val_dim, d_norm_w.get(),
            d_out_def.get(), nullptr, nullptr, d_counters.get(), max_m, d_ts.get(), banks,
            ctx.stream.get(), v_heads);

        const auto& path = accepted_paths[static_cast<std::size_t>(round)];
        const int plen = static_cast<int>(path.size());
        std::vector<__nv_bfloat16> p_qkv(static_cast<std::size_t>(plen) * qkv_dim);
        std::vector<__nv_bfloat16> p_z(static_cast<std::size_t>(plen) * val_dim);
        std::vector<__nv_bfloat16> p_a(static_cast<std::size_t>(plen) * v_heads);
        std::vector<__nv_bfloat16> p_b(static_cast<std::size_t>(plen) * v_heads);
        for (int i = 0; i < plen; ++i) {
            const int node = path[static_cast<std::size_t>(i)];
            std::memcpy(p_qkv.data() + static_cast<std::size_t>(i) * qkv_dim,
                        h_qkv.data() + static_cast<std::size_t>(node) * qkv_dim,
                        static_cast<std::size_t>(qkv_dim) * sizeof(__nv_bfloat16));
            std::memcpy(p_z.data() + static_cast<std::size_t>(i) * val_dim,
                        h_z.data() + static_cast<std::size_t>(node) * val_dim,
                        static_cast<std::size_t>(val_dim) * sizeof(__nv_bfloat16));
            std::memcpy(p_a.data() + static_cast<std::size_t>(i) * v_heads,
                        h_a.data() + static_cast<std::size_t>(node) * v_heads,
                        static_cast<std::size_t>(v_heads) * sizeof(__nv_bfloat16));
            std::memcpy(p_b.data() + static_cast<std::size_t>(i) * v_heads,
                        h_b.data() + static_cast<std::size_t>(node) * v_heads,
                        static_cast<std::size_t>(v_heads) * sizeof(__nv_bfloat16));
        }
        DeviceArray<__nv_bfloat16> d_pqkv(p_qkv);
        DeviceArray<__nv_bfloat16> d_pz(p_z);
        DeviceArray<__nv_bfloat16> d_pa(p_a);
        DeviceArray<__nv_bfloat16> d_pb(p_b);
        kernels::gdn::conv1d_silu_strided(d_pqkv.get(), qkv_dim, d_conv_w.get(), d_conv_ref.get(),
                                          d_conv_ref.get(), d_qkv_ref_tmp.get(), plen, qkv_dim, 4,
                                          ctx.stream.get(), nullptr, -1, 0);
        const int key_dim = shape.key_dim();
        (void)kernels::gdn::recurrent_step_fused_norm_gated_q8(
            shape, d_qkv_ref_tmp.get(), d_qkv_ref_tmp.get() + key_dim,
            d_qkv_ref_tmp.get() + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, d_pa.get(), d_pb.get(),
            d_a_log.get(), d_dt_bias.get(), false, d_rec_ref.get(), d_rec_ref.get(), d_pz.get(),
            val_dim, d_norm_w.get(), d_out_ref.get(), nullptr, nullptr, d_counters.get(), plen,
            ctx.stream.get(), nullptr, -1, 0, v_heads);
        ctx.sync();

        const auto got_all = d_out_def.download();
        const auto ref_all = d_out_ref.download();
        float round_err = 0.0f;
        for (int i = 0; i < plen; ++i) {
            const int node = path[static_cast<std::size_t>(i)];
            for (int c = 0; c < val_dim; ++c) {
                const float g = __bfloat162float(
                    got_all[static_cast<std::size_t>(node) * val_dim + static_cast<std::size_t>(c)]);
                const float r = __bfloat162float(
                    ref_all[static_cast<std::size_t>(i) * val_dim + static_cast<std::size_t>(c)]);
                round_err = std::max(round_err, std::fabs(g - r));
            }
        }
        if (round_err > 5e-3f) {
            std::printf("  solo round %d max_err=%.6f\n", round, round_err);
            ok = false;
        }

        prev_tc = {};
        prev_tc.count = plen;
        for (int i = 0; i < plen; ++i) prev_tc.path[i] = static_cast<int8_t>(path[static_cast<std::size_t>(i)]);
    }

    kernels::gdn::CommitLayerDesc desc{};
    desc.qkv_conv = (cur_bank == 1) ? d_qkv_stash1.get() : d_qkv_stash0.get();
    desc.conv_in = (cur_bank == 1) ? d_cin_stash1.get() : d_cin_stash0.get();
    desc.a = (cur_bank == 1) ? d_a_stash1.get() : d_a_stash0.get();
    desc.b = (cur_bank == 1) ? d_b_stash1.get() : d_b_stash0.get();
    desc.a_log = d_a_log.get();
    desc.dt_bias = d_dt_bias.get();
    desc.conv_state = (cur_bank == 1) ? d_conv_bank1.get() : d_conv_bank0.get();
    desc.rec_state = d_rec_def.get();
    desc.qkv_stride = qkv_dim;
    desc.ba_stride = v_heads;
    desc.a_is_neg_exp = false;
    DeviceArray<kernels::gdn::CommitLayerDesc> d_desc(std::vector<kernels::gdn::CommitLayerDesc>{desc});
    CUDA_CHECK(cudaMemcpyAsync(d_prev_tc.get(), &prev_tc, sizeof(prev_tc), cudaMemcpyHostToDevice,
                               ctx.stream.get()));
    kernels::gdn::commit_all_layers(shape, d_desc.get(), 1, d_prev_tc.get(), 0, ctx.stream.get());
    if (cur_bank == 1) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_bank0.get(), d_conv_bank1.get(),
                                   shape.conv_state_elems() * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
    }
    ctx.sync();

    const float conv_err = max_abs_diff_f32(d_conv_bank0.download(), d_conv_ref.download());
    const float rec_err = max_abs_diff_f32(d_rec_def.download(), d_rec_ref.download());
    if (conv_err > 1e-4f || rec_err > 5e-3f) {
        std::printf("  solo final state err: conv=%.6f rec=%.6f\n", conv_err, rec_err);
        ok = false;
    }
    std::printf("%s solo_tree_two_bank_deferred (conv_err=%.6f rec_err=%.6f)\n",
                ok ? "PASS" : "FAIL", conv_err, rec_err);
    return ok;
}

bool test_batch_slots_two_bank_and_departure(const GpuContext& ctx, Rng& rng) {
    kernels::gdn::Shape shape{};
    shape.k_heads = 4;
    shape.v_heads = 8;
    shape.head_dim = 128;
    shape.conv_k = 4;
    shape.rms_eps = 1e-6f;
    shape.head_map = kernels::gdn::HeadMap::grouped;

    const int max_slots = 4;
    const int max_rows = 32;
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int v_heads = shape.v_heads;
    const int64_t conv_stride = static_cast<int64_t>(shape.conv_state_elems());
    const int64_t rec_stride = static_cast<int64_t>(shape.recurrent_state_elems());

    auto rand_bf16 = [&](std::size_t n, float scale) {
        std::vector<__nv_bfloat16> out(n);
        for (auto& v : out) v = __float2bfloat16_rn(rng.uniform(-scale, scale));
        return out;
    };
    auto rand_f32 = [&](std::size_t n, float lo, float hi) {
        std::vector<float> out(n);
        for (float& v : out) v = rng.uniform(lo, hi);
        return out;
    };

    DeviceArray<float> d_conv_w(rand_f32(static_cast<std::size_t>(qkv_dim) * 4u, -0.3f, 0.3f));
    DeviceArray<float> d_a_log(rand_f32(static_cast<std::size_t>(v_heads), -2.0f, -0.5f));
    DeviceArray<float> d_dt_bias(rand_f32(static_cast<std::size_t>(v_heads), -0.5f, 0.5f));
    DeviceArray<float> d_norm_w(rand_f32(128u, 0.5f, 1.5f));

    std::vector<float> init_conv = rand_f32(static_cast<std::size_t>(max_slots) * conv_stride, -0.2f, 0.2f);
    std::vector<float> init_rec = rand_f32(static_cast<std::size_t>(max_slots) * rec_stride, -0.1f, 0.1f);

    DeviceArray<float> d_conv0(init_conv);
    DeviceArray<float> d_conv1(std::vector<float>(init_conv.size(), 0.0f));
    DeviceArray<float> d_rec_def(init_rec);

    DeviceArray<float> d_conv_ref(init_conv);
    DeviceArray<float> d_rec_ref(init_rec);

    DeviceArray<__nv_bfloat16> d_qkv_s0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_qkv_s1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_cin_s0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_cin_s1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_a_s0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * v_heads));
    DeviceArray<__nv_bfloat16> d_a_s1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * v_heads));
    DeviceArray<__nv_bfloat16> d_b_s0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * v_heads));
    DeviceArray<__nv_bfloat16> d_b_s1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * v_heads));

    DeviceArray<int32_t> d_cur_bank(std::vector<int32_t>{0});
    DeviceArray<int32_t> d_prev_off(std::vector<int32_t>(static_cast<std::size_t>(max_slots), 0));
    DeviceArray<int32_t> d_prev_acc(std::vector<int32_t>(static_cast<std::size_t>(max_slots), 0));
    DeviceArray<kernels::SlotInput> d_slots(std::vector<kernels::SlotInput>(static_cast<std::size_t>(max_slots)));
    DeviceArray<int32_t> d_counters(std::vector<int32_t>(static_cast<std::size_t>(max_slots * v_heads), 0));
    DeviceArray<__nv_bfloat16> d_out_def(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * val_dim));
    DeviceArray<__nv_bfloat16> d_qkv_ref_tmp(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_out_ref(std::vector<__nv_bfloat16>(static_cast<std::size_t>(max_rows) * val_dim));

    kernels::gdn::DeferredBanks banks{};
    banks.conv_state[0] = d_conv0.get();
    banks.conv_state[1] = d_conv1.get();
    banks.qkv_conv[0] = d_qkv_s0.get();
    banks.qkv_conv[1] = d_qkv_s1.get();
    banks.conv_in[0] = d_cin_s0.get();
    banks.conv_in[1] = d_cin_s1.get();
    banks.a[0] = d_a_s0.get();
    banks.a[1] = d_a_s1.get();
    banks.b[0] = d_b_s0.get();
    banks.b[1] = d_b_s1.get();
    banks.qkv_stride = qkv_dim;
    banks.ba_stride = v_heads;
    banks.cur_bank_dev = d_cur_bank.get();
    banks.prev_slot_offsets = d_prev_off.get();
    banks.prev_slot_accepted = d_prev_acc.get();

    struct RoundCfg {
        std::array<int, 4> slot_ids;
        std::array<int, 4> drafts;
        std::array<int, 4> accepts;
        bool flush_before;
    };
    const std::array<RoundCfg, 3> rounds = {{
        {{0, 1, 2, 3}, {3, 2, 1, 4}, {3, 2, 1, 4}, false},
        {{0, 1, 2, 3}, {2, 3, 2, 1}, {2, 3, 2, 1}, false},
        {{0, 1, 2, -1}, {3, 1, 2, 0}, {2, 1, 2, 0}, true},
    }};

    bool ok = true;
    int cur_bank = 0;
    std::vector<kernels::SlotInput> prev_slots(static_cast<std::size_t>(max_slots));
    std::vector<int32_t> prev_acc_by_lane(static_cast<std::size_t>(max_slots), 0);
    std::vector<int32_t> prev_off_by_slot(static_cast<std::size_t>(max_slots), 0);
    std::vector<int32_t> prev_acc_by_slot(static_cast<std::size_t>(max_slots), 0);

    auto flush_batch = [&](int bank) {
        kernels::gdn::CommitLayerDesc desc{};
        desc.qkv_conv = (bank == 1) ? d_qkv_s1.get() : d_qkv_s0.get();
        desc.conv_in = (bank == 1) ? d_cin_s1.get() : d_cin_s0.get();
        desc.a = (bank == 1) ? d_a_s1.get() : d_a_s0.get();
        desc.b = (bank == 1) ? d_b_s1.get() : d_b_s0.get();
        desc.a_log = d_a_log.get();
        desc.dt_bias = d_dt_bias.get();
        desc.conv_state = (bank == 1) ? d_conv1.get() : d_conv0.get();
        desc.rec_state = d_rec_def.get();
        desc.qkv_stride = qkv_dim;
        desc.ba_stride = v_heads;
        desc.a_is_neg_exp = false;
        desc.conv_slot_stride_elems = conv_stride;
        desc.rec_slot_stride_elems = rec_stride;
        DeviceArray<kernels::gdn::CommitLayerDesc> d_desc(std::vector<kernels::gdn::CommitLayerDesc>{desc});
        DeviceArray<kernels::SlotInput> d_fslots(prev_slots);
        DeviceArray<int32_t> d_facc(prev_acc_by_lane);
        kernels::gdn::commit_all_layers_slots(shape, d_desc.get(), 1, d_fslots.get(), d_facc.get(),
                                              max_slots, ctx.stream.get());
        if (bank == 1) {
            for (int b = 0; b < max_slots; ++b) {
                const int sid = prev_slots[static_cast<std::size_t>(b)].slot_id;
                if (sid < 0) continue;
                const std::size_t off = static_cast<std::size_t>(sid) *
                                        static_cast<std::size_t>(conv_stride);
                CUDA_CHECK(cudaMemcpyAsync(d_conv0.get() + off, d_conv1.get() + off,
                                           static_cast<std::size_t>(conv_stride) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
            }
        }
        std::fill(prev_off_by_slot.begin(), prev_off_by_slot.end(), 0);
        std::fill(prev_acc_by_slot.begin(), prev_acc_by_slot.end(), 0);
        cur_bank = 0;
    };

    for (int r = 0; r < 3; ++r) {
        const RoundCfg& rc = rounds[static_cast<std::size_t>(r)];
        if (rc.flush_before) flush_batch(cur_bank);

        std::vector<kernels::SlotInput> h_slots(static_cast<std::size_t>(max_slots));
        int off = 0;
        for (int b = 0; b < max_slots; ++b) {
            h_slots[static_cast<std::size_t>(b)].slot_id = rc.slot_ids[static_cast<std::size_t>(b)];
            h_slots[static_cast<std::size_t>(b)].draft_tokens = rc.drafts[static_cast<std::size_t>(b)];
            h_slots[static_cast<std::size_t>(b)].offset_rows = off;
            if (rc.slot_ids[static_cast<std::size_t>(b)] >= 0) {
                off += 1 + rc.drafts[static_cast<std::size_t>(b)];
            }
        }
        const int total_rows = off;
        const auto h_qkv = rand_bf16(static_cast<std::size_t>(total_rows) * qkv_dim, 0.35f);
        const auto h_z = rand_bf16(static_cast<std::size_t>(total_rows) * val_dim, 0.35f);
        const auto h_a = rand_bf16(static_cast<std::size_t>(total_rows) * v_heads, 0.35f);
        const auto h_b = rand_bf16(static_cast<std::size_t>(total_rows) * v_heads, 0.35f);
        DeviceArray<__nv_bfloat16> d_qkv(h_qkv);
        DeviceArray<__nv_bfloat16> d_z(h_z);
        DeviceArray<__nv_bfloat16> d_a(h_a);
        DeviceArray<__nv_bfloat16> d_b(h_b);

        cur_bank ^= 1;
        CUDA_CHECK(cudaMemcpyAsync(d_slots.get(), h_slots.data(),
                                   h_slots.size() * sizeof(kernels::SlotInput),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_cur_bank.get(), &cur_bank, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_prev_off.get(), prev_off_by_slot.data(),
                                   prev_off_by_slot.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_prev_acc.get(), prev_acc_by_slot.data(),
                                   prev_acc_by_slot.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        (void)kernels::gdn::conv1d_recurrent_deferred_norm_gated_slots(
            shape, d_qkv.get(), qkv_dim, d_conv_w.get(), conv_stride, d_a.get(), d_b.get(),
            d_a_log.get(), d_dt_bias.get(), false, d_rec_def.get(), rec_stride, d_z.get(), val_dim,
            d_norm_w.get(), d_out_def.get(), nullptr, nullptr, d_counters.get(), d_slots.get(),
            max_slots, total_rows, banks, ctx.stream.get(), v_heads);

        const int key_dim = shape.key_dim();
        for (int b = 0; b < max_slots; ++b) {
            const int sid = rc.slot_ids[static_cast<std::size_t>(b)];
            if (sid < 0) continue;
            const int row0 = h_slots[static_cast<std::size_t>(b)].offset_rows;
            const int acc = rc.accepts[static_cast<std::size_t>(b)];
            float* const cs_ref = d_conv_ref.get() + static_cast<std::size_t>(sid) * conv_stride;
            float* const rs_ref = d_rec_ref.get() + static_cast<std::size_t>(sid) * rec_stride;
            kernels::gdn::conv1d_silu_strided(
                d_qkv.get() + static_cast<std::size_t>(row0) * qkv_dim, qkv_dim, d_conv_w.get(),
                cs_ref, cs_ref, d_qkv_ref_tmp.get() + static_cast<std::size_t>(row0) * qkv_dim, acc,
                qkv_dim, 4, ctx.stream.get(), nullptr, -1, 0);
            (void)kernels::gdn::recurrent_step_fused_norm_gated_q8(
                shape, d_qkv_ref_tmp.get() + static_cast<std::size_t>(row0) * qkv_dim,
                d_qkv_ref_tmp.get() + static_cast<std::size_t>(row0) * qkv_dim + key_dim,
                d_qkv_ref_tmp.get() + static_cast<std::size_t>(row0) * qkv_dim + 2 * key_dim,
                qkv_dim, qkv_dim, qkv_dim, d_a.get() + static_cast<std::size_t>(row0) * v_heads,
                d_b.get() + static_cast<std::size_t>(row0) * v_heads, d_a_log.get(),
                d_dt_bias.get(), false, rs_ref, rs_ref,
                d_z.get() + static_cast<std::size_t>(row0) * val_dim, val_dim, d_norm_w.get(),
                d_out_ref.get() + static_cast<std::size_t>(row0) * val_dim, nullptr, nullptr,
                d_counters.get(), acc, ctx.stream.get(), nullptr, -1, 0, v_heads);
        }
        ctx.sync();

        const auto got_all = d_out_def.download();
        const auto ref_all = d_out_ref.download();
        float round_err = 0.0f;
        for (int b = 0; b < max_slots; ++b) {
            const int sid = rc.slot_ids[static_cast<std::size_t>(b)];
            if (sid < 0) continue;
            const int row0 = h_slots[static_cast<std::size_t>(b)].offset_rows;
            const int acc = rc.accepts[static_cast<std::size_t>(b)];
            const auto off_e = static_cast<std::size_t>(row0) * val_dim;
            const auto len_e = static_cast<std::size_t>(acc) * val_dim;
            std::vector<__nv_bfloat16> g_slice(got_all.begin() + static_cast<std::ptrdiff_t>(off_e),
                                               got_all.begin() + static_cast<std::ptrdiff_t>(off_e + len_e));
            std::vector<__nv_bfloat16> r_slice(ref_all.begin() + static_cast<std::ptrdiff_t>(off_e),
                                               ref_all.begin() + static_cast<std::ptrdiff_t>(off_e + len_e));
            round_err = std::max(round_err, max_abs_diff_bf16(g_slice, r_slice));
        }
        if (round_err > 5e-3f) {
            std::printf("  batch round %d max_err=%.6f\n", r, round_err);
            ok = false;
        }

        prev_slots = h_slots;
        std::fill(prev_off_by_slot.begin(), prev_off_by_slot.end(), 0);
        std::fill(prev_acc_by_slot.begin(), prev_acc_by_slot.end(), 0);
        for (int b = 0; b < max_slots; ++b) {
            const int sid = rc.slot_ids[static_cast<std::size_t>(b)];
            prev_acc_by_lane[static_cast<std::size_t>(b)] = rc.accepts[static_cast<std::size_t>(b)];
            if (sid >= 0) {
                prev_off_by_slot[static_cast<std::size_t>(sid)] = h_slots[static_cast<std::size_t>(b)].offset_rows;
                prev_acc_by_slot[static_cast<std::size_t>(sid)] = rc.accepts[static_cast<std::size_t>(b)];
            }
        }
    }

    flush_batch(cur_bank);
    ctx.sync();

    const float conv_err = max_abs_diff_f32(d_conv0.download(), d_conv_ref.download());
    const float rec_err = max_abs_diff_f32(d_rec_def.download(), d_rec_ref.download());
    if (conv_err > 1e-4f || rec_err > 5e-3f) {
        std::printf("  batch final state err: conv=%.6f rec=%.6f\n", conv_err, rec_err);
        ok = false;
    }
    std::printf("%s batch_slots_two_bank_and_departure (conv_err=%.6f rec_err=%.6f)\n",
                ok ? "PASS" : "FAIL", conv_err, rec_err);
    return ok;
}

bool test_back_to_back_pinned_flush_h2d_race(const GpuContext& ctx, Rng& rng) {
    kernels::gdn::Shape shape{};
    shape.k_heads = 4;
    shape.v_heads = 8;
    shape.head_dim = 128;
    shape.conv_k = 4;
    shape.rms_eps = 1e-6f;
    shape.head_map = kernels::gdn::HeadMap::grouped;

    constexpr int k_slots = 16;
    constexpr int k_tokens = 12;
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int v_heads = shape.v_heads;
    const int key_dim = shape.key_dim();
    const int64_t conv_stride = static_cast<int64_t>(shape.conv_state_elems());
    const int64_t rec_stride = static_cast<int64_t>(shape.recurrent_state_elems());

    auto rand_bf16 = [&](std::size_t n, float scale) {
        std::vector<__nv_bfloat16> out(n);
        for (auto& v : out) v = __float2bfloat16_rn(rng.uniform(-scale, scale));
        return out;
    };
    auto rand_f32 = [&](std::size_t n, float lo, float hi) {
        std::vector<float> out(n);
        for (float& v : out) v = rng.uniform(lo, hi);
        return out;
    };

    DeviceArray<float> d_conv_w(rand_f32(static_cast<std::size_t>(qkv_dim) * 4u, -0.3f, 0.3f));
    DeviceArray<float> d_a_log(rand_f32(static_cast<std::size_t>(v_heads), -2.0f, -0.5f));
    DeviceArray<float> d_dt_bias(rand_f32(static_cast<std::size_t>(v_heads), -0.5f, 0.5f));
    DeviceArray<float> d_norm_w(rand_f32(128u, 0.5f, 1.5f));

    std::vector<float> init_conv = rand_f32(static_cast<std::size_t>(k_slots) * conv_stride, -0.25f, 0.25f);
    std::vector<float> init_rec = rand_f32(static_cast<std::size_t>(k_slots) * rec_stride, -0.1f, 0.1f);
    DeviceArray<float> d_conv0(init_conv);
    DeviceArray<float> d_conv1(std::vector<float>(init_conv.size(), 0.0f));
    DeviceArray<float> d_rec_def(init_rec);
    DeviceArray<float> d_conv_ref(init_conv);
    DeviceArray<float> d_rec_ref(init_rec);

    DeviceArray<__nv_bfloat16> d_qkv_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_qkv_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_cin_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_cin_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_a_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * v_heads));
    DeviceArray<__nv_bfloat16> d_a_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * v_heads));
    DeviceArray<__nv_bfloat16> d_b_stash0(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * v_heads));
    DeviceArray<__nv_bfloat16> d_b_stash1(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * v_heads));

    DeviceArray<int32_t> d_counters(std::vector<int32_t>(static_cast<std::size_t>(v_heads), 0));
    DeviceArray<int32_t> d_cur_bank(std::vector<int32_t>{1});
    DeviceArray<int32_t> d_prev_off(std::vector<int32_t>(k_slots, 0));
    DeviceArray<int32_t> d_prev_acc(std::vector<int32_t>(k_slots, 0));
    DeviceArray<kernels::SlotInput> d_step_slot(std::vector<kernels::SlotInput>(1));
    DeviceArray<kernels::SlotInput> d_flush_slot(std::vector<kernels::SlotInput>(1));
    DeviceArray<int32_t> d_flush_acc(std::vector<int32_t>(1, 0));
    DeviceArray<__nv_bfloat16> d_out_def(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * val_dim));
    DeviceArray<__nv_bfloat16> d_qkv_ref_tmp(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * qkv_dim));
    DeviceArray<__nv_bfloat16> d_out_ref(std::vector<__nv_bfloat16>(static_cast<std::size_t>(k_tokens) * val_dim));

    std::vector<DeviceArray<__nv_bfloat16>> d_qkv_all;
    std::vector<DeviceArray<__nv_bfloat16>> d_z_all;
    std::vector<DeviceArray<__nv_bfloat16>> d_a_all;
    std::vector<DeviceArray<__nv_bfloat16>> d_b_all;
    d_qkv_all.reserve(k_slots);
    d_z_all.reserve(k_slots);
    d_a_all.reserve(k_slots);
    d_b_all.reserve(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        d_qkv_all.emplace_back(rand_bf16(static_cast<std::size_t>(k_tokens) * qkv_dim, 0.35f));
        d_z_all.emplace_back(rand_bf16(static_cast<std::size_t>(k_tokens) * val_dim, 0.35f));
        d_a_all.emplace_back(rand_bf16(static_cast<std::size_t>(k_tokens) * v_heads, 0.35f));
        d_b_all.emplace_back(rand_bf16(static_cast<std::size_t>(k_tokens) * v_heads, 0.35f));
    }

    kernels::gdn::DeferredBanks banks{};
    banks.conv_state[0] = d_conv0.get();
    banks.conv_state[1] = d_conv1.get();
    banks.qkv_conv[0] = d_qkv_stash0.get();
    banks.qkv_conv[1] = d_qkv_stash1.get();
    banks.conv_in[0] = d_cin_stash0.get();
    banks.conv_in[1] = d_cin_stash1.get();
    banks.a[0] = d_a_stash0.get();
    banks.a[1] = d_a_stash1.get();
    banks.b[0] = d_b_stash0.get();
    banks.b[1] = d_b_stash1.get();
    banks.qkv_stride = qkv_dim;
    banks.ba_stride = v_heads;
    banks.cur_bank_dev = d_cur_bank.get();
    banks.prev_slot_offsets = d_prev_off.get();
    banks.prev_slot_accepted = d_prev_acc.get();

    kernels::gdn::CommitLayerDesc desc{};
    desc.qkv_conv = d_qkv_stash1.get();
    desc.conv_in = d_cin_stash1.get();
    desc.a = d_a_stash1.get();
    desc.b = d_b_stash1.get();
    desc.a_log = d_a_log.get();
    desc.dt_bias = d_dt_bias.get();
    desc.conv_state = d_conv1.get();
    desc.rec_state = d_rec_def.get();
    desc.qkv_stride = qkv_dim;
    desc.ba_stride = v_heads;
    desc.a_is_neg_exp = false;
    desc.conv_slot_stride_elems = conv_stride;
    desc.rec_slot_stride_elems = rec_stride;
    DeviceArray<kernels::gdn::CommitLayerDesc> d_desc(std::vector<kernels::gdn::CommitLayerDesc>{desc});

    auto pin_opt = cuda::try_pin(sizeof(kernels::SlotInput) * 2u + sizeof(int32_t));
    cuda::PinnedHost pinned =
        pin_opt ? std::move(*pin_opt)
                : cuda::PinnedHost::unpinned(sizeof(kernels::SlotInput) * 2u + sizeof(int32_t));
    auto* const h_step_slot = reinterpret_cast<kernels::SlotInput*>(pinned.data());
    auto* const h_flush_slot = h_step_slot + 1;
    auto* const h_flush_acc = reinterpret_cast<int32_t*>(h_flush_slot + 1);

    cuda::Event ev_step_h2d = cuda::Event::create();
    cuda::Event ev_flush_h2d = cuda::Event::create();
    bool step_inflight = false;
    bool flush_inflight = false;
    cudaStream_t s = ctx.stream.get();

    for (int sid = 0; sid < k_slots; ++sid) {
        if (step_inflight) {
            cuda::sync_stage(ev_step_h2d);
            step_inflight = false;
        }
        *h_step_slot = kernels::SlotInput{
            .slot_id = sid,
            .token_id = 0,
            .seq_tokens = 32 + sid,
            .new_page_id = -1,
            .new_logical_page = -1,
            .draft_tokens = k_tokens - 1,
            .offset_rows = 0,
        };
        CUDA_CHECK(cudaMemcpyAsync(d_step_slot.get(), h_step_slot, sizeof(kernels::SlotInput),
                                   cudaMemcpyHostToDevice, s));
        ev_step_h2d.record(s);
        step_inflight = true;

        (void)kernels::gdn::conv1d_recurrent_deferred_norm_gated_slots(
            shape, d_qkv_all[static_cast<std::size_t>(sid)].get(), qkv_dim, d_conv_w.get(),
            conv_stride, d_a_all[static_cast<std::size_t>(sid)].get(),
            d_b_all[static_cast<std::size_t>(sid)].get(), d_a_log.get(), d_dt_bias.get(), false,
            d_rec_def.get(), rec_stride, d_z_all[static_cast<std::size_t>(sid)].get(), val_dim,
            d_norm_w.get(), d_out_def.get(), nullptr, nullptr, d_counters.get(), d_step_slot.get(),
            1, k_tokens, banks, s, v_heads);

        if (flush_inflight) {
            cuda::sync_stage(ev_flush_h2d);
            flush_inflight = false;
        }
        *h_flush_slot = *h_step_slot;
        *h_flush_acc = k_tokens;
        CUDA_CHECK(cudaMemcpyAsync(d_flush_slot.get(), h_flush_slot, sizeof(kernels::SlotInput),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_flush_acc.get(), h_flush_acc, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        ev_flush_h2d.record(s);
        flush_inflight = true;

        kernels::gdn::commit_all_layers_slots(shape, d_desc.get(), 1, d_flush_slot.get(),
                                              d_flush_acc.get(), 1, s);
        const std::size_t off = static_cast<std::size_t>(sid) * static_cast<std::size_t>(conv_stride);
        CUDA_CHECK(cudaMemcpyAsync(d_conv0.get() + off, d_conv1.get() + off,
                                   static_cast<std::size_t>(conv_stride) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
    }

    for (int sid = 0; sid < k_slots; ++sid) {
        const auto su = static_cast<std::size_t>(sid);
        float* const cs_ref = d_conv_ref.get() + su * static_cast<std::size_t>(conv_stride);
        float* const rs_ref = d_rec_ref.get() + su * static_cast<std::size_t>(rec_stride);
        kernels::gdn::conv1d_silu_strided(d_qkv_all[su].get(), qkv_dim, d_conv_w.get(), cs_ref,
                                          cs_ref, d_qkv_ref_tmp.get(), k_tokens, qkv_dim, 4, s,
                                          nullptr, -1, 0);
        (void)kernels::gdn::recurrent_step_fused_norm_gated_q8(
            shape, d_qkv_ref_tmp.get(), d_qkv_ref_tmp.get() + key_dim,
            d_qkv_ref_tmp.get() + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, d_a_all[su].get(),
            d_b_all[su].get(), d_a_log.get(), d_dt_bias.get(), false, rs_ref, rs_ref,
            d_z_all[su].get(), val_dim, d_norm_w.get(), d_out_ref.get(), nullptr, nullptr,
            d_counters.get(), k_tokens, s, nullptr, -1, 0, v_heads);
    }
    ctx.sync();

    const float conv_err = max_abs_diff_f32(d_conv0.download(), d_conv_ref.download());
    const float rec_err = max_abs_diff_f32(d_rec_def.download(), d_rec_ref.download());
    const bool ok = (conv_err <= 1e-4f) && (rec_err <= 5e-3f);
    std::printf("%s back_to_back_pinned_flush_h2d_race (conv_err=%.6f rec_err=%.6f)\n",
                ok ? "PASS" : "FAIL", conv_err, rec_err);
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    GpuContext ctx;
    Rng rng(0x5E991A22ULL);
    bool ok = true;
    ok &= test_solo_tree_two_bank_deferred(ctx, rng);
    ok &= test_batch_slots_two_bank_and_departure(ctx, rng);
    ok &= test_back_to_back_pinned_flush_h2d_race(ctx, rng);
    return ok ? 0 : 1;
}
