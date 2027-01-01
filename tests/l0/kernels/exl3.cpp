#include "l0_harness.h"

#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "nn/moe.h"
#include "models/qwen4/kernels.h"
#include "seppia/gpu.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace kdense = seppia::kernels::dense;
namespace kmoe = seppia::kernels::moe;
namespace kq4 = seppia::models::qwen4::kernels;

namespace {

inline float decode_mcg_state(uint32_t s) noexcept {
    const uint32_t x = ((s * weights::k_exl3_mcg_mult) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float lo = f16_to_f32(static_cast<uint16_t>(x & 0xFFFFu));
    const float hi = f16_to_f32(static_cast<uint16_t>(x >> 16));
    return f16_to_f32(f32_to_f16(lo + hi));
}

void fwht128_f64(double* x) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

void decode_tile_mcg(const uint32_t* tile, int bits, double out_16x16[16][16]) noexcept {
    const int total_bits = 256 * bits;
    auto get_bit_be = [&](int pos) -> uint32_t {
        const int m = ((pos % total_bits) + total_bits) % total_bits;
        return (tile[m >> 5] >> (31 - (m & 31))) & 1u;
    };
    for (int lane = 0; lane < 32; ++lane) {
        const int r_lo = 2 * (lane & 3);
        const int c0 = lane >> 2;
        for (int j = 0; j < 8; ++j) {
            const int idx = lane * 8 + j;
            const int end = (idx + 1) * bits - 1;
            uint32_t st = 0u;
            for (int b = 0; b < 16; ++b) {
                st = (st << 1) | get_bit_be(end - 15 + b);
            }
            const int r = r_lo + (j & 1) + 8 * ((j >> 1) & 1);
            const int c = c0 + 8 * (j >> 2);
            out_16x16[r][c] = static_cast<double>(decode_mcg_state(st));
        }
    }
}

std::vector<double> reconstruct_dense_ref_f64(const std::vector<uint32_t>& trellis,
                                              const std::vector<uint16_t>& suh,
                                              const std::vector<uint16_t>& svh, int rows, int cols,
                                              int bits) {
    const int kt = cols / 16;
    const int nt = rows / 16;
    const int tw = 8 * bits;
    std::vector<double> w_kn(static_cast<std::size_t>(cols) * rows, 0.0);
    double t16[16][16];
    for (int k = 0; k < kt; ++k) {
        for (int n = 0; n < nt; ++n) {
            const std::size_t off = (static_cast<std::size_t>(k) * nt + n) * tw;
            decode_tile_mcg(trellis.data() + off, bits, t16);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    w_kn[static_cast<std::size_t>(k * 16 + r) * rows + (n * 16 + c)] = t16[r][c];
                }
            }
        }
    }
    for (int r = 0; r < cols; ++r) {
        for (int n0 = 0; n0 < rows; n0 += 128) {
            double* row = w_kn.data() + static_cast<std::size_t>(r) * rows + n0;
            fwht128_f64(row);
            for (int j = 0; j < 128; ++j) row[j] *= static_cast<double>(f16_to_f32(svh[n0 + j]));
        }
    }
    std::vector<double> col_tmp(128);
    std::vector<double> w_nk(static_cast<std::size_t>(rows) * cols, 0.0);
    for (int c = 0; c < rows; ++c) {
        for (int k0 = 0; k0 < cols; k0 += 128) {
            for (int j = 0; j < 128; ++j) {
                col_tmp[j] = w_kn[static_cast<std::size_t>(k0 + j) * rows + c];
            }
            fwht128_f64(col_tmp.data());
            for (int j = 0; j < 128; ++j) {
                w_nk[static_cast<std::size_t>(c) * cols + (k0 + j)] =
                    col_tmp[j] * static_cast<double>(f16_to_f32(suh[k0 + j]));
            }
        }
    }
    return w_nk;
}

std::vector<uint32_t> make_trellis(LockGen& gen, std::size_t n_words) {
    std::vector<uint32_t> out(n_words);
    for (uint32_t& w : out) w = static_cast<uint32_t>(gen.next());
    return out;
}

std::vector<uint16_t> make_had_scales(LockGen& gen, int n, float mag = 0.08f) {
    std::vector<uint16_t> out(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float sign = (gen.next() & 1u) ? 1.0f : -1.0f;
        const float v = sign * mag * (0.6f + 0.8f * std::fabs(gen.unit()));
        out[static_cast<std::size_t>(i)] = f32_to_f16(v);
    }
    return out;
}

void dirty_fill(DeviceArray<uint8_t>& buf, cudaStream_t stream) {
    if (buf.count() > 0) CUDA_CHECK(cudaMemsetAsync(buf.get(), 0xA5, buf.count(), stream));
}

void test_dense_suite(const gpu::Facts& facts, cudaStream_t stream, bool fast) {
    LockGen gen(0xE13D0001ULL);
    const std::vector<int> bit_list = fast ? std::vector<int>{2, 4} : std::vector<int>{2, 3, 4, 6, 8};
    for (int bits : bit_list) {
        const int rows = 512;
        const int cols = 512;
        const std::size_t words = static_cast<std::size_t>(cols / 16) * (rows / 16) * (8 * bits);
        const auto h_tr = make_trellis(gen, words);
        const auto h_suh = make_had_scales(gen, cols, 0.25f);
        const auto h_svh = make_had_scales(gen, rows, 0.25f);
        const auto h_bias = make_had_scales(gen, rows, 0.05f);
        const auto w_ref = reconstruct_dense_ref_f64(h_tr, h_suh, h_svh, rows, cols, bits);

        DeviceArray<uint32_t> d_tr(h_tr);
        DeviceArray<uint32_t> d_strip(words);
        DeviceArray<uint16_t> d_suh(h_suh);
        DeviceArray<uint16_t> d_svh(h_svh);
        DeviceArray<uint16_t> d_bias(h_bias);
        kdense::exl3_repack_strips(d_tr.get(), d_strip.get(), rows, cols, bits, stream);

        weights::Dense w_nat{d_tr.get(), d_suh.get(), d_svh.get(), nullptr, rows, cols, 128,
                             weights::QuantFormat::exl3, static_cast<uint8_t>(bits),
                             static_cast<uint8_t>(weights::Exl3Codebook::mcg), 0u};
        weights::Dense w_str = w_nat;
        w_str.data = d_strip.get();
        w_str.exl3_flags = weights::k_exl3_flag_strips;

        DeviceArray<float> d_rec(static_cast<std::size_t>(rows) * cols);
        kdense::exl3_dequant_rows_f32(w_nat, d_rec.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_CHECK(max_abs(d_rec.download(), w_ref) < 2e-5);

        kdense::exl3_dequant_rows_f32(w_str, d_rec.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_CHECK(max_abs(d_rec.download(), w_ref) < 2e-5);

        DeviceArray<uint16_t> d_bf16(static_cast<std::size_t>(rows) * cols);
        kdense::exl3_dequant_rows_bf16(w_str, d_bf16.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_bf16 = d_bf16.download();
        for (std::size_t i = 0; i < h_bf16.size(); ++i) {
            SEPPIA_TEST_NEAR(bf16_to_f32(h_bf16[i]), w_ref[i], 2e-3);
        }

        const std::size_t stage_b = kdense::exl3_dequant_fp8_stage_bytes(w_str);
        DeviceArray<uint8_t> d_stage(stage_b);
        DeviceArray<uint8_t> d_fp8(static_cast<std::size_t>(rows) * cols);
        DeviceArray<float> d_sc(rows);
        kdense::exl3_dequant_fp8_rows(w_str, d_fp8.get(), d_sc.get(), d_stage.get(), stage_b, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_sc = d_sc.download();
        for (float s : h_sc) SEPPIA_TEST_CHECK(std::isfinite(s) && s > 0.0f);

        const std::vector<int> m_list =
            fast ? std::vector<int>{1, 7} : std::vector<int>{1, 4, 7, 8, 12, 19};
        for (int m : m_list) {
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * cols, 1.0f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<float> d_yf(static_cast<std::size_t>(m) * rows);
            const std::size_t ws_b = kdense::exl3_gemv_scratch_bytes(m, w_str, facts.sms);
            SEPPIA_TEST_CHECK(ws_b > 0);
            DeviceArray<uint8_t> d_ws(ws_b);
            dirty_fill(d_ws, stream);
            kdense::exl3_gemv(d_x.get(), m, w_str, d_yf.get(), nullptr, d_ws.get(), ws_b,
                              facts.sms, stream, d_bias.get());
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<double> y_ref(static_cast<std::size_t>(m) * rows, 0.0);
            for (int r = 0; r < m; ++r) {
                for (int n = 0; n < rows; ++n) {
                    double acc = static_cast<double>(f16_to_f32(h_bias[n]));
                    for (int k = 0; k < cols; ++k) {
                        acc += static_cast<double>(h_xf[static_cast<std::size_t>(r) * cols + k]) *
                               w_ref[static_cast<std::size_t>(n) * cols + k];
                    }
                    y_ref[static_cast<std::size_t>(r) * rows + n] = acc;
                }
            }
            SEPPIA_TEST_CHECK(max_abs(d_yf.download(), y_ref) < 2e-2);

            if (m == 1 || m == 4) {
                DeviceArray<uint16_t> d_yb(static_cast<std::size_t>(m) * rows);
                dirty_fill(d_ws, stream);
                kdense::exl3_gemv(d_x.get(), m, w_str, nullptr, d_yb.get(), d_ws.get(), ws_b,
                                  facts.sms, stream, d_bias.get());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto h_yb = d_yb.download();
                for (std::size_t i = 0; i < h_yb.size(); ++i) {
                    SEPPIA_TEST_NEAR(bf16_to_f32(h_yb[i]), y_ref[i], 3e-2);
                }
            }

            if (m == 7) {
                const int top_k = 8;
                const int valid_vocab = rows - 19;
                const std::vector<int32_t> h_smap{3, 1, 0};
                DeviceArray<int32_t> d_smap(h_smap);
                weights::Dense w_map = w_str;
                w_map.strip_map = d_smap.get();
                w_map.map_strips = static_cast<int>(h_smap.size());
                const int nb = kdense::exl3_gemv_topk_blocks(w_map, valid_vocab);
                SEPPIA_TEST_EQ(nb, 3);
                DeviceArray<float> d_sv(static_cast<std::size_t>(m) * nb * top_k);
                DeviceArray<int32_t> d_si(static_cast<std::size_t>(m) * nb * top_k);
                const std::size_t tws_b =
                    kdense::exl3_gemv_scratch_bytes(m, w_map, facts.sms, valid_vocab);
                DeviceArray<uint8_t> d_tws(tws_b);
                dirty_fill(d_tws, stream);
                kdense::exl3_gemv_topk(d_x.get(), m, w_map, valid_vocab, top_k, d_sv.get(),
                                       d_si.get(), d_tws.get(), tws_b, facts.sms, stream,
                                       d_bias.get());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto got_v = d_sv.download();
                const auto got_i = d_si.download();
                for (int r = 0; r < m; ++r) {
                    for (int si = 0; si < nb; ++si) {
                        const int phys_s = h_smap[static_cast<std::size_t>(si)];
                        std::vector<std::pair<double, int32_t>> cand;
                        for (int j = 0; j < 128; ++j) {
                            const int32_t gid = phys_s * 128 + j;
                            if (gid < valid_vocab) {
                                cand.emplace_back(
                                    y_ref[static_cast<std::size_t>(r) * rows + gid], gid);
                            }
                        }
                        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                            return a.first != b.first ? a.first > b.first : a.second < b.second;
                        });
                        const std::size_t base =
                            (static_cast<std::size_t>(r) * nb + si) * top_k;
                        for (int k = 0; k < top_k; ++k) {
                            SEPPIA_TEST_CHECK(got_i[base + k] < valid_vocab);
                            SEPPIA_TEST_NEAR(got_v[base + k], cand[static_cast<std::size_t>(k)].first,
                                             2e-2);
                        }
                    }
                }
            }
        }

        const std::size_t qs_b = static_cast<std::size_t>(rows) * cols;
        const std::size_t ds_b = static_cast<std::size_t>(rows) * (cols / 32);
        DeviceArray<int8_t> d_qs(qs_b);
        DeviceArray<uint16_t> d_ds(ds_b);
        DeviceArray<float> d_f32_st(std::size_t{256} * cols);
        auto d_bad = DeviceArray<uint32_t>::zeroed(1);
        kdense::exl3_transcode_dense_chunked(w_nat, d_qs.get(), d_ds.get(), d_f32_st.get(),
                                             d_f32_st.bytes(), d_bad.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_EQ(d_bad.download()[0], uint32_t{0});
        const auto h_qs = d_qs.download();
        const auto h_ds = d_ds.download();
        double worst_q8 = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
                const float d = f16_to_f32(h_ds[idx / 32]);
                const double dq = static_cast<double>(h_qs[idx]) * static_cast<double>(d);
                worst_q8 = std::max(worst_q8, std::fabs(dq - w_ref[idx]));
            }
        }
        SEPPIA_TEST_CHECK(worst_q8 < 5e-3);

        DeviceArray<uint8_t> tiny(16);
        DeviceArray<uint16_t> dx1(cols);
        DeviceArray<float> dy1(rows);
        SEPPIA_TEST_THROWS(kdense::exl3_gemv(dx1.get(), 1, w_str, dy1.get(), nullptr, tiny.get(),
                                             16, facts.sms, stream),
                           std::runtime_error);
    }
}

void test_moe_v2_and_hc_suite(const gpu::Facts& facts, cudaStream_t stream) {
    LockGen gen(0xE13E0002ULL);
    const int experts = 4;
    const int hidden = 256;
    const int inter = 256;
    const int top_k = 2;
    const std::size_t gu_words = static_cast<std::size_t>(hidden / 16) * (inter / 16) * 32;
    const std::size_t dn_words = static_cast<std::size_t>(inter / 16) * (hidden / 16) * 32;

    const auto h_w13_raw = make_trellis(gen, static_cast<std::size_t>(experts) * 2 * gu_words);
    const auto h_w2_raw = make_trellis(gen, static_cast<std::size_t>(experts) * dn_words);
    const auto h_w13_suh = make_had_scales(gen, hidden, 0.20f);
    const auto h_w13_svh = make_had_scales(gen, experts * 2 * inter, 0.20f);
    const auto h_w2_suh = make_had_scales(gen, experts * inter, 0.20f);
    const auto h_w2_svh = make_had_scales(gen, experts * hidden, 0.20f);

    std::vector<std::vector<double>> wg_ref(experts), wu_ref(experts), wd_ref(experts);
    for (int e = 0; e < experts; ++e) {
        auto ei = static_cast<std::size_t>(e);
        std::vector<uint32_t> tg(h_w13_raw.begin() + (2 * ei) * gu_words,
                                 h_w13_raw.begin() + (2 * ei + 1) * gu_words);
        std::vector<uint32_t> tu(h_w13_raw.begin() + (2 * ei + 1) * gu_words,
                                 h_w13_raw.begin() + (2 * ei + 2) * gu_words);
        std::vector<uint32_t> td(h_w2_raw.begin() + ei * dn_words,
                                 h_w2_raw.begin() + (ei + 1) * dn_words);
        std::vector<uint16_t> sg(h_w13_svh.begin() + (2 * ei) * inter,
                                 h_w13_svh.begin() + (2 * ei + 1) * inter);
        std::vector<uint16_t> su(h_w13_svh.begin() + (2 * ei + 1) * inter,
                                 h_w13_svh.begin() + (2 * ei + 2) * inter);
        std::vector<uint16_t> sd_i(h_w2_suh.begin() + ei * inter,
                                   h_w2_suh.begin() + (ei + 1) * inter);
        std::vector<uint16_t> sd_o(h_w2_svh.begin() + ei * hidden,
                                   h_w2_svh.begin() + (ei + 1) * hidden);
        wg_ref[ei] = reconstruct_dense_ref_f64(tg, h_w13_suh, sg, inter, hidden, 4);
        wu_ref[ei] = reconstruct_dense_ref_f64(tu, h_w13_suh, su, inter, hidden, 4);
        wd_ref[ei] = reconstruct_dense_ref_f64(td, sd_i, sd_o, hidden, inter, 4);
    }

    DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
    DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
    kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts * 2, inter, hidden, 4,
                                       stream);
    kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, 4,
                                       stream);
    DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh(h_w13_svh);
    DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w13_scale = d_w13_suh.get();
    ex.w13_svh = d_w13_svh.get();
    ex.w2 = d_w2.get();
    ex.w2_scale = d_w2_suh.get();
    ex.w2_svh = d_w2_svh.get();
    ex.w13_format = weights::QuantFormat::exl3;
    ex.w2_format = weights::QuantFormat::exl3;
    ex.gate_up = weights::GateUpLayout::split;
    ex.exl3_w13_bits = 4;
    ex.exl3_w2_bits = 4;
    ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    ex.exl3_flags = weights::k_exl3_flag_shared_w13_suh | weights::k_exl3_flag_moe_strips;

    gpu::Paths paths{};
    for (bool softcap : {false, true}) {
        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = softcap;

        for (int m : {1, 3, 8, 12}) {
            const int p_count = m * top_k;
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.8f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            std::vector<int32_t> h_idx(static_cast<std::size_t>(p_count));
            std::vector<float> h_wts(static_cast<std::size_t>(p_count));
            for (int p = 0; p < p_count; ++p) {
                h_idx[static_cast<std::size_t>(p)] = (p == p_count - 1 && m > 1)
                                                         ? -1
                                                         : static_cast<int32_t>((p * 3) % experts);
                h_wts[static_cast<std::size_t>(p)] = 0.25f + 0.5f * ((p % 2) == 0 ? 1.0f : 0.0f);
            }
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(h_idx);
            DeviceArray<float> d_wts(h_wts);
            const std::size_t ws_b = kmoe::exl3_v2_scratch_bytes(m, shape);
            DeviceArray<uint8_t> d_ws(ws_b);
            dirty_fill(d_ws, stream);
            const float* d_slots = kmoe::exl3_up_down_slots(
                d_x.get(), m, d_idx.get(), d_wts.get(), ex, d_ws.get(), ws_b,
                nn::moe_launch_config(facts, paths), stream, shape);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_slots(static_cast<std::size_t>(p_count) * hidden);
            CUDA_CHECK(cudaMemcpy(h_slots.data(), d_slots, h_slots.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            std::vector<double> tok_ref(static_cast<std::size_t>(m) * hidden, 0.0);
            for (int t = 0; t < m; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    const int p = t * top_k + k;
                    const int e = h_idx[static_cast<std::size_t>(p)];
                    if (e < 0 || e >= experts) continue;
                    std::vector<double> act(inter);
                    for (int i = 0; i < inter; ++i) {
                        double g = 0.0, u = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            const double xv =
                                static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                            g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                            u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        }
                        const double av =
                            softcap ? ((30.0 * std::tanh(g / 30.0)) / (1.0 + std::exp(-g))) *
                                          (30.0 * std::tanh(u / 30.0))
                                    : silu_f64(g) * u;
                        act[static_cast<std::size_t>(i)] =
                            static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                    }
                    const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(p)]);
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int i = 0; i < inter; ++i) {
                            acc += act[static_cast<std::size_t>(i)] *
                                   wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                        }
                        const double want = acc * wt;
                        SEPPIA_TEST_NEAR(h_slots[static_cast<std::size_t>(p) * hidden + h], want,
                                         2e-2);
                        tok_ref[static_cast<std::size_t>(t) * hidden + h] += want;
                    }
                }
            }

            if (m == 3 && !softcap) {
                const int hc_count = 2;
                auto d_hc = DeviceArray<__nv_bfloat16>::zeroed(static_cast<std::size_t>(m) *
                                                               hc_count * hidden);
                std::vector<float> h_inj(static_cast<std::size_t>(m) * hc_count, 1.0f);
                DeviceArray<float> d_inj(h_inj);
                kq4::hc_post_combine_moe_slots(d_hc.get(), d_slots, d_idx.get(), top_k, experts,
                                               nullptr, nullptr, d_inj.get(), nullptr, nullptr, m,
                                               hidden, hc_count, 1e-6f, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto got_hc = d_hc.download();
                for (int t = 0; t < m; ++t) {
                    for (int h = 0; h < hidden; ++h) {
                        const float v = __bfloat162float(
                            got_hc[static_cast<std::size_t>(t * hc_count) * hidden + h]);
                        SEPPIA_TEST_NEAR(v, tok_ref[static_cast<std::size_t>(t) * hidden + h], 3e-2);
                    }
                }
            }
        }

        const int tokens = 70;
        const int p_count = tokens * top_k;
        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.7f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<kmoe::TileArgs> h_tiles;
        std::vector<int32_t> h_ptok, h_pdst;
        std::vector<int32_t> h_assign(static_cast<std::size_t>(p_count));
        for (int p = 0; p < p_count; ++p) h_assign[static_cast<std::size_t>(p)] = (p * 5) % experts;
        for (int e = 0; e < experts; ++e) {
            const int begin = static_cast<int>(h_ptok.size());
            for (int p = 0; p < p_count; ++p) {
                if (h_assign[static_cast<std::size_t>(p)] == e) {
                    h_ptok.push_back(p / top_k);
                    h_pdst.push_back(p);
                }
            }
            const int cnt = static_cast<int>(h_ptok.size()) - begin;
            if (cnt > 0) h_tiles.push_back(kmoe::TileArgs{e, begin, cnt});
        }
        const int32_t n_tiles = static_cast<int32_t>(h_tiles.size());
        DeviceArray<int32_t> d_tn(std::span<const int32_t>(&n_tiles, 1));
        DeviceArray<kmoe::TileArgs> d_tiles(h_tiles);
        DeviceArray<int32_t> d_ptok(h_ptok), d_pdst(h_pdst);
        kmoe::RouteWork rw{};
        rw.tiles = d_tiles.get();
        rw.tiles_n = d_tn.get();
        rw.pair_token = d_ptok.get();
        rw.pair_dst = d_pdst.get();
        rw.tile_rows = 64;
        rw.shape = shape;

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<uint16_t> d_xh(static_cast<std::size_t>(tokens) * hidden);
        DeviceArray<uint16_t> d_axh(static_cast<std::size_t>(p_count) * inter);
        DeviceArray<uint16_t> d_down(static_cast<std::size_t>(p_count) * hidden);
        kmoe::exl3_prefill_rot_x(d_x.get(), tokens, ex.w13_scale, d_xh.get(), hidden, stream);
        kmoe::exl3_wgemm_gate_up_v2(ex, d_xh.get(), tokens, rw, d_axh.get(), stream);
        kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_down = d_down.download();

        for (int p = 0; p < p_count; p += 7) {
            const int t = p / top_k;
            const int e = h_assign[static_cast<std::size_t>(p)];
            std::vector<double> act(inter);
            for (int i = 0; i < inter; ++i) {
                double g = 0.0, u = 0.0;
                for (int h = 0; h < hidden; ++h) {
                    const double xv =
                        static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                    g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                    u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                }
                const double av = softcap ? ((30.0 * std::tanh(g / 30.0)) / (1.0 + std::exp(-g))) *
                                                (30.0 * std::tanh(u / 30.0))
                                          : silu_f64(g) * u;
                act[static_cast<std::size_t>(i)] =
                    static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
            }
            for (int h = 0; h < hidden; ++h) {
                double acc = 0.0;
                for (int i = 0; i < inter; ++i) {
                    acc += act[static_cast<std::size_t>(i)] *
                           wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                }
                SEPPIA_TEST_NEAR(bf16_to_f32(h_down[static_cast<std::size_t>(p) * hidden + h]), acc,
                                 3e-2);
            }
        }
    }
}

void test_moe_v2_multibit_512e_nongated(const gpu::Facts& facts, cudaStream_t stream, bool fast) {
    LockGen gen(0xE13E5120ULL);
    const int experts = 512;
    const int hidden = 256;
    const int inter = 256;
    const int top_k = 10;
    const int active_ids[5] = {0, 255, 256, 384, 511};
    const std::vector<std::pair<int, int>> bit_pairs =
        fast ? std::vector<std::pair<int, int>>{{2, 3}} : std::vector<std::pair<int, int>>{{2, 3}, {3, 4}};
    gpu::Paths paths{};

    for (const auto& [b13, b2] : bit_pairs) {
        const std::size_t gu_words =
            static_cast<std::size_t>(hidden / 16) * (inter / 16) * (8 * b13);
        const std::size_t dn_words =
            static_cast<std::size_t>(inter / 16) * (hidden / 16) * (8 * b2);

        std::vector<uint32_t> h_w13_raw(static_cast<std::size_t>(experts) * gu_words, 0u);
        std::vector<uint32_t> h_w2_raw(static_cast<std::size_t>(experts) * dn_words, 0u);
        const auto h_w13_suh = make_had_scales(gen, hidden, 0.20f);
        std::vector<uint16_t> h_w13_svh(static_cast<std::size_t>(experts) * inter, f32_to_f16(0.1f));
        std::vector<uint16_t> h_w2_suh(static_cast<std::size_t>(experts) * inter, f32_to_f16(0.1f));
        std::vector<uint16_t> h_w2_svh(static_cast<std::size_t>(experts) * hidden, f32_to_f16(0.1f));

        std::vector<std::vector<double>> wg_ref(experts), wd_ref(experts);
        for (int e : active_ids) {
            const auto ei = static_cast<std::size_t>(e);
            const auto tg = make_trellis(gen, gu_words);
            const auto td = make_trellis(gen, dn_words);
            const auto sg = make_had_scales(gen, inter, 0.20f);
            const auto sdi = make_had_scales(gen, inter, 0.20f);
            const auto sdo = make_had_scales(gen, hidden, 0.20f);
            std::copy(tg.begin(), tg.end(), h_w13_raw.begin() + ei * gu_words);
            std::copy(td.begin(), td.end(), h_w2_raw.begin() + ei * dn_words);
            std::copy(sg.begin(), sg.end(), h_w13_svh.begin() + ei * inter);
            std::copy(sdi.begin(), sdi.end(), h_w2_suh.begin() + ei * inter);
            std::copy(sdo.begin(), sdo.end(), h_w2_svh.begin() + ei * hidden);
            wg_ref[ei] = reconstruct_dense_ref_f64(tg, h_w13_suh, sg, inter, hidden, b13);
            wd_ref[ei] = reconstruct_dense_ref_f64(td, sdi, sdo, hidden, inter, b2);
        }

        DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
        DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
        kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts, inter, hidden,
                                           b13, stream);
        kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, b2,
                                           stream);
        DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh(h_w13_svh);
        DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w13_scale = d_w13_suh.get();
        ex.w13_svh = d_w13_svh.get();
        ex.w2 = d_w2.get();
        ex.w2_scale = d_w2_suh.get();
        ex.w2_svh = d_w2_svh.get();
        ex.w13_format = weights::QuantFormat::exl3;
        ex.w2_format = weights::QuantFormat::exl3;
        ex.gate_up = weights::GateUpLayout::nongated;
        ex.exl3_w13_bits = static_cast<uint8_t>(b13);
        ex.exl3_w2_bits = static_cast<uint8_t>(b2);
        ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        ex.exl3_flags = weights::k_exl3_flag_shared_w13_suh | weights::k_exl3_flag_moe_strips;

        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.act = Activation::squared_relu_tanh;
        shape.act_clamp = 16.0f;

        SEPPIA_TEST_CHECK(kmoe::exl3_supports_v2(ex, 1, shape));
        SEPPIA_TEST_CHECK(kmoe::exl3_supports_v2(ex, 4, shape));

        nn::MoE moe_layer{};
        moe_layer.shape = shape;
        moe_layer.experts = ex;
        moe_layer.facts = &facts;
        moe_layer.paths = &paths;

        const std::vector<int> m_list = fast ? std::vector<int>{1} : std::vector<int>{1, 4};
        for (int m : m_list) {
            const int p_count = m * top_k;
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.8f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            std::vector<int32_t> h_idx(static_cast<std::size_t>(p_count));
            std::vector<float> h_wts(static_cast<std::size_t>(p_count), 0.1f);
            for (int p = 0; p < p_count; ++p) {
                h_idx[static_cast<std::size_t>(p)] = active_ids[p % 5];
            }
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(h_idx);
            DeviceArray<float> d_wts(h_wts);
            DeviceArray<float> d_out(static_cast<std::size_t>(m) * hidden);

            const nn::MoeDecodeArgs dargs{
                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, hidden},
                .idx = d_idx.get(),
                .wts = d_wts.get(),
                .out_f32 = d_out.get(),
            };
            nn::Ctx meas_ctx = nn::Ctx::measure();
            moe_layer.decode(meas_ctx, dargs);
            SEPPIA_TEST_CHECK(meas_ctx.peak_bytes >= kmoe::exl3_v2_scratch_bytes(m, shape));
            DeviceArray<uint8_t> d_ws(meas_ctx.peak_bytes);
            dirty_fill(d_ws, stream);
            nn::Ctx run_ctx = nn::Ctx::over(d_ws.get(), d_ws.bytes(), stream);
            moe_layer.decode(run_ctx, dargs);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto got_out = d_out.download();

            for (int t = 0; t < m; ++t) {
                std::vector<double> tok_ref(hidden, 0.0);
                for (int k = 0; k < top_k; ++k) {
                    const int p = t * top_k + k;
                    const int e = h_idx[static_cast<std::size_t>(p)];
                    std::vector<double> act(inter);
                    for (int i = 0; i < inter; ++i) {
                        double g = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            g += static_cast<double>(
                                     h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                                 wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        }
                        const double t_c = 16.0 * std::tanh(g / 16.0);
                        const double r_c = t_c > 0.0 ? t_c : 0.0;
                        const double av = r_c * r_c;
                        act[i] = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                    }
                    const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(p)]);
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int i = 0; i < inter; ++i) {
                            acc += act[i] * wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                        }
                        tok_ref[h] += acc * wt;
                    }
                }
                for (int h = 0; h < hidden; ++h) {
                    SEPPIA_TEST_NEAR(got_out[static_cast<std::size_t>(t) * hidden + h], tok_ref[h],
                                     3e-2);
                }
            }
        }
    }
}

void test_dense_wide_k_gt_16384(const gpu::Facts& facts, cudaStream_t stream) {
    LockGen gen(0xE13D1664ULL);
    constexpr int k_rows = 256;
    constexpr int k_cols = 16384 + 256;
    constexpr int k_bits = 4;
    const std::size_t words =
        static_cast<std::size_t>(k_cols / 16) * (k_rows / 16) * (8 * k_bits);
    const auto h_tr = make_trellis(gen, words);
    const auto h_suh = make_had_scales(gen, k_cols, 0.08f);
    const auto h_svh = make_had_scales(gen, k_rows, 0.08f);
    const auto h_bias = make_had_scales(gen, k_rows, 0.05f);

    DeviceArray<uint32_t> d_tr(h_tr);
    DeviceArray<uint32_t> d_strip(words);
    DeviceArray<uint16_t> d_suh(h_suh);
    DeviceArray<uint16_t> d_svh(h_svh);
    DeviceArray<uint16_t> d_bias(h_bias);
    kdense::exl3_repack_strips(d_tr.get(), d_strip.get(), k_rows, k_cols, k_bits, stream);

    weights::Dense w_str{d_strip.get(), d_suh.get(), d_svh.get(), nullptr, k_rows, k_cols, 128,
                         weights::QuantFormat::exl3, static_cast<uint8_t>(k_bits),
                         static_cast<uint8_t>(weights::Exl3Codebook::mcg),
                         weights::k_exl3_flag_strips};
    SEPPIA_TEST_CHECK(kdense::exl3_supports_gemv(w_str, 1));
    SEPPIA_TEST_CHECK(kdense::exl3_supports_gemv(w_str, 4));

    DeviceArray<float> d_rec(static_cast<std::size_t>(k_rows) * k_cols);
    kdense::exl3_dequant_rows_f32(w_str, d_rec.get(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto w_ref = d_rec.download();

    for (int m : {1, 4}) {
        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * k_cols, 0.5f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<float> d_yf(static_cast<std::size_t>(m) * k_rows);
        const std::size_t ws_b = kdense::exl3_gemv_scratch_bytes(m, w_str, facts.sms);
        SEPPIA_TEST_CHECK(ws_b > 0);
        DeviceArray<uint8_t> d_ws(ws_b);
        dirty_fill(d_ws, stream);
        kdense::exl3_gemv(d_x.get(), m, w_str, d_yf.get(), nullptr, d_ws.get(), ws_b, facts.sms,
                          stream, d_bias.get());
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<double> y_ref(static_cast<std::size_t>(m) * k_rows, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int n = 0; n < k_rows; ++n) {
                double acc = static_cast<double>(f16_to_f32(h_bias[n]));
                for (int k = 0; k < k_cols; ++k) {
                    acc += static_cast<double>(h_xf[static_cast<std::size_t>(r) * k_cols + k]) *
                           static_cast<double>(w_ref[static_cast<std::size_t>(n) * k_cols + k]);
                }
                y_ref[static_cast<std::size_t>(r) * k_rows + n] = acc;
            }
        }
        SEPPIA_TEST_CHECK(rel_l2(d_yf.download(), y_ref) < 2e-3);
    }
}

void test_moe_v2_gt512_experts_wave_chunk_and_lru_cache(const gpu::Facts& facts,
                                                        cudaStream_t stream) {
    LockGen gen(0xE13E6400ULL);
    gpu::Paths paths{};

    {
        const int experts = 640;
        const int hidden = 256;
        const int inter = 256;
        const int top_k = 16;
        const int m = 10;
        const int b13 = 3;
        const int b2 = 3;
        const int active_ids[5] = {0, 255, 512, 600, 639};
        const std::size_t gu_words =
            static_cast<std::size_t>(hidden / 16) * (inter / 16) * (8 * b13);
        const std::size_t dn_words =
            static_cast<std::size_t>(inter / 16) * (hidden / 16) * (8 * b2);

        std::vector<uint32_t> h_w13_raw(static_cast<std::size_t>(experts) * gu_words, 0u);
        std::vector<uint32_t> h_w2_raw(static_cast<std::size_t>(experts) * dn_words, 0u);
        const auto h_w13_suh = make_had_scales(gen, hidden, 0.20f);
        std::vector<uint16_t> h_w13_svh(static_cast<std::size_t>(experts) * inter,
                                        f32_to_f16(0.1f));
        std::vector<uint16_t> h_w2_suh(static_cast<std::size_t>(experts) * inter, f32_to_f16(0.1f));
        std::vector<uint16_t> h_w2_svh(static_cast<std::size_t>(experts) * hidden,
                                       f32_to_f16(0.1f));

        std::vector<std::vector<double>> wg_ref(experts), wd_ref(experts);
        for (int e : active_ids) {
            const auto ei = static_cast<std::size_t>(e);
            const auto tg = make_trellis(gen, gu_words);
            const auto td = make_trellis(gen, dn_words);
            const auto sg = make_had_scales(gen, inter, 0.20f);
            const auto sdi = make_had_scales(gen, inter, 0.20f);
            const auto sdo = make_had_scales(gen, hidden, 0.20f);
            std::copy(tg.begin(), tg.end(), h_w13_raw.begin() + ei * gu_words);
            std::copy(td.begin(), td.end(), h_w2_raw.begin() + ei * dn_words);
            std::copy(sg.begin(), sg.end(), h_w13_svh.begin() + ei * inter);
            std::copy(sdi.begin(), sdi.end(), h_w2_suh.begin() + ei * inter);
            std::copy(sdo.begin(), sdo.end(), h_w2_svh.begin() + ei * hidden);
            wg_ref[ei] = reconstruct_dense_ref_f64(tg, h_w13_suh, sg, inter, hidden, b13);
            wd_ref[ei] = reconstruct_dense_ref_f64(td, sdi, sdo, hidden, inter, b2);
        }

        DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
        DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
        kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts, inter, hidden,
                                           b13, stream);
        kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, b2,
                                           stream);
        DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh(h_w13_svh);
        DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w13_scale = d_w13_suh.get();
        ex.w13_svh = d_w13_svh.get();
        ex.w2 = d_w2.get();
        ex.w2_scale = d_w2_suh.get();
        ex.w2_svh = d_w2_svh.get();
        ex.w13_format = weights::QuantFormat::exl3;
        ex.w2_format = weights::QuantFormat::exl3;
        ex.gate_up = weights::GateUpLayout::nongated;
        ex.exl3_w13_bits = static_cast<uint8_t>(b13);
        ex.exl3_w2_bits = static_cast<uint8_t>(b2);
        ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        ex.exl3_flags = weights::k_exl3_flag_shared_w13_suh | weights::k_exl3_flag_moe_strips;

        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.act = Activation::squared_relu_tanh;
        shape.act_clamp = 16.0f;

        SEPPIA_TEST_CHECK(kmoe::exl3_supports_v2(ex, m, shape));

        const int p_count = m * top_k;
        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.7f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<int32_t> h_idx(static_cast<std::size_t>(p_count));
        std::vector<float> h_wts(static_cast<std::size_t>(p_count), 1.0f / static_cast<float>(top_k));
        for (int p = 0; p < p_count; ++p) h_idx[static_cast<std::size_t>(p)] = active_ids[p % 5];

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_idx(h_idx);
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<float> d_out(static_cast<std::size_t>(m) * hidden);

        nn::MoE moe_layer{};
        moe_layer.shape = shape;
        moe_layer.experts = ex;
        moe_layer.facts = &facts;
        moe_layer.paths = &paths;

        const nn::MoeDecodeArgs dargs{
            .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, hidden},
            .idx = d_idx.get(),
            .wts = d_wts.get(),
            .out_f32 = d_out.get(),
        };
        nn::Ctx meas_ctx = nn::Ctx::measure();
        moe_layer.decode(meas_ctx, dargs);
        DeviceArray<uint8_t> d_ws(meas_ctx.peak_bytes);
        dirty_fill(d_ws, stream);
        nn::Ctx run_ctx = nn::Ctx::over(d_ws.get(), d_ws.bytes(), stream);
        moe_layer.decode(run_ctx, dargs);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto got_out = d_out.download();

        for (int t = 0; t < m; ++t) {
            std::vector<double> tok_ref(hidden, 0.0);
            for (int k = 0; k < top_k; ++k) {
                const int p = t * top_k + k;
                const int e = h_idx[static_cast<std::size_t>(p)];
                std::vector<double> act(inter);
                for (int i = 0; i < inter; ++i) {
                    double g = 0.0;
                    for (int h = 0; h < hidden; ++h) {
                        g += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                             wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                    }
                    const double tc = 16.0 * std::tanh(g / 16.0);
                    const double rc = tc > 0.0 ? tc : 0.0;
                    act[i] = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(rc * rc))));
                }
                const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(p)]);
                for (int h = 0; h < hidden; ++h) {
                    double acc = 0.0;
                    for (int i = 0; i < inter; ++i) {
                        acc += act[i] * wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                    }
                    tok_ref[h] += acc * wt;
                }
            }
            for (int h = 0; h < hidden; ++h) {
                SEPPIA_TEST_NEAR(got_out[static_cast<std::size_t>(t) * hidden + h], tok_ref[h],
                                 3e-2);
            }
        }
    }

    {
        const int experts = 8;
        const int slots = 4;
        const int fetch = 2;
        const int hidden = 256;
        const int inter = 256;
        const int top_k = 2;
        const int bits = 3;
        const std::size_t gu_words =
            static_cast<std::size_t>(hidden / 16) * (inter / 16) * (8 * bits);
        const std::size_t dn_words =
            static_cast<std::size_t>(inter / 16) * (hidden / 16) * (8 * bits);

        std::vector<uint32_t> h_w13_raw(static_cast<std::size_t>(experts) * gu_words);
        std::vector<uint32_t> h_w2_raw(static_cast<std::size_t>(experts) * dn_words);
        const auto h_w13_suh = make_had_scales(gen, hidden, 0.20f);
        std::vector<uint16_t> h_w13_svh(static_cast<std::size_t>(experts) * inter);
        std::vector<uint16_t> h_w2_suh(static_cast<std::size_t>(experts) * inter);
        std::vector<uint16_t> h_w2_svh(static_cast<std::size_t>(experts) * hidden);
        for (int e = 0; e < experts; ++e) {
            const auto ei = static_cast<std::size_t>(e);
            const auto tg = make_trellis(gen, gu_words);
            const auto td = make_trellis(gen, dn_words);
            const auto sg = make_had_scales(gen, inter, 0.20f);
            const auto sdi = make_had_scales(gen, inter, 0.20f);
            const auto sdo = make_had_scales(gen, hidden, 0.20f);
            std::copy(tg.begin(), tg.end(), h_w13_raw.begin() + ei * gu_words);
            std::copy(td.begin(), td.end(), h_w2_raw.begin() + ei * dn_words);
            std::copy(sg.begin(), sg.end(), h_w13_svh.begin() + ei * inter);
            std::copy(sdi.begin(), sdi.end(), h_w2_suh.begin() + ei * inter);
            std::copy(sdo.begin(), sdo.end(), h_w2_svh.begin() + ei * hidden);
        }

        DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13_res(h_w13_raw.size());
        DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2_res(h_w2_raw.size());
        kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13_res.get(), experts, inter, hidden,
                                           bits, stream);
        kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2_res.get(), experts, hidden, inter,
                                           bits, stream);

        DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh_res(h_w13_svh);
        DeviceArray<uint16_t> d_w2_suh_res(h_w2_suh), d_w2_svh_res(h_w2_svh);

        const std::size_t w13_stride = gu_words * sizeof(uint32_t);
        const std::size_t w13_svh_stride = static_cast<std::size_t>(inter) * sizeof(uint16_t);
        const std::size_t w2_stride = dn_words * sizeof(uint32_t);
        const std::size_t w2_suh_stride = static_cast<std::size_t>(inter) * sizeof(uint16_t);
        const std::size_t w2_svh_stride = static_cast<std::size_t>(hidden) * sizeof(uint16_t);

        const int pool = slots + fetch;
        DeviceArray<uint8_t> d_c_w13(static_cast<std::size_t>(pool) * w13_stride);
        DeviceArray<uint8_t> d_c_w13_svh(static_cast<std::size_t>(pool) * w13_svh_stride);
        DeviceArray<uint8_t> d_c_w2(static_cast<std::size_t>(pool) * w2_stride);
        DeviceArray<uint8_t> d_c_w2_suh(static_cast<std::size_t>(pool) * w2_suh_stride);
        DeviceArray<uint8_t> d_c_w2_svh(static_cast<std::size_t>(pool) * w2_svh_stride);
        DeviceArray<uint8_t> d_tbl(kmoe::cache::bytes(experts, slots, fetch));

        auto tbl = kmoe::cache::bind(d_tbl.get(), experts, slots, fetch, slots);
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w13_res.get()),
                                         reinterpret_cast<std::byte*>(d_c_w13.get()), w13_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w13_svh_res.get()),
                                         reinterpret_cast<std::byte*>(d_c_w13_svh.get()),
                                         w13_svh_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w2_res.get()),
                                         reinterpret_cast<std::byte*>(d_c_w2.get()), w2_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w2_suh_res.get()),
                                         reinterpret_cast<std::byte*>(d_c_w2_suh.get()),
                                         w2_suh_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w2_svh_res.get()),
                                         reinterpret_cast<std::byte*>(d_c_w2_svh.get()),
                                         w2_svh_stride};
        kmoe::cache::seed(tbl, stream);

        weights::Expert ex_res{};
        ex_res.w13 = d_w13_res.get();
        ex_res.w13_scale = d_w13_suh.get();
        ex_res.w13_svh = d_w13_svh_res.get();
        ex_res.w2 = d_w2_res.get();
        ex_res.w2_scale = d_w2_suh_res.get();
        ex_res.w2_svh = d_w2_svh_res.get();
        ex_res.w13_format = weights::QuantFormat::exl3;
        ex_res.w2_format = weights::QuantFormat::exl3;
        ex_res.gate_up = weights::GateUpLayout::nongated;
        ex_res.exl3_w13_bits = static_cast<uint8_t>(bits);
        ex_res.exl3_w2_bits = static_cast<uint8_t>(bits);
        ex_res.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        ex_res.exl3_flags = weights::k_exl3_flag_shared_w13_suh | weights::k_exl3_flag_moe_strips;

        weights::Expert ex_lru = ex_res;
        ex_lru.w13 = d_c_w13.get();
        ex_lru.w13_svh = d_c_w13_svh.get();
        ex_lru.w2 = d_c_w2.get();
        ex_lru.w2_scale = d_c_w2_suh.get();
        ex_lru.w2_svh = d_c_w2_svh.get();

        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.act = Activation::squared_relu_tanh;
        shape.act_clamp = 16.0f;

        nn::MoE moe_res{.experts = ex_res, .facts = &facts, .paths = &paths, .shape = shape};
        nn::MoE moe_lru{.experts = ex_lru, .facts = &facts, .paths = &paths, .shape = shape};

        const int tokens = 12;
        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.7f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<float> h_logits(static_cast<std::size_t>(tokens) * experts);
        for (int t = 0; t < tokens; ++t) {
            for (int e = 0; e < experts; ++e) {
                h_logits[static_cast<std::size_t>(t) * experts + e] =
                    static_cast<float>(((t * 3 + e * 5) % 17) - 8) * 0.25f;
            }
        }
        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<float> d_logits(h_logits);
        DeviceArray<uint16_t> d_out_res(static_cast<std::size_t>(tokens) * hidden);
        DeviceArray<uint16_t> d_out_lru(static_cast<std::size_t>(tokens) * hidden);

        const auto wb = moe_res.workspace_bytes(4, tokens);
        DeviceArray<uint8_t> d_mws_sc(std::max<std::size_t>(wb.scratch_bytes, 4096));
        auto d_mws_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 128));
        kmoe::Workspace mws{d_mws_sc.get(), d_mws_sc.bytes(), d_mws_cnt.get(), d_mws_cnt.bytes()};

        auto run_prefill = [&](const nn::MoE& m_mod, const kmoe::cache::Table* c_tbl,
                               DeviceArray<uint16_t>& d_out) {
            const nn::MoePrefillArgs pargs{
                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), tokens, hidden},
                .router_logits = {d_logits.get(), tokens, experts},
                .out = {reinterpret_cast<__nv_bfloat16*>(d_out.get()), tokens, hidden},
                .ws = mws,
                .cache = c_tbl,
            };
            nn::Ctx mctx = nn::Ctx::measure();
            m_mod.prefill(mctx, pargs);
            DeviceArray<uint8_t> ws_buf(std::max<std::size_t>(mctx.peak_bytes, 4096));
            dirty_fill(ws_buf, stream);
            nn::Ctx rctx = nn::Ctx::over(ws_buf.get(), ws_buf.bytes(), stream);
            m_mod.prefill(rctx, pargs);
        };
        run_prefill(moe_res, nullptr, d_out_res);
        run_prefill(moe_lru, &tbl, d_out_lru);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_CHECK(d_out_res.download() == d_out_lru.download());

        std::vector<int32_t> h_idx = {0, 7, 5, 2, 6, 4};
        std::vector<float> h_wts(6, 0.5f);
        DeviceArray<int32_t> d_idx(h_idx), d_idx_remap(6);
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<float> d_dec_res(3u * hidden), d_dec_lru(3u * hidden);
        kmoe::cache::remap(tbl, d_idx.get(), 6, d_idx_remap.get(), stream);
        kmoe::cache::fill(tbl, facts.sms, stream, false);

        auto run_dec = [&](const nn::MoE& m_mod, const int32_t* idx_p, DeviceArray<float>& d_out) {
            const nn::MoeDecodeArgs dargs{
                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), 3, hidden},
                .idx = idx_p,
                .wts = d_wts.get(),
                .out_f32 = d_out.get(),
                .ws = mws,
            };
            nn::Ctx mctx = nn::Ctx::measure();
            m_mod.decode(mctx, dargs);
            DeviceArray<uint8_t> ws_buf(std::max<std::size_t>(mctx.peak_bytes, 4096));
            dirty_fill(ws_buf, stream);
            nn::Ctx rctx = nn::Ctx::over(ws_buf.get(), ws_buf.bytes(), stream);
            m_mod.decode(rctx, dargs);
        };
        run_dec(moe_res, d_idx.get(), d_dec_res);
        run_dec(moe_lru, d_idx_remap.get(), d_dec_lru);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto got_dec = d_dec_lru.download();
        const auto ref_dec = d_dec_res.download();
        for (std::size_t i = 0; i < got_dec.size(); ++i) {
            SEPPIA_TEST_NEAR(got_dec[i], ref_dec[i], 1e-4);
        }
    }
}

void test_moe_v2_per_expert_w13_suh(const gpu::Facts& facts, cudaStream_t stream) {
    LockGen gen(0x543554E3ULL);
    const int experts = 6;
    const int hidden = 256;
    const int inter = 128;
    const int top_k = 2;
    const int bits = 4;
    const int gu_words = (inter / 16) * (hidden / 16) * (8 * bits);
    const int dn_words = (hidden / 16) * (inter / 16) * (8 * bits);
    gpu::Paths paths{};

    for (bool nongated : {false, true}) {
        const int halves = nongated ? 1 : 2;
        std::vector<uint32_t> h_w13_raw(static_cast<std::size_t>(experts) * halves * gu_words);
        std::vector<uint32_t> h_w2_raw(static_cast<std::size_t>(experts) * dn_words);
        std::vector<uint16_t> h_w13_suh(static_cast<std::size_t>(experts) * halves * hidden);
        std::vector<uint16_t> h_w13_svh(static_cast<std::size_t>(experts) * halves * inter);
        std::vector<uint16_t> h_w2_suh(static_cast<std::size_t>(experts) * inter);
        std::vector<uint16_t> h_w2_svh(static_cast<std::size_t>(experts) * hidden);

        std::vector<std::vector<double>> wg_ref(static_cast<std::size_t>(experts));
        std::vector<std::vector<double>> wu_ref(static_cast<std::size_t>(experts));
        std::vector<std::vector<double>> wd_ref(static_cast<std::size_t>(experts));
        for (int e = 0; e < experts; ++e) {
            const float s_mag = nongated ? 0.15f : 0.20f;
            const auto sg_suh = make_had_scales(gen, hidden, 0.20f);
            const auto sg_svh = make_had_scales(gen, inter, s_mag);
            const auto sd_suh = make_had_scales(gen, inter, s_mag);
            const auto sd_svh = make_had_scales(gen, hidden, s_mag);
            std::copy(sg_suh.begin(), sg_suh.end(),
                      h_w13_suh.begin() + static_cast<std::ptrdiff_t>(e * halves) * hidden);
            std::copy(sg_svh.begin(), sg_svh.end(),
                      h_w13_svh.begin() + static_cast<std::ptrdiff_t>(e * halves) * inter);
            std::copy(sd_suh.begin(), sd_suh.end(),
                      h_w2_suh.begin() + static_cast<std::ptrdiff_t>(e) * inter);
            std::copy(sd_svh.begin(), sd_svh.end(),
                      h_w2_svh.begin() + static_cast<std::ptrdiff_t>(e) * hidden);

            auto tg = make_trellis(gen, gu_words);
            auto td = make_trellis(gen, dn_words);
            std::copy(tg.begin(), tg.end(),
                      h_w13_raw.begin() + static_cast<std::ptrdiff_t>(e * halves) * gu_words);
            std::copy(td.begin(), td.end(),
                      h_w2_raw.begin() + static_cast<std::ptrdiff_t>(e) * dn_words);
            wg_ref[e] = reconstruct_dense_ref_f64(tg, sg_suh, sg_svh, inter, hidden, bits);
            wd_ref[e] = reconstruct_dense_ref_f64(td, sd_suh, sd_svh, hidden, inter, bits);
            if (!nongated) {
                const auto su_suh = make_had_scales(gen, hidden, 0.20f);
                const auto su_svh = make_had_scales(gen, inter, s_mag);
                std::copy(su_suh.begin(), su_suh.end(),
                          h_w13_suh.begin() + static_cast<std::ptrdiff_t>(e * 2 + 1) * hidden);
                std::copy(su_svh.begin(), su_svh.end(),
                          h_w13_svh.begin() + static_cast<std::ptrdiff_t>(e * 2 + 1) * inter);
                auto tu = make_trellis(gen, gu_words);
                std::copy(tu.begin(), tu.end(),
                          h_w13_raw.begin() + static_cast<std::ptrdiff_t>(e * 2 + 1) * gu_words);
                wu_ref[e] = reconstruct_dense_ref_f64(tu, su_suh, su_svh, inter, hidden, bits);
            }
        }

        DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
        DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
        kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts * halves, inter,
                                           hidden, bits, stream);
        kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, bits,
                                           stream);
        DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh(h_w13_svh);
        DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w13_scale = d_w13_suh.get();
        ex.w13_svh = d_w13_svh.get();
        ex.w2 = d_w2.get();
        ex.w2_scale = d_w2_suh.get();
        ex.w2_svh = d_w2_svh.get();
        ex.w13_format = weights::QuantFormat::exl3;
        ex.w2_format = weights::QuantFormat::exl3;
        ex.gate_up = nongated ? weights::GateUpLayout::nongated : weights::GateUpLayout::split;
        ex.exl3_w13_bits = static_cast<uint8_t>(bits);
        ex.exl3_w2_bits = static_cast<uint8_t>(bits);
        ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        ex.exl3_flags = weights::k_exl3_flag_moe_strips;

        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.act = nongated ? Activation::squared_relu_tanh : Activation::swiglu;
        shape.act_clamp = nongated ? 16.0f : 0.0f;

        SEPPIA_TEST_CHECK(kmoe::exl3_supports_v2(ex, 1, shape));
        SEPPIA_TEST_CHECK(kmoe::exl3_prefill_v2_supported(ex, shape));

        for (int m : {1, 3, 10}) {
            const int p_count = m * top_k;
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.8f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            std::vector<int32_t> h_idx(static_cast<std::size_t>(p_count));
            std::vector<float> h_wts(static_cast<std::size_t>(p_count));
            for (int p = 0; p < p_count; ++p) {
                h_idx[static_cast<std::size_t>(p)] = (p == p_count - 1 && m > 1)
                                                         ? -1
                                                         : static_cast<int32_t>((p * 5 + 1) % experts);
                h_wts[static_cast<std::size_t>(p)] = 0.35f + 0.3f * static_cast<float>(p & 1);
            }
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(h_idx);
            DeviceArray<float> d_wts(h_wts);
            const std::size_t ws_b = kmoe::exl3_v2_scratch_bytes(m, shape);
            DeviceArray<uint8_t> d_ws(ws_b);
            dirty_fill(d_ws, stream);
            const float* d_slots = kmoe::exl3_up_down_slots(
                d_x.get(), m, d_idx.get(), d_wts.get(), ex, d_ws.get(), ws_b,
                nn::moe_launch_config(facts, paths), stream, shape);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> h_slots(static_cast<std::size_t>(p_count) * hidden);
            CUDA_CHECK(cudaMemcpy(h_slots.data(), d_slots, h_slots.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            for (int t = 0; t < m; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    const int p = t * top_k + k;
                    const int e = h_idx[static_cast<std::size_t>(p)];
                    if (e < 0 || e >= experts) continue;
                    std::vector<double> act(inter);
                    for (int i = 0; i < inter; ++i) {
                        double g = 0.0, u = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            const double xv =
                                static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                            g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                            if (!nongated) {
                                u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                            }
                        }
                        double av = 0.0;
                        if (nongated) {
                            const double r = g > 0.0 ? g : 0.0;
                            av = 16.0 * std::tanh((r * r) / 16.0);
                        } else {
                            av = silu_f64(g) * u;
                        }
                        act[static_cast<std::size_t>(i)] =
                            static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                    }
                    const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(p)]);
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int i = 0; i < inter; ++i) {
                            acc += act[static_cast<std::size_t>(i)] *
                                   wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                        }
                        SEPPIA_TEST_NEAR(h_slots[static_cast<std::size_t>(p) * hidden + h],
                                         acc * wt, 2e-2);
                    }
                }
            }
        }

        const int tokens = 40;
        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.7f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<float> h_logits(static_cast<std::size_t>(tokens) * experts);
        for (int t = 0; t < tokens; ++t) {
            for (int e = 0; e < experts; ++e) {
                h_logits[static_cast<std::size_t>(t) * experts + e] =
                    static_cast<float>(((t * 7 + e * 5) % 19) - 9) * 0.25f;
            }
        }
        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<float> d_logits(h_logits);
        DeviceArray<uint16_t> d_out_res(static_cast<std::size_t>(tokens) * hidden);
        DeviceArray<int32_t> d_top_idx(static_cast<std::size_t>(tokens) * top_k);
        DeviceArray<float> d_top_wts(static_cast<std::size_t>(tokens) * top_k);

        nn::MoE moe_res{.experts = ex, .facts = &facts, .paths = &paths, .shape = shape};
        const auto wb = moe_res.workspace_bytes(4, tokens);
        DeviceArray<uint8_t> d_mws_sc(std::max<std::size_t>(wb.scratch_bytes, 4096));
        auto d_mws_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 128));
        kmoe::Workspace mws{d_mws_sc.get(), d_mws_sc.bytes(), d_mws_cnt.get(), d_mws_cnt.bytes()};

        auto run_prefill = [&](const nn::MoE& m_mod, const kmoe::cache::Table* c_tbl,
                               DeviceArray<uint16_t>& d_out, int32_t* idx_out) {
            const nn::MoePrefillArgs pargs{
                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), tokens, hidden},
                .router_logits = {d_logits.get(), tokens, experts},
                .out = {reinterpret_cast<__nv_bfloat16*>(d_out.get()), tokens, hidden},
                .ws = mws,
                .cache = c_tbl,
                .top_idx_out = idx_out != nullptr ? nn::Tensor<int32_t>{idx_out, tokens, top_k}
                                                  : nn::Tensor<int32_t>{},
            };
            nn::Ctx mctx = nn::Ctx::measure();
            m_mod.prefill(mctx, pargs);
            DeviceArray<uint8_t> ws_buf(std::max<std::size_t>(mctx.peak_bytes, 4096));
            dirty_fill(ws_buf, stream);
            nn::Ctx rctx = nn::Ctx::over(ws_buf.get(), ws_buf.bytes(), stream);
            m_mod.prefill(rctx, pargs);
        };
        run_prefill(moe_res, nullptr, d_out_res, d_top_idx.get());
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const int slots = 3;
        const int fetch = 2;
        const int pool = slots + fetch;
        const std::size_t w13_stride = static_cast<std::size_t>(halves) * gu_words * sizeof(uint32_t);
        const std::size_t w13_suh_stride = static_cast<std::size_t>(halves) * hidden * sizeof(uint16_t);
        const std::size_t w13_svh_stride = static_cast<std::size_t>(halves) * inter * sizeof(uint16_t);
        const std::size_t w2_stride = static_cast<std::size_t>(dn_words) * sizeof(uint32_t);
        const std::size_t w2_suh_stride = static_cast<std::size_t>(inter) * sizeof(uint16_t);
        const std::size_t w2_svh_stride = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        DeviceArray<uint8_t> d_c_w13(static_cast<std::size_t>(pool) * w13_stride);
        DeviceArray<uint8_t> d_c_w13_suh(static_cast<std::size_t>(pool) * w13_suh_stride);
        DeviceArray<uint8_t> d_c_w13_svh(static_cast<std::size_t>(pool) * w13_svh_stride);
        DeviceArray<uint8_t> d_c_w2(static_cast<std::size_t>(pool) * w2_stride);
        DeviceArray<uint8_t> d_c_w2_suh(static_cast<std::size_t>(pool) * w2_suh_stride);
        DeviceArray<uint8_t> d_c_w2_svh(static_cast<std::size_t>(pool) * w2_svh_stride);
        DeviceArray<uint8_t> d_tbl(kmoe::cache::bytes(experts, slots, fetch));
        auto tbl = kmoe::cache::bind(d_tbl.get(), experts, slots, fetch, slots);
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w13.get()),
                                         reinterpret_cast<std::byte*>(d_c_w13.get()), w13_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w13_suh.get()),
                                         reinterpret_cast<std::byte*>(d_c_w13_suh.get()),
                                         w13_suh_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w13_svh.get()),
                                         reinterpret_cast<std::byte*>(d_c_w13_svh.get()),
                                         w13_svh_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w2.get()),
                                         reinterpret_cast<std::byte*>(d_c_w2.get()), w2_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w2_suh.get()),
                                         reinterpret_cast<std::byte*>(d_c_w2_suh.get()),
                                         w2_suh_stride};
        tbl.planes[tbl.plane_count++] = {reinterpret_cast<const std::byte*>(d_w2_svh.get()),
                                         reinterpret_cast<std::byte*>(d_c_w2_svh.get()),
                                         w2_svh_stride};
        kmoe::cache::seed(tbl, stream);

        weights::Expert ex_lru = ex;
        ex_lru.w13 = d_c_w13.get();
        ex_lru.w13_scale = d_c_w13_suh.get();
        ex_lru.w13_svh = d_c_w13_svh.get();
        ex_lru.w2 = d_c_w2.get();
        ex_lru.w2_scale = d_c_w2_suh.get();
        ex_lru.w2_svh = d_c_w2_svh.get();
        nn::MoE moe_lru{.experts = ex_lru, .facts = &facts, .paths = &paths, .shape = shape};
        DeviceArray<uint16_t> d_out_lru(static_cast<std::size_t>(tokens) * hidden);
        run_prefill(moe_lru, &tbl, d_out_lru, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_CHECK(d_out_res.download() == d_out_lru.download());

        kmoe::topk(d_logits.get(), nullptr, tokens, d_top_idx.get(), d_top_wts.get(), nullptr,
                   stream, shape);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_idx = d_top_idx.download();
        const auto h_wts = d_top_wts.download();
        const auto got_pf = d_out_res.download();
        {
            const int cmp_m = 10;
            DeviceArray<float> d_dec_cmp(static_cast<std::size_t>(cmp_m) * hidden);
            const nn::MoeDecodeArgs dargs{
                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), cmp_m, hidden},
                .idx = d_top_idx.get(),
                .wts = d_top_wts.get(),
                .out_f32 = d_dec_cmp.get(),
                .ws = mws,
            };
            nn::Ctx mctx = nn::Ctx::measure();
            moe_res.decode(mctx, dargs);
            DeviceArray<uint8_t> ws_buf(std::max<std::size_t>(mctx.peak_bytes, 4096));
            dirty_fill(ws_buf, stream);
            nn::Ctx rctx = nn::Ctx::over(ws_buf.get(), ws_buf.bytes(), stream);
            moe_res.decode(rctx, dargs);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto got_dec = d_dec_cmp.download();
            for (int t = 0; t < cmp_m; ++t) {
                for (int h = 0; h < hidden; ++h) {
                    const float pf_v = bf16_to_f32(got_pf[static_cast<std::size_t>(t) * hidden + h]);
                    const float dec_v = got_dec[static_cast<std::size_t>(t) * hidden + h];
                    SEPPIA_TEST_NEAR(pf_v, dec_v, 1.5e-2);
                }
            }
        }
        for (int t = 0; t < tokens; ++t) {
            std::vector<double> ref_row(hidden, 0.0);
            for (int k = 0; k < top_k; ++k) {
                const int p = t * top_k + k;
                const int e = h_idx[static_cast<std::size_t>(p)];
                const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(p)]);
                std::vector<double> act(inter);
                for (int i = 0; i < inter; ++i) {
                    double g = 0.0, u = 0.0;
                    for (int h = 0; h < hidden; ++h) {
                        const double xv =
                            static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                        g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        if (!nongated) {
                            u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        }
                    }
                    double av = 0.0;
                    if (nongated) {
                        const double r = g > 0.0 ? g : 0.0;
                        av = 16.0 * std::tanh((r * r) / 16.0);
                    } else {
                        av = silu_f64(g) * u;
                    }
                    act[static_cast<std::size_t>(i)] =
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                }
                for (int h = 0; h < hidden; ++h) {
                    double acc = 0.0;
                    for (int i = 0; i < inter; ++i) {
                        acc += act[static_cast<std::size_t>(i)] *
                               wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                    }
                    const double down_bf =
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(acc))));
                    ref_row[static_cast<std::size_t>(h)] += down_bf * wt;
                }
            }
            for (int h = 0; h < hidden; ++h) {
                const float got = bf16_to_f32(got_pf[static_cast<std::size_t>(t) * hidden + h]);
                SEPPIA_TEST_NEAR(got, ref_row[static_cast<std::size_t>(h)], 4e-2);
            }
        }
    }
}

void test_moe_v2_rot_pairs_and_down_bm64_bm128(const gpu::Facts& facts, cudaStream_t stream,
                                               bool fast) {
    LockGen gen(0xE13E9001ULL);
    const int experts = 4;
    const int hidden = 256;
    const int inter = 256;
    const int top_k = 2;
    const int tokens = 520;  // 1040 pairs (avg_ppe=260 >= 256) exercises down_v2 k_bm=128 + tails.
    const int p_count = tokens * top_k;
    const std::vector<int> bit_list = fast ? std::vector<int>{2, 3} : std::vector<int>{2, 3, 4};

    auto swiglu7_f64 = [](double g, double u) noexcept -> double {
        const double gc = std::min(g, 7.0);
        const double uc = std::clamp(u, -7.0, 7.0) + 1.0;
        const double xg = 1.702 * gc;
        const double sig = xg < -50.0 ? 0.0 : (1.0 / (1.0 + std::exp(-xg)));
        return (gc * sig) * uc;
    };

    const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 1.0f);
    std::vector<uint16_t> h_xb(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);

    // Skewed assignment so expert 0 has >128 pairs (multiple tiles) and expert 3 has <64 pairs.
    std::vector<int32_t> h_assign(static_cast<std::size_t>(p_count));
    for (int p = 0; p < p_count; ++p) {
        const int r = p % 10;
        h_assign[static_cast<std::size_t>(p)] = (r < 5) ? 0 : (r < 8) ? 1 : (r < 9) ? 2 : 3;
    }
    constexpr int k_tr = 128;
    std::vector<kmoe::TileArgs> h_tiles;
    std::vector<int32_t> h_ptok, h_pdst;
    for (int e = 0; e < experts; ++e) {
        const int e_begin = static_cast<int>(h_ptok.size());
        for (int p = 0; p < p_count; ++p) {
            if (h_assign[static_cast<std::size_t>(p)] == e) {
                h_ptok.push_back(p / top_k);
                h_pdst.push_back(p);
            }
        }
        const int e_cnt = static_cast<int>(h_ptok.size()) - e_begin;
        for (int off = 0; off < e_cnt; off += k_tr) {
            h_tiles.push_back(kmoe::TileArgs{e, e_begin + off, std::min(k_tr, e_cnt - off), 0});
        }
    }
    const int32_t n_tiles = static_cast<int32_t>(h_tiles.size());
    DeviceArray<int32_t> d_tn(std::span<const int32_t>(&n_tiles, 1));
    DeviceArray<kmoe::TileArgs> d_tiles(h_tiles);
    DeviceArray<int32_t> d_ptok(h_ptok), d_pdst(h_pdst);
    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<uint16_t> d_xh_g_pairs(static_cast<std::size_t>(p_count) * hidden);
    DeviceArray<uint16_t> d_xh_u_pairs(static_cast<std::size_t>(p_count) * hidden);
    DeviceArray<uint16_t> d_axh(static_cast<std::size_t>(p_count) * inter);
    DeviceArray<uint16_t> d_act_bf(static_cast<std::size_t>(p_count) * inter);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(p_count) * hidden);
    DeviceArray<uint16_t> d_down_graph(static_cast<std::size_t>(p_count) * hidden);

    for (int bits : bit_list) {
        const std::size_t gu_words =
            static_cast<std::size_t>(hidden / 16) * (inter / 16) * (8 * bits);
        const std::size_t dn_words =
            static_cast<std::size_t>(inter / 16) * (hidden / 16) * (8 * bits);
        const auto h_w13_raw = make_trellis(gen, static_cast<std::size_t>(experts) * 2 * gu_words);
        const auto h_w2_raw = make_trellis(gen, static_cast<std::size_t>(experts) * dn_words);
        const auto h_w13_suh_shared_gu = make_had_scales(gen, experts * hidden, 0.25f);
        const auto h_w13_suh_split = make_had_scales(gen, experts * 2 * hidden, 0.25f);
        const auto h_w13_svh = make_had_scales(gen, experts * 2 * inter, 0.25f);
        const auto h_w2_suh = make_had_scales(gen, experts * inter, 0.20f);
        const auto h_w2_svh = make_had_scales(gen, experts * hidden, 0.20f);

        DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
        DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
        kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts * 2, inter, hidden,
                                           bits, stream);
        kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, bits,
                                           stream);
        DeviceArray<uint16_t> d_suh_sgu(h_w13_suh_shared_gu);
        DeviceArray<uint16_t> d_suh_spl(h_w13_suh_split);
        DeviceArray<uint16_t> d_w13_svh(h_w13_svh);
        DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

        for (bool split_gu : {false, true}) {
            std::vector<std::vector<double>> wg_ref(experts), wu_ref(experts), wd_ref(experts);
            for (int e = 0; e < experts; ++e) {
                const auto ei = static_cast<std::size_t>(e);
                std::vector<uint32_t> tg(h_w13_raw.begin() + (2 * ei) * gu_words,
                                         h_w13_raw.begin() + (2 * ei + 1) * gu_words);
                std::vector<uint32_t> tu(h_w13_raw.begin() + (2 * ei + 1) * gu_words,
                                         h_w13_raw.begin() + (2 * ei + 2) * gu_words);
                std::vector<uint32_t> td(h_w2_raw.begin() + ei * dn_words,
                                         h_w2_raw.begin() + (ei + 1) * dn_words);
                std::vector<uint16_t> suh_g =
                    split_gu ? std::vector<uint16_t>(h_w13_suh_split.begin() + (2 * ei) * hidden,
                                                     h_w13_suh_split.begin() + (2 * ei + 1) * hidden)
                             : std::vector<uint16_t>(h_w13_suh_shared_gu.begin() + ei * hidden,
                                                     h_w13_suh_shared_gu.begin() + (ei + 1) * hidden);
                std::vector<uint16_t> suh_u =
                    split_gu ? std::vector<uint16_t>(h_w13_suh_split.begin() + (2 * ei + 1) * hidden,
                                                     h_w13_suh_split.begin() + (2 * ei + 2) * hidden)
                             : suh_g;
                std::vector<uint16_t> sg(h_w13_svh.begin() + (2 * ei) * inter,
                                         h_w13_svh.begin() + (2 * ei + 1) * inter);
                std::vector<uint16_t> su(h_w13_svh.begin() + (2 * ei + 1) * inter,
                                         h_w13_svh.begin() + (2 * ei + 2) * inter);
                std::vector<uint16_t> sd_i(h_w2_suh.begin() + ei * inter,
                                           h_w2_suh.begin() + (ei + 1) * inter);
                std::vector<uint16_t> sd_o(h_w2_svh.begin() + ei * hidden,
                                           h_w2_svh.begin() + (ei + 1) * hidden);
                wg_ref[ei] = reconstruct_dense_ref_f64(tg, suh_g, sg, inter, hidden, bits);
                wu_ref[ei] = reconstruct_dense_ref_f64(tu, suh_u, su, inter, hidden, bits);
                wd_ref[ei] = reconstruct_dense_ref_f64(td, sd_i, sd_o, hidden, inter, bits);
            }

            weights::Expert ex{};
            ex.w13 = d_w13.get();
            ex.w13_scale = split_gu ? d_suh_spl.get() : d_suh_sgu.get();
            ex.w13_svh = d_w13_svh.get();
            ex.w2 = d_w2.get();
            ex.w2_scale = d_w2_suh.get();
            ex.w2_svh = d_w2_svh.get();
            ex.w13_format = weights::QuantFormat::exl3;
            ex.w2_format = weights::QuantFormat::exl3;
            ex.gate_up = weights::GateUpLayout::split;
            ex.exl3_w13_bits = static_cast<uint8_t>(bits);
            ex.exl3_w2_bits = static_cast<uint8_t>(bits);
            ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
            ex.exl3_flags = weights::k_exl3_flag_moe_strips |
                            (split_gu ? 0u : weights::k_exl3_flag_shared_gu_suh);

            kmoe::Shape shape{};
            shape.hidden = hidden;
            shape.inter = inter;
            shape.experts = experts;
            shape.top_k = top_k;
            shape.act = Activation::swiglu7;

            SEPPIA_TEST_CHECK(kmoe::exl3_prefill_v2_supported(ex, shape));
            SEPPIA_TEST_EQ(kmoe::exl3_prefill_split_gu_suh(ex), split_gu);
            const std::size_t need_b = kmoe::exl3_prefill_rot_pair_plane_bytes(tokens, shape);
            SEPPIA_TEST_CHECK(need_b > 0 && need_b <= d_xh_g_pairs.bytes());

            kmoe::RouteWork rw{};
            rw.tiles = d_tiles.get();
            rw.tiles_n = d_tn.get();
            rw.pair_token = d_ptok.get();
            rw.pair_dst = d_pdst.get();
            rw.tile_rows = k_tr;
            rw.shape = shape;

            SEPPIA_TEST_EQ(kmoe::pick_exl3_down_tile(tokens, k_tr, shape),
                           kmoe::Exl3DownTile::bm128);
            SEPPIA_TEST_EQ(kmoe::pick_exl3_down_tile(tokens, 64, shape),
                           kmoe::Exl3DownTile::bm64);
            uint16_t* const xh_u = split_gu ? d_xh_u_pairs.get() : nullptr;
            kmoe::exl3_prefill_rot_pairs(ex, d_x.get(), tokens, rw, d_xh_g_pairs.get(), xh_u,
                                         stream);
            kmoe::exl3_wgemm_gate_up_v2_pairs(ex, d_xh_g_pairs.get(), xh_u, tokens, rw, d_axh.get(),
                                              stream, d_act_bf.get());
            kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down.get(), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto h_act = d_act_bf.download();
            const auto h_down = d_down.download();

            // Verify explicit bm64 and bm128 down_v2 paths match auto_select bit-for-bit.
            kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down_graph.get(), stream,
                                     kmoe::Exl3DownTile::bm64);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            SEPPIA_TEST_CHECK(d_down_graph.download() == h_down);
            kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down_graph.get(), stream,
                                     kmoe::Exl3DownTile::bm128);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            SEPPIA_TEST_CHECK(d_down_graph.download() == h_down);

            // Verify CUDA Graph capture & replay bit-exactness for rot_pairs + gu_v2_pairs + down_v2.
            if (bits == bit_list.front()) {
                cudaGraph_t graph = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                kmoe::exl3_prefill_rot_pairs(ex, d_x.get(), tokens, rw, d_xh_g_pairs.get(), xh_u,
                                             stream);
                kmoe::exl3_wgemm_gate_up_v2_pairs(ex, d_xh_g_pairs.get(), xh_u, tokens, rw,
                                                  d_axh.get(), stream);
                kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down_graph.get(), stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaGraphExecDestroy(exec));
                SEPPIA_TEST_CHECK(d_down_graph.download() == h_down);
            }

            // Verify pair_token = -1 sentinel is safely zero-filled and LoRA down uses opt_act_bf16.
            if (!split_gu && bits == bit_list.front()) {
                auto h_ptok_sent = h_ptok;
                const int sent_pidx = 0;
                const int sent_dst = h_pdst[sent_pidx];
                h_ptok_sent[sent_pidx] = -1;
                DeviceArray<int32_t> d_ptok_sent(h_ptok_sent);
                kmoe::RouteWork rw_sent = rw;
                rw_sent.pair_token = d_ptok_sent.get();
                kmoe::exl3_prefill_rot_pairs(ex, d_x.get(), tokens, rw_sent, d_xh_g_pairs.get(),
                                             nullptr, stream);
                kmoe::exl3_wgemm_gate_up_v2_pairs(ex, d_xh_g_pairs.get(), nullptr, tokens, rw_sent,
                                                  d_axh.get(), stream, d_act_bf.get());
                kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw_sent, d_down_graph.get(),
                                         stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto h_sent_pairs = d_down_graph.download();
                for (int h = 0; h < hidden; ++h) {
                    SEPPIA_TEST_NEAR(
                        bf16_to_f32(h_sent_pairs[static_cast<std::size_t>(sent_dst) * hidden + h]),
                        0.0, 1e-4);
                }

                // Verify nn::MoE::prefill_routed rejects interior byte-range overlap on down_out vs x.
                gpu::Paths alias_paths{};
                nn::MoE moe_alias{.experts = ex, .facts = &facts, .paths = &alias_paths, .shape = shape};
                nn::Ctx alias_ctx = nn::Ctx::over(d_xh_u_pairs.get(), d_xh_u_pairs.bytes(), stream);
                DeviceArray<float> d_alias_logits(static_cast<std::size_t>(4) * experts);
                DeviceArray<float> d_alias_wts(static_cast<std::size_t>(4) * top_k);
                SEPPIA_TEST_THROWS(
                    moe_alias.prefill_routed(
                        alias_ctx,
                        nn::MoePrefillArgs{
                            .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get() + hidden), 4,
                                  hidden},
                            .router_logits = {d_alias_logits.get(), 4, experts},
                            .down_out = {reinterpret_cast<__nv_bfloat16*>(d_x.get()), 4 * top_k,
                                         hidden},
                            .wts_out = {d_alias_wts.get(), 4, top_k},
                        }),
                    std::invalid_argument);

                // Verify nn::MoE::prefill with has_lora_down populates opt_act_bf16 accurately.
                const int lora_toks = 16;
                const int lora_rank = 4;
                std::vector<float> h_logits(static_cast<std::size_t>(lora_toks) * experts);
                for (int t = 0; t < lora_toks; ++t) {
                    for (int e = 0; e < experts; ++e) {
                        h_logits[static_cast<std::size_t>(t) * experts + e] =
                            static_cast<float>(((t * 5 + e * 3) % 13) - 6) * 0.2f;
                    }
                }
                const auto h_la_f =
                    gen.vec_bf16(static_cast<std::size_t>(experts) * lora_rank * inter, 0.25f);
                const auto h_lb_f =
                    gen.vec_bf16(static_cast<std::size_t>(experts) * hidden * lora_rank, 0.25f);
                std::vector<uint16_t> h_la(h_la_f.size()), h_lb(h_lb_f.size());
                for (std::size_t i = 0; i < h_la_f.size(); ++i) h_la[i] = f32_to_bf16(h_la_f[i]);
                for (std::size_t i = 0; i < h_lb_f.size(); ++i) h_lb[i] = f32_to_bf16(h_lb_f[i]);
                DeviceArray<float> d_logits(h_logits);
                DeviceArray<uint16_t> d_la(h_la), d_lb(h_lb);
                DeviceArray<uint16_t> d_out_base(static_cast<std::size_t>(lora_toks) * hidden);
                DeviceArray<uint16_t> d_out_lora(static_cast<std::size_t>(lora_toks) * hidden);
                DeviceArray<int32_t> d_tidx(static_cast<std::size_t>(lora_toks) * top_k);
                DeviceArray<float> d_twts(static_cast<std::size_t>(lora_toks) * top_k);

                kmoe::ExpertLora elora{};
                elora.w2[0] = kmoe::LoraProj{d_la.get(), d_lb.get(), experts, experts, lora_rank,
                                             0.5f};
                elora.n_w2 = 1;
                gpu::Paths paths{};
                nn::MoE moe_base{.experts = ex, .facts = &facts, .paths = &paths, .shape = shape};
                nn::MoE moe_lora = moe_base;
                moe_lora.lora = &elora;

                const auto wb = moe_base.workspace_bytes(4, lora_toks);
                DeviceArray<uint8_t> d_mws_sc(std::max<std::size_t>(wb.scratch_bytes, 4096));
                auto d_mws_cnt = DeviceArray<uint32_t>::zeroed(
                    std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 128));
                kmoe::Workspace mws{d_mws_sc.get(), d_mws_sc.bytes(), d_mws_cnt.get(),
                                    d_mws_cnt.bytes()};
                auto run_pf = [&](const nn::MoE& mod, DeviceArray<uint16_t>& d_o) {
                    const nn::MoePrefillArgs pargs{
                        .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), lora_toks, hidden},
                        .router_logits = {d_logits.get(), lora_toks, experts},
                        .out = {reinterpret_cast<__nv_bfloat16*>(d_o.get()), lora_toks, hidden},
                        .ws = mws,
                    };
                    nn::Ctx mctx = nn::Ctx::measure();
                    mod.prefill(mctx, pargs);
                    DeviceArray<uint8_t> ws_buf(std::max<std::size_t>(mctx.peak_bytes, 4096));
                    dirty_fill(ws_buf, stream);
                    nn::Ctx rctx = nn::Ctx::over(ws_buf.get(), ws_buf.bytes(), stream);
                    mod.prefill(rctx, pargs);
                };
                run_pf(moe_base, d_out_base);
                run_pf(moe_lora, d_out_lora);
                kmoe::topk(d_logits.get(), nullptr, lora_toks, d_tidx.get(), d_twts.get(), nullptr,
                           stream, shape);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto h_base = d_out_base.download();
                const auto h_lora = d_out_lora.download();
                const auto h_lidx = d_tidx.download();
                const auto h_lwts = d_twts.download();
                for (int t = 0; t < lora_toks; ++t) {
                    std::vector<double> delta(hidden, 0.0);
                    for (int k = 0; k < top_k; ++k) {
                        const int p = t * top_k + k;
                        const int e = h_lidx[static_cast<std::size_t>(p)];
                        const double wt = static_cast<double>(h_lwts[static_cast<std::size_t>(p)]);
                        std::vector<double> act(inter);
                        for (int i = 0; i < inter; ++i) {
                            double g = 0.0, u = 0.0;
                            for (int h = 0; h < hidden; ++h) {
                                const double xv = static_cast<double>(
                                    h_xf[static_cast<std::size_t>(t) * hidden + h]);
                                g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                                u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                            }
                            act[i] = static_cast<double>(
                                bf16_to_f32(f32_to_bf16(static_cast<float>(swiglu7_f64(g, u)))));
                        }
                        std::vector<double> z(lora_rank, 0.0);
                        for (int r = 0; r < lora_rank; ++r) {
                            for (int i = 0; i < inter; ++i) {
                                z[r] += act[i] *
                                        static_cast<double>(
                                            h_la_f[(static_cast<std::size_t>(e) * lora_rank + r) *
                                                       inter +
                                                   i]);
                            }
                        }
                        for (int h = 0; h < hidden; ++h) {
                            double d = 0.0;
                            for (int r = 0; r < lora_rank; ++r) {
                                d += z[r] *
                                     static_cast<double>(
                                         h_lb_f[(static_cast<std::size_t>(e) * hidden + h) *
                                                    lora_rank +
                                                r]);
                            }
                            delta[h] += d * 0.5 * wt;
                        }
                    }
                    for (int h = 0; h < hidden; ++h) {
                        const double want =
                            static_cast<double>(
                                bf16_to_f32(h_base[static_cast<std::size_t>(t) * hidden + h])) +
                            delta[h];
                        const float got =
                            bf16_to_f32(h_lora[static_cast<std::size_t>(t) * hidden + h]);
                        SEPPIA_TEST_NEAR(got, want, 0.04 * std::fabs(want) + 4e-2);
                    }
                }
            }

            for (int pidx = 0; pidx < p_count; pidx += 19) {
                const int p = h_pdst[static_cast<std::size_t>(pidx)];
                const int t = p / top_k;
                const int e = h_assign[static_cast<std::size_t>(p)];
                std::vector<double> act(inter);
                for (int i = 0; i < inter; ++i) {
                    double g = 0.0, u = 0.0;
                    for (int h = 0; h < hidden; ++h) {
                        const double xv =
                            static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                        g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                    }
                    const double av = swiglu7_f64(g, u);
                    const float got_a =
                        bf16_to_f32(h_act[static_cast<std::size_t>(pidx) * inter + i]);
                    SEPPIA_TEST_NEAR(got_a, av, 0.03 * std::fabs(av) + 3e-2);
                    act[static_cast<std::size_t>(i)] =
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                }
                for (int h = 0; h < hidden; ++h) {
                    double acc = 0.0;
                    for (int i = 0; i < inter; ++i) {
                        acc += act[static_cast<std::size_t>(i)] *
                               wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                    }
                    const float got_d =
                        bf16_to_f32(h_down[static_cast<std::size_t>(p) * hidden + h]);
                    SEPPIA_TEST_NEAR(got_d, acc, 0.03 * std::fabs(acc) + 5e-2);
                }
            }
        }
    }

    // Negative fail-fast guards.
    kmoe::Shape good_sh{};
    good_sh.hidden = hidden;
    good_sh.inter = inter;
    good_sh.experts = experts;
    good_sh.top_k = top_k;
    good_sh.act = Activation::swiglu;

    weights::Expert bad_ex{};
    bad_ex.w13 = d_x.get();
    bad_ex.w13_scale = d_x.get();
    bad_ex.w13_svh = d_x.get();
    bad_ex.w2 = d_x.get();
    bad_ex.w2_scale = d_x.get();
    bad_ex.w2_svh = d_x.get();
    bad_ex.w13_format = weights::QuantFormat::exl3;
    bad_ex.w2_format = weights::QuantFormat::exl3;
    bad_ex.gate_up = weights::GateUpLayout::split;
    bad_ex.exl3_w13_bits = 4;
    bad_ex.exl3_w2_bits = 4;
    bad_ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    bad_ex.exl3_flags = weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_gu_suh;
    SEPPIA_TEST_CHECK(!kmoe::exl3_supports_v2(bad_ex, 1, good_sh));

    bad_ex.exl3_flags |= weights::k_exl3_flag_shared_w13_suh;
    SEPPIA_TEST_CHECK(!kmoe::exl3_prefill_v2_supported(bad_ex, good_sh));

    kmoe::RouteWork rw{};
    rw.tiles = d_tiles.get();
    rw.tiles_n = d_tn.get();
    rw.pair_token = d_ptok.get();
    rw.pair_dst = d_pdst.get();
    rw.tile_rows = k_tr;
    rw.shape = good_sh;

    bad_ex.exl3_flags = weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_w13_suh;
    SEPPIA_TEST_THROWS(kmoe::exl3_wgemm_gate_up_v2_pairs(bad_ex, d_xh_g_pairs.get(), nullptr,
                                                         tokens, rw, d_axh.get(), stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(
        kmoe::exl3_prefill_rot_pairs(bad_ex, d_x.get(), tokens, rw, d_xh_g_pairs.get(), nullptr,
                                     stream),
        std::runtime_error);

    bad_ex.exl3_flags = weights::k_exl3_flag_moe_strips;
    SEPPIA_TEST_THROWS(
        kmoe::exl3_wgemm_gate_up_v2(bad_ex, d_xh_g_pairs.get(), tokens, rw, d_axh.get(), stream),
        std::runtime_error);
    SEPPIA_TEST_THROWS(kmoe::exl3_prefill_rot_pairs(bad_ex, d_x.get(), -1, rw, d_xh_g_pairs.get(),
                                                    d_xh_u_pairs.get(), stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(kmoe::exl3_prefill_rot_pairs(bad_ex, nullptr, tokens, rw, d_xh_g_pairs.get(),
                                                    d_xh_u_pairs.get(), stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(kmoe::exl3_prefill_rot_pairs(bad_ex, d_x.get(), tokens, rw,
                                                    d_xh_g_pairs.get(), nullptr, stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(kmoe::exl3_prefill_rot_pairs(bad_ex, d_x.get(), tokens, rw,
                                                    d_xh_g_pairs.get() + 1, d_xh_u_pairs.get(),
                                                    stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(
        kmoe::exl3_prefill_rot_pairs(bad_ex, d_x.get(), tokens, rw, d_x.get(), d_xh_u_pairs.get(),
                                     stream),
        std::runtime_error);
    SEPPIA_TEST_THROWS(kmoe::exl3_prefill_rot_pairs(bad_ex, d_x.get(), tokens, rw,
                                                    d_xh_g_pairs.get(), d_xh_g_pairs.get(), stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(kmoe::exl3_wgemm_gate_up_v2_pairs(bad_ex, d_xh_g_pairs.get() + 1,
                                                         d_xh_u_pairs.get(), tokens, rw,
                                                         d_axh.get(), stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(kmoe::exl3_wgemm_down_v2(bad_ex, d_axh.get() + 1, tokens, rw, d_down.get(),
                                                stream),
                       std::runtime_error);
    SEPPIA_TEST_EQ(kmoe::exl3_prefill_rot_pair_plane_bytes(0, good_sh), std::size_t{0});
}

void test_moe_v2_sparse_512e_2048t_parity(const gpu::Facts& facts, cudaStream_t stream) {
    (void)facts;
    LockGen gen(0x512E2048ULL);
    const int experts = 512;
    const int hidden = 128;
    const int inter = 128;
    const int top_k = 10;
    const int tokens = 2048;
    const int p_count = tokens * top_k;
    const int bits = 4;
    const std::size_t gu_words =
        static_cast<std::size_t>(hidden / 16) * (inter / 16) * (8 * bits);
    const std::size_t dn_words =
        static_cast<std::size_t>(inter / 16) * (hidden / 16) * (8 * bits);

    const auto h_w13_one = make_trellis(gen, gu_words);
    const auto h_w2_one = make_trellis(gen, dn_words);
    const auto h_suh_one = make_had_scales(gen, hidden, 0.20f);
    const auto h_svh_one = make_had_scales(gen, inter, 0.15f);
    const auto h_dsuh_one = make_had_scales(gen, inter, 0.15f);
    const auto h_dsvh_one = make_had_scales(gen, hidden, 0.15f);

    std::vector<uint32_t> h_w13_raw(static_cast<std::size_t>(experts) * gu_words);
    std::vector<uint32_t> h_w2_raw(static_cast<std::size_t>(experts) * dn_words);
    std::vector<uint16_t> h_w13_suh(static_cast<std::size_t>(experts) * hidden);
    std::vector<uint16_t> h_w13_svh(static_cast<std::size_t>(experts) * inter);
    std::vector<uint16_t> h_w2_suh(static_cast<std::size_t>(experts) * inter);
    std::vector<uint16_t> h_w2_svh(static_cast<std::size_t>(experts) * hidden);
    for (int e = 0; e < experts; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        std::copy(h_w13_one.begin(), h_w13_one.end(), h_w13_raw.begin() + ei * gu_words);
        std::copy(h_w2_one.begin(), h_w2_one.end(), h_w2_raw.begin() + ei * dn_words);
        std::copy(h_suh_one.begin(), h_suh_one.end(), h_w13_suh.begin() + ei * hidden);
        std::copy(h_svh_one.begin(), h_svh_one.end(), h_w13_svh.begin() + ei * inter);
        std::copy(h_dsuh_one.begin(), h_dsuh_one.end(), h_w2_suh.begin() + ei * inter);
        std::copy(h_dsvh_one.begin(), h_dsvh_one.end(), h_w2_svh.begin() + ei * hidden);
    }

    const auto wg_ref = reconstruct_dense_ref_f64(h_w13_one, h_suh_one, h_svh_one, inter, hidden,
                                                  bits);
    const auto wd_ref = reconstruct_dense_ref_f64(h_w2_one, h_dsuh_one, h_dsvh_one, hidden, inter,
                                                  bits);

    DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
    DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
    kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts, inter, hidden, bits,
                                       stream);
    kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, bits,
                                       stream);
    DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh(h_w13_svh);
    DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w13_scale = d_w13_suh.get();
    ex.w13_svh = d_w13_svh.get();
    ex.w2 = d_w2.get();
    ex.w2_scale = d_w2_suh.get();
    ex.w2_svh = d_w2_svh.get();
    ex.w13_format = weights::QuantFormat::exl3;
    ex.w2_format = weights::QuantFormat::exl3;
    ex.gate_up = weights::GateUpLayout::nongated;
    ex.exl3_w13_bits = static_cast<uint8_t>(bits);
    ex.exl3_w2_bits = static_cast<uint8_t>(bits);
    ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    ex.exl3_flags = weights::k_exl3_flag_moe_strips;

    kmoe::Shape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.act = Activation::squared_relu_tanh;
    shape.act_clamp = 16.0f;

    const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.8f);
    std::vector<uint16_t> h_xb(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    std::vector<int32_t> h_idx(static_cast<std::size_t>(p_count));
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            h_idx[static_cast<std::size_t>(t) * top_k + k] = (t * top_k + k) % experts;
        }
    }

    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<int32_t> d_idx(h_idx);
    DeviceArray<uint8_t> d_rw(kmoe::route_scratch_bytes(tokens, shape));
    kmoe::Workspace ws{d_rw.get(), d_rw.bytes(), nullptr, 0};
    kmoe::RouteWork rw = kmoe::bind_route_work(ws, tokens, shape);
    SEPPIA_TEST_EQ(rw.tile_rows, 128);
    SEPPIA_TEST_EQ(kmoe::pick_exl3_down_tile(tokens, rw.tile_rows, shape),
                   kmoe::Exl3DownTile::bm64);
    kmoe::route(d_idx.get(), tokens, rw, stream);

    DeviceArray<uint16_t> d_axh(static_cast<std::size_t>(p_count) * inter);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(p_count) * hidden);
    kmoe::exl3_prefill_rot_pairs(ex, d_x.get(), tokens, rw, d_down.get(), nullptr, stream);
    kmoe::exl3_wgemm_gate_up_v2_pairs(ex, d_down.get(), nullptr, tokens, rw, d_axh.get(), stream);
    kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down.get(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h_down = d_down.download();

    for (int p = 0; p < p_count; p += 257) {
        const int t = p / top_k;
        std::vector<double> act(inter);
        for (int i = 0; i < inter; ++i) {
            double g = 0.0;
            for (int h = 0; h < hidden; ++h) {
                g += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                     wg_ref[static_cast<std::size_t>(i) * hidden + h];
            }
            const double r = g > 0.0 ? g : 0.0;
            const double av = 16.0 * std::tanh((r * r) / 16.0);
            act[static_cast<std::size_t>(i)] =
                static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
        }
        for (int h = 0; h < hidden; ++h) {
            double acc = 0.0;
            for (int i = 0; i < inter; ++i) {
                acc += act[static_cast<std::size_t>(i)] *
                       wd_ref[static_cast<std::size_t>(h) * inter + i];
            }
            const float got = bf16_to_f32(h_down[static_cast<std::size_t>(p) * hidden + h]);
            SEPPIA_TEST_NEAR(got, acc, 0.03 * std::fabs(acc) + 4e-2);
        }
    }
}

void test_moe_v2_swiglu7_prefill_and_decode_guard(const gpu::Facts& facts, cudaStream_t stream) {
    LockGen gen(0xE13E7007ULL);
    const int experts = 4;
    const int hidden = 256;
    const int inter = 256;
    const int top_k = 2;
    const int bits = 4;
    const std::size_t gu_words =
        static_cast<std::size_t>(hidden / 16) * (inter / 16) * (8 * bits);
    const std::size_t dn_words =
        static_cast<std::size_t>(inter / 16) * (hidden / 16) * (8 * bits);

    const auto h_w13_raw = make_trellis(gen, static_cast<std::size_t>(experts) * 2 * gu_words);
    const auto h_w2_raw = make_trellis(gen, static_cast<std::size_t>(experts) * dn_words);
    const auto h_w13_suh_shared = make_had_scales(gen, hidden, 0.35f);
    const auto h_w13_suh_per_exp = make_had_scales(gen, experts * 2 * hidden, 0.35f);
    const auto h_w13_svh = make_had_scales(gen, experts * 2 * inter, 0.35f);
    const auto h_w2_suh = make_had_scales(gen, experts * inter, 0.20f);
    const auto h_w2_svh = make_had_scales(gen, experts * hidden, 0.20f);

    DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
    DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
    kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts * 2, inter, hidden,
                                       bits, stream);
    kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, bits,
                                       stream);
    DeviceArray<uint16_t> d_w13_suh_sh(h_w13_suh_shared);
    DeviceArray<uint16_t> d_w13_suh_pe(h_w13_suh_per_exp);
    DeviceArray<uint16_t> d_w13_svh(h_w13_svh);
    DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

    auto swiglu7_f64 = [](double g, double u) noexcept -> double {
        const double gc = std::min(g, 7.0);
        const double uc = std::clamp(u, -7.0, 7.0) + 1.0;
        const double xg = 1.702 * gc;
        const double sig = xg < -50.0 ? 0.0 : (1.0 / (1.0 + std::exp(-xg)));
        return (gc * sig) * uc;
    };

    const int tokens = 24;
    const int p_count = tokens * top_k;
    const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 1.4f);
    std::vector<uint16_t> h_xb(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    std::vector<kmoe::TileArgs> h_tiles;
    std::vector<int32_t> h_ptok, h_pdst;
    std::vector<int32_t> h_assign(static_cast<std::size_t>(p_count));
    for (int p = 0; p < p_count; ++p) h_assign[static_cast<std::size_t>(p)] = (p * 3) % experts;
    for (int e = 0; e < experts; ++e) {
        const int begin = static_cast<int>(h_ptok.size());
        for (int p = 0; p < p_count; ++p) {
            if (h_assign[static_cast<std::size_t>(p)] == e) {
                h_ptok.push_back(p / top_k);
                h_pdst.push_back(p);
            }
        }
        const int cnt = static_cast<int>(h_ptok.size()) - begin;
        if (cnt > 0) h_tiles.push_back(kmoe::TileArgs{e, begin, cnt});
    }
    const int32_t n_tiles = static_cast<int32_t>(h_tiles.size());
    DeviceArray<int32_t> d_tn(std::span<const int32_t>(&n_tiles, 1));
    DeviceArray<kmoe::TileArgs> d_tiles(h_tiles);
    DeviceArray<int32_t> d_ptok(h_ptok), d_pdst(h_pdst);
    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<uint16_t> d_xh(static_cast<std::size_t>(tokens) * hidden);
    DeviceArray<uint16_t> d_xh_u(static_cast<std::size_t>(p_count) * hidden);
    DeviceArray<uint16_t> d_axh(static_cast<std::size_t>(p_count) * inter);
    DeviceArray<uint16_t> d_act_bf(static_cast<std::size_t>(p_count) * inter);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(p_count) * hidden);

    gpu::Paths paths{};
    const auto pol = nn::moe_launch_config(facts, paths);
    for (bool shared_suh : {true, false}) {
        std::vector<std::vector<double>> wg_ref(experts), wu_ref(experts), wd_ref(experts);
        for (int e = 0; e < experts; ++e) {
            const auto ei = static_cast<std::size_t>(e);
            std::vector<uint32_t> tg(h_w13_raw.begin() + (2 * ei) * gu_words,
                                     h_w13_raw.begin() + (2 * ei + 1) * gu_words);
            std::vector<uint32_t> tu(h_w13_raw.begin() + (2 * ei + 1) * gu_words,
                                     h_w13_raw.begin() + (2 * ei + 2) * gu_words);
            std::vector<uint32_t> td(h_w2_raw.begin() + ei * dn_words,
                                     h_w2_raw.begin() + (ei + 1) * dn_words);
            std::vector<uint16_t> suh_g =
                shared_suh
                    ? h_w13_suh_shared
                    : std::vector<uint16_t>(h_w13_suh_per_exp.begin() + (2 * ei) * hidden,
                                            h_w13_suh_per_exp.begin() + (2 * ei + 1) * hidden);
            std::vector<uint16_t> suh_u =
                shared_suh
                    ? h_w13_suh_shared
                    : std::vector<uint16_t>(h_w13_suh_per_exp.begin() + (2 * ei + 1) * hidden,
                                            h_w13_suh_per_exp.begin() + (2 * ei + 2) * hidden);
            std::vector<uint16_t> sg(h_w13_svh.begin() + (2 * ei) * inter,
                                     h_w13_svh.begin() + (2 * ei + 1) * inter);
            std::vector<uint16_t> su(h_w13_svh.begin() + (2 * ei + 1) * inter,
                                     h_w13_svh.begin() + (2 * ei + 2) * inter);
            std::vector<uint16_t> sd_i(h_w2_suh.begin() + ei * inter,
                                       h_w2_suh.begin() + (ei + 1) * inter);
            std::vector<uint16_t> sd_o(h_w2_svh.begin() + ei * hidden,
                                       h_w2_svh.begin() + (ei + 1) * hidden);
            wg_ref[ei] = reconstruct_dense_ref_f64(tg, suh_g, sg, inter, hidden, bits);
            wu_ref[ei] = reconstruct_dense_ref_f64(tu, suh_u, su, inter, hidden, bits);
            wd_ref[ei] = reconstruct_dense_ref_f64(td, sd_i, sd_o, hidden, inter, bits);
        }

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w13_scale = shared_suh ? d_w13_suh_sh.get() : d_w13_suh_pe.get();
        ex.w13_svh = d_w13_svh.get();
        ex.w2 = d_w2.get();
        ex.w2_scale = d_w2_suh.get();
        ex.w2_svh = d_w2_svh.get();
        ex.w13_format = weights::QuantFormat::exl3;
        ex.w2_format = weights::QuantFormat::exl3;
        ex.gate_up = weights::GateUpLayout::split;
        ex.exl3_w13_bits = bits;
        ex.exl3_w2_bits = bits;
        ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        ex.exl3_flags = weights::k_exl3_flag_moe_strips |
                        (shared_suh ? weights::k_exl3_flag_shared_w13_suh : 0u);

        for (bool softcap_ignored : {false, true}) {
            kmoe::Shape shape{};
            shape.hidden = hidden;
            shape.inter = inter;
            shape.experts = experts;
            shape.top_k = top_k;
            shape.act = Activation::swiglu7;
            shape.softcap_act = softcap_ignored;

            SEPPIA_TEST_CHECK(kmoe::exl3_prefill_v2_supported(ex, shape));
            SEPPIA_TEST_CHECK(!kmoe::exl3_supports_v2(ex, 1, shape));
            SEPPIA_TEST_CHECK(!kmoe::exl3_supports_v2(ex, 4, shape));
            if (!softcap_ignored) {
                SEPPIA_TEST_THROWS(
                    kmoe::exl3_up_down_slots(d_x.get(), 1, d_pdst.get(), nullptr, ex, nullptr, 0,
                                             pol, stream, shape),
                    std::runtime_error);
            }

            kmoe::RouteWork rw{};
            rw.tiles = d_tiles.get();
            rw.tiles_n = d_tn.get();
            rw.pair_token = d_ptok.get();
            rw.pair_dst = d_pdst.get();
            rw.tile_rows = 64;
            rw.shape = shape;

            if (shared_suh) {
                kmoe::exl3_prefill_rot_x(d_x.get(), tokens, ex.w13_scale, d_xh.get(), hidden,
                                         stream);
                kmoe::exl3_wgemm_gate_up_v2(ex, d_xh.get(), tokens, rw, d_axh.get(), stream,
                                            d_act_bf.get());
            } else {
                kmoe::exl3_prefill_rot_pairs(ex, d_x.get(), tokens, rw, d_down.get(), d_xh_u.get(),
                                             stream);
                kmoe::exl3_wgemm_gate_up_v2_pairs(ex, d_down.get(), d_xh_u.get(), tokens, rw,
                                                  d_axh.get(), stream, d_act_bf.get());
            }
            kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down.get(), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto h_act = d_act_bf.download();
            const auto h_down = d_down.download();

            for (int pidx = 0; pidx < p_count; pidx += 5) {
                const int p = h_pdst[static_cast<std::size_t>(pidx)];
                const int t = p / top_k;
                const int e = h_assign[static_cast<std::size_t>(p)];
                std::vector<double> act(inter);
                for (int i = 0; i < inter; ++i) {
                    double g = 0.0;
                    double u = 0.0;
                    for (int h = 0; h < hidden; ++h) {
                        const double xv =
                            static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                        g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                    }
                    const double av = swiglu7_f64(g, u);
                    const float got_a =
                        bf16_to_f32(h_act[static_cast<std::size_t>(pidx) * inter + i]);
                    SEPPIA_TEST_CHECK(std::isfinite(got_a));
                    SEPPIA_TEST_NEAR(got_a, av, 0.03 * std::fabs(av) + 3e-2);
                    act[static_cast<std::size_t>(i)] =
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                }
                for (int h = 0; h < hidden; ++h) {
                    double acc = 0.0;
                    for (int i = 0; i < inter; ++i) {
                        acc += act[static_cast<std::size_t>(i)] *
                               wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                    }
                    const float got_d =
                        bf16_to_f32(h_down[static_cast<std::size_t>(p) * hidden + h]);
                    SEPPIA_TEST_CHECK(std::isfinite(got_d));
                    SEPPIA_TEST_NEAR(got_d, acc, 0.03 * std::fabs(acc) + 5e-2);
                }
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_exl3", [fast] {
        GpuContext ctx;
        if (env_enabled("SEPPIA_EXL3_SWIGLU7_ONLY")) {
            test_moe_v2_swiglu7_prefill_and_decode_guard(ctx.facts, ctx.stream.get());
            return;
        }
        test_dense_suite(ctx.facts, ctx.stream.get(), fast);
        test_dense_wide_k_gt_16384(ctx.facts, ctx.stream.get());
        test_moe_v2_and_hc_suite(ctx.facts, ctx.stream.get());
        test_moe_v2_swiglu7_prefill_and_decode_guard(ctx.facts, ctx.stream.get());
        test_moe_v2_multibit_512e_nongated(ctx.facts, ctx.stream.get(), fast);
        test_moe_v2_gt512_experts_wave_chunk_and_lru_cache(ctx.facts, ctx.stream.get());
        test_moe_v2_per_expert_w13_suh(ctx.facts, ctx.stream.get());
        test_moe_v2_rot_pairs_and_down_bm64_bm128(ctx.facts, ctx.stream.get(), fast);
        test_moe_v2_sparse_512e_2048t_parity(ctx.facts, ctx.stream.get());
    });
}
